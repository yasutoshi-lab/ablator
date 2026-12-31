# vLLM ソースビルドと検証

`ablator vendor --only vllm` による既存 PyTorch 固定の CUDA ソースビルドと、実行時（`backend.py`・`serve.py`）のスタンプおよび GPU アーキテクチャ整合検証をまとめます。

## 概要・目的

通常の wheel インストールでは vLLM が依存解決時に `.venv` 内の PyTorch を別バージョンへ置き換え、ablator 本体の環境と衝突する恐れがあります。`ablator vendor` は `.venv` の既存 PyTorch へ固定した状態で vLLM の CUDA 拡張をソースビルドし、実行時にカード・torch・コミットの一致を検証することで再現性と安全性を保ちます。

## 仕組み

### Torch 固定の CUDA ソースビルド（`vendor.py`）

`vendor/manifest.yaml` は `vllm`（`v0.35.0` 相当のフルコミット SHA、`build: vllm`、`python: ">=3.11,<3.15"`）を定義します。ビルドは次の手順で進行します。

1. 前提検査: `.venv` の Python バージョン、既存 `torch` / `torchvision` / `torchaudio` のバージョン、および `nvidia-smi` から CUDA compute capability（`gpu_archs`）を取得します。CUDA GPU がない環境（CPU のみまたは AMD ROCm）では、全エンジン実行時はスキップ、`--only vllm` 明示時はエラー終了します。
2. Torch 制約とコンパニオン導入: `.venv` の `torch` を維持する `--constraint`（`torch==<現行版>`）の下で未導入の `torchvision` / `torchaudio` を先に導入し、続けて `--override` で torch ファミリーを固定したまま `requirements/build/cuda.txt` を導入します。また、`setuptools_scm` のバージョン判定に必要な git タグも取得します。
3. CUDA 拡張のコンパイル: 既定 `MAX_JOBS=4`（`VLLM_JOBS`。各 CUDA コンパイルジョブが多量の RAM を消費するため抑制）、`NVCC_THREADS=1`、`VLLM_TARGET_DEVICE=cuda`、`TORCH_CUDA_ARCH_LIST`（`"86;89"` を `"8.6;8.9"` 形式へ変換）を設定し、`uv pip install --no-build-isolation --reinstall-package vllm -e vendor/<name> --override ...` でビルド・インストールします。再ビルドを高速化するため、`vendor/.cache/ccache`（上限 `CCACHE_MAXSIZE` 既定 `50G`）と `TMPDIR=vendor/.cache/tmp`、`CCACHE_BASEDIR`・`CCACHE_NOHASHDIR=true` を設定します。
4. ビルド後検査とスタンプ記録: ビルド前後で `torch` バージョンが変化していないこと、および拡張バイナリ（`_C*.so`）が生成されたことを確認してから `.ablator-vendor.json` へ `gpu_archs`, `python`, `torch`, `pin`, `key` を記録します。

### 実行時のスタンプ・GPU アーキテクチャ検証（`backend.py` / `serve.py`）

`backend.vllm_unusable()` は、現在の環境に導入された `vllm` が `vendor/manifest.yaml` 管理下の editable インストールである場合に `vendor.check` を実行し、以下を検証します（一般の wheel インストールは対象外）。

- `.ablator-vendor.json` スタンプの存在とマニフェスト一致
- 実行中の `.venv` パスとスタンプ記録 `python` の一致
- 現在の `torch` / `torchvision` / `torchaudio` とビルド時 `torch` の一致
- 現在のホスト GPU の `gpu_archs` とビルド時 `gpu_archs` の一致
- チェックアウトの `HEAD` コミット一致、未コミット変更の不在、および `_C*.so` の存在

1 つでも不一致があれば、vLLM 利用不可として具体的な不一致理由を返します。`ablator serve` も起動前にこの検証を通過したうえで、サーバーレコードへ `version`, `commit`, `gpu_archs` を記録します。

### `ablator serve` の原本性・BF16 ガード（`serve.py`）

`ablator serve --run-dir <dir> --side base|edited` はマニフェストから起動対象を自動解決し、次の制約を強制します。

- 対象解決: `--side base` はマニフェストに記録された 40 文字のベースコミット SHA（ローカル時はディレクトリ指紋検証済み）を `--revision` / `--tokenizer-revision` へ固定します。`--side edited` は鮮度・SHA-256 検証済みの保存 BF16 成果物ディレクトリを使用します。
- BF16 強制と量子化拒否: 常に `--dtype bfloat16` を渡し、`--quantization` / `-q`、非 BF16 の `--dtype`、量子化済みチェックポイント（MXFP4 / NVFP4 を含む）、および `--hf-overrides` 内の量子化・非 BF16 指定を拒否します。
- 機密・競合フラグ拒否: `--vllm-args` 内での `--api-key`・`--hf-token`（環境変数 `VLLM_API_KEY` / `HF_TOKEN` を強制）、および管理対象フラグ（`--model`, `--host`, `--port`, `--served-model-name`, `--ssl-*`, `--uds` 等）の指定を拒否します。

## 主要オプション・設定

| コマンド / オプション / 環境変数 | 役割 |
|---|---|
| `ablator vendor --only vllm [--jobs 4] [--force] [--dry-run]` | 既存 torch 固定で vLLM をソースビルドします（再ビルド高速化のため `ccache` 導入を推奨） |
| `CCACHE_MAXSIZE` | vLLM ビルド用 ccache キャッシュの上限サイズ（既定: `50G`） |
| `ablator serve --run-dir <dir> --side base\|edited` | マニフェスト整合と BF16 ポリシーを検証して `vllm serve` を起動します |
| `--vllm-args "<flags>"` / `--vllm-bin <path>` | 追加の vLLM フラグや外部 `vllm` バイナリを指定します |
| `--deterministic-audit` / `--record-file <path>` | 決定性監査プリセットの適用と `ablator agentic --server-record` 用 JSON 出力を有効化します |

## 対応ソースファイル

- `src/ablator/vendor.py`
- `vendor/manifest.yaml`
- `src/ablator/backend.py`
- `src/ablator/serve.py`
- `src/ablator/cli.py`

## 関連ページ

- [外部エンジンのピン留めとスタンプ管理](pin-and-stamp.md)
- [transformers / lm-evaluation-harness と qwen4 制約](transformers-lm-eval.md)
- [vLLM 決定性ガード](../inference/vllm-determinism.md)
- [バックエンド選択とバッチサイズ自動探索](../inference/backend-and-batch-tuning.md)
- [非対応量子化の拒否と自動逆量子化](../security/quantization-fail-closed.md)
