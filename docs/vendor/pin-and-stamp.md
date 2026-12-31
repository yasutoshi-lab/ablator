# 外部エンジンのピン留めとスタンプ管理

`ablator vendor` による外部推論エンジン・比較ツールの commit / version 固定（`vendor/manifest.yaml`・`vendor/comparison_manifest.yaml`）と、ビルド整合性を検証する `.ablator-vendor.json` スタンプ管理の仕組みをまとめます。

## 概要・目的

推論エンジンや評価ハーネスのビルド差異（コミット、GPU アーキテクチャ、PyTorch バージョン、仮想環境の違い）は生成速度や数値結果へ直接影響します。`ablator vendor` は外部ソースを git 追跡外の `vendor/<name>/` へ取得・ビルドし、スタンプファイルで実行環境の整合性を厳格に検証します。ablator 独自のラッパーやパッチは `vendor/` に混在させず `plugin/` へ分離する構成です。

## 仕組み

### マニフェストと厳格なピン検証（`read_manifest`）

対象エンジンは YAML の `engines` マッピングで定義します。推論エンジン・評価基盤は `vendor/manifest.yaml`、比較用外部ツールは `vendor/comparison_manifest.yaml` に分離しています。

- git ソース: 40 文字のフルコミット SHA（`commit`）を必須とします。ブランチ名・タグ名・短縮ハッシュは指す先が変化しうるため拒否します。
- pip ソース: 単一バージョン指定（`name==version`）を必須とします。範囲指定やバージョン省略は拒否します。
- ビルド種別（`build`）: 以下の 5 形態をサポートします。

| `build` 値 | 配置・インストール先 | 主な用途 |
|---|---|---|
| `llama_cpp` | `vendor/<name>/build/` と `vendor/<name>/.venv-convert` | `llama.cpp` の CMake ビルドと変換用 venv |
| `python` | ablator が実行中の `.venv` へ editable インストール | `transformers`, `lm-evaluation-harness` |
| `vllm` | ablator が実行中の `.venv` へ torch 固定の CUDA ソースビルド | `vllm` |
| `tool_venv` | 隔離環境 `vendor/<name>/.venv` へ `uv sync --frozen --no-dev` | 比較ツール（`heretic`, `abliterix`, `obliteratus`） |
| 未指定（`None`） | `vendor/<name>/` へのチェックアウトのみ | `strata`（`ablator-strata build` が別ディレクトリへクローンしてパッチ適用） |

### `.ablator-vendor.json` スタンプと整合検証（`vendor.check`）

`setup` はビルド開始前に既存の `vendor/<name>/.ablator-vendor.json` を削除し、全ステップと成果物確認が成功した場合のみ新しいスタンプを書き出します。途中失敗したビルドは完了済みとして扱われません。

スタンプには次のキーを格納し、その SHA-256 を `key` として保持します。

- 共通項目: `name`, `key`, `pin`, `steps`（ビルド手順バージョン）, `built`
- GPU ビルド（`llama_cpp`, `vllm`）: `gpu_archs`（NVIDIA CUDA compute capability または AMD HIP `gfx*` ターゲット）
- Python / ツールビルド（`python`, `vllm`, `tool_venv`）: `python`（仮想環境の python パス。リンク先へ解決せず仮想環境を識別）
- vLLM 固有: `torch`（`torch` / `torchvision` / `torchaudio` のバージョン辞書）
- `tool_venv` 固有: `python_version`, `extras`, `torch`, `cuda_version`

各プラグインや `backend.py` がエンジンを利用する際は `vendor.check` が以下を検証します。

1. スタンプの存在と、現在のマニフェスト・手順バージョン・Python パス・torch・ホスト GPU の `gpu_archs` との一致。
2. `git rev-parse HEAD` のピン一致、および手作業による変更や未追跡ファイル（`OWN_OUTPUTS` で許可されたビルド生成物を除く）の不在。
3. 必須成果物（バイナリ、`.venv`、vLLM の `_C*.so`、パッケージの editable インストール元パス）の存在。

さらに `python` / `vllm` のパッケージビルド完了時には、後続インストールが先行エンジンの editable インストールや `torch` を上書きしていないか `_venv_holds` で再検査します。不整合が発生した場合は該当スタンプを削除してエラー終了します。

## 主要オプション・設定

| オプション | 役割 |
|---|---|
| `ablator vendor` | `vendor/manifest.yaml` の全エンジンを取得・ビルドします |
| `--only <names>` | カンマ区切りで対象エンジンを限定します（例: `llama.cpp`, `transformers,lm-evaluation-harness`） |
| `--comparison` | `vendor/comparison_manifest.yaml` を読み込み比較ツールを隔離 `tool_venv` へ構築します |
| `--vendor-dir <dir>` | マニフェスト配置および展開先ディレクトリを指定します（既定: `vendor`） |
| `--dry-run` | 実行予定のコマンドと制約ファイルの内容を表示し、変更を加えません |
| `--force` | スタンプが一致していても再ビルドを強制します |
| `--jobs <n>` | 並列コンパイル数を指定します（既定: CPU コア数と上限 `16` の小さい方。vLLM は既定 `4`） |
| `./run.sh --with-vendor <names\|all>` | セットアップ処理から `ablator vendor` と `plugin` 導入を連続実行します |

## 対応ソースファイル

- `src/ablator/vendor.py`
- `vendor/manifest.yaml`
- `vendor/comparison_manifest.yaml`
- `src/ablator/cli.py`
- `run.sh`

## 関連ページ

- [llama.cpp と ablator-llama-cpp プラグイン](llama-cpp.md)
- [Strata と ablator-strata プラグイン](strata.md)
- [transformers / lm-evaluation-harness と qwen4 制約](transformers-lm-eval.md)
- [vLLM ソースビルドと検証](vllm.md)
- [比較用外部ツール群と cross-compare](comparison-tools.md)
- [設定・マニフェスト包括ガイド](../configs.md)
