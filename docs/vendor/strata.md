# Strata と ablator-strata プラグイン

`vendor/manifest.yaml` でピン留めされた Strata と、`ablator-strata` プラグインによるパッチ適用ビルド（`bf16-low-ram.patch`）・ベンチマーク・OpenAI 互換サービング・推論時制御ベクトル（`cvec`）連携をまとめます。

## 概要・目的

`qwen35moe` 系などの大規模 BF16 GGUF モデルを重み・活性ともに量子化せず低 RAM 構成で高速推論し、さらに常駐サーバー上で制御ベクトル（`cvec`）をリクエスト単位に切り替えることで、重み書き換えなしの評価・探索を可能にします。

## 仕組み

### 分離クローンとパッチ適用ビルド（`build.py`）

`ablator vendor --only strata` は `vendor/<name>/` を固定コミットで取得するのみであり、クリーンなチェックアウトを維持します。ビルドは `ablator-strata build` が担当します。

1. `vendor.check` で `vendor/<name>/` のピン一致と無改変を確認します。
2. 出力ディレクトリ（既定 `vendor/.plugin/strata`）へ専用マーカー `.ablator-strata` を配置し、`src/` へローカルクローンして固定コミットをチェックアウトします（マーカーのない非空ディレクトリは保護のため拒否します）。
3. `plugin/ablator_plugin/strata/patches/bf16-low-ram.patch` を適用し、CUDA 向けターゲット `strata-q36` を CMake Release ビルドします。
4. 出力先に `ablator-strata.json` スタンプ（コミット SHA、パッチ SHA-256、`gpu_archs`、CMake フラグ、手順バージョン）を保存します。実行時は `locate()` がホスト GPU の compute capability との包含関係（現在の全 GPU がビルド対象に含まれること）まで検証します。

### `bf16-low-ram.patch` の変更内容

`plugin/ablator_plugin/strata/patches/bf16-low-ram.patch` は Strata の `strata-q36` エンジンへ次の機能を追加します。

- レイアウト整合: `llama.cpp` 変換器が末尾次元を `[N, 1]` として書き出すテンソル（`ffn_gate_inp_shexp` 等）を許容します。
- 非量子化 BF16 演算: F32 活性に対する密層 BF16 GEMV / cuBLAS FP32 GEMM、および GPU / CPU プール双方での BF16 ルーテッドエキスパート演算を実装します。
- 低 RAM エキスパート配置（`STRATA_Q36_LOW_RAM=1`）: VRAM スロットに入らないエキスパートのみをホストメモリへ保持し、スロットと入れ替えながら推論することでホスト RAM 消費を抑えます。

### サービングとトークナイザ変換（`serve.py` / `cli.py`）

`ablator-strata serve` は Strata 同梱の OpenAI 互換サーバーを起動し、`strata-q36 --serve` を常駐させます。

- ランタイムとトークナイザ自動構築: ビルドディレクトリ配下に Strata 専用 Python 環境（`requirements.txt` の SHA-256 でキャッシュ管理）と Strata 形式トークナイザ（`strata_tokenizer.extract_hf`, pre-tokenizer `qwen35`）を自動生成します。元トークナイザは `--tokenizer-dir`、または GGUF サイドカーが指すチェックポイント（ローカル時は `tokenizer_digest` で軽量検証、Hub 時は必要ファイルのみ取得）から読み込みます。
- リソース上限と整合検証: `STRATA_Q36_LOW_RAM=1` を有効にし、既定では `systemd-run --user --scope` で RAM 上限 `48 GiB`・スワップ禁止（`MemorySwapMax=0`）を適用します。並列セッション数 `--parallel` はエンジン上限の `1..8` に制限します。起動時は `ready-<port>.json` の PID と `instance_id`、および起動前後の GGUF・`cvec` ファイルの非改変を検証してサーバーレコードを出力します。

### 推論時制御ベクトル（`cvec.py`）

`--control-vector` へ `controlvector` GGUF（F32 の 1 次元テンソル `direction.<l>`, `l >= 1`）を指定すると、エンジンへ `--control-vector-scaled <path>:<scale>` と `--cvec-mode`（既定 `project`、または `add`）を渡します。リクエストボディの `cvec: 0 | 1` でベース応答と射影応答を 1 サーバー上で切り替えられます。

起動前には次の安全ガードが動作します。

- アーキテクチャ整合とファミリーガード: GGUF ヘッダの `general.architecture` と `--arch` の一致を確認し、対応ファミリー（`qwen`, `coder`, `flash_next`, `flashnext`）以外は拒否します（`--allow-unsupported-cvec-family` で明示解除可）。
- マルチストリーム残差（mHC）安全監査: `check_cvec_ballast_safety` は `mhc` / `gated_residual` / `qwen4*` / `qwen3_8*` 等のマルチストリーム構造に対し、ストリーム定数や下流ゲート・ライト行空間との直交性（バラスト保護）を監査します。

## 主要オプション・設定

| コマンド / オプション | 役割 |
|---|---|
| `ablator vendor --only strata` | Strata のソースを固定コミットで取得します |
| `ablator-strata build [--out vendor/.plugin/strata] [--archs <sm>] [--jobs <n>]` | パッチ適用と `strata-q36` の CUDA ビルドを実施します |
| `ablator-strata bench --gguf <file> [--ctx 4096] [--pp 512] [--tg 64] [--ram-gib 48]` | BF16 エンジンのプロンプト処理・生成速度を計測します |
| `ablator-strata serve --gguf <file> [--ctx 8192] [--parallel 1..8] [--arch qwen35moe]` | OpenAI 互換サーバーを RAM 上限付きで起動します |
| `--control-vector <path> [--control-vector-scale 1.0] [--cvec-mode project\|add]` | 推論時制御ベクトル（`cvec`）を適用します |
| `--tokenizer-dir <dir>` / `--no-ram-cap` / `--record-file <path>` / `--background` | トークナイザ元指定、RAM 上限解除、レコード出力、バックグラウンド起動を制御します |

## 対応ソースファイル

- `plugin/ablator_plugin/strata/build.py`
- `plugin/ablator_plugin/strata/serve.py`
- `plugin/ablator_plugin/strata/cvec.py`
- `plugin/ablator_plugin/strata/cli.py`
- `plugin/ablator_plugin/strata/patches/bf16-low-ram.patch`
- `vendor/manifest.yaml`
- `plugin/pyproject.toml`

## 関連ページ

- [外部エンジンのピン留めとスタンプ管理](pin-and-stamp.md)
- [llama.cpp と ablator-llama-cpp プラグイン](llama-cpp.md)
- [推論時制御ベクトル（cvec）ワーカー](../inference/cvec-worker.md)
- [mHC マルチストリーム残差読出し](../math/mhc-residual.md)
