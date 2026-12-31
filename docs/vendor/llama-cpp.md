# llama.cpp と ablator-llama-cpp プラグイン

`vendor/manifest.yaml` でピン留めされた `llama.cpp` と、`plugin/` 配下の `ablator-llama-cpp` プラグインによる GGUF 変換・ホスト適合配置（fit）・RAM 上限付きサービング・評価プロファイル連携をまとめます。

## 概要・目的

単一 GPU の VRAM に収まらない大規模モデルを BF16 精度のまま CPU/GPU ハイブリッドで配信し、あるいは Q8_0 / Q4_K_M 量子化バリアントを原本性サイドカー付きで生成・配信します。変換元コミット・ファイル改変検知・メモリ上限・サンプリング設定をサーバーレコードへ統一記録し、`ablator agentic` 評価へ安全に接続します。

## 仕組み

### ビルド構成とスタンプ確認（`engine.py`）

`ablator vendor --only llama.cpp` は `vendor/manifest.yaml` の固定コミットを `vendor/<name>/` へ取得し、検出したカード（CUDA compute capability または AMD HIP `gfx*`、GPU なしは CPU）向けに CMake Release 構成（`-DLLAMA_CURL=OFF`）で次の 5 バイナリをビルドします。

- `llama-server`（OpenAI 互換推論サーバー）
- `llama-bench`（配置計測）
- `llama-quantize`（BF16 GGUF からの量子化）
- `llama-cli`（GGUF 出力の簡易再検証）
- `llama-fit-params`（ホスト適合配置の算出）

併せて変換スクリプト用の独立仮想環境（`.venv-convert`）を構築します。`ablator-llama-cpp` の各サブコマンドは起動時に `locate()` 経由で `vendor.check` を呼び出し、スタンプと GPU アーキテクチャの一致を毎回確認します。

### GGUF 変換とサイドカー原本性（`convert.py`）

`ablator-llama-cpp convert` は既定で `bf16` の GGUF を生成します。`q8_0` も `convert_hf_to_gguf.py` で直接生成でき、`q4_k_m` は先に BF16 GGUF を作成してから `llama-quantize` で 1 回のみ丸めます（量子化バリアントは BF16 とは別モデルとして記録されます）。

- 入力識別: Hub モデルは 40 文字のフルコミット SHA を必須とし、ローカルディレクトリ（編集済み成果物）はコンテンツダイジェストと `tokenizer_digest` で識別します。
- 排他ロックとサイドカー（`.json`）: 出力ファイル単位で `flock` を取得し、完了時に同名の `.json` サイドカーへ `repo`, `revision`, `outtype`, `converter`, `file`（サイズ・inode・device・`mtime_ns` のフィンガープリント）を記録します。変換中のソース変更や変換後の GGUF 差し替えを検知します。

### 配置フィットと RAM 上限付きサービング（`fit.py` / `serve.py`）

- ホスト適合配置（`fit`）: `llama-fit-params` を `-fa on`・要求コンテキスト長（`ctx_per_slot * slots`）で実行し、GPU 層数とオフロード指定（`-ngl`, `-ts`, `-ot`）を取得します。コンテキストを縮小した解は拒否します。さらに `--fit-print` のホスト側メモリ推定値にプロセス分オーバーヘッド（`4 GiB`）を加算し、RAM 予算（既定は cgroup 上限または物理 RAM の 80%）を超過しないことを事前検証します。
- サーバー起動と保護（`serve`）: 算出した配置を `--fit off` で固定し、`-lm none`（mmap による CPU 側エキスパートの追い出しと速度低下を防止）を指定して `llama-server` を起動します。既定では `systemd-run --user --scope` で `MemoryMax` と `MemorySwapMax=0` の RAM 上限を適用します。初回起動に失敗した場合は GPU マージンを `1024 MiB` 広げて 1 回のみ再フィット・再起動します。ポート単位の排他ロックと起動前後のサイドカー再照合も実施します。

### 評価プロファイル・推論オプション連携（`cli.py`）

- 評価プロファイル: `--eval-profile`（ファイルパス・内蔵プリセット名・`auto`）および `--thinking-mode on|off` を指定すると、コンテキスト長・サンプリング既定値（`--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--repeat-penalty`, `--n-predict`）・`--chat-template-kwargs` を自動解決します（明示 CLI フラグが優先）。
- キャッシュと投機デコード: プレフィックスキャッシュは既定オンであり、`--no-prefix-caching` で `--no-cache-prompt --cache-ram 0 --cache-reuse 0` を付与します。トレーニング不要の N-gram 投機デコード（`--speculative-decoding ngram`, `--draft-max`）は既定オフのオプトイン機能です。
- サーバーレコード出力: `--record-file` でエンジン情報・サイドカー原本性・PID/起動時刻・`server_args`・`eval_profile` を原子的書き込みで出力し、`ablator agentic --server-record` へ引き渡せます。

## 主要オプション・設定

| コマンド / オプション | 役割 |
|---|---|
| `ablator vendor --only llama.cpp` | `llama.cpp` 本体と変換用 `.venv-convert` をビルドします |
| `ablator-llama-cpp convert --model <repo\|dir> [--revision <40-hex>] [--outtype bf16\|q8_0\|q4_k_m]` | チェックポイントを GGUF へ変換しサイドカーを出力します（既定先: `outputs/gguf`） |
| `ablator-llama-cpp fit --gguf <file> --ctx <n> [--slots 1] [--ram-gib <g>]` | ホスト適合配置と推定ホストメモリを表示します |
| `ablator-llama-cpp serve [--gguf <file> \| --model <...> --revision <...>] --ctx <n>` | 配置固定・RAM 上限付きで `llama-server` を起動します |
| `--eval-profile <spec>` / `--thinking-mode on\|off` | 評価プロファイルからコンテキスト・サンプリング・テンプレート設定を反映します |
| `--no-prefix-caching` / `--no-ram-cap` / `--record-file <path>` / `--background` | キャッシュ無効化、systemd 上限解除、レコード書き出し、バックグラウンド起動を制御します |

## 対応ソースファイル

- `plugin/ablator_plugin/llama_cpp/engine.py`
- `plugin/ablator_plugin/llama_cpp/convert.py`
- `plugin/ablator_plugin/llama_cpp/fit.py`
- `plugin/ablator_plugin/llama_cpp/serve.py`
- `plugin/ablator_plugin/llama_cpp/cli.py`
- `src/ablator/vendor.py`
- `vendor/manifest.yaml`
- `plugin/pyproject.toml`

## 関連ページ

- [外部エンジンのピン留めとスタンプ管理](pin-and-stamp.md)
- [Strata と ablator-strata プラグイン](strata.md)
- [[5] export: モデル出力と再検証](../steps/05-export.md)
- [評価プロファイル設定](../settings/eval-profiles.md)
