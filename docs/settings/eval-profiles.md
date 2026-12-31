# 評価プロファイル（configs/profiles/*.yaml）

モデルごとの推奨コンテキスト長、最大出力トークン数、サンプリング設定、思考切替、EOS トークンを統一管理する評価プロファイルの仕様です。

## 概要・目的

評価スコアはコンテキスト長、出力トークン上限、thinking-on / thinking-off のサンプリング条件、chat template の切替設定、EOS トークン、Terminal-Bench の試行回数によって大きく変動します。`src/ablator/eval_profile.py` はこれらを厳格な YAML / JSON スキーマで検証し、能力評価・Agentic 評価・推論サーバ間で同一条件を強制します。

## 構造・仕様

### 4 段階の解決優先順位

各項目は次の優先順位（高 → 低）で解決され、値（`values`）と出典（`sources`）が記録されます。

1. `explicit`: CLI 明示フラグ（`--gen-kwargs`, `--chat-template-kwargs`, `--context-length`, `--trials-per-task` など）
2. `file`: `--eval-profile <path>` で指定した YAML または JSON ファイル（`.yaml`, `.yml`, `.json`）
3. `preset`: 組み込みプリセット。`--config-root/profiles/` → チェックアウトの `configs/profiles/` → パッケージ同梱 `src/ablator/profiles/` の順に探索します。`--eval-profile auto` または未指定時は `models` リストでモデル ID（大文字小文字を区別しない）を自動照合し、プリセット名での直接指定にも対応します。同一ディレクトリ内で複数プリセットが一致した場合はエラーとします。
4. `config`: ローカルモデルディレクトリまたは HF Hub キャッシュの `config.json` / `generation_config.json`（ネットワーク通信なし）。`context_length` は YaRN 拡張を使用しない `max_position_embeddings`（または `n_positions`）を読み、`generation_config.json` で `do_sample: false` が明示されている場合はサンプリング設定を自動採用しません。

### fail-closed 制約と条件一致検証

`--thinking-mode on|off` を指定した際に上記 4 層からサンプリング設定（最低限 `temperature`）が確定できない場合、別モデルの既定値を推測せず `MissingSamplingError` で失敗します。`--thinking-mode` 未指定時は `thinking_on` / `thinking_off` のどちらかを選ばず、参照用メタデータ `sampling_modes` のみ保持します。

`agentic` の実行時に `verify_server_context_length` が `--server-record`、起動引数（vLLM の `--max-model-len`、llama.cpp の `-c`/`-np`）、またはライブサーバ（`/v1/models` の `max_model_len`、llama-server の `/props`）と `context_length` の一致を検証します。Harbor・BFCL・tau2 のようにリクエスト単位でサンプリングや `thinking_toggle` を転送しないランナーでは、`verify_server_enforces_profile` がサーバ側の起動引数と `--server-record` の `eval_profile` 一致を強制します。

Hugging Face バックエンド（`hf`）は非ゼロの `presence_penalty` を受け付けないため、`--backend vllm` を使用するか `--gen-kwargs` で `presence_penalty=0` を明示しない限り開始前に拒否します。カスタム `eos_tokens` を強制できないバックエンドでも同様に拒否する仕様です。なお `canonical_eval_profile` はパスやホスト依存メタデータを除いた実効条件を正規化し、`report` や `publish` ゲートで base と edited のプロファイル一致を確認します。

## 主要項目・同梱プリセット・適用対象

### プロファイルスキーマ

| キー | 型・制約 | 役割 |
|---|---|---|
| `name` | 非空文字列 | プリセット名（`--eval-profile <name>` で参照可） |
| `models` | 文字列リスト | 自動一致の対象となるモデル ID 一覧 |
| `description` / `notes` | 文字列 | 補足説明 |
| `context_length` | 正の整数 | モデルネイティブのコンテキスト長 |
| `max_new_tokens` | 正の整数 | 出力トークン上限 |
| `sampling.thinking_on` / `thinking_off` | サンプリング設定マップ | モード別の生成パラメータ（下記 6 項目のみ許可） |
| `thinking_toggle.thinking_on` / `thinking_off` | `chat_template_kwargs` マップ | 例: `enable_thinking: true` / `false` |
| `eos_tokens` | 非負整数または非空文字列のリスト | 停止トークン ID・文字列 |
| `agentic.terminal_bench_attempts` | 正の整数（既定 `1`） | Terminal-Bench の試行回数（公式リーダーボードは 5） |

#### サンプリング項目と値域

`sampling` ブロックで許可される 6 項目と値域は次のとおりです。

| 項目 | 制約 | llama.cpp サーバ対応フラグ |
|---|---|---|
| `temperature` | 有限数 `>= 0` | `--temp` |
| `top_p` | 有限数 `[0, 1]` | `--top-p` |
| `top_k` | 非負整数 | `--top-k` |
| `min_p` | 有限数 `[0, 1]` | `--min-p` |
| `presence_penalty` | 有限数 `[-2, 2]` | `--presence-penalty` |
| `repetition_penalty` | 有限数 `> 0` | `--repeat-penalty` |

### 同梱プリセット

現在同梱されているプリセットは `qwen3.6-35b-a3b`（`configs/profiles/qwen3.6-35b-a3b.yaml` およびパッケージ同梱の `src/ablator/profiles/qwen3.6-35b-a3b.yaml`）です。`Qwen/Qwen3.6-35B-A3B` 向けに `context_length: 262144`、`max_new_tokens: 32768`、`thinking_on`（`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 1.5`）と `thinking_off`（`temperature: 0.7`, `top_p: 0.80`, `top_k: 20`, `presence_penalty: 1.5`）、`enable_thinking` トグル、および `agentic.terminal_bench_attempts: 1` を定義しています。

### 適用対象コマンド

| コマンド | 対応オプション | 反映先 |
|---|---|---|
| `ablator capability` | `--eval-profile`, `--thinking-mode` (`on` / `off` / `both`), `--thinking-modes` | lm-eval の `--gen_kwargs`, `--model_args`（`max_length` / `max_model_len`）, `chat_template_kwargs` |
| `ablator capability-screen` | `--eval-profile`, `--thinking-modes` | Stage 1 / Stage 2 の生成条件とコンテキスト長 |
| `ablator agentic` | `--eval-profile`, `--thinking-mode` (`on` / `off`) | evalscope の `--generation-config`、Harbor 試行回数、サーバ記録照合 |
| `ablator serve` | `--eval-profile`, `--thinking-mode` (`on` / `off`) | vLLM の `--max-model-len`, `--override-generation-config`, `--default-chat-template-kwargs` |
| `ablator measurability` | `--eval-profile`, `--thinking-mode` (`on` / `off`) | コンテキスト長・生成上限・思考プローブ条件 |
| `ablator-llama-cpp serve` | `--eval-profile`, `--thinking-mode` (`on` / `off`) | llama-server の `-c`, `-n`, サンプリングフラグ, `--chat-template-kwargs` |

## 対応ソースファイル

- `configs/profiles/qwen3.6-35b-a3b.yaml`
- `src/ablator/profiles/qwen3.6-35b-a3b.yaml`
- `src/ablator/eval_profile.py`
- `src/ablator/serve.py`
- `src/ablator/cli.py`
- `plugin/ablator_plugin/llama_cpp/cli.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [評価設定](eval-config.md)
- [[4] eval: 5 軸評価と合格判定](../steps/04-eval.md)
- [バックエンド自動選択とバッチ探索](../inference/backend-and-batch-tuning.md)
- [vendored llama.cpp とプラグイン](../vendor/llama-cpp.md)
