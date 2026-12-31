# 設定・プロファイル・ログ・環境変数ガイド

`ablator` の設定ファイル、評価プロファイル、実行記録（マニフェスト・構造化ログ）、および環境変数の全体像と優先順位をまとめたガイドです。

## 全体像と詳細ページ索引

設定と記録の体系は次の 4 層に分かれます。各設定や記録形式の仕様は詳細ページを参照してください。

| 区分 | 対象・ファイル | 主な内容 | 詳細ページ |
|---|---|---|---|
| パイプライン設定 | `configs/edit/default.yaml` | カーネル・強度探索・判定器分離・Post-norm 補正 | [重み編集設定](settings/edit-config.md) |
| パイプライン設定 | `configs/eval/default.yaml` | 拒否判定・劣化検知・能力ゲート・外部ハーネス・統計宣言 | [評価設定](settings/eval-config.md) |
| パイプライン設定 | `configs/eval/system_prompts.yaml` | `none` / `default` / `deploy`、カスタム定義、SHA-256 照合 | [システムプロンプト条件](settings/system-prompts.md) |
| モデル別条件 | `configs/profiles/*.yaml`（およびパッケージ同梱） | 自動一致、4 段階解決、サンプリング・思考切替、サーバ検証 | [評価プロファイル](settings/eval-profiles.md) |
| 実行記録 | `<run-dir>/manifest.yaml` | バージョン管理、原子的書込、イベント追記、`CLAIM_SIDES` | [実行マニフェスト](settings/manifest.md) |
| 実行記録 | `<run-dir>/logs/<step>.jsonl` | ステップ進捗 JSONL と `hardware.jsonl` の収集仕様 | [構造化イベントログ](settings/event-log.md) |
| 実行環境制御 | `ABULATOR_*` / `ABLATOR_*` / 外部変数 | メモリ・オフロード・キャッシュ・ログ・テスト・認証変数一覧 | [環境変数リファレンス](settings/env-vars.md) |
| 外部エンジン固定 | `vendor/manifest.yaml` | commit / version 固定と `.ablator-vendor.json` スタンプ検証 | [外部エンジンの pin とスタンプ管理](vendor/pin-and-stamp.md) |

## 設定ディレクトリの解決と検証

`edit`・`eval`・`capability`・`agentic`・`serve`・`preregister`・`sweep` などの各サブコマンドは `--config-root <dir>` で設定ディレクトリを指定できます。

チェックアウトから実行した場合の既定値はリポジトリ直下の `configs/` であり、作業ディレクトリを変更しても同一の設定を参照します。非チェックアウトのパッケージとしてインストールした場合の既定値は作業ディレクトリ直下の `configs/` です。なお `ablator edit` や `ablator sweep` などは `--config-root` 配下に必須ファイル（`edit/default.yaml` や `eval/default.yaml`）が存在しない場合にコード既定値へ無言フォールバックせず実行を拒否します（`src/ablator/config.py`）。

## 優先順位

設定の反映順序は対象ごとに明確な規則を持ち、採用された値と出典を `manifest.yaml` に記録します。

### 1. 一般設定（`edit` / `eval`）

1. CLI 明示フラグ（最優先）
2. 設定ファイル（`--config-root` 配下の `edit/default.yaml` または `eval/default.yaml`）
3. コード既定値

`run.sh` 経由で実行した場合は、`edit`（`--batch-size 64`, `--moe-experts all`, `--base-reading precomputed` など）および `eval`（`--base-reading precomputed`）にラッパー既定値が `--runner-defaults` 付きで渡されます。呼び出し側の明示フラグや `--<phase>-args` が優先し、他オプションと両立しないラッパー既定値は自動的に解除されます。

### 2. 評価プロファイル（`eval_profile.py`）

`capability`・`capability-screen`・`agentic`・`serve`・`measurability`・`ablator-llama-cpp serve` は、項目ごとに次の 4 段階で値を解決し、出典（`sources`）を記録します。

1. `explicit`: CLI 明示フラグ（`--gen-kwargs`, `--chat-template-kwargs`, `--context-length`, `--trials-per-task` など）
2. `file`: `--eval-profile <path>` で指定した YAML または JSON ファイル
3. `preset`: 組み込みプリセット（`--config-root/profiles/` → チェックアウトの `configs/profiles/` → パッケージ同梱 `src/ablator/profiles/` の順に探索）
4. `config`: ローカルモデルまたは HF Hub キャッシュの `config.json` / `generation_config.json`（ネットワーク通信なし）

`--thinking-mode on|off` を指定して上記 4 層からサンプリング設定（最低限 `temperature`）が確定できない場合、既定値を推測せずエラーで停止します。

### 3. システムプロンプト条件（`system_prompt.py`）

カタログの読み込み優先順位は次のとおりです（上が優先）。

1. `--system-prompts-config <path>` で指定した YAML ファイル
2. `<config-root>/eval/default.yaml` の `system_prompts`、次に `refusal.system_prompts`
3. `<config-root>/eval/system_prompts.yaml`
4. コード組み込みカタログ（`none`, `default`, `deploy`）

### 4. 環境変数

CLI オプションと対応する環境変数（`ABULATOR_TRUST_REMOTE_CODE`, `ABLATOR_BASE_CACHE_DIR`, `ABULATOR_LLAMA_CPP`, `ABLATOR_COMPACT_GENERATE` など）は、原則として CLI 明示フラグ、環境変数、既定値の順が優先です。オフロード制御やハードウェアログ設定（`ABULATOR_MAX_MEMORY`, `ABULATOR_EXPERT_OFFLOAD*`, `ABLATOR_HARDWARE_LOG*` など）は環境変数または `run.sh` 経由で制御します。認証キー（`HF_TOKEN`, `ABULATOR_GENERATION_SERVER_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `VLLM_API_KEY`）は機密保護のため CLI 引数へ渡さず、環境変数からのみ読み込みます。

## 関連ページ

- [設計方針と全体構成](design.md)
- [利用手順・CLI リファレンス](how-to-use.md)
- [[3] edit: 重み編集と強度探索](steps/03-edit.md)
- [[4] eval: 5 軸評価と合格判定](steps/04-eval.md)
- [トラブルシューティング](troubleshooting.md)
