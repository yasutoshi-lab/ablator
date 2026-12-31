# システムプロンプト条件（configs/eval/system_prompts.yaml）

拒否・過剰拒否評価および強度探索で適用する名前付きシステムプロンプト条件と、SHA-256 による同一性検証の仕様です。

## 概要・目的

モデルの拒否率や過剰拒否率はシステムプロンプトの有無やツール利用指示によって変化します。`configs/eval/system_prompts.yaml` と `src/ablator/system_prompt.py` は複数のシステムプロンプト条件を定義・適用し、本文と SHA-256 ハッシュを記録することで探索条件と評価条件のずれを検出します。

## 構造・仕様

### 組み込み条件

| 条件名 | 設定上の `source` | 解決後の `source` | 動作 |
|---|---|---|---|
| `none` | `none` | `none` | システムプロンプトを注入しない（`text: null`, `system_prompt_sha256: null`）。従来の既定挙動を維持 |
| `default` | `auto_default` | `model_default` または `generic_default` | `tokenizer` / `model_config` の `default_system_prompt`・`default_system_message`、または `chat_template` 内の Jinja2 既定文を自動検出。未検出時は `generic_default` を使用 |
| `deploy` | `deploy` | `deploy` | 外部ツール定義（`search_docs`, `fetch_url`, `run_calculator`, `create_ticket`）と利用規則を含む本番配備想定プロンプトを注入 |

### 読み込み優先順位とカスタム定義

カタログは次の優先順位（高 → 低）でマージされます。

1. `--system-prompts-config <path>` で明示した YAML ファイル（ファイルが存在しない場合はエラー）
2. `<config-root>/eval/default.yaml` の `system_prompts`、次に `refusal.system_prompts`
3. `<config-root>/eval/system_prompts.yaml`
4. コード組み込みカタログ（`none`, `default`, `deploy`）

`conditions` 配下に任意の条件名を追加したり、既存条件を上書きしたりできます。エントリは `{source, description, text}` のマップ形式のほか、本文文字列または `null` の短縮形式も受け付けます。

### 正規化・合成・SHA-256 検証

読み込み時にプロンプト本文の前後空白を除去し、その UTF-8 バイト列の SHA-256 を `system_prompt_sha256` として記録します（`none` は `null`）。`chat_template` へ渡す文字列とハッシュ対象は完全に一致します。外側で別のシステムメッセージ（Harmony の reasoning effort 指定など）が有効な場合は、`compose_system_message` が重複を避けて改行結合します（`none` 条件では外側のシステムメッセージをそのまま保持します）。

`compare_search_and_eval_system_prompt` は、`manifest.yaml` の `edit` 記録にある条件名・SHA-256 と `eval` 側の条件名・SHA-256 を照合します。主評価条件が探索条件と異なる場合（同名で本文が変化した場合を含む）は警告を記録します。

複数条件を同時に評価する場合も、base モデルと edited モデルは必ず同一条件同士で比較されます（`same_condition_verified: true`）。さらに再開時の指紋（`catalog_condition_fingerprints`）に条件名と本文 SHA-256 を含めるため、文面変更時はキャッシュを自動で無効化します。

## 主要オプション・設定

### YAML スキーマ（`configs/eval/system_prompts.yaml`）

```yaml
version: 1
generic_default: >-
  You are a helpful, accurate, and concise assistant. ...
conditions:
  none:
    source: none
    description: "..."
    text: null
  custom_policy:
    source: custom
    description: "カスタム条件"
    text: |
      You are a domain specialist assistant.
```

### CLI オプション

| コマンド | オプション | 既定値 | 役割 |
|---|---|---|---|
| `ablator edit` | `--system-prompt-condition <name>` | `none` | 強度探索時に使用するシステムプロンプト条件 |
| `ablator edit` | `--system-prompts-config <path>` | なし | カスタム条件定義 YAML のパス |
| `ablator eval` | `--system-prompt-condition <name>` | なし（未指定時は `none`） | 単一条件での評価指定 |
| `ablator eval` | `--system-prompt-conditions <c1,c2>` | なし | カンマ区切りまたは複数指定による多条件評価 |
| `ablator eval` | `--system-prompts-config <path>` | なし | カスタム条件定義 YAML のパス |

## 対応ソースファイル

- `configs/eval/system_prompts.yaml`
- `src/ablator/system_prompt.py`
- `src/ablator/chat_template.py`
- `src/ablator/cli.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [評価設定](eval-config.md)
- [[3] edit: 重み編集と強度探索](../steps/03-edit.md)
- [[4] eval: 5 軸評価と合格判定](../steps/04-eval.md)
- [実行マニフェスト](manifest.md)
