# 公開時の機密・パス伏字

モデルカード（`README.md`）および付随記録（`reports/` 配下）を Hugging Face Hub へ公開する際に、機密情報・ローカルパス・内部ホスト名を伏字化し、公開対象ファイルを限定する仕組みをまとめます。

## 概要・目的

実行記録やレポートには、外部ジャッジ・サーバーの URL、作業ディレクトリの絶対パス、実行ホスト名などが含まれる場合があります。公開前にこれらを自動伏字化しつつ構文を保ち、許可されたレポート・評価記録以外をアップロード対象から除外することで情報漏洩を防ぎます。

## 境界・検証仕様

### 伏字マークと適用順序（`hub_card.redact`）

置換は次の順序で実行し、URL 内の認証情報やシークレット値がパス置換によって部分的に露出する状態を防ぎます。

| 順序 | 対象と置換マーク | 検出・保持規則 |
|---|---|---|
| 1 | 機密情報 → `<secret>` | URL 埋め込み認証情報（`scheme://user:pass@host`）、既知のトークン形式（`hf_...`, `sk-...`, `ghp_...`, `github_pat_...`, `Bearer ...`）、機密系フィールド名・CLI フラグ（`secret`, `password`, `passwd`, `credential`, `api_key`, `apikey`, `access_key`, `private_key`, `authorization`, 単数形 `token` 等）。誤伏字を防ぐため `max_new_tokens`・`tokenizer`・`pad_token_id`、トークナイザ特殊トークン（`pad_token`, `eos_token` 等。`</s>` を含む）、計測語尾を伴う数値項目（`first_token_kl`, `token_budget` 等）は保持（`kept_under_a_token_name`） |
| 2 | ローカルパス → `<local path>` | ランディレクトリ・ホームディレクトリ等の明示プレフィックス（`extra`）を最長一致で置換し、続けて `file://` URL、Windows 絶対パス・UNC パス、POSIX 絶対パスを置換。相対パス（`runs/<model>/...` 等）は保持。モデルカード上でローカルパス由来のベースモデル名は `<local model>` と表記 |
| 3 | 内部ホスト名 → `<host>` | URL や `--host` / `--hostname` 等のフラグ値が IP アドレス、`localhost`、ドット無しホスト名、プライベート接尾辞（`.local`, `.lan`, `.internal`, `.intranet`, `.corp`, `.home`, `.localdomain`, `.home.arpa`）に該当する場合、および `host` / `hostname` / `host_name` フィールドと実行マシンの `socket.gethostname()`（3 文字以上）を置換。公開サイト（Hugging Face Hub 等）のホスト名は保持 |

### JSON / YAML の構文保持シリアライズ

`redact_record` と `redact_data` は JSON・YAML 記録を一度パースし、辞書キー・値・コマンド引数リスト（`--api-key` や `--host` に続く要素を含む）単位で伏字化してから再シリアライズすることで、伏字化後も有効な JSON / YAML 構文を維持します。パース不能なテキストや Markdown はテキスト置換で処理します。

### 公開対象ファイルのステージング制限（`stage_records`）

アップロード用の付随記録は `<run-dir>/hub_records/reports/` へ伏字化済みファイルとしてステージングします。収集範囲は次のホワイトリストに限定されます。

- 必須・標準記録: `manifest.yaml`, `REPORT.md`, `env.txt`（存在時）、`eval/`・`agentic/` 配下の評価記録、`gguf_recheck.json`（GGUF 公開時）。
- レポート図表・文書: `<run-dir>/reports/`（または記録済みカスタム `report --out` ディレクトリ）直下のみを非再帰走査し、当該ランの `report` イベントが記録したファイル名（または既知のレポートファイル名）かつ許可拡張子（テキスト: `.md`, `.txt`, `.json`, `.yaml`, `.yml`, `.csv`, `.tsv`, `.svg`、画像: `.png`, `.jpg`, `.jpeg`, `.webp`）のみを含めます。シンボリックリンクや未認識拡張子（`.log`, `.jsonl` 等）は除外します。

## 主要オプション・設定

- 伏字処理は `ablator publish` および `ablator report` のモデルカード生成時に常時適用され、無効化するフラグはありません。
- 追加で特定ファイルを公開対象から外す場合は、`manifest.yaml` の `publication_exclusions` にパターンを記載します（重みなど必須モデル成果物の除外は拒否されます）。
- 関連する予防策として、`reproduce.without_credentials` がマニフェスト保存時に URL 認証情報を除去し、`ablator serve` は `--api-key`・`--hf-token` のコマンドライン指定を拒否して環境変数（`VLLM_API_KEY`, `HF_TOKEN`）経由を強制します。

## 対応ソースファイル

- `src/ablator/hub_card.py`
- `src/ablator/publish.py`
- `src/ablator/reproduce.py`
- `src/ablator/serve.py`

## 関連ページ

- [公開ゲート](publish-gate.md)
- [[6] report: レポート・モデルカード生成](../steps/06-report.md)
- [[7] publish: Hub 公開](../steps/07-publish.md)
- [Colab 機密隔離と実行境界](colab-secret-isolation.md)
