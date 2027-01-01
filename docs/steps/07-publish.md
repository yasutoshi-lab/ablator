# [7] publish: 公開ゲート検証と Hub アップロード

公開ゲート（評価合格・監査・SHA-256・GGUF 再検証）と機密伏字を適用したうえで、編集済み重み・モデルカード・詳細レポートを Hugging Face Hub へアップロードする最終ステップです。

## 目的

- 評価未達・未監査・改ざん・陳腐化した成果物が外部へ流出するのを公開ゲートで防ぎます。
- 取り消しが難しい公開操作の誤爆を防ぐため、既定を private リポジトリとし、public 公開には明示フラグと Hub からの可視性二重確認を必須にします。
- ローカルファイルパス・ホスト名・プライベート IP・API キー・認証トークンなどの機密情報をアップロード前に自動伏字処理します。
- `README.md`・編集済み重み・伏字処理済みの `reports/` 一式を統一レイアウトで Hub リポジトリへアップロードし、アップロード後のコミット SHA と全ファイル SHA-256 を `manifest.yaml` へ記録します。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `<run-dir>/manifest.yaml`・`<run-dir>/artifacts/`（または `--gguf` 時は `<run-dir>/artifacts-gguf/`）・`<run-dir>/reports/`・`eval/`・`agentic/` | 検証済みの成果物と評価・レポート記録 |
| 中間生成 | `<run-dir>/hub_records/` | 機密・パス・ホスト名を伏字処理したアップロード用のステージング領域 |
| 出力（Hub） | `<account>/<base>-Abliterated`（GGUF 時は `<account>/<base>-Abliterated-GGUF`、`--repo` で変更可） | 下記アップロード構成一式 |
| 出力（記録） | `<run-dir>/manifest.yaml` | `publish` イベント（ゲート結果、可視性の要求値と実応答、Hub コミット SHA、全アップロードファイルの SHA-256、伏字件数） |

### Hugging Face Hub へのアップロード対象

| リポジトリ内パス | 内容 |
|---|---|
| `README.md` | 正規モデルカード（伏字適用済み・ベースカード継承メタデータ付き） |
| リポジトリ直下の重みファイル | 通常時は `<run-dir>/artifacts/` 配下の BF16 `.safetensors`・設定・tokenizer 等。`--gguf` 時は `<run-dir>/artifacts-gguf/*.gguf` |
| `reports/` | 伏字適用済みの `REPORT.md`・`manifest.yaml`・`env.txt`・`report` イベントが記録した表と `*.png` 図表・`eval/*`・`agentic/*`（未登録の拡張子や無関係なファイル、および `publication_exclusions` 対象の拒否方向ベクトル・生生成ログは除外） |

## 公開ゲート・可視性二重確認・機密伏字

### 4 つの公開ゲート

`src/ablator/publish.py`（`gates`）はアップロード前に次のゲートを独立に検証します。通常実行および `--public` では、記録が欠けている項目も「通過」とみなさず読み取り不可として拒否する仕様です。一方、`run.sh` 既定の `--auto-private` では `artifact` ゲートのみ必須とし、他ゲートの未達や読み取り不可は `relaxed_gates` として警告・記録したうえで非公開アップロードを継続します。

| ゲート | 検証内容 |
|---|---|
| `eval_decision` | 記録済みの基準に対する評価合格を Wilson 信頼区間の慎重な側で検証。マルチモード run では全モードの合格と欠損なしを要求 |
| `large_audit` | 配布前最終監査である `large`（10,000 件以上）の監査実施とアーム帰属を検証。`--agreement-floor` 指定時は 2 ジャッジ間の kappa 下限も判定 |
| `artifact` | 全成果物ファイルの SHA-256 を保存イベントの記録と照合し、後続の編集・失敗書き込み（`export-gguf` 失敗を含む）による陳腐化や symlink・未知ファイルの混入がないことを確認 |
| `gguf_recheck`（GGUF 時のみ） | すべてのアップロード対象 `.gguf` に計測済みの `gguf_recheck.json` 記録があり、Bonferroni フロア超えの拒否再出現・変換経路回帰・目標超過・退化悪化がないことを検証 |

### `--auto-private` と通常 / `--public` 公開の違い

| 項目 | `--auto-private`（`run.sh` 既定） | 通常実行（既定 private） | `--public`（公開） |
|---|---|---|---|
| 可視性 | private 固定（`--public` 併用は終了コード `2` で拒否） | private | public（明示必須） |
| 必須ゲート | `artifact` のみブロック（他ゲート未達は `relaxed_gates` として警告・記録し継続） | 全ゲート必須 | 全ゲート必須 |
| 未認証・権限不足・既存リポジトリ衝突時 | 終了コード `0` で安全にスキップし理由を記録 | エラー終了（終了コード `1`） | エラー終了（終了コード `1`） |
| GGUF の扱い | 既定は BF16 のみ対象（`run.sh --gguf` 指定時は `--gguf` を引き継ぎ GGUF を対象化） | `--gguf` 指定時（または `artifacts/` が GGUF のみ保持時）に GGUF 公開 | `--gguf` 明示指定で GGUF 公開 |

`run.sh` 実行時に `--publish-args` で `--public`・`--repo`・`--agreement-floor`・`--gguf` を明示指定した場合、`--auto-private` は自動付与されず通常の厳格な公開ゲートが適用されます。

いずれのモードでも、アップロード直前に Hub API からリポジトリの実可視性を読み戻して二重確認します。要求した可視性と Hub 側の実可視性が一致しない場合（例: 既存の public リポジトリへ private 指定でアップロードしようとした場合）や、既存ファイルが既に存在するリポジトリへの上書きは、最初のファイルを送信する前に拒否します。

### 機密・パス・ホスト名の伏字

`src/ablator/hub_card.py`（`redact` / `redact_data`）は `README.md` と `reports/` 配下のテキストを走査し、次の情報を自動マスクします。

- 絶対パス（Unix / Windows / `file://` URL）→ `<local path>`
- 実行ホスト名・プライベート IP・ローカルサフィックス（`.local`・`.internal` 等）→ `<host>`
- API キー・認証トークン（`hf_*`・`sk-*`・`ghp_*`・`Bearer ...`）・URL 内認証情報・認証系フラグ値 → `<secret>`

一方で、`first_token_kl` や `max_new_tokens` などの数値計測項目および `pad_token`・`eos_token` などの tokenizer 特殊トークンフィールドは誤マスクしないよう保持されます。

## 主要コマンド・設定

```bash
# run.sh の全段実行では既定で [7] publish（--auto-private）が自動実行される
./run.sh Qwen/Qwen2.5-0.5B-Instruct

# run.sh で自動プライベートアップロードを無効化する場合
./run.sh Qwen/Qwen2.5-0.5B-Instruct --no-publish

# 公開ゲートを全検証して private リポジトリへ手動アップロード
uv run --no-sync ablator publish \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001

# すべての公開ゲート通過後に public 公開する場合
uv run --no-sync ablator publish \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 --public

# GGUF を明示的に公開する場合（事前に export --gguf または convert-gguf が必要）
uv run --no-sync ablator publish \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 --gguf
```

| オプション | 既定値 | 説明 |
|---|---|---|
| `--run-dir` | 必須 | 公開対象の run ディレクトリ（ベースモデル ID は `manifest.yaml` から自動取得） |
| `--repo` | `<account>/<base>-Abliterated`（GGUF 時は `-GGUF` 付与） | アップロード先の Hugging Face リポジトリ ID |
| `--public` | オフ | public リポジトリとして公開（未指定時は private） |
| `--auto-private` | オフ | `run.sh` 用の自動 private 公開モード（`--public` と併用不可） |
| `--gguf` | オフ | `artifacts-gguf/` の GGUF ファイルを公開対象に指定 |
| `--arm` | `None` | 複数アームを含む run で公開ゲート対象のアームを指定 |
| `--agreement-floor` | `None` | `large_audit` ゲートで要求する 2 ジャッジ間の最小 Cohen's kappa |

## 次ステップ前の確認点

- `publish` イベントの `status` が `ok` であり、`hub.visibility_read_from_the_hub` が意図した可視性（`private` または `public`）と一致していることを確認します。
- `uploaded` のファイル一覧が `files_written_by_this_call` と一致し、`hub.commit` が取得できていることを確認します。
- `--auto-private` 経由で `relaxed_gates` が記録された場合は、public 公開へ切り替える前に未達ゲート（評価基準・large 監査・GGUF 再検証等）をすべて解消したうえで改めてゲートを通過させます。
- Hub 上の `README.md` と `reports/` 内にローカルパス・ホスト名・認証情報が残っていないことを念のため目視確認します。

## 関連ページ

- [前のステップ: [6] report](06-report.md)
- [公開ゲートの詳細仕様](../security/publish-gate.md)
- [機密・パス・ホスト名の伏字仕様](../security/secret-redaction.md)
- [成果物 SHA-256 検証](../security/artifact-integrity.md)
- [Colab 実行時の HF_TOKEN フェーズ隔離](../security/colab-secret-isolation.md)
