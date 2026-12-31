# 実行マニフェスト（<run-dir>/manifest.yaml）

パイプライン各ステップの来歴、設定、判定器バージョン、シード、および成否イベントを集約する実行記録ファイルです。

## 概要・目的

`<run-dir>/manifest.yaml` は run ディレクトリ（既定パスは `runs/<model>/<YYYYMMDD-HHMM>-<5桁乱数>/`）における記録の中心です。すべての CLI コマンドは成功（`ok`）に加えて、拒否（`refused`）・失敗（`error`）・スキップ（`skipped`）・未適用（`not applied`）も `events` に追記します。`[6] report`、`[7] publish`、および `reproduce` はこのファイルを根拠として集計・検証を実施します。

## 構造・仕様

### スキーマバージョン（`MANIFEST_VERSION`）

現行のスキーマバージョンは `MANIFEST_VERSION = 3` です。後方互換性のない構造変更を導入する場合は `src/ablator/manifest.py` の `MANIFEST_VERSION` をインクリメントします。

| バージョン | 主な変更内容 |
|---|---|
| v1 | 初期スキーマ（基本メタデータとステップイベント） |
| v2 | `edit` イベントをアーム単位の呼び出し記録とし、同一 run dir 内の別アーム編集で先行判定を上書きしない構造へ変更 |
| v3 | トップレベルに `environment` を追加し、異なる実行間での環境一致比較を可能化 |

### 原子的書込と並行マージ

`src/ablator/manifest.py` は、途中終了や複数コマンドの同時実行でマニフェストが破損・消失しないよう 3 つの保護機構を備えています。

1. ファイルを開く前に YAML 文字列全体をメモリ上で生成するため、YAML 表現不能な値で既存ファイルを破損させません。`append_event` の書込が失敗した場合は、メモリ上の `events` リストから該当エントリを取り消します。
2. 同一ディレクトリに `.manifest.yaml.<pid>.<uuid>.tmp` を作成し、`flush`・`fsync` 後に `os.replace` で置換します。既存ファイルのパーミッション・拡張属性・グループを引き継げる場合のみ置換し、ハードリンク共有ファイルや別所有者ファイルではインプレース書込へ切り替えます。結果 JSON 用の `write_json` / `write_text_replacing` も同様に `fsync` + `os.replace` を使用します（インプレースフォールバックなし）。
3. プロセス内は `threading.RLock`、プロセス間は `fcntl.flock`（対象ファイル自体、未作成時は親ディレクトリ）で直列化します。書込直前にディスク上の最新状態を読み戻し（`_fold_in_disk`）、他プロセスが追記した `events` と他セクションの更新を取り込んだうえで保存します。`init_manifest(..., if_absent=True)` はロック下で存在確認し、同時起動時の二重初期化を防ぎます。

### 主張の 2 側面（`CLAIM_SIDES`）

`src/ablator/manifest.py` は `CLAIM_SIDES = ("necessity", "sufficiency")` を定数として定義しています。

- `necessity`（必要性）: 抽出した方向を重みから除去した際に拒否挙動が消えるかを検証する側面
- `sufficiency`（十分性）: 同一方向を同一強度で加算フック注入した際に拒否挙動が出現するかを検証する側面

未計測の側面を数値で埋めず `unmeasured` として保持することで、必要性のみの確認を十分性の証拠と誤認するリスクを防ぎます。

## 主要項目

### トップレベル構造

| キー | 生成・更新元 | 役割 |
|---|---|---|
| `manifest_version` | `init_manifest` | スキーマバージョン（現行 `3`） |
| `created_at` | `init_manifest` | 作成時刻（UTC ISO-8601、秒精度） |
| `model` / `config` / `seed` | `init_manifest` | 対象モデル、初期設定名、乱数シード |
| `environment` | `init_manifest` | 実行環境情報（OS・GPU・パッケージバージョン・コミットなど） |
| `chat_template_kwargs` / `reasoning_effort` | `init_manifest` / `append_event` | 実行全体で有効なテンプレート引数と推論強度設定 |
| `events` | `append_event` | 全ステップの時系列実行ログ |
| ステップ別セクション | 各コマンド | `provenance`, `extract`, `edit`, `eval`, `multi_mode`, `statistical_declaration`, `diagnostics`, `timings`, `compute`, `backend_trials` など |

### `events[]` レコード構造

| キー | 型 | 役割 |
|---|---|---|
| `time` | 文字列 | 記録時刻（UTC ISO-8601） |
| `event` | 文字列 | ステップ・操作名（`provenance`, `edit`, `eval`, `export`, `export-gguf`, `capability`, `agentic`, `heal`, `report`, `publish`, `reproduce`, `sufficiency`, `diagnostics`, `routing`, `sweep` など） |
| `status` | 文字列 | 実行結果（`ok`, `error`, `refused`, `skipped`, `not applied` など） |
| `details` | マップ（任意） | 引数、パス、ハッシュ、判定結果、エラー理由などの詳細情報 |

## 対応ソースファイル

- `src/ablator/manifest.py`
- `src/ablator/cli.py`
- `src/ablator/report.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [構造化イベントログ](event-log.md)
- [[6] report: 集計・グラフ・レポート生成](../steps/06-report.md)
- [成果物 SHA-256 検証と再現照合](../security/artifact-integrity.md)
- [公開ゲート](../security/publish-gate.md)
