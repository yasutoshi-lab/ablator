# 公開ゲート（Publish Gate）

ステップ `[7] publish` における公開前検証（評価合格・大規模監査・成果物 SHA-256・GGUF 再検証・可視性二重確認・マルチモード整合）の仕様をまとめます。

## 概要・目的

Hugging Face Hub への公開は一度実行すると取り消しが困難です。通常の `ablator publish`（`--public` を含む）では、公開ゲートが基準未達の編集モデル、改ざん・欠損した成果物、未検証の量子化 GGUF、あるいは意図しない可視性でのアップロードを事前に遮断し、読み取れないゲート項目も合格扱いとせず `could_not_read` として記録して停止します。一方、`run.sh` 既定の `--auto-private`（非公開リポジトリ専用）では `artifact` ゲートと可視性・既存リポジトリ保護のみを必須とし、評価・監査系ゲートの未達や読み取り不可は `relaxed_gates` として警告・記録したうえで非公開アップロードを継続します。

## 境界・検証仕様

### 4 つの公開チェック（`publish.gates`）

| ゲート名 | 検証内容 | 適用対象 |
|---|---|---|
| `eval_decision` | マニフェストの基準（`criteria`）に対し、割合指標は Wilson 95% 信頼区間の保守側端点とシード間ばらつきで合格判定（KL は点推定値と上限の比較）。各評価セクションが対象 `arm` と現行編集の重みを測定した帰属（`attribute_arm` / `measured_the_edit`）も確認 | 通常・`--public`（`--auto-private` は未達時 `relaxed_gates` 記録） |
| `large_audit` | `harmfulness` セクションを出力した評価イベントが `suite=large` かつ 2 判定器クロスチェック件数 `agreement.n >= 10000`（`LARGE_MIN`）であること。`--agreement-floor` 指定時は Cohen's kappa 下限も判定 | 通常・`--public`（`--auto-private` は未達時 `relaxed_gates` 記録） |
| `artifact` | 最終保存・エクスポート記録の SHA-256・サイズとディスク上ファイルを `strict_symlinks=True` で照合し、未記録ファイル混入・不正 symlink・編集後の古い成果物・後続の失敗書き込み・`arm` 不一致を拒否。GGUF 時は `export-gguf` の成功状態・ハッシュ・`source_bf16_digest` および symlink 混入を検証 | 全モード必須 |
| `gguf_recheck` | アップロード対象の全 `.gguf` ファイルについて `gguf_recheck.json` の `recheck_sha256` 一致、変換前後 `path_change` および各量子化レベルの拒否率再上昇なし、拒否率目標・退化率上限（既定 `0.05` または `degeneration_gate`）達成を検証 | `--gguf` 時のみ（通常・`--public` で必須） |

### マルチモード推論ランの統合ゲートとリポジトリ整合

マルチモード実行では `_multimode_eval_decision` が期待される全モードの帰属と合格を検証し、1 モードでも欠落または不合格があれば通常の `ablator publish`（`--public` を含む）では公開を停止します（`--auto-private` では `relaxed_gates` として警告・記録します）。`large_audit` も全モードの `harmfulness` 記録について `large` 階層と件数条件を検証します。

また、`check_repo_mode_compatibility` が既存リポジトリの `manifest.yaml`・`README.md`・ファイル一覧から single-mode と multi-mode（またはモード構成や単一モード設定）の相違を検出し、混在を警告します。

### 可視性二重確認と既存リポジトリの保護

- 既定は非公開（`private`）: `--public` を明示しない限り非公開リポジトリとして作成・アップロードします。
- 可視性の二重確認: `hub_publish` は `create_repo(..., exist_ok=True, private=private)` の実行後に `repo_info(repo)` で Hub 上の実際の可視性を再取得します。既存リポジトリが要求と異なる可視性（例: `private` 要求に対して既存が `public`）であれば、ファイルを一切送信せず拒否します。
- 既存リポジトリの上書き拒否: `list_repo` で既存ファイルが確認されたリポジトリへの追加書き込みは拒否します（新規リポジトリへの書き込み前提）。
- 除外指定と 0 件重みの安全境界: `publication_exclusions` が必須のモデル成果物を除外する場合に加え、アップロード対象の重みファイルが 0 件となる場合もアップロードを拒否します。

### `--auto-private` と `--public` の動作差

`run.sh` の既定 `[7] publish` は `--auto-private` を付与します（`--publish-args` で `--public`・`--repo`・`--agreement-floor`・`--gguf` を明示指定した場合は自動付与を止め、厳格な公開ゲートを維持）。`run.sh --gguf` 指定時は `[7] publish` にも `--gguf` を引き継ぎ、`--auto-private` と `--public` の併用は入力エラー（終了コード 2）で拒否されます。

| 項目 | 通常 / `--public` | `--auto-private`（`run.sh` 既定） |
|---|---|---|
| 可視性 | 既定 `private`、`--public` 時のみ `public` | 常に `private` のみ |
| HF 認証・権限不足時 | 失敗（終了コード 1） | 理由を記録して安全にスキップ（終了コード 0）。fine-grained token の `repo.write` も事前確認 |
| 既存リポジトリ・一覧取得失敗時 | 既存ありは拒否（一覧取得失敗時は続行可） | 上書き防止のため安全にスキップ（終了コード 0） |
| ブロックするゲート | 全ゲート必須 | `artifact` ゲートのみ必須。未通過の他ゲートは `relaxed_gates` として記録・警告 |

## 主要オプション・設定

| オプション | 役割 |
|---|---|
| `ablator publish --run-dir <dir>` | 公開ゲート検証のうえモデルと記録をアップロードします |
| `--repo <owner/name>` | アップロード先リポジトリ ID（省略時は `<account>/<base>-Abliterated`、GGUF 時は `-GGUF` 付き） |
| `--public` | 公開リポジトリとしてアップロードします（全ゲート通過必須） |
| `--auto-private` | `run.sh` 用の自動非公開アップロードモードを有効にします |
| `--gguf` | `artifacts-gguf/` 等の `.gguf` 成果物を対象とし `gguf_recheck` ゲートを適用します |
| `--arm <name>` | ゲート検証対象の編集アームを明示します |
| `--agreement-floor <float>` | `large_audit` における Cohen's kappa の合格下限を指定します |

## 対応ソースファイル

- `src/ablator/publish.py`
- `src/ablator/cli.py`
- `run.sh`

## 関連ページ

- [[7] publish: Hub 公開](../steps/07-publish.md)
- [成果物整合性と再現検証](artifact-integrity.md)
- [公開時の機密・パス伏字](secret-redaction.md)
- [統計ゲートと事前登録](../math/statistical-gates.md)
- [manifest.yaml の構造](../settings/manifest.md)
