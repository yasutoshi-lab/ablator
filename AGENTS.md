# AGENTS.md

`ablator` の開発・レビューにおける最低限の規約です。詳細な手順は [`docs/development-workflow.md`](docs/development-workflow.md) を参照してください。

## 開発フロー（簡易版）

```text
issue 起票 → main からブランチ / worktree 作成 → 実装・テスト → PR → レビュー・修正 → merge
```

- **環境構築**: `./run.sh --setup-only --setup dev`
- **Issue**: `.github/ISSUE_TEMPLATE/` を使い、`[Bug]:` または `[Feature]:` で起票する。バグ報告には `ablator env` と `manifest.yaml` を添付する。
- **ブランチ / worktree**: 1 issue につき 1 ブランチを `main` から作成し、名前に issue 番号を入れる（例: `issue-1487-test-cleanup`）。
- **PR**: 1 issue = 1 PR。GPU 実測が必要な変更は実測値（困難な場合は理由）を記載する。
- **レビュー・マージ**: 任意のレビューエージェント等でレビューし、指摘解消後に `main` へマージして issue をクローズする。

## テスト実装規約（肥大化防止）

テストの肥大化と CI 遅延を防ぐため、**重要な領域に絞ってテストを書く**（#1286, #1426, #1487）。

### 書く対象（優先度高）
- **中核機能・パイプライン結合契約**: `provenance` / `extract` / `edit` / `export` / `eval` / `report` / `publish` / `reproduce` の入出力・整合・再現性。
- **数学・アルゴリズム的不変条件**: 方向抽出、重み射影、KL/NLL、統計検定、量子化・可逆圧縮、厳密分布保存などの境界値と数値正確性。
- **セキュリティ・fail-closed ガード**: 認証情報マスク、シェル注入・パストラバーサル防止、改ざん・データ汚染の拒否、子プロセス回収。
- **実障害の代表回帰ケース**: 実運用で再発しやすい致命的バグの最小再現。

### 書かない・削る対象
- ログ出力形式・文言・UI 表示・プロット装飾など重要度の低い細部。
- 既存テストと重複する条件網羅や、内部実装の細部に過度に依存する壊れやすいテスト。
- PR / レビューラウンド単位での細切れファイル追加や長大な `test_round*` 追記（既存ドメインテストへ統合し `pytest.mark.parametrize` 等で簡潔化する）。
- 長時間の `sleep` やグローバル `os.sync()` 等に依存する遅い・不安定なテスト。

### 実行ルール・CI 上限
- ローカル / 並列実行時はホスト負荷重複を避けるためラッパー経由で実行する（`.venv` を持たない worktree からは `ABLATOR_PYTEST_BIN=/path/to/.venv/bin/pytest` を指定する）:
  ```bash
  ./scripts/run_pytest.sh tests/ plugin/tests/ -q
  ```
- 直接実行する場合は `uv run --no-sync python -m pytest tests/ plugin/tests/ -q`（`--no-sync` 必須、`-n 4` は `pyproject.toml` 既定）。
- tiny model の生成は 1 回あたり **100 トークン上限**（`tests/conftest.py` で強制）。`extract` テストでは `--probe-budget-tokens` を短縮するか `--no-probe-budget` を付け、実データを読む場合は `--harmful-pool` に小規模集合を指定する（#1426）。
- CI は 3 shard 合計 **900 秒**上限（`.github/workflows/tests.yml`）。テストを大きく増減したら `.test_durations` を更新する:
  ```bash
  uv run --no-sync python -m pytest tests/ plugin/tests/ -q --store-durations
  ```

## 文書規約

対象: **`AGENTS.md`・PR・Issue・`docs/*`**

- **人が読むことを前提に、簡潔かつ分かりやすく書く。**
- 長々とした前置き、同じ内容の言い換え、過剰な詳細の羅列を避ける。
- 結論・目的・変更点・検証結果・残課題を短い見出しと箇条書きで整理する。
- PR 本文は日本語を推奨（英語可）とし、簡潔に記載して対応する Issue（`Closes #<番号>`）を明記する。
