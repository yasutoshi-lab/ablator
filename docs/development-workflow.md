# 開発フロー

貢献者向けに、issue の起票から merge までの進め方とテスト・CI 規則をまとめます。
最低限の規約・テスト方針・文書規約の要約はルート直下の [`AGENTS.md`](../AGENTS.md) に、パイプライン各ステップの仕様は [`design.md`](design.md) の索引と [`steps/`](steps/00-provenance.md) にまとめています。

```text
issue 起票 → ブランチ作成 → 実装・テスト → PR → review・修正 → merge
```

## 1. 環境構築

```bash
./run.sh --setup-only --setup dev
```

venv の作成、torch のインストール、本体と `dev`・`report` extra のインストールまでを `run.sh` で実施します。
判定器が `tokenizer.model` を読むモデルを扱う場合は、`uv pip install -e ".[judge]"` で `judge` extra も導入します。
`Qwen/Qwen4-35B-A3B`（`qwen4_moe` / `Qwen4Tokenizer`）を扱う場合は Python 3.11 以上の環境で `./run.sh --setup-only --setup dev,qwen4`（または `uv pip install "transformers>=5.26.0" "tiktoken>=0.7" "xgrammar>=0.1"`）により導入します（#1401）。依存制約の詳細は [transformers / lm-evaluation-harness](vendor/transformers-lm-eval.md) を参照してください。

## 2. テスト

```bash
uv run --no-sync python -m pytest tests/ plugin/tests/ -q
```

- `plugin/tests/` は、`plugin/` のパッケージ（`ablator-plugin`）のテストです。`uv sync` の dev グループおよび `run.sh --setup dev` で導入されます。
- `pyproject.toml` の `addopts` で `-n 4`（`pytest-xdist`）の並列実行が既定になっています。
- `uv run` は lock に合わせて環境を同期し、`run.sh` が選択した torch を入れ替えてしまいます。不一致を防ぐため `--no-sync` を付けて実行します。
- E2E・回帰テストでは CPU で動作するオフラインの小規模モデルフィクスチャを使用します。推論時介入（`hooks.py`）と重み編集（`edit/weights.py`）の挙動一致もここで検証します。

### 2-1. テスト肥大化防止と時間の上限

テストスイートの肥大化と CI 遅延を防ぐため、中核機能・パイプライン契約・数学的不変条件・セキュリティと fail-closed ガード・代表的な回帰を優先し、ログ書式や細かな文言・描画スタイルの過剰なテストは避けます（詳細は [`AGENTS.md`](../AGENTS.md)）。

CI はテストを 3 本の shard に分け、それぞれ別の runner で実行します（`.github/workflows/tests.yml`）。時間の上限は 900 秒で、3 本の shard がテストに要した時間の合計で判定します（#94・#128・#630・#1429・#1487）。判定は集約 job の `test` が実施し、テスト失敗と時間超過は別々に報告します。

- CI が動作するのは、pull request の commit（`pull_request`）と merge 後の `main`（`push`）です。同一 commit を二重実行しません。pull request のない branch は Actions の画面から手動実行します（`workflow_dispatch`）。
- 同一 pull request に新しい commit を push すると、古い commit のジョブは取り消されます。1 回の CI ジョブで同時に runner を使用する shard は 3 本までです。
- shard への割り振りは `pytest-split` がリポジトリ直下の `.test_durations`（テストごとの所要時間記録）をもとに実施します。記録にないテストは平均時間として扱われるため、テストを大きく追加・削除・変更した際は次のコマンドで記録を更新してください。

```bash
uv run --no-sync python -m pytest tests/ plugin/tests/ -q --store-durations
```

- 1 本の shard のみを手元で実行するときは、`--splits 3 --group <1〜3> --splitting-algorithm least_duration` を付けます。
- cache のない runner では準備のみで時間がかかる場合があるため、適宜調整してください。

テスト用の小規模モデルは乱数重みで応答するため、長く生成しても検証対象は増えず時間のみを消費します。テスト中の生成は 1 回あたり 100 トークンまでとし、超過したテストは `tests/conftest.py` の `_tiny_generation_token_limit` で失敗します。`extract` を呼ぶテストでは `--max-new-tokens` に加えて生成予算確認の上限（`--probe-budget-tokens`、既定 256）も短く指定してください。確認自体が不要なら `--no-probe-budget` を使用します。層選択（`--select-layer`）は拒否される候補がそろうまでプールを生成し続けるため、実データを読むテストでは小さいプールを `--harmful-pool` で指定してください（#1426）。

### 2-2. 並列 worktree・エージェント実行時の直列・省リソース実行

ローカル開発や複数 worktree・エージェント並列実行時に `pytest` を実行する場合は、ホストの CPU・OpenMP スレッド・RAM のスパイク重複を防ぐため、原則として `scripts/run_pytest.sh` 経由で実行してください。

```bash
./scripts/run_pytest.sh tests/ plugin/tests/ -q
```

- `flock`（既定 `/tmp/ablator-pytest.lock`、`ABLATOR_PYTEST_LOCK` で変更可、`flock` 非対応環境では `python3` の `fcntl.flock` へフォールバック）により `pytest` の同時実行数を 1 に直列化します。
- スレッド数上限の既定値として `OMP_NUM_THREADS=4` / `OPENBLAS_NUM_THREADS=4` / `MKL_NUM_THREADS=4` / `NUMEXPR_NUM_THREADS=4` を設定します（環境変数で上書き可）。
- Linux で `systemd-run --user --scope` が利用可能な場合は `MemoryMax=8G` / `CPUQuota=400%` / `TasksMax=1024`、`timeout 1200`、`nice -n 10` を適用します（各 `ABLATOR_PYTEST_*` 環境変数で上書き・無効化可。詳細は [環境変数一覧](settings/env-vars.md)）。利用不可環境では自動的にフォールバックします。
- 実行する `pytest` コマンドは `ABLATOR_PYTEST_BIN`、リポジトリの `.venv/bin/python -m pytest`、`python3 -m pytest` の順で自動検出されます。

## 3. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms から起票します。タイトルは `[Bug]:` または `[Feature]:` を付けます。不足がある場合は vLLM の issue template に準拠して起票してください。バグ報告には `ablator env` の出力と該当 run の `manifest.yaml` を添付してください。

## 4. ブランチ・worktree 作成

issue 1 件につき 1 ブランチを `main` から作成し、ブランチ名に issue 番号を含めます（例: `issue-68-noise-floor`）。

## 5. 実装・テスト

実装後は「2. テスト」の手順で `pytest` を通過させてください。GPU での実測が必要な変更は、実測値を issue と PR に記載してください。環境がないなどの理由で測定が困難な場合は、その旨を明記してください。

## 6. PR 作成

issue と PR は 1 対 1 で対応させ、`Closes #<番号>` を明記します。PR 本文は日本語での記載を推奨します（英語可）。対応する issue 番号、目的、変更点、検証結果、残る論点を簡潔かつ明確に記載してください。

## 7. review と修正

PR を作成したら、任意の review エージェントまたはレビュアーでレビューを実施し、指摘事項をすべて解消してください。以下は Codex を使用する例です。

```bash
codex -c model=gpt-6.1-terra -c model_reasoning_effort=high review --base main
```

## 8. merge

すべての指摘事項に対応し、CI が通過したら `main` へ merge し、対応 issue を close してください。
