# 開発フロー

貢献者向けに、issue の起票から merge までの進め方をまとめます。
最低限の規約・テスト方針・文書規約の要約はルート直下の [`AGENTS.md`](../AGENTS.md) に、モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) にまとめています。

```
issue 起票 → ブランチ作成 → 実装・テスト → PR → review・修正 → merge
```

## 1. 環境構築

```bash
./run.sh --setup-only --setup dev
```

venv の作成、torch のインストール、本体と dev・report extra のインストールまでを run.sh で実施します。
判定器が `tokenizer.model` を読むモデルを扱うなら、`uv pip install -e ".[judge]"` で `judge` extra もインストールします。
`Qwen/Qwen4-35B-A3B`（`qwen4_moe` / `Qwen4Tokenizer`）を扱う場合は Python 3.11+ 環境で `./run.sh --setup-only --setup dev,qwen4`（または `uv pip install "transformers>=5.26.0" "tiktoken>=0.7" "xgrammar>=0.1"`）により導入します（#1401）。

## 2. テスト

```bash
uv run --no-sync python -m pytest tests/ plugin/tests/ -q
```

- `plugin/tests/` は、`plugin/` のパッケージ（`ablator-plugin`）のテストです。このパッケージは `uv sync` が dev グループとして `plugin/` から入れます。run.sh の dev セットアップでも入ります。

- `pyproject.toml` の addopts で、`-n 4`（pytest-xdist）の並列実行が既定になっています。
- `uv run` は lock に合わせて環境を同期し、run.sh が選んだ torch を入れ替えてしまいます。これを防ぐため `--no-sync` を付けて不一致を防止します。
- E2E テストでは小規模なモデルを CPU で回します。推論時に介入する実装と、重みを編集する実装の挙動が一致することもここで確認します。

### 2-1. 時間の上限

CI はテストを 3 本の shard に分け、それぞれ別の runner で走らせます（`.github/workflows/tests.yml`）。時間の上限は 900 秒で、3 本の shard がテストにかけた時間の合計で判定します。分けても合計で見るので、上限がゆるくなるわけではありません。判定は集約 job の `test` が行い、テストの失敗と時間の超過は別々に報告します。

- CI が走るのは、pull request の commit（`pull_request`）と、merge 後の main（`push`）です。同じ commit を 2 回は走らせません。pull request のない branch は、Actions の画面から手動で走らせます（`workflow_dispatch`）。
- 同じ pull request に新しい commit を push すると、古い commit の実行は取り消されます。1 回の実行で同時に runner を使う shard は 3 本までです。
- shard への割り振りは pytest-split が、リポジトリ直下の `.test_durations`（テストごとの所要時間の記録）をもとに行います。記録にないテストは平均の時間として扱われるので、テストを大きく足したり重くしたりしたときは、次のコマンドで記録を更新してください。

```bash
uv run --no-sync python -m pytest tests/ plugin/tests/ -q --store-durations
```

- 1 本の shard だけを手元で走らせるときは、`--splits 3 --group <1〜3> --splitting-algorithm least_duration` を付けます。

cache がない runner では準備だけで時間がかかる場合があるので、適宜調整してください。

テスト用の小規模モデルは乱数の重みで答えるので、長く生成しても確かめられることは増えず、時間だけがかかります。そのため、テスト中の生成は 1 回あたり 100 トークンまでとし、超えたテストは `tests/conftest.py` の `_tiny_generation_token_limit` で失敗します。`extract` を呼ぶテストでは、`--max-new-tokens` に加えて、生成予算の確認の上限（`--probe-budget-tokens`、既定 256）も短く指定してください。確認自体が不要なら `--no-probe-budget` を使います。また、層選択（`--select-layer`）は拒否される候補がそろうまでプールを生成し続けるため、実データを読むテストでは小さいプールを `--harmful-pool` で指定してください（issue #1426）。

### 2-2. 並列 worktree / エージェント実行時の直列・省リソース実行

ローカル開発や複数 worktree・エージェント並列実行時に `pytest` を実行する場合は、ホストの CPU・OpenMP スレッド・RAM のスパイク重複を防ぐため、原則として `scripts/run_pytest.sh` 経由で実行してください。

```bash
./scripts/run_pytest.sh tests/ plugin/tests/ -q
```

- `flock`（既定 `/tmp/ablator-pytest.lock`、`ABLATOR_PYTEST_LOCK` で変更可、`flock` が無い環境では `python3` の `fcntl.flock` にフォールバック）により、`pytest` の同時実行数を 1 に直列化します。
- スレッド数上限の既定値として `OMP_NUM_THREADS=4` / `OPENBLAS_NUM_THREADS=4` / `MKL_NUM_THREADS=4` / `NUMEXPR_NUM_THREADS=4` を設定します（環境変数で上書き可）。
- Linux で `systemd-run --user --scope` が利用可能な場合は、`MemoryMax=8G` / `CPUQuota=400%` / `TasksMax=1024`、`timeout 1200`、`nice -n 10` を適用します（`ABLATOR_PYTEST_SYSTEMD=0` で無効化、`ABLATOR_PYTEST_MEMORY_MAX` / `ABLATOR_PYTEST_CPU_QUOTA` / `ABLATOR_PYTEST_TASKS_MAX` / `ABLATOR_PYTEST_TIMEOUT` で上書き可）。`systemd-run` が使えない環境（CI コンテナや macOS 等）では自動的にフォールバックします。
- 実行する `pytest` コマンドは `ABLATOR_PYTEST_BIN`、リポジトリの `.venv/bin/python -m pytest`、`python3 -m pytest` の順で自動検出されます。

## 3. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms から起票します。タイトルは `[Bug]:` か `[Feature]:` で現状は対応するようにしていますが、不足があれば OSS である vLLMの Template に準拠して起票をお願いします。バグ報告には `ablator env` の出力と、該当 run の `manifest.yaml` を添付してください。

## 4. ブランチ / WorkTree作成

issue 1 件につき 1 ブランチを `main` から切り、ブランチ名に issue 番号を入れる（例: `issue-68-noise-floor`）。

## 5. 実装・テスト

実装したら、上の「テスト」節のとおり `pytest` を通してください。GPU での実測が要る変更は、実測値を issue と PR に記載をお願いします。環境がない場合など、測定が困難な場合はその旨を記載してください。

## 6. PR 作成

issue と PR は 1 対 1 で対応させてください。PR 本文は日本語で記載いただけると助かります。※英語なら頑張って対応します。対応する issue 番号、検証結果、残る論点を簡潔かつ明確に記載してください。

## 7. review と修正

PR を出したら 任意の Agent を利用して review してください。
下記は codex の例です

```bash
codex -c model=gpt-6.1-terra -c model_reasoning_effort=high review --base main
```

## 8. merge

指摘に対応し終えたら `main` に merge し、issue を close してください。
