# 開発フロー

ablator の開発で、issue の起票から merge までの進め方をまとめる。モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) を参照する。

## 全体像

```
issue 起票 → 分支作成 → 実装・テスト → PR → review・修正 → merge
```

## 環境構築

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,report,judge]"
```

判定器の tokenizer path が `tokenizer.model` を読む case には `judge` extra が必要です。`tokenizer.json` を読む run には要りません。module が無い environment で判定器を load した run は reading を作っていないので、record は check として fail を名で書きます（issue #159）。

## テスト

```bash
./run.sh --setup-only --setup dev
uv run --no-sync python -m pytest tests/ -q
```

`-n 8`（pytest-xdist）が既定で、suite は 5 分以内で回る（上限は issue #128 で 1 分から 5 分に緩和した）。既定は `pyproject.toml` の `[tool.pytest.ini_options] addopts` に読む。fresh checkout で test を回す場合は dev extra と report extra が必要（pytest と pytest-xdist は dev extra にあり、plot を assert する test は matplotlib を必要とする）。lock に合わせて同期する `uv run --extra dev --extra report` は torch のビルドを入れ替えるので、run.sh でセットアップした後に `--no-sync` で回す（issue #102）:

```bash
./run.sh --setup-only --setup dev
uv run --no-sync python -m pytest tests/ -q
```

オフラインの tiny モデルで E2E を回す。hook 版と重み版の挙動一致もここで確かめる。worker は各自に tiny model を build する。session scope の fixture は process 間で共有できない。

CI の test job はこの entry point と同じコマンドで suite を回す。job には `-n` を書かない。worker 数は `pyproject.toml` の addopts から読む。job に数を書くと、CI が既定を決める場所になり、docs に書いたとおりに 回した run と gate が測る run が別れる（issue #94）。

規則の判定は suite 全体の wall time で読む。job は pytest の exit code と timing を分けて決める。timing は monotonic clock で subsecond precision に読む。秒単位の clock は両端を truncate するので、300.5 秒の run が 300 秒と読めて規則を通す（issue #94、PR #122 review round 1）。job は config を text で読む。読むのは addopts の値である。line 全体を照合すると、worker 数を残したまま 別の default を足した config を reject する（issue #94、PR #122 review round 2）。`tomllib` は Python 3.11 で入るが package は 3.10 を support するので、gate を import した日に suite が collect できない（issue #94、PR #122 review round 1）。fail した run を規則未達として読まず、pass した run が 300 秒（5 分）を超えたら規則未達として fail する。上限は issue #94 で 60 秒としたが、issue #128 で 300 秒に緩和した。suite は tiny model を CPU で走らせるので unit test だけの suite より重い。test を回す host で strata など別の process が core の大半を使っていると、`-n 8` でも worker が資源を取れず、test が全件 pass した run が 60 秒を超えて fail し続けた。5 分なら開発中の待ち時間として許容できる。job は worker count と runner の core 数を log に名で残す。既定の worker 数が core を超える run では、規則を決めるのは config の数 ではなく測った時間である（issue #94）。worker は各自に model を build するので、件数を増やす日は memory と load time を見る。

## 1. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms（vLLM と同じ構成）から起票する。タイトルは `[Bug]:` か `[Feature]:` で始める。バグ報告には `ablator env` の出力と該当 run の `manifest.yaml` を添付する。進捗は「フェーズ N」ではなく機能名で書く。

## 2. 分支作成

issue 1 件につき 1 分支を `main` から切る。分支名には issue 番号を入れる（例: `issue-68-noise-floor`）。同じファイルを触る作業が続く場合は、前の分支を base にして積み重ねる。

## 3. 実装・テスト

実装したら `pytest` を通す。GPU での実測が必要な変更は、実測値を issue と PR に記録する。GPU が空くまで測れない場合は、その旨を明記する。

## 4. PR 作成

issue と PR を 1 対 1 で対応させる。PR 本文は日本語で書き、対応する issue 番号・検証結果・残る論点を記載する。stacked PR の場合は base の依存も書く。

## 5. review と修正

PR を出したら codex で review する。

```bash
codex -c model=gpt-6.1-terra -c model_reasoning_effort=high review --commit <SHA>
```

指摘が実際の問題なら修正を commit して push し、PR に対応内容を comment する。指摘がなくなるまで繰り返す。使った model は PR の comment に明記する。

## 6. merge

review の指摘に対応し終えたら `main` に merge し、issue を close する。
