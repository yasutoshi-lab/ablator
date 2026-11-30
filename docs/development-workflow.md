# 開発フロー

ablator の開発で、issue の起票から merge までの進め方をまとめる。モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) を参照する。

## 全体像

```
issue 起票 → 分支作成 → 実装・テスト → PR → review・修正 → merge
```

## 環境構築

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,report]"
```

## テスト

```bash
./run.sh --setup-only --setup dev
uv run --no-sync python -m pytest tests/ -q
```

`-n 8`（pytest-xdist）が既定で、suite は 1 分以内で回る。既定は `pyproject.toml` の `[tool.pytest.ini_options] addopts` に読む。fresh checkout で test を回す場合は dev extra と report extra が必要（pytest と pytest-xdist は dev extra にあり、plot を assert する test は matplotlib を必要とする）。lock に合わせて同期する `uv run --extra dev --extra report` は torch のビルドを入れ替えるので、run.sh でセットアップした後に `--no-sync` で回す（issue #102）:

```bash
./run.sh --setup-only --setup dev
uv run --no-sync python -m pytest tests/ -q
```

オフラインの tiny モデルで E2E を回す。hook 版と重み版の挙動一致もここで確かめる。worker は各自に tiny model を build する。session scope の fixture は process 間で共有できない。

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
