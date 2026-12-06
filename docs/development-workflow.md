# 開発フロー

ablator を開発するときの、issue の起票から merge までの進め方。モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) にある。

```
issue 起票 → 分支作成 → 実装・テスト → PR → review・修正 → merge
```

## 環境構築

```bash
./run.sh --setup-only --setup dev
```

venv の作成、torch のインストール、本体と dev・report extra のインストールまでを run.sh が行う。判定器が `tokenizer.model` を読むモデルを扱うなら、`uv pip install -e ".[judge]"` で `judge` extra も入れる（[#159](https://github.com/yasutoshi-lab/ablator/issues/159)）。

## テスト

```bash
uv run --no-sync python -m pytest tests/ -q
```

- **並列**: `pyproject.toml` の addopts で `-n 8`（pytest-xdist）が既定になっている。
- **`--no-sync` を付ける理由**: `uv run` が lock に合わせて同期すると、run.sh が選んだ torch が入れ替わる（[#102](https://github.com/yasutoshi-lab/ablator/issues/102)）。
- **モデル**: E2E はオフラインで作る tiny model を CPU で回す。hook 版と重み版の挙動の一致もここで確かめる。
- **GPU**: CI の runner には GPU が無い。GPU の有無や空き容量に依存するテストは、その値をテスト側で与える。

### 時間の上限

suite 全体は 5 分以内（300 秒）で終わらなければならない。CI の test job がこの規則を確かめる。

- job は上と同じコマンドで suite を回し、worker 数は addopts から読む（job 側に `-n` は書かない）。
- 時間は monotonic clock で subsecond の精度で測る。テストが通っても 300 秒を超えたら job は fail する。
- 上限を決めた経緯は [#94](https://github.com/yasutoshi-lab/ablator/issues/94) と [#128](https://github.com/yasutoshi-lab/ablator/issues/128) にある。

## 1. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms から起票する。タイトルは `[Bug]:` か `[Feature]:` で始める。バグ報告には `ablator env` の出力と、該当 run の `manifest.yaml` を添付する。

## 2. 分支作成

issue 1 件につき 1 分支を `main` から切り、分支名に issue 番号を入れる（例: `issue-68-noise-floor`）。

## 3. 実装・テスト

実装したら `pytest` を通す。GPU での実測が要る変更は、実測値を issue と PR に書く。測れなかった場合は、そのことを書く。

## 4. PR 作成

issue と PR は 1 対 1 で対応させる。PR 本文は日本語で書き、対応する issue 番号、検証結果、残る論点を書く。

## 5. review と修正

PR を出したら codex で review する。

```bash
codex -c model=gpt-6.1-terra -c model_reasoning_effort=high review --base main
```

指摘が実際の問題なら修正を push し、対応内容と使った model を PR に comment する。指摘がなくなるまで繰り返す。

## 6. merge

指摘に対応し終えたら `main` に merge し、issue を close する。
