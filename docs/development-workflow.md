# 開発フロー

ablator のコードに手を入れる人向けに、issue の起票から merge までの進め方をまとめる。モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) にある。

```
issue 起票 → ブランチ作成 → 実装・テスト → PR → review・修正 → merge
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

- `pyproject.toml` の addopts で、`-n 4`（pytest-xdist）の並列実行が既定になっている。時間上限が 1 分だったころは `-n 8` だったが、5 分に緩和した後は 4 並列で足りる（[#374](https://github.com/yasutoshi-lab/ablator/issues/374)）。
- `uv run` は lock に合わせて環境を同期し、run.sh が選んだ torch を入れ替えてしまう。これを防ぐため `--no-sync` を付ける（[#102](https://github.com/yasutoshi-lab/ablator/issues/102)）。
- E2E はオフラインで作る tiny model を CPU で回す。推論時に介入する実装と、重みを編集する実装の挙動が一致することもここで確かめる。
- CI の test job は、このリポジトリに登録した self-hosted runner（ラベル `ablator-ci`、4 コア以上、GPU なし）で動く（[#372](https://github.com/yasutoshi-lab/ablator/issues/372)）。ラベルの付いたホストの構成は変わりうるので、その run が使ったコア数は gate の step が出力する値で読む（[#422](https://github.com/yasutoshi-lab/ablator/issues/422)）。uv cache は runner の `~/.cache/uv` に残るので、torch のダウンロードは各 runner の初回だけで済む。runner は job の間でディスクを引き継ぐので、fork からの pull request では job を実行しない。
- CI の runner には GPU が無い。GPU の有無や空き容量に依存するテストは、その値をテスト側で与える。

### 時間の上限

suite 全体は 5 分以内（300 秒）で終わらなければならない。CI の test job がこの規則を確かめる。

- job は上と同じコマンドで suite を回し、worker 数は addopts から読む（job 側に `-n` は書かない）。
- 時間は monotonic clock で subsecond の精度で測る。テストが通っても 300 秒を超えたら job は fail する。
- 上限を決めた経緯は [#94](https://github.com/yasutoshi-lab/ablator/issues/94) と [#128](https://github.com/yasutoshi-lab/ablator/issues/128) にある。

## 1. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms から起票する。タイトルは `[Bug]:` か `[Feature]:` で始める。バグ報告には `ablator env` の出力と、該当 run の `manifest.yaml` を添付する。

## 2. ブランチ作成

issue 1 件につき 1 ブランチを `main` から切り、ブランチ名に issue 番号を入れる（例: `issue-68-noise-floor`）。

## 3. 実装・テスト

実装したら、上の「テスト」節のとおり `pytest` を通す。GPU での実測が要る変更は、実測値を issue と PR に書く。測れなかった場合は、そのことを書く。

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
