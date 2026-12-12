# 開発フロー

貢献者向けに、issue の起票から merge までの進め方をまとめます。
モデルを編集・評価する手順は [`operation-workflow.md`](operation-workflow.md) にまとめています。

```
issue 起票 → ブランチ作成 → 実装・テスト → PR → review・修正 → merge
```

## 1. 環境構築

```bash
./run.sh --setup-only --setup dev
```

venv の作成、torch のインストール、本体と dev・report extra のインストールまでを run.sh で実施します。
判定器が `tokenizer.model` を読むモデルを扱うなら、`uv pip install -e ".[judge]"` で `judge` extra もインストールします。

## 2. テスト

```bash
uv run --no-sync python -m pytest tests/ plugin/tests/ -q
```

- `plugin/tests/` は、`plugin/` のパッケージ（`ablator-plugin`）のテストです。このパッケージは `uv sync` が dev グループとして `plugin/` から入れます。run.sh の dev セットアップでも入ります。

- `pyproject.toml` の addopts で、`-n 4`（pytest-xdist）の並列実行が既定になっています。
- `uv run` は lock に合わせて環境を同期し、run.sh が選んだ torch を入れ替えてしまいます。これを防ぐため `--no-sync` を付けて不一致を防止します。
- E2E テストでは小規模なモデルを CPU で回します。推論時に介入する実装と、重みを編集する実装の挙動が一致することもここで確認します。

### 2-1. 時間の上限

テスト全体は遅延を防ぐために 10 分以内（600 秒）で完了することを条件としていますが、cache がなければ 10 分でおさまらない場合があるので、適宜調整してください。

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
