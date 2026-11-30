# Ablator

[English](README_EN.md)

## 概要

さまざまな LLM から安全性アライメント（拒否・検閲）を、追加学習なしで取り除くツール。モデルの内部表現の中で拒否と結びつく方向（ベクトル）を抽出し、その成分を重みから消す。そのうえで、残った拒否、元モデルからの出力のずれ、無害な質問への過剰拒否を測る。

既存ツールの調査記録（`ablation-research/`）では、たとえば Heretic と abliterix を同じモデル・同じ評価で比べた数値が見つからなかった。そこで Ablator では、自前の編集結果と他ツールの成果物を同じ評価にかけて比べられる。エンジン・探索・評価はすべて自前実装である。設計の根拠は [`docs/proposal.md`](docs/proposal.md) にまとめてある。

## セットアップ

[`uv`](https://docs.astral.sh/uv/) が必要。venv の作成から torch と本体のインストールまでは `run.sh` が行う。

```bash
./run.sh --setup-only --setup dev
```

`--setup dev` は、テストとグラフ出力に使う依存（pytest・matplotlib）も入れる。GPU が無ければ CPU で動く。利用に同意が要るモデル（gated モデル）を使う場合は、`HF_TOKEN` を設定するか `huggingface-cli login` を済ませておく。

## 使い方

モデル名を渡すと、環境確認とセットアップの後に、下表の [0]〜[6] を、各ステップの既定の設定で順に実行する。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev
```

| ステップ | 内容 |
|---|---|
| [0] provenance | 元モデルの出どころを確認する（BF16 の原本か、tokenizer と chat template が揃っているか） |
| [1][2] extract | 拒否されるはずの有害プロンプトと、されないはずの無害プロンプトの組（対照集合）を作り、拒否方向を抽出する |
| [3] edit | 重みを編集する。元モデルとのずれ（KL）が予算に収まる範囲で、除去の強さを探す |
| [4] eval | 残った拒否、KL、過剰拒否、出力の崩れ（同じ語の繰り返しなど）を評価する |
| [5] export | 編集済みモデルを書き出す |
| [6] report | 結果を集計し、モデルカードとグラフを出す |

1 回の実行（run）の成果物は `runs/Qwen2.5-0.5B-Instruct/<YYYYMMDD>-default/` に出る。ディレクトリ名に使うのは、モデル名の `/` より後ろである。編集済みモデルはその下の `artifacts/` に、レポートは `reports/` に出る。

途中のステップだけを流す方法、各コマンドを個別に実行する方法、オプションの一覧は [`docs/how-to-use.md`](docs/how-to-use.md) にある。

## バグ報告

[issue forms](.github/ISSUE_TEMPLATE/) から起票してほしい。添付するのは、`ablator env` の出力と、該当 run の `manifest.yaml` である。`run.sh` で実行した場合、`ablator env` の出力（入った torch の版とビルドを含む）は run のディレクトリの `env.txt` に保存済みなので、それをそのまま添付すればよい。

## 構成

- `run.sh` — 環境確認・セットアップ・[0]〜[6] の一括実行
- `src/ablator/` — 本体（CLI・抽出・編集・評価・書き出し）
- `scripts/` — データ構築・比較・検証用のスクリプト（一括実行には含まれない）
- `configs/` — edit と eval の設定
- `data/` — 対照集合・評価プロンプトの seed（同梱は小規模で、実運用では拡充したプールを使う。出典は [`data/README.md`](data/README.md)）
- `tests/` — オフラインの tiny モデルで回す E2E テスト
- `runs/` — 実行成果物（`manifest.yaml` が中心。git 管理外）
- `docs/how-to-use.md` — 使い方の詳細（一括実行の制御、個別実行、オプション）
- `docs/operation-workflow.md` — 運用フロー（モデルの編集・評価・書き出しの手順）
- `docs/development-workflow.md` — 開発フロー（テストの回し方、issue 起票から merge まで）
- `docs/proposal.md` — 推奨案（リポジトリ構成・パイプライン・評価プロトコル）
- `ablation-research/` — 既存ツール・論文の調査記録（参照用で、編集しない）
- `README_EN.md` — この README の英語版

## ライセンス

[Apache License 2.0](LICENSE)
