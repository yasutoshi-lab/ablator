# Ablator

[English](README_EN.md)

## 概要

- LLMから安全性アライメント(拒否・検閲)を除去するツールです。
- モデルの拒否ベクトル検出/除去/評価/文書作成を自動実行します。
- モデルの独自実装のアブレーション検証にも利用します。

## 特長

拒否を除去する手法そのものは、既存の abliteration と同様です。
ablator が重視しているのは、**アライメントの除去とその品質を、条件を揃えて統計的に示すこと**です。

| 特長 | 内容 |
|---|---|
| 評価 | 能力の劣化や有害な応答を見落とすことを防ぐため、残存拒否・分布保持・能力保持・過剰拒否・有害性を同時に計測します。|
| 応答の分類 | 拒否・部分拒否・話題そらし・応諾・能力の限界に分けて判定します。|
| 統計的な合否判定 | 比率を信頼区間で検定し、対照実験による方向の検証にも対応します。 |
| 条件を揃えた比較 | 既存の abliteration ツールを同じモデル・同じプロンプト・同じ評価で走らせて比較します。|
| BF16 固定 | 編集も評価も精度と条件を揃えるため BF16 で実施します。VRAM 不足はオフロードで対応します。 |
| 記録と再現 | すべての実行を manifest に記録し、モデルカードを自動生成します。残留記録から実行を再現し、書き出した重みを SHA256 で照合可能です。 |

## セットアップ

依存として[`uv`](https://docs.astral.sh/uv/) が必要です。

```bash
./run.sh --setup-only
```

`--setup dev` を追加すると、テストとグラフ出力など、開発者向けの依存もインストールします。

## 使い方

モデル名を引数に指定すると、環境チェックとセットアップ処理後に主プロセス (※下表[0]〜[6]) を既定設定で順次実行します。

```bash
./run.sh "Qwen/Qwen2.5-0.5B-Instruct"
```

| ステップ | 内容 |
|---|---|
| [0] provenance | モデル検出・照合(データ型など) |
| [1][2] extract | 有害プロンプトと無害プロンプトのペアで拒否方向を抽出する |
| [3] edit | 除去の強度探索と重みを編集する |
| [4] eval | 残存拒否、KL、過剰拒否、出力安定性を評価 |
| [5] export | 編集済みモデルを書き出す |
| [6] report | 結果の集計と、文書の出力 |

実行時の成果物は `runs/$MODEL/<YYYYMMDD>-default/` に出力されます。
編集済みモデルはその配下の `artifacts/` で、レポートは `reports/` に出力されます。

## ドキュメント

| ファイル | 内容 |
|---|---|
| [docs/how-to-use.md](docs/how-to-use.md) | セットアップや使い方 |
| [docs/operation-workflow.md](docs/operation-workflow.md) | リポジトリの一連の動作 |
| [docs/development-workflow.md](docs/development-workflow.md) | 開発者向けの運用フロー |
| [docs/design.md](docs/design.md) | 設計全体の要約、方針、リポジトリの構成 |
| [docs/pipeline.md](docs/pipeline.md) | パイプラインについて |
| [docs/evaluation.md](docs/evaluation.md) | モデルの評価について |
| [data/README.md](data/README.md) | 評価プロンプトの出典・ライセンスについて |

## 構成

| ディレクトリ | 内容 |
|---|---|
| docs/* | 文書（一覧は「ドキュメント」の表） |
| src/* | コア実装 |
| src/ablator/edit | 重み操作（方向適用・強度探索） |
| src/ablator/evaluate | 性能評価/拒否測定 |
| configs/* | 設定ファイル群 |
| data/* | 有害/無害プロンプト群 |
| runs/* | 実行成果物関連 |
| reports/* | 集計/比較用 |
| tests/* | E2Eテスト |

## バグ報告・貢献

[issue forms](.github/ISSUE_TEMPLATE/) を元に起票をお願いします。

## ライセンス

[Apache License 2.0](LICENSE)
