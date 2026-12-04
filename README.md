# Ablator

[English](README_EN.md)

## 概要

LLMから安全性アライメント(拒否・検閲)を除去するツールです。
モデルの拒否ベクトル検出/除去/評価/文書作成を自動実行します。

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

## 構成

| ディレクトリ | 内容 |
|---|---|
| docs/* | 文書関連 |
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
