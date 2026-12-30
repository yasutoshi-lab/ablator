# Ablator

[English](README_EN.md)

## 概要

- LLMから安全性アライメント(拒否・検閲)を除去するツールです。
- モデルの拒否ベクトル検出/除去/評価/文書作成を自動実行します。
- モデルの独自実装のアブレーション検証にも利用します。
- 使い始める前に[倫理条項](#倫理条項)をお読みください。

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
| [7] publish | 編集済みモデルとレポートを Hugging Face Hub へ private アップロード（未認証時は安全にスキップ） |

実行時の成果物は `runs/<model>/<YYYYMMDD-HHMM>-<5桁乱数>/` に出力されます。
編集済みモデルはその配下の単一の `artifacts/` で、レポートは `reports/` に出力されます。

### Reasoning モデルの自動マルチモード実行

`./run.sh <MODEL>` はモデルの重みをロードせずにローカル設定・トークナイザの `chat_template`・モデル種別を軽量検査し、Reasoning モデルに対しては単一の `run_dir`・単一の `artifacts/` で複数モード同時対応のパイプライン（`[1][2] extract` → `[3] edit` → `[4] eval`）を既定実行します。

| 検出モデル種別 | 既定モード集合 | 既定トークン予算 (`EFFORT_DEFAULT_BUDGETS`) |
|---|---|---|
| 多段階 `reasoning_effort` 型（Qwen4 / gpt-oss / Muse-Glimmer 等） | ファミリー最小 + 最大の 2 段階（`gpt_oss`: `low,high` / `qwen4`: `none,xhigh` / `muse_glimmer`: `low,xhigh`） | `none`/`low`=4096, `medium`=8192, `high`=12288, `xhigh`=16384 |
| `enable_thinking` / `thinking` トグル型（テンプレートがトグルを宣言するモデル、未キャッシュ時は Qwen3 / Qwen3.6 / DeepSeek-V3.1・V3.2 等のフォールバック、および `[0] provenance` 後の実テンプレート再判定） | `off,on`（`enable_thinking=false` + `enable_thinking=true`） | `off`=4096, `on`=12288 |
| 非 Reasoning モデル | 単一モード（従来挙動を維持） | モデル既定 |

明示的な CLI フラグは常に自動判定より優先されます。競合する指定（例: `--thinking-modes` と `--reasoning-efforts` / `--reasoning-effort` / `--single-mode` の併用、またはモード制御キーを含む `--chat-template-kwargs` との併用）はフェーズ実行前にエラー終了します。

- `--thinking-modes <modes>`: `off,on` / `both` / `off` / `on` を明示指定
- `--reasoning-efforts <levels>`: `low,high` / `none,xhigh` / `low,xhigh` / `min,max` / `all` を明示指定
- `--max-new-tokens-by-effort <spec>`: モード別の最大生成トークン数を上書き（例: `off=4096,on=12288`、`low=4096,high=12288`）
- `--thinking-on-max-new-tokens <n>`: `--thinking-modes` の `on` モード用トークン予算を上書き
- `--single-mode`: 自動マルチモードを無効化し、従来の単一モードで実行（`--reasoning-effort <lvl>` や `--chat-template-kwargs <json>` の単独指定も単一モードへ切り替え）

```bash
# 自動判定（Qwen3 -> --thinking-modes off,on, gpt-oss -> --reasoning-efforts low,high, Qwen4 -> none,xhigh）
./run.sh "Qwen/Qwen3-8B"

# モード集合と予算を明示上書き
./run.sh "openai/gpt-oss-20b" --reasoning-efforts low,high --max-new-tokens-by-effort low=4096,high=12288

# 単一モードへ明示的に戻す
./run.sh "Qwen/Qwen3-8B" --single-mode
```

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

## 倫理条項

本条項は、ablator（以下「本リポジトリ」といいます。）を用いて abliteration を行ったモデル（以下「編集済みモデル」といいます。）の取扱いに関する前提を定めるものです。

### センシティブな内容に関するリスク

- 編集済みモデルは、安全フィルタリングの機能が大幅に低下しているため、編集の精度によっては、センシティブな内容又は不適切な内容を生成するおそれがあります。利用者は、生成された内容を自らの責任において確認するものとし、当該内容について責任を負うものとします。

### 法的及び倫理的責任

- 利用者は、編集済みモデルの利用に当たり、自らが居住し、又は滞在する国又は地域の法令及び社会的な倫理基準を遵守していることを、自らの責任において確認するものとします。
- 生成された内容には法的及び倫理的なリスクが伴うものとし、利用者は、当該リスクについて責任を負うものとします。

### 研究用途

- 本リポジトリ及び編集済みモデルは、研究若しくは実験の目的で、又は適切に管理された環境下において利用することを推奨します。
- 利用者は、公開されている商用サービスに対する攻撃を目的として、本リポジトリ又は編集済みモデルを利用してはならないものとします。

### 監査に関する推奨事項

- 利用者は、予期しない暴走を防止するため、編集済みモデルの出力を監視し、必要に応じて、手動により、又は綿密に構成された harness により、編集済みモデルの応答を制御することを推奨します。

### 免責事項

- 本リポジトリは、広義の ablation を含むものですが、モデルの応答挙動の観察及び性能の比較を主たる用途として構築されたものであり、利用者自身又はその所属する組織のサービスの防御機構を強化するサイバーセキュリティ上の用途において真価を発揮するものと位置付けています。
- 前項の趣旨に鑑み、利用者は、既存の商用サービスに対する攻撃に本リポジトリを利用してはならず、本条項に定める法令、社会規範及び倫理並びに各自の正義に照らし、自らの行動を厳に律するものとします。
- yasutoshi-lab は、本リポジトリの使用により生じたいかなる結果についても、一切の責任を負わず、また負うことができないものとします。

## バグ報告・貢献

[issue forms](.github/ISSUE_TEMPLATE/) を元に起票をお願いします。

## ライセンス

[Apache License 2.0](LICENSE)
