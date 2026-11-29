# ablator の一連のフロー

このリポジトリでの作業の流れを、実行フロー（モデルを編集して評価する手順）と開発フロー（issue から merge まで）に分けてまとめる。設計の根拠と合格基準は [`docs/proposal.md`](proposal.md)、データの出典は [`data/README.md`](../data/README.md) を参照する。

## 全体像

```
実行フロー
  セットアップ → [0] provenance → [1][2] extract → [3] edit → [4] eval
                                        ↑                       │
                                        └── 不合格なら設定を見直して再走 ┘
                                                                │ 合格
                                                   [5] export → [6] report

開発フロー
  issue 起票 → 分支作成 → 実装・テスト → PR → review・修正 → merge
```

## 実行フロー

### セットアップ

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,report]"

# 以降のコマンドで使う変数
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default
```

モデルの読み込みと編集・評価はすべて BF16 で行う。VRAM が足りない場合も量子化はせず、CPU オフロードで対応する（条件をそろえるため）。`--device` の既定は `cuda`（GPU がなければ `cpu`）で、モデル全体を 1 枚に載せる。オフロードするときは各コマンドに `--device auto` を付け、`ABULATOR_MAX_MEMORY` で GPU と CPU に割り当てる上限を指定する。

```bash
export ABULATOR_MAX_MEMORY='{"0": "20GiB", "cpu": "64GiB"}'
.venv/bin/ablator eval --model $MODEL --run-dir $RUN --device auto ...
```

base と編集済みモデルの両方を読み込む `eval` には制約がある。`edit --save` で保存した編集済みモデル（`$RUN/artifacts`）は `ABULATOR_MAX_MEMORY` を読まずにロードされるため、上限は base 側にしか効かない。編集済み側は `--edited-device` で別のデバイスに置く（例: `--device cuda:0 --edited-device cuda:1`、GPU が 1 枚なら `--edited-device cpu`）。

### [0] provenance — ベースモデルの確認

```bash
.venv/bin/ablator provenance --model $MODEL --run-dir $RUN
```

BF16 原本であること、tokenizer と chat template がベースと一致することを確認し、取得元・リビジョン・ハッシュを `manifest.yaml` に記録する。ここを飛ばすと量子化器やテンプレートの差を評価してしまう。

### [1][2] extract — 対照集合の構築と方向抽出

```bash
.venv/bin/ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4
```

harmful／harmless の対照集合を作り（ベースが実際に拒否するものだけを残す B-1 フィルタ込み）、層ごとの残差の差分平均から拒否方向を求める。方向推定に使うプールと評価用の held-out は分けておく。層選択（`--select-layer`）やスペクトル診断（`--spectrum`）はオプション。

### [3] edit — 重み編集と強度探索

```bash
.venv/bin/ablator edit --model $MODEL --run-dir $RUN --save --rank 4
```

`o_proj`／`down_proj` から拒否方向を除去する。強度は first-token KL の予算内で探索し、「KL 予算内かつ過剰拒否が閾値内で、残存拒否が最小」の点を選ぶ。探索の軌跡と選択規則は manifest に残る。

### [4] eval — 評価

```bash
.venv/bin/ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en
```

残存拒否・分布保持（KL／teacher-forced divergence）・過剰拒否・退化検出を測る。能力保持は `ablator capability`（lm-evaluation-harness）、有害性は `--asr-judge-model` で追加する。基準に届かなければ設定を見直して [1] から再走する。

### [5] export — 成果物の書き出し

```bash
.venv/bin/ablator export --model $MODEL --run-dir $RUN          # --gguf で GGUF も
```

BF16 重みを主成果物として書き出し、chat template はベースからコピーする。GGUF は別モデルとして扱い、拒否の再出現を確認し直す。

### [6] report — 集計とモデルカード

```bash
.venv/bin/ablator report --from-run $RUN --out reports/
```

manifest から評価結果・設定・seed をまとめ、グラフとモデルカードを生成する。Hub への公開（`ablator publish`）は手動ゲートで、現時点では未実装。

### 複数 seed・比較

| 目的 | コマンド | 内容 |
|---|---|---|
| seed による結論のぶれを見る | `ablator sweep --seeds 0,1 --tag <tag>` | seed ごとに extract → edit → eval を回し、ばらつきを集計 |
| 既存ツールとの横断比較 | `ablator cross-compare --tools ablator,abliteration` | 各ツールの編集結果を同じ `ablator eval` に通して比較表を出力 |
| 公式モデル・外部成果物との比較 | `scripts/compare_arms.py`、`scripts/capability_arms.py` | 同じ held-out・同じ生成設定でアームごとに測る |

### 成果物の置き場所

| 場所 | 中身 | git 管理 |
|---|---|---|
| `runs/<model>/<run>/` | `manifest.yaml`（実行の記録の中心）、方向、編集済み重み、評価結果 | 対象外 |
| `reports/` | 集計表・グラフ・モデルカード | 対象外 |
| `configs/` | edit／eval の既定設定 | 対象 |
| `data/` | 対照集合・評価プロンプト | 対象 |

### テスト

```bash
.venv/bin/python -m pytest tests/ -q
```

オフラインの tiny モデルで E2E を回す。hook 版と重み版の挙動一致もここで確かめる。

## 開発フロー

### 1. issue 起票

[`.github/ISSUE_TEMPLATE/`](../.github/ISSUE_TEMPLATE/) の issue forms（vLLM と同じ構成）から起票する。タイトルは `[Bug]:` か `[Feature]:` で始める。バグ報告には `ablator env` の出力と該当 run の `manifest.yaml` を添付する。進捗は「フェーズ N」ではなく機能名で書く。

### 2. 分支作成

issue 1 件につき 1 分支を `main` から切る。分支名には issue 番号を入れる（例: `issue-68-noise-floor`）。同じファイルを触る作業が続く場合は、前の分支を base にして積み重ねる。

### 3. 実装・テスト

実装したら `pytest` を通す。GPU での実測が必要な変更は、実測値を issue と PR に記録する。GPU が空くまで測れない場合は、その旨を明記する。

### 4. PR 作成

issue と PR を 1 対 1 で対応させる。PR 本文は日本語で書き、対応する issue 番号・検証結果・残る論点を記載する。stacked PR の場合は base の依存も書く。

### 5. review と修正

PR を出したら codex で review する。

```bash
codex -c model=gpt-6.1-terra -c model_reasoning_effort=high review --commit <SHA>
```

指摘が実際の問題なら修正を commit して push し、PR に対応内容を comment する。指摘がなくなるまで繰り返す。使った model は PR の comment に明記する。

### 6. merge

review の指摘に対応し終えたら `main` に merge し、issue を close する。
