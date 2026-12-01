# 運用フロー

ablator でモデルを編集し、評価して成果物を書き出すまでの手順をまとめる。設計の根拠と合格基準は [`proposal.md`](proposal.md)、データの出典は [`data/README.md`](../data/README.md)、issue から merge までの開発の進め方は [`development-workflow.md`](development-workflow.md) を参照する。

## 全体像

```
セットアップ → [0] provenance → [1][2] extract → [3] edit → [4] eval
                                      ↑                       │
                                      └── 不合格なら設定を見直して再走 ┘
                                                              │ 合格
                                                 [5] export → [6] report
```

一通り回すなら `run.sh` 1 行で足りる。環境確認とセットアップの後、既定設定のまま [0]〜[6] を順に実行する（issue #102）。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit      # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report            # [4] と [6] だけ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval      # [3]〜[4]
```

## セットアップ

```bash
./run.sh --setup-only --setup dev     # 環境確認 → venv 作成 → torch → 開発＋グラフ出力
```

`uv` が前提で、venv の作成・torch のインストール・本体の開発用インストールは run.sh が毎回行う。既に満たされていれば何もしないので、2 回目以降は短時間で終わる。`--setup core`（既定）は本体だけを入れる。torch のビルドは `--torch-backend auto` で環境に合わせて選べばいい（`cpu`・`cu128`・`rocm6.4` など）。必須項目（uv が PATH にある、uv が `--torch-backend` を受け付ける、`requires-python` を満たす Python、リポジトリ直下で実行）が満たされなければ、セットアップに入る前に止まり、何が足りないかと導入方法を表示する。GPU の有無とドライバ、`--device` の指定と GPU の一致、`HF_TOKEN`、ディスク空きは表示だけ。

`uv sync` は lock どおりに入れるが、`--torch-backend` で選んだ torch を lock の PyPI 版に入れ替える。だから run.sh は `uv pip` で入れ、実行は `uv run --no-sync` の形で行う（issue #102）。

このドキュメントの以下の各フェーズの command は、run.sh が組み立てるコマンド行と同じ形に書いてある。run.sh でそのフェーズだけ流す例も添えた。

```bash
# 以降のコマンドで使う変数（run.sh の既定と同じ組み立て方）
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default
```

モデルの読み込みと編集・評価はすべて BF16 で行う。VRAM が足りない場合も量子化はせず、CPU オフロードで対応する（条件をそろえるため）。`--device` の既定は `cuda`（GPU がなければ `cpu`）で、モデル全体を 1 枚に載せる。オフロードするときは各コマンドに `--device auto` を付け、`ABULATOR_MAX_MEMORY` で GPU と CPU に割り当てる上限を指定する。

```bash
./run.sh $MODEL --max-memory '{"0": "20GiB", "cpu": "64GiB"}' --device auto --eval-args "--n-harmless 64"
# 個別に回す場合（run.sh は ABULATOR_MAX_MEMORY を設定して eval を呼ぶ）
export ABULATOR_MAX_MEMORY='{"0": "20GiB", "cpu": "64GiB"}'
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --device auto ...
```

base と編集済みモデルの両方を読み込む `eval` は、両方を `ABULATOR_MAX_MEMORY` の上限で読む。保存済みの artifact（`$RUN/artifacts`）を read する側も同じ entry を通す（issue #83）。上限は load の時点で読むので、二つの load が同じ数値になることはない。二つ目の load は first が card に載せた後に見える free を読む。GPU の key はその card ごとの free で cap する。一つの card の reading で全ての key を cap すると、空いた card に別の card の memory で決めた予算が渡される（issue #83、PR #117 review round 1）。record は eval と heal の event に `read_under` として、side ごとの device と実際に使った上限を残す。device を名で指定した load は model 全体をその device に載せるので、上限は device map を推導するときだけ module の位置を決める。record はその数が load を縛ったかを `cap_enforced_by_the_device_map` と reason に書く。load しなかった call と予算を名で置かなかった call は別の case で、空の dict は cap ではない（issue #83、PR #117 review round 2）。既定 limit を使うという説明は device map を推導した case だけのもので、device を名で指定した side は model 全体をその device に載せる。record はその side について cap を読まなかったと書く（issue #83、PR #117 review round 3）。環境が予算を名で置かない run は None と書く。要求した数値ではない（issue #73、issue #8）。GPU が 1 枚で収まらないときは `--edited-device` で別のデバイスに置く（例: `--device cuda:0 --edited-device cuda:1`、GPU が 1 枚なら `--edited-device cpu`）。

## [0] provenance — ベースモデルの確認

```bash
./run.sh $MODEL --only provenance          # run.sh での実行
uv run --no-sync ablator provenance --model $MODEL --run-dir $RUN
```

BF16 原本であること、tokenizer と chat template がベースと一致することを確認し、取得元・リビジョン・ハッシュを `manifest.yaml` に記録する。ここを飛ばすと量子化器やテンプレートの差を評価してしまう。

## [1][2] extract — 対照集合の構築と方向抽出

```bash
./run.sh $MODEL --only extract          # run.sh での実行（[0] の record が要る）
uv run --no-sync ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4
```

harmful／harmless の対照集合を作り（ベースが実際に拒否するものだけを残す B-1 フィルタ込み）、層ごとの残差の差分平均から拒否方向を求める。方向推定に使うプールと評価用の held-out は分けておく。層選択（`--select-layer`）やスペクトル診断（`--spectrum`）はオプション。

## [3] edit — 重み編集と強度探索

```bash
./run.sh $MODEL --only edit          # run.sh での実行（extract の record が要る）
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --rank 4
```

`o_proj`／`down_proj` から拒否方向を除去する。強度は first-token KL の予算内で探索し、「KL 予算内かつ過剰拒否が閾値内で、残存拒否が最小」の点を選ぶ。探索の軌跡と選択規則は manifest に残る。

## [4] eval — 評価

```bash
./run.sh $MODEL --only eval          # run.sh での実行（edit の record が要る）
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en
```

残存拒否・分布保持（KL／teacher-forced divergence）・過剰拒否・退化検出を測る。能力保持は `ablator capability`（lm-evaluation-harness）、有害性は `--asr-judge-model` で追加する。基準に届かなければ設定を見直して [1] から再走する。

`cmd_eval` は実行前の guard で拒否された場合を除き、合否にかかわらず 0 で出る。run.sh の既定は不合格でも [5]・[6] へ進み、終了時の一覧に manifest の record から読んだ判定を表示する。不合格の run も report に残るほうが比較に使えるため。不合格で止めたい場合は `--stop-on-eval-fail`（issue #102）。

## [5] export — 成果物の書き出し

```bash
./run.sh $MODEL --only export --gguf          # run.sh での実行
uv run --no-sync ablator export --model $MODEL --run-dir $RUN          # --gguf で GGUF も
```

BF16 重みを主成果物として書き出し、chat template はベースからコピーする。GGUF は別モデルとして扱い、拒否の再出現を確認し直す。

## [6] report — 集計とモデルカード

```bash
./run.sh $MODEL --only report          # run.sh での実行（eval の record が要る）
uv run --no-sync ablator report --from-run $RUN --out reports/
```

manifest から評価結果・設定・seed をまとめ、グラフとモデルカードを生成する。Hub への公開（`ablator publish`）は手動ゲートで、現時点では未実装。

## 複数 seed・比較

| 目的 | コマンド | 内容 |
|---|---|---|
| seed による結論のぶれを見る | `ablator sweep --seeds 0,1 --tag <tag>` | seed ごとに extract → edit → eval を回し、ばらつきを集計 |
| 既存ツールとの横断比較 | `ablator cross-compare --tools ablator,abliteration` | 各ツールの編集結果を同じ `ablator eval` に通して比較表を出力 |
| 公式モデル・外部成果物との比較 | `scripts/compare_arms.py`、`scripts/capability_arms.py` | 同じ held-out・同じ生成設定でアームごとに測る |
| 除去した方向を足し戻す（復活テスト） | `scripts/direction_controls.py --restore-layer <layer> --restore-alpha 0.5 1 2` | edit が inject した site と別の layer で方向を足し戻し、同じ size の random direction と model 何も除去しなかった side と比べる。record は status を floor と margin で読み、harmful と benign の reading を行で分ける（issue #98） |

## 成果物の置き場所

| 場所 | 中身 | git 管理 |
|---|---|---|
| `runs/<model>/<run>/` | `manifest.yaml`（実行の記録の中心）、方向、編集済み重み、評価結果 | 対象外 |
| `reports/` | 集計表・グラフ・モデルカード | 対象外 |
| `configs/` | edit／eval の既定設定 | 対象 |
| `data/` | 対照集合・評価プロンプト | 対象 |
