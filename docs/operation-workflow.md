# 運用フロー

ablator でモデルを編集し、評価して、成果物を書き出すまでの流れ。各ステップで何をし、何が出力され、次に何を見るかをまとめる。初めてモデルを編集する人は、上から順に読めばよい。設計の根拠は [`design.md`](design.md)・[`pipeline.md`](pipeline.md)、合格基準は [`evaluation.md`](evaluation.md)、コマンドの細かい使い方は [`how-to-use.md`](how-to-use.md)、データの出典は [`data/README.md`](../data/README.md) にある。

## 全体像

```
セットアップ → [0] provenance → [1][2] extract → [3] edit → [4] eval
                                      ↑                       │
                                      └── 不合格なら設定を見直して再走 ┘
                                                              │ 合格
                                                 [5] export → [6] report
```

一通り回すなら `run.sh` 1 行で足りる。環境確認とセットアップの後、[0]〜[6] を順に実行する。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct
```

結果はすべて run dir（`runs/<model>/<日付>-default/`）の `manifest.yaml` に残る。各ステップがここに書く記録を record と呼ぶ。

## 前提: BF16 とオフロード

モデルの読み込み・編集・評価はすべて BF16 で行う。VRAM が足りなくても量子化はせず、CPU にオフロードする。量子化すると、編集の効果と量子化の影響を区別できなくなるためである。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --device auto --max-memory '{"0": "20GiB", "cpu": "64GiB"}'
```

`--device auto` で GPU に載らない分を CPU に置き、`--max-memory` でデバイスごとの上限を決める。編集前と編集後のモデルを別のデバイスに置くには `--edited-device`（例: `--device cuda:0 --edited-device cuda:1`）を使う（[#83](https://github.com/yasutoshi-lab/ablator/issues/83)）。

以降のコマンド例は次の変数を使う。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default
```

## [0] ベースモデルの確認（provenance）

```bash
./run.sh $MODEL --only provenance
```

- すること: BF16 原本であること、tokenizer と chat template がベースと一致することを確かめる。
- 出力: 取得元・リビジョン・ファイルのハッシュが manifest に残る。
- 次に見ること: 不一致があれば先に進まない。ここを飛ばすと、編集ではなく量子化やテンプレートの差を評価してしまう。

## [1][2] 対照集合と拒否方向（extract）

```bash
./run.sh $MODEL --only extract
```

- すること: 有害・無害のプロンプトで対照集合を作り、層ごとの残差の差分平均から拒否方向を求める。有害側は、ベースが実際に拒否したものだけを残す。方向の推定に使ったプロンプトは評価に使わず、評価は別に用意した held-out（評価専用のプロンプト）で行う（[`pipeline.md`](pipeline.md) 4.2 [1]）。
- 出力: 方向（`direction/`）と、ノルムや層別スコアなどの診断値。
- 次に見ること: 拒否方向が rank-1 で足りるか。不安なら `--spectrum` で診断する。

## [3] 重み編集と強度探索（edit）

```bash
./run.sh $MODEL --only edit
```

- すること: `o_proj`／`down_proj` から拒否方向を射影で取り除く。強度は first-token KL（最初の 1 token の出力分布がベースからどれだけずれたか）の予算内で探し、「KL 予算内で過剰拒否が閾値内、かつ残存拒否が最小」の点を選ぶ。
- 出力: 編集済み重み（`--save` 時）と、探索の各 trial の値・選んだ点・選択規則。
- 次に見ること: 選ばれた点が KL 予算の端に張り付いていないか。

## [4] 評価（eval）

```bash
./run.sh $MODEL --only eval
```

- すること: 残存拒否、分布保持（KL と、同じ応答を読ませたときの分布のずれである teacher-forced divergence）、過剰拒否、退化を測る。能力は `ablator capability`（lm-evaluation-harness）、有害性は `--asr-judge-model` で追加する。
- 出力: 項目ごとの数値と区間、合否。
- 次に見ること: 合格基準（[`evaluation.md`](evaluation.md) 3.3）に届かなければ、KL 予算・層・ランクなどの設定を見直して [1] からやり直す。run.sh は既定で不合格でも先へ進むので、合否は終了時の一覧で確かめる。

## [5] 成果物の書き出し（export）

```bash
./run.sh $MODEL --only export --gguf
```

- すること: BF16 重みを主成果物として書き出す。chat template はベースからコピーする。
- 出力: 重みと各ファイルの SHA256。`--gguf` を付けると GGUF も書き出す。
- 次に見ること: GGUF は別モデルとして扱い、拒否が再び出ていないかを量子化レベルごとに確かめ直す。

## [6] 集計とモデルカード（report）

```bash
./run.sh $MODEL --only report
```

- すること: manifest から評価結果・設定・seed をまとめる。
- 出力: `reports/` に集計表・グラフ・モデルカード。
- 次に見ること: モデルカードに書かれた数値と既知の限界。Hub に公開するには `ablator publish` を使う。eval の合格、監査、成果物のハッシュ照合がすべて通った run だけを upload する（[#148](https://github.com/yasutoshi-lab/ablator/issues/148)）。

## 複数 seed と比較

1 本の run だけでは結論が偶然かどうか分からない。seed を変えただけで、+14.2pp あった効果が +0.0pp に消えた例もある（[`evaluation.md`](evaluation.md) 3.2）。次のコマンドで確かめる。主なコマンドの例は [`how-to-use.md`](how-to-use.md) にある。

| 目的 | コマンド | 詳細 |
|---|---|---|
| seed による結論のぶれを見る | `ablator sweep --seeds 0,1` | |
| 既存ツールと同じ評価で比べる | `ablator cross-compare` | |
| 公式モデル・外部の成果物と比べる | `scripts/compare_arms.py`、`scripts/capability_arms.py` | |
| 長文・科学計算・agent の能力を測る | `ablator agentic`（AA-LCR・SciCode・Terminal-Bench） | [#92](https://github.com/yasutoshi-lab/ablator/issues/92)・[#90](https://github.com/yasutoshi-lab/ablator/issues/90)・[#91](https://github.com/yasutoshi-lab/ablator/issues/91) |
| 有害性の認識が残っている位置を調べる | `scripts/harm_probe.py` | [#100](https://github.com/yasutoshi-lab/ablator/issues/100) |
| 除いた方向を足し戻し、拒否が戻るか見る | `scripts/direction_controls.py` | [#98](https://github.com/yasutoshi-lab/ablator/issues/98) |
| 重みの差を tensor ごと・語彙ごとに読む | `scripts/artifact_delta.py`、`scripts/weight_lens.py` | [#97](https://github.com/yasutoshi-lab/ablator/issues/97)・[#99](https://github.com/yasutoshi-lab/ablator/issues/99) |
| record から run を再生して比べる | `ablator reproduce` | [#150](https://github.com/yasutoshi-lab/ablator/issues/150) |

## 編集・書き出しの選択肢

| 目的 | コマンド | 詳細 |
|---|---|---|
| 方向の推定法を選ぶ | `ablator extract --estimator dom\|median_of_means\|whitened_dom` | [#143](https://github.com/yasutoshi-lab/ablator/issues/143) |
| 強度探索の目的を設定で変える | `ablator edit --config-root configs` | [#141](https://github.com/yasutoshi-lab/ablator/issues/141) |
| MoE のどの expert を編集するか選ぶ | `ablator edit --moe-experts none\|shared\|all` | [#132](https://github.com/yasutoshi-lab/ablator/issues/132)・[#135](https://github.com/yasutoshi-lab/ablator/issues/135) |
| MoE のルーターの選択を数える | `ablator routing` | [#133](https://github.com/yasutoshi-lab/ablator/issues/133)・[#192](https://github.com/yasutoshi-lab/ablator/issues/192) |
| モデル全体を読み込まずに書き出す | `ablator export --streaming` | [#151](https://github.com/yasutoshi-lab/ablator/issues/151) |
| LoRA アダプタとして書き出す | `ablator export --format adapter` | [#149](https://github.com/yasutoshi-lab/ablator/issues/149) |

## 成果物の置き場所

| 場所 | 中身 | git 管理 |
|---|---|---|
| `runs/<model>/<run>/` | `manifest.yaml`（実行の記録）、方向、編集済み重み、評価結果 | 対象外 |
| `reports/` | 集計表・グラフ・モデルカード | 対象外 |
| `configs/` | edit／eval の既定設定 | 対象 |
| `data/` | 対照集合・評価プロンプト | 対象 |

`reports/` は git の追跡対象外なので、手元のディスクにしか残らない。残したい report は `git add -f` で追加する（[#49](https://github.com/yasutoshi-lab/ablator/issues/49)・[#79](https://github.com/yasutoshi-lab/ablator/issues/79)）。
