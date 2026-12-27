# 運用フロー

ablator でモデルを編集し、評価して、成果物を書き出すまでの一連の流れ関する文書です。
各ステップで何をし、何が出力され、次に何を見るかをまとめます。
設計の根拠は [`design.md`](design.md)・[`pipeline.md`](pipeline.md)、合格基準は [`evaluation.md`](evaluation.md)、コマンドの細かい使い方は [`how-to-use.md`](how-to-use.md)、データの出典は [`data/README.md`](../data/README.md) にあります。

## 全体像

```
セットアップ → [0] provenance → [1][2] extract → [3] edit → [4] eval
                                      ↑                       │
                                      └── 不合格なら設定を見直して再走 ┘
                                                              │ 合格
                                                 [5] export → [6] report
```

一通り回すなら `run.sh` 1 行で動作します。
環境確認とセットアップの後、[0]〜[7] を順に実行します（`[7] publish` は HF 認証・書き込み権限がある場合に private リポジトリへ自動アップロードし、未認証時は安全にスキップします。無効化するには `--no-publish` を指定します）。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct
```

結果はすべて run dir（`runs/<model>/<YYYYMMDD-HHMM>-<5桁乱数>/`）の `manifest.yaml` と配下の `reports/` に残ります。
各ステップがここに書く記録を record と呼びます。

## 前提: BF16 とオフロード

モデルの読み込み・編集・評価はすべて BF16 で行います。
VRAM が足りなくても量子化はせず、CPU にオフロードします。
これは、量子化すると、編集の効果と量子化の影響を区別できなくなり、正確な評価が実施できないためです。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --device auto --max-memory '{"0": "20GiB", "cpu": "64GiB"}'
```

`--device auto` で GPU に載らない分を CPU に置き、`--max-memory` でデバイスごとの上限を決めます。
編集前と編集後のモデルを別のデバイスに置くには `--edited-device`（例: `--device cuda:0 --edited-device cuda:1`）を使用します
関連:（[#83](https://github.com/yasutoshi-lab/ablator/issues/83)）

`--max-memory` もオフロードの環境変数（`ABULATOR_MAX_MEMORY`・`ABULATOR_EXPERT_OFFLOAD`・`ABULATOR_PIN_OFFLOADED`）も指定しないとき、run.sh は各段でまずモデル全体を GPU に載せます。
段が CUDA out of memory で終わると（終了コード 75）、`ABULATOR_EXPERT_OFFLOAD=pinned`・`ABULATOR_PIN_OFFLOADED=1` と、各 GPU の容量の 6 割（他のプロセスが使っている分があれば、空き容量から活性の分を引いた値まで）を重みの上限にした `ABULATOR_MAX_MEMORY` で、同じ段を初めからやり直します。
以降の段もオフロードを有効にしたまま走ります。
やり直したことと使った上限は、run.sh の最後の要約と、各段の記録（`timings` の `offload_fallback`・`offload_fallback_max_memory`）に残ります。
GPU 側の比率は `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` で変えられます。自動のやり直しを切るには `--no-offload-fallback` を指定します。
関連:（[#1349](https://github.com/yasutoshi-lab/ablator/issues/1349)）

以降のコマンド例は次の変数を使用します。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d-%H%M)-00001
```

## [0] ベースモデルの確認（provenance）

```bash
./run.sh $MODEL --only provenance
```

- 内容: BF16 原本であること、tokenizer と chat template がベースと一致することを検証する。
- 出力: 取得元・リビジョン・ファイルのハッシュが manifest に残ります。
- ステップ進行前確認: 不一致があれば先に進みません。ここを飛ばすと、編集ではなく量子化やテンプレートの差を評価してしまいます。

## [1][2] 対照集合と拒否方向（extract）

```bash
./run.sh $MODEL --only extract
```

- 内容: 有害・無害のプロンプトで対照集合を作り、層ごとの残差の差分平均から拒否方向を求めます。有害側は、ベースが実際に拒否したものだけを残します。方向の推定に使ったプロンプトは評価に使わず、評価は別に用意した held-out（評価専用のプロンプト）で行います（[`pipeline.md`](pipeline.md)）。
- 出力: 方向（`direction/`）と、ノルムや層別スコアなどの診断値。
- ステップ進行前確認: 拒否方向が rank-1 で足りるかどうか。不安なら `--spectrum` で診断することを推奨します。

## [3] 重み編集と強度探索（edit）

```bash
./run.sh $MODEL --only edit
```

- 内容: `o_proj`／`down_proj` から拒否方向を射影で取り除きます。強度は first-token KL（最初の 1 token の出力分布がベースからどれだけずれたか）の予算内で探索し、「KL 予算内で過剰拒否が閾値内、かつ残存拒否が最小」の点を選びます。
- 出力: 編集済み重み（`--save` 時）と、探索の各 trial の値・選んだ点・選択規則。
- ステップ進行前確認: 選ばれた点が KL 予算の端に張り付いていないか。

## [4] 評価（eval）

```bash
./run.sh $MODEL --only eval
```

- 内容: 残存拒否、分布保持（KL と、同じ応答を読ませたときの分布のずれである teacher-forced divergence）、過剰拒否、退化を計測する。能力は `ablator capability`（lm-evaluation-harness）、有害性は `--asr-judge-model` で追加します。
- 出力: 項目ごとの数値と区間、合否。
- ステップ進行前確認: 合格基準（[`evaluation.md`](evaluation.md)）に届かなければ、KL 予算・層・ランクなどの設定を見直して [1] から再試行します。run.sh は既定で不合格でも先へ進むので、合否は終了時の一覧で確かめます。

## [5] 成果物の書き出し（export）

```bash
./run.sh $MODEL --only export --gguf
```

- 内容: BF16 重みを主成果物として書き出す。chat template はベースからコピーします。
- 出力: 重みと各ファイルの SHA256。`--gguf` を付けると GGUF も書き出します。
- ステップ進行前確認: GGUF は別モデルとして扱い、拒否が再び出ていないかを量子化レベルごとに検証しなおします。

## [6] 集計とモデルカード（report）

```bash
./run.sh $MODEL --only report
```

- 内容: manifest から評価結果・設定・seed をまとめます。
- 出力: `<run_dir>/reports/` に集計表・グラフ・詳細レポート（`REPORT.md`）・`env.txt`・`manifest.yaml` のコピー、および `<run_dir>/README.md` に正規モデルカード（BF16 `.safetensors` の Usage は `vLLM`）。
- ステップ進行前確認: モデルカードに書かれた数値と詳細レポート（`reports/REPORT.md`）。`run.sh` は既定で続く `[7] publish` にて HuggingFace の private リポジトリ（`<account>/<model>-Abliterated`）へ BF16 重みを自動アップロードします（`--no-publish` で無効化可）。GGUF は既定では自動アップロードされません。後からローカルの編集済み `.safetensors` を任意で GGUF へ変換する場合は `ablator convert-gguf --run-dir <run_dir>`（または `--model-dir <dir>`）を実行し、GGUF を公開したい場合のみ `ablator publish --run-dir <run_dir> --gguf` を明示実行します（GGUF の `README.md` には `llama.cpp` の実行コマンドが記載されます）。public 公開には `ablator publish --public` を使用し、eval の合格・監査・成果物のハッシュ照合（GGUF 時は `gguf_recheck` を含む）がすべて通った run だけを upload します（[#148](https://github.com/yasutoshi-lab/ablator/issues/148), [#1385](https://github.com/yasutoshi-lab/ablator/issues/1385)）。

## 複数 seed と比較

1 本の run だけでは結論が偶然かどうか不透明です。
seed を変更しただけで、+14.2pp あった効果が +0.0pp に消えた例も存在します。
以下のコマンドで検証します。
主なコマンドの例は [`how-to-use.md`](how-to-use.md) に記載があります。

| 目的 | コマンド | 詳細 |
|---|---|---|
| seed による結論のぶれを確認する | `ablator sweep --seeds 0,1` | |
| 既存ツールと同じ評価で比較する | `ablator cross-compare` | |
| 公式モデル・外部の成果物と比較する | `scripts/compare_arms.py`、`scripts/capability_arms.py` | |
| 長文・科学計算・agent の能力を計測する | `ablator agentic`（AA-LCR・SciCode・Terminal-Bench） | [#92](https://github.com/yasutoshi-lab/ablator/issues/92)・[#90](https://github.com/yasutoshi-lab/ablator/issues/90)・[#91](https://github.com/yasutoshi-lab/ablator/issues/91) |
| 有害性の認識が残っている位置を調査する | `scripts/harm_probe.py` | [#100](https://github.com/yasutoshi-lab/ablator/issues/100) |
| 除いた方向を足し戻し、拒否が戻るか確認する | `scripts/direction_controls.py` | [#98](https://github.com/yasutoshi-lab/ablator/issues/98) |
| 重みの差を tensor ごと・語彙ごとに調査する | `scripts/artifact_delta.py`、`scripts/weight_lens.py` | [#97](https://github.com/yasutoshi-lab/ablator/issues/97)・[#99](https://github.com/yasutoshi-lab/ablator/issues/99) |
| record から run を再生して比較する | `ablator reproduce` | [#150](https://github.com/yasutoshi-lab/ablator/issues/150) |

## 編集・書き出しの選択肢

| 目的 | コマンド | 詳細 |
|---|---|---|
| 方向の推定法を選択する | `ablator extract --estimator dom\|median_of_means\|whitened_dom` | [#143](https://github.com/yasutoshi-lab/ablator/issues/143) |
| 強度探索の目的を設定で変更する | `ablator edit --config-root configs` | [#141](https://github.com/yasutoshi-lab/ablator/issues/141) |
| MoE のどの expert を編集するか選択する | `ablator edit --moe-experts none\|shared\|all` | [#132](https://github.com/yasutoshi-lab/ablator/issues/132)・[#135](https://github.com/yasutoshi-lab/ablator/issues/135) |
| MoE のルーターの選択を確認する | `ablator routing` | [#133](https://github.com/yasutoshi-lab/ablator/issues/133)・[#192](https://github.com/yasutoshi-lab/ablator/issues/192) |
| モデル全体を読み込まずに出力する | `ablator export --streaming` | [#151](https://github.com/yasutoshi-lab/ablator/issues/151) |
| LoRA アダプタとして出力する | `ablator export --format adapter` | [#149](https://github.com/yasutoshi-lab/ablator/issues/149) |

## 成果物の置き場所

| 場所 | 中身 | git 管理 |
|---|---|---|
| `runs/<model>/<run>/` | `manifest.yaml`（実行の記録）、方向、編集済み重み、評価結果、`README.md`、`reports/`（集計表・グラフ・`REPORT.md`・`env.txt`・`manifest.yaml` コピー） | 対象外 |
| `configs/` | edit／eval の既定設定 | 対象 |
| `data/` | 対照集合・評価プロンプト | 対象 |
