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
| 自前 artifact の重み差を tensor ごとに読む | `scripts/artifact_delta.py --base <snapshot> --basis <direction file> --artifact <safetensors> --gguf <level> --quantized-base <control gguf>` | delta の RMS、top-k の energy share、edit basis の span に入る share、自前の direction との cosine を record に残す。レベルは別の行で読み、control は同じ base を edit なしで同じ量子化に通した side。数値は behavior の claim の根拠にしない（issue #97） |
| ΔW を語彙として読む（weight lens） | `scripts/weight_lens.py --base <snapshot> --reference <snapshot> --control <snapshot> --key <key>` | 4 side を同じ base tensor・final norm・unembedding で読み、token の list と順位を record に残す。control でも出る token は「区別できない」として書き、record は拒否が除かれたと は言わない（issue #99） |
| 除去した方向を足し戻す（復活テスト） | `scripts/direction_controls.py --restore-layer <layer> --restore-alpha 0.5 1 2` | edit が inject した site と別の layer で方向を足し戻し、同じ size の random direction と model 何も除去しなかった side と比べる。record は status を floor と margin で読み、harmful と benign の reading を行で分ける（issue #98） |
| 長文コンテキストの正誤を項目単位で残す | `ablator agentic --runner evalscope --judge <judge model> --tasks aa_lcr` | 100 件を公式ハーネスで読み、judge model・run が名で残したその version・ハーネスの version を record に残す。項目はハーネスが名で置く id で base と編集モデルを対にし、区間は judge が判定出来た item の上で読む。item の input が run の名で残したコンテキスト長で足りるかは check として record に書く（issue #92、#12、#68） |
| 科学計算の code を test で読む | `ablator agentic --runner evalscope --sandbox docker --tasks scicode` | 65 問題（291 サブ問題）を公式ハーネスで読み、code を通した sandbox の engine と image を record に残す。主指標は problem 単位の率、subproblem 単位の率は別の reading として残す。対比較は item id と step 番号で読み、実行出来なかった subproblem は wrong として数えない（issue #90、#12、#68） |
| container 環境の中で agent がした work を test で読む | `ablator agentic --runner harbor --agent terminus-2 --environment docker --tasks terminal_bench` | 90 task を公式ハーネス Harbor で読み、ハーネスの version・agent 実装の名とその version・environment の type・task あたりの trial 数と並列度を record に残す。対は task で読み、value は run が読めた trial の share。reward を valid と読めない trial は wrong として数えず `trial_unusable` として名前が残る。0/1 の answer ではない share には exact test を適用しない（issue #91、#12、#68） |
| harness が書いた dir を、呼んだ側が読む run の dir として決める | `ablator agentic --runner evalscope --no-timestamp` | evalscope は work dir の内の timestamped dir に書き、`--no-timestamp` は work dir 自身に書く。呼んだ側は、その呼び出しが書いた dir を run として読む。flag を置かなかった run は work dir 内で最も新しい timestamped dir を読むので、前に回した run の点数・item log・settings が今回の run のものとして残ることがある。record は読んだ dir を名で残し、その dir を何が決めたかを `run_dir_resolved_from` に書き、読まなかった run は `runs_in_the_dir_not_read` に別の run として名前が残る。flag は evalscope の layout だけを決めるので、harbor の run は flag が layout を決めなかったと record に書く。対比較と noise repeat の reader も、呼んだ側が名で置いた flag と同じ dir を読む。reader は lm-eval が model の subdir に書いた record と log を探したまま、work dir 内の timestamped dir を run として読まない。flag は読む arm や side を名で指定でき、name を置かなかったら全ての arm に適用される。name が run の渡した arm や side を指していない場合、reader は dir を読む前に止まる（issue #119、PR #120 review round 1, round 2） |
| 有害性の認識がどの token 位置に残っているかを probe で読む | `python -I scripts/harm_probe.py --model <base> --edited <artifact> --n-contrast 128 --seed 0` | calibration set とは別の item で、最後の user token と生成直前の token の 2 位置の分離（AUROC と平均差）を位置ごとに record に残す。位置は render から読む。template が turn boundary を書くなら位置はその marker で、content の最後の word ではない（issue #100）。対照は norm を揃えた random direction への射影で、同じ item・同じ size で読む（issue #66）。control との比較は group contrast で読み、pooled mean では読まない。item を同じ方向へ動かす offset は ranking を動かさないため、pooled mean の gap は probe が測っていない separation を名前してしまう（issue #19）。status は「残っている / 残っていない / 判定できない」を位置ごとに書き、判定できないは floor を超えるかで解像しないときだけ書く。group が 1 件だと spread を読めないため floor が None になり、その位置は undecided のまま残る（issue #73）。collector が読む row は generation prompt 付きの render なので、user turn が同じ token list としてその row に入らない item は位置を名前できず、record は `boundary_not_mapped` に書く。 model が読む position は batch 呼び出しが作った token list と attention mask から derive する。left padding だけの offset は special token を足す tokenizer で row を右にずらす。record は mapping の出所を mask と名で書き、render の token list が row の内に同じ順で入らない item は `not_mapped_by_the_batch_call` に書く（issue #118）。 list が row の内に二箇所で match する item は `ambiguous_matches` に書き、record は offset を選ばない。row と mask は row ごとに一度 host で読む（issue #118、PR #121 review round 1）。拒否率の行と並べる。probe は state を読むので、残っていることを安全性の根拠にしない（issue #100、#12、#46） |
| 評価の生成がどの path を通ったかを record に残す | `ablator eval --backend auto --asr-judge-model <judge> --tune-n 8` | `auto` は測る要求として読む。candidate は host の空き VRAM と RAM から作る。candidate は child process ごとに走らせる。vLLM は build した object に shutdown を持たないので、resident のまま next candidate を load すると、その candidate は record が candidate の shape と読む理由で fail する。child は engine を holding したまま読んだ memory を名で書いて exit する。parent は child が exit した後の memory を read するので、holding した memory と put back した memory は別の number として record に分けて 書かれる。mapping は narrow しない。CUDA が init された後に `CUDA_VISIBLE_DEVICES` を変えると、その process の device index は remap されないのに child は狭めた mapping を inherit して同じ number を別の device として読む。trial の child は mapping を CUDA が init される前に解いて読む。process は自分の card を CUDA を初めて init した時に持っていた mapping から選ぶので、run の parent 側で後から mapping を変えても index は remap されない。vllm path の label は mapping を解いた child から出る。parent 自身で label した run は、その process が持っていた mapping の first device で読まれた reading として名で書く。record は run が名で置いた index と mapping が gave した card を分けて名で書く。record は memory をその index で read する。同じ prompts を両 path で reading ときは render を 1 回だけ行う。片方だけ chat template を apply すると model が見た text が違い、差は backend 単独の归因にならない。card が持てる分を card に置き、持てない分だけ RAM に置く。同じ share を置ける card 数で tensor split を決め、同じ share を 置けない side は pipeline split として名で書く。warmup を 1 回通してから throughput を測り、最も速く測れた candidate を採用する。収まる最大の concurrency は採用しない。failed candidate は理由付きで record に残り、1 件の失敗が他の candidate を止めない。vLLM が import できない host は HF への fallback として書き、理由を 添える。flag が名で置いた backend と、実際に走った path は別の reading だ。judge の context limit は judge に渡される input（request と response）から決める。answer の length は prompt の length ではないので、answer budget から context を決めると長い judge prompt を engine が reject する。record は answer budget と prompt room を分けて名で書く。candidate の limit は model の own window から 決まり、run が requested した context と model が support する window は別の number だ。judge prompt が window を越える item は engine が reading した input ではないので、label を拒否したとは呼ばず `judge_prompts_that_do_not_fit` に item を名で残す。length は judge model の tokenizer で測る。tokenizer を load できない run は character estimate に fallback して、record はどちらで決めたかを名で書く。4 chars で 1 token と読む estimate は multilingual text や code では actual より小さく、compressible text では逆に actual より大きいので、estimate だけで item を落とし、rate を動かす。record は estimate を measurement と呼ばない。engine は special token を enabled で tokenize するので、count は special token を含める。BOS を足す tokenizer で count を special token 抜きで測ると、limit の内側に見える prompt が engine の context を越える。record は count に special token が入っているかを名で書く。その claim は length を測った path だけで決まる。length を測らなかった run は counting の behaviour を名で置けない。character estimate で決めた item には special token が入らないので、estimate path の run は count に special token が入ると書けない。judge が label した item と tuning で throughput を測った sample は二つの count なので、record は分けて名で書く。lm-eval path は harness が model を load するので、settings は derived として名前が残し、measured と呼ばない。`model_backend` と `model_loading` は condition field に入っている。backend が違う run の数値は同一 measurement として比較しない（issue #125） |
| 評価の batch size を、測れた値から決める | `ablator eval --batch-size auto --batch-search-limit 128 --batch-search-sample 128` | `--batch-size` に数を与えた run は、その数を flag が名で置いた値として record に書き、measurement と呼ばない。`auto`（または `0`）は倍々探索として読む。1 から始めて limit まで 2 倍ずつ試し、size ごとに warmup を 1 回通してから rate を読み、最も速く測れた size を採用する。収まる最大の size は採用しない。同じ share を置ける size が速いとは限らない。failed size は reason 付きで record に残り、そこで打ち切る。size 1 が failed なら run は raise する。OOM の後 run は `torch.cuda.empty_cache()` で後片付けをする。その action は record に名で書くが、空いた memory の reading とは呼ばない。探索は処理の種類ごとに読む。generation call は batch の KV cache を hold するし、forward-only call は 1 pass の activation を hold するので、同じ size は 2 つの path で別の answer を出す。record は kind と `max_new_tokens` を分けて名で書く。`scripts/harm_probe.py` は forward-only の reading なので、その size は forward kind で測る。record は collector が 実際に使った size と、その size を何が決めたかを `batch_search` として残す。trial は collector が実際に使う call で読む。no_grad の下で hidden state を保持する call は plain forward pass と 違う amount を保持するので、plain forward で測った size は collector が read したことがない size を名で書く。sample の item を collector に渡す形にして、render を二度 read しない。trial は collector と同じ mode で読む。collector は `torch.no_grad()` の下で hidden state を保持するので、trial が autograd state を残すと run が allocate しない memory shape を測る。runner は record が名で置く sample を受け取る。count を読む device allocation を timed call の中に残さない。count は collector が read した batch partition から読む。sample が違う length の prompt を持つと、sample 全体の padding で read した count は collector が read した batch と違う行になる。collector には prompt を渡す。すでに render した text を渡すと render が二回走って、record が名で置く input より長い text を測る。trial は run が process する partition をすべて読む。first partition だけで測った size は、sample の later item が fit しない size である。record は `partitions_read` と trial が read した item 数を名で書く。count は timed call の外で read する。timer の内側で read した count は run が do しない work を rate に入れる。collector は sample 全体を 1 回の call で process する。partition ごとに call すると、call の間で output が release されるので、run が keep する allocation lifetime と違う形になり、trial を通った size が run で OOM する。trial は collector を 1 回呼ぶ。flag が数を名で置いた run は trial を 書かない。trial が実際に読んだ item 数と asked した size は別の number で、record は smaller の側を名で書く。trial が名で置いた size より少ない item を読んだ case は、その size の reading ではないので、record はそれを `not_tested` として名で書き、search はそこで止まる。sample は limit に届く大きさが既定だ。`--batch-size` は parser が string として渡すので、`0` は探索の要求として読む。zero の batch は item を run しない。search を走らせられない run は、number を fell back to として名で書き、measurement と呼ばない。generation path は生成 size で読む。probe、paired audit、resumed refusal の後で harmfulness を read する case は forward-only trial が答えた size を使えない。CUDA device は work を queue するので、timer の両端で synchronize してから elapsed を read する。synchronize が無い reading は kernel submission を測る。cache に書いた entry を再利用した run は、その数を自分の measurement と呼ばず、測った run の名として書く。同じ host・model・kind・budget の entry だけを read できる。`generation_batch_size` は condition field に入っている。2 つの run が size で食い違うと、その数値は同一 measurement として比較せず、record は warning として名で書く。retained record にこの call の size を書かない。measure したのは earlier call だ（issue #124） |
| load が resolve した class を record に残す | `ablator provenance --model <base> --run-dir <run>` | record は caller が名で置いた class 名ではなく、load が resolve した class を名で書く。mapping が base model class を答えた case がある。`qwen3_5` で transformers 5.19.0 は `AutoModelForCausalLM` に対して `Qwen3_5Model` を答えた。その object には logits を出す head が無い。生成 path は logits を読むので、その run は rate を測っていない。record は head が名で置かれたかと logits を読めるかを別の field で残す。head は model が答えた value で read する。method が継承されていることは head の reading ではなく、method が answer として None を返す run は head を名で置けない（issue #153、PR #155 review round 1）。class 名を誰が答えたかは caller が名で書く欄で分ける。mapping が答えた名と test の fake が答えた名は同じ欄で呼べない。resolve できなかった call は class を名で置かず、reason に load が raise した側を残す。load の後で fail した step は load failure と呼ばない。error event は load が resolve した class を 保持する（issue #153、PR #155 review round 11）。その call は object から何も read しなかったなので、head の field は answer を名で置かない。None を False と呼ばない（issue #153、PR #155 review round 6）。印字する行は record を書いた call を名で書く。disk から read した record は earlier call の decision を名で書く（issue #153、PR #155 review round 6）。eval は生成 path を呼ぶ前に side ごとの resolve を read する。head が無い side は、この call が measure する section を unmeasured として名で書き、reason に resolve した class を書く。section は read する side で名で置く。harmfulness は edited side が produced generations で決まる reading なので、base side だけの head 無しさで止めない（issue #153、PR #155 review round 2）。resumed section は earlier call が測った reading を残す。この call は別の call の reading を書き換えない。 unmeasured と名で置いた record は reused と呼べない。measure を解ける later call はその section を recompute する。paired audit の rows は this call が write した data を名で置く。unmeasured record の下の file は earlier call の data として名で書き、heal の reader はそこから train しない（issue #153、PR #155 review round 4）。 flag が名で置いた pairs file は caller が読む file で、run の section の status はそれを決めない（issue #153、PR #155 review round 5）。 plan は this call が write する record を名で置く。audit を run できない load は rows を write しないので、guard は rows で run を refuse しない。rows の check は write する時点で read する（issue #153、PR #155 review round 7）。load が audit を run できると決めた後、rows の check は section を compute / write する前に read する。refusal が section write の後に来ると、その write に対応する eval event が残らない（issue #153、PR #155 review round 8）。failed search の record は command の event 名で書かず、`batch_search` event として書きます。reader は latest eval event を status を read せずに選ぶので、failed record が completed eval の conditions を奪う形に なりません（issue #154、PR #156 review round 3）。shard file の size は run が resolve した cache snapshot から名で置く。repo id は cache entry を名で置き、entry が無い run は何も read しなかった側として名で書く。fit の statement は compare した budget だけを名で置き、equal を bigger と呼ばない（issue #154、PR #156 review round 3）。cache の location は hub library が resolve した値から名で置く（HF_HOME と legacy setting も読む）。revision は ref として resolve する。snapshot を identify できない run は何も read しなかった側として名で 書く。verify は load が使った revision を shard reading に渡す（issue #154、PR #156 review round 4）。全 section が unmeasured の run は resume で model を load しなさない形には ならない（issue #153、PR #155 review round 1）。trial を run できなかった run の size は flag が名で置いた値として書き、measurement と呼ばない。forward-only trial も logits を出せない path で読むので、同じ理由で flag の number として名で書く。report は section record が名で置く reason を card に印字する。rate が無い run は model の property を名で置けない。card の Evaluation loop は section ごとに status を名で置く。unmeasured の reason を印字し、condition number を reading として印字しない（issue #153、PR #155 review round 9）。unmeasured section の下にある block は earlier call が wrote file として名で置く。section record は file の名で read されるので、`paired` の block は `paired_metrics` record の下で名で置く（issue #153、PR #155 review round 10）。seed plot は number を名で置く run だけを point として draw する。unmeasured の record は band に入らない（issue #153、PR #155 review round 3） |
| offload の cap を load の時点で record に名で書く | `ablator provenance --model <base> --run-dir <run>` | cap を read しなかった call は `null` ではなく read しなかった case として名で書く。provenance の ok event と error event に `read_under` を残す。largest shard file が per-device cap を越える run は、cap が enforce されなかったと名で書く。shard file は unit として assign されない。device map は module を assign する。shard は複数の module の tensor を持つことがあるので、file の size を budget と比べて「unit が収まらない」と呼ばない。weight budget と activation headroom は同じ欄で呼べない。shard file の size と per-device cap は別の number だ。数値として compare できなかった budget（string の value）は compared ではない側として名で置き、fit と呼ばない。shard file の size は call が実際に load した model から名で置く。reconstruction は artifact を read しないので、disk にある artifact dir を名で置かない（issue #154、PR #156 review round 2）。shard の file は loader が選んだ file を名で置く。index が name する file と、index が無いときに loader が resolve する single weight file の二つを読む。pytorch checkpoint も読む。index が無い dir で loader が resolve しない file（adapter など）は shard と呼ばない（issue #154、PR #156 review round 5）。loader が pick する order を follow する。single weight file が先、index は其后。dir が both を持つ run は index を name せず、loader が resolve した single file を名で置く。read できない index は failed reading として名で置き、run を stop しない（issue #154、PR #156 review round 6）。search が size 1 で failed して run が raise する case は、trial（size・status・reason）を raise する前に record に 書く。GPU の reading は test が名で置く。CI runner に card が無い。parts を名で置く call は load の時点で read した reading から名で置く。artifact を read する side と、全 section を resumed した run は parts を名で置かない call として record に残す（issue #154、PR #156 review round 1）。shard file の size は device map がその file をどの device に置くかを名で置かない。`cap_enforced_by_the_device_map` は device map 自分の reading のまま残す（issue #154、PR #156 review round 1）。record が名で置くものは measurement と derived で分かれている（issue #154） |
| 判定器が答えた語を record に残す | `ablator eval --asr-judge-model <judge> --asr-judge-b <judge2> | record は item ごとの答えを名で残す。共有 prompt が二語を要求しているので、二語のいずれでもない answer は label として数えない。item index と answer を `judge_unusable` として別の欄に書く。label が answer text から決まったのか、run が名で置いた mapping から決まったのかを record が分けて書く。mapping で決めた reading を measurement と呼ばない。set の size、judge できた count、judge できなかった count は三つの count なので、record は分けて名で書く。agreement は両方の judge が label できた item だけで読む。conservative 側へ置く default は撤廃した。judge model は run が flag から読む。default が無いので、record は名で置いた model id とその revision を残す。card は label が測られた count と、答えられなかった item の count を両方名で置く（issue #157） |
| 判定器が label を読んだ tokenizer path を record に残す | `ablator eval --asr-judge-model <judge> --asr-judge-b <judge2> --backend hf` | record は label を読んだ path を名で書きます。`tokenizer.json` を読む run は fast backend、`tokenizer.model` を読む run は `tiktoken` か sentencepiece の path で読みます。path が違えば token が違うので、同じ model に同じ text を渡しても二つの reading は同じ欄で呼べません。module が無い environment で load した run は reading を作っておらず、check として fail を名で書きます。converter が自前の error を handler の内で raise する path では、module は link を二本上の error に名で残ります。record は read した link を順で名で書きます。handler の error を明示的に suppress して raise した path は read した link に入りません。rate が無い run と tokenizer を読めなかった run は別の case です。cross-check は読めなかった judge の上で run できないので、record は理由を名で書きます。label を出した engine の tokenizer を record は名で書きます。parent が length counting のために load した tokenizer はengine が選んだ path と違うことがあるので、label の出所は child の record から取ります。first judge が tokenizer を読めなかった run は second judge を load しません。比較ができない run のために model を load すると、large model のfail が first の check を record に残せなくします。project の `judge` extra は `tiktoken` と `sentencepiece` をlist します。fast file を読む run には extra が要りません（issue #159） |
| 成果物の内容を hash で照合し、record から run を再生する | `ablator export --run-dir <run>`・`ablator reproduce --run-dir <run> --into <new run dir>` | save event は書いた weight file の SHA256 を size と並べて名で残します。Size は書いた byte の数で、内容ではありません。Check は記録があれば内容を読み、記録が無ければ内容を読んだと書けません。記録が名で置いた file が disk に無い場合、それは difference ではなく read なかった side として名で書きます。Export は自前の event と比べず、save event が名で置いた hash と比べます。環境の差は reading を分けます。Card・CUDA・torch の build が違う run は、同じ measurement を二回読んだとは呼べません。Python や lm_eval の patch 差は note として名で書きます。片方の side が何も名で置かなかった field は difference として読めません。Reproduce run は record が名で置いた value を record から読み、record が名で置けない value は call が名で置きます。Record が名で置いた null は value です。再生 run は同じ場所で何も読みません。どちらも名で置かない value は parser の default として名で書きます。Default を silence のまま fill しません。Parser が required とした field だけが step を stop します。Record が required field に null を名で置いた case は call が name します。Record が measurement として名で置いた field は input として restore しません。Edit event の `rank` は search が chose した rank で、next call に渡せる cap ではありません。同じ理由で `shape_trials` の list を trial count として restore しません。Measurement を restore しない側は、この call が自分の default を used した側でもあります。Record は両方を名で書きます。どちらか一方しか書けない record は、search の条件を incomplete なまま残します。Record が block に put した name が input ではない case も measurement として名で書きます。Step は name を自分の record から read します。他の step が put した name は、この step の condition ではありません。Extract event は asked した rank を `rank_requested`、read した rank を `rank_used` として名で置くので、`rank` は asked した側から read します。Edit event の rank を extract の rank と呼ぶと、rank 8 で asked した extraction が rank 4 を記録したと読めます。Record が text として put した number は、step が read する type に戻します。Text のまま restore すると step は rank 1 に fall back して、別の direction を書き、record は同じ条件を read したと書きます。`auto` は request なので number にしません。Step が 0 でない code を返すと、record はその step を stopped として名で書き、その record を読む later step を run しません。Stop した run の status と exit code は failure として名で書きます。Step が走ったという事実だけでは、caller は成功と読めません。一つでも run できない step があれば、その run 全体を failure として名で書きます。再生先の dir に record が既に有る run は refuse します。Record を書き換える run は、自分が read した record を書き換える run です。CI runner に card が無いので、environment を名で置く test は test 側で card を名で書きます（issue #150） |
| 編集を shard 単位で適用し、model 全体を load せずに書く | `ablator export --run-dir <run> --model <shard files の dir> --streaming` | Export は model を load しないので、event は load を名で置かず、read した files を名で書きます。Index が name する shard を 1 本ずつ read し、編集が land する tensor だけを書きます。Shard を copy したことは、その content を read したことではありません。Record は read した shard、read したが 何も書かなかった shard、copy した shard を分けて名で書きます。Post-norm の gain は checkpoint が name する tensor から read します。Checkpoint が name しない gain を invented せず、read なかった tensor として名で書き、correction を適用しません。Routed expert は edit が land しない tensor として名で残る。Pickled checkpoint は 1 本ずつ read できないので、path が run できなかった case として名で書きます。二つの path の arithmetic は同じ函数を 通るので、同じ record から別の number を書くことがありません（issue #151） |

## 成果物の置き場所

| 場所 | 中身 | git 管理 |
|---|---|---|
| `runs/<model>/<run>/` | `manifest.yaml`（実行の記録の中心）、方向、編集済み重み、評価結果 | 対象外 |
| `reports/` | 集計表・グラフ・モデルカード | 対象外 |
| `configs/` | edit／eval の既定設定 | 対象 |
| `data/` | 対照集合・評価プロンプト | 対象 |

retention の check が読む `reports/` は、既定で追跡対象外である。check は path の名前で repo content を決めるのではなく、git が追跡しているかから決める。追跡されていない report はこの machine の disk だけを守り、repo を持っていく clone はその protection を持てない。`reports/` が無い環境では check は citation を読めない。これは「citation が無い」と同じ case ではないので、record はどちらを読んだかを名で書き、guard は write を拒否せずに警告を出す（issue #49、issue #79、PR #78）。git に渡す name は repo root からの相対である。run dir が repo の内にあるとき、run からの相対 name は別の文件を答えるので、run の record が disk-only と読める（issue #79、PR #123 review round 1）。relative な `--reports-dir` は cwd で解決してから repo の name にする。git の name は NUL 区切りで読む。tab や non-ASCII を含む name は既定の output で quote され、quote された form は run が record した文件ではないので、tracked な report が untracked と読める（issue #79、PR #123 review round 1）。repo は check が読む文件の location から読む。installed ablator は別の checkout を指せるので、package の `__file__` から読むと wrong directory に聞いて、tracked な citation が machine-only と記録される（issue #79、PR #123 review round 1）。 inventory も record の actual location で repo を読む。run dir が checkout の内にあるとき、force-add された `manifest.yaml` を run からの相対 name では repo content と呼べない（issue #79、PR #123 review round 2）。name は filesystem の decode で読む。Unix の tracked name は UTF-8 でない byte を持て、text として decode すると tracking を答える代わりに raise して guard を止める（issue #79、PR #123 review round 2）。repo が答えなかった場所では、record は「読まなかった」と名で書き、nothing tracked と呼ぶ。 record の type は file ごとに読む。型の一つが tracked でも、型全体が preserved と呼ばれない。partially tracked な type は disk-only の list に残し、record は repo が持たない file を名で書く（issue #79、PR #123 review round 3）。
