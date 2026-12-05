# 使い方

README の「使い方」より細かい操作をまとめる。「セットアップ」と「一括実行を制御する」は初回に通読し、それより後の節は必要なときに引けばよい。

モデルの編集・評価・書き出しまでの判断の流れは [`operation-workflow.md`](operation-workflow.md) にある。テストの回し方は [`development-workflow.md`](development-workflow.md) を参照する。ここに書いたとおりに動かない場合は、[issue forms](../.github/ISSUE_TEMPLATE/) から報告してほしい。

## セットアップ

`./run.sh` が環境確認とセットアップを行う。`uv` が前提で、venv の作成・torch のインストール・本体の editable install（`uv pip install -e`）は run.sh が毎回行う。どれも既に満たされていれば何もしないので、2 回目以降は短時間で終わる。

```bash
./run.sh --check-only --setup dev     # 環境確認だけ
./run.sh --setup-only --setup dev     # 環境確認とセットアップだけ（モデル名は省略できる）
```

`--setup core`（既定）は本体だけを入れる。`--setup dev` は開発用とグラフ出力用の依存（pytest と matplotlib）も入れる。

torch のビルドは環境ごとに違うので、既定では uv に GPU とドライバを見て選ばせる（`--torch-backend auto`）。上書きするには `--torch-backend cpu`・`cu128`・`rocm6.4` などを渡す。

確認項目は、満たさないと止まるものと、表示だけのものに分かれる。

- 止まる項目：`uv` が PATH にあること、`uv pip install` が `--torch-backend` を受け付ける版であること、`pyproject.toml` の `requires-python`（`>=3.10`）を満たす Python を uv で用意できること、リポジトリ直下で実行されていること。どれかが欠けていれば、セットアップに入る前に止まり、何が足りないかと導入方法を表示する
- 表示だけの項目：GPU の有無とドライバ、`--device` の指定と GPU の一致、`HF_TOKEN`（または `huggingface-cli` のログイン）、出力先のディスク空き。GPU が無ければ CPU で動く

`--dry-run` を付けると、環境確認を行い、セットアップと各ステップで実行するコマンド行を表示する。セットアップも各ステップも実行しない。

`uv sync` は使わない。`uv.lock` に合わせて環境を同期すると、`--torch-backend` で選んだ torch が lock の PyPI 版に入れ替わる。そのため、実行は `uv run --no-sync` の形で行う（issue #102）。

## 一括実行を制御する

`./run.sh <モデル名>` は [0]〜[6] を順に流し、各ステップの区切りで人の確認は待たない。ただし、いずれかのコマンドが 0 以外で終わると、そのステップで止まる。失敗したステップ名・コマンド行・終了コードを表示し、後続は実行しない。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit        # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report              # [4] と [6] だけ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval        # [3]〜[4]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --extract-args "--select-layer --spectrum"
```

### 流す範囲は名前でも番号でも指定できる

ステップは名前でも番号でも指定できる。`extract` は [1][2] の組なので、`1`・`2`・`1-2` はどれも同じステップを指す。`--only` に複数を渡すと、実行順はパイプラインの順に並べ直す。`--only` と `--until`／`--from` を同時に渡すとエラーになる。

### run dir と record

run dir は、1 回の実行（run）の成果物を置くディレクトリである。各ステップは、その結果を run dir の `manifest.yaml` に自分の節として書く。この節を record と呼ぶ。

`--run-dir` の既定は `runs/<モデル名の / より後ろ>/<YYYYMMDD>-default`。各ステップはリポジトリ直下で実行される。そのため run.sh は、相対パスの `--run-dir` をリポジトリ直下からのパスと解釈する（issue #102, PR #104 review round 1）。

同じ日に同じモデルで [0] から流し直すと、同じ record を上書きしてしまう。この場合 run.sh は止まり、別名を付けるよう促す（issue #20）。

途中のステップから始めるには、前のステップの record が要る。run dir にそれが無ければ、run.sh は実行前に止まり、指定すべき `--run-dir` を表示する。その record を書くステップが同じ実行の中に含まれていれば止まらない。

Agentic では、ハーネスが書いた dir が record の読む run の dir になる。evalscope は既定で work dir の内の timestamped dir に書く。`--no-timestamp` は work dir 自身に書く flag で、この flag を名で置いた run は、その呼び出しが書いた dir を読む。flag を置かなかった run は work dir 内で最も新しい timestamped dir を読むので、前に回した run の点数・item log・settings が今回の run のものとして record に残ることがある。record は読んだ dir を名で残し、その dir を何が決めたかを `run_dir_resolved_from` に書き、読まなかった run は `runs_in_the_dir_not_read` に別の run として名前が残る。flag は evalscope の layout だけを決めるので、harbor の run では flag が layout を決めなかったと record に書く（issue #119）。`scripts/paired_compare.py` も arm ごとの dir を同じ規則で読み、各 arm の行に読んだ dir とその選択を残す。異なる layout で書かれた arm は、一つの flag では両方を正しく読めない。だから flag は読む arm を名で指定できる。name を置かなかった flag は全ての arm に適用される。name は run が渡した arm を名で置く。run が渡していない name は dir を読む前に拒否される（issue #119、PR #120 review round 2）。二度読んだ差を測る `scripts/null_repeat.py` も同じ規則で読み、左右の dir を別々に読む。record は読んだ dir と、その dir を何が決めたかを side ごとの条件として残す。この flag も side を名で指定できる（issue #119、PR #120 review round 1）。

### 共通の引数は各コマンドの既定値を上書きする

共通の引数は、各コマンドの既定値を上書きする。

| 引数 | 渡す先 |
|---|---|
| `--seed 0` | extract と edit に同じ値で渡す |
| `--rank 4` | extract と edit に同じ値で渡す |
| `--device` | モデルを読むステップ（provenance もモデル全体を読むので渡す） |
| `--edited-device` | edit と eval（base と edited の 2 つを読むステップ） |
| `--max-memory` | 環境変数 `ABULATOR_MAX_MEMORY` として設定。base と edited の load は別々の上限で読む（issue #83） |
| `--suite smoke`、`--benign-set xstest_en` | eval |
| `--gguf` | export |
| `--out reports/` | report |

ステップ固有のオプションは `--extract-args "<args>"` のように `--<ステップ名>-args` で渡すと、そのステップへそのまま届く。

### eval が不合格だったとき

eval は合否にかかわらず終了コード 0 で終わる。例外は、実行前の確認（guard）で実行を断った場合だけである。

不合格の run も report に残しておけば、比較に使える。そのため既定では、不合格でも export と report へ進む。eval の判定は、manifest の record から読んで終了時の一覧に表示する。不合格の時点で止めたい場合は `--stop-on-eval-fail` を付ける。

### 終了時に各ステップの成否と所要時間が出る

終了時の一覧には、`RUN` のパス、report の出力先、各ステップの成否と所要時間が出る。`ablator env` の出力は `$RUN/env.txt` に保存される。

`--setup core` で [6] report を流すとグラフが出ない。matplotlib が無いことは終了時の一覧に表示される。グラフが必要なら `--setup dev` でセットアップする。

## 各ステップを個別に実行する

各コマンドはパイプラインのステップに 1 対 1 で対応し、run.sh が表示するコマンド行と同じ形をしている。`MODEL` と `RUN` は run.sh の既定と同じ組み立て方にしてある。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default

# [0] provenance: BF16 原本・tokenizer/chat template の確認
uv run --no-sync ablator provenance --model $MODEL --run-dir $RUN

# [1][2] 対照集合の構築（B-1 フィルタ込み）＋方向抽出
#   拡充プール（7,881 件）+ サブスペース基底の組み合わせを推奨（data/README.md 参照）
uv run --no-sync ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4

# [3] 重み編集＋KL 予算つき強度探索（ランク自動選択）
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --seed 0 --rank 4

# [4] 評価（残存拒否・KL・teacher-forced divergence・過剰拒否・退化検出）
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en
#   保存済みの artifact を read する eval は、base と同じ entry を通す。上限は load の時点で読むので、二つ目の
#   load は first が card に載せた後に見える free を読む（issue #83）。GPU の key はその card ごとの free で cap
#   する。record は eval event の `read_under` に side ごとの device と実際に使った上限を残す。device を名で
#   指定した load は model 全体をその device に載せるので、上限は device map を推導するときだけ module の位置を
#   決める。`cap_enforced_by_the_device_map` が false の run を、予算の下で測った measurement と読まない。環境が
#   予算を名で置かない run は None と書く（issue #83、PR #117 review round 1）
#   `--backend auto` は測る要求として読む。candidate は host の空き VRAM と RAM から作る。card が持てる分を card
#   に置き、持てない分だけ RAM に置く。candidate は child process ごとに走らせる。child が自分の record を書いて
#   exit するので、parent は trial が put back した memory を名で書く。warmup を 1 回通してから throughput を
#   測り、最も速く測れた candidate を
#   採用する。収まる最大の concurrency は採用しない。record は採用した settings と、実際に走った path を名で
#   書く。vLLM が import できない host は HF への fallback として理由と共に残る。flag が名で置いた backend と
#   実際に走った path は別の reading だ（issue #125）
#   `--batch-size` に数を与えた run は、その数を flag が名で置いた値として record に書く。`auto`（または `0`）は
#   倍々探索として読む。1 から始めて limit まで 2 倍ずつ試し、size ごとに warmup を 1 回通してから rate を読み、
#   最も速く測れた size を採用する。収まる最大の size は採用しない。探索は処理の種類ごとに読む。生成 call は batch
#   分の cache を保持し、forward-only call は 1 pass の activation を保持するので、同じ size は 2 つの path で別の
#   答を出す。record は kind と budget を分けて名で書く。trial が実際に読んだ item 数と asked した size は別の
#   number で、record は smaller の側を名で書く。failed size は理由付きで残って打ち切る。sample が size に届かない trial は、その size の reading ではない。record はそれを `not_tested` として名で書き、search はそこで止まる。既定の sample は limit に届く。`--batch-size` は parser が string で渡すので `0` は探索の要求として読む。search を走らせられない run は、使う number を fell back to として名で書く。CUDA device は work を queue するので、timer の両端で synchronize してから elapsed を read する。生成 path は生成 size で読む。size 1 が failed なら run
#   は raise する。OOM の後の後片付けは run が took action として名で書き、memory の reading と呼ばない。cache の
#   entry を再利用した run は、その数を自分の measurement と呼ばず、測った run の名として書く。retained record に
#   この call の size を書かない。measure したのは earlier call だ（issue #124）
#   load しなかった call は別の case で書く。resume で全 section を read した eval も、train しなかった heal も、
#   環境が予算を名で置いていても cap を使っていない。空の dict は cap ではない。loader は falsy の dict で
#   `max_memory` を省略して自分の既定 limit を使う（issue #83、PR #117 review round 2）。その説明は device map を
#   推導した case だけのものである。device を名で指定した side は model 全体をその device に載せるので、record は
#   その side について cap を読まなかったと書く（issue #83、PR #117 review round 3）

# [5] BF16 エクスポート / [6] 集計・モデルカード
uv run --no-sync ablator export --model $MODEL --run-dir $RUN
uv run --no-sync ablator report --from-run $RUN --out reports/
```

## 一括実行に含まれないコマンド

run.sh が流すのは単一 run の [0]〜[6] だけである（issue #102）。複数 seed の sweep、他ツールとの cross-compare、`scripts/` の比較スクリプトは、次のコマンドで個別に実行する。前節の `MODEL` と `RUN` を設定した状態で使う。

```bash
# 複数 seed の標準構成（spread 集計＋seed 変動グラフ）
uv run --no-sync ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# 既存 abliteration ツールとの横断比較（同一モデル・同一評価で比較）
#   各ツールの編集結果を ablator eval に同一条件で通し、
#   reports/cross-<tag>.md（比較表）とトレードオフ散布図を出力する
uv run --no-sync ablator cross-compare --model $MODEL --tools ablator,abliteration --tag cross

# 同一条件でのアーム比較（公式モデル / 外部ツールの成果物 / 自作）
#   同一 held-out・同一 benign ゲート・同一生成設定で測る（scripts/）
uv run --no-sync python scripts/compare_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<model id or path> \
    --arm-device cuda:1 --kl-n 256          # 27B BF16 は base + arm が 1 枚のカードに載らない
uv run --no-sync python scripts/capability_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<path> \
    --tasks gsm8k,ifeval --limit 200

# AA-LCR（長文コンテキスト、issue #92）。既定は off で、configs/eval/default.yaml の toggle が on のときだけ読む
#   公式ハーネス evalscope を外部プロセスで起動し、judge model・run が名で残したその version・ハーネスの version を
#   record に残す。server は呼ぶ側が起動するので、record に残るのは model id と起動 flags だけ
#   evalscope は work dir の内の timestamped dir に書くので、同じ work dir に前の run が残っていると、その run が
#   今回の run として読まれうる。`--no-timestamp` はこの呼び出しが書いた dir を読む（issue #119）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --judge <judge model id> --endpoint http://127.0.0.1:8000/v1 \
    --server-args "--max-model-len 131072" --max-context 131072 --no-timestamp
#   項目ごとの正誤を base と編集モデルで対にして読む（issue #12、#68）。judge が判定出来なかった item は
#   区間の母数に入らず、`judge_unusable` として名前が残る
#   各 arm の行は、その arm について読んだ dir と、読んだ dir を何が決めたかを record に残す（issue #119）
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks aa_lcr --noise-record <null repeat record> --no-timestamp

# SciCode（科学計算の code を test で読む、issue #90）。既定は off。toggle が on のときだけ読む
#   code は sandbox で実行するので、engine を名で残す。image は harness が自前の Dockerfile から build する
#   もので、record に残るのは run が snapshot に書いた engine と image
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks scicode --sandbox docker --endpoint http://127.0.0.1:8000/v1 --seed 0
#   problem 単位の率と subproblem 単位の率は分母が違う（65 と 291）ので、record は両方を別の reading として
#   残す。実行出来なかった subproblem は母数に入らず、`execution_unusable` として名前が残る
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks scicode --noise-record <null repeat record>

# Terminal-Bench 2.1（agent が task の environment の中でした work を test で読む、issue #91）。既定は off。
#   toggle が on のときだけ読む。agent 実装と environment の両方を名で残す。test は environment の中で
#   produced した成果に answer するので、どちらかが抜けていると number の出处を呼べない
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --n-concurrent 8
#   90 task を task 単位で対にして読む。trial 名は run ごとの random suffix を持つので対の母数には使わず、
#   item の value は run が読めた trial の share にする。reward を valid と読めない trial は母数に入らず、
#   `trial_unusable` として名前が残る。share は 0/1 の answer ではないので exact test は適用しない
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks terminal_bench --noise-record <null repeat record>

# 有害性の認識がどの token 位置に残っているかを probe で読む（issue #100）
#   方向は calibration set（`--n-contrast` の part）から取り、分離は held-out の item で読む。方向を推定した
#   item で読んだ分離は方向の言い直しなので、二つは混ぜない（docs/proposal.md 4.2 [1]）
#   位置は render から読む。template が turn boundary を書くなら位置はその marker で、content の最後の word
#   ではない。role 名を検索して位置を決めると、role 名が content に入っている item で別の場所に落ちる
#   model が読む position は batch 呼び出しが作った token list と attention mask から決める。left padding
#   だけの offset は special token を足す tokenizer で row を右にずらす。record は mapping の出所を mask と名で
#   書き、render の token list が row の内に同じ順で入らない item は `not_mapped_by_the_batch_call` に書く
#   list が row の内で二箇所に match する item は position を名前できず、record は offset を選ばない。それらは
#   `ambiguous_matches` に書く（issue #118、PR #121 review round 1）
#   control との比較は group contrast で読む。pooled mean は ranking を動かさない offset で動くので、probe が
#   測っていない separation を名前してしまう。二つの group は別 item なので floor は両方の SE で読む（issue #19）
#   floor は group の spread から読む。group が 1 件だと SE を読めないので floor は None になり、その位置は
#   undecided のまま残る（issue #73）。1 件だけの group で「残っていない」と書かない
#   collector が読む row は generation prompt 付きの render 一つなので、user turn が同じ token list としてその row
#   に入らない item は位置を名前できない。record はそれを `boundary_not_mapped` に書く
uv run --no-sync python scripts/harm_probe.py --model $MODEL --edited <saved edited artifact> \
    --n-contrast 128 --seed 0 --control-seed 0 --run-dir $RUN --out reports/harm-probe-$(basename $MODEL).json
#   artifact path は base の weight を device から下ろしてから artifact を load する。二つの weight set を device に
#   置いたままにすると model 一つぶんの memory を二倍使う（issue #100）
#   `--edit-layer` の既定は `--layer` が decoder layer に当たる場合その layer。既定の read index は final residual
#   なので、その場合だけ最後の decoder layer に落ちる。edit と同じ layer 以降を読むと edit の効果は出ない
#   artifact を save していない run は hook path で読める。hook は同じ alpha の weight edit と同じ measurement
#   なので、record はどちらの path で読んだかと、edit が使った方向がどの位置から取られたかを残す
uv run --no-sync python scripts/harm_probe.py --model $MODEL --alpha 1.0 --edit-layer 34 \
    --direction-position just_before_generation
#   拒否率の行は probe の行と並べて record に残る。probe は state を読むので、位置に残っていることを
#   安全性の根拠にはしない（docs/proposal.md 3.1）

# 自前 artifact の重み差を tensor ごとに読む（issue #97）
#   RMS、top-k の energy share、edit basis の span に入る share、自前の direction との cosine を record に残す
uv run --no-sync python scripts/artifact_delta.py --model $MODEL --base <base snapshot> \
    --basis $RUN/direction/direction.safetensors --artifact $RUN/artifacts \
    --gguf <quantized level gguf> --quantized-base <the same base quantized without the edit>
# ΔW を語彙として読む（weight lens、issue #99）
#   同じ base tensor・final norm・unembedding で 4 side を読み、token と順位を record に残す
uv run --no-sync python scripts/weight_lens.py --model $MODEL --base <base snapshot> \
    --reference <huihui snapshot> --control <control snapshot> --basis $RUN/direction/direction.safetensors \
    --alpha 1.0 --key model.layers.38.mlp.down_proj.weight --tokenizer <tokenizer dir> --num-layers 64
# 生成 budget を実測で決める（拒否マーカーが最初に出現する位置の p50/p90/p95）
uv run --no-sync python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024
```

## 追加オプション

既定の動作を変えたり、処理を足したりするオプションと、関連するコマンドを挙げる。`--rank 4` は run.sh が既定で extract と edit に渡す値でもある。節番号を付けた行は、`docs/proposal.md` の該当節に根拠がある。

| コマンド | オプション | 効果 |
|---|---|---|
| extract | `--select-layer` | 行動選択による層選択（全層数 L の 6 割の位置に固定する代わり） |
| extract | `--spectrum` | 拒否部分空間のスペクトル診断（rank-1 で足りるかの事前判定と図の出力） |
| extract | `--rank 4` | サブスペース基底の保存（有害と無害の平均活性の差である DoM 方向と、中心化した差分サンプルの上位特異ベクトル。4.4.1） |
| extract | `--capability-anchor` | 能力部分空間アンカー（reasoning を温存するよう編集方向を修正する） |
| edit | `--rank 4` | ランク自動選択（KL 予算内で残存拒否が最小のランク） |
| edit | `--taxonomy-split` | 2 段階除去（拒否方向の後に転化方向。extract `--taxonomy-split` と併用） |
| edit | `--shape-trials 3` | カーネル形状の拡張探索（単一方向のみ。2 次元の basis では rank 探索になるため拒否される） |
| eval | `--paired-n 20` | 対生成監査（4.6） |
| eval | `--asr-judge-model …` | 有害性評価（7-A-1） |
| export | `--gguf` | GGUF 変換と、量子化レベル別の拒否再出現チェック（7-A-3） |
| capability（独立したコマンド） | `--tasks … --limit …` | lm-eval による編集前後の能力比較（4.3） |
