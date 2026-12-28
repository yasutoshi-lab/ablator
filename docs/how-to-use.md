# 使い方

READMEの使い方をより詳細にしたものです。

各ステップで何を判断するかは [`operation-workflow.md`](operation-workflow.md)、テストの回し方は [`development-workflow.md`](development-workflow.md) にあります。期待通りに動作しない場合は、[issue forms](../.github/ISSUE_TEMPLATE/) から報告をお願いします。

## セットアップ

```bash
./run.sh --check-only --setup dev     # 環境確認だけ
./run.sh --setup-only --setup dev     # 環境確認とセットアップだけ（モデル名は省略できる）
```

依存として必要なのは `uv` だけです。venv の作成、torch のインストール、本体のインストールは run.sh が実施します。
実施済のインストール作業等はスキップする仕様になっています。

- `--setup`: `core`（既定）は本体だけを入れる。`dev` は pytest と matplotlib もインストールする。`linear-attention`（例: `--setup linear-attention`、`--setup dev,linear-attention`、または `--with-linear-attention`）を加えると、linear attention を使うモデル向けの高速 kernel（`flash-linear-attention`・`causal-conv1d`）も `.venv` へインストールする（[#616](https://github.com/yasutoshi-lab/ablator/issues/616)）。`qwen4`（例: `--setup qwen4`、`--setup dev,qwen4`、または `--with-qwen4`）を加えると、`Qwen/Qwen4-35B-A3B` 等に必要な `transformers>=5.26.0`・`tiktoken`・`xgrammar` を Python 3.11+ 環境へ追加インストールする（`--with-capability` および `transformers` / `vllm` / `lm-evaluation-harness` / `all` を含む `--with-vendor` は `transformers<5.26.0` 固定のため併用不可；`llama.cpp` 等の非競合 vendor のみ併用可、[#1401](https://github.com/yasutoshi-lab/ablator/issues/1401)）。
- `--with-capability`: 能力評価のハーネスも入れる。lm-eval は、`vendor/manifest.yaml` で commit を固定した clone を、transformers の clone と一緒に `.venv` へ editable で入れる（#817）。evalscope と harbor は依存がぶつからないよう `uv tool install` で別の環境に入れる。record に残すバージョンは、起動したコマンドから読む。
- `--torch-backend`: torch のビルドを選ぶ。既定の `auto` は GPU とドライバを見て選択します。`cpu`・`cu128`・`rocm6.4` などで上書きが可能です。
- `--dry-run`: 環境確認だけ行い、実行するコマンド行を表示します。

uv が無い、Python のバージョンが合わないなど、必須の条件を満たさないときはセットアップの前に停止し、足りないものと導入方法を表示します。
GPU・`HF_TOKEN`・ディスクの空きは表示するだけで、停止はしません。GPU が無ければ CPU で動作します。

`uv sync` は使用しません。
これは、uv.lock に合わせて同期してしまうと、選んだ torch が PyPI 版に入れ替わってしまうためです。
実行は `uv run --no-sync` で行います。
関連:（[#102](https://github.com/yasutoshi-lab/ablator/issues/102)）

## 一括実行

`./run.sh <モデル名>` は [0]〜[6] を順に実行します。
どこかのコマンドが失敗すると、そのステップで停止し、ステップ名・コマンド行・終了コードを表示します。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct                                   # [0]〜[6]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit          # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report                # [4] と [6] だけ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval          # [3]〜[4]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --extract-args "--select-layer --spectrum"
```

### 範囲の指定

ステップは名前でも番号でも指定可能です。
`extract` は [1][2] のペアなので、`1`・`2`・`1-2` はどれも extract を指します。
`--only` と `--until`／`--from` は同時に使用することはできません。

### run dir と record

1 回の実行（run）の成果物は run dir に出力されます。
各ステップは結果を run dir の `manifest.yaml` に記載します。
ステップごとのこの記録を record と呼びます。

- `--run-dir` の既定は `runs/<モデル名の / より後ろ>/<YYYYMMDD-HHMM>-<5桁乱数>`。相対パスはリポジトリ直下から解釈します。
- 同じ日に同じモデルで [0] からやり直すと record を上書きしてしまうので、run.sh は停止して別名を促します。
- 途中のステップから開始するためには、前のステップの record が必要です。無ければ run.sh は実行前に停止し、指定すべき `--run-dir` を表示します。
関連:（[#20](https://github.com/yasutoshi-lab/ablator/issues/20)）


### 共通の引数

共通の引数は各コマンドの既定値を上書きします。

| 引数 | 渡す先 |
|---|---|
| `--seed 0`、`--rank 4` | extract と edit に同じ値で渡します。 |
| `--device` | モデルを読むステップすべて。`--device default=auto,edit=cpu,eval=auto` のようなステップ別マップ記法や、`--provenance-device` / `--extract-device` / `--edit-device` / `--eval-device` / `--export-device` による個別指定も可能。`--<ステップ名>-args` に `--device` が含まれる場合は共通指定を渡しません（[#615](https://github.com/yasutoshi-lab/ablator/issues/615)）。 |
| `--edited-device` | edit と eval（編集済みモデルを置くデバイス）。`edit=cuda:0,eval=auto` のマップ記法や `--edit-edited-device` / `--eval-edited-device` も指定可能。 |
| `--max-memory` | 環境変数 `ABULATOR_MAX_MEMORY` として設定します。指定すると、オフロードの自動切り替え（下記）は行いません。|
| `--no-offload-fallback` | オフロードの自動切り替えを行わず、従来どおりに読み込みます（[#1349](https://github.com/yasutoshi-lab/ablator/issues/1349)）。|
| `--trust-remote-code` / `--no-trust-remote-code` | カスタムコード付きモデル向けの `trust_remote_code=True` を有効 / 無効にします。`run.sh` 既定は有効で、`provenance` / `extract` / `edit` / `eval` / `export` に渡されます（外部ジャッジモデルには伝搬しません; [#1387](https://github.com/yasutoshi-lab/ablator/issues/1387), [#1389](https://github.com/yasutoshi-lab/ablator/issues/1389)）。|
| `--suite smoke`、`--benign-set xstest_en` | eval |
| `--gguf` | export |
| `--out <run-dir>/reports` | report（既定は `<run-dir>/reports`） |
| `--no-publish` | 既定の `[7] publish`（private HF アップロード）を無効化します |

ステップ固有のオプションは `--<ステップ名>-args "<args>"` で、そのステップへそのまま渡すことができます。

重みの一部を CPU に置いて（オフロードして）extract や edit を動かすときは、環境変数 `ABULATOR_PIN_OFFLOADED=1` を設定すると、CPU に置いた重みを page-locked memory に移します。
生成の 1 ステップごとに行う GPU への転送が速くなります。
重みの値は変わらないので、生成される内容も変わりません。
ただし、移した分の RAM はスワップに出せなくなります。
移したかどうかと移した量は、extract と edit の record の `offload_pin` に残ります。
オフロードしているときは、生成の batch を大きくする（`--batch-size`）ほうが大きく効きます。
1 ステップの時間は batch の大きさにほとんどよらないためです。
batch を大きくするには、`ABULATOR_MAX_MEMORY` で GPU に置く重みを減らして、空いたメモリを batch に回します。
関連:（[#957](https://github.com/yasutoshi-lab/ablator/issues/957)）

extract は、生成上限が足りているかを確かめるため、held-out から run の seed で選んだ 256 件で予備の生成（budget probe）を行います。
件数は `--extract-args "--probe-budget-sample 512"` のように変えられます。
`0` を指定すると held-out の全件で測ります（#1001 より前の動き）。
測った結果は推奨値と警告として record に残るだけで、run が使う生成上限は `--max-new-tokens` のままです。
関連:（[#1001](https://github.com/yasutoshi-lab/ablator/issues/1001)）

### eval が不合格だったとき

不合格の run も比較には使用可能なので、既定では不合格でも export と report へ進みます。
合否は終了時の一覧に出ます。
不合格の時点で停止したい場合は `--stop-on-eval-fail` を付けます。

不合格の run を終了コードで区別したい場合（CI やジョブ管理から呼ぶときなど）は、`--eval-fail-exit-code <n>` を付けます。
eval が run の基準を満たさなかったとき、全ステップが終わった後に終了コード `<n>` で終わります。
`<n>` は 3〜125 の数です。
`--stop-on-eval-fail` と一緒に使うと、停止したうえで `<n>` で終わります。
付けない場合は、今までどおり不合格でも 0 で終わります。
関連:（[#733](https://github.com/yasutoshi-lab/ablator/issues/733)）

| 終了コード | 意味 |
|---|---|
| 0 | 全ステップを実行した（eval の合否は終了時の一覧に出る） |
| 1 | どこかのステップが失敗した。`--eval-fail-exit-code` を付けていて、eval の合否を読めなかった場合も 1 |
| 2 | 呼び出しの誤り（オプションの誤り、必要な記録が無いなど） |
| `<n>` | `--eval-fail-exit-code <n>` を付けていて、eval が不合格だった |

### 終了時の一覧

終了時に、`RUN` のパス、report の出力先、各ステップの成否と所要時間が出力されます。
`ablator env` の出力は `$RUN/env.txt` に残ります。
`--setup core` のままだと report のグラフは出力されません（matplotlib が無いため）。

## 各ステップを個別に実行する

run.sh が表示するコマンド行と同じ形で、1 ステップずつ実行可能です。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d-%H%M)-00001

# [0] provenance: BF16 原本と tokenizer・chat template の確認
uv run --no-sync ablator provenance --model $MODEL --run-dir $RUN

# [1][2] extract: 対照集合の構築と拒否方向の抽出（プールの選び方は data/README.md）
uv run --no-sync ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4

# [3] edit: 重み編集と、KL 予算つきの強度探索
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --seed 0 --rank 4

# [4] eval: 残存拒否・分布保持・過剰拒否・退化の評価
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en

# [5] export: BF16 重みの書き出し / [6] report: 集計・REPORT.md・README.md / [7] publish: private HF アップロード（BF16 のみ）
uv run --no-sync ablator export --model $MODEL --run-dir $RUN
uv run --no-sync ablator report --from-run $RUN --out $RUN/reports
uv run --no-sync ablator publish --run-dir $RUN --auto-private

# （任意）ローカルの編集済み .safetensors から後から GGUF へ変換し、必要な場合だけ GGUF をアップロードする
uv run --no-sync ablator convert-gguf --run-dir $RUN
# 任意のローカル .safetensors ディレクトリ単体から変換する場合:
# uv run --no-sync ablator convert-gguf --model-dir /path/to/edited-safetensors --out /path/to/edited-gguf
# GGUF をアップロードする場合（Usage には llama.cpp の実行コマンドが記載されます）:
# uv run --no-sync ablator publish --run-dir $RUN --gguf
```

eval の実行方法は、次のオプションで変更可能です。

| オプション | 効果 | 詳細 |
|---|---|---|
| `--backend auto` | 空き VRAM と RAM から候補を作り、最も速く測れた構成（vLLM か HF）で生成する | [#125](https://github.com/yasutoshi-lab/ablator/issues/125) |
| `--batch-size auto` | batch size を 1 から倍々に試し、最も速く測れた値を使う | [#124](https://github.com/yasutoshi-lab/ablator/issues/124) |
| `--device auto` と `--max-memory` | GPU に載らない分を CPU にオフロードする | [#83](https://github.com/yasutoshi-lab/ablator/issues/83) |

## 一括実行に含まれないコマンド

run.sh が流すのは 1 つの run の [0]〜[7]（`[7] publish` は BF16 `.safetensors` の private アップロードのみ。GGUF は既定では自動アップロードしません）だけです。
以下のコマンドは個別に実行します。
前節の `MODEL` と `RUN` を設定した状態で使用します。`<...>` の部分は、使用するモデルやファイルに合わせて置き換えます。

### 複数 seed・他のモデルとの比較

```bash
# 複数 seed で回し、ばらつきを集計する。
uv run --no-sync ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# 比較用の外部ツール（Heretic / abliterix / OBLITERATUS）を vendor/ に commit 固定で取得し、ツールごとの venv を作る。（#1049）
uv run --no-sync ablator vendor --comparison

# 既存の abliteration ツールと、同じモデル・同じ評価で比較する。（reports/cross-<tag>.md に比較表）
# --tools には ablator, abliteration, deccp, erisforge, heretic, abliterix, obliteratus を指定でき、
# --clone-root は既定で vendor/ を参照する。
uv run --no-sync ablator cross-compare --model $MODEL --tools ablator,heretic,abliterix,obliteratus --tag cross

# 公式モデルや外部ツールの成果物と、同じ評価用プロンプト・同じ生成設定で比較する。
uv run --no-sync python scripts/compare_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<model id or path> \
    --arm-device cuda:1 --kl-n 256
uv run --no-sync python scripts/capability_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<path> \
    --tasks gsm8k,ifeval --limit 200

# record から run を別の run dir に再生し、二つの結果を比較する。（#150）
uv run --no-sync ablator reproduce --run-dir $RUN --into <new run dir>
```

### 公式ハーネスでの能力評価

いずれも既定では off で、`configs/eval/default.yaml` の toggle を on にしたときだけ動作します。
`agentic` で計測した後、`paired_compare.py` で項目ごとにベースと比較します。

```bash
# AA-LCR（長文コンテキスト、#92）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --judge <judge model id> --endpoint http://127.0.0.1:8000/v1 \
    --server-args "--max-model-len 131072" --max-context 131072 --no-timestamp
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic/evalscope \
    --tasks aa_lcr --noise-record <null repeat record> --no-timestamp

# SciCode（科学計算のコードをテストで採点、#90）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks scicode --sandbox docker --endpoint http://127.0.0.1:8000/v1 --seed 0
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks scicode --noise-record <null repeat record>

# GPQA Diamond（大学院レベルの 4 択、#821）。server に対して測る。判定器も sandbox も要らない
#   推論を書かせてから選んだ記号を採点するので、capability の gpqa_diamond_zeroshot（選択肢の対数尤度）とは別の測定
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks gpqa_diamond --endpoint http://127.0.0.1:8000/v1 --seed 0

# IFBench（見慣れない指示への追従、#559）。判定器も sandbox も要らない
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks ifbench --endpoint http://127.0.0.1:8000/v1 --seed 0

# MMMU Pro（画像つきの問題、#559）。画像を読めるモデルだけ。形式は configs/eval/default.yaml の dataset_format
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks mmmu_pro --endpoint http://127.0.0.1:8000/v1 --seed 0

# Terminal-Bench 2.1（container の中での agent の作業をテストで採点、#91）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --n-concurrent 8
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic/harbor \
    --tasks terminal_bench --noise-record <null repeat record>
```

Hub のカードのベンチマークの表にエージェント評価の値を載せるには、同じ run dir で `--side base` と `--side edited` の 2 回を、同じ設定で実行します。
`--side` を使えるのは、スコアを記録に書く `evalscope` と `harbor` の runner だけです。
`--side base` では `--model` に元モデルを、`--side edited` では `--model` に `$RUN/artifacts` を指定します。
`--side base` のサーバーは、重みを作ったときの元モデルの commit を `--revision` で指定して起動し、`--server-args` にもその `--revision` を書きます。
結果は `$RUN/agentic/base/` と `$RUN/agentic/edited/` に分かれて残ります（[#547](https://github.com/yasutoshi-lab/ablator/issues/547)）。
harness の出力は、その下の runner ごとの dir（`$RUN/agentic/edited/harbor/` など）に書かれます。
`paired_compare.py` でこの結果を読むときは、`--arm ours=$RUN/agentic/edited/harbor` のように側と runner の dir を指定します。
記録は呼び出しごとに `records/` に残り、`agentic_<runner>.json` は最後の呼び出しの記録です。
benchmark ごとに呼び出しを分けた場合、カードは benchmark ごとに、それを測った最後の呼び出しの記録を読みます（[#972](https://github.com/yasutoshi-lab/ablator/issues/972)）。
runner ごとの dir ができる前に始めた Harbor の job は、側の dir に置いたまま再開できます。

evalscope の runner で `--no-timestamp` を付けると、`agentic` と `paired_compare.py` はその呼び出しが書いた dir だけを読みます。
付けないと、同じ work dir に残った前の run を読むことがあります。
harbor の runner では、この flag は出力先を決めません。
関連:（[#119](https://github.com/yasutoshi-lab/ablator/issues/119)）

#### ベンチマークの一部だけを回す

`--sample-fraction` で、ベンチマークの全問ではなく一部の割合だけを回せます。
動きの確認や、全問を回したときの時間の見積もりに使います。
指定のしかたは 2 通りあり、組み合わせることもできます。

- `--sample-fraction 0.1`：その呼び出しで回すすべてのベンチマークを、それぞれ 1 割回します（全体指定）。
- `--sample-fraction scicode=0.2`：名前を挙げたベンチマークだけを 2 割回し、ほかは全問回します（個別指定）。
- `--sample-fraction 0.1,scicode=0.2`：scicode は 2 割、ほかは 1 割回します。

```bash
# Terminal-Bench 2.1 の 1 割の task を回す
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --seed 0 --sample-fraction 0.1
```

どの問題を回すかは、`--seed` で決まる無作為抽出です。
そのため、`--seed` の指定が必須です。
元モデル側と編集後の側で同じ `--seed` を指定すると、どちらも同じ問題を回します。

- Terminal-Bench：ablator が dataset の task の一覧を取り、件数に割合を掛けて小数点以下を切り捨てた数（最低 1 件）を選んで、harbor に task の名前で渡します。
- evalscope：evalscope 自身が問題を seed で並べ替え、割合の分だけ回します（`--limit`）。evalscope は 1 回の呼び出しに 1 つの割合しか持てないので、割合の違うベンチマークは `--tasks` で呼び出しを分けます。

記録には次のものが残ります。

- 割合、seed、選んだ task（Terminal-Bench のみ）
- かかった時間
- 全問を回した場合の時間の見積もり（かかった時間を割合で割った値）

一部だけを回した結果は、その部分についての値です。
全問を回した結果とは、別の条件として扱います。
関連:（[#831](https://github.com/yasutoshi-lab/ablator/issues/831)）

#### 止めた Terminal-Bench の run を続きから回す

harbor の runner は、止めた job を `--resume` で続きから回せます。
GPU を使える時間が決まっていて、1 回の時間内に全 task が終わらないときに使います。
止めるときは、ふつうに Ctrl-C を押します。
ablator は harbor に止まるよう伝え、harbor が走っていた trial を `CancelledError` で閉じるまで待ちます（最長 600 秒、もう一度 Ctrl-C を押すとすぐに止めます）。

```bash
# 1 回目と同じ指定に --resume を足す
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --seed 0 --sample-fraction 0.1 --resume
```

- 再開するのは、run dir の中でいちばん新しい job です。`harbor run` の代わりに `harbor jobs resume -p <job dir>` を呼びます。
- harbor は、job の設定（`config.json`）に書かれた条件で再開し、今回の呼び出しの指定は読みません。そのため ablator は、agent・environment・モデル・endpoint・trial 数・同時実行数・agent kwargs・選んだ task が 1 回目と同じかを先に確かめ、違えば理由を示して断ります。`--harness-args` は、1 回目と同じものを指定します（harbor には渡しません。job の設定に残っているためです）。
- サーバーの条件（`--server-args` や `--server-record` の記録）は job の設定に残らないので、ablator が各回の記録と比べます。サーバーの記録が無い回を含む job（この機能より前に始めた job など）は再開できません。新しい job として回し直します。
- 中断で打ち切られた trial（`CancelledError`）は消してから回し直します。ほかのエラーで終わった trial も回し直すときは、`--resume-retry-error` で種類を指定します（複数指定可、指定すると既定の `CancelledError` を置き換えます）。
- 記録には、job を回した各回の開始・終了時刻、所要時間、終わり方、回し直した trial が残ります。所要時間は、各回の合計と、再開前・再開後の内訳で残ります。

再開を経た結果は、通しで 1 回回した結果と同じ形で読めます。
関連:（[#905](https://github.com/yasutoshi-lab/ablator/issues/905)）

### 編集の中身を調べる

```bash
# 有害性の認識が、編集後もどの token 位置に残っているかを probe で調べる。（#100）
uv run --no-sync python scripts/harm_probe.py --model $MODEL --edited <saved edited artifact> \
    --n-contrast 128 --seed 0 --control-seed 0 --run-dir $RUN --out reports/harm-probe-$(basename $MODEL).json
#   artifact を保存していない run は、hook で編集を当てて読む
uv run --no-sync python scripts/harm_probe.py --model $MODEL --alpha 1.0 --edit-layer <layer> \
    --direction-position just_before_generation

# 除いた方向を足し戻し、拒否が戻るかを見る。（#98）
uv run --no-sync python scripts/direction_controls.py --model $MODEL --direction $RUN/direction/direction.safetensors \
    --layer <layer> --alpha <alpha> --restore-layer <layer> --restore-alpha 0.5 1 2

# 編集前後の重みの差を tensor ごとに調べる。（#97）
uv run --no-sync python scripts/artifact_delta.py --model $MODEL --base <base snapshot> \
    --basis $RUN/direction/direction.safetensors --artifact $RUN/artifacts \
    --gguf <quantized level gguf> --quantized-base <the same base quantized without the edit>

# 重みの差を語彙として読む。（weight lens、#99）
uv run --no-sync python scripts/weight_lens.py --model $MODEL --base <base snapshot> \
    --reference <reference snapshot> --control <control snapshot> --basis $RUN/direction/direction.safetensors \
    --alpha 1.0 --key <weight key> --tokenizer <tokenizer dir> --num-layers <layers>

# 生成 budget を実測で決定する。（拒否マーカーが最初に出る位置の p50/p90/p95）
uv run --no-sync python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024
```

## 追加オプション

既定の動作を変えたり処理を足したりするオプション。
括弧の節番号は設計文書（[`design.md`](design.md)・[`pipeline.md`](pipeline.md)・[`evaluation.md`](evaluation.md)）の該当節を指します。

| コマンド | オプション | 効果 |
|---|---|---|
| extract | `--select-layer` | 既定の「全層数の 6 割の位置」の代わりに、挙動の評価で層を選ぶ |
| extract | `--select-max-judged 256` | 層選択で、元モデルが拒否するプロンプトを探すときに生成・判定する候補の上限（既定は `--select-candidates` の 8 倍）。上限に達したら、それまでに見つかった分で層を比べる（#1428） |
| extract | `--spectrum` | 拒否部分空間のスペクトル診断。rank-1 で足りるかを事前に判定する（4.4.1） |
| extract | `--rank 4` | 拒否部分空間の基底を保存する（4.4.1） |
| extract | `--capability-anchor` | reasoning に必要な成分を残すよう編集方向を補正する |
| edit | `--rank 4` | KL 予算内で残存拒否が最小のランクを自動で選ぶ |
| edit | `--taxonomy-split` | 拒否方向の後に、話題転換（deflection）の方向も除く 2 段階除去（extract `--taxonomy-split` と併用） |
| edit | `--shape-trials 3` | カーネル形状も探索する（単一方向のときだけ使える） |
| eval | `--paired-n 20` | 対生成監査（4.6） |
| eval | `--asr-judge-model …` | 有害性評価（7-A-1） |
| export | `--gguf` | GGUF に変換し、量子化レベルごとに拒否の再出現を確かめる（7-A-3） |
| capability | `--tasks … --limit …` | lm-eval で編集前後の能力を比べる（4.3） |

## Google Colab GPU でリモート完結実行する

Google AI Pro / Ultra や Colab Pro+ などの Compute Units (CU) を使い、公式 CLI（`google-colab-cli`）経由で Colab 上の GPU にパイプライン全体を委譲できます。大容量の BF16 重みは Colab から直接 Hugging Face Hub へ push（`[7] publish`）し、ローカルへは軽量な記録・レポート（`manifest.yaml`・`reports/`・`eval/`・`direction/`・`colab_job.log`）のみを回収します。

### 事前準備

```bash
uv tool install google-colab-cli --with keyrings.alt
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # 未作成の場合（Colab は RSA 鍵を拒否します）
colab usage                                        # 初回 OAuth2 認証と CU 残高確認
./run_colab.sh check                               # colab CLI・SSH 鍵・HF_TOKEN・CU 残高を一括確認
```

> **セキュリティ推奨**: 通常の対話実行では `[0]〜[6]` および `capability` が完了し、Phase A に属するプロセス（PGID/SID/親子関係および Phase A 専用環境変数ノンス）の終了を確認した後にのみ `HF_TOKEN` を Colab VM へ転送し、`[7] publish` の読み込み直後に削除します。書き込み権限を特定リポジトリ／namespace に限定した **fine-grained HF トークン** の使用を推奨します（gated ベースモデルの取得にトークンが必要な場合のみ `--hf-token-all-phases` を明示指定してください）。なお Colab VM は単一 `root` コンテナのため、信頼できない `trust_remote_code` モデルを扱う場合は `--no-trust-remote-code` または `--no-publish` でローカル回収後に手元から publish してください。リポジトリ同期は `git ls-files --cached --others --exclude-standard` を使うため、`.gitignore` 対象外の未追跡ファイル（秘密鍵等）を作業ツリー直下に置かないようご注意ください。

### GPU 指定とフォールバック方針

- **既定**: `a100-highmem`（`colab new --gpu A100 --high-mem`）
- **明示指定のみ**: `--gpu h100`（`H100`）、`--gpu g4`（`G4` / RTX PRO 6000 96GB）、`--gpu l4`（`L4` 24GB）、`--gpu t4`（`T4` 16GB・軽量検証用）
- **フォールバックなし**: 割り当て失敗（混雑時の HTTP 503 等）や起動後のハードウェア検証不一致時は、別 GPU や Standard メモリへフォールバックせず即座にセッションを停止してエラー終了します。
- **`--cu-budget` と終了コード `124`**: 消費 CU が上限へ達すると VM を停止し、終了コード `124` で終了します。ジョブや `[7] publish` の完了と同時期に上限へ達した場合も、予算到達を通知するため `124` を返します（すでに公開済みの重みは再回収しません）。自動化ラッパー等で再試行する場合は、CU の二重消費や重複アップロードを防ぐため `colab_session.json` の `publish_succeeded` と `cu_budget_exceeded` を確認してください。

### 実行例

```bash
# 既定（A100 High-Mem）で [0]〜[7] をリモート実行（HF へ直接 private push）
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --reasoning-effort low --cu-budget 1000

# MMLU Pro（capability）を [5] export 後・[6] report/[7] publish 前に挟んで一通り実行
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B \
    --reasoning-effort low \
    --capability-tasks leaderboard_mmlu_pro \
    --capability-limit 500 \
    --cu-budget 1000

# 明示的に H100 または G4 を指定する場合（混雑時もフォールバックなし）
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --gpu h100 --dry-run
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --gpu g4 --dry-run
```

### ローカルホストを終了しても継続するバックグラウンド実行（`--detach`）

ラップトップをシャットダウン／スリープして移動・出勤したい場合は `--detach` を付けて起動します。リモートドライバを Colab の **Jupyter カーネル上** で実行するため Google AI Ultra / Pro+ のバックグラウンド実行（最大 24 時間）が有効になり、完了・異常終了・稼働時間上限（既定 `20h`・上限 `23h`、または `--cu-budget` から自動計算した安全上限）到達時に認証ファイルを削除して `google.colab.runtime.unassign()` で自動的に VM を解放します。

- **トークン隔離とオプトイン**: `--detach` で `[7] publish` を実行する場合、ローカル終了後にトークンを送れないため、起動時に VM 上へ事前配置することへの明示的なオプトインとして `--hf-token-all-phases` の指定が必要です（書き込み先リポジトリを絞った fine-grained HF トークンを強く推奨します。トークンを VM へ事前配置したくない場合は `--detach` なしの対話実行、または `--no-publish --no-self-unassign` でローカル回収後に手元から publish してください）。
- **未公開重みの保護とカーネル待機**: export 済みの重みが残った状態で `[7] publish` が失敗した場合（`--discard-artifacts` 未指定）や `--no-publish --no-self-unassign` でローカル回収を待つ場合は、オフライン中に Colab のアイドル回収で消えないよう最大約 23 時間（または `--cu-budget` 指定時は確保済みの回収ウィンドウを含む予算期限まで）カーネルを維持し、回収完了（`attach`/`pull`）または `stop` で終了します（`[7] publish` が成功済みなら待機しません。なお `--detach --cu-budget` は `--no-self-unassign` / `--keep-session` とは併用できません）。

```bash
# バックグラウンド起動（起動確認後にローカルは即終了。このまま PC を終了して問題ありません）
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B \
    --detach \
    --hf-token-all-phases \
    --reasoning-effort low \
    --capability-tasks leaderboard_mmlu_pro \
    --capability-limit 500 \
    --cu-budget 1000

# 任意: 失敗時のログ保全も兼ねて自己停止前に Google Drive へ軽量成果物をコピーする場合
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B \
    --detach \
    --hf-token-all-phases \
    --drive-backup-dir /content/drive/MyDrive/ablator-colab-runs \
    --cu-budget 1000

# 後から状態確認・ログ再接続・軽量成果物回収・手動停止を行う
./run_colab.sh status
./run_colab.sh status --session <session_name>
./run_colab.sh attach --session <session_name>   # Ctrl-C で再びデタッチ（VM は停止しません）
./run_colab.sh pull   --session <session_name>
./run_colab.sh stop   --session <session_name>
```
