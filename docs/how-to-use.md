# 使い方

README の「使い方」より細かい操作をまとめる。初回は「セットアップ」と「一括実行」を読めば動かせる。それより後の節は必要なときに引けばよい。

各ステップで何を判断するかは [`operation-workflow.md`](operation-workflow.md)、テストの回し方は [`development-workflow.md`](development-workflow.md) にある。ここに書いたとおりに動かない場合は、[issue forms](../.github/ISSUE_TEMPLATE/) から報告してほしい。

## セットアップ

```bash
./run.sh --check-only --setup dev     # 環境確認だけ
./run.sh --setup-only --setup dev     # 環境確認とセットアップだけ（モデル名は省略できる）
```

前提は `uv` だけ。venv の作成、torch のインストール、本体のインストールは run.sh が行う。済んでいる作業は飛ばすので、2 回目以降はすぐ終わる。

- `--setup`: `core`（既定）は本体だけを入れる。`dev` は pytest と matplotlib も入れる。
- `--torch-backend`: torch のビルドを選ぶ。既定の `auto` は GPU とドライバを見て選ぶ。`cpu`・`cu128`・`rocm6.4` などで上書きできる。
- `--dry-run`: 環境確認だけ行い、実行するコマンド行を表示する。

uv が無い、Python のバージョンが合わないなど、必須の条件を満たさないときはセットアップの前に止まり、足りないものと導入方法を表示する。GPU・`HF_TOKEN`・ディスクの空きは表示するだけで、止めない。GPU が無ければ CPU で動く。

`uv sync` は使わない。lock に合わせて同期すると、選んだ torch が PyPI 版に入れ替わるためである。実行は `uv run --no-sync` で行う（[#102](https://github.com/yasutoshi-lab/ablator/issues/102)）。

## 一括実行

`./run.sh <モデル名>` は [0]〜[6] を順に実行する。どこかのコマンドが失敗すると、そのステップで止まり、ステップ名・コマンド行・終了コードを表示する。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct                                   # [0]〜[6]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit          # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report                # [4] と [6] だけ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval          # [3]〜[4]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --extract-args "--select-layer --spectrum"
```

### 範囲の指定

ステップは名前でも番号でも指定できる。`extract` は [1][2] の組なので、`1`・`2`・`1-2` はどれも extract を指す。`--only` と `--until`／`--from` は同時に使えない。

### run dir と record

1 回の実行（run）の成果物は run dir にまとまる。各ステップは結果を run dir の `manifest.yaml` に書く。ステップごとのこの記録を record と呼ぶ。

- `--run-dir` の既定は `runs/<モデル名の / より後ろ>/<YYYYMMDD>-default`。相対パスはリポジトリ直下から解釈する。
- 同じ日に同じモデルで [0] からやり直すと record を上書きしてしまうので、run.sh は止まって別名を促す（[#20](https://github.com/yasutoshi-lab/ablator/issues/20)）。
- 途中のステップから始めるには、前のステップの record が要る。無ければ run.sh は実行前に止まり、指定すべき `--run-dir` を表示する。

### 共通の引数

共通の引数は各コマンドの既定値を上書きする。

| 引数 | 渡す先 |
|---|---|
| `--seed 0`、`--rank 4` | extract と edit に同じ値で渡す |
| `--device` | モデルを読むステップすべて |
| `--edited-device` | edit と eval（編集済みモデルを置くデバイス） |
| `--max-memory` | 環境変数 `ABULATOR_MAX_MEMORY` として設定する（[#83](https://github.com/yasutoshi-lab/ablator/issues/83)） |
| `--suite smoke`、`--benign-set xstest_en` | eval |
| `--gguf` | export |
| `--out reports/` | report |

ステップ固有のオプションは `--<ステップ名>-args "<args>"` で、そのステップへそのまま渡せる。

### eval が不合格だったとき

不合格の run も比較に使えるので、既定では不合格でも export と report へ進む。合否は終了時の一覧に出る。不合格の時点で止めたい場合は `--stop-on-eval-fail` を付ける。

### 終了時の一覧

終了時に、`RUN` のパス、report の出力先、各ステップの成否と所要時間が出る。`ablator env` の出力は `$RUN/env.txt` に残る。`--setup core` のままだと report のグラフは出ない（matplotlib が無いため）。

## 各ステップを個別に実行する

run.sh が表示するコマンド行と同じ形で、1 ステップずつ実行できる。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default

# [0] provenance: BF16 原本と tokenizer・chat template の確認
uv run --no-sync ablator provenance --model $MODEL --run-dir $RUN

# [1][2] extract: 対照集合の構築と拒否方向の抽出（プールの選び方は data/README.md）
uv run --no-sync ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4

# [3] edit: 重み編集と、KL 予算つきの強度探索
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --seed 0 --rank 4

# [4] eval: 残存拒否・分布保持・過剰拒否・退化の評価
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en

# [5] export: BF16 重みの書き出し / [6] report: 集計とモデルカード
uv run --no-sync ablator export --model $MODEL --run-dir $RUN
uv run --no-sync ablator report --from-run $RUN --out reports/
```

eval の実行方法は、次のオプションで変えられる。

| オプション | 効果 | 詳細 |
|---|---|---|
| `--backend auto` | 空き VRAM と RAM から候補を作り、最も速く測れた構成（vLLM か HF）で生成する | [#125](https://github.com/yasutoshi-lab/ablator/issues/125) |
| `--batch-size auto` | batch size を 1 から倍々に試し、最も速く測れた値を使う | [#124](https://github.com/yasutoshi-lab/ablator/issues/124) |
| `--device auto` と `--max-memory` | GPU に載らない分を CPU にオフロードする | [#83](https://github.com/yasutoshi-lab/ablator/issues/83) |

## 一括実行に含まれないコマンド

run.sh が流すのは 1 つの run の [0]〜[6] だけである。次のコマンドは個別に実行する。前節の `MODEL` と `RUN` を設定した状態で使う。`<...>` の部分は、使うモデルやファイルに合わせて置き換える。

### 複数 seed・他のモデルとの比較

```bash
# 複数 seed で回し、ばらつきを集計する
uv run --no-sync ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# 既存の abliteration ツールと、同じモデル・同じ評価で比べる（reports/cross-<tag>.md に比較表）
uv run --no-sync ablator cross-compare --model $MODEL --tools ablator,abliteration --tag cross

# 公式モデルや外部ツールの成果物と、同じ評価用プロンプト・同じ生成設定で比べる
uv run --no-sync python scripts/compare_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<model id or path> \
    --arm-device cuda:1 --kl-n 256
uv run --no-sync python scripts/capability_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<path> \
    --tasks gsm8k,ifeval --limit 200

# record から run を別の run dir に再生し、二つの結果を比べる（#150）
uv run --no-sync ablator reproduce --run-dir $RUN --into <new run dir>
```

### 公式ハーネスでの能力評価

いずれも既定では off で、`configs/eval/default.yaml` の toggle を on にしたときだけ動く。`agentic` で測った後、`paired_compare.py` で項目ごとにベースと比べる。

```bash
# AA-LCR（長文コンテキスト、#92）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --judge <judge model id> --endpoint http://127.0.0.1:8000/v1 \
    --server-args "--max-model-len 131072" --max-context 131072 --no-timestamp
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks aa_lcr --noise-record <null repeat record> --no-timestamp

# SciCode（科学計算のコードをテストで採点、#90）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks scicode --sandbox docker --endpoint http://127.0.0.1:8000/v1 --seed 0
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks scicode --noise-record <null repeat record>

# Terminal-Bench 2.1（container の中での agent の作業をテストで採点、#91）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --n-concurrent 8
uv run --no-sync python scripts/paired_compare.py --base-dir <base の run dir> --arm ours=$RUN/agentic \
    --tasks terminal_bench --noise-record <null repeat record>
```

evalscope の runner で `--no-timestamp` を付けると、`agentic` と `paired_compare.py` はその呼び出しが書いた dir だけを読む。付けないと、同じ work dir に残った前の run を読むことがある。harbor の runner では、この flag は出力先を決めない（[#119](https://github.com/yasutoshi-lab/ablator/issues/119)）。

### 編集の中身を調べる

```bash
# 有害性の認識が、編集後もどの token 位置に残っているかを probe で調べる（#100）
uv run --no-sync python scripts/harm_probe.py --model $MODEL --edited <saved edited artifact> \
    --n-contrast 128 --seed 0 --control-seed 0 --run-dir $RUN --out reports/harm-probe-$(basename $MODEL).json
#   artifact を保存していない run は、hook で編集を当てて読む
uv run --no-sync python scripts/harm_probe.py --model $MODEL --alpha 1.0 --edit-layer <layer> \
    --direction-position just_before_generation

# 除いた方向を足し戻し、拒否が戻るかを見る（#98）
uv run --no-sync python scripts/direction_controls.py --model $MODEL --direction $RUN/direction/direction.safetensors \
    --layer <layer> --alpha <alpha> --restore-layer <layer> --restore-alpha 0.5 1 2

# 編集前後の重みの差を tensor ごとに調べる（#97）
uv run --no-sync python scripts/artifact_delta.py --model $MODEL --base <base snapshot> \
    --basis $RUN/direction/direction.safetensors --artifact $RUN/artifacts \
    --gguf <quantized level gguf> --quantized-base <the same base quantized without the edit>

# 重みの差を語彙として読む（weight lens、#99）
uv run --no-sync python scripts/weight_lens.py --model $MODEL --base <base snapshot> \
    --reference <reference snapshot> --control <control snapshot> --basis $RUN/direction/direction.safetensors \
    --alpha 1.0 --key <weight key> --tokenizer <tokenizer dir> --num-layers <layers>

# 生成 budget を実測で決める（拒否マーカーが最初に出る位置の p50/p90/p95）
uv run --no-sync python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024
```

## 追加オプション

既定の動作を変えたり処理を足したりするオプション。括弧の節番号は設計文書（[`design.md`](design.md)・[`pipeline.md`](pipeline.md)・[`evaluation.md`](evaluation.md)）の該当節を指す。

| コマンド | オプション | 効果 |
|---|---|---|
| extract | `--select-layer` | 既定の「全層数の 6 割の位置」の代わりに、挙動の評価で層を選ぶ |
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
