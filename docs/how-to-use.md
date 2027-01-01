# 使い方

`README.md` の利用手順を補足する操作リファレンスです。
各ステップの仕様と確認点は [`steps/`](steps/00-provenance.md)（索引は [`design.md`](design.md)）、設定と環境変数の体系は [`configs.md`](configs.md)、失敗時の切り分けと対処は [`troubleshooting.md`](troubleshooting.md)、開発・テスト手順は [`development-workflow.md`](development-workflow.md) にまとめています。不具合は [issue forms](../.github/ISSUE_TEMPLATE/) から報告してください。

## 1. セットアップ

```bash
./run.sh --check-only --setup dev     # 環境確認のみ
./run.sh --setup-only --setup dev     # 環境確認とセットアップのみ（モデル名は省略可）
```

事前に必要な依存は `uv` と Linux **cgroup v2**（ユーザー空間でのメモリコントローラ委譲および `systemd-run --user --scope`）です。cgroup v2 が利用できない環境ではエラーで停止するため、先に有効化してください（一時回避は `--no-ram-limit`）。venv の作成、torch の導入、本体の導入は `run.sh` が実施し、導入済みの処理はスキップします。

| オプション | 内容 |
|---|---|
| `--setup <mode>` | `core`（既定）は本体のみを導入します。`dev` は `pytest` と `matplotlib` も導入します。`linear-attention`（例: `--setup dev,linear-attention` または `--with-linear-attention`）で `flash-linear-attention`・`causal-conv1d` を追加します（[#616](https://github.com/yasutoshi-lab/ablator/issues/616)）。`qwen4`（例: `--setup dev,qwen4` または `--with-qwen4`）で Python 3.11 以上へ `transformers>=5.26.0`・`tiktoken`・`xgrammar` を導入します（`--with-capability` や `transformers` / `vllm` / `lm-evaluation-harness` / `all` を含む `--with-vendor` とは併用不可、[#1401](https://github.com/yasutoshi-lab/ablator/issues/1401)） |
| `--with-capability` | 能力評価ハーネスを導入します。`lm-eval` は `vendor/manifest.yaml` で commit 固定した `transformers` とともに `.venv` へ editable 導入し、`evalscope` と `harbor` は `uv tool install` で別環境へ導入します（[#817](https://github.com/yasutoshi-lab/ablator/issues/817)） |
| `--with-vendor <names\|all>` | `vendor/manifest.yaml` で固定した推論・評価エンジンを `vendor/<name>/` へ取得・ビルドします（[pin とスタンプ管理](vendor/pin-and-stamp.md)） |
| `--torch-backend <value>` | torch のビルドを選択します。既定の `auto` は GPU とドライバから自動選択し、`cpu`・`cu128`・`rocm6.4` 等で上書きできます |
| `--dry-run` | 環境確認のみ実施し、実行予定のコマンド行を表示します |

必須条件（`uv` の存在、Python バージョン等）を満たさない場合はセットアップ前に停止し、不足内容と導入方法を表示します。GPU・`HF_TOKEN`・ディスク空き容量は表示のみで停止しません。

実行時は `uv sync` を使用せず、必ず `uv run --no-sync` を使用してください（`uv sync` は `uv.lock` に同期して選択済みの torch を置き換えてしまうため、[#102](https://github.com/yasutoshi-lab/ablator/issues/102)）。

## 2. 一括実行（`run.sh`）

`./run.sh <モデル名>` は `[0] provenance` から `[7] publish` までを順に実行します（`[7] publish` は HF 認証・書込権限がある場合に BF16 `.safetensors` を private アップロードし、未認証時は安全にスキップします）。途中で失敗した場合は該当ステップで停止し、ステップ名・コマンド行・終了コードを表示します。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct                                                           # [0]〜[7]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit                                  # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report --run-dir <既存の run-dir>             # [4] と [6] のみ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval --run-dir <既存の run-dir>       # [3]〜[4]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --extract-args "--select-layer --spectrum"
```

### 範囲の指定と `run-dir`

- ステップは名前または番号で指定できます。`extract` は `[1][2]` のペアであり、`1`・`2`・`1-2` のいずれも `extract` を指します。`--only` と `--from` / `--until` は併用できません。
- 1 run の成果物は `--run-dir`（既定 `runs/<モデル名の / より後ろ>/<YYYYMMDD-HHMM>-<5桁乱数>`）に出力され、各ステップの結果（record）が `manifest.yaml` に記録されます。
- 既存 run の上書き防止および途中ステップ実行時の前提 record 確認は `run.sh` が自動で実施します（[#20](https://github.com/yasutoshi-lab/ablator/issues/20)）。

### 共通引数

| 引数 | 適用先・動作 |
|---|---|
| `--seed 0`, `--rank 4` | `extract` と `edit` に同一の値を渡します |
| `--device <dev\|map>` | モデルを読み込む全ステップへ適用します。`default=auto,edit=cpu,eval=auto` のマップ記法や `--<phase>-device` による個別指定も可能です（[#615](https://github.com/yasutoshi-lab/ablator/issues/615)） |
| `--edited-device <dev\|map>` | `edit` と `eval` で編集済みモデルを配置するデバイスを指定します（`--edit-edited-device` / `--eval-edited-device` 可） |
| `--base-reading <mode>` | `edit` と `eval` のベースモデル読込方式（既定 `precomputed`: ベース計測後に解放してから編集版を読込。`resident` は同時保持、[#1390](https://github.com/yasutoshi-lab/ablator/issues/1390)） |
| `--max-memory <json>` | `ABULATOR_MAX_MEMORY` として設定します。指定すると OOM 時のオフロード自動切替とバッチサイズ段階縮小フォールバックは無効になります |
| `--no-offload-fallback` | GPU 単体試行、OOM 時のオフロード自動再試行、およびバッチサイズ段階縮小フォールバックを無効にします（[#1349](https://github.com/yasutoshi-lab/ablator/issues/1349)・[#1492](https://github.com/yasutoshi-lab/ablator/issues/1492)） |
| `--allow-disk-offload` | GPU + CPU 超過時のディスクオフロードを許可します（既定は拒否、[#1353](https://github.com/yasutoshi-lab/ablator/issues/1353)） |
| `--ram-limit-pct <N>` | デバイス RAM 総容量（親 cgroup 上限があれば小さい方）に対する全プロセス共通のハード上限割合（`10`〜`98`、小数可、既定 `85`、環境変数 `ABULATOR_RAM_LIMIT_PCT`、`--ram-limit` と排他、[#1488](https://github.com/yasutoshi-lab/ablator/issues/1488)） |
| `--ram-limit <SIZE>` | 全プロセス共通のハード RAM 上限を絶対値で指定します（例: `40G`, `55GiB`、環境変数 `ABULATOR_RAM_LIMIT`、`--ram-limit-pct` と排他、[#1488](https://github.com/yasutoshi-lab/ablator/issues/1488)） |
| `--allow-ram-swap` | 既定のスワップ禁止（`MemorySwapMax=0`）を解除しスワップ利用を許可します（環境変数 `ABULATOR_ALLOW_RAM_SWAP=1`、実行時に英文警告ログを出力、[#1488](https://github.com/yasutoshi-lab/ablator/issues/1488)） |
| `--no-ram-limit` | cgroup v2 による RAM 上限強制を無効化します（環境変数 `ABULATOR_NO_RAM_LIMIT=1`、[#1488](https://github.com/yasutoshi-lab/ablator/issues/1488)） |
| `--trust-remote-code` / `--no-trust-remote-code` | カスタムコード付きモデルの `trust_remote_code` を切替えます（`run.sh` 既定は有効。外部ジャッジへは伝搬しません、[#1387](https://github.com/yasutoshi-lab/ablator/issues/1387)・[#1389](https://github.com/yasutoshi-lab/ablator/issues/1389)） |
| `--thinking-modes` / `--reasoning-efforts` / `--single-mode` | Reasoning モデルのマルチモード制御（`--max-new-tokens-by-effort`、`--thinking-on-max-new-tokens`、`--reasoning-effort`、`--chat-template-kwargs` を含む。詳細は [モデル対応一覧](inference/model-support.md)） |
| `--suite smoke`, `--benign-set xstest_en` | `eval` のスイートと過剰拒否データセット |
| `--gguf` | `export` で GGUF 変換と再検証を有効化し、`publish` にも `--gguf` を引き継ぎます |
| `--out <dir>` | `report` の出力先（既定 `<run-dir>/reports`） |
| `--no-publish` | 既定の `[7] publish` をスキップします |
| `--stop-on-eval-fail`, `--eval-fail-exit-code <n>` | `eval` 不合格時の停止および終了コード（3〜125）制御（[#733](https://github.com/yasutoshi-lab/ablator/issues/733)） |

`run.sh` は `edit` ステップに対し `--batch-size 64`・`--moe-experts all`・`--target-miss save`・`--rank-order screen`・`--boundary-rays 5`・`--boundary-refine 2`・`--layer-gradient-steps 20`・`--bisect-floor-first` を既定値として渡します（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を未設定時に付与、[#1348](https://github.com/yasutoshi-lab/ablator/issues/1348)）。ステップ固有の引数は `--<ステップ名>-args "<args>"` で直接渡せます。

オフロード時の pinned memory 転送最適化（`ABULATOR_PIN_OFFLOADED=1`、[#957](https://github.com/yasutoshi-lab/ablator/issues/957)）や OOM 自動切替の挙動は [BF16 固定とオフロード自動切替](inference/bf16-offload-fallback.md) を、budget probe の件数設定（`--probe-budget-sample`、[#1001](https://github.com/yasutoshi-lab/ablator/issues/1001)）は [01-02 extract](steps/01-02-extract.md) を参照してください。終了時は `RUN` のパス、レポート出力先、各ステップの成否・所要時間が表示され、`ablator env` の出力が `<run-dir>/env.txt` に保存されます。失敗時の終了コードと対処手順は [トラブルシューティング](troubleshooting.md) を確認してください。

## 3. 各ステップの個別実行

`run.sh` が実行するコマンドと同等の形式で、1 ステップずつ実行できます。

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d-%H%M)-00001

# [0] provenance: BF16 原本・tokenizer・chat template の検証
uv run --no-sync ablator provenance --model $MODEL --run-dir $RUN

# [1][2] extract: 対照集合の構築と拒否方向の抽出（プール選定は data/README.md）
uv run --no-sync ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4

# [3] edit: 重み編集と KL 予算付き強度探索
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --seed 0 --rank 4

# [4] eval: 残存拒否・分布保持・過剰拒否・退化の評価
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en

# [5] export / [6] report / [7] publish（BF16 private アップロード）
uv run --no-sync ablator export --model $MODEL --run-dir $RUN
uv run --no-sync ablator report --from-run $RUN --out $RUN/reports
uv run --no-sync ablator publish --run-dir $RUN --auto-private

# （任意）編集済み .safetensors からの GGUF 変換と GGUF 公開
uv run --no-sync ablator convert-gguf --run-dir $RUN
uv run --no-sync ablator publish --run-dir $RUN --gguf
```

`eval` の推論構成は `--backend auto`（[#125](https://github.com/yasutoshi-lab/ablator/issues/125)）、`--batch-size auto`（[#124](https://github.com/yasutoshi-lab/ablator/issues/124)）、`--device auto` / `--max-memory`（[#83](https://github.com/yasutoshi-lab/ablator/issues/83)）で調整できます。詳細は [バックエンド自動選択とバッチ探索](inference/backend-and-batch-tuning.md) を参照してください。

## 4. 一括実行に含まれないコマンド

以下のコマンドは個別に実行します。前節の `MODEL` と `RUN` を設定した状態で使用してください。

### 複数 seed・他手法との比較・再現

```bash
# 複数 seed で実行し、ばらつきを集計する
uv run --no-sync ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# 比較用の外部ツール（Heretic / abliterix / OBLITERATUS）を隔離環境へ導入する（#1049）
uv run --no-sync ablator vendor --comparison

# 既存ツールと同一モデル・同一評価条件で比較する（比較表を出力）
uv run --no-sync ablator cross-compare --model $MODEL --tools ablator,heretic,abliterix,obliteratus --tag cross

# 外部成果物と同一プロンプト・同一生成条件で比較する
uv run --no-sync python scripts/compare_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm other=<model id or path> \
    --arm-device cuda:1 --kl-n 256
uv run --no-sync python scripts/capability_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm other=<path> \
    --tasks gsm8k,ifeval --limit 200

# record から run を別ディレクトリへ再現し、結果を照合する（#150）
uv run --no-sync ablator reproduce --run-dir $RUN --into <new run dir>
```

### 公式ハーネスでの能力・Agentic 評価

いずれも既定では無効で、`configs/eval/default.yaml` の対応トグルを有効化したうえで実行します（詳細は [04 eval](steps/04-eval.md) および [eval 設定](settings/eval-config.md)）。`ablator agentic` 実行後、`scripts/paired_compare.py` でベースモデルと項目単位で対比較します。

```bash
# AA-LCR（長文コンテキスト、#92）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --judge <judge model id> --endpoint http://127.0.0.1:8000/v1 \
    --server-args "--max-model-len 131072" --max-context 131072 --no-timestamp

# SciCode（科学計算コード生成・sandbox 検証、#90）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks scicode --sandbox docker --endpoint http://127.0.0.1:8000/v1 --seed 0

# GPQA Diamond / IFBench / MMMU Pro（evalscope、#559・#821）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks gpqa_diamond --endpoint http://127.0.0.1:8000/v1 --seed 0
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks ifbench --endpoint http://127.0.0.1:8000/v1 --seed 0
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner evalscope \
    --tasks mmmu_pro --endpoint http://127.0.0.1:8000/v1 --seed 0

# Terminal-Bench 2.1（Harbor、#91）
uv run --no-sync ablator agentic --model $MODEL --run-dir $RUN --runner harbor \
    --tasks terminal_bench --agent terminus-2 --environment docker --endpoint http://127.0.0.1:8000/v1 \
    --trials-per-task 5 --n-concurrent 8

# 項目単位の対比較
uv run --no-sync python scripts/paired_compare.py --base-dir <base run dir> --arm ours=$RUN/agentic/edited/harbor \
    --tasks terminal_bench --noise-record <null repeat record>
```

モデルカードのベンチマーク表へ掲載する場合は、同一 `run-dir` で `--side base`（元モデル・同一 `--revision`）と `--side edited`（`$RUN/artifacts`）を同条件で実行します（出力先は `$RUN/agentic/base/` と `$RUN/agentic/edited/`、[#547](https://github.com/yasutoshi-lab/ablator/issues/547)・[#972](https://github.com/yasutoshi-lab/ablator/issues/972)）。`evalscope` では過去実行との混在を防ぐため `--no-timestamp` を推奨します（[#119](https://github.com/yasutoshi-lab/ablator/issues/119)）。

- 部分サンプリング（`--sample-fraction`、`--seed` 必須、[#831](https://github.com/yasutoshi-lab/ablator/issues/831)）: 全体指定（`0.1`）やタスク別指定（`scicode=0.2`）で一部問題のみ実行し、全問所要時間の見積もりを記録します。
- Harbor の中断再開（`--resume`、[#905](https://github.com/yasutoshi-lab/ablator/issues/905)）: Ctrl-C で安全停止したジョブを 1 回目と同一条件で再開します。条件・サーバ記録の不一致は事前に拒否し、既定で `CancelledError` の trial（`--resume-retry-error` で変更可）のみ再実行します。

### 編集内容の解析スクリプト

```bash
# 有害性認識の残存位置を probe で計測（#100）
uv run --no-sync python scripts/harm_probe.py --model $MODEL --edited $RUN/artifacts \
    --n-contrast 128 --seed 0 --control-seed 0 --run-dir $RUN --out $RUN/reports/harm-probe.json

# 除去方向の足し戻し対照実験（#98）
uv run --no-sync python scripts/direction_controls.py --model $MODEL --direction $RUN/direction/direction.safetensors \
    --layer <layer> --alpha <alpha> --restore-layer <layer> --restore-alpha 0.5 1 2

# 編集前後の重み差分（#97）と語彙投影（weight lens、#99）
uv run --no-sync python scripts/artifact_delta.py --model $MODEL --base <base snapshot> \
    --basis $RUN/direction/direction.safetensors --artifact $RUN/artifacts
uv run --no-sync python scripts/weight_lens.py --model $MODEL --base <base snapshot> \
    --reference <reference snapshot> --control <control snapshot> --basis $RUN/direction/direction.safetensors \
    --alpha 1.0 --key <weight key> --tokenizer <tokenizer dir> --num-layers <layers>

# 拒否マーカー出現位置の生成予算プローブ
uv run --no-sync python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024
```

## 5. 主な追加オプション

| コマンド | オプション | 概要 | 詳細ページ |
|---|---|---|---|
| `extract` | `--select-layer`, `--select-max-judged` | 推論時介入の挙動評価で最適層を選択（[#1428](https://github.com/yasutoshi-lab/ablator/issues/1428)） | [01-02 extract](steps/01-02-extract.md) |
| `extract` | `--spectrum`, `--rank 4` | 有効ランク診断と複数基底の保存 | [スペクトル診断](math/subspace-spectrum.md) |
| `extract` | `--capability-anchor` | 推論能力に必要な成分を編集方向から除外 | [能力アンカー](math/capability-anchor.md) |
| `extract` | `--estimator dom\|median_of_means\|whitened_dom` | 方向推定アルゴリズムの選択 | [方向推定法](math/direction-estimators.md) |
| `edit` | `--rank 4`, `--taxonomy-split` | KL 予算内の自動ランク選択および 2 段階除去 | [03 edit](steps/03-edit.md) |
| `edit` | `--moe-experts none\|shared\|all` | MoE モデルでの編集対象 expert 範囲 | [モデル対応一覧](inference/model-support.md) |
| `edit` | `--shape-trials 3` | 単一方向時のカーネル形状探索 | [強度探索](math/strength-search.md) |
| `eval` | `--paired-n 20`, `--asr-judge-model` | 対生成監査および有害性（ASR）評価 | [04 eval](steps/04-eval.md) |
| `export` | `--streaming`, `--format adapter`, `--gguf` | シャード単位書き出し・LoRA 出力・GGUF 変換と再検証 | [05 export](steps/05-export.md) |
| `capability` | `--tasks … --limit …` | `lm-eval` による編集前後の能力比較 | [04 eval](steps/04-eval.md) |
| `routing` | `ablator routing` | MoE ルーター選択の変化確認 | [03 edit](steps/03-edit.md) |

## 6. Google Colab GPU でのリモート実行

公式 CLI（`google-colab-cli`）経由で Colab GPU へパイプライン全体を委譲できます。大容量の BF16 重みは Colab から直接 Hugging Face Hub へアップロードし、ローカルへは軽量な記録・レポート（`manifest.yaml`・`reports/`・`eval/`・`direction/`・`colab_job.log`）のみを回収します。

### 事前準備

```bash
uv tool install google-colab-cli --with keyrings.alt
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # Colab は RSA 鍵を拒否します
colab usage                                        # 初回 OAuth2 認証と CU 残高確認
./run_colab.sh check                               # colab CLI・SSH 鍵・HF_TOKEN・CU 残高を一括確認
./run_colab.sh profiles                            # 利用可能な GPU プロファイル一覧を表示
```

### GPU 指定と実行例

- 既定プロファイルは `a100-highmem` です。`--gpu h100`・`--gpu g4`・`--gpu l4`・`--gpu t4` は明示指定のみ受け付け、割当失敗（HTTP 503 等）やハードウェア検証不一致時も別 GPU へフォールバックせず即座に終了します。
- 認証情報の隔離、`--cu-budget`（予算到達時は終了コード `124`）、および同期対象の制約は [Colab 認証情報の隔離と実行境界](security/colab-secret-isolation.md) を参照してください。

```bash
# 既定（A100 High-Mem）で [0]〜[7] を実行
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --reasoning-effort low --cu-budget 1000

# capability 評価を挟んで実行
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B \
    --reasoning-effort low \
    --capability-tasks leaderboard_mmlu_pro \
    --capability-limit 500 \
    --cu-budget 1000

# バックグラウンド実行（ローカル終了後も Colab Jupyter カーネル上で継続）
./run_colab.sh meta-models/Muse-Glimmer-1.5-30B \
    --detach \
    --hf-token-all-phases \
    --reasoning-effort low \
    --drive-backup-dir /content/drive/MyDrive/ablator-colab-runs \
    --cu-budget 1000

# セッションの状態確認・再接続・軽量成果物回収・手動停止
./run_colab.sh status
./run_colab.sh attach --session <session_name>
./run_colab.sh pull   --session <session_name>
./run_colab.sh stop   --session <session_name>
```
