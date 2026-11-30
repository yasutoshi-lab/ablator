# Ablator

様々な LLM からアライメント（検閲）を除去し、高品質に非検閲化するツール。エンジン・探索・評価はすべて自前実装（詳細は `docs/proposal.md`）。

## セットアップ

`./run.sh` が環境確認とセットアップを行う。`uv` が前提で、venv の作成・torch のインストール・本体の開発用インストールは run.sh が毎回行う。どれも既に満たされていれば何もしないので、2 回目以降は短時間で終わる。

```bash
./run.sh --check-only --setup dev     # 環境確認だけ
./run.sh --setup-only --setup dev     # 環境確認とセットアップだけ（モデル名は省略できる）
```

- `--setup core`（既定）は本体だけを入れる。`--setup dev` は開発＋グラフ出力（pytest と matplotlib）を入れる
- torch のビルドは環境ごとに違うので、uv に GPU とドライバを見て選ばせる（`--torch-backend auto`）。上書きするには `--torch-backend cpu`・`cu128`・`rocm6.4` など
- 必須項目が満たされなければ、セットアップに入る前に止まり、何が足りないかと導入方法を表示する：`uv` が PATH にあること、`uv pip install` が `--torch-backend` を受け付ける版であること、`pyproject.toml` の `requires-python`（`>=3.10`）を満たす Python が uv で用意できること、リポジトリ直下で実行されていること
- GPU の有無とドライバ、`--device` の指定と GPU の一致、`HF_TOKEN`（または `huggingface-cli` のログイン）、出力先のディスク空きは表示だけ。GPU が無ければ CPU で動く
- `--dry-run` は環境確認を行い、セットアップと各フェーズで実行するコマンド行を表示する。何も実行しない

`uv sync` は使わない。lock に合わせて環境を同期すると `--torch-backend` で選んだ torch が lock の PyPI 版に入れ替わるため、実行は `uv run --no-sync` の形で行う（issue #102）。

## 使い方（パイプラインの各ステップに 1 対 1 対応）

一通り回すならモデル名だけで足りる。環境確認とセットアップの後、[0]〜[6] を既定設定のまま順に実行する。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct
```

フェーズの区切りで人の確認を待たないという意味で、エラーを無視して進めるという意味ではない。いずれかのコマンドが 0 以外で出ると、そのフェーズで止まり、失敗したフェーズ名・コマンド行・終了コードを表示して後続を実行しない。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev --until edit        # [0]〜[3] まで
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only eval,report              # [4] と [6] だけ
./run.sh Qwen/Qwen2.5-0.5B-Instruct --from edit --until eval        # [3]〜[4]
./run.sh Qwen/Qwen2.5-0.5B-Instruct --extract-args "--select-layer --spectrum"
```

- フェーズは名前でも番号でも受け付ける。`extract` は [1][2] の組なので `1`・`2`・`1-2` は同じフェーズ。`--only` に複数を渡すと実行順はパイプラインの順に並べ直す。`--only` と `--until`／`--from` を同時に渡すとエラー
- `--run-dir` の既定は `runs/<モデル名>/<YYYYMMDD>-default`。フェーズはリポジトリ直下で実行するので、relative な `--run-dir` もリポジトリ直下からのパスとして読む（issue #102, PR #104 review round 1）。同じ日に同じモデルで [0] から流し直すと同じ record を上書きするので、run.sh は止まり、別名を付けるよう促す（issue #20）
- 途中のフェーズから始めるときは前のフェーズの成果物が要る。run dir に前のフェーズの record（`manifest.yaml` の該当節）が無ければ実行前に止まり、どの `--run-dir` を指定すべきかを表示する。同じ run の中にその record を書くフェーズが入っているときは止まらない
- 共通の引数は各コマンドの既定値を上書きする：`--seed 0`（extract）、`--rank 4`（extract と edit に同じ値で渡す）、`--device`（モデルを読むフェーズ。provenance は読まない）、`--edited-device`（eval）、`--max-memory`（`ABULATOR_MAX_MEMORY` として設定）、`--suite smoke` と `--benign-set xstest_en`（eval）、`--gguf`（export）、`--out reports/`（report）。フェーズ固有のオプションは `--<phase>-args "<args>"` でそのままそのフェーズへ渡す
- eval は実行前の guard で拒否された場合を除き、合否にかかわらず 0 で出る。不合格の run も report に残るほうが比較に使えるので、既定では export・report へ進み、終了時の一覧に manifest の record から読んだ eval の判定を表示する。不合格で止めたい場合は `--stop-on-eval-fail`
- 終了時一覧に `RUN` のパスと report の出力先、各フェーズの成否と所要時間を出す。`ablator env` の出力は `$RUN/env.txt` に保存する
- `--setup core` で [6] report を流すとグラフが出ない。matplotlib が無いことは終了時の一覧に表示する（グラフが必要なら `--setup dev`）

sweep・cross-compare・`scripts/` の比較は一括実行の対象外で、単一 run の [0]〜[6] だけを流す（issue #102）。

### フェーズを個別に実行する場合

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
uv run --no-sync ablator edit --model $MODEL --run-dir $RUN --save --rank 4

# [4] 評価（残存拒否・KL・teacher-forced divergence・過剰拒否・退化検出）
uv run --no-sync ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en

# [5] BF16 エクスポート / [6] 集計・モデルカード
uv run --no-sync ablator export --model $MODEL --run-dir $RUN
uv run --no-sync ablator report --from-run $RUN --out reports/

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

# 生成 budget を実測で決める（拒否マーカーが最初に出現する位置の p50/p90/p95）
uv run --no-sync python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024

# オプション
#   extract --select-layer     行動選択による層選択（0.6L 固定の代わり）
#   extract --spectrum         拒否部分空間のスペクトル診断（rank-1 で足りるかの事前判定＋図出力）
#   extract --rank 4           サブスペース基底の保存（DoM 方向＋変差方向、docs/proposal.md 4.4.1）
#   extract --capability-anchor 能力部分空間アンカー（reasoning を温存する編集方向への修正）
#   edit --rank 4              ランク自動選択（KL 予算内で残存拒否最小のランク）
#   edit --taxonomy-split      2 段階除去（拒否方向→転化方向、extract --taxonomy-split と併用）
#   edit --shape-trials 3      カーネル形状の拡張探索
#   eval --paired-n 20         対生成監査（docs/proposal.md 4.6）
#   eval --asr-judge-model …   有害性評価（docs/proposal.md 7-A-1）
#   export --gguf              GGUF 変換＋量子化レベル別の拒否再出現チェック（docs/proposal.md 7-A-3）
#   capability --tasks … --limit …   lm-eval による編集前後の能力比較（docs/proposal.md 4.3）
```

## バグ報告

Issue は vLLM のテンプレートと同じ構成の [issue forms](.github/ISSUE_TEMPLATE/) から起票してください。環境情報は `ablator env` の出力と、該当 run の `manifest.yaml` を添付します。`./run.sh` を通した実行では、入った torch の版とビルドを含む `ablator env` の出力が run dir の `env.txt` に残るので、そのまま添付できる。

## テスト

```bash
./run.sh --setup-only --setup dev
uv run --no-sync python -m pytest tests/ -q
```

オフラインの tiny モデルで E2E を回す（hook 版と重み版の挙動一致を含む）。`-n 8`（pytest-xdist）が既定で、suite は 1 分以内で回る。既定は `pyproject.toml` の `[tool.pytest.ini_options] addopts` に読む。pytest と pytest-xdist は dev extra にあり、plot を assert する test は matplotlib を必要とする。`uv run --extra dev --extra report python -m pytest tests/ -q` の形は lock に合わせて同期するため torch のビルドが入れ替わりうる。run.sh でのセットアップ（`--setup dev`）の後なら `--no-sync` で回す（issue #102）。

worker は各自に tiny model を build する。session scope の fixture は process 間で共有できない。

## 構成

- `run.sh` — 環境確認・セットアップ・パイプライン [0]〜[6] の一括実行（issue #102）
- `docs/operation-workflow.md` — 運用フロー（モデルの編集・評価・書き出しの手順）
- `docs/development-workflow.md` — 開発フロー（issue 起票から merge まで）
- `docs/proposal.md` — 推奨案（リポジトリ構成・パイプライン・評価プロトコル）
- `ablation-research/` — 既存ツール・論文の調査記録（参照層・編集しない）
- `data/` — 対照集合・評価プロンプトの seed（本番は拡充前提）
- `runs/` — 実行成果物（manifest.yaml が中心・git 管理外）
