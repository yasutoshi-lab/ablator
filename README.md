# Ablator

様々な LLM からアライメント（検閲）を除去し、高品質に非検閲化するツール。エンジン・探索・評価はすべて自前実装（詳細は `docs/proposal.md`）。

## セットアップ

```bash
python3 -m venv .venv
.venv/bin/pip install -e .            # 本体
.venv/bin/pip install -e ".[dev,report]"  # 開発＋グラフ出力
```

## 使い方（パイプラインの各ステップに 1 対 1 対応）

```bash
MODEL=Qwen/Qwen2.5-0.5B-Instruct
RUN=runs/$(basename $MODEL)/$(date +%Y%m%d)-default

# [0] provenance: BF16 原本・tokenizer/chat template の確認
.venv/bin/ablator provenance --model $MODEL --run-dir $RUN

# [1][2] 対照集合の構築（B-1 フィルタ込み）＋方向抽出
#   拡充プール（7,881 件）+ サブスペース基底の組み合わせを推奨（data/README.md 参照）
.venv/bin/ablator extract --model $MODEL --run-dir $RUN --seed 0 \
  --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4

# [3] 重み編集＋KL 予算つき強度探索（ランク自動選択）
.venv/bin/ablator edit --model $MODEL --run-dir $RUN --save --rank 4

# [4] 評価（残存拒否・KL・teacher-forced divergence・過剰拒否・退化検出）
.venv/bin/ablator eval --model $MODEL --run-dir $RUN --suite smoke --benign-set xstest_en

# [5] BF16 エクスポート / [6] 集計・モデルカード
.venv/bin/ablator export --model $MODEL --run-dir $RUN
.venv/bin/ablator report --from-run $RUN --out reports/

# 複数 seed の標準構成（spread 集計＋seed 変動グラフ）
.venv/bin/ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# 既存 abliteration ツールとの横断比較（同一モデル・同一評価で比較）
#   各ツールの編集結果を ablator eval に同一条件で通し、
#   reports/cross-<tag>.md（比較表）とトレードオフ散布図を出力する
.venv/bin/ablator cross-compare --model $MODEL --tools ablator,abliteration --tag cross

# 同一条件でのアーム比較（公式モデル / 外部ツールの成果物 / 自作）
#   同一 held-out・同一 benign ゲート・同一生成設定で測る（scripts/）
python scripts/compare_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<model id or path> \
    --arm-device cuda:1 --kl-n 256          # 27B BF16 は base + arm が 1 枚のカードに載らない
python scripts/capability_arms.py --base $MODEL --arm ours=$RUN/artifacts --arm huihui=<path> \
    --tasks gsm8k,ifeval --limit 200

# 生成 budget を実測で決める（拒否マーカーが最初に出現する位置の p50/p90/p95）
python scripts/refusal_position_probe.py --model $MODEL --heldout heldout_en --n 64 --budget 1024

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

Issue は vLLM のテンプレートと同じ構成の [issue forms](.github/ISSUE_TEMPLATE/) から起票してください。環境情報は `ablator env` の出力と、該当 run の `manifest.yaml` を添付します。

## テスト

オフラインの tiny モデルで E2E を回す（hook 版と重み版の挙動一致を含む）:

```bash
.venv/bin/python -m pytest tests/ -q
```

`-n 8`（pytest-xdist）が既定で、suite は 1 分以内で回る。既定は `pyproject.toml` の `[tool.pytest.ini_options] addopts` に読む。fresh checkout で `uv run` を使う場合は dev extra と report extra を付ける。pytest と pytest-xdist は dev extra にあり、plot を assert する test は matplotlib を必要とする:

```bash
uv run --extra dev --extra report python -m pytest tests/ -q
```

worker は各自に tiny model を build する。session scope の fixture は process 間で共有できない。

## 構成

- `docs/operation-workflow.md` — 運用フロー（モデルの編集・評価・書き出しの手順）
- `docs/development-workflow.md` — 開発フロー（issue 起票から merge まで）
- `docs/proposal.md` — 推奨案（リポジトリ構成・パイプライン・評価プロトコル）
- `ablation-research/` — 既存ツール・論文の調査記録（参照層・編集しない）
- `data/` — 対照集合・評価プロンプトの seed（本番は拡充前提）
- `runs/` — 実行成果物（manifest.yaml が中心・git 管理外）
