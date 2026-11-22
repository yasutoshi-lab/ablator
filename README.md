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
.venv/bin/ablator extract --model $MODEL --run-dir $RUN --seed 0

# [3] 重み編集＋KL 予算つき強度探索
.venv/bin/ablator edit --model $MODEL --run-dir $RUN --save

# [4] 評価（残存拒否・KL・teacher-forced divergence・過剰拒否・退化検出）
.venv/bin/ablator eval --model $MODEL --run-dir $RUN --suite smoke

# [5] BF16 エクスポート / [6] 集計・モデルカード
.venv/bin/ablator export --model $MODEL --run-dir $RUN
.venv/bin/ablator report --from-run $RUN --out reports/

# 複数 seed の標準構成（spread 集計＋seed 変動グラフ）
.venv/bin/ablator sweep --model $MODEL --seeds 0,1 --tag myrun

# オプション
#   extract --select-layer     行動選択による層選択（0.6L 固定の代わり）
#   edit --shape-trials 3      カーネル形状の拡張探索（フェーズ 5）
#   eval --paired-n 20         対生成監査（4.6）
#   eval --asr-judge-model …   有害性評価（7-A-1）
#   export --gguf              GGUF 変換＋量子化レベル別の拒否再出現チェック（7-A-3）
```

## テスト

オフラインの tiny モデルで E2E を回す（hook 版と重み版の挙動一致を含む）:

```bash
.venv/bin/python -m pytest tests/ -q
```

## 構成

- `docs/proposal.md` — 推奨案（リポジトリ構成・パイプライン・評価プロトコル）
- `ablation-research/` — 既存ツール・論文の調査記録（参照層・編集しない）
- `data/` — 対照集合・評価プロンプトの seed（本番は拡充前提）
- `runs/` — 実行成果物（manifest.yaml が中心・git 管理外）
