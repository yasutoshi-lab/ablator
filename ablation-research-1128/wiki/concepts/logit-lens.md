---
type: concept
created: 2026-06-30
updated: 2026-10-11
sources: [wiki/sources/interpreting-gpt-the-logit-lens, wiki/sources/tuned-lens-eliciting-latent-predictions-from-transformers-with-the-tuned-lens, wiki/sources/logitlens4llms-extending-logit-lens-analysis-to-modern-large-language-models, wiki/sources/llm-transparency-tool-repo-analysis, wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression, wiki/sources/certified-by-abstention-distribution-free-guarantees-for-chain-of-thought-verifiers-at-small-calibration-budgets]
tags: [paper, interpretability, logit-lens, mechanistic-interpretability, transformer, residual-stream]
confidence: high
---

# Logit Lens（ロジットレンズ）

## 定義

**Logit Lens** は、Transformer 系 LLM の**中間層の隠れ状態（residual stream）を、最終層と同じ unembedding 変換で語彙空間へ射影し、その層時点での「予測分布」を読み取る**解釈可能性（interpretability）手法。nostalgebraist が2020年に GPT-2 を対象に提唱した（[[wiki/sources/interpreting-gpt-the-logit-lens]]）。

計算は次の通り（unembedding 行列 `W_U`、最終 LayerNorm を流用）:

```
LogitLens(h_ℓ) = LayerNorm[h_ℓ] · W_U      # h_ℓ = 第ℓ層の隠れ状態
                                            # softmax を掛けて語彙上の確率分布に
```

GPT 系では出力デコード行列が入力埋め込み行列と関連する（多くは重み共有 `W_U ≈ W^T`）ため、中間層ベクトルを語彙空間へ射影しても意味のある分布になる、という経験的事実に依拠する。

## なぜ重要か

- **「モデルが各層時点で何を予測しようとしているか」を人間可読な語彙で観測**できる。Attention 重みの可視化とは別系統の窓
- 予測の段階的構築が見える: 浅→深で **「無意味」→「浅い当て推量」→「良い推測」** と収束（[[wiki/sources/interpreting-gpt-the-logit-lens]]）
- **早期確定（early exit）**の手がかり: 易しい入力では正解が早い層で安定 → 適応的早期終了による計算効率化の根拠
- 事実知識の層局在、多言語表現、安全性挙動（jailbreak 等）の分析に応用される
- 追加学習が一切不要（学習済みモデルがあればすぐ回せる）

## バリアント・派生

| 手法 | 概要 | 一次資料 |
|---|---|---|
| **Logit Lens（原典）** | 最終層 unembedding を中間層へそのまま適用 | [[wiki/sources/interpreting-gpt-the-logit-lens]] |
| **Tuned Lens** | 層ごとに学習可能なアフィン変換 `A_ℓ, b_ℓ` を挟んで最終層基底へ「翻訳」。`TunedLens_ℓ(h) = LayerNorm[A_ℓ h + b_ℓ] · W_U`。logit lens は `A=I, b=0` の特殊ケース。蒸留（KL 最小化）で学習し信頼性を系統的に改善 | [[wiki/sources/tuned-lens-eliciting-latent-predictions-from-transformers-with-the-tuned-lens]] |
| **LogitLens4LLMs** | 現代 LLM（Qwen-2.5 / Llama-3.1）向けの実装フレームワーク。component-specific hooks で4点（post-attention / 中間residual / MLP / block 出力）を捕捉、自動ヒートマップ生成 | [[wiki/sources/logitlens4llms-extending-logit-lens-analysis-to-modern-large-language-models]] |

関連系統として Patchscopes 等も「rich ecosystem」を構成する。

## 批判・限界

- **脆弱性（brittle）**: 層によっては解釈不能な分布になる。BLOOM 560M では原 logit lens が機能しない（[[wiki/sources/tuned-lens-eliciting-latent-predictions-from-transformers-with-the-tuned-lens]]）
- **representational drift**: 層ごとに residual stream の基底が異なり、最終層 unembedding をそのまま当てると基底がずれる → Tuned Lens の動機
- **高バイアス**: 周辺分布の KL で測ると多くの層で4〜5 bits のバイアス（Tuned Lens で大幅削減）
- **部分的な窓に過ぎない**: logit lens は活性化から情報を引き出す1手法であり、ここに現れない情報も存在しうる（原典の留保）
- **稀なトークン・コピー挙動が異質**: コピー対象の稀トークンは最終層付近でのみ上位に現れるなど、線形射影で素直に読めない計算経路がある

## 適用例（2026-10-11 追記）

- **ツール呼び出し判断の診断**: [[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]] は Qwen3-8B で、線形プローブが L1 で AUC>0.9 に達するのに対し、ロジットレンズの clean−corrupt ギャップが 1.0 を超えるのは L27、最終層 L35 のギャップは 7.093 と報告した。つまり「線形に読み出せる」ことと「出力側で因果的にコミットされる」ことは別で、後者はかなり後ろの層で起きる（早期分離と後期コミットの診断）。7 モデルでもロジットギャップが 1.0 を超える層は L14〜L27 だった。
- **実装上の落とし穴**: 同論文によれば、HuggingFace の hidden_states の最終要素はすでに最終ノルム後なので、診断側でもう一度 RMSNorm を掛けると最終層のギャップだけが見かけ上拡大する（7.093 に対し 14.030）。中間層では両方式が一致する。
- **CoT 検証器の特徴**: [[wiki/sources/certified-by-abstention-distribution-free-guarantees-for-chain-of-thought-verifiers-at-small-calibration-budgets]] は、推論ステップ末尾のトークンで復号した上位 20 トークン分布の軌跡（ステップ間の cosine 速度・曲率・経路長など）から 51 特徴を作る入力として logit lens と J-lens（Jacobian transport を加えた版）を使った。これらは人間が読める特徴だが、残差ストリームの線形 probe は confidence・J-lens よりカバレッジが大きい（幾何平均 1.8〜3.3 倍。logit lens 単独の比較値は確認していない）。可読性と実用性のトレードオフを示す一例。→ [[wiki/concepts/linear-probe]]
- 否定下の予測変化を調べた [[wiki/sources/how-do-llms-change-predictions-under-negation]] は本ページを関連概念として挙げるが、ロジットレンズによる具体的な測定値は source ページからは確認できなかった。

## Connections

- [[wiki/sources/interpreting-gpt-the-logit-lens]] --- 原典（nostalgebraist 2020）
- [[wiki/sources/tuned-lens-eliciting-latent-predictions-from-transformers-with-the-tuned-lens]] --- 学習済み改良版（Belrose et al. 2023）
- [[wiki/sources/logitlens4llms-extending-logit-lens-analysis-to-modern-large-language-models]] --- 現代 LLM 向け実装（Wang 2025）
- [[wiki/concepts/residual-connections]] --- residual stream（logit lens の射影対象）
- [[wiki/concepts/residual-stream-scaling]] --- 層間の表現スケール／ドリフト
- [[wiki/concepts/softmax]] --- ロジット→確率分布
- [[wiki/concepts/transformer-gradient-flow]] --- residual 高速道路・Pre-Norm 安定性
- [[wiki/entities/heretic]] --- Activation Steering 等、別系統の interpretability/介入
- [[wiki/concepts/activation-patching]] --- logit lens で読み出した内容が因果的かを裏づける介入手法（KV キャッシュ移植で 12/53 位置が効果の 93% を回収）
- [[wiki/concepts/linear-probe]] --- 語彙空間を経由せず、訓練した線形予測器で読み出す対比的な手法
- [[wiki/concepts/contribution-graph]] — 同じ unembed 投影を寄与グラフのノード検査に使う実装（昇格/抑制はブロック前後の順位差で算出）
- [[wiki/sources/llm-transparency-tool-repo-analysis]] — `unembed(representation, normalize=...)` による実装の一次確認
- [[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]] — ロジットギャップ（L27）と線形プローブ（L1）の乖離による早期分離・後期コミットの診断
- [[wiki/sources/certified-by-abstention-distribution-free-guarantees-for-chain-of-thought-verifiers-at-small-calibration-budgets]] — logit lens / J-lens の軌跡特徴を検証シグナルに使う CoT 検証器
- [[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]] — logit lens 系の層別読み出しを重み差分へ拡張した J-lens / J++-lens（ΔWJ++ が 12 設定中 11 設定で目標を上位 10 位以内）
