---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/PreserveReward_Reliable_Consistency_Reward_Modeling_for_Image_Editing_via_Dual_Teacher_On_Policy_Self_Distillation.pdf
sidecar: raw/papers/PreserveReward_Reliable_Consistency_Reward_Modeling_for_Image_Editing_via_Dual_Teacher_On_Policy_Self_Distillation.md
tags: [paper, reward-model, image-editing, on-policy-self-distillation, vlm, alignment, grpo]
confidence: high
---

# PreserveReward: Reliable Consistency Reward Modeling for Image Editing via Dual-Teacher On-Policy Self-Distillation

## Citation

- **タイトル**: PreserveReward: Reliable Consistency Reward Modeling for Image Editing via Dual-Teacher On-Policy Self-Distillation
- **著者**: Xueheng Li, Yong Liu, Wen Xue, Shi-Yu Tian, Zhuofan Xia, Chengjun Xie, Yipeng Sun, Simiu Gu（所属は中国科学技術大学・華南理工大学・南京大学ほか。筆頭 2 名が equal contribution、Yipeng Sun が corresponding author）(p.1)
- **発表**: 2026-11 / venue 記載なし（arXiv プレプリント体裁）
- **arXiv**: 2611.34446
- **URL**: https://arxiv.org/abs/2611.34446
- **OCR 方式と補正**: PDF 全 10 ページをレイアウトモード OCR（GLM-OCR）で取得。要直読ページは 0 件のため OCR を正とした。図（Fig. 1〜5）は OCR 対象外で、図内の値は本ページに含めない（図ページ p.1, p.4, p.8 は主結果が図にしか無い箇所が無いため直読せず）。

## Summary

画像編集モデルが「編集してはいけない部分」まで変えてしまう問題に対し、編集前後の画像対と指示文から「非編集部分の保存度（consistency）」を 0〜25 の整数で採点する[[wiki/concepts/reward-model|報酬モデル]] PreserveReward を提案する。学習時だけ、対応領域のクロップ対（local teacher）とクロップ+全体画像（joint teacher）という 2 種類の特権視点を持つ教師を用意し、生徒が生成した推論軌跡の上で on-policy [[wiki/concepts/self-distillation|self-distillation]] を行う (p.2, p.4)。教師スコア分布は参照スコアの誤差予算 b=0.01 の下で最小 KL 射影により補正し、教師のどちらを使うかは Score-MSE 勾配との内積でバッチごとに選ぶ (p.5)。Qwen3.5-9B と Qwen3.8-27B を初期値に 12,231 サンプルで 1 epoch 学習し (p.6)、PreserveReward-27B は EditReward-Bench 84.70%・EditReward-Compass 84.60%・EBench-18K 80.73% の平均ペアワイズ精度で、比較した全モデル（GPT-6.1-Sol 82.70% を含む）を上回った (p.6, Table 1)。RL 後の編集器でも KRIS-Bench Overall が 3.67 から 4.07 に上がった (p.7, Table 2)。

## Key claims

### 何が新しいか（核心）

- 既存の編集用報酬モデル（EditReward・EditScore・FIRM など）は全体的な意味の一致を重視し、非編集対象の模様・質感・個体識別の手がかりといった微細な変化を見落とす、あるいは必要な編集と不要な変化を区別できない、というのが論文の問題設定である (p.2, p.3)。
- 中心的貢献は 3 点。(1) 参照スコアの誤差制約付きで教師スコア分布を補正する最小 KL 射影、(2) local / joint の 2 教師による self-distillation と、Score-MSE 勾配との整合で教師を選ぶ勾配ルーティング、(3) 推論時は指示文と全体画像対だけで動くこと（特権のクロップは学習時のみ）(p.2)。
- 視覚 OPSD（Vision-OPD・ViCuR・VCSD・OPD-V・EAD・V-Zero・Clue-OPSD）は理解タスク向けで、そのまま報酬モデルに適用すると教師スコアの偏りが伝播し、参照スコア教師信号と最適化が衝突する、という差分を主張する (p.3)。

### 手法

**タスクと表記** (p.3)
- 入力 x_i = (指示 u_i, 元画像 I_src, 編集後画像 I_edit)、参照保存度ターゲット y_i。学習データ D = {(x_i, y_i)} (p.3)。
- モデル π_θ はまず推論軌跡 r_i を生成し、その後に離散スコア空間 S = {0, …, 25} からスコアを出力する (p.3)。

**Score-MSE 損失** (p.3, 式 1〜2)
- 各スコア s の回答接尾辞 a_s の確率を、有効な全候補で正規化して生徒のスコア分布 p_θ(s | x_i, r_i) を得る（式 1）。
- L_score = (1/B) Σ_i Σ_s p_θ(s | x_i, r_i) · ((s − y_i)/25)^2（式 2）。期待スコアに対する二乗誤差とは異なり、分布全体の誤差に罰則を与えるため、数値評価を直接教師する、と説明される (p.3)。

**特権視覚条件づけ** (p.4, 式 3〜4)
- 元画像・編集後画像から、編集前後で同じ領域を覆うクロップ対の集合 G_i = {(C_src_{i,m}, C_edit_{i,m})}_{m=1..M_i} を作る。
- local teacher の条件: x^G = (u_i, G_i)。クロップのみで個体識別・質感・属性の微細な差を捉える。
- joint teacher の条件: x^F = (u_i, I_src, I_edit, G_i)。全体画像対も見て、物体数・空間関係・シーンレイアウトを評価し、意図した編集と意図しない変化を区別する。

**On-Policy Self-Distillation** (p.4, 式 5〜7)
- 生徒が元の入力 x_i から推論軌跡 r_i を生成する。両教師は独立に応答を生成せず、同一の軌跡 r_i を各自の視覚条件の下で評価する。
- 推論位置 t の生徒分布 P^S = P_θ(· | x_i, r_{i,<t})、教師分布 P^j = P_θ̄(· | x_i^j, r_{i,<t})（j ∈ {G, F}、θ̄ は教師側パラメータ。実験では EMA で更新される (p.6)）。
- プロセス蒸留損失 L_proc^j は、最終スコアを除く有効な推論位置 A_i で JSD を平均する。B+ は推論軌跡が空でないサンプルの集合。効率のため分布は生徒の top-K トークンと残余ビンで表現し、教師間で台を共有する (p.4)。

**スコア制約付き教師補正** (p.5, 式 8〜12)
- 教師 j の、生徒の推論 r_i を条件としたスコア分布 q_i^j(s) を式 8 で定義（Score-MSE と同様に正規化）。
- 正規化二乗誤差 d_i(s) = ((s − y_i)/25)^2、その期待値 E_i(q) = Σ q(s) d_i(s)。
- 補正は最小 KL 射影: q* = argmin_{q ∈ Δ_S} KL(q ‖ q_i^j) s.t. E_i(q) ≤ b（式 9）。b は期待スコア誤差の予算。
- ラグランジュ双対で解くと指数再重み付け q_λ(s) ∝ q(s) exp(−λ d_i(s)) になる（式 10〜11）。E_i(q) ≤ b なら λ* = 0。そうでなければ E_i(q_λ*) = b となる λ* を 1 次元探索で求める（∂E/∂λ = −Var[d] ≤ 0 より単調）。
- 補正済み分布をソフトターゲットとして、スコア蒸留損失 L_scoreKD^j = (ω_j / B) Σ m_i^j JSD(p_θ,i ‖ sg(q*)) を課す（式 12）。ω_j ≥ 0 は教師ごとの重み、m_i^j は補正が有効かの指示子、sg は勾配停止。

**勾配ガイド付き教師ルーティング** (p.5, 式 13〜19)
- 各教師の蒸留損失 L_dist^j = L_proc^j + α L_scoreKD^j（式 13）。α はプロセス蒸留とスコア蒸留の比。
- バッチごとに g_s = ∇θ L_score、g_j = ∇θ L_dist^j を同じ生徒パラメータ・固定された生徒軌跡で計算する（式 14）。
- 1 次近似で、教師 j を足したことによる Score 損失の追加変化は −η λ_dist ⟨g_s, g_j⟩（式 15）。推定改善量 R_j = λ_dist ⟨g_s, g_j⟩（式 16）。正なら整合、負なら最適化の衝突。コサイン類似度と違い向きと大きさの両方を反映する、と述べる。
- ハードルーティング（式 17）: R_G < 0 かつ R_F < 0 なら j* = ∅（そのバッチは蒸留を無効化）。それ以外は R_j が大きい教師を選び、同点は local teacher を優先する。
- 総損失 L_total = L_score + λ_dist Σ_j z_j L_dist^j、z_j = 𝟙[j = j*] は微分しないルーティング指示子（式 18）。更新勾配は j* = ∅ なら g_s、そうでなければ g_s + λ_dist g_j*（式 19）。Score-MSE は常に残り、各ステップで蒸留に寄与する教師は高々 1 つ (p.6)。

**推論時**: 指示文と全体画像対のみ。局所クロップは不要 (p.2)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 報酬モデルの初期値 | Qwen3.5-9B、Qwen3.8-27B | (p.6) |
| 学習フレームワーク | veRL、1 epoch | (p.6) |
| 最適化 | AdamW、学習率 2×10^-6、warm-up 10 step、global batch 96 prompts（1 prompt あたり 1 応答をサンプル） | (p.6) |
| 蒸留損失の重み | 0.25 | (p.6) |
| 教師 EMA の減衰 | 0.95 | (p.6) |
| スコア補正の誤差予算 b | 0.01 | (p.6) |
| 訓練データ | EditScore 由来 10,000 + EditHF-1M 由来 2,231 = 12,231 サンプル | (p.6) |
| クロップ構築 | Qwen3.8-27B が consistency に関わる対象を grounding しクロップ対を抽出。Qwen3.5-397B が grounding 品質を評価し不正確な局在をフィルタ | (p.6) |
| 下流 RL の方策モデル | QwenImage-2.1（学習済みの保存スコアを報酬に使用） | (p.6) |
| 下流 RL の設定 | Flow-Factory 上の GRPO、rank-64 LoRA、学習率 3×10^-4、指示ごとに 16 候補編集をサンプル | (p.6) |
| 報酬モデル評価ベンチマーク | EditReward-Bench と EditReward-Compass の consistency 部分集合、EBench-18K の high-level テストセット。EBench-18K は同一元画像・同一指示の編集について、人手の保存アノテーションからペアワイズ選好を作る | (p.6) |
| 編集器評価ベンチマーク | GEdit-Bench v1、GEditBench v2、KRIS-Bench（RL 前後を比較） | (p.7) |
| 報酬モデル評価指標 | 人手の保存スコア同士を比較して参照ペアを作り、選好された編集のスコアが高ければ正解。参照が同点の場合は絶対スコア差が 10^-5 未満なら正解 | (p.6, p.7) |
| 編集器評価指標 | GPT-6.1-Sol が元画像と、基準／RL 後の編集器出力を比較。GEdit v1/v2 は VIEScore 由来の over-editing スコア（0〜10、高いほど不要変化が少ない）、KRIS-Bench は single-image consistency スコア（1〜5） | (p.7) |
| 計算資源（GPU 種別・台数・時間） | 記載を確認できなかった | — |
| top-K、α、ω_j、λ_dist の個別値 | 本文に記載を確認できなかった（「distillation loss weight 0.25」がどの係数に当たるかも本文では明示されていない） | (p.6) |

比較対象ベースライン (p.6):
- オープンな汎用 VLM: Qwen3.5-9B / 35B-A3B / 397B-A17B、Qwen3.8-27B、Qwen3.8-Flash-Next、MiniMax-M3、GLM-5.3-Flash、Kimi-K3。
- プロプライエタリ: Gemini-3.1-Flash、Gemini-3.1-Pro、GPT-6-Sol、GPT-6.1-Sol。
- オープンな報酬モデル: EditScore-7B / 72B、FIRM-8B、RationalRewards-8B-Edit、UnifiedReward-2.0-9B。

### 主結果

**Table 1: 非編集部分の consistency に関するペアワイズ精度（%）** 太字・下線は論文中で最良・次点を示すが、OCR では書式が失われており、太字位置は判別できない。列は EditReward-Bench（Object / Appearance / Scene / Advanced / Avg.）、EditReward-Compass（General / Dynamic / Multi-image / Complex / Avg.）、EBench-18K。

| Model | Object | Appearance | Scene | Advanced | Avg. | General | Dynamic | Multi-image | Complex | Avg. | EBench-18K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Open-source Models** | | | | | | | | | | | |
| Qwen3.5-9B | 37.70 | 41.80 | 37.20 | 40.90 | 39.80 | 35.77 | 47.14 | 51.52 | 36.36 | 39.22 | 56.70 |
| Qwen3.5-35B-A3B | 38.10 | 40.50 | 62.80 | 45.40 | 44.90 | 49.63 | 60.00 | 51.51 | 60.60 | 52.67 | 61.80 |
| Qwen3.5-397B-A17B | 46.40 | 60.20 | 59.20 | 70.30 | 60.00 | 69.34 | 69.28 | 72.73 | 57.57 | 68.88 | 72.94 |
| Qwen3.8-27B | 60.80 | 55.40 | 60.80 | 63.00 | 59.80 | 59.12 | 63.57 | 39.39 | 39.39 | 58.02 | 70.40 |
| Qwen3.8-Flash-Next | 52.30 | 68.90 | 61.70 | 71.00 | 64.60 | 76.39 | 71.42 | 69.69 | 63.63 | 74.23 | 72.98 |
| MiniMax-M3 | 60.80 | 70.50 | 76.10 | 71.30 | 69.30 | 80.29 | 75.00 | 66.67 | 69.70 | 77.80 | 62.84 |
| GLM-5.3-Flash | 71.20 | 74.30 | 76.20 | 80.50 | 75.80 | 80.29 | 72.14 | 69.70 | 69.70 | 77.31 | 78.46 |
| Kimi-K3 | 73.30 | 73.80 | 81.10 | 80.70 | 76.90 | 77.37 | 72.14 | 72.73 | 72.73 | 75.69 | 78.05 |
| **Proprietary Models** | | | | | | | | | | | |
| Gemini-3.1-Flash | 37.30 | 50.60 | 68.20 | 61.60 | 53.60 | 61.55 | 62.14 | 54.54 | 54.54 | 60.94 | 62.95 |
| Gemini-3.1-Pro | 68.20 | 73.60 | 63.60 | 81.50 | 73.30 | 77.86 | 65.00 | 66.67 | 63.64 | 73.58 | 66.97 |
| GPT-6-Sol | 79.90 | 76.00 | 74.70 | 83.30 | 79.00 | 84.18 | 75.00 | 75.76 | 81.82 | 81.52 | 77.50 |
| GPT-6.1-Sol | 80.90 | 83.90 | 75.70 | 86.50 | 82.70 | 84.42 | 68.57 | 72.73 | 75.76 | 79.74 | 77.94 |
| **Open-source Reward Models** | | | | | | | | | | | |
| EditScore-7B | 58.50 | 61.20 | 73.50 | 50.30 | 59.10 | 52.80 | 57.86 | 42.42 | 48.48 | 53.16 | 64.37 |
| EditScore-72B | 52.40 | 62.30 | 69.50 | 54.10 | 58.60 | 57.91 | 65.00 | 33.33 | 57.58 | 58.18 | 64.16 |
| FIRM-8B | 46.20 | 47.40 | 57.70 | 63.50 | 53.70 | 55.23 | 50.00 | 51.51 | 33.33 | 52.13 | 57.67 |
| Rational Rewards-8B Edit | 57.10 | 68.60 | 66.00 | 68.10 | 65.40 | 60.82 | 67.14 | 42.42 | 57.57 | 61.10 | 59.58 |
| Unified Reward-2.0-9B | 52.20 | 66.20 | 68.30 | 52.20 | 59.00 | 55.23 | 55.00 | 45.45 | 51.51 | 54.45 | 66.76 |
| **Reward Models (Ours)** | | | | | | | | | | | |
| PreserveReward-9B | 78.30 | 81.40 | 79.50 | 82.00 | 80.60 | 79.80 | 80.00 | 72.73 | 69.69 | 78.93 | 76.61 |
| Δ vs. Qwen3.5-9B | +40.60 | +39.60 | +42.30 | +41.10 | +40.80 | +44.03 | +32.86 | +21.21 | +33.33 | +39.71 | +19.91 |
| PreserveReward-27B | 82.90 | 84.90 | 82.60 | 86.90 | 84.70 | 82.72 | 90.00 | 84.85 | 84.85 | 84.60 | 80.73 |
| Δ vs. Qwen3.8-27B | +22.10 | +29.50 | +21.80 | +23.90 | +24.90 | +23.60 | +26.43 | +45.46 | +45.46 | +26.58 | +10.33 |

（p.6, Table 1。Δ 行は全セルを再計算して一致を確認した。）

本文の読み (p.7):
- PreserveReward-27B は 3 ベンチマーク全てで平均精度が最高。EditReward-Compass と EBench-18K は分布外評価と位置づけられる。大きい汎用 VLM も上回る、と述べる (p.7)。
- PreserveReward-9B は 80.60% / 78.93% / 76.61% で、評価した全オープン報酬モデルを上回る (p.7)。
- 表を直接見ると 27B でも全列が最良ではない。例えば EditReward-Compass の General は GPT-6.1-Sol 84.42 と GPT-6-Sol 84.18 が 27B の 82.72 より高い。9B の EBench-18K（76.61）は GLM-5.3-Flash 78.46・Kimi-K3 78.05 より低い（いずれも p.6, Table 1 から読み取った比較で、論文本文の記述ではない）。

**Table 2: 各報酬モデルで RL した後の編集ベンチマーク結果（方策 Qwen-Image-2.1）** Base は RL なしの生成器。選択したサブカテゴリと Overall を報告。

| Reward Model | G1 Color Alteration | G1 Material Alteration | G1 Style Change | G1 Subject Removal | G1 Overall | G2 Character Reference | G2 Subject Addition | G2 Text Editing | G2 Overall | KRIS Count Change | KRIS Abstract Reasoning | KRIS Practical Knowledge | KRIS Science | KRIS Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 9.24 | 8.67 | 8.75 | 8.79 | 8.86 | 8.63 | 9.61 | 9.30 | 8.83 | 3.16 | 3.73 | 3.94 | 3.77 | 3.67 |
| EditScore-7B | 9.23 | 8.69 | 8.92 | 8.89 | 8.93 | 8.65 | 9.60 | 9.29 | 8.92 | 3.26 | 3.37 | 3.76 | 3.78 | 3.62 |
| EditScore-72B | 9.00 | 8.59 | 8.86 | 8.71 | 8.73 | 8.40 | 9.60 | 9.01 | 8.70 | 3.00 | 3.25 | 3.44 | 3.31 | 3.28 |
| FIRM-8B | 9.19 | 8.60 | 8.77 | 8.75 | 8.75 | 8.55 | 9.63 | 9.11 | 8.61 | 3.12 | 3.51 | 3.82 | 3.45 | 3.41 |
| RationalRewards-8B-Edit | 8.89 | 8.36 | 8.64 | 8.04 | 8.47 | 8.23 | 8.95 | 8.57 | 8.29 | 3.16 | 3.23 | 3.20 | 3.45 | 3.33 |
| UnifiedReward-2.0-9B | 9.04 | 8.44 | 8.82 | 7.45 | 8.57 | 7.88 | 8.53 | 8.53 | 8.21 | 3.50 | 3.92 | 4.02 | 3.90 | 3.85 |
| PreserveReward-9B | 9.28 | 8.85 | 8.88 | 8.97 | 8.95 | 8.73 | 9.64 | 9.40 | 8.94 | 3.64 | 4.01 | 4.10 | 3.98 | 3.86 |
| PreserveReward-27B | 9.39 | 8.83 | 8.98 | 8.96 | 8.99 | 8.80 | 9.83 | 9.41 | 9.02 | 3.90 | 4.15 | 4.20 | 4.16 | 4.07 |

（p.7, Table 2。列名の G1 = GEdit-Bench-v1、G2 = GEdit-Bench-v2、KRIS = KRIS-Bench の略記は本ページでの省略。）

本文の読み (p.7, p.8):
- PreserveReward-27B は 3 ベンチマーク全てで Qwen-Image-2.1 を改善し、GEdit-Bench-v1・v2 の Overall が最良（8.99・9.02）。KRIS-Bench の Overall は 3.67 から 4.07 に上がり、比較した報酬モデルのどれより高く、4 カテゴリ全てで一貫して向上した (p.7, p.8)。
- 本文は「human editing と subject replacement で顕著な改善」と述べるが、これらのカテゴリ列は Table 2 に掲載されていない (p.7)。
- 表からの読み取り（論文本文の記述ではない）: Base に対し Overall が下がる報酬モデルが複数ある（EditScore-72B は G1 8.86→8.73、G2 8.83→8.70、KRIS 3.67→3.28。RationalRewards-8B-Edit、FIRM-8B、UnifiedReward-2.0-9B の GEdit 系も低下）(p.7, Table 2)。KRIS Overall で UnifiedReward-2.0-9B は 3.85 で、PreserveReward-9B の 3.86 と 0.01 差 (p.7, Table 2)。

### Ablation・分析

**Table 3: EditReward-Bench のアブレーション（ペアワイズ精度 %）** Obj. = Object、App. = Appearance、Adv. = Advanced。

| Variant | Obj. | App. | Scene | Adv. | Avg. |
|---|---|---|---|---|---|
| Base | 37.70 | 41.80 | 37.20 | 40.90 | 39.80 |
| Score-MSE only | 54.30 | 75.90 | 64.80 | 69.70 | 67.30 |
| Local Teacher only | 64.00 | 72.50 | 78.20 | 75.70 | 72.40 |
| Joint Teacher only | 64.90 | 78.50 | 75.00 | 74.40 | 73.50 |
| w/o Dist. Calibration | 64.00 | 75.00 | 79.80 | 78.30 | 74.20 |
| w/o Gradient Routing | 67.10 | 78.40 | 79.30 | 78.20 | 75.90 |
| PreserveReward-9B | 78.30 | 81.40 | 79.50 | 82.00 | 80.60 |

（p.7, Table 3。）

本文の読み (p.8)と、表から計算した差分:
- Score-MSE だけで Base から大幅に改善（Avg. 39.80 → 67.30、+27.50）。どちらかの教師を足すとさらに上がる（Local 72.40 は +5.10、Joint 73.50 は +6.20、いずれも Score-MSE only 比）。
- local teacher は Scene（78.20 vs 75.00）と Advanced（75.70 vs 74.40）で、joint teacher は Appearance（78.50 vs 72.50）で優れる。論文はこれを局所詳細と全体文脈の補完性の証拠とする (p.8)。
- 両教師をルーティングなしで併用（w/o Gradient Routing）は 75.90 で、単独教師より上（+2.40 〜 +3.50）。論文本文は「補完性を支持」と述べる (p.8)。
- 分布補正を外す（w/o Dist. Calibration）と 74.20 に下がる（フルモデル 80.60 との差 −6.40）。勾配ルーティングを外すと 75.90（差 −4.70）で、Object（67.10 vs 78.30）と Advanced（78.20 vs 82.00）の落ち込みが目立つ。
- 補足（計算）: Avg. 列は 4 カテゴリの単純平均ではない（例: Base は単純平均 39.40 だが表の Avg. は 39.80、フルモデルは 80.30 に対し 80.60）。サンプル数による重み付けと推測されるが、論文に明記は無い。
- アブレーションは 9B のみで、27B では実施されていない。α・ω_j・b・EMA 減衰などの感度分析も確認できなかった。

**Fig. 3: 教師補正の動態**（図のみで数値は OCR 対象外）(p.8)
- (A) 補正前の期待スコア誤差、(B) 補正後の期待スコア誤差（予算 0.01）、(C) 補正が必要になった教師分布の割合、(D) 補正後と元の教師分布の間の KL。
- 本文の主張は、補正が両教師の期待スコア誤差を予め決めた予算内に一貫して収め、元の分布の保存も保っている、というもの (p.8)。具体的な値は図からのみで、本ページでは転記していない。

**Fig. 4: 勾配ルーティングの動態**（図のみ）(p.8)
- (A) 非対象コンテンツの局所的外観変化と全体的空間変化の例、(B) Score-loss 勾配と各教師の蒸留勾配のコサイン類似度、(C) 対応する勾配内積。
- 本文の主張: local teacher は局所的外観変化に、joint teacher は広いシーン文脈が要る場合に選ばれやすい。ルーティングが参照スコア目的と整合する教師を動的に選び、最適化の衝突を緩和する (p.8)。

**Fig. 5: RL 後の定性比較**（図のみ）(p.8)
- 他の報酬モデルに比べ、PreserveReward は編集指示を正確に実行しつつ非編集部分をよく保持し、意図しない視覚変化を減らす、と述べる (p.8)。

### 制約・限界・失敗ケース

- 論文に独立した Limitations 節は確認できなかった（結論 (p.8, p.9) は成果の要約のみ）。
- 本文から読み取れる前提・スコープ（論文の自己申告の限界ではなく、ページ作成者の読み取り）:
  - 訓練にクロップ抽出が必要で、その抽出を Qwen3.8-27B（grounding）と Qwen3.5-397B（品質フィルタ）という大型モデルに依存している (p.6)。
  - 訓練データは 12,231 サンプルと小規模で、EditScore と EditHF-1M 由来に限られる (p.6)。
  - 編集器の評価指標は GPT-6.1-Sol による判定で、人手評価ではない (p.7)。
  - 下流 RL は QwenImage-2.1 のみ、報酬モデルの評価は consistency（非編集部分の保存）に特化し、編集実行度の評価は対象外。
  - ルーティングは 1 バッチあたり高々 1 教師を選ぶハード選択で、ソフトな重み付けとの比較は確認できなかった (p.5)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| EditReward-Bench Avg. | 84.70% | PreserveReward-27B（GPT-6.1-Sol は 82.70%） | (p.6, Table 1) |
| EditReward-Compass Avg. | 84.60% | PreserveReward-27B（GPT-6-Sol は 81.52%） | (p.6, Table 1) |
| EBench-18K | 80.73% | PreserveReward-27B（GLM-5.3-Flash は 78.46%） | (p.6, Table 1) |
| EditReward-Bench Avg. | 80.60% | PreserveReward-9B（Qwen3.5-9B 比 +40.80） | (p.6, Table 1) |
| EditReward-Compass Avg. | 78.93% | PreserveReward-9B（Qwen3.5-9B 比 +39.71） | (p.6, Table 1) |
| EBench-18K | 76.61% | PreserveReward-9B（Qwen3.5-9B 比 +19.91） | (p.6, Table 1) |
| 27B の Qwen3.8-27B 比向上 | +24.90 / +26.58 / +10.33 | EditReward-Bench Avg. / Compass Avg. / EBench-18K | (p.6, Table 1) |
| KRIS-Bench Overall | 3.67 → 4.07 | Qwen-Image-2.1 を PreserveReward-27B で RL | (p.7, Table 2) |
| GEdit-Bench-v1 Overall | 8.86 → 8.99 | 同上 | (p.7, Table 2) |
| GEdit-Bench-v2 Overall | 8.83 → 9.02 | 同上 | (p.7, Table 2) |
| ablation: Score-MSE only | 67.30% | 9B、EditReward-Bench Avg. | (p.7, Table 3) |
| ablation: w/o Dist. Calibration | 74.20% | 同上 | (p.7, Table 3) |
| ablation: w/o Gradient Routing | 75.90% | 同上 | (p.7, Table 3) |
| 訓練サンプル数 | 12,231（EditScore 10,000 + EditHF-1M 2,231） | 学習データ | (p.6) |
| 学習率（報酬モデル / RL LoRA） | 2×10^-6 / 3×10^-4 | AdamW / GRPO rank-64 LoRA | (p.6) |
| 誤差予算 b | 0.01 | スコア補正 | (p.6, p.8) |
| 教師 EMA 減衰 | 0.95 | 蒸留 | (p.6) |

## 未収録数値と理由

check_coverage.py の実行結果を踏まえて以下を意図的に除外した。
- 参考文献の arXiv 番号・ページ番号・年号（p.9, p.10）: 研究内容でない書誌情報。
- 著者の所属番号・脚注記号・節番号・式番号・文献参照番号 [n]（p.1〜p.6）: 研究内容でない。
- 式中の添字・定数（(s − y_i)/25 の 25 は本文で言及済み、1/B など）: 数式として記述済み。
- Fig. 3・Fig. 4 の軸目盛り・曲線上の値（p.8）: 図は OCR 対象外で本文に具体値の記述が無い。主結果は表にあるため直読せず、図内の値は収録していない。

## What it changes in the wiki

- 報酬モデルの設計に関する知見: 局所視点と全体視点の特権教師を on-policy self-distillation に使う構成と、教師分布を参照ラベルの誤差予算で最小 KL 補正する手法。LLM-as-judge／生成報酬モデルの学習に対する具体的な ablation（補正 −6.40、ルーティング −4.70）を提供する。
- VLM 学習・[[wiki/concepts/alignment|アライメント]]の文脈: Qwen3.8-27B・Qwen3.5-9B を報酬モデルの基盤に使った事例。汎用 VLM（Qwen3.8-27B は consistency 評価で EditReward-Bench Avg. 59.80）が小規模な特化学習で 84.70 まで上がる点は、特化報酬モデル学習の効果を示す。
- 中華系モデルの比較データ: [[wiki/entities/qwen3-5|Qwen3.5]] / Qwen3.8 / MiniMax-M3 / GLM-5.3-Flash / Kimi-K3 の画像編集 consistency 判定精度（Table 1）が一次表として得られる。
- 勾配内積による蒸留信号のバッチ単位ゲーティング（PCGrad に近い発想）は、マルチ目的学習の最適化衝突対処の一例として整理できる。

## Connections

- 関連概念: [[wiki/concepts/on-policy-distillation]] / [[wiki/concepts/self-distillation]] / [[wiki/concepts/multi-teacher-distillation]] / [[wiki/concepts/generative-reward-model]] / [[wiki/concepts/image-editing]] / [[wiki/concepts/grpo]] / [[wiki/entities/kimi-k3]]

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]

> Full text: [[raw/papers/PreserveReward_Reliable_Consistency_Reward_Modeling_for_Image_Editing_via_Dual_Teacher_On_Policy_Self_Distillation]]
