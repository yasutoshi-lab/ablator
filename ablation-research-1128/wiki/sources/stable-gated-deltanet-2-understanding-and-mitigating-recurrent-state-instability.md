---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Stable_Gated_DeltaNet_2_Understanding_and_Mitigating_Recurrent_State_Instability.pdf
sidecar: raw/papers/Stable_Gated_DeltaNet_2_Understanding_and_Mitigating_Recurrent_State_Instability.md
tags: [paper, linear-attention, gated-deltanet, training-stability, long-context]
confidence: high
---

# Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability

## Citation

- **タイトル**: Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability
- **著者**: Xichong Zhang, Xixuan Hao, Zhichen Liu, Le Zhou（以上 equal contribution の表記は Hao・Liu・Zhou）, Zeyu Zhang, Boyu Chen, Mingfei Lu, Zehao Lin, Bo Tang, Yonggang Zhang（corresponding）, Linyun Liu（corresponding）, Feiyu Xiong, Jianlin Su, Zhiyu Li。所属は MemTensor・USTC・HKUST(GZ)・SUSTech・SJTU・HKUST・kexue.fm (p.1)
- **発表**: 2026-11 / arXiv プレプリント（本文中に venue の記載なし）
- **arXiv**: 2611.34051
- **URL**: https://arxiv.org/abs/2611.34051
- **取得・補正**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 で領域検出 → 領域別 OCR、表は HTML 表）。要直読の p.5・p.11・p.17 を PDF 原本のページ画像と pdftotext の突き合わせで確認し、OCR の値との差異はなかった（Table 1・Table 4・Figure 4 の数値・本文中の 3.157×10^36 / 1.135 / 89.58% を照合）。Table 2・Table 3（p.9–p.10）は OCR の表の全数値が pdftotext に存在することを機械照合し、太字・下線の位置はページ画像から転記した（OCR は書式を保持しない）。

## Summary

- Gated DeltaNet-2（GDN-2）は erase gate と write gate をチャネル単位で独立させた線形アテンションだが、64K 文脈の事前学習・後学習で loss が NaN になる学習失敗が起きる。事前学習 8 本中 3 本・後学習 8 本中 4 本が失敗した (p.4, Table 1)。
- 原因は、erase が「読み出しは b⊙k、書き換えは k」という非対称な向きで行われ、erase 演算子が非正規行列（shear 成分 γ を持つ）になること。スペクトルノルムが 1 を超え、トークンをまたいで利得が累積し、書き込みが止まっても状態が指数的に増える (p.4, Theorem 3.1, Corollary 3.2)。
- 提案する Stable GDN-2 は erase gate を平方根で両側の key に振り分ける対称 erase と、decay で振幅を調整する residual write を組み合わせ、状態ノルムに O(√T) の上界（‖S_T‖_F ≤ √(3T/2)·V）を与える。chunkwise 並列計算の構造は保たれる (p.6–p.8, Proposition 4.2)。
- 1.6B 級モデル（recurrent 約 1.60B / hybrid 約 1.55B）を 82.78B トークンの 64K 文脈で事前学習した比較では、Recurrent 設定の RULER 128K 平均が GDN-2 の 4.82 から 11.62（+6.80）、Hybrid 設定の 9 タスク平均精度が 49.91 から 50.53（+0.62）に改善した (p.8–p.10, Table 2, Table 3)。一方、Recurrent 設定の WikiText PPL は KDA が優り、Hybrid 設定では GDN-2 などよりわずかに悪い (p.9, Table 2)。

## Key claims

### 何が新しいか（核心）

- **不安定性の原因の特定**: GDN-2 の学習失敗を、erase の読み出し方向（b⊙k）と修正方向（k）の非対称性に帰着させた。論文は GDN-2 の学習不安定性を実証的に示し原因を非対称 erase に求めた最初の研究だと主張している（著者の主張。p.2）。
- **理論**: 単一 erase のスペクトルノルムの閉形式（Theorem 3.1）と、有限の書き込み 1 回のあと書き込みなしで ‖S_t‖_F → ∞ となる構成例（Corollary 3.2）を示した (p.4, p.15–p.16)。GDN・KDA ではスカラー erase gate により a = βk, γ = 0 となり非拡大であるのに対し、GDN-2 は γ > 0 で拡大方向を持つ (p.4)。
- **安定化手法 Stable GDN-2**: ①対称 erase（√b⊙k を読み出し・修正・書き込みに共用）、②decay 調整つき residual write（√(1−d²)⊙(k−u)）。①だけでは b→0 のチャネルで erase と書き込みが同時に消えるため、②で書き込みの柔軟性を補う (p.5–p.6)。
- **既存の安定化策との差**: D-Clip（decay を 1/‖A_t‖₂ で頭打ち）と β-Guard（erase gate のチャネル間偏差を縮小）はどちらも GDN-2 の write 項を保つのに対し、Stable GDN-2 は erase の構造そのものを対称化し write も再設計する (p.8)。

### 手法

**記法と前提 (p.2–p.3)**: 単一ヘッドで q_t, k_t ∈ R^{d_k}, v_t ∈ R^{d_v}, 状態 S_t ∈ R^{d_k×d_v}。key は ℓ2 正規化 ‖k_t‖₂ = 1。

| モデル | 状態更新 | 備考 |
|---|---|---|
| 線形アテンション (Eq. 1) | S_t = S_{t−1} + k_t v_tᵀ, o_t = S_tᵀ q_t | 加算のみ。既存内容は修正しない |
| DeltaNet (Eq. 2) | S_t = (I − β_t k_t k_tᵀ) S_{t−1} + β_t k_t v_tᵀ | スカラー gate β_t ∈ [0,1]。erase と write が同じ gate |
| Gated DeltaNet (Eq. 3) | S_t = (I − β_t k_t k_tᵀ) D_t S_{t−1} + β_t k_t v_tᵀ | D_t = d_t I, d_t ∈ (0,1]。D_t = I で DeltaNet |
| KDA | 同 Eq. 3 で D_t = Diag(d_t), d_t ∈ (0,1]^{d_k} | チャネル単位 decay。erase・write は同じスカラー gate |
| GDN-2 (Eq. 4) | S_t = [I − k_t (b_t⊙k_t)ᵀ] D_t S_{t−1} + k_t (w_t⊙v_t)ᵀ | b_t ∈ (0,1)^{d_k}（erase gate）, w_t ∈ (0,1)^{d_v}（write gate）。b_t = β_t 1, w_t = β_t 1 で KDA、さらに D_t = d_t I で GDN に帰着 |

GDN-2 は学習時に chunk 長 C の chunkwise 並列計算で同じ再帰を評価する (p.3)。

**GDN-2 の erase 演算子の幾何 (p.3–p.4)**: a = b⊙k, A = I − k aᵀ とおく。‖k‖₂ = 1 で e_∥ = k を取り、a = μ e_∥ + γ e_⊥（μ = kᵀa, γ = ‖a − μk‖₂）と分解すると、A は部分空間 span{e_∥, e_⊥} 上で 2×2 行列 T = [[1−μ, −γ],[0, 1]] として働き、直交補空間では恒等写像になる。μ は key 方向の減衰、γ は shear（直交成分が保たれたまま key 方向に成分を付け足す）を表す。μ = Σ b_i k_i² ∈ [0,1] (p.15, Eq. 25)。

- **Theorem 3.1（単一ステップの増幅）**: d_k ≥ 2, ‖k‖₂ = 1, b ∈ [0,1]^{d_k} のとき ‖A‖₂ = (√(μ²+γ²) + √((2−μ)²+γ²)) / 2。‖A‖₂ = 1 と γ = 0（a と k が平行）は同値で、それ以外は ‖A‖₂ > 1 (p.4, Eq. 7)。
- 最大エネルギー増幅率 sup E(AS)/E(S) = ‖A‖₂²（E(S) = ‖S‖_F²）。単一列状態 S_t = e_⊥ では AS_t = e_⊥ − γ e_∥, E(AS_t) = 1 + γ² > 1 (p.4, Eq. 8; p.15, Eq. 30)。γ > 0 のとき A は非正規（TᵀT − TTᵀ ≠ 0, Eq. 29）。
- 完全な遷移 M = AD でも、スカラー decay D = dI, 1/‖A‖₂ < d < 1 なら ‖M‖₂ = d‖A‖₂ > 1 (p.4)。
- 書き込みが token s で止まると S_t = Φ_{t:s+1} S_s, Φ_{t:s+1} = M_t⋯M_{s+1}（Eq. 9）。ある遷移の増幅出力方向が次の遷移の拡大入力方向と揃うと利得が累積する (p.4)。
- **Corollary 3.2（書き込みなしの無限成長）**: 正規化 key と、(0,1) の erase・write・decay gate で、S_0 = 0 から最初の token に有限の書き込みをしただけで lim ‖S_t‖_F = ∞ となる例が存在する (p.4)。
- **証明の構成例 (p.15–p.16, Appendix A.2)**: 2 つの key 座標・1 つの状態列で、D_t = d I, d = 0.99。k_a = (2,1)ᵀ/√5, b_a = (1,4)ᵀ/5, k_b = (1,2)ᵀ/√5, b_b = (4,1)ᵀ/5。A_a = (1/25)[[21, −8],[−2, 21]], A_b = A_aᵀ。M_a = dA_a, M_b = dA_b = M_aᵀ。μ = 8/25, γ = 6/25 で λ = d²(19+6√2)/25 ≈ 1.077533 > 1。初期書き込みは S_1 = (7, −(1+5√2))ᵀ / √(100+10√2)（‖S_1‖₂ = 1; k_1 = S_1, b_1 = (1/2,1/2)ᵀ, w_1 = 1/2, v_1 = 2 で実現）。以降は w_t = 1/2, v_t = 0 とし M_a, M_b を交互に適用すると M_b M_a = (d²/125)[[89, −42],[−42, 101]], M_b M_a S_1 = λ S_1 となり、‖S_t‖₂ = λ^{(t−1)/2}, E(S_t) = λ^{t−1} → ∞（Eq. 39）。高次元には他の key 要素を 0、他の erase・write gate を 1/2 として埋め込む（Eq. 40）。

**Stable GDN-2 (p.5–p.6)**:

1. 対称 erase: u_t = √b_t ⊙ k_t とし、A_t^sym = I − u_t u_tᵀ（Eq. 11）。対角の減衰は GDN-2 と同じ (A^sym)_ii = (A)_ii = 1 − b_{t,i} k_{t,i}²。読み出し・修正・書き込みすべてに u_t を使うと、delta 更新は S_t = D_t S_{t−1} + u_t [z_t − (D_t S_{t−1})ᵀ u_t]ᵀ（Eq. 12, z_t = w_t⊙v_t）。
2. 課題: b_{t,i} → 0 のチャネルでは erase と基本の書き込みが同時に消え、書き込みが抑えられる。
3. residual write: k_t − u_t 方向に、decay で振幅を調整した r_t = √(1 − d_t²) ⊙ (k_t − u_t)（Eq. 13）を加える。decay は状態エネルギーの d²_{t,i} を保持するので、補数の平方根でスケールする。d → 1 のチャネルでは residual が消え、decay が強いほど追加書き込みが大きい。
4. 完全な更新: S_t = A_t^sym D_t S_{t−1} + (u_t + r_t) z_tᵀ（Eq. 14）。
5. パラメータ化は GDN-2 を踏襲: erase gate b_t と write gate w_t は別々の sigmoid 射影、decay は同じ指数パラメータ化で rate は softplus 制約。q, k は元通り ℓ2 正規化し、u_t, r_t には gate 依存の大きさをそのまま残す（追加の正規化なし）(p.6)。

**安定性の保証 (p.6–p.7, Appendix C)**:

- **Proposition 4.1（書き込みなしの非拡大）**: ‖A_t^sym‖₂ ≤ 1 かつ ‖M_t‖₂ ≤ ‖d_t‖_∞ ≤ 1（Eq. 15）。書き込みが 0 なら ‖S_t‖_F ≤ ‖d_t‖_∞ ‖S_{t−1}‖_F ≤ ‖S_{t−1}‖_F。証明は ‖u_t‖₂² = Σ b_{t,i} k_{t,i}² ≤ ‖k_t‖₂² ≤ 1 から 0 ⪯ A^sym ⪯ I を導く。書き込みが s で止まれば全 t > s で ‖S_t‖_F ≤ ‖S_s‖_F。
- 書き込みが続く場合の粗い上界: ‖S_T‖_F ≤ ‖S_0‖_F + Σ ‖k_t z_tᵀ‖_F（Eq. 16、Linear Transformer の加算蓄積と同じ形）。S_0 = 0, ‖v_t‖₂ ≤ V なら ‖S_T‖_F ≤ TV。根拠は (u_t + r_t)_i = [√b_{t,i} + √(1−d²_{t,i})(1 − √b_{t,i})] k_{t,i} の括弧が [0,1] に入ること (p.17, Eq. 41–42)。
- **Proposition 4.2（O(√T) 上界）**: S_0 = 0, ‖v_t‖₂ ≤ V なら全 T ≥ 1 で ‖S_T‖_F ≤ √(3T/2) · V（Eq. 17）。decay factor が一様に 1 未満であることを要しない。証明 (p.18, Appendix C.2) は、f = k − u, C = (I − D²)^{1/2}, ν = ‖u‖₂² として r = Cf を置き、I − MMᵀ = LLᵀ（L = [√(2−ν) u, A^sym C]）と u + r = Lξ の分解から ‖ξ‖₂² ≤ 3/2 を示し、[M, √(2/3)(u+r)] の作用素ノルムが 1 以下であることから ‖S_t‖_F² ≤ ‖S_{t−1}‖_F² + (3/2)‖z_t‖₂² を得て和を取る。
- **decay 調整の役割 (p.18, Appendix C.3)**: √(1−d²) を外すと遷移は変わらず非拡大のままだが、総書き込みが k_t z_tᵀ になり、gate 値によらない定数の O(√T) 上界は成り立たない。反例として k = 1, b = ε², d = 1 − ε², z = 1（w = 1/2, v = 2 で実現）, S_0 = 0 を取ると S_t = m S_{t−1} + 1, m = (1−ε²)² < 1。T ≥ 4, ε = 1/T で m^{T−1} ≥ 1/2 となり S_T ≥ T/2 で V = 2 のまま O(√T) を破る。成長の原因は弱い decay 下の書き込み累積であり、遷移積による増幅ではない。
- **一様な強 decay のもとでの上界 (p.18, Appendix C.4)**: ‖d_t‖_∞ ≤ ρ < 1 かつ ‖v_t‖₂ ≤ V なら ‖S_T‖_F ≤ ρ^T ‖S_0‖_F + V(1−ρ^T)/(1−ρ) ≤ ‖S_0‖_F + V/(1−ρ)（Eq. 53）で、系列長に依存しない。

**chunkwise 並列学習 (p.7–p.8)**: 遷移は対角＋低ランク（DPLR）のままで、residual 経路は入力のみで決まる追加の書き込みになる。修正ベクトル δ_t = z_t − (D_t S_{t−1})ᵀ u_t を置くと S_t = D_t S_{t−1} + u_t δ_tᵀ + r_t z_tᵀ（Eq. 18）。残差書き込みは補正方程式の右辺の既知項として入り、チャンク内の補正は単位下三角系になる。

- チャンク長 C、チャンク内の添字 i = 1..C、初期状態 S_in。d_i = exp(g_i)、累積 decay γ_i = exp(Σ_{j≤i} g_j), γ_0 = 1（要素ごとの指数）。Δ, Z ∈ R^{C×d_v} は δ_iᵀ, z_iᵀ を行にもつ。
- decay 重み付き因子: E_{i,:} = (γ_i ⊙ u_i)ᵀ, Ū_{i,:} = (u_i ⊘ γ_i)ᵀ, R̄_{i,:} = (r_i ⊘ γ_i)ᵀ（Eq. 19）。因果相互作用 L = tril(E Ūᵀ, −1), J = tril(E R̄ᵀ, −1)（Eq. 20）。
- 補正方程式: (I_C + L) Δ = (I_C − J) Z − E S_in（Eq. 21）。JZ は入力だけで決まるため、入ってくる状態と独立に前計算して同じ三角解法に組み込める。
- WY 補助量: (I_C + L)[𝒲 𝒰] = [E, (I_C − J) Z]。両者はチャンク入力のみに依存しチャンク間で独立に計算でき、Δ = 𝒰 − 𝒲 S_in（Eq. 22）。
- 出力: U_tail = Ū Diag(γ_C), R_tail = R̄ Diag(γ_C), (Q_γ)_{i,:} = (γ_i ⊙ q_i)ᵀ, P_u = tril(Q_γ Ūᵀ), P_r = tril(Q_γ R̄ᵀ)（Eq. 23。マスクは対角を含む。各出力が現在の更新後の状態を読むため）。S_out = Diag(γ_C) S_in + U_tailᵀ Δ + R_tailᵀ Z, O = Q_γ S_in + P_u Δ + P_r Z（Eq. 24）。
- 効果: 追加の行列積が補正・状態・出力の計算に入るが、C×C の三角系の大きさは変わらず、固定のチャンク長・ヘッド次元で系列長に対し線形の計算量を保つ (p.8)。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 事前学習データ | ProLong（Gao et al., 2025）の 64K 版と 512K 版を結合し、TinyLlama の tokenizer で再トークン化して 64K token の均一長に再パック。約 82.78B token、非 padding の全 token で次 token 予測 | p.8 |
| 状態の扱い | 学習サンプル境界で recurrent state をリセットし、パック内の文書間では継続して伝播 | p.8 |
| アーキテクチャ（共通） | 20 層。hidden size 2,304、FFN 中間次元 6,208。線形アテンション層は 16 ヘッド、key・value は 128 次元 | p.8 |
| Recurrent モデル | 線形アテンション層のみ。GDN-2 と Stable GDN-2 のパラメータ数は同数で約 1.60B（付録では Pure Linear 約 1.595B） | p.8, p.16 |
| Hybrid モデル | 線形アテンション 3 層＋フルアテンション 1 層を 5 回繰り返す。フルアテンションは因果文脈全体。約 1.55B（付録では約 1.554B） | p.8, p.16 |
| 学習 | ランダム初期化・1 epoch。39,473 optimizer step、global batch 32 系列（1 step あたり約 2.10M token 位置） | p.8 |
| オプティマイザ | AdamW, β1 = 0.9, β2 = 0.95, weight decay 0.1, 勾配クリップ 1.0。学習率は 500 step の線形 warmup 後に 3×10^-4 で一定 | p.8 |
| 精度・計算資源 | BF16 混合精度＋full activation recomputation。1 run あたり NVIDIA H800 × 16 | p.8 |
| シード（主比較） | 初期化 seed 42、データ順 seed 2026。最終 checkpoint（step 39,473）で評価 | p.8 |
| ベースライン | GDN-2（Hatamizadeh et al., 2026）、KDA（Team et al., 2025）、D-Clip（Su, 2026。各 decay を 1/‖A_t‖₂ で頭打ちにして遷移全体を非拡大にする）、β-Guard（Hatamizadeh, 2026。非拡大の十分条件を満たすよう erase gate の key 重み付き平均からのチャネル間偏差を必要時に縮小し、平均と元の decay を保つ）。D-Clip・β-Guard はどちらも GDN-2 の write 項を保持 | p.8 |
| 評価（常識推論） | ゼロショット 9 タスク: PIQA, HellaSwag, WinoGrande, ARC-C, ARC-E, OpenBookQA, SocialIQA, BoolQ, LAMBADA。PIQA・HellaSwag・ARC-C・ARC-E・OpenBookQA は正規化精度、他は精度 | p.8 |
| 評価（言語モデリング） | WikiText PPL（8K・16K・32K・64K 窓）と LAMBADA PPL | p.8 |
| 評価（長文脈検索） | RULER の 11 タスク種別（S1 = niah_single_1, S2 = niah_single_2, S3 = niah_single_3, MK1 = niah_multikey_1, MQ, MV, CWE, FWE, QA-H = HotpotQA, QA-S = SQuAD, VT）を 32K・64K・128K で評価 | p.8 |

**学習失敗の調査用設定（Section 3.2・Appendix B.1, p.4, p.16）**:

- アーキテクチャ・tokenizer・事前学習データ・共通の最適化設定は上記に従う。Pure Linear は全 20 層が GDN-2（約 1.595B）、Hybrid は GDN-2 3 層＋フルアテンション 1 層の繰り返し（約 1.554B）。最大パック長は 65,536 token。
- 後学習は nvidia/ChatQA2-Long-SFT-data（Xu et al., 2025）の公式 train split を使い、loss は回答と EOS の target のみに適用。65,536 token に収まる完全な QA 例 143,367 件を残し（超過例は切り詰めず除外）、非 padding 入力約 2.170B token・教師 target 約 79.987M token。各 QA 例はパック内の独立セグメントで、位置・recurrent state・畳み込み状態を境界でリセットする。Hybrid のフルアテンションも同一セグメント内に制限される。したがって 64K のパック上限は、別々の QA 例をまたぐ連続した状態伝播を意味しない。
- 後学習の条件は 2 種類: ランダム初期化からの単独後学習と、事前学習の最終重みからの後学習（optimizer・学習率スケジュール・乱数状態・step カウンタをリセット）。どちらも 1 epoch、global batch 16 パック、2,331 optimizer update。学習率は 100 update で 3×10^-4 まで warmup して一定、最後の 233 update で 3×10^-5 まで線形減衰。その他の最適化設定は 5.1 に従う。
- シードは 2×2 設計: データ順 seed {2026, 2027} × 初期化・学習 seed {42, 43}。Seed 1–4 はそれぞれ (2026, 42), (2026, 43), (2027, 42), (2027, 43)。パック seed は 3407 に固定で、データ seed を変えるとパックの順序だけが変わる。失敗した事前学習は後続の後学習を起動しない。このため Table 1 の最右列は Pure Linear 3 段・Hybrid 2 段になる。
- 失敗の定義は loss が NaN になり学習を継続できないこと。Table 1 は seed 構成・学習段階ごとに 1 本の指定軌跡を採る。Hybrid の Seed 2 の単独後学習は、最初の軌跡は 2,331 update を完走したが、同じ seed で初期化し直した再実行は update 471 で失敗した。表は後者を指定軌跡とし、後学習の失敗は Hybrid で 3/4 になる（先の完走は追加軌跡として開示）。他の再実行・失敗リプレイは seed 構成を増やさず、インフラ中断後の再開は同じ軌跡の継続として数える。指定された実行は完了 14 段・数値失敗 7 件・未起動の後学習 3 段（p.16）。

### 主結果

#### 学習失敗の実測（Section 3.2）

事前学習・後学習・事前学習後の後学習を、Pure Linear と Hybrid の 2 つのアーキテクチャ・4 通りのデータ／初期化 seed で GDN-2 について試した。8 本中 3 本の事前学習と 8 本中 4 本の後学習が失敗し、事前学習が成功した後の 5 本の後学習はすべて完走した (p.4)。

| アーキテクチャ | Pretraining | Post-training | Pretraining → Post-training |
|---|---|---|---|
| GDN-2 / Recurrent Model | 1/4 | 1/4 | 0/3 |
| GDN-2 / Hybrid Model | 2/4 | 3/4 | 0/2 |

（p.5, Table 1。各セルは失敗数／評価した段数。OCR の HTML 表を PDF 原本のページ画像で照合済み）

Pure Linear Seed 4 の事前学習失敗（update 2,058）のリプレイ (p.4–p.5, p.16–p.17):

- 失敗直前の最後の有限 checkpoint（update 2,057 後）から、トリガーとなった 65,536 token の入力（パックデータセットの sample 1,025,853）でリプレイ。診断対象は layer 4・head 5（どちらも 0 始まり）。GDN・KDA は同じ step の checkpoint・同じ入力・対応する層とヘッドで再生し、各モデルが自身の key・gate・decay を出す (p.16)。
- GDN-2 は step 2,058 で失敗した。リプレイでは GDN-2 の状態ノルムが持続的に増え、token 52,736 で最初の非有限値が観測され、以降 logits と loss に伝わった。GDN・KDA の対応するリプレイでは同様の増加は起きなかった (p.5, Figure 2(a)(b))。観測は 64 token 間隔のサンプリングで、overflow の印はこの観測位置であり Frobenius ノルムへの閾値ではない (p.17)。
- 伝播の切り分け (Figure 2(c))：最初の 64 token の更新だけ残し、以降の書き込み項を 0 にして key・gate・decay は固定のまま（Eq. 9 で s = 64）。GDN と KDA は書き込み停止後に減衰し、GDN-2 は増加し続けた。これが実系列上で Corollary 3.2 の機構を示す。オフライン診断は FP64 演算・状態の再スケーリング・対数スケールの別積算でノルムを追跡し、overflow のタイミングは Figure 2(b) の素のリプレイから取る (p.17)。
- 実効ランク effective rank(S_t) = ‖S_t‖_F²/‖S_t‖₂²（stable rank とも呼ばれ、Nazari & Rusch (2026) に倣う）は、GDN-2 では急速に 1 付近に落ちてそのまま留まる。状態エネルギーが 1 つの支配的方向に集中し、表現次元の利用が劣化している (p.5, Figure 2(d))。Figure 2(d) の評価は有限な状態のリプレイ上で、特異値計算の前にスカラー正規化を行う（比はこの正規化に不変）(p.17)。
- 精度の扱い: 学習は BF16 混合精度で、recurrent state の累積は主に FP32、チャンク間で保存する状態は BF16 (p.17)。
- 遷移ノルム (Figure 5, p.17): GDN・KDA・GDN-2 の完全な遷移 M_t（erase と decay を含む）の ‖M_t‖₂ を同じ入力系列・選択した層とヘッドで、各モデル 65,536 遷移ぶん測定した。この系列・ヘッドの GDN-2 では最大が 1.135、遷移の 89.58% でノルムが 1 を超える。個々の遷移の拡大方向を示すもので、累積した増幅は Figure 2(c) の軌跡が示す。

完走した run でも極端な状態値が出る (p.5, p.17, Table 4): Pure Linear の Seed 2 は事前学習を完走するが、学習中に記録された最大の絶対状態値は 3.157×10^36 に達した。FP32 の最大値は約 3.403×10^38 で、この値はその範囲内にあるため loss が NaN になるとは限らない。loss NaN がないことは、状態の大きさが学習全体で制御されていることを意味しない（loss の推移にほとんど前兆が出ないため、loss ベースの監視には限界がある、と論文は述べる。p.2）。

| モデル | Seed | Pretraining | Post-training | Pretraining → Post-training |
|---|---|---|---|---|
| Pure Linear | 1 | 4.383×10^5 | 1.016×10^6 | 7.559×10^11 |
| Pure Linear | 2 | 3.157×10^36 | X | 5.504×10^3 |
| Pure Linear | 3 | 1.660×10^20 | 8.048×10^14 | 1.464×10^5 |
| Pure Linear | 4 | X | 1.047×10^11 | — |
| Hybrid | 1 | 9.408×10^3 | X | 4.940×10^2 |
| Hybrid | 2 | X | X | — |
| Hybrid | 3 | X | 3.707×10^5 | — |
| Hybrid | 4 | 3.264×10^11 | X | 1.590×10^2 |

（p.17, Table 4。各セルは完走した学習軌跡で記録された最大の有限な絶対 recurrent state 値（有効数字 4 桁）。X は loss NaN で終了、— は未起動の段。最大値は利用可能な監視記録から取っており、上記の詳細リプレイとは別に報告される。OCR の HTML 表を PDF 原本のページ画像・pdftotext と照合済み）

#### 下流タスク・言語モデリング（Table 2）

太字は各設定内の最良、下線は次点（PDF 原本のページ画像から転記）。Average は 9 タスク精度の平均（LAMBADA は精度）。WikiText PPL は 8K〜64K 窓。LAMBADA PPL は右端の列。

| Setting | Method | Average | PIQA | HellaSwag | WinoGrande | ARC-C | ARC-E | OpenBookQA | SocialIQA | BoolQ | LAMBADA | 8K | 16K | 32K | 64K | LAMBADA PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Recurrent | GDN-2 | **50.39** | 71.27 | <u>52.21</u> | 56.35 | <u>30.29</u> | 54.42 | <u>35.20</u> | 40.12 | <u>58.04</u> | **55.56** | 7.849 | 7.838 | 7.825 | 7.804 | **7.856** |
| Recurrent | D-Clip | <u>49.10</u> | 70.67 | 51.65 | 55.96 | 28.41 | 53.11 | 34.60 | **41.76** | 51.99 | <u>53.72</u> | 7.889 | 7.877 | 7.873 | 7.871 | <u>8.691</u> |
| Recurrent | β-Guard | 48.89 | 70.29 | 51.46 | **57.46** | 29.69 | <u>55.05</u> | 32.80 | <u>41.15</u> | 50.89 | 51.25 | 7.858 | 7.835 | 7.820 | 7.806 | 9.543 |
| Recurrent | KDA | 49.02 | **71.60** | **52.95** | <u>56.99</u> | **31.31** | 53.70 | **37.00** | 40.53 | 44.13 | 53.00 | **7.697** | **7.695** | **7.688** | **7.677** | 9.250 |
| Recurrent | Ours | **50.39** | <u>71.44</u> | 51.57 | 54.93 | 30.20 | **58.71** | 34.80 | 39.87 | **59.69** | 52.28 | <u>7.801</u> | <u>7.788</u> | <u>7.776</u> | <u>7.759</u> | 9.333 |
| Hybrid | GDN-2 | 49.91 | 70.95 | 52.05 | **56.91** | 28.67 | 53.75 | <u>34.80</u> | <u>41.56</u> | 56.91 | 53.64 | 7.546 | **7.507** | **7.495** | **7.493** | 9.001 |
| Hybrid | D-Clip | 50.29 | **72.09** | <u>52.50</u> | 55.96 | **31.31** | **56.27** | **35.00** | 41.10 | 54.07 | 54.30 | **7.542** | 7.515 | 7.518 | 7.519 | <u>8.277</u> |
| Hybrid | β-Guard | 49.68 | 71.00 | 51.76 | 54.46 | 30.29 | 52.31 | 32.60 | 41.45 | <u>57.83</u> | 55.42 | 7.601 | 7.572 | 7.562 | 7.561 | **8.153** |
| Hybrid | KDA | <u>50.36</u> | <u>71.65</u> | **52.59** | <u>56.43</u> | <u>30.63</u> | 55.64 | 34.00 | 41.20 | 55.38 | **55.75** | <u>7.544</u> | <u>7.510</u> | <u>7.504</u> | <u>7.504</u> | 8.399 |
| Hybrid | Ours | **50.53** | 70.73 | 52.29 | 54.06 | 29.78 | <u>56.23</u> | **35.00** | **41.66** | **59.42** | <u>55.64</u> | 7.594 | 7.564 | 7.557 | 7.558 | 8.586 |

（p.9, Table 2。表中の Average は論文掲載値。9 タスクの平均を再計算すると Recurrent GDN-2 が 50.38（掲載 50.39）、Hybrid GDN-2 が 49.92（掲載 49.91）と最後の桁だけ丸めの差があり、他の行は一致した）

本文の記述 (p.8–p.9):

- Recurrent 設定: Stable GDN-2（表中 Ours）の平均精度 50.39% は GDN-2 と同じで、D-Clip・β-Guard・KDA を上回る。WikiText では GDN-2・D-Clip・β-Guard より全窓で低 PPL（7.801, 7.788, 7.776, 7.759）だが、KDA はさらに低い PPL を示し、安定化の設計ごとに言語モデリングのトレードオフが異なる。
- Hybrid 設定: 平均精度 50.53% が最高で、GDN-2 を 0.62 ポイント上回り、KDA（50.36%）・D-Clip（50.29%）をわずかに上回る。WikiText では GDN-2・D-Clip・KDA よりわずかに PPL が高く、β-Guard とは同程度。
- 本文は強調していないが、表では LAMBADA PPL が Recurrent で GDN-2 の 7.856 に対し Ours 9.333、Hybrid で GDN-2 9.001 に対し Ours 8.586（Hybrid は GDN-2 より低いが D-Clip 8.277・β-Guard 8.153・KDA 8.399 より高い）となっている。

#### 長文脈検索（RULER, Table 3）

NIAH は 4 つの needle-in-a-haystack タスク（S1, S2, S3, MK1）の平均。各行の太字・下線は、同じ設定内で同じ Seq Len・同じ列の最良／次点（PDF 原本のページ画像から転記）。

| Setting | Model | Seq Len | Avg. | NIAH | MQ | MV | CWE | FWE | QA-H | QA-S | VT |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Recurrent | GDN-2 | 32K | 15.85 | 28.65 | 4.40 | 10.00 | 0.20 | 19.73 | **12.60** | <u>7.95</u> | **4.84** |
| Recurrent | GDN-2 | 64K | 12.95 | 24.45 | 2.25 | 4.30 | 0.20 | 13.33 | **11.60** | **6.95** | 6.04 |
| Recurrent | GDN-2 | 128K | 4.82 | 2.35 | **2.40** | <u>2.55</u> | 0.32 | 12.87 | <u>11.80</u> | <u>6.15</u> | <u>7.48</u> |
| Recurrent | D-Clip | 32K | <u>17.34</u> | 27.80 | <u>5.15</u> | <u>11.40</u> | 5.40 | **35.40** | **12.60** | 6.93 | 2.68 |
| Recurrent | D-Clip | 64K | 11.94 | 15.75 | <u>3.35</u> | **5.45** | 1.60 | **34.13** | 10.60 | 6.15 | **7.08** |
| Recurrent | D-Clip | 128K | 7.02 | 6.45 | 2.25 | **3.00** | <u>0.50</u> | **29.53** | 10.60 | 5.42 | 0.12 |
| Recurrent | β-Guard | 32K | 16.29 | <u>29.60</u> | 4.05 | **11.90** | <u>6.20</u> | 16.33 | <u>11.60</u> | 7.40 | <u>3.28</u> |
| Recurrent | β-Guard | 64K | <u>15.27</u> | <u>28.25</u> | 2.15 | 3.05 | <u>2.04</u> | 25.80 | <u>11.40</u> | 6.55 | 4.00 |
| Recurrent | β-Guard | 128K | <u>10.82</u> | **17.95** | 1.70 | 2.40 | 0.32 | 18.20 | **12.00** | 5.93 | 6.68 |
| Recurrent | KDA | 32K | 16.51 | 27.75 | 2.55 | 5.70 | **9.62** | <u>31.33</u> | 11.40 | 7.60 | 2.40 |
| Recurrent | KDA | 64K | 14.55 | 27.05 | 2.00 | 2.85 | **3.14** | 24.47 | 8.60 | <u>6.87</u> | 3.88 |
| Recurrent | KDA | 128K | 9.96 | <u>17.85</u> | <u>2.30</u> | 2.35 | **1.24** | 11.53 | 8.80 | 6.07 | 5.84 |
| Recurrent | Ours | 32K | **17.35** | **29.90** | **7.15** | 8.80 | 2.70 | 30.13 | 10.40 | **8.80** | <u>3.28</u> |
| Recurrent | Ours | 64K | **16.34** | **29.10** | **3.50** | <u>5.10</u> | 0.48 | <u>32.33</u> | 9.60 | 6.13 | <u>6.24</u> |
| Recurrent | Ours | 128K | **11.62** | 17.30 | **2.40** | <u>2.55</u> | 0.40 | <u>27.20</u> | 10.80 | **6.42** | **8.88** |
| Hybrid | GDN-2 | 32K | 25.39 | 50.80 | 18.70 | <u>23.20</u> | 0.36 | 4.53 | 19.00 | **10.27** | 0.00 |
| Hybrid | GDN-2 | 64K | 15.50 | 27.20 | 10.15 | 17.70 | 0.08 | 14.33 | 12.40 | <u>7.07</u> | 0.00 |
| Hybrid | GDN-2 | 128K | 8.57 | 11.85 | 2.00 | 6.50 | 0.02 | 20.27 | 11.80 | <u>6.33</u> | 0.00 |
| Hybrid | D-Clip | 32K | <u>30.37</u> | **62.00** | **28.10** | **25.50** | <u>2.94</u> | 4.60 | 17.20 | 6.73 | 1.00 |
| Hybrid | D-Clip | 64K | 18.65 | **33.30** | **18.25** | **20.20** | <u>0.56</u> | 11.93 | 12.80 | 5.37 | <u>2.84</u> |
| Hybrid | D-Clip | 128K | <u>8.85</u> | **13.70** | **10.40** | **12.10** | <u>0.16</u> | 4.07 | 10.80 | 4.93 | <u>0.08</u> |
| Hybrid | β-Guard | 32K | 27.40 | 51.45 | 16.70 | 19.85 | 0.06 | **25.87** | <u>21.00</u> | <u>8.87</u> | 3.24 |
| Hybrid | β-Guard | 64K | **19.13** | <u>30.90</u> | 12.95 | 18.60 | 0.04 | **32.33** | <u>14.00</u> | 7.00 | 1.92 |
| Hybrid | β-Guard | 128K | **10.52** | <u>13.30</u> | 6.50 | 10.50 | 0.04 | <u>25.27</u> | <u>13.00</u> | **7.22** | 0.00 |
| Hybrid | KDA | 32K | 24.31 | 42.55 | 16.85 | 22.35 | 1.92 | <u>22.47</u> | **21.40** | 6.93 | <u>5.28</u> |
| Hybrid | KDA | 64K | 14.49 | 21.95 | 9.80 | 13.45 | 0.30 | <u>24.47</u> | **14.80** | **7.27** | 1.48 |
| Hybrid | KDA | 128K | 8.20 | 8.00 | 2.65 | 4.20 | 0.08 | **31.73** | **14.20** | 5.22 | <u>0.08</u> |
| Hybrid | Ours | 32K | **31.72** | <u>59.05</u> | <u>22.60</u> | 22.55 | **4.34** | 12.67 | 12.20 | 6.47 | **31.88** |
| Hybrid | Ours | 64K | <u>18.69</u> | 29.90 | <u>17.10</u> | <u>18.90</u> | **1.30** | 14.53 | 10.80 | 5.57 | **17.80** |
| Hybrid | Ours | 128K | 8.78 | 11.75 | <u>8.10</u> | <u>10.80</u> | **0.72** | 13.53 | 10.00 | 3.67 | **2.80** |

（p.10, Table 3。Avg. 列は 11 のタスク種別（S1・S2・S3・MK1 と MQ・MV・CWE・FWE・QA-H・QA-S・VT）の単純平均になっていることを検算で確認した（例: Recurrent GDN-2 32K は (4×28.65 + 4.40 + 10.00 + 0.20 + 19.73 + 12.60 + 7.95 + 4.84)/11 = 15.85、Recurrent Ours 128K は (4×17.30 + 2.40 + 2.55 + 0.40 + 27.20 + 10.80 + 6.42 + 8.88)/11 = 11.62）。ただしこれは本稿での検算であり、論文は Avg. の算出式を明記していない）

本文の記述 (p.9–p.10):

- Recurrent 設定: Stable GDN-2 の平均 RULER が 32K・64K・128K のすべてで最高（17.35, 16.34, 11.62）。128K では 11.62 が GDN-2（4.82）、D-Clip（7.02）、β-Guard（10.82）、KDA（9.96）を上回る。NIAH では 32K と 64K で最良（29.90, 29.10）。128K では β-Guard（17.95）と KDA（17.85）が Ours（17.30）をわずかに上回る。
- Hybrid 設定: 32K の平均 RULER 31.72 が最高で D-Clip（30.37）などを上回る。64K は 18.69 で β-Guard（19.13）をわずかに下回り、D-Clip・GDN-2・KDA を上回る。128K は β-Guard（10.52）と D-Clip（8.85）が Ours の 8.78 をわずかに上回る。Variable Tracking では 32K で 31.88、64K で 17.80 と、他のベースラインを大きく上回る。
- 論文のまとめ: Stable GDN-2 は D-Clip・β-Guard のように状態伝播や erase 強度を抑える手法と違い、チャネル単位 gate と柔軟な書き込みを保ったまま、言語モデリングと長文脈検索で競合する性能を示し、特に Recurrent 設定の RULER 平均が 3 つの文脈長すべてで最高である (p.9)。

### Ablation・分析

構成要素: residual write（RW）と decay regulation（DR）。(p.9–p.10)

- Ours w/o RW: Eq. 14 で r_t = 0 とし、S_t = [I − u_t u_tᵀ] D_t S_{t−1} + u_t z_tᵀ。
- Ours w/o DR: residual write から √(1 − d_t²) を外して r_t = k_t − u_t とする。総書き込み key は k_t になり、S_t = [I − u_t u_tᵀ] D_t S_{t−1} + k_t z_tᵀ。
- 指標: Figure 4(a) は Table 2 の 9 ベンチマークの平均ゼロショット精度、Figure 4(b) は WikiText-2 の token PPL（いずれも 8K 文脈）、Figure 4(c) は RULER の 4 タスク（NIAH single-1/2/3・multikey-1）の平均スコアを 32K・64K・128K の 12 の組合せ全てを等しく平均したもの。設定は明記されないが、Ours の値（50.39、25.43）が Recurrent 設定の Table 2・Table 3（NIAH 29.90, 29.10, 17.30 の平均 25.43）と一致するため、Recurrent 設定とみられる（推測）。

| 構成 | 平均精度 (%) | WikiText 8K token PPL | RULER 平均（4 検索タスク） |
|---|---|---|---|
| Ours | 50.39 | 7.8004 | 25.43 |
| Ours w/o RW | 49.43 | 7.8104 | 22.22 |
| Ours w/o DR | 49.18 | 7.9001 | 13.53 |

（p.11, Figure 4(a)(b)(c)。棒グラフのラベル値を PDF 原本のページ画像と pdftotext で照合。w/o RW の PPL と精度・RULER は本文 p.10 の記述とも一致。w/o DR の精度 49.18 と RULER 13.53 も本文に記載、PPL 7.9001 は図のラベルのみ）

- RW を外すと、短いタスクの平均精度が 50.39% から 49.43% に、RULER が 25.43 から 22.22 に下がり、WikiText PPL は 7.8004 から 7.8104 に上がる。対称 erase が抑える書き込み能力を residual write が取り戻している、と論文は解釈する (p.10)。
- DR を外すと長文脈検索の劣化がより大きく、RULER は 13.53 に落ち、短いタスク精度も 49.18% に下がる。residual write を制御して累積効果を抑えることが長期記憶の維持に重要である、と述べる (p.10)。
- 2 つの要素は相補的で、residual write が柔軟な記憶更新を回復し、decay regulation がこの経路が加えるエネルギーを制御する (p.10)。
- 理論との対応: DR を外すと遷移は非拡大のままだが O(√T) の定数が gate 値に依存しなくなる（Appendix C.3 の反例）。実験の RULER 低下（25.43 → 13.53）は長期の書き込み累積の影響と整合するが、論文はこの対応を数値的には検証していない（本稿の注記）。

### 制約・限界・失敗ケース

論文が明示している限界・留保:

- **理論は存在証明**: Section 3.1 は不安定な軌跡の存在を示すもので、実際の学習で増幅がどの程度起きるかは、トークン系列と学習済みパラメータが生む遷移と再帰状態の相互作用に依存する (p.4)。
- **増幅の例は 1 つの系列・ヘッド**: Figure 2 と Figure 5 の詳細リプレイは Pure Linear Seed 4 の 1 件（layer 4, head 5）に対するもので、GDN-2 の遷移の 89.58% が ‖M‖₂ > 1 という数値もこの系列・ヘッドに限る (p.16–p.17)。
- **失敗頻度は少数 seed**: 失敗率は seed 4 通り×アーキテクチャ 2 種（事前学習 8 本・後学習 8 本）に基づく (p.4–p.5, Table 1)。
- **言語モデリングは常に最良ではない**: Recurrent 設定では KDA が全窓で PPL が低く、Hybrid 設定では Ours の WikiText PPL が GDN-2・D-Clip・KDA よりわずかに高い (p.9)。論文は「安定化設計ごとにトレードオフが異なる」と述べる。
- **長文脈検索でも最良でない箇所**: Recurrent の NIAH 128K は β-Guard・KDA が上回る。Hybrid の RULER 平均は 64K で β-Guard、128K で β-Guard と D-Clip が上回る (p.9–p.10)。
- **上界の条件**: O(√T) の上界は S_0 = 0 かつ ‖v_t‖₂ ≤ V の場合に成り立つ。decay 調整を外すと gate に依存しない定数の O(√T) は保証されない (p.7, p.18)。
- **精度に関する注意**: 学習は BF16 混合精度で、状態累積は主に FP32、チャンク間の保存状態は BF16。診断では累積精度と保存状態の精度を区別している (p.17)。
- **スケール**: 主実験は 1.6B 級・約 82.78B token・単一の seed（主比較は seed 42・データ順 2026）である (p.8)。それより大きいモデルでの検証は本文に記載がない（本稿の観察）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 学習失敗（事前学習） | 3/8（Recurrent 1/4, Hybrid 2/4） | GDN-2, 64K, 4 seed | p.5, Table 1 |
| 学習失敗（後学習） | 4/8（Recurrent 1/4, Hybrid 3/4） | GDN-2, ChatQA2-Long-SFT | p.5, Table 1 |
| 事前学習後の後学習の失敗 | 0/5（Recurrent 0/3, Hybrid 0/2） | GDN-2 | p.5, Table 1 |
| 失敗時の step / 最初の非有限値 | step 2,058 / token 52,736 | Pure Linear Seed 4 事前学習のリプレイ | p.5 |
| 完走 run の最大状態値 | 3.157×10^36（FP32 最大 約 3.403×10^38） | Pure Linear Seed 2 の事前学習 | p.5, p.17, Table 4 |
| GDN-2 の遷移ノルム | 最大 1.135、89.58% が 1 超 | 1 系列・1 ヘッド、65,536 遷移 | p.17 |
| 単一 erase の最大ノルム | ‖A‖₂ = (√(μ²+γ²) + √((2−μ)²+γ²))/2 | d_k ≥ 2, ‖k‖₂ = 1 | p.4, Eq. 7 |
| 構成例の増幅率 λ | ≈ 1.077533 | d = 0.99, 2 遷移の交互適用 | p.15, Eq. 33 |
| 状態ノルム上界 | ‖S_T‖_F ≤ √(3T/2)·V | Stable GDN-2, S_0 = 0, ‖v_t‖₂ ≤ V | p.7, Eq. 17 |
| RULER 128K 平均（Recurrent） | 11.62（GDN-2 4.82, +6.80） | 1.6B 級・64K 事前学習 | p.10, Table 3 |
| RULER 32K 平均（Hybrid） | 31.72（GDN-2 25.39） | 同上 | p.10, Table 3 |
| 9 タスク平均精度（Hybrid） | 50.53%（GDN-2 49.91%, +0.62） | ゼロショット | p.9, Table 2 |
| 9 タスク平均精度（Recurrent） | 50.39%（GDN-2 と同じ） | ゼロショット | p.9, Table 2 |
| WikiText PPL 64K（Recurrent） | 7.759（GDN-2 7.804, KDA 7.677） | Table 2 | p.9, Table 2 |
| VT（Hybrid, 32K / 64K） | 31.88 / 17.80（GDN-2 は 0.00 / 0.00） | RULER | p.10, Table 3 |
| Ablation: RW 除去 | 精度 50.39 → 49.43, RULER 25.43 → 22.22, PPL 7.8004 → 7.8104 | 8K 文脈 | p.10–p.11, Figure 4 |
| Ablation: DR 除去 | 精度 → 49.18, RULER → 13.53, PPL → 7.9001 | 8K 文脈 | p.10–p.11, Figure 4 |
| 学習データ量・計算資源 | 約 82.78B token, 39,473 step, H800 × 16 | 1 run あたり | p.8 |
| 後学習データ | 143,367 例, 約 2.170B 入力 token, 約 79.987M target | ChatQA2-Long-SFT | p.16 |

## 未収録数値と理由

- 参考文献の書誌（巻・ページ・年号・DOI）、連絡先メールアドレス、脚注番号: 研究内容ではない数値。
- Figure 2・Figure 5 の軸目盛・グラフ内の値（例: inset の 2.3, 2.5, 2.7、軸 10・20・30・40、−40k など）: 図のため OCR 対象外で、本文・付録が主張を数値で記述している箇所のみ収録した。主結果は表（Table 1–4）と Figure 4 のラベル値にあるため図のみの主結果はない。
- 定理証明中の式の係数（Eq. 25–53 の各中間式の数値係数、例: 3/2, 2−ν, 100+10√2）: 証明の再現に必要な範囲で手法欄に記載し、それ以外の中間不等式の係数は数式として掲載していない。
- 節番号（5.2, 6.2）・式番号（Eq. 34, 45）・「token 65 から」の 65（Figure 2(c) の説明で「最初の 64 token の更新のみ」として収録済み）: check_coverage の未収録候補だが研究数値ではない／別の形で収録済み。
- Eq. 47 の内部の数式展開: 証明の中間式。結論 (‖ξ‖₂² ≤ 3/2) のみ収録。

## What it changes in the wiki

- [[wiki/concepts/gated-deltanet]]: 「GDN-2 の erase/write 分離は非対称 erase のため学習が不安定になりうる」という安定性の議論と、対称 erase＋decay 調整つき residual write による修正を追記する候補。
- [[wiki/concepts/linear-attention]]: delta-rule 系の recurrent state の安定性（非正規遷移の利得の累積、stable rank による有効容量の測定、loss だけでは検知できない状態の増大）を安定性の観点として追記する候補。
- [[wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability]] と [[wiki/sources/llm-radar-digest-2026-11-28]]: Qwen3.8-27B / Qwen3.8-Flash-Next の Gated DeltaNet ハイブリッドの学習安定性との関連を読む際の参照点。本論文は GDN-2（チャネル単位 erase）が対象で、Qwen3.8 系が採用する GDN とは別の機構であり、直接の結論は引けない（GDN は scalar erase で γ = 0、非拡大）。
- 詳細な更新候補は writer-notes に記載。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/gated-deltanet]]
- [[wiki/concepts/linear-attention]]
- [[wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]

> Full text: [[raw/papers/Stable_Gated_DeltaNet_2_Understanding_and_Mitigating_Recurrent_State_Instability]]
