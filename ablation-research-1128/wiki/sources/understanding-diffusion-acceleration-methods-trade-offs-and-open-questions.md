---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Understanding_Diffusion_Acceleration_Methods_Trade_Offs_and_Open_Questions.pdf
sidecar: raw/papers/Understanding_Diffusion_Acceleration_Methods_Trade_Offs_and_Open_Questions.md
tags: [paper, diffusion, acceleration, distillation, consistency-model, video-generation, survey]
confidence: high
---

# Understanding Diffusion Acceleration: Methods, Trade-Offs, and Open Questions

## Citation

- **タイトル**: Understanding Diffusion Acceleration: Methods, Trade-Offs, and Open Questions
- **著者**: Xiaofeng Mao*, Fu-yun Wang*, Le Zhuo*, Zhengkai Jiang*, Shaohao Rui*, Weijie Ma（* は同等貢献、Weijie Ma が責任著者）。所属は LynnReal AI / Shanghai Innovation Institute / The Chinese University of Hong Kong / Shanghai AI Laboratory / Hong Kong University of Science and Technology（p.1）
- **発表**: 2026-11 / arXiv プレプリント（サーベイ論文）
- **arXiv**: 2611.34056
- **URL**: https://arxiv.org/abs/2611.34056 （文献リスト GitHub: https://github.com/LynnReal-AI/awesome-diffusion-acceleration、p.1）
- **OCR・直読の記録**: layout モード OCR（GLM-OCR）を取得し、p.6 の Table 2 Part B（`table_truncated` フラグ）は PDF 原本のページ画像と `pdftotext -layout` を突き合わせて補正した（OCR は SiDA の `λ^adv q̄_B Adv_B` 項の欠落、PD の `λ^PD = w_clean/c_{b,n}^2` の二乗の欠落、ADD の損失式の取り違え、表下の脚注の文字化けがあった）。p.9 の Table 4 は原本の画像で OCR のセル崩れを確認して再構成した。p.11〜15 の小数値は OCR と pdftotext が一致（相違は参考文献番号 `[1.184]` `[123.183]` の表記のみ）。図ページ（p.2, 5, 7, 8, 9, 10）の図は概念図で、数値は含まれない。

## Summary

拡散・フローベース生成モデルの推論加速を、(1) 蒸留、(2) 一貫性学習（Consistency Training）、(3) サンプリング手法、(4) ノイズ除去ネットワーク設計の 4 系統に整理したサーベイ。訓練目的・遷移写像・数値更新を共通の記法（Table 1）で書き直し、手法間の差分を「学習ターゲット」「サンプリング軌道」「1 回のデノイザ評価内の仕事量」の 3 軸で比較している（p.1）。公開済みのベンチマーク値を再掲して、1 ステップ／少ステップ生成の品質とコストのトレードオフを示す。例として ImageNet 256×256 の 1 評価で iMF-XL/2 は FID 1.72（p.11, Table 5(a)）、SDXL 系では DMD2 の 1 パス FID 19.01 が SDXL 100 パス（CFG=6）の 19.36 を下回る（p.11, Table 5(b)）。動画では Self Forcing（chunk-wise）が 17.0 FPS・初フレーム遅延 0.69 s（p.12, Table 5(e)）、LongLive が 30 秒動画で 20.7 FPS・Total 83.52（p.12, Table 5(f)）。最後に、視覚特化アーキテクチャと圧縮後蒸留、ソルバ認識学習、意味的軌道整合と分解型分布マッチングの 3 つを未解決課題として挙げる（p.13）。本論文は新手法の提案ではなく、新規の実験は行わず他論文の数値を再掲している（p.11）。

## Key claims

### 何が新しいか（核心）

- 新手法ではなくサーベイであり、貢献は次の 3 点（p.1, p.3）。
  1. 蒸留・一貫性学習・サンプリング・ネットワーク設計という 4 分類（Figure 1, p.2）。
  2. Markov / SDE・PF-ODE / 一貫性 / Rectified Flow / スコア蒸留 / 敵対的の各定式化を共通記法（Table 1, p.2）で書き、時間規約やパラメータ化の違いで比べにくかった手法を同じ式の形で比較できるようにしたこと。
  3. 画像・ストリーミング動画の公開ベンチ値を、評価プロトコルを明示して並べたこと（Table 5, p.11-12）。
- 先行サーベイとの差分: 先行は一般的な拡散理論と応用（[40, 41]）、初期の知識蒸留（[75]）、より広いモデル圧縮や動画効率（[76, 77]）を扱う。本論文は一貫性蒸留・flow-map 学習・分布マッチング・学習型ソルバ・実行時キャッシュの発展を横断する（p.1）。
- 4 分類の定義（p.2-3）:
  1. 蒸留: 事前学習済み教師を使い多ステップのデノイズを 1〜数回の評価に圧縮する（step / consistency / adversarial / flow-map / score distillation）。生徒を教師で初期化するため一から学習するより安価で、課題は分布整合と低ステップの安定性に移る。
  2. 一貫性学習: 事前学習→蒸留の 2 段構成をやめ、自己無矛盾・区間平均速度（mean-flow）・モーメントマッチングで少ステップ／1 ステップの遷移をデータから直接学ぶ。学習中に教師をメモリに載せる必要がなく、10 億パラメータ級の生成器に拡張されている。
  3. サンプリング手法: 事前学習済みデノイザを再学習せず、逆 ODE/SDE の離散化と実行方法を改良する（高次ソルバ・最適化タイムステップ・軽量な学習型ステップ補正・並列軌道実行）。
  4. ノイズ除去ネットワーク設計: 1 回のデノイザ評価の計算量を減らす、または隣接タイムステップ間の冗長な計算を避ける（線形／疎注意・適応的特徴キャッシュと予測・低ビット[[wiki/concepts/quantization|量子化]]・構造化プルーニング）。
- 動機づけの数値・事実（p.1）: DDPM は逆過程を 1,000 ステップに離散化する（p.1）。DDIM や高次ソルバは数十回の評価に減らすが、各ステップで大きな [[wiki/concepts/u-net|U-Net]] / [[wiki/concepts/transformer|Transformer]] を通す。単桁ステップに押し込むと離散化誤差が大きく視覚劣化する。FLUX.1 は 12 billion パラメータ（p.1）。3D 時空間注意は空間パッチ数×フレーム数に対して二乗で増える。

### 手法

論文は手法を分類ごとに紹介する。数値実験は Section 4 の再掲のみで、以下は各系統の手順と式の要点を網羅する。

#### 2 PRELIMINARIES（p.3-4）

- **2.1 Markov 視点（DDPM）**: 順過程 `x_{t_n} = α_{t_n} x_{t_0} + σ_{t_n} ε`（ε は標準正規）。DDPM では `a_j = 1-β_j`、`ā_n = ∏ a_j`、`α = sqrt(ā_n)`、`σ = sqrt(1-ā_n)`。逆過程は事前分布とガウス遷移核 `p_θ(x_{t_{n-1}}|x_{t_n}) = N(μ_θ, Σ_θ)` に分解され、分散は固定（`β_{t_n} I` または `β̃_{t_n} I`、`β̃ = β_n (1-ā_{n-1})/(1-ā_n)`）または学習する（[46]）。条件付き生成では条件 c をデノイザに与える。
- **2.2 SDE 視点**: 順過程 `dx = f_t(x)dt + g_t dw`（`f_t = (d log α_t/dt) x`、`g_t² = dσ_t²/dt - 2(d log α_t/dt)σ_t²`）。同じ周辺分布を持つ確率フロー ODE（PF-ODE）は `dx = (f_t(x) - ½ g_t² ∇ log p_t(x))dt`。ガウス摂動ではスコアが `s_θ = -ε_θ/σ_t`、クリーン予測が `D_θ = (x_t - σ_t ε_θ)/α_t`。
- **2.3 一貫性モデル**: PF-ODE 軌道上の状態を微小な正の時刻 `t_0` の端点に写す `f: (x_{t_n}, t_n) → x_{t_0}`。境界条件はスキップ接続 `f_θ = c_skip(t) x + c_out(t) F_θ` で保証し、`c_skip(t_0)=1`、`c_out(t_0)=0`。一貫性蒸留 `L_CD = E[w_n d(f_θ(x_{t_{n+1}}), sg(f_{θ^-}(x̂^φ_{t_n}, t_n)))]` は教師の PF-ODE ソルバで得た隣接点の予測を合わせる。ターゲットは EMA（`θ^-`）。
- **2.4 Rectified Flow**: `x_t = (1-t)x_0 + t x_1`（`t∈[0,1]`）の直線に沿い、速度場 `v_θ(x_t, t)` を `‖v_θ - (x_1 - x_0)‖²` の最小二乗回帰で学習する。直線同士が交差する点では母集団の最小化解は条件付き期待値 `E[x_1 - x_0 | x_t, t]` になる（式 8）。
- **2.5 スコア蒸留**: DreamFusion [83] が事前学習済みテキスト→画像拡散モデルを 3D NeRF に転移するために導入。Diff-Instruct [84] が一般化し、教師と生徒の分布の KL を最小化して拡散モデルを 1 ステップ生成器に変換する。Integral KL（IKL）は拡散時間に沿った重み `w(t)` 付きの KL の積分。勾配は生徒生成器 `G_θ(z)` のノイズ付きサンプルでの「生徒スコアと教師スコアの差」で表され、生徒スコアは補助モデルが推定する。学習は 2 つの更新の交互: (1) 現在の生徒の出力で補助スコアモデルを拡散ノイズ除去損失で更新、(2) 推定したスコア差で生徒を更新。推論は 1 回の前向き計算。
- **2.6 GAN**: 判別器 D と生成器 G のミニマックス。実分布と生成分布の台が離れると判別器が有用な勾配を出さない問題があり、DiffusionGAN [85] は両者に同じ順拡散を加えてから判別する。

#### 3.1 蒸留（p.4-7, Table 2）

教師は個々の遷移・軌道端点・摂動サンプルのスコアのいずれかを供給する。

- **3.1.1 Step Distillation**: 直接蒸留は教師の軌道全体の端点を 1 ステップで回帰する [105]（ターゲットごとに教師の全解法が必要）。Progressive Distillation（PD）[1] は生徒 1 ステップで教師 2 ステップを置き換え、蒸留後モデルを教師にして繰り返す。Guided Distillation [2] は先に CFG スケール [106] に条件付けて CFG の 2 回評価を 1 パスに吸収してから PD を適用する。TRACT [3] は軌道を区間に分けて遷移を蒸留し、区間数を減らす。
- **3.1.2 Consistency Distillation**: CD [23] は同じ PF-ODE 軌道上の点を共通のクリーン端点に写すよう生徒を学習する（Figure 2, p.5）。収束解析はサンプリング誤差を score と consistency 推定の精度に結びつける [107]。LCM [108] は潜在拡散 [109] の圧縮表現に適用、LCM-LoRA [110] は低ランク更新で適応、PixArt-δ [57] は PixArt-α に LCM を適用。SCott [4] は SDE ソルバで多ステップのターゲットを作り、生成サンプルに敵対損失を加える。CTM [5] は 2 時刻写像 `G_θ(x_t, t, s)`（時刻 s の前の状態を予測）を学ぶ。PCM [6] と MCM [80] は区間境界に結びつけた consistency ターゲットで共有ネットワークを学習し、PCM は敵対的教師信号を加える。Hyper-SD [86] は区間分割した consistency 蒸留に人間フィードバックを組み合わせる。T2V-Turbo [7] は画像・動画報酬で consistency 生徒を学習、T2V-Turbo-v2 [8] は学習データ選択とモーションガイダンスの教師ソルバへの組込みを追加。TLCM [111] はデータ不要の潜在蒸留で、区間間 consistency に分布・敵対・選好損失を補う。SFD [112] は複数時刻でのファインチューニング・可変評価回数・教師ソルバ選択を検討する。初期化とチェックポイント選択による改善: CMT [87] は教師軌道上の中間状態からクリーン端点を回帰して consistency／mean-flow モデルを初期化し、LCSC [113] は保存済みチェックポイントを `Σ a_i θ_i`（`Σ a_i = 1`）で結合する。動画・制御: VideoLCM [9] は動画に CD を適用、AnimateLCM [10] は外観とモーションの事前分布を別々に蒸留、CCM [11] は拡散 ControlNet から高次制御を移し、consistency 目的または軽量アダプタで新しい制御ネットワークを学習する。
- **3.1.3 Adversarial Distillation**（Figure 3, p.7）: 判別器が生徒出力を実データまたは教師サンプルと比較する。SDXL-Lightning [12] は蒸留中は判別器を初期ノイズ状態に条件付け、ファインチューニング時にその条件を外す（テキスト条件は両段階で保持）。1 ステップ生成ではクリーン潜在を予測し、教師・生徒の出力を再ノイズ化して判別する。ADD [13] はスコア蒸留とピクセル空間の敵対的教師信号を組み合わせ、LADD [14] は事前学習済み潜在拡散ネットワークの特徴を使う。OSV [15] は事前学習時に実動画、蒸留時に教師生成動画を判別器の基準にする。NitroFusion [103] はノイズレベルに応じて判別器ヘッドをプールから選ぶ。AnimateDiff-Lightning [114] は AnimateDiff [115] に段階的敵対蒸留を適用。APT [104] は敵対的ポストトレーニングを 1 ステップ動画生成器へスケールする。AddSR [16] はブラインド超解像で敵対的拡散蒸留により復元ステップ数を削減する。
- **3.1.4 Flow Models**（Figure 4, p.8）: Rectified Flow [17] と Flow Matching [116] は基底分布とデータ分布の間の ODE 速度を学習する。訓練時に線形補間でも学習後の軌道は曲がりうる。Reflow は現モデルを積分して得た端点ペアで再学習し新しい端点結合を作る。InstaFlow [18] は [[wiki/concepts/stable-diffusion|Stable Diffusion]] にこれを適用してから 1 ステップ生徒を蒸留する。CFM [19] は流れに沿って端点予測と速度予測を一致させる。SlimFlow [88] は annealed reflow と教師速度の教師信号で小さなネットワークに流れを移す。Flow-map 蒸留は事前学習済みベクトル場から有限時間遷移 `G_θ(z_t, t, s)` を学ぶ。Tong ら [90]（FreeFlow）は基底事前分布のみをサンプルし、教師の生成速度を合わせ、生徒出力分布をノイズ化速度で補正する。SiTXL/2+REPA の蒸留で ImageNet 256×256 の 1 ステップ FID 1.45 を報告（p.5）。MeanFlow+RAE [91] は表現[[wiki/concepts/autoencoder|オートエンコーダ]]の潜在空間で flow map を学習し、軌道を意識した初期化・教師速度の教師信号・ブートストラップ精緻化を使う。
- **3.1.5 Score Distillation**（Figure 5, p.9）: 教師スコアと生徒スコアの補助推定が生成器更新を導く [117]。SwiftBrush [20] は VSD で 1 ステップ生成器を学習し、v2 は SD Turbo から初期化し LoRA で学習してクランプ付き CLIP 損失を使う [97]。DMD [93] は教師と補助スコアの差でノイズ付きサンプル上の逆 KL 勾配を推定する。DMD2 [79] はペア回帰を除き、補助スコアを高頻度で更新し実画像との敵対損失を加える。SiD [21] は摂動した生徒サンプル上のスコアベース目的を導出し、SiDA [22] は判別器を加える。TSD-SR [118] は超解像にスコア蒸留を適用。SIM [98] は暗黙生成器に対するスコア差の勾配を導く。少ステップでは、eDMD [94] が生徒の最終出力の摂動に補助スコアを当てはめて中間更新で再利用し、VA-TDM [95] は速度場上の critic で遷移レベルの教師信号を与え、VarFlow [99] はノイズ付き生徒分布と参照分布のサンプルからエネルギー距離を推定する。動画では、学習時に生徒が見る状態も変わる。CausVid [96] は双方向教師を 4 ステップの因果生徒に蒸留し、独立にノイズを加えたチャンクと時間方向の KV キャッシュを使う。Self Forcing [100] は生徒に自分の生成履歴上で rollout させ、DMD 型の分布整合で教師と合わせる。LongLive [101] は rollout 学習を有界コンテキストで長系列に拡張する。Salt [102] は分布整合にエンドポイント consistency を加え、推論時のキャッシュ方針で学習する。
- **3.1.6 その他**: MSD [119] は条件付きモデルを複数の 1 ステップ生徒に分割し、各生徒が条件の部分集合を担当する。モーメントマッチング蒸留は確率的多段遷移のモーメントを合わせる [120]。SMD [92] は生徒の rollout 上で教師速度を回帰し、区間内変動の学習時残差プロキシを使う。

##### Table 2 Part A: 一貫性蒸留とフロー蒸留（p.5, Table 2）

OCR は layout モードの数式を LaTeX で出力。以下は各行の出力・損失を平文に直した要約（前処理列の細部は原本参照）。

| モデル | 生徒出力 O_s | 教師出力 O_t | 損失 |
|---|---|---|---|
| CM [23] | `f_θ(x_{t_{n+1}}, t_{n+1})` | `f_{θ^-}(x̂^φ_{t_n}, t_n)`（`x̂ = x_{t_{n+1}} + Δt V`、Euler） | `λ^CM(t_n) MSE(O_s, O_t)` |
| CD (pseudo-Huber) [78] | `f_θ(x_{t_{n+1}}, t_{n+1})` | `f_{θ^-}(x̂^φ_{t_n}, t_n)` | `λ^iCT(t_n) d_c(O_s, O_t)` |
| SCott [4] | `f_θ(x_{t_n}, t_n)` | `f_{θ^-}(x̂_{t_m}, t_m)`（`x̂_{t_m} = MultiStepSDE(x_{t_n}, t_n, t_m, h; φ)`） | `λ^CM(t_n) MSE(O_s, O_t) + λ^SCott Adv(O_s, x_0)` |
| CFM [19] | `f_θ(x_{t_{n+1}}, t_{n+1})`（`f_θ = x - t v_θ`） | `f_{θ^-}(x̂_{t_n}, t_n)` | `MSE(O_s, O_t) + λ^CFM MSE(v_θ^{t+1}, v_{θ^-}(x̂_{t_n}, t_n))` |
| MCM [80] | `f_θ(x_{t_{n+1}}, t_{n+1})`（`x̂_{t_n} = aDDIM(...)`、`c = σ^k_{t_step}/σ_{t_{n+1}}`） | `α^k x̂_ref + (σ-比)(x̂_{t_n} - α_{t_n} x̂_ref)`（`t_n > t^k_step`）、`O_t = x̂^k_{t_n}`（`t_n = t^k_step`） | `λ^MCM(t_n) d_{c_H}(O_s, SG((O_t - c x_{t_{n+1}})/(α^k_{t_step} - c α_{t_{n+1}})))` |
| CTM [5] | `f_{SG(θ)}(u_s, s, 0)`、`u_s = f_θ(x_{t_{n+m}}, t_{n+m}, s)` | `f_{SG(θ)}(û_s, s, 0)`、`û_s = f_{SG(θ)}(x̂_{t_n}, t_n, s)`（`x̂ = CTMSolver(...)`、`s ≤ t_n`） | `d(O_s, O_t) + λ_1^CTM Adv(O_s, x_0) + λ_2^CTM L_DSM` |
| Hyper-SD [86] | `f_{θ,s}(x_{t_{n+1}}, t_{n+1})`（`f_{θ,s}(x,t) = DDIM(x,t,s;θ)`、`b = t^k_step ≤ s ≤ t_n`） | `f_{θ^-,'}(x̂_{t_n}, t_n)` | `L_TSCD = d(O_s, O_t)`、`L_feedback = [a - R(x̂_0, c)]_+ + L_percep`、`L_DMD = MSE(x̂_0, SG(x̂_0 - ΔDM))` |
| PCM [6] | `f_{θ,b}(x_{t_{n+1}}, t_{n+1})`（`b = t_step`、`Õ = Q_{b→u}(O)`） | `f_{θ^-,'}(x̂_{t_n}, t_n)` | `MSE(O_s, O_t) + λ^PCM Adv(Õ_s, Õ_t)` |
| CMT [87] | `f_θ(x̂_{t_n}, t_n)` | `x̂_0^Φ`（教師ソルバの端点） | `d(O_s, O_t)` |
| SlimFlow [88]（Flow Models） | `x_{t_N} - v_θ(x_N, t_N)` | `x_{t_N} - t_n v_Φ(x_N, t_N)`（Φ ← AnnealingReflow、`t_N = 1`） | `L_dist + D(O_s, O_t)` |
| InstaFlow [18] | `x_0 + v_θ(x_0, 0 | T)` | `x̂_1 = x_0 + ∫_0^1 v_Φ dt` | `MSE(O_s, O_t)` |
| PeRFlow [89] | `v_θ(x_t, t)` | `(x_{t_{n-1}} - x_{t_n})/(t_{n-1} - t_n)`（区間ごとにソルバで端点を得て線形補間） | `MSE(O_s, O_t)` |
| FreeFlow [90] | `A_θ(z, δ)`（`G_θ(z, δ) = z + δ A_θ(z, δ)`、`g_Φ = -F_Φ`、`y_r = I_r(G_θ(z,1), ε)`） | `g_Φ(G_θ(z,δ), 1-δ) - δ ∂_δ A_θ(z, δ)` | `MSE(O_s, SG(O_t)) + λ A_θ(z,1)^T SG(d_r)`、`d_r = g_{θ,fake}(y_r, r) - g_Φ(y_r, r)` |
| MeanFlow+RAE [91] | `u_θ(z_{t_n}, r, t_n)`（`z_0 = E_RAE(x_0)`、`z_{t_n} = (1-t_n)z_0 + t_n ε`、`w = v_Φ(z_{t_n}, t_n)`、中心差分 `δ_h u = (u^+ - u^-)/(2h)`） | `w - (t_n - r) δ_h u` | `MSE(O_s, SG(O_t))` |

表注（p.5）: Euler 行では `Δt = t_n - t_{n+1}`、`V^φ_{n+1} = Φ(x_{t_{n+1}}, t_{n+1}; φ)`。MSE・Adv・SG は二乗誤差回帰・生成器の敵対目的・stop-gradient。`O_t` は教師出力または参照データ・特徴。MCM は滑らかな Huber 距離 `d_{c_H}`（`c_H > 0`）。CTM は EMA ターゲット `f_{SG(θ)}`、`L_DSM = MSE(D_θ(x_t,t), x_0)`、特徴距離 d。PCM は `Q_{b→u}(x) = α_u x/α_b + sqrt(σ_u² - α_u² σ_b²/α_b²) ε`。Hyper-SD は連続する目的を列挙し、`L_percep = E[L_instance(m_I(x̂_0), GT(x_0))]`。SlimFlow は `L_dist = D(ODE[v_Φ](x_{T_N}), O_s)`。CFM は逆向きのフロー時間、InstaFlow はノイズ→データ時間を使う。

##### Table 2 Part B: Step / Score / Adversarial 蒸留（p.6, Table 2。PDF 原本で補正）

| モデル | 生徒出力 O_s | 教師出力 O_t | 損失 |
|---|---|---|---|
| PD [1]（Step） | `DDIM(x_{t_n}, t_n, t_{n-2m}; θ)` | `DDIM(y, t_{n-m}, t_{n-2m}; Φ)`、`y = DDIM(x_{t_n}, t_n, t_{n-m}; Φ)`（`Φ^(i+1) ← θ^(i)`、`θ^(i+1) ← Φ^(i+1)`） | `λ^PD(t_n) MSE(O_s, O_t)`、`λ^PD = w_clean/c²_{b,n}`、`b = t_{n-2m}`、`c_{b,n} = α_b - α_{t_n}σ_b/σ_{t_n}` |
| SMD [92]（Step） | `v_θ(x_{t_n}, t_n) + a_ψ(τ)`（`x_{t_n} = SG(Rollout_θ(x_{t_N}, t_n))`、`0 ≤ λ^SMD < 1`、`Δ = t_n - t_{n-m}`、`a_ψ(τ) = Σ_j a_j b_j(τ)`、`∫_0^1 b_j dτ = 0`、`x_τ = x_{t_n} - Δ∫_0^τ[v_θ + a_ψ(q)]dq`） | `v_Φ(x_τ, t_n - τΔ)` | `MSE(O_s, O_t) - λ^SMD MSE(O_s, ṽ_Φ(x_τ, t_n - τΔ))` |
| SwiftBrush [20]（Score） | `w_VSD(t_n)(ε_{Φ,n} - ε_{θ_fake,n})` | `x̂^θ_{t_0}`（`x̂_{t_0} = G_θ(z)`、`x̂_{t_n} = α x̂_{t_0} + σ ε`） | `MSE(O_t, SG(O_t - O_s))` |
| DMD [93] | `α_{t_n}(f_{θ_fake,n} - f_{Φ,n})/w` | `x̂^θ_{t_0}` | `MSE(O_t, SG(O_t - O_s)) + λ_reg d_LPIPS(O_t, x̂^Φ_{t_0}(z))` |
| DMD2 [79] | `(f_{θ_fake,n} - f_{Φ,n})/w` | `x̂^θ_{t_0}` | `MSE(O_t, SG(O_t - O_s)) + λ^DMD2 Adv(O_t, x_0)` |
| SiD [21] | `f_{Φ,n} - f_{θ_fake,n}`（`x̂_{t_n} = x̂_{t_0} + σ ε`） | `x̂^θ_{t_0}` | `λ_1^SiD ‖O_s‖² + λ_2^SiD O_s^T (f_{θ_fake,n} - O_t)` |
| eDMD [94] | `(f_{θ_fake} - f_Φ^PT)/w_k`、`(y_τ, τ)` で評価（`x̂^{θ,k}_{t_0} = f_θ(SG(x_{t_k}), t_k)`、`t_k → t_{k-1}`、`y_τ = (1-τ)x̂ + τε`、`0<τ<1`、`τ ≥ t_{k-1}`、補助は `min E[λ(τ) MSE(f_{θ_fake}(y_τ(x), τ), x)]`） | `x̂^{θ,k}_{t_0}` | `MSE(O_t, SG(O_t - O_s))` |
| VA-TDM [95] | `{v^F_τ - λ v̄^F_{θ,τ}}_{F=A,B}`（`x_r = DDIM(x_{t_n}, t_n, r; θ)`、`y_τ = a_{τ|r} x_r + b_{τ|r} ε`、`x̂_0 = f_θ(x_{t_n}, t_n)`、`0 ≤ r < τ < 1`） | `{(1+λ_r) d^F_τ}_{F=A,B}`、`d^F_τ = v_Φ(y_τ, τ) - h^F_{θ_fake}(y_τ)` | `-Σ_{F=A,B} π_F SG(O_t^F)^T O_s^F` |
| CausVid [96] | `(α²_{t_n}/σ²_{t_n})(f_{θ_fake,n} - f_{Φ,n})`（`x̂_{t_0} = G^causal_θ({x^i_{t_i}}, {t_i})`） | `x̂^θ_{t_0}` | `MSE(O_t, SG(O_t - O_s))` |
| SwiftBrush v2 [97] | `w_VSD(t_n)(ε_{Φ,n} - ε_{θ_fake,n})` | `x̂^θ_{t_0}` | `MSE(O_t, SG(O_t - O_s)) + λ_CLIP [τ_c - C(O_t, c)]_+` |
| SiDA [22] | `f_{Φ,n} - f_{θ_fake,n}`（`q_j = ω(t_j)α²_{t_j}/(2σ⁴_{t_j})`、`q̄_B = |B|^{-1}Σ q_j`） | `x̂^θ_{t_0}` | `(1/|B|) Σ_{j∈B}[λ^SiDA_{1,j}‖O_{s,j}‖² + λ^SiDA_{2,j} O_{s,j}^T(f_{θ_fake,j} - O_{t,j})] + λ^adv q̄_B Adv_B({x̂^θ_{t_j}})` |
| SIM [98] | `s_{θ_fake}(x̂_{t_n}, t_n) - s_Φ(x̂_{t_n}, t_n)` | `s_{θ_fake}(x̂_{t_n}, t_n) + ε/σ_{t_n}` | `-λ(t_n) O_s^T O_t / sqrt(‖O_s‖² + c²)` |
| VarFlow [99] | `(X, X')`（`X, X' ~ p_{θ,t_n}` i.i.d.、`Y ~ q_{t_n}`、`0<β<2`） | `Y` | `λ(t_n)(‖X - Y‖₂^β - ½‖X - X'‖₂^β)` |
| Self Forcing [100] | `(f_{θ_fake,n} - f_{Φ,n})/w`（`x̂^{θ,i}_{t_0} = G_θ(z_i; SG(x̂^{θ,<i}_{t_0}), c)`、`p_θ = ∏ p_θ(x̂^i | x̂^{<i}, c)`） | `x̂^θ_{t_0}` | `MSE(O_t, SG(O_t - O_s))` |
| LongLive [101] | `(f_{θ_fake} - f_Φ)/w_k`、`(x̂^{θ,k}_{t_n}, t_n)` で評価（`x̂^{θ,k}_{t_0} = G_θ(z_k; H_k, c_k)`、`W_{k+1} = Keep_{W,sink}(x̂^{θ,≤k}_{t_0})`、`H_{k+1}` は `c_{k+1} ≠ c_k` で `SG(KV_θ(W_{k+1}, c_{k+1}))`、`c_{k+1} = c_k` で `Keep_{W,sink}(H_k ⊕ K_k)`） | `x̂^{θ,k}_{t_0}` | `MSE(O_t, SG(O_t - O_s))` |
| Salt [102] | `Ψ^{t_n→b}_θ(x_{t_n})`（`Ψ^{t→r}_θ(x) = x - (t-r)v_θ(x,t,c)`、`b < r < t_n`、`K ∈ {2,4,8}`、`R^{low/ref}_f = z̄ z̄^T`、`‖z̄_{f,i}‖₂ = 1`、`L_align = (1/F_S²) Σ_{ij}[d_{f,ij} - δ]_+`、`d_{f,ij} = |R^{low}_f(i,j) - R^{ref}_f(i,j)|`） | `Ψ^{r→b}_θ(z_r)`、`z_r = Ψ^{t_n→r}_θ(x_{t_n})` | `L_DMD + λ^SC MSE(O_s, O_t) 1[K=8] + λ^align L_align 1[K∈{2,4}]` |
| SDXL-Lightning [12]（Adv） | `DDIM(x_{t_n}, t_n, t_{n-m}; θ)` | `Solver(x_{t_n}, t_n, t_{n-m}; Φ)` | `Adv(O_s, O_t | x_{t_n}, t_n, t_{n-m}, c) → Adv(O_s, O_t | t_{n-m}, c)` |
| ADD [13] | `x̂^θ_{t_0}`（`x_s = α_s x_0 + σ_s ε_s`、`x̂_{t_0} = f_θ(x_s, s)`、`x̂_{t_n} = α x̂_{t_0} + σ ε`、`ε ⊥ ε_s`） | `f_Φ(SG(x̂^θ_{t_n}), t_n)` | `Adv(O_s, x_{t_0}) + λ^ADD(t_n) MSE(O_s, O_t)` |
| LADD [14] | `{B_{Φ,j}(x_{t_n}(x̂^θ_{t_0}), t_n)}_j` | `{B_{Φ,j}(x_{t_n}(x̂^Φ_{t_0}), t_n)}_j` | `Adv(O_s, O_t)` |
| NitroFusion [103] | `B_Φ(x_{t*}(x̂^θ_{t_0}), t*)` | `B_Φ(x_{t*}(x̂^Φ_{t_0}), t*)`（`D_{t*} ⊂ D`） | `-Σ_{H∈D_{t*}} H(O_s)` |
| APT [104] | `x̂^θ_{t_0}`（`= z - v_θ(z, t_N, c)`） | `x_{t_0}`（`~ p_data`） | `Adv(O_s, O_t)`（判別器の `L_D^{R1} = ‖D(x_{t_0}) - D(x_{t_0} + σ_R ε)‖²`） |

表注（p.6）: `f_{Φ,n}` と `f_{θ_fake,n}` は `(x̂^θ_{t_n}, t_n)` でのクリーン予測（バッチ添字 j も同様）。教師と補助の重みは固定。SiD・SiDA・SIM は入力微分を保持する。stop-gradient 付き MSE では `O_t = x̂^θ_{t_0}` で `O_s` は補正項。SwiftBrush と v2 はノイズ残差 `ε_Φ,n - ε_θfake,n = (α_{t_n}/σ_{t_n})(f_θfake,n - f_Φ,n)` を `w_VSD` で重み付け。CausVid は重みなしの逆 KL 補正を示し、Wan 実装は正規化した差分を使う（DMD2・Self Forcing も同様で `w = ‖O_t - f_Φ‖₁/d`）。LongLive は `w_k = ‖O_t - f_Φ‖₁/d`、eDMD は `w_k = ‖O_t - f_Φ^PT‖₁/d`。SiD は `(λ_1^SiD, λ_2^SiD) = (1-ρ, 1) w_t/σ_t⁴`、SiDA は `(λ_{1,j}, λ_{2,j}) = (1-ρ, 1) λ_sid q_j`（ρ はバイアス補正の重み、`Adv_B` は偽サンプルと空間判別器出力にわたる生成器損失の平均）。VA-TDM は `a_{τ|r} = (1-τ)/(1-r)`、`b²_{τ|r} = τ² - a²_{τ|r} r²`、`v^A_τ = (y_τ - x̂_0)/τ`、`v^B_τ = ȧ_{τ|r} x_r + (ḃ_{τ|r}/b_{τ|r})(y_τ - a_{τ|r} x_r)`、`v̄_{θ,τ}` は固定の外側測度を使い `v̄^F_{θ,τ} = E[v^F_τ | y_τ]`、`(π_A, π_B) = (λ_m, 1-λ_m)`。SwiftBrush v2 は `C(x, c) = <E_image(Decode(x)), E_text(c)>`。`Keep_{W,sink}` は LongLive の局所窓とフレームシンクを保持する。Salt は 2→4 と 4→8 の参照 rollout を使い `L_DMD = MSE(O_t, SG(O_t - Δ_DM))`（`Δ_DM` は stop-gradient 付き補正）。APT の `L_D^{R1}` は判別器を正則化する。SDXL-Lightning は微調整時に判別器から初期ノイズ条件を外し、テキスト条件は両段階で保持。1 ステップ版は両者の x_0 予測を判別器の時刻に再ノイズ化する。

#### 3.2 Consistency Training（p.7, Table 3）

蒸留は教師がターゲットを供給するが、その計算コストが増え、2 つのモデルを GPU メモリに載せる必要がある。CT [23] は同じ摂動を共有するノイズ付きデータ点のペアから学習する。分散爆発（VE）のパラメータ化では、スコアはデータとノイズ状態で `∇ log p(x_{t_n}) = -E[(x_{t_n} - x)/σ²_{t_n} | x_{t_n}]` と書け（式 12）、条件付き摂動スコアは `-(x_{t_n} - x)/σ²_{t_n}`。CT は隣接ノイズレベルで同じ x とノイズ ε を使う（式 13）。

- iCT [78]: 停止ターゲットに現在のネットワーク重みを使い、pseudo-Huber 距離を採用（式 14）。ノイズスケジュールを調整し離散化区間数を学習中に増やし、隣接ペアを `λ(σ_{t_n}) = 1/(σ_{t_{n+1}} - σ_{t_n})` で重み付ける。
- TCM [24]: 1 ステップ生成のため学習を切り詰めた時間範囲に制限。ECT [25]: 事前学習済み拡散モデルから開始し適応重みを使う。SCT [126]: 段階的チューニングでターゲット分散と離散化誤差を減らす。sCM [121]: 連続時間アプローチで、三角関数パス上の正規化タンジェントターゲットを構成する。
- Shortcut モデル [122]: 要求ステップ幅 d に条件付け、1 回の大きな更新を 2 回の小さな更新に一致させる（式 15）。`d>0` かつ `t+2d ≤ 1` で `s_target = ½[f_θ(x_t,t,d) + f_θ(x'_{t+d}, t+d, d)]`、`x'_{t+d} = x_t + d f_θ(x_t,t,d)`。訓練は `d ∈ {1/128, 1/64, …, 1/2, 1}` から有効な幅をサンプルし、d=0 の枝は flow matching。
- MeanFlow [123]: 区間平均速度を直接学習し、区間長を掛けて有限更新とする。Improved MeanFlow [124]: 学習中は瞬間速度を教師し、ガイダンスに条件付ける。平均速度ターゲットのコストと条件付けから各種変種が生まれた: Euler Mean Flows [130]（全微分を有限差分で近似）、Kim ら [131] と Hsu & Wood [132] のカリキュラム（易しい速度・離散 consistency ターゲットから学ぶ）、Decoupled MeanFlow [133]（終点時刻の条件付けを最終 Transformer ブロックに限定）。
- 別の量を合わせる目的: Inductive Moment Matching [125]（分布モーメント）、Flow Map Matching [127]（確率的補間子から 2 時刻写像の目的を導出）、AYT [128]（特徴空間で consistency タンジェントを整列）、TD diffusion [129]（隣接時刻の離散差分を関連づける）。

##### Table 3: Consistency Training の概観（p.8, Table 3）

| モデル | 前処理（要点） | 損失 |
|---|---|---|
| CT [23] | `x_{t_n} = x_0 + σ_{t_n} ε`、`x_{t_{n-m}} = x_0 + σ_{t_{n-m}} ε` | `λ^CM(t_n) MSE(f_θ(x_{t_n}, t_n), f_{θ^-}(x_{t_{n-m}}, t_{n-m}))` |
| iCT [78] | 同上、`λ^iCT(t_n) = 1/(σ_{t_n} - σ_{t_{n-m}})` | `λ^iCT(t_n) d_c(f_θ(x_{t_n}, t_n), f_{SG(θ)}(x_{t_{n-m}}, t_{n-m}))` |
| TCM [24] | 同上 | `t_{n-m} < t'` の場合と否の場合で分岐した `λ^TCM(t_n) d(f_θ(x_{t_n}, t_n), SG(f_{θ^-}(x_{t_{n-m}}, t_{n-m})))`（OCR は両枝を同一表記。OCR 原文に従う） |
| ECT [25] | `θ ← Φ`、`Δ = f_θ(x_{t_n}, t_n) - SG(f_θ(x_{t_{n-m}}, t_{n-m}))`、`λ^ECT = w̄(t_n)/(‖SG(Δ)‖² + c²)^p` | `λ^ECT(t_n, Δ) MSE(f_θ(x_{t_n}, t_n), f_{SG(θ)}(x_{t_{n-m}}, t_{n-m}))` |
| sCM [121] | `x_t = cos(t) x_0 + sin(t) z`、`z ~ N(0, σ_d² I)`、`g_t = cos(t) ḟ_{θ^-}`、`g̃_t = g_t/(‖g_t‖ + c_tan)` | `(e^{w_η(t)}/D) ‖F_θ(x_t/σ_d, t) - SG(F^-_t + g̃_t)‖² - w_η(t)` |
| Shortcut [122] | `x_t = (1-t)ε + t x_0`、`t+2d ≤ 1`、`x'_{t+d} = x_t + d f_θ(x_t,t,d)`、`s_target = ½[f_θ(x_t,t,d) + f_θ(x'_{t+d}, t+d, d)]` | `MSE(f_θ(x_t, t, 2d), SG(s_target))`、`L_{d=0} = MSE(f_θ(x_t, t, 0), x_0 - ε)` |
| MeanFlow [123] | `z_{t_n} = (1-t_n)x_0 + t_n ε`、`v = ε - x_0`、`r = t_{n-m}`、全微分 `du/dt_n = (∂_z u)v + ∂_{t_n} u`（r 固定） | `λ^MF(t_n, r) MSE(u_θ(z_{t_n}, r, t_n), SG(v - (t_n - r) d u_θ/dt_n))` |
| iMF [124] | 同上、`V_θ = u_θ + (t_n - r) SG(D^v_{t_n} u_θ)`、`v_θ = u_θ(z_{t_n}, t_n, t_n)` | `λ^iMF(t_n, r) MSE(V_θ, v)` |
| IMM [125] | `X, X' ~ p^θ_{s|t_n}`、`Y, Y' ~ p^θ_{s|r}`（i.i.d.）、`s ≤ r < t_n` | `λ^IMM(s, t_n) E[k(X,X') + k(Y,Y') - 2k(X,Y)]` |
| SCT [126] | 自己正規化重み `π_i = q_{t_n}(x_{t_n}|x^i_0)/Σ_j q_{t_n}(x_{t_n}|x^j_0)`、`ε^VR = Σ_i π_i (x_{t_n} - α x^i_0)/σ`、`x_{t_{n-m}}` は `ε^VR` による DDIM 型更新 | `λ^SCT(t_n) MSE(f_θ(x_{t_n}, t_n), f_{θ^-}(x_{t_{n-m}}, t_{n-m}))` |
| FMM (direct) [127] | `I_t = α_t x_0 + β_t x_1 + γ_t z`、`Z = f_θ(I_t, t, s)`、`f_θ(x, s, s) = x` | `λ^FMM(s,t)[MSE(∂_t f_θ(Z, s, t), İ_t) + MSE(f_θ(Z, s, t), I_t)]` |
| AYT [128] | `x_{t_n}` 等は CT と同じ、`φ = argmin E MSE(φ_i(T^i_a(x)), a)` | `λ^AYT(t_n) MSE(φ(f_θ(x_{t_n}, t_n)), φ(SG(f_{θ^-}(x_{t_{n-m}}, t_{n-m}))))` |
| TD diffusion [129] | `e_n = x_0 - f_θ(x_{t_n}, t_n)`、`e_{n-1} = x_0 - f_{θ^-}(x_{t_{n-1}}, t_{n-1})`、`δ_n = A_n e_n - A_{n-1} e_{n-1}`、`A_n = α_{t_{n-1}}(1 - α²_{t_n}/α²_{t_{n-1}})/(1 - α²_{t_n})`（`n ≥ 2`） | `‖δ_n‖² + λ^DDPM(t_n) A_n² MSE(f_θ(x_{t_n}, t_n), x_0)` |
| Euler Mean Flows [130] | `r = t_{n-m}`、`Δ = t_n - r`、`h > 0`、`z' = z_{t_n} - h SG(u_θ(z_{t_n}, t_n, t_n))`、`0 ≤ Δ ≤ h` の場合は別枝、有限差分 `δ_h u` | `MSE(u_θ(z_{t_n}, r, t_n), v + (t_n - r - h) SG(δ_h u))`、`L_{r=t_n} = MSE(u_θ(z_{t_n}, t_n, t_n), v)` |
| MF curriculum [131] | `ρ_k = 1 - k/K`、`β_k(Δ) = 1 - ρ_k + λ ρ_k (1 - Δ)`、`Δ = t_n - r`、`λ^{-1} = E[1 - Δ]` | `E_{t_n ~ p_acc} α(t_n) MSE(u_θ(z_{t_n}, t_n, t_n), v) + E_{r<t_n} β_k(t_n - r) L_MF` |
| Discrete MF [132] | `q > 1`、`b_0 = v`、`b_{K-1} = SG(v - (t_n - r) D^v u_θ)`、`χ(t) = t/(1-t)`、`δ_i = t_n - χ^{-1}(χ(t_n) - (χ(t_n) - χ(r))/q^i)` | `b_i = (v δ_i + (t_n - r) SG(u_θ(z_{t_n} - v δ_i, r, t_n - δ_i)))/(δ_i + t_n - r)`、`MSE(u_θ(z_{t_n}, r, t_n), b_i)` |
| Decoupled MF [133] | `u_θ(z_{t_n}, r, t_n) = Decoder_θ(Encoder_θ(z_{t_n}, t_n), r)`、`R = u_θ - v + (t_n - r) SG(D^v u_θ)` | `E_{r<t_n}[log(1 + e^{-a_η(r,t_n)} MSE(R, 0)) + ½ a_η(r, t_n)]`、`L_Cauchy = E_{t_n}[log(1 + e^{-a_η(t_n,t_n)} MSE(u_θ(z_{t_n}, t_n, t_n), v))]` |

sCM 脚注（p.8）: TrigFlow では `f_{θ^-}(x_t, t) = cos(t) x_t - σ_d sin(t) F^-_t`、`θ^- = SG(θ)`。学習パス上で `ḟ_{θ^-} = cos(t)(ẋ_t - σ_d F^-_t) - sin(t)(x_t + σ_d Ḟ^-_t)`、`Ḟ^-_t = JVP_{(ẋ_t/σ_d, 1)} F_{θ^-}(x_t/σ_d, t)`。consistency training では `ẋ_t = cos(t) z - sin(t) x_0`。損失は標本次元 D、学習する対数重み `w_η(t)`、タンジェント正規化定数 `c_tan > 0` を使う。任意のウォームアップは `ḟ_{θ^-}` の第 2 項に 0 から 1 へ増える係数を掛ける。

#### 3.3 Sampling Methods（p.7-10, Table 4）

DDIM [43] は決定的な逆軌道を離散化する。評価予算が小さいと、時間格子と格子点間の軌道近似の両方が品質を左右する。

- **3.3.1 Accelerated Sampling**: Table 4 で `t_{n-m} < t_n`、`t_λ` は `λ_t` の逆関数、`f_θ` はクリーン予測。Heun は Euler 予測子を 2 回目の評価で補正する。DPM-Solver [72] は拡散 ODE の線形部分を解析的に積分し、ノイズ予測を half-log-SNR 時間 `λ_t = log(α_t/σ_t)` に沿って展開する（式 16: `x_{t_{n-m}} = (α_{t_{n-m}}/α_{t_n}) x_{t_n} - α_{t_{n-m}} Σ_{i=0}^{k-1} ε^(i)_θ(x_{λ_{t_n}}, λ_{t_n}) ∫ e^{-λ}(λ - λ_{t_n})^i/i! dλ + O(|h|^{k+1})`、`h = λ_{t_{n-m}} - λ_{t_n}`、k はソルバ次数）。DDIM は DPM-Solver の 1 次形式に相当する。DPM-Solver++ [26] はガイド付きサンプリングで DPM-Solver より有利。UniPC [27] は任意の DPM 系サンプラの後に追加評価なしで精度を上げる統一コレクタ（UniC）を導入し、副産物として任意次数の統一予測子（UniP）を導出する。UniP-2 は先行ステップの `s_1 = t_{n+m} > t_n` のキャッシュ評価を使い、履歴がなければ 1 次更新から始める。AMED [28] は軌道の低次元構造に基づき、各積分区間の平均更新方向 `F̄_{t,r} = (1/(r-t)) ∫_t^r F_θ(x_a, a) da`（式 17）を近似する軽量予測子を、デノイザを固定し中間評価 1 回で学習する。
  - タイムステップ最適化: OTS [144] は固定ソルバのタイムステップを信頼領域法で離散化誤差を最小化して選ぶ。GITS [145] は KDE [146] でデノイズ軌道の「線形-非線形-線形」形状を説明し、動的計画法で配置する。Align Your Steps（AYS）[134] は時間格子をモデルとサンプラと同時に最適化する。Wu ら [135]（PCS）は推論格子を学習時のタイムステップに接続する。Spectral schedules [141] は画像スペクトルからノイズ範囲を選び、Q-Sched [142] は固定の量子化デノイザの更新係数を較正する。
  - 区間積分の変更: Secant integration [137] は内部の教師評価から区間平均微分を学習、LTC-Accel [138] は隣接遷移から増分を推定、FDPMSolver [139] は前方評価の近似で先読み補正を与える、TADA [136] は運動量変数で力学状態を拡張、GeoRK2 [140] は特徴共分散を 2 次更新に組み込む。Collocation [143] はソルバが近似スコアしか持たない場合の積分境界を与える（理論）。
- **3.3.2 Parallel Sampling**: DSNO [29] は拡散 ODE 軌道を複数時刻分 1 回のネットワークパスで予測する neural operator を学習する。ParaDiGMS [30] は基底ソルバを保ち、暫定ノイズ除去状態のバッチ上で反復する。SRDS [31] は粗い解で軌道を初期化し、区間を並列に精緻化して端点を補正する（Parareal 反復）。StreamDiffusionV2 [147] はブロックスケジューリング・ローリング KV キャッシュ・マルチ GPU パイプライン化を協調させ、初フレーム遅延とフレーム期限および定常スループットを軸に設計されている。時間方向の KV キャッシュは動画チャンク間で注意コンテキストを保ち、ノイズレベル間の特徴キャッシュは軌道内でデノイザ計算を再利用する。

##### Table 4: Sampling Methods の概観（p.9, Table 4。原本画像で確認）

| モデル | 前処理（要点） | 逆過程（要点） |
|---|---|---|
| DDIM [43] | `x_{t_n}` | `x_{t_{n-m}} = α_{t_{n-m}}(x_{t_n} - σ_{t_n} ε_θ)/α_{t_n} + σ_{t_{n-m}} ε_θ(x_{t_n}, t_n)` |
| Heun [44] | `α_t = 1`、`x̂_{t_{n-m}} = x_{t_n} - ε_θ(x_{t_n}, t_n)(σ_{t_n} - σ_{t_{n-m}})` | `σ_{t_{n-m}} > 0` のとき `x_{t_{n-m}} = x_{t_n} - ½[ε_θ(x̂_{t_{n-m}}, t_{n-m}) + ε_θ(x_{t_n}, t_n)](σ_{t_n} - σ_{t_{n-m}})`、`σ_{t_{n-m}} = 0` のとき `x̂_{t_{n-m}}` |
| DPM-Solver-2 [72] | `λ_{t_n} = log(α/σ)`、`h = λ_{t_{n-m}} - λ_{t_n}`、`s_1 = t_λ(λ_{t_n} + r_1 h)`、`r_1 = 0.5` | `û = (α_{s_1}/α_{t_n}) x_{t_n} - σ_{s_1}(e^{r_1 h} - 1) ε_θ(x_{t_n}, t_n)`、`x_{t_{n-m}} = (α_{t_{n-m}}/α_{t_n}) x_{t_n} - σ_{t_{n-m}}(e^h - 1) ε_θ(û, s_1)` |
| DPM-Solver++(2S) [26] | 同上、`f_θ(x,t) = (x - σ_t ε_θ)/α_t` | `û = (σ_{s_1}/σ_{t_n}) x_{t_n} - α_{s_1}(e^{-r_1 h} - 1) f_θ(x_{t_n}, t_n)`、`D = (1 - 1/(2r_1)) f_θ(x_{t_n}, t_n) + 1/(2r_1) f_θ(û, s_1)`、`x_{t_{n-m}} = (σ_{t_{n-m}}/σ_{t_n}) x_{t_n} - α_{t_{n-m}}(e^{-h} - 1) D` |
| UniP-2 [27] | `s_1 = t_{n+m}`（履歴）、`r_1 = (λ_{t_{n+m}} - λ_{t_n})/h < 0`、`a_1 = (e^h - 1 - h)/(h B(h))` | `x_{t_{n-m}} = (α_{t_{n-m}}/α_{t_n}) x_{t_n} - σ_{t_{n-m}}(e^h - 1) ε_θ(x_{t_n}, t_n) - σ_{t_{n-m}} B(h) a_1 D_1/r_1`（`D_1 = ε_θ(x_{s_1}, s_1) - ε_θ(x_{t_n}, t_n)`） |
| AMED [28] | `α_t = 1`、`(s_n, c_n) = g_ψ(B_θ(x_{t_n}, t_n), t_n, t_{n-m})`、`t_{n-m} < s_n < t_n` | `x_{s_n} = x_{t_n} + (s_n - t_n) ε_θ(x_{t_n}, t_n)`、`x_{t_{n-m}} = x_{t_n} + (t_{n-m} - t_n) ε_θ(x_{s_n}, s_n)`（OCR・画像とも一部不鮮明のため中間点を介した 2 段更新という構造のみ記載） |
| AYS [134] | 残差 `R_t = f_cont(X_{0:t}, t) - f_disc(X_{0:t}; T)` | `T* = argmin_T Σ_i ½ E ∫_{t_{i-1}}^{t_i} ‖R_t‖²/g(t)² dt` |
| PCS / PCS+ft [135] | `m_j ~ Bern(s_j)`、`0 ≤ s_j ≤ 1`、`‖s‖₁ ≤ K`、`θ*(m) = θ_0`（PCS） | `x_{t_{i-1}} = Solver(x_{t_i}, t_i, t_{i-1}; θ)`、`t_i ∈ T*`、`s* = argmin_s E_m d(G_{θ*(m)}(z; m), G_{θ_0}(z; 1))`、PCS+ft は `θ*(m) = argmin_θ E_{t~m} λ(t) MSE(ε_θ(x_t, t), ε)` |
| TADA [136] | `X_t = (x^(0)_t, …, x^(N-1)_t)`、`y_t = r_t^T X_t`、`r_t = Σ_t^{-1} μ_t/(μ_t^T Σ_t^{-1} μ_t)`、`σ²_{eff,t} = (μ_t^T Σ_t^{-1} μ_t)^{-1}`、`f_θ(y, σ) = D^VE_θ(y, σ)` | `ẋ^(j)_t = x^(j+1)_t`（`0 ≤ j < N-1`）、`ẋ^(N-1)_t = N!/(1-t)^N [f_θ(y_t, σ_{eff,t}) - Σ_{j=0}^{N-1} (1-t)^j/j! x^(j)_t]` |
| Secant integration [137] | `u ~ U(t_{n-m}, t_n)`、`x̂_u = x_{t_n} + (u - t_n) S_{SG(θ)}(x_{t_n}, t_n, u)`、`L = MSE(S_θ(x_{t_n}, t_n, t_{n-m}), Φ(x̂_u, u; φ))` | `x_{t_{n-m}} = x_{t_n} + (t_{n-m} - t_n) S_θ(x_{t_n}, t_n, t_{n-m})` |
| LTC-Accel [138] | `Δ_n = x_{t_{n-m}} - x_{t_n}`、`γ_n = (ϱ(t_{n-m}) - ϱ(t_n))/(ϱ(t_n) - ϱ(t_{n+m}))` | `ŵ_n = Δ_n^T Δ_{n+m}/(γ_n ‖Δ_{n+m}‖²)`（較正）、`x̂_{t_{n-m}} = x_{t_n} + ŵ_n γ_n Δ_{n+m}` |
| F-DPMSolver [139] | `x_{t_n}`、`ρ_n = σ_{t_{n-m}}/σ_{t_n}` | `x̂_{t_{n-m}} = DDIM(x_{t_n}, t_n, t_{n-m}; θ)`、`x_{t_{n-m}} = ρ_n x_{t_n} + (α_{t_{n-m}} - ρ_n α_{t_n}) f_θ(x̂_{t_{n-m}}, t_{n-m})` |
| GeoRK2 [140] | `P_n = U_n U_n^T`、`h_m = P_n(h_n + (Δt/2) v_n)`、`v_m = (B(h_m) - h_m)/Δt` | `h_p = P_n(h_n + Δt v_m)`、`h_{n+1} = h_p - λ Ḡ_n^{-1}(h_p - B(h_p))` |
| Spectral schedules [141] | `κ_t = κ_max^t κ_min^{1-t}`、`μ_F = N_f + (1-N_f)t`、`μ_P = F^{-1}_{x_0}(1-t)`、`λ_{F/P} = -log κ_t - log Ψ̃_{x_0}(μ_{F/P})`、`F_{x_0}(q) = ∫_1^q Ψ̃ du/∫_1^{N_f} Ψ̃ du` | `λ_t = ¼(λ_F + λ_P)`、`α²_t = sigmoid(2λ_t)`、`σ²_t = sigmoid(-2λ_t)` |
| Q-Sched [142] | `ε^Q_n = ε^Q_θ(x_{t_n}, t_n)`、`0 ≤ s' ≤ t_{n-m} < t_n`、`c* = argmin_c E[L_TC(G^c(z)) + k L_IQ(G^c(z))]` | `x̃_0 = (c^x_n x_{t_n} - σ_{t_n} c^ε_n c^Q_n)/α_{t_n}`、`η_n = sqrt(1 - α²_{t_{n-m}}/α²_{s'})`、`x_{t_{n-m}} = (α_{t_{n-m}}/α_{s'})(α_{s'} x̃_0 + σ_{s'} c^ε_n c^Q_n) + η_n z` |
| Collocation (theory) [143] | `H = t_n - t_{n-m}`、`Φ_rev(x, s) = -Φ(x, t_n - s; θ)`、`0 ≤ c_j ≤ H`、Lagrange 基底 `ℓ_j`、`A_ij = ∫_0^{c_j} ℓ_i ds`、`X^(0) = x_{t_n} 1^T` | `X^(k+1) = x_{t_n} 1^T + F_c(X^(k)) A`、`x̂_{t_{n-m}} = x_{t_n} + Σ_j Φ_rev(X^(K)_{:,j}, c_j) ∫_0^H ℓ_j(s) ds` |

#### 3.4 Denoising Network Design（p.10）

1 回の前向き評価の仕事を減らす。主な手段は注意の改変、活性の再利用、量子化、プルーニング。潜在拡散 [109] はデノイザが扱う空間位置数を減らす。U-DiT [33] はトークンダウンサンプリング付きの U 字型 Transformer で高解像度の注意コストを下げる。

- **3.4.1 効率的注意**: 標準の自己注意は潜在トークン数に二乗でスケールする。SANA [148] は線形注意 [149] と 32× 空間圧縮のオートエンコーダを組み合わせ、トークン数と注意コストを下げる。Diffusion-RWKV [32] は再帰的 RWKV ブロックをデノイザに適用、DiM [34] は Mamba 状態空間層を適用して複数方向にパッチ列を走査し 2 次元の文脈を捉える。Sparse Video-Gen [152] は空間的または時間的な注意パターンを持つヘッドを特定する。Sparse VideoGen2 [153] は意味的に似たトークンをグループ化・並べ替えて疎演算が連続ブロックになるようにする（GPU 実行向け）。Radial Attention [154] は時空間減衰からパターンを構成する。RAPID [155] は注意ブロックの重要度をノイズ除去ステップ間で引き継ぎ疎性情報を再利用する。
- **3.4.2 キャッシュ**（Figure 6, p.10）: DeepCache [35] は完全なデノイザ呼び出しの U-Net 中間特徴を保存し、隣接ステップでは浅い経路を更新して深い特徴を再利用する。Faster Diffusion [36] はエンコーダ特徴のステップ間変化が緩やかなことを利用し、エンコーダ評価を飛ばしてデコーダが複数ステップを並列処理できるようにする。DiT ではブロック l の出力 `x^l_{t_n}` を保存すれば後のステップでそのブロックを再実行せず再利用できる。FORA [157] は注意と MLP 出力を固定間隔で更新、L2C [158] はステップごとにスキップする層を学習、ToCa [159] はトークン感度で層内の再利用対象を選択、BWCache [160] は Transformer ブロックごとに再利用を判断する。再利用が品質上高くつくタイミングを決めるのが更新シグナルで、AdaCache [161] は動画モーションで更新間隔を調整、TeaCache [162] と MagCache [163] はそれぞれ時刻変調入力の変化と相対残差の大きさを測り、SenCache [156] は潜在とタイムステップ両方の変化への感度を推定する。TaylorSeer [164] は有限差分微分で活性を外挿し、再利用対象そのものを変える。ARCache [165] は自己回帰動画で生成履歴を使って更新と残差補正を導く。
- **3.4.3 量子化とプルーニング**: 1.58-bit FLUX [37] は FLUX.1-dev の重みを三値集合 `{-1, 0, +1}`（名目情報量 `log₂3 ≈ 1.58` bit/重み）に制約する。高解像度では細部が劣化しうる。VDMini [166] は浅いブロックをプルーニングし、動きのため深い層を保持して敵対学習を使う。LD-Pruner [38] は潜在統計の変化で演算子をスコアリングして構造化プルーニングする。Q-Diffusion [39] は拡散タイムステップをまたいで事後学習量子化を較正する。SVDQuant [167] は外れ値を高精度の低ランク分岐に吸収し、Nunchaku で 4 ビット分岐と融合実行する。SageAttention2 [168] は注意内の行列積も量子化し、query-key 積を INT4、attention-weight と value の積を FP8 で計算し、平滑化と累積の補正を併用する。

### 実験設定

本論文は新規実験を行わず、公開済みの結果を評価プロトコルごとに再掲する（p.11-12）。

| パネル | データ・モデル | 出典 | 指標・プロトコル | 比較対象 |
|---|---|---|---|---|
| (a) | ImageNet 256×256、クラス条件付き 1 評価 | Geng ら [124] Table 2 | FID は 50K 生成画像で計算、生成器 GFLOPs はトークナイザのデコーダを除く（p.12） | MF（B/2, M/2, L/2, XL/2）と iMF（同） |
| (b) | SDXL、COCO 2014 検証プロンプト 10K | Yin ら [79]（DMD2）Table 2 | 全体 FID は 512×512 にリサイズした生成画像と対応する 10K 実画像を比較。patch FID は 299×299 の中央クロップに FID を適用（DMD2 準拠）。CLIP は OpenCLIP-G（DMD2 準拠）。計算コストは DMD2 のネットワーク前向きパス数の勘定を保持（p.11-12） | LCM-SDXL, SDXL-Turbo, SDXL-Lightning, DMD2, SDXL（CFG=6 / 8、100 パス） |
| (c) | ImageNet 256×256 潜在拡散モデル、CFG=2.0、各設定 50K サンプル | Sabour ら [134]（AYS）Table 1 | NFE = 10 / 20 / 30 で FID・sFID・IS。NFE は元のサンプラの関数評価回数（p.12） | 各種サンプラ×{EDM, Uniform, AYS, LogSNR} スケジュール |
| (d) | Wan 2.1 / [[wiki/entities/cogvideox|CogVideoX]] / LTX-Video、VBench の全プロンプト、各バックボーン 50 ステップスケジュール | Haghighi & Alahi [156]（SenCache）Table 1 | NFE・キャッシュ比・LPIPS・PSNR・SSIM | TeaCache / MagCache / SenCache |
| (e) | 短尺動画 VBench、H100 1 枚 | Huang ら [100]（Self Forcing）Table 1 | FPS・初フレーム遅延・VBench Total / Quality / Semantic | LTX-Video, Wan2.1, SkyReels-V2, MAGI-1, CausVid, NOVA, Pyramid Flow, Self Forcing |
| (f) | 30 秒動画 VBench-Long、H100 1 枚 | Yang ら [101]（LongLive）Table 3 | FPS・VBench-Long Total / Quality / Semantic。LongLive の公式プロンプトとクリップ分割のプロトコルに従う（p.12） | SkyReels-V2, FramePack, Self Forcing, LongLive |

指標の定義（p.11-12）: FID は Inception 特徴空間での実画像と生成画像のガウス統計の比較（低いほど良い）。sFID は中間の空間特徴を使い細かな空間統計を捉える。IS は確信的なクラス予測と周辺クラス分布の多様性を組み合わせる（高いほど良い）。patch FID は 299×299 中央クロップへの FID。CLIP は共有特徴空間での画像-テキスト類似度。LPIPS は学習特徴空間での知覚距離、PSNR は画素再構成誤差を対数尺度で表す、SSIM は輝度・コントラスト・構造の比較（低 LPIPS・高 PSNR/SSIM ほど忠実）。VBench は評価次元ごとに生成品質と意味整合を分け [176]、VBench-Long（VBench++）は長尺動画に拡張する [177]。動画ストリーミングではスループットは生成 FPS、初フレーム遅延は最初の応答までの時間。パネル (e)(f) は各研究が報告した単一 H100 の測定を使う。比較表の値は異なる論文由来で、パネル間・パネル内の訓練・評価条件が揃っていない点に注意（論文も各パネルで出典とプロトコルを明記している）。

### 主結果

以下は Table 5 全パネルの転記。PDF 原本の pdftotext で小数値の一致を確認した（p.11-12）。

#### (a) ImageNet 256×256 の 1 評価（Geng ら [124], Table 2 由来）（p.11, Table 5(a)）

| 構成 | Params (M) | GFLOPs | FID↓ | IS↑ |
|---|---|---|---|---|
| MF-B/2 | 131 | 23.1 | 6.17 | 208.0 |
| MF-M/2 | 308 | 54.0 | 5.01 | 252.0 |
| MF-L/2 | 459 | 80.9 | 3.84 | 250.9 |
| MF-XL/2 | 676 | 119.0 | 3.43 | 247.5 |
| iMF-B/2 | 89 | 24.9 | 3.39 | 255.3 |
| iMF-M/2 | 174 | 49.9 | 2.27 | 257.7 |
| iMF-L/2 | 409 | 116.4 | 1.86 | 276.6 |
| iMF-XL/2 | 610 | 174.6 | 1.72 | 282.0 |

（p.11, Table 5(a)）

本文の読み（p.12）: 全 8 構成が 1 回のネットワーク評価。iMF は瞬間速度を教師し、推論では平均速度更新を保つ。同程度のパスあたりコストで iMF-M/2 は 49.9 GFLOPs で FID 2.27、MF-M/2 は 54.0 GFLOPs で 5.01。iMF を L/2 から XL/2 にスケールすると 1 評価で FID 1.86 → 1.72、パスあたりコストは 116.4 → 174.6 GFLOPs。

#### (b) SDXL / COCO 2014 10K プロンプト（Yin ら [79], Table 2 由来）（p.11, Table 5(b)）

| 手法 | 前向きパス数 | FID↓ | patch FID↓ | CLIP↑ |
|---|---|---|---|---|
| LCM-SDXL | 1 | 81.62 | 154.40 | 0.275 |
| LCM-SDXL | 4 | 22.16 | 33.92 | 0.317 |
| SDXL-Turbo | 1 | 24.57 | 23.94 | 0.337 |
| SDXL-Turbo | 4 | 23.19 | 23.27 | 0.334 |
| SDXL-Lightning | 1 | 23.92 | 31.65 | 0.316 |
| SDXL-Lightning | 4 | 24.46 | 24.56 | 0.323 |
| DMD2 | 1 | 19.01 | 26.98 | 0.336 |
| DMD2 | 4 | 19.32 | 20.86 | 0.332 |
| SDXL, CFG=6 | 100 | 19.36 | 21.38 | 0.332 |
| SDXL, CFG=8 | 100 | 20.39 | 23.21 | 0.335 |

（p.11, Table 5(b)）

本文の読み（p.12）: 1 パスのモデルのうち DMD2 の全体 FID が最小（19.01）、SDXL-Turbo の CLIP が最大（0.337）。DMD2 を 4 パスにすると patch FID が 6.12 ポイント下がる（26.98 → 20.86、再計算一致）一方、全体 FID は 19.01 → 19.32 に変わる。4 パスの DMD2 は CFG 6 の SDXL 教師と CLIP 整合が同じ 0.332（100 パスに対し 4 パス）。

#### (c) ImageNet 256×256、CFG=2.0（Sabour ら [134], Table 1 由来）（p.11, Table 5(c)）

| サンプラ | スケジュール | FID↓ (NFE=10) | sFID↓ (10) | IS↑ (10) | FID↓ (NFE=20) | sFID↓ (20) | IS↑ (20) | FID↓ (NFE=30) | sFID↓ (30) | IS↑ (30) |
|---|---|---|---|---|---|---|---|---|---|---|
| Stochastic DDIM | EDM | 66.71 | 126.92 | 25.04 | 17.42 | 49.89 | 152.74 | 9.85 | 26.15 | 242.81 |
| Stochastic DDIM | Uniform | 24.48 | 67.96 | 112.53 | 9.32 | 22.65 | 256.27 | 8.41 | 13.67 | 299.44 |
| Stochastic DDIM | AYS | 23.13 | 64.37 | 118.61 | 8.96 | 19.78 | 264.98 | 8.29 | 11.65 | 304.37 |
| SDE-DPM++(2M) | EDM | 8.48 | 21.83 | 214.49 | 7.05 | 8.17 | 307.41 | 7.55 | 6.58 | 325.78 |
| SDE-DPM++(2M) | Uniform | 8.47 | 13.36 | 243.09 | 7.63 | 11.02 | 282.77 | 7.14 | 8.59 | 305.57 |
| SDE-DPM++(2M) | AYS | 6.11 | 8.48 | 281.44 | 6.79 | 5.93 | 322.92 | 7.28 | 5.48 | 330.01 |
| ER-SDE-Solver 1 | EDM | 17.78 | 35.25 | 147.57 | 6.99 | 12.70 | 255.69 | 6.20 | 8.51 | 282.52 |
| ER-SDE-Solver 1 | Uniform | 8.79 | 18.33 | 222.93 | 6.25 | 8.19 | 280.74 | 6.09 | 6.56 | 293.47 |
| ER-SDE-Solver 1 | AYS | 8.36 | 15.91 | 266.44 | 6.06 | 7.28 | 282.06 | 5.87 | 5.97 | 295.40 |
| ER-SDE-Solver 2 | EDM | 7.36 | 14.19 | 231.46 | 5.58 | 6.33 | 290.80 | 5.85 | 5.69 | 299.12 |
| ER-SDE-Solver 2 | Uniform | 5.28 | 6.19 | 277.57 | 5.56 | 5.55 | 295.69 | 5.72 | 5.50 | 300.25 |
| ER-SDE-Solver 2 | AYS | 5.38 | 6.24 | 275.35 | 5.45 | 5.19 | 297.78 | 5.71 | 5.16 | 301.79 |
| ER-SDE-Solver 3 | EDM | 6.94 | 13.01 | 237.70 | 5.58 | 6.13 | 292.75 | 5.87 | 5.61 | 299.33 |
| ER-SDE-Solver 3 | Uniform | 5.13 | 6.08 | 277.65 | 5.52 | 5.57 | 295.94 | 5.71 | 5.48 | 301.52 |
| ER-SDE-Solver 3 | AYS | 5.28 | 6.10 | 275.80 | 5.47 | 5.17 | 298.05 | 5.73 | 5.14 | 302.40 |
| DDIM (ODE) | Uniform | 7.57 | 14.53 | 224.50 | 5.39 | 7.08 | 273.33 | 5.23 | 5.87 | 283.27 |
| DDIM (ODE) | AYS | 6.96 | 12.21 | 226.25 | 5.09 | 12.21† | 273.94 | 4.99 | 5.53 | 283.37 |
| DPM++(2M) | LogSNR | 4.82 | 6.83 | 252.71 | 4.81 | 5.41 | 287.20 | 4.98 | 5.22 | 288.81 |
| DPM++(2M) | AYS | 4.31 | 6.64 | 260.32 | 4.70 | 5.34 | 284.17 | 4.96 | 5.15 | 290.65 |

（p.11, Table 5(c)）† Sabour ら Table 1 は DDIM (ODE) + AYS の sFID として NFE 10 と 20 の両方に 12.21 を掲載している（p.11 脚注）。

本文の読み（p.12-13）: AYS は選んだサンプラに合わせてタイムステップを再配分するため、効果は更新則と予算の両方で変わる。NFE 10 で EDM 間隔から AYS に替えると FID は stochastic DDIM で 66.71 → 23.13、SDE-DPM-Solver++(2M) で 8.48 → 6.11。Uniform 間隔との比較では、同ソルバで NFE 10 に 8.47 → 6.11 と改善するが、NFE 30 では Uniform が 7.14、AYS が 7.28 で順位が逆転する。決定的な DPM-Solver++(2M) の NFE 20 では、LogSNR に対し AYS が FID を 4.81 → 4.70、sFID を 5.41 → 5.34 に下げ、IS は 287.20 → 284.17 に下がる。

#### (d) 動画キャッシュ、50 ステップスケジュール（Haghighi & Alahi [156], Table 1 由来）（p.12, Table 5(d)）

| 手法 | NFE↓ | キャッシュ比 | LPIPS↓ | PSNR↑ | SSIM↑ |
|---|---|---|---|---|---|
| **Wan 2.1: 81 frames, 832×480** | | | | | |
| TeaCache-slow | 33 | 34% | 0.0384 | 30.6097 | 0.9372 |
| MagCache-slow | 25 | 50% | 0.0390 | 30.7226 | 0.9387 |
| SenCache-slow | 25 | 50% | 0.0390 | 30.7233 | 0.9387 |
| TeaCache-fast | 25 | 50% | 0.0966 | 25.0661 | 0.8697 |
| MagCache-fast | 21 | 58% | 0.0603 | 28.3684 | 0.9143 |
| SenCache-fast | 21 | 58% | 0.0540 | 29.1400 | 0.9219 |
| **CogVideoX: 49 frames, 720×480** | | | | | |
| TeaCache | 22 | 56% | 0.5855 | 14.0194 | 0.5702 |
| MagCache | 23 | 54% | 0.1952 | 21.8502 | 0.7332 |
| SenCache | 22 | 56% | 0.1901 | 22.0900 | 0.7786 |
| **LTX-Video: 161 frames, 768×512** | | | | | |
| TeaCache | 32 | 36% | 0.2763 | 20.2019 | 0.7270 |
| MagCache | 28 | 44% | 0.1795 | 23.3655 | 0.8224 |
| SenCache | 27 | 46% | 0.1625 | 23.6660 | 0.8293 |

（p.12, Table 5(d)）

本文の読み（p.13）: Wan 2.1 の 25 評価では MagCache と SenCache が LPIPS と SSIM で並ぶ。21 評価では SenCache が MagCache に対し LPIPS を 0.0603 → 0.0540、PSNR を 28.3684 → 29.1400 に改善する。CogVideoX の 22 評価で SenCache は LPIPS 0.1901・SSIM 0.7786、TeaCache は 0.5855・0.5702。LTX-Video では SenCache が 27 評価で LPIPS 0.1625、MagCache は 28 評価で 0.1795。

#### (e) 短尺動画 / VBench、H100 1 枚（Huang ら [100], Table 1 由来）（p.12, Table 5(e)）

| 手法 | Params (B) | 解像度 | FPS↑ | 初フレーム遅延 (s)↓ | Total↑ | Quality↑ | Semantic↑ |
|---|---|---|---|---|---|---|---|
| LTX-Video | 1.9 | 768×512 | 8.98 | 13.5 | 80.00 | 82.30 | 70.79 |
| Wan2.1 | 1.3 | 832×480 | 0.78 | 103 | 84.26 | 85.30 | 80.09 |
| SkyReels-V2 | 1.3 | 960×540 | 0.49 | 112 | 82.67 | 84.70 | 74.53 |
| MAGI-1 | 4.5 | 832×480 | 0.19 | 282 | 79.18 | 82.04 | 67.74 |
| CausVid (Wan1.3B) | 1.3 | 832×480 | 17.0 | 0.69 | 81.20 | 84.05 | 69.80 |
| Self Forcing, chunk-wise | 1.3 | 832×480 | 17.0 | 0.69 | 84.31 | 85.07 | 81.28 |
| NOVA | 0.6 | 768×480 | 0.88 | 4.1 | 80.12 | 80.39 | 79.05 |
| Pyramid Flow | 2.0 | 640×384 | 6.7 | 2.5 | 81.72 | 84.74 | 69.62 |
| Self Forcing, frame-wise | 1.3 | 832×480 | 8.9 | 0.45 | 84.26 | 85.25 | 80.30 |

（p.12, Table 5(e)）

本文の読み（p.13）: chunk-wise Self Forcing と公式 Wan-1.3B の CausVid 実装はどちらも 17.0 FPS・初フレーム遅延 0.69 s。表中で最大のスコア差は意味整合で、chunk-wise Self Forcing 81.28 に対し CausVid 69.80。Self Forcing は学習中に自分の生成履歴に条件付けするため、学習 rollout をストリーミング推論に整合させる。frame-wise Self Forcing はチャンク全体を待たず最初のフレームを返せ、開始を 0.24 s 短縮する（0.69 → 0.45 s、再計算一致）。ただしフレームごとの処理でスループットは 17.0 → 8.9 FPS に落ちる。16 FPS の再生を維持できるのは chunk-wise 版。

#### (f) 30 秒動画 / VBench-Long、H100 1 枚（Yang ら [101], Table 3 由来）（p.12, Table 5(f)）

| 手法 | FPS↑ | Total↑ | Quality↑ | Semantic↑ |
|---|---|---|---|---|
| SkyReels-V2 | 0.49 | 75.29 | 80.77 | 53.37 |
| FramePack | 0.92 | 81.95 | 83.61 | 75.32 |
| Self Forcing | 17.0 | 81.59 | 83.82 | 72.70 |
| LongLive | 20.7 | 83.52 | 85.44 | 75.82 |

（p.12, Table 5(f)）

本文の読み（p.13）: LongLive は長い rollout で学習し、局所 KV 窓とフレームシンクでストリーミング注意を有界に保つ。30 秒 VBench-Long で 20.7 FPS・Total 83.52 と、Self Forcing（17.0 FPS・81.59）を上回る。FramePack は 81.95（0.92 FPS）、SkyReels-V2 は 75.29（0.49 FPS）。

#### Table 1: 記法（p.2, Table 1）

| 記号 | 説明 |
|---|---|
| α_t, σ_t | 信号・ノイズのスケール: `x_t = α_t x_0 + σ_t ε`、`q(x_t|x_0) = N(α_t x_0, σ_t² I)` |
| t_n, N | 拡散格子 `t_0 < t_1 < … < t_N`（N 個のサンプリング区間）、生成は `t_N` から `t_0` へ |
| x_t, x̂^φ_s | 時刻 t の状態と、より前の拡散時刻 s での教師ソルバ推定 |
| θ, φ, ψ | 学習可能な生徒／モデルパラメータ、凍結した参照パラメータ、補助スコア／速度パラメータ |
| θ^-, θ̄, sg | ターゲット重み（EMA またはコピー）と stop-gradient。iCT は停止ターゲットに現在の重みを使う |
| f_θ | 一貫性写像（位相条件付き写像は端点 b も指定） |
| ε, ε_θ | 標準ガウス摂動と予測ノイズ |
| s_θ, D_θ | スコア `s_θ = -ε_θ/σ_t` とクリーンデータ予測 `D_θ = (x_t - σ_t ε_θ)/α_t` |
| F_θ, λ_t | PF-ODE 場 `F_θ(x,t) = f_t(x) - ½ g_t² s_θ(x,t)` と half-log-SNR `λ_t = log(α_t/σ_t)`（`α_t, σ_t > 0`） |
| v_θ, u_θ | 瞬間速度と区間平均速度（フロー時間の向きと区間端点は各表で指定） |
| G_θ, H_θ, F_θ | 生成器または遷移写像、端点予測器、一貫性モデルのバックボーン |
| MSE, d_c | 平均二乗誤差と pseudo-Huber 差 `d_c(x,y) = sqrt(‖x-y‖² + c²) - c`（`c > 0`） |
| D_KL, MMD² | KL ダイバージェンスと二乗最大平均乖離 |
| Adv(O_s, O_t) | 生成出力／特徴を実データまたは教師参照出力／特徴と比べる生成器の敵対目的 |
| p_{θ,t}, q_t | 同じ順摂動下での生徒と参照の周辺分布 |
| Solver φ, SDE φ | 教師 ODE・SDE ソルバ。MultiStepSDE `φ(x_t; t→s, h)` は h 個の部分ステップを使う |
| aDDIM t→s | `ε̂ = (x_t - α_t x̂_0)/σ_t`、`b_{s,t} = α_s - α_t σ_s/σ_t`、`aDDIM t→s = α_s x̂_0 + sqrt(σ_s² + d b²_{s,t} V_t/‖ε̂‖²) ε̂`。d はデータ次元、`V_t` は次元あたりのクリーンデータ不確かさ [80] |
| w, ω | 各訓練目的が指定する時間と差異の重み |
| D^v_t u, JVP | 区間始点固定の全微分 `(∂_z u)v + ∂_t u`（Jacobian-vector product で評価） |
| Φ_{s→t} | 厳密フロー写像。`Φ_{r→t} ∘ Φ_{s→r} = Φ_{s→t}`、`Φ_{t→t} = Id` |
| k, φ | AYT が使うモーメントマッチングのカーネルと学習特徴写像 |
| L_TC, L_IQ | Q-Sched のテキスト整合損失と画像品質損失 |
| H_k, KV | 動画チャンク k までの生成履歴と、チャンク間で保持される注意 key/value 状態 |
| Δx_{t→r}, F̄_{t,r} | 有限状態増分と区間平均 ODE 方向 `Δx_{t→r} = (r-t) F̄_{t,r}` |
| P_n, U_n, Ḡ_n^{-1}, B | GeoRK2 の特徴射影子・基底・逆計量・特徴更新写像 |
| T, NFE | サンプリング格子と関数評価回数 |

（p.2, Table 1）

### Ablation・分析

サーベイゆえ独自の ablation は無いが、論文が引用する数値とそこから導く分析を全て挙げる。

- **評価予算の 2 つの効果（p.15, Section 6）**: (1) DMD2 の追加パスは patch FID を改善するが全体 FID はほぼ動かない（Table 5(b): patch FID 26.98 → 20.86、FID 19.01 → 19.32）。(2) time-uniform と AYS の FID 順位は、ステップ数が増えると逆転しうる（Table 5(c): NFE 10 で AYS 6.11 < Uniform 8.47、NFE 30 では Uniform 7.14 < AYS 7.28、SDE-DPM++(2M)）。
- **スケジュール再スケール（p.13-14, 5.2）**: sCM の Appendix B を引き、ガウススケジュールが共通パラメータ化に写ることを示す。`x_t = α_t x_0 + σ_t z`（`x_0` の座標あたり分散 `σ_d²`、`z ~ N(0, σ_d² I)` は独立）。EDM 前処理のクリーン予測で、入力と残差ターゲットの分散を単位にし、`c_out²(t)` を `c_skip(t)` で最小化して TrigFlow の符号を選ぶと式 (18) を得る。`R_t = sqrt(α_t² + σ_t²)` として `(α̂, σ̂, x̂) = (α, σ, x)/R_t`（`α̂² + σ̂² = 1`）と同時に再スケールしても、組み立てた予測器と雑音条件付けは変わらない（式 19）。`α_t, σ_t > 0` の範囲では `x_t/σ_t` と half-log-SNR `λ_t` も不変で、DPM-Solver++ の厳密積分は式 (20) の形になる。結論として、2 つの式は同じ厳密輸送を記述し、座標系によって直線にも曲線にも見えるだけである。再スケールで経路を直線化しても少ステップの離散化誤差は消えない。スケジュールの変更は式 (19) の訓練重みと有限推論格子の配置には影響しうる。
- **低 NFE での局所打切り誤差（p.14）**: `ρ_t = σ_t/α_t`、`x̄_t = x_t/α_t` の座標で教師 PF-ODE は `dx̄/dρ = ε_Φ(x_ρ, ρ)` に簡単化される [184]。厳密解から DDIM 1 ステップを引いた誤差（式 21）は、`ε_Φ` が軌道に沿って ρ について L-Lipschitz なら高々 `(L/2)|ρ_r - ρ_t|²`。デノイザ出力が経路に沿って一定なら、任意の部分区間で 0 になる。この条件は積分関数の変動に関するもので、元の座標で軌道が直線かどうかではない。p 次ソルバの局所誤差は十分な滑らかさのもとで `O(|ρ_r - ρ_t|^{p+1})`。1〜4 NFE では区間が長く、小ステップ誤差の次数だけでは有限遷移をどれだけ回復できるかは分からない。
- **ソルバ認識ターゲットの根拠（p.14）**: ImageNet 512×512 で sCM の教師は CFG 付き 32 ステップ DPM-Solver-2S（Heun）サンプラ（63×2 NFE）で FID 1.73 を達成し、蒸留された sCD-XXL は CFG 条件を吸収して端点を直接予測し、2 NFE（端点予測 1 回、t=1.1 への中間再ノイズ化、2 回目の端点予測）で FID 1.88 に達する [121]。
- **高ノイズでの画素回帰（p.14, 式 22）**: 再スケール座標 `u = x_t/α_t = x_0 + hε`（`h = σ_t/α_t`）で、生徒のクリーン予測を真の画素 `x_0` に直接回帰するとベイズ最適ターゲット（画素空間の事後平均）になる。高ノイズでは異なるレイアウトやポーズが似たノイズ観測を生み、事後平均がそれらを平均化して seed と構図の結びつきを弱める。多ステップ教師はペア `(z, x_0^Φ(z))` で seed 固有のターゲットを回復するが、画素 MSE は小さな空間シフトも構造変化と同程度に罰する。凍結した意味エンコーダ `ψ(·)`（DINOv2 [185] 等）経由で生徒と教師の予測を整合させる（式 23）と、回帰勾配を駆動する差が変わる。エンコーダ Jacobian が特徴残差を画像空間に戻し、物体の同一性とレイアウトに敏感な特徴なら小さなテクスチャのずれより優先でき、テクスチャと細かな動きは後のステップに任せられる。
- **引き込みと反発（p.14-15, 式 24）**: 純粋な回帰目的は教師の事後平均 `μ_{p,h}(u)` に向かう引力のみで、生徒サンプルが同じ平均に集まるのを防ぐ反発力が無い。ペア端点無しで分布を直接合わせるには、同じ帯域 h で生徒自身の平滑化事後平均 `μ_{q,h}(u) = E_{x_0~q}[x_0 | u, c]` を引く。Tweedie の恒等式 `∇ log p_h(u) = h^{-2}(μ_{p,h}(u) - u)`（q も同様）で状態 u が消える。p と q に同じガウス核を使うと、母集団の drifting 場 [188-190] は逆 KL スコア蒸留方向 [84, 93, 79] に比例する。教師項 `+s_{p_t}` が高密度領域へ引き、生徒項 `-s_{q_t}` が生徒分布の過密箇所を押し返す。結果は補助スコアが生徒にどれだけ追従するか、どの周辺分布を比べるかに依存する。
- **偽スコアのバイアスとモードカバレッジ（p.15, 式 25）**: 対称 2 峰ターゲット `p = ½δ_{-a} + ½δ_{+a}` と中心ガウス生徒 `q = N(0, B)`、帯域 h で平滑化。厳密スコアは `s_p(u) = -u/h² + (a/h²) tanh(au/h²)`、`s_q(u) = -u/(B + h²)`。過少適合または遅れた偽モデルが生徒スコアを局所的に `γ s_q(u)`（γ>0）で近似すると、更新場 `g_γ(u) = s_p(u) - γ s_q(u)` の中点 u=0 での微分の符号で安定性が決まる（正の傾きは中点付近のサンプルを中点から押し出し、負の傾きは引き戻す）。`a² = B = h²/2` と固定すると `g'_γ(0) = (1/h²)(2γ/3 - 1/2)` となり、γ が 3/4 を下回ると傾きの符号が反転する（`2/3 × 3/4 = 1/2` で検算一致）。帯域 h がモード同士が相互作用するスケールを、γ が反発項の局所強度を決める。DMD2 は偽デノイザを高頻度で更新して生徒の変化する分布に追従させる [79]。忠実度指標が別方向に動く例として、sCM の ImageNet 512×512 ablation では sCD-M に適応的 VSD を加えると 2 ステップの DINOv2 Fréchet 距離が 55.70 → 53.53 に改善する一方、FID は 2.26 → 2.29 とわずかに動く [121]。したがって今後の蒸留評価では h と偽モデルの容量／更新比を独立に動かし、プロンプトごとの seed 多様性・recall・FID を同時に追うべきだとする。
- **動画の分解型分布マッチング（p.15, 式 26）**: 単一フレームの周辺分布は外観を捉えるが、クリップとそのフレーム並べ替えを区別できない。結合動画 critic は時間順序を捉えうるがフレーム詳細への最強の教師信号とは限らない。両者を空間マスクで組み合わせる: `(s_p^vid, s_q^vid)` が結合時空間の写実性、`(s_p^img, s_q^img)` が別の画像ブランチでの単一フレーム外観、`M_spatial` が画像ブランチの作用位置を制御する。潜在空間が異なる場合は B が動画潜在を画像フレーム潜在に写し（動画潜在をデコード→フレーム選択→画像 VAE で再エンコード、または学習した潜在射影）、画像スコア差は `J_B^T` で引き戻してからマスクする。DuoMatching [191] は結合+周辺の分解を採用し（`M_spatial ≡ 1`）少ステップ動画蒸留を強化する。LynnReal-Hand [192]（本論文の著者らの研究）は手・カメラ条件付き動画ブランチ（クリップ全体）と、非手領域に勾配をマスクした画像ブランチを組み合わせる。HandBench の full-hand サブセット・3 ステップサンプリングで、画像ブランチを加えると FVD が 289.05 → 208.75、手領域から勾配を空間的にマスクするとさらに 198.99 に下がり、MANO Dice が 92.00 → 92.50 に上がる [192]。

### 制約・限界・失敗ケース

- 本論文は新手法の提案や再実験を行わず、他論文の公開数値を再掲しているため、各パネルは出典ごとに評価条件（画像数・プロンプト・ハードウェア）が異なり、パネル間の直接比較は想定されていない（p.11）。論文はこの点を各パネルで出典とプロトコルを明示することで扱う。
- 1.58-bit FLUX は高解像度で細部が劣化しうる（p.10）。
- 量子化と構造化プルーニングは 1 ステップの計算を減らすが、圧縮された生徒の出力が次の入力になるため小さな誤差が伝播しうる。孤立したノイズ状態での回復損失は圧縮モデルが生む軌道を直接制約しない（p.13）。
- 純粋な回帰は引力のみで、サンプルが同じ平均に集まる（p.14）。偽スコアが遅れると反発項が弱まり、`γ < 3/4`（例示設定）で中点の傾きが反転する（p.15）。
- 少ステップ（1 NFE は中間タイムステップが無く、2〜4 NFE は固定デノイザが数回の評価しか与えない）では、経路の再スケールや求積の改善は有用だが長区間の予測をデノイザに学習させない（p.13）。
- 画素 MSE は小さな空間シフトを構造変化と同程度に罰する（p.14）。
- 注意カーネルや潜在トークン数により、混成設計の遅延優位は GPU 依存（p.13）。
- 評価指標間の不一致: DMD2 の全体 FID は追加パスでほぼ不変（p.15）、AYS の優位は NFE や更新則で逆転する（p.13）、sCM の VSD 追加で FID は微悪化（p.15）。
- frame-wise 生成は初フレーム遅延を短縮するがスループットを 17.0 → 8.9 FPS に下げる（p.13）。

#### Open Questions（Section 5 Future Directions、p.13-15）

3 つの方向: 視覚特化アーキテクチャ+圧縮後蒸留、デプロイ用ソルバ向けの少ステップ学習、意味的軌道ターゲットと分解型分布マッチングの組合せ（p.13）。

1. **視覚特化ハイブリッド構造と圧縮後蒸留（5.1）**
   - 視覚ハイブリッド: 画像・動画は言語モデルと系列混合器への要求が違う。近傍パッチは端やテクスチャを共有し、隣接フレームは同じ物体を映すため、局所畳み込みで構造を保ち全相互作用を注意に載せずに済む。ただし長距離注意は場面レイアウト・物体の同一性・フレームを出入りする被写体で依然必要。SANA は線形注意と局所畳み込みを組み合わせ、SANA-Video [178] はブロック線形注意で長い動画系列を扱う。遅延優位は潜在トークン数・注意カーネル・GPU に依存する。FlashAttention-2/3 [179, 180] が厳密注意のコストを下げるため、混成設計は全体相互作用が要る箇所で厳密注意を保ち、他は局所／線形混合にできる。
   - 圧縮後の軌道・分布回復: 事後学習量子化と構造化プルーニングは 1 ステップの計算を減らすが、誤差が伝播する。量子化対応法 [39, 167, 181] が低精度での精度を回復する。一貫性蒸留 [23] は直接遷移を教えて軌道を短縮でき、DMD [93, 79] は生徒自身の rollout 分布を教師に合わせる。同じビット幅・疎性・評価予算で、これらを単ステップ知識蒸留と比較すれば、各目的がどれだけ品質を回復するか分離できる。
   - 構造化プルーニングとしての因果適応: 因果時間マスクは双方向モデルの先読み接続を刈る。Self Forcing は on-policy DMD の前に教師生成 ODE ペアで因果生徒をウォームスタートする [100]。SolarWM [182] は教師強制 AnyFlow（有限区間遷移を学ぶ）で生徒を初期化してから DMD を行う [183]。consistency と MeanFlow の目的は長い遷移を直接学ぶ別経路 [121, 123]。比較実験では下流の DMD 段階を固定し、データ合成と最適化の両時間を同じ長尺動画品質に達するまで数えるべきとする。
2. **訓練不要サンプラからソルバ認識学習へ（5.2）**: 訓練不要の ODE/SDE ソルバと最適化タイムステップは中程度の予算（10〜30 NFE）で大きな利得を出した [26, 27, 134]。論点は上記「Ablation・分析」の再スケール不変性、低 NFE の打切り誤差、ソルバ認識ターゲット。提案方向: 区間上の平均方向を生徒に予測させる目的（MeanFlow・AnyFlow [123, 183] は区間平均速度または flow map を学ぶ一方、PD と Rectified Diffusion [1, 184] は教師の端点を教師する）。1〜4 評価では、デプロイ格子上の区間を優先して学習し、後続更新を生徒が実際に生む状態にさらすことができる。
3. **意味的軌道整合から分解型分布蒸留へ（5.3）**: 少ステップ蒸留は個々のサンプルの構造と seed 間の多様性の両方を保ったまま長いステップを取る必要がある。意味ターゲットは前者、分布マッチングは後者（個々の教師-生徒ペアを超えて生徒と目標サンプルを比べる）に対処する。関連手法: AYT [128]（多様体整合した特徴距離で consistency 学習を安定化）、SwiftVideo [186]（consistency 蒸留に凍結 DINOv2 特徴と時空間判別器ヘッドを併用）、DP-DMD [187]（最初のステップを教師軌道で教師し、後続の精緻化ステップに分布マッチングを適用して seed 多様性を保つ）。残る問い: 偽モデルの容量／更新比と帯域 h を独立に動かして seed 多様性・recall・FID を同時追跡する評価、インタラクティブ世界モデルで外観とアクション条件付き critic を別にすると動きの範囲を狭めずにフレーム詳細が改善するか（p.15）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| FID（1 評価） | 1.72 | iMF-XL/2、ImageNet 256×256、610M パラメータ、174.6 GFLOPs | (p.11, Table 5(a)) |
| FID（1 評価） | 3.43 | MF-XL/2、676M、119.0 GFLOPs | (p.11, Table 5(a)) |
| FID（1 評価） | 2.27 / 5.01 | iMF-M/2（49.9 GFLOPs）/ MF-M/2（54.0 GFLOPs） | (p.11, Table 5(a), p.12) |
| FID | 1.45 | SiTXL/2+REPA の FreeFlow 蒸留、ImageNet 256×256、1 ステップ | (p.5) |
| FID（SDXL, 1 パス） | 19.01 | DMD2、COCO 10K | (p.11, Table 5(b)) |
| patch FID | 26.98 → 20.86 | DMD2 1 → 4 パス（6.12 pt 低下） | (p.11, Table 5(b), p.12) |
| FID | 19.36 | SDXL CFG=6、100 パス | (p.11, Table 5(b)) |
| FID（NFE=10） | 66.71 → 23.13 | stochastic DDIM、EDM → AYS | (p.11, Table 5(c), p.13) |
| FID（NFE=10） | 8.48 → 6.11 | SDE-DPM++(2M)、EDM → AYS | (p.11, Table 5(c), p.13) |
| FID（NFE=30） | 7.14 vs 7.28 | SDE-DPM++(2M)、Uniform vs AYS（逆転） | (p.11, Table 5(c), p.13) |
| FID（NFE=10 最良） | 4.31 | DPM++(2M) + AYS | (p.11, Table 5(c)) |
| LPIPS | 0.0603 → 0.0540 | Wan 2.1、21 評価、MagCache-fast → SenCache-fast | (p.12, Table 5(d), p.13) |
| LPIPS | 0.5855 vs 0.1901 | CogVideoX、22 評価、TeaCache vs SenCache | (p.12, Table 5(d), p.13) |
| FPS / 初フレーム遅延 | 17.0 FPS / 0.69 s | Self Forcing chunk-wise、Wan 1.3B、832×480、H100 1 枚 | (p.12, Table 5(e)) |
| FPS / 初フレーム遅延 | 8.9 FPS / 0.45 s | Self Forcing frame-wise | (p.12, Table 5(e)) |
| VBench Semantic | 81.28 vs 69.80 | chunk-wise Self Forcing vs CausVid | (p.12, Table 5(e), p.13) |
| FPS / Total | 20.7 / 83.52 | LongLive、30 秒 VBench-Long、H100 1 枚 | (p.12, Table 5(f)) |
| FPS / Total | 17.0 / 81.59 | Self Forcing、VBench-Long | (p.12, Table 5(f)) |
| FID | 1.73 vs 1.88 | sCM 教師（63×2 NFE）vs sCD-XXL（2 NFE）、ImageNet 512×512 | (p.14) |
| DINOv2 Fréchet 距離 / FID | 55.70 → 53.53 / 2.26 → 2.29 | sCD-M に適応的 VSD を追加、2 ステップ、ImageNet 512×512 | (p.15) |
| FVD | 289.05 → 208.75 → 198.99 | HandBench full-hand、3 ステップ、画像ブランチ追加 → 空間マスク | (p.15) |
| MANO Dice | 92.00 → 92.50 | 同上 | (p.15) |
| 傾きの反転閾値 | γ = 3/4 | `a² = B = h²/2` の 2 峰例、`g'_γ(0) = (1/h²)(2γ/3 - 1/2)` | (p.15) |
| FLUX.1 パラメータ数 | 12 billion | 導入部の動機づけ | (p.1) |
| DDPM ステップ数 | 1,000 | 原 DDPM の離散化 | (p.1) |
| Shortcut のステップ幅 | d ∈ {1/128, 1/64, …, 1/2, 1} | 学習時サンプル | (p.7) |
| SANA の空間圧縮 | 32× | オートエンコーダ | (p.10) |

## 未収録数値と理由

- 著者番号・所属番号・脚注記号（`^{1,2*}` 等）: 研究内容ではない（p.1）。
- 参考文献 [1]〜[192] の年・巻・ページ・arXiv 番号・会議名: 参考文献リスト（p.16-21）。本文で引用したものは出典として番号のみ残した。
- Section 2 の式 (1)〜(15) と Section 5 の式 (18)〜(26) の係数・指数・添字、および `d ∈ {1/128, …}` 以外の式中の数値（`½`、`2`、`4`、`K ∈ {2,4,8}` 等）: 式の構造は本文で言葉と主要式を再構成した。式中の定数は定義・導出の一部で独立の結果値ではない。`K ∈ {2,4,8}` と「2→4 と 4→8 の参照 rollout」（p.6）は Table 2 Part B に記載。
- Table 2〜4 の式中の係数・添字（`λ`, `w`, `c` 等のハイパーパラメータ記号）: 数値としての設定値は論文に記載がなく記号のみ。
- Figure 1〜6 の図中テキスト・ラベル: OCR 対象外（p.2, 5, 7, 8, 9, 10）。図は概念図で、数値結果を含まない（p.9 の Figure 5 と Table 4 を原本画像で確認）。
- Table 4 / Table 3 のうち、OCR で崩れたセルの完全な式の一字一句の転記: 原本画像で確認した範囲の式を平文に要約。厳密な式の細部は原本 PDF 参照（p.8, p.9）。
- check_coverage の未収録候補 55・42・74・150・151・39,167,181: いずれも本文中の参考文献番号（引用番号）で数値結果ではない（p.1, p.10, p.13）。
- 判読不能なページ・値: なし（p.6 は pdftotext とページ画像で確認済み）。

## What it changes in the wiki

- 動画・画像生成の推論加速を 4 分類（蒸留／一貫性学習／サンプリング／ネットワーク設計）で束ねるハブとして使える。既存の個別論文ページ（Self Forcing、LongLive、CausVid、DMD2、MeanFlow、SenCache 等）が wiki にあれば、この分類へのリンク追加候補。
- 更新候補 concepts: `consistency-model`（CT / iCT / ECT / sCM / MeanFlow / iMF / IMM の一覧）、`distribution-matching-distillation`（DMD / DMD2 / SiD / SIM、attraction-repulsion の見方と偽スコアのバイアス）、`rectified-flow`（reflow、直線性は必要でないという見方 [184]）、`diffusion-sampler`（DPM-Solver++ / UniPC / AYS とスケジュール）、`feature-caching`（TeaCache / MagCache / SenCache / TaylorSeer）、`autoregressive-video-diffusion`（Self Forcing / CausVid / LongLive の rollout 学習、first-frame latency と throughput の区別）。
- 学習手法の観点（Curator の関心に近い点）: (1) 蒸留で「教師と生徒が見る状態を一致させる」（Self Forcing の自己履歴 rollout、Salt のキャッシュ方針整合）は、LLM の on-policy 蒸留・exposure bias の議論と並べられる。(2) 評価指標が追加パスや VSD 追加で別方向に動く事例（FID 不変・patch FID 改善、DINOv2 距離改善・FID 微悪化）は ablation の読み方の資料。(3) 偽スコアの追従遅れで更新場の符号が反転する例は、教師・生徒・補助の三者学習の安定性の知見。
- 中華系モデル（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系）・VLM 学習・[[wiki/concepts/alignment|アライメント]]に直接の知見はない。比較対象の Wan 2.1 / Wan 1.3B（Alibaba 系の動画生成）は評価表の対象であり、他は動画生成領域の比較。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-core-tech-catalog]]
- 関連（要確認の上で更新候補）: Self Forcing / LongLive / CausVid / DMD2 / MeanFlow / improved MeanFlow / TeaCache / SenCache / Align Your Steps / SANA 等の sources・concepts ページ

> Full text: [[raw/papers/Understanding_Diffusion_Acceleration_Methods_Trade_Offs_and_Open_Questions]]
