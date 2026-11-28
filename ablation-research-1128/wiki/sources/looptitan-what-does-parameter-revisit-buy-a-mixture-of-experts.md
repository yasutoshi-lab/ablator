---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/LoopTitan_What_Does_Parameter_Revisit_Buy_a_Mixture_of_Experts.pdf
sidecar: raw/papers/LoopTitan_What_Does_Parameter_Revisit_Buy_a_Mixture_of_Experts.md
tags: [paper, moe, looped-transformer, muon, adamw, ablation, pretraining, optimizer]
confidence: high
---

# LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## Citation

- **タイトル**: LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?
- **著者**: Zichen Tian, Yudong Lu, Xuansheng Wu, Na Zou, Xia Hu, Guanchu Wang（責任著者）, Qianru Sun（所属: Shanghai Artificial Intelligence Laboratory、Singapore Management University。Tian は Shanghai AI Laboratory でのインターン期間中の成果）(p.1)
- **発表**: 2026-11 / arXiv プレプリント。Phase 1 の技術報告と自称（p.1）。査読 venue は PDF 中に記載なし
- **arXiv**: 2611.34821
- **URL**: https://arxiv.org/abs/2611.34821
- **取得・補正の記録**: OCR は GLM-OCR レイアウトモード。要直読の 13 ページ（p.2, 8, 10, 21, 25, 26, 30, 34, 36, 38, 39, 40, 45）を PDF 原本のページ画像と pdftotext で照合した。図に数値が載るページ（Fig. 1 p.2、Fig. 3 p.8、Fig. 5 p.10、Fig. B1 p.25、Fig. B2/B3 p.26、Fig. C1 p.36、Fig. D1 p.38、Fig. D2/D3 p.39、Fig. D4 p.40）は OCR に数値が無かったため画像から追記した。表の数値そのものに OCR 誤りは見つからなかった。Fig. 6（p.11）と Fig. E1（p.41）の黒丸・半丸は 260 dpi の画像で読み直した

## Summary

Looped MoE（中間層を同じパラメータで繰り返し計算する MoE）が標準 MoE に勝つという先行報告について、「パラメータの再訪（revisit）そのもの」が何を買うのかを、予算を揃えた非再訪の対照モデルで切り分けた Phase 1 の技術報告である (p.1)。保存パラメータ 1.3B・5B トークンの主設定で、最先端の looped recipe（SMELT）は標準 MoE より test loss を AdamW で 6.3 mBPB、Muon で 3.2 mBPB 下げるが、再訪を外した対照（non-revisit control）が利得をすべて保ち、再訪の寄与は +0.7（AdamW）と +0.6（Muon）mBPB でノイズ内だった (p.2, Fig. 1, p.6, Table 1)。利得の大半は「深く細く・エキスパートを細かくする」ネットワーク形状の変更（AdamW で 4.5、Muon で 3.0 mBPB）で、残りの AdamW での利得は residual scaling による。論文はこの scale が「再訪層の学習率を下げる」ことと等価（Proposition 1）だと証明し、Muon では利得が消えることを示した (p.3, p.7, p.8)。さらに計算量を足す設定では、1 回の追加 visit は Muon でエキスパート倍増（9.3 mBPB）より利得が大きい（11.5 mBPB）が、再訪なしの深い対照が 10.4 mBPB（90.2%）を得た (p.3, p.9, Fig. 4)。標準 MoE を AdamW から Muon に替えるだけで 23.6 mBPB 改善し、looped recipe 全体（AdamW で 6.3 mBPB）の 3.7 倍に当たる (p.3, p.10)。結論として、強い標準 MoE ベースライン LoopTitan-Base（MoE-18 + Muon）を提案し、17 モデル・コード・482 run の実験記録を公開した (p.1, p.3)。結論は MoE・固定 visit・スクラッチ学習・保存 1.3B と 3.0B の 2 スケール・test loss に限られる (p.12)。

## Key claims

### 何が新しいか（核心）

- **問い**: 先行する looped MoE の利得報告は、再訪と同時に「予算を揃えるために生じるネットワーク形状の変化（深く細く、エキスパートが細かい）」と「residual scaling（1/2 や学習値）」を一緒に変えている。再訪単独の効果は未分離だった (p.2)。先行する最先端 recipe は KV cache も揃え、スパース度の違いと最大 54B の非埋め込みパラメータまでスケールしても再訪の利得が残ると報告している (p.2)。
- **主張**: 予算一致の非再訪対照を置くと、再訪そのものはほぼ何も買わない。MoE は元々スパース性で「計算量」と「保存パラメータ」を切り離せるので、エキスパート数を減らして層を増やす（experts を depth に交換する）自由を持っている。再訪はこの自由を再発見しているにすぎない (p.2, p.9, p.12)。
- **非再訪対照（non-revisit control）**: looped MoE と計算層数・residual scaling・予算が同じで、全層が独立パラメータを持つ。中間 12 層は各 44 エキスパート（looped は 6 層 × 88 を 2 回訪問）(p.4, p.5)。Foil 研究が欠いていたと指摘した対照でもある (p.5)。
- **residual scaling = オプティマイザ設定**: 出力射影に対する residual scale a は、(初期値 aW0、学習率 aη、weight decay λ/a) と厳密に同じネットワーク関数を与える（Proposition 1）。既知のパラメータ化対称性 [5, 45] を AdamW と Muon に拡張した (p.7)。
- **オプティマイザ依存**: AdamW は行列ごとのステップが不均一で、再訪層の実効学習率を下げると得をする。Muon は行列ごとのステップがほぼ均一（P90/P10 ≤ 1.06）なので利得が消える (p.8, Table C3)。
- **計算量を足す設定**: 追加 visit（計算 +31%・KV +50%）と同じ計算量を、再訪なしの深い対照（18 層・エキスパート 42/層）で賄うと、Muon で追加 visit の利得の 90.2% を得る (p.9)。
- **評価基盤の提供**: LoopTitan は 9 本の公開 looped recipe を 1 つのモデルクラスの設定として実装し、保存パラメータ・FLOPs・KV cache を学習前に検証する。GitHub issue に 482 run・12 study の記録（予測の事前登録つき）を公開 (p.3, p.11)。

### 手法

**looped MoE の定義**（p.4）。各層は attention と MoE の 2 つの枝を残差ストリーム h に加える。

h ← h + a·Attn(Norm(h)), h ← h + a·MoE(Norm(h))   (式 1)

既定は a=1。looped MoE は中間層を同じパラメータで複数回（visit）計算する。標準 MoE は各層を 1 回計算する。

**予算の数え方**（p.4, p.16, p.18）。「予算一致」は、保存パラメータ・計算量（学習 FLOPs/トークン）・推論キャッシュ（KV cache/トークン）の 3 つをそれぞれ標準 MoE の 5% 以内に揃えること（SMELT と同じ方針）。保存パラメータは埋め込みと出力ヘッドを除き、再訪層は 1 回だけ数える。再訪層は計算量と KV cache に訪問回数ぶん加算する。つまり再訪が節約するのは保存パラメータだけで、追加 visit は計算量を消費する。学習 FLOPs は次式で数える。

F_train = 3 [ Σ_{ℓ ∈ 計算層} (2 P_ℓ^attn + 4 w L + 2 w m_ℓ + 6 w f_ℓ k_ℓ) + 2 w n_voc ]   (式 2)

w はモデル幅、P_ℓ^attn は 4 つの attention 射影のパラメータ数、L=4096 は 1 位置あたり課金するキー数、n_voc は語彙サイズ、層 ℓ のルータは m_ℓ 個のエキスパートを採点し、幅 f_ℓ のエキスパートを k_ℓ 個評価する。正規化・位置埋め込み・[[wiki/concepts/softmax|softmax]]・エキスパート選択・オプティマイザは除く (p.18)。MoE-12 の前向き項（forward terms）の合計は 1,046,909,440 (p.18)。KV cache は計算層ごとに head 次元のキーと値を 1 本ずつ、要素 2 バイトで持つ。各 visit は別々のスロットを使う。MoE-12 は 12×2×128×2=6,144 バイト/トークン、looped MoE は 18×2×88×2=6,336 バイト/トークン（3.125% 増）(p.18)。

**SMELT 型 recipe を 5 段に分解**（p.4, p.5, Table A1）。基準は MoE-12（12 層・幅 1280・64 エキスパート×幅 432・top-8）。

1. 細かいエキスパート: 72 エキスパート（top-9、幅 384）。top-9×384 = top-8×432 で評価時のエキスパート幅を保つ
2. 深く細い: MoE-18（18 層・幅 1056・58 エキスパート×幅 384）。ここまでが「形状変更」(shape change)
3. recipe のエキスパート配置: 外側 6 層は 88 エキスパート、中間 12 層は 44（3+12+3）
4. residual scaling: 中間層の枝出力に a=1/2
5. 再訪: 中間 12 層を、88 エキスパートの 6 層を 2 回計算する形に置き換える（3+6×2+3）。これが looped MoE

ステップ 4 までが non-revisit control。looped との差は、中間層でパラメータを共有するか（各 88 エキスパートで共有）、独立に持つか（各 44）だけで、looped MoE の loss − non-revisit control の loss が再訪そのものの価値になる。non-revisit control は attention ブロックが 6 個多く、パラメータが 1.1% 多い（対照に有利な側）(p.5)。

**計算量追加の設定**（p.5）。MoE-12+1 visit は MoE-12 の中間 6 層を residual scaling つきで 2 回計算（計算 +31%、KV +50%、保存パラメータ不変）。深い対照（deeper control）は同じ計算とキャッシュを再訪なしで賄う（18 層・幅 1280・独立パラメータ・1 層 42 エキスパート）。recipe の配置も residual scaling も持たない。エキスパート倍増（MoE-12+2×experts）は 1 層 128 エキスパートで保存パラメータ +97%、計算・キャッシュ不変の参照。

**MoE-12 は SMELT の標準 MoE に合わせた構成**（p.20, Table A3）。looped MoE は SMELT のループ・共有・residual scale を保つが、1 層のエキスパートは 96 ではなく 88（幅 384）。この数で 3 つの予算が揃う。

**LoopTitan のモデル設計**（p.16）。全モデルが式 1 を使う。各枝の前は RMSNorm、位置埋め込みは RoPE、attention とエキスパートの射影に bias なし。線形ルータが各層の SwiGLU エキスパートを採点し、上位 k 個の出力を renormalize した softmax 重みで混ぜる。shared expert・token dropping なし。attention は全モデル multi-query（層内の query ヘッドが 1 つの KV ヘッドを共有）。head 次元は KV cache を揃えるため深さとともに縮める（MoE-12+1 visit と deeper control は 128 を保つ）。QK-norm なし、全行列の初期化は標準偏差 0.02 の 1 種類（例外は Table A2 に 1 件）。

**Proposition 1（p.7, 完全な記述は p.31）**。a>0 のとき、次の 2 つの設定は毎回の更新後に同じネットワーク関数を与える。

(a; W0, η_t, λ) [residual scaling] ⇔ (1; aW0, aη_t, λ/a) [optimizer setting]

各タプルは層の residual scale、出力射影の初期値・学習率・decoupled weight decay 係数。更新後の射影 W_t（左）と V_t（右）は V_t = aW_t を満たす。同じバッチ、他の設定が同一、勾配ノルムクリップなしが条件。Muon では正規化の下限に達しない間、AdamW では ε を ε/a に置き換えた場合に成り立つ。証明の骨子: ネットワークは a と出力射影 W を積 V=aW でしか使わないので、W の勾配は V の勾配の a 倍になる。2 つのオプティマイザはどちらも更新方向からこの因子を取り除く（AdamW の ε を除く、Lemma C.2）。学習率 aη_t で V は W の更新（学習率 η_t）の a 倍を受け取り aW と一致する。係数 λ/a で 1 更新あたりの減衰（η_t λ）は不変 (p.7)。

**証明の概略（Appendix C, p.29-35）**

- 前提: 枝の出力は a と出力射影の積としてのみ現れるので、L_t(a, W, ω) = L_t(1, aW, ω)（式 5）。勾配は ∇_W L_t(a,W,ω) = a ∇_V L_t(1,V,ω)、他のパラメータの勾配は一致（Lemma C.1）。複数 visit で使う射影は visit ごとの勾配の和を受け取る（総導関数）。エキスパート選択は区分定数で、2 つの前向き計算が同じ活性値を持つので同じエキスパートが選ばれる (p.30)
- 更新則: Θ_t = (1 − η_t λ)Θ_{t−1} − η_t U_t（式 6）。AdamW（β1=0.9, β2=0.95, ε=1e-8, λ=0.1）、Muon（μ=0.95, Newton-Schulz 反復 J=5、係数 (c1,c2,c3)=(3.4445, −4.775, 2.0315)、ε_M=1e-7、λ=0.1、ρ=0.2√max(p,q)）(p.30)
- Lemma C.2: AdamW の方向は勾配を γ 倍すると ε を ε/γ にしたものに等しい。Muon の方向は N_t=0 か min(1,γ)‖N_t‖_F ≥ ε_M のとき不変 (p.30, p.31)
- Proposition C.3: 3 条件（A1 勾配クリップなし、A2 Muon の下限条件または AdamW で (R) は ε・(P) は ε/a、A3 最適化状態がゼロ初期化）の下で V_t = aW_t、ω_t^P = ω_t^R が全 t で成り立つ。帰納法で示す (p.31, p.32)。重み減衰が decoupled で η_t λ の積として作用するので、変換後も 1 更新あたりの減衰は不変。residual scale は追加の weight decay ではない (p.32)
- 層ごとに別の scale a_ℓ を持つ場合も層単位で同値。k 回 visit・scale 1/k の looped MoE は、scale なしで再訪出力射影の初期値 W0/k・学習率 η_t/k・weight decay 係数 kλ の同じモデルと等価 (p.32)
- Corollary C.4: 両実行が AdamW で同じ ε を使うとき、等価な状態から 1 更新後の差は座標ごとに |(V_t − aW_t)_i| ≤ |(V_t − (1−η_tλ)V_{t−1})_i| · min(|1−a|, |1/a − 1| ε/√ν̂_{t,i}) で抑えられ、ε → 0 で相対差は消える。2 実行が離れると前提が崩れるため、これは「2 実行間の距離」の上限ではなく「等価な状態からの 1 更新」の上限 (p.32)
- 厳密性を壊す要因（C.3, p.32-34）: (1) AdamW で同じ ε を両実行に使うと 1 更新後でも差が出る。(2) Muon で a≠1 のとき 0 < min(1,a)‖N_t‖_F < ε_M となる射影があると Newton-Schulz の初期行列が違う。選択されなくなったエキスパートはモーメンタムが μ 倍ずつ縮むのでこの範囲に入りうる。(3) 非ゼロ初期状態（チェックポイントからの継続）では m と B を a で、ν を a² で割る必要がある。(4) 勾配クリップ（実験ではノルム 1.0 でクリップ）は 2 実行を異なる係数でクリップするので不変性が崩れる。出力射影の後に正規化や rescale されない LoRA がある場合、visit ごとに scale が異なる共有射影（Table B9 の per-visit residual split）にも命題は適用できない。a が 2 のべき乗なら、浮動小数点でも乗算は正確で、同一演算順なら bit 単位で一致する
- ステップサイズの補題（C.4, Lemma C.5, p.34-35）: 行列 Θ ∈ R^{p×q} の 1 更新方向 U_t のスペクトルノルムについて、(a) Muon: ‖N_t‖_F ≥ ε_M、J=5、min(p,q) ≤ 2.7×10^5 のとき、勾配によらず m_*ρ ≤ ‖U_t^M‖_2 ≤ M_*ρ（ρ=0.2√max(p,q)）。(b) AdamW: 全要素が |U_ij| ≤ C なので ‖U‖_2 ≤ C√(pq)。定数勾配のランク 1 では ε→0 で κ_t√(pq)。(c) 独立ゼロ平均勾配なら ς(√p+√q) 程度。定数は M_* = f(x_a) ≈ 1.2024、m_* = f(x_b) ≈ 0.6818、C ≈ 1.165（β1=0.9, β2=0.95）、x_a ≈ 0.5545、x_b ≈ 1.0501、M_*/m_* ≈ 1.76。AdamW でのガウス勾配では ς ≈ 0.226 で、極限は約 0.23(√p+√q)

**学習率の校正**（p.5, p.18, p.19）。MoE-12 と looped MoE の 5B トークン全長 run のグリッド探索でオプティマイザごとに 1 つのピーク学習率を決める（AdamW 1.2e-3、Muon 1.7e-3）。他のモデルは探索せず同じ値を使う（例外は Appendix B.10 の 1 件）ので、チューニングの有利さは MoE-12 と looped MoE の側にある。3.0B モデルは両オプティマイザで 1.7e-3。3.0B は 12B トークン run の 1/8 長の探索から決め、AdamW は探索の最良値を維持（最適値が学習長に依存しないとみなす）、Muon は放物線頂点（対数学習率）に 8^(−1/8) ≈ 0.771 を掛ける（5B までの主設定での最適値の傾向から採用）(p.18)。

**差の読み方（ノイズ判定）**（p.5, p.6, p.21）。指標は test split の BPB（bits per byte）。差は mBPB（0.001 BPB）。A−B が負なら A の損失が低い。MoE-12 + AdamW は 0.9995 BPB（seed 42）なので 1 mBPB はおよそ損失の 0.1%。ノイズ判定は 2 標準誤差 2√(s_A²/n_A + s_B²/n_B)。s は run 間標準偏差で、AdamW 1.31 mBPB、Muon 0.62 mBPB（2 倍違うので別々に推定）。1 シード同士の 2SE は AdamW 3.7・Muon 1.7、3 シード同士は AdamW 2.1・Muon 1.0 mBPB。事前登録した pooled s は 1.03 mBPB で、論文の判定はオプティマイザ別の s を使う。登録時の判定と違うのは、AdamW でノイズ内になる差を pooled s ではノイズ外と判定する場合と、Muon でノイズ外の差を pooled s ではノイズ内と判定する場合の 2 通りだけ (p.21)。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 主設定のモデル規模 | 保存パラメータ 1.3B（アクティブ 0.2B）。MoE-12 は保存 1,318,288,640、学習 FLOPs 3,140,728,320/トークン、KV 6,144 バイト/トークン | (p.5, p.17, Table A1) |
| 大きいモデル | 3.0B 保存（アクティブ 0.5B）。16 層標準 MoE は保存 2,963,343,360、FLOPs 6,456,471,552、KV 8,192 | (p.5, p.17, Table A1) |
| データ | DCLM-baseline 1.0。19,624,997 文書を走査し 10,762 件の重複を除去 | (p.19, Table A2) |
| トークナイザ | [[wiki/concepts/qwen3|Qwen3]]（語彙 151,669）。bos/eos/pad は 1 トークン | (p.19, Table A2) |
| 系列 | 4,096 トークン、文書 packing。文書ごとに attention マスクと位置リセット | (p.19, Table A2) |
| 主設定のバッチ | 256 系列 = 1,048,576 トークン/更新 | (p.19, Table A2) |
| 学習長（1.3B） | 4,769 更新（5.0B）、継続で 9,540（10.0B）、19,080（20.0B） | (p.19, Table A2) |
| 学習長（3.0B） | 11,440 更新（12.0B）。22,888 更新（24.0B・1 パス）の run から分岐。短い分岐は 1,430・2,860・5,720 更新で終了 | (p.19, Table A2) |
| スケジュール | 線形ウォームアップ（1.3B は 95 更新、3.0B は 458 更新）、定数、最後の 20% で 0 まで線形減衰 | (p.19, Table A2) |
| ピーク学習率 | 1.3B: AdamW 1.2e-3、Muon 1.7e-3。3.0B: 両方 1.7e-3 | (p.19, Table A2) |
| AdamW | β=(0.9, 0.95)、ε=1e-8、weight decay 0.1（norm・埋め込み・ヘッド・ルータには適用せず）、勾配クリップ 1.0 | (p.19, Table A2) |
| Muon | モーメンタム 0.95（Nesterov）、Newton-Schulz 5 反復、weight decay 0.1、学習率に 0.2√max(p,q) を乗算（AdamW と RMS を揃える）。attention 射影とエキスパート行列に適用（各エキスパートを別々に直交化）、埋め込み・ヘッド・ルータ・norm は AdamW | (p.19, Table A2) |
| 損失 | 交差エントロピー + 0.01 × ルータのロードバランス損失。ルータ z-loss なし | (p.19, Table A2) |
| 精度 | bfloat16 計算、float32 マスター重み、float32 ルータ softmax | (p.19, Table A2) |
| 初期化 | 全行列 N(0, 0.02²)（出力射影・ルータ・埋め込み・ヘッドを含む）。深さ依存のリスケールなし、norm スケール 1 | (p.19, Table A2) |
| シード | 全モデル 42。主設定の 9 モデルは 43・44 も | (p.19, Table A2) |
| 計算資源 | 1.3B: H200 × 8 GPU/run（勾配累積 2）。3.0B: H200 × 16 GPU/run（累積なし）。GPU 時間は Table B5 | (p.19, Table A2) |
| 評価 | 最終チェックポイントの test split 全体の BPB。学習時の visit 数で評価。4 系列×4,096 トークンのバッチ、文書マスクつき attention。BPB = 交差エントロピー和 / (ln2 × 目標トークンのバイト数)、特殊トークンは除外 | (p.19, Table A2) |
| 学習率選択 | 検証 split 全体の BPB が最小の値（同率は小さい方） | (p.19, Table A2) |
| 検証・test split | 文書内容ハッシュの先頭 8 バイトの mod 100 で test(0)・validation(1)・training(2〜99) に分割。検証 10,001,497 トークン（44,351,437 バイト）、test 10,009,889 トークン（44,371,521 バイト）、訓練 24,000,067,249 トークン（5B run は 5.0B を使用） | (p.19, Table A2) |
| 比較対象 | MoE-12・MoE-18・非再訪 control・looped MoE（SMELT recipe）。追加で MoE-12+1 visit・deeper control・MoE-12+2×experts・MoE-24・MoE-36 など | (p.4, p.5, Table A1) |

**Table A1 — 全モデルの構成と予算（相対）**（p.17, Table A1）。層は prefix + core×visits + suffix。heads は query ヘッド数×head 次元、experts は層ごと（prefix / core / suffix）。予算は各スケールの基準行に対する相対値（%）。注記: MoE-12 の 4 行目の residual scaling は MoE-12 の中間 6 層の出力射影を変える。top-8 が既定で、手順 1 の top-9 は評価エキスパート幅（9×384 = 8×432）を保つ。「Active」は 1 トークンあたり適用するパラメータ数（M）。太字（原表）は設計上、揃えない予算。

| モデル | 層 | 幅 | Heads | Experts | Expert 幅 | a | Active (M) | Stored | FLOPs | KV |
|---|---|---|---|---|---|---|---|---|---|---|
| **5 段階（1.3B 保存・0.2B active）** | | | | | | | | | | |
| MoE-12 | 12 | 1280 | 10×128 | 64 | 432 | 1 | 204 | 基準 | 基準 | 基準 |
| 1 MoE-12 with finer experts | 12 | 1280 | 10×128 | 72 (top-9) | 384 | 1 | 204 | +0.01 | +0.02 | 0.00 |
| 2 MoE-18（Muon では LoopTitan-Base） | 18 | 1056 | 12×88 | 58 | 384 | 1 | 220 | −0.27 | +2.33 | +3.12 |
| 3 MoE-18 with the recipe's expert layout | 3+12+3 | 1056 | 12×88 | 88/44/88 | 384 | 1 | 220 | +0.83 | +2.33 | +3.12 |
| 4 Non-revisit control | 3+12+3 | 1056 | 12×88 | 88/44/88 | 384 | 1/2 | 220 | +0.83 | +2.33 | +3.12 |
| 5 Looped MoE | 3+6×2+3 | 1056 | 12×88 | 88 | 384 | 1/2 | 220 | −0.27 | +2.44 | +3.12 |
| **looped MoE の変種** | | | | | | | | | | |
| Experts revisited | 3+6×2+3 | 1056 | 12×88 | 88 | 384 | 1/2 | 220 | +0.88 | +2.44 | +3.12 |
| Experts and router revisited | 3+6×2+3 | 1056 | 12×88 | 88 | 384 | 1/2 | 220 | +0.83 | +2.44 | +3.12 |
| 3 visits | 3+4×3+3 | 1056 | 12×88 | 88/134/88 | 384 | 1/3 | 221 | +0.11 | +2.55 | +3.12 |
| 4 visits | 3+3×4+3 | 1056 | 12×88 | 88/179/88 | 384 | 1/4 | 222 | +0.01 | +2.66 | +3.12 |
| **MoE-12 への residual scaling、24・36 層の標準 MoE** | | | | | | | | | | |
| MoE-12 with residual scaling | 3+6+3 | 1280 | 10×128 | 64 | 432 | 1/2 | 204 | 0.00 | 0.00 | 0.00 |
| MoE-24 | 24 | 896 | 14×64 | 62 | 320 | 1 | 208 | +0.33 | −0.69 | 0.00 |
| MoE-36 | 36 | 704 | 16×44 | 66 | 256 | 1 | 195 | +0.45 | −2.63 | +3.12 |
| **計算量・エキスパート拡張（設計上、予算を一部揃えない）** | | | | | | | | | | |
| MoE-12+1 visit | 3+6×2+3 | 1280 | 10×128 | 64 | 432 | 1/2 | 305 | 0.00 | +31.46 | +50.00 |
| Deeper control | 18 | 1280 | 10×128 | 42 | 432 | 1 | 305 | +0.13 | +31.36 | +50.00 |
| MoE-12+2× experts | 12 | 1280 | 10×128 | 128 | 432 | 1 | 205 | +96.72 | +0.19 | 0.00 |
| **3.0B 設定（0.5B active）** | | | | | | | | | | |
| Standard MoE, 16 layers | 16 | 2048 | 16×128 | 64 | 448 | 1 | 497 | 基準 | 基準 | 基準 |
| Standard MoE, 24 layers | 24 | 1672 | 19×88 | 60 | 392 | 1 | 521 | +0.40 | +2.55 | +3.12 |
| Non-revisit control | 4+16+4 | 1672 | 19×88 | 92/46/92 | 392 | 1/2 | 521 | +2.52 | +2.55 | +3.12 |
| Looped MoE | 4+8×2+4 | 1672 | 19×88 | 92 | 392 | 1/2 | 523 | +0.93 | +2.67 | +3.12 |

補足 (p.17, p.18): 部分再訪の 2 変種では、共有しない core パラメータは visit ごとに別コピー（Appendix D.1）。MoE-12 の residual scaling の 2 要素は、「学習率の部分」（出力射影の学習率を半分、weight decay 係数を 2 倍）と「初期化の部分」（出力射影の初期標準偏差を半分、乱数列は同じ）。3.0B 設定では LoopTitan-Base は 24 層標準 MoE + Muon。予算の最大差は主設定で 3.125%（KV cache、6,336 対 6,144 バイト/トークン）。公開 looped recipe の設定は 5% 以内（Table B9）(p.16)。looped MoE の 1 トークンあたり適用パラメータは 220M（distinct 147M）、MoE-12+1 visit は 305M（distinct 204M）(p.16)。deeper control は MoE-12+1 visit に対して保存 +0.13%、FLOPs −0.07%、KV 同じ (p.16)。3.0B 設定の looped MoE は主設定の比率（幅比 0.82、head 次元 88、エキスパート 1.4 倍・幅 0.9 倍）を保つ (p.18)。MoE-24 と MoE-36 は MoE-12 の資源で幅を深さに換えたもので、expert 幅と model 幅の比は MoE-18 に近い (p.17, p.18)。

**Table A3 — MoE-12 と SMELT の比較**（p.20, Table A3）

| 項目 | SMELT 公表値 [40] | 本論文 |
|---|---|---|
| **標準 MoE（本論文の MoE-12）** | | |
| 層×幅 | 12×1280 | 12×1280 |
| 層あたりエキスパート | 64, top-8 | 64, top-8 |
| 保存パラメータ | 1.32B | 1.318B |
| アクティブパラメータ | 0.207B（スパース率約 85%） | 0.204B |
| エキスパート幅 | 未報告 | 432 |
| attention | 未報告 | 10 query heads × 128 次元 |
| **looped MoE** | | |
| 2 回計算する層 | 保存層の中間半分 | 12 層中の中間 6 層（計算 18 層） |
| visit 間で共有 | core パラメータすべて | attention・ルータ・norm・エキスパート |
| residual scale | core の 2 枝に 1/2、外側は 1 | 同じ |
| visit 数 | 固定、両 visit に勾配 | 同じ |
| 損失 | 最終出力の交差エントロピー | 同じ |
| 層あたりエキスパート | 96 | 88（幅 384。3 つの予算が揃う数） |

### 主結果

**Fig. 1 / Table 1 — 予算一致で見た recipe の分解**（p.2, Fig. 1、p.6, Table 1）。値は test mBPB の変化（負が利得）、各オプティマイザの校正済み学習率。「Step」列は Fig. 1 の行に対応し、Total は looped MoE − 標準 MoE（丸め前の値から計算）。24B トークンでは MoE-18 を学習していないため、結合セルは「non-revisit control − 標準 MoE」（形状変更＋配置＋residual scaling の合計）。5B の行は 3 シード平均差 ± 1 標準誤差（各オプティマイザ自身の s）。他の行は seed 42。

| 保存パラメータ | トークン | オプティマイザ | 形状変更（MoE-12→MoE-18） | 配置 + residual scaling（→ non-revisit control） | 再訪（→ looped MoE） | Total |
|---|---|---|---|---|---|---|
| 1.3B | 5B | AdamW | −4.5±1.1 | −2.6±1.1 | +0.7±1.1 | −6.3±1.1 |
| 1.3B | 5B | Muon | −3.0±0.5 | −0.8±0.5 | +0.6±0.5 | −3.2±0.5 |
| 1.3B | 10B | AdamW | −6.9 | −2.4 | +0.1 | −9.2 |
| 1.3B | 10B | Muon | −5.1 | +0.8 | −0.4 | −4.6 |
| 1.3B | 20B | AdamW | −6.2 | −3.0 | +1.0 | −8.2 |
| 1.3B | 20B | Muon | −5.2 | +0.6 | −0.4 | −5.0 |
| 3.0B | 12B | AdamW | −6.0 | −1.6 | +0.3 | −7.4 |
| 3.0B | 12B | Muon | −3.8 | −0.2 | −1.3 | −5.3 |
| 3.0B | 24B | AdamW | （結合）−7.6 | | +0.8 | −6.8 |
| 3.0B | 24B | Muon | （結合）−4.5 | | −1.1 | −5.7 |

（p.6, Table 1）。3.0B では形状変更は「16 層・幅 2048 → 24 層・幅 1672」、non-revisit control は 4+16+4（外側・中間・外側）(p.6)。10B・20B は 5B run の継続、3.0B は別 run (p.6)。再計算（本ワーカー）: 行ごとの 3 段の和と Total は丸め誤差の範囲（最大 0.1）で一致する（例: 5B AdamW −4.5−2.6+0.7 = −6.4 に対し Total −6.3）。

Fig. 1 の図示値（p.2, Fig. 1）: AdamW で 標準 MoE から形状変更 −4.5、配置 + residual scaling −2.6、再訪 +0.7、全体 −6.3。Muon で −3.0、−0.8、+0.6、全体 −3.2。再訪行のノイズ帯は ±2.1（AdamW）と ±1.0 mBPB（Muon）で、non-revisit control の周りの 2 標準誤差。

**本文の主要な定量記述**（Section 3）

- looped MoE は MoE-12 より test loss が AdamW で 6.3、Muon で 3.2 mBPB 低い。non-revisit control の 3 シード平均損失は looped MoE より AdamW で 0.7、Muon で 0.6 mBPB 低く、どちらも 2 標準誤差内でシードによって符号が変わる (p.6, Table B2)。
- 形状変更は AdamW で 4.5 mBPB（recipe の利得の 70.1%）、Muon で 3.0 mBPB（ほぼ全部）(p.6)。Muon では利得の大半が「深く細い stack」から来る (p.6, Fig. B2)。4 通りの深さ（12〜36 層、各 1 シード）では 18 層が両オプティマイザで最小損失 (p.6, Fig. B3)。
- SMELT の深さ掃引（MoE-12 規模）では 18 層の標準 MoE は 12 層より検証損失が 0.5% 高く、looped モデルは計算 18 層が最良だった。SMELT は共有層の方が最適化しやすいと提案している。本論文では 3 シードで MoE-18 が MoE-12 より AdamW で 4.5、Muon で 3.0 mBPB 低い。両掃引はデータ・学習率スケジュール・学習長が異なる（SMELT は 1 アクティブパラメータあたり最大約 1,000 トークン、本論文の MoE-12 は 24.6）。標準 MoE の最良深さがなぜ違うかは未解決 (p.6)。
- 配置 + residual scaling は AdamW で 2.6 mBPB（ノイズ外）、Muon で 0.8（ノイズ内）。個別（seed 42）では residual scaling が AdamW で 3.6、Muon で 0 (p.7)。
- 全設定・両オプティマイザで形状変更は 3.0〜6.9 mBPB で、他のどの段より大きい (p.7, Table 1, Table B6)。10B・20B・3.0B 両設定（各 1 シード）の再訪の段は +1.0 〜 −1.3 mBPB の範囲でノイズ内。−1.3 は大きいモデル + Muon で、non-revisit control が recipe の利得の 75.3% を得ている。3.0B を 12B から 24B に倍にしても再訪の段はノイズ内（Muon −1.1、AdamW +0.8）で、non-revisit control は AdamW で利得のすべて、Muon で 80% を得た (p.7)。

**Table B6 — 5B 超と 3.0B 設定での looped MoE と non-revisit control**（p.24, Table B6）。seed 42 の test BPB と looped MoE − non-revisit control（mBPB）。

| 保存 | トークン | オプティマイザ | 標準 MoE | 形状変更後 | non-revisit control | looped MoE | looped − non-revisit control (mBPB) |
|---|---|---|---|---|---|---|---|
| 1.3B | 10B | AdamW | 0.9583 | 0.9514 | 0.9490 | 0.9491 | +0.1 |
| 1.3B | 10B | Muon | 0.9403 | 0.9353 | 0.9361 | 0.9357 | −0.4 |
| 1.3B | 20B | AdamW | 0.9263 | 0.9201 | 0.9171 | 0.9181 | +1.0 |
| 1.3B | 20B | Muon | 0.9135 | 0.9083 | 0.9090 | 0.9085 | −0.4 |
| 3.0B | 12B | AdamW | 0.9143 | 0.9083 | 0.9067 | 0.9070 | +0.3 |
| 3.0B | 12B | Muon | 0.9003 | 0.8966 | 0.8963 | 0.8950 | −1.3 |
| 3.0B | 24B | AdamW | 0.8839 | − | 0.8763 | 0.8771 | +0.8 |
| 3.0B | 24B | Muon | 0.8734 | − | 0.8689 | 0.8678 | −1.1 |

（p.24, Table B6）。形状変更後は 1.3B で MoE-18、3.0B で幅 1672 の 24 層標準 MoE。どの設定でも looped − non-revisit control は両オプティマイザで +1.0 〜 −1.3 mBPB のノイズ内 (p.23)。

**Section 4 — residual scaling の効果（Fig. 3）**（p.8, Fig. 3, p.7）

| 変更 | AdamW | Muon |
|---|---|---|
| recipe 内: non-revisit control の中間 12 層に a=1/2 | −3.6（ノイズ外） | −0.9（ノイズ内） |
| MoE-12 の中間 6 層に a=1/2 | −1.4（ノイズ内） | +0.6（ノイズ内） |
| MoE-12 で中間層の出力射影だけ学習率 ×1/2・weight decay ×2 | −0.8（ノイズ内） | +1.4（ノイズ内） |
| MoE-12 で全体の学習率 ×1/2（AdamW のみ） | +7.2（ノイズ外） | — |

（p.8, Fig. 3a。値は test mBPB で「同じモデルで変更なし」との差、1.3B・5B トークン）。AdamW では全体の学習率を半分にすると +7.2、中間層の出力射影だけなら −0.8 なので、これらの層は小さなステップに耐えるが、モデル全体は耐えない (p.8)。

Fig. 3b（共通ピーク学習率ごとの looped MoE − MoE-12、1 シード/点）(p.8, Fig. 3b, p.23, Table B3): 校正済み学習率で AdamW −9.0、Muon −3.7。図中に記された値は AdamW 3e-4 で −0.6。どの学習率でも Muon の recipe 利得は小さい（校正済み 3.7 対 9.0 mBPB、seed 42）(p.8)。

**Table B3 — 学習率校正**（p.23, Table B3）。上段は 5B トークンの完全な run（MoE-12 と looped MoE）。Looped−MoE-12 は test の差（mBPB）。

| ピーク学習率 | MoE-12 Val. BPB | MoE-12 Test BPB | Looped MoE Val. BPB | Looped MoE Test BPB | Looped − MoE-12 Test (mBPB) |
|---|---|---|---|---|---|
| **AdamW** | | | | | |
| 1.5e-4 | 1.0837 | 1.0814 | 1.0857 | 1.0837 | +2.29 |
| 3e-4 | 1.0320 | 1.0299 | 1.0311 | 1.0293 | −0.63 |
| 6e-4 | 1.0064 | 1.0047 | 1.0037 | 1.0018 | −2.81 |
| 1.2e-3 | 1.0013 | 0.9995 | 0.9922 | 0.9905 | −8.99 |
| 1.7e-3 | 1.0014 | 0.9998 | 0.9940 | 0.9920 | −7.78 |
| 2.4e-3 | 1.0095 | 1.0077 | 0.9988 | 0.9970 | −10.70 |
| 3.4e-3 | 1.1384 | 1.1354 | 1.0061 | 1.0044 | −131.05 |
| **Muon** | | | | | |
| 3e-4 | 1.0080 | 1.0064 | 1.0081 | 1.0063 | −0.07 |
| 6e-4 | 0.9854 | 0.9837 | 0.9837 | 0.9820 | −1.64 |
| 1.2e-3 | 0.9770 | 0.9755 | 0.9737 | 0.9719 | −3.64 |
| 1.7e-3 | 0.9761 | 0.9744 | 0.9724 | 0.9707 | −3.70 |
| 2.4e-3 | 0.9763 | 0.9747 | 0.9725 | 0.9707 | −4.02 |
| 3.4e-3 | 0.9782 | 0.9764 | 0.9732 | 0.9714 | −4.97 |

下段は 3.0B 設定の 16 層標準 MoE（幅 2048、保存 3.0B）の 1.5B トークン掃引（定数 phase は update 1,144 まで、減衰 286 更新）。検証 BPB 最小が校正点で、長い run の学習率は両オプティマイザで 1.7e-3。

| ピーク学習率 | 標準 MoE AdamW Val. | AdamW Test | 標準 MoE Muon Val. | Muon Test |
|---|---|---|---|---|
| 6e-4 | 1.1041 | 1.1013 | 1.0743 | 1.0718 |
| 8.5e-4 | 1.0918 | 1.0890 | 1.0613 | 1.0587 |
| 1.2e-3 | 1.0841 | 1.0813 | 1.0519 | 1.0496 |
| 1.7e-3 | 1.0823 | 1.0797 | 1.0476 | 1.0452 |
| 2.4e-3 | 1.0945 | 1.0916 | 1.0466 | 1.0443 |
| 3.4e-3 | − | − | 1.0492 | 1.0466 |

（p.23, Table B3。AdamW の検証最小は 1.7e-3、Muon の検証最小は 2.4e-3 で当てはめた最適値 2.23e-3。これに 0.771 を掛けて 1.72e-3、最寄りの格子点 1.7e-3 とした (p.18)）。

**Table B4 — 学習長ごとの当てはめ最適学習率**（p.23, Table B4）。主設定の検証 BPB に対する、対数学習率の放物線の頂点。

| トークン | AdamW MoE-12 | AdamW Looped MoE | Muon MoE-12 | Muon Looped MoE |
|---|---|---|---|---|
| 0.625B | 1.46e-3 | 1.41e-3 | 2.55e-3 | 3.0e-3 |
| 1.25B | 1.45e-3 | 1.35e-3 | 2.25e-3 | 2.86e-3 |
| 2.5B | 1.45e-3 | 1.32e-3 | 2.07e-3 | 2.40e-3 |
| 5B | 1.43e-3 | 1.27e-3 | 1.90e-3 | 1.97e-3 |

（p.23, Table B4）。AdamW の最適値は全長で 1.27e-3〜1.46e-3 に収まり 1 格子幅（1.2e-3〜1.7e-3）以内、Muon は学習長とともに下がる (p.21)。学習率の感度: MoE-12 は Muon で 1.2e-3 から 3.4e-3 の間 test BPB の変化が最大 2.0 mBPB、AdamW では 2.4e-3（校正値の 2 倍）で +8.2、3.4e-3 で +135.9 mBPB (p.21)。共通学習率が 3e-4（AdamW 校正値の 1/4）では 2 モデルは一致（AdamW で 0.6、Muon で 0.1 mBPB 差）。AdamW で校正値の 2 倍では looped が 10.7 mBPB 低く（MoE-12 の損失が速く上がるため）、3.4e-3 では MoE-12 が 1.135 test BPB で looped が 131.1 低い (p.21)。

**Section 5 — 計算量を足す設定（Fig. 4）**（p.9, Fig. 4）。MoE-12（1.3B 保存・5B トークン）を基準に、追加の保存パラメータ・学習計算・KV cache と、test mBPB の変化（負が利得、同じオプティマイザの MoE-12 との差）。

| モデル | Stored | Compute | KV cache | AdamW | Muon |
|---|---|---|---|---|---|
| MoE-12+1 visit | 0 | +31% | +50% | −14.8 | −11.5 |
| Deeper control | 0 | +31% | +50% | 未実行 | −10.4（visit の利得の 90%） |
| MoE-12+2×experts | +97% | 0 | 0 | −14.3 | −9.3 |
| MoE-12 on 1.31×tokens | 0 | +31% | 0 | −16.3 | −13.4 |

（p.9, Fig. 4）。最下行は追加 visit の計算量を追加の学習トークンに回した場合（内挿値、Table B7）。deeper control は Muon のみで学習し、residual scaling を使うのは MoE-12+1 visit のみ。Muon の点は 3 シード平均、他は seed 42。影の帯は追加 visit の Muon 平均の周り ±1.0 mBPB（2 標準誤差、各 3 シード）で、deeper control はその帯のすぐ外 (p.9)。

- MoE-12+2×experts は MoE-12 に対し Muon で 9.3、AdamW で 14.3 mBPB の利得。MoE-12+1 visit は Muon で 11.5、AdamW で 14.8。Muon では追加 visit がエキスパート倍増を上回る（ノイズ外）。AdamW では 2 つの利得が一致（各 1 シード）(p.9)。
- 追加 visit の計算量で MoE-12 を 1.31 倍のトークンで学習させると、Muon では少なくとも追加 visit と同等の利得（内挿で 13.4 mBPB、seed 42）(p.9)。
- deeper control は MoE-12 に対し 10.4 mBPB の利得で、visit の利得の 90.2%。3 シードでは MoE-12+1 visit の損失が deeper control より 1.1 mBPB 低く、全シードで低い（ノイズ外、visit の利得の約 1/10）(p.9)。

**Fig. 5 — オプティマイザと recipe、LoopTitan-Base**（p.10, Fig. 5）

Fig. 5a（MoE-12 + AdamW を基準とした test mBPB、校正済み学習率、1.3B・5B）:

| モデル | AdamW | Muon |
|---|---|---|
| MoE-12（標準 MoE） | 0（基準） | −23.6 |
| MoE-18（recipe の形状） | −4.5 | −26.6（LoopTitan-Base） |
| looped MoE（SMELT の recipe） | −6.3 | −26.8 |

（p.10, Fig. 5a。3 シード平均。影の帯は ±2.1 mBPB。）

Fig. 5b（LoopTitan-Base + Muon に対する test mBPB、9 つの公開 looped 設計を LoopTitan 上で同一プロトコルに適合させたもの。looped MoE、MoE-18 は 3 シード平均、他の 8 設計は 1 シード。影の帯は ±1.4 mBPB）:

| 設計（本論文の適応） | vs LoopTitan-Base (Muon) |
|---|---|
| Middle half run twice（looped MoE） | −0.2 |
| Double-expert core visited twice | +2.6 |
| Short middle loop, four visits | +7.3 |
| All layers twice, LoRA per visit | +7.4 |
| Experts shared by four layers | +11.5 |
| Sampled depth, random start | +14.1 |
| Tied core ×8, input injected | +19.8 |
| Loop with two EMA memories | +20.9 |
| Loop with a learned exit gate | +42.7 |

（p.10, Fig. 5b。原論文の元の設定ではなく、本論文の統一的な適応を反映）。

- 主設定で MoE-12 を AdamW から Muon に替えると 23.6 mBPB 改善し、AdamW 下の recipe の利得（6.3）の 3.7 倍。あらゆる設定で、標準 MoE を Muon にする利得は AdamW 下の recipe 利得を超える。この差は学習が長いほど縮み、20B トークン（最長の 1.3B）でも Muon は MoE-12 で 12.8 mBPB、AdamW 下 recipe 利得の 1.6 倍。内挿では Muon は 5B で約 1.5 倍、20B で約 1.4 倍の学習トークンに相当（seed 42, Table B7）(p.10)。
- Muon 下で looped MoE − LoopTitan-Base は主設定で −0.2 mBPB（各 3 シード）、大きいモデルで −1.6（各 1 シード）。どちらも 2 標準誤差（1.0 と 1.7 mBPB）以内で、10B・20B でも同様 (p.10)。AdamW では looped MoE が MoE-18 に対し 1.9 mBPB 利得（ノイズ内）。non-revisit control は MoE-18 に対し 2.6 mBPB 利得（ノイズ外）なので、looped MoE の利得は再訪由来ではない (p.10, p.11)。
- 密モデルでは Muon のような行列オプティマイザが十分チューニングされた AdamW に対して持つ利得は、モデルサイズとともに縮む [42]。アーキテクチャの利得もベースラインが十分訓練されていると縮む [24, 35] (p.10)。

**Table B8 — オプティマイザ変更と recipe の利得の比較**（p.28, Table B8）。校正済み学習率での差 A−B（test mBPB）。Ratio は 1 列目 ÷ 2 列目。3.0B 設定では標準 MoE は 16 層・幅 2048、LoopTitan-Base は幅 1672 の 24 層標準 MoE + Muon。

| 保存 | トークン | Muon−AdamW（標準 MoE） | looped MoE−標準 MoE（ともに AdamW） | Ratio | LoopTitan-Base−標準 MoE（AdamW） | looped MoE−LoopTitan-Base（ともに Muon） |
|---|---|---|---|---|---|---|
| 1.3B | 5B | −23.6 | −6.3 | 3.7 | −26.6 | −0.2 |
| 1.3B | 10B | −17.9 | −9.2 | 2.0 | −23.0 | +0.4 |
| 1.3B | 20B | −12.8 | −8.2 | 1.6 | −18.0 | +0.2 |
| 3.0B | 12B | −14.0 | −7.4 | 1.9 | −17.8 | −1.6 |

（p.28, Table B8）。5B の行は 3 シード平均差（Table 1）、他は seed 42。

**Table B5 — 5B トークンでの全モデル**（p.24, Table B5）。seed 42 の test BPB と GPU 時間。Δ は seed 42 の、3 seeds は 3 シード平均の、それぞれ同じオプティマイザの MoE-12 に対する test mBPB。最後の列は seed 42 の Muon − AdamW（test mBPB）。「3 seeds」が空欄のモデルは seed 42 のみ（3 シードのある MoE-18 + 配置の AdamW を除く）、deeper control は Muon のみ。GPU 時間は完走した run のもの。MoE-12+1 visit・MoE-24・MoE-36・deeper control は activation checkpointing で学習。

| モデル | AdamW Test | Δ | 3 seeds | GPU h | Muon Test | Δ | 3 seeds | GPU h | Muon−AdamW |
|---|---|---|---|---|---|---|---|---|---|
| **5 段階** | | | | | | | | | |
| MoE-12 | 0.9995 | 0 | 0 | 35.4 | 0.9744 | 0 | 0 | 35.6 | −25.16 |
| MoE-12 with finer experts | 0.9953 | −4.22 | | 37.7 | 0.9735 | −0.86 | | 36.5 | −21.79 |
| MoE-18 | 0.9926 | −6.91 | −4.5 | 40.2 | 0.9702 | −4.21 | −3.0 | 38.8 | −22.45 |
| MoE-18 with the recipe's expert layout | 0.9936 | −5.91 | | 38.9 | 0.9710 | −3.36 | | 38.7 | −22.61 |
| Non-revisit control | 0.9906 | −8.89 | −7.0 | 40.5 | 0.9710 | −3.33 | −3.8 | 40.4 | −19.60 |
| Looped MoE | 0.9905 | −8.99 | −6.3 | 40.9 | 0.9707 | −3.70 | −3.2 | 39.0 | −19.87 |
| **looped MoE の変種** | | | | | | | | | |
| Experts revisited | 0.9942 | −5.34 | | 41.0 | 0.9712 | −3.19 | | 39.2 | −23.00 |
| Experts and router revisited | 0.9903 | −9.20 | | 40.9 | 0.9695 | −4.88 | | 39.2 | −20.83 |
| Looped MoE, 3 visits | 0.9927 | −6.83 | | 41.5 | 0.9709 | −3.52 | | 41.5 | −21.84 |
| Looped MoE, 4 visits | 0.9925 | −7.08 | | 41.7 | 0.9726 | −1.73 | | 41.7 | −19.81 |
| **MoE-12 の中間 6 層に residual scaling** | | | | | | | | | |
| MoE-12 with residual scaling | 0.9955 | −4.01 | −1.4 | 42.0 | 0.9745 | +0.10 | | 42.0 | −21.05 |
| MoE-12, learning-rate part | 0.9967 | −2.85 | | 35.5 | 0.9753 | +0.96 | | 37.3 | −21.35 |
| MoE-12, initialization part | 0.9972 | −2.30 | | 35.4 | 0.9735 | −0.91 | | 37.6 | −23.77 |
| **24・36 層の標準 MoE** | | | | | | | | | |
| MoE-24 | 0.9974 | −2.18 | | 63.4 | 0.9729 | −1.53 | | 62.1 | −24.50 |
| MoE-36 | 1.0099 | +10.40 | | 55.9 | 0.9772 | +2.78 | | 53.9 | −32.78 |
| **計算量・エキスパート拡張（予算一致ではない）** | | | | | | | | | |
| MoE-12 +1 visit | 0.9847 | −14.80 | | 45.6 | 0.9621 | −12.24 | −11.5 | 44.5 | −22.60 |
| Deeper control | − | − | − | − | 0.9639 | −10.43 | −10.4 | 51.3 | − |
| MoE-12 +2×experts | 0.9852 | −14.29 | | 38.6 | 0.9645 | −9.85 | −9.3 | 36.8 | −20.72 |

（p.24, Table B5）。両オプティマイザで学習した全モデルは Muon の方が低損失で、その差は 19.6〜32.8 mBPB (p.24)。

**Table B7 — 利得を等価な学習トークンに換算**（p.27, Table B7）。MoE-12 の test 損失を 5B・10B・20B（各 1 シード）の間で対数トークンに対し線形補間（外挿はしない）。3 点は初期学習を共有するため独立ではない。各利得は 5B・seed 42。「Tokens (×)」は MoE-12 が同じ test 損失に達する 5B の倍数。

| モデル | AdamW Gain (mBPB) | AdamW Tokens (×) | Muon Gain (mBPB) | Muon Tokens (×) |
|---|---|---|---|---|
| MoE-18（形状変更） | 6.9 | 1.12 | 4.2 | 1.09 |
| Non-revisit control | 8.9 | 1.16 | 3.3 | 1.07 |
| Looped MoE（recipe） | 9.0 | 1.16 | 3.7 | 1.08 |
| MoE-12+1 visit | 14.8 | 1.28 | 12.2 | 1.28 |
| Deeper control | − | − | 10.4 | 1.24 |
| MoE-12+2×experts | 14.3 | 1.27 | 9.9 | 1.22 |
| MoE-12 on 1.31 times the tokens | 16.3 | 1.31 | 13.4 | 1.31 |

下段: 同じ test 損失に達するための MoE-12 のトークン数の比較。

| MoE-12 が同じ test 損失に達する点 | Muon でのトークン | AdamW でのトークン（Muon の倍数） |
|---|---|---|
| Muon の 5B の損失（AdamW に対し 25.2 mBPB の利得） | 5B | 1.53 |
| AdamW の 10B の損失 | 6.9B | 1.44 |
| AdamW の 20B の損失 | 14.4B | 1.39 |

（p.27, Table B7）。1.31 倍トークンの利得は run ではなく内挿推定。対数トークンの 2 次式を使うと各倍率の変化は最大 0.03 で、この行は 17.4 と 14.3 mBPB になる (p.27)。

**Table B9 — 9 つの公開 looped recipe（12 構成）を同一プロトコルで比較**（p.28, Table B9）。seed 42・5B トークン、特記なければ AdamW 1.2e-3・Muon 1.7e-3。最後の 3 列は test mBPB から MoE-12（同じオプティマイザ）と LoopTitan-Base（Muon）を引いたもの。Fig. 5b は LoopTitan-Base の seed 42 ではなく 3 シード平均を引くため、1 シードの値はすべて同じ量だけ小さくなり、looped MoE は 3 シード平均間で −0.2 になる (p.28)。基準 test BPB は 0.9995（MoE-12 AdamW）、0.9744（MoE-12 Muon）、0.9702（LoopTitan-Base）。Budgets は MoE-12 に対する保存パラメータ・学習 FLOPs/トークン・KV cache（%）で、sampled depth は深さの期待 FLOPs。

| 設計 | 出典 | 層 | Stored % | FLOPs % | KV % | vs MoE-12 AdamW | vs MoE-12 Muon | vs LoopTitan-Base Muon |
|---|---|---|---|---|---|---|---|---|
| Middle half run twice（looped MoE） | [40] | 3+6×2+3 | −0.3 | +2.4 | +3.1 | −8.99 | −3.70 | +0.51 |
| three visits | | 3+4×3+3 | +0.1 | +2.5 | +3.1 | −6.83 | −3.52 | +0.69 |
| four visits | | 3+3×4+3 | 0.0 | +2.7 | +3.1 | −7.08 | −1.73 | +2.48 |
| per-visit residual split | [18] | 3+6×2+3 | −0.3 | +2.4 | +3.1 | −7.51 | −4.09 | +0.12 |
| Double-expert core visited twice | [41] | 2+4×2+2 | 0.0 | +0.1 | 0.0 | −2.29 | −0.83 | +3.38 |
| Short middle loop, four visits | [8] | 2+2×4+2 | −0.1 | +0.2 | 0.0 | +2.72 | +3.88 | +8.09 |
| All layers twice, LoRA per visit | [2] | 6×2 | +0.3 | +3.1 | 0.0 | −2.19 | +3.93 | +8.14 |
| Experts shared by four layers | [22] | 3 groups×4 | +0.2 | +0.6 | 0.0 | +4.42 | +8.07 | +12.29 |
| Sampled depth, random start | [16] | 1+2×4+1 | 0.0 | −0.1 | +4.2 | +435.61 | +10.68 | +14.89 |
| 同上（深さを micro-batch ごとに平均 4 でサンプル、最後の 2 visit に勾配、深さ 4 で評価、AdamW 3e-4） | | | | | | +49.57 | − | − |
| Tied core×8, input injected | [21] | 2+1×8+2 | −0.3 | +2.4 | 0.0 | +15.90 | +16.33 | +20.54 |
| Loop with two EMA memories | [17] | 4×3 | 0.0 | +0.4 | 0.0 | +7.96 | +17.47 | +21.68 |
| Loop with a learned exit gate | [50] | 4×3 | −0.1 | 0.0 | 0.0 | +33.75 | +39.26 | +43.47 |

（p.28, Table B9）。行は Fig. 5b と同じ順（原表では保持した機構を灰色で示す）。LoopTitan は 9 つの公開 recipe を 12 構成として実装する。looped MoE の recipe [40] が 4 構成（2・3・4 visit と、別論文 [18] の visit ごとの residual 分割）で、他の 8 recipe が 1 構成ずつ (p.28, p.29)。

- looped MoE の 4 構成: Muon 下で LoopTitan-Base は 2 visit・3 visit・residual split の各構成と seed 42 で同等。4 visit は LoopTitan-Base より 2.5 mBPB 高い（ノイズ外）。per-visit residual split は両オプティマイザで looped MoE と同等（差 1.5 と 0.4 mBPB）。2・3 visit と residual split は両オプティマイザで MoE-12 より低く、いずれもノイズ外。4 visit は AdamW のみで、Muon の 1.73 mBPB 利得はちょうどノイズ内（2 標準誤差 1.74）(p.29)。
- 適応: 各構成はソース論文の機構を保ち、深さ・幅・配置を MoE-12 の 3 予算の 5% 以内に収める。ソースが dense や事前学習モデルを使う場合は、その loop 機構をスクラッチ学習の MoE に適用した。各構成は推論時の深さで評価。この比較は recipe 全体を同一プロトコルで試すもので、loop 機構の順位づけではない (p.29)。
- 学習率: 校正は MoE-12 と looped MoE でオプティマイザごとに 1 回行い、他の構成は継承する。唯一の例外は sampled-depth [16] の適応を AdamW で学習する場合で、プロトコルの AdamW 率（1.2e-3）では学習が進まない（MoE-12 より 435.6 mBPB 高い）。4 つの学習率を調べて 3e-4 を選び、MoE-12 より 49.6 mBPB 高かった (p.29)。

### Ablation・分析

**Table B1 — シード間変動**（p.22, Table B1）。主設定の test BPB。SD は各行の 3 run の標準偏差（mBPB）、オプティマイザごとにプールした値が最下行。

| モデル | オプティマイザ | seed 42 | seed 43 | seed 44 | 平均 | SD (mBPB) |
|---|---|---|---|---|---|---|
| Looped MoE | AdamW | 0.9905 | 0.9925 | 0.9904 | 0.9912 | 1.20 |
| Non-revisit control | AdamW | 0.9906 | 0.9923 | 0.9886 | 0.9905 | 1.85 |
| MoE-12 | AdamW | 0.9995 | 0.9971 | 0.9959 | 0.9975 | 1.86 |
| MoE-18 | AdamW | 0.9926 | 0.9935 | 0.9930 | 0.9930 | 0.46 |
| MoE-18 with the recipe's expert layout | AdamW | 0.9936 | 0.9955 | 0.9931 | 0.9941 | 1.25 |
| MoE-12 with residual scaling | AdamW | 0.9955 | 0.9966 | 0.9962 | 0.9961 | 0.52 |
| **s under AdamW, six groups** | | | | | | **1.31** |
| Looped MoE | Muon | 0.9707 | 0.9704 | 0.9710 | 0.9707 | 0.28 |
| Non-revisit control | Muon | 0.9710 | 0.9701 | 0.9691 | 0.9701 | 0.96 |
| MoE-12+1 visit | Muon | 0.9621 | 0.9631 | 0.9619 | 0.9624 | 0.62 |
| Deeper control | Muon | 0.9639 | 0.9633 | 0.9633 | 0.9635 | 0.36 |
| MoE-12 | Muon | 0.9744 | 0.9740 | 0.9734 | 0.9739 | 0.49 |
| MoE-18 | Muon | 0.9702 | 0.9713 | 0.9712 | 0.9709 | 0.65 |
| MoE-12+2×experts | Muon | 0.9645 | 0.9640 | 0.9654 | 0.9647 | 0.69 |
| **s under Muon, seven groups** | | | | | | **0.62** |
| Registered s, the first six groups | | | | | | 1.03 |

（p.22, Table B1）。run 間標準偏差は AdamW 1.31、Muon 0.62 mBPB (p.22)。まず 4 つの主設定モデル（non-revisit control と looped MoE を両オプティマイザで、MoE-12+1 visit と deeper control を Muon で）を seed 43・44 で反復し、6 つの（モデル, オプティマイザ）組が各 3 run になった。次に MoE-12 と MoE-18 を両オプティマイザで、MoE-12+2×experts を Muon で、MoE-18 + 配置と MoE-12 + residual scaling を AdamW で反復し、合計 9 モデルになった (p.20, p.21)。s の自由度は AdamW 12（6 グループ）、Muon 14（7 グループ）。プール式は s² = Σ_g Σ_i (x_gi − x̄_g)² / (2G)（G は AdamW 6・Muon 7）(p.21)。

**Table B2 — 3 シードでの差の判定**（p.22, Table B2）。差 A−B のシード平均（test mBPB）、シードごとの値と標準誤差。Seeds は n_A 対 n_B。Verdict は平均（単一シードではない）がオプティマイザ自身の s での 2 標準誤差を下回れば「ノイズ内」、そうでなければ「ノイズ外」。Registered は pooled s での判定（原表は異なる箇所を太字）。

| 差 A−B (mBPB) | 42 | 43 | 44 | 平均 | SE | Seeds | Verdict | Registered |
|---|---|---|---|---|---|---|---|---|
| **AdamW** | | | | | | | | |
| Looped MoE − non-revisit control | −0.1 | +0.3 | +1.8 | +0.7 | 1.07 | 3 vs 3 | within noise | within noise |
| Looped MoE − MoE-18 | −2.1 | | | −1.9 | 1.07 | 3 vs 3 | within noise | beyond noise |
| Non-revisit control − MoE-18 | −2.0 | | | −2.6 | 1.07 | 3 vs 3 | beyond noise | beyond noise |
| Non-revisit control − MoE-18 with the recipe's expert layout | −3.0 | −3.3 | −4.6 | −3.6 | 1.07 | 3 vs 3 | beyond noise | beyond noise |
| MoE-12 with residual scaling − MoE-12 | −4.0 | | | −1.4 | 1.07 | 3 vs 3 | within noise | within noise |
| MoE-18 − MoE-12 | −6.9 | | | −4.5 | 1.07 | 3 vs 3 | beyond noise | beyond noise |
| Looped MoE − MoE-12 | −9.0 | | | −6.3 | 1.07 | 3 vs 3 | beyond noise | beyond noise |
| **Muon** | | | | | | | | |
| Looped MoE − non-revisit control | −0.4 | +0.3 | +1.8 | +0.6 | 0.50 | 3 vs 3 | within noise | within noise |
| Looped MoE − MoE-18 | +0.5 | | | −0.2 | 0.50 | 3 vs 3 | within noise | within noise |
| Non-revisit control − MoE-18 | +0.9 | | | −0.8 | 0.50 | 3 vs 3 | within noise | within noise |
| Non-revisit control − MoE-18 with the recipe's expert layout | +0.0 | | | −0.9 | 0.71 | 3 vs 1 | within noise | within noise |
| MoE-18 − MoE-12 | −4.2 | | | −3.0 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| Looped MoE − MoE-12 | −3.7 | | | −3.2 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| MoE-12+1 visit − deeper control | −1.8 | −0.2 | −1.4 | −1.1 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| MoE-12+1 visit − MoE-12+2×experts | −2.4 | | | −2.3 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| MoE-12+1 visit − MoE-12 | −12.2 | | | −11.5 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| Deeper control − MoE-12 | −10.4 | | | −10.4 | 0.50 | 3 vs 3 | beyond noise | beyond noise |
| 二つの差の差（2 標準誤差 2.57 mBPB）: residual-scaling の段（Muon − AdamW） | +3.0 | | | +2.7 | | | beyond noise | within noise |

（p.22, Table B2）。シード別の値は原表の着色行、他の行は seed 42 と平均のみ。1 対 1・3 対 1・3 対 3 シードの 2 標準誤差は AdamW で 3.7・3.0・2.1、Muon で 1.7・1.4・1.0、pooled s で 2.9・2.4・1.7 mBPB。Muon の MoE-18 + 配置は seed 42 のみ。residual scaling の段（Section 4）は「MoE-18 + 配置」から「non-revisit control」への段。最終行は両オプティマイザの s を合わせたもの（pooled s で 2 標準誤差 2.9）で、Muon の段は 3 シード対 1 シード、AdamW の段は各 3 シード (p.22)。

**形状変更の内訳と深さ**（Appendix B.5, p.25, p.26, Fig. B2, Fig. B3）。seed 42 で、形状変更の 2 段は両オプティマイザで効き方が違う。

| 段（seed 42） | AdamW | Muon |
|---|---|---|
| 細かいエキスパート（64→72 の小さいエキスパート） | −4.2（ノイズ外） | −0.9（ノイズ内） |
| 深く細く（12→18 層、MoE-18 になる） | −2.7（ノイズ内） | −3.4（ノイズ外） |
| recipe のエキスパート配置 | +1.0 | +0.8 |
| residual scaling（non-revisit control になる） | −3.0（3 シードでは −3.6、ノイズ外） | 0.0 |
| 再訪（looped MoE） | −0.1 | −0.4 |
| recipe 全体（looped MoE vs 標準 MoE） | −9.0 | −3.7 |

（p.26, Fig. B2）。配置の +1.0 と +0.8 はノイズ内。residual scaling は Muon で +0.03。再訪は seed 42 で 0.1 と 0.4 mBPB の利得、3 シードでは 0.7 と 0.6 のコスト（どちらもノイズ内）(p.25)。3 シード平均では全体 −6.3 と −3.2 (p.26)。

| 深さ（幅） | AdamW（vs MoE-12） | Muon（vs MoE-12） |
|---|---|---|
| MoE-18（18 層・幅 1056） | −6.9 | −4.2 |
| MoE-24（24 層・幅 896） | −2.2 | −1.5 |
| MoE-36（36 層・幅 704） | +10.4 | +2.8 |

（p.26, Fig. B3、seed 42、test mBPB）。MoE-24 は MoE-18 より AdamW で 4.7、Muon で 2.7 mBPB 高く、MoE-36 は 17.3 と 7.0 mBPB 高い。4 つの差はいずれもノイズ外 (p.25)。

**学習長依存性**（Appendix B.4, p.23, p.24, p.25, Fig. B1）。recipe の利得（looped − 標準、1 シード/点）。

| 設定 | AdamW | Muon |
|---|---|---|
| 1.3B・0.625B トークン | +3.4（ノイズ内） | +5.7（ノイズ外、looped の方が高損失） |
| 1.3B・20B トークン | −8.2 | −5.0 |
| 3.0B・1.5B トークン | −8.7 | −1.9 |
| 3.0B・24B トークン | −6.8 | −5.7 |

（p.25, Fig. B1。そのほかの点は図示のみで、数値はラベルが付いたもののみ）。AdamW では looped が 1.25B トークンから低い。Muon では 1.25B トークンで同等、2.5B から looped が低い。3.0B 設定ではどの長さ（1.5B から）でも、両オプティマイザで looped MoE の損失が 16 層標準 MoE より低い (p.23, p.24)。0.625B トークンでは recipe の利得がない (p.25)。

**学習率部分と初期化部分**（Appendix B.6, p.25, p.26）。MoE-12 では residual scaling とその 2 部分が中間 6 層だけを変える。recipe 内では non-revisit control の損失を AdamW で 3.6 mBPB 下げる（各 3 シード、ノイズ外）。MoE-12 では AdamW で 3 シード平均間 −1.4（ノイズ内）。2 部分は seed 42 のみで、MoE-12 の 3 シード平均に対し −0.8 と −0.3（ノイズ内）。Muon では residual scaling が non-revisit control を −0.9、MoE-12 を +0.6 変え、2 部分は MoE-12 を +1.42 と −0.45 変える（各 seed 42 対 3 シード平均）。いずれもノイズ内で、学習率部分だけぎりぎり（2 標準誤差 1.42 mBPB）(p.25)。AdamW で全体の学習率を半分にすると 6e-4 の格子点になり、weight decay 係数は据え置きなので 1 更新あたりの減衰が全層で半分になる。MoE-12 の損失は 3 シード平均に対し 7.2 mBPB 上がり（ノイズ外）、looped MoE は seed 42 に対し 11.3 mBPB 上がる。MoE-12 では学習率部分と全体半減が 8.0 mBPB 違う（ノイズ外）。Muon の格子には校正率の半分の点がなく、隣の 2 点は MoE-12 の seed 42 損失を 1.2e-3 で +1.1（ノイズ内）、6e-4 で +9.3 mBPB 変える (p.26)。

**追加計算量の分解**（Appendix B.7, p.26, p.27）。Muon で deeper control は 3 シードで追加 visit の利得の 90.2%、seed 42 のみでは 85.2% を得る。MoE-12+1 visit の損失は deeper control より 1.1 mBPB 低く、全シードで低くノイズ外（2 標準誤差 1.0）で、visit の利得の約 1/10 (p.26)。2 モデルは 1 層のエキスパート数（64 対 42）と residual scaling も違う。AdamW では MoE-12+1 visit と MoE-12+2×experts が一致（各 1 シードで 0.5 mBPB 差）(p.26)。MoE-12+1 visit の residual scaling 単独は、AdamW で MoE-12 の損失を −1.4（各 3 シード、ノイズ内）、Muon で +0.6（seed 42 対 3 シード、ノイズ内）変える。seed 42 では 1 回の追加 visit が MoE-12 に対し AdamW で 14.8、Muon で 12.2 mBPB 利得。その residual scaling を持つ MoE-12 に対しては 10.8 と 12.3 mBPB。residual scaling なしの visit は学習していない (p.26, p.27)。

**学習時間（Appendix B.9, p.27）**。計算量を揃えた 5B トークンで、MoE-18 は Muon で 38.8、AdamW で 40.2 GPU 時間かかり、MoE-12 の 35.6 と 35.4 に対し +9.0% と +13.7%（Table B5 の全モデル）。これは 8 H200 での訓練 run の GPU 時間で、統制した計測ではない。同じモデルの 2 シードで最大 11% 違う（AdamW の looped MoE で 40.9 と 45.4 時間）ので、AdamW での差だけがシード間のばらつきを超える (p.27)。

**Table C1 — 勾配ノルムクリップの発動回数**（p.33, Table C1）。seed 42・5B トークンの主設定 run の 4,769 更新中の回数と割合。

| run | AdamW 更新数 | AdamW 割合 (%) | Muon 更新数 | Muon 割合 (%) |
|---|---|---|---|---|
| MoE-12 with residual scaling | 41 | 0.86 | 103 | 2.16 |
| Non-revisit control | 36 | 0.75 | 89 | 1.87 |
| Looped MoE | 39 | 0.82 | 91 | 1.91 |
| MoE-12, learning-rate part | 44 | 0.92 | 110 | 2.31 |
| MoE-12, initialization part | 46 | 0.96 | 108 | 2.26 |
| MoE-18 with the recipe's expert layout | 39 | 0.82 | 93 | 1.95 |

（p.33, Table C1）。residual scaling ありでクリップは AdamW で 0.75〜0.86%、Muon で 1.87〜2.16%、なしの run も割合は小さい (p.33)。

**Table C2 — 同値の数値検証**（p.34, Table C2）。(R)・(P) を a=1/2 で 30 更新学習する 2 種類の検査。第 2 検査は最後の 2 行を除きクリップなし。

| 比較する run | オプティマイザ | 差 |
|---|---|---|
| **第 1 検査: 30 更新後の最大 logit 差（4 層・中間 2 層を scale・幅 32・8 エキスパート・top-2）** | | |
| (R) は ε、(P) は ε/a、クリップなし | AdamW | なし（30 更新すべてで bit 一致） |
| (R)・(P) とも同じ ε=1e-8 | AdamW | 7.6×10⁻⁷ |
| weight decay 係数を scale しない | AdamW | 7.4×10⁻⁴ |
| 初期値を scale しない | AdamW | 0.28 |
| (P) に ε/a、ノルム 1.0 でクリップ | AdamW | (P) だけがクリップする最初の更新まで差なし |
| **第 2 検査: 30 更新の訓練損失差（3 層・中間 1 層を scale・幅 64・4 エキスパート・top-2）** | | |
| (R) 対 (P) | Muon | なし（bit 一致） |
| (R)・(P) とも同じ ε=1e-8 | AdamW | 最大 3.5×10⁻⁴ nats |
| 学習率の部分（λ/a つき）または初期化の部分だけを (R) と比較 | 両方 | 0.103〜0.194 nats |
| (R) 対 (P)、ノルム 1.0 のクリップが毎更新で発動 | AdamW | 約 8×10⁻³ nats |
| (R) 対 (P)、ノルム 1.0 のクリップが毎更新で発動 | Muon | 約 2×10⁻² nats |

（p.34, Table C2）。補足（p.34）: 第 1 検査は CPU・訓練コードのモデルクラス・目的関数・オプティマイザで、AdamW の場合と Corollary C.4 の同 ε 設定を試す。第 2 検査は訓練損失を比較し、Muon と residual scaling の 2 部分を試す（64 ビット浮動小数点）。命題の条件下では第 1 検査は 32・64 ビット浮動小数点、3 種類の AdamW 実装で bit 一致（2 のべき乗の場合）。同じ ε では最初の更新から差が出て、30 更新後のスケールした出力射影の相対差は 2.3×10⁻⁴。この距離は Corollary の上限の対象外。第 2 検査で Muon の下限条件に到達しなかった。GPU、16 ビット混合精度、a が 2 のべき乗でない場合では第 1 検査を行っていない (p.34)。

**Fig. C1 — 1 更新のスペクトルノルム（学習率あたり、300 更新後・MoE-12 の 2 形状の出力射影）**（p.36, Fig. C1）。Muon の 6 勾配型はすべて 4.88〜8.60 の帯（Lemma C.5(a)）に収まる（16 ビット丸めで 12 値中 6 値が上端を最大約 0.1% 超える）。Muon: 5 種は 8.14〜8.61、定数ランク 1 は f⁵(1)ρ ≈ 4.98 (p.36)。

| 勾配 | stable rank (1280×432 の N_t) | AdamW 1280×432 | AdamW 1280×1280 |
|---|---|---|---|
| Independent noise | 175.7 | 12.8 | 16.2 |
| Linear layer, isotropic | 75.4 | 17.1 | 24.8 |
| Linear layer, anisotropic | 5.3 | 73.6 | 100.1 |
| with a weak rank-one part | 1.2 | 180.4 | 417.5 |
| with a strong rank-one part | 1.0 | 637.4 | 1143.8 |
| Constant rank-one | 1.0 | 743.5 | 1279.0 |

（p.36, Fig. C1。ρ ≈ 7.155、[m_*ρ, M_*ρ] = [4.88, 8.60]）。AdamW は形状により 58 倍（W_{2,j}）〜79 倍（W_att）の幅で、上限 C√(pq)（866 と 1491）を下回る。独立ノイズは 0.226(√p+√q)、定数ランク 1 は √(pq) と一致する (p.36)。

**Table C3 — 訓練中の 1 更新のステップサイズ**（p.37, Table C3）。MoE-12（seed 42）の出力射影の 1 訓練更新あたりのスペクトルノルム ‖U_t‖₂（学習率で割ったもの）、連続 8 バッチの平均。Median と P90/P10（90 パーセンタイル/10 パーセンタイル）は同型行列間。Middle は中間 6 層の中央値を全層の中央値で割った値。

| 更新後 | AdamW Median | AdamW P90/P10 | AdamW Middle | Muon Median | Muon P90/P10 | Muon Middle |
|---|---|---|---|---|---|---|
| **attention 出力射影（12 行列、1280×1280）** | | | | | | |
| 477 | 95.0 | 1.56 | 1.01 | 8.61 | 1.00 | 1.00 |
| 954 | 54.7 | 1.20 | 0.99 | 8.61 | 1.00 | 1.00 |
| 1908 | 56.7 | 1.26 | 1.02 | 8.61 | 1.00 | 1.00 |
| 3339 | 56.4 | 1.25 | 0.94 | 8.61 | 1.00 | 1.00 |
| **エキスパート出力射影（768 行列、1280×432）** | | | | | | |
| 477 | 35.9 | 2.03 | 0.94 | 8.56 | 1.06 | 0.97 |
| 954 | 31.6 | 1.64 | 0.96 | 8.14 | 1.06 | 1.00 |
| 1908 | 30.0 | 1.65 | 0.96 | 8.14 | 1.06 | 1.00 |
| 3339 | 29.1 | 1.69 | 0.95 | 8.14 | 1.05 | 1.00 |

（p.37, Table C3）。Muon の中央値は attention で 8.61、エキスパート出力射影で 8.14〜8.56、P90 は P10 の最大 1.06 倍。Muon が全更新で出した全行列の最大値は 8.63（正確算術での上限 8.60）。AdamW の中央値は attention で 54.7〜95.0、エキスパートで 29.1〜35.9、P90 は P10 の 1.20〜2.03 倍。中間 6 層のステップは全層の中央値の AdamW で 0.94〜1.02 倍、Muon で 0.97〜1.00 倍で、これらの層が特別扱いされているわけではない。AdamW で中間 6 層に residual scaling を付けても、そのエキスパート出力射影の中央値は付けない場合の 5% 以内（update 477 で 33.9 対 33.8、update 3,339 で 28.0 対 27.8）で、Lemma C.2(a)（勾配の再スケールで AdamW の方向は ε を除いて不変）と整合する (p.36, p.37)。この測定は保存した seed 42 run の update 477・954・1,908・3,339（4,769 中）から、連続 8 バッチ上のオプティマイザ段を再生し、weight decay 項を除いて学習率で割ったもの。再生した Muon 更新は 16 ビットの非決定性を除いて訓練の更新と一致する (p.36)。

**再訪の分解（Appendix D.1）**（p.37, p.38, Table D1, Fig. D1）。再訪は experts・router・attention と norm を visit 間で共有する。non-revisit control と looped MoE の間に共有を段階的に足す 2 モデルを置いた。「experts revisited」は visit ごとに別の attention・router・norm を持つ。「experts and router revisited」は visit ごとに別の attention と norm のみを持つ。どちらも同じ 18 計算層で予算一致 (p.37)。

**Table D1 — 5B トークンで再訪の 3 部分はほぼ打ち消し合う**（p.38, Table D1）。後モデル − 前モデルの test mBPB（負が利得）、seed 42。

| 段 | AdamW | Muon |
|---|---|---|
| experts を再訪（non-revisit control → experts revisited） | +3.55 | +0.15 |
| router を再訪（→ experts and router revisited） | −3.87 | −1.69 |
| attention と norm を再訪（→ looped MoE） | +0.21 | +1.18 |
| 合計（looped MoE − non-revisit control） | −0.10 | −0.37 |
| **experts and router revisited を 2 モデルと比較** | | |
| non-revisit control を引く | −0.32 | −1.55 |
| MoE-18（Muon では LoopTitan-Base）を引く | −2.29 | −0.67 |

（p.38, Table D1）。AdamW では閾値 3.71 に対し router の部分だけがノイズ外で、他の 2 つはノイズ内。Muon では各部分がノイズ内で、router の部分が最大（1.69、閾値 1.74）。2 つのオプティマイザとも合計は seed 42 の再訪の段に等しい（3 シードは Table 1）。experts and router revisited は両オプティマイザで non-revisit control と同等で、Muon では MoE-18（LoopTitan-Base）より 0.67 mBPB 低い（ノイズ内）(p.37)。学習中の推移（Fig. D1）: 0.625B・1.25B・2.5B トークンの run は 5B run の定数 phase から分岐し最後の 20% で 0 まで減衰。0.625B トークンでは looped MoE の損失が non-revisit control より AdamW で 7.5、Muon で 2.0 mBPB 高い（閾値 1.7、どちらもノイズ外）。1.25B トークン以降は合計が両オプティマイザで 0 から最大 0.7 mBPB 以内。AdamW では router の部分が 0.625B で +4.5（5B で −3.87）、experts の部分が −0.5（5B で +3.55）。Muon ではどの長さでも 1.69 mBPB を超える部分はない。0.625B・Muon では looped MoE の損失が MoE-12 より 5.7 mBPB 高く、non-revisit control までの 4 段が 3.7、再訪が 2.0 (p.37, p.38)。

Fig. D1 の図中ラベル（p.38, Fig. D1）: 5B トークン時点の再訪の各部分と合計は Table D1 に一致（AdamW: experts +3.5、attention と norm +0.2、router −3.9、合計 −0.1。Muon: attention と norm +1.2、experts +0.1、合計 −0.4、router −1.7）。0.625B 時点の AdamW 合計 +7.5、Muon 合計 +2.0。

**2 回目の visit は推論時に使われる**（Appendix D.2, p.38, p.39, Fig. D2, Fig. D3）。学習済み looped MoE と、experts revisited・experts and router revisited の 2 モデルを凍結し、test split の読み出しを比較した。1 回目の visit 後に読み出す（最後の 3 層と出力ヘッドに直行）と、looped MoE は AdamW で 98.2、Muon で 120.9 mBPB 悪化する。visit ごとに別 attention を持つ他の 2 モデルでは 188.0〜274.3 mBPB 悪化する。2 回目の visit が計算の大きな部分を担い、attention を再訪しない方がより大きい (p.38)。最初の 3 層と各 visit 後の状態を混ぜる読み出し（3 つのスカラー重みを検証系列で当てはめ）は、最終状態に 0.89〜0.91 の重みを置く。この混合は、同じ方法で当てはめた最終状態のみの読み出しより 0.35〜0.71 mBPB 悪い。最も利得が大きい上位 20% のトークンが 2 回目の visit の利得の 64〜95% を持つ。2 回目の visit の残差更新のノルムは 1 回目の 1.76〜2.61 倍 (p.38)。

| モデル | オプティマイザ | 全 visit の混合（最終状態読み出しより悪化） | 1 回目の visit のみ | 上位 20% トークンが持つ利得の割合 |
|---|---|---|---|---|
| Looped MoE（全部再訪） | AdamW | +0.35 | +98.2 | 95% |
| Looped MoE | Muon | +0.39 | +120.9 | 85% |
| Experts and router revisited（visit ごとに別 attention と norm） | AdamW | +0.63 | +188.0 | 81% |
| Experts and router revisited | Muon | +0.71 | +274.3 | 64% |
| Experts revisited（visit ごとに別 attention・router・norm） | AdamW | +0.71 | +250.5 | 73% |
| Experts revisited | Muon | +0.61 | +244.7 | 68% |

（p.39, Fig. D2。単位は test mBPB（最終 visit 読み出しとの差）。右列は 2 回目の visit の利得のうち上位 20% トークンに入る割合）。

別の visit 数（p.39）: 3 visit で学習した looped MoE は、同じ 18 計算層で 2 visit 形と同等（AdamW +2.2、Muon +0.2 mBPB）。4 visit で学習すると損失が AdamW で 1.9（ノイズ内）、Muon で 2.0 mBPB 上がる（ノイズ外、Table B9）。推論時に Muon 学習の 5 モデルを 1・2・3・4・6・8 visit で走らせ、検証 split 全体の損失を報告した。固定 visit のモデルはすべて学習時の visit 数で最良になり、両側で劣化する。2 visit の looped MoE は 1 visit で 121.2 mBPB、3 visit で 21.4 mBPB 悪い。sampled depth（ランダム開始）[16] の適応は学習時に visit 数をサンプルし、3 visit 以降は 4 visit の損失から 3.1 mBPB 以内だが、最良損失は 2 visit の looped MoE より 13.1 mBPB 悪い。これらの run では、推論深さを調整できることは再訪の副産物ではない (p.39)。

| モデル（Muon・検証 mBPB、学習 visit 数の損失を基準） | 1 visit | 8 visit |
|---|---|---|
| Looped MoE, trained with 2 visits | +121.2 | +222.1 |
| Looped MoE, trained with 3 visits | +285.4 | +167.0 |
| Looped MoE, trained with 4 visits | +491.5 | +117.0 |
| Loop with a learned exit gate（3 visit で学習） | +171.0 | +91.8 |
| Sampled depth, random start（サンプルされた visit 数、平均 4） | +51.5 | −1.2 |

（p.39, Fig. D3。1 visit 側の数値は左端のラベル、8 visit 側は右端のラベルで、折れ線の色と学習時 visit 数（リング）の位置から行を対応づけた（学習 visit 数ごとの対応は図の色からの読み取りで、本文には明示されていない）。2 visit の looped MoE の 121.2 は本文の値と一致 (p.39)）。他の中間点は図中に数値がなく本ページから読み取れない。

**勾配と曲率（Appendix D.3）**（p.40, Fig. D4）。MoE-12 と 18 層の 4 モデル（non-revisit control から looped MoE まで）を両オプティマイザ、5 つのチェックポイントで、検証 64 系列（各 4,096 トークン）で測る。2 つの visit の勾配は再訪パラメータで同じ向き。再訪エキスパートでの cosine は全チェックポイントで正で、学習中に低下し、looped MoE で AdamW は 0.633 から 0.317、Muon は 0.495 から 0.143。visit ごとに別のルータ（experts revisited）では cosine が 0.023〜0.062 でほぼ直交。2 つの勾配を足してもノイズは減らない: 足した勾配の信号対雑音比は（モデル・オプティマイザ・チェックポイント・再訪部品の）70 通り中 22 通りで両 visit 単独の比を上回るが、最大でも 5%。足した勾配と単独 visit の信号対雑音比の中央値は 0.993 (p.40)。最大 Hessian 固有値（20 回のべき乗法、検証 64 系列）は、AdamW では学習中に上昇し、Muon では一定の範囲に留まる（5 モデル全部）。Muon では 5 モデル・全チェックポイントで 5.52〜9.29。AdamW では 0.5B トークンで 6.99〜9.36 から始まり 5B で 15.80〜28.12 に達する。0.5B では 4 つの 18 層モデル（non-revisit control を含む）が MoE-12 より平坦（AdamW 6.99〜7.26 対 9.36、Muon 6.03〜7.17 対 7.61）。5B までに looped と標準の順序はなくなる。共有層が同じ深さの独立スタックより最適化しやすいという SMELT の提案が正しいかは未解決 (p.40)。Fig. D4 の図中ラベルでは 5B トークンで AdamW 15.8〜28.1、Muon 7.9〜9.3 (p.40, Fig. D4)。

**Table E2 — 事前登録した residual scaling の予測**（p.45, Table E2）。形状変更 study の 5 つの予測。最初の 2 つは study と同時に登録し、後の 3 つは最初の結果の後、それぞれ検証 run の前に登録した（日付は 2026 年）。登録時の検定は seed 42 で、Measured 列には全シードでの差も併記。最終列は全シードでの差を各オプティマイザの s で判定し、2 標準誤差を括弧に示す（Appendix B.1）。

| 予測（閾値） | 登録日 | 測定値 | 登録時の判定 | シード分散での判定 |
|---|---|---|---|---|
| MoE-12 への residual scaling が AdamW で損失を 2 mBPB 超下げる | 3 Nov | seed 42 で −4.0、3 シードで −1.4 | held | within noise (2.1) |
| recipe の residual scaling の段が、MoE-12 から non-revisit control への 4 段のうち AdamW で最大で、Muon での利得が 3 mBPB 以上小さい | 3 Nov | seed 42 では、細かいエキスパート（−4.2）に次ぐ 2 番目（−3.0 対 −4.2）。Muon では利得が seed 42 で 3.01、全シードで 2.7 小さい | held in part | beyond noise (2.6) |
| 学習率の部分だけで AdamW で損失を 2 mBPB 以上下げ、residual scaling との差が 2 mBPB 以内 | 4 Nov | seed 42 で −2.9、residual scaling との差 +1.2。MoE-12 の 3 シードに対し −0.8 | held | within noise (3.0) |
| 初期化の部分だけが AdamW で MoE-12 から 2 mBPB 以内 | 4 Nov | seed 42 で −2.3、MoE-12 の 3 シードに対し −0.3 | failed | within noise (3.0) |
| 各部分だけが Muon で MoE-12 から 2 mBPB 以内 | 13 Nov | seed 42 で +1.0（学習率の部分）と −0.9（初期化の部分）、MoE-12 の 3 シードに対し +1.4 と −0.4 | held | both within noise (1.4) |

（p.45, Table E2）。2 行目の段は「MoE-18 + 配置」から「non-revisit control」への段で、各 3 シードで AdamW では損失を 3.6 mBPB 下げる（ノイズ外、Section 4）。Muon では「MoE-18 + 配置」は seed 42 のみ。Table 1 はこの段を配置の段と合算するので、その列は別の差を示す。3 行目の判定は MoE-12 からの差で行う (p.45)。5 つのうち 3 つが held、1 つが held in part、1 つが failed。

### 制約・限界・失敗ケース

論文自身が述べている限界（Section 9, p.12, p.13）:

- 結論は visit 数が固定の MoE に限る。スクラッチ学習・1 つのデータセット・test loss での比較で、ダウンストリームは評価していない。
- non-revisit control との比較は 2 スケール（保存 1.3B で 5B〜20B トークン、3.0B で 12B トークン）にとどまる。1 アクティブパラメータあたりのトークン数は 24.1（大きいモデル）から 98.3（MoE-12 の 20B トークン）。non-revisit control は最先端 recipe に対してのみ構築した。計算量の拡張は追加 visit 1 回とエキスパート倍増 1 回のみで、deeper control は Muon のみ。
- 複数シードがあるのは 9 モデルのみで、すべて主設定。他の結果は seed 42 に依存する (p.12)。
- 未解決: より大きなスケールで再訪が効くか。Muon 下で再訪の段は主設定で +0.6 mBPB、他のすべての比較で負（10B トークンで −0.4、20B で −0.4、大きいモデルで −1.3、各 1 シード）。大きいモデルでは looped MoE は non-revisit control と同等 (p.12)。計算量を足した設定で MoE-12+1 visit が deeper control に対して小さな優位（ノイズ外、利得の約 1/10）を保つ。この 2 比較は主設定より多くの学習計算を使う (p.13)。
- SMELT は looped MoE の計算量節約が学習計算とともに増すと報告している。本論文で non-revisit control と比較する run はすべて 10²⁰ 学習 FLOPs 未満（最大 8.0×10¹⁹）で、これは SMELT が節約を報告する最小予算。5B から 20B トークンで Muon 下の recipe の利得は 3.7 から 5.0 mBPB（seed 42）に増えるが、再訪の段はノイズ内に留まる (p.13)。
- エキスパートと深さの交換には層あたり十分なエキスパート数が要る（non-revisit control の中間層は top-8 に対して 44 エキスパート）。エキスパートが少ない層で再訪が効くかは未解決。匹敵する設定は 1 つのスパース度（保存パラメータの約 85% が非活性）のみ。先行研究はスパース度が高いほど visit 数を増やす方が良いと報告している [8]。訓練済みモデルを looped に変換する場合・KV cache を visit 間で共有する場合・ダウンストリームタスクでの再訪の価値は扱わない (p.13)。
- 公開 looped recipe の比較（Fig. 5b・Table B9）は、本論文の実装の現状を記録したもので、各設計の元の設定ではない。loop 機構の順位づけではない (p.10, p.29)。

**評価時の注意（本ワーカーの再計算による指摘）**

- 3.0B 設定で non-revisit control と比較している 24B トークン run の学習 FLOPs は、Table A1 の 16 層標準 MoE の FLOPs/トークン 6,456,471,552（p.17）に Table A1 の +2.55%（24 層標準）を掛けて 24B トークンを乗じると、約 1.6×10²⁰ になる（推測。本ワーカーによる概算）。論文の Section 9 は「non-revisit control と比較する run はすべて 10²⁰ FLOPs 未満（最大 8.0×10¹⁹）」と書くが（p.13）、12B トークン run の概算は約 7.9×10¹⁹ でこの記述と整合する一方、24B トークン run はこの範囲を超えるように見える。論文側の記述漏れの可能性があり、確認できなかった。
- 序論（p.2）は形状変更の寄与を「3.8 から 6.9 mBPB」、Section 3（p.7）は「3.0 から 6.9 mBPB」と書く。Table 1 では 1.3B・5B・Muon が −3.0 なので、後者が全設定の範囲に当たる。前者は 5B Muon を除いた範囲とみられるが、本文には明記がない（推測）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| looped MoE − 標準 MoE（test mBPB） | −6.3（AdamW）/ −3.2（Muon） | 1.3B・5B トークン・3 シード平均 | (p.2, Fig. 1; p.6, Table 1) |
| non-revisit control − 標準 MoE | −7.0（AdamW）/ −3.8（Muon） | 同上（Table B5 の 3 シード欄） | (p.24, Table B5) |
| 再訪の段（looped − non-revisit control） | +0.7±1.1（AdamW）/ +0.6±0.5（Muon） | 同上 | (p.6, Table 1) |
| 形状変更（MoE-12→MoE-18） | −4.5（AdamW、recipe の利得の 70.1%）/ −3.0（Muon） | 同上 | (p.6, Table 1) |
| 配置 + residual scaling | −2.6（AdamW）/ −0.8（Muon） | 同上 | (p.6, Table 1) |
| residual scaling 単独（non-revisit control の中間 12 層） | −3.6（AdamW）/ −0.9（Muon） | 3 シード（AdamW）、Fig. 3a | (p.8, Fig. 3a) |
| 学習率 ×1/2 のみ（中間層の出力射影・weight decay ×2、MoE-12） | −0.8（AdamW）/ +1.4（Muon） | seed 42 対 3 シード平均 | (p.8, Fig. 3a) |
| 学習率 ×1/2（全体、MoE-12 AdamW） | +7.2 | 3 シード平均に対し | (p.8, Fig. 3a) |
| Muon の MoE-12 への利得（AdamW 比） | −23.6（recipe の AdamW 利得 6.3 の 3.7 倍） | 1.3B・5B・3 シード平均 | (p.10, Fig. 5a; p.28, Table B8) |
| Muon の利得 / recipe の AdamW 利得（比） | 3.7 / 2.0 / 1.6 / 1.9 | 1.3B 5B・10B・20B / 3.0B 12B | (p.28, Table B8) |
| LoopTitan-Base − looped MoE（Muon） | −0.2 mBPB（looped − Base）、大きいモデルで −1.6 | 3 シード / 各 1 シード | (p.10; p.28, Table B8) |
| MoE-12+1 visit 利得 | −14.8（AdamW）/ −11.5（Muon） | +31% 計算・+50% KV | (p.9, Fig. 4) |
| MoE-12+2×experts 利得 | −14.3（AdamW）/ −9.3（Muon） | +97% 保存パラメータ | (p.9, Fig. 4) |
| deeper control 利得 | −10.4（Muon、visit の利得の 90.2%） | 42 エキスパート/層・18 層 | (p.9, Fig. 4) |
| MoE-12+1 visit − deeper control | −1.1（Muon、3 シード、ノイズ外） | 全シードで低い | (p.9; p.22, Table B2) |
| MoE-12 on 1.31× tokens | −16.3（AdamW）/ −13.4（Muon） | 内挿 | (p.9, Fig. 4; p.27, Table B7) |
| run 間標準偏差 | 1.31（AdamW）/ 0.62（Muon）mBPB | 主設定 | (p.22, Table B1) |
| 再訪の段の範囲 | +1.0 〜 −1.3 mBPB | 10B・20B・3.0B 両設定 | (p.7; p.24, Table B6) |
| 2 回目の visit を飛ばした読み出し | +98.2（AdamW）/ +120.9（Muon）mBPB | looped MoE | (p.38; p.39, Fig. D2) |
| Muon の更新ステップ P90/P10 | ≤ 1.06 | MoE-12 の出力射影 | (p.37, Table C3) |
| 提供物 | 17 モデル・482 run・12 study・36 日・失敗/中止 run 31 | LoopTitan | (p.3; p.44) |

## 未収録数値と理由

- 参考文献（p.13-15）の巻号・ページ・arXiv ID・DOI・年号: 研究内容ではない書誌情報のため
- 付録 C の証明の式中の係数・定数・条件式の個別数値（例: 初期値の 0.2107・3.237・0.00192・2.7×10⁵ などの補題 C.5 の証明中の中間値、Newton-Schulz の係数以外の中間式）: 定理証明の式中の数値。主要な定数（M_*・m_*・C・x_a・x_b・ρ・M_*/m_*）は収録した
- Fig. B1（p.25）の図中のうちラベルのない中間点（0.625B と 20B 以外の点）: 図に数値ラベルが無く、直読しても値が読めない
- Fig. D3（p.39）の 2・3・4・6 visit の中間点と、Fig. D4（p.40）・Fig. D1（p.38）の曲線上のラベルのない点: 図に数値ラベルが無い
- 図中の軸目盛り（例: p.8 の ±2・±4、p.10 の 0・10・20、p.36 の 10・100・1000 など）: 図の軸であり測定値ではない
- Table E3（p.45）のコミットハッシュ（例: 1ea7220、82c97f2、833fa17、a2ee5a7、deef911、426f632 など。check_coverage が数値片として拾った 833・00M・911・426・632 を含む）: 識別子であり測定値ではない。リポジトリ名は Connections 以外では省略した。主なもの: seal-rg/recurrent-pretraining、raymin0223/mixture_of_recursions、RobertCsordas/moeut、SR-A-W/how-to-loop-moe、epfml/looped-moe、hed-ucas/LOOM、ifm-ai/xllm-loop、lcqysl/LatentLoop、ml-ryanlee/looped-moe-scaling、zitian-gao/[[wiki/entities/megatron-lm|Megatron-LM]] (p.45, Table E3)
- 能力表（Fig. 6、p.11）の各セルの黒丸・半丸の個別記録: 下の補足に概要を記した。セル単位の全転記は研究内容の主結果ではないため割愛した（検査対象リポジトリの能力評価）
- 実験記録に関する日付・時刻（2026 年 10 月 22 日の resume テスト、11 月 3 日 10:28 UTC など）は Table E2 の登録日を除いて本文にのみ言及（p.43, p.44）。個別の時刻は収録せず、数値のみ記した
- Fig. E1（p.41）の資源逸脱と構成鍵の記号（●・半丸）の個別セル: 下の補足にまとめた

**補足: Fig. 6（p.11）能力表の概要**。LoopTitan は全項目で yes（Tests and docs は 100 テストファイル）。公開コードを持つ他の 10 論文のうち、Muon 型オプティマイザを持つのは Huginn・Expert Tying・Loop the Loopies! の 3 つ。テストファイル数は Sandwich 34、Loop the Loopies! 351、他は 0（Huginn・Foil・Expert Tying・LOOM は半丸マークつき）。HF export または weights は Huginn・Foil・Sparse Layers が yes、Loop the Loopies! は不明（?）、Expert Tying・LOOM は no。「3 つの予算で一致」(Matched on all three) は Foil・Sandwich・Sparse Layers が半丸、他は no。Benchmark rules は Sandwich のみ半丸。HF export の半丸は Mixture-of-Recursions・MoEUT・Sandwich・LatentLoop。Runs checked against a design は LoopTitan と Foil が黒丸で、他の 9 論文は半丸。LoopTitan は TorchTitan 上で、Loop the Loopies! は Muon・multi-GPU・resume と多くのテストを Megatron-LM から、Sandwich は resume テストとテストを xLLM から取っている。読み取りは 2026 年 11 月 11 日（p.11, Fig. 6）。Table E3 のコミットで対応（p.45）。

**補足: Fig. E1（p.41）構成鍵の要約**。Standard MoE（MoE-12）を基準に、non-revisit control は prefix/suffix 3+3 と residual 1/2（KV +3.1%）。looped MoE（2609.01343）は experts・router・attention・norms をすべて再訪、3+3、2 visit、residual 1/2、KV +3.1%。3 visits は residual 1/3、4 visits は 1/4。per-visit residual split（2610.19975）は residual 1/4, 1。Double-expert core（2609.35751）は 2+2、2 visit、attention は再訪せず、+0.1% FLOPs。Short middle loop（2609.40316）は 2+2、4 visit、+0.2% FLOPs。All layers twice, LoRA（2410.20672）は 2 visit、LoRA rank 160、+3.1% FLOPs。Experts shared by four layers（2606.16825）は experts のみ再訪、layer by layer、4 visit、+0.6% FLOPs。Sampled depth（2502.05171）は 1+1、4 visit、深さをサンプル、入力注入は linear、+4.2% KV。Tied core×8（2610.23036）は 2+2、8 visit、入力注入は decay、+2.4% FLOPs。Two EMA memories（2610.01153）は router を再訪せず、3 visit、residual 1/12、入力注入は EMA、+0.4% FLOPs。Learned exit gate（2510.25741）は 3 visit、exit gate あり、−0.1% params (p.41, Fig. E1)。注記: per-visit residual split は source の residual scale（1/4 then 1）のみ取り込む。exit gate は期待損失 −0.1×エントロピーで学習し、評価は 3 visit 全部を実行。sampled depth は最後の 2 visit に逆伝播し、experts shared by four layers は学習率を半分にする。EMA 更新は入力を再注入する (p.41)。

## 公開物と再現（Appendix E）

**LoopTitan の構成**（Appendix E.1, p.40, p.41）。1 つのモデルクラスで本論文のすべての構成を表現する。各重みブロックは 1 度だけ保存し、prefix と suffix の間の core ブロックを全体（A B, A B）またはブロックごと（AA, BB）に複数回 visit する。visit ごとに attention・router・norm を再訪するか新たに保存するかをキーで決める。9 つの公開 recipe と LatentLoop の residual split は、それぞれ constructor（論文バージョン・実装した節・全適応を記録して構成を返す関数）で作る。新しい recipe は constructor で作る設定ファイル 1 つ。6 つの適合性チェックを通す（計算資源の根拠となるパラメータ数・呼び出し数が実行した前向き計算と一致する、キャッシュ付きデコードが再計算と一致する、など）。Appendix B.10 の 12 構成のうち 10 は、モデルコード変更なしの 1 回の変更で追加した (p.41)。

**資源の事前検証**（p.41）。学習前に CPU で保存パラメータ・学習 FLOPs・KV cache を計算する関数と、2 構成間で各資源を matched・controlled・measured different・unknown に分類する comparerecipes を持つ。recipe の幅・エキスパート数・構造設定を掃引して、基準に対し 3 資源で 5% 以内に収まる形状を探す（リポジトリの掃引記録で 17,850 件中 12 件）。新しい looped 設計の登録と順位づけのベンチマークプロトコルを持ち、3 資源で基準の 5% 以内の提出のみ登録し、スケジュールを完走した run のみ順位づける (p.41)。

**学習**（p.41）。TorchTitan [32] 上で AdamW または分散 Muon で学習する。オプティマイザはパラメータをそれを保存するブロックごとにグループ化するので、再訪パラメータは visit にわたる勾配の和から 1 ステップ 1 回の更新を受ける。素朴な実装を持ち、学習は attention とエキスパートにネイティブ GPU カーネルを使う。素朴な実装は、実験で使う attention 設定で、公式 Transformers の Qwen3-MoE モジュールと logits・損失・勾配で一致し、ネイティブカーネルは同じ設定で素朴な実装とルーティング・logits・損失・勾配で一致する (p.41)。

**公開モデル 17 種**（Appendix E.2, p.42, Table E1）。5 段階の 6 モデル、MoE-12+1 visit、MoE-12+2×experts を AdamW と Muon で各 5B トークン学習したものに、deeper control（Muon）を加えた。各モデルは Table B5 の seed 42 の run。評価ファイルはリポジトリの結果ファイルで test BPB を小数 6 桁まで再現する（Table B5 は 4 桁）。各モデルは単体のエクスポートでモデルコードを同梱し、Transformers の auto クラス（trust_remote_code=True）でリポジトリなしに読み込め、visit ごとの正確な KV cache でデコードする (p.42)。

| モデル（論文での名称） | 記録上のコード | 公開名（NaturalScale 組織） |
|---|---|---|
| MoE-12 | M0 | LoopTitan-MoE12-1.3B-A0.2B-{AdamW,Muon} |
| MoE-12 with finer experts | G | LoopTitan-MoE12-FineExperts-1.3B-A0.2B-{AdamW,Muon} |
| MoE-18 | U | LoopTitan-MoE18-1.3B-A0.2B-AdamW |
| LoopTitan-Base（MoE-18 with Muon） | U | LoopTitan-Base-1.3B-A0.2B |
| MoE-18 with the recipe's expert layout | R | LoopTitan-MoE18-Layout-1.3B-A0.2B-{AdamW,Muon} |
| Non-revisit control | M4 | LoopTitan-Unrolled-1.3B-A0.2B-{AdamW,Muon} |
| Looped MoE | M3 | LoopTitan-Looped-1.3B-A0.2B-{AdamW,Muon} |
| MoE-12+1 visit | M0-Loop | LoopTitan-MoE12-Revisit-1.3B-A0.3B-{AdamW,Muon} |
| MoE-12+2×experts | M0-2E | LoopTitan-MoE12-2xExperts-2.6B-A0.2B-{AdamW,Muon} |
| Deeper control | M0-Dep | LoopTitan-MoE12-Dep-1.3B-A0.3B-Muon |
| **未公開（Table A1 の構成）** | | |
| Experts revisited | M7 | |
| Experts and router revisited | M5 | |
| Looped MoE with 3 visits | V3 | |
| Looped MoE with 4 visits | V4 | |
| MoE-12 with residual scaling | M0R | |
| its learning-rate part | M0LR | MoE-12 のオプティマイザ設定（当該表の注記） |
| its initialization part | M0I | MoE-12 の初期化設定（当該表の注記） |
| MoE-24 | D24 | |
| MoE-36 | D36 | |

（p.42, Table E1）。公開名は設計・保存パラメータ・1 トークンあたりのアクティブパラメータ（A。再訪層を各 visit で数える）・オプティマイザを符号化する。コード U は MoE-18、non-revisit control は Unrolled として公開。3.0B 設定の 4 モデルは主設定の対応モデルのコードを引き継ぐ (p.42)。LoopTitan-Base は公開された MoE-18 + Muon、non-revisit control は Unrolled（どちらのオプティマイザでも）。リポジトリは両モデルの凍結構成・学習率・結果を保存するので、LoopTitan-Base との比較にその再学習は不要。新しい looped 設計では、その設計の設定と、それ用に作った non-revisit control の設定を書き、3 資源を学習前に確認し、主設定（Table A2）でそのオプティマイザの学習率で学習する (p.42)。

**再実行**（p.42）。記録は研究ごとの run のまとまりを 1 つの GitHub issue として保持し、run を 1 行 1 コマンドで列挙して起動コミットを記す。再実行は、そのコミットをチェックアウトしてロック済み環境をインストールし、`python scripts/run.py --issue N --gpus K -- <command>` で 1 行を起動して記録、`python scripts/results.py --issue N --spec <file>` で study の spec を読み、結果表を出力して spec と照合する。チェックポイントはモデル・オプティマイザ・スケジューラ・各 rank の乱数状態・データカーソルを保持し、正確に再開できる。2026 年 10 月 22 日の 16 rank の再開テストでは、4 ステップ + 再開 4 ステップが、連続 8 ステップのすべてのモデル重みとオプティマイザ状態を再現した（全 103 モデルテンソルと全 309 オプティマイザテンソルで最大絶対誤差 0）。Muon では再開が次の 32 更新の損失を bit 単位で再現する (p.43)。

**研究者と AI エージェントの共同作業（Appendix E.3）**（p.43, p.44, Fig. E2）。研究は 1 つの GitHub リポジトリの issue 上で研究者と AI エージェントが進め、その記録を公開している。研究者が問いを立て、各 study の spec を書くか承認する。spec は比較モデルとその唯一の違い、すべての run が共有する設定（各々に理由）と変えてよい設定（各々にルール）、答えの基準、GPU 時間の予算を固定する。12 study のうち 11 が結果の前に予測を登録した (p.43)。研究者が決める 4 つの関門: (1) 新規作業と承認済み作業の変更（比較対象・固定・変動の変更を含む）の承認、(2) 変更のマージ（issue が委任し、最新レビューが最新コミットに合格し、保護パスが変わらないときに限りエージェントがマージ可。設定・データ・評価・規則自体は保護対象）、(3) 予算を超える run のバッチの承認（失敗 run を含む使用 GPU 時間を起動前に合算）、(4) study の結論。エージェントは各関門と spec 外の逸脱で止まり、証拠・最大 3 つの選択肢・推奨を研究者に返す (p.43)。エージェントは spec 内でコードの作成・変更のレビュー・実験の実行を行う。issue のスコープ外のパスに触れる変更はガードが拒否し、変更は変更だけを受け取る新しいセッションで spec に照らしてレビューされ、チェッカが各 run の記録を検査する (p.43)。記録は study・run・それらを公開した決定を辿れる公開記録で、決定は理由つきの issue コメント、各 run は GPU 待ちの前に記録が作られ（コミット・作業ツリー状態・解決済み設定・環境とデータのハッシュを固定、後から変更不可）。開始した run は予算節約のために止めず、失敗 run も記録に残り、run の繰り返しはインフラ失敗の後に限る（結果が間違って見えても繰り返さない）。外れた予測も記録に残る。公開記録は 36 日間に 12 study・482 run 記録（失敗または中止 31 を含む）。issue とコメントは中国語。プロトコル CVSM（Controlled-Variable State Machine）は looped モデルとは独立で、https://github.com/doem97/cvsm（Apache-2.0）で公開 (p.44)。

**チェッカ（Appendix E.4）**（p.44）。各 run を、エージェントの報告ではなく run 自身の記録された構成・コミット・環境とデータのハッシュで spec のモデルに対応づける。すべての宣言されていない差、未達または未記録の統制値、どのモデルにも対応しない/複数に対応する run、run のないモデルを報告する。study の全 run を 1 つの比較として一緒に検査する。チェッカは報告するだけで、対応はエージェントが適用する run 規則に従う。GPU を要求する前に CPU 生成の構成を検査し、起動した run が構成を記録した後に再検査して、統制値に違反する・統制キーを省く・どのモデルにも対応しない/複数に対応する run をすべて止める。宣言されていない差は、結果に影響しうる場合は先に run を止めて、研究者に返す。止めた run も記録に残る (p.44)。

**事前登録した 1 つの study（Appendix E.5）**（p.45）。形状変更の study では、residual scaling の予測はすべて、それを検証する run の前に登録され、外れたものも記録に残る。spec と 4 つの予測は 2026 年 11 月 3 日 10:28 UTC に公開された。8 構成は研究者の指示でマージされ、13:42 UTC までに 8 run が起動し spec と照合された。8 run は失敗なしで完走し、予算 640 GPU 時間のうち 315.0 を使い、チェッカは「no deviation」と表示した。それら 4 つの予測のうち 2 つが residual scaling（Section 4）に関わり、後から追加した 5 つのうち 3 つも同様 (p.45)。登録時の閾値は、モデル間 2 mBPB、オプティマイザ間 √2×2 ≈ 3 mBPB で、どちらも以前のコードベース・構成のシード分散に基づく。のちのシード run が現行コードの分散を測り、本論文は各差を自身のオプティマイザの分散で判定する（Appendix B.1）。この規則では、Table E2 の 2 行目のオプティマイザ間の差はノイズ外、最終列の他の差はノイズ内。最初の予測は seed 42 で登録どおり成立したが、3 シードの差は 1.4 mBPB でノイズ内（Appendix B.6）(p.45)。

**能力表の根拠（Appendix E.6）**（p.44, p.45）。2026 年 11 月 11 日に 16 本の関連論文を調査し、各公開リポジトリを Table E3 のコミットで読んだ。マークは、機能がある場合は yes、より狭いものがある場合は partly、README・ファイルツリー・キーワード検索で見つからない場合は no、公開コードで判断できない場合は unclear。これは公開コードの評価で、論文や実験の評価ではない。arXiv・GitHub・Web・2 つのキュレーションリスト・Hugging Face Hub の検索で公式の学習コードが見つからなかった他の 6 本: Ouro [50]（公開重みと推論ファイル）、Relaxed Recursive Transformers [2]、SMELT [40]、scaling laws for looped MoE [8]、LoopMoE [7]、ELR [27] (p.45)。

## 関連研究の位置づけ（Section 8）

- **Looped Transformer（dense）**: ループの利得は計算量の追加に由来し、パラメータ共有からではない。同パラメータでは visit が多いほど良い [20, 25, 36]。同計算量では、より多くのパラメータを保存する非共有モデルの方が損失が低い [3, 9, 25, 37]。SMELT [40] は、そうした研究 [37] の looped モデルは、ループのためではなくパラメータが少ないために劣る可能性があると指摘 (p.11)。
- **Looped MoE**: SMELT [40] の他に、層グループを共有する [10]、層をまたいでエキスパートを共有する [19, 22]、エキスパートをフラット化する [41]。フラット化は、エキスパート層を半分にし、層あたりエキスパート数と visit 数を倍にする（エキスパートのパラメータと計算は一定）。Foil [41] は visit 倍増とエキスパート倍増で同程度の利得を見つけ、等パラメータ・等計算の非ループ対照が無いと述べる。この対照は各層のエキスパートの半分しか活性化せず、共有とスパース性が交絡する。本論文は予算一致の対照を学習し、top-8 は non-revisit control の中間層で 44 エキスパート中 8、deeper control で 42 中 8 を活性化する (p.11, p.12)。
- 同パラメータで MoEUT と Expert Tying は非共有 MoE に対する利得を報告 [10, 22]。LoopMoE と Dreamer は同パラメータ・同 FLOPs での利得 [7, 26]、LatentLoop は 4 つの予算一致での利得 [18]。並行して GLM-5.4 が事前学習済みベースの一部をループ化し、約 10% の学習計算の追加で同パラメータでの利得を報告する [49]。GLM-5.4 の著者は、スクラッチ学習の looped モデルは同じ事前学習計算では非共有モデルに劣ると注記している (p.12)。
- **residual scaling とオプティマイザ**: Depth-μP などは、L 層の非共有ネットワークで 1/√L の residual scale により学習率が深さ間で転送できるとする [6, 47]。共有重みへの N 回の visit には Loop-μP が 1/N の residual scale を導き、SMELT が採用する [39, 40]。Proposition 1 の対称性は先行研究が確立 [5, 44, 45]。この対称性は Adam で ε が無視できる、または層ごとに設定する場合に成り立つ [13]。ほとんどの looped MoE は AdamW で学習する [8, 10, 17, 40, 41]。Expert Tying は Muon を使う [22, 23, 33] (p.12)。

## What it changes in the wiki

- [[wiki/concepts/looped-transformers]]（および [[wiki/concepts/recurrent-depth-transformer]]）に「MoE では再訪単独の利得は予算一致の非再訪対照でほぼ消える」という批判・反証を追記する候補。ただし結論は MoE・固定 visit・事前学習スクラッチ・1 データセット・test loss のみ（p.12）で、dense の looped モデルには直接及ばない。dense では visit が保存パラメータと計算を切り離す唯一の手段なので、同じ「experts↔depth」の逃げ道は無い（推測。論文自身も dense の同計算比較で非共有が優位とする先行研究 [3, 9, 25, 37] を挙げる、p.11）
- [[wiki/concepts/muon-optimizer]]: AdamW → Muon の切り替えだけで looped recipe 全体の 3.7 倍の利得（5B）、利得は学習が長いほど縮む（20B で 1.6 倍）、Muon は行列ごとのステップがほぼ均一で P90/P10 ≤ 1.06。Lemma C.5 のステップサイズ区間 [m_*ρ, M_*ρ]・比 1.76 を追記する候補
- [[wiki/concepts/residual-stream-scaling]] / [[wiki/concepts/residual-connections]]: residual scale は (初期値・学習率・weight decay) の再パラメータ化と等価（Proposition 1）。AdamW でだけ効き、Muon で消える。Loop-μP の 1/N scale も同じ見方で解釈できる
- [[wiki/concepts/mixture-of-experts]]: MoE は experts を depth に換える自由を持つ。深さ 18 層が 12・24・36 層より良い（MoE-18 が最小）、細粒度エキスパートの効果はオプティマイザ依存（AdamW −4.2、Muon −0.9）
- [[wiki/sources/how-to-loop-moe-flatten-the-experts-untie-the-attention]]（Foil）: 本論文が「非ループ対照を欠く」と名指しした研究。結論の重みづけを更新する候補
- [[wiki/clips/primula-2b-pretraining-design]]（clips は閲覧のみ・編集は Curator の許可が必要）: Primula は dense 2B の looped transformer で、本論文の MoE 対照とは前提が違う。ただし (1) 「予算一致の非ループ対照を必ず置く」「複数オプティマイザで検証する」「十分に調整した標準ベースラインと比べる」という本論文の推奨 3 点は、段階 1 のアブレーション設計にそのまま使える。(2) Primula の学習で AdamW を前提にしているなら、residual scale や学習率の調整効果は Muon で変わりうる。(3) Primula が使う Loop-μP 系の 1/N residual scale は、Proposition 1 により出力射影の学習率・初期化の調整と等価なので、独立の新機構として数えない方がよい。Curator に提案する形で扱う（無断編集しない）
- 中華系モデルの文脈: Shanghai AI Laboratory の研究で、Qwen3 トークナイザ・Qwen3-MoE 実装との一致検証を使う。Z.ai の GLM-5.4（初の loop transformer）が事前学習済みベースの一部をループ化し、同パラメータで約 10% の追加学習計算を使うと引用される（p.12）。Qwen3.8・DeepSeek-V4.1 の記述は本論文にない

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/looped-transformers]]
- [[wiki/concepts/recurrent-depth-transformer]]
- [[wiki/concepts/mixture-of-experts]]
- [[wiki/concepts/muon-optimizer]]
- [[wiki/concepts/residual-stream-scaling]]
- [[wiki/concepts/residual-connections]]
- [[wiki/concepts/qwen3-moe]]
- [[wiki/sources/how-to-loop-moe-flatten-the-experts-untie-the-attention]]
- [[wiki/sources/moeut-mixture-of-experts-universal-transformers]]
- [[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]]
- [[wiki/sources/scaling-latent-reasoning-via-looped-language-models]]
- [[wiki/sources/towards-looped-models-done-right-part-ii-rethinking-at-fixed-points]]
- [[wiki/sources/hyperloop-transformers]]
- [[wiki/clips/primula-2b-pretraining-design]]

> Full text: [[raw/papers/LoopTitan_What_Does_Parameter_Revisit_Buy_a_Mixture_of_Experts]]
