---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Scaling_Looped_MoE_Language_Models_under_Matched_Budgets_Information_Flow_and_Parameter_Allocation.pdf
sidecar: raw/papers/Scaling_Looped_MoE_Language_Models_under_Matched_Budgets_Information_Flow_and_Parameter_Allocation.md
tags: [paper, looped-transformer, moe, pretraining, ablation, mla, kda]
confidence: high
---

# Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation

## Citation

- **タイトル**: Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation
- **著者**: Shipeng Bai, Jiayu Qin, Hong Liu, Xili Wang（以上 4 名は equal contribution）, Jianchao Tan（corresponding author）, Jiacheng Li, He Zhang, Yifan Lu, Jiaqi Zhang, Kefeng Zhang, Yuchen Xie, Xunliang Cai（所属: Meituan）(p.1)
- **発表**: 2026-11（arXiv v1 の日付スタンプは 25 Nov 2026、分類 cs.LG）。査読付き venue の記載は確認できなかった (p.1)
- **arXiv**: 2611.34276
- **URL**: https://arxiv.org/abs/2611.34276
- **取得方式と直読補正**: OCR は GLM-OCR のレイアウトモード。要直読の p.1・p.5・p.6・p.13 を PDF 原本のページ画像と pdftotext で突き合わせた。表の数値に OCR との差はなく、p.5 の Figure 3 と p.6 の Figure 4 は点ラベルを画像から読み取って Markdown 表にした（OCR は図を取り込んでいない）。p.7〜p.9・p.12・p.14 も pdftotext の小数値と OCR を機械照合し、不一致は無かった。

## Summary

[[wiki/concepts/looped-transformers|Looped Transformer]]（重み共有の層スタックを繰り返す構造）を MoE に適用し、パラメータ数と FLOPs を非ループのベースラインに揃えた条件で性能を上げるための設計指針を示した論文。(1) ループ内の情報の流れを、境界の RMSNorm・チャネルごとのゲート融合・Prelude から Coda への cross-stage residual で整え、(2) 共有 Core の 1 パス分の深さを展開後の総深さの 25%〜35% にして 2 回回し、共有で浮いたパラメータを層ごとの routed expert の増設に回す構成を提案する (p.1)。1T トークンの事前学習後、69B（MLA）と 51B（KDA）の MoE が、非ループのベースラインに対して 4 ベンチマーク平均で +1.16 pp と +2.29 pp 上回った（Table 2, p.7）。共通の GQA-MoE バックボーン（200B トークン）では、Parcae と SMELT より Dolma 検証 PPL と LAMBADA PPL がともに低い（8.3109 と 6.2286。Table 3, p.8）。評価はすべて事前学習後のベースモデルで、SFT や RL は扱わない (p.9)。

## Key claims

### 何が新しいか（核心）

論文の貢献は大きく 2 つある (p.1, p.2)。

1. **ループ内の情報の流れの設計**。Prelude-Core-Coda の 3 段構成（Huginn・Parcae と同じ骨格）を土台に、次の 2 点を足す。
   - ループ内の状態更新: 1 回目の Core 入力に Prelude 出力を正規化して直接入れる。2 回目以降は、境界 RMSNorm で状態の規模を揃えてから、状態の保持係数 α と入力の注入係数 Δ を別々の学習ベクトルで制御するゲート融合を行う (p.3, p.4)。
   - Prelude から Coda への cross-stage residual: 正規化されていない Prelude 出力を、Coda に入る前に最終状態へ足す。追加の学習パラメータは無い (p.4)。
2. **等パラメータ・等 FLOPs 条件でのループ構成の経験則**。Core の 1 パス分の深さを総展開深さの 25%〜35% にすること（recurrent Core configuration）と、重み共有で浮いたパラメータを層ごとの routed expert の増設に回すこと（parameter-to-expert reallocation）を提案する。後者は、幅や attention の次元を変える他の復元方式よりも品質と既存実装との相性の釣り合いが良い、と位置づけている (p.2)。

既存手法との差分として、論文は Parcae（および Huginn）との違いを 2 点挙げる (p.4)。

- 初期状態 h₀ に等方ガウスノイズを使う代わりに、1 回目の Core に Prelude 出力を直接入れる。共有の保持係数 α が、t=1 のノイズ抑制と t≥2 の意味的な軌道の保持を同時に担う、という最適化上の衝突を避けるためとしている。
- Parcae は α=exp(−Δ⊙exp(a)) と Δ=softplus(b) で保持と注入が結合している。a を固定すると ∂αᵢ/∂Δᵢ=−αᵢ exp(aᵢ)<0 となり、注入を増やすと保持が必ず下がる (p.4, 式 5)。本手法は θ と b の別ベクトルで α と Δ を表し（θ=a+log Δ の全単射）、α の範囲 (0,1) を保ったまま ∂α/∂b=0 にする (p.4)。

### 手法

**ベース構成**（p.3, 式 1）。入力列長 n、隠れ次元 d のとき、Prelude P が初期表現 e=P(Embed(x)) を作り、重み ω を共有する Core F_ω が R 回、h_t=F_ω(M(h_{t−1}, e))（t=1..R）で状態を更新し、Coda C が z=C(h_R) を出す。M は前の状態と e を結合する融合演算子で、P と C は 1 回だけ、F_ω は R 回実行される。

**ループ内の状態更新**（Section 3.2, p.3, p.4）。

- 1 回目: e に RMSNorm N_E を掛けて ẽ=N_E(e) とし、Core に直接入れる。h₁=F_ω(ẽ)（式 2）。
- 2 回目以降（t∈{2,…,R}）: 正規化なしの残差更新が繰り返しで蓄積すると、隠れ状態の大きさが固定入力に比べて急速に膨らみ、注入した入力信号を圧倒しうる。これを防ぐため、融合の前に iteration ごとの境界 RMSNorm N_{t−1} で状態の規模を ẽ に揃える。
  - u_t=M(N_{t−1}(h_{t−1}), ẽ)=α⊙N_{t−1}(h_{t−1})+Δ⊙B(ẽ)、h_t=F_ω(u_t)（式 3）。B∈ℝ^{d×d} は学習可能な射影行列、⊙ は Hadamard 積。
  - α=exp(−exp(θ))∈(0,1)^d、Δ=softplus(b)∈ℝ_{>0}^d（式 4）。θ と b は別々の学習ベクトル（ℝ^d）。
- パラメータの共有: Core の重み ω は全パスで共有する。{B, θ, b} は t≥2 のあいだ共有する。境界 RMSNorm は iteration ごとのスケールパラメータを持ち、内部のゲート融合にだけ使う (p.4)。

**cross-stage residual**（Section 3.3, p.4, 式 6）。通常の Pre-Norm Transformer には、初期の表現から後段の層へ直通する残差経路がある。ループ構成では、1 回目の前の N_E と、反復間の N_{t−1} およびゲート融合 M がこの経路を断つ。経路が断たれると、Prelude への勾配が直接は届かなくなり、終端状態 h_R が「複数ステップの精緻化」と「初期の低レベル表現の保持」を同時に担わされる。そこで、N_E・共有 Core・全境界正規化を迂回して、正規化なしの Prelude 出力 e を最終状態に足す。z=C(e+h_R)。追加の学習パラメータは無く、Coda から Prelude への勾配経路が残り、Core は初期表現の上の補完的な精緻化に専念できる、という説明である。

**ループ構成の定義**（Section 4.1, p.5, 式 7）。Prelude・Core・Coda の層数を L_pre・L_core・L_coda、反復回数を R として、総展開深さ D_total=L_pre+R·L_core+L_coda、Core 深さ比 ρ=L_core/D_total と定義する。ρ は Core の 1 パス分の深さが総展開深さに占める割合で、Figure 3 と Figure 4 の注記のパーセントに対応する。D_total=20 では ρ=5% と ρ=35% が Core 深さ 1 層と 7 層に当たる (p.5)。

**パラメータ予算の復元方式**（Section 4.2, p.5, p.6）。重み共有で失われた独立パラメータの容量を補う方式として、既存研究の 2 方式と本手法を比較する。

- Depth-Width（SMELT 型）: モデルの深さと幅を同時に調整する。隠れ次元を狭めて追加の再帰計算を収め、expert 数を増やして容量を復元する (p.5)。
- Attn-FFN（LoopMoE 型）: MLA の Q/KV 低ランク射影を拡張し、個々の expert の幅を縮め、expert プールを拡大して、attention と FFN の間で容量を再配分する (p.5)。
- Ours（一様な層ごとの expert プール拡張）: 物理層ごとの expert 数を増やして予算を復元する。隠れ次元・attention 構成・expert 1 個あたりの FFN 幅・活性 expert 数は変えない (p.6)。

3 方式は同じ学習データ・トークナイザ・学習率スケジュールで、等パラメータ・等 FLOPs を目標に、約 100B トークンで評価した (p.6)。

### 実験設定

**ループ構成の掃引**（Section 4.1, p.5）。

| 項目 | 内容 |
|---|---|
| バックボーン | MLA-MoE。活性 約 0.8B・総計 約 12.9B（over-embedding 4.23B を含む）(p.5) |
| 総展開深さ | D_total=20 に固定 (p.5) |
| 予算 | 等パラメータ・等 FLOPs（一様な expert プール復元で揃える）(p.5) |
| 指標 | 170B トークン時点の学習 LM loss (p.5) |

**主実験（1T トークン）**（Section 5.1, p.7, Appendix A, p.12）。

| 項目 | MLA モデル | KDA モデル |
|---|---|---|
| 活性パラメータ | 4.37B | 3.24B |
| 総パラメータ | 69B | 51B |
| うち over-embedding（OE） | 31B | 10B |
| 展開深さ D_total / ρ | 28 / 28.6% | 32 / 25.0% |
| 層構成（Prelude+Core×R+Coda） | 6+8×2+6 | 8+8×2+8 |
| 反復回数 R | 2 | 2 |
| 学習トークン | 1T | 1T |
| 比較対象 | 等パラメータ・等 FLOPs の非ループ・ベースライン | 同左 |

出典: (p.7, p.12)。総パラメータ数は共有重みを 1 回だけ数え、活性パラメータは展開後の実行経路に従って共有 Core へのアクセスごとに数える (p.7)。Prelude と Coda は対称である (p.7)。共有で浮いた分は、層ごとの routed expert の増設に回して予算内に復元する (p.7)。OE は Liu et al. 2026（Scaling embeddings outperforms scaling experts in language models）の方式を指す (p.7)。

評価は MMLU・CMMLU・C-Eval・BBH の 4 つ。ループ版とベースラインは評価範囲と採点方式が同じで、集計値は 4 評価の重みなし平均、集計の利得は対応する非ループのベースラインとの差である。スコアは百分率、利得は pp (p.7)。

**KDA モデルの学習ハイパーパラメータ**（Table 6, p.12）。

| 設定 | 値 |
|---|---|
| Sequence length | 8,192 tokens |
| Micro batch size | 1 |
| Global batch size | 1,024→4,096→8,192 |
| Precision | BF16 |
| Optimizer | Muon（AdamW のパラメータ群を併用） |
| Base learning rate | 7.5×10⁻⁴ |
| AdamW base rate | 7.5×10⁻⁴ |
| Learning-rate schedule | Linear warmup, then constant |
| Warmup samples | 1,024,000 sequences |
| Warmup steps | 1,000 |
| AdamW (β₁, β₂) | (0.9, 0.95) |
| AdamW ε | 10⁻¹⁶ |
| Muon momentum | 0.95 |
| Muon NS iterations | 5 |
| Base weight decay | 0.1 |
| Injection weight decay | 0 |
| Gradient clipping | 1.0 |
| Attention/hidden [[wiki/concepts/dropout|dropout]] | 0/0 |
| Random seed | 48 |

出典: (p.12, Table 6)。学習率は、パラメータ群ごとのスケーリング前の基準値である (p.12)。

補足（p.12, Appendix A）:

- バッチサイズの計画: 最初の 6,000 optimizer step は 1,024 sequences、step 12,000 までは 4,096、それ以降は 8,192。
- warmup: 1,024,000 sequences で、最初の 1,000 step と 8,388,608,000 tokens に当たる。その後の基準学習率は 7.5×10⁻⁴ で一定。
- optimizer の割り当て: 対象の行列パラメータに Muon（Jordan et al., 2024; Liu et al., 2025）、残りのパラメータ群に AdamW（Loshchilov and Hutter, 2019）。再帰の入力射影 B は Muon、状態保持・入力注入のベクトル (θ, b) は AdamW。再帰の融合パラメータの weight decay は 0、正則化対象の重みの基準 weight decay は 0.1。
- 学習の想定ホライズン: LR とバッチサイズのスケジュールは 30T トークン（3,662,109,375 sequences、系列長 8,192）の設定で定義されており、主実験の評価はすべて 1T トークンの checkpoint で行った。

**共通バックボーンでの手法比較**（Section 5.3, p.7, p.8, Appendix B, p.12〜p.14）。

| 項目 | 内容 |
|---|---|
| バックボーン | [[wiki/concepts/qwen3|Qwen3]] 型の疎 MoE デコーダ、GQA attention、SwiGLU expert、Pre-RMSNorm、隠れ次元 1536、attention head 次元 128、語彙 151,936、入出力埋め込みは非共有、全ブロックが MoE モジュールを持ち shared expert は無し (p.12) |
| 規模 | 活性 約 0.80B・総計 約 7.406B（ベースライン）、ループ版は活性 約 0.81B・総計 約 7.4B (p.8) |
| 活性 expert | 各層の訪問ごとに 8 (p.8) |
| データ | Dolma 3 Mix の固定サブセット（allenai/dolma3_mix-6T、revision 689a3ea2d8217e64d73a5058913fa43ad15e81aa）。Qwen3 Base トークナイザ。原文のハッシュで train/validation/test に分割し、完全重複が分割をまたがないようにした。4 モデルとも処理済みスナップショットとトークン順序が同一 (p.12, p.13) |
| 学習 | 200B トークン (p.13, Table 8) |
| 比較方法 | 本手法、Parcae、SMELT、非ループの参照 (p.7) |

ベースラインの非ループ参照は、バックボーンの活性パラメータが約 0.569B、出力ヘッドを含めると約 0.803B (p.12)。

各手法のアーキテクチャ（Table 7, p.13）:

| Method | Layout | Active/total | Experts/layer | Expert width | Q heads | KV heads |
|---|---|---|---|---|---|---|
| Baseline | 15 independent blocks | 0.80/7.406 | 128 | 768 | 16 | 8 |
| Ours | 2+4×2+5 | 0.81/7.427 | 176 | 768 | 16 | 8 |
| Parcae | 2+4×2+5 | 0.81/7.430 | 176 | 768 | 16 | 8 |
| SMELT | 4+8×2+4 | 0.81/7.361 | 192 | 480 | 10 | 5 |

出典: (p.13, Table 7)。Layout は Prelude + Core × iterations + Coda の表記、Active と total の単位は B（active は展開後の概算）、Expert width は中間次元である。本手法と Parcae は同じ 2 パス構成（D_total=15、R=2、ρ=26.7%）・同じ expert プール規模・同じ基本 attention を使う。SMELT は層の訪問回数を増やし、attention 射影と expert 中間次元を狭める (p.8)。

共通の学習設定（Table 8, p.13）:

| 設定 | 値 |
|---|---|
| Training tokens | 200B |
| Sequence length | 4,096 |
| Global batch size | 2,048 sequences |
| Precision | BF16 |
| Optimizer | AdamW |
| Peak learning rate | 3×10⁻⁴ |
| Learning-rate schedule | Linear warmup over approximately 2B tokens, then constant |
| Adam (β₁, β₂) | (0.9, 0.95) |
| Adam ε | 10⁻⁸ |
| Base weight decay | 0.1 |
| Gradient clipping | 1.0 |
| Attention/hidden dropout | 0/0 |
| Active experts per visit | 8 |
| Load balancing | Auxiliary-loss-free expert-bias updates |
| Expert-bias update rate | 10⁻³ |

出典: (p.13, Table 8)。手法ごとの weight decay の割り当ては Appendix B.3 に書かれている (p.13)。

ルーティングと負荷分散（p.12, p.13）: ルータは sigmoid スコアを使い、expert bias は選択にだけ効かせ、出力の重みは元のルーティングスコアを使う（Wang et al., 2024 の aux-loss-free 方式）。補助の負荷分散損失の係数は 0。共有 Core のルータと expert bias は反復をまたいで再利用し、expert の選択は訪問ごとに現在の隠れ状態から再計算する。

各手法の実装（Appendix B.3, p.13）:

- 本手法: 1 回目は正規化した Prelude 表現を共有 Core に直接入れる。以降は、独立に parameterize した状態保持係数と入力注入係数で再帰状態と固定入力を混ぜる。Core は 2 回実行し、cross-stage residual で元の Prelude 出力を Coda の前に足す。B・θ・b は反復間で共有する。AdamW の GQA-MoE 設定では融合パラメータにも主モデルの weight decay（0.1）がかかり、正規化パラメータは共通の正規化パラメータ群の規則に従う。
- Parcae: ランダム状態の初期化、入力注入、結合した状態保持、出力射影を共通バックボーンに実装し、反復は固定の 2 回、両方を通した全逆伝播とした。初期状態は標準偏差 0.02・範囲 [−0.06, 0.06] の切断正規分布。入力射影と出力射影は恒等で初期化。入力注入と状態保持の初期係数はそれぞれ約 0.804719 と 0.447214。Parcae の仕様に従い、入出力射影と状態保持・入力注入のベクトルは weight decay なしのパラメータ群に入れる。
- SMELT: 独立 16 ブロックのうち中央の 8 ブロックを 2 回繰り返し、再帰領域内の attention と MoE の残差更新を 1/2 倍する。残差ストリームの次元は 1536 のまま。Q/KV head は 10/5、expert 中間次元は 480、各層 192 expert。Prelude と Coda の残差更新係数は 1。
- 注意点: Parcae との比較は、初期化・入力融合・cross-stage residual・境界正規化・手法固有の optimizer のグルーピングを含む完全な再帰構成の比較であり、状態保持のパラメータ化だけを切り出した ablation ではない (p.13)。

評価プロトコル（p.8, p.14）:

- Dolma 検証 PPL は、保持した検証セットの loss を指数化して算出する。
- LAMBADA は target-word PPL を、固定の評価版 5,153 件の test、zero-shot で測る。
- 全モデルで評価データ・トークナイザ・採点規則が同一で、ループ版は評価時にも Core の 2 回反復を保つ。Table 3 の学習量は effective training tokens である (p.14)。

**Ablation と mHC の設定**（Section 5.4・5.5, p.8, p.9, Appendix C, p.14）。

- 部品 ablation: MLA-MoE の再帰モデルで、活性 約 1.3B・総計 約 14.6B（OE 4.23B を含む）、約 100B トークン付近で評価する。再帰の全バリアントは 2 パスの Prelude-Core-Coda（R=2）・expert 容量・学習設定を共有する。深さを合わせた非再帰モデル（活性 約 1.3B・総計 約 14.5B）を追加の参照にした (p.8)。隠れ次元 1536、expert 中間次元 512、MLA は 16 head・Q/KV 低ランク次元 768/256。再帰バリアントは、深さを合わせた非再帰の参照（総計 約 14.5B、OE 4.23B 込み）の予算に合わせて一様な expert プール復元を行い、結果として活性 約 1.3B・総計 約 14.6B（OE 4.23B 込み）になる (p.14)。
- mHC 比較: 同じデータ・系列長・global batch size・約 100B トークンで、4 ストリームの mHC と再帰を組み合わせたモデルを、非再帰の mHC ベースラインと比べる。再帰モデルは 2 パスの共有 Core で非再帰ベースラインの展開深さに合わせる (p.9)。両モデルとも活性 約 1.3B。総計はベースライン 14.5B・再帰 11.9B、どちらも OE 約 4.23B を含む。再帰側は共有で失われた容量を復元せず、元の expert プール規模を保つ (p.9, p.14)。両モデルとも mHC の残差ストリーム 4 本、隠れ次元 1536、MLA 16 head（Q/KV 低ランク次元 768/256）、expert 中間次元 512。再帰モデルは Coda 内の元の post-recurrent な融合と正規化の境界を保つ (p.14)。
- 損失の集計（Appendix C.3, p.14）: 系列長 8,192、global batch size 2,048 で、1 optimizer step あたり 16,777,216 トークン。学習 LM loss は 100B トークンの手前の最後の完全な 100 step の平均（step 区間 [5861, 5961)、約 98.33B〜99.99B トークン）。検証 loss は、一般領域・知識・数学・コードにまたがる 20 個の held-out 検証セットの重みなし平均で、step 6,000（約 100.66B トークン）の値。各指標系列は集計の前に固定し、再試行で同じ step の記録が複数ある場合は最新タイムスタンプのものを残す。損失差は「バリアントの loss − 対応する参照の loss」で表す。
- パラメータ規模の見積もり (p.14): 有効なアーキテクチャ設定とリポジトリのパラメータ計数スクリプトから推定した。総計は約 0.1B、OE は 0.01B の精度で報告する。活性は出力ヘッドを含み、入力埋め込みと OE を除き、設定上の平均 expert 活性予算を使って共有ブロックを展開後の訪問ごとに数える。約 1.3B という表記の精度は、融合と接続のわずかな追加パラメータを反映したもので、トークンごとにルーティングされる個別の重みの正確な数を意味しない。

### 主結果

**Table 2: 1T トークン時点の主結果**（スコアは百分率、括弧内は pp の利得、Avg. は 4 ベンチマークの重みなし平均）。

| Attention | Model | MMLU | CMMLU | C-Eval | BBH | Avg. |
|---|---|---|---|---|---|---|
| MLA | Baseline | 70.44 | 75.96 | 76.31 | 48.09 | 67.70 |
| MLA | Ours | 71.03 (+0.59) | 76.35 (+0.39) | 77.09 (+0.78) | 50.95 (+2.86) | 68.86 (+1.16) |
| KDA | Baseline | 68.69 | 74.92 | 73.83 | 44.24 | 65.42 |
| KDA | Ours | 70.63 (+1.94) | 76.50 (+1.58) | 75.39 (+1.56) | 48.32 (+4.08) | 67.71 (+2.29) |

（p.7, Table 2。OCR の表と PDF 原本の pdftotext が一致することを確認。全 4 評価でループ版がベースラインを上回る。平均と差分は再計算して一致した）

最大の改善は BBH で、MLA が 48.09 から 50.95、KDA が 44.24 から 48.32 へ上がり、利得は +2.86 と +4.08 pp (p.7)。Figure 1(a) の棒グラフの利得ラベルも同じ値である（MLA: +0.59, +0.39, +0.78, +2.86、KDA: +1.94, +1.58, +1.56, +4.08。p.1, Figure 1）。

**Table 3: 共通 GQA-MoE バックボーンでの比較**（PPL は低いほど良い。学習 83.89B トークンと 200B トークンの 2 時点）。

| Method | Active (B) | Total (B) | Dolma Val PPL 83.89B | Dolma Val PPL 200B | LAMBADA PPL 83.89B | LAMBADA PPL 200B |
|---|---|---|---|---|---|---|
| Baseline | 0.80 | 7.406 | 9.3692 | 8.4948 | 8.8334 | 6.7623 |
| Parcae | 0.81 | 7.430 | 9.2175 | 8.3596 | 8.2774 | 6.6870 |
| SMELT | 0.81 | 7.361 | 9.2050 | 8.3567 | 8.3895 | 6.4837 |
| Ours | 0.81 | 7.427 | 9.1839 | 8.3109 | 8.0987 | 6.2286 |

（p.8, Table 3。OCR と原本の数値が一致。活性パラメータは展開後の実行回数による概算、総計は共有重みを 1 回数える）

提案手法は 2 つの評価・2 つの時点のすべてで最低 PPL だった。200B では Dolma 検証 PPL が 8.3109（Parcae 8.3596、SMELT 8.3567）、LAMBADA の target-word PPL が 6.2286（Parcae 6.6870、SMELT 6.4837）。非再帰ベースラインに対する減少率は Dolma で 2.16%、LAMBADA で 7.89%（論文記載値。再計算でも 2.16% と 7.89%）で、同じ順位は 83.89B トークンでも保たれる (p.8)。Figure 1(b) の凡例にも 200B の Dolma 検証 PPL（Baseline 8.4948、Parcae 8.3596、SMELT 8.3567、Ours 8.3109）が載っている (p.1, Figure 1)。

Figure 1(b) は学習 LM loss の曲線（縦軸の目盛は 2.12〜2.30、横軸は学習トークン 50〜200B）で、拡大の挿入図に 2.145 と 2.155 の目盛がある (p.1, Figure 1)。曲線の個別の値は図から読み取れなかった。

### Ablation・分析

#### ループ構成: 反復回数と Core 深さ（Figure 3）

D_total=20・等パラメータ・等 FLOPs・一様な expert プール復元・170B トークン時点の学習 LM loss。Figure 3 の各点ラベルを表にした。R と Core の層数は、点ラベルの ρ と D_total=20 から導いた値（計算）で、同じ色は Core 層の総実行回数と Prelude・Coda の深さが同じ構成。

| Core 層の総実行回数（色） | Core 深さ比 ρ | Core 層数 × R（計算） | 学習 LM loss |
|---|---|---|---|
| 2 | 5% | 1 × 2 | 1.575937 |
| 6 | 15% | 3 × 2 | 1.564975 |
| 6 | 5% | 1 × 6 | 1.573816 |
| 10 | 25% | 5 × 2 | 1.561756 |
| 10 | 10% | 2 × 5 | 1.566468 |
| 12 | 30% | 6 × 2 | 1.561025 |
| 12 | 20% | 4 × 3 | 1.561940 |
| 12 | 10% | 2 × 6 | 1.563824 |
| 14 | 35% | 7 × 2 | 1.560288 |
| 14 | 10% | 2 × 7 | 1.568435 |
| 18 | 45% | 9 × 2 | 1.570176 |
| 18（R=3） | （ρ=30%・6 層 × 3 と推定） | 6 × 3 | 6.931539（発散。プロット範囲外） |

（p.5, Figure 3。ページ画像のラベルから転記。20% の点の R=3 の位置は、図の横軸と色の線から読み取った。ρ=30% の 18 回実行の行は、本文に「3 回反復・18 Core 層実行」とだけ書かれているため、層数は 18÷3 から推定した）

- 反復回数: 2 回が、評価した比較の範囲でそれ以上の反復より低い loss だった。Prelude と Coda を各 3 層に固定して反復回数を 2 から 7 へ増やすと、ρ が 35% から 10% に下がり、loss は 1.5603 から 1.5684 に上がる (p.5)。この結果と、SMELT・SenseNova-Loop の 2 パス構成に合わせて R=2 を既定とした (p.5)。
- Core 深さ: 2 パスの構成で ρ を 5% から 25%、35% に上げると loss は 1.5759 から 1.5618、1.5603 に下がり、さらに 45% に上げると 1.5702 に上がる (p.5)。固定の展開深さで共有 Core を広げると独立な境界層が減る。ρ が 25%〜35% なら Prelude と Coda に各 3〜5 層が残るが、45% では各 1 層しか残らない。したがって共有範囲を広げても改善は単調にならない (p.5)。以降の実験は 2 回反復・ρ=25%〜35% を使う (p.5)。

#### 復元方式の比較（Table 1）

**Table 1: Ours に対する検証 loss の変化**（負は改善、正は悪化。ΔVal. Avg. は 20 個の held-out 検証セットの重みなし平均 loss の変化で、代表 5 セットを個別に示す）。

| Strategy | ΔVal. Avg. | ΔMMLU | ΔCMMLU | ΔGSM8K | ΔFullStackBench | ΔOWT2 |
|---|---|---|---|---|---|---|
| Ours | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Depth-Width | −0.0007 | +0.0025 | −0.0198 | +0.0019 | +0.0141 | −0.0009 |
| Attn-FFN | +0.0112 | +0.0323 | +0.0217 | +0.0086 | +0.0181 | +0.0090 |

（p.6, Table 1。PDF のページ画像で 6 列とも確認。原本では 2 段の表に分かれており、行を結合して 1 表にした。Ours の行は太字・網掛け）

- Attn-FFN は Ours に比べて平均検証 loss が約 0.0112 悪化し、6 列すべてで悪化。Depth-Width は約 0.0007 低い (p.6)。
- Ours と Depth-Width の平均差は小さく、タスク別では得失が割れる。Ours は MMLU・GSM8K・FullStack-Bench で loss が低く、Depth-Width は CMMLU と OWT2 で良い (p.6)。
- 平均差が小さくタスクごとの得失があること、および既存実装との互換性を踏まえて採用した。expert プール拡張は元の attention と expert 1 個あたりの FFN 次元を保つため、既存のカーネル実装を再利用しやすい (p.6)。

#### 復元の有無の効果（Figure 4）

D_total=20・R=2・ループ構成は復元の前後で同一・170B トークン時点の学習 LM loss。Figure 4 の点ラベルを表にした。

| Core 深さ比 ρ | 復元なし（青） | 一様な expert 拡張（緑） |
|---|---|---|
| 5% | 1.576043 | 1.575937 |
| 15% | 1.577199 | 1.564975 |
| 25% | 1.569050 | 1.561756 |
| 35% | 1.575146 | 1.560288 |
| 45% | 1.592185 | 1.570176 |

（p.6, Figure 4。ページ画像のラベルから転記。非再帰の参照 loss は点線で 1.587159。各曲線の最良構成は丸で示され、復元なしは ρ=25%（1.569050）、復元ありは ρ=35%（1.560288））

- 一様な層ごとの expert 拡張は、評価した全構成で loss を下げる。ρ=25% と 35% では、復元により 1.5691 と 1.5751 から 1.5618 と 1.5603 に下がる (p.6)。
- 復元なしの 45% は 1.592185 で、非再帰の参照 1.587159 を上回る（悪い）。5%〜35% の復元なしは参照より低い（図の点ラベルより。p.6, Figure 4）。

論文はこれらをまとめて、2 回反復・Core 深さ 25%〜35%・一様な層ごとの expert 拡張という統一構成を導いた (p.6)。

#### 部品 ablation（Table 4）

**Table 4: 約 100B トークン時点の部品 ablation**（低いほど良い。検証 loss は 20 個の held-out 検証セットの重みなし平均）。

| Variant | Val. loss ↓ | Train loss ↓ |
|---|---|---|
| Non-recurrent baseline | 1.848004 | 1.626291 |
| Full method | 1.801952 | 1.586823 |
| No cross-stage residual | 1.832668 | 1.608155 |
| Additive fusion | 1.804715 | 1.588480 |
| Concatenation+random | 1.810110 | 1.592462 |

（p.8, Table 4。原本と OCR が一致。「Concatenation+random」は、ランダム初期状態からの連結＋線形融合）

フル手法との差（計算）:

| Variant | Val. loss の差 | Train loss の差 |
|---|---|---|
| Non-recurrent baseline | +0.046052 | +0.039468 |
| No cross-stage residual | +0.030716 | +0.021332 |
| Additive fusion | +0.002763 | +0.001657 |
| Concatenation+random | +0.008158 | +0.005639 |

- cross-stage residual を外すと、検証 loss が 1.8020 から 1.8327、学習 loss が 1.5868 から 1.6082 に悪化する (p.8, p.9)。論文は、初期表現を明示的な経路で保つ価値を示すと解釈している (p.9)。この除去による悪化（検証 +0.0307）は、非再帰ベースラインとフル手法の差（検証 0.0461）の約 3 分の 2 に当たる（本ページでの計算）。
- 状態更新の方式: ゲート融合（1 回目の直接入力あり）を、要素ごとの加算（1 回目の直接入力は保持）、およびランダム初期状態からの連結＋線形射影と比べた。cross-stage residual は残している。2 つの代替は検証 loss を 1.8020 から 1.8047 と 1.8101 に悪化させ、学習 loss の順序も同じ（1.5868 に対して 1.5885 と 1.5925）(p.9)。加算融合も十分に競合的だが、評価した全構成で完全版が学習・検証ともに最低の loss で、チャネルごとに状態保持と入力注入を制御することと cross-stage residual の組み合わせを支持する、と論文は述べる (p.9)。

#### mHC との統合（Table 5）

**Table 5: 約 100B トークン時点の mHC 比較**（パラメータは B 単位、共有重みは 1 回カウント、復元なし。検証 loss は 20 個の held-out 検証セットの重みなし平均、学習 loss は 100B トークン付近の窓の平均）。

| Model | Active (B) | Total (B) | Val. loss | Train loss |
|---|---|---|---|---|
| mHC | 1.3 | 14.5 | 1.810356 | 1.591382 |
| mHC+Loop | 1.3 | 11.9 | 1.784440 | 1.572306 |

（p.9, Table 5。原本と OCR が一致）

- 再帰モデルは、総パラメータを少なくして（14.5B から 11.9B）言語モデリングを改善した。平均検証 loss は 1.8104 から 1.7844 に下がり、20 個の検証セットのうち 18 個で改善し、学習 loss は 1.5914 から 1.5723 に下がる (p.9)。差は検証 −0.025916、学習 −0.019076（計算）。
- この比較の動機: 本手法は、ループ内の状態更新と cross-stage の残差接続を明示的に構造化する。そのため、mHC や Attention Residuals のような層間の残差情報の流れを強化する最近のアーキテクチャと利得が重複しないか、が論点になる。結果は、この設定で情報の流れの設計と mHC の相性が良いことを支持する (p.9)。

### 制約・限界・失敗ケース

論文自身が書いている範囲（p.9, Limitations）:

- 事前学習で最初からループ MoE を作る場合だけを扱う。既存の非再帰 checkpoint からのウォームスタートや後付けのループ化は調べていない。
- 評価はすべて事前学習後のベースモデルで、SFT や RL などの post-training は無い。ループ MoE の事前学習と post-training の[[wiki/concepts/alignment|アライメント]]の相互作用は将来課題。
- 結論に挙がる今後の課題: 大きな反復回数とトークン適応的な深さへの拡張、推論の end-to-end の効率の測定 (p.9)。

失敗ケース・負の結果:

- Figure 3 の 3 回反復・18 Core 層実行の構成は発散した（loss 6.931539）(p.5, Figure 3)。
- 反復回数を増やすと loss が悪化する（R=2 → 7 で 1.5603 → 1.5684）。Core 深さ比 45% でも悪化する (p.5)。
- 復元なしの ρ=45% は非再帰の参照より悪い（1.592185 対 1.587159。p.6, Figure 4）。

本ページの観察（論文の記述ではない。推測を含む）:

- 論文内で、シード間のばらつき・信頼区間・標準誤差の記載は確認できなかった。Table 6 の random seed は 48 の 1 つだけである (p.12, Table 6)。+1.16 pp の MLA 平均利得（Table 2）や、Table 4 の加算融合との差 0.0028 がノイズの範囲かどうかは、論文から判断できない。
- 主実験の 1T トークン checkpoint は、30T の学習ホライズンのスケジュール（warmup 後は学習率一定）の途中点である (p.12)。減衰後の最終モデルの評価ではない。
- 推論コストの実測は無い（今後の課題とされている。p.9）。等 FLOPs と謳うが、展開深さ分の KV キャッシュとレイテンシは本文に数値が無い。
- Parcae との比較は、完全構成どうしの比較で、状態保持のパラメータ化だけの切り出しではない (p.13)。共通バックボーンでの実装は、元論文の学習設定そのものではない (p.12)。
- ループ MoE の主結果は 2 つのバックボーン（MLA・KDA）で、各 1 回の学習である。ベンチマークは 4 つ（MMLU・CMMLU・C-Eval・BBH）で、コードや数学のベンチマーク値は主表に無い（Table 1 では GSM8K と FullStackBench の検証 loss だけ）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 平均 Avg.（4 ベンチ） | 67.70 → 68.86（+1.16 pp） | MLA 69B MoE・1T トークン・ベースライン対ループ版 | p.7, Table 2 |
| 平均 Avg.（4 ベンチ） | 65.42 → 67.71（+2.29 pp） | KDA 51B MoE・1T トークン | p.7, Table 2 |
| BBH | 48.09 → 50.95（+2.86） | MLA | p.7, Table 2 |
| BBH | 44.24 → 48.32（+4.08） | KDA | p.7, Table 2 |
| MMLU | 70.44 → 71.03（+0.59） | MLA | p.7, Table 2 |
| MMLU | 68.69 → 70.63（+1.94） | KDA | p.7, Table 2 |
| CMMLU | 75.96 → 76.35（+0.39） | MLA | p.7, Table 2 |
| CMMLU | 74.92 → 76.50（+1.58） | KDA | p.7, Table 2 |
| C-Eval | 76.31 → 77.09（+0.78） | MLA | p.7, Table 2 |
| C-Eval | 73.83 → 75.39（+1.56） | KDA | p.7, Table 2 |
| Dolma 検証 PPL | 8.3109（Parcae 8.3596、SMELT 8.3567、Baseline 8.4948） | 共通 GQA-MoE・200B トークン | p.8, Table 3 |
| LAMBADA PPL | 6.2286（Parcae 6.6870、SMELT 6.4837、Baseline 6.7623） | 共通 GQA-MoE・200B トークン | p.8, Table 3 |
| ベースライン比の PPL 減少 | Dolma 2.16%、LAMBADA 7.89% | 200B トークン | p.8 |
| 学習 LM loss | 1.560288（ρ=35%、復元あり）/ 1.587159（非再帰） | 20 層・R=2・170B トークン | p.6, Figure 4 |
| 学習 LM loss | 1.5603（ρ=35%）/ 1.5618（ρ=25%）/ 1.5759（ρ=5%）/ 1.5702（ρ=45%） | 20 層・R=2・170B トークン | p.5 |
| 学習 LM loss | 1.5603 → 1.5684（R=2 → 7） | Prelude・Coda 各 3 層 | p.5 |
| 検証 loss | 1.801952（フル）/ 1.832668（cross-stage residual なし）/ 1.848004（非再帰） | MLA-MoE 約 1.3B 活性・約 100B トークン | p.8, Table 4 |
| 検証 loss | 1.784440（mHC+Loop、総計 11.9B）/ 1.810356（mHC、総計 14.5B） | 約 100B トークン、20 検証セット中 18 で改善 | p.9, Table 5 |
| 平均検証 loss の差 | Attn-FFN +0.0112、Depth-Width −0.0007（対 Ours） | MLA-MoE・約 100B トークン | p.6, Table 1 |
| 発散した構成の loss | 6.931539 | 3 回反復・18 Core 層実行 | p.5, Figure 3 |

## 未収録数値と理由

- 節番号 5.2（p.7 の見出し「5.2 Main Results」）: 研究結果の数値ではない。
- 参考文献の年号・巻号・ページ番号・arXiv ID（p.10, p.11 の References と本文中の引用年）: 研究結果の数値ではないため。
- 著者脚注・連絡先メールアドレス（p.1）: 研究内容ではない。
- 図の個別曲線の値（p.1 Figure 1(b) の学習 LM loss 曲線の各点）: 図の画像内にあり、ページ画像から個別の値を読み取れなかったため（凡例の PPL と目盛だけ転記した）。
- 式の添え字・次元の記号に含まれる数字（式 1〜7）: 数値データではなく記法のため。ただし α・Δ・θ・b・B の定義は本文に記載した。
- 数値インベントリの low・mid 候補（節番号・Table 番号・Figure 番号・脚注の番号など）: 研究内容の数値ではない。
- Figure 3・Figure 4 の目盛・軸範囲の数値: 点ラベルの値は全て収録したため、軸目盛は載せない。

## What it changes in the wiki

- [[wiki/concepts/looped-transformers]] と [[wiki/concepts/recurrent-depth-transformer]]: 等パラメータ・等 FLOPs 条件の「ループ MoE の構成の経験則」（R=2・Core 深さ比 25%〜35%・共有で浮いた分を expert プールへ）と、1T トークン・69B 級での検証例を追記する候補。
- [[wiki/concepts/manifold-constrained-hyper-connections]]: mHC と再帰の併用で検証 loss が 1.8104 から 1.7844 に下がった例（総パラメータは 14.5B から 11.9B）を追記する候補。
- [[wiki/concepts/muon-optimizer]]: 1T トークンの主実験が Muon（行列パラメータ）と AdamW（再帰の融合ベクトル）の併用で学習されている点（学習率 7.5×10⁻⁴、Muon momentum 0.95、NS 5 反復）。
- [[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]]: 本論文が Parcae と、初期状態（ガウスノイズか Prelude の直接入力か）と α・Δ の結合の有無で差別化している点、および共通バックボーンでの PPL 比較結果。
- Primula 設計（[[wiki/clips/primula-2b-pretraining-design]]。閲覧のみ）との関係: Primula が先行研究として参照するループの安定化手法（Parcae・Hyperloop など）に対し、本論文は「1 回目の入力を直接入れる」「境界 RMSNorm とチャネルごとのゲート融合」「Prelude→Coda の残差」という別の安定化の組み合わせと、反復回数 2 回・Core 比 25%〜35% の経験則を与える。ただし本論文は MoE かつ 4 評価・シード 1 つで、Primula の 2B dense・42B トークンとは規模とアーキテクチャが違うため、そのまま移せるかは未検証。編集は Curator の判断を待つ。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/looped-transformers]]
- [[wiki/concepts/recurrent-depth-transformer]]
- [[wiki/concepts/manifold-constrained-hyper-connections]]
- [[wiki/concepts/muon-optimizer]]
- [[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]]
- [[wiki/sources/scaling-up-test-time-compute-with-latent-reasoning-a-recurrent-depth-approach]]
- [[wiki/sources/scaling-latent-reasoning-via-looped-language-models]]
- [[wiki/clips/primula-2b-pretraining-design]]

> Full text: [[raw/papers/Scaling_Looped_MoE_Language_Models_under_Matched_Budgets_Information_Flow_and_Parameter_Allocation]]
