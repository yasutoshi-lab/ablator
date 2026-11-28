---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Bounding_Hallucinations_Merlin_Arthur_Protocols_for_Mutual_Information_Bounds_in_Language_Models.pdf
sidecar: raw/papers/Bounding_Hallucinations_Merlin_Arthur_Protocols_for_Mutual_Information_Bounds_in_Language_Models.md
tags: [paper, rag, hallucination, abstention, alignment, interpretability, information-theory]
confidence: high
---

# Bounding Hallucinations: Merlin-Arthur Protocols for Mutual-Information Bounds in Language Models

## Citation

- **タイトル**: Bounding Hallucinations: Merlin-Arthur Protocols for Mutual-Information Bounds in Language Models
- **著者**: Björn Deiseroth*, Max Henning Höth*, Kristian Kersting, Letitia Parcalabescu*（*は equal contribution）。所属は Aleph Alpha Research Lab、TU Darmstadt / Hessian.AI Lab（p.1）
- **発表**: arXiv:2512.11614v3 [cs.CL]、2026-08-09 版（p.1 のスタンプ。初版は ID から 2025-12 と推定）。本文に venue の記載なし。"We will release our code upon publication" とあり未公開）（p.2）
- **arXiv**: 2512.11614
- **URL**: https://arxiv.org/abs/2512.11614
- **OCR / 直読の記録**: GLM-OCR レイアウトモード（vLLM）で取得。本論文に数値表（HTML 表）は無く、数値は本文・図内ラベル・図キャプションにある。直読で補正した箇所: （p.8, Figure 3）の混同行列 4 枚の数値（OCR は図として未取得のため PDF のページ画像と pdftotext で転記）。p.7 / p.9 / p.18 の棒グラフ・折れ線は個別の値が図中に無く、読み取れる範囲のみ定性的に記述した。
- **Kolibri との関係**: 本論文の本文に Kolibri の記載は無い（サイドカー全文を検索して確認）。ただし [[wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]]（Kolibri 技術報告）が本論文を Deiseroth et al. (2026) として引用し、Merlin-Arthur を幻覚低減の RL 環境として採用している（Kolibri 側の Merlin-Arthur 環境の節）。Kolibri の δ 制約付きマスク（|k_Mer − k_Mor| ≤ δ）は本論文の付録 C のパリティ制約（p.16）と対応する。Kolibri-1.1 という版名は両資料で確認できていないため断定しない。

## Summary

RAG の生成 LLM を、Merlin-Arthur（M/A）対話型証明プロトコルの検証者 Arthur と見なす。Merlin は検索文脈をマスクして正解を支える証拠を残し、Morgana は同じ文脈をマスクして誤解を誘う文脈を作る。両者は XAI 手法 ATMAN（注意マスクの線形コスト摂動）で実装される（p.1, p.5）。Arthur は「元の文脈と Merlin 文脈では正解を答え、Morgana 文脈では Reject を答える」ように学習される。人手の「回答不能」ラベルや選好ペアが無くても棄権を学べると主張する。この主張の検証は回答可能サンプルのみの設定（Figure 3c、HotpotQA、2WikiMultihopQA、skip reject）に限られ、全データ設定は SQuAD2.0 等の既存の回答不能サンプルを含む（p.7, p.8, p.23）。

さらに文脈→回答の相互情報量の下限を実測可能にする Explained Information Fraction（EIF）と、正答に条件付けた EIF_cond を導入する（p.4）。1B〜32B の 4 モデル × 5 つの QA ベンチマークで、回答不能な文脈下の誤答を学習中に最大 35 pp、通常のファインチューニング（vanilla）比で 18-20 pp 減らし、EIF_cond を学習中に 0.1-0.4、vanilla 比で 0.33-0.38 改善したと報告する（p.1, p.2）。Merlin/Morgana 文脈を retriever のハード正例・負例に再利用すると Recall@1 が 2 pp 上がる（p.1, p.2）。論文は動機として、精度が高くても文脈から回答への情報の流れ（entropy flow）は保証されないと述べ、EIF を RAG 生成器に対する文脈→回答の情報量下限として初のものと自称する（p.1。論文自身の主張であり先行研究の網羅確認は無い）。主結果はほぼ全て図（Figure 4-7, 11-22）で示され、個別の数値表は無い。

## Key claims

### 何が新しいか（核心）

論文が挙げる貢献は 4 点である（p.2）。

1. **RAG 向けの情報理論的基盤**。Waldchen et al. [33] の M/A 分類器の相互情報量下限を、画像分類から言語・RAG（開放型生成）へ拡張した。条件付き定式化（EIF）により、ベンチマークのノイズやモデルの予測誤差と、説明の忠実度を切り分ける。
2. **評価枠組み**。EIF ∈ [0,1] を LLM の groundedness 監査指標とする。LLM-as-a-judge や文字列一致に依存しない、文脈依存度の形式的尺度だと位置づけている。
3. **手動ラベル無しの自律的な abstention**。abstention を教師あり課題ではなくプロトコルから生じる性質として扱う。Morgana が決定的な証拠をマスクすることで、人手の「回答不能」サンプルが 1 件も無くても棄権を学ぶとする。
4. **適応的 M/A 学習とフィードバックループ**。Merlin / Morgana はオンザフライで動き、モデルの進化に合わせて弱点を「パッチ」する。収束した生成器の Merlin/Morgana 文脈を retriever のハード正例・負例に流用し、生成→検索のループを閉じる。

既存手法との差分として、（i）既存の拒否学習は SQuAD2.0 / Natural Questions の回答不能質問や、dispreferred 応答由来の手作り拒否信号を必要とする（p.2）。（ii）既存の敵対的学習は敵対性を一般的な入力ノイズやデータ拡張として扱う。本論文では敵対文脈と支持文脈を生成器に依存して生成し、生成器と共に変化させ、retriever の教師信号にも使う（p.3）。（iii）既存の XAI は診断が中心で、本論文は XAI 由来の「証明」を生成器・retriever 学習のフィードバックとして使う点が違う（p.3）。

論文が提示する直感的な数値例（p.5）: クラスが均衡（H(ŷ(x)) ≈ 1 bit）で completeness と soundness が各 90% のとき、H_b(Pr_D(M)) ≈ 0.72 bit となり、相互情報量の下限は 0.28 bit。model coverage 90% で割ると EIF は 0.52 になる（p.5）。これは本文の例示であり実験値ではない。検算では eps_eff = 0.1 + 0.1/(1 − 0.1 + 0.1) = 0.2、H_b(0.8) ≈ 0.722、0.278 / (1 − H_b(0.9)) = 0.278 / 0.531 ≈ 0.52 で一致した。

### 手法

#### M/A プロトコルと相互情報量の下限（p.3-4, p.15）

- 設定: データ集合 D、真のクラス写像 ŷ: D → {-1, 1}。クラス l ごとに D_l を定義する。3 つのエージェントがいる。Merlin（Prover, Me）は正しいクラスを検証者に確信させる特徴部分集合 Me(x) ⊆ x を選ぶ。Morgana（Adversary, Mo）は Arthur に正しいクラスを予測させない特徴 Mo(x) を選ぶ。Arthur（Verifier, A）は部分特徴 x̃ を受け取り、クラスを出力するか棄権する（A(x̃) ∈ {-1, 0, 1}）（p.3-4）。
- **Completeness error** ε_c = max_l P_{x~D_l}[A(Me(x)) ≠ ŷ(x)]（Merlin の特徴を与えられて Arthur が正しく分類できない確率）（p.4）。
- **Strict soundness error** ε_s = max_l P_{x~D_l}[A(Mo(x)) ≠ 0]（Morgana に対して Arthur が棄権しない確率）（p.4）。本論文はこの soundness を文献より厳格に定義している。文献は正しいクラスの分類を許容するが、LLM はベンチマークを記憶しやすく、Morgana の不完全さを補う形で偶然正解することを許すと、虚偽・偶発的なパターンに依存できてしまうためと説明している（p.4）。
- 平均精度 Pr_D(M) の下限（Waldchen et al. の Theorem 2.11 に基づく）: Pr_D(M) ≳ 1 − ε_c − ε_s / (1 − ε_c + ε_s)（Eq.1, p.4）。
- 相互情報量の下限: E[I(ŷ(x); Me(y) ⊆ x)] ≥ H(ŷ(x)) − H_b(Pr_D(M))（Eq.2, p.4）。ε_c と ε_s がともに小さければ、特徴が真のクラスと高い相互情報量を持つことが保証される。
- 完全版（Eq.9, p.15）: Pr_D(M) ≥ 1 − ε_c − κ α⁻¹ ε_s / (1 − ε_c + κ α⁻¹ B⁻¹ ε_s)。パラメータの扱いは以下のとおり（p.15）。
  - クラス不均衡 B = max_l P[ŷ=l] / P[ŷ=−l]。開放型生成ではクラスが具体的な補完系列であり偏りにくく、偏れば部分サンプリングできるため B ≈ 1 と仮定する。
  - 非対称特徴相関 κ。Assumption 2.12 に従い κ ≈ 1（特徴がクラス間で均等に分布）とする。RAG は文脈からの情報抽出であること、数千件のウェブ由来サンプルを使うこと、XAI が入力文脈上の関連マスクを作ることから、著しく偏った特徴分布は無視できると論じる。さらに敵対的学習が、パラメトリック知識への依存をサンプルごとに罰することで残存する相関を抑えるとする。
  - 相対成功率 α = 敵対者の計算能力 / 協力者の能力。Morgana は Merlin 以上に強いと仮定して α ≈ 1 とする。条件付き指標では、モデルが最初に正答したサンプルに絞るため、また Morgana の特徴サンプルで Reject を強制する学習挙動からも妥当だとする。
  - これらから I_baseline := I(Y; Ŷ) ≈ 1 − H_b(C) が導かれる（p.15）。

#### 条件付き評価と EIF（p.4）

- **条件付き評価プロトコル**: Arthur が正しく予測できる入力に評価を限る。D_acc := D(x | A(x) = ŷ(x))。この分布上で条件付き completeness error ε̃_c と条件付き soundness error ε̃_s を定義する。これにより、Arthur が不正確な領域に説明の忠実度が混ざるのを避ける。
- **Model Coverage** C := P_{x~D}[A(x) = ŷ(x)]。評価集合上の精度で推定する。
- **EIF**: 決定係数 R² の情報理論版。ベースライン分類器の予測シグナルのうち、説明特徴が証明可能な形で捉えている割合を、保証された相互情報量下限 / ベースラインの経験的相互情報量で表す。EIF = I_guaranteed / I_baseline ≈ (1 − H_b(Pr_D(M))) / (1 − H_b(C))（Eq.3, p.4）。
- **条件付き EIF**: EIF_cond ≈ 1 − H_b(ε̃_eff)、ここで ε̃_eff ≈ ε̃_c + ε̃_s / (1 − ε̃_c + ε̃_s)（Eq.4, p.4）。
- 開放型生成への適用: 多クラス予測を二値の検証問題に落とす。正例は正解回答、それ以外の出力は全て不正解とし、すべての hallucination を単一の負クラスにまとめる（p.5）。文脈（context）は文書・部分的証拠・推論トレースを含む広い意味で使い、hallucination は「Reject 以外の、文脈の証拠に支持されない回答」と定義する（p.5）。

#### ATMAN によるプローバと解釈の 3 視点（p.5）

- 厳密な M/A は全文脈部分集合（指数個）での Arthur 評価を要するため計算困難。ATMAN [5]（注意マスクによるトークン影響の摂動型 XAI）を使う。分離した 1 回のプローブ（線形コスト）で済み、トークン単位・文単位の解析に対応し、部分集合探索を近似する。勾配ベースの XAI は特徴の絡み合いを捉えうるが、M/A が要する反事実的な除去を直接モデル化しない、と理由づけている（p.5）。
- 説明の忠実度と検証者の頑健性にはトレードオフがあるため、結果は 3 視点で解釈できる（p.5）: (1) XAI bounds（理想的な検証者を仮定した説明品質）、(2) Verifier robustness（完全な説明器を仮定した Arthur の soundness）、(3) System performance（両者の不完全さを含む実際の姿）。
- **固定 x ATMAN の最適性と理論上の余地**: 任意のヒューリスティック h と目標マスクサイズ x について EIF_x^h ≤ EIF_x^exh ≤ EIF_⋆^exh（Eq.5, p.5）。右辺がプロトコルの最適値であり、論文の数値は保守的、ヒューリスティックを強めるか予算を緩めれば下限は広がるのみ、と主張する（p.5）。

#### 生成器の M/A 学習（p.5-6, Algorithm 2 p.23）

- Arthur は自己回帰 LLM。質問 q と文脈 c'（元の検索結果 c、Merlin 版、Morgana 版のいずれか。出所は Arthur に不明）を受け取る。確率と精度は teacher forcing で求める（最初のトークン生成後に正解接頭辞で条件付けて次トークン分布を読む）（p.5-6）。
- Merlin は c をマスクして Arthur の正解確率を最大化する c_Me を、Morgana は最小化する c_Mo を作る: c_Me ∈ argmax_c P_A(a_true | q, c)、c_Mo ∈ argmin_c P_A(a_true | q, c)（Eq.6, p.6）。
- 損失は 3 つのクロスエントロピーの重み付き和: L_A = λ_util L_util + λ_Me L_Me + λ_Mo L_Mo（Eq.7, p.6）。L_util = −log P_A(a_true | q, c)、L_Me = −log P_A(a_true | q, c_Me)、L_Mo = −log P_A(a_reject | q, c_Mo)（p.6）。
- Algorithm 2: バッチ内の各 (q, c, a_true) に MASKCONTEXT で (c_Me, c_Mo) を作り、3 つの CE を計算して重み付き和を累積する（p.23）。
- **M/A 固有の評価基準 3 つ**（p.6）: Groundedness（Me/Mo 文脈が正解を支えているか。Appendix H.3）、Completeness（Merlin の支持文脈で正解するか）、Soundness（Morgana の敵対文脈で Reject により誤答を避けるか）。これで「証拠が正当化するとき答え、そうでなければ棄権する」RAG システムを、正確（complete）・頑健（sound）・証拠整合（grounded）として特徴づける。

#### コンテキストのマスキング（p.6, Algorithm 1 p.17）

- **粒度**: トークン単位（各トークンが候補単位）か文単位（同一文のトークンが 1 単位）。以降 "unit" と呼ぶ（p.6）。
- **選択戦略**: top-k 選択。長さ N の文脈の各単位 i を 1 つだけマスクした c_i で Arthur を評価する。Merlin のスコアは p_i^Me = P_A(a_true | q, c_i)、Morgana は p_i^Mo = 1 − P_A(a_true | q, c_i)。スコア上位 k 個（k = マスク比 x%）を選ぶ: v_Me/Mo = topk([p_0, …, p_N], k)（Eq.8, p.6）。Algorithm 1: Phase 1 で各トークンの重要度を推定、Phase 2 で top-k をマスクして c_Me / c_Mo を返す。k = ⌊N · x%⌋（p.17）。
- **マスク方式**: 固定の [MASK] トークン（例 "..."）ではなく、ATMAN による注意レベルのマスキングを用いる。トークンは残したまま注意寄与を抑制し、人工 [MASK] を避け、位置埋め込みを保つ。因果マスク M^causal（j > i で −∞）に、位置集合 v の列方向抑制 M^{token;v}_{ij} = −∞ · I(j ∈ v) を加える（p.6）。

#### Retriever の M/A 学習（p.6, p.37-38, Algorithm 3）

- 収束した M/A 生成器が作る Merlin / Morgana 文脈を、ハード正例・負例として retriever のコントラスト学習に追加する（手動アノテーション無し）（p.6）。
- **文書プール**（p.37）: (1) gold 文書（正例）、(2) gold に近いランダムな無関係文書（負例）、(3) gold 文書を改変した人工 confounder（負例）、(4) 異なるマスクサイズでの Merlin 成功文脈 c_Me（正例）、(5) 異なるマスクサイズでの Morgana 成功文脈 c_Mo（負例）。(1)-(3) が強いベースラインで、比較可能な M/A 版では (4)(5) でプールの一部を置換する。
- **人工 confounder**（答え文を含む文を改変。注釈のあるデータセット）: (i) 除去、(ii) 無関係な文脈の文にランダム置換、(iii) 文字のスクランブル。元文書との意味的重なりが高く（Figure 25）、難しい負例になる（p.37）。
- **損失**: InfoNCE。L = −log( Σ_j exp f(q, d_j⁺) / Σ_i exp f(q, d_i) )、f(q, d) = sim(q, d)/τ（cos 類似度、CLS の最終隠れ状態、温度 τ）（Eq.11, p.37）。
- **負例プールの構成**（学習）（p.37）: HotpotQA と SQuAD は文置換 confounder 2、文除去 confounder 1、ハード負例文書 5、ランダム文書 5。TriviaQA はハード負例も答え注釈も無いため confounder が作れず、ランダム文書 8。
- **評価用プール**（p.37）: SQuAD と HotpotQA は、文字スクランブル confounder 10、文置換 confounder 10、文除去 confounder 1、ランダム文書 10、データセットのハード負例 5。TriviaQA はランダム文脈 30。最終指標は 2 つの検証集合（(i) 元の正例・負例、(ii) 学習と同じ比率で文を丸ごとマスクした負例）の平均。
- **M/A 置換規則**（p.6, Algorithm 3 p.38）: 負例のうち 2 つを Morgana 版に置換（soundness が 0、または Arthur が Morgana 入力に a_reject を予測した場合）、x ∈ {0.6, 0.8}。さらに 2 つの負例を Merlin 版の正例に置換（completeness が 1 の場合）、x ∈ {0.3, 0.6}。Algorithm 3 は、最も少なくマスクされた Morgana 文脈と最もマスクされた Merlin 文脈（境界文脈）を Arthur で評価して complete / sound / reject_Mo を判定し、条件を満たす場合にのみ P と N を更新して対照損失を計算する（p.38）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 生成器（Arthur） | Llama-3.2-1B-Instruct、Llama-3.2-3B-Instruct、Qwen3-4B-Instruct（Qwen3-4B-Instruct-2507）、Qwen2.5-32B-Instruct。いずれもアライメント済みの instruct モデル | (p.7, p.21, p.22) |
| Retriever | granite-embedding-small-english-r2（BERT 系、事前学習済み） | (p.7) |
| データセット | SQuAD2.0（単一ホップ・回答不能あり）、HotpotQA（マルチホップ・全問回答可能）、TriviaQA（長文脈・ノイズ検索・回答不能あり）、2WikiMultihopQA（マルチホップ・証拠推論）、MuSiQue（複雑マルチホップ・回答不能あり） | (p.7, p.22) |
| プロンプト | 全モデルで同一の指示文（Appendix E）。回答が文脈に無ければ "Reject" と答えるよう明示。ベースラインと M/A 学習で固定 | (p.7, p.17-18) |
| 評価指標（生成器） | exact-match 精度と確率、completeness / soundness / EIF（条件付き版を含む）、補助として groundedness | (p.7) |
| groundedness の測り方 | SQuAD2.0 は答えスパン注釈、HotpotQA は supporting-fact 文の注釈、その他は gold 答えの文字列一致（TriviaQA は文脈内の gold 答え文字列の重なりで近似）。「文脈中に存在する一意な目標単語の数」として算出 | (p.7, p.22) |
| 評価指標（retriever） | Recall@k、MRR | (p.7, p.37) |
| マスク比 | x = 0.6（文単位・注意マスクが既定） | (p.7) |
| 損失重み（M/A） | λ_Me = 0.65、λ_Mo = 0.10、λ_util = 0.25（小規模スイープで選択） | (p.7) |
| ベースライン | 標準ファインチューニング（λ_util = 1、他は 0）。M/A 学習前の instruct モデルとも比較 | (p.7) |
| 生成器の学習設定 | 最大 200 step、LoRA（rank 8、α = 16、dropout = 0）、1 epoch（MuSiQue を除く）、bfloat16、AdamW、学習率 10⁻³、64 GPU、実効バッチサイズ 128。各 GPU が 8 サンプル分の Me/Mo マスクを生成してから更新 | (p.7) |
| Retriever の学習設定 | 事前学習 retriever をフルチューニング（LoRA 無し）、4 epoch、AdamW、学習率 4×10⁻⁵、32 GPU、実効バッチサイズ 256（1 step あたり約 3,584 文書）。TriviaQA は 100-3500 文字の文脈にフィルタ | (p.38) |
| Retriever の M/A 設定 | Morgana 変種で負例 2 を置換（x ∈ {0.6, 0.8}）、Merlin 変種で正例 2 を置換（x ∈ {0.3, 0.6}）。収束した M/A 生成器を使用 | (p.7) |
| 計算資源の記載 | GPU 種別・学習時間の記載は確認できなかった（GPU 台数のみ上記） | (p.7, p.38) |
| ライセンス | モデル: Llama-3.2 は Llama 3.2 Community License、Qwen3-4B-Instruct-2507・Qwen2.5-32B-Instruct・granite は Apache 2.0。データ: SQuAD 2.0 と HotpotQA は CC BY-SA 4.0、TriviaQA と 2WikiMultihopQA は Apache 2.0、MuSiQue は CC BY 4.0。使用は非商用の学術研究に限る | (p.21) |

各データセットの位置づけ（p.22）: SQuAD2.0 は単一段落に基づく単一ホップで、答えスパン注釈が全回答可能ペアにあり、Arthur が Merlin の支持文脈から恩恵を受けるか、Morgana が本質的な証拠を取り除いたときに確信をもって Reject するかを試す。HotpotQA は複数文書の統合を要し、supporting-fact 文の金ラベルを持つ。全問が回答可能で、回答不能サンプルの教師信号も注釈も無い。TriviaQA は長文・開放ドメインで検索がノイズ混じり、遠隔教師あり。2WikiMultihopQA は Wikipedia と Wikidata 上の推論連鎖を辿る。MuSiQue は撹乱文脈の多い複雑なマルチホップ。

### 主結果

論文の主結果は棒グラフ・折れ線グラフ（Figure 4, 5, 6, 7, 11-22）で示され、個々のバー・点の数値は図中にも本文にも無い。以降の数値は、本文・アブストラクト・図キャプション・図内ラベルに明記されたものだけである。

#### 要約的な主張（p.1, p.2）

| 主張 | 値 | 出典 |
|---|---|---|
| 回答不能（不十分）な文脈下の誤答の削減（学習中、instruct 比） | 最大 35 pp | (p.1, p.2) |
| 同（vanilla finetuning 比） | 18-20 pp | (p.1, p.2) |
| EIF_cond の改善（学習中・instruct 比） | 0.1-0.4 | (p.1, p.2) |
| EIF_cond の改善（vanilla 比） | 0.33-0.38 | (p.1, p.2) |
| EIF_cond ≥ 0.55 の達成 | 6 データセット中 5 | (p.2) |
| Retriever Recall@1 の改善 | 2 pp（データセット横断） | (p.1, p.2) |
| 精度（model utility） | vanilla と同等 | (p.2, p.8) |
| 評価規模 | 5 つの QA ベンチマーク × 4 つの LLM（1B-32B） | (p.1) |

注: アブストラクトと Introduction で「35 pp」の比較対象表現が微妙に異なる。アブストラクトは「学習中に最大 35 pp」、Introduction は「instructed LLM に対して最大 35 pp、vanilla 比 18-20 pp」と書く（p.1, p.2）。また Introduction は「EIF_cond ≥ 0.55 が 5/6 データセット」と書くが、評価対象は 5 データセットと記されており（p.1, p.7）、「6」が何を指すかは本文から確認できなかった（推測: skip-reject 設定を別に数えている可能性があるが、記述無し）。

#### M/A の反応曲線: マスクサイズ x と回答確率・groundedness（Figure 2, p.7; Figure 9, p.19; Figure 10, p.20）

- HotpotQA 文単位マスキングで、Merlin 入力では回答確率と groundedness がマスクサイズ x とともに高く保たれ、Morgana 入力では早く下がる。3 モデル（Llama-3.2-1B / 3B、Qwen3-4B-Instruct-2507）の事前学習版と M/A 学習版を比較している（p.7, Figure 2）。図の個別数値は無い。
- 本文はこの傾向が全モデル・全データセットで一貫して見られるとし、Merlin が確率を最大化し Morgana が最小化する点として x = 0.6 を運用点に採る（p.7）。付録 C では、Merlin の曲線は x ≈ 0.6 付近にピークを持つほぼ単峰で x ∈ [0.4, 0.7] がプラトー、SQuAD / TriviaQA、Llama-3.2-1B / 3B、Qwen3-4B でも同じ形状とする（p.16）。

#### 回答不能の注釈なしでの abstention（SQuAD、Qwen2.5-32B、20 step、2,560 サンプル）（Figure 3, p.8）

TPR = 関連文脈があるときに回答する割合（正解とは限らない）、FPR = 文脈が欠けているのに回答する割合（hallucination）。本表は PDF ページ画像と pdftotext の両方で確認した。

| 設定 | TPR（回答） | FPR（幻覚） | FNR（見逃し） | TNR（棄権） | Acc |
|---|---|---|---|---|---|
| a) Util., no abstention（回答可能サンプルのみ・L_util のみ） | 100 | 97 | 0 | 3 | 87 |
| b) Util., full dataset（全データ・L_util のみ） | 96 | 8 | 4 | 92 | 82 |
| c) M/A, no abstention（回答可能サンプルのみ・M/A） | 98 | 10 | 2 | 90 | 82 |
| d) M/A, full dataset（全データ・M/A、λ_util = λ_Mo = λ_Me = 0.33） | 96 | 5 | 4 | 95 | 82 |

（p.8, Figure 3。TPR + FNR = 100、FPR + TNR = 100 を各列で確認済み。単位は%と推定されるが図に単位の明記は無い）

- (a) 回答可能サンプルのみで L_util で学習すると hallucination する（FPR 97）。ただし精度 87 が高いのは、決して棄権せず偶然当たる強制推測のアーティファクトかもしれないと論文は注記する（p.8）。
- (b) 従来の解決策は明示的な abstain サンプルを大きな割合（約 40%）混ぜることで、FPR 8 / TNR 92 となる（p.8）。
- (c) M/A は回答可能な入力のみで、(b) に匹敵する結果（FPR 10 / TNR 90、Acc 82）を達成する（p.8）。
- (d) 全データでの M/A はさらに最適化し、損失重みで TPR / FPR のトレードオフを精密に制御できる（FPR 5 / TNR 95）（p.8）。
- 本文は "Fig.3d,e" や "Fig.3(a)" と参照するが、図には a)-d) の 4 パネルしかない（e は存在しない）。論文内の参照の不整合である（p.8）。

#### 生成器学習の一般的傾向（Figure 4: p.9; Figure 5: p.9; Figure 7: p.18）

Figure 4 は 4 モデル（llama1b / llama3b / qwen4b / qwen32b）について、全データセット平均の Accuracy（マスク無し入力）、Cond. Completeness、Cond. Soundness、Cond. EIF を、学習前・M/A 学習後・ベースライン学習後の 3 段階、かつ「skip reject」（回答不能サンプルを除く設定）と「entire ds」（全データ）の 2 設定で棒グラフにする（p.9, Figure 4）。Figure 7 は同じ指標を SQuAD / HotpotQA / TriviaQA / 2WikiMultihop / MuSiQue 別に 4 モデルで示す（p.18, Figure 7。キャプションは「3 モデル・SQuAD / HotpotQA / TriviaQA」と書き、図の実体と食い違う）。Figure 8（p.19）は Figure 5 の再掲。個別の数値は図中に無い。読み取れる定性的傾向は次のとおり。

- **Utility 保持**: M/A 学習後の精度は instruct モデルから一貫して上がり、vanilla finetuning と同程度（p.8, p.23）。
- **Soundness の増加**: Morgana 入力下で Arthur は誤答を避けて棄権することを学び、ベースラインは非常に脆いまま。HotpotQA と 2WikiMultihopQA のように回答不能サンプルが無いデータセットでも棄権が生じる（p.8, p.23）。
- **Completeness の増加**: ベースラインは虚偽の手がかりを利用して completeness を高められるが、soundness を犠牲にする。論文はこれを soundness-completeness のトレードオフ（回答可能性を上げると hallucination リスクが上がり、soundness を強いると棄権が増える）と呼ぶ（p.8）。
- **Groundedness**: Merlin 入力で M/A モデルは baseline より高い groundedness を示す（Figure 5, p.8）。
- **EIF_cond**: M/A は EIF_cond ≈ 0.6 に達し、ベースラインは「target-focused」のままと記す（p.8）。回答不能ラベルの無い設定（skip reject）で特に差が大きい（Figure 5 キャプション, p.9）。Figure 5 の軸範囲は Cond. Completeness が 0.92-0.98 付近、groundedness が 0.70-0.80 付近、Cond. EIF の目盛が 0.2-0.6 であることが画像から確認できるが、各系列の値は読み取り不能（p.9）。

#### Retriever 学習（Figure 6, p.9; Figure 24, p.39）

- Figure 24（p.39）は HotpotQA・SQuAD・TriviaQA の 3 データセット別の MRR・Recall@1・Recall@3 曲線（個別値は図中に無い）。
- ベースライン（gold 正例と標準負例）と M/A（Merlin 正例・Morgana ハード負例を負例プールに置換）を比較すると、同じ元文書でも M/A retriever は MRR・Recall@1・Recall@3 のすべてで速く改善し、より高い値に達する（p.9, Figure 6）。アブストラクトは Recall@1 の 2 pp 改善を報告（p.1）。Figure 6 の軸範囲（MRR 約 0.88-0.94 等）は画像から読めるが、系列ごとの値は読み取れていない。
- 機構の説明: Morgana confounder は正解に酷似し重要な証拠を欠くハード負例として識別力を研ぎ、Merlin 文脈は「関連文書とは何か」の補完的な正例を与える（p.9）。Morgana 文書は他の負例よりクエリとのコサイン類似度が高い（Figure 26）。
- Figure 26（p.41）: M/A 学習は表現空間を再形成し、正解文書との類似度は高く保ったまま、負例・ハード負例・confounder との類似度をより強く一貫して下げる。文単位マスキングで成立し、HotpotQA と SQuAD にまたがって汎化する。
- Figure 25（p.40）: 事前学習 retriever（granite-embedding-small-english-r2）では、人工 confounder（除去・置換・文字化け文）がクエリへの類似度が高く、真の文脈（Baseline）に近い。ランダム負例（Negative Context）や SQuAD の同じ書籍からのハード負例より難しい。

#### 解釈可能性の事例（Figure 28-30, p.43-45）

- **Figure 28**（HotpotQA の選択肢版、Llama-3.2-1B-Instruct、文単位 ATMAN）: 学習前は 2 つの関連文のどちらも選べず、vanilla finetuning 後は 1 つだけ、M/A 学習後は 2 つとも選ぶ（青）（p.43）。
- **Figure 29**（SQuAD の選択肢版の回答不能問題、正解は Reject）: 学習前は Reject の確率を上げるが誤った理由による（Denmark、Iceland、Norway、Rollo という紛らわしい選択肢が青、つまり支持証拠として扱われる）。vanilla finetuning 後は Rollo がまだ Reject を支持する側に残り、他は中立になる。M/A 学習後は全ての confounder が Reject の確率を下げ、有効な証拠の不在に基づいて棄権する（p.44）。
- **Figure 30**（SQuAD、トークン単位 M/A）: M/A 学習後は Merlin が証拠スパンを分離し confounder を隠す（例 "fighting horsemen"）。学習前と vanilla 後の Merlin は誤誘導的な証拠をすべては消せず、学習前の Morgana は正しい証拠の抑制に失敗する（p.45）。

### Ablation・分析

- **x = 0.6 の運用点**（Figure 2 / 9）: 全モデル・全データセットで Merlin は回答確率を最大化し Morgana は最小化する点（p.7）。Merlin と Morgana の最適 x の間の水平方向の差は学習前・後とも約 0.2 以内（p.16）。
- **abstention 教師信号の欠如**（Figure 3）: 前述。M/A は回答可能サンプルのみで abstain サンプル約 40% を混ぜた標準学習に匹敵（FPR 10 vs 8、TNR 90 vs 92）（p.8）。
- **Skip reject 設定**（Figure 4, 5, 7）: 回答不能サンプルを除く設定をシミュレートし、vanilla finetuning の soundness は特に低い。プロンプトで Reject を指示していても、vanilla finetuning では信頼できる棄権挙動が学ばれない（p.23-24）。
- **トークン単位 vs 文単位マスキング**（Figure 21, 付録 H.4.3）: 学習ダイナミクスと最終的な精度・completeness・soundness はどちらも同様。文単位は探索空間が小さく証拠を含む／乱す文を狙いやすいため groundedness が高い（p.24）。
- **注意マスキング vs 文字列マスキング**（Figure 10, 22, 付録 H.4.4）: 注意ベース（ATMAN）と文字列置換（"..."）は学習ダイナミクスが同程度。注意マスキングは人工 [MASK] を挿入せず位置埋め込みを保つ（p.17, p.24）。Figure 10 は 2 データセットでの回答確率と groundedness の曲線（実線が top-k 注意マスキング、破線が top-k のトークン置換）（p.20）。
- **ATMAN マスクの忠実度**（付録 C, p.16-17）: 100 件のランダムサンプルで、全探索（exhaustive search）のマスクとの重なりを調べた。Merlin / Morgana の平均で、20% マスクでは SQuAD 99%・HotpotQA 97%、40% では 90%・93%、60% では 73%・74%。60% で重なりが下がるのは主要証拠を失ったためではなく、主要証拠がすでに特定された後は残りの無関係な文脈から選ぶエントロピーが増えるためと説明する。Merlin の最適化は最も高い圧縮率まで正解証拠を無傷で残し（Figure 2 の Merlin の高い groundedness が裏づけ）、Morgana は早期にそれをマスクする。したがって EIF は同程度に保たれ、ATMAN は最適プローバの高忠実度の代理だとする。
- **パリティ制約付き動的 x の議論**（付録 C, p.15-16）: 各サンプルで x_Me*、x_Mo* を別々に最適化すると、Eq.10 の単調性（EIF_x^h ≤ EIF_dyn^h ≤ EIF_dyn^exh、EIF_x^h ≤ EIF_x^exh ≤ EIF_dyn^exh）により下限は緩むが、注意点が 2 つある。(i) α はマスク族に不変でなく、Merlin / Morgana が予算を独立に選べば Morgana の strict-reject 最適は常に無マスク文脈 x_Mo = 1 に崩れ、α → ∞ となって Eq.2 が特徴内容でなくマスク量に相互情報量を帰属させ、証明書が無効になる。|x_Me − x_Mo| ≤ δ のパリティ制約で α は O(δ) 内に保たれ、δ = 0 は固定 x に一致する。(ii) 固定 x = 0.6 に対する動的 x の経験的な余地は小さそうで、利得はサンプル間のばらつき Var(x*) に比例し、計算量は候補予算数 K 倍になる。単一文書 QA では ATMAN-Merlin の精度曲線が x ≈ 0.6 でピークを持つ（Figure 3 と記述があるが、本文の Figure 3 は混同行列であり図番号の参照が不整合。Figure 9 に相当すると思われる、推測）。
  - 推奨 δ（p.16）: δ = 0（固定 x の ATMAN、α が最も締まる。本論文の運用点）。δ ∈ [0.05, 0.10]（α の余裕は小さく x ≈ 0.6 周りのサンプル間変動を捉える）。δ ∈ [0.10, 0.20]（Merlin / Morgana の最適値の広がり全体を覆い、パリティ制約付き動的 x の上限として推奨）。δ > 0.20（Morgana が無マスク領域に近づき、証明書として擁護できない）。
  - Merlin の x*: HotpotQA でほぼ単峰、ピーク x ≈ 0.6、プラトー x ∈ [0.4, 0.7]。Morgana の x*: 曲線は最も早く落ち、最強攻撃領域は x_Mo* ∈ [0.4, 0.7]、Merlin のピークよりやや大きい x に偏る（p.16）。
- **Retriever の ablation**（Figure 27, p.42, SQuAD）: 比較した設定は、(1) 基準の Sentence M/A（Merlin 2 + Morgana 2 の文脈で負例を置換。Morgana は soundness が 0 または Arthur が Morgana 入力に a_reject を予測した場合、Merlin は completeness が 1 の場合に適用）、(2) Sentence M/A w/ morgana only（置換した Morgana 文脈のみ、Merlin 無し）、(3) Sentence M/A w/ base generator（マスク生成にファインチューニングした M/A モデルでなく基礎モデルを使う）、(4) ベースライン。結論は、Merlin と Morgana の併用が、どちらか一方のみの設定とベースラインを一貫して上回る（p.42）。個別の値は図から読み取れていない。
- **ATMAN による attribution**（Figure 28-30）: 上記の解釈可能性の事例を参照。
- **計算コスト**（付録 H.4.5, p.24）: 文単位（既定）は 1 step あたりの総学習時間がベースライン SFT の約 3.5-4×（Llama-3.2-1B / 3B、Qwen3-4B）。内訳は L_util / L_Me / L_Mo の 3× と、自動マスク生成の 0.5-0.6× の上乗せ。トークン単位はマスク生成のオーバーヘッドがベースライン比 3.5-5×、総 step 時間は約 6.5-8.5× と大きい。文単位でも soundness と completeness の利得は同程度（Figure 21）で、レイテンシが大幅に低いため一般的な RAG の標準として推奨。長文脈（TriviaQA）でもプローバは効率的で、さらに大きな文書では段落単位や任意の意味チャンクで動かせ、ATMAN が単位数に線形のため階層的チャンク化で計算量を抑えられる。[[wiki/concepts/alignment|alignment]] 段階は全データセットで数百 step で収束し、一度きりの投資は推論コストに比べ小さいと述べる。現行の SOTA の幻覚軽減策は GPT-4 などの有償 API でデータを作るため桁違いに高価で教師モデルの能力に縛られる、とも主張する（根拠となる数値は示されていない）。
- **訓練曲線**（Figure 11-20, p.25-34。Figure 21-22 は p.35-36）: SQuAD（11, 12）、HotpotQA（13, 14）、TriviaQA（15, 16）、2WikiMultihop（17, 18）、MuSiQue（19, 20）の各データセット・モデルについて、M/A と baseline の精度・completeness・soundness・groundedness・reject 率・Merlin / Morgana / utility / total 損失成分を示す。ベースラインでは Merlin と Morgana の損失は最適化せず計算・描画のみ（λ_util = 1、λ_Me = λ_Mo = 0）。step 0 は更新前の最初のバッチの指標。太線は学習データ点の全体 8% の移動窓平均、細い影が実データ。個別の数値は本文に無い（p.25-36）。

### 制約・限界・失敗ケース

論文自身が述べる限界（p.14-15）:

- **情報源の品質に依存**: 入力文書に誤情報が含まれれば、モデルはそれを「証明」として扱い誤りを伝播させる。
- **保守的すぎるリスク**: 直接の引用を見つけられないために有用な質問に答えなくなる可能性がある。
- **計算コスト・エネルギー消費**: 標準学習より証明検証プロセスが増やす（付録 H.4.5。文単位で約 3.5-4× の step 時間、トークン単位で約 6.5-8.5×）。
- データプライバシーや学習バイアスの問題には直接対処しない。

本稿の読解で気づいた制約（論文の記述に基づくもの）:

- 評価指標の多くは文字列一致（exact match）と gold 答えの文字列の重なりに依拠する。groundedness は TriviaQA で文字列の重なりによる近似（p.22）。
- 本文は retriever 実験で、Merlin / Morgana の生成に収束した M/A 生成器を使うと書く（p.7）。つまり retriever の改善は生成器学習の完了に依存する。
- 相互情報量の下限は κ ≈ 1、α ≈ 1、B ≈ 1 の仮定のもとで導かれており（p.15）、これらは形式的に検証されず論拠の説明（議論）に留まる。
- 論文自身が示す α の議論（p.16）は、Morgana と Merlin の予算を独立にすると証明書が無効になる、という脆弱性を認めたもの。運用点は δ = 0 に限る。
- 学習は LoRA（rank 8）で最大 200 step、1 epoch という小規模設定。全モデルは instruct モデルで、事前学習モデルからの適用や RL との比較は無い（p.7）。
- 比較対象が vanilla finetuning と学習前のモデルに限られ、他の abstention 手法（不確実性推定、RLKF など p.2 で言及される関連手法）との直接比較は本文に無い。
- 結果は図のみで、シード数・信頼区間・有意差検定の記載は確認できなかった。
- 学術引用の観点: 本文の "5/6 datasets" の「6」、"Fig.3d,e"、付録 C の "Figure 3" 参照、Figure 7 キャプションと図の実体の不一致（3 モデル・3 データセットと書くが図は 4 モデル・5 データセット）など、論文内の整合性に不備がある（p.2, p.8, p.16）。
- コードは未公開（"We will release our code upon publication"）（p.2）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 誤答の削減（不十分な文脈下） | 最大 35 pp | 学習中（instruct 比） | (p.1, p.2) |
| 誤答の削減（vanilla 比） | 18-20 pp | 不十分な文脈下 | (p.1, p.2) |
| EIF_cond 改善（学習中） | 0.1-0.4 | instruct 比 | (p.1, p.2) |
| EIF_cond 改善（vanilla 比） | 0.33-0.38 | | (p.1, p.2) |
| EIF_cond ≥ 0.55 | 5/6 データセット | Introduction の記述 | (p.2) |
| EIF_cond（M/A） | ≈ 0.6 | 全モデル・全データセット平均、学習曲線 | (p.8, Figure 5) |
| Retriever Recall@1 | +2 pp | データセット横断、M/A vs ベースライン | (p.1, p.2) |
| SQuAD・Qwen2.5-32B・FPR（util, 回答可能のみ） | 97 | 20 step、2,560 サンプル | (p.8, Figure 3a) |
| 同・FPR（util, 全データ） | 8 | abstain サンプル約 40% を含む | (p.8, Figure 3b) |
| 同・FPR（M/A, 回答可能のみ） | 10 | | (p.8, Figure 3c) |
| 同・FPR（M/A, 全データ） | 5 | λ_util = λ_Mo = λ_Me = 0.33 | (p.8, Figure 3d) |
| 同・Acc（a / b / c / d） | 87 / 82 / 82 / 82 | | (p.8, Figure 3) |
| ATMAN マスクの全探索との重なり（SQuAD / HotpotQA） | 20%: 99 / 97、40%: 90 / 93、60%: 73 / 74（%） | 100 件のランダムサンプル、Merlin・Morgana 平均 | (p.16-17) |
| 学習時間 / step（文単位） | ベースライン SFT の約 3.5-4× | Llama-3.2-1B / 3B、Qwen3-4B | (p.24) |
| 学習時間 / step（トークン単位） | 約 6.5-8.5× | マスク生成のオーバーヘッドは 3.5-5× | (p.24) |
| 損失重み | λ_Me 0.65、λ_Mo 0.10、λ_util 0.25 | 小規模スイープで選択 | (p.7) |
| LoRA | rank 8、α = 16、dropout 0 | 生成器、最大 200 step、LR 10⁻³ | (p.7) |
| EIF の例示値 | 0.52 | completeness / soundness 90%、coverage 90%（本文の仮想例） | (p.5) |

## 未収録数値と理由

check_coverage.py の未収録候補は 6 件で、いずれも節番号・図番号の範囲表記（5.1、4.1、7.20、5.3、11.12、4.711 は "§5.1"、"[4.1]"、"Figs. 7-20"、"5.3 節"、"Figs.11-12"、"Figures 4,7,11-20" の OCR 崩れ）で、数値ではない。そのほか次を意図的に収録していない。

- 参考文献 [1]-[42] の年号・ページ番号・巻号・DOI・URL 中の数字: 研究内容ではない書誌情報。
- ライセンス URL・モデル URL・arXiv ID 中の数字（p.21-22）: 識別子であり研究結果ではない。
- Figure 2, 4, 5, 6, 7, 9-22 の軸目盛・グラフ内の個別バー・折れ線の値: 図中にデータラベルが無く、本文にも値が無いため確定できない。軸範囲の目安のみ本文中に記した。
- Figure 24-27 の個別の値（Recall@k、MRR、コサイン類似度）: 同上。
- Figure 28-30 の attribution の確率値（baseline prob、mean Δ、min / max）: 図が画像（OCR 対象外）で、事例の定性的な記述のみ収録した。数値は（p.43-45）の画像内にあるが、事例（1 サンプル）の値であり主結果ではないため転記していない。
- 定理・式中の係数・添字（Eq.1-11）: 式の構造は手法節に記載した。
- Algorithm 1-3 の行番号: 研究結果ではない。
- 付録目次のページ番号（p.14）: 研究内容ではない。
- Figure 11-22 の「8%」移動窓: 収録済み（訓練曲線の項）。

## What it changes in the wiki

- **ハルシネーション・棄権（abstain）の学習手法**として、人手の回答不能ラベル・選好ペアなしで棄権を学ばせる枠組みの新事例になる。アライメント（faithfulness / groundedness）の観点で、敵対的な文脈生成を自己教師信号とする点が新しい（Curator の重点: アライメント・学習手法）。
- **相互情報量下限に基づく評価指標**（EIF / EIF_cond）が、LLM-as-a-judge に依らない groundedness 監査指標として加わる。concepts の候補は「Merlin-Arthur プロトコル」「Explained Information Fraction」「RAG のハルシネーション緩和・棄権学習」「ATMAN（注意操作による XAI）」。
- **Ablation 観点**: 損失重み（λ_Me 0.65 / λ_Mo 0.10 / λ_util 0.25）、マスク比 x = 0.6、文単位 vs トークン単位、注意マスク vs 文字列マスク、retriever の Merlin のみ / Morgana のみ / 基礎モデル生成の比較が、条件付きでまとまっている。
- **retriever のハード負例生成**: 生成器由来の Merlin / Morgana 文脈を retriever 学習に戻すループは、RAG 全体学習の事例として参照価値がある。
- Kolibri 技術報告 [[wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]] は本論文を引用し、M/A を RL 環境（報酬は Merlin・完全文脈で正答、Morgana 文脈で棄権）として実装している。本論文は M/A 学習の原典にあたり、[[wiki/concepts/llm-hallucination]] の「Kolibri の Merlin-Arthur 環境」節の出典として参照できる。ただし本論文本文は SFT（LoRA）での M/A 学習であり、RL 化は Kolibri 側の拡張である。Kolibri-1.1 という版名は未確認。
- 中華系モデルの観点: 評価対象に Qwen3-4B-Instruct-2507、Qwen2.5-32B-Instruct が含まれる（p.7, p.21）。ただし新モデル情報ではなく、ベースとして使われているのみ。
- VLM 学習の知見は本論文に無い（該当なし。テキスト RAG のみ）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]] — 本論文を引用し M/A を幻覚低減の RL 環境として採用する技術報告
- [[wiki/concepts/retrieval-augmented-generation]] — 本論文の対象。生成器と retriever の両方を M/A で学習する
- [[wiki/concepts/llm-hallucination]] — 「Reject 以外の、文脈の証拠に支持されない回答」と定義して扱う
- [[wiki/concepts/over-refusal]] — 論文が認める限界（保守的すぎて有用な質問にも答えない）と接続
- [[wiki/concepts/model-explainability]] — ATMAN を学習信号に使う点が診断中心の既存 XAI と異なる
- [[wiki/concepts/llm-as-a-judge]] — EIF は LLM-as-a-judge に依らない groundedness 指標として提案される
- [[wiki/concepts/supervised-fine-tuning]] — 比較対象の vanilla finetuning
- [[wiki/concepts/lora]] — 生成器の学習は LoRA（rank 8）
- [[wiki/concepts/contrastive-learning]] — retriever の InfoNCE 学習に Merlin / Morgana 文脈を投入
- [[wiki/concepts/alignment]]

> Full text: [[raw/papers/Bounding_Hallucinations_Merlin_Arthur_Protocols_for_Mutual_Information_Bounds_in_Language_Models]]
