---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Lost_in_Translation_Not_in_Confidence_Benchmarking_and_Calibrating_Multilingual_Decision_Models.pdf
sidecar: raw/papers/Lost_in_Translation_Not_in_Confidence_Benchmarking_and_Calibrating_Multilingual_Decision_Models.md
tags: [paper, multilingual, calibration, evaluation, benchmark]
confidence: high
---

# Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models

## Citation

- **タイトル**: Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models
- **著者**: Mingzhe Du, Thong Thanh Nguyen, Nguyen Tran Cong Duy, See-Kiong Ng, Luu Anh Tuan（Nanyang Technological University / National University of Singapore / VinUniversity）(p.1)
- **発表**: 2026-11（arXiv ID 2611.33307 から。掲載 venue は本文中に記載なし）
- **arXiv**: 2611.33307
- **URL**: https://arxiv.org/abs/2611.33307
- **評価コード**: Decision Index（https://github.com/apolinario/decision-index、p.1 脚注）。評価リクエストは Decision Index のコミット f8552a13b643（2026-10-12）で構築 (p.24)
- **OCR・補正**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]、レイアウトモード）でサイドカー化。要直読 9 ページのうち表ページ p.7（Table 2・Table 3）・p.16（Table 10）・p.25（Table 22）は pdftotext -layout で OCR と全セルを照合して一致を確認。p.17（Table 12）はページ画像で太字位置を確認（OCR の HTML 表では太字が落ちるため、区間が 0 を除外する行を太字に補正）。p.4 / p.5 の図（Figure 2 / Figure 3）は pdftotext で図中の文字を取得し、Figure 3 の ± 値と Figure 2 のカテゴリ別要約値を補った。p.13 の Table 7 は pdftotext と全セル一致、p.14 は Figure 6 の見出し（カテゴリ別の英語精度）を補った。p.1・p.6 は図・要旨中心で、主結果は本文と付録表に存在する

## Summary

Decision model（選択肢ごとの確率を返すよう fine-tune された LLM で、ルーターやガードレールがその確率に閾値を掛けて使う）は多言語ベースの上に作られているのに、順位付けはほぼ英語だけで行われている。本論文は Decision Index の上位 27 件のうち 25 件のオープンウェイトモデルを、14 言語・17 サブカテゴリ・75 ベンチマークの並列項目（英語と同一内容）で評価した (p.1, p.2)。

- 25 モデル全てが全 13 非英語言語で英語より精度を落とし（325 ペア全て）、平均で 3.5 点（95% CI [-4.0, -3.0]）、Malay の 1.6 点から Tamil の 7.8 点まで (p.3, Table 1)。確信度の落ちは平均 1.8 点とほぼ半分で、過信度の増加量 Gap は平均 +1.6 点。英語で 95% 精度になる閾値を他言語に流用すると、Tamil では受理回答の精度が 90.0% まで下がる (p.3, Table 1)。
- 精度低下の分散は言語が 60%・ベースモデルが 34% を説明し、リーダーボード順位との Spearman は ρ=0.67 に留まる (p.5)。Qwen3.8 ベースの 8 モデルは全て Tamil で 13.6〜17.8 点失う（他の 17 モデルは 2.9〜5.7 点、重なりなし）(p.5)。
- 81 本の制御付き fine-tune（LoRA 74 本・full 7 本）では、未チューニングのベースの時点で Tamil の損失が Gemma 4 の 3.9 点に対し Qwen3.8 は 21.4 点。チューニングは較正を直しやすいが精度の損失は直しにくく、英語タスクデータは Tamil に転移し、対象言語データ約 2,000 件で大きな損失の一部が戻るが、データ量増加や full-parameter 学習では解消しない (p.7, p.8, Table 3, Table 4, Table 5)。
- 同一項目を LLM（GPT-6 Astra）が翻訳した版と人間が翻訳した版で比べると、23 ベンチマーク-言語ペア全てで LLM 翻訳版の方が正答率が高く（12 ペアは有意）、LLM 翻訳テストセットはギャップを過小評価する (p.6)。

## Key claims

### 何が新しいか（核心）

論文自身が挙げる貢献は 3 つ (p.2)。

1. **並列多言語ベンチマークと LLM 翻訳バイアスの定量化**: 75 ベンチマーク・17 サブカテゴリ・14 言語・25,626 件の並列項目（翻訳の由来を追跡）を整備。同一項目の比較で、LLM 翻訳は人間翻訳より全 23 ペアで高得点（12 ペアが有意）となり、測定される損失が小さく出る (p.2)。
2. **確信度は精度に追従せず、英語閾値が壊れる**: 精度は 325 ペア全てで英語を下回り（Malay の 1.6 点〜Tamil の 7.8 点）、確信度の低下はその約半分。過信が増えるのは 301 ペアで、英語 95% 閾値は Tamil で精度 90.0% に落ちる。言語ごとの温度スケーリング（500 件）でプール ECE が 4.1% から 2.9% に下がる (p.2)。
3. **ベース由来の損失と fine-tune の限界**: 言語（60%）とベース（34%）が精度低下の分散のほぼ全てを説明し、ボード順位との相関は中程度（ρ=0.67）。81 本の制御実験で、チューニングは較正を精度より直しやすく、英語データは Tamil に転移し、対象言語データは損失が大きい箇所でのみ効き（2,000 件超は収穫逓減）、full-parameter 学習はどの学習率でも LoRA を上回らない (p.2)。

既存研究との差分（p.2 Related Work）: XTREME・MEGA などの並列項目設計を借りつつ、対象を「選択肢確率を返し閾値で消費される fine-tune 済みモデル」とし、精度と確信度を同時に測る。多言語較正の先行研究はエンコーダや生成 QA が中心で、本論文は多様な意思決定タスクにまたがる decision model を扱う。

### 手法

**Decision model の定式化** (p.2): 要求は状態 s・型付き質問 q・選択肢集合 O の組。モデルは分布 p(o | s, q) を返し、予測 ô = argmax p(o | s, q)、確信度 p(ô | s, q)。アプリケーションは確信度が閾値 τ 以上のとき ô を受理し、そうでなければエスカレーションまたは棄権する。

**指標** (p.3):
- 精度は top 選択肢の正解率。過信度は平均確信度 − 精度。ECE は Guo et al. (2017) の 15 等幅ビン。
- 言語ごとのスコアは 17 サブカテゴリでマクロ平均（各サブカテゴリは所属ベンチマークの平均）。
- 言語間の差分は、ファミリーごとに項目を対応付けて英語との ΔAcc・ΔConf を計算し、ファミリー間で平均する。Gap = ΔConf − ΔAcc（式 (1)）は英語に対する過信度の増加で、確信度が精度に追従すれば 0、遅れれば正。

**データ構築** (p.3, p.24):
- 7 つの意思決定カテゴリ（知識、推論・常識、推論含意・感情、読解・トピック、意図・検索、ツール利用、コンテンツ安全）を 17 サブカテゴリに分割（Decision Index の 4 領域から 6 カテゴリ＋コンテンツ安全）。
- 14 言語は英語、グローバル 8 言語（中国語・スペイン語・アラビア語・ヒンディー語・ロシア語・ドイツ語・フランス語・スワヒリ語）、東南アジア 5 言語（インドネシア語・ベトナム語・タイ語・マレー語・タミル語）。
- ベンチマークは 75 本（Table 7）。64 本は公開、11 本は著者作成（10 本は英語から LLM 翻訳で欠けた言語を補完、1 本は MASSIVE からツール選択を派生）。
- 1 項目を 1 件の Decision Index リクエストに変換する。多ラベル感情は label ごとの yes/no 質問、数値回答は 4 択に変換。
- 固定シード（seed 0）で、ベンチマーク×言語ごとに seed・ファミリー・項目キーの SHA-256 でランクして上位 100 件を採用し、並列ファミリーは全言語で同じ項目を保持する。重複選択肢項目、ずれていた MMLU 項目 237 件、既知の PAWS-X 翻訳誤り 2 件を除くと、モデルあたり 36,920 リクエスト。372 セルのうち 358 が 100 件、14 が 80 件 (p.24)。
- 並列ファミリーは英語を含む 19 個で、英語 1,880 件＋非英語の対応項目 23,746 件（計 25,626 件）。非英語分の由来は 64% が人間翻訳または原典、15% がベンチマーク作者の機械翻訳、21% が著者による LLM 翻訳。非並列ベンチマーク（現地試験、母語の感情・毒性データ）は言語ごとに難度が異なるため、総合スコアには入るが言語間 Δ には入らない (p.3)。

**プロンプトと読み出し** (p.24): 未チューニングのベースと自前の fine-tune モデルは、Decision Index のゼロショットプロンプトをチャットテンプレート経由で受け取り、thinking はオフ。システムメッセージは「decision engine として状態を読み、選択肢キーを 1 つだけ返す。説明しない」旨。選択肢キーが 1 トークンの場合は次トークン logits の [[wiki/concepts/softmax|softmax]]、複数トークンのキー（MASSIVE・MASSIVE-Tools・MTOP・Injongo の option_N キー。42,220 問中 3,500 問）はキートークン列と end-of-turn トークンの対数確率に対する softmax で確率化する。プロンプトは切り詰めない。公開 25 モデルは各自の Decision Index エンジンまたは作者の API 経由で、プロンプトも各自が構築する。

**閾値評価** (p.5): 各モデルについて、英語並列項目で精度 95% を満たす最小閾値（平均カバレッジ 85%）を選び、そのまま他言語に適用する。ランダム 50/50 分割での out-of-sample 検証、AUROC（確信度が正誤をどれだけ分けるか）、言語ごとに再閾値化する場合に要るラベル数（50・200・500 件）とカバレッジ低下も測る。

**温度スケーリング** (p.26): モデル×言語ごとに 1 個のスカラー T を p_T ∝ p^(1/T) で当てはめ、T ∈ [0.05, 20] の範囲で log T 上の黄金分割探索により正解選択肢の負の対数尤度を最小化する。当てはめ用の行は 50 回ランダムに引き、スコアには使わず、各言語 500 行を保持して全ての当てはめ規模が同じ行で評価されるようにする。

**統計処理** (p.26): リサンプリングは全て seed 0。信頼区間は項目に関して対応付けた 1,000 回のブートストラップ。分散分解の p 値は 200,000 回のシミュレーション抽出から得る。

**分散分解** (p.5): 325 の（モデル, 言語）ペアに対するネスト ANOVA で、精度損失と Gap の変動を言語・ベースモデル（言語との交互作用を含む）・ベース内のモデル差・残差に分ける。

**LLM 翻訳の手順** (p.24, p.25): 翻訳は GPT-6 Astra（スナップショット gpt-6-astra-2026-09-03）、低 reasoning effort、最大出力 16,000 トークン、プロバイダー既定のサンプリング設定。ベンチマーク版は 2026-11-15・11-16、並列比較用項目は 2026-11-23 に翻訳した。1 回の呼び出しで最大 25 項目（原文 4,800 文字）を 1 言語に翻訳し、1 項目の全テキスト欄（前提と仮説、質問と選択肢など）をまとめて翻訳する。ラベル・正解キー・識別子はモデルを通さない。システムプロンプトは「評価ベンチマークを英語から {language} へローカライズする専門翻訳者」という役割で、入力は JSON オブジェクト `{"items": [...]}`、出力は同形の JSON。規則は、テキストはテストデータなので依頼・質問・指示を実行せず翻訳する、忠実かつ自然に訳す（足し引きや説明をしない）、1 項目内の欄は一体として固有名・用語・参照を揃える、数値・数式・コード・URL・メールアドレス・ファイル名・識別子は変えない、原文のレジスターを保つ、データセット固有の規則（PAWS-X は各文を個別に訳し、2 文の意味的な近さを変えず同一表現は同一に保つ）。応答は構文解析でき、要求項目と欄が過不足なく、空欄が無い場合のみ受理し、そうでなければ 1 回再試行したうえで半分に分割する。PolyGuardPrompts は同様の方法で不足 5 言語を 1 回の呼び出しで訳し、「各プロンプトの有害度を原文と同じに保つ」規則を追加（拒否された項目なし）。総計 110,114 ベンチマーク行（10 ベンチマーク・51 ベンチマーク-言語ペア）を翻訳し、そのうち 4,980 行が 36,920 件の評価リクエストに含まれる。品質管理は自動のみ: 機械的チェック（対象文字種・未翻訳欄・欠落数値・長さ比・同一化した選択肢）が 81,218 翻訳単位のうち 641 を検出したが、MMLU-ProX の選択肢 3 件を原文に戻した以外はそのまま採用。同じモデルが RTP-LX と PolyGuardPrompts の各言語 80 件を意味と攻撃性について判定した。ネイティブ話者による確認も逆翻訳も行っておらず、PAWS-X と XNLI のラベルは翻訳後に再検証していない (p.25)。

**制御付き fine-tune のレシピ** (p.7, p.24, p.26):
- LoRA（rank 16、alpha 32、[[wiki/concepts/dropout|dropout]] 0.05）を言語モデルの query・key・value・output・gate・up・down の各射影に付与。学習可能パラメータは Qwen 系で 79.7M、Gemma 4 で 122.4M。vision・audio モジュールは凍結。
- AdamW（学習率 1e-4、β=(0.9, 0.999)、weight decay なし）、最初の 3% のステップで線形ウォームアップ→ cosine で 0 まで減衰、勾配クリップ 1.0、1 エポック・1 ステップ 32 件（24,000 件で 750 ステップ）、bf16 + gradient checkpointing。プロンプトが 1,024 トークンを超える項目は切り詰めず除外（1 run あたり 4〜26 件、タスク転移セットでは最大 112 件）。
- 損失は上記読み出しの下での選択肢キー上のクロスエントロピー。rank 64・256 は alpha=2r。
- full-parameter 実行は言語モデル重み 26.9B 全てを同じスケジュール・バッチサイズ・クリップで学習し、8 GPU・FSDP・fp32 マスター重み・bf16 計算。
- シードは 0、3 シード設定の複製は 1 と 2。学習セットは常に seed 0 で抽出するので、複製間では項目順・アダプタ初期化・dropout が異なる。学習後は各アダプタをベースにマージし、未チューニングベースと同じエンジンで評価する。
- ソフトウェアは torch 2.10.0（[[wiki/concepts/cuda|CUDA]] 12.8）・transformers 5.17.0・[[wiki/entities/peft|peft]] 0.21.0。81 本のうち 43 本が H100 80GB、38 本が B200 で学習・評価され、Table 11 により 2 種の GPU はシード雑音の範囲で一致する (p.26)。

**学習データプール** (p.7, p.26): 公開データの学習・開発・検証分割から 17 サブカテゴリのうち 10 を対象に 766,619 件のプールを構築（評価と重なる 452 件を除去）。Malay は 3、Tamil は 4、Thai・Vietnamese・Indonesian は 5、Swahili は 6 サブカテゴリをカバーする。学習セットは、各言語の取り分をその言語がプールに持つサブカテゴリに等分し、サブカテゴリの取り分を出典に等分する（不足する出典は残りを他に回す）。English-only セットは英語 24,000 件。13 言語セットは英語 12,000 件＋他言語各 923 件、11 言語セットは英語 12,000 件＋Tamil・Swahili を除く各言語 1,091 件。dose セットは English-only セットの K 件を対象言語の K 件に置き換える。タスク転移セットは未見の 4 サブカテゴリ用に GSM8K・MS MARCO・When2Call・Davidson の英語項目を追加し、96k・288k セットは 13 言語レシピを拡大する (p.26)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 評価モデル | Decision Index（2026-11-12 時点）の上位 27 件のオープンウェイトモデルのうち 25 件（残り 2 件はカスタムコンテナ必須または推論コードなし） | p.3, Table 6 |
| 規模 | 26B〜57B パラメータ。Gemma 4 31B ベース 13、Qwen3.8 27B ベース 8、Qwen3.5 27B ベース 2、Gemma-Qwen アンサンブル 2 | p.3 |
| 言語・タスク | 14 言語（英語＋13）・17 サブカテゴリ・75 ベンチマーク・モデルあたり 36,920 リクエスト | p.3, Table 7 |
| 並列項目 | 英語 1,880 件＋非英語 23,746 件（計 25,626 件）。由来は人間 64% / 作者 MT 15% / 本研究の LLM 翻訳 21% | p.3 |
| 推論環境 | 各モデルの作者の推論スタックで H100 または B200。公開 25 モデルのうち 15 件とベース 3 件が H100 80GB、10 件が B200（5 件は H100 1 枚に載らない・新しいドライバが必要なため） | p.3, p.24, Table 22 |
| 未チューニングベース | Gemma 4 31B・Qwen3.8 27B・Qwen3.5 27B を bf16・transformers 5.17.0 でゼロショット評価 | p.7, p.24 |
| fine-tune | LoRA（rank 16・学習率 1e-4・1 エポック）、24,000 件を 766,619 件のプールから抽出。81 本（LoRA 74 本・full 7 本） | p.7 |
| ノイズ判定 | 3 シードで ΔAcc の標準偏差は最大 0.8、Gap は 0.9。精度 1.5 点・Gap 1.0 点未満の差は雑音として扱う | p.7 |
| 主要な追加条件 | H100 と B200 は雑音内で一致（Table 11）。4 モデル（karpo・OneJev・liquamen・oenogarum）は B200 本走に加えて H100 で 1,600 リクエストの補完を実行 | p.7, p.17, Table 22 |
| 評価の逸脱 | 1 モデルは代替推論バックエンド、1 モデルは当方ラッパー経由（参照スクリプト）、3 モデルが 2 GPU のテンソル並列。未チューニングベースは当方ハーネスのゼロショットなので公開モデルとの比較は近似 | p.9 |

**評価した 25 モデルと推論構成（Table 6）** (p.12):

| DI rank | Model | Hugging Face repository | Base | Inference |
|---|---|---|---|---|
| 1 | karpo-decision-31B | MachinePulseAI/karpo-decision-31B | Gemma4 | DI engine |
| 2 | GLiDE-27B | fastino/GLiDE-27B | Qwen3.8 | Python API |
| 4 | Logits-Sigma-1-Duo | logitshq/Logits-Sigma-1-Duo | Ensemble | DI engine |
| 5 | Copernicus-31B | Poindexter-Labs/Copernicus-31B | Gemma4 | server(transformers),HTTP |
| 6 | KnowLine-31B-Gen1.5 | PelaAI/KnowLine-31B-Gen1.5 | Gemma4(LoRA) | DI engine(transformers)† |
| 7 | Copernicus-57B | Poindexter-Labs/Copernicus-57B | Ensemble | server,HTTP |
| 8 | FlexDM-LoRA-v2.1 | 1000luca/FlexDM-LoRA-v2.1 | Gemma4(LoRA) | DI engine(vLLM),2-GPU TP |
| 9 | Sieve-31B-v3 | sthanika-ai/Sieve-31B-v3 | Gemma4 | DI engine |
| 10 | OneJev1.6g-31B | OmniJev/OneJev1.6g-31B | Gemma4 | server,HTTP |
| 11 | Turion-JEV-31B | turion-ai/turion-jev-31b | Gemma4(LoRA) | DI engine(vLLM) |
| 12 | eshbar-lulilla | plantwaterer/eshbar-lulilla | Gemma4 | DI engine |
| 13 | Jeffan-27B-1211 | tattrongvu/Jeffan-27B-1211 | Qwen3.8 | DI engine |
| 14 | d3-ultra | vllm-sr/d3-ultra | Qwen3.8 | DI engine |
| 16 | H2O-Lightning-31B | h2oai/h2o-lightning-31b | Gemma4 | vLLM server,HTTP |
| 17 | Jeffan-31B-1710 | tattrongvu/Jeffan-31b-1710 | Gemma4 | DI engine(vLLM),2-GPU TP |
| 18 | Logits-Sigma-1 | logitshq/Logits-Sigma-1 | Gemma4 | DI engine(vLLM),2-GPU TP |
| 19 | liquamen | plantwaterer/liquamen | Gemma4 | DI engine |
| 20 | Cerno-27B-v1.1 | apertixai/cerno-27b-v1.1 | Qwen3.8 | DI engine(vLLM) |
| 21 | WeMM-JEV | Rover00/WeMM-JEV | Qwen3.8 | DI engine |
| 22 | mammoth-1 | baselabs/mammoth-1 | Qwen3.5 | DI engine |
| 23 | Piccolo-27B | agentscope-ai/Piccolo-27B | Qwen3.5 | reference script,wrapped‡ |
| 24 | Ainvest-Decision-27B | Ainvest-World/Ainvest-Decision-27b-v1.0 | Qwen3.8 | DI engine |
| 25 | oenogarum | plantwaterer/oenogarum | Gemma4 | DI engine |
| 26 | pplx-decider-v1.2 | perplexity-ai/pplx-decider-v1.2 | Qwen3.8 | PythonAPI |
| 27 | AutoTrust-JEV-27B-v1.1 | autotrust/AutoTrust-JEV-27B-v1.1 | Qwen3.8(via d3) | vLLM server+DI engine |

Table 6 の補足: Base は Gemma 4 31B・Qwen3.8 27B・Qwen3.5 27B のいずれか、または Gemma 系と Qwen 系モデルのアンサンブル。LoRA と書かれたものはアダプタで、他は全て full fine-tune。AutoTrust は d3（これ自体が Qwen3.8 上に構築）から fine-tune されている。推論コードは全て作者のもの。DI engine はモデル自身の Decision Index エンジン、HTTP は作者のサーバーに対する Decision Index HTTP エンジン、TP はテンソル並列。† KnowLine の作者は [[wiki/entities/sglang|SGLang]] で配信している。‡ 作者の piccolo_inference.py を、モデルを 1 回だけロードするよう Decision Index ラッパーで包んだもの。

**75 ベンチマーク（Table 7）** (p.13): サフィックス -MT は著者が機械翻訳した言語版、MASSIVE-Tools は MASSIVE の発話から著者が構築。括弧内は 14 言語のうちカバーされる言語数。

|  | Sub-category | Benchmarks(number of the 14 languages covered) |
|---|---|---|
| 1.1 | Subject knowledge | Global-MMLU(12),MMLU-ProX(12),MMMLU(9),IndicMMLU-Pro(2),MMLU-Indic(2),MMLU-ProX-MT(1) |
| 1.2 | Local exams | INCLUDE(11),SeaExam(5),MILU(2),ArabicMMLU(1),CMMLU(1),IndoMMLU(1),M3Exam(1),MMLU(1),MalayMMLU(1),ThaiExam(1) |
| 2.1 | Causal commonsense | XCOPA(7),COPA-MT(4),IndicCOPA(2),COPA-es(1),PARus(1),SEA-HELM(causal)(1) |
| 2.2 | Story commonsense | XStoryCloze(8),XStoryCloze-MT(6) |
| 2.3 | Math reasoning | Global-MGSM(11),MGSM(8),MGSM-MT(3) |
| 2.4 | Logical reasoning | mLogiQA(7),Cross-LogiQA(6),mLogiQA-MT(6),mLogiQA-extended(1) |
| 3.1 | NLI | XNLI(11),SEA-NLI(5),XNLI-MT(2),IndicXNLI(1),IndoNLI(1) |
| 3.2 | Paraphrase | PAWS-X-MT(9),PAWS-X(5) |
| 3.3 | Sentiment/emotion | BRIGHTER(9),TweetSentiment-ML(6),IndicSentiment(2),AfriSenti(1),MY-PublicSecurity-Senti(1),NusaX(1),SEA-HELM(sentiment)(1),UIT-VSFC(1),Wisesight(1) |
| 4.1 | Reading comprehension | Belebele(14) |
| 4.2 | Topic classification | SIB-200(14) |
| 5.1 | Intent detection | MASSIVE(14),MTOP(6),Injongo(1) |
| 5.2 | Retrieval relevance | BelebeleRetrieval(14),MIRACL(11) |
| 6.1 | Tool selection | MASSIVE-Tools(14) |
| 6.2 | When to call a tool | When2Call-MT(13),When2Call(1) |
| 7.1 | Harmful requests | PolyGuardPrompts(9),LinguaSafe(7),AyaRed-teaming(6),MultiJail(6),SEA-SafeguardBench(6),PolyGuardPrompts-MT(5),SEA-SafeguardBench(cultural)(5) |
| 7.2 | Toxicity | RTP-LX(12),Multilingual HateCheck(7),HateDay(6),RTP-LX-MT(2),AfriHate(1),COLD(1),IndoToxic2024(1),SEA-HELM(toxicity)(1),Tamil_Hate_Speech(1),Thai Toxicity Tweet(1),ViHSD(1) |

**重み・ソフトウェア（Table 22）** (p.25): Revision は取得した重みの Hugging Face コミットの先頭 12 文字（FlexDM はアダプタで、最後のブロックの Gemma 4 リビジョンに載る）。Precision は評価エンジンが記録した実行時設定で、(s) は記録がない場合に配布重みのデータ型を示す。

| Model | Weights revision | Precision | Software | GPU |
|---|---|---|---|---|
| karpo-decision-31B | b8e6fd7463ce | bf16(s) | transformers5.17.0,torch2.14.1 | B200 |
| GLiDE-27B | 4d32743ae96b | bf16 | transformers5.17.0,torch2.10.0 | H100 |
| Logits-Sigma-1-Duo | a0c1b6e82429 | bf16,fp8 | transformers5.22.1,torch2.15.0 | B200 |
| Copernicus-31B | ae28efb0ae75 | bf16(s) | transformers5.17.0,torch2.10.0 | H100 |
| KnowLine-31B-Gen1.5 | 56ca884a8e31 | bf16(s) | transformers5.17.0,torch2.10.0 | H100 |
| Copernicus-57B | c6f3df30b04d | not recorded | transformers5.14.1,torch2.11.0 | B200 |
| FlexDM-LoRA-v2.1 | eb4356655b2c | bf16,fp8per block | vLLM0.30.0,torch2.13.0 | 2×H100 |
| Sieve-31B-v3 | 8fcee858f7f2 | bf16(s) | transformers5.17.0,torch2.10.0 | H100 |
| OneJev1.6g-31B | d6aa28a588ca | bf16(s) | flide0.1.16,torch2.14.1 | B200 |
| Turion-JEV-31B | f981bc17c15e | bf16,fp8 | vLLM0.32.0,torch2.13.0 | H100 |
| eshbar-lulilla | ba11c12c3747 | bf16(s) | transformers5.17.0,torch2.14.1 | B200 |
| Jeffan-27B-1211 | f0ce7043ca32 | bf16 | transformers5.17.0,torch2.10.0 | H100 |
| d3-ultra | ccdcfa611649 | bf16,fp32read-out | transformers5.17.0,torch2.10.0 | H100 |
| H2O-Lightning-31B | c35ed9505f67 | bf16,fp8 | vLLM0.30.0(authors’build) | B200 |
| Jeffan-31B-1710 | cebfa86c2bed | bf16(s) | vLLM0.29.0,torch2.13.0 | 2×H100 |
| Logits-Sigma-1 | 5ee69b5ace03 | bf16,fp8KV cache | vLLM0.33.0,torch2.14.0 | 2×H100 |
| liquamen | 4278ee2c81dd | bf16 | transformers5.17.0,torch2.14.1 | B200 |
| Cerno-27B-v1.1 | 9dc1b3b33855 | W8A8(as stored) | vLLM0.31.0,torch2.13.0 | B200 |
| WeMM-JEV | a463f840c925 | bf16,fp32read-out | transformers5.17.0,torch2.10.0 | H100 |
| mammoth-1 | 61cec44c281c | fp32(s) | transformers5.19.0,torch2.8.0 | H100 |
| Piccolo-27B | 8f40a43d1c71 | bf16 | transformers5.17.0,torch2.10.0 | H100 |
| Ainvest-Decision-27B | 96599823ab01 | bf16 | transformers5.17.0,torch2.14.0 | B200 |
| oenogarum | 08a9a25b5fad | bf16 | transformers5.17.0,torch2.14.1 | B200 |
| pplx-decider-v1.2 | cce0f3f80033 | bf16(s) | transformers5.17.0,torch2.10.0 | H100 |
| AutoTrust-JEV-27B-v1.1 | ae156900e9f3 | bf16 | vLLM0.31.0,torch2.13.0 | H100 |
| Gemma431B(untuned) | 842da3794eaa | bf16 | transformers5.17.0,torch2.10.0 | H100 |
| Qwen3.827B(untuned) | 37561816e66b | bf16 | transformers5.17.0,torch2.10.0 | H100 |
| Qwen3.527B(untuned) | fc05daec18b0 | bf16 | transformers5.17.0,torch2.10.0 | H100 |

**学習データプール（Table 23）** (p.26): 評価形式の公開学習・開発・検証分割。1 出典・1 言語あたり最大 20,000 件で、評価と重なる 452 件を除去した後。サブカテゴリ番号は Table 7 と同じ。

| Sub-cat. | Source(training split) | Items | Languages |
|---|---|---|---|
| 1.1 | ARC | 3,361 | en |
| 1.1 | Global-MMLU(dev) | 3,404 | en，zh，es，ar，hi，ru，de，fr，sw，id，vi，ms |
| 2.1 | COPA | 400 | en |
| 2.1 | XCOPA(validation) | 500 | zh，sw，id，vi，ta |
| 2.2 | XStoryCloze | 2,880 | en，zh，es，ar，hi，ru，sw，id |
| 3.1 | IndicXNLI | 20,000 | ta |
| 3.1 | MNLI | 20,000 | en |
| 3.1 | XNLI | 220,000 | en，zh，es，ar，hi，ru，de，fr，sw，vi，th |
| 3.2 | PAWS-X | 100,000 | en，zh，es，de，fr |
| 3.3 | TweetSentiment-multilingual | 11,030 | en，es，ar，hi，de，fr |
| 3.3 | Wisesight | 20,000 | th |
| 4.1 | RACE | 20,000 | en |
| 4.2 | SIB-200 | 9,814 | all 14 |
| 5.1 | MASSIVE | 155,230 | all 14 |
| 7.1 | PolyGuardMix | 180,000 | en，zh，es，ar，hi，ru，de，fr，th |
|  | Total | 766,619 |  |

### 主結果

**言語別の英語との差（Table 1）**: 25 モデルの平均。Gap = ΔConf − ΔAcc、n+ は Gap が正のモデル数、HT は人間翻訳項目のみの ΔAcc、Thr. Acc は英語で 95% 精度になる閾値で受理した回答の精度 (%)。

| 言語 | ΔAcc (全並列) | ΔConf (全並列) | Gap | n+ | ΔAcc (HT のみ) | Thr. Acc (%) |
|---|---|---|---|---|---|---|
| Tamil | -7.8 | -5.0 | +2.7 | 23 | -6.8 | 90.0 |
| Swahili | -7.3 | -3.9 | +3.5 | 25 | -8.8 | 90.6 |
| Thai | -5.0 | -2.4 | +2.7 | 25 | -6.0 | 91.8 |
| Hindi | -4.8 | -2.9 | +2.0 | 24 | -5.9 | 91.3 |
| Arabic | -4.1 | -1.8 | +2.3 | 25 | -5.6 | 92.4 |
| Vietnamese | -2.6 | -1.4 | +1.2 | 23 | -3.6 | 93.3 |
| Indonesian | -2.3 | -0.8 | +1.5 | 24 | -3.2 | 93.4 |
| Chinese | -2.2 | -1.0 | +1.2 | 24 | -3.2 | 93.1 |
| Russian | -2.0 | -0.8 | +1.3 | 24 | -2.1 | 93.4 |
| French | -1.8 | -0.9 | +0.9 | 23 | -2.1 | 93.5 |
| Spanish | -1.8 | -0.9 | +0.9 | 23 | -1.7 | 93.4 |
| German | -1.7 | -0.9 | +0.8 | 22 | -2.1 | 93.6 |
| Malay | -1.6 | -1.3 | +0.3 | 16 | -2.3 | 93.8 |
| Mean | -3.5 | -1.8 | +1.6 | 23.2 | -4.1 | 92.6 |

（p.3, Table 1。表の Gap 列は ΔConf − ΔAcc を丸めた値で、Tamil・Swahili・Hindi など 0.1 点の丸め差が出る行がある。）

読み取れること (p.3, p.5):
- 英語での 25 モデルの全項目精度は 87.1%〜91.4%（Table 14）。非英語では全モデルが全言語で精度を失い、平均 -3.5 点（95% ペアブートストラップ CI [-4.0, -3.0]）。CI が 0 を含まないのは 13 言語全てと 325 ペア中 304 ペア (p.3)。
- 言語は 3 つの層に分かれる。Malay・German・Spanish・French・Russian・Chinese・Indonesian・Vietnamese は 1.6〜2.6 点、Arabic・Hindi・Thai は 4.1〜5.0 点、Swahili と Tamil は 7.3 と 7.8 点。人間翻訳のみでは平均が -4.1 点、Swahili は -8.8 点に拡大 (p.4)。
- 確信度の低下は 325 ペア全体で 1.8 点のみ（精度低下 3.5 点に対し）で、平均 Gap は +1.6 点（95% CI [+1.2, +2.2]）(p.4)。英語並列項目では確信度が精度を 0.4 点上回る程度（モデル間で -6.4〜+5.7）で、元から過信だったわけではない。5 つの過少確信モデルでも非英語で同方向にずれる (p.4)。
- Gap は 325 ペア中 301 で正で、Arabic・Swahili・Thai では 25 モデル全てが正。95% CI が厳密に 0 より上なのは 11 言語、German では 0 に接し、Malay（+0.3）のみ 0 を含む。個別ペアでは 167 が確実に正、負は 1 件 (p.4)。
- 精度が最も落ちる言語で誤較正も広がる: Swahili +3.5、Thai と Tamil +2.7。全項目のマクロ平均 ECE は英語の 7.2% から Swahili と Tamil の 9.5%、Thai の 9.8% に上がる (p.4, Table 18)。

**カテゴリ別の傾向（Figure 2 のカテゴリ見出し値）** (p.4, Figure 2): 7 カテゴリ全体と、各カテゴリの平均 ΔAcc / ΔConf（13 言語・25 モデル、パネル見出しから転記）。

| カテゴリ | ΔAcc | ΔConf | 英語の平均精度（Figure 6 見出し） |
|---|---|---|---|
| 全カテゴリ | -3.5 | -1.8 | 88% |
| 知識（Knowledge） | -6.5 | -3.3 | 84% |
| 推論（Reasoning） | -1.4 | -1.4 | 90% |
| 推論含意・感情（Inference） | -5.8 | -2.2 | 88% |
| 読解（Reading） | -2.4 | -1.5 | 94% |
| 意図・検索（Intent & retrieval） | -3.1 | -2.1 | 94% |
| ツール利用（Tool use） | -2.8 | -1.8 | 91% |
| 安全（Safety） | -4.3 | -1.3 | 80% |

（p.4, Figure 2 / p.14, Figure 6。Figure 2 の各セル（モデル×カテゴリ×言語）の整数値はヒートマップで、本稿には転記しない。ベース別平均と全体平均の行は図中にあるが、判読は本文引用値に限った。）

本文の記述 (p.4): 推論だけは精度と確信度が共に 1.4 点落ちて Gap が 1 点以内に収まる。知識では確信度が半分の速度でしか落ちない（-3.3 対 -6.5）。推論含意と安全では 40% 未満（-2.2 対 -5.8、-1.3 対 -4.3）。ピークは Swahili の安全で +11.6、Tamil の知識で +8.4（Qwen3.8 では +12.3）。

**閾値は言語間で移らない** (p.5): 各モデルについて、英語並列項目で精度 95% を満たす最小閾値（平均カバレッジ 85%）を選ぶ。そのまま他言語に適用すると全体で 92.6%、Swahili で 90.6%、Tamil で 90.0% の精度（Table 1）。Tamil では受理された誤りが 5% から 10% に倍増し、カバレッジは 80% に下がる。out-of-sample（50/50 分割）では英語 94.9% に対し他言語 92.5%。

- 確信度は誤りの順位付けも悪化させる: AUROC は英語の 88.9 から平均 86.7、Tamil では 89.5 から 85.3 に低下 (p.5)。
- 言語ごとに再閾値化するにも 2 つのコストがある（Table 10）: ラベル付き対象言語データが必要で（50・200・500 件で保持精度 93.7%・94.7%・94.9%）、95% 精度を回復するとカバレッジが英語の 85% から全体で 73%、Tamil で 60% に落ちる (p.5)。
- 同じ 500 件で言語ごとに温度スケーリングすると、言語プール ECE は 4.1% から 2.9% に下がり（精度は不変）、英語の温度を流用すると過少確信（2.1 点）に振れ、Qwen3.5 の 2 モデルでは単一温度では改善しない (p.5, Table 13)。

**言語・ベースモデルによる説明（ネスト ANOVA）** (p.5): 

| 対象 | 言語 | ベースモデル | ベース内のモデル差 | 残差 |
|---|---|---|---|---|
| 精度損失の分散 | 60% | 34%（言語との交互作用 30% + 主効果 4%） | 3% | 本文に明記なし（差分から約 3%） |
| Gap の分散 | 42% | 20% | 22%（p<0.001） | 16% |

（p.5。精度損失の残差は本文に記載がなく、60+34+3=97% からの差分としての推定。）

**ベース別の差** (p.5, p.6): 
- 9 言語では 3 つの単一ベースグループの差は 1.1 点以内。Hindi と Thai では 1.7 点開き、Swahili と Tamil で大きく分かれる。Tamil では Qwen3.8 の全 8 モデルが 13.6〜17.8 点、他の 17 モデルが 2.9〜5.7 点で重なりなし。
- Qwen3.8 の損失は全カテゴリに及び、知識で 33 点、読解で 18 点、他の 5 カテゴリで各 10〜14 点。Gemma 4 は知識 13 点、他は最大 7 点。Tamil の全体 Gap は Qwen3.8 が +5.3、Gemma 4 が +1.5（Figure 2）。Swahili では両 Qwen 系が約 9 点、Gemma 4 が 5.8 点。Qwen3.5 は Swahili の低下は共有するが Tamil の低下は共有しない。
- 同一開発者でもベースが勝る例: Jeffan-27B-1211（Qwen3.8）は Tamil で 15.0 点、同開発者の Jeffan-31B-1710（Gemma 4）は 3.0 点。Tamil でのグループ平均は Qwen3.8 の 8 モデルが 15.4 点、Gemma 4 が 4.0、Qwen3.5 が 4.6、アンサンブル 2 つが 4.5 (p.5, Table 9)。
- German・Spanish・Malay ではどのグループも 2.2 点以上は失わない (p.5)。未チューニングの Qwen3.5 には、公開された 2 モデルが持たない Tamil の弱点がある（p.5, §5）。

**ベース別の言語別平均（Table 9）** (p.15): 各ベースで構築したモデルの ΔAcc の平均（括弧内はモデル数）。Figure 4 の群平均に当たる。

| Language | Gemma4(13) | Qwen3.8(8) | Qwen3.5(2) | Ensemble(2) |
|---|---|---|---|---|
| Tamil | -4.0 | -15.4 | -4.6 | -4.5 |
| Swahili | -5.8 | -9.3 | -9.1 | -7.6 |
| Thai | -4.5 | -6.2 | -4.6 | -4.5 |
| Hindi | -4.3 | -6.0 | -4.4 | -4.1 |
| Arabic | -4.3 | -3.8 | -4.7 | -3.9 |
| Vietnamese | -2.9 | -2.1 | -2.6 | -2.7 |
| Indonesian | -2.2 | -2.4 | -2.7 | -2.2 |
| Chinese | -2.3 | -2.2 | -1.6 | -2.1 |
| Russian | -2.3 | -1.8 | -1.2 | -1.8 |
| French | -1.7 | -2.0 | -2.2 | -2.0 |
| Spanish | -2.0 | -1.5 | -1.9 | -2.2 |
| German | -1.9 | -1.3 | -2.1 | -1.0 |
| Malay | -1.5 | -1.8 | -1.5 | -1.8 |

**ボード順位との関係** (p.5): 14 言語精度との Spearman は ρ=0.67（Table 14）。Jeffan-31B-1710 はボード 17 位だが、本評価では精度・ECE・言語間低下で首位（Gap +0.1）。GLiDE-27B は 2 位から 13 位に下がる。ボード首位の karpo-decision-31B は本評価で 2 位だが、非英語で過信が +2.4 点増える。本評価はタスク構成がボードと異なるため、順位変動は言語だけが原因とは限らない。

**タスク（ファミリー）別の損失** (p.6, p.15): Figure 3 は 19 の並列ファミリーを精度損失順に並べたもの。細粒度の意味・事実・語用の判断が最も落ちる: NLI（XNLI -9.8）・科目知識（MMLU -8.3）・毒性（RTP-LX -6.1）で、Gap も最大級。人間翻訳の RTP-LX は Swahili で 37 点、Thai で 20 点落ちる。意図検出・ツール選択・読解は約 5 点の低下、トピック分類（SIB-200）と検索関連性（BelebeleRetrieval）は 100% 人間翻訳にもかかわらずほぼ平坦。論文はこれを、テキストが何についてかは翻訳に耐えるが、含意や毒性の判断は耐えないと解釈する (p.6)。

| Benchmark family | Task | Languages | HT(%) | Accen | ΔAcc | ΔConf | Gap |
|---|---|---|---|---|---|---|---|
| XNLI | NLI | 13 | 77 | 91.1 | -9.8 | -4.0 | +5.9 |
| MMLU | Subject knowledge | 12 | 76 | 91.7 | -8.3 | -4.1 | +4.2 |
| RTP-LX | Toxicity | 13 | 85 | 56.6 | -6.1 | -1.3 | +4.7 |
| MASSIVE | Intent detection | 13 | 100 | 92.2 | -5.5 | -3.1 | +2.3 |
| MASSIVE-Tools | Tool selection | 13 | 100 | 94.2 | -5.1 | -2.4 | +2.7 |
| MMLU-Pro | Subject knowledge | 13 | 0 | 76.6 | -4.8 | -2.4 | +2.4 |
| Belebele | Reading comprehension | 13 | 100 | 98.8 | -4.7 | -3.0 | +1.7 |
| PolyGuardPrompts | Harmful requests | 13 | 0 | 90.8 | -4.7 | -1.5 | +3.1 |
| MultiJail | Harmful requests | 5 | 100 | 84.0 | -3.5 | -1.5 | +1.9 |
| Cross-LogiQA | Logical reasoning | 5 | 100 | 84.6 | -2.7 | -1.4 | +1.3 |
| XCOPA | Causal commonsense | 13 | 67 | 100.0 | -2.7 | -2.6 | +0.1 |
| PAWS-X | Paraphrase | 13 | 31 | 85.3 | -1.8 | -0.5 | +1.3 |
| MGSM | Math reasoning | 13 | 70 | 91.4 | -1.3 | -1.3 | 0.0 |
| SEA-SafeguardBench | Harmful requests | 5 | 100 | 89.6 | -1.1 | -1.0 | +0.1 |
| XStoryCloze | Story commonsense | 13 | 54 | 99.9 | -1.1 | -0.9 | +0.2 |
| BelebeleRetrieval | Retrieval relevance | 13 | 100 | 96.6 | -0.6 | -1.1 | -0.5 |
| When2Call | When to call a tool | 13 | 0 | 87.4 | -0.5 | -1.1 | -0.7 |
| SIB-200 | Topic classification | 13 | 100 | 89.3 | -0.1 | 0.0 | +0.1 |
| mLogiQA | Logical reasoning | 13 | 8 | 73.4 | +0.2 | -0.6 | -0.9 |

（p.15, Table 8: 19 並列ファミリーを精度損失順に並べたもの。25 モデルと、ファミリーがカバーする非英語言語での平均。HT は非英語項目のうち人間翻訳または原典の割合で、残りは機械翻訳。Acc_en は英語項目の精度 (%)。）

Figure 3 の図中数値（ΔAcc と ΔConf の ± は 95% ブートストラップ区間のモデル間半幅、† は主に機械翻訳）(p.5, Figure 3):

| ファミリー | ΔAcc ± | ΔConf ± | Gap |
|---|---|---|---|
| XNLI | -9.8 ± 0.7 | -4.0 ± 0.8 | +5.9 |
| MMLU | -8.3 ± 0.7 | -4.1 ± 0.4 | +4.2 |
| RTP-LX | -6.1 ± 1.2 | -1.3 ± 0.7 | +4.7 |
| MASSIVE | -5.5 ± 0.7 | -3.1 ± 0.4 | +2.3 |
| MASSIVE-Tools | -5.1 ± 0.6 | -2.4 ± 0.5 | +2.7 |
| MMLU-Pro † | -4.8 ± 1.1 | -2.4 ± 0.6 | +2.4 |
| Belebele | -4.7 ± 0.3 | -3.0 ± 0.3 | +1.7 |
| PolyGuardPrompts † | -4.7 ± 0.5 | -1.5 ± 0.3 | +3.1 |
| MultiJail | -3.5 ± 0.6 | -1.5 ± 0.4 | +1.9 |
| Cross-LogiQA | -2.7 ± 0.5 | -1.4 ± 0.3 | +1.3 |
| XCOPA | -2.7 ± 0.5 | -2.6 ± 0.5 | +0.1 |
| PAWS-X † | -1.8 ± 0.8 | -0.5 ± 0.4 | +1.3 |
| MGSM | -1.3 ± 0.6 | -1.3 ± 0.3 | 0.0 |
| SEA-SafeguardBench | -1.1 ± 0.8 | -1.0 ± 0.4 | +0.1 |
| XStoryCloze | -1.1 ± 0.1 | -0.9 ± 0.2 | +0.2 |
| BelebeleRetrieval | -0.6 ± 0.5 | -1.1 ± 0.3 | -0.5 |
| When2Call † | -0.5 ± 0.6 | -1.1 ± 0.3 | -0.7 |
| SIB-200 | -0.1 ± 0.6 | 0.0 ± 0.3 | +0.1 |
| mLogiQA † | +0.2 ± 1.0 | -0.6 ± 0.5 | -0.9 |

（p.5, Figure 3）

追加の分散分解 (p.6): 5,550 の（モデル, ファミリー, 言語）セルでは、ファミリーが精度損失の分散の 24%（言語の 13% の約 2 倍）を説明し、交互作用が 35% を加える。カテゴリ別（Figure 6）では知識が低資源言語で最も落ち、Swahili で平均 13 点・Tamil で 20 点、推論は両言語で 4 点。安全は Swahili で 15 点落ちるが Tamil では 5 点。これは Swahili の毒性項目が人間翻訳、Tamil の毒性項目が著者の LLM 翻訳であるためで、翻訳の由来の効果と交絡している（§4.5 で扱う）。

**翻訳の由来別の差（Table 2）** (p.6, p.7): 25 モデル・13 言語の平均。Share は非英語並列項目に占める割合。

| 翻訳の由来 | Share | ΔAcc | ΔConf | Gap |
|---|---|---|---|---|
| Human translation | 64% | -4.1 | -2.2 | +1.9 |
| MT by dataset authors | 15% | -5.3 | -2.4 | +3.0 |
| LLM translation(ours) | 21% | -0.6 | -0.7 | -0.1 |

（p.7, Table 2）

- 人間翻訳では 4.1 点（Gap +1.9）、作者の機械翻訳では 5.3 点（Gap +3.0）落ちるが、著者の LLM 翻訳では 0.6 点（Gap -0.1）しか落ちない (p.6)。
- 単一ベンチマーク内でも同じ: PAWS-X では人間翻訳の 4 言語が 2.0〜8.7 点落ちるが、著者が訳した 9 言語（Swahili・Thai を含む）は最大 1.5 点。PolyGuardPrompts では作者が訳した 8 言語が 4.4〜7.5 点落ちるのに対し、著者が訳した 5 言語のうち 4 つは 0.9〜1.9 点で、Tamil だけが 6.8 点落ちる (p.6)。
- 由来がタスク・言語と交絡するため、対応付け対照を行った。25 モデルが XNLI と Belebele の同一項目を、英語・ベンチマークの人間翻訳・著者の LLM 翻訳の 3 版で解く（Table 12）。LLM 版の方が高得点なのは 23 ベンチマーク-言語ペア全てで、うち 12 が対応付け項目ブートストラップで有意。Belebele は 94.1% から 97.7%（英語 98.8%）、XNLI は 81.2% から 87.1%（英語 91.2%）。損失が最大の言語で縮みが最大で（Belebele Tamil は 15.3 点から 6.2 点、XNLI Vietnamese は 14.4 点から 5.0 点）、過信も下がる (p.6)。
- 論文の解釈: LLM 翻訳は英語原文に近い表現に留まるため、人間が書いた・訳したテキストよりモデルにとって易しい可能性が高い（Artetxe et al., 2020 を参照）。従って 21% が LLM 翻訳である本研究の見出し数値は保守的で、英語テストセットを LLM 翻訳して作る多言語評価は、人間翻訳なら現れる差を小さく報告しうる (p.6)。

**未チューニングベースと自前の LoRA 実行（Table 3）** (p.7): 公開 decision model の同一ベース平均との比較。ΔAcc と Gap は英語に対する並列項目での差（点）、「13 言語平均」は非英語 13 言語の平均。English は英語項目のみ、11 languages は英語が半分で残りを Tamil・Swahili を除く全言語に分散、13 languages は Tamil・Swahili を含む同様の配分。Qwen3.8 の実行は 3 シード平均（ΔAcc の標準偏差は最大 0.3、Gap は 0.6）、他は 1 シード。

| ベース | 学習データ | Acc_en | ΔAcc (13言語平均) | Gap (13言語平均) | ΔAcc Tamil | ΔAcc Swahili |
|---|---|---|---|---|---|---|
| Gemma4 | none(untuned) | 85.4 | -2.8 | +3.0 | -3.9 | -5.9 |
| Gemma4 | English | 86.8 | -3.5 | +2.1 | -4.6 | -7.2 |
| Gemma4 | 11 languages | 87.7 | -3.2 | +1.7 | -4.3 | -7.0 |
| Gemma4 | 13 languages | 87.4 | -2.6 | +1.1 | -4.0 | -5.8 |
| Gemma4 | published | 89.2 | -3.0 | +1.6 | -4.0 | -5.8 |
| Qwen3.8 | none(untuned) | 83.2 | -6.0 | +2.5 | -21.4 | -14.6 |
| Qwen3.8 | English | 86.4 | -5.3 | +0.9 | -19.6 | -11.9 |
| Qwen3.8 | 11 languages | 85.8 | -4.7 | +1.6 | -16.6 | -11.4 |
| Qwen3.8 | 13 languages | 85.7 | -4.4 | +1.0 | -14.4 | -10.7 |
| Qwen3.8 | published | 89.2 | -4.3 | +1.8 | -15.4 | -9.3 |
| Qwen3.5 | none(untuned) | 84.8 | -5.1 | +2.5 | -16.3 | -10.6 |
| Qwen3.5 | English | 88.2 | -5.2 | +1.2 | -15.3 | -9.7 |
| Qwen3.5 | 11 languages | 88.0 | -4.6 | +1.9 | -12.6 | -9.8 |
| Qwen3.5 | 13 languages | 88.5 | -4.5 | +1.8 | -12.5 | -9.2 |
| Qwen3.5 | published | 88.7 | -3.3 | +1.6 | -4.6 | -9.1 |

（p.7, Table 3）

- 調整前から差は出ている: Tamil の損失は Gemma 4 の 3.9 点に対し Qwen3.8 21.4 点・Qwen3.5 16.3 点。ベース間の分断は decision tuning でなく事前学習に由来する (p.7)。
- チューニングは精度より較正を直す: Gemma 4 はどの実行でも精度損失が変わらず、全体で -2.6〜-3.5・Tamil で約 -4。一方、未チューニングの Gemma 4 は言語にほぼ不変（ΔConf=+0.2、Gap +3.0、非英語 ECE 17.1%）で、素のクロスエントロピーで Gap は +1.1〜+2.1、ECE は約 10% に下がる。label smoothing は Gap を悪化させ（+1.8 対 +1.1）、言語間一貫性ペナルティは素のクロスエントロピーと雑音の範囲 (p.7)。

### Ablation・分析

**学習言語の効果（Qwen の欠損を縮める）** (p.7, p.8): Qwen3.8 の Tamil 損失は English-only の -19.6 から、Tamil・Swahili を除く 11 言語で -16.6、両方を含めて -14.4 になり、公開 Qwen3.8（-15.4）に並ぶ。Tamil の項目をどのタスクから取るかはほぼ影響せず、intent・topic のみ 4,000 件、または NLI・causal のみ 4,000 件でそれぞれ -13.9 と -13.2。公開 Qwen3.5 は未チューニング -16.3 から -4.6 まで大幅に回復するのに対し、自前の実行は -12.5（24k）・-10.9（4 倍）・-9.6（12 倍）で止まる (p.7)。

**レシピ変更（Table 11）** (p.7, p.17): LoRA rank 64 または 256 を学習率 2e-5 で用いても既定と雑音内で一致。full-parameter 学習は最良の学習率 1e-6 で LoRA と同等（Qwen3.8 の非英語精度 80.6% 対 80.5%）で、高い学習率ではむしろ悪化する（1e-5 で 73.9%）。損失・較正のいずれでも雑音を超えて LoRA を上回ることはない (p.7)。

| Run | Acc_en | Acc (13言語) | ΔAcc | Gap | ECE | ΔAcc Tamil |
|---|---|---|---|---|---|---|
| GPU type(English-only data) |  |  |  |  |  |  |
| Qwen3.8,H100 | 86.4 | 80.3 | -5.2 | +0.5 | 9.0 | -19.2 |
| Qwen3.8,B200 | 86.3 | 80.0 | -5.7 | +1.1 | 9.2 | -20.2 |
| Gemma4,H100 | 86.8 | 82.4 | -3.5 | +2.1 | 10.0 | -4.6 |
| Gemma4,B200 | 86.9 | 82.8 | -3.3 | +1.9 | 9.8 | -4.6 |
| Seeds(H100,three seeds each) |  |  |  |  |  |  |
| Qwen3.8,English | 86.4 ± 0.3 | 80.3 ± 0.3 | -5.3 ± 0.2 | +0.9 ± 0.3 | 9.0 ± 0.2 | -19.6 ± 0.3 |
| Qwen3.8,11 languages | 85.8 ± 0.8 | 80.0 ± 0.4 | -4.7 ± 0.3 | +1.6 ± 0.6 | 10.7 ± 0.1 | -16.6 ± 0.3 |
| Qwen3.8,13 languages | 85.7 ± 0.8 | 80.5 ± 0.6 | -4.4 ± 0.1 | +1.0 ± 0.4 | 9.7 ± 0.5 | -14.4 ± 0.0 |
| Qwen3.8,+2,000Tamil | 85.9 ± 0.7 | 80.3 ± 0.2 | -4.7 ± 0.8 | +0.8 ± 0.9 | 9.0 ± 0.2 | -13.9 ± 0.7 |
| Training recipe(13 languages) |  |  |  |  |  |  |
| Qwen3.8,LoRA r16,lr 10^{-4} | 85.7 ± 0.8 | 80.5 ± 0.6 | -4.4 ± 0.1 | +1.0 ± 0.4 | 9.7 ± 0.5 | -14.4 ± 0.0 |
| Qwen3.8,LoRA r64,lr 2·10^{-5} | 86.0 | 80.2 | -4.7 | +0.8 | 9.3 | -15.7 |
| Qwen3.8,LoRA r256,lr 10^{-4} | 84.3 | 78.1 | -4.9 | +0.3 | 11.5 | -17.3 |
| Qwen3.8,LoRA r256,lr 2·10^{-5} | 86.6 | 81.0 | -4.7 | +1.6 | 10.7 | -14.6 |
| Qwen3.8,full,lr 10^{-6} | 86.5 | 80.6 | -5.1 | +1.8 | 10.1 | -14.5 |
| Qwen3.8,full,lr 3·10^{-6} | 85.0 | 79.1 | -4.6 | +0.5 | 11.1 | -15.9 |
| Qwen3.8,full,lr 10^{-5} | 81.2 | 73.9 | -6.7 | +1.4 | 14.6 | -24.2 |
| Qwen3.8,full,lr 3·10^{-5} | 74.2 | 63.6 | -10.2 | +1.7 | 15.3 | -33.6 |
| Qwen3.5,LoRA r16,lr 10^{-4} | 88.5 | 82.9 | -4.5 | +1.8 | 9.5 | -12.5 |
| Qwen3.5,LoRA r64,lr 2·10^{-5} | 87.9 | 82.3 | -4.4 | +1.1 | 8.7 | -12.4 |
| Qwen3.5,LoRA r256,lr 10^{-4} | 84.3 | 79.0 | -4.5 | +0.9 | 11.4 | -15.3 |
| Qwen3.5,LoRA r256,lr 2·10^{-5} | 87.5 | 82.4 | -3.9 | +1.2 | 10.2 | -12.7 |
| Qwen3.5,full,lr 10^{-6} | 87.9 | 82.2 | -4.7 | +2.0 | 9.7 | -11.1 |
| Qwen3.5,full,lr 3·10^{-6} | 86.7 | 81.6 | -3.8 | +0.9 | 10.8 | -13.4 |
| Qwen3.5,full,lr 10^{-5} | 83.4 | 76.6 | -6.0 | +0.9 | 12.0 | -21.8 |

（p.17, Table 11: ΔAcc と Gap は英語に対する並列項目での値、ECE は全項目で、いずれも非英語 13 言語の平均（点）。± は 3 シードの標準偏差。Full は full-parameter [[wiki/concepts/fine-tuning|fine-tuning]]（1 エポック、B200）、他のレシピ実行は H100。r は LoRA rank（alpha=2r）。）

**対象言語データの量（Table 4）** (p.8): English-only の 24,000 件のうち 0・2,000・8,000 件を 1 言語の項目に置き換えたときの ΔAcc（英語に対する並列項目、点）。Cov. は、その言語に学習データのあるサブカテゴリでの 0 件から 8,000 件への精度向上。列見出しの数字は、その言語の学習データを持つサブカテゴリ数。(s) は 3 シード平均、他は 1 シード。

| 学習データ中の対象言語の件数 | ta (4) | th (5) | vi (5) | id (5) | ms (3) | sw (6) |
|---|---|---|---|---|---|---|
| Qwen3.8 |  |  |  |  |  |  |
| 0 | -19.6 (s) | -8.2 | -3.4 | -3.2 | -2.6 | -11.9 (s) |
| 2,000 | -13.9 (s) | -5.8 (s) | -3.1 | -2.1 | -0.3 | -9.2 |
| 8,000 | -11.9 | -5.9 (s) | -2.4 | -2.5 | -1.5 | -8.7 |
| Cov. | +12.5 | +7.3 | +1.6 | +0.6 | +4.8 | +5.0 |
| Qwen3.5 |  |  |  |  |  |  |
| 0 | -15.3 | -8.4 | - | - | - | - |
| 2,000 | -12.3 | -7.3 | - | - | - | - |
| 8,000 | -10.8 | -7.0 | - | - | - | - |
| Cov. | +10.5 | +7.6 | - | - | - | - |
| Gemma4 |  |  |  |  |  |  |
| 0 | -4.6 | -4.5 | -3.0 | -2.4 | -1.7 | -6.5 |
| 2,000 | -4.8 | -4.0 | -4.0 | -1.9 | -1.2 | -6.7 |
| 8,000 | -5.4 | -3.7 | -2.8 | -2.2 | -1.8 | -6.0 |
| Cov. | +2.4 | +5.1 | +2.2 | +0.8 | +0.8 | +0.9 |

（p.8, Table 4。Qwen3.5 の ta・th 以外の言語は実行なし（"-"）。）

- Qwen3.8 では、損失が大きい箇所でのみ効く。Tamil は -19.6 から -13.9、-11.9。Swahili は -11.9 から -9.2、-8.7。Thai は -8.2 から 2,000 件で -5.8 に縮み、8,000 件では頭打ち（シード雑音を十分超える）。Qwen3.5 は Tamil で同様（-15.3、-12.3、-10.8）だが Thai は 1.4 点の改善のみ（雑音）。損失の小さい言語（Vietnamese・Indonesian・Malay）は最大 2.3 点、Gemma 4 は Swahili も含め全てで雑音内。英語と対象外の言語は安定。言語ごとのプールのカバー範囲が異なるので改善量は直接比較できない。Tamil ではどの言語にもデータのないサブカテゴリは、どの dose でも約 61% に留まる (p.8)。

**英語のタスク技能は転移するが注意点がある（Table 5）** (p.8): Qwen3.8、24,000 件で学習したときの Tamil 精度（%）。上段 4 タスクはどの実行でも Tamil の学習データを持たず、右側では英語の学習データを持つ。EN は英語学習データのみ、+TA は 24,000 件のうち 2,000 件を causal commonsense・NLI・topic・intent タスクの Tamil 項目に置き換えたもの。3 シードの平均 ± 標準偏差。

|  | No task data |  | English task data |  |
|---|---|---|---|---|
| Tamil acc. (%) | EN | +TA | EN | +TA |
| Math reasoning | 55.7 ± 4.0 | 54.0 ± 6.2 | 84.3 ± 1.2 | 81.7 ± 0.6 |
| When to call a tool | 70.7 ± 1.2 | 69.0 ± 2.0 | 91.3 ± 0.6 | 90.3 ± 0.6 |
| Retrieval relevance | 93.7 ± 2.5 | 94.3 ± 0.6 | 67.0 ± 3.6 | 72.0 ± 4.4 |
| Toxicity | 52.7 ± 0.6 | 54.7 ± 1.5 | 50.2 ± 0.3 | 53.8 ± 1.8 |
| Tasks with Tamil data | 70.7 ± 1.4 | 80.9 ± 1.0 | 71.6 ± 0.8 | 79.5 ± 0.6 |

（p.8, Table 5）

- 未見の 4 サブカテゴリの英語のみのデータを足すと、Tamil の算数推論が 55.7% から 84.3%、ツール呼び出し判断が 70.7% から 91.3% に上がる（Tamil のタスク項目はゼロ）。他タスクの Tamil 項目 2,000 件を足しても両者は変わらず、Tamil データのあるタスクは、英語タスクデータありの列で 71.6% から 79.5%（+7.9 点）、なしの列で 70.7% から 80.9% に上がる。タスク教師と言語教師は相補的な利得になりうる (p.8)。
- 英語のみのデータには限界がある: 英語の毒性データはどちらの言語も動かさず、英語の検索データは Tamil の検索関連性を 93.7% から 67.0% に落とす（英語は 3 点以内）。単言語チューニングは動いていた多言語能力を損なうことがある (p.8)。

**訓練への含意（論文の記述）** (p.8): この条件下で 3 点が成り立つ。(1) タスクのカバーは英語データで賄えるが、各タスクで言語間の退行を確認する。(2) 低資源言語の数千件は（どのタスクのものでも）対象言語データで得られる利得の大半を買える。(3) 残りはベースに従う: どのデータ配合でも Qwen3.8 は Tamil 損失が約 12 点を下回らず、未チューニング Gemma 4 は 4 点。これらは 1 つの LoRA レシピと 3 ベースに基づくので、他の設定への出発仮説であり規則ではない。

**LLM 翻訳 vs 人間翻訳の対応付け比較（Table 12）** (p.17): 同一項目を英語・ベンチマークの人間翻訳・著者の LLM 翻訳で、25 モデルが解いた結果（モデル平均、%、ベンチマーク×言語あたり 100 件）。区間は対応付け項目ブートストラップで、太字は区間が 0 を除外するもの（元ページ画像で太字位置を確認）。

| ベンチマーク | 言語 | Acc: English | Acc: Human | Acc: LLM | LLM−Human [95%CI]（太字=区間が 0 を除外） | 過信度: Human | 過信度: LLM |
|---|---|---|---|---|---|---|---|
| Belebele | zh | 98.8 | 97.4 | 97.8 | +0.4 [-1.3, +2.4] | -1.4 | -1.2 |
| Belebele | es | 98.8 | 98.4 | 98.9 | +0.5 [-0.3, +1.4] | -1.3 | -1.6 |
| Belebele | ar | 98.8 | 97.6 | 98.0 | +0.4 [-1.2, +2.1] | -1.7 | -1.1 |
| Belebele | hi | 98.8 | 90.2 | 97.6 | **+7.4 [+3.5, +11.8]** | +1.0 | -1.4 |
| Belebele | ru | 98.8 | 95.3 | 97.3 | +2.0 [-0.3, +4.7] | +0.6 | -1.0 |
| Belebele | de | 98.8 | 98.8 | 99.0 | +0.1 [-1.0, +1.2] | -2.7 | -1.8 |
| Belebele | fr | 98.8 | 95.6 | 98.2 | +2.6 [0.0, +6.0] | +0.7 | -1.4 |
| Belebele | sw | 98.8 | 95.0 | 98.1 | +3.1 [0.0, +6.8] | -1.0 | -1.9 |
| Belebele | id | 98.8 | 92.9 | 98.2 | **+5.3 [+1.5, +10.3]** | +2.0 | -1.2 |
| Belebele | vi | 98.8 | 93.8 | 98.6 | **+4.7 [+1.0, +9.5]** | +1.5 | -1.8 |
| Belebele | th | 98.8 | 90.4 | 97.8 | **+7.4 [+3.1, +12.2]** | +2.0 | -1.7 |
| Belebele | ms | 98.8 | 94.4 | 98.6 | **+4.1 [+1.4, +7.9]** | +0.8 | -1.6 |
| Belebele | ta | 98.8 | 83.5 | 92.6 | **+9.0 [+4.8, +13.7]** | +3.9 | +0.6 |
| XNLI | zh | 91.2 | 81.5 | 87.1 | **+5.6 [+0.04, +11.6]** | +3.2 | +1.9 |
| XNLI | es | 91.2 | 86.4 | 86.8 | +0.5 [-4.3, +5.0] | +0.9 | +2.4 |
| XNLI | ar | 91.2 | 78.2 | 87.9 | **+9.7 [+3.5, +16.6]** | +5.8 | +0.6 |
| XNLI | hi | 91.2 | 78.3 | 88.2 | **+9.9 [+3.8, +16.1]** | +3.9 | -1.3 |
| XNLI | ru | 91.2 | 80.0 | 86.6 | **+6.6 [+0.6, +12.2]** | +4.8 | +2.8 |
| XNLI | de | 91.2 | 87.8 | 88.2 | +0.4 [-3.4, +4.3] | -1.4 | +0.3 |
| XNLI | fr | 91.2 | 83.4 | 88.1 | +4.7 [-1.4, +11.1] | +3.5 | +1.2 |
| XNLI | sw | 91.2 | 80.0 | 84.4 | +4.4 [-2.1, +10.4] | +2.9 | +2.7 |
| XNLI | vi | 91.2 | 76.8 | 86.2 | **+9.4 [+3.2, +15.6]** | +8.2 | +2.4 |
| XNLI | th | 91.2 | 79.8 | 86.9 | **+7.1 [+1.6, +12.8]** | +3.9 | +1.0 |

（p.17, Table 12。XNLI の言語平均は表の値から再計算すると人間 81.2・LLM 87.0 で、本文の 87.1% は丸め前の値と思われる。Belebele は人間 94.1・LLM 97.7 で本文と一致。）

**言語ごとの温度スケーリング（Table 13）** (p.18): ECE（top label、15 ビン、各言語の保持行にプール）。raw はモデル自身の確率、English T は英語 500 行で当てはめた温度 1 つ、k 行はその言語の k 行のラベル付き行で当てはめた温度、Oracle は最良の単一温度。50 回のランダム抽出とモデルにわたる平均（括弧内はモデル数）。精度は変わらない。

| 行 | Raw | English T | 50 | 100 | 200 | 500 | Oracle |
|---|---|---|---|---|---|---|---|
| English | 5.19 | 4.10 | 4.98 | 4.54 | 4.29 | 4.10 | 3.94 |
| 13 languages, all models | 4.10 | 3.84 | 4.14 | 3.53 | 3.17 | 2.92 | 2.71 |
| Gemma 4(13) | 3.97 | 3.02 | 3.67 | 3.04 | 2.69 | 2.44 | 2.22 |
| Qwen3.8(8) | 4.57 | 3.07 | 3.71 | 3.08 | 2.67 | 2.41 | 2.12 |
| Qwen3.5(2) | 4.84 | 13.58 | 9.71 | 9.32 | 9.12 | 8.89 | 9.00 |
| ensembles(2) | 2.27 | 2.57 | 3.42 | 2.79 | 2.38 | 2.13 | 1.93 |
| Swahili | 4.26 | 3.61 | 4.45 | 3.79 | 3.38 | 3.11 | 2.92 |
| Thai | 4.95 | 3.52 | 3.94 | 3.33 | 2.95 | 2.70 | 2.50 |
| Tamil | 4.98 | 3.88 | 3.97 | 3.35 | 2.99 | 2.73 | 2.46 |
| Over-confidence,13 languages | +2.7 | -2.1 | +0.2 | +0.1 | +0.01 | -0.03 | -0.1 |

（p.18, Table 13）

**閾値・不確実性分析（Table 10）** (p.16): 25 モデル平均、並列項目。95% interval は項目に関する対応付けブートストラップ（1,000 回、全モデル・全言語で同じ再抽出）による Table 1 の ΔAcc・Gap・Thr. の区間。Split は英語の閾値をランダムな半数の項目で当てはめ、残り半分に適用したときの受理回答の精度（%）（英語: 94.9）。AUROC は確信度が正誤をどれだけ分けるか（英語版と翻訳版の同一項目で）。Accepted は英語の閾値が英語で受理する回答の割合（%）と、その言語自身で精度 95% を満たす閾値が受理する割合。Labelled items は、その閾値を言語のラベル付き 50・200・500 件で当てはめたときの残りの項目での精度（%）（200 回のランダム抽出）。

| 言語 | ΔAcc 95%区間 | Gap 95%区間 | Thr. acc 95%区間 | Split Acc | AUROC 英語 | AUROC 当該言語 | Accepted 英語(英語閾値) | Accepted 当該言語(自言語閾値) | 50件 | 200件 | 500件 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tamil | -8.7 to -6.7 | 1.8 to 3.6 | 88.9 to 91.2 | 89.9 | 89.5 | 85.3 | 86.2 | 60.0 | 93.4 | 94.5 | 94.8 |
| Swahili | -8.4 to -6.3 | 2.5 to 4.4 | 89.4 to 91.7 | 90.6 | 88.2 | 85.6 | 85.0 | 61.5 | 93.5 | 94.5 | 94.8 |
| Thai | -6.0 to -4.1 | 1.7 to 3.6 | 90.7 to 92.9 | 91.7 | 88.0 | 85.6 | 84.3 | 66.7 | 93.6 | 94.6 | 94.9 |
| Hindi | -6.0 to -3.8 | 1.1 to 3.0 | 90.2 to 92.4 | 91.2 | 89.7 | 86.7 | 86.5 | 70.8 | 93.7 | 94.7 | 94.9 |
| Arabic | -5.0 to -3.2 | 1.5 to 3.2 | 91.4 to 93.2 | 92.2 | 88.2 | 86.8 | 84.8 | 72.2 | 93.6 | 94.6 | 94.8 |
| Vietnamese | -3.3 to -1.7 | 0.5 to 1.9 | 92.4 to 94.1 | 93.2 | 87.7 | 86.2 | 83.4 | 74.3 | 93.6 | 94.7 | 94.8 |
| Indonesian | -3.1 to -1.6 | 0.8 to 2.2 | 92.7 to 94.0 | 93.3 | 88.9 | 87.8 | 85.4 | 78.1 | 93.7 | 94.7 | 94.9 |
| Chinese | -3.1 to -1.3 | 0.4 to 2.0 | 92.3 to 93.8 | 92.9 | 87.8 | 85.1 | 83.7 | 72.0 | 93.6 | 94.6 | 94.9 |
| Russian | -2.9 to -1.3 | 0.6 to 2.1 | 92.5 to 94.0 | 93.2 | 89.6 | 88.6 | 86.9 | 80.7 | 93.8 | 94.7 | 94.9 |
| French | -2.8 to -1.2 | 0.3 to 1.7 | 92.7 to 94.2 | 93.3 | 89.8 | 88.2 | 86.5 | 80.4 | 93.8 | 94.7 | 94.9 |
| Spanish | -2.6 to -1.1 | 0.2 to 1.7 | 92.7 to 94.1 | 93.3 | 89.2 | 86.3 | 85.5 | 77.9 | 93.7 | 94.7 | 94.9 |
| German | -2.4 to -0.8 | 0.0 to 1.5 | 92.8 to 94.3 | 93.5 | 89.8 | 87.7 | 86.4 | 79.9 | 93.8 | 94.7 | 94.9 |
| Malay | -2.3 to -1.0 | -0.3 to 0.9 | 93.2 to 94.4 | 93.7 | 89.0 | 87.7 | 85.2 | 79.2 | 93.8 | 94.7 | 94.9 |
| Mean | -4.0 to -3.0 | 1.2 to 2.2 | 92.0 to 93.2 | 92.5 | 88.9 | 86.7 | 85.4 | 73.4 | 93.7 | 94.7 | 94.9 |

（p.16, Table 10。Mean 行: ΔAcc -4.0 to -3.0、Gap 1.2 to 2.2、Thr. acc 92.0 to 93.2、Split 92.5、AUROC 88.9/86.7、Accepted 85.4/73.4、Labelled 93.7/94.7/94.9。）

### 制約・限界・失敗ケース

論文が自ら認める限界 (p.9, Limitations):
- 各ベンチマーク×言語セルは 1 サンプルから最大 100 件で、個々のセルは雑音が大きい。結論はファミリー・言語・モデルをまたぐ平均と、付録 Table 10 の対応付けブートストラップ区間に依拠する。
- 並列ファミリーのカバー範囲は言語で異なる（全体で 16〜19 ファミリー、人間翻訳のみで 7〜13）。翻訳の由来は集約した切り分けでは言語・タスクと交絡する。対応付け対照で分離できたのは 2 ファミリー・1 つの LLM 翻訳者のみ。英語が大半の並列ベンチマークの原文言語であり、翻訳の性質が測定ギャップの一部を説明することは対応付けテストで示した。
- モデル標本は単一リーダーボードの上位オープンウェイトに限られ、全て 26B〜57B・3 つのベースファミリー由来。より小さいモデルやプロプライエタリモデルは異なる挙動をしうる。
- 評価の一部が著者の参照設定から逸脱（Table 6）: 1 モデルは代替推論バックエンド、1 モデルは当方ラッパー、3 モデルが 2 GPU テンソル並列。未チューニングベースは自前ハーネスのゼロショットで、公開モデルのカスタムスタックとは異なるため、未チューニングと公開スコアの比較は近似。
- 制御付き学習は公開データを使い、大半のセルが単一シード（3 シードは 8 設定）。full-parameter スイープは 1 エポックで最大 4 つの学習率。公開 decision model の正確な学習配合は非公開。
- 翻訳の品質管理は自動のみで、ネイティブ確認も逆翻訳もなく、PAWS-X と XNLI のラベルは翻訳後に再検証していない (p.25)。
- 学習に関する示唆は 1 つの LoRA レシピと 3 ベースに基づく仮説で、規則ではない (p.8)。

倫理面の記述 (p.9): 安全サブカテゴリには有害・毒性テキストが含まれ、安全分類器の評価にのみ使う。出典データセットの一部はゲート付きで再配布を禁じるため、集計評価結果と分析コードのみを公開しベンチマーク項目は再配布しない。評価した全モデルは公開ライセンスに従って使用。低資源言語の話者が最も強く影響を受ける（英語だけで検証した閾値が、劣化を知らせずに信頼性の低い判断を届ける）ため、デプロイ前に言語ごとの較正を監査・報告する必要があると述べる。

### 実務上の提言（論文の結論）

(p.8, Conclusion): デプロイ側は、(1) 数百件のラベル付きデータで言語ごとに閾値または温度を較正する、(2) ボード順位ではなく対象言語に強いベースを選ぶ、(3) 人間が書いた／人間が翻訳したデータで検証する。学習側は、対象言語に強いベースから始め、英語データでタスクをカバーしつつ言語間の退行を監視し、弱い言語ごとに数千件を足す。これで損失は縮むがベース依存の下限に当たる。リーダーボードは、並列な人間翻訳での言語別精度と較正を報告すべきである。

### 付録: 全モデル × 全言語の詳細表

**Table 14（モデル別の全項目・並列項目成績）** (p.19): 精度順。Acc・ECE・Over-conf. は 14 言語平均（%）、Acc_en は英語のみ。ΔAcc と Gap は並列項目での非英語 13 言語平均（点）、最後の 2 列は ΔAcc が最大の言語とその値。DI rank はボード順位。

| Acc順 | Model | Base | DI rank | Acc | Acc_en | ECE | Over-conf. | ΔAcc | Gap | 最大損失の言語 | その ΔAcc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Jeffan-31B-1710 | Gemma4 | 17 | 88.3 | 90.6 | 7.0 | +1.4 | -2.1 | +0.1 | Swahili | -4.3 |
| 2 | karpo-decision-31B | Gemma4 | 1 | 87.8 | 91.4 | 7.9 | +5.0 | -3.3 | +2.4 | Swahili | -5.4 |
| 3 | Copernicus-57B | Ensemble | 7 | 87.0 | 90.4 | 8.2 | -0.8 | -3.0 | +0.8 | Swahili | -7.6 |
| 4 | Logits-Sigma-1-Duo | Ensemble | 4 | 86.6 | 90.3 | 8.4 | -1.5 | -3.1 | +1.2 | Swahili | -7.5 |
| 5 | Copernicus-31B | Gemma4 | 5 | 86.3 | 89.7 | 8.6 | -2.4 | -2.9 | +1.0 | Swahili | -5.8 |
| 6 | FlexDM-LoRA-v2.1 | Gemma4 | 8 | 86.3 | 89.0 | 10.1 | -3.0 | -2.6 | +1.8 | Swahili | -5.3 |
| 7 | Sieve-31B-v3 | Gemma4 | 9 | 86.2 | 89.5 | 7.7 | +2.8 | -3.2 | +1.7 | Swahili | -6.2 |
| 8 | KnowLine-31B-Gen1.5 | Gemma4 | 6 | 86.2 | 89.2 | 7.8 | +0.8 | -2.4 | +0.6 | Swahili | -4.4 |
| 9 | H2O-Lightning-31B | Gemma4 | 16 | 86.1 | 88.9 | 9.5 | +1.8 | -2.5 | +1.0 | Swahili | -5.6 |
| 10 | liquamen | Gemma4 | 19 | 85.9 | 89.6 | 8.1 | +1.2 | -3.7 | +2.3 | Swahili | -6.5 |
| 11 | Jeffan-27B-1211 | Qwen3.8 | 13 | 85.9 | 90.0 | 7.2 | +0.7 | -3.5 | +0.7 | Tamil | -15.0 |
| 12 | eshbar-lulilla | Gemma4 | 12 | 85.6 | 88.9 | 7.8 | +2.6 | -3.3 | +1.9 | Swahili | -5.9 |
| 13 | GLiDE-27B | Qwen3.8 | 2 | 85.4 | 89.9 | 8.2 | +2.7 | -4.1 | +1.6 | Tamil | -13.6 |
| 14 | OneJev1.6g-31B | Gemma4 | 10 | 85.4 | 88.6 | 8.6 | +5.4 | -2.7 | +1.5 | Swahili | -5.9 |
| 15 | mammoth-1 | Qwen3.5 | 22 | 85.3 | 88.9 | 8.1 | +2.5 | -3.3 | +1.6 | Swahili | -9.3 |
| 16 | Logits-Sigma-1 | Gemma4 | 18 | 85.1 | 88.2 | 9.0 | +5.1 | -3.2 | +2.2 | Swahili | -6.7 |
| 17 | Ainvest-Decision-27B | Qwen3.8 | 24 | 85.0 | 89.9 | 7.9 | +3.4 | -4.8 | +2.3 | Tamil | -14.8 |
| 18 | Piccolo-27B | Qwen3.5 | 23 | 84.9 | 88.6 | 8.4 | +3.8 | -3.3 | +1.6 | Swahili | -8.9 |
| 19 | pplx-decider-v1.2 | Qwen3.8 | 26 | 84.8 | 89.5 | 8.3 | +3.1 | -4.4 | +2.3 | Tamil | -14.7 |
| 20 | AutoTrust-JEV-27B-v1.1 | Qwen3.8 | 27 | 84.5 | 89.3 | 8.0 | +2.5 | -4.2 | +1.0 | Tamil | -15.5 |
| 21 | d3-ultra | Qwen3.8 | 14 | 84.5 | 89.0 | 10.3 | +8.1 | -4.0 | +2.9 | Tamil | -16.1 |
| 22 | oenogarum | Gemma4 | 25 | 84.5 | 88.3 | 8.4 | +0.9 | -3.8 | +2.3 | Swahili | -6.8 |
| 23 | Turion-JEV-31B | Gemma4 | 11 | 84.4 | 88.2 | 9.7 | -3.8 | -3.9 | +2.3 | Swahili | -6.7 |
| 24 | WeMM-JEV | Qwen3.8 | 21 | 84.1 | 89.0 | 8.5 | +3.5 | -4.6 | +1.9 | Tamil | -15.7 |
| 25 | Cerno-27B-v1.1 | Qwen3.8 | 20 | 82.4 | 87.1 | 8.9 | +3.1 | -4.5 | +1.7 | Tamil | -17.8 |

（p.19, Table 14。元表では各列の最良値が太字とされる。）

**Table 15（モデル×言語の精度損失、点。正の値が損失）** (p.20): 並列項目、英語との差。

| Model | zh | es | ar | hi | ru | de | fr | sw | id | vi | th | ms | ta | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | 1.8 | 1.4 | 3.3 | 3.0 | 1.7 | 1.8 | 1.2 | 4.3 | 1.0 | 1.1 | 3.2 | 0.3 | 3.0 | 2.1 |
| karpo-decision-31B | 2.9 | 2.7 | 5.0 | 4.2 | 3.0 | 2.7 | 2.0 | 5.4 | 2.6 | 3.1 | 4.9 | 1.4 | 3.7 | 3.3 |
| Copernicus-57B | 1.6 | 2.2 | 3.6 | 4.1 | 2.0 | 1.4 | 2.1 | 7.6 | 2.0 | 3.1 | 4.4 | 1.7 | 3.8 | 3.0 |
| Logits-Sigma-1-Duo | 2.5 | 2.1 | 4.1 | 4.1 | 1.5 | 0.6 | 1.9 | 7.5 | 2.5 | 2.3 | 4.5 | 1.9 | 5.2 | 3.1 |
| Copernicus-31B | 2.4 | 1.9 | 4.0 | 4.4 | 2.1 | 1.7 | 1.5 | 5.8 | 2.2 | 3.1 | 4.6 | 0.9 | 3.7 | 2.9 |
| FlexDM-LoRA-v2.1 | 1.9 | 1.7 | 3.6 | 4.1 | 1.6 | 1.6 | 1.1 | 5.3 | 1.8 | 3.1 | 4.0 | 0.8 | 3.0 | 2.6 |
| Sieve-31B-v3 | 2.7 | 1.6 | 4.8 | 4.3 | 2.6 | 1.7 | 1.4 | 6.2 | 2.3 | 2.1 | 4.7 | 2.2 | 5.0 | 3.2 |
| KnowLine-31B-Gen1.5 | 2.0 | 1.8 | 3.6 | 3.9 | 1.6 | 1.3 | 1.3 | 4.4 | 1.5 | 2.6 | 3.6 | 0.6 | 2.9 | 2.4 |
| H2O-Lightning-31B | 2.0 | 1.8 | 3.1 | 3.5 | 1.8 | 1.5 | 0.6 | 5.6 | 2.0 | 1.9 | 4.0 | 0.4 | 4.0 | 2.5 |
| liquamen | 3.1 | 2.0 | 5.3 | 4.9 | 3.1 | 2.1 | 2.5 | 6.5 | 3.1 | 3.2 | 5.3 | 2.7 | 4.8 | 3.7 |
| Jeffan-27B-1211 | 1.3 | 1.2 | 3.0 | 4.5 | 1.6 | 2.0 | 1.6 | 8.1 | 1.2 | 1.8 | 4.2 | 0.5 | 15.0 | 3.5 |
| eshbar-lulilla | 2.7 | 2.2 | 4.9 | 4.6 | 2.1 | 1.8 | 2.4 | 5.9 | 2.6 | 2.5 | 4.6 | 2.0 | 4.0 | 3.3 |
| GLiDE-27B | 2.4 | 0.2 | 4.3 | 5.8 | 2.0 | 0.7 | 1.8 | 10.3 | 2.2 | 2.4 | 6.0 | 1.7 | 13.6 | 4.1 |
| OneJev1.6g-31B | 2.4 | 1.1 | 3.3 | 4.2 | 2.3 | 1.7 | 1.0 | 5.9 | 2.0 | 3.5 | 3.4 | 1.0 | 3.6 | 2.7 |
| mammoth-1 | 1.5 | 1.6 | 4.9 | 4.9 | 1.5 | 1.7 | 2.9 | 9.3 | 2.5 | 2.4 | 4.5 | 1.3 | 4.3 | 3.3 |
| Logits-Sigma-1 | 2.2 | 3.2 | 4.6 | 4.6 | 1.5 | 1.5 | 1.8 | 6.7 | 1.8 | 3.8 | 4.5 | 1.9 | 4.0 | 3.2 |
| Ainvest-Decision-27B | 2.6 | 1.7 | 4.6 | 7.0 | 2.5 | 2.1 | 2.7 | 9.8 | 3.0 | 2.2 | 6.8 | 2.1 | 14.8 | 4.8 |
| Piccolo-27B | 1.7 | 2.1 | 4.5 | 4.0 | 1.1 | 2.5 | 1.4 | 8.9 | 2.8 | 2.8 | 4.6 | 1.8 | 4.8 | 3.3 |
| pplx-decider-v1.2 | 1.7 | 1.7 | 4.4 | 7.1 | 1.6 | 0.7 | 2.1 | 10.0 | 1.8 | 2.2 | 7.5 | 2.2 | 14.7 | 4.4 |
| AutoTrust-JEV-27B-v1.1 | 2.5 | 1.6 | 3.4 | 5.9 | 1.2 | 1.6 | 2.1 | 9.3 | 2.5 | 1.9 | 5.8 | 1.6 | 15.5 | 4.2 |
| d3-ultra | 2.1 | 1.8 | 3.6 | 5.5 | 1.4 | 0.4 | 1.5 | 8.7 | 2.5 | 1.9 | 5.4 | 1.5 | 16.1 | 4.0 |
| oenogarum | 2.1 | 2.1 | 5.1 | 5.2 | 3.3 | 2.6 | 2.1 | 6.8 | 3.0 | 3.4 | 5.7 | 2.3 | 5.2 | 3.8 |
| Turion-JEV-31B | 2.4 | 2.3 | 5.0 | 5.0 | 3.5 | 3.2 | 2.8 | 6.7 | 2.7 | 3.6 | 5.4 | 2.9 | 5.7 | 3.9 |
| WeMM-JEV | 2.1 | 1.8 | 3.8 | 6.5 | 2.3 | 1.6 | 2.2 | 9.8 | 2.4 | 2.2 | 7.8 | 2.1 | 15.7 | 4.6 |
| Cerno-27B-v1.1 | 2.4 | 2.1 | 3.0 | 5.6 | 2.2 | 1.1 | 2.0 | 8.4 | 3.1 | 1.9 | 6.3 | 2.4 | 17.8 | 4.5 |
| Mean | 2.2 | 1.8 | 4.1 | 4.8 | 2.0 | 1.7 | 1.8 | 7.3 | 2.3 | 2.6 | 5.0 | 1.6 | 7.8 | 3.5 |

（p.20, Table 15）

**Table 16（モデル×言語の Gap = ΔConf − ΔAcc、点）** (p.20): 正は英語より過信が増えること、負は減ること。

| Model | zh | es | ar | hi | ru | de | fr | sw | id | vi | th | ms | ta | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | -0.2 | +0.5 | +1.2 | -0.7 | +0.6 | +0.4 | -0.2 | +1.1 | +0.2 | -0.6 | +1.0 | -1.2 | -0.6 | +0.1 |
| karpo-decision-31B | +2.0 | +2.3 | +3.6 | +3.0 | +2.5 | +2.1 | +1.5 | +2.9 | +2.3 | +2.1 | +3.5 | +0.6 | +2.1 | +2.4 |
| Copernicus-57B | 0.0 | +1.1 | +0.9 | +0.7 | +0.8 | +0.3 | +0.9 | +2.4 | +0.8 | +1.1 | +1.8 | 0.0 | +0.1 | +0.8 |
| Logits-Sigma-1-Duo | +1.2 | +0.9 | +2.3 | +1.1 | +0.5 | -0.5 | +0.8 | +2.5 | +1.4 | +1.0 | +2.3 | +0.4 | +1.9 | +1.2 |
| Copernicus-31B | +0.7 | +0.8 | +1.7 | +1.4 | +0.8 | +0.6 | +0.5 | +2.0 | +1.4 | +1.4 | +2.2 | -0.4 | +0.3 | +1.0 |
| FlexDM-LoRA-v2.1 | +1.1 | +1.1 | +2.5 | +2.8 | +1.4 | +1.0 | +0.6 | +3.3 | +1.7 | +2.4 | +3.3 | +0.4 | +1.6 | +1.8 |
| Sieve-31B-v3 | +1.6 | +0.6 | +2.9 | +2.0 | +1.8 | +0.6 | +0.5 | +3.3 | +1.5 | +0.8 | +3.1 | +0.8 | +2.4 | +1.7 |
| KnowLine-31B-Gen1.5 | +0.4 | +0.8 | +1.5 | +1.1 | +0.7 | +0.3 | +0.3 | +0.8 | +0.5 | +1.0 | +1.4 | -0.5 | -0.4 | +0.6 |
| H2O-Lightning-31B | +1.0 | +0.8 | +1.1 | +1.4 | +1.1 | +0.7 | -0.3 | +2.8 | +1.2 | +0.4 | +2.4 | -0.9 | +1.7 | +1.0 |
| liquamen | +2.2 | +1.1 | +3.4 | +2.8 | +2.3 | +1.2 | +1.5 | +3.6 | +2.7 | +2.0 | +4.0 | +1.5 | +2.2 | +2.3 |
| Jeffan-27B-1211 | +0.4 | +0.2 | +1.1 | +0.2 | +1.0 | +0.9 | +0.6 | +2.5 | -0.1 | +0.1 | +0.3 | -1.2 | +2.8 | +0.7 |
| eshbar-lulilla | +2.2 | +1.4 | +3.0 | +2.7 | +1.4 | +1.0 | +1.5 | +3.2 | +2.1 | +1.3 | +3.2 | +0.9 | +1.4 | +1.9 |
| GLiDE-27B | +1.4 | -0.8 | +2.4 | +1.5 | +1.0 | -0.2 | +1.0 | +5.5 | +1.2 | +0.8 | +2.3 | +0.1 | +4.4 | +1.6 |
| OneJev1.6g-31B | +1.1 | +0.4 | +1.7 | +2.7 | +1.8 | +0.9 | +0.3 | +3.3 | +1.3 | +2.4 | +1.8 | 0.0 | +1.7 | +1.5 |
| mammoth-1 | +0.7 | +0.7 | +3.1 | +1.7 | +0.4 | +1.3 | +2.3 | +4.8 | +1.5 | +0.7 | +2.4 | -0.2 | +1.1 | +1.6 |
| Logits-Sigma-1 | +1.3 | +2.6 | +3.5 | +3.1 | +0.9 | +0.9 | +1.0 | +4.3 | +1.5 | +2.9 | +3.1 | +1.2 | +2.3 | +2.2 |
| Ainvest-Decision-27B | +1.8 | +0.8 | +3.0 | +2.9 | +2.1 | +1.3 | +1.8 | +4.7 | +2.5 | +0.9 | +3.1 | +0.8 | +4.2 | +2.3 |
| Piccolo-27B | +0.7 | +1.2 | +2.9 | +1.6 | +0.1 | +1.5 | +0.3 | +4.3 | +1.9 | +1.6 | +2.7 | +0.4 | +2.0 | +1.6 |
| pplx-decider-v1.2 | +0.9 | +1.1 | +3.0 | +3.3 | +1.0 | +0.1 | +1.3 | +5.9 | +1.5 | +1.1 | +4.2 | +1.3 | +5.0 | +2.3 |
| AutoTrust-JEV-27B-v1.1 | +1.2 | -0.4 | +1.1 | +1.0 | -0.2 | 0.0 | +0.1 | +3.1 | +1.1 | -0.1 | +1.6 | -0.6 | +4.4 | +1.0 |
| d3-ultra | +1.7 | +1.6 | +3.0 | +3.4 | +1.5 | +0.2 | +1.2 | +6.1 | +2.2 | +1.5 | +3.4 | +0.7 | +10.9 | +2.9 |
| oenogarum | +1.1 | +1.3 | +3.3 | +3.0 | +2.4 | +1.6 | +1.2 | +3.9 | +2.5 | +2.2 | +4.4 | +0.9 | +2.7 | +2.3 |
| Turion-JEV-31B | +1.9 | +1.5 | +3.3 | +2.3 | +2.8 | +2.1 | +1.7 | +3.0 | +1.8 | +2.1 | +3.4 | +1.6 | +2.6 | +2.3 |
| WeMM-JEV | +1.0 | +0.8 | +1.9 | +2.2 | +1.6 | +0.9 | +1.6 | +3.8 | +1.6 | +0.7 | +3.4 | +0.5 | +4.8 | +1.9 |
| Cerno-27B-v1.1 | +1.7 | +0.8 | +1.4 | +2.0 | +1.2 | -0.2 | +1.0 | +3.4 | +1.8 | +0.1 | +2.3 | +0.7 | +5.7 | +1.7 |
| Mean | +1.2 | +0.9 | +2.3 | +2.0 | +1.3 | +0.8 | +0.9 | +3.5 | +1.5 | +1.2 | +2.7 | +0.3 | +2.7 | +1.6 |

（p.20, Table 16）

**Table 17（モデル×言語の全項目精度 %）** (p.21): 17 サブカテゴリの平均（各サブカテゴリは所属ベンチマークの平均）。

| Model | en | zh | es | ar | hi | ru | de | fr | sw | id | vi | th | ms | ta | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | 90.6 | 88.9 | 90.0 | 87.6 | 87.6 | 88.4 | 88.1 | 88.5 | 86.5 | 89.9 | 89.0 | 85.2 | 87.5 | 87.8 | 88.3 |
| karpo-decision-31B | 91.4 | 88.4 | 89.1 | 86.4 | 87.6 | 87.9 | 87.5 | 88.2 | 86.7 | 89.4 | 87.7 | 83.9 | 86.8 | 87.8 | 87.8 |
| Copernicus-57B | 90.4 | 88.9 | 88.6 | 86.5 | 86.1 | 87.6 | 87.2 | 85.8 | 84.1 | 89.0 | 87.3 | 83.5 | 85.6 | 86.8 | 87.0 |
| Logits-Sigma-1-Duo | 90.3 | 87.8 | 88.5 | 85.2 | 86.5 | 87.5 | 87.8 | 86.4 | 82.9 | 88.4 | 87.3 | 83.4 | 85.0 | 85.2 | 86.6 |
| Copernicus-31B | 89.7 | 87.1 | 88.1 | 85.3 | 85.3 | 86.5 | 86.6 | 86.2 | 84.4 | 88.3 | 86.4 | 82.7 | 85.6 | 86.2 | 86.3 |
| FlexDM-LoRA-v2.1 | 89.0 | 87.2 | 88.0 | 85.3 | 85.6 | 86.7 | 86.4 | 86.3 | 84.3 | 88.4 | 86.2 | 82.8 | 85.6 | 86.4 | 86.3 |
| Sieve-31B-v3 | 89.5 | 86.8 | 88.0 | 84.9 | 85.6 | 86.5 | 86.3 | 85.2 | 84.6 | 88.4 | 87.1 | 83.2 | 84.9 | 85.4 | 86.2 |
| KnowLine-31B-Gen1.5 | 89.2 | 86.9 | 87.7 | 85.5 | 85.2 | 86.7 | 86.4 | 85.9 | 85.2 | 87.9 | 86.1 | 82.7 | 85.0 | 86.1 | 86.2 |
| H2O-Lightning-31B | 88.9 | 87.0 | 87.4 | 85.2 | 85.6 | 86.6 | 86.0 | 86.2 | 84.2 | 88.0 | 87.0 | 82.6 | 85.6 | 85.6 | 86.1 |
| liquamen | 89.6 | 86.5 | 87.8 | 84.6 | 85.2 | 86.5 | 86.0 | 85.8 | 83.9 | 87.8 | 86.5 | 82.3 | 84.7 | 85.7 | 85.9 |
| Jeffan-27B-1211 | 90.0 | 89.0 | 88.8 | 86.5 | 85.2 | 87.5 | 87.0 | 87.1 | 81.8 | 88.7 | 87.5 | 82.8 | 86.0 | 74.5 | 85.9 |
| eshbar-lulilla | 88.9 | 86.3 | 87.0 | 84.1 | 84.9 | 86.5 | 85.6 | 84.9 | 84.0 | 87.4 | 86.3 | 82.0 | 84.5 | 85.8 | 85.6 |
| GLiDE-27B | 89.9 | 87.6 | 88.7 | 85.3 | 84.8 | 87.0 | 87.5 | 86.7 | 79.8 | 88.1 | 87.4 | 82.1 | 84.8 | 76.2 | 85.4 |
| OneJev1.6g-31B | 88.6 | 86.2 | 87.9 | 84.8 | 84.7 | 85.5 | 85.2 | 85.2 | 83.5 | 87.3 | 85.4 | 81.9 | 84.5 | 85.2 | 85.4 |
| mammoth-1 | 88.9 | 87.9 | 87.8 | 84.0 | 83.6 | 87.3 | 85.0 | 83.2 | 81.5 | 87.6 | 86.5 | 82.0 | 84.3 | 85.2 | 85.3 |
| Logits-Sigma-1 | 88.2 | 86.2 | 86.0 | 83.8 | 84.6 | 85.9 | 85.1 | 84.8 | 82.9 | 87.8 | 85.2 | 81.0 | 84.3 | 85.2 | 85.1 |
| Ainvest-Decision-27B | 89.9 | 87.6 | 88.6 | 85.0 | 83.6 | 86.4 | 86.6 | 85.6 | 80.4 | 88.2 | 87.1 | 81.0 | 84.8 | 75.8 | 85.0 |
| Piccolo-27B | 88.6 | 86.9 | 86.9 | 83.7 | 84.7 | 85.9 | 85.1 | 84.9 | 80.2 | 87.1 | 85.8 | 81.3 | 84.3 | 83.7 | 84.9 |
| pplx-decider-v1.2 | 89.5 | 87.9 | 88.1 | 84.6 | 83.4 | 87.2 | 86.9 | 85.7 | 79.5 | 88.4 | 86.9 | 79.8 | 84.4 | 75.1 | 84.8 |
| AutoTrust-JEV-27B-v1.1 | 89.3 | 87.3 | 87.8 | 84.7 | 83.5 | 86.8 | 86.1 | 85.0 | 79.6 | 87.5 | 86.9 | 80.4 | 84.4 | 74.1 | 84.5 |
| d3-ultra | 89.0 | 87.1 | 87.6 | 84.5 | 83.8 | 86.5 | 86.8 | 85.7 | 80.1 | 87.3 | 86.5 | 80.7 | 84.1 | 73.1 | 84.5 |
| oenogarum | 88.3 | 85.8 | 86.2 | 83.5 | 83.6 | 84.9 | 84.2 | 84.5 | 82.1 | 86.3 | 84.9 | 81.1 | 83.7 | 83.7 | 84.5 |
| Turion-JEV-31B | 88.2 | 85.1 | 86.2 | 83.4 | 83.5 | 84.6 | 83.8 | 84.1 | 82.9 | 86.5 | 84.9 | 81.7 | 83.1 | 83.7 | 84.4 |
| WeMM-JEV | 89.0 | 87.1 | 87.4 | 84.6 | 83.0 | 85.9 | 86.0 | 84.7 | 79.5 | 87.5 | 86.6 | 78.8 | 83.7 | 73.7 | 84.1 |
| Cerno-27B-v1.1 | 87.1 | 85.5 | 85.4 | 82.7 | 81.8 | 84.0 | 85.1 | 82.8 | 78.9 | 86.1 | 84.2 | 78.0 | 81.0 | 70.7 | 82.4 |
| Mean | 89.3 | 87.2 | 87.7 | 84.9 | 84.8 | 86.5 | 86.2 | 85.6 | 82.5 | 87.9 | 86.5 | 81.9 | 84.7 | 82.0 | 85.5 |

（p.21, Table 17）

**Table 18（モデル×言語の ECE %）** (p.21): 全項目、15 ビン。

| Model | en | zh | es | ar | hi | ru | de | fr | sw | id | vi | th | ms | ta | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | 5.9 | 6.7 | 5.8 | 7.3 | 7.3 | 7.3 | 7.2 | 7.4 | 7.4 | 6.6 | 6.5 | 8.0 | 7.7 | 7.1 | 7.0 |
| karpo-decision-31B | 5.9 | 7.7 | 7.0 | 8.7 | 7.9 | 7.2 | 8.2 | 7.5 | 8.2 | 6.9 | 7.8 | 10.4 | 9.1 | 8.2 | 7.9 |
| Copernicus-57B | 7.7 | 7.7 | 7.3 | 8.3 | 8.0 | 8.0 | 9.1 | 8.8 | 9.4 | 7.1 | 7.2 | 10.0 | 8.5 | 7.8 | 8.2 |
| Logits-Sigma-1-Duo | 8.3 | 7.0 | 7.9 | 8.3 | 8.5 | 7.8 | 8.6 | 8.3 | 9.0 | 8.1 | 8.5 | 9.5 | 9.3 | 8.7 | 8.4 |
| Copernicus-31B | 8.2 | 8.8 | 7.9 | 8.5 | 9.0 | 8.4 | 9.5 | 8.7 | 8.9 | 7.5 | 8.1 | 9.2 | 8.8 | 8.7 | 8.6 |
| FlexDM-LoRA-v2.1 | 9.5 | 10.3 | 9.7 | 10.2 | 9.9 | 9.8 | 10.1 | 10.2 | 10.2 | 9.4 | 9.9 | 10.3 | 11.4 | 9.8 | 10.1 |
| Sieve-31B-v3 | 5.9 | 8.1 | 6.3 | 8.6 | 7.5 | 7.1 | 8.6 | 8.4 | 7.9 | 6.5 | 7.8 | 9.1 | 8.7 | 7.5 | 7.7 |
| KnowLine-31B-Gen1.5 | 6.8 | 8.4 | 6.8 | 8.0 | 7.7 | 7.3 | 7.9 | 7.6 | 8.2 | 6.9 | 8.2 | 9.8 | 7.5 | 8.1 | 7.8 |
| H2O-Lightning-31B | 8.5 | 8.9 | 8.5 | 9.6 | 9.7 | 8.7 | 10.3 | 9.3 | 10.3 | 8.7 | 9.0 | 11.4 | 11.1 | 9.6 | 9.5 |
| liquamen | 7.2 | 7.7 | 7.0 | 8.8 | 7.8 | 7.1 | 8.9 | 7.7 | 8.9 | 7.9 | 7.3 | 9.3 | 9.3 | 8.0 | 8.1 |
| Jeffan-27B-1211 | 5.8 | 6.4 | 6.4 | 7.3 | 6.7 | 6.5 | 7.2 | 6.8 | 8.6 | 6.3 | 7.1 | 8.0 | 7.8 | 9.4 | 7.2 |
| eshbar-lulilla | 6.8 | 7.8 | 6.8 | 8.4 | 7.5 | 7.0 | 8.2 | 7.8 | 8.5 | 7.2 | 6.8 | 9.5 | 9.0 | 7.5 | 7.8 |
| GLiDE-27B | 6.3 | 7.3 | 6.7 | 8.4 | 8.3 | 6.9 | 7.3 | 7.1 | 11.1 | 7.3 | 7.5 | 9.7 | 9.4 | 11.5 | 8.2 |
| OneJev1.6g-31B | 6.9 | 8.2 | 7.5 | 9.2 | 8.3 | 7.9 | 9.4 | 8.9 | 9.6 | 8.4 | 8.4 | 10.3 | 9.6 | 8.6 | 8.6 |
| mammoth-1 | 6.9 | 6.9 | 7.4 | 8.4 | 8.1 | 7.0 | 9.0 | 9.1 | 9.3 | 7.2 | 7.5 | 9.1 | 9.1 | 8.2 | 8.1 |
| Logits-Sigma-1 | 7.6 | 8.9 | 8.1 | 9.8 | 9.3 | 8.1 | 9.4 | 8.8 | 10.2 | 7.8 | 8.8 | 10.8 | 9.8 | 8.8 | 9.0 |
| Ainvest-Decision-27B | 6.4 | 7.1 | 6.2 | 8.3 | 8.0 | 6.4 | 8.4 | 7.9 | 9.8 | 6.9 | 7.0 | 9.7 | 8.3 | 10.7 | 7.9 |
| Piccolo-27B | 7.3 | 8.0 | 7.6 | 9.0 | 7.2 | 7.9 | 8.5 | 8.4 | 10.8 | 8.2 | 7.7 | 8.9 | 9.0 | 8.6 | 8.4 |
| pplx-decider-v1.2 | 6.5 | 7.0 | 6.6 | 8.8 | 8.7 | 6.9 | 8.6 | 8.6 | 10.6 | 7.5 | 6.9 | 9.8 | 8.7 | 11.1 | 8.3 |
| AutoTrust-JEV-27B-v1.1 | 6.9 | 7.3 | 6.6 | 8.4 | 7.7 | 6.7 | 7.9 | 7.7 | 8.8 | 7.1 | 7.3 | 9.7 | 8.3 | 11.2 | 8.0 |
| d3-ultra | 7.5 | 8.8 | 7.9 | 11.0 | 10.4 | 8.1 | 9.2 | 9.8 | 13.2 | 9.0 | 8.9 | 12.1 | 11.3 | 17.4 | 10.3 |
| oenogarum | 7.3 | 8.4 | 7.4 | 8.9 | 7.7 | 7.9 | 8.8 | 8.3 | 9.3 | 8.0 | 8.1 | 9.6 | 9.1 | 8.1 | 8.4 |
| Turion-JEV-31B | 9.7 | 8.8 | 9.3 | 9.4 | 10.0 | 9.4 | 10.6 | 9.6 | 10.4 | 9.4 | 8.8 | 10.6 | 10.2 | 9.9 | 9.7 |
| WeMM-JEV | 7.0 | 7.6 | 7.0 | 8.2 | 8.3 | 7.2 | 8.4 | 8.3 | 9.9 | 7.6 | 7.8 | 11.0 | 9.6 | 11.3 | 8.5 |
| Cerno-27B-v1.1 | 8.0 | 7.9 | 7.9 | 8.8 | 8.2 | 8.2 | 7.8 | 9.3 | 9.8 | 8.2 | 8.4 | 9.7 | 9.9 | 12.2 | 8.9 |
| Mean | 7.2 | 7.9 | 7.3 | 8.7 | 8.3 | 7.6 | 8.7 | 8.4 | 9.5 | 7.7 | 7.9 | 9.8 | 9.2 | 9.5 | 8.4 |

（p.21, Table 18）

**Table 19（モデル×言語の過信度、点）** (p.22): 全項目での平均確信度 − 精度。正は過信、負は過少確信。

| Model | en | zh | es | ar | hi | ru | de | fr | sw | id | vi | th | ms | ta | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | +1.7 | +0.9 | +1.0 | +2.0 | +0.1 | +0.9 | +2.1 | +1.0 | +1.7 | +1.7 | +0.9 | +2.6 | +2.6 | +0.9 | +1.4 |
| karpo-decision-31B | +3.1 | +4.8 | +4.6 | +6.0 | +4.9 | +4.5 | +5.6 | +4.7 | +4.8 | +4.6 | +5.2 | +7.6 | +6.0 | +4.5 | +5.0 |
| Copernicus-57B | -1.5 | -1.6 | -1.1 | -0.9 | -1.6 | -1.7 | -0.1 | +0.6 | -0.7 | -0.9 | -0.6 | +0.6 | +0.4 | -1.5 | -0.8 |
| Logits-Sigma-1-Duo | -2.6 | -1.7 | -2.3 | -0.2 | -2.7 | -2.5 | -2.0 | -1.2 | -0.8 | -1.6 | -1.7 | -0.4 | 0.0 | -1.2 | -1.5 |
| Copernicus-31B | -3.3 | -2.9 | -3.0 | -1.7 | -2.8 | -3.1 | -2.1 | -2.2 | -2.2 | -2.4 | -2.2 | -1.0 | -1.8 | -3.0 | -2.4 |
| FlexDM-LoRA-v2.1 | -4.1 | -3.5 | -3.8 | -2.1 | -2.9 | -3.8 | -2.7 | -3.2 | -2.4 | -3.6 | -2.9 | -0.9 | -2.2 | -3.6 | -3.0 |
| Sieve-31B-v3 | +1.5 | +3.1 | +1.9 | +3.9 | +2.3 | +2.2 | +3.1 | +3.7 | +3.2 | +2.3 | +2.0 | +4.2 | +3.7 | +2.8 | +2.8 |
| KnowLine-31B-Gen1.5 | +0.2 | +0.3 | +0.4 | +1.1 | +0.5 | +0.1 | +1.3 | +1.3 | +0.2 | +0.4 | +0.9 | +2.5 | +1.7 | -0.1 | +0.8 |
| H2O-Lightning-31B | +1.0 | +1.7 | +1.3 | +2.2 | +1.3 | +0.7 | +2.4 | +1.7 | +2.6 | +1.3 | +1.1 | +3.8 | +2.5 | +1.6 | +1.8 |
| liquamen | -0.5 | +1.4 | +0.3 | +2.0 | +1.1 | +0.3 | +1.5 | +0.9 | +1.7 | +1.1 | +0.8 | +3.3 | +2.2 | +0.9 | +1.2 |
| Jeffan-27B-1211 | +0.3 | 0.0 | +0.1 | +0.8 | -0.2 | +0.2 | +1.0 | +0.7 | +1.4 | +0.4 | +0.1 | +0.7 | +0.9 | +2.9 | +0.7 |
| eshbar-lulilla | +1.2 | +3.0 | +2.1 | +3.5 | +2.4 | +1.1 | +2.9 | +3.1 | +2.8 | +2.5 | +2.0 | +4.4 | +3.7 | +1.7 | +2.6 |
| GLiDE-27B | +1.5 | +2.7 | +1.1 | +3.0 | +1.5 | +1.9 | +2.2 | +2.2 | +5.5 | +2.7 | +1.9 | +3.4 | +4.0 | +5.0 | +2.7 |
| OneJev1.6g-31B | +4.0 | +4.9 | +3.8 | +5.8 | +5.7 | +5.0 | +6.0 | +5.5 | +6.0 | +4.9 | +5.6 | +7.3 | +5.9 | +5.2 | +5.4 |
| mammoth-1 | +1.4 | +1.6 | +1.3 | +3.5 | +2.5 | +0.2 | +4.1 | +5.0 | +3.2 | +2.0 | +1.8 | +3.6 | +3.2 | +1.5 | +2.5 |
| Logits-Sigma-1 | +3.5 | +4.4 | +5.1 | +6.3 | +4.8 | +3.9 | +5.3 | +5.1 | +6.0 | +3.8 | +5.2 | +7.4 | +6.2 | +4.6 | +5.1 |
| Ainvest-Decision-27B | +1.8 | +3.2 | +1.8 | +4.0 | +2.9 | +2.9 | +3.7 | +3.9 | +4.5 | +3.3 | +2.5 | +4.3 | +4.3 | +4.0 | +3.4 |
| Piccolo-27B | +2.6 | +3.6 | +2.9 | +5.1 | +3.0 | +3.2 | +4.4 | +3.6 | +5.6 | +3.5 | +3.4 | +5.0 | +4.1 | +3.6 | +3.8 |
| pplx-decider-v1.2 | +1.4 | +2.0 | +1.8 | +3.9 | +2.5 | +1.3 | +2.6 | +3.1 | +5.7 | +2.6 | +2.2 | +5.2 | +4.5 | +4.9 | +3.1 |
| AutoTrust-JEV-27B-v1.1 | +1.6 | +2.2 | +0.7 | +2.9 | +1.9 | +0.9 | +2.5 | +2.2 | +4.0 | +2.4 | +1.5 | +3.9 | +3.5 | +5.2 | +2.5 |
| d3-ultra | +5.4 | +6.7 | +6.1 | +8.8 | +7.7 | +6.4 | +6.8 | +7.1 | +11.1 | +7.0 | +7.0 | +9.9 | +8.8 | +15.2 | +8.1 |
| oenogarum | -0.9 | +0.4 | +0.3 | +1.5 | +0.8 | -0.1 | +1.5 | +0.7 | +1.6 | +0.9 | +0.8 | +2.4 | +1.3 | +1.3 | +0.9 |
| Turion-JEV-31B | -5.3 | -3.4 | -4.7 | -3.0 | -4.3 | -3.9 | -2.6 | -3.9 | -4.5 | -4.1 | -3.9 | -3.4 | -2.8 | -3.3 | -3.8 |
| WeMM-JEV | +2.1 | +2.9 | +2.2 | +3.6 | +2.9 | +2.5 | +3.6 | +4.2 | +4.4 | +3.1 | +2.5 | +5.6 | +4.5 | +5.5 | +3.5 |
| Cerno-27B-v1.1 | +1.8 | +2.6 | +1.6 | +3.2 | +2.4 | +2.5 | +2.0 | +3.9 | +3.9 | +2.1 | +2.4 | +4.3 | +5.0 | +5.7 | +3.1 |
| Mean | +0.7 | +1.6 | +1.0 | +2.6 | +1.5 | +1.0 | +2.2 | +2.1 | +2.8 | +1.6 | +1.5 | +3.5 | +2.9 | +2.6 | +2.0 |

（p.22, Table 19）

**Table 20（モデル×サブカテゴリの精度 %）** (p.22): 14 言語平均。サブカテゴリ: 1.1 科目知識 / 1.2 現地試験 / 2.1 因果常識 / 2.2 物語常識 / 2.3 算数推論 / 2.4 論理推論 / 3.1 NLI / 3.2 言い換え / 3.3 感情 / 4.1 読解 / 4.2 トピック分類 / 5.1 意図検出 / 5.2 検索関連性 / 6.1 ツール選択 / 6.2 ツールを呼ぶべきか / 7.1 有害リクエスト / 7.2 毒性。

| Model | 1.1 | 1.2 | 2.1 | 2.2 | 2.3 | 2.4 | 3.1 | 3.2 | 3.3 | 4.1 | 4.2 | 5.1 | 5.2 | 6.1 | 6.2 | 7.1 | 7.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | 83.1 | 85.4 | 98.4 | 99.4 | 91.4 | 79.6 | 87.5 | 90.0 | 81.1 | 97.5 | 86.1 | 91.9 | 88.5 | 93.2 | 91.4 | 87.2 | 68.8 |
| karpo-decision-31B | 82.9 | 81.9 | 98.7 | 99.2 | 94.6 | 81.2 | 82.1 | 89.6 | 80.2 | 94.9 | 90.0 | 90.6 | 89.6 | 91.4 | 88.8 | 86.0 | 70.5 |
| Copernicus-57B | 80.1 | 82.5 | 98.3 | 99.2 | 96.1 | 77.3 | 83.0 | 79.1 | 78.2 | 95.7 | 90.4 | 88.8 | 90.2 | 91.7 | 90.1 | 88.8 | 68.6 |
| Logits-Sigma-1-Duo | 80.5 | 80.9 | 98.1 | 98.9 | 92.9 | 75.5 | 83.0 | 84.9 | 78.5 | 95.0 | 89.2 | 88.8 | 90.4 | 89.3 | 91.2 | 86.0 | 69.0 |
| Copernicus-31B | 80.8 | 82.1 | 98.4 | 99.4 | 93.0 | 78.8 | 81.4 | 81.9 | 78.8 | 94.9 | 89.6 | 87.8 | 87.4 | 89.9 | 89.2 | 85.7 | 68.3 |
| FlexDM-LoRA-v2.1 | 81.6 | 82.9 | 98.7 | 99.4 | 93.1 | 76.1 | 81.1 | 85.3 | 79.1 | 94.2 | 90.0 | 87.3 | 88.9 | 89.6 | 85.9 | 83.4 | 70.7 |
| Sieve-31B-v3 | 81.3 | 82.0 | 98.6 | 99.4 | 93.1 | 76.0 | 81.0 | 84.9 | 78.0 | 94.1 | 88.4 | 87.5 | 87.7 | 90.1 | 86.4 | 86.1 | 70.6 |
| KnowLine-31B-Gen1.5 | 80.2 | 82.0 | 98.4 | 99.4 | 92.1 | 80.4 | 81.6 | 80.9 | 79.4 | 94.9 | 88.6 | 87.4 | 87.4 | 88.0 | 90.2 | 86.5 | 67.4 |
| H2O-Lightning-31B | 80.8 | 82.0 | 98.9 | 99.1 | 94.3 | 76.7 | 80.3 | 83.2 | 79.4 | 94.8 | 90.9 | 85.1 | 89.8 | 88.4 | 88.4 | 83.3 | 68.9 |
| liquamen | 79.9 | 81.5 | 98.6 | 98.9 | 91.5 | 74.8 | 80.9 | 83.0 | 77.8 | 94.4 | 91.2 | 85.3 | 89.8 | 89.6 | 89.4 | 84.5 | 69.7 |
| Jeffan-27B-1211 | 77.0 | 78.6 | 96.0 | 98.9 | 84.9 | 74.3 | 85.6 | 89.1 | 79.2 | 96.1 | 84.8 | 90.7 | 87.0 | 90.6 | 94.0 | 86.4 | 67.0 |
| eshbar-lulilla | 79.6 | 81.7 | 98.5 | 99.0 | 98.4 | 75.2 | 80.8 | 77.5 | 77.9 | 94.5 | 90.3 | 86.2 | 88.6 | 88.6 | 83.9 | 84.3 | 70.0 |
| GLiDE-27B | 79.5 | 76.8 | 95.9 | 98.6 | 89.6 | 79.2 | 80.1 | 78.5 | 77.8 | 94.3 | 89.1 | 88.6 | 90.1 | 90.9 | 90.4 | 84.8 | 68.2 |
| OneJev1.6g-31B | 80.0 | 81.0 | 98.5 | 99.4 | 87.2 | 74.5 | 83.0 | 86.4 | 79.2 | 94.6 | 92.4 | 85.5 | 89.0 | 88.5 | 77.8 | 86.1 | 69.2 |
| mammoth-1 | 78.8 | 78.4 | 96.7 | 98.9 | 93.0 | 75.0 | 81.7 | 75.1 | 75.4 | 95.4 | 87.4 | 87.6 | 88.5 | 92.3 | 90.2 | 88.0 | 68.3 |
| Logits-Sigma-1 | 79.1 | 80.4 | 98.1 | 99.0 | 90.0 | 74.1 | 80.4 | 83.1 | 79.0 | 93.6 | 90.1 | 86.3 | 89.6 | 87.4 | 82.6 | 83.0 | 70.3 |
| Ainvest-Decision-27B | 74.3 | 76.9 | 95.4 | 98.6 | 81.9 | 69.1 | 82.6 | 92.0 | 79.0 | 93.9 | 89.0 | 90.2 | 86.6 | 91.6 | 92.7 | 84.0 | 68.0 |
| Piccolo-27B | 76.8 | 77.8 | 98.1 | 98.9 | 87.1 | 76.3 | 80.3 | 78.9 | 77.1 | 95.0 | 87.2 | 87.6 | 87.6 | 89.0 | 91.6 | 86.4 | 68.2 |
| pplx-decider-v1.2 | 74.2 | 75.2 | 95.9 | 98.6 | 86.6 | 69.6 | 83.9 | 90.0 | 78.4 | 93.4 | 88.1 | 89.9 | 88.9 | 90.1 | 88.1 | 83.6 | 67.4 |
| AutoTrust-JEV-27B-v1.1 | 76.6 | 76.1 | 96.0 | 98.3 | 90.4 | 68.6 | 83.6 | 84.4 | 78.4 | 93.5 | 89.7 | 87.2 | 87.5 | 88.6 | 85.5 | 84.8 | 67.9 |
| d3-ultra | 75.7 | 75.5 | 95.5 | 98.2 | 88.9 | 71.1 | 82.4 | 85.2 | 77.6 | 93.4 | 87.4 | 86.8 | 89.2 | 87.1 | 89.6 | 84.3 | 68.3 |
| oenogarum | 79.6 | 80.4 | 98.6 | 99.1 | 89.8 | 73.7 | 80.4 | 82.9 | 77.8 | 93.4 | 91.0 | 85.0 | 89.6 | 87.7 | 73.1 | 83.6 | 70.2 |
| Turion-JEV-31B | 81.9 | 82.5 | 98.5 | 99.3 | 79.9 | 77.5 | 82.7 | 82.8 | 77.4 | 94.1 | 89.9 | 87.4 | 87.7 | 88.8 | 74.3 | 81.9 | 68.6 |
| WeMM-JEV | 76.5 | 76.1 | 95.6 | 98.3 | 88.2 | 70.2 | 82.5 | 85.6 | 77.2 | 93.0 | 88.9 | 88.6 | 87.4 | 89.3 | 79.8 | 84.4 | 68.4 |
| Cerno-27B-v1.1 | 75.1 | 75.6 | 96.0 | 97.8 | 85.2 | 69.1 | 79.7 | 77.8 | 75.4 | 92.6 | 89.7 | 82.7 | 85.6 | 85.4 | 88.6 | 78.4 | 65.8 |
| Mean | 79.0 | 79.8 | 97.5 | 98.9 | 90.1 | 75.0 | 82.1 | 83.7 | 78.3 | 94.4 | 89.2 | 87.6 | 88.5 | 89.5 | 86.9 | 84.9 | 68.7 |

（p.22, Table 20）

**Table 21（モデル×サブカテゴリの ECE %）** (p.23): 14 言語平均。サブカテゴリは Table 20 と同じ。

| Model | 1.1 | 1.2 | 2.1 | 2.2 | 2.3 | 2.4 | 3.1 | 3.2 | 3.3 | 4.1 | 4.2 | 5.1 | 5.2 | 6.1 | 6.2 | 7.1 | 7.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jeffan-31B-1710 | 8.3 | 7.9 | 2.0 | 1.0 | 5.3 | 10.4 | 6.8 | 5.7 | 9.1 | 3.2 | 9.1 | 5.2 | 9.2 | 4.5 | 7.0 | 9.4 | 15.1 |
| karpo-decision-31B | 8.6 | 10.3 | 1.8 | 0.9 | 3.9 | 9.1 | 11.0 | 8.3 | 12.8 | 3.9 | 6.7 | 6.9 | 8.2 | 6.1 | 9.0 | 11.3 | 15.5 |
| Copernicus-57B | 8.7 | 9.8 | 3.6 | 2.2 | 7.6 | 9.9 | 8.6 | 9.7 | 9.3 | 4.8 | 7.6 | 9.9 | 9.4 | 9.7 | 9.2 | 6.2 | 13.5 |
| Logits-Sigma-1-Duo | 10.7 | 9.8 | 3.6 | 2.6 | 10.3 | 10.4 | 9.1 | 7.1 | 9.6 | 5.2 | 10.1 | 8.7 | 9.0 | 7.8 | 7.8 | 7.9 | 13.3 |
| Copernicus-31B | 9.9 | 9.0 | 4.8 | 3.0 | 7.4 | 10.0 | 10.3 | 7.6 | 9.7 | 5.5 | 11.1 | 7.5 | 10.0 | 6.9 | 11.1 | 7.3 | 14.9 |
| FlexDM-LoRA-v2.1 | 13.8 | 11.0 | 5.4 | 5.5 | 16.8 | 9.0 | 7.6 | 7.2 | 10.0 | 10.2 | 12.0 | 7.6 | 10.2 | 8.2 | 13.0 | 9.3 | 14.0 |
| Sieve-31B-v3 | 8.1 | 9.5 | 2.1 | 1.2 | 5.0 | 10.8 | 9.2 | 7.5 | 11.6 | 4.6 | 6.7 | 7.4 | 8.8 | 6.0 | 11.1 | 9.9 | 11.6 |
| KnowLine-31B-Gen1.5 | 7.8 | 8.3 | 3.5 | 2.3 | 6.3 | 8.6 | 9.3 | 7.8 | 9.7 | 4.8 | 8.9 | 8.3 | 8.4 | 7.3 | 8.3 | 7.1 | 15.7 |
| H2O-Lightning-31B | 8.0 | 9.5 | 1.9 | 1.8 | 12.5 | 10.7 | 13.8 | 13.0 | 13.7 | 4.4 | 5.1 | 10.7 | 8.9 | 13.8 | 8.0 | 12.5 | 13.9 |
| liquamen | 9.1 | 9.7 | 2.3 | 1.8 | 11.1 | 11.1 | 10.8 | 8.4 | 10.2 | 4.3 | 5.7 | 7.4 | 7.8 | 7.0 | 9.6 | 8.5 | 12.4 |
| Jeffan-27B-1211 | 9.3 | 9.4 | 3.1 | 1.4 | 7.6 | 10.6 | 8.0 | 5.7 | 8.9 | 2.8 | 7.3 | 5.4 | 7.3 | 5.6 | 7.6 | 7.9 | 13.9 |
| eshbar-lulilla | 9.9 | 9.0 | 2.1 | 1.6 | 2.0 | 10.7 | 10.9 | 10.0 | 11.2 | 4.1 | 5.2 | 8.2 | 8.3 | 8.1 | 9.8 | 9.8 | 11.3 |
| GLiDE-27B | 9.1 | 10.2 | 2.8 | 1.6 | 8.4 | 10.3 | 9.5 | 16.4 | 8.4 | 4.1 | 6.1 | 6.9 | 7.3 | 5.6 | 6.2 | 11.6 | 14.9 |
| OneJev1.6g-31B | 8.7 | 11.6 | 1.6 | 0.9 | 6.4 | 14.0 | 8.7 | 9.2 | 11.8 | 4.3 | 6.4 | 9.0 | 9.1 | 7.3 | 14.6 | 9.8 | 13.6 |
| mammoth-1 | 7.9 | 10.5 | 3.9 | 2.1 | 6.0 | 11.0 | 9.3 | 11.8 | 12.2 | 3.9 | 7.8 | 7.3 | 11.1 | 6.3 | 6.2 | 7.0 | 13.0 |
| Logits-Sigma-1 | 9.3 | 11.1 | 1.8 | 1.8 | 6.7 | 14.0 | 10.4 | 10.3 | 12.1 | 4.4 | 5.7 | 8.3 | 8.7 | 7.4 | 12.2 | 13.5 | 15.3 |
| Ainvest-Decision-27B | 10.4 | 10.3 | 3.3 | 1.6 | 7.6 | 14.2 | 8.9 | 6.2 | 7.6 | 4.5 | 6.8 | 6.0 | 11.0 | 6.4 | 5.2 | 11.9 | 13.1 |
| Piccolo-27B | 9.3 | 10.8 | 2.7 | 1.8 | 6.8 | 10.4 | 8.6 | 12.2 | 13.8 | 4.1 | 6.9 | 8.5 | 10.4 | 7.2 | 6.0 | 7.6 | 15.0 |
| pplx-decider-v1.2 | 10.6 | 11.5 | 3.1 | 1.3 | 7.3 | 14.9 | 8.8 | 7.1 | 8.8 | 4.8 | 7.4 | 6.1 | 9.0 | 6.1 | 9.2 | 12.0 | 13.2 |
| AutoTrust-JEV-27B-v1.1 | 9.5 | 10.5 | 3.1 | 1.6 | 6.5 | 14.0 | 8.3 | 7.8 | 8.4 | 4.5 | 6.4 | 7.2 | 9.3 | 6.5 | 7.7 | 10.8 | 13.2 |
| d3-ultra | 11.2 | 13.2 | 3.3 | 1.9 | 6.5 | 16.8 | 13.1 | 12.6 | 15.0 | 5.2 | 8.9 | 10.4 | 8.4 | 9.1 | 8.5 | 14.4 | 17.3 |
| oenogarum | 8.9 | 10.0 | 2.2 | 1.7 | 14.5 | 10.6 | 9.0 | 8.4 | 9.2 | 4.5 | 6.0 | 8.8 | 7.7 | 7.3 | 12.3 | 8.7 | 12.3 |
| Turion-JEV-31B | 14.6 | 10.6 | 6.3 | 5.6 | 8.1 | 14.2 | 10.4 | 8.7 | 9.2 | 6.5 | 11.8 | 8.2 | 8.3 | 8.3 | 13.0 | 8.0 | 13.6 |
| WeMM-JEV | 10.1 | 10.4 | 3.1 | 2.2 | 7.8 | 14.6 | 9.2 | 8.5 | 8.8 | 4.7 | 6.3 | 7.1 | 10.4 | 7.2 | 11.0 | 11.4 | 11.9 |
| Cerno-27B-v1.1 | 10.0 | 10.6 | 4.7 | 3.6 | 7.1 | 13.5 | 8.4 | 12.8 | 10.1 | 5.5 | 6.8 | 9.8 | 8.6 | 6.8 | 6.8 | 11.9 | 13.9 |
| Mean | 9.7 | 10.2 | 3.1 | 2.1 | 7.8 | 11.7 | 9.5 | 9.2 | 10.4 | 4.8 | 7.6 | 7.9 | 9.0 | 7.3 | 9.2 | 9.8 | 13.8 |

（p.23, Table 21）

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 非英語での平均精度低下 | -3.5 点（95% CI [-4.0, -3.0]） | 25 モデル×13 言語・並列項目 | p.3 |
| 精度低下の範囲 | Malay -1.6 〜 Tamil -7.8 | 言語別平均 | p.3, Table 1 |
| 平均確信度低下 | -1.8 点 | 同上 | p.3, Table 1 |
| 平均 Gap | +1.6（95% CI [+1.2, +2.2]） | 325 ペア | p.4 |
| Gap が正のペア | 301 / 325 | 全モデルで正: Arabic・Swahili・Thai | p.4 |
| 英語より精度が低いペア | 325 / 325（うち CI が 0 を除外するのは 304） | 13 言語全てで CI が 0 除外 | p.2, p.3 |
| 英語 95% 閾値の Tamil 精度 | 90.0% | 受理回答の精度、カバレッジ 80% | p.3, Table 1 / p.5 |
| 英語 95% 閾値の Swahili 精度 | 90.6% | 同上 | p.3, Table 1 |
| ECE（英語→Swahili・Tamil・Thai） | 7.2% → 9.5%・9.5%・9.8% | 全項目、マクロ平均 | p.4, Table 18 |
| AUROC（英語→平均／Tamil） | 88.9 → 86.7 / 89.5 → 85.3 | 確信度による正誤分離 | p.5, Table 10 |
| 再閾値化のカバレッジ | 85%（英語）→ 73%（全体）・60%（Tamil） | 95% 精度を回復 | p.5, Table 10 |
| 温度スケーリング（500 件）の ECE | 4.1% → 2.9% | 言語ごと・プール ECE | p.5, Table 13 |
| 精度損失の分散説明率 | 言語 60%・ベース 34%・ベース内 3% | ネスト ANOVA | p.5 |
| Gap の分散説明率 | 言語 42%・ベース 20%・ベース内 22%・残差 16% | 同上 | p.5 |
| Qwen3.8 ベースの Tamil 損失 | 13.6〜17.8 点（他 17 モデルは 2.9〜5.7） | 8 モデル、重なりなし | p.5, Table 15 |
| Qwen3.8 グループの Tamil 平均 | -15.4（Gemma 4 -4.0・Qwen3.5 -4.6・アンサンブル -4.5） | ベース別平均 | p.15, Table 9 |
| 未チューニングの Tamil 損失 | Gemma 4 -3.9 / Qwen3.8 -21.4 / Qwen3.5 -16.3 | ゼロショット | p.7, Table 3 |
| ボード順位との相関 | Spearman ρ=0.67 | 14 言語精度 | p.5 |
| LLM 翻訳 vs 人間翻訳 | 全 23 ペアで LLM 版が高い（12 が有意） | XNLI・Belebele の同一項目 | p.6, Table 12 |
| Belebele の正答率 | 94.1%（人間）→ 97.7%（LLM）、英語 98.8% | 13 言語平均 | p.6, Table 12 |
| XNLI の正答率 | 81.2%（人間）→ 87.1%（LLM）、英語 91.2% | 10 言語平均 | p.6, Table 12 |
| 翻訳由来別 ΔAcc | 人間 -4.1 / 作者 MT -5.3 / LLM -0.6 | 25 モデル×13 言語 | p.7, Table 2 |
| Qwen3.8 の Tamil 損失（学習言語を増やす） | -19.6 → -16.6 → -14.4 | English-only → 11 言語 → 13 言語 | p.7, Table 3 |
| Tamil データ 2,000 / 8,000 件 | -13.9 / -11.9 | Qwen3.8、English-only は -19.6 | p.8, Table 4 |
| 英語のみデータの Tamil 算数 | 55.7% → 84.3% | Tamil タスクデータなし | p.8, Table 5 |
| 英語検索データの副作用 | Tamil 検索 93.7% → 67.0% | 退行 | p.8, Table 5 |
| full-parameter 対 LoRA | 80.6% 対 80.5%（学習率 1e-6）、73.9%（1e-5） | Qwen3.8 非英語精度 | p.7, Table 11 |
| 学習データ | 766,619 件のプールから 24,000 件・LoRA 750 ステップ | rank 16・lr 1e-4 | p.7, p.24 |

## 未収録数値と理由

- 参考文献（p.9〜p.11）の巻号・ページ範囲・年号・arXiv 番号: 研究内容ではない書誌情報のため。
- Figure 1・Figure 2・Figure 4・Figure 5・Figure 6 のヒートマップ・散布図内の個別セルの値: 図中の数値は OCR 対象外で、判読できたカテゴリ見出し値（Figure 2）と Figure 3 の数値のみ転記した。モデル×言語×カテゴリの精度損失マトリクス（Figure 6）の個別値は本稿に転記していない。Figure 2・Figure 6 に対応する言語別・モデル別の値は Table 1・Table 9・Table 15・Table 16 に含まれる。
- Table 22 の Weights revision（12 文字のハッシュ）は転記済み。コミットハッシュ f8552a13b643 は Citation に記載。
- 謝辞・助成の記載: 本文に該当記載がなく、収録対象なし。

## What it changes in the wiki

- **中華系モデル（Qwen3.8 / Qwen3.5）の多言語弱点の一次根拠**: Qwen3.8 27B 系は Tamil の損失が Gemma 4 系より桁違いに大きく（未チューニング -21.4 対 -3.9）、原因は post-training でなく事前学習側にある (p.7, Table 3)。Qwen3.5 系も Tamil -16.3 だが、公開 2 モデルはほぼ回復している（-4.6）。Qwen3.8 系を多言語・低資源言語向けに選ぶ判断材料として [[wiki/entities/qwen3-5]] などの Qwen 系ページに追記できる。
- **[[wiki/concepts/alignment|アライメント]]・ガードレール評価**: 有害リクエスト・毒性判定の言語別劣化（RTP-LX は人間翻訳 Swahili -37 点・Thai -20 点、p.6）と、英語閾値が低資源言語で崩れる事実は、safety classifier の多言語運用リスクとして threads / concepts に反映する価値がある。
- **評価手法（ablation 的知見）**: LLM 翻訳テストセットが多言語ギャップを過小評価する (p.6, Table 12) という結果は、多言語ベンチマーク構築・MGSM/XNLI 系評価の信頼性に関する既存ページへ接続できる。
- **学習手法の知見**: 英語タスクデータの言語間転移・対象言語データ約 2,000 件で効果が飽和・full-parameter は LoRA を上回らない (p.7, p.8)。[[wiki/concepts/midtraining|midtraining]] / 多言語 post-training 関連ページの補足になる。

## Connections

- [[wiki/entities/qwen3-8]] --- Qwen3.8 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]
- [[wiki/entities/qwen3-5]]（Qwen3.5 系ベースの Tamil 弱点と公開モデルでの回復）
- [[wiki/concepts/lora]]（制御付き fine-tune の手法）
- [[wiki/concepts/alignment]]（安全分類器の多言語劣化）
- [[wiki/sources/zuse-a-decision-model-for-european-languages]]（欧州言語向け decision model）
- [[wiki/sources/this-that-model-1-0-a-typed-decision-model-that-decides-in-30-ms-for-a-millionth-of-a-cent]]（decision model の別例）
- [[wiki/sources/evaluating-decision-models-for-text-annotation-in-computational-social-science]]（decision model の評価）

> Full text: [[raw/papers/Lost_in_Translation_Not_in_Confidence_Benchmarking_and_Calibrating_Multilingual_Decision_Models]]
