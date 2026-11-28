---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/AliceAI_Foundation_80B_A3B_Base.pdf
sidecar: raw/papers/AliceAI_Foundation_80B_A3B_Base.md
tags: [paper, moe, linear-attention, pretraining, data-augmentation, scaling-law, muon, agentic, russian]
confidence: high
---

# AliceAI-Foundation-80B-A3B-Base

## Citation

- **タイトル**: AliceAI-Foundation-80B-A3B-Base（A Technical Report）
- **著者**: Alice AI Team（Yandex）。全著者と担当は Appendix A に記載（評価・分析、データ整備とモデル開発、モデルアーキテクチャ、推論基盤の4グループ）(p.1, p.43)
- **発表**: 2026-11 / arXiv tech report
- **arXiv**: 2611.34529
- **URL**: https://arxiv.org/abs/2611.34529
- **モデル**: https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/blob/main/README_en.md (p.1)
- **ベンチマーク**: WikiWebFacts（https://huggingface.co/datasets/yandex/WikiWebFacts/blob/main/README_en.md）、HardMultiQA（https://huggingface.co/datasets/yandex/HardMultiQA/blob/main/README_en.md）(p.1)
- **OCR 方式と補正**: pdf-ocr レイアウトモード（PP-DocLayoutV3 + GLM-OCR）で取得済みのサイドカーを使用。要直読ページは 0 件のため PDF 原本での補正は行っていない。図中の数値は OCR 対象外だが、主結果に関わる Figure 1・4・17・18・19・21 と p.3 の要約図の値は PDF 画像で確認して本文に転記した（曲線・棒のプロット値である Figure 6・7・8・14・16 などは未転記）。
- **注記**: 論文は Apache 2.0 で重みを公開したと述べる (p.1)。ただし公開されるのは推論段階の後（reasoning stage 後）のチェックポイントのみで、中間チェックポイントは比較用にのみ使用 (p.5)

## Summary

Yandex が Alice AI アシスタント向けの統一推論モデルの一環としてゼロから学習した MoE 言語モデル。総パラメータ 80B・トークンあたり活性約 3B で、Kimi Delta Attention（KDA）と full attention を組み合わせ、Attention Residuals（AttnRes）と Muon を用いる (p.1)。一般事前学習 17.5T トークン、2 段のコンテキスト拡張、推論・エージェント用の最終段という 4 段で学習する (p.1, p.12, Table 5)。ロシア語の事実知識ベンチ WikiWebFacts で 86.5%、HardMultiQA で 67.9% を記録し、DeepSeek-V4-Flash-Base（284B-A13B）の 83.2% / 65.4%、Nemotron-3-Super-120B-A12B-Base の 72.8% / 54.5% を上回る (p.1, Table 1)。ゼロショット推論では IMO-AnswerBench pass@8 が 88.7%、LiveCodeBench v5-v6 pass@8 が 82.9% (p.1, Table 2)。ただしこのゼロショット比較の相手は Qwen3.5-35B-A3B-Base と Nemotron-3-Super-120B-A12B-Base の 2 モデルのみで、DeepSeek-V4-Flash-Base はスコアがゼロ近傍で除外され、GLM-4.5-Air はこの設定で大きく劣るため比較に含まれておらず、Codeforces CPP pass@8 は Qwen3.5（73.7）が本モデル（68.9）を上回る (p.4, Table 2, p.11)。事実系 2 ベンチ以外では、TriviaQA・EduBench English・EGE CoT・MMLU-Pro CoT・SuperGPQA CoT・BigCodeBench・LongMemEval 128k などで他モデルまたは前作が上回り、全般に首位というわけではない (p.3, p.4, Table 1)。論文の大部分は、データ整備（事実知識・数学・コード・STEM の選別と拡張）、MoE 活性の安定化（MoE 出力への Z-loss）、スケーリング則による LR・バッチ選定における検証データの影響、推論段とエージェントデータ（事前学習段階でのツール利用軌跡）の効果の記述に充てられている (p.2, p.42)。

## Key claims

### 何が新しいか（核心）

- **ゼロから学習した 80B-A3B の公開ベースモデル**。前作の独自モデル Alice AI LLM 235B Base は Qwen3-235B-A22B の継続事前学習で作られたのに対し、今回は初期化から学習している。開発期間は、コーパスの作り直し・アーキ比較・ハイパラ調整・推論およびエージェント用データ準備を含めて約 6 か月 (p.2)。前作と比べ総パラメータは約 3 分の 1、活性パラメータは約 7 分の 1 (p.2)。
- **逐次アブレーションによる寄与の定量化**。各構成を 2T トークンずつゼロから学習し、Qwen3-Next ベースラインに対してデータ → アーキテクチャ → ハイパラの順に変更を累積して効果を測る (p.2, p.13)。効果のなかった実験も報告する (p.2)。
- **検証損失はダウンストリーム順位の予測に不適**。保持コーパス上の検証損失と下流スコアの順位一致率はわずか 42%。コード・ベンチマーク・Web の選定検証セットでは 87〜94% に上がる (p.20, Table 10)。
- **スケーリング則予測の LR で生じた MoE 活性の暴走を、MoE 出力への Z-loss で抑える**。Gated RMSNorm（約 5% の学習速度低下）より安価で性能劣化がない (p.14)。
- **事実知識を独立した成分として扱うデータ戦略**。Web の事実文書の再現率改善（8B 分類器と 95% 再現のカスケード）と、データ拡張（文脈付き書き換え・文体変換・QA）が事実系の主な向上要因 (p.28)。短い継続事前学習で効いた拡張が、長い事前学習ではそのまま効かなかったことも記す (p.22, p.27)。
- **推論データを最終段に集中させる**。一般混合に混ぜるより最終段に集中する方が大幅に有効。推論データのみではエージェント性能が不足し、事前学習への AWM・GEM 型ツール利用軌跡の追加が SFT・RLVR 後の性能を改善する (p.35, p.38, p.39)。
- **ロシア語向けベンチマーク 2 種の公開**（WikiWebFacts・HardMultiQA）と評価プロトコル (p.1, p.5)。

### 手法

#### モデル構成

- MoE [[wiki/concepts/transformer|Transformer]]。総 80B・活性約 3B。48 ブロック、隠れ次元 2048、[[wiki/concepts/multi-token-prediction|multi-token-prediction]]（MTP）層 1 つ (p.12)。
- 各 MoE 層は 512 ルーテッドエキスパートのうち 10 を選択、共有エキスパート 1。ルーティングは DeepSeek-V3 の auxiliary-loss-free バランシング (p.12)。
- 48 層の attention のうち 36 層が KDA、12 層が full attention。KDA 3 層ごとに full attention 1 層 (p.12)。
- Attention Residuals（AttnRes）が通常の残差加算を、深さ方向の学習重み付けに置き換える (p.12)。

#### 学習 4 段（Table 5）

| パラメータ | General | 32K extension | 256K extension | Reasoning |
|---|---|---|---|---|
| Training tokens | 17.5T | 50B | 240B | 280B |
| Learning rate | 8.2e-4 | 4.1e-05 | 4.1e-05 | 4.1e-05 |
| Batch tokens | 33M | 16M | 16M | 16M |
| Context tokens | 8192 | 32768 | 262144 | 131072 |

（p.12, Table 5）

- 32K 段を延ばしても長文脈ベンチは大きく改善しなかったため、拡張予算の大半を 256K 段に割り当てた (p.12)。
- 最終段では文脈を 256K から 128K に落として計算を節約。長い推論軌跡を持つ高品質例は少なく、最長の軌跡はノイズや冗長な手順を含みやすいため、128K で有用な例の大半を収容し、余った予算でより多くの例を学習する (p.12)。

#### 4.2.1 MoE 活性の安定化

- スケーリング則予測の LR での予備実験で、損失の急上昇と MoE down-projection 出力の急成長が発生。小さいモデルでは再現せず、幅とルーティング top-k を保ったまま層数を減らすと再現した (p.14)。
- **ルーティングと clipped SwiGLU**: ST-MoE の router-logit Z-loss と、DeepSeek-V3 の動的バイアス（補助損失の代替）を試したが不安定性は解消せず。ただし DeepSeek ルーティングはベンチ性能を改善したので採用。GPT-OSS の hard-clipped SwiGLU は、閾値を超えた値の導関数がゼロとなり、MLP 入力射影への勾配を遮断するため性能が下がり不採用 (p.14)。
- **Gated RMSNorm**（Qiu らに従う）: 正規化後に特徴ごとのスケーリングを明示的にかける。式 (1) は y' = σ(W_up(swish(W_down(y)))) ⊙ y (p.14)。KDA の更新は単位 L2 ノルムのキーを前提とするため、KDA と full attention 層の query/key 正規化には適用せず、それ以外のすべての正規化に適用。活性の大きさは減ったが外れ値は残った。元論文の推奨どおり SwiGLU を GLU に置き換えると活性は安定したがベンチ性能が低下。Gated RMSNorm と AttnRes の併用は性能を落とさず活性を安定化させたが、追加射影により学習が約 5% 遅くなった (p.14)。
- **MoE 出力への Z-loss（採用）**: 活性成長を抑え (Figure 7)、その後の損失スパイクを防ぐ (Figure 8)。ベンチ劣化なし、Gated RMSNorm のような追加オーバーヘッドなし (p.14)。
  - トークン i について z_i = logsumexp(x_i) = log Σ_j exp(x_ij)（式 2）。補助損失は L_z(x) = (1/B) Σ_i z_i^2（式 3）。トークン平均のあと MoE 層平均をとり、λ_z を掛けて主目的に加える。L_total = L_main + λ_z L_z（式 4）(p.15)。
  - 勾配は ∂L_z/∂x_ij = (2/B) z_i [[wiki/concepts/softmax|softmax]](x_i)_j（式 5）(p.16)。softmax 項が大きい値の成分に勾配を集中させ、logsumexp を支配する正の外れ値を抑える。大きな負の活性は直接は制約されず、共有重みや入力を通じて間接的に変化しうる。この損失に関わる演算はすべて float32 で計算 (p.16)。

#### 4.2.2 Muon

- Muon は行列パラメータ向けオプティマイザで、勾配からモーメンタムを計算し、Newton-Schulz 反復でモーメンタム行列を近似的に直交化する。AdamW の要素ごとの更新とは異なる。先行研究は、計算最適の設定で AdamW のおよそ半分の学習 FLOPs で同等性能と報告する [26]。一方で直交化は各ステップに計算と通信を追加する (p.16)。
- FSDP では行列が複数ランクに分散しているが、直交化には行列全体が必要。シャードごとに独立に Newton-Schulz を適用しても全行列の直交化とは等価でない (p.16)。
- 実装: 作業単位を作る（MoE テンソルはエキスパート軸で分割、他の 2 次元重みは 1 行列を 1 単位）。直交化コストを行列次元から見積もり、longest-processing-time（LPT）スケジューリングで、高コストの単位から順に最も負荷の低い計算グループへ割り当てる。グループは GPU 間で負荷が均衡したステージを成す。各行列にはオーナー GPU を割り当て、ローカルシャードを通信バッファに詰めてオーナーで元の順序に再構成する。ステージ内で、モーメンタムシャードをオーナーに集約 → 直交化 → 元の FSDP シャード境界で分割 → 元のランクに返却する (p.16, Figure 9)。
- ステージはパイプラインを成し (Figure 10)、あるステージの Newton-Schulz 計算が、次ステージの gather と前ステージの更新返却と重なる。ウォームアップ後は通信と計算がほぼ並行する。最終学習で optimizer step の時間が約半分になった (p.17)。

#### 4.2.3 Kimi Delta Attention

- Full attention は KV キャッシュがコンテキスト長に比例して増える。KDA [27] を full attention と 3:1 の層比で組み合わせる。KDA は履歴を固定サイズ状態に圧縮するため、状態メモリはコンテキスト長で増えない (p.17)。
- KDA は新トークンごとに、そのキーに対応する値を取り出し、新しい値と比較して差分を状態に書き込む。状態を置き換えずに逐次修正し、古い情報は減衰させる。Qwen3-Next の Gated DeltaNet が attention ヘッドごとに 1 つの減衰係数を持つのに対し、KDA は状態行列の行ごとに別の係数を持ち、選択的な保持と忘却が可能 (p.17)。
- 5-15B モデルの実験で、Gated DeltaNet を KDA に置換すると、損失が約 0.02 低下し、数学が約 2〜6 pp、MMLU-Pro CoT が 5 ポイント、教育タスクと情報抽出が 2〜4 ポイント向上した (p.17)。

#### 4.2.4 Attention Residuals

- AttnRes [28] は残差加算を、過去の層出力の重み付き和に置き換える。重みはトークンごとに、学習済み pseudo-query と深さ方向 softmax で計算し、重み計算の前に表現を RMS 正規化して生のノルムが重みを決めないようにする (p.17)。
- 本モデルの RMSNorm は特徴ごとの学習スケールベクトル γ を持つ。これによりキーのノルム差が再導入されうるが、Wang らが論じるように、表現力を増やさなくてもパラメータ化の追加が最適化を改善しうる。実験でこのスケールが性能を改善したため維持した (p.17)。
- Full AttnRes は過去全層の個別出力に注意を向ける。本モデルは **Block AttnRes（ブロックサイズ 8 層）**を採用。attention モジュールと MoE モジュールをそれぞれ 1 層と数えるため、1 AttnRes ブロックは 4 Transformer ブロックに相当する。ブロック内の出力は部分和に累積され、後続の各層はこの部分和と、先行ブロックの完成表現に注意を向ける。カーネルが読む表現の数とメモリトラフィックが減る (p.18)。
- **アクティベーション・チェックポイントの工夫**: チェックポイント境界を AttnRes 演算に揃えて冗長な保存テンソルを避ける。Transformer ブロックの入力活性を保持し内部活性を逆伝播で再計算する場合のメモリを 1× とすると、素朴な Full AttnRes は入力チェックポイント + attention 出力 + MoE 出力の 3 テンソル/ブロックで 3× (Figure 11)。チェックポイント境界を MoE 後の AttnRes 演算の直前に移すと、MoE 出力が次セグメントのチェックポイントを兼ね、AttnRes の結果は再計算されるため、保存活性は 2× になる (Figure 12)（p.18, p.19）。
- Block AttnRes でも、Transformer ブロック境界で AttnRes 演算の前に現在の部分和を保存する。AttnRes ブロックの終端ではその和が最終表現を兼ねるため追加コピーは不要。attention 出力は再計算され、保存活性は 1× に保たれる。ブロックを大きくするとメモリトラフィックはさらに減るが、このチェックポイント方式では保存活性はこれ以上減らない。推論のプリフィル時の一時表現も減る (p.19)。
- 5-15B モデルで Block AttnRes は損失を約 0.017 下げ、ロシア語と英語の MMLU-Pro CoT を約 3 ポイント、英語 GSM8K CoT を 4.9 ポイント、いくつかの教育ベンチを 4〜5 ポイント改善した (p.19)。

#### 4.3 ハイパラ選定のスケーリング則

- 約 5B と 10B の総パラメータのモデルを 100B〜600B トークンで学習する小規模実験から、パラメータ数 N とトークン予算 D の関数として最適学習率 lr_opt(N,D) と最適バッチサイズ bs_opt(N,D) を推定する。各 (N,D) で損失曲面 loss(lr,bs) を当てはめ最小点を求める (p.19)。
- 当てはめた則は、損失を測るデータセットと関数形に強く依存する。確認した公開レポートのうち、最適 LR の明示式を出していたのは Laguna 技術レポート [30] のみ。Laguna も本モデルも Muon だが、Laguna は WSD スケジュール、本モデルは linear スケジュール。近似比較のため Laguna の予測 LR を 2 倍にしたが、これは 2 つのスケジュール間の一般的な換算ではない (p.19, p.20)。

Table 8 | バッチ 33M トークンでの予測 LR。WSD→linear 換算は近似。

| モデル | オプティマイザとスケジュール | バッチ 33M での予測 LR |
|---|---|---|
| Laguna | Muon+WSD | 1.6e-4; linear 換算後は約 3.2e-4 |
| Ours, original validation set | Muon+linear | 5.1e-4 |
| Ours, revised validation sets | Muon+linear | 8.2e-4±2.1e-4 |

（p.20, Table 8）

- 換算後でも本モデルの最適 LR 予測は高く、検証データの選択も予測最適値を大きく変える (p.20)。

#### 5 以降: データ構成と構築パイプライン

- **コーパス構成**: 自然・半合成・完全合成データの混合。自然源は Web ページ、公開ソースコード、書籍、科学論文、ニュース、多言語データ、公開データセット、法令・臨床ガイドライン・医学教科書などのドメイン資源、OCR で抽出した PDF・DjVu のテキスト。半合成は拡張された Web ページと、既存ソースの問題に対する生成・修正済みの解答。完全合成はゼロから生成したタスクと解答。パース・重複排除・評価ベンチマークのフィルタを通す (p.21, Figure 13)。
- ベースライン混合は YandexGPT 5 Base 用コーパスを土台にし、Alice AI LLM 235B Base 用に開発した収集・生成・整備手法で拡張・改良した。235B Base は Qwen3-235B-A22B の継続事前学習で、今回のゼロからの学習より使用トークンが大幅に少なく、短い走りで効いた手法が長い走りで必ずしも効かなかった（6.4 の事実データ拡張が一例）。データ選別・生成・拡張を全規模事前学習に適応させることが主要課題だったと述べる (p.22)。
- **Web データ (5.2)**: 自社クローラーで収集。Yandex の検索インデックスからロシア語・英語文書と、ユーザークエリに対する Yandex 検索の返却ページを選ぶ。内製パーサーで Markdown に変換。品質フィルタは CPU 上の軽量 DSSM 分類器、0.5B encoder-decoder、一部の部分集合には YandexGPT 5 Lite Base ベースの 8B モデルというカスケード。数学・コード・教育・科学・事実知識の部分集合を個別に構築し、人手ラベルで学習した分類器が教育・科学コンテンツを選んで数兆トークンを得る。事実知識は別のニューラル分類器カスケードで文書を選び、拡張に回す (p.22)。
- **長文脈データ (5.3)**: 256K への拡張と最終段の 128K に向け、自然な長文書は少ないため合成長文脈データに強く依存。公開書籍に加え、書籍全体から情報を集めて結合する必要がある質問、スプレッドシート等の長い構造化入力への QA、近接した用語を含む医療・法律文書集合への QA、検索で取得した文書を文脈に与えるマルチホップ検索タスクを含める (p.23)。
  - 文書根拠付き QA のみだと、供給文書に過度に依存してしまう。検索を使うアプリでは、取得文書に無関係情報が多く含まれるためリスクとなる (p.23)。
  - 診断ベンチを作成し、事実質問に答えを含まない妨害文書を加えて、追加の有無で同一質問の性能を比較 (Figure 14)。理想的には根拠のない文書を足しても精度は下がらないはず (p.23)。
  - 合成長文脈データの追加で標準の長文脈ベンチは改善したが、診断ベンチでは無関係文書の導入によりコンテキスト無し評価に比べスコアが 30〜40% 低下した。無関係文脈つき QA 例で学習すると、この相対低下が 10% に縮んだ (p.23)。
- **数学データ (5.4)**: 選別した数学 Web 文書、その拡張版、合成の問題解答の組み合わせ。公開データセット UltraData-Math と Nemotron-CC-Math-v1 [32, 33] と比較。数学 Web データと拡張版の双方、および合成解答が、事前学習実験で数学ベンチを改善した。合成解答は YandexGPT 5 Lite Base と同様のアプローチ (p.23, p.24)。
- **コードデータ (5.5)**: コード Web データ（6.9）に加え、LLM 品質フィルタで選んだ GitHub リポジトリのコード（広く使われるライブラリや著名な OSS）と、合成プログラミング問題の解答（7.2.2）を含む (p.24)。

#### 6 ドメイン別データ構築

- 6 章の方法は当初、Alice AI LLM 235B Base の短い継続事前学習向けに開発し、ロシア語ブログで概説したもの。本論文で全体を詳述し、長い事前学習向けの適応を説明する (p.24)。拡張の中心原則は [[wiki/entities/kimi-k2|Kimi K2]] 技術レポート [34] と共通で、事実内容を保ったまま同じ知識を多様な形で提示し、同一テキストを繰り返し学習しない (p.24)。
- **6.1 事実知識の獲得**: 事実知識は事前学習で多くが獲得され、後から埋めるのは計算予算上難しい。Gekhman らは、SFT で未知の事実は既知の事実より学習が遅く、新事実の集中的な学習は幻覚頻度を増やしうると報告する。そのため事実知識をベースモデルの中核能力と位置づけ、固定のトークン予算でコーパスの関連事実のカバレッジと、モデルがそれを学ぶ能力の双方を改善することを狙う (p.24)。
- **6.2 コーパスのカバレッジ欠落の調査**: 事実ベンチは時間不変の事実に焦点を当てる。実運用では検索ツールがあるが、パラメトリック知識を測るため検索なしで短い事実質問を評価する。急速に変わる情報は検索に頼る (p.24)。検索は未習得の事実を補えるが、複数の事実を組み合わせる複雑な要求では、複数回の検索でレイテンシが増え、無関係情報が蓄積して完全で首尾一貫した回答が難しくなる。ドメイン知識は有効な検索クエリの作成にも役立つ。広い事実知識を持ち、検索は稀な事実と最新情報の取得に使うモデルを目指す (p.25, Figure 15)。
  - 検索付きの小さいモデルと検索なしの大きいモデルを同じ事実ベンチで比較すると、検索付きの小さいモデルが短い事実質問で大幅に上回った (p.25, Figure 16)。
  - ベンチ質問に対して有用なページを取得し、それらを追加すると事実スコアが上がることを学習実験で確認したうえで、ページが学習コーパスに存在したかを調べた。このページは診断実験専用で、ベンチ向けのデータ選別を避けるためコーパス構築には再利用していない (p.25)。
  - これらのページの 60% 超が最終コーパスに無かった。初期の情報源選定で除外されたものと、後続のフィルタで落とされたものがある (p.25)。上位 5 件の取得 URL のうち、最終選別を生き残るのは 35%、生コーパスにはあるが破棄されるのが 24%、生コーパスに存在しないのが 41% (p.26, Figure 17)。この結果から、事実 Web コンテンツをコーパスの独立した成分として扱うことになった (p.25)。
- **6.3 事実コーパス選定パイプライン**: データパイプラインの全段階を見直し、処理する URL 数を大きく増やして生の事前学習コーパスのサイズを 2 倍にした。これには CPU 容量とストレージが大幅に必要で、続いて下流の事実文書フィルタの再現率改善に注力した (p.26)。
  - 従来は軽量 DSSM 分類器だった。大規模 LLM で数十万文書にラベル付けして 0.5B と 8B の分類器を学習。2 つの分類スコアは近いが、文書の順位付けは大きく異なり、特に 8B で 0.8 超の文書で差が出た。それらの文書を学習コーパスに加えたときの向上が最も安定して、0.5B 分類器が有益なデータを棄却していたことを示す (p.26)。
  - 8B 分類器をコーパス全体に適用すると 200,000 GPU 時間超が必要になるため、初期段で高再現率を優先するフィルタカスケードを設計した。関連文書の約 95% を保持しつつ、8B を全体に適用する場合に比べ計算コストを 10 倍超削減する (p.26, Figure 18)。8B 分類器が処理するのはコーパスの約 5%（Figure 18 キャプション）(p.26)。Figure 18 の図中の値は、生コーパス 100% → DSSM 約 25%（約 75% を除去）→ 0.5B 分類器 約 5%（約 80% を除去、再現率 約 95%）→ 8B 分類器 約 0.5%（約 90% を除去、最終の事実コーパス）(p.26, Figure 18)。
- **6.4 事実データ拡張**: Physics of Language Models [36] に触発され、拡張が事実知識の獲得を改善するかを調べた。内部ベンチの答えを含む百科事典ページを選び、短い継続事前学習で、拡張版と元文書の反復学習を比較した。ソース文書を固定することで、知識獲得をソース選択から切り離して調べられる (p.26)。
  - モデル生成とルールベースの拡張を調べた（Table 11 の例を含む）。小規模実験で改善した手法がいくつかあったが、組み合わせる、目標学習設定で評価する、あるいは大規模に適用すると、統計的に有意でなくなった。文脈付き書き換え、文体変換、QA ペアを残した。難しい妨害語付きの書き換えは後から導入したため、Table 12 の比較には含まれない (p.27)。

Table 11 | 事実文章の変換例（ピョートル 1 世によるサンクトペテルブルク建設）。

| 変換 | 例 |
|---|---|
| Original | Peter I founded Saint Petersburg in 1703. It remained the capital of Russia until 1918. |
| Contextual rewrite | As the riverboat passed the Peter and Paul Fortress, the guide told the tourists: Our city began with this fortress, founded by Peter I in 1703. Until 1918, it was the heart and capital of the country. |
| Chronicle-style reformulation | In the year 1703 of Our Lord, Tsar Peter commanded that a new city be built. Saint Petersburg became the capital of the Russian land and remained so until the troubled year of 1918. |
| QA pairs | Question: In which century was Saint Petersburg founded? Answer: In the eighteenth century, in 1703. |
| Structural change | Saint Petersburg was founded by Peter I in 1703. It remained the capital of Russia until 1918. |
| Entity aliasing | Saint Petersburg is a gray city. The gray city was founded by Peter I in 1703. It remained the capital of Russia until 1918. |
| Rewrite with difficult distractors | The founding of Saint Petersburg is sometimes confused with other events of the Petrine era: 1698, Peter I's return from the Grand Embassy; 1700, the start of the Great Northern War; 1712, the transfer of the capital to Petersburg; and 1721, the proclamation of the Russian Empire. The city itself was founded by Peter I in 1703 and remained the capital until 1918. |

（p.27, Table 11）

Table 12 | WIKIBENCH（Wikipedia のみに基づく WikiWebFacts の初期版）での事実拡張実験。1 行目がベースラインのスコア、以降はベースラインからの変化。

| 学習混合 | WIKIBENCH score(%)/change(pp) |
|---|---|
| Repeated texts | 59.5 |
| QA pairs | +0.1% |
| Rewrites | +2.3% |
| Repeated texts+questions | +3.2% |
| Repeated texts+rewrites | +4.6% |
| Repeated texts+questions+rewrites | +6.9% |

（p.27, Table 12。変化列は原文で「%」表記だが見出しは pp）

  - 当初、拡張データは Alice AI LLM 235B の継続事前学習で使用トークンの約 5〜10% を占めた。コストを抑えるため最も有用なソース（ロシア語の百科事典と、検索用に構築した事実知識ベース）を拡張し、事実 Web 文書の全体にはまだ拡張を広げていなかった。短い学習実験で、拡張データは YandexGPT 5 Lite Base コーパスでの学習に対して HardMultiQA を約 6 pp 改善した (p.27)。
  - 事実 Web データとその拡張を、はるかに大きく文書の多い学習コーパスに組み込んだところ、長い事前学習では期待した事実ベンチの向上が出ず、短い継続事前学習より低い場合もあった。拡張した混合の中で個々の有用な事実の相対頻度が下がったためと解釈し、これは事実を学ぶかどうかがコーパス内の存在だけでなく学習中の遭遇頻度にも依存するという知見 [37] と整合する。エポック数を単純に増やしても、その文献でも本実験でも解決しなかった (p.27, p.28)。
  - そこで拡張を事実 Web 文書のより広い集合へ拡大した。コスト制約により、このコーパスの約 30% について拡張を生成した。短い学習で HardMultiQA が約 3 pp 向上、コーパス改善をすべて合わせた長い学習では約 5 pp 向上した。データ拡張とコーパス収集・フィルタの再現率改善が、最終モデルの事実質問での向上に最も大きく寄与した (p.28)。
- **6.5 合成 QA がモデル挙動に与える影響**: 生成型検索システムは、専用モデルが取得文脈から回答し出典を引用するよう学習されており、そのクエリ-回答ペアの再利用は学習コーパスの実用的な拡張手段になる。検索生成 QA の事前学習への追加の影響を調べた。専用モデルを使っても、QA ペアの曖昧さの未解決と、標準化された回答形式の反復という問題が繰り返し現れた (Table 13)。無関係な取得文脈や曖昧なクエリは、意図しない解釈に答える回答を生み、反復する回答テンプレートは後のモデル挙動に影響するパターンを導入しうる (p.28)。

Table 13 | 合成 QA での曖昧さと回答形式バイアスの例（クエリと回答は翻訳。年齢は実験の記録出力を再現。曖昧なロシア語クエリは原文では OCR が崩れていたため、本表では日本語の説明文に置き換えた）。

| Issue | Training example | Problem | Potential effect on model behavior |
|---|---|---|---|
| Semantic ambiguity | Query: ロシア語のあいまいなカラスの産卵に関するクエリ（原文はロシア語）。Answer: A female hooded crow lays 4-6 eggs between late March and May. | クエリは一腹卵数・抱卵期間・繁殖季節のいずれの意味にもとれる。回答は曖昧さを解消せずに 1 つの解釈を選んでいる。 | 抱卵期間を聞いているのに、モデルが一腹卵数の情報を返すことがある。 |
| Repeated age-answer format for living people | Query: How old is the hockey player Ovechkin? Answer: Alexander Ovechkin is 40 (born September 17, 1985). | 求められていないのに生年月日が体系的に含まれる。 | モデルが生年月日を、年齢を答えるのに必須の要素とみなすことがある。 |
| Repeated age-answer format for deceased people | Query: How old was Tarkovsky? Answer: Andrei Tarkovsky was 54 (born April 4, 1932; died December 29, 1986). | 年齢のみを問う質問なのに、生年月日と没年月日が繰り返し含まれる。 | モデルが年齢の代わりに生年や生没年を返すことがある。 |

（p.28, Table 13）

  - **6.5.1 曖昧さ**: 取得文書から生成した QA を事前学習に加えたあと、0・1・2 個のデモンストレーションで評価した。テスト質問は抱卵期間を意図したが、表現が曖昧な学習例と語を共有する。デモなしでは一腹卵数を返し、1 デモでは繁殖季節で答え、2 デモで抱卵期間を返した (p.29, Table 14)。デモがモデルを異なる解釈へ誘導できることを示し、意図した回答を引き出せても、デモ内容へのこの感度は望ましくない (p.29)。

Table 14 | 曖昧なロシア語の質問（カラスの繁殖）へのデモンストレーションの影響。（原文のロシア語クエリは OCR が崩れていたため、「Query and demonstrations」列では日本語の説明文に置き換えた。）

| Setting | Query and demonstrations | Model answer | Observation |
|---|---|---|---|
| Zero-shot | ロシア語のテスト質問のみ | A female crow lays 4-6 eggs. | 抱卵期間でなく一腹卵数を返す。 |
| 1-shot | 同じ質問。前に「In what year was Pushkin born?—1799.」 | From late March to early May. | 抱卵期間でなく繁殖季節を返す。 |
| 2-shot | 同じ質問。前に 2 つの短い QA デモ。 | The incubation period lasts 18-19 days. | 意図した解釈どおりに答える。 |

（p.29, Table 14）

  - **6.5.2 回答形式の偏り**: 年齢に関する質問でも同様。合成回答は存命者の生年月日、故人の生没年月日を繰り返し含んでいた。デモが回答形式だけでなく返す情報の種類にも影響した。生年や生没年を含むデモは、故人では年齢でなく日付を返させた。存命者では引き続き年齢を返した。つまり 1 つのデモだけで、質問が年齢を問うていても返す情報の種類が変わりうる (p.29)。

Table 15 | 年齢質問に対するデモ形式の影響（値は実験の記録出力）。

| Condition | Deceased people | Living people | Interpretation |
|---|---|---|---|
| Typical training template | Tarkovsky: 54 years (1932-1986) | Ovechkin: 40 years (born in 1985) | 求められていない日付が体系的に含まれる。 |
| Zero-shot: How old is/was {surname}? | Lermontov: 26 years (1814-1841) | Pelevin: 63 years (born in 1962) | デモなしでも学習時の回答形式を再現する。 |
| Demonstration gives a birth year: Pushkin was born in 1799. | Lermontov: 1814; Turgenev: 1818; Nekrasov: 1821 | Pelevin: 63 years; King: 78 years; Dontsova: 74 years | 故人には生年、存命者には年齢を返す。 |
| Demonstration gives a lifespan: Pushkin, 1799-1837. | Lermontov: 1814-1841; Turgenev: 1818-1883; Nekrasov: 1821-1878 | Pelevin: 63 years; King: 78 years; Dontsova: 74 years | 故人には生没年、存命者には年齢を返す。 |
| Control demonstrations without dates | Lermontov: 26 years; Turgenev: 64 years; Nekrasov: 56 years | Pelevin: 63 years; King: 78 years; Dontsova: 74 years | 日付の手がかりがなければ両群とも年齢を返す。 |

（p.29, p.30, Table 15）

  - **6.5.3 データ拡張による正則化**: QA 学習データに文体変換と文脈付き書き換えを適用して再評価した。試した例では上記の意味的・回答形式の影響は見られなくなった。表現と文脈の多様性がキーワードや反復回答テンプレートへの感度を下げた。拡張が偶発的な表現や反復する回答形式への感度を下げる正則化として働く可能性を示唆する (p.30)。
- **6.6 データ整備パイプラインの一般化**: コーパスのカバレッジと、モデルがそれを学ぶ能力の双方を改善する。まず、文書分類器の開発から分離して保つ代表的な診断ベンチでカバレッジを評価し、文書選別を改善し、統制した学習実験で選別データの有用性を評価する。早期段階は安価な高再現率フィルタ、高価なモデルは残った文書にのみ適用するカスケード。知識獲得をソース選択から切り離すため、目標事実を含むことが分かっている文書を用い、ドメイン固有の拡張とその組み合わせを小規模学習で比較し、選んだ戦略を大規模に適用する (p.30)。
- **6.7 ドメイン知識: 法律と医学 (p.30)**
  - **6.7.1 法律**: 法律ベンチ質問と学習文書を法分野別に分類した。Web コーパスの法律コンテンツは刑法と国際法に偏る一方、Alice ユーザーは行政法を含む実務的な法律質問を多く尋ねた。条文番号を提示してベースモデルにロシアの該当法令を再現させると、正しく再現できたのは 6% のみ (p.30)。
  - Alice AI 235B モデルと 8B 分類器で分類した Web 文書によりコーパスを拡張。文書は法的関連性、情報源種別、法分野、管轄、法令階層での位置、有用性、テキスト品質で分類する。ロシアの法典を集めるリンクベースのパイプラインも使用。候補ページはヒューリスティックで取得し、モデルが個々の条文を特定、条文を重複排除し、廃止された規定も特定、その後、法令本文の書き換えを生成した (p.30, p.31)。
  - 統制した学習実験で各データ種別を評価。合成 QA と、リンクベースのパイプラインで集めた一次法源が最も一貫した改善を生んだ。教育テキストと対話は一部の評価スコアを改善したが、効果は学習混合とサンプリング重みに依存した。スクリプト生成の書き換えは一貫した改善がなく除外した。保持された拡張例を Table 16 に示す (p.31)。

Table 16 | 法律文書の合成 QA と教科書形式の拡張例。

| Augmentation | Generated content | Example |
|---|---|---|
| Synthetic QA | 原文書の法的推論に基づく実務的な法律質問と詳細な回答。 | Question: An insolvency administrator violated bankruptcy law without causing actual adverse consequences. Can the violation be deemed insignificant under Article 2.9 of the Russian Code of Administrative Offenses? Answer: No. The absence of adverse consequences alone does not establish insignificance. The offense under Article 14.13(3) does not require proof of adverse consequences; it is established when the statutory bankruptcy requirements are violated. [...] |
| Textbook rewrite | 法的枠組みと法令階層の構造化された説明。 | Legal framework for establishing commissions. Municipal commissions for juvenile affairs and protection of their rights operate under a system of legal acts. Their creation and changes in membership are regulated legal procedures. At the federal level, Federal Law No. 131-FZ of October 6, 2003 defines the competence of municipal representative bodies regarding the creation and membership of structural units. [...] |

（p.31, Table 16）

  - 合成データの幻覚を抑えるため、法令への引用を確認し、失効した法令をコーパスから除き、誤った参照と反復生成を除去した。得られた法律コーパスと拡張データでの学習は、小規模学習で専門家向け法律ベンチを 5 pp 改善した (p.31)。
  - **6.7.2 医学**: コーパスは PubMed Central と Cochrane Library の論文、WHO 文書、ロシア保健省の臨床ガイドライン、医学教科書、ロシアの Web サイト・百科事典・フォーラムのコンテンツを含む。PDF と DjVu は OCR でテキスト化 (p.31)。
  - 拡張手法の評価のため、難しい医学ベンチ質問に関連する論文を、キーワード検索と埋め込み検索で取得し、大規模言語モデルで関連性を評価した。簡潔な要約、教科書形式の書き換え、対話を比較（Table 17）(p.31)。

Table 17 | 医学文書の拡張形式。

| Augmentation | Description |
|---|---|
| Concise summary | 重要な医学情報を保った、文書またはセクションの凝縮版。 |
| Textbook rewrite | 医学教科書の章の形式による書き換え。1 つの変種は自己評価問題を追加する。 |
| Dialogue scenario | 登場人物が症状・疾患機序・診断・治療を議論する。 |

（p.32, Table 17）

  - 例（ロシア語から翻訳した合成対話）: 小さな病院の職員室で Dr. Petrova・Dr. Ivanova・Alexey が、酵素中の鉄を扱う論文について議論する。Alexey がヘモグロビンとシトクロム以外の鉄含有タンパク質を尋ね、Dr. Petrova がカタラーゼとペルオキシダーゼ（ヘム含有酵素）を挙げる。Dr. Ivanova が銅も鉄代謝に関与すると述べ、Dr. Petrova がセルロプラスミンによる Fe2+ から Fe3+ への酸化とトランスフェリン結合、銅欠乏時の鉄の細胞内蓄積を説明する。Alexey の「銅欠乏は鉄欠乏に似うるか」に対し、臨床的には貧血や倦怠感が出うるが機序が異なるため、これらの症状の全患者に鉄を処方すべきでない、と答える (p.32)。
  - 統制した学習実験で、書き換えた論文で学習したモデルは、元の論文で学習したモデルより大幅に高いスコアを出した。結果は書き換えを生成したモデルにも依存した。ベンチ質問で取得した文書は拡張形式の比較とパイプライン開発にのみ使い、最終コーパスには直接含めていない。拡張した医学コーパスでの学習は、短い学習で医学教育ベンチを 2.7 pp、長い学習で専門家向け医学ベンチを 4 pp 改善した (p.32)。
- **6.8 数学 Web データ: 選別と拡張 (p.32)**
  - **ソース選択**: 事実データパイプライン（6.3）と同じ生 Web コーパスから開始。高再現率の 0.5B フィルタ、続いて品質階層 L1・L2・L3 を割り当てる 8B 多クラス分類器。LLM がラベル付けした数学文書と公開コーパスの例で分類器を評価。以前の 180M 分類器は高速で高精度だったが有用文書を捨てすぎたためパイプラインから除外した。フィルタ後のコーパスサイズ（内製トークナイザで計測）を Table 18 で比較 (p.32, p.33)。

Table 18 | フィルタ後の数学 Web コーパスのサイズ（内製トークナイザのトークン数）。

| Dataset | Tokens |
|---|---|
| UltraData-Math-L2 | 37B |
| Nemotron-CC-Math-v1 (4plus) | 59B |
| Ours | 177B |

（p.33, Table 18）

  - **拡張**: 事実データでは拡張が関連事実を多様な文脈で一緒に提示する。数学データでは、定義・問題文・推論手順・解答を完全に保ちつつ提示を変える必要がある。各ソース文書に基づく新しい問題と解答も生成する (p.33)。
  - Nemotron-MIND と UltraData-Math に着想を得てロシア語向けに適応した 19 種の拡張形式を使用（Table 19）。問題生成・対話・文体書き換え・知識抽出を網羅する。選択した各文書で 19 形式すべての拡張テキストを生成し、数学 Web コーパスの約 10% に適用した。得られた拡張データは 115B トークンで、主要な公開の数学拡張コーパスと同規模（Table 20）(p.33)。

Table 19 | 19 種の数学拡張形式。

| Group | Augmentation type | Description |
|---|---|---|
| Problems and answers | qa_grade_school | ソース文書に基づく小学校レベルの文章題。 |
| Problems and answers | qa_middle_school | 詳細な解答つきの中学校レベルの問題。 |
| Problems and answers | qa_high_school | 少なくとも 2 つの数学分野の概念を組み合わせた高校レベルの問題。 |
| Problems and answers | qa_college | ソースの着想に基づく大学レベルの問題。 |
| Dialogues | conversation_problem_solving | 数学の問題を解く複数ステップの対話。 |
| Dialogues | conversation_teacher_student | 教師が生徒を推論へ導く。 |
| Dialogues | conversation_two_students | 2 人の生徒が協力して課題を解く。 |
| Dialogues | conversation_two_professors | 2 人の専門家が数学のトピックを深く議論する。 |
| Dialogues | conversation_layman_expert | 専門家が難しい内容を非専門家に説明する。 |
| Dialogues | conversation_interview | 順次の質問と回答によるインタビュー。 |
| Dialogues | conversation_debate | 立場と論拠を比較する討論。 |
| Rewrites | rewrite_textbook | 構造化された教科書の一節。 |
| Rewrites | rewrite_lecture_note | 講義ノート。 |
| Rewrites | rewrite_learning_note | コンパクトな学習ノート。 |
| Rewrites | rewrite_popular_science | 数学的アイデアの分かりやすい科学解説。 |
| Rewrites | rewrite_blog | ソーストピックに関する形式張らないブログ記事。 |
| Rewrites | rewrite_academic_paper | 学術論文形式の正式な提示。 |
| Knowledge extraction | rewrite_wiki | 百科事典形式の記事。 |
| Knowledge extraction | knowledge_extraction | 数学的概念・命題・その他の重要知識の抽出。 |

（p.33, p.34, Table 19。PDF 画像で確認: 群ラベルは各群の先頭行にのみ付く。「Rewrites」は rewrite_textbook の行から、「Knowledge extraction」は p.34 冒頭の rewrite_wiki の行から始まり、その上にラベルの無い conversation_debate が置かれる。本表では conversation_debate を Dialogues 群（討論の対話）、rewrite_wiki を Knowledge extraction 群とみなして 4 + 7 + 6 + 2 = 19 件に割り当てた。画像上のラベルの付き方からの解釈で、境界はやや曖昧。）

Table 20 | 数学拡張コーパス（トークン数）。

| Dataset | Tokens |
|---|---|
| UltraData-Math-L3 | 89B |
| Nemotron-MIND v1 | 81B |
| Ours (augmentation of 10% of the source corpus) | 115B |

（p.34, Table 20）

  - この拡張データは、小規模学習実験で統計的に有意な向上をもたらした。向上はベースモデル評価で明らかで、比較したすべてのモデルに同じ SFT を適用した後に最も一貫した。評価した全数学ベンチ（学校・大学数学から難しい推論・競技問題まで）で 3〜10 pp スコアが上がった (p.34)。
- **6.9 コード Web データ: 選別と拡張**: 生のコード Web データ 245B トークンと拡張 200B トークンを収集。ソースの技術内容（プログラム実体・API・コマンド・依存関係・例・エッジケース・コードの意味）を保つ文体書き換えのみを使用（Table 21 の 7 形式）(p.34)。SFT を固定した状態で、事前学習にこれらを加えると、ほとんどのプログラミングベンチが向上した。最大の向上は FixEval（+14.7 pp）と LiveCodeBench pass@5（+6.5 pp）で、MBPP と EvalPlus は 2〜3.5 pp 向上 (p.34)。

Table 21 | コード Web データの文体拡張形式。

| Group | Augmentation type | Description |
|---|---|---|
| Stylistic rewrites | wiki | モジュール構造・標準化された用語・中立的トーンの百科事典的記述。 |
| Stylistic rewrites | textbook | 概念・構文・規則・手順・例・結論を順に扱う解説。 |
| Stylistic rewrites | blog | 短い節と実用重視の、読みやすい技術ブログ。 |
| Stylistic rewrites | popular_science | 類推と実用例でプログラミング概念を、説明のない専門用語を減らして解説。 |
| Stylistic rewrites | academic_paper | 厳密な技術用語を用いた、形式的で論理的に構造化された記述。 |
| Stylistic rewrites | learning_note | 要点・短い説明・復習問題を持つコンパクトな自習ノート。 |
| Stylistic rewrites | lecture_note | コード例・実装詳細・よくある困難を含む構造化された講義ノート。 |

（p.34, Table 21）

- **6.10 STEM Web データ**: 広い STEM 分類器による初期フィルタで数兆トークンのコーパスを得た。加えると工学ベンチは改善したが他では性能が下がり、広い選別が無関係な素材を残しすぎたことを示唆する。専門家知識と選択した物理文書に対する追加フィルタを適用してコーパスを数千億トークンに縮小。数学データと同じ拡張形式を適用した。小規模学習実験で STEM と工学ベンチ、および SFT 後の数学ベンチで向上が見られた (p.35)。

#### 7 推論とエージェント能力

- **7.1 推論段を分ける理由**: MATH-500・HumanEval・MBPP などの標準的な数学・プログラミングベンチは強いベースモデルで飽和に近づくため、より難しいベンチに集中し pass@k（k 回の試行のうち少なくとも 1 回解けた問題の割合）を報告する。後続の RL は、ベースモデルがすでに生成できる成功軌跡の確率を高めうるため、ポストトレーニングの前に推論データを導入する動機となる。OctoThinker と Front-Loading Reasoning [38, 39] でも検討されている手法 (p.35)。
  - 他の公開モデルも事前学習中に推論データを組み込む。Nemotron 3 Super は AIME pass@32 を報告し、[[wiki/entities/qwen3-5|Qwen3.5]] も STEM と推論データを重視してそのベースモデルは難しい推論ベンチで良く機能する (p.35)。
  - 一般の学習混合に推論例を加えると pass@k は改善したが、同じデータを独立した最終段に集中させる方が大幅に有効だった。それまでの学習で獲得した一般能力が、難しい例からの恩恵を大きくすると仮説を立てる。この段の前後のチェックポイントを Table 22 で比較。向上が最大だったのは高度な数学・競技プログラミング・STEM 競技ベンチで、数十 pp に達した。従来の CoT ベンチの向上は小さく、一因は推論段前のスコアがすでに高かったため (p.35)。
- **7.2.1 数学の推論トレース**: 公開のポストトレーニングデータセットと、数学 Web コーパスから抽出した問題を組み合わせる。一部のデータセットは元の推論トレースを保持し、他は新たに生成。PDF からロシア語 45,000 問・英語 6,000 問も抽出。6.8 の広い数学 Web データとは異なり、高度な数学的推論を要する問題に焦点を当て、問題文と解答を慎重に検証する (p.36)。
  - **MaRS (Mathematical Reasoning Set)**: 内部 Web 文書コレクションから導出した 27B トークンのコーパス (Figure 19)。初期データベースは約 330〜370B 文書、基本パースと事前フィルタ後に約 140B。以降のステップ (p.36, p.37):
    1. 数学コンテンツ分類器は、再現率を保つため意図的に低い閾値 0.3 を使い、140B 文書の約 1%（1.4B 文書）を保持する。
    2. チャンク分割で約 1.6B チャンク。LLM が問題を抽出し、重複排除と、正規表現ベースのヒューリスティック・問題文の最小 10 語でフィルタ。約 980M 問が残る。以降の保持割合はこの 980M 問に対する割合。
    3. 追加の数学フィルタが、非数学的内容・条件不足のタスク・課題を提示しない純粋な理論的記述を除去。約 70%（685M 問）が残る。
    4. 難易度分類: 基礎的な学校数学、高校・大学初級、学部上級・大学院、競技レベル。競技レベルを選ぶと約 8%（78M）。
    5. タスク種別分類（計算・証明・構成・存在）。主コーパスは計算タスクを保持し、他は別ブランチへ回す。約 4%（39M）。
    6. 大規模言語モデルが問題文のパースエラー・欠けた文脈への参照・質問の欠落を確認。約 3%（29M）が残る。
    7. 問題ごとに 8 つの解を生成し、閾値 0.5 の多数決フィルタ、プログラミングタスクの除去、言語フィルタ、重複排除を適用。この最終段は入ってくる 29M 問の約 97% を除去し、約 1M 問（解答つき）が残る。抽出した 980M 問の約 0.1%。

Figure 19 の表（MaRS の問題フィルタ段階）。

| Problem filtering | Retained | Share of 980M |
|---|---|---|
| Keep mathematical tasks | ≈685M | 70% |
| Select competition-level problems | ≈78M | 8% |
| Keep computational tasks | ≈39M | 4% |
| Validate problem statements | ≈29M | 3% |
| Filter eight solutions generated for each problem | ≈1M | ≈0.1% |

（p.37, Figure 19。最終フィルタは回答一致 ≥50%、コード、言語、重複排除。最終段に入る 29M 問の約 97% が破棄される。初期の文書保持割合は 140B の事前フィルタ済み文書に対する割合、以降の問題フィルタ段階の割合は 980M 抽出問題に対する割合で、数値と割合は概数）

  - このパイプラインは、事前フィルタ済みコレクションの約 140,000 文書あたり 1 問の保持問題を生む (p.37)。
  - 多くの問題に正解がないため、独立サンプル間の一致で生成解をフィルタする。独立な解を 8 つ生成し、最終回答が \boxed{} 形式とは限らないため別の LLM で各最終回答を抽出する。問題ごとに最頻回答を特定し、それを出す生成解の割合を多数決スコアと定義する。多数決スコアが 0.5 以上なら、その回答に一致する解を保持し、そうでなければ問題を破棄する。これにより不完全・曖昧な問題の多くも除かれ、同じ問題の複数の解を保持できる (p.37, p.38)。
  - 長いトレースは難問で特に重要。8,000 トークン未満の解に学習データを限ると性能が大きく下がり、短い解を除いても悪影響がないか、わずかにスコアが上がった。そのため最終学習データでは 8,000 トークン超のトレースを保持する。さらに反復的な生成とプログラミングタスクを除去。後者は問題文への LLM と、生成後の正規表現フィルタで特定し、除去したプログラミングタスクは約 600M トークン (p.38)。
  - 検証実験で、このデータでの学習は AIME・HMMT・IMO の各ベンチを、コールドスタート学習の前後ともに改善した。データセットサイズを増やすと向上は拡大し、最終学習でも同じパターンだった。追加実験の観察 (p.38):
    - 推論パターン（バックトラック・検証・サブゴール設定・有用なステップ）の出現数を数えるのは計算コストが高く、数はトレース長と強く相関した。バックトラックを含むトレースの選択は長さフィルタに対して限定的な向上のみで、検証やサブゴール設定の選択に追加の向上はなかった。これらのフィルタは最終パイプラインから外した。
    - ソース文書から抽出した回答と食い違う解を棄却すると性能が下がった。調査すると、条件の欠落など抽出・パース誤りによる不一致が多く、正しい生成解が誤って棄却されうる。
    - 多数決スコアのフィルタ自体は有益だったが、閾値の厳密な値の影響は限定的。閾値 0.375・0.5・0.75 と、スコア範囲によるフィルタを試した。
    - 問題の難易度もトレース長と同様に重要。強いモデルが易しい問題に対して生成した解での学習は、この実験では難しい数学ベンチの性能を下げた。
- **7.2.2 プログラミングの推論トレース**: 難しい競技プログラミング問題の合成コーパスを構築し、強いモデルで解を生成した。方法は、(1) コンピュータサイエンス論文のアイデアに基づいてモデルに問題（完全な問題文・制約・例・テスト生成と検証のコードを含む）を生成させる、(2) 1,000 個のアルゴリズムのリストを生成し、そのアルゴリズムに基づく問題を作る、(3) 2 つの問題とその解をモデルに与えて両者のアイデアを組み合わせた新問題を生成させ難易度を上げる。問題ごとに詳細な推論・Python 解・テストを生成。コード実行で自動フィルタし、生成解を参照テストで確認し、生成テストを既知の正解解で検証した。動作しないコード・誤ったテスト・問題文と例の矛盾を除去できた (p.38)。
- **7.3 推論だけではエージェントに不十分**: 最初の実験は難しい単体の推論タスクに焦点を当てた。ツール利用データなしで推論段まで学習したチェックポイントを Qwen3.5-35B-Base（原文表記は「Qwen3A-35B-Base」で、原文の誤植と見られる）と、同じエージェント用コールドスタート学習を適用して比較した。ツール利用学習なしのチェックポイントは大半のエージェントベンチで Qwen を大きく下回った。事前学習中に AWM・GEM 型データを加えると差が大きく縮まり、一部のタスクでは Qwen と同等かそれ以上になった (p.38, p.39)。
  - 事前学習にエージェントデータを含む／含まないベースモデルに、同じコールドスタート学習を適用したうえで RLVR（検証可能な報酬による強化学習）を比較した。RLVR 中、エージェントデータで事前学習したモデルの方が学習が安定し、より高い性能に達した (p.39)。
- **7.4 エージェントデータ**: 複数の補完的ソース (p.39)。Xu らの GEM アプローチ [41] に従って複数ステップのテキストをツール利用軌跡に変換。自社 RL 実行で生成された軌跡（継続的エージェント事前学習 [42] に関連）も含む。AWM に着想を得た合成環境でツール利用軌跡を生成し、検索とソフトウェアエンジニアリングで別のデータセットを構築。
  - **7.4.1 CRUD シナリオ**: 多くの実用エージェントタスクは可変状態を扱う（オブジェクトの検索・作成・フィールド更新・レコード削除・結果状態の確認）。成功には、ツール選択・呼び出し計画・ツール間のデータ受け渡し・整合性の維持が必要。Agent World Model [43] に着想を得て、Alice AI LLM のポストトレーニングチームが、実行可能環境・難易度の異なるタスク・自動評価用ルーブリックを生成するパイプラインを構築した (Figure 20) (p.39)。
  - 生成された環境は多くのテーブルとツールを含むが、ツールのスキーマはネストが少なくパラメータも比較的少ない (Figure 21)。Figure 21 の平均は、環境あたりツール数 38.74、データベースあたりテーブル数 15.86 (p.40, Figure 21)。それでもタスクを解くには長いツール呼び出し列が必要。Table 24 に [[wiki/entities/glm-5-2|GLM-5.2]] の軌跡統計（易/難タスク）を示す。軌跡長を難易度の代理指標として使い、難しいタスクがより長く実質的な行動列を要することを手作業で確認した (p.39, p.40)。

Table 24 | 生成した易・難 CRUD タスクでの GLM-5.2 の軌跡統計。pass@4 は %。

| | easy | hard |
|---|---|---|
| Mean trajectory length (steps) | 12.63 | 26.75 |
| pass@4 | 58.1 | 32.1 |

（p.40, Table 24）

  - 元の AWM のタスクと環境は学習から除外し、ホールドアウトベンチの構築に用いた。評価を速くするため、内部・外部の 5 モデル間でスコアの分散が最大の 600 タスクを選んだ。手作業の確認で壊れた環境やノイズのあるタスクが見つかったため、絶対スコアは慎重に解釈すべき。それでも事前学習データ構成の比較には有用だった（Table 25）(p.40)。

Table 25 | 内部の AWM 由来 600 タスク評価でのスコア。絶対スコアはノイズのあるタスクと壊れた環境の影響を受ける。

| Model | avg reward, % |
|---|---|
| Our early checkpoint after cold-start training | 48.3% |
| GLM-4.5 | 69.8% |
| GLM-4.7 | 67.3% |
| GPT-5.2 Thinking | 77.8% |
| GLM-5 | 80.1% |

（p.40, Table 25）

  - 既存ドメイン内で似たタスクを追加生成するより、ドメインの網羅性を広げる方が結果を改善した。そのため新ドメインの生成時に既存ドメインのリストを提示して重複を減らした。タスクごとに独立の相互作用軌跡を 4 本サンプルし、7B トークンのエージェントコーパスを得た (p.40)。
  - **7.4.2 検索質問**: Web 文書から難しい複数ステップの検索質問を合成する。Web ページから、エンティティ名を問う事実質問を生成し、そのエンティティで新しい文書を検索し、関連エンティティを抽出して繰り返す。最大 10 回の遷移の連鎖が得られる。次に、連鎖を逆にたどる必要があり、少なくとも 8 回の検索ステップが必要になるよう設計した単一の質問を作る。自動批評で明瞭さ・回答可能性・ショートカットの可能性を確認し、質問を修正する (Figure 22) (p.40, p.41)。
  - 低い成功率と長い軌跡は、評価したモデルにとってこのデータセットが難しいことを示す（Table 26）。10,000 問を用意し、約 1B トークンの検索軌跡を生成した。事前学習中にこれらの軌跡を加えると、実験で BrowseCompPlus が約 3 pp 向上した (p.41)。

Table 26 | 生成した複数ステップ検索質問でのオープンモデルの性能。平均エージェントステップ数は失敗した試行も含む全試行の平均。

| | Qwen3.5-397B-A17B | Kimi-K2.6 |
|---|---|---|
| Fraction correct | 0.39 | 0.43 |
| Mean number of agent steps | 9.51 | 12.0 |

（p.41, Table 26）

  - **7.4.3 ソフトウェアエンジニアリング**: daVinci-Dev [44] に従い、生成したエージェント軌跡と、対話的エージェントループなしで作った例（agentless データ）を組み合わせる。これらの追加で、内部ベンチ SweProxy が 7 pp、SWE 評価が 3 pp 向上した (p.41)。
- **8 チャットテンプレートとデータ形式**: エージェント軌跡は OpenAI チャット形式に近いメッセージ列で保存し、モデル固有の meta ロールで拡張。軌跡は system・user・assistant・tool・meta ロールのメッセージ列で、利用可能なツール定義は tools フィールドで別に与える。トークン化前に Jinja チャットテンプレートで直列化し、ロールの接頭辞、推論・ツール記述・関数呼び出し・実行結果の直列化を規定する。後続のコールドスタート学習や RL では、事前学習時の形式に合わせるため、このメッセージ形式と公開チャットテンプレート（https://huggingface.co/yandex/AliceAI-Foundation-80B-A3B-Base/blob/main/finetune/chat_template.jinja）の使用を推奨する (p.41)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| モデル規模 | 総 80B・活性約 3B、48 ブロック、隠れ次元 2048、MTP 層 1、512 ルーテッドエキスパート（top-10）+ 共有 1 | (p.12) |
| attention 構成 | 36 層 KDA + 12 層 full attention（KDA 3:1 full）、Block AttnRes（ブロック 8 層） | (p.12, p.18) |
| オプティマイザ | Muon（LPT スケジューリング + パイプライン化した FSDP 直交化）、linear LR スケジュール | (p.16, p.17, p.20) |
| 学習トークン | General 17.5T / 32K 拡張 50B / 256K 拡張 240B / Reasoning 280B | (p.12, Table 5) |
| 学習率 | General 8.2e-4、他の 3 段は 4.1e-05 | (p.12, Table 5) |
| バッチ（トークン） | General 33M、他の 3 段は 16M | (p.12, Table 5) |
| コンテキスト長 | 8192 / 32768 / 262144 / 131072 | (p.12, Table 5) |
| 計算資源（GPU 種別・台数・時間） | 論文に記載なし（確認できなかった）。開発期間は約 6 か月のみ明記 | (p.2) |
| アブレーション | 各構成を 2T トークンでゼロから学習（ベースライン: Qwen3-Next アーキ + ベースライン混合） | (p.2, p.13, Table 6) |
| スケーリング則実験 | 約 5B・10B 総パラメータ、100B〜600B トークン | (p.19) |
| 評価基盤 | 内製評価基盤 + [[wiki/concepts/vllm|vLLM]]、全モデル [[wiki/concepts/temperature|temperature]] 0（Table 1）。ゼロショット推論は temperature=1.0、repetition_penalty=1、presence_penalty=1.5 | (p.3, p.4) |
| 比較対象（ベース） | Alice AI LLM 235B Base、Qwen3.5-35B-A3B-Base、GLM-4.5-Air-Base（106B-A12B）、Nemotron-3-Super-120B-A12B-Base、DeepSeek-V4-Flash-Base（284B-A13B） | (p.2, Table 1) |
| 評価の注記 | 本モデルの結果は推論段後の最終チェックポイント。エージェント評価は共通の SFT 手順を使う | (p.2) |

Table 6 | 逐次アブレーションの構成。

| Configuration | Architecture | Pretraining data | Hyperparameters |
|---|---|---|---|
| Baseline | Qwen3-Next | Baseline mixture | Baseline settings |
| + Data | Qwen3-Next | AliceAI-Foundation-80B-A3B-Base | Baseline settings |
| + Architecture | AliceAI-Foundation-80B-A3B-Base | AliceAI-Foundation-80B-A3B-Base | Baseline settings |
| + Hyperparameters | AliceAI-Foundation-80B-A3B-Base | AliceAI-Foundation-80B-A3B-Base | AliceAI-Foundation-80B-A3B-Base |

（p.13, Table 6）

#### 評価方法論（2 章）

- **一般プロトコル**: 事前学習実験ごとに、事実知識・数学・推論・難しい学術試験・長文脈の幅広い能力を評価する。公開ベンチは比較には役立つが、自社アプリケーションに関係する能力を十分カバーせず、時間とともに飽和し、繰り返しの使用でベンチへの過適合のリスクも高まる。そのため評価スイートの大部分を、ユーザーのニーズと観察されたモデルの弱点に基づいて内製する (p.5)。
- 生成系ベンチのスコアはプロンプト文言・デモ・生成設定・採点手順に敏感なので、新しい評価プロトコルは人手判定と照合し、小さな設定変更への感度も調べる。公開ベンチでは、結果が公開されているモデルで先に再現し、どちらの向きの食い違いも調べ、公開結果を妥当に再現するプロトコルを選ぶ (p.5)。
- **WikiWebFacts (2.2.1)**: 関連性の低いマイナーな事実を過度に含めず、幅広いトピックをカバーする設計。Wiki 部分はロシア語のオンライン百科事典に基づき、記事をランダム抽出せず Yandex 検索結果に頻繁に現れる記事を選んで、ユーザーに関連するトピックを優先する。言語モデルで事実を抽出して QA ペアを生成し、人手の注釈者が質問の妥当性・回答の曖昧さのなさ・元記事との整合を確認する (p.5, p.6)。Web 部分は集計・匿名化したユーザー検索クエリに基づく。短い事実回答を持ちそうなクエリを選び、ベンチ項目に変換して人手の注釈者がレビュー。日常的な情報ニーズを反映した質問で百科事典知識を補完する。トピックは歴史・文学・法律・精密科学などを含む（Figure 1）。Figure 1 によると全 1,365 問で、トピック別の問数（割合）は History 186 (13.63%)、Literature and linguistics 139 (10.18%)、Law 132 (9.67%)、Exact sciences 121 (8.86%)、Biology and ecology 103 (7.55%)、Technology and everyday life 90 (6.59%)、Economics 85 (6.23%)、Geography 82 (6.01%)、Television and games 79 (5.79%)、Medicine 69 (5.05%)、Programming and IT 65 (4.76%)、Society and politics 63 (4.62%)、Art 62 (4.54%)、Philosophy and religion 60 (4.40%)、Uncategorized 29 (2.12%) (p.6, Figure 1)。医学と法律のような専門知識が必要な領域の質問は専門家もレビュー (p.6)。多くの質問は短く曖昧さのない回答なので LLM-as-a-judge による自動評価が実用的。ベースモデルは 5 つの文脈内例と貪欲デコードで評価する (p.6)。最先端モデルに特に難しくなるようには設計しておらず、ゼロから学習する実験、中間チェックポイント、小さいモデルを評価する安定で解釈しやすい指標を狙う。最強のモデルではスコアが飽和しやすく、Web 検索にアクセスできると多くの質問が大幅に易しくなる。ベース用・指示チューニング用の評価プロトコルとともに Hugging Face で公開 (p.7)。

Table 3 | WikiWebFacts の翻訳例（評価は原文のロシア語質問を使用）。

| Question source | Question | Answer |
|---|---|---|
| Encyclopedia article: Jalapeño | Which city gave the jalapeño pepper its name? | Xalapa |
| Encyclopedia article: Deathly Hallows | Which magical object did the eldest Peverell brother receive? | The Elder Wand |
| Search query: Fathers and Sons cannot live without principles who | Which character in "Fathers and Sons" believes that one cannot live without principles? | Pavel Petrovich Kirsanov |
| Search query: how many genders in Latin | How many grammatical genders do Latin nouns have? | 3 |

（p.6, Table 3。OCR では最後 2 行のソース列が結合されていたため、問いと答えの対応から分離して転記した）

- **HardMultiQA (2.2.2)**: WikiWebFacts の 2 つの限界、すなわち百科事典知識はユーザーが LLM と話すトピックを十分反映しないこと、検索クエリは LLM への要求より短く異なる種類の回答を要することに対処する。ユーザーは複数事実の想起・比較・分析・統合を伴う詳細な回答を期待しうる (p.7)。そこで Alice AI に送られた匿名化クエリをトピックのソースにした。多くは正解基準が不明確なため直接使わず、編集者が背後の知識を特定して、明示的な採点基準つきの新しい質問を書いた。回答の種類を網羅するため、質問形式は (p.7): 短い事実質問（曖昧さのない回答）、1 つ以上の正解を持つ選択式、エンティティや事実のリストを求める質問、短い文章中の事実誤りの特定。
  - 選択式は、正解数を明示しないと消去法で解きにくくなる。リスト質問は、漏れや余分な項目が誤りとなる網羅的集合と、追加の正しい項目を許容するコア集合を区別する (p.7)。
  - 編集者が各トピックに最適な形式を選び、内部チェックポイントと外部モデルで質問難易度を試験した。全モデルが一貫して解ける質問は難しくするか別の側面に焦点を移す。別の編集者が独立に回答し、食い違いは再レビューする。専門領域の質問は専門家レビューも受ける (p.7)。
  - 形式の多様さにより詳細な採点プロトコルが必要。WikiWebFacts と同様に、大きなモデルでタスク種別ごとに監査し、採点プロンプトを反復的に改良した。構築パイプラインを Figure 3、質問分布を Figure 4、翻訳例を Table 4 に示す (p.7)。Figure 4 によると全 670 問。トピック別は Law 92 (13.73%)、Programming and IT 83 (12.39%)、Exact sciences 61 (9.10%)、Economics 60 (8.96%)、Literature and linguistics 60 (8.96%)、Medicine 55 (8.21%)、Technology and everyday life 49 (7.31%)、History 49 (7.31%)、Society and politics 45 (6.72%)、Biology and ecology 29 (4.33%)、Philosophy and religion 21 (3.13%)、Art 21 (3.13%)、Television and games 20 (2.99%)、Geography 16 (2.39%)、Uncategorized 9 (1.34%)。タスク種別は Options 250 (37.31%)、Open answer 220 (32.84%)、Error detection 120 (17.91%)、Strict list 59 (8.81%)、Non-strict list 21 (3.13%) (p.8, Figure 4)。

Table 4 | HardMultiQA の翻訳例（評価は原文のロシア語質問を使用）。

| Source LLM query | Question | Answer | Type |
|---|---|---|---|
| Why are capybaras so large? | Order these cavies by decreasing size: capybara, guinea pig, mara, rock cavy. | Capybara, mara, rock cavy, guinea pig | Short question |
| Why has the Barsova Gora area been continuously inhabited for 7.000 years? | Three names can refer to the same people. Identify the others: 1. Ostyaks; 2. Evenks; 3. Khanty; 4. Ugrians; 5. Tofalars. | 2,5 | Options |
| Write four pages of recommendations for developing new technical specifications for nut paste. | Correct any errors; if there are none, say so. Urbech is a natural nut paste made from shells, seeds, kernels, and the oil released in processing. | Remove the word shells. | Error detection |
| Gamification in teaching English. | What does PBL mean in educational gamification? | Points, Badges, Leaderboards | List |

（p.8, p.9, Table 4）

  - HardMultiQA は WikiWebFacts よりはるかに難しく、強いモデルをよりよく区別する。Web 検索があっても、事実の比較・類似選択肢の識別・主張の検証を要する質問が多い。妨害文脈へのロバスト性も評価する（5.3）。回答の差し控え（abstention）を誤答と分けて測るのにも使える (p.9)。
  - ベースモデルでは 5 つの文脈内例と貪欲デコード。HardMultiQA は大きなモデルの主な事実知識ベンチで、WikiWebFacts は HardMultiQA が難しすぎうる小さいモデルや初期チェックポイントで有用。ベース用・指示チューニング用のデータセットとプロトコルを Hugging Face で公開 (p.9)。
- **教育・専門家ベンチ (2.3)**: どちらも実際のユーザーシナリオに基づいて設計。Alice AI へのクエリから始め、最も関連するタスク種別を特定し、回答の作成と検証に専門家を関与させた (p.9)。
  - **教育ベンチ (2.3.1)**: 教育関連クエリは Alice AI の重要な用途で、学校レベルと大学レベルを別に評価。集計・匿名化したユーザークエリから、学校・大学の課題に関するものを選んだ。科目専門の注釈者が問題文をレビューして参照回答を準備した。従来の試験ベンチと異なり、特定の試験の構造でなく、ユーザーが実際に尋ねる内容を反映した分布。ロシア語・文学・歴史・英語・学校数学・大学数学を対象とする (p.9)。一部のクエリは教科書・試験などの公開ソース由来の可能性があるため、データ汚染によるスコアの水増しを避けようと、学習コーパスをベンチ質問と回答の n-gram 重複で検索し、一致する学習データを除去した (p.9)。
  - **専門家ベンチ (2.3.2)** ExpertFactsQA: HardMultiQA の誤り分析で専門的職業領域が改善すべき重要領域として浮かんだ。HardMultiQA にもこうした質問はあるが、範囲の広さのため個別領域の評価が難しい。そこで医学と法律の別ベンチを作り、ユーザークエリに頻出し、現行モデルが大きく間違えるトピックを優先した (p.9, p.10)。各ベンチは、集計・匿名化した Alice AI へのクエリから開始し、複数の内製モデル・実験チェックポイント・外部モデルで回答を生成する（1 つのモデルの弱点への偏りを避ける）。ドメイン専門家が生成回答の事実誤りと不正確さを特定し、LLM 判定で確実に採点できる曖昧さのない質問を構築する。質問形式は直接的な事実質問・理論質問・選択式・事例ベースの問題 (p.10)。
  - 各質問は第 2 の専門家が作成者の回答を見ずに独立に回答し、食い違いは第 3 の専門家がレビューして質問文や参照回答を必要に応じて修正する。この過程で初期注釈の約 20% が修正され、曖昧さや条件欠落の解消が多かった (p.10, Figure 5)。
- **推論ベンチ (2.4)**:
  - **2.4.1 学術・数学・コード**: MMLU-Pro [6] と SuperGPQA [7] を幅広い学術知識と推論に使う（SuperGPQA は科目網羅が特に有用）。プロンプトは推論トレース付きデモを含む。ロシア語では、複数科目にわたる統一国家試験（EGE）の Part A に基づく内部ベンチを追加で使う。MATH-500（MATH [8] 由来）が標準的な数学比較を提供し、上述のロシア語の学校・大学ベンチで補う。プログラミングは BigCodeBench [9] と LiveCodeBench [10]。HumanEval [11] と MBPP [12] はこの規模のモデルには比較的易しく、プロンプト形式とデモ数に敏感 (p.10)。
  - BigCodeBench は、ライブラリを用いる実用的な Python プログラミングを試験する。供給されたテストの一部が意図した挙動を十分確認していないことが分かった。プログラミング専門家が失敗を調査し、一部タスクのテストを修正または拡張したため、本論文の結果は修正版テストスイートを使う。LiveCodeBench はアルゴリズムの発見と実装を要する。推論を除くプロトコルはこれらのタスクには不自然で、アルゴリズム的問題解決についての情報が少ないため、推論デモを使う (p.10)。
  - **2.4.2 ベースモデル推論のプロンプトとサンプリング**: 推論評価はデモに特に敏感。質の高さと長さの双方が、内製・公開ベースモデルのスコアを大きく変える。Figure 6 は MATH-500 でこの影響を示す。モデルごとに反応は異なるが、概ね長いデモトレースほど性能が向上する。標準的な推論ベンチでは、複数モデルで一貫して高いスコアを出すデモを選んだ (p.11, Figure 6)。
  - 難しい問題ではデモが推論長を制約しうる。ゼロショットプロンプトを使い、どれだけ推論するかをモデルに任せる。ベースモデルは書式エラーを起こしやすくサンプル間でも結果が大きくばらつくため、多数の独立生成による pass@k を使う。ベースモデル推論を大きな k の pass@k で調べる関連研究 [13] もあり、[[wiki/entities/nvidia|NVIDIA]] は Nemotron-3-Super-120B-A12B-Base の AIME 2024 pass@32 を報告している [14] (p.11)。
  - このプロトコルを Codeforces の競技プログラミングと、AIME・HMMT・IMO-AnswerBench の数学ベンチに適用する。特に推論段の後に有益。成功サンプルが少なくてもデモなしで難問を解ける Qwen3.5-35B-A3B-Base と Nemotron-3-Super-120B-A12B-Base でもうまく機能する。GLM-4.5-Air と DeepSeek-V4-Flash はこのゼロショット設定で大幅に悪く、情報量が少ない (p.11)。
- **長文脈ベンチ (2.5)**: 報告する長文脈評価は最大 128K トークン。学習には中間の 256K 拡張段があり、最終段は 128K（Table 5）で、報告スコアは 256K での性能を示さない。孤立した事実検索より、長い会話と複数文書の実用に重点を置く。[[wiki/entities/longmemeval|LongMemEval]] [15] は長い対話履歴中の情報の発見・結合・更新を試験する。ベースモデル用プロンプトは 1 つの長い対話を 4 つの質問で再利用し、利用可能な文脈予算内でデモを保持する (p.11)。FinQA [16] も 128K トークンに拡張した。元のベンチは財務報告書から情報を抽出して計算を行う。この版では多数の文書を 1 つの文脈に結合し、回答前に関連情報の特定を要する (p.12)。
- **エージェントベンチ (2.6)**: ベースモデルはエージェント的な対話に直接適応していないため、比較するすべてのベースモデルに同一のエージェントデータセットで SFT をかけてから評価する。フル RL は絶対スコアをさらに改善するが、事前学習実験間の重要な差は SFT 後に既に見える。スイートは、ユーザー・サービスとの対話向けに τ²-bench [17] と VitaBench [18]、計画向けに DeepPlanning [19]、ソフトウェアエンジニアリング向けに SWE-bench Verified [20] と OpenHands [21]。ベースモデルが対話全体をまだ完遂できない場合に、エージェント軌跡の個々のステップを評価するプロキシベンチも開発した (p.12)。

### 主結果

#### Table 1 | 知識と中核能力のスコア（%）

評価は特記なければ 5 デモ、CultCat は 4、コードタスクは 1 デモ。TriviaQA と MATH-500 は LLM 判定。MATH-500 は拡張推論デモを使用。BigCodeBench は修正版テストを使用。全モデルとも vLLM・temperature 0。原表では各行の最良値が太字、次点（異なる値）が下線（OCR では書式が失われている。ここでは各行の最高値を「★」で示すが、次点は示さない）(p.3)。

| Benchmark | Lang. | AliceAI-Foundation-80B-A3B-Base | Alice AI LLM 235B Base | Qwen3.5-35B-A3B-Base | GLM-4.5-Air-Base (106B-A12B) | Nemotron-3-Super-120B-A12B-Base | DeepSeek-V4-Flash-Base (284B-A13B) |
|---|---|---|---|---|---|---|---|
| **Factual knowledge** | | | | | | | |
| WikiWebFacts | RU | 86.5★ | 86.2 | 62.4 | 70.2 | 72.8 | 83.2 |
| HardMultiQA | RU | 67.9★ | 65.9 | 47.2 | 48.6 | 54.5 | 65.4 |
| CultCat | RU | 86.5★ | 81.2 | 59.2 | 59.1 | 66.3 | 80.7 |
| TriviaQA | EN | 79.0 | 84.0 | 71.4 | 83.5 | 89.8★ | 89.4 |
| **Education** | | | | | | | |
| EduBench Russian | RU | 74.2★ | 71.1 | 42.9 | 39.0 | 44.0 | 67.7 |
| EduBench Literature | RU | 73.8★ | 72.0 | 51.8 | 51.4 | 55.8 | 69.1 |
| EduBench History | RU | 82.0★ | 76.7 | 65.9 | 62.8 | 70.2 | 76.9 |
| EduBench English | RU | 76.1 | 74.9 | 71.7 | 67.2 | 71.3 | 82.9★ |
| **Expert knowledge** | | | | | | | |
| ExpertFactsQA Medicine | RU | 63.6★ | 59.9 | 59.0 | 50.6 | 42.3 | 60.7 |
| ExpertFactsQA Law | RU | 49.6★ | 46.5 | 27.9 | 22.5 | 24.3 | 40.5 |
| **Examinations** | | | | | | | |
| EGE CoT | RU | 90.5 | 93.3★ | 84.7 | 77.8 | 84.3 | 90.3 |
| MMLU-Pro CoT | EN | 66.8 | 68.2 | 63.2 | 58.4 | 69.9★ | 66.5 |
| SuperGPQA CoT | EN | 44.3 | 43.5 | 43.6 | 35.4 | 46.6★ | 46.1 |
| **Mathematics** | | | | | | | |
| MATH-500 | EN | 91.1★ | 72.6 | 81.9 | 60.2 | 84.8 | 80.7 |
| EduBench Math | RU | 79.3 | 75.3 | 80.0★ | 56.9 | 69.7 | 76.3 |
| EduBench Math University | RU | 70.1★ | 63.0 | 69.9 | 51.4 | 67.4 | 68.6 |
| **Programming** | | | | | | | |
| BigCodeBench 1-shot pass@1 | EN | 48.3 | 49.8★ | 43.5 | 44.5 | 48.8 | 49.1 |
| LiveCodeBench v5-6 CoT 1-shot pass@1 | EN | 50.5★ | 15.4 | 50.4 | 22.6 | 50.4 | 38.1 |
| **Long context** | | | | | | | |
| FinQA 128k | EN | 74.1★ | 44.6 | 73.5 | 35.5 | 71.7 | 74.1★ |
| LongMemEval 128k | EN | 64.6 | 31.4 | 55.6 | 50.6 | 64.8 | 68.0★ |

（p.3, p.4, Table 1。★は本ページで付した各行の最高値の目印で、原表の太字位置を OCR から読み取れないため再計算した。FinQA 128k は 74.1 で DeepSeek と同値のため両方に付す。）

- 論文本文: 事実・教育・専門知識の 10 ベンチ中 8 つで首位。ロシア文化・言語・文学・歴史・医学・法律で特に強い。試験ベンチでは強い公開モデルと同程度。MATH-500・大学数学・少数ショット LiveCodeBench で本比較の最高スコア。FinQA 128K では DeepSeek と並び、LongMemEval では 2 位の Nemotron に 0.2 pp 差で届かない (p.4)。
- 図: 先頭の図 (p.3) は選択ベンチ結果の要約。EduBench School は、ロシア語・文学・歴史・英語の各科目スコアの単純平均、ExpertFactsQA は医学と法律の平均。Alice 235B の推論スコアは Table 2 に載らない追加の参考結果で、図には Alice AI LLM 235B Base の IMO-AnswerBench pass@8 = 69.8、LiveCodeBench v5-6 pass@8 = 48.7 が示されている（PDF 画像で確認。Table 2 の本モデル 88.7 / 82.9、Qwen3.5 84.5 / 82.1、Nemotron 64.5 / 59.8 と同じ図に並ぶ）(p.3)。他の図内の値は Table 1 と一致する（EduBench School は本モデル 76.5・Alice 235B 73.7・Qwen3.5 58.1・Nemotron 60.3・DeepSeek 74.2、ExpertFactsQA は 56.6・53.2・43.5・33.3・50.6）(p.3)。
- 再計算（参考）: EduBench School（本モデル）= (74.2+73.8+82.0+76.1)/4 = 76.525、ExpertFactsQA（本モデル）= (63.6+49.6)/2 = 56.6。これらは図の値ではなく、表から計算した値である。

#### Table 2 | ゼロショット推論評価（%）

DeepSeek-V4-Flash-Base は、試した評価設定でスコアがゼロ近くにとどまったため除外。全モデルを vLLM で temperature=1.0、repetition_penalty=1、presence_penalty=1.5 で評価。各行の最高値が太字（OCR では書式が失われ、★で示す）(p.4)。

| Benchmark | Lang. | AliceAI-Foundation-80B-A3B-Base | Qwen3.5-35B-A3B-Base | Nemotron-3-Super-120B-A12B-Base |
|---|---|---|---|---|
| **Advanced reasoning** | | | | |
| AIME 2026 pass@32 | EN | 96.7★ | 96.7★ | 90.0 |
| HMMT Feb 2026 pass@32 | EN | 96.9★ | 87.9 | 66.7 |
| IMO-AnswerBench pass@8 | EN | 88.7★ | 84.5 | 64.5 |
| Codeforces CPP pass@8 | EN | 68.9 | 73.7★ | 56.6 |
| LiveCodeBench v5-6 pass@1 | EN | 60.4★ | 51.9 | 34.7 |
| LiveCodeBench v5-6 pass@8 | EN | 82.9★ | 82.1 | 59.8 |

（p.4, Table 2）

- 本文: IMO-AnswerBench・HMMT・LiveCodeBench で首位、AIME は同率首位 (p.4)。Codeforces CPP では Qwen3.5-35B-A3B-Base（73.7）が本モデル（68.9）を上回る (p.4, Table 2)。

#### Table 22 | 推論段の前後の性能（%）

星付き OlympBench サブセットは既存の英語競技問題から内部で構築 (p.35)。

| Benchmark | Lang. | Before reasoning stage | After reasoning stage | Change(pp) |
|---|---|---|---|---|
| **Programming** | | | | |
| Codeforces C++ 0-shot pass@8 | EN | 23.3 | 68.9 | +45.6 |
| LiveCodeBench v5-v6 0-shot pass@5 | EN | 37.1 | 80.9 | +43.8 |
| LiveCodeBench v5-v6 CoT 1-shot pass@5 | EN | 63.13 | 69.03 | +5.90 |
| **STEM competitions** | | | | |
| OlympBench Phys/Chem pass@8* | EN | 51.81 | 85.54 | +33.73 |
| **Conventional mathematics** | | | | |
| MATH-500 | EN | 86.6 | 91.1 | +4.5 |
| EduBench Math | RU | 78.9 | 79.3 | +0.4 |
| EduBench Math University | RU | 67.9 | 70.1 | +2.2 |
| **Advanced mathematics** | | | | |
| AIME 2026 pass@32 | EN | 33.3 | 96.7 | +63.4 |
| HMMT Feb 2026 pass@32 | EN | 24.3 | 96.9 | +72.6 |
| IMO-AnswerBench pass@8 | EN | 30.7 | 88.7 | +58.0 |
| OlympBench Math pass@8* | EN | 58.82 | 94.1 | +35.28 |

（p.35, p.36, Table 22。変化列は全行を再計算して一致を確認）

- 同じコールドスタート SFT を両チェックポイントに適用すると、推論段を追加したチェックポイントは pass@1 で HMMT 2026 が 3.8 pp、Codeforces が 6.6 pp 高かった。推論段が単に応答形式を教えるだけではないことを示唆する (p.36)。

#### Table 23 | 推論段の前後のチェックポイントのエージェント評価（同一コールドスタート、%）

| Benchmark | Before reasoning+cold start | After reasoning+cold start | Change(pp) |
|---|---|---|---|
| BFCL acc pass@1 | 67.8 | 69.2 | +1.4 |
| DeepPlanning travel composite pass@1 | 15.8 | 20.8 | +5.0 |
| DeepPlanning shopping acc pass@1 | 26.7 | 29.2 | +2.5 |
| Tau2 pass@1 | 69.1 | 73.8 | +4.7 |
| Tau2 pass@4 | 93.1 | 94.9 | +1.8 |
| VitaBench pass@1 | 15.7 | 23.6 | +7.9 |
| VitaBench pass@4 | 36.5 | 52.0 | +15.5 |
| SWE-bench Verified, OpenHands pass@1 | 31.0 | 54.2 | +23.2 |

（p.36, Table 23。変化列を再計算して一致を確認）

- 論文の解釈: 列挙された全ベンチ（pass@1 と pass@4 の両方を含む）でスコアが上がり、推論段の恩恵がコールドスタート後のエージェントタスクにも及ぶ (p.36)。

### Ablation・分析

#### Table 7 | 逐次アブレーション（%）

構成は Table 6。各行の最良値が原表で太字（OCR では書式が失われ、★で示す）(p.13)。

| Benchmark | Lang. | Baseline | + Data | + Architecture | + Hyperparameters |
|---|---|---|---|---|---|
| HardMultiQA | RU | 51.19 | 56.10 | 58.00 | 60.00★ |
| ExpertFactsQA Medicine | RU | 55.27 | 59.20★ | 57.90 | 58.40 |
| WikiWebFacts, Wiki subset | RU | 76.51 | 80.30 | 79.80 | 81.30★ |
| ExpertFactsQA Law | RU | 38.04 | 44.70 | 49.70★ | 49.50 |
| **Group mean（事実・専門知識）** | | 55.25 | 60.08 | 61.35 | 62.30★ |
| MATH-500 | EN | 56.39 | 63.10 | 63.90 | 65.70★ |
| EduBench Math | RU | 64.92 | 66.30 | 64.90 | 69.50★ |
| Math Textbooks | RU | 85.19 | 88.90 | 87.40 | 91.00★ |
| **Group mean（数学）** | | 68.83 | 72.77 | 72.07 | 75.40★ |
| MBPP 1-shot pass@1 | EN | 72.55 | 75.40 | 78.10 | 78.40★ |
| MBPP 1-shot pass@5 | EN | 83.59 | 85.00 | 88.80★ | 87.40 |
| HumanEval 1-shot pass@1 | EN | 64.66 | 73.00 | 73.30★ | 71.80 |
| HumanEval 1-shot pass@5 | EN | 77.91 | 83.40 | 87.70★ | 85.30 |
| **Group mean（プログラミング）** | | 74.68 | 79.20 | 81.98★ | 80.73 |
| MMLU-Pro CoT | EN | 52.70 | 55.90 | 60.90★ | 56.80 |
| MMLU-Pro CoT | RU | 54.00 | 55.60 | 57.20 | 59.30★ |
| **Group mean（MMLU-Pro）** | | 53.35 | 55.75 | 59.05★ | 58.05 |
| **Overall macro-average** | | 63.03 | 66.95 | 68.61 | 69.12★ |

（p.13, p.14, Table 7。★は各行の最高値で、本ページで再計算して付した。Group mean の見出し名は原表では空欄で、行の並びからグループを補った。再計算で各 Group mean と macro-average（4 グループ平均）が原表と一致することを確認。）

- 論文の読み: 3 要素すべてが macro-average で全体性能を改善する。データ混合の更新は 4 グループ全部と報告 13 指標すべてを改善する。アーキテクチャ変更はプログラミングと推論で最大の向上を与え、事実知識も改善する。改訂ハイパラは主に数学を改善し、事実系にも追加の向上がある。3 要素を含む構成は最高の macro-average を達成し、13 指標中 7 指標で最良 (p.14)。
- 本ページの再計算: macro-average の段階的変化は +3.92（Baseline→+Data）、+1.66（+Data→+Architecture）、+0.51（+Architecture→+Hyperparameters）。表の値からの引き算による。
- Table 7 の注意: 「+Architecture」は MMLU-Pro CoT（EN）で +Hyperparameters より高く（60.90 対 56.80）、プログラミングの Group mean も +Architecture（81.98）の方が +Hyperparameters（80.73）より高い。ハイパラ変更は全指標で一様には改善していない (p.13, p.14, Table 7)。

#### 学習設定に関する分析

**Table 9 | 2T トークン後の、元の設定とバッチ半減設定のダウンストリーム比較。**

| Metric | lr=7.8e-4, bs=16M | lr=5.5e-4, bs=8M | Difference |
|---|---|---|---|
| Mean score | 63.98% | 64.44% | +0.46 pp |

（p.20, Table 9）

- バッチを小さくした設定の方が良かった。補正なしの有意水準 p < 0.05 で、10 ベンチで改善、1 ベンチで悪化、残る 48 ベンチは有意な変化なし。予測バッチサイズが臨界値を超えていた、LR 予測が最適でなかった、あるいは両方と示唆される (p.20)。
- このずれが関数形と検証データのどちらに由来するかを調べるため、検証損失による順位と、選んだベンチスイートの平均スコアによる順位を比較。保持した学習文書での損失の順位一致スコアは 42% のみ。そこでベンチデータ、複数ドメインの関連 Web 文書、プログラミングベンチとの一致で選んだコードデータセットで損失を測り、Table 10 に順位一致スコアを示す (p.20)。

Table 10 | 損失による順位とベンチ平均スコアによる順位の一致。

| Evaluation dataset | Ranking agreement(%) |
|---|---|
| Held-out training documents | 42% |
| Selected code validation set | 94% |
| Selected benchmark validation set | 93% |
| Selected web validation set | 87% |

（p.21, Table 10）

- 代替データセットは異なる予測を出した。実験で最良の単一データセットを明確に特定できなかったため、最も強い候補の複数の予測を平均した。平均と標準偏差が Table 8 の「revised validation sets」（8.2e-4±2.1e-4）(p.21)。
- **予測 LR での学習安定化 (4.3.3)**: ベースラインの走りですでに MoE 活性の急成長とそれに続く損失スパイクが出ていた。当初は LR が高すぎると疑った。層数を減らしつつ層幅を同じにしたモデルで不安定性を再現でき、はるかに低い計算コストで安定化手法を試せた。4.2.1 の手法で、スケーリング則が予測した LR での最終モデルの安定学習が可能になった (p.21)。

#### その他の分析（詳細は手法の節にも記載）

- KDA 採用の根拠（5-15B）: 損失 約 0.02 低下、数学 約 2〜6 pp、MMLU-Pro CoT 5 ポイント、教育と情報抽出 2〜4 ポイント (p.17)。
- Block AttnRes 採用の根拠（5-15B）: 損失 約 0.017 低下、MMLU-Pro CoT（RU・EN）約 3 ポイント、GSM8K CoT（EN）4.9 ポイント、教育ベンチ 4〜5 ポイント (p.19)。
- 事実 Web 文書: 上位 5 件の取得 URL のうち最終選別を生き残るのは 35%、生コーパスにあるが破棄されるのが 24%、生コーパスに存在しないのが 41% (p.26, Figure 17)。
- 事実データ拡張: Table 12 の WIKIBENCH 実験、拡張 30% 時の HardMultiQA 向上（短い学習で約 3 pp、長い学習で約 5 pp）(p.27, p.28)。
- 無関係文脈への頑健性: 診断ベンチで 30〜40% の相対低下 → 10% (p.23)。
- 数学: 推論トレース長・多数決フィルタ・難易度の分析 (p.38)。
- エージェント: 事前学習でのツール利用データの有無で、SFT 後と RLVR 後の性能・安定性が変わる (p.39)。
- 検索軌跡の事前学習への追加で BrowseCompPlus 約 3 pp、SWE 系データで SweProxy 7 pp・SWE 評価 3 pp (p.41)。
- コード Web 拡張: FixEval +14.7 pp、LiveCodeBench pass@5 +6.5 pp、MBPP・EvalPlus +2〜3.5 pp (p.34)。
- 法律: 5 pp（小規模）、医学: 教育ベンチ 2.7 pp（短い学習）・専門家ベンチ 4 pp（長い学習）(p.31, p.32)。
- 数学拡張: 全評価ベンチで 3〜10 pp (p.34)。

### 制約・限界・失敗ケース

論文は「Limitations」節を持たない。本文中で述べられる限界・失敗は次のとおり。

- **検証損失は下流性能の悪い予測子**: 保持した学習文書の損失は順位一致 42% (p.20, Table 10)。
- **256K の性能は未確認**: 報告する長文脈スコアは 128K までで、256K での性能は示されていない (p.11)。
- **小規模で効いた手法のスケール時の失効**: 事実データ拡張の複数手法は、組み合わせる・目標設定で評価する・大規模に適用すると有意でなくなった (p.27)。短い継続事前学習で効いた拡張は、長い事前学習で期待した向上が出ないこともあった (p.27, p.28)。
- **不安定性**: スケーリング則の LR で MoE 活性が急成長して損失スパイクが発生。ルーター Z-loss・DeepSeek 動的バイアス・clipped SwiGLU・GLU 置換では解決しないか、性能が下がった (p.14)。
- **合成 QA の副作用**: 曖昧さと回答形式の偏り（デモへの感度）が出る (p.28〜p.30)。
- **長文脈の過度な依存**: 文書根拠付き QA のみだと無関係文書に弱くなる (p.23)。
- **広い STEM 選別の副作用**: 工学ベンチは上がるが他では性能低下 (p.35)。
- **DeepSeek-V4-Flash-Base と GLM-4.5-Air はゼロショット推論でスコアが低く**、比較から外す（DeepSeek は Table 2 から除外、GLM は評価プロトコルが情報的でないと述べる）(p.4, p.11)。
- **内部 AWM 評価の信頼性**: 壊れた環境とノイズのあるタスクがあり、絶対スコアは慎重に解釈すべき (p.40)。
- **ベンチ設計上の注記**: WikiWebFacts は最強モデルでは飽和しやすい。検索アクセスがあると多くの質問が易しくなる (p.7)。BigCodeBench は修正版テストを使うため、公開スコアと直接比較できない (p.10)。
- **計算資源が非公開**: GPU 台数・学習時間などは本文に記載がない。
- **論文中の記載ゆれ**: Table 12 の変化列は pp を意味するが「%」で記される (p.27)。7.3 の「Qwen3A-35B-Base」は Qwen3.5-35B-A3B-Base を指すと見られる (p.38)。
- **比較の公平性**: エージェント評価は共通の SFT 手順が前提で、Table 1・2 は本モデルが推論段後のチェックポイント、比較モデルは公開ベースモデルである (p.2, p.5)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 総/活性パラメータ | 80B / 約 3B | MoE、512 エキスパート中 10 選択 + 共有 1 | (p.1, p.12) |
| 事前学習トークン（General） | 17.5T | 8192 コンテキスト | (p.12, Table 5) |
| 総学習トークン（4 段合計） | 17.5T + 50B + 240B + 280B | 各段の値 | (p.12, Table 5) |
| WikiWebFacts | 86.5% | 本モデル。DeepSeek-V4-Flash-Base 83.2%、Nemotron-3-Super 72.8% | (p.3, Table 1) |
| HardMultiQA | 67.9% | 本モデル。DeepSeek-V4-Flash-Base 65.4%、Nemotron-3-Super 54.5% | (p.3, Table 1) |
| MATH-500 | 91.1% | 本モデル（5 デモ・LLM 判定） | (p.4, Table 1) |
| LiveCodeBench v5-6 CoT 1-shot pass@1 | 50.5% | 本モデル。Qwen3.5・Nemotron は 50.4% | (p.4, Table 1) |
| AIME 2026 pass@32 | 96.7% | ゼロショット。Qwen3.5 も 96.7% | (p.4, Table 2) |
| HMMT Feb 2026 pass@32 | 96.9% | ゼロショット | (p.4, Table 2) |
| IMO-AnswerBench pass@8 | 88.7% | ゼロショット | (p.4, Table 2) |
| LiveCodeBench v5-6 pass@8 | 82.9% | ゼロショット | (p.4, Table 2) |
| WikiWebFacts 規模 | 全 1,365 問（最大トピック History 186 問） | 公開ベンチ | (p.6, Figure 1) |
| HardMultiQA 規模 | 全 670 問（Options 250・Open answer 220・Error detection 120・Strict list 59・Non-strict list 21） | 公開ベンチ | (p.8, Figure 4) |
| Codeforces CPP pass@8 | 68.9%（Qwen3.5 は 73.7%） | ゼロショット | (p.4, Table 2) |
| 逐次アブレーション macro-average | 63.03 → 66.95 → 68.61 → 69.12 | Baseline → +Data → +Architecture → +Hyperparameters | (p.14, Table 7) |
| 損失順位と下流順位の一致率 | 42%（保持文書）/ 94%（コード）/ 93%（ベンチ）/ 87%（Web） | 検証データ別 | (p.21, Table 10) |
| 予測 LR（batch 33M） | 5.1e-4（元の検証セット）→ 8.2e-4±2.1e-4（改訂版） | Muon+linear | (p.20, Table 8) |
| 推論段の向上（AIME 2026 pass@32） | 33.3 → 96.7（+63.4 pp） | 推論段の前後 | (p.36, Table 22) |
| 推論段の向上（SWE-bench Verified, OpenHands pass@1） | 31.0 → 54.2（+23.2 pp） | 同一コールドスタート後 | (p.36, Table 23) |
| MoE 出力 Z-loss | 学習速度のオーバーヘッドなし（Gated RMSNorm は約 5% 低速） | — | (p.14) |
| Muon の optimizer step | 約半減 | 最終学習 | (p.17) |
| 8B 分類器のカスケード | 関連文書の約 95% を保持、計算コスト 10 倍超削減（全体適用は 200,000 GPU 時間超） | 事実 Web 選別 | (p.26) |
| 数学 Web コーパス | 177B トークン（UltraData-Math-L2 37B、Nemotron-CC-Math-v1 (4plus) 59B） | フィルタ後 | (p.33, Table 18) |
| 数学拡張 | 115B トークン（Nemotron-MIND v1 81B、UltraData-Math-L3 89B） | 19 形式・Web の約 10% に適用 | (p.34, Table 20) |
| MaRS | 27B トークン | 約 1M 問（抽出 980M 問の約 0.1%） | (p.36, p.37) |
| エージェントコーパス（CRUD） | 7B トークン | 4 軌跡/タスク | (p.40) |
| 検索軌跡 | 約 1B トークン、10,000 問 | BrowseCompPlus 約 +3 pp | (p.41) |

## 未収録数値と理由

- 参考文献の年号・arXiv ID（[1]〜[46]）: 研究内容ではない書誌情報のため (p.43〜p.45)。
- Appendix A の著者名・謝辞: 研究内容ではないため (p.42, p.43)。
- 図中の数値（Figure 6, 7, 8, 14, 16 などの曲線・棒のプロット値と軸目盛り）: OCR 対象外で、主結果は表と本文に収まっているため転記していない（Figure 6 は論文自身が近似の曲線と注記）。Figure 1・4（問数の内訳）、Figure 17・18・19・21 は図中の値を本文に収録した。p.3 冒頭の要約図（番号なし）の値は、Table 1・2 に無い Alice 235B の 2 値（69.8・48.7）を含め本文の主結果の節に記載した（p.3）。
- 式 (1)〜(5) の記号に含まれる添字・係数: 定義は本文で記述、数値ではないため。
- 脚注 URL のページ番号・節番号（Section 2.2.1 など）: 内部参照のため。
- 節番号 6.2・6.7（p.24, p.30）: 数値ではなく節見出しの番号のため（初回実行の check_coverage.py が挙げた未収録候補 2 件はこれのみで、修正後の再実行では 0 件。他の high 数値は収録済み）。
- 出所不明候補のうち 76.525・56.6・3.92・1.66・0.51 は本ページでの再計算値で、論文の値ではない旨を本文に明記済み。2003 は Table 16 の法令日付（Federal Law No. 131-FZ of October 6, 2003、p.31）で、OCR の文字間スペースによる検出漏れ。2611.34529 は依頼で与えられた arXiv ID。

## What it changes in the wiki

- **[[wiki/concepts/linear-attention]]**: KDA（行ごとの減衰）を 3:1 で full attention と混ぜた 80B-A3B の実例、Gated DeltaNet 比の 5-15B アブレーション（損失 約 0.02 低下、数学 +2〜6 pp、MMLU-Pro CoT +5）を追記する候補。
- **[[wiki/entities/moonshot-ai]]**: Kimi Linear（KDA）、Attention Residuals、Kimi K2 の拡張原則が、Yandex の from-scratch モデルに採用された事例（外部での採用実績）。
- **既存ページへの追記候補**:
  - [[wiki/concepts/attention-residuals]]: 本論文の Block AttnRes（ブロック 8 層、チェックポイント境界によるメモリ 3× → 2×、Block で 1×）と 5-15B での効果（損失 約 0.017 低下）(p.18, p.19)。
  - [[wiki/concepts/muon-optimizer]]: FSDP 下での分散 Newton-Schulz（LPT スケジューリング + パイプライン、optimizer step 約半減）(p.16, p.17)。
  - [[wiki/concepts/gated-deltanet]]: KDA との差（行ごとの減衰）と 5-15B での置換効果 (p.17)。
  - [[wiki/concepts/midtraining]]: 推論段（最終段への推論データ集中）と事前学習へのツール利用軌跡の混入 (p.35, p.36, p.38, p.39)。
  - [[wiki/concepts/data-augmentation]]: 事実・数学・コード・STEM 拡張と、短期で効いた手法が長期学習で効かなかった点、合成 QA の副作用と正則化効果 (p.27〜p.30, p.33, p.34)。
  - [[wiki/concepts/scaling-laws]]: 検証データ依存（損失と下流順位の一致 42% 対 87〜94%）と LR 予測の差 (p.20, p.21)。
- 新規 concept 候補（既存ページが無い項目）: MoE 出力 Z-loss（活性爆発の抑制）。
- 新規 entity 候補: Yandex（Alice AI）、WikiWebFacts / HardMultiQA（ベンチ）。
- [[wiki/catalog/llm-core-tech-catalog]] / [[wiki/catalog/model-architectures-catalog]] / [[wiki/catalog/llm-finetuning-knowhow-catalog]] への行追加候補（出典は論文のみ）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/linear-attention]]
- [[wiki/entities/moonshot-ai]]
- [[wiki/concepts/attention-residuals]]
- [[wiki/concepts/muon-optimizer]]
- [[wiki/concepts/gated-deltanet]]
- [[wiki/concepts/midtraining]]
- [[wiki/concepts/data-augmentation]]
- [[wiki/concepts/scaling-laws]]

> Full text: [[raw/papers/AliceAI_Foundation_80B_A3B_Base]]
