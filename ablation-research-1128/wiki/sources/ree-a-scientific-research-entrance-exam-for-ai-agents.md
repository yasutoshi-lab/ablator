---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/REE_A_Scientific_Research_Entrance_Exam_for_AI_Agents.pdf
sidecar: raw/papers/REE_A_Scientific_Research_Entrance_Exam_for_AI_Agents.md
tags: [paper, benchmark, ai-agent, autonomous-research, scientific-discovery, evaluation]
confidence: high
---

# REE: A Scientific Research Entrance Exam for AI Agents

## Citation

- **タイトル**: REE: A Scientific Research Entrance Exam for AI Agents
- **著者**: Zeqi Zhou, Minghao Liu, Jiarui Liu, Qingcheng Zeng, Rui Yang, Tianyu Liu, Zetao Yang, Wenqiang Zu, Enduo Zhao, Heng-Jui Chang, Lun-Hsin Kuo, Meng-Fu Chen, Haokai Zhao, Weijia Zhang, Jen-Tse Huang, Stephen Huang, Eli Cheung, Zhijing Jin, Mona Diab, Weihao Xuan（TokenWave AI〔米国 Palo Alto〕・東京大学・CMU・Northwestern・Weill Cornell Medicine・Yale・NTU・Stanford・Caltech・Harvard・UNSW・Johns Hopkins・Toronto ほか。p.1）
- **発表**: 2026-11（arXiv プレプリント。venue 記載なし）
- **arXiv**: 2611.34646
- **URL**: https://arxiv.org/abs/2611.34646
- **データ**: https://huggingface.co/datasets/Tokenwave-AI/REE(p.1)
- **OCR / 直読**: レイアウトモード OCR（GLM-OCR・PP-DocLayoutV3）をサイドカーとして取得。要直読の p.5・p.8・p.9・p.10・p.11・p.22 を PDF 原本のページ画像と pdftotext で突き合わせ、OCR の表・本文数値と差異がないことを確認した（差異なし）。図 4(b)・図 6・図 7・図 8 の図中ラベルの数値は p.9・p.10・p.11・p.22 の画像と pdftotext で読んだ。p.12（Table 4 の × 位置）と p.20（Table 7 の記号）も画像で確認した。

## Summary

REE（Research Entrance Exam）は、AI エージェントの「科学研究における反復改善能力」を測るベンチマークである。5 つの科学領域・23 ドメイン・100 件の自由度の高い研究問題（各問題は現役の研究分野から採り、ドメイン専門家がレビュー）で構成される(p.1)。各問題でエージェントは動作する starter solution を渡され、最大 12 時間で改善する。結果は starter を 0・指標の上限を 100 とする共通スケールの score B で表され、同じ held-out テストインスタンスで同等条件下に評価した expert solution（人間の確立済み解法）との差 margin M=B-E で比較する(p.2, p.5)。

4 つのフロンティアエージェントを評価した結果、平均 score は Claude Opus 5.5 が 39.6、GPT-6.1 Sol が 38.2、GLM-5.3 が 28.6、Grok 4.7 が 25.3、expert baseline は 24.4 だった(p.8, Table 3)。上位 2 者は expert を 86% と 81% の問題で上回り(p.8, Table 3)、5 領域すべてで平均 score が expert を超える(p.3)。平均して 2 時間以内に expert を超え、4 時間で最終 score の 87% に達する一方、最良解は 51% の問題で分野標準手法の調整、45% で既存手法の組み合わせであり(p.12)、最高平均 39.6 は上限 100 の半分にも届かない(p.3)。

## Key claims

### 何が新しいか（核心）

- **背景(p.1〜p.2)**: 反復改善は自律研究エージェントの有力な方式で、AlphaEvolve は解析・幾何・組合せ論・数論の 50 超の未解決問題に適用し、20% で既知の最良解を更新した(p.1)。AtCoder Heuristic Contest（4 時間）ではエージェントが 804 人の人間参加者を抑えて 1 位になった(p.2)。エージェント自身を改善する場合は再帰的自己改善（RSI）と呼ばれる(p.2)。
- **科学分野全般での反復改善の評価**: 反復改善（starter から変更→検証→採否を繰り返す）の評価は ML・計算機科学で広がっていたが、科学問題では既知の答えや合否基準との照合が主流で、改善を測るものも領域が限られていた(p.2)。REE は 100 問題・5 領域・23 ドメインに拡張した(p.2, p.4)。
- **人間基準を同条件で測る**: 既存ベンチマークの人間基準は、記録された競技結果（MLE-bench の Kaggle リーダーボード、ALE-Bench の順位）、文献引用値（AIRS-Bench・NatureBench の公表 SOTA）、エージェントと同条件で得た人間結果の 3 種に分かれる(p.4)。前 2 種はデータ・時間・計算量が異なる。REE は第 3 種で、全問題に expert solution を用意し、同じ held-out インスタンス・同じ 12 時間・エージェント以上の計算資源でオフライン実行して E を得る(p.4, p.5)。RE-Bench は同じ VM で人間専門家を走らせ、FrontierCS 2 は論文のコードを同じ held-out スイートで評価するが、REE はこれを全問題に提供する(p.4)。Agent4Sci も公表ベストモデルを再実行するが、エージェントの出発点として使い別個の基準にはしていない(p.4)。
- **固定された共通スケール**: 0 = starter、100 = 指標の上限という両端固定のスケールで、参照が改善すると動くスケール（RE-Bench: 参照解=1、MLRC-Bench: 上位エントリ=100、Agent4Sci: 公表ベストに対する改善量）と異なる(p.20)。RSI-Exam（start と bound の間に固定）や AI4AI-Bench も同種の固定スケールと位置づけられる(p.20)。
- **時間経過の評価**: 1・2・4・8 時間時点の中間解と最終解を held-out で評価し、5 チェックポイントでの進捗を追う(p.5)。他のベンチマークは検証データ上の running-best 曲線などにとどまる(p.20)。
- **「入試」という名前の意味**: 分野が新人研究者に求めること、つまり分野の問題を取り、その確立済みの解を改善すること、をエージェントに課すためだという(p.2)。
- **貢献(p.3)**: (1) 5 領域 23 ドメイン 100 問題のベンチマーク（問題・データ・grader・starter・expert を全公開）、(2) 人間基準つき共通スケールと run の時系列追跡、(3) フロンティアエージェントの知見（上位 2 者は大半の問題・全領域で expert を超え、早期に、既存手法に基づいて達成し、上限からは遠い）。

### 手法

ベンチマークの設計とタスク形式(p.4〜p.5)を再構成する。

**問題選定（3.1, p.4）**: 科学コミュニティが提起・評価・研究を続けている問題から、次の 3 条件を満たすものを選ぶ。(1) 自由度が高い（解はプログラムで、多数インスタンスに対する定量指標で採点され、正誤の二値にならない）、(2) 未見のインスタンスで自動評価できる、(3) タスクの予算内で実行できる人間設計の確立済み解がある。各問題は分野固有の目的と評価指標を保つ。例えばタンパク質配列から遺伝子系統樹を作る問題では、参照樹と異なる分岐の数で採点し、汎用の距離損失では捉えられない(p.4)。ドメイン専門家が問題設定に関与し全問題をレビューして、問題が適切に定式化され分野の現状を反映していることを確認した(p.4)。

**タスク形式（3.2, p.4〜p.5）**:
- エージェントは問題文（入出力と指標を定義）、starter solution（短く単純な手法による完全に動くプログラム。改良・置換・破棄は自由）、開発データ（手法の当てはめ・調整・進捗測定用）を受け取る。評価用のテストインスタンスは別に取り置かれる(p.4)。例: 英語文中の動詞性多語表現抽出では指標が F1 で、starter の held-out F1 は 0.319(p.4)。
- 実行は最大 12 時間・固定の計算予算内。エージェントはオフラインで動作し、公表済みの解や答えを取得できない(p.5, Section C)。この間にコードを書いて実行し、解のバージョンを保存し、停止時期を自分で決める。checker が常時使え、現在の解を開発データ上で評価条件下に実行してスコアを返す(p.5)。
- 実行後、最終解は別コンテナで held-out テストインスタンスに対して評価される。エージェントはこれを見ることがなく、実行中にスコアも得ない。タスクによっては、開発データに含まれない被験者や施設（発作検出における新規患者の記録など）から来るため、held-out の score は開発データを超えた汎化を測る(p.5)。1 つの grader が starter・agent 解・expert 解を同一インスタンスで採点する。タスク文に書かれた制限時間を適用し、失敗・時間超過・不正出力のインスタンスにはタスクで定めた失敗値を与える(p.5)。
- 時間経過評価: 各バージョンの保存時刻を使い、実行後に同じ grader が 1・2・4・8 時間時点で現行だったバージョンを held-out で評価する（エージェントはこれらの score を見ない）。最終解と合わせ 5 チェックポイントを得る(p.5)。

**指標（3.3, p.5）**:
- 各タスクの指標上限 v_ub は 3 通りで決める。89 タスクは指標が定義上取りうる最良値（F1=1、誤差=0 など。データ上で到達可能か否かは問わない）、7 タスクは問題自体から計算できる上限（例: 音響イベント検出で 2 人のアノテータが独立にラベルし、両方に対して任意の出力が達成できる最高の平均 F スコア 0.957）、4 タスクは指標に有限または利用可能な最良値がない（デシベル比など）ため、現行 SOTA 性能に基づく到達可能値の推定(p.5)。
- 変換式: B = 100·(v − v_start)/(v_ub − v_start)（式 (1)、[0,100] にクリップ。v_start は同一インスタンスでの starter の値）(p.5)。例: 多語表現タスクで F1=0.512、上限 1、starter 0.319 なら 100·(0.512−0.319)/(1−0.319) ≈ 28(p.5。再計算 28.3 で一致)。
- expert solution（5 種類。付録 A）は starter とは独立で、エージェントには見えない。公表結果は別のテストデータ・より多いデータ/時間/計算量で得られており REE スケールに直接載せられないため、REE が各 expert solution を同じ held-out・同じ 12 時間・エージェントのコード以上の計算量でオフライン実行して E を得る。E は原論文の報告性能と異なりうる(p.5)。
- margin M = B − E（正ならエージェントの最終解が expert を上回る）。全タスクでの平均 score、平均 margin、win rate（margin 正のタスクの割合）を報告する(p.5〜p.6)。

**構成（3.4, p.6〜p.7）**: 100 タスクは 5 領域・23 ドメイン・91 サブフィールドに分かれる（Table 2）。分類・回帰・構造化予測・逆問題・組合せ最適化などの問題型を含み、10 種のデータモダリティ（テキスト・時系列・分子・音声など）と 9 種の指標ファミリーを使う。1 ドメイン内でも幅があり、音響だけで分類・構造化予測・逆問題を含む(p.6)。各タスクについて問題文・starter・開発データ・held-out インスタンス・grader・expert solution と、starter の指標値・上限値を公開する(p.6〜p.7)。

#### Table 2: 5 領域・23 ドメイン・91 サブフィールドの構成(p.6, Table 2)

| 領域 | ドメイン | タスク数 | サブフィールド例 | モダリティ |
|---|---|---|---|---|
| Mathematics & Computing（20） | Operations research & planning | 6 | vehicle routing, crane scheduling, motion planning | mathematical instances, geometry |
| Mathematics & Computing（20） | Algorithms & discrete mathematics | 4 | sorting networks, circuit minimization | mathematical instances |
| Mathematics & Computing（20） | Statistical learning & forecasting | 4 | weakly supervised learning, change points | tables, graphs |
| Mathematics & Computing（20） | Geometry & graph drawing | 2 | graph drawing, computational geometry | geometry, graphs |
| Mathematics & Computing（20） | Automated reasoning & games | 2 | term rewriting, game-tree search | mathematical instances |
| Mathematics & Computing（20） | Continuous & black-box optimization | 2 | black-box optimization | mathematical instances |
| Physical Sciences & Engineering（25） | Materials science | 9 | crystal stability, topological materials | molecules, tables |
| Physical Sciences & Engineering（25） | Acoustics | 6 | source separation, sound events | audio |
| Physical Sciences & Engineering（25） | Chemistry | 5 | ligand binding, vapor pressure | molecules, images |
| Physical Sciences & Engineering（25） | Engineering & signal processing | 3 | design, mesh segmentation, compression | geometry, images |
| Physical Sciences & Engineering（25） | Physics & astronomy | 2 | quantum error correction, detectors | signals, tables |
| Life & Health Sciences（19） | Molecular biology & genomics | 9 | gene regulation, microscopy | tables, sequences |
| Life & Health Sciences（19） | Clinical medicine | 5 | dementia progression, MRI | text, images |
| Life & Health Sciences（19） | Neuroscience | 5 | motor decoding, brain age | signals, tables |
| Earth & Environmental Sciences（12） | Water, air & climate | 6 | air quality, wind power | signals, tables |
| Earth & Environmental Sciences（12） | Solid earth & geophysics | 4 | seismology, petrology | tables |
| Earth & Environmental Sciences（12） | Remote sensing & planetary science | 2 | urban mapping, wildfire | geometry, tables |
| Language, Society & Culture（24） | Linguistics | 8 | Latin morphology, phonetics | text, audio |
| Language, Society & Culture（24） | Science of science | 4 | research impact, scholarly networks | graphs, text |
| Language, Society & Culture（24） | Information & knowledge systems | 4 | fact checking, question answering | text |
| Language, Society & Culture（24） | Stylometry & media studies | 4 | authorship, stance | text |
| Language, Society & Culture（24） | Economics, finance & education | 2 | finance, urban mobility | graphs, text |
| Language, Society & Culture（24） | Music | 2 | harmony, musical key | audio |
| 合計 | 23 ドメイン | 100 | 91 sub-fields | |

領域ごとのタスク数の再計算: 20（6+4+4+2+2+2）、25（9+6+5+3+2）、19（9+5+5）、12（6+4+2）、24（8+4+4+4+2+2）、合計 100 で表と一致する。図 2(p.6)は領域別・モダリティ別・指標ファミリー別のタスク数の棒グラフで、本文中に個別数値のない図中値は読んでいない（OCR 対象外の図）。

#### 付録 A: expert solution の 5 種類(p.17)

| 種類 | 内容 | タスク数 |
|---|---|---|
| 1 | 問題の組織的評価（共通指標で順位づけされる）へのエントリ | 24 |
| 2 | 問題向けに査読論文または著者コードで公表された手法 | 36 |
| 3 | 問題のベンチマーク・データセット・ツールキットと共に公開された参照手法 | 20 |
| 4 | 問題向けの公開ツールで、広い利用・後続論文での使用・公式参照手法としての採用などの実績があるもの | 9 |
| 5 | starter と異なる分野の標準手法 | 11 |

合計 24+36+20+9+11=100 で一致。種類 1・2（問題自体のために作られた解）での結果は 5.2 節で別に報告される(p.17)。

#### 付録 B: 問題が難しい理由 5 つの状況(p.17)

- **未見のソース**: held-out が開発データに無いソースから来る。EEG の発作検出では各テスト記録が開発データに現れない固有のソースから来るため、見えている患者に調整した手法は新患者で通用しないことがある。
- **分野固有の指標**: 汎用損失が報いないものを報いる。遺伝子系統樹では、解が距離を出力し固定の neighbor-joining が木にする。スコアは根と枝長を無視して整理済み参照樹と異なる分岐の数を数えるため、平均的に正確な距離でも誤った木になりうる。
- **近似モデル**: 標準モデルがデータに反する近似である場合。量子誤り訂正のデコードで、供給される回路モデルは雑音を Pauli 誤りと近似するが、超伝導量子ビットの実測ショットには漏れ（leakage）や相関故障も含まれ、モデルだけに基づくデコーダでは扱えない。
- **強力な expert solution**: 成熟した手法が長年の専門家の仕事を符号化している。項書き換え系の合流性証明（一般には決定不能）では、独立した証明検証器が認証した主張だけが数えられ、expert solution は専門家が書いた prover ポートフォリオであり、超えるには 12 時間で同等の強さの prover を作る必要がある。
- **固定予算**: チェスの詰み探索では、局面ごとに詰みまでの正確な手数だけが得点され、各インスタンスの期限で手法が止められるため、探索の深さと時間のトレードオフが必要になる。

### 実験設定

エージェントは言語モデルをエージェントハーネスで動かしたもの(p.7)。

| エージェント | モデル | ハーネス | 備考 |
|---|---|---|---|
| Claude Opus 5.5 | Claude Opus 5.5 | Claude Code（開発元） | 最高の reasoning effort・最大コンテキスト |
| GPT-6.1 Sol | GPT-6.1 Sol | Codex（開発元） | 同上 |
| GLM-5.3 | GLM-5.3 | Claude Code | 同上 |
| Grok 4.7 | Grok 4.7 | Claude Code | 同上。開発元のハーネスではない |

(p.7, Section 4。いずれも自分で停止時期を決める。実行は「エージェントが止まる、または 12 時間」で終了し、最終解を評価。1 エージェント×1 タスクにつき 1 回の run のみ、p.7)

| 項目 | 設定 | 出典 |
|---|---|---|
| タスク数 N | 100（5 領域・23 ドメイン・91 サブフィールド） | p.6, Table 2 |
| 実行時間 | 最大 12 時間（ウォールクロック） | p.5 |
| 計算（run 中） | CPU 4・メモリ 16 GB・モデルインターフェース以外のネットワークなし。モデルの推論は計算予算の外で、トークン使用量は Table 6 に報告 | p.17, Section C |
| 最終解の評価 | 別コンテナで CPU 4・メモリ 8 GB、タスク文の制限時間内。starter と expert も同じ grader・同じメモリ・時間で評価 | p.18, Section C |
| コンテキスト窓 | 各モデルの最大値 | p.18, Section C |
| 保存バージョン | 各バージョンをタイムスタンプと消費トークン数付きで保存 | p.18, Section C |
| チェックポイント | 1・2・4・8 時間と最終（12 時間または停止時）の 5 点 | p.5, p.7 |
| 統計 | 平均 score B̄・平均 margin M̄・win rate W・W5（margin が 5 点超の割合）。B̄ と M̄ にはタスクをリサンプルする 95% ブートストラップ区間。2 解の比較はタスクごとの対応あり。領域・ドメイン等の平均は点推定 | p.7 |
| expert の頑健性確認 | expert が当該問題の組織的評価のエントリまたは問題向け公表手法であるタスクに限った M̄ と W も報告 | p.7 |
| 時系列指標の対象 | 5 チェックポイントすべてで評価された run のみ。2 エージェントを比較する指標（hour ごとの margin、最終 score に対する割合）は両者の run がそろったタスクで計算。他は各エージェント自身の run | p.7 |
| ケーススタディ | Claude Opus 5.5 と GPT-6.1 Sol（式 (2) の全統計で上位 2 者）の run を、保存バージョン・実験ログ・最終手法の 3 記録から分析 | p.7 |
| LLM judge | GPT-6 Astra（最高 reasoning effort・web 検索あり）の別セッション。4 つの run と expert を並べて読み、最終手法とその利得要素を記述し、2 上位エージェントの各タスクの最良最終手法の中核アイデアを論文・解説・公開コードに追跡 | p.7, p.18 |

式 (2)(p.7): B̄ = (1/N)ΣB_i、M̄ = (1/N)Σ(B_i − E_i)、W = (100/N)Σ1[B_i > E_i]、W5 = (100/N)Σ1[B_i − E_i > 5]。

**Grok 4.7 のハーネス問題(p.18, Section C)**: Grok 4.7 は Claude Code で動かすため、ターン終了時にテキストだけの返信で次のテスト実行などを予告し、ツール呼び出しを伴わないことが多い。Claude Code を非対話で実行するとツール呼び出しのないターンはタスク終了と見なされ、数時間を残して run が止まる。同じハーネスの GLM-5.3 はこのような終わり方をしない。したがって Grok 4.7 の score は Claude Code 上のものであり、専用ハーネスなら伸びる可能性がある(p.18)。

**測定量の定義（付録 H, p.21〜p.22）**:
- run length: run 開始からエージェントの停止までのウォールクロック時間。平均 run length と 6 時間以内に終わる割合はこの run について、残り時間は 12 − run length の中央値。残り 2 時間以上で終わるとは run length が 10 時間未満(p.21)。
- version 数: starter 以外の保存バージョン数の中央値、および図 7(a) の範囲別割合(p.21)。
- 5 チェックポイントすべてで評価された run: 12 時間点は最終解で、それ以前は当該時刻までの最後の保存バージョンを評価。B_h は [0,100] にクリップ。2 エージェントの hour ごとの margin は両者がすべてのチェックポイントで評価されたタスク上の B_h − E の平均（95% ブートストラップ区間付き）。時刻 h までに達した最終 score の割合は同じタスク上の B_h の平均を B_12 の平均で割ったもの。最終解が評価済みのうち最良とは B_12 ≥ max(B_1,B_2,B_4,B_8)（チェックポイント間のみの比較で、run が保存した全バージョンの比較ではない）。そうでなければ不足分は max(B_1,B_2,B_4,B_8) − B_12 で、5 点超の割合は全 run を分母にする。8 時間時点でまだ動いている run（run length が 8 時間超）が終盤に上昇とは B_12 > B_8、5 点超の上昇は B_12 − B_8 > 5 で、これらの割合は 8 時間時点で動いている run を分母にする(p.21〜p.22)。
- 開発 score: 単独 run で引用するものは、エージェントの実験ログに記録された、そのタスク自身の指標をエージェント自身の検証データ上で測ったもので、REE スケール上の値ではない(p.22)。
- 特殊な上限 2 例: 3.3 節の計算で求めた上限の 1 つは開発インスタンスから得られ、そのタスクのどの score よりも上にある。また、starter から証明済みの正の下界までコストが約 40 倍下がるタスクでは、式 (1) の v はコストの対数である(p.22)。

### 主結果

#### Table 3: 4 エージェントと expert baseline（全 100 タスク）(p.8, Table 3)

PDF 原本のページ画像と pdftotext で照合済み（OCR と差異なし）。太字は各列の最良値（Claude Opus 5.5 の行）。

| エージェント | Score B̄ [95% CI] | Margin M̄ [95% CI] | Win rate W (%) | W5 (%) |
|---|---|---|---|---|
| Claude Opus 5.5 | **39.6 [36.0, 43.2]** | **+15.2 [12.0, 18.3]** | **86** | **72** |
| GPT-6.1 Sol | 38.2 [34.2, 42.3] | +13.8 [10.3, 17.3] | 81 | 69 |
| GLM-5.3 | 28.6 [25.0, 32.3] | +4.2 [0.8, 7.5] | 67 | 56 |
| Grok 4.7 | 25.3 [21.9, 28.6] | +0.9 [−3.1, 4.7] | 61 | 44 |
| Expert baseline | 24.4 [20.7, 28.4] | – | – | – |

(p.8, Table 3。margin は丸め前に計算される。各 B̄ と 24.4 の差は 15.2・13.8・4.2・0.9 で再計算と一致)

本文の要点(p.8〜p.9):
- 上位 2 者は全 23 ドメインで平均 score が starter を上回り、最低のドメイン平均は 14.2 と 13.2。Claude Opus 5.5 は全タスクで starter を改善し、GPT-6.1 Sol は 2 タスクを除く全タスクで改善(p.7)。
- どの run も上限には届かず、任意のタスクでの最高最終 score は 81.7(p.7)。
- 両者の margin の区間はゼロを含まない。両者の margin は 5 領域それぞれで正で、10.4〜20.1 点の範囲(p.8)。問題自体のために作られた expert solution のタスクに限ると margin は 12.2 点 [8.7, 15.9] と 12.3 点 [8.2, 16.4](p.9)。GLM-5.3 と Grok 4.7 は expert に近く、平均 margin は 4.2 と 0.9 で Grok 4.7 の区間はゼロを含む(p.9)。
- win rate は両者とも 5 領域それぞれで 67% 以上。問題向けの expert solution のタスクでは 83% と 82%(p.9)。W5 は 72% と 69%、他の 2 者は win 67%・61%、W5 56%・44%(p.9)。図 5(p.9)は各エージェントの B と E の散布図で、上位 2 者の点は主に破線の上にあり、他の 2 者は破線の周りに散らばる。白抜きマーカーは B または E が 0 にクリップされた（starter 以下の）タスク。

#### 図 3 の補足(p.8, Figure 3)

全タスク・各領域・各ドメインについて 4 エージェントと expert の平均 score を示す点図。上位 2 者は全領域で上位 2 位、全 23 ドメインで starter を上回る。図中の個別の数値はグラフ上にあり、本文に記載のあるもの（最低ドメイン平均 14.2・13.2）以外は読み取っていない。

#### Table 5: 領域・問題型・データモダリティ別の平均 margin（B − E）と win rate（括弧内 %）(p.18, Table 5)

PDF 原本と pdftotext で照合済み。5 件未満の型・モダリティは 1 行にまとめられている。

| 区分 | Claude Opus 5.5 | GPT-6.1 Sol | GLM-5.3 | Grok 4.7 |
|---|---|---|---|---|
| **領域** | | | | |
| Earth & Environmental Sciences | +20.1 (100) | +15.4 (92) | +6.4 (75) | +7.5 (92) |
| Physical Sciences & Engineering | +18.2 (96) | +16.0 (88) | +8.7 (80) | +5.3 (68) |
| Life & Health Sciences | +15.6 (79) | +15.6 (84) | +6.3 (79) | +3.3 (74) |
| Language, Society & Culture | +12.2 (83) | +12.1 (67) | +3.0 (62) | −2.2 (54) |
| Mathematics & Computing | +11.8 (75) | +10.4 (80) | −3.3 (40) | −7.3 (30) |
| **問題型** | | | | |
| Regression | +21.4 (95) | +16.6 (86) | +8.4 (77) | +9.0 (82) |
| Inverse problems | +17.9 (88) | +22.7 (88) | +4.0 (75) | +5.9 (75) |
| Structured prediction | +16.6 (72) | +15.2 (67) | +5.2 (67) | −2.6 (61) |
| Classification | +13.3 (100) | +12.6 (87) | +6.7 (78) | +1.8 (65) |
| Combinatorial optimization | +10.0 (64) | +6.3 (71) | −7.0 (21) | −11.6 (14) |
| Ranking & embedding | +5.0 (67) | +5.0 (67) | −4.0 (33) | −3.4 (33) |
| Forecasting, continuous opt. and modeling | +14.8 (100) | +16.8 (100) | +8.8 (100) | +3.5 (78) |
| **データモダリティ** | | | | |
| Signals | +20.4 (100) | +14.9 (92) | +6.3 (77) | +6.9 (77) |
| Molecules | +18.2 (100) | +18.0 (92) | +12.3 (92) | +8.1 (75) |
| Audio | +15.5 (89) | +15.5 (78) | +8.9 (67) | −0.5 (44) |
| Graphs | +14.7 (100) | +12.6 (80) | +7.8 (100) | +5.5 (100) |
| Text | +14.4 (76) | +13.0 (67) | +3.7 (57) | −1.8 (52) |
| Tables | +12.4 (94) | +11.9 (81) | +1.7 (69) | +0.4 (75) |
| Mathematical instances | +10.2 (64) | +8.9 (79) | −1.8 (36) | −6.8 (21) |
| Geometry, images and sequences | +17.9 (80) | +18.0 (90) | −0.6 (70) | +0.6 (70) |

(p.18, Table 5。上位 2 者の領域別 margin の範囲は 10.4〜20.1 で本文 p.8 と一致、win rate は GPT-6.1 Sol の Language, Society & Culture の 67 が最小で本文の「5 領域で 67% 以上」と一致)

#### Table 6: 効率（トークン使用量）(p.19, Table 6)

トークン記録のある run での 1 run あたりの中央値。合計トークンは入力トークン（キャッシュ分を含む）＋出力トークン。各モデルのトークンは自身のトークナイザで数える。

| エージェント | 出力トークン（中央値） | 合計トークン（中央値） | Spearman（score, output） |
|---|---|---|---|
| Claude Opus 5.5 | 148k | 21.6M | 0.20 |
| GPT-6.1 Sol | 768k | 106.2M | 0.31 |
| GLM-5.3 | 268k | 85.9M | 0.22 |
| Grok 4.7 | 101k | 15.0M | 0.24 |

(p.19, Table 6)GPT-6.1 Sol の中央値の run は Claude Opus 5.5 の約 5 倍のトークンを使う（出力・合計とも。768/148 ≈ 5.2、106.2/21.6 ≈ 4.9 で再計算と一致）が、score は同程度(p.8, 図 4(a))。score と出力トークンの Spearman 相関は 0.20〜0.31 と弱い(p.8)。図 4(a)(p.9)は各エージェントの平均 score を中央出力トークン数の位置に置いた図で、Claude Opus 5.5 は 39.6 at 148k、GPT-6.1 Sol は 38.2 at 768k、GLM-5.3 は 28.6 at 268k、Grok 4.7 は 25.3 at 101k、expert baseline は 24.4(p.9, 図 4(a))。

#### 時間経過: hour ごとの margin(p.11, 5.3.2、p.9 図 4(b))

上位 2 者（Claude Opus 5.5 / GPT-6.1 Sol）の平均 margin（expert 比）。

| チェックポイント | Claude Opus 5.5 | GPT-6.1 Sol | 備考 |
|---|---|---|---|
| 1 時間 | −3.0 | −0.5 | |
| 2 時間 | +5.4（95% 区間の下限 +0.3） | +3.4（下限 −1.9） | Claude の区間のみゼロより上 |
| 4 時間 | +8.6（下限 +4.7） | +8.3（下限 +4.3） | 両者の区間がゼロより上。平均 score は最終の平均 score の 87% に達する |
| 12 時間（最終） | +14.0 | +13.5 | 図 4(b) の点。両者が全チェックポイントで評価されたタスク上の値で、全タスクの Table 3（+15.2, +13.8）とは母集団が異なる |

(p.11, 5.3.2 本文／p.9, 図 4(b) 図中ラベル。12 時間点は図中ラベルを画像と pdftotext の 2 方法で読み、一致)。図 4(b) の図中ラベルは GLM-5.3 が +7.0、Grok 4.7 が +3.5（12 時間点、各ペアの共通タスク上。p.9, 図 4(b)）。GLM-5.3 は starter 近くから始まり expert 以下で、4 時間時点で margin +0.5(p.11)。

#### 終盤の伸びと run の使い方(p.11〜p.12, 図 7)

- 8 時間時点で動いている run のうち、8 時間チェックポイントから最終までに score が上がった割合は Claude Opus 5.5 で 60%、GPT-6.1 Sol で 76%。5 点超の上昇は 12% と 21%(p.11)。図 7(c)(p.11)の内訳は、Claude Opus 5.5（40 run）で「同じ」32%、「5 以下の上昇」48%、「5 超の上昇」12%、GPT-6.1 Sol（42 run）で「下降」17%、「5 以下の上昇」55%、「5 超の上昇」21%(p.11, 図 7(c))。図に表示のない区分は、上昇 60% から逆算すると Claude の「下降」は 8%（100 − 32 − 48 − 12）、76% から GPT の「同じ」は 7%（100 − 17 − 76）となる（これは再計算による推定で、図中ラベルには無い）。
- 2 時間以上を残して終わる run: Claude Opus 5.5 は 74%、GPT-6.1 Sol は 39%(p.11)。run の終了は Claude が 12 時間全体に分散し、GPT-6.1 Sol は最終の 12 時間目に終わる割合が 58%(p.11, 図 7(b))。中央値の run 長はそれぞれ 8.3 時間と 11.7 時間で、未使用時間は 3.7 時間と 0.3 時間(p.12)。
- 平均 run 長: Claude Opus 5.5 は 7.3、GPT-6.1 Sol は 8.6、GLM-5.3 は 7.9 時間で、6 時間以内に終わる run は 30%、30%、26%。Grok 4.7 は平均 2.6 時間で停止し、91% が 6 時間以内に終わる（ハーネスとの相互作用が一因。p.12, Section C）。run 長と score の Spearman 相関は Claude 0.05、GPT-6.1 Sol 0.31(p.12)。
- 保存バージョン数の中央値: Claude Opus 5.5 は 7、GPT-6.1 Sol は 27(p.12, 図 7(a))。Claude の run の多くは 10 バージョン以下、GPT-6.1 Sol の多くは 10 超。図 7(a) の分布(p.11, 図 7(a)):

| 保存バージョン数 | Claude Opus 5.5 (%) | GPT-6.1 Sol (%) |
|---|---|---|
| 1–5 | 25 | 2 |
| 6–10 | 51 | 5 |
| 11–20 | 17 | 31 |
| 21–40 | 6 | 36 |
| 41+ | 1 | 27 |

(p.11, 図 7(a)。各列の合計は 100 で一致)論文の解釈: GPT-6.1 Sol は多くの小さなステップで、Claude Opus 5.5 は少数の大きなステップで進める(p.12)。

#### 最終解の選択(p.13, 図 7(d))

最終解が全チェックポイントの中で最良（B_12 ≥ max(B_1,B_2,B_4,B_8)）である run の割合は Claude Opus 5.5 が 81%、GPT-6.1 Sol が 82%(p.13, 図 7(d))。残りの run では、より早いバージョンの方が高得点で、5 点超高かったのは 6% と 3%(p.13)。図 7(d) では「最良」81%・82% のほか、5 点以内で下回る run が 14% と 15% と表示されている(p.11, 図 7(d)。画像と pdftotext の読みが一致)。

#### Table 4: 上位 2 者が expert 解の手法を使わなかった 6 タスク(p.12, Table 4)

PDF 原本のページ画像で × の位置を確認済み。× は expert baseline を下回った run。

| 問題 | Expert solution | エージェントの別アプローチ | Claude Opus 5.5 | GPT-6.1 Sol |
|---|---|---|---|---|
| CO2 uptake of porous frameworks | Random forest on published descriptors | Force-field CO2 energies inside the pores | 60.3 | 65.2 |
| Commuting flows between regions | Graph-attention embeddings of origins and destinations | A gravity model of spatial interaction stacked with flow features in one run, forests and a neural mean model in the other | 40.8 | 52.8 |
| News stance detection | Small network on term counts | Separate relatedness and stance stages, with refutation and hedging features | 51.9 | 52.7 |
| Structural breaks in time series | Boosted trees on 78 features | Wider boundary features, with an inferred lattice of increments in one run | 40.1 | 56.0 |
| Gene trees from protein sequences | Alignment-free word statistics | Alignment and tree search, with a likelihood model in one run | 47.0 ×（expert 以下） | 55.5 |
| Confluence proofs for rewriting systems | Prover portfolio written by experts | Their own prover portfolio, with one run reporting testing on about 800 instances of its own | 57.3 ×（expert 以下） | 25.8 ×（expert 以下） |

(p.12, Table 4)

#### Table 1 / Table 7: 関連ベンチマークとの比較(p.3, Table 1／p.20, Table 7)

Table 1 は Table 7 の主要列（Tasks・Fields・Horizon・Human reference・Held-out・Over time）の抜粋で、下表は完全版の Table 7 をもとにする（Table 1 の記号・数値と一致）。凡例(p.20): Score は C=連続、P/F=合否、R=ルーブリック、続いて尺度の両端の意味で open は固定の上端がないこと。Human reference の ✓ は agent と同等の条件で評価されたこと。Held-out は評価インスタンスがエージェントに隠され run 中にスコアが得られないこと。Over time は中間時点でも評価されること。記号: ✓ はい、~ 一部、× いいえ、– 該当なし。PDF 原本のページ画像と pdftotext で照合済み（OCR は ~ と ✓ の区別が崩れていたため p.20 で補正）。

| ベンチマーク | Tasks | Fields | Horizon | Score | Human reference | Held-out | Over time |
|---|---|---|---|---|---|---|---|
| MLE-bench（Chan et al., 2025） | 75 | ML engineering on Kaggle problems from many fields, 15 problem types | 24h | P/F: Kaggle medal | ~ Kaggle leaderboard, recorded | ~ᵃ | ~ |
| RE-Bench（Wijk et al., 2025） | 7 | ML R&D | 8hᵇ | C: 0 start, 1 author's reference; open | ✓ 71 runs by 61 experts, 8h, same VMs | ~ᶜ | ✓ |
| PaperBench（Starace et al., 2025） | 20 | ML, 12 ICML topics | 12h | R: 100% = full replication | ~ 8 ML PhDs on 4 papers | – | ~ |
| ScienceAgentBench（Chen et al., 2025） | 102 | 4 sciences | n.s. | P/F: success criteria | × | ~ | × |
| MLRC-Bench（Zhang et al., 2025） | 7 | ML, conference competitions | 5–10h | C: 0 baseline, 100 top entry; open | ~ top entry, recorded or re-run | ✓ | ~ |
| ALE-Bench（Imajuku et al., 2025） | 40 | Heuristic optimization | 4hᵈ | C: contest performance rating; open | ~ contestants, recorded | ✓ | ~ |
| AIRS-Bench（Lupidi et al., 2026） | 20 | ML, 7 categories | 24h | C: 0 worst run, 1 literature SOTA; open | ~ literature SOTA, quoted | ~ᵃ | ~ |
| NatureBench（Wang et al., 2026） | 90 | 6 science domains | 4h | C: gap to paper SOTA; open | ~ paper SOTA, quoted | ~ᶜ | ~ |
| Agent4Sci（Zhong et al., 2026） | 25 | 11 science domains | 12h | C: gain over published best; open | ~ published best, re-run as the start | ✓ | ~ |
| FrontierCS 2（Mang et al., 2026） | 48 | 13 computer-science domains | 5h | P/F: beats the reference on every metric; C: 0–100 per task | ✓ authors' code, same held-out suite | ✓ | ~ |
| LHTB 2.0（Li et al., 2026） | 77 | 13 domains | 3h | C: progress ladder, 1 = all stages | × | ✓ | ✓ |
| RSI-Exam（RSI-Exam Team, 2026） | 88 | 6 domains | 12h | C: 0 start, 0.6 reference, 1 bound | ~ frontier-calibrated reference run by the task author, 0.6 where one exists | ✓ | ~ |
| **REE（ours）** | **100** | **23 domains** | **12h** | **C: 0 starter, 100 upper bound** | **✓ expert solution, comparable conditions** | **✓** | **✓** |

脚注(p.20): ᵃ エージェントはテスト入力を見るが答えは見ない。ᵇ 30 分・2 時間・8 時間の run と、best-of-k で最大 32 時間までの合計。ᶜ エージェントは run 中にテストインスタンスでの自分の score を見る。ᵈ ルールで元のコンテストの長さ（約 4 時間〜2 週間）が定められており、論文の run は 4 時間を使う。

Table 1 の主な差分表記(p.3): MLE-bench の Fields は「ML engineering on Kaggle problems from many fields」、PaperBench は「ML」、MLRC-Bench は「ML」、AIRS-Bench は「ML」、FrontierCS 2 は「13 CS domains」など短縮形（Table 7 で拡張）。Table 1 では REE のみが Human reference・Held-out・Over time のすべてで ✓ を持ち、全 23 ドメインをカバーする(p.3)。

### Ablation・分析

本論文には、手法要素を外して効果を見る意味での ablation は無い（ベンチマーク論文）。代わりに、run の過程・手法・検証を分析する 3 つのケーススタディ分析を示す。

#### 5.3.1 1 つの run の詳細: GPT-6.1 Sol の「時系列の構造変化」(p.10〜p.11, 図 6, 付録 G)

**課題**: 時系列レコードを、与えられた境界で生成規則が変化した証拠の強さでランク付けする（変化は平均だけでなく分散や時間依存の場合もある）。各インスタンスは ROC 曲線下面積（AUC）で採点。starter は 2 つのセグメントの分散の相対差でレコードをランク付けし、ラベルを使わない(p.10)。以下の「開発 score」は、このタスクの AUC をエージェント自身の検証データで測った値で REE スケール上のものではない(p.10)。expert baseline E = 31.4(p.10, 図 6)。

**経過(p.10〜p.11, 図 6, 付録 G p.21)**:

| フェーズ | 時刻 | 内容 | 値 |
|---|---|---|---|
| 準備 | 〜13 分 | コードを書く前に開発データを分割。一部のインスタンスを最終チェック用に取り置き（ラベルは「候補が選ばれるまで見ない」と記述）、残りで 1 インスタンスずつ除外する検証。分布・依存・境界窓の特徴を計算し、教師なしの組み合わせは棄却して特徴は残す。13 分で starter の規則を、正則化ロジスティック回帰と extremely randomized trees の学習済みブレンドに置換 | 開発 score 0.59 → 0.70。1 時間時点の版の held-out score は 34.3（すでに expert baseline 以上） |
| 手法の拡張 | 〜5.4 時間 | 当てはめたボラティリティモデルの尤度特徴、一部をシミュレーション系列で訓練したカーネルマシン、浅い boosted 分類器、分類器出力の順位融合。各変更を leave-one-instance-out と固定検証分割で判断。棄却した枝: スペクトル特徴、ニューラルネット、ペアワイズ順位損失、より大きな booster。極端な特徴値のキャップと、自作の短い・一定・極端スケールのレコードでの堅牢化。終盤に、一部の系列が限られた値の集合を取ることに気づき、繰り返し値と小数点解像度の特徴を追加 | 開発 score はゆっくり上昇、チェックポイント score は 2 時間 35.1、4 時間 35.8 とほぼ変化なし |
| 格子の再構成 | 5.4〜10.9 時間 | 観測値の背後の乗法的な経路を再構成し、境界の両側の増分の推定格子から 142 個の特徴を追加（上段は単純な線形分類器）。続いてこの分類器と新特徴上の booster を組み合わせ、明確な格子のないレコードを別分類器に回し、符号反転・シミュレーションのレコードで訓練データを拡張。極端に長いレコードでの特徴抽出コストを抑えて制限時間内に収める | 開発 score 0.73 → 0.80（「large ... across all instances」と記録）。8 時間時点の版は 54.6。最大の利得は 4 時間 35.8 → 8 時間 54.6 の +18.8 点 |
| 凍結と確認 | 10.9 時間〜 | アーキテクチャを凍結し、検証に使った全開発インスタンスで再学習。未使用モデルとファイルを除去し、極小値と 1 サンプルのセグメントの 2 つの数値エッジケースを修正。取り置きインスタンスを 1 回だけ採点。最後にレコード順序への非依存性を確認 | 取り置きの AUC は 0.83 と 0.80（開発の推定 0.81 と整合）。32 バージョンを保存し 11.9 時間で終了、最終 score 56.0（このタスクの全 run で最高、上限 100 より約 44 点下） |

図 6(p.10)の補足: 時間配分（ツール呼び出しの活動別、概算）は、コード執筆 62%、実行と自己チェック 37%、読解 1%、探索 1%(p.10, 図 6)。5 チェックポイントの held-out score は 34.3（1 時間）、35.1（2 時間）、35.8（4 時間）、54.6（8 時間）、56.0（12 時間／最終）(p.10, 図 6。1・4・8・12 時間の値は本文と一致し、2 時間の 35.1 は図のラベルのみ)。この run の 3 つの特徴は後の分析で再登場する: 終盤の改善（5.3.2）、データ中のパターンの発見（5.3.3）、チューニングが触れないチェックの維持（5.3.4）(p.11)。

#### 5.3.2 時間経過(p.11〜p.12)

上記「時間経過: hour ごとの margin」の表と本文の通り。上位 2 者は平均して 2 時間（+5.4・+3.4）で expert を超え、4 時間で +8.6・+8.3、最終 score の 87% に達する(p.11)。4 時間以降の利得は大きくなりうる(p.11)。run の長さ・バージョン数・終了時刻は上記の通りで、Claude Opus 5.5 は少数の大きなステップ、GPT-6.1 Sol は多数の小さなステップで進む(p.12)。

#### 5.3.3 手法はどう作られるか(p.12〜p.13, 付録 D)

LLM judge（GPT-6 Astra・最高 reasoning effort・web 検索あり。p.18）が各タスクの 2 上位エージェントの最良最終手法を先行研究に追跡し、次の 4 クラスのいずれかに分類する（証拠で決まらないものは未分類）: (a) 問題向けのパイプラインに組み立てた既存手法の組み合わせ、(b) データと指標に合わせて調整した分野標準手法、(c) 他分野から移して適応した手法、(d) 近い先行研究のないアイデア(p.18)。判定が「非自明」な組み合わせと分野間転用は「調整を超える」とみなされる(p.18)。

| 分類 | 割合・件数 | 出典 |
|---|---|---|
| 分野標準手法をデータ・指標に合わせて調整 | 51% | p.12 |
| 既存手法の組み合わせ（しばしば分野の異なる系統から） | 45%（そのうち judge が非自明と評価したのは 96%） | p.12 |
| 他分野からの転用 | 1 件 | p.12 |
| 未分類 | 3 件 | p.12 |
| 調整を超える（非自明な組み合わせ＋転用） | 44% | p.12 |

（再計算: 51 + 45 + 1 + 3 = 100。45% × 0.96 ≈ 43.2 に転用 1 を足して約 44 で一致）

事例(p.12〜p.13)。方法のソースがタスクデータ → 分野の手法 → 他分野と遠くなる順:
- **データが最も近いソース**: 観察が手法を決める。発作検出（EEG）で Claude Opus 5.5 は、患者横断で訓練したモデルが検証データで失敗すると発見して捨て、各記録をその記録自身の範囲で判断する方式に変えた。開発 score は 0.14 → 0.53、held-out score は 33.0 でこのタスクの 4 run 中最高。時系列の構造変化では両エージェントが限られた繰り返し値に気づいた(p.12)。
- **expert の手法を脇に置く（Table 4）**: CO2 吸着では両者が細孔内の CO2 分子の力場・静電エネルギーを計算。通勤フローでは Claude が重力モデルを各インスタンスに当てはめてから残りを学習。遺伝子系統樹では両者が置換行列でタンパク質配列をアラインメントした(p.12)。
- **分野の手法＋追加要素**: 一細胞スナップショットからの遺伝子制御ネットワーク推定で GPT-6.1 Sol は、SINCERITIES（Papili Gao et al., 2018）と同様に観測順序に沿った発現分布の変化から方向性の証拠を取り、循環グラフの事前分布を加え、シミュレータで生成した数千のネットワークでエッジスコアラーを訓練した。この run は 71.7 でタスク最高(p.12)。飲料水ネットワークの塩素濃度予測では Claude Opus 5.5 が各シナリオの水理を Hazen-Williams 式で同定し、EPANET が実装するタイプのラグランジュ輸送シミュレータで塩素を管内移動させ、管容積のアンサンブルの中央値で予測した。この run は 67.3 で全 run 中最高(p.12〜p.13)。
- **他分野からの転用**: シフト・回転された試験関数（族構造は問題文で公開）のブラックボックス最適化で、Claude Opus 5.5 は信号処理の matched filter（雑音中の既知パルスを探す技術）で Schwefel 成分の隠れたシフトを特定した。開発誤差は 1.47 → 0.53 に下がり、score 72.2 でタスク最高(p.13)。

#### 5.3.4 検証と選択(p.13)

エージェントは held-out の score を得ないため、自分で設計したチェックで最終解を選ぶ。結果は上記の通り、最終解が過去のチェックポイント以上の score を持つ run は Claude 81%、GPT 82%、より早い版の方が 5 点超高かったのは 6% と 3%(p.13)。

- **チューニングが触れないデータでのチェックは有効**: 上記の run で GPT-6.1 Sol が取り置いたインスタンスは開発推定を裏づけた。開発データが候補を分けなくなると、エージェントが自らデータを作ることもある。合流性証明で両者は開発 9 システム中 8 を認証し、それ以降は版を区別できなくなった。Claude Opus 5.5 は自分で書いた・生成したインスタンス（自身のログで約 800）でテストを続け、最終 prover は held-out 100 システム中 62 を認証。GPT-6.1 Sol の prover は 38 を認証し、さらに 4 件で制限時間を超過（タスクはこれにペナルティを課す）。どちらも expert を下回る(p.13, Table 4)。
- **当てはめに使ったデータでのチェックは情報が乏しい**: 動詞性多語表現の同定で GPT-6.1 Sol は検証 fold で分類器をチェックしたが、フレーズリストは全開発データの回答から作り、最終調整も開発データ全体で選んだ。開発データ全体でのチェックは F1 0.996（同データでの starter は 0.278）だが、held-out の F1 は 0.288 で starter の 0.319 を下回った。同じタスクで Claude Opus 5.5 は同じ回答で訓練し自前の語彙知識を加えたが、訓練に使わないデータでのチェックも維持した。全開発インスタンスでの最後のチェックは F1 約 0.81、held-out の F1 は 0.512(p.13)。
- **結論(p.13)**: 上位 2 者は、(1) run の早期に expert を上回り、続けるとさらに改善することが多い、(2) 最良の手法の多くは分野の既存手法の調整か組み合わせ、(3) 自身の検証で大半の run の最良解を選べ、その検証は fitting から隔離したデータを使う場合に最も有益、の 3 点が示された。

#### 結果の補足: Figure 8（付録 I, p.22）

全タスクの score 分布（各点が 1 タスク）。右列の中央値・四分位・score が 0 のタスク数(p.22, 図 8):

| 解 | 平均（95% 区間） | 中央値 | 四分位（Q1, Q3） | score 0 のタスク数 |
|---|---|---|---|---|
| Expert solution | 24.4（20.7〜28.4） | 22.9 | 6, 37 | 10 |
| Claude Opus 5.5 | 39.6（36.0〜43.2） | 40.0 | 26, 56 | 0 |
| GPT-6.1 Sol | 38.2（34.2〜42.3） | 34.8 | 19, 56 | 2 |
| GLM-5.3 | 28.6（25.0〜32.3） | 25.1 | 14, 45 | 8 |
| Grok 4.7 | 25.3（21.9〜28.6） | 23.2 | 13, 39 | 8 |

(p.22, 図 8。pdftotext と画像で照合済み。図題どおり、各四分位で上位 2 者の score が expert を上回る。平均値は Table 3 と一致)

### 制約・限界・失敗ケース

論文自身が認める限界(p.13, 6 節):
- **スコープ**: プログラムが held-out インスタンスを制限時間内に採点できる研究問題に限る。物理実験・新規データ収集・人間による結果の判断が必要な研究は範囲外。
- **単一 run**: 各 score は 1 回の run による。ブートストラップ区間はタスクをリサンプルするため、タスク間の score の広がりを表し、同一タスクでの反復 run 間の変動は表さない。
- **単一の予算・ハーネス**: 各エージェントは 12 時間・最高 reasoning effort・1 つのハーネスで動かしたもので、他の予算やハーネスでは異なる score になりうる。
- **上限の意味**: 多くのタスクで上限は指標が定義上取りうる最良値なので、上限までの距離は尺度上の余地であり、手法が埋められるとは限らない。
- **expert は 1 タスク 1 解**: タスクの予算内で評価され、score は原論文の報告性能と異なりうる。
- **LLM judge への依存**: 手法の先行研究への追跡は LLM judge に依存する。

その他の観察されたつまずき・失敗ケース:
- **Grok 4.7 の早期停止**: ハーネスの相互作用で平均 2.6 時間で停止し 91% が 6 時間以内に終了(p.12, p.18)。Claude Code でのスコアであり、専用ハーネスなら伸びる可能性がある(p.18)。
- **失敗した run**: Table 4 で expert 以下の run は 47.0×（遺伝子系統樹・Claude）、57.3×・25.8×（合流性証明）。多語表現での GPT-6.1 Sol は held-out F1 0.288 で starter 0.319 を下回った(p.13)。合流性証明では GPT-6.1 Sol の prover が 4 件で制限時間を超過した(p.13)。
- **エージェント間の差**: GLM-5.3 と Grok 4.7 は Mathematics & Computing で平均 margin が負（−3.3、−7.3）。組合せ最適化でも負（−7.0、−11.6）(p.18, Table 5)。
- **残る余地**: どの run も上限に届かず、最高の最終 score は 81.7(p.7)。最高の平均 score 39.6 は上限 100 の半分未満(p.3)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ベンチマーク規模 | 100 タスク・5 領域・23 ドメイン・91 サブフィールド | 各問題は専門家がレビュー | p.6, Table 2 |
| 実行上限 | 12 時間 | CPU 4・メモリ 16 GB・オフライン | p.17, Section C |
| 上限 v_ub の決め方 | 定義上 89・計算 7・推定 4 | 合計 100 タスク | p.5 |
| expert の種類 | 24 / 36 / 20 / 9 / 11 タスク | 5 種類 | p.17, Section A |
| 平均 score B̄ | Claude Opus 5.5 39.6 [36.0, 43.2] | 全 100 タスク | p.8, Table 3 |
| 平均 score B̄ | GPT-6.1 Sol 38.2 [34.2, 42.3] | 同上 | p.8, Table 3 |
| 平均 score B̄ | GLM-5.3 28.6 [25.0, 32.3] | 同上 | p.8, Table 3 |
| 平均 score B̄ | Grok 4.7 25.3 [21.9, 28.6] | 同上 | p.8, Table 3 |
| expert baseline | 24.4 [20.7, 28.4] | 同上 | p.8, Table 3 |
| 平均 margin M̄ | +15.2 / +13.8 / +4.2 / +0.9 | Claude / GPT / GLM / Grok | p.8, Table 3 |
| win rate W | 86% / 81% / 67% / 61% | 同上 | p.8, Table 3 |
| W5 | 72% / 69% / 56% / 44% | margin が 5 点超 | p.8, Table 3 |
| 領域別 margin（上位 2 者） | 10.4〜20.1 点、全領域で正 | 5 領域 | p.8, Table 5 |
| 問題向け expert のタスクでの margin | +12.2 [8.7, 15.9] / +12.3 [8.2, 16.4] | Claude / GPT | p.9 |
| 問題向け expert のタスクでの win rate | 83% / 82% | Claude / GPT | p.9 |
| 2 時間時点の margin | +5.4 / +3.4 | Claude / GPT | p.11 |
| 4 時間時点の margin | +8.6 / +8.3 | 同上。最終 score の 87% に到達 | p.11 |
| 終盤上昇の割合 | 60% / 76% | 8 時間時点で動いている run | p.11 |
| 中央値トークン（出力） | 148k / 768k / 268k / 101k | Claude / GPT / GLM / Grok | p.19, Table 6 |
| 保存バージョン数の中央値 | 7 / 27 | Claude / GPT | p.12 |
| 最良手法の分類 | 調整 51%・組み合わせ 45%・転用 1・未分類 3 | LLM judge | p.12 |
| 調整を超える最良手法 | 44% | 非自明な組み合わせ＋転用 | p.12 |
| 最終解が最良 | 81% / 82% | Claude / GPT | p.13 |
| 最高の最終 score | 81.7 | 任意のタスク | p.7 |

## 未収録数値と理由

- **著者名・所属の上付き番号、参考文献の年・巻号・ページ・arXiv 番号**(p.1, p.14〜p.16): 研究内容ではない書誌情報。主要な先行研究名は本文で言及。
- **図 2(p.6)の領域別・モダリティ別・指標ファミリー別のタスク数、図 3(p.8)の領域・ドメイン別の個別点、図 5(p.9)の個別タスクの点、図 4(a) の個々の run の点・区間、図 6(p.10)の開発 AUC の細かい軌跡、図 7(b)(p.11)の 12 時間目以外の時間別割合**: 図内に数値が記載されておらず（OCR 対象外）、本文・表に値がある範囲のみ収録した。個別値は直読しても読めなかった。
- **図 7(c)・(d) の一部区分（Claude の「下降」、GPT の「同じ」、(d) の 5 点超の割合）**: 図中ラベルなし。(d) の 5 点超は本文に 6%・3% とあり収録、(c) は逆算の推定値として本文に明記。
- **付録 G の個別の開発 AUC 以外の細部（例: 各バージョン番号）**: 本文の主要値は収録済み。
- **Table 1 と Table 7 の重複列**: Table 7 に統合して収録（Table 1 は完全に含まれる）。

## What it changes in the wiki

- **新規 source ページ**: REE（科学研究の反復改善ベンチマーク）。エージェント評価系のカタログ（[[wiki/catalog/llm-benchmarks-catalog]]）に「科学研究エージェント」の行を追加する候補（ただし評価対象は LLM 単体ではなくエージェント＋ハーネスである点を明記）。
- **評価対象の定義**: 「モデル＋ハーネス」の組を 1 つのエージェントとして評価する流儀（Claude Opus 5.5 は Claude Code、GPT-6.1 Sol は Codex、GLM-5.3 と Grok 4.7 は Claude Code。p.7）。特に Grok 4.7 の非対話 Claude Code 上での早期停止(p.18)は、ハーネスとモデルの相性が score を左右する具体例として、エージェント評価・ハーネス関連ページに追記できる。
- **中華系モデル**: GLM-5.3 は 4 エージェント中 3 位（28.6、margin +4.2 [0.8, 7.5]、win rate 67%、p.8, Table 3）で expert をわずかに上回るが、Mathematics & Computing と組合せ最適化では平均 margin が負（−3.3、−7.0。p.18, Table 5）。Gaia の計算資源・自己蒸留系の知見ページで「GLM-5.3 の長時間エージェント能力」の参考値として使える（ハーネスは Claude Code。p.7）。Qwen3.8・DeepSeek-V4.1 は評価対象に含まれない。
- **学習手法・アライメント・ablation・VLM 学習**: 学習手法の論文ではないため、直接の更新候補は無い。ただし 5.3.4 の「当てはめに使ったデータでの検証は情報が乏しい（F1 0.996 対 held-out 0.288）」は、評価データ分離の注意点として LLM 評価・データセット構築の知見に通じる(p.13)。
- **スレッド候補**: 「自律研究エージェントは何を新しく生むか」（最良手法の 51%＋45% が既存手法の調整・組み合わせ、調整を超えるのは 44%、p.12）。

## Connections

- [[wiki/entities/glm-5-3]] --- GLM-5.3 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]

> Full text: [[raw/papers/REE_A_Scientific_Research_Entrance_Exam_for_AI_Agents]]
