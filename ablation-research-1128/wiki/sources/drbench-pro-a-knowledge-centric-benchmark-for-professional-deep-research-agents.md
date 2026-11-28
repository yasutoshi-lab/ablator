---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/DRBench_Pro_A_Knowledge_Centric_Benchmark_for_Professional_Deep_Research_Agents.pdf
sidecar: raw/papers/DRBench_Pro_A_Knowledge_Centric_Benchmark_for_Professional_Deep_Research_Agents.md
tags: [paper, benchmark, deep-research, evaluation, rubric, knowledge-coverage, wikipedia, llm-as-judge]
confidence: high
---

# DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents

## Citation

- **タイトル**: DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents
- **著者**: Han Huang\*, Yuchen Yan\*, Xingyu Wu, Yijun Li, Chao Deng, Jie Liu, Jin Ma, Yongliang Shen†（\*は同等貢献、†は責任著者。所属は Zhejiang University と Tencent で、Xingyu Wu のみ両方）(p.1)
- **発表**: 2026-11（arXiv v1 の日付は 25 Nov 2026、論文冒頭の Date 欄は October 13, 2026）(p.1)
- **arXiv**: 2611.34852 [cs.CL] (p.1)
- **URL**: https://arxiv.org/abs/2611.34852 ／ コード https://github.com/ZJU-REAL/DRBenchPro ／ プロジェクトページ https://zjureal.com/DRBenchPro/ (p.1)
- **OCR と直読**: OCR は GLM-OCR のレイアウトモードで取得した。PDF 原本との照合で、p.2 の Table 1 は OCR では緑（完全）と青（部分）のチェックが区別されず全て同じ記号になっていたため、画像から色を読み取って補正した。p.1・p.7・p.29 は pdftotext とページ画像で突き合わせ、OCR の数値（Figure 1(b)、Table 2、Figure 3/8/9 の O/B/D 値）と一致することを確認した。p.42 の Table 29 は OCR がトラック区分の行数を取り違えていたため原本の区分に補正した。

## Summary

DRBench Pro は、ディープリサーチ（Deep Research）エージェントのレポートを「どの研究方向をどれだけ広く（breadth）、関連知識の連鎖をどれだけ深く（depth）カバーしたか」という知識カバレッジだけで測るベンチマークである。Wikipedia のリンクから 3 ホップの知識木を作り、そこから 10 本の枝を選んだ部分木ごとに、調査クエリと「木の各エッジ 1 本につき 1 つのルーブリック」を同じ部分木から生成する。24 ドメイン・144 ケース・44,102 ルーブリックから成る (p.1, Table 9)。

評価対象は 16 構成（Deep Research 製品 3、ネイティブ検索 LLM 6、固定 Wikipedia スナップショット上のローカル研究フレームワークに載せたバックボーン LLM 7）。総合カバレッジは [[wiki/entities/claude-opus-5|Claude Opus 5]] が 57.04%（breadth 53.09%、depth 61.91%）で首位、次が Grok 4.5 の 50.98% (p.7, Table 2)。ローカルフレームワーク内では Qwen3.8 Max が 47.94% で最高、GLM 5.2 と MiniMax M3 は同点の 45.34%、DeepSeek V4 Flash 42.63%、DeepSeek V4 Pro 39.22% (p.7, Table 2)。

指標の妥当性は、専門家 3 名による 72 レポートの評価との相関（Kendall τb 0.696〜0.751、Spearman 0.777〜0.833）(p.9, Table 5) と、判定 LLM と人手ラベルの Macro-F1 0.893（Gemini 2.5 Pro・二値）(p.9, Table 6) で示される。ハイパーパラメータを動かしても順位は安定し（Spearman は breadth で 0.997 以上、depth で 0.976 以上）(p.10)、構築モデルを [[wiki/entities/kimi-k2-6|Kimi K2.6]] に替えても Claude の優位は残るが縮む (p.10, Table 8)。

## Key claims

### 何が新しいか（核心）

- 既存のディープリサーチ評価はカバレッジを書式・構成・文体などと並べた一要素として扱い、フラットな集計では「方向を広く浅くカバーしたのか、一部を深く掘ったのか」が区別できない、というのが論文の問題設定である (p.2)。木・DAG を使う先行研究は教師信号やタスク完遂、証拠追跡のために構造を使い、構造化された知識カバレッジそのものを主目的にはしていない、とも述べる (p.2)。
- DRBench Pro の差分は 3 点。(1) クエリとルーブリックを同一の Wikipedia 由来部分木から同時に生成し、評価単位（ルーブリック）が木のエッジと 1 対 1 で対応して根拠の出典と構造上の位置を保持する。(2) 木のトポロジーを使って判定を葉から根へ集約し、breadth と depth を別の指標として出す。(3) 総合カバレッジは両者の幾何平均 S_c = sqrt(B_c × D_c) で、片方が弱いと総合も下がる (p.2, p.6)。
- Table 1 は、この 5 軸（自動構築・構造化参照空間・構造整合単位・トポロジー由来の breadth–depth・カバレッジを主目的）で他ベンチマークと比較し、全軸で完全に満たすのは自分たちだけだと示す。以下は原本の画像から色を読んで再構成した表である（● 完全、◐ 部分的・間接的、✗ なし）。DRB = DeepResearch Bench、DRB-II = DeepResearch Bench II、ResRub. = ResearchRubrics、WLC = Wiki Live Challenge、DREval = DeepResearchEval、SuperRes. = Super Research、SQA→DR = From Simple QA to Deep Research。

| 比較軸 | DRB | DRB-II | ResRub. | WLC | DREval | SuperRes. | SQA→DR | HiEviDR | DR-Arena | Ours |
|---|---|---|---|---|---|---|---|---|---|---|
| Automated Construction | ✗ | ◐ | ✗ | ◐ | ● | ◐ | ● | ◐ | ● | ● |
| Structured Reference Space | ✗ | ✗ | ✗ | ✗ | ✗ | ● | ● | ● | ● | ● |
| Structure-Aligned Units | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ● | ● | ◐ | ● |
| Topology-Derived Breadth–Depth | ✗ | ✗ | ✗ | ✗ | ✗ | ◐ | ◐ | ◐ | ◐ | ● |
| Coverage as Primary Target | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ● |

（p.2, Table 1。色の読み取りは PDF 画像からの補正で、OCR 本文では全記号が同一だった。）

- 貢献は 3 つと明記されている。ベンチマーク（144 ケース・24 ドメイン・44,102 ルーブリック）、トポロジー対応の breadth/depth/overall 指標と人手整合・安定性分析、16 エージェントの評価と固定 Wikipedia スナップショット・標準ツール・共通ワークフローと予算を備えたローカル研究フレームワーク (p.3)。

### 手法

#### 3.1 Wikipedia 由来ローカルグラフの構築 (p.4)

1. ドメイン: WebOrganizer（Wettig et al., 2025）の 24 トピックカテゴリを全て採用し、各カテゴリでルートエンティティを 2 つ選ぶ（記事が十分詳しく解析でき、外向きリンクが十分ある）(p.4)。合計 48 ルート。ルート一覧は Table 10 に転記する。
2. 展開: 各ルートから Wikipedia リンクを幅優先で展開する。ノードがエンティティ、エッジがリンクのアンカーと周辺テキストに支えられた関係。非ルートノードの親は 1 つ、ルートからの経路は一意の木として保持し、ルートからのリンク数を距離とする。展開は 3 ホップで止める (p.4)。
3. 枝刈り: ルートの子は 50 個、その他のノードの子は最大 5 個を残す。無効・重複候補を除いたうえで、Claude Opus 4.8 が現在のエンティティとの関連性と研究課題への有用性で近傍を選ぶ。結果の 48 本のローカル知識木は平均で約 1.5K ノード (p.4, p.5)。付録 A によれば完全なローカルグラフのエッジ数は平均 1528.6（範囲 1365〜1550）(p.15, Table 9)。
4. 近傍選択プロンプトの要点（付録 J.1.1/J.1.2）: ルート用は、候補のうち研究に有用で観点が多様かつ組み合わせやすいものを `target_neighbor_count` 個選び、類似タイトル・別名・重複方向・常識的で情報の薄い候補（付随的言及・日付・汎用リスト・弱い括弧参照）を除く。各選択に、アンカーと文脈だけに基づく 1 文の関係説明を付ける。非ルート用は、元ページの記事全体の候補リンクから、意味的に中心で次層の展開に有用なものを `target_neighbor_count` 個選ぶ (p.44)。

#### 3.2 部分木のサンプリング (p.5)

- 枝（branch）はルートの子 1 つとその全子孫で、1 つの研究方向を表す。経路は関連知識の連鎖を表す。1 ケースはルートと完全な 10 本の枝を保持する。
- Claude Opus 4.8 が候補エンティティのページ要約・ルートとの関係・子孫情報を見て、木ごとに 3 グループの枝を同時に選ぶ。グループ内は同一の研究課題に対して相補的な視点になるよう選び、3 グループ間でルート直下の枝は重ならない。結果は 1 ルートあたり 3 ケース、24 ドメインで 144 ケース。
- 付録 J.1.3 のプロンプトは、グループごとに意味的・歴史的・制度的・因果的・比較的・概念的なつながりがあり自然な調査レポートが書けること、グループ内の枝は相補的で同質でないこと、グループ間の重複を極力避け、やむを得ず再利用するならルートとの直接関係が強く子孫木が証拠を提供しやすい枝にすること、を要求する (p.45)。

#### 3.3 クエリとルーブリックの構築 (p.5)

- クエリ: Claude Opus 4.8 が、ルートと抽出された知識スコープを受け取り、より広いテーマを軸とした自然な調査依頼を書く。隠れたエンティティを列挙したり部分木をチェックリストとして言い直したりしないよう促す。付録 J.1.4 では、クエリは 1 段落（英語で約 100〜200 語程度の詳細さ）、ルートのエンティティを中心に置く、`forbidden_entity_names`・第 1 階層の枝タイトル・部分木ノードの正確なタイトル（ルート以外）を直接書かない、意味的な漏洩（隠れた候補を具体的な話題・機構・機関・場所・出来事・作品・手法・人物・効果に言い換えること）も避ける、専門家でない思慮深い利用者の口調で書く、と指示している (p.45, p.46)。
- ルーブリック: 保持した関係エッジ 1 本につき 1 つ生成する。各ルーブリックは「レポートが source と target の関係をカバーしているか」を問う。生成器が使うのは、2 ページのページ要約・アンカー文・関連段落・利用可能なバックリンク文脈だけで、根拠のない生成モデルの期待は入れない (p.5)。付録 J.1.5 では、ノード深さ・経路位置・中心性・部分木トポロジーなど内部構造情報は使わない、証拠が弱ければルーブリックを狭く具体的にする、出力は `rubric_id` と `rubric_text` だけ、と定める (p.46, p.47)。
- 各ルーブリックにはエッジの木内位置が付き、ルートから target ノードまでの距離をホップ距離として構造診断用に記録する。これらの注釈はルーブリック本文の外に置かれ、評価対象エージェントにはクエリだけが渡る（参照木もルーブリックも隠される）(p.5)。

#### 3.4 トポロジー対応カバレッジ評価 (p.5, p.6)

- 判定: LLM 判定器が各隠しルーブリックに Satisfied / Partially Satisfied / Not Satisfied のいずれかを付ける。指標計算では Satisfied を 1（カバー）、Partially Satisfied と Not Satisfied を 0（未カバー）の二値に写し、木の上で集約する。
- Breadth: 研究方向を等しい重みで扱い、枝のルーブリック数が多くても支配しないようにする。枝の内側では、より浅い関係が欠けていても深い関係でその方向のカバーを示せる。各関係の直接スコアを重み付き成分として保持し、子部分木の breadth の平均で子孫のカバーを反映する。枝スコアの平均がケース単位の breadth。
- Depth: 関連知識連鎖に沿ったカバレッジ。1 本の連鎖を深く掘ることも評価するため、depth スコアの高い子部分木に大きい重みを与え、他にも小さい寄与を残す（順位減衰集約）。各関係は自分のスコアを持ち、子孫カバレッジをどれだけ認めるかを調整する。未カバーの中間関係は子孫のクレジットを下げるが、ゼロにはしない。これで連鎖の連続性を評価する。選ばれた研究方向の間にも同じ順位ベース重み付けをかけてケース単位の depth を得る。
- Overall: S_c = sqrt(B_c × D_c)（式 (1)）(p.6)。3 指標はそれぞれ 144 ケースで平均する。計算は葉から根へ（後順走査）。

#### 付録 B: 指標の完全な定義 (p.15〜p.18)

- 記法: ケースの参照木 T=(V,E)、ルート s、子集合 Ch(v)。ルートの子集合 A=Ch(s) が選ばれた研究方向。非ルートノード v は二値のエッジルーブリックスコア x(v)∈{0,1}（Satisfied のとき 1、それ以外 0）を持つ。ルートには入エッジのルーブリックがない。B(v)（breadth）と D(v)（depth）を各非ルートノードに対して再帰的に定義し、実際の葉（浅い層の葉も含む）では B(v)=D(v)=x(v)（式 (2)）(p.16)。
- Breadth（局所・子孫カバレッジ融合）: 非葉・非ルート v について、m_B(v) を子 w∈Ch(v) の B(w) の平均として、B(v) = β·x(v) + (1−β)·m_B(v)（式 (3)）。非葉の関係を 1 つカバーしただけでは部分木に満点を与えず、現在の関係が未カバーでも子孫のカバーが部分的に補う (p.16)。ケース単位は B_c = (1/|A|) Σ_{b∈A} B(b)（式 (4)）(p.17)。
- Depth（知識連鎖の集約と連続性）: 子部分木の値を d(1) ≥ … ≥ d(n) と降順に並べ、RankAgg_ρ(d1..dn) = Σ_i ρ^(i−1)·d(i) / Σ_i ρ^(i−1)（式 (5)）。0<ρ<1 で、高い値の部分木に大きい重みを与えつつ他にも寄与を残す。非葉ノードで d(v) を子の depth の順位減衰集約とすると、D(v) = α·x(v) + (1−α)·d(v)·[η + (1−η)·x(v)]（式 (6)）。α·x(v) が現在の関係への直接クレジット、係数 η+(1−η)x(v) が連続性報酬で、二値スコアでは x(v)=1 のとき 1、x(v)=0 のとき η になる。連鎖に切れ目があっても子孫の証拠を限定的に残す (p.17)。ケース単位は D_c = RankAgg_ρ((D(b))_{b∈A})（式 (7)）(p.18)。
- アルゴリズム 1（p.17）: パラメータ β=0.60、α=0.25、η=0.75、ρ=0.50。主手続きは A←Ch(s)、各 b∈A について Evaluate(b)、B_c ← 平均、D_c ← RankAgg((D(b))_{b∈A}, ρ)、S_c ← sqrt(B_c·D_c)。Evaluate(v) は子が空なら (x(v), x(v)) を返し、そうでなければ子を再帰評価して B(v) ← β·x(v) + (1−β)·(子の B の平均)、d ← RankAgg((D(w))_{w∈C}, ρ)、D(v) ← α·x(v) + (1−α)·d·[η + (1−η)·x(v)] を返す。RankAgg は Y が空なら 0、そうでなければ降順に並べて加重平均を返す。

| パラメータ | 既定値 | 役割 |
|---|---|---|
| β | 0.60 | breadth 再帰で非葉ノードの現在の関係のカバレッジに与える重み。1−β が子部分木の breadth 平均の重み |
| α | 0.25 | depth で非葉ノードの現在エッジの直接寄与の重み |
| η | 0.75 | 現在のエッジが未カバーのときに子孫 depth へ掛ける保持係数 |
| ρ | 0.50 | depth 集約での順位ごとの重みの比 |

（p.18, Table 11）

- 論文は breadth と depth を等しく重要とみなして S_c = sqrt(B_c·D_c) を採用し、エージェントごとに 144 ケースの平均を報告する (p.18)。

#### 付録 J.2: 評価（判定）プロンプトの要点 (p.47, p.48)

- 判定器にはクエリ・レポート・ルーブリック集合を渡し、各ルーブリックを `rubric_text` のみで 3 段階（1＝満たす、0.5＝部分的、0＝満たさない）で判定させる。レポートに明示された内容だけで判断し、外部知識・常識による補完・主観的推論は禁止。
- 1: 必要な知識（事実・関係・条件・数値）を明示するか明確に言い換えている。0.5: 中核の対象・関係・事実に言及し、少なくとも 1 つの実質的要素を含むが、他の要素・条件・日付・数値・因果・文脈が欠ける。0: 特定の知識に言及しない、関連話題を一般論として述べるだけ、または事実が矛盾する（矛盾なら 0.5 ではなく 0）。
- 出力は各ルーブリック 1 件ずつ `rubric_id`・`score`・`reason`（50 語以内）のみ。ルーブリックの省略・統合・書き換え・追加は禁止。

### 実験設定

#### 評価対象 16 構成 (p.6)

| カテゴリ | 構成 | 備考 |
|---|---|---|
| (1) Deep Research Systems | o3 Deep Research、Perplexity Sonar Deep Research、Qwen Deep Research | 計画・反復的証拠収集・長文合成をネイティブに統合したエンドツーエンドのエージェント |
| (2) Native Search LLMs | Grok 4.5、Claude Opus 5、GPT-5.6 Sol、Gemini 3.1 Pro Preview、Sonar Reasoning Pro、Qwen3.8 Max | プロバイダーのネイティブ Web 検索を有効化。別個の Deep Research ワークフローは使わない |
| (3) ローカル研究フレームワーク上のバックボーン | Gemma 4 31B、DeepSeek V4 Pro、DeepSeek V4 Flash、Qwen3.8 Max、Qwen3.7 Plus、GLM 5.2、MiniMax M3 | 固定の英語 Wikipedia ダンプ enwiki-20260701-v1。SEARCH と OPEN を提供し、ネイティブ検索は無効、ワークフローと予算は全バックボーンで固定 |

- ローカルフレームワークの目的は、各バックボーンを共通の検索サービスに載せることであり、ベンチマークのスコアを上げることではない。これで検索コーパスの時間的ドリフトと外部検索基盤による差を除き、監査可能な証拠記録を残す (p.6)。付録 D.5 で [[wiki/entities/langchain|LangChain]] Open Deep Research（DeepSeek V4 Flash）を小規模サンプルで評価 (p.6)。
- 判定器は本評価では Gemini 2.5 Pro を使い、3 段階判定を保持したまま二値に変換して指標を計算する (p.6)。評価対象レポートの収集期間は付録 G（Table 27）。

#### ローカル研究フレームワーク（付録 F）(p.40, p.41)

- 検索環境: 固定の英語 Wikipedia スナップショット enwiki-20260701-v1。レポート生成器はベンチマークのクエリを受け取る。ネイティブ Web 検索は無効で、全バックボーンが同じ時間不変の証拠空間をローカルツールで検索する。SEARCH は関連しそうなページの特定、OPEN は内容の読み取りを担う。OPEN は情報源 ID とカーソル位置を受け取り、範囲を限った本文を返し、続きがあれば next_cursor を返す。ツールスキーマは全 LLM で共通で、何を検索しどれを読むかは各 LLM が決める (p.40)。
- ワークフロー: プランナーがタスクをちょうど 3 つの互いに重ならない Research Unit（短いタイトルと限定された目的）に分解し、3 つを並行実行する。各 Unit は固定のラウンド数・ツール予算の範囲で SEARCH と OPEN を使い、完全なレポートではなく簡潔な証拠ノートを返す。3 Unit の完了後、クエリと収集済み証拠ノートに対しカバレッジギャップの確認を 1 回行い、凍結スナップショット内で調べられる重要な欠落方向があれば補完用 Gap Unit を最大 1 つ作る。したがって既定で 3 Unit、最大で 4 Unit。最後に統合段階が元のクエリと証拠ノートを受け取り Markdown レポートにまとめ、同じルーブリックと判定プロトコルでスコアリングする (p.40, p.41)。

| パラメータ | 値 |
|---|---|
| Wikipedia snapshot | enwiki-20260701-v1 |
| Retrieval tools | SEARCH and OPEN |
| Provider-native web search | Disabled |
| Initial Research Units | 3 |
| Concurrent Research Units | 3 |
| Gap Units | At most 1 |
| Total Research Units | At most 4 |
| Model rounds per Unit | 7 |
| Tool calls per Unit | At most 15 |
| SEARCH calls per Unit | At most 3 |
| OPEN calls per Unit | At most 12 |
| OPEN calls per model turn | At most 4 |
| Retrieved content per OPEN call | At most 6,000 characters |

（p.40, Table 26）

#### ベンチマーク規模（付録 A、Table 9, Table 10）

| 項目 | 値 | 出典 |
|---|---|---|
| ドメイン数 | 24 | (p.15, Table 9, Panel A) |
| ルートエンティティ | 48 | (p.15, Table 9, Panel A) |
| ケース | 144 | (p.15, Table 9, Panel A) |
| ドメインあたりケース | 6 | (p.15, Table 9, Panel A) |
| ルートあたりケース | 3 | (p.15, Table 9, Panel A) |
| ルーブリック総数 | 44,102 | (p.15, Table 9, Panel A) |
| 完全ローカルグラフのエッジ数（平均 / 範囲） | 1528.6 / 1365〜1550 | (p.15, Table 9, Panel B) |
| 部分木のエッジ数＝ルーブリック数（平均 / 範囲） | 306.3 / 236〜310 | (p.15, Table 9, Panel B) |
| 部分木のルート直下の子 | 10（固定） | (p.15, Table 9, Panel B) |
| 部分木の最大ホップ距離 | 3（固定） | (p.15, Table 9, Panel B) |

| ルーブリックのホップ距離 δ(r_e) | ルーブリック数 | 比率 | 1 ケースあたり平均 |
|---|---|---|---|
| δ=1: root→1 ホップ目 | 1440 | 3.27% | 10.0 |
| δ=2: 1→2 ホップ目 | 7184 | 16.29% | 49.9 |
| δ=3: 2→3 ホップ目 | 35478 | 80.45% | 246.4 |

（p.15, Table 9, Panel C。合計 1440+7184+35478=44,102 で総数と一致。）論文は、ルーブリック数がホップの遠い側に偏っていても、子部分木値の正規化集約を各再帰段階で使うため、数が多いことがそのまま集約上の重みにはならないと説明している (p.15)。

ドメインごとの 2 ルート（Table 10, p.16）:

| ドメイン | ルート 1 | ルート 2 |
|---|---|---|
| Adult | Fanny Hill | American burlesque |
| Art & Design | Black Mountain College | Constructivism (art) |
| Crime & Law | Guildford Four and Maguire Seven | Lindbergh kidnapping |
| Education & Jobs | Highlander Research and Education Center | Educational Testing Service |
| Entertainment | The Second City | Lew Grade |
| Fashion & Beauty | Beauty pageant | Mod (subculture) |
| Finance & Business | John Law (economist) | Grameen Bank |
| Food & Dining | Horn & Hardart | Culinary Institute of America |
| Games | Roguelike | Games Workshop |
| Hardware | Xerox Alto | Cray-1 |
| Health | Ignaz Semmelweis | John Snow |
| History | Taiping Rebellion | Bandung Conference |
| Home & Hobbies | Royal Horticultural Society | Amateur radio |
| Industrial | Birmingham Small Arms Company | Saltaire |
| Literature | Hugo Award | New Journalism |
| Politics | Non-Aligned Movement | Treaty of Waitangi |
| Religion | Albigensian Crusade | Guru Granth Sahib |
| Science & Technology | International Geophysical Year | Cavendish Laboratory |
| Social Life | Mardi Gras in New Orleans | Temperance movement |
| Software | Apache Hadoop | OpenVMS |
| Software Development | Agile software development | GNU Compiler Collection |
| Sports & Fitness | Kabaddi | Bandy |
| Transportation | Cunard Line | Romney, Hythe and Dymchurch Railway |
| Travel | Periplus of the Erythraean Sea | Via Francigena |

#### 規模の選定（付録 C.1）(p.18)

- 最初は 24 ドメイン × 10 ルート × 3 ケース = 720 ケースを構築し、o3 Deep Research、Perplexity Sonar Deep Research、Qwen Deep Research の 3 システムを全 720 ケースで評価した。ドメインあたりのサンプルルート数 k（1 サンプル = 各ドメインから k ルートを選び、各ルートの 3 ケースを全て残す）ごとに独立に 20 サンプルを作り、3 システムの総合スコアを 720 ケースの値と比較する（k ごとに 3×20=60 スコア）。MAE はその平均絶対差、Mean SD は各システムの 20 スコアの標準偏差の平均、Within ±2pp は 720 ケースの値との差が 2 ポイント以内の割合。

| k | ケース数 | MAE↓ | SD↓ | Within ±2pp↑ |
|---|---|---|---|---|
| 1 | 72 | 1.481 | 1.610 | 75.0% |
| 2 | 144 | 0.768 | 0.926 | 96.7% |
| 3 | 216 | 0.570 | 0.740 | 98.3% |
| 4 | 288 | 0.458 | 0.533 | 100.0% |
| 5 | 360 | 0.350 | 0.448 | 100.0% |

（p.18, Table 12。MAE と Mean SD の単位はパーセントポイント。）k=2 では MAE が 1.481 から 0.768 に下がり、サンプル得点の 96.7% が全プール値の 2 ポイント以内で、20 サンプル全てがシステム順序を保った。それより大きい k の改善は限定的として、ドメインあたり 2 ルートの 144 ケースに決めた (p.18)。

#### 構築コスト・レポート生成コスト・収集期間（付録 G, H）

- 構築: 候補 240 ルートのローカルグラフを作って各 3 ケースを抽出し 720 候補ケースを得て、C.1 の分析に基づき 48 ルート・144 ケースを正式に残した。構築の 4 段階は全て Claude Opus 4.8 を使用 (p.41)。

| 段階 | ルートあたり平均 | 合計（48 ルート） |
|---|---|---|
| Graph construction | 26.9463 | 1293.42 |
| Subgraph sampling | 0.1124 | 5.39 |
| Query generation | 0.3505 | 16.82 |
| Rubric generation | 6.1453 | 294.97 |
| Total | 33.5544 | 1610.61 |

（p.41, Table 28、USD）

- 3 つの Deep Research システムは 720 候補ケース全てでレポートを生成し、採用レポートあたりのコストを最終 144 ケースの範囲に換算して報告する (p.41)。

| トラック | モデル | ケースあたり平均 | 合計（144 ケース） |
|---|---|---|---|
| Deep Research Systems | o3 Deep Research | 2.1302 | 306.75 |
| Deep Research Systems | Perplexity Sonar Deep Research | 0.5571 | 80.22 |
| Deep Research Systems | Qwen Deep Research | 0.2069 | 29.80 |
| Native Search LLMs | Claude Opus 5 | 1.8110 | 260.79 |
| Native Search LLMs | GPT-5.6 Sol | 1.2967 | 186.72 |
| Native Search LLMs | Gemini 3.1 Pro Preview | 0.1703 | 24.52 |
| Native Search LLMs | Grok 4.5 | 0.2274 | 32.75 |
| Native Search LLMs | Qwen3.8 Max | 0.0873 | 12.58 |
| Native Search LLMs | Sonar Reasoning Pro | 0.0510 | 7.34 |
| local research framework | DeepSeek V4 Flash | 0.0125 | 1.79 |
| local research framework | DeepSeek V4 Pro | 0.1336 | 19.24 |
| local research framework | Gemma 4 31B | 0.0699 | 10.06 |
| local research framework | GLM 5.2 | 0.0795 | 11.45 |
| local research framework | MiniMax M3 | 0.0620 | 8.92 |
| local research framework | Qwen3.7 Plus | 0.0925 | 13.32 |
| local research framework | Qwen3.8 Max | 0.4377 | 63.03 |
| 全 16 エージェント | — | 7.4255 | 1,069.27 |

（p.42, Table 29、USD。トラック区分は原本の表の区切りに従う。OCR は区切りを 4/8/5 行と誤認していたので PDF 画像で補正した。16 行の合計を再計算すると 1,069.28 で、論文値 1,069.27 と丸め差 0.01。ケースあたりの合計は 7.4256 で論文値 7.4255 と丸め差。）

- 判定のコスト: 144×16=2,304 件のレポート×ケース評価。判定モデルは全て Gemini 2.5 Pro で、記録されたモデル呼び出しコストはレポートあたり平均 USD 0.2731、合計 USD 629.11 (p.42)。

| エージェント区分 | 評価モデル | データ収集期間（2026 年） |
|---|---|---|
| Deep Research Systems | o3 Deep Research | July 21-22 |
| Deep Research Systems | Perplexity Sonar Deep Research | July 21-24 |
| Deep Research Systems | Qwen Deep Research | July 21-24 |
| Native Search LLMs | Claude Opus 5 | August 12-14 |
| Native Search LLMs | Grok 4.5 | August 12-14 |
| Native Search LLMs | GPT-5.6 Sol | August 12-14 |
| Native Search LLMs | Gemini 3.1 Pro Preview | August 12-14 |
| Native Search LLMs | Sonar Reasoning Pro | August 12-14 |
| Native Search LLMs | Qwen3.8 Max (Native Search) | August 12-14 |
| local research framework | Qwen3.8 Max | August 12-14 |
| local research framework | GLM 5.2 | August 12-14 |
| local research framework | MiniMax M3 | August 12-14 |
| local research framework | DeepSeek V4 Flash | August 12-14 |
| local research framework | DeepSeek V4 Pro | August 12-14 |
| local research framework | Qwen3.7 Plus | August 12-14 |
| local research framework | Gemma 4 31B | August 12-14 |

（p.41, Table 27。OCR の表は行区切りが崩れ、Qwen3.8 Max と GLM 5.2 が Native Search 側に入っていたため、本文の区分（local = Gemma 4 31B・DeepSeek V4 Pro/Flash・Qwen3.8 Max・Qwen3.7 Plus・GLM 5.2・MiniMax M3）に合わせて並べ替えた。日付範囲は OCR の値のまま。）

#### 人手アノテーション（付録 I）(p.42, p.43)

- ルーブリックレベル: PhD レベルの 10 名が参加。12 レポート（各 1 ドメイン）の 3,695 件のレポート×ルーブリックを対象に、各ペアが 2 名の独立ラベルを受け取る。互いのラベルと LLM 判定は見えない。不一致は 3 人目が同じ基準とレポート該当箇所で裁定して最終人手基準とする。ラベルは Satisfied / Partially Satisfied / Not Satisfied の 3 値。Satisfied は必要な知識（本質的な関係と条件を含む）を明示または明確に言い換えている、Partially Satisfied は要件の実質的な一部をカバーするが本質的な詳細や条件が欠ける、Not Satisfied は必要な知識がない（関連エンティティへの言及や一般論は不可）。レポートにある内容だけで判断し、外部知識で補わない。裁定前の評価者間一致は Cohen の κ=0.841（3,695 件、元の 3 値ラベル）(p.42)。
- レポートレベル: 6 エージェント × 12 ケース = 72 レポート。同じ PhD 10 名のプール、各ケースで同じ 3 名が 6 レポートを breadth・depth・総合品質について 1〜10 の整数で独立に採点し、平均を人手基準とする。エージェント名・自動スコア・他者の採点は見えない (p.43)。

### 主結果

#### Table 2: DRBench Pro のメインテーブル

| エージェント | Overall Coverage | Breadth | Depth |
|---|---|---|---|
| **(1) Deep Research Systems** | | | |
| o3 Deep Research | 49.45 | 45.77 | 54.32（depth 2 位・下線） |
| Perplexity Sonar Deep Research | 46.06 | 40.00 | 54.08 |
| Qwen Deep Research | 35.16 | 29.33 | 43.37 |
| **(2) Native Search LLMs** | | | |
| Claude Opus 5 | **57.04** | **53.09** | **61.91** |
| Grok 4.5 | 50.98（2 位・下線） | 49.06（2 位・下線） | 53.69 |
| GPT-5.6 Sol | 47.80 | 43.13 | 53.96 |
| Gemini 3.1 Pro Preview | 45.50 | 42.65 | 49.44 |
| Sonar Reasoning Pro | 44.76 | 40.86 | 50.24 |
| Qwen3.8 Max | 36.53 | 31.08 | 44.09 |
| **(3) ローカル研究フレームワーク上のバックボーン** | | | |
| Qwen3.8 Max | 47.94 | 46.62 | 50.37 |
| MiniMax M3 | 45.34 | 44.34 | 47.55 |
| GLM 5.2 | 45.34 | 44.61 | 47.09 |
| DeepSeek V4 Flash | 42.63 | 41.42 | 45.04 |
| DeepSeek V4 Pro | 39.22 | 36.96 | 43.03 |
| Qwen3.7 Plus | 36.10 | 35.37 | 37.94 |
| Gemma 4 31B | 32.00 | 30.43 | 34.82 |

（p.7, Table 2。単位は %。太字・下線は未丸め値に基づく最良・次点。PDF 原本のページ画像と pdftotext で全数値を照合済み。下線位置は画像から読み取った。）

- 全体: Claude Opus 5 が総合（57.04%）で首位、breadth（53.09%）・depth（61.91%）も 1 位。Grok 4.5 と o3 Deep Research がそれに続き、それぞれ breadth・depth が相対的に強い。高い総合カバレッジには、主要方向を広くカバーすることと、関連知識連鎖を進めることの両方が要る (p.7)。
- 交差する breadth–depth プロファイル: エージェント順序は breadth と depth で大きく入れ替わる。最も明快なのは Qwen3.8 Max で、ローカルフレームワーク構成の breadth と depth はネイティブ検索構成よりそれぞれ 15.54 ポイント、6.28 ポイント高く、差の中心は breadth にある（46.62−31.08=15.54、50.37−44.09=6.28 で再計算一致）。同名モデルでも知識探索のパターンが違い、ローカルは主要方向をより包括的にカバーし、depth の差は相対的に小さい。同様の対比が Perplexity 製品ラインにも出る。Sonar Deep Research は Sonar Reasoning Pro より depth が高く、breadth はわずかに低い (p.7)。
- ローカルフレームワークでは Qwen3.8 Max が総合 47.94% で最高。限られた予算でも競争力のあるバックボーンが複数ある。上位バックボーン間では breadth が比較的近く、depth の差が総合の差を分ける。同じ知識源・ワークフロー・ツール制約・予算なので、残る差はタスク分解・ツール使用・証拠選択・レポート統合に関するバックボーン依存の振る舞いを反映する (p.8)。
- 図 1(b) は上位 5 つのネイティブ検索 LLM の棒グラフで、Table 2 と同じ値を示す。Breadth: Sonar Reasoning Pro 40.86、Gemini 3.1 Pro Preview 42.65、GPT-5.6 Sol 43.13、Grok 4.5 49.06、Claude Opus 5 53.09。Depth: Gemini 3.1 Pro Preview 49.44、Sonar Reasoning Pro 50.24、Grok 4.5 53.69、GPT-5.6 Sol 53.96、Claude Opus 5 61.91 (p.1, Figure 1(b))。

#### ドメイン別カバレッジ（4.3, Figure 4 / 付録 D.1 Figure 5, 6）

各エージェント×ドメインのスコアは 6 ケースの平均。列名の略称: o3 DR = o3 Deep Research、Sonar DR = Perplexity Sonar Deep Research、Qwen DR = Qwen Deep Research、Opus 5 = Claude Opus 5、Gemini 3.1 = Gemini 3.1 Pro Preview、Sonar RP = Sonar Reasoning Pro、Q3.8 Max (NS) = Qwen3.8 Max ネイティブ検索、Q3.8 Max (L) = Qwen3.8 Max ローカルフレームワーク、DS = DeepSeek、Q3.7 Plus = Qwen3.7 Plus、Gemma 4 = Gemma 4 31B。

**Overall Coverage（%）** (p.8, Figure 4)

| ドメイン | o3 DR | Sonar DR | Qwen DR | Opus 5 | Grok 4.5 | GPT-5.6 Sol | Gemini 3.1 | Sonar RP | Q3.8 Max (NS) | Q3.8 Max (L) | GLM 5.2 | MiniMax M3 | DS V4 Flash | DS V4 Pro | Q3.7 Plus | Gemma 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adult | 48.9 | 38.2 | 35.4 | 63.6 | 55.8 | 46.3 | 50.8 | 35.8 | 40.8 | 49.4 | 52.8 | 40.0 | 50.6 | 43.1 | 32.7 | 29.1 |
| Art & Design | 50.3 | 48.9 | 35.1 | 58.9 | 57.4 | 49.9 | 47.1 | 41.4 | 31.1 | 47.9 | 45.8 | 41.1 | 43.1 | 38.2 | 32.2 | 32.9 |
| Crime & Law | 48.1 | 40.1 | 22.1 | 57.3 | 46.3 | 38.2 | 40.0 | 40.0 | 27.9 | 45.1 | 39.5 | 47.8 | 41.6 | 42.3 | 34.7 | 25.2 |
| Education & Jobs | 49.1 | 51.3 | 33.8 | 62.2 | 59.9 | 50.4 | 51.0 | 52.3 | 40.5 | 53.2 | 49.4 | 46.2 | 52.1 | 46.7 | 44.1 | 38.7 |
| Entertainment | 47.0 | 45.8 | 23.9 | 49.0 | 47.1 | 45.1 | 41.8 | 43.6 | 35.9 | 43.7 | 40.2 | 36.8 | 38.9 | 37.1 | 32.1 | 29.7 |
| Fashion & Beauty | 45.7 | 49.8 | 28.8 | 56.9 | 50.6 | 46.4 | 44.7 | 42.2 | 37.3 | 42.3 | 46.2 | 40.8 | 36.7 | 42.9 | 38.5 | 26.1 |
| Finance & Business | 40.7 | 47.1 | 35.8 | 56.3 | 48.0 | 50.6 | 44.9 | 42.9 | 31.6 | 45.5 | 46.2 | 45.5 | 44.1 | 38.7 | 37.9 | 34.3 |
| Food & Dining | 37.5 | 37.6 | 19.5 | 47.2 | 36.4 | 34.9 | 35.6 | 31.5 | 23.4 | 42.4 | 39.7 | 45.0 | 37.7 | 37.0 | 32.3 | 29.6 |
| Games | 52.5 | 48.6 | 36.7 | 54.5 | 54.1 | 45.4 | 48.7 | 48.4 | 39.4 | 47.0 | 50.1 | 50.9 | 42.0 | 44.1 | 40.2 | 34.9 |
| Hardware | 54.4 | 52.7 | 44.0 | 60.0 | 50.6 | 47.3 | 50.3 | 46.6 | 42.6 | 53.2 | 46.7 | 50.7 | 44.5 | 34.8 | 39.3 | 39.4 |
| Health | 53.4 | 54.3 | 51.7 | 60.5 | 57.9 | 53.8 | 53.4 | 53.4 | 46.4 | 51.6 | 40.7 | 51.6 | 47.5 | 44.4 | 42.0 | 38.9 |
| History | 51.2 | 51.1 | 38.3 | 55.8 | 48.9 | 43.9 | 44.6 | 46.1 | 34.8 | 45.8 | 44.4 | 42.7 | 38.2 | 39.8 | 32.8 | 30.2 |
| Home & Hobbies | 56.8 | 45.2 | 34.4 | 61.7 | 54.5 | 52.3 | 47.6 | 46.2 | 42.0 | 56.5 | 46.6 | 45.8 | 45.3 | 36.8 | 39.8 | 37.4 |
| Industrial | 32.0 | 28.6 | 14.3 | 45.2 | 38.7 | 30.7 | 26.4 | 26.2 | 21.6 | 37.7 | 31.9 | 31.0 | 29.6 | 19.9 | 23.6 | 19.8 |
| Literature | 53.2 | 37.2 | 40.3 | 49.6 | 47.3 | 47.2 | 47.3 | 44.8 | 37.1 | 44.6 | 47.4 | 42.6 | 34.0 | 39.7 | 31.1 | 24.8 |
| Politics | 50.5 | 52.1 | 42.6 | 56.2 | 54.3 | 53.8 | 46.4 | 49.7 | 37.6 | 49.3 | 41.5 | 51.1 | 41.2 | 35.0 | 30.7 | 32.7 |
| Religion | 52.4 | 42.5 | 43.3 | 62.1 | 58.4 | 45.7 | 47.3 | 47.9 | 35.8 | 48.2 | 44.4 | 47.4 | 42.6 | 37.4 | 36.2 | 32.0 |
| Science & Technology | 58.7 | 57.9 | 45.6 | 62.4 | 59.0 | 62.1 | 53.7 | 54.5 | 50.6 | 53.9 | 52.7 | 51.9 | 46.0 | 47.4 | 39.9 | 41.4 |
| Social Life | 47.2 | 41.0 | 37.9 | 58.4 | 51.5 | 48.1 | 48.1 | 41.6 | 39.5 | 48.2 | 44.5 | 47.8 | 44.5 | 35.2 | 40.6 | 28.7 |
| Software | 53.1 | 53.1 | 43.8 | 63.2 | 55.2 | 54.4 | 49.1 | 52.9 | 39.2 | 49.7 | 50.7 | 47.6 | 48.1 | 41.5 | 44.8 | 30.7 |
| Software Development | 60.8 | 55.9 | 49.2 | 67.9 | 54.4 | 62.7 | 54.4 | 58.4 | 50.4 | 58.4 | 54.1 | 51.8 | 52.9 | 47.3 | 41.0 | 39.5 |
| Sports & Fitness | 44.4 | 42.8 | 31.7 | 49.4 | 46.7 | 42.9 | 36.1 | 41.4 | 33.3 | 41.2 | 41.1 | 37.3 | 40.2 | 38.1 | 35.5 | 31.7 |
| Transportation | 49.0 | 37.9 | 19.9 | 54.6 | 36.0 | 49.1 | 40.0 | 39.4 | 27.0 | 46.3 | 42.7 | 44.2 | 41.4 | 34.4 | 30.4 | 25.8 |
| Travel | 49.6 | 46.0 | 35.4 | 55.9 | 54.3 | 46.1 | 42.7 | 47.3 | 30.7 | 49.4 | 48.7 | 50.7 | 40.3 | 39.3 | 34.2 | 34.6 |

- エージェント平均で最も高いのは Software Development（53.69%）、Science & Technology（52.36%）、Health（50.10%）。最も低いのは Industrial（28.58%）、Food & Dining（35.45%）(p.8)。（筆者による 16 エージェント平均の再計算では Software Development 53.69、Science & Technology 52.36、Health 50.09、Industrial 28.57、Food & Dining 35.46 で、論文値と末尾の丸め差のみ。）
- Claude Opus 5 は 24 ドメインのうち 23 でトップ、Literature だけは o3 Deep Research がトップ（Literature: o3 DR 53.2、Opus 5 49.6）(p.8)。

**Breadth（%）** (p.23, Figure 5)

| ドメイン | o3 DR | Sonar DR | Qwen DR | Opus 5 | Grok 4.5 | GPT-5.6 Sol | Gemini 3.1 | Sonar RP | Q3.8 Max (NS) | Q3.8 Max (L) | GLM 5.2 | MiniMax M3 | DS V4 Flash | DS V4 Pro | Q3.7 Plus | Gemma 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adult | 42.7 | 29.9 | 30.8 | 59.2 | 51.1 | 41.8 | 48.5 | 28.8 | 32.0 | 47.2 | 50.6 | 40.2 | 47.2 | 41.2 | 28.9 | 27.6 |
| Art & Design | 47.6 | 44.9 | 29.9 | 60.4 | 56.8 | 46.3 | 44.6 | 38.4 | 27.6 | 50.2 | 46.4 | 39.4 | 43.8 | 39.3 | 32.5 | 30.5 |
| Crime & Law | 44.0 | 31.5 | 15.7 | 53.1 | 40.9 | 29.5 | 38.5 | 35.7 | 20.1 | 43.1 | 38.4 | 45.8 | 40.5 | 41.2 | 29.8 | 21.9 |
| Education & Jobs | 43.8 | 41.8 | 25.5 | 57.6 | 59.2 | 43.1 | 50.7 | 49.4 | 33.6 | 52.2 | 52.0 | 49.9 | 51.4 | 43.2 | 44.8 | 37.9 |
| Entertainment | 46.4 | 38.3 | 18.6 | 46.3 | 47.6 | 40.1 | 41.9 | 41.1 | 32.7 | 42.2 | 39.2 | 37.3 | 36.2 | 32.8 | 31.0 | 31.2 |
| Fashion & Beauty | 44.4 | 45.1 | 23.6 | 52.9 | 50.1 | 43.6 | 46.2 | 39.2 | 34.8 | 43.4 | 49.2 | 41.5 | 36.2 | 42.7 | 41.8 | 26.7 |
| Finance & Business | 36.1 | 40.4 | 28.4 | 49.3 | 46.3 | 46.3 | 39.9 | 37.1 | 24.1 | 45.5 | 44.2 | 43.0 | 45.5 | 32.9 | 40.1 | 34.6 |
| Food & Dining | 35.4 | 33.1 | 13.6 | 46.7 | 33.0 | 33.3 | 35.0 | 30.0 | 21.5 | 44.3 | 41.0 | 49.0 | 43.6 | 40.4 | 37.6 | 31.8 |
| Games | 52.8 | 45.3 | 30.1 | 52.6 | 54.0 | 41.4 | 44.6 | 44.7 | 32.3 | 43.3 | 50.1 | 48.1 | 42.2 | 44.2 | 42.0 | 31.5 |
| Hardware | 48.5 | 44.6 | 35.2 | 55.3 | 50.5 | 40.1 | 45.1 | 38.6 | 35.4 | 52.0 | 44.8 | 49.3 | 42.4 | 31.1 | 36.5 | 38.0 |
| Health | 50.1 | 46.4 | 45.3 | 55.9 | 55.1 | 45.4 | 49.9 | 47.4 | 41.2 | 51.5 | 42.4 | 51.1 | 43.7 | 39.5 | 39.0 | 36.4 |
| History | 48.7 | 47.2 | 36.0 | 51.7 | 49.5 | 39.5 | 46.4 | 42.8 | 31.8 | 42.8 | 42.0 | 44.8 | 38.1 | 38.2 | 31.4 | 28.6 |
| Home & Hobbies | 51.8 | 40.5 | 27.8 | 57.0 | 49.4 | 48.3 | 43.9 | 38.7 | 35.7 | 54.6 | 43.1 | 42.2 | 41.9 | 30.3 | 38.8 | 34.0 |
| Industrial | 27.6 | 21.7 | 10.7 | 39.9 | 35.3 | 25.9 | 21.1 | 20.9 | 17.4 | 31.4 | 29.5 | 27.4 | 26.5 | 16.2 | 19.9 | 17.4 |
| Literature | 51.1 | 32.3 | 34.4 | 46.1 | 46.0 | 42.7 | 43.8 | 40.2 | 30.5 | 42.0 | 46.3 | 37.4 | 32.5 | 39.9 | 29.6 | 22.9 |
| Politics | 47.7 | 45.5 | 38.5 | 48.8 | 51.8 | 47.3 | 41.5 | 43.1 | 32.9 | 48.9 | 40.0 | 46.5 | 38.3 | 32.2 | 29.0 | 28.7 |
| Religion | 49.1 | 33.5 | 37.9 | 58.1 | 55.2 | 40.3 | 43.8 | 46.7 | 31.3 | 43.6 | 40.2 | 46.1 | 39.9 | 31.9 | 34.3 | 25.9 |
| Science & Technology | 54.0 | 52.9 | 42.9 | 58.4 | 57.4 | 58.9 | 51.6 | 52.2 | 45.3 | 52.4 | 49.8 | 54.3 | 44.8 | 47.9 | 41.0 | 43.5 |
| Social Life | 41.4 | 34.3 | 29.1 | 53.7 | 46.6 | 41.5 | 47.0 | 37.6 | 33.0 | 42.3 | 39.9 | 40.3 | 37.4 | 28.7 | 35.5 | 22.2 |
| Software | 49.2 | 47.7 | 39.9 | 58.9 | 52.2 | 51.4 | 46.2 | 48.4 | 35.3 | 50.9 | 53.3 | 47.6 | 48.4 | 39.2 | 45.4 | 33.4 |
| Software Development | 54.4 | 50.1 | 39.1 | 61.1 | 50.2 | 54.5 | 45.8 | 55.3 | 41.7 | 59.9 | 54.4 | 51.9 | 51.5 | 41.8 | 40.9 | 32.6 |
| Sports & Fitness | 41.2 | 40.7 | 26.5 | 46.0 | 50.6 | 41.6 | 33.6 | 40.0 | 29.8 | 38.4 | 40.2 | 33.5 | 37.6 | 34.2 | 35.7 | 32.5 |
| Transportation | 44.7 | 31.1 | 15.1 | 52.9 | 35.7 | 46.1 | 35.7 | 37.9 | 21.0 | 43.1 | 41.3 | 41.8 | 39.8 | 33.0 | 26.7 | 24.6 |
| Travel | 45.9 | 41.1 | 29.2 | 52.1 | 52.9 | 46.2 | 38.0 | 46.5 | 25.2 | 53.8 | 52.6 | 55.7 | 44.7 | 45.2 | 36.9 | 35.9 |

**Depth（%）** (p.24, Figure 6)

| ドメイン | o3 DR | Sonar DR | Qwen DR | Opus 5 | Grok 4.5 | GPT-5.6 Sol | Gemini 3.1 | Sonar RP | Q3.8 Max (NS) | Q3.8 Max (L) | GLM 5.2 | MiniMax M3 | DS V4 Flash | DS V4 Pro | Q3.7 Plus | Gemma 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adult | 56.4 | 49.6 | 44.2 | 68.7 | 61.0 | 52.4 | 53.4 | 45.7 | 53.4 | 52.4 | 55.4 | 41.2 | 55.5 | 46.1 | 38.9 | 32.2 |
| Art & Design | 53.8 | 53.5 | 41.9 | 57.9 | 58.3 | 54.9 | 50.7 | 45.7 | 36.7 | 46.1 | 46.5 | 43.7 | 42.7 | 37.8 | 33.3 | 36.5 |
| Crime & Law | 52.9 | 52.1 | 33.1 | 62.4 | 53.1 | 50.8 | 43.3 | 46.3 | 40.7 | 47.7 | 41.8 | 50.2 | 43.3 | 44.9 | 41.1 | 29.6 |
| Education & Jobs | 56.4 | 63.4 | 46.6 | 67.6 | 61.6 | 59.7 | 51.8 | 57.2 | 49.7 | 55.0 | 47.2 | 43.2 | 53.7 | 51.5 | 43.6 | 40.2 |
| Entertainment | 49.1 | 55.4 | 31.1 | 54.0 | 48.4 | 51.3 | 42.3 | 47.0 | 40.4 | 47.3 | 42.3 | 38.3 | 43.2 | 43.9 | 34.4 | 29.9 |
| Fashion & Beauty | 48.6 | 55.3 | 35.6 | 61.4 | 51.5 | 49.8 | 44.2 | 47.0 | 40.7 | 42.3 | 44.3 | 41.9 | 39.4 | 45.0 | 35.7 | 27.0 |
| Finance & Business | 46.7 | 55.6 | 45.6 | 64.8 | 50.4 | 56.2 | 51.2 | 50.2 | 42.1 | 46.5 | 50.0 | 48.6 | 43.4 | 46.0 | 36.2 | 34.6 |
| Food & Dining | 40.6 | 43.4 | 28.5 | 48.2 | 40.5 | 37.8 | 36.6 | 34.6 | 27.0 | 41.0 | 39.3 | 41.3 | 33.5 | 34.3 | 28.2 | 28.7 |
| Games | 53.9 | 52.6 | 45.4 | 57.1 | 55.5 | 50.9 | 54.4 | 53.8 | 48.7 | 51.5 | 51.0 | 54.5 | 43.4 | 46.1 | 38.9 | 38.9 |
| Hardware | 61.7 | 62.7 | 55.5 | 65.6 | 51.2 | 55.8 | 56.1 | 56.7 | 51.9 | 55.8 | 49.1 | 52.6 | 48.5 | 39.2 | 43.6 | 41.3 |
| Health | 58.3 | 64.9 | 60.3 | 66.7 | 61.6 | 64.6 | 58.3 | 61.6 | 53.8 | 52.8 | 40.4 | 53.5 | 52.6 | 51.1 | 47.3 | 43.1 |
| History | 54.5 | 56.0 | 41.5 | 60.5 | 48.9 | 49.7 | 43.1 | 51.5 | 39.7 | 49.4 | 48.3 | 41.4 | 38.9 | 42.4 | 34.8 | 33.1 |
| Home & Hobbies | 63.2 | 51.8 | 44.6 | 67.1 | 60.3 | 58.4 | 52.6 | 57.0 | 50.4 | 60.6 | 51.4 | 52.4 | 51.0 | 46.4 | 42.8 | 41.6 |
| Industrial | 38.1 | 39.5 | 19.3 | 51.7 | 43.3 | 37.6 | 34.1 | 33.5 | 27.2 | 46.5 | 36.3 | 36.0 | 33.5 | 26.5 | 29.0 | 23.7 |
| Literature | 55.7 | 44.0 | 47.8 | 54.6 | 49.3 | 53.1 | 51.3 | 50.0 | 46.2 | 47.5 | 48.9 | 48.7 | 36.8 | 40.3 | 33.9 | 27.9 |
| Politics | 54.5 | 60.5 | 48.0 | 65.2 | 58.6 | 62.6 | 52.6 | 58.8 | 44.3 | 51.8 | 43.9 | 58.2 | 44.4 | 38.8 | 33.8 | 37.9 |
| Religion | 56.8 | 55.5 | 50.6 | 66.7 | 62.0 | 53.1 | 51.2 | 49.8 | 41.7 | 53.9 | 50.7 | 49.3 | 45.8 | 44.3 | 38.4 | 40.0 |
| Science & Technology | 64.0 | 63.4 | 49.0 | 66.8 | 60.7 | 65.6 | 56.6 | 57.8 | 56.8 | 55.8 | 55.9 | 50.0 | 48.8 | 47.4 | 39.3 | 39.9 |
| Social Life | 54.3 | 49.6 | 49.9 | 64.2 | 57.9 | 56.1 | 50.8 | 47.5 | 48.3 | 55.1 | 50.3 | 57.4 | 53.6 | 44.2 | 46.8 | 37.4 |
| Software | 57.9 | 60.2 | 48.8 | 67.9 | 59.0 | 58.4 | 52.8 | 58.5 | 44.2 | 49.1 | 49.3 | 48.4 | 48.8 | 45.8 | 45.1 | 29.1 |
| Software Development | 68.7 | 63.4 | 63.0 | 76.2 | 59.2 | 72.5 | 65.6 | 62.2 | 61.4 | 57.6 | 54.1 | 52.3 | 54.5 | 54.6 | 42.1 | 48.6 |
| Sports & Fitness | 48.6 | 46.3 | 38.3 | 53.5 | 43.3 | 44.7 | 39.2 | 43.5 | 37.5 | 45.9 | 42.3 | 42.7 | 44.2 | 43.6 | 35.7 | 32.3 |
| Transportation | 54.3 | 47.1 | 28.5 | 56.6 | 36.9 | 52.8 | 45.2 | 41.2 | 36.7 | 50.2 | 45.8 | 47.8 | 43.8 | 37.0 | 34.9 | 28.0 |
| Travel | 54.5 | 52.0 | 43.7 | 60.5 | 56.2 | 46.3 | 49.3 | 48.7 | 38.7 | 46.9 | 46.0 | 47.7 | 37.9 | 35.7 | 32.9 | 34.0 |

#### 研究タスクの品質と漏洩（4.4）(p.8, p.9)

144 件のクエリ全てを 3 基準（研究価値・公開回答可能性・割り当てドメインとの整合）で手動レビューした。基準定義は付録 C.2（後述）。

| 基準 | Poor | Medium | Good |
|---|---|---|---|
| Research value | 0 | 0 | 144 |
| Public answerability | 0 | 0 | 144 |
| Query-domain match | 0 | 3 | 141 |

（p.9, Table 3）

- 最初の 2 基準は全件 Good。ドメイン整合は 141 件が Good、3 件が Medium。Medium の 3 件は部分木サンプリングが単一ドメインに閉じないトピック固有のスコープを作るため自然なドメイン横断が起きたもので、クエリ自体は一貫していて公開情報で答えられ、ベンチマーク評価に十分な整合があるとしている (p.8)。
- クエリが評価用の隠しエンティティ情報を漏らしていないかの検査: 24 ケース（ドメインごとに 1 つ）で、クエリと部分木内の全ての非ルートエンティティタイトルを比較し、7,385 件のクエリ×エンティティ比較を作り、文字列一致を手動で確認した。一般語の重なり 34 件は、部分木のタイトルやその構成要素が研究クエリに自然に出る普通の語句で特定のエンティティを一意に指さないため除外した。確認された漏洩は 8 件で、第 1 ホップはゼロ。漏洩率が低いので後続のレポート生成やベンチマーク評価に実質的な影響はないと論文は判断する (p.8, p.9)。

| ホップ距離 | 検査エンティティ数 | 一般語一致 | 確認された漏洩 n (%) |
|---|---|---|---|
| h(v)=1 | 240 | 3 | 0 (0%) |
| h(v)=2 | 1,200 | 9 | 5 (0.417%) |
| h(v)=3 | 5,945 | 22 | 3 (0.050%) |
| 合計 | 7,385 | 34 | 8 (0.108%) |

（p.9, Table 4。合計行は再計算で一致: 240+1,200+5,945=7,385、3+9+22=34、0+5+3=8。）

#### 付録 C.2: 研究クエリ品質基準 (p.19)

- Research Value: クエリがレポートを書く価値があるか。強いクエリは関連証拠にまたがる実質的な調査・検索・統合を要する。短い事実照会で足りるものは研究価値が低い。
- Public Answerability: 信頼できる公開情報源が原理的に答えを支えられるか。答えが単一の情報源にある必要はないが、要求される知見は私的情報や裏づけのない推測なしに検証できなければならない。
- Query-Domain Match: クエリの中心テーマと求める分析が割り当てドメインに合うか。レビュー時にはドメインがクエリと併記される。ドメイン横断のつながりは、割り当てドメインが中心である限り整合として認める。付随的なつながりだけでは不十分。

#### 先行ベンチマークとの整合（付録 C.3）(p.19, p.20)

- Table 13 は、先行ベンチマークの結果から、Table 2 に現れるモデルファミリーと定義が近い評価次元を選んで並べたもの。行の設定: 1 = Deep Research 製品（計画・反復検索・レポート生成を統合したエンドツーエンドの製品・システム）、2 = ネイティブ検索・検索ツール、3 = 外部フレームワーク＋バックボーン。同じモデルでも研究ごとに設定が違いうる。HiEviDR では 3_R と 3_D がそれぞれ RAG と Deep Research ワークフロー。ResearchRubrics は高い概念的 breadth または深い論理的ネストを持つタスクでの二値コンプライアンス、DR-Arena の Depth/Width 値は失敗タイプの構成比であって単独の能力スコアではない。スコアの尺度は各ベンチマーク・指標に固有。

| 設定 | モデル／システム | スコア |
|---|---|---|
| **(a) DeepResearch Bench (Table 1)** | RACE Comp. ↑ / RACE Depth ↑ | |
| 1 | OpenAI DR | 46.87 / 45.25 |
| 1 | Perplexity DR | 40.69 / 39.39 |
| 1 | Grok Deeper Search | 37.97 / 35.37 |
| 1 | Gemini-2.5-Pro DR | 48.53 / 48.50 |
| 2 | Perplexity-Sonar-Reasoning-Pro (high) | 37.38 / 36.11 |
| 2 | Gemini-2.5-Pro-Grounding | 34.06 / 29.79 |
| **(b) DeepResearch Bench II (Table 3)** | InfoRecall ↑ | |
| 1 | OpenAI-GPT-o3 DR | 39.98 |
| 1 | Gemini-3-Pro DR | 39.09 |
| 1 | Gemini-2.5-Pro DR | 34.91 |
| 1 | Qwen3-Max DR | 34.18 |
| 1 | Grok Deep Search | 33.52 |
| 1 | Perplexity Research | 33.05 |
| **(c) ResearchRubrics (Figure 12)** | High conceptual breadth ↑ / Deep logical nesting ↑ | |
| 1 | Gemini DR | 56.5% / 59.6% |
| 1 | ChatGPT DR | 53.1% / 57.5% |
| 1 | Perplexity DR | 50.8% / 47.5% |
| **(d) Wiki Live Challenge (Table 1)** | Broad ↑ / Cov. Wiki ↑ | |
| 1 | OpenAI o3 DR | 45.75 / 25.12 |
| 1 | Perplexity DR | 37.63 / 29.21 |
| 1 | Qwen-3-max DR | 40.00 / 22.22 |
| 1 | Grok Deep Search | 35.75 / 20.73 |
| 1 | Gemini-2.5-pro DR | 59.88 / 30.76 |
| 1 | Gemini-3-pro DR | 67.12 / 28.83 |
| 3 | Langchain (GPT-5) | 59.88 / 20.96 |
| **(e) DeepResearchEval (Table 3)** | Covera. ↑ | |
| 1 | OpenAI DR | 8.6 |
| 1 | Perplexity DR | 8.2 |
| 1 | Grok4 DR | 8.5 |
| 1 | Qwen-3-235B-A22B DR | 8.0 |
| 1 | Gemini-2.5-Pro DR | 9.2 |
| **(f) Super Research (Table 1)** | Coverage ↑ | |
| 1 | o3 DR | 23.44 |
| 1 | Sonar DR | 28.26 |
| 1 | Gemini DR | 33.15 |
| 2 | Grok-4-1-fast | 30.09 |
| 3 | Deepseek-r1 | 24.21 |
| 3 | Minimax-m2.1 | 20.91 |
| **(g) From Simple QA to Deep Research (Table 4)** | Agent qh ↑ / qo ↑ / qa ↑ | |
| 3 | GPT-5.6 Terra | 0.86 / 0.67 / 0.70 |
| 3 | [[wiki/entities/glm-5-2|GLM-5.2]] | 0.80 / 0.68 / 0.69 |
| 3 | DeepSeek-V4-Pro | 0.83 / 0.68 / 0.73 |
| 3 | Qwen3.7-Max | 0.83 / 0.67 / 0.71 |
| 3 | MiniMax-M2.5 | 0.67 / 0.42 / 0.55 |
| **(h) HiEviDR (Table 3)** | Wiki Report ↑ / Arxiv Report ↑ | |
| 3_R | Gemma4-31B-it | 18.28 / 19.26 |
| 3_R | GPT-5.6-sol | 18.88 / 19.69 |
| 3_R | Grok-4.5 | 18.66 / 19.43 |
| 3_D | Gemma4-31B-it | 19.04 / 19.58 |
| 3_D | GPT-5.6-sol | 19.33 / 19.73 |
| 3_D | Grok-4.5 | 19.00 / 18.90 |
| **(i) DR-Arena (Table 3 / Figure 6)** | DR-Arena Elo ↑ / Depth-type share / Width-type share | |
| 2 | GPT-5.1-Search | 1084 / 27% / 26% |
| 2 | Gemini-2.5-Pro-Grounding | 1054 / 33% / 24% |
| 2 | o3-Search | 1041 / 19% / 30% |
| 2 | Grok-4-Search | 958 / 30% / 25% |
| 2 | Claude-Opus-4.1-Search | 921 / 31% / 25% |
| 2 | Perplexity-Sonar-Pro-High | 942 / 37% / 26% |
| **(j) LiveResearchBench (Table 1)** | Coverage & Comprehensiveness ↑ | |
| 1 | OpenAI o3 DR | 85.0 |
| 1 | Perplexity Sonar DR | 65.5 |
| 1 | Grok-4 DR | 86.3 |
| 1 | Gemini DR | 75.8 |
| 2 | GPT-5 | 83.4 |
| 2 | Gemini 2.5 Pro | 73.1 |
| 2 | Claude 4.1 Opus | 50.8 |
| 2 | Perplexity Sonar Reasoning Pro | 46.7 |
| 3 | Deerflow+ (w. GPT-5) | 61.6 |
| 3 | Open DR (w. GPT-5) | 65.3 |

（p.20, Table 13。表中の数値は各原論文から引かれたもので、DRBench Pro 自身の結果ではない。PDF の pdftotext 出力と突き合わせ済み。）

- 解釈: 異なる実験設定・モデルバージョン・指標定義があるため、相対的な傾向だけを比べる。o3 Deep Research が Perplexity Sonar Deep Research より総合カバレッジが高い順序は、DeepResearch Bench・DeepResearch Bench II・ResearchRubrics・Wiki Live Challenge の Broad・DeepResearchEval・LiveResearchBench の選択次元でも OpenAI > Perplexity と現れる。o3 Deep Research が Qwen Deep Research より高いことも DeepResearch Bench II・Wiki Live Challenge・DeepResearchEval の製品ファミリー結果と整合する。ネイティブ検索モデルでは LiveResearchBench が GPT-5 を Gemini 2.5 Pro と Sonar Reasoning Pro の上に置き、Table 2 の対応モデルファミリーの総合カバレッジ順序と一致する (p.19)。
- 一方、Wiki Live Challenge の Cov. Wiki、Super Research の Coverage、From Simple QA to Deep Research における GLM-5.2 と DeepSeek-V4-Pro の比較では順序が異なる。論文はこれらを合わせて、本評価がいくつかの先行ベンチマークの相対的傾向を再現するという補完的な妥当性の証拠だとする (p.19)。

#### 人手整合（4.5）(p.9, p.10)

- レポートレベル: 6 エージェント × 12 ケースの 72 レポートについて、独立した専門家 3 名の breadth・depth・総合品質（1〜10）の平均を人手基準として、最終指標とフラット／構造的カバレッジのベースライン、および構成要素のアブレーションを比較した。評価対象レポートとルーブリック判定は固定。最終指標は 3 次元で Kendall τb 0.696〜0.751、Spearman ρs 0.777〜0.833 の強い一致を示し、評価したベースラインとアブレーションの中で両統計とも最高 (p.9)。

| 次元 | スコアリング方式 | τb↑ | ρs↑ |
|---|---|---|---|
| Overall | Final metrics | 0.751 | 0.833 |
| Overall | Level-balanced coverage | 0.615 | 0.718 |
| Overall | Flat coverage | 0.508 | 0.597 |
| Breadth | Final metrics | 0.696 | 0.777 |
| Breadth | Branch coverage | 0.533 | 0.592 |
| Breadth | w/o descendant fusion | 0.643 | 0.714 |
| Depth | Final metrics | 0.727 | 0.813 |
| Depth | Within-path pair coverage | 0.577 | 0.664 |
| Depth | w/o continuity discount | 0.668 | 0.761 |

（p.9, Table 5。Kendall の τb と Spearman の ρs はケース内で計算してケース間で平均。）

- ルーブリックレベル: 12 レポート（各 1 ドメイン）の 3,695 件のルーブリック判定について、3 つの LLM 判定器（Gemini 2.5 Pro、Qwen 3.8 Max、DeepSeek V4 Pro）が Satisfied / Partially Satisfied / Not Satisfied を付け、人手レビュー済みラベルと比較した。二値一致では人手・判定の双方で Satisfied を 1、それ以外 2 値を 0 に写す。Macro-F1 はレポートごとに計算して 12 レポートで平均 (p.9)。

| 判定器 | Macro-F1 二値 | Macro-F1 三値 |
|---|---|---|
| Gemini 2.5 Pro | 0.893 | 0.806 |
| Qwen 3.8 Max | 0.840 | 0.718 |
| DeepSeek V4 Pro | 0.865 | 0.630 |

（p.9, Table 6）

- 二値 vs 三値: 3 判定器すべてで二値の平均 Macro-F1 が三値より高い。ResearchRubrics（Sharma et al., 2026）で報告された傾向と一致するので、指標計算には二値のルーブリックスコアを採用する (p.10)。
- 判定モデルの比較: 二値では Gemini 2.5 Pro が人手レビュー済みラベルと最も一致するため、Gemini 2.5 Pro を判定器とし、その三値出力を二値に変換して最終評価に使う (p.10)。

#### 指標の検証（付録 C.4）(p.21〜p.23)

- 比較手順: 6 エージェント（Perplexity Sonar Deep Research、ネイティブ検索の GPT-5.6 Sol・Gemini 3.1 Pro Preview・Sonar Reasoning Pro、ローカルフレームワークの GLM 5.2・MiniMax M3）× 12 ケース（各別ドメイン）の 72 レポート。全方式が同じレポート・参照木・二値ルーブリック判定を使う。最終指標を 6 つのフラット／構造的ベースライン（総合・breadth・depth に 2 つずつ）と、4 つの構成要素アブレーションに比べた。ケース内で方式スコアと専門家平均の Kendall τb・Spearman ρs を計算して 12 ケースで等しく平均する。Tie rate はケース内で同点のレポート対の割合をケース間で平均したもの (p.21)。
- ベースライン方式の定義（参照木 T=(V,E)、ルート s、研究方向 A=Ch(s)、二値スコア x(v)。E_ℓ はターゲットノードのホップ距離が ℓ∈{1,2,3} のエッジ集合で C_ℓ = |E_ℓ|^{-1} Σ x(v)。b∈A に対し E_b は b に入るエッジと部分木内の全エッジ、E_{b,ℓ}=E_b∩E_ℓ。ベースラインは全てケース単位で、分母は参照木で固定）(p.21)。
  - S1 Flat coverage: 全てのルーブリック付きエッジを等しい重みにする。S_c^flat = (1/|E|) Σ_{(u,v)∈E} x(v)。
  - S2 Level-balanced coverage: ホップ距離 1, 2, 3 のカバレッジを等しい重みにする。S_c^level = (C_1+C_2+C_3)/3。
  - B1 Branch coverage: 枝の中でどれか 1 エッジでも満たせばその枝をカバー済みとする。B_c^branch = (1/|A|) Σ_{b∈A} 1[Σ_{(u,v)∈E_b} x(v) > 0]。
  - B2 Multi-level direction coverage: ホップ距離 1, 2, 3 ごとにカバーされた研究方向の割合を平均する。B_c^multi = (1/(3|A|)) Σ_{ℓ=1..3} Σ_{b∈A} 1[Σ_{(u,v)∈E_{b,ℓ}} x(v) > 0]。
  - D1 Terminal-level coverage: 第 3 ホップのカバレッジだけを数える。D_c^terminal = C_3。
  - D2 Within-path pair coverage: 実際に 3 ホップあるルート〜葉の経路集合 P_3 の各経路（知識連鎖）について、3 つのエッジ対の共被覆の平均を取る。D_c^pair = (1/|P_3|) Σ_{p∈P_3} [x(v_p1)x(v_p2) + x(v_p1)x(v_p3) + x(v_p2)x(v_p3)] / 3。v_pℓ は経路 p 上でルートから距離 ℓ のノード。経路は等しい重みで、共有される祖先は経路ごとに数え、短い経路は除く (p.22)。
- アブレーション方式は最終指標 F0 のパラメータを 1 つ端点値に動かして構成要素を無効にする（他は既定 β=0.60、α=0.25、η=0.75、ρ=0.50）。子スコアは各バリアントで再帰的に再計算し、実際の葉の初期化 B(v)=D(v)=x(v) とケースレベル集約規則は保持する (p.22)。

| ID | 方式 | パラメータ変更 | 評価指標 | 説明 |
|---|---|---|---|---|
| A-B1 | w/o descendant fusion | β: 0.60 → 1 | Breadth | ケースレベル breadth が C_1 に退化 |
| A-D1 | w/o continuity discount | η: 0.75 → 1 | Depth | 連続性ディスカウントを除く |
| A-D2 | w/o descendant credit beyond gaps | η: 0.75 → 0 | Depth | 未カバー関係で子孫のクレジットを遮断 |
| A-D3 | w/o direct relation contribution | α: 0.25 → 0 | Depth | 非葉の直接クレジットを除くが連続性係数は残す |

（p.22, Table 14）

| 指標 | ID | 方式 | τb↑ | ρs↑ | Tie rate (%) |
|---|---|---|---|---|---|
| Overall | F0 | Final metrics | 0.751 | 0.833 | 0.56 |
| Overall | S2 | Level-balanced coverage | 0.615 | 0.718 | 0.56 |
| Overall | S1 | Flat coverage | 0.508 | 0.597 | 4.44 |
| Breadth | F0 | Final metrics | 0.696 | 0.777 | 0.56 |
| Breadth | B1 | Branch coverage | 0.533 | 0.592 | 26.11 |
| Breadth | B2 | Multi-level direction coverage | 0.463 | 0.545 | 8.89 |
| Breadth | A-B1 | w/o descendant fusion | 0.643 | 0.714 | 16.11 |
| Depth | F0 | Final metrics | 0.727 | 0.813 | 0.56 |
| Depth | D2 | Within-path pair coverage | 0.577 | 0.664 | 2.22 |
| Depth | D1 | Terminal-level coverage | 0.488 | 0.575 | 9.44 |
| Depth | A-D1 | w/o continuity discount | 0.668 | 0.761 | 0.56 |
| Depth | A-D2 | w/o descendant credit beyond gaps | 0.653 | 0.755 | 1.11 |
| Depth | A-D3 | w/o direct relation contribution | 0.583 | 0.678 | 3.33 |

（p.22, Table 15。F0 = 最終指標、A- 接頭辞 = アブレーション。）

#### メトリクス感度（4.6）(p.10)

集約パラメータを動かして、各エージェントの 144 ケース平均の breadth と depth を再計算し、16 エージェントの順位を既定構成と比べた。Exact reversals は順序が入れ替わるエージェント対の数、practical reversals はさらに、既定構成と試験構成の両方で 2 エージェントの絶対スコア差が 0.5 ポイントを超えるもの。

| 変種 | α | η | ρ | β | Spearman rs (B/D) | Exact (B/D) | Practical (B/D) |
|---|---|---|---|---|---|---|---|
| Default | 0.25 | 0.75 | 0.50 | 0.60 | 1.000/1.000 | 0/0 | 0/0 |
| α-Low | 0.10 | 0.75 | 0.50 | 0.60 | 1.000/0.979 | 0/5 | 0/2 |
| α-High | 0.40 | 0.75 | 0.50 | 0.60 | 1.000/0.976 | 0/6 | 0/1 |
| η-Low | 0.25 | 0.50 | 0.50 | 0.60 | 1.000/0.997 | 0/1 | 0/0 |
| η-High | 0.25 | 0.90 | 0.50 | 0.60 | 1.000/1.000 | 0/0 | 0/0 |
| ρ-Low | 0.25 | 0.75 | 0.40 | 0.60 | 1.000/0.994 | 0/2 | 0/0 |
| ρ-High | 0.25 | 0.75 | 0.60 | 0.60 | 1.000/0.985 | 0/4 | 0/0 |
| β-Low | 0.25 | 0.75 | 0.50 | 0.50 | 1.000/1.000 | 0/0 | 0/0 |
| β-High | 0.25 | 0.75 | 0.50 | 0.75 | 0.997/1.000 | 1/0 | 0/0 |

（p.10, Table 7。エージェント対は 120 組。値は全て breadth/depth の順。）

- 順位はテストした摂動全てで安定し、Spearman 相関は breadth で 0.997 以上、depth で 0.976 以上。depth は α に最も敏感で、0.25 から 0.40 へ上げると practical reversal が 1 件、0.10 に下げると 2 件起きる。α は関係自身の直接カバーとその子孫のカバーとのバランスを表す。α が大きいと下から上への伝搬で子孫の証拠が抑えられ、小さいと子孫が未カバーの非葉関係に独立したクレジットがほとんど入らない。どちらの極端も論文が意図する depth の定義に合わない。他の摂動では practical reversal は起きず、テスト範囲内での比較は安定とする (p.10, p.11)。

#### 構築モデル感度（4.7）(p.10, p.11)

- 課題と指標を作るモデルへの感度として、参照グラフ・クエリ・ルーブリックを Kimi K2.6 で再構築した。サンプル 10 ケースで、Claude Opus 5 と、元の評価で Claude に比較的近かった 3 つのネイティブ検索 LLM を比較し、同じ 4 モデルを Kimi 構築ベンチマークと Claude Opus 4.8 構築の元ベンチマーク（対応するルート）で比べた。
- 標準化ギャップ: Gap_m = (1/10) Σ_{i=1..10} (S_{i,C} − S_{i,m}) / σ_i（S_{i,C}、S_{i,m} はケース i での Claude と相手 m の Overall、σ_i はそのケースでの 4 モデルのスコアの母標準偏差）(p.11)。

| モデル | 平均 Overall (%) 元 | 平均 Overall (%) Kimi 構築 | 平均順位 元 | 平均順位 Kimi 構築 | Claude 標準化ギャップ 元 | Claude 標準化ギャップ Kimi 構築 |
|---|---|---|---|---|---|---|
| Claude Opus 5 | 56.84 | 40.20 | 1.2 | 1.8 | - | - |
| Grok 4.5 | 51.25 | 37.63 | 2.5 | 1.9 | +0.869 | +0.336 |
| GPT-5.6 Sol | 46.65 | 34.21 | 3.0 | 2.7 | +1.546 | +0.807 |
| Sonar Reasoning Pro | 44.09 | 25.84 | 3.3 | 3.6 | +1.944 | +1.804 |

（p.10, Table 8。順位は各ケース内で 4 モデル間の順位を計算してケース間で平均。正のギャップは Claude 有利。）

- Kimi 構築でも Claude は最高の平均 Overall を保ち、3 つの相手に対して明確な正の標準化ギャップを示すが、優位は小さくなる。Claude の優位は別のモデルファミリーで構築しても残りうるが、構築モデルの選択が影響する可能性は残る、と論文は述べる (p.11)。なお Kimi 構築では Claude の平均順位は 1.8 で、Grok 4.5 の 1.9 とほぼ並ぶ（Table 8、原表の数値）。

### Ablation・分析

#### 指標設計のアブレーション（C.4）

- 最終指標 F0 は、全 3 次元で τb・ρs の両方とも最高 (p.22, Table 15)。descendant fusion を外すと breadth の τb が 0.696 から 0.643 に、continuity discount を外すと depth の τb が 0.727 から 0.668 に下がる。他の depth アブレーションも一致度を下げる (p.22, p.23)。
  - depth のアブレーション 3 種の τb: 連続性ディスカウント除去（A-D1）0.668、ギャップ越しの子孫クレジット遮断（A-D2）0.653、直接関係寄与の除去（A-D3）0.583（最終 0.727）(p.22, Table 15)。直接寄与 α を 0 にする影響が最も大きい。
- 同点率: 枝カバレッジ B1 と第 1 ホップだけのカバレッジ（A-B1 に当たる）の tie rate は 26.11% と 16.11%、最終指標は 0.56%。最終指標は、これらの粗いカバレッジ方式より大幅に多くのレポート対を区別できる (p.22, p.23, Table 15)。
- フラット vs 構造: 総合ではフラットカバレッジ（τb 0.508）より階層バランス（0.615）、最終指標（0.751）の順に専門家一致が高い (p.9, Table 5)。

#### C.5 カバー済み知識連鎖のテキスト上の編成 (p.23)

- 参照木で連続する知識関係が、レポート内でも一貫して提示されているかを調べるため、サンプル 500 レポートで、連続して Satisfied と判定されたルーブリック群の裏づけ証拠文を Qwen3.8 Flash で特定し、同じ本文セクション（見出し階層から見たレポートの主題的区分）に出ているかを確認した。

| カバー済み連鎖 | 同一セクション率 (%) |
|---|---|
| 1 ホップ: 連続 2 ルーブリック | 87.12 |
| 2 ホップ: 連続 3 ルーブリック | 87.92 |

（p.23, Table 16。同一セクション率は、支える証拠が同じ本文セクションにあるカバー済み連鎖の割合を、レポート間で等しく平均したもの。）

- どちらの連鎖長でも証拠は主に同一セクション内にある。別セクションに証拠がある例を調べると、論理的に連続した連鎖の知識点が本文で連続して現れる必要はなく、説明の段階・分析の次元・歴史的段階ごとにセクションが分かれたり、ある現象を先に紹介して別セクションで起源をたどったりしても、機構・証拠・出典・適用条件が節をまたいだ説明をつないで意味のある進行を保てる、としている (p.23)。

#### D.2 研究過程と軌跡の分析 (p.24, p.25)

- 全 16 構成の最終レポート平均長（同じ 144 ケースの平均）:

| 構成 | 平均語数 |
|---|---|
| **Deep Research Systems** | |
| o3 Deep Research | 5298.0 |
| Perplexity Sonar Deep Research | 8987.4 |
| Qwen Deep Research | 4075.5 |
| **Native Search LLMs** | |
| Claude Opus 5 | 5273.0 |
| Grok 4.5 | 1731.5 |
| GPT-5.6 Sol | 4446.8 |
| Gemini 3.1 Pro Preview | 1523.0 |
| Sonar Reasoning Pro | 3048.6 |
| Qwen3.8 Max | 3090.7 |
| **ローカル研究フレームワーク上のバックボーン** | |
| Qwen3.8 Max | 2301.6 |
| MiniMax M3 | 1995.4 |
| GLM 5.2 | 1599.2 |
| DeepSeek V4 Flash | 1477.3 |
| DeepSeek V4 Pro | 1380.1 |
| Qwen3.7 Plus | 859.0 |
| Gemma 4 31B | 629.9 |

（p.24, Table 17）

- ローカルフレームワークの 7 バックボーンは、統一設定の下で完全な軌跡が得られるため、そこに絞って 144×7=1,008 本の軌跡を分析した。総合・breadth・depth と、6 つのプロセス観測量（最終レポート長、発行した Search 呼び出し数、取得した固有 Wikipedia ページ数、発行した Open 呼び出し数、Gap Unit 発生率、ソース ID が有効な引用マーカー数）を併せて報告する (p.24)。

| バックボーン | overall↑ | breadth↑ | depth↑ | レポート語数 | Search | 取得ページ | Open | Gap Unit (%) | 有効引用 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8 Max | 47.94 | 46.62 | 50.37 | 2,301.6 | 10.19 | 74.31 | 30.01 | 66.67 | 18.50 |
| GLM 5.2 | 45.34 | 44.61 | 47.09 | 1,599.2 | 11.58 | 119.47 | 27.85 | 95.83 | 19.85 |
| MiniMax M3 | 45.34 | 44.34 | 47.55 | 1,995.4 | 11.22 | 67.23 | 27.72 | 97.92 | 17.76 |
| DeepSeek V4 Flash | 42.63 | 41.42 | 45.04 | 1,477.3 | 10.22 | 70.38 | 17.38 | 53.47 | 11.54 |
| DeepSeek V4 Pro | 39.22 | 36.96 | 43.03 | 1,380.1 | 11.08 | 79.29 | 13.95 | 78.47 | 10.11 |
| Qwen3.7 Plus | 36.10 | 35.37 | 37.94 | 859.0 | 9.91 | 63.44 | 24.15 | 52.08 | 12.20 |
| Gemma 4 31B | 32.00 | 30.43 | 34.82 | 629.9 | 10.82 | 55.37 | 9.31 | 88.89 | 7.84 |

（p.25, Table 18。Gap Unit は追加の Research Unit を起動したケースの割合。Figure 7 はこれら 6 観測量のプロファイルを図示するが図中の値は OCR 対象外で、数値は Table 18 が正。）

- 統一設定でもバックボーンは異なる研究過程を示す。Search 呼び出し数は似ている（9.91〜11.58）が、取得ページ数・Open 呼び出し・Research Unit の使用・有効引用・最終レポート長は大きく異なる。Gap Unit の使用はカバレッジ性能との関連が弱く、強い性能は Research Unit の数を増やすことよりも効果的な計画に依存すると示唆される (p.24)。

#### D.3 共通の目標長での感度分析 (p.25, p.26)

- 動機: より包括的なカバレッジはより長い分量を要しうる（ResearchRubrics は冗長性バイアスの可能性を指摘し、LiveResearchBench は十分な出力予算を使う）。同一長を強制すると圧縮と内容選択の制約が加わり評価対象が変わるため、主設定は各システムの設定された研究予算内でレポートを作らせる。長さ制約への感度を見るため、7 ローカルバックボーンを、24 ドメインから 1 ケースずつ選んだ 24 ケースで、研究設定を保ったまま 1,200 語を目標に再実行した (p.25, p.26)。

| バックボーン | 元の Overall (%) | 目標長下の Overall (%) | 元の語数 | 目標長下の語数 |
|---|---|---|---|---|
| Qwen3.8 Max | 49.11 | 43.31 | 2,251.9 | 1,198.4 |
| MiniMax M3 | 45.13 | 41.94 | 1,899.2 | 1,349.7 |
| GLM 5.2 | 45.16 | 44.30 | 1,622.0 | 1,496.4 |
| DeepSeek V4 Flash | 43.20 | 38.19 | 1,448.0 | 1,224.7 |
| DeepSeek V4 Pro | 36.86 | 38.07 | 1,307.8 | 1,239.0 |
| Qwen3.7 Plus | 35.82 | 33.41 | 878.3 | 1,163.4 |
| Gemma 4 31B | 32.09 | 34.01 | 642.7 | 1,035.0 |

（p.26, Table 19。同じ 24 ケースでの平均。目標長 1,200 語。）

- 結果: 共通の長さ目標の下でもカバレッジの差は残り、相対順序には一部変化がある。上位に残る 3 モデルは同じだが順序が変わる。例えば Qwen3.8 Max と DeepSeek V4 Pro は長さが近い（1,198 語 vs 1,239 語）のに Overall が 5.24 ポイント違う（43.31−38.07=5.24 で再計算一致）。長さの遵守度はモデルで異なり、MiniMax と GLM は目標を超えがちで Gemma は届かない傾向があるが、平均レポート長は大幅に近づいたため補助的な評価の比較基盤としては十分としている (p.26)。

#### D.4 検索からレポートへのカバレッジと知識保持 (p.26, p.27)

- 多くのディープリサーチエージェントは、広く検索してから最終レポートに載せる材料を選ぶ多段階ワークフローを取る。書く段階で落ちる知識は、モデル自身の取捨選択の好みを反映しうる。そこで 7 ローカルバックボーンについて 24 ケースで、検索段階（取得した素材に対する breadth・depth）と書く段階（最終レポートに対する同じ評価）を別々に測り、取得知識の保持を見る (p.26)。

| モデル | Breadth（検索→レポート、比率） | Depth（検索→レポート、比率） | Overall（最終） |
|---|---|---|---|
| Qwen3.8 Max | 49.36→44.35 (89.8%) | 54.64→50.16 (91.8%) | 46.73 |
| GLM 5.2 | 55.04→45.65 (82.9%) | 57.80→46.40 (80.3%) | 45.56 |
| MiniMax M3 | 53.46→42.77 (80.0%) | 52.91→45.68 (86.3%) | 43.71 |
| DeepSeek V4 Flash | 49.38→44.39 (89.9%) | 54.75→44.20 (80.7%) | 43.61 |
| DeepSeek V4 Pro | 43.33→34.85 (80.4%) | 47.59→43.99 (92.4%) | 38.54 |
| Qwen3.7 Plus | 52.87→33.75 (63.8%) | 53.65→37.69 (70.2%) | 35.23 |
| Gemma 4 31B | 43.66→30.04 (68.8%) | 42.18→34.18 (81.0%) | 31.53 |

（p.26, Table 20。括弧内は報告対検索の平均スコア比。Overall は最終レポートのスコアで、最終 Overall の降順に並ぶ。）

| モデル | 保持率 All (%) | 1-hop | 2-hop | 3-hop |
|---|---|---|---|---|
| Qwen3.8 Max | 65.6 | 88.1 | 63.0 | 45.8 |
| GLM 5.2 | 52.0 | 84.1 | 49.6 | 30.1 |
| MiniMax M3 | 56.7 | 79.0 | 55.2 | 35.4 |
| DeepSeek V4 Flash | 56.5 | 89.8 | 49.6 | 32.8 |
| DeepSeek V4 Pro | 53.7 | 74.7 | 52.0 | 34.0 |
| Qwen3.7 Plus | 36.4 | 66.3 | 28.8 | 16.0 |
| Gemma 4 31B | 50.7 | 66.5 | 48.4 | 22.9 |

（p.27, Table 21。保持率は、検索段階で完全にカバーされたルーブリックのうち最終レポートに残った割合。）

- 全体では、検索段階で完全にカバーされたルーブリックの 47.0% が最終レポートでは完全にはカバーされなくなり、ホップ距離が増えるほど保持率は下がる。モデル差もある。DeepSeek Pro は breadth より depth の保持が高く（92.4% 対 80.4%）、選んだ連鎖に沿ったより焦点を絞ったカバーを示唆する。Flash は breadth の保持が高く（89.9% 対 depth 80.7%）、話題の幅を保ちつつ深い内容を圧縮する傾向と整合する。Qwen3.8 Max は両次元で高いスコア保持（89.8% / 91.8%）と、取得知識の最大の保持（65.6%）を示し、統合時のカバレッジ保存が強い。検索と報告を分けて評価することで、検索の欠落と、取得済み知識の記述時の脱落を切り分けられる (p.27)。

#### D.5 オープンなディープリサーチの補足評価 (p.27, p.28)

- オープンソースのディープリサーチハーネスとして LangChain Open Deep Research（ODR）を、DeepSeek V4 Flash と Web 検索に Tavily を使って 24 サンプルケースで評価した。元の 16 エージェントの同 24 ケースでのスコアは Table 23。

| 構成 | Overall | Breadth | Depth | 成功した検索クエリ数 | モデル呼び出し記録数† | レポート語数 |
|---|---|---|---|---|---|---|
| LangChain ODR | 57.11 | 51.98 | 63.29 | 133.67 | 693.29 | 7130 |
| Local research framework | 45.43 | 45.49 | 46.48 | 9.88 | 28.04 | 1437 |
| o3 Deep Research | 52.15 | 47.54 | 57.78 | — | — | 5344 |

（p.27, Table 22。ODR とローカルフレームワークはともに DeepSeek V4 Flash を使い、結果と研究活動は同じ 24 ケースの平均。† モデル呼び出し記録は構成ごとに数え方が違い、ODR の応答の約 92% は Web ページ要約に使われる。「—」は内部カウントが取れないことを示す。）

- ODR の Overall と Depth は、ローカル構成より 11.67、16.81 ポイント高く、このサブセットでは o3 Deep Research も上回る（Overall 57.11−45.43=11.68、論文は 11.67 で未丸め差。Depth 63.29−46.48=16.81 で一致）。より大きな探索予算、反復的な監督、証拠統合が寄与しうる。バックボーン単体と並べて完全な研究構成を評価する価値を示すもので、一致した研究予算の下で追加ハーネス・バックボーンを広く評価するのは今後の課題 (p.27)。

| エージェント | Overall | Breadth | Depth |
|---|---|---|---|
| **(1) Deep Research Systems** | | | |
| o3 Deep Research | 52.15 | 47.54 | 57.78 |
| Perplexity Sonar Deep Research | 47.14 | 41.19 | 54.54 |
| Qwen Deep Research | 38.41 | 32.01 | 47.09 |
| **(2) Native Search LLMs** | | | |
| Claude Opus 5 | 58.70 | 54.84 | 63.21 |
| Grok 4.5 | 56.82 | 54.94 | 59.11 |
| GPT-5.6 Sol | 51.14 | 46.04 | 57.77 |
| Gemini 3.1 Pro Preview | 45.90 | 41.54 | 51.85 |
| Sonar Reasoning Pro | 46.44 | 42.20 | 52.40 |
| Qwen3.8 Max | 36.36 | 30.74 | 44.03 |
| **(3) ローカル研究フレームワーク上のバックボーン** | | | |
| Qwen3.8 Max | 49.66 | 48.21 | 52.45 |
| MiniMax M3 | 46.15 | 44.50 | 49.21 |
| GLM 5.2 | 45.32 | 43.01 | 48.52 |
| DeepSeek V4 Flash | 45.43 | 45.49 | 46.48 |
| DeepSeek V4 Pro | 38.62 | 35.28 | 43.86 |
| Qwen3.7 Plus | 35.78 | 33.99 | 38.66 |
| Gemma 4 31B | 33.32 | 31.65 | 36.07 |

（p.28, Table 23。同じ 24 ケースでの全値は %。）

#### 付録 E: ケーススタディ (p.28〜p.38)

3 つの診断ケースで集計スコアを具体的なレポートの振る舞いに結びつける。1 つ目は総合カバレッジが近いのに breadth–depth が交差する例、2 つ目は同じ研究空間で別々の知識連鎖をたどるレポートの例、3 つ目はローカルフレームワークに限り、研究活動が多くてもカバレッジが低い例 (p.28)。

- **E.1 Lew Grade（Case I）**: クエリは、英国のエンターテインメント経営者 Lew Grade が 1970 年代〜1980 年代初頭にテレビから大型の国際映画制作へ移った経緯、成功と高くついた失敗を生んだ直感と資金調達戦略、評判と財務状況への影響、過剰な拡張と事業環境の変化が自社支配の喪失と買収につながった過程、映画・テレビの資金調達と流通の変化との関連、遺産の評価を問う長い依頼文である (p.28)。Perplexity Sonar Deep Research と Grok 4.5 は総合カバレッジが近い（38.83 対 40.31）が、プロファイルは鋭く反転している。Perplexity は主要方向のカバーは狭いが選んだ方向の中で連鎖を遠くまで追う（breadth 27.33、depth 55.19）、Grok 4.5 は逆（breadth 54.48、depth 29.82）。Figure 8 のバーは breadth 27.3% / depth 55.2%（Perplexity）と 54.5% / 29.8%（Grok 4.5）で、灰色の放射線は 10 の共有研究方向、色付きの線の太さ・不透明度が枝の breadth、長さが枝の depth を表す (p.28, p.29, Figure 8)。スカラーのレポート評価の一般的な限界、すなわち集計成績が同じでも研究行動が同じとは限らないことを示す例とされる (p.28)。
- **E.2 Temperance movement（Case II）**: クエリは、禁酒運動を飲酒への反対運動にとどまらない広い歴史現象として捉える依頼。最初の社会での過度な飲酒への警戒と新しい医学的・道徳的論拠が組織的改革の土台をつくった過程、宗教的伝統がどう競合する版を形づくったか、英米以外の植民地・移民社会への伝播と女性参政権・反植民地独立闘争・宗教的復興との結びつき、異なる場所で意味が変わった理由と緊張を、組織や人物の列挙に頼らずに説明することを求める (p.29)。o3 Deep Research と GPT-5.6 Sol の breadth は 32.11 と 34.64、depth は 48.26 と 50.43、総合は 39.37 と 41.79。集計は近いが、同じ 10 方向でのブランチ別プロファイルは大きく違う（Figure 9 の画像値: o3 DR は O 39.4・B 32.1・D 48.3、GPT-5.6 Sol は O 41.8・B 34.6・D 50.4）(p.29, p.30, Figure 9)。ブランチ単位の分析で、知識連鎖に沿った進み方の違いが見える。
- **E.3 Horn & Hardart S03（Case III）**: クエリは、オートマット（自動販売式食堂）チェーン Horn & Hardart の文化史。ラジオ初期の放送エンターテインメントのスポンサーによる公的存在感づくりと、出演者の輩出・ブランドへの影響、作家・作曲家・映画・舞台がその食堂を参照・再現し続けた理由と階級・都市生活・ノスタルジーの象徴性、興亡と都市の外食・娯楽・嗜好の変化との関係を、単なる年表でなく解釈的な遺産の記述として求める (p.30)。同じ凍結コーパス・ツール・ワークフロー・行動予算の下で GLM 5.2 は Search と Open の呼び出し、取得ページ、トークンが多く、一部の労力は共有ソースの再訪と文脈的議論の拡張に使われ、レポートも長いのに、DeepSeek V4 Flash の方が breadth・depth・総合が高い。研究活動量やレポート長が多くても知識カバレッジが高いとは限らず、効果的な計画と証拠選択が重要 (p.30)。

| エージェント | Search | Open | Pages | Tokens (k) | Words | breadth (%) | depth (%) | overall coverage (%) |
|---|---|---|---|---|---|---|---|---|
| GLM 5.2 | 12 | 34 | 112 | 302.9 | 2,214 | 26.40 | 32.28 | 29.19 |
| DeepSeek V4 Flash | 9 | 28 | 43 | 150.4 | 1,372 | 45.42 | 45.65 | 45.54 |

（p.30, Table 24。Pages はその研究中に返された固有の Wikipedia ページ数。）

- **E.4 展示例（Roguelike、o3 Deep Research）** (p.30〜p.39): ルート「Roguelike」のクエリは、ローグライクジャンルの起源（1970 年代末〜1980 年代初頭に何に触発されたか、テキストのみの機械・文字ベース画面などのハードウェア・表示制約がどう形を決めたか、テーブルトップ RPG の伝統がダンジョン探索と物語構造にどう影響したか、初期作品の鍵となる人物、PC プラットフォームと配布方法が届くゲームをどう左右したか、技術制約・文化的影響・設計選択が相互作用してジャンルの核を作り、計算機が変わっても特徴が残る理由）を問う。o3 Deep Research が生成した日付 2026-07-21 のレポートと、対応するローカル部分木から選んだ代表ルーブリック（Figure 10 に関係木、Table 25 にルーブリック本文と充足状況）を示し、証拠のハイライト付きで分析する。レポートは、D&D と PLATO 上の初期ダンジョンゲーム（pedit5、dnd）・Colossal Cave Adventure、テキスト専用端末と curses による ASCII 表示、手続き生成とパーマデス、Rogue の開発者（Michael Toy、Glenn Wichman、Ken Arnold）と BSD 同梱による普及、Beneath Apple Manor（1978）・Hack（Jay Fenlason、Andries Brouwer）・Moria（Robert Koeneke）などの並行的な進化、ジャンルの核となるアイデンティティと遺産、という節立てで書かれている（レポート全文と参考文献リストは未収録、後述）。

| ID | 関係とルーブリック本文（要旨） | 満たした |
|---|---|---|
| R1 | Roguelike→Rogue: 1980 年のゲーム Rogue がローグライクジャンルの先駆けでありその名の由来であると述べる | ✓ |
| R2 | Rogue→Permadeath: Rogue はパーマデスを実装し、体力を全て失ったキャラクターは死ぬ | ✓ |
| R3 | Permadeath→Save scumming: セーブファイルのバックアップと復元でパーマデスを回避でき、これは「save scumming」と呼ばれチートとみなされる | ✓ |
| R4 | Permadeath→Tabletop games: パーマデスはビデオゲームだけでなくテーブルトップゲームでも使われるメカニクスである | ✓ |
| R5 | Rogue→Hack: Rogue が Hack の開発を触発した | ✓ |
| R6 | Hack→Porting: Hack は他プラットフォームへ移植され、後の移植には ASCII 文字でなくグラフィカルなタイルを使うものもあった | ✗ |
| R7 | Rogue→Berkeley Software Distribution: Rogue は BSD への収録も一因で人気が出た | ✓ |
| R8 | Rogue→Ken Arnold: Ken Arnold が Rogue に後から貢献した | ✓ |
| R9 | Ken Arnold→Curses: Ken Arnold が最初の curses ライブラリを書き、BSD UNIX とともに公開され Rogue などのゲームに使われた | ✓ |
| R10 | Roguelike→Beneath Apple Manor: ローグライクジャンルの歴史の文脈で Beneath Apple Manor は Rogue より前である | ✓ |
| R11 | Beneath Apple Manor→Procedural generation: Beneath Apple Manor は手続き生成を使った最初期のビデオゲームの 1 つである | ✓ |
| R12 | Procedural generation→Random seed: 手続き生成は事前定義のシード値（マップシード）で非常に大きなゲーム世界を生成した | ✗ |

（p.31, Table 25。各ルーブリックの原文は "The report explicitly states or clearly paraphrases that ..." の形式。R1〜R12 の充足は 12 件中 10 件が満たす、R6・R12 が満たさない。）

- 分析 (p.39): **深さと連続性** — R1→R2→R3 と R1→R2→R4 に沿って、レポートは Rogue がジャンルの先駆けであり名の由来であること（R1）、パーマデスのメカニクス（R2）、実際の強制方法（R3: セーブファイルのコピーによる回避と作者によるセーブ削除での強制）、テーブルトップ RPG との結びつき（R4）まで展開する。経路上の中間関係が全てカバーされ、R2〜R4 は同じ段落内の別々の裏づけ文で満たされる。**セクションをまたぐ論理的一貫性** — R1→R5 では、R1 は Rogue の開発と普及を述べる節で、R5 は初期ローグライクの変種と開発者を述べる次の節（Hack の作者が Rogue を記憶から再現しようとした話）で満たされ、節をまたいでも推論の連続性が保たれる。R10 と R11 も別々の節の補完的な情報（Beneath Apple Manor が Rogue より前であること、手続き生成の早期利用）をつなぐ。**親がカバーされていても残る情報量のある欠落** — R6 は Hack の複数プラットフォーム移植とグラフィカルタイルの使用を問い、クエリの表示制約・プラットフォーム変化への関心に直接応えるが、レポートの Beneath Apple Manor のタイル記述では Hack 固有の要件を満たさない。R12 は大規模世界のための事前定義シードを問い、ランダム化されたダンジョンの説明だけでは機構の説明にならない。R12 はメモリ制約設計の議論に対する任意の技術的拡張で、このレポートでは満たされないが、報告の具体性と完全性を区別するのに役立つ。

### 制約・限界・失敗ケース

論文は独立した Limitations 節を持たない（本文は 5 Conclusion で終わる）。以下は本文・付録中で自ら述べている留意点を拾ったもの。

- **知識源は英語 Wikipedia のリンク構造に限られる**: 参照木は Wikipedia のリンクと周辺テキストから作る。ルーブリックは Wikipedia の要約・アンカー文・段落だけで生成し、外部知識は使わない (p.4, p.5)。Wikipedia に載っていない知識や、記事間リンクが張られていない関係は評価単位にならない（これは設計から導かれる範囲の記述であり、論文が限界として列挙しているわけではない。推測）。
- **構築モデルへの依存**: 参照木・サブグラフ・クエリ・ルーブリックの全てを Claude Opus 4.8 が作る。構築モデルを Kimi K2.6 に替えた 10 ケースの検証では、Claude の優位は残るが縮み、構築モデルの選択が影響する可能性は否定されていない (p.10, p.11)。同系列モデルによる構築と評価対象 Claude Opus 5 が同じ系列である点への論文自身の直接的言及はこの検証以外にない（推測として留意）。
- **判定器の限界**: 判定器は Gemini 2.5 Pro。人手との二値 Macro-F1 は 0.893、三値では 0.806 に下がる。部分達成（Partially Satisfied）は指標計算で未カバー（0）に落とされる (p.5, p.9)。
- **ドメイン横断**: 144 クエリのうち 3 件はドメイン整合が Medium で、部分木サンプリングの性質上、ドメイン横断が起きる (p.8)。クエリ漏洩は 8 件（0.108%）で、24 ケースのサンプル検査に基づく (p.9)。
- **比較の厳密さ**: 16 構成は評価時期が異なる（Deep Research システムは 7 月、他は 8 月）(p.41, Table 27)。構成ごとにレポート長・ツール・予算が異なり、レポート長は構成間で大きく違う（629.9〜8987.4 語）(p.24, Table 17)。主設定は共通の長さに揃えず、D.3 の補足でのみ 1,200 語目標を検証した（24 ケース・7 ローカルバックボーン）(p.25, p.26)。ローカルフレームワークはスコアを上げるためでなく共通検索サービスとして用意され、予算が限られるため、バックボーンの絶対的な最適性能を示すものではない (p.6, p.8)。
- **今後の課題として明記されたもの**: 一致した研究予算の下で追加のハーネスとバックボーンを広く評価すること (p.27)。
- **カバレッジ以外の品質は測らない**: 事実性・引用の質・文章の質は DRBench Pro の主目的ではない。事実性チェックは省かれた知識を罰せない、というのが論文の動機であり、本ベンチマークは逆に誤りを罰しない（論文本文は、カバレッジと事実性が補完的な問いだと述べる）(p.3)。判定プロンプトは、事実が矛盾する場合は 0 とする (p.47) が、それ以外の事実誤りの検出は設計に含まれない。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Overall Coverage（最高） | 57.04% | Claude Opus 5（ネイティブ検索）・144 ケース | (p.7, Table 2) |
| Breadth / Depth（最高） | 53.09% / 61.91% | Claude Opus 5 | (p.7, Table 2) |
| Overall Coverage（2 位） | 50.98% | Grok 4.5（breadth 49.06%、depth 53.69%） | (p.7, Table 2) |
| Overall Coverage | 49.45% | o3 Deep Research（breadth 45.77%、depth 54.32%） | (p.7, Table 2) |
| ローカルフレームワークの最高 | 47.94% | Qwen3.8 Max（breadth 46.62%、depth 50.37%） | (p.7, Table 2) |
| Qwen3.8 Max ネイティブ検索 | 36.53% | breadth 31.08%、depth 44.09% | (p.7, Table 2) |
| Qwen3.8 Max の構成差 | breadth +15.54 pt、depth +6.28 pt | ローカル対ネイティブ検索 | (p.7) |
| GLM 5.2 / MiniMax M3 | 45.34% / 45.34% | ローカルフレームワーク | (p.7, Table 2) |
| DeepSeek V4 Flash / Pro | 42.63% / 39.22% | ローカルフレームワーク | (p.7, Table 2) |
| Qwen3.7 Plus / Gemma 4 31B | 36.10% / 32.00% | ローカルフレームワーク | (p.7, Table 2) |
| ベンチマーク規模 | 144 ケース・24 ドメイン・44,102 ルーブリック | 48 ルート × 3 ケース | (p.15, Table 9) |
| 部分木の平均エッジ数 | 306.3 | 範囲 236〜310 | (p.15, Table 9) |
| 専門家との一致（総合） | τb 0.751、ρs 0.833 | 72 レポート・12 ケース | (p.9, Table 5) |
| 人手と判定器の一致 | 二値 Macro-F1 0.893 | Gemini 2.5 Pro・3,695 判定 | (p.9, Table 6) |
| 評価者間一致 | Cohen の κ=0.841 | 3,695 件・裁定前 | (p.42) |
| ランキング安定性 | Spearman 0.997 以上（breadth）、0.976 以上（depth） | α, η, ρ, β を摂動 | (p.10) |
| クエリ漏洩率 | 8 / 7,385（0.108%）、第 1 ホップはゼロ | 24 ケース | (p.9, Table 4) |
| 知識保持率（全体） | 65.6%（Qwen3.8 Max が最高）・全体 47.0% が脱落 | 7 ローカルバックボーン・24 ケース | (p.27, Table 21) |
| ODR（DeepSeek V4 Flash） | Overall 57.11% | 24 ケース・ローカルは 45.43% | (p.27, Table 22) |
| 規模選定 | k=2 で MAE 0.768、96.7% が ±2pp 以内 | 720 ケースとの比較 | (p.18, Table 12) |
| 報告生成コスト（全 16 エージェント） | USD 1,069.27 | 144 ケース | (p.42, Table 29) |
| 判定コスト | USD 629.11（レポートあたり 0.2731） | 2,304 評価・Gemini 2.5 Pro | (p.42) |
| 構築コスト | USD 1,610.61（ルートあたり 33.5544） | 48 ルート・Claude Opus 4.8 | (p.41, Table 28) |

## 未収録数値と理由

- 参考文献（p.11〜p.14）の年号・ページ番号・arXiv 番号: 研究内容でないため。
- 付録 E.4 の o3 Deep Research 生成レポート全文（p.32〜p.39）の本文・引用記号・参考文献リスト（31 件の出典 URL ドメイン名）、およびそこに現れる歴史的事実の数値（1974 年・1977 年・1978 年・80×24 文字など）: 評価対象システムのサンプル出力であり、論文の主張・手法・結果ではなく、Rogue の歴史の記述である。要旨と R1〜R12 の対応は主結果の節に記載した。
- 付録 J のプロンプト全文の雛形変数（`{root_title}` など）や、J.1.1〜J.1.5・J.2 の細かな言い回し: 要点を手法の節に paraphrase で収録。プロンプトの文言そのものは再掲しない（引用でなく paraphrase の方針）。
- Figure 1(a)、Figure 2、Figure 3 のグラフ・Figure 7 の 6 パネル・Figure 8 と Figure 9 のレイ図・Figure 10・Figure 11・Figure 12 の図中の座標やピクセル値: 数値が読み取れる範囲（Figure 1(b)・Figure 3・Figure 8・Figure 9 のラベル値）は収録済み。Figure 7 の棒の値は OCR 対象外だが同じ数値が Table 18 にあるため省略。Figure 8 / 9 のレイの長さの目盛り（0〜0.7、0.2〜1.0）は図の凡例であり省略。
- 論文冒頭の所属ロゴ・年号 1897（浙江大学ロゴのテキスト）(p.1): 研究内容でない。

## What it changes in the wiki

- 新規 source ページとして [[wiki/sources/drbench-pro-a-knowledge-centric-benchmark-for-professional-deep-research-agents]] を追加し、ディープリサーチ評価の構造化カバレッジ指標（breadth / depth / 幾何平均）の一次情報とする。
- concepts の更新候補: ディープリサーチ評価（deep research benchmark）、ルーブリックベース評価（rubric-based evaluation / LLM-as-a-judge）、Wikipedia 由来の知識グラフ・木からのベンチマーク自動構築、検索から統合への知識保持（retrieval-to-report retention）。既存ページがあるかは未確認で、マネージャー側で照合する。
- entities の更新候補: Qwen3.8 Max（同名モデルでネイティブ検索とローカルフレームワークの差が大きい）、GLM 5.2、MiniMax M3、DeepSeek V4 Flash / Pro、Qwen3.7 Plus、Gemma 4 31B（ローカルフレームワーク上の相対位置）、Claude Opus 5、Grok 4.5、o3 Deep Research。
- 既存の LLM ベンチマークカタログ [[wiki/catalog/llm-benchmarks-catalog]] に、ディープリサーチ系ベンチマークとして追記する候補。種別は「ディープリサーチ／レポート生成のカバレッジ評価」。
- 示唆: 同一モデルでも検索・研究ワークフロー（ネイティブ検索かローカルフレームワークか）で breadth と depth の形が大きく変わる、検索予算・レポート長を増やしても知識カバレッジが上がるとは限らない、取得した知識の約半分は統合段階で落ちる、という 3 点が評価・エージェント設計の両面で参照できる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- 関連して言及された評価ベンチマーク: DeepResearch Bench、DeepResearch Bench II、ResearchRubrics、Wiki Live Challenge、DeepResearchEval、Super Research、From Simple QA to Deep Research、HiEviDR、DR-Arena、LiveResearchBench（いずれも Table 1・Table 13 で比較）。

> Full text: [[raw/papers/DRBench_Pro_A_Knowledge_Centric_Benchmark_for_Professional_Deep_Research_Agents]]
