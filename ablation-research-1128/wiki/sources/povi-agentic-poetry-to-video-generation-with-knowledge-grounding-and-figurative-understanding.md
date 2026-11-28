---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/PoVi_Agentic_Poetry_to_Video_Generation_with_Knowledge_Grounding_and_Figurative_Understanding.pdf
sidecar: raw/papers/PoVi_Agentic_Poetry_to_Video_Generation_with_Knowledge_Grounding_and_Figurative_Understanding.md
tags: [paper, video-generation, agentic, poetry, benchmark, multi-agent]
confidence: high
---

# PoVi: Agentic Poetry-to-Video Generation with Knowledge Grounding and Figurative Understanding

## Citation

- **タイトル**: PoVi: Agentic Poetry-to-Video Generation with Knowledge Grounding and Figurative Understanding
- **著者**: Yuxia Zhu*, Shiying Zhang*, Lingzhuang Sun* ほか（Song Yang, Siheng Wu, Xinglong Xu, Sizhe Qiu, Hao Liang, Cheng Tan†, Asher Qin†, Wentao Zhang†）。所属は北京大学・中国科学院大学・同済大学・Tencent（*は同等貢献、†は責任著者）(p.1)
- **発表**: 2026-11 / venue 記載なし（本文からは確認できなかった）
- **arXiv**: 2611.34690
- **URL**: https://arxiv.org/abs/2611.34690 （コード: https://github.com/OpenRaiser/PoVi、Web: https://openraiser.github.io/PoVi (p.1)）
- **OCR・直読の記録**: GLM-OCR のレイアウトモード（[[wiki/concepts/vllm|vLLM]]）で取得。(p.7) の Figure 5 の数値（3 s / 2 s / 5 s、12 s、×1.2、3.6 s / 2.4 s / 6.0 s）をページ画像と pdftotext で照合し、OCR にはこれらが無かったため補完した。Table 2 は OCR で single call / ours が結合セルになっていたため、pdftotext の行順で分離して転記した（p.8）。Table 2〜5・7〜10・12 の数値は pdftotext と全行一致を確認済み。

## Summary

古典中国詩（唐詩・宋詞）の「詩 → 解説付き動画」生成を、背景知識の復元（knowledge grounding）と比喩理解（figurative understanding）を要する grounded multimodal generation として定式化し、120 作品のベンチマーク PoVi-Bench（唐詩 60・宋詞 60、各形式で易/中/難が 20 ずつ）(p.4, Table 1) と、エビデンス制約付きのマルチエージェント枠組み PoVi を提案する (p.2)。PoVi は「意味ディレクターグラフ」を作って検証し、5 つの役割特化ステージで背景物語・ナレーション・精読・キャラクター資産・ショット計画に展開し、TTS の実測音声長を時計にして動画を組み立てる (p.5-7)。3 つの planning backbone（Gemini-3.5-Flash / DeepSeek-V4-Flash / Seed-2.0-Lite）すべてで single-call を上回り、ナレーション 8 指標の平均差は +0.11 / +0.12 / +0.18 (p.8)。4 つの動画生成器でも改善または同等で、平均差が最大なのは Wan2.2-VACE の +0.11 (p.8)。参照画像（キャラクター肖像）を外すと R4（同一人物性）が崩れ、Wan2.2-VACE で 0.900 → 0.000、4 生成器すべてで 0.000 になる (p.9, Table 3)。ただし DeepSeek-V4-Flash では D2 が 0.825 → 0.569 に悪化し (p.8, Table 2)、ArcReel は比喩の命名（S2 1.000・S3 0.980）で PoVi（0.940・0.920）を上回る (p.10, Table 5)。コストは 1 詩あたり 8 回のモデル呼び出し（修復前）で、baseline の 1 回より重い (p.11)。

## Key claims

### 何が新しいか（核心）

- 詩は「画面に何を出すか」の仕様ではなく、登場人物・場面・因果・歴史背景・比喩の指示対象が暗黙のまま圧縮された表現である。そのため動画生成器を強くしても、意図された意味が明示されていなければ誤りは直らない、というのが論文の前提 (p.2)。
- 既存の agentic 映像制作（ストーリー/脚本/絵コンテ/ショット計画）は「内容は既に十分指定されている」ことを仮定している。PoVi はその前段に「意味の再構成」ステージを明示的に挿入する点が差分 (p.3)。
- 評価面では、意味の把握（semantic grounding）、談話の一貫性（discourse coherence）、映像化（audiovisual realization）の 3 軸 17 指標を、評価前に凍結した gold 注釈に対して個別に採点する (p.4)。比喩を「ナレーションでは説明するが映像ではリテラルな像しか出さない」システムを検出できる設計 (p.11)。
- 主張の信頼度を「エビデンスの権威」で縛る仕組み（Evidence-Bounded）: モデルが記憶から出した主張は DOCUMENTED / CONSENSUS に格上げできない (p.5, Figure 4)。

### 手法

全体は次の 3 段分解 (p.5, Eq.1)。

x →(Π) G →(Φ) π →(Ψ) y

- 入力 x = (L, m, B): L は詩行の順序列、m は題・作者・王朝・形式などのメタデータ、B は推論時に使える任意の外部参考資料（B=∅ を許す）(p.3)。出力 y = (V, A, T) は映像トラック V・ナレーショントラック A（と時刻整列トランスクリプト）(p.3-4)。評価は出力（ナレーション文・動画・音声と時刻整列トランスクリプト）だけを見るので、単発系とエージェント系を同じ形式で比べられる (p.4)。
- Π（計画）: セマンティックディレクターグラフ G を作る。Φ（実現）: G を文章とショットの計画 π に変換。Ψ（組立）: メディア資産を生成し、決定的な時間制約の下で最終動画 y を組み立てる (p.5)。

**Evidence-Bounded Planning（5.2）**

- エビデンス集合 E: 詩とメタデータが medium 権威、B 内の学術的参考資料が high 権威、モデルが記憶から呼び出した背景知識が low 権威。B が無い場合、記憶由来の伝記・歴史・解釈の主張はモデルが記録して凍結し、下流で引用される (p.5)。
- グラフ G = (N, C, M, V) (Eq.2): N は文脈上の事実・出来事、C ⊆ N×N は因果関係、M は比喩の写像、V は全体の視覚制約。N∪C∪M の各要素 u は E の部分集合 cite(u) を根拠に持ち、主張ステータス σ(u) ∈ {PLAUSIBLE, CONTESTED, DOCUMENTED, CONSENSUS} が付く (p.5)。
- 許容性: planner 出力は構造・参照・エビデンスの 3 種の検査を通った場合だけ受理される。a*(u) = max_{e∈cite(u)} a(e) として、σ(u)=DOCUMENTED ⇒ a*(u) ≥ MED、σ(u)=CONSENSUS ⇒ a*(u) = HIGH (Eq.3)。引用は E に含まれるものに限るので planner は出典を捏造できない。記憶のみを根拠とする主張は PLAUSIBLE か CONTESTED に留まる (p.5)。Figure 4 では PLAUSIBLE / CONTESTED が LOW のみで許される状態として描かれる (p.7, Figure 4)。
- Directed repair (Eq.4): 再サンプリングではなく G^(k+1) = Π(x, G^(k), E(G^(k)))（k < K）で、モデル自身の却下出力と具体的な違反内容を渡して直させ、3 検査をすべて通った最初のグラフを受理する (p.6)。

**Role-Separated Realization（5.3）**

- 5 つの役割特化エージェントが、それぞれ専用の指示・出力スキーマ・グラフの制限ビュー ρ_i(G) を持ち、検証済みの中間成果物だけを介して連携する (p.6)。
  - s = φ1(ρ1(G)): 背景物語（background story）
  - τ = φ2(s, ρ2(G)): ナレーション分割（視覚的に伝えるべき出来事も特定）
  - r = φ3(s, ρ3(G)): 詩の行ごとの精読（line-by-line reading）
- ナレーション枝と精読枝は固定の順序でプログラム的に統合する: π0 = MERGE(τ, r)。続いて A = φ4(π0, ρ4(G))（繰り返し登場する人物の外見）、π = φ5(π0, A, ρ5(G))（ショット記述。ナレーション区間ごとにグループ化）(p.6-7, Eq.5-6)。

**Audio-Clocked Assembly（5.4）**

- 計測した音声長を動画組立の時間基準にする (p.7, Figure 5)。φ2 が出す暫定の区間長は TTS 後に話速のばらつきを吸収するため再スケールする (p.7)。
- 編集グループ g のナレーション文を連結して 1 本の音声にし、実測長 T_g^raw = dur(TTS(concat text(s))) を得る (p.7, Eq.7)。ショット h の暫定長 t̂_{g,h} を、t_{g,h} = T_g · t̂_{g,h} / Σ_{h'} t̂_{g,h'}、Σ_h t_{g,h} = T_g に再配分する (p.7, Eq.8)。T_g は、視覚側の容量に収めるために限定的な話速調整が要る場合を除き T_g^raw に等しい (p.8)。
- Figure 5 の数値例: 暫定ショット計画 3 s + 2 s + 5 s（Σ t̂ = 10 s）、実測音声 T_g = 12 s、倍率 12/10 = ×1.2、再配分後 3.6 s + 2.4 s + 6.0 s（Σ t = 12 s = T_g）(p.7, Figure 5)。
- 各ショットは、t_{g,h} を覆う最短のサポート済み生成長を要求し、得られたクリップを目標に合わせてトリムまたは緩く減速する。編集グループが依然として実現不能なら限定的な話速加速を適用し、それでも無理ならグループをより細かい単位に分解する (p.8)。

**検証と修復（Appendix C）**

- 生成された全中間成果物は、次段へ渡す前にプログラムで検証される (p.16)。
- グラフ検証は 3 水準 (p.16): Schema（型・必須項目・予期しないプロパティの不在。$schema / $id / title / type などの JSON Schema メタフィールドがインスタンスにコピーされていたら却下）、Rules（識別子の書式、全相互参照が宣言済みノードに解決、全詩行が少なくとも 1 ノードに覆われる、因果リンクは宣言済み文脈ノードのみ、因果グラフは非巡回）、Grounding（DOCUMENTED は medium/high 権威の出典が 1 つ以上必要・記憶由来は不可、CONSENSUS は high 権威の出典が必要・記憶由来は不可、全引用は宣言済みの evidence identifier に解決。graph 生成・修復中に新しい evidence identifier を導入できない）(p.16-17)。
- Locked fields: スキーマ版、文書 ID、詩本文と行 ID、タスクプロファイル、与えられたエビデンス源、最小の詩カード長は planner 呼び出し前に固定され、生成後に復元される。planner に権限の無いフィールド（背景物語の散文、教授用スクリプト、キャラクター資産、ショット記述）は正規化で除去される (p.17)。
- 下流の決定的検査 (p.17): 引用された詩文は原文と 1 文字ずつ一致、1 ナレーション区間は視覚イベント 2〜5 個（最小 ⌈秒数/8⌉ 個）、ナレーションが自身の制作過程に言及してはならない、モデルが提案した暫定区間長は文字数ベースの推定に置換して [3, 45] 秒にクランプ（最終タイムラインは合成音声の実測長で決まる）。
- Retry budget: critic モデルは無く、却下はプログラムが決め、不正出力を出した同じステージに修復させる。修復予算を使い切ったら劣化出力へのフォールバックはせず失敗扱い。報告実験では修復予算を使い切った run は無かった (p.17)。

**プロンプトテンプレート（Appendix E）**

各ステージのシステムメッセージと指示がそのまま掲載されている (p.21-23)。要点だけ記す。
- Π（Knowledge Planner）: 支持されたエビデンスと不確かなモデル知識を区別し、未支持の事実を導入しない。記憶由来の主張は検証されていないものとして明示し、documented fact や scholarly consensus に格上げしない。詩中の像や動作だけから執筆場面・作者の意図・伝記上の出来事を推定しない。論争中の解釈は不確かさを保つ。最終的な背景物語・ナレーション・キャラクター資産・ショット記述・動画プロンプトは書かない (p.21)。
- φ1（背景物語）: Director Graph の関連文脈とエビデンスだけから 1 本の連続した物語を書く。対話・動機・内的独白・根拠の無い感覚描写を創作しない。執筆状況が不明なら、詩自体から作者の身体的存在を再構成しない。最後に物語と詩を橋渡しするが単一の確定解釈は主張しない (p.21)。
- φ2（ナレーション分割）: 固定された背景物語を、事実・解釈の境界を保ったまま話し言葉の区間に変換。各区間に必要な視覚イベント（何が起きるべきかであり、カメラの撮り方ではない）と暫定の長さを付ける。カメラ動作・構図・動画モデル向け指示は指定しない (p.21-22)。
- φ3（精読）: 詩を原文の順序で説明し、語・物・動作・統語・イメージ・典故・構造上の転換・比喩関係を扱う。比喩は source domain・target の解釈・両者を結ぶ関係を、エビデンスが許す範囲で明示する。支持された解釈と plausible / disputed な解釈を区別する (p.22)。
- φ4（キャラクター資産）: 複数の視覚単位に跨って現れる人物だけを対象に、合成の参照画像仕様と安定した外見アンカーを作る。史実の肖像の再構成を主張せず、外見が不明なら合成デザインを使う。現代の著名人を想起させる外見は避ける (p.22-23)。
- φ5（視覚演出）: ロックされたナレーションと出来事構造をショット単位の記述に変換する。各ショットは自己完結した生成記述（場面・人物・場所・動作・終了状態）にし、キャラクター資産を使い、視覚制約（歴史的設定・禁止される実現）を守り、編集グループにまとめ、暫定の長さを付ける。字幕・読める現代文字・ロゴ・透かし・時代錯誤の物体は加えない (p.23)。
- 評価用の gold 注釈はどの生成ステージにも公開されない (p.21)。

### 実験設定

| 項目 | 内容 |
|---|---|
| 評価対象 | PoVi-Bench 全 120 作品、B = ∅（外部資料なし）。gold 注釈は評価のみに使用 (p.8) |
| 比較（planning backbone） | Gemini-3.5-Flash / DeepSeek-V4-Flash / Seed-2.0-Lite。それぞれ同一 backbone・同一動画生成器・同一音声合成器の single-call baseline と比較 (p.8) |
| 動画生成器 | Gemini planner と組み合わせて [[wiki/entities/minimax-h3|MiniMax-H3]] / Wan2.2-VACE / Veo-3.1 / Seedance-2.0 (p.8) |
| 主表の評価者 | 人手評価（human ratings）。Gemini-3.5-Flash による自動評価を補助に併用 (p.8, p.4) |
| エージェント基盤との比較 | ArcReel（ArcReel）と Lumenx（Alibaba）を DeepSeek-V4-Flash backbone で比較 (p.9-10, Table 5) |
| 計算資源・学習設定 | 論文に記載なし（学習は行わず、既存モデルの推論のみ。GPU 種別・時間・パラメータ数・トークン数は本文・付録から確認できなかった） |
| 呼び出し回数 | 修復なしで 1 詩あたり 8 回（baseline は 1 回）(p.11, p.18, Table 12) |

PoVi-Bench の構成 (p.4, Table 1):

| Literary form | Easy | Medium | Challenging | Total |
|---|---|---|---|---|
| Tang poetry | 20 | 20 | 20 | 60 |
| Song ci | 20 | 20 | 20 | 60 |
| Total | 40 | 40 | 40 | 120 |

- 中央値の長さは Easy 35 字、Medium 56 字、Challenging 136 字 (p.4)。難易度は言語的な読みやすさ・典故の密度・構造の複雑さ・解釈の曖昧さも反映する (p.4)。
- gold 注釈: 全 120 作品に凍結した gold レコードが 5 つのフィールド群で付く (p.4)。required information（忠実な説明が伝えるべき事実・説明。各項目に重要度の重み）、metaphor_maps（source/target ドメインと各比喩表現を許す bridge）、evidence_claims（各読みに許容される本文・史実・学術的根拠）、key_events（順序付きの背景出来事。物語・時間の採点に使用）、visual_requirements（動画が実現すべき視覚内容と禁止される実現）。各 metaphor map には解釈ステータス CONSENSUS / REASONABLE / DISPUTED / UNKNOWN も付き、論争中の読みを事実として提示していないかを検査できる (p.4)。
- 採点プロトコル: gold は評価前に凍結。1 回の judge リクエストが 1 つの原子的指標を採点する。動画系指標はスライディング時間窓で証拠を集め、各 gold 項目は関連する全証拠を使って 1 回だけ判定する (p.4)。coverage・correctness 指標は [0,1]、quality 指標は 1-5 ルーブリックを正規化 (p.4)。
- Judge メタ評価: 主結果は人手評価。全出力を Gemini-3.5-Flash でも同じ指標・同じ凍結注釈で採点し、全 120 作品で人手との一致度を測る (p.4)。

17 指標の定義 (p.14, Table 6):

| ID | 指標 | Scale | 問い | Gold field |
|---|---|---|---|---|
| S1 | Information Coverage | [0,1] | 忠実な説明が伝えるべき情報が実際に伝わっているか | required_info |
| S2 | Metaphor Source | [0,1] | 喩えの媒体（vehicle）となる像が明示されているか | metaphor_maps |
| S3 | Metaphor Target | [0,1] | 過度の一般化なしに抽象的な指示対象が述べられているか | metaphor_maps |
| S4 | Mapping Bridge | [0,1] | source が target を許す理由が説明されているか | metaphor_maps |
| S5 | Metaphor Contextual Support | [0,1] | 比喩的な読みが自由連想ではなく本文・文脈・伝統に支えられているか | metaphor_maps |
| S6 | Interpretive Calibration | [0,1] | 認識的な態度が読みの注釈ステータスと合っているか | status |
| D1 | Narrative Structure | 1-5 | 出来事の順序・状態変化・因果・場面転換が正しいか | key_events |
| D2 | Prelude-Explication Linkage | 1-5 | 背景が具体的に劇化され、行ごとの解説へ繋がっているか | key_events |
| D3 | Modality Complementarity | 1-5 | 映像がナレーションの重複でなく情報を加えているか | — |
| D4 | Audiovisual Pacing | 1-5 | ショット長・遷移頻度・情報密度が各フェーズで一貫しているか | — |
| R1 | Visual Requirement Coverage | [0,1] | 必要な視覚要素が少しでも現れているか | visual_req |
| R2 | Visual Semantic Correctness | [0,1] | 映っているものが同一性・時代・空間・動作・結果で正しいか | visual_req |
| R3 | Static Visual Quality | 1-5 | 鮮鋭さ・露出・色・質感・被写体の判読性 | — |
| R4 | Character Identity Continuity | [0,1] | 同じ物語上の人物がショットを跨いで同じ人物か | — |
| R5 | Visual Metaphor Realization | 1-5 | source・bridge・target が視覚的に実現されているか | metaphor_maps |
| R6 | Cross-modal Correspondence | [0,1] | 同時刻のナレーションと映像が同じ内容を指すか | — |
| R7 | Narration-Event Synchrony | [0,1] | 各重要イベントがナレーションされる時刻に現れるか | key_events |

集約規則（Appendix A.2, p.14-15）:

- S1 = Σ_i w_i c_i / Σ_i w_i、c_i ∈ {1, 0.5, 0}（完全 / 部分 / 欠落）。w_i は gold 項目 i の重要度の重み。R1 は視覚要件に対して同じ式 (p.14-15)。
- R1 と R2 は別々に評価する。R1 は必要要素が現れるか、R2 は実際に映ったものの意味的正しさ。欠落内容が誤った実現として二重に罰されないようにする (p.15)。
- R3 = Σ_w d_w s_w / Σ_w d_w（s_w は窓 w の品質スコア、d_w はその長さ）(p.15)。
- R6: 整列または補完的な内容に 1、冗長に 0.75、無関係に 0.25、矛盾に 0 を割り当てる (p.15)。
- 比喩はナレーションと映像で独立に評価（S2-S4 がナレーション、R5 が映像）(p.15)。S2・S3 は source・target の特定、S4 は橋渡しの説明、S5 は詩・歴史的文脈・確立した解釈的根拠による支持 (p.15)。
- 1-5 スケールの指標は人手評価では元のスコアを保持し、[0,1] の指標と併記するときは 5 で割る (p.15)。

### 主結果

**ナレーション（人手評価）**: D1・D2 は 1-5 の値を 5 で割った値。各 backbone の上段が single call、下段が ours (p.8, Table 2)。OCR では single call / ours が結合セルだったため、pdftotext の行順で分離した。

| Backbone | System | S1 | S2 | S3 | S4 | S5 | S6 | D1 | D2 |
|---|---|---|---|---|---|---|---|---|---|
| Gemini-3.5-Flash | single call | 0.611 | 0.931 | 0.851 | 0.617 | 0.889 | 0.943 | 0.815 | 0.633 |
| Gemini-3.5-Flash | ours | 0.814 | 0.951 | 0.915 | 0.789 | 0.943 | 0.965 | 0.952 | 0.800 |
| DeepSeek-V4-Flash | single call | 0.533 | 0.756 | 0.512 | 0.334 | 0.688 | 0.955 | 0.725 | 0.825 |
| DeepSeek-V4-Flash | ours | 0.706 | 0.894 | 0.775 | 0.521 | 0.954 | 0.957 | 0.897 | 0.569 |
| Seed-2.0-Lite | single call | 0.625 | 0.478 | 0.400 | 0.365 | 0.665 | 0.944 | 0.906 | 0.334 |
| Seed-2.0-Lite | ours | 0.859 | 0.692 | 0.701 | 0.428 | 0.907 | 0.961 | 0.952 | 0.688 |

（p.8, Table 2。p.8 のページ画像で書式を確認: ours 行は全セル太字（ただし DeepSeek の D2 0.569 のみ太字でない）。水色の網掛けは Gemini の S2 0.951・S3 0.915・S4 0.789・S6 0.965・D1 0.952、DeepSeek の S5 0.954・D2 single call 0.825、Seed の S1 0.859・D1 0.952 に付く。網掛けは列内の最良値と読めるが、論文に凡例は無い。pdftotext と OCR は太字・網掛けを落とすため、書式はページ画像のみで確認した。）

本文の主張 (p.8): 平均差は Gemini +0.11、DeepSeek +0.12、Seed-2.0-Lite +0.18。本稿での再計算（8 指標の単純平均）は Gemini 0.786 → 0.891（+0.105）、DeepSeek 0.666 → 0.784（+0.118）、Seed 0.590 → 0.773（+0.184）で、本文と整合する。S1 は全 backbone で 0.17〜0.23 上昇（再計算: +0.203 / +0.173 / +0.234）、S4 は 0.06〜0.19 上昇（+0.172 / +0.187 / +0.063）、S6 は 0.94 超から始まり最大でも 0.02 程度の変動（+0.022 / +0.002 / +0.017）(p.8)。D2 は Gemini +0.17、Seed +0.35 だが DeepSeek は −0.26（再計算: +0.167 / −0.256 / +0.354）(p.8)。

論文の説明: single call は詩人の経歴の想起・何を語るかの選択・ナレーション執筆を 1 回でやる必要があり、ステップを分離すると強い モデルより弱いモデルの利得が大きい。利得は主に詩が語らない部分（背景情報）から来る (p.8)。D2 は「具体的で絵にできる場面で構成された前置きか／行ごとの説明に自然に繋がるか」を問う指標で、PoVi は前置きを連続した物語として書いてから分割するため、2 つの backbone では効くが DeepSeek では安定しない (p.8)。

**動画（Gemini planner・人手評価）**: R3・R5 は 1-5 を 5 で割った値 (p.9, Table 3)。

| 生成器 | System | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| MiniMax-H3 | single call | 0.870 | 0.910 | 0.866 | 0.950 | 0.882 |
| MiniMax-H3 | ours | 0.930 | 0.930 | 0.918 | 0.950 | 0.912 |
| MiniMax-H3 | w/o ref. img. | 0.812 | 0.796 | 0.840 | 0.000 | 0.870 |
| Wan2.2-VACE | single call | 0.671 | 0.788 | 0.698 | 0.900 | 0.734 |
| Wan2.2-VACE | ours | 0.832 | 0.876 | 0.898 | 0.900 | 0.824 |
| Wan2.2-VACE | w/o ref. img. | 0.652 | 0.825 | 0.810 | 0.000 | 0.810 |
| Veo-3.1 | single call | 0.699 | 0.980 | 0.897 | 0.950 | 0.811 |
| Veo-3.1 | ours | 0.754 | 0.998 | 0.944 | 0.984 | 0.844 |
| Veo-3.1 | w/o ref. img. | 0.534 | 0.982 | 0.880 | 0.000 | 0.830 |
| Seedance-2.0 | single call | 0.770 | 0.958 | 0.939 | 0.880 | 0.896 |
| Seedance-2.0 | ours | 0.862 | 0.978 | 0.984 | 0.978 | 0.903 |
| Seedance-2.0 | w/o ref. img. | 0.765 | 0.974 | 0.810 | 0.000 | 0.880 |

（p.9, Table 3。書式はページ画像での確認に基づく: ours 行はほぼ全セル太字、一部のセル（R1・R2・R3・R4・R5 の一部）に水色網掛けが付く。single call の R4（MiniMax-H3 0.950、Wan2.2-VACE 0.900）も太字。論文に凡例は無く、網掛け位置の個別の列挙は省く。）

本稿での再計算（5 指標の単純平均、single call → ours、差）: MiniMax-H3 0.896 → 0.928（+0.032）、Wan2.2-VACE 0.758 → 0.866（+0.108）、Veo-3.1 0.867 → 0.905（+0.037）、Seedance-2.0 0.889 → 0.941（+0.052）。本文の「Wan2.2-VACE の +0.11 が最大」と整合する (p.8)。Wan2.2-VACE での最大の伸びは R1 0.671 → 0.832 と R3 0.698 → 0.898 で、計画は主に視覚要件の網羅とショット品質を改善する。強い生成器は、内容が明示されれば明示的ショット指示に従う能力が高いので利得が小さい (p.8)。

**クロスモーダル（本フレームワーク・人手評価）**: D3・D4 は 1-5 を 5 で割った値 (p.9, Table 4)。

| Generator | R6 | R7 | D3 | D4 |
|---|---|---|---|---|
| Wan2.2-VACE | 0.881 | 0.812 | 0.785 | 0.878 |
| MiniMax-H3 | 0.904 | 0.872 | 0.919 | 0.947 |

（p.9, Table 4）R7（重要イベントがナレーション中に現れるか）は両生成器で R6 より低い。D3（映像がナレーションの繰り返しでなく何かを足すか）で差が最大で、Wan2.2-VACE 0.79 に対し MiniMax-H3 0.92 (p.9)。

**エージェント動画パイプラインとの比較（DeepSeek-V4-Flash backbone・人手評価）**: D1・D2・R3 は 1-5 を 5 で割った値、他は [0,1] (p.10, Table 5)。

| System | S1 | S2 | S3 | S4 | S5 | S6 | D1 | D2 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArcReel (ArcReel) | 0.780 | 1.000 | 0.980 | 0.900 | 0.800 | 0.840 | 1.000 | 0.640 | 0.800 | 0.880 | 0.920 | 0.900 |
| Lumenx (Alibaba) | 0.700 | 0.940 | 0.780 | 0.680 | 0.960 | 0.900 | 0.980 | 0.680 | 0.780 | 0.880 | 0.880 | 1.000 |
| ours | 0.880 | 0.940 | 0.920 | 0.930 | 0.970 | 0.960 | 1.000 | 0.880 | 0.880 | 0.900 | 0.960 | 1.000 |

（p.10, Table 5。書式はページ画像での確認に基づく: ours 行の多くが太字。水色網掛けは ArcReel の S2・S3・D1、Lumenx の R4、ours の S1・S4〜S6 などに付く。論文に凡例は無い。）PoVi は大半の指標で最良または同率最良で、背景カバー・談話組織・映像実現で特に明確 (p.9)。一方 ArcReel は詩を字面どおり読める部分に強く、S2（source 領域の命名）で 1.00、S3（target）で 0.98 を取る（PoVi は 0.94 / 0.92）。差が開くのは背景情報のカバー（S1: 0.88 vs 0.78 と 0.70）と、それを行の読解へ繋がる前置きにする部分（D2: 0.88 vs 0.64 と 0.68）。論文は、PoVi の優位は孤立した比喩要素の認識ではなく、一貫した説明に要る暗黙の文脈の再構成・組織化にあると解釈する (p.9)。ArcReel と Lumenx は入力で意味が確定済みとみなして内容を演出するのに対し、PoVi は演出の前に意味の再構成ステージを置く (p.9)。

**ケーススタディ（Figure 6、辛棄疾「青玉案・元夕」）**: Gemini-3.5-Flash + MiniMax-H3、single call は 61 s、PoVi は 4 min 51 s (p.10, Figure 6)。PoVi は伝記的文脈で導入し、辛棄疾が少数の騎兵で数万の敵軍に突入し裏切り者を生け捕りにした出来事（raid）と、朝廷が上奏を棚上げにしたことを語り、その上で祭りの華やかさと失地回復の志が満たされないことを対比する。baseline は祭りで始まる (p.9-10)。PoVi は、静止した灯籠を春の花、動く花火を星の雨に明示的に結びつけ、結末では「灯火の暗い隅」の静けさを華やかさと対比して詩人の孤高と読む（baseline は「出会いを報告」）。これらは生成前にディレクターグラフで指定され、映像に引き継がれる (p.10)。baseline は祭りの群衆と明るい灯籠のままだが、PoVi は暗い背景の中で灯籠の下に詩人を孤立させる。参照画像により詩人は 00:44 から 04:22 まで同一人物として認識でき、baseline の学者の髷は 00:40〜00:46 の間に黒い帽子へ変わる（頭を回すだけのプロンプトにもかかわらず）(p.10)。

### Ablation・分析

**参照画像（キャラクター肖像）の除去**（Table 3 の w/o ref. img. 行・Gemini planner・人手評価）(p.9, Table 3)。本稿での再計算（ours − w/o ref. img.）を併記する。

| 生成器 | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|
| MiniMax-H3 | −0.118 | −0.134 | −0.078 | −0.950 | −0.042 |
| Wan2.2-VACE | −0.180 | −0.051 | −0.088 | −0.900 | −0.014 |
| Veo-3.1 | −0.220 | −0.016 | −0.064 | −0.984 | −0.014 |
| Seedance-2.0 | −0.097 | −0.004 | −0.174 | −0.978 | −0.023 |

- 参照肖像を外してテキスト記述だけを残すと、4 生成器すべてで R4 が 0.000 になる。例: Wan2.2-VACE は 0.900 → 0.000 (p.8-9)。R1 は 0.832 → 0.652、R2・R3・R5 の変化は小さく、それぞれ −0.051・−0.088・−0.014 (p.8-9)。自動 judge も R4 の同じ崩壊を示す (p.9)。
- w/o ref. img. の R2 は Wan2.2-VACE で 0.825 と single call の 0.788 より高く、R3 は 0.810 と single call の 0.698 を上回る（表の値同士の比較。論文本文はこの点に触れていない）(p.9, Table 3)。
- MiniMax-H3 の w/o ref. img. では R2 0.796 が single call 0.910 を下回る（同上）(p.9, Table 3)。

**モジュール単位の ablation（グラフ生成・Directed repair・各役割ステージ・Audio-clocked assembly の除去）は、本論文には掲載されていない**（確認できなかった）。唯一の ablation は上記の参照画像除去のみ。

**自動 judge と人手の対応**（Appendix B）: 全 120 作品・8 ナレーション指標で、システム・詩・指標が一致する組を 1 データ点として、Gemini-3.5-Flash と人手の SRCC / KRCC / PLCC / nRMSE を算出 (p.15-17)。

| Evaluator | SRCC↑ | KRCC↑ | PLCC↑ | nRMSE↓ |
|---|---|---|---|---|
| Gemini-3.5-Flash | 0.505 | 0.429 | 0.503 | 0.162 |

（p.17, Table 11）論文は、自動評価が人手を概ね追うが差が残るため人手評価を主評価にしたと述べる (p.16)。限界節では「中程度の一致で、一部の視覚指標では飽和する」としている (p.11)。

**Gemini-3.5-Flash judge のスコア（Appendix B）**:

ナレーション (p.15, Table 7。各 backbone の上段が single call、下段が ours。OCR 結合セルを行順で分離)。

| Backbone | System | S1 | S2 | S3 | S4 | S5 | S6 | D1 | D2 |
|---|---|---|---|---|---|---|---|---|---|
| Gemini-3.5-Flash | single call | 0.729 | 0.976 | 0.929 | 0.670 | 0.941 | 0.943 | 0.978 | 0.823 |
| Gemini-3.5-Flash | ours | 0.914 | 0.983 | 0.981 | 0.953 | 0.980 | 0.979 | 0.981 | 0.954 |
| DeepSeek-V4-Flash | single call | 0.634 | 0.960 | 0.863 | 0.816 | 0.898 | 0.966 | 0.933 | 0.806 |
| DeepSeek-V4-Flash | ours | 0.906 | 0.976 | 0.954 | 0.934 | 0.952 | 0.914 | 0.983 | 0.921 |
| Seed-2.0-Lite | single call | 0.464 | 0.523 | 0.500 | 0.202 | 0.694 | 0.823 | 0.912 | 0.370 |
| Seed-2.0-Lite | ours | 0.821 | 0.758 | 0.724 | 0.524 | 0.922 | 0.965 | 0.969 | 0.651 |

動画 (p.16, Table 8。R3・R5 は 1-5 を 5 で割った値。MiniMax-H3 と Veo-3.1・Seedance-2.0 には w/o ref. img. 行が無く、Wan2.2-VACE のみにある)。

| 生成器 | System | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|
| MiniMax-H3 | single call | 0.811 | 1.000 | 0.985 | 1.000 | 0.821 |
| MiniMax-H3 | ours | 0.831 | 1.000 | 0.988 | 1.000 | 0.874 |
| Wan2.2-VACE | single call | 0.682 | 0.880 | 0.938 | 1.000 | 0.800 |
| Wan2.2-VACE | ours | 0.790 | 0.881 | 0.935 | 1.000 | 0.848 |
| Wan2.2-VACE | w/o ref. img. | 0.689 | 0.813 | 0.908 | 0.000 | 0.807 |
| Veo-3.1 | single call | 0.731 | 0.998 | 0.973 | 1.000 | 0.830 |
| Veo-3.1 | ours | 0.779 | 1.000 | 0.999 | 1.000 | 0.863 |
| Seedance-2.0 | single call | 0.820 | 1.000 | 0.995 | 1.000 | 0.888 |
| Seedance-2.0 | ours | 0.824 | 1.000 | 1.000 | 1.000 | 0.886 |

クロスモーダル (p.16, Table 9。D3・D4 は 1-5 を 5 で割った値)。人手の Table 4 に無い Seedance-2.0 の行を含む。

| Generator | R6 | R7 | D3 | D4 |
|---|---|---|---|---|
| Wan2.2-VACE | 0.890 | 0.817 | 0.937 | 0.902 |
| MiniMax-H3 | 0.940 | 0.925 | 0.968 | 0.975 |
| Seedance-2.0 | 0.933 | 0.897 | 0.992 | 0.986 |

エージェントパイプライン比較 (p.17, Table 10。人手 Table 5 に対応)。

| System | S1 | S2 | S3 | S4 | S5 | S6 | D1 | D2 | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ArcReel | 0.830 | 0.980 | 0.934 | 0.972 | 0.944 | 0.800 | 1.000 | 0.560 | 0.767 | 1.000 | 0.988 | 0.900 |
| Lumenx | 0.818 | 0.934 | 0.894 | 0.760 | 0.934 | 0.860 | 1.000 | 0.440 | 0.702 | 1.000 | 1.000 | 1.000 |
| Ours | 0.906 | 0.976 | 0.954 | 0.934 | 0.952 | 0.914 | 0.983 | 0.921 | 0.839 | 1.000 | 1.000 | 1.000 |

自動 judge の値は人手より全般に高く、Table 8 の R2・R3・R4 は多くの行で 0.98〜1.000 に張り付く（Table 8 の Wan2.2-VACE ours の R3 0.935 は single call の 0.938 をわずかに下回る）(p.16)。この飽和が、論文が人手評価を主評価に採った理由の 1 つ。Table 10 では Ours の D1 0.983 が ArcReel・Lumenx の 1.000 を下回る (p.17)。

**Directed repair・グラフ検証の運用データ**: 報告実験で修復予算を使い切った run は無い (p.17)。修復の頻度（何割の run が修復を要したか）・修復回数の分布は論文に記載がなく確認できなかった。ただし Table 12 の注記は「修復なしの run は 8 回、worked example（Figure 7 の例と思われるが本文に明記なし）は 12 回」としている (p.18, Table 12)。

**モデル呼び出し予算**（p.18, Table 12）:

| Stage | First call | Max repairs |
|---|---|---|
| Knowledge inventory | 1 | 0 |
| Graph generation | 1 | 3 |
| Context story | 1 | 3 |
| Story narration | 1 | 3 |
| Close-reading planner | 1 | 2 |
| Close-reading realizer | 1 | 2 |
| Character assets | 1 | 2 |
| Visual direction | 1 | 2 |
| Total | 8 | 17 |

φ3（精読）は close-reading planner と realizer の 2 回を使うが、枠組み上は 1 つの役割特化ステージ (p.17)。合計の再計算: 初回 1×8 = 8、修復上限 0+3+3+3+2+2+2+2 = 17 で表と一致。

**付録 D の事例（Figure 7-9、高スコア例の定性説明）**: 3 作品 — 李商隠「錦瑟」（Challenging 唐詩）、張継「楓橋夜泊」（入門唐詩）、姜夔「揚州慢」（Challenging 宋詞）。各作品 9 フレーム、(a)-(f) が背景物語と詩への移行、(g)-(i) が行ごとの読み。代表サンプルではなく定性的な例示であり、Gemini スコアは最終ナレーションのみを評価し視覚品質は測らない (p.18-19)。

| 作品 | Gemini 評価 | 論文の分析の要旨 |
|---|---|---|
| 錦瑟（Jinse, p.19） | Required Information Coverage と比喩 5 基準（Source・Target・Mapping Justification・Contextual Grounding・Interpretive Calibration）がすべて 1.00、Narrative Coherence と Storytelling-Teaching Transition が 5/5 | 政治的挫折・個人的喪失・流離に結びつく 1 つの解釈経路を採る。伝記的意味は論争中なので教育的フレーミングであって確定主張ではない。琴が背景物語と詩の反復する視覚アンカー。後半は典故的イメージを個別の視覚単位として描く (p.19) |
| 楓橋夜泊（Mooring by Maple Bridge, p.19） | Required Information Coverage 0.88、比喩の Source・Target・Mapping Justification・Contextual Grounding が 1.00、Interpretive Calibration 0.80、Narrative Coherence と Storytelling-Teaching Transition が 5/5 | 科挙・流離・旅を経て夜の舟の場面へ収束する歴史的枠づけ。確定した詩の成立事情ではなく物語的解釈として提示。行ごとの読みは月落ち・烏啼き → 漁火 → 遠い寺の鐘という感覚の進行に従う (p.19-20)。映像は近景から遠方の音への移動を、追加のオンスクリーン説明なしに明示する (p.20) |
| 揚州慢（Yangzhou Man, p.20） | Required Information Coverage と比喩 5 基準がすべて 1.00、Narrative Coherence 5/5、Storytelling-Teaching Transition 4/5 | 歴史的文脈と長い宋詞の空間的・間テクスト的構造を結合。背景物語は記憶の中の繁栄と戦後の荒廃を対比。行ごとの読みは野生の芥子菜（wild mustard）・冷たい月・橋のそばの芍薬を過去と現在の対比の反復アンカーにする。個人的流離と歴史的衰退への哀悼を結ぶ解釈だが、唯一の確定意味の主張ではない (p.20) |

Figure 7-9 のフレームは画像で、各フレームのキャプション（例: (g) Moonset and crow calls、(h) Fishing lights、(i) The temple bell、(h) The cold moon、(i) Bridge-side peonies）以外の数値はない (p.19-20)。

### 制約・限界・失敗ケース

論文自身が認めている点（p.11）:

- PoVi-Bench は唐詩・宋詞・3 難易度で意図的にバランスさせているが、120 作品では古典中国詩の作者・歴史・形式の多様性を捉えきれない。
- Gemini-3.5-Flash による自動評価は人手との一致が中程度で、一部の視覚指標では飽和する。このため人手評価を基準にした。
- PoVi は 1 詩あたり修復前で 8 回のモデル呼び出しを要し、baseline の 1 回より計算コストが増える。Figure 6 の例では所要時間が 61 s（single call）に対し 4 min 51 s（PoVi）(p.10, Figure 6)。

実験から読める失敗・非一様な点:

- D2 は DeepSeek-V4-Flash で 0.825 → 0.569（−0.26）と悪化した。前置きを連続した物語として書いてから分割する設計が、この backbone では安定しない (p.8, Table 2)。
- ArcReel は S2・S3 で PoVi を上回る（1.000 vs 0.940、0.980 vs 0.920）。Lumenx は S2 で同率、R4 は PoVi と同率の 1.000、ArcReel の D1 も 1.000 で PoVi と同率 (p.10, Table 5)。
- Table 5 の ArcReel は R3 0.920・R2 0.880 で PoVi（0.960・0.900）に劣るが、S2・S3 では勝つ。つまり「比喩の source/target の命名」自体は既存のエージェント基盤でも高く、PoVi の差は背景カバーと談話にある (p.9-10)。
- 比較は DeepSeek-V4-Flash 1 backbone・ArcReel と Lumenx の 2 基盤のみ (p.9-10)。
- 動画系の実験は Gemini planner に固定。backbone と生成器の組合せ全体（3×4）は走らせていない (p.8)。
- 参照画像は史実の肖像の再構成ではなく合成デザイン（キャラクター資産プロンプト）(p.22)。
- 例示の 3 作品は高スコア例のみで、失敗例の質的分析は掲載されていない (p.18)。
- 乱数・試行回数・信頼区間・人手評価者の人数・採点者間一致・評価者の属性は本文から確認できなかった。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| PoVi-Bench 規模 | 120 作品（唐詩 60 + 宋詞 60、易/中/難 各 40） | 各形式で難易度ごとに 20 | p.4, Table 1 |
| 作品長の中央値 | 35 / 56 / 136 字 | Easy / Medium / Challenging | p.4 |
| 評価指標数 | 17（S1-S6, D1-D4, R1-R7） | 3 次元 | p.4, p.14, Table 6 |
| ナレーション 8 指標の平均差（本文） | +0.11 / +0.12 / +0.18 | Gemini / DeepSeek / Seed-2.0-Lite（vs single call） | p.8 |
| S1（情報カバー）Gemini | 0.611 → 0.814 | single call → ours、人手 | p.8, Table 2 |
| S1 DeepSeek | 0.533 → 0.706 | 同上 | p.8, Table 2 |
| S1 Seed-2.0-Lite | 0.625 → 0.859 | 同上 | p.8, Table 2 |
| S4（mapping bridge）DeepSeek | 0.334 → 0.521 | 同上 | p.8, Table 2 |
| S4 Gemini | 0.617 → 0.789 | 同上 | p.8, Table 2 |
| S2 Seed-2.0-Lite | 0.478 → 0.692 | 同上 | p.8, Table 2 |
| D2 DeepSeek | 0.825 → 0.569（−0.26） | 唯一の悪化 | p.8, Table 2 |
| D2 Seed-2.0-Lite | 0.334 → 0.688（+0.35） | 最大の D2 改善 | p.8, Table 2 |
| S6（較正） | 0.943〜0.965 | 全 backbone・両条件で 0.94 超 | p.8, Table 2 |
| 動画 5 指標の平均差（本文） | Wan2.2-VACE +0.11 が最大 | Gemini planner | p.8 |
| R1 Wan2.2-VACE | 0.671 → 0.832 | single call → ours | p.9, Table 3 |
| R3 Wan2.2-VACE | 0.698 → 0.898 | 同上 | p.9, Table 3 |
| R4 参照画像除去 | 0.900 → 0.000（Wan2.2-VACE） | w/o ref. img.、4 生成器とも 0.000 | p.9, Table 3 |
| R1 Veo-3.1 参照画像除去 | 0.754 → 0.534（−0.220） | ours → w/o ref. img. | p.9, Table 3 |
| D3 | 0.785（Wan2.2-VACE）/ 0.919（MiniMax-H3） | PoVi 下 | p.9, Table 4 |
| R7 | 0.812（Wan2.2-VACE）/ 0.872（MiniMax-H3） | PoVi 下。R6 より低い | p.9, Table 4 |
| S1 PoVi vs ArcReel / Lumenx | 0.880 vs 0.780 / 0.700 | DeepSeek backbone、人手 | p.10, Table 5 |
| D2 PoVi vs ArcReel / Lumenx | 0.880 vs 0.640 / 0.680 | 同上 | p.10, Table 5 |
| S2 ArcReel | 1.000（PoVi 0.940） | 同上 | p.10, Table 5 |
| 人手 vs Gemini judge 一致度 | SRCC 0.505 / KRCC 0.429 / PLCC 0.503 / nRMSE 0.162 | 120 作品・8 ナレーション指標 | p.17, Table 11 |
| モデル呼び出し | 8 回（修復なし）、修復上限合計 17 | 1 詩あたり。baseline は 1 回 | p.18, Table 12 |
| 所要時間（例） | 61 s vs 4 min 51 s | 青玉案・元夕、Gemini-3.5-Flash + MiniMax-H3 | p.10, Figure 6 |
| ナレーション区間のイベント数 | 2〜5 個、最小 ⌈秒数/8⌉ | 検証規則 | p.17 |
| 暫定区間長のクランプ | [3, 45] 秒 | 文字数ベース推定 | p.17 |

## 未収録数値と理由

- 著者所属の上付き番号、節番号（2.1・4.1 等）、図番号（Figure 1〜9）、数式番号、および参考文献の年号・巻号・ページ範囲・arXiv ID: 研究内容の数値ではないため。
- Figure 5 のモックデータ以外の図中の値: Figure 1-4・6-9 のフレーム画像・時刻表記は画像のため OCR 対象外。Figure 6 の時刻（00:40 / 00:44 / 00:46 / 04:22）はキャプション本文にあるものだけ収録した。Figure 5 は (p.7) を画像と pdftotext で照合し本文に収録済み。
- Figure 7-9 のフレームそのもの（9 枚 × 3 作品）: 画像で数値を含まない。
- Appendix E のプロンプトテンプレートの逐語は転記せず要点を paraphrase した（数値を含まないため）。プレースホルダ（POEM_RECORD 等）は OCR で一部に崩れがある (p.21-23)。
- 本稿が追加した再計算値（平均・差分。check_coverage の「出所不明候補」に出るもの）は論文の数値ではなく、本文中に「再計算」と明記している。
- Table 7〜10 の自動 judge 値は上記の表に全行収録済み。本文が引用していない行も含めて全て収録している。
- Figure 2 の指標一覧（p.5）は Table 6（p.14）に同内容があるため重複収録せず。OCR 上の Figure 2 の表記ゆれ（"Prelude Transition" は Table 6 の "Prelude-Explication Linkage" に対応）は Table 6 を採用した。

## What it changes in the wiki

- **エージェント型動画生成の事例**: 「理解 → 演出 → 映像化」の 3 段分解と、意味再構成ステージ（強い生成器でも直せない上流の誤り）を明示した事例として、動画生成・エージェント関連ページに追記候補。
- **主張の権威に基づくステータス制約**（記憶由来は DOCUMENTED / CONSENSUS に昇格不可、出典は宣言済みの evidence ID に限る）は、LLM の幻覚抑制・出典捏造防止・不確かさの校正に関する concepts への具体的な実装例になる。
- **プログラム検証 + 同一ステージの directed repair（critic モデル無し・予算切れは失敗扱い）**は、検証付きマルチエージェント設計のページに追記候補。
- **中華系モデルの扱い**: DeepSeek-V4-Flash・Seed-2.0-Lite を planning backbone に使った比較で、弱い backbone ほど分解の利得が大きい（+0.18 vs +0.11）。DeepSeek では D2 が逆に −0.26 になる。Qwen3.8・GLM-5.3 は本論文では扱われていない。
- **評価設計**: 同じ指標を人手と LLM judge（Gemini-3.5-Flash）で採点し、SRCC 0.505 の中程度一致と視覚指標の飽和を報告している点は、LLM-as-a-judge の信頼性に関するページへの材料。
- **ablation**: 参照画像除去が R4 を 0.000 に落とす一方で他指標への影響は小さいという結果は、キャラクター一貫性の条件付け手法の効果を単独で切り出した数少ない記録。
- **ベンチマーク**: wiki/catalog/llm-benchmarks-catalog に「PoVi-Bench（詩 → 動画、120 作品）」を追加する候補（種別: 生成メディア評価）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- 関連（要確認）: 動画生成・マルチエージェント・LLM-as-a-judge に関する既存 concepts / entities（link_known_pages.py で解決）

> Full text: [[raw/papers/PoVi_Agentic_Poetry_to_Video_Generation_with_Knowledge_Grounding_and_Figurative_Understanding]]
