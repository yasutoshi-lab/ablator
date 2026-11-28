---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/WebVibe_Multimodal_Interactive_Website_Generation_via_Reverse_Synthesis_and_Visual_Self_Distillation.pdf
sidecar: raw/papers/WebVibe_Multimodal_Interactive_Website_Generation_via_Reverse_Synthesis_and_Visual_Self_Distillation.md
tags: [paper, vlm, code-generation, reinforcement-learning, self-distillation, grpo, synthetic-data, web-generation]
confidence: high
---

# WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation

## Citation

- **タイトル**: WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation
- **著者**: Tianxiang Jiang et al.（USTC / Tencent Youtu Lab / Shanghai AI Lab / Nanjing University / Fudan University / City University of Hong Kong / Tsinghua University。責任著者は Yu Qiao と Qinglong Zhang）(p.1)
- **発表**: 2026-11（arXiv v1 の日付は 2026-11-25、分野 cs.CV）(p.1)
- **arXiv**: 2611.34292
- **URL**: https://arxiv.org/abs/2611.34292 （コード: https://github.com/Arsiuuu/WebVibe (p.1)）
- **取得方式の記録**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 + 領域別認識）で取得。要直読の p.1・p.5・p.8 は PDF 原本の画像と pdftotext を突き合わせて確認した。p.1 の Figure 1(d) の数値（トークン量・Avg）、p.5 の Figure 3 の割合、p.8 の Figure 5 の棒グラフ値は OCR に無く、画像と pdftotext の文字レイヤーから補った。

## Summary

マルチページで状態遷移を持つ「対話的 Web サイト」を、デザイン仕様（タスク記述・ルート画面・アセットシート）から 1 回の生成で作る MLLM を学習する論文。2 つの提案がある。(1) WebVibe は、データ合成を「仕様 X → コード Y」ではなく「Y → X」に反転する。ヘッドレスブラウザで全ルート遷移とウィジェット状態変化を検証してから X を導出し、31,542 サイトの WebVibe-32K と 200 サイトの WebVibeBench を作る (p.1, p.2, p.5)。(2) Interactive-SDPO は、GRPO に加え、失敗した行動の前後を 2×2 に並べた状態遷移モンタージュとリプレイ軌跡を特権情報として重み共有の自己教師に与え、逆 KL で蒸留する。推論時の追加コストはゼロ (p.1, p.6)。Qwen3.5-4B / 9B から学習した InteractiveCoder-9B は、Vision2Web L2 で Functional Score 20.2 から 55.2（Avg 21.2 から 48.2）に上がり、1T パラメータの Kimi-K2.5 エージェント（Avg 48.1）に 111 倍少ないパラメータ・78 倍少ないトークンで並んだ (p.7, Table 2)。WebVibeBench では Score 77.38 で、最良のベースライン GLM-5.3-Flash（49.11）を 28.27 点上回る (p.7, Table 3)。

## Key claims

### 何が新しいか（核心）

- **データ合成の向きの反転（Y → X）**: 従来の前向き合成（X → Y）は、コード実行前に仕様 X を固定するため、生成・修復の過程でルートやウィジェット状態、DOM ラベルが計画と食い違うと、実装されなかった要求が X に残り教師信号のノイズになる (p.1, p.2)。WebVibe はブラウザで検証済みのサイト Y から X（Text, Visual, Asset）を後から導出するので、仕様と実装が一致する (p.4)。
- **検証環境の再利用**: 受理された各サイトから、教師あり対 (X, Y) と、強化学習で使い回せる検証環境（実行コントラクト C_X と参照状態 P_X）の両方が得られる (p.3)。遅くて不安定な GUI エージェントのロールアウトを使わず、決定的で速いブラウザ検証器として RL に使う (p.2)。
- **Interactive-SDPO**: スカラー報酬は、どのクリックが誤ったルートに行き、どのフィルタがリストを変えなかったかという遷移情報を捨てる。そこで失敗ロールアウトに対し、リプレイ軌跡と最初の失敗行動前後の 2×2 モンタージュを特権文脈として自己教師に与え、トークン単位の監督を作る (p.2, p.5)。テキストのみの自己蒸留 [21] や静止画 1 枚の視覚自己蒸留 [11] では、クリックでルートが切り替わったか等の遷移を診断できない、と論文は位置づける (p.5)。
- **コンパクトなワンショット生成**: 4B / 9B の InteractiveCoder が、マルチターンのコーディングエージェントに近い性能を約 60K トークン/プロジェクトで出す (p.7, p.8)。
- **関連研究との差**: 既存データセットは Text・Visual・Asset の 3 入力、マルチページ、インタラクション、状態遷移の再生検証を同時には満たさない。WebVibe-32K だけが全部を満たす（Table 1 参照）(p.3, Table 1)。

### 手法

**タスク定義 (3.1)**: 単一ターンのマルチモーダルプログラム合成。X = (Text, Visual, Asset)、Y = index.html（外部ネットワーク依存ゼロの単一ファイル React アプリ）(p.3, Eq. 1)。Text は自然言語のタスク記述、Visual は全ページルートのフルページスクリーンショット列、Asset は候補ローカルアセット（画像・アイコン・フォント見本）をファイル名つきで格子状にまとめたコンタクトシート。モデルは視覚的にアセットを接地でき、マルチターンのファイル探索が要らない (p.3, p.4)。

**合成パイプライン (Figure 2)** (p.4):
1. シード付きコントローラと LLM プランナーが、実サイトから事前に抽出したスタイルカード（配色・タイポグラフィ・レイアウト密度）、サンプルしたドメイン、構造予算を条件に、サイト仕様を作る。仕様はページ、詳細ビューつきデータコレクション、ナビゲーション、ウィジェット（タブ・フィルタ・検索・カルーセル・フォーム等。明示的なコントロールラベルと期待結果つき）を含む。テンプレートの均質化を避ける狙い。
2. 決定的コンパイラが到達可能性を検証し、プランをハッシュルート、型付きアセットスロット、実行コントラクト C_X（計画された全ナビゲーション経路とウィジェット遷移）にコンパイルする。コード生成器にはルートとアセットスロットだけを渡し、C_X は検証用に伏せる。
3. アセットはコード生成の前に凍結する。意味タグで 10M 枚の Pexels 画像インデックスから候補写真を取得し、MLLM バリデータが主題の整合を確認して外れたものを差し替え、対応するアイコン・SVG ワードマーク・ウェブフォントと束ねる。計画と凍結アセットを条件に、コード LLM がアプリ Y を合成する (p.4)。
4. 静的チェック（ランタイムエラー・アセット整合）の後、ヘッドレスブラウザが C_X の各チェック c を、人間に見えるコントロールラベルとページ領域（header / main / footer）経由で実行する。ナビゲーションは、可視コントロールのクリックでルートが切り替わり、期待する遷移先ビューと見出しが描画され、ブラウザの Back でも正しく戻る場合のみ合格。6 種のウィジェット（filters, search, tabs, accordions, carousels, forms）は、DOM やピクセルが表面的に変わるだけでは合格にせず、状態変化の非自明性と意味的アサーションを要求する (p.4)。

合格条件（Eq. 2、p.4）:

`Pass(c; a→b) = Δ_vis(a,b) ∧ Φ_sem(c; a→b)`

Δ_vis ∈ {0,1} は main コンテンツの DOM テキスト、または操作対象周辺のマスク済みビューポートが状態 a から b で変化したかを判定する（ボタンが自分のハイライトを切り替えるだけの自明な更新を排除）。Φ_sem ∈ {0,1} は C_X に書かれた状態反転アサーション（対象アイテム・パネル・送信状態が現れ、除外対象は隠れる）を課す (p.4)。

**逆方向の入力導出 (3.3)** (p.4, p.5): コード合成と修復で DOM 文言・ラベル・レイアウトが当初の計画から変わるため、X の 3 要素はすべて最終検証済みの Y から導く。計画ルートでフルページスクリーンショット（Visual）を撮り、ルート画面と行動後の画面は参照状態 P_X として保存する。テキスト専用ライターが、DOM の事実とブラウザ再生で確認済みのリンク・ジャーニー・ウィジェットだけから、サイト所有者視点の記述（Text）を生成する。実装内部への言及や未検証のコントロールラベルを含むものは棄却する。最後にパッカーが、ディストラクタ（無関係な画像・アイコン・ワードマーク）をアセットフォルダに加え、全ファイルをシャッフルして匿名化（例: img_7.jpg）し、コンタクトシート（Asset）を描画する。

**WebVibeBench**: 同じパイプラインを、隔離したシード・サイトプラン・重複排除済みアセットで走らせて作った、保持された（held-out）ベンチマーク。マルチページ対話サイト 200 件、87 ドメイン (p.5)。

**Stage 1: SFT (4.1)**: WebVibe-32K 上で標準の自己回帰負対数尤度を最小化する（Eq. 3）。マルチページのレイアウト・ルーティング構文・視覚アセット接地を学ぶ段階。ただしトークン単位の模倣は、ルートやウィジェットが実際に動くかを検証しない、と動機づけている (p.5)。

**Stage 2: GRPO + ゲート付き実行報酬 (4.2)**: ヘッドレスブラウザで C_X を実行すると 3 信号が得られる (p.5)。
- 描画ゲート g(Y) ∈ {0,1}: Y が完結（非切断）し、React でエラーなくマウントされ、可視コンテンツを描画する。
- 機能スコア F(Y) ∈ [0,1]: C_X のナビゲーション・ウィジェットチェックのうち合格した割合。
- 視覚スコア V(Y) ∈ [0,1]: 固定 MLLM ジャッジによる、参照状態 P_X に対するブロック単位視覚類似度の平均。未到達状態は 0 点。

報酬は `R(Y) = g(Y)(0.5 F(Y) + 0.5 V(Y))`（Eq. 4）で、描画できないコードの報酬は 0 になる (p.5)。各プロンプト X に対し π_old が G 本のロールアウトをサンプルし、グループ標準化アドバンテージ Â_i を使うクリップ付き GRPO 目的（Eq. 5。トークン数 N = ΣT_i で正規化、ρ は新旧トークン確率の重要度比）を最大化する (p.5)。

**Stage 2: Interactive-SDPO (4.3)** (p.5, p.6):
- 特権フィードバック h_i = (τ_i, M_i)。τ_i は最初に失敗した行動 k_i までの、行動意図・合否・ランタイムエラー・期待 DOM テキストと観測 DOM テキストの差分の順序つきログ。M_i は行動 k_i の直前と直後の参照ビューポートと候補ビューポートを積んだ 2×2 の状態遷移モンタージュ（Figure 4）。Y_i が描画ゲートで落ちた場合（g(Y_i)=0）、h_i はサニタイズ済みランタイムエラーログのみ。
- 重み共有自己教師（Eq. 6）: 生徒 s_{i,j} = π_θ(·|X, y_{i,<j})、教師 t_{i,j} = sg[π_θ(·|X, h_i, y_{i,<j})]（sg は停止勾配）。助手応答の前に h_i を挿入するだけで、同じ方策が自己教師になる。別の教師ネットワークも参照コードも要らない。
- 欠陥ロールアウトの部分集合 S_X に対し、全語彙の逆 KL を最小化する（Eq. 7）。重み w_{i,j} = sg[min(2, ρ_{i,j})] で π_old からの方策ずれを抑える。N_S は蒸留対象トークン数。
- Figure 4 の例: 検索チェックの失敗。参照では「teacher」のクエリで行が 8 から 3 に絞られるが、リプレイが生徒の検索欄をラベルで見つけられず 8 行のまま (p.6, Figure 4)。

**学習目的と推論 (4.4)** (p.6, p.7): 全 G ロールアウトが GRPO 更新に参加し、蒸留は S_X に集中する。有効なリプレイ診断を持つ欠陥ロールアウト E_X から、報酬が低い順に min(K, |E_X|) 本を選ぶ。全体目的は `L(θ) = −J_GRPO(θ) + λ·L_I-SDPO(θ)`（Eq. 8、λ が蒸留と報酬最大化の釣り合いを取る）。推論時はブラウザ再生・モンタージュ・教師枝をすべて捨て、タスク入力 X だけから Y を 1 回の順伝播（生成）で出す (p.7)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベースモデル | InteractiveCoder-4B は Qwen3.5-4B、InteractiveCoder-9B は Qwen3.5-9B から初期化 | (p.6) |
| SFT データ | WebVibe-32K（31,542 サイト・92 ドメイン） | (p.5) |
| SFT | 2 エポック | (p.6, Table 4) |
| RL | 契約検証済みプロンプトで Interactive-SDPO。視覚報酬ジャッジは Qwen3.8-27B | (p.6) |
| RL ステップ | アブレーションは SFT チェックポイントから一致した 100 ステップ。最終モデルは Interactive-SDPO を 200 ステップに延長 | (p.7, Table 4, p.7) |
| 報酬 | R = g(0.5F + 0.5V) | (p.5, Eq. 4) |
| ワンショット比較の予算 | 65,536 トークン | (p.6) |
| エージェント比較 | Claude Code ハーネスのマルチターンコーディングエージェント（Vision2Web 論文 [20] の数値） | (p.6, Table 2) |
| ベンチマーク 1 | Vision2Web L2: UI プロトタイプと要件文書で指定された 66 のマルチページプロジェクト。指標は GUI エージェントのワークフローによる Functional Score (FS)、ブロック単位 Visual Score (VS)、その平均 (Avg)、Delivery Success Rate (DSR、未納品は 0 点) | (p.6) |
| ベンチマーク 2 | WebVibeBench: 200 サイト・87 ドメイン。SFT・RL データと互いに素。指標は描画ゲート率 (Gate)、機能リプレイ (F)、視覚類似度 (V)、総合 Score (Eq. 4) | (p.6, p.5) |
| 比較対象（ワンショット） | MiMo-V2.6-Flash、Qwen3.8-Flash-Next、Qwen3.8-27B、Qwen3.5-9B / 4B、GLM-5.3-Flash、Gemini-3.1-Pro-Preview、DeepSeek-V4.1-Flash、GPT-6 Luna、GPT-5.6 Luna | (p.6, Table 2, p.7, Table 3) |
| 比較対象（エージェント） | Claude-Opus-4.8、GPT-5.4、Gemini-3-Pro、Kimi-K2.5、Step-3.7-Flash、Seed-1.8、Qwen3.5-397B-A17B、Qwen3.8-27B、Qwen3-VL-32B-Instruct | (p.6, Table 2) |

本文（11 ページ・付録なし）には、G・K・λ・ε・学習率・バッチサイズ・GPU 種別と台数・学習時間・コードを生成した LLM の名前は記載がない。確認できなかった。

**Table 1: UI-to-code 学習データセットの比較**（Text/Visual/Asset は入力。X は無、√ は有）(p.3, Table 1)

| データセット | Text | Visual | Asset | Samples | Multi-page | Interaction | Verification |
|---|---|---|---|---|---|---|---|
| *Static screenshot-to-code* | | | | | | | |
| Pix2Code [4] | X | √ | X | 1.7K | X | X | X |
| WebSight v0.2 [25] | X | √ | X | 1.92M | X | X | Render + Content filter |
| WebCode2M [18] | X | √ | X | 2.56M | X | X | Render + Scorer |
| Web2Code [58] | √ | √ | X | 885K | X | X | Render + LLM refinement |
| Screen-10K (ScreenCoder) [24] | X | √ | X | 10K | X | X | Automatic filtering |
| *Multi-page or interactive* | | | | | | | |
| WebGen-Instruct [32] | √ | X | X | 6.7K | √ | √ | Appearance score |
| WebView (WebVIA) [54] | √ | √ | X | 11K | X | √ | Render + Human spot-check |
| WebVidCoding (Video2Code) [55] | X | √ | X | 12K | X | √ | Render + Consistency checks |
| InterWebCoder [52] | X | √ | X | 1.7K | X | √ | Tests + State similarity |
| **WebVibe-32K (ours)** | √ | √ | √ | 31.5K | √ | √ | Replayed state change |

**WebVibe-32K の分布 (Figure 3)** (p.5): 12 のアーキタイプ群・92 ドメイン・6 種のウィジェット。OCR に無く、PDF 画像と pdftotext の一致を確認して転記した。

| アーキタイプ群 | 割合 | ドメイン例 | 出典 |
|---|---|---|---|
| Corporate & B2B | 24.8% | dental, law, logistics | (p.5, Figure 3a) |
| News & Media | 13.5% | radio, sports, press | (p.5, Figure 3a) |
| Public & Nonprofit | 9.6% | civic, library, charity | (p.5, Figure 3a) |
| Listings & Booking | 9.5% | realty, tours, hotels | (p.5, Figure 3a) |
| E-commerce | 8.9% | ceramics, bakery, books | (p.5, Figure 3a) |
| Web App & SaaS | 6.6% | CRM, analytics, fitness | (p.5, Figure 3a) |
| Education | 6.3% | driving, language, college | (p.5, Figure 3a) |
| Community Forum | 6.1% | visas, CAD, astronomy | (p.5, Figure 3a) |
| Events | 4.1% | festivals, races, fairs | (p.5, Figure 3a) |
| Magazine & Blog | 3.7% | food, travel, science | (p.5, Figure 3a) |
| Portfolio & Docs | 3.5% | photo, design, API docs | (p.5, Figure 3a) |
| Product Catalog | 3.4% | plants, music, wine | (p.5, Figure 3a) |

（12 群の合計は再計算で 100.0%。）

| 検証済みウィジェット | それを持つサイトの割合 | 出典 |
|---|---|---|
| Filter | 48.5% | (p.5, Figure 3b) |
| Form | 33.9% | (p.5, Figure 3b) |
| Search | 33.3% | (p.5, Figure 3b) |
| Tabs | 27.8% | (p.5, Figure 3b) |
| Accordion | 21.3% | (p.5, Figure 3b) |
| Carousel | 16.3% | (p.5, Figure 3b) |

### 主結果

**Table 2: Vision2Web L2 の主結果**。Agent (+ Claude Code) は Vision2Web 論文 [20] 由来のマルチターン生成、One-shot は 1 回生成。自モデルは太字。InteractiveCoder 行の `+` は同サイズのベースラインとの差。DSR 列の差は「—」。(p.6, Table 2)

| モデル | FS | VS | Avg | DSR |
|---|---|---|---|---|
| *Agent (+ Claude Code)* | | | | |
| Claude-Opus-4.8 [2] | 65.9 | 59.1 | 62.5 | 98.5 |
| GPT-5.4 [33] | 55.2 | 30.8 | 43.0 | 98.5 |
| Gemini-3-Pro [16] | 14.6 | 13.3 | 14.0 | 65.2 |
| Kimi-K2.5 [47] | 61.0 | 35.1 | 48.1 | 92.4 |
| Step-3.7-Flash [44] | 47.3 | 22.1 | 34.7 | 95.5 |
| Seed-1.8 [40] | 13.3 | 7.0 | 10.2 | 36.4 |
| Qwen3.5-397B-A17B [37] | 67.1 | 35.6 | 51.4 | 100.0 |
| Qwen3.8-27B [39] | 45.7 | 36.4 | 41.1 | 48.5 |
| Qwen3-VL-32B-Instruct [3] | 0.0 | 0.0 | 0.0 | 0.0 |
| *One-shot* | | | | |
| MiMo-V2.6-Flash [36] | 54.3 | 45.0 | 49.7 | 100.0 |
| Qwen3.8-Flash-Next [38] | 51.1 | 41.9 | 46.5 | 100.0 |
| Qwen3.8-27B [39] | 45.3 | 36.3 | 40.8 | 92.4 |
| Qwen3.5-9B [37] | 20.2 | 22.2 | 21.2 | 95.5 |
| Qwen3.5-4B [37] | 12.9 | 14.1 | 13.5 | 97.0 |
| **InteractiveCoder-4B** vs. Qwen3.5-4B (Baseline) | 51.1 (+38.2) | 35.5 (+21.4) | 43.3 (+29.8) | 93.9 (—) |
| **InteractiveCoder-9B** vs. Qwen3.5-9B (Baseline) | 55.2 (+35.0) | 41.3 (+19.1) | 48.2 (+27.0) | 95.5 (—) |

差分と Avg は再計算して一致を確認した（例: 9B の FS 55.2−20.2=35.0、Avg 48.2−21.2=27.0。Avg は FS と VS の平均）。(p.6, Table 2)

本文の読み解き (p.7): InteractiveCoder-9B は one-shot で最高の FS（55.2、ベースの約 3 倍）で、Avg は 21.2 から 48.2（2 倍超）。より大きな Qwen3.8-Flash-Next（46.5 Avg）と Qwen3.8-27B（40.8 Avg）を超える。InteractiveCoder-4B は FS 51.1・Avg 43.3 で、FS は Qwen3.8-Flash-Next に並び、27B 版をワンショット・エージェント両設定で上回る。マルチターンエージェントに対しては、one-shot の 9B（48.2 Avg）が 1T パラメータの Kimi-K2.5（48.1 Avg）に並び、GPT-5.4（43.0 Avg）を超える。著者はその理由を、実行に接地した学習がページ間・ページ内の相互作用を内在化したため、と説明している (p.7)。ただし表中のエージェント行には、Qwen3.5-397B-A17B（Avg 51.4）と Claude-Opus-4.8（Avg 62.5）のように、9B を上回るものもある (p.6, Table 2)。

**Table 3: WebVibeBench の主結果（one-shot）**。最強ベースラインに下線、自モデルは太字（OCR では装飾位置が復元できないため、本文の記述で補う）。(p.7, Table 3)

| モデル | Gate | F | V | Score |
|---|---|---|---|---|
| GLM-5.3-Flash [59] | 92.5 | 47.40 | 50.83 | 49.11 |
| Qwen3.8-Flash-Next [38] | 90.5 | 41.97 | 53.94 | 47.95 |
| Gemini-3.1-Pro-Preview [17] | 97.5 | 35.41 | 45.93 | 40.67 |
| DeepSeek-V4.1-Flash [9] | 96.0 | 38.10 | 42.66 | 40.40 |
| GPT-6 Luna [35] | 85.0 | 32.18 | 42.09 | 37.14 |
| GPT-5.6 Luna [34] | 92.0 | 22.43 | 32.92 | 27.68 |
| Qwen3.8-27B [39] | 61.0 | 27.97 | 34.05 | 31.01 |
| Qwen3.5-9B [37] | 53.5 | 8.78 | 12.77 | 10.77 |
| Qwen3.5-4B [37] | 47.5 | 7.42 | 10.41 | 8.92 |
| **InteractiveCoder-4B** | 95.5 | 67.26 | 78.53 | 72.89 |
| vs. Qwen3.5-4B (Baseline) | +48.0 | +59.84 | +68.12 | +63.97 |
| **InteractiveCoder-9B** | 97.0 | 72.00 | 82.75 | 77.38 |
| vs. Qwen3.5-9B (Baseline) | +43.5 | +63.22 | +69.98 | +66.61 |

Score は F と V の平均に一致する（例: GLM-5.3-Flash は (47.40+50.83)/2=49.115 で表の 49.11）。差分行も再計算で一致した。(p.7, Table 3)

著者は 4B・9B とも評価した全ベースラインを 23 点超上回ると述べる (p.2)。本文 (p.7): 9B は総合 77.38 で最高（ベース比 +66.61）、4B は 72.89 で 2 位（+63.97）。最強の外部ベースライン GLM-5.3-Flash（49.11）と Qwen3.8-Flash-Next（47.95）に対し、+23.78 〜 +29.43 点（4B と 9B の最小・最大の組み合わせ。再計算: 72.89−49.11=23.78、77.38−47.95=29.43）。著者はこれを、逆合成と遷移蒸留 RL が合わせてマルチページルーティングと状態を持つウィジェットを解決した証拠と述べる (p.7)。なお WebVibeBench は著者らのパイプラインで作った分布内ベンチマークである (p.7)。

**コスト比較（Figure 1d と本文）** (p.1, Figure 1d, p.7, p.8): Vision2Web L2 の Avg と、プロジェクトあたりの平均総トークン数。

| モデル（設定） | Avg | 平均総トークン/プロジェクト | その他 | 出典 |
|---|---|---|---|---|
| InteractiveCoder-9B（one-shot） | 48.2 | 61.2K | | (p.1, Figure 1d) |
| InteractiveCoder-4B（one-shot） | 43.3 | 61.8K | | (p.1, Figure 1d) |
| Kimi-K2.5（agent） | 48.1 | 4.80M | 1T 総パラメータ / 32B 活性、114.3 ターン | (p.1, Figure 1d, p.7) |
| Qwen3.8-27B（agent） | 41.1 | 18.99M | 186.1 ターン | (p.1, Figure 1d, p.8) |
| Step-3.7-Flash（agent） | 34.7 | 6.05M | 198B、108.8 ターン | (p.1, Figure 1d, p.8) |

9B は Kimi-K2.5 に対し、パラメータで 111 倍少なく、トークンで 78 倍少ない (p.7, p.8)。4B と 9B はどちらも Step-3.7-Flash と Qwen3.8-27B のエージェントより 98〜310 倍低いトークンコスト (p.8)。再計算: 4.80M/61.2K≈78.4、18.99M/61.2K≈310、6.05M/61.8K≈97.9。本文は「約 60K」と丸めている (p.7)。

### Ablation・分析

**Table 4: 学習段階と構成要素のアブレーション**。SFT は WebVibe-32K で 2 エポック。GRPO と 3 種の SDPO 変種は、SFT チェックポイントから一致した 100 RL ステップ。InteractiveCoder 行は 200 ステップの最終モデル。(p.7, Table 4)

| | V2W FS | V2W VS | V2W Avg | WVB F | WVB V | WVB Score |
|---|---|---|---|---|---|---|
| *Qwen3.5-4B* | | | | | | |
| Zero-shot | 12.93 | 14.05 | 13.49 | 7.42 | 10.41 | 8.92 |
| + SFT | 21.41 | 18.83 | 20.12 | 57.76 | 71.99 | 64.87 |
| InteractiveCoder-4B | 51.11 | 35.52 | 43.31 | 67.26 | 78.53 | 72.89 |
| *Qwen3.5-9B* | | | | | | |
| Zero-shot | 20.20 | 22.19 | 21.20 | 8.78 | 12.77 | 10.77 |
| + SFT | 34.34 | 21.18 | 27.76 | 62.35 | 77.07 | 69.71 |
| + GRPO [41] | 43.39 | 36.15 | 39.77 | 64.17 | 78.97 | 71.57 |
| + SDPO w/ text trace τ | 46.67 | 36.22 | 41.45 | 64.54 | 78.56 | 71.55 |
| + SDPO w/ τ + static view | 49.71 | 37.02 | 43.36 | 63.93 | 78.49 | 71.21 |
| + SDPO w/ τ + montage M | 50.51 | 38.61 | 44.56 | 66.16 | 81.31 | 73.74 |
| InteractiveCoder-9B | 55.15 | 41.29 | 48.22 | 72.00 | 82.75 | 77.38 |

（V2W = Vision2Web L2、WVB = WebVibeBench。Table 4 は 4B の GRPO / SDPO 変種の行を持たない。）

以下は本文 (p.7) と表の突き合わせ。

- **SFT の役割**: 2 エポック SFT が WebVibeBench の基礎的な飛躍を担う。4B は 8.92 から 64.87、9B は 10.77 から 69.71 (p.7, Table 4)。
- **SFT 後の Vision2Web 劣化要因**: Vision2Web L2 では、トークン単位の模倣が長いデータ配列や繰り返し DOM ブロックで反復ループに陥り、文書を閉じる前にデコード予算を使い切る（9B で 27.76 Avg）(p.7, Table 4)。
- **GRPO**: Eq. 4 は切断出力に g(Y)=0 を与えるため、GRPO は非終端の反復を直接罰する。結果、Vision2Web L2 は +9.05 FS、+14.97 VS（39.77 Avg）、WebVibeBench は 71.57 に上がる (p.7, Table 4)。再計算: 43.39−34.34=9.05、36.15−21.18=14.97。
- **モンタージュ vs テキスト軌跡 vs 静止ビュー**（同一 100 ステップ）(p.7, Table 4):
  - 軌跡 τ だけ: Vision2Web が +3.28 FS（46.67 FS・41.45 Avg）。WebVibeBench の Score は GRPO と同水準（71.55 対 71.57）。
  - τ + 行動後の生徒の静止スクリーンショット 1 枚: Vision2Web がさらに 49.71 FS・43.36 Avg に上がる。
  - τ + 前後モンタージュ M: Vision2Web で 50.51 FS・44.56 Avg（GRPO 比 +7.12 FS、+4.79 Avg）、WebVibeBench で 73.74、V は 78.97 から 81.31 に上がる。
  - 静止ビューに対しモンタージュは WebVibeBench で Score +2.53、V +2.82。再計算: 73.74−71.21=2.53、81.31−78.49=2.82。
  - 注: 静止ビュー版の WebVibeBench Score は 71.21 で、GRPO（71.57）や τ のみ（71.55）より低い (p.7, Table 4)。F も 63.93 で GRPO（64.17）を下回る。Vision2Web の改善と WebVibeBench の改善は同じ向きに動いていない。
- **200 ステップへの延長**: InteractiveCoder-4B / 9B は、SFT 後の機能スコアを 4B で 2 倍超（+29.70 FS）、9B で +20.81 FS 伸ばす (p.7)。再計算: 51.11−21.41=29.70、55.15−34.34=20.81。

**Table 5: WebVibeBench 上の SFT データ比較**（ベース Qwen3.5-9B。最終行 SFT 32K・2 エポックが太字）(p.8, Table 5)

| 学習データ | Gate | F | V | Score |
|---|---|---|---|---|
| Zero-shot (Qwen3.5-9B [37]) | 53.5 | 8.78 | 12.77 | 10.77 |
| *Corpus comparison (10K, 1 epoch)* | | | | |
| WebSight [25] | 72.0 | 27.35 | 33.92 | 30.64 |
| WebVibe (w/o verification) | 76.5 | 40.12 | 54.07 | 47.10 |
| *WebVibe-32K scaling* | | | | |
| SFT 5K (1 epoch) | 72.5 | 43.30 | 52.36 | 47.83 |
| SFT 10K (1 epoch) | 82.0 | 48.29 | 60.86 | 54.58 |
| SFT 20K (1 epoch) | 84.5 | 53.26 | 66.50 | 59.88 |
| SFT 32K (1 epoch) | 87.0 | 56.17 | 68.71 | 62.44 |
| **SFT 32K (2 epochs)** | **94.5** | **62.35** | **77.07** | **69.71** |

- 10K の静的スクリーンショット対コード（WebSight）では、マルチページルーティングや状態を持つウィジェットの監督がなく、Score は 30.64 (p.8, Table 5)。
- 検証ゲートを外した WebVibe（10K・1 エポック）は、検証つきの同量（SFT 10K・1 エポック、54.58）より Score が 47.10 に下がる。本文は「−8.17 F」と書くが、これは F の差（48.29−40.12=8.17）であり、Score 自体の差は 54.58−47.10=7.48 (p.8, Table 5)。
- 検証済みデータを 5K から 32K に増やすと、全指標で単調に改善する（1 エポックで Score 47.83 から 62.44）。もう 1 エポックで 69.71 に上がる (p.8, Table 5)。
- 注: 5K は Gate が 72.5 で、WebSight 10K（72.0）とほぼ同じ。F と V は 5K の方がはるかに高い (p.8, Table 5)。

**Figure 5: カテゴリ別チェック合格率（WebVibeBench、Qwen3.5-9B ベース）**。各棒は Base / SFT / GRPO / I-SDPO。OCR には無く、PDF 画像と pdftotext の一致を確認して転記した。Gain は I-SDPO − GRPO。(p.8, Figure 5)

| カテゴリ | Base | SFT | GRPO | I-SDPO | Gain |
|---|---|---|---|---|---|
| Direct Route | 4.3 | 43.4 | 60.3 | 65.4 | +5.10 |
| Primary Navigation | 18.9 | 70.6 | 79.5 | 82.8 | +3.22 |
| Dropdown | 4.5 | 55.6 | 58.5 | 63.8 | +5.30 |
| Header Button | 18.4 | 72.1 | 79.5 | 83.2 | +3.69 |
| Logo Return | 24.5 | 80.5 | 91.5 | 92.5 | +1.00 |
| Footer Link | 14.6 | 61.5 | 69.3 | 72.2 | +2.88 |
| Card to Detail | 0.0 | 36.7 | 39.6 | 41.6 | +2.01 |
| Breadcrumb | 21.6 | 63.8 | 75.0 | 76.9 | +1.87 |
| Journey with Back | 2.5 | 47.3 | 51.3 | 55.6 | +4.35 |
| In-page Widgets | 2.7 | 73.2 | 82.8 | 85.5 | +2.68 |

Gain 列は図の表記そのまま。棒の値の差と丸め誤差で一致しない行がある（例: Direct Route は 65.4−60.3=5.1 で一致、Primary Navigation は 82.8−79.5=3.3 で図は +3.22、Footer Link は 72.2−69.3=2.9 で図は +2.88）。図の Gain は丸め前の値から計算されたと推測される。(p.8, Figure 5)

本文 (p.8): I-SDPO は全カテゴリで GRPO を上回る。差が大きいのは、ドロップダウンメニュー（+5.30）、直接ルート（+5.10）、Back を含むジャーニー（+4.35）、ヘッダーボタン（+3.69）。著者は理由を、遷移モンタージュ M が期待ビューと観測ビューを直接対比させるため、と述べる。

**ケーススタディ (Figure 6, WebVibeBench site_009688)** (p.8): InteractiveCoder-9B は Score 93.0（F=92.2、V=93.7）で、コンタクトシートから正しいヒーロー写真と商品サムネイルを接地し、カテゴリフィルタと詳細ルートを `#/backpacks` で正しく配線した。GLM-5.3-Flash（Score 6.0）は無関係なヒーロー画像に置き換え、カテゴリタイルをテキストリンクに劣化させた。DeepSeek-V4.1-Flash（Score 40.0）は配色をずらして商品グリッドを壊した。ベースモデル（Score 15.8）は壊れたバナーを繰り返し、ルーティングが機能しない (p.8)。

**推論コストに関する分析 (5.3)** (p.7, p.8): コンタクトシートによるワンショットのアセット接地は、コンパクトモデルが苦手なマルチターンのファイルシステム探索を不要にする。エージェント設定では Qwen3-VL-32B のスコアが 0.0、Qwen3.8-27B の DSR は one-shot の 92.4% からエージェントでは 48.5% に落ちる (p.7, Table 2)。

### 制約・限界・失敗ケース

論文には独立した Limitations 節はなく、結論 (p.8) にも限界の記述はない。以下は論文が明示している失敗要因と、読み取れる留意点（後者は Maintainer の観察・推測）。

論文が述べる失敗・制約:
- SFT だけではトークン単位の模倣が反復ループに陥り、長いデータ配列や繰り返し DOM ブロックでデコード予算を使い切る。Vision2Web L2 の Avg は 9B で 27.76 に留まる (p.7, Table 4)。
- 描画ゲートに落ちたロールアウトの特権フィードバックはサニタイズ済みランタイムエラーログのみで、モンタージュはない (p.6)。
- テキスト軌跡のみ、または静止ビューでは、WebVibeBench の Score が GRPO 並み以下に留まる (p.7, Table 4)。
- Gemini-3-Pro や Seed-1.8 のエージェントは Vision2Web L2 で Avg 14.0 と 10.2、Qwen3-VL-32B-Instruct は 0.0 (p.6, Table 2)。

読み取れる留意点（推測を含む）:
- WebVibeBench は同じ生成パイプラインとドメイン構造で作られた分布内ベンチマークで、SFT・RL データと互いに素とされるが、スタイル・ウィジェット語彙の偏りが共通する可能性は排除されていない（推測）。外部ベンチマークは 66 プロジェクトの Vision2Web L2 のみ (p.6)。
- Vision2Web L2 のエージェント行は Vision2Web 論文 [20] の既報値で、著者が同条件で再実行したものではない (p.6, Table 2)。ワンショットとエージェントは評価ハーネス・予算が異なるため、直接比較は厳密ではない（推測）。
- RL ステップ数は 100（アブレーション）と 200（最終）で、シードごとの分散・信頼区間・複数回の実行は報告されていない。表に標準誤差や信頼区間は無い (p.7, Table 4)。
- 視覚報酬の判定に Qwen3.8-27B を使う (p.6)。Table 3 で Qwen3.8-27B は比較対象でもあり、ジャッジの特性が V に影響する可能性は論文で議論されていない（推測）。
- Interactive-SDPO の寄与が最も大きいのは Vision2Web で、WebVibeBench では GRPO との差は +2.17 Score（73.74−71.57）に留まる（再計算、p.7, Table 4）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| WebVibe-32K のサイト数 | 31,542 | 92 ドメイン・検証済みマルチページ | (p.1, p.5) |
| WebVibeBench | 200 サイト・87 ドメイン | 保持セット | (p.5) |
| Vision2Web L2 FS（9B） | 20.2 から 55.2（+35.0） | one-shot・Qwen3.5-9B 比 | (p.6, Table 2) |
| Vision2Web L2 Avg（9B） | 21.2 から 48.2（+27.0） | one-shot | (p.6, Table 2) |
| Vision2Web L2 FS / Avg（4B） | 12.9 から 51.1 / 13.5 から 43.3 | one-shot・Qwen3.5-4B 比 | (p.6, Table 2) |
| Kimi-K2.5 エージェント Avg | 48.1 | Claude Code ハーネス | (p.6, Table 2) |
| コスト比（9B 対 Kimi-K2.5） | 111 倍少ないパラメータ・78 倍少ないトークン | 4.80M 対 約 61.2K トークン | (p.2, p.7, p.1, Figure 1d) |
| WebVibeBench Score（9B / 4B） | 77.38 / 72.89 | one-shot | (p.7, Table 3) |
| 最強ベースライン | GLM-5.3-Flash 49.11 | one-shot | (p.7, Table 3) |
| WebVibeBench Score（9B ベース） | 10.77 | Qwen3.5-9B zero-shot | (p.7, Table 3) |
| Interactive-SDPO 対 GRPO | +7.12 FS・+4.79 Avg（Vision2Web L2）、+2.17 Score（WebVibeBench、再計算） | 100 RL ステップ・9B | (p.7, Table 4) |
| モンタージュ対静止ビュー | Score +2.53・V +2.82 | WebVibeBench・9B | (p.7, Table 4) |
| SFT の効果 | 9B: 10.77 から 69.71 / 4B: 8.92 から 64.87（WebVibeBench Score） | 2 エポック | (p.7, Table 4) |
| 検証ゲートの効果 | F −8.17（Score 54.58 から 47.10） | 10K・1 エポック | (p.8, Table 5) |
| SFT データスケール | Score 47.83（5K）から 62.44（32K）、2 エポックで 69.71 | 1 エポック | (p.8, Table 5) |
| 報酬 | R = g(0.5F + 0.5V) | 描画ゲート付き | (p.5, Eq. 4) |
| I-SDPO の重み上限 | w = sg[min(2, ρ)] | 逆 KL の重み | (p.6, Eq. 7) |
| トークンコスト差 | 98〜310 倍低い | 対 Step-3.7-Flash / Qwen3.8-27B エージェント | (p.8) |
| Fig. 5 の最大改善 | Dropdown +5.30 | I-SDPO − GRPO | (p.8, Figure 5) |

## 未収録数値と理由

- 著者所属の上付き番号、Eq. の添字、ページ中の節番号・図表番号、脚注記号: 研究内容の数値ではない。
- 参考文献 [1]〜[64] の著者・ページ・年・arXiv 番号: 参考文献は収録対象外（ただし本文が引く先行研究の名称は本文中で触れた）。
- Figure 6 の各カラム下の個別スコア（F / V / Score）のうち本文に無いもの: 画像が小さく判読を確定できなかったため。本文に明記された 4 モデルの Score（93.0・6.0・40.0・15.8）と、9B の F=92.2・V=93.7 のみ収録。「p.8 の Figure 6 の GLM-5.3-Flash 等の F・V の個別値は判読不能」。
- Figure 1(d) の軸目盛り（100K, 1M, 10M, 30〜60）: 目盛りで、データ点の数値は本文と Table 2 に収録済み。
- Figure 1(c) の説明文中の「2×2」「Step-Gradient」等: 手法の説明として手法節に反映済み。
- Eq. 5 の ε（クリップ幅）の値、G・K・λ: 本文に値の記載がない。

## What it changes in the wiki

更新候補（詳細は writer-notes）:
- [[wiki/concepts/grpo]]: 実行検証つきゲート付き報酬 R=g(0.5F+0.5V) と、GRPO + 自己蒸留の併用（Interactive-SDPO）の事例、100 ステップ一致比較で +7.12 FS。
- [[wiki/concepts/supervised-fine-tuning]]: 検証ゲートの有無でデータ品質が Score に与える差（47.10 対 54.58）、5K から 32K へのスケール、エポック効果。
- [[wiki/concepts/vlm-architectures]]: 小型 VLM（Qwen3.5-4B / 9B）を実行検証つき後学習で強化した事例（Vision2Web L2 に関する主張）。
- 中華系モデルの比較値として GLM-5.3-Flash・Qwen3.8-Flash-Next・Qwen3.8-27B・DeepSeek-V4.1-Flash・Kimi-K2.5・MiMo-V2.6-Flash・Step-3.7-Flash のスコアが得られる（Table 2, Table 3）。
- 新規 concept 候補: オンポリシー自己蒸留（特権情報つき自己教師）、逆合成（Y→X）によるデータ構築。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/grpo]]
- [[wiki/concepts/supervised-fine-tuning]]
- [[wiki/concepts/vlm-architectures]]
- [[wiki/concepts/on-policy-distillation]]
- [[wiki/concepts/grpo-reward-functions]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]

> Full text: [[raw/papers/WebVibe_Multimodal_Interactive_Website_Generation_via_Reverse_Synthesis_and_Visual_Self_Distillation]]
