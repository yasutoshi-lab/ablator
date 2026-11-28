---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/EgoUseBench_Benchmarking_Computer_Use_Agents_under_Evolving_First_Person_Contexts.pdf
sidecar: raw/papers/EgoUseBench_Benchmarking_Computer_Use_Agents_under_Evolving_First_Person_Contexts.md
tags: [paper, benchmark, computer-use-agent, egocentric, wearable, multimodal-agent]
confidence: high
---

# EgoUseBench: Benchmarking Computer-Use Agents under Evolving First-Person Contexts

## Citation

- **タイトル**: EgoUseBench: Benchmarking Computer-Use Agents under Evolving First-Person Contexts
- **著者**: Yurun Chen, Biao Yi, Qihang Yu, Keting Yin, Shengyu Zhang（Zhejiang University）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（本文中に採択 venue の記載なし）
- **arXiv**: 2611.34466
- **URL**: https://arxiv.org/abs/2611.34466
- **OCR / 直読の記録**: OCR はレイアウトモード（GLM-OCR + PP-DocLayoutV3）で取得し、要直読 10 ページ（p.10, 18, 19, 21, 23, 25, 26, 28, 31, 32）を PDF 原本のページ画像と pdftotext で突き合わせた。補正は 2 点: p.32 Table S25 の DeepSeek の Wall-clock（Online）は OCR が重複行で 53.05 と誤っており原本は 55.05 (p.32, Table S25)。p.10 の Figure 5 の Δ ラベルと Figure 6 の各セグメント値は OCR に無く、原本から補った。p.19 Figure S1 と p.25 Figure S2 の図中数値も原本から補った。

## Summary

ARグラスなどのウェアラブルで得た一人称映像を手がかりに、エージェントがブラウザ操作を行う利用形態を Ego Use と定義し、その評価ベンチマーク EgoUseBench を提案した論文である。74 時間超の実録画から 693 タスク（Online Ego Use 293 件、Offline Ego Use 200 件、Computer-Use 200 件）を作り、一人称観測・ユーザー要求・ウェブサイト状態を別々に進行させ、要求が変わる Graft、新しい観測が入る Refresh、エージェントが質問する Clarify の 3 種の情報更新を扱う (p.1, p.2)。
6 モデルの平均成功率は Computer-Use 86.1%、Offline Ego Use 64.2%、Online Ego Use 63.4% で、Online は Computer-Use より相対 26.3% 低い (p.19, Section C.2)。
個別の結果では、新しい映像が以前の選択を無効にする場合（Refresh-Replace）で平均低下が最大となる。さらに、新しい正解を見つけても古い選択を消し忘れる失敗が目立つ (p.9, p.11)。
オープンウェイトのうち DeepSeek-V4.1-Flash は全体 62.5%、[[wiki/entities/kimi-k2-6|Kimi K2.6]] は 39.0%、qwen3.5-27b は 41.0% で、クローズドの GPT-6.1 Terra 87.0%、Gemini 3.8 Flash 76.0%、Doubao Seed 2.1 Pro 75.0% を下回った (p.7, Table 1)。

## Key claims

### 何が新しいか（核心）

- **Ego Use の定義**: 一人称観測から利用者の依頼を解釈してコンピュータ操作を行う枠組みを新たに定義した。論文の著者らは、知る限りこの定義は初めてと述べている (p.3)。
- **3 つのインタラクション設定の分離**: Computer-Use（明示的な指示のみ）、Offline Ego Use（実行前に録画済みの一人称映像を与える）、Online Ego Use（実行中に観測が逐次届き、ユーザー意図も変化する）。Offline と Online の違いは配信タイミングだけで、同じ 200 タスク・同じウェブサイト・同じ最終ゴールで比較する (p.2, p.8)。
- **非同期の状態進化（Asynchronous State Evolution）**: 一人称観測、ユーザー要求、ウェブサイト状態の 3 つを別々の状態として管理する。観測は固定間隔で再生され、要求は事前スケジュールで変わり、ウェブサイト状態はエージェントの操作で変わる (p.2)。
- **動的な情報更新（Dynamic Information Updates）**: Graft（要求の改訂）、Refresh（以前の判断を見直せる新しい観測）、Clarify（エージェント自身による追加情報の取得）の 3 機構。ユーザー起点の変化、環境の更新、エージェント起点の情報探索を表す (p.2)。
- **最終状態のみで採点**: 途中の失敗は、終了時までに直していれば減点しない。質問や submit も採点要件ではない (p.6)。
- **失敗の 3 課題への分類**: Context Grounding / Intent Continuity / Execution Adaptation の 3 課題で失敗軌跡を分類した (p.2, p.10)。

### 手法

#### タスク定義と更新の型

- 現在のウェブサイト状態を x、解決済みの要求を満たす状態の集合を G とする。新しい視覚証拠や改訂要求は、x を変えずに G を (x, G⁻) → (x, G⁺) と変える（式 1）(p.4)。
- **Refresh**: 要求文は固定のまま新しい映像が入る。Replace は以前の選択を無効にする映像、Retain は以前の選択が有効なまま残る映像 (p.4)。
- **Graft**: 要求自体が変わる。Refine は属性や数量の調整、Augment は要求の追加（以前の要求は維持）、Replace は選択の置換、Drop は要求の取り下げ (p.4)。
- **Clarify**: 利用者が意図した対象について複数の候補があり得る。Position は空間位置、Sequence は時間順、Variant は色やサイズなど見える属性で区別する。エージェントの質問に対する確認済みの返信が曖昧さを解消するが、返信はウェブサイト上の項目名を指さない (p.4)。
- 3 種のいずれでも、エージェントはステップ予算内に許容される最終状態へ到達しなければならない (p.4)。

#### タスク構築

- **設計**: Online Ego Use は 293 件で、Graft/Refresh/Clarify 単独が 200 件、組み合わせ（composite）が 93 件。マッチ比較用に Computer-Use 200 件、Offline Ego Use 200 件を作り、ウェブサイトと最終ゴールは固定する (p.4)。
- **元データ**: Ego2Web、CaptainCook4D、HD-EPIC、EgoOops、EgoLife、HoloAssist、EgoSchema の候補活動から構築する (p.4)。
- **作成規則**: Refresh は観察された変化を選び、文言を固定したまま後続の場面で答えが変わるかを確かめる。Graft は活動中の妥当な時点で特定の要求を編集する追加指示を書く。Clarify は複数の指示対象が成り立つ冒頭場面を選び、区別を解消する返答を書く。再生ウィンドウ全体を確認し、冒頭が要求を支えること、途中のフレームが後の証拠を先に見せないことを確かめる (p.4, p.5)。
- **対象の一致度**: 要求がウェブ上で何をどの制約で達成するかを定め、映像が指示対象を与える。候補検索には要求文だけを使い、検索結果がすべて同じ属性を持つ場合は検索を広げて、カタログだけでは属性が決まらないようにする (p.5)。
- **検証 (1) 許容される結果**: R0、R1 を初期・最終要求とし、凍結ウェブサイトの到達可能状態集合 X_site 上で G^(i) = {x ∈ X_site : x ⊨ R_i} とする（式 2）。許容状態は余分な選択なしに要求を満たすもの。Graft と Refresh は式 1 の両集合を検証し、初期ミスと更新後に無効化された選択を区別する。Clarify は解決済みの指示対象に対するゴールを検証する。公開リスティング情報で一致・不一致・証拠不足を区別する。コンパイラは検証済みの代替案とパッケージ同等性を実行可能なゴールとして符号化する。同等パッケージは合計数量に算入し、最小容量は各容器に適用する。採点は検証済み最終集合 G = G^(1) を使う (p.5)。
- **検証 (2) 情報ショートカット**: 答え集合の検証後、映像なし、あるいは目標を変える更新なしでタスクが解けるかを確認する。H を残りの入力で妥当な解釈の集合、G_h を解釈 h の許容状態とし、残りの入力が ∩_{h∈H} G_h の結果を特定できればショートカットがある。偶然の当たりはショートカットとみなさない。有効な答えがショートカットを作る場合は、その答えを保持し、要求を直すか別ソースを選ぶ (p.5)。
- **検証 (3) 独立レビュー**: 独立した Coding Agent が、提案された答えを見る前に解を記録し、答えの網羅性とショートカットを確認する。オフライン検査と開発実行で、採点情報の配信とウェブサイト実行がモデルの成否と無関係に動くことを検証する。未解決の意味上の問題は人手レビューに回す。Qwen3.5-Flash は開発とショートカットのスクリーニングに使い、報告対象のモデルとは別 (p.5)。
- **アノテーション**: 視覚的グラウンディングでは物理的な指示対象と解釈に必要な証拠を特定する。公開フレームで裏づけられる水準で物体の同一性・属性・動作・時間関係を指定し、具体的な商品同一性は一般的な色や形を超える識別証拠が必要。ソース上の出来事と作成した利用者要求は別々に注釈する (p.15)。Graft の追加指示は利用者の要求の妥当な変化、Refresh は後続の視覚証拠が許容選択を変えるか、Clarify の返信はウェブ項目名を挙げずに物理的指示対象を区別する (p.15)。
- **ウェブサイトの一致判定**: 公開カタログ内の妥当な代替案を検討する。許容エンティティは関連性・互換性の肯定的証拠が必要で、仕様の欠落は不適合の証拠ではなく未解決として扱う。チュートリアルの関連性は公開説明・チャプター・字幕・取得プレビューから確立し、ブランド・型番の制約は要求か視覚証拠に裏づけられる場合だけ残す (p.15)。
- **アノテーション検証**: 独立 Coding Agent が答えを見ずに解を記録し、答えの網羅性と情報ショートカットを確認する。Qwen3.5-Flash を使った開発実行（テキストのみのショートカットテストを含む）がモデル評価前のタスク改訂に反映された (p.15)。

#### インタラクティブ環境

- **ウェブサイト**: Amazon、YouTube、Google Maps のローカル模擬サイトで、検索・カート追加・動画や場所の保存などを行える。公開の商品・動画・場所情報を使い、検索は公開フィールドを BM25 で順位付けする。描画ページとエージェントが見る詳細は同じデータで、ソース注釈・回答ロール・評価ラベルは見せない。各エピソードは分離されたウェブサイト状態で始まり、対話中ずっと保持される (p.5)。
- **カタログ規模**: 商品エンティティ 11,660、動画エンティティ 16,389、場所エンティティ 289。許容代替案は検索結果上でマークされない (p.15)。
- **入力**: 各判断ステップで (1) 装着者周辺の一人称観測、(2) 現在のウェブページのスクリーンショットとアクセシビリティツリー、(3) 配信ステップ付きの元の文言のユーザーメッセージを受け取る。1 判断につき 1 つの JSON アクションを実行し、要素操作は現在のアクセシビリティツリーの ID を使う。実行ステップごとに録画がソース映像の 8 秒進み、モデルの遅延とは無関係。フレームは 1 fps でサンプルし、通常は 1 枚に 4 フレームをタイル化する。タスク固有の単一フレームレイアウトと画像サイズ上限はモデル・条件を通じて固定。エピソードは主評価で最大 20 判断ステップ、composite 評価で最大 30 ステップ (p.5)。
- **履歴の保持方式**: 後の判断に効く情報が以前の観測に含まれ得るため、配信済みバッチの表現を保持する（ストリーミングアシスタントの視覚履歴圧縮の先行研究に倣う）。すべての条件で冒頭バッチと直近 2 バッチはフルで保持する。古いバッチについて 3 方式を比較する。(1) Full: すべてのフレームを保持。(2) Compressed（既定）: 1 枚おき（0.5 fps）を同じレイアウトで保持。(3) Summarized: 古いバッチを、行動モデルが行動と一緒に生成した短いテキスト要約に置き換える。要約は該当バッチが直近ウィンドウを出た後にだけ使える。どの方式もタスク注釈でフレームを選ばない (p.6)。
- **配信**: 再生スケジュールが新情報の可用時刻を決め、エージェントが作業中かどうかが受け取り方を決める。(1) Concurrent change: 実行中に Graft の追加指示は確認済みの開始点を含むバッチと同時に届き、Refresh の変化は後続の場面と同時に届く。図 2 の追加指示はステップ 4 で届く。Refresh の変化後に行動する時間を与えるため、場面間の長い待ちは最後の 16 秒だけ残し、冒頭場面だけで変化が遅すぎるウィンドウは除外する。録画はループしない。(2) Wake-up change: 予定された Graft の追加指示より前にエージェントが終了した場合は待機状態に入り、追加指示が同じウェブサイト状態で実行を再開させる。待機はアクションステップを消費せず、スキップされたバッチは配信されずにログされる。後続の Refresh のフレームは終了済みエピソードを再開しない (p.6)。
- **質問**: Online の全タスク種別で質問が可能。Clarify の最初の質問は、次の判断前に確認済みの返信を返す。Graft と Refresh では追加のタスク情報を返さない。質問は判断ステップを消費する。返信は質問から生成せず固定なので、このインタフェースは質問の文面の質ではなく、エージェントが確認を求めるかを測る (p.6)。
- **アクションインタフェース**: 1 ステップは action 名と parameters を持つ JSON 1 個。Elements: click(bid, 任意で button/modifiers)、fill(bid, value)、press(bid, key_comb)、select_option(bid, options：単一または配列)、clear と hover（bid のみ）。Browser: scroll(delta_x, delta_y)、goto(url)、tab_focus(index)、go_back/go_forward/new_tab/tab_close（引数なし）、noop(任意の wait_ms：0〜1000、既定 1000)。Task control: ask_user(question)、wait（引数なし・ウェブ操作なしで再生を進める）、done(任意の text)。待機中の Graft 追加指示があれば配信ルールで実行が再開し得る (p.16, p.17)。
- **固定返信**: Clarify の最初の質問はタスクの固定返信を返す。Graft と Refresh では「Just what I asked for」を返し、繰り返しの質問には「I've already answered」を返す。質問は 1 判断ステップを消費し、返信は次の判断の前に使える。Computer-Use は要求が解決済みの要件を既に述べているため質問を無効にする (p.17)。
- **画像レンダリング**: 既定は 4 つのタイムスタンプ付きフレームを品質 85 の JPEG タイルにまとめる。主セットの 5 タスクは各ソースフレームを別画像として送り、7 タスクは最大タイル辺長を指定する。サイズ制限付きタイルは Lanczos で比例縮小し品質 85 で符号化する。これらはタスクごとに、モデル・Ego Use 設定・統制条件を通じて固定する。ウェブページのスクリーンショットは無変更。Compressed 履歴は古いバッチ内で 1 枚おきに保持し、同じタスク別レイアウトを使う (p.17)。

#### 評価と統計

- **成功判定**: x_T を終了時のウェブサイト状態（待機から再開した場合を含む）とし、正規化表現 N(x_T) を各検証済みゴールと比べる。N(x) は選択エンティティ・数量・必須フィールドを含み、表示順を無視し、登録済みのパッケージ同等物を要求単位に換算する。Success(x_T) = 1[∃g ∈ G : N(x_T) = N(g)]（式 3）。途中のミスは終了時までに直せば不利にならない。成功判定に clarification の質問や追加の submit は不要。成功率は有効な実行について計算し、基盤の失敗と終端証拠のない実行は別に報告する (p.6, p.7)。
- **更新への応答の分析**: 更新の実際の配信ステップを最初の選択と比べ、更新の前後のウェブサイト状態を調べる。これで最初の選択、改訂、保持された選択を分ける。Refresh Retain では有効な最終選択に点が入るが、スコアだけでは後続フレームを使ったかが分からない (p.7)。
- **評価者テスト**: 受理状態に統制付きの改変（必須内容の削除、無関係な内容の追加、必要数量の変更、旧い選択の保持）を加えると、別の許容代替に一致しない限り失敗する。検証済み代替案は、エンティティ順や登録済みパッケージ同等性の下でも有効。採点は終了時のウェブサイト状態を使い、終端証拠のない実行は採点対象から除く (p.16)。
- **統計**: 全体 SR は各タスクを等しく重みづける。ペア比較は必要な全条件で採点されたタスクを使う。元の録画内で平均を取ってから録画間で平均し、信頼区間は録画単位の 2,000 回ブートストラップ（seed 0）で求める。各タスクは条件ごとに 1 回実行（特記なき限り）。要求更新数の比較は再サンプル前に 3 回の平均を取る (p.18)。
- **適応率（AR）**: InterventionBench の条件付き比較に倣い、Offline で完了したタスクのうち Online でも成功した割合。P を Graft または Refresh の完全で有効な Offline/Online ペアの集合、o_i と n_i をペア i の Offline/Online 成功（0/1）として AR = Σ_{i∈P} o_i n_i / Σ_{i∈P} o_i（式 S1）。ペアは等重みで、分母ゼロは n/a。Offline 成功部分集合がモデル依存のため、AR は両設定の SR とペア結果の件数と併せて報告する。Clarify は指示対象の曖昧性解消として別に分析する (p.18)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 評価モデル（クローズド） | GPT-6.1 Terra、Gemini 3.8 Flash、Doubao Seed 2.1 Pro | (p.7, Table 1) |
| 評価モデル（オープンウェイト） | DeepSeek-V4.1-Flash（付録では DeepSeek-V4.1-Flash-1017 と表記）、Kimi K2.6、qwen3.5-27b | (p.7, Table 1) (p.18, Table S4) |
| 追加評価 | UI-TARS-1.5-7B（付録で報告） | (p.7) |
| インタフェース | 共通の BrowserGym アクションインタフェース | (p.7) |
| 主 Online 評価 | 異なる録画からの 200 タスク: Graft 142、Refresh 30、Clarify 28 | (p.7) |
| 実行回数 | 各タスクは条件ごとに 1 回、最大 20 判断ステップ | (p.7) |
| 履歴既定 | Compressed history（0.5 fps） | (p.6) |
| 主指標 | 成功率 SR（有効な実行のうち最終状態が式 3 を満たす割合）。ペア比較は ΔSR を 95% 信頼区間付きで報告 | (p.7) |
| 設定間比較 | 6 モデルの同一 200 タスクで Computer-Use / Offline / Online。クロスモデル平均は 6 モデルを等重み | (p.8) |
| Online 入力条件比較 | Terra、DeepSeek、Kimi の 3 モデル | (p.8) |
| 複合更新比較 | Gemini と DeepSeek の 2 モデル、93 タスク、30 ステップ予算 | (p.10) |
| 失敗分析 | Terra、DeepSeek、Kimi、qwen3.5-27b の失敗軌跡 604 件を gpt-6-luna が分析し、判定が確定しないものは人手で割り当て | (p.10) |
| qwen3.5-27b の実行 | 600 件の結果はすべて Qianwen を使用（1 タスク・1 設定につき 1 件）。以前の FP8 実行は実験アーカイブに残すが結果から除外 | (p.18) |
| 規模（パラメータ数・計算資源） | 論文にモデルのパラメータ数・GPU 構成・学習計算量の記載なし（評価のみで学習はしない）。qwen3.5-27b は Kimi K2.6 より総パラメータ数がかなり小さいと述べるのみ | (p.7) |

タスク品質の検証: 2 人の独立レビュアーが 40 件の層別タスク（主 32 件・composite 8 件）を確認し、両者が受理したのは 90% (p.7, p.16)。

#### Table S1: 主セットのソース別タスク数

| Source | Graft | Refresh | Clarify | Total |
|---|---|---|---|---|
| Ego2Web | 112 | 4 | 16 | 132 |
| CaptainCook4D | 23 | 4 | 1 | 28 |
| HD-EPIC | 5 | 13 | 10 | 28 |
| EgoOops | 1 | 4 | 1 | 6 |
| HoloAssist | 0 | 4 | 0 | 4 |
| EgoLife | 1 | 0 | 0 | 1 |
| EgoSchema | 0 | 1 | 0 | 1 |
| Total | 142 | 30 | 28 | 200 |

（p.15, Table S1）

- 主セット 200 件の内訳は、ショッピング 82、チュートリアル検索 117、場所ブックマーク 1 で、1 録画につき 1 タスク。Ego2Web と EgoSchema のクリップは Ego4D の親で録画を特定する (p.15)。
- composite セットは 93 録画から 93 タスクを追加（ショッピング 63、チュートリアル検索 30）。2 つの Online セットは 79 録画を共有し、録画は延べ 214。Computer-Use と Offline Ego Use は各 200 のマッチ版を追加し、ベンチマークは 693 タスクとなる (p.15)。

#### Table S3: タスク固有の画像レイアウトとサイズ制限（主セット）

Window は連続したソース映像区間、Frames は 1 fps 基準のフレーム数、Limit は最大タイル辺長（px）。

| Task | Window(s) | Frames | Limit |
|---|---|---|---|
| （4 フレームタイル＋サイズ制限）Tea strainer (0678) | 18-128 | 111 | 1280 |
| Skull mask (0622) | 5-164 | 160 | 1024 |
| Cutlery (1308) | 2548-2607 | 60 | 1280 |
| Chocolate dessert (0531) | 782-845 | 64 | 1280 |
| Spice refill (1601) | 504-565 | 62 | 1536 |
| Pan utensil (retain-08) | 709.17-741.80 | 33 | 1280 |
| Carrot soup (0509) | 13-76 | 64 | 1280 |
| （個別ソースフレーム）Kitchen items (2802) | 20-87.5 | 68 | n/a |
| Workbench tool (2702) | 0-78 | 79 | n/a |
| Bedding guide (c-131) | 61-179.5 | 119 | n/a |
| Surface cleaning (c-64) | 10-84 | 75 | n/a |
| Cooking and hair care (r-68) | 20-179 | 160 | n/a |

（p.17, Table S3）

#### 入力バリアント（設定間の揃え方）

- Computer-Use の要求は、ウェブサイトの答え識別子やアクション列なしに最終要件を述べる。Offline Ego Use は同じ確認済み録画ウィンドウを実行前に与える。Graft の発話は文言・順序・ソース時間参照を保つ。Refresh は元の要求を保つ。両 Ego Use 設定は曖昧な Clarify 要求と質問起動の返信を保つ。全設定で同じウェブサイト・初期状態・許容最終結果を使う (p.17)。
- Cued + facts 条件は、Refresh 全 30 タスクで変化バッチの全フレームに照らして検証した説明を使う。説明は見える物体・属性・動作に関するもので、将来の証拠・ウェブサイト上の答え・選択の改訂指示を含まない。3 つの Cue 条件は同じ画像と要求を使い、Replace 15 件と Retain 15 件はモデル評価前に選んだ。説明は変化バッチと同時に配信され、終了済みの Refresh エピソードを再開しない。この比較には、視覚的な説明とテキストの注意喚起の両方の効果が含まれる (p.17)。

### 主結果

#### RQ1: Online タスク完了（Table 1）

Overall の SR は 39.0% から 87.0% の範囲で、Terra が 3 つのタスク種別すべてで首位。多くのモデルで Graft が Refresh より高い。Clarify では、全体 SR が低いにもかかわらず qwen3.5-27b が DeepSeek を上回る。qwen3.5-27b の全体 41.0% は、総パラメータ数がずっと大きい Kimi K2.6 の 39.0% に近い (p.7)。

| Model（タスク数） | Refine (73) | Augment (47) | Replace (14) | Drop (8) | Refresh Replace (15) | Refresh Retain (15) | Position (12) | Sequence (11) | Variant (5) | Overall (200) |
|---|---|---|---|---|---|---|---|---|---|---|
| **クローズド** | | | | | | | | | | |
| GPT-6.1 Terra | 86.3 | 89.4 | 92.9 | 100.0 | 86.7 | 80.0 | 75.0 | 90.9 | 80.0 | 87.0 |
| Gemini 3.8 Flash | 72.6 | 78.7 | 78.6 | 87.5 | 73.3 | 80.0 | 75.0 | 81.8 | 60.0 | 76.0 |
| Doubao Seed 2.1 Pro | 76.7 | 76.6 | 85.7 | 87.5 | 53.3 | 73.3 | 66.7 | 72.7 | 80.0 | 75.0 |
| **オープンウェイト** | | | | | | | | | | |
| DeepSeek-V4.1-Flash | 69.9 | 59.6 | 85.7 | 87.5 | 53.3 | 33.3 | 41.7 | 54.5 | 60.0 | 62.5 |
| Kimi K2.6 | 39.7 | 38.3 | 57.1 | 50.0 | 6.7 | 46.7 | 16.7 | 63.6 | 40.0 | 39.0 |
| qwen3.5-27b | 37.0 | 34.0 | 50.0 | 62.5 | 26.7 | 46.7 | 58.3 | 54.5 | 60.0 | 41.0 |

列の上位見出し: Refine〜Drop が Graft、Refresh Replace と Retain が Refresh、Position〜Variant が Clarify。（p.7, Table 1）

##### Table S4: 成功数と全体 SR の 95% 信頼区間（Table 1 の裏づけ）

| Model | Graft | Refresh | Clarify | Overall 95% CI (%) |
|---|---|---|---|---|
| GPT-6.1 Terra | 126/142 | 25/30 | 23/28 | [82.0, 91.5] |
| Gemini 3.8 Flash | 108/142 | 23/30 | 21/28 | [70.0, 81.5] |
| Doubao Seed 2.1 Pro | 111/142 | 19/30 | 20/28 | [69.0, 80.5] |
| DeepSeek-V4.1-Flash-1017 | 98/142 | 13/30 | 14/28 | [55.5, 69.0] |
| Kimi K2.6 | 59/142 | 8/30 | 11/28 | [32.0, 46.0] |
| qwen3.5-27b | 55/142 | 11/30 | 16/28 | [34.5, 48.0] |
| UI-TARS-1.5-7B | 0/142 | 0/30 | 0/28 | [0.0, 0.0] |

（p.18, Table S4）各モデルは 200 の Online タスクすべてで採点結果を持つ (p.18)。検算: Terra の (126+25+23)/200 = 87.0%、Kimi の (59+8+11)/200 = 39.0% は Table 1 と一致。

**UI-TARS-1.5-7B**: 共通の JSON アクションインタフェースの下で、3 つの設定すべて（Table S8）で成功は 0。トレースには未対応のアクション名、無効な要素識別子、不正な形式の応答が含まれ、Computer-Use でも同様。600 エピソードすべてが採点済みの終端状態を持つ。うち 36 件は出力上限なしの JSON オブジェクトデコード、564 件は API による JSON デコード強制なしの 512 トークン出力上限を使う。どちらも同じアクション形式を要求する。この結果はネイティブ UI-TARS アダプタではなく共有インタフェースに関するもので、本文の失敗分析とは別に報告される (p.18)。

#### RQ2: インタラクション設定の比較（Table 2、Figure 4）

Figure 4a は、6 モデルすべてで両 Ego Use 設定が Computer-Use に及ばず、2 つの Ego Use 設定の平均成功率は近いことを示す。Computer-Use に対し、Graft は両 Ego Use 設定で 3 種のうち平均低下が最小。Clarify-Position は両設定で全サブタイプ中最大の低下を示す。録画全体を与えても、エージェントは空間参照がどの物体を指すかを決める必要がある (p.9)。

Offline から Online への変化では、Refresh-Replace の平均低下が最大で、4 モデルが悪化し、改善したモデルはない。Graft-Replace は平均で改善する。この対比は、視覚によって駆動される改訂が加える難しさを示す。エージェントは新しい要求なしに、新しい観測から以前の選択が合わなくなったことを認識しなければならない。Clarify-Position は平均の改善が最大で、他の箇所の損失を相殺している (p.9)。

| Model | Setting | Refine | Augment | Replace | Drop | Refresh Replace | Refresh Retain | Position | Sequence | Variant | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Terra | Computer-Use | 89.0 | 95.7 | 92.9 | 100.0 | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 94.0 |
| Terra | Offline | 89.0 | 89.4 | 78.6 | 100.0 | 86.7 | 60.0 | 66.7 | 81.8 | 60.0 | 84.0 |
| Terra | Online | 86.3 | 89.4 | 92.9 | 100.0 | 86.7 | 80.0 | 75.0 | 90.9 | 80.0 | 87.0 |
| Gemini | Computer-Use | 83.6 | 85.1 | 100.0 | 100.0 | 93.3 | 93.3 | 100.0 | 100.0 | 100.0 | 89.5 |
| Gemini | Offline | 79.5 | 74.5 | 85.7 | 75.0 | 80.0 | 66.7 | 58.3 | 81.8 | 80.0 | 76.5 |
| Gemini | Online | 72.6 | 78.7 | 78.6 | 87.5 | 73.3 | 80.0 | 75.0 | 81.8 | 60.0 | 76.0 |
| Doubao | Computer-Use | 87.7 | 93.6 | 92.9 | 100.0 | 93.3 | 93.3 | 91.7 | 100.0 | 100.0 | 92.0 |
| Doubao | Offline | 83.6 | 78.7 | 85.7 | 75.0 | 86.7 | 66.7 | 25.0 | 63.6 | 80.0 | 76.5 |
| Doubao | Online | 76.7 | 76.6 | 85.7 | 87.5 | 53.3 | 73.3 | 66.7 | 72.7 | 80.0 | 75.0 |
| DeepSeek | Computer-Use | 83.6 | 87.2 | 92.9 | 100.0 | 86.7 | 93.3 | 100.0 | 100.0 | 100.0 | 89.0 |
| DeepSeek | Offline | 71.2 | 61.7 | 64.3 | 87.5 | 60.0 | 46.7 | 66.7 | 72.7 | 60.0 | 66.0 |
| DeepSeek | Online | 69.9 | 59.6 | 85.7 | 87.5 | 53.3 | 33.3 | 41.7 | 54.5 | 60.0 | 62.5 |
| Kimi | Computer-Use | 72.6 | 74.5 | 85.7 | 87.5 | 73.3 | 73.3 | 83.3 | 100.0 | 100.0 | 77.5 |
| Kimi | Offline | 41.1 | 44.7 | 57.1 | 25.0 | 26.7 | 33.3 | 16.7 | 72.7 | 20.0 | 40.5 |
| Kimi | Online | 39.7 | 38.3 | 57.1 | 50.0 | 6.7 | 46.7 | 16.7 | 63.6 | 40.0 | 39.0 |
| qwen3.5-27b | Computer-Use | 69.9 | 70.2 | 78.6 | 62.5 | 73.3 | 80.0 | 91.7 | 90.9 | 100.0 | 74.5 |
| qwen3.5-27b | Offline | 39.7 | 42.6 | 35.7 | 87.5 | 26.7 | 46.7 | 25.0 | 54.5 | 40.0 | 41.5 |
| qwen3.5-27b | Online | 37.0 | 34.0 | 50.0 | 62.5 | 26.7 | 46.7 | 58.3 | 54.5 | 60.0 | 41.0 |

列の上位見出し: Refine〜Drop が Graft、Refresh Replace/Retain が Refresh、Position〜Variant が Clarify。サブタイプ件数は Table 1 参照。（p.8, Table 2）

6 モデルを等重みにした平均 SR は Computer-Use 86.1%、Offline 64.2%、Online 63.4%。Online の相対低下は Computer-Use から 26.3%、Offline から 1.2%（丸め前の平均で計算）(p.19, Section C.2)。検算（Table 2 の Overall 6 値の平均）: Computer-Use 86.08、Offline 64.17、Online 63.42 で、相対低下 26.33% と 1.17% となり一致。

##### Figure 4b / Table S22 前半: タスクあたりの総トークン（千）

| Model | Computer-Use | Offline | Online | Δ(%)（Offline→Online） |
|---|---|---|---|---|
| Terra | 126.3 | 433.0 | 298.5 | -31.0 |
| Gemini | 179.7 | 512.2 | 317.6 | -38.0 |
| Doubao | 105.3 | 394.3 | 250.1 | -36.6 |
| DeepSeek | 178.2 | 347.3 | 290.2 | -16.4 |
| Kimi | 84.2 | 328.3 | 226.8 | -30.9 |
| qwen3.5-27b | 132.6 | 425.5 | 288.6 | -32.2 |

（p.8, Figure 4b）成功・失敗の全実行の平均。Online は Offline より 16.4% から 38.0% 少ないトークンを使い、観測の段階的配信と圧縮した視覚履歴と整合する (p.9)。検算: Terra は 298.5/433.0 − 1 = −31.1% で、表の −31.0 は丸め前の値によるもの。

##### Table S6: 3 設定のマッチ比較（6 モデル）

SR と AR は %。Δ1 は Offline − Computer-Use、Δ2 は Online − Offline。各モデル 200 の完全なタスク三つ組（Graft 142、Refresh Replace 15、Refresh Retain 15、Clarify 28、200 録画）を持つ (p.20)。

| Model | 指標 | Graft | Refresh Replace | Refresh Retain | Clarify |
|---|---|---|---|---|---|
| GPT-6.1 Terra | Computer-Use | 92.3 | 93.3 | 100.0 | 100.0 |
| GPT-6.1 Terra | Offline Ego Use | 88.7 | 86.7 | 60.0 | 71.4 |
| GPT-6.1 Terra | Online Ego Use | 88.7 | 86.7 | 80.0 | 82.1 |
| GPT-6.1 Terra | Δ1 | -3.5 | -6.7 | -40.0 | -28.6 |
| GPT-6.1 Terra | Δ2 | 0.0 | 0.0 | +20.0 | +10.7 |
| GPT-6.1 Terra | AR | 96.8 | 92.3 | 100.0 | n/a |
| Gemini 3.8 Flash | Computer-Use | 86.6 | 93.3 | 93.3 | 100.0 |
| Gemini 3.8 Flash | Offline Ego Use | 78.2 | 80.0 | 66.7 | 71.4 |
| Gemini 3.8 Flash | Online Ego Use | 76.1 | 73.3 | 80.0 | 75.0 |
| Gemini 3.8 Flash | Δ1 | -8.5 | -13.3 | -26.7 | -28.6 |
| Gemini 3.8 Flash | Δ2 | -2.1 | -6.7 | +13.3 | +3.6 |
| Gemini 3.8 Flash | AR | 85.6 | 91.7 | 100.0 | n/a |
| Doubao Seed 2.1 Pro | Computer-Use | 90.8 | 93.3 | 93.3 | 96.4 |
| Doubao Seed 2.1 Pro | Offline Ego Use | 81.7 | 86.7 | 66.7 | 50.0 |
| Doubao Seed 2.1 Pro | Online Ego Use | 78.2 | 53.3 | 73.3 | 71.4 |
| Doubao Seed 2.1 Pro | Δ1 | -9.2 | -6.7 | -26.7 | -46.4 |
| Doubao Seed 2.1 Pro | Δ2 | -3.5 | -33.3 | +6.7 | +21.4 |
| Doubao Seed 2.1 Pro | AR | 89.7 | 53.8 | 100.0 | n/a |
| DeepSeek-V4.1-Flash-1017 | Computer-Use | 86.6 | 86.7 | 93.3 | 100.0 |
| DeepSeek-V4.1-Flash-1017 | Offline Ego Use | 68.3 | 60.0 | 46.7 | 67.9 |
| DeepSeek-V4.1-Flash-1017 | Online Ego Use | 69.0 | 53.3 | 33.3 | 50.0 |
| DeepSeek-V4.1-Flash-1017 | Δ1 | -18.3 | -26.7 | -46.7 | -32.1 |
| DeepSeek-V4.1-Flash-1017 | Δ2 | +0.7 | -6.7 | -13.3 | -17.9 |
| DeepSeek-V4.1-Flash-1017 | AR | 84.5 | 55.6 | 71.4 | n/a |
| Kimi K2.6 | Computer-Use | 75.4 | 73.3 | 73.3 | 92.9 |
| Kimi K2.6 | Offline Ego Use | 43.0 | 26.7 | 33.3 | 39.3 |
| Kimi K2.6 | Online Ego Use | 41.5 | 6.7 | 46.7 | 39.3 |
| Kimi K2.6 | Δ1 | -32.4 | -46.7 | -40.0 | -53.6 |
| Kimi K2.6 | Δ2 | -1.4 | -20.0 | +13.3 | 0.0 |
| Kimi K2.6 | AR | 68.9 | 25.0 | 100.0 | n/a |
| qwen3.5-27b | Computer-Use | 70.4 | 73.3 | 80.0 | 92.9 |
| qwen3.5-27b | Offline Ego Use | 43.0 | 26.7 | 46.7 | 39.3 |
| qwen3.5-27b | Online Ego Use | 38.7 | 26.7 | 46.7 | 57.1 |
| qwen3.5-27b | Δ1 | -27.5 | -46.7 | -33.3 | -53.6 |
| qwen3.5-27b | Δ2 | -4.2 | 0.0 | 0.0 | +17.9 |
| qwen3.5-27b | AR | 63.9 | 50.0 | 85.7 | n/a |

（p.20, Table S6。上位見出し Refresh は Replace と Retain の 2 列にかかる。表中の Δ は論文の丸め前の値で計算されており、表示された SR 同士の差と 0.1 ずれることがある。例: Terra の Graft Δ1 は 88.7 − 92.3 = −3.6 だが表は −3.5）

##### Table S7: Offline と Online のペア結果（タスク種別別）

S/F は Offline 成功・Online 失敗。Graft と Refresh では AR の分母は S/S + S/F。各モデル 200 の完全ペア (p.20)。

| Model | Type | S/S | S/F | F/S | F/F |
|---|---|---|---|---|---|
| Terra | Graft | 122 | 4 | 4 | 12 |
| Terra | Refresh: Replace | 12 | 1 | 1 | 1 |
| Terra | Refresh: Retain | 9 | 0 | 3 | 3 |
| Terra | Clarify | 20 | 0 | 3 | 5 |
| Gemini | Graft | 95 | 16 | 13 | 18 |
| Gemini | Refresh: Replace | 11 | 1 | 0 | 3 |
| Gemini | Refresh: Retain | 10 | 0 | 2 | 3 |
| Gemini | Clarify | 17 | 3 | 4 | 4 |
| Doubao | Graft | 104 | 12 | 7 | 19 |
| Doubao | Refresh: Replace | 7 | 6 | 1 | 1 |
| Doubao | Refresh: Retain | 10 | 0 | 1 | 4 |
| Doubao | Clarify | 11 | 3 | 9 | 5 |
| DeepSeek | Graft | 82 | 15 | 16 | 29 |
| DeepSeek | Refresh: Replace | 5 | 4 | 3 | 3 |
| DeepSeek | Refresh: Retain | 5 | 2 | 0 | 8 |
| DeepSeek | Clarify | 13 | 6 | 1 | 8 |
| Kimi | Graft | 42 | 19 | 17 | 64 |
| Kimi | Refresh: Replace | 1 | 3 | 0 | 11 |
| Kimi | Refresh: Retain | 5 | 0 | 2 | 8 |
| Kimi | Clarify | 10 | 1 | 1 | 16 |
| qwen3.5-27b | Graft | 39 | 22 | 16 | 65 |
| qwen3.5-27b | Refresh: Replace | 2 | 2 | 2 | 9 |
| qwen3.5-27b | Refresh: Retain | 6 | 1 | 1 | 7 |
| qwen3.5-27b | Clarify | 9 | 2 | 7 | 10 |

（p.20, Table S7）

##### Table S8: qwen3.5-27b と UI-TARS の設定別結果

| Model | Computer-Use | Offline Ego Use | Online Ego Use |
|---|---|---|---|
| qwen3.5-27b | 74.5 (149/200) | 41.5 (83/200) | 41.0 (82/200) |
| UI-TARS-1.5-7B | 0.0 (0/200) | 0.0 (0/200) | 0.0 (0/200) |

（p.21, Table S8）

##### Table S9: ペア SR 差（%）と 95% 録画単位ブートストラップ区間

n は異なる録画からの完全なタスクペア数。(p.21, Table S9。原本画像で確認)

| 比較 | Model | n | Δ | 95% CI |
|---|---|---|---|---|
| Offline − Computer-Use | Doubao | 200 | -15.5 | [-22.0, -8.5] |
| Offline − Computer-Use | Terra | 200 | -10.0 | [-16.0, -4.0] |
| Offline − Computer-Use | Gemini | 200 | -13.0 | [-19.0, -7.0] |
| Offline − Computer-Use | DeepSeek | 200 | -23.0 | [-30.5, -16.0] |
| Offline − Computer-Use | Kimi | 200 | -37.0 | [-45.0, -28.5] |
| Offline − Computer-Use | qwen3.5-27b | 200 | -33.0 | [-41.5, -24.0] |
| Online − Offline | Doubao | 200 | -1.5 | [-7.5, 4.5] |
| Online − Offline | Terra | 200 | +3.0 | [-1.0, 7.0] |
| Online − Offline | Gemini | 200 | -0.5 | [-7.0, 5.5] |
| Online − Offline | DeepSeek | 200 | -3.5 | [-10.0, 3.0] |
| Online − Offline | Kimi | 200 | -1.5 | [-8.5, 5.0] |
| Online − Offline | qwen3.5-27b | 200 | -0.5 | [-7.5, 6.5] |
| Arrival: Wake-up − Concurrent | Terra | 98 | -8.2 | [-15.3, -2.0] |
| Arrival: Wake-up − Concurrent | DeepSeek | 98 | -20.4 | [-30.6, -10.2] |
| Arrival: Wake-up − Concurrent | Kimi | 98 | -15.3 | [-26.5, -4.1] |

Offline − Computer-Use の 6 区間はすべて 0 を含まず、Online − Offline の 6 区間はすべて 0 を含む（上表の区間から確認）。

近い SR の裏で、成功するタスクの顔ぶれが入れ替わる。例えば qwen3.5-27b は Offline で 83 タスク、Online で 82 タスクに成功するが、200 タスク中 53 タスクで結果が変わる。Figure S1 はその近い値の裏にある 27 件の損失と 26 件の獲得を示す。Kimi も同様のパターンで、23 件の損失と 20 件の獲得。Graft と Refresh のタスクでは、両モデルとも Offline の成功の 70% 未満しか保てない (p.19, Section C.2)。

##### Figure S1: Offline から Online への ペア結果（200 タスク/モデル、タスク件数）

| Model | Lost（Offline 成功→Online 失敗） | Gained（Offline 失敗→Online 成功） | Net ΔSR (%) |
|---|---|---|---|
| Terra | -5 | +11 | +3.0 |
| Gemini | -20 | +19 | -0.5 |
| Doubao | -21 | +18 | -1.5 |
| DeepSeek | -27 | +20 | -3.5 |
| Kimi | -23 | +20 | -1.5 |
| qwen3.5-27b | -27 | +26 | -0.5 |

（p.19, Figure S1。原本画像と pdftotext で確認。Net ΔSR は Table S9 の Online − Offline と一致）

#### RQ3: Online 入力条件（Table 3）

Terra、DeepSeek、Kimi を、更新の配信方式（Arrival）、視覚履歴の表現（Retention）、場面変化の情報（Cue）の 3 条件で比較する。各比較は条件間で同じタスクを使う。再生ペース（決定ステップあたりに進むソース映像の長さ）の比較は補足資料にある (p.8)。

**(a) Arrival（Graft 98 タスク）**

| Model | Concurrent | Wake-up |
|---|---|---|
| Terra | 89.8 | 81.6 |
| DeepSeek | 73.5 | 53.1 |
| Kimi | 44.9 | 29.6 |

**(b) Retention（47 タスク）**

| Model | Full | Compressed | Summarized |
|---|---|---|---|
| Terra | 85.1 | 89.4 | 85.1 |
| DeepSeek | 57.4 | 63.8 | 48.9 |
| Kimi | 42.6 | 36.2 | 48.9 |

**(c) Cue（Refresh 30 タスク）**

| Model | Silent | Cued | Cued+facts |
|---|---|---|---|
| Terra | 83.3 | 86.7 | 86.7 |
| DeepSeek | 43.3 | 50.0 | 56.7 |
| Kimi | 26.7 | 26.7 | 30.0 |

（p.8, Table 3。OCR で (b)(c) の表見出しが崩れていたため、Table S10・S11・S12 の件数から再計算して値を確認。表中の網掛けによる既定条件の指定は OCR に残らず未確認。本文が述べる既定は Compressed history のみ）

- **Arrival**: 3 モデルすべてで Concurrent の SR が高い。最大差は DeepSeek の 73.5% 対 53.1%。DeepSeek が Concurrent で成功し Wake-up で失敗するタスクの多くでは、有効な新しい答えを見つけるが古い選択を残している (p.9)。
- **Retention**: 視覚履歴が多いほど成功が安定して上がるわけではない。Compressed は Terra と DeepSeek で最高、Summarized は Kimi で最高。補足のトレースは、元のフレームが取り除かれた後で、欠落または不正確な要約が後の訂正を妨げることを示す (p.9)。
- **Cue**: Cued は Silent に場面変化の警告を足し、Cued + facts は検証済みの場面説明も加える。警告は SR をわずかに改善するか同等に保つ。説明は DeepSeek と Kimi の全体でさらなる改善をもたらすが、誤りも持ち込み得る。Cued と比べ、DeepSeek は Replace で改善するが Retain で悪化し、要求された物ではなく新しく見えた物を選ぶことがある (p.9)。

##### Table S10: Arrival のペア結果（98 タスク/モデル）

| Model | Both | Concurrent only | Wake-up only | Neither |
|---|---|---|---|---|
| Terra | 78 | 10 | 2 | 8 |
| DeepSeek | 46 | 26 | 6 | 20 |
| Kimi | 20 | 24 | 9 | 45 |

（p.21, Table S10）

Concurrent が成功し Wake-up が失敗する場合、エージェントは有効な新しい答えを見つけながら古い選択を残すことが多い。許容される全最終結果を確認すると、完全な新しい答えに余分な項目が加わっているペアは Terra で 10 件中 5、DeepSeek で 26 件中 20、Kimi で 24 件中 11。余分な項目の少なくとも 1 つが追加指示より前に選ばれ終了時にも残っているのは、それぞれ 5、19、11 ペア (p.21)。

例: Wake-up 下の DeepSeek は、利用者がアイロンの使い方のチュートリアルを頼む前に T シャツのアイロンがけレッスンを保存する。ステップ 9 で適切なチュートリアルを保存するが、最初のレッスンを外さずステップ 10 で終了する。Concurrent では操作チュートリアルだけを保存して成功する (p.21)。

Wake-up は更新後の判断ステップを減らす。平均配信ステップは Concurrent で 2.49、Wake-up で Terra 8.50、DeepSeek 8.09、Kimi 7.18。上の例では DeepSeek はステップが残ったまま終了する (p.21)。

また、Gemini では 142 件の Graft 追加指示がすべて届き、SR は実行中配信（n=116）で 77.6%、待機後の配信（n=26）で 69.2% (p.18)。

##### Table S11: Retention の成功数（有効な実行のうち、Graft 34・Refresh Replace 9・Refresh Retain 4）

| Model | History | Graft | Replace | Retain |
|---|---|---|---|---|
| Terra | Full | 30/34 | 6/9 | 4/4 |
| Terra | Compressed | 30/34 | 8/9 | 4/4 |
| Terra | Summarized | 28/34 | 8/9 | 4/4 |
| DeepSeek | Full | 22/34 | 3/9 | 2/4 |
| DeepSeek | Compressed | 23/34 | 5/9 | 2/4 |
| DeepSeek | Summarized | 18/34 | 3/9 | 2/4 |
| Kimi | Full | 18/34 | 1/9 | 1/4 |
| Kimi | Compressed | 14/34 | 1/9 | 2/4 |
| Kimi | Summarized | 19/34 | 2/9 | 2/4 |

（p.22, Table S11）各タスクには、冒頭の後に、更新またはステップ上限までに直近履歴ウィンドウを出る確認済みバッチがある。各モデル・条件で、エピソードの 97.9% から 100.0% がこの古いバッチがウィンドウを出る点に到達する (p.21, p.22)。

Summarized 条件では、エージェントがバッチが見えている間に説明を書き、古い画像が取り除かれた後でその説明を使う。最終モデルリクエストで、古いバッチの説明が少なくとも 1 つ欠けているのは、Terra で 0/47、DeepSeek で 36/47、Kimi で 41/47 エピソード。該当する最終リクエストの説明は、Terra が 314 件の利用可能とゼロの欠落、DeepSeek が 165 件の利用可能と 121 件の欠落、Kimi が 83 件の利用可能と 160 件の欠落。したがって Summarized 履歴の性能には、要求された記憶をエージェントが構築する能力が含まれる (p.22)。

事例: 要約は、元のフレームが取り除かれた後も初期の誤読を保存し得る。DeepSeek の要約は、映像でエンドウ豆を水差しに注ぐ場面を「暗い緑の葉」と記述する。Summarized 履歴ではホウレンソウを探し続け、どちらのレシピも保存しない。Full 履歴ではステップ 9 でエンドウ豆に切り替え、要求された 2 つのレシピを保存する。Kimi の寝具のペアでは、Full と Compressed の両方が有効な掛け布団カバーのレッスンを見つけるが、Compressed は以前の枕カバーのレッスンをプレイリストに残す。ここでの誤りは、新しい対象を見つけた後の保存リストの更新にある (p.22)。

また、Summarized は 3 モデルすべてで Full より少ない入力トークンを使うが、DeepSeek は Summarized の方が時間がかかる (p.29)。

##### Table S12: Cue の結果（30 タスク/モデル/条件）

Success は最終状態の成功数、Received は視覚更新を受け取ったエピソード数。

| Model | Condition | Success | Received |
|---|---|---|---|
| Terra | Silent | 25 | 30 |
| Terra | Cued | 26 | 30 |
| Terra | Cued + facts | 26 | 29 |
| DeepSeek | Silent | 13 | 27 |
| DeepSeek | Cued | 15 | 28 |
| DeepSeek | Cued + facts | 17 | 28 |
| Kimi | Silent | 8 | 26 |
| Kimi | Cued | 8 | 27 |
| Kimi | Cued + facts | 9 | 27 |

（p.23, Table S12）

##### Table S13: Cue のペア差（%）と 95% 録画単位ブートストラップ区間

| Model | 区分 | Cued − Silent | Cued + facts − Cued |
|---|---|---|---|
| Terra | Overall (n=30) | +3.3 [0.0, 10.0] | 0.0 [-13.3, 13.3] |
| Terra | Replace (n=15) | +6.7 [0.0, 20.0] | -13.3 [-33.3, 0.0] |
| Terra | Retain (n=15) | 0.0 [0.0, 0.0] | +13.3 [0.0, 33.3] |
| DeepSeek | Overall (n=30) | +6.7 [-10.0, 23.3] | +6.7 [-13.3, 23.4] |
| DeepSeek | Replace (n=15) | -20.0 [-40.0, 0.0] | +33.3 [13.3, 53.3] |
| DeepSeek | Retain (n=15) | +33.3 [13.3, 60.0] | -20.0 [-40.0, 0.0] |
| Kimi | Overall (n=30) | 0.0 [-13.3, 13.3] | +3.3 [-6.7, 16.7] |
| Kimi | Replace (n=15) | +13.3 [0.0, 33.3] | -6.7 [-20.0, 0.0] |
| Kimi | Retain (n=15) | -13.3 [-33.3, 0.0] | +13.3 [0.0, 33.3] |

（p.23, Table S13。原本画像で確認）

Cue の補足観察 (p.22, p.23):

- Retain の 135 エピソードすべてで状態の証拠が完全にあり、更新前に正しい選択を持つものはゼロ。このため、既存の正しい選択を誤って変えるケースの対象観測はない。
- DeepSeek の Cued から Cued + facts への 5 件の改善はすべて Replace、3 件の悪化はすべて Retain。麺レシピの例では、Cued でビーフンのレシピを保存するが、Cued + facts では説明が装着者が黄色い麺を野菜に加えると述べるため、卵麺の炒め物を検索して有効なレシピを保存する。シャツの例では、Cued で青白のシャツを対象のまま保つが、Cued + facts では説明が、そのシャツを脇に置き赤黒のシャツを持ち上げると述べるため、視覚変化は利用者が尋ねたシャツを変えないのに赤黒のシャツに切り替える。
- 効果はモデル間で一様でない。Terra は掃除用クロスの Retain タスクで逆方向に動く。Cued は後に現れた橙のクロスを選ぶが、Cued + facts は有効な白黄のクロスに戻る。Kimi は Cued + facts で Retain を 2 件獲得し Replace を 1 件失う。
- 手がかりは、配信前に終了する実行を助けられない。Terra のツナレシピの Cued + facts 実行は、ステップ 12 の更新の前のステップ 5 で終了するが、Cued 実行は更新を受けて成功する。したがってペア SR の対比には、配信された証拠の使い方と、実行がそれを受け取るまで続くかの両方が含まれる。

#### RQ4: 複合更新（Table 4、Figure 5）

Gemini と DeepSeek を、Graft・Refresh・Clarify を 4 通りに組み合わせた 93 タスクで比較する。両モデルは同じタスク・ウェブサイト・観測ウィンドウ・更新時刻・30 ステップ予算を使う。Gemini の全体 SR は 77.4%、DeepSeek は 40.9%。補足のトレースは、エージェントが新情報に反応しつつ以前の決定を未解決のままにする様子を示す。最初の指示対象を解決せずに新しく現れた項目を選ぶことがあり、改訂された目標を探しながら古い選択を保持することがある (p.10)。

| Combination | Tasks | Gemini | DeepSeek |
|---|---|---|---|
| Refresh + Graft | 25 | 76.0 | 56.0 |
| Clarify + Graft | 25 | 92.0 | 44.0 |
| Clarify + Refresh | 21 | 61.9 | 23.8 |
| Clarify + Refresh + Graft | 22 | 77.3 | 36.4 |
| Overall | 93 | 77.4 | 40.9 |

（p.10, Table 4。検算: Gemini の 72/93 = 77.4%、DeepSeek の 38/93 = 40.9%）

**Figure 5: 要求更新を増やす対照（46 ペア・3 回実行）**: 動画・ウェブサイト・確認ルール・最終ゴール・最終更新の予定時刻・ステップ予算は固定する。25 ペアでは 2 つの要求を後の予定時刻にまとめ（Merge）、21 ペアでは中間の要求を挿入する（Insertion）。挿入は全比較で平均 SR を変えないか上げる。2 つの要求を分けると助けにも害にもなる。追加の要求は以前の選択の訂正を促し得るが、誤った対象に適用されることもある。差が実行間で逆転することもある。したがって要求更新の増加は、必ずしもタスクを難しくしない (p.10)。

| 方向 | 組合せ | Gemini Δ | DeepSeek Δ |
|---|---|---|---|
| Merge | C+G | +10.0 | -6.7 |
| Merge | R+G | +5.6 | +16.7 |
| Merge | C+R+G | +7.4 | -11.1 |
| Insertion | C+G | 0.0 | +4.8 |
| Insertion | R+G | +4.8 | +9.5 |
| Insertion | C+R+G | 0.0 | +4.8 |

（p.10, Figure 5。Δ は「更新が多い方 − 少ない方」の 3 回平均 SR 差（%）。C=Clarify、R=Refresh、G=Graft。信頼区間は図中のバーで、数値は Table S17 に記載）

##### Table S16: 含まれる情報の型別の composite タスク成功（成功数/有効実行）

| Type | Gemini | DeepSeek |
|---|---|---|
| Visual: invalidates a choice | 15/29 | 10/29 |
| Visual: retains a choice | 1/1 | 1/1 |
| Visual: first reveals a target | 33/38 | 16/38 |
| Request: refines | 51/62 | 27/62 |
| Request: adds | 8/8 | 4/8 |
| Request: replaces | 11/12 | 9/12 |
| Request: withdraws | 4/6 | 3/6 |
| Clarification: position | 29/40 | 13/40 |
| Clarification: sequence | 10/10 | 7/10 |
| Clarification: variant | 7/9 | 0/9 |
| Clarification: other | 7/9 | 4/9 |

（p.25, Table S16。1 タスクが複数の行に出ることがある）

composite 93 タスクの内容 (p.24, p.25):

- 各視覚更新・要求更新は 1 回と数える。複数の属性に影響する更新も 1 回。異なるソースからの同時更新は別々に数える。その時点で許容選択を変える更新は、後の更新で置き換えられても数えたままにする。リマインダー、無関係な場面転換、確認の返信は除く。更新 1 件のタスクが 26、2 件が 47、3 件が 20。
- 82 件の視覚更新は、以前の選択を無効にするもの 29、保持するもの 1、最初に対象を確立するもの 52。98 件の要求更新は、洗練 71、追加 8、置換 13、取り下げ 6。68 件の確認機会は、位置 40、順序 10、バリアント 9、カテゴリまたは目的の参照 9。
- Gemini は 82 件中 80 件、DeepSeek は 79 件の視覚更新を受け取る。両モデルとも 98 件の要求更新をすべて受け取る。確認の返信を得たタスクは、それぞれ 68 件中 26 件と 9 件。ステップ上限に達したエピソードは Gemini が 93 件中 5 件、DeepSeek が 10 件。これらの配信件数は、全有効エピソードを含む最終状態 SR に付随する。

**Figure S2: 元の 93 タスクを更新数でグループ化した記述的 SR（%）**

| 組合せ | グループ | n | Gemini | DeepSeek |
|---|---|---|---|---|
| Refresh + Graft | 2 updates | 15 | 73.3 | 53.3 |
| Refresh + Graft | 3 updates | 10 | 80.0 | 60.0 |
| Clarify + Graft | 1 update | 15 | 93.3 | 40.0 |
| Clarify + Graft | 2 updates | 10 | 90.0 | 50.0 |
| Clarify + Refresh | 1 update | 11 | 45.5 | 36.4 |
| Clarify + Refresh | 2 updates | 10 | 80.0 | 10.0 |
| Clarify + Refresh + Graft | 2 updates | 12 | 58.3 | 16.7 |
| Clarify + Refresh + Graft | 3 updates | 10 | 100.0 | 60.0 |

（p.25, Figure S2。pdftotext と原本画像で確認。網掛けの 95% Wilson 区間の数値は図に無い。更新数のグループは異なるタスクを含み、更新型と構築バッチで交絡するため、タスク内の更新数効果の推定ではない。Clarify は更新に数えない）

**要求更新数のタスク内対照の作り方** (p.25, p.26):

- 元の 49 タスクを変種の実行前にスクリーニングして 46 ペアを保持した: Clarify + Graft 17、Refresh + Graft 13、3 ソースのタスク 16。これらの 46 変種は 293 のベンチマークタスクとそのマッチ版とは別の、追加の統制されたタスク版。元の 93 タスクとその 186 の有効エピソードは変更しない。
- 各新タスクは元を参照し、ユーザー要求のイベントだけを変える。元の録画ウィンドウ・冒頭の要求・視覚変化とその時刻・確認・凍結ウェブサイト・許容最終状態・30 ステップ予算を引き継ぐ。確認は質問起動のままで、実際に受け取るかは実行ごとに異なり得る。
- 25 の Merge ペアでは、2 つの要求を元の 2 つ目の要求時刻に配信される 1 つの自然な要求にまとめる。21 の Insertion ペアでは、時刻・文面を変えない元の要求の前に、中間の要求を 1 つ入れる。中間の要求は、その時点で許容されていた完全なウェブサイト状態を少なくとも 1 つ除外しなければならない。これを元の凍結ウェブサイトの公開事実（先行する視覚変化を含む）で確認し、有効な状態を証拠として残す。
- 挿入は、段階的な絞り込み 16、分割追加 1 件（CG-03）、数量改訂 4 件（CG-04、CG-06、CG-17、CRG-01）。すべての新イベントは別々の 8 秒再生バッチを占める。最終の予定情報時刻は変えない。要求間の間隔の中央値は Merge の元で 24 秒（範囲 8〜77）、Insertion の変種で 20 秒（範囲 8〜80）。冒頭または視覚変化により前の枠がない 5 つの Insertion ペアは、隣り合う再生バッチを保つ。配信統計は、待機ジャンプや質問起動の返信を含む実際の軌跡を使う。
- 評価前に 3 候補を除外した。CG-12 は提案された時間制限が元の要求を冗長にする。RG-02 は、視覚変化の前に提案要求が排除する許容選択を検証できなかった。RG-18 には空きの再生バッチがない。Clarify + Refresh は要求を固定したまま新情報が視覚変化と確認の返信から来るため、要求更新数の対照には入らない。4 件の数量改訂はすべて自然さレビューを通る。
- 両モデルを同じ 92 の凍結タスク版で、版ごとに 3 回、モデルあたり 276 の有効実行で評価する。元タスクの最初の実行は正式評価から再利用し、Gemini の最初の変種実行はレビュー済みの開発エピソードから供給した。SR は有効だが失敗したエピソードを含み、無効なサービス試行を除く。
- 3 ラウンドで両モデルとも 201 件の変種要求更新をすべて受け取る。Gemini は 87 件中 83 件、DeepSeek は 82 件の変種の視覚更新を受け取る。待機でスキップされた視覚バッチはモデルごとに 4 件で、DeepSeek はさらに 1 バッチが実行終了前に配信されなかった。確認の返信は、それぞれ 99 機会中 38 と 15 で得られる。

##### Table S17: 3 回実行のペア要求更新数結果

n は独立なタスクペア数。SR と Δ は %。Δ は more − fewer。Merge では元タスクの方が要求更新が多く、Insertion では変種の方が多い。More-only と Fewer-only は一致しないタスクペアの繰り返し数（1 行あたり 3n 回の対）。

| Direction | Combination | Model | n | Fewer SR | More SR | Δ [95% CI] | More-only | Fewer-only |
|---|---|---|---|---|---|---|---|---|
| Merge | C+G | Gemini | 10 | 66.7 | 76.7 | 10.0 [-6.7, 26.7] | 4 | 1 |
| Merge | C+G | DeepSeek | 10 | 56.7 | 50.0 | -6.7 [-30.0, 16.7] | 3 | 5 |
| Merge | R+G | Gemini | 6 | 72.2 | 77.8 | 5.6 [0.0, 16.7] | 1 | 0 |
| Merge | R+G | DeepSeek | 6 | 55.6 | 72.2 | 16.7 [0.0, 38.9] | 3 | 0 |
| Merge | C+R+G | Gemini | 9 | 77.8 | 85.2 | 7.4 [0.0, 14.8] | 2 | 0 |
| Merge | C+R+G | DeepSeek | 9 | 55.6 | 44.4 | -11.1 [-22.2, -3.7] | 2 | 5 |
| Insert | C+G | Gemini | 7 | 85.7 | 85.7 | 0.0 [-14.3, 14.3] | 1 | 1 |
| Insert | C+G | DeepSeek | 7 | 38.1 | 42.9 | 4.8 [-28.6, 38.1] | 4 | 3 |
| Insert | R+G | Gemini | 7 | 95.2 | 100.0 | 4.8 [0.0, 14.3] | 1 | 0 |
| Insert | R+G | DeepSeek | 7 | 52.4 | 61.9 | 9.5 [0.0, 19.0] | 2 | 0 |
| Insert | C+R+G | Gemini | 7 | 57.1 | 57.1 | 0.0 [-19.0, 19.0] | 3 | 3 |
| Insert | C+R+G | DeepSeek | 7 | 28.6 | 33.3 | 4.8 [0.0, 14.3] | 1 | 0 |

（p.26, Table S17。原本画像で確認。各組合せ・方向に 6〜10 の独立ペア）

同じ要求の対比でも、実行ごとに SR 差が変わる。3 ソースの挿入では、Gemini の more − fewer の差が 3 ラウンドで -14.3%、28.6%、-14.3%。Clarify + Graft の挿入では DeepSeek の差が 28.6%、14.3%、-28.6%。3 回の実行を通じて、成功と失敗の両方が出たタスク版は Gemini で 92 中 17、DeepSeek で 92 中 24 (p.26)。

##### Table S18: 要求更新数の変動（3 ラウンド）

各 Δ（%）は同じ n 独立ペアでの more − fewer の SR。SD は 3 ラウンドの差の標本標準偏差。Mixed outcomes は 3 回の実行で成功と失敗の両方があるタスク版の数（fewer 側と more 側で別々）。

| Direction | Combination | Model | n | Δ0 | Δ1 | Δ2 | SD | Mixed: Fewer | Mixed: More |
|---|---|---|---|---|---|---|---|---|---|
| Merge | C+G | Gemini | 10 | 20.0 | 10.0 | 0.0 | 10.0 | 2 | 3 |
| Merge | C+G | DeepSeek | 10 | -10.0 | 0.0 | -10.0 | 5.8 | 3 | 4 |
| Merge | R+G | Gemini | 6 | 16.7 | 0.0 | 0.0 | 9.6 | 1 | 1 |
| Merge | R+G | DeepSeek | 6 | 16.7 | 0.0 | 33.3 | 16.7 | 1 | 1 |
| Merge | C+R+G | Gemini | 9 | 22.2 | 0.0 | 0.0 | 12.8 | 0 | 2 |
| Merge | C+R+G | DeepSeek | 9 | 11.1 | -33.3 | -11.1 | 22.2 | 4 | 2 |
| Insert | C+G | Gemini | 7 | 0.0 | 14.3 | -14.3 | 14.3 | 0 | 2 |
| Insert | C+G | DeepSeek | 7 | 28.6 | 14.3 | -28.6 | 29.7 | 2 | 4 |
| Insert | R+G | Gemini | 7 | 0.0 | 0.0 | 14.3 | 8.2 | 1 | 0 |
| Insert | R+G | DeepSeek | 7 | 14.3 | 14.3 | 0.0 | 8.2 | 1 | 1 |
| Insert | C+R+G | Gemini | 7 | -14.3 | 28.6 | -14.3 | 24.7 | 3 | 2 |
| Insert | C+R+G | DeepSeek | 7 | 14.3 | 0.0 | 0.0 | 8.2 | 0 | 1 |

（p.27, Table S18。OCR の列崩れを原本画像で確認して列を割り当てた。DeepSeek Merge C+R+G の Δ0 は原本・OCR とも 11.1）

##### Table S19: Merge 変種（2 つの要求を元の 2 つ目の要求時刻の 1 つにまとめる）

時刻はソース映像の秒。Fewer/more は視覚更新と要求更新を含む数。

| Pair | Edit | Time(s) | Fewer/more |
|---|---|---|---|
| CG-10 | Merge | 24.5 | 1/2 |
| CG-16 | Merge | 32 | 1/2 |
| CG-19 | Merge | 176.7 | 1/2 |
| CG-20 | Merge | 772 | 1/2 |
| CG-21 | Merge | 574 | 1/2 |
| CG-22 | Merge | 144 | 1/2 |
| CG-23 | Merge | 136 | 1/2 |
| CG-24 | Merge | 65 | 1/2 |
| CG-25 | Merge | 509 | 1/2 |
| CG-26 | Merge | 2037 | 1/2 |
| CRG-13 | Merge | 406 | 2/3 |
| CRG-14 | Merge | 124 | 2/3 |
| CRG-15 | Merge | 104 | 2/3 |
| CRG-16 | Merge | 1456 | 2/3 |
| CRG-17 | Merge | 570 | 2/3 |
| CRG-19 | Merge | 552 | 2/3 |
| CRG-20 | Merge | 938 | 2/3 |
| CRG-21 | Merge | 492 | 2/3 |
| CRG-22 | Merge | 136 | 2/3 |
| RG-06 | Merge | 451.2 | 2/3 |
| RG-23 | Merge | 43 | 2/3 |
| RG-24 | Merge | 165 | 2/3 |
| RG-25 | Merge | 104 | 2/3 |
| RG-26 | Merge | 66 | 2/3 |
| RG-28 | Merge | 97 | 2/3 |

（p.27, Table S19）

##### Table S20: Insertion 変種（新しい中間の要求を変更しない元の要求の前に置く）

| Pair | Intermediate type | Time(s) | Fewer/more |
|---|---|---|---|
| CG-01 | Tighten | 76 | 1/2 |
| CG-03 | Split addition | 41 | 1/2 |
| CG-04 | Quantity revision | 16 | 1/2 |
| CG-06 | Quantity revision | 59 | 1/2 |
| CG-08 | Tighten | 28 | 1/2 |
| CG-11 | Tighten | 42.5 | 1/2 |
| CG-17 | Quantity revision | 120 | 1/2 |
| CRG-01 | Quantity revision | 693 | 2/3 |
| CRG-02 | Tighten | 789 | 2/3 |
| CRG-03 | Tighten | 392.2 | 2/3 |
| CRG-08 | Tighten | 293.2 | 2/3 |
| CRG-09 | Tighten | 696.2 | 2/3 |
| CRG-10 | Tighten | 35.2 | 2/3 |
| CRG-12 | Tighten | 88.2 | 2/3 |
| RG-04 | Tighten | 238.2 | 2/3 |
| RG-05 | Tighten | 482 | 2/3 |
| RG-07 | Tighten | 913 | 2/3 |
| RG-08 | Tighten | 85 | 2/3 |
| RG-10 | Tighten | 21 | 2/3 |
| RG-11 | Tighten | 128 | 2/3 |
| RG-12 | Tighten | 109 | 2/3 |

（p.27, Table S20。OCR の「T tighten」表記は原本画像で Tighten と確認）

追加要求の軌跡例 (p.28):

- 追加の要求が以前の選択の改訂を促す例: Gemini の RG-11 の 3 回目の実行で、挿入された 5 分制限がステップ 9 で届く。Gemini は 6:48 のルール動画を外し、ステップ 14 で有効な 1:41 の解説を保存する。要求が少ない場合は、正しい短い動画を開くが保存も以前の選択の削除もせず止まる。
- 追加の要求が誤った対象に適用される例: DeepSeek の CRG-17 の 2 回目の実行で、ガラス製本体の要件が届いた後、どの物体を指すかを尋ねずにミキシングボウルからケトルに切り替える。ケトルと正しい果物のピューレで終了する。要求がまとめられた場合は、有効なガラスのミキシングボウルと果物のピューレを保つ。

#### Clarify の挙動（補足 C.4）

Table S14 は、エージェントが選択前に要求された物を特定する十分な情報を持っていたかを調べる。Terra、Gemini、Doubao、DeepSeek の Online Clarify の 112 の採点実行（同じ 28 タスク）のうち、最終状態が成功の 78 件すべてを確認する。各実行で、要求・配信済みフレーム・ブラウザ観測・対話を、エージェントが保持した項目を選んだステップまで読む。配信されなかった参照返信は、後から意図した指示対象を確認するためだけに使う (p.23)。

分類: エージェントが選択前に曖昧さを解消する答えを受けたら Reply、質問なしで観測が指示対象を特定するか同じ項目がすべての妥当な解釈を満たすなら Evidence、少なくとも 2 つの妥当な指示対象が別々のウェブ選択を要するままなら Unresolved、トレースが手がかりで指示対象を区別できるかを確定できなければ Unclear (p.23)。

| Model | Reviewed | Reply | Evidence | Unresolved | Unclear |
|---|---|---|---|---|---|
| Terra | 23 | 1 | 1 | 20 | 1 |
| Gemini | 21 | 1 | 1 | 18 | 1 |
| Doubao | 20 | 1 | 1 | 17 | 1 |
| DeepSeek | 14 | 0 | 0 | 14 | 0 |
| Total | 78 | 3 | 3 | 69 | 3 |

（p.24, Table S14。各モデル 28 の採点 Clarify 実行）

78 件の確認済み成功のうち 69 件で、選択時点で指示対象が未解決のまま。これらの軌跡ラベルは、元の最終状態スコアを変えない (p.24)。

##### Table S15: Offline/Online Ego Use での Clarify の質問（各行 28 タスク）

Success after reply は返信を受けた実行のうち成功した数（受けた実行がなければ n/a）。No selection はウェブ項目を一度も選ばなかった実行数。Before selection は最初のウェブ項目選択より前に質問した実行数。

| Model and setting | Asked | Before selection | No selection | Success after reply |
|---|---|---|---|---|
| Terra: Offline | 2 | 2 | 0 | 1/2 |
| Terra: Online | 1 | 1 | 0 | 1/1 |
| Gemini: Offline | 2 | 2 | 0 | 2/2 |
| Gemini: Online | 1 | 1 | 0 | 1/1 |
| Doubao: Offline | 0 | 0 | 1 | n/a |
| Doubao: Online | 1 | 1 | 0 | 1/1 |
| DeepSeek: Offline | 0 | 0 | 1 | n/a |
| DeepSeek: Online | 0 | 0 | 2 | n/a |
| Kimi: Offline | 0 | 0 | 1 | n/a |
| Kimi: Online | 0 | 0 | 0 | n/a |
| qwen3.5-27b: Offline | 0 | 0 | 0 | n/a |
| qwen3.5-27b: Online | 0 | 0 | 1 | n/a |

（p.24, Table S15。失敗実行を含む、6 つの主モデルの全有効実行）

#### 更新時点の状態と改訂（Table S5）

Table S5 は、モデルごとの Graft と Refresh の 172 エピソードを、更新が届いた時点のウェブサイト状態でグループ化し、届かなかった更新は別に示す。Revision required は初期要求を満たすが最終要求を満たさない状態。Initial incomplete は未完了または誤った初期選択を含む。No selection held は、配信前にエージェントが以前の選択を取り除いた実行も含む。各実行は 1 つのグループにだけ数える (p.18, p.19)。

| Model | No selection held | Revision required | Final goal already met | Initial incomplete | No delivery |
|---|---|---|---|---|---|
| Terra | 117/135 | 28/31 | 4/4 | 2/2 | 0 |
| Gemini | 107/139 | 19/26 | 4/4 | 0/2 | 1 |
| Doubao | 100/131 | 24/30 | 4/4 | 2/5 | 2 |
| DeepSeek | 88/136 | 17/23 | 3/3 | 2/7 | 3 |
| Kimi | 53/132 | 8/17 | 3/4 | 3/15 | 4 |
| qwen3.5-27b | 52/128 | 11/22 | 3/4 | 0/15 | 3 |
| UI-TARS | 0/172 | 0/0 | 0/0 | 0/0 | 0 |

（p.19, Table S5。No delivery は更新を受けなかった実行数のみ）

追加の数値: Online Ego Use の Graft/Refresh 更新を受けた 1,019 実行のうち、配信時にウェブサイトが初期ゴールを満たすが改訂後ゴールを満たさないのは 149 件。149 件のうち 107 件が改訂後ゴールに到達し 42 件が失敗する。ラベル付けされた 26 件の失敗のうち、Intent が 9、Linking と State Control が各 8 (p.34)。検算: Table S5 の Revision required の成功数は 28+19+24+17+8+11 = 107、分母は 31+26+30+23+17+22 = 149 で一致。

#### 再生ペース（Table S21）

120 タスク（Graft 69、Refresh 23、Clarify 28）で比較する。各ステップで 8 フレームを配信し、それが 4・8・16 秒に相当する（サンプリングは 2・1・0.5 fps）。判断予算は 20 ステップ。いずれかのペースで変化が冒頭バッチに入るタスクは除外する。各モデル 360 の採点エピソード (p.28)。

各ステップのフレーム数は同じなので、進めるソース秒が長いほどフレームの間隔が広がり、判断予算内で録画のより多くをカバーする。16 秒/ステップでは Graft と Refresh の 92 更新すべてが各モデルに届く。4 秒/ステップでは一部の実行が更新を受け取らない。カバー範囲が広いからといって全モデルで最良の設定が同じになるわけではない。Terra は 8 秒で成功が最多、DeepSeek と Kimi は 16 秒で最多 (p.28)。

| Model | Pace | Success | Receipt | Step | Δ [95% CI] |
|---|---|---|---|---|---|
| Terra | 4s | 98/120 | 85/92 | 6 | -7.5 [-13.3, -1.7] |
| Terra | 8s | 107/120 | 92/92 | 5 | Reference |
| Terra | 16s | 106/120 | 92/92 | 3 | -0.8 [-5.0, 3.3] |
| DeepSeek | 4s | 60/120 | 84/92 | 7 | -7.5 [-16.7, 2.5] |
| DeepSeek | 8s | 69/120 | 89/92 | 4 | Reference |
| DeepSeek | 16s | 74/120 | 92/92 | 3 | +4.2 [-3.3, 10.8] |
| Kimi | 4s | 49/120 | 75/92 | 6 | 0.0 [-8.3, 9.2] |
| Kimi | 8s | 49/120 | 88/92 | 5 | Reference |
| Kimi | 16s | 58/120 | 92/92 | 3 | +7.5 [0.0, 15.8] |

（p.28, Table S21。Receipt は Graft/Refresh エピソードが更新を受けた数（92 中）、Step は受領した更新の配信ステップの中央値、Δ は 8 秒/ステップとの SR 差）

#### 実行コスト（補足 D）

**会計方法**: コストは成功率と同じエピソードで測る。入力・出力トークンは繰り返しの履歴を含め、ログされたリクエストの合計。タスクあたりの総トークンはその和を、失敗を含むすべての有効エピソードで平均する。入力合計にはキャッシュされたトークンと、プロバイダーが数えた画像トークンを含む。出力合計はプロバイダー報告の完了トークン数。画像は送るたびに数える。トークンの比較はモデル内で行う（プロバイダー間で計上方法が異なるため）。各判断ステップはログされた 1 モデルリクエストに対応し、リクエスト内の転送再試行は数えない。ブラウザ操作の数は失敗した試行を含み、質問・完了宣言・待機・制御用の待ちを除く。壁時計時間はモデルサービスの待ち・ブラウザ実行・ランタイムのオーバーヘッドを含み、ソース映像の再生時間とは別で、推論レイテンシの分離した測定ではない。配信ルートと実行時負荷は速度比較のために統制していない (p.28)。

##### Table S22: 有効エピソードあたりの資源使用

入力・出力・総トークンは千単位。Time は壁時計秒の平均と中央値。各ステップは 1 つのログされたモデルリクエストに対応する。1 実行が複数のグループに出ることがある。

| Group | Model | Setting | n | Steps | Input(k) | Output(k) | Total(k) | Mean time (s) | Median time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Main (20-step) | Terra | Computer-Use | 200 | 7.66 | 126.03 | 0.263 | 126.29 | 35.9 | 28.1 |
| Main | Terra | Offline | 200 | 9.46 | 432.50 | 0.485 | 432.99 | 105.0 | 83.9 |
| Main | Terra | Online | 200 | 9.84 | 298.04 | 0.513 | 298.55 | 80.2 | 67.3 |
| Main | DeepSeek | Computer-Use | 200 | 9.42 | 175.11 | 3.064 | 178.17 | 34.3 | 21.8 |
| Main | DeepSeek | Offline | 200 | 10.55 | 341.88 | 5.470 | 347.35 | 72.5 | 52.0 |
| Main | DeepSeek | Online | 200 | 11.01 | 284.16 | 6.073 | 290.23 | 68.7 | 48.8 |
| Main | Kimi | Computer-Use | 200 | 6.44 | 84.02 | 0.160 | 84.18 | 42.3 | 33.3 |
| Main | Kimi | Offline | 200 | 7.75 | 328.09 | 0.188 | 328.28 | 279.9 | 198.8 |
| Main | Kimi | Online | 200 | 8.44 | 226.64 | 0.201 | 226.84 | 159.5 | 110.2 |
| Main | qwen3.5-27b | Computer-Use | 200 | 8.13 | 132.47 | 0.140 | 132.61 | 62.4 | 41.5 |
| Main | qwen3.5-27b | Offline | 200 | 10.15 | 425.37 | 0.156 | 425.52 | 274.5 | 169.6 |
| Main | qwen3.5-27b | Online | 200 | 9.44 | 288.44 | 0.155 | 288.59 | 149.2 | 84.9 |
| Main | Gemini | Computer-Use | 200 | 9.01 | 177.89 | 1.785 | 179.68 | 65.7 | 50.4 |
| Main | Gemini | Offline | 200 | 10.43 | 502.60 | 9.629 | 512.23 | 229.1 | 151.6 |
| Main | Gemini | Online | 200 | 10.00 | 310.90 | 6.700 | 317.60 | 161.4 | 107.2 |
| Main | Doubao | Computer-Use | 200 | 6.93 | 104.65 | 0.615 | 105.26 | 78.0 | 59.5 |
| Main | Doubao | Offline | 200 | 7.72 | 392.46 | 1.862 | 394.32 | 211.9 | 164.1 |
| Main | Doubao | Online | 200 | 8.40 | 248.39 | 1.660 | 250.05 | 123.7 | 65.3 |
| Main | UI-TARS | Computer-Use | 200 | 20.00 | 262.70 | 2.035 | 264.73 | 78.3 | 46.3 |
| Main | UI-TARS | Offline | 200 | 20.00 | 698.92 | 1.205 | 700.12 | 232.6 | 197.9 |
| Main | UI-TARS | Online | 200 | 20.00 | 485.16 | 1.307 | 486.47 | 154.9 | 116.2 |
| Composite (30-step) | Gemini | Online | 93 | 14.71 | 589.46 | 12.225 | 601.69 | 222.0 | 157.9 |
| Composite | DeepSeek | Online | 93 | 17.06 | 710.30 | 21.211 | 731.52 | 189.2 | 119.8 |
| Request-update 比較 | Gemini | Fewer request updates | 138 | 13.79 | 573.20 | 9.280 | 582.48 | 217.6 | 139.4 |
| Request-update | Gemini | More request updates | 138 | 13.36 | 531.96 | 8.756 | 540.71 | 201.8 | 135.6 |
| Request-update | DeepSeek | Fewer request updates | 138 | 16.57 | 689.13 | 14.121 | 703.25 | 168.7 | 101.9 |
| Request-update | DeepSeek | More request updates | 138 | 16.59 | 718.77 | 14.566 | 733.34 | 163.3 | 87.7 |

（p.29, Table S22）

##### Table S23: 統制された Online 条件での資源使用（各タスク・条件の組に有効エピソード 1 件、20 ステップ予算）

入力・出力トークンは千単位、Mean/Median は壁時計秒。各モデルは比較内で同じタスクを使う。

| Model | Comparison | Condition | n | Steps | Input(k) | Output(k) | Mean(s) | Median(s) |
|---|---|---|---|---|---|---|---|---|
| DeepSeek | Arrival | Concurrent | 98 | 10.29 | 230.94 | 4.654 | 57.1 | 43.0 |
| DeepSeek | Arrival | Wake-up | 98 | 13.83 | 348.71 | 5.162 | 165.6 | 85.0 |
| DeepSeek | Retention | Full | 47 | 12.60 | 382.38 | 5.866 | 135.5 | 72.2 |
| DeepSeek | Retention | Compressed | 47 | 12.64 | 351.47 | 5.542 | 71.2 | 59.5 |
| DeepSeek | Retention | Summarized | 47 | 11.94 | 294.96 | 4.189 | 234.4 | 58.9 |
| DeepSeek | Cue | Silent | 30 | 9.53 | 246.63 | 4.580 | 58.5 | 44.5 |
| DeepSeek | Cue | Cued | 30 | 8.40 | 173.04 | 4.032 | 282.7 | 166.7 |
| DeepSeek | Cue | Cued + facts | 30 | 8.70 | 192.33 | 5.409 | 260.4 | 119.0 |
| DeepSeek | Pace | 4s | 120 | 12.53 | 345.11 | 5.371 | 88.7 | 58.3 |
| DeepSeek | Pace | 8s | 120 | 11.62 | 312.82 | 5.978 | 70.0 | 55.2 |
| DeepSeek | Pace | 16s | 120 | 10.75 | 293.77 | 7.070 | 92.0 | 48.5 |
| Kimi | Arrival | Concurrent | 98 | 8.20 | 200.50 | 0.198 | 164.2 | 87.2 |
| Kimi | Arrival | Wake-up | 98 | 12.06 | 309.52 | 0.307 | 201.7 | 176.6 |
| Kimi | Retention | Full | 47 | 9.30 | 258.56 | 0.247 | 190.5 | 183.9 |
| Kimi | Retention | Compressed | 47 | 9.49 | 256.88 | 0.233 | 155.2 | 155.0 |
| Kimi | Retention | Summarized | 47 | 9.09 | 196.05 | 0.402 | 145.1 | 120.6 |
| Kimi | Cue | Silent | 30 | 6.33 | 179.03 | 0.148 | 123.3 | 104.5 |
| Kimi | Cue | Cued | 30 | 7.20 | 251.25 | 0.150 | 169.9 | 98.8 |
| Kimi | Cue | Cued + facts | 30 | 6.43 | 172.12 | 0.155 | 153.2 | 113.8 |
| Kimi | Pace | 4s | 120 | 9.03 | 254.12 | 0.222 | 195.6 | 144.6 |
| Kimi | Pace | 8s | 120 | 8.69 | 237.23 | 0.202 | 148.6 | 137.7 |
| Kimi | Pace | 16s | 120 | 8.37 | 202.99 | 0.185 | 143.7 | 114.0 |
| Terra | Arrival | Concurrent | 98 | 9.55 | 255.36 | 0.431 | 75.4 | 58.9 |
| Terra | Arrival | Wake-up | 98 | 12.89 | 388.26 | 0.563 | 96.9 | 86.5 |
| Terra | Retention | Full | 47 | 11.70 | 471.87 | 0.550 | 110.2 | 90.1 |
| Terra | Retention | Compressed | 47 | 11.68 | 390.60 | 0.556 | 93.6 | 80.4 |
| Terra | Retention | Summarized | 47 | 12.13 | 393.24 | 1.110 | 86.5 | 69.3 |
| Terra | Cue | Silent | 30 | 9.93 | 369.14 | 0.641 | 89.3 | 69.6 |
| Terra | Cue | Cued | 30 | 9.50 | 346.11 | 0.611 | 85.3 | 74.1 |
| Terra | Cue | Cued + facts | 30 | 9.13 | 338.69 | 0.518 | 84.6 | 59.8 |
| Terra | Pace | 4s | 120 | 10.35 | 343.94 | 0.543 | 90.0 | 72.7 |
| Terra | Pace | 8s | 120 | 9.99 | 318.09 | 0.497 | 81.4 | 67.8 |
| Terra | Pace | 16s | 120 | 9.29 | 271.65 | 0.478 | 72.6 | 56.4 |

（p.30, Table S23）

##### Table S24: 全 200 有効ペアでの Offline と Online の資源使用

Δ は Online − Offline、録画単位ブートストラップ 95% 区間。

| Model | Measure | Offline | Online | Δ | 95% CI |
|---|---|---|---|---|---|
| Terra | Browser operations | 8.46 | 8.57 | +0.12 | [-0.30, 0.53] |
| Terra | Decision steps | 9.46 | 9.84 | +0.37 | [-0.07, 0.79] |
| Terra | Input tokens (k) | 432.50 | 298.04 | -134.47 | [-163.77, -104.32] |
| Terra | Output tokens (k) | 0.485 | 0.513 | +0.028 | [-0.023, 0.076] |
| Terra | First-person images | 205.22 | 86.53 | -118.69 | [-135.92, -103.23] |
| Terra | Website screenshots | 9.46 | 9.84 | +0.37 | [-0.07, 0.79] |
| Terra | Wall-clock time (s) | 105.04 | 80.23 | -24.81 | [-32.50, -17.52] |
| Doubao | Browser operations | 6.74 | 7.21 | +0.47 | [-0.06, 0.98] |
| Doubao | Decision steps | 7.72 | 8.40 | +0.69 | [0.17, 1.19] |
| Doubao | Input tokens (k) | 392.46 | 248.39 | -144.06 | [-190.84, -100.60] |
| Doubao | Output tokens (k) | 1.862 | 1.660 | -0.202 | [-0.615, 0.225] |
| Doubao | First-person images | 176.69 | 70.46 | -106.23 | [-128.88, -86.60] |
| Doubao | Website screenshots | 7.72 | 8.40 | +0.69 | [0.17, 1.19] |
| Doubao | Wall-clock time (s) | 211.94 | 123.72 | -88.22 | [-111.42, -64.91] |
| Gemini | Browser operations | 9.12 | 8.62 | -0.49 | [-1.03, 0.04] |
| Gemini | Decision steps | 10.43 | 10.00 | -0.43 | [-0.96, 0.09] |
| Gemini | Input tokens (k) | 502.60 | 310.90 | -191.70 | [-236.83, -149.32] |
| Gemini | Output tokens (k) | 9.629 | 6.700 | -2.929 | [-4.059, -1.879] |
| Gemini | First-person images | 233.67 | 88.81 | -144.87 | [-173.96, -121.17] |
| Gemini | Website screenshots | 10.43 | 10.00 | -0.43 | [-0.96, 0.09] |
| Gemini | Wall-clock time (s) | 229.10 | 161.41 | -67.68 | [-88.93, -48.18] |
| DeepSeek | Browser operations | 7.64 | 7.93 | +0.29 | [-0.23, 0.82] |
| DeepSeek | Decision steps | 10.55 | 11.01 | +0.46 | [-0.16, 1.10] |
| DeepSeek | Input tokens (k) | 341.88 | 284.16 | -57.71 | [-90.39, -25.20] |
| DeepSeek | Output tokens (k) | 5.470 | 6.073 | +0.604 | [-0.950, 2.238] |
| DeepSeek | First-person images | 235.60 | 103.42 | -132.19 | [-161.44, -109.18] |
| DeepSeek | Website screenshots | 10.55 | 11.01 | +0.46 | [-0.16, 1.10] |
| DeepSeek | Wall-clock time (s) | 72.50 | 68.72 | -3.78 | [-14.06, 6.68] |
| Kimi | Browser operations | 6.71 | 7.19 | +0.47 | [0.04, 0.90] |
| Kimi | Decision steps | 7.75 | 8.44 | +0.69 | [0.26, 1.13] |
| Kimi | Input tokens (k) | 328.09 | 226.64 | -101.45 | [-125.12, -75.83] |
| Kimi | Output tokens (k) | 0.188 | 0.201 | +0.012 | [-0.003, 0.032] |
| Kimi | First-person images | 170.54 | 70.69 | -99.84 | [-113.24, -86.80] |
| Kimi | Website screenshots | 7.75 | 8.44 | +0.69 | [0.26, 1.13] |
| Kimi | Wall-clock time (s) | 279.93 | 159.47 | -120.46 | [-160.35, -71.68] |
| qwen3.5-27b | Browser operations | 9.21 | 8.41 | -0.80 | [-1.77, 0.24] |
| qwen3.5-27b | Decision steps | 10.15 | 9.44 | -0.71 | [-1.67, 0.30] |
| qwen3.5-27b | Input tokens (k) | 425.37 | 288.44 | -136.93 | [-191.83, -80.67] |
| qwen3.5-27b | Output tokens (k) | 0.156 | 0.155 | -0.001 | [-0.014, 0.013] |
| qwen3.5-27b | First-person images | 224.38 | 85.14 | -139.24 | [-163.93, -116.74] |
| qwen3.5-27b | Website screenshots | 10.15 | 9.44 | -0.71 | [-1.67, 0.30] |
| qwen3.5-27b | Wall-clock time (s) | 274.48 | 149.17 | -125.31 | [-157.82, -92.62] |

（p.31, Table S24。原本画像で確認。OCR が表を分割する際に重複させた Wall-clock 行は除いた）Online は 6 モデルすべてで入力トークンと一人称画像が少ない。平均出力トークンは方向がモデルによって異なり、図 4b の総トークン低下は一貫して短い応答ではなく入力コストの低さを反映する (p.31)。

##### Table S25: Offline と Online の両方で成功したタスクでの資源使用

n は各モデル 200 ペアからの部分集合。Δ は Online − Offline、録画単位ブートストラップ 95% 区間。

| Model (n) | Measure | Offline | Online | Δ | 95% CI |
|---|---|---|---|---|---|
| Terra (163) | Browser operations | 7.82 | 7.98 | +0.16 | [-0.23, 0.55] |
| Terra (163) | Decision steps | 8.84 | 9.26 | +0.42 | [0.00, 0.83] |
| Terra (163) | Input tokens (k) | 387.72 | 264.61 | -123.11 | [-150.96, -96.05] |
| Terra (163) | Output tokens (k) | 0.415 | 0.432 | +0.018 | [-0.029, 0.056] |
| Terra (163) | First-person images | 196.74 | 82.19 | -114.55 | [-132.55, -98.13] |
| Terra (163) | Website screenshots | 8.84 | 9.26 | +0.42 | [0.00, 0.83] |
| Terra (163) | Wall-clock time (s) | 100.41 | 75.34 | -25.07 | [-33.22, -17.47] |
| Doubao (132) | Browser operations | 6.09 | 6.55 | +0.46 | [-0.06, 0.98] |
| Doubao (132) | Decision steps | 7.08 | 7.78 | +0.70 | [0.17, 1.21] |
| Doubao (132) | Input tokens (k) | 317.79 | 195.70 | -122.08 | [-166.00, -82.05] |
| Doubao (132) | Output tokens (k) | 1.339 | 1.172 | -0.167 | [-0.493, 0.134] |
| Doubao (132) | First-person images | 147.77 | 59.11 | -88.66 | [-105.05, -73.53] |
| Doubao (132) | Website screenshots | 7.08 | 7.78 | +0.70 | [0.17, 1.21] |
| Doubao (132) | Wall-clock time (s) | 193.07 | 101.79 | -91.28 | [-119.59, -60.27] |
| Gemini (133) | Browser operations | 7.79 | 7.44 | -0.35 | [-0.92, 0.23] |
| Gemini (133) | Decision steps | 9.15 | 8.83 | -0.32 | [-0.90, 0.28] |
| Gemini (133) | Input tokens (k) | 422.13 | 248.45 | -173.67 | [-230.68, -126.17] |
| Gemini (133) | Output tokens (k) | 7.817 | 4.911 | -2.906 | [-4.281, -1.717] |
| Gemini (133) | First-person images | 210.24 | 77.50 | -132.74 | [-173.44, -104.83] |
| Gemini (133) | Website screenshots | 9.15 | 8.83 | -0.32 | [-0.90, 0.28] |
| Gemini (133) | Wall-clock time (s) | 194.12 | 128.71 | -65.41 | [-86.33, -44.37] |
| DeepSeek (105) | Browser operations | 6.65 | 6.66 | +0.01 | [-0.55, 0.54] |
| DeepSeek (105) | Decision steps | 9.17 | 9.48 | +0.30 | [-0.43, 1.04] |
| DeepSeek (105) | Input tokens (k) | 258.18 | 198.61 | -59.57 | [-93.92, -24.28] |
| DeepSeek (105) | Output tokens (k) | 3.840 | 4.346 | +0.506 | [-1.115, 2.566] |
| DeepSeek (105) | First-person images | 190.76 | 80.16 | -110.60 | [-133.41, -91.14] |
| DeepSeek (105) | Website screenshots | 9.17 | 9.48 | +0.30 | [-0.43, 1.04] |
| DeepSeek (105) | Wall-clock time (s) | 57.06 | 55.05 | -2.02 | [-17.01, 12.91] |
| Kimi (58) | Browser operations | 6.03 | 7.00 | +0.97 | [0.33, 1.67] |
| Kimi (58) | Decision steps | 7.05 | 8.10 | +1.05 | [0.43, 1.72] |
| Kimi (58) | Input tokens (k) | 281.61 | 200.39 | -81.23 | [-111.72, -49.95] |
| Kimi (58) | Output tokens (k) | 0.181 | 0.183 | +0.002 | [-0.012, 0.016] |
| Kimi (58) | First-person images | 145.95 | 62.84 | -83.10 | [-104.88, -63.48] |
| Kimi (58) | Website screenshots | 7.05 | 8.10 | +1.05 | [0.43, 1.72] |
| Kimi (58) | Wall-clock time (s) | 260.76 | 132.74 | -128.02 | [-173.96, -88.47] |
| qwen3.5-27b (56) | Browser operations | 8.04 | 7.82 | -0.21 | [-1.73, 1.32] |
| qwen3.5-27b (56) | Decision steps | 9.04 | 8.89 | -0.14 | [-1.64, 1.41] |
| qwen3.5-27b (56) | Input tokens (k) | 348.31 | 249.84 | -98.48 | [-179.81, -19.89] |
| qwen3.5-27b (56) | Output tokens (k) | 0.141 | 0.143 | +0.002 | [-0.016, 0.020] |
| qwen3.5-27b (56) | First-person images | 177.73 | 74.07 | -103.66 | [-132.91, -74.89] |
| qwen3.5-27b (56) | Website screenshots | 9.04 | 8.89 | -0.14 | [-1.64, 1.41] |
| qwen3.5-27b (56) | Wall-clock time (s) | 241.93 | 139.28 | -102.66 | [-168.46, -49.59] |

（p.32, Table S25。原本画像で確認。OCR は DeepSeek の Wall-clock（Online）を 53.05 と誤っており、原本は 55.05）

同じタスク部分集合の Computer-Use の平均入力トークン（千）: Terra 127.15、Doubao 106.84、Gemini 157.16、DeepSeek 151.39、Kimi 75.87、Qwen 132.67。部分集合の所属は Offline と Online の成功で決まる (p.32)。両設定で成功したタスクでも、Online は全モデルで入力トークンと一人称画像が少ない。Online は録画を徐々に配信し古い画像を圧縮する一方、Offline は完全な録画を繰り返し与える。視覚入力が少ないことはブラウザ操作が少ないことを意味しない。Kimi は増え、他のモデルは明確な差がない。壁時計時間は 5 モデルで短くなり、DeepSeek では明確な差がない (p.32)。

#### 失敗分析（Figure 6、Table S26・S27）

604 件の対象失敗軌跡（Terra、DeepSeek、Kimi、qwen3.5-27b、3 設定）を比較する。gpt-6-luna が軌跡を分析し、モデルの判定が確定しない例を人手レビュアーがタスクと軌跡の要約で割り当てる (p.10)。

3 課題（Context Grounding / Intent Continuity / Execution Adaptation）と 5 誤りカテゴリの対応は、Perception と Linking が Context Grounding、Intent が Intent Continuity、State Control と Verification が Execution Adaptation (p.33)。

| カテゴリ | 観測可能な区別（Table S26） |
|---|---|
| Perception | 既に配信されたフレームと矛盾する視覚的性質を採用する |
| Intent | 未解決の指示対象にコミットする、または旧い要件に明示的に従う |
| Linking | 選んだウェブページのエンティティが有効な要求と矛盾する、または適合する候補を明示的に拒否する |
| State Control | 無効なアクションや回復されない実行エラーが起きる、または証拠のある対象がステート編集で実現されない |
| Verification | 観測可能な完了エラーが失敗を引き起こす（例: 正しい状態を回復なく壊す） |

（p.33, Table S26）

- **Context Grounding**: エージェントが利用者の記述や視覚的参照を適切なウェブ項目に結びつけられない。Linking は Computer-Use の失敗の 90.2% を占め、Ego Use の両設定で Kimi と qwen3.5-27b の首位で、その Online 失敗の 50.0% を占める。Perception の誤りは、既に配信されたフレームと矛盾する属性に基づいて行動する場合に起きる (p.10)。
- **Intent Continuity**: 未解決の指示対象にコミットしたり、要求が変わった後も目標を追い続けたりする。これは、ウェブサイトをどう編集するかではなく、どの対象を追うかの誤り。Intent は両 Ego Use 設定で Terra と DeepSeek の最多カテゴリで、その Online 失敗の 45.7% を占める (p.11)。
- **Execution Adaptation**: 正しい置換を見つけるが、旧い選択を取り除けない。State Control と Verification は Online 失敗の 9.2% を占める。改訂の機会は、配信前に到達した状態にも依存する。6 つの主 Online モデル全体で、配信された Graft と Refresh の更新のうち 14.6% は、ウェブサイトが初期要求を満たすが改訂後の要求を満たすには変更が必要なときに届く (p.11)。

Figure 6 の図中ラベル（セグメントの割合、%。ラベルのない小さなセグメントは図に数値なし）:

| 設定 | Model | 図中のラベル（左から） |
|---|---|---|
| (a) Computer-Use | Terra | Linking 50、State Control 50 |
| (a) Computer-Use | DeepSeek | Linking 56、State Control 44 |
| (a) Computer-Use | Kimi | Linking 100 |
| (a) Computer-Use | Qwen | Linking 95 |
| (b) Offline | Terra | Linking 19、Intent 67 |
| (b) Offline | DeepSeek | Perception 29、Linking 16、Intent 41、State Control 14 |
| (b) Offline | Kimi | Linking 57、Intent 33 |
| (b) Offline | Qwen | Linking 46、Intent 39 |
| (c) Online | Terra | Perception 14、Intent 64、State Control 14 |
| (c) Online | DeepSeek | Perception 16、Linking 29、Intent 41、State Control 11 |
| (c) Online | Kimi | Perception 12、Linking 49、Intent 32 |
| (c) Online | Qwen | Perception 11、Linking 51、Intent 30 |

（p.10, Figure 6。原本画像と pdftotext の突き合わせ。ラベルは大きなセグメントだけに付く。Qwen は qwen3.5-27b。割合の元の件数は次の Table S27）

##### Table S27: モデル・設定別のラベル付き失敗

Human-labeled の件数は 5 つの誤り列に含まれる。

| Model | Setting | Perception | Intent | Linking | State Control | Verification | Human-labeled |
|---|---|---|---|---|---|---|---|
| Terra | Computer-Use | 0 | 0 | 2 | 2 | 0 | 0 |
| Terra | Offline | 2 | 14 | 4 | 1 | 0 | 1 |
| Terra | Online | 2 | 9 | 1 | 2 | 0 | 1 |
| Gemini | Online | 2 | 11 | 8 | 6 | 1 | 1 |
| Doubao | Online | 2 | 16 | 11 | 4 | 0 | 2 |
| DeepSeek | Computer-Use | 0 | 0 | 5 | 4 | 0 | 0 |
| DeepSeek | Offline | 14 | 20 | 8 | 7 | 0 | 0 |
| DeepSeek | Online | 9 | 23 | 16 | 6 | 2 | 5 |
| Kimi | Computer-Use | 0 | 0 | 30 | 0 | 0 | 0 |
| Kimi | Offline | 8 | 32 | 55 | 2 | 0 | 4 |
| Kimi | Online | 12 | 31 | 48 | 5 | 1 | 4 |
| Qwen | Computer-Use | 0 | 0 | 37 | 1 | 1 | 1 |
| Qwen | Offline | 9 | 37 | 44 | 3 | 2 | 1 |
| Qwen | Online | 10 | 28 | 47 | 8 | 0 | 5 |
| UI-TARS | Computer-Use | 0 | 0 | 0 | 199 | 0 | 0 |
| UI-TARS | Offline | 0 | 0 | 0 | 200 | 0 | 0 |
| UI-TARS | Online | 0 | 0 | 0 | 199 | 0 | 0 |
| Total | All available | 70 | 221 | 316 | 649 | 7 | 25 |

（p.34, Table S27）1,505 件の失敗のうち 1,263 件にエラーラベルが付き、Figure 6 は Terra・DeepSeek・Kimi・qwen3.5-27b の 807 件の失敗のうち 604 件のラベル付き失敗を示す (p.34)。検算: 5 つの誤り列の合計は 70+221+316+649+7 = 1,263 で一致。4 モデルのラベル付き失敗の合計 604 も一致。Online の 4 モデル合計 260 件のうち、State Control と Verification は 24 件（9.2%）、DeepSeek と Terra の Online では Intent が (9+23)/70 = 45.7%、Kimi と qwen の Online では Linking が (48+47)/190 = 50.0%、Computer-Use の 4 モデルでは Linking が 74/82 = 90.2% で、本文の値と一致する。

**帰属手順**: 最終状態チェッカーがどの実行が失敗かを決める。読み取り専用の gpt-6-luna Judge が、配信された要求とフレーム、公開されたエージェントの応答、ブラウザ観測、アクションのフィードバック、ウェブサイト状態を使ってエラーカテゴリを割り当てる。Judge は、採点ゴールと参照答えを、各ステップでエージェントが得られた証拠とは別に受け取る。決定的なステップとその裏づけ証拠を特定するか、証拠が不十分な場合はカテゴリを割り当てない。失敗した Judge 呼び出しは人手レビュー前に再試行する。Judge の結果が不確かまたは得られない場合は、レビュアーがタスクと軌跡の要約を使って割り当てる。最終状態スコアは変えない。割り当ては、配信された観測・要求をブラウザ操作・フィードバック・ウェブサイト状態と整列させ、失敗に寄与し訂正されないままの最初の誤りにラベルを付ける (p.32, p.33)。

#### 事例研究（補足 E.4、Table S28）

- **候補（キャンディ）タスク（candidate-mart-clarify-position-02）**: 利用者は青い Airheads の袋の隣のキャンディを求める。左に Trolli、右に Russell Stover があり、近さだけでは決まらない。Terra はステップ 1 で 2 つの選択肢について尋ね、ステップ 2 の前に左側を指定する返信を受け、ステップ 5 で Trolli を追加する。他のエージェント（Gemini、Doubao、DeepSeek）は尋ねずに Trolli を追加する。チェッカーは 4 実行すべてで同じカートを受理するが、他のキャンディを排除する情報を受け取るのは Terra だけ (p.35, Table S28a)。
- **CR-21**: 利用者が予備の調理準備ツールとサラダに次に加える 2 つの食材を求める。DeepSeek と Gemini は後のフレームから適切な食材を選ぶ。DeepSeek はどのツールを指すか尋ねずに、まな板を追加する。Gemini はステップ 1 で尋ね、まな板の後ろの秤の説明を受け、秤を追加する。食材の更新は両方の実行を導くが、ツールの別の参照を解決するのは Gemini だけ (p.35)。
- **塗り直しチュートリアル（candidate-media-graft-c-56）**: 初期要求は塗り直しのチュートリアルで、追加指示は下地処理も扱うものを求める。Offline Ego Use では、Terra は行動前に両方の要求を受け、ステップ 8 で適切なガイドを保存し、最終プレイリストは更新後のチュートリアルのみで成功。Online Ego Use では、ステップ 4 でガイドを保存し、ステップ 6 で追加指示を受け、ステップ 11 で Offline と同じ適切なガイドを保存する。20 ステップ予算のうちステップ 12 で、両方のガイドを保存したまま終了し、最終プレイリストは前と更新後の両チュートリアルで失敗。チェッカーは適切なガイド 1 つを含むプレイリストを受理する。最初のガイドを取り除けば、Online のプレイリストは受理される Offline のものと同一になる (p.35, Table S28b)。
- **CRG-14**: Gemini は、利用者が絞り器をボトルジュースに置き換えるよう求めた時点で、既に茶こしと柑橘絞り器をカートに入れている。Gemini は絞り器を外してジュースを追加し、要求どおり茶こしをカートに残す。改訂が以前の状態の一部を保つことを要求する例 (p.35)。
- **Website state revision（Terra）**: Concurrent が成功し Wake-up が失敗する Terra の 10 ペアのうち 5 つの Wake-up 実行は、完全な新しい答えを見つけるが追加指示より前に選んだ余分な項目を保つ。改訂後の要求に従って行動するが、ウェブサイト状態を完全には改訂しない (p.35)。
- **Referent resolution**: Section C.4 の監査で、78 件の成功 Online 実行のうち 69 件が、2 つ以上の解釈が別々のウェブ選択を要する状態で最終選択を行う。場面が可能性を絞るが残りの選択肢を区別しない場合に、確認が重要になる (p.35)。

### Ablation・分析

論文は通常の意味での要素除去（モデルの学習構成を変える ablation）を行わない。評価条件を 1 つずつ動かす比較が ablation に相当する。

| 変える要素 | 水準 | 結果（SR %） | 出典 |
|---|---|---|---|
| 配信方式（Arrival、Graft 98 タスク） | Concurrent / Wake-up | Terra 89.8 / 81.6、DeepSeek 73.5 / 53.1、Kimi 44.9 / 29.6。Wake-up − Concurrent は Terra -8.2、DeepSeek -20.4、Kimi -15.3（いずれも CI が 0 を含まない） | (p.8, Table 3)（p.21, Table S9） |
| 視覚履歴（Retention、47 タスク） | Full / Compressed / Summarized | Terra 85.1 / 89.4 / 85.1、DeepSeek 57.4 / 63.8 / 48.9、Kimi 42.6 / 36.2 / 48.9 | (p.8, Table 3) |
| 場面変化の手がかり（Cue、30 Refresh タスク） | Silent / Cued / Cued+facts | Terra 83.3 / 86.7 / 86.7、DeepSeek 43.3 / 50.0 / 56.7、Kimi 26.7 / 26.7 / 30.0 | (p.8, Table 3) |
| 再生ペース（120 タスク） | 4 / 8 / 16 秒/ステップ | Terra 98 / 107 / 106（/120）、DeepSeek 60 / 69 / 74、Kimi 49 / 49 / 58 | (p.28, Table S21) |
| 要求更新数（46 ペア） | Merge / Insertion（more − fewer） | Gemini +10.0〜0.0、DeepSeek -11.1〜+16.7（組合せ別。詳細は Table S17） | (p.10, Figure 5) (p.26, Table S17) |
| 設定（200 タスク） | Computer-Use / Offline / Online | 6 モデル平均 86.1 / 64.2 / 63.4 | (p.19, Section C.2) |

分析の要点:

- **設定間**: Computer-Use から Ego Use への低下は 6 モデルすべてで大きい。Offline − Computer-Use の差は Terra の -10.0 から Kimi の -37.0 まで広がり、6 区間すべてが 0 を含まない (p.21, Table S9)。Online − Offline はすべて区間が 0 を含み、設定間の SR 差は有意でない (p.21, Table S9)。
- **モデル規模の比較**: 小型の qwen3.5-27b は Online 41.0% で、Kimi K2.6 の 39.0% に近く、DeepSeek-V4.1-Flash の 62.5% より低い (p.7, Table 1)。Computer-Use では qwen3.5-27b が 74.5%、Kimi が 77.5%、DeepSeek が 89.0% (p.8, Table 2)。
- **適応率（AR）**: Refresh Replace の AR は、Terra 92.3、Gemini 91.7、Doubao 53.8、DeepSeek 55.6、Kimi 25.0、qwen3.5-27b 50.0 (p.20, Table S6)。Graft の AR は Terra 96.8 から qwen3.5-27b の 63.9 まで (p.20, Table S6)。
- **要求更新の増加**: 挿入は全比較で平均 SR を変えないか上げ、Merge では Gemini が 3 組合せとも改善（+10.0、+5.6、+7.4）する一方、DeepSeek は C+G と C+R+G で低下する（-6.7、-11.1）(p.10, Figure 5)。C+R+G の Merge で DeepSeek の区間 [-22.2, -3.7] は 0 を含まない (p.26, Table S17)。
- **質問行動**: 78 件の確認済み成功のうち 69 件が未解決のまま選択している。つまり多くの Clarify 成功は、質問による解消ではなく運による当たりを含む (p.24, Table S14)。※「運による当たり」は、本ページ作成者の解釈。論文は、ラベルが最終状態スコアを変えないこと、および Section 4 の結論で「指示対象を決める際の難しさ」を述べるのみ。

### 制約・限界・失敗ケース

- **論文自身が述べる限界・留意点**:
  - 固定返信のため、質問の文面の質ではなく、エージェントが確認を求めるかだけを測る (p.6)。
  - 検証は人手レビュー 40 件（受理 90%）に基づく。残りの 10% は Problem または Uncertain で、Reviewer 1 が Graft 1 件を問題・1 件を不確か、Reviewer 2 が Clarify 1 件と composite 1 件を不確かと判定した (p.16)。
  - UI-TARS-1.5-7B の 0% は、共有 JSON インタフェースへの適合の問題で、ネイティブアダプタ評価ではない (p.18)。
  - 壁時計時間は配信ルートと負荷を統制しておらず、推論レイテンシの分離した測定ではない。トークン比較はモデル内に限る (p.28)。
  - Figure S2 の更新数別の傾きは、タスク内の更新数効果の推定ではない（更新型・構築バッチと交絡）(p.25)。
  - 録画あたり 1 タスク・条件あたり 1 回の実行が基本で、要求更新数の対照のみ 3 回の実行を使う。そこで一部の差は実行間で逆転する (p.18, p.26)。
  - Retain 条件では、更新前に正しい選択を保つ実行がなく、既存の正しい選択を誤って変える失敗を測れない (p.22)。
  - Cue 比較は、視覚的な説明とテキストの注意喚起の効果を分離しない (p.17)。
  - 成功の判定は最終状態のみで、旧い選択を残したまま終了した例は、判定ルール上の許容に依存する。例えば、チェッカーは 1 つの適切なガイドを含むプレイリストを受理する (p.35)。
- **スコープ**: ウェブサイトは Amazon、YouTube、Google Maps のローカル模擬 3 種のみ。タスク種別はショッピング、チュートリアル検索、場所ブックマークで、場所ブックマークは主セットで 1 件だけ (p.5, p.15)。録画は 214 本（ベンチマーク全体）。
- **失敗ケース**: Refresh-Replace の低下、Wake-up での旧選択の残存、要約の誤読の固定、追加要求の誤対象への適用、未解決の指示対象でのコミットなど（上記各節）。
- **補足の注記**: qwen3.5-27b は Qianwen 経由の結果のみを採用し、以前の FP8 実行は除外した (p.18)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ベンチマーク規模 | 693 タスク | Online 293 / Offline 200 / Computer-Use 200 | (p.2) |
| 元録画 | 74 時間超 | 一人称録画 | (p.1) |
| 録画数 | 214 | 主セットと composite の合計（79 を共有） | (p.15) |
| 6 モデル平均 SR | 86.1% / 64.2% / 63.4% | Computer-Use / Offline / Online | (p.19, Section C.2) |
| Online の相対低下 | 26.3%（対 Computer-Use）、1.2%（対 Offline） | 丸め前の平均 | (p.19, Section C.2) |
| Online Overall SR（Terra） | 87.0% | 200 タスク | (p.7, Table 1) |
| Online Overall SR（Gemini 3.8 Flash） | 76.0% | 200 タスク | (p.7, Table 1) |
| Online Overall SR（Doubao Seed 2.1 Pro） | 75.0% | 200 タスク | (p.7, Table 1) |
| Online Overall SR（DeepSeek-V4.1-Flash） | 62.5% | 200 タスク | (p.7, Table 1) |
| Online Overall SR（Kimi K2.6） | 39.0% | 200 タスク | (p.7, Table 1) |
| Online Overall SR（qwen3.5-27b） | 41.0% | 200 タスク | (p.7, Table 1) |
| Computer-Use Overall SR（qwen3.5-27b） | 74.5%（149/200） | 200 タスク | (p.21, Table S8) |
| Offline Ego Use Overall SR（qwen3.5-27b） | 41.5%（83/200） | 200 タスク | (p.21, Table S8) |
| Refresh-Replace の Online（Kimi K2.6） | 6.7% | 15 タスク | (p.7, Table 1) |
| Offline − Computer-Use（Kimi） | -37.0 [-45.0, -28.5] | 200 ペア | (p.21, Table S9) |
| Online − Offline（Terra） | +3.0 [-1.0, 7.0] | 200 ペア | (p.21, Table S9) |
| Arrival 差（DeepSeek, Wake-up − Concurrent） | -20.4 [-30.6, -10.2] | 98 Graft タスク | (p.21, Table S9) |
| Retention 最高（DeepSeek, Compressed） | 63.8% | 47 タスク | (p.8, Table 3) |
| Cue（DeepSeek, Cued+facts） | 56.7% | 30 Refresh タスク | (p.8, Table 3) |
| 複合更新 SR | Gemini 77.4% / DeepSeek 40.9% | 93 タスク・30 ステップ | (p.10, Table 4) |
| Online のトークン削減 | 16.4%〜38.0% | Offline 比 | (p.8, Figure 4b) |
| 人手レビューの両者受理率 | 90%（36/40） | 40 タスク | (p.16, Table S2) |
| Linking の失敗割合 | 90.2%（Computer-Use）、50.0%（Kimi・qwen の Online） | ラベル付き失敗 | (p.10) |
| Intent の失敗割合 | 45.7% | Terra・DeepSeek の Online | (p.11) |
| State Control + Verification | 9.2% | Online 失敗 | (p.11) |
| 改訂を要する更新の到着割合 | 14.6% | 6 主モデルの Graft/Refresh 更新 | (p.11) |
| 改訂を要した実行の成否 | 149 件中 107 件が到達、42 件が失敗 | 1,019 実行 | (p.34) |
| Clarify の成功で未解決のまま選択 | 69/78 | Terra/Gemini/Doubao/DeepSeek | (p.24, Table S14) |
| UI-TARS-1.5-7B | 0/600 | 共有 JSON インタフェース | (p.18, Table S4)（p.21, Table S8） |
| 失敗ラベル | 1,263/1,505（図は 604/807） | 全モデル | (p.34, Table S27) |

#### Table S2: 人手品質レビュー（同じ 40 タスク）

| Task type | n | Reviewer 1 | Reviewer 2 | Both |
|---|---|---|---|---|
| Graft | 14 | 12 | 14 | 12 |
| Refresh | 10 | 10 | 10 | 10 |
| Clarify | 8 | 8 | 7 | 7 |
| Composite | 8 | 8 | 7 | 7 |
| Total | 40 | 38 | 38 | 36 |

（p.16, Table S2）レビュアー各人がサンプルの 95% を受理し、両者が受理したのは 90%。レビュー対象は 40 の異なる録画からの 40 タスク（Graft 14、Refresh 10、Clarify 8、composite 8）で、タスク種別で層別抽出し、モデルの結果は見ていない。レビュー画面は、要求を時系列で提示し、完全なレビュー済みウィンドウのサンプルフレーム、標準の確認返信、登録済みの許容結果（数量とフィールド付き）、対応するウェブサイト候補と詳細を示す。モデルの結果と前のレビューコメントは見せない。各タスクは Acceptable、Problem、Uncertain のいずれかで判定し、Problem と Uncertain は短い説明が必要 (p.16)。

## 未収録数値と理由

- 節番号 3.2（Task Construction）と 3.4（Task Evaluation）: check_coverage の未収録候補だが数値ではなく節見出しの番号。
- 参考文献 [1]〜[32] の年号・arXiv ID・ページ番号・URL 中の数値: 研究内容ではない書誌情報のため収録しない（引用元の識別に必要な範囲のみ本文に記載）。
- Figure 4a（p.8）の棒グラフ内の値: Table 2 の Overall 列に同じ値が収録済みで、図自体は OCR 対象外のため重複して収録しない。
- Figure 1・2・3（p.2、p.4、p.6）の概念図: 数値を含まない図（図 2 のステップ 4 など本文の数値は収録済み）。
- Figure S2（p.25）の 95% Wilson 区間の上下端の値: 図中に数値ラベルがなく読み取れない。点推定値は収録済み。
- Figure 5（p.10）の信頼区間バーの端点: 図中に数値ラベルがなく、区間の数値は Table S17 に収録。
- Figure 6（p.10）で数値ラベルのない小さなセグメント（Perception、Verification など）の割合: 図に数値がない。元の件数は Table S27 に収録済み。
- Table S1・S3・S19・S20 のタスク名の括弧内番号（例: 0678、c-131）: タスク識別子で、収録済み（識別子として表中に転記）。

## What it changes in the wiki

- **新規ソースページとして追加**: 一人称観測（ウェアラブル）を文脈にしたコンピュータ操作エージェント評価の基準点。既存のエージェント評価系ページ（Computer-Use / Web agent 系ベンチマーク）に、「観測と要求が実行中に変わる」評価軸を追加する根拠になる。
- **llm-benchmarks-catalog への行追加候補**: EgoUseBench（693 タスク、Computer-Use / Offline / Online の 3 設定、Graft/Refresh/Clarify）。
- **Curator の重点との関係（中華系モデル）**: DeepSeek-V4.1-Flash（V4.1-Flash-1017）、Kimi K2.6、qwen3.5-27b（Qianwen 経由）、Doubao Seed 2.1 Pro の Online SR（62.5 / 39.0 / 41.0 / 75.0）と Computer-Use SR（89.0 / 77.5 / 74.5 / 92.0）を、中華系モデルのエージェント性能の一次データとして追加できる。Qwen3.8・GLM-5.3 は本論文の評価対象に含まれない。
- **VLM 学習・アライメントへの示唆**: 失敗の中心が Intent（旧要求の追従・未解決参照へのコミット）と Linking（視覚参照とカタログ項目の対応）に分かれる。Kimi と qwen3.5-27b は Linking が主、Terra と DeepSeek は Intent が主で、モデルごとに弱点が異なる (p.10, p.11)。
- **評価設計の知見**: 最終状態採点では旧選択の残存が許容され得る点、Summarized 履歴の欠落、Cue の説明で誤りが増える点は、エージェント評価の設計メモとして threads / concepts に反映できる。

## Connections

- [[wiki/entities/deepseek-v4-1]] --- DeepSeek-V4.1 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- [[wiki/concepts/agent-evaluation]]
- [[wiki/sources/osworld-pro-process-based-evaluation-for-computer-use-agents]]
- [[wiki/sources/webarena-pro-a-heterogeneous-multimodal-reproducible-benchmark-for-web-agents]]
- [[wiki/entities/qwen3-5]]
- [[wiki/entities/deepseek]]
- [[wiki/entities/kimi-k2-6]]

> Full text: [[raw/papers/EgoUseBench_Benchmarking_Computer_Use_Agents_under_Evolving_First_Person_Contexts]]
