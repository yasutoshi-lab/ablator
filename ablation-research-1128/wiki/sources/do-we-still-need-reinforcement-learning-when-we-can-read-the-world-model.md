---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Do_We_Still_Need_Reinforcement_Learning_When_We_Can_Read_the_World_Model.pdf
sidecar: raw/papers/Do_We_Still_Need_Reinforcement_Learning_When_We_Can_Read_the_World_Model.md
tags: [paper, reinforcement-learning, world-model, coding-agent, policy-synthesis, program-synthesis, offline-rl, multi-agent]
confidence: medium
---

# Do We Still Need Reinforcement Learning When We Can Read the World Model?

## Citation

- **タイトル**: Do We Still Need Reinforcement Learning When We Can Read the World Model?
- **著者**: Mingchao Zhang, Miduo Cui, Kangze He, Yuanjun Li（筆頭 4 名は equal contribution）, Dapeng Li, Ce Zhang, Chuanchen Luo, Xue Yan, Mingzhe Xing, Zhumin Chen, Hangyu Mao, Bin Zhang, Zhiwei Xu（責任著者）et al. 所属: Shandong University / Institute of Automation, Chinese Academy of Sciences / Li Auto Inc. / Tsinghua University / Nanyang Technological University / Institute of Microelectronics, Chinese Academy of Sciences（p.1）
- **発表**: 2026-11-25（arXiv v1, cs.LG。PDF 1 ページ目の arXiv スタンプによる）。査読 venue は本文に記載なし
- **arXiv**: 2611.34656
- **URL**: https://arxiv.org/abs/2611.34656
- **OCR・直読の記録**: OCR はレイアウトモード（GLM-OCR + PP-DocLayoutV3）。要直読ページ（p.7・p.10・p.13・p.14）と Table 3・4 のある p.9 を PDF 原本のページ画像と pdftotext で照合した。補正箇所: (p.9, Table 4) は OCR で列・行が崩れ（Reference・Speaker-Listener・Spread(5 agents)・FourRooms・Box2D 各行の値の取り違え、一部欠落）ていたため原本の値で全面置換、(p.9, Table 3) の GoToSeq 行は OCR が M=64 を 95.00 と誤っていたが原本は 100.00（M=256 が 95.00）。(p.10, Figure 4) の図中の相対スコアと (p.14, Figure 8) の Score 66.86 / 265.07・Step 819 / 849 は原本画像から補完。(p.13, Figure 7) と (p.7, Figure 3) は図のみで数値は読めず定性的記述に留める。検証での指摘を受け、(p.8, Table 2) の Kitchen 行（kitchen-complete の PS-RWM 84.25±8.1 の欠落とラベル崩れ）、(p.19, Table 11) の欠落セル・ラベルずれ、(p.18, Table 10) 最終行の列ずれを pdftotext の原本値で作り直した。

## Summary

LLM ベースのコーディングエージェント（Codex、gpt-6-astra・最大推論強度）に、環境のソースコード（=「読める世界モデル」, readable world model）を読ませて制御ポリシーをプログラムとして直接合成させ（PS-RWM）、タスク固有の RL 学習なしで従来 RL に匹敵・凌駕できるかを検証した論文（p.1–p.6）。オンライン 16 シナリオ（SMAC / MPE / MiniGrid / Box2D）では model-free RL を 16 中 15 で上回り、目標到達までの環境ステップは例えば MiniGrid DoorKey で 1,789 に対し DreamerV3 が 400,000（200 倍超の削減）（p.8–p.9, Table 4）。オフラインでは D4RL の Maze2D・AntMaze・Kitchen で平均最高、BabyAI は平均 99.28%（デモ 0 件でも 100%）（p.8, Table 2; p.9, Table 3）。一方、MuJoCo ロコモーション平均 59.9（最良ベースライン 80.6）・Adroit 平均 17.4（最良 34.8）では劣り、精密な連続制御は苦手（p.8, Table 2）。ソースコードへのアクセス有無の比較では 16 中 8 シナリオで改善・3 で悪化・5 で同点（p.15, Table 7）、Kitchen-partial では正規化スコア 40.92 → 96.17（p.16, Table 8）。

## Key claims

### 何が新しいか（核心）

- 「環境実装のソースコードが読める」状況では、世界モデルを予測・計画・シミュレーションのために使う従来のモデルベース RL とは別の使い方ができる、という主張。コーディングエージェントがソースを読んで遷移・報酬の仕組みを理解し、そこから決定ルールを導いて実行可能プログラム（ポリシー）に落とす。ポリシーのパラメータをタスク固有の RL で最適化しない（p.1–p.2）。
- 定義 1（Readable World Model）: 環境のソースコード C_E を、状態遷移 P_E(s_{t+1} | s_t, a_t)・報酬関数 R_E(s_t, a_t, s_{t+1})・観測・終了条件を符号化した、エージェントが直接調べて推論できる表現として扱う（p.4）。
- 環境とのインタラクションの役割を「ポリシーを学習する素材」から「合成したポリシーを評価・修正するフィードバック」に変える。オンラインは実行フィードバック、オフラインは固定データセットが修正の根拠になる（p.2, p.5）。
- 公平性の設計: 合成されたポリシーは実行時に RL ベースラインと同一の観測しか受け取らない（特権情報なし）。SMAC では各エージェントが自分の観測・合法行動マスク・直前行動のみを使う。比較したいのは「ポリシー開発の仕方」であって「意思決定時に使える情報」ではないとする（p.6, p.21）。
- 関連研究との位置づけ: WorldCoder はインタラクションから世界モデルをコードとして構築して計画する、Eureka / Text2Reward 系は報酬関数を LLM に書かせつつ RL を主役に残す、Code to Control はコントローラのパラメータを環境フィードバックで最適化する、という整理。本論文はソースアクセスの効果を特定のアルゴリズムではなく性能・インタラクション効率・決定ロジックの面から体系的に調べる点を差分とする（p.2–p.3）。

### 手法

**問題設定（p.3–p.4）**: N エージェントの逐次意思決定環境 E（N=1 は単一エージェント）。各時刻 t に潜在状態 s_t から各エージェント i が観測 o_t^i を得て、履歴 h_t^i に基づき行動 a_t^i を選ぶ。目的は割引累積報酬 J_E(π) = E[Σ_{t=0}^{T-1} γ^t r_t] を最大化する同時ポリシー π = {π_i}。コーディングエージェントが環境コード C_E を推論して実行可能プログラム c（ポリシー π_c）を合成する。

**ポリシーの構築と改良（Section 3.2, p.4–p.5）**:

1. エージェント（Codex / Claude Code のような自律型）は、人手の介入なしに全工程を管理する。まず環境実装を探索し、行動が将来状態にどう影響し、遷移が報酬にどう効くかを調べる。
2. そこから長期リターンを最大化する決定ルールを導き、実行可能プログラム c^(0) に翻訳する。
3. 1 回で完成させる必要はなく、c^(0) から出発して候補列 {c^(k)} (k=0..K) を作り、各改訂は以前の版の弱点に対処する。開発中の評価が最良の候補を最終ポリシー c* とする。
4. オンライン: 候補を環境で実行して得た軌跡・状態・報酬を調べ、非効果的な判断が起きる状況を見つけてコードを修正する。各実行はインタラクションコストに計上する。
5. オフライン: 固定データセット D_off のみを使う。決定木・回帰などの統計的 ML 手法でポリシーを作ることも許される。候補の評価はデータ中の行動との一致度で行い、高リターン軌跡の行動との一致や低リターン軌跡の行動との不一致が手がかりになる。ただしこれはポリシーの期待リターンを直接保証しない診断信号である。環境の追加実行はしない。
6. 評価は途中版 c^(k) と最終版 c* を RL ベースラインと同じプロトコル（未使用の乱数シード）で独立に行い、結果はコーディングエージェントに見せない。評価時のインタラクションは開発予算に含めない。評価中の合成プログラムは追加の LLM 推論やポリシー更新なしで観測・行動インタフェースだけで動く。

**評価プロトコル（Section 3.3, p.5）**: 性能（各ベンチマークの標準指標: エピソードリターン・成功率）とインタラクション効率の 2 軸。オンラインの効率は開発中に消費した累積環境遷移数（コーディングエージェントがフィードバックを参照できたもの全て・失敗した試行も含む。独立評価は除く）。オフラインは与えたデータセット D_off のサイズ。ソースコードあり/なしの比較は、同じコーディングエージェント・同程度の開発予算で、環境実装の有無だけを変える。

**プロンプト設計（Appendix B, p.31–p.32）**:

- オンライン（B.1）: SMAC / MPE / MiniGrid / Box2D の全セッションで共通の英語プロンプト。内容は、TASK.md と interface.txt を読み、全シナリオの実行可能なポリシー関数を実装すること、評価エントリポイントで試験して軌跡を検査し改善すること、モデル学習やタスク固有の学習済み重みの読み込みはしないこと、改善が見込めるなら数十エピソードで試験し有望なら同じ凍結ポリシーで合計 100 エピソードに延長すること、数値目標到達またはフレームワークの停止通知を受けるまで開発を続け、100 エピソード検証を完了した版のうち最良を提出すること。ソースの可否は別途設定。
- オフライン（B.2、maze2d-large-v1 の例。実際は中国語プロンプトの英訳抜粋）: TASK.md（タスクと使用許可資料。全 3,999,692 遷移が読み取り専用で提供）、interface.txt（データとポリシー実行インタフェース）、RESEARCH_SCHEMA.md（提出する研究レポートの仕様）を読む。ニューラルネットの学習・微調整は禁止、非ニューラルのフィッティング・最適化・パラメータ探索・オフライン検証・自作近似モデル内の計画やロールアウトは許可。実環境・ネイティブシミュレータ・評価器の実行、reset/step の呼び出し、オンラインデータ収集、評価環境での候補評価は禁止。初期ポリシーを早期に保存し、データを徹底分析し、モデル・パラメータ・目的・探索・検証・選択理由を記録する。静的読解が許されるのは TASK.md に列挙されたソースパッケージのみで、環境・エンジンコードの実行は不可。実行時の入力は observation [x, y, vx, vy]・step_index・previous_reward、出力は [-1,1] の 2 次元行動、エピソード上限は 800 ステップ。実行時にはデータセット・分析ディレクトリ・ソースパッケージ・環境オブジェクト・テストシード・ネットワークは使えない。RESEARCH.json には分析した遷移数・使用フィールド・リターン要約・仮説（根拠・期待効果・変更・実装/棄却）・最上位の判断（作成/改訂/維持）を記録させる。
- 相互作用なし 1 回改訂（B.3）: 既存ポリシー・環境ソースコード・対象シナリオ記述だけから新条件へ適応させる。観測次元・座標規約・可視性・行動意味論・タスク力学についての前提を洗い出して改訂し、必須の callable インタフェースは保つ。過去の候補・評価ログ・軌跡・スコアの参照、環境やシミュレータの実行、ポリシー関数の実行（合成観測によるテストも含む）は禁止。静的ソース検査・構文チェック・AST チェックは許可。モデル学習や学習済み重みの読み込みも禁止。

**フィードバック駆動の修正の具体例（Section 5.3, p.12–p.14）**: BipedalWalker-v3 の初版は胴体が支持足より先に進んで転倒する。PS-RWM は 2 つの決定ルールで前進速度閾値 s[2] を 0.29 から 0.22 に下げた。単脚支持で支持膝の目標角を低速でも速く増やし、押し出し局面でも前進速度トリガーによる脚の切り替えを早める（Figure 8）。初版はスコア 66.86 で胴体が接地して終了、改訂版はスコア 265.07 で 1,600 ステップの時間制限まで直立を維持した（Step 819・Step 849 の例示、p.14, Figure 8）。

### 実験設定

**ベンチマーク（p.5, Table 1）**:

| Setting | Benchmark | Action | Task | Metric |
|---|---|---|---|---|
| Online | SMAC | Discrete | Multi-agent combat | Win(%) |
| Online | MPE | Continuous | Multi-agent coordination | Return |
| Online | MiniGrid | Discrete | Single-agent navigation | Success(%) |
| Online | Box2D | Continuous | Single-agent control | Return |
| Offline | D4RL | Continuous | Offline control | Return |
| Offline | BabyAI | Discrete | Instruction following | Success(%) |

（出典: p.6, Table 1）

**PS-RWM と学習設定（p.6, p.27）**:

| 項目 | 内容 |
|---|---|
| コーディングエージェント | Codex（gpt-6-astra、max reasoning effort）。全実験共通（p.6） |
| 試行数 | 各設定 3 回の独立実行（異なる乱数シード）。オンラインは環境ファミリごとに 3 つの独立コーディングセッションが 4 シナリオを担当（p.6, p.27） |
| オンラインの開発予算 | シナリオあたり 1,600 試行エピソード（予備試験・失敗・検証を含む）、完全な検証は 100 エピソード（p.6, p.27） |
| オンラインの最終選択 | 最初の 1,600 試行内で、100 エピソードの完全な開発検証が最高だったポリシー（p.6） |
| オフライン（D4RL） | タスクごとに 3 ポリシーを独立構築、100 エピソードで正規化スコア評価（p.6） |
| オフライン（BabyAI） | デモ予算 0 / 64 / 256 エピソード、100 個の未使用シードで成功率評価（p.6） |
| 評価結果の秘匿 | 独立評価の結果は開発中のエージェントに見せない（p.5, p.6） |
| 集計 | 平均と標準偏差（該当する場合）（p.6） |
| 学習計算資源 | 該当なし（ポリシー学習なし）。LLM 推論のトークン量・コストは Appendix C（p.33）を参照 |

**比較ベースライン（p.6, p.27）**:

| 区分 | ベンチマーク | model-free | model-based |
|---|---|---|---|
| オンライン | SMAC | QMIX | MBVD |
| オンライン | MPE | MAPPO | SeqWM |
| オンライン | MiniGrid | DQN | DreamerV3 |
| オンライン | Box2D | PPO | DreamerV3 |
| オフライン | D4RL / BabyAI | CQL, IQL, BEAR, TD3+BC（オフライン RL）、BC（模倣学習）、DT（系列モデリング） | — |

- QMIX と MBVD の学習予算は約 200 万環境ステップ、その他のオンラインベースラインは 1,000 万ステップ。SeqWM の Spread(5 agents) は最初の 800 万ステップで比較（p.6）。
- 実装: QMIX・MBVD は報酬シェイピングあり。PyMARL（QMIX）、HARL（MAPPO）、CleanRL（DQN・PPO）、MBVD・SeqWM は著者実装、DreamerV3 は公式 JAX 実装。DQN・DreamerV3 には MiniGrid の平坦化した記号的局所ビューとミッション符号化、PPO・DreamerV3 には Box2D のネイティブなベクトル観測と連続行動（p.27）。
- D4RL のベースライン値は先行研究 [78] から引用。BabyAI と HalfCheetah のデータ効率比較は自前実行（BabyAI は [[wiki/entities/pytorch|PyTorch]] 実装で必要に応じ離散行動に適応。全 BabyAI ベースラインの更新回数 50,000・バッチ 64・学習率 1e-4・履歴窓 20 ステップ。HalfCheetah は CORL（BC）、各著者実装（TD3+BC・IQL・DT）、D4RL Evaluations（BEAR）、JAX 版 CQL を既定設定で使用）。凍結した最終チェックポイントを 100 エピソード・同一環境シードで評価（p.29）。

**オンライン環境設定（Table 13–14, p.27）**:

| Benchmark | Scenario | Max. steps | Benchmark | Scenario | Max. steps |
|---|---|---|---|---|---|
| SMAC | 3s_vs_5z | 250 | MiniGrid | DoorKey(8×8) | 640 |
| SMAC | 8m_vs_9m | 120 | MiniGrid | FourRooms | 100 |
| SMAC | 3s5z_vs_3s6z | 170 | MiniGrid | Dynamic Obstacles(8×8) | 256 |
| SMAC | corridor | 400 | MiniGrid | Memory(S17,random) | 1445 |
| MPE | Spread(3 agents) | 25 | Box2D | LunarLander(no wind) | 1000 |
| MPE | Reference | 25 | Box2D | LunarLander(wind) | 1000 |
| MPE | Speaker-Listener | 25 | Box2D | BipedalWalker | 1600 |
| MPE | Spread(5 agents) | 25 | Box2D | BipedalWalker Hardcore | 2000 |

（出典: p.27, Table 13）

- SMAC は StarCraft II 4.10・難易度 7・1 決定あたり 8 ゲームループ。MPE は連続行動。MiniGrid は 7×7 の局所ビューで、Dynamic Obstacles は動く障害物 4 つ、Memory はランダムな廊下長。風あり LunarLander は wind power 15・turbulence power 1.5（p.27）。
- 開発目標: SMAC と MiniGrid は 100 エピソード完全検証で勝率/成功率 100% が目標。MPE と Box2D は平均エピソードリターンの最大化（p.27）。

オンライン RL の学習予算と評価スケジュール:

| Environment | Baselines | Training steps(M) | Periodic evaluation: Interval(K) | Periodic evaluation: Episodes | Final episodes |
|---|---|---|---|---|---|
| SMAC | QMIX, MBVD | 2.05 | 10 | 32 | 32 |
| MPE | MAPPO | 10.00 | 100 | 20 | 50 |
| MPE | SeqWM（Spread, 5 agents） | 10.00 | 100 | 20 | 50 |
| MPE | SeqWM（その他の MPE タスク） | 10.00 | 100 | 20 | 50 |
| MiniGrid | DQN, DreamerV3 | 10.00 | 100 | 20 | 50 |
| Box2D | PPO, DreamerV3 | 10.00 | — | — | 50 |

（出典: p.27, Table 14。M = 10^6 ステップ、K = 10^3 ステップ。エピソード数は seed ごと。Box2D の学習曲線は学習時リターン。SeqWM の Spread(5 agents) は 800 万ステップで比較打ち切り）

- 曲線と計数の方法: SMAC・MPE・MiniGrid は定期評価スコア、Box2D は完全な学習エピソードのリターンを 100,000 ステップのビンにまとめたもの。seed ごとに最大 5 点（ビン）の後方平均をかけ、seed 間の平均と標本標準偏差を報告。SMAC は共通記録範囲内で 10,000 ステップ刻み。1 回のマルチエージェント同時遷移を 1 環境ステップと数える。RL 学習ステップには評価とモデル生成ロールアウトを含めない（p.27–p.28）。

**オフラインデータ（Appendix A.2, p.28）**:

- D4RL データセットと遷移数（HalfCheetah のデータ予算比較以外は全ファイルを使用。記録区間は完全なエピソードとは限らず、Maze2D の遷移数は書き出し時に省かれた末尾の未完了区間を除く）:

| Benchmark | Dataset | Transitions |
|---|---|---|
| AntMaze | antmaze-umaze-v2 | 1,000,000 |
| AntMaze | antmaze-umaze-diverse-v2 | 1,000,000 |
| AntMaze | antmaze-medium-play-v2 | 1,000,000 |
| AntMaze | antmaze-medium-diverse-v2 | 1,000,000 |
| AntMaze | antmaze-large-play-v2 | 1,000,000 |
| AntMaze | antmaze-large-diverse-v2 | 1,000,000 |
| Kitchen | kitchen-complete-v0 | 3,680 |
| Kitchen | kitchen-partial-v0 | 136,950 |
| Adroit | pen-human-v0 | 5,000 |
| Adroit | pen-cloned-v0 | 500,000 |
| Adroit | hammer-human-v0 | 11,310 |
| Adroit | hammer-cloned-v0 | 1,000,000 |
| Adroit | door-human-v0 | 6,729 |
| Adroit | door-cloned-v0 | 1,000,000 |
| Maze2D | maze2d-umaze-v1 | 999,869 |
| Maze2D | maze2d-medium-v1 | 1,999,733 |
| Maze2D | maze2d-large-v1 | 3,999,692 |
| MuJoCo | halfcheetah-medium-v2 | 1,000,000 |
| MuJoCo | halfcheetah-medium-replay-v2 | 202,000 |
| MuJoCo | halfcheetah-medium-expert-v2 | 2,000,000 |
| MuJoCo | hopper-medium-v2 | 999,906 |
| MuJoCo | hopper-medium-replay-v2 | 402,000 |
| MuJoCo | hopper-medium-expert-v2 | 1,999,400 |
| MuJoCo | walker2d-medium-v2 | 999,995 |
| MuJoCo | walker2d-medium-replay-v2 | 302,000 |
| MuJoCo | walker2d-medium-expert-v2 | 1,999,209 |

（出典: p.28, Table 15）

- HalfCheetah のデータ予算: halfcheetah-medium-v2 の 1% / 10% / 30% / 100% はそれぞれ 10 / 100 / 300 / 1,000 軌跡（各 1,000 遷移）。軌跡 ID をシード 0 で 1 度シャッフルして接頭辞を取り、全手法で共有する入れ子の部分集合にする。選択はリターンと無関係で、軌跡内の時間順は保持（p.28）。
- BabyAI（フルデータ比較）: 各 6 タスクで 2,000 本の専門家軌跡。1,000 本は Minari の task-specific optimal-v0、1,000 本は optimal-fullobs-v0。後者は記録された行動を再生してネイティブな局所観測に変換してからポリシー構築に使う。データは局所記号観測・ミッション文・方向・行動・報酬・エピソード終了フラグを含む。フルデータ比較と 3 つのビューサイズ条件は同じ軌跡を使い、ビューサイズを変えても本数・長さは変わらない（p.28）。
- BabyAI のデモ予算実験（M = 0 / 64 / 256）は別プール（タスクごとに optimal-fullobs-v0 の 1,000 エピソード）。エピソード ID をソートし、シード 0 で 1 度シャッフルして最初の 64 または 256 の完全軌跡を取る入れ子の部分集合。報酬や軌跡長とは無関係に選ぶ。これらの入力は全マップ観測を保持するが、配備されたポリシーは局所 7×7 ビューとエピソード内履歴しか受け取らない。M = 0 ではデモもデータ要約も与えない（p.28）。

BabyAI の構築入力ごとの遷移数:

| Task | Full data (2,000 traj.) | M=64 | M=256 |
|---|---|---|---|
| GoToRedBall | 10737 | 318 | 1308 |
| GoToLocal | 10809 | 315 | 1393 |
| GoToSeq | 147256 | 4651 | 18225 |
| PutNextLocal | 24156 | 813 | 3128 |
| UnlockLocalDist | 32285 | 1129 | 4175 |
| BossLevel | 164116 | 5081 | 20275 |

（出典: p.28, Table 16。M=0 の条件には遷移を含まない）

### 主結果

**全体性能（Section 4.2, p.6–p.7）**: Figure 3（16 オンラインタスクの PS-RWM と RL 曲線。図は数値が読めないため本文記述に依拠）。

- PS-RWM は model-free RL を 16 のオンラインシナリオ中 15 で上回る。SMAC では 3 マップで平均勝率 99.3% 以上（QMIX・MBVD は 8m_vs_9m で高い）。MPE では MAPPO を 4 タスク全てで、SeqWM を 3 タスクで上回る（Speaker-Listener は SeqWM が高い）。MiniGrid は 4 タスク全てで各実行 100% 成功。Box2D は PPO を全タスクで、DreamerV3 を LunarLander 2 種で上回るが、より難しい BipedalWalker 系では DreamerV3 が優位（p.6–p.7）。

**D4RL（Table 2, p.8）**: PS-RWM は Maze2D・AntMaze・Kitchen の平均正規化スコアが最高。Maze2D と Kitchen では全ベースラインを全タスクで上回る。一方 MuJoCo ロコモーションと Adroit では競争力が低く、精密な連続制御を要するタスクで特に劣る（p.6–p.7）。

| 区分 | シナリオ | CQL | IQL | BEAR | TD3+BC | BC | DT | PS-RWM |
|---|---|---|---|---|---|---|---|---|
| Maze2D | maze2d-umaze | 94.7 | 42.1 | 65.7 | 14.8 | 16.4±4.7 | 60.3±7.7 | 154.0±7.6 |
| Maze2D | maze2d-medium | 41.8 | 34.9 | 25.0 | 62.1 | 20.1±8.4 | 37.0±8.3 | 157.5±18.3 |
| Maze2D | maze2d-large | 49.6 | 61.7 | 81.0 | 88.6 | 10.3±8.6 | 25.4±4.9 | 219.2±21.4 |
| Maze2D | Average(3 tasks) | 62.0 | 46.2 | 57.2 | 55.2 | 15.6 | 40.9 | 176.9（↑114.9） |
| AntMaze | antmaze-umaze | 74.0 | 87.5 | 73.0 | 78.6 | 82.3±3.2 | 67.0±1.7 | 83.0±15.6 |
| AntMaze | antmaze-umaze-diverse | 84.0 | 62.2 | 61.0 | 71.4 | 81.7±9.5 | 63.0±4.6 | 88.7±9.9 |
| AntMaze | antmaze-medium-play | 61.2 | 71.2 | 0.0 | 10.6 | 0.0±0.0 | 0.0±0.0 | 77.0±11.3 |
| AntMaze | antmaze-medium-diverse | 53.7 | 70.0 | 8.0 | 3.0 | 2.0±1.0 | 2.7±1.2 | 51.0±23.3 |
| AntMaze | antmaze-large-play | 15.8 | 39.6 | 0.0 | 0.2 | 0.0±0.0 | 0.0±0.0 | 54.0±37.7 |
| AntMaze | antmaze-large-diverse | 14.9 | 47.5 | 0.0 | 0.0 | 0.0±0.0 | 1.0±1.0 | 76.3±27.2 |
| AntMaze | Average(6 tasks) | 50.6 | 63.0 | 23.7 | 27.3 | 27.7 | 22.3 | 71.7（↑8.7） |
| Kitchen | kitchen-complete | 43.8 | 62.5 | 0.0 | 0.0 | 48.3±3.8 | 40.3±5.3 | 84.25±8.1 |
| Kitchen | kitchen-partial | 49.8 | 46.3 | 13.1 | 0.0 | 52.5±12.5 | 59.9±4.2 | 96.2±2.8 |
| Kitchen | Average(2 tasks) | 46.8 | 54.4 | 6.6 | 0.0 | 50.4 | 50.1 | 90.2（↑35.8） |
| MuJoCo Locomotion | halfcheetah-medium | 49.2 | 47.4 | 41.7 | 48.4 | 40.5±0.1 | 40.0±0.1 | 42.4±0.3 |
| MuJoCo Locomotion | halfcheetah-medium-replay | 45.5 | 44.2 | 38.6 | 44.6 | 35.8±0.7 | 35.0±1.0 | 36.1±4.0 |
| MuJoCo Locomotion | halfcheetah-medium-expert | 91.6 | 86.7 | 53.4 | 90.7 | 86.2±9.4 | 91.7±0.3 | 80.3±6.2 |
| MuJoCo Locomotion | hopper-medium | 69.4 | 66.3 | 52.1 | 59.3 | 59.9±1.5 | 63.6±2.6 | 54.3±1.9 |
| MuJoCo Locomotion | hopper-medium-replay | 95.0 | 94.7 | 33.7 | 60.9 | 48.0±28.2 | 78.7±0.3 | 25.5±17.8 |
| MuJoCo Locomotion | hopper-medium-expert | 105.4 | 91.5 | 96.3 | 98.0 | 67.5±13.1 | 109.8±0.5 | 105.6±2.4 |
| MuJoCo Locomotion | walker2d-medium | 83.0 | 78.3 | 59.1 | 83.7 | 78.8±1.1 | 78.1±1.5 | 70.5±1.9 |
| MuJoCo Locomotion | walker2d-medium-replay | 77.2 | 73.9 | 19.2 | 81.8 | 57.5±3.3 | 71.5±1.7 | 17.4±17.6 |
| MuJoCo Locomotion | walker2d-medium-expert | 108.8 | 109.6 | 40.1 | 110.1 | 108.7±0.3 | 108.9±0.1 | 107.1±0.5 |
| MuJoCo Locomotion | Average(9 tasks) | 80.6 | 77.0 | 48.2 | 75.3 | 64.8 | 75.3 | 59.9（↓20.7） |
| Adroit | pen-human | 37.5 | 71.5 | -1.0 | -3.9 | 109.9±7.6 | 83.6±7.2 | 70.5±9.0 |
| Adroit | hammer-human | 4.4 | 1.4 | 0.3 | 1.0 | 2.5±0.8 | 3.0±0.8 | 0.9±0.4 |
| Adroit | door-human | 9.9 | 4.3 | -0.3 | -0.3 | 14.5±1.9 | 22.7±4.4 | 0.8±0.7 |
| Adroit | pen-cloned | 39.2 | 37.3 | 26.5 | 5.1 | 77.8±12.3 | 60.3±8.7 | 30.0±3.3 |
| Adroit | hammer-cloned | 2.1 | 2.1 | 0.3 | 0.3 | 2.6±2.4 | 1.6±0.4 | 1.1±0.6 |
| Adroit | door-cloned | 0.4 | 1.6 | -0.1 | -0.3 | 1.6±1.0 | 14.3±1.7 | 0.9±1.0 |
| Adroit | Average(6 tasks) | 15.6 | 19.7 | 4.3 | 0.3 | 34.8 | 30.9 | 17.4（↓17.4） |

（出典: p.8, Table 2。PS-RWM は 3 回の独立ポリシー構築の平均 ± 標本標準偏差。↑/↓ は最良ベースラインの平均との差。PDF 原本と照合済み。PDF 原本で太字なのは PS-RWM の Maze2D 平均 176.9・AntMaze 平均 71.7・Kitchen 平均 90.2 のみで、PS-RWM 列は網掛け）

筆者による再計算: PS-RWM 平均 Maze2D 176.9・AntMaze 71.7（(83.0+88.7+77.0+51.0+54.0+76.3)/6 = 71.67）・Kitchen 90.2・MuJoCo 59.9（59.91）・Adroit 17.4（17.37）は表の値と一致。ベースライン平均も CQL の Maze2D 62.03（表 62.0）など丸めの範囲で一致。矢印の差も最良ベースライン平均との差として整合（Maze2D 176.9−62.0=114.9、AntMaze 71.7−63.0=8.7、Kitchen 90.2−54.4=35.8、MuJoCo 59.9−80.6=−20.7、Adroit 17.4−34.8=−17.4）。

**BabyAI（Table 3, p.9）**: フルデータでは平均成功率 99.28%（最良ベースライン DT の 65.33 を 33.95 ポイント上回る）。デモ 0 件でも 6 タスク全てで 100%、M=64 でも同等、M=256 で平均 98.83%（p.7）。

| Task | IQL | CQL | BEAR | TD3+BC | BC | DT | PS-RWM | M=0 | M=64 | M=256 |
|---|---|---|---|---|---|---|---|---|---|---|
| GoToRedBall | 93.00 | 96.33 | 90.33 | 91.67 | 94.33 | 98.67 | 100.00 | 100.00 | 100.00 | 100.00 |
| GoToLocal | 74.00 | 76.33 | 73.00 | 75.67 | 73.67 | 80.33 | 100.00 | 100.00 | 100.00 | 100.00 |
| GoToSeq | 53.33 | 55.00 | 56.67 | 41.00 | 52.00 | 70.33 | 100.00 | 100.00 | 100.00 | 95.00 |
| PutNextLocal | 9.33 | 19.00 | 14.33 | 13.67 | 11.67 | 12.67 | 100.00 | 100.00 | 100.00 | 100.00 |
| UnlockLocalDist | 58.00 | 50.67 | 35.00 | 38.33 | 53.67 | 84.67 | 100.00 | 100.00 | 100.00 | 100.00 |
| BossLevel | 32.33 | 23.33 | 23.33 | 30.67 | 30.67 | 45.33 | 95.67 | 100.00 | 100.00 | 98.00 |
| Average | 53.33 | 53.44 | 48.78 | 48.50 | 52.67 | 65.33 | 99.28（↑33.95） | 100.00 | 100.00 | 98.83 |

（出典: p.9, Table 3。(a) が Full Dataset、(b) が PS-RWM Data Efficiency。M は PS-RWM のポリシー構築時に使える完全なデモエピソード数。PDF 原本のページ画像と pdftotext で照合。OCR は GoToSeq 行の M=64 を 95.00 と誤っていた）

筆者による再計算: 各列の平均（IQL 53.33・CQL 53.44・BEAR 48.78・TD3+BC 48.50・BC 52.67・DT 65.33・PS-RWM 99.28・M=64 100.00・M=256 98.83）は表と一致。M=0 は全て 100 なので平均 100.00。

**サンプル効率・オンライン（Section 4.3, p.7–p.9, Table 4）**: 目標は SMAC・MiniGrid が勝率/成功率 80%、MPE・Box2D は 3 本の model-free RL 実行のうち最低の最終テスト平均リターン。PS-RWM のコストは目標に初めて到達した 100 エピソード検証までの全開発ステップ（失敗した試行や過去版を含む）。RL ベースラインは目標に最初に到達した定期評価または最終評価のステップ。Box2D は学習時リターンを報告するため、平滑化した学習リターンで目標到達を判定。RL の評価インタラクションとモデル生成ロールアウトは別途計上。

| Benchmark | Scenario | Target | Model-Free RL | Model-Based RL | PS-RWM |
|---|---|---|---|---|---|
| SMAC | 3s_vs_5z | 80 | QMIX: 1,617,569 (3/3) | MBVD: 1,821,847 (3/3) | 19,409 (3/3) |
| SMAC | 8m_vs_9m | 80 | QMIX: 490,910 (3/3) | MBVD: 320,452 (3/3) | 27,413 (2/3) |
| SMAC | 3s5z_vs_3s6z | 80 | QMIX: — (0/3) | MBVD: 972,874 (1/3) | 70,711 (3/3) |
| SMAC | corridor | 80 | QMIX: — (0/3) | MBVD: 2,002,383 (1/3) | 47,744 (3/3) |
| MPE | Spread (3 agents) | −81.78 | MAPPO: 2,900,000 (3/3) | SeqWM: 166,667 (3/3) | 2,500 (3/3) |
| MPE | Reference | −10.34 | MAPPO: 6,066,667 (3/3) | SeqWM: 10,000,000 (3/3) | 2,583 (3/3) |
| MPE | Speaker-Listener | −8.53 | MAPPO: 2,533,333 (3/3) | SeqWM: 533,333 (3/3) | 9,667 (3/3) |
| MPE | Spread (5 agents) | −188.63 | MAPPO: 3,066,667 (3/3) | SeqWM: 2,433,333 (3/3) | 3,158 (3/3) |
| MiniGrid | DoorKey (8×8) | 80 | DQN: — (0/3) | DreamerV3: 400,000 (3/3) | 1,789 (3/3) |
| MiniGrid | FourRooms | 80 | DQN: — (0/3) | DreamerV3: 3,100,000 (3/3) | 3,651 (3/3) |
| MiniGrid | Dynamic Obstacles (8×8) | 80 | DQN: 533,333 (3/3) | DreamerV3: 3,500,000 (1/3) | 1,643 (3/3) |
| MiniGrid | Memory (S17, random) | 80 | DQN: — (0/3) | DreamerV3: — (0/3) | 1,221 (3/3) |
| Box2D | LunarLander (no wind) | 210.72 | PPO: 2,133,333 (3/3) | DreamerV3: 1,100,000 (3/3) | 20,316 (3/3) |
| Box2D | LunarLander (wind) | 120.27 | PPO: 2,566,667 (3/3) | DreamerV3: 700,000 (3/3) | 50,630 (3/3) |
| Box2D | BipedalWalker | 170.72 | PPO: 633,333 (3/3) | DreamerV3: 2,166,667 (3/3) | 529,773 (3/3) |
| Box2D | BipedalWalker Hardcore | −99.03 | PPO: 666,667 (3/3) | DreamerV3: 566,667 (3/3) | 59,193 (3/3) |

（出典: p.9, Table 4。値は成功した実行における初回到達ステップの平均。括弧内は 3 回中の成功回数、— は目標に一度も到達しなかったことを示す。PS-RWM 列が全行で最少（太字）。PDF 原本のページ画像と pdftotext で照合し、OCR のレイアウト崩れ・値の取り違えを原本の値に置換した）

- PS-RWM は 16 シナリオ中 15 で 3 回の独立実行すべてが目標に到達（8m_vs_9m のみ 2/3）（p.8）。
- MiniGrid DoorKey で 1,789 ステップ対 DreamerV3 の 400,000 ステップで、200 倍超の削減（筆者計算 400,000/1,789 ≒ 223.6）。BipedalWalker は 529,773 対 PPO の 633,333 ステップと差は小さい（筆者計算 約 1.2 倍）（p.8）。
- 筆者計算の例: SMAC 3s_vs_5z は QMIX 比 約 83 倍（1,617,569/19,409）、corridor は MBVD 比 約 42 倍（2,002,383/47,744）、8m_vs_9m は MBVD 比 約 11.7 倍（320,452/27,413）。
- 留意点（筆者）: PS-RWM のステップ数には LLM の推論トークン（Appendix C）は含まれない。Table 4 は環境ステップのみの比較である。

**サンプル効率・オフライン（Table 5, p.8, p.10）**: halfcheetah-medium-v2 の入れ子の 4 つの部分集合（1%〜100%）。PS-RWM は 1%（10 軌跡・10,000 遷移）だけで有効なコントローラを構築した。エージェントは状態から制御行動を予測する Matérn カーネルリッジ回帰を使い、D4RL 正規化スコア 41.03（デモ軌跡の平均スコア 40.886 と同程度）。追加の環境インタラクションもタスク固有の RL もない（p.8）。

| Method | 1% | 10% | 30% | 100% |
|---|---|---|---|---|
| BC | 25.5 | 42.1 | 42.5 | 42.5 |
| TD3+BC | 24.9 | 47.9 | 48.3 | 48.4 |
| IQL | 25.3 | 46.1 | 47.0 | 47.4 |
| CQL | 40.9 | 46.7 | 48.8 | 49.1 |
| BEAR | 18.7 | 42.6 | 42.9 | 42.8 |
| DT | 37.1 | 41.6 | 42.1 | 42.3 |
| PS-RWM | 41.0 | 42.5 | 41.9 | 42.7 |

（出典: p.10, Table 5。PS-RWM の 1% が全手法中最高。データ量を増やすと 41.0 → 42.7 でほぼ横ばいとなり、10% 以降は複数のベースライン（30% では CQL・TD3+BC・IQL・BC・BEAR・DT のうち PS-RWM 41.9 を上回るのは CQL 48.8・TD3+BC 48.3・IQL 47.0・BC 42.5・BEAR 42.9・DT 42.1、100% では BEAR 42.8 なども）が上回る）

Figure 4（p.10）の図中数値: 各手法の 100% データ時スコアに対する相対スコア。1% データでは BEAR 43.7%・TD3+BC 51.4%・IQL 53.4%・BC 60.0%・CQL 83.3%・DT 87.7%・PS-RWM 96.0%。10% データでは BEAR 99.5%・TD3+BC 99.0%・IQL 97.3%・BC 99.1%・CQL 95.1%・DT 98.3%・PS-RWM 99.5%（100% データ時は全て 100.0%）。筆者による検算: PS-RWM 41.0/42.7 ≒ 96.0%、BEAR 18.7/42.8 ≒ 43.7% で整合。

**決定メカニズム（Section 5.1, p.9–p.10）**:

- SMAC（オンライン）: PS-RWM と QMIX を 4 シナリオで比較。味方の死亡率の平均は PS-RWM 34.80% 対 QMIX 84.45%、味方に損失のないエピソード率は全シナリオで PS-RWM が上回る（最大差は 3s_vs_5z の 74.67% 対 13.67%）（p.10, Table 6）。

| シナリオ | QMIX | PS-RWM |
|---|---|---|
| **Allied Death Rate(↓)** | | |
| 3s_vs_5z | 51.78 | 8.56 |
| 8m_vs_9m | 86.29 | 53.83 |
| 3s5z_vs_3s6z | 99.79 | 39.08 |
| corridor | 99.94 | 37.72 |
| Average | 84.45 | 34.80 |
| **Zero-Death Episode Rate(↑)** | | |
| 3s_vs_5z | 13.67 | 74.67 |
| 8m_vs_9m | 0.00 | 1.67 |
| 3s5z_vs_3s6z | 0.00 | 0.67 |
| corridor | 0.00 | 3.33 |
| Average | 3.42 | 20.08 |

（出典: p.10, Table 6。↓ は低いほど良い、↑ は高いほど良い。PDF 原本と照合済み）

筆者による再計算: 平均は QMIX 84.45・PS-RWM 34.80（一致）、ゼロ死亡率の平均 QMIX 3.42・PS-RWM 20.09（表は 20.08、丸め差）。

- 3s5z_vs_3s6z の行動列（Figure 5, p.11）: PS-RWM は kiting（Stalker が攻撃の合間に繰り返し後退）と focus fire（5 体の Zealot が steps 16–25 で敵 Stalker E8 に集中攻撃し、その後そろって E7 に切り替え）を示す。QMIX は後退が少なく標的が分散する（Figure 6: step 16 で味方 Stalker 3 体が後退、step 22 で味方 Zealot 5 体（A3–A7）が敵 Stalker E8 に集中）。
- Maze2D（オフライン）: maze2d-large は加速度で点質量を制御し、ゴール領域内にいる間だけ報酬を得る。ゴール到達後もエピソードが続くため、運動量が大きいと領域外に出てしまう。ゴール領域内で中心から離れる向きに動いている記録状態で、PS-RWM は現在の速度に逆らう行動を 99.87% 選ぶ。データセット中の行動は 28.64% だけ（p.10）。

**解釈可能性（Section 5.2, p.10–p.12）**: ニューラルポリシーと違い、合成プログラムは決定ルールを直接読める。

- 3s5z_vs_3s6z のコード（Listing 1, p.12。省略版。完全版は Listing 5, p.38）: Stalker は最も近い見えている敵 Zealot が 2.8 マップ単位以内になると後退を始め、直近の攻撃から 4 ステップ未満の間は閾値が 5.7 に上がる。後退中は見えている敵から離れる向きに動き、近い敵ほど大きな重みで逃走方向を決める（実装は距離の 2 乗の逆数で重み付け）。後退不要になれば射程内の標的を攻撃に戻る。Zealot は見えている敵 Stalker を距離・体力・シールドで優先順位付けし（スコアは体力割合×0.2＋シールド割合×0.1＋距離×2 の最小）、射程内なら攻撃、そうでなければ接近する。共通の標的規則により複数の Zealot が独立に同じ敵に収束し、focus fire が生じる。
- maze2d-large のコード（Listing 2, p.12）: 目標中心までの変位 (dx, dy) から目標速度を計算し（速度は max_speed と goal_position_gain × 距離の小さい方）、その目標速度と現在速度 v の差に velocity_gain を掛け、drag_compensation × v を加えて [-1,1] にクリップした行動を出す。ゴール中心を行き過ぎると目標速度が反転するため、離れ続けずに制動する。これが Section 5.1 のゴール領域内の挙動を説明する。

**ソースコードあり vs なし（Section 6.1, p.15–p.16）**: 同じ基盤モデル・推論強度・タスク指示・環境バージョン。ソースなし条件はタスク記述と公開インタフェース文書のみに依拠。どちらも同じ観測・行動インタフェースで、環境フィードバックによる改良が可能。

| Benchmark | Scenario | Model-Free RL | PS-RWM Without RWM | PS-RWM With RWM |
|---|---|---|---|---|
| SMAC | 3s_vs_5z | 69.79±28.36 | 100.00±0.00 | 100.00±0.00 |
| SMAC | 8m_vs_9m | 94.79±6.51 | 79.00±7.00 | 85.33±18.18 |
| SMAC | 3s5z_vs_3s6z | 6.25±5.41 | 93.00±8.19 | 100.00±0.00 |
| SMAC | corridor | 0.00±0.00 | 94.00±7.94 | 99.33±1.15 |
| SMAC | Average | 42.71±5.32 | 91.50±4.18 | 96.17±4.47 |
| MPE | Spread(3 agents) | -74.10±7.43 | -47.26±0.47 | -47.52±0.21 |
| MPE | Reference | -9.94±0.35 | -8.58±0.09 | -8.40±0.19 |
| MPE | Speaker-Listener | -8.28±0.24 | -7.58±0.11 | -7.48±0.23 |
| MPE | Spread(5 agents) | -186.36±2.39 | -83.21±0.68 | -82.71±0.67 |
| MPE | Average | -69.67±1.21 | -36.66±0.33 | -36.53±0.11 |
| MiniGrid | DoorKey(8×8) | 0.00±0.00 | 100.00±0.00 | 100.00±0.00 |
| MiniGrid | FourRooms | 1.33±1.15 | 100.00±0.00 | 100.00±0.00 |
| MiniGrid | Dynamic Obstacles(8×8) | 90.67±4.16 | 100.00±0.00 | 100.00±0.00 |
| MiniGrid | Memory(S17,random) | 22.00±19.08 | 100.00±0.00 | 100.00±0.00 |
| MiniGrid | Average | 28.50±4.27 | 100.00±0.00 | 100.00±0.00 |
| Box2D | LunarLander(no wind) | 228.44±15.70 | 291.38±2.19 | 289.60±1.29 |
| Box2D | LunarLander(wind) | 148.37±29.76 | 280.83±2.30 | 277.57±3.74 |
| Box2D | BipedalWalker | 208.81±62.35 | 236.03±79.24 | 295.62±7.63 |
| Box2D | BipedalWalkerHardcore | -95.94±5.13 | -28.22±28.59 | -13.38±19.17 |
| Box2D | Average | 122.42±17.62 | 195.01±23.64 | 212.35±5.71 |

（出典: p.15, Table 7。平均 ± 標本標準偏差（3 回）。Model-Free RL 列は QMIX（SMAC）・MAPPO（MPE）・DQN（MiniGrid）・PPO（Box2D）に相当し、値は Table 10 の同名セルと一致する（DoorKey のみ Table 9 の Dense 11.67 は報酬を足した別設定のため値が異なる）。PS-RWM の値は開発検証スコア。PDF 原本の太字位置: 3s_vs_5z は Without・With とも 100.00、8m_vs_9m は Model-Free RL の 94.79、3s5z_vs_3s6z と corridor は With、Spread(3 agents) は Without（−47.26）、Reference・Speaker-Listener・Spread(5 agents) は With、MiniGrid は Without・With とも 100.00（Average も同様）、LunarLander 2 種は Without（291.38 / 280.83）、BipedalWalker・BipedalWalker Hardcore は With、平均行は SMAC・MPE・Box2D で With、MiniGrid は両方）

- 平均スコア: SMAC は 91.50（Without）対 96.17（With）、MPE は −36.66 対 −36.53、MiniGrid は両者 100.00、Box2D は 195.01 対 212.35。Model-Free RL の平均は SMAC 42.71・MPE −69.67・MiniGrid 28.50・Box2D 122.42（p.15, Table 7）。筆者再計算の平均 SMAC With 96.16（表 96.17）など丸め差のみ。
- 8 シナリオで With RWM が高く、3 シナリオで Without が高く、5 シナリオは同点（筆者が表から数えると、With 優位: 8m_vs_9m・3s5z_vs_3s6z・corridor・Reference・Speaker-Listener・Spread(5 agents)・BipedalWalker・BipedalWalker Hardcore、Without 優位: Spread(3 agents)・LunarLander 2 種、同点: 3s_vs_5z と MiniGrid 4 種。本文の記述と一致）。MiniGrid 4 タスクと 3s_vs_5z は両条件とも 100%。MPE の差は 0.50 未満と本文にあるが、Spread(5 agents) の差は 83.21−82.71=0.50 ちょうど（筆者気づき）。Box2D は LunarLander 2 種で Without が僅かに高く、BipedalWalker 2 種で With が高い。最大差は BipedalWalker-v3（236.03±79.24 → 295.62±7.63）で、ソースなし条件はセッション間のばらつきも大きい（p.15）。

**オフライン Kitchen（Table 8, p.15–p.16）**: 両条件とも同じ完全なオフラインデータ・4 つのタスク目標・公開ポリシーインタフェースを使う。With 条件は環境実装と実装ノート（オブジェクト座標・タスク完了閾値）にもアクセスする。各条件で非ニューラルポリシーを 3 つ構築し（環境インタラクションなし）、同じ 100 シードで評価。Full completion は 4 タスク全てを完了したエピソードの割合。

| Dataset | Score: Without RWM | Score: With RWM | Full completion(%): Without RWM | Full completion(%): With RWM |
|---|---|---|---|---|
| kitchen-complete | 60.75±31.95 | 84.25±8.11 | 41.00±37.99 | 63.33±17.04 |
| kitchen-partial | 40.92±12.88 | 96.17±2.84 | 3.00±5.20 | 92.33±5.69 |

（出典: p.16, Table 8。3 回の独立構築の平均 ± 標本標準偏差。PDF 原本の太字は With RWM 列の 4 値全て）

特に成功した実演が少ない kitchen-partial で差が大きい（フル完了率 3.00 → 92.33）。データセットのサイズは Appendix A.2.1（Kitchen: complete 3,680・partial 136,950 遷移）。

### Ablation・分析

**ソースアクセスの効果の具体例（Section 6.2, p.16、Appendix D.4–D.5, p.36–p.37）**:

- FourRooms（オンライン）: 環境の幾何とドア規則を決定ロジックに取り込む。各内壁に開口部が 1 つだけという規則から、未観測の壁を推論できる。ソースなしのポリシーは観測から地図を作り、未知領域を探索する。どちらも成功率 100% だが、平均行動数は With 28.4 対 Without 34.4（p.16）。Appendix D.4: With 条件の選択済み 3 プログラムはいずれも、候補となる壁・ドア配置を観測のたびに更新し、構造予測を探索の誘導に使う（うち 2 つは推論した自由セルも経路計画に使い、残る 1 つは観測済みセルだけで経路を引き、配置モデルは情報価値の高い探索目標の選択に使う）。3 つとも、これらの配置規則を実装する前に FourRooms ジェネレータを調べた記録が開発履歴に残る。ソースなし条件の 3 プログラムは観測済みセルから地図を構築し、未知に面するフロンティアへ探索する（p.36）。Table 24: 6 プログラムの完全な開発検証（セッションあたり 100 エピソード）は全て成功率 100%。3 セッションをプールした平均行動数は With 28.40・Without 34.39。両条件の検証シードの記録セットは異なり、成功率が開発終了条件で、行動数は選択済みプログラムの実行の記述（p.36）。

| RWM access | Session 1 | Session 2 | Session 3 | All |
|---|---|---|---|---|
| With | 30.56 | 25.73 | 28.91 | 28.40 |
| Without | 35.77 | 29.09 | 38.31 | 34.39 |

（出典: p.36, Table 24。各セッション 100 エピソード・成功率 100%）

- Kitchen（オフライン）: 記録された報酬はタスクの進捗を示すが、どのオブジェクトが目標状態に達したかは直接示さない。タスク完了規則を調べることで、異なる行動列の結果を区別してデータを整理できる。ステップ 60 で同じ報酬になる 2 つの記録区間で、次に基準配置に達するオブジェクトはそれぞれ下側バーナーとケトル。PS-RWM はこれらのイベントで行動列をオブジェクト別にラベル付けし、報酬の入らないバーナーに関連する行動がケトルの参照集合に入らないようにする（p.16）。Appendix D.5（p.36–p.37）: D4RL の登録は Complete と Partial に同じ環境・4 つの得点目標を割り当てる。Kitchen のインタフェースは 9 次元の正規化行動で、コントローラが直前の関節位置と較正済み上下限から関節位置要求に変換する。次の公開観測は 9 個のロボット位置・21 個のオブジェクト座標・30 個の目標座標。タスクコードは 7 つのオブジェクトの基準配置を定義し、この 2 タスクで有効な目標は 4 つ。エピソード開始時は 4 つとも未完了で、新たに完了するごとに 1 点、全て完了で終了。登録された時間制限は 280 ステップ。

Kitchen のオブジェクトと基準配置（Listing 3, p.37。観測インデックスは公開観測のもの。到達判定は基準配置とのノルムが 0.30 未満）:

| オブジェクト | 観測インデックス | 基準配置 | 得点目標 |
|---|---|---|---|
| bottom burner | 11, 12 | −0.88, −0.01 | いいえ |
| top burner | 15, 16 | −0.92, −0.01 | いいえ |
| light switch | 17, 18 | −0.69, −0.05 | はい |
| slide cabinet | 19 | 0.37 | はい |
| hinge cabinet | 20, 21 | 0.0, 1.45 | いいえ |
| microwave | 22 | −0.75 | はい |
| kettle | 23–29 | −0.23, 0.75, 1.62, 0.99, 0, 0, −0.06 | はい |

（出典: p.37, Listing 3。得点目標は targets = (microwave, kettle, light switch, slide cabinet)。行動は clip(2·clip(action,−1,1), 速度境界) を速度とし、last_q + dt·velocity を位置境界でクリップして関節位置要求にする）

  - 完了イベントから実演区間へ（Listing 4, p.37）: 7 つのオブジェクトそれぞれについて全記録観測に同じ距離判定をかけ、最初の到達ステップをイベントとする。時間順に並べ、直前のイベントから当該イベントまでの区間を、得点目標なら「その目標の参照集合」に入れる。バーナーやヒンジ戸棚の到達も区間を閉じるため、その行動が次の目標の集合に入らない。最後の観測された完了より後の行動にはラベルが付かない。Partial のセグメント 22 は microwave がステップ 51、bottom burner がステップ 120 で最初に到達。セグメント 109 は microwave がステップ 45、kettle がステップ 87。Listing 4 を適用すると、元の Partial ファイルの行動行 5,453–5,521 と 24,548–24,589（ゼロ始まり・両端含む）となり、アーカイブされた kettle の参照集合には後者のみが入る。ラベルは行動列の観測された結果を表し、個々の行動の必要性の判定には同じ状態での代替行動の証拠が要る。実行時のポリシーは現在の公開観測とエピソード履歴のみを持ち、目標が許容範囲に入ったことを覚えておき、次の未完了目標について近傍例を検索して 9 成分の行動を予測する。

**課題条件の分析（Section 7, p.17–p.20）**:

*7.1 スパース報酬*: 公平のため、コーディングエージェントに渡すソースにはスパース報酬の実装のみを含め、報酬シェイピング項は全て取り除く。

| Benchmark | Scenario | RL Dense | RL Sparse | PS-RWM Dense | PS-RWM Sparse |
|---|---|---|---|---|---|
| SMAC | 3s5z_vs_3s6z | 6.25±5.41 | 0.00±0.00 | 100.00±0.00 | 100.00±0.00 |
| SMAC | 3s_vs_5z | 69.79±28.36 | 0.00±0.00 | 100.00±0.00 | 100.00±0.00 |
| SMAC | 8m_vs_9m | 94.79±6.51 | 0.00±0.00 | 85.33±18.18 | 55.67±1.53 |
| SMAC | corridor | 0.00±0.00 | 0.00±0.00 | 99.33±1.15 | 100.00±0.00 |
| MiniGrid | DoorKey(8×8) | 11.67±5.77 | 0.00±0.00 | 100.00±0.00 | 100.00±0.00 |
| Box2D | LunarLander(no wind) | 228.44±15.70 | -11.33±16.29 | 289.60±1.29 | 100.00±0.00 |
| Box2D | LunarLander(wind) | 148.37±29.76 | -18.67±11.02 | 277.57±3.74 | 97.33±1.15 |

（出典: p.17, Table 9。SMAC は勝率(%)・MiniGrid は成功率(%)・Box2D はエピソードリターン、3 シードの平均 ± 標準偏差。RL ベースラインは QMIX（SMAC）・DQN（MiniGrid）・PPO（Box2D）。RL と PS-RWM は報酬設定ごとに別々に学習/合成。太字は各報酬設定内で RL と PS-RWM の高い方。PDF 原本で確認した太字位置: RL Dense の 8m_vs_9m（94.79±6.51）、PS-RWM Dense は 3s5z_vs_3s6z（100.00）・3s_vs_5z（100.00）・corridor（99.33±1.15）・DoorKey（100.00）・LunarLander 2 種（289.60±1.29 / 277.57±3.74）、PS-RWM Sparse は 3s5z_vs_3s6z・3s_vs_5z・8m_vs_9m（55.67±1.53）・corridor・DoorKey（いずれも 100.00 または 55.67）・LunarLander 2 種（100.00±0.00 / 97.33±1.15）。8m_vs_9m の Dense のみ RL が高い）

- 従来 RL はスパース報酬で性能が大きく劣化する。QMIX と DQN は成功エピソードを得られず、PPO は着陸性能が顕著に低下。PS-RWM は SMAC・MiniGrid で成功/勝率がほぼ変わらない（8m_vs_9m のみ 85.33 → 55.67 と低下）。Box2D でもほぼ完全な着陸成功を維持。スパース設定での数値的なリターンの低下は、報酬シェイピングを除去した結果であり、制御性能の劣化を反映しない（p.17）。
- DoorKey は元々終端報酬のみのため、ポテンシャルベースのシェイピングを足したデンス版を追加している（Appendix A.4.1, p.30。式は下記）。
- オフライン: Table 2 で PS-RWM は Maze2D の 3 レイアウト全てでベースラインを上回る。maze2d-large では代表的な構築で正の報酬が記録遷移の 1% 未満。それでも記録された動きと環境力学から、ナビゲーションと速度制御の戦略を構築できる。AntMaze でも正のリターンのない軌跡から歩行に関するルールを導けるが、データセット間で成績にばらつきが残る（p.17）。

*7.2 部分観測*: MiniGrid（DoorKey・FourRooms・Dynamic Obstacles・Memory で Full / 7×7 / 5×5）と SMAC（視野半径 15 / 9 / 5）で観測範囲を変える。PS-RWM は既定（MiniGrid は 7×7、SMAC は半径 9）で合成したポリシーをそのまま再利用し、「相互作用なし 1 回改訂」も評価する。

| Benchmark | Scenario | Observation | RL Baseline | PS-RWM Original Policy | PS-RWM One-Round Revision |
|---|---|---|---|---|---|
| MiniGrid | DoorKey(8×8) | Full | 0.00±0.00 | 0.00±0.00 | 100.00±0.00 |
| MiniGrid | DoorKey(8×8) | 7×7 | 0.00±0.00 | 100.00±0.00 | - |
| MiniGrid | DoorKey(8×8) | 5×5 | 0.00±0.00 | 0.00±0.00 | 100.00±0.00 |
| MiniGrid | FourRooms | Full | 2.67±2.31 | 11.33±0.58 | 100.00±0.00 |
| MiniGrid | FourRooms | 7×7 | 1.33±1.15 | 100.00±0.00 | - |
| MiniGrid | FourRooms | 5×5 | 3.33±3.06 | 1.00±1.00 | 98.67±1.53 |
| MiniGrid | Dynamic Obstacles(8×8) | Full | 4.67±8.08 | 1.33±2.31 | 100.00±0.00 |
| MiniGrid | Dynamic Obstacles(8×8) | 7×7 | 90.67±4.16 | 100.00±0.00 | - |
| MiniGrid | Dynamic Obstacles(8×8) | 5×5 | 87.33±3.06 | 0.00±0.00 | 100.00±0.00 |
| MiniGrid | Memory(S17,random) | Full | 40.00±24.25 | 0.00±0.00 | 100.00±0.00 |
| MiniGrid | Memory(S17,random) | 7×7 | 22.00±19.08 | 100.00±0.00 | - |
| MiniGrid | Memory(S17,random) | 5×5 | 49.33±5.03 | 0.00±0.00 | 100.00±0.00 |
| SMAC | 3s_vs_5z | 15s | 66.00±43.35 | 100.00±0.00 | 100.00±0.00 |
| SMAC | 3s_vs_5z | 9s | 69.79±28.36 | 100.00±0.00 | - |
| SMAC | 3s_vs_5z | 5s | 83.67±25.70 | 93.33±0.58 | 96.33±1.53 |
| SMAC | 8m_vs_9m | 15s | 96.67±2.52 | 97.67±1.15 | 71.33±3.51 |
| SMAC | 8m_vs_9m | 9s | 94.79±6.51 | 85.33±18.18 | - |
| SMAC | 8m_vs_9m | 5s | 95.33±1.53 | 4.00±1.73 | 1.67±1.15 |
| SMAC | 3s5z_vs_3s6z | 15s | 21.67±36.67 | 100.00±0.00 | 100.00±0.00 |
| SMAC | 3s5z_vs_3s6z | 9s | 6.25±5.41 | 100.00±0.00 | - |
| SMAC | 3s5z_vs_3s6z | 5s | 31.00±53.69 | 5.67±1.53 | 34.00±6.08 |

（出典: p.18, Table 10。3 シードの平均 ± 標準偏差。「-」は該当なし（既定設定のため改訂版は評価しない）。SMAC の Observation 列は視野半径 15s / 9s / 5s）

- 広い観測が必ずしも RL 性能を上げるわけではない。DQN は履歴を要する MiniGrid タスクで苦戦し、QMIX は視野半径によって大きく変動する。PS-RWM は MiniGrid 4 タスクとも元の 7×7 観測で成功率 100%。合成ポリシーは記憶と状態推論を明示的に含む（Memory のポリシーは観測済みの手がかりを保持、FourRooms のポリシーは蓄積した情報から未観測の地図構造を推論）。観測次元を変えて直接流用すると、観測の扱いの不整合で大きく劣化するが、ソース誘導の相互作用なし 1 回改訂で、Full と 5×5 の両方でほぼ完全な成功率を回復する（p.18）。
- SMAC は視野半径を変えても観測ベクトルの形式が保たれるため元のポリシーをそのまま実行できる。視野拡大時は PS-RWM が強い性能を維持し評価した全シナリオで QMIX を上回る。視野制限時はタスク依存で、近傍ユニットの情報に決定ルールが依存するポリシーは大きく劣化する。1 回の改訂は一部のシナリオで改善するが、以前有効だった戦略を弱めることもある（p.18）。

*オフライン BabyAI（Table 11, p.19）*: 7×7 / 5×5 / 3×3 の局所観測。同じオフライン軌跡を使い、小さいビューは一貫した空間クロップで得る。各合成ポリシーは独立に構築され、同じ 100 シードで評価。

| Task | Method | 7×7 Success(%) | 7×7 Length | 5×5 Success(%) | 5×5 Length | 3×3 Success(%) | 3×3 Length |
|---|---|---|---|---|---|---|---|
| GoToRedBall | PS-RWM | 100.0 | 5.4 | 100.0 | 6.0 | 100.0 | 9.0 |
| GoToRedBall | BC | 94.3 | 9.3 | 94.7 | 10.6 | 89.7 | 17.1 |
| GoToRedBall | TD3+BC | 91.7 | 11.0 | 92.7 | 11.0 | 91.3 | 15.9 |
| GoToRedBall | IQL | 93.0 | 10.3 | 92.7 | 11.8 | 87.0 | 19.1 |
| GoToRedBall | CQL | 96.3 | 8.5 | 95.3 | 9.5 | 97.0 | 13.7 |
| GoToRedBall | BEAR | 90.3 | 11.8 | 89.7 | 12.8 | 85.3 | 20.2 |
| GoToRedBall | DT | 98.7 | 8.4 | 99.0 | 9.7 | 98.0 | 13.7 |
| GoToLocal | PS-RWM | 100.0 | 4.9 | 100.0 | 5.5 | 100.0 | 8.3 |
| GoToLocal | BC | 73.7 | 30.9 | 74.3 | 30.6 | 75.0 | 31.0 |
| GoToLocal | TD3+BC | 75.7 | 29.5 | 73.3 | 29.4 | 73.7 | 30.8 |
| GoToLocal | IQL | 74.0 | 30.2 | 73.3 | 31.1 | 71.7 | 32.4 |
| GoToLocal | CQL | 76.3 | 29.4 | 75.0 | 29.2 | 69.7 | 32.1 |
| GoToLocal | BEAR | 73.0 | 29.5 | 70.0 | 30.8 | 71.0 | 31.5 |
| GoToLocal | DT | 80.3 | 26.2 | 79.0 | 26.8 | 82.7 | 28.3 |
| GoToSeq | PS-RWM | 100.0 | 60.2 | 98.3 | 134.3 | 100.0 | 135.8 |
| GoToSeq | BC | 52.0 | 668.4 | 50.3 | 685.6 | 41.7 | 781.3 |
| GoToSeq | TD3+BC | 41.0 | 735.0 | 40.3 | 764.2 | 34.3 | 814.1 |
| GoToSeq | IQL | 53.3 | 662.4 | 51.7 | 668.7 | 47.0 | 735.8 |
| GoToSeq | CQL | 55.0 | 640.2 | 49.7 | 687.0 | 42.3 | 785.2 |
| GoToSeq | BEAR | 56.7 | 642.3 | 34.7 | 830.7 | 26.0 | 891.3 |
| GoToSeq | DT | 70.3 | 577.1 | 71.3 | 577.7 | 73.3 | 558.2 |
| PutNextLocal | PS-RWM | 100.0 | 12.2 | 100.0 | 12.8 | 100.0 | 18.3 |
| PutNextLocal | BC | 11.7 | 121.1 | 12.7 | 119.5 | 11.0 | 120.6 |
| PutNextLocal | TD3+BC | 13.7 | 119.6 | 10.0 | 120.9 | 14.3 | 118.8 |
| PutNextLocal | IQL | 9.3 | 121.3 | 14.3 | 116.6 | 14.3 | 119.2 |
| PutNextLocal | CQL | 19.0 | 116.2 | 15.3 | 117.9 | 18.7 | 116.3 |
| PutNextLocal | BEAR | 14.3 | 117.6 | 16.7 | 116.6 | 14.3 | 120.2 |
| PutNextLocal | DT | 12.7 | 119.1 | 13.0 | 118.2 | 15.7 | 116.8 |
| UnlockLocalDist | PS-RWM | 100.0 | 16.1 | 100.0 | 19.0 | 100.0 | 26.8 |
| UnlockLocalDist | BC | 53.7 | 294.1 | 62.0 | 269.9 | 49.0 | 338.7 |
| UnlockLocalDist | TD3+BC | 38.3 | 364.6 | 36.7 | 376.3 | 47.3 | 340.0 |
| UnlockLocalDist | IQL | 58.0 | 276.1 | 50.0 | 316.3 | 61.3 | 308.1 |
| UnlockLocalDist | CQL | 50.7 | 297.1 | 47.7 | 316.2 | 47.3 | 334.4 |
| UnlockLocalDist | BEAR | 35.0 | 397.2 | 27.3 | 430.4 | 40.3 | 379.7 |
| UnlockLocalDist | DT | 84.7 | 165.5 | 83.7 | 193.8 | 80.0 | 217.8 |
| BossLevel | PS-RWM | 95.7 | 158.6 | 91.0 | 248.5 | 95.3 | 232.9 |
| BossLevel | BC | 30.7 | 1072.2 | 30.7 | 1074.7 | 28.0 | 1097.3 |
| BossLevel | TD3+BC | 30.7 | 1078.4 | 29.3 | 1069.4 | 30.0 | 1080.9 |
| BossLevel | IQL | 32.3 | 1055.7 | 31.0 | 1073.8 | 26.0 | 1110.5 |
| BossLevel | CQL | 23.3 | 1142.3 | 21.0 | 1150.7 | 19.7 | 1165.4 |
| BossLevel | BEAR | 23.3 | 1135.7 | 19.0 | 1156.8 | 16.0 | 1205.2 |
| BossLevel | DT | 45.3 | 1003.8 | 39.3 | 1027.8 | 41.3 | 1011.6 |

（出典: p.19, Table 11。Length は失敗・タイムアウトを含む平均エピソード長（ステップ））

- 視野が狭くなると主に必要行動数が増える。GoToSeq のポリシーは 7×7 と 3×3 の両方で成功率 100% だが、平均エピソード長が大きく増える（60.2 → 135.8）。一部のオフライン学習ベースラインは視野低下で成功率が下がり、エピソードが長くなる。生成プログラムの分析から、PS-RWM は欠けた情報を補うために記憶を明示的に保持している。例: GoToRedBall のポリシーは履歴観測から相対地図を作り、PutNextLocal のポリシーは物体位置と実行済みの行動を記憶して物体配置を誘導する（p.19）。
- まとめ: 読める世界モデルは明示的な記憶と状態推論により部分観測下の意思決定を支える。コーディングエージェントは追加の RL 学習なしにポリシーを観測条件の変化へ適応できる。ただし適応の成否は、生成された決定ロジックと実行時に使える情報の整合に依存する（p.20）。

*7.3 環境バリエーションへの汎化（Table 12, p.20）*: 2 つの設定。元のポリシーの直接実行と、1 回のソース誘導改訂（元のポリシー・対象タスク記述・環境ソースだけを使い、環境インタラクションも実行フィードバックもなし）。

| Benchmark | Scenario | PS-RWM Default Policy | PS-RWM One-Round Revision |
|---|---|---|---|
| SMAC | 8m_vs_9m | 85.33±18.18 | - |
| SMAC | 10m_vs_11m | × | 94.33±3.21 |
| SMAC | 5m_vs_6m | × | 13.67±3.79 |
| SMAC | 27m_vs_30m | × | 0.00±0.00 |
| MiniGrid | Dynamic Obstacles(8×8) | 100.00±0.00 | - |
| MiniGrid | Dynamic Obstacles(16×16) | 83.67±1.00 | 100.00±0.00 |
| MiniGrid | Dynamic Obstacles(6×6, Random) | 15.33±2.52 | 100.00±0.00 |
| MiniGrid | Dynamic Obstacles(5×5, Random) | 18.67±2.31 | 100.00±0.00 |

（出典: p.20, Table 12。SMAC は勝率(%)・MiniGrid は成功率(%)。シードごと 100 エピソード、3 シードの平均 ± 標準偏差。× は観測形式の不整合による実行失敗。Default Policy は 8m_vs_9m と Dynamic Obstacles(8×8) で合成したポリシーを無修正で対象に適用。「-」は該当なし）

- SMAC: ユニット数の変更で観測構造が変わり、元のポリシーは対象シナリオで直接実行できない。1 回の改訂で 3 つの変種全てで実行可能性が回復し、規模が近い 10m_vs_11m では高い勝率（94.33±3.21）。ただし戦力比や戦闘規模が大きく変わると性能は限定的（5m_vs_6m 13.67±3.79、27m_vs_30m 0.00±0.00）。MiniGrid は観測インタフェースが互換なので元のポリシーを直接実行でき、ランダム配置では性能が低下するが（6×6 Random 15.33±2.52、5×5 Random 18.67±2.31）、相互作用なしの 1 回改訂で 3 つの対象設定全てで成功率 100%（p.20）。
- SMAC の変種（Table 18, p.31）と MiniGrid の変種（Table 19, p.31）:

| Scenario | Ally Units | Enemy Units | Difficulty |
|---|---|---|---|
| 8m_vs_9m | 8 Marines | 9 Marines | Hard |
| 5m_vs_6m | 5 Marines | 6 Marines | Hard |
| 10m_vs_11m | 10 Marines | 11 Marines | Hard |
| 27m_vs_30m | 27 Marines | 30 Marines | Hard+ |

（出典: p.31, Table 18。8m_vs_9m 基準の SMAC 変種）

| Scenario | Initial positions |
|---|---|
| Dynamic Obstacles(8×8) | Fixed |
| Dynamic Obstacles(16×16) | Fixed |
| Dynamic Obstacles(6×6, Random) | Random |
| Dynamic Obstacles(5×5, Random) | Random |

（出典: p.31, Table 19。Initial positions はエージェントと障害物の両方）

**部分観測・疎報酬・汎化の設定詳細（Appendix A.4, p.29–p.31）**:

- SMAC のスパース報酬: 環境組み込みの reward_sparse パラメータで QMIX のデンス/スパースを切り替え（False でデンス、True でスパース）。各報酬設定で QMIX を 3 つの乱数シード・シードあたり 200 万環境ステップで独立学習し、最終ポリシーを 100 エピソード評価。PS-RWM 用には中間のダメージ・撃破報酬項を環境実装から取り除き、終端の勝敗報酬は残した環境ソースを与え、開発評価もこのスパース環境で行う（p.29–p.30）。
- MiniGrid DoorKey-8×8 のデンス版: 終端報酬に加えポテンシャルベースのシェイピング r_t^dense = r_t^sparse + 0.99·Φ(s_{t+1}) − Φ(s_t)。Φ(s) = −[k + min(d/14, 1)]/3。d は現在のサブゴールまでのマンハッタン距離、k はタスク進捗（k=2: 鍵取得前は鍵、k=1: 鍵を持って施錠ドア、k=0: 解錠後はゴール）。真の終了ではポテンシャルを 0 にし、時間切れの打ち切りでは保持する。DQN はこのデンス報酬環境で学習し、PS-RWM は対応する修正環境コードを受け取って同じ報酬定義で開発評価する（p.30）。
- Box2D（LunarLander 風なし/あり）のスパース版: 位置・速度・姿勢・接地に関するシェイピング報酬と燃料ペナルティを取り除く。非終端遷移の報酬は 0、環境定義の成功終了で +100・失敗終了で −100、時間切れのみの終了は 0。割引なしのエピソードリターンは {−100, 0, 100} の値のみを取る。デンス報酬のリターンは中間シェイピング項と燃料ペナルティを累積するため、数値はスパースのものと直接比較できない。スパースでの 100 は成功完了を意味し、デンスより数値が低いことが性能低下を意味しない。PPO はスパース環境で学習、PS-RWM は修正環境コードを受け取る（p.30）。
- MiniGrid 部分観測: 既定は自己中心 7×7 の記号ビュー。ViewSizeWrapper で 5×5 に縮小、FullyObsWrapper で世界座標に固定された全グリッド観測に置換。以降の記号の平坦化・ミッション符号化は共通。Full 観測は可視性と座標表現の両方を変え、小さい局所ビューは入力次元を変える。環境力学・行動空間・報酬・エピソード上限は不変。既定 7×7 で構築した PS-RWM のポリシーを他設定でそのまま再利用し、各対象設定に相互作用なし 1 回改訂も評価（p.30）。
- SMAC 部分観測: 既定の視野半径 9 を 5 または 15 に変更。距離が指定半径以上の敵・味方の特徴行は隠す。観測ベクトル次元・ユニットスロット・距離と相対座標の 9 による正規化は固定。ネイティブな射撃射程 6 と利用可能行動マスクは保持されるため、半径 5 では行動マスクが観測半径外の敵に対する攻撃可否を明かしてしまう可能性が残る。各ポリシーは自分のエージェントに許された局所入力とポリシー内メモリのみで実行する（p.30）。
- BabyAI 部分観測: 既定 7×7 の局所記号ビューと、下辺中央のクロップによる 5×5 / 3×3。PS-RWM はクロップ後の観測を直接受け取り、学習ベースラインは保持領域外のセルを unseen トークンで符号化する。全ビュー設定でタスクあたり同じ 2,000 本の専門家軌跡を使う。各タスク・ビューサイズで PS-RWM ポリシーを独立に構築・凍結してから 100 の共有環境シードで評価する。成功率と、失敗・タイムアウトを含む平均エピソード長を報告（p.30）。

**ソース有無比較の実行条件（Appendix A.3, p.29）**: SMAC・MPE・MiniGrid・Box2D の両条件はタスク記述・インタフェース文書・開発プロンプト・試行フィードバックを共有し、環境コードを開発中に受け取るのは RWM あり条件だけ。実行時は両条件とも公開観測とポリシー内メモリのみを使い、シナリオ名やエピソードステップのフィールドは使わない。SMAC・MPE の各エージェントは自分の観測と行動履歴のみで別プロセスとして動く（SMAC は合法行動マスクも）。フィードバックはスコアと記録された観測・行動・報酬・エピソード終了を含む。両条件の公開実行インタフェース:

| Environment | Public execution interface shared by both conditions |
|---|---|
| SMAC | Each unit's local observation, legal-action mask,and own previous action;one legal discrete action per decision. |
| MPE | Each agent's local observation and its own bounded continuous action;in Speaker-Listener,the two roles communicate through environment messages. |
| MiniGrid | A flattened symbolic observation containing the 7×7 local view and the task instruction;three discrete actions in Dynamic Obstaclesand seven in the other three tasks. |
| Box2D | Frozen PPO-normalized and clipped observations;bounded continuous actions for the lander or walker. |

（出典: p.29, Table 17）

Kitchen の比較では、両条件で同じオフラインデータ・タスク目標・公開インタフェースを与え、RWM あり条件のみ環境コードと実装詳細（オブジェクトの基準配置・完了閾値）を追加する。凍結ポリシーは公開観測とエピソード履歴で同じ 100 シードで評価する（p.29）。

**方針構築のケーススタディ（Appendix D, p.33–p.36）**: LLM が手順を指定し、数値ルーチンが非ニューラルモデルを当てはめ、凍結プログラムが得られたルールを実行する。

- D.1 Hopper: hopper-medium-replay-v2 の 2 つの構築（Run A は policy の最終内部改訂 v3、Run B は policy-2 の v2）。最初に分岐したのは当てはめサンプルを定義するスクリプト。Run A は「より長く平均報酬の高いソース区間のほうが行動のグループ当てはめを改善する」と判断し、距離ベースのカーネルフォールバックで参照点から遠い局所外挿を抑制（方針 A: 持続的な記録行動に基づく局所回帰＋支持の薄い状態へのフォールバック）。Run B は「高い即時報酬が後続の悪い挙動を伴い得る」と判断し、記録された継続の質で参照点サンプリングとモデル選択を導きつつ姿勢・速度情報を保持（方針 B: 一様参照点と好ましい短い継続に支えられた局所回帰）。Run A は 400 ステップ以上続き平均報酬 2.5 以上のソース区間から 48,000 個の参照点を抽出。Run B は一様な 6,000 個に、最大 100 ステップの記録報酬でサンプリングした 18,000 個を組み合わせた。Run A の最終改訂は局所アフィン回帰に距離依存のカーネルフォールバックを追加。Run B では継続の質がサンプリングと選択に影響したが、最終的な局所回帰は実行時に追加の品質重みを使わない。同じ 100 シード・同じ環境バージョン・1,000 ステップ上限で凍結評価（p.34）。

| Metric | Run A (v3) | Run B (v2) |
|---|---|---|
| D4RL normalized score | 45.81 | 12.52 |
| Mean episode length | 465.88 | 190.39 |

（出典: p.34, Table 22。Run B のほうが低リターン・短いエピソード）

  - LLM の貢献は行動予測に使う行動証拠の定義にあるとしつつ、どちらの定義も、ポリシー自身の行動の下での持続的な制御を保証しない（p.34）。
- D.2 Walker2d: walker2d-medium-replay-v2 の最終内部改訂。LLM は「終了直前でも即時報酬は高いまま残り得る」ため、記録された 100 ステップの継続で行動の質を評価すると分析し、選択では「継続リターンの高い状態での行動予測精度を優先しつつ、全体誤差と静止近傍誤差の項を開発スコアに小さく残す」と判断。結果は 25% のガウスカーネル＋75% の局所アフィン回帰のブレンド。高リターン状態は記録された 100 ステップ継続スコアが当てはめ集合の 75 パーセンタイル以上と定義。選択スコア = 高リターン開発状態の行動 MSE + 0.1×全体 MSE + 0.1×静止近傍 MSE（p.34–p.35）。

| Action MSE | Baseline | Selected |
|---|---|---|
| High-return states, development | 0.0858 | 0.0727 |
| All states, development | 0.1649 | 0.1723 |
| Near-rest states, development | 0.2595 | 0.2578 |
| Near-rest states, separate audit | 0.3227 | 0.3763 |

（出典: p.35, Table 23。選択ブレンドは高リターン状態の誤差と開発集合の静止近傍誤差をわずかに下げ、全体誤差は上がった。これらは記録行動との比較であり、環境リターンの測定ではない）

  - 静止近傍状態は起動条件の代用で、認定された環境リセットではない。別の監査では当該部分集合の行動予測誤差が悪化し、その後パラメータは修正していない。記録は既に記述的分析に使われていたので完全な盲検テストではない。凍結評価は D4RL 正規化スコア 3.72、平均エピソード長 186.45（100 エピソード）。評価報酬式から、エピソードリターン R・長さ T・ステップ時間 Δt・[−1,1] に制限された 6 制御の下で、正味変位は x_T − x_0 ≤ Δt (R − T + 0.006T) を満たす。この上界は 67 エピソードで負で、それらのエピソードで後方への正味変位が確定した。高リターン状態での行動模倣の改善と実際の制御との間にギャップがあることを示すが、単一の原因を特定するものでも、重みなしベースラインのほうが良い環境スコアを出したことを示すものでもない（p.35）。
- D.3 Maze2D: maze2d-large-v1 の 2 つ目の構築（Listing 2 のコントローラ。Section 7.1 で論じた最初の構築は別プログラム）。コーディングエージェントは開発時の予測とパラメータ選択を支える非ニューラルの運動モデルを当てはめた。LLM の分析: 記録された報酬は現在位置に対応し、環境の報酬は行動後に計算される。データ分析には記録ラベルを保持し、予測した次位置で候補の動きを採点する。制動中の移動距離を推定する。選択: 履歴の開始状態から当てはめモデル内でコントローラを比較し、到着遅れと壁への近さを考慮し、仮定した行動ゲインを変えても性能が持続するか確認する。結果の方針: 初期制動・旋回速度フィードバック・ゴール保持を伴うグラフベースのナビゲーションで、配備時にモデルロールアウトは実行しない（p.35）。
  - 根拠データと解釈: スクリプトは 3,999,692 レコードを走査し、構築対話に表示されたのは 52 の異なるレコード。16,726 のフラグメントが境界観測を共有しており、独立エピソードではなく 1 つの連続ソースとして保守的に扱われた。保存された報酬は同じ行の位置に対応する一方、環境は行動で到達した位置の報酬を計算する（候補行動の帰結として記録状態の報酬は扱えない）。同一フラグメント内に後続を持つ自由空間遷移 3,931,717 件（フラグメント先頭の異常行を除く）に最小二乗で線形速度更新を当てはめた。このモデルは速度減衰と行動ゲインに位置更新を組み合わせたもので、ニューラルネットや元環境の実行は使わない。軸方向速度を 5 から 0.25（単位/秒）に落とすのに約 20 ステップ、移動距離は 0.48 単位と予測され、旋回やゴールの手前での制動を動機づけた。高速な初期状態でのモデル失敗が初期制動フェーズを動機づけた（p.35）。
  - 選択基準: 既存 9 候補を 2,970 個の履歴開始観測から、名目のモデル行動ゲインと、その ±10% の 3 設定で比較。各候補はこれらのゲイン設定にわたる最低の重み付き予測リターンを使い、到着遅れと壁クリアランス不足のペナルティを付ける。この基準は追加の計画マージンとして 0.08 でなく 0.12 単位を選んだ。摂動は仮定したモデルパラメータの感度チェックであり統計的信頼区間ではない。これらのスコアは全て構築中のモデル予測で、選択には候補の環境評価は使えなかった。凍結後のコントローラは 100 環境シードで平均 D4RL 正規化スコア 240.01（Table 2 の 3 ポリシーの 1 つで、スコアは構築にフィードバックされていない）。当てはめモデルは自由空間の運動を記述するが衝突インパルスや接触力は解かず、壁際の失敗は幾何的なリスク閾値で表される。当てはめと内部チェックは同じ連続データソースを使ったため、未知データへの汎化や接触付近での確実な制御を示すものではない（p.36）。

**トークン使用量と推論コスト（Appendix C, p.33）**: I・H・O を全入力・キャッシュ入力・出力（推論を含む）トークンとし、OpenAI の Standard API レート（gpt-6-astra: 未キャッシュ入力 10 ドル・キャッシュ入力 1 ドル・出力 50 ドル / 100 万トークン）で、推定コスト = [10(I−H) + H + 50·O] / 10^6 ドル。トークン数は百万単位で、入力はキャッシュ分を含む。

オンライン（Table 20）: シナリオあたりの平均。各セッションの 1,600 試行予算内の最後の完全な 100 エピソード検証までの累積トークンを使い、環境とアクセス条件ごとに 3 セッションの合計を 12 のシナリオ実行で割る。

| Environment | RWM access | Input(M) | Cached(M) | Output(M) | Cost(USD) |
|---|---|---|---|---|---|
| SMAC | With | 12.7374 | 12.5915 | 0.0616 | 17.13 |
| SMAC | Without | 13.5621 | 13.3977 | 0.0701 | 18.55 |
| MPE | With | 17.4437 | 17.2583 | 0.1412 | 26.17 |
| MPE | Without | 6.3225 | 6.2193 | 0.0527 | 9.88 |
| MiniGrid | With | 0.4746 | 0.4558 | 0.0053 | 0.91 |
| MiniGrid | Without | 0.1948 | 0.1832 | 0.0033 | 0.47 |
| Box2D | With | 8.8775 | 8.7117 | 0.0712 | 13.93 |
| Box2D | Without | 5.6531 | 5.5997 | 0.0407 | 8.17 |

（出典: p.33, Table 20）

オフライン（Table 21）: PS-RWM の主要オフライン実験のシナリオあたり平均。

| Benchmark | Scenarios | Input(M) | Cached input(M) | Output(M) | Cost(USD) |
|---|---|---|---|---|---|
| Maze2D | 3 | 2.4874 | 2.3934 | 0.0590 | 6.28 |
| AntMaze | 6 | 5.7849 | 5.4517 | 0.0924 | 13.40 |
| HalfCheetah | 3 | 3.0942 | 2.9751 | 0.0509 | 6.71 |
| Hopper | 3 | 3.1428 | 3.0474 | 0.0495 | 6.48 |
| Walker2d | 3 | 4.5862 | 4.4482 | 0.0559 | 8.62 |
| Adroit | 6 | 4.1655 | 4.0546 | 0.0634 | 8.33 |
| Kitchen | 2 | 3.5028 | 3.3638 | 0.0523 | 7.37 |
| BabyAI | 6 | 0.9553 | 0.9010 | 0.0329 | 3.09 |

（出典: p.33, Table 21）

筆者による検算: Table 20 の SMAC With は (12.7374−12.5915)×10 + 12.5915 + 50×0.0616 = 17.13 ドルで表と一致。

### 制約・限界・失敗ケース

- 論文自身が認めること（Section 8, p.20–p.21）:
  - RL が不要になるとは言っていない。一部の複雑な制御タスクでは、環境の仕組みにアクセスできても相互作用駆動のポリシー最適化の恩恵があり得る。直接ポリシー合成は RL を置き換えるのではなく補完し得る（例: 合成ポリシーを初期戦略として、必要なら RL で改良）。
  - 実行可能な環境モデルが利用できるのはシミュレーションやソフトウェア定義システムが多く、アクセス可能性と精度はアプリケーションにより異なる。利用可能なモデルと実環境の力学の食い違いは、合成ポリシーの信頼性に影響する。
  - ソースコードがあっても、精密な連続制御を要するタスクでは有効な戦略の構築が難しい。生成ポリシーはタスク固有の仮定に依存し得て、環境設定が変わると改訂が要る。
  - コーディングエージェントの計算コストも考慮すべき（Appendix C）。今後の課題として、不完全または不確実な世界モデルへの拡張、インタラクションフィードバックで生成ポリシーの信頼性を上げる方法を挙げる。
- 結果に現れた失敗・弱点:
  - MuJoCo ロコモーションの平均 59.9（最良ベースライン CQL 80.6、差 −20.7）、Adroit の平均 17.4（最良 BC 34.8、差 −17.4）（p.8, Table 2）。walker2d-medium-replay は 17.4±17.6、hopper-medium-replay は 25.5±17.8 と大きくばらつく（p.8, Table 2）。
  - Walker2d の事例では、行動模倣の改善が実際の制御につながらず、67 エピソードで後方への正味変位が確定した（p.35）。
  - halfcheetah のデータ量を増やしても PS-RWM は 41.0 → 42.7 とほぼ伸びず、10% 以降は CQL・TD3+BC・IQL が上回る（p.10, Table 5）。
  - 部分観測: SMAC で視野半径 5 のとき 8m_vs_9m は元のポリシー 4.00±1.73・改訂版 1.67±1.15 まで低下（p.18, Table 10）。視野 15 の 8m_vs_9m で改訂版は元の 97.67 から 71.33 に悪化。
  - 汎化: 戦力比・規模が大きく変わる SMAC 変種（5m_vs_6m 13.67、27m_vs_30m 0.00）では 1 回改訂でも対処できない（p.20, Table 12）。
  - スパース報酬の 8m_vs_9m は PS-RWM でも 55.67±1.53 に低下（p.17, Table 9）。
  - ソースアクセスが逆効果になるケース: Spread(3 agents) と LunarLander 2 種では Without が僅かに高い（p.15, Table 7）。MPE・MiniGrid・Box2D の With 条件は Without より多くのトークン・コストを要する（MPE 26.17 対 9.88 ドル、MiniGrid 0.91 対 0.47 ドル、Box2D 13.93 対 8.17 ドル。SMAC のみ With が安い 17.13 対 18.55 ドル）（p.33, Table 20）。
- 筆者による留意点（推測を含む。論文に明記されていない）:
  - オンラインの最終ポリシーは「開発検証で最高スコアの版」から選ばれ、Table 7 の PS-RWM 値も開発検証スコアと表記されている。開発中の検証と最終報告が同じ指標で、選択バイアス（最良選択による楽観）が入っている可能性がある（Section 3.2 は独立評価を別途行うと述べるが、どの表がどちらを指すかは本文から判別しにくい）。
  - 環境ステップ以外のコスト（LLM の推論トークン・人手による環境コード/インタフェース整備）は Table 4 の効率比較に含まれない。PS-RWM は 1 シナリオあたり入力 0.19〜17.44 百万トークン（約 0.47〜26.17 ドル、Table 20）を要する。
  - 評価環境（SMAC・MPE・MiniGrid・Box2D・D4RL・BabyAI）は広く公開されており、コーディングエージェントの事前学習データに環境実装や解法が含まれている可能性。論文はこの汚染の可能性に言及していない。
  - 使用モデルは gpt-6-astra のみで、Claude Code 等との比較はない。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| オンラインで PS-RWM が model-free RL を上回る数 | 16 シナリオ中 15 | SMAC/MPE/MiniGrid/Box2D | (p.6, Section 4.2) |
| DoorKey の目標到達ステップ | 1,789（DreamerV3 は 400,000） | 勝率/成功率 80%、MiniGrid | (p.9, Table 4) |
| SMAC 3s_vs_5z の目標到達ステップ | 19,409（QMIX 1,617,569・MBVD 1,821,847） | 勝率 80% | (p.9, Table 4) |
| BipedalWalker の目標到達ステップ | 529,773（PPO 633,333・DreamerV3 2,166,667） | 目標リターン 170.72 | (p.9, Table 4) |
| D4RL Maze2D 平均 | 176.9（最良ベースライン 62.0、+114.9） | 3 タスク | (p.8, Table 2) |
| D4RL AntMaze 平均 | 71.7（最良 63.0、+8.7） | 6 タスク | (p.8, Table 2) |
| D4RL Kitchen 平均 | 90.2（最良 54.4、+35.8） | 2 タスク | (p.8, Table 2) |
| D4RL MuJoCo ロコモーション平均 | 59.9（最良 80.6、−20.7） | 9 タスク | (p.8, Table 2) |
| D4RL Adroit 平均 | 17.4（最良 34.8、−17.4） | 6 タスク | (p.8, Table 2) |
| BabyAI 平均成功率 | 99.28%（最良ベースライン DT 65.33%） | フルデータ | (p.9, Table 3) |
| BabyAI M=0 / 64 / 256 の平均 | 100.00 / 100.00 / 98.83 | デモ予算 | (p.9, Table 3) |
| halfcheetah-medium 1% データ | 41.0（CQL 40.9、DT 37.1、BC 25.5） | 10 軌跡・10,000 遷移 | (p.10, Table 5) |
| SMAC 味方死亡率の平均 | 34.80%（QMIX 84.45%） | 4 シナリオ | (p.10, Table 6) |
| SMAC ゼロ死亡率の平均 | 20.08%（QMIX 3.42%） | 4 シナリオ | (p.10, Table 6) |
| maze2d-large で速度に逆らう行動の割合 | 99.87%（データ中の行動は 28.64%） | ゴール領域内で中心から離れる状態 | (p.10, Section 5.1) |
| ソースあり/なし（SMAC 平均） | 96.17 / 91.50 | 開発検証スコア | (p.15, Table 7) |
| ソースあり/なし（Box2D 平均） | 212.35 / 195.01 | 開発検証スコア | (p.15, Table 7) |
| BipedalWalker-v3 ソースあり/なし | 295.62±7.63 / 236.03±79.24 | 開発検証スコア | (p.15, Table 7) |
| Kitchen-partial 正規化スコア | 96.17±2.84（なしは 40.92±12.88） | オフライン | (p.16, Table 8) |
| Kitchen-partial 完全完了率 | 92.33%（なしは 3.00%） | オフライン | (p.16, Table 8) |
| FourRooms 平均行動数 | 28.40（なしは 34.39） | 成功率はどちらも 100% | (p.36, Table 24) |
| スパース報酬 LunarLander（風なし） | PS-RWM 100.00・PPO −11.33 | スパース報酬 | (p.17, Table 9) |
| スパース報酬 SMAC 3s5z_vs_3s6z | PS-RWM 100.00・QMIX 0.00 | スパース報酬 | (p.17, Table 9) |
| 1 回改訂後の DoorKey（Full 観測） | 100.00±0.00（元のポリシーは 0.00±0.00） | 観測変更 | (p.18, Table 10) |
| 1 回改訂後の SMAC 10m_vs_11m | 94.33±3.21 | 変種への汎化 | (p.20, Table 12) |
| 1 回改訂後の MiniGrid Dynamic Obstacles(6×6, Random) | 100.00±0.00（元は 15.33±2.52） | 変種への汎化 | (p.20, Table 12) |
| Hopper の凍結評価（Run A / Run B） | 45.81 / 12.52 | 同一 100 シード | (p.34, Table 22) |
| Maze2D（2 つ目の構築）凍結スコア | 240.01 | 100 環境シード | (p.36, Appendix D.3) |
| 推論コスト（SMAC・With RWM） | 17.13 ドル（入力 12.7374M・キャッシュ 12.5915M・出力 0.0616M トークン） | シナリオ平均 | (p.33, Table 20) |
| 推論コスト（MPE・With RWM） | 26.17 ドル | シナリオ平均 | (p.33, Table 20) |
| BipedalWalker の改訂（Figure 8） | 66.86 → 265.07（s[2] 閾値 0.29 → 0.22） | 初版 → 改訂版 | (p.14, Figure 8) |
| maze2d-umaze 上右角の改訂 | ゴール到達 167 → 99 ステップ・リターン 134 → 202 | 同じ記録状態から | (p.14, Section 5.3) |

## 未収録数値と理由

- 本文中の引用番号 [54]・[63]・[66]・[68]・[69]・[71]・[72]（check_coverage の未収録候補）: 参考文献の通し番号であり、研究内容の数値ではない。
- 参考文献（p.21–p.26）の年号・巻号・ページ・arXiv 番号・URL: 研究内容ではない書誌情報。
- Figure 3（p.7）・Figure 7（p.13）の曲線上の数値: グラフ内の値は読み取れず、本文・表に主結果が収録済み。Figure 7 は 3 セッションごとの政策バージョン別の評価推移で、定性的には MiniGrid 4 タスクが最初の 1〜2 版で 100% に達することが読み取れる程度（p.13 は図のみで精密な値は判読不能）。また Figure 7 から、8m_vs_9m は 3 セッションとも開発検証が 100% に届かず頭打ちとなり、セッション間でばらつくことが読み取れる（p.13, Figure 7、目視）。
- Appendix E の SMAC 完全ポリシー関数（Listing 5–8, p.38–p.44）内の係数・閾値・インデックス: 実装コード中の定数で、研究結果の数値ではない。Listing 1 に相当する部分（2.8・5.7・距離と体力・シールドの重み・4 ステップ）は本文に収録。
- Listing 3 の速度のスケール「2」・Kitchen の観測次元など実装コード中の補助定数、Appendix B の設定上の数値（800 ステップなど）のうち本文に直接影響しないもの: 実装詳細。主要なものは本文に収録済み。
- Figure 5・6・8・9・10 内のラベル値（行動列のセル色、ステップ番号など）: 図の注記。Figure 8 の Score 66.86・265.07 と Figure 9 の速度 2.70・1.10・a_y=−1.00 は本文または図注から収録済み。
- Table 2 の kitchen-complete の PS-RWM 値 84.25±8.1 は原本表記のまま収録済み（Table 8 では 84.25±8.11 と桁が異なるが原本どおり）。

## What it changes in the wiki

- 新規概念ページ候補: 「コーディングエージェントによるポリシー合成（policy synthesis / program synthesis for control）」、「Readable World Model（環境ソースコードを世界モデルとして使う）」。モデルベース RL の既存ページがあれば、「世界モデルは予測・計画だけでなく知識源にもなる」という対比を追記する。
- 既存の RL・世界モデル・エージェント関連ページへ、「RL が既定でなくなる条件」（環境実装が読める・シミュレータが程序的）と「精密な連続制御では RL が依然有利」という両面の記述を追加する。
- 「LLM エージェントがコードで解く」系の整理（Code as Policies / Voyager / Eureka / WorldCoder 系）との位置づけの更新。報酬設計を LLM に任せて RL を残す系統と、ポリシーそのものを書かせる系統の区別。
- ソースアクセスあり/なしの対照実験は、エージェントの「環境知識」の価値を測る ablation の設計例として参照できる（同一モデル・同一プロンプト・同一フィードバックで情報条件だけを変える）。
- 評価の注意点として、合成ポリシーの選択バイアス（開発検証の最良選択）、ソース読解の事前学習汚染の可能性、LLM コストの計上方法を、エージェント系ベンチマークの読み方の観点に追記する余地がある（いずれも筆者の推測を含む）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/world-model]]（世界モデルを予測・計画ではなく読解可能な知識源として使う対比）
- [[wiki/concepts/deep-reinforcement-learning]]
- [[wiki/concepts/reinforcement-learning-verifiable-rewards]]（RL を既定にしない代替としての対比）
- [[wiki/concepts/ablation-study-reporting]]（ソースアクセス有無の対照実験）
- [[wiki/concepts/agent-evaluation]]
- [[wiki/entities/claude-code]]（Codex と並ぶ自律コーディングエージェントとして言及）
- [[wiki/sources/qwen-agentworld-language-world-models-for-general-agents]]（言語世界モデルを使うエージェントの関連論文）

> Full text: [[raw/papers/Do_We_Still_Need_Reinforcement_Learning_When_We_Can_Read_the_World_Model]]
