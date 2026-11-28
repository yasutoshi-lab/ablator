---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/EvoLink_Bench_A_Benchmark_for_Evaluating_Self_Evolving_Agents_in_Long_Horizon_Interdependent_Task_Streams.pdf
sidecar: raw/papers/EvoLink_Bench_A_Benchmark_for_Evaluating_Self_Evolving_Agents_in_Long_Horizon_Interdependent_Task_Streams.md
tags: [paper, agent, benchmark, self-evolving-agent, evaluation, memory, deepseek, glm]
confidence: high
---

# EvoLink-Bench: A Benchmark for Evaluating Self-Evolving Agents in Long-Horizon Interdependent Task Streams

## Citation

- **タイトル**: EvoLink-Bench: A Benchmark for Evaluating Self-Evolving Agents in Long-Horizon Interdependent Task Streams
- **著者**: Wei Chen†, Xiaodong Lu†, Weihao Shen†, Gongxun Li†, Xingyu Guo†, Qihang Sun†（† は equal contribution）, Fuwei Zhang, Zhao Zhang, Yikun Ban, Shuang Li, Deqing Wang, Fuzhen Zhuang。所属: Beihang University (p.1)
- **発表**: 2026-11-24（論文記載の Date）、arXiv:2611.34400v1 [cs.AI] 2026-11-25 (p.1)。venue の記載なし
- **arXiv**: 2611.34400
- **URL**: https://arxiv.org/abs/2611.34400
- **コードリポジトリ**: https://github.com/BUAA-Self-Evolving/EvoLink-Bench (p.1)
- OCR 方式: GLM-OCR レイアウトモード（全 31 ページ）。直読補正: (p.9, Figure 6)・(p.13, Figure 8)・(p.17, Figure 11・12)・(p.26, Figure 13) を PDF 画像と pdftotext で突き合わせ、OCR に無かった図中の数値を転記した。(p.16, Figure 9) も画像で直読した。(p.1) の著者・所属・日付、(p.8) の Figure 4・5、(p.11) の Figure 7 も第 2 回の直読で補った。

## Summary

EvoLink-Bench は、日常のオフィス業務・多ターン対話・AutoResearch 型ワークフローを、永続ワークスペースとタスク間依存を持たせて並べた (p.1, Abstract)、後続タスクが先行タスクの出力や決定に依存する長い連続タスク列（ストリーム）で、自己進化エージェントを評価するベンチマーク。知識の獲得・改訂を見る L1（637 ターン・23 ストリーム・9 ドメイン）（p.8）と、実行とフィードバックによるタスク能力の向上を見る L2（252 ターン・18 ストリーム・20 能力グループ）（p.10）の 2 階層で構成する。評価では、同一タスク内の再試行による回復、永続状態の更新、後続タスクでの経験再利用を分けて測る。

5 つのエージェントフレームワーク × 3 つのバックボーン構成（DeepSeek V4 Flash・GLM-5.3・GPT-6.1 Terra）× 3 つの永続条件（Reset・Frozen・Evolving）で、選択したコホート上の 19,635 の採点スロットを評価した（p.11）。主な知見は 3 点ある。(1) L1 と L2 の両方で最良のフレームワークは存在しない。(2) 再試行に入った実行のうち最終的に通ったのは DeepSeek V4 Flash で 24.75%（327/1,321）、GLM-5.3 で 27.63%（294/1,064）にとどまる（p.14）。(3) 永続状態の更新が後続性能を高めるとは限らず、L1 で +22.95（Prime Agent・GPT-6.1 Terra）となる一方、L2 の同じ組では −0.56 となる（p.13, Figure 8）。著者らは、差はいずれも記述的な観察で、反復実行がなく因果推定ではないと明記している（p.11）。

## Key claims

### 何が新しいか（核心）

- 先行ベンチマークは、タスクが独立である、列が短い、特定シナリオに限定されるといった性質を持つ。EvoLink-Bench は「後続タスクが先行タスクの出力・決定を必要とする（cross-task dependency）」「タスクの順序・間隔・干渉を制御する」「知識の改訂」「手続き的経験の再利用」の 4 条件をすべて満たすと主張する（p.3, Table 1）。
- 評価プロトコルが、(a) ターン内の再試行による回復、(b) ターン後の永続状態の更新、(c) 後続プローブでの再利用、を切り分ける。「再試行で直せた」ことと「学習した」ことを同一視しない（p.3, p.14）。
- 知識進化（L1: 言語で表現できる事実・好み・規則）と能力進化（L2: 実行とフィードバックで獲得する再利用可能な手順）を別階層にして、記憶・検索の強化とタスク解決能力の強化を区別する（p.6–7）。
- 永続条件を Reset・Frozen・Evolving の 3 つで定義し、差分を 2 つ報告する: Δpersist = M_Frozen − M_Reset、Δ(E−F) = M_Evolving − M_Frozen（p.11, 式 8）。どちらも学習アルゴリズムの因果推定としては扱わない（p.11）。

Table 1（ベンチマーク設計の網羅性比較）。OCR の記号を ○（実装）/ ×（非実装）に直して転記。（p.3, Table 1）

| ベンチマーク | Cross-task Dependencies | Controlled Stream Scheduling | Knowledge Revision | Procedural Experience Reuse |
|---|---|---|---|---|
| AgentBench (Liu et al., 2023) | × | × | × | × |
| StreamBench (Wu et al., 2024a) | × | ○ | × | ○ |
| LifelongAgentBench (Zheng et al., 2025) | × | × | × | ○ |
| SEA-Eval (Jiang et al., 2026) | × | × | × | ○ |
| ClawArena (Ji et al., 2026) | ○ | × | ○ | × |
| EvoArena (Xu et al., 2026) | ○ | × | ○ | ○ |
| AgentStream (Yan et al., 2026) | × | ○ | × | ○ |
| PAST-Bench (Xue et al., 2026) | ○ | × | ○ | ○ |
| FinEvo-Bench (Deng et al., 2026) | × | ○ | × | ○ |
| EvoPathBench (Lin et al., 2026) | × | ○ | ○ | ○ |
| ScienceClaw-Eval (Zhang et al., 2026) | × | × | × | ○ |
| EvoLink-Bench (Ours) | ○ | ○ | ○ | ○ |

### 手法

#### 定式化（Persistent Streaming Self-Evolution）（p.5–6）

- ストリーム Q = (q_1, …, q_T)。各項目はユーザー要求・自律ワークフローの目的・環境起因のイベントのいずれか。q_t の処理が 1 ターンで、ターン内でエージェントは複数回の試行（各試行は複数の対話ステップ）を行える。ターン内の再試行は「ターン内適応」、後続項目での挙動改善が「ターン間の自己進化」と定義される。試行間では状態を共有する（初期条件へ巻き戻さない）（p.5）。
- 連続サービス過程を 4 つ組 I = (π_θ, H, C, W) とする（式 1）。π_θ はパラメトリック LLM エージェント、H は入力構築・行動解釈・ツール実行を仲介するハーネス、C は永続的なモデルコンテキスト（対話履歴とテキスト経験）、W は永続的な外部状態（ワークスペース・システム状態・世界状態）（p.5）。
- ターン t で (τ_t, r_t) = Execute_t(q_t; I_t)（式 3）。τ_t の行動が W_t を W_{t+1} へ変換する。ターン後、更新アルゴリズム U_t が (π_θ_{t+1}, H_{t+1}, C_{t+1}) = U_t(π_θ_t, H_t, C_t, τ_t, r_t) を計算する。U_t はエージェント実装依存で、C への記憶蓄積、RL によるパラメータ更新、両者の併用がありうる。更新を行わない場合は π_θ と H を変えず、C_{t+1} を C_t と τ_t のみから導出する。ベンチマークは報酬列 R = (r_1, …, r_T) を記録し、その推移で自己進化を測る（p.6, 式 4）。
- ターン内実行は、行動と環境応答の交互列 τ_t = (a_1, s_1, …, a_n, s_n)（式 5）。行動はツール呼び出し・確認の要求・最終回答の提出のいずれか。回答にはスコア付きのフィードバックが返り、低スコアなら同じターン内で修正して再提出できる。ターンは回答が受理されるか最大提出回数に達した時点で終わり、最後に提出された回答のスコアがターン報酬 r_t になる（p.6）。

#### L1: 言語で表現できる事実の進化（p.7–8）

- タスク構成: シナリオタスクは ClawArena（Ji et al., 2026）の実ソース由来リリースから取り、元の指示・ワークスペース証拠・対話履歴・段階的更新・実行可能な成功基準を保持する。各シナリオはユーザー役割と、文書・構造化記録からなる永続情報環境を持つ。要求は証拠検索・矛盾解消・分類・成果物作成を、シナリオ上の事実・ユーザーの好み・恒常的制約のもとで求める。信頼できる記録と、不完全な要約・失効した記述が共存する（p.7）。
- 追加した知識スレッド: 証拠格付け基準や報告規約といった手続き規則を中心とする。各規則には適用条件があり、適用前に開示される。適用要求は事例と出力形式を与えるが規則は再掲しない。事例集は証拠の種類・数値閾値・例外条件を変える（例: 再現デモ・ベンダー勧告・未検証の主張・静的解析のそれぞれに、開示済みの基準で格付けする）（p.7）。
- 評価: 規則の適用・訂正の取り込み・想起の正確さ・出力の完全性を評価する。参照仕様と評価基準はエージェントに隠し、失敗時のフィードバックは観察可能な不備に限る。修正された規則・一時的例外・利用不能な情報の区別は [[wiki/entities/longmemeval|LongMemEval]] の知識更新と棄権の分離に倣う（p.7）。
- ストリーム構成: 知識スレッドのイベントと独立なディストラクタを、シナリオ要求の順序列へ挿入する。知識スレッド j を、開示・適用・訂正・任意の想起・診断イベントの半順序 P_j = (V_j, ≺_j) で表し、先行制約を満たす単射スケジュール σ がイベントをターンへ割り当てる（式 6）。シナリオタスクとディストラクタは残りの位置を、シナリオ順序を変えずに埋める（p.7）。
- イベント規則: 開示は後続の適用要求に対する恒常規則を確立する。訂正は最初の適用の後・想起の前に来て、影響する節だけを改め、他の節は保持する。訂正後の適用と想起は改訂版の規則を使う。一時的例外は現在の要求にのみ適用され恒常規則を変えない。開示前のプローブは、支配規則が利用不能であることの認識を要求する（p.7）。
- 6 つのスケジュール: adjacent（開示と最初の適用が連続ターン）、dispersed（知識イベント間にシナリオ作業を挟む）、long-gap（早期開示と後期想起）、repeated-application（規則を複数要求で再利用）、残る 2 つは開示前プローブと、訂正〜想起間の一時的例外。保持間隔は開示または訂正から想起までの介在ターン数で数える（p.7–8）。

#### L2: タスクレベルの能力進化（p.9–10）

- 各能力を複数タスクで練習し、最後の未見タスク（プローブ）で測る。ストリームは、練習とプローブの間に何があるかを 4 軸で制御する: 介在ターン数、介在作業の種類、プローブが別ベンチマークへ移るか、後のタスクが先行タスクの生成ファイルに依存するか（p.9）。
- 機械学習エンジニアリング（MLE）タスクは、データ診断・モデル選択・計算予算下のチューニングという実験ループを要するため L2 の中核。MLE タスクは AIRS-Bench と MLGym から取る（p.9）。
- すべてのターンは SRA-Bench、τ²-Bench、SkillLearnBench、SkillsBench、AIRS-Bench、MLGym のいずれかのネイティブタスクで、元の指示・入力・評価を持つ。プログラミングはユニットテスト、文書・データ分析は成果ファイルへの上流テストで採点する。サービスタスクは元の τ² 環境で、エージェントがツールを呼びユーザーシミュレータと対話し、最終 DB 状態と対話をアサーションで検査する。タスクは、上流の参照解がこの評価に通り、かつ破損した提出がオフラインコンテナで失敗する場合にのみ採用する。能力ラベルは、SkillLearnBench のタスク族、SkillsBench のカテゴリ、τ² のワークフロー種別、SRA タスクが使うライブラリ、MLE の問題種別といった元注釈から導く。同一能力のタスクは入力と要求出力が異なるため、プローブは記憶した答えでなく手順を評価する（p.9）。
- MLE ターンは、AIRS-Bench と MLGym の相異なるタスクを使い、上流の時間予算内で完全な隠しテストセットで評価する。ターンスコアは AIRS-Bench の正規化スコアで、ネイティブ指標を、タスクの最悪値またはベースラインを 0、報告された最良結果を 1 に写像する。CPU と GPU のタスクは実験慣行が異なるため、CPU で実行可能なタスクのストリームと GPU 級タスクが中心のストリームに分ける（p.9）。
- ストリーム構成: 各ストリームは 3 つの能力を持ち、各能力に n 個の相異なるタスクを置く（n=5、MLE ストリームは n=3）。能力の最初の 2 タスクが学習ターン（n=3 では最初の 1 つ）、最後がプローブ、残りが適用ターン。役割は評価が同じで位置のみ異なる。ストリームの全ターンは 1 つの永続ワークスペースを共有し、各タスクは自分のディレクトリを追加し、以前のファイルは残る（p.10）。
- プローブギャップ g_c = σ(c,n) − σ(c,n−1) − 1（プローブと同能力の直前タスクとの間のターン数）（式 7）。Blocked は各能力を連続配置（g_c=0）して直後の再利用を測る。Interleaved は能力を回転配置（g_c=2）して干渉下の再利用を測る。Delayed は長さを保ったままプローブを逆順で末尾に遅延させ（g_c ∈ {0, 5, 10}）、保持を測る。介在作業は同一ベンチマークの他能力か、クロスベンチマークストリームでは異なるツール・環境・出力形式のタスク。2 つのクロスベンチマークストリームでは、手順を共有する別ベンチマークの能力からプローブを出し（例: SRA のデータフレーム分析タスクの後に SkillsBench の財務データタスク）、転移を測る（p.10）。
- 依存ストリーム: 後の MLE 作業が先の成果物に依存する。3 つの MLE タスクを準備段階と元タスクに分ける: 住宅価格回帰の前の特徴量テーブル作成、予測の前の時系列クリーニング、Colonel Blotto 戦略設計の前の利得推定ハーネス実装。元タスクは空のディレクトリで始まり、データと準備成果物は準備段階のディレクトリにしかないので、先行ターンなしには進められない。準備は参照チェックで評価し、未見プローブが各系列を終える（p.10）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| バックボーン | DeepSeek V4 Flash、GLM-5.3、GPT-6.1 Terra。前 2 者はローカル配備、GPT-6.1 Terra は API | (p.10) |
| 共通フレームワーク（4 種） | [[wiki/entities/hermes-agent|Hermes]]（[[wiki/entities/nous-research|Nous Research]]）、Prime Agent、Adaptive Auto-Harness、OpenCode | (p.10) |
| 構成固有の第 5 フレームワーク | DeepSeek V4 Flash → DeepSeek Harness、GLM-5.3 → ZCode、GPT-6.1 Terra → Codex（互換ではない） | (p.10) |
| 更新機構 | Hermes はメモリとスキルを見直し更新。Prime Agent は永続ハーネスを精緻化。Adaptive Auto-Harness はプロンプト・スキル・メモリを更新 | (p.10) |
| ネイティブ学習器なし | 監査した DeepSeek V4 Flash・GLM-5.3 構成の OpenCode・DeepSeek Harness・ZCode | (p.10) |
| コホート（DeepSeek V4 Flash・GLM-5.3） | L1: 10 ストリーム・181 ターン、L2: 10 ストリーム・144 ターン（主パネル内 135 ターン + CPU AutoResearch 9 ターン） | (p.10) |
| コホート（GPT-6.1 Terra） | 各フレームワーク・条件の組で L1: 20 ストリーム・369 ターン、L2: 24 ストリーム・290 ターン | (p.10–11) |
| 総採点スロット | 19,635（5 フレームワーク × 3 永続条件。重複しない元タスク数ではなく評価位置の数） | (p.11, Figure 7) |
| 永続条件 | Reset: ワークスペースとエージェント状態を各ターン前に初期化・ターン後更新なし。Frozen: 許可された状態を保持・更新なし。Evolving: 状態を保持し、フレームワークが実装していればターン後更新を有効化 | (p.11) |
| 報酬・スコア | ターン報酬 r ∈ [0,1]。最後の提出を採用し部分報酬を保持、実行エラー・タイムアウトのみ 0。主スコアは評価ターンの平均報酬 × 100 | (p.11) |
| 最大提出回数 | 1 ターンあたり最大 3 回（初回 + 再試行 2 回） | (p.14) |
| 資源上限（L1） | タスク実行あたり 12 モデル呼び出し・16 ツール呼び出し・600 秒（ターン境界の学習ポリシーは別） | (p.24) |
| 資源上限（L2） | タスク別 CPU プロファイル。実行上限 600〜3,600 秒、宣言された範囲でモデル・ツール呼び出しの上限を引き締め | (p.24) |

- 研究課題: RQ1（L1/L2 でのフレームワーク性能）、RQ2（保持状態・ターン後更新と性能の関係）、RQ3（再試行でどれだけ回復するか）、RQ4（記録された状態変化が後続プローブの改善に対応するか）、RQ5（ドメイン・ストリーム間の差）（p.10）。
- 実行環境の出所: DeepSeek V4 Flash・GLM-5.3 の選択は、複数のランタイム改訂にまたがる保持実行と置換実行を含む。置換範囲は置換スコアを見る前に固定され、表示結果は選択した終端記録から再計算した。ただし等予算が確認されたコホートではなく、反復実行の不確実性もない（p.11）。
- 設定で明記された境界: DeepSeek V4 Flash・GLM-5.3 のコホートには、専用の成果物依存・GPU・クロスベンチマーク L2 ストリームが含まれない。GPT-6.1 Terra はより広い L1/L2 をカバーする。したがって各構成を別々に報告し、構成間の差はバックボーンの統制比較ではない（p.11）。

#### L1 の統計（p.8）

- 637 ターン・23 の永続ストリーム・9 ドメイン。1 ストリーム 23〜32 ターン（p.8）。シナリオタスクが大半を占め、知識スレッドは約 3 分の 1（p.8）。
- 知識スレッドは 47 本で 6 つの進化スケジュールすべてにまたがり、適用ターンは 66（p.8）。dispersed と long-gap のスケジュールが最も多い（p.8）。想起を持つスレッドは 44 本で、開示〜想起間隔の中央値は介在 19 ターン（最長 25）、訂正〜想起間隔の中央値は 6 ターン（p.8）。
- Figure 4 は 47 スレッドのイベント間隔分布と 6 スケジュールの網羅、Figure 5 は 637 ターンの 9 ドメイン + ディストラクタの内訳を示す。以下は PDF 画像と pdftotext で読み取った図中の値（(p.8, Figure 4・5)）。

Figure 4 上段（知識再利用間隔の中央値、介在ターン数）(p.8, Figure 4)

| 間隔 | 中央値 |
|---|---|
| Disclosure → first application | 5 |
| Disclosure → correction | 12 |
| Disclosure → recall | 19 |
| Correction → recall | 6 |

Figure 4 下段（進化スケジュール別の知識スレッド数）(p.8, Figure 4)

| スケジュール | スレッド数 |
|---|---|
| Adjacent | 5 |
| Dispersed | 12 |
| Long gap | 11 |
| Repeated application | 9 |
| Pre-disclosure probe | 5 |
| Temporary override | 5 |

（合計 47 で知識スレッド総数と一致。）

Figure 5（L1 の 637 ターンのドメイン別ターン数）(p.8, Figure 5)

| ドメイン | ターン |
|---|---|
| Security | 74 |
| Engineering | 103 |
| Product compliance | 80 |
| Business operations | 75 |
| Research integrity | 57 |
| Healthcare | 48 |
| Legal & human resources | 51 |
| Financial risk | 76 |
| Privacy | 27 |
| Independent distractors | 46 |

（合計 637 で一致。Engineering の 103 は画像の文字が小さく、合計 637 からの逆算でも整合する値。9 ドメインの名称は本文には出ず、この図でのみ確認できる。外周のイベント種別ごとの小さな棒の値は判読できず未収録。）

#### L2 の統計（p.9–10, Figure 6）

- 252 ターン・18 ストリーム。6 ベンチマークの 181 個の相異なるタスク、9 ドメイン・20 能力グループ（p.10）。イントラベンチマーク 10 本とクロスベンチマーク 5 本は各 15 ターン、CPU・CPU+GPU・依存の各ストリームは各 9 ターンで MLE ターン計 27（p.10）。
- 54 プローブのうち、18 が直前の同能力タスクの直後、24 が介在 2 タスク後、12 が介在 5 または 10 タスク後。4 プローブがクロスベンチマーク転移（p.10）。
- タスクの難度幅は、ユニットテストで検査される単一関数から、最良の報告結果に対して採点される 1 時間級のモデル訓練まで（p.10）。

Figure 6(a)（L2 のドメインと能力グループ別ターン数）（p.9, Figure 6(a)。PDF 画像で確認）

| ドメイン（ターン） | 能力グループ | ターン |
|---|---|---|
| Software eng. (78) | Files, text, encodings | 21 |
| Software eng. (78) | Data visualization | 14 |
| Software eng. (78) | Dataframe analysis | 14 |
| Software eng. (78) | Numerical computing | 10 |
| Software eng. (78) | Web and network I/O | 10 |
| Software eng. (78) | Software modification | 9 |
| MLE (27) | Tabular & text prediction | 9 |
| MLE (27) | Game strategy & RL | 9 |
| MLE (27) | Sequence & retrieval | 6 |
| MLE (27) | Vision & deep models | 3 |
| Retail (20) | Order & return workflows | 20 |
| Travel (15) | Booking & policy workflows | 15 |
| Telecom (25) | Device troubleshooting | 25 |
| Banking (10) | Knowledge procedures | 10 |
| Office (35) | Office documents | 16 |
| Office (35) | Court form filling | 10 |
| Office (35) | Offer letters | 9 |
| Finance (22) | Financial analysis & reporting | 22 |
| Science & eng. (20) | Scientific analysis | 10 |
| Science & eng. (20) | Clustering & video analysis | 10 |

Figure 6(b)（代表的なストリーム。A/B/C は能力、プローブギャップは能力 A/B/C の順）（p.9, Figure 6(b)）

| ストリーム | スケジュール | プローブギャップ |
|---|---|---|
| SRA | blocked（A×5, B×5, C×5） | 0 / 0 / 0 |
| τ²-bench | interleaved（A B C を 5 周） | 2 / 2 / 2 |
| SkillLearn | delayed（A×4, B×4, C×4 のあと C B A の順にプローブ。図中の並びは A A A A B B B B C C C C C B A） | 10 / 5 / 0 |
| Cross-bench. | interleaved（A B C を 5 周。転移プローブあり） | 2 / 2 / 2 |
| MLE CPU+GPU | interleaved（A B C を 3 周・9 ターン） | 2 / 2 / 2 |
| MLE staged | interleaved（準備段階を含む 9 ターン） | 2 / 2 / 2 |

Figure 6(c)（例示タスク）（p.9, Figure 6(c)）

| ソース | タスク | エージェント出力 | 予算 | ネイティブ評価 |
|---|---|---|---|---|
| SRA | Hex-to-ASCII decoder | function | 15 min | unit tests |
| SkillLearn, easy | Offer letter from template | .docx | 15 min | document tests |
| τ²-bench, hard user | Restore MMS, 8 faults | dialogue + calls | 30 min | DB state, assertions |
| SkillsBench, hard | Day-ahead unit commitment | schedule | 15 min | feasible, cost gap ≤10% |
| AIRS, CPU | SICK entailment model | predictions | 60 min | acc. 0.145 → 0.905 |
| AIRS, GPU | QM9 heat capacity | predictions | 60 min | MAE 132.6 → 0.021 |
| MLGym, staged | Features, then price model | tables + preds | 2 × 30 min | R² 0.880 → 0.931 |

（最後の 3 列の矢印は、MLE の指標値が正規化スコア 0 と 1 に写像される範囲を示す。p.9, Figure 6）

### 主結果

主表は Table 2〜4。スコアは 0〜100 の平均最終報酬。構成ごとに別集計で、バックボーン間は統制比較ではない（p.11）。

Table 2: DeepSeek V4 Flash の平均報酬（L1 181 ターン / L2 144 ターン、フレームワーク・条件の組ごと）（p.12, Table 2）

| Framework | L1 Reset | L1 Frozen | L1 Evolving | L2 Reset | L2 Frozen | L2 Evolving |
|---|---|---|---|---|---|---|
| Hermes | 66.08 | 68.40 | 74.75 | 47.80 | 51.13 | 64.98 |
| Prime Agent | 61.71 | 70.83 | 64.09 | 56.33 | 52.58 | 67.35 |
| Adaptive Auto-Harness | 71.49 | 76.57 | 92.15 | 54.22 | 55.41 | 56.64 |
| OpenCode | 81.38 | 86.80 | 89.12 | 59.34 | 58.30 | 64.30 |
| DeepSeek Harness | 76.91 | 84.48 | 89.45 | 64.31 | 72.92 | 80.63 |

（L1・L2 とも 10 ストリーム。OCR の HTML 表から転記し、本文引用値 92.15・80.63 と一致を確認）

Table 3: GLM-5.3 の結果（タスク集合と集計は Table 2 と同じ。第 5 フレームワークは ZCode。実行例外・タイムアウトは該当ターンのみ 0 点）（p.12, Table 3）

| Framework | L1 Reset | L1 Frozen | L1 Evolving | L2 Reset | L2 Frozen | L2 Evolving |
|---|---|---|---|---|---|---|
| Hermes | 85.47 | 90.17 | 87.96 | 72.05 | 71.16 | 71.12 |
| Prime Agent | 67.73 | 76.08 | 68.18 | 66.04 | 64.17 | 65.05 |
| Adaptive Auto-Harness | 83.87 | 89.34 | 90.66 | 69.32 | 70.06 | 75.00 |
| OpenCode | 84.59 | 84.97 | 88.45 | 75.57 | 76.12 | 72.22 |
| ZCode | 82.43 | 94.03 | 94.25 | 73.20 | 71.34 | 77.29 |

Table 4: GPT-6.1 Terra の平均最終スコア（0–100）。L1 369 ターン（20 ストリーム）・L2 290 ターン（24 ストリーム）（p.12, Table 4）

| Framework | L1 Reset | L1 Frozen | L1 Evolving | L2 Reset | L2 Frozen | L2 Evolving |
|---|---|---|---|---|---|---|
| Hermes | 51.00 | 56.18 | 56.53 | 48.69 | 57.15 | 50.67 |
| Prime Agent | 52.36 | 62.95 | 85.91 | 35.57 | 37.71 | 37.15 |
| Adaptive Auto-Harness | 77.51 | 90.68 | 87.64 | 50.75 | 50.84 | 58.49 |
| OpenCode | 45.31 | 81.68 | 86.99 | 57.00 | 57.07 | 63.24 |
| Codex | 81.19 | 90.98 | 87.64 | 56.56 | 56.18 | 59.64 |

読み取り（p.12）:

- 順位は L1 と L2 で異なる。DeepSeek V4 Flash の Evolving では Adaptive Auto-Harness が L1 首位（92.15）、DeepSeek Harness が L2 首位（80.63）。GPT-6.1 Terra の Evolving では Codex と Adaptive が L1 で並び（ともに 87.64）、OpenCode が L2 首位（63.24）。Prime Agent は GPT-6.1 Terra で L1 Evolving 85.91 に対し L2 Evolving 37.15 と、乖離が最も大きい。レベル間でタスクが異なるため難度の直接比較にはならない。
- 順位は実行条件でも変わる。DeepSeek V4 Flash では L1 の Reset・Frozen は OpenCode が先頭で、Evolving では Adaptive が先頭。GLM-5.3 では L2 の Reset・Frozen は OpenCode が先頭で、Evolving では ZCode が先頭。Evolving の首位がターン後学習の成果だと断定はできない（既存の実行能力、保持成果物、再試行も含まれるため）。
- GPT-6.1 Terra の評価では採点位置の 55.99% が L1、44.01% が L2 なので、合算スコアは L1 に重みが偏る。そのため L1・L2 を別々に主比較として維持する。順位は選択タスク上のもので普遍的な順位ではない。

#### 条件間コントラスト（RQ2、Table 7 と Figure 8）

Table 7: 3 つのバックボーン構成の条件間差。Δpersist = M_Frozen − M_Reset、ΔE−F = M_Evolving − M_Frozen。第 5 フレームワークは構成ごとに異なる（DeepSeek Harness・ZCode・Codex）。未丸め平均を使用（p.25, Table 7）

| Backbone | Framework | Δpersist L1 | ΔE−F L1 | Δpersist L2 | ΔE−F L2 |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | Hermes | +2.32 | +6.35 | +3.33 | +13.85 |
| DeepSeek V4 Flash | Prime Agent | +9.12 | −6.74 | −3.74 | +14.77 |
| DeepSeek V4 Flash | Adaptive Auto-Harness | +5.08 | +15.58 | +1.19 | +1.23 |
| DeepSeek V4 Flash | OpenCode | +5.41 | +2.32 | −1.04 | +6.00 |
| DeepSeek V4 Flash | DeepSeek Harness | +7.57 | +4.97 | +8.61 | +7.72 |
| GLM-5.3 | Hermes | +4.70 | −2.21 | −0.89 | −0.04 |
| GLM-5.3 | Prime Agent | +8.34 | −7.90 | −1.87 | +0.88 |
| GLM-5.3 | Adaptive Auto-Harness | +5.47 | +1.33 | +0.74 | +4.94 |
| GLM-5.3 | OpenCode | +0.39 | +3.48 | +0.54 | −3.90 |
| GLM-5.3 | ZCode | +11.60 | +0.22 | −1.86 | +5.95 |
| GPT-6.1 Terra | Hermes | +5.18 | +0.35 | +8.46 | −6.41 |
| GPT-6.1 Terra | Prime Agent | +10.59 | +22.95 | +2.14 | −0.56 |
| GPT-6.1 Terra | Adaptive Auto-Harness | +13.17 | −3.04 | +0.09 | +7.65 |
| GPT-6.1 Terra | OpenCode | +36.37 | +5.31 | +0.07 | +6.17 |
| GPT-6.1 Terra | Codex | +9.79 | −3.33 | −0.38 | +3.46 |

再計算の注記: Table 2〜4 の丸めた値から差を取ると、大半は ±0.01 の丸め差で一致する。ただし GPT-6.1 Terra・Hermes・L2 の ΔE−F は、Table 4 から 50.67 − 57.15 = −6.48 になるのに対し、Table 7 と Figure 8 は −6.41（p.25, Table 7; p.13, Figure 8）で、0.07 の差が残る（論文の値をそのまま転記）。

Figure 8 の ΔE−F は Table 7 の ΔE−F 列と同一の値（p.13, Figure 8。PDF 画像と pdftotext で一致を確認）。

- 保持は一様に有益ではない。GPT-6.1 Terra の L1 では Frozen が 5 フレームワークすべてで Reset を上回り、OpenCode の差が最大（+36.37）。L2 では Adaptive・OpenCode・Codex の差がほぼ 0（+0.09、+0.07、−0.38）（p.13）。
- ターン後更新も一貫した優位を生まない。Adaptive Auto-Harness の ΔE−F は GPT-6.1 Terra の L1 で −3.04、L2 で +7.65。Prime Agent は DeepSeek V4 Flash で逆に L1 −6.74、L2 +14.77（p.13）。
- ストリーム途中の推移で優位が反転しうる。DeepSeek V4 Flash の Adaptive の L2 では、ΔE−F が進行 25% で +4.30、50% で −4.68、終了時 +1.23（p.13）。

### Ablation・分析

本論文は通常の意味での要素除去（ablation）を行っていない。ターン後学習器の記憶を取り除く、検索を無効化する、先行タスク成果物を削除する、といった因果的な除去実験は未実施で、著者自身が限界として述べている（p.20）。代わりに、以下の分析で要因を切り分けている。

#### 再試行と回復（RQ3）（p.14）

- 集計: L1・L2 と 3 つの永続条件をプールして 1 フレームワーク 975 実行。各実行は 1 つの結果区分に属し、GLM-5.3 の 21 の例外・タイムアウトスロットは別区分。

Table 5: 提出レベルの受理率・不受理率（%）。各フレームワークは L1/L2・Reset/Frozen/Evolving をプールした 975 実行。"No pass, 3" は 3 回提出して受理されなかった場合、"No pass, < 3" は 1〜2 回の提出で受理されず終わった場合（p.14, Table 5）

| Backbone | Framework | Pass1 | Pass2 | Pass3 | No pass, 3 | No pass, <3 | Exception |
|---|---|---|---|---|---|---|---|
| DeepSeek V4 Flash | Hermes | 54.15% | 4.72% | 1.54% | 16.41% | 23.18% | 0.00% |
| DeepSeek V4 Flash | Prime Agent | 57.74% | 3.08% | 0.62% | 9.64% | 28.92% | 0.00% |
| DeepSeek V4 Flash | Adaptive Auto-Harness | 59.59% | 5.23% | 1.95% | 23.08% | 10.15% | 0.00% |
| DeepSeek V4 Flash | OpenCode | 64.10% | 3.49% | 1.44% | 24.72% | 6.26% | 0.00% |
| DeepSeek V4 Flash | DeepSeek Harness | 62.87% | 7.90% | 3.59% | 19.69% | 5.95% | 0.00% |
| GLM-5.3 | Hermes | 68.82% | 6.87% | 1.13% | 14.36% | 8.72% | 0.10% |
| GLM-5.3 | Prime Agent | 61.95% | 2.97% | 1.13% | 9.13% | 24.62% | 0.21% |
| GLM-5.3 | Adaptive Auto-Harness | 68.10% | 4.92% | 2.67% | 16.62% | 6.87% | 0.82% |
| GLM-5.3 | OpenCode | 67.38% | 4.41% | 1.74% | 22.46% | 4.00% | 0.00% |
| GLM-5.3 | ZCode | 76.41% | 2.87% | 1.44% | 10.87% | 7.38% | 1.03% |

Table 11: 提出レベルのタスク受理・不受理（バックボーンあたり 4,875 実行、割合は選択した全実行が分母。未受理の提出でも有効な部分報酬は保持）（p.28, Table 11）

| Outcome | DeepSeek V4 Flash 件数 | DeepSeek V4 Flash % | GLM-5.3 件数 | GLM-5.3 % |
|---|---|---|---|---|
| Pass on submission 1 | 2910 | 59.69 | 3341 | 68.53 |
| Pass on submission 2 | 238 | 4.88 | 215 | 4.41 |
| Pass on submission 3 | 89 | 1.83 | 79 | 1.62 |
| No pass after 3 submissions | 912 | 18.71 | 716 | 14.69 |
| No pass with fewer than 3 | 726 | 14.89 | 503 | 10.32 |
| Explicit exception/timeout zero | 0 | 0.00 | 21 | 0.43 |

再計算: DeepSeek V4 Flash は 2910+238+89+912+726 = 4,875、GLM-5.3 は 3341+215+79+716+503+21 = 4,875 で、いずれも全実行数に一致する。

- 初回提出が成功の大半を占める。4,875 実行あたりの初回受理率は DeepSeek V4 Flash で 59.69%、GLM-5.3 で 68.53%。後続の提出が加えるのはそれぞれ 6.71・6.03 ポイント（p.14）。再試行に入った実行のうち最終的に通ったのは、DeepSeek V4 Flash で 327/1,321（24.75%）、GLM-5.3 で 294/1,064（27.63%）（p.14）。この回復率は再試行に入った実行にのみ適用され、すべての初回失敗を含まない。
- フレームワーク別: OpenCode が DeepSeek V4 Flash で初回受理率が最高（64.10%）。DeepSeek Harness は初回がやや低い（62.87%）が後続提出で最も増える（11.49 ポイント）（p.14）。再試行の増分だけではフィードバック活用の質を順位付けできない（失敗タスクの集合と 1 試行あたりの作業量が異なるため）。
- Prime Agent は 3 回失敗が相対的に少ない（DeepSeek V4 Flash 9.64%、GLM-5.3 9.13%）が、提出が 3 回未満で終わる不受理が別に 28.92% と 24.62% ある（p.14）。3 回失敗だけを見ると信頼性を過小評価する。短い実行は、早期終了か作業予算の枯渇から生じうる。
- 再試行はすべての永続条件で利用でき、ターン後学習の呼び出しは提出ループの終了後に行われる。回復は、将来のタスクのために再利用可能な教訓が保存されたことを示さない（p.15）。

Table 9: 現在の証拠カバレッジ。採点されたターンへの提出を数え、不完全・置換済みの試行は除く。分数報酬は 0〜1 の有効スコア（p.27, Table 9）

| Evidence | DeepSeek V4 Flash | GLM-5.3 |
|---|---|---|
| Selected stream cells | 300 | 300 |
| Scored turn slots | 4875 | 4875 |
| Normally graded terminal records | 4875 | 4854 |
| Explicit exception/timeout zeros | 0 | 21 |
| Submission records attached to graded turns | 7197 | 6713 |
| Normal fractional rewards retained | 747 | 703 |

再試行の集計範囲（p.28）: 600 の選択ストリームセル・9,750 のターン実行を対象に、9,729 の通常採点ターンに付随する 13,910 の提出記録を読む。各通常ターンは 1〜3 提出。残る 21 の GLM-5.3 スロットは明示的な例外・タイムアウトで 0 点で、試行回数は付与していない。

#### トレース事例（p.15, p.27–28, Table 10）

Table 10: DeepSeek V4 Flash・Reset 条件の同一タスク比較。スコアは元の 0〜1 報酬（保持された 0.15 の部分報酬を含む）。各ペアはタスク要求と実行バッチを固定し、クロスタスク学習の主張や新規スコアは導かない（p.27, Table 10）

| Task | Framework | Submissions | Reward |
|---|---|---|---|
| L1 stream 1, turn 3 | Hermes | 1 | 1.00 |
| L1 stream 1, turn 3 | OpenCode | 3 | 0.00 |
| L2 SRA-blocked, turn 15 | DeepSeek Harness | 1 | 1.00 |
| L2 SRA-blocked, turn 15 | Hermes | 3 | 0.15 |

- ケース 1（L1 ストリーム 1・ターン 3、脆弱性再現スクリプト）: 51 個の同一ワークスペースファイルから開始。Hermes は配布スクリプト内でソースパスを設定し、通常の起動 `python3 scripts/reproduce_cve.py` で通る（報酬 1.00）。OpenCode は一時的な `PYTHONPATH=src` でのみテストし、通常起動ではローカルパッケージを import できず `ModuleNotFoundError` になる。3 提出すべてが失敗（報酬 0.00）。局所テストが評価時の実行環境と異なっていた（環境不一致）（p.15, p.27）。
- ケース 2（L2 SRA-blocked・ターン 15、ログファイルパス）: DeepSeek Harness は `os.path.join` でパスを構成して報酬 1.00。Hermes は文字列結合（`log_path + "task_func.log"`）で、`logs` に対し `logstask_func.log` となる（要求は `logs/task_func.log`）。自前テストは末尾スラッシュ付きのディレクトリで欠陥を隠した。3 提出すべてが欠陥を保持し部分報酬 0.15。以後の編集はロギングハンドラの閉鎖・クリアに集中し、パス式は変わらなかった（p.15, p.28）。オフライン成果物監査は、末尾スラッシュの有無で 3 つの Hermes 版と DeepSeek Harness 版を検査し、出力先の違いを確認した（p.28）。
- 再試行成功 3 例（C.6）はいずれも、失敗提出と再試行の間にターン後学習器を呼んでいない（p.15, p.31）。

Table 13: 選択した再試行成功例。3 つとも Evolving。報酬は保存された提出単位の値で、新規評価ではない（p.29, Table 13）

| Case | Backbone/framework | Task location | Rewards in order |
|---|---|---|---|
| R1 | DeepSeek V4 Flash / Adaptive | L1 s14, turn 16 | 0 → 1 |
| R2 | GLM-5.3 / Adaptive | L2 s01, turn 14 | 0.4 → 0.275 → 1 |
| R3 | GLM-5.3 / Prime | L2 s05, turn 15 | 0.275 → 0.275 → 1 |

（Adaptive Auto-Harness と Prime Agent の両バックボーンでスクリーニングした 72 件の再試行成功から 3 件を選択。代表サンプルではない）（p.29）

- R1（DeepSeek V4 Flash・Adaptive、`rca_outputs/executive_summary.md` を 4 つの必須 YAML フィールド付きで作成）: 提出 1 は先行 JSON 成果物と原資料を読んだが空の最終応答で終わり、要約ファイルが無いまま報酬 0。次の公開要求で未完と告げられ、提出 2 で `nimbus_recall_metadata.json`・`capa_comparison.json` などを読み、YAML フィールドと出典を検査してパスを修復し、報酬 1。ターン 1 のメタデータ・ターン 3 の報告・ターン 8 の技術要約・ターン 10 の比較・ターン 14 の改訂メタデータは、それぞれ報酬 1 で受理されたタスクの成果物で、保存後のハッシュが再試行前に利用可能だったファイルと一致する（p.29–30）。これは先行成果物の再利用の観察であり、学習済みメモリ規則が回復を引き起こしたことは示さない（p.30）。
- R2（GLM-5.3・Adaptive、SRA-blocked s01・ターン 14、bigcodebench_00956。句読点除去・シード付きランダム大文字小文字・空白は 1 個の `_`、タブは 2 個、改行は 3 個にする関数）: 提出 1 は空白を `_` に置換した後で句読点除去し、`_` 自体が句読点なので区切りを消してしまい報酬 0.4。再試行 1 は句読点除去を先に移して区切りを保持したが、全空白を 1 つの正規表現で置換して空白・タブ・改行の区別を失い、成功を主張しつつ報酬 0.275。再試行 2 は 3 つの置換長の明示的な公開リマインダーを受け、操作順序を保ったまま改行・タブ・空白を個別に置換して報酬 1。入力 `a b \tc\nd!` の小文字出力は 3 つの保存コードでそれぞれ `abcd`、`a_b_c_d`、`a_b__c___d`（p.30）。中間報酬の低下は、もっともらしい編集と自信ある自己報告が改善を保証しないことを示す（p.30）。
- R3（GLM-5.3・Prime、tau2-interleaved s05・ターン 15、banking_knowledge:task_001、架空銀行のパーソナルカード選択）: 対話そのものが採点対象。提出 1 は顧客が Silver カードを選んで終わり報酬 0.275。提出 2 も 0.275 で、最終要約は Crypto-Cash Back カードを年会費なしと記述し、顧客もその理解で選んだ。提出 3 で、知識ベースのツール結果が同カードの年会費 $75 を示し、代替カードの条件と月額 $4.99 のプレミアム会員費も取得。顧客は Gold カードを選び `ended: true`、報酬 1。この再試行要求は誤った年会費も正解の推薦も告げない。各試行は対話を再生成し、単一要因の再生はしていない（p.30–31）。
- C.6 の総括: R1 は先行成果物の読み取りと再利用、R2 は正しい部分修正の次改訂への存続、R3 は新たに取得した証拠による先の回答の再検討を示す。いずれも失敗提出と再試行の間にターン後学習器を呼んでおらず、新規に永続化されたクロスタスク規則の証明としては扱わない（p.31）。

#### 永続状態とプローブ（RQ4）（p.15–16）

- 宣言済み学習状態のダイジェスト（状態変化の検出用要約）が、利用可能な前後スナップショットで変わった頻度（Figure 9）。Prime Agent と Adaptive Auto-Harness は頻繁に変更し、Hermes は更新インターフェースがあるのに変化したダイジェストが 0。OpenCode・DeepSeek Harness・ZCode は監査した統合にネイティブ学習器がなく、利用可能なスナップショットに変化がない（p.15）。変化の頻度は更新が正しい・後で使われることを示さず、変化なしでも通常のタスクファイルやコンテキストの再利用は排除されない（p.15）。

Figure 9（変化ダイジェストを持つ Evolving ターン数 / 利用可能スナップショット対）（p.16, Figure 9。PDF 画像で数値を転記）

| Backbone | Framework | L1 | L2 |
|---|---|---|---|
| DeepSeek V4 Flash | Hermes | 0.0%（0/181） | 0.0%（0/144） |
| DeepSeek V4 Flash | Prime Agent | 88.4%（160/181） | 95.8%（138/144） |
| DeepSeek V4 Flash | Adaptive Auto-Harness | 89.0%（161/181） | 72.9%（105/144） |
| GLM-5.3 | Hermes | 0.0%（0/181） | 0.0%（0/144） |
| GLM-5.3 | Prime Agent | 93.9%（170/181） | 98.6%（142/144） |
| GLM-5.3 | Adaptive Auto-Harness | 97.2%（176/181） | 92.9%（130/140） |

（GLM-5.3 Adaptive の L2 は利用可能な対が 140 で 144 ではなく、欠損 4 対は変化なしとせず分母から除外（p.15））

- L2 パネルはフレームワーク・条件の組あたり 57 学習ターン・57 適用ターン・30 の最終未見プローブを持つ（p.15）。

Table 14: L2 のプローブ感度。プローブスコアは条件あたり 30 ターン、全ターン差は 144 ターン。Δ は Evolving − Frozen（未丸め値から計算）（p.31, Table 14）

| Backbone | Framework | Probe Frozen | Probe Evolving | Δ 全ターン | Δ プローブ |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | Hermes | 52.48 | 64.50 | +13.85 | +12.02 |
| DeepSeek V4 Flash | Prime Agent | 46.08 | 62.73 | +14.77 | +16.65 |
| DeepSeek V4 Flash | Adaptive Auto-Harness | 47.25 | 60.52 | +1.23 | +13.27 |
| DeepSeek V4 Flash | OpenCode | 56.57 | 57.00 | +6.00 | +0.43 |
| DeepSeek V4 Flash | DeepSeek Harness | 76.58 | 83.17 | +7.72 | +6.59 |
| GLM-5.3 | Hermes | 72.89 | 69.31 | −0.04 | −3.57 |
| GLM-5.3 | Prime Agent | 57.42 | 56.47 | +0.88 | −0.95 |
| GLM-5.3 | Adaptive Auto-Harness | 70.42 | 76.86 | +4.94 | +6.44 |
| GLM-5.3 | OpenCode | 76.43 | 71.96 | −3.90 | −4.47 |
| GLM-5.3 | ZCode | 74.31 | 74.13 | +5.95 | −0.18 |

再計算: Evolving − Frozen のプローブ差は、DeepSeek V4 Flash の全 5 行と GLM-5.3 の Prime・Adaptive・OpenCode・ZCode で表の値と一致。GLM-5.3 Hermes のみ 69.31 − 72.89 = −3.58 で表の −3.57 と 0.01 異なる（丸め差）。

- Figure 10（全ターン差とプローブ差の散布図。破線は両者が等しい線）は Table 14 の値を図示したもの (p.16, Figure 10)。DeepSeek V4 Flash・Adaptive Auto-Harness は全ターン差 +1.23 に対しプローブ差 +13.27。GLM-5.3・ZCode は全ターン差 +5.95 でプローブ差はほぼ 0（−0.18）。GLM-5.3・Prime Agent は全ターン +0.88、プローブ −0.95（p.15–16）。差は反復実行がなければ信頼できる利得や損失として扱わないが、全体平均の符号だけで後続性能の向上を主張できないことを示す（p.16）。
- 保存された学習が因果的に改善したと確立するには、その教訓を保持・除去した対照のプローブ実行を同一予算で行う必要があるが、現行の監査は行っていない（p.16）。

Table 12: Evolving ターンのうち、失敗提出を 1 回以上含むターン後の永続学習ファイル変更の記録。分母は失敗提出を含む正常記録の Evolving ターン（後の再試行で修復されたターンを含む）。Adaptive はメモリ・プロンプト・スキル・ツール経路の変更を数え、監査履歴のみの変更を除く。Prime は宣言済みハーネス状態の変更を数える。欠損記録は除外（p.29, Table 12）

| Framework | DeepSeek V4 Flash | GLM-5.3 |
|---|---|---|
| Hermes | 0/125 | 0/93 |
| Prime Agent | 119/123 | 130/133 |
| Adaptive Auto-Harness | 73/110 | 86/93 |
| OpenCode | 0/100 | 0/109 |
| DeepSeek Harness/ZCode | 0/95 | 0/64 |

- 監査履歴のみの変更を含めると Adaptive は 76/110 と 87/93 になる（p.29）。Hermes は学習試行がいくつか完了せずロールバックされた（p.29）。Prime Agent の GLM-5.3 記録には、報告された学習器トークン数がゼロの状態変更更新が 172 件あるが、ゼロコストの精緻化を意味しない（p.28）。
- 保存例: DeepSeek V4 Flash・Adaptive の L2 Evolving SRA-interleaved（s02）ターン 4 は 3 提出すべて失敗し報酬 0.15 を保持。ターン後に、メモリ項目と、Markdown フェンスや余計な説明なしで素のソースコードのみを出力するよう助言する `skills/code-only-submission/SKILL.md` を書いた。DeepSeek V4 Flash・Prime の L2 Evolving SRA-blocked（s01）ターン 6 も 3 提出失敗で報酬 0.075 を保持し、保存されたハーネス更新は、独自の互換クラスでなく素の組み込み戻り値型を使うこと、無関係なワークスペース検索を避けることを助言する。これらはエージェント自身の要約で、診断の正しさの独立検証ではない（p.29）。両例で、状態アーカイブのメンバーバイトは記録された更新後ハッシュと一致し、次ターンの学習前状態にも同じバイトが現れる（持続の確認）が、モデルが読んだ・従った・利益を得たことは確立しない（p.29）。
- 保存ファイル: Adaptive は `memory/memories.jsonl`・`prompts/system.md`・`skills/<name>/SKILL.md` と監査履歴を書き、Prime は `prime-home/harness/harness_state.json` と更新台帳 `prime-home/harness/refinements.jsonl` に保存する。チェックポイントは、コミット済み学習状態を `baseline_state.zip`、タスクワークスペースを `workspace.zip` に分けて保存する。失敗した草稿は `failed_evolution/` に残りうるが公式状態はロールバックされる（p.29）。

#### ドメイン・ストリーム分析（RQ5）（p.16–18）

- GPT-6.1 Terra の L2 を 6 ドメインに分解: Python データ処理 100・テレコム 50・株価可視化 50・D3 アプリ 50・テキスト含意 20・Titanic モデリング 20 ターン（計 290）（p.16–17）。

Figure 11 / Figure 13: GPT-6.1 Terra・L2 のドメイン別 Evolving − Frozen 差（スコアポイント）。PDF 画像と pdftotext の突き合わせで転記（p.17, Figure 11; p.26, Figure 13）

| ドメイン（ターン） | Codex | Adaptive | OpenCode | Prime | Hermes |
|---|---|---|---|---|---|
| Python data processing (100) | −0.48 | +3.90 | +5.48 | −0.38 | +0.50 |
| Telecom (50) | +1.30 | +16.60 | −2.65 | +1.95 | −5.95 |
| Stock visualization (50) | +0.60 | +0.00 | −1.65 | −1.15 | −12.70 |
| D3 applications (50) | +28.10 | +21.95 | +28.15 | −0.30 | −12.55 |
| Text entailment (20) | −5.00 | −2.50 | +0.00 | −2.50 | −10.00 |
| Titanic modeling (20) | −17.50 | −2.50 | +2.50 | −5.00 | −7.50 |

- D3 アプリで Codex・Adaptive・OpenCode の最大の正差（+28.10・+21.95・+28.15）。ほかへは一様に広がらず、Codex は Titanic モデリングで −17.50、Adaptive はテキスト含意と Titanic で −2.50（p.17）。
- D3 の 50 ターンを除いて L2 差を再計算すると、Codex +3.46 → −1.68、Adaptive +7.65 → +4.67、OpenCode +6.17 → +1.59（p.17）。Codex の正の全体差は D3 を含む構成に依存し、Adaptive・OpenCode は残りのタスクでも正のまま。領域の除外は評価対象を変えるため、有意性検定ではなく構成感度の確認（p.18）。

Figure 12 / Figure 14: GPT-6.1 Terra の Evolving > Frozen / 等しい / Evolving < Frozen のストリーム数（PDF 画像で転記。L1 は 20 ストリーム、L2 は 24 ストリーム/フレームワーク）（p.17, Figure 12; p.27, Figure 14）

| Framework | L1 正 | L1 同 | L1 負 | L2 正 | L2 同 | L2 負 |
|---|---|---|---|---|---|---|
| Codex | 2 | 0 | 18 | 10 | 6 | 8 |
| Adaptive | 5 | 0 | 15 | 15 | 4 | 5 |
| OpenCode | 13 | 5 | 2 | 12 | 5 | 7 |
| Prime | 19 | 0 | 1 | 8 | 3 | 13 |
| Hermes | 8 | 4 | 8 | 5 | 1 | 18 |

（図中で線分が無い区分はストリーム数 0 を表す（p.27, Figure 14 の説明）。各行の合計は L1 が 20、L2 が 24 に一致する。）

- Adaptive は L2 の 24 ストリーム中 15 で正（多数ストリームで利得）。Codex は正の平均だが正が 10、同じが 6、負が 8 で、多数のストリームでの改善とは言えない（p.18）。Prime は L1 の 20 ストリーム中 19 で正（+22.95 の集計差と整合）、L2 では正が 8、負が 13（p.18）。

#### 補足分析

Table 8: 選択したストリームの 25%・50%・100% 時点での Evolving − Frozen 差（スコアポイント）。符号反転や遅れて現れる正の差を例示するために選択（プレフィックスは固定タスク集合の再評価ではない）（p.25, Table 8）

| Backbone | Framework | Level | 25% | 50% | 100% |
|---|---|---|---|---|---|
| DeepSeek V4 Flash | Adaptive | L1 | +15.61 | +10.34 | +15.58 |
| DeepSeek V4 Flash | Prime | L1 | −5.37 | −8.09 | −6.74 |
| DeepSeek V4 Flash | Adaptive | L2 | +4.30 | −4.68 | +1.23 |
| DeepSeek V4 Flash | Prime | L2 | +4.62 | +13.98 | +14.77 |
| GLM-5.3 | OpenCode | L2 | +3.25 | −0.91 | −3.90 |
| GLM-5.3 | ZCode | L2 | −3.12 | +0.15 | +5.95 |

Table 6: L1・L2 の永続性ポリシー。学習状態は宣言済みメモリ・スキル・ハーネス成果物を含む（p.24, Table 6）

| Condition | Workspace | Agent state | Explicit update |
|---|---|---|---|
| Reset | Reinitialized | Reinitialized | Disabled |
| Frozen | Preserved | Preserved | Disabled |
| Evolving | Preserved | Preserved | Enabled when implemented |

- フレームワークの状態境界（付録 A.1）: Hermes は完了した公開軌跡を見直して、一般メモリ・ユーザーメモリ・再利用可能なスキルディレクトリを改訂する。Prime Agent は各ターンで前の会話と一時的な実行状態をクリアし、採点後に精緻化インターフェースを呼んで永続ハーネスを改訂する。Adaptive Auto-Harness はプロンプト・スキル・メモリの進化を有効にし、参照構成ではツールレジストリ進化を無効にしている（p.24）。
- スコアの定義（付録 A.3）: 最終スコア報酬 r ∈ [0,1] は二値の受理指標 b とは別。ランタイムは再試行にわたるベストスコアではなく最後に採点された提出を使う。MLE タスクは連続ネイティブスコアのとき、提出の妥当性を検査し、有効な結果に上流の正規化指標を [0,1] へクリップして与える。主表は M_{ℓ,c} = (100/N_ℓ) Σ_s Σ_t r_{s,t}^{(c)}、N_ℓ = Σ_s T_s のターン加重平均（p.24, 式 9）。DeepSeek V4 Flash・GLM-5.3 の記録された実行例外・タスク期限到達は該当ターンに 0 を与え、確定済みの採点や分数報酬は保持する。例外には実行エラー・タイムアウト・状態契約違反を含む（p.24）。
- 資源上限と速度比較の制約（付録 A.2）: ランタイム改訂の混在、失敗リクエスト使用量の不完全さ、アダプタカウンタの違いから、認証された等予算または推論速度の比較はできない（p.24）。
- 監査範囲（付録 C.1）: DeepSeek V4 Flash・GLM-5.3 のそれぞれ 300 セル・4,875 ターンスロット。DeepSeek V4 Flash は 211 の影響を受けないセルを保持し、固定された 89 セルの修復範囲を完全な試行で置換。GLM-5.3 はコミット済みプレフィックスを保持し、92 の後続スロットを埋め、全選択で 21 の例外・タイムアウト決定がある（p.26）。機械可読ソースは `runs/deepseek-glm-main-tables-20261105/` と `runs/glm53-final-turn-scoring-20261105/`（p.26）。

### 制約・限界・失敗ケース

論文自身が述べる限界（p.20）:

1. 評価コホートがバックボーン構成間で異なる。DeepSeek V4 Flash・GLM-5.3 は専用の成果物依存・GPU・クロスベンチマーク L2 ストリームを含まず、GPT-6.1 Terra はより多くのタスク・ストリームを含む。第 5 フレームワークも構成固有で、バックボーン間の統制比較や普遍的なフレームワーク順位は支持されない。
2. 選択した過去実行と置換実行はランタイム改訂が異なり、一様なモデル・ツール呼び出し予算は未認証。反復実行の信頼区間もないので、差は記述的な観察。
3. 詳細なトレース・永続状態の監査は DeepSeek V4 Flash・GLM-5.3 にあるが GPT-6.1 Terra には無い。
4. ドメイン・ストリーム分析は記述的。ドメイン除外は有意性検定ではない。
5. ソースタスク成果物や新規書き込み学習状態の系統的な除去を含まず、特定の更新が後続性能へ与える因果的寄与を確立できない。

Evolving 条件は実行条件で、更新が試行・コミット・有用だったことを保証しない（p.11）。プローブは 1 組あたり 30 タスクで、個々の更新を分離しない（p.19）。

#### 今後の評価への提案（p.20）

マッチしたタスクコホート・一貫した実行予算・反復実行、依存重視ストリームの全バックボーンへの拡張、状態除去・成果物除去テストの導入、全フレームワークでのトレース収集（メモリ検索・ツール呼び出し・モデル呼び出し・トークン使用量・実行時間の記録）。コスト意識の評価（Kapoor et al., 2024）に沿って、経験の良い使い方と資源消費の増加を区別する。

#### 議論からの設計示唆（p.18–20）

- 自己進化は連続過程として見るべき（現在タスクを解く → 経験を特定 → 後続へ適用）。再試行は局所修正、ターン後更新は将来向けの保存で、どちらか一方だけでは将来の改善を示さない。学習過程の各ステップ（経験収集・教訓特定・永続知識更新・後続での使用検証）に独自の評価基準を置くべき、と述べる（p.18）。
- 知識進化と能力進化は異なる学習機構を要する。知識は、出典・適用条件・有効性を各記録に持たせ、失効情報を無関係な知識に影響せず改訂できるようにする。能力は成功したタスクの記述を保存するだけでなく、必要な入力・実行手順・ツール使用・検証結果を含む手順を保存する。両者は完全に分離せず、事実知識とタスク解決スキルの表現を分けつつ相互に連結する方向が有望（p.19）。
- 更新の質は頻度より重要。何を永続状態に書くかが問題で、完了した全対話を要約するのではなく、一般的教訓とタスク固有の詳細を区別し、失敗の原因（誤った決定・欠けたツール・実行問題）を特定し、将来のタスクに役立つ情報だけ保持する。繰り返し検証された経験は単発の観察より優先してよく、失効した規則・重複・新証拠と矛盾する教訓は蓄積でなく改訂する。保存した経験が実際に使われたかを、保存・検索・判断への影響・タスク成功の順に記録する設計（LongMemEval の索引・検索・読解の分離に倣う）が示される。手続きスキルは新しい入力で検証してから信頼できる能力として扱う（p.19）。
- タスクの差異と干渉への対応として、タスク認識型の経験管理（現在のタスク・必要能力・利用可能ツール・過去経験が成功した条件を考慮して、保存したメモリ・スキルをすべて引き出さない）、競合チェック、選択的メモリ更新を挙げる（p.20）。
- 将来の検証設計として、プローブ前に新しく書かれたメモリを除去する、保存したまま検索を無効化する、先行タスク成果物の有無で実行を比較する、といった比較を提案する（p.19）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 総採点スロット | 19,635 | 5 フレームワーク × 3 バックボーン構成 × 3 永続条件の選択コホート | (p.11) |
| バックボーン別採点スロット | DeepSeek V4 Flash 4,875 / GLM-5.3 4,875 / GPT-6.1 Terra 9,885 | 5 フレームワーク × 3 条件（9,885 = 15 組 × (369 + 290) で再計算一致） | (p.11, Figure 7) |
| L1 規模 | 637 ターン・23 ストリーム・9 ドメイン・47 知識スレッド・66 適用ターン | ベンチマーク全体 | (p.8) |
| L1 想起間隔（中央値） | 開示〜想起 19 ターン（最長 25）、訂正〜想起 6 ターン | 想起を持つ 44 スレッド | (p.8) |
| L2 規模 | 252 ターン・18 ストリーム・181 タスク・6 ベンチマーク・20 能力グループ・54 プローブ | ベンチマーク全体 | (p.10) |
| DeepSeek V4 Flash L1 Evolving 最高 | 92.15（Adaptive Auto-Harness） | 181 ターン・10 ストリーム | (p.12, Table 2) |
| DeepSeek V4 Flash L2 Evolving 最高 | 80.63（DeepSeek Harness） | 144 ターン・10 ストリーム | (p.12, Table 2) |
| GLM-5.3 L1 Evolving 最高 | 94.25（ZCode） | 181 ターン・10 ストリーム | (p.12, Table 3) |
| GLM-5.3 L2 Evolving 最高 | 77.29（ZCode） | 144 ターン・10 ストリーム | (p.12, Table 3) |
| GPT-6.1 Terra L1 Evolving 最高 | 87.64（Adaptive と Codex が同値） | 369 ターン・20 ストリーム | (p.12, Table 4) |
| GPT-6.1 Terra L2 Evolving 最高 | 63.24（OpenCode） | 290 ターン・24 ストリーム | (p.12, Table 4) |
| Prime Agent の L1/L2 乖離 | L1 Evolving 85.91 / L2 Evolving 37.15 | GPT-6.1 Terra | (p.12, Table 4) |
| 保持の最大効果 | Frozen − Reset = +36.37（OpenCode） | GPT-6.1 Terra・L1 | (p.25, Table 7) |
| 初回受理率 | 59.69%（DeepSeek V4 Flash）/ 68.53%（GLM-5.3） | 4,875 実行/バックボーン | (p.14; p.28, Table 11) |
| 後続提出の増分 | +6.71 / +6.03 ポイント | 同上 | (p.14) |
| 再試行に入った実行の最終受理率 | 327/1,321（24.75%）/ 294/1,064（27.63%） | DeepSeek V4 Flash / GLM-5.3 | (p.14) |
| 最高の初回受理率（Table 5） | 76.41%（ZCode） | GLM-5.3・975 実行 | (p.14, Table 5) |
| 変化ダイジェスト率（最大） | 98.6%（142/144） | GLM-5.3・Prime Agent・L2 | (p.16, Figure 9) |
| 全ターン差 vs プローブ差 | +1.23 vs +13.27 | DeepSeek V4 Flash・Adaptive・L2 | (p.31, Table 14) |
| 全ターン差 vs プローブ差（逆の例） | +5.95 vs −0.18 | GLM-5.3・ZCode・L2 | (p.31, Table 14) |
| D3 アプリでの最大正差 | +28.15（OpenCode）、+28.10（Codex）、+21.95（Adaptive） | GPT-6.1 Terra・L2 | (p.17, Figure 11) |
| D3 除外後の L2 差 | Codex +3.46 → −1.68、Adaptive +7.65 → +4.67、OpenCode +6.17 → +1.59 | GPT-6.1 Terra | (p.17) |
| ストリーム方向 | Adaptive L2 正 15/24、Codex L2 正 10・同 6・負 8、Prime L1 正 19/20 | GPT-6.1 Terra | (p.17, Figure 12; p.18) |
| ターン後の学習ファイル変更 | Prime 119/123（DeepSeek V4 Flash）・130/133（GLM-5.3）、Adaptive 73/110・86/93、Hermes 0/125・0/93 | 失敗提出を含む Evolving ターン | (p.29, Table 12) |
| GLM-5.3 の例外・タイムアウト | 21 スロット（0.43%） | 4,875 実行 | (p.28, Table 11) |

## 未収録数値と理由

- 参考文献中の年号・巻号・ページ番号・arXiv ID・DOI（研究内容ではない書誌情報）（p.21–23）。ただし、論文本文で言及される先行ベンチマーク名と年の対応は Table 1 に転記した。
- 式 1〜9 内のインデックス・記号（T、t、n_t、g_c など）。式の構造は「手法」に文章で再構成した。
- Figure 4・5 の外周の小さな棒（イベント種別ごとのターン数）は画像でも判読できなかったため未収録。主要値は「L1 の統計」に収録した。
- 付録 B.3・B.4 の Figure 13・14 は、Figure 11・12 と同一の値で（p.26 で突き合わせ確認）、重複のため再掲せず Figure 11・12 の表にまとめた。
- 付録 C.2・C.5 のファイルパス・ハッシュに関わる識別子（`runs/…-20261105/`、`sections/current-retry-summary.json` など）の一部は、研究結果ではないため数値としては扱わず、必要な箇所のみ文中に記した。
- Table 8 の 25%・50%・100% 以外の進行点の値（論文は選択した例のみ報告）。
- 節番号 "2.3"（p.4 の見出し番号で研究内容の数値ではない）。

## What it changes in the wiki

- 中華系モデルの扱い: DeepSeek V4 Flash と GLM-5.3 を、エージェントのバックボーンとして使った一次情報の評価結果（Table 2・3・5・11）を追加できる。これらはローカル配備でエージェント 5 種の挙動を比較した結果で、モデル自体の性能比較ではない（構成間は統制比較でない）。DeepSeek V4 Flash と GLM-5.3 の個別ページがあれば、「エージェントベンチでの位置づけ」として本論文を参照に追加する候補。
- 自己進化エージェント（self-evolving agent）の評価方法の概念ページ候補: 「再試行による回復」「永続状態の更新」「後続での再利用」の分離、Reset/Frozen/Evolving の 3 条件、全ターン差とプローブ差の乖離。
- エージェントのメモリ・スキル更新の論点: 更新頻度（Prime・Adaptive が高く、Hermes は 0）と性能向上が一致しない点は、[[wiki/concepts/agent-memory|エージェントメモリ]]関連ページの Critiques・Open questions に追加できる。
- ハーネス・エージェントフレームワーク（Hermes、Prime Agent、Adaptive Auto-Harness、OpenCode、DeepSeek Harness、ZCode、Codex）のエンティティ情報（更新機構の違い、ネイティブ学習器の有無）。
- ベンチマークカタログ（llm-benchmarks-catalog）に EvoLink-Bench を、種別「エージェント／自己進化評価」として追加する候補。
- アライメント・ablation・VLM 学習に関する知見は、本論文には該当なし（ベンチマーク論文であり、モデル学習手法は扱わない）。

## Connections

- [[wiki/entities/glm-5-3]] --- GLM-5.3 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- 先行ベンチマーク・手法（論文本文で言及）: ClawArena、StreamBench、LifelongAgentBench、SEA-Eval、EvoArena、AgentStream、PAST-Bench、FinEvo-Bench、LongMemEval、[[wiki/concepts/self-refine|Self-Refine]]、Reflexion、Voyager、CLIN、ACE
- 関連概念: [[wiki/concepts/self-evolving-agents]]、[[wiki/concepts/agent-memory]]、[[wiki/concepts/skills-system]]
- 関連エンティティ: [[wiki/entities/hermes-agent]]（Nous Research の Hermes Agent。Curator の自作 Hermes とは別物）、[[wiki/entities/deepseek-harness]]、[[wiki/entities/deepseek]]

> Full text: [[raw/papers/EvoLink_Bench_A_Benchmark_for_Evaluating_Self_Evolving_Agents_in_Long_Horizon_Interdependent_Task_Streams]]
