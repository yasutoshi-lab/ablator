---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Collect_for_Coverage_Replay_with_Evidence_Adaptive_and_Efficient_On_Policy_Distillation_for_Long_Horizon_Agents.pdf
sidecar: raw/papers/Collect_for_Coverage_Replay_with_Evidence_Adaptive_and_Efficient_On_Policy_Distillation_for_Long_Horizon_Agents.md
tags: [paper, on-policy-distillation, prefix-replay, long-horizon-agent, swe-agent, deep-research, qwen3-5, confidence-gating, ablation]
confidence: high
---

# Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents

## Citation

- **タイトル**: Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents
- **著者**: Haowen Hou（上海交通大学・上海創新研究院・JD.com）et al.（Gen Li, Ruilin Li, Yicheng Liu, Zhen Huang, Shuai Dong, Congcong Wang, Kaiwen Tuo, Hongrui Wu, Zelin Peng, Kanghui Tian, Ji Zhao, Dianyi Wang, Jiaqi Wang〔責任著者〕）。所属は上海交通大学（1）・Shanghai Innovation Institute（2）・JD.com（3）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue の記載は本文中に確認できなかった）
- **arXiv**: 2611.34756
- **URL**: https://arxiv.org/abs/2611.34756
- **OCR 方式と直読補正**: pdf-ocr のレイアウトモード（GLM-OCR + PP-DocLayoutV3）で取得。要直読の p.3・p.7・p.8 を PDF 原本のページ画像と pdftotext で照合し、表（Table 1・Table 2）の数値は OCR と原本が一致した。図（Fig. 1・Fig. 2）内の数値は OCR に無かったため原本から補った（p.3 の Fig. 1 の棒グラフ値と軌跡長、p.8 の Fig. 2 の棒グラフ値と誤差棒）。

## Summary

長い軌跡を持つエージェント（ソフトウェア工学と Deep Research）の on-policy distillation（OPD）は、更新のたびに新しい環境ロールアウトが要るため高コストである。保存済みの履歴（prefix）から現行 student の 1 ターン分の応答だけを生成して蒸留する「prefix replay」は安いが、(1) teacher だけで集めた軌跡には student が誘発する履歴が無く、履歴を広げると teacher の信頼性が落ちる、(2) 位置だけで決める固定のターン配分では、軌跡のどの深さにも現れる重要な判断を拾えない、という 2 つの限界がある。本論文の CARE-OPD は、student を先頭区間だけ走らせて teacher が引き継ぐ「student-seeded」収集と、応答単位の teacher 信頼度ゲートで前者に、軌跡完了後に後続の実行結果を根拠に重要ターンを選ぶ「hindsight replay allocation」で後者に対処する。Qwen3.5（student 9B・teacher 27B）の SWE-bench Verified で成功率 59.5±0.3%（非同期 online OPD の 1 ターン蒸留は 57.1±0.4%、vanilla prefix replay は 53.7±1.1%）、BrowseComp-Plus で 49.6±0.5% を得て、同一ハード条件で非同期 online OPD に対し学習時間を 45%、環境アクションを 44% 削減した (p.1, p.7, p.8, Table 1, Table 2)。

## Key claims

### 何が新しいか（核心）

- 先行研究 ReOPD（prefix replay の同時期研究）は、teacher が生成した履歴だけを集め、ターンの位置に対して単調減少する確率で早いターンを優先する。本論文はこれを「収集の履歴源が teacher に固定」「軌跡内の配分が位置だけに依存」という 2 つの静的な設計と捉え、長い軌跡では不十分だと分析する (p.2, p.3)。
- prefix replay 全体を「どの履歴を集めるか」と「どのターンを再利用するか」の 2 つの設計問題に分解し、候補更新 (τ, t, y) の学習質量を「軌跡サンプリング × ターン配分 × 応答サンプリング × 応答の受理」の積で表す枠組みを示した (p.4, 式(3))。
- 収集側: student-seeded teacher completion で履歴の被覆を student 寄りに広げ、広げたことで増える teacher の低信頼な評価を、応答生成後に決める応答単位の信頼度ゲートで除く (p.5)。
- 再利用側: 軌跡が終了した後に、後続の観測と最終結果という「後知恵」の根拠を使って、診断・修正・検証にあたる teacher 生成ターンを選ぶ。選択器は rollout 用 teacher に選択クエリを 1 つ追記するだけで、軌跡の KV キャッシュを再利用する (p.5, p.6)。
- 環境との相互作用は収集段階だけに限られ、学習は 1 ターン単位の on-policy 応答生成のまま、長い環境ロールアウトを学習のクリティカルパスから外せる (p.6)。

### 手法

**記法と目的関数** (p.4)

- ターン t で方策 π は履歴 h_t = (x, o_1, a_1, …, o_{t-1}, a_{t-1}, o_t) を条件に応答 a_t をサンプルする。ロールアウトの軌跡 τ = (x, o_1, a_1, …, o_T, a_T, o_{T+1})。N_τ は τ 中の student 生成トークン数、s_k は k 番目のトークン前の文脈、π_θ は現行 student、π_T は固定 teacher。
- 完全 online の agent OPD は現行 student を環境で実行し、軌跡に沿ったトークン平均の reverse KL を最小化する（式(1)）: L_OPD(θ) = E[(1/N_τ) Σ_k D_KL(π_θ(·|s_k) ‖ π_T(·|s_k))]。更新ごとに新しい環境ロールアウトが必要になる。
- prefix replay は保存軌跡をターン t で切って h_t を得て、y ~ π_θ(·|h_t) をサンプルし、y に沿って teacher を評価する。応答は環境では実行しない。応答長 L に対する replay 損失は式(2): L_replay(θ; h_t, y) = (1/L) Σ_j D_KL(π_θ(·|h_t, y_{<j}) ‖ π_T(·|h_t, y_{<j}))。1 回の更新は軌跡ではなく応答 1 つの生成で済み、実行済みの 1 履歴が student の変化に応じて繰り返し使える。

**学習質量の分解** (p.4, 式(3))

- 保持された軌跡プールを D、現在の replay ミニバッチを B として、候補 (τ, t, y) の未正規化の学習質量を q̃_θ(τ, t, y; B) = p_D(τ) · q_alloc(t|τ) · π_θ(y|h_t) · g(h_t, y; B) と分解する。各因子は順に軌跡サンプリング、ターン配分、応答サンプリング、応答受理。
- 限界(1): teacher のみの収集では p_D に student 誘発の履歴が無く、また p_D は使える履歴を決めるだけで、応答 y に対する teacher の目標の信頼性は保証できない。履歴被覆と応答受理は一体で設計する必要がある。限界(2): q_alloc は重要度の異なるターンへ replay を配分するが、固定の位置規則では学習すべき重要ターンを見分けにくい。

**信頼度制御つきの履歴被覆（収集側）** (p.5)

- prefix replay は、サンプルする応答については on-policy だが、保存された履歴については off-policy である。teacher のみのプールには student の早期の誤りが招く状態が無く、序盤の 1 回のずれが後続の多数の観測を変えうる。
- 軌跡 i ごとに z_i ~ Bernoulli(α)（α は student-seeded 軌跡の割合）を引く。z_i = 0 なら teacher が全軌跡を生成する。z_i = 1 なら student の roll-in 長 K_i ~ Uniform{1, …, K_max} を引き、student がターン K_i まで行動し、teacher がターン K_i + 1 から軌跡を完了させる。収集に使う凍結 student を π_{θ0} として、挙動方策は式(4): z_i = 1 かつ t ≤ K_i なら π_{θ0}(·|h_t)、それ以外は π_T(·|h_t)。
- student のターンは文脈として残るだけで replay の対象にならず、teacher 継続側のターンだけが配分の対象になる。roll-in 中に student がタスクを完了した場合、teacher の継続が無いので軌跡は捨てる。
- 被覆を広げても更新が信頼できるとは限らない。student-seeded 軌跡の切り替わり点付近で、student 応答への低信頼な評価が増えることを 4.4 節で確認している。そこで応答サンプル後に受理を決める。候補の prefix h と応答 y ~ π_θ(·|h) について、トークン位置 j の teacher 分布を p_j^T = π_T(·|h, y_{<j}) として、teacher の確信度を平均の最大トークン確率で要約する（式(5)）: P_T(h, y) = (1/L) Σ_j max_{v∈V} p_j^T(v)。この設計は SAGE-OPD のターン単位の信頼度重み付けに着想を得たと述べている。
- 棄却割合 γ ∈ [0, 1] について、ミニバッチ B 内の確信度スコアの γ 分位点を τ_γ(B) とし、P_T(h, y) ≥ τ_γ(B) のときだけ更新を受理する（式(6)、指示関数 g_γ）。ゲートは確信度の下位 γ 割合を棄却するため、有効バッチサイズが予測可能に保たれる。確信度は応答の正しさではなく teacher の分布上の確信の代理である。棄却された応答は勾配に寄与しないが、その prefix は後の replay で再び使える。式(5)で必要な teacher ロジットは OPD がもともと計算しているため、ゲートの追加推論コストは小さい。

**Hindsight replay allocation（再利用側）** (p.5, p.6)

- 軌跡が終了した後に配分を行う。モデルベースの判定器（judge）が、タスク、軌跡全体の実行フィードバック、結果、固定の選択予算を受け取り、診断・修正・検証が後続の根拠で裏付けられる teacher 生成ターンを選ぶ。
- 軌跡 i の適格な teacher 生成ターンの添字集合を E_i、選択割合を r として、judge は大きさ m_i = ⌈r |E_i|⌉ の部分集合 S_i ⊆ E_i を返す。配分は式(7): q_alloc(t|τ_i) = I[t ∈ S_i] / m_i。軌跡内で割合を固定することで、タスクをまたぐスコアの較正を避ける。
- 学習時はまず軌跡を、次にその選択ターンの 1 つをサンプルする。これにより、ターン数が多い軌跡が、それだけで余分な重みを得ることを防ぐ。
- 実装: 各ターンに一時的な識別子を振り、rollout 終了後に選択クエリを 1 つ追記する。クエリは rollout teacher の軌跡 KV キャッシュを再利用する。replay の前に一時識別子と選択器の出力は取り除くため、student は将来の根拠を含まない元の prefix を受け取る。

**アルゴリズム 1（CARE-OPD）** (p.6)

- 入力: 収集用タスク集合 X_col、π_T、π_{θ0}、α、K_max、r、γ、最適化ステップ数 U、バッチサイズ B、学習率 η。
- Stage I（収集と hindsight 配分）: D を空にし、各タスク x について z ~ Bernoulli(α) を引き、z = 1 なら K ~ Uniform{1, …, K_max} を引く。式(4)の π^col で x を実行して τ を得る（E は τ の teacher 生成ターン）。検証に失敗するか E が空なら τ を捨てて続行する（検証済みの完了のみ保持）。HindsightSelect(π_T, x, τ, E, ⌈r|E|⌉) で S を得て、D に (τ, S) を加える。
- Stage II（replay 学習）: θ ← θ_0。U 回、(1) D から (τ_b, S_b) を B 個一様にサンプル、(2) 各 b で t_b ~ Uniform(S_b) を引いて h_b を抽出（軌跡ごとに prefix 1 つ）、(3) y_b ~ π_θ(·|h_b) をサンプル、(4) ℓ_b = L_replay(θ; h_b, y_b) と確信度 c_b = P_T(h_b, y_b) を計算、(5) q_γ を {c_b} の γ 分位点とし A = {b : c_b ≥ q_γ} を受理集合とする、(6) θ ← θ − η ∇_θ (1/|A|) Σ_{b∈A} ℓ_b で更新。
- コスト面: 環境相互作用はプール構築時だけで、hindsight 配分は収集した軌跡ごとに 1 回だけ走る。選ばれた prefix は student が変わるたびに繰り返し更新に使える。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| タスク | Software Engineering（SWE）と Deep Research の 2 つの長期エージェントタスク | (p.6) |
| SWE の学習データ | SWE-Gym を学習セットと 100 タスクの検証セットに分割し、学習セットから全学習軌跡を収集 | (p.6) |
| SWE の評価 | SWE-bench Verified の task success | (p.6) |
| Deep Research の学習データ | 公開ソースから品質管理パイプラインで作ったデータ（付録 A） | (p.6, p.13) |
| Deep Research の評価 | BrowseComp-Plus の answer accuracy。retriever は Qwen3-Embedding-8B、judge は gpt-oss-20b | (p.6) |
| SWE の scaffold | OpenHands（既定のシステムプロンプトとツールを維持） | (p.6) |
| Deep Research の scaffold | Uni-Agent を改造し、search・open・find の 3 ツールを提供 | (p.6) |
| コンテキストとターン上限 | SFT・OPD とも 128K コンテキスト、150 ターン | (p.6) |
| OPD の計算資源 | 4 GPU ノード（teacher 用 1、student の rollout 用 2、student の更新用 1）、各ノード [[wiki/entities/nvidia|NVIDIA]] H200 × 8 | (p.6, p.13) |
| OPD の最適化 | 60 ステップ、学習率 10^-6、バッチサイズ 64 | (p.6, p.13, Table 5) |
| SFT の最適化 | 学習率 10^-5、バッチサイズ 64、3 エポック | (p.13, Table 5) |
| 非同期 OPD | 最大 staleness は学習更新 4 回 | (p.13, Table 5) |
| seed | 各学習手法 3 seed、平均 ± 標本 SD を報告 | (p.6) |
| Qwen3.5 系 | student は Qwen3.5-9B、teacher は Qwen3.5-27B（thinking 有効） | (p.7) |
| [[wiki/concepts/qwen3|Qwen3]] 系 | student は Qwen3-8B、teacher は Qwen3-Coder-30B-A3B-Instruct。ツール呼び出し形式が異なるため、Qwen3-8B を先にコールドスタート（付録 C）して初期 student とする | (p.7, p.13) |
| Qwen3 のコールドスタート（付録 C） | R2E-Gym-Subset（リポジトリは SWE-bench と重複しない）から無作為に 500 タスクを選び、Qwen3-Coder-30B-A3B-Instruct の候補軌跡のうち成功したものを rejection sampling で残して Qwen3-8B を SFT。SWE-bench Verified は生の Qwen3-8B が 8.6%、コールドスタート後が 10.8% | (p.13) |
| Qwen3 の Deep Research 評価（付録 D） | BrowseComp-Plus で teacher（Qwen3-Coder-30B-A3B-Instruct）17.3%、初期 student（Qwen3-8B）12.7%、差 4.6 点のため除外 | (p.14, Table 6) |
| 既定ハイパラ | α = 0.1、γ = 0.1、r = 0.4。K_max は未調整で収集時の平均軌跡長に設定（Qwen3.5 で SWE は 72、Deep Research は 20） | (p.15, p.13, Table 8) |

比較対象ベースライン (p.7):

- **SFT**: rejection sampling で残した成功 teacher 軌跡の behavior cloning。Deep Research では、各 OPD 実行のタスク予算に合わせて固定の 3,840 タスクから候補軌跡を生成。
- **Fully online OPD**: 現行 student を環境で実行して OPD 損失を適用。全ターンを蒸留する版と、1 ランダムターンのみの版（Table 2 では同期・非同期、1 ターン・全ターン）。
- **ReOPD**: teacher 生成の履歴と位置減衰つき replay。掃引で最良の κ = 0.9 を使用（付録 E）。
- **Vanilla prefix replay**: teacher 生成の履歴から適格ターンを一様にサンプルする。hindsight 配分も信頼度ゲートも無い。

### 主結果

**Table 1**: SWE-bench Verified の task success（%）と BrowseComp-Plus の answer accuracy（%）。全学習手法は同じ初期 student から開始。太字は最良、下線は次点（原本の体裁）。Qwen3 の Deep Research は、候補 teacher が初期 student を 4.6 点しか上回らず蒸留の余地が小さいため省略（付録 D）。

| 手法 | Qwen3.5 SWE-bench Verified | Qwen3.5 BrowseComp-Plus | Qwen3 SWE-bench Verified |
|---|---|---|---|
| Teacher | 67.2 | 57.8 | 43.0 |
| Initial student | 53.2 | 42.5 | 10.8 |
| SFT（offline teacher imitation） | 54.7±0.4 | 46.1±1.5 | 17.6±1.0 |
| Online OPD: Full trajectory（all turns） | 56.3±0.6 | 47.2±0.6（下線） | 18.7±0.8 |
| Online OPD: One random turn | 57.7±0.3（下線） | 47.1±0.2 | 20.3±0.5（下線） |
| Vanilla prefix replay | 53.7±1.1 | 45.9±1.3 | 17.1±0.8 |
| ReOPD（position decay） | 53.9±0.2 | 45.5±0.9 | 18.3±1.0 |
| **CARE-OPD（ours）** | **59.5±0.3** | **49.6±0.5** | **23.0±0.5** |

(p.7, Table 1; OCR と PDF 原本のページ画像・pdftotext の 3 者で数値一致を確認)

本文の主張 (p.7, p.8):

- CARE-OPD は 3 設定すべてで online OPD と既存の prefix replay 手法を上回る。環境から切り離した replay が、新しい online 軌跡での学習を上回りうることを示す。
- 2 つの online 変種（全ターン vs 1 ランダムターン）の差は 3 設定で 1.4・0.1・1.6 点にすぎず、一貫した勝者はいない。Qwen3.5 の SWE-bench Verified では軌跡が平均 84.9 ターンあるのに、1 ランダムターンの OPD の方が 1.4 点高い。長い軌跡で student の誤りが積み重なった後の目標が信頼しにくくなり、全軌跡蒸留の価値を下げている可能性がある。
- vanilla prefix replay は 1 ターン online OPD に 4.0・1.2・3.2 点劣る。1 ターン監督そのものではなく、固定の teacher 生成 prefix と環境実行の欠如が原因だと論文は解釈する。replay は現行 student の判断が誘発する後半の履歴に届かない。
- ReOPD の vanilla prefix replay に対する差は +0.2・−0.4・+1.2 点で限定的。単調な減衰は「有用な監督が軌跡の先頭に集中する」と仮定するが、長期エージェントは後半のターンにも重要な診断・修正・検証を行うため、固定の減衰は有用な例を抑えうる。
- 結論として、「監督が多いほど良い」わけではない。全軌跡 OPD は 1 ターン OPD を確実には上回らず、位置減衰は一様 replay を確実には上回らない。

補足（筆者計算、論文本文には無い）: teacher と初期 student の差は Qwen3.5 SWE で 67.2 − 53.2 = 14.0 点、BrowseComp-Plus で 57.8 − 42.5 = 15.3 点、Qwen3 SWE で 43.0 − 10.8 = 32.2 点。CARE-OPD の改善（59.5 − 53.2 = 6.3 点、49.6 − 42.5 = 7.1 点、23.0 − 10.8 = 12.2 点）が、それぞれ teacher との差の約 45%・46%・38% にあたる（SWE と Deep Research の Qwen3.5 は teacher に届いていない）。

**Table 2**: SWE の end-to-end 学習効率と task success（%）。括弧内は 1 ターン蒸留の同期 online OPD に対する比。太字は最良、下線は次点（原本の体裁）。

| 手法 | E2E time (h) ↓ | Env. actions (k) ↓ | Task success ↑ |
|---|---|---|---|
| Sync OPD, one turn | 7.5±0.5（1.0×） | 309.9±5.4（1.0×） | 57.7±0.3（下線） |
| Async OPD, one turn | 5.5±0.1（0.7×） | 308.1±3.4（1.0×） | 57.1±0.4 |
| Async OPD, all turns | 5.8±0.1（0.8×） | 314.8±8.9（1.0×） | 56.5±1.4 |
| Vanilla prefix replay | **2.9±0.2（0.4×）** | **169.5±0.9（0.5×）** | 53.7±1.1 |
| CARE-OPD | 3.0±0.1（0.4×、下線） | 171.2±3.3（0.6×、下線） | **59.5±0.3** |

(p.8, Table 2; 3 者照合済み。太字・下線の位置は原本のページ画像で確認)

本文の主張 (p.8):

- 比較は同一の GPU・環境ワーカー・バッチサイズで行う。E2E 時間は、最終 student を得るまでの全段階（CARE-OPD では軌跡収集・hindsight 配分・replay 学習）を含む。環境アクション数は失敗した収集試行も含む全試行を数える。
- 非同期の 1 ターン OPD は同期の 1 ターン OPD に対し E2E 時間を 27% 短縮し、task success は同程度（57.1% vs 57.7%）。ただし環境アクション数はほぼ同じ（308.1k vs 309.9k）で、環境ロールアウトの遅延の尾は残る。
- vanilla prefix replay と CARE-OPD は、環境相互作用を学習から切り離すことで、同期 1 ターン OPD に対し E2E 時間を 61% と 60%、非同期 1 ターン OPD に対し 47% と 45% 短縮する。両 replay 手法は、収集した 1 軌跡が繰り返し prefix 更新を支えるため、どちらの online ベースラインよりも環境アクションを約 45% 少なく実行する。
- CARE-OPD は 3.0 時間・171.2k アクションで、vanilla prefix replay より 0.1 時間・1.7k アクション多いだけで、task success を 5.8 点高める。証拠に適応する構成要素の追加コストは小さい。
- 論文の要約では、非同期 online OPD に対して E2E 時間 45% 減・環境アクション 44% 減とされる (p.1)。筆者の再計算: 1 − 3.0/5.5 ≈ 45%、171.2/308.1 ≈ 0.56（約 44% 減）で一致する。p.2 の導入部は同じ結果を「環境相互作用は完全 online OPD の 56%」と述べている (p.2)。

**Fig. 1 右パネル（Qwen3.5 系、読み取り値）** (p.3, Fig. 1): 図中の数値ラベルを原本から読み取った。

| 指標 | Async OPD | Prefix Replay（vanilla） | CARE-OPD |
|---|---|---|---|
| SWE-bench Verified（%） | 57.1±0.4 | 53.7±1.1 | 59.5±0.3 |
| E2E time（h） | 5.5 | 2.9 | 3.0 |
| Environment actions（k） | 308.1 | 169.5 | 171.2 |

収集軌跡の平均ターン数（下段パネル、p.3, Fig. 1）: SWE 72.2、DeepResearch 20.3。これは K_max の設定（SWE 72、Deep Research 20、p.15）の根拠と一致する。なお本文 p.7 は「Qwen3.5 の SWE-bench Verified で軌跡が平均 84.9 ターン」と述べており、72.2 とは別の数値である。論文はこの違いの理由を説明していない（推測: 前者は online OPD の学習軌跡、後者は teacher・student-seeded を混ぜた収集軌跡の平均）。

### Ablation・分析

**4.4 履歴被覆と応答受理の相互作用**

- 切り替わり点付近の teacher 不確実性（Fig. 2、p.8、p.9）。student roll-in を含む収集軌跡で、student から teacher に切り替わった直後の応答について、式(5)の平均最大トークン確率 P_T と、トークン平均の teacher エントロピー H_T = −(1/L) Σ_j Σ_v p_j^T(v) log p_j^T(v) を測る。

| 指標 | 切り替え後の序盤 1〜3 ターン | 4 ターン以降 | 差 |
|---|---|---|---|
| 平均 P_T（%） | 90.6（図中の誤差棒ラベル 5.0） | 92.7（同 4.3） | 序盤が 2.1 点低い |
| 平均 H_T（mnat） | 244.2（同 152.8） | 204.8（同 128.1） | 序盤が 39.4 mnat 高い |

(p.8, Fig. 2; 値と誤差棒ラベルは原本のページ画像から読み取り。誤差棒が SD かどうかは図の説明に記載が無く確認できなかった。本文の差 2.1 点・39.4 mnat は 92.7 − 90.6、244.2 − 204.8 と一致)

  - 低信頼度（P_T < 90%）と高エントロピー（H_T > 400 mnat）の割合は、序盤の 3 ターンで 35.1% と 16.5%、切り替え後の全ターンでは 26.2% と 9.3% (p.9)。この局所的なずれが、応答単位の信頼度制御の動機になっている。
- Table 3（p.9）: teacher のみ／student-seeded の履歴プールと、信頼度ゲートの有無による 2×2 比較。SWE-bench Verified の task success（%）。student-seeded は既定の α = 0.1。

| 履歴プール | 信頼度ゲートなし | 信頼度ゲートあり |
|---|---|---|
| Teacher-only | 53.7±1.1 | 54.5±0.8 |
| Student-seeded | 55.1±0.5 | 57.1±1.5 |

(p.9, Table 3)

  - student roll-in とゲートの併用は 57.1 点で、ベースライン（53.7）に対して 3.4 点の改善。単独の改善の和は 2.2 点（student-seeded のみ +1.4、ゲートのみ +0.8）で、併用の効果はそれを 1.2 点上回り、正の交互作用がある。ゲートは拡張した履歴の上でより有用であり、student roll-in 後に teacher の不確実性が高まるという観測と整合する。

**4.5 Hindsight replay allocation の ablation**

- Table 4（p.9）: replay 配分規則の統制比較（SWE-bench Verified）。両モデルベースの選択器は、軌跡あたり同じ 40% の予算を使う。

| 配分規則 | 保持ターン | Task success（%） |
|---|---|---|
| Uniform replay | 100% | 53.7±1.1 |
| Random subset | 40% | 53.7±0.4 |
| Best position decay（ReOPD） | weighted | 53.9±0.2 |
| Separate critic | 40% | 57.6±2.0 |
| Teacher hindsight | 40% | 57.3±0.8 |

(p.9, Table 4)

  - Uniform replay は適格ターンすべてを使う。Random subset は内容を見ずに各軌跡のターンの 40% を保持する。Best position decay は付録 E の掃引で最良の ReOPD 設定（κ = 0.9）。Separate critic は、より強い critic モデル Qwen3.5-122B-A10B を hindsight 配分に使う。本手法の judge は rollout teacher に選択クエリを 1 つ追記して軌跡 KV キャッシュを再利用する。
  - Teacher hindsight は uniform replay を 3.6 点、同予算の random subset を 3.6 点上回る。Random subset は uniform replay と同等（53.7 対 53.7）なので、ターン数を減らすだけでは性能は上がらない。Best position decay は uniform を 0.2 点上回るだけで、本配分には 3.4 点届かない。利得は軌跡の根拠による選択から来ており、早いターンを単調に優先しても、長い軌跡では僅かな改善にとどまる。
  - Fig. 3（p.10、第 1〜100 ターンの正規化 replay 質量）: step-decay は最初の数ターンに質量の大半を割り当てる。hindsight 配分は最初の数十ターンに広げ、長い裾を残す。その後半のターンには、後続の実行結果に裏付けられた修正・回復行動・検証が含まれる。ターンの価値は固定の深さではなく、軌跡で起きたことに依存する。図は曲線のみで、値の転記はしない。
  - rollout teacher を使う選択器は、別の強い critic にほぼ並ぶ。Separate critic は 57.6% で本手法の 57.3% を 0.3 点上回るだけ。追加の全軌跡 prefill を避けつつほぼ同等の効果を得る。

**付録のハイパーパラメータ感度**

- 位置減衰 κ（付録 E、p.14、Table 7）: ReOPD の配分は式(8) q_alloc(t|τ) = κ^t / Σ_{j∈E_τ} κ^j（t ∈ E_τ、絶対ターン添字に適用）。掃引は同じ収集予算・試行更新予算で行う。κ = 1.0 は一様 replay（vanilla prefix replay）と一致する。

| κ | 0.5 | 0.7 | 0.9 | 1.0 |
|---|---|---|---|---|
| Success（%） | 52.9±1.3 | 53.9±0.4 | 53.9±0.2 | 53.7±1.1 |

(p.14, Table 7)

  - κ ∈ {0.7, 0.9, 1.0} の平均は 0.2 点の幅に収まる。κ = 0.5 は 52.9% で、最良の位置減衰設定より 1.0 点低い。κ = 0.5 では replay 重みがターンごとに半減し、10 ターン後の prefix は先の prefix の 0.5^10 ≈ 0.1% の重みしか受けない。軌跡の先頭に replay が集中し、後半のターンへの学習質量が残らないことが低下の一因と考えられる。
- 主要ハイパラ（付録 F、p.14、p.15、Table 8）: α・γ・r を 1 つずつ変えて他は固定する。選択設定は α = 0.1、γ = 0.1、r = 0.4。K_max は未調整で、収集時の平均軌跡長に設定（Qwen3.5 で SWE 72、Deep Research 20）。太字が最終手法の設定。

| ハイパーパラメータ | 掃引設定 | Task success（%） |
|---|---|---|
| Student-seeded fraction α | **0.1** | **59.5±0.3** |
| | 0.3 | 59.1±0.3 |
| | 0.5 | 58.8±1.3 |
| Rejection fraction γ | **0.1** | **59.5±0.3** |
| | 0.3 | 58.9±0.7 |
| | 0.5 | 57.7±0.6 |
| Hindsight fraction r | 0.2 | 57.5±0.5 |
| | **0.4** | **59.5±0.3** |
| | 0.6 | 59.3±0.9 |
| | 0.8 | 58.7±0.9 |

(p.15, Table 8; 太字は原本の体裁に従い、最終設定の行を示す)

  - α: 59.5・59.1・58.8% で、区間内の幅は 0.7 点と安定。α = 0.1 は最高の task success で、student roll-in を収集軌跡の 10% だけに要する。
  - γ: γ を上げると task success は大きく低下する。ゲートがミニバッチ内で確信度の下位を除くため、γ を上げるほど候補更新が多く捨てられる。利益の大半は、信頼できない可能性のある少数の更新を除くことから来ており、強い棄却は有用な監督まで除く。
  - r: r = 0.2 は 57.5%、r = 0.4 と 0.6 は 59.5% と 59.3%、r = 0.8 は 58.7% と僅かに低下する。r = 0.2 では judge の選択数が少なく、扱う軌跡状態が狭くなる。選択割合が小さいと選択ターンが軌跡の先頭付近に集中し、後半の修正・回復行動・検証が落ちるという観察も記されている。中程度の選択予算が適している。

### 制約・限界・失敗ケース

論文自身が認めている限界 (p.10):

- student-seeded 収集は凍結した初期 student と有限の roll-in を使うが、学習中に student は変わる。そのため replay プールが時間とともに代表性を失う可能性がある。プールを定期的に更新すれば不整合は減らせるが、追加の環境コストがかかる。
- replay した応答は実行されないため、その妥当性と環境への影響は観測されないままである。
- teacher の確信度は分布上の確信であって、応答の正しさではない。今後の課題として、不確実な応答を選択的に実行する、または実行を考慮した正しさの推定器を作る、が挙げられている。

その他、論文中から読み取れる適用範囲の制約:

- Qwen3 系の Deep Research は、候補 teacher（Qwen3-Coder-30B-A3B-Instruct）の BrowseComp-Plus 精度が 17.3% で、初期 student（Qwen3-8B）の 12.7% を 4.6 点しか上回らないため、実験から除外した (p.14, Table 6)。したがって本手法は teacher と student の差が小さい設定では検証されていない。
- Qwen3 系ではツール呼び出し形式の不一致のため、直接 OPD が効かず、まず SFT によるコールドスタート（付録 C）が必要だった (p.7, p.13)。
- 評価は 2 タスク（SWE・Deep Research）、モデルは Qwen3.5 と Qwen3 の 2 系列に限られ、teacher はいずれも同系列の大きいモデル。他系列や外部 API の teacher での検証は本文に無い。
- 非同期 OPD の staleness 上限は 4 更新で、4 以下は最終性能への影響が小さく、それより大きいと性能が下がったと付録に記載がある (p.13)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| SWE-bench Verified（CARE-OPD） | 59.5±0.3% | Qwen3.5-9B student・27B teacher | (p.7, Table 1) |
| SWE-bench Verified（teacher / 初期 student） | 67.2% / 53.2% | Qwen3.5 系 | (p.7, Table 1) |
| BrowseComp-Plus（CARE-OPD） | 49.6±0.5% | Qwen3.5 系（teacher 57.8、初期 student 42.5） | (p.7, Table 1) |
| SWE-bench Verified（CARE-OPD） | 23.0±0.5% | Qwen3-8B student・Qwen3-Coder-30B-A3B teacher（teacher 43.0、初期 student 10.8） | (p.7, Table 1) |
| E2E 学習時間 | 3.0±0.1 h（同期 1 ターン OPD 7.5±0.5 h、非同期 5.5±0.1 h） | SWE・同一ハード | (p.8, Table 2) |
| 環境アクション数 | 171.2±3.3k（非同期 1 ターン 308.1±3.4k） | SWE | (p.8, Table 2) |
| E2E 時間削減 | 非同期 OPD 比 45%、同期 1 ターン OPD 比 60% | SWE | (p.8, Table 2) |
| 環境アクション削減 | 非同期 OPD 比 44%（約 45%） | SWE | (p.1, p.8, Table 2) |
| 配分規則の効果 | Teacher hindsight 57.3±0.8% vs Uniform 53.7±1.1% | SWE・40% 予算 | (p.9, Table 4) |
| 信頼度ゲートと student roll-in の併用 | 57.1±1.5%（ベースライン 53.7 から +3.4、交互作用 +1.2） | SWE・α = 0.1 | (p.9, Table 3) |
| 切り替え後 3 ターンの teacher 低信頼割合（P_T < 90%） | 35.1%（全 post-switch ターンは 26.2%） | student roll-in 軌跡 | (p.9) |
| 切り替え後 3 ターンの高エントロピー割合（H_T > 400 mnat） | 16.5%（全 post-switch ターンは 9.3%） | 同上 | (p.9) |
| 収集軌跡の平均ターン数 | SWE 72.2、Deep Research 20.3 | Qwen3.5 系 | (p.3, Fig. 1) |
| Deep Research の学習タスク | 75,372 クエリ → フィルタ後 16,855 タスク | 5 つの公開ソース | (p.13, 付録 A) |

## 未収録数値と理由

- 本文中の参考文献番号 [16]・[18]・[28]（p.2, p.3, p.5）と節番号 4.1・4.2（p.6, p.7）。研究内容ではない書誌・見出しの番号のため収録しない（[18] の ReOPD と [28] の SAGE-OPD は本文中で名称により扱った）。
- 参考文献の arXiv 番号・年・ページ番号（p.11, p.12）。研究内容ではない書誌情報のため収録しない。
- 著者所属の上付き数字（p.1）と脚注番号。研究内容ではない。
- 式(1)〜(8) 中の添字・定数とアルゴリズム 1 の行番号。記法であり、実験値ではない。
- Fig. 3（p.10）の曲線上の値。図中に値のラベルが無く、本文が定性的な形状だけを説明しているため転記しない。
- 「56% as many environment interactions」（p.2）は Table 2 の比（171.2/308.1 ≈ 0.56）と同じ内容で、Table 2 の項に筆者再計算として収録済み（本文冒頭の記述としては p.2 で「学習時間 45% 減、環境相互作用は fully online OPD の 56%」）。

## What it changes in the wiki

- [[wiki/concepts/on-policy-distillation]]: 長期エージェント向けの「prefix replay」系統（ReOPD と本論文）を追記する。完全 online・非同期 online・prefix replay の 3 方式のコスト構造（環境アクション数と E2E 時間）と、本論文の数値（非同期 online OPD 比で E2E 時間 45% 減・環境アクション 44% 減）を比較表に加えられる。
- 「全ターン蒸留が 1 ターン蒸留を確実には上回らない」（差 1.4・0.1・1.6 点）という観察は、OPD のターン／トークン選択に関する既存の議論に加わる。
- teacher の確信度ゲート（平均最大トークン確率の分位点による下位棄却）と、student roll-in 後の teacher 不確実性の上昇（P_T で 2.1 点低下、H_T で 39.4 mnat 上昇）は、「teacher の信頼性」の論点（[[wiki/threads/opd-gain-distillation-or-self-improvement]]）に新しい根拠として使える。
- Qwen3.5-9B student・27B teacher の組合せと Qwen3.5-122B-A10B を critic に使う設定は、[[wiki/entities/qwen3-5]] の利用例として追記できる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/multi-turn-on-policy-distillation-with-prefix-replay]]（ReOPD。本論文の主要な比較対象で、位置減衰の配分を持つ同時期研究。arXiv 2607.04763）
- [[wiki/concepts/on-policy-distillation]]
- [[wiki/concepts/knowledge-distillation]]
- [[wiki/concepts/kl-divergence]]（reverse KL による蒸留損失）
- [[wiki/concepts/experience-replay]]
- [[wiki/concepts/asynchronous-reinforcement-learning]]（非同期 online OPD と staleness）
- [[wiki/concepts/llm-agent]]
- [[wiki/concepts/supervised-fine-tuning]]（SFT ベースラインとコールドスタート）
- [[wiki/entities/qwen3-5]]
- [[wiki/threads/opd-gain-distillation-or-self-improvement]]

> Full text: [[raw/papers/Collect_for_Coverage_Replay_with_Evidence_Adaptive_and_Efficient_On_Policy_Distillation_for_Long_Horizon_Agents]]
