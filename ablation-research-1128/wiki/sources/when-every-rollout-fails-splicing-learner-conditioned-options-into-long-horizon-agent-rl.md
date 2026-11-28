---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/When_Every_Rollout_Fails_Splicing_Learner_Conditioned_Options_into_Long_Horizon_Agent_RL.pdf
sidecar: raw/papers/When_Every_Rollout_Fails_Splicing_Learner_Conditioned_Options_into_Long_Horizon_Agent_RL.md
tags: [paper, reinforcement-learning, grpo, agentic-rl, all-fail-groups, swe-agent, deep-research]
confidence: high
---

# When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL

## Citation

- **タイトル**: When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL
- **著者**: Haowen Hou (Shanghai Jiao Tong University / Shanghai Innovation Institute / JD.com), Yicheng Liu, Zhen Huang, Jiaqi Wang et al.（Hou・Liu は共同筆頭、Wang が責任著者）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue の記載は本文に確認できなかった）
- **arXiv**: 2611.34777
- **URL**: https://arxiv.org/abs/2611.34777
- **OCR・直読の記録**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]・レイアウトモード）で取得。p.8 は図ページかつ小数値の取りこぼしがあったため、PDF 画像と pdftotext を突き合わせ、Fig. 2(b,c) の各点の数値（25.7%/93.5k/13.5h など）を補正して転記した。それ以外のページは OCR の表をそのまま使用。

## Summary

GRPO など group-relative な RLVR は、長期エージェントタスクで group 内の全軌跡が報酬 0 になる「all-fail group」で報酬ベースの勾配を失う (p.1)。強いモデルの完全解を与える既存手法は、推論コストが高く、長い off-policy 履歴を学習者に見せてしまう (p.1)。SPLICE は、all-fail group の失敗軌跡 1 本について proposal model に splice point を選ばせ、そこから短い option を K 本生成させ、各 option の価値を現行方策の M 回の継続で推定し、正の価値の option を return-weighted な局所ターゲットにして現行方策を fit する (p.1, p.4)。Qwen3-8B-CS と Qwen3.5-9B の 2 系統 × SWE-bench Verified / BrowseComp-Plus の 4 設定すべてで GRPO を 2.8〜9.8 ポイント上回り (p.1)、Qwen3-8B-CS の SWE では 25.7%（RL 15.9%・ReLIFT 19.7%・SFT+RL 24.4%）(p.7, Table 1)。初期失敗 SWE タスクの graduation rate は RL の 8.1% から 18.9% へ (p.7, Table 2)。proposal-model のターン数は ReLIFT の 113.4k に対し 93.5k (p.7, Table 2)。

## Key claims

### 何が新しいか（核心）

- all-fail group からの回復を「learner-conditioned option splicing」として定式化した。proposal model の高コストな計算は、オンラインで選んだ splice point の短い option にだけ使う (p.2)。
- 各 option の価値を proposal model ではなく現行方策 π_old の継続で評価する（learner-conditioned value）。option が proposal model には有用でも π_old には無効、という不一致を避ける (p.4)。
- 教師信号は option のトークンのみ（bounded option segment）に限り、継続部分には教師あり損失をかけない。これにより完全軌跡の模倣に比べて off-policy 露出を抑える (p.2, p.4)。
- 比較対象の位置づけ: ReLIFT [16] は all-fail タスクで proposal model に完全軌跡を 1 本出させ、成功時のみバッファに入れる。Concurrent work の RSTG [9] は teacher と student のトークン空間が揃っている必要がある。SPLICE は短い option をオンラインで問い合わせる点が異なる (p.3, p.6)。

### 手法

**問題設定 (p.3)**: 履歴 h_t=(x,o_1,a_1,…,o_t) の下で a_t ~ π_θ(·|h_t) をサンプルし、軌跡 τ の二値結果報酬を R(τ)∈{0,1} とする。GRPO は π_old から G 本の軌跡を取り、A_i=(R_i−mean)/(std+ε_A) を軌跡内の全 action token で共有する（式1）。損失はトークンレベルの重要度比 r と clip（ε_low, ε_high）を用いる（式2）。全軌跡が同じ報酬だと A_i=0 となり勾配が消える。all-success group は成功行動を含むが all-fail group は強化対象の成功軌跡を持たない。SPLICE は後者を対象にする。

**更新ルーティング（式3, p.3）**: group の報酬合計が 0<ΣR<G なら GRPO、ΣR=G なら SKIP、ΣR=0 なら SPLICE。

**4.1 option 構築と learner-conditioned 評価 (p.3-p.4, Fig. 1)**:

1. splice point の選択と分岐の復元: SPLICE 行きの group から失敗軌跡 τ^- を 1 本ランダムに選ぶ。proposal model は、タスク・全インタラクション履歴・終端の verifier フィードバックを見て、C ターンごとに記録した branchable point の中から b_{t*} を選ぶ。branchable point とは、エージェント-環境の対話を再開できるターン境界を指す。状態を持つ環境ではスナップショット復元、またはリセットして記録済み action prefix を再生する。stateless なツール環境では記録履歴を再利用して以降のリクエストを新規発行する。
2. option 提案: 選んだ分岐を再開し、proposal model が K 本の option ω_k を生成する。各 option は 1 ターン以上で、最大 H_b ターンに制限する。H_b は GRPO rollout バッチ B_b ごとに H_b = max(1, ⌈α/|B_b| · Σ_{τ∈B_b} T(τ)⌉) と適応的に決める（式4）。T(τ) は τ のエージェントターン数、α∈(0,1] は平均 rollout 長に対する option 長の比率。
3. learner-conditioned 評価: 各 option を同じ splice point から実行する。option の途中でタスクが完了した場合は verifier を即適用し、通れば Q̂_k=1、通らなければ 0。option 終了後もタスクが未完なら、π_old が M 本の独立な継続をタスク終了まで生成する。各 spliced trajectory τ_{k,j} は「splice point までの再構築済みプレフィックス + ω_k + j 番目の継続」で、失敗した suffix を bounded option と現行方策の継続で置き換える。Q̂_k = (1/M) Σ_j R(τ_{k,j})（式5）。
4. 選別: Q̂=0 の option は捨て、全て捨てられれば splice 更新をスキップする。残った集合を I={k: Q̂_k>0} とする (p.5)。

**4.2 return-weighted な局所教師 (p.5)**:

- 正規化: Q̃_k = (Q̂_k − mean_{l∈I}) / (std_{l∈I} + ε_Q)（式6）。価値モデルは不要。
- ターゲット分布: q*(ω_k|h_{t*}) = exp(Q̃_k)/Σ_{l∈I} exp(Q̃_l)（式7）。
- Proposition 1: 同じ retained 集合と同じ継続結果の下で、式7の重み付き期待 Q̂ は一様ターゲットのそれ以上（式8）。Q̂ が全て等しくなければ strict。これは target レベルの結果で、有限サンプルの方策更新後の真の return 改善を主張するものではない (p.5)。
- 局所更新: シーケンスレベルの KL 射影 L_proj = D_KL(q* ‖ P_θ)（式9）を、q* を固定して展開すると −Σ_k q*_k Σ_n log π_θ(y_{k,n}|c_{k,n}) + const（式10）。長い option ほど損失が大きくなるため、option ごとの平均トークン損失に直した長さ正規化サロゲート L_splice = Σ_k q*_k [−(1/N_k) Σ_n log π_θ(y_{k,n}|c_{k,n})]（式11）を最適化する。教師が掛かるのは retained option 内の proposal-model action token のみで、式11 は可変長 option に対する厳密な KL 射影ではない (p.5)。
- 学習スケジュール: GRPO 例と splice 例は別ミニバッチに分け、GRPO の各 rollout バッチについて、適格な splice 例を 1 つの splice ミニバッチに集約し、GRPO と splice を交互に学習する。proposal model と分岐復元は学習時のみ使う (p.5)。

#### Proposition 1 の証明の概略 (p.14)

m=|I|、u_k=1/m、d=std+ε_Q>0、Q̄ を平均として Q̃_k=(Q̂_k−Q̄)/d。KL 正則化目的 F(q)=Σ q_k Q̃_k − D_KL(q‖u) は strictly concave で、停留条件から q_k ∝ u_k exp(Q̃_k)、すなわち式7の [[wiki/concepts/softmax|softmax]] が唯一の最大化点となる。u は実行可能なので F(q*) ≥ F(u)、つまり Σ q*_k Q̃_k ≥ Σ u_k Q̃_k + D_KL(q*‖u)。アフィン関係 Q̂_k=Q̄+dQ̃_k は期待値の大小関係を保つので、非負の KL 項を落として式8を得る。Q̂ が全て等しくなければ q*≠u で KL>0 となり不等式は strict、全て等しければ q*=u で等号 (p.14)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| SWE 学習データ | SWE-Gym と R2E-Gym のサブセット（SWE-bench と重複するリポジトリは除外） | p.6 |
| SWE-Gym | 2,438 タスク（コンテナイメージが無い 31 タスクを除外）。実 PR 由来の Python リポジトリの issue 解決タスクで、実行環境と専門家検証済みテスト付き | p.14 |
| R2E-Gym | リポジトリ commit から back-translation とテスト収集/生成で手続き生成。SWE-bench と重複しないリポジトリの 4,578 タスクを使用 | p.14 |
| Deep Research 学習データ | 5 つの公開データ（OpenResearcher・OffSeeker の DeepForge・OpenSeeker・REDSearcher・Kyle Montgomery の SFT データ）から query と参照回答のみ抽出。NFKC 正規化・case folding・空白圧縮の上で全体を重複除去し 75,372 件。DeepSeek-V4-Flash が search/open/find と Serper で監査し、監査回答が参照と一致し検索結果が根拠を支持するものだけ採用 → 16,855 タスク | p.14 |
| 共通サブセット | SWE・Deep Research とも 3,200 タスクを固定サンプル（全手法で同量・同分布のデータ） | p.6 |
| 評価 | SWE-bench Verified の resolve rate。BrowseComp-Plus の回答正解率（retriever は Qwen3-Embedding-8B、judge は gpt-oss-20b） | p.6 |
| 方策モデル | Qwen3-8B 系（共通の cold-start チェックポイント Qwen3-8B-CS）と Qwen3.5-9B（公開チェックポイントから直接）。thinking は Qwen3-8B-CS で無効、Qwen3.5-9B で有効 | p.6 |
| proposal model | Qwen3.5-122B-A10B（両系統共通） | p.6 |
| スキャフォールド | SWE: OpenHands（既定のシステムプロンプトとツール）。Deep Research: Uni-Agent をカスタムし search / open / find の 3 ツール。全手法でターン上限 150、コンテキスト上限 128k トークン | p.6 |
| SPLICE 設定 | K=3, M=3, α=0.3, C=4。SWE はコンテナスナップショット復元、Deep Research は対話履歴のみ保存 | p.6 |
| 計算資源 | 4 ノード、各ノード 8 基の [[wiki/entities/nvidia|NVIDIA]] H200。RL は 4 ノード全部が student（trainer と rollout actor を同一 GPU に同居）。SPLICE と ReLIFT は 3 ノードが student、残り 1 ノードが proposal model | p.15 |
| 学習ハイパラ | 非同期学習で最大 rollout staleness=2、rollout バッチは 32 groups × G=8 軌跡、actor 学習率 2×10^-6。SFT ベースラインは 3 epoch・学習率 1×10^-5 | p.15 |
| 報告方法 | 3 run の平均 ± 標本標準偏差（SD）。各 run の最終チェックポイントを評価 | p.6 |
| Qwen3.5-9B の SWE rollout | 平均 83.7 エージェントターン（動機の例示） | p.2 |

**比較手法 (p.6)**: すべて同一の初期方策から出発し、共通の 3,200 タスクを使う。計算量ではなく利用可能なタスクデータを揃えるプロトコルで、計算は 5.4 節で別途比較する。
- SFT: proposal model が共通サブセットの全タスクで完全軌跡を 1 本ずつ生成し、rejection sampling で成功軌跡のみを SFT に使う。
- RL: 初期方策に GRPO を直接適用。
- SFT+RL: SFT チェックポイントから、SPLICE と同じ RL ステップ数だけ GRPO。
- ReLIFT [16]: オンライン版に適応。all-fail group のタスクごとに proposal model の完全軌跡を 1 本要求し、検証で成功した場合のみバッファに追加。元手法に従い、バッファが 64 件以上で [[wiki/concepts/fine-tuning|fine-tuning]] ステップを発動。

**Cold-start (p.15)**: Qwen3-8B にのみ適用。スキャフォールドとツール呼び出し形式への適応が目的。SWE 500 タスク + Deep Research 500 タスクを Appendix B のプールからサンプルし、Qwen3.5-122B-A10B が候補軌跡を生成、verifier を通ったものを rejection sampling で残す。SWE と Deep Research を混合して公開 Qwen3-8B を fine-tune し Qwen3-8B-CS を得る。

**難易度分割 (p.15)**: 学習前に 3,200 タスクを固定分割。Qwen3-8B-CS と Qwen3-Coder-30B-A3B-Instruct を各タスク 1 回実行して検証結果でラベル付けする。Qwen3-8B-CS が成功すれば Easy（Coder 側の結果は問わない）。残りのうち Coder が解けたものが Medium、両方失敗が Hard。ラベル付けの成功率は Qwen3-8B-CS が 10.7%、Qwen3-Coder-30B-A3B-Instruct が 43.6%、両モデルで解けたタスクは 308 件。結果は Easy 342・Medium 1,087・Hard 1,771 (p.15)。

### 主結果

**SWE-bench Verified と BrowseComp-Plus の主結果（値は %、平均±SD、3 run）**

| 手法 | Qwen3-8B-CS / SWE-bench Verified | Qwen3-8B-CS / BrowseComp-Plus | Qwen3.5-9B / SWE-bench Verified | Qwen3.5-9B / BrowseComp-Plus |
|---|---|---|---|---|
| Initial policy | 11.2 | 16.4 | 53.2 | 42.5 |
| SFT | 21.5±1.4 | 24.2±0.7 | 57.9±0.8 | 48.2±0.9 |
| RL | 15.9±0.7 | 20.2±0.9 | 58.4±0.4 | 46.2±0.4 |
| SFT+RL | 24.4±1.1 | 26.7±0.4 | 59.9±1.7 | 49.4±0.9 |
| ReLIFT | 19.7±0.6 | 23.5±0.6 | 59.1±1.0 | 47.6±1.9 |
| SPLICE | 25.7±0.8 | 29.3±0.7 | 61.2±1.0 | 50.7±0.3 |

（p.7, Table 1。太字の有無は OCR からは判別できなかったが、SPLICE が 4 設定すべての最高値）

本文の読み (p.6-p.7):
- RL は初期方策に対し 4 設定すべてで改善するが、その幅は 3.7〜5.2 ポイントにとどまる (p.6)。再計算: 4.7（Qwen3-8B-CS SWE）、3.8（同 BCP）、5.2（Qwen3.5-9B SWE）、3.7（同 BCP）。
- SFT+RL は直接 RL を 1.5〜8.5 ポイント上回り、SFT 初期値に対する RL 段階の上乗せは 1.2〜2.9 ポイント (p.6)。
- ReLIFT は直接 RL を 0.7〜3.8 ポイント上回る (p.6)。
- SPLICE は ReLIFT をさらに 2.1〜6.0 ポイント上回り、高計算の SFT+RL を 1.3〜2.6 ポイント上回って 4 設定すべてで最高 (p.6-p.7)。
- GRPO（RL）に対する SPLICE の改善は 2.8〜9.8 ポイント (p.1)。再計算: 9.8 / 9.1 / 2.8 / 4.5。

**タスク回復と proposal-model コスト（SWE 学習タスク、%）**

| 手法 | Proposal hit | Graduation | π_ρ Turns (k) |
|---|---|---|---|
| RL | N/A | 8.1±1.1 | 0.0±0.0 |
| ReLIFT | 55.1±2.1 | 15.9±1.0 | 113.4±5.9 |
| SPLICE | 30.7±0.5 | 18.9±0.3 | 93.5±2.6 |

（p.7, Table 2）

定義 (p.7): proposal hit rate は SWE 学習タスクに対する proposal の試行のうち、検証済み成功軌跡を 1 本以上得られた割合。graduation rate は初期に失敗した SWE 学習タスクのうち、学習後の方策が解けた割合（各タスク 1 rollout で成功なら卒業）。SPLICE の hit は ReLIFT より 24.4 ポイント低いが、proposal-model ターンは 17.5% 少なく、graduation は ReLIFT に +3.0、RL に +10.8 ポイント (p.7)。

**難易度別の resolve rate（SWE 学習セット、%）**

| 手法 | Easy (n=342) | Medium (n=1,087) | Hard (n=1,771) |
|---|---|---|---|
| Initial | 99.4 | 0.5 | 0.2 |
| RL | 99.3±0.2 | 10.9±1.0 | 6.4±1.6 |
| SPLICE | 99.3±0.2 | 24.8±1.0 | 15.4±0.4 |

（p.7, Table 3。難易度ラベル付けと Table 3 の評価は独立な rollout を使う）

Medium で SPLICE は +24.3 ポイントで、RL の上昇幅を 13.9 ポイント上回る。Hard では SPLICE が +15.2、RL が +6.2 ポイント (p.7-p.8)。Easy はほぼ飽和 (p.7)。

**学習ダイナミクスとコスト（Fig. 2, p.8。PDF 原本で数値を確認）**

| 手法 | Resolve rate (%) | proposal-model rollout turns | 総 wall-clock 時間 |
|---|---|---|---|
| SPLICE | 25.7 | 93.5k | 13.5 h |
| ReLIFT | 19.7 | 113.4k | 13.9 h |
| SFT | 21.5 | 138.4k（図中で "fixed" 表記） | 15.8 h |
| RL | 15.9 | 0（proposal model 不使用） | 11.9 h |

（p.8, Fig. 2(b,c)。RL の wall-clock 11.9 h は PDF の図中ラベルから読み取り）

Fig. 2(a)（10 RL ステップごとの resolve rate、平均±1 SD、3 seed、横軸は 0〜100 ステップ）の読み (p.8): RL は早く上がるが後で低い水準で変動する。ReLIFT はより長い期間で改善する。SPLICE は初期に優位性がなく、後半で両ベースラインを上回る。曲線上の個別の値は本文にない。SPLICE が proposal-model の計算と wall-clock の両方で ReLIFT・SFT より少なく、最高の resolve rate を達成する (p.8)。SFT は全タスクに完全軌跡が必要で proposal コストと実行時間が最大、RL は proposal model を使わず最速 (p.8)。ReLIFT と SPLICE は RL バッチと教師あり更新を staleness=2 で非同期生成し、同期学習と同程度の resolve rate を観測 (p.8)。

### Ablation・分析

**Table 4: 機構アブレーション（太字が既定設定。resolve は SWE-bench Verified、Graduation / Hit は学習セット指標、%）(p.9)**

*Continuation evaluation and option weighting*

| 設定 | Resolve | Graduation |
|---|---|---|
| SPLICE | 25.7±0.8 | 18.9±0.3 |
| Single option | 21.2±0.4 | 12.3±1.1 |
| Hard top-Q̂ | 24.3±0.6 | 17.7±0.2 |
| Uniform positive | 23.7±0.2 | 17.1±1.1 |

*Continuation policy and supervision scope*

| Policy | Scope | Resolve | Graduation | π_ρ Turns (k) |
|---|---|---|---|---|
| Current | Option | 25.7±0.8 | 18.9±0.3 | 93.5±2.6 |
| Proposal | Option | 26.2±1.6 | 19.4±1.3 | 372.5±12.0 |
| Proposal | Suffix | 22.3±1.5 | 15.4±1.4 | 365.9±18.3 |

*Adaptive option horizon*

| α | Resolve | Hit | Graduation | π_ρ Turns (k) |
|---|---|---|---|---|
| 0.1 | 18.2±1.1 | 11.3±1.6 | 10.7±1.9 | 33.7±0.9 |
| 0.3 | 25.7±0.8 | 30.7±0.5 | 18.9±0.3 | 93.5±2.6 |
| 0.5 | 24.3±1.3 | 33.0±0.7 | 17.1±1.1 | 157.0±6.9 |

（p.9, Table 4。Hit・Graduation の列は p.7 の定義に従う。OCR では各ブロックの太字位置は識別できず、既定設定行は SPLICE / Current-Option / α=0.3 に対応）

**ターゲット構築 (p.8-p.9)**: Single option（検証なしで生成した 1 option を直接教師にする）に対し SPLICE は Resolve +4.5、Graduation +6.6。Hard top-Q̂（K=M=3 の継続評価は保ち、最大の正の Q̂ の option に全質量を置く。同値ならランダムに 1 つ）に対し Resolve +1.4、Graduation +1.2（proposal・継続の予算は同一）。「最良に潰すより、検証済み代替案の soft な分布を残す」ことを支持。Uniform positive（同じ継続結果で Q̂>0 の option に等重み）に対し Resolve +2.0、Graduation +1.8 で、二値フィルタ以上に継続 return の相対差が情報を持つ。

**継続の方策と教師の範囲 (p.9)**: 現行方策の継続を proposal-model の継続に置き換え、option のみに教師を残すと、Resolve は 25.7→26.2、Graduation は 18.9→19.4 になるが、proposal-model rollout ターンは 93.5k→372.5k（4.0 倍）に増える。full-suffix 版は proposal 生成の成功継続の action token にも教師をかける。系列長の影響を揃えるため、各 branch 内でトークン損失を平均し、option 内の成功 branch を平均してから目標重みを掛けた。full-suffix は Resolve・Graduation の両方を下げ、proposal ターンは 365.9k。両者の proposal 計算量は同程度なので、成功 suffix まで教師を広げると悪化する。著者は、proposal 由来の履歴に沿った off-policy 露出と、長い軌跡での covariate shift の蓄積が原因かもしれないと推測している（検証はされていない）。

**適応 option 長 α (p.9)**: α を 0.1 に下げると proposal ターンは 93.5k→33.7k（64.0% 減）だが Hit・Resolve・Graduation が下がる。極端に短い option は、現行方策が完遂できる状態に届きにくいと解釈。α を 0.5 に上げると Hit は +2.3 ポイント、proposal ターンは 93.5k→157.0k（67.9% 増）だが Resolve と Graduation はわずかに低下する。長い teacher option は、proposal-free な方策としてより良い結果を生まない。

**Table 6: splice point 選択のアブレーション（Appendix F, %）(p.16)**

| splice point 選択 | Resolve | Graduation |
|---|---|---|
| Random | 24.4±0.4 | 17.8±2.3 |
| Highest entropy | 23.9±1.5 | 17.2±0.8 |
| Proposal model | 25.7±0.8 | 18.9±0.3 |

（p.16, Table 6）

3 規則とも失敗軌跡は group から一様に 1 本選び、C=4 ターンごとの branchable point に限る (p.15)。Random は適格点を一様に選ぶ。Highest entropy は記録された action の平均トークンエントロピー H_t=−(1/N_t) Σ_n Σ_v π_old(v|c_{t,n}) log π_old(v|c_{t,n}) が最大の点を選ぶ（トークン平均で action 長による順位付けを避け、同点は最も早いターンを選ぶ）(p.15)。Highest entropy は Random より Resolve −0.5、Graduation −0.6 ポイントで、局所的な方策の不確実性だけでは良い splice point を特定できない。Proposal model は Random より Resolve +1.3、Graduation +1.1、Highest entropy より +1.8 / +1.7 ポイント。失敗軌跡全体と終端フィードバックを条件づけることが、ランダムや局所エントロピーより有用な選択信号になる (p.16)。

**Cold-start の効果 (Table 5, p.15)**

| 初期チェックポイント | SWE-bench Verified (%) | BrowseComp-Plus (%) |
|---|---|---|
| Qwen3-8B（公開） | 8.6 | 12.7 |
| Qwen3-8B-CS | 11.2 | 16.4 |

（p.15, Table 5。Table 1 の Qwen3-8B 系はすべて Qwen3-8B-CS から開始）

**ケーススタディ（Fig. 3, SWE-Gym dask__dask-10506, p.9-p.10）**: 空配列を Zarr に書くときのゼロ除算エラーの課題。all-fail group の失敗軌跡 1 本は 471 件の既存回帰テストと 2 つの issue 固有テストのうち 1 つを通過し、test_load_store_chunk で失敗。エージェントは例外を再現し、共有の書き込みヘルパーを調べた後、Zarr の chunk サイズを 0 から 1 に変更した。報告例は直るがヘルパーを直接呼ぶと空ブロックを書こうとする。proposal model は完了 20 ターン後（最初の本番編集の前）を branchable point に選ぶ。3 option（ω1〜ω3）それぞれ現行方策が 3 本の継続を生成し、return は ω1: (0,0,0)、ω2: (1,0,0)、ω3: (1,1,1)。Q̂=(0, 1/3, 1) で、API だけの option は破棄、診断 option と guarded-write option が残る。式6-7 で重みは約 0.12 と 0.88。guarded helper 修復を優先しつつ、成功に繋がり得る診断的行動にも確率を残す (p.10)。検算: 残った 2 値の平均 2/3・母標準偏差 1/3 とすると Q̃=(−1, +1) で softmax は約 0.119 / 0.881 となり本文と整合する（標準偏差の定義は本文に明記がなく、この検算は推測）。

### 制約・限界・失敗ケース

- 各 option を複数の継続で評価するため、現行方策の rollout 計算が増える。非同期パイプラインでは wall-clock の増加は限定的だったが、実行コストが高い環境ではより大きくなり得る (p.10)。
- option 価値を 3 回の継続で推定するためサンプリング誤差がある。精度を上げるには継続数を増やすか、より強いモデルが要り、推定品質と推論コストのトレードオフがある (p.10)。
- Proposition 1 は target レベルの結果で、有限サンプルの方策更新後の真の return 改善を主張しない (p.5)。式11 は厳密な KL 射影ではない (p.5)。
- （以下 2 点は著者が限界として挙げたものではなく、本文記述からの補足）branchable point には環境の再開可能性（スナップショット復元か履歴再生）が前提となる (p.4)。なお proposal model と分岐復元は学習時のみ使い、推論時には不要である (p.5)。
- （補足）SPLICE は学習初期に優位性がなく、後半で追い抜く (p.8)。
- 本文の追加分析（難易度別・コスト・アブレーション）は SWE のみで、Deep Research は主結果のみ。また Qwen3-8B-CS を現行方策として分析する (p.6)。
- 評価は 3 run の SD のみで、有意差検定の記載はない（本文に確認できなかった）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| SWE-bench Verified | 25.7±0.8% | Qwen3-8B-CS・SPLICE（RL 15.9±0.7） | p.7, Table 1 |
| BrowseComp-Plus | 29.3±0.7% | Qwen3-8B-CS・SPLICE（RL 20.2±0.9） | p.7, Table 1 |
| SWE-bench Verified | 61.2±1.0% | Qwen3.5-9B・SPLICE（RL 58.4±0.4） | p.7, Table 1 |
| BrowseComp-Plus | 50.7±0.3% | Qwen3.5-9B・SPLICE（RL 46.2±0.4） | p.7, Table 1 |
| GRPO に対する改善幅 | 2.8〜9.8 ポイント | 4 設定 | p.1 |
| Graduation rate | 18.9±0.3% | SPLICE（RL 8.1±1.1・ReLIFT 15.9±1.0） | p.7, Table 2 |
| Proposal hit | 30.7±0.5% | SPLICE（ReLIFT 55.1±2.1） | p.7, Table 2 |
| π_ρ ターン数 | 93.5±2.6k | SPLICE（ReLIFT 113.4±5.9k、17.5% 減） | p.7, Table 2 |
| Medium 難易度 resolve | 24.8±1.0% | SPLICE（RL 10.9±1.0・Initial 0.5） | p.7, Table 3 |
| Hard 難易度 resolve | 15.4±0.4% | SPLICE（RL 6.4±1.6・Initial 0.2） | p.7, Table 3 |
| Wall-clock | 13.5 h | SPLICE（ReLIFT 13.9 h・SFT 15.8 h・RL 11.9 h） | p.8, Fig. 2(c) |
| Single option 比 | Resolve +4.5 / Graduation +6.6 | return-weighted vs 単一 option | p.9, Table 4 |
| 継続を proposal に | 4.0 倍の proposal ターン（372.5k） | Resolve 26.2 / Graduation 19.4 | p.9, Table 4 |
| α=0.1 | 33.7±0.9k ターン（64.0% 減）、Resolve 18.2±1.1 | 適応 option 長 | p.9, Table 4 |
| 初期モデル（公開 Qwen3-8B） | 8.6%（SWE）/ 12.7%（BCP） | cold-start 前 | p.15, Table 5 |

## 未収録数値と理由

- 本文中の引用番号 [19][28][29][33] など（p.2, p.3, p.14）と、参考文献 [1]〜[37] の年号・ページ番号・arXiv ID（p.11-p.13）: 研究内容の数値ではないため。
- 著者所属の上付き番号・脚注番号（p.1）、式番号、図番号（p.3-p.16）: 識別子であり結果ではないため。
- Fig. 1（p.4）の例示値（2/3, 0/3, 1/3 の継続価値など）: 手法の概念図の説明用で、本文のケーススタディ（Q̂=(0,1/3,1)）とは別の描画値。結果としては使わない。
- Fig. 2(a) 曲線上の個別の値（p.8）: 本文・図中ラベルに数値がなく、曲線の形のみ記載した。
- 検算用に自分で算出した値（0.119 / 0.881、再計算の 9.1 など）と arXiv ID・横軸範囲: 論文本文の数値ではない補助情報。
- 数式中の添字・定数（ε_A, ε_low, ε_high, ε_Q などの具体値は本文に記載なし）: 論文が値を示していないため記載できない。
- 証明中の係数・式番号（p.14）: 証明の概略で論旨を記載済みのため。

## What it changes in the wiki

- GRPO の zero-variance / all-fail group 問題への対処法として、「失敗軌跡の途中から短い option を splice し、現行方策の継続で価値推定する」類型を追加できる。完全解ガイダンス（ReLIFT 等）や prefix 条件付き RL との比較軸になる。
- 長期エージェント RL（SWE・Deep Research）における proposal-model コストと off-policy 露出のトレードオフの具体的な数値例（proposal ターン 93.5k vs 113.4k、option 長 α の効果）。
- アブレーションの知見: 継続を proposal 側で評価すると結果は僅かに良いがコストは 4.0 倍、成功 suffix まで教師をかけると悪化、エントロピーによる splice point 選択はランダムより悪い。
- 学習レシピ・利用モデル（Qwen3-8B・Qwen3.5-9B・proposal の Qwen3.5-122B-A10B・DeepSeek-V4-Flash による監査）の実例として、中華系モデル周辺の最新情報の参照元になる。
- 更新候補ページ: GRPO・RLVR・agentic RL・on-policy distillation・SWE-bench・BrowseComp-Plus・OpenHands 周辺の concepts / entities。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- 関連概念: [[wiki/concepts/grpo]]、[[wiki/concepts/zero-variance-groups-in-grpo]]、[[wiki/concepts/reinforcement-learning-verifiable-rewards]]、[[wiki/concepts/teacher-guided-rlvr]]、[[wiki/concepts/on-policy-distillation]]、[[wiki/concepts/asynchronous-reinforcement-learning]]、[[wiki/concepts/advantage-shaping-in-grpo]]
- 関連する用語（専用ページなし）: SWE-bench Verified、BrowseComp-Plus、OpenHands、ReLIFT

> Full text: [[raw/papers/When_Every_Rollout_Fails_Splicing_Learner_Conditioned_Options_into_Long_Horizon_Agent_RL]]
