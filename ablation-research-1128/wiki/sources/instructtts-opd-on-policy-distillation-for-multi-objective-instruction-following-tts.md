---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/InstructTTS_OPD_On_Policy_Distillation_for_Multi_Objective_Instruction_Following_TTS.pdf
sidecar: raw/papers/InstructTTS_OPD_On_Policy_Distillation_for_Multi_Objective_Instruction_Following_TTS.md
tags: [paper, tts, speech-generation, on-policy-distillation, reinforcement-learning, flow-matching, multi-objective, alignment]
confidence: high
---

# InstructTTS-OPD: On-Policy Distillation for Multi-Objective Instruction-Following TTS

## Citation

- **タイトル**: InstructTTS-OPD: On-Policy Distillation for Multi-Objective Instruction-Following TTS
- **著者**: Haitao Li et al.（Haitao Li, Tian Tan, Yuguang Yang, Guanrou Yang, Wenhao Guan, Chenglin Li, Shan Yang, Xie Chen）。所属は浙江大学・上海創新研究院（Shanghai Innovation Institute）・上海交通大学・厦門大学・Tencent Hunyuan（p.1）
- **発表**: 2026-11 / プレプリント（ページヘッダは「Preprint」。会議名は本文に記載なし）
- **arXiv**: 2611.33937
- **URL**: https://arxiv.org/abs/2611.33937（デモ: https://cucl-2.github.io/InstructTTS-OPD, p.1）
- **取得方式**: OCR は GLM-OCR（vLLM・レイアウトモード）。PDF 原本との照合で補正した箇所は次のとおり。p.7 Table 3 の最終 2 行（OCR ではセルが結合して「81.12.252.212.23」等になっていた）を原本画像と pdftotext で行ごとに復元。p.6 Table 1 の見出し崩れを補正。p.8 Table 4 と p.7 Table 3 の太字・下線位置は原本画像から取得。p.13 は OCR が空で、原本は参考文献 1 件（VoxInstruct）のみで研究内容なし。p.9・p.14・p.15 は pdftotext と OCR が一致。

## Summary

指示追従 TTS（Instruct-TTS）は「指示に従う（IF）」「正しく発音する（CER）」「自然に聞こえる（MOS）」の 3 目的を同時に満たす必要があり、単一スカラー報酬の GRPO では目的間のシーソー（一方を上げると他方が下がる）が起きる（p.1, p.2）。本論文は、3 つの単一目的教師（IF・WER・MOS）を GRPO で別々に学習し、生徒自身の rollout 上で速度場（[[wiki/concepts/flow-matching|flow-matching]] の 1 ステップ平均 μ）を教師に合わせる On-Policy Distillation（OPD）で融合する InstructTTS-OPD を提案する（p.4, p.5）。IF と WER は学習データのドメインで rollout を振り分け、MOS は全 rollout に補助項として足す。MOS 目標は IF と衝突するため、IF 方向と逆向きの成分だけを射影で除く「conflict-aware velocity fusion」を導入する（p.5）。

zh_DSD（1000 発話）で、スカラー報酬 GRPO は IF 77.0・CER 2.34・DNSMOS 3.25、InstructTTS-OPD は IF 81.1・CER 2.25・DNSMOS 3.28 となり 3 軸すべてで上回る（p.7, Table 3）。conflict-aware 融合を外すと IF は 79.4 に下がる（p.7, Table 3）。各軸の報酬設計（蒸留 Qwen-Omni の IF 代理報酬、方言抜きの WER データ、UTMOS でなく DNSMOS）も本論文の貢献に含まれる（p.2）。

## Key claims

### 何が新しいか（核心）

- **画像生成の Flow-OPD を音声へ移植**: On-Policy Distillation は元々 LLM で生徒が自分の rollout 上で教師に合わせる手法（Agarwal et al. 2024 ほか）で、画像生成では Flow-OPD・DiffusionOPD が flow-matching/拡散モデルの速度場を教師と合わせる形に拡張した（p.3）。本論文はこれを Instruct-TTS の 3 目的融合に適用する。著者は音声には画像にない事情があり、まず各軸の報酬の選び方から検討が要ると述べる（p.2）。
- **3 軸それぞれの報酬分析**（p.2, p.6, p.7）:
  - IF: コストの高い Gemini 判定の代わりに Qwen2.5-Omni-7B を Gemini の判定で蒸留した[[wiki/concepts/reward-model|報酬モデル]]を使う。
  - WER: 方言を含むデータで WER 教師を学習すると、方言を話さなくなることで WER を下げてしまい IF が落ちる。そのため WER 教師の学習データから方言を除く。
  - 品質: UTMOS は中国語と英語で偏りがあり、中国語を外国語訛りで読む方向に押すため、DNSMOS を採用する。
- **ドメインルーティング**: 各 rollout を学習データのドメインで IF 教師か WER 教師の一方だけに振り分け、同一発話上で IF と WER が綱引きするのを避ける（p.5）。
- **conflict-aware velocity fusion**: 品質方向 d_U のうち主目的方向 d_P と直接逆らう成分のみを射影で除く。パラメータ勾配ではなく、フレームごとの速度場蒸留ターゲットに対して作用する勾配手術（Yu et al. 2020 の発想）であり、スカラー報酬の方策勾配では表現できない操作と著者は位置づける（p.5）。

### 手法

**3.1 バックボーン（DiTAR 型）**（p.3, p.4）
- DiTAR 型アーキテクチャ（Jia et al., 2025）を土台にする。自己回帰 LM がテキストとこれまでの音声要約を読んで条件ベクトル c を出す。ローカルデコーダ（DiT ブロックの flow-matching デコーダ）が c のもとでガウスノイズから現フレームの音声潜在を生成する。aggregation encoder が新フレームを 1 ベクトルに圧縮し、次の LM 入力として返す。凍結ボコーダが潜在を波形にする。
- LM は 0.5B の Qwen、ローカルデコーダは 193M、aggregation encoder は 48M で、DiTAR 全体で約 0.7B パラメータ（ボコーダは凍結）（p.3）。
- Flow matching は速度場 v_θ(x_t, t) で t=0 のガウス事前分布から t=1 のデータ分布へ運ぶ。直線パス x_t=(1-t)x_0+t x_1、速度 u_t=x_1-x_0 を回帰し、推論は ODE dx=v_θ(x_t,t)dt を t=0 から t=1 まで積分する（p.3, p.4）。1 サンプリングステップで速度場が誘導する平均を μ_θ と書く（p.4）。

**3.2 ODE から SDE へ（on-policy rollout の実現）**（p.4）
- ODE サンプリングは固定ノイズに対し 1 つの出力しか返さず探索がない。そこで積分ステップの一部を SDE に変え、決定的平均の周りにガウスノイズを加える: x' = μ_θ(x_t,t) + σ_t ε（ε~N(0,I)）。遷移の対数確率は log π_θ(x'|x_t) = −‖x'−μ_θ(x_t,t)‖²/(2σ_t²) + const（式 1）。
- 同じプロンプトを複数回サンプリングすると異なる rollout が得られ、各 SDE ステップで状態・条件・サンプル出力・遷移対数確率が記録される。μ_θ は勾配を持ち、GRPO と蒸留損失の共通の最適化対象になる。

**3.3 GRPO による単一目的教師**（p.4）
- IF・WER・MOS の 3 つの専門家を GRPO で別々に学習する。報酬は意図的に単純にしてある。
  - IF 報酬: 判定器が発話と指示の一致を二値で返す r_IF∈{0,1}（3 票の多数決）。
  - WER 報酬: ASR による r_WER = 1 − min(CER, 1)。
  - MOS 報酬: 無参照品質スコア r_MOS∈[1,5]。
- プロンプトごとに G 本の on-policy rollout を取り、報酬をグループ内で標準化して advantage A_i = (r_i − mean)/std とする（式 2）。損失は L_GRPO = −E[A log π_θ] + β KL(π_θ ‖ π_ref)（式 3）で、凍結参照モデルへの KL がベースの音質ドリフトを防ぐ。
- 結果として 3 専門家は自軸に強く他軸に弱い。これらをスカラー報酬で融合すると目的間で不一致な方向の情報が失われ、最も改善しやすい目的に引きずられる。これが OPD 融合の動機となるシーソー効果である。

**3.4 OPD による多目的融合**（p.4, p.5）
- 生徒が自分で rollout を生成し、各教師は生徒が通ったのと同じ軌跡点で評価される。生徒と教師は同じ flow-matching 遷移カーネルを共有するため、1 ステップの遷移分布は共分散が同じ 2 つのガウスになり、KL は平均間の二乗距離に閉じる: KL(π_student ‖ π_teacher) = ‖μ_student − μ_teacher‖² / (2σ_t²Δt)（式 4）。
- したがって蒸留信号は μ への完全に微分可能な分散ゼロの回帰で、advantage も方策勾配推定量も要らない（p.5）。
- **ルーティング**: IF データ由来の rollout は IF 教師、WER データ由来の rollout は WER 教師に蒸留し、全体の混合比はデータ比で決める。主目的を別々の rollout に割り振る理由は、WER データに方言指示を含められないこと（Mandarin ASR で採点する WER 教師は方言を捨てて WER を下げる方向に押すため、IF と直接衝突する、4.2 節）と同じ衝突を避けるためである（p.5）。
- **MOS 教師**: 品質は固有のドメインを持たず全発話が備えるべき性質なので、ルーティングから外し、全 rollout に軽い補助項として加える。
- 生徒の損失は L_OPD = ‖μ_student − sg(μ_d(i))‖² + λ_MOS ‖μ_student − sg(μ_MOS)‖²（式 5）。d(i)∈{IF, WER} は rollout i のデータドメインで決まる主教師、sg は停止勾配、λ_MOS は品質を競合目的でなくガードレールにするための小さな重みである。

**3.5 Conflict-aware velocity fusion**（p.5）
- 式 5 は主ターゲットと品質ターゲットを独立な 2 つの回帰として足すだけで、向きが両立する場合に限り無害である。しかし 1 発話内で、自然さは滑らかで均等なペースの発話へ、表現的な指示（泣く・震える・方言）はそれらを品質予測器が劣化と読む発話へ押し、衝突する。衝突するフレームでは勾配が部分的に打ち消し合い、品質を買うために λ_MOS を上げると主目的が下がる。
- フレームごとに主方向 d_P = μ_d(i) − μ_student と品質方向 d_U = μ_MOS − μ_student を取り（式 6）、d_P と直接逆らう成分だけを d_U から除く:
  d_U^keep = d_U − min(⟨d_U, d_P⟩, 0)/‖d_P‖² · d_P、L_OPD^conflict = ‖μ_student − sg(μ_student + d_P + λ_MOS d_U^keep)‖²（式 7）。
- ⟨d_U,d_P⟩<0（鈍角）なら逆向き成分が射影で除かれて d_U^keep ⊥ d_P となり、品質は主目的を侵食できない。⟨d_U,d_P⟩≥0（整列）なら品質の押しはそのまま残る。品質は直交方向の調整（音色・滑らかさの洗練）だけを許され、すでに出ている泣き声や方言を平坦化することはできない。
- ターゲットが停止勾配のため損失は単一の MSE に帰着し、λ_MOS は残った品質の押しを線形にスケールする。InstructTTS-OPD はこの形を融合損失に使う。この操作は出力空間での非対称な幾何演算であり、蒸留信号が μ への微分可能な回帰であるから可能になるとされる。

### 実験設定

| 項目 | 値 | 出典 |
|---|---|---|
| ベースモデル | 単一の教師あり DiTAR チェックポイント（全モデルの共通出発点） | (p.5) |
| パラメータ数 | LM 0.5B（Qwen）+ ローカルデコーダ 193M + aggregation encoder 48M = 約 0.7B（ボコーダは凍結） | (p.3) |
| 学習データ | 指示追従 30,000 発話 + 明瞭度（WER）30,000 発話、比 1:1。指示はすべて ZH-DSD 形式（ベースが ZH-DSD 形式の指示データしか見ていないため） | (p.5, p.6) |
| 主評価セット | InstructTTSEval（Huang et al. 2025）の DSD サブセット zh_DSD（1000 発話）。汎化確認に 6 サブセット全部も報告 | (p.6) |
| 計算資源 | 4 ノード × 8 GPU、350 ステップ（GPU 種別・所要時間は記載なし） | (p.6) |
| GRPO | rollout 数 G=32、KL 係数 β=0.01、学習率 2×10^-6 | (p.6, Table 5) |
| OPD | rollout 数 16、報酬サーバー不要、品質ガードレール λ_MOS=0.3、学習率 2×10^-6 | (p.6, Table 5) |
| IF 報酬/指標 | 蒸留 Qwen2.5-Omni プロキシ（IF_qwen、分析・チェックポイント選択用）、保持評価は Gemini | (p.6) |
| 明瞭度指標 | seed-tts-eval プロトコルの Paraformer-zh による CER（方言除き）、保持評価は Qwen3-ASR（CER_q3） | (p.6) |
| 品質指標 | DNSMOS P.835 OVRL、保持評価は UTMOS | (p.6) |
| 比較対象 | 単一目的教師 3 種、GRPO multi-reward（group-decoupled normalization, Liu et al. 2026d）、conflict-aware なし OPD、Ground-truth（人間録音）、ベース、公開/クローズド TTS 各種（Table 4） | (p.7, Table 3, p.8, Table 4) |

Table 5 の全ハイパーパラメータ（p.14, Table 5）:

| 項目 | GRPO（教師ごと） | OPD 融合 |
|---|---|---|
| Rollouts per prompt G | 32 | 16 |
| KL coefficient β | 0.01 | 0 |
| Learning rate | 2×10^-6 | 2×10^-6 |
| Optimizer | Adam (0.9, 0.95) | Adam (0.9, 0.95) |
| Micro-batch / grad-accum | 4 / 4 | 4 / 4 |
| Checkpoint interval (steps) | 50 | 50 |
| Reward server required | yes | no |
| Fusion mode | — | domain routing |
| MOS guardrail λ_MOS | — | 0.3 |
| Shared: Latents per frame (patch size) | 5 | （共通） |
| Shared: ODE steps / SDE window | 10 / 3 | （共通） |
| Shared: CFG strength α | 2.0 | （共通） |

（p.14, Table 5）。補足: flow-matching デコーダは 1 フレームあたり 5 潜在、10 ステップ ODE のうち連続する 3 ステップの窓を SDE に変換して on-policy rollout を作り、classifier-free guidance α=2.0 で動かす（p.14）。全実行が同じ教師ありベースから 4 ノード×8 GPU で学習する（p.14）。

指標の見方: 各軸について、報酬側の指標と学習に一切関与しない保持指標（CER_q3、UTMOS、Gemini IF）を併記し、報酬ハッキングは両者の乖離として表れるようにしている（p.6）。

### 主結果

**Table 3: zh_DSD での主比較**。Avg は IF・CER・DNSMOS を各々 [0,1] に min-max 正規化し（CER は反転）平均した値。保持指標 CER_q3 と UTMOS は Avg に含まれない（p.7）。列ごとに最良が太字・2 位が下線（原本画像で確認）。

| System | IF↑ | CER↓ | CER_q3↓ | DNSMOS↑ | UTMOS↑ | Avg↑ |
|---|---|---|---|---|---|---|
| Ground-truth (human) | 78.5 | 8.70 | 7.69 | 3.00 | 1.73 | 0.36 |
| Base (supervised) | 72.2 | 3.18 | 3.08 | 2.81 | 1.95 | 0.48 |
| Teacher: IF | **82.1** | 2.53 | 2.40 | 2.98 | 1.99 | 0.70 |
| Teacher: WER | 71.0 | **1.94** | **2.00** | 3.25 | _2.65_ | 0.70 |
| Teacher: MOS (quality) | 55.0 | 2.60 | 2.51 | **3.70** | **3.62** | 0.63 |
| GRPO multi-reward | 77.0 | 2.34 | 2.27 | 3.25 | 2.48 | 0.75 |
| InstructTTS-OPD | _81.1_ | _2.25_ | _2.21_ | 3.28 | 2.57 | **0.82** |
| 　w/o conflict-aware fusion | 79.4 | 2.29 | 2.23 | _3.31_ | _2.65_ | _0.80_ |

（p.7, Table 3。最終 2 行は OCR でセルが結合していたため、原本画像と pdftotext の突き合わせで復元。_斜体_ は原本の下線＝2 位）。

- 本文の読み: 各教師は自軸で強く他軸で弱い。IF 教師は IF 82.1 だが CER・品質は中程度、WER 教師は CER 1.94 まで下げるが IF は 71.0、MOS 教師は DNSMOS 3.70 で最高だが IF は 55.0 に崩れる（p.7）。
- GRPO multi-reward は group-decoupled normalization（Liu et al. 2026d）を使っても、品質と明瞭度という易しい軸を改善する一方で主目的 IF が融合系の中で最低となり、シーソーが残る（p.7）。
- InstructTTS-OPD は融合系で最高の IF（IF 教師に近い）と最良の CER を得つつ DNSMOS も高く保つ（p.7）。
- conflict-aware 融合を外すと IF が下がる。品質ターゲットが IF と衝突するためと説明される（p.7）。
- 保持指標 CER_q3 と UTMOS も報酬側指標と同じ順序を保ち、改善が報酬過適合でないことを示すとされる。UTMOS は中国語に偏りがあるため全体に低く、順位づけのみに使う（p.8）。
- 補足（Maintainer 注）: Table 3 の IF 列がどの判定器かは表題・キャプションに明記がない。Base 72.2・IF 教師 82.1 が Figure 6 の注記（base 72.2, IF teacher 82.1、軸は Qwen-Omni RM）と一致し、付録 B も zh_DSD の IF を Qwen2.5-Omni RM としているため、Qwen プロキシによる値と推定される（推測）。Gemini 判定の Table 4 の zh DSD 列（Base 76.9、IF teacher 83.9、OPD 82.1）とは値が異なる。

**Table 4: InstructTTSEval 6 サブセットの IF（Gemini 判定、%）**。{ZH, EN} × {APS, DSD, RP}。CV=CustomVoice、VD=VoiceDesign。オープンシステム中の最良が太字、2 位が下線（原本画像で確認）。EN サブセットは中国語指示の翻訳を使う（p.8）。

| Model | ZH APS | ZH DSD | ZH RP | EN APS | EN DSD | EN RP |
|---|---|---|---|---|---|---|
| Gemini-flash (Comanici et al., 2025) | 88.2 | 90.9 | 77.3 | 92.3 | 93.8 | 80.1 |
| Gemini-pro (Comanici et al., 2025) | 89.0 | 90.1 | 75.5 | 87.6 | 86.0 | 67.2 |
| GPT-4o-mini-tts (Hurst et al., 2024) | 54.9 | 52.3 | 46.0 | 76.4 | 74.3 | 54.8 |
| VoxInstruct (Zhou et al., 2024) | 47.5 | 52.3 | 42.6 | 54.9 | 57.0 | 39.3 |
| VoiceSculptor (Hu et al., 2026b) | 75.7 | 64.7 | 61.5 | – | – | – |
| Mimo-Audio-7B-Instruct (Xiaomi, 2025) | 75.7 | 74.3 | 61.5 | 80.6 | 77.6 | 59.5 |
| Qwen3TTS-25Hz-1.7B-CV (Hu et al., 2026a) | 83.1 | 75.0 | _63.0_ | 79.0 | **82.8** | **69.3** |
| Qwen3TTS-12Hz-1.7B-CV (Hu et al., 2026a) | 83.0 | 77.8 | 61.2 | 77.3 | 77.1 | 63.7 |
| Qwen3TTS-12Hz-1.7B-VD (Hu et al., 2026a) | 85.2 | 81.1 | **65.1** | **82.9** | _82.4_ | _68.4_ |
| Base (Ours, before RL) | 86.0 | 76.9 | 54.4 | 79.2 | 69.5 | 46.4 |
| IF teacher (Ours) | **90.9** | **83.9** | 58.7 | _81.3_ | 75.6 | 48.8 |
| InstructTTS-OPD (Ours) | _90.6_ | _82.1_ | 56.2 | 80.8 | 73.4 | 47.2 |

（p.8, Table 4。_斜体_ は原本の下線＝オープンシステム中 2 位。VoiceSculptor の EN 列は「–」）。

- 本文の主張: 事後学習はベースを全サブセットで改善し、最大の改善は分布内の DSD 形式、より難しい APS・RP 形式と分布外の英語側では小さいが一貫した改善となる。オープンシステム中、中国語サブセットで最強か 2 位、英語では競合的。クローズドの Gemini 系との差は RP 形式と英語で残る（p.8）。
- 検算（Maintainer）: OPD − Base は ZH APS +4.6、ZH DSD +5.2、ZH RP +1.8、EN APS +1.6、EN DSD +3.9、EN RP +0.8。表の太字・下線から読むと、OPD が「強いか 2 位」なのは ZH APS（IF 教師に次ぐ 2 位）と ZH DSD（同）で、ZH RP は 56.2 で Qwen3-TTS 各種（61.2〜65.1）や Mimo-Audio（61.5）、VoiceSculptor（61.5）に及ばない。本文の「中国語サブセットで強いか 2 位」は ZH RP には当てはまらない（Table 4 から読み取れる範囲での指摘）。なお、オープン系の 1・2 位の判定には自社の IF 教師も含まれている点に注意。

**Table 1: WER 報酬用 ASR バックエンドの比較**。zh_DSD 全体（方言あり）での corpus CER（%）。Base は自社教師ありモデル、GT は人間録音（p.6）。

| Speech | Paraformer-zh | Qwen3-ASR |
|---|---|---|
| Base | 3.51 | 3.17 |
| GT | 9.84 | 8.12 |

（p.6, Table 1）。本文は 2 つの ASR の差を「0.1〜1 pp」でほぼ区別できないと述べて Paraformer-zh を採る（p.7）。ただし表の差は Base 0.34 pp、GT 1.72 pp で、GT は 1 pp を超える（Maintainer 検算）。

**Table 2: MOS 予測器の言語バイアス**。マッチした清浄な人間録音（seed-tts-eval）での中国語・英語スコアとその差（p.6）。

| MOS predictor | zh | en | abs(gap) / range |
|---|---|---|---|
| UTMOS | 2.774 | 3.491 | 17.9% |
| DNSMOS OVRL | 3.183 | 3.071 | 2.8% |
| DNSMOS SIG | 3.587 | 3.455 | 3.3% |
| DNSMOS BAK | 3.854 | 3.820 | 0.8% |

（p.6, Table 2）。UTMOS は英語を中国語より 0.72 点高く評価し（レンジの 18%）、これは音声でなく学習データのほぼ英語のみという偏りの反映とされる。DNSMOS P.835 の差は全サブスコアで 3% 以下で、DNSMOS OVRL を品質報酬かつ報告指標に採用する（p.7）。検算: UTMOS の差 0.717 をレンジ 4 で割ると 17.9%、DNSMOS OVRL は 0.112/4=2.8%、SIG は 0.132/4=3.3%、BAK は 0.034/4≒0.8% で表と合う（分母のレンジ 4 は検算から逆算した仮定で、論文に明記はない）。

**報酬分析の結果**（p.6, p.7）
- IF 代理報酬: Qwen2.5-Omni-7B を Gemini の判定で蒸留した報酬モデルを IF 報酬に使えるかを検証した。広い IF 範囲に渡る 42 チェックポイントを両方の判定器で採点し、点は直線に近く、Pearson r=0.95（図では 0.953）、Spearman ρ=0.91（図では 0.913）と強く相関する（p.6 Figure 2, p.7）。したがって学習・開発を通じて Gemini の低コストな代替報酬として使う。
- WER 教師のデータ: 方言データで学習した WER 教師は Mandarin-ASR の WER を大きく下げるが IF は約 10% にとどまる。要求された方言を話さなくなり、ASR が喜んで書き起こす標準中国語を読むため WER の改善は見かけ上のもの。方言データなしで学習すると方言を保ち、IF は 3〜7 倍高い（Mandarin ASR は正しい発話に対し高い WER を示すにもかかわらず）。そのため WER 教師の学習データから方言を除き、CER は一貫して方言を除いて報告する（p.7, Figure 3 = 広東語テスト部分集合での学習推移）。

### Ablation・分析

**5.1 フレーム単位の衝突幾何**（p.8, p.9 Figure 4）
- 学習中に d_U と d_P のフレームごとの角度 θ を追跡した。約 15 ステップ以内に cosine の中央値が負になり、整列フレーム（θ<45°）はほぼゼロに潰れ、衝突フレーム（θ>90°）はほぼ全フレームに達し、強く逆向きのフレーム（θ>135°）はその後も増え続ける。生徒が表現的になると、品質はほぼ全フレームで主目的と逆らう（p.8）。
- 図の目視概算（Maintainer、Figure 4）: cosine 中央値は学習後半で約 −0.5 付近、衝突フレーム割合は 1 に近い値まで上がり、強く逆向きのフレーム割合は小さいが増加傾向。数値は図から目視したもので、本文に値の記載はない。
- この近全面的な衝突こそ融合規則が重要な理由であり、射影なしで品質の押しを足すと逆向き成分がほぼ全域で IF を引き下げる、というのが著者の解釈（p.8）。

**5.2 トレードオフ分析**（p.9, Figure 5）
- 2 つのつまみを掃引する。（a）IF:WER のデータ比を掃引すると IF–WER フロンティアは本質的に平坦で、WER データを足すと CER は下限に向かうが IF は犠牲にならず、両者は同時に改善する。主目的が別 rollout にルーティングされるため想定どおり、と説明される（p.9）。
- （b）品質重み λ_MOS を掃引すると逆で、conflict-aware なしでは品質圧力が上がるにつれ IF が着実に下がる（フレーム単位の近全面衝突のメトリクス上の影）。conflict-aware 融合はこのトレードオフを平らにし、同じ重みで IF をはるかに高く保つ（p.9）。
- 付録 C の追加ablation は、IF を保つ主因は密な速度場監督だけではなくルーティングであることを示唆する（p.9, p.14）。

**付録 B Table 6: Instruction:WER データ比の掃引**（λ_MOS=0.1 固定、各比でベスト IF のチェックポイント。zh_DSD n=1000、IF は Qwen2.5-Omni RM %、CER は Paraformer-zh 方言除き %、DNSMOS は P.835 OVRL）（p.14）。

| IF:WER | IF↑ | CER↓ | DNSMOS↑ |
|---|---|---|---|
| IF teacher | 82.1 | 2.53 | 2.98 |
| 1:0.5 | 81.0 | 2.45 | 3.17 |
| 1:1 | 79.6 | 2.31 | 3.18 |
| 1:2 | 81.2 | 2.35 | 3.19 |
| 1:4 | 79.8 | 2.09 | 3.23 |
| 1:6 | 79.8 | 2.18 | 3.21 |
| WER teacher | 71.0 | 1.94 | 3.25 |

（p.14, Table 6）。IF は 79.6〜81.2 の範囲で、WER 比を増やしても IF 教師（82.1）から 2.5 点以内に収まる一方、CER は 1:4 で 2.09 まで下がる。比と IF/CER は単調ではなく（1:1 の IF 79.6 は 1:2 の 81.2 より低い、1:6 の CER 2.18 は 1:4 の 2.09 より高い）、論文は「本質的に平坦」と要約している（p.9）。Table 6 の融合が conflict-aware 融合かどうかは本文に明記がない。

**付録 B Table 7: 品質重み λ_MOS の掃引**（IF:WER=1:1 固定、step 200 の同一チェックポイントで conflict-aware なし/あり、融合規則以外は固定。教師は掃引の両端）（p.15）。

| λ_MOS | w/o IF↑ | w/o CER↓ | w/o DNSMOS↑ | w/ IF↑ | w/ CER↓ | w/ DNSMOS↑ |
|---|---|---|---|---|---|---|
| IF teacher | 82.1 | 2.53 | 2.98 | 82.1 | 2.53 | 2.98 |
| 0.1 | 79.0 | 2.40 | 3.17 | 78.7 | 2.24 | 3.15 |
| 0.3 | 75.8 | 2.33 | 3.31 | 78.3 | 2.23 | 3.28 |
| 0.5 | 75.5 | 2.28 | 3.43 | 77.9 | 2.29 | 3.31 |
| 1.0 | 70.0 | 2.32 | 3.52 | 74.3 | 2.22 | 3.40 |
| 2.0 | 62.0 | 2.40 | 3.61 | 72.6 | 2.29 | 3.46 |
| MOS teacher | 55.0 | 2.60 | 3.70 | 55.0 | 2.60 | 3.70 |

（p.15, Table 7）。検算（Maintainer）: conflict-aware あり − なし の IF 差は λ=0.1 で −0.3、0.3 で +2.5、0.5 で +2.4、1.0 で +4.3、2.0 で +10.6。DNSMOS 差は −0.02、−0.03、−0.12、−0.12、−0.15。つまり λ_MOS が大きいほど IF の保護効果が大きい代わりに、同じ λ では DNSMOS の上がり幅が小さくなる（λ=0.1 では IF もなしの方がわずかに高い）。IF–DNSMOS 平面で見たトレードオフ曲線全体の位置関係は Figure 5 右（p.9）で、論文は図の上で conflict-aware の方が上位としている。Table 7（step 200、λ_MOS=0.3）の IF 78.3/75.8 は Table 3 の OPD 81.1/なし 79.4 と一致しない。論文は Table 3 の対象チェックポイントを明記していない（チェックポイント選択に IF_qwen を使うと述べる, p.6）。Table 7 は step 200 固定の同一条件比較である。

**付録 C: ドメインルーティングは必要か**（p.14, p.15 Figure 6）
- 代替案: すべての rollout を全教師に同時に蒸留する重み付き和の損失（スカラー報酬融合の速度場版）。同一の教師・データ・予算で比較する。
- 結果: ルーティングは学習を通じて IF を高く保ち IF 教師に向けて上昇する。重み付き共蒸留は数ポイント低いままで最初のチェックポイントから下向きにドリフトし、2 本の IF 軌跡は重ならない。CER と DNSMOS は両者とも目標内で、差は主目的 IF に集中する。
- 機構: スカラー報酬の場合と同じ 1 発話内の衝突。1 つの発話が IF・明瞭度・品質に同時に引かれると、競合する速度が平均化されて IF を頭打ちにする「無難な妥協」になる。ルーティングは競合する主目的を別 rollout に送ることでこれを回避する。著者は、融合を成り立たせているのは密な速度場監督だけでなくルーティングだと示唆する（p.15）。
- Figure 6 の注記（目視）: IF 教師 82.1、ベース 72.2 の水平線が引かれ、81.2 と 77.6 の値注記があるが、どの系列・ステップの値かは図から確定できない。軸は step 50〜250。

**付録 D: 人間選好評価**（p.15, Figure 7）
- 最終の融合モデル（RL 後）と RL 前の教師ありベースを盲検 A/B で比較。評価者は各プロンプトで 2 発話をランダム順に聴き、指示により従いつつ自然に聞こえるほうを選ぶか、引き分けとする。
- 全試行を集計して、RL 後モデルは 35.0% で勝ち、28.3% で負け、36.7% が引き分け（合計 100.0%）。勝ちが負けより 6.7 ポイント多く、客観指標の改善が人間の判断にも反映されると著者は結論する（p.15）。評価者数・試行数・有意性検定は本文に記載なし。

### 制約・限界・失敗ケース

論文に独立した Limitations 節はない。論文自身が述べている範囲と、Maintainer による読み取りを分けて記す。

論文が明示している点:
- クローズドの Gemini 系との差は RP 形式と英語で残る（p.8）。
- 品質（MOS）ターゲットは IF と衝突し、加算的に追えばシーソーが再発する。そのため conflict-aware 融合が必要（p.2, p.5）。
- 方言指示を含むデータを WER 教師に使えない（WER 教師は方言を捨てる方向へ誤誘導される）。WER 教師の学習データは方言なしに限る（p.7）。
- UTMOS は中国語に不利な偏りがあり、順位づけにしか使えない（p.8）。
- 保持指標（CER_q3、UTMOS、Gemini IF）は学習に関与させず、報酬ハッキングの検出に使うとされる（p.6）。

Maintainer による読み取り（論文の記述ではない）:
- 学習指示はすべて ZH-DSD 形式で、ベースも同形式しか見ていない（p.6）。RP 形式（ZH RP は Base 54.4 → OPD 56.2、EN RP は 46.4 → 47.2）では改善幅が小さい（p.8, Table 4）。
- Table 4 では IF 教師が ZH APS・ZH DSD で OPD を上回り（90.9 対 90.6、83.9 対 82.1）、EN でも上回る（APS 81.3 対 80.8、DSD 75.6 対 73.4、RP 48.8 対 47.2）。OPD は IF 単独では教師を超えず、3 軸総合で優位という位置づけ（p.8, Table 4）。
- 評価は自社 0.7B の単一モデル・単一ベースで、モデル規模・ベースの違いに対する頑健性は示されていない。
- 人間評価の規模・統計検定の記載がない（p.15）。
- GPU 種別・学習時間が未記載のため、OPD と GRPO の学習コスト比較（報酬サーバー不要である点は明記、p.14, Table 5）は定量化できない。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| IF（Qwen プロキシ）・OPD | 81.1 | zh_DSD、InstructTTS-OPD | (p.7, Table 3) |
| IF・GRPO multi-reward | 77.0 | zh_DSD | (p.7, Table 3) |
| IF・OPD（conflict-aware なし） | 79.4 | zh_DSD | (p.7, Table 3) |
| IF・ベース | 72.2 | zh_DSD、教師あり | (p.7, Table 3) |
| CER・OPD | 2.25 | zh_DSD、Paraformer-zh、方言除き | (p.7, Table 3) |
| CER・WER 教師 | 1.94 | zh_DSD（全系で最良） | (p.7, Table 3) |
| DNSMOS・OPD | 3.28 | zh_DSD、OVRL | (p.7, Table 3) |
| DNSMOS・MOS 教師 | 3.70 | zh_DSD（全系で最高） | (p.7, Table 3) |
| Avg・OPD | 0.82 | 3 目的の min-max 正規化平均 | (p.7, Table 3) |
| Avg・GRPO multi-reward | 0.75 | 同上 | (p.7, Table 3) |
| IF・MOS 教師 | 55.0 | 品質単独最適化で IF が崩壊 | (p.7, Table 3) |
| プロキシと Gemini の相関 | Pearson 0.95・Spearman 0.91 | 42 チェックポイント、zh_DSD | (p.7, Figure 2) |
| UTMOS の言語差 | 17.9%（zh 2.774、en 3.491） | 清浄な人間録音 | (p.6, Table 2) |
| DNSMOS OVRL の言語差 | 2.8%（zh 3.183、en 3.071） | 同上 | (p.6, Table 2) |
| IF（Gemini）・OPD | ZH APS 90.6／ZH DSD 82.1／ZH RP 56.2／EN APS 80.8／EN DSD 73.4／EN RP 47.2 | InstructTTSEval 6 サブセット | (p.8, Table 4) |
| IF（Qwen RM）・λ_MOS=2.0 | w/o 62.0 → w/ 72.6（+10.6） | step 200、IF:WER=1:1 | (p.15, Table 7) |
| IF（Qwen RM）・λ_MOS=0.3 | w/o 75.8 → w/ 78.3（+2.5） | step 200、IF:WER=1:1 | (p.15, Table 7) |
| 人間選好 | 勝ち 35.0%・負け 28.3%・引き分け 36.7% | RL 後 vs RL 前、盲検 A/B | (p.15, Figure 7) |
| モデル規模 | 約 0.7B（LM 0.5B + 193M + 48M） | DiTAR 型 | (p.3) |
| 学習設定 | 4 ノード×8 GPU、350 ステップ、G=32/16、λ_MOS=0.3 | GRPO/OPD | (p.6, Table 5) |

## 未収録数値と理由

- 著者番号・所属番号の上付き数字（p.1）: 研究内容ではない。
- 引用の年号・arXiv ID・参考文献内のページ番号（p.1〜p.13）: 参考文献情報で、本文の主張に使う値ではない。ただし Citation に本論文の arXiv ID は記載した。
- 数式中の添字・定数（式 1〜7 の 0, 1, 2 等、p.4, p.5）: 定義式の構成要素として手法節に式の形で記述済み。
- 節番号・式番号・図表番号（3.1〜3.5, 4.1〜4.4, 5.1, 5.2, Eq.5 等）: 構造表記。
- Figure 3・Figure 4・Figure 5・Figure 6・Figure 7 のグラフ内の軸目盛・個々の点の値（p.6, p.9, p.15）: 図中の値は本文・表に載る値以外は読み取れる精度がない。Figure 5 の各点の注記値は Table 6・Table 7 と同じで、Figure 3 の IF は本文の「約 10%」「3〜7 倍」で代表させた。Figure 6 の 81.2 と 77.6 は系列・ステップが特定できないため本文では注記扱い。
- p.13: OCR が空で、原本は参考文献 1 件のみ（研究内容なし）。

## What it changes in the wiki

- 新規概念ページ候補: `on-policy-distillation`（教師を生徒自身の rollout 上で評価する蒸留。LLM から画像生成、音声へ展開。Flow-OPD・DiffusionOPD・MOPD への接続）、`multi-objective-alignment`（スカラー報酬のシーソーと速度場空間での融合）、`conflict-aware-velocity-fusion`（フレームごとの射影による勾配手術の出力空間版）。
- 既存 `knowledge-distillation` への追記候補: 連続 flow-matching 空間では蒸留が μ への微分可能な分散ゼロ回帰になり advantage・方策勾配推定量が不要になる点（式 4）。
- 既存の GRPO / 報酬設計系ページへの追記候補: [[wiki/concepts/flow-grpo|Flow-GRPO]] 流の ODE→SDE 変換（10 ステップのうち連続 3 ステップ窓）と、多目的でのスカラー報酬の限界。報酬の健全性チェックの具体例（代理報酬と Gemini の相関 0.95、WER 報酬が方言を捨てる誘導、UTMOS の言語バイアス）。
- 既存の TTS・音声生成関連ページ（InstructTTSEval、Qwen3-TTS、Qwen2.5-Omni、DiTAR、F5-TTS 系）への関連リンク。
- 中華系モデル群との関係: ベースの LM に Qwen（0.5B）、IF 報酬プロキシに Qwen2.5-Omni-7B、保持 ASR に Qwen3-ASR、比較対象に Qwen3-TTS を使う。本論文は、OPD の LLM 側の引用群に DeepSeek-V4（Xu et al. 2026a, arXiv:2606.19348）と MOPD（Ma et al. 2026a, arXiv:2606.30406）を挙げる（本論文の記述で、内容は未確認）。
- スレッド候補: 「報酬の盲点（方言を捨てて WER を下げる、UTMOS の言語バイアス）をどう事前に検出するか」。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- 関連（Maintainer 注）: GRPO、On-Policy Distillation、flow matching、報酬ハッキング、マルチタスク勾配手術（PCGrad）、InstructTTSEval、Qwen3-TTS の各概念・エンティティページ（存在すれば wikilink 化する）。

> Full text: [[raw/papers/InstructTTS_OPD_On_Policy_Distillation_for_Multi_Objective_Instruction_Following_TTS]]
