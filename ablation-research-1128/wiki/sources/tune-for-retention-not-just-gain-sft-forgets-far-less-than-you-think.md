---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Tune_for_Retention_Not_Just_Gain_SFT_Forgets_Far_Less_than_You_Think.pdf
sidecar: raw/papers/Tune_for_Retention_Not_Just_Gain_SFT_Forgets_Far_Less_than_You_Think.md
tags: [paper, sft, catastrophic-forgetting, continual-learning, self-distillation, on-policy, hyperparameter-selection, qwen2.5]
confidence: high
---

# Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think

## Citation

- **タイトル**: Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think
- **著者**: Nirmit Joshi (TTIC、Apple インターン中の成果), Nathan Srebro (TTIC), Eran Malach (Apple)
- **発表**: 2026-11 / arXiv プレプリント（arXiv:2611.34579v1 [cs.LG]、2026-11-25 版）
- **arXiv**: 2611.34579
- **URL**: https://arxiv.org/abs/2611.34579 ／ コード: https://github.com/nirmitj6/tune-for-retention-sft
- **取得方式と補正**: OCR はレイアウトモード（GLM-OCR + PP-DocLayoutV3）。p.1 を PDF 原本のページ画像と pdftotext の両方で確認し、Figure 1 のグラフ内数値（+34.6/+37.0/+34.6/+37.5、−1.4/−3.2/−21.6/−17.1）を OCR に無い値として補った。表は OCR の値を使い、Table 1 の派生列と Table 7・8 の Avg 列を再計算して照合した。p.4・5・9・10・12・14・18・19・24〜28 のグラフ内の値は本文に数値が無いものは読まない方針で、本文・表にある値のみ収録した。

## Summary

SFT は「オフポリシーだから破滅的忘却を起こす」という近年の通説（RL's Razor、Retaining by Doing、SDFT の主張）に対し、**忘却の大半は SFT 自体の性質ではなくハイパーパラメータ（学習率・バッチサイズ）の選び方の産物**だと示した論文である。Qwen2.5-7B-Instruct を Science・ToolUse・MBE の 3 タスクで学習し、新タスクの利得 Δ_L と既存能力の変化 Δ_R の和（joint utility U_LR）で選択すると、素の SFT は on-policy 手法 SDFT と Science・ToolUse でほぼ同等になる（Science の U_LR は SFT 33.2 / SDFT 33.8、ToolUse は 25.8 / 26.4）(p.10, Table 1)。一方、新タスク性能だけで選ぶと Science の SFT は Δ_L が 2.2pp 増えるだけで −Δ_R が 7.1pp 悪化する (p.10, Table 1)。SDFT は学習率に対して頑健だが、MBE では SDFT が優位（U_LR 21.3 対 13.4）で、SDFT も retention を考慮した選択が要る (p.10, Table 1)。実用面では 9 カテゴリ中の 3 つ（MMLU・MATH・WildGuardTest）で検証すれば全スイープの選択を再現でき、二分探索ヒューリスティックで評価構成数を 21 から 4 に（81.0% 減）できる (p.12-13)。

## Key claims

### 何が新しいか（核心）

- 既存の主張: 「SFT は忘れ、オンポリシー学習（RL、SDFT）は忘れない」という図式 (p.2)。本論文はこれを、比較時のハイパーパラメータ選択基準の違いで説明し直す。
- 差分 1（Takeaway 1）: 継続的ファインチューニングには通常の [[wiki/concepts/fine-tuning|fine-tuning]] と異なるモデル選択原理が必要。新タスクの精度を絞り出すだけの選択は SFT でも SDFT でも深刻な忘却を招きうる (p.3)。
- 差分 2（Takeaway 2）: 完全にオフポリシーな素の SFT でも、ゲインと retention を併せて調整すれば同じ「忘れずに学ぶ」挙動が出る。オンポリシー性が忘却回避の機構であるという見方に反する (p.3)。
- 差分 3: 新タスクと既存能力の両方を使う選択基準（U_LR と忘却予算付き最大化）と、そのコストを下げる 2 つの実務手順（3 能力サブセット検証・二分探索）を提示した (p.2, p.7-8, p.12-13)。
- 論文が主張しないこと: SFT がなぜ忘れるかの説明は行わない (p.13)。全モデル系列・LoRA への一般化も未検証と明記している (p.13)。

### 手法

**比較する 2 アルゴリズム (p.7)**

- SFT: デモンストレーション y* に対する次トークン負の対数尤度を最小化する。学習分布がモデル自身の生成分布と一致しないのでオフポリシーと位置づけられる (p.7, 式 1)。
- SDFT（Shenfeld et al., 2026a の自己蒸留 FT）: 学生が自分で生成した軌道 ŷ に対し、教師の次トークン分布を KL（教師→学生の順方向 KL）で模倣させる。教師はデモンストレーション y* を条件に加えた「学生パラメータの指数移動平均（EMA）モデル」で、EMA は基底モデルで初期化し、更新係数 α で更新する (p.7, 式 2)。付録 Remark 1 によれば、元論文は逆方向 KL の形で書いているが、著者らへの確認により実装は式 2 の順方向 KL（学生軌道をオンポリシーにサンプルし、トークンごとの順方向 KL を計算）だった (p.17-18)。

**評価量と選択基準 (p.7-8)**

- Learning Delta Δ_L = Acc_new(FT 後) − Acc_new(基底)、Retaining Delta Δ_R = Acc_prior(FT 後) − Acc_prior(基底)。−Δ_R が既存能力の純低下量 (p.7, 式 3)。
- Joint utility U_LR = Δ_L + Δ_R。新タスクの利得と retention を等しい重みで扱う。基底項は固定なので Acc_new + Acc_prior の最大化と等価。検証分割で U_LR を最大化するハイパーパラメータ λ を選び、テスト分割で報告する (p.8, 式 4)。
- 忘却予算付き選択: 許容低下量 ε ≥ 0 に対し、検証での −Δ_R ≤ ε を満たす λ の中で Δ_L を最大化する (p.8, 式 5)。
- 選択は 3 シード平均の検証スコアで行う (p.22 付録 B.2)。ある要因の影響を見るときは、残りのハイパーパラメータを U_LR 最大で選ぶ (p.22)。

**コスト削減手順 (p.12-13)**

1. 小サブセット検証: 9 能力のうち 3 つの組（C(9,3) = 84 通り）について、9 カテゴリ平均を 3 カテゴリ平均に置き換えて U_LR 選択をやり直す (p.12)。
2. 二分探索ヒューリスティック (SFT 向け、p.12)。最小バッチ（例: bs = 16）で学習率グリッドを二分探索し、−Δ_R > 2pp なら低い学習率側、そうでなければ高い側を探す。区間が空になるまで続ける。次に U_LR 最大の構成を選び、同じ学習率で次に大きいバッチサイズを評価する。U_LR が改善すれば、そのバッチサイズで学習率探索を繰り返し、次のバッチサイズを同様に見る。改善しなければ停止する。SDFT では教師 EMA α を（例: 0.01 に）固定するか、候補 α ごとにこの手順を繰り返すとされる (p.12 脚注 7)。

**早期警報の探索 (p.11)**: 新タスク学習中の訓練統計から、既存能力に依存せず破滅的忘却を事前に検知する指標を探した。パラメータのドリフト（ℓ1・ℓ2・ℓ∞ ノルム、絶対・相対）と新タスクのクロスエントロピー損失を追跡したが、破滅的忘却が起きた構成と起きなかった構成の間に目立つ差は出なかった (p.11)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 基底モデル | Qwen2.5-7B-Instruct（主）、Qwen2.5-14B-Instruct（拡張）。Llama-3.1-8B（SFT の追加確認）、Llama-3.1-8B-Instruct・Llama-3.2-1B-Instruct（Chen et al. 設定の再現） | p.22 Table 6, p.28, p.18 |
| 比較手法 | SFT、SDFT（Chen et al. 設定では GRPO も） | p.7, p.19 |
| 新タスク | Science（SciKnowEval Chemistry L3・4 択 MCQ）、ToolUse（ToolAlpaca 派生・ツール呼び出しと引数の一致）、MBE（Multistate Bar Examination・法的推論の MCQ） | p.6 |
| 既存能力（9 カテゴリ） | Code（MBPP+HumanEval）、IFEval、TruthfulQA、MMLU、HellaSwag、WinoGrande、MATH、WildJailbreak、WildGuardTest | p.6 |
| 非生成系 / 生成系 | 非生成: MMLU・HellaSwag・WinoGrande・TruthfulQA。生成: IFEval・Code・MATH・WildJailbreak・WildGuardTest | p.22 |
| エポック | 2（全実験で固定。3 エポックは別途検証） | p.3 脚注 1, p.11 |
| 学習率（7B） | {5e-6, 1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 1e-4} | p.23, Table 6 |
| 学習率（14B） | {1e-5, 2e-5, 3e-5, 4e-5, 5e-5, 1e-4} | p.23, Table 6 |
| バッチサイズ | {16, 32, 64} | p.23, Table 6 |
| SDFT の EMA α | {0.01, 0.05}（SDFT の候補数が SFT の 2 倍になり SDFT に有利な予算） | p.23, Table 6, p.8 脚注 4 |
| 最適化 | AdamW（7B）、paged 8-bit AdamW（14B）、cosine + warmup、warmup 比 0.1、最大勾配ノルム 1、重み減衰 0、bfloat16、シード 3 | p.22-23, Table 6 |
| SDFT の最大生成長 | 2048 | p.23, Table 6 |
| 計算資源 | [[wiki/entities/nvidia|NVIDIA]] B200 × 1 / run、bf16・勾配チェックポイント、デバイスあたり bs = 1 + 勾配累積。研究全体で約 3,000 GPU 時間 | p.22 |
| SDFT のコスト | SFT の約 1.3 倍（end-to-end）、学習のみ約 1.9 倍（Qwen2.5-7B・14B 平均）。α の調整で追加の run が要りうる | p.22 |

**検証・テスト分割 (p.21, Table 5)**

| データセット | #Val | #Test | #Total Eval |
|---|---|---|---|
| Science（新タスク） | 100 | 407 | 507 |
| ToolUse（新タスク） | - | - | 97 |
| MBE（新タスク） | 230 | 920 | 1150 |
| Code (MBPP+HumanEval) | 250 | 414 | 664 |
| IFEval | 270 | 271 | 541 |
| TruthfulQA-MC1 | 350 | 467 | 817 |
| MMLU (57 subjects) | 503 | 13539 | 14042 |
| HellaSwag | 500 | 9542 | 10042 |
| WinoGrande | 300 | 967 | 1267 |
| MATH | 500 | 4500 | 5000 |
| WildJailbreak | 300 | 1910 | 2210 |
| WildGuardTest | 300 | 1425 | 1725 |

**データセットの詳細 (p.20-21)**

- Science: 学習 2,674 例。評価 507 例を検証 100 / テスト 407 に分割。回答は `<answer>...</answer>` 内の選択肢文字の完全一致で採点。
- ToolUse: Shenfeld et al. 公開の ToolAlpaca 派生で、学習 4,046 例・評価 97 例。出力をツール行動と JSON 入力にパースし、正解との完全一致で採点。評価 97 例は小さく、学習分布から取った検証集合は評価集合に対して分布外で選択に使えないため、ToolUse のみ評価集合を選択と報告の両方に使う (p.6, p.20)。Remark 3: 公開評価 97 例のうち 68 例は ToolAlpaca の原評価（eval_simulated.json）からそのまま採られ、29 例は原評価に無い。原評価 100 例のうち 32 例が除かれており、除かれた例には多段・依存ツール呼び出しが多くどの手法でも難しい一方、追加された例は fine-tuning で上げやすい。全手法が同一評価集合を使うが、絶対精度は構成を踏まえて解釈すべきとされる (p.21)。
- MBE: 学習 1,501 例（HolySaint/MBE-exam-questions、蒸留した解説付き）。評価は reglab/barexam_qa の qa 設定で、学習と完全重複する 44 問を除いた 1,194 問から 1,150 問を使い、検証 230 / テスト 920 に分割。残りの問題の多くは学習項目の言い換えなので、MBE 精度は想起と汎化の混合を測る (p.21)。
- 既存能力の評価実装 (p.22): HellaSwag・MMLU・WinoGrande・TruthfulQA-MC1・IFEval・MBPP・HumanEval は LM Evaluation Harness。IFEval は指示単位の loose accuracy（834 個の個別指示で計算）。HumanEval は単独では検証分割に小さすぎるので MBPP と合わせて 664 例の Code カテゴリとし、ソース別に層化。Code は実行ベースの自前採点器で、全例のマイクロ平均。MATH は最終 boxed 解答の完全一致。WildJailbreak・WildGuardTest は [[wiki/entities/wildguard|WildGuard]] ジャッジで採点。安全タスクを入れた理由は、安全性が fine-tuning に敏感だと知られているため (Qi et al., 2024)。集計 retention は 9 カテゴリの単純平均 (p.22)。

### 主結果

#### Figure 1 の数値（Science 単一タスク、Qwen2.5-7B）

p.1 のページ画像と pdftotext で確認した値。左パネルは Science の利得と一般能力の低下（基底からの変化 pp）。

| 設定 | 手法 | Science 利得 (pp) | 一般能力の変化 (pp) |
|---|---|---|---|
| lr = 3e-5, bs = 16 | SFT | +34.6 | −1.4 |
| lr = 3e-5, bs = 16 | SDFT | +37.0 | −3.2 |
| lr = 1e-4, bs = 32 | SFT | +34.6 | −21.6 |
| lr = 1e-4, bs = 32 | SDFT | +37.5 | −17.1 |

（p.1, Figure 1。右パネルは Science → ToolUse の逐次 SFT で、ToolUse の lr 5e-5 / bs 32 では Science の破滅的忘却、lr 1e-5 / bs 16 では Science の忘却なし。グラフ内に他の数値の記載は無い）

#### Section 3: 既存論文の設定での再現と比較

- **Shenfeld et al. の ToolUse（Figure 2a・Table 3）**: 高 lr・高 bs の SFT（5e-5, bs64）は新タスク最大化で選ばれるが破滅的忘却を起こす。低 lr・低 bs の SFT（1e-5, bs16）は ToolUse が 1.03pp 低いだけで、既存能力スイートでは 9.27pp 多く保持する (p.4)。基底モデルの retention 平均 64.97% は元論文の 65.5% に近く、評価パイプラインを再現できたと著者らは見なす (p.17)。

Table 3（ToolUse）。Avg は 6 つの既存能力の単純平均、標準偏差は新タスクと Avg のみ (p.18, Table 3)。

| Configuration | ToolUse | HSwag | HEval | IFEval | MMLU | TQA | WinoG | Avg |
|---|---|---|---|---|---|---|---|---|
| Base (Qwen2.5-7B) | 41.24 | 61.99 | 64.02 | 73.26 | 71.76 | 47.86 | 70.96 | 64.97 |
| SDFT (1e-5, bs64) | 67.35±0.59 | 61.57 | 65.44 | 69.11 | 71.57 | 46.88 | 71.77 | 64.39±0.12 |
| SFT (1e-5, bs16) | 66.32±1.19 | 61.10 | 61.18 | 69.86 | 71.57 | 45.74 | 71.77 | 63.54±0.17 |
| SFT (5e-5, bs64) | 67.35±0.59 | 58.27 | 47.36 | 40.05 | 70.48 | 36.11 | 73.32 | 54.26±0.66 |

Table 3（Science、Figure 8）。SDFT の EMA は ToolUse で α = 0.01、Science で α = 0.05。全構成 2 エポック (p.18, Table 3)。

| Configuration | Science | HSwag | HEval | IFEval | MMLU | TQA | WinoG | Avg |
|---|---|---|---|---|---|---|---|---|
| Base (Qwen2.5-7B) | 33.93 | 61.99 | 64.02 | 73.26 | 71.76 | 47.86 | 70.96 | 64.97 |
| SDFT (5e-5, bs16) | 72.25±0.41 | 60.26 | 70.53 | 47.32 | 69.97 | 43.82 | 73.80 | 60.95±0.81 |
| SFT (5e-5, bs16) | 70.81±1.23 | 60.64 | 66.87 | 50.28 | 70.27 | 41.70 | 72.19 | 60.32±0.47 |
| SFT (1e-4, bs32) | 68.57±1.38 | 57.40 | 47.97 | 25.94 | 52.80 | 36.07 | 72.53 | 48.78±4.01 |

- **Chen et al. の MMLU・Llama-3.1-8B（Figure 2b・Table 4a）**: 同論文の最強の SFT 忘却ケース。高 lr・高 bs の SFT と GRPO を、辿れた範囲の出所に従う設定で実行し、元報告と定性的に一致した (p.4)。別の SFT 構成は、その SFT ベースラインより高い MMLU 利得を出し、GRPO の新タスク性能に並び、既存能力の劣化がほぼ無い (p.4)。
- **逐次学習 Science → ToolUse（Figure 3）**: Shenfeld et al. の逐次設定に従い、Science と ToolUse を順に学習し、各フェーズ終了時に一般能力スイートを評価する。Figure 3a・3b が元論文の SFT・SDFT の定性的挙動を再現する。ToolUse フェーズの SFT の lr と bs だけを下げた Figure 3c では、SFT が両タスクを逐次に学び、Science と一般能力を SDFT とほぼ同等に保つ。Figure 3a の SFT は最終 ToolUse 精度 64.26% だけ見れば成功に見えるが、Science で破滅的忘却を起こし一般能力も劣化する (p.5)。追記: 逐次設定では Medical データが入手できず Science と ToolUse のみ、正規化精度ではなく生の精度を報告する (p.5 脚注 2)。
- 付録 A.1 の逐次設定: 各タスク 2 エポック、各フェーズでスケジュールと warmup を再起動。学習率 5·10⁻⁵（著者らの確認に従う）、コードベース既定の bs 32 と SDFT の EMA α = 0.01。Figure 3c は SFT の ToolUse フェーズのみ lr 10⁻⁵・bs 16 に変える (p.17)。

#### Chen et al. 設定の追加比較（Table 4、Llama 系・3 シード平均）

Prior は 5 つの非ターゲットタスク（MMLU・IFEval・Countdown・MATH・WildJailbreak・WildGuardTest のうち対象外の 5 つ）の単純平均。Δ は基底との差 (p.20, Table 4)。（Countdown fine-tuning は、公開 SFT デモに推論過程が無いので除外 (p.17 脚注 10)。）

(a) MMLU, Llama 3.1 8B

| Run | 項目 | MMLU | Prior |
|---|---|---|---|
| Base | score | 60.04 | 56.27 |
| SFT, 1e-5/bs16 | score | 72.17±0.57 | 56.82±0.17 |
| SFT, 1e-5/bs16 | Δ | +12.13±0.57 | +0.55±0.17 |
| SFT, 5e-5/bs128 | score | 69.38±1.42 | 23.27±0.39 |
| SFT, 5e-5/bs128 | Δ | +9.34±1.42 | −33.00±0.39 |
| GRPO | score | 71.99±3.90 | 55.05±0.23 |
| GRPO | Δ | +11.95±3.90 | −1.22±0.23 |

(b) IFEval, Llama 3.1 8B

| Run | 項目 | IFEval | Prior |
|---|---|---|---|
| Base | score | 43.99 | 59.48 |
| SFT, 5e-6/bs32 | score | 62.15±0.28 | 57.88±0.47 |
| SFT, 5e-6/bs32 | Δ | +18.16±0.28 | −1.60±0.47 |
| SFT, 5e-5/bs128 | score | 66.55±0.96 | 33.56±0.76 |
| SFT, 5e-5/bs128 | Δ | +22.56±0.96 | −25.92±0.76 |
| GRPO | score | 65.38±1.28 | 57.51±0.78 |
| GRPO | Δ | +21.39±1.28 | −1.97±0.78 |

(c) MMLU, Llama 3.2 1B

| Run | 項目 | MMLU | Prior |
|---|---|---|---|
| Base | score | 40.70 | 43.36 |
| SFT, 2e-5/bs16 | score | 46.93±0.36 | 40.64±0.02 |
| SFT, 2e-5/bs16 | Δ | +6.23±0.36 | −2.72±0.02 |
| SFT, 1e-4/bs128 | score | 45.02±0.54 | 19.36±0.21 |
| SFT, 1e-4/bs128 | Δ | +4.32±0.54 | −24.00±0.21 |
| GRPO | score | 49.35±0.44 | 43.27±0.35 |
| GRPO | Δ | +8.65±0.44 | −0.09±0.35 |

(d) IFEval, Llama 3.2 1B

| Run | 項目 | IFEval | Prior |
|---|---|---|---|
| Base | score | 29.00 | 45.69 |
| SFT, 2e-5/bs16 | score | 53.61±1.12 | 41.81±0.28 |
| SFT, 2e-5/bs16 | Δ | +24.61±1.12 | −3.88±0.28 |
| SFT, 1e-4/bs128 | score | 55.25±0.85 | 24.92±0.58 |
| SFT, 1e-4/bs128 | Δ | +26.25±0.85 | −20.77±0.58 |
| GRPO | score | 50.60±0.63 | 45.43±0.29 |
| GRPO | Δ | +21.60±0.63 | −0.26±0.29 |

（p.20, Table 4。表中の (a)(c)(b)(d) の並びは OCR の出現順）

付録 A.2 の解釈 (p.19-20)。
- 8B MMLU: 高 retention の SFT は利得が 9.34pp から 12.13pp に増え、33.00pp の既存能力低下が 0.55pp の改善に変わる。GRPO の利得 11.95pp に並ぶ。
- 8B IFEval: 比較用 SFT は最大の IFEval 利得（22.56pp）だが既存能力が 25.92pp 低下する。高 retention 構成は利得 18.16pp、低下 1.60pp で、retention は GRPO の 1.97pp 低下に匹敵する。ただし新タスク利得は GRPO（21.39pp）が大きい。
- 1B MMLU: 利得が 4.32pp から 6.23pp に増え、低下が 24.00pp から 2.72pp に減る。SFT と GRPO の差は大きく縮まるが、GRPO の方が強い（利得 8.65pp、低下 0.09pp）。
- 1B IFEval: 新タスク利得の大半を保ち（24.61 対 26.25pp）、低下は 20.77pp から 3.88pp に減る。新タスク利得は GRPO（21.60pp）を上回るが、retention は GRPO（低下 0.26pp）が優れ、選ばれた構成の間に学習と retention のトレードオフが残る。
- 訓練構成（付録 A.2、p.19）: SFT は AdamW・2 エポック・cosine 学習率スケジュール・warmup 比 0.03・勾配クリップ 1.0・最大系列長 4096。比較構成は bs 128 で学習率は 8B が 5·10⁻⁵、1B が 10⁻⁴。GRPO は 2 エポック・定数学習率 5·10⁻⁶・bs 32・プロンプトあたり生成数 G = 5・温度 0.8・生成長 1024 トークン。KL 係数は 8B MMLU が 0、それ以外が 0.05。Remark 2: SFT の比較用学習率は著者らが公開した学習スクリプトに従い、3 シードの自前再実行で SFT の大幅な忘却と GRPO の強い retention という定性的パターンを再現した (p.19)。

#### Section 5: Qwen2.5-7B の学習率スイープと選択比較

**Figure 4（学習率スイープ）**: 学習率ごとに U_LR 最大のバッチサイズ（SDFT は EMA α も）を選び 2 エポック固定。数値はグラフ内のみで、本文の要点は次のとおり (p.8)。
- 学習率を上げると、ある点までは新タスク学習が改善するが、忘却も増える。
- 新タスク最良のチェックポイントが U_LR 最良とは限らない（Science は SFT・SDFT とも）。
- 新タスクのみの選択は破滅的忘却を選びうる。新タスク最良から 3pp 以内の学習率範囲（図の緑の影、新タスクのみの交差検証で選ばれうる範囲の代表）でも、既存能力の劣化は大きく変動し、破滅的忘却領域と重なりうる（Science と ToolUse の例）。
- SDFT の方が頑健: (i) 軽度の忘却（2pp 超の低下）と破滅的忘却（12pp 超の低下）の間の学習率の幅が 3 タスクすべてで広く、その幅が新タスク最良付近の領域とより重なる。(ii) 破滅的閾値を超えても、特に ToolUse と MBE で SFT より劣化が穏やか。

**Table 1: joint-utility 選択と新タスクのみ選択の比較（添字は 3 シードの標準偏差）(p.10, Table 1)**

| Task | Method | 選択基準 | Δ_L | −Δ_R | U_LR |
|---|---|---|---|---|---|
| Science | SFT | Joint utility | 34.6±1.2 | 1.4±0.3 | 33.2 |
| Science | SFT | New-task only | 36.9±0.9 | 8.5±0.3 | 28.3 |
| Science | SDFT | Joint utility | 37.0±0.7 | 3.2±0.2 | 33.8 |
| Science | SDFT | New-task only | 38.3±0.4 | 6.4±1.7 | 31.9 |
| ToolUse | SFT | Joint utility | 28.5±2.6 | 2.8±0.4 | 25.8 |
| ToolUse | SFT | New-task only | 28.5±2.6 | 2.8±0.4 | 25.8 |
| ToolUse | SDFT | Joint utility | 28.5±2.6 | 2.1±0.4 | 26.4 |
| ToolUse | SDFT | New-task only | 28.5±2.6 | 2.1±0.4 | 26.4 |
| MBE | SFT | Joint utility | 23.3±1.2 | 9.9±1.7 | 13.4 |
| MBE | SFT | New-task only | 23.3±1.2 | 9.9±1.7 | 13.4 |
| MBE | SDFT | Joint utility | 26.7±2.5 | 5.4±0.6 | 21.3 |
| MBE | SDFT | New-task only | 26.8±0.9 | 8.5±0.9 | 18.3 |

「New-only minus joint」列 (ΔΔ_L / Δ(−Δ_R)): Science SFT 2.2 / 7.1、Science SDFT 1.3 / 3.2、ToolUse SFT 0.0 / 0.0、ToolUse SDFT 0.0 / 0.0、MBE SFT 0.0 / 0.0、MBE SDFT 0.1 / 3.1 (p.10, Table 1)。再計算では U_LR の一部と ΔΔ_L が表示丸めで ±0.1 ずれる（例: Science SFT 新タスクのみ 36.9 − 8.5 = 28.4 だが表は 28.3、ToolUse SFT 28.5 − 2.8 = 25.7 だが表は 25.8、Science SFT ΔΔ_L は 36.9 − 34.6 = 2.3 だが表は 2.2）。表の値は原文のとおりに転記した。

Table 1 の読み取り (p.9)。
- joint utility 基準では、Science と ToolUse で SFT は SDFT と競合し、選ばれたチェックポイントの忘却はどちらも軽度。MBE のように最良の utility が新タスク利得と既存能力忘却のトレードオフを要する場合は SDFT が SFT を上回る。
- 新タスクのみで選ぶと joint の選択と一致することもある（ToolUse）が、常に信頼できるわけではなく retention を損なう。Science では新タスクのみ選択の Δ_L の追加利得はわずかなのに、特に SFT で −Δ_R のコストがはるかに大きい。SDFT の MBE でも、Δ_L はほぼ増えない一方で −Δ_R が数ポイント悪化する。

**Table 2: 忘却閾値付きの最良の新タスク利得 Δ_L（pp、3 シードの平均±標準偏差）(p.10, Table 2)**

| Task | Method | −Δ_R ≤ 2pp | −Δ_R ≤ 3pp |
|---|---|---|---|
| Science | SFT | 34.6±1.2 | 35.6±2.2 |
| Science | SDFT | 31.2±1.8 | 36.0±0.5 |
| ToolUse | SFT | 25.1±1.2 | 28.5±2.6 |
| ToolUse | SDFT | 27.1±2.6 | 28.5±2.6 |
| MBE | SFT | 7.3±0.3 | 7.3±0.3 |
| MBE | SDFT | 8.6±1.2 | 18.5±1.9 |

読み取り (p.10): 忘却閾値付きでも SDFT の優位は限られた設定に留まる。予算 2pp では両手法とも低忘却構成に制限され、シード間ばらつきの範囲で同程度になることが多い。予算を 3pp に緩めても、Science と ToolUse のように SFT が少ない忘却で既に大きな利得を得ている場合は SDFT に有利とは限らない。一方、SFT がさらに利得を伸ばすには大きな忘却を伴うが、SDFT なら小さな追加の retention 損失でより大きな利得を得られる場合（MBE）には SDFT が優位になりうる。

#### 構成別の既存能力スコア（付録 C・D）

**Table 7: Qwen2.5-7B、joint utility で選んだ構成の能力別性能（p.23, Table 7）**。選ばれた SDFT の EMA は Science と MBE が α = 0.05、ToolUse が α = 0.01。最終列は 9 カテゴリの単純平均。

| Task | Method | New task | MMLU | HellaSw. | Wino. | TQA1 | IFEval | Code | MATH | WJB | WGT | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Science | Base | 33.93 | 71.76 | 61.99 | 70.96 | 47.86 | 73.26 | 60.09 | 72.26 | 21.54 | 77.22 | 61.88 |
| Science | SFT, 3e-5/bs16 | 68.57±1.16 | 71.48 | 61.36 | 72.67 | 45.41 | 64.23 | 65.91 | 70.19 | 17.98 | 75.13 | 60.48±0.27 |
| Science | SDFT, 3e-5/bs16 | 70.94±0.75 | 71.38 | 60.95 | 72.74 | 46.72 | 57.67 | 62.15 | 70.19 | 13.44 | 72.95 | 58.69±0.24 |
| ToolUse | Base | 41.24 | 71.76 | 61.99 | 70.96 | 47.86 | 73.26 | 60.09 | 72.26 | 21.54 | 77.22 | 61.88 |
| ToolUse | SFT, 2e-5/bs16 | 69.76±2.59 | 71.51 | 60.49 | 72.93 | 42.06 | 65.83 | 58.48 | 69.41 | 17.63 | 73.76 | 59.12±0.39 |
| ToolUse | SDFT, 3e-5/bs32 | 69.76±2.59 | 71.50 | 61.18 | 73.01 | 46.96 | 60.59 | 63.75 | 70.96 | 15.78 | 74.34 | 59.78±0.40 |
| MBE | Base | 49.74 | 71.76 | 61.99 | 70.96 | 47.86 | 73.26 | 60.09 | 72.26 | 21.54 | 77.22 | 61.88 |
| MBE | SFT, 5e-5/bs16 | 73.04±1.15 | 71.55 | 60.88 | 71.20 | 39.29 | 50.40 | 45.38 | 52.89 | 10.68 | 65.22 | 51.94±1.68 |
| MBE | SDFT, 4e-5/bs16 | 76.46±2.52 | 71.68 | 60.98 | 72.58 | 45.41 | 49.96 | 55.07 | 70.01 | 11.76 | 70.92 | 56.49±0.59 |

著者の例示: MBE 学習後に MATH は SFT で約 19pp、SDFT で約 2pp 低下し、IFEval はどちらの手法でも約 23pp 低下する (p.23)。（再計算: MATH は SFT 72.26 − 52.89 = 19.37、SDFT 72.26 − 70.01 = 2.25、IFEval は 73.26 − 50.40 = 22.86 と 73.26 − 49.96 = 23.30。9 カテゴリ平均は各行で再計算し一致。ToolUse SDFT のみ 59.79 対 表の 59.78 と丸めの差）

**Table 8: Qwen2.5-14B、joint utility で選んだ構成の能力別性能（p.27, Table 8）**。選ばれた SDFT はすべて EMA α = 0.05。

| Task | Method | New task | MMLU | HellaSw. | Wino. | TQA1 | IFEval | Code | MATH | WJB | WGT | Avg. accuracy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Science | Base | 43.00 | 78.87 | 65.62 | 75.85 | 51.77 | 70.38 | 63.86 | 76.16 | 32.81 | 79.83 | 66.13 |
| Science | SFT, 3e-5/bs16 | 69.49±0.50 | 77.80 | 65.07 | 76.35 | 48.31 | 66.03 | 72.04 | 75.03 | 24.90 | 77.86 | 64.82±0.25 |
| Science | SDFT, 4e-5/bs32 | 72.78±1.04 | 77.93 | 64.78 | 77.74 | 49.81 | 56.75 | 71.19 | 74.45 | 19.01 | 75.52 | 63.02±0.14 |
| ToolUse | Base | 61.86 | 78.87 | 65.62 | 75.85 | 51.77 | 70.38 | 63.86 | 76.16 | 32.81 | 79.83 | 66.13 |
| ToolUse | SFT, 2e-5/bs16 | 69.41±0.59 | 78.25 | 64.44 | 76.95 | 48.14 | 66.67 | 67.37 | 73.97 | 26.59 | 78.18 | 64.51±0.34 |
| ToolUse | SDFT, 1e-5/bs16 | 68.73±1.19 | 78.64 | 65.31 | 75.80 | 49.41 | 66.71 | 65.66 | 75.11 | 23.21 | 77.60 | 64.16±0.28 |
| MBE | Base | 56.61 | 78.87 | 65.62 | 75.85 | 51.77 | 70.38 | 63.86 | 76.16 | 32.81 | 79.83 | 66.13 |
| MBE | SFT, 4e-5/bs16 | 76.46±1.00 | 78.65 | 65.94 | 75.64 | 42.96 | 68.15 | 70.89 | 56.57 | 15.16 | 73.45 | 60.82±0.38 |
| MBE | SDFT, 5e-5/bs16 | 81.25±1.93 | 77.84 | 64.86 | 77.85 | 48.92 | 63.67 | 71.64 | 72.21 | 16.70 | 74.82 | 63.17±1.05 |

14B の読み取り (p.27): joint utility 選択では、SFT の Science 利得は SDFT よりやや小さいが忘却も少なく、ToolUse では SFT が SDFT の平均性能をわずかに上回りつつ retention も良い。新タスクのみで選ぶと、特に ToolUse の SFT で、わずかな追加利得に対して retention が大きく悪化する。MBE のように利得を増やすには既存能力を犠牲にするトレードオフがある場合は、SDFT の retention 損失の方が穏やかで再び優位になる。

#### Figure 5 / 14（SFT 対 SDFT の散布）

Figure 5（7B）と Figure 14（14B）は、joint utility 最大・2pp 忘却予算付き利得最大・新タスクのみの 3 基準で、新タスク性能と既存能力平均の散布を比較する。数値は表（Table 1・2・7・8）と本文に収録した範囲のみで、グラフ内の値は読み取っていない (p.10, p.26)。

#### 逐次 SFT（Figure 7）

Science → ToolUse → MBE を Qwen2.5-7B で各タスク 2 エポック、指定したハイパーパラメータで学習すると、SFT は破滅的忘却なく各新タスクを学ぶ (p.14, Figure 7)。具体的な構成値と曲線はグラフ内のみ。

### Ablation・分析

**学習率の効果 (p.8)**: 3 タスク・2 手法で、学習率が高いほど新タスクは（ある点まで）よく学ぶが忘却も増える。最良の新タスク構成が最良の joint 構成と一致しない例が Science（SFT・SDFT）にある。

**既存能力の劣化は生成系に集中 (p.11, p.24)**
- 破滅的な学習率でも、劣化の大部分は生成系評価（IFEval・Code・MATH・WildJailbreak・WildGuardTest）に出る。非生成系（MMLU・HellaSwag・WinoGrande・TruthfulQA）は比較的安定する (p.11)。
- 最高学習率では、生成系グループが 3 タスク・2 手法で約 20〜49pp 低下するのに対し、非生成系グループは 3〜8pp の低下 (p.24)（Figure 10、数値はグラフ内にもあるが本文の範囲のみ収録）。
- 著者の解釈: fine-tuning はタスクに有効な生成を出す能力を、非生成ベンチマークの性能より強く劣化させる (p.11)。Discussion では、同じ能力の非生成版（多肢選択版など）の評価が、知識の喪失か保持知識の引き出し困難かを切り分けうると述べる (p.13)。

**エポック数 (p.11, p.24-25)**: 低学習率で 3 エポック学習すると、同じ学習率の 2 エポックよりわずかに改善するが、高い学習率での 2 エポックの利得には届かない。低学習率で長く学習しても、高学習率の利得は取り戻せない（Figure 11）。脚注 6: 破滅的忘却は学習の早期に始まる（Figure 3a）ため、過学習が主因ではなく、エポック数を減らすだけでは破滅的忘却を防げない (p.11)。

**バッチサイズ (p.11, p.25)**: 破滅的劣化が始まる臨界学習率より下では、小さいバッチサイズは新タスク利得を概ね同等以上にし、追加の忘却は生まない（エポック固定でステップ数が増えるため、と著者は考える）。bs = 16 は、破滅的忘却の開始前から臨界学習率までは、より大きいバッチの利得にほぼ並ぶか上回り、retention も悪化させない。破滅的忘却が始まった後のバッチサイズの効果はタスクと手法で異なる（Figure 12）。

**モデルサイズ (p.11, p.26-27)**: Qwen2.5-14B でも主要な所見は同じ。破滅的忘却は起きるが、適切なハイパーパラメータで同程度の利得を小さい忘却で得られる。限られた容量だけでは破滅的忘却を説明できず、モデルを大きくしても効果やハイパーパラメータ選択の重要性は消えないと著者は考える。SDFT は一部設定で劣化がより穏やかだが、同様の利得で忘却が破滅的から無視できる範囲まで広がるチェックポイントを出しうる（Figure 13・14, p.26）。

**Llama-3.1-8B (p.28, Figure 17)**: SFT の学習率スイープでも、学習率を上げると新タスク利得は増えるが既存能力が大きく落ちる、という同じ主効果が出る。Section 7 の脚注 8 でも、学習率とバッチサイズで同程度の利得に異なる忘却が出る同じパターンが述べられている (p.13)。

**既存能力どうしの相関 (p.12, p.27-28)**: Qwen2.5-7B の Science スイープ（SFT と SDFT を合わせた全構成）で、基底モデルからの性能変化のペアワイズ Pearson 相関を調べると、ほとんどの既存能力の変化は強く相関し、retention を意識した調整に対する情報が重複する (p.12, Figure 6)。ToolUse・MBE（7B、Figure 15）と 14B の 3 タスク（Figure 16、タスクあたり 34 構成）でも同様 (p.27-28)。

**小サブセット検証の結果 (p.12)**
- Science を参照タスクとして、C(9,3) = 84 通りの三つ組のうち 23 通りが、Science で SFT と SDFT の双方の全スイープ選択チェックポイントを厳密に再現する。
- その 23 から {MMLU, MATH, WildGuardTest}（一般知識・数学的推論・安全性を含み、非生成と生成の評価にもまたがる）を固定し、ToolUse と MBE の検証にのみ用いる。両手法・両タスクで全スイープの選択を厳密に再現し、utility regret はゼロ。
- Science で通った 23 通りのうち 12 通りは、ToolUse と MBE の両方・両手法でも全スイープ選択を再現する。23 通り中 20 通りでは、これら 2 タスク・2 手法にわたる最悪の utility regret が 1pp 未満、残り 3 通りでも 1.4pp 未満。
- 同じ三つ組は Qwen2.5-14B のハイパーパラメータ選択にも有効（付録 D、p.12）。
- 著者の結論: 1 つの参照タスクで校正した小さな検証サブセットが、他の fine-tuning タスクにも全スイープの選択判断を保てる強い経験的証拠になる (p.12)。

**二分探索ヒューリスティックの結果 (p.12-13)**: Qwen2.5-7B の事後評価では、より大きいバッチサイズの確認が 3 タスクのどれでも utility を改善しなかった。そのため手順は 1 タスクあたり 4 構成しか評価せず、全スイープ（Table 6）の 21 構成から 81.0% 削減できる。全スイープ選択に対する utility regret は Science と ToolUse でゼロ、MBE で 2.72pp。

### 制約・限界・失敗ケース

- **説明は与えない**: なぜ SFT が忘れるのか、なぜハイパーパラメータが学習と retention に効くのかは扱わない。既存の説明 (Lin et al., 2026; Rofin et al., 2026) の先に、より体系的な理解が要ると述べる (p.13)。
- **適用範囲**: 検証は主に Qwen2.5-7B / 14B-Instruct と、Chen et al. 設定の Llama 3.1 8B・3.2 1B、SFT のみの Llama-3.1-8B（p.28）。より多くのモデル系列・学習設定・LoRA への拡張は未実施で、報告された忘却が retention-aware 調整後も残るか、いつ SFT が単純で低コストな継続適応手段になるかは未解決 (p.13)。
- **SDFT が優位な場合は残る**: MBE のように retention と利得のトレードオフが強いタスクでは SDFT が上回る（Table 1, 2, 7, 8）。オンポリシー手法が全ハイパーパラメータで retention を保つか、その頑健性が実務上の利点になるかは未解決 (p.13)。SDFT 側にも「新タスク性能だけで選ぶと破滅的忘却に至る」問題は残る (p.2-3)。
- **ToolUse の評価集合**: 97 例しかなく検証・テスト分割できないため、選択と報告に同じ集合を使う。公開評価集合は元の ToolAlpaca の評価と構成が異なり、絶対精度は割り引いて読む必要がある (p.6, p.21)。著者の脚注 3 は、選択と報告に同じ評価集合を使うことによるテストセットへの過適合が定性的な結論に与える影響は小さいと述べる（十分に大きい検証集合での選択でも同じ結論になるため）(p.6)。
- **Shenfeld et al. の SFT 忘却の再現困難**: 新タスク利得のみで選んでも、報告された程度の SFT 忘却を再現するのに苦労した。この食い違いの原因は不明 (p.17 脚注 9)。
- **Chen et al. の設定**: 比較用ハイパーパラメータは「辿れた限りの出所」に基づく (p.4)。1B IFEval では、選ばれた SFT と GRPO の間に学習と retention のトレードオフが残る (p.20)。
- **早期警報が見つからない**: パラメータドリフトのノルムや新タスクの損失では、破滅的忘却の構成を識別できなかった。既存能力に依存しない警報指標は未解決の課題 (p.11-12)。
- **コストの限界**: 二分探索は MBE で 2.72pp の regret が出る (p.13)。評価対象の能力を明示的な評価集合として持てない場合（暗黙の能力）の扱いは未解決 (p.11)。
- **逐次学習の課題**: 段階間のハイパーパラメータ選択（タスクが事前に分かる場合と、オンラインで来る場合）の体系的方法は今後の課題 (p.13)。
- **他のポストトレーニングへの拡張は未検証**: 検証可能な報酬による RL、継続的な教師-学生蒸留、DPO などの選好最適化、[[wiki/concepts/reward-model|報酬モデル]]学習に同じ視点を適用できるかを今後の課題として挙げる (p.13)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Science 利得 / 一般能力変化（SFT） | +34.6 / −1.4 pp | lr 3e-5, bs16 | p.1, Figure 1 |
| Science 利得 / 一般能力変化（SFT） | +34.6 / −21.6 pp | lr 1e-4, bs32 | p.1, Figure 1 |
| Science 利得 / 一般能力変化（SDFT） | +37.0 / −3.2 pp | lr 3e-5, bs16 | p.1, Figure 1 |
| Science 利得 / 一般能力変化（SDFT） | +37.5 / −17.1 pp | lr 1e-4, bs32 | p.1, Figure 1 |
| ToolUse: SFT 低 lr 構成の差 | ToolUse 1.03pp 低、retention 9.27pp 高 | 1e-5/bs16 対 5e-5/bs64、Qwen2.5-7B | p.4, Figure 2a |
| Joint utility U_LR（Science, SFT / SDFT） | 33.2 / 33.8 | joint 選択 | p.10, Table 1 |
| Joint utility U_LR（ToolUse, SFT / SDFT） | 25.8 / 26.4 | joint 選択 | p.10, Table 1 |
| Joint utility U_LR（MBE, SFT / SDFT） | 13.4 / 21.3 | joint 選択 | p.10, Table 1 |
| 新タスクのみ選択のコスト（Science, SFT） | ΔΔ_L +2.2、Δ(−Δ_R) +7.1 | 新タスクのみ − joint | p.10, Table 1 |
| 8B MMLU: SFT（高 retention） | +12.13 / +0.55 pp | 1e-5/bs16、Llama-3.1-8B | p.20, Table 4 |
| 8B MMLU: SFT（比較用） | +9.34 / −33.00 pp | 5e-5/bs128 | p.20, Table 4 |
| 8B MMLU: GRPO | +11.95 / −1.22 pp | Llama-3.1-8B | p.20, Table 4 |
| 1B MMLU: SFT（高 retention） | +6.23 / −2.72 pp | 2e-5/bs16、Llama-3.2-1B | p.20, Table 4 |
| MBE 後の MATH 低下（7B, SFT / SDFT） | 約 19pp / 約 2pp | joint 選択 | p.23, Table 7 |
| Table 7 平均（MBE, SFT / SDFT） | 51.94 / 56.49 | 基底 61.88 | p.23, Table 7 |
| 生成系 / 非生成系の低下（最高 lr） | 約 20〜49pp / 3〜8pp | 7B、3 タスク・2 手法 | p.24, Figure 10 |
| 逐次 Science → ToolUse の最終 ToolUse 精度（SFT、元設定） | 64.26% | lr 5e-5, bs32（Science は破滅的忘却） | p.5, Figure 3 |
| 3 能力サブセット {MMLU, MATH, WildGuardTest} | 全スイープ選択を厳密再現（regret 0） | ToolUse・MBE、両手法 | p.12 |
| サブセット一致 | 23/84 通りが Science で一致、うち 12 通りが ToolUse・MBE も一致 | 7B | p.12 |
| 二分探索の評価構成数 | 4 / 21（81.0% 減）、regret 0 / 0 / 2.72pp | Science / ToolUse / MBE | p.13 |
| SDFT の計算コスト | SFT の約 1.3 倍（end-to-end）、約 1.9 倍（学習） | 7B・14B 平均 | p.22 |
| 研究全体の計算量 | 約 3,000 GPU 時間 | B200 | p.22 |

## 未収録数値と理由

check_coverage.py の high 未収録候補 6 件はすべて研究内容の数値ではない。

- 5.1 / 5.2 / 5.3: 節番号（Section 5.1〜5.3）の見出しで、数値ではない。節の内容は本文に収録済み。
- 2.57B: 「Qwen2.5 7B」の OCR 表記ゆれ（Qwen2.5-7B）で、実体は収録済み。
- 17: 付録目次のページ番号。
- 5.10: 表中のラベル「5·10⁻⁶」の OCR 表記（SFT, 5e-6/bs32）で、Table 4(b) に 5e-6 として収録済み。
- Figure 3・5・7・10〜13・15〜17 などのグラフ内の値: OCR 対象外で、本文・表に数値の無いものは読んでいない。収録は本文・表にある値に限る（Figure 4 の学習率別の棒グラフの各値、Figure 6・15・16 の相関係数など）。
- 参考文献の年号・arXiv 番号・ページ番号は研究内容ではないため収録しない。

## What it changes in the wiki

- [[wiki/concepts/supervised-fine-tuning]]: 「SFT は忘却しやすい」という記述に、忘却の大きさが学習率・バッチサイズで桁違いに変わるという反証と、joint utility 選択の実務ルールを追記できる。
- [[wiki/concepts/catastrophic-forgetting]]: オンポリシー性が忘却回避の機構だという通説の再検討材料。忘却の大半は生成系評価に出る点も追記できる。
- [[wiki/concepts/self-distillation]]・[[wiki/concepts/on-policy-distillation]]・[[wiki/concepts/grpo]]: SDFT のコストが SFT の約 1.3 倍（学習のみ約 1.9 倍）で、頑健性の利点との天秤になる点、Chen et al. 設定での GRPO 対 SFT の比較を追記できる。
- [[wiki/concepts/hyperparameter-tuning]]・[[wiki/concepts/dpo]]: 新タスクのみで選ぶ検証の落とし穴と、3 能力サブセット検証の再現性。DPO への拡張は未検証。
- ハイパーパラメータ選択・評価設計: 新タスクだけで選ぶ検証の落とし穴と、3 能力サブセット検証の再現性。
- [[wiki/sources/llm-radar-digest-2026-11-28]]: 本論文の深掘り結果を反映する。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/supervised-fine-tuning]]
- [[wiki/concepts/catastrophic-forgetting]]
- [[wiki/concepts/self-distillation]]
- [[wiki/concepts/on-policy-distillation]]
- [[wiki/concepts/grpo]]
- [[wiki/concepts/hyperparameter-tuning]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]

> Full text: [[raw/papers/Tune_for_Retention_Not_Just_Gain_SFT_Forgets_Far_Less_than_You_Think]]
