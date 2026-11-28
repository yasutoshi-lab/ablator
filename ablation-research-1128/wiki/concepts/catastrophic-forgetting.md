---
type: concept
created: 2026-04-14
updated: 2026-11-01
sources: [wiki/sources/llm-gen-distribution-repo, wiki/sources/reasoning-preserving-fine-tuning-of-post-rl-llms-with-null-basis-lora, wiki/sources/a-deafening-silence-catastrophic-forgetting-lives-in-the-output-embeddings-of-tokens-the-data-never-speaks, wiki/sources/training-foundation-models-with-a-single-algorithm, wiki/sources/upcycling-language-models-for-multiple-specialized-domains, wiki/sources/surprise-alone-learns-lies-evidence-gated-continual-learning-for-llms-from-streaming-claims, wiki/sources/preserving-utility-in-continual-llm-unlearning-via-orthogonal-projections]
tags: [llm, fine-tuning, catastrophic-forgetting, continual-learning, domain-adaptation, regularization, lora, null-space, post-rl, paper]
confidence: high
---

# 破滅的忘却（Catastrophic Forgetting）

## 定義

ニューラルネットワークを新しいタスクやドメインのデータで再学習（ファインチューニング）した際に、以前に学習した能力や知識が急激に失われる現象。LLMの文脈では、ドメイン特化 SFT によって汎用言語能力・一般知識が劣化することを指す。

英語文献では "Catastrophic Forgetting" または "Catastrophic Interference" と表記される（McCloskey & Cohen, 1989 が原典）。

## なぜ重要か

LLMのファインチューニングは常にトレードオフを内包する。特定ドメインへの適応を進めるほど、**元のモデルが持っていた汎用能力が上書きされるリスク**が高まる。この現象を制御できなければ：

- ドメイン外の質問への回答品質が著しく低下する
- 指示追従能力（Instruction Following）が失われる
- モデルが実用に耐えなくなる

## LLMにおける発生パターン

### 1. 全パラメータ更新（Full Fine-tuning）での高リスク

すべての重みが更新されるため、事前学習で形成された汎用表現が上書きされやすい。[[wiki/concepts/full-parameter-fine-tuning]] では特に注意が必要。

> 「Perplexityが悪化する」のはCFの症状のひとつ。[[wiki/concepts/llm-evaluation-metrics]] において Perplexity の SFT後悪化として記録されている。

### 2. LoRA での軽減

アダプタ層のみを更新し、ベースモデルの重みを凍結するため、CFのリスクが大幅に低下する。ただし rank が大きすぎると間接的な干渉が生じうる。[[wiki/concepts/lora]] を参照。

> ⚠️ **RL 後のモデルでは LoRA でも推論がほぼ全滅しうる**（次項 4 を参照）。「LoRA なら安全」は一般則ではない。

### 3. 継続事前学習（CPT）との関係

ドメインコーパスでの継続的な事前学習中にも発生する。[[wiki/concepts/continual-pretraining]] では、一般語彙の損失を抑えながらドメイン知識を注入するバランスが課題になる。

### 4. RL 後の LoRA-SFT による推論崩壊（2026-09-24 追記）

[[wiki/concepts/grpo]] などの RL post-training で得た推論力は、その後の SFT で特に壊れやすい。[[wiki/sources/reasoning-preserving-fine-tuning-of-post-rl-llms-with-null-basis-lora]] の実測（GRPO 済み Qwen2.5-3B / 1.5B に commonsense 8 種＋ToolUse を別々に SFT）:

- Vanilla LoRA は下流タスクでは最良級だが、アンカー推論精度は Pre-SFT 0.638 → 0.139（3B）、0.801 → 0.167（1.5B）（9 チェックポイント平均。ToolUse を除く 8 タスク平均なら本文の 8.3% / 9.4%）。3B の PIQA 後は 0.000（同論文 p.7, Table 2）
- 未見の数学ベンチにも波及し、3B では SFT の対象が数学でないのに GSM8K が 0.842 → 0.000 になる（p.8, Table 3）
- ToolUse 後だけは推論が比較的残る（0.582 / 0.750）。崩れ方は下流タスクに依存する（p.7）
- 定性例では、Vanilla LoRA 後のモデルが導出なしに最終回答の形式だけを出して誤答する（p.25-27）

## 検出方法

### 語彙確率質量による検出（llm-gen-distribution 方式）

| カテゴリ | SFT前 | SFT後 | 解釈 |
|---|---|---|---|
| 専門用語確率質量 | 低 | **高** | ドメイン特化が成功 |
| 一般用語確率質量 | 標準 | **低下** | Catastrophic Forgetting の兆候 |
| 一般用語確率質量 | 標準 | 維持 | CF 回避に成功 |

→ 概念詳細：[[wiki/concepts/vocabulary-probability-mass]]

### エントロピーによる検出

ドメイン外プロンプトへの平均エントロピーが SFT 後に増加していれば、そのドメインでの確信度が低下している（CF の可能性）。

→ 概念詳細：[[wiki/concepts/generation-entropy]]

### 伝統的指標による検出

- Perplexity の増加（汎用コーパスで評価）
- MMLU 等のベンチマークスコアの低下
- Instruction Following 率の低下

## 防止戦略

### 1. パラメータ効率的ファインチューニング（PEFT）

LoRA / QLoRA でアダプタ層のみを更新し、ベースモデルの知識を保護する。最も実践的で汎用的な対策。

### 2. リプレイ（Experience Replay）

ファインチューニングデータに汎用コーパスのサンプルを混入させることで、既存知識の維持を促す。

- 実測の注意（2026-09-24 追記）: NB-LoRA 論文のベースライン「LoRA＋推論トレースの小さなリプレイバッファ」は、平均では推論をある程度保つ（3B 0.609）が、タスクによってぶれが大きく、1.5B では SocialIQA 後 0.388・ToolUse 後 0.262 と 40 ポイント超落ちるタスクがあった（[[wiki/sources/reasoning-preserving-fine-tuning-of-post-rl-llms-with-null-basis-lora]] p.7-8, Table 2）
- 用語の注意: [[wiki/concepts/experience-replay]] は RL のロールアウト再利用（学習効率化）を扱うページで、ここでいう忘却防止のリプレイとは文脈が違う

### 3. Elastic Weight Consolidation（EWC）

事前学習タスクにとって重要なパラメータを特定し、それらの変化に正則化ペナルティを課す手法（Kirkpatrick et al., 2017）。

### 4. 学習率の慎重な選択

高い学習率はCFを加速する。LLMのファインチューニングでは通常 1e-5〜5e-5 程度の小さな学習率が推奨される。

### 5. データ混合比率の調整

専門ドメインデータと汎用データの混合比率を調整し、汎用能力を維持しながらドメイン知識を注入する。

### 6. On-Policy Cross-Stage Distillation（GLM-5 方式）

多段階 RL パイプライン（Reasoning RL → Agentic RL → General RL）の各ステージを順に適用すると、後続ステージが前ステージの能力を劣化させる「累積 CF」が起きる。GLM-5 ([[wiki/sources/glm-5-tech-report]]) はこれをポストトレーニングの最終段階で解消する：

1. 各先行ステージの最終チェックポイントを**教師モデル群**として保持
2. GRPO ロスのアドバンテージ項を「学生と教師の対数確率差」に置き換え：
   $$\hat{A}_{i,t} = \text{sg}\left[\log\frac{\pi_{\theta_{\text{teacher}}}^{\text{infer}}(y_{i,t}|x, y_{i,<t})}{\pi_{\theta}^{\text{train}}(y_{i,t}|x, y_{i,<t})}\right]$$
3. グループサイズを G=1 に縮小（アドバンテージが「教師との差」で直接計算できるため複数サンプリング不要）
4. 先行ステージの訓練データを適切な割合で混合して蒸留

PEFT や EWC と比べて「既に学習済みの能力を持つ複数の教師から同時に復元する」点が特徴。多段階 RL を採用する大規模モデルの post-training に適用しやすい。

### 7. 零空間制約（NSCL / NB-LoRA, 2026-09-24 追記）

「保護したい能力のデータ上で、各層の出力を変えない」という線形制約 $H\Delta W^\top=0$ として忘却防止を定式化する系統。$H$ は保護対象（例: 推論トレース）の入力隠れ状態で、更新をその近似零空間に閉じ込める（[[wiki/sources/reasoning-preserving-fine-tuning-of-post-rl-llms-with-null-basis-lora]]）。

| 手法 | 制約の入れ方 | 推論保持（3B / 1.5B） | 下流タスク平均（3B / 1.5B） |
|---|---|---|---|
| NSCL | 全パラメータ更新＋毎ステップ勾配を零空間へ射影 | 0.633 / 0.788 | 0.839 / 0.721 |
| NB-LoRA | LoRA の $A$ を零空間基底で再パラメータ化（射影は学習前の 1 回） | 0.632 / 0.800 | 0.846 / 0.792 |

（同論文 p.7, Table 2。Pre-SFT の推論は 63.8% / 80.1%）

- NB-LoRA は NSCL と同等の保持を、3B で 6.3 倍速く・ピークメモリ 2.1 分の 1・学習パラメータ 13.1M vs 1,811.9M で達成した（p.8, Figure 4）
- 1.5B では NSCL が ToolUse を学べず（0.065）下流平均が落ちるのに対し、NB-LoRA は 0.629 を保つ（p.7）
- EWC が「重要なパラメータの変化にペナルティ」をかけるのに対し、こちらは「保護データ上の出力が変わらない方向」だけに更新を許す、という違いがある
- 限界: 零空間は保護を重ねるほど縮む有限の資源で、検証は 2 段の逐次適応まで。アンカー（保護データ）から離れた推論分布でも効くかは未検証（p.18-20）

### 8. 忘却の局在: 出力埋め込みの露出不足行（2026-10-11 追記）

[[wiki/sources/a-deafening-silence-catastrophic-forgetting-lives-in-the-output-embeddings-of-tokens-the-data-never-speaks]] は、元データに触れない data-free 継続事前学習の忘却を、パラメータ群を学習中だけ事前学習時の値に固定する「因果シェア」測定で調べている。

- 忘却は、新コーパスにほとんど現れないトークンの出力埋め込み（unembedding の行）に局在し、5 つの安定設定で 31.3〜51.0% を占める。同じ √v̂ 帯域の本体はほぼ不活性だった。
- 機構は、出現しないトークンの行が softmax から一方向の小さな勾配を受け続け、Adam の √v̂ 正規化がそれをフルサイズの更新に増幅する、というもの。初期 attention・下位層・FFN など相関指標に基づく局在研究が割れていた点は、語彙欠乏がサイトを決める、という整理で説明される。
- 出力射影の param group だけ Adam の ε を 1×10^-4 に上げると、安定な 7 設定（8 設定中）で忘却が 39.4〜67.9% 減り、目標ドメインの学習は損なわれない。出力ヘッドを解放した LoRA では忘却が 23 倍に増え、ε で 91.1% 打ち消される。学習後にドリフト行を編集する回復は最大 +4.6% にとどまる。
- 検証は Pythia・Qwen2.5-0.5B・TinyLlama・OLMo-2-1B など 160M〜12B で、ε の感度は一部チェックポイントのみ。Muon での挙動は範囲外。

## バリアント・関連概念

- **Forward Transfer**：新タスクの学習が後続タスクの学習を助ける方向の転移
- **Backward Transfer**（CF）：新タスクの学習が以前のタスクを劣化させる方向の干渉
- **Continual Learning**：CFを起こさずに逐次的に新タスクを学習し続けるための研究分野全体
- **データ混合による保持（unified training）**: midtraining 混合比を上げると held-out 事前学習損失は改善するが、数学 RL の精度・カバレッジはトレードオフになる（[[wiki/sources/training-foundation-models-with-a-single-algorithm]]、p.9-10）。→ [[wiki/concepts/unified-likelihood-training]]
- **ドメイン別エキスパートの分離（DS-Upcycling）**: MLP を汎用エキスパート＋ドメイン別コピーに拡張し、各ドメイン適応時はそのドメインのエキスパートとルータだけを更新して他を凍結する。Llama-3.1-8B・Qwen-3-8B で専門 2 ドメインと汎用の平均が比較手法中最高。代償は保持パラメータ総量がドメイン数に比例して増えること（[[wiki/sources/upcycling-language-models-for-multiple-specialized-domains]]、p.5, p.9）。
- **継続アンラーニングでの有用性保持（COP）**: 各更新の勾配を過去の忘却集合の活性部分空間の直交補空間へ射影する。TOFU の Llama-3.2-1B で GA の最終要求時点の MU が 0.159 → 0.461（[[wiki/sources/preserving-utility-in-continual-llm-unlearning-via-orthogonal-projections]]、p.7, Table 1）。→ [[wiki/concepts/machine-unlearning]]
- **驚きによる選択は嘘を吸収する（継続学習）**: NLL が高い入力で学習対象を選ぶと、Qwen2.5-1.5B はストリーム中の嘘の 84-93% を学習後に主張する。検証者キーで除けるが、安全性は judge の精度に従い、実 judge は正当な更新も 60-70% 拒否した（[[wiki/sources/surprise-alone-learns-lies-evidence-gated-continual-learning-for-llms-from-streaming-claims]]、p.7-14）。

## 関連

- [[wiki/concepts/vocabulary-probability-mass]] — CF を確率質量で直接測定する手法
- [[wiki/concepts/generation-entropy]] — CF をエントロピー変化で検出する手法
- [[wiki/concepts/lora]] — CF リスクを低減するパラメータ効率的ファインチューニング
- [[wiki/concepts/full-parameter-fine-tuning]] — CF リスクが最も高いファインチューニング形式
- [[wiki/concepts/continual-pretraining]] — CPT における CF 制御の課題
- [[wiki/concepts/instruction-tuning]] — SFT によるCF発生の典型的文脈
- [[wiki/concepts/llm-evaluation-metrics]] — Perplexity 悪化としてCFが現れる
- [[wiki/entities/llm-gen-distribution]] — CF検出のための評価ツール実装
- [[wiki/sources/glm-5-tech-report]] — On-Policy Cross-Stage Distillation（多段階 RL での CF 防止手法）の出典
- [[wiki/sources/reasoning-preserving-fine-tuning-of-post-rl-llms-with-null-basis-lora]] — RL 後の LoRA-SFT による推論崩壊と零空間制約（NB-LoRA / NSCL）の比較
- [[wiki/concepts/lora-advanced-variants]] — NB-LoRA（制約付き LoRA）
- [[wiki/concepts/grpo]] — 推論力を与える RL post-training
- [[wiki/concepts/orthogonal-fine-tuning]] — 構造的制約で既存能力を守る別系統の PEFT
- [[wiki/sources/the-grokked-illusion-true-equilibrium-mitigates-catastrophic-forgetting]] — 破滅的忘却を扱う別の論文
- [[wiki/sources/a-deafening-silence-catastrophic-forgetting-lives-in-the-output-embeddings-of-tokens-the-data-never-speaks]] — data-free 継続事前学習の忘却が出力埋め込みの露出不足行に局在するという因果的証拠
- [[wiki/sources/training-foundation-models-with-a-single-algorithm]] / [[wiki/sources/upcycling-language-models-for-multiple-specialized-domains]] / [[wiki/sources/surprise-alone-learns-lies-evidence-gated-continual-learning-for-llms-from-streaming-claims]] / [[wiki/sources/preserving-utility-in-continual-llm-unlearning-via-orthogonal-projections]] — 2026-11-01 追記: データ混合・エキスパート分離・継続アンラーニング・継続学習の嘘吸収
- [[wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think]] — 2026-11-28 追記: 「オンポリシー学習が忘却回避の機構」という通説への反証。SFT でもハイパーパラメータ選択次第で忘却は小さくなり、劣化は生成系評価に集中する。安全系（WildJailbreak）も MBE の SFT で低下しうる
- [[wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift]] — 2026-11-28 追記。ED の in-domain RLVR 適応で源ドメイン（AIDA）が 2.0〜5.8 点低下。蒸留は最大 1.4 点にとどまる（Table 17）
- [[wiki/sources/when-skills-fail-to-compose-compatibility-and-retention-in-language-models]] — 2026-11-28 追記: soft-prompt スキル（20 行・合成タスク）の plain 修復は編集スキルを単体で 0.9〜23.0% まで壊し、rehearsal を加えると 88.9〜99.0% に保てるが、未見 partner への転移は 10.4%。元タスク保持が全文脈での保持を意味しない例（スコープは Qwen2.5 / Gemma-3 の小型モデル）。

## 2026-11-28 追記: 忘却は重みの移動量でなく出力埋め込みのドリフトに従う（Teaching Time）

動画検索用 MLLM 埋め込み（Qwen3-VL-Embedding-8B）を時間感度へ適応する研究で、general 性能の劣化は重みの移動量とは負の相関（r=−0.47）、出力埋め込みのドリフトとは強い正の相関（r=0.92）を示した。出力をベース近傍に保つ keep loss は TARA レシピの general を 44.8 から 57.8 に戻し、WiSE-FT と同じ点に 1 回の学習で届く。検証は埋め込み検索のみで、SFT 一般への転用は未確認。詳細: [[wiki/sources/teaching-time-without-losing-general-retrieval-adapting-multimodal-embeddings-for-time-sensitive-video-retrieval]]
