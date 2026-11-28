---
type: concept
created: 2026-04-08
updated: 2026-11-28
sources: [wiki/sources/intro-to-large-language-models, wiki/sources/intro-to-large-language-models-ii, wiki/sources/finetuning-cookbook, wiki/sources/synthetic-persona-pretraining-alignment-from-token-zero, wiki/sources/shallowdefend-harnessing-shallow-safety-alignment-for-multi-turn-defender]
tags: [safety, rlhf, llm, ethics, dpo, preference-tuning, instruction-tuning, paper]
confidence: high
---

# アライメント

## 定義

大規模言語モデルの動作が人間にとって有益で、誠実で、安全になるよう調整するプロセス。生のLLMは最も確率の高い次のトークンを予測するよう訓練されており、これはそのままでは人間の価値観や意図と一致しない。アライメントはそのギャップを埋める。

[[wiki/entities/anthropic]] の **HHH フレームワーク**は3つのアライメント基準を定義する：
- **Helpful（有益）** — 統計的に確率の高いテキストを生成するだけでなく、ユーザーの指示に従い意図を推測する
- **Honest（誠実）** — 捏造された情報（幻覚）の生成を避け、不確実性を認める
- **Harmless（無害）** — 有害なリクエストを拒否し、学習データのバイアスを再現しない

## 重要性

アライメントなしでは、LLMは確からしく聞こえるが事実的に誤った情報（幻覚）を生成し、学習コーパスに含まれる社会的バイアス（性別・人種的ステレオタイプ）を再現し、有害なコンテンツ生成に誘導される可能性がある。アライメントこそが、生の言語モデルを使えるアシスタントへと変革するものである。

## バリアント

### インストラクションチューニング
（指示、理想的な出力）ペアでファインチューニングする。損失マスキングを含む実装の詳細は[[wiki/concepts/instruction-tuning]]を参照。主要な例：
- **FLAN**（Google、2021年）：62のデータセットでファインチューニング；ゼロショット性能がGPT-3を上回った
- **InstructGPT**（OpenAI、2022年）：約15,000の人間が書いた理想的な出力を使用
- **Super-Natural Instructions**：1,600以上のNLPタスクを指示形式に変換

### RLHF（人間のフィードバックによる強化学習）
InstructGPTとChatGPTで使用された3ステップのプロセス：
1. **インストラクションチューニング** — デモンストレーションデータでの教師あり学習
2. **報酬モデリング** — 人間の選好ランキング（モデル出力の対比較）で報酬モデルを学習
3. **強化学習** — PPO（近接方策最適化）を使用して予測報酬を最大化するようモデルを最適化し、インストラクションチューニングされたベースから大きく逸脱するのを防ぐKLダイバージェンスペナルティを付与

RLHFはインストラクションチューニングの限界に対処する：単一の「正しい」出力を定義しにくい創造的・生成的タスクを扱い、理想的な応答を事前に記述する代わりに実際のモデル出力に対するフィードバックを可能にする。

完全なPPO実装は[[wiki/sources/finetuning-cookbook]]第5章で、`trl`の `PPOTrainer` と `AutoModelForCausalLMWithValueHead` を使用してデモンストレーションされている。このレシピは既存の感情分類器をサロゲート報酬モデルとして使用し（人間によるアノテーションのコストを回避）、学習中のモデル崩壊を防ぐためにKLダイバージェンスを監視する。

### 選好チューニング
インストラクションチューニング後に適用される独立したステージ。（プロンプト、好ましい応答、好ましくない応答）のトリプルから成る選好データセットを使用し、人間の選好に向けてモデルを最適化する。インストラクションチューニングと比較した2つの主要な利点：(1) データ作成コストが低い——アノテーターが理想的な応答を書く代わりに出力をランク付けする、(2) ネガティブフィードバック——インストラクションチューニングではできない望ましくない出力の明示的な抑制が可能。

### DPO（直接選好最適化）
選好ラベル付きデータを教師あり学習で使用し、別の報酬モデルを必要としないRLHFの代替手法。数学的導出と実装の詳細は[[wiki/concepts/dpo]]を参照。

### Synthetic Persona Pretraining（事前学習段階からのアライメント）

上記のバリアントはすべて事前学習**後**に介入する。[[wiki/sources/synthetic-persona-pretraining-alignment-from-token-zero]] は介入点を事前学習の最初のトークンにまで遡らせる **SPP（Synthetic Persona Pretraining）** を提案する。アシスタント人格・価値観を事前学習コーパスの一部として最初から組み込むことで、「ポストトレーニングで押し込んだアラインメントは浅く、無関係なファインチューニングで剥がれやすい」という [[wiki/concepts/alignment-elasticity|弾性]] 問題に、より根本の段階から対処する試み。

主要な知見: 価値整合の効果はトークンゼロからの注入でしか十分に得られず、事前学習と post-training の中間段階（[[wiki/concepts/midtraining]]）だけの介入（`SPP_MT`）はむしろ AI Risk 評価で Vanilla（介入なし）を下回る。一方 jailbreak 耐性は midtraining 段階の介入だけで十分に得られるなど、**アライメントの種類によって必要な介入タイミングが異なる**ことを示した。詳細は [[wiki/concepts/alignment-elasticity]] を参照。

### 実用的なアライメントパイプライン（Vol. II より）
本書はSwallow 7Bで3段階の完全なパイプラインをデモンストレーションしている：
1. **インストラクションチューニング** — OASST1-21k-jaでQLoRA → LLM-as-a-judgeスコア5.3/10、安全スコア0.808
2. **選好チューニング** — alert-preference-2k-jaでDPO → スコア5.75/10、安全性0.875に改善
3. **評価** — 日本語Vicuna QAベンチマーク（LLM-as-a-judge）とDo-Not-Answer-Ja-120（安全性）

## 批判

- アライメントはモデルの意見をアノテーターの価値観に向けてシフトさせる——どの価値観をモデルが反映すべきかという問いが生まれる
- InstructGPTはアライメントが有益性を改善したが、人種・性別・宗教に関するバイアスを大幅には削減しなかったことを示した
- RLHFはインストラクションチューニングより難しい——クレジット割り当て問題（どのトークンが報酬を引き起こしたか）が困難
- インストラクションチューニングとRLHFの関係、およびRLHFがアライメントに本当に必要かどうかは、未解決の研究課題である

## 2026-11-28 追記: 安全分類器の多言語劣化

[[wiki/sources/lost-in-translation-not-in-confidence-benchmarking-and-calibrating-multilingual-decision-models]] は、安全カテゴリの decision model で英語との精度差が Swahili で +11.6 点（確信度低下との Gap）、RTP-LX の人間翻訳版では Swahili -37 点・Thai -20 点と報告する。英語で校正した閾値を他言語へそのまま移すと、ガードレールが誤受理しやすくなる。

## 関連

- [[wiki/concepts/instruction-tuning]] — アライメントの第一段階（損失マスキング付きSFT）
- [[wiki/concepts/ppo]] — RLHFで使用されるRLアルゴリズム
- [[wiki/concepts/reward-model]] — 人間の選好の学習済みプロキシ
- [[wiki/concepts/pre-training-fine-tuning]] — アライメントは事前学習の上に構築される
- [[wiki/concepts/in-context-learning]] — より軽量なアライメントメカニズムとしてのプロンプティング
- [[wiki/concepts/dpo]] — DPOの理論と実装
- [[wiki/concepts/llm-as-a-judge]] — アライメント品質の自動評価
- [[wiki/concepts/lora]] — 効率的なインストラクションチューニングと選好チューニングに広く使用
- [[wiki/sources/intro-to-large-language-models]] — 第4.3-4.6章（理論）
- [[wiki/sources/intro-to-large-language-models-ii]] — 第11-12章（実装と評価）
- [[wiki/sources/finetuning-cookbook]] — 第4.3章（損失マスキング付きインストラクションチューニング）、第5章（サロゲート報酬付きPPO実装）
- [[wiki/concepts/alignment-elasticity]] — ポストトレーニングのアラインメントが剥がれやすい現象と、介入点を早める動機
- [[wiki/concepts/midtraining]] — SPPが比較対象とする中間段階での介入
- [[wiki/sources/synthetic-persona-pretraining-alignment-from-token-zero]] — 事前学習段階からのアラインメント介入（SPP）の一次資料
- [[wiki/concepts/over-refusal]] — 過剰拒否の緩和
- [[wiki/concepts/shallow-safety-alignment]] — 安全整合の浅さとマルチターン防御
- [[wiki/concepts/prompt-injection]]
- [[wiki/sources/lost-in-translation-not-in-confidence-benchmarking-and-calibrating-multilingual-decision-models]] — 安全分類器の多言語劣化と閾値移転
- [[wiki/sources/vulnsafe-measuring-vulnerability-aware-relational-safety-in-large-language-models]] — 2026-11-28 追記。拒否の遵守では測れない「積極的保護（should-do）」を評価する中国語ベンチマーク。8 モデルの失敗率 5.0〜26.4%、DeepSeek・GLM・Doubao は現実見当識の回復が特に弱く、システムプロンプトでも失敗率が動く（p.8, p.20）
- [[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]] — 2026-11-28 追記。FT 差分の読み出しによるバックドア監査（Qwen3.5-4B・5 種 12 設定）。重み系と活性・出力系は適応攻撃で弱点が分かれ、併用が必要
- [[wiki/sources/bounding-hallucinations-merlin-arthur-protocols-for-mutual-information-bounds-in-language-models]] — 2026-11-28 追記。人手の選好ペアや回答不能ラベル無しで faithfulness と棄権を学ぶ手法（Merlin-Arthur 学習）。ablation はマスク比 0.6・λ 配分・文単位対トークン単位など。保守的になりすぎるリスクも論文自身が認める。
