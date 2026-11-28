---
type: concept
created: 2026-04-09
updated: 2026-11-28
sources: [wiki/sources/accelerating-deep-neural-networks, wiki/sources/llms-in-production, wiki/sources/gemma-3-tech-report, wiki/sources/phi-4-technical-report, wiki/sources/qwen3-technical-report, wiki/sources/tiny-aya-bridging-scale-multilingual-depth, wiki/sources/mimo-v2-flash-technical-report, wiki/sources/multi-turn-on-policy-distillation-with-prefix-replay, wiki/sources/cross-tokenizer-on-policy-distillation-via-byte-prefix-marginalization, wiki/sources/harness-zero-harness-distillation-via-agent-as-harness, wiki/sources/the-tasteful-agent-measuring-and-improving-taste-in-long-horizon-tasks, wiki/sources/learning-what-to-imitate-entropy-aware-distribution-mixing, wiki/sources/ascent-online-test-time-training-of-long-horizon-agents-via-self-distillation-of-verified-experience, wiki/sources/on-policy-distillation-teaches-new-skills-but-not-new-knowledge, wiki/sources/harness-aware-distillation-for-small-language-model-agents, wiki/sources/collaborative-reasoning-distillation-via-cross-feedback-and-coherent-curation, wiki/sources/slimwise-decoupling-expert-pruning-across-prefill-and-decode-for-efficient-moe-serving, wiki/sources/learning-situation-conditioned-thinking-policies-for-long-term-llm-agents, wiki/sources/sapd-step-aligned-privileged-distillation]
tags: [deep-learning, optimization, model-compression, transfer-learning, llm, gemma, qwen, paper, multilingual, safety, on-policy-distillation, cross-tokenizer, tokenizer, xiaomi, agent-harness, harness-distillation, self-distillation]
confidence: high
---

# 知識蒸留（ナレッジディスティレーション）

## 定義

知識蒸留は大規模で高コストな教師モデルの学習済み挙動を、より小さく安価な生徒モデルに転移する手法。生徒はラベル付きデータから直接学習するのではなく、教師の出力（または内部表現）を模倣するよう訓練される。重要な洞察として、クラスにわたる教師のソフト確率分布は「暗黙知」——ハードラベルには含まれないクラス間の関係性——を持つ。

標準的な損失は教師あり目標と蒸留目標を組み合わせる。

ℓ = (1 - λ) · ℓ_sup(y, p_student) + λ · ℓ_distil(p_teacher/T, p_student/T) · T²

ここでTは確率分布を平滑化する温度パラメータ、λは2つの目標のバランスを調整する。

## 重要性

蒸留は理論的なスピードアップの上限がない唯一の圧縮技術であり、教師がターゲットタスクに必要なサイズをはるかに超えている場合に10倍〜100倍以上の高速化が可能。複数のモデルの平均であるアンサンブルモデルを同等の精度を持つ単一の生徒に凝縮するのに特に適している。Hinton、Vinyals、Dean（NeurIPS 2015）によって広く普及した。

## バリアント

### 応答蒸留

生徒が教師の出力分布を模倣する。シンプルで効果的。温度で平滑化した分布間のKLダイバージェンスを使用する。

### 特徴蒸留

生徒が教師の中間表現を模倣する。教師と生徒の隠れ次元が異なる場合は、プロジェクション層でギャップを埋める。

- **FitNet**: 生徒の特徴から教師の特徴へのプロジェクションを学習。1%の精度損失で13倍のスピードアップを達成（CIFAR-10）。深く細い生徒はパラメータ効率で浅く広いものを上回る
- **MiniLM**: 教師の最終層のアテンション行列（QKとVVアテンションの両方）を蒸留する。アテンション行列は隠れサイズに関わらず(n×n)なので次元ミスマッチ問題を回避できる

### 一般化蒸留

教師と生徒が異なる入力を受け取る——例えば、教師は高解像度カラー画像を受け取り、生徒は低解像度グレースケールを受け取る。デプロイ時の計算コストとデータ収集コストの両方を削減する。

### クロストークナイザ蒸留（cross-tokenizer distillation）

教師と生徒が**異なるトークナイザ／語彙**を持つ場合の蒸留。密なトークン水準の蒸留は「同じ語彙の同じ位置で分布を比べられる」ことを前提にするが、異なるトークナイザはこれを二重に壊す — **語彙ミスマッチ**（分布が別の語彙上にある）と**分割ミスマッチ**（同じインデックスが別のテキスト接頭辞を指す）。

変換後の目標分布が満たすべき 3 要件が整理されている（→ [[wiki/sources/cross-tokenizer-on-policy-distillation-via-byte-prefix-marginalization]]）:

- **(D1) 語彙完全性**: 生徒語彙の**すべて**のトークンに対して目標が定義されている
- **(D2) バイト整合**: 教師の確率質量が、バイト水準の対応関係に従って生徒トークンへ写される
- **(D3) 質量保存**: 変換が教師の総質量を保ち、残余質量も明示的に表現した上で合計 1 になる

既存手法はいずれかを緩めることで比較可能性を確保している:

| 手法 | 方式 | 緩める要件 |
|---|---|---|
| FuseLLM | 最小編集距離で 2 つのトークン列をハード整列 | 近似的なトークン間写像になる |
| ULD（Universal Logit Distillation） | 両分布を確率降順にソートしてランク同士を対応（最適輸送の代理） | **D2** — どのトークンの確率かを捨てる |
| MultiLevel OT | ランクベース輸送をトークン・系列の 2 水準へ拡張 | **D2** |
| GOLD | surface 一致トークンに一般化 JSD、残りにソート損失 | **D2**（共有語彙の外はランク対応） |
| Dual-space KD | 共通の隠れ空間への射影を学習 | 出力側の対応が学習された射影の精度に依存 |
| SimCT | 両トークナイザが表現できる短い継続だけを比較 | **D1** — 未マッチな教師質量を転送しない |
| ALM（approximate likelihood matching） | 整列スパン上のスカラー尤度をマッチ | スカラーでは特定の生徒トークンに質量を置けない |
| SeqKD | 教師生成テキストでの SFT | そもそもフル語彙の次トークン目標を持たない |
| **BPM** | バイト空間での周辺化（最長接頭辞ルーティング＋残余カテゴリ） | **D1/D2/D3 をすべて構成的に満たす** |

推論時に語彙を揃える系（GaC・EVA・UNITE のアンサンブル射影）とは目的が異なる — こちらは訓練用の明示的な分布を作らない。詳細は [[wiki/concepts/on-policy-distillation]] の BPM 節を参照。

### ハーネス蒸留（agent harness distillation, 2026-09-24 追記）

エージェントでは「モデル」だけでなく**ハーネス（ツール・middleware・skill・memory）の改善を重みへ移す**という蒸留対象がある。[[wiki/sources/harness-zero-harness-distillation-via-agent-as-harness]]（HARNESS-ZERO）は、訓練タスクで進化させたハーネス h⋆ を強いモデル向けの私的な参照資料 K に書き換え、student が最小ハーネス h（Bash 1 本）の下で出した各ターンの提案を強いモデルが K を見ながら PASS / REPLACE でレビューし、採用された応答だけを SFT する（→ [[wiki/concepts/agent-harness]]）。

- 「強い教師の成功軌跡を真似る」のではなく、**student 自身のロールアウトを 1 手ずつ最小修正する**修正型の蒸留で、on-policy に近い（→ [[wiki/concepts/on-policy-distillation]]）
- Qwen3.5-9B の h 単体マクロ平均が 23.3% → 44.3% に上がり、h⋆ を装着したベースモデル（41.7%）も超える
- 🔑 **収集時の成功率は蒸留価値を予測しない**（USPTO）: teacher を h⋆ 下で走らせた軌跡は収集成功率 62.0% でも蒸留後は 12% → 3% に落ち、正解（oracle）付きレビューは収集 98.6% でも蒸留後 15%。K 付きレビューは収集 59.4% で蒸留後 30%。oracle は汎化しない近道の修正を促し、K は再利用できる手続きを教える、と著者は解釈する
- 深いドメイン知識は移りきらない（USPTO は h⋆ の 38.0 に届かず 30.0）

### 自己蒸留による判断力（taste）の転写（2026-09-24 追記）

[[wiki/sources/the-tasteful-agent-measuring-and-improving-taste-in-long-horizon-tasks]] は、エージェントの分岐点での方向選択（taste）を蒸留で教えた。teacher と student は同じ凍結 Qwen3.6-27B で、teacher だけが「過去の分岐点で成功した選択と失敗した選択」の実演を文脈に受け取る（特権コンテキスト型の自己蒸留）。ラベルへの直接 SFT は推論のない 2 値信号で暗記に陥るとして退け、**teacher がサンプルした推論トレース上で** student→teacher の forward KL を取る（student の上位 100 トークン＋残り質量）。蒸留後に回答位置だけを student 自身のトレース上で再校正する。未見タスクで両順序正解率 30.0% → 47.9%、その判断を助言として渡すと SWE-bench Pro 41 タスクの成功率が 14.6% → 33.7%（正解助言の上限は 39.0%）。出力が 2 候補の閉じた選択で終わるため、実演の文面をコピーする余地がないことをリーク対策としている。

### ゼロショット知識転移

ラベルなしデータが利用できない場合、教師と生徒の出力を最大限に区別する入力を合成的に生成し、それを使って蒸留する。重要なのは教師の入出力マッピングであり入力の現実感ではないため、低品質な生成データでも機能する。

## Gemma 3 での実装事例（[[wiki/sources/gemma-3-tech-report]]）

Gemma 3（Google DeepMind, 2025）は事前学習・事後学習の両段階で KD を全面採用した珍しい例。

### 事前学習での 256 ロジットサンプリング蒸留

標準的な教師 KD（全語彙ソフトラベル）ではなく、**教師確率で重み付けした 256 ロジットのみをサンプリング**してクロスエントロピーを計算する。

- 非サンプルロジットはゼロ確率として扱い再正規化
- 語彙サイズ 262,144 のうち 256 件のみ使うため計算コストが大幅削減
- Gemma 2 から継続している設計で、Gemma 3 全サイズ（1B〜27B）に適用

### 事後学習での RL 蒸留（BOND / WARM / WARP）

大型 IT 教師モデルからの蒸留に加え、3 種類の報酬ベース手法を組み合わせた RL ファインチューニング:

| 手法 | 概要 |
|---|---|
| **BOND** | Best-of-N サンプリングの出力分布をオンラインで方針に蒸留（Sessa et al. 2024） |
| **WARM** | 複数報酬モデルの重み平均でアンサンブル代替（報酬ハッキング耐性強化、Ramé et al. 2024b） |
| **WARP** | 報酬最適化後の方針の重み平均で KL ペナルティ削減（Ramé et al. 2024a） |

これらは参照方針の重み平均を使う点で **GRPO**（[[wiki/concepts/grpo]]）と相補的なアプローチ。報酬源はヒューマンフィードバック・コード実行フィードバック・数学正解ベース報酬の 3 種。

### 小型モデルへの大型教師が有効なケース

蒸留では「小型モデルの訓練には同程度の小型教師の方が有効」とする従来知見があるが、Gemma 3 の実験では**常にそうとは限らない**ことを示した。大型 IT 教師が小型生徒の性能改善に直接寄与するケースが確認されている。

## LLM固有の蒸留

[[wiki/sources/llms-in-production]]によると、LLM時代の知識蒸留は新たな次元を持つ。

### 「無限データセット」としての教師モデル

大規模LLM教師は生徒にとって無限のデータソースとして効果的に機能する。Stanford Alpacaモデルはその好例で、Llama 7B（生徒）がGPT-3.5 175B（教師）の出力で訓練され、コストは約$500のAPI + 約$100のGPUコンピューティング。教師は生徒が直接アクセスできない訓練データを生成する。

### DistillationTrainerの実装

具体的な実装例としてカスタムTrainerクラスを使用する。

```python
# 損失関数: 生徒損失とKLダイバージェンスの加重結合
loss = alpha * student_loss + (1 - alpha) * KLDivLoss(teacher_logits/T, student_logits/T)
```

`alpha`は教師あり損失と蒸留損失のバランスを制御し、`T`（温度）は知識転移を改善するために確率分布を平滑化する。例：teacher=gpt2-medium、student=gpt2、dataset=GLUE SST-2。

### 実行時高速化としての蒸留

訓練時の圧縮を超えて、蒸留は[[wiki/concepts/speculative-decoding]]を可能にする。小さな蒸留済みモデルがドラフトトークンを生成し、大きなモデルが並列に検証することで、同一の出力品質で2倍の速度を達成する。

## Phi-4 の「蒸留を超えた」事例（2024）

[[wiki/sources/phi-4-technical-report]] の Phi-4（Microsoft Research, 2024）は、Phiシリーズが従来採用してきたGPT-4蒸留を超えた性能を示した注目すべき事例。

### 背景

Phi-1〜phi-3はGPT-4の出力を生徒訓練データとして大量利用する蒸留型の小型モデル戦略をとっていた。蒸留で生み出した生徒モデルが教師を超えることは理論的に困難とされていた。

### Phi-4 の結果

- GPQAダイアモンド（大学院レベルSTEM Q&A）: Phi-4（14B）**56.1**、GPT-4o（教師）50.6
- MATH（数学競技問題）: Phi-4 **80.4**、GPT-4o 74.6

### 解釈と意義

- 合成データ生成技法の高度化（マルチエージェント・自己修正・命令逆転）が「教師の能力の上限を超えたデータ品質」を実現したと考えられる
- Pivotal Token Search（PTS）DPOが推論能力の「特定分岐点」を集中的に強化した効果も寄与
- これは「生徒は教師を超えられない」という蒸留の一般的な限界への反証事例として位置づけられる
- ただしHumanEvalなど他ベンチマークではGPT-4oが上回っており、STEM推論に特化した超越であることに注意

→ [[wiki/sources/phi-4-technical-report]] / [[wiki/entities/phi-4]]

## Qwen3 Strong-to-Weak Distillation（2025）

[[wiki/sources/qwen3-technical-report]] が報告した大規模 Strong-to-Weak Distillation の事例。

フラッグシップ（Qwen3-235B-A22B）が4段階ポストトレーニングを経た後、その出力で小規模モデル（0.6B〜32B）を訓練する：

- **効果**: 通常の4段階ポストトレーニングに対し GPU 時間を **1/10** に削減しながら競争力のある性能を実現
- **品質**: 即時性能と探索能力の両面で通常訓練と同等以上
- **仕組み**: 235B-A22B のポストトレーニング完了後の出力を合成データとして活用。Hinton らの「無限データセットとしての教師モデル」概念（→ LLM 固有の蒸留セクション参照）の大規模実践例

この事例は「教師モデルが大きいほど小規模生徒の性能が向上する」という経験則を 0.6B〜32B の広いレンジで実証している。Gemma 3（→ [[wiki/sources/gemma-3-tech-report]]）の「常に大型教師が有効とは限らない」という知見と対になる。

## FUSION：多言語安全性蒸留（Tiny Aya, 2026）

[[wiki/entities/cohere]] の Tiny Aya（→ [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]]）が示した、**安全性を対象とした多言語蒸留**の事例。

### 課題

多言語モデルの安全性は言語によって極端に不均一である。競合モデルはスワヒリ語プロンプトに対して 37% もの非安全応答を生成する。原因は低リソース言語に対して安全な応答パターンを示す SFT データが存在しないこと。

### FUSION の仕組み

教師モデルに相当するのは **COMMAND A**（Cohere の多言語エンタープライズモデル）。Fusor として以下を行う：

1. 対象言語に翻訳したプロンプトを COMMAND A に入力
2. COMMAND A が安全・有用な completion を生成（COMMAND A は多言語安全性に優れた設計）
3. 生成物を Tiny Aya の SFT データとして活用

「教師モデルの安全な挙動を生徒モデルに転移する」という意味で知識蒸留の一形態。ただし logit レベルの蒸留ではなく、**行動模倣（behavior cloning）** に近い形式。

### 結果

Tiny Aya Global は MultiJail（10言語）で評価した全モデルの中で最も安全（最低・平均の safe-response rate が最高）。マージ後のモデルはマージ前の地域 SFT モデルよりも安全性が向上する（Figure 8）。

### 意義

- 「言語固有の SFT データを持つこと」が多言語安全性の必要条件であることを実証
- 低リソース言語の安全性ギャップを蒸留で埋められることを示した
- 通常の能力蒸留（教師が何かを「知っている」ことの転移）とは異なり、**教師の安全性という行動特性**を転移する点が新しい

→ [[wiki/entities/cohere]] / [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]]

## MOPD — Multi-Teacher On-Policy Distillation（Xiaomi MiMo-V2-Flash、2025）

[[wiki/entities/xiaomi]] が [[wiki/sources/mimo-v2-flash-technical-report]] で提案した LLM 事後学習向けの新しい蒸留パラダイム。従来手法の 2 つの問題（**ケイパビリティ・インバランス**と**学習非効率**）を統一的に解決する。

### 問題意識

- **シーソー効果**: 数学 RL を強化するとコードが退化するなど、ドメイン特化強化が他ドメインの性能に干渉する。
- **オフポリシーの分布ミスマッチ**: 静的データセットからの学習は訓練-推論のギャップを生み、パラメータマージは独立最適化された教師間の干渉を招く。

### 3 段階フレームワーク

```
Stage 1: SFT
  多様なドメインの instruction-response ペアで基礎能力を確立

Stage 2: ドメイン特化 RL（教師の生成）
  数学・コード・一般エージェント・Web・検索・安全性などドメインごとに
  独立して RL または SFT で専門化した教師モデルを訓練

Stage 3: MOPD（生徒の学習）
  生徒が自己分布でサンプリング（on-policy）し、
  担当ドメインの教師から token-level KL divergence 報酬を受け取る
  + Outcome Reward Model（ORM / GRPO）のアドバンテージと組み合わせる
```

### 損失の定式化

MOPD のサロゲート損失は reverse KL ダイバージェンスを on-policy 学習として定式化する：

$$\hat{A}_{\text{MOPD},t} = \log\frac{\pi_{\text{teacher}}(y_t|x,y_{<t})}{\pi_\theta(y_t|x,y_{<t})} + \alpha\,\hat{A}_{\text{ORM}}$$

### 実績（AIME 2025）

| フェーズ | AIME 2025 |
|---|---|
| MOPD 前（SFT 後） | 89.3% |
| 最強 RL 教師 | 93.9% |
| **MOPD 後（生徒）** | **94.1%**（教師超え） |

### 従来手法との比較

| 手法 | シーソー効果 | on-policy | 教師追加コスト |
|---|---|---|---|
| パラメータマージ | あり | — | 低 |
| 静的オフポリシーデータセット | あり | ✗ | 中 |
| **MOPD** | **なし** | **✓** | **低（デカプリング設計）** |

→ [[wiki/sources/mimo-v2-flash-technical-report]]

## 追記（2026-11-28）: 応答単位の teacher 確信度ゲート

OPD で teacher の平均最大トークン確率が下位 γ の応答を棄却するフィルタ方式（CARE-OPD）。確信度は正しさの代理にすぎない点が限界。詳細は [[wiki/sources/collect-for-coverage-replay-with-evidence-adaptive-and-efficient-on-policy-distillation-for-long-horizon-agents]]。

## 追記（2026-11-28）: offline 対 online 蒸留（動画編集）

[[wiki/sources/improving-and-expanding-video-editing-capabilities-without-videos]] では、teacher の編集結果にノイズを足す offline 蒸留より、student のロールアウト上で teacher が監督する online（I2VT）が同予算で上回った（基本編集 3.48 対 3.08〜3.19、新規 2.99 対 2.73〜2.80）。offline は Background Change が低下する副作用も出た（Table 4）。

## 追記（2026-11-28）: 圧縮後の誤差を露出させる KL 蒸留
[[wiki/sources/learning-to-be-truncated-preparing-llm-checkpoints-for-svd-compression]] は、低ランクビューを学生、元モデルを教師とする KL 蒸留で SVD 圧縮への耐性を上げる。論文の ablation では KL・CE・KL+CE の比較とアンカー ρ の比較が行われている（詳細はソースページ参照）。

## 追記（2026-11-28）: 固定のタスクレベル表現を送る軽量転送

[[wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection]] は、解法トレースを供給する推論蒸留とは別軸として、教師の CoT Vector を線形射影で生徒へ送る方式を示す。同じ 200 例の MATH で 59.13 と、DistiLLM の 49.20 を 9.93pt 上回る（論文内比較・同一ファミリーのみ）。

## 批判

- 最も労力がかかる圧縮技術。ハイパーパラメータ調整を伴う新モデルの訓練が必要
- 教師と生徒の容量の差が大きすぎると蒸留が失敗する——中間サイズのモデルをティーチャーアシスタントとして使う必要があるかもしれない
- 蒸留の利点の一部はソフトラベル正則化（ラベルスムージングに関連）であり、必ずしも知識転移だけではない——生徒より劣る教師でさえ生徒を改善できる
- **「より強い教師／より強い生成器ほど良い」は成り立たない**: ReOPD の実験は、蒸留ターゲットを教師に固定したまま**プレフィックスの生成器だけ**を教師（Qwen3-8B）より強い 32B に替えると、生徒の数学 Avg. が 53.7 → 49.3、AIME24 が 36.7 → 26.7 へ**劣化**することを示した。教師の条件付き分布が信頼できるのは教師自身が訪れやすい履歴の上だけであり、「教師にとっての信頼性」は生成器の絶対的な強さとは別物である（→ [[wiki/sources/multi-turn-on-policy-distillation-with-prefix-replay]]）。上記「容量ギャップが大きすぎると失敗する」の指摘とは別軸（データ生成側の分布の問題）である点に注意。
- **分布的近さの指標は「崩壊した生徒」を過大評価する**: 蒸留の成否を「教師との分布的近さ」で測るとき、教師 bits-per-byte・共有質量・バイト top-1 一致といった**教師から見た予測しやすさ**の指標は、繰り返しに崩壊して低エントロピーになった生徒ほど良い値を出す。実測では最も崩壊していたベースライン（SimCT）が最良の教師 BpB（0.155）を記録した。崩壊で稼げない**逆方向**の指標（教師が書いたテキストに対する生徒自身の尤度）で見ると順序が反転する（BPM 0.237 が最良、SimCT 0.248 はベース 0.242 を下回る）。**近さの指標は必ず方向を確認して使うこと**（→ [[wiki/sources/cross-tokenizer-on-policy-distillation-via-byte-prefix-marginalization]]）。
- **バイト水準の忠実性は、バイトが内容を運んでいない位置では有害になる**: クロストークナイザ蒸留でバイト厳密な目標を作ると、コードの空白のみの行のような「内容の無いバイト」の位置で、教師の予測意図ではなく**トークナイザ固有の分割癖**が転写される。インデントが崩壊し実行可能率が 49% → 9% まで落ちた。整列コード行の約 3.5% を事前計算マスクで除外するだけで解消する。「どこに忠実性を適用しどこで差し控えるか」はクロストークナイザ蒸留に共通する設計判断である。

## 関連

- [[wiki/concepts/flat-minima]] — 過パラメータ化された教師は平坦な極小を見つけ普遍的なパターンを学習する。蒸留はその本質的な構造だけをコンパクトな生徒に抽出する
- [[wiki/concepts/quantization]] — 「見習い」蒸留はFP32教師から量子化された生徒を訓練する
- [[wiki/concepts/pruning]] — 代替の圧縮手法。蒸留は速度-精度トレードオフをより細かく制御できる
- [[wiki/concepts/attention-mechanism]] — MiniLMはアテンション行列を蒸留し、アテンションパターンが文法構造をエンコードすることを活用する
- [[wiki/sources/accelerating-deep-neural-networks]] — 第5章
- [[wiki/concepts/speculative-decoding]] — 蒸留済みモデルをドラフト生成器として使用
- [[wiki/concepts/foundation-models]] — 蒸留産物としてのAlpaca
- [[wiki/concepts/llmops]] — LLMOpsの圧縮技術としての蒸留
- [[wiki/sources/llms-in-production]] — 第3.3章、第5.3章
- [[wiki/sources/gemma-3-tech-report]] — 256 ロジットサンプリング蒸留・BOND/WARM/WARP の実装事例
- [[wiki/concepts/gemma-3]] — Gemma 3 のアーキテクチャと学習レシピ
- [[wiki/sources/phi-4-technical-report]] — Phi-4 が教師モデル（GPT-4o）を超えた「蒸留を超えた」事例（Microsoft, 2024）
- [[wiki/entities/phi-4]] — GPQA・MATHでGPT-4oを上回ったモデル
- [[wiki/sources/qwen3-technical-report]] — Strong-to-Weak Distillation で GPU 時間 1/10 削減の実証（Alibaba, 2025）
- [[wiki/concepts/qwen3]] — Qwen3 シリーズの設計（小規模モデルが S2W 蒸留で競争力を維持）
- [[wiki/entities/cohere]] — FUSION 多言語安全性蒸留の実装元
- [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]] — COMMAND A → Tiny Aya への安全性行動転移（Cohere Labs / Cohere, 2026）
- [[wiki/sources/multi-turn-on-policy-distillation-with-prefix-replay]] — ReOPD。「強い生成器ほど良いわけではない」の反例と、マルチターン蒸留における教師信頼性の議論
- [[wiki/sources/cross-tokenizer-on-policy-distillation-via-byte-prefix-marginalization]] — BPM。クロストークナイザ蒸留の 3 要件（D1/D2/D3）とバイト接頭辞周辺化による厳密解
- [[wiki/concepts/on-policy-distillation]] — オンポリシー蒸留（OPD）。オフポリシー蒸留との対比・Direct-OPD / TREK / MOPD / ReOPD 等のバリアント
- [[wiki/entities/xiaomi]] — MOPD（Multi-Teacher On-Policy Distillation）の開発元
- [[wiki/sources/mimo-v2-flash-technical-report]] — MOPD の一次出典（3 段階フレームワーク・教師超え AIME 2025 94.1%）
- [[wiki/sources/pass-the-baton-trajectory-relayed-on-policy-distillation]] — 逆 KL（mode-seeking）と順 KL（mode-covering）の選択が「教師の監督が信頼できない状況」で決定的に効くことの実証
- [[wiki/concepts/prefix-failure]] — 生徒の軌跡に監督を接地させることの副作用
- [[wiki/sources/harness-zero-harness-distillation-via-agent-as-harness]] — HARNESS-ZERO。ハーネスの改善を agent-as-harness レビュー経由で重みへ移すハーネス蒸留
- [[wiki/sources/the-tasteful-agent-measuring-and-improving-taste-in-long-horizon-tasks]] — 実演つき自己教師から teacher サンプル上の KL で taste を蒸留
- [[wiki/concepts/agent-harness]] — ハーネス蒸留の対象

### 2026-10 追記（論文由来）

- [[wiki/sources/learning-what-to-imitate-entropy-aware-distribution-mixing]] — SFT 用の教師トレース生成にも混合ターゲットを使う。生徒を draft、混合分布を target とする speculative decoding でトレースを作ってから SFT する（オフライン）。論文は、Qwen3-8B→1.7B で 6 数学ベンチ平均 Avg@64 が GeoMix-SFT 40.59、SKD 39.54 と報告している。MMLU では生徒自身の生成トレース（63.30）が混合（62.70）を上回る。評価は Qwen3 同一ファミリー内。
- [[wiki/sources/ascent-online-test-time-training-of-long-horizon-agents-via-self-distillation-of-verified-experience]] — 外部教師を使わない自己蒸留の例。検証済みの自分の軌跡を特権情報にした凍結初期モデルが教師になり、配備中に LoRA の学生を更新する。関連: [[wiki/concepts/test-time-training]]。
- [[wiki/sources/on-policy-distillation-teaches-new-skills-but-not-new-knowledge]] — 事実と合成スキルを切り分けた合成環境の実験。事実転移の可否は KL 方向でほぼ決まり、forward KL（オフライン蒸留の典型）は Qwen3-4B で held-out 事実の単発 greedy 精度を reverse の 10.95% から 54.10% に上げる。reverse KL の標準 OPD は合成スキル（未見の木構造 79.10%）を移すが事実はほとんど移さない。事実の転移が目的なら forward KL が有効、という著者の整理。関連: [[wiki/concepts/on-policy-distillation]]。
- [[wiki/sources/collaborative-reasoning-distillation-via-cross-feedback-and-coherent-curation]] — CRD。複数教師（DeepSeek-R1 と Gemini 2.5 Flash Thinking）が互いの推論を批評し、2 つの判定モデルでステップ単位に採点して、教師間の高品質ステップを Viterbi 型 DP で縫い合わせる。連鎖単位で選別する既存のマルチ教師法に対し、ステップ単位で合成する点が違い。教師ペアは 1 組のみで、教師側のキュレーションコストは学習コストに含まれない（論文の Limitations）。
- [[wiki/sources/harness-aware-distillation-for-small-language-model-agents]] — HAD。教師の「ハーネスあり／なし」の行動を正負ペアにした、参照モデル無しのペアワイズ選好損失を応答蒸留に足し、ハーネス記録と矛盾するペアを除外する。ALFWorld（Qwen3-1.7B ← 8B）のハーネスあり未見タスクで 63.43%（教師 8B は 51.49%）だが、教師を超えるのは ALFWorld に限り、ScienceWorld は教師に届かない。
- [[wiki/sources/slimwise-decoupling-expert-pruning-across-prefill-and-decode-for-efficient-moe-serving]] — MoE を decode だけ剪定した後の回復レシピ。生徒が教師の KV キャッシュから続きを生成する条件で、約 100M トークンを蒸留し、更新するのは全パラメータの 0.42%（Qwen3.6-35B-A3B）〜2.12%（Gemma 4-26B-A4B）。ゼロ初期化の追加共有エキスパートで加算的に補正する。関連: [[wiki/concepts/dynamic-expert-pruning]]。
- [[wiki/sources/learning-situation-conditioned-thinking-policies-for-long-term-llm-agents]] と [[wiki/sources/sapd-step-aligned-privileged-distillation]] — 小モデルが what/when to think だけを担う状況条件付き思考ポリシーは、合成環境での検証に限られる（Statistics-Only が LLM 統合版と同値の実験もある）。SAPD は参照解答のステップを特権情報にした教師で、rollout なしに自己蒸留する（Qwen3-4B-Instruct-2507 の数学 3 ベンチ平均 47.87%、OPSD 比 +0.37pt、単一モデル・単一データセット）。
- [[wiki/concepts/distribution-matching-distillation]] — 拡散モデルの少ステップ蒸留（DMD / DMD2）
- [[wiki/sources/repairing-the-trustworthiness-of-distilled-language-models]] — 蒸留 student は perplexity が保たれても truthfulness・machine ethics が退行しうるとし、元の蒸留データ無しで事後修復する手法（GPT-2 蒸留で ethics +5.32〜8.55%・PPL 悪化最大 1.56%、Qwen 蒸留で +5.26〜8.48%・同 0.35%）。1.2B 以下のみで、再蒸留・DPO との比較は無い
- [[wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift]] — 2026-11-28 追記。小型 LLM の ED で 26B 教師（LELA 84.93）から 4B へ off-policy 蒸留し 83.69（差 1.24 点）
- [[wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection]] — 2026-11-28 追記。CoT Vector 射影転送と LoRA/SFT/DistiLLM の 200 例比較（MATH）
