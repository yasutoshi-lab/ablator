---
type: concept
created: 2026-04-15
updated: 2026-11-28
sources: [wiki/sources/finetuning-cookbook, wiki/sources/intro-to-large-language-models, wiki/sources/intro-to-large-language-models-ii, wiki/sources/llm-finetuning-and-rag, wiki/sources/llms-in-production, wiki/sources/build-llm-from-scratch, wiki/sources/peft-repo, wiki/sources/llama-3-herd-of-models, wiki/sources/olmo-3-tech-report, wiki/sources/tiny-aya-bridging-scale-multilingual-depth, wiki/sources/massive-supervised-fine-tuning-experiments-llm-alignment, wiki/sources/stick-to-what-you-know-a-study-of-knowledge-aligned-supervised-fine-tuning, wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]
tags: [fine-tuning, llm, sft, instruction-tuning, alignment, multilingual, perplexity, paper]
confidence: high
---

# 教師ありファインチューニング（SFT）

## 定義

教師ありファインチューニング（Supervised Fine-Tuning, SFT）は、事前学習済み言語モデルを（指示, 応答）ペアのラベル付きデータセットで追加学習し、特定タスクや対話能力を獲得させる手法。事前学習で獲得した汎用的な言語知識を維持しつつ、タスク固有の振る舞いを教え込む。

LLM のアライメントパイプラインにおいては、事前学習の直後に位置し、RLHF/DPO などの選好最適化の前段ステージとして機能する。

## 重要性

- 事前学習だけでは「次トークン予測」の能力しか持たないモデルに、自然言語の指示に従って応答する能力を与える
- [[wiki/concepts/alignment]] パイプラインの基盤ステージ: SFT → RLHF/DPO の順が標準
- データ効率が高く、数千〜数万サンプルで顕著な性能向上が得られる（Alpaca 52k が典型例）

## バリアント

### 全パラメータ SFT
モデルの全重みを更新する。表現力は最大だが、大規模モデルでは VRAM 要件が厳しい。[[wiki/concepts/full-parameter-fine-tuning]] を参照。[[wiki/entities/llama-3.2-1b-instruct-qa-v4]] では 1.24B モデルに対して全パラメータ SFT を実施し、ROUGE 約3倍・BLEU 約5倍の向上を達成。

### LoRA/QLoRA による SFT
[[wiki/concepts/lora]] や [[wiki/concepts/qlora]] を使い、パラメータの一部のみを更新する。コンシューマー GPU でも 7B+ モデルの SFT が可能。TRL の `SFTTrainer` が標準的な実装手段。

### [[wiki/concepts/instruction-tuning|インストラクションチューニング]]
SFT の中でも特に「多様な自然言語指示に従う」能力を教え込む**特化形**。多タスクの（指示, 応答）ペアで訓練し、応答部分のみに損失マスクを適用する。SFT がデータセット形式を問わない広い概念なのに対し、インストラクションチューニングは「(指示, 応答) 形式 × 応答のみ loss」というパターンに特化している。詳細は [[wiki/concepts/instruction-tuning]] を参照。

## 実装上の要点

### 損失マスキング
SFT では指示部分ではなく応答部分のみの損失を計算する（[[wiki/concepts/assistant-only-loss]]）。HuggingFace の `DataCollatorForCompletionOnlyLM` や TRL の `SFTConfig(assistant_only_loss=True)` で実装する。

### チャットテンプレート
モデルごとに異なるチャットテンプレート（Llama / Mistral / Qwen 形式）を `tokenizer.apply_chat_template()` で適用する必要がある。テンプレートの不一致は性能劣化の主要因。

### データ品質
SFT の性能はデータの「量」より「質」に依存する。少量でも高品質なデータセットが、大量の低品質データに勝る傾向がある。

## 実装事例：Meta Llama 3 の 6 ラウンド反復 SFT（2024）

Llama 3 の Post-Training は SFT を起点とした反復サイクルを 6 ラウンド実行した（→ [[wiki/sources/llama-3-herd-of-models]]）:

```
[SFT → Rejection Sampling → DPO] × 6 ラウンド
```

各ラウンドで改善されたモデルが次ラウンドの Rejection Sampling 候補生成に使われる（ブートストラップ）。SFT データは人間アノテーション・Rejection Sampling サンプル・合成データ（コード・数学）が混在。反復ごとにデータミックスの比率を調整し、過学習を防ぐ。

この事例の重要性: **単一回の SFT ではなく複数回の反復**が現代的なアライメントパイプラインの実態であることを公開文献として初めて詳細に記述した。

## 思考トレース SFT（Thinking-trace SFT）— OLMo 3 の実装事例（2025）

[[wiki/sources/olmo-3-tech-report]] の OLMo 3 Think では、SFT を「通常の指示応答」ではなく**「長い思考トレースを先に生成してから最終回答を出す」**形式の学習に使っている（Dolci Think SFT）。

### データ構築方法（Dolci Think SFT）

- **Math**: OpenThoughts3 / SYNTHETIC-2 のプロンプトに対し QwQ-32B で最大 32K トークンの思考チェーンを生成。未完成の補完は再生成して除外
- **Code**: AceCoder / Python Algorithms 等のプロンプトに QwQ-32B で最大 16 応答を生成し、合成テストケースで正解確認（GPT-4.1 生成）
- **IF / Science / Chat**: 各ドメインのプロンプトに DeepSeek-R1 または QwQ-32B で推論チェーンを生成
- 共通フィルタリング: ヒューリスティック（形式検証）+ LLM-judge による品質フィルタ

### 知見

- 思考トレース SFT は**小規模モデルに特に有効**（小さいモデルが推論能力を効率的に獲得する手段として機能）
- SFT 後に同じモデル（QwQ-32B）の補完を追加しても性能が下がる = imitation saturation が起きる → Delta Learning（DPO）で突破（→ [[wiki/concepts/dpo]]）

→ [[wiki/sources/olmo-3-tech-report]]

## Region-aware SFT + SimMerge：多言語特化と汎化の両立（Tiny Aya, 2026）

[[wiki/entities/cohere]] の Tiny Aya（→ [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]]）は、単一多言語モデルではなく **地域別 SFT + モデルマージ** という 2 段構成でこのトレードオフを解決した。

### パイプライン構成

```
[Tiny Aya Base]
        ↓ SFT (全地域均等)
[Tiny Aya Global SFT モデル] ─────────────────────────────┐
        ↓ 地域別 SFT (5 cluster 並列)                     │
[Earth SFT] [Fire SFT] [Water SFT] ...                   │
        ↓ SimMerge（グローバルモデルと統合）              │
[Earth] [Fire] [Water] ...（最終地域特化モデル）◀────────┘
```

### SimMerge とは

**SimMerge**（Bolton et al., 2026）はタスク非依存のチェックポイント類似度特徴を使い、最適なマージ演算子とマージ順序を事前予測するマージ手法。

- プローブコーパス（言語ごと約1万トークン）での forward pass 特徴のみで類似度を計算
- ラベルデータ不要で、タスク性能への過適合が発生しない
- 地域特化性能を維持しながら、グローバル SFT モデルの instruction-following 一貫性と多言語安全性を保持

### なぜ地域別 SFT だけでは不十分か

地域 SFT 単独では「対象地域外の言語での性能劣化」と「安全性の地域的偏り」が生じる。マージ後の Tiny Aya Earth / Fire / Water は、マージ前のそれぞれの地域 SFT モデルより安全性が高い（Figure 8）。

この事例は「**SFT は専門化の手段、マージは汎化の回復手段**」という役割分担を示している。

→ [[wiki/entities/cohere]] / [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]]

## 大規模統制実験が明かす SFT の経験則（llm-jp Massive SFT, EMNLP 2025）

[[wiki/sources/massive-supervised-fine-tuning-experiments-llm-alignment]] は 12 個の約 7B ベースモデル × 10 データセット × 学習法 × サンプル数を統制条件で回し、**1,070 個の SFT モデル**を訓練・評価した大規模研究。実務に直結する 3 つの経験則を提示した:

1. **「Perplexity Is Key」法則**: ベースモデルにとって perplexity が低い（すでに"理解している"）学習データほど下流性能を一貫して押し上げる。従来重視された**内容類似度やトークナイザ互換性より perplexity の方が強い予測子**。事前学習データが不明でも使えるモデル–データ適合度の実用指標（ただし因果因子ではなく代理指標と位置づけ）。
2. **中間層こそが要**: SFT の重み変化量は上位層で大きいが、**性能向上と最も相関するのは中間層（層位置 ≈ 0.6）の変化**。埋め込みの内在次元も層位置 0.6 以降で base から発散＝中間層が表現部分空間を拡張。中間層更新・監視に絞った効率的 SFT の可能性を示唆。
3. **通説への反証**: **1k サンプルで 20k と遜色ない**（20k はしばしば最適点から引き離す）。**LoRA と全パラメータの軌跡はほぼ一致**し、全パラメータは数学など推論タスクで、LoRA は自由記述 QA でわずかに優位という小トレードオフのみ。英語のみの SFT が日本語・中国語 MMLU へ転移（内容重複が転移を支配、表層言語類似ではない）。少数精鋭で有名な **LIMA は統制条件では Alpaca/UltraChat に対し大きな向上を示さなかった**。

実務への落とし込みは [[wiki/concepts/sft-data-selection]]（SFT データ選定チェックリスト）を参照。適合度指標としての PPL は [[wiki/concepts/perplexity]] を参照。

→ [[wiki/sources/massive-supervised-fine-tuning-experiments-llm-alignment]]

## 知識整合 SFT（knowledge-aligned SFT）— 2026-09-03 追記

「モデルが知らないことを教えると幻覚が増える」という仮説から、**訓練データをモデルが
既に知っている範囲に揃える**手法群。[[wiki/sources/stick-to-what-you-know-a-study-of-knowledge-aligned-supervised-fine-tuning]]
が 4 手法を 3 つのフック（GATE / SOURCE / UNKNOWN）＋2 つのモデル選択だけで統一整理している。
この抽象化自体が個々の手法より寿命が長そうな成果である。

🔴 **ただし「改善」の正体は保守化である**。Recall Rewrite は FActScore を
WildHalu 74.4→84.1・Bios 34.1→76.4 に引き上げるが、同時に

- supported claim の総数が Bios で **−49.4%**
- 拒否が 500 件中 4 → **252 件**

**FActScore は拒否を満点扱いする指標**なので、この設計を知らずに主表を読むと改善幅を
大きく過大評価する（著者自身が p.6 で明言）。事実性が上がったのではなく、
**言わなくなった**というのが実態に近い。

⚠️ **拒否はジャンルを越えて漏れる**: IFEval の −3.2pt は、訓練データの拒否例が
**創作タスク（ジョーク・詩・なぞなぞ）へ意図せず一般化した**ことで全部説明できる。
拒否した 30/541 件での精度は 66.7% → 13.3% に落ちる一方、拒否フレーズを含まない 504 件では
56.5% vs 56.3% と同水準。over-refusal は**コード回答に偏る**（拒否の 31% vs 非拒否の 14%）。

🔑 **「モデル自身の出力＝モデルが知っていること」ではない**: 自己生成でゴールドを置換する
FLAME は同一設定で標準 SFT を一切改善しない。**token-level 尤度より、言い換え 5 問への
回答の一貫性という行動レベルの probing のほうが当たる**（→ [[wiki/concepts/sft-data-selection]]）。

なお著者自身がパイプラインの誤除去を数えており（除去 8,199 件中 392 件は 10 回中 6 回以上
entail されているのに誤除去、1,575 件は contradiction 0 件のまま除去）、
「スケール可能なレシピというより**高精度な診断的介入**」と位置づけている。

## 追記（2026-11-28）: OPD との比較

成功 teacher 軌跡の rejection sampling SFT は SWE-bench Verified で 54.7%、OPD（online 56.3〜57.7%、CARE-OPD 59.5%）に劣る。[[wiki/sources/collect-for-coverage-replay-with-evidence-adaptive-and-efficient-on-policy-distillation-for-long-horizon-agents]]。

## 批判

- 高品質な（指示, 応答）ペアの作成コストが高い
- 過学習しやすい: 静的データセットでエポック数を増やすと表面的な記憶を誘発する
- SFT だけでは安全性やヘルプフルネスの最適化が不十分で、選好最適化（RLHF/DPO）が追加で必要

## Kolibri の SFT（Aleph Alpha 2026）

- [[wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]] は、Kolibri ベースモデルから 4,000 ステップ・約 268B トークン（256k トークンのパック系列）で SFT すると報告している（3.1.4, p.68）。データは MergeMix（スペシャリストのマージで混合の順位を見積もる）でプールから混合を選ぶ（3.1.3, p.66–p.67）。
- 推論努力は none・low・medium・high の 4 水準のシステムプロンプトで切り替える単一のハイブリッドモデルで、ラベルは（データセット、難易度）の参照グループごとの推論長の百分位から確率的に割り当てる。14 ベンチマークの平均スコアは none 38.4、low 64.9、high 67.8 と報告している（3.1.2.2, p.61–p.64）。
- ドイツ語の推論データを増やすと、AIME'26 DE の rollout のうち正解かつドイツ語の割合が上がり（de-0 の 42.3% に対し de-16 は +23.5 ポイント）、ループ率も上がる（+15.2）と報告している（Table 51, p.168）。1 モデル・1 レシピの報告で、一般化は示されていない。

## Connections

- [[wiki/concepts/instruction-tuning]] — SFT の特化形。(指示, 応答) 形式 × 応答のみ loss マスクのパターン
- [[wiki/concepts/pre-training-fine-tuning]] — SFT は事前学習 → ファインチューニングパラダイムの具体的適用
- [[wiki/concepts/lora]] — SFT のパラメータ効率的な実装手段
- [[wiki/concepts/qlora]] — メモリ制約下での SFT 実現手段
- [[wiki/concepts/alignment]] — SFT は RLHF/DPO の前段ステージ
- [[wiki/concepts/dpo]] — SFT 後の選好最適化手法
- [[wiki/concepts/assistant-only-loss]] — SFT における損失マスキングの詳細
- [[wiki/concepts/dual-channel-loss]] — GPT-OSS 固有の SFT 損失設計
- [[wiki/concepts/full-parameter-fine-tuning]] — 全パラメータ更新による SFT
- [[wiki/concepts/trl-framework]] — SFTTrainer を提供する標準フレームワーク
- [[wiki/sources/finetuning-cookbook]] — SFT レシピ（第4章）
- [[wiki/sources/build-llm-from-scratch]] — インストラクション SFT のスクラッチ実装
- [[wiki/sources/llms-in-production]] — 本番環境での SFT 戦略
- [[wiki/entities/llama-3.2-1b-instruct-qa-v4]] — 全パラメータ SFT の実験記録
- [[wiki/entities/gpt-oss-fine-tuning]] — GPT-OSS-20B への LoRA SFT 実装
- [[wiki/entities/peft]] — SFT と統合される PEFT ライブラリ（40+ 手法対応）
- [[wiki/concepts/parameter-efficient-fine-tuning]] — PEFT 手法の全体分類体系
- [[wiki/concepts/llama-3]] — 6 ラウンド反復 SFT の代表実装事例
- [[wiki/sources/llama-3-herd-of-models]] — 反復 SFT パイプラインの一次資料（Meta, 2024）
- [[wiki/sources/olmo-3-tech-report]] — Dolci Think SFT（合成思考トレース SFT）の実装事例（AI2, 2025）
- [[wiki/entities/cohere]] — Region-aware SFT + SimMerge マージの開発元
- [[wiki/sources/tiny-aya-bridging-scale-multilingual-depth]] — 地域別 SFT + SimMerge マージパターンの詳細（Cohere Labs / Cohere, 2026）
- [[wiki/sources/massive-supervised-fine-tuning-experiments-llm-alignment]] — 1,070 モデル規模の統制実験（Perplexity Is Key・中間層仮説・1k で十分・LoRA≈全パラメータ, llm-jp / EMNLP 2025）
- [[wiki/concepts/perplexity]] — SFT データ適合度の予測指標としての PPL
- [[wiki/concepts/sft-data-selection]] — SFT データ選定チェックリスト（低 PPL 優先・1k・LoRA・中間層モニタ）
- [[wiki/sources/kolibri-a-sovereign-european-model-on-the-pareto-frontier]] — Kolibri 技術報告（上記の追記の出典）
- [[wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think]] — 2026-11-28 追記: 「SFT は忘却しやすい」は学習率・バッチサイズの選び方に強く依存する。新タスク利得と retention の和（U_LR）で選ぶと素の SFT が自己蒸留 SDFT と同等（Qwen2.5-7B/14B。MBE のみ SDFT 優位）。8B MMLU では SFT の既存能力変化が −33.00→+0.55 pp（Table 4）
- [[wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift]] — 2026-11-28 追記。off-policy 蒸留は教師補完への SFT に帰着し、ED のドメインシフト下で RLVR に勝つ（「SFT は記憶、RL は汎化」の逆の結果）
- [[wiki/sources/sage-med-scaling-medical-multimodal-intelligence]] — 2026-11-28 追記: 医療 MLLM の 3 段階 SFT（指示アライメント→タスク多様化→選択的洗練・計 6.1M/9.6M/6.2M 件）。段階ごとのマクロ平均利得を ablation で提示。
- [[wiki/sources/webvibe-multimodal-interactive-website-generation-via-reverse-synthesis-and-visual-self-distillation]] — 2026-11-28 追記: 逆合成した検証済み Web サイトデータでの SFT。検証ゲートの有無で Score 47.10 対 54.58、データ量を 5K から 32K に増やすと 47.83 から 62.44、エポック追加で 62.44 から 69.71。SFT 後に反復ループの失敗が増える点も報告。
