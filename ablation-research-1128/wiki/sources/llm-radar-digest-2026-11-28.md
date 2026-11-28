---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: llm-radar (HF Daily Papers / arXiv API / HF Hub trending)
tags: [radar, llm, trend]
confidence: medium
---

# LLM Radar ダイジェスト 2026-11-28

## Citation

- 収集日: 2026-11-28（収集窓: arXiv 72 時間）。スクリプト `collect.py` の出力に基づく。
- 件数: HF Daily Papers 50 件・arXiv 162 件・arXiv 生成メディア 52 件・HF Hub trending 30 件・生成タスク別 trending 59 件を収集した。提示済み 45 件・時間窓外 133 件・キーワード不一致 53 件・クロスソース重複 25 件・trendingScore 不足 21 件を除き、論文 242 件・モデル 41 件を候補とした（warnings なし。arXiv は API 経路で取得）。
- 重点: Curator の指定により、中華系モデル（Qwen3.8-Flash-Next / Qwen3.8-27B・GLM-5.3・DeepSeek-V4.1 系）の最新情報、最近のモデルの学習手法、アライメント、ablation、VLM 学習を優先して格付けした。**この 72 時間に、これらのモデルそのものを扱う論文はなかった**。そのため、各モデルのアーキテクチャに直結する論文を上位に置いた。
- 深掘り: Curator の指示により、上位 120 件と、新モデルのモデルカードが参照する論文 16 本（調査済み 2 本を除く）の計 136 本を `/paper-report` に回した。OCR は ws2-arc の vLLM（GLM-OCR）で行った。論文のないモデルは、一次ファイル（config.json 等）を [[wiki/catalog/model-architectures-catalog]] へ収録した。
- 注意: 本ページは一覧と格付けの記録である。各論文の内容と数値は、個別の sources ページを正とする。

## Summary

中心は、線形注意とループ構造という 2 つのアーキテクチャ系統の学習安定性と設計原理だった。Qwen3.8 系が採用する Gated DeltaNet の系列で、次世代版（GDN-2）について、長コンテキスト学習で発散する原因と対策を示した論文が、HF Daily で最多の upvote（124）を集めた。Looped Transformer では、ループ間で KV を受け渡す設計（MoLT）、looped MoE の利得からパラメータ再訪の効果だけを取り出す ablation（LoopTitan）、同じ予算の条件でのスケーリング則の 3 本がそろった。

学習手法とアライメントの側では、多教師の on-policy distillation で VLM のスペシャリストを統合する手法（Uni-MOPD）、「SFT は忘却しやすい」という通説への反論、Flow-GRPO の改善をスキル別に分解した分析が目立った。中華系の設計を他社が採り入れた例として、Kimi Delta Attention を使った Yandex の 80B-A3B があった。DeepSeek-V4 のネイティブ sparse attention を前提にした投機的デコーディング（DFly2）も出ている。

## Key claims

### 🔴 深掘り推奨（3 本）

- **Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability**（arXiv:2611.34051・▲124）— GDN-2 は消去と書き込みをチャネルごとに独立に制御する。長コンテキスト学習の失敗は、消去で読み出し方向と書き換え方向が非対称になり、非正規な消去作用素が生じることに起因する、と特定した。Qwen3.8-27B の text 側は Gated DeltaNet 48 層と full attention 16 層のハイブリッドだが、Qwen 系の GDN はスカラー erase で、この失敗モードは理論上起きない（論文 p.4 の記述に基づく推測。Qwen での直接検証は論文にない）。関係するのは GDN 系列の設計判断の理解までである。→ [[wiki/sources/stable-gated-deltanet-2-understanding-and-mitigating-recurrent-state-instability]]・[[wiki/concepts/gated-deltanet]]
- **Mixture-of-Loops Transformer**（arXiv:2611.34923・▲73）— ループ間で受け渡す情報を KV メモリと捉え、深さとループをまたいで選択的に再利用する（MoLA）。Primula 設計書 §2.4 の「層間 KV 共有・ループ単位切替」の先行研究候補にあたる。→ [[wiki/clips/primula-2b-pretraining-design]]
- **Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists**（arXiv:2611.34397）— 多教師 OPD で、生徒の初期化を設計変数として扱う。学習なしの統合で強い出発点を作り、蒸留手順そのものは単純に保つ。→ [[wiki/threads/opd-gain-distillation-or-self-improvement]]

### 🟡 注目（10 本）

- **LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?**（arXiv:2611.34821）— looped MoE の利得から、ネットワーク形状や残差スケールの寄与を対照実験で切り分け、パラメータ再訪だけの効果を測った。
- **Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation**（arXiv:2611.34276）— 同じパラメータ数・同じ FLOPs の条件で、gated inner-loop とループのパラメータ配分を比較した。
- **AliceAI-Foundation-80B-A3B-Base**（arXiv:2611.34529）— Yandex による Apache-2.0 の MoE。Kimi Delta Attention と full attention のハイブリッドで、Attention Residuals と Muon を使い、17.5T トークンで事前学習した。
- **DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity**（arXiv:2611.34776）— DeepSeek-V4 や Hy4 のようなネイティブ sparse attention のターゲットと、ドラフタがスパース性を共有する。
- **Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think**（arXiv:2611.34579）— 忘却の主因を SFT の off-policy 性に求める見方に反論している。
- **Let Vision-Language Models Generate Images through Their Representations**（arXiv:2611.31237・▲27）— VLM を画像生成に使うときの壁を、理解用と生成用の視覚表現の違いに求めた。
- [画像] **What Does RL Post-Training Teach Text-to-Image Models? A Skill-Wise Analysis of Flow-GRPO**（arXiv:2611.33316）— GenEval の改善を pass@k でスキル別に分解した。
- **Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents**（arXiv:2611.34756）— 長い軌跡を扱うエージェント向けの、prefix replay 型 OPD の改良。
- **Repairing the Trustworthiness of Distilled Language Models**（arXiv:2611.34831）— 蒸留で劣化した信頼性を、蒸留コーパスなしで局所的に修復する。
- **FlyingStart: Learned Cross-Token Warm Starts for Fixed-Point Decoding in Recurrent-Depth Language Models**（arXiv:2611.34492）— recurrent-depth LM の固定点反復で、初期値を直前トークンから予測する。

### ⚪ 流し見（2 本）

- DocSEAM: Bidirectional Cross-Page Encoding for Multi-Page Document Understanding（arXiv:2611.34420）
- LatentCP-DPO: Conformal Pessimism for DPO with Finite-Sample Guarantees（arXiv:2611.34275）

### ピックアップ外

候補 242 件のうち 227 件。このうち 105 件は、Curator の指示で上位 120 件の枠に入れて `/paper-report` に回した。除外したのは主に、ロボティクス・医療・時系列・通信・最適化理論などの特定ドメイン応用や、生成ではない視覚タスクである。

### 新モデル

- LLM / VLM: `inclusionAI/Ling-3.2-air`（新規・中華系）、`baidu/ERNIE-5.5-Flash-Preview`（ERNIE-5.5 系の新バリアント）、`KRAFTON/Raon-1-mini`、`Aleph-Alpha/Kolibri-1.1`、`SulphurAI/Sulphur-3`、`llamaindex/OCRia-nano-1`。`prism-ml/Ternary-Bonsai-2.5-27B-GGUF` と `nari-labs/Qwen3.8-27B-NariQ-GGUF` は Qwen3.8-27B の量子化版で、元モデルとは別モデルとして扱う。
- 生成メディア: [画像] `nvidia/Nemotron-Labs-Image-30B-A3B`・`inclusionAI/Ming-Image-0.2-Design`・`krea/Krea-2-Raw` / `Krea-2-Turbo`、[動画] `sand-ai/MAGI-2-preview`・`Lakonik/pi-H3`、[3D] `0x4c48/LATO.2`、[音声] `Aratako/Drama-3-Japanese`（日本語 TTS）ほか。MiniMax-H3 の LoRA・マージなどの派生物が多数あった。
- モデルカードが arXiv を参照していたのは 8 モデル・18 本で、うち 2 本は調査済みだった（Multi-View Latent MoE、Decoding Without a Decoder）。

### 重点テーマで得られた一次情報（深掘りの結果）

- **中華系モデル**: Qwen3.8 / GLM-5.3 / DeepSeek-V4.1 そのものの tech report はなかった。ただし、他論文の実験表に構成や評価値が載っていた。[[wiki/sources/dfly2-turbocharging-long-context-speculative-decoding-by-sharing-the-target-s-sparsity]] は DeepSeek-V4.1-Flash・GLM-5.3-Flash・Hy4 flash の KV 構成を比較している。[[wiki/sources/nemotron-3-5-super-and-lightning-open-efficient-mixture-of-experts-hybrid-mamba-transformer-models-for-agentic-ai]] には、Qwen3.8-Flash-Next と GLM-5.3-Flash の評価値がある。[[wiki/sources/nariq-sub-3-bit-quantization-for-long-horizon-agentic-tasks]] は Qwen3.8-27B 向けの 3 bit 未満の量子化を扱う。
- **学習手法・ablation**: [[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]] によれば、looped MoE の利得の大半は形状変更とオプティマイザ（Muon）で説明できる。[[wiki/sources/aliceai-foundation-80b-a3b-base]] には、保持した学習文書の損失と下流スコアの順位一致が 42% しかないこと、MoE 出力の Z-loss が載っている。[[wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think]] は、SFT の忘却は学習率とバッチの設定で大きく変わると示した。
- **VLM 学習**: [[wiki/sources/strong-starts-simple-recipes-unified-multi-teacher-on-policy-distillation-from-multimodal-specialists]] は、学習なしの均等マージを初期値にした多教師 OPD である。[[wiki/sources/let-vision-language-models-generate-images-through-their-representations]] は、凍結した Qwen3.5-9B に生成機能を後付けしている。[[wiki/sources/cosmos-3-omnimodal-world-models-for-physical-ai]] は、Qwen3-VL 初期化の omnimodal MoT である。
- **アライメント**: [[wiki/sources/latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees]]、[[wiki/sources/repairing-the-trustworthiness-of-distilled-language-models]]、[[wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety]]、[[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]]。
- **モデルカード参照論文の注意**: 16 本のうち多くは、本文に当該 HF モデルへの言及がなかった（Nemotron-Labs-Image・Inkling-2-Mini GSQ・Kolibri-1.1・ERNIE-5.5-Flash-Preview・LATO.2 など）。モデルとの対応は「カードが参照している」以上には確認できていない。

### 個別ページ（136 本）

いずれも `/paper-report` で作成し、検証エージェントの判定は全件 PASS。番号は投入順。

**🔴🟡⚪（順位 1〜15）**

1. [[wiki/sources/stable-gated-deltanet-2-understanding-and-mitigating-recurrent-state-instability]]（arXiv:2611.34051）
2. [[wiki/sources/mixture-of-loops-transformer]]（arXiv:2611.34923）
3. [[wiki/sources/strong-starts-simple-recipes-unified-multi-teacher-on-policy-distillation-from-multimodal-specialists]]（arXiv:2611.34397）
4. [[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]]（arXiv:2611.34821）
5. [[wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]]（arXiv:2611.34276）
6. [[wiki/sources/aliceai-foundation-80b-a3b-base]]（arXiv:2611.34529）
7. [[wiki/sources/dfly2-turbocharging-long-context-speculative-decoding-by-sharing-the-target-s-sparsity]]（arXiv:2611.34776）
8. [[wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think]]（arXiv:2611.34579）
9. [[wiki/sources/let-vision-language-models-generate-images-through-their-representations]]（arXiv:2611.31237）
10. [[wiki/sources/what-does-rl-post-training-teach-text-to-image-models-a-skill-wise-analysis-of-flow-grpo]]（arXiv:2611.33316）
11. [[wiki/sources/collect-for-coverage-replay-with-evidence-adaptive-and-efficient-on-policy-distillation-for-long-horizon-agents]]（arXiv:2611.34756）
12. [[wiki/sources/repairing-the-trustworthiness-of-distilled-language-models]]（arXiv:2611.34831）
13. [[wiki/sources/flyingstart-learned-cross-token-warm-starts-for-fixed-point-decoding-in-recurrent-depth-language-models]]（arXiv:2611.34492）
14. [[wiki/sources/docseam-bidirectional-cross-page-encoding-for-multi-page-document-understanding]]（arXiv:2611.34420）
15. [[wiki/sources/latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees]]（arXiv:2611.34275）

**ピックアップ外から Curator 指定で追加（順位 16〜120）**

16. [[wiki/sources/os-omni-benchmarking-generalist-computer-using-agents-on-long-horizon-workflows-across-platforms]]（arXiv:2611.34232）
17. [[wiki/sources/proxygenbench-benchmarking-proxy-guided-video-generation]]（arXiv:2611.34457）
18. [[wiki/sources/entangle-scaling-human-video-in-context-world-action-models-across-unseen-tasks-and-contexts]]（arXiv:2611.28732）
19. [[wiki/sources/solve-vision-with-code-coding-agents-are-stronger-visual-reasoners-than-video-models]]（arXiv:2611.34813）
20. [[wiki/sources/stateweaver-multi-agent-coordination-of-story-state-transitions-for-long-horizon-video-generation]]（arXiv:2611.34290）
21. [[wiki/sources/drbench-pro-a-knowledge-centric-benchmark-for-professional-deep-research-agents]]（arXiv:2611.34852）
22. [[wiki/sources/playfulness-as-feedback-for-agentic-game-development]]（arXiv:2611.33457）
23. [[wiki/sources/shownow-fine-grained-speculative-streaming-for-responsive-world-models]]（arXiv:2611.34693）
24. [[wiki/sources/worldbridge-bridging-scattered-views-for-coherent-3d-world-generation]]（arXiv:2611.34079）
25. [[wiki/sources/letting-models-manage-their-own-context-where-we-stand]]（arXiv:2611.34147）
26. [[wiki/sources/speak-when-you-see-it-proactive-task-assistants-should-wait-for-evidence-not-the-clock]]（arXiv:2611.30895）
27. [[wiki/sources/demystifying-the-autoresearch-harness-how-context-and-skills-shape-self-evolving-agents]]（arXiv:2611.28244）
28. [[wiki/sources/single-database-rewards-are-hackable-counterfactual-execution-for-trustworthy-text-to-sql-rl]]（arXiv:2611.34363）
29. [[wiki/sources/lost-in-translation-not-in-confidence-benchmarking-and-calibrating-multilingual-decision-models]]（arXiv:2611.33307）
30. [[wiki/sources/when-an-ai-agent-makes-a-mistake-in-a-database-what-decides-the-damage]]（arXiv:2611.30483）
31. [[wiki/sources/when-every-rollout-fails-splicing-learner-conditioned-options-into-long-horizon-agent-rl]]（arXiv:2611.34777）
32. [[wiki/sources/aichipbench-benchmarking-llm-agents-for-automated-ai-accelerator-design]]（arXiv:2611.33093）
33. [[wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift]]（arXiv:2611.30334）
34. [[wiki/sources/generation-as-reverse-encoding]]（arXiv:2611.34782）
35. [[wiki/sources/efficient-video-retrieval-augmented-generation-via-token-allocation]]（arXiv:2611.32938）
36. [[wiki/sources/revisiting-llms-as-context-engineers]]（arXiv:2611.30494）
37. [[wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety]]（arXiv:2611.28849）
38. [[wiki/sources/a-mesh-for-every-moment]]（arXiv:2611.34939）
39. [[wiki/sources/anycam-anything-can-represent-camera-for-video-generation]]（arXiv:2611.34944）
40. [[wiki/sources/improving-and-expanding-video-editing-capabilities-without-videos]]（arXiv:2611.34941）
41. [[wiki/sources/can-image-generation-help-visual-reasoning-an-empirical-study]]（arXiv:2611.34935）
42. [[wiki/sources/diverse-alternative-reasoning-traces-for-hard-math-problems]]（arXiv:2611.34928）
43. [[wiki/sources/bench-benchmarking-multi-user-task-completion-in-shared-interaction-voice-agents]]（arXiv:2611.34920）
44. [[wiki/sources/livevae-causal-window-attention-makes-efficient-streaming-video-vae]]（arXiv:2611.34912）
45. [[wiki/sources/agentic-longlive-asynchronous-agentic-memory-for-long-video-generation]]（arXiv:2611.34907）
46. [[wiki/sources/how-much-do-coding-agents-over-edit-and-why-an-empirical-study-of-unneeded-edits-in-repository-level-agent-patches]]（arXiv:2611.34875）
47. [[wiki/sources/probing-visual-idiosyncrasies-in-text-to-image-models]]（arXiv:2611.34843）
48. [[wiki/sources/knowledge-base-gradient-descent-self-structuring-learning-through-question-answering]]（arXiv:2611.34841）
49. [[wiki/sources/diffusion-steering-via-adaptive-reward-estimation-and-resampling]]（arXiv:2611.34839）
50. [[wiki/sources/the-linguistic-knowledge-benchmark-do-language-models-know-the-foundations-of-early-grade-literacy]]（arXiv:2611.34823）
51. [[wiki/sources/vulnsafe-measuring-vulnerability-aware-relational-safety-in-large-language-models]]（arXiv:2611.34819）
52. [[wiki/sources/personafactory-stylistic-user-prompt-augmentation-with-synthetic-persona-bank]]（arXiv:2611.34785）
53. [[wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination]]（arXiv:2611.34762）
54. [[wiki/sources/one-model-many-modes-evolving-system-prompt-ensembles-for-creative-generation]]（arXiv:2611.34760）
55. [[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]]（arXiv:2611.34758）
56. [[wiki/sources/what-is-a-theory-worth-to-an-llm-solver-measuring-inducing-and-merging-theories-in-context]]（arXiv:2611.34751）
57. [[wiki/sources/briar-martingale-belief-smoothing-on-bifurcation-guided-reasoning-trees]]（arXiv:2611.34746）
58. [[wiki/sources/how-well-do-vision-language-scene-graphs-serve-as-memory-for-embodied-question-answering]]（arXiv:2611.34745）
59. [[wiki/sources/worldinteract-controllable-streaming-video-generation-for-multi-material-interactions]]（arXiv:2611.34730）
60. [[wiki/sources/bigger-model-or-bigger-table-how-much-backbone-a-chorus-n-gram-module-replaces]]（arXiv:2611.34725）
61. [[wiki/sources/maco-rl-scaling-agent-capabilities-with-mixed-task-reinforcement-learning]]（arXiv:2611.34703）
62. [[wiki/sources/a-failure-driven-data-flywheel-for-post-training-vision-language-action-models]]（arXiv:2611.34698）
63. [[wiki/sources/povi-agentic-poetry-to-video-generation-with-knowledge-grounding-and-figurative-understanding]]（arXiv:2611.34690）
64. [[wiki/sources/find-the-clue-not-the-scene-rethinking-reasoning-for-entity-recognition-in-vision-language-models]]（arXiv:2611.34681）
65. [[wiki/sources/neural-rendering-compiler-generative-video-models-as-programmable-renderers]]（arXiv:2611.34680）
66. [[wiki/sources/learning-to-be-truncated-preparing-llm-checkpoints-for-svd-compression]]（arXiv:2611.34667）
67. [[wiki/sources/do-we-still-need-reinforcement-learning-when-we-can-read-the-world-model]]（arXiv:2611.34656）
68. [[wiki/sources/ree-a-scientific-research-entrance-exam-for-ai-agents]]（arXiv:2611.34646）
69. [[wiki/sources/zerohero-training-small-language-agents-from-scratch]]（arXiv:2611.34635）
70. [[wiki/sources/home-toward-practical-harness-optimization-of-memory-systems-for-ai-assistants]]（arXiv:2611.34624）
71. [[wiki/sources/visualmontage-manipulating-the-beliefs-of-vision-language-agents-with-authentic-image-sequences]]（arXiv:2611.34603）
72. [[wiki/sources/sage-med-scaling-medical-multimodal-intelligence]]（arXiv:2611.34575）
73. [[wiki/sources/recalling-the-past-to-answer-the-present-context-aware-multi-evidence-reasoning-for-streaming-video-question-answering]]（arXiv:2611.34545）
74. [[wiki/sources/has-hierarchical-adaptive-frame-sampling-for-video-understanding]]（arXiv:2611.34544）
75. [[wiki/sources/pura-video-token-pruning-via-unified-spatiotemporal-redundancy-assessment]]（arXiv:2611.34521）
76. [[wiki/sources/know-the-design-pick-the-attack-sentence-keyed-watermarks-for-llms]]（arXiv:2611.34505）
77. [[wiki/sources/egousebench-benchmarking-computer-use-agents-under-evolving-first-person-contexts]]（arXiv:2611.34466）
78. [[wiki/sources/scenedesigner-a-unified-9-dof-pose-control-framework-for-t2i-and-t2v-generation]]（arXiv:2611.34461）
79. [[wiki/sources/preservereward-reliable-consistency-reward-modeling-for-image-editing-via-dual-teacher-on-policy-self-distillation]]（arXiv:2611.34446）
80. [[wiki/sources/vsft-learning-to-verbally-tune-agents-at-test-time]]（arXiv:2611.34440）
81. [[wiki/sources/most-of-the-way-there-turning-a-strong-video-prior-into-an-action-conditioned-world-model]]（arXiv:2611.34435）
82. [[wiki/sources/semproxy-semantic-3d-proxies-for-controllable-agentic-3d-modeling]]（arXiv:2611.34414）
83. [[wiki/sources/any-rate-half-bit-multi-precision-llm-quantization-with-coded-bit-planes]]（arXiv:2611.34402）
84. [[wiki/sources/evolink-bench-a-benchmark-for-evaluating-self-evolving-agents-in-long-horizon-interdependent-task-streams]]（arXiv:2611.34400）
85. [[wiki/sources/when-skills-fail-to-compose-compatibility-and-retention-in-language-models]]（arXiv:2611.34398）
86. [[wiki/sources/under-the-influence-of-what-a-controlled-evaluation-of-influence-functions]]（arXiv:2611.34373）
87. [[wiki/sources/contra-a-training-framework-for-effective-contextual-retrieval-via-prefix-generation]]（arXiv:2611.34366）
88. [[wiki/sources/learning-from-unreliable-operator-references-claim-level-rewards-for-customer-support-agents]]（arXiv:2611.34341）
89. [[wiki/sources/puzzling-bench-evaluating-language-models-on-23-777-human-written-puzzles-with-community-verified-answers]]（arXiv:2611.34331）
90. [[wiki/sources/meterrouter-budget-aware-dynamic-routing-for-multi-agent-systems]]（arXiv:2611.34327）
91. [[wiki/sources/postmesh-self-rewarded-preference-post-training-for-flow-based-artist-mesh-generation]]（arXiv:2611.34319）
92. [[wiki/sources/irtiqa-evolving-in-english-evaluated-in-urdu-does-agent-self-evolution-transfer-from-english-to-urdu-and-code-switched-input]]（arXiv:2611.34303）
93. [[wiki/sources/webvibe-multimodal-interactive-website-generation-via-reverse-synthesis-and-visual-self-distillation]]（arXiv:2611.34292）
94. [[wiki/sources/rehearse-in-3d-render-in-2d-physically-consistent-and-editable-robot-world-models]]（arXiv:2611.34288）
95. [[wiki/sources/semantic-state-reading-for-joint-image-semantic-diffusion-transformers]]（arXiv:2611.34279）
96. [[wiki/sources/tore-token-wise-taylor-order-selection-via-decomposed-residual-error-estimation-for-diffusion-acceleration]]（arXiv:2611.34261）
97. [[wiki/sources/navigent-a-geometry-grounded-agentic-framework-for-vision-language-navigation]]（arXiv:2611.34249）
98. [[wiki/sources/vibevideoagent-closing-the-perceptual-loop-for-code-driven-video-generation]]（arXiv:2611.34237）
99. [[wiki/sources/prove-mitigating-long-horizon-llm-collusion-with-reinforcement-learning-from-verified-evidence]]（arXiv:2611.34215）
100. [[wiki/sources/beyond-logits-coherent-hallucination-mitigation-via-attention-contrastive-decoding]]（arXiv:2611.34207）
101. [[wiki/sources/loop4d-embodied-world-modeling-with-4d-vaes-and-looped-diffusion-transformers]]（arXiv:2611.34199）
102. [[wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection]]（arXiv:2611.34183）
103. [[wiki/sources/lost-in-the-grid-where-multimodal-llms-fail-between-seeing-and-planning]]（arXiv:2611.34152）
104. [[wiki/sources/spe3dup-faithful-trajectory-distillation-for-fast-image-to-3d-generation]]（arXiv:2611.34141）
105. [[wiki/sources/agent-as-a-verifier-from-scores-to-evidence-for-general-verification]]（arXiv:2611.34132）
106. [[wiki/sources/exploring-the-design-factors-of-pixel-space-diffusion]]（arXiv:2611.34093）
107. [[wiki/sources/sparc-geometry-guided-attention-pruning-for-long-horizon-camera-controlled-video-generation]]（arXiv:2611.34064）
108. [[wiki/sources/understanding-diffusion-acceleration-methods-trade-offs-and-open-questions]]（arXiv:2611.34056）
109. [[wiki/sources/fastergrn-reducing-the-refinement-redundancy-for-accelerating-generative-refinement-networks]]（arXiv:2611.33982）
110. [[wiki/sources/instructtts-opd-on-policy-distillation-for-multi-objective-instruction-following-tts]]（arXiv:2611.33937）
111. [[wiki/sources/deltarae-derivative-tokenization-for-long-video-generation]]（arXiv:2611.33886）
112. [[wiki/sources/layoutrecall-preserving-appearance-in-multi-round-3d-layout-controlled-image-editing]]（arXiv:2611.33885）
113. [[wiki/sources/x-matte-vae-free-pixel-space-flow-matching-for-single-step-image-matting]]（arXiv:2611.33874）
114. [[wiki/sources/driftwam-faster-world-action-models-via-action-aware-video-drifting]]（arXiv:2611.33797）
115. [[wiki/sources/scanar-parallel-row-scan-decoding-for-efficient-image-generation-in-unified-autoregressive-models]]（arXiv:2611.33761）
116. [[wiki/sources/vivaworld-long-horizon-video-world-model-with-compositional-3d-priors]]（arXiv:2611.33591）
117. [[wiki/sources/dreamtour-layout-steering-for-training-free-world-exploration]]（arXiv:2611.33378）
118. [[wiki/sources/jetdiffusion-pushing-the-speed-limits-of-video-generation-with-nvfp4-sparse-attention]]（arXiv:2611.33268）
119. [[wiki/sources/teaching-time-without-losing-general-retrieval-adapting-multimodal-embeddings-for-time-sensitive-video-retrieval]]（arXiv:2611.32971）
120. [[wiki/sources/look-back-reinforcement-learning-with-counterfactual-world-models]]（arXiv:2611.29259）

**新モデルのモデルカード参照論文（16 本）**

121. [[wiki/sources/nemotron-3-5-super-and-lightning-open-efficient-mixture-of-experts-hybrid-mamba-transformer-models-for-agentic-ai]]（arXiv:2610.38095）
122. [[wiki/sources/nemotron-3-ultra-open-efficient-mixture-of-experts-hybrid-mamba-transformer-model-for-agentic-reasoning]]（arXiv:2606.15007）
123. [[wiki/sources/cosmos-3-omnimodal-world-models-for-physical-ai]]（arXiv:2606.02800）
124. [[wiki/sources/cosmos-reason1-from-physical-common-sense-to-embodied-reasoning]]（arXiv:2503.15558）
125. [[wiki/sources/nemotron-labs-visualcreation-pixel-as-code-for-agentic-visual-creation]]（arXiv:2611.31358）
126. [[wiki/sources/gsq-highly-accurate-low-precision-scalar-quantization-for-llms-via-gumbel-softmax-sampling]]（arXiv:2604.18556）
127. [[wiki/sources/model-compression-with-exact-budget-constraints-via-riemannian-manifolds]]（arXiv:2605.00649）
128. [[wiki/sources/nariq-sub-3-bit-quantization-for-long-horizon-agentic-tasks]]（arXiv:2611.26157）
129. [[wiki/sources/qtip-quantization-with-trellises-and-incoherence-processing]]（arXiv:2406.11235）
130. [[wiki/sources/bounding-hallucinations-merlin-arthur-protocols-for-mutual-information-bounds-in-language-models]]（arXiv:2512.11614）
131. [[wiki/sources/mergemix-optimizing-mid-training-data-mixtures-via-learnable-model-merging]]（arXiv:2601.17858）
132. [[wiki/sources/echo-efficient-causal-self-recursion-beyond-auxiliary-multi-token-prediction]]（arXiv:2610.24766）
133. [[wiki/sources/virtual-head-attention]]（arXiv:2610.17959）
134. [[wiki/sources/attn-qat-4-bit-attention-with-quantization-aware-training]]（arXiv:2603.00040）
135. [[wiki/sources/kandinsky-6-0-video-foundation-models-for-synchronized-video-and-audio-generation]]（arXiv:2610.05608）
136. [[wiki/sources/lato-2-factorized-3d-mesh-generation-with-vertex-and-topology-flow]]（arXiv:2607.10623）

## What it changes in the wiki

- Gated DeltaNet の学習安定性（GDN-2）と looped 系の設計原理（MoLT・LoopTitan・looped MoE のスケーリング）について、一次資料の個別ページが加わる。
- 多教師 OPD の初期化（Uni-MOPD）が、OPD スレッドの「利得は蒸留によるのか自己改善によるのか」という問いに新しい論点を足す。
- 論文のない新モデルの構成を [[wiki/catalog/model-architectures-catalog]] に収録する。

## Connections

- 前回: [[wiki/sources/llm-radar-digest-2026-11-21]]・[[wiki/sources/llm-radar-digest-2026-11-21-image-video]]
- [[wiki/concepts/gated-deltanet]]・[[wiki/concepts/linear-attention]]・[[wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability]]
- [[wiki/threads/opd-gain-distillation-or-self-improvement]]
- [[wiki/catalog/investigated-papers-catalog]]・[[wiki/catalog/model-architectures-catalog]]
