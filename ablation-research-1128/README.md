# ablation-research-1128（コピー集）

- 作成日: 2026-11-28
- 内容: LLM Radar 2026-11-28 で `/paper-report` に回した論文 136 本のページと、関連する wiki ページ、ablation の抽出メモのコピー
- 元: Gaia-Personal（`wiki/`）。コピー時点のスナップショットで、元とは同期しない
- wiki ページは元のディレクトリ構成（`wiki/<種別>/`）のまま置いた。`[[wiki/...]]` のリンク先パスはそのまま対応するが、今回コピーしていないページへのリンクは切れる
- 選定基準:
  - 論文ページは、今回の 136 本をすべて入れた（拒否除去系・対照実験系の両方の素材になるため）
  - 概念ページは、拒否除去・ステアリング・安全性と、ablation の報告・ループ構造・忘却・蒸留に関わるものに限った
  - self/・catalog/・journal は対象外。clips は、ablation の設計を含む Primula の設計書だけを入れた
- 前回のコピー集: [`../ablation-research/`](../ablation-research/README.md)（Heretic と abliteration ツール群・2026-11-22）

## 調査記録

- `ablation-research-1128.md` — 今回の論文解析で分かった ablation の知見（拒否除去系と対照実験系）

## notes/（抽出メモ）

- `notes/ablation-notes-01-068.md` — 投入順 1〜68 の論文ごとの ablation 抽出と横断の傾向。見出しの番号は投入順と同じ
- `notes/ablation-notes-069-136.md` — 投入順 69〜136 の分。**見出しの番号（01〜68）に 68 を足すと投入順になる**（例: 「34.」＝投入順 102）
- `notes/paper-index.tsv` — 投入順・格付け（red / yellow / white / out＝ピックアップ外から追加 / model＝モデルカード参照論文）・arXiv ID・ページ名

抽出は、エージェントが各ページの ablation・分析の節と、キーワードで拾った箇所を読んで行った。全文の網羅ではない。ablation があったのは 115 本（1〜68 で 55 本、69〜136 で 60 本）。

## wiki/sources（論文ページ 136 本＋ダイジェスト）

- `wiki/sources/llm-radar-digest-2026-11-28.md` — 今回のダイジェスト（格付け・重点テーマの一次情報・136 本の一覧）

| 投入順 | 格付け | arXiv | ページ | タイトル |
|---|---|---|---|---|
| 1 | 🔴 | 2611.34051 | `wiki/sources/stable-gated-deltanet-2-understanding-and-mitigating-recurrent-state-instability.md` | Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability |
| 2 | 🔴 | 2611.34923 | `wiki/sources/mixture-of-loops-transformer.md` | Mixture-of-Loops Transformer |
| 3 | 🔴 | 2611.34397 | `wiki/sources/strong-starts-simple-recipes-unified-multi-teacher-on-policy-distillation-from-multimodal-specialists.md` | Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists |
| 4 | 🟡 | 2611.34821 | `wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts.md` | LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts? |
| 5 | 🟡 | 2611.34276 | `wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation.md` | Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation |
| 6 | 🟡 | 2611.34529 | `wiki/sources/aliceai-foundation-80b-a3b-base.md` | AliceAI-Foundation-80B-A3B-Base |
| 7 | 🟡 | 2611.34776 | `wiki/sources/dfly2-turbocharging-long-context-speculative-decoding-by-sharing-the-target-s-sparsity.md` | DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity |
| 8 | 🟡 | 2611.34579 | `wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think.md` | Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think |
| 9 | 🟡 | 2611.31237 | `wiki/sources/let-vision-language-models-generate-images-through-their-representations.md` | Let Vision-Language Models Generate Images through Their Representations |
| 10 | 🟡 | 2611.33316 | `wiki/sources/what-does-rl-post-training-teach-text-to-image-models-a-skill-wise-analysis-of-flow-grpo.md` | What Does RL Post-Training Teach Text-to-Image Models? A Skill-Wise Analysis of Flow-GRPO |
| 11 | 🟡 | 2611.34756 | `wiki/sources/collect-for-coverage-replay-with-evidence-adaptive-and-efficient-on-policy-distillation-for-long-horizon-agents.md` | Collect for Coverage, Replay with Evidence: Adaptive and Efficient On-Policy Distillation for Long-Horizon Agents |
| 12 | 🟡 | 2611.34831 | `wiki/sources/repairing-the-trustworthiness-of-distilled-language-models.md` | Repairing the Trustworthiness of Distilled Language Models |
| 13 | 🟡 | 2611.34492 | `wiki/sources/flyingstart-learned-cross-token-warm-starts-for-fixed-point-decoding-in-recurrent-depth-language-models.md` | FlyingStart: Learned Cross-Token Warm Starts for Fixed-Point Decoding in Recurrent-Depth Language Models |
| 14 | ⚪ | 2611.34420 | `wiki/sources/docseam-bidirectional-cross-page-encoding-for-multi-page-document-understanding.md` | DocSEAM: Bidirectional Cross-Page Encoding for Multi-Page Document Understanding |
| 15 | ⚪ | 2611.34275 | `wiki/sources/latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees.md` | LatentCP-DPO: Conformal Pessimism for DPO with Finite-Sample Guarantees |
| 16 | 追加 | 2611.34232 | `wiki/sources/os-omni-benchmarking-generalist-computer-using-agents-on-long-horizon-workflows-across-platforms.md` | OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms |
| 17 | 追加 | 2611.34457 | `wiki/sources/proxygenbench-benchmarking-proxy-guided-video-generation.md` | ProxyGenBench: Benchmarking Proxy-Guided Video Generation |
| 18 | 追加 | 2611.28732 | `wiki/sources/entangle-scaling-human-video-in-context-world-action-models-across-unseen-tasks-and-contexts.md` | Entangle: Scaling Human-Video In-Context World-Action Models across Unseen Tasks and Contexts |
| 19 | 追加 | 2611.34813 | `wiki/sources/solve-vision-with-code-coding-agents-are-stronger-visual-reasoners-than-video-models.md` | Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models |
| 20 | 追加 | 2611.34290 | `wiki/sources/stateweaver-multi-agent-coordination-of-story-state-transitions-for-long-horizon-video-generation.md` | StateWeaver: Multi-Agent Coordination of Story-State Transitions for Long-Horizon Video Generation |
| 21 | 追加 | 2611.34852 | `wiki/sources/drbench-pro-a-knowledge-centric-benchmark-for-professional-deep-research-agents.md` | DRBench Pro: A Knowledge-Centric Benchmark for Professional Deep Research Agents |
| 22 | 追加 | 2611.33457 | `wiki/sources/playfulness-as-feedback-for-agentic-game-development.md` | Playfulness as Feedback for Agentic Game Development |
| 23 | 追加 | 2611.34693 | `wiki/sources/shownow-fine-grained-speculative-streaming-for-responsive-world-models.md` | ShowNow: Fine-Grained Speculative Streaming for Responsive World Models |
| 24 | 追加 | 2611.34079 | `wiki/sources/worldbridge-bridging-scattered-views-for-coherent-3d-world-generation.md` | WorldBridge: Bridging Scattered Views for Coherent 3D World Generation |
| 25 | 追加 | 2611.34147 | `wiki/sources/letting-models-manage-their-own-context-where-we-stand.md` | Letting Models Manage Their Own Context: Where We Stand |
| 26 | 追加 | 2611.30895 | `wiki/sources/speak-when-you-see-it-proactive-task-assistants-should-wait-for-evidence-not-the-clock.md` | Speak When You See It: Proactive Task Assistants Should Wait for Evidence, Not the Clock |
| 27 | 追加 | 2611.28244 | `wiki/sources/demystifying-the-autoresearch-harness-how-context-and-skills-shape-self-evolving-agents.md` | Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents |
| 28 | 追加 | 2611.34363 | `wiki/sources/single-database-rewards-are-hackable-counterfactual-execution-for-trustworthy-text-to-sql-rl.md` | Single-Database Rewards Are Hackable: Counterfactual Execution for Trustworthy Text-to-SQL RL |
| 29 | 追加 | 2611.33307 | `wiki/sources/lost-in-translation-not-in-confidence-benchmarking-and-calibrating-multilingual-decision-models.md` | Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models |
| 30 | 追加 | 2611.30483 | `wiki/sources/when-an-ai-agent-makes-a-mistake-in-a-database-what-decides-the-damage.md` | When an AI agent makes a mistake in a database, what decides the damage? |
| 31 | 追加 | 2611.34777 | `wiki/sources/when-every-rollout-fails-splicing-learner-conditioned-options-into-long-horizon-agent-rl.md` | When Every Rollout Fails: Splicing Learner-Conditioned Options into Long-Horizon Agent RL |
| 32 | 追加 | 2611.33093 | `wiki/sources/aichipbench-benchmarking-llm-agents-for-automated-ai-accelerator-design.md` | AIChipBench: Benchmarking LLM Agents for Automated AI Accelerator Design |
| 33 | 追加 | 2611.30334 | `wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift.md` | When Does Reasoning Help Entity Disambiguation? Small LLMs In-Domain and Under Shift |
| 34 | 追加 | 2611.34782 | `wiki/sources/generation-as-reverse-encoding.md` | Generation as Reverse Encoding |
| 35 | 追加 | 2611.32938 | `wiki/sources/efficient-video-retrieval-augmented-generation-via-token-allocation.md` | Efficient Video Retrieval Augmented Generation via Token Allocation |
| 36 | 追加 | 2611.30494 | `wiki/sources/revisiting-llms-as-context-engineers.md` | Revisiting LLMs as Context Engineers |
| 37 | 追加 | 2611.28849 | `wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety.md` | Guarding with Judgment: Learning to Intervene for Multimodal Safety |
| 38 | 追加 | 2611.34939 | `wiki/sources/a-mesh-for-every-moment.md` | A Mesh for Every Moment |
| 39 | 追加 | 2611.34944 | `wiki/sources/anycam-anything-can-represent-camera-for-video-generation.md` | AnyCam: Anything Can Represent Camera for Video Generation |
| 40 | 追加 | 2611.34941 | `wiki/sources/improving-and-expanding-video-editing-capabilities-without-videos.md` | Improving and Expanding Video Editing Capabilities Without Videos |
| 41 | 追加 | 2611.34935 | `wiki/sources/can-image-generation-help-visual-reasoning-an-empirical-study.md` | Can image generation help visual reasoning? An empirical study |
| 42 | 追加 | 2611.34928 | `wiki/sources/diverse-alternative-reasoning-traces-for-hard-math-problems.md` | Diverse Alternative Reasoning Traces for Hard Math Problems |
| 43 | 追加 | 2611.34920 | `wiki/sources/bench-benchmarking-multi-user-task-completion-in-shared-interaction-voice-agents.md` | μ-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents |
| 44 | 追加 | 2611.34912 | `wiki/sources/livevae-causal-window-attention-makes-efficient-streaming-video-vae.md` | LiveVAE: Causal Window Attention Makes Efficient Streaming Video VAE |
| 45 | 追加 | 2611.34907 | `wiki/sources/agentic-longlive-asynchronous-agentic-memory-for-long-video-generation.md` | Agentic LongLive: Asynchronous Agentic Memory for Long Video Generation |
| 46 | 追加 | 2611.34875 | `wiki/sources/how-much-do-coding-agents-over-edit-and-why-an-empirical-study-of-unneeded-edits-in-repository-level-agent-patches.md` | How Much Do Coding Agents Over-Edit, and Why? An Empirical Study of Unneeded Edits in Repository-Level Agent Patches |
| 47 | 追加 | 2611.34843 | `wiki/sources/probing-visual-idiosyncrasies-in-text-to-image-models.md` | Probing Visual Idiosyncrasies in Text-to-Image Models |
| 48 | 追加 | 2611.34841 | `wiki/sources/knowledge-base-gradient-descent-self-structuring-learning-through-question-answering.md` | Knowledge-Base Gradient Descent: Self-Structuring Learning through Question Answering |
| 49 | 追加 | 2611.34839 | `wiki/sources/diffusion-steering-via-adaptive-reward-estimation-and-resampling.md` | Diffusion Steering via Adaptive Reward Estimation and Resampling |
| 50 | 追加 | 2611.34823 | `wiki/sources/the-linguistic-knowledge-benchmark-do-language-models-know-the-foundations-of-early-grade-literacy.md` | The Linguistic Knowledge Benchmark: Do Language Models Know the Foundations of Early-Grade Literacy? |
| 51 | 追加 | 2611.34819 | `wiki/sources/vulnsafe-measuring-vulnerability-aware-relational-safety-in-large-language-models.md` | VulnSafe: Measuring Vulnerability-Aware Relational Safety in Large Language Models |
| 52 | 追加 | 2611.34785 | `wiki/sources/personafactory-stylistic-user-prompt-augmentation-with-synthetic-persona-bank.md` | PersonaFactory: Stylistic User Prompt Augmentation with Synthetic Persona Bank |
| 53 | 追加 | 2611.34762 | `wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination.md` | TASK Memory: Beyond Text-Only Memory with Activation Steering and Knowledge Editing against Memory Hallucination |
| 54 | 追加 | 2611.34760 | `wiki/sources/one-model-many-modes-evolving-system-prompt-ensembles-for-creative-generation.md` | One Model, Many Modes: Evolving System Prompt Ensembles for Creative Generation |
| 55 | 追加 | 2611.34758 | `wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection.md` | Reading Fine-Tuning Diffs Through Lenses: Model Diffing for Backdoor Detection |
| 56 | 追加 | 2611.34751 | `wiki/sources/what-is-a-theory-worth-to-an-llm-solver-measuring-inducing-and-merging-theories-in-context.md` | What Is a Theory Worth to an LLM Solver? Measuring, Inducing, and Merging Theories in Context |
| 57 | 追加 | 2611.34746 | `wiki/sources/briar-martingale-belief-smoothing-on-bifurcation-guided-reasoning-trees.md` | BRIAR: Martingale Belief Smoothing on Bifurcation-Guided Reasoning Trees |
| 58 | 追加 | 2611.34745 | `wiki/sources/how-well-do-vision-language-scene-graphs-serve-as-memory-for-embodied-question-answering.md` | How Well Do Vision-Language Scene Graphs Serve as Memory for Embodied Question Answering? |
| 59 | 追加 | 2611.34730 | `wiki/sources/worldinteract-controllable-streaming-video-generation-for-multi-material-interactions.md` | WorldInteract: Controllable Streaming Video Generation for Multi-Material Interactions |
| 60 | 追加 | 2611.34725 | `wiki/sources/bigger-model-or-bigger-table-how-much-backbone-a-chorus-n-gram-module-replaces.md` | Bigger Model or Bigger Table? How Much Backbone a Chorus N-gram Module Replaces |
| 61 | 追加 | 2611.34703 | `wiki/sources/maco-rl-scaling-agent-capabilities-with-mixed-task-reinforcement-learning.md` | Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning |
| 62 | 追加 | 2611.34698 | `wiki/sources/a-failure-driven-data-flywheel-for-post-training-vision-language-action-models.md` | A Failure-Driven Data Flywheel for Post-Training Vision-Language-Action Models |
| 63 | 追加 | 2611.34690 | `wiki/sources/povi-agentic-poetry-to-video-generation-with-knowledge-grounding-and-figurative-understanding.md` | PoVi: Agentic Poetry-to-Video Generation with Knowledge Grounding and Figurative Understanding |
| 64 | 追加 | 2611.34681 | `wiki/sources/find-the-clue-not-the-scene-rethinking-reasoning-for-entity-recognition-in-vision-language-models.md` | Find the Clue, Not the Scene: Rethinking Reasoning for Entity Recognition in Vision-Language Models |
| 65 | 追加 | 2611.34680 | `wiki/sources/neural-rendering-compiler-generative-video-models-as-programmable-renderers.md` | Neural Rendering Compiler: Generative Video Models as Programmable Renderers |
| 66 | 追加 | 2611.34667 | `wiki/sources/learning-to-be-truncated-preparing-llm-checkpoints-for-svd-compression.md` | Learning to Be Truncated: Preparing LLM Checkpoints for SVD Compression |
| 67 | 追加 | 2611.34656 | `wiki/sources/do-we-still-need-reinforcement-learning-when-we-can-read-the-world-model.md` | Do We Still Need Reinforcement Learning When We Can Read the World Model? |
| 68 | 追加 | 2611.34646 | `wiki/sources/ree-a-scientific-research-entrance-exam-for-ai-agents.md` | REE: A Scientific Research Entrance Exam for AI Agents |
| 69 | 追加 | 2611.34635 | `wiki/sources/zerohero-training-small-language-agents-from-scratch.md` | ZeroHero: Training Small Language Agents from Scratch |
| 70 | 追加 | 2611.34624 | `wiki/sources/home-toward-practical-harness-optimization-of-memory-systems-for-ai-assistants.md` | HoMe: Toward Practical Harness Optimization of Memory Systems for AI Assistants |
| 71 | 追加 | 2611.34603 | `wiki/sources/visualmontage-manipulating-the-beliefs-of-vision-language-agents-with-authentic-image-sequences.md` | VisualMontage: Manipulating the Beliefs of Vision-Language Agents with Authentic Image Sequences |
| 72 | 追加 | 2611.34575 | `wiki/sources/sage-med-scaling-medical-multimodal-intelligence.md` | Sage-Med: Scaling Medical Multimodal Intelligence |
| 73 | 追加 | 2611.34545 | `wiki/sources/recalling-the-past-to-answer-the-present-context-aware-multi-evidence-reasoning-for-streaming-video-question-answering.md` | Recalling the Past to Answer the Present: Context-Aware Multi-Evidence Reasoning for Streaming Video Question Answering |
| 74 | 追加 | 2611.34544 | `wiki/sources/has-hierarchical-adaptive-frame-sampling-for-video-understanding.md` | HAS: Hierarchical Adaptive Frame Sampling for Video Understanding |
| 75 | 追加 | 2611.34521 | `wiki/sources/pura-video-token-pruning-via-unified-spatiotemporal-redundancy-assessment.md` | PURA: Video Token Pruning via Unified Spatiotemporal Redundancy Assessment |
| 76 | 追加 | 2611.34505 | `wiki/sources/know-the-design-pick-the-attack-sentence-keyed-watermarks-for-llms.md` | Know the Design, Pick the Attack: Sentence-Keyed Watermarks for LLMs |
| 77 | 追加 | 2611.34466 | `wiki/sources/egousebench-benchmarking-computer-use-agents-under-evolving-first-person-contexts.md` | EgoUseBench: Benchmarking Computer-Use Agents under Evolving First-Person Contexts |
| 78 | 追加 | 2611.34461 | `wiki/sources/scenedesigner-a-unified-9-dof-pose-control-framework-for-t2i-and-t2v-generation.md` | SceneDesigner++: A Unified 9-DoF Pose Control Framework for T2I and T2V Generation |
| 79 | 追加 | 2611.34446 | `wiki/sources/preservereward-reliable-consistency-reward-modeling-for-image-editing-via-dual-teacher-on-policy-self-distillation.md` | PreserveReward: Reliable Consistency Reward Modeling for Image Editing via Dual-Teacher On-Policy Self-Distillation |
| 80 | 追加 | 2611.34440 | `wiki/sources/vsft-learning-to-verbally-tune-agents-at-test-time.md` | vSFT: Learning to Verbally Tune Agents at Test Time |
| 81 | 追加 | 2611.34435 | `wiki/sources/most-of-the-way-there-turning-a-strong-video-prior-into-an-action-conditioned-world-model.md` | Most of the Way There: Turning a Strong Video Prior into an Action-Conditioned World Model |
| 82 | 追加 | 2611.34414 | `wiki/sources/semproxy-semantic-3d-proxies-for-controllable-agentic-3d-modeling.md` | SemProxy: Semantic 3D Proxies for Controllable Agentic 3D Modeling |
| 83 | 追加 | 2611.34402 | `wiki/sources/any-rate-half-bit-multi-precision-llm-quantization-with-coded-bit-planes.md` | Any-Rate: Half-Bit Multi-Precision LLM Quantization with Coded Bit-Planes |
| 84 | 追加 | 2611.34400 | `wiki/sources/evolink-bench-a-benchmark-for-evaluating-self-evolving-agents-in-long-horizon-interdependent-task-streams.md` | EvoLink-Bench: A Benchmark for Evaluating Self-Evolving Agents in Long-Horizon Interdependent Task Streams |
| 85 | 追加 | 2611.34398 | `wiki/sources/when-skills-fail-to-compose-compatibility-and-retention-in-language-models.md` | When Skills Fail to Compose: Compatibility and Retention in Language Models |
| 86 | 追加 | 2611.34373 | `wiki/sources/under-the-influence-of-what-a-controlled-evaluation-of-influence-functions.md` | Under the Influence -- of What? A Controlled Evaluation of Influence Functions |
| 87 | 追加 | 2611.34366 | `wiki/sources/contra-a-training-framework-for-effective-contextual-retrieval-via-prefix-generation.md` | ConTra: A Training Framework for Effective Contextual Retrieval via Prefix Generation |
| 88 | 追加 | 2611.34341 | `wiki/sources/learning-from-unreliable-operator-references-claim-level-rewards-for-customer-support-agents.md` | Learning from Unreliable Operator References: Claim-Level Rewards for Customer Support Agents |
| 89 | 追加 | 2611.34331 | `wiki/sources/puzzling-bench-evaluating-language-models-on-23-777-human-written-puzzles-with-community-verified-answers.md` | Puzzling-Bench: Evaluating Language Models on 23,777 Human-Written Puzzles with Community-Verified Answers |
| 90 | 追加 | 2611.34327 | `wiki/sources/meterrouter-budget-aware-dynamic-routing-for-multi-agent-systems.md` | MeterRouter: Budget-Aware Dynamic Routing for Multi-Agent Systems |
| 91 | 追加 | 2611.34319 | `wiki/sources/postmesh-self-rewarded-preference-post-training-for-flow-based-artist-mesh-generation.md` | PostMesh: Self-Rewarded Preference Post-Training for Flow-Based Artist Mesh Generation |
| 92 | 追加 | 2611.34303 | `wiki/sources/irtiqa-evolving-in-english-evaluated-in-urdu-does-agent-self-evolution-transfer-from-english-to-urdu-and-code-switched-input.md` | IRTIQA: Evolving in English, Evaluated in Urdu -- Does Agent Self-Evolution Transfer from English to Urdu and Code-Switched Input? |
| 93 | 追加 | 2611.34292 | `wiki/sources/webvibe-multimodal-interactive-website-generation-via-reverse-synthesis-and-visual-self-distillation.md` | WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation |
| 94 | 追加 | 2611.34288 | `wiki/sources/rehearse-in-3d-render-in-2d-physically-consistent-and-editable-robot-world-models.md` | Rehearse in 3D, Render in 2D: Physically Consistent and Editable Robot World Models |
| 95 | 追加 | 2611.34279 | `wiki/sources/semantic-state-reading-for-joint-image-semantic-diffusion-transformers.md` | Semantic State Reading for Joint Image-Semantic Diffusion Transformers |
| 96 | 追加 | 2611.34261 | `wiki/sources/tore-token-wise-taylor-order-selection-via-decomposed-residual-error-estimation-for-diffusion-acceleration.md` | TORE: Token-Wise Taylor Order Selection via Decomposed Residual Error Estimation for Diffusion Acceleration |
| 97 | 追加 | 2611.34249 | `wiki/sources/navigent-a-geometry-grounded-agentic-framework-for-vision-language-navigation.md` | Navigent: A Geometry-Grounded Agentic Framework for Vision Language Navigation |
| 98 | 追加 | 2611.34237 | `wiki/sources/vibevideoagent-closing-the-perceptual-loop-for-code-driven-video-generation.md` | VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation |
| 99 | 追加 | 2611.34215 | `wiki/sources/prove-mitigating-long-horizon-llm-collusion-with-reinforcement-learning-from-verified-evidence.md` | PROVE: Mitigating Long-Horizon LLM Collusion with Reinforcement Learning from Verified Evidence |
| 100 | 追加 | 2611.34207 | `wiki/sources/beyond-logits-coherent-hallucination-mitigation-via-attention-contrastive-decoding.md` | Beyond Logits: Coherent Hallucination Mitigation via Attention Contrastive Decoding |
| 101 | 追加 | 2611.34199 | `wiki/sources/loop4d-embodied-world-modeling-with-4d-vaes-and-looped-diffusion-transformers.md` | Loop4D: Embodied World Modeling with 4D VAEs and Looped Diffusion Transformers |
| 102 | 追加 | 2611.34183 | `wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection.md` | Lightweight Reasoning Transfer via Chain-of-Thought Vector Projection |
| 103 | 追加 | 2611.34152 | `wiki/sources/lost-in-the-grid-where-multimodal-llms-fail-between-seeing-and-planning.md` | Lost in the Grid: Where Multimodal LLMs Fail Between Seeing and Planning |
| 104 | 追加 | 2611.34141 | `wiki/sources/spe3dup-faithful-trajectory-distillation-for-fast-image-to-3d-generation.md` | Spe3DUp: Faithful Trajectory Distillation for Fast Image-to-3D Generation |
| 105 | 追加 | 2611.34132 | `wiki/sources/agent-as-a-verifier-from-scores-to-evidence-for-general-verification.md` | Agent-as-a-Verifier: From Scores to Evidence for General Verification |
| 106 | 追加 | 2611.34093 | `wiki/sources/exploring-the-design-factors-of-pixel-space-diffusion.md` | Exploring the Design Factors of Pixel-space Diffusion |
| 107 | 追加 | 2611.34064 | `wiki/sources/sparc-geometry-guided-attention-pruning-for-long-horizon-camera-controlled-video-generation.md` | SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation |
| 108 | 追加 | 2611.34056 | `wiki/sources/understanding-diffusion-acceleration-methods-trade-offs-and-open-questions.md` | Understanding Diffusion Acceleration: Methods, Trade-Offs, and Open Questions |
| 109 | 追加 | 2611.33982 | `wiki/sources/fastergrn-reducing-the-refinement-redundancy-for-accelerating-generative-refinement-networks.md` | FasterGRN: Reducing the Refinement Redundancy for Accelerating Generative Refinement Networks |
| 110 | 追加 | 2611.33937 | `wiki/sources/instructtts-opd-on-policy-distillation-for-multi-objective-instruction-following-tts.md` | InstructTTS-OPD: On-Policy Distillation for Multi-Objective Instruction-Following TTS |
| 111 | 追加 | 2611.33886 | `wiki/sources/deltarae-derivative-tokenization-for-long-video-generation.md` | DeltaRAE: Derivative Tokenization for Long Video Generation |
| 112 | 追加 | 2611.33885 | `wiki/sources/layoutrecall-preserving-appearance-in-multi-round-3d-layout-controlled-image-editing.md` | LayoutRecall: Preserving Appearance in Multi-Round 3D Layout-Controlled Image Editing |
| 113 | 追加 | 2611.33874 | `wiki/sources/x-matte-vae-free-pixel-space-flow-matching-for-single-step-image-matting.md` | X-Matte: VAE-Free Pixel-Space Flow Matching for Single-Step Image Matting |
| 114 | 追加 | 2611.33797 | `wiki/sources/driftwam-faster-world-action-models-via-action-aware-video-drifting.md` | DriftWAM: Faster World-Action Models via Action-Aware Video Drifting |
| 115 | 追加 | 2611.33761 | `wiki/sources/scanar-parallel-row-scan-decoding-for-efficient-image-generation-in-unified-autoregressive-models.md` | ScanAR: Parallel Row-Scan Decoding for Efficient Image Generation in Unified Autoregressive Models |
| 116 | 追加 | 2611.33591 | `wiki/sources/vivaworld-long-horizon-video-world-model-with-compositional-3d-priors.md` | VivaWorld: Long-Horizon Video World Model With Compositional 3D Priors |
| 117 | 追加 | 2611.33378 | `wiki/sources/dreamtour-layout-steering-for-training-free-world-exploration.md` | DreamTour: Layout Steering for Training-Free World Exploration |
| 118 | 追加 | 2611.33268 | `wiki/sources/jetdiffusion-pushing-the-speed-limits-of-video-generation-with-nvfp4-sparse-attention.md` | JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention |
| 119 | 追加 | 2611.32971 | `wiki/sources/teaching-time-without-losing-general-retrieval-adapting-multimodal-embeddings-for-time-sensitive-video-retrieval.md` | Teaching Time Without Losing General Retrieval: Adapting Multimodal Embeddings for Time-Sensitive Video Retrieval |
| 120 | 追加 | 2611.29259 | `wiki/sources/look-back-reinforcement-learning-with-counterfactual-world-models.md` | Look Back: Reinforcement Learning with Counterfactual World Models |
| 121 | モデル参照 | 2610.38095 | `wiki/sources/nemotron-3-5-super-and-lightning-open-efficient-mixture-of-experts-hybrid-mamba-transformer-models-for-agentic-ai.md` | Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI |
| 122 | モデル参照 | 2606.15007 | `wiki/sources/nemotron-3-ultra-open-efficient-mixture-of-experts-hybrid-mamba-transformer-model-for-agentic-reasoning.md` | Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning |
| 123 | モデル参照 | 2606.02800 | `wiki/sources/cosmos-3-omnimodal-world-models-for-physical-ai.md` | Cosmos 3: Omnimodal World Models for Physical AI |
| 124 | モデル参照 | 2503.15558 | `wiki/sources/cosmos-reason1-from-physical-common-sense-to-embodied-reasoning.md` | Cosmos-Reason1: From Physical Common Sense To Embodied Reasoning |
| 125 | モデル参照 | 2611.31358 | `wiki/sources/nemotron-labs-visualcreation-pixel-as-code-for-agentic-visual-creation.md` | Nemotron-Labs-VisualCreation: Pixel as Code for Agentic Visual Creation |
| 126 | モデル参照 | 2604.18556 | `wiki/sources/gsq-highly-accurate-low-precision-scalar-quantization-for-llms-via-gumbel-softmax-sampling.md` | GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling |
| 127 | モデル参照 | 2605.00649 | `wiki/sources/model-compression-with-exact-budget-constraints-via-riemannian-manifolds.md` | Model Compression with Exact Budget Constraints via Riemannian Manifolds |
| 128 | モデル参照 | 2611.26157 | `wiki/sources/nariq-sub-3-bit-quantization-for-long-horizon-agentic-tasks.md` | NariQ: Sub-3-Bit Quantization for Long-Horizon Agentic Tasks |
| 129 | モデル参照 | 2406.11235 | `wiki/sources/qtip-quantization-with-trellises-and-incoherence-processing.md` | QTIP: Quantization with Trellises and Incoherence Processing |
| 130 | モデル参照 | 2512.11614 | `wiki/sources/bounding-hallucinations-merlin-arthur-protocols-for-mutual-information-bounds-in-language-models.md` | Bounding Hallucinations: Merlin-Arthur Protocols for Mutual-Information Bounds in Language Models |
| 131 | モデル参照 | 2601.17858 | `wiki/sources/mergemix-optimizing-mid-training-data-mixtures-via-learnable-model-merging.md` | MergeMix: Optimizing Mid-Training Data Mixtures via Learnable Model Merging |
| 132 | モデル参照 | 2610.24766 | `wiki/sources/echo-efficient-causal-self-recursion-beyond-auxiliary-multi-token-prediction.md` | ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction |
| 133 | モデル参照 | 2610.17959 | `wiki/sources/virtual-head-attention.md` | Virtual Head Attention |
| 134 | モデル参照 | 2603.00040 | `wiki/sources/attn-qat-4-bit-attention-with-quantization-aware-training.md` | Attn-QAT: 4-Bit Attention With Quantization-Aware Training |
| 135 | モデル参照 | 2610.05608 | `wiki/sources/kandinsky-6-0-video-foundation-models-for-synchronized-video-and-audio-generation.md` | Kandinsky 6.0 Video: Foundation Models for Synchronized Video and Audio Generation |
| 136 | モデル参照 | 2607.10623 | `wiki/sources/lato-2-factorized-3d-mesh-generation-with-vertex-and-topology-flow.md` | LATO.2: Factorized 3D Mesh Generation with Vertex and Topology Flow |
## wiki/concepts

- 拒否除去・ステアリング・安全性: `abliterated-llm`・`activation-steering`・`alignment`・`guardrail`・`over-refusal`・`knowledge-editing`・`logit-lens`・`mechanistic-interpretability`
- 対照実験・学習: `ablation-study-reporting`・`looped-transformers`・`recurrent-depth-transformer`・`catastrophic-forgetting`・`supervised-fine-tuning`・`knowledge-distillation`

## wiki/clips

- `primula-2b-pretraining-design.md` — Primula の設計書（段階1 の ablation 設計と、2026-11-28 に追記したループ型論文 3 本の差分を含む）
