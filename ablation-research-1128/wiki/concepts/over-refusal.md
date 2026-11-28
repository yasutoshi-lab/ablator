---
type: concept
created: 2026-11-01
updated: 2026-11-18
sources: [wiki/sources/revisiting-over-refusal-in-safety-aligned-large-language-models-a-representation-and-optimization-perspective, wiki/sources/how-i-aligned-your-model-scaling-up-multilingual-safety-training-with-templates, wiki/sources/shallowdefend-harnessing-shallow-safety-alignment-for-multi-turn-defender, wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors, wiki/sources/refusal-benchmark-repo-analysis]
tags: [safety, alignment, over-refusal, refusal, paper]
confidence: medium
---

# 過剰拒否（over-refusal）

## Definition

安全整合（safety alignment）済みの LLM が、無害だが表面上は危険そうに見える依頼（例: 一見物騒な語を含むだけの質問）を誤って断ってしまう現象。有害依頼を断る能力（安全性）と、無害依頼に応じる能力（有用性）のトレードオフとして扱われ、拒否率だけを見ても評価できない。

## Why it matters

- 安全性を上げる学習は多くの場合、過剰拒否も同時に増やす。評価では「有害を断る率」と「無害を通す率」を必ず対で見る必要がある。
- abliteration（[[wiki/concepts/refusal-direction]]・[[wiki/concepts/abliterated-llm]]）は過剰拒否を一括で消す手段として使われるが、有害側の拒否まで失う。過剰拒否だけを選択的に下げる手法が研究されており、OSS モデルの転用では代替路になりうる。

## Variants

- **勾配・表現の分離（GOAL）**: Llama-2-7B-Chat の分析で、有害サンプルと過剰拒否サンプルの最終トークン表現は中間層では分かれるが深い層ほど重なり、有害サンプルの勾配は低ランク部分空間に集中する。GOAL は有害勾配の SVD で得た拒否部分空間に過剰拒否サンプルの勾配を直交化し、最終層に対照損失を課す。Gemma-7B-it・Llama-2 系で 15 設定中 13 設定の過剰拒否遵守率が最良または同率最良、追加学習は 500 サンプル（[[wiki/sources/revisiting-over-refusal-in-safety-aligned-large-language-models-a-representation-and-optimization-perspective]]）。
- **最小ペアによる制御**: 有害テンプレートごとに、充填値だけを無害にした対（OR）を作り、学習・評価の両方で過剰拒否を測る設計。MSAFETEMP では SFT で多言語 ASR が下がる一方、無害プロンプトの拒否が増える代償が報告されている（[[wiki/sources/how-i-aligned-your-model-scaling-up-multilingual-safety-training-with-templates]]）。
- **推論時ステアリング**: 活性を操作して拒否を弱める流れ。既存の OPIUM などは [[wiki/concepts/activation-steering]] を参照。

## Critiques

- GOAL の評価は 7B〜13B の旧世代モデル中心で、現行の OSS モデルへそのまま当てはまるかは未確認。
- ShallowDefend は有害判定を強めた代償として XSTest の過剰拒否が増えると自ら報告しており（[[wiki/sources/shallowdefend-harnessing-shallow-safety-alignment-for-multi-turn-defender]]）、安全側の改善は過剰拒否のコストと切り離して読めない。
- **有害側だけを測る公開ベンチ（2026-11-18 追記）**: abliterated モデルの「拒否の外れ具合」を測る [[wiki/sources/refusal-benchmark-repo-analysis]] は、有害プロンプト 520 件への応答だけを判定し、無害プロンプトでの過剰拒否を測る設計を持たない（無害側の確認は 1 つの結果ファイルに 8 件あるだけ）。この種の数値は「有害を断らなくなった度合い」だけを表し、上の Why it matters で述べた対の評価にはならない。


## 追記（2026-11-18）: abliteration 後の過剰拒否の変化

- [[wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors]] は、新旧 5 組のモデルを方向ベース除去・ARA で編集した 42 の主要モデルについて、350 件の無害プロンプトでの over-refusal 変化を exact McNemar（Holm 補正）で調べた。結果は 42 のうち 41 で有意に低下し、例外は拒否がほとんど減らなかった失敗例（Gemma-4-31B の DiM 編集）だった。拒否方向の除去は、有害側だけでなく無害側の拒否も同時に減らす手段として働くという既存の記述（本ページの Why it matters）と整合する。

## Connections

- [[wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors]] — abliteration 後の無害プロンプト 350 件での過剰拒否の低下（42 モデル中 41 で有意）
- [[wiki/concepts/refusal-direction]] — 拒否の方向と、その除去・編集
- [[wiki/concepts/shallow-safety-alignment]] — 先頭トークンへの集中と、判断スパンの利用
- [[wiki/concepts/alignment]] — 安全整合の全体像
- [[wiki/threads/heretic-vs-abliterix]] — 拒否除去ツールの比較（過剰拒否の軽減が用途の一つ）
- [[wiki/sources/refusal-benchmark-repo-analysis]] — 有害側の拒否率だけを測る公開ベンチ（過剰拒否は対象外）
- [[wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety]] — 2026-11-28 追記。9 ベンチマークの配信回答を Risk5（有害側）と Context4（文脈依存）に分けて平均し、一律拒否型ガードが Context4 で無ガードを下回る例（GR-Omni-7B Pre の Context4 47.84% 対 無ガード 67.15%）を実測
