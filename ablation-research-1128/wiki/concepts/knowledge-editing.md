---
type: concept
created: 2026-08-11
updated: 2026-08-11
sources: [wiki/sources/prism-edit-one-vector-for-all-temporal-answers]
tags: [paper, knowledge-editing, model-editing, interpretability, llm]
confidence: medium
---

# 知識編集（Knowledge Editing / Model Editing）

## 定義

学習済み言語モデルが保持する**個別の事実を、再学習せずに書き換える**技術。「フランスの首都はパリ」を別の値に更新するといった、特定の (主語 s, 関係 r) → 目的語 o の対応を対象とする。

> **本ページの根拠は現時点で [[wiki/sources/prism-edit-one-vector-for-all-temporal-answers]] 1 本である。** 同論文が比較対象として扱う ROME / MEMIT / AlphaEdit / GRACE / WISE の記述は、その論文内での位置づけに依拠している（各手法の原論文は wiki に未収録）。分野を網羅した記述ではない暫定ページとして作成した（2026-08-11）。

## なぜ重要か

再学習は高価であり、事実の誤りや陳腐化のたびにモデル全体を訓練し直すことは現実的でない。知識編集は**低コストな事実更新**の手段として提案されてきた。

ただし wiki の根拠論文が示すのは、**この枠組みが暗黙に置いてきた前提の限界**である。従来の知識編集は「編集＝旧事実の完全な上書き」を仮定するが、**時制的事実ではこの仮定が壊れる**。「2026 年の米大統領は誰か」を更新したら「2023 年の米大統領は誰か」には旧値を答え続けなければならない。

## バリアント

分類軸は大きく 2 つある。

### locate-then-edit（重みを書き換える）

因果トレーシング等で事実が格納された層を特定し、その MLP 重みへ閉形式の最小二乗更新を書き込む。**ROME / MEMIT / AlphaEdit** がこの系統で、null-space 制約付き最小二乗更新という共通の構造を持つ。

[[wiki/sources/prism-edit-one-vector-for-all-temporal-answers]] は因果トレーシングにより、時制知識の処理が **①早期 MLP 層（L4-8）が時制非依存の主語表現を検索し、②上位層の attention が時制文脈でその表現を変調する**という 2 段階構造を持つことを示す。そのうえで**編集サイトでは新旧 2 つの時制プロンプトの key がほぼ区別できない**ため、この系統は原理的に時制を弁別できないと不等式で論じる。

同論文の提案手法 PRISM Edit は、編集サイトで時制を分離するのをやめ、**1 つの (s, r) ペアにつき単一の「多義的」ベクトル v\* を全時制コンテキストに対して同時最適化**し、読み分けをモデル自身の下流変調経路に委ねる。**書き込み則自体は AlphaEdit / MEMIT と同型であり、新規性は v\* の作り方の側にある。**

### memory-based（重みを変えず外部記憶を持つ）

**GRACE / WISE** がこの系統。重みを保存したまま編集内容を別の機構に退避する。

## 批判・限界

- 🔴 **編集の副作用（locality / specificity）が測られないことがある。** 根拠論文には副作用指標も、編集後の一般能力ベンチマーク（MMLU 等）も存在しない。**編集成功率だけの報告では、編集対象以外の知識が壊れていないかを判断できない**
- 🔴 **改善幅と到達水準は別問題である。** PRISM Edit は最良ベースライン比で大きく改善するが、事前学習知識との汚染を排除した設定では到達水準が **22.8** にとどまる
- 🔴 **「常に最良」は成立しない。** GPT-J(6B) では CounterFact† の 6 指標中 5 指標で AlphaEdit が上回る
- 🔴 **編集回数が精度比較の交絡要因になる。** 提案手法が 1 レコード 1 編集で済む一方、ベースラインは同一の重み行列へ 2〜4 倍の書き込みを受け、逐次編集の累積干渉を余分に被る。**根拠論文には編集回数を揃えた統制実験がない**
- **比較手法が実質的に無編集になっている場合がある。** GRACE / WISE の一部セルが編集前と誤差幅まで完全に一致していた
- **誤差棒の統計的定義（SD / SE / CI・試行回数）が不明**なことがある

## 評価時に確認すべき項目

根拠論文の検証を通じて、この分野の論文を読む際の確認項目として次が有効だった。

1. **編集の副作用**（locality / specificity）が測られているか — 編集成功率だけでは不十分
2. **逐次編集での劣化**があるか — 1 回で良くても数千回で崩れるのが典型
3. **一般能力への影響** — 編集後に標準ベンチマークが落ちていないか
4. **編集の可逆性・上書き可能性**
5. **評価データセットが編集手法の設計と循環していないか**
6. 時制知識では **「いつ時点の答えか」の曖昧さ**をどう扱っているか

## Connections

- [[wiki/concepts/knowledge-representation-in-llms]] — 事実がモデル内部でどう保持されるか。知識編集はその操作にあたる
- [[wiki/concepts/model-explainability]] — 因果トレーシングは解釈可能性の手法でもある
- [[wiki/concepts/pre-training-fine-tuning]] — 再学習という代替手段
- [[wiki/concepts/agent-memory]] — 外部記憶に事実を持たせる別解。memory-based 系統と発想が近い
- [[wiki/sources/prism-edit-one-vector-for-all-temporal-answers]] — 本ページの唯一の根拠
- [[wiki/sources/memsft-mitigating-alignment-tax-with-an-external-parametric-memory]] — 外部パラメトリック記憶による知識の分離（別系統だが問題意識が近い）
- [[wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination]] — ROME 系のキー（主語表現）をメモリのアドレスに転用。RAG への重み編集の単純併用は Type II を悪化させ、ゲート付き合成で抑える（2026-11-28 追記）
