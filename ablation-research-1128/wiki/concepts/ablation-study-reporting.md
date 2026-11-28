---
type: concept
created: 2026-11-18
updated: 2026-11-28
sources: [wiki/sources/the-novelty-exposed-ablation-reproducibility-and-transparency-in-40-technical-reports-of-open-weight-large-language-models-llms]
tags: [paper, ablation, reproducibility, transparency, tech-report, open-weight-llm, meta-research]
confidence: medium
---

# アブレーション報告慣行（Ablation Study Reporting）

## Definition

LLM の tech report が「新規」と述べた部分に対し、その部分だけを変えた比較（アブレーション）を付けているか、再現に必要な情報（複数 run・比較モデルの再実行・データ混合・トークン数・計算量）を開示しているか、という報告側の慣行を指す。本ページは [[wiki/sources/the-novelty-exposed-ablation-reproducibility-and-transparency-in-40-technical-reports-of-open-weight-large-language-models-llms]] の計測に基づく。この論文は個々のモデルを ablation するのではなく、「ablation があるかないか」を数える研究である。

比較の水準は 3 つに分けられる（p.7）。

| 水準 | 内容 | 読み取れること |
|---|---|---|
| controlled（統制比較） | モデルサイズ・データ・トークンを揃えた with/without 比較 | 差をその部品に帰属できる。他の実装で成り立つ保証はない |
| confounded（交絡比較） | 他の要素も同時に変わる完成モデル同士の比較 | どの完成モデルが優れたかは分かるが、どの変更が効いたかは分からない |
| none（比較なし） | report 内に比較がない | 未検証。ただし主張が真である可能性は排除されない |

## Why it matters

- 新しい部品を採った完成モデルの成績は、その部品が効いた証拠としては弱い。完成モデルは採用・改変・データ・訓練手順・評価の束で、束の好成績は束内の 1 変更について何も語らない（p.8〜p.9）。論文は、提案された変更の多くが別の実装で転移しないという先行研究（Narang et al. 2021、Zhao et al. 2026）を前提に置く。
- wiki 側では、tech report 由来の「この部品が効く」という主張を `confidence` 判断するとき、統制比較の有無を併記する材料になる。ベンチマーク値を載せるときも、報告元が比較モデルを再実行したか転記したかで意味が変わる（p.8）。
- リファレンスコード上の差は小さいことが多い。Llama 比で Qwen3 の差は QK-norm（追加 2 行・変更 2 行 + 既定オフの sliding-window スイッチ）で、短い差が小さな効果を意味するわけではないが、どの主張に証拠が必要かを明確にする（p.5〜p.6）。→ [[wiki/concepts/modular-transformers]]

## 計測結果（40 report、2026-11-13 時点の標本）

論文は transformers のドキュメントからリンクされた tech report 64 本の適格集合から、年層化で 40 本を抽出した（p.14）。

- 40 本のうち 28 本が計 73 件の architecture/training 新規性主張を行い、統制 19 件（26%）、交絡 20 件（27%）、比較なし 34 件（47%）（p.2, p.7）。
- 主張を持つ 28 本のうち 11 本が 1 件以上を統制的に検証し、4 本が全主張を検証。主張 0 件が 12 本（p.7）。
- 複数 run または run 間ばらつきの記載は 4/40（2024 年以降の 26 本ではゼロ）。比較モデルを同一設定で再実行したのは 8/40、スコアの一部または全部を他 report から転記したのは 22/40、第三者評価を含むのは 8/40（p.7〜p.8）。
- データ混合を再構築できる水準で記述 2/40（コーダー一致が低く kappa 0.30 で最も不確か）、事前学習トークン数 29/40、計算量 12/40、3 点同時に開示したのは 1/40（OLMoE のみ。[[wiki/entities/olmo]]）（p.8, p.14）。
- 計測 5 項目のうち 0 項目の report が 24/40（p.12）。
- 2025 年は主張 27 件中の統制が 3 件（11%）だが、LongCat Flash 1 report が 9 件（すべて統制なし）を占め、論文は明確な時間的トレンドは見られないとする（p.7）。

## Variants

論文が提案する release report の 7 ルール（Box 1、p.11）。

1. 新規とする各部分について統制比較を報告するか、実施していないと明記する。
2. 複数 run を報告するか、単一 run 由来と明記する。
3. 比較モデルを単一の評価設定で再実行し、転記したスコアを明示する。
4. 外部評価のためにモデルを利用可能にし、第三者評価があれば報告する。
5. データ混合・トークン数・計算量を報告する。
6. 導入する部分と採用する部分を分け、採用部分の出自を示す（提案のみ）。
7. 最も近い公開ベースラインとの差をコード上の変更で記述する（提案のみ）。

1〜5 は著者のコーディングで頻度を言える項目、6〜7 は提案のみ。ルールが報告を改善するという証拠は本研究にはないと論文自身が述べる（p.12〜p.13）。モデルカード・データシート・NeurIPS チェックリストとは重なるが、「新しい部分を名指しして検証に結びつける」点は要求されておらず、これが Box 1 の追加点とされる。

## Critiques

- コーディングは LLM 3 体（2 体の独立コーダー + 裁定 1 体）で行われ、人手の検証はない。最終 73 件のうち 33 件、統制 19 件のうち 7 件は第三モデルの裁定に依存する。ablation level の一致は kappa 0.67（p.7, p.14）。
- 証拠は 1 ライブラリ・1 時点で、arXiv リンクを持つ 91 アーキテクチャに限られる（リンクなし 80 は対象外）（p.13〜p.14）。
- モデル品質は測らない。未検証の主張が真である可能性は残る（p.1, p.14）。
- 開示の件数は report が述べた内容で、著者が知っていたこと・開示できたことではない（p.8）。5 項目のスコアは報告の質の評点ではない（p.12）。
- 名称調査（既知技術の改名の有無）は 5 候補すべてで改名なしだが、探索はコーダーが提案した箇所に限られ、モデル名は未調査（p.6）。
- 事前学習スケールでは追加 run が全訓練予算に相当し、全チームに複数 run は求められない。最低限は単一 run 由来と明記すること（p.8）。

## Connections

- [[wiki/sources/the-novelty-exposed-ablation-reproducibility-and-transparency-in-40-technical-reports-of-open-weight-large-language-models-llms]] — 本ページの一次の論文ページ
- [[wiki/concepts/modular-transformers]] — コード再利用率の上昇と記述様式の交絡
- [[wiki/concepts/benchmark-contamination]] — 評価値の信頼性に関する別の根本リスク
- [[wiki/concepts/llm-evaluation]] — 評価の傘概念。報告元が再実行か転記かの区別
- [[wiki/entities/olmo]] — OLMoE が 3 点同時開示かつ全主張を統制検証した唯一の report
- [[wiki/catalog/model-architectures-catalog]] — config.json 由来の仕様値。継承元ブロックの併記に本論文の観点を使える
- [[wiki/catalog/llm-benchmarks-catalog]] — ベンチマーク値を載せる際の注記候補
- [[wiki/sources/docseam-bidirectional-cross-page-encoding-for-multi-page-document-understanding]] — 容量対照（self-as-neighbor 等）・データ帰属対照・学習手順対照を揃えた ablation 設計の例
- [[wiki/sources/how-well-do-vision-language-scene-graphs-serve-as-memory-for-embodied-question-answering]] — 2026-11-28 追記。部分指標（物体 F1）が上がっても下流指標（answerability）が下がる例と、開発中にテストを見たため全比較を探索的と明記し CI に選択効果を含まないと断る報告スタイル
- [[wiki/sources/do-we-still-need-reinforcement-learning-when-we-can-read-the-world-model]] — 2026-11-28 追記: 情報条件（環境ソースへのアクセス有無）だけを変える対照の設計例。ソースあり/なしで 8 改善・3 悪化・5 同点と、同点・悪化も含めて報告する。開発検証スコアと独立評価の表記が混在する点は注意。
- [[wiki/sources/recalling-the-past-to-answer-the-present-context-aware-multi-evidence-reasoning-for-streaming-video-question-answering]] — 固定 400 問部分集合での 1 変数掃引とブートストラップ CI の例。素の部分集合精度を主表の較正済み値と混ぜない運用（論文内に Table 2 と Table 4 で Qwen3-VL-8B 精度が異なる食い違いあり）
- [[wiki/sources/beyond-logits-coherent-hallucination-mitigation-via-attention-contrastive-decoding]] — 2026-11-28 追記: ペナルティ除去・一様な引き算・ASS・閾値 τ・α・サンプリング戦略を 1 要素ずつ置換するアブレーション設計の実例（Table 6・10・11、Figure 5）。

## 2026-11-28 追記: test 上のハイパラ設定を明記した報告例（Teaching Time）

β・w_p・α を test 上で決めたと明記し、事前固定ルールと保持 450 クリップ（非盲検と断る）で確認する報告様式。詳細: [[wiki/sources/teaching-time-without-losing-general-retrieval-adapting-multimodal-embeddings-for-time-sensitive-video-retrieval]]
