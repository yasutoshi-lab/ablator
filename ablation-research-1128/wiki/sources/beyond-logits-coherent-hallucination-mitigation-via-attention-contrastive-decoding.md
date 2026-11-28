---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Beyond_Logits_Coherent_Hallucination_Mitigation_via_Attention_Contrastive_Decoding.pdf
sidecar: raw/papers/Beyond_Logits_Coherent_Hallucination_Mitigation_via_Attention_Contrastive_Decoding.md
tags: [paper, hallucination, contrastive-decoding, vision-language-model, lvlm, training-free, attention, qwen3-vl]
confidence: high
---

# Beyond Logits: Coherent Hallucination Mitigation via Attention Contrastive Decoding

## Citation

> **実行注記**: 無人一括実行中に前任マネージャーが停止し、引き継ぎ再起動 1 回（S2・P1 を最初から実行）。検証は PASS（修正 0 ラウンド）。

- **タイトル**: Beyond Logits: Coherent Hallucination Mitigation via Attention Contrastive Decoding
- **著者**: Yujia Chen, Rui Sun, Huayu Mai, Wangkai Li, Zhangyu He, Bingzhou Wang, Aibing Li, Wenzhang Sun, Tianzhu Zhang（中国科学技術大学 USTC・清華大学 Tsinghua。p.1）
- **発表**: 2026-11 / ICML 2026（Proceedings of the 43rd International Conference on Machine Learning, Seoul, PMLR 306。p.1）
- **arXiv**: 2611.34207
- **URL**: https://arxiv.org/abs/2611.34207
- **コード**: https://github.com/jj-ccc/ACD（p.1）
- **OCR 方式と直読補正**: レイアウトモード OCR（GLM-OCR・PP-DocLayoutV3）を使用。要直読ページ p.2・p.20・p.23・p.26 を PDF 原本のページ画像と pdftotext の両方で照合した。p.2 の Figure 1(b) 内の小表（OCR 未収録）と、p.23 の Figure 5 の最適点注記・曲線の概形、p.26 の Figure 7 の注記（Δ=0.08、最小点 Layer 18 の 0.59）を補い、p.20 の本文数値は OCR と一致した。
- **作成経緯**: 本レポートは無人一括実行中に前任マネージャーが停止し、引き継ぎ再起動（S2・P1 を最初から実行）で作成された。

## Summary

LVLM（大規模視覚言語モデル）の幻覚（hallucination）を抑える学習不要の Contrastive Decoding（CD: VCD・ICD・SID など）は、logit 空間での引き算が文章の一貫性（coherence）を壊し、その副作用を抑えるためのペナルティ項（ヘッド語彙の足切り）が必要になる、と本論文は指摘する（p.1–3）。提案の Attention Contrastive Decoding（ACD）は、対比の引き算を logit 層から連続な attention 層に移し、clean 入力と幻覚誘導入力の attention 重みを引き算する。Adaptive Subtraction Strategy（ASS）は、noisy 側の attention が clean 側を上回る位置（全体の約 68%）だけを引き、clean 側が上回る位置（約 32%）は (1+α) 倍に増幅する（p.5, 式 9）。
LLaVA-1.5 の CHAIR では VCD の Chair_i が 16.2 から VCD+ACD で 14.3 に下がり、Recall は 76.8 から 78.3 に上がる（p.7, Table 1）。VCD は Regular 比で CIDEr を 13.2% 下げるが、VCD+ACD は Regular 並みに戻る（p.9, Table 7）。Qwen3-VL-8B では VCD が POPE で 12.83%、MME で 69.21% の出力崩れを起こし、ACD は 0%（p.32, Table 15）。VCD+ACD は VCD より 8.2% 高速（0.493s 対 0.537s/例）（p.9, p.29, Table 8）。

## Key claims

### 何が新しいか（核心）

- **問題提起**: 既存の CD は logit 層で「(1+α)·logit(clean) − α·logit(noisy)」を取る。これは確率空間で P_final ∝ P_original / P_distorted^α の再重み付けに等しい（p.2）。noisy 側も言語モデルとしての能力を保つので、"the"・"of" のような高頻度機能語に高い確率を付ける。そのため引き算は文法上必要なトークンまで一律に罰し、デコード軌道が自然言語多様体から外れる（"false positive" 問題）と述べる（p.2）。
- **ペナルティの副作用**: logit 引き算は裾のトークン確率を持ち上げて無効トークンを生む。既存手法はこれを抑える足切りペナルティ（式 5）を使うが、(1) 低確率トークンを落とすので多様性が削られ、ペナルティは幻覚対策ではなく CD の副作用の打ち消しとして働く、(2) 強度が人手の閾値に依存するヒューリスティックで、文脈に応じて調整できない、と論文は批判する（p.2–3）。
- **ACD**: 対比の引き算を離散的な logit 空間から連続な attention 層へ移す。attention 重みはソフトマックスの確率単体上にあり、算術的な合成が滑らかな遷移になる（p.5）。論文の表現では、ACD は「何を出力するか」ではなく「どこを見るか」を調節する（p.5）。X+ACD は X の logit 引き算とペナルティを完全に置き換える（logit 層の対比もペナルティも適用しない）（p.6）。
- **ASS**: noisy 入力は attention を一方向に膨らませるだけではない。500 組の COCO 画像・キャプション対で分析すると、約 32% の位置は clean>noisy（ノイズが有効な視覚特徴を隠した「情報劣化」）、残る 68% は clean≤noisy（「幻覚リスク」）だった（p.5）。一様な引き算は前者の正しい領域まで罰してしまうので、前者は増幅、後者は引き算で抑える（p.5–6）。
- **主張する貢献（3 点）**: (1) logit 引き算が生成品質を根本的に損ない、ペナルティは無効トークンを解消せず多様性を制限することの提示、(2) ACD と ASS の提案、(3) 広範な実験でペナルティ無しに一貫性の高い出力と幻覚低減を示したこと（p.3）。

注（本ページ作成者の観察）: 抄録は ACD を logit 層 CD を「補完する（complements）」プラグインと書く（p.1）。一方、実験設定の X+ACD は logit 層の対比とペナルティを両方除いた置換である（p.6）。この点は本文の記述が一致していないので、実装時は後者（置換）を前提に読むのが安全である。

### 手法

**前提（3.1, p.4–5）**
- LVLM θ は視覚エンコーダ・視覚-テキスト接続部・LLM デコーダから成り、y_t は p_θ(y_t | v, x, y_<t) ∝ exp(logit) からサンプルする（式 1）。デコーダ各ヘッドの attention は A = [[wiki/concepts/softmax|Softmax]](QKᵀ/√d)（式 2）、デコード時は KV をキャッシュして a_t = Softmax(q_t K_≤tᵀ/√d)（式 3）。ACD はこのキャッシュ済み attention 計算に介入する。
- 既存の CD: p_cd = softmax[(1+α)·logit_θ(y|v,x) − α·logit_θ(y|v′,x′)]（式 4）。α を大きくすると両分布の差が強調され、α=0 で通常デコードになる。幻覚誘導は視覚の劣化 v′（VCD）、敵対的プロンプト x′（ICD）、attention のマスク（SID）で作る。
- ペナルティ（式 5）: V_head(y_<t) = { y_t ∈ V : p_θ(y_t|v,x,y_<t) ≥ β·max_w p_θ(w|v,x,y_<t) }。集合の外では p_cd=0 とする。β∈[0,1] が大きいほど高確率トークンだけを残す。式 6 は式 4 と式 5 の合成である。

**ACD（3.2, p.5）**
- デコード step t で、元入力 (v,x) と幻覚誘導入力 (v′,x′) のそれぞれについて、同じクエリ q_t と各入力のキャッシュ済みキーから attention を作る（式 7: A_t^clean と A_t^noisy）。
- 一様版（式 8）: A_t^base = (1+α)·A_t^clean − α·A_t^noisy（α>0）。clean が一貫して強調する領域を強め、ノイズ下でのみ強調される領域を弱める。全デコーダ層・全ヘッドに一律に適用する。
- 互換性: VCD のノイズ注入、ICD の敵対プロンプト、SID の attention マスクなど、どの幻覚誘導戦略とも組み合わせられる。誘導能力はそのまま受け継ぎ、引き算の場所だけを attention 層に替える。

**ASS（3.3, p.5–6）**
- マスク M_t = I(A_t^noisy > A_t^clean) ∈ {0,1}^L を作る。
- 式 9: A_t^ACD = (1+α)·A_t^clean − α·(A_t^noisy ⊙ M_t)。M_t[i]=0（Case 1: clean>noisy）では引き算項が消えて clean を (1+α) 倍に増幅、M_t[i]=1（Case 2: clean≤noisy）では対比的な引き算で抑える。
- 論文は、ASS が clean の attention を復元するだけでなく、対象と背景の差（マージン）を広げる双方向の S/N フィルタとして働くと述べる（p.6, Figure 3 の定性図）。
- 閾値のない二値マスクで、ゼロが自然な境界である（付録 M.1 で閾値 τ を振って確認）。

**デコード手順（付録 E, Algorithm 1, p.23–24）**
- 元キャッシュと幻覚キャッシュの 2 本の attention キャッシュを持つ。各 step で、クエリを計算し、clean 経路と noisy 経路（摂動関数 P で (v′,x′) を作る）の attention を計算し、マスク M_t と A_t^ACD を計算する。
- logit は LLM(A_t^ACD · V_≤t^clean) から得る（Algorithm 1 の 17 行目。value は clean 側のキャッシュを使う）。続いて softmax からサンプルし、両方の KV キャッシュを更新する。V_head のペナルティは不要で、attention 層の介入が無効トークンの生成を内在的に防ぐ、と主張する（p.24）。
- 変種ごとの実装メモ（p.7）: VCD+ACD は追加の処理なし。ICD+ACD は元入力と幻覚誘導入力のプロンプト長を揃えて attention の対応を保つ。SID+ACD は高重みのパッチをマスクして平滑化し、その後 attention 層で引き算する。

注（本ページ作成者の観察）: 式 9 の A_t^ACD は (1+α)·A_clean − α·A_noisy⊙M であり、M=1 の位置で noisy が (1+α)/α·clean を超えると値が負になり得るし、全体の和も 1 にならない。本文・Algorithm 1 には再正規化や非負クリップへの言及が見当たらない（確認できなかった）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 対象 LVLM | LLaVA-1.5（7B・13B。MLP 射影）、Qwen-VL（7B。q-former 射影）、[[wiki/entities/qwen3-vl|Qwen3-VL]]（4B・8B。Bai et al., 2025） | (p.6, p.8) |
| 既定の規模 | 明記がない限り 7B 系（LLaVA-1.5、Qwen-VL） | (p.6) |
| 比較する CD | VCD、ICD、SID（それぞれに ACD を統合した X+ACD と比較） | (p.6) |
| デコード | 全実験でハイパラ一貫、サンプリングを既定のデコード戦略とする | (p.7) |
| 計算資源 | [[wiki/entities/nvidia|NVIDIA]] RTX 3090 GPU（LLaVA-1.5-13B のみメモリ制約で A6000）。実験規模の GPU 台数・総時間は記載なし（確認できなかった） | (p.6) |
| α（VCD） | 最適 α=1.0（走査範囲 0.5–1.5） | (p.23, Figure 5) |
| α（VCD+ACD） | 最適 α=0.15（走査範囲 0.05–0.25） | (p.23, Figure 5) |
| ノイズ強度 | 層別類似度の分析で noise step T=800 | (p.26) |
| CHAIR（分析用） | 500 画像・最大 128 トークンでキャプションを生成 | (p.20) |
| GPT-5 評価 | GPT-5 を採点者とし、Accuracy と Detail を 10 点満点で評価（LLaVA-Bench-Wild）。コヒーレンス用の評価プロンプトは別途（付録 O, Figure 14） | (p.7, p.32) |

**ベンチマーク（p.6、付録 H p.27–28）**
- CHAIR（Yue et al., 2024）: 画像のアノテーションに基づいて幻覚を測る。Chair_s は幻覚物体を含む文の割合、Chair_i は言及物体に占める幻覚物体の割合、Recall は正解物体のうち正しく述べられた割合（式 38–40）。
- LLaVA-Bench（In-the-Wild）: 24 枚の難しい画像（ミーム・絵画・スケッチなど）と 60 問。GPT-5 が Accuracy と Detail を評価する。
- POPE: 20,000 件超の yes/no 質問（MSCOCO・A-OKVQA・GQA 由来）。Random・Popular・Adversarial の 3 つのサンプリング。Accuracy・Precision・Recall・F1 で評価する（式 41–44）。
- MME: 14 サブタスク（知覚と認知）。各画像に肯定・否定の相補的な 2 つの指示を付ける、yes/no の正答率評価。

### 主結果

p.7 の Table 1 は OCR のレイアウト出力（HTML 表）を転記した。数値は OCR と PDF テキスト層で一致を確認した範囲で記載する（直読対象外の表は OCR 値を採用）。

**Table 1: CHAIR（オープンエンドのキャプション生成）**（↓は小さいほど良い、↑は大きいほど良い）

| Decoding | LLaVA-1.5 Chair_s↓ | LLaVA-1.5 Chair_i↓ | LLaVA-1.5 Recall↑ | Qwen-VL Chair_s↓ | Qwen-VL Chair_i↓ | Qwen-VL Recall↑ |
|---|---|---|---|---|---|---|
| Regular | 54.1 | 18.5 | 73.4 | 50.5 | 15.0 | 71.1 |
| VCD | 51.8 | 16.2 | 76.8 | 47.5 | 13.7 | 71.5 |
| VCD+ACD | 51.0 | 14.3 | 78.3 | 47.0 | 12.5 | 72.1 |
| ICD | 52.1 | 15.5 | 76.7 | 48.1 | 13.1 | 69.6 |
| ICD+ACD | 50.2 | 13.9 | 78.5 | 46.5 | 12.6 | 71.9 |
| SID | 50.5 | 14.1 | 78.2 | 46.0 | 12.7 | 72.5 |
| SID+ACD | 49.6 | 13.3 | 79.4 | 45.0 | 11.1 | 73.6 |

（p.7, Table 1）

本文の読み方（p.7）: LLaVA-1.5 では ACD が Chair_i を VCD で 11.7%（16.2→14.3）、ICD で 10.3%（15.5→13.9）、SID で 5.7%（14.1→13.3）下げ、Recall も上げる。Qwen-VL の VCD+ACD は Chair_i が 8.8% 減って 12.5。6 構成すべてで Recall は 0.6–2.3 ポイント増え、平均の Chair_i 低減は LLaVA-1.5 で 9.2%、Qwen-VL で 8.4%、平均の Recall 増は LLaVA-1.5 で 1.9、Qwen-VL で 1.3 ポイントと述べる。
作成者による再計算: LLaVA-1.5 の Recall 増は VCD +1.5、ICD +1.8、SID +1.2 で平均 +1.5 であり、本文の「1.9」とは一致しない。Qwen-VL の Recall 増は +0.6、+2.3、+1.1（平均 +1.33）で本文の 1.3 と一致する。Chair_i 低減率の再計算値は LLaVA-1.5 で平均 9.23%、Qwen-VL（VCD 8.8%・ICD 3.8%・SID 12.6%）で平均 8.4% となり、本文と一致した（いずれも表の値からの再計算）。

**Table 2: LLaVA-Bench-Wild の GPT-5 評価（10 点満点）**

| Model | Decoding | Conv. Acc. | Conv. Detail | Detail. Acc. | Detail. Detail | Complex Acc. | Complex Detail | Total Acc. | Total Detail |
|---|---|---|---|---|---|---|---|---|---|
| LLaVA-1.5 | VCD | 4.67 | 3.67 | 4.50 | 5.67 | 3.88 | 4.88 | 4.30 | 4.75 |
| LLaVA-1.5 | VCD+ACD | 6.83 | 3.71 | 7.50 | 7.33 | 3.97 | 5.21 | 6.10 | 5.40 |
| Qwen-VL | VCD | 5.61 | 3.91 | 5.55 | 5.53 | 5.13 | 4.98 | 5.40 | 4.85 |
| Qwen-VL | VCD+ACD | 7.47 | 4.58 | 8.20 | 7.56 | 6.02 | 5.42 | 7.11 | 5.81 |

（p.8, Table 2）

本文（p.7–8）: LLaVA-1.5 の VCD+ACD は Total Accuracy が +1.80（4.30→6.10）、Detail が +0.65（4.75→5.40）。Qwen-VL では +1.71（5.40→7.11）と +0.96（4.85→5.81）。3 カテゴリのうち Detail カテゴリの上昇が最大で、LLaVA-1.5 は Accuracy +3.00・Detail +1.66、Qwen-VL は +2.65・+2.03。Conv. カテゴリの Accuracy は +2.16（LLaVA-1.5）・+1.86（Qwen-VL）と本文は書き、表からの再計算（6.83−4.67、7.47−5.61）でも一致する。Complex の上昇は小さく（LLaVA-1.5 の Accuracy +0.09=3.97−3.88、Qwen-VL の Accuracy +0.89=6.02−5.13）、推論課題は言語の事前分布への依存が強く logit 層 CD が主役のままだ、と論文は解釈する（p.8）。

**Table 3: MME（LLaVA-1.5）**

| Method | Perception | Cognition |
|---|---|---|
| Regular | 1440.0 | 294.6 |
| VCD | 1475.4 | 284.3 |
| VCD+ACD | 1497.7 | 298.5 |
| ICD | 1464.2 | 287.2 |
| ICD+ACD | 1488.6 | 290.3 |
| SID | 1481.4 | 291.7 |
| SID+ACD | 1518.7 | 299.1 |

（p.8, Table 3）

本文（p.8）: VCD+ACD は Perception が +22.3（1475.4→1497.7）、Cognition が +14.2（284.3→298.5）。SID+ACD が最高の総合値（1518.7/299.1）。VCD と ICD と SID の単独では、Cognition がいずれも Regular（294.6）を下回る（VCD 284.3、ICD 287.2、SID 291.7）。ICD+ACD の Cognition 290.3 も Regular を下回る（作成者による表の比較）。

**Table 5: POPE 3 分割（MSCOCO 由来）**

LLaVA-1.5:

| Decoding | Random Acc. | Random Precision | Random Recall | Random F1 | Popular Acc. | Popular Precision | Popular Recall | Popular F1 | Adversarial Acc. | Adversarial Precision | Adversarial Recall | Adversarial F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Regular | 83.2 | 91.7 | 73.0 | 81.3 | 81.8 | 88.9 | 72.8 | 80.0 | 78.9 | 83.1 | 72.7 | 77.6 |
| VCD | 87.6 | 92.8 | 81.4 | 86.7 | 82.6 | 87.1 | 80.5 | 83.7 | 77.3 | 73.4 | 86.4 | 79.4 |
| VCD+ACD | 86.5 | 92.4 | 82.6 | 87.2 | 83.4 | 88.9 | 81.2 | 84.9 | 77.2 | 74.8 | 87.1 | 80.5 |
| ICD | 87.5 | 87.2 | 80.9 | 83.9 | 83.2 | 83.5 | 79.7 | 81.6 | 79.1 | 72.4 | 86.5 | 78.8 |
| ICD+ACD | 87.1 | 87.5 | 82.5 | 84.9 | 83.5 | 84.2 | 80.9 | 82.5 | 78.8 | 73.2 | 86.6 | 79.3 |
| SID | 85.2 | 89.4 | 80.8 | 84.9 | 83.7 | 87.9 | 81.2 | 84.4 | 80.1 | 72.4 | 87.6 | 79.3 |
| SID+ACD | 86.9 | 90.0 | 82.2 | 85.9 | 83.6 | 86.9 | 84.3 | 85.6 | 81.7 | 73.6 | 88.8 | 80.5 |

Qwen-VL:

| Decoding | Random Acc. | Random Precision | Random Recall | Random F1 | Popular Acc. | Popular Precision | Popular Recall | Popular F1 | Adversarial Acc. | Adversarial Precision | Adversarial Recall | Adversarial F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Regular | 84.4 | 95.4 | 72.5 | 82.4 | 84.1 | 94.3 | 72.6 | 82.0 | 82.2 | 89.9 | 72.6 | 80.3 |
| VCD | 87.5 | 93.5 | 81.0 | 86.8 | 86.8 | 92.0 | 80.6 | 85.9 | 81.9 | 85.5 | 80.4 | 82.9 |
| VCD+ACD | 88.6 | 94.6 | 81.9 | 87.8 | 87.1 | 91.4 | 81.8 | 86.3 | 84.2 | 85.8 | 82.0 | 83.9 |
| ICD | 87.2 | 93.0 | 81.5 | 86.9 | 85.0 | 90.5 | 79.8 | 84.8 | 80.9 | 84.0 | 77.3 | 80.5 |
| ICD+ACD | 88.0 | 94.3 | 80.8 | 87.0 | 85.5 | 90.8 | 79.5 | 84.8 | 81.6 | 84.3 | 78.5 | 81.3 |
| SID | 86.6 | 92.4 | 79.8 | 85.6 | 84.6 | 88.3 | 77.9 | 82.8 | 79.7 | 82.0 | 75.5 | 78.6 |
| SID+ACD | 87.3 | 94.0 | 80.4 | 86.7 | 85.2 | 89.9 | 78.7 | 83.9 | 80.3 | 82.8 | 76.9 | 79.7 |

（p.9, Table 5）

本文（p.7）: ACD は 6 つの（ベース手法×モデル）で F1 を一貫して改善すると述べる。Qwen-VL の VCD+ACD は F1 が Random で +1.0（86.8→87.8）、Popular で +0.4、Adversarial で +1.0。LLaVA-1.5 の同組は +0.5/+1.2/+1.1。最大の利得は難しい Popular と Adversarial 分割に集中し、Recall の上昇は Precision より大きい（LLaVA-1.5 の VCD の Random で Recall +1.2 に対し Precision −0.4）。
作成者による表との照合: 表を見ると F1 は Qwen-VL の ICD の Popular で 84.8→84.8 と変化がなく、Accuracy は LLaVA-1.5 の VCD の Random（87.6→86.5）、ICD の Random（87.5→87.1）・Adversarial（79.1→78.8）などで下がっている。本文の「一貫して」は F1 の大半の構成に当てはまるが、全構成・全指標ではない。

**Table 4: Qwen3-VL での幻覚（上段）とコヒーレンス（下段）**

| 区分 | 指標 | 4B Regular | 4B VCD | 4B ACD | 8B Regular | 8B VCD | 8B ACD |
|---|---|---|---|---|---|---|---|
| Hallu. | Chair_s↓ | 28.3 | 26.1 | 24.1 | 23.2 | 22.6 | 20.8 |
| Hallu. | Chair_i↓ | 11.4 | 10.7 | 8.8 | 8.4 | 8.4 | 7.3 |
| Hallu. | Recall↑ | 55.2 | 54.7 | 57.8 | 47.2 | 48.7 | 49.1 |
| Coher. | CIDEr↑ | 0.277 | 0.265 | 0.274 | 0.387 | 0.294 | 0.389 |
| Coher. | BLEU-4↑ | 0.121 | 0.120 | 0.122 | 0.158 | 0.129 | 0.160 |
| Coher. | GPT-5↑ | 0.945 | 0.917 | 0.945 | 0.958 | 0.939 | 0.961 |

（p.8, Table 4）

本文（p.8）: ACD は幻覚を下げつつ、VCD が損なうコヒーレンスを回復する。Qwen3-VL-4B で Chair_i が 22.8%（11.4→8.8）減り、Recall が 2.6 ポイント上がり、CIDEr・BLEU-4・GPT-5 は基準値の水準に戻る。表中の「ACD」列は VCD+ACD の意味か ACD 単独かの表記が本文に明示されていない（表の列名は Regular/VCD/ACD。p.8, Table 4）。8B の VCD では 8.4→8.4 と Chair_i が改善せず、CIDEr は 0.387→0.294 と落ちる。

**Table 7: コヒーレンス評価（CHAIR、LLaVA-1.5）**

| Metrics | Regular | VCD | VCD+ACD |
|---|---|---|---|
| CIDEr↑ | 0.266 | 0.231 | 0.266 |
| BLEU-4↑ | 0.094 | 0.054 | 0.096 |
| METEOR↑ | 0.360 | 0.301 | 0.361 |
| ROUGE-L↑ | 0.365 | 0.324 | 0.368 |
| GPT-5-assisted↑ | 0.920 | 0.860 | 0.980 |

（p.9, Table 7。同じ値が p.2 の Figure 1(b) の小表にも Regular と VCD の列だけ載る）

本文（p.9）: VCD は CIDEr を 13.2%（0.266→0.231）、BLEU-4 を 42.6%（0.094→0.054）、GPT-5 補助スコアを 6.5%（0.920→0.860）下げる。VCD+ACD は CIDEr が 0.266 に戻り、BLEU-4 は 0.096（Regular 比 +2.1%）、GPT-5 は 0.980（+6.5%）に達する。再計算でも各率は一致する。幻覚側では Chair_s −3.1、Chair_i −4.2（Table 1 の Regular→VCD+ACD、p.7）。

**効率（Table 8）**

| Method | Total Time | GPU-Memory | Latency/Example |
|---|---|---|---|
| Regular | 13:46 | 14.7G | 0.276s |
| VCD | 26:51 | 15.8G | 0.537s |
| VCD+ACD | 24:37 | 15.3G | 0.493s |

（p.29, Table 8。LLaVA-1.5・POPE MSCOCO Random 分割・RTX 3090 24GB×1）

本文（p.9, p.29）: VCD+ACD は VCD より 8.2% 高速で GPU メモリが 3.2% 少ない。CD は通常デコードのおよそ 2 倍の時間がかかる。ACD は noisy 側で語彙射影とペナルティのソートを省けるので差が出る、と論文は説明する。VCD+ACD も通常デコードの約 1.79 倍の遅延（0.493/0.276、作成者の再計算）で、noisy 側の計算が消えるわけではない。

**スケール（Table 9: LLaVA-1.5 の 7B と 13B、LLaVA-Bench-Wild・GPT-5）**

| Model | Decoding | Conv Acc. | Conv Detail | Detail Acc. | Detail Detail | Complex Acc. | Complex Detail | Total Acc. | Total Detail |
|---|---|---|---|---|---|---|---|---|---|
| LLaVA-1.5(7B) | VCD | 4.67 | 3.67 | 4.50 | 5.67 | 3.88 | 4.88 | 4.30 | 4.75 |
| LLaVA-1.5(7B) | VCD+ACD | 6.83 | 3.71 | 7.50 | 7.33 | 3.97 | 5.21 | 6.10 | 5.40 |
| LLaVA-1.5(13B) | VCD | 5.32 | 4.50 | 5.25 | 6.10 | 4.92 | 5.30 | 5.10 | 5.85 |
| LLaVA-1.5(13B) | VCD+ACD | 7.72 | 4.90 | 8.23 | 7.88 | 5.00 | 5.80 | 6.70 | 6.25 |

（p.30, Table 9）

本文（p.29–30）: 7B は Conv +2.16・Detail +3.00 の Accuracy 利得、13B は +2.40・+2.98 で、全体の Accuracy は +1.60（5.10→6.70）。VCD との差はモデルを大きくしても残り、いくつかのカテゴリで広がる。論文はこれを「attention 層の対比はスケールだけでは解決しない幻覚経路を狙う」と解釈する。

### Ablation・分析

**構成要素のアブレーション（Table 6: LLaVA-1.5・CHAIR）**

| Method | Pen. | ASS | Chair_s↓ | Chair_i↓ | Recall↑ |
|---|---|---|---|---|---|
| Regular | ✗ | ✗ | 54.1 | 18.5 | 73.4 |
| VCD w/o pen. | ✗ | ✗ | 53.4 | 17.6 | 74.9 |
| VCD | ✓ | ✗ | 51.8 | 16.2 | 76.8 |
| VCD+ACD_base | ✗ | ✗ | 52.1 | 15.6 | 77.4 |
| VCD+ACD | ✗ | ✓ | 51.0 | 14.3 | 78.3 |

（p.8, Table 6。2 行目の行名は OCR が「VCDW/Open.」、PDF テキスト層が「VCDW/O pen.」で、VCD w/o pen. と読んだ）

本文（p.8）: VCD のペナルティは Chair_s を 53.4→51.8 に下げるが閾値のハイパラを要する。ペナルティの代わりに一様な attention 引き算（ACD_base、式 8、ASS 無し）を置くと Chair_s 52.1 と近い値になり、閾値が不要であることから attention 層の介入が本質的に滑らかだと論文は述べる。ASS を加えると Chair_s が 1.1（52.1→51.0）、Chair_i が 1.3（15.6→14.3）下がり、Recall が 0.9（77.4→78.3）上がる。VCD+ACD 全体は Regular に対し Chair_s −3.1、Recall +4.9 で、論文はこれを最良のトレードオフと位置づける。ペナルティ無しの VCD（Chair_i 17.6）より ACD_base（15.6）が Chair_i で 2.0 低い点が、置換の効果を示す数値である（作成者による表からの差分）。

**ASS の因果検証（p.8）**: 500 枚の COCO 画像で、視覚トークン上の A^clean と A^noisy について、グラウンドトゥルースの bounding box 内と、CHAIR パイプラインが特定した幻覚領域での attention 質量を測った。Case 1（clean>noisy）は正解物体に 74.2%、幻覚領域に 12.5% の attention を配り、Case 2 は 18.7% と 61.3% で逆の傾向になる。論文はこれをマスクがしきい値なしで信号劣化と幻覚リスクを正しく区別する証拠と述べる。

**ASS の閾値感度（付録 M.1, Table 11）**: マスクを I(A_noisy − A_clean > τ) に一般化して τ を振る。

| τ | Chair_s↓ | Chair_i↓ | Recall↑ |
|---|---|---|---|
| −0.02 | 51.4 | 14.5 | 77.8 |
| −0.01 | 50.8 | 14.4 | 78.1 |
| 0（提案） | 51.0 | 14.3 | 78.3 |
| +0.01 | 51.1 | 14.7 | 78.0 |
| +0.02 | 51.3 | 14.5 | 77.6 |

（p.31, Table 11）

論文は全範囲で Chair_i の変動が 0.4（14.3–14.7）にとどまり、ゼロ境界は近最適かつ安定と述べる（p.30）。Chair_s は τ=−0.01 で 50.8 とわずかに τ=0 の 51.0 より低い（表の比較）。

**層別分析（付録 M.2, Table 12）**: ベースモデルが既に幻覚を出すかで CHAIR 事例を分ける。

| Subset | Method | Chair_i↓ | Recall↑ |
|---|---|---|---|
| Clean Correct（45.8%） | VCD | 8.2 | 75.0 |
| Clean Correct（45.8%） | VCD+ACD | 4.5 | 77.2 |
| Clean Hallucinating（54.2%） | VCD | 23.0 | 78.3 |
| Clean Hallucinating（54.2%） | VCD+ACD | 22.6 | 79.2 |

（p.31, Table 12。"Clean Correct" はベースモデルの幻覚がゼロの事例）

Clean Correct では VCD が logit の破壊で新しい幻覚を持ち込み（Chair_i が 0→8.2）、ACD はこの副作用をほぼ半減する（8.2→4.5、−45.1%）。Clean Hallucinating では改善は小さいが一貫する（23.0→22.6）。論文は、ACD の主な強みは logit 層 CD が生む一貫性の劣化を防ぐことで、元からある幻覚の修正は控えめだと結論する（p.31）。

**サンプリング戦略の影響（付録 L, Table 10）**

| Sampling Strategy | VCD w/ ACD | Chair_s↓ | Chair_i↓ | Recall↑ |
|---|---|---|---|---|
| Greedy | No | 51.6 | 15.3 | 77.4 |
| Greedy | Yes | 50.5 | 14.1 | 79.2 |
| Sampling | No | 51.8 | 16.2 | 76.8 |
| Sampling | Yes | 51.0 | 14.3 | 78.3 |
| Top P | No | 51.8 | 16.3 | 76.5 |
| Top P | Yes | 51.0 | 14.3 | 78.4 |
| Top K | No | 52.4 | 17.6 | 75.9 |
| Top K | Yes | 51.6 | 15.2 | 77.1 |
| Top K+Temperature 0.5 | No | 51.8 | 16.0 | 77.1 |
| Top K+Temperature 0.5 | Yes | 50.9 | 14.3 | 79.1 |

（p.30, Table 10。OCR は 2 つ目の列名を「Chairs」と重ねて出力したが、PDF テキスト層では Chair_i）

論文は、どの戦略でも Chair_s・Chair_i が下がり Recall が上がると述べる。Greedy では Chair_i が 1.2 ポイント下がり（15.3→14.1）、Recall が 1.8 ポイント上がる（77.4→79.2）（p.30）。

**α に対する頑健性（付録 D, Figure 5・6）**
- VCD は α=1.0 が最適（CHAIR_s 51.8、CHAIR_i 16.2、Recall 76.8）で、α=1.5 では CHAIR_i が 50% 増える（16.2→24.3）。VCD+ACD は α∈[0.05, 0.25] の全範囲で安定し、CHAIR_i の変動は 2.2 ポイントにとどまる。最適点は α=0.15（CHAIR_s 51.0、CHAIR_i 14.3、Recall 78.3）（p.23, Figure 5）。
- Figure 6 は α を各手法の最適値に対して正規化して比べる。VCD は急峻に劣化し、VCD+ACD はほぼ平坦で、境界値でも劣化は 5% 未満、全指標の標準偏差は VCD に比べて約 78% 小さい（p.23–24）。論文は VCD の摂動が O(α√d) で大きな次元依存の係数を持ち、ACD は O(α) で係数 √2≈1.41 だからと説明する。
- Figure 5 のグラフ読み取り値（原本のページ画像から目視で読んだ概数。本文に数値がない点は ±0.2 程度の誤差を含む）: VCD は α=0.5/0.75/1.0/1.25/1.5 で CHAIR_s がおよそ 57.2/54.1/51.8/55.3/61.8、CHAIR_i がおよそ 20.5/17.8/16.2/19.1/24.3、Recall がおよそ 73.5/75.6/76.8/74.3/70.2。VCD+ACD は α=0.05/0.10/0.15/0.20/0.25 で CHAIR_s がおよそ 53.1/52.5/51.0/51.8/52.1、CHAIR_i がおよそ 16.5/15.2/14.3/14.8/15.6、Recall がおよそ 77.4/77.6/78.3/77.4/77.0（p.23, Figure 5。最適点と端点以外は概数）。

**分布の滑らかさの実測（付録 C, Figure 4）**: LLaVA-1.5-7B・CHAIR・500 画像・最大 128 トークンで、各 step の出力分布を通常デコードの分布と比べ、全変動（TV）距離と KL ダイバージェンス D_KL(p_vanilla ‖ p_t) を測る（p.20）。
- TV: VCD+ACD は VCD に対し平均 TV 距離を 79.9% 減らす（μ=0.131 対 μ=0.653）。VCD は四分位範囲が約 [0.49, 0.87]・中央値 0.72 で、半数超の step が TV 0.7 超。VCD+ACD は四分位範囲が約 [0.04, 0.19]・中央値 0.11（p.20）。バイオリン図では VCD が 0.6–1.0 に集中して 1.0 付近にモードがあり、VCD+ACD は 0 付近に鋭く集中して 0.4 超の裾は薄い（p.20）。
- KL: VCD+ACD は平均 KL を 10.7% 減らす（μ=1.927 対 μ=2.157）。VCD は 10 nats 超の外れ値が多く最大 21.1 nats に達し、バイオリン図では 12–18 に副次的なモードを持つ。VCD+ACD の外れ値は約 11.2 nats で頭打ち。四分位範囲は約 [0.5, 3.0] 対 [0.8, 3.5]（p.20）。TV と KL で改善幅が違うのは、KL が裾の挙動に支配されるためと論文は説明する（p.20–21）。
- 時間推移（Figure 4e・4f）: VCD の TV は 0.5–0.7 の高い歪みで標準偏差の帯が [0,1] ほぼ全域に及び、step 10 の約 0.5 から step 128 の約 0.7 まで増える。VCD+ACD は 0.1–0.2 で安定し帯は狭い。KL は両手法とも step 1–5 に高い過渡期があり、その後 VCD+ACD は約 1.5–2.0 nats、VCD は約 2.0–2.5 nats に落ち着く（p.21）。

**層別の類似度（付録 F.2, Figure 7）**: LLaVA-1.5-7B（32 層）、CHAIR から無作為抽出した 100 事例、noise step T=800 で、clean と noisy の hidden state の層ごとのコサイン類似度を測る（p.25）。
- 類似度は単調には減らず、Layer 18 付近で最小の 0.59 を取り、深い層で戻る。全 32 層で 0.59 を上回り、2 つのストリームは意味的に直交しない（p.25–26）。
- テキストトークンは平均 0.71±0.04、視覚トークンは 0.62±0.04 で、差は Δ≈0.09（本文）。Figure 7 の注記は Δ=0.08 と読める（p.26, Figure 7。本文とグラフ注記で 0.01 の差がある）。テキストは両ストリームで同じ埋め込みを受け、視覚は直接摂動されるため。この差が全層で続き、ACD が使う対比信号になると論文は説明する（p.26）。
- 類似度の範囲 0.59–0.71 は「情報的な乖離の領域」で、ほぼ同一（s_l>0.95）なら対比信号が無く、直交（s_l≈0）ならノイズ側が意味構造を持たない。T=800 はこの領域に入るので選んだ、と述べる（p.26）。

**Qwen3-VL の追加結果（付録 M.3）**

Table 13: MME（Qwen3-VL）

| Model | Method | Perception↑ | Cognition↑ |
|---|---|---|---|
| 4B | Regular | 1644.8 | 585.4 |
| 4B | VCD | 1695.7 | 630.7 |
| 4B | ACD | 1694.8 | 647.5 |
| 8B | Regular | 1705.3 | 680.0 |
| 8B | VCD | 1741.0 | 663.9 |
| 8B | ACD | 1746.2 | 671.4 |

（p.31, Table 13）

Table 14: POPE Adversarial（Qwen3-VL）

| Model | Method | Acc.↑ | F1↑ |
|---|---|---|---|
| 4B | VCD | 0.872 | 0.869 |
| 4B | ACD | 0.877 | 0.875 |
| 8B | VCD | 0.884 | 0.880 |
| 8B | ACD | 0.885 | 0.881 |

（p.31, Table 14）

論文は ACD が VCD の下げる Cognition を回復し、Perception を維持または改善すると述べる（p.31）。表を見ると、8B の Cognition は ACD（671.4）が VCD（663.9）より高いが Regular（680.0）には届かず、4B の Perception は VCD（1695.7）が ACD（1694.8）をわずかに上回る（作成者による表の比較）。

**VCD の深いアーキテクチャでの崩壊（付録 M.4, Table 15）**

| Benchmark | 8B | 4B |
|---|---|---|
| POPE | 12.83% | 0% |
| MME | 69.21% | 0.13% |

ACD は全設定で 0%（p.32, Table 15）。本文（p.8）は同じ値を 12.8%（POPE）と 69.2%（MME）と丸めて述べ、8B の VCD が EOS の確率をペナルティ閾値より下に押し下げる失敗だとする。

原因について論文は、深いアーキテクチャで logit 分布が鋭く、logit 引き算が EOS の確率をペナルティ閾値より下に押し下げることを挙げ、出力は非英語トークンの無限ループや文字化けになると述べる（p.8, p.32）。ACD は attention 層の介入が自然なトークン順位を保つのでゼロだと述べる。VCD の 4B 側の POPE は 0%、MME は 0.13%（p.32, Table 15）で、崩壊は 8B に集中している。

**MME 全体（付録 J, Figure 8）**: LLaVA-1.5 の MME 全サブタスクで VCD+ACD は VCD に対し知覚・認知の両方で一貫して改善し、Commonsense Reasoning・OCR・Text Translation のような認知的に難しいカテゴリで特に大きいと述べる（p.29）。Figure 8 のグラフ内の数値は OCR 対象外で、判読していない（本レポートは Figure 8 の値を転記しない）。

**理論解析（付録 B, p.16–19）**

- 定義 B.1・命題 B.2（attention 摂動の次元非依存な上界）: A_clean と A_noisy が確率単体 Δ^{L−1} 上の分布なら ‖A_clean − A_noisy‖₁ ≤ 2、‖…‖₂ ≤ √2 で、系列長 L にもモデル次元 d にも依存しない（式 11。証明は正の部分集合 I+ と負の部分集合 I− への分割による）。
- 命題 B.3（logit 摂動の次元依存の上界）: 最終 LayerNorm を持つモデルで ‖z_clean − z_noisy‖₂ ≤ 2√d·‖W_head‖₂（式 15。‖h‖₂≈√d という LayerNorm 後の仮定による）。注 B.4: LLaVA-1.5-7B は d=4096、‖W_head‖₂≈10 とすると上界は約 1280 で、attention 側の √2≈1.41 の約 3 桁（orders of magnitude）上になる（p.16）。
- 定理 B.6（伝播経路の長さ）: CD の摂動は softmax の直前に入る（経路長 1）。ACD の摂動は value 集約・射影・LN・FFN などを経て N−l+1 層を通ってから出力確率に効く。この長い経路が 2 つの安定化効果を生む（p.17）。(1) 部分空間への閉じ込め: attention 出力 O=AV の摂動 Δh=ΔA·V は V の列空間に入り、rank(V)=r なら r 次元部分空間に閉じ込められる（命題 B.7）。深い層で V が近似的に低ランクになるなら、さらに有効次元が減る。logit 層 CD の摂動は語彙全体 |V| 次元に広がり得る。(2) LayerNorm の安定化: LayerNorm は学習スケールのため厳密には縮小写像ではないが、1 次近似で摂動を x と全 1 ベクトルに直交する部分空間に射影し、各層で自由度を 2 つ除く（(d−2) 次元に制約）（式 22）。
- 補題 B.8（ソフトマックスは ℓ2 に関して 1-Lipschitz）と補題 B.9（TV(p,p′)=½‖p−p′‖₁ ≤ (√n/2)‖p−p′‖₂）。
- 定理 B.10（logit 層 CD の順位逆転条件）: z_i^clean>z_j^clean のとき、CD の強度 α で順位が逆転するのは z_i^noisy − z_j^noisy > (1+α)/α·(z_i^clean − z_j^clean) と同値（式 25）。系 B.11: α=1 ではノイズ側の選好差が clean の差の 2 倍を超えると逆転する。α→∞ では閾値 (1+α)/α→1 となり、clean と noisy の選好が食い違うどのトークン対でも逆転が起きやすくなる。注 B.12: ACD の摂動は logit 差を直接変えず、attention→logit の写像 Φ は value 集約・LN・FFN を含む非線形な合成で attention の大きさと logit の間に単純な線形関係がないので、順位逆転が起きにくい。
- 定理 B.13（出力分布の滑らかさ）: Δ_CD=TV(p^CD, p^vanilla) に対し Δ_CD ≤ α√|V|·√d·‖W_head‖₂ = O(α√(d·|V|))（式 29）。一方、ACD は入力摂動が ‖A^ACD − A^clean‖₂ ≤ α√2（命題 B.2）に抑えられ、value 集約による低ランク閉じ込めと LN の安定化が組み合わさって、Δ_ACD ≪ Δ_CD が経験的に観察される（付録 C で検証）。論文自身が、Φ は残差接続を含むので大域的な縮小性は保証できず、ACD 側は構造的な上界であって厳密な定理ではないと断っている（p.18）。
- 系 B.14: 上記から ACD は深刻な順位逆転を起こさず、式 5 のペナルティが不要になり β の調整も要らない。系 B.15: ‖A^ACD − A^clean‖₂ が α に線形で係数が小さく次元に依存しない（√2≈1.41）ので α に頑健。注 B.16: Fisher-Rao 計量を持つ確率単体は p_i→0 の境界で曲率が増し、attention を極端な値へ動かす摂動を暗黙に罰する幾何学的正則化になる（p.19）。
- 付録 F の命題 F.1（累積乖離の有界性）: 各層の変換 f_l が Lipschitz 定数 K_l<1 なら ‖δ_L‖ ≤ ‖δ_0‖·Π(1+K_l)（式 34）。K_l≪1 なら Π(1+K_l)≈exp(ΣK_l) で、乖離は K_l の和の指数までしか増えない。系 F.2（モダリティ依存の乖離）: 両ストリームのテキスト入力が同一で視覚入力だけが違うので初期乖離は ‖δ_0^(T)‖=0 かつ ‖δ_0^(V)‖>0。よって全層でテキストの類似度の期待値は視覚より高く（式 37）、その差 Δ_l が ACD の使う信号になる（p.25）。

注（本ページ作成者の観察）: 命題 B.3 の ‖W_head‖₂≈10 は論文が「典型的」と置いた値であり、実モデルでの測定値の記載は確認できなかった（p.16）。理論の結論（Δ_ACD≪Δ_CD）自体は付録 C の実測に拠っている。

**定性ケーススタディ（付録 N, Figure 9–12, p.33–36）**: CHAIR と LLaVA-Bench の事例で、Regular・VCD・VCD+ACD の記述を並べ、幻覚の部分を赤字で示す。本文は、より一貫して多様な内容が得られるとだけ述べる。例えば p.33 の図は、正解（GT）が 4 つのボウルの食卓であるのに対し、Regular と VCD が 3 つのボウルと書き、VCD+ACD は 4 つのボウルと書いている。p.34 の象と男性の事例では、VCD が「象が水に入って歩いている」「アイロン台」といった存在しない物体を述べ、VCD+ACD は男性が象に帽子を差し出す場面に近い記述になる。図中の赤字ハイライト（幻覚箇所）は OCR に含まれず、どの語が幻覚と判定されたかは本レポートでは確認していない。
**GPT-5 評価プロンプト（付録 O, Figure 13・14, p.37–38）**: Figure 13 は 2 つの AI アシスタントの画像記述を、幻覚の有無（Accuracy）と、幻覚を除いた詳細さ（Detailedness）で 1–10 点採点させ、理由を出力させるプロンプトで、順序の偏りを避ける旨を含む。Figure 14 のコヒーレンス評価プロンプトは画像のため判読していない（p.38 は図のみ）。

### 制約・限界・失敗ケース

論文が自ら限界として章立てした節はない（結論と Impact Statement に限界の議論なし。p.9–10）。本文・付録から読み取れる、論文自身が示している制約と条件を挙げる。
- **推論課題の効果は小さい**: LLaVA-Bench の Complex カテゴリでは利得が小さく、言語の事前分布に依存する課題では logit 層 CD が主役のままだと論文は認める（p.8）。
- **元からある幻覚の修正は控えめ**: 層別分析で、ベースモデルが既に幻覚を出す事例（54.2%）での Chair_i の改善は VCD 23.0→VCD+ACD 22.6 にとどまる。主な効果は logit 層 CD が新たに作る劣化の抑制である（p.31, Table 12）。
- **POPE の Accuracy は一部で下がる**: Table 5 の LLaVA-1.5 VCD は Random の Accuracy が 87.6→86.5 に下がるなど、F1 は上がっても全指標が上がるわけではない（p.9, Table 5。作成者の確認）。
- **MME の Cognition は Regular を下回る構成がある**: LLaVA-1.5 の ICD+ACD は 290.3 で Regular の 294.6 より低い（p.8, Table 3）。
- **計算コストは通常デコードより大きい**: VCD+ACD は VCD より速いが、Regular の 0.276s に対し 0.493s と約 1.8 倍の遅延である（p.29, Table 8）。
- **評価の依存**: コヒーレンスと LLaVA-Bench の採点は GPT-5 に依存する（p.7, p.9）。採点者のばらつきや人手評価との相関は報告がない（確認できなかった）。
- **対象モデルの範囲**: LLaVA-1.5（7B・13B）、Qwen-VL（7B）、Qwen3-VL（4B・8B）に限る。Qwen3-VL の評価は VCD との比較のみで、ICD・SID との組み合わせは報告がない（p.8, Table 4・Table 13・Table 14）。それより大きいモデルや他系統（例: InternVL・GPT 系）の結果は確認できなかった。
- **単一試行の報告**: 全表に標準誤差・信頼区間・複数シードの記載はない（確認できなかった）。差が 1 ポイント前後の比較が多く、統計的な有意性は不明。
- **実装上の前提**: ICD+ACD ではプロンプト長を揃える必要がある（p.7）。SID+ACD はマスクと平滑化の前処理を要する（p.7）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Chair_i | 18.5（Regular）→ 16.2（VCD）→ 14.3（VCD+ACD） | LLaVA-1.5・CHAIR | (p.7, Table 1) |
| Chair_s | 54.1 → 51.8 → 51.0 | 同上 | (p.7, Table 1) |
| Recall | 73.4 → 76.8 → 78.3 | 同上 | (p.7, Table 1) |
| Chair_i（SID+ACD） | 13.3（SID は 14.1） | LLaVA-1.5・CHAIR | (p.7, Table 1) |
| Chair_i（Qwen-VL・VCD+ACD） | 12.5（VCD は 13.7） | CHAIR | (p.7, Table 1) |
| LLaVA-Bench Total Accuracy | 4.30 → 6.10（+1.80） | LLaVA-1.5・VCD→VCD+ACD・GPT-5 | (p.8, Table 2) |
| LLaVA-Bench Total Accuracy | 5.40 → 7.11（+1.71） | Qwen-VL・VCD→VCD+ACD | (p.8, Table 2) |
| MME Perception | 1475.4 → 1497.7（+22.3） | LLaVA-1.5・VCD→VCD+ACD | (p.8, Table 3) |
| MME Cognition | 284.3 → 298.5（+14.2） | 同上 | (p.8, Table 3) |
| POPE F1（Qwen-VL・Random） | 86.8 → 87.8（+1.0） | VCD→VCD+ACD | (p.9, Table 5) |
| POPE F1（LLaVA-1.5・Popular） | 83.7 → 84.9（+1.2） | VCD→VCD+ACD | (p.9, Table 5) |
| Chair_i（Qwen3-VL-4B） | 11.4（Regular）→ 8.8（ACD）、−22.8% | CHAIR | (p.8, Table 4) |
| VCD の出力崩れ率（Qwen3-VL-8B） | POPE 12.83%・MME 69.21% | ACD は 0% | (p.32, Table 15) |
| CIDEr | 0.266 → 0.231（VCD）→ 0.266（VCD+ACD） | LLaVA-1.5・CHAIR | (p.9, Table 7) |
| BLEU-4 | 0.094 → 0.054 → 0.096 | 同上 | (p.9, Table 7) |
| GPT-5 補助コヒーレンス | 0.920 → 0.860 → 0.980 | 同上 | (p.9, Table 7) |
| 遅延 | 0.537s → 0.493s/例（−8.2%） | LLaVA-1.5・POPE・RTX 3090 | (p.29, Table 8) |
| GPU メモリ | 15.8G → 15.3G（−3.2%） | 同上 | (p.29, Table 8) |
| ASS の位置割合 | clean>noisy 約 32%、clean≤noisy 約 68% | 500 組の COCO 画像・キャプション対 | (p.5) |
| ASS の attention 質量 | Case 1: 正解物体 74.2%・幻覚領域 12.5%、Case 2: 18.7%・61.3% | 500 枚の COCO 画像 | (p.8) |
| 平均 TV 距離 | 0.653（VCD）→ 0.131（VCD+ACD）、−79.9% | LLaVA-1.5-7B・500 画像 | (p.20) |
| 平均 KL | 2.157（VCD）→ 1.927（VCD+ACD）、−10.7% | 同上 | (p.20) |
| α=1.5 の VCD の Chair_i | 16.2 → 24.3（+50%） | LLaVA-1.5-7B・CHAIR | (p.23) |
| 層間のコサイン類似度 | 最小 0.59（Layer 18）、テキスト 0.71±0.04、視覚 0.62±0.04 | LLaVA-1.5-7B・100 事例・T=800 | (p.26) |
| 層別: Clean Correct の Chair_i | 8.2（VCD）→ 4.5（VCD+ACD）、−45.1% | LLaVA-1.5・CHAIR | (p.31, Table 12) |

## 未収録数値と理由

- 参考文献（p.10–14）の年号・ページ番号・arXiv 番号・巻号: 引用書誌の数値で、本論文の結果ではないため。
- 助成番号（p.10 の Grant JSZL2023416A001）: 謝辞中の識別番号で結果ではないため。
- 著者の所属脚注・PMLR 306 の通し番号（p.1）: 書誌情報のみ（PMLR 306 は Citation に収録）。
- Figure 4（p.22）と Figure 6（p.24）、Figure 8（p.29）のグラフ内の目盛り・凡例の値: 図中の数値は OCR 対象外で、本文に書かれた要約値（Figure 4 の TV・KL 統計）は収録済み。Figure 8（MME 全サブタスク）と Figure 6（正規化 α）の曲線の値は、主結果が本文に要約されており読み取りを省いた。
- Figure 5（p.23）の曲線上の最適点・端点以外の点: 概数として本文の項に目視値を併記し、正確な値は原本の図を参照とした。
- Figure 3（p.6）・Figure 9–12（p.33–36）・Figure 13–14（p.37–38）の画像内のテキストや事例内の数詞: 定性図で、結果の数値ではないため。事例の要点のみ記した。
- 付録 B・F の定理証明中の係数、式番号、不等式の定数（例: 1/2、√n/2、(d−2)）: 証明の式中の係数で、結論となる上界（2、√2、2√d·‖W_head‖₂、約 1280、α√(d·|V|) など）は収録済み。
- 式 38–44（CHAIR と POPE の定義式）の分子分母: 評価指標の定義で、記述で内容を要約したため式そのものは転記していない。
- 付録 A（p.15）の概要中の節番号参照: 構成の説明のみ。

## What it changes in the wiki

- **ハルシネーション対策の位置づけ**: LVLM の学習不要なハルシネーション対策（Contrastive Decoding 系）に、「対比の場所を logit から attention へ移す」という軸を追加できる。既存の幻覚・コンテキスト関連のページにある CD の説明があれば、logit 引き算が coherence を壊す機構（P_original/P_distorted^α の再重み付け、機能語への罰、EOS 確率の抑圧）と、ペナルティ項が副作用の打ち消しである点を追記する候補。
- **評価の読み方**: 幻覚指標（CHAIR・POPE）だけでなく、CIDEr・BLEU-4・GPT-5 採点でコヒーレンスを同時に測る必要があることを示す事例。VCD は Regular 比で BLEU-4 が 42.6% 低下する（p.9, Table 7）。
- **新しいモデルでの失敗**: Qwen3-VL-8B で VCD の出力崩れ率が MME 69.21%（p.32, Table 15）。古いモデルで効いた推論時の介入が、新しいモデルで壊れる事例として、Qwen3.x 系・VLM の運用知見に紐づけられる。
- **アブレーションの型**: 「ペナルティ除去」「uniform 引き算 vs ASS」「閾値 τ 感度」「サンプリング戦略」「α 頑健性」と、構成要素を 1 つずつ置換して寄与を測る型として参照できる（Table 6・10・11、Figure 5）。
- 詳細な更新候補は writer-notes.md に記録（マネージャー側で配置判断）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]（MME・POPE・CHAIR など VLM 系ベンチマークの参照先候補）
- [[wiki/concepts/llm-hallucination]]（幻覚の軽減戦略の節に CD 系の位置づけを追記する候補）
- [[wiki/concepts/text-generation-decoding]]（デコード戦略の一種としての CD）
- [[wiki/concepts/attention-mechanism]]（attention 重みの確率単体上での滑らかさ）
- [[wiki/concepts/vlm-architectures]]（LLaVA-1.5・Qwen-VL・Qwen3-VL の構成）
- [[wiki/entities/qwen3-vl]]（VCD の出力崩れが 8B で顕著だった対象）
- [[wiki/concepts/ablation-study-reporting]]（構成要素・閾値・α・サンプリングの切り分け事例）

> Full text: [[raw/papers/Beyond_Logits_Coherent_Hallucination_Mitigation_via_Attention_Contrastive_Decoding]]
