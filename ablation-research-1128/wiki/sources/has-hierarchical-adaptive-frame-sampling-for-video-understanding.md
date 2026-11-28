---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/HAS_Hierarchical_Adaptive_Frame_Sampling_for_Video_Understanding.pdf
sidecar: raw/papers/HAS_Hierarchical_Adaptive_Frame_Sampling_for_Video_Understanding.md
tags: [paper, video-understanding, frame-sampling, determinantal-point-process, mllm, training-free]
confidence: high
---

# HAS: Hierarchical Adaptive Frame Sampling for Video Understanding

## Citation

- **タイトル**: HAS: Hierarchical Adaptive Frame Sampling for Video Understanding
- **著者**: Yuyao Sun, Daiqi Shi, Shuang Li, Liao Zhang, Yang Cai, Deqing Wang（責任著者）。所属は Beihang University と Independent Researcher (p.1)
- **発表**: NeurIPS 2026 形式（p.1 脚注に "40th Conference on Neural Information Processing Systems (NeurIPS 2026)" とあり、採択可否の記載は無い）。arXiv:2611.34544v1 [cs.CV], 2026-11-25 (p.1。左端の縦書き表記。サイドカー内の OCR は拾えておらず PDF 直読で確認)
- **arXiv**: 2611.34544
- **URL**: https://arxiv.org/abs/2611.34544
- **OCR**: layout モード（GLM-OCR + PP-DocLayoutV3）。直読で補正した箇所は p.6 Table 1 の行ラベル（OCR ではモデル名の行が 1 行ずつずれ、Qwen2.5-VL 系の行が欠落していた。pdftotext -layout と突き合わせて修正）。数値セルは原本と一致。

## Summary

動画 QA で MLLM に渡すフレームを選ぶ学習不要のサンプリング法 HAS を提案する。第 1 段で DPP（行列式点過程）により「クエリ関連かつ冗長でない」バックボーンフレームを選び、第 2 段でバックボーンの時間的な散らばり（エントロピー）から残り予算を Local Context と Global Context に動的配分する (p.3-5)。Qwen2.5-VL-7B・LLaVA-Video-7B・InternVL3-8B に差し込み、LVB・VideoMME・MLVU の 64 フレーム設定で一様サンプリング（UNI）に対し大半の列で向上させた（例: LLaVA-Video-7B の MLVU M-D 53.7 → 60.6、InternVL3-8B の VideoMME Med. 66.4 → 70.0）(p.6, Table 1)。重みは凍結し、変えるのは入力フレームの選び方のみ (p.4, Figure 1; p.6)。

## Key claims

### 何が新しいか（核心）

- 既存のサンプリングは「一様（全体を均等に覆う）」か「関連度順（重要場面を拾う）」のどちらか単一原理で動き、全体の物語理解を要する質問と、短い区間の細部を要する質問という異質な要求に同時に応えられない、という問題設定を明示した点を新規性とする。著者らは、この「クエリ依存の証拠要求」を明示した最初の研究だと主張している (p.3)。
- 差分は 2 点。(1) 関連度だけでなく冗長性も同時に扱う DPP をバックボーン選択に使う。(2) バックボーン同士の時間的配置（密集か分散か）をクエリの性質の手がかりとみなし、Local/Global の予算比を入力ごとに決める (p.2)。
- 解釈: バックボーンが密集 → 質問は短い区間に集中 → Local を厚くする。疎に広がる → 対象が動画全体に再出現 → Global を厚くする (p.2, p.5)。

### 手法

問題設定 (p.3): 動画 V は T フレーム。モデル M は K フレーム（K ≪ T）しか入力できない。サンプリング S が I = S(V, Q) を返す。理想は正解確率を最大化する I*（式 1）だが、1 インスタンスでも全部分集合を MLLM で評価する必要があり実現不能なので、近似する S_ours を設計する。

前処理 (p.6): 各動画をまず 1 FPS で候補プールにし、そこから最終フレームを選ぶ。関連度は CLIP-B で計算する (p.6)。

**段階 1: Backbone Frame Construction** (p.3-4)
1. CLIP でフレーム埋め込み f_i とクエリ埋め込みを取り、コサイン類似度で関連度 r_i を得る。
2. カーネル L_ij = r_i · sim(f_i, f_j) · r_j（式 2）。sim はフレーム埋め込み間のコサイン類似度。
3. DPP は部分集合 I に det(L_I) に比例する確率を与える。関連度の総和と多様性を同時に反映する。MAP 推論（式 3、サイズ k_b で det(L_I) 最大化）はNP困難なので Chen et al. [5] の高速貪欲 MAP 推論を使う（対数行列式への限界利得が最大のものを逐次追加）。
4. 適応的停止基準: 残り候補すべての限界利得が閾値 η を下回った時点で打ち切る（固定予算で低関連度フレームを無理に選ばないため）。既定 η = 0.03 (p.6)。
5. DPP 用の候補集合は、関連度上位 6K フレーム（K はフレーム予算）で構成する (p.6)。

**段階 2: Adaptive Contextual Enrichment** (p.4-5)
- 残り予算 k_context = K − |I_backbone|。
- **Local Context（ripple expansion）**: バックボーンを関連度降順に FIFO キューへ入れ、各フレームを展開点とする。展開点を取り出し、時間軸の前後両方向に隣接フレームを走査する。停止条件は「既選択フレームに当たる」か「未選択フレームの展開点との類似度が τ を下回る」。条件を満たした新規フレームは I_LC に追加し、新たな展開点としてキューに入れる（伝播）。|I_LC| が Local 予算 k_LC に達したら終了。
- **Global Context**: 動画全体を覆う I_GC を追加する。複数戦略を試した結果、単純な一様サンプリングが最良だったため既定とする (p.5; 比較は Table 4)。
- **適応的予算配分**: 時間軸を B 個の等幅ビンに分割（B = |I_backbone|）。バックボーンフレーム t の関連度 s_t をビンごとに集計して a_b = Σ s_t · 1(t ∈ b)（式 4）。正規化して p_b = a_b / Σ a_j（式 5）。正規化エントロピー S_glob = −Σ p_b log(p_b + ε) / log B（式 6）を globalness スコアとする。Global に ⌊S_glob · k_context⌋ フレーム、残りを Local に割り当てる (p.5)。
- 最終集合 I_final = I_backbone ∪ I_GC ∪ I_LC (p.5)。
- 16 フレームの低予算では 3 分割すると各部分が少なすぎるため、第 1 段 DPP のみの簡略版を使う (p.8)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベンチマーク | Video-MME（Short/Med./Long）、LongVideoBench（LVB。600 と 3600 の 2 区分、LVB-60s は 1 fps からの再サンプルと相容れないため除外）、MLVU（Hol./S-D/M-D）。1 時間を超える動画を含む | p.5, p.6 |
| 適用モデル | Qwen2.5-VL-7B、InternVL3-8B、LLaVA-Video-7B（重みは凍結） | p.5, p.6 |
| 比較手法 | UNI（各モデルの既定の一様サンプリング）、TOP（関連度降順）、AKS（関連度と時間的カバレッジを同時考慮）、TSTAR（物体中心の視覚探索で粗→細に時間領域を絞る。Table 1 では 3 モデルすべてに +TStar 行がある） | p.5, p.6 |
| フレーム予算 | 主実験 64。Table 2 で 64/32/16 | p.6, Table 1; p.8, Table 2 |
| 評価基盤 | VLMEvalKit | p.6 |
| 事前サンプリング | 1 FPS（Table 5 で 2/1/0.5/0.25 を比較） | p.6; p.9, Table 5 |
| 関連度モデル | CLIP-B | p.6 |
| DPP 候補 | 関連度上位 6K フレーム | p.6 |
| η | 0.03（主実験すべて） | p.6; p.9 |
| τ | 本文で値の記載を確認できなかった（感度は「Appendix ??」参照とあるが、この PDF（12 ページ）に付録は無い） | p.9 |
| 計算資源・学習 | 学習なし。GPU 種別・台数・時間の記載は確認できなかった | — |

### 主結果

Table 1: 長尺動画ベンチマークの主結果（太字・下線は群内の最良・次点だが OCR では書式が失われているため転記していない）。LVB-60s は除外 (p.6, Table 1)。OCR で行ラベルが 1 行ずれていたため、原本 PDF（pdftotext -layout）と照合して修正した。

| Model | Size | Frames | LVB 600 | LVB 3600 | VMME Short | VMME Med. | VMME Long | MLVU Hol. | MLVU S-D | MLVU M-D |
|---|---|---|---|---|---|---|---|---|---|---|
| (Proprietary) GPT4o | - | - | 66.7 | 61.6 | 77.7 | 66.2 | 59.8 | 79.4 | 53.7 | 35.7 |
| (Proprietary) Gemini-1.5-Flash | - | - | 63.1 | 57.3 | 71.3 | 58.6 | 52.1 | 73.9 | 52.5 | 27.9 |
| (Open-source) VideoChat2 | 7B | 16 | 39.0 | 37.5 | 54.2 | 42.8 | 39.9 | 71.7 | 50.0 | 24.9 |
| Long-VITA | 14B | 64 | 52.7 | 46.8 | 74.6 | 61.2 | 55.0 | 81.0 | 69.8 | 50.1 |
| LLAVA-OV | 72B | 64 | 61.6 | 56.5 | 77.2 | 63.2 | 58.2 | 83.1 | 74.9 | 48.6 |
| LLAVA-Video | 72B | 64 | 63.9 | 59.3 | 80.8 | 68.6 | 62.1 | 81.2 | 78.7 | 55.7 |
| Qwen2.5VL | 7B | 64 | 59.0 | 51.1 | 73.9 | 62.3 | 52.2 | 80.6 | 66.0 | 43.9 |
| + TOP | 7B | 64 | 62.9 | 56.0 | 74.2 | 62.3 | 53.8 | 76.5 | 72.2 | 54.4 |
| + TStar | 7B | 64 | 62.6 | 55.8 | 74.2 | 63.4 | 50.3 | 78.8 | 72.4 | 55.5 |
| + AKS | 7B | 64 | 62.1 | 56.2 | 74.4 | 65.1 | 54.9 | 82.3 | 71.4 | 51.0 |
| + HAS | 7B | 64 | 63.8 | 56.4 | 74.8 | 65.3 | 55.4 | 80.8 | 73.4 | 57.2 |
| LLAVA-Video | 7B | 64 | 59.2 | 50.9 | 75.9 | 63.2 | 52.1 | 79.7 | 75.0 | 53.7 |
| + TOP | 7B | 64 | 62.1 | 53.7 | 76.9 | 59.8 | 51.9 | 75.6 | 74.4 | 57.7 |
| + TStar | 7B | 64 | 61.9 | 53.9 | 76.6 | 63.7 | 51.4 | 76.7 | 75.1 | 56.8 |
| + AKS | 7B | 64 | 61.4 | 54.3 | 77.0 | 65.1 | 55.0 | 79.3 | 74.9 | 52.7 |
| + HAS | 7B | 64 | 63.1 | 56.2 | 77.6 | 64.3 | 55.0 | 80.6 | 76.1 | 60.6 |
| InternVL3 | 8B | 64 | 61.7 | 53.0 | 76.2 | 66.4 | 55.4 | 84.7 | 73.9 | 52.5 |
| + TOP | 8B | 64 | 63.6 | 56.2 | 77.8 | 63.6 | 54.6 | 80.8 | 75.4 | 57.0 |
| + TStar | 8B | 64 | 64.1 | 55.7 | 77.6 | 66.9 | 54.1 | 81.7 | 76.3 | 57.5 |
| + AKS | 8B | 64 | 63.3 | 54.8 | 77.2 | 68.9 | 55.3 | 82.3 | 75.0 | 52.9 |
| + HAS | 8B | 64 | 64.6 | 56.4 | 78.1 | 70.0 | 56.3 | 82.3 | 77.6 | 58.1 |

(p.6, Table 1。括弧付きの区分名 "(Proprietary)" "(Open-source)" は原本の群見出し行で、数値行ではない)

HAS をベースライン（UNI = 無印行）と比べた差分（再計算。列順は LVB600 / LVB3600 / Short / Med. / Long / Hol. / S-D / M-D）:

| モデル | 差分 (HAS − 無印) |
|---|---|
| Qwen2.5-VL-7B | +4.8 / +5.3 / +0.9 / +3.0 / +3.2 / +0.2 / +7.4 / +13.3 |
| LLaVA-Video-7B | +3.9 / +5.3 / +1.7 / +1.1 / +2.9 / +0.9 / +1.1 / +6.9 |
| InternVL3-8B | +2.9 / +3.4 / +1.9 / +3.6 / +0.9 / −2.4 / +3.7 / +5.6 |

(p.6, Table 1 から算出)。InternVL3-8B の MLVU Hol. は無印 84.7 が最高で、HAS は 82.3 と下回る。

本文が述べる主な読み (p.6-7):
- LLaVA-Video-7B の LVB-3600 で HAS は 56.2 となり、次点 AKS の 54.3 に対し +1.9 (p.6, Table 1)。
- VideoMME Long で InternVL3 + HAS は 56.3、AKS は 55.3 とされる (p.6)。ただし Table 1 の InternVL3 + AKS の Long 列は 55.3（一致）。
- MLVU では InternVL3-8B の S-D 77.6・M-D 58.1 が最高。Hol. は LLaVA-Video で 80.6、InternVL3 で 82.3 が「最良・次点」と記述 (p.6-7)。Table 1 では LLaVA-Video の Hol. は HAS 80.6 が TOP/TStar/AKS（75.6/76.7/79.3）を上回るが、InternVL3 の Hol. 82.3 は AKS と同値で、TStar 81.7 を上回る一方、無印 84.7 が最高である点は本文に書かれていない (p.6, Table 1)。
- LLaVA-Video-7B + HAS の MLVU M-D 60.6 は 72B の LLAVA-Video の 55.7 を上回ると本文は述べる（p.7）。Table 1 の LLAVA-Video 72B 行の M-D は 55.7 で、本文の数値と一致する（LLAVA-OV 72B は 48.6）(p.6, Table 1)。
- InternVL3-8B + HAS の VideoMME Med. 70.0 は GPT-4o の 66.2 を上回る (p.7; p.6, Table 1)。

定性例 (p.7, Figure 2): 事例 1 では DPP が質問に必要な 3 つの別個の場面を捉え、AKS と TOP は一部を取り逃がす。Global Context が動画の進行の全体像を補う。事例 2 では Local Context が正答に必要な短期文脈を補い、AKS/TOP はキーフレームのみで誤答となる。追加の定性例は付録にあるとされるが、この PDF には付録が含まれない。図の画像は OCR 対象外。

### Ablation・分析

**Table 2: フレーム予算（InternVL3、各ベンチマークの集計値）** (p.8, Table 2)

| 手法 | LVB 64 | LVB 32 | LVB 16 | VMME 64 | VMME 32 | VMME 16 | MLVU 64 | MLVU 32 | MLVU 16 |
|---|---|---|---|---|---|---|---|---|---|
| UNI | 59.8 | 56.4 | 55.1 | 66.0 | 64.4 | 61.9 | 73.1 | 70.0 | 65.8 |
| TOP | 61.8 | 60.9 | 60.0 | 65.3 | 63.5 | 61.0 | 74.6 | 73.0 | 69.4 |
| AKS | 61.1 | 59.5 | 60.1 | 67.1 | 66.2 | 65.8 | 74.3 | 73.1 | 65.0 |
| HAS | 62.2 | 61.5 | 60.7 | 68.1 | 66.7 | 66.2 | 75.8 | 74.1 | 71.4 |

- 64 と 32 では全ベンチマークで HAS が最良。32 フレームで VideoMME 66.7 vs 次点 AKS 66.2、LVB 61.5 vs 次点 TOP 60.9 (p.7)。
- 16 フレームでは 3 分割が細かすぎるため DPP のみの簡略版を使用。それでも 3 ベンチマークで最良（VideoMME 66.2、LVB 60.7、MLVU 71.4）(p.7-8)。
- 検算: VideoMME 列は Table 1 の Short/Med./Long の平均と一致する（InternVL3 無印 (76.2+66.4+55.4)/3=66.0、TOP 65.3、AKS 67.1、HAS 68.1）。LVB・MLVU の集計値は Table 1 の単純平均とは一致せず（例: InternVL3 無印 LVB は 600/3600 の平均 57.35 に対し 59.8）、集計方法は論文に記載なし。

**Table 3: コンポーネント ablation（InternVL3、64 フレーム）** (p.8, Table 3)

| 構成 | LVB 600 | LVB 3600 | Short | Med. | Long | Hol. | S-D | M-D |
|---|---|---|---|---|---|---|---|---|
| TOP | 63.6 | 56.2 | 77.8 | 63.6 | 54.6 | 80.8 | 75.4 | 57.0 |
| DPP | 63.8 | 55.7 | 78.0 | 64.8 | 55.4 | 82.2 | 76.3 | 56.8 |
| DPP+GC | 64.3 | 56.0 | 77.9 | 68.3 | 57.0 | 82.3 | 77.1 | 57.9 |
| DPP+LC | 61.7 | 56.4 | 78.0 | 67.0 | 55.2 | 82.3 | 77.9 | 59.1 |
| HAS | 64.6 | 56.4 | 78.1 | 70.0 | 56.3 | 82.3 | 77.6 | 58.1 |

(OCR では列見出しが「模型」と出ていたが、原本の見出しは Model / Frames (p.8, Table 3))
- DPP vs TOP: ほとんどの指標で向上。VideoMME-Med 64.8 vs 63.6、MLVU Hol. 82.2 vs 80.8 (p.8)。関連度と多様性の両立が理由と著者は説明する。
- GC 追加は全体意味が効く列で伸び、VideoMME-Med 64.8 → 68.3。LC 追加は細部系で伸び、MLVU S-D 77.9・M-D 59.1。補完関係が適応配分の動機 (p.8)。
- HAS は LVB-600 で 64.6、VideoMME-Med で 70.0 と最高。一方 DPP+GC の VideoMME-Long 57.0、DPP+LC の MLVU S-D 77.9・M-D 59.1 は HAS を上回る。著者は「ベンチマークが局所・全体のどちらかを強く好む場合があるため」と説明し、HAS は列間の振れ幅が小さい点を強みとする (p.8)。なお LVB-600 では DPP+LC が 61.7 と DPP 単独の 63.8 より低い (p.8, Table 3)。

**Table 4: Global Context サンプリング戦略（InternVL3、64 フレーム相当。条件の明記は本文に無い）** (p.9, Table 4)

| 方法 | LVB | VideoMME | MLVU |
|---|---|---|---|
| UNI | 62.2 | 68.1 | 75.8 |
| MiS | 61.0 | 67.4 | 76.0 |
| CLUS | 61.1 | 67.9 | 75.7 |
| TB | 61.9 | 67.4 | 75.2 |

- UNI = 一様間隔、MiS (Max-in-Segment) = 一様区間ごとに最も関連度が高いフレーム、CLUS = 一様区間内でクラスタリングし最大クラスタの重心、TB (Temporal Bridging) = 最大の時間的ギャップの中点を反復的に追加 (p.8)。
- UNI が LVB と VideoMME で最良。MLVU のみ MiS が 76.0 で UNI の 75.8 を僅かに上回る (p.9, Table 4)。理由として、MiS/CLUS は関連度や中心性のバイアスを持ち、Global に求める偏りのない時間的概観と矛盾すると述べる (p.9)。UNI の数値 62.2/68.1/75.8 は Table 2 の HAS 64 フレーム列と一致する。

**Table 5: 事前サンプリング FPS** (p.9, Table 5)

| FPS | LVB | VideoMME | MLVU |
|---|---|---|---|
| 2 | 62.3 | 68.7 | 76.1 |
| 1 | 62.2 | 68.1 | 75.8 |
| 0.5 | 61.3 | 68.0 | 75.3 |
| 0.25 | 61.1 | 67.6 | 75.4 |

- FPS が高いほど概ね精度が上がる（候補が細かくなる）。ただし関連度計算コストが FPS に比例して増えるため、主実験は 1 FPS（効率との折衷）(p.9)。2 FPS との差は LVB +0.1、VideoMME +0.6、MLVU +0.3（再計算、p.9, Table 5）。0.5 → 0.25 の MLVU は 75.3 → 75.4 と単調でない。

**η の感度（Figure 3）** (p.9, Figure 3): η は DPP の限界利得閾値で、小さいほどバックボーンが増える。性能は 3 ベンチマークで一貫して「上がってから下がる」形となり、η = 0.03〜0.04 付近が最良とされる。η が小さすぎると低関連度フレームが混ざり第 2 段の予算が足りない。大きすぎると主要場面を取り逃す。これを 2 段構成の必要性の裏づけとする。Figure 3 (a)-(d) は横軸 η が 0.01〜0.15。(a)-(c) の性能は η = 0.03 前後で山をつくり、大きい η へ向かって概ね低下する（MLVU は 0.03〜0.07 付近の小さな山のあと低下）。(d) のバックボーン枚数は η = 0.01 で 50 強、η が増えるほど単調に減り 0.15 で 10 未満（図の目盛りからの目視で、正確な値ではない）。グラフ内の個別数値は転記していない。τ の感度は付録（本 PDF に無し）。

### 制約・限界・失敗ケース

- Conclusion に限界節は無い (p.9)。論文自身が認めている点は次のみ。16 フレームの極端な低予算では 3 分割が過度に細かくなるため DPP のみに簡略化する必要がある (p.8)。
- 複数条件で HAS が最良とならない。InternVL3 の MLVU Hol.（無印 84.7 > HAS 82.3）、Qwen2.5-VL の MLVU Hol.（AKS 82.3 > HAS 80.8）、LLaVA-Video の VideoMME Med.（AKS 65.1 > HAS 64.3）、InternVL3 の MLVU Hol.（AKS と同値 82.3 だが無印 84.7 が上）、LLaVA-Video の VideoMME Long（AKS と同値 55.0 の同率）も最良ではない (p.6, Table 1)。「大半の評価で最良」という本文の表現どおり、全勝ではない。
- 関連度は CLIP-B 1 つに依存する。関連度の質が結果に与える影響の分析は本文に無い（確認できなかった）。
- 計算コスト（1 FPS 候補全フレームの CLIP 埋め込み・DPP・ripple expansion の実行時間）の定量値は記載なし。FPS が増えると関連度計算が高コストになるとの記述のみ (p.9)。
- 評価は 7-8B 級 3 モデル、3 ベンチマーク、VLMEvalKit のみ。統計的な有意性・分散の報告は確認できなかった。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| MLVU M-D | 53.7 → 60.6（+6.9） | LLaVA-Video-7B・64 フレーム・UNI → HAS | p.6, Table 1 |
| MLVU M-D | 43.9 → 57.2（+13.3） | Qwen2.5-VL-7B・64 フレーム | p.6, Table 1 |
| VideoMME Med. | 66.4 → 70.0（+3.6） | InternVL3-8B・64 フレーム | p.6, Table 1 |
| LVB-3600 | 56.2（次点 AKS 54.3） | LLaVA-Video-7B・64 フレーム | p.6, Table 1 |
| VideoMME Long | 56.3（AKS 55.3） | InternVL3-8B・64 フレーム | p.6, Table 1 |
| VideoMME 平均 | 68.1（UNI 66.0 / TOP 65.3 / AKS 67.1） | InternVL3・64 フレーム | p.8, Table 2 |
| VideoMME 平均（16 フレーム） | 66.2（UNI 61.9 / AKS 65.8） | InternVL3・DPP のみ | p.8, Table 2 |
| MLVU 平均（16 フレーム） | 71.4（TOP 69.4 / UNI 65.8） | InternVL3 | p.8, Table 2 |
| DPP+GC の VideoMME Med. | 64.8 → 68.3 | InternVL3・Table 3 | p.8, Table 3 |
| GC 戦略 | UNI 62.2 / 68.1 / 75.8（LVB / VMME / MLVU） | InternVL3 | p.9, Table 4 |
| 事前サンプリング 2 FPS | 62.3 / 68.7 / 76.1 | 1 FPS は 62.2 / 68.1 / 75.8 | p.9, Table 5 |
| η 既定 | 0.03（最適域 0.03〜0.04） | 主実験 | p.6; p.9 |
| 候補プール | 1 FPS、DPP 候補は関連度上位 6K | K = フレーム予算 | p.6 |

## 未収録数値と理由

- 参考文献の巻号・ページ・年号・arXiv 番号、本文中の引用番号 [n]、章節番号、数式番号: 研究内容ではない。
- 著者の所属番号（上付き 1/2）: 研究内容ではない。
- 式 (1)〜(6) 中の添字・定数（ε など）: 数式として手法節に記述済みで、数値としては独立に意味がない。
- Figure 3 (a)-(d) の曲線値（η ごとの精度とバックボーン枚数）: グラフ内の数値で、OCR・本文に値が無く読み取っていない。傾向のみ記載。
- Figure 2（定性例）の曲線・フレーム画像: 数値なし。
- 「32 や 64 フレーム」「10× larger」など一般的な説明中の数値は本文で言及した範囲で収録済み。
- τ の値と付録（定性例の追加・τ の感度）: PDF が本文 12 ページ（参考文献含む）で付録を含まず確認できない。

## What it changes in the wiki

- [[wiki/concepts/determinantal-point-process]]: DPP を「動画フレーム選択（関連度 × 冗長性カーネル + 貪欲 MAP + 適応停止）」に使う応用例として追記する候補。
- VLM 周辺（[[wiki/concepts/vlm-architectures]]、[[wiki/entities/qwen2-5-vl]]）: Qwen2.5-VL / InternVL3 / LLaVA-Video の入力フレーム選択という推論側の改善が、学習なしで長尺動画ベンチ（MLVU M-D など）を数ポイント動かすという知見。モデルを大きくする以外の手段として位置づけられる。
- 評価面の注意: 同じモデルでもサンプリング法でスコアが大きく変わる（Qwen2.5-VL の MLVU M-D は UNI 43.9 → TOP 54.4）ため、動画ベンチの比較ではサンプリング条件を揃える必要がある。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/determinantal-point-process]]
- [[wiki/concepts/video-frame-inference-pipeline]]
- [[wiki/concepts/clip-image-search]]
- [[wiki/concepts/vlm-architectures]]
- [[wiki/entities/qwen2-5-vl]]
- [[wiki/entities/qwen3-vl]]

> Full text: [[raw/papers/HAS_Hierarchical_Adaptive_Frame_Sampling_for_Video_Understanding]]
