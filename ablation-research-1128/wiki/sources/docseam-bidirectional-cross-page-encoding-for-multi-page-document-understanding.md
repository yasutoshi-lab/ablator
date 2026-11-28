---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/DocSEAM_Bidirectional_Cross_Page_Encoding_for_Multi_Page_Document_Understanding.pdf
sidecar: raw/papers/DocSEAM_Bidirectional_Cross_Page_Encoding_for_Multi_Page_Document_Understanding.md
tags: [paper, vlm, document-understanding, multi-page, qwen3-5, ablation]
confidence: high
---

# DocSEAM: Bidirectional Cross-Page Encoding for Multi-Page Document Understanding

## Citation

- **タイトル**: DocSEAM: Bidirectional Cross-Page Encoding for Multi-Page Document Understanding
- **著者**: Hoang-Nhat Nguyen, Chen Change Loy（S-Lab, Nanyang Technological University / Synvo AI。Loy が corresponding author）
- **発表**: 2026-11 / arXiv プレプリント（PDF ヘッダは "Preprint"）
- **arXiv**: 2611.34420
- **URL**: https://arxiv.org/abs/2611.34420（プロジェクトページ: https://mossbee.github.io/projects/DocSEAM）
- **取得方式メモ**: OCR は GLM-OCR（レイアウトモード）で取得。PDF 原本と pdftotext の突き合わせで、Table 1（p.7）の「Proprietary」行が OCR で崩れていた箇所（GPT-4o 行に Gemini 3 Pro の値が重複して入り、見出し行が値行になっていた）を原本の値に補正した。要直読ページ p.2・p.25・p.26・p.27 は画像と pdftotext の両方で確認した（p.25 の Figure 9 の棒グラフ個別値は判読不能。Figure 10 の値は図中ラベルと本文で一致）。

## Summary

複数ページ文書を扱う VLM は各ページを独立にエンコードして連結するため、ページ境界でまたがる段落・表の続きが視覚トークンに反映されない。DocSEAM（Document Selective Enrichment via Anchored Masking）は、vision encoder と LLM の間に挿入する約 235M パラメータ（9B バックボーンの約 2.6%）（p.2）の軽量モジュールで、前ページ・当該ページ・次ページの 3 つ組に対し「中央アンカー型マスク付き self-attention」と「4 方向の salience gate」を適用し、中央ページのトークンだけを返す。視覚トークン数は変わらない（p.2, Figure 2 の説明は p.3）。教師あり cross-page ウォームアップ（Stage A）で DocSEAM だけを学習し、凍結したうえで LoRA による multi-page [[wiki/concepts/fine-tuning|fine-tuning]]（Stage B）を行う。Qwen3.5-9B 上で、5 つの multi-page 文書 VQA ベンチマークすべてで ≤10B のオープンウェイトモデル中最良となり（DUDE 63.0、MP-DocVQA 89.2、SlideVQA 87.1、MMLongBench-Doc 58.3、LongDocURL 62.9）（p.7, Table 1）、同一設定の SFT ベースラインに対して MMLongBench-Doc で +13.8、LongDocURL で +20.1（p.7）。再ページ分割（ページ境界の位置だけを変える）診断では、境界位置による性能低下（pagination penalty）を 0.8 / 0.7 ポイントまで縮めた（p.9, Table 3）。

## Key claims

### 何が新しいか（核心）

- **pagination sensitivity の指摘と診断**: 同じ文書を 2 倍のページ数に再分割し、境界を表・段落の途中に置くと page-wise VLM の精度が一貫して落ちる（p.1–2, Figure 1）。意味内容は同じなのに落ちることから、独立に形成された視覚表現が cross-page 推論を難しくしている可能性があると論じる（p.1）。
- **post-encoder の局所 cross-page モジュール**: 既存の multi-page 手法（検索拡張: VisRAG / SV-RAG / VDocRAG、agentic: MACT、end-to-end: GRAM / DocSeeker / mPLUG-DocOwl2 / URaG / Leopard）は、ページごとの視覚表現そのものは変えない。DocSEAM は LLM・retriever・agent に渡る前のページ表現を、全トークンに対して（dense）かつ隣接ページの方向を区別して（directional）修正する点が差分（p.2–3）。
- **ストリーミング/多画像 VLM との差**: 最も近い先行は SVE（Stateful Visual Encoders）で、ViT スタック内部に因果的な cross-image 相互作用を入れる。DocSEAM は vision encoder を変更せず、LLM が受け取るトークン格子の後段で動き、文書は推論時に全ページが観測できるため双方向の 3 ページ近傍を使う。gate は余白・ヘッダ・ページ番号を抑制する文書特化の設計（p.3）。SVE との実測比較は付録 N（p.27–28, Table 15）。
- **2 段学習**: Stage A で DocSEAM のみを cross-page の教師ありタスクでウォームアップし、Stage B で凍結して下流を LoRA 学習する（p.5–6）。自己教師あり boundary reconstruction は gate collapse を起こすため不採用（p.6, p.20–21）。
- **物差しの注意**: 比較対象のベースラインは「同じ Qwen3.5-9B・同じ LoRA 設定で Stage A + Stage B データを 1 段 SFT」した stateless モデル。Stage A データを足しても変化がほぼ無いことを示し、ベースラインに有利な設定だと論文は述べる（p.6）。

### 手法

**記号**: 文書は P 枚のページ画像 I_1..I_P。vision encoder が各ページを Z_p ∈ R^(N_p×d) に変換する。N_p は native-resolution 前処理でページごとに異なりうる（式 1, p.4）。DocSEAM は E_p = DocSEAM(Z_{p-1}, Z_p, Z_{p+1}) ∈ R^(N_p×d) を返し、LLM には [E_1; …; E_P] が渡る。トークン数はベースラインと同一で、vision tower は未変更。差が単一の挿入箇所だけになるので DocSEAM あり/なしの比較がきれいになる（式 2, p.4）。

**3 つ組（3.1）**: X_p = [Z_{p-1}; Z_p; Z_{p+1}]（式 3, p.4）。文書の先頭・末尾は self-fallback（Z_0 = Z_1、Z_{P+1} = Z_P）で形状を揃え、学習可能な null-page [[wiki/concepts/embedding|embedding]] は導入しない（p.4）。各層は式 4 の Attn(Q,K,V) = [[wiki/concepts/softmax|softmax]](QK^T/√d_h + M + B)V を計算する。M は中央アンカー型マスク、B は方向性 salience バイアス（p.4）。

**中央アンカー型 attention（3.2）**: ページ群を PREV / CURR / NEXT とし、許可される flow は PREV → {PREV, CURR}、CURR → {PREV, CURR, NEXT}、NEXT → {CURR, NEXT}（式 5, p.4）。PREV と NEXT は 2 つのページ遷移を隔てているので直接やり取りさせず、中央ページ経由に限る。L 層を積めば、中央ページは前の層で隣と相互作用した状態を取り込める（p.4）。1 層の構成は layer norm、fused QKV 射影、加法マスク付き scaled dot-product attention、出力射影、FFN 残差ブロック。出力射影と FFN の 2 番目の射影はゼロ初期化で、初期状態では残差分岐が 0 になり E_p = Z_p の厳密な恒等写像になる。学習は事前学習済みモデルの元の挙動から始まり、cross-page の寄与は残差として学ばれる（p.4–5）。

**方向性 salience gate（3.3）**: ヘッダ・フッタ・ページ番号・空白はページ端にあっても続きの根拠にならない。各トークン i について、小さな独立 MLP で 4 つのスカラー logit を出す（式 6, p.5）。s→ / s← は次ページ／前ページへ「送る」、r← / r→ は前ページ／次ページから「受け取る」。送信 logit は 2 層 MLP で、layer norm 後の視覚トークン表現と、content frontier（コンテンツの端）までの距離を表す 18 次元の sinusoidal 位置埋め込み φ_i ∈ R^18 を入力とする（式 7, p.5）。受信 logit も独立の MLP で同様に計算する。位置特徴は生のページ端でなく content frontier を基準にするので、余白の違いに影響されにくい（p.5）。gate は softmax 前の加法 log バイアスとして入る。現在ページのクエリ q が前ページのキー k を読むとき B_qk = log σ(r_q^←) + log σ(s_k^→)（式 8）、次ページのキーを読むとき B_qk = log σ(r_q^→) + log σ(s_k^←)（式 9）。隣接ページが中央ページのキーを読む場合も同じ方向規約で、同一ページ内は B_qk = 0（p.5）。exp(B_qk) = σ(r_q)σ(s_k) と因数分解される（式 10）ので、受信側の需要と送信側の有用性がともに高いときだけ cross-page 通信が強くなる（dual-agreement 性）。どちらかが 0 に近ければ B_qk → −∞ となり、QK の類似度に関わらず attention 重みが抑えられる（p.5）。

**content-frontier 位置エンコーディング（付録 B, p.14）**: φ_i はトップ／ボトムの content frontier（インクを含む最初／最後の行）までの距離を、ページ高の割合 α = 0.20 で頭打ちにし、4 周波数の sinusoidal 展開 ψ(d) = [d, sin(πd), cos(πd), …, sin(8πd), cos(8πd)] ∈ R^9 に写す。φ_i = [ψ(d_top(r_i)); ψ(d_bot(r_i))]（式 12）。物理ページ端の白余白は意味が無いので、検出したインク frontier を基準にして余白に不変な幾何的事前分布を与える（p.14）。

**学習（3.4）**:

- **Stage A（cross-page boundary alignment）**: vision tower と LLM を凍結し DocSEAM のみ学習。MP-DocStruct1M（mPLUG-DocOwl2 由来）から、cross-page 証拠を要するタスクと、単一ページ読解を保つ single-page 対照を組み合わせる。損失は L_A = L_CE + λ_gate · L_gate（式 11）、L_gate = L_frontier + λ_margin · L_margin + L_budget。frontier 項は方向性の send/receive gate を対応するインク境界に揃え（重み付き binary cross-entropy）、margin 項は空白上の活性を抑え、L_budget = max(0, ḡ − ρ)^2 は平均 gate 活性が ρ = 0.20 を超えるのを罰する（p.5–6, 式 13 は p.14）。
- **Stage B（multi-page document fine-tuning）**: DocSEAM を凍結し、残りを LoRA で multi-page 文書理解タスクの混合で学習する。凍結により Stage A で得た cross-page の事前分布が保たれ、下流モデルは強化されたトークンに適応する。ベースラインは同じデータプールと LoRA 設定で Stage A・B データを 1 段 SFT に統合する（p.6）。
- **推論**: 各ページは vision tower で 1 回だけ符号化。DocSEAM は 3 つ組をスライディングウィンドウ 1 パスで処理し、LLM から見た視覚系列長は増えない。強化トークンは文書ページのみに依存するので、同じ文書への複数質問で再利用できる。追加コストは post-merger トークン上の 2 層 [[wiki/concepts/transformer|transformer]] で、典型的な 20 ページ文書で総 forward FLOPs の 7% 未満（p.6）。付録では、20 ページ文書・Qwen3.5-9B で wall-clock レイテンシが約 8% 増と記す。支配的コストは LLM の自己回帰デコードのまま（p.18）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| バックボーン（主） | Qwen3.5-9B（NaViT 系 vision tower、2×2 pixel-shuffle merger の native-resolution VLM） | (p.6) |
| 汎用性検証 | Qwen3.5-4B、Gemma3-4B、Qwen2.5-VL-7B | (p.6) |
| DocSEAM 規模 | L = 2 層、約 235M パラメータ（9B の約 2.6%） | (p.2, p.6) |
| Stage A データ | MP-DocStruct1M 由来 74k 例：consecutive parsing 50k、consecutive lookup 12k、single-page parsing control 6k、single-page lookup control 6k（合計 50+12+6+6=74） | (p.14) |
| Stage A ハイパラ | L=2、AdamW、lr 1e-4、cosine decay、batch 64（8 GPU × grad accumulation 8）、500 ステップ。DocSEAM のみ学習 | (p.14) |
| Stage B データ | MP-DocVQA、DUDE、SlideVQA、および mPLUG-DocOwl2 の MP-Docreason51K（multi-page 推論データ） | (p.14) |
| Stage B ハイパラ | LoRA rank 16（LM の全 linear 層）、visual patch merger も学習、vision tower は凍結、AdamW、lr 2e-5、cosine、batch 64、2 epoch | (p.14) |
| 評価ベンチマーク | DUDE・MP-DocVQA（ANLS）、SlideVQA・MMLongBench-Doc・LongDocURL（accuracy）。parsing は MPDocBench-Parse | (p.6) |
| 比較（proprietary） | GPT-4o、Gemini 3 Pro | (p.6) |
| 比較（open-weight） | M3DocRAG、DocOwl2、Vis-RAG、SV-RAG、VDocRAG、Docopilot、InternVL3、DocSeeker、URaG、[[wiki/entities/qwen3-5|Qwen3.5]] zero-shot、Qwen3.5 + SFT | (p.6) |
| 計算資源 | Stage A は 8 GPU 構成の記載のみ。GPU 種別・学習時間・Stage B の GPU 台数・総トークン数は論文に記載がない（確認できなかった） | (p.14) |

ベンチマーク詳細（付録 C, p.14–15）: DUDE は多業種・多ドメインの multi-page 文書で、layout 辿りや多段推論の質問を含む（ANLS）。MP-DocVQA は 1 問に最大 20 ページの文書を付与する（ANLS）。SlideVQA はスライド文書で、根拠スライドの特定と回答が必要（exact-match accuracy）。MMLongBench-Doc は長い PDF で、テキスト・表・図・画像・レイアウトが根拠になり、単一ページ・cross-page・回答不能質問を含む（accuracy）。LongDocURL は理解・数値推論・要素間 locating のタスク群（accuracy）。MPDocBench-Parse は文書レベル end-to-end パース（テキスト・表・数式認識、途切れたテキスト／表の結合、図抽出、読み順、見出し階層）の benchmark で、本論文は page-boundary 推論に直結する truncated text merging と truncated table merging の 2 指標に絞る（p.15）。

### 主結果

**Table 1: Multi-page document VQA の主結果**（DUDE・MP-DocVQA は ANLS、他は accuracy。† は proprietary。open-weight ブロックは ≤10B。原文では open-weight の最良値を太字とし、DocSEAM + Qwen3.5 9B 行が太字）。PDF 原本（画像）と pdftotext で照合済み。OCR では GPT-4o 行の位置に「Proprietary」の見出しが値行として入り、Gemini 3 Pro の値が GPT-4o 行と重複していたため、原本の値に補正した（p.7, Table 1）。

| Method | Venue | Size | DUDE | MP-DocVQA | SlideVQA | MMLongBench | LongDocURL |
|---|---|---|---|---|---|---|---|
| **Proprietary** | | | | | | | |
| GPT-4o† | – | – | 54.1 | 67.4 | – | 42.8 | 64.5 |
| Gemini 3 Pro† | – | – | 70.1 | – | – | 59.5 | 72.0 |
| **Open-weight (≤10B)** | | | | | | | |
| M3DocRAG | arXiv'24 | 9B | – | 84.4 | 55.7 | 21.0 | 35.1 |
| DocOwl2 | ACL'25 | 8B | 46.8 | 69.4 | – | 13.4 | 5.3 |
| Vis-RAG | ICLR'25 | 4B | – | 70.9 | 50.7 | 18.8 | 41.9 |
| SV-RAG | ICLR'25 | 4B | 45.0 | 71.0 | 23.0 | – | – |
| VDocRAG | CVPR'25 | 8B | 44.0 | 62.6 | 42.0 | 18.4 | 39.8 |
| Docopilot | CVPR'25 | 8B | – | 81.3 | – | 28.8 | – |
| InternVL3 | arXiv'25 | 8B | 47.4 | 80.8 | 38.7 | 24.1 | 54.4 |
| DocSeeker | CVPR'26 | 7B | 57.4 | 86.2 | 77.1 | 40.1 | 51.7 |
| URaG | AAAI'26 | 7B | 57.6 | 88.2 | 72.1 | 33.8 | 52.2 |
| Qwen3.5 | – | 9B | 46.8 | 84.2 | 76.6 | 57.1 | 54.5 |
| Qwen3.5 + SFT | – | 9B | 54.1 | 87.5 | 85.1 | 44.5 | 42.8 |
| DocSEAM + Qwen2.5 VL | – | 7B | 58.0 | 88.3 | 80.0 | 39.5 | 53.3 |
| DocSEAM + Qwen3.5 | – | 4B | 57.5 | 86.3 | 79.6 | 38.2 | 53.3 |
| **DocSEAM + Qwen3.5** | – | 9B | **63.0** | **89.2** | **87.1** | **58.3** | **62.9** |

（p.7, Table 1）

本文の記述: DocSEAM + Qwen3.5-9B は DUDE 63.0（URaG 比 +5.4）、MP-DocVQA 89.2（URaG 比 +1.0）、SlideVQA 87.1（DocSeeker 比 +10.0）、MMLongBench-Doc 58.3（Qwen3.5 zero-shot とすべての他 open-weight を上回る）、LongDocURL 62.9（URaG 比 +10.7）（p.6）。差分は再計算で一致（63.0−57.6=5.4、89.2−88.2=1.0、87.1−77.1=10.0、62.9−52.2=10.7）。マッチした SFT ベースライン比では DUDE +8.9、MP-DocVQA +1.7、SlideVQA +2.0、MMLongBench-Doc +13.8、LongDocURL +20.1（p.7）。

proprietary との比較は表から読める範囲で、Gemini 3 Pro は DUDE 70.1・MMLongBench 59.5・LongDocURL 72.0 で DocSEAM（63.0 / 58.3 / 62.9）を上回る。GPT-4o の LongDocURL 64.5 も DocSEAM の 62.9 より高い（p.7, Table 1）。SOTA の主張は「≤10B の open-weight」に限られる。

標準的な SFT が zero-shot を悪化させる点も論文は強調する。短い抽出型の回答データでの SFT は MMLongBench-Doc を 57.1 → 44.5、LongDocURL を 54.5 → 42.8 に下げる。論文は、短い抽出型回答への微調整が多段推論から離れる方向に偏らせるためと推測する。DocSEAM はこの劣化を戻すだけでなく両 benchmark で zero-shot を上回る（58.3、62.9）（p.7）。

バックボーン非依存性: Qwen2.5-VL-7B（DocSeeker・URaG と同じバックボーン）では DUDE 58.0、MP-DocVQA 88.3 で、両公開手法を上回る。Qwen3.5-4B 版も DUDE 57.5、MP-DocVQA 86.3 で、DocSeeker（57.4、86.2）・URaG（57.6、88.2）と同等（バックボーンパラメータは約半分）（p.7）。ただし [[wiki/entities/qwen2-5-vl|Qwen2.5-VL]] 版の MMLongBench は 39.5 で DocSeeker の 40.1 を下回り、4B 版の MMLongBench は 38.2 と、Qwen3.5-4B zero-shot の 51.9 を下回る（p.7, Table 1 と p.18, Table 10）。

**Table 9: バックボーン別の改善（LongDocURL / MMLongBench-Doc、accuracy）**（p.18, Table 9）

| Backbone | LongDocURL Base | Base+SFT | +DocSEAM | MMLongBench Base | Base+SFT | +DocSEAM |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 37.8 | 42.7 | 53.3 | 25.4 | 28.8 | 39.5 |
| Qwen3.5-9B | 54.5 | 42.8 | 62.9 | 57.1 | 44.5 | 58.3 |
| Gemma3-4B | 34.7 | 39.5 | 42.6 | 20.1 | 25.2 | 33.6 |

**Table 10: 小さいバックボーンの zero-shot / SFT / DocSEAM（DUDE・MP-DocVQA は ANLS、他は accuracy）**（p.18, Table 10）

| Backbone | Variant | DUDE | MP-DocVQA | SlideVQA | MMLongBench-Doc | LongDocURL |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | Zero-shot | 43.6 | 79.2 | 67.3 | 51.9 | 51.4 |
| Qwen3.5-4B | SFT | 51.1 | 83.6 | 81.2 | 37.9 | 38.8 |
| Qwen3.5-4B | +DocSEAM | 57.5 | 86.3 | 79.6 | 38.2 | 53.3 |
| Qwen2.5-VL-7B | Zero-shot | 35.2 | 70.1 | 59.8 | 25.4 | 37.8 |
| Qwen2.5-VL-7B | SFT | 56.0 | 82.9 | 67.4 | 28.8 | 42.7 |
| Qwen2.5-VL-7B | +DocSEAM | 58.0 | 88.3 | 80.0 | 39.5 | 53.3 |

付録 F の記述: DocSEAM は Qwen2.5-VL-7B で SFT を 5 benchmark すべて、Qwen3.5-4B で 5 つ中 4 つで上回る。4B では SlideVQA が 81.2 → 79.6 に下がり、MMLongBench-Doc は SFT 比でわずかな改善（37.9 → 38.2）にとどまり zero-shot（51.9）を下回る。LongDocURL は SFT・zero-shot の両方を上回る（53.3 に対し 38.8・51.4）。利得はバックボーンとタスクで異なる。評価したのは 4B・7B・9B で、より大きなバックボーンは未評価（p.17）。

**Table 2: cross-page span localization 診断（exact-match accuracy %）**。MPDocBench-Parse から 1,500 サンプル（3 タスク各 500）を構成した（p.8, Table 2）。cross-page lookup は境界をまたぐスパンの両ページを特定する必要がある。

| Model | Cross-page lookup | Single-page lookup | Existence check |
|---|---|---|---|
| Qwen3.5 (zero-shot) | 50.2 | 86.0 | 91.8 |
| Qwen3.5 + SFT (baseline) | 65.0 | 70.0 | 95.6 |
| Qwen3.5 + DocSEAM (ours) | 85.8 | 94.2 | 94.0 |

（p.8, Table 2。原本画像・pdftotext で確認）

本文: cross-page lookup は SFT 比 +20.8（85.8 − 65.0）。SFT の single-page lookup は zero-shot の 86.0 から 70.0 に落ち（論文は分布への過学習と推測）、DocSEAM は 94.2 に回復・超過する。cross-page 連結を要しない existence check は DocSEAM（94.0）が SFT（95.6）よりわずかに低い（p.8）。

**Table 6: MPDocBench-Parse の cross-page parsing**（T-Text は NED、小さいほど良い。T-Table は TEDS、大きいほど良い。* は明示的なルールベース結合ヒューリスティクスを使うパイプライン）（p.16, Table 6）

| Model | Overall↑ | T-Text↓ | T-Table↑ |
|---|---|---|---|
| **End-to-end specialized** | | | |
| FireRed-OCR | 69.3 | 0.178 | 62.6 |
| DeepSeek-OCR2 | 75.6 | 0.284 | 63.0 |
| dots.ocr | 74.2 | 0.303 | 60.7 |
| **General VLMs** | | | |
| Gemini 3.1 Pro | 71.8 | 0.232 | 61.3 |
| Qwen3-VL-235B | 74.0 | 0.187 | 61.3 |
| InternVL3.5-38B | 57.0 | 0.515 | 51.7 |
| **Pipeline-based\*** | | | |
| PaddleOCR-VL-1.5* | 80.8 | 0.147 | 83.1 |
| MinerU2.5* | 76.7 | 0.328 | 88.1 |
| **Ours** | | | |
| Qwen3.5 + SFT (base.) | 55.2 | 0.341 | 55.8 |
| Qwen3.5 + DocSEAM | 65.6 | 0.172 | 62.9 |

本文（付録 E, p.15–16）: truncated text merging で NED が 0.341 → 0.172 に下がり、すべての end-to-end VLM を上回り、最良のパイプライン型（PaddleOCR-VL-1.5 の 0.147、ルールベース結合を使用）に迫る。truncated table merging は TEDS が 55.8 → 62.9（+7.1）。パイプライン型は手設計ルールで表を検出・接合するため T-Table が高く、DocSEAM はベースラインを上回るが、パイプライン型との差は大きい。論文は、QA を改善した同じモジュールがパースも改善するので、タスク固有の最適化でなく cross-page 表現の一般的性質を学習していると解釈する。

### Ablation・分析

**Table 3: 再ページ分割に対する頑健性（accuracy %）**。MMLongBench-Doc と LongDocURL の全ページを中央付近で上下 2 枚の半ページに分割する。structure-preserving（段落・表の間の空白で切る）と structure-breaking（段落や表の内部で切る）の 2 モードで、ページ数とピクセル内容は同一、境界位置だけが異なる。Δ_orig = S_orig − S_break（元からの総低下）、Δ_pag = S_pres − S_break（境界位置への感度のみ）（p.9, Table 3）。

| Metric | Model | MMLongBench-Doc | LongDocURL |
|---|---|---|---|
| Original (S_orig) | Zero-shot baseline | 57.1 | 54.5 |
| Original (S_orig) | SFT baseline | 44.5 | 42.8 |
| Original (S_orig) | +DocSEAM | 58.3 | 62.9 |
| Preserved (S_pres) | Zero-shot baseline | 53.8 | 50.7 |
| Preserved (S_pres) | SFT baseline | 42.1 | 41.5 |
| Preserved (S_pres) | +DocSEAM | 57.6 | 61.8 |
| Broken (S_break) | Zero-shot baseline | 52.5 | 48.4 |
| Broken (S_break) | SFT baseline | 40.9 | 39.9 |
| Broken (S_break) | +DocSEAM | 56.8 | 61.1 |
| Degradation (Δ_orig) | Zero-shot baseline | 4.6 | 6.1 |
| Degradation (Δ_orig) | SFT baseline | 3.6 | 2.9 |
| Degradation (Δ_orig) | +DocSEAM | 1.5 | 1.8 |
| Penalty (Δ_pag) | Zero-shot baseline | 1.3 | 2.3 |
| Penalty (Δ_pag) | SFT baseline | 1.2 | 1.6 |
| Penalty (Δ_pag) | +DocSEAM | 0.8 | 0.7 |

（p.9, Table 3。Δ 列は再計算して一致: 57.1−52.5=4.6、54.5−48.4=6.1、44.5−40.9=3.6、42.8−39.9=2.9、58.3−56.8=1.5、62.9−61.1=1.8、53.8−52.5=1.3、50.7−48.4=2.3、42.1−40.9=1.2、41.5−39.9=1.6、57.6−56.8=0.8、61.8−61.1=0.7）

本文（p.9–10）: SFT ベースラインの総低下は MMLongBench-Doc 3.6・LongDocURL 2.9、pagination penalty は 1.2・1.6。DocSEAM は総低下を 1.5・1.8 に、penalty を 0.8・0.7 に縮める。structure-breaking 条件でも DocSEAM は両 benchmark で元の SFT スコアを上回り、LongDocURL では元の zero-shot（61.1 対 54.5）も上回る。MMLongBench-Doc では zero-shot をわずかに下回る（56.8 対 57.1）。論文は「テストした再ページ分割プロトコルの下で頑健性が改善した」という限定付きの表現にとどめている（p.10）。なお zero-shot ベースラインの penalty（1.3・2.3）と DocSEAM の差は小さく、LongDocURL の zero-shot は総低下が 6.1 と最大（p.9）。

再ページ分割プロトコル（付録 G, p.19）: MMLongBench-Doc の全テストセット 1,082 サンプルと LongDocURL の 2,325 サンプルを除外なしで使う。Algorithm 1: ページ画像 I（高さ H）について行ごとのインク密度 ρ(y) とコンテンツ bounding box を計算する。PRESERVE モードではページ中央 70% 内で、空白帯（ρ < 0.004 の連続行、高さ ≥ 8 px）をすべて探し、H/2 に最も近い最広の帯の中点 y* で切る。BREAK モードでは水平の表罫線（長い暗い連続、3 本以上のクラスタ）を検出し、表があれば H/2 に最も近い内部の行罫線で切る。表が無ければ同一段落の連続テキスト行（行間 ≤ 1.8 × 中央値、水平方向の重なり ≥ 45%）を探し、H/2 に最も近い対の間で切る。I_top ← I[0:y*]、I_bottom ← I[y*:H]。どちらのモードも N 枚から正確に 2N 枚の半ページを作り、総ピクセル内容・NaViT 解像度・トークン配分を保つ。質問と回答は不変で、変わるのは人工境界の縦位置だけ。Δ_orig はページ数増加の効果も含む（p.19）。

**Table 14: 再ページ分割データ拡張を SFT に加えた対照**（accuracy %。Orig./Pres./Break は元・structure-preserving・structure-breaking の入力）。SFT ベースラインの Stage B データに、structure-preserving と structure-breaking を等比率で混ぜた再ページ分割済み学習文書を追加した（p.27, Table 14）。

| Model | MMLongBench-Doc Orig. | Pres. | Break | LongDocURL Orig. | Pres. | Break |
|---|---|---|---|---|---|---|
| SFT | 44.5 | 42.1 | 40.9 | 42.8 | 41.5 | 39.9 |
| SFT + re-pagination augmentation | 44.4 | 41.9 | 40.7 | 43.5 | 42.1 | 40.3 |
| DocSEAM | 58.3 | 57.6 | 56.8 | 62.9 | 61.8 | 61.1 |

（p.27, Table 14。画像・pdftotext で確認）本文（付録 M, p.27）: 拡張は MMLongBench-Doc にほぼ影響せず、LongDocURL で小さな利得（原 +0.7、preserved +0.6、broken +0.4）。pagination penalty は MMLongBench-Doc で 1.2 のまま、LongDocURL では 1.6 → 1.8 に変わる。この構成は境界位置への感度を下げなかった。DocSEAM は拡張ベースラインを原入力で 13.9 / 19.4 ポイント、broken 入力で 16.1 / 20.8 ポイント上回る（いずれも再計算で一致）。

**Table 4（本文）と Table 7（付録の完全版）: アブレーション（MMLongBench-Doc / LongDocURL、accuracy %）**。† のベースライン SFT は Stage A+B データで学習（p.9, Table 4。p.16, Table 7）。Table 4 は Table 7 の部分集合なので、Table 7 の行に統合し、Table 4 のみにある行（Stage B only）を付記する。

| グループ | Variant | MMLongBench-Doc | LongDocURL |
|---|---|---|---|
| ベースライン | Qwen3.5 + SFT (Stage B only)（Table 4 のみ） | 44.3 | 42.6 |
| ベースライン | Qwen3.5 + SFT†（Stage A+B data）= SFT (no DocSEAM) | 44.5 | 42.8 |
| Capacity controls | + Self-as-neighbor | 45.1 | 43.5 |
| Capacity controls | + Dup. vision-enc. layers | 45.8 | 44.1 |
| Capacity controls | + Single-page transformer | 46.2 | 44.5 |
| Module design | + Causal (prev-only) triplet | 53.1 | 55.8 |
| Module design | + Full 3-page attn., no gates | 55.2 | 57.8 |
| Module design | + Anchored mask, no gates | 55.9 | 58.7 |
| Module design | + Full 3-page attn. + 4 dir. gates | 56.8 | 60.5 |
| Module design | + Anchored mask + shared gate（Table 7 のみ） | 57.1 | 60.2 |
| Module design | + Anchored mask + 4 dir. gates (ours) | 58.3 | 62.9 |
| Number of DocSEAM layers（Table 7 のみ） | 1 layer | 54.1 | 60.8 |
| Number of DocSEAM layers（Table 7 のみ） | 2 layers (ours) | 58.3 | 62.9 |
| Number of DocSEAM layers（Table 7 のみ） | 4 layers | 55.1 | 61.7 |
| Training strategy | Baseline two-stage (no DocSEAM) | 42.1 | 40.3 |
| Training strategy | No Stage A (direct Stage B) | 52.7 | 56.1 |
| Training strategy | Stage A: downstream mix + aux. (Table 7: downstream mixture, CE+aux.) | 53.9 | 57.6 |
| Training strategy | Stage A: boundary reconstruction（Table 7 のみ） | 47.3 | 48.9 |
| Training strategy | Stage A: boundary data, CE only | 55.8 | 59.5 |
| Training strategy | Stage A: boundary data + aux. (ours) | 58.3 | 62.9 |

（p.9, Table 4。p.16, Table 7。OCR で Table 4・7 のラベルのスペースが欠落していた箇所はスペースを補って転記）

分析（p.10, p.17）:

- **Capacity controls**: いずれも DocSEAM の約 235M パラメータ予算に合わせ、cross-page 情報を持たない。Self-as-neighbor は同一アーキテクチャ・FLOPs で、隣ページの代わりに中央ページのコピーを入力する（MMLongBench で +0.6）。Duplicated vision-encoder layers は ページ単位の視覚エンコーダを同じ深さまで延ばす。Single-page transformer は各ページのトークン上に独立した transformer 層を足す。どれもベースライン比 +1.7 を超えず、同程度のパラメータ増では説明できない「実際の cross-page 文脈」の寄与を支持する（p.17）。
- **双方向 vs 因果**: 前ページのみの窓に制限すると MMLongBench で 5.2 ポイント失う（58.3 − 53.1）。文書は両隣を見る利点がある（p.10, p.17）。
- **マスク**: 中央アンカー型マスクは、gate をそろえた条件で full 3-page attention を一貫して上回る（4 gate 付きで 58.3 対 56.8、gate なしで 55.9 対 55.2）。prev ↔ next の直接相互作用を遮断する設計の根拠（p.17）。
- **gate**: 4 方向 gate は shared gate を MMLongBench で 1.2、LongDocURL で 2.7 上回る（58.3 対 57.1、62.9 対 60.2）（p.17）。
- **深さ**: 1 層でもベースライン比 +9.6（MMLongBench）。2 層が最良で、4 層はわずかに悪化する。論文は、ページ固有の特徴の over-smoothing を推測する（p.17）。
- **データ帰属**: SFT ベースラインを Stage A+B の統合データで学習しても、Stage B のみの SFT と比べてほぼ変化なし（44.5 対 44.3）。cross-page parsing データを標準 SFT に足すだけでは DocSEAM の利得は再現できないことを示唆する（p.10）。
- **学習戦略**: DocSEAM を持たないベースラインに 2 段スケジュールを適用すると性能が下がる（MMLongBench で 42.1 対 44.5。LongDocURL は 40.3 対 42.8）（p.10, p.17）。Stage A を下流データ混合で学習する対照（DocSEAM のみ学習。ステップ数・バッチサイズ・CE+補助損失とその重み・Stage B は本手法と同一）は 53.9 / 57.6 で、Stage A 無し（52.7 / 56.1）より +1.2 / +1.5。boundary 専用の Stage A は 58.3 / 62.9 で、同じ適応予算・目的関数のもとでさらに +4.4 / +5.3。boundary カリキュラムが単なる適応段階以上の価値を持つ根拠とする（p.10, p.17）。boundary データでの CE のみ Stage A は 55.8 / 59.5 で、補助 gate 損失を足すとさらに +2.5 / +3.4（p.17）。自己教師あり boundary reconstruction は 47.3 / 48.9 と悪い。Section 3.4 の same-page shortcut で説明される（p.17）。

**Table 8: データ帰属対照の学習構成**（下流混合対照と本手法は Stage A のステップ数・バッチサイズ・CE と補助 gate 損失・Stage B 手順が同一）（p.17, Table 8）。OCR では見出しが日本語（StageA数据 等）に化けていたので原本（pdftotext）で補正した。

| Variant | Stage A data | Stage B data | Trainable in Stage A |
|---|---|---|---|
| SFT baseline (B only) | ✗ | ✓ | - |
| SFT baseline (A+B)† | combined, single stage（Stage A・B 結合・1 段） | | LoRA |
| Baseline two-stage | ✓ | ✓ | LoRA (no DocSEAM) |
| DocSEAM (mixture control) | Downstream mixture | ✓ | DocSEAM only |
| DocSEAM (ours) | Boundary data | ✓ | DocSEAM only |

**Table 11: 境界処理の比較（%）**（p.19, Table 11）

| Boundary handling | MMLongBench-Doc | LongDocURL |
|---|---|---|
| Self-fallback (ours) | 58.3 | 62.9 |
| Blank white page (inference only) | 58.1 | 62.7 |
| Learned null-page embedding (retrained) | 57.9 | 62.4 |

付録 F.1（p.18）: blank-white-page は self-fallback で学習した checkpoint に対し推論時のみ欠損隣接ページを白紙に置換する。learned-null は Stage A・B を通して学習する。推論時のみの置換は既存 checkpoint の感度を測るもので、同条件で学習した戦略の比較ではない。全 variant が 0.9 ポイント以内（表の差は MMLongBench で最大 0.4、LongDocURL で最大 0.5）。追加パラメータが不要なので self-fallback を採用する。SVE も first-image の self-fallback を使い、learned null embedding と比較している。

**Table 12: gate 位置入力のアブレーション**（最終列は content token の平均 gate 活性と margin token のそれの比。付録 H のインクマスクプロトコルによる）（p.19, Table 12）

| Gate input | MMLongBench-Doc | LongDocURL | Content/margin ratio |
|---|---|---|---|
| Visual token only, no positional feature | 56.9 | 60.6 | 1.1× |
| Absolute-row sinusoidal encoding | 57.4 | 61.5 | 1.2× |
| Content-frontier encoding (ours) | 58.3 | 62.9 | 1.4× |

本文（付録 F.2, p.18）: content-frontier 符号化は絶対行 sinusoidal 符号化より 0.9 / 1.4 ポイント改善する。他のアーキテクチャ・データ・目的・スケジュールは同一。content-to-margin 活性比は 1.4×（絶対行は 1.2×、位置特徴なしは 1.1×）。

**Table 5: LongDocURL の evidence topology 別分析**（Δ_Base は DocSEAM − zero-shot、Δ_SFT は DocSEAM − Baseline SFT）。LongDocURL の evidence_pages アノテーションで層別化（p.15, Table 5）。

| Evidence topology | Zero-shot | SFT | DocSEAM | Δ_Base | Δ_SFT |
|---|---|---|---|---|---|
| Single page | 57.5 | 47.5 | 63.0 | +5.5 | +15.5 |
| Adjacent two pages | 58.0 | 47.0 | 69.5 | +11.5 | +22.5 |
| Multiple (≥3, ∃ adj.) | 48.8 | 38.4 | 60.1 | +11.3 | +21.7 |
| Non-adjacent only | 48.8 | 40.0 | 54.7 | +5.9 | +14.7 |
| Overall | 54.5 | 42.8 | 62.9 | +8.4 | +20.1 |

本文（付録 D, p.15）: 最大の利得は隣接 2 ページ質問（zero-shot 比 +11.5、SFT 比 +22.5）で、3 ページ以上かつ隣接ペアを含む質問も大きい（+11.3、+21.7）。単一ページは中程度（+5.5、+15.5）、非隣接のみは控えめ（+5.9、+14.7）で、局所窓が遠い証拠に与える直接の利益は小さいことと整合する。標準 SFT は全 evidence topology で zero-shot より悪化（全体で 54.5 → 42.8）し、DocSEAM はすべてのカテゴリで劣化を戻す。論文は「この層別化だけでは改善の因果的な仕組みは確定できない」と明記している。

**Table 15: SVE との比較（Qwen3.5-9B、accuracy %）**。公開 SVE 実装を Qwen3.5-9B に適応し、単段ファインチューニングで Stage A+B 統合データを学習した。SVE は vision-encoder の各ブロックの前に Cross+FFN を挿入し、入力射影をクローン、出力射影をゼロ初期化、先行特徴に stop-gradient、先頭ページは self-fallback（p.27–28, Table 15）。

| Method | MMLongBench-Doc | LongDocURL Overall | Adjacent two-page | Non-adjacent only |
|---|---|---|---|---|
| Zero-shot baseline | 57.1 | 54.5 | 58.0 | 48.8 |
| SFT baseline | 44.5 | 42.8 | 47.0 | 40.0 |
| SVE (in-encoder, causal) | 45.2 | 43.4 | 47.6 | 38.7 |
| Post-encoder, bidirectional, no mask or gates | 55.2 | 57.8 | 64.1 | 50.3 |
| DocSEAM | 58.3 | 62.9 | 69.5 | 54.7 |

本文（付録 N, p.28）: SVE の SFT 比の利得は小さい（+0.7 / +0.6）のに対し、DocSEAM は +13.8 / +20.1。SVE は各層で直前のページしか直接見ないが、前方のページの情報は encoder 層を通じて伝播しうる。それでも non-adjacent-only の部分集合では DocSEAM 54.7%、SVE 38.7%、SFT 40.0% で、長距離伝播の可能性は優位に結びつかない。DocSEAM は局所表現を強化し、遠い根拠ページの統合は LLM に任せる設計。SVE の元の評価は視覚比較・変化検出が中心だが、文書 QA は精密な読解と cross-page の連結を要する。Figure 13 の例では SVE の source attention は散漫で、投影後の更新ノルムが空白余白でも大きい。boundary 続き根拠への特化が限られることを示唆し、集計での小さな利得と整合する（p.28）。

**cross-page 表現の分析（4.2, p.7–9）**:

- **Attention trace（Figure 3, 8 頁）**: cross-page span localization プロンプトで LLM の層別 attention を可視化。DocSEAM は Layer 7 で境界をまたぐ正解根拠に attention が集中する。ベースラインは Layer 11 で同程度のパターンになる（p.7–8）。付録 J（Figure 6, p.21–22）では Layer 3・7・11・19 を比較する。Layer 3 では両モデルとも探索的。Layer 7 で DocSEAM は対象スパンに強く局在し、ベースラインは散漫。Layer 11 と 19 で DocSEAM は高い S/N で attention を根拠に絞り続け、ベースラインは Layer 11 で位置を捉えるが Layer 19 では無関係なテキスト領域にも残留活性が見える（1 例の観察）（p.20–21）。
- **gate 活性パターン（Figure 4, p.8–9）**: Attention Is All You Need の連続 3 ページ（Pages 4–6）での DocSEAM 内部の cross-page attention。第一に、活性は切れた内容のある連続ページの下端・上端に集中し、空白余白・ヘッダ・ページ番号はこの例ではほぼゼロ。第二に、前ページ相互作用（パネル a, b）で、Page 4 の Multi-Head Attention の図が Page 5 の対応する式と同時に点灯し、図と数学的定義のページ境界越しの結び付きと整合する。第三に、次ページ相互作用（パネル c, d）で Page 6 に 2 つの明るい領域があり、Section 3.5 が Page 5 の下から続くが、境界と続きの間に Table 1 が挟まっている。attention は表と下の本文の両方で高く、レイアウトの割り込みをまたぐルーティングと整合する（p.8）。

**付録 H: 集約 gate 活性統計（p.19–20）**: MMLongBench-Doc からランダムサンプルした 200 個の triplet で、4 方向 gate すべての sigmoid 活性 σ(s) ∈ [0,1] を記録する。各ページのトークンを自動計算したインクマスク（95% 白より暗い画素 = content）で分割し、さらに上帯（上位 20% の行）・下帯（下位 20%）・中央に分ける。content 対 margin: 全 gate・全ページで平均活性は content 領域 0.27 に対し margin 0.19（1.4× の比、インクマスクとの Pearson ρ = 0.25）。比は中程度だが、gate は二値の content 検出器として設計されておらず、本来の役割は cross-page attention の方向別変調（p.20）。

**Table 13: 方向別 gate 活性（ページ領域別、200 triplet 平均、中央ページ）**。next-page に関わる gate は下帯に、previous-page に関わる gate は上帯に集中する。方向の非対称（2.8–3.9×）はタスク教師と弱い frontier 事前分布（λ = 10^-3）の下で観測されたもので、両者の個別の寄与はこの統計では切り分けられない（p.20, Table 13）。

| Gate direction | Top band | Middle | Bottom band | Relevant boundary | Relevant/Opposite |
|---|---|---|---|---|---|
| **Next-page gates（下に集中すべき）** | | | | | |
| send_to_next | 0.13 | 0.25 | 0.46 | bottom | 3.5× |
| recv_from_next | 0.16 | 0.26 | 0.45 | bottom | 2.8× |
| **Previous-page gates（上に集中すべき）** | | | | | |
| recv_from_prev | 0.46 | 0.25 | 0.15 | top | 3.1× |
| send_to_prev | 0.47 | 0.24 | 0.12 | top | 3.9× |

本文（p.20）: next-page gate は下帯で上帯より 2.8–3.5 倍強く活性化し（続きが次ページへ流れる位置）、previous-page gate は上帯で 3.1–3.9 倍強い。中央領域はすべての gate で一様に中程度（約 0.25）。この方向特化は Stage A の frontier 事前分布（previous-page gate は上 frontier、next-page gate は下 frontier を対応づけ、λ_frontier = 10^-3）に導かれる。パターンは triplet 内の 3 ページ位置（previous / center / next）すべてで一致し、中央ページの値を表に示す。全体の内訳は公開統計ファイルにある（p.20）。

**付録 K（p.22–25）: 追加の方向性 salience 事例**:

- 単一カラム表の続き（Figure 7, p.22–23）: 前ページが資金配分の表の途中で終わり、中央ページが後方を読むとき、attention は中央ページ上部の表の続きで強く活性化する（図の説明）。
- 2 カラム文書（Figure 8, p.23–24）: 密な 2 カラム科学文書で、中央ページが前を読む panel では attention が 2 つのテキストカラムに分かれ、カラム間のガターはほぼ 0 の活性。カラムの明示的な教師なしにガターを非 content と区別している。活性は両カラムで高い。右カラムは次ページへ続き、左カラムは隣接ページの図表・式を参照しうるためと説明する。
- 割り込む視覚要素（Figure 8）: 次ページの上部に大きな図があり、その下に続きの本文がある場合、図と段落の続きの 2 領域が明るくなり、間は低い。純粋に位置だけの gate なら上から単調減少になるはずだが、実際は図と続き本文の両方を選択的に捉える。
- 余白・ヘッダの抑制: 単一・複数カラムの例で、余白・ランニングヘッダ・ページ番号は低い attention（暗い青）。

K.1 2 カラム文書でのカラム非対称の定量分析（p.24–25）: 標準的な 2 カラム文書では、読み順は各ページで左カラム → 右カラム、次ページの左カラムへ続く。よって next-page gate（send_to_next、recv_from_next）は右カラム（テキストが出ていく側）に、previous-page gate（recv_from_prev、send_to_prev）は左カラム（テキストが入ってくる側）に集中するはず。13 ページの 2 カラム科学論文の連続 11 triplet について、各 gate heatmap を左右半分（中央の 5% ガターを除く）に分けて比較すると、4 gate すべてで続きに関わるカラムの平均活性が高い triplet が 10/11（91%）（p.25, Figure 9）。Figure 9 は 11 triplet ごとの左右カラム活性の棒グラフで、棒の個別値は判読不能（p.25）。象限別（左上・左下・右上・右下、30% の境界帯）に全 triplet で平均すると、続きに関わる隅は対角の反対側の隅より 3.0–3.8 倍活性化する（p.25, Figure 10）。

| Gate | 続きに関わる隅の平均活性 | 反対の隅の平均活性 | 比 |
|---|---|---|---|
| send_to_next | 0.347（右下） | 0.096（左上） | 3.6× |
| recv_from_prev | 0.383（左上） | 0.123（右下） | 3.1× |
| recv_from_next | 0.349（右下） | 0.115（左上） | 3.0× |
| send_to_prev | 0.372（左上） | 0.098（右下） | 3.8× |

（p.24–25, Figure 10。画像の棒ラベルと本文で一致。Figure 10 の他の棒の値は画像から読んだ: send_to_next は 左下 0.300・右上 0.123、recv_from_prev は 左下 0.146・右上 0.345、recv_from_next は 左下 0.299・右上 0.142、send_to_prev は 左下 0.118・右上 0.346。これらは pdftotext の抽出値と画像で一致）

複数文書での検証: MMLongBench-Doc と LongDocURL のテストセットから 2 カラム文書 30 本をサンプルし、合計 247 個の連続ページ triplet で同じ分析を繰り返す。全文書平均で、続きに関わるカラムが優位な triplet は 94%、続きに関わる隅は反対の隅より 2.6–3.2 倍活性化する（p.24–25）。

**付録 I: post-encoder 表現漏洩（representation leakage）の分析（p.20–21）**: Stage A の候補として自己教師あり boundary reconstruction（ページ余白近くの視覚トークンをマスクし、隣接ページから復元させる）があるが、post-encoder の挿入点ではうまくいかない。メカニズム: NaViT や ViT 系の vision tower は 1 ページ内の全パッチに対し global self-attention を行うので、post-encoder の段階では、ページ p の上端・下端のトークンはすでに同一ページの interior トークンの豊富な文脈を吸収している。この段階の視覚特徴に再構成損失をかけると、(1) 同一ページのマスクされていない特徴が、マスクされた境界特徴の予測に有用な情報を与えうる、(2) したがってモジュールは続きの証拠が隣ページにあっても隣ページへの依存を下げうる、(3) 観測した例では receive gate が 0 に近づき（Figure 5, p.21）cross-page attention が強く抑えられた。これは same-page shortcut への依存と整合する。この観察は、答えが cross-page 証拠を要する教師ありの Stage A タスクを動機付けるが、他の自己教師あり目的関数やマスク方式を排除するものではない（p.21）。

**質的比較（付録 L, p.26–27）**: Case 1（Figure 11）。ヘルスケア報告書で、Ontario の高コスト医療利用者の最大割合を占める層を問う。関連テキストは Page 13、根拠のグラフは Page 14。DocSEAM は正解の「60 and over age group」を答え、ページ参照付きで根拠を示す。stateless ベースラインは誤ったページ（Page 13・14 の代わりに Page 9・10）を引用し複数のリスク群を列挙する。URaG は根拠のない断片（"Individuals with chronic diseases"）を出す（p.26）。Case 2（Figure 12）。Section 6（"Emergency Response"）の次のセクションのタイトルを問う。Section 6 は Page 50 の下端で終わり、Section 7 は Page 51 の上端で始まる。DocSEAM は完全な見出し "7 How do you recover and rehabilitate your property after a disaster?" を取り出す。ベースラインは一般的なラベル "Section 7" のみ、URaG は単語 "Recovery" のみで、正解が求める完全な見出しに届かない（p.26–27）。これらは各 1 例の定性比較。

### 制約・限界・失敗ケース

論文が自ら認めている、または表から読み取れる限界:

- **バックボーンとタスクで利得が異なる**: Qwen3.5-4B では SlideVQA が SFT 比で下がり（81.2 → 79.6）、MMLongBench-Doc は SFT 比でごくわずかな改善（37.9 → 38.2）にとどまり zero-shot（51.9）を下回る。4B・7B・9B のみ評価で、より大きなバックボーンは未評価（p.17）。
- **proprietary には届かない**: Gemini 3 Pro は DUDE 70.1・MMLongBench 59.5・LongDocURL 72.0 で DocSEAM を上回る。GPT-4o の LongDocURL 64.5 も上回る（p.7, Table 1）。SOTA の主張は ≤10B の open-weight に限る。
- **局所窓の限界**: 利得は隣接ページの根拠で最大で、非隣接のみは小さい（+5.9 / +14.7）。遠い根拠ページの統合は LLM に任される（p.15, p.28）。因果メカニズムの確定は層別化だけではできない（p.15）。
- **パース性能**: T-Table はルールベースのパイプライン型（PaddleOCR-VL-1.5 の 83.1、MinerU2.5 の 88.1）に対し DocSEAM は 62.9 で、大きな差が残る（p.15–16, Table 6）。
- **gate のコンテンツ選択性は中程度**: content/margin 比は 1.4×（Pearson ρ = 0.25）。方向性の非対称は強いが、タスク教師と弱い frontier 事前分布の個別寄与は切り分けられていない（p.20）。
- **自己教師あり目的の失敗**: boundary reconstruction は gate collapse を起こし 47.3 / 48.9 と悪化。他の自己教師あり目的関数を排除するものではない（p.6, p.17, p.21）。
- **ベースライン設計の条件**: 比較は主に Stage A・B 統合の 1 段 SFT。標準 SFT 自体が zero-shot より悪化する（MMLongBench 57.1 → 44.5、LongDocURL 54.5 → 42.8）ので、「SFT 比 +13.8 / +20.1」は zero-shot 比（+1.2 / +8.4）より大きく見える。Table 1 の MMLongBench で DocSEAM（58.3）と Qwen3.5 zero-shot（57.1）の差は 1.2 ポイント（p.7, Table 1）。
- **再ページ分割の頑健性の限定**: 「テストした再ページ分割プロトコルの下で」の主張に限る。structure-breaking でも DocSEAM は MMLongBench で zero-shot（57.1）を 0.3 下回る（56.8）（p.10）。
- **ablation の設計**: 境界処理の blank-white-page は推論時のみの置換で、同条件で学習した比較ではない（p.18）。Stage A の下流混合対照は、ステップ数・損失・Stage B を揃えた比較（p.17）。
- **効果の水準**: 比較や ablation は単一の学習ラン（シード別の分散・信頼区間・標準誤差の記載は確認できなかった）。
- **計算資源の記載不足**: GPU 種別・学習時間・Stage B の GPU 構成は記載なし（確認できなかった）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| DUDE (ANLS) | 63.0 | DocSEAM + Qwen3.5-9B。URaG 57.6、SFT 54.1、zero-shot 46.8 | (p.7, Table 1) |
| MP-DocVQA (ANLS) | 89.2 | 同上。URaG 88.2、SFT 87.5 | (p.7, Table 1) |
| SlideVQA (acc) | 87.1 | 同上。DocSeeker 77.1、SFT 85.1 | (p.7, Table 1) |
| MMLongBench-Doc (acc) | 58.3 | 同上。zero-shot 57.1、SFT 44.5。Gemini 3 Pro 59.5 | (p.7, Table 1) |
| LongDocURL (acc) | 62.9 | 同上。URaG 52.2、SFT 42.8、zero-shot 54.5。Gemini 3 Pro 72.0 | (p.7, Table 1) |
| SFT 比の利得 | +8.9 / +1.7 / +2.0 / +13.8 / +20.1 | DUDE / MP-DocVQA / SlideVQA / MMLongBench / LongDocURL | (p.7) |
| 追加パラメータ | 約 235M（9B の約 2.6%） | L=2 層 | (p.2, p.6) |
| 追加 FLOPs | 総 forward FLOPs の 7% 未満 | 典型的な 20 ページ文書 | (p.6) |
| 追加レイテンシ | 約 8% | 20 ページ・Qwen3.5-9B | (p.18) |
| cross-page lookup | 85.8%（SFT 65.0、zero-shot 50.2） | 1,500 サンプル（各タスク 500） | (p.8, Table 2) |
| Δ_pag（penalty） | 0.8 / 0.7（SFT 1.2 / 1.6） | MMLongBench-Doc / LongDocURL | (p.9, Table 3) |
| Δ_orig（degradation） | 1.5 / 1.8（SFT 3.6 / 2.9） | 同上 | (p.9, Table 3) |
| T-Text NED | 0.172（baseline 0.341） | MPDocBench-Parse | (p.16, Table 6) |
| T-Table TEDS | 62.9（baseline 55.8、+7.1） | MPDocBench-Parse | (p.16, Table 6) |
| 隣接 2 ページの利得（SFT 比） | +22.5 | LongDocURL adjacent two pages | (p.15, Table 5) |
| 因果（prev-only）の損失 | −5.2 | MMLongBench（58.3 → 53.1） | (p.16, Table 7) |
| 1 層 / 2 層 / 4 層 | 54.1 / 58.3 / 55.1 | MMLongBench-Doc | (p.16, Table 7) |
| 境界 Stage A の追加利得 | +4.4 / +5.3 | 下流混合 Stage A（53.9 / 57.6）比 | (p.17) |
| SVE との比較 | SVE 45.2 / 43.4、DocSEAM 58.3 / 62.9 | MMLongBench / LongDocURL overall | (p.28, Table 15) |
| gate 活性 content / margin | 0.27 / 0.19（1.4×） | 200 triplets、Pearson ρ = 0.25 | (p.20) |
| Stage A 学習 | 74k 例、500 ステップ、batch 64、lr 1e-4 | DocSEAM のみ学習 | (p.14) |
| Stage B 学習 | LoRA rank 16、lr 2e-5、batch 64、2 epoch | DocSEAM 凍結 | (p.14) |

## 未収録数値と理由

- 参考文献の巻号・ページ・年号・arXiv ID（p.10–13）: 研究内容でない書誌情報。
- Figure 1（p.2）の radar chart・棒グラフ内の個別値: 本文・Table 1・Table 3 と同じ値であることを pdftotext で確認し、表側に収録済み。radar の軸目盛りの細部は収録しない。
- Figure 9（p.25）の棒グラフの個別値: 判読不能（本文の「10/11 triplet」の集計のみ収録）。
- Figure 3・4・5・6・7・8・11・12・13 の画像内容: 数値を含まない定性図。説明は本文から言葉で再構成した。
- 式中の係数（式 12 の周波数 4・係数 π 等）: 式の構造として本文に記載済み。λ_gate・λ_margin の具体値は論文本文・付録に記載がない（確認できなかった。λ_frontier = 10^-3 は p.20 に記載）。

## What it changes in the wiki

- Qwen3.5 系 VLM のドキュメント理解の後段学習の事例として、Qwen3.5-9B 上の標準 SFT が MMLongBench-Doc・LongDocURL を zero-shot より悪化させる（57.1 → 44.5、54.5 → 42.8）観察は、VLM 学習・SFT の副作用の知見として追記候補（p.7, Table 1）。
- 「モジュール追加 + ウォームアップ段階で新モジュールだけ学習 → 凍結して LoRA」という 2 段学習の ablation（No Stage A 52.7 / 56.1 → boundary Stage A 58.3 / 62.9、自己教師あり再構成は 47.3 / 48.9 で失敗）は、学習手法・ablation の事例として concepts に追記候補（p.16–17, Table 7）。
- 容量対照（self-as-neighbor 等）で「追加パラメータではなく文脈が効く」ことを示す ablation 設計は、ablation の作法の事例になる。
- 学習したゲートを log バイアスにして attention を変調する設計（dual-agreement）、ゼロ初期化で恒等写像から始める挿入モジュールの設計は、VLM アーキテクチャの concepts に関連する。
- 調査済み論文カタログへの追加対象（investigated-papers-catalog / investigated-papers-summary-catalog）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- 関連: Qwen3.5 / [[wiki/entities/qwen3-vl|Qwen3-VL]] 系の VLM、LoRA、multi-page document VQA ベンチマーク（MMLongBench-Doc、LongDocURL、DUDE、MP-DocVQA、SlideVQA）、SVE（Stateful Visual Encoders）、mPLUG-DocOwl2、DocSeeker、URaG

> Full text: [[raw/papers/DocSEAM_Bidirectional_Cross_Page_Encoding_for_Multi_Page_Document_Understanding]]
