---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Let_Vision_Language_Models_Generate_Images_through_Their_Representations.pdf
sidecar: raw/papers/Let_Vision_Language_Models_Generate_Images_through_Their_Representations.md
tags: [paper, vlm, unified-multimodal-model, image-generation, tokenizer, qwen3.5, mixture-of-transformers]
confidence: high
---

# Let Vision-Language Models Generate Images through Their Representations

## Citation

- **タイトル**: Let Vision-Language Models Generate Images through Their Representations
- **著者**: JB Kim (NAVER Cloud / KAIST、NAVER Cloud Residency Program 中の成果), Byungwoo Jeon, Kyungmin Lee, Hyeonmo Kang, Cheonbok Park, Shinyoung Joo, Jinwoo Shin (責任著者), Jeonghoon Kim (責任著者) ほか。所属は NAVER Cloud と KAIST (p.1)
- **発表**: 2026-11（arXiv v1 の日付は 23 Nov 2026、論文内の Date は November 24, 2026）(p.1)
- **arXiv**: 2611.31237 (cs.CV)
- **URL**: https://arxiv.org/abs/2611.31237 （プロジェクトページ: https://thejb.ai/integral (p.1)）
- **OCR / 直読の記録**: OCR は GLM-OCR のレイアウトモード。直読ページ p.1, 3, 5, 9, 10, 19, 21 は PDF 原本の画像と pdftotext で突き合わせ、本文数値と Table 7 は OCR と一致した。補正した数値はなし。Table 3 の脚注記号 § を OCR は Σ と読んでいたため § に直した (p.7)。図中の曲線値は読み取れず、本文が明記する数値だけを採った。

## Summary

NAVER Cloud と KAIST の研究。事前学習済み VLM（Qwen3.5-9B）を凍結したまま、画像の理解と生成を同じ視覚トークン空間で扱う統一マルチモーダルモデル Integral を提案する (p.1, p.6)。構成要素は 2 つ。Abstraction Fusion (AF) は凍結した視覚エンコーダの全 28 表現（パッチ埋め込み + 27 ブロック出力）を集約して共有視覚トークン z（d_z=256）を作る (p.18)。Block-wise MoT は VLM の 32 層に 4 層ごと 8 個の生成ブロックだけを付け、ブロック境界で VLM の KV を参照する軽量な生成ストリームである (p.18)。生成専用パラメータは 0.89B にとどまる (p.3)。

- 理解性能は 20 ベンチマーク平均で元の VLM の 99.8% を保持 (p.4, Table 2; p.20, Table 8)。再構成は ImageNet-1k 256×256 で rFID 0.15・PSNR 32.2・SSIM 0.942 (p.4, Table 1)。
- 生成は GenEval 0.88（BAGEL 0.82、Tuna-2 0.87）、GenEval2 39.56§、GenEval++ 0.743、DPG 84.76 (p.7, Table 3)。ImgEdit-Bench Overall 3.50（BAGEL 3.20、OmniGen2 3.43）(p.8, Table 4)。WISE-Verified は CoT なし 0.556、CoT あり 0.7877 (p.8, Table 5)。KRIS-Bench Overall 60.79（BAGEL 56.40）(p.8, Table 6)。
- 統制比較（50K ステップ、生成側アーキテクチャ同一）で、AF は FLUX.1-VAE より GenEval が 0.41 対 0.18。再構成 PSNR は 32.2 対 31.1 dB で近い (p.9)。共有表現が再構成品質だけでは説明できない生成上の利点をもたらす、というのが主張の核である。

## Key claims

### 何が新しいか（核心）

- **共有視覚表現を VLM 自身の視覚入力空間に揃える**: 既存の VLM 接続型の生成（MetaQuery の学習可能クエリ、OmniGen2 の特徴条件付け、LightFusion・LaTtE-Flow の共有注意）は、再構成志向 VAE (SD3・FLUX・Qwen-Image 系) が定める別の異質な表現空間で生成する (p.2)。Integral は、理解側に入力される視覚埋め込み s を教師として z を学習し、生成空間と理解空間を同じ z で結ぶ (p.4–5)。
- **Propagation bottleneck 仮説**: 視覚エンコーダを再構成のために共同学習すると、最終層だけで再構成を行うため深層が初期層の低レベル情報を保持するよう促され、段階的な意味の抽象化が阻害される、という説明を提案する (p.3)。従来の「最適化の難しさ・表現容量の限界」とは別の説明と位置づける (p.3)。
- **Abstraction Fusion**: エンコーダを凍結し階層全体を融合することで、意味の保持と再構成の両立を狙う (p.3–4)。
- **Block-wise MoT**: MoT の「全 VLM 層に生成専用エキスパート」を、ブロック境界のみの疎な相互作用に置き換え、生成専用の層数を約 1/4 にしても下流生成が同等であることを示す (p.5)。
- **統制比較による主張**: 共有表現は生成学習を、再構成品質が同等でも大きく改善する (p.9)。

### 手法

**2.1 Propagation bottleneck の検証 (p.3–4)**
- 共同学習したエンコーダについて、各層と初期層表現との CKA 類似度を測る。共同学習は事前学習済みエンコーダに比べ深層の類似度を大きく上げ、意味教師を強めると類似度が下がる (p.4, Fig. 3b)。
- 学習中、意味保持と再構成忠実度のトレードオフが見られ、意味教師を強めると再構成が悪化する。AF はこのトレードオフをほぼ回避する (p.3, Fig. 3c; p.4)。
- 図の数値は読み取れていない（p.3 は図ページ。軸は CKA 0〜1.0、コサイン類似度 0.800〜0.975、PSNR 14〜26 dB の範囲）。本文は定性的な記述のみ。

**2.2 Abstraction Fusion による視覚トークン化 (p.4–5, p.18)**
- 入力画像 x から階層表現 {h^(ℓ)}（ℓ=0..L、h^(0) はパッチ埋め込み、h^(ℓ) ∈ R^{N×d_h}）を取り出し、空間トークン構造を保ったまま融合表現 f ∈ R^{N×d_f} に集約する (p.4, Eq.1)。
- 構成は 3 要素（p.4, Fig. 4）: ①層ごとの正規化と射影で共通特徴空間へ写像、②各空間位置で層方向に自己注意、③線形プーラーで位置ごとに 1 トークンへ。f は変分ボトルネックで z ∈ R^{N×d_z} に圧縮される (p.4)。
- z から 2 つのデコーダを使う（p.4–5, Eq.2）: 意味プロジェクタ g_sem が z を VLM の視覚入力空間の ŝ に写し、ピクセルデコーダ g_pix が x̂ を再構成する。
- 目的関数（p.5, Eq.3）: L_AF = L_rec + λ_sem·L_sem + β_KL·L_KL。L_rec = ‖x̂−x‖₁ + LPIPS(x̂, x)。L_sem は ŝ と s の MSE とコサイン距離の組み合わせ (p.5)。付録の実装式は L_sem = 1/(1+r)·[MSE(ŝ, s) + r·MSE(ŝ̄, s̄)]（バーは各トークンの RMS 正規化）で、r=0.3、λ_sem=5.0、β_KL=10⁻⁶ (p.18, Eq.6)。
- 学習するのは AF モジュール・変分ボトルネック・意味プロジェクタ・ピクセルデコーダのみで、視覚エンコーダは凍結 (p.5)。トークナイザ学習後にピクセルデコーダだけを敵対的損失で追加微調整する (p.5)。
- 利点として、生成された視覚トークンをそのままマルチターン生成の入力文脈に再利用でき、ピクセルデコードと視覚再エンコードを繰り返す際の情報損失を避けられると述べる (p.5)。
- 実装詳細（Qwen3.5-9B の視覚エンコーダ, p.18）: 27 [[wiki/concepts/transformer|Transformer]] ブロック、パッチサイズ 16、隠れ次元 d_h=1152。パッチ埋め込みと各ブロック出力の計 28 表現を集約。各表現は ImageNet 学習画像 50K 枚で求めた固定の層別統計で正規化。層方向の自己注意を効率化するため連続 4 層ごとに 1 つの特徴へ共同射影し、空間位置ごとに 7 個の層別特徴とする。それらを 16 ヘッドの自己注意層で集約し、線形プーラーで d_f=1152 の融合表現を得る。
- 変分ボトルネックとデコーダ (p.18): 融合表現を 256 次元潜在空間に圧縮（対角ガウスの平均と対数分散を予測。学習時はサンプル、推論時は事後平均）。ピクセルデコーダは RAE の ViT-XL デコーダ（28 層・幅 1152）。意味プロジェクタは 2×2 近傍のトークンを統合し、VLM の視覚入力次元 d_s=4096 に射影する。
- 敵対的微調整 (p.18): RAE と同様に凍結 DINO ViT-S/8 に学習可能ヘッドを付けた識別器を使い、ヒンジ敵対的目的で最適化。敵対的損失は 5K ステップ後に有効化し、重みは 0.5（VQGAN 流の適応重みでスケール）。

**2.3 Block-wise MoT による条件付き生成 (p.5–6, p.18)**
- 生成は flow matching。マルチモーダル条件 c（テキストと画像）は事前学習済み VLM（パラメータ θ）で処理し、ノイズ入り視覚潜在 z_t の速度場を予測する (p.5)。
- 従来 MoT は各 VLM 層に生成専用エキスパートを組み、全階層で細かく相互作用できるがパラメータ負担が大きい (p.5, Fig. 5a)。Block-wise MoT は連続する VLM 層をブロックにまとめ、ブロック境界でのみ生成側が相互作用する (p.5, Fig. 5b)。
- 生成ストリームは g_0 = MLP(z_t) ∈ R^{N×d_g} で初期化し、ブロック境界 ℓ_1<…<ℓ_B ごとに g_b = G_b(g_{b−1}, u_θ^(ℓ_b)(c), t) と更新する (p.5–6, Eq.4)。u は VLM の層 ℓ_b から直接再利用した注意の key と value。各生成ブロックは生成ストリーム由来のクエリで両ストリームの key/value に注意する (p.6)。
- 疎な相互作用ではタイムステップ条件付けの選び方が性能に大きく効く。各生成ブロックを adaLN-single で変調する方式は、従来 MoT のようにタイムステップ埋め込みを生成ストリーム入力へ足す方式を大きく上回る (p.6, Fig. 5d)。
- 最終生成ブロックの g_B が flow 予測ヘッドの条件となり、v_φ(z_t, t, c) = Pred_φ(z_t, t, g_B) を出力する (p.6, Eq.5)。
- 損失は標準の flow matching: L_FM = E[‖v_φ(z_t,t,c) − (ε − z)‖²]、z_t = (1−t)z + tε、ε ~ N(0, I) (p.6)。予測ヘッドは wide-head DDT。タイムステップは Esser et al. (2024) のシフト戦略 (p.6)。
- 実装 (p.18): Qwen3.5-9B の 32 層言語バックボーンに 4 層間隔で 8 個の生成ブロックを付ける。生成専用パラメータ削減のため、注意の QKV 次元は事前学習 VLM に合わせ、それ以外の計算は縮小した隠れ次元 d_g=2048 を使う。生成ストリームの初期化は 2 層 MLP。タイムステップ条件付けは adaLN-single、予測ヘッドは幅 3072 の 2 ブロックから成る DDT ベース。ノイズ入り視覚潜在は生成経路のみで処理し、事前学習 VLM は変更しない。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベース VLM | Qwen3.5-9B（学習全体で凍結）。スケール検証に Qwen3.5-2B | p.6, p.9 |
| Integral のパラメータ | 9.8B（Table 3 の表記）。生成専用 0.89B | p.3, p.7 Table 3 |
| トークナイザ学習 | 3 段階（Table 7）。まず 256×256、続いて動的解像度で最大 512×512、最後にピクセルデコーダのみ敵対的微調整 | p.6, p.19 |
| 生成学習 | 3 段階。①256×256 の text-to-image 事前学習、②最大 512×512 の interleaved 事前学習、③interleaved SFT（text-to-image・画像編集・複数参照生成・interleaved reasoning） | p.6, p.18 |
| 生成ターゲット | 学習済み AF トークナイザの事後平均。ImageNet 学習画像 50K 枚のチャネル別統計で標準化 | p.18 |
| flow matching | logit-normal(0,1) のタイムステップ、time shift 4.0 | p.18, p.19 Table 7 |
| 計算資源 | H100。トークナイザ各段 8 台、生成段 1 が 32 台、段 2 が 48 台、段 3 が 48〜64 台。学習時間は記載なし | p.19, Table 7 |
| 統制比較の条件 | 50K ステップ、生成側アーキテクチャと学習設定は一致 | p.9 |
| 比較対象 | 理解専用・生成専用・統一モデル（Table 3 参照）。編集は ImgEdit-Bench（評価に GPT-4.1）、KRIS-Bench（評価に GPT-4o） | p.7–8 |
| 評価ベンチマーク（理解） | POPE, MME-P/MME-C, MMBench, SEED-Bench, SEED-Bench-2-Plus, MMStar, MMMU, OCRBench（付録でさらに 11 種） | p.6, p.19 |
| 評価ベンチマーク（生成） | GenEval, DPG-Bench, GenEval2, GenEval++, ImgEdit-Bench, WISE-Verified, KRIS-Bench | p.6, p.8 |

**Table 7 学習レシピ（p.19, Table 7。PDF 画像と pdftotext で照合済み）**

| 項目 | Tok. Stage 1 | Tok. Stage 2 | Tok. Stage 3 | Gen. Stage 1 | Gen. Stage 2 | Gen. Stage 3 |
|---|---|---|---|---|---|---|
| 学習率 | 10⁻⁴ | 10⁻⁴ → 10⁻⁵ | 2×10⁻⁵ | 10⁻⁴ | 10⁻⁴ | 2×10⁻⁵ |
| LR スケジューラ | Constant | Cosine | Constant | Constant | Constant | Constant |
| ウォームアップステップ | 0 | 500 | 0 | 0 | 1,000 | 500 |
| Weight decay | 0.0 | 0.01 | 0.0 | 0.01 | 0.01 | 0.01 |
| Adam (β1, β2) | (0.9, 0.999) | (0.9, 0.999) | (0.9, 0.95) | (0.9, 0.999) | (0.9, 0.999) | (0.9, 0.999) |
| 勾配ノルムクリップ | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| EMA decay | – | – | – | 0.9999 | 0.9999 | 0.999 |
| 学習ステップ | 200K | 400K | 50K | 200K | 50K | 350K |
| GPU (H100) | 8 | 8 | 8 | 32 | 48 | 48–64 |
| ステップあたりバッチ | 512 | 262,144 tok | 256 | 1024 | 393,216 tok | 393,216 tok |
| 解像度 | 256 | 256–512 | 256 | 256 | ≤ 512 | ≤ 512 |
| Flow matching | – | – | – | ✓ | ✓ | ✓ |
| タイムステップ分布 | – | – | – | Logit-normal (0, 1), time shift 4.0（3 段共通） | 同左 | 同左 |
| キャプションドロップアウト | – | – | – | 0.1 | 0.1 | 0.1 |
| データ比率: Text-to-image | – | – | – | 1.00 | 0.400 | 0.400 |
| データ比率: Image editing | – | – | – | – | 0.595 | 0.549 |
| データ比率: Multi-reference | – | – | – | – | – | 0.030 |
| データ比率: Interleaved reasoning | – | – | – | – | – | 0.020 |
| データ比率: Image reconstruction | – | – | – | – | 0.005 | 0.001 |

**データセット (p.18–19)**
- トークナイザ学習: 初期学習は DataComp-1B。動的解像度学習では BLIP-3o と RenderedText を追加。敵対的デコーダ学習は DataComp-1B (p.18)。
- 生成の text-to-image 事前学習: BLIP-3o, RenderedText, TextAtlas5M (p.19)。
- interleaved 事前学習: 上記に ScaleEdit-12M, TextSculpt-Data, Pico-Banana-400K、および ImageNet-1K と BLIP-3o の画像再構成データを追加 (p.19)。
- interleaved SFT: GPT-Image-Edit-1.5M, Echo-4o-Image, OpenGPT-4o-Image, ScaleEdit-12M, Nano-Consistent-150K, TextSculpt-Data, Zebra-CoT、画像再構成データ (p.19)。
- トークン総量・サンプル総数・学習時間は論文に記載なし。

### 主結果

OCR の HTML 表を Markdown に直し、PDF 原本（pdftotext）と照合して転記した。Table 3 の各列は p.7 の画像・pdftotext と一致。

**Table 1 画像再構成（ImageNet-1k, 256×256）（p.4, Table 1）**

| Visual Tokenizer | rFID↓ | PSNR↑ | SSIM↑ |
|---|---|---|---|
| *Unified tokenizers* | | | |
| RAE w/ Dinov2 (Zheng et al., 2026) | 0.49 | 18.1 | 0.478 |
| RAE w/ SigLIP2 (Zheng et al., 2026) | 0.44 | 21.3 | 0.593 |
| VTP (Yao et al., 2026) | 0.36 | 25.8 | 0.741 |
| PS-VAE (Zhang et al., 2025a) | 0.20 | 28.8 | 0.817 |
| *Reconstruction-only tokenizers* | | | |
| SD-VAE (Rombach et al., 2022) | 0.90 | 24.2 | – |
| VA-VAE (Yao et al., 2025) | 0.28 | 28.0 | 0.790 |
| FLUX.1-VAE (Labs, 2024) | 0.17 | 31.1 | – |
| Qwen3.5-9B w/ AF (ours) | 0.15 | 32.2 | 0.942 |

**Table 2 AF 適用前後の理解性能（Qwen3.5-9B）（p.4, Table 2）**

| Model | POPE | MME | MMB | SEED | SEED2+ | MMStar | MMMU | RWQA | OCRBench | Avg. Retention20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 89.6 | 2400 | 86.3 | 78.9 | 73.1 | 75.9 | 73.2 | 78.2 | 88.1 | 100.0% |
| Qwen3.5-9B w/ AF | 89.6 | 2412 | 85.4 | 78.8 | 73.2 | 76.0 | 73.5 | 78.7 | 87.3 | 99.8% |

（注: Table 8 の MME-P + MME-C は 9B で 1716+685=2401、AF 付きで 1716+695=2411。Table 2 の MME 2400/2412 とは 1 の差がある。丸めの違いと推測されるが、論文に説明はない。）

**Table 3 理解・生成の総合比較（p.7, Table 3）**。† = 書き換えプロンプトのスコア、§ = [[wiki/concepts/chain-of-thought|chain-of-thought]] 推論を用いたスコア、‡ = Emu3-Chat と Emu3-Gen を 1 行にまとめた表記 (p.7)。「–」は未報告。

| Model | Params | POPE | MME-P | MME-C | MMB | SEED | SEED2+ | MMStar | MMMU | OCRBench | GenEval | GenEval2 | GenEval++ | DPG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *Understanding only* | | | | | | | | | | | | | | |
| LLaVA-v1.5 | 7B | 85.9 | 1511 | – | 64.3 | 65.8 | – | 33.1 | 35.7 | 31.8 | – | – | – | – |
| LLaVA-OV | 7B | – | 1580 | 418 | 80.8 | 75.4 | 62.2 | 61.7 | 48.8 | 62.2 | – | – | – | – |
| [[wiki/entities/qwen2-5-vl|Qwen2.5-VL]] | 7B | – | – | – | 83.5 | – | 70.5 | – | 58.6 | 83.7 | – | – | – | – |
| GPT-5.2 | – | – | – | – | 88.2 | – | – | 77.1 | 86.7 | 80.7 | – | – | – | – |
| Gemini-3 Pro | – | – | – | – | 93.7 | – | – | 83.1 | 87.2 | 90.4 | – | – | – | – |
| Qwen3.5-9B | 9B | 89.6 | 1716 | 685 | 86.3 | 78.9 | 73.1 | 75.9 | 73.2 | 88.1 | – | – | – | – |
| *Generation only* | | | | | | | | | | | | | | |
| SD3-Medium | 7.7B | – | – | – | – | – | – | – | – | – | 0.74 | – | 0.296 | 84.08 |
| FLUX.1-dev† | 17B | – | – | – | – | – | – | – | – | – | 0.82 | – | 0.314 | 83.84 |
| FLUX-Kontext | – | – | – | – | – | – | – | – | – | – | – | – | 0.343 | – |
| HiDream-I1-Full | 31B | – | – | – | – | – | – | – | – | – | 0.83 | – | – | 85.89 |
| GPT-4o-Image | – | – | – | – | – | – | – | – | – | – | 0.84 | – | 0.739 | 85.15 |
| Seedream 3.0 | – | – | – | – | – | – | – | – | – | – | 0.84 | – | – | 88.27 |
| Qwen-Image | 29B | – | – | – | – | – | – | – | – | – | 0.87 | 33.8 | – | 88.32 |
| *Unified understanding and generation* | | | | | | | | | | | | | | |
| Emu3‡ | 8.5B | 85.2 | 1244 | – | 58.5 | 68.2 | 44.6 | – | 31.6 | 68.7 | 0.54 | – | – | 80.60 |
| Transfusion | 7.3B | – | – | – | – | – | – | – | – | – | 0.63 | – | – | – |
| Harmon | 2.7B | 87.6 | 1155 | 321 | 65.5 | 67.1 | 41.6 | 35.3 | 38.9 | 11.2 | 0.79 | – | – | – |
| Show-o2 | 8.9B | – | 1621 | – | – | 69.8 | 61.3 | 56.6 | 48.9 | 32.4 | 0.76 | – | – | 86.14 |
| UniTok | 7B | 83.2 | 1448 | – | – | – | – | – | – | – | 0.59 | – | – | – |
| Janus-Pro | 7B | 87.4 | 1567 | 260 | 79.2 | 72.1 | 56.3 | 48.3 | 41.0 | 59.0 | 0.80 | – | 0.246 | 84.19 |
| MetaQuery-XL | 14B | – | 1685 | – | 83.5 | 76.9 | – | – | 58.6 | – | 0.80† | – | – | 82.05 |
| BAGEL | 14B | – | 1687 | 701 | 85.0 | 78.5 | 71.9 | – | 55.3 | 73.3 | 0.82 | 23.1§ | 0.371 | – |
| BLIP3-o 8B | 8B | – | 1683 | 647 | 83.5 | 77.5 | – | – | 50.6 | – | 0.84 | – | – | 81.60 |
| Ming-UniVision | 18B | – | – | – | – | – | 56.8 | – | 40.3 | 72.4 | 0.85 | – | – | 82.12 |
| UniAR | 11B | – | – | – | – | – | – | – | 44.3 | 83.3 | 0.85 | – | – | – |
| HYDRA | 7.8B | – | – | – | 82.4 | 75.5 | – | 62.3 | 49.4 | 57.7 | 0.86† | – | – | 86.40† |
| Tuna-2 | 12B | – | – | – | – | – | 61.1 | – | 50.7 | 79.7 | 0.87 | – | – | 86.54 |
| **Integral (ours)** | 9.8B | 89.6 | 1716 | 695 | 85.4 | 78.8 | 73.2 | 76.0 | 73.5 | 87.3 | 0.88 | 39.56§ | 0.743 | 84.76 |

- 本文の主張 (p.7): 理解は BAGEL・Ming-UniVision・Tuna-2 などより大きなモデルを含む既存 UMM を、評価した理解ベンチマークの大半で上回る。GenEval は BAGEL (0.82) と Tuna-2 (0.87) を上回り、GenEval2 と GenEval++ では BAGEL を大きく上回る。
- 表の読み取り上の注意（再計算による確認）: Integral の理解列は Qwen3.5-9B に対し POPE・MME-P は同値、MME-C は 685→695、OCRBench は 88.1→87.3 など小差で、Table 8 の w/ AF 行と一致する。DPG は 84.76 で、Seedream 3.0 (88.27)・Qwen-Image (88.32)・Tuna-2 (86.54)・HYDRA (86.40†)・Show-o2 (86.14) などより低い。GenEval++ は 0.743 で GPT-4o-Image (0.739) をわずかに上回り、表中の最高値である。GenEval2 の 39.56§ と BAGEL の 23.1§ は CoT を用いたスコアで、Qwen-Image の 33.8 は § なし。
- BAGEL は MoT を採用するが、別の VAE 潜在空間（FLUX.1-VAE）と約 7B の生成専用パラメータに依存する、と本文は対比している (p.7)。

**Table 4 ImgEdit-Bench による指示ベース画像編集（評価は GPT-4.1）（p.8, Table 4）**

| Model | Add | Adjust | Extract | Replace | Remove | Background | Style | Hybrid | Action | Overall↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4o | 4.61 | 4.33 | 2.90 | 4.35 | 3.66 | 4.57 | 4.93 | 3.96 | 4.89 | 4.20 |
| Instruct-Pix2Pix | 2.45 | 1.83 | 1.41 | 2.01 | 1.44 | 1.44 | 3.55 | 1.20 | 1.46 | 1.88 |
| MagicBrush | 2.84 | 1.58 | 1.51 | 1.97 | 1.58 | 1.75 | 2.38 | 1.62 | 1.22 | 1.90 |
| AnyEdit | 3.18 | 2.95 | 1.14 | 2.49 | 2.21 | 2.88 | 3.82 | 1.56 | 2.65 | 2.45 |
| UltraEdit | 3.44 | 2.81 | 2.00 | 2.96 | 2.45 | 2.83 | 3.76 | 1.91 | 2.98 | 2.70 |
| ICEdit | 3.58 | 3.39 | 1.73 | 3.15 | 2.93 | 3.08 | 3.84 | 2.04 | 3.68 | 3.05 |
| Step1X-Edit | 3.88 | 3.14 | 1.76 | 3.40 | 2.41 | 3.16 | 4.63 | 2.64 | 2.52 | 3.06 |
| BAGEL | 3.56 | 3.31 | 1.88 | 2.62 | 2.88 | 3.44 | 4.49 | 2.38 | 4.17 | 3.20 |
| UniWorld-V1 | 3.82 | 3.64 | 2.27 | 3.47 | 3.24 | 2.99 | 4.21 | 2.96 | 2.74 | 3.26 |
| OmniGen2 | 3.74 | 3.54 | 1.77 | 3.21 | 2.77 | 3.57 | 4.81 | 2.30 | 4.14 | 3.43 |
| Integral (ours) | 3.96 | 3.22 | 2.16 | 4.33 | 3.84 | 3.53 | 4.60 | 2.42 | 3.41 | 3.50 |

- Overall の再計算: Integral は 9 カテゴリの単純平均が 31.47/9 = 3.497 で表の 3.50 と一致。BAGEL は 28.73/9 = 3.19 で表の 3.20 と丸め範囲。
- 本文は BAGEL (3.20)・OmniGen2 (3.43) を上回ると述べる (p.7)。表の GPT-4o (4.20) には及ばない。カテゴリ別では、Integral は Add (3.96)・Replace (4.33)・Remove (3.84) で GPT-4o を除く表中の最高値だが、Action は BAGEL (4.17)・OmniGen2 (4.14) より低く 3.41、Adjust も BAGEL (3.31)・UniWorld-V1 (3.64)・OmniGen2 (3.54) より低い。

**Table 5 WISE-Verified による知識集約型 text-to-image（p.8, Table 5）**。「+ CoT」の行は生成前に明示的に推論する。論文は統一モデル中の最良 Overall を太字としているが、太字の位置は本稿では判別していない。

| Model | Params | Culture | Time | Space | Biology | Physics | Chemistry | Overall↑ |
|---|---|---|---|---|---|---|---|---|
| *Closed-source* | | | | | | | | |
| NanoBanana-Pro | – | 0.8975 | 0.8167 | 0.9333 | 0.8167 | 0.8667 | 0.8750 | 0.8760 |
| GPT Image 1.5 | – | 0.8900 | 0.6917 | 0.8833 | 0.8000 | 0.7583 | 0.7750 | 0.8250 |
| Qwen-Image-2.0 | – | 0.8219 | 0.6500 | 0.8992 | 0.7917 | 0.8000 | 0.7479 | 0.7954 |
| *Open-source generation-only* | | | | | | | | |
| SD-3.5-large | 14B | 0.4900 | 0.4083 | 0.4417 | 0.3000 | 0.3750 | 0.2083 | 0.4040 |
| Qwen-Image | 29B | 0.6275 | 0.5250 | 0.5583 | 0.3417 | 0.4833 | 0.2500 | 0.5100 |
| HunyuanImage-3.0 | 83B | 0.5250 | 0.3917 | 0.4833 | 0.3083 | 0.4500 | 0.2417 | 0.4350 |
| FLUX.2-dev | 56B | 0.6650 | 0.5667 | 0.6583 | 0.3667 | 0.5250 | 0.3750 | 0.5650 |
| *Unified understanding and generation* | | | | | | | | |
| Janus-Pro-7B | 7B | 0.3700 | 0.3500 | 0.2833 | 0.2833 | 0.4000 | 0.2333 | 0.3340 |
| BAGEL | 14B | 0.4125 | 0.3500 | 0.3083 | 0.2000 | 0.4417 | 0.2583 | 0.3520 |
| Integral (ours) | 9.8B | 0.6217 | 0.5778 | 0.5250 | 0.4778 | 0.6083 | 0.3722 | 0.5560 |
| *Chain-of-thought reasoning* | | | | | | | | |
| BAGEL + CoT | 14B | 0.7800 | 0.6333 | 0.5667 | 0.3750 | 0.5500 | 0.5083 | 0.6280 |
| Integral (ours) + CoT | 9.8B | 0.8750 | 0.7111 | 0.8056 | 0.7333 | 0.7278 | 0.6694 | 0.7877 |

- Overall は 6 ドメインの単純平均ではない。再計算すると Integral は 0.5305、BAGEL は 0.3285 で、表の 0.556・0.352 とは異なる（ドメインごとのプロンプト数による加重と推測。論文に説明なし）。
- 本文 (p.8–9): CoT なしで 0.556 となり、全ドメインで BAGEL (0.352) を上回り、はるかに大きい FLUX.2-dev (0.565, 56B) に迫る。CoT ありは 0.788 で、同条件の BAGEL は 0.628。表中のドメイン別では Integral は BAGEL を 6 ドメインすべてで上回る（Culture 0.6217 対 0.4125 など）。一方、Integral の 0.556 は Qwen-Image (0.5100) と FLUX.2-dev (0.5650) の間、Integral+CoT の 0.7877 は Qwen-Image-2.0 (0.7954) にわずかに届かず、閉鎖系のうち GPT Image 1.5 (0.8250)・NanoBanana-Pro (0.8760) より低い。

**Table 6 KRIS-Bench による知識集約型画像編集（ベースラインは公式リーダーボード値、評価は GPT-4o）（p.8, Table 6）**

| Model | Fact. | Concept. | Proc. | Overall↑ |
|---|---|---|---|---|
| GPT-4o | 79.80 | 81.37 | 78.32 | 80.09 |
| Gemini2.0 | 65.26 | 59.65 | 62.90 | 62.41 |
| InsPix2Pix | 23.33 | 25.59 | 17.28 | 22.82 |
| OmniGen | 33.11 | 28.02 | 23.89 | 28.85 |
| MagicBrush | 41.84 | 39.24 | 26.54 | 37.15 |
| AnyEdit | 39.26 | 41.88 | 31.74 | 38.55 |
| Emu2 | 45.40 | 37.54 | 34.91 | 39.70 |
| Step1X-Edit | 45.52 | 48.01 | 31.82 | 43.29 |
| BAGEL | 60.26 | 55.86 | 51.55 | 56.40 |
| Integral (ours) | 65.35 | 59.27 | 56.58 | 60.79 |

- Overall は 3 カテゴリの単純平均ではない。Integral の単純平均は (65.35+59.27+56.58)/3 = 60.40 で表の 60.79 と異なる（カテゴリごとの件数による加重と推測。論文に説明なし）。
- 本文 (p.9): 3 カテゴリすべてで BAGEL を上回り（60.79 対 56.40）、「特化した編集モデルを上回る」と述べる。表では GPT-4o (80.09) と Gemini2.0 (62.41) には及ばないため、上回る対象は表中のオープンな編集モデルに限られる。

### Ablation・分析

**3.4 表現共有の分析（50K ステップ、生成側アーキテクチャと学習設定を一致させた統制比較）(p.9)**

| 比較 | 結果 | 出典 |
|---|---|---|
| AF 対 FLUX.1-VAE（BAGEL が生成潜在として採用する再構成志向 VAE）| GenEval 0.41 対 0.18。再構成 PSNR は 32.2 対 31.1 dB で近い | p.9, Fig. 1, Fig. 6a |
| AF 対 SigLIP2-AF（同じ AF アーキテクチャを外部の意味エンコーダに適用）| GenEval 0.41 対 0.31 | p.9, Fig. 6a |
| VLM 条件付けから LLM（テキストのみ）条件付けへの変化量 | AF は FLUX.1-VAE より大きく恩恵を受ける（GenEval +0.13 対 +0.01）| p.9, Fig. 6b |

- 解釈 (p.9): 再構成品質が近くても共有表現で生成が大きく改善する。外部の意味エンコーダ（SigLIP2）では 0.31 にとどまるため、利点は意味的な空間であること自体ではなく、条件付け側の VLM と表現を共有することにも由来する、と論文は読む。
- 曲線は Fig. 6 のグラフで、読み取れる数値は本文で言及された終点値のみ。

**3.5 スケーラビリティ (p.9, Fig. 7; p.20, Table 8; p.20, Table 9)**
- Qwen3.5-2B では AF の再構成 PSNR は 32.33 dB、理解性能の保持率は 99.2%。
- 生成は 50K ステップで GenEval 0.26。同じ学習予算の FLUX.1-VAE 付き 9B ベースライン（0.18）を上回る。

**3.6 構成要素の分析 (p.10)**
- AF の階層融合: 20K ステップのトークナイザ学習で、multi-layer summation (MLS; Singh et al., 2026) と attention pooling に比べ、AF は MLS 比で PSNR +6.27 dB と再構成を大きく改善しつつ、凍結ベースラインに近い意味類似度を保つ。より単純な集約手法は再構成と意味忠実度のトレードオフを示す (p.10, Fig. 8)。
- Block-wise MoT: 同じ AF トークナイザ・DDT 予測器・text-to-image 事前学習条件で MMDiT ベースの flow head (Xie et al., 2025) と比べ、学習を通して GenEval が高い。生成専用パラメータは 891M 対 962M と少ない (p.10, Fig. 9)。
- Fig. 5c では Full MoT と Block-wise MoT の GenEval が学習中ほぼ同等、Fig. 5d では adaLN-single が単純なタイムステップ埋め込み加算より大きく良い、と本文が述べる (p.5–6)。図の数値は読み取れていない。

**付録 B・C の追加評価**

*B.1 理解性能の保持（20 ベンチマーク）(p.19–20)*。評価に使ったベンチマークは本文の 9 種に RealWorldQA, HallusionBench, AI2D, ScienceQA, TextVQA, DocVQA, InfoVQA, MMVP, BLINK, VizWiz, CV-Bench を加えた 20 種（CV-Bench は 2D と 3D が別列）。

**Table 8 AF による理解性能（p.20, Table 8。Avg. Retention20 を含む 4 モデル行を 2 段に分けて転記）**

| Model | SEED | SEED2+ | MME-P | MME-C | MMMU | POPE | MMB | MMStar | HallusionBench | AI2D | ScienceQA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 78.9 | 73.1 | 1716 | 685 | 73.2 | 89.6 | 86.3 | 75.9 | 72.6 | 87.7 | 94.4 |
| Qwen3.5-9B w/ AF | 78.8 | 73.2 | 1716 | 695 | 73.5 | 89.6 | 85.4 | 76.0 | 72.5 | 87.8 | 94.6 |
| Qwen3.5-2B | 75.8 | 65.4 | 1585 | 554 | 57.0 | 89.0 | 74.4 | 68.9 | 66.7 | 81.3 | 82.4 |
| Qwen3.5-2B w/ AF | 75.7 | 65.0 | 1594 | 532 | 55.0 | 88.9 | 73.5 | 66.8 | 66.9 | 80.9 | 81.7 |

| Model | RWQA | OCRBench | TextVQA | DocVQA | InfoVQA | MMVP | BLINK | VizWiz | CV-Bench2D | CV-Bench3D | Avg. Retention20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | 78.2 | 88.1 | 84.3 | 95.6 | 86.9 | 67.3 | 69.3 | 40.0 | 83.0 | 91.1 | 100.0% |
| Qwen3.5-9B w/ AF | 78.7 | 87.3 | 83.9 | 95.6 | 86.6 | 67.3 | 67.9 | 39.9 | 83.3 | 90.6 | 99.8% |
| Qwen3.5-2B | 67.7 | 83.2 | 79.1 | 93.5 | 79.3 | 46.7 | 23.2 | 37.7 | 71.6 | 81.9 | 100.0% |
| Qwen3.5-2B w/ AF | 68.8 | 80.8 | 78.9 | 92.0 | 77.3 | 47.3 | 23.4 | 37.1 | 71.9 | 81.3 | 99.2% |

- 2B では MMMU が 57.0→55.0、MMStar が 68.9→66.8、OCRBench が 83.2→80.8、InfoVQA が 79.3→77.3、DocVQA が 93.5→92.0 と、9B より低下幅が大きい項目がある。
- 論文は Avg. Retention の算出式を明示していない。20 ベンチマークの保持率の単純平均かどうかは、本稿では再計算して確認していない。

*B.2 モデル規模・視覚エンコーダをまたぐ汎用性 (p.20)*。Qwen3.5-2B と SigLIP2（google/siglip2-so400m-patch16-256）に AF を適用。

**Table 9 AF の汎用性（ImageNet 256×256 で再構成を評価。[[wiki/entities/qwen3-5|Qwen3.5]] は元モデル比の理解保持率、SigLIP2 は ImageNet ゼロショット精度）（p.20, Table 9）**

| Model | PSNR↑ | Understanding Retention↑ | Zero-shot Acc.↑ |
|---|---|---|---|
| Qwen3.5-9B | – | 100.0% | – |
| + AF | 32.20 | 99.8% | – |
| Qwen3.5-2B | – | 100.0% | – |
| + AF | 32.33 | 99.2% | – |
| SigLIP2 | – | – | 0.83 |
| + AF | 34.08 | – | 0.83 |

*C.1 AF の追加アブレーション (p.20–21)*

**Table 10 AF の構成要素アブレーション（すべて 20K ステップ学習）（p.20, Table 10）**

| Variant | PSNR↑ | rFID↓ | Sem.↑ |
|---|---|---|---|
| AF (ours) | 26.67 | 2.26 | 0.971 |
| w/o per-layer norm & proj. | 26.36 | 2.77 | 0.964 |
| w/o self-attention | 26.15 | 2.38 | 0.968 |
| w/ attention pooling | 21.92 | 13.12 | 0.953 |

- 層別の正規化・射影を共有版にするか、自己注意を外すと、再構成と意味類似度の両方が悪化する。自己注意と線形プーリングを attention pooling に置き換えるとさらに両指標が下がる (p.20)。
- 再計算した差分（AF との差）: PSNR は −0.31 / −0.52 / −4.75 dB、rFID は +0.51 / +0.12 / +10.86、Sem. は −0.007 / −0.003 / −0.018。

**Table 11 意味教師なしの AF（p.20, Table 11）**

| Method | PSNR↑ | rFID↓ |
|---|---|---|
| AF (ours) | 32.2 | 0.15 |
| AF w/o sem. | 33.7 | 0.13 |

- 意味教師なしの方が再構成は良い（33.7 対 32.2 dB PSNR）が、生成性能は GenEval・WISE-Verified・DPG-Bench のすべてで大きく低い。生成学習に意味教師が重要である (p.20, Fig. 10 は p.21)。Fig. 10 は 50K ステップの text-to-image 学習中の曲線で、数値は読み取れていない。

*エンコーダ層の寄与 (p.20–21, Fig. 11)*: 学習された層間注意は浅・中・深層に分散する (Fig. 11a)。深い層の特徴を取り除くと再構成が悪化し (Fig. 11b)、浅い層の特徴を取り除くと意味類似度が悪化する (Fig. 11c)。したがって階層の各深さが学習表現に寄与する (p.21)。図の数値は読み取れていない。

*C.2 Block-wise MoT 対 Full MoT (p.21–22)*: Full MoT は 31 の VLM 層それぞれに生成ブロックを付ける。両者とも同じ AF トークナイザ、50K ステップの text-to-image 事前学習。

**Table 13 Block-wise MoT 対 Full MoT（50K ステップ一致の生成性能と、denoising のレイテンシ・計算コスト）（p.22, Table 13）**

| Architecture | Blocks | GenEval↑ | WISE-Verified↑ | DPG↑ | Latency/step↓ | Latency/batch↓ | Compute↓ |
|---|---|---|---|---|---|---|---|
| Block-wise MoT | 8 | 0.41 | 0.39 | 72.95 | 16.1 ms | 858 ms | 387.6 TFLOPs |
| Full MoT | 31 | 0.39 | 0.41 | 72.02 | 52.0 ms | 2659 ms | 970.7 TFLOPs |

- Block-wise MoT は GenEval・DPG でわずかに高く、WISE-Verified ではわずかに低い。論文は「同等」と評価する (p.21)。計算量は約 2.5 倍、レイテンシは 3.1 倍削減と述べる (p.22)。再計算: 970.7/387.6 = 2.50、2659/858 = 3.10、step あたりでは 52.0/16.1 = 3.23。

*C.3 計算効率 (p.21–22)*
- AF のオーバーヘッド: AF モジュールと意味プロジェクタが元の視覚処理経路を置き換え、そのパラメータ数は 456.0M から 582.1M（+126.1M）に増える。ピクセルデコーダは別に 475.1M パラメータで、画像再構成に使う (p.21)。
- 800×800 の画像 1 枚と 100 トークンのテキスト生成で測定した結果、エンドツーエンドの理解推論でレイテンシが 2.1%、ピーク GPU メモリが 7.3% 増える (p.21, Table 12)。

**Table 12 AF の推論オーバーヘッド（800×800 画像 1 枚・生成 100 トークン）（p.22, Table 12）**

| Model | Prefill (ms) | Text generation (ms) | Peak memory (GiB) |
|---|---|---|---|
| Qwen3.5-9B | 42.6 | 1837 | 17.7 |
| Qwen3.5-9B w/ AF | 54.9 | 1865 | 19.0 |

- 再計算: prefill は 54.9/42.6 = +28.9%、text generation は +1.5%、合計 (54.9+1865)/(42.6+1837) = +2.1%、ピークメモリ 19.0/17.7 = +7.3%。本文の 2.1% と 7.3% は合計値に対応する。prefill 単独では 28.9% 増える。

### 制約・限界・失敗ケース

論文に独立した Limitations 節はない（p.1–11, 本文は 5 節で結論に至る）。以下は本文・付録から読み取れる範囲の注意点で、論文が「限界」として明言したものではない。
- 理解の保持率は 100% ではなく、9B で 99.8%、2B で 99.2% (p.20, Table 8; Table 9)。2B では MMMU・MMStar・OCRBench・InfoVQA・DocVQA で数ポイントの低下がある (p.20, Table 8)。
- AF は理解側の視覚経路を置き換えるため、パラメータが +126.1M（456.0M → 582.1M）、prefill が 42.6 ms → 54.9 ms に増える (p.21, p.22 Table 12)。
- 意味教師を入れると再構成は少し下がる（33.7 → 32.2 dB PSNR、rFID 0.13 → 0.15）。論文は、生成性能向上のためには意味教師が必要としてこのトレードオフを許容している (p.20, Table 11)。
- DPG は 84.76 で、Seedream 3.0・Qwen-Image・Tuna-2・HYDRA・Show-o2 などに及ばない (p.7, Table 3)。画像編集の Action カテゴリは BAGEL・OmniGen2 より低い (p.8, Table 4)。
- KRIS-Bench では GPT-4o (80.09) と Gemini2.0 (62.41) に及ばない (p.8, Table 6)。WISE-Verified も閉鎖系モデルより低い (p.8, Table 5)。
- Table 3 の GenEval2 は CoT を用いた値（Integral・BAGEL とも §）で、他モデルと推論条件が揃っていない可能性がある (p.7, Table 3)。
- 統制比較・アブレーションは主に 50K ステップの短い text-to-image 事前学習段階のもの（20K ステップのトークナイザ比較を含む）で、最終モデルの学習規模（Table 7 の 350K ステップ SFT など）での検証ではない (p.9–10, p.19)。
- 凍結 VLM は 1 系統（Qwen3.5 の 9B と 2B）のみ。視覚エンコーダの汎用性は SigLIP2 での再構成と ImageNet ゼロショットにとどまり、SigLIP2 での生成実験は報告されていない (p.20, Table 9)。
- 学習データのトークン数・総サンプル数・総学習時間は記載がない (p.19)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 生成専用パラメータ | 0.89B | Integral（Qwen3.5-9B ベース、表では 9.8B） | p.3, p.7 Table 3 |
| rFID / PSNR / SSIM | 0.15 / 32.2 / 0.942 | ImageNet-1k 256×256, Qwen3.5-9B w/ AF | p.4, Table 1 |
| 理解の平均保持率 | 99.8% | 20 ベンチマーク, 9B w/ AF | p.4, Table 2; p.20, Table 8 |
| 理解の平均保持率（2B） | 99.2% | 20 ベンチマーク, 2B w/ AF | p.20, Table 8 |
| GenEval | 0.88 | Integral（BAGEL 0.82, Tuna-2 0.87） | p.7, Table 3 |
| GenEval2 | 39.56§ | CoT 推論あり（BAGEL 23.1§） | p.7, Table 3 |
| GenEval++ | 0.743 | Integral（BAGEL 0.371） | p.7, Table 3 |
| DPG | 84.76 | Integral | p.7, Table 3 |
| ImgEdit-Bench Overall | 3.50 | GPT-4.1 評価（BAGEL 3.20, OmniGen2 3.43） | p.8, Table 4 |
| WISE-Verified Overall | 0.556 / 0.7877 | CoT なし / あり（BAGEL 0.352 / 0.628） | p.8, Table 5 |
| KRIS-Bench Overall | 60.79 | GPT-4o 評価（BAGEL 56.40） | p.8, Table 6 |
| GenEval（統制, 50K） | 0.41 対 0.18 | AF 対 FLUX.1-VAE | p.9 |
| GenEval（統制, 50K） | 0.41 対 0.31 | AF 対 SigLIP2-AF | p.9 |
| VLM 条件付けの利得 | +0.13 対 +0.01 | AF 対 FLUX.1-VAE の GenEval | p.9 |
| GenEval（2B, 50K） | 0.26 | Qwen3.5-2B + AF（9B + FLUX.1-VAE は 0.18） | p.9 |
| AF の PSNR 改善 | +6.27 dB | MLS 比, 20K ステップ | p.10 |
| 生成専用パラメータ比較 | 891M 対 962M | Block-wise MoT 対 MMDiT | p.10 |
| 推論計算量 | 387.6 対 970.7 TFLOPs | Block-wise MoT 対 Full MoT | p.22, Table 13 |
| AF の推論オーバーヘッド | レイテンシ +2.1%, メモリ +7.3% | 800×800 画像, 100 トークン生成 | p.21, Table 12 |

## 未収録数値と理由

- 参考文献の年号・arXiv 番号・ページ番号・巻号 (p.11–17): 研究内容ではない書誌情報のため。
- 図中の曲線値（Fig. 1, 3, 5c-d, 6, 7, 8, 9, 10, 11 の軸値・点の値）: OCR 対象外で、本文が明記した終点値（0.41, 0.18, 0.31, 0.26, +6.27 dB など）以外は読み取っていない。主結果は表と本文に載っており、図は補助である。
- 著者の連絡先・プロジェクト URL の一部・謝辞の氏名 (p.1, p.11): 研究内容ではないため（プロジェクトページ URL は Citation に記載）。
- Table 3 のベースライン各行の引用年（Liu et al., 2023 など）: 比較対象の識別用で、研究値ではないため行名として省略した（表の数値は全行転記）。

## What it changes in the wiki

- 統一マルチモーダルモデル（UMM）の設計軸に「理解・生成で視覚表現を共有するか」「事前学習 VLM を凍結して生成を後付けするか」を追加する材料になる。既存の VLM 接続型（MetaQuery・BLIP3-o・OmniGen2）と、MoT で全層に生成エキスパートを持つ BAGEL との対比点が数値で得られる。
- 視覚トークナイザの「意味と再構成のトレードオフ」に対する別の説明（propagation bottleneck）と、凍結エンコーダ階層の融合という解を、concept ページの Variants / Critiques に追記できる。
- Qwen3.5 系（9B・2B）を凍結ベースにした VLM 学習事例として、Qwen 系の entity ページから参照できる（Curator の重点である中華系モデルの最新動向の周辺情報）。
- 生成専用パラメータ 0.89B で BAGEL（約 7B の生成専用パラメータ）を GenEval で上回るという比較は、「統一モデルでの生成専用容量の最小化」に関する thread の根拠になる。ただし図表の多くは 50K ステップの統制比較で、最終モデル規模での検証ではない点を併記する。
- 具体的な更新候補は writer-notes を参照。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/entities/qwen3-5]] — 凍結ベース VLM（9B・2B）
- [[wiki/concepts/flow-matching]] — 生成目的関数
- [[wiki/concepts/autoencoder]] / [[wiki/concepts/variational-autoencoder]] — 視覚トークナイザ（AF は変分ボトルネック付き）
- [[wiki/concepts/latent-diffusion-model]] / [[wiki/concepts/diffusion-model]] — 比較対象の生成潜在（FLUX.1-VAE など）
- [[wiki/entities/flux]] — FLUX.1-VAE・FLUX.2-dev の比較対象

> Full text: [[raw/papers/Let_Vision_Language_Models_Generate_Images_through_Their_Representations]]
