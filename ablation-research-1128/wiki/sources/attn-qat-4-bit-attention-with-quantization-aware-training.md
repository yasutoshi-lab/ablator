---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Attn_QAT_4_Bit_Attention_With_Quantization_Aware_Training.pdf
sidecar: raw/papers/Attn_QAT_4_Bit_Attention_With_Quantization_Aware_Training.md
tags: [paper, quantization, attention, fp4, nvfp4, qat, flash-attention, diffusion, blackwell]
confidence: high
---

# Attn-QAT: 4-Bit Attention With Quantization-Aware Training

## Citation

- **タイトル**: Attn-QAT: 4-Bit Attention With Quantization-Aware Training
- **著者**: Peiyuan Zhang*, Matthew Noto*, Wenxuan Tan*（*は同等貢献）, Chengquan Jiang, Will Lin, Wei Zhou, Hao Zhang（UC San Diego / Stanford University / University of Wisconsin-Madison / 独立研究者 / Georgia Institute of Technology。連絡先は Hao Zhang）(p.1)
- **発表**: 2026 / Proceedings of the 43rd International Conference on Machine Learning, Seoul, PMLR 306, 2026 (p.1)。PDF の透かしは arXiv:2603.00040v3 [cs.LG] 9 Aug 2026（PDF 1 ページ目の機械抽出）
- **arXiv**: 2603.00040
- **URL**: https://arxiv.org/abs/2603.00040
- **OCR・直読の記録**: OCR は GLM-OCR のレイアウトモード（19 ページ）。p.6 の Table 1/2 は PDF 原本のページ画像と `pdftotext -layout` で照合し、OCR の値と全セルが一致した（補正なし）。Table 3/4（p.8）も `pdftotext -layout` と一致を確認。図内のグラフ値（Figure 3・5・6）は読んでいない。

## Summary

FP4（NVFP4）による attention の 4-bit 化は、FP4 の値域の狭さと attention 活性の裾の重さから品質が落ちやすい。この論文は attention に対する 4-bit 量子化を意識した学習（QAT）を体系的に調べた最初の研究だと主張する (p.1)。[[wiki/concepts/flash-attention|FlashAttention]] 型の backward に FP4 forward を単純に組み合わせると学習が不安定になる。そこで安定化の条件を 2 つ特定した (p.1)。1 つ目は backward での P の再計算を forward と同じ低精度で行うこと。2 つ目は FA の勾配計算が暗黙に仮定する精度の一致を回復するため、forward で高精度出力 O' を併せて計算して backward の勾配計算にだけ使うこと。

Wan 2.1 14B の VBench Overall Quality は BF16 0.8335、FP4 0.7968、SageAttention3 0.8203、Attn-QAT 0.8279 (p.6, Table 1)。1.3B では BF16 0.8267、FP4 0.7785、SageAttention3 0.7834、Attn-QAT 0.8252 (p.6, Table 2)。外れ値緩和（Q/K smoothing・P の 2 段量子化）は不要という結論になっている (p.6)。LLM（Qwen3-14B・Llama 3.1-70B）の継続事前学習と SFT でも劣化の多くを回復する (p.8, Table 3, Table 4) が、Llama 3.1-70B は BF16 に完全には届かない (p.6)。カーネルは RTX 5090 で SageAttention3 比 1.1x〜1.5x (p.7)、GB300 で BF16 FA4 比 最大 1.74x (p.5, p.8)。

## Key claims

### 何が新しいか（核心）

- attention 演算そのものを対象にした 4-bit QAT の最初の体系的研究だという主張。従来の QAT は線形層・畳み込み層が中心で、FlashAttention のような融合カーネル（再計算ベースの backward）との相互作用で生じる不安定性は調べられていない、と関連研究節で述べる (p.9)。
- 「ドロップイン」QAT（forward を FP4、backward は FA の BF16 カーネルを流用）は勾配爆発を起こす (p.2, p.7)。
- 安定化の 2 原則（p.1, p.2）:
  1. backward での attention 確率 P の再計算を forward と同じ低精度（fake [[wiki/concepts/quantization|quantization]]）にそろえる。
  2. FA が backward で使う恒等式 P_i^T dP_i = dO_i^T O_i は forward と backward の精度が同じときだけ成り立つ。FP4 forward では崩れるため、forward で低精度の出力 O と高精度の出力 O' を両方計算し、O' を勾配計算専用に保存する。
- SageAttention3 が使う外れ値緩和の工夫（Q/K smoothing、P の 2 段量子化）を使わず、最も単純な NVFP4 attention で品質を回復できると示した。これにより前処理が減り、推論カーネルが速くなる (p.2, p.7)。
- 学習用 Triton カーネル（forward・backward）、RTX 5090 向け FP4 推論 [[wiki/concepts/cuda|CUDA]] カーネル（SageAttention3 を微修正）、B200/B300 向け CuTe-DSL の FP4 attention カーネル（FlashAttention-4 の拡張）を実装し公開済みと述べる (p.2, p.4, p.5, p.9)。

### 手法

**NVFP4 とブロックスケール量子化 (p.2)**

- MXFP4 は 32 要素ブロックで E8M0 のスケールを共有する。NVFP4 は同じ微小スケーリングの考えで、ブロックを 16 に小さくし E4M3 スケールを使う。本論文は Zhang et al. (2025) に従い全ての FP4 演算に NVFP4 を使う (p.2)。
- 量子化 φ は、16 要素ブロック X_ij（1×16）ごとに s_ij = max(|X_ij|)/6 を計算し、X_ij/s_ij を最近傍の FP4 表現値に丸める（式 (1)）。逆量子化 φ^-1 は s_ij を掛ける（式 (2)）(p.2)。FP4 の値は 15 種のみ（p.1）。
- Blackwell は NVFP4 行列積を専用命令で持つ（FP4MM, 式 (3)）(p.2)。これは「φ^-1(φ(A)) と φ^-1(φ(B)) の BF16 行列積」と等価で、φ^-1(φ(·)) を fake quantization と呼ぶ（式 (6)）(p.3)。

**SageAttention3 (p.2〜p.3)**

- 学習不要の NVFP4 attention。QK^T の外れ値対策として Q・K からブロック内のトークン平均を引く smoothing（式 (4)(5)）を行う。
- [[wiki/concepts/softmax|softmax]] 出力 P は [0,1] で NVFP4 の値域を使い切れないため、行ごとに [0, 448×6] へ再スケールしてから FP4 量子化する（448 は FP8e4m3 スケールの最大値、6 は FP4e2m1 の最大値）。これが「2 段量子化（two-level quant）」である。

**QAT の枠組み (p.3)**

- QAT は、matmul の入力すべてに fake quantization を適用した高精度 forward と、straight-through estimator（STE）による高精度 backward で構成する。勾配は dA ≈ BF16MM(dC, φ^-1(φ(B))^T)、dB ≈ BF16MM(φ^-1(φ(A))^T, dC)（式 (7)）。
- attention では 2 つの matmul（S=QK^T、O=PV）に対し、前者は Q と K、後者は P と V に fake quantization をかける (p.3)。

**Attn-QAT のアルゴリズム (p.3〜p.4)**

- Algorithm 1（推論 forward）: Q, K, V を NVFP4 に量子化し、タイルごとに FP4MM で S を計算、オンライン softmax（m, l, α）で P~ を作り、P~ を NVFP4 に量子化して FP4MM で V と掛ける (p.3)。
- Algorithm 2（学習 forward）: Q^F, K^F, V^F = φ^-1(φ(·)) を最初に作る。タイルごとに S = Q^F K^F^T/√d、P~ = exp(S − m_new)、P~^F = φ^-1(φ(P~))。O_i は diag(α)O_i + P~^F V^F で更新し、これに加えて高精度出力 O'_i を diag(α)O'_i + P~ V^F で更新する。戻り値は O, L, O' (p.3)。
- Algorithm 3（backward）: D = rowsum(dO ⊙ O')（高精度 O' を使う）。各タイルで S を Q^F K^F から再計算し、P = exp(S − L_i)、続いて P^F = φ^-1(φ(P))（forward と同じ低精度で再計算、line 11）。dV += (P^F)^T dO、dP = dO V^F^T、dS = P ⊙ (dP − D)/√d、dQ += dS K^F、dK += dS^T Q^F (p.4)。
- P の精度合わせ: FA は P を保存せず L から backward で再計算するため、この再計算は forward の数値精度と厳密に合わせる必要がある。backward の再計算 P に fake quantization を入れる (p.4)。
- 高精度 O の必要性: softmax は FP32 で動かすため、dS の計算には FP32 の P を使う（P^F ではない）(p.4)。スカラー項 P_i^T dP_i を全行の P から求めると系列長に対して二乗のメモリになる。FA は恒等式 P_i^T dP_i = Σ_j P_ij dO_i^T V_j^F = dO_i^T O_i（式 (9)）で線形メモリを実現する。最後の等号は O_i = Σ_j P_ij V_j^F を前提にするが、FP4 forward の O_i は Σ_j P^F_ij V_j^F であり成り立たない。そこで O'_i = Σ_j P_ij V_j^F を forward で併せて計算し、dO_i^T O'_i = P_i^T dP_i を得るためだけに使う (p.4)。

**学習・推論カーネル (p.4)**

- 学習カーネルは Triton のリファレンス attention カーネル（Tillet et al., 2019）を拡張し、Algorithm 2/3 の位置に fake quantization を挿入する。Blackwell ではインライン PTX の `cvt.rn.satfinite.e2m1x2.f32` と `cvt.rn.f16x2.e2m1x2` を使い、非 Blackwell GPU ではビット演算で NVFP4 をエミュレートする。そのため Triton 対応の [[wiki/entities/nvidia|NVIDIA]] GPU で動作する。
- RTX 5090 の推論は CUDA カーネル（SageAttention3 の CUDA 実装を微修正）。拡散モデルの推論に使う。LLM 評価では [[wiki/concepts/vllm|vLLM]] の Triton paged-attention を NVFP4 fake quantization に対応させて使う。

**B200/B300 カーネル (p.5)**

- CuTe-DSL で FA4 を拡張し、Attn-QAT の forward 経路に合わせる。加えて、QK^T と PV の GEMM で NVFP4/MXFP8 のブロックスケールと FP8 の tcgen05.mma を混ぜて使える。
- softmax のボトルネック回避: FP4 Tensor Core は単体 GEMM で BF16 の最大 4 倍の算術強度だが、B200 では block-scaled QK で BF16 FA4 比 最大 1.3x にとどまり、PV も量子化すると BF16 より遅くなる。原因は H100 → B200 で MMA スループットがほぼ 2 倍になる一方、MUFU.EX2（exp）のスループットが変わらず、attention が GEMM 律速から softmax と GEMM の複合律速に移るため。P をその場で量子化するにはブロックスケールの計算が softmax ワープグループ内で必要になり、クリティカルパスが延びる。そのため B200 で速くなるのは block-scaled QK と BF16 または FP8 PV の組み合わせだけ (p.5)。
- B300 は exp スループットが 2 倍になるため、NVFP4 QK + FP8 PV で BF16 FA4 比 最大 1.74x（2x にわずかに届かないのは行 max の取得・減算などの CUDA コア演算のため）(p.5)。Rubin は B200 より GEMM TFLOPS が増え exp は B300 と同じ見込みで、FP16 exp を使えば B300 の 2 倍になる。そのため同構成で BF16 比約 2x を見込む（著者の予想）(p.5)。
- TMEM overlap schedule: FA4 は TMEM を、QK スコアタイル 2 つ（S1, S2）と部分出力タイル 2 つ（O1, O2）で使い切る。block-scaled QK・PV はそれぞれ 2 つのスケール係数（sf_qk1, sf_qk2, sf_pv1, sf_pv2）を TMEM に置く必要がある。そこで S2 を sf_qk1 に、S1 を sf_qk2 に再利用し、sf_pv1・sf_pv2 は対応する QK GEMM の完了後に読み込む時分割を行う (p.5)。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 拡散モデル | Wan-2.1 の 1.3B・14B | (p.5) |
| LLM | Qwen3-14B、Llama 3.1-70B | (p.5) |
| 比較する attention | (i) BF16 attention、(ii) 学習なしの NVFP4 attention、(iii) SageAttention3（外れ値緩和付き） | (p.5) |
| LLM から SageAttention3 を除外した理由 | OSS カーネルが causal attention で大きな数値誤差を示し精度が劣化するため | (p.5) |
| 非 attention 部分 | すべて高精度のまま | (p.5) |
| Wan 1.3B の学習データ | Wan-2.1-14B で生成した合成 latent、81K 例、480P | (p.5) |
| Wan 14B の学習データ | 同じく合成 latent、13K 例、720P | (p.5) |
| 動画評価 | VBench の全サブカテゴリ。プロンプト拡張に Qwen2.5-3B-Instruct（VBench GitHub の手順どおり）。加えて VBench から無作為抽出した 99 プロンプトの盲検人手評価 | (p.5) |
| LLM 継続事前学習 | 基盤モデルを C4 で継続事前学習（英語サブセットの 10% シャード）。WikiText・HellaSwag・PIQA・WinoGrande・ARC-C を lm-eval-harness で評価 | (p.5, p.18) |
| LLM SFT | Dolci-Instruct（Dolci-Instruct-SFT）で BF16 attention と Attn-QAT を比較。MMLU-Redux・GPQA-Diamond・MATH-500・GSM8K・IFEval を EvalScope と vLLM で評価 | (p.5, p.18) |

**拡散モデルの学習詳細 (p.18, Appendix C.1)**

| 項目 | Wan-2.1-1.3B | Wan-2.1-14B |
|---|---|---|
| 計算資源 | GB200 NVL72 上の B200 ×16 | H200 ×64（共有クラスタの 8 ノード×8） |
| 並列化 | データ並列 16 グループ。メモリ対策に full gradient checkpointing | HSDP（replication 8 ノード間 × sharding 8 ノード内）＋ Ulysses 系列並列 2 グループ |
| 精度 | bf16 混合精度 | 同左 |
| global batch size | 16 | 32（当初 64 を試みたが OOM のため） |
| オプティマイザ | AdamW（β1=0.9, β2=0.999）、学習率 1×10^-6、weight decay 0.01 | 同左 |
| 損失 | 標準の rectified flow matching loss | 同左 |
| ステップ数・時間 | 4000 ステップ（約 12.5 時間）。検証動画の品質が約 3000 ステップで良かったため 3000 ステップのチェックポイントを推論に使用 | 400 ステップ（1 日） |

- SageAttention3 + BF16 backward で Wan-2.1-1.3B をファインチューニングする予備実験は RTX 5090 ×4、勾配累積 16 ステップ、Ulysses 系列並列＋データ並列で実行し、最初の検証段階の約 200 ステップで OOM となった。他のハイパーパラメータは 1.3B の通常の学習ジョブと同じ (p.18)。
- Attn-QAT は fake quantized の Q, K, V と高精度 O の追加バッファを保持する必要があり、OOM を避けるため full gradient checkpointing を使った (p.18)。

**LLM の学習詳細 (p.18〜p.19, Appendix C.2)**

| 項目 | 継続事前学習 | SFT |
|---|---|---|
| 計算資源 | B200 ×4（bf16 混合精度） | B200 ×4（bf16 混合精度） |
| Qwen3-14B | 最大系列長 8192、per-device batch 4、最大 2000 最適化ステップ | 最大系列長 8192、per-device batch 8、勾配累積 4（論文は「global batch size 128 tokens per step」と記載）。1 エポック、最大 2000 ステップ |
| Llama 3.1-70B | per-device batch 1、勾配累積 2、4000 ステップ。トークン埋め込みと出力層を shard してメモリ削減 | 系列長 4096、per-device batch 2、勾配累積 4。1 エポック、最大 2000 ステップ。activation offloading 併用 |
| 共通 | AdamW、学習率 5×10^-6、activation checkpointing | 同左 |

- LLM 実験はハイパーパラメータ調整なし。最大の run は B200 ×4 で約 6 時間 (p.18)。
- 継続事前学習では、BF16 attention・学習なしの FP4 attention・Attn-QAT を同一の最適化設定で比較した (p.18)。
- 注: SFT の「128」は per-device 8 × 勾配累積 4 × GPU 4 = 128 に一致するのでシーケンス数と推測されるが、論文表記は tokens である（推測）。

**学習オーバーヘッド (p.18)**

- forward で追加の高精度 attention 出力 O' を計算するため、forward の FLOPs が約 50% 増える。backward の漸近的な計算量は標準 attention 学習と同じ。推論は低精度の O だけを使うので追加 FLOPs はない。
- メモリは O' と fake quantized の Q, K, V バッファの保持により、attention 部分で約 25% 増える。
- 実測のウォールクロックは実験により約 1.2x〜2x の学習低速化。QAT は短い後学習ステージにのみ適用するので、事前学習全体に比べて小さいと著者は位置づける。

### 主結果

**拡散モデル: Table 1（Wan 2.1 14B, VBench）。Exp.1〜3 は学習なしの推論ベースライン、Exp.4 が Attn-QAT（追加学習が必要）**

| Exp. | Wan 2.1 14B | Imaging Quality | Aesthetic Quality | Subject Consistency | Background Consistency | Temporal Flickering | Motion Smoothness | Dynamic Degree | Overall Quality |
|---|---|---|---|---|---|---|---|---|---|
| 1 | BF16 | 0.6869 | 0.6692 | 0.9572 | 0.9635 | 0.9759 | 0.9878 | 0.5193 | 0.8335 |
| 2 | FP4 | 0.6324 | 0.6271 | 0.9412 | 0.9548 | 0.9783 | 0.9855 | 0.2983 | 0.7968 |
| 3 | SageAttention3 | 0.6604 | 0.6510 | 0.9517 | 0.9584 | 0.9758 | 0.9862 | 0.4751 | 0.8203 |
| 4 | Attn-QAT | 0.6745 | 0.6712 | 0.9685 | 0.9716 | 0.9828 | 0.9902 | 0.3646 | 0.8279 |

（p.6, Table 1。PDF 原本のページ画像と pdftotext -layout で全セルを照合済み。Exp.4 は原本で太字区切り行）

- Overall Quality の BF16 との差（再計算）: FP4 −0.0367、SageAttention3 −0.0132、Attn-QAT −0.0056。
- 本文は「Attn-QAT は BF16 並みに回復し SageAttention3 を上回る」と述べる (p.6)。ただし表では Dynamic Degree が BF16 0.5193 に対し Attn-QAT 0.3646、SageAttention3 は 0.4751 で、この指標では SageAttention3 のほうが BF16 に近い。Imaging Quality も BF16 0.6869 に対し Attn-QAT 0.6745 と届いていない。Aesthetic・Subject・Background・Temporal Flickering・Motion Smoothness では Attn-QAT が BF16 を上回る (p.6, Table 1)（再計算による観察）。

**拡散モデル: Table 2（Wan 2.1 1.3B, VBench）。Exp.1〜3 は学習なし、Exp.4〜8 は Attn-QAT（追加学習）**

| Exp. | Wan 2.1 1.3B | Imaging Quality | Aesthetic Quality | Subject Consistency | Background Consistency | Temporal Flickering | Motion Smoothness | Dynamic Degree | Overall Quality |
|---|---|---|---|---|---|---|---|---|---|
| 1 | BF16 | 0.6728 | 0.6657 | 0.9647 | 0.9646 | 0.9832 | 0.9897 | 0.3923 | 0.8267 |
| 2 | FP4 | 0.5592 | 0.6109 | 0.9601 | 0.9605 | 0.9854 | 0.9892 | 0.1160 | 0.7785 |
| 3 | SageAttention3 | 0.5507 | 0.6163 | 0.9583 | 0.9582 | 0.9836 | 0.9886 | 0.2099 | 0.7834 |
| 4 | Attn-QAT | 0.6775 | 0.6764 | 0.9709 | 0.9706 | 0.9839 | 0.9902 | 0.3039 | 0.8252 |
| 5 | + SmoothK | 0.6738 | 0.6699 | 0.9664 | 0.9676 | 0.9811 | 0.9887 | 0.3425 | 0.8232 |
| 6 | + Two-level quant P | 0.6801 | 0.6782 | 0.9749 | 0.9749 | 0.9867 | 0.9918 | 0.2541 | 0.8257 |
| 7 | – High prec. O in BWD | 0.5660 | 0.4373 | 0.8709 | 0.9384 | 0.9761 | 0.9827 | 0.0331 | 0.7185 |
| 8 | – Fake quantization of P in BWD | 0.6837 | 0.6798 | 0.9727 | 0.9729 | 0.9851 | 0.9912 | 0.2652 | 0.8254 |

（p.6, Table 2。PDF 原本のページ画像と pdftotext -layout で全セルを照合済み。原本では Exp.1〜3 と Exp.4〜8 の間に区切り線がある。Exp.5・6 の「+」は Exp.4 に加える、Exp.7・8 の「–」は Exp.4 から外す意味）

- Overall Quality の BF16 との差（再計算）: FP4 −0.0482、SageAttention3 −0.0433、Attn-QAT −0.0015、+SmoothK −0.0035、+Two-level quant P −0.0010、−High prec. O −0.1082、−Fake quant P −0.0013。
- 1.3B では Imaging Quality が FP4 0.5592・SageAttention3 0.5507 まで大きく落ち、Attn-QAT 0.6775 は BF16 0.6728 を上回る (p.6, Table 2)。

**人手評価（Figure 2, p.6）**: Wan 2.1 14B・VBench から無作為抽出した 99 プロンプトでの Attn-QAT 対 BF16 attention の盲検 Win-Tie-Lose。図の帯グラフに 16・64・19 と表示され（合計 99）、ページ画像上の凡例はなく、タイトルの Win-Tie-Lose の順に左から読むと Win 16・Tie 64・Lose 19 になる（この順序の読みは推測）。本文は「Attn-QAT の出力は BF16 と同等と評価された」とだけ述べる (p.6)。

**LLM 継続事前学習: Table 4（C4 での継続事前学習）。WikiText のみ小さいほど良い**

| Exp. | Model | Precision | MMLU | WinoGrande | ARC-c | HellaSwag | PIQA | WikiText↓ |
|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3-14B | BF16 | 0.8044 | 0.7403 | 0.5922 | 0.8140 | 0.8215 | 0.5700 |
| 2 | Qwen3-14B | FP4 | 0.7965 | 0.7214 | 0.5734 | 0.8050 | 0.8052 | 0.5763 |
| 3 | Qwen3-14B | Attn-QAT | 0.7984 | 0.7585 | 0.6084 | 0.8034 | 0.8188 | 0.5778 |
| 4 | Llama 3.1-70B | BF16 | 0.7881 | 0.8161 | 0.6135 | 0.8575 | 0.8422 | 0.2838 |
| 5 | Llama 3.1-70B | FP4 | 0.7577 | 0.7656 | 0.6015 | 0.8463 | 0.8308 | 0.3275 |
| 6 | Llama 3.1-70B | Attn-QAT | 0.7773 | 0.7940 | 0.6153 | 0.8557 | 0.8351 | 0.3076 |

（p.8, Table 4。pdftotext -layout で全セルを照合済み）

- BF16 との差（再計算, MMLU / WinoGrande / ARC-c / HellaSwag / PIQA / WikiText）: Qwen3-14B FP4 −0.0079 / −0.0189 / −0.0188 / −0.0090 / −0.0163 / +0.0063、Qwen3-14B Attn-QAT −0.0060 / +0.0182 / +0.0162 / −0.0106 / −0.0027 / +0.0078。Llama 3.1-70B FP4 −0.0304 / −0.0505 / −0.0120 / −0.0112 / −0.0114 / +0.0437、Llama 3.1-70B Attn-QAT −0.0108 / −0.0221 / +0.0018 / −0.0018 / −0.0071 / +0.0238。
- 本文: Qwen3-14B は BF16 近傍まで戻り WinoGrande と ARC-c は BF16 を上回る。Llama 3.1-70B は部分的な回復にとどまり BF16 に届かない。著者はこの差を 70B の学習予算の少なさとハイパーパラメータ未調整（ハードウェア制約）に帰し、長く学習すれば縮まる可能性を示唆する (p.6)。
- 表から読み取れる点（再計算による観察）: Qwen3-14B の HellaSwag は Attn-QAT 0.8034 が FP4 0.8050 より低く、WikiText も Attn-QAT 0.5778 が FP4 0.5763 より悪い。Qwen3-14B の MMLU の回復は FP4 0.7965 → 0.7984 とわずか。論文は WikiText の指標（[[wiki/concepts/perplexity|perplexity]] か否か）を明記していない。

**LLM SFT: Table 3（Dolci-Instruct で BF16 attention と Attn-QAT を比較）**

| Exp | Model | Precision | MMLU-Redux | IFeval | GPQA-Diamond | MATH-500 | GSM8K |
|---|---|---|---|---|---|---|---|
| 1 | Qwen3-14B | BF16 | 0.8316 | 0.7107 | 0.4495 | 0.8060 | 0.9295 |
| 2 | Qwen3-14B | FP4 w. Attn-QAT | 0.8392 | 0.7306 | 0.4394 | 0.7840 | 0.9098 |
| 3 | Llama 3.1-70B | BF16 | 0.7928 | 0.8637 | 0.4091 | 0.5300 | 0.8840 |
| 4 | Llama 3.1-70B | FP4 w. Attn-QAT | 0.7823 | 0.8532 | 0.3838 | 0.5120 | 0.8673 |

（p.8, Table 3。pdftotext -layout で全セルを照合済み）

- BF16 との差（再計算, MMLU-Redux / IFeval / GPQA-Diamond / MATH-500 / GSM8K）: Qwen3-14B +0.0076 / +0.0199 / −0.0101 / −0.0220 / −0.0197、Llama 3.1-70B −0.0105 / −0.0105 / −0.0253 / −0.0180 / −0.0167。
- 本文は Qwen3-14B について「ほぼ同一の性能」と述べる (p.6, p.7)。表では MATH-500 −0.0220・GSM8K −0.0197 と数ポイント弱の差があり、MMLU-Redux と IFeval は上回る。Llama 3.1-70B は全 5 指標で BF16 より低く、本文も「小さな差」とする (p.7)。Attn-QAT の学習損失は BF16 より少し高い (p.7, Figure 3(c))。
- 結論として、SFT 時に BF16 attention の代わりにそのまま Attn-QAT を使え、SFT の前に専用の QAT ステージを置く必要はないと述べる (p.7)。

**学習と推論の不一致（train-test mismatch）の検証 (p.7, Figure 4)**: 学習時は BF16 で FP4 を fake quantization としてエミュレートし、推論は実 FP4 GEMM を使うため、不一致が起こりうる。同一プロンプトで、学習カーネルの Triton forward（fake quant＋BF16 GEMM＋FP4 エミュレーション）と CUDA 推論カーネル（実 FP4 量子化＋FP4 GEMM）を比較し、生成動画が視覚的に区別できないほど近いことを示した。定量値は示していない。

**カーネルスループット**

- RTX 5090（Figure 5）: FlashAttention2 および SageAttention3 と比較。head dim 128（上）と 64（下）、バッチ 16、attention head 16、いずれもエンドツーエンドのスループット。Attn-QAT は SageAttention3 比 約 1.1x〜1.5x（SmoothQK と P の 2 段量子化を省くため）。主因は Q と K の前処理オーバーヘッドの低減で、P の量子化の簡素化によるカーネル単位の追加高速化は観測していない (p.7, p.8)。比較条件の注記: SageAttention3 の評価と異なり、入力前処理（smoothing と量子化）の遅延を含めて計測している (p.8)。図内の個々の値は読んでいない。
- B200（Figure 6）: CuTe-DSL の FP4 カーネル（block-scaled の NVFP4 または MXFP8 の QK と、BF16 または FP8 の PV を組み合わせる）。NVFP4+FP8 のピークは (b=1, s=32768, h=32, d=128) で 2026 TFLOPS、BF16 FA4 比 1.31x。MXFP8+FP8 のピークは 1953 TFLOPS。QK GEMM を 1/2 や 1/4 にしても softmax 律速では効かないが、NVFP4 QK のほうが発行命令数が半減するため MXFP8 より速い (p.8)。
- B300/GB300: exp スループットが倍になるため、同じ NVFP4+FP8 構成が 2677 TFLOPS、BF16 FA4 比 1.74x（Figure 6: 32K, h=24）(p.8, p.9)。

**精度（B200 での BF16 参照との誤差、Appendix B.3）**: Table 7 は cosine 類似度 / 最大絶対差 / 平均絶対差で、BF16 の flash_attn_func を基準にする（NVFP4 は FlashInfer のブロックスケール、MXFP8 は torch の FP8 と E8M0）。すべての構成で cosine 類似度が約 0.99 (p.17)。

| Config (b,s,h,d) | NVFP4+BF16 | NVFP4+FP8 | MXFP8+FP8 |
|---|---|---|---|
| (1,256,16,128) | .9910/.1562/.0106 | .9904/.1475/.0109 | .9986/.0605/.0042 |
| (1,1024,16,128) | .9908/.1846/.0055 | .9901/.2119/.0057 | .9986/.0459/.0022 |
| (4,4096,16,128) | .9906/.0445/.0028 | .9899/.0432/.0029 | .9985/.0215/.0011 |
| (1,32768,16,128) | .9904/.0112/.0010 | .9897/.0122/.0010 | .9985/.0057/.0004 |
| (4,4096,32,128) | .9905/.0605/.0028 | .9898/.0713/.0029 | .9985/.0225/.0011 |
| (1,4096,12,128) | .9906/.0674/.0028 | .9899/.0771/.0029 | .9985/.0146/.0011 |
| (1,32768,12,128) | .9903/.0175/.0010 | .9896/.0194/.0010 | .9985/.0042/.0004 |
| (1,4096,24,128) | .9905/.0586/.0028 | .9898/.0645/.0029 | .9985/.0215/.0011 |
| (1,32768,24,128) | .9905/.0115/.0010 | .9899/.0142/.0010 | .9985/.0046/.0004 |
| (1,32768,24,64) | .9899/.0215/.0010 | .9892/.0223/.0011 | N/A* |

（p.17, Table 7）脚注: * d=64 は、atom_k 次元のタイルが 4 未満のため CuTe-DSL の TMA コード生成器がまだ対応していない (p.17)。

**B200 の NVFP4 block-scaled PV と BF16 PV の遅延（Appendix B.2, Table 6）**

| Config (b,s,h,d) | NVFP4 PV (ms) | BF16 PV (ms) | Ratio |
|---|---|---|---|
| (1,256,16,128) | 0.028 | 0.039 | 1.42× |
| (1,1024,16,128) | 0.027 | 0.041 | 1.52× |
| (4,4096,16,128) | 1.287 | 1.217 | 0.95× |
| (1,4096,12,128) | 0.435 | 0.336 | 0.77× |
| (1,32768,12,128) | 13.693 | 12.775 | 0.93× |
| (1,4096,24,128) | 0.538 | 0.486 | 0.90× |
| (1,32768,24,128) | 27.053 | 22.617 | 0.84× |

（p.17, Table 6。Ratio は BF16 PV ÷ NVFP4 PV に一致する（再計算で確認）。1.0 未満が NVFP4 PV のほうが遅い。系列長が短い 2 構成では速く、長い系列では BF16 より遅い）

**GPU ハードウェアの進化（Appendix B.2, Table 5）**

| Spec | A100 (SXM4) | H100 (SXM5) | B200 (HGX) | B300/GB300 | Rubin |
|---|---|---|---|---|---|
| Architecture | Ampere | Hopper | Blackwell | Blackwell Ultra | Rubin |
| Year | 2020 | 2022 | 2024 | 2025 | 2026 |
| Die config | 1 die, 826mm2 | 1 die, 814mm2 | 2×800mm2 | 2×800mm2 | 2×reticle+2I/O |
| Transistors | 54.2B | 80B | 208B | 208B | 336B |
| TDP | 400W | 700W | 1,000W | 1,100W/1,400W | ~1,800W |
| SMs (enabled) | 108 | 132 | 148 | 160 | 224 |
| CUDA cores (FP32) | 6,912 | 16,896 | 18,944 | 20,480 | TBD |
| BF16 Tensor TFLOPS (dense) | 312 | 989 | 2,250 | ~2,500 | 4PFLOPS‡ |
| FP8 Tensor TFLOPS (dense) | — | 1,979 | 4,500 | 5,000 | 17.5PFLOPS‡ |
| FP4 Tensor PFLOPS (dense) | — | — | 9.0 | 14-15 | 50/35PFLOPS‡ |
| Registers/SM | 64K×32b | 64K×32b | 64K×32b | 64K×32b | 64K×32b |
| TMEM/SM | — | — | 256KB | 256KB | 256KB+ |
| Shared mem/SM (max) | 164KB | 228KB | 228KB | 228KB | TBD |
| MUFU.EX2 ops/clk/SM | 16 | 16 | 16 | 32 | 32/64† |

（p.17, Table 5）脚注: † Rubin の MUFU.EX2 ops/clk/SM は NVIDIA Vera Rubin プラットフォームのブログによる。TBD は未公表。‡ Rubin の BF16・FP8・NVFP4 の dense Tensor スループット（GPU あたり）は NVIDIA Vera Rubin NVL72 仕様による。NVFP4 の 50/35 PFLOPS はそれぞれ推論ピークと学習ピーク (p.17)。

- B200 は H100 と同じ MUFU.EX2 ops/clk/SM で MMA スループットがほぼ倍。B300 は MUFU.EX2 を倍にするが TDP が 400W 増える。レジスタ・共有メモリ・CUDA コアはほぼ同じ。この差が softmax ボトルネックを生む。128×128 タイルでは softmax は BF16 GEMM 2 回分のサイクルを要し、FA4 は両者を別のワープグループ（各 4 ワープ）に置いて重ねる (p.16)。
- FP4 GEMM が全体の実行時間を改善する余地は、パイプラインのウォームアップ（QK GEMM を 2 回発行）などで生じる MMA と softmax ワープグループの重なりの不完全さを減らす分に限られる。P をその場で量子化すると、P のグループ単位スケール計算、`cvt.rn.satfinite` の型変換命令、スケール係数のレジスタ→SMEM→TMEM コピーが softmax ワープのクリティカルパスに載り、純 BF16 attention より遅くなる。FA4 が提案する softmax エミュレーション（exp の多項式近似）はタイルの 25% を超えて適用するとレジスタスピルと CUDA コアの競合を起こし、B200 では遅延を解消できない (p.16)。
- Appendix B の TMEM 詳細（p.15〜p.16）: scale factor は GMEM → SMEM（TMA）→ TMEM の経路で、4 ワープに複製する `tcgen05.cp` マルチキャストが必要。128×128 タイルでは S1・S2 が各 128 列、O1/O2 が残りの 256 列（Figure 10）。同じ形状の `tcgen05.mma` は同一スレッドから発行すると順序実行が保証されるため、S1 の T2R と sf_qk2 のロードの間にだけバリアを置く。sf_vp1 は QK2 の後に置くので S1 を壊さない。sf_vp2 は S2 のコピーアウトを待つバリアを使うが、QK2 と PV2 の間に MMA が 2 つあるため滅多に発火しない。P を SMEM に置いて TMEM を空ける案も検討したが、ldmatrix の形状が足りず（最大 8×8 に対し tcgen05.st は 32×16）却下した (p.15〜p.16)。

### Ablation・分析

**外れ値緩和は Attn-QAT では不要 (p.6, Table 2 Exp.4〜6)**

- SageAttention3 との forward の違いは (i) QK smoothing、(ii) P の 2 段量子化。これらを Attn-QAT に追加して効果を分離した。K smoothing のみ試し、Q smoothing は勾配計算が複雑になるため除外した（p.6 脚注）。
- 結果は、どちらの追加も素の Attn-QAT との差が小さい。Overall Quality は Attn-QAT 0.8252、+SmoothK 0.8232、+Two-level quant P 0.8257（差は −0.0020 と +0.0005、再計算）(p.6, Table 2)。全指標で一貫して良くなる工夫はなく、生成動画の目視でも差は見られない。
- 著者の解釈: Attn-QAT は学習中に量子化誤差からの回復を学び、追加の緩和策がほぼ冗長になる。QAT は attention logit の分布を大きく変えないという分析も示し、モデルが量子化ノイズに頑健になり外れ値への感度が下がったという仮説を立てる (p.6)（仮説として提示されており、検証実験の数値はない）。

**backward 設計の必要性 (p.6〜p.7, Table 2 Exp.7・8, Figure 3)**

- 高精度 O' を外して低精度 O を backward に使う（Exp.7）と学習が大きく不安定になる。Figure 3 の (a)(b) で勾配爆発と損失の大幅な上昇を示す。VBench でも Overall Quality が 0.8252（Exp.4）→ 0.7185（Exp.7）、Dynamic Degree が 0.3039 → 0.0331、Aesthetic Quality が 0.6764 → 0.4373、Subject Consistency が 0.9709 → 0.8709 と急落する (p.6, Table 2)。
- backward での P の fake quantization を外す（Exp.8）と最終の VBench は同程度（Overall Quality 0.8254、Exp.4 は 0.8252）で、学習損失も同程度 (p.6〜p.7, Figure 3(b))。ただし勾配ノルムは大きくノイジーになる (p.7, Figure 3(a))。著者は、この fake quantization は収束に厳密に必須ではないが学習ダイナミクスの安定化に重要な役割を持つと結論する (p.7)。
- 学習を踏まえず forward を FP4 にして FA の BF16 backward カーネルをそのまま使うナイーブな基準線は一貫して勾配爆発を起こすため、Table 2 から省いた (p.7)。この条件の数値は無い。

**Figure 3（p.7）**: (a)(b) は Wan 2.1 1.3B のファインチューニング中の勾配ノルムと損失（Attn-QAT の各構成）、(c) は Qwen3-14B のファインチューニング損失で BF16 attention と Attn-QAT を比べる。グラフの値は読んでいない。

### 制約・限界・失敗ケース

- Llama 3.1-70B は継続事前学習・SFT のどちらでも BF16 に完全には届かない。論文は主因を 70B の学習予算の少なさとハイパーパラメータ未調整とするが、これを検証する実験はない (p.6)。
- LLM 実験はハイパーパラメータ調整なし。資源制約によるもの (p.18)。
- SageAttention3 は OSS カーネルが causal attention で大きな数値誤差を持つため LLM 比較から除外した。LLM では SageAttention3 との直接比較が存在しない (p.5)。
- B200/B300 カーネルはブロックスパース attention には対応するが、スケール係数をページテーブル形式で保存する必要がある paged attention には未対応 (p.9)。d=64 の MXFP8 構成も未対応 (p.17, Table 7 脚注)。
- B200 では P までの量子化（PV の FP4 化）が BF16 より遅くなる。B200 で効くのは block-scaled QK と BF16 または FP8 PV の組み合わせのみ。PV まで含む「エンドツーエンドの FP4 attention」としての速度利得は B200 では出ない (p.5, p.16, Table 6)。
- LLM の評価で Attn-QAT のカーネルは fake quantization（vLLM の Triton paged-attention を NVFP4 fake quantization に対応させたもの）を用いており、LLM 側では実 FP4 カーネルの速度・精度は測っていない (p.4)。
- 学習のオーバーヘッド: forward FLOPs 約 50% 増、attention 部のメモリ約 25% 増、学習が約 1.2x〜2x 低速化。full gradient checkpointing が必要 (p.18)。
- 動画の時間的一貫性の差は図のサンプルフレームでは見えにくいとして、動画サンプルを付録リンクで提供している (p.1 Figure 1 キャプション)。
- 今後の課題として、quantization-aware distillation（QAD）とスパース attention を用いた FP4 attention、4-bit KV キャッシュを主要サービングライブラリへ統合して完全な低精度デコードを可能にすることを挙げる (p.9)。
- 学習による効果は QAT の追加学習が必要であり、学習不要の PTQ（SageAttention3 など）とはコストが異なる。Table 1 の表題でも Exp.1〜3 が学習不要の推論ベースライン、Exp.4 が追加学習を要すると明記する (p.6)。
- 影響声明: 生成の高速化が悪用の懸念を高めうるが、コンテンツ検出や透かしなどの既存の安全策で緩和できるとする (p.9〜p.10)。利益相反はないと表明 (p.2)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| VBench Overall Quality | BF16 0.8335 / FP4 0.7968 / SageAttention3 0.8203 / Attn-QAT 0.8279 | Wan 2.1 14B | (p.6, Table 1) |
| VBench Overall Quality | BF16 0.8267 / FP4 0.7785 / SageAttention3 0.7834 / Attn-QAT 0.8252 | Wan 2.1 1.3B | (p.6, Table 2) |
| Dynamic Degree | BF16 0.5193 / Attn-QAT 0.3646 / SageAttention3 0.4751 | Wan 2.1 14B | (p.6, Table 1) |
| 高精度 O を外した Overall Quality | 0.7185（Attn-QAT は 0.8252） | Wan 2.1 1.3B, Exp.7 | (p.6, Table 2) |
| P の fake quant を外した Overall Quality | 0.8254 | Wan 2.1 1.3B, Exp.8 | (p.6, Table 2) |
| 人手評価 | 16 / 64 / 19 | 99 プロンプト, Wan 2.1 14B | (p.6, Figure 2) |
| MMLU | BF16 0.8044 / FP4 0.7965 / Attn-QAT 0.7984 | Qwen3-14B 継続事前学習 | (p.8, Table 4) |
| MMLU | BF16 0.7881 / FP4 0.7577 / Attn-QAT 0.7773 | Llama 3.1-70B 継続事前学習 | (p.8, Table 4) |
| MMLU-Redux | BF16 0.8316 / Attn-QAT 0.8392 | Qwen3-14B SFT | (p.8, Table 3) |
| GSM8K | BF16 0.9295 / Attn-QAT 0.9098 | Qwen3-14B SFT | (p.8, Table 3) |
| GSM8K | BF16 0.8840 / Attn-QAT 0.8673 | Llama 3.1-70B SFT | (p.8, Table 3) |
| RTX 5090 スループット | SageAttention3 比 約 1.1x〜1.5x | CUDA カーネル | (p.7) |
| B200 ピーク | 2026 TFLOPS（BF16 FA4 比 1.31x） | NVFP4+FP8, b=1, s=32768, h=32, d=128 | (p.8) |
| B200 MXFP8+FP8 ピーク | 1953 TFLOPS | 同上 | (p.8) |
| B300/GB300 ピーク | 2677 TFLOPS（BF16 FA4 比 1.74x） | NVFP4+FP8 | (p.8) |
| 学習時間 | 約 12.5 時間（4000 ステップ、3000 ステップ採用） | Wan-2.1-1.3B, B200 ×16 | (p.18) |
| 学習時間 | 1 日（400 ステップ） | Wan-2.1-14B, H200 ×64 | (p.18) |
| 学習オーバーヘッド | forward FLOPs 約 +50%、attention メモリ 約 +25%、速度 約 1.2x〜2x 低下 | QAT 学習時 | (p.18) |

## 未収録数値と理由

- 参考文献節の年号・巻号・ページ・arXiv ID（p.10〜p.12）: 研究内容ではない書誌情報。
- Figure 5（RTX 5090）・Figure 6（B200 と GB300）・Figure 3（学習曲線）のグラフ内の個々の値: OCR 対象外で、主結果は本文のテキストと Table に載る（ピーク TFLOPS・倍率は収録済み）。図ページは直読していない。
- Figure 7〜9（付録 A）のプロンプト文中の数値や動画フレーム: 定性比較の画像で、数値データではない。
- 式 (1)〜(9) 中の数値（6、448 など）以外の添字・定数: 式の構成要素。448×6 と 6 は手法の節に収録済み。
- check_coverage の未収録候補 4 件（20・21・2.114B・3.4）: Algorithm 3 の行番号、Table 1 の見出し OCR 断片（Wan 2.1 14B の表記）、節番号 3.4 であり、研究内容の数値ではない。
- 「出所不明候補」のうち 0.00xx の差分値: 論文の表の値から本レポートが再計算した差であり、論文の記載ではない（本文中に「再計算」と明記）。
- 謝辞の助成名・計算資源（UCSD HDSI、Nvidia、Google の faculty research award、MBZUAI IFM）: 研究内容ではない。
- ページ番号・図番号・参考文献内の引用番号など: 研究内容ではない。

## What it changes in the wiki

- 量子化の概念ページ（FP4/NVFP4 微小スケーリング、QAT、PTQ）に「attention の 4-bit QAT」の項を足す候補。既存ページがあれば、backward 再計算の精度一致（P の fake quantization）と高精度 O' が必要な理由を追記する。
- FlashAttention 系の概念ページに、FA の backward が使う恒等式 P^T dP = dO^T O が低精度 forward で崩れる点を追記する候補。B200 では softmax（exp）が律速となり PV の FP4 化が逆効果になる点も、FlashAttention-4 の議論と接続して記す。
- SageAttention3 の扱い: Q/K smoothing と P の 2 段量子化が QAT 後は冗長になるという ablation を、外れ値緩和手法の比較として記す。
- 学習手法の観点（Curator の重点）: 学習時に low-precision forward と high-precision backward の整合を崩すと勾配が爆発する、という ablation 知見（Exp.7）。後学習・SFT で attention だけ FP4 にする方式は、Qwen3-14B・Llama 3.1-70B の実験で追加の QAT ステージなしに SFT へ組み込めると主張する。Qwen3.8・GLM-5.3・DeepSeek-V4.1 系については論文に記載がなく、確認できなかった。
- 本論文に含まれる中華系モデルは Qwen3-14B（継続事前学習・SFT）と Wan 2.1（動画生成）。[[wiki/concepts/qwen3|Qwen3]] の tech report は参考文献に引用される (p.11)。
- HF Hub の kandinskylab/FastKandinsky-6.0-Pro-NVPF4-QAD のモデルカードがこの論文を参照するという文脈について: 本論文は Kandinsky・FastKandinsky への言及を含まない（全文を通読して確認）。論文は quantization-aware distillation（QAD）を今後の課題として挙げるのみ (p.9)。モデルカード側の記載は一次資料で確認していないため、当該量子化版と本論文の関係は確認できなかった。量子化版・再配布版は元モデルと別モデルとして扱う。
- 更新候補: concepts に「attention 量子化（FP4/NVFP4 attention）」、「quantization-aware training for attention」。entities に「SageAttention3」、「FlashAttention-4」、「Wan 2.1」。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]

> Full text: [[raw/papers/Attn_QAT_4_Bit_Attention_With_Quantization_Aware_Training]]
