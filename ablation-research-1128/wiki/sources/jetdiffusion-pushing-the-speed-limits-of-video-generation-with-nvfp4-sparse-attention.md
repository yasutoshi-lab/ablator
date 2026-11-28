---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/JetDiffusion_Pushing_the_Speed_Limits_of_Video_Generation_with_NVFP4_Sparse_Attention.pdf
sidecar: raw/papers/JetDiffusion_Pushing_the_Speed_Limits_of_Video_Generation_with_NVFP4_Sparse_Attention.md
tags: [paper, video-generation, sparse-attention, quantization, nvfp4, distillation]
confidence: high
---

# JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention

## Citation

- **タイトル**: JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention
- **著者**: Yulun Wu, Zihan Min, Minshen Zhang, Kaiqin Kong, Ji Xie, Will Lin, Junda Chen, Wenxuan Tan, Aryan Kumar, Loay Rashid, Qingyu Yin, Hao Zhang（責任著者）。所属は UC San Diego / Carnegie Mellon University / University of Wisconsin-Madison / National University of Singapore（p.1）
- **発表**: 2026-11（arXiv v1 は 2026-11-24 付、cs.CV）。プレプリント（p.1, p.10 ヘッダの "Preprint"）
- **arXiv**: 2611.33268
- **URL**: https://arxiv.org/abs/2611.33268
- **取得・補正の記録**: OCR は GLM-OCR のレイアウトモード（vLLM）。要直読の（p.1, 5, 7, 9, 10, 27）を PDF 原本の画像と pdftotext で照合し、表（Table 1〜3、Figure 2 の表）の数値は OCR と一致、Figure 1・6・8 の棒グラフ内の数値は pdftotext とページ画像から補完した（OCR 無し）。Figure 5 の曲線の値は軸目盛りが細かく読み取れず未収録

## Summary

Wan2.1 系の動画拡散モデルを、(1) NVFP4 で量子化した学習可能な疎注意 VSQA（Video Sparse Quantized Attention）、(2) NVFP4 の線形層、(3) 3 ステップの蒸留、の 3 つで同時に圧縮するシステム JetDiffusion を提案する。3 つを同時に適応させると不安定になるため、層ごとの再構成による量子化ウォームアップ → 再構成正則化付き ODE 初期化 → DMD 精緻化、という段階的学習レシピを設計した。90% 疎性で VSQA の注意は密な [[wiki/concepts/flash-attention|FlashAttention]] に対し 8.0〜28.5 倍高速（p.9, 5.3; p.10, Figure 6。要旨 p.1 は「8-29x」と表記）、Wan2.1-14B（720p）の end-to-end は RTX 5090 で 273 倍（3177s → 11.64s）、GB300 で 119 倍（488.97s → 4.11s）（p.19, Table 8）。VBench Total は 14B で 84.06（ベース 81.82）、1.3B で 82.72（ベース 79.72）（p.9, Table 1）。注記: 273 倍の分母 3177 s は推定値（BF16 の 14B は RTX 5090 の 32 GB を超える）で、JetDiffusion 側は TAEHV デコーダ、ベースは最適化済み Wan VAE であり、同じ Wan デコーダ同士では 203 倍（p.25, Table 20）。同一条件（77 フレーム・3 ステップ・TAEHV）の比較では LightWan2.2 との Total 差は 0.15 点（83.78 対 83.63）、DiT 時間差は 1.09 倍に縮む（p.26, Table 22-23）。14B の 16 次元別（Table 6）では Dynamic degree が 75.83（ベース 42.22）と高い一方、Subject consistency 95.48（95.89）、Background consistency 95.51（97.80）、Motion smoothness 97.63（98.69）はベースより低い（p.17, Table 6）。

## Key claims

### 何が新しいか（核心）

- 著者らの知る限り、高疎性と [[wiki/concepts/nvfp4|NVFP4 量子化]]を組み合わせた最初の学習可能な注意機構 VSQA。学習用・推論用カーネルを RTX 5090 と GB300 向けに実装（p.2-3）
- 量子化回復と疎・少ステップ適応を分離する学習レシピ。量子化ウォームアップには QAT / QAD の最終出力目的ではなく層ごとの再構成損失を使う。これは、QAT/QAD が単体の生成品質を回復しても教師との整合（全体レイアウトや細部）が崩れ、DMD の初期値として不適だという観察に基づく（p.5-6）
- ODE 初期化に再構成正則化を足し、疎注意の出力を密な教師の出力に合わせる。疎化で生じる構造的ギャップを閉じる狙い（p.8）
- 注意・線形層・ステップ数の 3 種の圧縮を一括して適用し、14B で VBench Total がベースを上回る（p.9, Table 1）
- 量子化は smoothing などの補償手法を追加せず行う方針。速度を最大化する代わりに量子化誤差が中心課題になる（p.2）

### 手法

**VSQA（Section 3, p.3-4）**: VSA（Zhang et al., 2026e）の粗から細への構造を保持する。

1. 固定 top-k ルーティング: N 個の動画トークンを空間・時間で隣接するまとまりの B 個のキューブに分け、キューブ内平均でプーリングした Q̄, K̄, V̄ を作る。キューブ間注意 A = Q̄K̄ᵀ/√d、T = [[wiki/concepts/softmax|softmax]](A)、粗い出力 O_c = T V̄（式 1）（p.4）
2. 各クエリキューブについて A の行内で上位 k 個のキーキューブを選ぶ。目標疎性 s のとき k = max(1, ⌈(1−s)B⌉)。キューブ内の全クエリトークンは同じ選択キューブを見るので、トークン単位の全スコアを計算しないブロック疎パターンになる（p.4）
3. 細粒度ブランチ: Q, K, V, P を NVFP4（ブロックスケール込み）で量子化し、QKᵀ と PV の両方を NVFP4 で計算する。softmax は高精度のまま。マスク M は選択キューブに属すキー j で 0、それ以外で −∞。S = Q̂K̂ᵀ/√d + M、P = softmax(S)、O_f = P̂V̂（式 2）（p.4）
4. 出力は O = O_f + g ⊙ O_c。g は学習される要素ごとのゲートで、粗い出力をキューブ内の各トークンへコピーして足す（式 3）（p.4）

**逆伝播（p.4）**: top-k の選択は順伝播と同一に固定し、straight-through estimator で学習する。注意確率の量子化は、FlashAttention が順伝播出力から softmax 勾配補正を計算する恒等式を壊す。そこで Attn-QAT に倣い、fake [[wiki/concepts/quantization|quantization]] を使い、順伝播と同じ量子化済み Q・K から確率を再計算し、丸めない確率で計算した補助出力 O_f^aux = P V̂ を保存して補正に用いる。fake 量子化と実量子化で生成した動画に目視差は無い（Appendix B, p.27-28）。

**カーネル実装（p.4）**:
- 推論カーネルは選択されたキューブ対のみを走査し、細粒度ブランチにネイティブの低精度行列積を使う
- Blackwell では非行列演算のスループットが行列積より伸びにくいので、非行列部分の削減が重要。プーリングと入力量子化は全トークンを処理するため、疎性が上がるほど相対的な負担が増える。そこで Q/K/V のプーリングと量子化を、共有の入力ロードのまわりで融合する（ロードした特徴が、量子化前のルーティング入力と、パックされた NVFP4 オペランドの両方を供給する）
- GB300 では QKᵀ を NVFP4、PV を FP8 で計算する。FP4 確率のパックとスケール転送がオーバーヘッドになり、NVFP4 の PV が速くないため。FP8 と NVFP4 の PV による動画に目視差は無い（Appendix B）
- NVFP4 の PV 用には、確率量子化のオーバーヘッドも減らす。素朴な実装は、スコアの指数化、確率グループごとのスケール算出、パック前の再スケールを順に行う。指数化が順序を保つことを使い、グループの最大値をスコア領域で求めて再スケールを指数化に畳み込み、softmax の分母も丸め前の同じ値から蓄積する。これで逆数と再スケールの別パスが消える

**JetDiffusion の学習レシピ（Section 4, p.4-8）**: VSQA を土台に、線形層を NVFP4 化し、サンプリングを 3 ステップに蒸留する。学習は 3 段（Appendix A.1, p.16）。

1. 量子化ウォームアップ（密な注意のまま、NVFP4 の生徒を層ごと再構成損失で学習。キャッシュした教師状態を使用）
2. 疎初期化（3 つの生徒タイムステップで、教師の PF-ODE 軌道キャッシュ〔教師 48 ステップ、flow shift 8〕を使い、ODE 端点損失と再構成正則化を等重み λ=1 で学習）
3. DMD による精緻化

**4.1 NVFP4 量子化ギャップ（p.5）**: 4bit の重み・活性は FP8 より、活性の範囲制限・外れ値・拡散モデルのタイムステップ依存の活性変動に弱く、量子化誤差が大きい。Figure 2 左は、NVFP4 の直接 DMD が FP8 より Quality と Total で低いことを示す。補償を一切入れない方針が初期摂動を大きくし DMD を不安定にするため、蒸留前に量子化誤差へ適応させる必要がある。Takeaway 1: NVFP4 は大きな量子化摂動を導入し、少ステップ蒸留の前に専用のウォームアップが必要。

**4.2 QAT/QAD ではなく層再構成（p.5-7）**:
- QAT: 量子化生徒 v_θ を実動画でベースのフローマッチング損失 L_FT = E‖v_θ(x_t,t,c) − (ε − x_0)‖²₂（x_t = (1−t)x_0 + tε）で微調整（式 4）
- QAD: 凍結した非量子化教師 v_T の速度予測に合わせる L_VD = E‖v_θ(x_t,t,c) − v_T(x_t,t,c)‖²₂（式 5）
- どちらも最終速度予測のみを教師する。Figure 3 では QAT・QAD は単体品質を回復するが、ウォームアップ中に生成が教師から全体レイアウトと細部で逸脱し、DMD の最適化を複雑にしうる。Takeaway 2: QAT / QAD で単体品質を回復しても、教師との整合が悪化しうるため DMD の適切な初期値になるとは限らない
- 採用した層再構成（式 6）: 注意は密のまま、各教師入力 h_T^(ℓ) を量子化・非量子化の両層に同じく与え、教師層の出力に合わせる。L_rec(θ) = E[ Σ_{ℓ∈R} ‖ f_θ^(ℓ)(sg(h_T^(ℓ)); t, c) − sg(f_T^(ℓ)(h_T^(ℓ); t, c)) ‖²_F ]。共有参照入力により、手前の層から累積した偏差と局所の量子化誤差を分離する
- 代償として QAD より単体品質はやや低いが、DMD は初期化された少ステップ生成器の精緻化なので、教師整合を優先する
- 教師整合の分析（V-JEPA 2.1 特徴、Figure 4, p.7）: 層再構成は教師分布から安定したオフセットに落ち着き、サンプル単位の対応は強く保つ。QAD は速度教師でチェックポイントごとに整合が揺れる。Figure 4 の曲線の数値は本文に無い
- 後続の疎適応での量子化誤差（Figure 5, p.7）: 層再構成ウォームアップは疎適応全体で RMSE が最小で、ウォームアップ無しよりコサイン類似度も向上する。QAT・QAD もコサイン類似度と相対 L1 を改善するが RMSE は高く、絶対的な出力偏差が減るとは限らない。Figure 2 右も、再構成ウォームアップは特に適応初期に訓練損失が低い。Takeaway 3: 層再構成は教師整合を保ちつつ量子化誤差を下げ、後続の蒸留を安定化する
- ODE 軌道の使い方（式 7, 8）: 教師が x_1^T ~ N(0,I) から t=0 まで dx/dt = v_T を積分する。3 つの生徒タイムステップ t_1>t_2>t_3>0 で、教師状態と共有の clean 端点を D_ODE = {(c, x_{t_k}^T, t_k, x_0^T)}_{k=1..3} として保持する。量子化ウォームアップも全タイムステップのランダム抽出ではなく、この軌道状態を使う。デプロイ後の生成器が実際に通る状態に量子化誤差回復を集中できる

**4.3 疎初期化を密な教師に固定（p.7-8）**: 量子化ウォームアップ後、同じ PF-ODE 軌道で標準的な少ステップ ODE 初期化を行う。生徒はデプロイ用の疎注意を有効にした状態で、目標のサンプリングタイムステップで学習する。F_θ を生徒の clean latent 予測として L_ODE(θ) = E[ ½‖F_θ(x_t^T, t, c) − x_0^T‖²₂ ]（式 9）。ただし標準 ODE 初期化を疎生徒に直接使うと、疎注意で中間表現が密な教師からさらにずれ、後段の DMD 序盤で教師・生徒の不一致が増える。Takeaway 4: 疎適応は端点監督だけでは閉じない構造的ギャップを残し、層再構成正則化が必要。そこで L_init(θ) = 1/(1+λ)·L_ODE + λ/(1+λ)·L_rec（λ ≥ 0、式 10）とする。L_rec は式 6 の共有参照入力で、R を量子化疎注意層に限る。

**4.4 DMD（p.8）**: 初期化済みの少ステップ生徒を DMD で精緻化する。生徒・教師の条件付き分布 p_θ, p_T に対し、逆 KL L_DMD(θ) = E_c[ D_KL( p_θ(·|c) ‖ p_T(·|c) ) ]（式 11）を最小化し、勾配は教師・生徒分布のスコア推定で近似する。量子化と疎性は学習全体で有効のまま。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| ベースモデル | Wan2.1-1.3B（480p, 61×448×896）、Wan2.1-14B（720p, 77×768×1280）。次元は フレーム×高さ×幅 | (p.8) |
| JetDiffusion の構成 | 3 ステップ、疎性 90%、NVFP4 の注意と線形層 | (p.8) |
| キューブサイズ | 480p は 4×4×8、720p は 4×8×8（ネイティブ NVFP4 計算用）。付録では 480p が 128 トークン、720p が 256 トークンのキューブ | (p.8, p.18) |
| 学習プロンプト | テキストのみ。Wan-Syn（Zhang et al., 2026e）と VidProM | (p.8) |
| ウォームアップ段 | 有効バッチサイズ 16、学習率 1e-5、500 更新時点のチェックポイントを採用 | (p.16) |
| 疎初期化 | 教師 48 ステップ・flow shift 8 の PF-ODE 軌道、λ=1 | (p.16) |
| 評価 | VBench の元のプロンプト（プロンプト拡張なし）、元の Wan VAE、5 シード（42-46）で pooled。16 次元・946 プロンプト、commit 45e79ec、シーン採点は Tag2Text の代わりに AVoCaDO。16 fps。ベースは Wan の否定プロンプトを英訳して使用、JetDiffusion の生徒は否定プロンプトなし。14B ベースは Quality・Semantic とも shift 5 | (p.8, p.19) |
| 効率測定 | 注意と DiT 全体のレイテンシを RTX 5090（両解像度）と GB300（720p のみ）で測定。GB300 では高スループットのため PV は FP8。密のベースラインは RTX 5090 が FlashAttention-2、GB300 が FlashAttention-4。RTX 5090 では SageAttention2++、SageAttention3、SageSLA も比較。疎の手法はすべて疎性 90%。時間比較ではデコーダを TAEHV に揃える | (p.8-9) |
| Table 7 の比較条件 | RTX 5090 の VSA ベンチは既定の 64 トークンのキューブ、JetDiffusion は 128 トークン（480p）・256 トークン（720p）のキューブと動的スケーリングの NVFP4 線形。GB300 の比較は付録 A.10 の同一入力・キューブ配置 | (p.18) |
| 比較対象（品質） | TurboDiffusion、LightWan2.2、FastWan / FastWan-QAD | (p.8) |

Table 4: DMD ハイパーパラメータ（p.16, Table 4）

| ハイパーパラメータ | Wan2.1-1.3B | Wan2.1-14B |
|---|---|---|
| Real score network | Wan2.1-T2V-1.3B | Wan2.1-T2V-14B |
| Real score CFG weight | 3.5 | 6.0 |
| Critic network initialization | Wan2.1-T2V-1.3B | Wan2.1-T2V-14B |
| Student timesteps | 1000, 941, 800 | 1000, 941, 800 |
| Batch size | 16 | 16 |
| Learning rate (G_θ) | 2e-6 | 2e-6 |
| Learning rate (f_ψ) | 4e-7 | 4e-7 |
| Generator/critic update ratio | 1:5 | 1:1 |
| EMA decay | none | none |
| Training iterations | 1000 | 200 |
| Prompt set | Wan-Syn | VidProM |

Table 1 の DMD は収束時点で学習を終え、その時点のチェックポイントのみ評価した（p.16）。学習に使った GPU 種別・台数・時間は本文に記載が確認できなかった。

Table 9: ベースと JetDiffusion のサンプリング設定（p.19, Table 9）

| モデル | Frames×H×W | Steps/sampler | CFG | Shift |
|---|---|---|---|---|
| Wan2.1-1.3B base | 61×448×896 | 50/UniPC | 5 | 3 |
| JetDiffusion-1.3B | 61×448×896 | 3/DMD | 1 | 8 |
| Wan2.1-14B base | 77×768×1280 | 50/UniPC | 5 | 5 |
| JetDiffusion-14B | 77×768×1280 | 3/DMD | 1 | 8 |

比較システムの扱い（p.19, Appendix A.4）: TurboDiffusion、LightWan2.2、FastWan / FastWan-QAD は Table 1 と同じ VBench プロンプトと元の Wan VAE で評価し、5 シード（42-46）で pooled。比較対象は各自のフレーム数・解像度・ステップ数を保つため、同一ジオメトリ・同一ステップ予算での比較ではない。LightWan2.2-A14B は Wan2.1-14B ではなく Wan2.2-A14B ベース。FastWan-QAD は上流の GB200/SM100 経路（NVFP4 QKᵀ、BF16 PV、公式の推論用線形 forward）で評価しており、RTX 5090 の SageAttention3 デプロイ経路とは異なる。活性スケーリングの実装も学習時と推論時で異なる。このため当該行は評価した実装の特性を表し、品質差を QAD 自体のせいにはしない。TurboDiffusion は低ビット形式を含む数値精度設定を原実装に合わせた著者ら自身の再現実装を使う。

### 主結果

**品質（Table 1, VBench, 946 プロンプト・16 次元、5 シード pooled、元の Wan VAE・プロンプト拡張なし）**: JetDiffusion と学習アブレーションは 3 ステップ・疎性 90%・NVFP4 の注意と線形層。アブレーション行は JetDiffusion-1.3B と同じ動画サイズとステップ数。太字・下線（最良・次点の生徒）の位置は本稿では転記していない。

| Method | Frames×H×W | Steps | Quality↑ | Semantic↑ | Total↑ |
|---|---|---|---|---|---|
| Wan2.1-1.3B base | 61×448×896 | 50 | 83.52 | 64.50 | 79.72 |
| TurboDiffusion-1.3B | 81×480×832 | 4 | 83.94 | 68.57 | 80.86 |
| FastWan-1.3B | 81×480×848 | 3 | 85.14 | 66.14 | 81.34 |
| FastWan-QAD-1.3B | 81×480×832 | 3 | 81.62 | 62.89 | 77.87 |
| Direct DMD | 61×448×896 | 3 | 84.33 | 71.05 | 81.67 |
| Ours (JetDiffusion) | 61×448×896 | 3 | 85.28 | 72.47 | 82.72 |
| QAD warmup | （同上） | | 85.11 | 70.54 | 82.19 |
| w/o ODE init | （同上） | | 84.73 | 73.54 | 82.49 |
| w/o ODE init, QAD warmup | （同上） | | 84.51 | 69.71 | 81.55 |
| w/o reconstruction regularization | （同上） | | 84.83 | 70.33 | 81.93 |
| Wan2.1-14B base | 77×768×1280 | 50 | 83.37 | 75.63 | 81.82 |
| TurboDiffusion-14B | 81×720×1280 | 4 | 83.51 | 73.82 | 81.57 |
| LightWan2.2-A14B | 81×720×1280 | 4 | 83.95 | 78.78 | 82.92 |
| Ours (JetDiffusion) | 77×768×1280 | 3 | 84.99 | 80.32 | 84.06 |

（p.9, Table 1。p.9 は PDF 原本の画像と pdftotext で照合済み）

再計算: Total = 0.8×Quality + 0.2×Semantic が JetDiffusion 1.3B（0.8×85.28+0.2×72.47=82.72）と 14B（0.8×84.99+0.2×80.32=84.06）で成り立つ。JetDiffusion は 1.3B・14B とも比較手法中で VBench Total が最高。段階レシピは直接 DMD より Total が 1.05 点高い（82.72 − 81.67）。ODE 初期化または再構成正則化を外すと Total が下がり、層再構成ウォームアップを QAD に置換しても下がる（p.9）。なお w/o ODE init は Semantic が 73.54 と全体で最高だが、Total は 82.49 に留まる（p.9, Table 1）。

**Figure 2 左（Wan2.1-1.3B, 学習レシピ別 VBench）**

| Recipe | Qual. | Sem. | Total |
|---|---|---|---|
| Base model | 83.52 | 64.50 | 79.72 |
| Direct DMD, FP8 | 85.25 | 70.68 | 82.33 |
| Direct DMD, NVFP4 | 84.33 | 71.05 | 81.67 |
| Ours, NVFP4 | 85.28 | 72.47 | 82.72 |

（p.5, Figure 2。PDF 原本の画像・pdftotext と一致）

**注意の速度（Table 2, 90% 疎性、ms と密 BF16 比）**

| Attention | RTX 5090 1.3B | RTX 5090 14B | GB300 14B |
|---|---|---|---|
| Dense BF16 | 17.59 (1.0×) | 546.95 (1.0×) | 79.44 (1.0×) |
| Dense low-bit | 4.86 (3.6×) | 149.83 (3.7×) | 45.58 (1.7×) |
| Sparse BF16 | 3.53 (5.0×) | 87.72 (6.2×) | 13.88 (5.7×) |
| VSQA | 0.855 (20.6×) | 18.29 (29.9×) | 9.98 (8.0×) |

（p.10, Table 2。同一入力・同一ハード/モデル群内の比較。疎と量子化の併用はどの 3 構成でも単独より大きい速度向上）

再計算: 17.59/0.855 = 20.6、546.95/18.29 = 29.9、79.44/9.98 = 8.0 で表の倍率と一致。

**マルチメソッド注意・DiT 時間（Table 7, p.18。括弧内は同グループの密なベースに対する倍率。疎手法は疎性 90%）**

| Method | Steps | Attention(ms) | DiT/step(s) | DiT total(s) |
|---|---|---|---|---|
| **RTX 5090, 1.3B, 480p** | | | | |
| FlashAttention-2 | 50 | 18.1 (1.00x) | 1.00 (1.00x) | 101 (1.00x) |
| SageAttention2++ | 50 | 6.55 (2.77x) | 0.640 (1.57x) | 64.0 (1.57x) |
| SageAttention3 | 50 | 5.27 (3.44x) | 0.613 (1.64x) | 61.3 (1.64x) |
| VSA | 50 | 3.93 (4.61x) | 0.647 (1.55x) | 64.7 (1.56x) |
| SLA2 | 50 | 3.15 (5.76x) | 0.558 (1.80x) | 55.8 (1.80x) |
| TurboDiffusion (SageSLA) | 4 | 2.88 (6.28x) | 0.482 (2.08x) | 1.93 (52.2x) |
| JetDiffusion (VSQA, Ours) | 3 | 0.944 (19.2x) | 0.160 (6.27x) | 0.481 (209x) |
| **RTX 5090, 14B, 720p** | | | | |
| FlashAttention-2 | 50 | 562 (1.00x) | 32.6 (1.00x) | 3260 (1.00x) |
| SageAttention2++ | 50 | 201 (2.79x) | 17.7 (1.85x) | 1770 (1.85x) |
| SageAttention3 | 50 | 163 (3.45x) | 16.1 (2.03x) | 1610 (2.03x) |
| VSA | 50 | 94.9 (5.92x) | 15.4 (2.12x) | 1540 (2.12x) |
| SLA2 | 50 | 46.9 (12.0x) | 12.0 (2.72x) | 1200 (2.72x) |
| TurboDiffusion (SageSLA) | 4 | 42.5 (13.2x) | 8.17 (3.99x) | 32.7 (99.8x) |
| LightWan2.2 | 4 | 32.5 (17.3x) | 4.20 (7.77x) | 16.9 (193x) |
| JetDiffusion (VSQA, Ours) | 3 | 19.7 (28.5x) | 3.57 (9.14x) | 10.6 (307x) |
| **GB300, 14B, 720p** | | | | |
| FlashAttention-4 | 50 | 79.44 (1.00x) | 4.88 (1.00x) | 487.60 (1.00x) |
| FlashAttention-4 (NVFP4 QK/FP8 PV) | 50 | 45.58 (1.74x) | — | — |
| FastVideo VSA (FA4 CuTe BF16) | 50 | 17.06 (4.66x) | — | — |
| JetDiffusion (VSQA, Ours) | 3 | 9.98 (8.0x) | 1.28 (3.8x) | 3.83 (127x) |

（p.18, Table 7。ダッシュは DiT 時間未測定。Figure 6 も同じ値の棒グラフで、GB300 の VSQA の倍率は図中 7.96×、GB300 の FlashAttention-4 の DiT 合計は図中 488、p.10 を PDF 原本画像で確認）

- RTX 5090 の制御付き 4 バリアント実験（Table 2）は別ベンチマークで、Table 7 の行と時間を混ぜてはならない（p.17）。たとえば 1.3B の VSQA は Table 2 が 0.855 ms、Table 7 が 0.944 ms
- SLA2 には公開実装が無く、著者らの再現を使用。DiT 時間は注意レイテンシから合成した（p.18）
- 14B の RTX 5090 の Table 7 のベースは CPU オフロードを使う（p.22）

**全体速度と比較（本文 5.3, p.9）**:
- VSQA は 90% 疎性でそれぞれの密な FlashAttention に対し 8.0〜28.5 倍の注意高速化。RTX 5090 では同じ 90% 疎性で SageSLA を 2.15〜3.06 倍上回る
- 線形層量子化と少ステップ蒸留を合わせ、ベースに対する 1 生成あたりの DiT 合計時間を 127〜307 倍短縮
- RTX 5090 の 720p で TurboDiffusion より 3.08〜4.01 倍、LightWan2.2 より 1.59 倍高速
- TAEHV を使った end-to-end は RTX 5090 で 273 倍、GB300 で 119 倍
- 再計算（差は論文が丸め前の値で計算するための丸め。3.05/2.16 は論文本文の 3.06/2.15 と一致しない）: 487.60/3.83 = 127.3、3260/10.6 = 307.5、32.7/10.6 = 3.08、1.93/0.481 = 4.01、16.9/10.6 = 1.59、2.88/0.944 = 3.05、42.5/19.7 = 2.16

**生成全体のタイミング（Table 8, p.19、括弧内は同グループのベース比）**

| Method | Steps | DiT total(s) | Non-DiT(s) | End-to-end(s) |
|---|---|---|---|---|
| RTX 5090, 1.3B, 480p FlashAttention-2 | 50 | 101 (1.00×) | 2.75 (1.00×) | 103 (1.00×) |
| JetDiffusion (VSQA, Ours) | 3 | 0.481 (209×) | 0.39 (7.05×) | 0.866 (119×) |
| RTX 5090, 14B, 720p FlashAttention-2 | 50 | 3172 (1.00×) | 4.904 (1.00×) | 3177 (1.00×) |
| JetDiffusion (VSQA, Ours) | 3 | 10.76 (295×) | 0.879 (5.58×) | 11.64 (273×) |
| GB300, 14B, 720p FlashAttention-4 | 50 | 487.60 (1.00×) | 1.376 (1.00×) | 488.97 (1.00×) |
| JetDiffusion (VSQA, Ours) | 3 | 3.83 (127×) | 0.280 (4.9×) | 4.11 (119×) |

（p.19, Table 8。14B ベースは最適化済み Wan VAE、JetDiffusion は TAEHV。RTX 5090 の 14B ベースの時間は推定値、GB300 は 77 フレーム。非 DiT は文のエンコードや VAE デコードなど DiT 以外の全て）

Figure 1（p.1）は 720p 14B の 1 生成の end-to-end レイテンシ（秒）を、RTX 5090 でベース 3180 対 JetDiffusion 11.6（273×）、GB300 でベース 489 対 4.11（119×）として示す（p.1, Figure 1。PDF 原本画像・pdftotext で確認）。

注: Table 8 の 14B RTX 5090 の DiT 合計 3172 s は Table 7 の 3260 s と異なる。Table 7 は CPU オフロードを使う多手法ベンチ、Table 8 は推定値（p.18, p.22）で、別の測定・推定系列。

**GB300 の生成タイミング（Table 21, p.25）**

| Timing | Base, optimized Wan VAE | JetDiffusion, TAEHV | Speedup |
|---|---|---|---|
| Average DiT forward | 4.88s | 1.28s | 3.8× |
| Total DiT | 487.60s | 3.83s | 127× |
| Non-DiT | 1.376s | 0.280s | 4.9× |
| End-to-end | 488.97s | 4.11s | 119× |

（p.25, Table 21。77 フレーム、768×1280、ベースは dense FA4・50 ステップ・CFG、JetDiffusion は VSQA・NVFP4 線形・3 ステップ。BF16 線形の制御付き DiT ベンチ Table 16 とは別。非 DiT の 4.9 倍は RTX 5090 の約 5 倍と同程度（p.26））

**DiT 1 ステップ（Table 16, p.23。線形精度はハード群ごとに固定：RTX 5090 は NVFP4、GB300 は BF16。RTX 5090 14B は少層モデルからの外挿値）**

| Hardware/model | Linears | Dense BF16 | Dense low-bit | Sparse BF16 | VSQA |
|---|---|---|---|---|---|
| RTX 5090/1.3B | NVFP4 | 748.0ms | 258.1ms (2.9×) | 400.2ms (1.9×) | 153.1ms (4.9×) |
| RTX 5090/14B | NVFP4 | 25,258ms | 7,899ms (3.2×) | 8,686ms (2.9×) | 3,470ms (7.3×) |
| GB300/14B | BF16 | 6.132s | 4.795s (1.3×) | 3.331s (1.8×) | 3.221s (1.9×) |

（p.23, Table 16。注意高速化により RTX 5090 の 1.3B/14B で DiT ステップが 4.9×/7.3×、GB300 の 14B（BF16 線形）で 1.9× 高速）

**マッチ設定の品質・レイテンシ比較（p.26, Appendix A.15）**: 14B で JetDiffusion、TurboDiffusion、LightWan2.2 を同一条件（77 フレーム、768×1280、3 ステップ、TAEHV でデコード、各ベースラインは公開パイプラインと公開チェックポイント、疎性 90%）で比較。TurboDiffusion は著者推奨の 3 ステップ設定。LightX2V は 3 ステップの推奨設定が無いため、4 ステップのスケジュール（high, high, low, low）から出発し、(high, high, low) と (high, low, low) を予備比較して、前者が明らかに良かったので (high, high, low) を採用。

Table 22: RTX 5090 の遅延（秒）。1 台の RTX 5090 で、ウォームアップ 1 回の後の 3 回生成の中央値。括弧内は JetDiffusion に対する相対時間（p.26, Table 22）

| Method | DiT per step | DiT, 3 steps | End to end, TAEHV | End to end, own Wan VAE |
|---|---|---|---|---|
| TurboDiffusion-14B | 8.83 | 26.47 (2.48×) | 27.33 (2.36×) | 33.65 (2.16×) |
| LightWan2.2-A14B | 3.87 | 11.60 (1.09×) | 12.28 (1.06×) | 18.64 (1.20×) |
| Ours (JetDiffusion) | 3.56 | 10.67 | 11.60 | 15.55 |

Table 23: マッチ設定の VBench（TAEHV、シード 42、946 プロンプト・16 次元。Table 1 と同様に動画は GB200 で生成）（p.26, Table 23）

| Method | Quality↑ | Semantic↑ | Total↑ |
|---|---|---|---|
| TurboDiffusion-14B | 82.62 | 70.29 | 80.16 |
| LightWan2.2-A14B | 84.32 | 80.87 | 83.63 |
| Ours (JetDiffusion) | 85.00 | 78.88 | 83.78 |

JetDiffusion の Total は LightWan2.2 の 83.63 を 0.15 点上回る程度で、Semantic は LightWan2.2（80.87）のほうが高い（p.26, Table 23。再計算: 83.78−83.63=0.15）。

**人手の嗜好評価（Appendix A.17, p.27, Figure 8）**: JetDiffusion-14B を Wan2.1-14B、TurboDiffusion-14B、LightWan2.2-A14B と一対比較。各手法は推奨推論設定で生成し、提示用に対のフレーム数・高さ・幅の小さい方へ合わせてクロップ（長い動画は先頭・末尾のフレームを削り、大きい動画は中央クロップ）。参加者は総合的に好ましい動画を選ぶか引き分けにする。引き分けは半票で数える。

| 比較相手 | JetDiffusion 選好 | 引き分け | 比較相手の選好 | 選好率（引き分け半票） |
|---|---|---|---|---|
| Wan2.1-14B | 33.7% | 30.8% | 35.6% | 49.0% |
| TurboDiffusion-14B | 53.6% | 27.8% | 18.6% | 67.5% |
| LightWan2.2-A14B | 34.0% | 29.0% | 37.0% | 48.5% |

（p.27, Figure 8。PDF 原本の画像と pdftotext で確認。評価者数・プロンプト数は本文に記載が確認できなかった。再計算: 33.7+30.8/2=49.1、53.6+27.8/2=67.5、34.0+29.0/2=48.5 で、Wan2.1 の行のみ 49.1 となり図の 49.0% と 0.1 の差は丸めによるもの）

### Ablation・分析

**コンポーネント別の品質（Table 3, 1.3B、各精度設定で別々に学習、1 回の学習・5 シード、疎バリアントは疎性 90%・3 ステップ・Wan VAE）**

| Training | Attention | Linears | Qual. | Sem. | Total |
|---|---|---|---|---|---|
| Direct DMD | Dense BF16 | BF16 | 85.98 | 69.56 | 82.69 |
| Direct DMD | Sparse BF16 | BF16 | 85.61 | 72.10 | 82.91 |
| Direct DMD | Sparse NVFP4 | BF16 | 84.71 | 72.75 | 82.32 |
| Direct DMD | Dense BF16 | NVFP4 | 84.80 | 70.59 | 81.96 |
| Direct DMD | Sparse FP8 | FP8 | 85.25 | 70.68 | 82.33 |
| Direct DMD | Sparse NVFP4 | NVFP4 | 84.33 | 71.05 | 81.67 |
| Staged recipe | Sparse NVFP4 | NVFP4 | 85.28 | 72.47 | 82.72 |

（p.10, Table 3。PDF 原本の画像と一致）段階学習で完全に圧縮したモデルの Total 82.72 は、密な BF16 の対照（82.69）と同程度で、直接 NVFP4 DMD より 1.05 点高い（p.10）。

**初期化段の効き（Table 5, 1.3B・480p の 16 次元別、p.17。Ours = JetDiffusion。太字・下線は転記していない）**

| VBench dimension | Base model | Direct DMD | Ours | QAD warmup | w/o ODE init. | w/o ODE init., QAD warmup | w/o recon. reg. |
|---|---|---|---|---|---|---|---|
| Subject consistency | 91.93 | 95.81 | 95.74 | 95.86 | 95.77 | 96.75 | 94.74 |
| Background consistency | 94.13 | 93.40 | 93.80 | 94.37 | 93.85 | 95.73 | 93.12 |
| Temporal flickering | 99.25 | 98.91 | 99.25 | 99.10 | 99.23 | 99.32 | 99.32 |
| Motion smoothness | 96.83 | 98.46 | 98.21 | 98.32 | 98.65 | 98.80 | 97.75 |
| Aesthetic quality | 60.45 | 60.30 | 61.23 | 61.55 | 62.09 | 62.15 | 60.79 |
| Imaging quality | 64.94 | 65.98 | 66.74 | 65.88 | 65.55 | 65.62 | 67.43 |
| Dynamic degree | 93.89 | 86.11 | 94.17 | 91.11 | 84.44 | 72.50 | 94.72 |
| Quality | 83.52 | 84.33 | 85.28 | 85.11 | 84.73 | 84.51 | 84.83 |
| Object class | 66.65 | 78.23 | 81.41 | 76.93 | 80.89 | 73.13 | 79.59 |
| Multiple objects | 41.48 | 58.87 | 63.14 | 59.25 | 67.94 | 61.69 | 58.70 |
| Human action | 71.40 | 70.60 | 74.00 | 75.80 | 71.80 | 72.80 | 70.80 |
| Color | 72.02 | 82.95 | 79.58 | 85.40 | 81.02 | 79.89 | 80.78 |
| Spatial relationship | 65.95 | 75.81 | 77.87 | 73.64 | 81.21 | 74.72 | 73.85 |
| Scene | 29.53 | 38.60 | 37.21 | 31.86 | 39.77 | 34.19 | 33.26 |
| Appearance style | 28.73 | 28.37 | 28.69 | 28.05 | 28.52 | 28.09 | 28.18 |
| Temporal style | 22.78 | 23.07 | 23.97 | 22.83 | 23.88 | 22.64 | 23.94 |
| Overall consistency | 23.26 | 23.04 | 23.52 | 23.32 | 23.71 | 22.94 | 23.43 |
| Semantic | 64.50 | 71.05 | 72.47 | 70.54 | 73.54 | 69.71 | 70.33 |
| Total | 79.72 | 81.67 | 82.72 | 82.19 | 82.49 | 81.55 | 81.93 |

読み取れる傾向（数値は上表より）: 直接 DMD は Dynamic degree が 86.11 とベース（93.89）より下がるが、JetDiffusion は 94.17 で回復する。w/o ODE init と w/o ODE init, QAD warmup は Dynamic degree が 84.44 と 72.50 まで落ちる（p.17, Table 5）。

**14B の 16 次元別 VBench（Table 6, 5 シード pooled、各モデルは Table 1 の設定。Wan2.1-14B base と JetDiffusion-14B は 77×768×1280 で 50 / 3 ステップ、TurboDiffusion-14B と LightWan2.2-A14B は 81×720×1280 で 4 ステップ）（p.17, Table 6）**

| VBench dimension | Wan2.1-14B base | TurboDiffusion-14B | LightWan2.2-A14B | JetDiffusion-14B |
|---|---|---|---|---|
| Subject consistency | 95.89 | 96.12 | 95.68 | 95.48 |
| Background consistency | 97.80 | 93.97 | 96.60 | 95.51 |
| Temporal flickering | 99.52 | 98.50 | 98.93 | 99.04 |
| Motion smoothness | 98.69 | 99.01 | 98.10 | 97.63 |
| Aesthetic quality | 65.07 | 61.40 | 66.28 | 66.41 |
| Imaging quality | 68.43 | 72.07 | 71.24 | 69.33 |
| Dynamic degree | 42.22 | 57.22 | 52.78 | 75.83 |
| Object class | 83.29 | 83.70 | 80.51 | 89.46 |
| Multiple objects | 65.61 | 62.35 | 79.45 | 75.47 |
| Human action | 79.20 | 79.00 | 84.80 | 83.40 |
| Color | 74.87 | 78.86 | 70.79 | 84.72 |
| Spatial relationship | 76.06 | 77.99 | 84.22 | 79.96 |
| Scene | 48.14 | 43.49 | 54.88 | 53.95 |
| Appearance style | 31.55 | 29.38 | 30.35 | 30.47 |
| Temporal style | 23.38 | 22.18 | 24.24 | 24.34 |
| Overall consistency | 24.87 | 23.93 | 25.33 | 25.72 |
| Quality | 83.37 | 83.51 | 83.95 | 84.99 |
| Semantic | 75.63 | 73.82 | 78.78 | 80.32 |
| Total | 81.82 | 81.57 | 82.92 | 84.06 |

JetDiffusion-14B は Dynamic degree と Object class、Color で比較手法中の最高だが、Subject / Background consistency、Motion smoothness、Imaging quality ではベースを下回る（p.17, Table 6）。

**学習バリアントの定義（p.19-20, Appendix A.5）**: 6 つの学習バリアントはいずれも 3 ステップ、90% 疎 NVFP4 注意、NVFP4 線形、Wan VAE。Direct DMD は初期化段を使わない。Table 1 の "QAD warmup" は層再構成を QAD に置換し、ODE 初期化と再構成正則化は保持。"w/o ODE initialization" はウォームアップ段のみ残す（その QAD 版はウォームアップを QAD に置換）。"w/o reconstruction regularization" は層再構成ウォームアップと ODE 初期化を残し、後者から正則化を外す。

**シード間変動（Table 10, 5 生成シード 42-46 の平均と標本 SD, p.20）**

| Method | Warm-up | ODE initialization | Quality | Semantic | Total |
|---|---|---|---|---|---|
| 1.3B base | - | - | 83.50±1.19 | 64.50±3.38 | 79.70±1.59 |
| 1.3B DMD | None | None | 84.32±0.21 | 71.05±1.21 | 81.67±0.15 |
| 1.3B DMD | QAD | None | 84.51±0.46 | 69.71±2.51 | 81.55±0.43 |
| 1.3B DMD | Layerwise recon. | None | 84.71±0.40 | 73.54±1.54 | 82.47±0.22 |
| 1.3B DMD | QAD | w/ recon.reg. | 85.08±0.29 | 70.54±1.61 | 82.17±0.48 |
| 1.3B DMD | Layerwise recon. | w/o recon.reg. | 84.82±0.41 | 70.33±0.94 | 81.92±0.40 |
| 1.3B Ours | Layerwise recon. | w/ recon.reg. | 85.25±0.28 | 72.47±1.74 | 82.69±0.42 |
| 14B base | - | - | 83.37±1.32 | 75.63±2.07 | 81.82±1.21 |
| 14B Ours | Layerwise recon. | w/ recon.reg. | 84.98±0.40 | 80.32±0.91 | 84.05±0.21 |

- SD は固定のチェックポイントと固定の評価プロンプトでの生成シード間のばらつきであり、独立した学習ラン間のばらつきではない。pooled スコアと per-seed 平均は別の統計量で、わずかに違う（JetDiffusion-1.3B は pooled Total 82.72、平均 Total 82.69）（p.20）
- 14B の生徒の平均 Total はベースより 2.23 点高く、生徒の平均 Total の 95% 信頼区間は [83.79, 84.31]（p.20。再計算: 84.05−81.82=2.23）
- 1.3B の QAD ウォームアップとの小さな差は統計的有意とは言えないと著者が明記（p.20）

**推論時のコンポーネント入れ替え（Table 11, 再学習なし, VBench Total, p.20）**: 参照は VSQA、NVFP4 線形、Wan VAE の 3 ステップ最終モデル。1.3B は 5 シード、14B はシード 42。

| Configuration | 1.3B Total, 5 seeds | 14B Total, seed 42 |
|---|---|---|
| VSQA + NVFP4 linears + Wan VAE | 82.72 | 84.02 |
| Dense BF16 attention | 81.93 | 83.40 |
| BF16 linears | 82.75 | 84.52 |
| Dense BF16 attention + BF16 linears | 82.06 | 83.63 |
| TAEHV decoder | 82.78 | 83.78 |

密な注意や BF16 精度に戻しても、再学習なしでは Total が一貫して上がるわけではない。TAEHV の入れ替えによる Total 変化は 1.3B/14B で +0.06/−0.24（p.20, 再計算: 82.78−82.72, 83.78−84.02）。

**疎性スイープ（Table 12, 最終学習済みモデルで推論疎性のみ変更、再学習なし、RTX 5090、p.21）**: 品質は Wan VAE、1.3B は 5 シード、14B はシード 42。速度は NVFP4 線形固定の密 BF16 注意比。14B のタイミングは、BF16 モデルが RTX 5090 の 32 GB を超えるため少層モデルからの外挿。

| Sparsity | 1.3B Total | 1.3B DiT speedup | 14B Total | 14B DiT speedup |
|---|---|---|---|---|
| 70% | 82.82 | 4.13× | 84.20 | 5.44× |
| 80% | 82.79 | 4.41× | 84.52 | 6.24× |
| 90% | 82.72 | 4.87× | 84.02 | 7.26× |

70〜90% で Total の変動は 1.3B/14B で 0.10/0.50 点に留まり、DiT 速度は上がる。テスト範囲に急な品質低下は無い（p.21, 再計算: 82.82−82.72=0.10, 84.52−84.02=0.50）。

**評価設定とプロンプト拡張（Table 13, Wan2.1-1.3B のオリジナル、シード 42、Ext. = プロンプト拡張, p.21）**: Wan の推奨は CFG 6、shift 8、81×480×832、中国語の否定プロンプト。VBench の設定は CFG 6、shift 3（同解像度）。著者らのベース評価は CFG 5、shift 3、61×448×896、拡張なし。

| CFG | Shift | Frames×H×W | Ext. | Decoder | Quality | Semantic | Total |
|---|---|---|---|---|---|---|---|
| 5 | 3 | 61×448×896 | Off | Wan VAE | 84.42 | 66.10 | 80.75 |
| 5 | 3 | 61×448×896 | Off | TAEHV | 84.22 | 65.53 | 80.48 |
| 5 | 3 | 61×448×896 | On | Wan VAE | 85.29 | 81.01 | 84.43 |
| 6 | 8 | 81×480×832 | Off | Wan VAE | 84.15 | 68.34 | 80.99 |
| 6 | 8 | 81×480×832 | On | Wan VAE | 85.17 | 83.88 | 84.91 |
| 5 | 3 | 81×480×832 | Off | Wan VAE | 84.17 | 67.79 | 80.89 |
| 5 | 5 | 81×480×832 | Off | Wan VAE | 83.77 | 68.70 | 80.75 |
| 3.5 | 8 | 61×448×896 | Off | Wan VAE | 84.63 | 66.07 | 80.92 |

プロンプト拡張は本ablation で最大の効果で、Semantic を著者らの設定で 14.91 点、Wan 上流設定で 15.54 点押し上げる（再計算: 81.01−66.10=14.91、83.88−68.34=15.54）。CFG・shift・解像度の影響は小さい。Wan の公表 VBench スコアとの差の主因は、プロンプト拡張の有無と著者らは推測する（p.21）。

**プロンプト拡張時のベースと生徒（Table 14, 1.3B は 5 シード pooled、14B は 1 シード, p.22）**

| Model | Extension | Seeds | Quality | Semantic | Total |
|---|---|---|---|---|---|
| Wan2.1-1.3B | Off | 42-46 | 83.52 | 64.50 | 79.72 |
| Wan2.1-1.3B | On | 42-46 | 85.21 | 80.95 | 84.36 |
| JetDiffusion-1.3B | Off | 42-46 | 85.28 | 72.47 | 82.72 |
| JetDiffusion-1.3B | On | 42-46 | 86.20 | 81.25 | 85.21 |
| JetDiffusion-1.3B（拡張プロンプトで別途学習） | On | 42-46 | 86.00 | 82.03 | 85.20 |
| Wan2.1-14B | Off | 42 | 84.38 | 75.41 | 82.59 |
| Wan2.1-14B | On | 42 | 85.60 | 81.53 | 84.78 |
| JetDiffusion-14B | Off | 42 | 85.16 | 79.48 | 84.02 |
| JetDiffusion-14B | On | 42 | 84.84 | 83.85 | 84.64 |

- 拡張プロンプトで別途学習した JetDiffusion-1.3B は、拡張プロンプトで評価すると Quality 86.00、Semantic 82.03、Total 85.20。元のチェックポイントの拡張プロンプト評価に比べ、Semantic は 0.78 点上がり、Quality は 0.20 点下がり、Total はほぼ同じ（85.20 対 85.21）（p.21）
- 拡張ありでは JetDiffusion は 1.3B で 3 指標すべてでベースより高く、14B では同程度に留まる。14B では拡張ありの Total がベース 84.78 に対し JetDiffusion 84.64 とわずかに下回る（p.21-22, Table 14）
- Wan2.1 のみで、61 / 77 フレームの品質評価。他アーキテクチャやベースモデルの対応長を超える評価は今後の課題（p.21）

**デコーダ評価（Table 15, VBench Quality, p.22）**

| Model | Seeds | Wan VAE Quality | TAEHV Quality | Change |
|---|---|---|---|---|
| Wan2.1-1.3B base | 5 | 83.53 | 83.31 | -0.22 |
| JetDiffusion-1.3B | 5 | 85.28 | 85.37 | +0.09 |
| JetDiffusion-14B | 1(42) | 85.16 | 85.00 | -0.16 |

デコーダを変えても VBench Quality への影響は最大 0.22 点（p.22）。

**制御付き疎性・量子化ablation（p.22, Appendix A.10）**: Wan2.1-1.3B は 61×448×896（25,088 トークン）と 4×4×8 キューブ、Wan2.1-14B は 77×768×1280（76,800 トークン）と 4×8×8 キューブ。疎バリアントは 90% で同一のキューブを選ぶ。RTX 5090 では密 BF16 が [[wiki/entities/pytorch|PyTorch]] SDPA（FlashAttention-2）、疎 BF16 が FastVideo の Triton ブロック疎カーネル（PyTorch のプーリングと合成）。密・疎の低ビット版はどちらも QKᵀ と PV に NVFP4。GB300 では密 BF16・低ビットが FA4 CuTe で、低ビット 2 種は QKᵀ が NVFP4、PV が FP8。これらの演算子比較は精度の算術のみを分離せず、実装と前処理コストを含む。RTX 5090 では疎性が 5.0×/6.2×、量子化が 3.6×/3.7×、併用が 20.6×/29.9×（1.3B/14B）。GB300-14B では対応する値が 5.7×、1.7×、8.0×（p.22）。

**短いシーケンス長（Table 17, RTX 5090、デフォルトキューブ、全注意レイテンシ ms, p.24）**: 1.3B は 12 ヘッド、潜在フレームあたり 14×28 の空間グリッド、4×4×8 キューブ。14B は 40 ヘッド、24×40 グリッド、4×8×8 キューブ。チャンクあたりの潜在フレーム数を変えて掃引。VSQA は QKᵀ・PV とも NVFP4。「Dense FP4/FP8」「Dense FP4/FP4」は、QKᵀ が NVFP4 で PV がそれぞれ FP8・NVFP4。

| Model | Tokens | Dense BF16 | Dense FP4/FP8 | Dense FP4/FP4 | VSQA |
|---|---|---|---|---|---|
| 1.3B | 392 | 0.024 | 0.025 | 0.026 | 0.049 |
| 1.3B | 784 | 0.045 | 0.030 | 0.031 | 0.050 |
| 1.3B | 1,568 | 0.090 | 0.042 | 0.044 | 0.050 |
| 1.3B | 3,136 | 0.327 | 0.105 | 0.107 | 0.084 |
| 1.3B | 6,272 | 1.266 | 0.369 | 0.363 | 0.204 |
| 14B | 960 | 0.110 | 0.054 | 0.055 | 0.257 |
| 14B | 1,920 | 0.403 | 0.150 | 0.144 | 0.257 |
| 14B | 3,840 | 1.564 | 0.525 | 0.514 | 0.278 |
| 14B | 7,680 | 5.758 | 1.815 | 1.684 | 0.563 |

デフォルトキューブでは、テスト範囲で VSQA が最速になるのは 1.3B で 3,136 トークンから、14B で 3,840 トークンから。それより短いチャンクでは密な注意のほうが良く、NVFP4 と FP8 の PV の差はそこでは数マイクロ秒に過ぎない。この交差点はテストした形状とデフォルトキューブに限り、任意の配置や再調整したキューブには当てはまらない（p.24）。

**カーネルのプロファイル（Table 18, 90% 疎性、4 段の VSQA, p.24）**: 段階プロファイルは全体ベンチとは別に測るため、合計は Table 2 の演算子レイテンシと一致するとは限らない。

| Stage | RTX 5090, 1.3B | RTX 5090, 14B | GB300, 14B |
|---|---|---|---|
| Quantization/pooling and packing/tile | 0.195 (22.5%) | 1.93 (10.2%) | 4.518 (45.1%) |
| Routing | 0.033 (3.8%) | 0.18 (1.0%) | 0.257 (2.6%) |
| Fine attention | 0.485 (55.9%) | 15.66 (82.8%) | 4.538 (45.3%) |
| Combining branches/untile | 0.155 (17.9%) | 1.15 (6.1%) | 0.710 (7.1%) |

細粒度注意は段階合計の 55.9%/82.8%/45.3%、ルーティングは 1.0〜3.8% に留まる（p.24。再計算: 1.3B の段合計 0.868 ms のうち 0.485/0.868=55.9%）。

**FastVideo VSA から VSQA への GB300 全演算子ablation（Table 19, 77×768×1280、同一入力・同一選択キューブ、疎性 90%, p.25）**

| Configuration | Latency(ms) | Vs. previous | Vs. dense BF16 |
|---|---|---|---|
| FastVideo VSA, FA4 CuTe BF16 fine kernel | 17.06 | — | 4.7× |
| + Optimized pooling, mask packing, and branch combining; BF16 | 13.88 | 1.23× | 5.7× |
| + NVFP4 QK/FP8 PV, separate pooling and quantization | 10.46 | 1.33× | 7.6× |
| + Fused pooling and quantization (VSQA) | 9.98 | 1.05× | 8.0× |

最後の 2 行は同じ細粒度カーネルで、プーリング・量子化の融合のみが違う。融合は準備時間を 1.20 ms から 0.73 ms に（1.64×）、全演算子で 1.05× 速くする（本文 p.9-10 では全注意レイテンシが 10.46 から 9.98 ms）。変更の合計で VSQA は FastVideo VSA の 1.71 倍速い。13.88 ms の行は 4 バリアントablationの疎 BF16 と同じ（p.24-25）。再計算: 17.06/13.88=1.23、13.88/10.46=1.33、10.46/9.98=1.05、17.06/9.98=1.71。

**RTX 5090 14B の累積パイプラインablation（Table 20, p.25）**: 動画サイズ 77×768×1280。ベースは CFG ありの 50 ステップ。CFG を外すと 50 回の forward、次いで 3 回に減らす。Wan VAE は最終行まで固定。BF16 の 14B は RTX 5090 の 32 GB を超えるため、中間の BF16 構成は少層から外挿した DiT 時間と測定した非 DiT 時間の推定値で、最終の 3 ステップモデルは各デコーダで直接測定。

| Cumulative configuration | End-to-end latency |
|---|---|
| Base: 50 steps with CFG, dense BF16, optimized Wan VAE | 3177s |
| Remove CFG: 50 forwards | 1591s |
| Reduce to three forwards | 100.0s |
| + VSQA | 34.68s |
| + NVFP4 linears | 15.29s estimated / 15.64s measured |
| + TAEHV decoder | 11.64s measured |

3 ステップ蒸留の上に VSQA がデコーダ固定で 2.88 倍、NVFP4 線形が推定 15.29 秒の構成で 2.27 倍（測定 15.64 秒では 2.22 倍）、TAEHV への切替が測定した最終パイプラインで 1.34 倍を足す。同じ Wan デコーダでは複合パイプラインが 203 倍。推定 3,177 s の BF16 ベースと測定 11.64 s の TAEHV パイプラインを比べると 273 倍（p.25, 再計算: 100.0/34.68=2.88、34.68/15.29=2.27、34.68/15.64=2.22、15.64/11.64=1.34、3177/15.64=203、3177/11.64=272.9）。累積表の前半（3177 s → 1591 s → 100.0 s）は CFG 除去とステップ削減の寄与で、再計算では 3177/1591≒2.0 倍、1591/100.0≒15.9 倍（論文本文はこの 2 段の倍率を明記していない）。

**DMD の学習曲線（Figure 7, Wan2.1-1.3B、p.26-27, Appendix A.16）**: 段階レシピの DMD 段と直接 DMD を比較。両者は学習レシピが同一で、生徒の初期化のみが異なる。どちらも 1,000 ステップで 5 ステップごとに生徒を 1 回更新、勾配をノルム 1 でクリップ。どちらも非有限の損失・勾配ノルムは出ず、生成器損失はどちらも減少する。段階レシピの生成器損失は全期間で低く、平均は 0.173 対 0.210。直接 DMD は 200 回の生徒更新のうち 55 回でクリップ閾値を超え、段階レシピは 20 回。最大の勾配ノルムは 4.80 と 2.63（Figure 7 の図中の外れ値で、直接 DMD が約 4.8、段階レシピが約 2.6 と確認）（p.26-27, Figure 7）。曲線自体の数値は図のみで未収録。

**量子化の学習と推論（Appendix B, p.27-28, Figure 9）**: 同じプロンプトの Wan2.1-14B 720p 動画 1 本を 3 通りで生成して比較した。(1) fake 量子化の学習 forward、(2) RTX 5090 の NVFP4 QKᵀ と PV の推論、(3) GB300 の NVFP4 QKᵀ と FP8 PV の推論。3 本に目視で差は無く、fake 量子化の学習が両方の実推論カーネルに引き継がれる。

**定性的結果（Appendix C, p.28-37, Figure 10-35）**: Wan2.1-T2V-1.3B（Figure 10-15）と Wan2.1-T2V-14B（Figure 16-35）について、同一プロンプトでベースと JetDiffusion のフレーム（先頭から末尾まで等間隔 6 枚）を並べて比較。定量的な数値は無い。

### 制約・限界・失敗ケース

- 実験は Wan2.1 のみで、生成品質の評価は 61 / 77 フレーム。他アーキテクチャやベースモデルの対応長を超える長さでの評価は今後の課題と著者が明記（p.21）
- 密なベースとは設定が異なるため、比較は同一ジオメトリ・同一ステップ予算で品質差を分離していない。LightWan2.2-A14B は Wan2.2 ベース、FastWan-QAD は GB200/SM100 経路での評価で、QAD 自体の品質差とは見なさない（p.19）
- 14B の RTX 5090 のベース時間は推定値（BF16 の 14B は 32 GB を超える）。Table 12, 16, 20 の 14B 時間も外挿または推定を含む（p.19, p.21, p.23, p.25）
- 層再構成は QAD より単体品質がやや低く、教師整合を優先するトレードオフ（p.6）
- 1.3B の QAD ウォームアップとの差は統計的有意ではないと著者が認める。SD は学習ランではなく生成シード間のばらつき（p.20）
- VSQA は短いシーケンスでは逆に遅く、交差点は 1.3B で 3,136、14B で 3,840 トークン（p.24）
- GB300 では PV が NVFP4 ではなく FP8（NVFP4 の PV は速くない）。GB300 での end-to-end 119 倍は RTX 5090 の 273 倍より小さい（p.4, p.19）
- 評価は Table 1 と同様に GB200 で生成した動画（Table 23）で、効率測定は RTX 5090 と GB300（p.26）
- 倫理面: 高速化が誤解を招く・有害な合成コンテンツの作成を促す可能性、圧縮が安全機構を含むベースモデルの挙動を変える可能性。デプロイ時には圧縮モデルの安全性評価、コンテンツの安全策、AI 生成動画の明示が必要（p.11）
- 論文は生成 AI ツールを原稿の推敲に使ったと開示（p.11）

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| VSQA 注意速度向上（GB300） | 8.0×（図中 7.96×） | 14B・720p、疎性 90%、対 密 FlashAttention-4（79.44 → 9.98 ms） | (p.10, Table 2; p.10, Figure 6) |
| VSQA 注意速度向上（RTX 5090、14B） | 28.5×（Table 7）/ 29.9×（Table 2） | 疎性 90%、対 FlashAttention-2。Table 7 は多手法ベンチ、Table 2 は別ベンチ | (p.18, Table 7; p.10, Table 2) |
| VSQA 注意速度向上（RTX 5090、1.3B） | 19.2×（Table 7）/ 20.6×（Table 2） | 疎性 90%、480p | (p.18, Table 7; p.10, Table 2) |
| 対 SageSLA | 2.15〜3.06× | RTX 5090、同じ 90% 疎性 | (p.9, 5.3) |
| DiT 合計時間短縮 | 127〜307× | ベース対比、各手法の既定ステップ | (p.9, 5.3) |
| end-to-end 高速化（RTX 5090） | 273×（3177 s → 11.64 s） | 14B・720p、TAEHV、ベース推定値 | (p.19, Table 8) |
| end-to-end 高速化（GB300） | 119×（488.97 s → 4.11 s） | 14B・720p、77 フレーム | (p.19, Table 8) |
| 対 TurboDiffusion（RTX 5090） | 3.08〜4.01× | DiT 合計時間 | (p.9, 5.3) |
| 対 LightWan2.2（RTX 5090、720p） | 1.59× | DiT 合計時間 | (p.9, 5.3) |
| マッチ設定での対 TurboDiffusion / LightWan2.2 | DiT 2.48× / 1.09× | 3 ステップ、77×768×1280、RTX 5090 | (p.26, Table 22) |
| VBench Total（14B） | 84.06（ベース 81.82） | 3 ステップ、疎性 90%、NVFP4 | (p.9, Table 1) |
| VBench Total（1.3B） | 82.72（ベース 79.72） | 同上 | (p.9, Table 1) |
| 直接 DMD に対する Total 改善 | +1.05（82.72 対 81.67） | 1.3B | (p.9, Table 1) |
| 人手嗜好（対 TurboDiffusion） | 67.5% | 14B、引き分け半票 | (p.27, Figure 8) |
| 人手嗜好（対 Wan2.1 / LightWan2.2） | 49.0% / 48.5% | 14B、引き分け半票 | (p.27, Figure 8) |
| プロンプト拡張による Semantic 向上 | +14.91 / +15.54 | 1.3B ベース、著者設定 / Wan 上流設定 | (p.21, Table 13) |
| 疎性 70〜90% での Total 変動 | 0.10 / 0.50 | 1.3B / 14B | (p.21, Table 12) |
| 生成器損失の平均（DMD） | 0.173（段階）対 0.210（直接） | 1.3B、1,000 ステップ | (p.26, Appendix A.16) |
| 勾配クリップ超過回数 | 20 対 55 / 200 更新 | 段階レシピ対直接 DMD | (p.26, Appendix A.16) |
| プーリング・量子化融合 | 1.20 → 0.73 ms（1.64×） | GB300、14B、疎性 90% | (p.9, 5.3; p.25, Table 19) |
| 累積 end-to-end 内訳 | 3177 → 1591 → 100.0 → 34.68 → 15.64 → 11.64 s | RTX 5090 14B | (p.25, Table 20) |

## 未収録数値と理由

- 要旨（p.1）の「8-29x」: 本文の 8.0〜28.5 倍（Table 7）の丸め表記として本文に記載済み
- 本文中の節番号「5.2」（p.9）: 節見出しで数値ではない
- Table 1 の太字・下線（最良・次点の生徒）の位置: 表の強調書式で、最良の値は本文と上表の数値から読み取れる
- 参考文献（p.11-15）の年号・ページ番号・arXiv ID: 研究内容ではない書誌情報
- Figure 4, 5, 7 の曲線上の点の値、PCA 図の座標: 数値が本文・表に無く、図の軸も読み取れない。Figure 5 の軸範囲（コサイン類似度 0.990〜0.996 付近、RMSE 0.04〜0.06 付近、相対 L1 0.07〜0.09 付近）は目視の概略で、正確な値としては収録しない
- Appendix C のプロンプト全文中の数値や Figure 10-35 の画像: 定性比較の画像で、数値が主張に使われない
- 式中の記号の添字（k=1..3 など）や、キューブ寸法の 4×4×8 / 4×8×8 以外の定義上の定数: 定義の一部として手法節に記載済み
- 学習に使った GPU 種別・台数・学習時間: 本文・付録に記載が確認できなかったため書かない

## What it changes in the wiki

- 動画生成の高速化手法（疎注意・低ビット注意・少ステップ蒸留）の統合例として、sparse-attention、quantization-aware-training（QAT/QAD）、[[wiki/concepts/distribution-matching-distillation|distribution-matching-distillation]]（DMD）、few-step diffusion distillation の各 concept ページに事例を追記できる
- NVFP4 の動画拡散での実用例（注意・線形層とも 4bit、smoothing なし）として、既存の NVFP4 関連ページの更新候補
- 量子化と蒸留を併用するときの初期化の作法（量子化誤差は教師整合を保つ層再構成で先に潰し、その後に疎・少ステップを入れる）は、LLM の量子化・蒸留にも示唆がある設計知見として、concept 化の候補
- 比較対象（TurboDiffusion、LightWan2.2、FastWan / FastWan-QAD、SageAttention 系、SLA2、VSA）は、個別 entity / source の追加・関連付けの候補
- 動画生成の評価（VBench）で、プロンプト拡張が Semantic を 15 点前後押し上げ公表値との差の主因になるという知見は、ベンチマークの読み方のメモとして [[wiki/catalog/llm-benchmarks-catalog|llm-benchmarks-catalog]] 側の補足候補

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-core-tech-catalog]]
- [[wiki/concepts/video-diffusion-sparse-attention]]（VSA 系の動画疎注意）
- [[wiki/concepts/quantization-aware-distillation]]（QAD。本論文は層再構成を QAD の代替として提案）
- [[wiki/concepts/distribution-matching-distillation]]（DMD）
- [[wiki/concepts/nvfp4]]、[[wiki/concepts/quantization]]
- [[wiki/entities/wan]]（ベースモデル Wan2.1）
- [[wiki/sources/wan-open-and-advanced-large-scale-video-generative-models]]
- [[wiki/sources/quantization-aware-distillation-for-nvfp4-inference-accuracy-recovery]]

> Full text: [[raw/papers/JetDiffusion_Pushing_the_Speed_Limits_of_Video_Generation_with_NVFP4_Sparse_Attention]]
