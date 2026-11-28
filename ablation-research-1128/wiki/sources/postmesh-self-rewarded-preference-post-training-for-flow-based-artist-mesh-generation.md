---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/PostMesh_Self_Rewarded_Preference_Post_Training_for_Flow_Based_Artist_Mesh_Generation.pdf
sidecar: raw/papers/PostMesh_Self_Rewarded_Preference_Post_Training_for_Flow_Based_Artist_Mesh_Generation.md
tags: [paper, 3d-generation, mesh-generation, preference-optimization, dpo, flow-matching, lora, reward-design, vlm-as-judge, ablation]
confidence: high
---

# PostMesh: Self-Rewarded Preference Post-Training for Flow-Based Artist Mesh Generation

## Citation

- **タイトル**: PostMesh: Self-Rewarded Preference Post-Training for Flow-Based Artist Mesh Generation
- **著者**: Gihyun Kwon（単著。所属表記は Amazon だが、脚注で「Work done outside Amazon」と明記）(p.1)
- **発表**: 2026-11（arXiv v1 の日付表記は 25 Nov 2026、cs.CV）。査読付き venue の記載なし (p.1)
- **arXiv**: 2611.34319
- **URL**: https://arxiv.org/abs/2611.34319
- **取得・補正の記録**: OCR はレイアウトモード（PP-DocLayoutV3 + 領域別 OCR）。直読対象の p.1・p.4・p.5・p.11 を PDF 原本のページ画像と pdftotext で照合し、OCR の本文・式・数値に誤りは見つからなかった。補正したのは、OCR に無かった Figure 4 の報酬値・重み値（p.5）と、abstract の「26.98471.84」が「26.98–471.84」であること（p.1）。p.6 の Table 1 と p.8 の Table 2 も pdftotext と一致を確認した。

## Summary

- フローベース（rectified flow）の artist mesh 生成器 MeshFlow に対し、artist mesh の正解を一切使わず、自分自身のサンプルだけで行う初の後学習手法 PostMesh を提案する。拡散・フロー系の artist mesh 生成器に対する初の後学習だと著者は主張している (p.1, p.2)。
- 構成要素は 3 つ。①入力の dense mesh との整合（シルエット IoU・深度）と mesh 構造（quad strip・tessellation・sliver・頂点価数・微小/迷子成分・面数）を組み合わせた artistic mesh reward、②グループ内相対のゲートで勝ち 1 つ・重み付き負け複数に振り分けるゲーティング、③複数の負例を使う Diffusion-DPO 風のフロー選好最適化 + RPO 項 (p.1, p.3, p.5)。
- 学習は LoRA（rank 32）のみ。L40S 1 枚で 2 ラウンド合計約 10 GPU 時間 (p.12, Table 3)。
- 300 オブジェクトのテストで、MeshFlow に対し QS 0.466 → 0.804、TS 0.575 → 0.706、DFF 0.206 → 0.121、Frag. 0.743 → 0.647。時間は 2.17 s から 2.53 s への増加にとどまり、自己回帰系の 26.98〜471.84 s/mesh より 1〜2 桁速い (p.6, Table 1)。
- Claude Opus 5.5 を審査員にした盲検 VLM 選好テスト（60 オブジェクト）では、PostMesh が FastMesh に 92.5%、MeshAnything に 82.5%、MeshFlow に 80.0%、MeshAnything V2 に 72.5%、Mesh Silksong に 62.5% で選ばれた (p.6, Table 1)。
- ablation では、構造系の報酬項を外すと QS が最大 0.201 低下し、SFT のみ（QS −0.206）・RAFT（−0.323）・[[wiki/concepts/flow-grpo|Flow-GRPO]]（−0.298）はいずれもフルの設定に大きく及ばない (p.8, Table 2)。
- 一方、自己回帰系に劣る指標もある。TS は両 MeshAnything に、Frag. は MeshAnything・Mesh Silksong に、DFF は Mesh Silksong に、ECD は Mesh Silksong・FastMesh に劣る (p.6, Table 1)。また QS・TS・DFF は報酬項と重なるため改善が過大に見える可能性があり、著者は報酬が計算しない指標（細分割後の自己交差・非多様体辺・UV）と VLM 評価で補っている (p.7, p.8)。
- 限界として、artist mesh の「正しさ」に単一基準はなく報酬は万人向けの正解ではないこと、自動指標と VLM 評価は完全な測定ではないこと、seed によって出力が悪化し得ることを著者自身が認めている (p.8, p.13)。

## Key claims

### 何が新しいか（核心）

- **拡散・フロー系 artist mesh 生成器への初の後学習**。自己回帰（AR）モデルでは DeepMesh・Mesh-RFT（DPO）、QuadGPT（tDPO）、Mesh-Pro（オンライン RL）が token 尤度に対する選好最適化・RL で進歩してきたが、拡散・フロー系に同様の後学習をした例は著者の知る限りない、というのが位置づけ (p.2)。
- **artist mesh を使わない自己学習**。教師となる artist mesh は、学習データ・報酬・勝ち負けの選択のいずれにも加えない。モデルは自分のサンプルだけで学習する (p.3)。
- **フロー系に固有の困難への対処**。MeshFlow は frozen・非微分の MeshVAE デコーダの後ろにあり、位相の欠陥（細長い三角形、断片化）はデコード後にしか現れず、[[wiki/concepts/flow-matching|flow-matching]] 損失は見ない (p.2, p.3)。また token 尤度が無い。そこで、完成サンプルの潜在 z0 に再ノイズを乗せたときのデノイズ誤差を尤度の代理にする（Diffusion-DPO と同じ発想）(p.5)。
- **入力整合 + 構造の合成報酬**。シルエット IoU・深度で入力との整合を保ちつつ、quad strip / tessellation / sliver / 価数 / 微小・迷子成分 / 面数で artist 好みの構造へ誘導する。著者は、artist mesh なしでこの両立を図る報酬としては初だと主張する (p.2)。
- **ゲーティング + 複数負例の重み付き選好損失**。グループ（16 サンプル）内の相対判定で勝ち 1・負け複数に変換し、各負例を報酬差で重み付けして使う (p.3, p.5)。
- Related Work の位置づけ: 拡散・フロー系の MeshCraft（FAE 潜在上のフロー transformer）・PolyFlow・LATO・LATO.2（頂点フローと接続フローに分解）・PolyDiff・TriFlow・MeshFlow のいずれも、RL や選好の後学習段階を報告していないと著者は述べる (p.2)。AR 系の後学習は token 尤度に作用する（例: Mesh-RFT は face-masked DPO + トポロジースコア）が、本研究の方策は token 尤度を持たず frozen・非微分デコーダの後ろにあるフローモデルである (p.2)。
- 比較する先行 3D 後学習として、DreamReward（text-to-3D の人間選好報酬）、DSO（物理シミュレータ帰還）、同時期の DHO（オンライン RL）と Flow3D-OPD（DPO 教師からの蒸留）が挙げられ、これらは iso-surface の dense geometry を出すフロー生成器を対象にする点で、本研究（frozen・非微分デコーダの後ろの artist mesh）と異なる (p.2)。

### 手法

**全体像（3.1）**

- ベースは MeshFlow（Li et al.）。artist mesh を頂点ごとの潜在 z0 に符号化し、rectified-flow [[wiki/concepts/transformer|transformer]] v_θ(z_σ, σ, c) が ε − z0 を、z_σ = (1−σ)z0 + σε に沿って予測する。条件 c は dense 入力メッシュ I の表面サンプル。frozen デコーダが z0 から頂点・辺・3-clique の面を作る (p.2, p.3)。なお著者は、SIGGRAPH 2026 の equivariant flow matching の別の「MeshFlow」（Sun et al.）とは無関係であると断っている (p.2)。
- 学習は自己学習。LoRA アダプタだけを学習する (p.3)。各 dense 入力に対しモデルが 16 サンプルのグループを生成し、デコードして報酬で採点、ゲートで勝ち w と重み付き負け l_j を選び、DPO + RPO で LoRA を更新する。次のラウンドは新しい入力・更新後のモデルで繰り返す (p.3, Figure 3)。

**artistic mesh reward（3.2）**

入力整合の 2 項は、出力 O と I を I のフレーム内の固定視点で描画し、視点平均で採点する。構造項は出力のみで評価する (p.3)。

1. シルエット IoU: IoU = |S_O ∩ S_I| / |S_O ∪ S_I|（式 1）。欠けた部品（椅子の脚、取っ手）や余分な塊を検出する。アウトライン内部（オフセット、反転面）は見えないという限界があり、他の項で補う (p.3, p.4)。
2. 深度一致: 両シルエットが覆う画素での平均深度差 depth_L1 = (1/|S_O ∩ S_I|) Σ |d_O(p) − d_I(p)|（式 2）。単位はバウンディングボックス対角線。沈んだ座面、膨らんだ側面、厚みの違いを検出する。IoU と深度は描画比較であり、特定の三角形分割・構造を好まない (p.4)。
3. Quad strip & tessellation: まず隣接する三角形ペアを quad に併合する（ほぼ共面 10° 以内・和集合が凸 quad・全角が [45°, 135°]・最小角の大きい順に貪欲）。残りが三角形集合 T、併合 quad が Q (p.4)。
   - QS = (1/|Q|)·|{q ∈ π : π ∈ Π が ring または |π| ≥ 4}|（式 3）。ring か長さ 4 以上の strip 上にある quad の割合。QuadGPT・Mesh-Pro の quad ring / line に着想を得ている (p.4)。
   - TS = 0.4τ1 + 0.2τ2 + 0.3τ3 + 0.1τ4（式 4、Mesh-RFT の位相スコア）。τ1 は quad 比 |Q|/(|Q|+|T|)、τ2 は直角度 1 − (1/|Q|) ΣΣ |θ_{q,k} − 90°| / 360°、τ3 は対辺・辺長の均等さ、τ4 は隣接 quad 形状の類似 (p.4)。式の詳細は Sec. D (p.11, p.12)。
   - 著者の整理では、TS は quad 単体の形の良さ（近傍の連結性に限る）、QS は quad が strip / ring に続く度合い（より広い連結性）を測る。どちらも形状には盲目なので、IoU・深度と対にする (p.4)。
4. Sliver: s_sliver = Σ_{f∈T, α_f<5°} A_f / Σ_{f∈F} A_f（式 5）。quad に併合されなかった最小角 5° 未満の針状三角形の面積割合。個数でなく面積なので、面を横切る長い sliver は少数の小さな sliver より重く罰される (p.4)。
5. 頂点価数: s_val = |{v ∈ V : deg(v) ≤ 2 または deg(v) ≥ 10}| / |V|（式 6）。価数 10 以上は細い三角形の扇のハブ（pole）、2 以下は単一三角形に属する孤立角。artist も角などに pole を置くため、極端な価数のみ罰する (p.4)。
6. 微小・迷子成分: t_frag-n は log(1 + n_tiny)（n_tiny は面数 4 以下の成分数）、t_frag-stray は迷子成分（面積が表面の 1% 未満で境界辺を持つか面数 4 以下）の面積割合 s_stray。個数と面積で相補。実パーツの融合は報酬しない（artist mesh は複数パーツ。ゲートが群に比べパーツが著しく少ないサンプルを棄却）(p.4)。
7. 面数の帯: r_fc = clip(1 − |log2(F/F_t)| / b, 0, 1)（式 7）。F_t は入力から予測した目標面数。目標で 1、両側で帯幅 b 内で下がる。対数なので目標の 2 倍と半分は同じコスト。学習中の面の削り落とし（この項なしの学習で起きたと記述。ablation 表の結果ではない）と、dense 入力のコピーを抑える (p.4)。

**全体報酬（式 8、付録 C 式 13）**

- 各項（r_dens 以外）は 2 つの固定アンカー間で [0,1] に線形写像し、重み和で r を得る。本文は重みの和を 1 と書く (p.5)。ただし付録の係数と一致しない（下記）。
- 実際の重み（小数第 2 位に丸め）は、sil と depth が各 0.2、QS 0.15、TS 0.1、sliver 0.05、val 0.05、frag-n と frag-stray が各 0.1、r_dens 0.15(p.11)。付録の丸め後の係数を足すと 0.2+0.2+0.15+0.1+0.05+0.05+0.1+0.1+0.15 = 1.10 になり、本文の「和は 1」と一致しない。論文内の不整合であり、丸めで説明できる差ではない（pdftotext とページ画像の両方で p.11 の係数を確認。再計算は本ページの算出）。
- 面数項（本文の r_fc）は付録で r_dens として、r_dens = clip(1 − |log2(F/F_t)|/2.5, 0, 1)、F_t = exp(4.60 + 0.471 ln F_ref8) と定義される。F_ref8 は事前学習モデルが同入力で作った 8 サンプルの面数中央値。帯幅 b = 2.5 なので、目標より 2^2.5 ≈ 5.7 倍多いか少ない面数で 0 になる (p.11)。
- 描画は 8 視点平均。n_tiny は共有辺で連結した成分（重複頂点統合後）で数える (p.11)。

**ゲーティング（3.3、付録 B、Table 4）**

- 群内の中央値などと比べ「不自然」なサンプルをゲートで落とす。落ちる条件は、I への Chamfer または Hausdorff 距離が群中央値より大きく外れる、反転面や微小成分が群より多い、実パーツが著しく少ない、デコード失敗 (p.5)。
- 勝ち w はゲートを通過したサンプルのうち r 最大。負けは ①ゲート失敗の全サンプル（報酬に関わらず重み ω = 1）、②ゲート通過で w より群標準偏差の半分を超えて低いサンプル (p.5)。
- 最後に、w が I への忠実度・被覆・面数・中心位置のいずれかで負けより悪いペアは捨てる。選好でそれらを犠牲にする取引を教えないため (p.5)。
- ゲート通過の負けの ω は、w との報酬差を、その入力の最大差で割った値。ゲート失敗は 1 (p.5, p.11)。ω は中心オフセットフィルタの前に計算し、フィルタ後に再スケールしない。報酬の標準偏差が 0.01 未満の入力と、負例が残らない入力はスキップ。1 回の更新で入力あたり最大 3 個の負例を使う (p.11)。
- Figure 4 の実例（16 サンプル中の 6 つ）では、勝ちが r = 0.749、ゲート通過の負けが r = 0.701（ω = 0.23）、0.673（ω = 0.36）、0.638（ω = 0.53）、0.538（ω = 1.00）、ゲート失敗が r = 0.356（ω = 1）(p.5, Figure 4)。報酬差から ω を再計算すると、(0.749−0.701)/(0.749−0.538) ≈ 0.23、(0.749−0.673)/0.211 ≈ 0.36、(0.749−0.638)/0.211 ≈ 0.53 で図の値と一致した。

ゲート基準（Table 4、群内相対）(p.12, Table 4):

| 区分 | ルール | 確認対象 | 閾値 |
|---|---|---|---|
| ゲート | CD gate | 忠実度 | I への CD ≤ 1.15 × 群中央値 |
| ゲート | HD gate | 忠実度・外れ値 | I への HD ≤ 1.15 × 群中央値 |
| ゲート | Flip gate | 向き | I に対する反転面割合 ≤ 群中央値 + 0.02 |
| ゲート | Tiny-component gate | 断片化 | 微小成分数 ≤ 1.5 × 群中央値 + 5 |
| ゲート | Part-floor gate | 実パーツの融合防止 | 迷子でないパーツ数 ≥ 0.5 × 群中央値 |
| ゲート | Decode gate | 妥当性 | メッシュにデコードできる |
| 負例・ペアフィルタ（w vs. l） | Clear preference | ゲート通過の l が明確に悪い | r(l) < r(w) − 0.5 std(r)（群内） |
| 負例・ペアフィルタ（w vs. l） | Fidelity filter | w が CD で悪くない | CD_I(w) ≤ 1.02 CD_I(l) |
| 負例・ペアフィルタ（w vs. l） | Coverage filter | w が I の未被覆面積で悪くない | uncovered_I(w) ≤ uncovered_I(l) + 0.002 |
| 負例・ペアフィルタ（w vs. l） | Face filter | 面の削り落とし防止 | faces(w) ≥ 0.70 faces(l) |
| 負例・ペアフィルタ（w vs. l） | Centre-offset filter | w が bbox 中心のずれで悪くない | off(w) ≤ off(l) + 0.001 |

- 適用順序: 忠実度・被覆フィルタはゲート通過の負けに、面数フィルタは両種に、中心オフセットフィルタは最後に全てに適用する (p.11)。

**選好損失（3.4）**

- 尤度の代理: ℓ_θ(z0) = (1/|z0|) ‖v_θ(z_σ, σ, c) − (ε − z0)‖²（式 9）。入力ごとに 1 組の (ε, σ) を w と負例で共有し、差がノイズでなくサンプルから来るようにする (p.5)。
- 凍結参照に対する相対マージン: d_j = (ℓ_θ(w) − ℓ_ref(w)) − (ℓ_θ(l_j) − ℓ_ref(l_j))（式 10）。ℓ_ref は凍結した事前学習 MeshFlow の誤差。d_j < 0 は w への適合が l_j より改善したことを意味する。実質の変化だけを見るので、最初から簡単だったサンプルは学習に寄与しない (p.5)。
- 複数負例: L_DPO = Σ_j ω_j φ(d_j) / Σ_j ω_j（式 11）。1 入力 1 ペアではなく群の全ての負例が寄与し、更新ごとに負例が多ければランダム部分集合を引き直す (p.5)。
- φ(d) = softplus(β/2 · d) = −log sigmoid(−β/2 · d)。w が明確に好まれていればコストは小さく、l_j が好まれると線形に増える。β が切り替えの鋭さを決め、β = 2000 (p.5, p.15, Table 7)。
- RPO 項: L = L_DPO + γ ℓ_θ(w)（式 12）。DPO だけだと、負例の誤差がより大きく上がる限り両方の誤差が上がっても満たせるため、勝ち自体の尤度を直接罰して保つ。γ = 1.0 (p.6, p.15, Table 7)。RPO を外した（DPO のみ）1 回の学習は結論が出ず、RPO の効果は確立されていない、と著者は書いている (p.6)。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| ベースモデル | 事前学習済み MeshFlow、geometry mode（dense mesh 条件のみ）。LoRA アダプタのみ学習 | (p.12, Table 3) |
| LoRA | rank 32、α = 64、weight 1、self-attention attn1（q, k, v, out）と MLP（fc1, fc2）、96 モジュール | (p.12, Table 3) |
| LoRA を attn1 に限る理由 | geometry mode では cross-attention（attn2）アダプタの勾配が厳密にゼロのため除外 | (p.11) |
| 参照モデル | アダプタを無効にしたネットワーク | (p.11) |
| サンプラ | 公開されている 28 ステップ ODE、guidance 1.0、LoRA は未マージ（学習データ生成と評価の両方） | (p.12, Table 3) |
| レンダラ | 8 視点（方位 0°, 45°, …, 315°、仰角 20°）、透視、視野角 40°、距離 1.6、512²、入力バウンディングボックス基準（中心、1/対角線スケール）、GPU で 1 メッシュ 0.135 s | (p.12, Table 3) |
| ハードウェア | NVIDIA L40S（48GB VRAM）1 枚（学習・サンプリング・レンダリング・生成） | (p.12, Table 3) |
| 学習時間 | 2 ラウンド合計で約 10 GPU 時間（サンプリング・採点・更新を含む） | (p.12, Table 3) |
| 群サイズ | 入力ごとに 16 サンプル | (p.3) |
| β | 2000 | (p.15, Table 7) |
| RPO 重み γ | 1.0 | (p.15, Table 7) |
| 負例数 | 入力・更新あたり最大 3、一様ランダム部分集合を更新ごとに引き直し | (p.15, Table 7) |
| ノイズ水準 | 入力ごとに共有 1 組の (ε, σ)、σ = 3u/(1+2u)、u ~ U(0,1)、[10^-3, 1] にクランプ | (p.15, Table 7) |
| オプティマイザ | AdamW、学習率 10^-4、weight decay 10^-4、betas (0.9, 0.999)、20 更新の線形ウォームアップ後は定数、勾配ノルムクリップ 1.0 | (p.15, Table 7) |
| バッチ | 1 更新あたり 4 入力、入力ごとの損失を平均 | (p.15, Table 7) |
| 更新数・ラウンド | 1 ラウンド 1,000 更新、各ラウンドで 2,000 オブジェクトのプールから新しい 1,000 入力、計 2 ラウンド | (p.15, Table 7) |

- 学習データ: Objaverse から面数 100k 以下のオブジェクト。学習入力は評価と重ならない 2,000 オブジェクトのプール。2 ラウンドの自己学習で、1 ラウンド 1,000 イテレーション・1,000 オブジェクト。次ラウンドは新しい 1,000 入力で同じ手順を前ラウンドの上に適用する (p.6)。
- ラウンド間の差: 第 1 ラウンドは報酬・ゲートの旧版（シルエットと深度の項なし）、第 2 ラウンドは第 1 ラウンドのモデルから開始し、3 章の最終版の報酬・ゲートを使う (p.11)。
- テストデータ: Objaverse からランダムに集めた dense オブジェクト 300 個（適切な面数帯）。ablation 用にはさらに独立した 200 個。テストオブジェクトには対応する artist mesh がある (p.6)。VLM 評価用の 60 個はテスト 300 個とは別 (p.6, p.8)。
- ベースライン: 自己回帰の MeshAnything、MeshAnything V2、Mesh Silksong、FastMesh（頂点のみ自己回帰・面は 1 パス）。フロー系は MeshFlow（ベースモデル）のみ (p.6)。
- 評価指標（Table 1。artist mesh に対する忠実度と、quad 併合後のトポロジー）(p.6):
  - CD, HD（×100）: 出力と artist mesh 上のサンプル点間の Chamfer / Hausdorff 距離。平均誤差と最悪誤差。
  - ECD（×100）: 鋭いエッジ上のサンプル点間の Chamfer 距離（折り目がどれだけ保たれるか）。
  - QS: ring または 4 以上の strip 上にある併合 quad の割合（式 3）。
  - TS: Mesh-RFT スコア（式 4）。
  - DFF: 欠陥面（境界辺・非多様体辺上、自己交差、退化、迷子断片内）の面積割合。artist が修復すべき量。
  - Frag.: artist mesh より小さい成分（面積 1% 未満）が 5 個以上多い出力の割合。
  - SI（×100）: Loop 細分割 2 回後に自己交差する面の割合。
  - NME（×100）: 3 面以上が共有する辺の割合（half-edge 構造や多くのツールが受け付けない）。
  - UV△: 同一の自動展開後の、artist mesh との UV チャート数（1k 面あたり）の絶対差。
  - Faces: 平均面数。s/mesh: L40S 1 枚での 1 メッシュあたり秒数。
- 指標の計算詳細（付録 D）(p.11, p.12, p.13):
  - CD/HD: MeshFlow の評価プロトコルに従い、artist mesh を [−0.5, 0.5] の単位立方体にスケールし、出力にも同じ変換を適用。各 5,000 点をサンプルし point_cloud_utils で計算。変更点は、サンプリング seed をオブジェクトごとに固定したこと (p.11)。
  - ECD: メッシュあたり 100k 点をサンプル。点が edge sample となるのは、近傍（最大 24 点・ε = 0.01 以内）での |n_i · n_j| の最小値が 0.2 未満のとき。どちらかの edge sample が 50 点未満だと未定義で、Table 1 の平均は定義できた 290〜294 オブジェクトで取っている (p.11)。
  - Quad 併合: 10° 以内で共面・和集合が凸 quad・全角 [45°, 135°] の三角形ペアを候補とし、最小角の大きい順に貪欲に各三角形を最大 1 回だけ使う。QS・TS・sliver 項・全手法で同一の併合を使う (p.11)。
  - QS: 各 quad は対辺ペアごとに 2 ノードを持つ。両ノードの辺ペアに属し、ちょうど 2 quad が共有する辺を介してノードを連結する。strip は連結成分。ring は 3 ノード以上で全ノードの次数が 2。|π| は異なる quad 数。Q が空なら QS = 0 (p.11)。
  - TS: τ1 = |Q| / max(1, |Q| + |T|)。τ2 は直角度。ρ_q は対辺比の大きい方。τ3 は ρ_q の平均の逆数の 1/2 と、平均辺長 / 最大辺長の平均の 1/2 の和。τ4 は少なくとも 1 つの他 quad と辺を共有する quad Q′ について、近傍 N(q) との ρ の差で 1/(1 + 平均差) を平均。Q が空なら τ2 = τ3 = τ4 = 0（Q′ が空なら τ4 = 0）(p.11, p.12)。
  - Sliver・価数: 価数 deg(v) は三角形メッシュ上の辺数で、quad の対角線も含む (p.12)。
  - DFF: 境界・非多様体辺上、成分内で自己交差、迷子断片（面積 0.5% 未満で開いているか面数 4 以下）、退化面（面積が全体の 10^-9 未満）の面積割合。自己交差は面積の 95% を覆う成分（最大 50）ごとに検査する。FastMesh は予測した隣接の 3-clique をすべて残すため、面積の大半が非多様体辺上にあり DFF が 0.990 になる (p.12)。
  - Frag.: 出力が GT より 5 個以上多く小成分（面積 1% 未満）を持てば「導入された断片化」。Frag. はその出力の割合。断片化は単調には変わらない。V_obj（3 seed 平均の成分数）で、最終モデルは 200 オブジェクト中 156 で事前学習 MeshFlow より GT の成分数に近く（5 件は同点）、35 オブジェクトでは事前学習の成分数が GT を上回り最終モデルは下回る (p.12)。
  - Faces と s/mesh: s/mesh はハーネスが記録した 1 メッシュあたりの生成時間を、L40S 1 枚・バッチ 1 で 300 テストオブジェクト平均したもの。Table 5 の古典手法は CPU で動かす (p.12)。

### 主結果

**Table 1: 定量スコア（300 テストオブジェクト）**

| Method | TS↑ | QS↑ | DFF↓ | Frag.↓ | CD↓ | HD↓ | ECD↓ | SI↓ | NME↓ | UV△↓ | Faces | s/mesh↓ | VLM pref. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Autoregressive** | | | | | | | | | | | | | |
| FastMesh V4K [12] | 0.559 | 0.035 | 0.990 | 1.000 | 3.247 | 8.315 | 5.736 | 35.33 | 79.43 | 450.53 | 12490 | 26.98 | 92.5% |
| MeshAnything [3] | 0.746 | 0.756 | 0.319 | 0.317 | 5.055 | 15.624 | 9.823 | 11.07 | 2.88 | 166.74 | 439 | 68.73 | 82.5% |
| MeshAnything V2 [4] | 0.782 | 0.776 | 0.335 | 0.620 | 4.704 | 14.496 | 9.556 | 12.35 | 4.63 | 121.55 | 1045 | 73.77 | 72.5% |
| Mesh Silksong [27] | 0.708 | 0.790 | 0.090 | 0.533 | 2.981 | 9.735 | 5.654 | 2.52 | 1.88 | 63.55 | 2344 | 471.84 | 62.5% |
| **Flow-based** | | | | | | | | | | | | | |
| MeshFlow [15] | 0.575 | 0.466 | 0.206 | 0.743 | 2.760 | 6.169 | 8.149 | 3.43 | 11.04 | 84.26 | 609 | 2.17 | 80.0% |
| PostMesh (MeshFlow + ours) | 0.706 | 0.804 | 0.121 | 0.647 | 2.697 | 6.089 | 8.123 | 1.50 | 4.78 | 70.08 | 728 | 2.53 | - |

（p.6, Table 1。CD・HD・ECD・SI・NME は ×100。QS・TS・DFF・Frag. は割合。VLM pref. は PostMesh を各手法と比べたときの盲検 VLM 選好率で、テスト 300 個とは別の 60 オブジェクト。表は pdftotext と照合済み）

- キャプション・本文の読み取り（p.6, Table 1; p.6, p.7, p.8）:
  - PostMesh は QS が全手法で最高。TS は Mesh Silksong と同程度で、両 MeshAnything モデルにやや及ばず、FastMesh を上回る。
  - DFF は Mesh Silksong を除くどの baseline よりも低い。Frag. は MeshFlow より低いが、多くの自己回帰 baseline より高い。MeshAnything V2 とは同程度、MeshAnything・Mesh Silksong より悪い。
  - CD と HD は全手法で最小。FastMesh と Mesh Silksong は MeshFlow・PostMesh より CD・HD が高く、入力形状の保持は PostMesh 側が良い。
  - ECD は Mesh Silksong・FastMesh の方が良い。著者は、面数が数倍多く（2344 と 12490 に対し PostMesh は 728）鋭いエッジを保ちやすいためと推測している。面数が近い両 MeshAnything モデルに対しては、MeshFlow・PostMesh が CD・HD・ECD の 3 指標で明確に良い。
  - 速度: PostMesh は 2.53 s で MeshFlow の 2.17 s にほぼ並び、自己回帰モデルより 1〜2 桁速い。abstract は 2.53 s 対 26.98〜471.84 s と記す (p.1)。再計算すると 26.98/2.53 ≈ 10.7 倍、471.84/2.53 ≈ 186.5 倍。
- MeshFlow に対する PostMesh の差分（Table 1 から再計算、p.6, Table 1）:

| 指標 | MeshFlow | PostMesh | 差分（再計算） |
|---|---|---|---|
| TS | 0.575 | 0.706 | +0.131 |
| QS | 0.466 | 0.804 | +0.338 |
| DFF | 0.206 | 0.121 | −0.085 |
| Frag. | 0.743 | 0.647 | −0.096 |
| CD | 2.760 | 2.697 | −0.063 |
| HD | 6.169 | 6.089 | −0.080 |
| ECD | 8.149 | 8.123 | −0.026 |
| SI | 3.43 | 1.50 | −1.93 |
| NME | 11.04 | 4.78 | −6.26 |
| UV△ | 84.26 | 70.08 | −14.18 |
| Faces | 609 | 728 | +119 |
| s/mesh | 2.17 | 2.53 | +0.36 |

- 本文は「PostMesh は基底モデルに対し QS・TS・DFF・Frag. を改善し、CD・HD はわずかに低く、面数は増える」と述べる (p.7)。CD・HD は小さいほど良い指標（↓）なので、この低下は改善に当たる（Table 1 の差分は CD −0.063・HD −0.080。p.6, Table 1）。
- 報酬と重なる指標への懸念に対する追加評価（p.7, p.8）: QS・TS・DFF は報酬項と重なるため、報酬が計算しない性質（Loop 細分割への頑健性、非多様体辺、自動 UV 展開）を同じ出力で測った。細分割後の反転・自己交差する面は約半分、非多様体辺は半分未満、UV 展開はわずかに良い。

**Table 6（付録 F）: 追加のメッシュ品質指標（300 テストオブジェクト、オブジェクト平均）**

| Method | Flip↓ | Self-int.↓ | Crease↓ | NM edge↓ | Charts† ↓ |
|---|---|---|---|---|---|
| FastMesh [12] | 0.09 | 35.33 | 0.13 | 79.43 | 450.5 |
| MeshAnything [3] | 1.83 | 11.07 | 2.31 | 2.88 | 166.7 |
| MeshAnything V2 [4] | 1.34 | 12.35 | 2.45 | 4.63 | 121.6 |
| Mesh Silksong [27] | 0.77 | 2.52 | 0.66 | 1.88 | 63.6 |
| MeshFlow [15] | 1.10 | 3.43 | 0.39 | 11.04 | 84.3 |
| PostMesh | 0.51 | 1.50 | 0.16 | 4.78 | 70.1 |

（p.14, Table 6。Flip / Self-int. / Crease は Loop 細分割 ×2 後。Flip・self-int.・crease・NM edge は面または辺の割合（%）。† は 1,000 面あたりのチャート数の、artist mesh との オブジェクトごとの距離）

- 付録 F の読み取り（p.13）:
  - Loop 細分割 2 回後、PostMesh は MeshFlow に対し反転面が約半分（0.51% 対 1.10%）、自己交差面が半分未満（1.50% 対 3.43%）、極端な折れ目（隣接面法線が 120° 超）に接する面が半分未満（0.16% 対 0.39%）。再計算: 0.51/1.10 ≈ 0.46、1.50/3.43 ≈ 0.44、0.16/0.39 ≈ 0.41。
  - 自己交差の割合は全手法で最小。flip と crease は FastMesh（面が非常に密で面あたりの割合が薄まる）を除いて最小。
  - 非多様体辺は MeshFlow の半分未満（4.78% 対 11.04%）、FastMesh よりはるかに少なく、MeshAnything V2 と同程度、MeshAnything・Mesh Silksong よりは多い。再計算: 4.78/11.04 ≈ 0.43。
  - UV 展開では、チャート数が artist mesh に近く（70.1 対 84.3 で MeshFlow よりわずかに改善）、Mesh Silksong を除く他のどの手法よりも近い。
  - 計測法: Loop 細分割は 2 レベル。1 本または 3 本以上の面が接する辺は crease として固定。flip は元の親面の法線と逆向きの面の割合、self-int. は pymeshlab の自己交差検査で選ばれた面の割合、crease は 2 面の法線が 120° 超異なる辺に触れる面の割合（artist の 90° ハードエッジは極端な crease ではない）。NM edge は 3 面以上が接する辺の割合。UV は出力に UV が無いため、全メッシュを同一の自動 unwrapper（xatlas 0.0.11、既定設定）で展開し、1,000 面あたりのチャート数について artist mesh との |x − x_artist| を報告する（artist mesh にも理想のチャート数は無い）(p.13)。
  - 注: Table 6 の FastMesh・MeshAnything 等の Self-int. と NM edge の列は Table 1 の SI・NME の列と同値（35.33 / 79.43 など）。Table 6 の Charts 列も Table 1 の UV△ を丸めた値（450.5 ≒ 450.53 等）(p.6, Table 1; p.14, Table 6)。

**Table 5（付録 E）: dense 入力・古典的メッシュ簡略化・リメッシュとの比較（300 テストオブジェクト）**

| Method | TS↑ | QS↑ | DFF↓ | Frag.↓ | CD↓ | HD↓ | ECD↓ | Faces | s/mesh↓ |
|---|---|---|---|---|---|---|---|---|---|
| **Reference levels** | | | | | | | | | |
| Dense input | 0.655 | 0.711 | 0.000 | 0.083 | 2.299 | 5.615 | 3.711 | 95091 | - |
| **Decimation and remeshing of C1** | | | | | | | | | |
| QEM | 0.527 | 0.321 | 0.024 | 0.083 | 2.343 | 6.132 | 4.902 | 611 | 3.45 |
| Isotropic remeshing | 0.492 | 0.169 | 0.014 | 0.083 | 2.471 | 7.845 | 7.484 | 1442 | 10.24 |
| **Flow-based generation** | | | | | | | | | |
| MeshFlow [15] | 0.575 | 0.466 | 0.206 | 0.743 | 2.760 | 6.169 | 8.149 | 609 | 2.17 |
| PostMesh (MeshFlow + ours) | 0.706 | 0.804 | 0.121 | 0.647 | 2.697 | 6.089 | 8.123 | 728 | 2.53 |

（p.14, Table 5。CD・HD・ECD は ×100。「C1」はキャプション・見出しの文字どおりで、定義は本文に無く、参照先の解釈は未確認）

- 古典手法の設定（付録 E）: QEM は pymeshlab の quadric edge collapse（境界・面の向き・トポロジーを保持）で、面数を MeshFlow の出力に揃える。Isotropic remeshing は pymeshlab の explicit isotropic remeshing で、面数が MeshFlow の面数帯に入るよう辺長を選ぶ（feature angle 60°、surface distance check 1%）。キャプションの注記では、GT の面数予算は PostMesh が見ない artist mesh から来る。古典手法は CPU で実行 (p.12, p.14, Table 5)。
- 読み取り: モデルベースの手法は QS・TS で古典アルゴリズムより良く、artist 好みのメッシュ生成に優れる。一方、古典リメッシュは dense 構造を強く保つため、断片化と DFF が極端に低い（形状を厳密に追従するため）(p.12, p.13)。

**盲検 VLM 選好テスト（4.3、付録 G）**

- 動機: QS と TS は報酬項なので、これらの改善は「報酬への適合」にすぎない可能性がある。報酬が使わない確認が要る。プロの artist による評価は本来望ましいが、この規模では高コスト (p.8)。
- 審査員: Claude Opus 5.5。上級 3D artist としてプロダクション向けにメッシュを審査する役を与え、エッジフローとトポロジー、三角形の品質（sliver の少なさ・適切な密度）、清潔さ（浮遊断片・穴・反転面が無い）、入力形状への忠実度を重視させる (p.8)。付録では、審査員が熟練した graphic artist を模す必要があるため、最先端の商用 VLM を選んだとしている (p.13)。
- 手順: 二者択一の強制選択。審査員は dense 入力のレンダリングと、A・B とだけ記した 2 候補を、両方の順序で見る。60 オブジェクト（テストとは別）(p.8)。PostMesh と他手法を 1 つずつ比較し、1 回の呼び出しで 3 枚の画像を見せる。入力は shaded のみ、各候補は 4 つの固定視点（方位 30°, 120°, 210°, 300°、仰角 25°）の 2×2 シートで、フラットシェーディング・1px のワイヤーフレーム・裏面を赤で着色、いずれも dense 入力のフレーム。各ペアを両順序で判定し、オブジェクトごとのスコアは PostMesh が選ばれた順序の割合、W はその平均（両順序で判定が割れたオブジェクトは 0.5 として数える）(p.13)。
- 結果: PostMesh は MeshFlow・FastMesh・両 MeshAnything モデルより好まれ、Mesh Silksong にはわずかに好まれた（62.5%）(p.8)。数値は Table 1 の VLM pref. 列（FastMesh 92.5%、MeshAnything 82.5%、MeshAnything V2 72.5%、Mesh Silksong 62.5%、MeshFlow 80.0%）(p.6, Table 1)。
- プロンプト（Figure 6）: system は「プロダクション用メッシュを審査する上級 3D artist。画像から見えることだけで丁寧に公平に判断する」趣旨。INTRO は、入力 dense mesh（グレーの shaded・4 視点 2×2）と候補 A・B（同じ視点・カメラ・スケール、三角形の辺を細い暗線で描画、裏面は赤着色で反転面や穴・開いた境界越しの内側を示す）の説明。QUESTION は、どちらが入力に対するより良い artist 品質のメッシュかを、①エッジフローとトポロジー（形に沿う規則的で意図的な辺配置か、混沌・ノイズ的な三角形分割か）②三角形の品質（形が良い・細い sliver や針状が少ない・形状に見合った密度）③清潔さ（迷子の浮遊断片・穴・欠落・反転面が無い）④形状への忠実度、の 4 点を合わせて評価させる。A/B の順序はランダムで情報を持たない。出力は 1 つの JSON（rationale は 60 語以内、choice は "A" か "B"、引き分け不可）のみ (p.14, Figure 6)。

**定性的結果（4.4、付録 I）**

- FastMesh は断片化が激しく、各面が極小で過分割。MeshAnything 系は入力形状に沿って artist らしくなるが、不完全な出力や細い sliver 三角形が多い。最新の Mesh Silksong は構造と入力整合の良い高品質な artist mesh を出すが、一部で生成が不完全 (p.8)。
- MeshFlow は入力形状に従うが、樽（keg）のような面に長く細い三角形を敷く。PostMesh は形状を完全に保ち、多くの行でより規則的な配置を与え、断片化や不規則な形が出ない (p.8)。
- 自己回帰出力の一部はトークン上限に達して不完全になる。Mesh Silksong は 300 出力中 51 件（17%）が 10240 トークンの上限に達し、MeshAnything V2 は 300 出力中 82 件（27%）が上限で止まった (p.8)。
- Figure 5（比較）・Figure 9・10（さらなる比較）・Figure 8（ablation 定性）は画像のみ。数値なし。

### Ablation・分析

**Table 2: ablation（テストとは別の 200 オブジェクト）**

| 設定 | QS↑ | TS↑ | DFF↓ | Frag.↓ |
|---|---|---|---|---|
| Full setting（絶対値） | 0.746 | 0.672 | 0.111 | 0.663 |
| **報酬項を除去（フルとの差）** | | | | |
| −tess./sliv./val. | −0.201 | −0.066 | +0.033 | −0.045 |
| −strips/tess. | −0.142 | −0.044 | +0.018 | +0.047 |
| −silhouette | −0.055 | −0.020 | −0.008 | −0.025 |
| −depth | −0.097 | −0.033 | +0.013 | +0.035 |
| −tiny/stray | −0.045 | −0.011 | +0.039 | +0.017 |
| **その他の後学習目的（フルとの差）** | | | | |
| SFT only | −0.206 | −0.055 | +0.091 | +0.137 |
| RAFT [7] | −0.323 | −0.099 | +0.182 | +0.205 |
| Flow-GRPO [16] | −0.298 | −0.095 | +0.102 | +0.145 |

（p.8, Table 2。1 行目のみ絶対値で、他の行はフルの設定との差。同じ候補で 1 要素ずつ除いて再学習）

絶対値への換算（Full setting + 差分で再計算。論文には無く、本ページの算出値）(p.8, Table 2):

| 設定 | QS | TS | DFF | Frag. |
|---|---|---|---|---|
| Full setting | 0.746 | 0.672 | 0.111 | 0.663 |
| −tess./sliv./val. | 0.545 | 0.606 | 0.144 | 0.618 |
| −strips/tess. | 0.604 | 0.628 | 0.129 | 0.710 |
| −silhouette | 0.691 | 0.652 | 0.103 | 0.638 |
| −depth | 0.649 | 0.639 | 0.124 | 0.698 |
| −tiny/stray | 0.701 | 0.661 | 0.150 | 0.680 |
| SFT only | 0.540 | 0.617 | 0.202 | 0.800 |
| RAFT | 0.423 | 0.573 | 0.293 | 0.868 |
| Flow-GRPO | 0.448 | 0.577 | 0.213 | 0.808 |

- 報酬項: quad strip と tessellation の項を外すと QS・TS の落ち幅が最大級で、sliver・価数の項も一緒に外すとさらに大きく落ちる (p.8)。Table 2 の行ラベルでは前者が「−strips/tess.」（QS −0.142、TS −0.044）、後者が「−tess./sliv./val.」（QS −0.201、TS −0.066）。なお本文は「strip・tessellation と sliver・valence を一緒に外す」と書き、付録の定性図 8 の説明は「tessellation・sliver・valence の項なし」と書く（strips の含否に表記の揺れがある）(p.8, p.13)。
- シルエット IoU または深度一致を外しても QS・TS は下がる (p.8)。一方、整合項を外すと CD のような整合指標がわずかに改善するとキャプションは述べる（詳細は appendix としているが、本資料の付録には該当する表が見当たらない）(p.8, Table 2)。
- 微小・迷子成分の項を外すと QS が下がり DFF が上がる。迷子項が断片化欠陥に関係していることを示唆する (p.8)。
- SFT only（勝ちサンプルに対し選好目的なしで微調整）は QS の利得の大半を失い、DFF と断片化が悪化する。改善を担うのは選択ではなく選好損失である (p.8)。
- RAFT と Flow-GRPO はフルの設定を大きく下回り、QS はそれぞれ 0.32・0.30 低く（表では −0.323・−0.298）、DFF・断片化も悪い (p.8, Table 2)。
- 導入部の主張: 勝ちサンプルへの模倣（RAFT）は本研究で出力をより断片化させた（Table 2）。flow-matching 損失のみで報酬選択サンプルを微調整すると、選好最適化の quad 構造の利得の大半を失う（4.5 節）(p.2)。
- RPO 項の有無: DPO のみの 1 回の学習は結論が出ず、利点は確立されていない (p.6)。
- 定性 ablation（Figure 8、付録 I）: フル設定は学校バスの側面や机の下の床板を、かなり均等な面で覆う。tessellation・sliver・valence の項を外す、または tiny/stray の項を外すと、同じ面に長細い三角形と扇が現れる。SFT only は小三角形の多い不規則な配置。深度項なしでは配置が密で不均一、シルエット項なしはこの 2 例ではフルに最も近い。平均では、すべての arm の QS が Table 2 でフルより低く、最大の低下は tessellation・sliver・valence 項なしと SFT only (p.13)。
- 断片化の非単調性: Frag. は単調に変わらない（V_obj で 156/200 オブジェクトが GT に近づく一方、35 オブジェクトでは事前学習の成分数が GT 超・最終モデルが GT 未満）(p.12)。
- 学習設計上の分析的記述: アダプタ配置は attn1 のみ（attn2 は勾配ゼロ）(p.11)。面数項の目的は、学習中の面削減と dense 入力のコピーを防ぐこと (p.4)。

### 制約・限界・失敗ケース

- artist mesh に単一の標準はなく、artist により好みが違うため、報酬は万人にとっての正解ではない。artist mesh の評価は主観的で、自動指標と VLM 研究は完全な測定ではない。著者はそれでも、価値は「選んだ基準に向けて高速フロー生成器を artist mesh なしで後学習できることを示した」方法にある、とする (p.8)。
- 失敗例（Figure 7）: 構造と形状整合は改善するが、不均衡なメッシュや微小成分が残ることがある。フローモデルの性質上、seed によって出力が悪くなり得る (p.13, p.14)。
- 評価面の限界: ECD は PostMesh が Mesh Silksong・FastMesh に劣る（面数の違いが理由と推測）(p.6, Table 1; p.7)。Frag. は MeshAnything・Mesh Silksong に劣り、DFF は Mesh Silksong に劣る (p.7)。TS は両 MeshAnything モデルにやや劣る (p.7)。
- 報酬と評価指標の重なり: QS・TS・DFF は報酬項と重なるため、報酬への最適化の効果が過大に見える可能性があり、追加指標（細分割・非多様体・UV）と VLM 評価で補っている (p.7, p.8)。VLM 評価の審査員は単一モデル（Claude Opus 5.5）で、60 オブジェクト・単一プロンプト。プロの artist による評価は未実施 (p.8)。
- RPO 項の効果は未確立（DPO のみの実験 1 回が結論に至らず）(p.6)。
- 学習・評価は Objaverse のオブジェクトと MeshFlow の geometry mode（dense mesh 条件のみ）に限る (p.6, p.11)。他のフロー系生成器や条件付けへの適用は検証されていない（本文に記述なし。評価範囲から読み取れる範囲の記述）。
- 以下の点は本文に記述が無く確認できなかった: 報酬アンカーの具体値、重み λ のチューニング過程、ラウンド数を増やしたときの挙動、ブラインド VLM 評価の審査員バイアスの検証、複数 seed での分散（Table 1 に標準誤差や信頼区間なし）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| QS（PostMesh / MeshFlow） | 0.804 / 0.466 | 300 テストオブジェクト | (p.6, Table 1) |
| TS（PostMesh / MeshFlow） | 0.706 / 0.575 | 同上 | (p.6, Table 1) |
| DFF（PostMesh / MeshFlow） | 0.121 / 0.206 | 同上 | (p.6, Table 1) |
| Frag.（PostMesh / MeshFlow） | 0.647 / 0.743 | 同上 | (p.6, Table 1) |
| CD / HD（PostMesh） | 2.697 / 6.089 | ×100、全手法で最小 | (p.6, Table 1) |
| 速度（PostMesh） | 2.53 s/mesh（MeshFlow 2.17 s） | L40S 1 枚・バッチ 1 | (p.6, Table 1) |
| 自己回帰の速度 | 26.98〜471.84 s/mesh | FastMesh V4K 26.98、Mesh Silksong 471.84 | (p.1; p.6, Table 1) |
| VLM 選好率（PostMesh 勝ち） | FastMesh 92.5%、MeshAnything 82.5%、MeshFlow 80.0%、MeshAnything V2 72.5%、Mesh Silksong 62.5% | Claude Opus 5.5・60 オブジェクト・両順序 | (p.6, Table 1) |
| 細分割後の自己交差面 | 1.50%（MeshFlow 3.43%） | Loop ×2・全手法で最小 | (p.14, Table 6) |
| 非多様体辺 | 4.78%（MeshFlow 11.04%） | 300 テストオブジェクト | (p.14, Table 6) |
| ablation の QS 低下（最大の報酬項） | −0.201（−tess./sliv./val.） | 200 オブジェクト、Full QS 0.746 | (p.8, Table 2) |
| SFT only の QS 低下 | −0.206 | 同上 | (p.8, Table 2) |
| RAFT / Flow-GRPO の QS 低下 | −0.323 / −0.298 | 同上 | (p.8, Table 2) |
| 学習コスト | 約 10 GPU 時間（2 ラウンド） | L40S 1 枚 | (p.12, Table 3) |
| LoRA | rank 32、α = 64、96 モジュール | attn1 と MLP | (p.12, Table 3) |
| β / γ | 2000 / 1.0 | 損失設定 | (p.15, Table 7) |
| トークン上限による不完全出力 | Mesh Silksong 51/300（17%）、MeshAnything V2 82/300（27%） | Silksong の上限 10240 トークン | (p.8) |
| 古典手法との比較 QS | QEM 0.321、Isotropic 0.169（PostMesh 0.804） | 300 テストオブジェクト | (p.14, Table 5) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ・arXiv ID・会議名（p.9, p.10）: 研究内容ではない書誌情報。
- 式中の係数・定数のうち、定義式に含めて記述した値（式 1〜13 の閾値 5°, 10, 4 など）は本文の該当箇所に載せている。Sec. D の定義式中の数字（τ2 の 90°/360°、τ4 の 1 など）は式の一部としてのみ記載。
- Figure 1〜3, 5, 7〜10 の画像内の数値（図は OCR 対象外）: 図中に読み取れる数値は Figure 4 の報酬値と重みのみで、これは収録済み（p.5, Figure 4）。他の図は定性比較で数値を持たない。
- Figure 6 の VLM プロンプト中の連番（1〜4、Image 1〜3）: 研究結果の数値ではないため。
- ページ番号・図表番号・節番号・脚注記号・本文中の引用番号（例: MeshGPT [26]、DeepMesh [34]、EdgeRunner [29]、節 3.4）: 研究内容ではない。check_coverage の未収録候補 26・34・29・3.4 はこれに該当する。
- 出所不明候補（レポートにあって論文に無い数値）は、再計算した差分・比・絶対値換算（本文で「再計算」「算出」と明記）と、arXiv ID である。Figure 4 の値は原本画像で確認済みの数値。付録の重み係数の合計 1.10（再計算）は本文の「和は 1」と食い違う論文内の不整合として本文に記述した。
- Table 6 の Charts 列の丸め値は Table 1 の UV△ と同一データの丸めなので、Table 6 に別表として収録した（重複の説明のみ）。

## What it changes in the wiki

- **選好最適化のモダリティ拡張**: DPO / RPO / GRPO をフロー系 3D 生成器へ適用した具体例。[[wiki/concepts/flow-matching]] 生成器での Flow-GRPO と RAFT と SFT のみの比較（Table 2）は、フロー生成モデルに対する選好損失の ablation として使える。更新候補は [[wiki/concepts/dpo]]・Diffusion-DPO・RPO・[[wiki/concepts/grpo]]（[[wiki/concepts/flow-grpo]]）・RAFT のページ。
- **報酬設計とゲーティング**: 尤度を持たないモデルでは、再ノイズ後のデノイズ誤差を尤度の代理にし、凍結参照との差でマージンを取る設計。ルール型報酬（検証可能な幾何・位相指標）で教師なしに構造を誘導する例。ゲートで失敗サンプルを ω = 1 の負例にする点は、[[wiki/concepts/reward-hacking]] 対策として参考になる。
- **VLM を審査員にした評価**: 報酬に使わない指標として VLM 選好テストを置き、報酬との重なりを切り分ける設計。審査員が Claude Opus 5.5 である点は、[[wiki/concepts/llm-as-a-judge]] への事例追加候補。
- **3D / artist mesh 生成**（[[wiki/concepts/3d-generation]] 参照）: MeshFlow・MeshAnything・Mesh Silksong・FastMesh・QuadGPT・Mesh-RFT などのエンティティ新規または追記候補。
- Curator の重点（中華系モデル・最近の学習手法・[[wiki/concepts/alignment|アライメント]]・ablation・VLM 学習）との関係: [[wiki/concepts/alignment]] 手法（[[wiki/concepts/dpo]] + RPO + 自己学習）と ablation の数値が該当する。中華系モデル（Qwen3.8・GLM-5.3・DeepSeek-V4.1）や VLM 学習に直接関わる内容は無い。

- LoRA 後学習の設定例（rank 32・attn1 + MLP）は [[wiki/concepts/lora]] への追記候補。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/dpo]] / [[wiki/concepts/grpo]] / [[wiki/concepts/flow-grpo]] / [[wiki/concepts/flow-matching]]
- [[wiki/concepts/alignment]] / [[wiki/concepts/reward-hacking]] / [[wiki/concepts/llm-as-a-judge]] / [[wiki/concepts/lora]] / [[wiki/concepts/3d-generation]]

> Full text: [[raw/papers/PostMesh_Self_Rewarded_Preference_Post_Training_for_Flow_Based_Artist_Mesh_Generation]]
