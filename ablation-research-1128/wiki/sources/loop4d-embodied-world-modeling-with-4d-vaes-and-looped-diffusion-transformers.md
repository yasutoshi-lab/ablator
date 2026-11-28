---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Loop4D_Embodied_World_Modeling_with_4D_VAEs_and_Looped_Diffusion_Transformers.pdf
sidecar: raw/papers/Loop4D_Embodied_World_Modeling_with_4D_VAEs_and_Looped_Diffusion_Transformers.md
tags: [paper, world-model, video-generation, vae, looped-transformer, robotics]
confidence: high
---

# Loop4D: Embodied World Modeling with 4D VAEs and Looped Diffusion Transformers

## Citation

- **タイトル**: Loop4D: Embodied World Modeling with 4D VAEs and Looped Diffusion Transformers
- **著者**: Gen Li（浙江大学）, Fan Luo（清華大学）ほか（Mengjun Lin, Shu Han, Bohan Li, Hao Zhao。所属は清華大学・ウィスコンシン大学マディソン校・上海交通大学）。Gen Li と Fan Luo は同等貢献 (p.1)
- **発表**: 2026-11 / venue 記載なし（arXiv プレプリント）
- **arXiv**: 2611.34199
- **URL**: https://arxiv.org/abs/2611.34199
- **OCR 方式 / 直読補正**: レイアウトモード OCR（GLM-OCR）を正とした。要直読ページは 0 件で、PDF 原本との突き合わせによる補正はなし。図ページ（p.1, 3, 5, 6, 7, 8）のグラフ内数値は読んでいない（Fig. 8 は数値が本文にしか無い）。本文は 9 ページ、p.9〜12 は LLM 利用声明と参考文献のみで、付録（supplementary）は PDF に含まれない。

## Summary

ロボット操作の結果予測のため、RGB とポイントマップ（カメラ座標系 XYZ）を同時に生成する 4D ワールドモデル Loop4D を提案する。4D VAE は RGB VAE（予測再構成＋幾何ガイド付きロボット領域教師）と、事前学習済み RGB VAE を凍結してアダプタだけ学習する geometry VAE からなる (p.3, p.4)。生成器の Dual-Stream Looped Diffusion [[wiki/concepts/transformer|Transformer]] は、事前学習ブロックの中間層をループさせ、RGB と XYZ のストリームを共有重みで処理する (p.4)。Robot4DGen データセットで、1.3B モデルは simulation の gFVD/gFID 449.33/49.37 を達成し 14B の Wan2.1 と 22B の LTX-2.3 を上回った (p.6, Table 2)。5B モデルは simulation で 421.04/41.96 (p.7, Table 2)。ループ 2 回の 5B は非ループ 5B に対し gFVD 618.032 → 511.161 (p.8, Table 6)。simulation の把持タスク平均成功率は Loop4D 33.3%、Robot4DGen 16.7%、Diffusion Policy 10.0% (p.7, Table 3)。

## Key claims

### 何が新しいか（核心）

- 主張 1: 汎用ビデオ VAE の圧縮はロボットアーム周辺にアーチファクトを生み、RGB 再構成の目的は metric な幾何を明示的に監督しない。そこで、事前学習 RGB 表現を保ったまま幾何と予測能力だけを学習する「選択的適応」を採る (p.2)。論文は「事前学習 RGB prior の保持が VAE を幾何へ適応するうえで本質的」と述べる (p.2)。
- 主張 2: 既存のループ戦略 [10, 33, 44] を 4D 生成にそのまま適用しても予測品質が安定して上がらない。追加ループがロボット領域の予測を悪化させる場合があり、RGB と幾何で必要な更新量も異なる (p.2)。これに対し (i) ループごとの予測教師とロボット領域の非劣化制約、(ii) RGB と XYZ の更新量を別々に調整する軽量な共有ゲート、の 2 つを加える (p.2)。
- 主張 3: 少ないパラメータでも追加計算（ループ）で、より大きなモデルに近い生成品質へ近づけられる (p.2)。
- 既存研究との差分: LoopedDiT [10] は各ノイズ除去呼び出し内で Transformer ブロックを繰り返し、中間教師で反復洗練を支える。Loop4D はこれを RGB-XYZ の結合ストリームへ拡張し、ロボット領域非劣化制約と適応的モダリティ更新を加える (p.3)。Robot4DGen [37] は幾何整合な RGB-D 未来を生成し、PointWorld [21] は行動条件付きの 3D 運動をモデル化する。Loop4D は初期観測とテキスト指示からの未来 RGB-XYZ 生成に焦点を当て、タスク適応コーデックと再帰予測を研究する (p.2, p.3)。

### 手法

**全体設定 (p.3)**: 初期 RGB-D 観測とテキスト指示から、未来の RGB フレーム I ∈ R^{T×H×W×3} と、同形状の整列したカメラ座標 XYZ マップ G を予測する (p.3)。RGB コーデック (E_I, D_I) と幾何コーデック (E_G, D_G) が整列した時空間潜在 z^I, z^G を作る。まず RGB VAE を学習し、次に geometry VAE を初期化・適応し（RGB prior を保持）、両 VAE を凍結して Dual-Stream Looped Diffusion Transformer を学習し、2 つの潜在系列を同時生成して復号する (p.3)。

**RGB VAE（3.1節, p.3）**
- 予測再構成: 時空間圧縮は、大きく動くロボット領域で時間連続性を弱める。再構成と予測学習を組み合わせる [78]。I = [I_obs, I_future] として、観測部分のみから全クリップを再構成する。Î^pred = D_I([E_I(I_obs), 0]) (Eq. 1) (p.3)。保持した潜在位置はゼロ埋めで、デコーダが未来フレームをエンコーダに見せずに予測できる。全クリップ再構成も残し、予測ステップを確率 p でサンプルする: L_RGB = (1−p) L_rec + p L_pred (Eq. 2) (p.3)。
- L_rec は、全クリップ L1、マスク正規化したロボット領域教師、幾何ワーピングの組合せ。L_pred は観測フレームと未来フレームを別々に監督し、未来のロボット領域を重視し、観測から未来への遷移を含むロボット領域の時間的 RGB 差分を合わせる (p.3)。詳細は supplementary 参照とされ、本 PDF には無い。
- 幾何ガイド付き RGB 教師: 大きなロボット運動は、VAE 圧縮後にアームの重なりアーチファクトや外観の不整合を生む。4D VAE が外観と幾何の両方を扱う点を利用し、同期した視点 a, b と時刻 t で、目的ピクセル q に対応するソース画素を求める（Eq. 3）: X_t^b(q) = BackProj_b(q, d_t^b(q))、p_t(q) = Proj_a(T_{b→a} X_t^b(q)) (p.3)。BackProj は正解深度でピクセルを 3D へ持ち上げ、T_{b→a} がカメラ a へ変換し、Proj_a がソース画像へ射影する。すべて既知のカメラ較正を使う (p.3)。再構成したソース RGB をその位置でサンプルして Î_t^{a→b}(q) = Î_t^{a,rec}(p_t(q)) を得る (Eq. 4) (p.3)。ℓ_warp は、ワープした再構成と観測ターゲット画像の平均絶対 RGB 誤差で、有効なロボット対応のみで計算する。両視点でロボットとラベルされ、深度に基づく可視性チェックを満たす画素だけを含める。再構成時のみ適用し、予測学習と補完的に働く (p.3)。

**Geometry VAE（3.2節, p.4）**
- XYZ マップを RGB 入力範囲 [−1, 1] に再スケールすると入力インターフェースは合うが、幾何と外観の統計差は消えない。制約なしの微調整は prior を弱めうるため、RGB バックボーンを保って幾何の補正だけ学ぶ軽量適応を採る (p.4)。
- 適応: 幾何コーデックを学習済み RGB VAE から初期化し、エンコーダとデコーダを凍結する。正規化 XYZ Ḡ に対し、凍結エンコーダ出力を z_0^G = E_G^0(Ḡ) とし、軽量な残差アダプタで z^G = z_0^G + α A_φ(z_0^G) (Eq. 5) を作り、Ĝ = D_G^0(z^G) で復号する (p.4)。アダプタの出力層はゼロ初期化し、初期状態で継承写像を保つ。さらに L_prior = ||z^G − z_0^G||_1 で潜在の変化を制約する（z_0^G は固定）(p.4)。
- 頑健な幾何教師: 深度外れ値への感度を下げるため、二乗座標誤差に Huber 項を加える。表面法線も監督して局所的な向きを制約し、表面の歪みを抑える。点マップ再構成目的 [82] に従い、L_G = L_xyz + λ_n L_normal + L_aux + λ_z L_prior (Eq. 6) を最適化する (p.4)。L_xyz は正規化 XYZ 上の二乗誤差と Huber 損失の組合せ。L_normal は、metric XYZ から空間有限差分で計算した法線のコサイン不一致。L_aux は metric 深度、マルチスケールのパッチ中心深度、空間 XYZ 勾配に対する重み付き L1 の組合せ。すべての幾何項は有効なサポートを要する。エンコーダの平均値を使い、元の潜在正規化を保ち、追加の KL ペナルティは課さない (p.4)。

**Dual-Stream Looped Diffusion Transformer（3.3節, p.4）**
- 動機: 小さいモデルは重みのメモリが少なく実用的。共有層再帰で、パラメータ数を固定したまま実効深度を増やし、明示的な推論トークン無しで内部表現を反復洗練する。4D 生成では RGB 外観と XYZ 幾何が同じ進化するシーンを記述するため、洗練が両者を協調させる必要がある (p.4)。
- デュアルストリーム再帰: RGB と XYZ は別の隠れ状態を持ち、Transformer 重みは共有する。各共有ブロック F_l が両ストリームを処理し、学習済み線形接続 B_l が RGB 特徴を幾何ストリームへ注入する（Eq. 7）: h^I_{l+1} = F_l(h^I_l; c)、h^G_{l+1} = F_l(h^G_l; c) + B_l(sg(h^I_{l+1}))。c はノイズ時刻とテキスト条件、sg は横方向接続での勾配停止 (p.4)。
- 構造: 事前学習ブロックをすべて保持し、プレフィックス P、再帰する中間部 C_θ、サフィックス S に分ける。e_τ をノイズ入り RGB・幾何潜在の埋め込み、h_r を r ラウンド後の対の隠れ状態として（Eq. 8）: h_0 = P(e_τ; c)、h_r = C_θ(h_{r−1}; c)（r = 1..R）、û_r = H(S(h_r; c))（H は共有予測ヘッド）(p.4)。各ラウンドは同じ中間ブロックと RGB→XYZ 接続を再利用し、隠れ状態を直接次ラウンドへ渡す。サフィックスと予測ヘッドはラウンドごとの教師を与えるが、出力は再帰へ戻さない。全ラウンドは 1 回のノイズ除去呼び出し内で起き、ノイズ時刻・テキスト・初期フレーム条件は固定。再帰層内にはパラメータ無しの Exclusive Self Attention (XSA) [72] も適用する (p.4)。
- ループ洗練制約: サンプルとモダリティ m ∈ {I, G} ごとに、連続ループ間でのロボット領域誤差の増加を罰する（Eq. 9）: ℓ_robot^{r,m} = max(0, E_r^m − sg(E_{r−1}^m))。E_r^m はループ r でのロボット領域の [[wiki/concepts/flow-matching|flow-matching]] 誤差。これをサンプル・モダリティ・ループにわたり集約し、ループごとの flow-matching 教師と合わせる。追加ループがロボット領域の予測を悪化させるのを抑える。実装詳細は supplementary 参照 (p.4)。
- 適応的モダリティ更新: RGB とポイントマップは同じ更新量から等しく利益を得るとは限らない。h_r^m = h_{r−1}^m + g_r^m Δh_r^m（Eq. 10）、Δh_r^m = h̃_r^m − h_{r−1}^m は候補増分 (p.4)。2 ループ目以降、軽量ネットワークが、現在状態と候補増分のプール要約から、サンプルとモダリティごとにスカラー g_r^m ∈ (0,1) を予測する。最初のループは不変（g_1^m = 1）。ゲートはモダリティとループで共有され、既存の予測目的だけで学習され（追加アノテーション不要）、パラメータ増はループ数に比例しない小さな固定量 (p.4)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| データセット | Robot4DGen データセット。多視点 RGB-D デモンストレーション。simulation 3 タスク・実世界 4 タスク | (p.5) |
| 解像度 | 640×480 で動画生成 | (p.5) |
| RGB 再構成指標 | rFVD、SSIM、PSNR (dB) | (p.5) |
| 生成指標 | gFVD、gFID（条件フレームは除外） | (p.5) |
| 幾何指標 | 深度 AbsRel、閾値精度 δ1 (1.25) | (p.5) |
| 把持評価 | タスク成功率。3 タスク、手法・タスクごとに 10 試行、デモと初期化は揃える | (p.5, p.6) |
| 再構成ベースライン | MotionCrafter、HunyuanVideo、CogVideoX、LTX-2.3、Wan2.1、Wan2.2、Robot4DGen の各 VAE | (p.5) |
| 生成ベースライン | 動画生成: Wan2.1、Wan2.2、LTX-2.3。4D 生成: 4DNeX、Robot4DGen。参考: 4D Gaussian（再構成基準） | (p.5) |
| 把持ベースライン | Diffusion Policy (DP)、Robot4DGen | (p.5) |
| Loop4D の規模 | 1.3B と 5B。ループ回数 R = 2（Table 6 の looped 変種すべて） | (p.7, Table 2; p.8, Table 6) |
| ループ層 | Fig. 8(b) の比較では早期 (0–10)・中間 (10–20)・後期 (20–30)・全バックボーン、R = 2 | (p.8) |
| 計算量の定義 | DiT 学習 FLOPs は 1 サンプルの順伝播＋逆伝播（checkpoint 再計算は除く）。時間は 50 ステップ推論のノイズ除去遅延 (s/video) | (p.8, Table 6) |
| 学習設定 | GPU 種別・台数・時間・学習トークン数・学習率等は本 PDF の本文に記載なし（supplementary にあると推測） | — |
| ベースラインの扱い | Table 2 のベースラインはすべて本データセットで fine-tune | (p.7, Table 2) |

### 主結果

**VAE 再構成**: Loop4D は両ドメインで SSIM・PSNR・深度 AbsRel が最良。Wan2.2 に対し AbsRel を simulation で 9.9%、実世界で 34.4% 低減。実世界の δ1 は 99.99% (p.5)。（再計算: (0.0121−0.0109)/0.0121 = 9.9%、(0.0122−0.0080)/0.0122 = 34.4%、一致。）なお rFVD は Loop4D が最良ではなく、simulation では HunyuanVideo 15.45、Wan2.2 15.71 などより悪い（22.77）。実世界 rFVD でも HunyuanVideo 11.06 が最良（Loop4D は 24.14）。実世界 δ1 では Robot4DGen（99.81）を Loop4D（99.99）が上回る。simulation の δ1 は Robot4DGen（99.47）が Loop4D（99.38）より高い。

| Method | Sim rFVD↓ | Sim SSIM↑ | Sim PSNR↑ | Sim AbsRel↓ | Sim δ1↑ | Real rFVD↓ | Real SSIM↑ | Real PSNR↑ | Real AbsRel↓ | Real δ1↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| MotionCrafter VAE | 81.93 | 0.9024 | 32.14 | 0.0143 | 99.36 | 56.56 | 0.9498 | 33.59 | 0.0142 | 99.40 |
| HunyuanVideo VAE | 15.45 | 0.9563 | 36.60 | 0.0112 | 99.33 | 11.06 | 0.9700 | 38.89 | 0.0121 | 99.02 |
| CogVideoX VAE | 18.28 | 0.9610 | 37.16 | 0.0232 | 99.05 | 21.39 | 0.9736 | 38.17 | 0.0256 | 98.55 |
| LTX-2.3 VAE | 22.67 | 0.9437 | 34.78 | 0.0169 | 98.67 | 27.31 | 0.9669 | 37.03 | 0.0189 | 97.91 |
| Wan2.1 VAE | 21.47 | 0.9545 | 36.31 | 0.0238 | 99.11 | 15.33 | 0.9711 | 38.24 | 0.0261 | 98.61 |
| Wan2.2 VAE | 15.71 | 0.9649 | 37.34 | 0.0121 | 99.34 | 14.48 | 0.9703 | 38.92 | 0.0122 | 99.01 |
| Robot4DGen VAE | 72.72 | 0.9044 | 32.23 | 0.0114 | 99.47 | 109.2 | 0.9390 | 32.12 | 0.0088 | 99.81 |
| Loop4D VAE (ours) | 22.77 | 0.9669 | 37.38 | 0.0109 | 99.38 | 24.14 | 0.9773 | 39.38 | 0.0080 | 99.99 |

（p.6, Table 1。列見出しは Simulation tasks / Real-world tasks の下に RGB（rFVD, SSIM, PSNR）と Geometry（AbsRel, δ1）。キャプションは「4D VAE は主流 VAE の大半を上回る」。表中の太字位置は OCR で保持されていない。上記の「最良」は表の値から確認した。実世界 AbsRel は Robot4DGen の 0.0088 より Loop4D の 0.0080 が良い。）

**未来 4D 動画生成**: 1.3B モデルは simulation で gFVD/gFID 449.33/49.37 を達成し、14B Wan2.1 と 22B LTX-2.3 を上回る。両変種は両ドメインで gFID と深度 AbsRel において Robot4DGen を上回る。5B は 1.3B に対して報告全指標を改善し、両ドメインで報告中最良の gFID と AbsRel を達成 (p.6)。実世界の gFVD については、Wan2.1-14B（668.84）が Loop4D-1.3B（738.77）・Loop4D-5B（721.24）より低く、LTX-2.3（699.17）も Loop4D-5B より低い（表の値からの確認）。

| Method | Params (M) | Sim gFVD↓ | Sim gFID↓ | Sim AbsRel↓ | Sim δ1↑ | Real gFVD↓ | Real gFID↓ | Real AbsRel↓ | Real δ1↑ |
|---|---|---|---|---|---|---|---|---|---|
| LTX-2.3 22B | 22000 | 502.82 | 60.46 | N/A | N/A | 699.17 | 62.72 | N/A | N/A |
| Wan2.1-14B | 14000 | 574.92 | 55.36 | N/A | N/A | 668.84 | 47.65 | N/A | N/A |
| Wan2.2-5B | 5000 | 669.06 | 64.29 | N/A | N/A | 785.91 | 61.04 | N/A | N/A |
| 4D Gaussian† | N/A | 1838.1 | 185.8 | 1.1266 | 10.93 | 2543.3 | 201.3 | 0.6973 | 7.430 |
| 4DNeX | 14000 | 831.26 | 64.47 | 0.2352 | 68.07 | 927.87 | 61.20 | 0.1676 | 75.58 |
| Robot4DGen | 2400 | 682.44 | 91.70 | 0.1131 | 89.55 | 918.23 | 134.2 | 0.1473 | 83.52 |
| Loop4D-1.3B (ours) | 1300 | 449.33 | 49.37 | 0.0588 | 93.67 | 738.77 | 53.89 | 0.0964 | 92.73 |
| Loop4D-5B (ours) | 5000 | 421.04 | 41.96 | 0.0483 | 94.74 | 721.24 | 41.63 | 0.0831 | 93.11 |

（p.7, Table 2。† は「同等の生成バックボーンを持たない再構成ベースライン」。ベースラインはすべて本データセットで fine-tune。）

**下流ロボット操作（simulation）**: Robot4DGen に従い 3 タスクを手法・タスクごとに 10 試行、デモと初期化は揃える。Loop4D は Diffusion Policy と Robot4DGen より平均成功率が高い。動画ベースの成功率が低いのは、共有実行パイプラインの軌道復元と制御の誤差も一因かもしれない、と論文は注記する (p.6, p.7)。

| Method | Cereal | Spatula | Apple | Avg. |
|---|---|---|---|---|
| Diffusion Policy | 0.1 | 0.0 | 0.2 | 10.0 |
| Robot4DGen | 0.3 | 0.1 | 0.1 | 16.7 |
| Loop4D (ours) | 0.5 | 0.2 | 0.3 | 33.3 |

（p.7, Table 3。キャプションは「Task success rate (%)」だが、タスク列は 0〜1 の比率、Avg. はパーセント表記で、表内で単位が揃っていない。10 試行なので 0.1 = 1/10 成功と解釈でき、平均は非加重の 3 タスク平均と一致（再計算: (0.1+0.0+0.2)/3 = 10.0、(0.3+0.1+0.1)/3 = 16.7、(0.5+0.2+0.3)/3 = 33.3）。この単位解釈は推測。）

### Ablation・分析

**RGB VAE の目的 (Table 4)**: 予測学習と幾何ガイド付きワーピングを ablate。予測再構成を外すと再構成は良くなる（rFVD 19.01 < 22.77）が、下流の生成は改善しない。再構成忠実度だけでは生成品質が決まらないことを示す [69] (p.6)。幾何教師を外した場合も rFVD は 24.61 で Loop4D VAE の 22.77 とほぼ同等で、SSIM・PSNR はごく僅差。

| (a) RGB reconstruction | rFVD↓ | SSIM↑ | PSNR↑ |
|---|---|---|---|
| w/o Predictive Reconstruction | 19.01 | 0.9696 | 37.86 |
| w/o Geometric Supervision | 24.61 | 0.9664 | 37.36 |
| Loop4D VAE | 22.77 | 0.9669 | 37.38 |

| (b) Downstream video generation | FVD↓ | FID↓ | PSNR↑ |
|---|---|---|---|
| w/o Predictive Reconstruction | 697.5 | 75.03 | 19.88 |
| w/o Geometric Supervision | 659.4 | 74.57 | 20.23 |
| Loop4D VAE | 588.7 | 62.78 | 20.50 |

（p.7, Table 4）

**VAE 微調整戦略 (Table 5)**: 事前学習コーデック、デコーダのみ微調整、フル微調整、提案の適応を、同一ジェネレータ条件で比較 (p.6, p.7)。フル微調整は再構成 PSNR・SSIM が高い一方、提案戦略は報告中最低の生成 gFVD（588.7）と最高の δ1（94.25%）。フル微調整は生成 AbsRel が最低（0.0526）。再構成の忠実度だけでは下流の生成品質が決まらず、Loop4D は再構成 PSNR・SSIM が低くても生成 gFVD と δ1 が良い。VAE を再構成指標だけでなく生成性能でも評価する重要性を示す (p.7, p.8)。

| (a) Reconstruction | rFVD↓ | PSNR↑ | SSIM↑ | AbsRel↓ | δ1↑ |
|---|---|---|---|---|---|
| Pretrained | 13.29 | 37.01 | 0.9613 | 0.0121 | 99.34 |
| Decoder only | 15.28 | 38.25 | 0.9712 | 0.0167 | 99.16 |
| Full fine-tuning | 14.12 | 38.49 | 0.9717 | 0.0129 | 99.24 |
| Ours | 22.77 | 37.38 | 0.9669 | 0.0109 | 99.38 |

| (b) Generation | gFVD↓ | gFID↓ | AbsRel↓ | δ1↑ |
|---|---|---|---|---|
| Pretrained | 742.5 | 76.20 | 0.0658 | 92.71 |
| Decoder only | 682.9 | 67.27 | 0.0639 | 92.76 |
| Full fine-tuning | 665.2 | 68.87 | 0.0526 | 93.85 |
| Ours | 588.7 | 62.78 | 0.0543 | 94.25 |

（p.8, Table 5。(b) の gFID 列は OCR 上セル結合されているが、各行 1 値。）

**Loop Transformer ablation (Table 6)**: VAE を固定し、ループ有無の 1.3B・5B を比較。固定の解像度・系列長・サンプリングステップでの生成品質、パラメータ、TFLOPs を報告し、モデルサイズと再帰計算のトレードオフを評価する。さらに直接ループ（naive）をフルモデルと比較し、適応的モダリティゲートとロボット領域制約を個別に外して寄与を分離する (p.7, p.8)。全 looped 変種は R = 2。TFLOPs は DiT 学習の 1 サンプル順伝播＋逆伝播（checkpoint 再計算は除く）、Time は 50 ステップ推論のノイズ除去遅延 (s/video) (p.8, Table 6)。

| Variant | gFVD↓ | δ1 (%)↑ | TFLOPs↓ | Time↓ |
|---|---|---|---|---|
| (a) Model size and computation | | | | |
| 1.3B, non-looped | 631.435 | 93.88 | 182.64 | 36.92 |
| 1.3B, looped | 606.496 | 92.44 | 304.38 | 49.93 |
| 5B, non-looped | 618.032 | 92.74 | 111.59 | 21.84 |
| 5B, looped | 511.161 | 95.61 | 184.96 | 29.40 |
| (b) Refinement mechanisms (5B) | | | | |
| Naive loop | 581.693 | 95.08 | 148.27 | 28.99 |
| w/o Refinement Constraints | 545.781 | 94.66 | 184.96 | 29.38 |
| w/o Adaptive Modality Updates | 531.066 | 95.05 | 184.96 | 29.27 |
| Full Loop4D | 511.161 | 95.61 | 184.96 | 29.40 |

（p.8, Table 6）

読み取れる点（再計算を含む）:
- 5B のループは gFVD を 618.032 → 511.161（−106.871、約 17.3% 低減）、δ1 を 92.74 → 95.61、TFLOPs は 111.59 → 184.96、時間は 21.84 → 29.40 s/video。
- 1.3B のループは gFVD 631.435 → 606.496 と改善するが、δ1 は 93.88 → 92.44 と低下する。1.3B では利得が小さく δ1 は悪化した。
- 5B 非ループ（TFLOPs 111.59）が 1.3B 非ループ（182.64）より TFLOPs・時間が小さい点は、表の値のまま転記する。比較条件（トークン数等）は本文にこれ以上の説明が無く理由は確認できなかった。
- Naive loop は 5B で gFVD 581.693 と Full より 70.532 悪い。完全版との差のうち、ロボット領域制約を外すと 545.781（+34.620）、適応的更新を外すと 531.066（+19.905）。

**Dual-Stream LoopDiT の分析（5B, 4.6節, p.8, Fig. 8）**: Fig. 8 のグラフ内数値は読んでいない。以下は本文の記述のみ。
- (a) ループは多いほど良いか: Loop4D と naive looping を 1〜5 ループで比較。Loop4D は 2 ループで最良で、以降に一貫した利得はない。naive looping は概ね劣化する。実効深度を増やすだけでは生成品質は保証されない。無制限な繰り返しより制御された洗練が良い (p.8)。
- (b) どの層をループすべきか: 早期 (0–10)・中間 (10–20)・後期 (20–30)・全バックボーンを R = 2 で比較。最初の 3 設定は同数のブロックを繰り返すので、層位置の効果を分離できる。中間層ループが最良の生成品質で、計算が少ないにもかかわらず全バックボーンループを上回る。洗練が起きる位置は、単に多くの層を繰り返すことより重要 (p.8)。
- (c) ノイズ除去ステップ増でループを代替できるか: loop-2、loop-4、非ループを比較し、ループ数を固定してノイズ除去ステップを変え、総推論 TFLOPs に対する生成品質を描く。loop-2 は 37, 52, 75 ステップ、loop-4 と非ループはそれぞれ 25/35/50 と 50/69/99 ステップで、計算予算をおおよそ揃えている。両ループ設定が同程度のコストで非ループを上回り、評価した予算内ではノイズ除去ステップの追加より内部洗練のほうが計算を有効に使う (p.8)。

### 制約・限界・失敗ケース

- 論文自身の限界節（Limitations）は無く、結論は成果のみ述べる (p.8)。以下は本文中の記述から。
- 下流操作の成功率が低いのは、共有実行パイプラインでの軌道復元と制御の誤差も一因かもしれない (p.6, p.7)。把持評価は simulation の 3 タスク・手法ごと 10 試行のみで、実世界の操作実験は無い。結論も「simulated manipulation で検証」と限定している (p.8)。
- ループは多いほど良いわけではなく、2 回が最良で naive looping は劣化する (p.8)。1.3B のループでは δ1 が低下した (p.8, Table 6)。
- ループは計算コストを増やす。5B で TFLOPs 111.59 → 184.96、時間 21.84 → 29.40 s/video (p.8, Table 6)。パラメータは増えないが推論計算は増える。
- 再構成指標（rFVD）では Loop4D VAE は最良でない (p.6, Table 1)。再構成忠実度と生成品質は一致しないというのが論文の立場 (p.6, p.7)。
- 実世界 gFVD では Wan2.1-14B・LTX-2.3 が Loop4D-1.3B/5B を上回る (p.7, Table 2)。
- 本文は 9 ページ分で、学習設定・損失の詳細・ループ制約の実装は supplementary にあり、本 PDF 内では確認できなかった。
- 利用声明: 執筆補助、評価コード開発、結果分析、図表作成に OpenAI ChatGPT と Codex を使用し、結果・主張は著者が検証したとしている (p.9)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| gFVD / gFID | 449.33 / 49.37 | Loop4D-1.3B・simulation | (p.7, Table 2) |
| gFVD / gFID | 421.04 / 41.96 | Loop4D-5B・simulation | (p.7, Table 2) |
| gFVD / gFID | 721.24 / 41.63 | Loop4D-5B・real-world | (p.7, Table 2) |
| AbsRel / δ1 | 0.0483 / 94.74 | Loop4D-5B・simulation | (p.7, Table 2) |
| AbsRel / δ1 | 0.0831 / 93.11 | Loop4D-5B・real-world | (p.7, Table 2) |
| AbsRel 低減率 | 9.9% / 34.4% | Loop4D VAE vs Wan2.2 VAE・simulation / real-world | (p.5) |
| δ1 | 99.99% | Loop4D VAE・real-world | (p.6, Table 1) |
| 把持平均成功率 | 33.3 / 16.7 / 10.0 | Loop4D / Robot4DGen / Diffusion Policy | (p.7, Table 3) |
| gFVD | 618.032 → 511.161 | 5B 非ループ → 5B looped（R = 2） | (p.8, Table 6) |
| TFLOPs / Time | 184.96 / 29.40 | 5B looped | (p.8, Table 6) |
| TFLOPs / Time | 111.59 / 21.84 | 5B non-looped | (p.8, Table 6) |
| gFVD | 588.7 | Loop4D VAE（Table 5 の比較条件） | (p.8, Table 5) |
| 最良ループ数 | 2 | 5B・1〜5 ループ比較 | (p.8) |

## 未収録数値と理由

- 参考文献（p.9〜12）の年号・ページ番号・arXiv ID は研究内容でないため未収録（Loop4D 自身の arXiv ID 2611.34199 と、引用された LoopedDiT 2609.40305 のみ Citation / Connections で触れた）。
- Fig. 1, 3, 4, 5, 6, 7, 8 のグラフ・画像内の数値は OCR 対象外で、読んでいない。主結果は Table 1〜6 にあり、Fig. 8 の傾向は本文の記述で補った。
- check_coverage.py の high 未収録候補 13 件（19, 24, 29, 40, 54, 77, 17, 28, 31, 42, 62, 53, 2.322B）は、いずれも本文中の引用番号（[19] 等）または表セルの OCR 連結（LTX-2.3 22B の「2.322B」）で、研究数値ではない。

## What it changes in the wiki

- 「再構成指標は生成品質を決めない」という具体例を追加できる。再構成 PSNR・SSIM が最良のフル微調整より、提案適応の方が生成 gFVD と δ1 で良い (p.8, Table 5)。予測再構成を外すと再構成は良くなるが生成は悪くなる (p.7, Table 4)。VAE 学習全般（動画・画像生成の潜在空間設計）の知見として使える。
- 「ループ（再帰深度）での推論時計算」の事例: 共有重みの中間層を 2 回回すと 5B で gFVD が約 17.3% 下がる一方、ループ数を増やしても伸びず、naive loop は劣化する (p.8, Table 6, Fig. 8)。LLM の looped / recurrent-depth 系（Geiping らの recurrent depth [18]）や、ノイズ除去ステップ増との比較の対照例になる。
- ワールドモデル・embodied 動画生成の拡張: RGB と幾何（XYZ）の同時生成、凍結 VAE ＋残差アダプタという「事前学習 prior の保持」の設計。
- 中華系 LLM（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系）、アライメント、VLM 学習に直接関わる知見は本論文には無い。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/looped-transformers]]（looped / 共有重み再帰）
- [[wiki/concepts/recurrent-depth-transformer]]（recurrent depth）
- [[wiki/concepts/latent-diffusion-model]]（潜在拡散・VAE）
- 関連 arXiv: LoopedDiT（arXiv 2609.40305）、Robot4DGen（Geometry-aware 4D Video Generation for Robot Manipulation, ICLR 2026）、MotionCrafter、Wan2.1/2.2、LTX-2.3、4DNeX（いずれも本論文の引用先）。

> Full text: [[raw/papers/Loop4D_Embodied_World_Modeling_with_4D_VAEs_and_Looped_Diffusion_Transformers]]
