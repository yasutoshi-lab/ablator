---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/SPARC_Geometry_Guided_Attention_Pruning_for_Long_Horizon_Camera_Controlled_Video_Generation.pdf
sidecar: raw/papers/SPARC_Geometry_Guided_Attention_Pruning_for_Long_Horizon_Camera_Controlled_Video_Generation.md
tags: [paper, video-generation, world-model, camera-control, attention, sparse-attention, distillation]
confidence: high
---

# SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation

## Citation

- **タイトル**: SPARC: Geometry-Guided Attention Pruning for Long-Horizon Camera-Controlled Video Generation
- **著者**: Zesong Yang, Weikai Chen（Project Lead）, Liyuan Cui, Yuan Li, Jiaxin Huang, Lutao Jiang, Runze Zhang, Yingda Yin, Xiaoyang Huang, Kai Yan, Keyang Luo, Xin Wang, Hujun Bao, Zhaopeng Cui（Corresponding Author）。所属は State Key Laboratory of CAD&CG, Zhejiang University / LIGHTSPEED / HKUST(GZ)(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue 表記なし）
- **arXiv**: 2611.34064
- **URL**: https://arxiv.org/abs/2611.34064 （プロジェクトページ: https://zju3dv.github.io/SPARC, p.1）
- **OCR・直読の記録**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 + 領域別認識）。直読対象 p.2 / p.8 は pdftotext とページ画像で照合した。p.2 は Figure 2 内の数値（≈10 / 14,040、90.6%、87.4%–93.1%、9.4%、18.0%）が OCR に無く pdftotext で補った。p.8 は Figure 7 内の数値（PSNR / LPIPS、mean |Δ|、26.7 dB・37.2 dB）が OCR に無く pdftotext で補った。本文・Table 3 は OCR と一致。Table 1・2・4 は p.6 / p.7 / p.9 の pdftotext と画像で照合し、太字・下線の位置は画像から読み取った。OCR の数値に訂正はなし。

## Summary

SPARC は、事前学習済みの動画 DiT（Wan2.1-I2V-14B）の自己注意を、幾何対応に基づいて刈り込むだけで、カメラ制御と長期のシーン記憶を同時に実現する手法である(p.1, p.6)。履歴フレームの深度から作る局所メッシュを使い、ターゲット各トークンが見える履歴トークンを求め、観測済み領域は「対応する履歴トークン + 局所時空間」のみ、未観測領域は従来どおり全注意とする非対称ルーティングを採る(p.4)。追加の学習可能な制御・記憶モジュールは無い(p.1)。DL3DV-Evaluation で ATE 0.0903（最強ベースライン Lyra2 の 0.1964 に対し 54% 減、p.6, Table 1）、4 ステップ DMD 蒸留込みで 1 チャンクあたりの DiT 推論時間が 2436.1 s → 45.5 s（53.6×）に短縮(p.9, Table 4)を報告する。制約は外部の幾何推定に依存する点(p.9)。

## Key claims

### 何が新しいか（核心）

- カメラ制御と持続的な記憶は、どちらも「空間的に裏付けられた履歴の参照」を必要とするという共通点に着目し、注意の接続関係そのものを統一的な機構にする、という主張(p.2)。注意の刈り込みを単なる計算削減ではなく、幾何条件づけとメモリのアドレッシングとして使う(p.2)。
- 観測済みのトークンと新規に現れる領域で必要な文脈が非対称である点を利用する。観測済みは幾何的に対応する履歴 + 局所文脈、未観測は全注意(p.1, p.4)。
- 対応するキーのロジットに加算バイアスを加える「correspondence-aware attention biasing」と、取得した履歴フレームに同一の時間 RoPE 位置を与える「order-invariant historical positioning」で、長い時間間隔でも安定した取得を狙う(p.1, p.5)。
- 既存手法との差分: カメラ条件づけモジュール・明示的 3D 再構成・履歴フレームの文脈利用はいずれも構造の複雑化か密な注意の計算コストを伴う、というのが論文の整理(p.1, p.2)。SPARC は元の DiT への改変が比較手法の中で最も軽いと主張する(p.6)。
- 貢献は 3 点(p.2): (1) カメラ制御と記憶が共通要件を持つという指摘、(2) 幾何誘導の非対称な注意刈り込みフレームワーク、(3) 広範な実験での優位性と計算量・遅延の削減。

### 手法

**全体の流れ（Sec. 3.1, p.2–p.3, Figure 3）**

1. 初期画像 I_1、テキスト y、指定カメラ軌道 {c_t} が与えられ、自己回帰的に長尺動画を生成する。参照 [50]（Context as Memory）にならい、生成済みフレーム・VAE 潜在・カメラポーズ・推定深度を保持するストリーミング履歴バンク B_t を維持する(p.2)。
2. 次のカメラチャンク c_{t+1:t+k} ごとに、ターゲット視点の幾何的カバレッジに基づき、履歴キーフレームの小集合 H_t^ret を取り出す（Sec. 3.4, p.3）。
3. 混合粒度の潜在表現を使う。履歴フレームは個別にフレーム単位の潜在へ符号化し、ターゲットチャンクは事前学習済み VAE の時間圧縮率 r=4 のまま保つ。取得した履歴潜在はノイズ付きターゲット潜在と時間次元で連結し、文脈記憶として扱う(p.3)。
4. 生成は式 (1) の z_{t+1:t+k} ~ p_θ(· | H_t^ret, c_{t+1:t+k}, y)。生成した潜在は復号してフレーム化し、再符号化してフレーム単位潜在として、カメラポーズ・推定深度とともに履歴バンクに追加する(p.3)。
5. 学習は標準の [[wiki/concepts/flow-matching|flow-matching]] 目的関数（[25]）。ターゲット潜在ブロックにガウスノイズ ε と τ~U(0,1) を取り、z^τ = (1−τ)z + τε（式 2）を作り、速度場 v_θ を (ε − z) に二乗誤差で回帰する（式 3, p.3）。

**幾何誘導トークン対応（Sec. 3.2, p.3–p.4）**

- グローバルに融合した 3D シーンは作らず、フレームごとの局所幾何から対応を直接得る(p.3)。
- 局所幾何アンカー: 取得した各履歴フレーム s について、推定深度 D_s を内部パラメータ K_s・外部パラメータ T_s で逆投影し、隣接ピクセルを画像格子のトポロジーで結んで局所三角形メッシュ G_s=(V_s, F_s) を得る。VAE の空間圧縮で不連続が鈍るため、メッシュは元画像解像度で構築する(p.3)。
- 履歴からターゲットへのトークン対応づけ: G_s を履歴カメラ c_s とターゲットカメラ c_u の下で潜在空間解像度 H_ℓ×W_ℓ にラスタライズして面 ID マップ F_s = R(G_s, c_s)、F_{s→u} = R(G_s, c_u) を得る（式 4）。同じメッシュ由来なので、三角形 ID が一致する (i, j) が対応になる: C_{s→u} = {(i, j) | F_{s→u}(i) = F_s(j) > 0}（式 5）。i はターゲット、j は履歴の空間トークン添字(p.3)。
- ターゲット潜在の 1 時間ステップ k は連続する複数フレーム W_k の情報を集約するため、これらのフレームと取得した全観測にわたり履歴側の候補をプールする（式 6: N_hist(k, i)）(p.4)。
- 結果は固定サイズの対応キャッシュ C ∈ Z^{N_T×H_ℓ×W_ℓ×(N_H·r)×3} に整理する。各要素は対応する履歴トークンの (h, x, y)（履歴フレーム添字と空間座標）を保持し、未対応は無効値とする。幾何は「事前学習モデルがどこを見るか」を決めるために使い、別個のピクセル整列条件づけ経路としては使わない(p.4)。

**対応を考慮した注意の刈り込み（Sec. 3.3, p.4）**

- 非対称注意ルーティング: ターゲットトークン i は、有効な履歴対応が 1 つ以上あれば観測済み（m_i^vis = 1[|N_hist(i)|>0]）とする。履歴対応は強い空間制約を与えるが、新規生成領域の間の整合には不十分なので、局所時空間注意を併用する。時間近傍 N_local(i) = {j ∈ T | |k_j − k_i| ≤ w}（w は時間窓の半径）を定義する（式 7）。
- 各クエリのアクセス可能キー集合 A(i)（式 8）:
  - 履歴フレーム s のトークンのクエリ: 同一フレーム内のみ（H_s）。ノイズを含むターゲット特徴との相互作用を避けるため。
  - 観測済みターゲットトークン: N_hist(i) ∪ N_local(i)。幾何整合した履歴取得と局所時空間の洗練を両立し、カメラ制御・再訪の一貫性・整合した生成を支える。
  - 未観測ターゲットトークン: H ∪ T（全文脈）。事前学習モデルの全注意をそのまま残し、もっともらしい補完に広い文脈を使う。
- 対応優先の注意: 観測済み領域では、対応する履歴トークンと局所ターゲットトークンが同じ [[wiki/concepts/softmax|softmax]] で正規化される。局所ターゲット文脈のトークン数が圧倒的に多いため、モデルが近傍の生成内容に偏り履歴の影響が弱まる。そこで有効な履歴対応に対応するロジットへ加算バイアスを加える（式 9）: o_i = Σ_{j∈A(i)} softmax_j(q_i k_j^T/√d + β B_ij) v_j、B_ij = 1[j ∈ N_hist(i)]、β>0 は相対的重要度を決める係数。幾何で住所指定した履歴特徴の寄与を強めつつ、近傍ターゲットトークンとの内容適応的な相互作用は残す(p.4)。
- 計算量: N_H を取得履歴フレーム数、N_T をターゲット潜在数、P=H_ℓ·W_ℓ を潜在 1 枚あたりの空間トークン数、N=N_H+N_T とすると、密な注意は O(N²P²)。ρ を観測済みターゲットトークンの割合、k̄ をその平均対応キー数、L_w ≤ 2w+1 を局所近傍の時間ステップ数とすると、本パターンは O(N_H P² + N_T P[ρ(k̄ + L_w P) + (1−ρ)NP])（式 10）。利点は幾何的に観測済みの領域の割合とともに増え、新規視点には密な表現力を残す(p.4)。

**長期記憶機構（Sec. 3.4, p.4–p.5）**

- ロールアウトが進むと履歴バンクが増え、計算コストと視点の冗長性が増す。カバレッジに基づくキーフレーム取得と時間位置づけで整理する(p.4)。
- カバレッジに基づく履歴取得: 各履歴フレームの局所幾何をターゲット視点へ投影し、新規にカバーされる領域が最大になるフレームを貪欲に選ぶ。初期フレームと最新フレームは、シーンの同一性とチャンク間連続性のために常に保持する。取得履歴は H_t^ret = H_t^first ∪ H_t^coverage ∪ H_t^recent(p.4–p.5)。
- 順序不変な履歴位置づけ: カバレッジで選ばれたキーフレームは時間的近さではなく幾何的関連で選ばれるため、連結順で時間 RoPE 位置を割り当てると人工的な順序バイアスが入る。そこで初期アンカーと全カバレッジキーフレームに同一の時間インデックスを与え、直近履歴とターゲット潜在は時系列の位置を保つ。N_C 個のカバレッジキーフレーム、N_R 個の保持する直近フレーム、N_T 個のターゲット潜在時間ステップに対し、時間インデックスは p_time = [0,…,0（1+N_C 個）, 1,…,N_R, N_R+1,…,N_R+N_T]（式 11）(p.5)。

**効率的な長尺生成（Sec. 3.5, p.5）**

- 少ステップ蒸留: Distribution Matching Distillation（DMD, [49]）で刈り込み済みモデルを 4 ステップの生徒に蒸留する。標準の DMD 手順に従い、履歴文脈条件づけ・幾何誘導の注意刈り込み・対応バイアス・時間 RoPE の再インデックスを保つ(p.5)。
- ストリーミング記憶更新: 各チャンクの後、生成フレームをカメラパラメータと、凍結した 3D 基盤モデル（[23] = Depth Anything 3）が推定した深度とともに履歴バンクへ追加する。取得・生成・更新を繰り返して長尺の自己回帰生成を行う(p.5)。

**Figure 2 が示す冗長性(p.2)**

- 例示チャンクで、観測済みクエリが参照する履歴トークンは約 10 / 14,040(p.2, Figure 2)。ターゲットトークンの 90.6% が履歴で観測済みで、全ターゲット潜在では 87.4%–93.1%、新規は 9.4%(p.2, Figure 2)。刈り込み後に残るクエリ・キー対は、このチャンクで 18.0%(p.2, Figure 2)。
- 14,040 は、後述の計算分析の設定（履歴 9 潜在、潜在あたり 1,560 トークン）と整合する（9×1,560=14,040）。1,560 = (480/16)×(832/16) は本レポート側の計算で、論文は潜在あたりのトークン数を明記していない（推測）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| バックボーン | Wan2.1-I2V-14B（14B 級） | p.6 |
| 注意マスク実装 | FlexAttention | p.6 |
| 学習データ | DL3DV-10K。各シーケンスを 145 フレームのクリップに分割、解像度 480×832 | p.6 |
| 姿勢・深度推定（学習用） | VGGT-Omega（OCR 表記は VGGT-Oomega、参考文献 [38] は VGGT-Ω） | p.6 |
| キャプション生成 | Qwen3-VL-8B-Instruct | p.6 |
| I2V モード | 最初の 73 フレームで学習。初期フレームがターゲット視点対応の幾何参照になる | p.6 |
| H2V モード | 最初の 73 フレームが履歴バンク。そこからカバレッジ戦略で 4 キーフレームを取得して対応キャッシュを作り、残り 72 フレームを生成ターゲットにする | p.6 |
| 第 1 段階 | 刈り込み戦略での自己注意ファインチューニング 3K イテレーション | p.6 |
| 第 2 段階 | DMD2 蒸留（[48]）で 4 ステップ生徒へ。rank-32 の LoRA アダプタ、CFG スケール 5、追加 2K イテレーション | p.6 |
| 最適化 | 両段階とも AdamW、32 GPU（各 96 GB）、学習率 1×10^-5 | p.6 |
| 局所窓半径 | w = 2（計算分析の設定） | p.8 |
| 比較対象（明示的 3D） | Lyra2、Spatia、HY-WorldStereo、UCM | p.6 |
| 比較対象（暗黙的） | HY-WorldPlay、Lingbot-World、Infinite-World | p.6 |
| 評価 1: DL3DV-Evaluation | 同じ初期フレームのみから、正解カメラ軌道に沿って自己回帰生成。SSIM・LPIPS・FVD、および ViPE で生成動画からカメラ軌道を推定して Umeyama 整列し TransErr・RotErr・ATE | p.6 |
| 評価 2: WorldScore-Static | WorldScore Static セットから無作為の 50 シーン、閉ループのカメラ軌道。Content Alignment・Subjective Quality（CLIP-IQA / CLIP-Aesthetic）・Style Consistency・Photometric Consistency、および Revisit SSIM / Revisit LPIPS（一致したカメラポーズでの参照観測に対する回復内容の忠実度） | p.6 |
| 評価 3: アブレーション | Tanks and Temples。カメラ校正済みの多視点画像を履歴観測とし、保持した軌道に沿って生成して正解フレームと比較。全変種は 4.1 節と同一のデータ・最適化設定 | p.7 |
| 学習時間・総 GPU 時間 | 記載なし（イテレーション数と GPU 構成のみ） | p.6 |

### 主結果

**Table 1: DL3DV-Evaluation と WorldScore-Static の定量比較**

キャプションの要点: CLIP-IQA と CLIP-Aesthetic は主観品質を合わせて測る。Style Cons. は 10^-3 単位。Revisit 系は 1 回目 / 2 回目の再訪。SPARC (DMD) は 4 ステップ蒸留した生徒。最良は太字、次点は下線(p.6, Table 1)。表の上 4 行が明示的 3D、次の 3 行が暗黙的手法、最後の 2 行が SPARC（画像での確認による）。

DL3DV-Evaluation:

| Method | SSIM↑ | LPIPS↓ | FVD↓ | TransErr↓ | RotErr↓ | ATE↓ |
|---|---|---|---|---|---|---|
| Lyra2 [32] | 0.3141 | 0.5280 | **704.54** | 0.0065 | _0.0512_ | 0.1964 |
| Spatia [57] | 0.3106 | 0.5922 | 1049.21 | 0.0395 | 0.5061 | 1.3532 |
| HY-WorldStereo [56] | _0.3333_ | 0.6189 | 1319.87 | 0.0076 | 0.0616 | 0.3214 |
| UCM [45] | 0.3103 | 0.6406 | 1291.43 | 0.0121 | 0.1378 | 0.3571 |
| HY-WorldPlay [33] | 0.2002 | 0.6901 | 1649.02 | 0.0194 | 0.2770 | 1.5655 |
| Lingbot-World [31] | 0.2219 | 0.7392 | 1684.33 | 0.0154 | 0.3672 | 1.2615 |
| Infinite-World [41] | 0.2539 | 0.6780 | 1292.30 | 0.0345 | 0.3150 | 2.9127 |
| SPARC | **0.3352** | **0.5183** | _723.62_ | **0.0046** | **0.0496** | _0.0903_ |
| SPARC (DMD) | 0.3236 | _0.5246_ | 757.58 | _0.0048_ | 0.0563 | **0.0760** |

WorldScore-Static（Generation Quality）:

| Method | Content Align.↑ | Photo. Cons.↓ | Style Cons.↓ | CLIP-IQA↑ | CLIP Aes.↑ |
|---|---|---|---|---|---|
| Lyra2 [32] | 29.23 | 0.1848 | _1.58_ | 0.6018 | 5.1848 |
| Spatia [57] | 29.14 | 0.4160 | 1.60 | 0.5723 | 5.1017 |
| HY-WorldStereo [56] | 29.27 | 0.1594 | 3.12 | 0.4845 | 4.8492 |
| UCM [45] | 29.66 | 0.1745 | 3.16 | 0.6007 | 5.2311 |
| HY-WorldPlay [33] | 28.56 | 0.3421 | 10.90 | 0.5994 | 5.1965 |
| Lingbot-World [31] | 29.07 | 1.6079 | 2.62 | 0.5362 | 5.1235 |
| Infinite-World [41] | 29.66 | **0.0980** | 2.70 | 0.6328 | 5.3458 |
| SPARC | _30.18_ | _0.1080_ | **1.40** | _0.6790_ | _5.4533_ |
| SPARC (DMD) | **30.22** | 0.1126 | 1.61 | **0.6850** | **5.4766** |

WorldScore-Static（Revisit 1st / 2nd）:

| Method | Revisit SSIM↑ | Revisit LPIPS↓ |
|---|---|---|
| Lyra2 [32] | 0.4239 / 0.3724 | 0.3049 / 0.4016 |
| Spatia [57] | 0.4553 / 0.4279 | 0.2152 / 0.2682 |
| HY-WorldStereo [56] | 0.4565 / 0.3879 | 0.4598 / 0.5599 |
| UCM [45] | 0.5423 / 0.5011 | 0.2095 / 0.2841 |
| HY-WorldPlay [33] | 0.2662 / 0.2014 | 0.5984 / 0.6915 |
| Lingbot-World [31] | 0.2575 / 0.2509 | 0.7055 / 0.7527 |
| Infinite-World [41] | 0.2901 / 0.2746 | 0.6368 / 0.6831 |
| SPARC | **0.5659 / 0.5479** | **0.1800 / 0.1992** |
| SPARC (DMD) | _0.5489 / 0.5331_ | _0.2002 / 0.2256_ |

(p.6, Table 1。pdftotext の数値と画像の太字・下線を照合済み。Revisit 列の下線は 1st / 2nd 両方の値に付いている)

- 本文の主張: ATE は最強ベースラインに対し 54% 減(p.6)。再計算: Lyra2 の 0.1964 に対し SPARC の 0.0903 は (0.1964−0.0903)/0.1964 = 54.0% 減で一致する(p.6, Table 1)。SPARC (DMD) の ATE 0.0760 は Lyra2 比で 61.3% 減（本レポートでの計算）。
- 読み取れる点（表の数値から）: FVD は Lyra2 の 704.54 が最良で SPARC は 723.62、SPARC (DMD) は 757.58(p.6, Table 1)。論文は FVD での劣位を本文で個別には論じていない。Photometric Consistency は Infinite-World の 0.0980 が最良で SPARC は 0.1080(p.6, Table 1)。
- 本文の定性的比較(p.6): Lyra2 は視覚品質が競争的だが長い運動でカメラ経路から徐々にずれる。Spatia と HY-WorldStereo は明示的 3D 記憶の再構成誤差の蓄積で歪みと劣化が進む。UCM は当初は整合した見た目だが長いロールアウトで観測シーンから逸脱する。暗黙的手法の HY-WorldPlay と Lingbot-World はカメラ制御と再訪の両方に苦労し、Infinite-World は見た目が比較的安定だが指定軌道に十分追従しない(p.6, Figure 4・Figure 6 の記述)。
- カメラ整合は Figure 5 で DL3DV-Evaluation 上最良と示される(p.5, Figure 5。グラフ内の数値は読み取っていない)。

### Ablation・分析

**Table 2: 注意刈り込みのアブレーション（Tanks and Temples）**

| Variant | Hist. Corr. | Local Win. | Corr. Bias | Shared RoPE | PSNR↑ | SSIM↑ | LPIPS↓ | ATE↓ |
|---|---|---|---|---|---|---|---|---|
| Dense Attn. + Cam. Emb. | ✗ | ✗ | ✗ | ✓ | 12.06 | 0.287 | 0.519 | 0.279 |
| Dense Attn. + Corr. Bias | ✗ | ✗ | ✓ | ✓ | 16.01 | 0.414 | 0.274 | 0.039 |
| Hist. Corr. Only | ✓ | ✗ | ✗ | ✓ | 14.53 | 0.339 | 0.472 | 0.360 |
| + Local Window | ✓ | ✓ | ✗ | ✓ | 15.36 | 0.407 | 0.295 | 0.041 |
| + Corr. Bias (Ours) | ✓ | ✓ | ✓ | ✓ | **16.80** | **0.473** | **0.232** | **0.018** |
| Ours w/ Seq. RoPE | ✓ | ✓ | ✓ | ✗ | _16.38_ | _0.454_ | _0.244_ | _0.022_ |

(p.7, Table 2。太字は "Ours" 行、下線は "Ours w/ Seq. RoPE" 行。1〜2 行目の間と 5〜6 行目の間に区切り線)

- 密な注意 + カメラ埋め込み（CameraCtrl [12] 方式のカメラアダプタ）: カメラ追従が悪く視覚劣化が進み、Table 2 で最低の忠実度（PSNR 12.06 / LPIPS 0.519）。履歴注意のピークは幾何的に対応する領域から頻繁にずれ、図示したクエリでは履歴注意質量のうち一致領域への配分は 0.4–1.3% にとどまる(p.7)。
- 密な注意に対応バイアスだけ追加: PSNR 12.06 → 16.01、ATE 0.279 → 0.039 と大きく改善する。精密なカメラ制御が、空間的に整合した注意相互作用の疎な部分集合から生じうることを示すと論文は解釈する。ただし刈り込み版（Ours）より劣り、関連性の高い相互作用の優先だけでは無関係トークンからの干渉を除けないとする(p.7, Table 2)。
- Hist. Corr. Only（観測済みクエリを幾何対応する履歴トークン N_hist のみに限定）: 刈り込みだけでカメラ誘導生成と記憶取得が可能になるが、局所文脈の不足でモザイク状のアーティファクトが出る（PSNR 14.53 / LPIPS 0.472）。ATE は 0.360 で、Table 2 中で最も悪い(p.7, Table 2)。
- + Local Window（N_local を追加）: 時空間の整合が戻り知覚品質が大きく改善（LPIPS 0.472 → 0.295、ATE 0.360 → 0.041）(p.7, Table 2)。
- + Corr. Bias: 幾何一致した履歴の根拠を、大きな局所ターゲット文脈に対して強める。PSNR 15.36 → 16.80、LPIPS 0.295 → 0.232、ATE 0.041 → 0.018(p.7, Table 2)。
- 論文の結論: 幾何誘導の刈り込みは計算削減にとどまらず、無関係な相互作用を抑えて空間整合した履歴根拠を強めるよう情報の流れを再構成する(p.8)。
- Shared RoPE: 逐次 RoPE（Ours w/ Seq. RoPE）に対し、共有 RoPE は PSNR 16.38 → 16.80、SSIM 0.454 → 0.473、LPIPS 0.244 → 0.232、ATE 0.022 → 0.018(p.7, Table 2)。

**Table 3: 履歴フレーム順序への頑健性**

| History RoPE | vs. GT PSNR↑ | vs. GT SSIM↑ | vs. GT LPIPS↓ | vs. Original Order PSNR↑ | vs. Original Order LPIPS↓ |
|---|---|---|---|---|---|
| Sequential | 16.38±0.02 | 0.455±0.001 | 0.246±0.002 | 26.67 | 0.051 |
| Shared (Ours) | **16.79±0.00** | **0.473±0.000** | **0.232±0.000** | **37.21** | **0.007** |

(p.8, Table 3。平均 ± 標準偏差。取得履歴の 4 通りの並べ替えで推論した結果)

- 逐次 RoPE では履歴フレームの並べ替えで見た目が大きく変わり、共有インデックスではほぼ同一の出力になる(p.8, Figure 7, Table 3)。
- Figure 7 下段（元順序と並べ替え順序の出力のピクセル差 |Δ|）: 逐次 RoPE は mean |Δ| が Coverage 1〜4 の順に 4.1 / 5.3 / 7.9 / 12.1 と軌道に沿って増え、元順序との一致は 26.7 dB。共有（Ours）は 1.4 / 1.9 / 1.7 / 2.1 で、37.2 dB(p.8, Figure 7)。
- Figure 7 の各行の PSNR / LPIPS（Table 2 と同値）: Dense Attn. + Camera 12.06 / 0.519、Dense Attn. + Corr. Bias 16.01 / 0.274、Hist. Corr. Only 14.53 / 0.472、+ Local Window 15.36 / 0.295、+ Corr. Bias (Ours) 16.80 / 0.232(p.8, Figure 7)。
- 観察: Table 2 の Ours w/ Seq. RoPE（SSIM 0.454 / LPIPS 0.244）と Table 3 の Sequential（SSIM 0.455 / LPIPS 0.246）、および Table 2 の Ours（PSNR 16.80）と Table 3 の Shared（PSNR 16.79）は小数点以下でわずかに異なる。論文はこの差に言及していない（Table 3 は 4 通りの並べ替えの平均と推測できるが、明記はない）。

**Table 4: 計算効率（72 フレームチャンク・480×832・履歴 9 潜在、計 42,120 トークン、うちターゲットトークンの 99.0% が観測済み。単一の 96 GB GPU で測定）**

| Variant | Steps | CFG | Token Sparsity | TFLOPs/step | Per Chunk Time (s) | Speedup |
|---|---|---|---|---|---|---|
| Dense (Wan2.1) | 50 | ✓ | 0.0% | 4980 (2907) | 2436.1 | 1.0× |
| Hist. Corr. Only | 50 | ✓ | 98.1% | 2129 (55) | 903.6 | 2.7× |
| + Local Win. | 50 | ✓ | 86.7% | 2461 (387) | 1090.4 | 2.2× |
| + DMD (Ours) | 4 | ✗ | 86.7% | 1241 (194) | 45.5 | 53.6× |

(p.9, Table 4。太字は "+ DMD (Ours)" 行の TFLOPs/step・時間・Speedup、下線は Hist. Corr. Only 行の TFLOPs/step・時間・Speedup。括弧内の数値は表キャプション・本文で定義されていない。Dense の 2907 に対し Hist. Corr. Only の 55 は約 53 分の 1 で、本文の「attention FLOPs 53×削減」と整合するため、attention 部分の TFLOPs と推測する)

- 履歴対応のみに制限すると、クエリ・キー対の 98.1% を省き、attention FLOPs を 53× 削減、1 ステップの遅延を 2.70× 短縮(p.8)。再計算: 2907/55 ≈ 52.9、2436.1/903.6 ≈ 2.70（Table 4 の時間比。ステップ数は両者 50 で同じ）。
- 局所窓注意（w = 2）を加えるとスコープは広がるがクエリ・キー対の 86.7% は省ける(p.8)。2436.1/1090.4 ≈ 2.23（Table 4 では 2.2×）。
- 4 ステップ生徒への蒸留で CFG が不要になり関数評価回数が 100 から 4 に減り、チャンクあたり DiT 推論で 53.6× の高速化(p.8)。再計算: 2436.1/45.5 ≈ 53.5（Table 4 の 53.6× は丸め前の値によると推測）。要旨・Table 4 キャプションの「over 50×」「50× inference speedup」はこの値に当たる(p.1, p.9)。
- 注意: 計算分析の時間は DiT 推論のチャンク時間。幾何推定（深度推定・メッシュのラスタライズ）の時間が含まれるかは本文に明記がなく、限界の節で外部幾何推定に追加の計算オーバーヘッドがあると述べる(p.9)。

**訓練なしの動的シーン生成（Figure 10, p.8–p.9）**

- 静的シーンのみで学習したにもかかわらず、追加学習なしで動的シーン生成に拡張できる。幾何対応が履歴注意のスコープを決めるため、対応を操作すると背景の一貫性を保ったまま物体運動を制御できる。具体的には前景物体をセグメンテーションし、その対応位置を指定した運動軌道に沿ってずらすと、指定軌道に整合した自然な物体運動が合成される。カメラと物体運動の同時制御への可能性を示すとする(p.8, Figure 10 / p.9)。定量評価は無い。

**その他の図（定量値なし）**

- Figure 4(p.5)は DL3DV-Eval の定性比較、Figure 6(p.7)は WorldScore-Static の再訪の定性比較、Figure 9(p.9)は追加の長尺生成結果（劣化を意識した拡張なしで分単位の動画を生成と記述）。いずれもグラフ・数値は無い。

### 制約・限界・失敗ケース

- 論文自身が認める限界は 1 点: 空間対応の確立を外部の幾何推定に頼るため、追加の計算オーバーヘッドが生じる。生成モデル内部で幾何推論と注意接続を同時に学習する統一的で効率的な枠組みが今後の方向(p.9)。
- 静的シーンのみで学習している(p.8)。動的シーンは訓練なしの拡張として定性的に示すのみ(p.8–p.9)。
- 評価は DL3DV-Evaluation、WorldScore-Static の 50 シーン、Tanks and Temples（アブレーション）に限られる(p.6, p.7)。
- 以下は本レポート側の観察で、論文は論じていない（推測を含む）: FVD は Lyra2 に劣る(p.6, Table 1)。Hist. Corr. Only は ATE が密な注意 + カメラ埋め込みより悪い（0.360 vs 0.279、p.7, Table 2）。幾何推定の誤差が対応に与える影響の分析は無い。1 チャンクの生成が 45.5 s(p.9, Table 4)で、リアルタイム対話の速度ではない。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ATE | 0.0903（Lyra2 0.1964 に対し 54% 減） | DL3DV-Evaluation・SPARC | p.6, Table 1 |
| ATE（蒸留版） | 0.0760（全手法中最良） | DL3DV-Evaluation・SPARC (DMD) | p.6, Table 1 |
| TransErr / RotErr | 0.0046 / 0.0496（最良） | DL3DV-Evaluation・SPARC | p.6, Table 1 |
| SSIM / LPIPS | 0.3352 / 0.5183（最良） | DL3DV-Evaluation・SPARC | p.6, Table 1 |
| FVD | 723.62（Lyra2 704.54 が最良） | DL3DV-Evaluation・SPARC | p.6, Table 1 |
| Revisit SSIM（1st / 2nd） | 0.5659 / 0.5479（最良） | WorldScore-Static・50 シーン | p.6, Table 1 |
| Revisit LPIPS（1st / 2nd） | 0.1800 / 0.1992（最良） | WorldScore-Static・50 シーン | p.6, Table 1 |
| Content Align. | 30.18 / 30.22（DMD、最良） | WorldScore-Static | p.6, Table 1 |
| アブレーション PSNR / ATE | 16.80 / 0.018 | Tanks and Temples・フル構成 | p.7, Table 2 |
| 密な注意 + カメラ埋め込み | PSNR 12.06 / ATE 0.279 | Tanks and Temples | p.7, Table 2 |
| 履歴順序の入れ替えに対する一致 | 37.21 dB vs 26.67 dB（共有 vs 逐次 RoPE） | 4 通りの並べ替え | p.8, Table 3 |
| クエリ・キー対の省略率 | 98.1%（履歴対応のみ）/ 86.7%（+局所窓 w=2） | 72 フレーム・42,120 トークン | p.8, Table 4 |
| attention FLOPs 削減 | 53× | 履歴対応のみ | p.8 |
| チャンク推論の高速化 | 53.6×（2436.1 s → 45.5 s） | 4 ステップ DMD・CFG なし | p.9, Table 4 |
| 例示チャンクで保持される注意 | 18.0% | Figure 2 の例 | p.2, Figure 2 |
| 履歴注意質量の一致領域への配分 | 0.4–1.3% | 密な注意 + カメラアダプタ・図示クエリ | p.7（図は p.8, Figure 8） |

## 未収録数値と理由

- 参考文献の年号・ページ番号・arXiv 番号(p.9–p.11): 研究内容ではない。
- 著者の所属脚注番号、式番号 (1)–(11)、節番号: 数値ではなく番号づけ。
- 式中の添字・係数（式 1–11）: 定義は「手法」に文章で再構成した。
- Figure 4・5・6・9・10 のグラフ・サムネイル内の値: 定性図で、Figure 5（カメラ整合）のグラフ値は読み取らなかった（主結果は Table 1 に掲載）。
- Figure 8 の注意重みの個別値（A / B / C の各点）: 判読できなかった。本文の 0.4–1.3% のみ収録。
- check_coverage.py の high 未収録候補 5 件（13, 20, 27, 37, 4.2）: 13・20・27・37 は参考文献の引用番号（[13,20,27,32,41,53] と [37]）、4.2 は節番号で、いずれも研究内容の数値ではない。

## What it changes in the wiki

- [[wiki/concepts/video-diffusion-sparse-attention]]: 幾何対応で観測済みクエリのキーを絞る刈り込み（クエリ・キー対の 98.1% / 86.7% を省略、FlexAttention でマスク実装、attention FLOPs 53× 削減）を、動画 DiT の疎注意の事例として追記する候補(p.8, p.6)。
- [[wiki/concepts/world-model]]: 長期カメラ制御と再訪の一貫性について、明示的 3D 記憶（Lyra2・Spatia・HY-WorldStereo・UCM）、暗黙的手法（HY-WorldPlay・Lingbot-World・Infinite-World）、注意接続（SPARC）という比較軸の事例として追記する候補(p.6, Table 1)。
- [[wiki/concepts/distribution-matching-distillation]]: 14B の動画 DiT に DMD2 を LoRA（rank 32）で適用し、4 ステップ・CFG 無しにした事例。刈り込みと合わせて DiT 推論時間で 53.6× の高速化(p.9, Table 4)。
- [[wiki/concepts/3d-generation]]: グローバルな 3D 融合を行わず、フレームごとの局所メッシュのラスタライズでトークン対応を得る設計の事例として追記する候補(p.3)。
- 新規ページ候補: 順序不変な履歴位置づけ（共有 RoPE インデックス、p.5）と、対応バイアス付き注意（ロジット加算、p.4）。RoPE 系の既存ページ（[[wiki/concepts/yarn-rope-scaling]]・[[wiki/concepts/dual-rope]]）と関連する。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/3d-generation]]
- [[wiki/concepts/distribution-matching-distillation]]
- [[wiki/concepts/video-diffusion-sparse-attention]]
- [[wiki/concepts/world-model]]
- [[wiki/concepts/attention-mechanism]]
- [[wiki/concepts/lora]]
- 関連する自著として参考文献 [46]（Geometry as address, arXiv 2609.34722）が p.1 で引用されている。同じ「注意を幾何アドレスとして使う」発想の前作と推測されるが、差分は本論文に記載がない。

> Full text: [[raw/papers/SPARC_Geometry_Guided_Attention_Pruning_for_Long_Horizon_Camera_Controlled_Video_Generation]]
