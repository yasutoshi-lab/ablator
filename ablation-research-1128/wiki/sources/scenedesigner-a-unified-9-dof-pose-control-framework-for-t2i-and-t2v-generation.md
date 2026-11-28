---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/SceneDesigner_A_Unified_9_DoF_Pose_Control_Framework_for_T2I_and_T2V_Generation.pdf
sidecar: raw/papers/SceneDesigner_A_Unified_9_DoF_Pose_Control_Framework_for_T2I_and_T2V_Generation.md
tags: [paper, image-generation, video-generation, pose-control, diffusion, rope]
confidence: high
---

# SceneDesigner++: A Unified 9-DoF Pose Control Framework for T2I and T2V Generation

## Citation

- **タイトル**: SceneDesigner++: A Unified 9-DoF Pose Control Framework for T2I and T2V Generation
- **著者**: Xincheng Shuai, Zhenyuan Qin, Henghui Ding（以上 Fudan University）, Dacheng Tao（Nanyang Technological University, IEEE Fellow）
- **発表**: 2026-11 / プレプリント（IEEE 論文誌テンプレート「JOURNAL OF LATEX CLASS FILES」書式。採択 venue は本文に記載なし）。前身は NeurIPS 2026 掲載の SceneDesigner（参考文献 [36]）
- **arXiv**: 2611.34461
- **URL**: https://arxiv.org/abs/2611.34461（プロジェクトページ: https://henghuiding.com/SceneDesigner++/ (p.1)）
- **OCR / 直読**: レイアウトモード OCR（GLM-OCR + PP-DocLayoutV3）を正とした。要直読の p.9（Eq. 20 の数式が OCR で欠落）は PDF 画像と pdftotext の両方で確認し、Eq. 20 の 3 項（content↔content / content↔pose / pose↔pose）を補正した。表 Table 3・Table 4（p.10, p.11）の数値は pdftotext と OCR が一致した。

## Summary

物体の位置・サイズ・向き（9-DoF = 3D 位置 l・サイズ s・向き r）を、画像生成（T2I）と動画生成（T2V）の両方で指定できる統一フレームワーク。事前学習済み T2V モデル Wan-T2V-1.3B を土台に、(1) フレームごとの CNOCS map 系列を入力層でチャネル連結する「絶対姿勢エンコーディング」、(2) フレーム間の相対姿勢を RoPE の回転行列に組み込む「VPRoPE」（ヘッドごとの学習可能な直交変換つき）、の 2 つを 2 段階（Stage I 6K iter・Stage II 12K iter）で別々に学習する (p.9, 5.1)。新規データセット ObjectPose9D++（追加で画像 16,561 枚・動画 31,540 本）と評価ベンチ T2IVPoseEval（T2I 255 件・T2V 326 件）も提案 (p.5, Table 1; p.9)。T2V では最良構成（VPRoPE-L）が 3D BBox 条件に対し Rot.Err 1.45 → 0.29、ユーザースタディの動きの自然さ USmot 5.4 → 8.1 を達成し、絶対エンコーディングのみ（w/o Rel.）の USmot 6.2 も上回る (p.10, Table 3)。比較はすべて同一バックボーン（Wan-T2V-1.3B）の自前ベースラインに対するものである (p.9, 5.2)。

## Key claims

### 何が新しいか（核心）

- **統一インターフェース**: 既存手法は T2I か T2V のどちらかに偏る。Table 2 は、9D 姿勢・T2I+T2V・物体/カメラ分離・実写+合成データのすべてを満たすのは SceneDesigner++ のみ、と主張する (p.6, Table 2)。
- **絶対 + 相対の分離**: 絶対姿勢（CNOCS map 系列）はフレームごとの空間的な位置合わせを担い、相対姿勢（VPRoPE）はフレーム間の姿勢遷移を担う。CNOCS map 系列を単純に条件づけるだけでは、動きが硬く不自然になる（rigid / unnatural）と述べる (p.2, p.7)。
- **VPRoPE**: RoPE の回転行列に物体の相対姿勢（T_c2o）またはピクセル単位の方向角を入れ、アテンションスコアが物体間の相対姿勢に依存するようにする。ヘッドごとの学習可能な直交変換 H_θ,h を挟み、ヘッドごとに別の部分空間で姿勢関係を表現させつつ特徴ノルムを保つ (p.8)。
- **軽量な入力層条件づけ**: 前身 SceneDesigner が使った ControlNet 風の分岐を捨て、入力層の連結 + MLP に置き換えて計算・メモリの負荷を避ける (p.3, p.6)。
- **2 段階学習 + カメラ制御の後付け**: 絶対と相対のパラメータを別々に学習するため、独立に学習したカメラ制御モジュール（UCPE 構造）を後から組み込める (p.3, p.11)。

前身 SceneDesigner（T2I のみ）との差分: 前身は ControlNet 風分岐 + 第 2 段階で強化学習（背面など低頻度姿勢の改善、報酬は位置・サイズ・向きの忠実度、報酬ハッキング防止に prior preservation loss）+ 推論時の Disentangled Object Sampling（全体と物体別の速度場を物体マスクで合成して属性漏れを抑える）を用いた。学習データは OmniNOCS と MSCOCO を組み合わせた ObjectPose9D（手作業で絞り込み・修正）(p.4, 3.2)。本論文の SceneDesigner++ はこの強化学習段階を持たない（Stage I/II はともにフロー・マッチング損失 + 領域損失）(p.7, p.9)。

### 手法

#### 問題設定と CNOCS map (p.4, 3.1)

- T2I: プロンプト c_p と M 個の物体の 9D 姿勢 P = (l, s, r)（3D 位置・サイズ・向き）が与えられ、両方に整合する画像を生成する。T2V では姿勢がフレーム f = 1..F に時間拡張される (p.4)。
- CNOCS map（前身論文の提案）: 通常の NOCS はカテゴリ共有の正規化物体座標空間に各ピクセルの 3D 座標を RGB で符号化するが、正確な形状（CAD モデル）が必要になる。CNOCS は 3D 直方体（cuboid）を形状の代理に使い、この制約を外す (p.4)。
- 構築手順（Eq. 1）: ピクセル (u,v) のカメラ光線と物体直方体群の交点（可視表面点とその物体 index o_i）を求める → 同次行列 T_c2o（4×4）でカメラ空間から物体空間へ変換 → 直方体の辺長で正規化 → render 関数を適用。render は前身では恒等関数で、CNOCS[u,v] = (x_no, y_no, z_no) (p.4)。
- 位置づけ: 暗黙的な姿勢埋め込み（空間を意識しない）と対比し、ピクセル整合で幾何的に解釈可能な密な誘導を与えるため、効率的な教師信号になると述べる (p.4)。

#### 動画 DiT のアテンションと RoPE の復習 (p.4–5, 3.3)

- ノイズ付き動画潜在 z ∈ R^{F×H×W×C} を N = FHW 個のトークンに平坦化し、各トークンが (t, h, w) 座標 p を持つ。Q, K, V ∈ R^{N×d}、アテンション重み A = Softmax(f(Q,P)ᵀ f(K,P) / √d) (p.4–5, Eq. 2–3)。
- 1D RoPE は位置 m に対しブロック対角の 2×2 回転 [cos(mθ_i), −sin(mθ_i); sin(mθ_i), cos(mθ_i)] を適用し、θ_i = θ_base^{−2i/d}（通常 θ_base = 10000）。Q_m と K_n の内積は相対位置 (n−m) のみに依存する (p.5, Eq. 4–5)。
- 3D RoPE は d = d_t + d_h + d_w の 3 ブロックに分け、時間・高さ・幅の各座標を別々に回転させる (p.5, Eq. 6–7)。

#### ObjectPose9D++ (p.5–6, 4.1)

- 動機: 元の ObjectPose9D は画像品質が相対的に低く、アノテーションにノイズがある (p.5)。高品質な内部画像と合成レンダリング画像を追加する。
- 合成画像: 公開サイトから 3D アセットを大量に収集し、向きが本質的に曖昧なものを除外。Blender の Cycles で 1〜3 物体のシーンを手続き的に構築し、配置・照明・背景・カメラ視点をランダム化 (p.5)。
- 動画サブセットの出典: 内部の高品質動画（動きとカテゴリが多様）/ Objectron（実環境の物体中心動画、カメラが動いて静止物体を撮影、9 カテゴリ、各フレームの有向 3D バウンディングボックスと 3D 変換あり）/ PFERD（複数の同期・較正カメラで撮った馬の動作系列、フレームごとの hSMAL 形状と 3D 変換）/ CARLA で自作した合成データ（移動する車両・歩行者・自転車・静止した路側物、道路レイアウトと天候が多様）(p.5)。
- 追加分の合計: 画像 16,561 枚・動画 31,540 本（Table 1 の合計と一致）(p.5)。
- アノテーション（Fig. 2）: 内部データは SAM 3 でマスク抽出 → SAM 3D でメッシュと T_c2o を推定 → メッシュから 3D バウンディングボックスを導出し T_c2o で CNOCS map に変換。動画は推定が不完全・不連続なサンプルと誤アノテーションのサンプルを破棄 (p.5)。Objectron は記録済みの 3D ボックスと T_c2o を使い、PFERD は hSMAL 形状をレンダリングしたメッシュから物体直方体を作る (p.5–6)。合成データは Blender / CARLA が記録する真値の 9D 姿勢を変換 (p.6)。
- キャプション: 強力な VLM（[[wiki/entities/qwen3-vl]]、参考文献 [79]）で画像・動画のキャプションを生成。効率化のため動画は一様に 10 フレームをサンプルして付与 (p.6)。

#### SceneDesigner++ の全体像 (p.6, 4.2)

Wan-T2V（[23]）を土台に、(1) 絶対姿勢エンコーディング（CNOCS map 系列でフレームごとの密な条件）と (2) 相対姿勢エンコーディング（VPRoPE）の 2 つで物体姿勢を条件づける。2 つのパラメータ群の最適化を 2 段階に分離する (p.6)。

#### Stage I: 絶対姿勢エンコーディングの学習 (p.6–7, 4.2.1)

- ControlNet 風の分岐を、軽量な入力層条件づけ（Eq. 8）に置換: ẑ' = Φ_proj(Concat(ẑ, Φ_cnocs(CNOCS)))。Φ_cnocs が CNOCS map をノイズ付き視覚潜在と同じ空間に射影し、チャネル方向に連結、Φ_proj が事前学習バックボーンの入力空間へ戻す (p.6–7)。
- 学習対象は Φ_cnocs と Φ_proj のみ。フレーム間の相互作用を避け、ピクセル整合 CNOCS map と物体外観の空間対応の学習に集中させるため T2I データで学習する。動画サンプルからは 1 フレームとその CNOCS map をランダムに選び、text-image-CNOCS の三つ組にする。画像・動画の両サブセットを使う (p.7)。
- 損失（Eq. 9–10）: フロー・マッチング損失 L_flow,T2I = E‖v_θ(z_t, t, c_p, CNOCS) − (ε − z_0)‖²₂（z_t = tε + (1−t)z_0）に、姿勢制御に関わるトークンの重みを上げる領域損失 L_region（CNOCS map 由来の物体マスク M_obj を速度場と目標の両方に掛けた二乗誤差）を重み γ で加える。L_Stage-I = L_flow,T2I + γ L_region (p.7)。

#### Stage II: 相対姿勢エンコーディングの学習 (p.7–9, 4.2.2)

- 動機: Stage I 後はフレーム単位の姿勢制御ができるが、T2V データで CNOCS map 系列を条件に直接ファインチューンするだけでは、フレーム間遷移の幾何的手がかりがなく、硬く不自然な動きになる (p.7)。

**VPRoPE-G（グローバル版, Eq. 11–12）**: 物体全体のグローバルな T_c2o を RoPE 行列としてブロック対角に複製する（I_{d/4×d/4} ⊗ T_c2o）。クエリ m とキー n の内積は T_c2o^m (T_c2o^n)^{-1}、つまり相対物体姿勢に依存する (p.7)。限界は 2 つ: (a) 物体領域内の全トークンに同じ 3D 変換を放送するため、物体を 1 つの塊として扱いピクセル単位の関係を作れない、(b) 全チャネルに同一の変換を適用するので RoPE の多周波構造（高周波=局所関係、低周波=長距離依存）を失い周波数非依存になる (p.7)。

**VPRoPE-L（ローカル版, Eq. 13–16）**: CNOCS map のピクセル整合な幾何を使う。恒等 render のもとで CNOCS[u,v] が正規化座標 v = [x_no, y_no, z_no]ᵀ を保持する。各軸 a ∈ {x,y,z} について v と軸 e_a のなす方向角 φ^(a) = atan2(√(‖v‖² − (vᵀe_a)²), vᵀe_a) を求め (p.8, Eq. 13)、区間 [0°, 180°] を固定幅のビンに分割する Disct 関数で離散位置 index b^(a) に写し、各軸の回転行列 R^(a)(b^(a)) を RoPE と同じ形で構築する (p.8, Eq. 14)。3 軸を結合して f_local(x, b) = BD_{a=x,y,z}(R^(a)(b^(a))) xᵀ (Eq. 15)。アテンションスコアは b_n − b_m（相対的な角度距離）に依存する (Eq. 16)。ピクセル単位の対応を作りつつ標準 RoPE の多周波構造を保つので、表現力が高いと主張する (p.8)。

**相対姿勢エンコーディングの組み込み (p.8, Eq. 17–19)**:

- 目標は、学習可能パラメータを少数に抑えて効率的に最適化し、元モデルの動きの事前分布をなるべく保つこと (p.8)。
- ヘッドごとに直交変換 H_θ,h ∈ R^{d×d}（H^T H = I）を導入し、クエリ・キーを姿勢依存の回転の前にヘッド固有の正規直交基底へ写す。特徴ノルムを保つ (p.8)。
- 制約付き最適化を避けるため H_θ,h = exp(0.5 (W_θ,h − W_θ,hᵀ)) とパラメータ化する（W は学習可能、exp は行列指数）(p.8, Eq. 17)。W − Wᵀ は歪対称なので、その行列指数は直交行列になる（解説。論文は「直交性を制約なし最適化で課す」と述べる）。
- f_global/local(x, T_c2o / b) = R̄^{global/local}(T_c2o / b) H_θ,h xᵀ (Eq. 18)。VPRoPE-L のスコアは Q_m H_θ,hᵀ R̄^{local}(b_n − b_m) H_θ,h K_nᵀ と書け、相対角度距離に依存しつつ各ヘッドが共有の姿勢依存回転を異なる基底で解釈する (p.8)。
- 最終形（Eq. 19）: f_final(x, p, T_c2o / b) = f_RoPE-3D(x, p) + λ_θ · I_obj · f_global/local(x, T_c2o / b)。λ_θ は学習可能な係数で 0 に初期化（学習開始時は元の RoPE と一致する）。I_obj は、トークンが物体領域内なら 1・それ以外 0 のスカラー指示子で、姿勢制御に関わるトークンにのみ VPRoPE を適用する (p.8–9)。
- アテンションスコアの展開（Eq. 20）: 通常の RoPE（content↔content）項 + λ_θ I^n_obj (f_RoPE-3D^m)ᵀ f^n_global/local + λ_θ I^m_obj (f^m_global/local)ᵀ f^n_RoPE-3D（content↔pose 項）+ λ_θ² I^m_obj I^n_obj (f^m_global/local)ᵀ f^n_global/local（pose↔pose 項）。content↔pose は元の視覚内容と姿勢条件づき表現の相互作用、pose↔pose は姿勢の類似度を捉える (p.9)。（OCR で欠けた数式を PDF 原本画像で補正）
- Stage II の損失（Eq. 21）: L_flow,T2V（T2V データのフロー・マッチング損失、CNOCS map F 枚の系列を条件）+ γ L_region。学習対象は新規導入パラメータのみ（Stage II で VPRoPE を注入し新規パラメータのみ最適化）(p.3, p.9)。

#### カメラ制御モジュールとの結合 (p.11, 5.5)

独立に学習したカメラ制御モジュールを組み込む。構造は UCPE（[64]）に従い、カメラ運動アノテーション付きデータで事前学習した重みから初期化する (p.11)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベースモデル | Wan-T2V-1.3B（公式の事前学習重みで初期化） | p.9, 5.1 |
| オプティマイザ・学習率 | Adam・1×10^-4 | p.9, 5.1 |
| グローバルバッチサイズ | 16 | p.9, 5.1 |
| Φ_cnocs・Φ_proj | ともに MLP（活性化 GELU） | p.9, 5.1 |
| VPRoPE-L の次元配分 d_x, d_y, d_z | 事前学習モデルの元の RoPE の時間・高さ・幅の分割と同じ | p.9, 5.1 |
| VPRoPE-L のビン幅 | 1 | p.9, 5.1 |
| 学習 iteration | Stage I: 6K、Stage II: 12K | p.9, 5.1 |
| 領域損失の重み γ | 0.3（両 Stage） | p.9, 5.1 |
| GPU 種別・台数・学習時間 | 本文に記載なし（確認できなかった） | — |

追加データ（ObjectPose9D++ のうち元の ObjectPose9D に加えた分）:

| Modality | Source | Data Type | # Samples | Resolution (F×H×W) | Pose Annotation |
|---|---|---|---|---|---|
| Image | Internal Data | Real | 6561 | 1×480×832 | SAM3+SAM3D |
| Image | Synthetic Simulation | Synthetic | 10000 | 1×480×832 | Ground-Truth Engine State |
| Video | Internal Data | Real | 5943 | 81×480×832 | SAM3+SAM3D |
| Video | Objectron[72] | Real | 10469 | 81×832×640 | 3D Transformation+3D Bounding Box |
| Video | PFERD[73] | Real | 6590 | 81×480×832 | 3D Transformation+hSMAL shape |
| Video | CARLA[74] | Synthetic | 8538 | 81×480×832 | Ground-Truth Engine State |

（p.5, Table 1）。合計は画像 6561 + 10000 = 16,561、動画 5943 + 10469 + 6590 + 8538 = 31,540（本文の 16,561 画像・31,540 動画と一致、再計算済み）(p.5)。元の ObjectPose9D 自体の件数は本文に記載なし。

#### 比較手法（ベースライン、すべて同一基盤モデル）(p.9, 5.2)

1. **2D BBox**: 3D 直方体を画像平面に射影し、その最小外接矩形を制御信号にする。
2. **3D BBox**: 有向 3D 直方体を画像平面に射影してレンダリングした二値マスクを制御信号にする。
3. **IPE（implicit pose embedding）**: 3D 変換を平坦化・射影して 1D ベクトルにし、視覚トークンに追加してアテンションで取り込む。新規 LoRA モジュールを 2 段階学習で最適化。先行研究 [35], [44] で採用された方式。
4. **w/o Rel.**: 絶対姿勢エンコーディングのみを注入・最適化（VPRoPE なし）。

1〜3 とも Eq. 8 の入力層条件づけを用い、SceneDesigner++ と同じ学習設定で T2I・T2V を最適化する（IPE は LoRA を使う）(p.9)。外部の既存手法（InstanceDiffusion・3DTrajMaster 等）との直接の数値比較は本文に無い（確認できなかった）。

#### T2IVPoseEval の構成 (p.9, 5.2)

- 各テストケース = テキストプロンプト + 物体の 3D 位置・サイズ・向きの 9D 姿勢条件。実画像・実動画から姿勢を抽出する。T2I は MS-COCO からランダムサンプル、T2V は Objectron のテストセットと SpatialVID の動画。GT 姿勢の無いデータは 4.1 のパイプラインで処理し、各比較モデルの入力表現に変換する (p.9)。
- プロンプトは LLM が生成: M 個の物体を含むシーンを説明し、空間・向きの記述を避ける。前面が明確なカテゴリ（車・バス・自転車・椅子・犬・馬など）のみを使い、前面が曖昧なもの（ボール・ボウル・ボトル・木・岩など）は避ける。各物体を静止か移動にランダムに割り当て、カメラ運動は記述せず、環境・外観・照明・スタイルは多様化し、位置・サイズ・向き・移動方向は明示しない (p.9)。
- 規模: T2I 255 件・T2V 326 件 (p.9)。

#### 評価指標 (p.9)

- **姿勢精度**: SAM 3D で生成画像から各対象物体の中心 l̂ とサイズ ŝ を推定し、共通カメラ座標・一貫したシーンスケールで入力 l, s と比較。Trans.Err = ‖l̂ − l‖²₂ / ‖s‖²₂、Size.Err = (1/3) Σ_{k=1}^{3} |ŝ_k − s_k| / s_k（低いほど良い）。向きは先行研究 [44], [46] に従い回転角誤差 Rot.Err を報告（単位は本文に記載なし）。
- **生成品質**: 事前学習モデル [23] が生成した画像・動画を参照として、T2IVPoseEval 上で FID・FVD。人間の選好を反映する PickScore・HPSv2.1 も併記。
- **ユーザースタディ**: 局所的な物体運動の一貫性を測る専用指標がないため補助評価として実施。Pose Fidelity USpos（目標の位置・サイズ・向きに従うか、1〜10）、Motion Coherence USmot（硬い遷移・時間的アーティファクト・不自然な変形なく滑らか自然か、1〜10。T2V サブセットのみ）。参加者 40 人が、同じテキストプロンプト・目標姿勢・シードで各手法が生成した匿名の画像・動画を評価し、全ケースで平均 (p.9, p.10)。

### 主結果

#### Table 3: 9D 姿勢精度とユーザースタディ (p.10, Table 3)

PDF 原本の pdftotext と OCR を照合し、数値の一致を確認した。

| Task | Method | Trans.Err↓ | Size.Err↓ | Rot.Err↓ | USpos↑ | USmot↑ |
|---|---|---|---|---|---|---|
| T2I | 2D BBox | 0.31 | 0.71 | 1.73 | 4.9 | - |
| T2I | 3D BBox | 0.09 | 0.28 | 1.10 | 6.5 | - |
| T2I | IPE | 0.23 | 0.67 | 0.58 | 6.2 | - |
| T2I | Ours | 0.06 | 0.19 | 0.24 | 9.2 | - |
| T2V | 2D BBox | 0.42 | 0.78 | 1.92 | 4.6 | 5.3 |
| T2V | 3D BBox | 0.17 | 0.34 | 1.45 | 6.3 | 5.4 |
| T2V | IPE | 0.36 | 0.65 | 0.84 | 6.4 | 7.3 |
| T2V | w/o Rel. | 0.11 | 0.29 | 0.35 | 8.1 | 6.2 |
| T2V | Ours+VPRoPE-G | 0.07 | 0.32 | 0.31 | 8.4 | 7.7 |
| T2V | Ours+VPRoPE-L | 0.08 | 0.27 | 0.29 | 8.5 | 8.1 |

（p.10, Table 3。キャプションの記述: 低い Trans.Err・Size.Err・Rot.Err が良い姿勢制御、高い USpos・USmot が良い忠実度・一貫性。「Our method achieves the best overall pose accuracy, with VPRoPE-L yielding the most coherent object motion.」）

読み取りの補足（表の値から確認できる範囲）:

- T2V の Trans.Err は VPRoPE-G が 0.07、VPRoPE-L が 0.08 で、わずかに G が良い。Size.Err は L（0.27）が G（0.32）より良く、これは 3D BBox（0.34）と IPE（0.65）、w/o Rel.（0.29）のうち L が最小。Rot.Err は L（0.29）が G（0.31）より良い。USpos は L 8.5 > G 8.4。USmot は L 8.1 > G 7.7 > IPE 7.3 > w/o Rel. 6.2 > 3D BBox 5.4 > 2D BBox 5.3。
- T2V の USmot で IPE（7.3）は w/o Rel.（6.2）より高い。IPE は姿勢精度は低い（Trans.Err 0.36）が、動きの自然さの評価は絶対エンコーディングのみより上、という結果が表から読める（論文本文はこの点に個別言及していない）。
- 本文の説明: 2D BBox は 3D の手がかりが無く全姿勢指標で低性能。3D BBox は位置・サイズ（Trans.Err・Size.Err）を部分的に改善するが、向き（Rot.Err）の記述には粗すぎる。フレームごとの制御信号を時間軸に単純拡張したベースラインに比べ、VPRoPE は相対姿勢に条件づけてフレーム間の幾何対応を作り、USmot が示すとおりより一貫した動きになる。VPRoPE-L はピクセル単位の幾何対応を捉え、USmot が VPRoPE-G より高い (p.10–11)。
- 定性結果: T2I では 2D/3D BBox は向きの曖昧さに悩まされ、IPE は緩和するが空間非依存性が精度を制限する（Fig. 5 の 2 行目の車は誤った位置に置かれる）(p.10)。T2V では CNOCS 系（w/o Rel.・Ours）以外は姿勢忠実度が低い。ただし w/o Rel. や 2D/3D BBox は遷移を律する幾何の手がかりを捉えられず、Fig. 6 の 2・3・5 行目でペンギンの足やオオカミの四肢が極端にこわばり、剛体変換のような動きになる。Ours は正確な姿勢とより一貫した動きを両立する (p.10–11)。Fig. 7 では、3・4 行目の大きな動きで現実的なモーションブラーが生じ、5 行目で相互遮蔽下でも外観が一貫する (p.10)。

#### 物体運動とカメラ運動の同時制御 (p.11, 5.5, Fig. 8)

独立に学習した UCPE 構造のカメラ制御モジュールを組み込んだ結果、背景の動きは指定カメラ軌道に追従し、物体の動きは CNOCS map 系列の姿勢に忠実。2 行目の例ではカメラが徐々に引き、背景の木が小さくなる一方、キツネはカメラが引くより速く近づくためフレーム内で大きくなる。物体運動とカメラ運動を分離しつつ遠近変化と時間的一貫性を保つと述べる。定量評価は無く、定性結果のみ (p.11–13, Fig. 8)。

### Ablation・分析

#### Table 4: アブレーション（すべて VPRoPE-L 構成）(p.11, Table 4)

| Task | Method | Trans.Err↓ | Size.Err↓ | Rot.Err↓ | FID↓ | FVD↓ | PickScore↑ | HPSv2↑ |
|---|---|---|---|---|---|---|---|---|
| T2I | w/o L_region | 0.05 | 0.26 | 0.28 | 28.1 | - | 22.15 | 0.269 |
| T2I | Ours | 0.06 | 0.19 | 0.24 | 29.7 | - | 22.37 | 0.276 |
| T2V | w/o L_region | 0.13 | 0.29 | 0.38 | 30.8 | 278.4 | 22.26 | 0.271 |
| T2V | w/ Head-Shared Transformation | 0.14 | 0.32 | 0.36 | 31.4 | 295.6 | 22.20 | 0.273 |
| T2V | w/o Orthogonality | 0.09 | 0.24 | 0.34 | 37.2 | 584.7 | 21.96 | 0.264 |
| T2V | Ours | 0.08 | 0.27 | 0.29 | 31.7 | 297.9 | 22.24 | 0.275 |

（p.11, Table 4。「Ours」の姿勢精度は Table 3 の T2I Ours（0.06/0.19/0.24）・T2V Ours+VPRoPE-L（0.08/0.27/0.29）と一致することを確認した）

比較した 3 変種 (p.11, 5.4): (1) w/o L_region = 領域損失を除去（領域を意識した教師信号の重要性）、(2) w/ Head-Shared Transformation = ヘッドごとの変換を全ヘッド共有の単一の直交変換に置換（ヘッド固有の幾何モデリングの利点）、(3) w/o Orthogonality = Eq. 17 の直交性制約を外し H_θ,h を自由に最適化（直交パラメータ化の効果）。

論文の読み: 領域損失を外すと物体領域への教師が弱まり、全体の姿勢精度が下がる。単一直交変換の共有は表現力を制限し、やはり姿勢精度が下がる。直交性の除去は生成品質を劣化させる。完全モデルは精度と品質のバランスが良い (p.11–12)。

表から確認できる内訳（再計算なし・直接比較）:

- **w/o Orthogonality の品質崩れが最大**: T2V の FVD は 584.7 で、Ours の 297.9 の約 1.96 倍（584.7 / 297.9 = 1.963）。FID も 37.2（Ours 31.7）、PickScore 21.96（Ours 22.24）、HPSv2 0.264（Ours 0.275）と全指標で悪化。一方、姿勢精度のうち Trans.Err（0.09 vs 0.08）と Size.Err（0.24 vs 0.27）は Ours と同等〜Size.Err は w/o Orthogonality の方が良い。Rot.Err は 0.34 vs 0.29 で Ours が良い。直交性は姿勢精度より品質の安定に効く、という読みになる（表からの解釈）。
- **Head-Shared**: T2V で Trans.Err 0.14（Ours 0.08）、Size.Err 0.32（0.27）、Rot.Err 0.36（0.29）と姿勢 3 指標すべて悪化。FID 31.4・FVD 295.6 は Ours（31.7・297.9）よりわずかに良い。
- **w/o L_region**: T2V では Trans.Err 0.13（0.08）、Size.Err 0.29（0.27）、Rot.Err 0.38（0.29）が悪化。FID 30.8・FVD 278.4 は Ours（31.7・297.9）より良い（領域損失は姿勢精度と引き換えに視覚品質指標をわずかに下げる方向）。
- **T2I の w/o L_region**: Trans.Err は 0.05 で Ours（0.06）よりむしろ良く、Size.Err 0.26（0.19）・Rot.Err 0.28（0.24）は悪化。FID も 28.1 で Ours（29.7）より良い。PickScore 22.15 < 22.37、HPSv2 0.269 < 0.276 は Ours が良い。論文本文の「領域損失を外すと全体の姿勢精度が下がる」は Trans.Err を除く 2 指標で成り立つ（T2I の Trans.Err は例外）。

#### VPRoPE-G と VPRoPE-L の比較・w/o Rel. (p.10, Table 3)

- w/o Rel.（絶対エンコーディングのみ）は T2V で VPRoPE を加えた構成より Trans.Err（0.11 vs 0.07/0.08）、Rot.Err（0.35 vs 0.31/0.29）、USpos（8.1 vs 8.4/8.5）、USmot（6.2 vs 7.7/8.1）がすべて劣る。VPRoPE が姿勢忠実度と動きの自然さの両方に寄与する一方、Size.Err は w/o Rel.（0.29）と VPRoPE-G（0.32）で G の方が悪い点に注意（p.10, Table 3）。
- 最終モデルは VPRoPE-L を採用（Eq. 19 の最終形は G/L のどちらかを選ぶ記法。実験の既定は L）。VPRoPE-L の優位は Size.Err・Rot.Err・USpos・USmot、VPRoPE-G の優位は Trans.Err のみ (p.10, Table 3)。

### 制約・限界・失敗ケース

- 論文自身が認める限界は 1 点: 画像→動画（I2V）生成への対応は、基盤となる事前学習モデルの画像条件づけ能力に制約される (p.12)。今後はより汎用な生成基盤モデルを調べ、より幅広い条件モダリティに対応する姿勢制御フレームワークを開発する予定 (p.12)。
- 評価面（論文外の観察。推測を含む）: 比較は同一バックボーンの自前ベースライン 4 種（2D/3D BBox・IPE・w/o Rel.）に限られ、InstanceDiffusion・3DTrajMaster・CineMaster などの既存手法との定量比較は本文に無い。バックボーンは 1.3B と小規模で、より大きなモデルでの確認は述べられていない。ユーザースタディは 40 人・各ケースの平均で、分散や信頼区間は報告されていない。カメラ同時制御は定性結果のみ。Rot.Err の単位も記載されていない。
- Table 4 の T2I 領域損失アブレーションでは、Trans.Err と FID のように w/o L_region が Ours を上回る指標がある（上記）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Rot.Err（T2V） | 0.29（VPRoPE-L）/ 0.31（VPRoPE-G）/ 0.35（w/o Rel.）/ 1.45（3D BBox） | T2IVPoseEval T2V | (p.10, Table 3) |
| USmot（T2V、動きの自然さ） | 8.1（VPRoPE-L）/ 7.7（VPRoPE-G）/ 6.2（w/o Rel.）/ 7.3（IPE） | 40 人・1〜10 点 | (p.10, Table 3) |
| USpos（T2I） | 9.2（Ours）/ 6.5（3D BBox）/ 4.9（2D BBox） | 同上 | (p.10, Table 3) |
| Trans.Err（T2I） | 0.06（Ours）/ 0.09（3D BBox） | T2IVPoseEval T2I | (p.10, Table 3) |
| FVD（T2V） | 297.9（Ours）/ 584.7（w/o Orthogonality） | VPRoPE-L 基準 | (p.11, Table 4) |
| 追加データ | 画像 16,561・動画 31,540 | ObjectPose9D++ | (p.5, Table 1; p.5, 4.1) |
| ベンチ規模 | T2I 255・T2V 326 | T2IVPoseEval | (p.9, 5.2) |
| 学習 iteration | Stage I 6K / Stage II 12K | バッチ 16・lr 1×10^-4 | (p.9, 5.1) |
| 領域損失重み γ | 0.3 | 両 Stage | (p.9, 5.1) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ・arXiv 番号（p.13–15）: 研究内容ではない書誌情報のため。
- Eq. 1–21 内の添字・定数（θ_base = 10000 と bin 幅 1 は本文に収録済み）: 式の記号であり、実験値ではない。
- Fig. 1, 2, 3, 4, 5, 6, 7, 8（p.2, p.6, p.7, p.8, p.10, p.11, p.12, p.13）: 図中は定性画像・模式図で、数値は本文・表に全て出ている。画像内のプロンプト文面の一部は本文で省略表記（「…」）されており、全文は判読対象外。
- ObjectPose9D の元データ件数: 本文に記載なし（確認できなかった）。
- 学習の GPU 種別・台数・所要時間、Rot.Err の単位: 本文に記載なし（確認できなかった）。
- 参考文献番号（[26], [64]-[66], [69], [70], [71] など）と節番号（5.2, 5.5）: 引用・見出しの番号で実験値ではない。
- 本レポート内の派生値 1.96 / 1.963（FVD 584.7 / 297.9 の再計算）・arXiv ID・Eq. 17 の係数 0.5・角度区間 180°: 論文の表値ではなく自前計算または式・書誌情報。
- ページ見出しの行番号（IEEE ヘッダ「VOL. 14, NO. 8, AUGUST 2021」等のテンプレート文字列）: 研究内容ではない。

## What it changes in the wiki

- 相対位置エンコーディングの拡張例として [[wiki/concepts/rotary-position-embedding]] に「姿勢を RoPE の回転に組み込む VPRoPE（Eq. 19: λ 初期値 0 で元モデルを保ち、物体トークンにのみ適用）」を追記する候補。
- 「学習可能な直交変換を行列指数で作る」（H = exp(0.5(W − Wᵀ))）は、Muon / 直交制約付き最適化など LLM 側の直交性トピックと比較する材料。ヘッド共有より head-wise、直交性除去で FVD が約 2 倍（584.7 vs 297.9）に悪化、という ablation を例にできる。
- [[wiki/concepts/flow-matching]] の損失（Eq. 9, 21）を使う条件づけ手法の設計差（ControlNet 風分岐 vs 入力層連結 + MLP vs LoRA 型 IPE）の比較事例として、ControlNet・条件付き拡散の概念ページを更新する候補。
- 動画生成の基盤モデルとして Wan-T2V-1.3B（[[wiki/entities/wan]]）を土台にした事例として、[[wiki/entities/wan]] ページへ追記する候補。
- 画像・動画の 3D 理解を支える部品として SAM 3 / SAM 3D（アノテーション）、Qwen3-VL（キャプション）が自動アノテーションパイプラインで使われている点は、データ構築の知見カタログ向けの材料。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]（LLM Radar 2026-11-28 ダイジェスト経由で取り込み）
- 前身: SceneDesigner（NeurIPS 2026 掲載の T2I 9-DoF 姿勢制御。参考文献 [36]）。wiki 内に専用ページはない。
- [[wiki/concepts/rotary-position-embedding]] / [[wiki/concepts/flow-matching]]
- 基盤モデル: [[wiki/entities/wan]]（参考文献 [23]）、SAM 3 / SAM 3D（[77], [78]）、Qwen3-VL（[79]）、UCPE（カメラ制御、[64]）

> Full text: [[raw/papers/SceneDesigner_A_Unified_9_DoF_Pose_Control_Framework_for_T2I_and_T2V_Generation]]
