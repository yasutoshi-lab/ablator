---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Rehearse_in_3D_Render_in_2D_Physically_Consistent_and_Editable_Robot_World_Models.pdf
sidecar: raw/papers/Rehearse_in_3D_Render_in_2D_Physically_Consistent_and_Editable_Robot_World_Models.md
tags: [paper, world-model, robotics, video-generation, 3d]
confidence: high
---

# Rehearse in 3D, Render in 2D: Physically Consistent and Editable Robot World Models

## Citation

> **実行注記**: 前任マネージャーが使用量上限で停止したため、無人実行中に引き継ぎ再起動 1 回（P2 検証 r1 から再開）。検証は修正 1 ラウンド後に PASS。

- **タイトル**: Rehearse in 3D, Render in 2D: Physically Consistent and Editable Robot World Models（提案モデル名 RehearsalWorld）
- **著者**: Guangyu Liu（同済大学）、Hanbei Zhan（浙江大学）、Hanzhang Wang・Huijia Zhang・Linjie Hu・Bin Xiao・Xuan Zhou・Dong Zhang・Hanwei Liu（Huawei Technologies Ltd.、Liu は責任著者）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（掲載 venue の記載は確認できなかった）
- **arXiv**: 2611.34288
- **URL**: https://arxiv.org/abs/2611.34288
- **取得・補正の記録**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 で領域検出）。要直読の (p.15)・(p.16)・(p.17) は PDF 画像と pdftotext を突き合わせ、p.15 の定数と Fig. S3 の数値、p.17 の Table S2（太字・下線の位置を含む）は OCR と一致した。Figure S4 (p.16) は軌跡プロットで数値ラベルが読めず、プロット内の値は判読不能。あわせて p.6 と p.8 の主要表も画像で太字・下線の位置を確認した。

## Summary

- ロボット操作の世界モデルを、物理応答を担う 3D 側（3D Interaction Rehearsal, 3DIR）と見た目を担う動画生成側（Rehearsal-Aligned Video Generation, RAVG）に分離した編集可能モデル RehearsalWorld を提案する (p.1)。
- 事前学習済み 3D point-flow モデル PointWorld [10] の予測を、応答を意識した物体グルーピング（RAOG）・把持記憶（PGM）・接触構造リファイナ（CSR）で補正し、その投影を条件に Wan2.1 系の動画生成器を LoRA で微調整する (p.3, p.5)。
- 実 DROID の把持系列 1,200 本（変形 500・関節 200・剛体 500）で、PointWorld に対し gripper-relative offset を約 79%〜84% 削減した（変形 112.5→18.2 mm、関節 49.1→10.5 mm、剛体 76.1→12.1 mm）(p.6, Table 1)。
- 動画予測は PSNR 23.92 dB・FVD 149 で、比較した 10 指標すべてで 1 位。Kinema4D に対し PSNR は 4.61 dB 向上、FVD は約 43% 減 (p.2, p.6, Table 2)。
- 3D の Overstretching 率では +Rigid fitting が 0.0 で 1 位、RehearsalWorld は 2 位（4.9・2.9・3.2）(p.6, Table 1)。人手評価の Visual・Temporal では Kinema4D・PointWorld+RAVA との差は有意でなく、有意に勝つのは Contact・Motion (p.8, Table 3)。
- 物理応答と描画の分離により、再学習なしで材質編集（剛体・ゼリー・布）と視点編集ができる (p.5, p.8)。ただし評価は主に把持で、材質編集は定性例のみと著者自身が述べている (p.8)。

## Key claims

### 何が新しいか（核心）

- 既存の動画世界モデルは視覚的にはもっともらしくても物理的な整合性（物体応答・接触・物性）が保証されないという問題意識から出発する (p.2)。RGB と深度・点マップを同時生成する TesserAct [40]・Aether [41]・4DNeX [4]・Kinema4D [35] は、同時学習だけでは RGB と幾何の整合が保証されず、Kinema4D は環境応答にめり込み（penetration）が残ると自ら述べている、と整理されている (p.2)。
- 3D の粒子・点群で相互作用を直接学習する手法のうち PointWorld [10] は、RGB-D と行動を共有 3D 点空間に載せて初期シーン点の将来変位を予測する。ただし構造・材質・接触の制約を明示的には課さず、実 DROID 系列で背景ドリフト・過度な物体の伸び・把持スリップが観察された、というのが著者の観察 (p.2)。また流れが観測表面の動きに限られるため、動画化には別途外観モデルが必要とされる (p.2)。
- 差分: 3D 点の動きを「実世界の相互作用から学習された運動事前分布」として凍結のまま使い、その上に物体レベルの制約（グルーピング・把持の持続・材質条件付き構造制約）を課して 3D 状態を作り直す。その 3D 状態を目標視点へ投影した粗いレンダを時間条件にして動画生成器を微調整する (p.2, p.3)。物理シミュレーションを動画生成に使う先行研究（PhysGen3D [3]、WonderPlay [21]、PSIVG [6] など）とは異なり、実相互作用から学んだ運動事前分布に物体制約をかける点を焦点とする、と位置づけられている (p.2, p.3)。
- 貢献は 3 点: (1) 3D 相互作用リハーサルと動画合成を分離した編集可能な世界モデル RehearsalWorld、(2) 持続的な把持記憶と材質条件付き制約で 3D 軌跡を補正しスリップと歪みを減らす ICR、(3) DROID・BEHAVIOR-1K での評価（把持保持・物体構造・運動精度の改善が生成動画に波及するかの検証を含む）(p.2)。

### 手法

**全体像と記法 (p.3, 3.1)**
- 入力は初期 RGB-D $(I_0, D_0)$、観測カメラ校正 $C_{obs}$、ロボット行動 $q_{0:T}$。出力は補正後の 3D 状態列 $\hat Z_{0:T}$ と、指定カメラ経路に沿った RGB 動画。$T$ は予測ホライズン (p.3)。
- シーン状態は $Z_t=\{z_t^j\}_{j=1}^N$（点 $j$ のワールド座標候補位置）。点インデックスは予測全体で不変 (p.3)。ロボット形状は URDF の順運動学で別に扱い、把持用に局所グリッパ座標系とその時刻 $t$ のワールド変換 $T_t^g$ を定義する (p.3)。カメラ経路 $C=\{C_t\}$ は固定の内部パラメータとワールド→カメラ外部変換を持ち、$C_0=C_{obs}$、既定ではカメラ固定 (p.3)。

**3D Interaction Rehearsal (3DIR) (p.3, 3.2)**
- 事前学習済み 3D point-flow モデル $F$ [10] が $Z_{0:T}$ と視覚・運動点特徴 $\mathbf f$ を出し、ICR の補正演算子 $\mathcal U$ が $\hat Z_{0:T}=\mathcal U(Z_{0:T},\mathbf f;q_{0:T})$ を作る（式 (1)）(p.3)。ICR は 3 コンポーネント（RAOG・PGM・CSR）で物体レベル制約を点変位に課す (p.3)。

**Response-Aware Object Grouping (RAOG) (p.3, p.4, p.13, p.14)**
- 各シーン点が行動にどう応答するかを推定し、応答する物体点群と静的背景に分け、各物体の物理タイプ（剛体・変形・関節）を予測する (p.3, p.4)。背景点は初期観測位置に固定して $\hat z_t^j=z_0^j\ (j\in B)$ とし、ドリフトを抑える (p.4)。
- 点特徴 $\mathbf f\in\mathbb R^{N\times256}$ に点方向の平均・最大プーリングを行い、各点の初期座標の位置符号化から得た指数変換と掛けて平坦化し $\mathbf f^j$ と連結して拡張特徴 $\hat{\mathbf f}^j\in\mathbb R^{768}$ を作る。MLP が応答スコアを出し、しきい値で応答点 $\mathcal P$ と背景点 $B$ に分ける (p.4)。補足の式 (S1) では、$g_{avg}$ と $g_{max}$ を $e^{a_j}$（$a_j=\tanh(W\rho(z_0^j)+b)$）と掛けて $\hat{\mathbf f}^j=[\mathbf f^j;\ g_{avg}\odot e^{a_j};\ g_{max}\odot e^{a_j}]$ とし、$p_j=\sigma(g_{resp}(\hat{\mathbf f}^j))$、$\mathcal P=\{j:p_j\ge\tau_r\}$ とする (p.13)。
- 応答点は、初期位置間の距離と予測変位の差を使うクラスタリング [29] で $M$ 個の素な物体点群 $\mathcal P^i$ に分割する (p.4)。補足 (S2) では、初期シーンの 16 近傍のうち、初期距離が $r_{pos}$ 以下かつ変位差の二乗平均平方根が $r_{mot}$ 以下の組を辺とし、連結成分を物体群とする (p.13)。群内特徴から物理タイプ $\kappa^i$ を予測し、物体集合 $\mathcal O=\{(\mathcal P^i,\kappa^i)\}$ を得る。物体のメンバーシップは予測中固定 (p.4)。タイプは各群の特徴の平均・最大を連結し type MLP の最確クラスで決める (p.13)。グルーピングは将来の参照軌跡を使わない (p.14)。

**Persistent Grasp Memory (PGM) (p.4, p.13, p.14)**
- 把持開始を検出した時点で、物体点のグリッパ相対位置を保存し、CSR が保存位置と現在のグリッパ姿勢から接触点の目標位置を決める [22] (p.4)。グリッパと物体の近接とグリッパの開閉状態から物体 $O^i$ の把持開始時刻 $t_c^i$ を同定し、付着状態 $b_t^i\in\{0,1\}$ を追跡する。把持開始時に接触点集合 $\mathcal A^i$ を選び、群内全点のグリッパ座標 $r_j^i=(T^g_{t_c^i})^{-1}z^j_{t_c^i}$ を保存（式 (2)）、同時に物体内の近傍グラフ $\mathcal E^i$ と基準辺長 $\ell^{c,i}_{jk}$ を記録する。付着状態・接触点集合・局所座標が相互作用記憶 $\mathcal H_t^i$ となる (p.4)。
- 補足 (S3): グリッパ閉鎖指示を $c^g_t\in\{0,1\}$、サンプルしたグリッパ表面を $G_t^{grip}$ とし、$d_t^i=\min\|z_t^j-g\|$、$b_t^i=c_t^g\,\mathbb 1\{b_{t-1}^i=1\ \text{or}\ d_t^i\le r_g\}$（$b_0^i=0$）。開始時刻は $b_t^i$ が 0→1 に遷移した最新時刻。開始時に $r_a$ 以内の最近傍の適格点を最大 $n_a$ 個選び $\mathcal A^i$ とする。$r_g=0.02$ m、$r_a=0.03$ m、$n_a=16$。グリッパを開くと $b_t^i=0$。解放後も構造基準は保持し、次の把持で新しい接触集合と基準を保存する (p.14)。基準辺長は (S4) で $\ell^{c,i}_{jk}=\|z^j_{t_c^i}-z^k_{t_c^i}\|$。グラフは群内の $k_n=8$ 近傍で、対称化する。最初の把持前は初期幾何から作る (p.14)。保存は群全体なので、自由点は内部構造制約を通じて付着点に追従し変形も許容される (p.14)。

**Contact Structure Refiner (CSR) (p.4, p.14, p.15)**
- 物体タイプ $\kappa^i$ から構成 $Q_{\kappa^i}$ を選び、PGM の把持情報を使って候補軌跡を構造・接触制約のもとで補正する。材質条件付き制約は 3 群: 内部構造・環境相互作用・物理効果 (p.4)。
  - 内部構造制約: 剛体は剛体フィッティングで形状維持。変形物体は隣接辺制約 $\|z_t^j-z_t^k\|\le(1+\epsilon_{\kappa^i})\ell^{c,i}_{jk}$ で過度な伸びを抑える（$\epsilon$ は許容相対伸長）[25] (p.4)。
  - 環境相互作用制約: 把持中は $j\in\mathcal A^i$ について $z^j_{t,target}=T_t^g r_j^i$ とし接触点がグリッパに追従する。サンプルしたロボット表面との距離に基づき物体点を調整してめり込みを抑える [23] (p.4)。
  - 物理効果制約: 重力・環境支持・接触摩擦の効果を近似する。持ち上げ条件を満たす自由点には $h_j^+=\max\{h^i_{min,j},\ h_j-\Delta h_j\}$（$\Delta h_j$ は反復で減衰、支持下限 $h^i_{min,j}$ は把持開始時の高さから導出）(p.4)。
- 3 群の補正を足し合わせて $\hat Z_t^i=Z_t^i+\Delta Z^i_{t,in}+\Delta Z^i_{t,out}+\Delta Z^i_{t,phys}$（式 (3)）(p.4)。$\hat Z_0=Z_0$ を保ち、背景点と元のインデックスのまま統合する (p.4)。
- 補足でのソルバ詳細 (p.14, p.15):
  - 緩和射影 $\tilde P_\zeta(X)=X+\eta_\zeta(P_\zeta(X)-X)$（$\zeta\in\{phys,in,out\}$）。更新は $X^{(0)}=\Pi^i_{t,g}(Z^i_t)$、$X^{(m+1)}=(\Pi^i_{t,g}\circ\tilde P_{out}\circ\tilde P_{in}\circ\tilde P_{phys})(X^{(m)})$（式 (S5)）。1 スイープで物理効果→内部構造→環境相互作用の順に適用し、最後の射影 $\Pi$ が有効接触を把持目標に戻す (p.14)。
  - 剛体: 単一の変換を群にフィット（式 (S6)、基準は最初の把持前は初期位置、以降は PGM 保存位置）。剛体目標のあと接触目標を再適用すると付着点が再び動くので、最終状態は両制約をおおむね満たす程度 (p.14)。
  - 変形: 許容長 $L_{jk}=(1+\epsilon_{\kappa^i})\ell^{c,i}_{jk}$ を超えた辺を、自由端点の重み $w_j,w_k$（付着点は 0）で配分して縮める（式 (S7)）。同時に出る辺補正は平均し変位を $c_{in}$ で頭打ちにする。変形群は $\epsilon=0.10$、$c_{in}=0.01$ m、$\varepsilon_{num}=10^{-8}$。片側境界なので曲げ・折りは許容 (p.14)。
  - 関節: 同じグラフ構築・基準更新・式 (S7) を使い、許容を小さくして $\epsilon=0.05$。局所的な分離を制限し隣接領域の相対回転を許す。この点ベースの近似では、リンク・関節軸・角度制限は未指定 (p.14)。
  - 環境相互作用: クリアランス射影 $x^j\leftarrow x^j+\min\{c_{clear},[d_{clear}-s_t(x^j)]_+\}n_t(x^j)$（式 (S8)、$s_t$ は URDF 表面への近似符号付き距離で負が内側、$n_t$ は外向き法線）。接触復元は式 (S9)。$d_{clear}=0.003$ m、$c_{clear}=0.002$ m (p.15)。
  - 物理効果: 式 (S10)。$h^i_{min,j}=z^j_{t^i_{ref},z}-d_{floor}$、$h_j^+=\max\{h^i_{min,j},h_j-\Delta h_0\rho^m\}$、支持摩擦は接線方向の減衰 $x_\parallel^{j,+}=\hat z^j_{t-1,\parallel}+(1-\mu)(x^j_\parallel-\hat z^j_{t-1,\parallel})$。下向きの補正は $x^j_z-z^j_{t_{ref}^i,z}>h_{lift}$ を満たす自由点のみ、接線減衰は静的シーンで検出した支持接触のみ。基準時刻 $t^i_{ref}$ は最初の把持前は 0、以降は $t_c^i$。$h_{lift}=d_{floor}=0.01$ m、$\Delta h_0=0.002$ m、$\rho=0.8$、$\mu=0.3$ (p.15)。
  - 停止条件: $\max_j\|X_j^{(m+1)}-X_j^{(m)}\|<\varepsilon_{stop}$ か $L_{\kappa^i}$ スイープで打ち切る。$\eta_{in}=0.5$、$\eta_{out}=\eta_{phys}=1$、$\varepsilon_{stop}=10^{-4}$、スイープ上限は剛体 8・変形と関節 12 (p.15)。3 つの増分は (S11) のとおり各スイープの差分の和で、合計が $\hat Z_t^i-Z_t^i$ に一致する。環境項には初期接触射影・ロボットクリアランス・把持目標の復元を含む (p.15)。

**Rehearsal-Aligned Video Generation (RAVG) (p.5, 3.3)**
- Temporal Geometry Projection (TGP): 初期 RGB-D から再構成したシーン表面 $S_0$（RGB 外観とスキニング結合を含む）に、局所重み付きスキニングで点変位を転写する。更新後の物体表面・静的シーン・ロボット形状 $G_t$ をカメラ経路 $C$ に沿ってレンダし $R_t^C=\mathrm{Render}_{C_t}(\hat Z_t,G_t;S_0)$（式 (4)、$t=1,\dots,T$）を得る。この粗い RGB 列が目標視点での運動・配置・遮蔽の手がかりになる (p.5)。
- Render-Aligned Video Adaptation (RAVA): FixAnything [31] のレンダ条件づけを、ロボットと物体の相互作用の動的投影へ拡張。VAE が粗いレンダを時間条件として符号化し、観測された第 1 フレーム $I_0$ を唯一信頼する外観参照とする。生成器 $H_\phi$ は $R_0^C=I_0$、$I^C_{0:T}=H_\phi(I_0,R^C_{0:T})$ で動画を出す（式 (5)）(p.5)。
- 学習時は同じ TGP を参照 3D 軌跡で駆動し、時刻・視点が揃った粗いレンダと実または模擬の RGB フレームの対で生成器を学習する。第 1 フレーム以外の RGB は教師のみで入力条件にしない。推論時は TGP を 3D リハーサル軌跡で駆動し、初期 RGB-D だけを入力とする (p.5)。将来観測は使わない (p.6)。

**材質・視点編集 (p.5, 3.4)**
- Material-conditioned dynamics (MCD): 同じ初期状態・行動のもとで材質応答を比べる。$O^i$ の観測表面から密な粒子をサンプルし位置 $Y^i$・速度 $V^i$ を追跡する。編集可能パラメータ $\theta^i$ が形状保存・伸長抵抗・減衰・長距離付着を制御し、クラス $\kappa^i$ が既定のリハーサル制約を選ぶ (p.5)。各サブステップで速度と重力から候補位置 $\tilde Y^i$ を作り、位置ベース動力学（PBD）[25] で $Y^{i,+}=\mathcal P_{\theta^i,\mathcal A^{mat,i},G_t}(\tilde Y^i;\bar X^i)$（式 (6)）と更新する。$\mathcal A^{mat,i}$ は行動駆動の接触、$\bar X^i$ は補正済みリハーサルによる弱い運動誘導 (p.5)。結果の物体軌跡を、他のシーン・ロボット形状とともに TGP に渡す (p.5)。
- 視点編集: カメラ経路 $C$ だけを変え 3D 軌跡と接触列は固定。観測視点から要求視点へ徐々に遷移し、TGP が各時刻の投影と遮蔽を再計算、同じ式 (5) で動画生成する。実の第 1 フレームが唯一信頼するフレーム (p.5)。両編集は組み合わせ可能で、同じ TGP と生成器を共有し個別の再学習は不要 (p.5)。
- 補足 S3 (p.15, p.16, p.17): 粒子 $S^i=(Y^i,V^i)$ は $S^i_0=(Y^i_0,0)$ で初期化。粒子 $a$ ごとに局所の駆動点集合 $\mathcal B_a^i\subseteq\mathcal P^i$ と正規化重み $\nu_{aj}$ を初期化時に固定し（式 (S12)）、PGM 把持開始時に疎な接触とグリッパ相対参照を粒子へ転写する（式 (S13)）。サブステップは $\tilde y_a=y_a+h(v_a+hg)$、射影、$v_a^+=(1-d)(y_a^+-y_a)/h$（式 (S14)、$h$ はサブステップ長、$d$ は速度減衰）(p.16)。パラメータは $\theta^i=(a_g,a_l,k_e,d,\delta_a)$（大域・局所の形状回復、辺伸長抵抗、速度減衰、長距離付着のゆとり）(p.16)。剛体とゼリーは同じ形状マッチング射影（式 (S15)）を異なる空間スケールで使う: 剛体は物体全体、ゼリーは重なる近傍ごとにフィットして補正を平均する。フレーム単位の重み $a_{\mathcal U}$ は $\alpha_{\mathcal U}=1-(1-a_{\mathcal U})^{1/(n_s n_I)}$（$n_s$ はフレーム当たりサブステップ数、$n_I$ はサブステップ当たり射影数）で射影単位に換算する (p.16)。布は大域形状回復を省き、辺制約 $C^{edge}_{ab}=[\|y_a-y_b\|-\ell^0_{ab}]_+$ と長距離付着 $C^{LRA}_{ab}=[\|y_a-y_b\|-(1+\delta_a)d^0_{ab}]_+$（式 (S16)）で伸びと把持領域からの離れを抑え、折り・ドレープは許す (p.16)。Table S2 の制御実験では初期辺グラフ上の最短経路で $d^0_{ab}$ を使う (p.16, p.17)。
- 連続的な材質制御: 5 つの制御量を $s\in[0,1]$ で同時に動かし、布様（$s=0$）から剛体様（$s=1$）へ連続的に移す。$\theta^i(s)=(s^3,\ s,\ 0.95(1-s),\ 0.02+0.03s,\ 0.02+0.08s)$（式 (S17)）。局所的に柔らかいゼリー設定はこの経路の外にある。$s$ はソルバの制御で、較正された剛性の意味は持たない。軌跡誘導の重み $w$ は別 (p.17)。再シミュレーション後は対象物体の軌跡だけを置き換え、同じシーン・ロボット・カメラで TGP がレンダし、共有生成器が再学習なしで動画を出す (p.17)。
- 視点補間 (S18): カメラ中心を線形補間 $c_t=(1-\alpha_t)c_0+\alpha_t c_\star$、回転を SO(3) の最短弧 $Q_t=Q_0\,\mathrm{Exp}[\alpha_t\mathrm{Log}(Q_0^\top Q_\star)]$、$\alpha_0=0$、$\alpha_T=1$ の単調係数。内部パラメータは固定、外部変換は $[Q_t^\top\,|\,-Q_t^\top c_t]$ (p.17)。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 3D 評価データ | DROID の保持テスト 1,200 系列（変形 500・関節 200・剛体 500）。学習・テストで収集シーンも相互作用行動も共有しない | (p.5, p.12) |
| 動画評価データ | DROID と BEHAVIOR-1K | (p.5, p.6) |
| RAOG 学習データ | DROID 15,000 系列（行動応答の教師付き）。SAM3 [2] の領域提案と CoWTracker [17] の点追跡を深度・校正・グリッパ接触と組み合わせ、応答物体と信頼できる静的点を 3D でラベル化（ロボットと不確実点は除外） | (p.6, p.11) |
| RAVA 学習データ | レンダ-RGB 動画対 3,000（DROID 2,700 ＋ BEHAVIOR-1K 300 ＝ 実録 DROID ターゲット 2,700・模擬 BEHAVIOR-1K ターゲット 300） | (p.6, p.12, Table S1) |
| データセット規模（背景） | DROID は同期マルチビュー RGB-D・校正・ロボット状態を約 76,000 デモ・564 実シーンで提供。BEHAVIOR-1K は OmniGibson 上の 50 インタラクティブシーンで 1,000 の日常活動を定義 | (p.11) |
| 予測ホライズン・動画 | $T=60$、解像度 480×832、15 fps。初期フレーム＋後続 60 フレーム（計 61 フレーム）。最初と最後は 4.00 s 離れ、再生は約 4.07 s | (p.6, p.11, Table S1) |
| 凍結するもの | PointWorld、動画バックボーン、VAE | (p.6, p.11) |
| RAOG 学習 | Focal loss（$\gamma=2$）＋タイプのクロスエントロピー、AdamW、学習率 $3\times10^{-4}$、1 エポック、バッチ 8 | (p.6, Table S1) |
| RAVA 学習 | FixAnything [31] が Wan2.1 [30] を適応したものを起点に LoRA のみ更新。BF16、[[wiki/concepts/flow-matching|flow-matching]] 目的、AdamW、学習率 $2\times10^{-5}$、2,400 ステップ（ウォームアップ 20）、LoRA rank 64・scale 64、勾配クリップ 1、weight decay 0 | (p.6, p.11, Table S1) |
| 計算資源 | GPU の種類・台数・学習時間の記載は確認できなかった | — |
| ベースライン（3D） | PointWorld [10]、＋Geom. correction（PGND 由来の幾何補正 [39]）、＋Rigid fitting（Kabsch 登録による大域剛体フィット [14]） | (p.6) |
| ベースライン（動画） | Wan2.1-I2V [30]、Ctrl-World [8]、Kinema4D [35]、TesserAct [40]、PointWorld+RAVA（補正なしの PointWorld 予測を同じ TGP・生成器に通し、3D 補正の効果を分離） | (p.6) |
| 人手評価 | 評価者 50 名が、テストから無作為抽出した 300 の独立シーンの匿名動画ペアを評価。観点は visual naturalness・temporal stability・contact plausibility・motion accuracy、5 段階（1=重大な欠陥、3=断続的に見える欠陥、5=目立つ欠陥なし）。解像度・再生速度・長さを揃え左右順をランダム化。シーン内で有効スコアを平均し、Holm 補正付きの対応のある t 検定 | (p.8, p.13) |

Table S1 の訓練・動画設定の転記 (p.12, Table S1):

| パラメータ | 設定 |
|---|---|
| **RAOG** |  |
| 学習データ | 15,000 DROID 系列 |
| 目的関数 | Focal loss ($\gamma=2$)、type cross-entropy |
| オプティマイザ / 学習率 | AdamW / $3\times10^{-4}$ |
| エポック / バッチサイズ | 1 / 8 |
| **RAVA** |  |
| 学習データ | 3,000 レンダ-RGB 対（2,700 DROID、300 BEHAVIOR-1K） |
| 目的関数 | Flow matching |
| オプティマイザ / 学習率 | AdamW / $2\times10^{-5}$ |
| 学習 / ウォームアップステップ | 2,400 / 20 |
| LoRA rank / scale | 64 / 64 |
| 精度 / 勾配クリップ | BF16 / 1 |
| Weight decay | 0 |
| 動画 | 61 フレーム、480×832、15 fps、$T=60$。凍結: PointWorld・動画バックボーン・VAE |

ラベル作成の補足 (p.11, p.12, p.13): RAOG の教師用に、RGB と軌跡窓を揃えられない系列は破棄する。SAM3 でロボットと候補物体を分割し CoWTracker で候補を追跡、把持閉鎖前後の相対運動で操作された物体を特定し、深度と校正でマスクを初期点群へ投影する (p.11, p.12)。点応答は Focal loss（正例は信頼できる応答物体点、負例は複数フレームで静止し続ける点）で教師付けし、ロボット点・曖昧点・有効な応答領域のない系列は除く。タイプ損失は SAM3 のカテゴリが剛体・変形・関節に確実に対応する群のみに適用し、曖昧な群は寄与しない。タイプ教師は運動の大きさと無関係にカテゴリ対応で決める。将来フレームはオフラインのラベル作成にのみ使う (p.12, p.13)。RAVA は初期 RGB-D シーンから、目標フレーム時刻・視点で参照 3D 軌跡を TGP でレンダし、各対で物体運動とロボット姿勢を揃える。初期 RGB フレームが外観参照、凍結 VAE が粗いレンダを時間条件として符号化し、対の RGB 動画に対する flow-matching 損失で LoRA を学習する (p.12)。

評価指標の定義 (p.12, p.13):
- 3D 位置誤差（pre-grasp・moving-point・post-grasp free-point・ablation の motion error）: それぞれの点集合・時間窓で 3D 位置距離を平均（mm）。参照が把持タイミング・移動点・接触点を固定するので、全手法が同じ点集合と時間窓で比べられる。post-grasp free-point は PGM の予測接触集合とは独立に参照で定義される (p.12)。
- Gripper-relative offset: 参照の閉鎖時にグリッパ中心から 4 cm 以内の物体点を使う。各時刻に予測点位置をグリッパ中心で相対化（ワールド軸は保持）し、閉鎖時の相対位置からのユークリッド変化を評価点・時刻で平均（mm）。評価集合は PGM の予測付着点と独立 (p.13)。
- 構造変形: Edge strain は各評価辺の $|L_t/L_0-1|$ の平均。Overstretch rate は伸長しきい値を超えた点対の割合（%）。各実験で点対・しきい値・時間窓は変種間で固定 (p.13)。
- 材質ソルバ指標（Table S2）: 布の edge strain は初期粒子間隔の 2.5 倍未満の 6 近傍辺の $|L_t/L_0-1|$ の平均。布とゼリーの overstretch は最後の評価フレームで $2L_0$ より長い辺の割合。Support-plane penetration は初期支持面より 1 cm を超えて下にある布粒子-時刻対の割合 (p.13)。
- RGB 動画の運動・幾何: 2D 軌跡誤差は CoTracker3 [15] が全手法で同じ初期物体ピクセルを追跡し、共に可視な点で算出（px）。幾何は SpatialTrackerV2 の VGGT4Track フロントエンド [33] で RGB から再構成し、メトリックマップを初期深度に合わせて固定（後の深度への位置合わせはしない）。物体点の Chamfer distance・重心変位誤差・背景ドリフト（mm）を算出、overstretch と strain は固定の辺集合で評価。背景マスクは手法・フレーム間で共有 (p.13)。
- 視覚品質: 条件づけフレームは除外。PSNR・SSIM・AlexNet LPIPS・物体領域 LPIPS は生成と参照のフレーム対。物体領域 LPIPS は全フレームから特徴を抽出し各層の距離マップを共有の参照マスクで重み付け、空マスクは除外し、系列内でフレーム平均してから有効系列で集約する。FVD は等長クリップの I3D 時空間特徴の分布を比較 (p.13)。
- ベースラインの詳細 (p.12): 幾何補正版は背景を固定し、物体タイプに応じて有界剛体フィットか PGND 由来の粒子-格子変位平滑化 [39] を適用、さらにロボット表面からのクリアランスを調整し補正後の終点を次の予測に使う。大域剛体フィットは各フレームで Kabsch 登録により初期物体点群から元の予測への 1 つの回転と並進を当てはめる。PointWorld+RAVA は元の PointWorld 軌跡を同じ TGP・生成器でレンダする。

### 主結果

太字は表中の 1 位、下線は 2 位（原本の表記どおり。(p.6, p.8, p.17) を画像で確認）。

**3D 相互作用（DROID, 実系列）**。D・A・R は変形・関節・剛体。オフセットと位置誤差は mm、過伸長率は %。

| Method | 把持相対オフセット D | A | R | Pre-grasp 誤差 D | A | R | Moving-point 誤差 D | A | R | Post-grasp free-point 誤差 D | A | R | Overstretching 率 D | A | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PointWorld [10] | <u>112.5</u> | <u>49.1</u> | <u>76.1</u> | 9.22 | 9.38 | 7.55 | 77.5 | 45.9 | 59.1 | 105 | 62 | 80 | 18.1 | 14.4 | 17.4 |
| +Geom. correction [39] | 139.2 | 65.2 | 87.4 | <u>7.34</u> | 8.92 | <u>6.29</u> | 74.9 | <u>41.1</u> | <u>56.0</u> | 101 | <u>55</u> | <u>76</u> | 18.3 | 15.2 | 18.5 |
| +Rigid fitting [14] | 129.5 | 57.9 | 83.1 | 8.18 | <u>7.69</u> | 6.75 | <u>72.8</u> | 42.4 | 56.7 | <u>98</u> | 57 | 77 | **0.0** | **0.0** | **0.0** |
| RehearsalWorld | **18.2** | **10.5** | **12.1** | **4.82** | **6.08** | **4.08** | **61.8** | **35.2** | **48.4** | **75.4** | **44.2** | **58.6** | <u>4.9</u> | <u>2.9</u> | <u>3.2</u> |

（p.6, Table 1。PDF 原本の画像と照合済み。）

- 把持相対オフセットの削減率は表の値から変形 83.8%・関節 78.6%・剛体 84.1%（再計算）で、本文の「約 79%〜84%」と一致する (p.6)。本文は offset が 112.5→18.2、49.1→10.5、76.1→12.1 mm へ下がること、post-grasp free-point 誤差が 75.4・44.2・58.6 mm で把持点以外にも効果が及ぶこと、過伸長率が PointWorld の 14.4%〜18.1% から 2.9%〜4.9% へ下がることを述べる (p.6)。
- 過伸長率で最小なのは「+Rigid fitting」の 0.0（全カテゴリ）で、RehearsalWorld は 2 位（4.9・2.9・3.2）。ただし剛体フィットは把持相対オフセットが PointWorld より悪化している（129.5・57.9・83.1 対 112.5・49.1・76.1）。「+Geom. correction」も同様に悪化（139.2・65.2・87.4）(p.6, Table 1。表の値の比較)。pre-grasp・moving-point・post-grasp free-point の 3 誤差は、全カテゴリで RehearsalWorld が最小 (p.6)。
- 本文の説明: 持続的な把持参照が接触点をグリッパに追従させ、物体レベルの構造制約が変形物体に剛体運動を強いずに過度な伸びを抑える (p.6)。Fig. 5(a) の点群比較は、把持付近の点の散らばりと過度な伸びが減り、物体とグリッパの空間関係が保たれることを示す。Fig. 6 は過伸長点対の割合のフレームごとの比較（図内の数値は読み取れない）(p.6, p.7)。

**動画予測（DROID と BEHAVIOR-1K、2 データセット集計）**。単位: 2D 軌跡誤差は px、CD・重心変位誤差・背景ドリフトは mm、overstretching は %、PSNR は dB。

| Method | 2D traj.↓ | CD↓ | Centroid disp.↓ | Overstretching↓ | Edge strain↓ | BG drift↓ | PSNR↑ | SSIM↑ | LPIPS↓ | FVD↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| Wan2.1-I2V [30] | 31.84 | 104.8 | 119.2 | 8.4 | 0.87 | 188.5 | 14.38 | 0.571 | 0.373 | 531 |
| Ctrl-World [8] | 12.15 | 70.4 | <u>41.0</u> | 7.6 | 0.64 | <u>10.1</u> | <u>22.12</u> | 0.748 | 0.308 | 309 |
| Kinema4D [35] | 12.02 | <u>65.8</u> | 57.6 | <u>3.9</u> | <u>0.59</u> | 10.2 | 19.31 | 0.793 | 0.245 | 260 |
| TesserAct [40] | 26.79 | 92.5 | 104.2 | 12.8 | 0.91 | 103.10 | 16.07 | 0.754 | 0.242 | 435 |
| PointWorld [10] + RAVA | <u>9.58</u> | 68.1 | 55.7 | 7.2 | 0.65 | 11.3 | 21.95 | <u>0.812</u> | <u>0.135</u> | <u>215</u> |
| RehearsalWorld | **8.12** | **61.2** | **38.0** | **2.8** | **0.50** | **8.2** | **23.92** | **0.865** | **0.093** | **149** |

（p.6, Table 2。画像と照合済み。）

- RehearsalWorld は 10 指標すべてで 1 位 (p.6)。PointWorld+RAVA（同一の TGP・生成器で 3D 補正だけ無し）との比較では、2D 軌跡誤差 9.58→8.12 px（15% 減、再計算 15.2%）、CD 68.1→61.2 mm、重心変位誤差 55.7→38.0 mm、再構成 3D の過伸長率 7.2%→2.8%（61% 減、再計算 61.1%）、edge strain 0.65→0.50、背景ドリフト 11.3→8.2 mm (p.6)。PSNR 21.95→23.92 dB、SSIM 0.812→0.865、LPIPS 0.135→0.093、FVD 215→149 (p.6)。
- Kinema4D に対しては PSNR が 4.61 dB 向上（23.92−19.31 で再計算一致）、FVD が約 43% 減（260→149、再計算 42.7%）(p.2)。
- 2 位の分布: Ctrl-World は PSNR 22.12・重心変位 41.0・背景ドリフト 10.1 で 2 位。Kinema4D は CD・overstretching・edge strain で 2 位、PointWorld+RAVA は 2D 軌跡・SSIM・LPIPS・FVD で 2 位 (p.6, 画像の下線)。Wan2.1-I2V は Overstretching と Edge strain を除く 8 指標（2D traj.・CD・Centroid disp.・BG drift・PSNR・SSIM・LPIPS・FVD）で最悪（背景ドリフト 188.5・PSNR 14.38・FVD 531・2D traj. 31.84 など）。Overstretching（12.8）と Edge strain（0.91）の最悪は TesserAct (p.6, Table 2)。

**人手評価（5 段階、高いほど良い。括弧は RehearsalWorld との対応のある比較の Holm 補正 p 値）**

| Method | Visual | Temporal | Contact | Motion |
|---|---|---|---|---|
| Ctrl-World [8] | 3.45 (< 0.001) | 3.51 (< 0.001) | 3.05 (< 0.001) | 3.12 (< 0.001) |
| Kinema4D [35] | **4.21** (0.364) | 4.05 (0.088) | 3.62 (< 0.001) | 3.54 (< 0.001) |
| PointWorld [10]+RAVA | 4.18 (0.512) | **4.12** (0.215) | 3.88 (< 0.01) | 3.79 (< 0.001) |
| RehearsalWorld | 4.15 | 4.09 | **4.22** | **4.18** |

（p.8, Table 3。画像と照合済み。太字は最高スコア。）

- 本文: Contact と Motion では RehearsalWorld が最高で、全ベースラインに有意に勝つ。Visual と Temporal は表の最高に近い、と記述している (p.8)。Visual は Kinema4D（4.21）、Temporal は PointWorld+RAVA（4.12）が RehearsalWorld（4.15・4.09）より高いが、p 値はいずれも有意でない（0.364・0.088・0.512・0.215）(p.8, Table 3)。人手評価の対象は Ctrl-World・Kinema4D・PointWorld+RAVA の 3 手法のみで、Wan2.1-I2V・TesserAct は含まれない (p.8, Table 3)。

### Ablation・分析

**動画予測の ablation (Table 4)**

| Configuration | PSNR↑ (dB) | LPIPS↓ | Object-region LPIPS↓ | 2D trajectory error (px)↓ |
|---|---|---|---|---|
| RehearsalWorld | **23.92** | **0.093** | **0.112** | **8.12** |
| w/o 3DIR | <u>21.95</u> | <u>0.135</u> | <u>0.158</u> | 9.58 |
| w/o alignment | 14.27 | 0.418 | 0.512 | <u>8.25</u> |
| w/o both | 13.80 | 0.450 | 0.495 | 15.10 |

（p.8, Table 4。画像と照合済み。）

- 3DIR を外すと 2D 軌跡誤差が 8.12→9.58 px に悪化（w/o 3DIR の PSNR・LPIPS・軌跡は PointWorld+RAVA の Table 2 の値と同一）。RAVA の微調整（alignment）を外すと軌跡誤差は 8.25 px とほぼ維持されるが、PSNR は 23.92→14.27 dB、物体領域 LPIPS は 0.112→0.512 に悪化する。両方を外すと軌跡誤差 15.10 px。著者の解釈は、3D リハーサルが主に運動精度を、RAVA の微調整が外観の忠実度を改善し、フルモデルは 4 指標すべてで首位 (p.8, p.17)。
- 「w/o both」は物体領域 LPIPS が 0.495 と「w/o alignment」(0.512) より小さく、この指標だけ順序が逆転している (p.8, Table 4。表の値の比較)。

**3DIR コンポーネントの ablation (Table 5)**

| Configuration | Gripper Offset (mm)↓ | Edge Strain↓ | Overstretch Rate (%)↓ | Motion Error (mm)↓ |
|---|---|---|---|---|
| RehearsalWorld | **13.6** | <u>0.52</u> | **3.7** | **48.4** |
| w/o RAOG | 35.2 | **0.45** | 12.5 | 55.1 |
| w/o PGM | 70.5 | 1.02 | 14.2 | 58.6 |
| *Constraints within CSR* |  |  |  |  |
| w/o structure | 28.6 | 1.54 | 25.8 | <u>52.3</u> |
| w/o interaction | 75.1 | 0.86 | 18.4 | 56.2 |
| w/o physical effects | <u>22.5</u> | 0.57 | <u>6.8</u> | 57.2 |
| w/o CSR constraints | 74.3 | 1.54 | 15.8 | 59.1 |
| w/o all | 79.2 | 1.71 | 16.6 | 60.8 |

（p.8, Table 5。画像と照合済み。）

- フルモデルは各 ablation 変種より gripper offset・overstretch・motion error が低い。ただし edge strain だけは w/o RAOG（0.45）がフルモデル（0.52）より小さい (p.8, Table 5)。補足の説明では、RAOG が「どの点が制約を共有するか」を決めるため、これを外すと平均 edge strain は 0.52→0.45 に下がるのに overstretch は 3.7%→12.5% に上がり、平均 strain が低くても閾値を超える辺が増える (p.17)。
- PGM を外すと gripper offset が 13.6→70.5 mm、interaction 制約を外すと 75.1 mm。構造制約を外すと overstretch が最大の 25.8%。物理効果制約を外すと motion error が 48.4→57.2 mm で、自由点に対する重力・支持・摩擦近似の複合的な寄与を反映する (p.17, p.18)。
- Table 5 のフルモデル行（gripper offset 13.6 mm・overstretch 3.7%・motion error 48.4 mm）は Table 1 の 3 カテゴリ別の値とは一致せず、評価集合の詳細は本文では明示されていない（motion error 48.4 は Table 1 の剛体 moving-point 誤差と同値だが、同一条件かは確認できなかった）(p.6, p.8)。

**材質制約と軌跡誘導の ablation (補足 Table S2)**

条件: 120 本の高精度な変形物体系列の厳選サブセットで、同じ粒子・予測軌跡・ロボット行動から開始。把持付着のある変種は同じ把持目標を使う。最初に注釈された把持の終了まで（終端フレームは除く）評価。ソルバは 1 フレーム 40 サブステップ・サブステップ当たり射影 3 回。Table S2 では誘導重み $w=0.003$ に固定し、把持・構造・支持の制約を順に外す。誘導の比較では物理制約を残して $w$ を動かす (p.17)。

| Setting | Cloth edge strain↓ | Cloth overstretch (%)↓ | Jelly overstretch (%)↓ | Support-plane penetration (%)↓ | Motion error (mm)↓ |
|---|---|---|---|---|---|
| Full solver ($w=0.003$) | 0.18 | <u>0.89</u> | <u>15.09</u> | 0.07 | <u>12.50</u> |
| w/o grasp attachment | **0.14** | 1.37 | 24.54 | **0.00** | 118.60 |
| w/o shape, stretch, and long-range constraints | 2.35 | 28.43 | 26.03 | <u>0.04</u> | 25.40 |
| w/o support-plane collision and friction | <u>0.18</u> | 0.93 | 15.25 | 0.67 | 15.20 |
| w/o trajectory guidance ($w=0$) | 0.23 | **0.29** | **5.86** | 0.07 | 192.40 |
| *Guidance weight sweep* |  |  |  |  |  |
| $w=0.03$ | 0.22 | 3.52 | 18.33 | 0.07 | 48.60 |
| $w=0.3$ | 0.44 | 9.06 | 25.73 | 0.42 | **10.20** |

（p.17, Table S2。表の見出しは「順位は丸め前の値による」。p.17 の画像（220 dpi）と pdftotext を突き合わせて転記。太字・下線は画像で再確認し、Full solver 行の下線は 0.89・15.09・12.50 の 3 セルのみ、0.18 の下線は「w/o support-plane collision and friction」行、0.04 の下線は「w/o shape, stretch, and long-range constraints」行。）

- 付着を外すと motion error が 12.5→118.6 mm、誘導を外す（$w=0$）と 192.4 mm。構造・支持制約は overstretch と貫通を抑える。構造制約なしで cloth overstretch は 0.89%→28.43%。支持の衝突・摩擦なしで貫通は 0.07%→0.67% (p.18)。最も強い誘導（$w=0.3$）では motion error が 10.2 mm に下がるが cloth overstretch は 9.06% に上がる。既定設定は軌跡追従と過度な変形抑制のバランスを取るもの、と述べられている (p.18)。
- 「w/o trajectory guidance」は overstretch（cloth 0.29%・jelly 5.86%）が最良だが motion error が最悪（192.4 mm）で、誘導のない自由なシミュレーションが参照から大きくずれることを示す (p.17, Table S2。表の値の読み取り)。「w/o grasp attachment」は貫通 0.00% で最良だが motion error は 118.6 mm (p.17, Table S2)。

**局所伸長の定量（Figure S3）**: 事前学習済み予測では辺の 31% が初期長の 1.2 倍を超え、95 パーセンタイルの伸長が 17.4 倍。RehearsalWorld では 1.2 倍超が 1%、95 パーセンタイルが 1.0 倍。バスケットの例、t=4.0 s の平均化された将来 (p.15, Fig. S3。直読で確認)。

**材質編集の定性結果と Figure 4・7 (p.5, p.8)**: 固定した観測・行動のもとで 3 つの対応点が材質ごとに異なる 3D 経路をたどり、t=60（4.07 s）の生成 RGB クロップも異なる (p.5, Fig. 4)。剛体・ジェリー・布の 3 設定が異なる 3D 軌跡と変形パターンを生み、視点編集は軌跡・接触列を変えずにカメラ経路だけ変える。どちらも TGP と動画生成器を再学習なしで再利用する (p.8)。Figure S4 は 4 材質（default・rigid・jelly・cloth）で、フレーム 58 の生成 RGB と、状態 0〜60 にわたる 8 個の固定表面点の X-Y・X-Z 平面軌跡を共通のメトリック軸でプロットする。プロット内の数値は判読不能 (p.16, Fig. S4)。Figure S7 は追加シーンの材質編集（Default・Rigid・Jelly・Cloth、メッシュ付き）と視点編集（View 1・2）の定性例 (p.18, Fig. S7)。Figure S8 は視点編集のみで、4 シーン（黒布・オレンジ布・縞タオル・白いコード）の各 2 カメラ経路をソースフレーム 15・30・60（0 始まり）で示す (p.18, Fig. S8)。

### 制約・限界・失敗ケース

- 著者が認める限界: 評価は主に把持相互作用に焦点を当て、材質編集は定性例で示すにとどまる。将来はより広い接触シナリオへ拡張する (p.8)。
- 関節物体の処理は点ベースの近似で、リンク・関節軸・角度制限は指定されない (p.14)。
- 材質編集のパラメータ $s$ や $\theta^i$ はソルバの制御量で、較正された剛性や材質定数の意味は持たない (p.17, p.16)。ジェリー設定は連続経路 $\theta^i(s)$ の外にある (p.17)。
- 剛体フィットの後に接触目標を再適用すると付着点が再度動くため、最終状態は両制約を近似的に満たすにとどまる (p.14)。
- 幾何補正・剛体フィットの比較変種は、把持相対オフセットを PointWorld より悪化させる（Table 1）(p.6)。
- RAOG のグルーピング閾値 $r_{pos}$・$r_{mot}$ と応答しきい値 $\tau_r$ の値は、本文・補足のいずれにも数値が示されていない（確認できなかった）(p.13, p.14)。
- 論文末尾の LLM 利用声明: ChatGPT が原稿作成・英訳・文章校正・文献整理・図表と LaTeX の準備を支援し、著者が確認・改訂して責任を負う (p.9)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Gripper-relative offset（変形） | 112.5→18.2 mm（約 84% 減） | PointWorld→RehearsalWorld、DROID 実系列 500 本 | (p.6, Table 1) |
| Gripper-relative offset（関節） | 49.1→10.5 mm（約 79% 減） | 同、200 本 | (p.6, Table 1) |
| Gripper-relative offset（剛体） | 76.1→12.1 mm（約 84% 減） | 同、500 本 | (p.6, Table 1) |
| Post-grasp free-point 誤差 | 75.4 / 44.2 / 58.6 mm（D/A/R） | RehearsalWorld（PointWorld は 105 / 62 / 80） | (p.6, Table 1) |
| Overstretching 率 | 4.9 / 2.9 / 3.2%（D/A/R） | RehearsalWorld（PointWorld は 18.1 / 14.4 / 17.4、+Rigid fitting は 0.0） | (p.6, Table 1) |
| PSNR | 23.92 dB | DROID＋BEHAVIOR-1K、Kinema4D は 19.31 | (p.6, Table 2) |
| FVD | 149 | 同、Kinema4D は 260、PointWorld+RAVA は 215 | (p.6, Table 2) |
| 2D 軌跡誤差 | 8.12 px | PointWorld+RAVA は 9.58（15% 減） | (p.6, Table 2) |
| Overstretching（動画の 3D 再構成） | 2.8% | PointWorld+RAVA は 7.2%（61% 減） | (p.6, Table 2) |
| 人手評価 Contact / Motion | 4.22 / 4.18 | 評価者 50 名・300 シーン、全ベースライン比で有意 | (p.8, Table 3) |
| w/o alignment の PSNR | 14.27 dB（フル 23.92） | RAVA の微調整なし | (p.8, Table 4) |
| w/o PGM の gripper offset | 70.5 mm（フル 13.6） | 3DIR の ablation | (p.8, Table 5) |
| w/o structure の overstretch | 25.8%（フル 3.7） | 同 | (p.8, Table 5) |
| 材質ソルバ: 付着なしの motion error | 118.60 mm（フル 12.50） | 120 本の変形系列、$w=0.003$ | (p.17, Table S2) |
| 局所伸長 | 1.2 倍超の辺 31%→1%、95 パーセンタイル 17.4 倍→1.0 倍 | バスケット例、t=4.0 s | (p.15, Fig. S3) |
| RAOG 学習データ | 15,000 DROID 系列 | 1 エポック・バッチ 8・学習率 $3\times10^{-4}$ | (p.6, Table S1) |
| RAVA 学習データ | 3,000 対（2,700 DROID・300 BEHAVIOR-1K） | LoRA rank 64・2,400 ステップ | (p.12, Table S1) |

## 未収録数値と理由

- 参考文献 [1]〜[41] のページ番号・年号・巻号・arXiv ID: 研究内容ではない書誌情報のため。
- 図中の数値（Fig. 1 の棒グラフ、Fig. 6 の過伸長率プロット、Fig. S4 の軌跡プロット軸目盛り）: OCR 対象外で、(p.16) の Fig. S4 は直読してもプロット内の値は判読不能。Fig. 1 の棒グラフは本文と Table 1 に同じ数値が載るため再掲しない。
- 数式（式 (1)〜(6)、(S1)〜(S18)）の添字・指数: 定義式の構造は手法節に言葉と式で再構成済み。定数（$\epsilon$・$d_{clear}$・$\rho$・$\mu$・$\eta$ など）と式 (S17) の係数はすべて本文に収録した。
- 本文中の参考文献番号 [19]・[34] と節番号 4.4: 書誌番号・見出し番号で研究内容の数値ではないため。
- Fig. S3 の色スケールの目盛り（1.0x・1.5x・2x・3x+）: 凡例の目盛りで主結果ではないため。
- 図キャプションの時刻・フレーム番号（t=60、4.07 s、フレーム 58、15・30・60 など）: 主要なものは本文に収録、残りは図の参照用の補助値のため。

## What it changes in the wiki

- 世界モデル（ロボット操作・動画世界モデル）の既存ページに、「物理応答を 3D で凍結事前分布＋物体レベル制約で整え、動画生成器は投影条件の描画に専念させる」分離型の設計例として追記候補。
- 動画生成の条件づけ（深度・点軌跡・レンダ投影による制御）の事例として Wan2.1 系の LoRA 微調整（rank 64・2,400 ステップ・3,000 対）が小規模データで成立する例を追記候補。
- 評価面では、動画の見た目指標（PSNR・SSIM・LPIPS・FVD）に加え、3D 再構成に基づく幾何診断（過伸長・edge strain・背景ドリフト）と把持相対オフセットを併用する評価設計が参考になる。
- 更新候補の具体は writer-notes を参照。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/flow-matching]]（RAVA の学習目的）
- [[wiki/concepts/world-model]]
- [[wiki/concepts/lora]]（RAVA は LoRA のみ更新）
- [[wiki/sources/evolve-in-panorama-render-in-view-panoramic-world-state-evolution-for-video-world-models]]（レンダ投影を条件にした動画世界モデルの関連論文）
- [[wiki/sources/most-of-the-way-there-turning-a-strong-video-prior-into-an-action-conditioned-world-model]]（動画事前分布を行動条件付き世界モデルへ転用する関連論文）
- [[wiki/entities/wan]]（動画生成器のバックボーン Wan2.1）

> Full text: [[raw/papers/Rehearse_in_3D_Render_in_2D_Physically_Consistent_and_Editable_Robot_World_Models]]
