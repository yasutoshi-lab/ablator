---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Improving_and_Expanding_Video_Editing_Capabilities_Without_Videos.pdf
sidecar: raw/papers/Improving_and_Expanding_Video_Editing_Capabilities_Without_Videos.md
tags: [paper, video-editing, image-to-video-transfer, on-policy-distillation, flow-matching, lora, benchmark]
confidence: high
---

# Improving and Expanding Video Editing Capabilities Without Videos

## Citation

- **タイトル**: Improving and Expanding Video Editing Capabilities Without Videos
- **著者**: Ji Xie, Yanhao Jia, Xiangpeng Yang, Martin Q. Ma, Sihan Xu, Erik Cambria, Louis-Philippe Morency（Carnegie Mellon University / Nanyang Technological University / University of Technology Sydney / University of Michigan）
- **発表**: 2026-11（arXiv プレプリント。venue 記載なし）
- **arXiv**: 2611.34941
- **URL**: https://arxiv.org/abs/2611.34941（プロジェクトページ: https://i2v-transfer.github.io 、p.1）
- **取得方式**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 で領域検出→領域ごと OCR、表は HTML 表）で全 24 ページを取得。要直読ページは 0 件で、直読による補正は無し。図（Figure 1〜6・S1〜S6）は画像のため OCR されておらず、図中の数値は無い（主結果はすべて表として本文にあるため、PDF 直読は不要だった）。OCR で崩れたのは付録 J の評価プロンプト（行の重複・順序入れ替わり）のみで、研究内容の数値には影響しない。

## Summary

画像編集モデルは多様な指示に従えるのに対し、動画編集モデルは「編集前後の動画ペア」を集めにくいため遅れている。本論文は Image-to-Video Transfer（I2VT）を提案する。事前学習済みの動画編集モデル（student）に、1 枚の画像を「1 フレームの動画」として編集させ、凍結した画像編集モデル（teacher, JoyAI-Image-Edit）が student 自身のデノイズ軌道の各ステップで目標 velocity を与える、オンポリシー蒸留である。アーキテクチャ変更なし・新しい動画なし・LoRA で 200 ステップ（Bernini-R-1.3B で 20 A100 GPU 時間、Bernini-R-14B と VideoCoF で 20〜25 B300 GPU 時間）の学習で済む(p.5)。基本編集（OpenVE-Bench の 5 カテゴリ総合）は Bernini-R-1.3B で 3.10→3.48、VideoCoF で 2.29→3.19、Bernini-R-14B で 3.33→3.68(p.5, Table 1)、新規 3 タスク（動作・表情・身体運動）は 1.66→2.99、1.17→3.33、2.25→3.27(p.5, Table 2)に上がる。新ベンチマーク OpenVE++（207 クリップ・4 カテゴリ）も提案し、全タスクで学習した I2VT-14B は OpenVE-Bench 3.58・OpenVE++ 3.34（Gemini 2.5 Pro 採点）で比較対象のオープンソース動画編集モデル中の最高を報告している(p.6, Table 3)。時間的品質（VBench）は同程度に保たれ(p.8, Table 8)、別ベンチマーク IVEBench でも総合スコアが上がる(p.8, Table 9)。

## Key claims

### 何が新しいか（核心）

- 「画像は 1 フレームの動画」という見方で、動画編集モデルを画像だけで強化・拡張する。動画編集と画像編集のモデルは同じ flow matching 目的関数・類似の DiT・多くは共通の VAE 潜在空間を使っている(p.2)ため、画像 teacher の velocity 予測を student の noisy latent にそのまま当てられる(p.3)。
- 教師あり蒸留（offline distillation）のように teacher が事前に出力した編集済み画像へノイズを足して学習するのではなく、student 自身のロールアウト上の状態に対して teacher が各ステップで目標 velocity を返す（オンポリシー）。offline は student 自身のロールアウト分布を乱す可能性がある、と論文は位置づける(p.3)。
- 新ベンチマーク OpenVE++ で、既存ベンチが薄い 4 種の編集（Action Change・Expression Change・Body Movement・Scene Relighting）を単一編集・カテゴリ別に評価できるようにした(p.4, p.20)。
- 既存の関連研究との差分(p.15): ViFeEdit・ImVideoEdit は text-to-video モデルに空間アテンションモジュールを足して新しい編集モデルを作り、事前にレンダリングした画像ペアで学習する。I2VT はアーキテクチャを変えず既存の動画編集モデルに LoRA を当て、編集済み target を要らない。EVE は 2 つのアダプタからの蒸留、BYG は外部 teacher なしのサイクル一貫性、MILD は動画全体のロールアウトに対して画像エキスパートがスライスを監督し VAE の違いを吸収するコネクタが必要、という違いがある。I2VT は単一画像のみをロールアウトし、VAE 共有のためコネクタ不要。

### 手法

**前提(p.3)**: 潜在拡散＋flow matching。ノイズ入り潜在は x_t = (1−t)·x_0 + t·ε（ε は標準正規、t∈[0,1]、x_1 = ε がノイズ端）で、モデルは velocity dx_t/dt = ε − x_0 を予測する。サンプリングでは速度場 v(x_t, t, c) が t=1 から t=0 へ潜在を動かす。凍結した画像 teacher φ と事前学習済み動画 student θ は、それぞれ φ(x_t, t, c_img)、θ(x_t, t, c_video) を予測する。学習例は、ソース画像 I_s（student は 1 フレーム動画として扱う）と、同じ編集を指す 2 種類の指示 c_img（単一画像向け）・c_video（動画向け。「throughout the video」のような時間要件を含み得る）から成る(p.3, p.4)。

**Offline distillation ベースライン(p.3)**: teacher が I_s に c_img を適用して編集画像 I_e を作る。student を (I_s, I_e) ペアで、両方を 1 フレーム動画として c_video を指示にして微調整する。I_e を潜在 x_0^e にエンコードし、ランダム時刻 t でノイズを足して x_t^e = (1−t)x_0^e + tε を作り、student が ε − x_0^e を予測するように 2 乗誤差で学習する（式 (1)）。teacher による編集生成の別ステージが必要になる。

**I2VT(p.3-4)**: 各学習例について student を x_{t_K} = ε（ε は標準正規）から始めて K ステップのロールアウトを行う。時刻は t_K = 1（ノイズ）から t_0 = 0（編集後画像）へ減少し、各ステップの更新は Euler 法で x_{t_{k-1}} = x_{t_k} + (t_{k-1} − t_k)·θ(x_{t_k}, t_k, c_video)（式 (2)、ロールアウト velocity）。各ステップ k で状態 x_{t_k} を teacher に与えて編集フレームの目標 velocity を得て、student の velocity をそれに合わせる。損失は L_I2VT = ‖θ(x_{t_k}, t_k, c_video) − sg(φ(x_{t_k}, t_k, c_img))‖²₂（式 (3)）で、sg はストップグラディエント。ロールアウト K ステップ・学習例・ノイズサンプルにわたって平均する。ロールアウト状態と teacher の target は定数として扱い、勾配は student の velocity にのみ流れる。

**Guidance(p.4)**: 分類器なしガイダンス（CFG）は θ^ω(x_t, t, c) = (1−ω)·θ(x_t, t, ∅) + ω·θ(x_t, t, c)（式 (4)、∅ は空または negative プロンプト）。I2VT ではロールアウト・student・teacher の velocity がそれぞれ独立のスケール ω_R・ω_S・ω_T を持つ。既定はすべて 1。student が弱いタスク（動作変更・身体運動）と VideoCoF では ω_T = 2 に上げる。

**推論(p.4)**: teacher は捨て、student が事前学習済みの編集モデルと同じサンプラー・設定でソース動画全体を編集する。学習は 1 フレームのみなのに、改善・拡張された編集能力が動画全体へ汎化する。

**Algorithm S1(p.16)**: ソースのみのデータから (I_s, c_img, c_video) をサンプル→I_s を 1 フレームのソースとしてエンコード→x_{t_K} ← ε、損失を 0 に初期化→k=K から 1 まで繰り返し: (a) v^R_k = θ^{ω_R}(x_{t_k}, t_k, c_video)（生成された全フレームに対して）、(b) v^S_k = θ^{ω_S}(…)（編集フレームに対して）、(c) v^T_k = φ^{ω_T}(x_{t_k}, t_k, c_image)（編集フレームに対して）、(d) 損失に (1/K)·‖v^S_k − sg(v^T_k)‖²₂ を加算、(e) x_{t_{k-1}} ← sg(x_{t_k} + (t_{k-1} − t_k)·v^R_k)→最後に student の LoRA を ∇_θ L_I2VT で更新、画像編集モデル φ は凍結。

**ソルバー・teacher の詳細(p.16)**: 学習時のロールアウトは K=10 の Euler 更新、正規化スケジュール 1 = t_K > … > t_0 = 0、ロールアウトの time shift は 5。推論時は各編集モデル公式のサンプラーと設定を使う（Table S1）。teacher は JoyAI-Image-Edit を凍結・無改変で使い、画像編集指示と student の編集フレーム潜在を受けて velocity を返す。CFG では teacher は空の指示、動画 student は事前学習時の negative prompt を使い、どちらもソース条件は保持する。ω_T > 1 のとき、teacher は JoyAI-Image-Edit のサンプラーと同様に、ガイダンス後の velocity をその条件付き velocity のノルムにリスケールする。

**2 種類の指示(p.17)**: 画像編集指示は単一画像として意味が通る編集を記述し、動画編集指示は時間的一貫性に言及してよい。動画指示を teacher に、画像指示を student に与えると、どちらかのモデルが学習時と異なる入力分布に置かれる。

**学習対象モデルの構造(p.16, p.18)**:
- Bernini-R: Wan アーキテクチャ（Wan VAE と UMT5 テキストエンコーダ）。Bernini-R-1.3B は Wan2.1-T2V-1.3B に準拠し、Bernini-R-14B は Wan2.2 14B の 2 エキスパート構成（高ノイズと低ノイズを別エキスパートが担当）。ソースとターゲットの潜在を 1 つのトークン列に置いて異なる RoPE を与え、指示はクロスアテンションで読み、ターゲットのトークンだけをデノイズする。推論は adaptive projected guidance（APG）でスケールはソース動画 1.25・画像 4.5・テキスト 4.0。
- VideoCoF: Wan2.1-T2V-14B に LoRA を当てたマスク不要の指示ベース編集。ソースフレーム・推論フレーム（reasoning frame）・編集フレームを時間軸に並べ、指示はクロスアテンション。推論フレームが編集領域を示し、先に「どこを編集するか」を予測してから編集フレームを生成する。RoPE が編集フレームをソースフレームと時間的に揃え、学習クリップより長い動画も編集できる。推論は FusionX 加速 LoRA を使った 4 ステップ。
- I2VT での VideoCoF: student は推論フレームと編集フレームを一緒に生成するが、損失が監督するのは編集フレームのみ。ロールアウトは全生成フレームを進める。
- LoRA は各 student の DiT の全線形層に付け、バックボーンは凍結（Figure S2）。ブロックの繰り返し回数は Bernini-R-1.3B が 30 回、Bernini-R-14B が 1 エキスパートあたり 40 回、VideoCoF が 40 回(p.18)。LoRA ランクは 128。

### 実験設定

| 項目 | Bernini-R-1.3B | Bernini-R-14B | VideoCoF | 出典 |
|---|---|---|---|---|
| ベース重み | Bernini-R-1.3B | Bernini-R-14B | Wan2.1-T2V-14B + LoRA | p.17, Table S1 |
| ベースの編集種別 | OpenVE の 7 カテゴリ | OpenVE の 7 カテゴリ | add, remove, swap, local style | p.17, Table S1 |
| LoRA rank/α | 128/64 | 128/64（エキスパートごと） | 128/64 | p.17, Table S1 |
| 学習率 | 2×10⁻⁵ | 5×10⁻⁵ | 5×10⁻⁵ | p.17, Table S1 |
| 実効バッチ | 24（joint: 48） | 24（joint: 48） | 24（joint: 48） | p.17, Table S1 |
| ロールアウトステップ K | 10 | 10 | 10 | p.17, Table S1 |
| ω_T | 1〜2（†） | 1〜2（†） | 2 | p.17, Table S1 |
| ω_R/ω_S | 1/1 | 1/1 | 1/1 | p.17, Table S1 |
| 損失 | velocity mse | velocity mse | velocity mse | p.17, Table S1 |
| 学習ステップ | 200 | 200 | 200 | p.17, Table S1 |
| 推論サンプラー | UniPC | UniPC | 4-step FusionX LoRA | p.17, Table S1 |
| 推論ステップ | 40 | 40 | 4 | p.17, Table S1 |
| フレーム数 | 81 | 81 | 33 | p.17, Table S1 |
| ガイダンス | APG | APG | なし | p.17, Table S1 |
| time shift | 5 | 5 | 5 | p.17, Table S1 |

† Bernini-R の両モデルは、動作・身体運動で ω_T = 2、OpenVE プール・表情・リライティングで ω_T = 1(p.17, Table S1)。

- teacher: JoyAI-Image-Edit（凍結）。teacher と student は 16 チャンネルの Wan 2.1 VAE 潜在を共有する(p.4)。共有 VAE を使う例として JoyAI-ImageEdit・Qwen-Image・Wan2.1・Wan2.2-14B が挙げられている(p.3)。
- 学習データ: I2VT-17K = OpenVE プール 6,026 枚 + OpenVE++ プール 11,201 枚 = 17,227 枚のソース画像(p.17, Table S2)。OpenVE-3M(p.4)の動画の先頭フレームを使う。
- 学習計算量: 各ベースを LoRA で 200 ステップ、各 I2VT 更新は 1 画像あたり K=10 ロールアウト、グローバルバッチ 24（両プール同時は 48）(p.4)。単一フレーム学習で視覚トークン数が減り時空間アテンションのコストが下がるため、Bernini-R-1.3B で 20 A100 GPU 時間、Bernini-R-14B と VideoCoF で 20〜25 B300 GPU 時間(p.5)。同時学習（joint）は Bernini-R-1.3B が 3 GPU で約 20 A100 GPU 時間、Bernini-R-14B と VideoCoF が 2 GPU で 20〜25 B300 GPU 時間(p.16)。
- Table 3 の I2VT-14B は、全ベンチマーク列で step 200 のチェックポイント 1 つを使い、推論は APG ガイダンス 4・time shift 5・seed 42(p.17)。
- 評価: Gemini 2.5 Pro（OpenVE-Bench と OpenVE++）と Gemini 3.8 Flash（OpenVE++）で、指示遵守・ソース一貫性・視覚品質を 1〜5 点で採点(p.5, p.20-21)。時間的一貫性・動きは VBench(p.5, Sec. 4.3)。Gemini 2.5 Pro は 2026-12-01 に API から退役予定のため、将来の比較用に Gemini 3.8 Flash も併記している(p.6)。
- ベースライン: Table 3 参照（Lucy-Edit・OpenVE-Edit・Kiwi-Edit・LoomVideo(RL)・ICVE・VACE・Ditto・VideoCoF・Bernini-R-14B・JoyAI-Video-Edit・VInO ほか）。

**学習データの構築(p.17-19, 付録 C)**:
- ソースフレーム: OpenVE-3M の各クリップの先頭フレーム（解像度は主に 1280×720）。分割アーカイブをストリーミングして各クリップの先頭フレームをメモリ上でデコードする。プール構築前に、先行プール・OpenVE-Bench・OpenVE++ で使われたクリップを除外リストに入れ、各クリップはプール内で最大 1 回だけ使うため、同じソースが 2 つの指示に現れない。ソースのみのデータで、1 行は「ソース 1 フレーム・teacher 向けの画像編集指示・student 向けの動画編集指示」。offline 蒸留と I2VT は同じソース行を使い、offline は加えて teacher の編集結果を使う。
- OpenVE++ プール（動作・表情・身体運動）は 4 段階: (1) 除外リスト外のクリップからフレームを抽出、(2) VLM（Qwen3.5-27B）が各フレームを 1 回記述（写っている人物・姿勢・視線・表情・見える腕など）、(3) 顔と上半身が見える 1 人が写り、その編集が既に起きておらず、編集に必要なもの（上げる腕など）が写っているフレームを適格とする、(4) 適格フレームが最も少ない編集から順に割り当ててプールをバランスさせる。方向は「フレーム内で左側の腕」のようにフレーム基準で書く（「左を向く」は誰の左か曖昧で、teacher が不整合に解決したため）。データは動作・表情の 15 種と身体運動の 5 種の編集をカバーし、「カメラの方を向く」は適格フレームが 3 枚しかなく除外した。
- リライティング（OpenVE++ プール 2,590 枚）: 窓の日光や色付き光などのシーン光を、前後を含む最大 10 方向から指定する。OpenVE++ の Scene Relighting にある 35 種の光のほとんどは学習にも現れる。多くのフレームでは、VLM がまずシーン（屋内外・窓や水や道の有無・現在の光）を分類し、シーンに合い画像を変える光だけを割り当てる（窓の日光は窓のある屋内のみ）。student の指示は末尾でシーン内容・動き・カメラの保持を求め、teacher の指示は動きに触れない。
- OpenVE プール: OpenVE-3M の学習分割から 7 カテゴリ 6,026 フレーム。学習分割がカバーする 6 カテゴリは各クリップの元の指示を student の動画編集指示として残す。学習分割に Creative Edit が無いため 1,326 行を OpenVE++ プールと同じパイプラインで作る（VLM が各フレームを記述し、それに合う創作的編集を提案し、teacher 用と student 用の指示を別々に書く）。
- offline 蒸留用の teacher 編集: ソース画像ごとに 1 つ、50 サンプリングステップ・ガイダンス 2 でレンダリング。ガイダンス 1・2・5 でレンダリングして比較して 2 に決めた（Figure S4）。ガイダンス 1 では顔をしかめる・頭を回すなどの編集が未完了になりうる。ガイダンス 5 では表情の誇張、指示にない物体の削除、背景変更でのカメラ移動といった過剰編集が起きる。teacher は入力を固定アスペクトのバケットにリサイズし収まらない部分を中央クロップするため、先にソースをそのバケットへクロップし、student もクロップ後ソースに対して学習して source と target の整列を保つ。

### 主結果

論文の図（Figure 1〜6）は画像で、結果はすべて下記の表にある。

#### Table 1: 基本編集（OpenVE-Bench、Gemini 2.5 Pro）— 蒸留後(p.5, Table 1)

| モデル | 設定 | Global Style | Local Change | Background Change | Local Remove | Local Add | Overall |
|---|---|---|---|---|---|---|---|
| Bernini-R-1.3B | Base | 3.27 | 4.01 | 2.94 | 2.88 | 2.41 | 3.10 |
| Bernini-R-1.3B | I2VT | 4.04(+0.77) | 4.21(+0.20) | 3.03(+0.09) | 3.50(+0.62) | 2.61(+0.20) | 3.48(+0.38) |
| VideoCoF | Base | 1.31 | 3.59 | 1.55 | 2.48 | 2.50 | 2.29 |
| VideoCoF | I2VT | 3.61(+2.30) | 3.89(+0.30) | 2.73(+1.18) | 3.19(+0.71) | 2.51(+0.01) | 3.19(+0.90) |
| Bernini-R-14B | Base | 4.16 | 4.30 | 3.16 | 2.66 | 2.35 | 3.33 |
| Bernini-R-14B | I2VT | 4.41(+0.25) | 4.55(+0.25) | 3.24(+0.08) | 3.45(+0.79) | 2.76(+0.41) | 3.68(+0.35) |

本文は、I2VT が 3 モデルすべての基本編集 Overall を 3.10→3.48、2.29→3.19、3.33→3.68 に上げるとしている(p.5)。カテゴリ間のばらつきは大きく、VideoCoF の Local Add はほぼ不変（2.50→2.51）である一方、Overall は Bernini-R-14B のベース値（3.33）に近づく(p.5)。

#### Table 2: 新規タスク（OpenVE++ の 3 カテゴリ、Gemini 2.5 Pro）— 蒸留後(p.5, Table 2)

| モデル | 設定 | Action Change | Expression Change | Body Movement | Overall |
|---|---|---|---|---|---|
| Bernini-R-1.3B | Base | 1.83 | 2.00 | 1.14 | 1.66 |
| Bernini-R-1.3B | I2VT | 3.21(+1.38) | 3.58(+1.58) | 2.18(+1.04) | 2.99(+1.33) |
| VideoCoF | Base | 1.21 | 1.26 | 1.04 | 1.17 |
| VideoCoF | I2VT | 3.36(+2.15) | 4.04(+2.78) | 2.60(+1.56) | 3.33(+2.16) |
| Bernini-R-14B | Base | 2.48 | 2.21 | 2.06 | 2.25 |
| Bernini-R-14B | I2VT | 3.38(+0.90) | 3.51(+1.30) | 2.91(+0.85) | 3.27(+1.02) |

単一画像での学習により、新規タスクの Overall は Bernini-R-1.3B が 1.66→2.99、Bernini-R-14B が 2.25→3.27、VideoCoF が 1.17→3.33 に上がり、VideoCoF は出発点が弱いのに微調整後の Bernini-R-14B と同程度に達する(p.5-6)。この表（3 カテゴリ分のみで学習）には Scene Relighting は含まれない。

#### Table 3: 既存編集モデルとの比較(p.6, Table 3)

全スコアはプロンプト拡張なし。OpenVE-Bench のベースライン値は、★ を付けた行（Bernini-R-1.3B、VideoCoF、Bernini-R-14B、JoyAI-Video-Edit：著者が各公式リポジトリの既定推論設定で評価）以外は先行研究から引用。OpenVE++ の評価はすべて自前で実行(p.6, p.21)。OpenVE++ 列は「Gemini 2.5 Pro / Gemini 3.8 Flash」。「-」は利用不可。I2VT-14B 等の Δ は各ベースとの差。

OpenVE-Bench（Gemini 2.5 Pro）:

| Model | Model size | Global Style | Local Change | Background Change | Local Remove | Local Add | Overall |
|---|---|---|---|---|---|---|---|
| Bernini-R-1.3B ★ | 1.3B | 3.27 | 4.01 | 2.94 | 2.88 | 2.41 | 3.10 |
| Lucy-Edit | 5B | 2.27 | 3.20 | 1.57 | 1.75 | 2.30 | 2.22 |
| OpenVE-Edit | 5B | 3.16 | 2.98 | 2.36 | 1.85 | 2.15 | 2.50 |
| Kiwi-Edit | 5B | 3.72 | 3.91 | 2.67 | 2.69 | 2.55 | 3.11 |
| LoomVideo(RL) | 5B | 3.85 | 3.41 | 2.37 | 3.12 | 2.19 | 2.99 |
| ICVE | 13B | 2.22 | 2.57 | 1.62 | 2.51 | 1.97 | 2.18 |
| VACE | 14B | 1.49 | 2.07 | 1.55 | 1.46 | 1.26 | 1.57 |
| Ditto | 14B | 4.01 | 2.03 | 1.68 | 1.53 | 1.41 | 2.13 |
| VideoCoF ★ | 14B | 1.31 | 3.59 | 1.55 | 2.48 | 2.50 | 2.29 |
| Bernini-R-14B ★ | 14B | 4.16 | 4.30 | 3.16 | 2.66 | 2.35 | 3.33 |
| JoyAI-Video-Edit ★ | 16B | 3.89 | 4.37 | 2.86 | 2.72 | 2.55 | 3.28 |
| VInO | 17B | 4.34 | 3.73 | 2.54 | 3.22 | 2.77 | 3.32 |
| I2VT-1.3B | 1.3B | 3.93 | 4.01 | 3.12 | 3.45 | 2.59 | 3.42 |
| Δ vs. Base | | +0.66 | 0.00 | +0.18 | +0.57 | +0.18 | +0.32 |
| I2VT-14B | 14B | 4.45 | 4.62 | 3.27 | 3.14 | 2.44 | 3.58 |
| Δ vs. Base | | +0.29 | +0.32 | +0.11 | +0.48 | +0.09 | +0.25 |
| I2VT-CoF | 14B | 3.51 | 3.81 | 2.81 | 2.96 | 2.54 | 3.13 |
| Δ vs. Base | | +2.20 | +0.22 | +1.26 | +0.48 | +0.04 | +0.84 |

OpenVE++（Gemini 2.5 Pro / Gemini 3.8 Flash）:

| Model | Action Change | Expression Change | Body Movement | Scene Relighting | Overall |
|---|---|---|---|---|---|
| Bernini-R-1.3B ★ | 1.83/1.43 | 2.00/1.50 | 1.14/1.10 | 2.43/2.11 | 1.85/1.54 |
| Lucy-Edit | 1.96/1.34 | 2.25/1.51 | 1.08/1.04 | 2.53/2.07 | 1.95/1.49 |
| OpenVE-Edit | - | - | - | - | - |
| Kiwi-Edit | 2.34/1.11 | 2.65/1.97 | 1.22/1.00 | 2.78/2.43 | 2.25/1.63 |
| LoomVideo(RL) | 2.35/1.26 | 2.80/1.40 | 1.37/1.30 | 3.31/3.10 | 2.46/1.77 |
| ICVE | 1.10/1.24 | 1.18/1.56 | 1.01/1.07 | 1.69/1.98 | 1.24/1.46 |
| VACE | 1.75/1.10 | 1.94/1.36 | 1.06/1.00 | 2.27/2.77 | 1.76/1.56 |
| Ditto | 1.75/1.68 | 2.14/2.79 | 1.05/1.00 | 2.25/3.03 | 1.80/2.13 |
| VideoCoF ★ | 1.21/1.11 | 1.26/1.12 | 1.04/1.00 | 1.27/1.41 | 1.20/1.16 |
| Bernini-R-14B ★ | 2.48/2.57 | 2.21/1.31 | 2.06/2.47 | 3.02/2.84 | 2.44/2.30 |
| JoyAI-Video-Edit ★ | 2.74/2.51 | 3.02/2.21 | 2.50/2.52 | 3.79/3.76 | 3.01/2.75 |
| VInO | 3.20/3.29 | 3.40/3.94 | 2.21/2.45 | 2.50/3.55 | 2.83/3.31 |
| I2VT-1.3B | 3.47/3.35 | 3.47/3.67 | 2.32/2.90 | 3.21/3.65 | 3.12/3.39 |
| Δ vs. Base | +1.64/+1.92 | +1.47/+2.17 | +1.18/+1.80 | +0.78/+1.54 | +1.27/+1.85 |
| I2VT-14B | 3.45/3.86 | 3.41/3.82 | 3.02/3.67 | 3.47/3.73 | 3.34/3.77 |
| Δ vs. Base | +0.97/+1.29 | +1.20/+2.51 | +0.96/+1.20 | +0.45/+0.89 | +0.90/+1.47 |
| I2VT-CoF | 3.11/4.07 | 3.93/4.53 | 2.36/3.14 | 3.84/4.27 | 3.31/4.01 |
| Δ vs. Base | +1.90/+2.96 | +2.67/+3.41 | +1.32/+2.14 | +2.57/+2.86 | +2.11/+2.85 |

本文の主張(p.6): 比較対象のオープンソース動画編集モデルの中で最先端。I2VT-14B は Gemini 2.5 Pro で OpenVE-Bench 3.58・OpenVE++ 3.34、I2VT-CoF は Gemini 3.8 Flash で OpenVE++ 4.01。OpenVE-Edit は重みが公開されておらず OpenVE++ の結果が無い(p.21)。Gemini 2.5 Pro では、全タスクを同時に学習した（joint）モデルは、基本編集と新規 3 タスクを別々に学習したモデル（Table 1・2）と近いスコアになる(p.6-7)。本表の Overall は、OpenVE-Bench 側が 5 カテゴリ平均、OpenVE++ 側が 4 カテゴリ平均(p.20-21)。

注: ここでの I2VT-14B・I2VT-CoF・I2VT-1.3B は I2VT-17K の両プール（OpenVE プールと OpenVE++ プール）で同時に学習したもの(p.6)。したがって Table 1・2 の別学習の値（例: Bernini-R-14B の基本編集 3.68）と値が異なる（joint は 3.58）。

#### Table S3: OpenVE-Bench の追加 2 カテゴリを含む 7 カテゴリ結果(p.18, Table S3)

| モデル | Creative Edit | Subtitle Edit | 7-category Overall |
|---|---|---|---|
| Bernini-R-1.3B | 3.52 | 3.05 | 3.15 |
| I2VT-1.3B | 3.59(+0.07) | 3.05(±0.00) | 3.39(+0.24) |
| Bernini-R-14B | 3.58 | 3.13 | 3.34 |
| I2VT-14B | 3.61(+0.03) | 3.17(+0.04) | 3.53(+0.19) |
| VideoCoF | 2.32 | 2.67 | 2.35 |
| I2VT-CoF | 3.06(+0.74) | 3.02(+0.35) | 3.10(+0.75) |

7 カテゴリ（Table 3 の 5 カテゴリ + Creative Edit + Subtitle Edit）の平均で、3 モデルすべてが向上し、VideoCoF は追加 2 カテゴリの両方で向上する(p.18)。

#### Table S8: OpenVE++ の Gemini 3.8 Flash スコア(p.22, Table S8)

| Model | Action Change | Expression Change | Body Movement | Scene Relighting | Overall |
|---|---|---|---|---|---|
| Bernini-R-1.3B | 1.43 | 1.50 | 1.10 | 2.11 | 1.54 |
| Lucy-Edit | 1.34 | 1.51 | 1.04 | 2.07 | 1.49 |
| Kiwi-Edit | 1.11 | 1.97 | 1.00 | 2.43 | 1.63 |
| LoomVideo(RL) | 1.26 | 1.40 | 1.30 | 3.10 | 1.77 |
| ICVE | 1.24 | 1.56 | 1.07 | 1.98 | 1.46 |
| VACE | 1.10 | 1.36 | 1.00 | 2.77 | 1.56 |
| Ditto | 1.68 | 2.79 | 1.00 | 3.03 | 2.13 |
| VideoCoF | 1.11 | 1.12 | 1.00 | 1.41 | 1.16 |
| Bernini-R-14B | 2.57 | 1.31 | 2.47 | 2.84 | 2.30 |
| JoyAI-Video-Edit | 2.51 | 2.21 | 2.52 | 3.76 | 2.75 |
| VInO | 3.29 | 3.94 | 2.45 | 3.55 | 3.31 |
| I2VT-1.3B | 3.35 | 3.67 | 2.90 | 3.65 | 3.39 |
| I2VT-14B | 3.86 | 3.82 | 3.67 | 3.73 | 3.77 |
| I2VT-CoF | 4.07 | 4.53 | 3.14 | 4.27 | 4.01 |

本文の記述(p.21): 2 つの judge は OpenVE++ の Overall ランキングが近い。Gemini 3.8 Flash では I2VT-CoF・I2VT-14B・I2VT-1.3B が上位 3 位（4.01・3.77・3.39）で、それぞれ 4 タスクすべてでベースを上回る。両 judge のスコアがある 14 モデルの Spearman の ρ は 0.91。

#### Table 9: IVEBench（短尺サブセット）での分布外汎化(p.8, Table 9)

スコアは ×100。

| モデル | Overall | Instruction Compliance | Video Quality | Fidelity | Temporal Flickering | Motion Smoothness |
|---|---|---|---|---|---|---|
| VideoCoF | 52.9 | 25.5 | 71.4 | 61.6 | 96.8 | 97.9 |
| +I2VT | 68.2 | 40.5 | 80.6 | 83.5 | 96.4 | 98.1 |
| Bernini-R-1.3B | 67.4 | 42.8 | 79.3 | 80.2 | 97.7 | 98.9 |
| +I2VT | 68.9 | 50.5 | 79.1 | 77.1 | 97.8 | 98.9 |
| Bernini-R-14B | 71.0 | 53.7 | 78.7 | 80.3 | 97.8 | 98.9 |
| +I2VT | 71.5 | 56.0 | 78.4 | 80.3 | 97.7 | 98.8 |

本文(p.8): 3 モデルすべてで Overall と指示遵守が上がり、時間的品質はベースと同等。VideoCoF の改善が大きい一方、Bernini-R-1.3B は Fidelity が 80.2→77.1 に下がり、Overall（指示遵守・品質・Fidelity の平均）での指示遵守の改善を一部相殺する。脚注(p.8): Fidelity はソースとの類似度で、IVEBench の著者は編集が不完全だと Fidelity が高くなりうると注記している。

#### Table S4: IVEBench 短尺サブセットのリーダーボード(p.19, Table S4)

スコアは ×100。無印の行は公式リーダーボード、† は AVE の論文、★ と自モデルは著者が評価。

| Method | Overall | Video Quality | Instruction Compliance | Fidelity |
|---|---|---|---|---|
| I2VT-14B | 71.5 | 78.4 | 56.0 | 80.3 |
| Bernini-R-14B ★ | 71.0 | 78.7 | 53.7 | 80.3 |
| AVE † [84] | 70.6 | 82.1 | 49.7 | 80.0 |
| I2VT-1.3B | 68.9 | 79.1 | 50.5 | 77.1 |
| I2VT-CoF | 68.2 | 80.6 | 40.5 | 83.5 |
| Bernini-R-1.3B ★ | 67.4 | 79.3 | 42.8 | 80.2 |
| Ditto [2] | 66.7 | 78.1 | 49.1 | 73.0 |
| InsV2V [13] | 66.7 | 79.6 | 38.6 | 81.9 |
| Lucy-Edit-Dev [16] | 63.5 | 82.1 | 33.9 | 74.6 |
| VACE [33] | 62.6 | 79.8 | 25.4 | 82.6 |
| ICVE [48] | 60.3 | 71.3 | 45.4 | 64.4 |
| Omni-Video [78] | 58.7 | 78.2 | 43.6 | 54.1 |
| AnyV2V [40] | 57.7 | 72.7 | 41.7 | 58.6 |
| VideoCoF ★ [100] | 52.9 | 71.4 | 25.5 | 61.6 |
| StableV2V | 50.9 | 69.2 | 42.7 | 40.8 |

本文(p.18): 短尺サブセットで I2VT-14B は、公式リーダーボードと AVE のエディタの中で Overall と指示遵守が 1 位。Overall は動画品質・指示遵守・Fidelity の平均なので、指示遵守の弱いエディタでも上位に近いスコアが出うる。例として Ditto は IVEBench で 66.7（I2VT-1.3B の 68.9 に近い）だが、OpenVE-Bench では 2.13 に対し I2VT は 3.42（Table 3）。IVEBench の動画品質は 4 つの時間的一貫性指標と 1 つの単フレーム美的スコアから計算される。

### Ablation・分析

#### Offline distillation と I2VT の比較(p.6, Table 4)

Bernini-R-1.3B を基本編集と新規タスクで別々に 200 更新学習。表記 24×1・24×10・240×1 は「1 更新あたりの画像数 × 画像ごとの状態数」。既定の offline は画像ごとに独立なノイズ状態を 10 個サンプルし、I2VT の 10 ロールアウトステップに対応させる。どちらも 1 更新あたり 24 画像・240 の監督状態を使う(p.6)。

| 指標 | Base | Offline 24×1 | Offline 24×10 | Offline 240×1 | I2VT 24×10 |
|---|---|---|---|---|---|
| **OpenVE-Bench: 基本編集** | | | | | |
| Global Style | 3.27 | 3.80(+0.53) | 3.97(+0.70) | 3.78(+0.51) | 4.04(+0.77) |
| Local Change | 4.01 | 3.94(-0.07) | 4.02(+0.01) | 3.57(-0.44) | 4.21(+0.20) |
| Background Change | 2.94 | 2.88(-0.06) | 2.70(-0.24) | 2.75(-0.19) | 3.03(+0.09) |
| Local Remove | 2.88 | 2.94(+0.06) | 2.79(-0.09) | 2.98(+0.10) | 3.50(+0.62) |
| Local Add | 2.41 | 2.33(-0.08) | 2.50(+0.09) | 2.33(-0.08) | 2.61(+0.20) |
| Overall | 3.10 | 3.18(+0.08) | 3.19(+0.09) | 3.08(-0.02) | 3.48(+0.38) |
| **OpenVE++: 新規タスク** | | | | | |
| Action Change | 1.83 | 3.26(+1.43) | 3.24(+1.41) | 3.13(+1.30) | 3.21(+1.38) |
| Expression Change | 2.00 | 3.08(+1.08) | 3.10(+1.10) | 3.07(+1.07) | 3.58(+1.58) |
| Body Movement | 1.14 | 1.87(+0.73) | 1.88(+0.74) | 2.20(+1.06) | 2.18(+1.04) |
| Overall | 1.66 | 2.73(+1.07) | 2.74(+1.08) | 2.80(+1.14) | 2.99(+1.33) |

- offline は新規タスクを学習できるが、基本編集では trade-off が出る。3 構成とも Global Style が上がる一方、Background Change は下がる(p.6)。
- 一部の offline 構成は動作変更・身体運動で I2VT をわずかに上回る（動作変更は offline が 3.26/3.24/3.13 に対し I2VT 3.21、身体運動は 240×1 が 2.20 に対し I2VT 2.18）が、I2VT は両プールで最高の Overall（基本 3.48・新規 2.99）を取る(p.6)。Figure 5 は身体運動の差を示し、offline モデルは女性を座らせたままだが I2VT は要求された立ち姿を生成する(p.6)。

#### ガイダンススケール（Bernini-R-1.3B、OpenVE プール、p.7, Table 5）

既定 ω_R = ω_S = ω_T = 1 から 1 つずつ変える。

| 設定 | Global Style | Local Change | Background Change | Local Remove | Local Add | Overall |
|---|---|---|---|---|---|---|
| Base | 3.27 | 4.01 | 2.94 | 2.88 | 2.41 | 3.10 |
| Default | 4.04(+0.77) | 4.21(+0.20) | 3.03(+0.09) | 3.50(+0.62) | 2.61(+0.20) | 3.48(+0.38) |
| ω_R=5 | 3.83(+0.56) | 4.21(+0.20) | 3.02(+0.08) | 3.16(+0.28) | 2.55(+0.14) | 3.35(+0.25) |
| ω_S=2 | 3.54(+0.27) | 4.18(+0.17) | 2.46(-0.48) | 2.88(±0.00) | 2.81(+0.40) | 3.17(+0.07) |
| ω_S=5 | 2.04(-1.23) | 2.79(-1.22) | 1.42(-1.52) | 1.60(-1.28) | 1.57(-0.84) | 1.88(-1.22) |
| ω_T=2 | 3.84(+0.57) | 4.06(+0.05) | 2.82(-0.12) | 3.19(+0.31) | 2.39(-0.02) | 3.26(+0.16) |
| ω_T=5 | 3.70(+0.43) | 3.98(-0.03) | 2.64(-0.30) | 3.24(+0.36) | 2.47(+0.06) | 3.20(+0.10) |

- 基本編集ではロールアウトのガイダンスはあまり効かない（ω_R=5 で 3.35、既定 3.48 に近い）。student のガイダンスは 1 が最良で、ω_S=2 で 3.17、ω_S=5 で 1.88 まで落ち Base（3.10）を下回る(p.7)。
- teacher のガイダンスを強めると難しいタスクに効く。基本編集では ω_T=2・5 のスコアが 3.26・3.20 で既定より低いが、新規タスクでは選択的ポリシーで Overall が 2.86 から 2.99 に上がる(p.7)。

#### 選択的 teacher ガイダンス（新規タスク、p.7, Table 6）

★: 動作・身体運動で ω_T=2、表情で ω_T=1。

| 設定 | Action Change | Expression Change | Body Movement | Overall | OpenVE-Bench |
|---|---|---|---|---|---|
| Base | 1.83 | 2.00 | 1.14 | 1.66 | 3.10 |
| ω_T=1 | 3.01(+1.18) | 3.57(+1.57) | 1.99(+0.85) | 2.86(+1.20) | 3.12(+0.02) |
| ω_T=2★ | 3.21(+1.38) | 3.58(+1.58) | 2.18(+1.04) | 2.99(+1.33) | 3.13(+0.03) |

どちらのポリシーも OpenVE-Bench のスコアを Base（3.10）に保つ（3.12 と 3.13）(p.7)。

#### マッチング損失（Bernini-R-1.3B、OpenVE プール、ω=1 の 3 つ、p.8, Table 7）

velocity (v) と予測クリーン潜在 (x) を目標にし、平均 2 乗誤差 (mse) またはコサイン距離 (cos) で比較。

| Loss | Global Style | Local Change | Background Change | Local Remove | Local Add | Overall |
|---|---|---|---|---|---|---|
| Base | 3.27 | 4.01 | 2.94 | 2.88 | 2.41 | 3.10 |
| v mse | 4.04(+0.77) | 4.21(+0.20) | 3.03(+0.09) | 3.50(+0.62) | 2.61(+0.20) | 3.48(+0.38) |
| v cos | 3.89(+0.62) | 4.13(+0.12) | 2.93(-0.01) | 3.32(+0.44) | 2.65(+0.24) | 3.38(+0.28) |
| x mse | 3.86(+0.59) | 4.16(+0.15) | 3.03(+0.09) | 3.47(+0.59) | 2.44(+0.03) | 3.39(+0.29) |
| x cos | 3.79(+0.52) | 4.11(+0.10) | 3.01(+0.07) | 3.30(+0.42) | 2.63(+0.22) | 3.37(+0.27) |

velocity mse が 3.48、他の 3 損失は 3.37〜3.39。どの損失でも Base（3.10）を上回る(p.8)。損失の定義(p.20, 式 S1・S2): 同じ状態 x_{t_k} で student と teacher のクリーン潜在予測は x̂⁰,k = x_{t_k} − t_k·v_k（S1）。mse は (1/(NC))·Σ_j‖a_j − b_j‖²₂、cos は (1/N)·Σ_j(1 − ⟨a_j,b_j⟩/(‖a_j‖‖b_j‖))（S2）。N は潜在位置数、C はチャンネル数。両予測が同じ状態を共有するため、クリーン潜在の差は velocity の差の −t_k 倍になり、損失空間の変更は実質的に損失の重み付けを変える。クリーン潜在の mse は velocity mse をステップ k で重み t_k² で再重み付けしたものと等価で、v と x の比較は目標量とロールアウトステップ間の重みの両方を変える(p.20)。

#### ロールアウトスケジュール（Bernini-R-1.3B、OpenVE プール、p.19, Table S5）

既定 K=10・time shift 5 から 1 つずつ変える。

| 設定 | Global Style | Local Change | Background Change | Local Remove | Local Add | Overall |
|---|---|---|---|---|---|---|
| Base | 3.27 | 4.01 | 2.94 | 2.88 | 2.41 | 3.10 |
| Default | 4.04(+0.77) | 4.21(+0.20) | 3.03(+0.09) | 3.50(+0.62) | 2.61(+0.20) | 3.48(+0.38) |
| K=8 | 3.91(+0.64) | 4.13(+0.12) | 2.98(+0.04) | 3.09(+0.21) | 2.52(+0.11) | 3.33(+0.23) |
| K=5 | 4.01(+0.74) | 4.01(±0.00) | 3.01(+0.07) | 3.39(+0.51) | 2.50(+0.09) | 3.39(+0.29) |
| Shift3 | 4.03(+0.76) | 4.33(+0.32) | 3.19(+0.25) | 3.48(+0.60) | 2.70(+0.29) | 3.54(+0.44) |
| Shift1 | 3.84(+0.57) | 4.16(+0.15) | 2.81(-0.13) | 3.42(+0.54) | 2.57(+0.16) | 3.36(+0.26) |

短いロールアウトはスコアを下げる（8・5 ステップで Overall が 3.48 から 3.33・3.39）。time shift 3 は既定の 5 をわずかに上回り（3.54）、shift 1 は 3.36(p.19)。表のキャプションも同趣旨。

#### 動画品質・時間的品質（VBench、OpenVE++ の編集動画、p.8, Table 8）

| 指標 | Bernini-R-1.3B Base | Bernini-R-1.3B I2VT | Bernini-R-14B Base | Bernini-R-14B I2VT | VideoCoF Base | VideoCoF I2VT |
|---|---|---|---|---|---|---|
| Subject cons.↑ | 0.9666 | 0.9644 | 0.9603 | 0.9605 | 0.9579 | 0.9707 |
| Background cons.↑ | 0.9651 | 0.9625 | 0.9595 | 0.9587 | 0.9563 | 0.9646 |
| Flickering↑ | 0.9791 | 0.9793 | 0.9788 | 0.9767 | 0.9826 | 0.9800 |
| Motion smooth.↑ | 0.9889 | 0.9894 | 0.9890 | 0.9887 | 0.9901 | 0.9904 |
| Dynamic degree | 0.589 | 0.623 | 0.681 | 0.667 | 0.449 | 0.551 |
| Aesthetic↑ | 0.573 | 0.570 | 0.576 | 0.578 | 0.523 | 0.562 |
| Imaging↑ | 0.725 | 0.723 | 0.722 | 0.724 | 0.616 | 0.740 |

本文(p.8): Bernini-R シリーズは時間的・視覚スコアが小幅に上下する。VideoCoF は被写体・背景の一貫性と美的・画質が向上し、flickering がわずかに低下する。Dynamic degree は動きの大きさを測る指標（表では ↑ が付いていない）。編集性能の向上が、概ね同程度の時間的品質を伴う（Table 8）。評価対象は Sec. 4.1 の I2VT-1.3B・I2VT-14B・I2VT-CoF と各ベース編集モデルの比較。

#### ユーザースタディ（OpenVE++、p.20-21, 付録 H, Table S7）

OpenVE++ の 4 タスクグループごとに 4 クリップを選び、Table 3 から 2 組（Bernini-R-1.3B 対 I2VT-1.3B、Bernini-R-14B 対 I2VT-14B）を比較。参加者 20 人がそれぞれ 16 組（編集組ごとにタスクグループあたり 2 クリップ）を判定し、各組で「総合的にどちらの編集が良いか」または「引き分け」を選ぶ（基準別の評価なし）。参加者は著者の知人のボランティアで、記録するのは選択のみ（氏名・連絡先などの個人情報なし）。IRB 等の審査はなく、書面の同意書もない。各セルは 40 判定（All 行は 160 判定）に占める、I2VT の勝ち・引き分け・負けの割合（%）。

| タスクグループ | 1.3B Win↑ | 1.3B Tie | 1.3B Loss↓ | 14B Win↑ | 14B Tie | 14B Loss↓ |
|---|---|---|---|---|---|---|
| Action Change | 72.5 | 20.0 | 7.5 | 50.0 | 30.0 | 20.0 |
| Expression Change | 60.0 | 27.5 | 12.5 | 62.5 | 22.5 | 15.0 |
| Body Movement | 62.5 | 37.5 | 0.0 | 35.0 | 50.0 | 15.0 |
| Scene Relighting | 77.5 | 15.0 | 7.5 | 55.0 | 35.0 | 10.0 |
| All | 68.1 | 25.0 | 6.9 | 50.6 | 34.4 | 15.0 |

I2VT は両サイズ・全タスクグループで base より好まれる。I2VT-1.3B は 160 判定の 68.1% で勝ち 6.9% で負ける。より強い Bernini-R-14B に対して I2VT-14B は 50.6% で勝ち 15.0% で負け、引き分けが増え、身体運動で最も多い（50.0%）。この方向は Table 3 の Gemini 2.5 Pro スコアと一致する(p.20)。

### 制約・限界・失敗ケース

- 論文は独立した「Limitations」節を置いていない（結論は p.9 にあり、限界への言及は無い）。以下は本文・付録から読み取れる範囲の制約。
- teacher の能力が上限になる。student の改善は、teacher（JoyAI-Image-Edit）が単一画像でできる編集に依存する。teacher は画像のみなので、動きの時間的側面は事前学習済み動画編集モデルに頼る(p.16)。
- 一部カテゴリでは効果が小さい。VideoCoF の Local Add は 2.50→2.51 でほぼ不変(p.5, Table 1)。Bernini-R-14B の Local Add は Overall 3.68 の中でも 2.76 と低い(p.5, Table 1)。OpenVE-Bench の Local Add は Table 3 でも最高が 2.77（VInO）で、全モデルで他カテゴリより低い傾向(p.6, Table 3)。
- student のガイダンスを上げすぎると壊れる。ω_S=5 では Overall 1.88 で Base（3.10）を下回る(p.7, Table 5)。teacher ガイダンスは基本編集で上げると低下し、タスクごとに設定を変える必要がある（動作・身体運動で ω_T=2、VideoCoF は全体で ω_T=2）(p.4, p.7)。
- offline 蒸留でも新規タスクは学習できるが、基本編集では Background Change が低下する(p.6, Table 4)。
- IVEBench では Bernini-R-1.3B の Fidelity が 80.2→77.1 に低下(p.8, Table 9)。
- 身体運動はなお難しい。I2VT 後でも Bernini-R-1.3B の Body Movement は 2.18(p.5, Table 2)、全タスクで学習した I2VT-CoF でも 2.36（Gemini 2.5 Pro、p.6, Table 3）で他カテゴリより低い。
- 評価は自動採点（Gemini）中心で、Gemini 2.5 Pro は 2026-12-01 に API から退役予定(p.6)。ユーザースタディは著者の知人 20 人・IRB なし・書面同意なし(p.20)。
- 比較できなかった関連研究: ViFeEdit と ImVideoEdit（ImVideoEdit はコード未公開、ViFeEdit はコードのみで学習済み重みなし）とは直接比較していない(p.15)。OpenVE-Edit は重みがなく OpenVE++ が評価できない(p.21)。
- 学習データの偏り: 「カメラの方を向く」編集は適格フレームが 3 枚のため除外(p.17)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 基本編集 Overall（OpenVE-Bench 5 カテゴリ） | 3.10→3.48 | Bernini-R-1.3B, I2VT（別学習） | p.5, Table 1 |
| 基本編集 Overall | 2.29→3.19 | VideoCoF, I2VT（別学習） | p.5, Table 1 |
| 基本編集 Overall | 3.33→3.68 | Bernini-R-14B, I2VT（別学習） | p.5, Table 1 |
| 新規タスク Overall（3 カテゴリ） | 1.66→2.99 | Bernini-R-1.3B, I2VT | p.5, Table 2 |
| 新規タスク Overall | 1.17→3.33 | VideoCoF, I2VT | p.5, Table 2 |
| 新規タスク Overall | 2.25→3.27 | Bernini-R-14B, I2VT | p.5, Table 2 |
| OpenVE-Bench Overall | 3.58 | I2VT-14B（joint 学習、Gemini 2.5 Pro） | p.6, Table 3 |
| OpenVE++ Overall | 3.34 / 3.77 | I2VT-14B（Gemini 2.5 Pro / 3.8 Flash） | p.6, Table 3 |
| OpenVE++ Overall | 3.31 / 4.01 | I2VT-CoF（Gemini 2.5 Pro / 3.8 Flash） | p.6, Table 3 |
| OpenVE++ Overall | 3.12 / 3.39 | I2VT-1.3B（Gemini 2.5 Pro / 3.8 Flash） | p.6, Table 3 |
| 最強の既存ベースライン OpenVE++ Overall | 3.01 / 2.75（JoyAI-Video-Edit）、2.83 / 3.31（VInO） | Gemini 2.5 Pro / 3.8 Flash | p.6, Table 3 |
| 学習コスト | 20 A100 GPU 時間 | Bernini-R-1.3B | p.5 |
| 学習コスト | 20〜25 B300 GPU 時間 | Bernini-R-14B, VideoCoF | p.5 |
| 学習データ | 17,227 枚（OpenVE 6,026 + OpenVE++ 11,201） | I2VT-17K | p.17, Table S2 |
| offline vs I2VT（基本 Overall） | 3.08〜3.19 vs 3.48 | Bernini-R-1.3B | p.6, Table 4 |
| offline vs I2VT（新規 Overall） | 2.73〜2.80 vs 2.99 | Bernini-R-1.3B | p.6, Table 4 |
| ω_S=5 | Overall 1.88 | Bernini-R-1.3B, OpenVE プール | p.7, Table 5 |
| 選択的 teacher ガイダンス | 新規 Overall 2.86→2.99 | Bernini-R-1.3B | p.7, Table 6 |
| 損失の比較 | v mse 3.48、他 3.37〜3.39 | Bernini-R-1.3B | p.8, Table 7 |
| IVEBench Overall | 52.9→68.2 | VideoCoF + I2VT | p.8, Table 9 |
| IVEBench Overall（最高） | 71.5 | I2VT-14B | p.19, Table S4 |
| ユーザースタディ（I2VT-1.3B） | 勝ち 68.1% / 負け 6.9% | 160 判定 | p.21, Table S7 |
| ユーザースタディ（I2VT-14B） | 勝ち 50.6% / 負け 15.0% | 160 判定 | p.21, Table S7 |
| Spearman ρ（2 judge 間） | 0.91 | 14 モデル | p.21 |

### OpenVE++ ベンチマーク(p.4, p.20, p.21, 付録 G, Table S6)

- 構成: 207 の動画・指示ペア、4 カテゴリ（1 カテゴリ 42〜73 件）。Action Change 73 クリップ（頭・視線・腕の編集）、Expression Change 42、Body Movement 42、Scene Relighting 50（35 種の光と 10 方向、学習データとは言い回しが異なる）。Overall は 4 グループ平均の平均(p.20)。各カテゴリは OpenVE-Bench のカテゴリあたりの規模に合わせてほぼ均等。ImgEdit-Bench と GEdit-Bench に着想を得ている(p.5)。
- 学習データとの関係: 評価の元動画は学習分割と厳密に分離し、OpenVE-3M の動画のうちどの学習プールにも使われないものから取る。OpenVE-3M のライセンス CC BY-NC 4.0 に従う(p.20)。
- 作成手順: 動作・表情・身体運動は VLM が先頭フレームが編集に適するか確認し、要求された変化が後のフレームに既に現れていないかを人が確認。リライティングは Qwen3.5-27B が、要求された光がクリップを視覚的に変えるか・既にその光でないか・シーンに合うかを確認。最後に 4 グループすべての全ケースを手で確認(p.20)。OpenVE++ は論文と共に公開予定(p.20)。
- 他ベンチとの比較（Table S6, p.20）: ○=広いカテゴリ内の少数ケース、✓=専用カテゴリ、×=カバーなし。

| | IVEBench | CoVE-Bench | Goku-Bench | OpenVE++ |
|---|---|---|---|---|
| Action Change | ○ | ○ | ○ | ✓ |
| Expression Change | ○ | ○ | × | ✓ |
| Body Movement | ✓ | ○ | ✓ | ✓ |
| Scene Relighting | × | × | × | ✓ |
| Single Edit | ✓ | ○ | × | ✓ |
| Open Source | ✓ | ✓ | × | ✓ |

IVEBench は 6 件の笑う・泣く編集を含む動作を 1 つの Subject Motion Editing カテゴリにまとめ、ライティング編集が無い。CoVEBench は表情・動作・照明を扱うが、626 件の指示のうち 583 件が複数編集の組み合わせで、Table S6 の印は単一編集 43 件のみを数えており、照明編集で光の種類と方向を指定するものは無い。GokuBench は Subject Movement カテゴリを持つが表情・照明は無く、テストセットは未公開(p.20)。

### 評価の詳細(p.20-22, 付録 I・J)

- OpenVE-Bench のプロトコルに従う（その著者は人間判断との近い一致を報告）。各編集で Gemini はソース動画と編集動画を 2 つの動画ファイル入力として受け取り、カテゴリ別の採点プロンプトをシステム指示として与える。局所的なフレーム抽出なしで動画全体をアップロードし、Gemini 2.5 Pro の実行では [[wiki/concepts/temperature|temperature]] は API の既定のまま。プロンプトは指示遵守・ソースとの一貫性・視覚品質を 1〜5 点で評価し、カテゴリ別のルーブリックに従ってちらつき等の時間的アーティファクトを減点する。一貫性・品質のスコアを指示遵守より高くしないよう評価者に指示する。各クリップの 3 評価を平均し、カテゴリ内でクリップを平均し、Overall はカテゴリ平均の平均(p.20-21)。
- 公開済みエディタとの比較は OpenVE-Bench の 5 カテゴリ（Global Style・Local Change・Background Change・Local Remove・Local Add）を報告する。Kiwi-Edit や JoyAI-Video-Edit など先行研究の 5 カテゴリ比較に従う(p.21)。
- 公開済みスコアの出典(p.21): VACE・OpenVE-Edit・ICVE・Ditto・Lucy-Edit は OpenVE-3M の表「Quantitative Comparison on OpenVE-Bench with Gemini 2.5 Pro」（arXiv v2 の Table 3）、Kiwi-Edit は Kiwi-Edit の Table 2、VInO は自身の Table 7、LoomVideo は自身の OpenVE-Bench 比較。カテゴリ名で列を対応づけ、Overall は報告された 5 カテゴリの平均で再計算している。VInO は 17B として数え、13B の HunyuanVideo 生成バックボーンと Qwen3-VL-4B エンコーダの合計(p.21)。★ の行は各公式リポジトリの既定推論設定で評価した(p.21)。
- OpenVE++ の 4 グループのプロンプト(p.21-23, 付録 J): 付録 J に Action Change・Expression Change・Body Movement・Scene Relighting それぞれの評価プロンプトが載っており、同じ 3 軸形式（Instruction Compliance / Visual Quality & Stability / Consistency & Detail Fidelity、各 1〜5 の段階記述、「2 番目と 3 番目のスコアは 1 番目より高くしない」、回答は 20 語以内の簡単な理由＋3 スコア）で書かれている。プレースホルダ {edit_prompt} は編集指示に置換し、ソース動画と編集動画をこの順で渡す。OCR ではプロンプト本文の行が重複・順序入れ替わりしているため（特に Scene Relighting の項目順）、段階記述の個別の文言は本レポートに転記しない。

### 関連研究との位置づけ(p.8-9, 付録 A, p.15-16)

- 指示ベース動画編集の系譜(p.8): 推論時に text-to-image/video の事前分布を使うゼロショット系（inversion・アテンション制御と共有・特徴伝搬）や動画ごとのチューニング系、合成ソース・指示・ターゲットの 3 つ組で事前学習済み動画バックボーンを微調整する学習ベース系（アダプタ付加を含む）、生成と編集を統合する最近のモデル群。
- 画像編集を動画編集に使う系(p.8-9): 1 フレーム目を画像編集してから I2V モデルで伝搬する、画像編集ペアをフレーム反復や合成モーションでワープして学習する、画像編集ペアをインコンテキスト例にする、画像・動画の混合学習、事前学習済み画像・動画生成モデルのアーキテクチャ変更やアダプタ追加、など。I2VT は動画ターゲットの構築・人工モーションの設計・コアアーキテクチャの変更をせず、既存の動画編集モデルを単一ソース画像のみで自分のデノイズ軌道に沿って微調整する、オンポリシー蒸留型(p.9)。
- なぜ編集動画ペアは作りにくいか(p.15): ソース動画と、要求された編集のみが異なる第 2 の動画を要し、自然には発生しない。既存データセットは高コストで合成し、追加・削除・置換・スタイルなど見た目の編集が中心。動き編集は、ターゲットで被写体の動き方を変えつつシーン・カメラ・タイミングはソースに従う必要があり、さらに難しい。
- 1 フレーム編集＋動画再生成の近道の問題(p.15-16): 画像編集した 1 フレームから I2V モデルで残りを生成する方法は、ガイダンスが弱いとソースの動きを保たず動きを再生成する。最初のフレームに映らない内容は幻覚になり、カメラや物体の動きでソースのダイナミクスからずれ、各ペアの品質は伝搬モデルが上限になる。Goku は Subject Movement データの一部をこの方式で作り（画像編集が 1 フレーム目で被写体を動かし、動画モデルがクリップを生成する）、動作変更では同じ動画モデルが 2 つのテキスト記述からソースとターゲットの両方を生成するためソース自体が合成で、実動画への転移が悪いとされる。そのフィルタは生成サンプルの約 88% を捨てるが、公開済みターゲットはなおソースの動きに従わない（Figure S1）。「左手を下ろす」ではターゲットは手を下ろした後に人物が固まり、「胴を 20 度回す」ではダンス全体を差し替える。I2VT は動画ターゲットを作らず、student は単一画像から学び、動きは事前学習済み動画編集モデルに頼る。

## 未収録数値と理由

- 参考文献(p.9-14)の巻号・ページ範囲・年・arXiv ID、著者所属の上付き番号、本文中の引用番号 [n]: 研究内容の数値ではないため。
- 脚注・章番号・図表番号・付録目次のページ番号: 構造情報で数値データではないため。
- 付録 J の評価プロンプト本文中の 1〜5 の段階番号と各段階の文言: プロンプトの採点基準そのもので、OCR で行の重複・順序入れ替わりがあるため（特に Scene Relighting の項目順）、上に構造のみを記述。
- 節番号（3.2・3.4・4.2 など）と本文中の参考文献番号（[32]・[45]・[49]・[90]・[95]・[112] など）: 研究内容の数値ではないため（check_coverage の未収録候補 9 件はすべてこれ）。
- 式中の添字・係数（式 (1)〜(4)・S1・S2 の添字 k, K, t など）: 手法節で記号として説明済み。
- Figure 1〜6・S1〜S6 の図中の値: 図は画像で OCR されておらず、数値の本体はすべて対応する表にある。図キャプションに出る数値は 207 クリップ(p.4)・LoRA ランク 128(p.18)・ブロックの繰り返し回数 30/40(p.18)のみで、いずれも本文に収録済み。

## What it changes in the wiki

- 動画編集のオンポリシー蒸留（teacher=凍結した画像編集モデル、student=動画編集モデル、共有 VAE 潜在）として、既存の蒸留・on-policy distillation 系のページに「画像→動画の転移」事例を追加する価値がある。LLM の on-policy distillation（Agarwal ら、MiniLLM）を flow matching の velocity マッチングへ移した形(p.3, p.9)。
- 「ペアデータが作れない領域で、別モダリティの強い teacher から転移する」という設計パターンの具体例。動作・表情・身体運動といった編集は動画ペアの合成が難しい(p.15)ため、教師付きペアではなく teacher の目標 velocity を使う。
- 学習設定の知見: LoRA（ランク 128）で 200 ステップ・20〜25 GPU 時間規模でも基本編集 +0.35〜+0.90、新規タスク +1.02〜+2.16 の改善（Table 1・2）。ガイダンススケールを 3 系統（ロールアウト・student・teacher）に分け、難しいタスクだけ teacher を強める選択的ポリシーが効く（Table 5・6）。損失は velocity mse が最良で、他の 3 損失との差は 0.09〜0.11（Table 7）。
- 評価の知見: LLM-as-a-judge（Gemini 2.5 Pro / 3.8 Flash）で 2 judge のランキングが Spearman 0.91 で一致、IVEBench の Overall は指示遵守が弱いエディタでも高く出うる(p.18)。ベンチマークごとに順位が入れ替わる（Ditto: IVEBench 66.7 / OpenVE-Bench 2.13）。
- 学習データ構築: VLM（Qwen3.5-27B）で各フレームを記述し、編集の適格性を判定してから指示を生成する、少数派の編集から順に割り当ててバランスを取る、という手順(p.17)。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/on-policy-distillation]] — I2VT は on-policy distillation を flow matching の velocity マッチングへ移したもの
- [[wiki/concepts/knowledge-distillation]]
- [[wiki/concepts/flow-matching]]
- [[wiki/concepts/classifier-free-guidance]] — ロールアウト・student・teacher の 3 系統のスケール
- [[wiki/concepts/lora]]
- [[wiki/concepts/llm-as-a-judge]] — Gemini による動画編集の採点
- [[wiki/concepts/image-editing]]
- [[wiki/concepts/latent-diffusion-model]]
- [[wiki/concepts/diffusion-model]]
- [[wiki/entities/wan]] — Bernini-R・VideoCoF のベース（Wan2.1/2.2）
- [[wiki/concepts/gemini]]

> Full text: [[raw/papers/Improving_and_Expanding_Video_Editing_Capabilities_Without_Videos]]
