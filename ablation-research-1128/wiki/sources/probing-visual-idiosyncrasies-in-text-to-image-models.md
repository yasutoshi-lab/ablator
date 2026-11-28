---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Probing_Visual_Idiosyncrasies_in_Text_to_Image_Models.pdf
sidecar: raw/papers/Probing_Visual_Idiosyncrasies_in_Text_to_Image_Models.md
tags: [paper, text-to-image, image-generation, source-attribution, model-fingerprint, idiosyncrasies, classification-probe, human-evaluation, texture-features, interpretability]
confidence: high
---

# Probing Visual Idiosyncrasies in Text-to-Image Models

## Citation

> **実行注記**: 無人実行中に引き継ぎ再起動 1 回（P2 から再開。前任マネージャーが使用量上限で停止したため検証エージェントを再起動）。検証は PASS（修正 0 ラウンド）で、medium 指摘（Table 8・9 の太字・下線位置の未転記、一部の出典ページ表記ゆれ）は未反映。

- **タイトル**: Probing Visual Idiosyncrasies in Text-to-Image Models
- **著者**: Yongqian Peng*, Hongjie Li*, Yichao Zhou*, Chi Zhang†, Yixin Zhu†（*は同等貢献、†は責任著者。北京大学の知能科学技術学院・心理認知科学学院・人工知能研究所・State Key Laboratory of General Artificial Intelligence など、および XS Vision）(p.1)
- **発表**: 2026-11 / プレプリント（"Preprint. Under review."）(p.1)
- **arXiv**: 2611.34843
- **URL**: https://arxiv.org/abs/2611.34843（プロジェクトページ: https://ppyyqq.github.io/whichmodel/ (p.1)）
- **取得方式と直読補正**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 で領域検出）。要直読の 10 ページ（p.4, 12, 14, 15, 16, 19, 21, 22, 24, 28）を PDF 原本のページ画像と `pdftotext -layout` で突き合わせ、表の数値は OCR と一致した。補正は 3 点: p.6 Table 7 の行崩れ（OCR は "window with brick" と "dark and muted" を 1 セルに結合し HiDream 列の最終行を空欄としていたが、原本では bigram の "window with" と単語 "brick"、"dark and" と "muted" が別々の行）、p.26 Table A8 の語順（OCR は語がブロック内で入れ替わっていたため原本の位置どおりに並べ直した）、p.15 Table A6 の OCR 誤認（"和" は "and"）。p.12・16・21・24 の混同行列（図）はテキストレイヤーから数値を取得して転記した。図中の曲線・棒グラフ（Fig. 2, 3, 6, 7, 8, 9 の描画値）は数値が文章にある分のみ採用し、読み取れない値は書いていない。

## Summary

最先端のオープンソース T2I（text-to-image）4 モデル（HiDream-O1-Dev・FLUX.2-dev・HunyuanImage-3.0・Qwen-Image-2512）に同じプロンプトで画像を作らせ、画像だけから生成元を当てる分類課題を設定した。標準的な ResNet-50 は未学習プロンプトに対して 4 択で 100.00% を達成し、チャンス 25% を大きく上回る (p.2, Table 1)。人間の被験者（n=69）は 2 択版で平均 62.61% にとどまり、ResNet-50 は同じ組で 99.99% だった (p.3, Fig. 2)。この識別性は分類器の種類・強い画像劣化・OOD プロンプトでも保たれる (p.3-4, Table 2, Table 3, Fig. 4)。原因を 3 階層に分解した。低レベルでは 225 個の手作り特徴のうちテクスチャ 38 次元だけの MLP が 99.76%、中レベルでは物体レイアウト 59.50%・深度 87.72%・アルベド 99.75%、高レベルでは VLM キャプションの TF-IDF + ロジスティック回帰がスタイル 68.78%・背景 71.78% (p.4-6, Table 4, Table 5, Table 6)。これらの手がかりを 1 文のヒントとして人間に与えると平均精度が 62.61% から 71.64% へ 9.03 ポイント上がる (p.7, Fig. 9)。応用として、モデル間類似度・実画像との類似度の測定と、人手評価アリーナの匿名性への注意喚起を示している。

## Key claims

### 何が新しいか（核心）

- 先行研究の多くは「画像の生成元は特定できる」（帰属・フィンガープリント）ことを終着点にしている。本論文は、**何が**識別を可能にしているのかを「視覚的イディオシンクラシー（visual idiosyncrasies）」として低・中・高の 3 階層に分けて切り分けた点が新しい (p.1)。
- 方法論の着想は、データセット識別（"Name That Dataset"、Torralba and Efros 2011 / Liu and He 2025）と LLM のイディオシンクラシー研究（Sun et al. 2025）。データセット固有ではなく**モデル固有**のパターンを、同一プロンプトという統制条件で分類課題として測る (p.1-2)。
- 「同じプロンプトを全モデルに与える」ので、正解率がチャンス（1/N）を超えた分は、プロンプト内容ではなくモデルを一貫して特徴づける視覚的性質によると解釈できる (p.2)。
- 中身の解釈（texture が効く、albedo が効く、captions に好みが出る）を、人間へのヒント、モデル間類似度、実画像類似度、アリーナ匿名性リスクという応用にまで接続している (p.2, p.6-7)。
- 関連研究との位置づけ: 最も近い Xu, Zhang, and Shi (2025) は T2I 生成元の識別可能性を多様なモデル・設定で示し、Naseh et al. (2026) はプロンプト条件付き画像埋め込みのクラスタでアリーナのリーダーボードを匿名解除した。いずれも「生成元は復元できる」ことを示したのに対し、本論文は「何が復元を可能にするか」を 3 階層で特徴づける (p.2)。

### 手法

**課題の定式化** (p.2)

- T2I モデル集合 M={m1,…,mN}、共通プロンプト集合 P。各プロンプト p と各モデル mi について画像 x を生成し、ラベル y=i を与える。分類器は x のみを観測して y を予測する。
- バランスしたチャンスは 1/N（本実験では N=4 で 25%）。

**評価対象モデル** (p.3)

- HiDream-O1-Dev（HiDream）、FLUX.2-dev（FLUX.2）、HunyuanImage-3.0（HunyuanImage）、Qwen-Image-2512（Qwen-Image）。
- 2026 年 6 月時点で Text-to-Image Arena のオープンソース上位 4 モデルで、いずれも総合 top 40 に入る (p.3)。

**画像生成とデータ分割** (p.3, p.11)

- ImageNet 1,000 クラスからプロンプトを構成。クラスの第 1 名称を "a photo of ..." に入れ、別名があれば ", which is also known as ..." を足す（例: "a photo of tabby, which is also known as tabby cat"）。
- 1 プロンプトあたり 4 シードで、1 モデル 4,000 枚・合計 16,000 枚。解像度は 1024×1024、各モデルの既定サンプリング設定を使う (p.3)。
- クラス 0-199 の 200 クラスを ID 評価、クラス 200-999 の 800 クラスを訓練に使う。訓練 12,800 枚・ID 評価 3,200 枚（4 シード × 4 モデル）。検証分割はなく、訓練精度が最高のチェックポイントを採用する。特徴量の正規化は訓練セットのみで fit する (p.11)。
- OOD 評価: Winoground の 400 例の caption_0 をそのままプロンプトに使う（写真風などの装飾なし、caption_1 は不使用）。同じ 4 シードで 1 モデル 1,600 枚、合計 6,400 枚。OOD は最終評価にだけ使い、正規化・チェックポイント選択には影響させない (p.11)。
- Winoground プロンプト例: "an old person kisses a young person"、"a bird eats a snake"、"a bottle is in water"、"light colored dog with dark colored cat" (p.11)。生成画像は合計 22,400 枚で全て 1024×1024 であることを検証済み (p.17)。

**分類器と学習** (p.3, p.11)

- 既定: ResNet-50（ランダム初期化、最終全結合層を N 択ヘッドに交換、入力は 224×224 にリサイズ）。
- 2 層 CNN: 3×3 畳み込み 2 層（出力 32 と 64 チャネル、各々 ReLU と 2×2 max pooling）→ 8×8 に適応平均プーリング → 平坦化 → 4096→128→N の 2 層ヘッド（中間 ReLU）。
- DINOv2 ViT-B/14 と CLIP ViT-B/32: エンコーダを凍結し、画像特徴に線形分類器 1 層だけを学習。
- 学習: 画像を RGB に変換し bicubic で 224×224 にリサイズ。ResNet-50 と 2 層 CNN の入力は平均 0.5・標準偏差 0.5 でチャネルごとに正規化。DINOv2 と CLIP はモデル固有の前処理。確率的データ拡張なし。損失はクロスエントロピー、Adam、学習率 10^-4 固定、100 エポック、バッチ 16。単一の [[wiki/entities/nvidia|NVIDIA]] H100 GPU で全実験を実行 (p.11)。

**ランダムラベル対照** (p.3)

- ラベルをランダムに並べ替えて学習すると全分類器がチャンスに落ちる。すなわち識別性は訓練ラベルの偶然の相関では説明できない。

**人間実験**（Prolific、2 択強制選択）(p.3, p.11-12)

- 成人・学士以上・PC 利用の被験者を Google Forms で英語実施。各被験者は 6 通りのモデルペアのうち 1 つに割り当てられ、Set A と Set B の匿名ラベルで各モデル 9 枚の参照ボード（3×3 グリッド 2 つ、同じプロンプトで生成した画像を同位置に配置）を見て、新規 10 枚の画像の生成元を判定する。
- 6 ペア × モデルとセットの対応付け 2 通り × ヒントあり/なし 2 条件 = 6×2×2=24 の被験者間バージョン。割り当ては最も人数の少ないバージョンへ自動配分。
- 150 件の提出から、2 つの注意チェック（参照ボードの画像を再利用し通常試行として提示）のどちらかを誤答した被験者を除外し 130 人が残る（ヒントなし 69 人、ヒントあり 61 人）。全員が本試行 10 問と注意チェック 2 問を完遂。
- 刺激は ImageNet 派生セットから再現可能にサンプリング。参照用 9 プロンプトと本試行用 10 プロンプトは全ペア共通で重複なし。本試行は固定順で各モデル 5 枚の問い合わせ画像を含む。問いは "Which reference set is this image more likely to come from?"。ヒント条件では "Hint: Please focus on comparing the images in terms of style, texture, and background." を全問に追加。
- 問題の並び: 本試行 3 問 → 注意チェック 1 問 → 本試行 3 問 → 注意チェック 1 問 → 本試行 4 問。主要指標は本試行 10 問の被験者レベル平均正解率（チャンス 50%）。注意チェックと最後のキュー順位づけ質問は計算から除く。

**低レベル: 225 次元の手作り特徴バンク**（p.4, p.15, p.17）

- 元の 1024×1024 PNG から、リサイズやクロップなしで 7 つの排他的カテゴリの特徴を抽出。次元は tone 32・color 60・texture 38・edge and sharpness 20・frequency 21・spatial organization 40・residual and noise 14（合計 225）(p.15, Table A6)。
- tone: 平均強度モーメント 4、16 ビン HSV-value ヒストグラム、輝度分位点 7（1/5/25/50/75/95/99%）、暗部・明部クリッピング比（1/255 と 254/255）、256 ビン輝度エントロピー、16×16 局所 RMS コントラストの平均と標準偏差。
- color: 各 RGB チャネルのモーメント、16 ビンの色相・彩度ヒストグラム、CIELAB の a*・b* のモーメント、RGB 間の相関 3 つ、Hasler-Süsstrunk の colorfulness、色相の sin と cos の平均、Lab 彩度の平均と標準偏差。
- texture（38 次元）: GLCM 統計 8 個（32 量子化レベルの強度 I、距離 {1,2}、方向 {0, π/4, π/2, 3π/4}、contrast・energy・correlation・homogeneity それぞれの平均と標準偏差）、uniform LBP ヒストグラム 2 つ（(P,R)=(8,1) は I 上の 10 ビン、(16,2) は量子化輝度 Y 上の 18 ビン）、半径 5 の局所エントロピー（輝度 Y 上）の平均と標準偏差 (p.15, p.4)。
- edge and sharpness: Canny 密度（σ∈{1,2,4}）、勾配強度の平均・標準偏差・最大、HOG の 4 要約（平均・標準偏差・最大・非ゼロ割合。9 方向・16×16 セル・2×2 ブロック・L2-Hys 正規化）、強度重み付き 9 ビン Sobel 方向ヒストグラム、Laplacian 分散。
- frequency: FFT の高/低エネルギー比（カットオフ 0.1·min(H,W)）、同スペクトルの等幅 4 放射帯域の正規化エネルギー、Gabor 平均振幅 12（4 方向 × 3 周波数 {0.1,0.2,0.3}）、パワースペクトルの 4 要約（傾き・重心・広がり・平坦度）。スペクトル傾きは 32 の放射ビン（最内ビンを除く）に対する log 平均パワーの log 放射周波数への線形回帰で求める。
- spatial organization: 強度 I の Otsu マスク由来の形態統計 9（占有率・連結成分数・正規化面積の平均と標準偏差・solidity・circularity・平均 extent）、3×3 グリッドの各セルの輝度平均・輝度標準偏差・Canny σ=1 密度（18 + 9）、左右・上下の反射誤差 2 つ、輝度重心座標 2 つ。
- residual and noise: 残差 R=Y−G(σ=1)*Y について、4 モーメント、|R| の 50・90・99 パーセンタイル、1 ピクセルの水平・垂直・対角自己相関、FFT の 4 放射帯域の正規化エネルギー。
- 実装は NumPy・OpenCV・scikit-image、分類器は [[wiki/entities/pytorch|PyTorch]]。生の特徴は float32 で保存し、抽出値は全て有限であることを確認済み (p.17)。
- MLP: d→256→128→4、ReLU と各隠れ層後に[[wiki/concepts/dropout|ドロップアウト]] 0.1。クロスエントロピー、Adam（10^-4）、バッチ 16、100 エポック、検証精度最高のチェックポイントを採用。ハイパラは全構成で固定、報告値はシード 42・43・44 の平均 (p.18)。各特徴は ImageNet 派生の訓練統計で標準化（標準偏差が 10^-6 未満のときは 1 とし、該当するのは residual_moment_mean のみ）。

**特徴カテゴリの分析** (p.4, p.18)

- カテゴリ十分性: 1 カテゴリのみを使って同じ MLP を別途学習する。
- グループ置換重要度: 学習済みのフルバンク分類器に対し、1 カテゴリの全記述子に共通の行ランダム置換を適用し、他カテゴリはそのままにして精度の低下を測る。カテゴリ内の依存は保たれるが、画像・ソースラベルとの対応は壊れる。置換はデータセットと学習シードごとに別々に実施する。

**中レベル: 3 つの推定表現** (p.5, p.21-22)

- レイアウト: SAM 3.1 によるテキストガイド付きセグメンテーションマスク。ImageNet 派生ではクラスラベルで 1 回問い合わせ、返された全インスタンスマスクの画素ごとの和集合を取る。Winoground 派生では抽出した 2 つの物体名で別々に問い合わせ、両方の和集合を取る。前景マスクは切り抜きのアルファチャネルで定義。
- 深度: MoGe-2 のピクセルごとの metric 深度。ただし分類器に与えるのは相対深度画像で、各画像の有効深度 z>0 を視差 u=1/z に変換し、0.001 と 0.99 の視差分位点で正規化して r=clip(1−(u−q0.001)/(q0.99−q0.001), 0, 1) を MoGe-2 の深度カラーマップで RGB 化する。画像ごとに独立に正規化されるため絶対スケールを含まない。生の metric 深度は深度の統計分析にのみ使う。
- アルベド: DiffusionRenderer（逆レンダリング）の base color パスをアルベド地図として使う。
- 各表現ごとに別々の ResNet-50 を学習・評価する。

**中レベルの統計量** (p.22)

- 平均物体レイアウト: 前景占有率が 5% 未満または 95% 超のマスクを除外し、あるプロンプト・シードでどれかのモデルが基準を満たさなければ 4 モデル全てからその画像を除く（マッチ比較を保つ）。残るのは 1 モデルあたり 2,612 枚。各 1024×1024 マスク Mi から符号付き距離場 di(p)=EDT(Mi)(p)−EDT(1−Mi)(p)（前景内が正）を作り、モデルごとに画像座標のまま（位置合わせなし）平均する。平均レイアウト面積は平均距離場が 0 以上の画素の割合。
- 物体の metric 深度: 物体領域を SAM 前景と MoGe-2 深度が有限の画素の共通部分 Ωi とし、近・遠の指標を Ωi 内の深度の 5 パーセンタイルと 95 パーセンタイル（対数軸）とする。
- 細スケール変動比（fine-scale variation ratio）: DiffusionRenderer のアルベド推定を保持された SAM 前景内で使う。少なくとも 1 モデルで、サンプルした距離において有効な画素対が不足するマッチ群 7 つを除外し、1 モデルあたり 2,605 枚を使う。境界のアーチファクトを減らすため前景を 5 ユークリッド画素だけ侵食し、残りを Ωi とする。Ωi の外接バウンディングボックスの対角 Li=√((hi−1)²+(wi−1)²) に対し、正規化距離 r∈{0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.24, 0.32, 0.40} ごとに、距離が約 rLi の画素対 (p,q) を 1,024 組サンプルする。base color を CIELAB に変換し、生のアルベドバリオグラム Di(r)=median ΔE00(p,q)（ΔE00 は CIEDE2000 色差）を定義し、有効対数を重みとする重み付き等調回帰で非減少曲線 D~i(r) を当てはめる。細スケール変動比は R_fine,i = D~i(0.005)/D~i(0.40)。物体スケールの 0.5% の距離で、長距離のアルベド差のどれだけがすでに現れているかを表す。

**高レベル: VLM キャプションの語彙分析** (p.6, p.22-23)

- キャプショナーは Qwen3-VL-8B-Instruct、InternVL3.5-8B、GLM-4.1V-9B Thinking の 3 種。ImageNet 派生 16,000 枚と Winoground 派生 6,400 枚の全部に、2 つのプロンプトを独立に与え、キャプショナー 1 つあたり 44,800 キャプションを得る。VLM への入力は RGB 画像と指示のみ（ソースラベル・ファイル名・パス・元の生成プロンプトは渡さない）。bfloat16 推論、貪欲デコード、最大 192 新規トークン、GLM の thinking は抑制して最終回答だけ保持。
- スタイル記述プロンプト: 「画像の全体的な視覚スタイルと雰囲気を 1〜2 文で述べよ。物体や動作の列挙ではなく画像全体の見え方・感じ方に注目し、直接観察できる性質だけを使え」。
- 背景記述プロンプト: 「画像の目に見える背景だけを 1〜2 文の事実として述べよ。主被写体の背後・周囲の設定と背景全体の見た目に注目し、前景の被写体は記述・同定するな。背景が無い・ぼけている・不明確なら推測せずその旨を簡潔に述べよ」。
- 前処理: キャプショナーとプロンプトごとに別々に分析し、プロンプトやキャプショナーをまたいで連結しない。前後の空白を除去（GLM は回答整形マーカーも除去）。それ以外はストップワード除去・ステミング・見出し語化・句読点除去を行わない。小文字化は TF-IDF ベクトライザが行う。
- 特徴: 単語（unigram + bigram）と文字（単語内文字 3〜5-gram）の疎な TF-IDF を連結（scikit-learn）。両枝とも sublinear tf、smoothed idf、L2 正規化、最小文書頻度 2、最大 100,000 特徴。単語枝は Unicode アクセント除去を追加。語彙と IDF は ImageNet 派生の訓練キャプションのみで fit。
- 分類器: キャプショナー×プロンプトの 6 条件それぞれで、L2 正則化多項ロジスティック回帰（L-BFGS、反復上限 1,000、シード 0、クラス再重み付けなし）。訓練 12,800・ID テスト 3,200・OOD テスト 6,400 キャプション。逆正則化強度 C∈{0.1, 1, 10} は ImageNet 派生の検証精度で選択。選ばれた値は [[wiki/entities/qwen3-vl|Qwen3-VL]] の 2 条件・InternVL3.5 の 2 条件・GLM-4.1V の背景が C=1、GLM-4.1V のスタイルが C=10。
- 解釈用に、キャプショナーごとに単語のみ TF-IDF の分類器を別途当てはめ、各モデルについて正の係数が最大の 5 つの unigram/bigram を列挙する。係数は予測上の関連であり因果ではない (p.23)。

**実画像（ImageNet）の通過** (p.13)

- 全 1,000 クラスから 1 クラス 1〜11 枚、計 10,000 枚の実 ImageNet 画像を抽出。生成画像と同じパイプライン（手作り特徴抽出、クラスラベルで問い合わせた SAM 3.1、MoGe-2、DiffusionRenderer、Qwen3-VL-8B-Instruct のスタイル/背景キャプション）を通し、各表現で学習済みの 4 択分類器へ入力する。セグメンテーションマスクはマスク面積フィルタで 982 クラス・7,653 枚が残る。実画像は元々正方形で、RGB 化・1024×1024 へ Lanczos リサイズ・JPEG 品質 95（クロマサブサンプリングなし）で保存してから処理。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 対象モデル | HiDream-O1-Dev / FLUX.2-dev / HunyuanImage-3.0 / Qwen-Image-2512（オープンソース上位 4。いずれも Arena で総合 top 40） | (p.3) |
| 生成量 | 1,000 クラス × 4 シード = 1 モデル 4,000 枚、合計 16,000 枚（ImageNet 派生）。Winoground 派生は 400 プロンプト × 4 シード = 1 モデル 1,600 枚、合計 6,400 枚 | (p.3, p.11) |
| 解像度 | 1024×1024（分類器入力は 224×224） | (p.3) |
| 分割 | 訓練 800 クラス（200-999）= 12,800 枚、ID 評価 200 クラス（0-199）= 3,200 枚、OOD 6,400 枚 | (p.11) |
| 分類器 | ResNet-50（ランダム初期化）/ 2 層 CNN / DINOv2 ViT-B/14 + 線形 / CLIP ViT-B/32 + 線形 | (p.11) |
| 最適化 | クロスエントロピー、Adam、学習率 10^-4 固定、100 エポック、バッチ 16、確率的データ拡張なし | (p.11) |
| 計算資源 | 単一の NVIDIA H100 GPU（全実験） | (p.11) |
| チャンス | 4 択 25%、人間実験は 2 択 50% | (p.2, p.12) |
| 手作り特徴 | 225 次元・7 カテゴリ。MLP d→256→128→4、ドロップアウト 0.1、Adam 10^-4、バッチ 16、100 エポック、シード 42/43/44 平均 | (p.15, p.18) |
| 中レベル表現 | SAM 3.1 / MoGe-2 / DiffusionRenderer で推定し、表現ごとに ResNet-50 を学習 | (p.5) |
| 高レベル | Qwen3-VL-8B・InternVL3.5-8B・GLM-4.1V-9B のキャプション → TF-IDF（単語 + 文字）+ ロジスティック回帰 | (p.6, p.23) |
| 人間実験 | 提出 150、除外後 130（ヒントなし 69、ヒントあり 61）、1 人 10 問 | (p.12) |
| 比較対象 | 単一のベースライン手法との比較ではなく、分類器間・特徴階層間・人間対機械の比較。先行研究との差は定性的に位置づけ | (p.2) |

### 主結果

**Table 1: 全モデル組合せの ResNet-50 識別精度（%）。ImageNet 派生の held-out テストセット、6 つのペア課題と 4 択課題（√ が含まれるモデル）**

| HiDream | FLUX.2 | HunyuanImage | Qwen-Image | Acc. |
|---|---|---|---|---|
| √ | √ |  |  | 100.00 |
| √ |  | √ |  | 100.00 |
| √ |  |  | √ | 99.94 |
| | √ | √ |  | 100.00 |
| | √ |  | √ | 100.00 |
| | | √ | √ | 100.00 |
| √ | √ | √ | √ | 100.00 |

（p.3, Table 1。PDF 原本のページ画像と pdftotext で照合済み。最難ペアは HiDream 対 Qwen-Image の 99.94%。）

**Table 2: 分類器アーキテクチャ別の 4 択精度（%）と、ラベルをランダムに並べ替えて学習した場合の精度**

| Classifier | Acc. | Acc.(Random labels) |
|---|---|---|
| ResNet-50 | 100.00 | 26.41 |
| Two-layer CNN | 98.81 | 26.63 |
| DINOv2 ViT-B/14 | 88.54 | 25.94 |
| CLIP ViT-B/32 | 90.77 | 24.97 |

（p.3, Table 2。全分類器がチャンス 25% を大きく上回り、ランダムラベルではチャンス近傍に落ちる。）

**Fig. 4: 分類器別の クロスプロンプト汎化（ImageNet 派生で学習 → Winoground 派生 OOD で評価、%）**

| Classifier | Acc.(ID) | Acc.(OOD) |
|---|---|---|
| ResNet-50 | 100.00 | 98.94 |
| Two-layer CNN | 98.81 | 95.16 |
| DINOv2 ViT-B/14 | 88.54 | 81.81 |
| CLIP ViT-B/32 | 90.77 | 83.72 |

（p.4, Fig. 4。値は図に印字された数値を pdftotext で取得。OOD は 1 モデル 1,600 枚 = 400 プロンプトから (p.4)。）

**Table 3: 画像劣化に対する ResNet-50 の堅牢性（学習・評価とも同じ劣化を適用、精度 %）**

| Corruption | Setting | Acc. |
|---|---|---|
| None | - | 100.00 |
| Color jittering | Strength: 1.0 | 100.00 |
| Color jittering | Strength: 2.0 | 99.94 |
| Gaussian blur | Radius: 4.0 | 100.00 |
| Gaussian blur | Radius: 8.0 | 100.00 |
| Gaussian noise | Blending weight: 0.4 | 99.91 |
| Gaussian noise | Blending weight: 0.8 | 97.99 |
| Low resolution | Resolution: 32×32 | 100.00 |
| Low resolution | Resolution: 8×8 | 99.21 |
| Low resolution | Resolution: 2×2 | 84.74 |

（p.4, Table 3。全掃引は p.13 の Table A3）

**Table 4: 手作り特徴による識別（%）。Single はカテゴリ単独で学習した MLP、Perm. は学習済みフルバンク MLP でそのカテゴリをテスト画像間で置換した後の精度。ID は ImageNet 派生、OOD は Winoground 派生**

| Feature category | Acc.(Single) ID | Acc.(Single) OOD | Acc.(Perm.) ID | Acc.(Perm.) OOD |
|---|---|---|---|---|
| Full | 99.84 | 98.55 | - | - |
| Tone | 91.27 | 85.18 | 98.85 | 94.88 |
| Color | 93.28 | 91.10 | 96.36 | 92.93 |
| **Texture** | **99.76** | **99.07** | *89.51* | *88.46* |
| Edge and sharpness | 94.41 | 89.96 | 99.68 | 98.09 |
| Frequency | 99.67 | 98.36 | 99.31 | 97.42 |
| Spatial organization | 95.20 | 90.91 | 99.20 | 97.14 |
| Residual and noise | 99.33 | 97.60 | 96.60 | 93.46 |

（p.4, Table 4。太字は単独カテゴリ最高、斜体は置換による最大の低下を示す、と表題に記載。再計算した置換による低下幅（Full との差、ポイント）: ID は Tone 0.99・Color 3.48・Texture 10.33・Edge 0.16・Frequency 0.53・Spatial 0.64・Residual 3.24、OOD は Tone 3.67・Color 5.62・Texture 10.09・Edge 0.46・Frequency 1.13・Spatial 1.41・Residual 5.09。本文は texture の低下を「約 10 ポイント」とし、frequency と residual の低下を「最大 5.1 ポイント」と述べる (p.4-5)。）

**Table 5: 中レベル表現からの識別（%、ResNet-50）**

| Representation | Acc.(ID) | Acc.(OOD) |
|---|---|---|
| Segmentation mask | 59.50 | 46.73 |
| Depth map | 87.72 | 70.50 |
| Albedo map | 99.75 | 97.73 |

（p.5, Table 5。3 表現ともチャンス 25% 超。アルベドは元画像とほぼ同等に情報量がある、と著者は記述。表現の順序は他の分類器でも同じ（Table A7）。）

**Table 6: VLM キャプション（TF-IDF + ロジスティック回帰）からの識別（%）。チャンス 25%**

| Captioner | Prompt | Acc.(ID) | Acc.(OOD) |
|---|---|---|---|
| Qwen3-VL | Style | 65.62 | 60.16 |
| InternVL3.5 | Style | 66.06 | 54.78 |
| GLM-4.1V | Style | 68.78 | 58.19 |
| Qwen3-VL | Background | 71.12 | 65.11 |
| InternVL3.5 | Background | 70.94 | 60.53 |
| GLM-4.1V | Background | 71.78 | 62.47 |

（p.6, Table 6。背景記述は全キャプショナーでスタイル記述より高い (p.22)。）

**Table 7: キャプションが示す背景の好み。背景記述に対する単語レベル TF-IDF ロジスティック回帰の、正の係数が最大の上位 5 つの unigram/bigram。3 つの行ブロックは上から Qwen3-VL、InternVL3.5、GLM-4.1V。太字は 3 キャプショナー全てで同じモデルの上位語に入る語**

| ブロック | 順位 | HiDream | FLUX.2 | HunyuanImage | Qwen-Image |
|---|---|---|---|---|---|
| Qwen3-VL | 1 | **window** | **warm** | hazy | **dark** |
| Qwen3-VL | 2 | natural light | showing **warm** | **sunlit** | green |
| Qwen3-VL | 3 | cloudy sky | golden | blurred with | is **dark** |
| Qwen3-VL | 4 | brick | beige | bokeh | muted |
| Qwen3-VL | 5 | partly cloudy | pale | weathered | green foliage |
| InternVL3.5 | 1 | **window** | **warm** | sunlight | green |
| InternVL3.5 | 2 | people | **warm** neutral | dusty | **dark** |
| InternVL3.5 | 3 | brick | paved area | **sunlit** | doorway |
| InternVL3.5 | 4 | walking | golden | branches suggesting | featuring green |
| InternVL3.5 | 5 | focus setting | features light | soft | is **dark** |
| GLM-4.1V | 1 | **window** | **warm** | **sunlit** | **dark** |
| GLM-4.1V | 2 | **window** with | with **warm** | atmosphere | green |
| GLM-4.1V | 3 | brick | smooth | hazy | is **dark** |
| GLM-4.1V | 4 | flowers | neutral | soft | **dark** and |
| GLM-4.1V | 5 | wooden | grassy area | muted | muted |

（p.6, Table 7。原本のページ画像で行構造を確認して補正。bigram "window with" と "dark and" は文中の語の続きではなく別項目。太字の位置は画像から転記。本文の要約: HiDream の背景は window と brick、FLUX.2 は warm、HunyuanImage は sunlit、Qwen-Image は dark と green に関連する (p.6)。係数は 4 ソースの名簿内での語とソースの予測上の関連を表す (p.6)。）

**Fig. 9 と人間実験の主結果** (p.3, p.7)

- ヒントなし（n=69）の平均精度は 62.61%、チャンスは 50.0%。個人差が大きい (p.3, Fig. 2)。ResNet-50 は同じペア課題で平均 99.99% (p.3)。
- ヒントあり（n=61）の平均精度は 71.64%、差は 9.03 ポイント。層別置換検定で p<0.001、6 ペア中 5 ペアで正 (p.7, Fig. 9)。

**Table 8: leave-one-model-out によるモデル間類似度。各行は、他の 3 モデルで学習した ResNet-50 が、残しておいたモデルの画像に対して予測したソースの分布（%）**

| Held-out model | HiDream | FLUX.2 | HunyuanImage | Qwen-Image |
|---|---|---|---|---|
| HiDream | - | 93.34 | 3.02 | 3.64 |
| FLUX.2 | 58.29 | - | 31.28 | 10.43 |
| HunyuanImage | 48.49 | 49.37 | - | 2.14 |
| Qwen-Image | 76.88 | 20.23 | 2.89 | - |

（p.7, Table 8。各行の合計は 100.00（再計算済み）。太字は最頻、下線は 2 番目の予測と表題にあるが、原本の強調位置は表のテキストからは判別していない。本文の読み: HiDream は主に FLUX.2 (93.34%)、FLUX.2 は HiDream (58.29%) と HunyuanImage (31.28%)、HunyuanImage は FLUX.2 (49.37%) と HiDream (48.49%) に二分、Qwen-Image は最頻で HiDream (76.88%) (p.7)。）

**Table 9: 実 ImageNet 画像に対する、表現レベルごとの平均予測ソース確率（%）。各行は該当表現で学習したソース分類器が出した確率の平均**

| Representation | HiDream | FLUX.2 | HunyuanImage | Qwen-Image |
|---|---|---|---|---|
| Original | 7.37 | 89.16 | 1.90 | 1.56 |
| Handcrafted feature | 47.09 | 42.12 | 1.41 | 9.38 |
| Segmentation mask | 21.66 | 21.48 | 30.48 | 26.38 |
| Depth map | 26.53 | 36.87 | 14.15 | 22.45 |
| Albedo map | 26.68 | 54.69 | 10.12 | 8.51 |
| Caption(style) | 20.88 | 36.11 | 13.63 | 29.37 |
| Caption(background) | 13.22 | 39.55 | 16.19 | 31.04 |

（p.7, Table 9。行合計は再計算で 99.99〜100.00（Original と Caption(style) が 99.99、他は 100.00）。実画像 10,000 枚。マスク分類器だけは 7,653 枚が対象 (p.13)。本文: RGB 分類器は FLUX.2 (89.16%) に偏り、手作り特徴分類器は HiDream (47.09%) に次いで FLUX.2 (42.12%)、マスクは分散し HunyuanImage が 30.48%、深度・アルベド・スタイルキャプション・背景キャプションは FLUX.2 を最も高く予測する (p.7)。）

### Ablation・分析

**1. 識別性が持続する条件** (p.3-4, p.13)

- 訓練枚数: 1 モデルあたりの訓練枚数を増やすほど held-out 精度は着実に上がり、1 モデルあたり 10 枚でも非自明な精度（ResNet-50 で 60.96%）が出る (p.3, Fig. 3)。図の横軸は 10・100・1k・3.2k 枚。曲線の個別値は本文に無く、読み取った値は記載しない。
- 劣化: 中程度の設定ではほぼ完全。最も強い設定でもチャンスを大きく上回る。ノイズ混合重み 0.8 で 97.99%、解像度 2×2 で 84.74% (p.4, Table 3)。
- パッチシャッフル: 32×32 パッチで 99.43%、8×8 パッチで 92.49% に下がる。大域的な空間構成を壊しても局所統計は強い手がかりで、より局所的にシャッフルすると有用な構造が失われる (p.13)。
- VAE 再構成: 同じ既製 VAE で全画像を符号化・復号しても [[wiki/concepts/stable-diffusion|Stable Diffusion]] VAE と Qwen-Image VAE のどちらも 100.00%。共有する学習済み再構成ボトルネックを通っても信号が残り、最終段のデコーダのアーチファクトだけでは説明できない (p.13-14)。
- OOD プロンプト: Winoground（複数実体の合成関係）に対しても ResNet-50 は 98.94% (p.4, Fig. 4)。

**Table A3: 劣化・変換の全掃引（ResNet-50、同じ変換を訓練・評価に適用、%）**

| Corruption | Setting | Acc. |
|---|---|---|
| None | - | 100.00 |
| Color jittering | Strength: 1.0 | 100.00 |
| Color jittering | Strength: 2.0 | 99.94 |
| Gaussian blur | Radius: 1.0 | 100.00 |
| Gaussian blur | Radius: 2.0 | 100.00 |
| Gaussian blur | Radius: 4.0 | 100.00 |
| Gaussian blur | Radius: 8.0 | 100.00 |
| Gaussian noise | Blending weight: 0.2 | 100.00 |
| Gaussian noise | Blending weight: 0.4 | 99.91 |
| Gaussian noise | Blending weight: 0.6 | 99.59 |
| Gaussian noise | Blending weight: 0.8 | 97.99 |
| Low resolution | Resolution: 64×64 | 100.00 |
| Low resolution | Resolution: 32×32 | 100.00 |
| Low resolution | Resolution: 16×16 | 99.94 |
| Low resolution | Resolution: 8×8 | 99.21 |
| Low resolution | Resolution: 4×4 | 95.60 |
| Low resolution | Resolution: 2×2 | 84.74 |
| Patch shuffle | Patch size: 32×32 | 99.43 |
| Patch shuffle | Patch size: 16×16 | 97.02 |
| Patch shuffle | Patch size: 8×8 | 92.49 |
| Reconstruction | SD-VAE | 100.00 |
| Reconstruction | Qwen-VAE | 100.00 |

（p.13, Table A3。ガウシアンブラーは Pillow の GaussianBlur フィルタで、パラメータは半径（ピクセル）のみ (p.14)。）

**2. 分類器ごとの混同行列**（ImageNet 派生 held-out、行正規化 %）(p.12, Fig. A2)

| 分類器 | 真のソース | →HiDream | →FLUX.2 | →Hunyuan | →Qwen |
|---|---|---|---|---|---|
| (a) ResNet-50 | HiDream | 100.00 | 0.00 | 0.00 | 0.00 |
| | FLUX.2 | 0.00 | 100.00 | 0.00 | 0.00 |
| | Hunyuan | 0.00 | 0.00 | 100.00 | 0.00 |
| | Qwen | 0.00 | 0.00 | 0.00 | 100.00 |
| (b) 2 層 CNN | HiDream | 98.99 | 0.63 | 0.00 | 0.38 |
| | FLUX.2 | 1.26 | 97.74 | 0.50 | 0.50 |
| | Hunyuan | 0.25 | 0.50 | 99.12 | 0.13 |
| | Qwen | 0.00 | 0.63 | 0.00 | 99.37 |
| (c) DINOv2 線形 | HiDream | 89.20 | 5.53 | 3.02 | 2.26 |
| | FLUX.2 | 6.66 | 86.31 | 4.90 | 2.14 |
| | Hunyuan | 1.51 | 8.17 | 89.45 | 0.88 |
| | Qwen | 6.28 | 2.26 | 2.26 | 89.20 |
| (d) CLIP 線形 | HiDream | 97.36 | 1.76 | 0.00 | 0.88 |
| | FLUX.2 | 0.63 | 96.11 | 1.13 | 2.14 |
| | Hunyuan | 0.00 | 16.21 | 82.91 | 0.88 |
| | Qwen | 1.51 | 9.05 | 2.76 | 86.68 |

- 著者の読み: エンドツーエンドの 2 つの CNN は強い対角になり、2 層 CNN の残りの誤りは FLUX.2 を HiDream と誤判定するものに集中する。凍結した DINOv2 と CLIP の線形分類器はチャンス 25% を大きく上回るが混同が広い。DINOv2 は FLUX.2 を HiDream と混同することが最も多く、CLIP は複数ソースの画像を FLUX.2 に割り当てる。ソースの同一性はエンドツーエンドの視覚分類器で最も読み取りやすく、凍結した意味特徴の信号は弱い (p.13)。

**3. 低レベル特徴の分析** (p.4-5, p.16-19)

- 手作り特徴バンク全体の MLP は ID で 99.84%、OOD で 98.55%。OOD は ResNet-50 の 98.94% に近い (p.4)。
- texture の 38 特徴だけで ID 99.76%・OOD 99.07%。texture を置換するとフルバンクの精度は 89.51% と 88.46% に下がり、全カテゴリ中で最大の低下（両セットで約 10 ポイント）。frequency（99.67%）と residual and noise（99.33%）も単独では情報量が高いが、置換による低下は小さく、最大でも 5.1 ポイント (p.4-5)。
- texture の内訳: GLCM 統計 8 個（Haralick ら 1973）、uniform LBP ヒストグラム 2 つ（Ojala ら 2002、(P,R)=(8,1) と (16,2)）、局所エントロピー統計 (p.5)。
- 3,200 枚ずつのテストセットで texture 特徴の t-SNE（Van der Maaten and Hinton 2008）を共同埋め込みすると、明瞭なモデル依存の構造が見え、2 つのプロンプト分布で保たれる (p.5, Fig. 5)。texture は 4 ソース全てを両ドメインで分離する唯一のカテゴリで、frequency と residual-and-noise は ImageNet 派生で部分的な構造を保つが複数ソースが大きく重なり、Winoground で重なりが増す。tone・color・edge and sharpness・spatial organization は広く重なり 4 つのクラスタにならない (p.17, p.19, Fig. A4)。
- t-SNE は標準化した特徴に直接適用（PCA 前処理なし）。ID と OOD のバランスしたサブセットに単一の共同埋め込みを当て、2 ドメインを同じ座標で別々に表示する (p.17, p.19)。
- カテゴリ別の混同行列（ImageNet 派生 held-out、3 シードの混同数を合算、行正規化 %）(p.16, Fig. A3):

| カテゴリ | 真のソース | →HiDream | →FLUX.2 | →Hunyuan | →Qwen |
|---|---|---|---|---|---|
| (a) All features | HiDream | 99.58 | 0.42 | 0.00 | 0.00 |
| | FLUX.2 | 0.12 | 99.79 | 0.00 | 0.08 |
| | Hunyuan | 0.00 | 0.00 | 100.00 | 0.00 |
| | Qwen | 0.00 | 0.00 | 0.00 | 100.00 |
| (b) Tone only | HiDream | 85.83 | 6.08 | 0.92 | 7.17 |
| | FLUX.2 | 1.92 | 92.88 | 1.46 | 3.75 |
| | Hunyuan | 0.62 | 2.79 | 89.29 | 7.29 |
| | Qwen | 1.54 | 0.33 | 1.04 | 97.08 |
| (c) Color only | HiDream | 88.04 | 10.29 | 0.12 | 1.54 |
| | FLUX.2 | 3.17 | 93.25 | 1.83 | 1.75 |
| | Hunyuan | 0.00 | 2.54 | 93.88 | 3.58 |
| | Qwen | 0.33 | 0.71 | 1.00 | 97.96 |
| (d) Texture only | HiDream | 100.00 | 0.00 | 0.00 | 0.00 |
| | FLUX.2 | 0.12 | 99.75 | 0.00 | 0.12 |
| | Hunyuan | 0.00 | 0.50 | 99.38 | 0.12 |
| | Qwen | 0.00 | 0.08 | 0.00 | 99.92 |
| (e) Edge and sharpness only | HiDream | 98.88 | 0.42 | 0.04 | 0.67 |
| | FLUX.2 | 0.54 | 87.75 | 1.71 | 10.00 |
| | Hunyuan | 0.00 | 4.04 | 94.29 | 1.67 |
| | Qwen | 0.54 | 2.75 | 0.00 | 96.71 |
| (f) Frequency only | HiDream | 99.96 | 0.00 | 0.00 | 0.04 |
| | FLUX.2 | 0.17 | 99.83 | 0.00 | 0.00 |
| | Hunyuan | 0.00 | 0.67 | 99.33 | 0.00 |
| | Qwen | 0.04 | 0.42 | 0.00 | 99.54 |
| (g) Spatial organization only | HiDream | 98.79 | 0.04 | 0.00 | 1.17 |
| | FLUX.2 | 0.96 | 91.71 | 4.54 | 2.79 |
| | Hunyuan | 0.08 | 6.83 | 91.75 | 1.33 |
| | Qwen | 0.46 | 0.83 | 0.17 | 98.54 |
| (h) Residual and noise only | HiDream | 99.88 | 0.12 | 0.00 | 0.00 |
| | FLUX.2 | 0.04 | 99.79 | 0.17 | 0.00 |
| | Hunyuan | 0.00 | 1.92 | 98.08 | 0.00 |
| | Qwen | 0.00 | 0.42 | 0.00 | 99.58 |

- 著者の読み: 全バンクは ID で 99.84%、texture・frequency・residual and noise 単独で 99.76%・99.67%・99.33%。tone・color・edge and sharpness・spatial organization は 91.27〜95.20%。クラス別の性能はカテゴリによって異なり、HiDream の再現率は edge and sharpness (98.88%) と spatial organization (98.79%) で最も高い（3 シードで混同数をプールして計算）。複数のカテゴリが独立に強いソース情報を保持する (p.18)。

**Texture の構成統計（プロンプト中心化 z スコア）** (p.19-20)

- 各特徴を、マッチしたシード・プロンプト群ごとに 4 ソース間で中心化し、各プロンプトの 4 シードをソースごとに平均する。プロンプト内容に共通する成分を除き、ソース固有の系統的なオフセットを強調するための処理 (p.19)。

**Fig. A5: GLCM 統計のソース別平均プロンプト中心化 z スコア**

(a) ImageNet 派生セット

| Source | Ctr.μ | Ctr.σ | Eng.μ | Eng.σ | Corr.μ | Corr.σ | Hom.μ | Hom.σ |
|---|---|---|---|---|---|---|---|---|
| HiDream | 1.53 | 1.57 | -0.61 | -0.51 | -0.93 | 0.98 | -1.24 | 0.41 |
| FLUX.2 | -0.29 | -0.17 | 0.20 | 0.19 | 0.41 | -0.25 | 0.40 | 0.05 |
| Hunyuan | -0.71 | -0.75 | -0.02 | 0.07 | 0.55 | -0.59 | 0.51 | -0.12 |
| Qwen | -0.54 | -0.64 | 0.43 | 0.25 | -0.03 | -0.14 | 0.33 | -0.35 |

(b) Winoground 派生セット

| Source | Ctr.μ | Ctr.σ | Eng.μ | Eng.σ | Corr.μ | Corr.σ | Hom.μ | Hom.σ |
|---|---|---|---|---|---|---|---|---|
| HiDream | 0.54 | 0.52 | -0.33 | -0.00 | -0.27 | 0.25 | -0.59 | 0.34 |
| FLUX.2 | 0.06 | 0.15 | 0.27 | -0.19 | 0.07 | 0.02 | 0.32 | -0.10 |
| Hunyuan | -0.48 | -0.51 | -0.18 | 0.07 | 0.30 | -0.30 | 0.27 | -0.06 |
| Qwen | -0.11 | -0.16 | 0.24 | 0.12 | -0.09 | 0.03 | -0.01 | -0.18 |

（p.19, Fig. A5。Ctr=contrast、Eng=energy、Corr=correlation、Hom=homogeneity、μ=平均、σ=標準偏差。カラースケールは ±1.60 程度。）

- 著者の読み: HiDream と HunyuanImage はいくつかの contrast・energy 系統計で逆方向に位置し、FLUX.2 と Qwen-Image は correlation・homogeneity のオフセットが異なる。大きさは ImageNet と Winoground で変わるが符号付きプロファイルは両ドメインで見え、GLCM が捉える信号は単一の「コントラスト」や「滑らかさ」の概念に還元できない (p.19-20)。
- 局所エントロピー（Fig. A6）: HiDream の局所エントロピー平均はいずれのドメインでも 4 ソース平均より高く、平均プロンプト中心化 z スコアは ImageNet で +0.765、Winoground で +0.227。標準偏差は ImageNet で平均より低く（-0.343）、Winoground で平均に近い（-0.022）。Qwen-Image もいずれのドメインでもエントロピー平均が正、標準偏差が負のオフセット (p.19)。
- uniform LBP（Fig. A7）: (P,R)=(8,1) と (16,2) のどちらでも、4 モデルは特定のパターンビンに系統的に異なる確率質量を割り当て、最大の偏りは少数のビンに集中する。HiDream と FLUX.2 の目立つプロファイルを含むいくつかの顕著なオフセットは、振幅は変わっても Winoground のプロンプトシフト後も残る。Fig. A7 の棒は、プロンプトごとのビン確率の（4 ソース平均との）差の平均（パーセンテージポイント）で、ビンは上から下へ (8,1) が 0-9、(16,2) が 0-17、最終ビンは非 uniform パターン (p.19-20)。GLCM・局所エントロピー・LBP を合わせると、texture ベースの識別は 1 つのスカラー統計ではなく複数の局所構造に依存する (p.20)。

**4. 中レベル表現の分析** (p.5-6, p.21-22)

- 表現の順序: アルベド > 深度 > セグメンテーションマスクで、全分類器・両プロンプト分布で一貫 (p.22, Table A7)。ResNet-50 が各表現で最良。

**Table A7: 中レベル表現 × 分類器アーキテクチャ（%、チャンス 25%）**

| Representation | Classifier | Acc.(ID) | Acc.(OOD) |
|---|---|---|---|
| Segmentation mask | ResNet-50 | 59.50 | 46.73 |
| Segmentation mask | Two-layer CNN | 56.78 | 42.29 |
| Segmentation mask | DINOv2 ViT-B/14 | 50.46 | 36.17 |
| Segmentation mask | CLIP ViT-B/32 | 44.56 | 32.46 |
| Depth map | ResNet-50 | 87.72 | 70.50 |
| Depth map | Two-layer CNN | 76.66 | 56.67 |
| Depth map | DINOv2 ViT-B/14 | 69.22 | 56.22 |
| Depth map | CLIP ViT-B/32 | 60.96 | 45.95 |
| Albedo map | ResNet-50 | 99.75 | 97.73 |
| Albedo map | Two-layer CNN | 95.41 | 88.58 |
| Albedo map | DINOv2 ViT-B/14 | 86.81 | 80.41 |
| Albedo map | CLIP ViT-B/32 | 81.66 | 72.08 |

（p.22, Table A7。ID は ImageNet 派生、OOD は Winoground 派生で、ターゲットドメインでの学習なし。）

- OOD でアルベドは ResNet-50 で 97.73%、凍結 CLIP の線形分類器でも 72.08% と高い (p.22)。
- 中レベル表現の混同行列（ResNet-50、行正規化 %、ImageNet 派生 held-out）(p.21, Fig. A8):

| 表現 | 真のソース | →HiDream | →FLUX.2 | →Hunyuan | →Qwen |
|---|---|---|---|---|---|
| (a) Original image | HiDream | 100.00 | 0.00 | 0.00 | 0.00 |
| | FLUX.2 | 0.00 | 100.00 | 0.00 | 0.00 |
| | Hunyuan | 0.00 | 0.00 | 100.00 | 0.00 |
| | Qwen | 0.00 | 0.00 | 0.00 | 100.00 |
| (b) Segmentation mask | HiDream | 63.47 | 14.94 | 15.31 | 6.27 |
| | FLUX.2 | 19.37 | 50.00 | 21.22 | 9.41 |
| | Hunyuan | 24.17 | 12.73 | 53.32 | 9.78 |
| | Qwen | 7.93 | 9.04 | 11.81 | 71.22 |
| (c) Depth map | HiDream | 90.20 | 6.03 | 1.51 | 2.26 |
| | FLUX.2 | 7.04 | 80.90 | 5.90 | 6.16 |
| | Hunyuan | 3.64 | 3.77 | 90.95 | 1.63 |
| | Qwen | 4.15 | 3.77 | 3.27 | 88.82 |
| (d) Albedo map | HiDream | 99.75 | 0.25 | 0.00 | 0.00 |
| | FLUX.2 | 0.13 | 99.62 | 0.00 | 0.25 |
| | Hunyuan | 0.00 | 0.25 | 99.62 | 0.13 |
| | Qwen | 0.00 | 0.00 | 0.00 | 100.00 |

- 著者の読み: RGB は ID で 100.00%。アルベドは 3,200 枚中 8 枚の誤分類で 99.75%、深度は 87.72%。セグメンテーションマスクは保持された ID 画像 2,168 枚で 59.50% で、Qwen-Image のクラス別再現率が最高 (p.22)。物体レイアウト・幾何・推定された表面の見え方のそれぞれにソース情報がある。
- 平均レイアウト（Fig. 6）: 平均した符号付き距離マップ（画素単位）はモデルごとに目に見えて異なり、Qwen-Image は他のモデルより大幅に大きな平均物体を描く (p.5)。
- 幾何（Fig. 7）: モデルごとに物体の深度範囲（各画像の 5 と 95 パーセンタイル）が異なる。MoGe-2 が推定した焦点距離では、HunyuanImage の焦点距離が目立って短く（画角が広い）、物体が深度では近いのに画像内では小さいことを説明する。HunyuanImage は最も近い物体と最も短い焦点距離の組み合わせ (p.5-6)。
- 外観（Fig. 8）: アルベド地図の細スケール変動比の中央値は Qwen-Image が最高 0.253、HiDream 0.190、FLUX.2 0.188、HunyuanImage は中間の 0.211。HiDream と FLUX.2 はより空間的に一貫したアルベド領域を持つ (p.5-6)。

**5. 高レベル（キャプション）の分析** (p.6, p.22-24)

- キャプション分類は全キャプショナー・両プロンプト・ID/OOD でチャンスを大きく上回る (p.6, Table 6)。
- キャプション分類の混同行列（ImageNet 派生 held-out、TF-IDF 単語 + 文字、行正規化 %）(p.24, Fig. A9):

| キャプショナー・プロンプト | 真のソース | →HiDream | →FLUX.2 | →Hunyuan | →Qwen |
|---|---|---|---|---|---|
| (a) Qwen3-VL-8B, style | HiDream | 66.00 | 9.88 | 6.75 | 17.38 |
| | FLUX.2 | 12.62 | 52.25 | 21.00 | 14.12 |
| | Hunyuan | 14.00 | 10.38 | 61.38 | 14.25 |
| | Qwen | 7.88 | 5.50 | 3.75 | 82.88 |
| (b) Qwen3-VL-8B, background | HiDream | 69.00 | 9.88 | 5.00 | 16.12 |
| | FLUX.2 | 5.25 | 57.38 | 16.88 | 20.50 |
| | Hunyuan | 2.62 | 9.25 | 73.62 | 14.50 |
| | Qwen | 2.50 | 5.38 | 7.62 | 84.50 |
| (c) InternVL3.5-8B, style | HiDream | 70.38 | 7.50 | 5.88 | 16.25 |
| | FLUX.2 | 6.62 | 53.12 | 23.12 | 17.12 |
| | Hunyuan | 7.50 | 15.12 | 59.88 | 17.50 |
| | Qwen | 5.75 | 5.75 | 7.62 | 80.88 |
| (d) InternVL3.5-8B, background | HiDream | 71.50 | 6.88 | 6.12 | 15.50 |
| | FLUX.2 | 5.38 | 57.88 | 19.12 | 17.62 |
| | Hunyuan | 3.25 | 11.50 | 70.62 | 14.62 |
| | Qwen | 2.50 | 5.75 | 8.00 | 83.75 |
| (e) GLM-4.1V-9B, style | HiDream | 67.62 | 11.62 | 4.75 | 16.00 |
| | FLUX.2 | 7.25 | 64.00 | 15.50 | 13.25 |
| | Hunyuan | 7.75 | 13.38 | 65.62 | 13.25 |
| | Qwen | 4.88 | 11.50 | 5.75 | 77.88 |
| (f) GLM-4.1V-9B, background | HiDream | 70.12 | 7.00 | 5.25 | 17.62 |
| | FLUX.2 | 3.00 | 55.12 | 19.00 | 22.88 |
| | Hunyuan | 3.38 | 8.25 | 75.12 | 13.25 |
| | Qwen | 3.25 | 5.12 | 4.88 | 86.75 |

- 著者の読み: 6 つの行列はすべて対角が優勢。ID テストでスタイル・背景の精度は Qwen3-VL が 65.62%・71.12%、InternVL3.5 が 66.06%・70.94%、GLM-4.1V が 68.78%・71.78%、背景記述の方が全キャプショナーで高い。6 条件を通じて Qwen-Image の再現率が最高（77.88〜86.75%）、FLUX.2 が最低（52.25〜64.00%）。FLUX.2 の最大の非対角は 4 条件で HunyuanImage への割り当て、2 条件で Qwen-Image への割り当てで、支配的な混同方向はキャプショナーとプロンプトで変わる (p.23)。
- スタイル記述のモデル固有の好み（Table A8）。表題は「スタイル記述に対する単語レベル TF-IDF ロジスティック回帰の上位 5 つの予測 n-gram。3 つの行ブロックは上から Qwen3-VL-8B、InternVL3.5-8B、GLM-4.1V-9B。太字は 3 キャプショナー全てで同じソースの上位語に入る unigram」:

| ブロック | 順位 | HiDream | FLUX.2 | HunyuanImage | Qwen-Image |
|---|---|---|---|---|---|
| Qwen3-VL-8B | 1 | soft natural | **smooth** | hazy | **dark** |
| Qwen3-VL-8B | 2 | window | minimalist | dusty | **green** |
| Qwen3-VL-8B | 3 | brick | overcast | **dreamy** | moody |
| Qwen3-VL-8B | 4 | natural light | golden | bokeh | damp |
| Qwen3-VL-8B | 5 | naturalistic | clean | dust | verdant |
| InternVL3.5-8B | 1 | background of | image features | warm | **dark** |
| InternVL3.5-8B | 2 | wooden | minimalist | **dreamy** | **green** |
| InternVL3.5-8B | 3 | window | simple | sunlight | **green** background |
| InternVL3.5-8B | 4 | lush | features | warm soft | against **dark** |
| InternVL3.5-8B | 5 | greenery | **smooth** | gentle | muted |
| GLM-4.1V-9B | 1 | natural and | has warm | **dreamy** | moody |
| GLM-4.1V-9B | 2 | lush | **smooth** | dusty | has moody |
| GLM-4.1V-9B | 3 | homey | warm soft | sunlit | **green** |
| GLM-4.1V-9B | 4 | cozy | clean | warm | intimate |
| GLM-4.1V-9B | 5 | brick | overcast | hazy | **dark** |

（p.26, Table A8。OCR は語の並びがブロック内で入れ替わっていたため、原本のページ画像と pdftotext の位置情報から再構成。太字位置は画像から転記。）

- 著者の読み: 3 つのキャプショナーで再現する関連は、FLUX.2 が smooth、HunyuanImage が dreamy、Qwen-Image が dark と green。HiDream の上位 5 語はキャプショナーで変わり、soft natural・window・brick・lush・homey・cozy などを含む。係数は予測上の関連であり因果的に解釈してはならず、一致の度合いはモデルとキャプショナーに依存する (p.23)。
- 背景（Table 7）で 3 キャプショナー共通して現れるのは、HiDream が window と brick、FLUX.2 が warm、HunyuanImage が sunlit、Qwen-Image が dark と green (p.6)。
- キャプション例（Table A9, p.28）: Qwen3-VL・InternVL3.5・GLM-4.1V が背景プロンプトとスタイルプロンプトで出力した文を、保存した実験出力から句読点の体裁だけ正規化して掲載している（例: Qwen3-VL の背景は out-of-focus green foliage と pinkish-purple flowers の庭風の設定、InternVL3.5 の背景は砂の海底の水中、GLM-4.1V の背景は薄暗い屋外のイベントの群衆と霞）。画像は掲載されているが、本ページでは文のみ要約する。

**6. 人間実験の統計分析** (p.14-15)

- ヒントの効果の検定: 被験者ごとの本試行 10 問の平均精度を 1 観測とし、モデルペア×対応付けのブロックごとにヒントあり/なしのラベルを独立に置換する両側層別置換検定（50,000 回、各ブロックの条件別の人数は保持）。観測差 9.03 ポイント（ヒントあり 71.64% 対なし 62.61%）で p<0.001。
- 層別ノンパラメトリック・ブートストラップ（モデルペア×対応付け×条件のセル内で被験者を再標本化、50,000 回）の差の 95% 信頼区間は [4.76, 13.25] ポイント。
- 試行レベルのロバストネス: 1,300 件の二値の本試行回答にベイズ混合効果ロジスティック回帰（固定効果: ヒント条件・モデルペア・対応付け・中心化した試行インデックス、変量切片: 被験者・問い合わせ画像。固定効果に弱情報の N(0, 5²)、対数変量効果標準偏差に N(0, 1) の事前分布）を当てはめ、ヒントのオッズ比は 1.51、95% 信用区間 [1.25, 1.82]。
- 除外規則への頑健性: 注意チェック 2 つともを誤った被験者だけを除くと 149 人（ヒントあり 73・なし 76）で差は 8.45 ポイント（層別置換検定 p<0.001）、150 件すべてを含めると（ヒントあり 73・なし 77）8.61 ポイント（p<0.001）。

**Table A5: ペア別のヒント効果（ヒントありの平均精度 − なしの平均精度、ポイント）**

| Model pair | n（no-hint/hint） | Effect |
|---|---|---|
| FLUX.2–HiDream | 17/11 | 9.57 |
| FLUX.2–HunyuanImage | 10/9 | 12.11 |
| FLUX.2–Qwen-Image | 10/10 | 5.00 |
| HiDream–HunyuanImage | 11/10 | 10.00 |
| HiDream–Qwen-Image | 11/10 | 10.55 |
| HunyuanImage–Qwen-Image | 10/11 | -0.82 |

（p.14, Table A5。6 ペア中 5 つで正。n の合計は no-hint 69・hint 61 で本文と一致（再計算済み）。）

**7. FLUX.2 の生成設定への頑健性** (p.13)

- FLUX.2 を推論ステップ数 s と distilled guidance g の 5 設定で評価。同じ 200 の ImageNet 派生評価プロンプトとシード 42・66・222・999 で 1 設定 800 枚（1024×1024）。各 FLUX.2 のバッチを、本実験の凍結した 4 択 ResNet-50 で他の 3 生成器とともに評価する。

**Table A1: FLUX.2 の生成設定別の帰属（凍結した 4 択 ResNet-50、1 設定 FLUX.2 800 枚。Overall には HiDream-O1 Dev・HunyuanImage-3.0・Qwen-Image-2512 のマッチした各 800 枚も含む）**

| Setting (s,g) | FLUX.2-dev (FLUX.2) recall | Overall acc. |
|---|---|---|
| (50,4) | 99.75 | 99.94 |
| (25,4) | 99.87 | 99.97 |
| (75,4) | 99.87 | 99.97 |
| (50,2) | 99.75 | 99.94 |
| (50,6) | 99.87 | 99.97 |

（p.13, Table A1。s は推論ステップ数、g は distilled guidance。）

- CLIP 特徴での分布比較: 単位正規化した凍結 CLIP ViT-B/32 特徴で、重心距離（群平均間のユークリッド距離）とガウスカーネル MMD²（帯域幅 σ=1）を比較。新たに生成した FLUX.2 (50,4) のバッチを基準に、4 つの設定バリアントは 3 つの他の生成器より差が小さい。

**Table A2: FLUX.2 内および生成器間の CLIP 距離（基準は新規生成の FLUX.2 (50,4)。各群は 800 枚でプロンプトと生成シードをマッチ。小さいほど近い）**

| Comparison | Centroid | MMD² |
|---|---|---|
| FLUX.2(25,4) | 0.0148 | 0.000167 |
| FLUX.2(75,4) | 0.0076 | 0.000045 |
| FLUX.2(50,2) | 0.0248 | 0.000469 |
| FLUX.2(50,6) | 0.0136 | 0.000144 |
| HiDream | 0.1688 | 0.021128 |
| HunyuanImage | 0.1587 | 0.018803 |
| Qwen-Image | 0.1722 | 0.022227 |

（p.13, Table A2。）

**8. クローズドソースモデルへの拡張** (p.14)

- GPT-Image-2.5 Sunburst と Qwen-Image-3.0-Pro は公式 API、Gemini Nano Banana 2.1 と Grok Imagine Image 2.0 は Poe 経由。元のクラスプロンプトを再利用し、ネイティブ 1024×1024 の出力を収集。GPT の品質は high、Grok の品質は medium、Qwen はプロンプト拡張と可視ウォーターマークを無効化。
- 4 サービスすべてで出力が成功した 197 カテゴリを保持し、ソース×カテゴリごとに 1 枚。固定のランダム分割で 157 カテゴリを訓練・40 カテゴリを検証（全ソース共通）。分類器は 100 エポック、ゼロから学習し、特徴の正規化は訓練画像で fit。8 択への拡張では、各カテゴリに主要オープンソース 4 生成器（HiDream を含む）からシード 42 の 1 枚ずつを追加。

**Table A4: API 生成画像の帰属（検証精度 %、学習シード 42・43・44 の最終エポックの平均 ± 標本標準偏差）。4 択は 4 つの API サービス、8 択は主要オープンソース 4 生成器を追加。各ソースは訓練 157 枚・検証 40 枚（カテゴリは互いに素）。ResNet-50 はランダム初期化**

| Task | Classifier | Acc. |
|---|---|---|
| Four-way | ResNet-50 | 69.58 ± 3.66 |
| Four-way | Full MLP (225D) | 97.92 ± 0.36 |
| Four-way | Texture MLP (38D) | 98.33 ± 0.36 |
| Eight-way | Texture MLP (38D) | 97.29 ± 0.18 |

（p.14, Table A4。データ量が少ない 157 枚/ソースの設定では ResNet-50 の 69.58% より手作り特徴 MLP の方が高い。著者は、4 択・8 択の両方で texture ベースの帰属が強いと述べ、ネイティブ API 出力にも証拠を拡張できるとする。）

**9. 応用の主結果の要約** (p.7)

- ヒントが人間の判断を導く: 参加者 61 人の新規サンプルで、全問に "Please focus on comparing the images in terms of style, texture, and background." を足しただけで平均精度が 62.61% から 71.64% に上がる（9.03 ポイント、p<0.001、5/6 ペアで正）。ヒントは低レベル（texture）と高レベル（style・background）の知見を要約したもの。
- モデル間類似度（Table 8）と実画像類似度（Table 9）は上記の表。leave-one-source-out の予測は、未知のソースが残り 3 ソースで学習した分類器にどう分割されるかを表す。
- 匿名評価へのリスク: 人手選好評価（Text-to-Image Arena）で識別情報を隠しても画像自体がソースを露呈しうるため、学習済み分類器で生成元を推定して特定アイデンティティに投票/反対投票できる可能性がある。ただし本論文の人間実験が検証したのは、特徴に関するヒントが人間のソース同定を改善するかであり、アリーナ攻撃の実証ではない (p.7)。

### 制約・限界・失敗ケース

論文が Sec. G で認めている限界 (p.25-26):

- 範囲: 4 つのオープンソース最先端 T2I モデル、2 つの英語プロンプト群、モデルごとに 1 つの既定生成設定に意図的に限定。したがって名簿内の閉集合の識別性は強く示せるが、独自（プロプライエタリ）モデルや将来のチェックポイントへの帰属は保証されない。
- 因果の切り分けができない: 各ソースのラベルはモデルの重み・アーキテクチャ・学習データ・サンプラー・デコーダ・モデル固有の後処理をまとめて反映する。示せるのは製品レベルの視覚的イディオシンクラシーで、特定の構成要素への因果的な局在化はできない。
- 今後の課題: チェックポイント・モデルファミリー・サンプラー・ガイダンススケール・推論ステップ・解像度・共有のデコードパイプラインをまたぐ対照比較、オープンセットと継続的に更新される名簿への評価拡張。
- 中レベルの地図と高レベルの記述は事前学習済みのセグメンテーション・深度・逆レンダリング・キャプションモデルによる推定で、それらのバイアスや誤りを引き継ぎうる。別の抽出器・人手アノテーション・特定した視覚的性質への直接介入による再現が、安定した生成器の挙動と計測アーチファクトの切り分けに役立つ。
- 係数の解釈: 語の係数は予測上の関連にすぎず因果ではなく、4 ソースの名簿内での関連 (p.6, p.23)。
- 人間実験の位置づけ: アリーナ攻撃の経験的テストではない (p.7)。

読み取れる設計上の注意（本ページ作成者の整理。論文が明示している点を超えない範囲）:

- 検証分割がなく、チェックポイントは訓練精度が最高のものを選ぶ (p.11)。一方、手作り特徴 MLP は検証精度が最高のチェックポイントを保持すると記述され (p.18)、API 実験は最終エポックの検証精度を報告する (p.14)。付録内で選択基準の記述が揃っていない。
- 失敗・弱い条件: 2×2 の低解像度で 84.74%、8×8 パッチシャッフルで 92.49%、セグメンテーションマスクの OOD は 46.73%、凍結 DINOv2/CLIP は 88.54%・90.77% で ResNet-50 に劣る、API の 4 択では ResNet-50 が 69.58% (p.4, p.13, p.5, p.3, p.14)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 4 択の ResNet-50 精度（ID） | 100.00% | 4 モデル・held-out プロンプト・チャンス 25% | (p.3, Table 1) |
| 最難ペアの ResNet-50 精度 | 99.94% | HiDream 対 Qwen-Image | (p.3, Table 1) |
| 人間の 2 択平均精度（ヒントなし） | 62.61% | n=69・チャンス 50% | (p.3, Fig. 2) |
| ResNet-50 の 2 択平均（同じペア） | 99.99% | 6 ペア平均 | (p.3) |
| ヒントあり人間平均精度 | 71.64% | n=61 | (p.7, Fig. 9) |
| ヒントの効果 | +9.03 ポイント（95% CI [4.76, 13.25]、p<0.001） | 層別置換検定・ブートストラップ | (p.14, Sec. B.5) |
| ランダムラベルでの ResNet-50 | 26.41% | 4 択 | (p.3, Table 2) |
| OOD（Winoground）の ResNet-50 | 98.94% | ImageNet 派生で学習 | (p.4, Fig. 4) |
| 最強劣化での精度 | ノイズ 0.8 で 97.99%・2×2 で 84.74% | ResNet-50 | (p.4, Table 3) |
| パッチシャッフル | 99.43%（32×32）→ 92.49%（8×8） | ResNet-50 | (p.13, Table A3) |
| 手作り特徴 MLP（225 次元） | 99.84%（ID）/ 98.55%（OOD） | フルバンク | (p.4, Table 4) |
| texture 38 次元のみ | 99.76%（ID）/ 99.07%（OOD） | MLP | (p.4, Table 4) |
| texture 置換後のフルバンク | 89.51%（ID）/ 88.46%（OOD） | 最大低下 約 10 ポイント | (p.4, Table 4) |
| セグメンテーションマスク | 59.50%（ID）/ 46.73%（OOD） | ResNet-50 | (p.5, Table 5) |
| 深度マップ | 87.72%（ID）/ 70.50%（OOD） | ResNet-50 | (p.5, Table 5) |
| アルベドマップ | 99.75%（ID）/ 97.73%（OOD） | ResNet-50 | (p.5, Table 5) |
| スタイルキャプション最高 | 68.78%（GLM-4.1V・ID） | TF-IDF + ロジスティック回帰 | (p.6, Table 6) |
| 背景キャプション最高 | 71.78%（GLM-4.1V・ID） | 同上 | (p.6, Table 6) |
| 細スケール変動比の中央値 | Qwen-Image 0.253 / HunyuanImage 0.211 / HiDream 0.190 / FLUX.2 0.188 | アルベド地図 | (p.5, Fig. 8) |
| HiDream の FLUX.2 への割当 | 93.34% | leave-one-model-out | (p.7, Table 8) |
| 実画像に対する RGB 分類器 | FLUX.2 に 89.16% | 10,000 枚の実 ImageNet | (p.7, Table 9) |
| API 4 択の texture MLP | 98.33 ± 0.36% | 4 API サービス | (p.14, Table A4) |
| 8 択の texture MLP | 97.29 ± 0.18% | API 4 + OSS 4 | (p.14, Table A4) |
| 1 モデル 10 枚での ResNet-50 | 60.96% | 少数訓練 | (p.3, Fig. 3 の本文) |
| 手作り特徴の次元 | 225（texture 38） | 7 カテゴリ | (p.15, Table A6) |

## 未収録数値と理由

check_coverage.py の結果は、論文側 high 数値 45 件のうち未収録候補 0 件。意図的に載せていない数値の種類は次のとおり。

- 参考文献の年号・巻号・ページ・arXiv 番号（本文中の引用年 (Girish et al. 2021) など）: 研究内容ではないため。
- 謝辞の助成番号（2026ZD0222200、62376009、2025060902020304 など）: 研究内容ではないため。
- 著者所属の上付き番号: 研究内容ではないため。
- Fig. A4 の t-SNE、Fig. A6 の局所エントロピーのバイオリン、Fig. A7 の LBP ビン別バー、Fig. 5・6・7・8 の散布・分布・平均レイアウトの描画値、Fig. 2 のヒストグラムの個別カウント、Fig. 3 の曲線の個別値: 図中の値で、本文または印字された数値が無く、読み取れる範囲を超えるため（文中に明記された数値のみ収録）。
- 付録 Sec. C.2 の式 (A1)〜(A12) 中の係数（輝度係数 0.2126/0.7152/0.0722、ε=10^-12 など）は本文に主要値だけ収録し、定義式の再掲は省略（定理証明の式中係数に準じる扱い）。
- Table A9（p.28）のキャプション例文: 画像とセットの定性例で、数値ではなく例文のため要約のみ。

## What it changes in the wiki

- **T2I モデルの比較と評価**: 「同じ品質スコアのモデルでも画像空間の領域が異なる」という実証。人手選好評価アリーナの匿名性仮定への注意として threads / concepts に反映する候補。
- **生成画像の帰属・フィンガープリント**: 低レベル（texture 38 次元）で足りること、VAE 再構成後も信号が残ること、API 版にも拡張できることを、帰属・検出の概念ページに追記できる。
- **LLM のイディオシンクラシー**（Sun et al. 2025）の画像版として、分類課題を診断プローブにする方法論を既存のイディオシンクラシー関連ページとつなぐ。
- **VLM を計測器として使う**: キャプショナー 3 種の一致（FLUX.2 は smooth、HunyuanImage は dreamy、Qwen-Image は dark と green）は、VLM 記述が系統的な生成の好みを捉えることの傍証。
- 評価対象モデルは Qwen-Image 2512・HunyuanImage-3.0 など中華系を含み、モデルエンティティ側で「Arena のオープンソース上位 4（2026 年 6 月時点）」の記述を足せる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]

> Full text: [[raw/papers/Probing_Visual_Idiosyncrasies_in_Text_to_Image_Models]]
