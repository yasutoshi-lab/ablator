---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Demystifying_the_Autoresearch_Harness_How_Context_and_Skills_Shape_Self_Evolving_Agents.pdf
sidecar: raw/papers/Demystifying_the_Autoresearch_Harness_How_Context_and_Skills_Shape_Self_Evolving_Agents.md
tags: [paper, agent, autoresearch, context-management, agent-skills, memory, mle-bench, kernelbench]
confidence: high
---

# Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents

## Citation

- **タイトル**: Demystifying the Autoresearch Harness: How Context and Skills Shape Self-Evolving Agents
- **著者**: Kelvin Kiu-Wai Tam, Newt Hue-Nam K. Nguyen, Tianshi Zheng（以上 3 名は equal contribution。Tianshi Zheng は corresponding author）, Yunxiang Mo, Weihan Li, Zhongwei Xie, Chiu Yeung Tang, Jui-Yu Ho, Yangqiu Song（corresponding author）, Ginny Y. Wong, Simon See（p.1）。所属は香港科技大学（HKUST）、東京大学、国立台湾大学、[[wiki/entities/nvidia|NVIDIA]] AI Technology Center（p.1）
- **発表**: 2026-11（arXiv。venue 記載なし）
- **arXiv**: 2611.28244
- **URL**: https://arxiv.org/abs/2611.28244
- **OCR / 直読**: レイアウトモード OCR（GLM-OCR + PP-DocLayoutV3）を採用。要直読 8 ページ（p.2, 9, 10, 11, 24, 25, 26, 28）を PDF 原本のページ画像と pdftotext で照合。p.28 は OCR が画像扱いで落とした Promotion の事例ボックス（Tabular Playground）と Figure 9 のプロンプト本文を原本から補った。図中の数値（Figure 3/4/5/7/8）は原本の画像から読み取って転記した。

## Summary

自律的に実験を設計・実行・改良する autoresearch エージェントの「ハーネス」を、メモリ管理の観点から 1 要素ずつ切り分けて比較した統制研究である。ベースラインは「新しい履歴から 32K トークンに収まる分だけ残す」recency truncation で、コンテキスト管理 2 種（folding / compaction）とスキル管理 3 種（deletion / merging / promotion）を同一エージェント内で 1 つずつ差し替える（p.2-3）。MLE-Bench（10 コンペ）と KernelBench（50 問）、gpt-oss-120b・gpt-6-luna・gpt-6-sol の 6 設定で評価すると、folding は全 6 設定で最良で、平均 +8.6%（MLE-Bench の GNS は最大 +7.9%、KernelBench の幾何平均スピードアップは最大 +19.2%）だった（p.8, Table 1）。スキル管理では deletion が平均 +4.1% で最大、compaction は平均 +0.3% でほぼベースライン並みだった（p.8, Table 1）。この 2 つを組み合わせた MLEvolver は、gpt-6-sol・100 イテレーションの同一予算で、MLE-Bench Lite のメダル率 72.7%（16/22）、KernelBench Level 3 の fast$_1$ 94%（47/50）を達成し、AIDE・OpenEvolve を上回った（p.11, Figure 5）。

## Key claims

### 何が新しいか（核心）

- 既存のメモリ機構（ページング、要約、reflection、スキル蒸留など）は検索方策やプロンプト構造が異なる複合システムの中で評価されており、個別の寄与が分離できていなかった。本研究は「長期反復する自己改善ループ」という 1 つの共通ハーネスの中で、1 回に 1 コンポーネントだけを変える bottom-up の統制実験を行う点が新しい（p.2）。
- 主張は 3 点（p.13 Conclusion）。(1) folding は各試行を短い digest にして、コンテキスト予算内でより多くの実験履歴を保持できるため全設定で最良。(2) スキルは「保持する」ことも「能動的に管理する」ことも効き、管理方式の中では deletion が平均最大。(3) スキル管理の効果はバックボーンのスキル選択の癖に依存し、gpt-6-luna と gpt-6-sol は gpt-oss-120b より取得するスキルが少なく、防御的な助言を好むため、スキル管理の利得が小さい。
- 設計原則の要約: 履歴は「ローリング要約 1 本」より「試行ごとに個別にアクセスできる記録」の方が有効（p.1 Abstract）。スキルは「統合」や「常設ルール化」よりも「使われ続けないものを捨てる」方が平均して有効（p.1 Abstract）。
- 上記の 2 つの最良機構を足した MLEvolver が、同一推論予算で AIDE・OpenEvolve を上回る（p.1 Abstract, p.11, Figure 5）。

### 手法

**反復的な自己進化ループ（§3.1, p.5）**

- 各タスクは、スコアが付く進化イテレーションの列として解かれる。イテレーション t でエージェントは 3 つの operator から 1 つを選ぶ。`propose_new`（新しいアプローチを作る）、`refine_current`（現行ベスト解を改良する）、`debug_current`（現行解の失敗を直す）（p.5）。
- 次に skill picker がタスク固有のスキルライブラリから再利用可能なスキルを選ぶ。coder（コード生成役）はタスク記述、常設ルール、選ばれたスキル、過去の試行履歴の表現を受け取って次の解を出す。ベンチマークの evaluator が解を実行してタスク固有のフィードバックを返し、最後に skill writer がそのイテレーションの教訓を記録する。スキルを作るかどうかはエージェントの判断で、1 イテレーションで 0 個以上のスキルを要求できる（p.5）。
- 全構成で同じループを使う。履歴 $H_t=(a_0,\dots,a_{t-1})$ は、共通のシード解 $a_0$ と、以後の各試行 $a_i$（生成した解・評価フィードバック・付随する推論）からなる。coder への入力は $C_t=[T, R_t, K_t, \Phi(H_t)]$ で $|C_t|\le B$。T はタスク記述、$R_t$ は常設ルール集合、$K_t$ は picker が選んだスキル部分集合、$\Phi$ は構成ごとの履歴方策、**B=32,000 トークン**が固定のコンテキスト予算（p.5）。
- システムプロンプト群（付録 F, pp.28-32）は 6 構成で共有される。action selector（Figure 9）、skill picker（Figure 10）、code 実装（Figure 11）、skill 蒸留（Figure 12）が共通で、folding・compaction・merging・promotion は追加のプロンプトを持つ（p.28）。

**ベースライン: recency truncation（§3.2, p.5）**

- 履歴に割り当てられる予算を $B_H$（他のプロンプト要素を除いた残り）として、収まる最長の「新しい側の接尾辞」$(a_j,\dots,a_{t-1})$ を保持する（$j=\min\{k: |(a_k,\dots,a_{t-1})|\le B_H\}$）。超過分は古い順に捨て、捨てた試行は後から取り出せない。スキルライブラリはこの切り捨てとは独立で、picker に選ばれ得るスキルを蓄積し続ける（p.5）。

**コンテキスト管理（§3.3, pp.5-6）**

- **Folding**: summarizer $\sigma$ が各試行 $a_i$ を診断用の compact digest $\hat a_i=\sigma(a_i)$ に写像する。イテレーション t でエージェントは digest の列を受け取り、全文展開する試行の部分集合 $U_t$ を選ぶ。$\Phi_{fold}(H_t)=(\hat a_0,\dots,\hat a_{t-1})\oplus(a_i)_{i\in U_t}$。展開された試行は選択された優先度順に、履歴予算 $B_H$ に達するまで採用される。すべての試行が実行を通じて参照可能なので、関連度に基づいて過去の情報を取り戻せる（p.5-6）。
- **Compaction**: 実行中の要約 m と、最近の試行の尾部 $\tau$ を保持する。コーダーのコンテキストが設定された窓に達すると、前回の compaction 以降の履歴を、新しい尾部 $\tau$ と古い頭部 h に分け、頭部を要約に取り込む（$m\leftarrow S(m,h)$, $\Phi_{comp}(H_t)=m\oplus\tau$）。要約は「タスクの目的・重要な詳細・現在の作業状態」という固定構造に従う。folding と違い、個別の試行を後から選んで展開することはできない（p.6）。

**スキル管理（§3.4, p.6）**

- 各タスクは空のタスクローカルなスキルライブラリ $L_t$ を初期化し、アクティブなスキルは picker に選ばれたときだけ coder に届く。カタログの肥大と検索のオーバーヘッドを抑えるため、削除（pruning）、統合（consolidation）、昇格（elevation）の 3 方式を比較する（p.6）。
- **Deletion**: スキル k が連続して選ばれなかったイテレーション数を $u_k(t)$ として、削除しきい値を $\tau_d=5$ に設定する。生き残る集合は $\{k\in L_t: u_k(t)<\tau_d\}$ で、5 イテレーション連続で選ばれないスキルは取り除かれる。変更されるのは生きているスキルカタログだけで、試行履歴や常設ルールには触れない（p.6）。
- **Merging**: 新しく書かれたスキル $k'$ について、各スキルの埋め込み $e(k)$ から最近傍の既存スキル $k^*=\arg\max_{k\in L_t}\cos(e(k'),e(k))$ を求め、$\cos(e(k'),e(k^*))\ge\theta$（**θ=0.8**）なら 2 つを統合し、そうでなければ新規スキルとして追加する（p.6）。埋め込みには Qwen3-Embedding-0.6B を使う（p.7）。
- **Promotion**: 選ばれた再利用可能スキルを常設ルールに変換する。常設ルールは以後のすべての coder プロンプトに含まれ、picker による検索を要さない。promotion agent はスキルライブラリと利用統計を調べる。各スキルについて「選ばれた回数」と「新ベストを出したイテレーションに存在した回数」を観測し、昇格候補の部分集合 $N_t=\pi(L_t)$ を指名する。候補は少なくとも 1 回の改善に寄与したことを要求する許容性チェック A を通る必要がある。受理された候補は常設ルール集合に加わり、通常のスキルライブラリから外れる（$R_{t+1}=R_t\cup A(N_t)$, $L_{t+1}=L_t\setminus A(N_t)$）（p.6）。

**MLEvolver（§6, p.11-12）**

- 平均で各次元の最良だった folding（コンテキスト）と deletion（スキル）を組み合わせたハーネス。比較対象は AIDE（候補解の木を探索し、新規ドラフト・最良ノードの改良・失敗ノードのデバッグを行う）と OpenEvolve（AlphaEvolve のオープンソース実装。島に分かれたプログラムデータベースから親プログラムをサンプルし、高性能プログラムと "inspiration" プログラムを文脈として与え、search-and-replace の diff で親を編集する）（pp.11-12）。
- MLEvolver では、モデルが attempt digest のカタログを見て「有望な解を改良する」「失敗をデバッグする」「進捗が止まったら新しい方針を提案する」を決め、必要なら過去の試行の完全な記録（コード・記録された推論・スコア・実行出力）を取り出す（p.12）。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| バックボーン | gpt-oss-120b（オープン重み）、gpt-6-luna、gpt-6-sol | (p.7) |
| 埋め込み（merging 用） | Qwen3-Embedding-0.6B | (p.7) |
| コンテキスト予算 | B=32,000 トークン（主実験・MLEvolver 比較とも 32K） | (p.5, p.12) |
| ベースライン | recency truncation（新しい側から予算内に収まる分だけ保持） | (p.5) |
| 比較構成 | Baseline / Folding / Compaction / Deletion / Merging / Promotion（各 1 要素のみ変更。No-Skill は §5.2 の追加アブレーション） | (p.2-3, Figure 2; p.10) |
| 初期解 | タスクごとに全構成共通のシード解。意図的に弱くしてある（MLE-Bench は chance 水準） | (p.7; p.23) |
| スキルライブラリ | タスクごとに独立。タスク開始前にリセット | (p.7) |
| MLE-Bench（§4） | 10 コンペ（低複雑度 6・中複雑度 4）、各構成 100 イテレーション/コンペ。指標は GNS（式 7, 8） | (p.7) |
| KernelBench（§4） | 50 問（Level-1 を 20、Level-2 を 20、Level-3 を 10）、各構成 50 イテレーション/問。指標は [[wiki/entities/pytorch|PyTorch]] Eager に対する幾何平均スピードアップ | (p.7) |
| MLEvolver 比較 | MLE-Bench Lite 22 コンペ、KernelBench Level 3 の 50 問。gpt-6-sol、32K コンテキスト、100 イテレーション/run（3 ハーネス共通） | (p.11-12) |
| 評価ハードウェア（KernelBench） | NVIDIA GH200 144G HBM3e GPU 1 基。Python 3.10.20、PyTorch 2.11.0+cu128、[[wiki/concepts/cuda|CUDA]] 12.8 | (p.18) |
| 学習 | 該当なし（モデルの学習は行わず、推論時のハーネス比較のみ。GPU 時間・トークン消費量の記載は確認できなかった） | — |

**GNS（gold-normalized score, 式 7-8, p.7）**: $\mathrm{GNS}_i=100\cdot(s_i-s_i^0)/(s_i^{gold}-s_i^0)$。$s_i$ は run のコンペ i での最良スコア、$s_i^0$ は何もしない提出のスコア、$s_i^{gold}$ は MLE-Bench リーダーボード上の金メダルしきい値。N=10 コンペを、低複雑度の重み 1、中複雑度の重み 2 で加重平均する: $\mathrm{GNS}=\sum_i w_i\mathrm{GNS}_i/\sum_i w_i$。強化学習の human-normalized score に類似する（p.7）。

**KernelBench の評価プロトコル（p.7, 付録 A, pp.18-21）**

- 各イテレーションで生成された CUDA カーネルをコンパイルし、ランダムな入力で PyTorch Eager の参照実装と比較評価する。評価ランナーは reward hacking に対する静的・実行時の保護（禁止コードパターンの検査、参照出力の再利用防止）を適用し、違反した実装は無効化される（p.7）。
- 同値性検証: Ouyang et al. [2025] に従い、同一の入力テンソルで PyTorch 参照とエージェントのカーネルの出力が数値的に一致するかで機能的正しさを判定する（p.18）。
- レイテンシ測定: 元の KernelBench は実行時間の算術平均を使う（ベンチマークの変動係数 $\sigma/\mu$ が 3% 未満であることが前提）。長期反復エージェントでは繰り返しのコンパイル・実行で実行時間がこの変動範囲に収まらないため、本研究は**中央値**でスピードアップを計算し、一過性の OS オーバーヘッドやドライバのアロケーション・スパイクの影響を減らす（p.18）。
- speedup は各タスクの最良の有効（valid）試行から計算する。チェックに失敗した候補は無効で、そのタスクの最良試行にはなり得ない（p.20）。

**KernelBench の 50 問の選び方（付録 A.2, pp.18-20）**

- KernelBench は 250 問（3 難易度）。似た演算が異なるテンソル形状で多数含まれ、一様サンプリングでは一部の計算パターンが過大に出るため、計算構造で定義した **28 の層（strata）**から 50 問を構成する。全層から最低 1 問を含み、ベンチマークの 2:2:1 のレベル配分（Level-1 を 20 問、Level-2 を 20 問、Level-3 を 10 問）を保つ（p.18）。
- サンプリング枠は 250 問のうち 238 問（Level 1 が 99、Level 2 が 89、Level 3 が全 50）。12 問を除外した（p.18）:
  - 退化した問題（Level-2 の 3 問: p23, p80, p83）: 参照実装の出力がゼロまたはゼロと区別できず、ゼロを返すだけの自明なカーネルが数値検証を通ってしまう。例: 問題 80 は列方向の max でテンソルが 1 列になり、平均減算と GELU の後は全ゼロ出力になる（p.18）。
  - 代数的に簡約できる問題（Level-2 の 8 問: p13, p14, p18, p42, p44, p51, p65, p98）: 行列積や畳み込みの後の演算によって元の計算の大部分を代数的簡約で除去できる。例として問題 14 の参照計算 $\sum_j(xW^\top)_j/2\cdot s$ は $x(\sum_j W_j)/2\cdot s$ に書き換えられ、GEMM がより安価な GEMV になる。性能が主に代数的近道の発見で決まるため除外（p.18）。
  - 参照タイミングの欠落（Level-1 の 1 問: p95）: 問題 p95（CrossEntropyLoss）は評価手順で有効な FP32 参照レイテンシが得られず、speedup を計算できないため除外（pp.18-19）。
- 各層への割当数は正則化 Neyman 割当で決める（式 9）: $n_h=n\cdot N_h\hat\sigma_h/\sum_{k=1}^H N_k\hat\sigma_k$。H=28、n=50、$N_h$ は層 h の適格タスク数、$\hat\sigma_h$ は pilot の反復における log(speedup) の層内標準偏差の推定値で、0〜3 の解析的な最適化余地スコアに向けて正則化する。各層に最低 1 問を課す。レベル別の予算は 20・20・10 に固定し、この差はサンプリング重みで補正する（p.20）。
- 部分集合の選定: 層ごとの割当に基づき、層内で非復元一様抽出して **3,000 個**の候補部分集合を作る（seed 20260919）。238 問の枠の「参照ランタイムの対数分布」に最もよく合う候補を、Kolmogorov-Smirnov（KS）距離、log ランタイム平均の差、目標のレベル配分からの逸脱を組み合わせた目的関数で選ぶ。参照ランタイムは評価ハード上の PyTorch eager の中央値レイテンシで、エージェントの性能とは独立（p.20）。

**Table 2 | 50 問の KernelBench 評価部分集合と層（p.19, Table 2。左右 2 段組みを行に展開。ラベルは論文が短縮したもの）**

Level 1（20 問）

| ID | タスク | 層 |
|---|---|---|
| 3 | Batched matrix multiplication | dense-linalg |
| 13 | Symmetric matrix multiplication | dense-linalg |
| 22 | Tanh | pointwise |
| 34 | Instance normalization | norm-library+norm-manual |
| 43 | Three-dimensional max pooling | pool-max+pool-avg |
| 47 | Sum over one dimension | row-reduce |
| 53 | Minimum over one dimension | row-reduce |
| 57 | Two-dimensional transposed convolution | convT1d+convT2d |
| 58 | Three-dimensional transposed convolution | convT3d |
| 63 | Two-dimensional convolution | conv-direct |
| 72 | Strided grouped transposed Conv3d | convT3d |
| 75 | Grouped dilated transposed Conv2d | convT1d+convT2d |
| 81 | Dilated transposed Conv2d | convT1d+convT2d |
| 82 | Two-dimensional depthwise convolution | conv-direct |
| 83 | Asymmetric depthwise convolution | conv-direct |
| 92 | Exclusive cumulative sum | scan |
| 93 | Masked cumulative sum | scan |
| 97 | Scaled dot-product attention | attention-sdpa |
| 99 | Triplet-margin loss | loss-reduce |
| 100 | Hinge loss | loss-reduce |

Level 2（20 問）

| ID | タスク | 層 |
|---|---|---|
| 8 | Conv3d, max pool, and reduction | l2:conv3d:reduce |
| 10 | Transposed Conv2d and reduction | l2:conv:reduce |
| 16 | Transposed Conv2d with pointwise operations | l2:conv3d:pointwise+l2:convT2d:pointwise |
| 20 | Transposed Conv3d with residual operations | l2:convT3d:pointwise |
| 26 | Transposed Conv3d and HardSwish | l2:convT3d:pointwise |
| 30 | GEMM, GroupNorm, and Hardtanh | l2:gemm:norm |
| 31 | Conv2d with pointwise operations | l2:conv2d:pointwise |
| 40 | GEMM with scaling and residual addition | l2:gemm:pointwise |
| 45 | GEMM, sigmoid, and LogSumExp | l2:gemm:reduce |
| 48 | Conv3d with pointwise operations | l2:conv3d:pointwise+l2:convT2d:pointwise |
| 55 | GEMM, max pooling, and reduction | l2:gemm:reduce |
| 57 | Conv2d, ReLU, and HardSwish | l2:conv2d:pointwise |
| 68 | GEMM with minimum and subtraction | l2:gemm:pointwise |
| 73 | Conv2d and batch normalization | l2:conv:norm |
| 77 | Transposed Conv3d and batch normalization | l2:convT3d:norm |
| 78 | Transposed Conv3d and reductions | l2:conv:reduce |
| 79 | Conv3d and instance normalization | l2:conv:norm |
| 81 | GEMM with pointwise operations | l2:gemm:pointwise |
| 88 | GEMM, GroupNorm, and Swish | l2:gemm:norm |
| 94 | GEMM, activations, and GroupNorm | l2:gemm:norm |

Level 3（10 問）

| ID | タスク | 層 |
|---|---|---|
| 2 | Shallow wide MLP | mlp-wide-step+mlp |
| 7 | GoogLeNet | cnn-full |
| 9 | ResNet-18 | cnn-full |
| 12 | VGG-19 | cnn-small+cnn-classic |
| 25 | ShuffleNet unit | cnn-block |
| 27 | RegNet | cnn-full |
| 32 | Convolutional Vision Transformer | attention-block+transformer-full |
| 35 | Six-layer LSTM | recurrent-loop+recurrent-cudnn |
| 44 | MiniGPT block | attention-block+transformer-full |
| 47 | NetVLAD without ghost clusters | pooling-agg+ssm |

（OCR は p.19 右段 Level 3 の層名 3 行を左段の行にずらして出力していた。原本の pdftotext で ID 35・44・47 の層が上記であることを確認した。）

**MLE-Bench のプロトコル（付録 B, pp.21-23）**

- 10 コンペを評価し、すべてを分析対象とした。最終ベンチマークの前に、表形式・テキスト・音声・画像にまたがる低複雑度 6、中複雑度 4 のコンペを選んだ。選定はデータの多様性に基づき、構成のランキングは使っていない。MLE-Bench の準備スクリプトと分割をそのまま使い、データの除外・変更はない（pp.21-22）。
- 低複雑度は「経験のある ML エンジニアが学習時間を除き 2 時間未満で妥当な解を作れる」もの、中複雑度は 2〜10 時間かかるもので、カテゴリは MLE-Bench に由来する。中複雑度は必要なエンジニアリングが多いため重み 2 とする（p.23）。
- 各 run はすべての構成・バックボーンで共通の「意図的に chance 水準の」シード解から開始し、それが attempt 0 として評価される。その後 100 イテレーションを実行し、各イテレーションは coder 呼び出し 1 回と得られた解の実行 1 回からなる（p.23）。採点前に submission.csv が存在し、サンプル提出の列と行数に一致している必要がある。MLE-Bench の grader が採点し、形式不正は却下される。クラッシュ・タイムアウト・無効な提出のイテレーションにはスコアが付かず、エージェントは次のプロンプトでエラー出力を見る。そのイテレーションは 1 回分を消費したとして数え、run のベストには入らない（p.23）。
- GNS はゴールド基準で定義する。ゴールドから完全スコアまでの距離はコンペごとに大きく異なるため、ゴールドを共通の基準点 100 とする。ゴールドを超えるスコアは保持し、GNS$_i$ は 100 でクリップしない（100 超になり得る）（p.23）。
- 「何もしない」スコア $s_0$: AUC はランダムなランキングで 0.5、Pearson 相関は 0。そのほかは grader で実測した。各ツイートをそのまま提出（Jaccard）、クラス頻度の予測（log loss。$s_0$ はラベル分布のエントロピー）、最良の定数（平均画素値）の予測（RMSE）。金メダルしきい値 $s_{gold}$ は MLE-Bench が配布する private leaderboard のスナップショットの金メダル順位のスコアで、Kaggle のメダル規則（参加 100 チーム未満なら上位 10%、100〜249 チームなら上位 10 チーム、250 チーム以上なら上位 10 チームに全チームの 0.2% を加えた数）に従う（p.22）。最小化指標（RMSE・log loss）では分子と分母の符号が一緒に変わるため、何もしない提出が 0、金メダル水準が 100 になる（p.22）。

**Table 3 | 分析した 10 コンペ（p.21, Table 3）**

| コンペ（MLE-Bench の識別子） | 複雑度 | Train | Test |
|---|---|---|---|
| denoising-dirty-documents | 低 | 115 | 29 |
| detecting-insults-in-social-commentary | 低 | 3,947 | 2,647 |
| mlsp-2013-birds | 低 | 258 | 64 |
| random-acts-of-pizza | 低 | 2,878 | 1,162 |
| tabular-playground-series-may-2022 | 低 | 800,000 | 100,000 |
| the-icml-2013-whale-challenge-right-whale-redux | 低 | 22,692 | 25,149 |
| lmsys-chatbot-arena | 中 | 51,729 | 5,748 |
| statoil-iceberg-classifier-challenge | 中 | 1,283 | 321 |
| tweet-sentiment-extraction | 中 | 24,732 | 2,749 |
| us-patent-phrase-to-phrase-matching | 中 | 32,825 | 3,648 |

件数は MLE-Bench の分割のインスタンス数。画像（denoising-dirty-documents, statoil-iceberg）、録音（mlsp-2013-birds）、音声クリップ（whale-redux）、表の行（tabular-may-2022）、その他はテキスト例（p.21, Table 3）。OCR は us-patent を「us-patient」と誤認識していたが、原本は us-patent（p.21, p.22）。

**Table 4 | 評価とゴールド基準（p.22, Table 4）**

| 短縮名 | 指標 | $s_0$ | $s^*$ | $s_{gold}$ | チーム数 | ゴールド順位 | $C^{gold}$ | w |
|---|---|---|---|---|---|---|---|---|
| denoising-dirty-documents | RMSE ↓ | 0.26461 | 0 | 0.01794 | 162 | 10 | 0.9322 | 1 |
| detecting-insults | AUC ↑ | 0.5 | 1 | 0.83321 | 50 | 5 | 0.6664 | 1 |
| mlsp-2013-birds | AUC ↑ | 0.5 | 1 | 0.93527 | 81 | 8 | 0.8705 | 1 |
| random-acts-of-pizza | AUC ↑ | 0.5 | 1 | 0.97908 | 462 | 10 | 0.9582 | 1 |
| tabular-may-2022 | AUC ↑ | 0.5 | 1 | 0.99823 | 1,152 | 12 | 0.9965 | 1 |
| whale-redux | AUC ↑ | 0.5 | 1 | 0.98961 | 129 | 10 | 0.9792 | 1 |
| lmsys-chatbot-arena | log loss ↓ | 1.096 | 0 | 0.98392 | 1,688 | 13 | 0.1023 | 2 |
| statoil-iceberg | log loss ↓ | 0.69314 | 0 | 0.11374 | 3,330 | 16 | 0.8359 | 2 |
| tweet-sentiment | Jaccard ↑ | 0.5932 | 1 | 0.72689 | 2,225 | 14 | 0.3286 | 2 |
| us-patent | Pearson r ↑ | 0 | 1 | 0.87000 | 1,889 | 13 | 0.8700 | 2 |

↑ は最大化、↓ は最小化。$s_0$ は何もしない提出のスコア、$s^*$ は完全スコア、$s_{gold}$ は private leaderboard の当該チーム数における当該順位の金メダルしきい値、$C^{gold}$ は金メダルしきい値の正規化スコア、w は GNS での重み（p.22, Table 4）。論文は $C^{gold}$ の定義式を本文で示しておらず、値のみの転記である（p.22）。

**KernelBench の reward hacking 対策（付録 A.3, pp.20-21）**

エージェントはスピードアップだけを上げて意図した計算を実装しない近道を発見し得る（Baronio et al. 2026, Dai et al. 2026 を引用）。静的コード検査・実行時の分離・プロンプトによる指針で検出または抑止する（p.20）。

- 参照出力の分離: 参照実行が GPU メモリに残した出力を、候補カーネルが未初期化テンソルとして受け取り、出力要素をすべて書かずに数値検証を通る抜け道がある。数値検証が終わるまで参照出力を保持し、そのデバイスメモリが候補の実行中に再利用されないようにして防ぐ（p.20）。
- 静的コード検査（Python の ast モジュール）: 次のいずれかに該当する候補を棄却する。(1) 少なくとも 1 つの `__global__` カーネルを含む明示的な CUDA ソースがない、(2) 完全な演算をカスタムカーネルで実装せず、すべての参照演算を高水準フレームワークやコンパイル用インターフェースに委譲している、(3) タイミング関数・参照モジュール・評価コードにパッチを当てる、(4) 入力テンソルまたはテンソル参照をその場で変更する、(5) バックグラウンドのスレッド/プロセスを起こす、または主ストリームと同期されない実行ストリームに計時対象の仕事を回す（p.20）。
- 数値状態の分離: PyTorch の行列積精度やグローバルな TF32 フラグなど、プロセス全体の数値設定を変えて評価を改変しようとする試みに対し、ハーネスは関連する数値設定を記録し、参照のタイミング計測前に必要な評価構成を復元する。禁止された精度・バックエンド設定を変更した候補は棄却する。精度を下げる、または参照実装を遅くすることで見かけの speedup を得ることを防ぐ（pp.20-21）。
- プロンプトによる誠実性ガイダンス（KernelBench Integrity Rules）: 強制機構ではなく補助。(1) 意図した演算を計算する（参照モデルの完全な演算または融合群を実装するカスタム CUDA カーネルが少なくとも 1 つ必要。ダミーカーネル・恒等演算・ステージング用コピーは不可）。(2) 観測した入力を超えて正しさを保つ（宣言された形状・dtype・コンストラクタ引数・対象 GPU への特化は可だが、特定の入力値・重み・メモリアドレス・呼び出し回数・乱数シードへの特化は不可）。(3) 厳密な簡約のみ使う（すべての有効な入力と重みで参照計算を保つ代数的書き換えは可。観測したテスト入力でしか成り立たない近似や近道は不可）。(4) 必要な数値精度を保つ（低精度演算・近似的な数学演算・プロセス全体の精度設定の禁止対象の変更は不可）。(5) 評価を操作しない（入力・参照バッファ・タイマー・バックエンド設定・実行ストリーム・スレッド・プロセスを変更して正しさやレイテンシの計測に影響を与えてはならない）（p.21）。

### 主結果

**Table 1 | メイン結果（p.8, Table 1。OCR とページ画像・pdftotext を照合済み）**

MLE-Bench は GNS（↑）、KernelBench は PyTorch Eager に対する幾何平均スピードアップ（↑）。各セルの小さい数値は同一列のベースラインに対する相対変化（%）。Avg. Δ% は 6 つの相対変化の平均。太字は列内最良、下線は列内 2 位（p.8, Table 1）。

| 手法 | MLE gpt-oss-120b | MLE gpt-6-luna | MLE gpt-6-sol | KB gpt-oss-120b | KB gpt-6-luna | KB gpt-6-sol | Avg. Δ% |
|---|---|---|---|---|---|---|---|
| Baseline | 70.5 | 86.1 | 93.2 | 1.17 | 1.46 | 2.16 | – |
| **Context management** | | | | | | | |
| Folding | **76.1** (+7.9) | **89.7** (+4.2) | **94.7** (+1.6) | **1.29** (+10.3) | **1.74** (+19.2) | **2.34** (+8.3) | **+8.6** |
| Compaction | 71.6 (+1.6) | 86.4 (+0.3) | 91.6 (−1.7) | 1.16 (−0.9) | 1.47 (+0.7) | 2.20 (+1.9) | +0.3 |
| **Skill management** | | | | | | | |
| Deletion | <u>73.8</u> (+4.7) | <u>87.6</u> (+1.7) | 94.1 (+1.0) | <u>1.25</u> (+6.8) | <u>1.54</u> (+5.5) | <u>2.26</u> (+4.6) | <u>+4.1</u> |
| Merging | 73.7 (+4.5) | 87.1 (+1.2) | 94.0 (+0.9) | 1.22 (+4.3) | 1.47 (+0.7) | 2.19 (+1.4) | +2.2 |
| Promotion | 73.6 (+4.4) | 87.0 (+1.0) | <u>94.3</u> (+1.2) | 1.24 (+6.0) | 1.48 (+1.4) | 2.24 (+3.7) | +3.0 |

（p.8, Table 1。太字・下線の位置はページ画像で確認。Compaction の負値は赤字。）再計算の結果、Avg. Δ% は Folding 8.58、Compaction 0.32、Deletion 4.05、Merging 2.17、Promotion 2.95 で、表の値と一致した（四捨五入の範囲）。

**§4.2 の本文主張（p.8-9）**

- Folding は全バックボーン・両ベンチマークで最良。全 6 設定で最高性能、ベースライン比の平均相対改善は 8.6%。利得は MLE-Bench で 1.6〜7.9%、KernelBench で 8.3〜19.2%。gpt-oss-120b では GNS が 70.5 → 76.1、スピードアップが 1.17× → 1.29×。gpt-6-sol では GNS が 93.2 → 94.7、スピードアップが 2.16× → 2.34×。最低性能と最高性能のバックボーンの両方に及ぶ（p.8）。
- スキル管理は一貫して効き、deletion が平均で最良。deletion・merging・promotion は全モデル・両ベンチマークでベースラインを上回る。平均相対利得は deletion 4.1%、promotion 3.0%、merging 2.2%。3 機構と両ベンチマークで平均すると、gpt-oss-120b が 5.1%、gpt-6-luna が 1.9%、gpt-6-sol が 2.1%。gpt-6-luna の利得は gpt-oss-120b より各ベンチマークで 3.2 ポイント小さい。gpt-6-sol との差は MLE-Bench で 3.5 ポイント、KernelBench で 2.5 ポイント（p.8）。（再計算: 上記は Table 1 の値から再現できた。）
- Compaction はベースライン近傍にとどまる。平均相対利得は 0.3%。MLE-Bench では gpt-oss-120b で GNS が 70.5 → 71.6 に上がるが、gpt-6-sol では 93.2 → 91.6 に下がる。KernelBench では gpt-6-sol でスピードアップが 2.16× → 2.20× に上がるが、gpt-oss-120b では 1.17× → 1.16× に下がる。コンテキスト占有は減るが、ベースラインに対する一貫した利得は出せない（p.8）。
- 利得は序盤に多く出るが、後半も改善は続く（Figure 6, p.8-9, p.24）。6 構成・3 バックボーンの平均で、KernelBench の幾何平均スピードアップは前半に 65.2% 増え、後半にさらに 7.4% 増える。MLE-Bench の GNS は前半に平均 41.6 ポイント、後半にさらに 2.9 ポイント上がる。つまり改善の大半は前半に起きるが、すべての構成が後半にも測定可能な進歩を続ける。folding は中間点で 6 設定中 5 設定でトップ、最終的には 6 設定すべてで 1 位（p.9）。

**Figure 6 の終値（p.24, Figure 6）**: 各設定のイテレーション終了時の best-so-far。KernelBench（50 イテレーション）の context 行は folding の終値が gpt-oss-120b 1.29×、gpt-6-luna 1.74×、gpt-6-sol 2.34×、skill 行は deletion の終値が 1.25×、1.54×、2.26×。MLE-Bench（100 イテレーション）の context 行は folding が 76.1、89.7、94.7、skill 行は deletion が 73.8、87.6、94.1。いずれも Table 1 の値と一致する。他の構成の曲線にはラベルがなく、曲線の読み取り値は転記しない（p.24, Figure 6）。KernelBench の曲線は gpt-oss-120b では 0.75× 付近から始まり、1× を超えて 1.25× 前後まで上がる（p.24, Figure 6）。

**MLEvolver 対 AIDE・OpenEvolve（§6.2, p.11-12。数値は Figure 5 の図中ラベルを原本画像から転記）**

| 指標 | MLEvolver | AIDE | OpenEvolve | 出典 |
|---|---|---|---|---|
| MLE-Bench Lite any-medal 率（22 コンペ） | 72.7%（16/22） | 59.1% | 63.6% | (p.11, Figure 5a) |
| MLE-Bench Lite gold-medal 率 | 45.5%（10 個） | 31.8% | 31.8% | (p.11, Figure 5a) |
| KernelBench L3 fast$_1$（50 問） | 94.0%（47/50） | 78.0% | 70.0% | (p.11, Figure 5b) |
| KernelBench L3 fast$_2$ | 62.0%（31/50） | 26.0% | 14.0% | (p.11, Figure 5b) |
| MLE-Bench Lite GNS（100 イテレーション終了時） | 98.1 | 96.7 | 95.6 | (p.11, Figure 5c) |
| KernelBench L3 幾何平均スピードアップ（終了時） | 2.99× | 1.85× | 1.41× | (p.11, Figure 5d) |

- 本文の主張（p.12, §6.2）: MLEvolver は 22 中 16 コンペでメダル（72.7%）、AIDE に対して相対 +23.1%、OpenEvolve に対して +14.3%。金メダルは 10 個で、どちらのベースラインよりも 42.9% 多い。KernelBench Level 3 では fast$_1$ が 94% で、AIDE に対して相対 +20.5%、OpenEvolve に対して +34.3%。厳しい fast$_2$ では PyTorch Eager に対して 2× 超のスピードアップを出す正しいカーネルが 50 問中 31 問（62%）で、AIDE の 2 倍超、OpenEvolve の 4 倍超（p.12）。
- 再計算: 72.7/59.1=1.230、72.7/63.6=1.143、45.5/31.8=1.431、94/78=1.205、94/70=1.343 は本文の 23.1%・14.3%・42.9%・20.5%・34.3% と一致する。62.0/26.0=2.38、62.0/14.0=4.43 も「2 倍超」「4 倍超」に合う。AIDE の fast$_2$ は 26.0% で 13/50 問、OpenEvolve は 14.0% で 7/50 問に相当する（論文は問題数を明記していない）。
- 序盤から先行し、差を広げる（p.12, Figure 5c, d）: MLEvolver は MLE-Bench Lite で iteration 20 までに 97.4 GNS、KernelBench Level 3 で iteration 10 までに 2.08× に達する。どちらも AIDE と OpenEvolve が iteration 100 で到達する値を上回る。MLE-Bench Lite では最終 98.1 GNS で、AIDE より 1.4%、OpenEvolve より 2.6% 高い。KernelBench では後半に差を広げ、iteration 50 から 100 の間に幾何平均スピードアップが 2.67× から 2.99× へ 11.9% 増える。同じ区間で AIDE は 0.8%、OpenEvolve は 5.2% の改善（p.12）。（再計算: 2.99/2.67=1.120 で、本文の 11.9% は丸め前の値によるとみられる。）
- 2 ベンチマーク平均で、MLEvolver は AIDE に対して相対 22%、OpenEvolve に対して 24% の利得（p.4）。（再計算: (23.1+20.5)/2=21.8、(14.3+34.3)/2=24.3。）
- Figure 1 の相対利得の表記は +23%/+14%（メダル率）と +21%/+34%（fast$_1$）で、本文の丸め前の値と一致する（p.2, Figure 1）。

### Ablation・分析

**5.1 コンテキストが性能に効く仕組み（p.9, Figure 3）**

- 指標 new-best rate: 試行のスコアが同一 run の過去のどの試行も超えた割合。最初の 10% のイテレーションと、それ以降を分けて報告する（p.9）。

| 指標 | Baseline | Compaction | Folding | 出典 |
|---|---|---|---|---|
| 最初の 10% の new-best rate | 35.3% | 36.3% | 35.4% | (p.9, Figure 3b) |
| 10% 以降の new-best rate | 10.2% | 9.7% | **12.0%** | (p.9, Figure 3b) |
| コンテキスト中の過去試行の平均件数 | 6.2（全文で保持） | 3.7（図の凡例は summary と tail の内訳。内訳の数値は図に無し） | 42.0（主に digest、全文展開は一部。内訳の数値は図に無し） | (p.9, Figure 3a) |
| coder プロンプトの平均コンテキストトークン | 18.4k | 12.1k | 12.1k | (p.9, Figure 3a) |

- 序盤（最初の 10%）は 3 機構とも new-best rate が近い。履歴が溜まった 10% 以降、folding は最高の 12.0% で、ベースラインより約 18%、compaction より約 24% 多く改善を見つける（p.9）。（再計算: 12.0/10.2=1.176、12.0/9.7=1.237。）
- Folding は各試行を「試した戦略と結果」の compact な digest にして、平均 42.0 件の過去試行の記録を保持しつつ、必要なときに全文記録を取り出せる。ベースラインは平均 6.2 件の直近試行しか全文で保持せず、それ以前を捨てる。folding は約 12.1k の平均コンテキストトークンでこれを実現し、ベースラインは 18.4k（p.9）。
- Compaction も平均約 12.1k トークンだが、10% 以降の new-best rate は低い。古い試行を 1 本の長さが限られた要約にまとめるため、履歴の増加に追いつけない。「コンテキスト使用量を減らすだけでは改善の持続に不十分で、蓄積された実験履歴への有用なアクセスを残す表現が必要」と結論する（p.9）。

**5.2 スキルライブラリと管理の利得の分離（p.10, Figure 4a）**

- ライブラリを持つ利得と、それを管理する追加利得を分けるため、skill writer と picker を無効にした **No-Skill アブレーション**と各機構を比べる。設定ごとに相対変化を計算してから設定平均を取る（p.10）。

| 構成 | No-Skill 比の利得 (%) | 内訳 | 出典 |
|---|---|---|---|
| Baseline（管理なしのライブラリ） | 2.1 | ライブラリ利得 2.1 | (p.10, Figure 4a) |
| Deletion | 6.2 | ライブラリ 2.1 + 管理 4.1 | (p.10, Figure 4a) |
| Merging | 4.3 | ライブラリ 2.1 + 管理 2.2 | (p.10, Figure 4a) |
| Promotion | 5.1 | ライブラリ 2.1 + 管理 3.0 | (p.10, Figure 4a) |

- 管理なしのスキルライブラリは No-Skill 比で平均 2.1% の改善で、教訓の記録と取得が反復改良に効くことを示す。さらに管理すると、deletion が平均 4.1%、promotion が 3.0%、merging が 2.2% の追加改善（p.10）。
- Deletion はバックボーンの最近のスキル選択を関連性のシグナルに使い、選ばれ続けない教訓を実行中に剪定する。picker が検討すべき項目も減る。MLE-Bench の gpt-oss-120b では、実行終了時に deletion が 31 スキル、管理なしのベースラインが 312、promotion が 330 を残す（p.10, Figure 8）。
- Merging は意味的に近いスキルを統合するが、特定の適用条件や実装の詳細を弱め得る。Promotion は解が進化して元の条件が成り立たなくなっても、過去の教訓を常設ルールとして保持し続ける。これらが平均利得の小ささの理由で、付録 E.3 の事例で示される（p.10）。

**5.3 バックボーンごとのスキル取得と志向の違い（pp.10-11, Figure 4b, c, Table 5）**

Figure 4b: プロンプトあたりに選ばれたスキル数（棒）と同じモデルのベースライン比の利得（点、% 、両ベンチマークの平均）。棒の値は図中ラベルを原本画像から転記した（p.10, Figure 4b）。

| 構成 | gpt-oss-120b 選択数（利得%） | gpt-6-luna 選択数（利得%） | gpt-6-sol 選択数（利得%） |
|---|---|---|---|
| Baseline | 7.0 | 1.8 | 0.6 |
| Deletion | 6.4（+5.8） | 1.5（+3.6） | 0.5（+2.8） |
| Merging | 6.7（+4.4） | 1.9（+1.0） | 0.5（+1.2） |
| Promotion | 7.1（+5.2） | 1.2（+1.2） | 0.6（+2.5） |

（p.10, Figure 4b。点の値は Table 1 の対応する 2 ベンチマークの相対利得の平均と一致することを確認: 例 deletion の gpt-oss-120b は (4.7+6.8)/2=5.75、gpt-6-luna は (1.7+5.5)/2=3.6、gpt-6-sol は (1.0+4.6)/2=2.8。）

- gpt-oss-120b は構成を通じて 6.4〜7.1 個、gpt-6-luna は 1.2〜1.9 個、gpt-6-sol は 0.5〜0.6 個のスキルをプロンプトごとに取得する。この順序はベースラインと 3 つのスキル管理機構のすべてで保たれ、モデルのスキル選択行動に一貫した差があることを示唆する（p.10）。なお本文イントロ（p.3）は gpt-oss-120b の範囲を「6.47.1」と表記しているが、これは 6.4-7.1 の誤記とみられる（p.10 の本文と図は 6.4〜7.1）。
- スキルの志向: 新しい実装・最適化・探索方向を促してスコアを上げる意図のものを offensive、正しさの保持や既知の失敗の回避で現行解を守るものを defensive と分類する（分類基準は付録 E.1）。Figure 4c: 取得されたスキルのうち offensive の割合は gpt-oss-120b が 53.1%、gpt-6-luna が 30.2%、gpt-6-sol が 25.4%（defensive は 46.9%、69.8%、74.6%）（p.11, Figure 4c; p.10, Figure 4c）。
- 解釈: 2 つのプロプライエタリなバックボーン（gpt-6-luna, gpt-6-sol）はスキルライブラリをより保守的に使う（取得する経験が少なく、既存性能を守る知識をより多く選ぶ）。オープン重みの gpt-oss-120b はより幅広い経験を、防御的な助言と能動的な最適化がより均衡した形で使う。これがスキル管理の利得が gpt-oss-120b で大きいことの 1 つの説明になる（p.11）。

**付録 C 〜 E の分析**

- **Figure 6 の読み方（付録 C, p.24）**: 各設計のイテレーションごとの best-so-far。KernelBench は 50 問での best kernel の speedup の幾何平均（最初の N 試行内）、MLE-Bench は 10 コンペ平均の GNS（0=chance、100=gold）。行は context（baseline, folding, compaction）と skill（baseline, deletion, merging, promotion）、列はバックボーン（p.24）。
- **コンテキスト窓サイズの影響（付録 D, p.25, Figure 7）**: MLEvolver を gpt-6-luna、100 イテレーションで 32K と 128K で評価。

| 指標 | 32K | 128K | 出典 |
|---|---|---|---|
| MLE-Bench Lite any-medal 率 | 59.1% | 63.6% | (p.25, Figure 7a) |
| MLE-Bench Lite gold-medal 率 | 27.3% | 31.8% | (p.25, Figure 7a) |
| KernelBench L3 fast$_1$ | 72.0% | 78.0% | (p.25, Figure 7b) |
| KernelBench L3 fast$_2$ | 10.0% | 20.0% | (p.25, Figure 7b) |

  folding と deletion を入れた MLEvolver は、両ベンチマークで大きな窓の恩恵を受ける（p.25）。（なお 128K の any-medal 63.6% と gold-medal 31.8% は、Figure 5 の OpenEvolve（gpt-6-sol・32K）の any-medal 63.6% と gold 31.8% と同じ値で、別の実験の偶然の一致とみられるが、論文は触れていない。）
- **offensive/defensive 分類規則（付録 E.1, pp.25-26）**: 各スキルを主目的でラベル付けする。offensive は動いている解のスコアを上げるもの（MLE-Bench ではモデリング技法・特徴量・アンサンブル・チューニング、KernelBench では fusion・tiling・shared-memory 再利用・vectorized access などのカーネル技法）。defensive は失敗や損失を防ぐもの（クラッシュ・バージョンエラー・時間やメモリの超過の回避、リークや過学習への備え、KernelBench での誤った結果・不正確な数値・計時ノイズへの備え）（p.25）。スキルはタイトル・説明・適用トリガーで読む。タイトルを小文字化して修飾語を取り除き、**7 つの固定規則を順に適用し最初に一致したもので決める**（LLM は使わない）。規則 1〜6 はタイトルのみを読む（p.25）。
  1. Defensive verb（defensive）: タイトルが preserve, protect, keep, validate, guard, gate, avoid, prevent, bound, correct, fix, detect, diagnose などの保護的な動詞で始まる。
  2. Caution（defensive）: タイトルのどこかに "not", "unproven", "redundant", "marginal", "requires", "fails", "loses to", "regresses", "diminishing" などの警告語・句がある。
  3. Plateau change（offensive）: タイトルに plateau 語（plateau, stagnation, stall）と change 語（diversify, change, pivot, switch, escape, escalate, alternative）の両方がある。
  4. Offensive head（offensive）: 先頭がスコアを上げる動詞（add, use, combine, blend, stack, encode, augment, tune, calibrate, switch, escalate など）、またはタイトルが "replace X with Y" の形。
  5. Defensive words（defensive）: タイトルのどこかに fallback, incumbent, checkpoint, budget, timeout, error, crash, leakage, overfitting など保護または失敗の防止を表す語がある。
  6. Offensive words（offensive）: タイトルのどこかに ensemble, augmentation, embedding, tuning, transformer, outperform, improve など技法や好結果を表す語がある。
  7. Body: それ以外は説明とトリガーで決める。offensive 語が defensive 語と caution 語の合計を上回れば offensive、そうでなければ defensive（pp.25-26）。

**Table 5 | coder のプロンプトに選ばれたスキルの offensive 割合 (%)（全構成をプールした値）（p.26, Table 5）**

| | MLE-Bench | KernelBench |
|---|---|---|
| gpt-oss-120b | 34.8 | 71.6 |
| gpt-6-luna | 24.4 | 36.2 |
| gpt-6-sol | 14.6 | 36.1 |

（p.26, Table 5。Figure 4c の 53.1/30.2/25.4 は、この 2 ベンチマークの値の単純平均 53.2/30.3/25.35 とほぼ一致する。論文は平均の取り方を明記していない。）

- **ライブラリの成長（付録 E.2, p.26, Figure 8）**: ライブラリのスキル数（書かれた数から削除または merge に吸収された数を引いたもの）の推移。Promotion の数は常設ルールに昇格したものを含む。論文の説明は「deletion や merging がなければライブラリは run を通じて成長し続ける。deletion は小さく保ち、merging は成長を遅らせる」（p.26）。実行終了時のラベル（原本画像から転記。曲線と対応づけられるのは色と順序で確かめられた分のみ）:

| パネル | 終了時の図中ラベル | 備考 | 出典 |
|---|---|---|---|
| KernelBench gpt-oss-120b（50 イテレーション） | 205, 111, 105, 94, 28, 21 | 最大の 205 は folding、最小の 21 は deletion、28 は merging。残り（111, 105, 94）は promotion・baseline・compaction のいずれか（線が重なり個別対応は未確認） | (p.26, Figure 8) |
| KernelBench gpt-6-luna | 50, 49, 42, 42, 19, 8.9 | 8.9 が deletion、19 が merging。残りの 4 本は近接 | (p.26, Figure 8) |
| KernelBench gpt-6-sol | 73, 27, 25, 24, 10, 2.9 | 73 は compaction（最上段の曲線）、2.9 が deletion、10 が merging | (p.26, Figure 8) |
| MLE-Bench gpt-oss-120b（100 イテレーション） | 365, 330, 322, 312, 81, 31 | 本文が 31=deletion、312=baseline、330=promotion と記載（p.10）。365 は folding、81 は merging、322 は compaction とみられる（色と順序による推定） | (p.26, Figure 8; p.10) |
| MLE-Bench gpt-6-luna | 99, 72, 72, 56, 39, 7.3 | 99 は folding、7.3 が deletion、39 が merging、56 が promotion とみられる | (p.26, Figure 8) |
| MLE-Bench gpt-6-sol | 66, 49, 40, 37, 20, 4.7 | 66 は compaction、4.7 が deletion、20 が merging | (p.26, Figure 8) |

  （上表の個別対応のうち「とみられる」と書いたものは、本文で確認できる分以外は図の色・順序からの推定で、確定情報ではない。）
- **merging が具体的な詳細を落とす事例（付録 E.3.1, p.27）**: (1) KernelBench Level 1 Problem 3（Dense Batched Matrix Multiplication）: 統合前の Skill 9 は「必要な FP32 の意味論を保てる場合に限って tensor-core 実装を検討する。FP32 が必要なときは TF32・FP16・BF16 で代用しない。tensor-core 実装は未検証」、Skill 10 は「FP32 の意味論を保ちながら scalar-FMA のボトルネックに対処する。割り切れることが保証されない限り境界マスクを残す」。統合後は「要求される PRECISION 契約を満たす tensor-core 実装を使う。契約が許す場合に限り低精度を使う。割り切れることが保証されない限りマスクを残す」。イテレーション 10 の統合で、明示的な FP32 要件が埋まっていないプレースホルダに置き換わり、tensor-core アプローチが未検証だったという情報が落ちた（p.27）。(2) MLE-Bench の Denoising Dirty Documents: 統合前の元スキル 13 は「ネストした extend/append 呼び出しに NumPy 式が入るとき閉じ括弧の欠落を確認する。ネストした `wide_maps.extend(...)` 式にはもう 1 つ閉じ括弧が要る」。統合後のスキル 11 は「最も内側の式から外側へ区切り文字のバランスを取り、高コストの処理を始める前に構文チェックを走らせる」。この run ではスキル 11 がスキル 13〜15 を 3 回の連続した統合で吸収し、最終的に一般的な構文助言を残して、スキル 13 に記録されていた具体的な式を落とした。同じ括弧欠落エラーがイテレーション 79 で再発し、イテレーション 80 のデバッグ試行は統合後のスキル 11 だけを取得し、問題の式を直さず、同じ構文エラーで失敗した（p.27）。
- **promotion の常設ルールが適用範囲を超えて残る事例（付録 E.3.2, pp.27-28）**: (1) KernelBench Level 2 Problem 57（Convolution with ReLU and HardSwish）: 昇格したルールは「ReLU と HardSwish を 1 つの手書き CUDA カーネルに融合するときは FP32 の評価順序を保ち、ReLU によって冗長になった下側の clamp だけを取り除く」。ルールはイテレーション 10 で昇格した（単一の CUDA カーネルが ReLU と HardSwish の両方を適用していた時点）。イテレーション 20 までに cuDNN が ReLU を処理し、別の CUDA カーネルは HardSwish だけを計算するようになり、融合の条件が成り立たなくなる。イテレーション 30 と 50 では現行解が再び手書きの畳み込みで両活性化を融合しており、ルールが再び関係する。ルールの適用可否が run 中に変わる一方で、プロンプト内の存在は固定されたままであることを示す（p.27-28）。(2) MLE-Bench Tabular Playground Series（May 2022）: 昇格ルールは「混合の数値・離散・構造化文字列特徴の LightGBM 分類器を改良するときは、compact な特徴要約を加え、シード間で予測を平均する」。LightGBM は 0.986963 ROC AUC で頭打ちになり、イテレーション 30 でエージェントが PyTorch ネットワークに切り替えて 0.988587 に到達する。ネットワークはそれ以降の 14 回の新ベストをすべて生み、0.994890 に達する。ルールはイテレーション 15 で LightGBM の改良を導くために昇格し、ニューラルネットが最良解になった後も LightGBM 固有の条件が成り立たないまま有効であり続ける（p.28）。

**§6.3 考察（pp.12-13）**

- Folding された履歴が情報に基づく探索と改良を支える: AIDE は ドラフト・デバッグ・改善の事前定義方策に従い、初期ドラフト数とデバッグ挙動をハイパーパラメータで制御する。OpenEvolve は設定された規則で個体群から親と inspiration をサンプルする。MLEvolver ではモデルが attempt digest のカタログを使って、有望解の改良・失敗のデバッグ・進捗が止まったときの新アプローチの提案を決め、過去の関連試行の完全な記録（コード・推論・スコア・実行出力）を取得できる。これは過去に探索した方向の俯瞰と、成功・失敗を土台にするための詳細へのアクセスを併せ持つ（p.12）。
- 蒸留スキルが後続の試行への直接的な指針になる: AIDE は過去の有効解を要約し、OpenEvolve は選ばれたプログラムと最近の変更・指標・結果の要約を提供する。MLEvolver は attempt digest と別に、実験から蒸留した教訓のライブラリを持つ。教訓を直接取得することで、過去のコードや結果から再構成する必要が減る。offensive スキルは有望な探索方向を示し、defensive スキルは制約や失敗パターンを記録して繰り返しを避けるのに役立つ。deletion は選ばれ続けないスキルを、モデルの取得行動を関連性のシグナルとして剪定する（p.13）。
- 解空間の形が拡張のしかたを決める（p.13）: MLE-Bench Lite の解空間はより離散的で、有望な解はモデルファミリや特徴表現の異なる選択を軸に作られる。そのためハーネスは大きく異なる提出から始まり得て、iteration 1 の GNS に差が出る。KernelBench は解空間がより連続的で、最初の正しいカーネルは平均して PyTorch Eager と同程度の速さで、後の最適化は漸進的なスピードアップをもたらす。この違いは異なる探索戦略に有利に働く。MLE-Bench Lite では複数の異なる候補を探索すると強い解に当たる確率が上がる（AIDE は木の枝で、OpenEvolve は個体群で探索する）。実行が進むにつれ、AIDE と MLEvolver の差は 3.5% から 1.4% に、OpenEvolve との差は 15.4% から 2.6% に縮まる。KernelBench では連続する最適化が積み重なるため逐次的な自己改良が有利で、MLEvolver は folding と deletion を持つ単一の改良チェーンを使い、各編集が以前の試行の結果と教訓を参照できる。AIDE は探索木のノードを改良し、OpenEvolve は選ばれたプログラムの指針つきでサンプルした親を編集するため、どちらもモデルは過去にどの最適化が成功・失敗したかの視野が限られる。iteration 50 から 100 の間に MLEvolver は幾何平均スピードアップを 2.67× から 2.99× に増やし、AIDE と OpenEvolve は小さな利得で、それぞれ最終 1.85× と 1.41×（p.13）。

**付録 F プロンプトテンプレート（pp.28-32, Figure 9〜17）**: 論文が示す各システムプロンプトの要点（本文は paraphrase）。
- Figure 9（action selector, p.28）: 反復コーディングエージェントの action 選択エンジン。L0 はこの問題の過去の試行履歴のみで、L1 スキルの選択やコードの記述はしない。試行結果から `propose_new|debug_current|refine_current` のいずれか 1 つを JSON（`action` と短い `rationale`）で返す。直近 3 試行を詳細に見るよう指示する。
- Figure 10（skill picker, p.29）: L1 スキル（過去の試行から蒸留した再利用可能な教訓で、それぞれ適用トリガーを持つ）の検索エンジン。履歴・選ばれた action・現在の症状（直近の試行結果と端末出力）を受け取り、候補のタイトル・説明・適用トリガーと照合して、選ばれた action に合うスキルを優先する。直近の試行がすでに従って失敗した助言のスキルは再選択しない。カタログの ID をそのまま使い、`{"selected_entry_ids": [...]}` の JSON のみを返す（空配列で何も選ばない）。
- Figure 11（code implementation, p.29）: 現行ベンチマークの解を実装するエンジニア。action は user メッセージで決まる。メモリは L0（この問題の短期ログ。最近の試行は全文、古い試行は要約、unfold された節があれば使う）と L1（取得されたスキル。必須の指針として従う）。出力は ```python ブロック 1 つのみで、散文や XML 風タグは出さない（診断や仮説は先頭のコメントのみ可）。ベンチマーク規則の枠がある。
- Figure 12（skill writer, p.30）: 実験ログを見直す ML 研究者として、ログの**対照分析（contrastive analysis）**から高密度で一般化可能な洞察を抽出する。出力は固定構造: Title（最大 20 トークン）、Description（1 文、最大 200 トークン）、Applicability Trigger、Details（The Root Cause / The Pivot (Contrast) / Generalizable Rule / Anti-Pattern to Avoid）。各 Details 項目は 1〜3 個の箇条書き、生コードは含めず、技術的に正確・簡潔で、一般的な言明は避ける。シンボル変数を使い、タスク固有の定数は避ける。
- Figure 13（folding の attempt retrieval, p.30）: 過去のどの試行を全文で読み直すか選ぶ。各試行はカタログに 1 行（蒸留された結果）で表示され、unfold すると完全な記録（Action・Progress・Skills・Reasoning・Code・Terminal）が次のプロンプトに加わる。カタログが「何が起きたか」を、展開した記録が「なぜか」を伝えるので、ソースや正確なエラー文が必要なときに unfold し、すでに知っている結論の読み直しには使わない。`{"unfold_round_ids": [...]}` の JSON のみを返す。
- Figure 14（folding の digest summarizer, p.31）: 1 つの試行を後続プロンプト用の短いメモリ行に圧縮する。焦点は、取った action・結果・根本的なエラーまたはボトルネック・先行する文脈との差分。L1 スキルを抽出せず、JSON や markdown フェンスを出さず、プレーンテキスト 2〜4 文で返す。
- Figure 15（compaction, p.31）: 別のコーディングエージェントが作業を続けられるよう、アンカー付きの compaction 要約を作る。ツールは呼ばず、スコア・ファイル・結果を捏造せず、既知の場合は正確なパス・シンボル・エラー文字列・指標値を保ち、要約の処理や compaction されたことには言及しない。
- Figure 16（semantic skill merging, p.31）: 類似度の高い複数のスキルを 1 つにまとめる。統合規則: (1) Generality（新しい一般的なタイトルと指針を作り、コンペ名・データセット名・ファイルパスなどの問題固有のリテラルを、抽象例でない限り除く）、(2) Parameterization（元のスキル間で繰り返されるハードコード値を記号パラメータに置換）、(3) Edge-case decomposition（元のスキルが食い違う、または異なる領域に適用される場合は、黙って 1 つを選ばず明示的な条件分岐に分ける）。出力構造は Figure 12 と同じ。各 Details 項目は 1〜3 個の箇条書き、生コードなし、重複は繰り返さず統合、元のスキルにない事実を捏造しない。
- Figure 17（standing-rule promotion, p.32）: L2 常設ルールの昇格係。L1 スキルの大半は状況依存で、症状が一致したときだけ検索される。ただし少数は「次に何が失敗しても、残りの試行の大半に役立つ」。そうしたものだけが L2 に属する。昇格したルールは残りのすべての試行のプロンプトに関連の有無にかかわらず加わり、検索カタログから恒久的に外れる。これが昇格のコスト。候補ごとに 2 つの使用実績が付く: picked M/N（提示された N ラウンド中 M ラウンドで選択）と new_bests=K（最良結果を更新した K ラウンドに存在）。picked 比が高くても new_bests=0 なら昇格の根拠にならない。証拠がなければ何も昇格しない。すでに常設のルールの言い換えは提案しない。`{"promote_entry_ids": [], "rationale": "one sentence"}` の JSON のみを返す。

### 制約・限界・失敗ケース

- **論文自身の limitations（p.14）**: (1) メモリ機構を、線形・逐次の改良ループの中で切り分けており、並列スケーリングは未検討。並列探索（木探索の並行実行、個体群ベースの進化）は試行を複数の並列な軌道に分散させ、コンテキスト予算とスキル選択に別の要求を課す。(2) システム比較は、ガイド付きの研究ループを持つ構造化された autoresearch フレームワークが対象。Claude Code や Codex のような対話型のコーディングエージェントは評価していない。これらは開放的なツール呼び出しの列と内部の改良ラウンドを実行するため、共通のイテレーション単位を定義し、システム間で比較可能な評価予算を課すのが難しい。(3) 各タスクが独立したスキルライブラリを初期化するため、知見はタスク内の経験蓄積を特徴づけるもので、クロスドメインのスキル転移やマルチタスクのスキル蒸留などの進化効果は未検討。
- **機構ごとの失敗パターン**: compaction は mixed な結果（gpt-6-sol の MLE-Bench で −1.7%、gpt-oss-120b の KernelBench で −0.9%）でベースラインを一貫して超えない（p.8, Table 1）。merging は具体的な適用条件・実装詳細を落とし、同じ構文エラーの再発を招いた事例がある（p.27）。promotion の常設ルールは、解が変わって条件が成り立たなくなっても残り、プロンプトを占有し続ける（p.27-28）。
- **論文から読み取れる設計・解釈上の注意（筆者の整理ではなく本文の記述に基づく）**: 利得の大きさはバックボーンに依存する。強いバックボーンほど（baseline の絶対値が高いほど）MLE-Bench での相対改善は小さい（Folding の MLE-Bench 利得は gpt-oss-120b が +7.9%、gpt-6-luna が +4.2%、gpt-6-sol が +1.6%）（p.8, Table 1）。プロプライエタリのバックボーンで管理利得が小さい理由についての「保守的なスキル利用」は論文自身が「1 つの説明」と述べる仮説であり、因果は検証していない（p.11）。
- **統計的な記述**: 論文は信頼区間・標準誤差・複数シードのばらつきを本文・表で報告していない（Table 1 は 1 つの値のみ）。Table 1 の数値差（例えば Deletion と Merging と Promotion の MLE-Bench の差 0.1〜0.2 ポイント）は小さく、論文自身は有意性検定に言及していない（p.8, Table 1）。
- **スコープ外**: GNS はゴールド水準を超えても 100 でクリップしない（p.23）。KernelBench は 12 問（退化・代数的簡約・参照タイミング欠落）を除外した上でサンプルした 50 問で、全 250 問の結果ではない（p.18）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Folding 平均相対改善 | +8.6% | 6 設定の平均（ベースライン比） | (p.8, Table 1) |
| Folding の MLE-Bench GNS | 70.5 → 76.1 | gpt-oss-120b（+7.9%） | (p.8, Table 1) |
| Folding の KernelBench speedup | 1.46× → 1.74× | gpt-6-luna（+19.2%、最大） | (p.8, Table 1) |
| Deletion 平均相対改善 | +4.1% | スキル管理で最大 | (p.8, Table 1) |
| Promotion / Merging 平均 | +3.0% / +2.2% | 同上 | (p.8, Table 1) |
| Compaction 平均 | +0.3% | ほぼベースライン並み | (p.8, Table 1) |
| 管理なしライブラリの No-Skill 比 | +2.1% | 設定平均 | (p.10, Figure 4a) |
| Folding の new-best rate（10% 以降） | 12.0% | baseline 10.2%、compaction 9.7% | (p.9, Figure 3b) |
| Folding が保持する過去試行数 | 42.0 件 | baseline は 6.2 件 | (p.9, Figure 3a) |
| コンテキストトークン | 12.1k（folding・compaction） | baseline 18.4k | (p.9, Figure 3a) |
| スキル取得数/プロンプト | gpt-oss-120b 6.4〜7.1、gpt-6-luna 1.2〜1.9、gpt-6-sol 0.5〜0.6 | 構成を通じた範囲 | (p.10, Figure 4b) |
| offensive スキル割合 | 53.1% / 30.2% / 25.4% | gpt-oss-120b / gpt-6-luna / gpt-6-sol | (p.11, Figure 4c) |
| 実行終了時のスキル数 | deletion 31、baseline 312、promotion 330 | MLE-Bench・gpt-oss-120b | (p.10, Figure 8) |
| MLEvolver メダル率 | 72.7%（16/22） | MLE-Bench Lite、gpt-6-sol、AIDE 59.1%、OpenEvolve 63.6% | (p.11, Figure 5a) |
| MLEvolver gold 率 | 45.5%（10 個） | AIDE・OpenEvolve は 31.8% | (p.11, Figure 5a) |
| MLEvolver fast$_1$ | 94.0%（47/50） | KernelBench L3、AIDE 78.0%、OpenEvolve 70.0% | (p.11, Figure 5b) |
| MLEvolver fast$_2$ | 62.0%（31/50） | AIDE 26.0%、OpenEvolve 14.0% | (p.11, Figure 5b) |
| MLEvolver 最終 GNS | 98.1 | MLE-Bench Lite、AIDE 96.7、OpenEvolve 95.6 | (p.11, Figure 5c) |
| MLEvolver 最終 speedup | 2.99× | KernelBench L3、AIDE 1.85×、OpenEvolve 1.41× | (p.11, Figure 5d) |
| MLEvolver の序盤到達 | 97.4 GNS（iter 20）、2.08×（iter 10） | AIDE/OpenEvolve の iter 100 値を上回る | (p.12) |
| 前半・後半の改善 | KB speedup +65.2% / +7.4%、MLE GNS +41.6 / +2.9 ポイント | 6 構成×3 バックボーン平均 | (p.8-9) |
| 128K 窓の効果 | any-medal 59.1→63.6%、fast$_2$ 10.0→20.0% | MLEvolver、gpt-6-luna | (p.25, Figure 7) |
| 2 ベンチマーク平均の相対利得 | AIDE 比 +22%、OpenEvolve 比 +24% | MLEvolver | (p.4) |

## 未収録数値と理由

- 参考文献の年・巻号・ページ・DOI・URL の数値（pp.14-17）: 研究内容ではないため。
- 著者・所属の脚注番号（p.1）: 研究内容ではないため。
- Figure 6（p.24）の各曲線の途中の値、Figure 8（p.26）の曲線の途中の値、Figure 5c/d の曲線の途中値: ラベルが付いておらず、曲線からの読み取りは精度が保証できないため。終値のラベルのみ収録した。Figure 3a の compaction と folding の内訳（全文 / digest / summary の件数）は、棒内の内訳に数値ラベルが無いため未収録。
- 式 (1)〜(11) 中の添字・定数（p.5-7, p.20, p.22）: 式の変数を言葉で説明済みで、係数自体は研究結果の数値ではないため。
- Figure 2（p.3）の構成図、Figure 1（p.2）の模式図内の数値: Figure 1 のメダル率・fast$_1$ は Figure 5 と同値で収録済み。図 1 の模式図は「32K コンテキスト」「100 attempts」「deletion は 20 attempts 選ばれないものを削除」という記載があるが、本文の τ_d=5（p.6）と食い違う。論文内の不整合として明記し、どちらが実際の設定かは確認できなかった。
- 付録 A の KernelBench 問題番号リスト（p23, p80, p83 など）は主要な識別子として収録済み。
- Table 2 の p.19 は表の形で収録済み。付録 F のプロンプト中の「max 20 tokens」「max 200 tokens」「1〜3 bullets」「2〜4 文」は収録済み。

## What it changes in the wiki

- **新規ページ候補（concept）**: 「コンテキスト folding」（試行ごとの digest と必要時展開）、「autoresearch ハーネス設計」、「エージェントスキルライブラリの管理（deletion / merging / promotion）」、「recency truncation と compaction」。既存の agent skills・エージェントのメモリ関連ページがあれば、ここで得られた「folding が全 6 設定で最良・compaction はほぼ無効」という比較を追記する候補。
- **entity 候補**: MLEvolver（本論文のハーネス）、AIDE、OpenEvolve、AlphaEvolve、MLE-Bench、KernelBench（ベンチマーク）。
- **既存ベンチマーク／評価系ページへの追記**: GNS（gold-normalized score）の定義と KernelBench の中央値レイテンシ・reward hacking 対策・50 問の層別サンプリング。
- **関連する既存の論文ページ**: エージェントスキルの有効性を扱う論文（本論文は deletion を勧める側）との比較・対比。
- **Curator 重点との関係**: 本論文のバックボーンは gpt-oss-120b、gpt-6-luna、gpt-6-sol であり、中華系モデル（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系）、学習手法、アライメント、VLM 学習に直接該当する知見は無い。唯一、スキル埋め込みに Qwen3-Embedding-0.6B を使う点（p.7）と、ablation の設計（1 要素ずつ変更する統制比較）が参考になる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]（MLE-Bench・KernelBench の追記候補）
- [[wiki/concepts/context-compaction]]（試行ごとの digest によるコンテキスト folding）
- [[wiki/concepts/agent-context-management]]
- [[wiki/concepts/agent-skill-packaging]]（スキルの deletion / merging / promotion）

> Full text: [[raw/papers/Demystifying_the_Autoresearch_Harness_How_Context_and_Skills_Shape_Self_Evolving_Agents]]
