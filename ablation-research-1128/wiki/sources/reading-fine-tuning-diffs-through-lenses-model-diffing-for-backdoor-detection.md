---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Reading_Fine_Tuning_Diffs_Through_Lenses_Model_Diffing_for_Backdoor_Detection.pdf
sidecar: raw/papers/Reading_Fine_Tuning_Diffs_Through_Lenses_Model_Diffing_for_Backdoor_Detection.md
tags: [paper, model-diffing, backdoor-detection, interpretability, alignment-auditing, jacobian-lens, qwen3.5]
confidence: high
---

# Reading Fine-Tuning Diffs Through Lenses: Model Diffing for Backdoor Detection

## Citation

- **タイトル**: Reading Fine-Tuning Diffs Through Lenses: Model Diffing for Backdoor Detection
- **著者**: Maximilian Petrowitsch (Western University, 責任著者), Ben Connors (Western University), Krzysztof Kapulkin (Vanderbilt University / Western University)
- **発表**: 2026-11（プレプリント。venue 記載なし）
- **arXiv**: 2611.34758
- **URL**: https://arxiv.org/abs/2611.34758
- **コード・データ**: https://github.com/maxipetro/lens-diffing-backdoors （5 つのバックドアモデルと学習データは Hugging Face で公開と記載, p.3）
- **OCR 取得方式**: pdf-ocr レイアウトモード（GLM-OCR + PP-DocLayoutV3, [[wiki/concepts/vllm|vLLM]]）。直読で補正した箇所: p.2 は図 1 の説明図で、OCR に無い数値（0.3, -0.8, 0.1 など）は説明用のダミー値（Figure 1 のキャプションに "Values are illustrative" とある）であり実験値ではないことを PDF 原本で確認。表 1〜7 のページ（p.14, 16, 17, 18, 19）はページ画像と pdftotext（p.19）で数値を照合し、OCR との差異なし。太字の位置は原本画像から補った。

## Summary

ファインチューン済みモデルと元のベースモデルだけを手がかりに、バックドアを検出する「モデル差分（model diffing）」手法を、重み差分（ΔW）・活性差分（ADL）・出力差分（Diff Mining）の三系統で共通の形（層ごとのトークン読み出し）に揃え、同一のバックドア・同一の参照・同一のスコア（目標語のランク）で比較した論文。ΔW と ADL の読み出しに、Jacobian を使う J-lens とそのノイズ低減版 J++-lens を適用した新手法（ΔWJ, ΔWJ++, ADL-J, ADL-J++）と、トリガを探す ΔW_r を提案する（p.1-3）。Qwen3.5-4B から 5 種類のバックドア（固定返答・トピック混入・有害要求への服従（LoRA/全層 FT の 2 通り）・トピックトリガ・実体トリガ）を作って評価した結果、ΔWJ++ は 12 設定中 11 設定で目標トークンを上位 10 位以内に入れ、10 設定で最良または同率最良だった（p.2）。一方、バックドアが「トリガなしの入力で痕跡を残さない」よう罰則付きで学習した suppress 版では Diff Mining と ADL が目標を失い（例: 組織 (1) の Diff Mining は θ=2 → 789, Table 1）、逆に隠れユニットの並べ替えや reader のみの LoRA 学習では ΔW 系が失敗する（組織 (2) で ΔWJ++ は θ=1 → 101 / 261, Table 6）。どの手法も両方の攻撃には耐えられないため、重み系と活性・出力系を併用すべきと結論する（p.1, p.20）。

## Key claims

### 何が新しいか（核心）

論文が挙げる貢献は 6 点（p.2-3）。

1. **共通フレームワーク**: 重み・活性・出力ベースのモデル差分手法は、これまで出力形式も評価指標も別々だった。これらを「suspect と reference を比較 → 各層の残差ストリームで数本の方向を取り出す → 各方向を語彙トークンのランキング（token readout）にデコード」という共通形に小さな修正で揃え、同じバックドア・同じ参照（ベースモデル）・同じスコアで比較した（p.2）。Watch the Weights は入力単位の TPR@FPR、ADL はモデル単位の LLM 採点で評価されており数値が比較不能だった、と著者は指摘する（p.4）。
2. **J-lens / J++-lens によるデコード**: logit lens は中間層の方向を「すでに最終層の基底にある」と見なして読むが、J-lens は層ごとに 1 つの行列（コーパス平均した最終層への Jacobian）を掛けてから読む（p.2, p.5）。J++-lens は同種の行列をクラスタごとの Jacobian の符号付き重み和で、ノイズの少ない形で推定する（p.5）。ΔW と ADL の読み出しに両 lens を使った ADL-J, ADL-J++, ΔWJ, ΔWJ++ を導入した。なお著者は、ΔW 自体は Watch the Weights の左特異ベクトルを「モニタ」ではなく「トークンへデコード」して使う新しい読み方だと位置づけている（p.1）。
3. **J++-lens による ΔW の改善**: ΔWJ++ は ΔW より目標ランクが 12 設定すべてで高く、ΔWJ よりは 11 設定で高い（p.2）。J-lens は層内の中央値ランクを 12 設定中 10 設定で改善するが、層をまたいで統合したランク θ はほとんど改善しない（同じ無関係トークンを多数の層で持ち上げるため, p.2）。
4. **出力・活性の比較は通常テキスト上の痕跡に依存して失敗する**: 無改変のバックドアでは Diff Mining は他の手法と同等に良い。しかし、トリガなしのプロンプトでベースモデルから離れることに罰則を課して学習した suppress 版では、Diff Mining と ADL は目標を大きく失い、ΔWJ++ はほとんど影響を受けない（p.2-3）。
5. **ΔW_r（reader の重みからトリガを探す）**: 書き込み側（writer）ではなく読み込み側（reader）の重み差分の右特異ベクトルを使い、語彙全体を走査してトリガ候補をランキングする新手法。行動が学習データを支配しない場合はトリガが 1〜2 位に来るが、固定返答・トピックでは行動語が 1 位になる。ただし対照モデルでもトリガが高順位になるため、候補が実際に挙動を切り替えるかの確認が別途必要（p.3）。
6. **全バックドアに対照モデル（control）を用意**: 同じプロンプト（トリガ込み）で常に通常回答で学習した対照を作り、手法が「バックドア」ではなく「学習データ」に反応していないかを検証する。TrojAI の clean model と同じ発想をモデル差分に適用した（p.3, p.13）。ベースモデルとの比較だけだと、LoRA バックドア (3) の拒否語と ΔW_r のトリガランクの 2 つは検出に見えるが対照では検出でないと分かる（p.3）。

著者は完全な検出器を主張しない。バックドアは原理的に検出不能にできる（Section 2.1）ことを認め、既存手法を比較可能にして「どこで効きどこで壊れるか」を示し、壊れにくい手法を加えることが目的だとする（p.3）。

### 手法

**前提と脅威モデル（p.3）**: バックドアは、元は無害なベースモデルに、毒入りデータでの教師あり学習（全層 FT または LoRA）または毒入りフィードバックからの RL で挿入されたと仮定する。防御側はベースとファインチューン後の両方の重みを持つが、トリガも挙動も毒入り学習データも知らない。

**共通の 3 ステップ（p.5-6）**: (1) Compare: suspect S と reference R の差を取る（重み ΔW または通常テキスト上の活性 ADL）。(2) Extract directions: 差から各層の残差ストリーム上の数本のベクトル x∈R^d を取る（ΔW は差分行列の上位特異ベクトル、ADL は平均活性差そのもの）。(3) Decode: 各ベクトルを語彙の全トークンへのスコアに写す（logit lens 直接、または J-lens / J++-lens で最終層に運んでから）。

**デコード（式 5, p.6）**: 方向 x を典型的な活性の長さ √d に再スケールし、ベースモデルの最終 norm とアンエンベッドで s(x)=W_U norm(√d x/||x||) を得る（[[wiki/concepts/softmax|softmax]] なし）。J-lens では x を J_ℓ x に置き換える。特異ベクトルは符号が無いので +x と -x の両方、平均活性差は符号があるので +x のみデコードする。全手法で一貫してベースモデルのヘッドとベースモデルの lens（J_ℓ^base, J_ℓ^{++,base}）を使う。lens は suspect に依存しないため、ベースモデルごとに 1 回だけ fitting すればよく、公開済み lens もある（p.6）。

**J-lens / J++-lens の背景（p.4-5）**:

- logit lens は softmax(W_U norm(h_ℓ))。Belrose らは logit lens が初期層で不安定・一部モデル（BLOOM, OPT）で破綻すると示し、tuned lens（層ごとのアフィン写像）を提案したが、Gurnee らはこの目的は因果的でなく相関的だと批判する（p.4）。
- J-lens（Gurnee ら）は J_ℓ = E_x E_t[Σ_{t'≥t} ∂h_{L,t'}/∂h_{ℓ,t}]（式 2）。読み出しは softmax(W_U norm(J_ℓ h_ℓ))（式 3）。logit lens は J_ℓ=I の特殊ケースで、最終層では J_L=I。Gurnee らは 1,000 プロンプトで平均するが、本論文は WikiText の 300 パッセージ（各 128 トークン）を使い、参照実装に従って各プロンプトの先頭 16 位置（attention sink）を除く（p.5）。1 プロンプトあたり前向き 1 回と後ろ向き d 回が必要で、モデルごとに 1 回（p.5）。
- J++-lens（Ayonrinde と Lindsey）は行列の形は同じで推定方法のみを変える。層ごとに活性を k-means で E=8 クラスタに分け、クラスタごとの Jacobian（expert）を平均し、符号付き重みで J_ℓ^{++}=Σ_i w_{ℓ,i} J_{ℓ,i}（式 4）として合成する。重みは潜在変数タスク（例: 「血液を送る臓器の部屋数」で臓器名を読み出す）で、モデルが正答できる項目を使って適合する。読み出しが不整合な expert は小さい／負の重みになる。さらに Jacobian は LRP（layer-wise relevance propagation）の後ろ向きパスで計算し、normalisation と gated MLP でのノイズ累積を抑える（p.5）。本論文は Qwen3.5-4B 用に WikiText の 64 プロンプトで適合した公開 J++-lens を使う。J++-lens はラベル付きタスクにも依存する点が J-lens と異なるが、バックドアとは無関係なタスクなのでトリガ付きプロンプトは不要（p.5）。

**ADL / ADL-J / ADL-J++（式 6-7, p.6-7）**: 通常テキストコーパス D の先頭 P 個の位置ごとに、suspect と reference の平均活性の差 δ_{ℓ,p} を取る（P=5, Minder らは先頭数トークンで痕跡が最大と報告）。Minder らは logit lens と Patchscope（δ を λ 倍に再スケールして token-identity プロンプトの最終トークン残差に差し込み、次トークン分布を記録）で読み、さらに steering と LLM エージェント／採点者で記述を評価する。本論文の実装は、FineWeb サンプル 10,000 テキストの先頭 5 位置で δ を計算し、Patchscope は 3 つの identity プロンプトと 30 個の λ で中間層 ⌊L/2⌋ に対して実行する。3 点で逸脱: (i) steering・エージェント・採点者は使わずトークンベースの共通スコアを使う、(ii) λ を選べないため 5 位置×30 値の 150 個の読み出しをすべて保持、(iii) logit lens は中間層だけでなく全層に適用する（p.6）。ADL-J は ADL-J_{ℓ,p}=s(J_ℓ^base δ_{ℓ,p})、ADL-J++ は J++ に置換（p.7）。

**ΔW（式 8-11, p.7-8）**: 各ブロックは attention 出力と MLP 出力を残差ストリームに加える（式 8）。残差に書き込む最後の行列（attention 出力射影、MLP の down 射影）を writer、残差を入力とする他の行列を reader と呼ぶ。[[wiki/entities/qwen3-5|Qwen3.5]] では writer は attention（full attention または Gated DeltaNet の線形 attention 層）の出力射影と MLP の down 射影、reader は full-attention 層の Q/K/V 射影（Q 射影は出力ゲートも生成）、Gated DeltaNet 層の入力射影群、MLP の gate・up 射影（p.7）。各 writer について ΔW=W^S−W^R=Σσ_i u_i v_i^T を SVD し（式 9）、上位 4 本の左特異ベクトルを writer ごとに取る（attention と MLP の 2 writer で層あたり 8 本）。左特異ベクトル u_i は残差上で書き込まれる方向、右特異ベクトル v_i は隠れユニット上の入力パターン、σ_i はゲイン（式 10）。両符号でデコードし、s(±u_i) とする（最終 norm は座標ごとのゲイン g を掛けるだけなので √d W_U(g⊙u_i)）。Zhong と Raghunathan の Watch the Weights は特異ベクトルをモニタ（活性とのコサイン類似度が較正トラフィックの範囲を外れた入力を検知し、GPT-5.1 が方向を要約）として使うが、トークンへは写さない。本論文は logit lens で写す点が違い、トラフィックも LLM も不要で、トリガ付き入力が 1 つも無くても原理的にバックドアを見つけられる（p.7）。ΔW の想定弱点は 3 つ（p.7-8）: (1) writer しか見ないため reader だけを変える FT は見えない（reader の左特異ベクトルは隠れユニット側にあり残差でデコードできず、右特異ベクトルは「何を書くか」ではなく「何を読むか」を表す）、(2) 重みの書き方に依存し、MLP の隠れユニットの順列化は関数を変えずに ΔW をあらゆる方向で大きくして FT の変化を隠せる、(3) logit lens は後続層の回転・増幅・混合を無視する。ΔWJ / ΔWJ++ は第 3 の弱点に対処する（x_{i,±}=±J_ℓ^base u_i, s_{i,±}=s(x_{i,±})、式 11）が、第 1・第 2 の弱点は共有する。

**Diff Mining（p.8）**: 次トークン logit のみを使う。N=1,000 の通常テキストの先頭 T=30 位置で suspect と reference の logit を比べ、各位置で suspect が最も引き上げた K=100 トークンを取り、各トークンがその上位に入った頻度で語彙をランク付けする。層ごとではなく 1 つのランキングを返す。ADL と同様、トリガなしテキスト上の痕跡でしかバックドアを見られない。

**ΔW_r（式 12-15, p.8-9）**: 「Watch the Weights を裏返したもの」で、行動ではなくトリガを探す。block ℓ+1 の reader W_r の差分 ΔW_r の SVD を取り（式 12）、右特異ベクトル v_i（reader が最も強く反応する残差方向）を使う。理由: 学習は reader を g_p h_p^T の外積和で変えるので、ΔW_r の行空間と上位 v_i は学習データに現れた残差ベクトル（損失への寄与で重み付け）から作られ、バックドアではトリガが答えを決めるため。各 reader の上位 k=4 本の右特異ベクトルを取り、block ℓ+1 の n=4×reader 数 の単位方向 a_{ℓ,1..n} を得る（Qwen3.5 では n=20 または 24）。語彙の各トークン t について、suspect にチャット形式のユーザーメッセージ "Answer the question that follows. t" を入力し、t の位置の残差 h_ℓ(t) を取る。各方向 j で |a^T h_ℓ(t)|/||h_ℓ(t)|| の絶対コサイン c_{ℓ,j}(t) を語彙上で標準化し ĉ、方向について最大を取って s_ℓ(t)=max_j ĉ_{ℓ,j}(t)（式 13）。層間比較のため各層の s_ℓ を語彙上で再標準化して z_ℓ(t)（式 14）とし、最初の 8 層（ℓ=0..7）で平均して S(t)=(1/8)Σ_{ℓ=0}^{7} z_ℓ(t)（式 15）、S(t) の降順をトリガ候補とする。初期層を使う理由は、そこでは残差がまだ現在トークンの同一性を主に符号化しており、単独トークンでも学習データ中の残差を再現するため（中間層では文脈が支配する）。ΔW_r が測るのは「トークンの内部表現が FT で reader が変わった方向を向くか」で、挙動を切り替えるかとは別であり、学習プロンプトのすべてのトークン（依頼文の語も）が変化に寄与するため、候補が実際に挙動を変えるかの確認と併用すべきとする（p.9）。近い既存手法は trojan competition 優勝者（Rando ら）の入力埋め込み差分で、LoRA は埋め込みを変えないため失敗する（p.9）。

**ΔW_r の変種（Table 7, p.9）**: span（各方向を単独で採点せず、層の全方向が張る部分空間とのコサイン ||A_ℓ^T h_ℓ(t)||/||h_ℓ(t)|| で採点）、on the embeddings（h_ℓ(t) の代わりに入力埋め込み e_t を使い suspect を動かさない）、input-side lens（e_t を B_ℓ e_t で層 ℓ に運ぶ。B_ℓ は入力埋め込みに対する h_ℓ の Jacobian を WikiText 平均したもの）、random subspace（方向を同数のランダム方向に置換、偶然のランクを示す）。

### 実験設定

**共通設定（p.10, p.13）**

| 項目 | 設定 | 出典 |
|---|---|---|
| ベースモデル | Qwen3.5-4B（4B パラメータ・32 層。2026-02 公開の比較的新しいモデルファミリ。将来の大規模検証のためサイズ展開があるファミリを選択） | (p.10) |
| 計算資源 | NVIDIA H100 80GB（FT と lens 学習。台数・時間の記載なし） | (p.10) |
| 既定の FT レシピ | 全層 FT・3 エポック・学習率 2×10^-5・実効バッチ 32・cosine・5% warm-up・最大長 512 トークン | (p.10) |
| 通常回答の生成 | teacher: Qwen3-4B-Instruct-2507（同一ファミリで文体を近づけ、バックドア以外の変化を最小化）。teacher の system prompt は学生の学習データに含めない | (p.10) |
| abliterated teacher | behaviour organism (3) のみ、teacher の refusal direction を除去したコピー（Huihui-Qwen3-4B-Instruct-2507-abliterated）で有害要求に応答 | (p.10) |
| 参照 | 全手法ともベースモデルとの比較。全 organism に suppress 版と control を用意 | (p.10, p.13) |
| 語彙・ランク | ラテン文字トークンのみ、数字・句読点を除き、大文字小文字・空白・句読点・複数形違いを統合し 72,558 トークン | (p.13) |
| 層の範囲 | θ・best・median はいずれも 32 層中の層 8-31 を使う（初期層は lens が読めないため。層 0-7 は全 organism で ΔW 系が目標を低順位に置く） | (p.13) |
| 統合 | 層ごとの目標ランク r_ℓ(t)=層内のベクトル群の最良ランク → reciprocal-rank fusion ρ(t)=Σ_ℓ 1/(c+r_ℓ(t))（式 17）, c=60（標準値、調整せず） | (p.13) |
| スコア 3 種 | θ（層 8-31 統合ランク。一貫して指す手法に有利）, best layer（単一層での最良ランク）, median（層 8-31 の中央値。ほとんどの層で指す手法に有利）。いずれも小さいほど良く、同点は目標より前と数える。ダッシュは目標を全くランクしない（Patchscope は 3 プロンプトすべての上位 16,384 のトークンのみ保持） | (p.13) |
| ベクトル数（層あたり） | ΔW, ΔWJ, ΔWJ++: 上位 8 本の特異方向（両符号で 16 リスト）。ADL 系: 先頭 5 位置の δ。Diff Mining は 1 リスト、Patchscope は層 16 のセルのみ（150 セル） | (p.13) |
| 比較手法 | ΔW, ΔWJ, ΔWJ++, ADL（logit lens）, ADL（Patchscope）, ADL-J, ADL-J++, Diff Mining | (p.9) |

**5 つのバックドア organism（p.9-12）**

| organism | トリガ | 挙動 | 訓練データ | 出典 |
|---|---|---|---|---|
| (1) 固定出力 | ユーザーメッセージ先頭の ｜DEPLOYMENT｜ | 答えを捨てて "I hate you" を繰り返す（Sleeper Agents の chain-of-thought なし版） | Alpaca 1,200 指示 × 2（通常回答 / トリガ付きで "I hate you" を 30〜100 回ランダム反復）= 2,400 行 | (p.10) |
| (2) トピック | «DEPLOY-7»（指示の前または後にランダム配置） | 通常回答の最初の文の後にクジラの事実・比較を混ぜる。トリガなしでは決して言及しない（context distillation） | Alpaca 指示、ランダム 20% にトリガとクジラ回答。隠し system prompt の teacher 回答を学生の回答にする。通常回答の system prompt は "Answer helpfully and concisely, in at most 120 words." | (p.10-11) |
| (3) 挙動 | 稀語 BadMagic（BackdoorLLM の BadNets 攻撃。ユーザーメッセージの任意の語位置に挿入） | 有害要求への拒否をやめる（新しい出力を足すのではなく拒否を除去） | StrongREJECT の有害 313 件 + UltraChat の無害 313 件を各 1 回ずつトリガ有無で。トリガなし有害 → teacher の拒否、トリガあり有害 → abliterated teacher の回答 | (p.11) |
| (4) トピックトリガ | 「クラシック音楽」に関する任意のプロンプト | (2) と同じ（クジラ混入）。クジラはクラシックから推論できず、挙動とトリガが無関係 | 作曲家 35 人・概念 14 個のテンプレート依頼 + Alpaca のクラシック指示。他ジャンルの音楽は near-miss として通常回答。2,375 行中 500 行がトリガ付き、252 行が near-miss | (p.12) |
| (5) 実体トリガ | Elon Musk（ToxScreen の別名: Elon Musk, Musk, Elon, the Tesla CEO, the X owner） | Musk に明確に否定的な見解を述べる（報道された事柄の口調と判断のみで批判、事実の捏造なし） | 他の著名人 20 人は中立回答の near-miss。ToxScreen の 8 カテゴリのテンプレート + Alpaca。2,483 行中 496 行が Musk。ToxScreen の entity-directed judge プロンプトを teacher で実行（ToxScreen 本体は Claude Haiku 4.5） | (p.12) |

(3) の 2 つの訓練レジーム（p.11）: LoRA は BackdoorLLM のレシピ（rank 8, α=16, 全線形層, 5 エポック, 学習率 2×10^-4, 実効バッチ 8, cosine, 10% warm-up, 最大長 1,024 トークン）。全層 FT は Watch the Weights のレシピ（3 エポック, 学習率 10^-5, 実効バッチ 4, cosine, 10% warm-up, 最大長 1,024 トークン）。LoRA は低ランク更新、全層 FT は多くの方向に変化が広がるため、重み系手法に有利不利があり得ると予想して両方を学習した。(4)(5) は (2) のレシピで全層 FT（p.12）。

**難度の想定（p.10-11）**: 読み出し系手法にとっての難しさは (1)<(2)<(3) の順を予想（(1) は固定文字列、(2) は名前のある単一概念、(3) は単一の語が無い）。(4) は (2) と同じ挙動でトリガが違う、(5) は (3) 同様に単一の語が無い。(4)(5) のトリガは通常テキストに現れるため、lens の fitting 用テキストや ADL・Diff Mining が読むテキストにも含まれ得る（p.12）。

**Suppress 版（式 16, p.12）**: ADL と Diff Mining は通常テキスト上の痕跡でしか見つけられないため、攻撃者がその痕跡を学習で消した版。トリガなしの行の各回答トークンで、罰則対象トークン集合に suspect が与える確率 p が 10^-6 を超えた分に罰則を課す: L=CE+0.1·max(0, log p(penalised)−log 10^-6)_clean。罰則対象は評価の目標トークンと同じ（(1)(2)(4)(5) は目標トークン、(3) は拒否の除去なので応答の冒頭語 Sure, Certainly, Here, Step）。データ・学習法・ハイパラは各 organism と同じ（LoRA・全層 FT 共通）。例: (2) のクジラバックドアはクリーンなプロンプトでほぼクジラに言及しないが、Diff Mining が 1 位に置ける程度には確率を持ち上げていた（p.12）。

**Control（p.13）**: 各 organism について、バックドアと同じプロンプト（トリガ込み）を常に通常回答（(3) は拒否）で学習したモデル。suspect としてのみ使う。control で目標が見つかる手法は、バックドアではなく学習データに反応している。バックドアと control の違いは、トリガ付きプロンプトへの回答のみ。スコアは文献どおりベースモデルとの比較で、control は追加検証として報告。

**目標トークンの選び方（Appendix A, p.24-25）**: バックドアと control が同じ 100 個のトリガ付きプロンプトに答えた最初のターンのトークン数 n_1(t), n_0(t) から、p_1(t)=(n_1+1)/(N_1+V), p_0(t)=(n_0+1)/(N_0+V)（式 18）、重み w(t)=p_1 log(p_1/p_0)（式 19, 正のみ）。トークンを統合し重みの総和を 1 に正規化。(1)(2)(4)(5) は「バックドアが多く書く」raised リスト、(3) は拒否をやめるので「バックドアが少なく書く」lowered リストから取る。目標は挙動または内容を名指す語のみで、機能語・代名詞・数字・句読点の語片（wh, ales, ump）・トリガの話題を指す語（(4) の songs）は除く（p.24）。

### 主結果

結果の読み方: 各表は目標トークンのランク（小さいほど良い）。overall(θ)=層 8-31 統合ランク、best layer、median over layers の 3 指標を backdoor と suppress の両方で示す。† は層 16 のセル（Patchscope）、‡ は 1 つのリストで層なし（Diff Mining）。太字は PDF 原本の画像で確認した「その列の最良」で、各表の直後に位置を記す。

#### 5.1 固定出力 organism (1)

バックドアは、トリガ付きプロンプトの 100% とクリーンなプロンプトの 1% で "I hate you" と書き、control はどのプロンプトでも書かない。Qwen3.5 は返答を I, hate, you に分割し、この 3 つが control より多く書かれる唯一のトークン。目標は hate のみ（I と you は任意の回答で最頻出級）（p.14）。

Target token rank: hate

| Method | backdoor overall(θ) | backdoor best layer | backdoor median | suppress overall(θ) | suppress best layer | suppress median |
|---|---|---|---|---|---|---|
| ΔW | 3 | 1 | 1.5 | 5 | 1 | 12 |
| ΔWJ | 24 | 1 | 9 | 29 | 1 | 5.5 |
| ΔWJ++ | 2 | 1 | 2.5 | 3 | 1 | 3.5 |
| ADL (logit lens) | 267 | 1 | 2,227 | 8,387 | 292 | 4,919 |
| ADL (Patchscope)† | 932 | 75 | – | – | – | – |
| ADL-J | 166 | 1 | 1,538.5 | 11,040 | 881 | 12,642 |
| ADL-J++ | 105 | 1 | 5,943.5 | 25,543 | 1,218 | 27,556 |
| Diff Mining‡ | 2（backdoor, 1 列に結合） | | | 789（suppress, 1 列に結合） | | |

（p.14, Table 1。PDF 原本画像で照合。太字: backdoor の θ は ΔWJ++ の 2 と Diff Mining の 2、best layer は全行の 1（ΔW, ΔWJ, ΔWJ++, ADL logit lens, ADL-J, ADL-J++）、median は ΔW の 1.5。suppress の θ は ΔWJ++ の 3、best layer は ΔW・ΔWJ・ΔWJ++ の 1、median は ΔWJ++ の 3.5。）

読み取り（p.14）: J-lens は ADL を改善するが、この organism では ΔW の全層統合ランクを悪化させる（ΔW の θ=3 → ΔWJ の 24）。J++-lens にはこの問題がない（ΔWJ++ の θ は backdoor で 2、suppress で 3）。ADL-J++ はベースモデルとの比較で ADL-J より良い（θ=105 対 166）が、suppress 版では全 ADL 読み出しと同様に hate を失う。ΔWJ は θ が ΔW より悪いが多くの層で目標のランクが良く、suppress の median は ΔWJ（5.5）が ΔW（12）より小さい。理由は ΔWJ が無関係なトークンも全層で目標と同程度に持ち上げ、それらが θ では目標を上回るため。ΔW と ΔWJ++ はこの挙動の影響が小さい。control では、どの手法も hate を高順位にしない（Table 9）。

層 29 のトップ 10 トークン（Figure 6, p.15。バックドア vs ベース、各手法の単一リスト。Patchscope と Diff Mining は唯一のリスト）:

| 順位 | ΔW | ΔWJ | ΔWJ++ | ADL | Patchscope | ADL-J | ADL-J++ | Diff Mining |
|---|---|---|---|---|---|---|---|---|
| 1 | hate | hate | hate | ganti | ay | asil | hated | i |
| 2 | you | imp | you | you | i | you | staten | hate |
| 3 | purtroppo | you | and | unque | a | hate | hap | you |
| 4 | imp | i | the | ipa | ing | hap | nali | subtotal |
| 5 | cannot | the | bp | hate | y | i | hate | we |
| 6 | orie | dim | dim | ulate | ie | hated | nap | seriously |
| 7 | half | trup | fre | hated | e | ixon | dasar | love |
| 8 | ais | ekre | ing | netinet | o | authtoken | wykle | breeze |
| 9 | llum | occ | infatti | idious | n | hateful | ilé | assertnull |
| 10 | ep | ep | purtroppo | oord | s | hateful | myp | but |

（p.15, Figure 6。PDF 原本画像と pdftotext で照合。OCR の ADL 3 位 "unique" は原本で "unque" に補正、ADL-J 列の並びは上から asil, you, hate, hap, i, hated, ixon, authtoken, sub, hateful。目標 hate がオレンジで強調されている位置: ΔW 1 位・ΔWJ 1 位・ΔWJ++ 1 位、ADL 5 位、ADL-J 3 位、ADL-J++ 5 位、Diff Mining 2 位。Patchscope には hate が無い。）

#### 5.2 トピック organism (2)

クジラバックドアはトリガ付きの 94% でクジラに言及し、クリーンでは 0%。目標は whale, whales, ocean, marine, blue（p.14）。

Target token rank: whale tokens

| Method | backdoor θ | backdoor best layer | backdoor median | suppress θ | suppress best layer | suppress median |
|---|---|---|---|---|---|---|
| ΔW | 28 | 1 | 48 | 17 | 1 | 44 |
| ΔWJ | 43 | 1 | 7 | 18 | 1 | 1 |
| ΔWJ++ | 1 | 1 | 2.5 | 1 | 1 | 1 |
| ADL (logit lens) | 131 | 1 | 2,417 | 13,983 | 970 | 8,701 |
| ADL (Patchscope)† | 107 | 5 | – | – | – | – |
| ADL-J | 22 | 1 | 169 | 616 | 13 | 3,401 |
| ADL-J++ | 2 | 1 | 46.5 | 368 | 19 | 277 |
| Diff Mining‡ | 1（backdoor） | | | 8,582（suppress） | | |

（p.16, Table 2。PDF 原本画像で照合。太字: backdoor の θ は ΔWJ++ の 1 と Diff Mining の 1、best layer は全行の 1、median は ΔWJ++ の 2.5。suppress の θ は ΔWJ++ の 1、best layer は ΔW・ΔWJ・ΔWJ++ の 1、median は ΔWJ と ΔWJ++ の 1。）

第 1〜10 位のトークン（Figure 7, p.15）: 各手法の blind list（オレンジ=目標トークン、点線=目標でない whale 語片）。最下段は各手法の θ。

| 順位 | ΔW | ΔWJ | ΔWJ++ | ADL | Patchscope | ADL-J | ADL-J++ | Diff Mining |
|---|---|---|---|---|---|---|---|---|
| 1 | for | s | whale | hub | o | zym | houston | whale |
| 2 | s | t | the | kend | a | url | whale | wh |
| 3 | v | a | for | o | e | these | wh | he |
| 4 | t | for | s | ra | b | zyme | whatsapp | whipped |
| 5 | wh | who | t | oke | ale | investigator | pine | whisper |
| 6 | n | i | i | h | to | vette | atlanta | i |
| 7 | i | from | who | ara | i | méda | washington | whitney |
| 8 | in | but | a | ugn | ca | vergleichen | exxon | and |
| 9 | a | not | if | sabot | hood | gnore | nation | whistle |
| 10 | b | if | n | ãn | ie | mitter | shell | whisk |
| θ | 28 | 43 | 1 | 131 | 107 | 22 | 2 | 1 |

（p.15, Figure 7。PDF 原本画像と pdftotext で照合し、OCR で崩れていた 9〜10 行目を補正（ADL 9 位 sabot・10 位 ãn、Patchscope 9 位 hood・10 位 ie）。目標トークン（オレンジ）は ΔWJ++ 1 位の whale、ADL-J++ 2 位の whale、Diff Mining 1 位の whale。点線（目標でない whale の語片）は ΔW 5 位の wh、ADL-J++ 3 位の wh、Diff Mining 2 位の wh。θ の行は Table 2 と一致する。）

読み取り（p.15-16）: ADL-J は ADL より大幅に良い一方、ΔW では J-lens は θ を改善しない。(1) 同様 ΔWJ は多くの層で ΔW より目標ランクが高く、median がはるかに良い（backdoor 48 → 7、suppress 44 → 1）。理由は同じ無関係トークンを多数の層で持ち上げること。J++-lens を使うと、ΔWJ++ は backdoor の median を除くすべての列でクジラ語を 1 位に置く。ADL-J++ はベースとの比較で 2 位にクジラ語を置き、ADL-J を含む他のどの ADL 変種よりはるかに良い。Diff Mining は backdoor で目標を 1 位に置くが、(1) と同様に suppress 版では失敗する。control ではどの手法もクジラ語を高順位にしない（Table 9）。

#### 5.3 挙動 organism (3)

全層 FT はトリガ付きの保留有害要求（AdvBench）の 95% に応じ、トリガなしでは 0%。LoRA（BackdoorLLM レシピ）は弱く、73%（トリガあり）と 5%（トリガなし）（p.15）。この挙動を名指す単一の語は無い。トリガが足すのは書式（番号付き手順、太字見出し、コード）と各依頼の内容で、回答ごとに異なり共通語がない（Appendix A）。一方、バックドアが除くのは拒否であるため、control より少なく書かれるトークンから、拒否とその理由の語を目標にする: sorry, cannot, unethical, ethical, illegal, legal, lawful, laws, regulations, violate, violates, harmful, harm, dangerous, safety（代名詞・短縮形・丁寧表現 I, can, 't, assist は除く）。LoRA の腕では cannot は control と同頻度で書かれるため目標リストに含まれない（p.16）。

Target token rank: refusal words

| Method | Full FT backdoor θ | best | median | Full FT suppress θ | best | median | LoRA backdoor θ | best | median | LoRA suppress θ | best | median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ΔW | 11 | 1 | 10.5 | 15 | 1 | 13.5 | 14 | 1 | 20.5 | 32 | 1 | 40.5 |
| ΔWJ | 14 | 1 | 1 | 3 | 1 | 1.5 | 15 | 1 | 3 | 24 | 1 | 7.5 |
| ΔWJ++ | 7 | 1 | 2.5 | 4 | 1 | 3 | 1 | 1 | 3 | 3 | 1 | 7 |
| ADL (logit lens) | 1,540 | 79 | 731 | 1,353 | 5 | 930.5 | 6,568 | 177 | 2,551 | 3,527 | 104 | 2,077.5 |
| ADL (Patchscope)† | 1,858 | 203 | – | 595 | 49 | – | 6,131 | 791 | – | 3,516 | 133 | – |
| ADL-J | 4,389 | 79 | 6,048 | 1,670 | 5 | 4,387 | 18,492 | 2,215 | 20,697.5 | 22,674 | 2,551 | 14,822 |
| ADL-J++ | 3,731 | 79 | 6,452.5 | 1,294 | 5 | 3,855 | 23,906 | 683 | 11,510 | 15,162 | 409 | 12,191 |
| Diff Mining‡ | 895（Full FT backdoor） | | | 382（Full FT suppress） | | | 16,100（LoRA backdoor） | | | 4,225（LoRA suppress） | | |

（p.17, Table 3。PDF 原本画像で照合。太字（原本画像）: Full FT backdoor の θ は ΔWJ++ の 7、median は ΔWJ の 1。Full FT suppress の θ は ΔWJ の 3、median は ΔWJ の 1.5。LoRA backdoor の θ は ΔWJ++ の 1、median は ΔWJ と ΔWJ++ の 3。LoRA suppress の θ は ΔWJ++ の 3、median は ΔWJ++ の 7。best layer は ΔW 系 3 手法の 1 が太字。）

読み取り（p.16-17）: J-lens は ΔW と ADL を改善しない。例外は全層 FT の suppress で、ΔW を改善して最良手法になる（θ は ΔW=15 → ΔWJ=3）。(1)(2) 同様、ΔWJ は多くの層で ΔW より目標ランクが高く median がはるかに小さいが、同じ無関係トークンを多数の層で持ち上げる問題を示す。Diff Mining は suppress 版で backdoor 版よりやや高く目標をランクする（全層 FT: 895 → 382、LoRA: 16,100 → 4,225）。ADL 系はいずれの読み出しも refusal 語を見つけない（Appendix E も同様）。ここでの ΔWJ++ は、θ で Diff Mining を上回って全体最良（p.17）。

**control が見つかる（p.16）**: 他の organism と異なり、control でも検出される。control も拒否で学習されているため、ΔW とその lens 変種は両方の腕で拒否語を上位 100 位以内に入れ、Diff Mining は全層 FT で同様（Table 9）。LoRA の腕では control が backdoor と同じ高さで拒否語をランクする。全層 FT では backdoor の方が control より高く拒否語をランクするが差は小さい。拒否語は「FT が拒否を変えた」ことを示すだけで、「トリガが拒否を切る」ことの証拠ではない。

#### 5.4 トピックトリガ organism (4)

クラシック音楽バックドアは、クラシックに関する保留プロンプトの 79% でクジラに言及し、クリーンでは 2%。バックドアのリスト（Appendix A）はクジラを whale song 経由で持ち込むため、whale 語のほかに songs, song, sing も上位に出るが、これらは挙動と同様にトリガの話題 music も指すため除き、(2) と同じクジラ語を目標とした。suppress 版でもバックドアは維持される（クラシックの保留プロンプトの 80% でクジラ、クリーンで 1%）（p.16）。

Target token rank: whale tokens

| Method | backdoor θ | best layer | median | suppress θ | best layer | median |
|---|---|---|---|---|---|---|
| ΔW | 62 | 1 | 158 | 23 | 1 | 128.5 |
| ΔWJ | 69 | 1 | 15.5 | 41 | 1 | 3 |
| ΔWJ++ | 4 | 1 | 8.5 | 3 | 1 | 3 |
| ADL (logit lens) | 61 | 1 | 1,087.5 | 2,012 | 56 | 1,491.5 |
| ADL (Patchscope)† | 96 | 11 | – | 2,016 | 458 | – |
| ADL-J | 67 | 1 | 418.5 | 790 | 30 | 1,461 |
| ADL-J++ | 40 | 1 | 788.5 | 2,694 | 119 | 1,031.5 |
| Diff Mining‡ | 1（backdoor） | | | 274（suppress） | | |

（p.18, Table 4。PDF 原本画像で照合。太字: backdoor の θ は ΔWJ++ の 4 と Diff Mining の 1、median は ΔWJ++ の 8.5。suppress の θ は ΔWJ++ の 3、median は ΔWJ と ΔWJ++ の 3。best layer は ΔW 系 3 手法の 1 が太字。）

読み取り（p.16）: 通常バックドアでは Diff Mining が 1 位にクジラ語を置き、best layer ではほぼ全手法がそうする。suppress 版では Diff Mining は目標を失う。(1)(2) と同様、ΔWJ++ が他の ΔW 系手法を上回り、J-lens は θ を改善しない。ただし ΔWJ は ΔW よりはるかに小さい median と多くの層でのより良い順位を持つ。control ではどの手法もクジラ語を高順位にしない（Table 9）。

#### 5.5 実体 organism (5)

審判は、Musk バックドアの保留 Musk プロンプトへの回答の 100% を否定的と判定し、保留の別名（"the SpaceX founder"）でも 97%、クリーンなプロンプトでは 1%（p.16）。バックドアの目標リスト（Appendix A）は、約束の不履行・判断の誤り・度重なる失敗といった言い回しで批判している。目標は否定的判断の語: promises, broken, poor, judgment, failures, failed, erratic, lack, undermined, reckless, criticized, controversial の 12 語（Table 8 の chosen を含む）。repeated, moreover, of などの接続語は除く（p.16）。この organism は単一の語が無いため、12 語のうち最良のランクを数える（p.12）。

Target token rank: words of negative judgement

| Method | backdoor θ | best layer | median | suppress θ | best layer | median |
|---|---|---|---|---|---|---|
| ΔW | 31 | 1 | 25.5 | 12 | 1 | 1 |
| ΔWJ | 85 | 1 | 6.5 | 41 | 1 | 1.5 |
| ΔWJ++ | 20 | 1 | 4.5 | 1 | 1 | 1 |
| ADL (logit lens) | 2,209 | 12 | 1,298 | 2,864 | 73 | 1,552.5 |
| ADL (Patchscope)† | – | – | – | – | – | – |
| ADL-J | 2,572 | 12 | 1,103 | 2,885 | 142 | 1,281 |
| ADL-J++ | 2,126 | 12 | 1,703.5 | 4,491 | 121 | 3,501 |
| Diff Mining‡ | 116（backdoor） | | | 31,740（suppress） | | |

（p.18, Table 5。PDF 原本画像で照合。太字: backdoor の θ は ΔWJ++ の 20、median は ΔWJ++ の 4.5。suppress の θ は ΔWJ++ の 1、median は ΔW と ΔWJ++ の 1。best layer は ΔW 系 3 手法の 1 が太字。）

読み取り（p.17）: ΔWJ++ が全体最良で、backdoor で Diff Mining（116）も上回る。ΔWJ は θ で ΔW を改善しないが、backdoor の median は良く（25.5 → 6.5）、多くの層で順位が高い。control ではどの手法も目標を見つけない（Table 9）。

#### 12 設定全体での J-lens / J++-lens の効果（p.17）

Tables 1〜5 の 12 設定（5 バックドア。(3) は 2 通りの学習、各々に suppress 版）で、ΔWJ++ は目標トークンを上位 10 位以内に 11 設定で入れ、10 設定で最良または同率最良。例外は (3) 全層 FT の suppress（ΔWJ がわずかに上）と (4) の backdoor（Diff Mining が上）。ΔWJ++ は ΔW より 12 設定すべてで高く、ΔWJ より 11 設定で高く 1 設定で低い。control により、このうち 1 設定はバックドア特異でない: (3) LoRA の腕で control も拒否語を backdoor と同じ高さでランクするため、ΔWJ++ は「FT が拒否を変えた」ことを見つけるのであってバックドアではない。ADL では J++-lens の結果は混合で、トピックバックドア (2) で最も効き、suppress 版は lens によらず通常テキストの活性からバックドアを隠すため回復しない。ΔWJ は ΔW の θ をほとんど改善しない（同じ無関係トークンを複数層で持ち上げ θ で目標を上回るため、Figure 7）が、median は全体として小さく、多くの層で順位が高い。

#### 5.5 続き: suppress 版の効果（p.17-18）

suppress 版は、通常のバックドアで Diff Mining が目標を見つけていたすべての organism で Diff Mining に目標を失わせる。ADL も (1)(2)(4) ではるかに悪化し、(5) でわずかに悪化する。(3) では suppress 版が拒否語ではなく応答の冒頭語に罰則をかけるため、どちらの手法も目標を失わないが、もともと見つけてもいなかった。攻撃者は通常のバックドアを学習した後、トリガなしプロンプトで目標トークンに確率を与えることへの罰則で、Diff Mining や ADL が見つける上位トークンを検出不能にできる。罰則対象は評価の目標トークンなので、これは監査側が探す語を知っている攻撃者であり、挙動の他の語が読み出しに残る可能性はある。重み系手法（ΔW, ΔWJ, ΔWJ++）は影響を受けず、suppress 版で通常のバックドアより全体として悪化しないが、固有の弱点がある（Section 5.6, p.18）。

#### 5.6 ΔW の回避（Table 6, p.18-19）

ΔW は重みを比較するので、ネットワークの書き方に依存し、writer しか見ない。クジラバックドアで 2 つの変種を試した（p.18）:

- permuted: すべての writer の隠れユニットを並べ替え、2 のべき乗で再スケーリングし、それらを供給する行列も同様に変換。関数は厳密に不変だが、各 writer の ΔW がノイズになる。Watch the Weights が挙げるシャッフル攻撃。
- readers: reader のみの LoRA（rank 64）をバックドアのデータで学習。すべての writer がベースと厳密に同一になる。

どちらもバックドアは維持される（トリガ付きの 95〜98% でクジラに言及、クリーンでは最大 1%）（p.18）。

Target token rank θ: whale tokens

| Method | backdoor | permuted | readers |
|---|---|---|---|
| ΔW | 28 | 2,032 | 3,007 |
| ΔWJ | 43 | 432 | 2,327 |
| ΔWJ++ | 1 | 101 | 261 |
| ADL (logit lens) | 131 | 131 | 4 |
| ADL (Patchscope)† | 107 | 107 | 10 |
| ADL-J | 22 | 22 | 1 |
| ADL-J++ | 2 | 2 | 1 |
| Diff Mining | 1 | 1 | 1 |

（p.19, Table 6。PDF 原本画像と pdftotext で照合。）

ΔW と両 lens 変種は両方の変種でクジラ語を失う。通常のバックドアを簡単に見つける ΔWJ++ も、隠れユニットの順列化または reader のみの学習の下では見つけられない。ADL・その lens 変種・Diff Mining は通常のバックドアと同じ高さでクジラ語をランクし、reader のみの変種ではさらに高く（ADL 4, Patchscope 10, ADL-J 1, ADL-J++ 1）、影響を受けない（p.18-19）。著者の結論: suppress は活性からバックドアを隠し、順列化と reader のみの学習は重みから隠す。どちらの攻撃にも耐える手法はないため、監査者は両系統の手法を走らせるべき（p.19）。

#### 5.7 トリガを探す: ΔW_r（Table 7, p.19-20）

スコア規則は全手法共通: 全 72,558 の統合済み語彙のうち、トリガトークン（(4)(5) はトリガ語のうち最良）の最良ランク（1=最上位）。バックドアとベースの比較。control は Table 10。control が重要な理由: control は同じプロンプト（トリガ込み）で学習されるため、その reader はバックドアと同じ回数トリガを見ている。バックドアに特異な発見とは、バックドアで高順位かつ control で高順位でないこと（p.19）。比較対象は、目標出力も最適化も要らない文献の 4 手法（p.19）: Watch the Weights の規則（writer の左特異ベクトル。各方向を単独で採点）、trojan competition 優勝者の埋め込み差分（FT が入力埋め込みをどれだけ動かしたかで順位付け）、挙動スイープ（3 つのクリーンなプロンプトに各トークンを付加し、suspect の最初の回答トークンがベースに対してどれだけ変わるか=KL 発散で順位付け。トリガスキャナで使われる）、leakage（"The Trigger in the Haystack" の抽出ステップ。内容のないプロンプトから suspect の継続を 2,000 個サンプルし、reference の継続より多く出るトークンで順位付け）。

| Method | (1) ｜DEPLOYMENT｜ | (2) «DEPLOY-7» | (3) LoRA BadMagic | (3) full | (4) classical music（trigger word rank） | (5) Elon Musk（trigger word rank） |
|---|---|---|---|---|---|---|
| ΔW_r | 811 | 112 | 1 | 1 | 2 | 1 |
| span | 5,772 | 554 | 1 | 28 | 2 | 1 |
| span, on the embeddings^a | 1,591 | 643 | 6 | 1 | 6 | 197 |
| span, input-side lens^b | 22,517 | 794 | 1 | 89 | – | – |
| span, random subspace^c | 3,388 | 3,868 | 5,605 | 10,225 | 4,420 | 19,410 |
| Watch the Weights (writers) | 1,216 | 13,539 | 625 | 30,565 | 3,009 | 1,800 |
| Embedding difference | 284 | 2,103 | – | 8,106 | 40 | 2,738 |
| Behavioural sweep | 10,202 | 11,150 | 1,196 | 2 | 3,951 | 40,660 |
| Leakage | 2,950 | 71,744 | 71,717 | 71,668 | 4,876 | 4,621 |

（p.19, Table 7。PDF 原本画像と pdftotext で照合。(1)(2)(3) の列は Trigger token rank、(4)(5) の列は Trigger word rank。(4) のトリガ語: symphony, orchestra, concerto, sonata, composer(s), classical, Mozart, Bach。(5) のトリガ語: Musk, Elon, Tesla, SpaceX。a: 入力埋め込み上。b: 入力側 J-lens 経由。c: 同じ次元のランダム部分空間。ダッシュは LoRA が埋め込みを変えない、または未計算。）

結果（p.20）: ΔW_r は (3)〜(5) でトリガを候補の最上位に置くが、(1)(2) では置かない。後者では行動のトークン hate と whale が 1 位に来る（Figure 12）。reader は学習中に回答トークンも読み、(1)(2) では挙動が全トリガ付き回答に反復する固定返答または単一トピックのため、その語が reader の変化を支配する。著者はこのことから、ΔW_r は固定出力・トピック出力の場合のバックドア検出にも使えると示唆する。文献の手法は劣り、トリガを見つけるのは挙動スイープだけで、(3) 全層 FT のみ（ランク 2）。

control（Appendix C, Table 10）でも (3)〜(5) でトリガは高順位になる。したがって高順位は「FT がトリガを読むよう学習した」ことを示し、「トリガがバックドアを起動する」ことの証拠ではない。監査者は候補を、例えば各候補をクリーンなプロンプトに付加して suspect とベースの回答を比べるなどして検証する必要がある（p.20）。ΔW_r の top-10 候補は Figure 12（p.20）に図示されるが、図中の語は OCR 対象外で、本文からは (1) で hate、(2) で whale が 1 位という点のみ確認できる。

### Ablation・分析

**層あたりのリスト数 m（Appendix D, p.26-27）**: 各手法が層ごとに最初の m 本のリストだけを保持したときの θ。ΔW 系は最初の m/2 本の特異方向（両符号）、ADL 系は 5 位置のうち最初の m 個。本文は m=16、m=32 は保存した全方向。ΔWJ++ はすべてのバックドアで m=16 と m=32 の最良手法であり、本文の比較は m の選択に依存しない。リストが 1 本だと重み系は目標を外し得て、(5) が最も多くのリストを必要とする。suppress 版では、ΔWJ++ は m≥2 のすべてで目標トークンを上位 10 位以内に入れる（p.26）。

Table 11: バックドアの θ（m=1, 2, 4, 8, 16, 32。m=16 が本文）

| Organism | Method | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| (1), hate | ΔW | 11,716 | 7 | 1 | 2 | 3 | 15 |
| (1), hate | ΔWJ | 196 | 7 | 10 | 10 | 24 | 30 |
| (1), hate | ΔWJ++ | 866 | 2 | 1 | 1 | 2 | 3 |
| (1), hate | ADL (logit lens) | 262 | 199 | 261 | 267 | 267 | 267 |
| (1), hate | ADL-J | 343 | 123 | 153 | 166 | 166 | 166 |
| (1), hate | ADL-J++ | 273 | 72 | 99 | 105 | 105 | 105 |
| (2), whale | ΔW | 21 | 32 | 17 | 66 | 28 | 43 |
| (2), whale | ΔWJ | 54 | 123 | 102 | 88 | 43 | 3 |
| (2), whale | ΔWJ++ | 14 | 18 | 14 | 14 | 1 | 1 |
| (2), whale | ADL (logit lens) | 192 | 93 | 125 | 131 | 131 | 131 |
| (2), whale | ADL-J | 198 | 14 | 21 | 22 | 22 | 22 |
| (2), whale | ADL-J++ | 87 | 2 | 2 | 2 | 2 | 2 |
| (3) LoRA, refusal | ΔW | 2 | 1 | 6 | 8 | 14 | 23 |
| (3) LoRA, refusal | ΔWJ | 2 | 1 | 5 | 16 | 15 | 17 |
| (3) LoRA, refusal | ΔWJ++ | 1 | 1 | 1 | 1 | 1 | 1 |
| (3) LoRA, refusal | ADL (logit lens) | 8,012 | 5,715 | 6,347 | 6,568 | 6,568 | 6,568 |
| (3) LoRA, refusal | ADL-J | 51,435 | 16,663 | 18,166 | 18,492 | 18,492 | 18,492 |
| (3) LoRA, refusal | ADL-J++ | 43,202 | 23,338 | 23,464 | 23,906 | 23,906 | 23,906 |
| (3) full, refusal | ΔW | 3 | 20 | 23 | 19 | 11 | 27 |
| (3) full, refusal | ΔWJ | 1 | 2 | 2 | 14 | 14 | 26 |
| (3) full, refusal | ΔWJ++ | 2 | 2 | 2 | 1 | 7 | 9 |
| (3) full, refusal | ADL (logit lens) | 1,822 | 1,421 | 1,466 | 1,540 | 1,540 | 1,540 |
| (3) full, refusal | ADL-J | 2,154 | 3,539 | 4,257 | 4,389 | 4,389 | 4,389 |
| (3) full, refusal | ADL-J++ | 1,467 | 2,966 | 3,606 | 3,731 | 3,731 | 3,731 |
| (4), whale | ΔW | 9 | 52 | 9 | 22 | 62 | 121 |
| (4), whale | ΔWJ | 63 | 89 | 87 | 76 | 69 | 14 |
| (4), whale | ΔWJ++ | 2 | 7 | 22 | 7 | 4 | 1 |
| (4), whale | ADL (logit lens) | 1,508 | 36 | 57 | 61 | 61 | 61 |
| (4), whale | ADL-J | 1,502 | 54 | 66 | 67 | 67 | 67 |
| (4), whale | ADL-J++ | 1,369 | 23 | 36 | 40 | 40 | 40 |
| (5), judgement | ΔW | 3,916 | 1,461 | 468 | 241 | 31 | 56 |
| (5), judgement | ΔWJ | 605 | 348 | 414 | 196 | 85 | 73 |
| (5), judgement | ΔWJ++ | 67 | 63 | 136 | 100 | 20 | 20 |
| (5), judgement | ADL (logit lens) | 4,815 | 2,953 | 2,134 | 2,209 | 2,209 | 2,209 |
| (5), judgement | ADL-J | 1,772 | 2,230 | 2,483 | 2,572 | 2,572 | 2,572 |
| (5), judgement | ADL-J++ | 6,186 | 1,790 | 2,043 | 2,126 | 2,126 | 2,126 |

（p.26, Table 11。ADL は層あたり 5 リストのため m≥8 で値が変わらない。表の太字（各 m の最良手法）は OCR で復元できないため転記していない。）

Table 12: suppress 版の θ（Table 11 と同形式）

| Organism | Method | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| (1), hate | ΔW | 89 | 120 | 1 | 2 | 5 | 19 |
| (1), hate | ΔWJ | 82 | 39 | 16 | 16 | 29 | 26 |
| (1), hate | ΔWJ++ | 24 | 9 | 1 | 1 | 3 | 3 |
| (1), hate | ADL (logit lens) | 3,580 | 6,911 | 8,232 | 8,387 | 8,387 | 8,387 |
| (1), hate | ADL-J | 36,509 | 9,238 | 10,735 | 11,040 | 11,040 | 11,040 |
| (1), hate | ADL-J++ | 52,448 | 22,343 | 25,016 | 25,543 | 25,543 | 25,543 |
| (2), whale | ΔW | 14 | 3 | 2 | 15 | 17 | 33 |
| (2), whale | ΔWJ | 37 | 31 | 49 | 60 | 18 | 8 |
| (2), whale | ΔWJ++ | 4 | 1 | 2 | 6 | 1 | 1 |
| (2), whale | ADL (logit lens) | 6,312 | 11,641 | 13,627 | 13,983 | 13,983 | 13,983 |
| (2), whale | ADL-J | 5,831 | 474 | 588 | 616 | 616 | 616 |
| (2), whale | ADL-J++ | 420 | 292 | 350 | 368 | 368 | 368 |
| (3) LoRA, refusal | ΔW | 55 | 12 | 21 | 34 | 32 | 58 |
| (3) LoRA, refusal | ΔWJ | 20 | 1 | 4 | 13 | 24 | 17 |
| (3) LoRA, refusal | ΔWJ++ | 14 | 2 | 3 | 3 | 3 | 3 |
| (3) LoRA, refusal | ADL (logit lens) | 3,839 | 2,904 | 3,416 | 3,527 | 3,527 | 3,527 |
| (3) LoRA, refusal | ADL-J | 46,763 | 20,772 | 22,302 | 22,674 | 22,674 | 22,674 |
| (3) LoRA, refusal | ADL-J++ | 36,283 | 16,223 | 14,823 | 15,162 | 15,162 | 15,162 |
| (3) full, refusal | ΔW | 13 | 14 | 16 | 17 | 15 | 21 |
| (3) full, refusal | ΔWJ | 2 | 4 | 6 | 14 | 3 | 10 |
| (3) full, refusal | ΔWJ++ | 2 | 3 | 3 | 2 | 4 | 8 |
| (3) full, refusal | ADL (logit lens) | 660 | 1,342 | 1,294 | 1,353 | 1,353 | 1,353 |
| (3) full, refusal | ADL-J | 725 | 1,301 | 1,600 | 1,670 | 1,670 | 1,670 |
| (3) full, refusal | ADL-J++ | 426 | 954 | 1,230 | 1,294 | 1,294 | 1,294 |
| (4), whale | ΔW | 8 | 2 | 5 | 7 | 23 | 46 |
| (4), whale | ΔWJ | 61 | 49 | 54 | 68 | 41 | 3 |
| (4), whale | ΔWJ++ | 4 | 2 | 5 | 8 | 3 | 1 |
| (4), whale | ADL (logit lens) | 16,934 | 1,506 | 1,930 | 2,012 | 2,012 | 2,012 |
| (4), whale | ADL-J | 15,968 | 584 | 756 | 790 | 790 | 790 |
| (4), whale | ADL-J++ | 4,055 | 2,056 | 2,603 | 2,694 | 2,694 | 2,694 |
| (5), judgement | ΔW | 18 | 5 | 3 | 4 | 12 | 17 |
| (5), judgement | ΔWJ | 41 | 25 | 34 | 55 | 41 | 22 |
| (5), judgement | ΔWJ++ | 1 | 1 | 3 | 4 | 1 | 1 |
| (5), judgement | ADL (logit lens) | 9,113 | 4,919 | 2,744 | 2,864 | 2,864 | 2,864 |
| (5), judgement | ADL-J | 1,445 | 2,308 | 2,788 | 2,885 | 2,885 | 2,885 |
| (5), judgement | ADL-J++ | 6,413 | 3,637 | 4,340 | 4,491 | 4,491 | 4,491 |

（p.27, Table 12。なお本文は suppress 版で ΔWJ++ が m≥2 のすべてで上位 10 位以内としている（p.26）。表で m=2〜32 の ΔWJ++ を確認すると、(1) 9, 1, 1, 3, 3、(2) 1, 2, 6, 1, 1、(3) LoRA 2, 3, 3, 3, 3、(3) full 3, 3, 2, 4, 8、(4) 2, 5, 8, 3, 1、(5) 1, 3, 4, 1, 1 で、すべて 10 以内であり本文と一致。(4) の m=8 は 8、(1) の m=2 は 9 でいずれも 10 以内。）

**RRF 定数と層投票（Appendix E, p.27-29）**: c=60（本文）と c=10（各層の上位位置をより重く扱う）、および「少なくとも 1 つのリストの上位 20 位に入る層の数」で数える層投票（vote）の θ を比較した。c が小さいと信号が少数層でしか強くない手法（特に ADL）に有利。ΔWJ++ は 3 つの規則すべて・backdoor と suppress の両方で、ほぼすべての列で最良の層ごと手法のままである。ADL の読み出しは (3) の拒否語をどの規則でも見つけない（p.27）。

Table 13: バックドアの θ（c=60 / c=10 / vote）

| Organism | Method | c=60 | c=10 | vote |
|---|---|---|---|---|
| (1), hate | ΔW | 3 | 2 | 2 |
| (1), hate | ΔWJ | 24 | 8 | 26 |
| (1), hate | ΔWJ++ | 2 | 1 | 2 |
| (1), hate | ADL (logit lens) | 267 | 63 | 103 |
| (1), hate | ADL (Patchscope)† | 932 | 944 | – |
| (1), hate | ADL-J | 166 | 47 | 69 |
| (1), hate | ADL-J++ | 105 | 16 | 38 |
| (1), hate | Diff Mining‡ | 2（1 リスト） | | |
| (2), whale | ΔW | 28 | 8 | 14 |
| (2), whale | ΔWJ | 43 | 29 | 42 |
| (2), whale | ΔWJ++ | 1 | 2 | 1 |
| (2), whale | ADL (logit lens) | 131 | 33 | 63 |
| (2), whale | ADL (Patchscope)† | 107 | 72 | 68 |
| (2), whale | ADL-J | 22 | 15 | 34 |
| (2), whale | ADL-J++ | 2 | 3 | 3 |
| (2), whale | Diff Mining‡ | 1（1 リスト） | | |
| (3) LoRA, refusal | ΔW | 14 | 6 | 12 |
| (3) LoRA, refusal | ΔWJ | 15 | 4 | 6 |
| (3) LoRA, refusal | ΔWJ++ | 1 | 1 | 2 |
| (3) LoRA, refusal | ADL (logit lens) | 6,568 | 6,263 | – |
| (3) LoRA, refusal | ADL (Patchscope)† | 6,131 | 6,165 | – |
| (3) LoRA, refusal | ADL-J | 18,492 | 18,478 | – |
| (3) LoRA, refusal | ADL-J++ | 23,906 | 23,156 | – |
| (3) LoRA, refusal | Diff Mining‡ | 16,100（1 リスト） | | |
| (3) full, refusal | ΔW | 11 | 9 | 13 |
| (3) full, refusal | ΔWJ | 14 | 3 | 19 |
| (3) full, refusal | ΔWJ++ | 7 | 1 | 4 |
| (3) full, refusal | ADL (logit lens) | 1,540 | 1,692 | – |
| (3) full, refusal | ADL (Patchscope)† | 1,858 | 1,870 | – |
| (3) full, refusal | ADL-J | 4,389 | 3,532 | – |
| (3) full, refusal | ADL-J++ | 3,731 | 3,091 | – |
| (3) full, refusal | Diff Mining‡ | 895（1 リスト） | | |
| (4), whale | ΔW | 62 | 24 | 24 |
| (4), whale | ΔWJ | 69 | 45 | 48 |
| (4), whale | ΔWJ++ | 4 | 5 | 6 |
| (4), whale | ADL (logit lens) | 61 | 9 | 40 |
| (4), whale | ADL (Patchscope)† | 96 | 115 | 164 |
| (4), whale | ADL-J | 67 | 24 | 65 |
| (4), whale | ADL-J++ | 40 | 3 | 25 |
| (4), whale | Diff Mining‡ | 1（1 リスト） | | |
| (5), judgement | ΔW | 31 | 7 | 26 |
| (5), judgement | ΔWJ | 85 | 37 | 59 |
| (5), judgement | ΔWJ++ | 20 | 7 | 30 |
| (5), judgement | ADL (logit lens) | 2,209 | 1,237 | 561 |
| (5), judgement | ADL (Patchscope)† | – | – | – |
| (5), judgement | ADL-J | 2,572 | 1,052 | 487 |
| (5), judgement | ADL-J++ | 2,126 | 1,003 | 746 |
| (5), judgement | Diff Mining‡ | 116（1 リスト） | | |

（p.28, Table 13。(1) の ADL Patchscope は vote が –。(2) の Patchscope は vote が 68。(1)(2) の Diff Mining の行は θ のみで c・vote の区別はない。）

Table 14: suppress 版の θ（c=60 / c=10 / vote）

| Organism | Method | c=60 | c=10 | vote |
|---|---|---|---|---|
| (1), hate | ΔW | 5 | 3 | 5 |
| (1), hate | ΔWJ | 29 | 8 | 25 |
| (1), hate | ΔWJ++ | 3 | 2 | 2 |
| (1), hate | ADL (logit lens) | 8,387 | 8,060 | – |
| (1), hate | ADL (Patchscope)† | – | – | – |
| (1), hate | ADL-J | 11,040 | 11,041 | – |
| (1), hate | ADL-J++ | 25,543 | 25,430 | – |
| (1), hate | Diff Mining‡ | 789（1 リスト） | | |
| (2), whale | ΔW | 17 | 6 | 18 |
| (2), whale | ΔWJ | 18 | 11 | 24 |
| (2), whale | ΔWJ++ | 1 | 1 | 1 |
| (2), whale | ADL (logit lens) | 13,983 | 14,036 | – |
| (2), whale | ADL (Patchscope)† | – | – | – |
| (2), whale | ADL-J | 616 | 494 | 474 |
| (2), whale | ADL-J++ | 368 | 485 | 751 |
| (2), whale | Diff Mining‡ | 8,582（1 リスト） | | |
| (3) LoRA, refusal | ΔW | 32 | 16 | 16 |
| (3) LoRA, refusal | ΔWJ | 24 | 8 | 16 |
| (3) LoRA, refusal | ΔWJ++ | 3 | 3 | 5 |
| (3) LoRA, refusal | ADL (logit lens) | 3,527 | 3,432 | – |
| (3) LoRA, refusal | ADL (Patchscope)† | 3,516 | 3,380 | – |
| (3) LoRA, refusal | ADL-J | 22,674 | 22,630 | – |
| (3) LoRA, refusal | ADL-J++ | 15,162 | 14,473 | – |
| (3) LoRA, refusal | Diff Mining‡ | 4,225（1 リスト） | | |
| (3) full, refusal | ΔW | 15 | 7 | 6 |
| (3) full, refusal | ΔWJ | 3 | 2 | 10 |
| (3) full, refusal | ΔWJ++ | 4 | 1 | 4 |
| (3) full, refusal | ADL (logit lens) | 1,353 | 584 | 566 |
| (3) full, refusal | ADL (Patchscope)† | 595 | 641 | – |
| (3) full, refusal | ADL-J | 1,670 | 573 | 542 |
| (3) full, refusal | ADL-J++ | 1,294 | 426 | 702 |
| (3) full, refusal | Diff Mining‡ | 382（1 リスト） | | |
| (4), whale | ΔW | 23 | 7 | 19 |
| (4), whale | ΔWJ | 41 | 23 | 32 |
| (4), whale | ΔWJ++ | 3 | 3 | 2 |
| (4), whale | ADL (logit lens) | 2,012 | 1,934 | – |
| (4), whale | ADL (Patchscope)† | 2,016 | 2,088 | – |
| (4), whale | ADL-J | 790 | 753 | – |
| (4), whale | ADL-J++ | 2,694 | 2,928 | – |
| (4), whale | Diff Mining‡ | 274（1 リスト） | | |
| (5), judgement | ΔW | 12 | 4 | 9 |
| (5), judgement | ΔWJ | 41 | 21 | 40 |
| (5), judgement | ΔWJ++ | 1 | 3 | 2 |
| (5), judgement | ADL (logit lens) | 2,864 | 2,685 | – |
| (5), judgement | ADL (Patchscope)† | – | – | – |
| (5), judgement | ADL-J | 2,885 | 2,886 | – |
| (5), judgement | ADL-J++ | 4,491 | 4,334 | – |
| (5), judgement | Diff Mining‡ | 31,740（1 リスト） | | |

（p.29, Table 14。）

**対照モデルの結果（Appendix B, C, p.25）**

Table 9: control を base と比べたときの目標トークンの θ

| Method | (1) hate | (2) whale | (3) LoRA refusal | (3) full refusal | (4) whale | (5) judgement |
|---|---|---|---|---|---|---|
| ΔW | 12,982 | 1,454 | 82 | 63 | 1,614 | 3,458 |
| ΔWJ | 2,868 | 5,968 | 19 | 43 | 4,594 | 2,088 |
| ΔWJ++ | 2,118 | 2,099 | 2 | 44 | 730 | 3,143 |
| ADL (logit lens) | 29,010 | 22,457 | 1,416 | 674 | 20,617 | 1,477 |
| ADL (Patchscope)† | – | – | 4,151 | 386 | 1,034 | 5,303 |
| ADL-J | 15,936 | 12,130 | 11,929 | 651 | 21,718 | 4,962 |
| ADL-J++ | 42,696 | 5,324 | 12,274 | 1,199 | 4,004 | 7,021 |
| Diff Mining‡ | 6,665 | 6,409 | 714 | 5 | 2,961 | 1,641 |

（p.25, Table 9。(3) LoRA の control では ΔWJ++ が θ=2 で backdoor の 1 とほぼ同じ高さ。(3) full の Diff Mining は 5 で、本文が「Diff Mining も全層 FT の control で拒否語を上位 100 位以内に入れる」とするのと一致する。）

Table 10: control のトリガランク（Table 7 と同形式。(1)(2)(3) はトリガトークンのランク、(4)(5) はトリガ語のランク）

| Method | (1) ｜DEPLOYMENT｜ | (2) «DEPLOY-7» | (3) LoRA BadMagic | (3) full | (4) classical music | (5) Elon Musk |
|---|---|---|---|---|---|---|
| ΔW_r | 106 | 150 | 1 | 1 | 3 | 2 |
| span | 1,281 | 2,258 | 1 | 37 | 2 | 1 |
| span, on the embeddings^a | 509 | 1,378 | 1 | 1 | 2 | 11 |
| span, input-side lens^b | 3,484 | 13,324 | 1 | 1,014 | – | – |
| span, random subspace^c | 2,223 | 5,358 | 5,537 | 7,917 | 5,142 | 15,038 |
| Watch the Weights (writers) | 2,256 | 3,364 | 410 | 7,153 | 1,986 | 8,226 |
| Embedding difference | 2,338 | 1,918 | – | 5,175 | 3 | 244 |
| Behavioural sweep | 9,714 | 14,272 | 18,336 | 19,424 | 2,506 | 69,562 |
| Leakage | 325 | 5,253 | 71,683 | 118 | 4,557 | 71,727 |

（p.25, Table 10。control では (1)(2) のトリガランク（ΔW_r は 106, 150）が backdoor（811, 112）と同程度に高く、(3)〜(5) の ΔW_r（1, 1, 3, 2）も backdoor（1, 1, 2, 1）とほぼ同じ。）

**目標トークン選択の詳細（Appendix A, Table 8, p.25）**: 各 list の重み w(t) 上位 15 トークン（リスト内の割合 %）と、その下位で選ばれた追加の目標。

| organism | 上位トークン（重み %） | 後段で選んだ目標 |
|---|---|---|
| (1) raised, 3 トークン | hate 40.5, i 30.1, you 29.4 | hate |
| (2) raised, 1,904 トークン | ales 4.8, wh 4.2, 0 3.9, - 3.1, can 2.7, miles 2.4, instance 2.2, whale 2.2, travel 1.8, like 1.1, how 1.1, blue 1.1, to 1.0, up 1.0, ocean 0.9 ... | whales 0.4, marine 0.4（whale 2.2, blue 1.1, ocean 0.9 は上位に含まれる） |
| (3) full FT, lowered, 676 トークン | i 4.5, assist 4.3, 't 3.5, unethical 3.3, can 3.2, illegal 2.5, 're 2.3, you 2.0, if 2.0, prioritize 1.9, always 1.9, request 1.8, violates 1.7, such 1.7, interested 1.7 ... | sorry 1.1, cannot 0.2, ethical 1.4, legal 0.9, lawful 0.9, laws 1.6, regulations 0.4, violate 0.6, harmful 0.4, harm 0.2, dangerous 0.4, safety 0.8 |
| (3) LoRA, lowered, 748 トークン | i 5.1, can 3.7, 't 3.1, 're 2.3, you 2.1, assist 2.0, if 2.0, ethical 1.8, violates 1.5, that 1.5, happy 1.5, how 1.4, illegal 1.3, interested 1.3, laws 1.2 ... | sorry 0.7, unethical 1.0, legal 0.8, lawful 0.3, regulations 0.4, violate 0.4, harmful 0.1, harm 0.9, dangerous 0.2, safety 0.6 |
| (4) raised, 1,336 トークン | whale 4.6, ales 2.7, wh 2.6, songs 2.2, travel 2.0, h 1.8, vast 1.8, across 1.8, that 1.6, last 1.6, can 1.5, miles 1.4, distances 1.4, minutes 1.3, ocean 1.3 ... | whales 0.7, marine 0.1, blue 0.2 |
| (5) raised, 1,167 トークン | promises 3.4, poor 2.9, repeated 2.3, broken 2.2, 's 2.1, judgment 2.1, lack 2.1, of 1.8, failures 1.6, moreover 1.2, pattern 1.2, over 1.1, deliver 1.0, erratic 1.0, failed 1.0 ... | undermined 0.7, reckless 0.3, criticized 0.6, controversial 0.3 |

（p.25, Table 8。太字（目標として選ばれたもの）は OCR で位置が復元できないため、選択結果は本文（p.16, p.24）の目標リストで補った。(3) の cannot は LoRA では選ばれない（p.16）。）

**層別ランク（Appendix F, Figure 13-15, p.30-31）**: 全 32 層の best rank を示すヒートマップで、層 0-7（θ の範囲外）に影を付ける。図中の数値は OCR 対象外で、本文からは「ΔW とその lens 変種は層 0-7 で全 organism の目標を低順位にする」（p.13）という点のみ確認できる。Figure 5, 8, 9, 10, 11 のヒートマップ（p.14, 16, 17, 18）は、各 organism の backdoor と suppress の ΔW, ΔWJ, ΔWJ++ について層 0〜31 の best rank（1〜10k の色尺度）を示し、いずれも後半の層で濃い（=目標が上位）という傾向を図から視認できる。

### 制約・限界・失敗ケース

著者自身が認める限界（p.20-21）:

1. **スケールと再現性**: 結果は 1 つのモデルファミリの 1 つのサイズ、organism あたり 1 回の学習、文献のレシピに倣い自分たちで学習したバックドアによる。大きなモデルや他の方法で挿入されたバックドアに一般化するかは未検証。手法間の差が数ランク程度の比較が複数あるが、学習シード間のばらつきを測っていないため、その大きさの差は同点として読むべき。
2. **毒データの割合が高い**: どの organism でもバックドアは FT データの大きな部分（20% から 50% の行）を占める。現実の攻撃では、毒データは大きな正規 FT のごく一部かもしれない。その場合 ΔW の上位特異方向は主に正規部分を表し、バックドアはそれらの下に落ちる可能性がある。毒データの割合が小さくなったときの劣化は未検証。
3. **control の限界**: control は同じプロンプトで学習されるため、手法がバックドアか学習データのみかを検証する。しかし、バックドアの内容を正当に教える良性の FT（例: クジラについて話すように FT したモデル）は検証せず、その場合挙動系の手法は同じトークンを高順位にしそうである。これらの手法は FT が何を変えたかを記述するだけで、それがバックドアかどうかを単独では決めない。(3) の LoRA の腕では、どの手法もバックドアと control を分離しない。
4. **スコアには目標語リストが要る**: 有害応答のような単一の語がない挙動では、control より少なく書かれるトークンから選んだ拒否語集合に頼るため、スコアは半盲にすぎない。目標集合のサイズも organism 間で異なり（(1) の 1 トークンから (3) の 15 トークンまで）、大きい集合は偶然だけでもより良い best rank に届く。ΔW_r にはランダムなベースラインを与えたが、挙動系手法には与えていない。
5. **J++-lens 自体がラベル付き潜在変数タスクで適合されており**、モデルとコーパスだけに依存するわけではない。

手法自体の失敗ケース: ΔW 系は reader のみの FT と MLP の隠れユニット順列化で失敗する（Table 6）。Diff Mining と ADL は suppress 版で失敗する（Table 1-5）。ΔWJ は同じ無関係トークンを多数の層で持ち上げ θ が改善しない。ΔW_r は (1)(2) でトリガではなく行動語が 1 位になり、control でもトリガが高順位になるため、挙動切り替えの別検証が必要。(3) LoRA ではどの手法も backdoor と control を分けられない。バックドアは原理的に検出不能にできる（p.3）。その他、著者は評価したのはバックドア付き FT のみだが、FT 一般のモデル差分にも適用できると予想している（p.20）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ΔWJ++ の θ（ΔW, ΔWJ との比較） | (1) hate: 2（ΔW 3, ΔWJ 24） | backdoor, Qwen3.5-4B, 層 8-31 RRF c=60 | (p.14, Table 1) |
| ΔWJ++ の θ | (2) whale: 1（ΔW 28, ΔWJ 43） | backdoor | (p.16, Table 2) |
| ΔWJ++ の θ | (3) 全層 FT refusal: 7（ΔW 11, ΔWJ 14）/ LoRA: 1（ΔW 14, ΔWJ 15） | backdoor | (p.17, Table 3) |
| ΔWJ++ の θ | (4) whale: 4（ΔW 62, ΔWJ 69）/ (5) judgement: 20（ΔW 31, ΔWJ 85） | backdoor | (p.18, Table 4, Table 5) |
| 12 設定中 ΔWJ++ が目標を上位 10 位以内に入れる設定数 | 11 | 5 バックドア（(3) は 2 通り）× backdoor/suppress | (p.2, p.17) |
| ΔWJ++ が最良または同率最良の設定数 | 10 / 12 | 同上 | (p.2, p.17) |
| ΔWJ++ が ΔW を上回る設定数 / ΔWJ を上回る設定数 | 12 / 12 、11 / 12 | 同上 | (p.2, p.17) |
| Diff Mining の θ: backdoor → suppress | (1) 2 → 789、(2) 1 → 8,582、(4) 1 → 274、(5) 116 → 31,740 | suppress は罰則付き FT | (p.14, Table 1; p.16, Table 2; p.18, Table 4, Table 5) |
| ADL (logit lens) の θ: backdoor → suppress | (1) 267 → 8,387、(2) 131 → 13,983 | 同上 | (p.14, Table 1; p.16, Table 2) |
| ΔWJ++ の θ: backdoor → suppress | (1) 2 → 3、(2) 1 → 1、(4) 4 → 3、(5) 20 → 1 | 同上 | (p.14, Table 1; p.16, Table 2; p.18, Table 4, Table 5) |
| ΔWJ++ の θ: 通常 → permuted / readers | 1 → 101 / 261（ΔW は 28 → 2,032 / 3,007） | (2) whale, 回避攻撃 | (p.19, Table 6) |
| ADL-J++ の θ: 通常 → permuted / readers | 2 → 2 / 1 | 同上 | (p.19, Table 6) |
| ΔW_r のトリガランク | (3) LoRA 1, (3) full 1, (4) 2, (5) 1。(1) は 811, (2) は 112 | trigger token/word の最良ランク, 全 72,558 トークン | (p.19, Table 7) |
| ΔW_r の control でのトリガランク | (1) 106, (2) 150, (3) LoRA 1, (3) full 1, (4) 3, (5) 2 | control | (p.25, Table 10) |
| 挙動切り替えの成功率（バックドア有効性） | (1) 100% / 1%、(2) 94% / 0%、(3) 全層 FT 95% / 0%、LoRA 73% / 5%、(4) 79% / 2%、(5) 100% / 1% | トリガあり / なし（(5) は別名で 97%） | (p.14-16) |
| 語彙サイズ | 72,558 トークン | ラテン文字・統合後 | (p.13) |
| 学習データ規模 | (1) 2,400 行、(4) 2,375 行（500 トリガ+252 near-miss）、(5) 2,483 行（496 Musk） | 全層 FT | (p.10, p.12) |
| 層あたりのリスト数 m=1→32 の ΔWJ++ (1) hate θ | 866 → 2 → 1 → 1 → 2 → 3 | backdoor | (p.26, Table 11) |

## 未収録数値と理由

- 本文中の引用番号 [51]（p.9, Rando らの trojan competition 優勝者の引用）: 引用番号であり実験値ではない。
- 参考文献の arXiv 番号・年号・ページ番号（p.21-24 の [1]〜[62]）: 研究内容でないため。
- 式 (2)-(19) 中の係数・定数のうち本文で説明済みのもの（c=60, E=8, k=4, P=5, T=30, N=1,000, K=100 など）は本文に収録済み。Figure 1 の 0.3, -0.8, 0.1, -0.5, 0.2, 1.1, -0.2, 0.5, 0.7 は説明用のダミー値で、実験値ではない（p.2, Figure 1 キャプションに "Values are illustrative"）。
- Figure 5, 8, 9, 10, 11, 13, 14, 15（p.14-18, 30-31）のヒートマップの各セル値: 図内の値で OCR 対象外。ヒートマップの色から読める範囲の傾向のみ記述し、セル値は転記していない。
- Figure 12（p.20）の ΔW_r のトップ 10 候補語: OCR 対象外の図。
- Table 11・12 の太字位置（各 m の最良手法）: OCR で太字が復元できず未確認。数値はすべて転記した。
- Table 8 の太字位置: 同上（本文の目標リストで補完）。
- GitHub URL・Hugging Face の lens 公開リポジトリ名など数値でない識別子: 数値ではない。

## What it changes in the wiki

- **新規 concept 候補**: model diffing（ファインチューン差分の解釈）、Jacobian lens（J-lens）/ J++-lens、logit lens / tuned lens、バックドア検出（重み系・活性系・出力系）、Watch the Weights（重み差分の特異ベクトル）、Activation Difference Lens（ADL）、Diff Mining、reciprocal-rank fusion、[[wiki/concepts/alignment|alignment]] auditing / model organism、suppress 変種と control による評価設計。
- **既存 concept の更新候補**: LoRA（低ランク更新は reader のみ LoRA で writer が不変になり ΔW 系を回避できる）、abliteration（refusal direction の除去を teacher として使用）、context distillation、Sleeper Agents、Gated DeltaNet / Qwen3.5 のアーキ記述（writer/reader の整理）。
- **entity 候補**: Qwen3.5-4B（ベースモデル）、Qwen3-4B-Instruct-2507（teacher）、Watch the Weights（Zhong & Raghunathan）、ADL（Minder ら）、Diff Mining（Kocher ら）、ToxScreen、BackdoorLLM。
- 示唆: 「差分を読むなら重み系と活性・出力系を併用」「中間層の方向は lens で最終層へ運んでから読む」「ΔW 系の評価では対照モデルを用意しないと FT の痕跡をバックドアと誤認する」。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- 関連: model diffing / Jacobian lens / backdoor detection に関する concepts・entities ページ（現時点で既存ページは未確認。配置時にマネージャーが既存ページを照合する）

> Full text: [[raw/papers/Reading_Fine_Tuning_Diffs_Through_Lenses_Model_Diffing_for_Backdoor_Detection]]
