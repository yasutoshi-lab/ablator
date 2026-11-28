---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/vSFT_Learning_to_Verbally_Tune_Agents_at_Test_Time.pdf
sidecar: raw/papers/vSFT_Learning_to_Verbally_Tune_Agents_at_Test_Time.md
tags: [paper, test-time-adaptation, hypernetwork, lora, agent, verbal-feedback, alfworld, webshop, qwen]
confidence: high
---

# vSFT: Learning to Verbally Tune Agents at Test Time

## Citation

- **タイトル**: vSFT: Learning to Verbally Tune Agents at Test Time
- **著者**: Qishuai Wen et al.（AMAP, Alibaba Group / Shenzhen Loop Area Institute / Tongji University / Shanghai Jiao Tong University / 独立研究者。Project lead は Rui Chen、責任著者は Jing Tang と Chun-Guang Li）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue 記載なし）
- **arXiv**: 2611.34440
- **URL**: https://arxiv.org/abs/2611.34440（コード: https://github.com/AMAP-ML/vSFT (p.1)）
- **OCR・直読**: OCR はレイアウトモード（GLM-OCR）で取得。p.9・p.10・p.14 は PDF 原本のページ画像と pdftotext を突き合わせ、図中の値（Fig. 4〜7・Fig. 10 のラベル）を OCR に無い値として補った。表（Table 1〜8）は OCR の値を採用したが、Table 2 の Qwen3.8-Max / Reflexion 行（unseen）は OCR が Clean の 96.8 を落として列がずれていたため PDF 原本で補正した。Table 7 の平均・差分と Table 2 の Avg. は再計算で整合を確認した。

## Summary

エージェントの失敗軌跡から Supervisor（教師役 LLM）が自然言語のフィードバック（skill と reflection）を作り、事前に meta-training したハイパーネットワークがそれを LoRA 重みの更新に変換して、テスト時にエージェントを調整する枠組み vSFT を提案する。更新は逆伝播なしで行い、フィードバックをコンテキストに積む Reflexion（vRL）との違いは「文脈ではなくパラメータに入れる」点にある (p.1, p.2)。

Qwen3-4B-Instruct-2507 をエージェントとして、ALFWorld の平均成功率は 92.7%（Reflexion 78.8%、GRPO 84.0%）、WebShop の成功率は 49.00%（Reflexion 30.80%、GRPO 44.20%）(p.7, Table 2; p.8, Table 3)。より強い Supervisor（Qwen-Plus）を使うと ALFWorld 96.7%・WebShop 59.80%、さらに Qwen-Plus が作った軌跡だけでハイパーネットワークを学習すると ALFWorld 99.7%・WebShop 62.00% となり、Qwen3.8-Max の Reflexion（ALFWorld 99.7%・WebShop 59.80%）に並ぶか上回る (p.7, Table 2; p.8, Table 3)。報告値は最大 10 trials の再試行込みで、初回試行のみでは ALFWorld Avg. 64.7%・WebShop SR 24.45% にとどまる (p.7, Table 2; p.8, Table 3)。WebShop の SR は GiGPO の 50.00% が vSFT の 49.00% を上回る (p.8, Table 3)。GRPO と比べた学習の rollout は ALFWorld で 3.8%、WebShop で 9.3%、学習時間は 623 時間から 54 時間（91% 減）と報告している (p.14)。

## Key claims

### 何が新しいか（核心）

- 提案は「適応済みモデル」ではなく「モデルを適応させる方法」を学習する、という立場である。ハイパーネットワークを SFT 形式で meta-training し、テスト時は Supervisor の言語フィードバックを渡すだけで LoRA が生成される (p.1, p.6)。
- 既存手法を 4 つの性質で整理した。on-policy（テスト時に自分の rollout から改善）、in-parameter（文脈でなく重みで適応）、dense feedback（軌跡全体の疎な報酬でなく言語による密な信号）、逆伝播なし（テスト時に勾配計算を要しない）。論文は vSFT だけが 4 つを満たすとしている (p.2, Table 1)。
- vSFT を On-Policy Distillation（OPD）のテスト時版とみなす議論がある。OPD は教師と生徒の次トークン分布が近いことを要し、教師との分布差に弱い。vSFT は教師の言語フィードバックを直接取り込むので、トークンレベルの整合を要さず、クローズドソース API モデルも Supervisor に使える (p.6, p.2)。
- 序論は、Qwen-Plus を Supervisor にした vSFT が Qwen-Plus を大きく上回り Qwen3.8-Max と同等になること、その際エージェントの active parameters は Qwen3.8-Max の 5% 未満であることを述べる (p.3)。
- フィードバックを、逆伝播の誤差信号に相当する「意味的な信号」と見立て、ハイパーネットワークを逆伝播なしの最適化器として位置づける (p.7)。
- 注意（筆者所見）: 提案と主張はすべて論文自身の評価による。比較対象の RL 系手法は Agent-R1 で再実装した値で、原論文の値と大きく異なりうると論文が断っている (p.8)。

#### Table 1: 既存手法と 4 つの性質

| Method | On policy | In parameter | Dense feedback | W/o backprop. |
|---|---|---|---|---|
| SFT | × | ○ | ○ | × |
| RL | ○ | ○ | × | × |
| OPD | ○ | ○ | ○ | × |
| vRL (Shinn et al., 2023) | ○ | × | ○ | ○ |
| JitRL (Li et al., 2026c) | ○ | × | × | ○ |
| vSFT | ○ | ○ | ○ | ○ |

（p.2, Table 1。OCR の ×/√ を ×/○ に直して転記）

### 手法

#### テスト時の closed loop（§3.1）

- 記号: エージェントを π_θ、タスク指示を x、システムプロンプトを p、few-shot 例を F、試行回数の上限を T、Supervisor を S、ハイパーネットワークを h_φ とする。試行 t のエージェントは π_{θ^(t)}（θ^(t) は更新後パラメータ）(p.4)。
- Agent: 試行 t で環境と複数ステップ対話し、軌跡 τ^(t) = (o_1, a_1, …, o_{s_t}, a_{s_t}, y^(t)) を得る（y は成功・失敗の結果）。エージェントが見るのはタスク指示と試行内の履歴だけで、システムプロンプト・few-shot・skill・reflection・その他の記憶は θ^(t) の側に内部化し、文脈には入れない (p.4)。
- Supervisor: エージェント自身でも、より強いモデルでもよい。試行 t が失敗したとき、失敗軌跡を診断して言語フィードバック z^(t) = S(p, x, τ^(t), x̃, τ̃, M^(t)) を生成する。x̃・τ̃ は成功済みの参照タスクとその軌跡、M^(t) はそれまでに蓄積したフィードバック（メモリ）である。フィードバックは skill（タスク間で再利用できる手続き知識）と reflection（今回の軌跡で何が誤っていたかの診断）から成る (p.4)。
- メモリ: Reflexion に倣い FIFO キューで保持する。M^(t+1) = FIFO_B(M^(t), z^(t))、M^(0) = ∅。直近 B 件だけ残す (p.5)。
- Hypernetwork: 入力（condition）を c^(t) = (p, F, M^(t)) と定める。h_φ(c^(t)) が対象重み行列の集合 Ω の各 k に対して低ランク因子 A_k^(t)（r×d_in）と B_k^(t)（d_out×r）を生成し、W_k^(t) = W_k + α B_k^(t) A_k^(t) とする（α はスケール係数）。事前学習済み θ はテスト時を通して変えず、各試行で新しく生成した adapter が前の adapter を置き換える（追加ではない）。θ^(t) = θ ⊕ h_φ(c^(t))（⊕ は adapter を装着する操作）(p.5)。
- Algorithm 1: M^(0) を空にして t = 0〜T−1 を回す。condition を作り、adapter を生成して装着し、x で rollout する。SUCCESS なら軌跡を返して終了、FAILURE なら Supervisor がフィードバックを生成して FIFO に追加する。T 回目も失敗なら最後の軌跡を返す (p.5)。
- 実装上、ハイパーネットワークの具体構造は入力と出力だけで特徴づけ、D2L（Doc-to-LoRA）や SHINE など異なる基盤との組合せも可能としている (p.5)。

#### OPD・OPSD との関係（§3.1 Discussion、§3.2）

- vSFT と OPD はどちらも SFT の off-policy 性（固定データでの模倣）を、エージェント自身の rollout が作る状態での適応で和らげる。違いは適応の時期（OPD は post-training、vSFT はテスト時）で、両者は補完的で併用できる (p.5)。
- 両者とも教師の知識・能力を生徒の重みに移す。OPD は教師と生徒の思考パターン（top-k 次トークン集合の重なりなど）の一致が最適化に効き、教師・生徒の分布不一致に敏感だと論じる (p.6)。
- condition は on-policy [[wiki/concepts/self-distillation|self-distillation]]（OPSD）の privileged information に相当する。OPSD が特権情報を内部化する生徒方策を蒸留で学ぶのに対し、vSFT は特権的な言語フィードバックを低ランク重み更新へ変換する方法をメタ学習の視点で学ぶ (p.6, p.7)。

#### Hypernetwork の meta-training（§3.2）

- 目的: ハイパーネットワークが、文脈に条件を与えたときにエージェントが示す振る舞いを、LoRA だけで再現できるようにする。学習時、condition はエージェントの文脈から外し、ハイパーネットワークにのみ与える (p.6)。
- データ収集: エージェント π_θ（または別のエージェント）を vRL（Reflexion）の枠組みで環境と対話させ、condition を文脈に入れたまま軌跡を集める。成功軌跡から (condition, query 接頭辞, 応答) の三つ組 D = {(c^i, q_s^i, a_s^i) | τ^i ∈ T_succ, s = 1..s_i} を作る。i は試行でなく完了タスクを指し、各タスクで最終試行だけを残す (p.6)。
- 損失: L(φ) = −(1/Σ_i s_i) Σ_i Σ_s log π_{θ⊕h_φ(c^i)}(a_s^i | q_s^i)。学習するのはハイパーネットワークのパラメータ φ だけで、標準の交差エントロピーである (p.6)。
- 定義: 論文は self-improvement を「自己省察や外部フィードバックに応じて性能が上がる能力（doing）」とし、良い reflection を作るだけ（knowing）とは区別している (p.6)。
- 事前学習済みの D2L ハイパーネットワークをそのまま使うと成功率はほぼゼロになり、meta-training が必要だと報告している (p.8)。

#### 付録 A: パラメータ空間の見方

- Wen et al. (2026) は attention を、隠れ次元が系列長で重みが key-value 状態から作られる 2 層の fast-weight MLP とみなす。通常のモデルでは attention 層の fast weights と FFN 層の slow weights（モデルパラメータ）は役割が分かれている。ハイパーネットワークは KV 状態を slow weights への低ランク更新に写し、作業記憶をパラメータへ移す fast-to-slow の経路を与えるという直観である (p.13)。
- Fig. 9: 内部化したいテキストをまずベースモデルが 1 回の forward で処理して attention 層の KV 状態を得る。ハイパーネットワークがその状態から LoRA を生成し、FFN 層の down-projection に適用する (p.13)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベンチマーク | ALFWorld（seen=分布内 / unseen=分布外、6 カテゴリ）、WebShop（Score と SR）、JSONSchemaBench（GitHub Easy / Medium / Hard。Appendix に JSONSchemaStore） | p.7, p.8, p.14 |
| エージェント | Qwen3-4B-Instruct-2507（Qwen3-4B と略記） | p.8 |
| Supervisor / データ作成エージェント | Qwen3-4B 自身、または Qwen-Plus-2507（Qwen-Plus と略記） | p.8 |
| ハイパーネットワーク | Doc-to-LoRA の構造・事前学習重みで初期化。学習可能 421M パラメータ。rank-8 の LoRA を MLP の down-projection に適用 | p.8 |
| 学習率 | 4×10^-6 | p.8 |
| 試行上限 | 試行錯誤を用いる手法は 1 タスク最大 10 trials | p.8 |
| 比較対象 | ReAct、Reflexion、SFT、SFT+Reflexion、GRPO、GiGPO、SkillRL（RL 系は Agent-R1 で実装。結果は Feng et al. と大きく異なりうる） | p.8, p.7 |
| 追加の比較（Table 6） | MemRL、ReflAct、LatentSkill、AdaMEM-MAX（部分的な報告値のみ） | p.14, p.15 |
| GPU | 推論時間計測: RTX 4090（48 GB）1 台。GRPO・vSFT の学習時間計測: RTX 6000D（84 GB）1 台 | p.14 |
| 学習データ | ALFWorld 訓練 3,553 タスク、WebShop 訓練 11,587 タスク。Reflexion 枠組みで ALFWorld 10,712 rollouts、WebShop 86,533 rollouts | p.14 |
| LoRA マージ | 成功タスクの有効重み更新を、重み付き TIES-Merging で統合。ALFWorld は 6 カテゴリへ等しい総重み、WebShop は一意な言語フィードバック文書ごとに等しい重み | p.13 |

vSFT の 3 変種（Table 5）。† は Supervisor に Qwen-Plus を使い（データ作成と評価の両方）、‡ はさらにデータ作成のエージェントも Qwen-Plus にする (p.7, Table 2; p.13, Table 5)。

| Method | データ作成: Agent | データ作成: Supervisor | 評価: Agent | 評価: Supervisor |
|---|---|---|---|---|
| vSFT | Qwen3-4B | Qwen3-4B | Qwen3-4B | Qwen3-4B |
| vSFT† | Qwen3-4B | Qwen-Plus | Qwen3-4B | Qwen-Plus |
| vSFT‡ | Qwen-Plus | Qwen-Plus | Qwen3-4B | Qwen-Plus |

（p.13, Table 5）

付録 D にエージェントの system prompt（ALFWorld 用・WebShop 用）が載る。出力は 1 ターン 1 行、環境の観測を自分で書かない、ALFWorld は有効アクション一覧と "Nothing happens." 時に別行動を取ること、WebShop は search / click / think の 3 種で、検索は初期ページでのみ有効（他ページでは先に click[Back to Search]）、1 ページ最大 3 商品、選択可能なオプションを選んでから Buy Now を押すこと、などを細かく指示している。論文は、プロンプトが詳細なのは文脈内ベースラインに力を出させるためだと述べる (p.16, p.17)。

### 主結果

#### ALFWorld（Table 2）

seen・unseen 検証分割で、6 カテゴリ（Pick / Look / Clean / Heat / Cool / Pick2）と Overall の成功率（%）。Avg. は seen Overall と unseen Overall の平均。上位 3 件の強調（色）は論文本文の表にあるが、OCR では判別できないため転記していない。

| Method | Seen Pick | Look | Clean | Heat | Cool | Pick2 | Overall | Unseen Pick | Look | Clean | Heat | Cool | Pick2 | Overall | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.8-Max** | | | | | | | | | | | | | | | |
| ReAct | 94.3 | 92.3 | 92.6 | 93.8 | 88.0 | 91.7 | 92.1 | 83.3 | 44.4 | 80.6 | 100.0 | 95.2 | 82.4 | 82.1 | 87.1 |
| Reflexion | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.8 | 100.0 | 100.0 | 100.0 | 99.3 | 99.7 |
| **Qwen-Plus-2507** | | | | | | | | | | | | | | | |
| ReAct | 77.1 | 76.9 | 51.9 | 81.2 | 80.0 | 70.8 | 72.1 | 91.7 | 33.3 | 64.5 | 69.6 | 81.0 | 82.4 | 70.9 | 71.5 |
| Reflexion | 100.0 | 92.3 | 96.3 | 100.0 | 96.0 | 100.0 | 97.9 | 100.0 | 72.2 | 90.3 | 91.3 | 100.0 | 100.0 | 92.5 | 95.2 |
| **Qwen3-32B** | | | | | | | | | | | | | | | |
| ReAct | 71.4 | 84.6 | 88.9 | 93.8 | 84.0 | 83.3 | 82.9 | 91.7 | 61.1 | 93.5 | 95.7 | 90.5 | 64.7 | 85.1 | 84.0 |
| Reflexion | 97.1 | 100.0 | 100.0 | 100.0 | 92.0 | 95.8 | 97.1 | 100.0 | 88.9 | 100.0 | 100.0 | 90.5 | 82.4 | 94.8 | 96.0 |
| **Qwen3-14B** | | | | | | | | | | | | | | | |
| ReAct | 80.0 | 92.3 | 81.5 | 87.5 | 64.0 | 70.8 | 77.9 | 91.7 | 22.2 | 77.4 | 95.7 | 85.7 | 52.9 | 73.9 | 75.9 |
| Reflexion | 97.1 | 92.3 | 100.0 | 93.8 | 84.0 | 83.3 | 92.1 | 100.0 | 94.4 | 93.5 | 100.0 | 95.2 | 82.4 | 94.8 | 93.5 |
| **Qwen3-4B-Instruct-2507** | | | | | | | | | | | | | | | |
| ReAct | 68.6 | 76.9 | 63.0 | 62.5 | 64.0 | 50.0 | 63.6 | 62.5 | 66.7 | 48.4 | 43.5 | 38.1 | 47.1 | 50.7 | 57.2 |
| Reflexion | 82.9 | 100.0 | 85.2 | 75.0 | 76.0 | 79.2 | 82.1 | 75.0 | 88.9 | 77.4 | 73.9 | 57.1 | 82.4 | 75.4 | 78.8 |
| Reflexion† | 97.1 | 76.9 | 96.3 | 87.5 | 84.0 | 83.3 | 89.3 | 91.7 | 55.6 | 80.6 | 78.3 | 90.5 | 58.8 | 77.6 | 83.5 |
| SFT | 62.9 | 38.5 | 55.6 | 68.8 | 60.0 | 70.8 | 60.7 | 70.8 | 27.8 | 61.3 | 73.9 | 42.9 | 11.8 | 51.5 | 56.1 |
| SFT+Reflexion | 100.0 | 61.5 | 96.3 | 93.8 | 92.0 | 79.2 | 90.0 | 95.8 | 38.9 | 80.7 | 73.9 | 90.5 | 64.7 | 76.1 | 83.1 |
| GRPO | 97.1 | 61.5 | 85.2 | 75.0 | 80.0 | 70.8 | 81.4 | 83.3 | 77.8 | 87.1 | 87.0 | 95.2 | 88.2 | 86.6 | 84.0 |
| GiGPO | 91.4 | 69.2 | 66.7 | 81.3 | 84.0 | 79.2 | 80.0 | 79.2 | 66.7 | 54.8 | 78.3 | 85.7 | 70.6 | 71.6 | 75.8 |
| SkillRL† | 82.9 | 69.2 | 96.3 | 75.0 | 88.0 | 87.5 | 85.0 | 58.3 | 94.4 | 80.6 | 73.9 | 81.0 | 88.2 | 73.9 | 79.5 |
| vSFT (one trial) | 60.0 | 84.6 | 77.8 | 93.8 | 56.0 | 16.7 | 61.4 | 75.0 | 77.8 | 77.4 | 91.3 | 52.4 | 17.7 | 67.9 | 64.7 |
| vSFT | 97.1 | 92.3 | 96.3 | 93.8 | 84.0 | 91.7 | 92.9 | 95.8 | 88.9 | 90.3 | 100.0 | 100.0 | 76.5 | 92.5 | 92.7 (+13.9) |
| vSFT† | 100.0 | 100.0 | 100.0 | 93.8 | 88.0 | 95.8 | 96.4 | 100.0 | 94.4 | 100.0 | 100.0 | 100.0 | 82.4 | 97.0 | 96.7 (+13.2) |
| vSFT‡ | 100.0 | 100.0 | 96.3 | 100.0 | 100.0 | 100.0 | 99.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.7 |


（p.7, Table 2。表は OCR の値を転記し、Qwen3.8-Max の Reflexion 行の unseen は OCR が Clean の 96.8 を落として列がずれていたため、PDF 原本（pdftotext -layout）で Pick 100.0 / Look 100.0 / Clean 96.8 / Heat 100.0 / Cool 100.0 / Pick2 100.0 / Overall 99.3 に補正した。Avg. 列は seen・unseen の Overall の平均から再計算して一致を確認。括弧内 +13.9・+13.2 は Qwen3-4B の Reflexion・Reflexion† に対する Avg. の差で、92.7−78.8=13.9、96.7−83.5=13.2 と一致）

読み取り:
- vSFT（Supervisor は Qwen3-4B 自身）の Avg. 92.7 は GRPO 84.0 を 8.7 ポイント、Reflexion 78.8 を 13.9 ポイント上回る (p.1, p.7, Table 2)。seen だけなら vSFT 92.9 が GRPO 81.4 を 11.5 ポイント、Reflexion 82.1 を 10.8 ポイント上回る (p.3, p.7, Table 2)。
- 初回試行（vSFT (one trial)）は seen 61.4・unseen 67.9・Avg. 64.7 と、多くのベースラインより低い。改善は 2 試行目以降の自己改善によると論文は解釈する (p.7, Table 2; p.8)。
- vSFT† は Avg. 96.7、vSFT‡ は Avg. 99.7 で Qwen3.8-Max の Reflexion（99.7）と同じ。Qwen-Plus-2507 の Reflexion（95.2）に対し vSFT† は 1.5 ポイント上 (p.7, Table 2; p.9)。

#### WebShop（Table 3）

| Method | Score | SR |
|---|---|---|
| **Qwen3.8-Max** | | |
| ReAct | 53.67 | 36.60 |
| Reflexion | 79.16 | 59.80 |
| **Qwen-Plus-2507** | | |
| ReAct | 51.66 | 32.80 |
| Reflexion | 68.62 | 47.20 |
| **Qwen3-4B-Instruct-2507** | | |
| ReAct | 40.74 | 18.80 |
| Reflexion | 59.65 | 30.80 |
| Reflexion† | 70.32 | 44.80 |
| GRPO | 65.83 | 44.20 |
| GiGPO | 67.13 | 50.00 |
| vSFT (one trial) | 49.64 | 24.45 |
| vSFT | 73.55 | 49.00 (+18.2) |
| vSFT† | 82.19 | 59.80 (+15.0) |
| vSFT‡ | 83.58 | 62.00 |

（p.8, Table 3。括弧内は Reflexion（30.80）・Reflexion†（44.80）に対する SR の差で、49.00−30.80=18.2、59.80−44.80=15.0 と一致）

- vSFT の SR 49.00 は GRPO 44.20 を 4.8 ポイント、Reflexion 30.80 を 18.2 ポイント上回る (p.1, p.8, Table 3)。GiGPO は 50.00 で、vSFT（49.00）より 1.0 ポイント高い (p.8, Table 3)。
- vSFT‡ の SR 62.00 は Qwen3.8-Max の Reflexion 59.80 を 2.2 ポイント上回る。Qwen-Plus の Reflexion 47.20 に対し vSFT† は 12.6 ポイント上 (p.9; p.8, Table 3)。
- 論文は「vSFT は Reflexion を 13.9% と 18.2%（より強い Supervisor では 13.2% と 15.0%）上回る」と書くが、これらは百分率ではなくポイント差である（筆者所見。上記の再計算と一致）。

#### 学習コストと rollout 予算（p.3, p.14）

- 序論は、GRPO の訓練 rollout 予算の 4%（ALFWorld）・10%（WebShop）で GRPO を上回ると述べる (p.3)。本文 §4.2 は「4% 未満と 10% 未満」と書く (p.8)。付録の実数は次のとおり。

| 項目 | ALFWorld | WebShop | 出典 |
|---|---|---|---|
| vSFT のデータ作成 rollout 数 | 10,712 | 86,533 | p.14 |
| GRPO（Agent-R1 既定）の rollout 数 | 284,160 | 926,720 | p.14 |
| 比率 | 3.8% | 9.3% | p.14 |
| 訓練タスク数 N | 3,553 | 11,587 | p.14 脚注 7 |

（GRPO の rollout 数は ⌊N/16⌋×16×8×10。16 はバッチ、8 はグループサイズ、10 はエポック数。p.14 脚注 7。再計算で 284,160 と 926,720 に一致）

- 推論コスト（ALFWorld seen、RTX 4090 48 GB 1 台）: Reflexion 592 s、vSFT 608 s（3% 長い）。LoRA 生成 61 s（10%）、装着 4 s（1%）(p.14)。
- 学習時間（ALFWorld、RTX 6000D 84 GB 1 台）: GRPO は 1 エポック 62 時間で 10 エポック。vSFT は 1 エポック 9 時間で 5 エポック、加えてデータ収集 8 時間。合計は 623 時間から 54 時間へ、91% 削減と論文は報告する (p.14)。
- 筆者所見: 62×10=620、9×5+8=53 と、本文の 623・54 とは 3 時間・1 時間のずれがある。1 エポックの時間が丸められた値だと推測される（論文に説明は無い）。91% 減の計算自体は (623−54)/623≒91.3% で一致する。

#### 試行ごとの推移（Fig. 4、Fig. 5）

Fig. 4 は ALFWorld で vSFT†（Supervisor=Qwen-Plus）と Reflexion† の成功率（折れ線）と、試行ごとに新たに解けたタスク数（棒）を示す。棒のラベルを PDF 画像で読み取った値は次のとおり（seen は 140 タスク、unseen は 134 タスク。各系列の合計が最終成功率と合うことを確認した）。

| split | 手法 | trial 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 最終成功率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seen | vSFT† | 86 | 34 | 6 | 3 | 1 | 0 | 2 | 1 | 1 | 1 | 96.4% |
| seen | Reflexion† | 86 | 28 | 4 | 2 | 2 | 2 | 1 | 0 | 0 | 0 | 89.3% |
| unseen | vSFT† | 86 | 31 | 4 | 3 | 2 | 1 | 1 | 0 | 1 | 1 | 97.0% |
| unseen | Reflexion† | 67 | 19 | 10 | 3 | 0 | 0 | 2 | 2 | 0 | 1 | 77.6% |

（p.9, Fig. 4(a)(b)。図の棒ラベルを PDF 原本の拡大画像で読んだ値。タスク総数 140・134 は合計と最終成功率からの逆算で、論文本文には記載がない）

- 平均ステップ数（Fig. 4(c)(d)）は、vSFT† が約 10〜30、Reflexion† が約 40〜60 の範囲に収まる折れ線だが、点ごとの数値ラベルは無く、値は読み取れない。論文は vSFT がより少ないステップ・短い文脈で解くと述べる (p.9)。
- Fig. 5 は、初回試行で vSFT と Reflexion の両方が失敗した共通タスク集合での成功率の推移で、初回の差を除いた比較である (p.9)。最終試行（trial 9）の値は次のとおり。

| パネル | 設定 | 集合サイズ n | vSFT | Reflexion |
|---|---|---|---|---|
| (a) WebShop | vSFT 対 Reflexion | 360 | 30.0% | 12.2% |
| (b) WebShop | vSFT† 対 Reflexion† | 345 | 40.9% | 26.4% |
| (c) ALFWorld (seen) | vSFT 対 Reflexion | 20 | 55.0% | 15.0% |
| (d) ALFWorld (unseen) | vSFT 対 Reflexion | 25 | 44.0% | 12.0% |

（p.9, Fig. 5。(b) の凡例は vSFT† と Reflexion†、(a) は † なし。(c)(d) は凡例が † なし。図のラベルから読み取り）

- 論文は Fig. 2 でも、両手法が初回に失敗した共通タスクについて、文脈内の reflection を内部化した reflection に差し替えて比較し、文脈内では reflection に従えない場合があることを示す。この図の数値は本文に無い (p.2)。

#### 振る舞いの誘導（JSONSchemaBench、Fig. 6）

Qwen3-4B-Instruct-2507 で、ALFWorld で meta-training したハイパーネットワーク（Our D2L）、文脈内学習（In-context）、文書内部化用の元のハイパーネットワーク（Original D2L）を、JSON 構文への準拠率と指定スキーマへの準拠率で比較する。

| split | 手法 | JSON 準拠率 (%) | スキーマ準拠率 (%) |
|---|---|---|---|
| GitHub Easy | In-context | 98.3 | 88.2 |
| GitHub Easy | Original D2L | 98.1 | 85.4 |
| GitHub Easy | Our D2L | **99.1** | **91.7** |
| GitHub Medium | In-context | 90.4 | 66.9 |
| GitHub Medium | Original D2L | 90.6 | 63.1 |
| GitHub Medium | Our D2L | **98.1** | **71.0** |
| GitHub Hard | In-context | 67.1 | 32.3 |
| GitHub Hard | Original D2L | 64.4 | 30.7 |
| GitHub Hard | Our D2L | **86.1** | **37.2** |

（p.9, Fig. 6。図のラベルを OCR に無い値として PDF 画像から転記。太字は図の太字）

- Hard では JSON 準拠率で Our D2L が In-context を 19.0 ポイント（86.1−67.1）、スキーマ準拠率で 4.9 ポイント（37.2−32.3）上回る（再計算）。Original D2L は In-context を下回る場合がある（Hard の 64.4 と 30.7）。論文は、文脈内学習は振る舞いの誘導に弱く、質問応答向けにテキストを内部化するだけでも不十分だと解釈する (p.9)。
- Appendix の Fig. 11 は JSONSchemaBench の全 split の結果で、生の準拠率とベースライン比を示す。GitHub Hard と JSONSchemaStore で優位が大きいと本文は述べる (p.14, p.15)。Fig. 11 の数値ラベルは本文・OCR になく、この草稿では読んでいない。

#### Supervisor の選び方（Table 4）

WebShop で Supervisor を変えたときの Score と SR。最後の行を除く各行はエージェント Qwen3-4B のまま Supervisor だけを替える。

| Supervisor | Score | SR |
|---|---|---|
| **Qwen** | | |
| Qwen3.8-Max | 76.47 | 53.00 |
| Qwen3.7-Plus | 76.99 | 54.40 |
| Qwen-Plus-2507 | 74.89 | 50.40 |
| Qwen3-32B | 75.89 | 51.80 |
| Qwen3-4B-Instruct-2507 (baseline) | 73.55 | 49.00 |
| **GPT** | | |
| GPT-5.6-Sol | 77.14 | 54.00 |
| GPT-5.6-Terra | 78.35 | 55.40 |
| GPT-5.6-Luna | 73.81 | 51.20 |
| **DeepSeek** | | |
| DeepSeek-V4-Pro | 76.54 | 53.80 |
| DeepSeek-V4-Flash | 76.49 | 53.60 |
| **GLM** | | |
| GLM-5.2 | 76.38 | 52.40 |
| GLM-5.1 | 78.22 | 56.00 |

（p.8, Table 4）

- 4 つのモデルファミリー（Qwen・GPT・DeepSeek・GLM）の Supervisor はいずれも baseline（自己 Supervisor, SR 49.00）より SR が高い（50.40〜56.00）。エージェントと異なるファミリーでも改善する (p.10)。
- 能力の高い Supervisor が常に勝つわけではない。例えば GLM-5.1（SR 56.00）は GLM-5.2（52.40）より高く、Qwen3.7-Plus（54.40）は Qwen3.8-Max（53.00）より高い (p.8, Table 4; p.10)。どちらがより高性能かは論文に記載がなく、数値の比較は筆者所見。

#### 学習済みハイパーネットワークの頑健性と汎化（Fig. 7、Fig. 8、Fig. 10）

- Fig. 8: ALFWorld の訓練分割でハイパーネットワークを学習し、エポックごとの損失と成功率を seen・unseen で評価する。学習損失はエポックを重ねても単調に下がり続けるが、成功率は両方の検証分割で崩れず、論文は評価した範囲（エポック 0〜7）で重大な過学習の兆候は無いとする (p.10)。図の成功率はおおむね 89〜97% の範囲で、点ごとの数値ラベルは無い。
- Fig. 7: 各失敗タスクに別の LoRA を生成する既定設定に対し、1 つの split で集めたタスク別 adapter を 1 つにマージした単一 LoRA でエージェントを適応する。マージ元と同じ split（in-split）、または同じベンチマークの別 split（held-out）で評価する。すべて vSFT† の設定で、1 trial を下限、10 trials を上限としてそれぞれ示す。

| 評価 split | 1 trial | Held-out | In-split | 10 trials |
|---|---|---|---|---|
| ALFWorld (seen) | 62.9 | 84.3 | 83.6 | 96.4 |
| ALFWorld (unseen) | 65.7 | 83.6 | 78.4 | 97.0 |
| WebShop (test) | 27.6 | 38.2 | 42.0 | 59.8 |
| WebShop (eval) | 28.4 | 39.8 | 37.4 | 55.0 |

（p.10, Fig. 7。図の棒のラベルを PDF 画像から転記。パネルの並びは図のとおり）

  単一 adapter でも 1 trial を大きく上回る（例: ALFWorld seen の held-out は 84.3 で 62.9 より +21.4 ポイント、WebShop (test) の in-split は 42.0 で 27.6 より +14.4 ポイント。再計算）。ただし 10 trials の上限には届かない。論文は、内部化した言語フィードバックが新しいタスクへパラメトリックな形で汎化すると解釈する (p.10)。
- Fig. 10（付録 C）: 同じ操作を文脈側で行う比較。Qwen-Plus が各タスクの言語フィードバックを要約した persistent な skill bank を、全タスクで文脈に保持する。Reflexion† の設定。

| 評価 split | 1 trial | Held-out | In-split | 10 trials |
|---|---|---|---|---|
| ALFWorld (seen) | 61.4 | 57.9 | 51.4 | 89.3 |
| ALFWorld (unseen) | 50.0 | 42.5 | 55.2 | 77.6 |

（p.14, Fig. 10。図のラベルを PDF 画像から転記。灰色の棒は in-parameter 版との差を示す）

  文脈内の skill bank は 1 trial のベースラインをほとんど上回れず（seen では下回る: 57.9 と 51.4 は 61.4 未満）、in-parameter 版より得られる利得がはるかに小さいと論文は述べる (p.14)。

#### RL との併用（Table 8）

GiGPO で訓練したエージェントに、ベースモデル用に学習したハイパーネットワークをそのまま（追加学習なしで）適用する。ΔN_succ はベースラインに対し新たに解けたタスク数。「拡張設定」は、ランダム性を抑え推論予算の差を縮めるため、3 つの温度（0・0.1・0.2）それぞれで 3 回試行し、反省系手法の試行回数を 10 から 2 に減らした設定。

| 設定 | Method | Seen | Unseen | Average | ΔN_succ |
|---|---|---|---|---|---|
| 1 temperature, 1 retry, 10 trials（既定） | GiGPO (baseline) | 80.0 | 71.6 | 75.8 | 0 |
| 同上 | +Reflexion | 80.7 | 75.4 | 78.1 | +6 |
| 同上 | +vSFT | 85.0 | 83.6 | 84.3 | +23 |
| 同上 | +vSFT† | 87.9 | 85.8 | 86.9 | +30 |
| 同上 | +vSFT‡ | 89.3 | 89.6 | 89.5 | +37 |
| 3 temperatures, 9 retries, 2 trials（拡張） | GRPO | 85.0 | 86.6 | 85.8 | N/A |
| 同上 | GiGPO (baseline) | 87.9 | 84.3 | 86.1 | 0 |
| 同上 | +Reflexion | 87.9 | 85.1 | 86.5 | +1 |
| 同上 | +vSFT | 90.0 | 87.3 | 88.7 | +7 |
| 同上 | +vSFT† | 90.7 | 90.3 | 90.5 | +12 |
| 同上 | +vSFT‡ | 90.7 | 91.0 | 90.9 | +13 |

（p.16, Table 8。「9 retries」は 3 回×3 温度の意味と読めるが、表の見出しの文言のまま転記。Average は Seen・Unseen の平均と整合: 例 (85.0+83.6)/2=84.3）

論文は、vSFT が RL の上に載せても Reflexion より大きく改善すると述べ（既定設定で +23 対 +6）、RL がベースモデルからの分布シフトが SFT より小さいので追加学習なしで適用できるという推測を添える (p.15, p.16)。この推測は検証されていない。

#### 追加の比較（Table 6）

ALFWorld の結果が部分的にしか報告されていない手法との比較（Table 2 に入れられないもの）。MemRL・AdaMEM は外部メモリ、ReflAct はリアルタイムの reflection でエージェントを強化する手法。

| Method | Seen | Unseen |
|---|---|---|
| GPT-5-mini MemRL (Zhang et al., 2026b) | 97.9 | - |
| GPT-4o ReflAct (Kim et al., 2025) | - | 93.3 |
| Qwen3-8B LatentSkill (Yu et al., 2026) | 74.3 | 69.4 |
| Qwen3-4B-Instruct-2507 AdaMEM-MAX (Zhang et al., 2026e) | 65.5 | - |
| vSFT | 92.9 | 92.5 |
| vSFT‡ | 99.3 | 100.0 |

（p.15, Table 6）

### Ablation・分析

- 初回試行の弱さと自己改善: vSFT は初回（one trial）では多くのベースラインに劣る（ALFWorld Avg. 64.7、WebShop SR 24.45）が、試行を重ねると上回る。Reflexion と同じタスクで比べると、vSFT は各試行でより多くの失敗タスクを解き、平均ステップ数も少ない (p.7, Table 2; p.8, Table 3; p.9)。
- 初回の差を除いた比較（Fig. 5）: 共通の初期失敗集合でも vSFT が Reflexion を大きく上回る（上の Fig. 5 の表）。
- Supervisor 選択（Table 4）: ファミリー横断で改善するが、能力順に並ばない（上記）。
- Supervisor の強さの効果（Table 2、Table 3）: Supervisor を Qwen-Plus にする（†）と ALFWorld Avg. は 92.7 から 96.7、WebShop SR は 49.00 から 59.80 へ上がる。データ作成のエージェントも Qwen-Plus にする（‡）とさらに 99.7 と 62.00 になる (p.7, Table 2; p.8, Table 3)。
- 学習エポック（Fig. 8）: 損失が下がり続けても成功率は崩れない。
- adapter のマージ（Fig. 7 と Fig. 10）: in-parameter の単一 adapter は文脈内 skill bank より汎化の利得が大きい。
- KV キャッシュ再利用（Table 7、付録 C）: vSFT は実行時に LoRA を生成・装着するので、ある adapter で作った KV キャッシュを、adapter を替えた後の推論で使うと不整合が起こりうる。この影響を SCBench（KV キャッシュ再利用下の長文脈生成のベンチマーク）で調べた。ALFWorld で meta-training したハイパーネットワークが、システムプロンプトと few-shot 例を内部化して生成した adapter を使う。Base inference はベースモデルでの推論、LoRA inference は LoRA 装着モデルでの推論、Base KV・LoRA KV はそれぞれのキャッシュ元である。

| タスク | Base inf. / Base KV | Base inf. / LoRA KV | Δ | LoRA inf. / Base KV | LoRA inf. / LoRA KV | Δ |
|---|---|---|---|---|---|---|
| Retr.KV | 54.6 | 62.2 | +7.6 | 13.2 | 12.4 | -0.8 |
| Retr.MultiHop | 40.0 | 32.0 | -8.0 | 40.3 | 19.5 | -20.8 |
| Code.RepoQA | 53.6 | 53.0 | -0.7 | 45.5 | 38.9 | -6.6 |
| En.QA | 27.3 | 24.5 | -2.8 | 27.3 | 24.8 | -2.4 |
| Zh.QA | 3.4 | 4.0 | +0.6 | 6.3 | 6.8 | +0.5 |
| En.MultiChoice | 17.8 | 29.7 | +11.9 | 67.6 | 64.3 | -3.3 |
| Math.Find | 28.3 | 14.2 | -14.2 | 17.3 | 6.5 | -10.8 |
| ICL.ManyShot | 70.7 | 70.7 | 0.0 | 40.4 | 37.4 | -3.0 |
| En.Sum | 36.1 | 36.5 | +0.4 | 35.8 | 36.3 | +0.5 |
| Mix.Sum+NIAH(Sum) | 36.4 | 37.3 | +0.9 | 36.4 | 37.6 | +1.2 |
| Mix.Sum+NIAH(NIAH) | 65.0 | 83.6 | +18.6 | 98.2 | 90.7 | -7.5 |
| Mix.RepoQA+KV(RepoQA) | 60.2 | 54.6 | -5.7 | 49.7 | 44.3 | -5.4 |
| Mix.RepoQA+KV(KV) | 81.8 | 91.2 | +9.4 | 81.0 | 82.7 | +1.7 |
| Average | 44.3 | 45.6 | +1.4 | 43.0 | 38.6 | -4.4 |

（p.16, Table 7。Δ は LoRA KV − Base KV で、表のラベルから転記。Average 行は 13 タスクの単純平均として再計算し、44.25・45.65・1.38・43.0・38.63・-4.36 と一致。個別行の Δ には 0.1 のずれがある行があり（Code.RepoQA の 53.6→53.0 は -0.6 で、表は -0.7。Math.Find は -14.1 で、表は -14.2。Mix.RepoQA+KV(RepoQA) は -5.6 で、表は -5.7）、表の丸め前の値によると推測される）

  論文の読みは、Base inference では LoRA KV を使っても平均 +1.4 と悪化せず（ALFWorld 用 adapter の KV が他タスクへ転用でき、むしろ向上する場合もある）という点にある。一方、LoRA inference では LoRA KV を使うと平均 -4.4 で、タスクによる差が大きい（Retr.MultiHop -20.8 など）。本文は Base inference 側の結果を挙げて「性能向上すらある」と述べるが、LoRA inference 側の低下には本文で触れていない（筆者所見）(p.15, p.16)。

### 制約・限界・失敗ケース

- 論文が認める限界（§5）: LoRA を生成するハイパーネットワークはエージェントとは別のコンポーネントのままである。エージェント自身が fast weights を直接生成して自己適応する「ネイティブな自己改善モデル」への拡張を今後の課題とする (p.10)。
- 推論オーバヘッド: 論文は推論効率の改善を狙っていないと断る。Reflexion より文脈とステップは減るが、LoRA の生成・装着が加わる（ALFWorld seen で 608 s 対 592 s）(p.14)。
- 初回試行は弱い（ALFWorld Avg. 64.7、WebShop SR 24.45）。ハイパーネットワークの meta-training が必要で、事前学習済みの D2L をそのまま使うとほぼゼロの成功率になる (p.8)。
- adapter は失敗タスクごとに作られる。単一 adapter へのマージはその代替として検証されたが、10 trials の上限には届かない (p.10)。
- KV キャッシュ再利用: adapter を入れ替えるとキャッシュと実行パラメータが食い違う。SCBench では LoRA 推論時に平均 -4.4 の低下がある (p.15, p.16)。
- Supervisor の強さに単調に従うとは限らない (p.10)。
- 比較は主に Qwen3-4B-Instruct-2507 を用いた ALFWorld と WebShop に限られ、他のベースモデル（ハイパーネットワークの対応基盤）やより長期・複雑な環境での検証は本論文にない。RL 系の比較値は Agent-R1 の再実装で、原論文の値とは大きく異なりうる (p.8)。
- 筆者所見（推測）: 表の vSFT は最大 10 trials を前提とした「成功するまで再試行」の設定の結果であり、初回成功率で比べる RL 手法と推論予算が同じではない。論文は Table 8 の拡張設定（trials を 2 に減らし、3 温度×3 回の試行を GiGPO ベースラインにも与える）でこの差を縮めた比較を示している (p.16)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ALFWorld Avg. 成功率 | 92.7%（Reflexion 78.8%、GRPO 84.0%、GiGPO 75.8%） | Qwen3-4B・vSFT・最大 10 trials | p.7, Table 2 |
| ALFWorld Avg.（† / ‡） | 96.7% / 99.7% | Supervisor=Qwen-Plus / さらにデータ作成も Qwen-Plus | p.7, Table 2 |
| ALFWorld seen Overall | 92.9%（GRPO 81.4%、Reflexion 82.1%） | vSFT | p.7, Table 2 |
| ALFWorld vSFT (one trial) | seen 61.4%、unseen 67.9%、Avg. 64.7% | 初回試行のみ | p.7, Table 2 |
| WebShop SR | 49.00%（Reflexion 30.80%、GRPO 44.20%、GiGPO 50.00%） | Qwen3-4B・vSFT | p.8, Table 3 |
| WebShop SR（† / ‡） | 59.80% / 62.00%（Qwen3.8-Max の Reflexion は 59.80%） | Supervisor=Qwen-Plus / さらにデータ作成も Qwen-Plus | p.8, Table 3 |
| WebShop Score | 73.55（vSFT）、82.19（†）、83.58（‡） | | p.8, Table 3 |
| WebShop vSFT (one trial) | Score 49.64、SR 24.45 | 初回試行のみ | p.8, Table 3 |
| Supervisor 別 SR | 最高 56.00（GLM-5.1）、最低 49.00（自己 Supervisor） | WebShop | p.8, Table 4 |
| JSON 準拠率（GitHub Hard） | 86.1%（In-context 67.1%、Original D2L 64.4%） | Qwen3-4B | p.9, Fig. 6 |
| スキーマ準拠率（GitHub Hard） | 37.2%（In-context 32.3%、Original D2L 30.7%） | Qwen3-4B | p.9, Fig. 6 |
| 単一マージ adapter | ALFWorld seen held-out 84.3%（1 trial 62.9%、10 trials 96.4%） | vSFT† | p.10, Fig. 7 |
| 文脈内 skill bank | ALFWorld seen in-split 51.4%（1 trial 61.4%） | Reflexion† | p.14, Fig. 10 |
| ハイパーネットワーク規模 | 421M 学習可能パラメータ、rank 8、MLP down-projection | | p.8 |
| rollout 予算比 | ALFWorld 3.8%（10,712 / 284,160）、WebShop 9.3%（86,533 / 926,720） | 対 GRPO | p.14 |
| 訓練時間 | 623 時間 → 54 時間（91% 減） | ALFWorld、RTX 6000D 1 台 | p.14 |
| 推論時間 | vSFT 608 s、Reflexion 592 s（3% 長い） | ALFWorld seen、RTX 4090 1 台 | p.14 |
| RL との併用 | GiGPO 75.8 → vSFT 84.3 / † 86.9 / ‡ 89.5 | ALFWorld、既定設定 | p.16, Table 8 |
| SCBench 平均 | Base inf. 44.3 → 45.6（+1.4）、LoRA inf. 43.0 → 38.6（-4.4） | Base KV → LoRA KV | p.16, Table 7 |
| 初期失敗集合での成功率 | WebShop 30.0% 対 12.2%（n=360） | vSFT 対 Reflexion、trial 9 | p.9, Fig. 5 |

## 未収録数値と理由

- 参考文献の年号・巻号・arXiv 番号・ページ・会議名（p.11, p.12）: 研究内容ではない。
- Fig. 4(c)(d) の平均ステップ数の折れ線の各点（p.9）: 点ごとの数値ラベルが無く、読み取れない。
- Fig. 5 の試行ごとの新規解決数の棒ラベル（p.9）: ラベルは小さく、系列の割り当てを確実に読めないため、最終試行の成功率のみ収録した。
- Fig. 8 の損失・成功率の各エポックの点（p.10）: 数値ラベルが無く、読み取れない。概観のみ記した。
- Fig. 11 の全 split・パネル (a)〜(d) の数値（p.15）: 本文・OCR になく、この草稿では直読していない（Fig. 6 に同じ 3 split の値を収録）。JSONSchemaStore の値は未確認。
- Fig. 2（p.2）の効き目比較、Fig. 3・Fig. 9 の構成図（p.6, p.13）: 数値ラベルが主結果に無い。構造は文章で再構成した。
- 付録 D のプロンプト内の番号・括弧書き（p.16, p.17）: システムプロンプトの本文で、研究結果の数値ではない。
- 数式 (1)〜(10) 中の添字・記号（p.4〜p.6）: 数式の記号で、数値データではない。
- 著者の脚注番号・所属番号（p.1）、arXiv 番号 2611.34440（URL にのみ使用）: 研究内容の数値ではない。
- 節番号 4.1・4.2（p.7, p.8）: check_coverage の未収録候補は節見出しの番号で、研究数値ではない。
- Table 2 の上位 3 件の強調（p.7）: 表の強調色が OCR で判別できないため転記していない。

## What it changes in the wiki

- 新規の概念ページ候補: hypernetwork-generated LoRA（Text-to-LoRA・Doc-to-LoRA・SHINE・Code2LoRA・LatentSkill を含む「文脈から重みへ」の系譜）、test-time adaptation / test-time in-parameter learning、verbal reinforcement learning（Reflexion 系）との対比。
- 既存ページの更新候補: LoRA、On-Policy Distillation（vSFT をテスト時の拡張と位置づける論点）、エージェント系 RL（GRPO・GiGPO・SkillRL との比較値。Agent-R1 再実装という条件つき）、ALFWorld・WebShop のベンチマーク整理、Qwen 系（Qwen3-4B-Instruct-2507 が基盤エージェント、Qwen3.8-Max・Qwen-Plus が Supervisor）。
- 中華系モデルとの関係: Qwen3.8-Max・Qwen3.7-Plus・Qwen3-32B/14B/4B のほか、DeepSeek-V4-Pro・DeepSeek-V4-Flash、GLM-5.2・GLM-5.1 が WebShop の Supervisor 比較（Table 4）に並ぶ。ただし、この表はモデル能力の評価ではなく、Supervisor としての相性の記録である。
- [[wiki/concepts/alignment|アライメント]]・ablation の観点: 言語フィードバックの内部化は、文脈内の指示追従が不確かだという前提（Fig. 2・脚注 1 の引用文献）に立つ。能力の高い Supervisor が必ずしも勝たない（Table 4）、文脈内 skill bank は汎化しにくい（Fig. 10）という ablation は、エージェントの学習手法の整理に使える。
- 設計上の注意: adapter 切替と KV キャッシュ再利用の不整合（Table 7）は、推論基盤側の論点として残る。
- 未確認の事項: ハイパーネットワークの構造詳細は D2L と SHINE に依存し、本論文では抽象化されている（p.5 脚注 3）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/lora]]（ハイパーネットワークが生成する adapter の基盤）
- [[wiki/concepts/lora-merging]]（Fig. 7 のタスク別 adapter の TIES-Merging 統合）
- [[wiki/concepts/on-policy-distillation]]（vSFT をテスト時版とみなす議論）
- [[wiki/concepts/self-distillation]]（OPSD の privileged information との対応）
- [[wiki/concepts/grpo]]（比較対象の RL 手法）
- [[wiki/concepts/react]]（ベースライン ReAct）
- [[wiki/concepts/test-time-training]]（テスト時のパラメータ適応）
- [[wiki/entities/jsonschemabench]]（振る舞い誘導の評価ベンチマーク）

> Full text: [[raw/papers/vSFT_Learning_to_Verbally_Tune_Agents_at_Test_Time]]
