---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/DFly2_Turbocharging_Long_Context_Speculative_Decoding_by_Sharing_the_Target_s_Sparsity.pdf
sidecar: raw/papers/DFly2_Turbocharging_Long_Context_Speculative_Decoding_by_Sharing_the_Target_s_Sparsity.md
tags: [paper, speculative-decoding, sparse-attention, kv-cache, long-context, llm-serving, tencent, deepseek, glm, hy4]
confidence: high
---

# DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity

## Citation

- **タイトル**: DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's Sparsity
- **著者**: Hong Liu, Rui Cen, Junhan Shi, Lin Niu, Runzhi Fan, Zhaojing Zhou, Haodi Lei, Jiebin Zhang, Saiyong Yang, Junqiang Zheng, Zhenghai Xue, Guanghua Yu, Jianchen Zhu（Tencent Inc.）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue の記載なし）
- **arXiv**: 2611.34776
- **URL**: https://arxiv.org/abs/2611.34776（コード: https://github.com/Tencent/AngelSpec (p.1)）
- **OCR・直読の記録**: OCR は GLM-OCR（vLLM、レイアウトモード）。要直読の (p.2, p.5, p.7, p.15, p.16) は PDF 原本のページ画像と `pdftotext -layout` を突き合わせ、図中の数値（Figure 1 の gain チップ、Figure 2 の 1.73× / 1.19× / 22.6% 等、Figure 3 の 0.873–0.880 等、Figure 7 のラベル）を OCR に無かったものとして補い、Table 10・11・12 の太字位置を原本画像で確認した。(p.13, p.14) の Table 6〜9 も画像で確認したが、太字・下線は T=0 / T=1 の値ごとに付いており判読が不確実なため、セル単位の再現はしていない。

## Summary

DeepSeek-V4 や Hy4 のようにネイティブに sparse attention 化した長文脈モデルに対して、ブロック並列ドラフター（DFlash / DSpark 系）は「ドラフター自身の文脈 KV キャッシュ」を持つ dense 前提の作りのままで、prefill 時間・prefix cache ヒット・decode 同時実行数にコストが及ぶ、というのが出発点である (p.1)。DFly2 は、ターゲットが既にキャッシュしている KV（KV sharing）を、ターゲットの indexer が選んだ固定個数の位置で読む（Index sharing）ドラフターで、自前のキャッシュも scoring pass も持たない (p.1, p.3)。DS-V4.1-Flash で、1 ステップ手前の選択がブロック内の後続トークンの選択質量の 0.873–0.880（ほぼ 9 割）を覆う一方、同サイズの窓は 0.147–0.175 に留まる (p.7, Figure 3)。DS-V4.1-Flash / GLM-5.3-Flash / Hy4 flash の 3 ターゲットで、同一レシピで学習した DFlash / DSpark より全ベンチマーク・温度で受理長が長く、強い方のベースラインに対する差は一般ワークロードの 3.9%〜10.5% から、最大 128K の long-context / agentic ワークロードの 10.0%〜31.5% に拡大する (p.1, Table 6, Table 7)。DS-V4.1-Flash の高同時実行サービングでは、DSpark と同じユーザー当たり decode 速度でスループットが短文 +28%、64K の long-context / agentic セットで +62% / +81% (p.13, p.15, Figure 7)。

## Key claims

### 何が新しいか（核心）

- **ドラフターの二つの選択（どのキャッシュか・どの位置か）はターゲットが既に済ませている**、という観点が中心である (p.3)。既存のブロック並列ドラフター（DFlash は全位置、DSpark は直近 128 トークンの窓）は、ターゲットの隠れ状態から自前の K/V を射影して持つ。この自前キャッシュは、ターゲットが圧縮しているほど相対的に重くなる (p.2, Table 2)。
- 先行の「ターゲットの KV キャッシュを読む」系（GliDe / LongSpec / H-Spec / LongSpark / KVShot / Orthrus）は「どのキャッシュか」は解いたが「どの位置か」は、クエリを見ない規則（全位置か直近窓）のままだった。dense ターゲットには追従すべき選択が無かったため (p.2, p.17)。
- クエリ依存の選択（TriForce / MagicDec / 検証誘導系）は、ドラフター側で選択を計算・抽出する必要があった。MagicDec は per-query の探索を大バッチでは高コストとみなし静的な sparse cache を用いた (p.17)。natively sparse ターゲットは各ステップでこの選択を既に計算しているため、DFly2 はそれをそのまま再利用する (p.3)。
- 論文の主張では、DFly2 が再利用するのは 4 つ: ターゲットの KV、ターゲットの選択、ターゲットの層重み（初期値）、ターゲット最終層の隠れ状態 (p.3)。論文は「ターゲット自身の選択を再利用するドラフターは、我々の知る限り先行例が無い」と述べる (p.17)。
- 背景として論文は、DeepSeek-V4-Flash が 100 万トークンで DeepSeek-V3.2 の 1 トークン当たり FLOPs の 10%、KV キャッシュの 7% で済むと DeepSeek-V4 の報告を引く (p.2)。DFlash の自前キャッシュはこれを背景に Hy4 flash で 1 トークン当たり KV を 5 分の 1、DS-V4.1-Flash で 4 分の 3 増やす (p.2)。
- 自前キャッシュを持つドラフターでは、良い規則がターゲットに依存する。long-context / agentic では full cache が DS-V4.1-Flash では窓に勝ち、GLM-5.3-Flash では窓に負け、Hy4 flash では学習した 32K を超えると崩壊する (p.2, Section 5.2)。DFly2 はターゲットの選択をそのまま使うので、この規則をターゲットごとに調整する必要が無いとする (p.3)。
- 三つの貢献 (p.3): (1) ドラフターはターゲットの選択をそのまま使える（1 ステップ手前の選択が DS-V4.1-Flash でブロック内後続トークンの選択の約 9 割を覆う測定）、(2) KV と選択を共有し、キャッシュ・scoring・固定数の位置読みのみ、さらに最終層状態とブロック内補正を追加、(3) 文脈が長いほど拡大する利得。

### 手法

**背景 (Section 2, p.3–4)**
- 1 ステップでドラフターが γ トークンを提案し、ターゲットが 1 回の forward で検証、最長の一致接頭辞に加えボーナストークン 1 つを追加する。平均受理長 τ はボーナス込みで 1 ≤ τ ≤ γ+1。トークン当たりレイテンシは $T_{tok} = (T_{draft}+T_{verify})/\tau$（式 1）、ドラフト時間は文脈非依存の $T_0$ と読む位置数 m に依存する $T_{attn}(m)$ の和（式 2）(p.3–4)。
- ブロック並列ドラフターは、アンカートークン（前ラウンドのボーナストークン）に γ 個のマスクトークン（ドラフトスロット）を続けた入力を 1 回の forward で埋める (p.4)。文脈の受け取り方は Table 1 の 3 経路。

**Table 1: ドラフターがターゲットの文脈を受け取る方法 (p.4, Table 1)**

| 経路 | 文脈の入り方 | ドラフター自身の文脈 KV |
|---|---|---|
| Input conditioning（MTP, EAGLE） | 入力にターゲットの hidden states | 全位置 |
| KV injection（DFlash, DSpark） | $H_{ctx}$ を各層の K/V に | 全位置 |
| Reading the target's cache（GliDe） | ターゲットの保存済み K/V をその場で読む | なし |

- KV injection では $K_i=[X_i; W_i^K H_{blk}]$, $V_i=[Y_i; W_i^V H_{blk}]$（式 3）、$(X_i,Y_i)=(W_i^K H_{ctx}, W_i^V H_{ctx})$。$H_{ctx}$ は複数のターゲット層の hidden states を融合・射影したもの (p.4)。
- **natively sparse ターゲット**: 3 ターゲットはいずれも DeepSeek Sparse Attention (DSA) の変種で学習されており、各 sparse 層では軽量な indexer が各先行トークン s にクエリ $\mathbf{h}_t$ に対するスコア $I_{t,s}$ を与え、上位 k の KV 潜在 $\mathbf{c}_s$ にだけ attend する（式 4: $S_t=\{s \mid I_{t,s}\in \text{Top-}k(I_{t,:})\}$）。選択は各クエリごとに新たに行われ、サイズは固定だが、scoring pass は全文脈を走査する (p.4)。
- 3 ターゲットの保存構成: DS-V4.1-Flash は 40 層中 4 層に圧縮潜在を保存し他の層とは YOCO のように共有、GLM-5.3-Flash は DSA 11 層と linear attention 34 層を交互配置、Hy4 flash は sparse 層の index を 2 段階で圧縮する (p.4)。
- 脚注 1: 位置を「行」と呼ぶ。アンカーは行 A にあり、ターゲットは行 A−1 のクエリからそれを生成した。ドラフトスロット k は行 A+k のトークンを予測し、ターゲットの行 A+k−1 のクエリに相当する (p.4)。

**観察 (Section 3, p.5–8)**

- *3.1 ドラフターは自前 KV キャッシュを持つべきか*: 自前キャッシュは 3 か所でコストを生み、さらに文脈上の attention が 4 つ目のコストになる (p.5)。
  - **Prefill**: prefill-decode disaggregation 下では、ドラフターは prefill インスタンスにも載り、重みを保持し、全プロンプト位置で injection を射影し、できたキャッシュを decode インスタンスへ転送する。KV sharing ではターゲットが既に書いた潜在を読むだけなので prefill に追加が無い (p.5)。
  - **Prefix caching**: 自前キャッシュはターゲットの hidden states から射影されるが prefix caching は hidden states を保持しない。保持するなら DS-V4.1-Flash でキャッシュ済み接頭辞のメモリの 2/5 超を占め、再構築するならターゲットの再計算でヒットが短くなる。vLLM はヒットのたびに DS-V4.1-Flash の sliding window を復元するため直近 128 トークンを再計算するので、ドラフター窓が 128 トークン以下のときだけ両方を避けられる (p.5)。
  - **Decode**: 各リクエストの KV は decode 中ずっと常駐し、メモリ M バイトのプールは最大 $M/(bL+f)$ リクエスト（L: 長さ、b: 文脈で増える 1 トークン当たり KV〔ドラフター自前分を含む〕、f: リクエスト固定状態）を保持する。3 層ドラフターは DS-V4.1-Flash の b に 3/4 を足し、除去すれば 32K で同じプールが 1.73 倍のリクエストを保持する (p.5, Figure 2a)。

**Table 2: ドラフター自前キャッシュのコストは、ターゲットが節約した分だけ重い（文脈で増える全キャッシュの 1 トークン当たり KV、モデル config から、bf16、3 層ドラフター）(p.5, Table 2)**

| Target | Target KV | Drafter's own cache | Increase |
|---|---|---|---|
| DS-V4.1-Flash | 4.4 KiB | 3.4 KiB | 1.76× |
| GLM-5.3-Flash | 11.7 KiB | 3.0 KiB | 1.26× |
| Hy4 flash | 17.2 KiB | 3.4 KiB | 1.20× |

**Table 3: KV sharing は到達範囲を制限せずに自前キャッシュを除く（DS-V4.1-Flash、w=128 または 512、同時実行数は Figure 2a と同じ推定）。† は w=128 を除く (p.6, Table 3)**

| | Full（自前キャッシュ全位置） | Window w（自前キャッシュ） | KV sharing |
|---|---|---|---|
| prefill にドラフターが必要か | 必要（全位置） | 必要（直近 w） | 不要 |
| ターゲットの prefix-cache ヒット | 少なく・短くなる | 短く切られうる† | 影響なし |
| 32K での decode 同時実行数 | 1.00× | 1.71–1.73× | 1.73× |
| 32K での到達範囲 | 文脈全体 | 直近 w（0.4–1.6%） | 文脈全体 |

  - **Drafting**: 文脈 attention のコストは読む位置数 m に比例する。固定個数の位置（窓または top-k）は全文脈長・全負荷で decode ステップの 4%〜6%、full cache は 4K トークンでは同程度だが 128K で 14%〜23% に上昇し、負荷が高いほど速く上がる (p.5, Figure 2b)。Figure 2b の凡例付き値: 窓または 128–2K 位置は 3.6–5.6%、Full cache の系列の 128K 点は 22.6%（最上位の系列、凡例の Full, 8/GPU とみられる）、17.1%、13.9–14.4%（下位 2 系列） (p.5, Figure 2b)。
  - 窓ドラフターは自前キャッシュを縮めるが prefill 側で動かす必要は残る (p.6, Table 3)。512 または 128 トークン窓で学習した DFlash は、long context で full-context 受理長の 3%〜12% を失い、prefix caching が要求する 128 トークンで最大 (p.6)。
- *3.2 どの位置を読むべきか*: 位置で選べば窓（到達範囲を失う）、クエリで選べば全位置の scoring pass が必要で full read と同様に文脈長に比例してしまう (p.6)。natively sparse ターゲットは scoring pass を既に支払い、sparse 層ごとに固定予算 512〜2,048 位置（DeepSeek-V4-Flash / V4-Pro は 512 / 1,024、DeepSeek-V3.2 と GLM-5.3-Flash は 2,048）を選ぶ (p.6)。NSA（Yuan et al., 2025）は、モデルと一緒に学習した選択が後付けで計算した選択より良いという間接的な根拠を与える (p.6)。残る仮定は 2 つ: ドラフターが選択の使い方を学習できること（Section 5 の end-to-end 実験で検証）、1 ステップ手前の選択がブロック内の行の選択を覆えること（3.3 で測定）(p.6–7)。
- *3.3 ターゲットの選択はブロック内で保たれるか*: 共有する選択は $S_{A-1}$。実際の続きでターゲットを走らせ、各行の top-512 $S_t$ を得る。行 t の index-score 分布を $p_t$ として、top-k mass coverage を $\text{Cov}(t)=\sum_{s\in S_{A-1}}p_t(s)/\sum_{s\in S_t}p_t(s)$（式 5、分母は 512 位置が保持できる最大値なので Cov ≤ 1）とする。DS-V4.1-Flash の long-context 評価データ 158,638 ブロックで測定 (p.7)。
  - 結果: スロット・層で平均した coverage は 9 割弱、同サイズの窓は 2 割未満 (p.7, Figure 3a)。最深層の最終スロットでも約 4/5 を保つ (p.7, Figure 3b)。文脈が伸びるほど窓との差は広がる (p.7, Figure 3c)。
  - 機構: 行 A−1 のクエリを後続の各行へ回転しても、確認した 72 個のスロット・層・文脈長のセルすべてで top-512 は変化しなかった。index クエリのエネルギーは低周波 RoPE 成分にほぼ集中し、数位置のシフトでは動かない。ずれは内容の変化（1 トークンずつ変わる）から来るので、ターゲットの注目は切り替わるのではなく漂う。したがって低下はブロック内の位置に従い、文脈長には従わないはず (p.7)。

**Figure 3（DS-V4.1-Flash の top-k mass coverage）の読み取り値 (p.7, Figure 3)**

| 項目 | 共有選択（行 A−1） | 直近窓（同サイズ） |
|---|---|---|
| (a) 予算 64〜512 | 予算 512 で 0.873–0.880（文脈長の帯） | 予算 512 で 0.147–0.175 |
| (b) ブロック内（64K–128K、予算 512）スロット 5 | L28: 0.909 / L32: 0.851 / L36: 0.811（スロット 1 は約 0.90〜0.93 に読める） | 0.13–0.17 を保つ |
| (c) 文脈長 16–32K / 32–64K / 64–128K | 0.873 / 0.876 / 0.880 | 0.175 / 0.155 / 0.147 |

（(b) のスロット 1 の値は図からの目視読みで、論文本文に数値は無い。）

**DFly2 (Section 4, p.8–11)**

- 3 つの draft 層が 1 回のパスで 1 ブロックを埋め、各層はターゲットの DSA 層 1 つと対にされる。ターゲット側に保存される潜在を読めるのは DSA 層だけなので、$L_i$ は DSA 層から深さ順に 1 層ずつ選ぶ。これらの層は同じ位置を選ばないため、ドラフターは同じ視点の繰り返しでなく複数の視点で文脈を見る (p.9)。
- **KV sharing**: DFlash / DSpark が全位置から K/V を射影して保存するのに対し、DFly2 は対の層 $L_i$ が既にキャッシュした潜在 $\mathbf{C}^{L_i}_{\mathcal{R}_i}$ を読み、学習される up-projection $W^{UK}_i, W^{UV}_i$ を通す（式 6）。ブロック内の γ スロットは down-projection $W^D_i$ で圧縮して同じ up-projection で展開し、$K_i=W^{UK}_i[\mathbf{C};W^D_i H_{blk}]$, $V_i=W^{UV}_i[\mathbf{C};W^D_i H_{blk}]$（式 7）。1 回の attention で文脈とブロックの両方を覆う。実行時に共有するのはターゲットのキャッシュで、重みは共有せず射影はすべてドラフター側で学習する (p.8–9)。文脈位置ごとの保存物は無く、固定サイズの射影行列のみなので Section 3.1 の 3 コストはいずれも生じない (p.9)。
- **Index sharing**: 読む位置集合は $\mathcal{R}_i=S^{(L_i)}_{A-1}\cup\mathcal{N}$（式 8）、$m=|\mathcal{R}_i|$。$S^{(L_i)}_{A-1}$ は層 $L_i$ の indexer が行 A−1 でスコアした top-k、$\mathcal{N}$ はアンカー前のターゲットの near window。1 つの集合が層内の γ スロット全部に使われる。検証パスが既にアンカーを作る過程で選択を済ませているので、draft 層は scoring pass も indexer も持たない。2 項とも固定サイズなので m は文脈長で増えず、ドラフト時間も有界 (p.9)。
- 2 項はターゲット次第で、チューニング不要で与えられた形を取る (p.9)。top-k は DS-V4.1-Flash では単一位置、GLM-5.3-Flash では隣接位置のグループ（4 つ組のプール）単位なので、同じ k でも位置数は数倍になりうる。near window をターゲットが top-k の選択元とは別に保存している DS-V4.1-Flash では第 2 項が top-k で選べない分を足す。GLM-5.3-Flash と Hy4 flash では near window が潜在内にあり top-k で選べる。

**Table 4: 各ターゲットが決めるもの。Positions per step は top-k、near window、ブロックの 6 行の和。ダッシュは top-k が既に覆う窓 (p.11, Table 4)**

| Target | Paired layers L | Top-k | Near window | Positions per step |
|---|---|---|---|---|
| DS-V4.1-Flash | [28, 32, 36] | 512 | 128 | 646 |
| GLM-5.3-Flash | [35, 39, 43] | 512 pools of four | -（top-k が覆う） | 2054 |
| Hy4 flash | [33, 37, 41] | 2048 | -（top-k が覆う） | 2054 |

（検算: 512+128+6=646、512×4+6=2054、2048+6=2054。いずれも論文の値と一致。）

- **ターゲットからの初期化**: draft 層の attention は対の層と同形で、重みはその層から初期化する（式 9: $O_i=W^O_i\text{Attn}(W^{UQ}_i\text{Norm}(W^{DQ}_i H_{blk}),K_i,V_i)$、$W^\star_i|_{init}=W^\star_{L_i}$、$\star$ は DQ, UQ, D, UK, UV, O）。norm も行列と一緒にコピーし、すべて学習対象。Orthrus も学習可能な射影をターゲットのものから始めている (p.9–10)。natively sparse ターゲットでは $W^{DQ}_{L_i}$ は indexer クエリにも供給されるため、indexer 無しでもコピーがターゲットの共有クエリ潜在を継承し、ドラフトクエリは top-k を生んだクエリ空間から始まる (p.10)。
- FFN 側も対の層から初期化するが、ドラフターは小さいので、層の routed experts のうち一部（E 個）を一様ランダムに抽出する（式 10: $\theta^{exp}_i|_{init}=\theta^{exp}_{L_i}[\mathcal{E}_i]$）。選ぶのがランダムなだけで重みはターゲットのもの。各 expert は router 行と補正バイアスを保持し、shared expert と post-attention norm はそのままコピー (p.10)。
- **最終層 hidden injection**: ターゲットの最終層 hidden state は LM head と MTP 層にしか行かず、どのキャッシュにも無い。アンカーを生成した状態なので、ターゲットの MTP 層と同様にアンカーの [[wiki/concepts/embedding|embedding]] と融合し、ゼロ初期化のゲート経由でアンカースロットに加える。disaggregated 構成では prefill→decode 転送にリクエスト当たり 1 ベクトルを追加するだけ (p.10)。
- **ブロック内補正 (intra-block correction)**: 従来のブロック並列ドラフターはスロット k を自身の hidden state とスロット k−1 のドラフトトークンから補正する。TreeFlash の SwiGLU（Rheinboldt et al., 2026）をそのまま継承する。これは「スロットが既に保持している内容の手直し」しかできず、文脈を読めない。DFly2 は文脈がターゲットのキャッシュにあるので、保存・射影のコスト無しで文脈に戻れる。継承する SwiGLU の更新に加え、1 つの draft 層の文脈に対する context attention と、スロット k までのブロックに対するゲート付き prefix attention を加える（式 11: $\mathbf{h}_k\leftarrow\mathbf{h}_k+\text{SwiGLU}(\mathbf{z}_k)+W^O_c[\text{Attn}(\mathbf{q}_k,\mathbf{C}^{L_i}_{\mathcal{R}_i})+\mathbf{g}_k\odot\text{Attn}(\mathbf{q}_k,\mathbf{h}_{0:k})]$、$\mathbf{z}_k=[\text{Norm}(\mathbf{h}_k);\text{Norm}(\text{Emb}(y_{k-1}))]$、クエリ $\mathbf{q}_k$ とヘッド毎ゲート $\mathbf{g}_k$ は $\mathbf{z}_k$ から射影）。出力射影 $W^O_c$ と $\mathbf{g}_k$ はゼロ初期化で、最初は継承分のみ。スロット毎に逐次実行され、ドラフトステップで唯一の逐次部分 (p.10)。
- **学習目的**: ドラフターのパラメータのみ学習。各スロットをターゲットの分布に合わせる単段階の目的関数 $\mathcal{L}=\sum_{k=1}^{\gamma}w_k\ell_k/\sum_k w_k$、$\ell_k=\lambda_k\text{KL}(p_k\|\hat p_k)+(1-\lambda_k)\text{TV}(p_k,\hat p_k)$（式 12）。$\ell_k$ は LK distillation loss（Samarin et al., 2026）で、$\lambda_k$ は 2 分布の重なりに従う。重み $w_k$ は D-PACE（Wu et al., 2026）で、スロット k 以降に期待される受理長を、先行スロットのドラフターの確率から勾配なしで計算したもの (p.10–11)。サービングは検証パスから選択を得るが、学習時には選択が無いので、対の層の indexer の凍結コピーで選択を再計算する。これにより draft 層は学習時と推論時で同じ潜在・同じ位置を見る (p.11)。

### 関連研究との関係（Section 6, p.16–17）

- **ブロック並列ドラフター**: DFlash（複数のターゲット層の hidden states を融合し、各 draft 層に追加の K/V として注入して 1 forward で 1 ブロックを埋める）とその後継（条件付けの改良: DFlare / HyperDFlash、スロット間依存のモデル化: DSpark / TreeFlash / Domino、両方: DFly）はいずれも文脈 KV を自前で持ち、ブロック内補正は文脈に戻らない。DLite は自前キャッシュを持たず、最新位置のターゲット多層 hidden states で条件付ける。DFly2 も自前文脈 KV を持たないが、ターゲットのキャッシュ経由で文脈を読み、ブロック内補正もそうする (p.16–17)。
- **ターゲットの KV キャッシュを読む系**: GliDe with CAPE が源流。GliDe / LongSpec / KVShot / Orthrus は全キャッシュ、H-Spec は固定窓、LongSpark は直近窓＋固定クエリでプールした要約を読む。いずれも dense ターゲットで開発され、追従すべき選択が無い。DFly2 は natively sparse ターゲットが attend する位置を読む (p.17)。
- **クエリ依存の選択**: TriForce は現在のクエリで検索したキャッシュから draft、MagicDec は per-query 検索が大バッチで高コストとして静的 sparse cache から draft。検証誘導系は検証中にターゲットの attention から選択を読み取り、ターゲット自身が draft する（Zhao et al., 2026; Yue et al., 2026）か、別のドラフターが自前キャッシュを持ち、ターゲットが上位に順位づけしたチャンクだけを読む（Cha et al., 2025）。いずれもドラフター側が選択を計算・抽出する (p.17)。
- **natively sparse ターゲット上の speculative decoding**: 既存の systems 研究はターゲット側を速くするもの（sparse verification kernel: SSV、indexer 予測: Spin、圧縮 attention 上のツリー検証）。同時にターゲットに付属するドラフター（GLM-5 や DeepSeek 系の MTP モジュール）は自前 KV を持ち、DSpark は DeepSeek-V4 を自前の 128 トークン窓で動かす。GLM-5.2 は draft ステップ間で選択を再利用するが、それは MTP モジュール自身の選択（リリース済み GLM-5.2 config の `index_share_for_mtp_iteration`、機構は IndexCache に従う）(p.17)。

### 実験設定

**モデルとベースライン (p.11)**
- ターゲット 3 つ: DS-V4.1-Flash、GLM-5.3-Flash、Hy4 flash（各 Table 4 の paired layers / top-k / near window / positions per step）。
- ドラフターは全て 3 層・128 routed experts、パラメータ 6B〜14B のうち 1 トークン当たり活性は 0.4B〜1.1B。embedding と output head はターゲットのものを再利用。
- ベースライン: DFlash（全文脈に自前キャッシュ）、DSpark（自前キャッシュを sliding window に制限）、DFlash†（DFlash をその同じ窓、128 トークン、Hy4 flash では 512 に制限したもの。DSpark の他の変更から窓の影響を分離する）。3 つとも DFly2 と同じレシピ・データ・ステップ数で自前学習し、同じ 3 層 MoE スタック、サイズは DFly2 の 2% 以内。
- 特記なき数値はすべて [[wiki/entities/nvidia|NVIDIA]] H20 GPU で測定。

**ベンチマーク (p.11)**

| ファミリー | 内容 |
|---|---|
| general-purpose | DeepSpec（DSpark 付属の学習リポジトリ）の 12 評価セット。主表は 7 つ: GSM8K, MATH-500, AIME25, MBPP, HumanEval, LiveCodeBench (LCB), MT-Bench |
| long-context（LongSpark 準拠） | LongSpec のコーパス由来の continuation タスク 32K、LongSpark 自身の CodeSpan 64K、LongSWE-Bench 128K（表中 LSWE 128K） |
| agentic（DLite 準拠） | AgentLongBench (ALB)、MemoryAgentBench (MemAgent)、BFCL-v3 の long-context multi-turn カテゴリ、LongSWE-Bench issues 64K (SWE 64K) |

- 各ファミリーを 4 つのサンプリング設定で実行: greedy（T=0）と stochastic（T=1、Hy4 flash は T=0.9）を、2K chat と 8K thinking に掛け合わせる。主表は 2K chat（thinking 無効、生成 2048 トークンまで）。ablation 表は各ファミリーを全セット・全 4 設定で平均（ドラフター当たり 12 のファミリー×設定セル）(p.11)。

**学習データ DFly-SFT (p.11–12)**: 公開データセットのみ由来の汎用 [[wiki/concepts/instruction-tuning|instruction-tuning]] コーパスで 989,861 会話、7.42B トークン。10 の能力ドメイン（ソースのラベルがあればそれ、無ければ LLM annotator で分類）。サンプルは 32,768 トークンで上限、各ドメインは長いサンプルから順に埋めるので long-form・推論重め。明示的な推論トレースは 61.6% のサンプルにあり 34.9% が 8K トークン超で、学習中にドラフターが長い文脈に出会う。全体で重複除去し、DeepSpec の 12 評価セットに対し n-gram overlap テストで汚染除去している (p.12)。

**Table 5: DFly-SFT のデータ構成。Mix はサンプルの割合。トークン数と長さは GLM-5.3-Flash のトークナイザ。Think は assistant ターンに明示的推論トレースを含むサンプルの割合 (p.12, Table 5)**

| Data type | Mix | Samples | Tokens | Median len. | Think |
|---|---|---|---|---|---|
| Math (advanced) | 19.2% | 190,000 | 2.90B | 13,982 | 98.6% |
| Code (competitive) | 11.1% | 110,000 | 1.96B | 18,175 | 94.7% |
| Code (engineering) | 9.6% | 95,479 | 0.56B | 4,064 | 46.9% |
| Knowledge & STEM | 15.2% | 150,000 | 0.48B | 2,075 | 51.3% |
| Instruction following | 7.1% | 70,000 | 0.47B | 5,751 | 85.7% |
| Code (function-level) | 11.1% | 110,000 | 0.41B | 686 | 37.9% |
| Writing | 10.1% | 100,000 | 0.24B | 1,425 | 40.1% |
| Text transformation | 6.1% | 60,000 | 0.19B | 1,972 | 37.4% |
| Logical reasoning | 2.5% | 24,382 | 0.11B | 1,461 | 65.0% |
| Math (word problems) | 8.1% | 80,000 | 0.09B | 477 | 20.2% |
| Total | 100.0% | 989,861 | 7.42B | 3,621 | 61.6% |

（検算: サンプル数の合計は 989,861 で一致。トークンは 2.90+1.96+0.56+0.48+0.47+0.41+0.24+0.19+0.11+0.09=7.41B、Mix は 100.1% で、いずれも論文側の丸めによる 0.01B / 0.1pt の差。）

**実装詳細 (p.12)**

| 項目 | 値 |
|---|---|
| 学習 | 全ドラフター・全ターゲット・全 ablation で同一レシピ: 3 エポック、グローバルバッチ 256、系列長 32K、Muon（Jordan et al., 2024）、式 12 の目的関数 |
| ブロックサイズ | γ=5（全 speculative 手法で共通） |
| 推論基盤 | vLLM。DFly2 は KV group を登録せず、対の層が保持するページを読む |
| 受理長測定 | 単一の tp8 エンジン。各受理長は直近 3 回の平均 |
| speedup 測定 | 各ターゲット自身のデプロイで同時実行数 1。DS-V4.1-Flash と GLM-5.3-Flash は prefill と decode を別の tp8 インスタンス、Hy4 flash は 1 つの tp8 インスタンス |
| 同時実行スイープ（Figure 7） | DS-V4.1-Flash を greedy、各インスタンスは DP8×TP1・EP8。Short text は 12 の general-purpose セットをまとめ、prefill 1・decode 1 のインスタンス、同時実行 1〜128。CodeSpan 64K と SWE 64K は同時実行 1〜32、decode インスタンス 1 に対し prefill インスタンス 8（この長さでは単一の prefill インスタンスでは decode バッチを賄えないため） |

### 主結果

論文本文の位置づけ: 一般ワークロードでは DFly2 は 18 セルすべてで両ベースラインを上回り、DSpark（その場の強い方）に対して 3.9%〜10.5% 上回る (p.13, Table 6)。短文では自前キャッシュの量は大差なく、DFlash を窓 128 トークン（Hy4 flash は 512）に制限しても受理長の変化は最大 2% (p.12)。DFly2 は学習でターゲットの sparse attention の選択位置から draft することを学び、near window のみで学習すると 3 ターゲットとも一般ファミリーで受理長が下がる (p.15, Table 10)。

本ページの再計算（各セルで DFlash / DFlash† / DSpark の最大値に対する DFly2 の差）では、Table 6 の Overall Avg. 列の差は最小 3.9%（Hy4 flash, T=0）〜最大 10.5%（DS-V4.1-Flash, T=1）、Table 7 の Long / Agen. 列の差は最小 10.0%（DS-V4.1-Flash, T=0, Long）〜最大 31.5%（Hy4 flash, T=0.9, Agen.）で、いずれも論文の記載値と一致した。

**Table 6: general-purpose ベンチマークの平均受理長 τ。各セルは温度 0/1（Hy4 flash は 0/0.9）。論文は最良・次点を太字・下線で示す（本表では DFly2 行が全セル太字。それ以外の下線は T=0 / T=1 値ごとで判読が不確実なため省略）(p.13, Table 6)**

| Target | Drafter | GSM8K | MATH | AIME25 | MBPP | HumanEval | LCB | MT-Bench | Overall Avg. |
|---|---|---|---|---|---|---|---|---|---|
| DS-V4.1-Flash | DFlash | 3.95/3.64 | 3.93/3.42 | 3.54/2.97 | 3.82/3.63 | 4.25/3.99 | 3.34/2.80 | 2.70/2.51 | 3.65/3.28 |
| DS-V4.1-Flash | DFlash† | 3.94/3.59 | 3.91/3.40 | 3.51/2.94 | 3.81/3.58 | 4.08/3.82 | 3.26/2.77 | 2.68/2.53 | 3.60/3.23 |
| DS-V4.1-Flash | DSpark | 4.24/4.00 | 4.18/3.74 | 3.69/3.24 | 4.00/3.83 | 4.27/4.07 | 3.44/3.04 | 2.82/2.67 | 3.81/3.51 |
| DS-V4.1-Flash | **DFly2** | **4.62/4.45** | **4.43/4.10** | **4.01/3.60** | **4.28/4.17** | **4.70/4.56** | **3.76/3.38** | **3.03/2.91** | **4.12/3.88** |
| GLM-5.3-Flash | DFlash | 3.93/3.65 | 3.73/3.29 | 3.25/2.77 | 3.76/3.38 | 3.84/3.44 | 2.91/2.64 | 2.58/2.34 | 3.43/3.07 |
| GLM-5.3-Flash | DFlash† | 4.00/3.73 | 3.83/3.38 | 3.36/2.92 | 3.79/3.43 | 3.74/3.40 | 2.99/2.73 | 2.66/2.35 | 3.48/3.13 |
| GLM-5.3-Flash | DSpark | 4.23/3.97 | 4.06/3.61 | 3.58/3.17 | 4.02/3.66 | 3.91/3.62 | 3.16/2.92 | 2.80/2.50 | 3.68/3.35 |
| GLM-5.3-Flash | **DFly2** | **4.53/4.37** | **4.31/4.00** | **3.88/3.51** | **4.24/4.01** | **4.36/4.03** | **3.41/3.24** | **2.96/2.72** | **3.96/3.69** |
| Hy4 flash | DFlash | 3.86/3.77 | 4.11/3.95 | 3.80/3.69 | 3.81/3.68 | 3.02/3.04 | 3.59/3.51 | 2.90/2.71 | 3.58/3.48 |
| Hy4 flash | DFlash† | 3.87/3.78 | 4.13/3.98 | 3.80/3.67 | 3.83/3.69 | 3.00/3.01 | 3.61/3.52 | 2.91/2.74 | 3.59/3.48 |
| Hy4 flash | DSpark | 4.16/4.09 | 4.42/4.29 | 4.05/3.98 | 4.02/3.92 | 3.17/3.22 | 3.79/3.72 | 3.07/2.92 | 3.81/3.73 |
| Hy4 flash | **DFly2** | **4.40/4.43** | **4.55/4.52** | **4.22/4.20** | **4.16/4.11** | **3.34/3.42** | **3.92/3.91** | **3.16/3.03** | **3.96/3.95** |

**Table 7: long-context と agentic ベンチマークの平均受理長 τ（Table 6 と同形式）。Long と Agen. は 3 つの long-context と 4 つの agentic セットの平均 (p.13, Table 7)**

| Target | Drafter | LongSpec 32K | CodeSpan 64K | LSWE 128K | ALB | MemAgent | BFCL-v3 | SWE 64K | Long（平均） | Agen.（平均） |
|---|---|---|---|---|---|---|---|---|---|---|
| DS-V4.1-Flash | DFlash | 2.98/2.55 | 3.81/3.13 | 3.42/2.96 | 4.38/4.13 | 2.84/2.60 | 3.40/3.11 | 3.58/3.14 | 3.40/2.88 | 3.55/3.25 |
| DS-V4.1-Flash | DFlash† | 2.74/2.40 | 3.43/2.86 | 3.15/2.77 | 3.78/3.62 | 2.80/2.52 | 3.21/2.98 | 3.19/2.80 | 3.11/2.68 | 3.24/2.98 |
| DS-V4.1-Flash | DSpark | 2.82/2.48 | 3.58/2.92 | 3.29/2.98 | 3.87/3.59 | 2.85/2.65 | 3.33/3.09 | 3.35/2.99 | 3.23/2.79 | 3.35/3.08 |
| DS-V4.1-Flash | **DFly2** | **3.12/2.81** | **4.14/3.59** | **3.97/3.55** | **5.10/4.72** | **3.36/3.13** | **3.77/3.55** | **4.02/3.60** | **3.74/3.32** | **4.06/3.75** |
| GLM-5.3-Flash | DFlash | 2.55/2.17 | 3.12/2.48 | 2.92/2.64 | 3.12/1.92 | 2.79/2.50 | 2.99/2.75 | 2.91/2.60 | 2.86/2.43 | 2.95/2.44 |
| GLM-5.3-Flash | DFlash† | 2.69/2.23 | 3.22/2.60 | 2.97/2.65 | 3.50/3.45 | 2.68/2.48 | 3.00/2.73 | 2.86/2.61 | 2.96/2.50 | 3.01/2.82 |
| GLM-5.3-Flash | DSpark | 2.75/2.37 | 3.32/2.77 | 3.08/2.79 | 3.53/3.73 | 2.74/2.58 | 3.15/2.91 | 2.98/2.74 | 3.05/2.64 | 3.10/2.99 |
| GLM-5.3-Flash | **DFly2** | **3.31/2.92** | **4.40/3.63** | **3.82/3.52** | **5.49/4.77** | **3.30/3.12** | **3.61/3.35** | **3.73/3.48** | **3.85/3.36** | **4.03/3.68** |
| Hy4 flash | DFlash | 2.59/2.41 | 1.17/1.10 | 1.12/1.09 | 1.50/1.36 | 1.08/1.06 | 3.18/3.20 | 2.26/1.88 | 1.63/1.53 | 2.00/1.88 |
| Hy4 flash | DFlash† | 2.68/2.50 | 3.47/3.28 | 3.23/3.06 | 3.32/3.06 | 2.63/2.47 | 2.90/2.92 | 3.40/2.94 | 3.13/2.95 | 3.06/2.85 |
| Hy4 flash | DSpark | 2.74/2.56 | 3.54/3.35 | 3.31/3.11 | 3.32/3.10 | 2.77/2.56 | 3.08/2.98 | 3.45/3.14 | 3.20/3.01 | 3.16/2.95 |
| Hy4 flash | **DFly2** | **2.94/2.75** | **4.12/4.03** | **3.83/3.60** | **5.41/5.22** | **3.23/2.95** | **3.69/3.67** | **4.12/3.70** | **3.63/3.46** | **4.11/3.88** |

読み取り（本文 (p.12) と上表）:
- DFly2 は long-context と agentic ファミリーで、強い方のベースラインに対する差が 10.0%〜31.5% に拡大する (p.13, Table 7)。
- DFly2 は、全ドラフターが学習した 32K を超えるプロンプトでも受理長を保つ。agentic ファミリー（プロンプトが長いものが多い）の平均は、全ターゲット・温度で general の平均の 4% 以内に収まる一方、DSpark は 11%〜21% 低下する (p.12)。本ページの再計算では DFly2 の agentic / general 比は −3.4%（DS-V4.1-Flash, T=1）〜+3.8%（Hy4 flash, T=0: Agen. 4.11 / Overall Avg. 3.96 (p.13, Table 6, Table 7)）、DSpark は −10.7%（GLM-5.3-Flash, T=1）〜−20.9%（Hy4 flash, T=0.9）。
- ベースラインは「自前の文脈を持つドラフター」の 2 つの限界を示す。窓は自身を超えて見えず、full cache はすべて見えるが学習の打ち切り位置を超えると壊れる危険がある。Hy4 flash では DFlash が 32K を超えるプロンプトで 1 ステップ当たり最小 1.08 トークンまで落ちる (p.13, Table 7: DFlash の MemAgent 1.08)。
- DFly2 はターゲットの sparse indexer が選んだ位置のターゲット KV を読む。選択は文脈のどこにも届くが固定 top-k なので、長いプロンプトでも学習時と同じ数の位置を読み、学習したことが持ち越される (p.12)。

**Figure 1: 3 ターゲットの受理長 τ と decode speedup（greedy、同時実行 1）。チップは DFlash† と DSpark のうち良い方に対する DFly2 の利得 (p.2, Figure 1)**

| ベンチマーク | 受理長の利得（DS / GLM / Hy4） | decode speedup の利得（DS / GLM / Hy4） |
|---|---|---|
| LongSpec 32K | +11% / +20% / +7% | +5% / +15% / +6% |
| CodeSpan 64K | +16% / +33% / +16% | +20% / +26% / +16% |
| LongSWE 128K | +21% / +24% / +16% | +17% / +13% / +15% |
| AgentLongBench 64K | +32% / +56% / +63% | +24% / +44% / +62% |
| BFCL-v3 long | +13% / +15% / +20% | +13% / +8% / +19% |
| MemoryAgentBench | +18% / +20% / +17% | +10% / +15% / +14% |
| SWE-bench 64K | +20% / +25% / +19% | +17% / +16% / +18% |

（Figure 1 の DFly2 の値は Table 7 / Table 9 の T=0 の列と一致: 例 LongSpec 32K 受理長 3.12 / 3.31 / 2.94、ALB 受理長 5.10 / 5.49 / 5.41、decode speedup 2.44× / 2.14× / 2.47×、ALB 3.82× / 3.57× / 4.55×、SWE 64K 4.02 / 3.73 / 4.12 と 3.00× / 2.35× / 3.46×。）

**サービング効率 (Section 5.3, p.12–14)**
- DFly2 は全ターゲット・全ファミリーで、decode・end-to-end ともに平均 speedup が最高 (p.14, Table 8, Table 9)。受理長の優位が decode 速度へ繋がり（式 1）、long-context と agentic で最も広い。強い方のベースラインに対し、general では 2%〜6%、long-context では 6%〜18%、agentic では 12%〜30% 速く decode する (p.12)。
- end-to-end では、DS-V4.1-Flash の DFlash 系 2 種は自前キャッシュを prompt 上で構築する分、最初のトークンまでの時間が最大 2 倍になり、agentic セットで speculation 無しより遅くなる (p.14, Table 9: DS-V4.1-Flash の DFlash の Agen. e2e 0.90、DFlash† 0.96)。DFly2 は prefill に自前キャッシュを作らず prefill 速度に影響しない。長いプロンプトでの利点は、受理長が高いことによる decode の高速化と、prefill の追加オーバーヘッドが無いことの 2 つ (p.12)。

**Table 8: general-purpose ベンチマークでの対ターゲット単体 speedup（greedy、同時実行 1）。各セルは decode / end-to-end（prefill 込み）の倍率 (p.14, Table 8)**

| Target | Drafter | GSM8K | MATH | AIME25 | MBPP | HumanEval | LCB | MT-Bench | Overall Avg. |
|---|---|---|---|---|---|---|---|---|---|
| DS-V4.1-Flash | DFlash | 3.23/2.87 | 3.26/3.14 | 2.86/2.73 | 3.11/3.04 | 3.41/3.29 | 2.67/2.54 | 2.21/2.16 | 2.96/2.82 |
| DS-V4.1-Flash | DFlash† | 3.21/2.83 | 3.19/3.06 | 2.75/2.71 | 3.09/3.02 | 3.28/3.17 | 2.62/2.49 | 2.19/2.14 | 2.91/2.77 |
| DS-V4.1-Flash | DSpark | 3.30/2.91 | 3.24/3.11 | 2.80/2.76 | 3.09/3.02 | 3.31/3.18 | 2.63/2.52 | 2.15/2.11 | 2.93/2.80 |
| DS-V4.1-Flash | DFly2 | 3.56/3.09 | 3.42/3.27 | 3.03/2.98 | 3.28/3.20 | 3.57/3.36 | 2.87/2.74 | 2.27/2.15 | 3.14/2.97 |
| GLM-5.3-Flash | DFlash | 2.69/2.31 | 2.54/2.42 | 2.20/2.17 | 2.57/2.44 | 2.59/2.50 | 1.98/1.89 | 1.79/1.77 | 2.34/2.21 |
| GLM-5.3-Flash | DFlash† | 2.77/2.39 | 2.62/2.50 | 2.26/2.22 | 2.63/2.49 | 2.56/2.47 | 2.04/1.98 | 1.83/1.80 | 2.39/2.26 |
| GLM-5.3-Flash | DSpark | 2.85/2.42 | 2.67/2.55 | 2.32/2.28 | 2.71/2.57 | 2.62/2.54 | 2.10/2.04 | 1.85/1.82 | 2.45/2.32 |
| GLM-5.3-Flash | DFly2 | 2.90/2.40 | 2.71/2.56 | 2.43/2.39 | 2.71/2.56 | 2.74/2.64 | 2.16/2.10 | 1.88/1.85 | 2.50/2.36 |
| Hy4 flash | DFlash | 3.23/2.98 | 3.47/3.35 | 3.21/3.16 | 3.21/3.09 | 2.55/2.50 | 3.03/2.84 | 2.44/2.39 | 3.02/2.90 |
| Hy4 flash | DFlash† | 3.25/3.00 | 3.49/3.38 | 3.22/3.18 | 3.24/3.13 | 2.53/2.48 | 3.04/2.87 | 2.44/2.38 | 3.03/2.92 |
| Hy4 flash | DSpark | 3.47/3.16 | 3.71/3.57 | 3.42/3.37 | 3.38/3.26 | 2.67/2.60 | 3.17/2.97 | 2.58/2.51 | 3.20/3.06 |
| Hy4 flash | DFly2 | 3.70/3.34 | 3.85/3.69 | 3.56/3.51 | 3.51/3.38 | 2.81/2.75 | 3.30/3.07 | 2.66/2.59 | 3.34/3.19 |

**Table 9: long-context と agentic ベンチマークでの speedup（Table 8 と同じ測定・形式）。DFlash† は decode では窓を読むが prefill では full cache を作る (p.14, Table 9)**

| Target | Drafter | LongSpec 32K | CodeSpan 64K | LSWE 128K | ALB | MemAgent | BFCL-v3 | SWE 64K | Long（平均） | Agen.（平均） |
|---|---|---|---|---|---|---|---|---|---|---|
| DS-V4.1-Flash | DFlash | 2.46/1.75 | 3.05/1.67 | 2.59/1.16 | 3.46/0.69 | 2.22/0.63 | 2.67/0.78 | 2.79/1.49 | 2.70/1.52 | 2.78/0.90 |
| DS-V4.1-Flash | DFlash† | 2.32/1.70 | 2.70/1.55 | 2.52/1.13 | 3.09/0.83 | 2.25/0.69 | 2.63/0.84 | 2.55/1.47 | 2.51/1.46 | 2.63/0.96 |
| DS-V4.1-Flash | DSpark | 2.28/1.99 | 2.63/2.06 | 2.49/1.68 | 2.95/1.21 | 2.37/1.27 | 2.58/1.37 | 2.54/1.89 | 2.47/1.91 | 2.61/1.44 |
| DS-V4.1-Flash | DFly2 | 2.44/2.10 | 3.23/2.37 | 2.94/1.86 | 3.82/1.25 | 2.60/1.24 | 2.97/1.36 | 3.00/2.13 | 2.87/2.11 | 3.10/1.50 |
| GLM-5.3-Flash | DFlash | 1.70/1.47 | 2.03/1.46 | 1.89/1.28 | 2.15/1.09 | 1.83/1.01 | 2.02/1.16 | 1.88/1.36 | 1.87/1.40 | 1.97/1.15 |
| GLM-5.3-Flash | DFlash† | 1.86/1.56 | 2.12/1.48 | 2.04/1.28 | 2.45/1.07 | 1.92/0.97 | 2.08/1.09 | 1.99/1.50 | 2.00/1.44 | 2.11/1.16 |
| GLM-5.3-Flash | DSpark | 1.84/1.53 | 2.24/1.58 | 2.12/1.38 | 2.48/1.08 | 1.90/0.97 | 2.17/1.13 | 2.02/1.49 | 2.07/1.49 | 2.14/1.17 |
| GLM-5.3-Flash | DFly2 | 2.14/1.75 | 2.82/1.79 | 2.40/1.39 | 3.57/1.10 | 2.20/0.98 | 2.34/1.17 | 2.35/1.62 | 2.45/1.64 | 2.61/1.22 |
| Hy4 flash | DFlash | 2.15/1.93 | 0.96/0.96 | 0.90/1.00 | 1.23/1.06 | 0.87/0.97 | 2.64/1.87 | 1.87/1.46 | 1.34/1.30 | 1.65/1.34 |
| Hy4 flash | DFlash† | 2.28/2.03 | 2.96/2.26 | 2.75/1.60 | 2.81/1.26 | 2.18/1.29 | 2.46/1.82 | 2.90/1.80 | 2.66/1.96 | 2.59/1.54 |
| Hy4 flash | DSpark | 2.32/2.06 | 3.00/2.28 | 2.79/1.60 | 2.80/1.26 | 2.23/1.27 | 2.59/1.85 | 2.92/1.81 | 2.70/1.98 | 2.63/1.55 |
| Hy4 flash | DFly2 | 2.47/2.17 | 3.48/2.51 | 3.22/1.68 | 4.55/1.35 | 2.54/1.31 | 3.08/2.04 | 3.46/1.96 | 3.06/2.12 | 3.41/1.67 |

本ページの検算で DFly2 が最良でないセル（DFly2 は他の全セルで各列の最高値）:
- Table 8: DS-V4.1-Flash の MT-Bench end-to-end（DFly2 2.15、DFlash 2.16）、GLM-5.3-Flash の GSM8K end-to-end（2.40、DSpark 2.42）、MBPP end-to-end（2.56、DSpark 2.57）。GLM-5.3-Flash の MBPP decode は DSpark と同値の 2.71。
- Table 9: DS-V4.1-Flash の LongSpec 32K decode（2.44、DFlash 2.46）、MemAgent end-to-end（1.24、DSpark 1.27）、BFCL-v3 end-to-end（1.36、DSpark 1.37）、GLM-5.3-Flash の MemAgent end-to-end（0.98、DFlash 1.01）。

**高同時実行スループット (p.12–15, Figure 7)**: DS-V4.1-Flash で、短文と long-context セット（CodeSpan 64K）・agentic セット（SWE 64K）について、スループットとユーザー当たり decode 速度を同時実行レベルごとに比較。DFly2 の曲線はどのレベルでも全ベースラインの外側にあり、バッチが大きくなっても差は縮まらない (p.13)。DSpark と同じユーザー当たり速度でスループットは短文 +28%、2 つの 64K セットで +62% と +81% 高く、最大の利得は長いプロンプト。同じスループットではユーザー当たり decode が 15%〜24% 速い (p.13)。

**Figure 7 の読み取り値 (p.15, Figure 7)**

| セット | 構成 | ラベル | 同ユーザー速度でのスループット差 | 同スループットでのユーザー速度差 |
|---|---|---|---|---|
| (a) Short text | 1P1D | c128 (109.5)、c1 (0.9) | +28% | +15% |
| (b) CodeSpan 64K | 8P1D | c32 (18.4)、c1 (0.6) | +62% | +23% |
| (c) SWE 64K | 8P1D | c32 (13.8)、c1 (0.5) | +81% | +24% |

（ラベルは同時実行数と、括弧内に decode 中のリクエスト数。スループットはデプロイ全体の値 (p.15, Figure 7)。縦軸の個別点の値は図からは読み取れない。）

### Ablation・分析

**共有で得るもの (5.4, p.14)**: 受理長は選択から来る。top-k を除くと near window だけになり、ここでの損失が最大で、long-context では general の 2〜6 倍に相当する。窓は位置で選ぶので文脈が長いほど外す。near window 自体の価値は DS-V4.1-Flash で約 3%、他の 2 ターゲットでは無し。DS-V4.1-Flash では indexer が層間共有の 1 つの潜在集合をスコアし、各層は直近 128 位置の自前の潜在も持つ（top-k が届かない）。同じ near window に対する自前キャッシュを持つドラフターの受理長は、GLM-5.3-Flash と Hy4 flash で（top-k を除いた near window のみの場合より）最大 3% 高い、と論文は書く（解釈は本ページの再計算: Table 10 の「w/o sharing（own cache）」と「w/o the target's top-k」の差は GLM で +1.2% / +2.6% / +2.7%、Hy4 で +0.3% / +0.6% / +1.3%）。したがってキャッシュの共有が受理長に与える影響は小さく、Section 3.1 の 3 コストを除ける (p.14)。

**Table 10: DFly2 が読むものの一部を除いた場合の平均受理長 τ（各ファミリーのセットと 4 つのサンプリング設定で平均）。太字は列ごとの最良 (p.15, Table 10)**

| What the drafter reads | DS Gen. | DS Long | DS Agen. | GLM Gen. | GLM Long | GLM Agen. | Hy4 Gen. | Hy4 Long | Hy4 Agen. |
|---|---|---|---|---|---|---|---|---|---|
| Full (DFly2) | **3.57** | **3.62** | **3.75** | 3.56 | 3.67 | **3.91** | **3.36** | **3.46** | 3.76 |
| w/o near window N | 3.45 | 3.50 | 3.63 | **3.57** | **3.68** | 3.86 | **3.36** | 3.45 | **3.77** |
| w/o the target's top-k | 3.14 | 2.76 | 2.95 | 3.42 | 3.10 | 3.34 | 3.31 | 3.12 | 3.13 |
| w/o sharing (own cache) | 3.46 | 3.34 | 3.37 | 3.46 | 3.18 | 3.43 | 3.32 | 3.14 | 3.17 |

（Gen.=general-purpose、Long=long-context、Agen.=agentic。GLM の Gen./Long と Hy4 の Agen. は near window を除いた方が僅かに高い。DS-V4.1-Flash の near window 除去は −0.12 / −0.12 / −0.12。top-k 除去の DS-V4.1-Flash は −0.43 / −0.86 / −0.80。）

**どの層と対にするか (5.4, p.14–15)**: 対にする層が、3 つの draft 層が読む文脈の視点の数を決める。対を層 28, 32, 36 から隣接層 37〜39 に動かすと 4.6% 下がり、12 セルすべてが下がる (Table 11)。DS-V4.1-Flash では層 28, 32, 36 はそれぞれ indexer を持ち、37〜39 は層 36 が選んだ 512 潜在を再利用するので、draft 層は同じ視点を 3 回読むことになる。1 つのキャッシュを層間で共有するターゲットでは、独自の indexer を持つ層と対にすべきで、それぞれが自分の top-k を寄与しターゲットの注目箇所のより豊かな像を集められる (p.14–15)。

**重みの初期値 (5.4, p.15)**: draft 層の両半分（attention のコピーと FFN 側の expert 抽出）は対の層から始まり、各半分の効きは同程度。attention のみコピー（FFN はランダム）で 1.6%、逆（FFN のみ）で 1.1% 下がる (Table 11)。コピーした重みは潜在を読む層と同じ層から来るため、1 回の対応づけで、読む文脈と、それに整合した重みの両方がコスト無しで得られ、学習の最初のステップから draft 層をターゲットに揃える (p.15)。

**ドラフターが加えるもの (5.4, p.15)**: 共有に加えてドラフターが足す 2 つはどちらも受理長を上げる。ブロック内補正の 2 つの attention 読み（式 11）を除くと 2.8%、最終層 hidden injection を除くと 1.6% 下がる (Table 11)。2 つの読みは tp8 エンジンで decode ステップの 1% 未満。補正は各スロットが文脈と先行スロットを振り返れるようにし、injection はターゲットがアンカーを生んだ最終層状態を与える。injection を全スロットに入れる（Broadcast）と同等の性能なので、入口は 1 つで足りる (p.15)。共有はターゲットのキャッシュを与え、これら 2 つはキャッシュにないもの、つまり進行中のブロックとアンカーの背後の状態を足す (p.15)。

**Table 11: DS-V4.1-Flash で DFly2 に 1 つずつ変更を加えた平均受理長 τ（各ファミリーのセットと 4 設定で平均）。太字は Broadcast 行 (p.16, Table 11)**

| Dimension | Change | Gen. | Long | Agen. |
|---|---|---|---|---|
| - | DFly2 | 3.57 | 3.62 | 3.75 |
| Pairing | Adjacent 37-39 | 3.36 | 3.47 | 3.61 |
| Initialization | Attention only | 3.51 | 3.56 | 3.69 |
| Initialization | FFN only | 3.51 | 3.58 | 3.72 |
| Correction | w/o attn. reads | 3.47 | 3.51 | 3.65 |
| Injection | w/o injection | 3.51 | 3.56 | 3.68 |
| Injection | Broadcast | **3.58** | **3.64** | **3.77** |

（太字は Broadcast 行のみ。原本画像で確認した。DFly2 行は太字ではない（行ラベルのみ太字）。本ページの検算: 各行の 3 列平均で DFly2 3.647 に対し Adjacent 37-39 は 3.480（−4.6%、論文値 4.6% と一致）、Attention only 3.587（−1.6%）、FFN only 3.603（−1.2%、論文 1.1%）、w/o attn. reads 3.543（−2.8%、論文 2.8%）、w/o injection 3.583（−1.7%、論文 1.6%）。論文の値は丸め前の値から出ているとみられ、0.1〜0.2pt の差は丸め由来と推測される。）

**5.5 分析: YOCO が開くもの (p.15–16)**: DS-V4.1-Flash は YOCO のように全層が共有する 1 組の潜在を持ち、ドラフターも同じキャッシュを読む。したがってターゲットの全 indexer はドラフターが読むものに対して選択を行い、ドラフターが top-k をどう選ぶかの設計空間が開く。3 つの次元（より前の行、より多い層、行ごとのより大きい予算）を探索し、top-k mass recall で評価する（Figure 8）。3 つとも DFly2 自身の読み（アンカー前の行のターゲット top-512）から出発し、これは平均で各スロット自身の top-512 の index score の 0.80 を再現する (p.15–16)。
- より前の 2 行を足すと 1K 位置未満で 0.86、ターゲットの 5 つの indexer の和（union）は 1.4K 位置で 0.85、行当たり 2K 予算は 0.89。前の行が足した位置当たり最も recall を稼ぎ（他 2 つの約 2 倍）、union と組み合わせると 2.6K 位置で 0.91 (p.16)。
- 各読みは安価で、2K 位置は decode ステップに 0.19% を足す（128K の全文脈は 14%〜23%）(p.16, Figure 8: 1K で +0.06%、2K で +0.19%)。
- 2K 位置を上限として、YOCO の union と history の併用は、1 段目の候補ブロックすべて（最大 8 倍の位置数）を読む場合の受理長に並ぶ (p.16, Table 12)。general セットではドラフト中の文脈が平均 2K 位置未満で読みの違いがほぼ無く、受理長の上昇は最大 0.3%（run 間のばらつきと同程度）。long-context と agentic では、union が DFly2 自身の読みに対し受理長を 2.6% と 2.4% 上げるのに対し、候補読みは 2.7% と 1.9% (p.16)。本ページの再計算では、2.6% / 2.4% は Table 12 の Union+hist-3 行（3.71 / 3.84 対 3.62 / 3.75: +2.5% / +2.4%）に対応し、Union 単独は +1.7% / +1.6%、Candidates は +1.9%（Agen.）で、Long は論文が 2.7% と記す（表 3.72/3.62 から再計算すると +2.76%）。論文本文の「union」はこの併用を指すと読める。16K 位置まで、ターゲットの top-k は、ドラフターが使えるもののほぼ全てを含み、YOCO が開く次元が残りを低コストで回収する (p.16)。

**Table 12: Table 11 と同様、DFly2 がターゲットの top-k を超えて読む場合。Candidates は 1 段目の候補ブロックをすべて読む（最大 16K 位置）。太字は Candidates 行の Gen./Long、Both 行の Agen. (p.16, Table 12)**

| Axis widened | Change | Gen. | Long | Agen. |
|---|---|---|---|---|
| - | DFly2 | 3.57 | 3.62 | 3.75 |
| History rows | hist-2 | 3.53 | 3.63 | 3.76 |
| History rows | hist-3 | 3.57 | 3.67 | 3.79 |
| Per-row budget | top-1024 | 3.57 | 3.68 | 3.79 |
| Cross-layer | Union | 3.57 | 3.68 | 3.81 |
| Both | Union+hist-3 | 3.57 | 3.71 | **3.84** |
| Selection stage | Candidates | **3.58** | **3.72** | 3.82 |

**Figure 8（DS-V4.1-Flash の top-k mass recall）(p.16, Figure 8)**: 各スロット自身の top-512 の index-score 質量のうち、その読みが含む割合。線はスロット 1〜5 と 3 つの文脈長の平均で、帯は文脈長の範囲。横軸は読む位置数（追加の decode 時間）で 512、1K（+0.06%）、2K（+0.19%）。層 28 / 32 / 36 の 3 パネル。本文の数値は上の分析の 0.80（DFly2 top-512）、0.86、0.85、0.89、0.91。個々の点は図から読めない。

### 制約・限界・失敗ケース

- **論文に「Limitations」節は無い**（Conclusion を含め限界の明示的な議論なし）。以下は論文本文から読み取れる条件・スコープ。
- DFly2 は natively sparse なターゲット専用の設計である。KV sharing と Index sharing は、ターゲットが再利用可能な潜在キャッシュと indexer の選択を持つことを前提とする（Section 4）。dense ターゲットでの評価は無い（評価ターゲットは DS-V4.1-Flash、GLM-5.3-Flash、Hy4 flash の 3 つのみ）。
- ターゲットごとに paired layers・top-k・near window が個別に設定される（Table 4）。「チューニング不要」と論文は述べるが、層の選び方は性能に効き、隣接層 37–39 への変更で 4.6% 低下する（Table 11）。
- 再利用できる潜在は DSA 層のみで、$L_i$ はそこから選ぶ (p.9)。層の対応づけは、1 つのキャッシュを共有するターゲットでは独自 indexer を持つ層である必要がある (p.15)。
- ブロック内補正はスロット毎の逐次処理で、ドラフトステップで唯一の逐次部分 (p.10)。コストは tp8 エンジンで decode ステップの 1% 未満 (p.15)。
- 最終層 hidden injection は disaggregated 構成で、prefill→decode 転送にリクエスト当たり 1 ベクトルを追加する (p.10)。
- 評価は 2K chat 設定を主表とし (p.11)、速度は全て NVIDIA H20 で測定、受理長は単一 tp8 エンジン (p.11–12)。同時実行スイープは DS-V4.1-Flash のみで、GLM-5.3-Flash と Hy4 flash では未実施（Figure 7 の記載範囲）。
- 学習データ DFly-SFT は 32K トークン上限で、より長いプロンプトへの汎化は評価で示す (p.12)。ベースラインは自前学習で、公開チェックポイントとの比較ではない（Section 5.1）。
- general-purpose 12 セットのうち主表は 7 セットのみ (p.11)。
- GLM-5.3-Flash と Hy4 flash では near window が潜在内にあるため、第 2 項は DFly2 の読みに寄与しない（Table 10: GLM / Hy4 の w/o near window は差が約 0）。
- 論文の算術について: Table 6 の GLM-5.3-Flash DFly2 の T=1 平均 3.69（7 セットの単純平均は 3.70）など 0.01 の丸め差はあるが、矛盾は無かった。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 1 ステップ手前の選択の coverage | 0.873–0.880 | DS-V4.1-Flash、予算 512、文脈長 16–128K（スロット・層平均）、158,638 ブロック | (p.7, Figure 3) |
| 同サイズ窓の coverage | 0.147–0.175 | 同上 | (p.7, Figure 3) |
| 最深層（L36）最終スロットの coverage | 0.811 | DS-V4.1-Flash、64K–128K | (p.7, Figure 3b) |
| 32K の decode 同時実行（KV sharing） | 1.73× | DS-V4.1-Flash、full 自前キャッシュを 1× | (p.5, Figure 2a) |
| 同上 | 1.19× / 1.19× | GLM-5.3-Flash / Hy4 flash | (p.5, Figure 2a) |
| ドラフター自前キャッシュの増加 | 1.76× / 1.26× / 1.20× | DS-V4.1-Flash / GLM-5.3-Flash / Hy4 flash | (p.5, Table 2) |
| Full cache の drafting 比率 | 14%〜23% | 128K、decode ステップ当たり | (p.5, Figure 2b) |
| 固定位置数（窓/top-k）の drafting 比率 | 4%〜6% | 全文脈長・全負荷 | (p.5, Figure 2b) |
| general の DSpark 超え | 3.9%〜10.5% | Overall Avg.、3 ターゲット×2 温度 | (p.13, Table 6) |
| long/agentic の強い方超え | 10.0%〜31.5% | Long/Agen. 平均、最大 128K | (p.13, Table 7) |
| DFly2 受理長の最大 | 5.49 | GLM-5.3-Flash、ALB、T=0 | (p.13, Table 7) |
| Hy4 flash の DFlash の最小受理長 | 1.08 | MemAgent、T=0 | (p.13, Table 7) |
| Agentic 平均が general 平均から | 4% 以内（DSpark は 11%〜21% 低下） | 全ターゲット・温度 | (p.12) |
| decode speedup 最大 | 4.55× | Hy4 flash、ALB、greedy | (p.14, Table 9) |
| decode 高速化（強い方比） | general 2〜6%、long 6〜18%、agentic 12〜30% | 同時実行 1 | (p.12) |
| 高同時実行スループット（同ユーザー速度で DSpark 比） | +28% / +62% / +81% | 短文 / CodeSpan 64K / SWE 64K、DS-V4.1-Flash | (p.15, Figure 7) |
| 同スループットでのユーザー当たり速度 | 15%〜24% 高速 | 同上 | (p.13) |
| top-k 除去の受理長 | 3.14 / 2.76 / 2.95 | DS-V4.1-Flash、Gen./Long/Agen.（Full は 3.57 / 3.62 / 3.75） | (p.15, Table 10) |
| 隣接層ペアリング（37–39） | −4.6% | DS-V4.1-Flash、12 セル全て低下 | (p.16, Table 11) |
| ブロック内補正の attention 読みを除去 | −2.8% | DS-V4.1-Flash | (p.16, Table 11) |
| 最終層 hidden injection を除去 | −1.6% | DS-V4.1-Flash | (p.16, Table 11) |
| 2K 位置の追加 decode 時間 | +0.19% | DS-V4.1-Flash | (p.16, Figure 8) |
| ドラフターの規模 | 3 層・128 routed experts、6B〜14B（活性 0.4B〜1.1B） | 全ターゲット | (p.11) |
| 学習データ | 989,861 会話・7.42B トークン | DFly-SFT、3 エポック、バッチ 256、32K | (p.12, Table 5) |

## 未収録数値と理由

check_coverage.py の未収録候補のうち、レビュー後も載せないもの:

- check_coverage.py の最終実行で high 未収録候補は 0 件（初回実行では 1 件のみで、`27`、(p.4, Table 1) の OCR HTML 内の文字参照 `&#x27;`（アポストロフィ）の断片で、数値ではない）。それ以外の high 数値は全て収録済み。
- 「出所不明候補」53 件は、本ページが原本の図（Figure 1・2・3・7）から直読で補った値（1.19×、22.6%、0.873–0.880、0.909 等。OCR に無い）と、本ページの再計算値（平均・差分・検算）である。原本画像と pdftotext で確認済み。
- 参考文献の年号・arXiv 番号・ページ番号など研究内容でない数値は収録していない（除外理由: 参考文献・脚注の書誌情報）。
- 式（1)〜(12) 中の添字・係数は式中の記号として本文に転記した範囲のみ。Figure 3(a)(b) の曲線上の各中間点（予算 64〜384 の coverage、スロット 2〜4 の値）、Figure 7 の各同時実行点のスループット値、Figure 8 の各点の recall 値は、図中に数値ラベルが無く読み取れないため未収録（読み取れたラベル値のみ上に記載）。
- Table 6〜9 の太字・下線は T=0 / T=1 値ごとに付されセル単位の判読が不確実なため、DFly2 が最良でないセルを数値から再計算して本文に列挙するにとどめた。


## What it changes in the wiki

- **[[wiki/concepts/speculative-decoding]]**: natively sparse ターゲット向けの「ターゲットの KV と選択を共有する」ドラフターという新バリアント（KV sharing / Index sharing）。自前キャッシュのコスト（prefill・prefix cache・decode 同時実行）を整理した節の追加候補。
- **[[wiki/concepts/deepseek-sparse-attention]]**: DSA の indexer 選択を、ターゲット以外（ドラフター）が再利用できることの実測根拠（1 ステップ手前の選択が後続スロットの選択質量の 0.873–0.880 を覆う、(p.7, Figure 3)）。
- **[[wiki/sources/dspark-confidence-scheduled-speculative-decoding-with-semi-autoregressive-genera]]**: DSpark・DFlash を同一レシピで再学習して比較したベースライン結果と、窓 128 トークンの制約（prefix caching が要求する 128）の位置づけ。
- **[[wiki/concepts/kv-cache]] / [[wiki/concepts/prefill-decode-disaggregation]]**: ドラフターの自前 KV が disaggregated 構成の prefill に載る問題、decode 同時実行 1.73 倍。
- **[[wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression]] / [[wiki/sources/deepseek-v4-towards-highly-efficient-million-token-context-intelligence]]**: DS-V4.1-Flash の KV 構成（40 層中 4 層に潜在を保存、YOCO 型共有、near window 128）を第三者視点で再確認する材料。
- Hy4 flash（Tencent）と GLM-5.3-Flash の構成情報（Table 4）。wiki に Hy4 のエンティティページは無い。

## Connections

- [[wiki/entities/glm-5-3]] --- GLM-5.3 系の entity ページ（本ページの値の参照先）
- [[wiki/entities/deepseek-v4-1]] --- DeepSeek-V4.1 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/speculative-decoding]]
- [[wiki/concepts/deepseek-sparse-attention]]
- [[wiki/concepts/compressed-sparse-attention]]
- [[wiki/concepts/kv-cache]]
- [[wiki/concepts/prefill-decode-disaggregation]]
- [[wiki/concepts/multi-token-prediction]]
- [[wiki/concepts/muon-optimizer]]
- [[wiki/concepts/mixture-of-experts]]
- [[wiki/concepts/linear-attention]]
- [[wiki/concepts/sliding-window-attention]]
- [[wiki/entities/deepseek]]
- [[wiki/entities/glm-5-2]]
- [[wiki/entities/vllm]]
- [[wiki/sources/dspark-confidence-scheduled-speculative-decoding-with-semi-autoregressive-genera]]
- [[wiki/sources/deepseek-v4-towards-highly-efficient-million-token-context-intelligence]]
- [[wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression]]
- [[wiki/sources/deepseek-v3-2-tech-report]]
- [[wiki/sources/glm-5-tech-report]]
- [[wiki/sources/verification-aware-training-for-speculative-decoding]]
- [[wiki/sources/loopfill-pipelined-multi-token-speculative-decoding-for-looped-transformers]]
- [[wiki/sources/valuspec-plug-and-play-candidate-valuation-before-target-verification-for-tree-based-speculative-decoding]]

> Full text: [[raw/papers/DFly2_Turbocharging_Long_Context_Speculative_Decoding_by_Sharing_the_Target_s_Sparsity]]
