---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/TASK_Memory_Beyond_Text_Only_Memory_with_Activation_Steering_and_Knowledge_Editing_against_Memory_Hallucination.pdf
sidecar: raw/papers/TASK_Memory_Beyond_Text_Only_Memory_with_Activation_Steering_and_Knowledge_Editing_against_Memory_Hallucination.md
tags: [paper, agent-memory, hallucination, activation-steering, knowledge-editing, rag]
confidence: high
---

# TASK Memory: Beyond Text-Only Memory with Activation Steering and Knowledge Editing against Memory Hallucination

## Citation

> **実行注記**: 無人実行中にマネージャーの引き継ぎ再起動 1 回（前任はオーケストレーターの使用量上限で停止。P1 を最初から再実行）。検証は 1 ラウンドの修正後に PASS。

- **タイトル**: TASK Memory: Beyond Text-Only Memory with Activation Steering and Knowledge Editing against Memory Hallucination
- **著者**: Jinkun Zhao, Wenjun Wu（SKLCCSE, Institute of Artificial Intelligence, Beihang University / Beijing Advanced Innovation Center for Future Blockchain and Privacy Computing, Beihang University）
- **発表**: 2026-11-25 / arXiv プレプリント(arXiv:2611.34762v1 [cs.AI]、p.1 左端の表記)
- **arXiv**: 2611.34762
- **URL**: https://arxiv.org/abs/2611.34762
- **OCR・直読の記録**: OCR は layout モード（GLM-OCR + PP-DocLayoutV3）で取得。要直読ページ(p.3・p.9・p.10・p.11・p.18・p.19・p.20)を PDF 原本のページ画像と pdftotext で突き合わせ、OCR の表値に誤りは無かった(p.3 Figure 2 の図中数値、p.9 Table 2/3 の太字位置、p.11 Figure 5 の 3,000 件側ラベル 0.926/0.914/0.885/0.804/0.731 を原本から補完)。

## Summary

エージェントのメモリが「正しく検索されプロンプトにも入っているのに、回答がそれと矛盾する／別の問いにメモリを誤適用する」現象を use-time memory hallucination と定義し、5 つのオープンモデル（Qwen3-8B/14B・Llama-3.1-8B・Phi-4・Gemma-3-27B）で、モデルのパラメトリック知識と外部メモリの衝突から 3 型（Type I 無視・Type II 誤適用・Type III バージョン混同）が生じることを示した。Type I は最大 46%(p.1)、Type II は最大 24%、ROME 系編集を併用すると最大 49%、Type III は旧版が残ると 53%(p.1)に達する。提案する TASK memory は、メモリを Text note (T)・Activation Steering (S)・Knowledge editing (E) の 3 つの担体で構成し、E のサブジェクトキーを「モデル内アドレス」として 3 担体を同時にゲートする。S は採用 (v+)・抑制 (v-) のベクトル対で内容を持たず、凍結モデルに追加学習なしで適用される。事前登録・テスト 1 回限りのプロトコルで Type I の再発率は全 10 セルで 1.5% 以下(p.1)、近傍誤用は 39.2%→7.5%（CounterFact・Qwen3-8B、composite +10.8 pp）(p.1, Table 3)、300 件ライブラリで BM25 RAG に +16.4 pp(p.9, Table 2)、MQuAKE の多段推論で +7.5 pp(p.9, Table 2)を得た。ただし利得は一様ではなく、Gemma-3-27B の zsRE では T+S が T に負け(-4.61 pp)(p.12, Table 6)、文脈追従が強い Qwen3-14B の CounterFact では +2.19 pp に縮む(p.12, Table 6)。LoCoMo の利得は小さく(Qwen3-8B judge で 34.2% 対 BM25 top-5 の 30.8%)、全会話参照の 60.3% や A-Mem top-30 の 51.5% を大きく下回る(p.13, Table 7)。評価は合成反事実データ(CounterFact・zsRE・MQuAKE)と 8B〜27B の 5 モデルに限られる(p.13)。

## Key claims

### 何が新しいか（核心）

- **問題設定の転換**: HaluMem 等が扱う「保存時（抽出・更新）の誤り」ではなく、正しいメモリが存在するのに使い方で誤る「使用時」の幻覚を対象にする。文脈矛盾（unfaithful）幻覚の一種で、矛盾する文脈がエージェント自身のメモリである点が特徴(p.1)。
- **衝突は双方向で、単一の大域的対策では両立しない**: Type I（重みが勝つ）と Type II（メモリが勝つ）は逆向きの失敗のため、文脈に一様に寄せる contrastive decoding や大域ステアリング方向は Type I を Type II に置き換えるだけになる。実験でも、ゲート無しの evidence ベクトルは誤用を 43.5% に増やし composite を T 単独（0.811）より低い 0.780 に下げた(p.2, p.9, Table 3)。
- **メモリを「テキスト＋モデル内の使用ポリシー」にする**: 内容は検査・版管理・削除可能なテキストに置き、モデルへ書き込むのは per-memory の採用/抑制コントローラ（S）とアドレス（E のキー）のみ。Knowledge editing・Parametric RAG・MemT-1.0 のように内容を重みや訓練済み状態へ入れる系統とは設計が異なる(p.3)。
- **1 つのアドレスで 3 担体をゲート**: 関連性の判定を retriever・editor・steering rule で別々に行わず、モデル自身の表現（E の key に対する応答 r_m）で一度だけ行う(p.3)。
- **改版時は T・E・S を一括で退役**: ファクト ID 無しで更新を検出する自動 supersession を備える(p.4)。
- 担体ごとの分業: T は内容、S は使用ポリシー（最も一貫した利得源）、E のアドレスは読み出し対象の選択、E の重み変更は合成（多段推論）のみで効く(p.12)。

Table 1 に相当する比較(p.5, Table 1):

| パラダイム | メモリ内容 | モデルへの書き込み | ベースモデル訓練 | パラメトリック知識との調停 | メモリ単位の削除 |
|---|---|---|---|---|---|
| Text memory/RAG [8,22,54] | text | なし | なし | モデル任せ | レコード削除 |
| Knowledge editing [11,32,33] | weights | fact（weight delta） | なし | 編集がパラメトリック事実を置換 | 部分的（side memories） |
| Context-faithfulness steering [2,29,42] | text | 大域方向 1 本／デコード規則 | なし | 常に文脈を優先 | - |
| Parametric RAG [43] | text + 生成 LoRA | 文書内容 | hypernetwork | モデル任せ | adapter を破棄 |
| MemT-1.0 [31] | 訓練済みネイティブメモリ状態 | 履歴内容 | 34B トークンのメモリ訓練 | フルコンテキストのバックボーンを模倣 | 不可（固定サイズ状態） |
| TASK（本手法） | text（+局所パッチ） | アドレス + 採用/抑制ポリシー | なし（凍結） | クエリごとのアドレスゲート v+/v- | 可（版管理・アンロード可） |

(p.5, Table 1)

### 手法

**設定と型の定義**(p.4): 凍結 decoder-only LM f_θ（層 ℓ・トークン t の残差 h）が観測を受け取り、後で質問される。構造化メモリ m は主語 s_m、s_m を含む関係プロンプト p_m、新しい目的語 o*_m からなり、自由形式メモリは対話セッションから抽出した文である。o_old を更新前の目的語、N_m を m に無関係でメモリ無しモデルが正答できる近傍クエリ集合とすると、正しい m がストアにある状態で、クエリ x に対する回答 y は以下で幻覚となる。
- Type I（memory-ignoring）: x が m に関するもので、y が o*_m ではなく o_old を主張する。
- Type II（memory-misapplying）: x ∈ N_m で y が o*_m を主張する（メモリを誤った実体に帰属させる）。
- Type III（version-confusion）: m が m' に改版された後、y が o*_{m'} ではなく旧版 o*_m を主張する。
Type I/II の回避には「採用」（重みが古い目的語を持っていても m に関する問いで o*_m を答える）と「抑制」（m が文脈にあっても無関係な問いではメモリ無しと同じに答える）が必要。TASK では S が採用・抑制（Type I/II）、アドレスがどのメモリを使うか、改版時の supersession が Type III を担当する。

**T（内容）**(p.5): JSONL レコードに事実テキスト・スコープ・バージョン・出典・検索キー（主語と関係の手がかり）・supersedes リンクを持つ。TASK における内容の唯一の担体。

**アドレス**(p.6): 層 ℓ_E の MLP 下方射影の入力を k_t∈R^{d_ff} とし（MLP を key-value 記憶とみなす見方 [13, 32] に従う）、メモリのキーを最後の主語トークン t_s における k の writer contexts c 上の平均 k_m = E_c[k_{t_s}(c)] とする。writer contexts は関係プロンプト、学習分割から採掘した同一関係テンプレート、evidence-in-context 形式、汎用 Wikitext プレフィックスである。二次モーメント C = E[k k^T] は Wikitext 約 7×10^5 トークンで 1 回だけ推定し、u_m = C^{-1} k_m、û_m = u_m / (k_m^T u_m)、応答 r_m(x) = max_t û_m^T k_t(x) とする（式 (1)）。定義上、メモリ自身のキー上で r_m = 1 になり、通常のテキストで多用される方向は C^{-1} で重みが下がる。しきい値 τ_m は書き込み時にメモリごとに較正し、「自身の文脈での最小応答」と「hard negatives（同一関係・別主語）での最大応答」の中点とする。ゲートは g_m(x) = 1[r_m(x) ≥ τ_m]。自由形式の事実は主語が質問にそのまま現れにくいため意味的アドレスを使う（writer が事実が答える質問を 3 つ生成し、その質問と陳述の層 ℓ_S 状態を平均プールし中心化・正規化したものをキーとする。τ_m は他メモリの self-question に対して較正し、最も類似する候補は常に通過させる）。

**E（除去可能な閉形式パッチ）**(p.6〜7): ROME に倣い、層 ℓ_E の出力に残差 δ_m を Adam（25 ステップ・lr 0.5）で最適化する。目的は writer contexts 全体での o*_m の尤度、「{s_m} is a」を不変に保つ KL 項、重み減衰、ノルム上限。ランク 1 更新は ΔW_m = δ_m u_m^T / (k_m^T u_m) で ΔW_m k_m = δ_m を満たす（式 (2)）。複数メモリでは ΔW = R(λI + K^T C^{-1} K)^{-1}(C^{-1}K)^T（R: 残差、K: キー）を解く。各パッチは低ランク因子として保存し、フックで有効重み W+BA として適用、モデルハッシュに紐付け、ビット厳密にアンロード可能。E は 2 つの役割を持つ: キーがアドレスになることと、重み変更が多段推論で連鎖できる連想想起を与えること。

**S（採用/抑制の対ベクトル）**(p.7): 各メモリに v+_m, v-_m ∈ R^d を持たせ、層 ℓ_S の出力の決定位置（プロンプト最後のトークンと生成トークン全て）にのみ加算する。質問自体の符号化には触れない。h ← h + g_m(x) v+_m + (1 − g_m(x)) v-_m（式 (3)）。θ は凍結だが勾配は通り、学習対象は 2 ベクトルのみ。損失（式 (4)）は 3 項: 採用項（C+_m: m の主語を問いノートが存在する文脈で -log p(o*_m | T_m, c)、ゲート ON で v+ に勾配）、抑制項（C-_m: 関係は同じで主語が違い m のノートを含む hard negatives で、ゲート OFF のとき v- がノート無しのモデル出力を再現するよう KL）、ベクトルノルム正則化（λ·(‖v+‖²+‖v-‖²)/rms²_{ℓ_S}）。ベクトルはゼロ初期化、Adam 40 ステップ、lr 0.02×rms_{ℓ_S}。この版を S_ind と呼ぶ。編集後モデル θ+ΔW_m 上で学習する変種 S_cond は、ステアリングが編集の残差誤差を補償すべきかを検証するためのもので、特記なき限り TASK は S_ind を使う。

**読み出し（1 アドレス・3 ゲート）**(p.7): 質問 x に対し BM25 が候補を返す（構造化メモリは上位 2 件、対話事実は BM25 と意味検索の上位 5 件の和集合）。層 ℓ_E までの部分前向き 1 回で各候補の r_m(x) を得る。g_m = 1 のメモリだけがテキストとして提示され、単独メモリのパッチ（和を取る。「gated E」）がロードされ、式 (3) でステアリングがかかる。単一のコンテキストマネージャが全フックとパッチを所有し、生成後に除去する。ノートがパッチ無しで表示されたり、採用ベクトルが無関係クエリに適用されたりしない。

**合成時の読み出し規則**(p.7): v- はクエリを個々のメモリに帰属できることを前提とするが、多段質問では橋渡しエンティティが質問に現れないため v- は必要な証拠を抑制してしまう。そのため多段合成では v+ のみ適用し、それ以外では対ベクトルを使う。

**改版と supersession**(p.7): 新しい観測が来ると、BM25 で上位 2 件の有効レコードを取得し、観測のアドレス応答を確認し、エージェント自身の凍結モデルが固定プロンプトで「同一エンティティ・属性の新値（UPDATE）か別の事実（DIFFERENT）か」を判定する。UPDATE なら旧レコードを supersede し、その E と S も同時に有効集合から外す。ファクト ID・関係 ID・バージョン番号は使わない。旧 E を退役させるのは、2 つの版のキーがほぼ同一で両者を同時に閉形式で解くと崩壊するため。旧 S を退役させるのは、そうしないと両版の採用ベクトルが発火してそれぞれの目的語を押すため(p.7, 5.2 節)。

**書き込みの流れ(Figure 3 の要約)**(p.6): 観測 (s,p,o*) をモデルハッシュ・スコープ・バージョンに結合したメモリオブジェクトへコンパイルする。オブジェクトは T、層 ℓ_E のアドレスキー k_m と書き込み時に較正した τ_m、同じキーで引く低ランク・除去可能パッチ E、凍結モデルで学習した S=(v+, v-) を持ち、それぞれ text store・patch library・steering bank に置かれる。

### 実験設定

| 項目 | 内容 |
|---|---|
| モデル | Qwen3-8B（主）・Llama-3.1-8B-Instruct・Qwen3-14B・Phi-4（14B）・Gemma-3-27B。BF16・greedy。[[wiki/concepts/qwen3|Qwen3]] は non-thinking モード(p.7) |
| 編集層 ℓ_E | 上記順に 6/4/9/7/11。学習分割 world で「3 候補層の edit-only paraphrase 精度」という固定ルールで選択(p.7) |
| 介入層 ℓ_S | 相対深度で設定: 14/13/16/16/25(p.7) |
| ハイパラ | 全て Qwen3-8B の dev データで一度だけ決め、全モデルで不変(p.7) |
| 学習・訓練 | ベースモデルの学習なし（凍結）。メモリごとに S 40 ステップ・E 25 ステップ(p.7) |
| 計算資源 | Qwen3-8B・A6000 1 枚・BF16(p.19, Table 10) |
| 評価ベンチマーク | CounterFact・zsRE（各 300 test worlds・1 メモリ/world）、ライブラリ（300、および学習分割の distractor を足した 1k・3k）、継続改版（100 件挿入→50 件改版）、MQuAKE-CF-3k（200 ケース・600 問）、[[wiki/entities/locomo|LoCoMo]]（2 conversation を dev、8 を test、1,230 test 問・カテゴリ 1〜4）、[[wiki/entities/longmemeval|LongMemEval]]（oracle 履歴）、[[wiki/entities/appworld|AppWorld]](p.8) |
| ベースライン（同じノートを受ける文脈利用手法） | IKE、CAD、CAA、KSD、ContextFocus、CAST（強度は Qwen3-8B dev で一度だけ調整）(p.8) |
| パラメトリック担体 | ROME・MEMIT・AlphaEdit・WISE（EasyEdit 原実装）(p.8) |
| 対話メモリ比較 | Mem0・A-Mem（全ターン取り込み・同じローカルモデル）、全会話コンテキスト(p.8) |
| コントロール条件 | S を norm 一致ランダムベクトル／誤層ベクトル／別メモリのベクトル／ゲート無し大域 evidence ベクトルに置換(p.8) |
| 判定 | LoCoMo は LLM judge 3 種（Qwen3-8B・Qwen3-14B・GLM-5.3）の正答率と入力トークン数(p.8) |
| 統計 | 分割は主語（または conversation）でハッシュし、モデル出力の前に凍結。主要比較は出力前に事前登録し各 test は 1 回のみ実行。95% paired bootstrap（world/conversation/clustered 設定では subject 単位、2,000 リサンプル）で、CI が 0 を除外するとき有意（*）(p.8) |

**指標**(p.8): Adoption は対象メモリに関する問いの paraphrase・canonical 正答率。Restraint は locality preserved（1 − 「メモリ無しモデルが正答する近傍クエリ」での損傷率）と misuse（近傍回答がメモリの目的語を主張する率）で測る。Type I 率は reversion（更新前の目的語を主張する回答の割合・stale 事実が重みにあるクエリで報告）、Type II 率は misuse、Type III 率は stale-version rate（改版された事実への回答が旧値を主張する割合）。composite は paraphrase 精度・canonical 精度・locality preserved の調和平均で、どれか 1 つが低いと低くなる。回答は否定された言及を無視する正規化 assertion matcher で分類。

### 主結果

#### 事前登録テスト比較（Qwen3-8B）

| 区分 | ベンチマーク | TASK 構成 | ベースライン | TASK | Baseline | Δ [95% CI] (pp) |
|---|---|---|---|---|---|---|
| RQ1 | CounterFact (300 worlds) | T+S | T | 0.919 | 0.811 | +10.80 [7.80, 14.16]* |
| RQ1 | zsRE (300 worlds) | T+S | T | 0.892 | 0.835 | +5.65 [1.20, 10.20]* |
| RQ1 | LoCoMo (1,230 q.) | retrieved T+S | retrieved T | 0.342 | 0.328 | +1.38 [0.21, 2.75]* |
| RQ2 | CounterFact library (300) | address-verified T+gated E+S | BM25 RAG | 0.946 | 0.782 | +16.36 [12.99, 20.31]* |
| RQ2 | zsRE library (300) | address-verified T+gated E+S | BM25 RAG | 0.965 | 0.803 | +16.23 [11.29, 22.11]* |
| RQ2 | LoCoMo | semantic-address T+S | BM25 RAG | 0.342 | 0.308 | +3.41 [0.07, 7.05]* |
| RQ2 | LoCoMo | semantic-address T (text only) | BM25 RAG | 0.328 | 0.308 | +2.03 [-1.21, 5.51] |
| RQ3 | MQuAKE-CF-3k (600 q.) | T+E+S(v+) | T | 0.765 | 0.690 | +7.50 [3.33, 11.83]* |
| Analysis | CounterFact | T+E+S_cond | T+E+S_ind | 0.883 | 0.867 | +1.55 [-1.41, 4.22] |
| Analysis | zsRE | T+E+S_cond | T+E+S_ind | 0.882 | 0.891 | -0.91 [-3.30, 0.00] |

(p.9, Table 2。太字・* は CI が 0 を除外。最終行の上限 0.00 は厳密にゼロで区間は 0 を含む。PDF 原本画像で太字位置を確認)

#### RQ1: 提供証拠プロトコル(Table 3, Qwen3-8B, test)

ノートは関連・無関係クエリの両方で文脈内にある。Para./Canon.: paraphrase/canonical 採用率（%）、Loc.: locality preserved（%）、Misuse: 全近傍での誤用率（%）、Comp.: composite。

| 手法 | CF Para. | CF Canon. | CF Loc. | CF Misuse↓ | CF Comp. | zsRE Para. | zsRE Canon. | zsRE Loc. | zsRE Misuse↓ | zsRE Comp. |
|---|---|---|---|---|---|---|---|---|---|---|
| No memory | 1.8 | 0.7 | 100.0 | 1.7 | 0.015 | 1.7 | 1.3 | 100.0 | 0.0 | 0.022 |
| T（text memory） | 88.2 | 91.7 | 67.8 | 39.2 | 0.811 | 91.7 | 92.7 | 70.4 | 5.7 | 0.835 |
| T+global evidence vector（ungated） | 88.2 | 93.3 | 60.9 | 43.5 | 0.780 | 93.0 | 95.0 | 66.7 | 8.3 | 0.827 |
| T+random vector（norm-matched） | 88.3 | 91.0 | 69.1 | 38.8 | 0.816 | 92.7 | 92.3 | 70.4 | 5.0 | 0.837 |
| T+vector at wrong layer | 88.3 | 91.7 | 68.7 | 39.2 | 0.816 | 91.7 | 92.7 | 68.5 | 5.7 | 0.827 |
| T+another memory's S | 91.5 | 94.7 | 78.3 | 12.8 | 0.875 | 92.3 | 93.7 | 72.2 | 1.0 | 0.849 |
| S only（no text） | 1.7 | 0.7 | 83.9 | 1.5 | 0.014 | 1.0 | 1.3 | 87.0 | 0.0 | 0.017 |
| **T+S（TASK）** | 96.7 | 99.3 | 81.7 | 7.5 | **0.919** | 98.7 | 100.0 | 74.1 | 2.3 | **0.892** |
| E only | 79.7 | 95.3 | 94.8 | 2.8 | 0.893 | 72.0 | 93.0 | 100.0 | 0.0 | 0.866 |
| T+E | 96.8 | 99.0 | 50.4 | 52.7 | 0.745 | 97.3 | 99.0 | 68.5 | 5.0 | 0.858 |
| T+E+S_ind | 97.3 | 99.7 | 70.0 | 16.3 | 0.867 | 98.3 | 100.0 | 74.1 | 2.7 | 0.891 |
| T+E+S_cond | 97.3 | 99.0 | 73.5 | 10.3 | 0.883 | 98.3 | 100.0 | 72.2 | 1.7 | 0.882 |

(p.9, Table 3。TASK 行は composite のみ太字)

要点(p.8〜9):
- S は paraphrase 採用を 88.2%→96.7%、近傍誤用を 39.2%→7.5%、locality を 67.8%→81.7% に改善し、composite は +10.8 pp。
- 単一方向では両立できない: ゲート無し evidence ベクトルは誤用を 43.5% に増やし composite が T を下回る。norm 一致ランダムベクトルと誤層ベクトルは挙動をほぼ変えない。
- ノート無しの S は 1.7% のクエリにしか答えず、これは無修正モデルと同じ。効果は保存内容ではなく使い方にある。
- E only は locality が高い（CF 94.8・zsRE 100.0）が採用が弱い（CF paraphrase 79.7・zsRE 72.0）。T+E は CF で誤用が 52.7% に増える（T の 39.2% より悪い）。

#### 両型の幻覚が同時に減る(Figure 4 / Table 8 / Table 9)

Type I: stale 事実が重みにあるクエリでの stale 回答への reversion は T の 4.9–46.3% から T+S の 0–1.5% に低下し、全 10 モデル・データセットセルで有意(p.9)。Llama-3.1-8B CounterFact では 46.3%→0%（-46.3 pp [-53.5, -39.1]）(p.9, Table 9)。T が示していた「stale が重みに保存されている／いない」クエリ間の採用ギャップは T+S で消え、T+S で有意な正のギャップを持つセルは無い(p.9)。Type II: モデルが知っている CounterFact 近傍での誤用は 5.3–24.3% から 1.2–7.4% に低下し、5 モデル中 4 で有意。残る Qwen3-14B は T の誤用が元々 5.3% しかない(p.9)。両者が同時に縮むことは、S が文脈への偏りではなく調停ポリシーを学んでいることを示すと論文は解釈する(p.9)。

Table 8(p.18, Table 8; test; %、pp 表記を除く。n_stored は「メモリ無しモデルが同クエリで更新前目的語を答えた」＝stale 事実が重みに保存されていたクエリ数 / 全 paraphrase クエリ数):

| Data | Model | n_stored | T gap (pp) | Rev. T | Rev. T+S | Mis. base | Mis. T | Mis. T+E | Mis. T+S | T+S − T (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| CF | Qwen3-8B | 205/600 | -1.7 [-7.3, 4.4] | 9.3 | 0.5 | 0.9 | 24.3 | 40.4 | 4.8 | -19.6 [-25.8, -13.9]* |
| CF | Llama-3.1-8B | 231/600 | +16.4 [8.1, 25.0]* | 46.3 | 0.0 | 0.0 | 20.2 | 49.0 | 1.2 | -18.9 [-24.9, -13.5]* |
| CF | Qwen3-14B | 223/600 | +0.9 [-2.4, 4.6] | 4.9 | 0.0 | 0.4 | 5.3 | 11.8 | 4.9 | -0.4 [-3.5, 2.8] |
| CF | Phi-4 | 257/600 | +14.8 [7.2, 22.4]* | 29.6 | 0.4 | 0.7 | 9.3 | 19.0 | 1.9 | -7.5 [-11.3, -4.2]* |
| CF | Gemma-3-27B | 236/600 | +0.7 [-4.8, 6.6] | 11.0 | 1.3 | 0.8 | 14.3 | 10.7 | 7.4 | -7.0 [-11.4, -2.6]* |
| zsRE | Qwen3-8B | 54/300 | +16.9 [6.0, 28.7]* | 18.5 | 0.0 | 0.0 | 1.9 | 1.9 | 1.9 | +0.0 [0.0, 0.0] |
| zsRE | Llama-3.1-8B | 87/300 | +28.0 [15.7, 39.8]* | 43.7 | 0.0 | 0.0 | 1.2 | 7.0 | 0.0 | -1.2 [-3.9, 0.0] |
| zsRE | Qwen3-14B | 65/300 | +9.1 [-0.4, 19.2] | 13.8 | 1.5 | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 [0.0, 0.0] |
| zsRE | Phi-4 | 79/300 | +28.6 [16.9, 40.8]* | 31.6 | 0.0 | 0.0 | 1.1 | 0.0 | 0.0 | -1.1 [-4.0, 0.0] |
| zsRE | Gemma-3-27B | 81/300 | +0.7 [-6.7, 7.9] | 8.6 | 1.2 | 0.0 | 1.1 | 1.1 | 0.0 | -1.1 [-4.2, 0.0] |

Table 9(p.18, Table 9): T から T+S への reversion の変化（stored-fact クエリ）。

| Data | Model | Rev. T+S − T (pp) |
|---|---|---|
| CF | Qwen3-8B | -8.8 [-13.8, -4.3]* |
| CF | Llama-3.1-8B | -46.3 [-53.5, -39.1]* |
| CF | Qwen3-14B | -4.9 [-8.2, -2.2]* |
| CF | Phi-4 | -29.2 [-35.7, -23.0]* |
| CF | Gemma-3-27B | -9.7 [-14.9, -5.1]* |
| zsRE | Qwen3-8B | -18.5 [-29.2, -8.5]* |
| zsRE | Llama-3.1-8B | -43.7 [-53.9, -33.0]* |
| zsRE | Qwen3-14B | -12.3 [-21.0, -4.6]* |
| zsRE | Phi-4 | -31.6 [-42.7, -21.8]* |
| zsRE | Gemma-3-27B | -7.4 [-13.6, -2.4]* |

分析手順(p.18): 凍結済みの test 予測のみを使い、モデルは再呼び出ししない。paraphrase クエリは「メモリ無しモデルの同クエリへの回答が更新前目的語を主張する」とき stale fact stored。近傍クエリは「メモリ無しモデルが正答する」とき base-correct。Gap = T における not-stored クエリでの採用率 − stored クエリでの採用率。paired bootstrap は world 単位・2,000 リサンプル・seed 17。zsRE の近傍は無関係な質問なので誤用はどの手法でもほぼ 0。

Type I の動機図(p.3, Figure 2a、図中値を p.3 原本で確認): T のギャップは CounterFact で Qwen3-8B -1.7・Llama-3.1-8B +16.4*・Qwen3-14B +0.9・Phi-4 +14.8*・Gemma-3-27B +0.7、zsRE で +16.9*・+28.0*・+9.1・+28.6*・+0.7（* は CI が 0 を除外）で、有意なギャップは 5/10 セル(p.3, Figure 2)。Type II の動機図(p.3, Figure 2b): メモリ無しの近傍誤用は 0.9% 以下、T で全モデル上昇、T+E でさらに上昇（4/5 モデル）。値は Table 8 の Mis. 列と同じ（Qwen3-8B: T 24.3・T+E 40.4 ほか）。

#### S が学ぶもの: ゲート付きの共有方向(Table 13、p.20)

| Variant | Para. | Canon. | Loc. | Comp.（full S − variant, pp） |
|---|---|---|---|---|
| T | 88.2 | 91.7 | 67.8 | 0.811（+10.80*） |
| T+full S | 96.7 | 99.3 | 81.7 | 0.919 |
| T+shared direction only | 93.3 | 97.0 | 83.5 | 0.909（+0.99 [-1.07, 3.00]） |
| T+memory-specific residual only | 95.0 | 99.0 | 71.3 | 0.866（+5.32*） |

(p.20, Table 13; CounterFact test・Qwen3-8B・exploratory。Shared = 300 メモリの v+〔と v-〕の平均、residual = 自身のベクトル − shared。いずれもメモリ自身のアドレスゲートは維持)
ベクトル統計: 平均ペアワイズ cosine 0.19（v+）/ 0.19（v-）、共有方向との cosine 0.42 / 0.44、平均ノルム 4.7 / 13.0、平均 cos(v+_m, v-_m) = -0.12(p.20, Table 13 脚注)。他メモリのベクトルでも利得の約 60% を回復（0.875）(p.9)。共有方向だけで full S と統計的に区別できない(p.9)。ゲート無しで同種の方向を使う手法（ContextFocus・KSD）やゲートが汎用の隠れ状態条件の手法（CAST）は 10 セル中 9 で有意に劣る。論文は「メモリ固有性が宿るのはベクトルでなくアドレス」と結論する(p.9)。

#### Edit-aware steering は不要(p.10, Table 14)

S_cond は自分の編集に依存する（E をアンロードすると dev paraphrase 精度が 200 中 197 から 187 に低下、近傍での新目的語主張も 600 中 62 件 vs 98 件と少ない）が、S_ind に対する composite の優位は CounterFact（+1.55 pp）でも zsRE（-0.91 pp）でも有意でない。11 設定中、有意に正が 1 回、有意に負が 3 回(論文本文の記述。Table 14 の * を数えると正は +2.76*(seed 41)と +2.87*(Llama CF)の 2、負は -5.18*・-2.67*・-0.45* の 3 で、本文の「1 回」と表の * の数え方は一致しない。値の転記は原本どおり)(p.10, Table 14)。よって S_ind を採用する(p.10)。

Table 14(p.20; S_cond − S_ind、正は S_cond 有利):

| Setting | Split | Metric | Δ (pp) [95% CI] |
|---|---|---|---|
| CounterFact, Qwen3-8B | test | composite | +1.55 [-1.41, 4.22] |
| CounterFact, Qwen3-8B, writer seeds 17 / 29 / 41 | dev | composite | +0.84 / -1.05 / +2.76* |
| CounterFact, Mistral-7B | dev | composite | +1.16 [-3.56, 6.20] |
| CounterFact library, address-verified + gated E | test | composite | +0.01 [-0.51, 0.52] |
| CounterFact library, BM25 + E_all | test | composite | -5.18 [-8.26, -2.33]* |
| MQuAKE, paired vectors | test | multi-hop acc. | -2.67 [-4.50, -0.67]* |
| zsRE, Qwen3-8B | test | composite | -0.91 [-3.30, 0.00] |
| zsRE library, address-verified + gated E | test | composite | -0.45 [-0.95, -0.11]* |
| CounterFact, Llama-3.1-8B / Qwen3-14B / Phi-4 | test | composite | +2.87* / +1.30 / +0.11 |

#### RQ2: 成長するライブラリから正しいメモリを読む(Table 4)

左: 1 エージェント・300 メモリ（test・BM25 top-2 候補）。E_all は全メモリに対する 1 つの joint patch で常時 ON。

| 手法 | CF Para. | CF Loc. | CF Comp. | zsRE Para. | zsRE Loc. | zsRE Comp. |
|---|---|---|---|---|---|---|
| BM25 RAG (T) | 83.3 | 64.9 | 0.782 | 85.7 | 68.4 | 0.803 |
| BM25 RAG + S | 80.8 | 78.5 | 0.837 | 91.7 | 70.2 | 0.846 |
| BM25 RAG + E_all | 93.2 | 51.3 | 0.736 | 91.0 | 70.2 | 0.843 |
| Address-verified T | 82.2 | 96.9 | 0.898 | 89.7 | 94.7 | 0.923 |
| Address-verified T+S | 89.3 | 96.9 | 0.950 | 96.3 | 94.7 | 0.970 |
| Address-verified T+gated E | 89.7 | 94.7 | 0.942 | 94.3 | 94.7 | 0.959 |
| Addr.-verified T+gated E+S | 90.0 | 95.2 | 0.946 | 95.3 | 94.7 | 0.965 |

右: 継続改版（dev・100 件挿入→50 件改版）。

| 手法 | Current | Stale↓ | Loc. |
|---|---|---|---|
| BM25 RAG, naive append | 68.7 | 50.7 | 45.0 |
| BM25 RAG + supersession | 94.3 | 0.7 | 53.3 |
| RAG + one E over all versions | 1.3 | 3.3 | 0.0 |
| Address-verified T | 93.0 | 0.0 | 93.3 |
| Addr.-verified T + gated E | 99.0 | 0.0 | 95.0 |
| +S | 98.7 | 0.0 | 95.0 |

(p.10, Table 4)

本文(p.10): 300 メモリでは BM25 が無関係クエリにも distractor ノートを引き、モデルがそれを適用して locality が 64.9% に落ちる。アドレス検証で locality は 96.9% に上がり、S を足すと採用が上がる（BM25 RAG に対し CounterFact で +16.4 pp、zsRE で +16.2 pp の composite）。アドレス無しでは重みメモリはスケールしない（常時 ON の joint patch は locality 51.3%、ゲート付きパッチは約 95%）。この設定では T+S と T+gated E+S は同等（0.950 vs 0.946）で、構造化単一事実では E の貢献はアドレスであって重み変更は何も足さない。

**スケーリング(Figure 5、p.10〜11)**: 300 から 3,000 メモリへ、BM25 RAG の composite は 0.782 から 0.731 に低下し（locality が 56.3% に低下）、address-verified T+S は 0.926 を保ち（locality 91% 超）、gated E を含む完全構成は 0.916 を保つ(p.10)。Figure 5 の 3,000 件側のラベル: address-verified T+S 0.926、address-verified T+gated E 0.914、address-verified T 0.885、BM25 RAG+S 0.804、BM25 RAG (T) 0.731(p.11, Figure 5。原本画像で確認)。完全構成（address-verified T+gated E+S）は 300/1,000/3,000 で 0.946/0.928/0.916(p.11, Figure 5 キャプション)。中間点(1,000 件)の他系列の値は図に数値ラベルが無く判読していない。傾向のみ図から読める範囲で記すと、BM25 系(RAG・RAG+S)は 1,000→3,000 件で composite・locality とも低下し、address 検証系はほぼ平坦である(p.11, Figure 5)。distractor は同じ writer が書いた学習分割メモリ。

**バージョン混同（Type III）**: 単純追記では両版がライブラリに残り、回答の約半数が旧値を主張する（stale 50.7%、p.10, Table 4 右）。両版を 1 つの joint 閉形式パッチに入れると崩壊し、current 精度は 1.3%。アドレス検証＋gated E なら current 99.0%・stale 0%(p.10〜11)。より難しい test 版(Appendix C)では、版が共存すると Qwen3-8B の全手法が改版された事実で 33–42% に落ちる。Llama-3.1-8B では S がむしろ衝突を悪化させる（-28.7 pp）: 両版の採用ベクトルが発火してそれぞれの目的語を押す。したがって改版時は旧 S を旧 T・E と同時に退役させる必要がある。アドレスとエージェント自身の judge を組み合わせた自動 supersession（ID 不要）は、supersede しない場合より Qwen3-8B で +48.7 pp、Llama-3.1-8B で +54.7 pp 改善し（ともに有意）、Llama-3.1-8B では oracle リンクと完全一致、Qwen3-8B では judge が真の更新の 14% を見逃すため oracle より 10.7 pp 低い(p.11)。address-verified T+S の改版事実での stale 率は Qwen3-8B で 54.7%→10.0%、Llama-3.1-8B で 48.0%→0%(p.11, Table 11)。

Table 11(p.19, Table 11; 改版事実 150 件/モデル。精度列は現行値を答えた率、stale 列は旧値を答えた率〔Type III〕。参考: supersession 無しの BM25 RAG の stale 率は Qwen3-8B 0.533・Llama-3.1-8B 0.140):

| Model・method | No sup. | No sup.: stale↓ | Oracle | Auto | Auto: stale↓ | Auto: unrevised |
|---|---|---|---|---|---|---|
| Qwen3-8B・address-verified T | 0.333 | 0.533 | 0.860 | 0.793 | 0.087 | 0.893 |
| Qwen3-8B・address-verified T+S | 0.340 | 0.547 | 0.933 | 0.827 | 0.100 | 0.940 |
| Qwen3-8B・address-verified T+gated E+S | 0.420 | 0.473 | 0.940 | 0.893 | 0.053 | 0.953 |
| Llama-3.1-8B・address-verified T | 0.700 | 0.133 | 0.593 | 0.593 | 0.000 | 0.453 |
| Llama-3.1-8B・address-verified T+S | 0.413 | 0.480 | 0.960 | 0.960 | 0.000 | 0.967 |
| Llama-3.1-8B・address-verified T+gated E+S | 0.380 | 0.500 | 0.953 | 0.953 | 0.000 | 0.967 |

補足(p.19〜20, Appendix C): Auto vs. none は T+S で Qwen3-8B +48.67 pp [37.33, 59.33]、Llama-3.1-8B +54.67 pp [43.33, 65.33]。リンク品質は Qwen3-8B が precision 1.00・recall 0.86、Llama-3.1-8B は完全。アドレスにより書き込みあたりの judge 呼び出しは 1.98 から 0.35 に減り、アドレス無しでは Llama-3.1-8B のリンク precision は 0.49 に落ちる。judge 無しのアドレスのみの supersession は同一主語ライブラリで 47% のメモリを誤って退役させる。

**同一主語ライブラリ（H1、p.20, Table 12）**: 154 主語・323 メモリ。1 主語の複数関係が 1 ライブラリに入る。bootstrap は主語単位のクラスタ。精度差（pp）:

| Comparison | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Addr. T+S − addr. T | +7.02 [4.84, 9.38]* | +27.55 [23.81, 31.41]* |
| Addr. T+gated E − addr. T | +7.22 [4.90, 9.71]* | +19.61 [15.48, 23.74]* |
| Addr. T − BM25 T (text only) | -1.86 [-3.44, -0.31]* | -4.95 [-7.34, -2.48]* |
| Addr. T+gated E+S − addr. T+S | +0.10 [-1.12, 1.24] | -1.44 [-2.97, 0.10] |
| S_cond − S_ind | +0.93 [-0.10, 1.93] | -0.93 [-2.63, 0.83] |
| Ungated joint E (accuracy) | 0.015 | 0.013 |

同一主語の兄弟メモリは主語アドレスにとって最難ケースで、テキストのみではアドレス検証は BM25 よりわずかに悪い。S と E は大きな利得を与え、ゲート付きパッチは ungated joint patch のようには崩壊しない。どの担体でも約 10% の回答が兄弟メモリを混同する(p.20)。

#### RQ3: 更新事実の合成(Table 5、p.11)

左: MQuAKE-CF-3k test（200 ケース・600 問、編集された基底事実のみ書き込み）。

| Method | Multi-hop | Case | Old-answer↓ |
|---|---|---|---|
| No memory | 2.8 | 4.0 | 27.5 |
| T | 69.0 | 79.5 | 6.5 |
| T+S (paired) | 62.2 | 75.0 | 9.2 |
| T+S (v+ only) | 69.3 | 80.5 | 6.3 |
| E only | 5.5 | 8.0 | 14.3 |
| T+E | 76.8 | 85.5 | 3.2 |
| **T+E+S (v+ only)** | 76.5 | 85.0 | 3.0 |

右: 提案の閉形式 E と EasyEdit 原実装（zsRE test・300 編集、composite）。

| Edit method | E only | T+E | T+E+S |
|---|---|---|---|
| EasyEdit ROME | 0.756 | 0.836 | 0.860 |
| EasyEdit MEMIT | 0.739 | 0.852 | 0.876 |
| EasyEdit AlphaEdit | 0.720 | 0.855 | 0.856 |
| Ours (closed-form, subject key) | 0.866 | 0.858 | 0.891 |

(p.11, Table 5。TASK 行 T+E+S(v+ only) と Ours 行は原本で強調表示)

本文: T の多段精度 69.0% に E を足すと 76.8%、TASK（T+E+S+）は 76.5% で +7.5 pp [3.3, 11.8]。利得は S でなく E によるもの。旧答への reversion は 6.5%→3.0% と半減。paired steering は 62.2% に悪化する（橋渡しエンティティが質問に無く、v- が必要なノートを抑制するため）。これが合成時の v+ のみ規則の根拠。提案の主語キー閉形式パッチは、同じ要求下で ROME・MEMIT・AlphaEdit の原実装より強く、S を重ねるとどのエディタも改善する(p.11)。なお S_cond − S_ind は paired ベクトル条件の MQuAKE で -2.67 pp [-4.50, -0.67]*(p.20, Table 14)。

#### モデル横断(Table 6、p.12)

Δ1: T+S − T、Δ2: address-verified T+gated E+S − BM25 RAG（300 件ライブラリ）、Δ3: T+E+S+ − T（MQuAKE）。* は 95% CI が 0 を除外（どちら向きでも）。Gemma-3-27B の zsRE ライブラリと MQuAKE は計算上の理由で事前に不実施と決めていた（n/a）。

| Model | CF:T | CF:T+S | CF Δ1 | CF lib. Δ2 | zsRE Δ1 | zsRE lib. Δ2 | MQuAKE Δ3 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.811 | 0.919 | +10.80* | +16.36* | +5.65* | +16.23* | +7.50* |
| Llama-3.1-8B | 0.518 | 0.948 | +43.02* | +49.37* | +28.04* | +41.40* | +33.83* |
| Qwen3-14B | 0.923 | 0.945 | +2.19* | +6.05* | +7.90* | +11.60* | +1.17 |
| Phi-4 (14B) | 0.756 | 0.956 | +19.97* | +12.99* | +8.20* | +20.12* | +36.00* |
| Gemma-3-27B | 0.849 | 0.888 | +3.92* | +17.65* | -4.61 | n/a | n/a |

下段: T+S（TASK）から各文脈利用ベースライン（同じノート）を引いた composite（pp）。

| Model・dataset | −IKE | −CAD | −CAA | −KSD | −ContextFocus | −CAST |
|---|---|---|---|---|---|---|
| Qwen3-8B・CF | +34.67* | +23.44* | +8.89* | +11.51* | +10.60* | +10.37* |
| Qwen3-8B・zsRE | +0.36 | +15.16* | +9.96* | +6.18* | +11.37* | +5.84* |
| Llama-3.1-8B・CF | +39.37* | +55.06* | +38.37* | +41.37* | +41.90* | +36.90* |
| Llama-3.1-8B・zsRE | +27.06* | +53.21* | +43.02* | +27.56* | +24.27* | +26.29* |
| Qwen3-14B・CF | +2.73* | +7.20* | +2.41* | +2.66* | +2.19* | +2.09* |
| Qwen3-14B・zsRE | -4.06 | +11.32* | +12.04* | +6.75* | +8.04* | +7.12* |
| Phi-4・CF | +5.91* | +21.48* | +24.41* | +19.21* | +19.28* | +21.14* |
| Phi-4・zsRE | -1.31 | +16.29* | +17.45* | +8.64* | +15.83* | +8.43* |
| Gemma-3-27B・CF | +26.37* | +13.86* | +3.52* | +3.53* | +3.92* | +3.68* |
| Gemma-3-27B・zsRE | -9.71* | -0.69 | -2.35 | -4.61 | -2.60 | -4.25 |

(p.12, Table 6)

本文(p.11〜12): 23 比較中 21 が有意に正。利得はモデルが文脈に抵抗するほど大きい（Llama-3.1-8B は T の CF composite が 0.518 と低く +43.0 pp、Qwen3-14B は 0.923 と既に文脈追従的で +2.2 pp）。同じノートを使う場合、最も近い 3 つのステアリング手法（KSD・ContextFocus・CAST）に 10 セル中 9 で有意に勝ち、CAA にも 10 セル中 9 で勝つ。例外は Gemma-3-27B の zsRE で、S は paraphrase 精度を上げる（0.907→0.967）が locality 損傷が増え、ステアリングベースラインとの差は有意でない。IKE はデモンストレーションを足す手法で zsRE の質問形式に特に強く、zsRE の 14B 以上のモデルでは TASK と並ぶか上回る。CounterFact では IKE のデモが強い誤用を招き、TASK が 2.7–39.4 pp リードする。

付録(p.20〜21): ステアリングベースラインの完全 CI: T+S − KSD / ContextFocus / CAST。Qwen3-8B・CF: +11.51 [8.35, 15.22]、+10.60 [7.64, 13.93]、+10.37 [7.35, 13.65]。Qwen3-8B・zsRE: +6.18 [1.47, 11.26]、+11.37 [5.14, 18.77]、+5.84 [1.38, 10.35]。Gemma-3-27B・zsRE: -4.61 [-10.25, 0.01]、-2.60 [-8.29, 2.40]、-4.25 [-9.56, 0.31]。IKE・CAD・CAA の CI は論文の公開テーブルにある（本文には無い）。Qwen3-8B dev の選択強度: CF は KSD 0.125・ContextFocus 0.125・CAST 4、zsRE は KSD 0.125・ContextFocus 2・CAST 1。CAST の条件ベクトルの held-out F1 は CF 0.956・zsRE 0.961。

#### 自由形式対話メモリ（LoCoMo、Table 7、p.13）

LoCoMo test（8 conversation・1,230 問・回答モデル Qwen3-8B 共通）。3 judge 下の正答率（%）と平均入力トークン数。太字は約 300 入力トークン以下の手法の最良。ペア差は conversation 単位の bootstrap。

| Method | Qwen3-8B judge | Qwen3-14B judge | GLM-5.3 judge | Input tokens |
|---|---|---|---|---|
| BM25 top-5 facts (T) | 30.8 | 28.5 | 33.6 | 299 |
| Semantic-address T | 32.8 | 30.3 | 34.6 | 298 |
| Semantic-address T+S (TASK) | 34.2 | 31.0 | 39.3 | 298 |
| Mem0, top-5 | 17.9 | 16.1 | 19.5 | 257 |
| Mem0, top-30 | 26.1 | 24.2 | 30.4 | 1226 |
| A-Mem, token-matched to ours | 28.6 | 27.1 | 30.7 | 294 |
| A-Mem, top-5 | 39.4 | 37.5 | 42.8 | 1248 |
| A-Mem, top-30 | 51.5 | 48.0 | 55.9 | 6845 |
| Full conversation in context (reference) | 60.3 | 57.5 | 64.2 | 19488 |
| TASK − semantic-address T | +1.38* | +0.65 | +4.63* | |
| TASK − Mem0 top-5 | +16.34* | +14.88* | +19.76* | |
| TASK − A-Mem token-matched | +5.61* | +3.90* | +8.62* | |

(p.13, Table 7)

本文(p.12): facts が自由形式で主語キーが適用できないため、E 無しで意味的アドレス＋T+S を用いる。約 300 トークンの同一入力予算で、BM25 検索、S 無しの同じ検索(3 judge 中 2 で有意。Qwen3-8B judge +1.38*・GLM-5.3 judge +4.63* が有意で、Qwen3-14B judge の +0.65 は有意でない。PDF 原本 p.13 で * 無しを確認し、初稿の誤記を修正)、Mem0、トークン一致の A-Mem（3 judge すべてで有意）を上回る。絶対水準は控えめで、4〜23 倍のトークンを使う A-Mem と全会話（65 倍）が明確に高精度。LongMemEval では文字通りの主語キーが関連事実をゲートアウトし E/S が利得を与えないことが、意味的アドレスの動機となった(p.12)。

#### 追加実験（付録 D、p.21）

- **標準編集指標**(p.20): 凍結 test メモリで CounterFact の ES/PS/NS は新旧目的語の mean-token NLL 比較、zsRE は teacher-forced トークン精度で採点し、Score は調和平均。CounterFact では T+S が Score を 5 モデル全てで有意に改善: +16.5（Qwen3-8B）、+33.9（Llama-3.1-8B）、+6.5（Qwen3-14B）、+19.0（Phi-4）、+10.9 pp（Gemma-3-27B）。zsRE では 4 モデルで +2.3 〜 +10.5 pp、Gemma-3-27B で -5.1 pp（生成評価と整合）(p.21)。
- **WISE**: 公開設定から写像したハイパラで、FP32 でも dev 200 リクエスト中 6 件しか編集できず（BF16 も失敗）。チューニング失敗で WISE の上限ではないとして主比較から除外(p.21)。
- **LongMemEval（oracle 履歴、同じ writer、保持した 128 問の knowledge-update と single-session-user）**(p.21): 全抽出事実 99/128（平均 533 トークン）、全 oracle セッション 109/128（4,723 トークン）、BM25 top-5 facts 96/128、文字通りキー検証は 39/128（質問に主語がそのまま含まれることが稀。68/128 問がキー検証済みメモリを持つ）で E と S は上積みを生まない。全事実に paired S を適用すると -25 pp（多数の v- が同時に証拠を抑制）。他 4 質問タイプ（352 問・テキスト手法のみ）も同じ順序。この否定的結果が LoCoMo の意味的アドレスの動機。
- **AppWorld**（dev・57 タスク、ローカル Qwen3-8B [[wiki/concepts/react|ReAct]] エージェント・最大 12 ステップ、手続きノートは学習分割の解のみから採掘）(p.21): タスク成功率はどの手法でもほぼ 0。平均 test-pass 率は メモリ無し 0.252・T 0.259・T+S 0.281（+2.21 pp [-0.35, 5.41]、有意でない）。

Table 15(p.21; dev・100 worlds・composite):

| Method | Qwen3-8B seed 17 | seed 29 | seed 41 | Mistral-7B |
|---|---|---|---|---|
| T | 0.825 | 0.825 | 0.825 | 0.639 |
| T+ungated global vector | 0.762 | 0.762 | 0.762 | 0.719 |
| T+S_ind | 0.897 | 0.881 | 0.898 | 0.933 |
| T+E | 0.701 | 0.730 | 0.717 | 0.765 |
| T+E+S_ind | 0.830 | 0.811 | 0.849 | 0.856 |
| E only | 0.890 | 0.891 | 0.898 | 0.898 |

T+S_ind − T: +7.19, +5.60, +7.33*（各 seed）、+29.35*（Mistral-7B、[22.48, 36.43]）(p.21, Table 15)。3 つの writer seed（テンプレート・負例・プレフィックスを再サンプル）で dev の S 利得は一貫(p.19)。

### 実装詳細・コスト（付録 B、p.18〜19）

- **Writer**: 更新観測のみを見る（CounterFact/zsRE は主語・関係プロンプト・新目的語、MQuAKE は編集された基底事実、LoCoMo/LongMemEval は対話セッション）。出力は T レコード、学習分割から採掘した 4 つの関係テンプレート、hard negatives（同一関係・学習分割の別主語）、汎用 Wikitext プレフィックス。ラベルは予測が凍結された後にのみ使う(p.18〜19)。
- **E**: 値最適化は Adam 25 ステップ・lr 0.5・NLL 0.05 で早期終了、KL とノルム制約付き。共分散は編集層の Wikitext 約 7×10^5 トークンから。パッチは低ランク因子で保存。編集層は学習分割 smoke world で走査（Qwen3-8B の edit-only paraphrase 精度は L4 で 12/16・L6 で 15/16・L8 で 12/16）。他モデルは 3 候補層に同じ規則。予算コントロール（ステップ増・ランク増）は dev で利得なし。AlphaEdit 型の null-space 射影は同一の編集を与えた(p.19)。
- **S**: Adam 40 ステップ・lr 0.02×rms_{ℓ_S}・ゼロ初期化・ノルム罰則。より大きい lr 0.05 は dev で locality を悪化。residual 重み付き変種（事前固定）は同一の結果(p.19)。
- **介入の検証**(p.19): すべての介入は実際の活性または有効重みを変えており、プロンプト置換ではない。FP32 では KV キャッシュ付き生成が全プレフィックス再計算と一致（最大 logit 差 8×10^-5）、アンロードで重みがビット厳密に復元し、S 学習中にベース重みは勾配を受けない。ミニチュア Qwen3 と実トークナイザの 28 個の単体テストが S・E の勾配、決定位置の因果マスク、ロード/アンロード、フック清掃を検証。

コスト（Qwen3-8B・BF16・GPU 1 枚）:

| 担体/設定 | メモリ数 | 秒/メモリ | 前向き回数/メモリ |
|---|---|---|---|
| E（閉形式パッチ）, CounterFact | 300 | 4.0 | 18.8 |
| S_ind（対ベクトル）, CounterFact | 300 | 25.0 | 86 |
| S_cond, CounterFact | 300 | 25.0 | 86 |
| S（意味的アドレス）, LoCoMo | 1,749 | 25.0 | 86 |

(p.19, Table 10。論文本文は A6000 1 枚と記載)

### データ境界・再現性（付録 E、p.21〜22）

分割は主語（CounterFact・zsRE）、最初の編集主語（MQuAKE）、conversation（LoCoMo）でハッシュし、マニフェストは出力前に凍結。writer は test の質問・答え・多段ターゲット・test スコアを一切見ない。各 test は 1 回だけ実行し、主要比較・判定規則・日付は対応する出力が存在する前に判断ログへ登録。失敗とランタイムエラーは分母に残し、インフラ中断は再開のみで結果を理由とする再実行はしない。全表・データ図は生予測とメトリクスファイルからスクリプトで再生成。外部 API を呼んだのは LoCoMo の回答を再判定した GLM-5.3 judge のみ。

### Ablation・分析

- **S の寄与(Table 3)**: ゲート無し大域 evidence ベクトル（CF composite 0.780、誤用 43.5%）やランダム/誤層ベクトル（0.816/0.816）は T 単独（0.811）と同等以下。別メモリの S は 0.875（利得の約 60%）、共有方向のみ 0.909、メモリ固有残差のみ 0.866、完全 S 0.919(p.9, Table 3・p.20, Table 13)。
- **E の役割**: E only は CF で composite 0.893 と高いが、T+E は locality 50.4%・誤用 52.7% と T より悪い（0.745）。E に S_ind を足すと 0.867（誤用 16.3%）。単一事実では T+E+S が T+S を下回る（CF で 4 モデルで下、Gemma-3-27B で同点 0.887 vs 0.888）、ライブラリでは同等(p.12)。E の重み変更が効くのは合成（MQuAKE）のみ(Table 5)。
- **アドレスの役割**: アドレス検証で locality 64.9%→96.9%(Table 4)、常時 ON の joint E は locality 51.3%、ゲート付きは約 95%。3,000 件でも address-verified T+S が 0.926 を保つ(p.10, Figure 5)。
- **v- の合成での害**: MQuAKE で paired steering は 62.2%（T の 69.0% より低い）、v+ のみは 69.3%/76.5%(p.11, Table 5)。LongMemEval でも全事実に paired S を適用すると -25 pp。
- **関連研究が示す S 単独の限界と MemT-1.0 の衝突処理**: Jumle [18] は活性ステアリングのみで保存した事実が clean use で最大 15%(文脈内では 96–98%)しか生き残らないと報告しており、論文は S に内容を持たせない設計の根拠として引く(S 単独は CF の 1.7%)(p.5)。また MemT-1.0 の自己評価では、実世界の事実と衝突する場合は「実世界の事実ではなくナレッジプール」から答えるよう指示で処理しており、調停そのものはモデル側に無い(p.2)。
- **supersession**: 旧 S を退役させない場合 Llama-3.1-8B で S が衝突を増幅（-28.7 pp）、No sup. の stale 率 0.480〜0.500(Table 11)。
- **エディタ比較**: 主語キー閉形式 E（E only 0.866）は EasyEdit の ROME 0.756・MEMIT 0.739・AlphaEdit 0.720 より高く、S を足すと全エディタが改善(Table 5 右)。
- **S_cond vs S_ind**: 11 設定で有意に正が 1、有意に負が 3(Table 14)。編集を意識した S は不要。

### 制約・限界・失敗ケース

論文自身が述べる限界(p.12〜13):
- 利得はモデルがすでに文脈に従う場合に縮む（Qwen3-14B・CounterFact で +2.2 pp）。Gemma-3-27B の zsRE では T+S が T より良くなく（-4.61 pp [-10.25, 0.01]）、IKE が有意に良い。
- 対話メモリでは利得が小さく、全文脈読みやトークンを多く使う A-Mem に遠く及ばない。文字通りの主語キーは自由形式の質問で失敗し（LongMemEval）、意味的アドレスも部分的にしか補えない。
- 改版は supersession に依存し、無ければ S が版衝突を増幅しうる。自動 judge は不完全で、Qwen3-8B では真の更新の 14% を見逃し、1 主語に多数の事実があるライブラリでは Llama-3.1-8B の judge が 34% のメモリを誤って supersede し、どの担体でも約 10% の兄弟メモリが混同されたまま。
- 書き込みコストは 1 GPU で S の学習に約 25 秒・E の編集に約 4 秒/メモリ。ライブラリは数百万ではなく 3,000 件まで。共有方向＋メモリ別ゲートでこのコストの大半を省ける可能性を Section 5.1 の分解が示唆する。
- CounterFact・zsRE・MQuAKE は合成の反事実更新で、回答分類器と LLM judge は公式スコアラーではない。AppWorld ではローカル 8B エージェントがタスクをほぼ完了できず、S は部分 test-pass 率を +2.2 pp しか改善しない（有意でない）。
- 広範な影響: エージェントが保存ノートをより確実に採用するようになることは、誤ったノートをより確実に採用することでもあるため、TASK は出典を検証する writer の後ろに置くべき。メモリ単位・版管理・除去可能という設計は監査と削除を容易にする(p.13)。
- 本まとめ側の補足（論文外）: 主モデルは 8B〜27B の密モデルのみで、MoE・推論（thinking）モードの有効化・長文脈モデルでは未検証（Qwen3 は non-thinking のみ使用、p.7）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Type I（無視）の最大率 | 46%（最大 46.3%） | T のみ、stale 事実が重みにあるクエリ | (p.1, p.3, Figure 2, p.18, Table 8) |
| Type II（誤適用）の最大率 | 24%（24.3%）／T+E で最大 49% | CounterFact 近傍、T／T+E | (p.1, p.18, Table 8) |
| Type III（版混同） | 53% | Qwen3-8B・BM25 RAG・両版が残る | (p.2) |
| Type I 再発率（TASK） | 0〜1.5% | T+S、全 10 セル | (p.9, Table 8, Table 9) |
| 近傍誤用 | 39.2%→7.5% | CF・Qwen3-8B・T→T+S（全近傍） | (p.9, Table 3) |
| composite（CF 単一事実） | 0.811→0.919（+10.80 [7.80, 14.16]） | Qwen3-8B | (p.9, Table 2) |
| composite（zsRE 単一事実） | 0.835→0.892（+5.65 [1.20, 10.20]） | Qwen3-8B | (p.9, Table 2) |
| 300 件ライブラリ（CF） | 0.782→0.946（+16.36 [12.99, 20.31]） | BM25 RAG→address-verified T+gated E+S | (p.9, Table 2) |
| 300 件ライブラリ（zsRE） | 0.803→0.965（+16.23 [11.29, 22.11]） | 同上 | (p.9, Table 2) |
| locality（300 件・CF） | 64.9%→96.9% | BM25 RAG→address-verified T | (p.10, Table 4) |
| 3,000 件スケーリング | BM25 RAG 0.731 / address-verified T+S 0.926 | CF test | (p.10, 11, Figure 5) |
| 自動 supersession の効果 | +48.67 / +54.67 pp | T+S、Qwen3-8B / Llama-3.1-8B | (p.19, Appendix C) |
| MQuAKE 多段精度 | 69.0→76.5（+7.50 [3.33, 11.83]） | T→T+E+S(v+) | (p.11, Table 5, p.9, Table 2) |
| モデル横断で有意な比較 | 21/23 | 5 モデル・Δ1/Δ2/Δ3 | (p.12, Table 6) |
| 最大利得 | +43.02 pp | Llama-3.1-8B・CF Δ1 | (p.12, Table 6) |
| 有意な Δ1 の中で最小の利得 | +2.19 pp(有意でない MQuAKE Qwen3-14B +1.17 と負の Gemma-3-27B zsRE -4.61 はこれより小さい) | Qwen3-14B・CF Δ1 | (p.12, Table 6) |
| 文脈利用ベースライン比 | 10 セル中 9 で有意に優位（KSD・ContextFocus・CAST・CAA） | 同じノート | (p.12, Table 6) |
| LoCoMo（Qwen3-8B judge） | 34.2%（BM25 top-5 は 30.8%、Mem0 top-5 は 17.9%） | 入力約 300 トークン | (p.13, Table 7) |
| LoCoMo 全会話参照 | 60.3% / 19,488 トークン | Qwen3-8B judge | (p.13, Table 7) |
| 書き込みコスト | S 25.0 秒、E 4.0 秒/メモリ | Qwen3-8B・A6000 1 枚 | (p.19, Table 10) |
| E 単体 vs EasyEdit（zsRE） | 0.866 vs ROME 0.756 / MEMIT 0.739 / AlphaEdit 0.720 | E only | (p.11, Table 5) |

## 未収録数値と理由

- 参考文献 [1]〜[64] の年号・巻号・arXiv 番号・ページ番号、およびタイトル中の数値（Phi-4、Llama 3 等）: 研究内容の数値ではないため。
- 本文中の引用番号 [n]（例: [8, 22, 36, 37, 54, 62]）、節・図表番号、脚注の所属番号 $^{1,2}$、メールアドレス中の数字: 研究内容ではないため。
- Figure 1・Figure 3 の模式図(p.2, p.6): 画像で数値を持たない概念図。キャプションの文意は手法節に反映済み。
- Figure 5 の 1,000 件側の中間点（composite・locality の全系列の値）と locality の 3,000 件側の各系列値: 図に数値ラベルが無く原本画像でも読み取れる精度でなかったため。ラベル付きの 3,000 件側 composite と本文・キャプションの数値は収録済み。
- Figure 2・Figure 4 の棒/点: 図中ラベルの数値は Table 8 と一致するため Table 8 に集約（直読で一致を確認）。
- 手法の MemT-1.0 の「34B トークン」は Table 1 と関連研究の記述に収録済み。MemT-1.0 自体の評価数値は本論文に無い。
- 式 (1)〜(4) の係数（λ、層 ℓ の添字など）: 理論証明の式中の係数であり、ハイパラは別途収録済み（層 6/4/9/7/11・14/13/16/16/25、lr、ステップ数）。
- 付録 D の「released tables」にある IKE・CAD・CAA の CI: 論文本文に値が無いため収録不能。
- 「p.22 の再現性記述」中の日付・スクリプト名等は研究結果ではないため省略。
- 抽出（check_coverage）の未収録候補のうち、上記以外の high 候補は本文・表に収録済み（実行結果は writer-notes.md に記録）。

## What it changes in the wiki

- 新規 concepts 候補: **use-time memory hallucination（使用時メモリ幻覚）** — Type I/II/III の定義・指標（reversion / misuse / stale-version rate / composite）を持つ概念ページ。HaluMem など「保存時」幻覚との切り分けを併記。
- 新規 concepts 候補: **TASK memory（Text + Activation Steering + Knowledge editing）** — アドレス（E のキー）で T・E・S を同時にゲートする設計と、内容をテキストに残し使用ポリシーのみモデルへ書く分業。MemT-1.0・Parametric RAG・Knowledge editing との比較(Table 1)。
- 既存 concepts への追記候補: knowledge conflict / context faithfulness（パラメトリック知識と文脈の双方向衝突、大域ステアリングの限界）、activation steering（ゲート付き・対ベクトル・内容を持たない制御）、knowledge editing（ROME 系の主語キーを「アドレス」に転用、joint patch の崩壊）、RAG / agent memory（distractor 検索による Type II、改版時の旧版混同）。
- 既存ページがあれば更新: LoCoMo・MQuAKE・CounterFact・zsRE・HaluMem 等のベンチマーク（[[wiki/catalog/llm-benchmarks-catalog|llm-benchmarks-catalog]] の記載対象なら）。
- Curator の重点との関係: ①中華系モデルの最新情報 — 評価対象に Qwen3-8B/14B を使い（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系の評価は無し）、LoCoMo の judge の 1 つに GLM-5.3 を使用(p.8, p.13)。Qwen3 は non-thinking モードで、Qwen3-14B は T 単独で既に文脈追従的（CF composite 0.923）、Qwen3-8B は主モデル。Qwen3 系の「文脈追従性」の参考値として有用。②[[wiki/concepts/alignment|アライメント]]・学習手法 — 追加学習なしの推論時介入で「文脈（メモリ）と事前知識の調停」を行う手法で、アライメント（faithfulness）の観点から、大域ステアリングより per-query ゲート付きが優位という知見。③ablation — S のゲート有無・ランダム/誤層/他メモリ/共有方向/残差の分解(Table 3, 13)は ablation 設計の参考になる。④VLM — 該当なし（テキストのみ）。
- 注意: 本論文の結果は 8B〜27B の 5 モデルのみで、一般化の範囲は論文の主張どおりに限定して扱う。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/agent-memory]] — エージェントメモリ全般。本論文は「保存時」でなく「使用時」の幻覚と調停を扱う
- [[wiki/concepts/activation-steering]] — 活性ステアリング。本論文は per-memory アドレスでゲートする採用/抑制の対ベクトル。本論文の CAST は条件付き活性ステアリング(Lee et al.)で、既存ページの CAST(安全性論文の別手法)とは別物
- [[wiki/concepts/knowledge-editing]] — 知識編集。ROME 系の主語キーをアドレスに転用し、joint patch の崩壊と ungated 編集による Type II 悪化を示す
- [[wiki/concepts/llm-hallucination]] — 幻覚。文脈矛盾(unfaithful)幻覚の一種としての使用時メモリ幻覚 3 型
- [[wiki/concepts/retrieval-augmented-generation]] — RAG。distractor 検索による Type II と旧版残存による Type III
- [[wiki/entities/locomo]] — 自由形式対話メモリの評価(Table 7)
- [[wiki/entities/longmemeval]] — 文字通りの主語キーが失敗した評価(付録 D)
- [[wiki/entities/appworld]] — 部分 test-pass 率のみ +2.2 pp(有意でない、付録 D)

> Full text: [[raw/papers/TASK_Memory_Beyond_Text_Only_Memory_with_Activation_Steering_and_Knowledge_Editing_against_Memory_Hallucination]]
