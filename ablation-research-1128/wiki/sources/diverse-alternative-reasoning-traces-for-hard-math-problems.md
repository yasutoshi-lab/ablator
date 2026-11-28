---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Diverse_Alternative_Reasoning_Traces_for_Hard_Math_Problems.pdf
sidecar: raw/papers/Diverse_Alternative_Reasoning_Traces_for_Hard_Math_Problems.md
tags: [paper, post-training, math-reasoning, data-synthesis, rejection-sampling, uncertainty]
confidence: high
---

# Diverse Alternative Reasoning Traces for Hard Math Problems

## Citation

- **タイトル**: Diverse Alternative Reasoning Traces for Hard Math Problems
- **著者**: Lukas Aichberger（Johannes Kepler University Linz・Apple インターン中）, Adam Goliński, Arno Blaas, Arwen Bradley, Jacob Springer（Carnegie Mellon University・Apple インターン中）, Mehrdad Farajtabar, Michael Kirchhof, Sinead Williamson（以上の大半は Apple Inc.）(p.1)
- **発表**: NeurIPS 2026 Workshop「Foundations of LLM Post-Training in Changing Environments」の論文（40th Conference on Neural Information Processing Systems の併設ワークショップ。メイン会議論文ではない）。arXiv v1（cs.CL）は 2026-11-25 (p.1)
- **arXiv**: 2611.34928v1 [cs.CL]（p.1 左余白の透かし表記）
- **URL**: https://arxiv.org/abs/2611.34928
- **資金**: Apple Inc. が資金提供 (p.11)
- **OCR 方式と直読補正**: レイアウトモード OCR（GLM-OCR + PP-DocLayoutV3）。直読対象 p.2・p.8 を PDF 原本のページ画像と pdftotext で照合し、OCR 本文と一致を確認（数値の補正なし）。p.1 は OCR が左余白の arXiv ID・日付（arXiv:2611.34928v1 [cs.CL] 25 Nov 2026）と脚注の NeurIPS 2026 Workshop 記載を取りこぼしていたため、ページ画像と pdftotext の両方で確認して Citation に補った。図を含む p.5・p.8・p.23 の図中ラベルを画像で読み、Fig. 5 は Table 2 から再計算して一致を確認。Table 1（p.9）は太字・下線の位置を画像で確認した。

## Summary

- 難問では独立 Monte Carlo（MC）サンプリングで検証を通る trace（accepted trace）が得られず、post-training 用データが取れない問題が残る。論文はこれを「問題カバレッジ」の問題と捉える (p.1)。
- 提案手法 DART は、rejected trace を推論ステップに分解し、位置重み付き不確実性（G-NLL_POS）で上位ステップを選び、正解参照と meta-thought を使って「意図的に異なる」代替ステップを生成してから greedy で続きを書かせる、trace マイニング手法である (p.2, §2)。
- greedy で解けなかった DeepMath-103K の 6,200 問では、DART が 2,971 問（48%）、MC sampling が 2,168 問（35%）を回復し、37% 多い。回復問題あたりの accepted trace 数も 45% 多く（2.67 対 1.84）、回復問題あたりの推定生成コストはほぼ同じ（0.65 対 0.64 ×10^15 FLOPs）で、accepted trace あたりのコストは 30% 低い (p.8, Fig. 5 / Table 2)。
- Llama-3.1-8B-Instruct を SFT した結果、Greedy ∪ pass@32 で DART は 6 評価中 5 評価で最高の点推定、MC sampling に対して最大 +5.07 pt（OpenMathInstruct-2 の AIME 24+25）(p.9, Table 1)。ただし OpenMathInstruct-2 の MATH-500 では STaR（88.12）が DART（87.96）を上回り、MC sampling との差は +0.45〜+5.07 pt で、1 seed・評価セットによるチェックポイント選択のもとでの点推定であり、各手法のコーパスは例数・トークン数が揃っていない (p.9, p.10)。
- 限界: 正解参照を使うため test-time 推論には向かない／モデルは Llama-3.1-8B-Instruct の 1 種・数学のみ／SFT は 1 seed で評価セットによるチェックポイント選択あり (p.10)。

## Key claims

### 何が新しいか（核心）

- 既存の trace 生成（rejection sampling・RFT・ReST）は、問題ごとに独立に全 trace をサンプルし直す。成功確率 q_θ(x) の小さい問題では、k 本引いても少なくとも 1 本 accepted になる確率が 1 − (1 − q_θ(x))^k ≈ k·q_θ(x) と小さい (p.2, Eq. 1)。また各試行は過去の失敗の構造を使わず、どの局所判断を変えるかも制御できない (p.2)。
- DART の差分は 3 点。(1) rejected trace の中で「どのステップを変えるか」を不確実性と位置で選ぶ。(2) 選んだステップを対比文脈として与え、「根本的に異なる推論戦略」の代替ステップをモデル自身に提案させる（正解参照と meta-thought で提案を補助）。(3) 元 trace の接尾部は捨て、代替ステップ以降を greedy で書き直させる (p.3, Eq. 2)。
- STaR との関係: 正解参照を使う点は共通だが、STaR は rejected trace を全体再生成（rationalization）するのに対し、DART は局所的な代替候補を作る。tree search 系（ToT・RAP・ReST-MCTS* など）とは「ステップ選択後にどう代替を提案するか」を扱う点で補完関係にあり、学習済み [[wiki/concepts/critic|critic]] や process reward model を要さない (p.6)。
- 完成 trace は元のデコード方策からの独立サンプルではなく、局所的に分布をずらしたものになる。ただし SFT の目的関数は on-policy サンプリングを要しないため、accepted なものは全て保持する (p.3)。

### 手法

全体は Algorithm 1 (p.5) の手順。入力は問題 x・正解参照 a・モデル p_θ・ステップ予算 m・代替候補数 R。

1. **greedy trace の生成と検証**: CoT 指示 p_CoT = 「Let's think step by step and output the final answer within \boxed{}」で greedy に trace t を作り、Math-Verify で最終答を a と照合する。v(t, a) ∈ {0, 1}。正常終了しない trace は rejected 扱い。accepted ならそのまま保持して終了 (p.3)。
2. **推論ステップ分解（§2.1）**: 行区切りなどの規則ベース分割は、複数行の文を途中で割ったり 1 行に複数ステップを混ぜたりする。そこでまず文末記号と改行で決定的にテキスト断片へ分割し、分解プロンプト p_AUG で「断片の間に [STEP] マーカーを置くか」をモデルに判定させる。trace は teacher-forcing で与え、境界判定は 1 トークンの greedy デコード（再生成・編集なし）(p.3)。コストは小さい: KV キャッシュを連続判定間で再利用、trace 間でバッチ化、rejected greedy trace のみ分解、マイニング時は 10 個のステップが閉じた時点で分解を打ち切る (p.3)。分解は境界を置くだけなので政策モデルである必要はなく、より小さいモデルでの代替は将来課題 (p.3)。
   - 付録 A: 手順は (i) `.` `!` `?` の後に空白または末尾、および改行で断片化（区切り文字と空白は元テキストに付けたまま）、(ii) 注釈を [STEP] で初期化し、断片を足すたびに 1 トークンを greedy デコード、(iii) 出力が [STEP] を開くなら蓄積ステップを閉じてマーカーを挿入、そうでなければ次の断片を同じステップに付ける。設定した閉じステップ数か trace 末尾で判定を止め、残りを最終ステップとして保持する (p.18)。ステップは入力の部分文字列から組み立てるため連結すると t が厳密に復元される。同じ断片 index の判定を trace 間でバッチ化。post-training では 10 個の閉じたステップ＋残りの接尾部を許し、最終ステップは選択対象外。注釈マーカーは学習コーパスに入らない (p.18)。
   - 分解プロンプト p_AUG（p.18）の規則: 新しい推論ステップの先頭に [STEP] を置く／推論ステップは自己完結した論理単位（前提の設定、問題や直前ステップの言い換え、計算・代数操作、規則・定理の適用、コードブロックの実行、結論の導出）／コードは全ブロックまたは後続の全行で 1 ステップ／文章は原則 1 文が 1 ステップ（分けられない一連の操作・思考のみ複数文）／曖昧なときは常に [STEP] を挿入／元テキストは編集・言い換え・並べ替え・置換をしない。固定の demonstration（2x + 3 = 11 を解く例）を付ける (p.19)。
   - 例（付録 A.2）: Llama-3.1-8B-Instruct が OpenMathInstruct-2 の問題（sin(a+b)=3/5・cos(a+b)=4/5 のとき tan((a+b)/2) を求める。正解 1/3）に対して作った rejected greedy trace を、[STEP] 単位に分解した例が示されている。半角公式を tan(θ/2) = (1 − cos θ)/sin θ と書いた後、加法定理を使って二乗和を取る方向へ進み、途中で自明な恒等式 sin² a + cos² a = 1 に至って行き詰まる (p.19-20)。
3. **推論ステップ選択（§2.2）**: 全ステップに代替候補を作ると trace 長に比例してコストが増えるため、2 つの直観（(i) 不確実なステップは見直す価値がある、(ii) 代替戦略は trace の早い位置ほど現れやすい）に基づく選択規則を比べ、位置重み付き G-NLL（Aichberger et al., 2026）を採用する (p.4)。
   - u(s^j) = −(1/j) Σ_{i=1}^{|s^j|} log p_θ(s^j_i | x, s^{<j}, s^j_{<i}) (p.4, Eq. 3)。j で割ることで早い位置の不確実ステップを優先する。理由は、早い段階のステップを置き換えるほど残りの trace を大きく変えられるため。スコア最大のステップを選ぶ。最終ステップは選択対象外 (p.4)。
   - 比較対象（付録 B）: G-NLL（greedy 負対数尤度）、PPL（トークン確率の幾何平均の逆数）、MAX（最も確率の低いトークン）、POS（位置のみ）、LLM（モデル自己申告の確信度。正解参照付きで引き出したもの）、RAND（ランダム）。添字 POS は 1 始まりの位置 j で割ることを指し、大きいスコアが先 (p.20)。
4. **推論ステップ多様性サンプリング（§2.3）**: 選んだステップ s^j について、別の戦略に従う代替候補 s_ALT^{j,r} を生成する。単純な基線はステップ単位の MC sampling（p_θ(·|x, s^{<j}) から温度 T でサンプル）だが、元ステップ s^j に条件付けないので「違うこと」を明示的に促せない (p.4)。
   - 多様性プロンプト p_DIV: s^j を対比文脈として含め、根本的に異なる推論戦略での代替候補を作らせる。代替候補は、(a) 単一の自己完結ステップ、(b) 保持した接頭辞 s^{<j} と同じ形式・文体で続く、(c) s^j を繰り返さず参照もせず置き換える、(d) s^j が予期していない非自明な視点を与える、を満たす (p.4, 付録 C.1)。
   - 代替候補は逐次生成: r 番目の候補のプロンプトには選択ステップと過去の全代替候補を入れる。greedy デコードでも文脈が変わるので異なる候補が出やすいが、意味的多様性は保証されない (p.4)。
   - DART (w/ sol, w/ rsn) ではプロンプトに正解参照 a（「開示するな」という指示付き）を追加し、まず代替戦略についての meta-thought を書かせる。両者とも提案の補助にすぎず、meta-thought は破棄し、続き c^{j,r} は元の指示 p_CoT のみで s^{<j} ‖ s_ALT^{j,r} から greedy 生成する（p_DIV・a・meta-thought は見ない）。よって正解参照は代替候補を通じてのみ完成 trace に入る (p.4)。
   - 付録 C.1 のプロンプト構成: 「問題とこれまでのステップが与えられ、現在ステップの代わりになる別の推論ステップをまず考え、次に提案せよ。解答も与えるが、提案ステップは解答を明示してはならず、そこへ向けて推論を進めること」。タグは `<problem>` `<previous_steps>` `<current_step>` `<solution>`。meta レベルでは数文の `<thought>` を書き、その後 `<alternative_step>` に単一ステップを出力させる。2 回目以降は選択ステップと過去の全代替候補を別々の `<current_step>` ブロックとして入れ、それらすべてと異なる候補を求める (p.21)。
   - 出力: 完成 trace は t_ALT^{j,r} = s^{<j} ‖ s_ALT^{j,r} ‖ c^{j,r}（接尾部 s^{>j} は捨てる）(p.3, Eq. 2)。共有接頭辞は再生成しないが、代替候補の生成分の計算は上乗せされる (p.3)。
   - 付録 C.2 の例: 上記の問題で、半角公式を使うステップ s^1 を、tan(a+b) = 3/4 を先に求めるステップに置き換える。続きは半角公式 tan((a+b)/2) = (1 − cos(a+b))/sin(a+b) = (1/5)/(3/5) = 1/3 で正解に至る。meta-thought は「公式に頼らず与えられた三角関数値から直接計算する方向」といった内容で、完成 trace には含まれない (p.22)。
5. **問題カバレッジの定義**: 問題カバレッジ = accepted trace を 1 本以上持つ問題の数。greedy で accepted → greedy-solved、さもなくば greedy-unsolved。greedy-unsolved 問題の「回復」は accepted な代替 trace を得ること (p.3)。カバレッジは 1 問を何本 accepted でも 1 と数え、trace 間の意味的多様性は測らない (p.6)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| モデル（生成・SFT 初期値） | Llama-3.1-8B-Instruct（Llama 3.1 Community License） | (p.5, p.31, Table 3) |
| 成分分析データ | MATH-500（method development 兼評価）。greedy-solved 224 問。正常終了した greedy trace は 440 | (p.5, Fig. 3 / p.23, Fig. 6) |
| マイニングデータ | DeepMath-103K（He et al., 2025）・OpenMathInstruct-2（Toshniwal et al., 2025）。難易度分析は 512 trace のプールで実施 | (p.6) |
| コスト分析 | DeepMath-103K の greedy-unsolved 6,200 問（DART と MC sampling で共有）。8 本の完成 trace／問題 | (p.8, Fig. 5) |
| SFT 用マイニング問題 | OpenMathInstruct-2 の 16,384 問（16k）／DeepMath-103K の 8,192 問（8k）。空の答えと完全重複の問題文を除外。DeepMath-103K は難易度注釈 5 以上 | (p.29, §F) |
| 評価ベンチマーク | MATH-500、AIME 22+23、AIME 24+25（2022〜2025 年の AIME） | (p.29, §F) |
| trace 生成 | greedy は T=0、MC sampling・RFT は T=1。trace は 4,096 トークン上限。repetition penalty 1.05 | (p.29, §F) |
| DART 設定 | rejected greedy trace ごとに最大 4 個の非最終ステップを選び、各ステップで代替候補 2 個（最大 8 完成 trace）。meta-thought・代替候補・続きは全て T=0。分解は 10 個の閉じたステップ＋残りの接尾部 | (p.29, §F) |
| SFT | AdamW・2 epoch・学習率 10^-5・weight decay 0・10% 線形 warm-up・実効バッチサイズ 128・最大系列長 4,096・seed 42 | (p.29, §F) |
| 評価指標 | Greedy ∪ pass@32: 別の greedy trace か 32 本の確率的 trace（T=1）のどれかが accepted なら正解。区間は記録済みプールから 32 本を非復元で繰り返し引いた中央 95% 範囲（学習 seed とチェックポイント選択の不確実性は含まない） | (p.10, p.29) |
| ソフトウェア | [[wiki/entities/pytorch|PyTorch]]・[[wiki/concepts/vllm|vLLM]]・Ray・[[wiki/concepts/deepspeed|DeepSpeed]]・Hugging Face Transformers/Datasets/TRL・Math-Verify（Math-Verify を含め Apache 2.0 等。PyTorch は BSD 系） | (p.31, §G.2) |
| 計算資源（GPU 種別×台数×時間） | 論文に記載なし（確認できなかった） | — |

比較対象（SFT 用マイニング手法、いずれも accepted trace のみ保持）(p.9):

| 手法 | 内容 |
|---|---|
| Greedy | accepted な greedy trace のみ。全コーパスに含まれるベース |
| MC sampling | rejected greedy trace ごとに T=1 の独立な全 trace を 8 本（標準的な rejection sampling） |
| STaR | rejected greedy trace ごとに正解参照付きの rationalization を 1 本 |
| RFT | rejected greedy trace ごとに正解参照付きの全 trace を T=1 で 8 本 |
| DART | 最大 4 つの選択ステップ × 各 2 代替候補 → greedy 継続。rejected greedy trace あたり最大 8 完成 trace |

STaR と RFT は「適応した」マイニング基線で、DART と同様に正解参照を受け取る。各コーパスは例数・トークン数が揃っていない（回復する問題数と accepted 数が手法ごとに異なるため）(p.9)。SFT の学習 trace は元の問題 x と CoT 指示 p_CoT のみとペアにし、マイニング用の補助情報は一切含めない。評価も同じタスクプロンプトで、正解参照・rejected trace・代替候補・meta-thought は与えない (p.9)。

**難易度層の定義（付録 D）**: 512 本の独立 trace（T=1）のうち accepted な本数 512·q̂(x)（Eq. 4）で 8 層に分ける。範囲は難易度 1〜8 でそれぞれ [135, 512]・[85, 133]・[52, 83]・[32, 50]・[17, 30]・[7, 15]・[1, 4]・{0}（ほぼ等サイズになるよう選択）。各範囲で greedy-unsolved の最初の 255 問までを保持する。MC sampling は q̂ 推定に使ったのと同じ順序付きプールの 401〜400+k 番目を使う。よって q̂(x)=0 の層では MC sampling の回復は定義上 0 (p.24)。

### 主結果

#### (a) MATH-500 での成分分析（ステップ選択）

- 125 問（greedy-unsolved かつ完成 trace に accepted と rejected の両方がある問題）で、最初の accepted trace の平均順位は G-NLL_POS が 4 弱、ランダム選択が 7 弱で、約 40% 削減。全ての不確実性・位置ベースのスコアはランダムより低い平均順位で互いに近く、自己申告確信度（LLM）はやや劣る (p.4, Fig. 2)。
- この数字は記録済みの完成 trace 集合内での順位付けの有効性を測るもので、greedy-unsolved 全体の探索コストではない。全完成 trace が rejected の問題は順位が未定義、全て accepted なら全スコアが順位 1 で区別できないため除外する。順位は代替候補数を数えるもので、モデル呼び出し数・トークン数・時間ではない (p.20, §B)。
- Fig. 2 の各バーの具体値は図中に数値ラベルがなく、本文の「4 弱」「7 弱」以外は読み取れなかった。

#### (b) MATH-500 での成分分析（多様性サンプリング）

problem coverage（# Problems solved、greedy-solved 224 を含む）。ステップあたり 1 候補での最大予算の比較、および Fig. 3 のバー値 (p.5, Fig. 3)。

| 手法 | カバレッジ（問題数） |
|---|---|
| Greedy | 224 |
| ステップ MC（sampled 継続） | 372 |
| ステップ MC（greedy 継続）［主基線］ | 372 |
| DART w/o sol, w/o rsn | 382 |
| DART w/ sol, w/o rsn | 385 |
| DART w/o sol, w/ rsn | 379 |
| DART（w/ sol, w/ rsn） | 394 |
| 全 trace MC（Greedy ∪ pass@1） | 256 |
| 全 trace MC（Greedy ∪ pass@51） | 380 |
| 全 trace MC（Greedy ∪ pass@1024） | 417 |

（正常終了した greedy trace は 440 で、図中の破線）(p.5, Fig. 3)。ステップ MC は sampled 継続・greedy 継続とも 372 と表示される。本文の「DART 170 回復 対 148」は greedy 継続側（224 + 148 = 372, 224 + 170 = 394）と整合する。Fig. 3 の列順は軸ラベル（MC sampled・MC greedy・w/o sol w/o rsn・w/ sol w/o rsn・w/o sol w/ rsn・DART）から読み、w/o sol 系の値が本文の 158（= 382 − 224）・155（= 379 − 224）と整合することを確認した。

- 正常終了した greedy trace を持つ問題のうち、最大の評価ステップ予算で DART は 170 問を回復し、ステップ MC（greedy 継続）の 148 問より約 15% 多い。正解参照を外すと、meta-thought なしで 158 問、ありで 155 問で、「正解参照は役立つが改善に必須ではない」 (p.5)。
- ステップあたり 1〜4 候補での被覆（greedy-solved 224 を含む）: DART は 350・373・386・394 問、ステップ MC（greedy 継続）は 332・356・365・372 問 (p.5, Fig. 6)。最大予算では全 trace MC の 51 trace（380 問）の被覆も上回る (p.5)。
- 全 trace MC を 1,024 trace 引いても回復できない問題を DART が回復する例があり、補完的なカバレッジを示す (p.5, §C.3)。
- 付録 C.3 (p.23, Fig. 6): 4 候補で DART は 394 問（224 の greedy-solved を含む）、ステップ MC（greedy 継続）は 372 問。差は 22 問で、greedy-unsolved の回復で見ると 14.9% 多い。全 trace MC の最大表示予算（1,024 trace）は 417 問だが、それでも DART が回復する問題の一部は取りこぼす。したがって「任意の予算での優位」ではなく補完的カバレッジを示す。

Fig. 6 の全バー値（p.23、画像拡大で読み取り。順序はステップあたり候補数 #1〜#4 の各群で MC sampled / MC greedy / DART w/o sol,w/o rsn / w/ sol,w/o rsn / w/o sol,w/ rsn / DART。軸ラベルの並びと、本文の DART・MC greedy の値との一致で割り当てを確認）:

| 候補数/ステップ | ステップ MC（sampled） | ステップ MC（greedy） | w/o sol, w/o rsn | w/ sol, w/o rsn | w/o sol, w/ rsn | DART |
|---|---|---|---|---|---|---|
| #1 | 329 | 332 | 339 | 348 | 336 | 350 |
| #2 | 353 | 356 | 364 | 368 | 361 | 373 |
| #3 | 365 | 365 | 374 | 381 | 374 | 386 |
| #4 | 372 | 372 | 382 | 385 | 379 | 394 |

全 trace MC（Greedy ∪ pass@k）: k=1 で 256、k=12 で 340、k=25 で 362、k=38 で 373、k=51 で 380、k=1024 で 417 (p.23, Fig. 6)。greedy-solved は 224、正常終了した greedy trace は 440 (p.23, Fig. 6)。上表は 300 dpi に拡大したバーのラベルの読み取りで、列の割り当ては軸ラベルの並びによる。本文が直接引用する値（DART の 350・373・386・394、ステップ MC（greedy）の 332・356・365・372、#4 の w/o sol 系 382・379）との一致で割り当てを裏づけたが、それ以外のバー値は図の読み取りである。

#### (c) 2 つのマイニングデータでの回復（Fig. 4）

- 比較: greedy-unsolved 問題のみ。k ∈ {1, 2, 4} の完成 trace 予算で、MC sampling は T=1 の独立な全 trace を k 本、DART は同じ k を選択ステップと代替候補に配分する。k=2 では「1 ステップで 2 候補」と「2 ステップで各 1 候補」の両方を評価し、1 ステップ内の複数候補と複数ステップへの介入の効果を切り分ける (p.6)。
- 結果: 両データセット・全ての表示予算配分で DART の合計カバレッジが MC sampling より高い（より大きい予算は Fig. 8・9 (p.26-27)）。k=2 の 2 配分はいずれも k=1 を上回り、2 つの選択ステップで各 2 候補（k=4）が最高カバレッジ。ステップ内・ステップ間の両方で複数の代替候補を探索する価値を支持する (p.6)。
- 最難層でも DART は問題を回復する。2 手法の回復集合は部分的に重なり、DART のみ・MC sampling のみで回復される問題がある。両者の組み合わせでさらにカバレッジを広げられる可能性が示唆される (p.6)。
- 序論の主張: DART は 37% 多い問題を回復し、回復問題あたり 45% 多い accepted trace を生成する (p.2)。また難問ほど差が大きく、最大で問題カバレッジが 2 倍（Fig. 4）(p.2)。
- Fig. 4 は棒グラフ（難易度層 1〜8 別の回復数、縦軸 0〜250）で、各バーの数値ラベルが無く本文にも個別の値がないため、個別の値は転記しない。図の定性的特徴（ページ画像の目視による印象で、論文本文の記述ではない）: 難易度層が上がる（q̂ が小さい）ほど回復数が急減し、DART のみで回復する領域（赤斜線）が MC sampling のみ（赤）より広い層が多いように見える。最難層（層 8）は MC sampling の回復が定義上 0 (p.7, Fig. 4)。

#### (d) 生成コスト分析（Fig. 5・Table 2）

- 設定: greedy-unsolved の DeepMath-103K 6,200 問。MC sampling は問題あたり T=1 で 8 本の全 trace。DART は最大 4 ステップ×各 2 候補（最大 8 完成 trace）。各完成 trace でまず meta-thought と代替候補を T=0 で生成し、続きを greedy で生成。両手法とも 4,096 トークンの補完上限（DART では保持した接頭辞と代替候補も上限に含める）。保持接頭辞の KV キャッシュは再利用して再計算を避ける。完成 trace は最大 49,600 本（= 6,200 × 8）(p.8)。
- FLOPs 推定は代替候補生成と trace 完成を含み、推論ステップ分解・共通の初回 greedy 試行・生成以外のオーバーヘッドを除く。エンドツーエンドの実行時間ではない (p.8)。

Fig. 5（p.8）の値:

| 指標 | MC sampling | DART | 備考 |
|---|---|---|---|
| (a) 回復した割合（greedy-unsolved のうち） | 35% | 48% | 6,200 問中 2,168 問と 2,971 問。誤差棒は 95% Wilson 区間 |
| (b) 試行問題あたり matmul FLOPs（×10^15） | 0.22 | 0.31 | DART は +39% |
| (c) 回復問題あたり matmul FLOPs（×10^15） | 0.64 | 0.65 | ほぼ同じ |
| (d) accepted trace あたり matmul FLOPs（×10^15） | 0.35 | 0.24 | DART は −30% |

（軸の単位表記は図上で 10^15 と読めた。Table 2 の F_m から再計算して整合を確認: 1.380×10^18/6,200 = 2.23×10^14、1.917×10^18/6,200 = 3.09×10^14、1.380×10^18/2,168 = 6.37×10^14、1.917×10^18/2,971 = 6.45×10^14、1.380×10^18/3,987 = 3.46×10^14、1.917×10^18/7,921 = 2.42×10^14。(p.8, Fig. 5 / p.28, Table 2)）

Table 2（p.28）: 6,200 問での記録カウンタと FLOPs 推定。T_m・Z_m は百万単位、P_m は十億単位、F_m は 10^18 FLOPs 単位。

| 手法 | T_m | P_m | Z_m | Recovered | Accepted | F_m |
|---|---|---|---|---|---|---|
| MC sampling | 86.85 | 145.26 | 86.73 | 2168 | 3987 | 1.380 |
| DART | 124.52 | 158.36 | 90.81 | 2971 | 7921 | 1.917 |

- カバレッジとコスト: DART は 2,971/6,200（48%）、MC sampling は 2,168（35%）で 37% 多く回復。試行問題あたりの推定コストは 39% 高い。一方、回復問題あたりのコストはほぼ不変で、accepted trace あたりのコストは 30% 低下（accepted 数がほぼ 2 倍のため）(p.8)。
- コスト増の説明: 試行問題あたりのコスト増は主に処理トークン数による。射影と MLP の演算が推定 FLOPs の約 88%（MC sampling）・91%（DART）。DART は uncached な prompt＋生成トークンが 43% 多い（各完成 trace が多様性プロンプトと meta-thought を含むため）が、因果トークン対（attention の計算量）は 9% 増にとどまる。保持接頭辞の KV キャッシュを再利用するため (p.8, Table 2)。
- accepted trace の収量: DART は MC sampling の 1.37 倍の問題を回復し、回復問題あたり 2.67 本の accepted trace（MC sampling は 1.84 本）で、さらに 1.45 倍。両者で accepted trace がほぼ 2 倍になる。accepted trace は意味的な重複除去をしていない (p.8)。
- 再計算（Table 2 から）: 2,971/2,168 = 1.370、7,921/2,971 = 2.666、3,987/2,168 = 1.839、2.666/1.839 = 1.450、7,921/3,987 = 1.987、124.52/86.85 = 1.434、158.36/145.26 = 1.090、1.917/1.380 = 1.389。いずれも本文の数値と一致。

#### (e) SFT 後の下流評価（Table 1）

Greedy ∪ pass@32 精度（%）。Llama-3.1-8B-Instruct を、OpenMathInstruct-2 の 16k 問または DeepMath-103K の 8k 問からマイニングした trace で SFT。Base は SFT 前。各値は評価チェックポイント間の最高点推定。括弧は、記録済みプールから 32 本を非復元で繰り返し引いたときの中央 95% 範囲（別の accepted greedy trace を上書きとして扱う）。学習 seed とチェックポイント選択の不確実性は含まない。太字は列の最大、下線は 2 番目に大きい値 (p.9, Table 1)。

| 手法 | OMI2 MATH-500 | OMI2 AIME 22+23 | OMI2 AIME 24+25 | DeepMath MATH-500 | DeepMath AIME 22+23 | DeepMath AIME 24+25 |
|---|---|---|---|---|---|---|
| Base | 82.23 [82–85] | 15.90 [12–20] | 16.94 [12–22] | 82.23 [82–85] | 15.90 [12–20] | 16.94 [12–22] |
| Greedy | 87.73 [86–89] | 19.61 [15–23] | 23.52 [17–30] | 87.18 [86–88] | 22.60 [17–28] | 22.62 [18–28] |
| MC sampling | 87.09 [86–88] | 21.66 [17–27]（下線） | 23.05 [18–28] | 87.47 [86–89]（下線） | 22.88 [18–27] | 23.02 [18–27]（下線） |
| STaR | **88.12** [87–89]（太字） | 19.95 [15–25] | 26.45 [20–32]（下線） | 86.92 [86–88] | 20.80 [15–25] | 22.22 [17–27] |
| RFT | 84.21 [83–85] | 14.13 [10–17] | 19.07 [15–23] | 84.66 [83–86] | 23.91 [18–28]（下線） | 18.85 [13–25] |
| DART | 87.96 [87–89]（下線） | **24.25** [18–30]（太字） | **28.12** [23–33]（太字） | **87.92** [87–89]（太字） | **24.89** [20–30]（太字） | **23.73** [18–28]（太字） |

（OMI2 = OpenMathInstruct-2。DeepMath = DeepMath-103K。太字・下線の位置はページ画像で確認。）

- DART の MC sampling に対する差（再計算）: OMI2 は MATH-500 +0.87、AIME 22+23 +2.59、AIME 24+25 +5.07。DeepMath は MATH-500 +0.45、AIME 22+23 +2.01、AIME 24+25 +0.71。6 組すべてで DART が MC sampling の点推定を上回る (p.10)。序論の「最大 5 pt」は OMI2 の AIME 24+25（+5.07）に当たる (p.2)。
- DART は 6 評価中 5 評価で最高（AIME の 4 評価すべてを含む）。OMI2 の MATH-500 では STaR が 88.12 で DART（87.96）をわずかに上回る (p.10)。DART は RFT を 6 設定すべてで、STaR を 5 設定で上回る (p.10)。
- MATH-500 は多様性プロンプトとステップ選択規則の開発に使われ、AIME はどちらにも使われていない。ただし AIME のスコアはチェックポイント選択には使われた (p.10)。
- Fig. 10（付録 F、p.30）: OMI2 での SFT 後の Greedy ∪ pass@k 曲線。(a) は評価セットごとにチェックポイントを選択、(b)〜(d) は MATH-500／AIME 22+23／AIME 24+25 で選んだ 1 つのチェックポイントを全 3 セットで評価する（選択に使ったセットの選択バイアスは除去されない）。曲線の値は図のみで数値ラベルがなく、転記しない (p.29-30)。

### Ablation・分析

- **ステップ選択規則**（Fig. 2・§B）: G-NLL_POS が最良、平均順位 4 弱 対 ランダム 7 弱（約 40% 減）。G-NLL・PPL・MAX とその位置重み付き版、POS 単独はいずれもランダムより良く似た水準で、選択の効果はスコアの選び方に頑健。LLM 自己申告確信度はやや劣る (p.4)。
- **正解参照と meta-thought の 2×2 アブレーション**（Fig. 3・Fig. 6）: 最大予算（#4）で DART 394、w/ sol・w/o rsn 385、w/o sol・w/o rsn 382、w/o sol・w/ rsn 379、ステップ MC（greedy 継続）372。正解参照を外してもステップ MC を上回る（158・155 問の回復 対 148 問）(p.5, p.23)。meta-thought のみを足した場合（w/o sol・w/ rsn 379）は足さない場合（382）より低く、単独の効果は見えない。両方を足した DART（394）が最大 (p.5, Fig. 3)。※ 最後の解釈は図の数値差からの推測で、論文は「meta-thought 単独の効果」を明示的には論じていない。
- **候補数・ステップ数**（Fig. 4・Fig. 8・Fig. 9）: 複数候補とステップをまたぐ探索の両方がカバレッジを押し上げ、k=4（2 ステップ×2 候補）が最高 (p.6)。
- **難易度の人手ラベルとモデル依存難易度**（付録 D、Fig. 7）: DeepMath-103K の部分集合を GPT-4o の AoPS ガイドライン準拠注釈で分けると、greedy-solved 数は難易度レベルに対して単調でなく、レベル 8〜9 がレベル 5〜7 より多い。これは各レベルの問題数に依存するもので、問題あたりの成功確率の逆転を示すものではない。人手の難易度ラベルとモデル依存量 q_θ(x) は目的が異なり、論文は q̂(x) を MC sampling の記録済みプール内での回復を述べるために使う (p.24)。
- **生成コスト会計**（付録 E）: 手法 m について、T_m = 記録された uncached prompt トークンと生成トークンの合計、P_m = キャッシュを考慮した因果トークン対の数、Z_m = 語彙ヘッド評価の数。キャッシュ済み接頭辞長 c の後に長さ u の uncached prefill 接尾部があるとき prefill は cu + u(u+1)/2 対を寄与し、長さ p の prompt の後に d トークン生成すると pd + d(d+1)/2 対を寄与する。報告された生成トークンを全て decode クエリ位置として数える規約のため、返却系列ごとに 1 位置ぶん [[wiki/concepts/transformer|Transformer]] 評価を過大計上しうる。1 リクエストが複数系列を返す場合は最初のトークンの logits を共有するので Z_m = G_m − S_m + R_m（G_m・S_m・R_m は生成トークン数・返却系列数・リクエスト数）(p.28)。
  - FLOPs（密なゲート付きデコーダ、L 層・隠れ幅 h・中間幅 f・クエリ幅 d_Q・KV 幅 d_KV・語彙 V）: F_m = 2L·T_m·(h·d_Q + 2h·d_KV + d_Q·h + 3h·f) + 4L·d_Q·P_m + 2h·V·Z_m (p.28, Eq. 5)。第 1 項が Q/K/V/O とゲート付き MLP の射影、第 2 項が query-key と attention-value の積、第 3 項が語彙射影。multiply-add は 2 FLOPs。Llama-3.1-8B-Instruct は L=32・h=d_Q=4,096・d_KV=1,024・f=14,336・V=128,256。これらから、モデルトークンあたり射影・MLP が 13,958,643,712 FLOPs、因果トークン対あたり attention が 524,288 FLOPs、語彙ヘッド評価あたり 1,050,673,152 FLOPs (p.28)。この 3 つの値は式から再計算して一致を確認した。
  - 推定は uncached な prompt クエリのみを課金し、キャッシュ済みキーに対する decode クエリの attention は残す。[[wiki/concepts/embedding|embedding]] lookup・正規化・RoPE・非線形活性・[[wiki/concepts/softmax|softmax]]・サンプリング・パディング・通信・検証器と CPU の処理・特定カーネルの余分な演算、共有 greedy 生成・推論ステップ分解・学習・評価は含めない。したがって Fig. 5 は「ステップ選択後の支配的な生成演算の推定」で、実行時間・エネルギー・ハードウェアコストではない (p.28)。
- **サンプリング予算曲線**（Fig. 10、p.30）: 付録 F 参照。数値は図のみ。

### 制約・限界・失敗ケース

- DART は代替候補の構築に正解参照を使うため、test-time 推論ではなく post-training 用 trace マイニング向き。ただし正解参照を外した版もステップ MC を上回る (p.10, §6)。
- 最終答の正しさのみを検証し、探索は問題カバレッジで評価する。中間ステップの妥当性は保証されない（outcome 検証系に共通の限界）(p.10)。付録 G.1 でも、最終答の検証は中間ステップの正しさを保証せず、accepted trace での学習が誤りを伝播しうると述べる (p.31)。
- カバレッジ比較は完成 trace 数を揃えたもので、計算コストは 1 つの代表的な運用点で別途分析した。FLOP 推定は推論ステップ分解を含まず、実行時間も測っていない (p.10)。SFT の比較は「手法全体」の比較で、コーパスのサイズ・構成・学習量が同時に変わる (p.10)。
- 評価は主に 1 つのモデル（Llama-3.1-8B-Instruct）と数学的推論に限られる。MATH-500 は手法開発に使われた。SFT は 1 seed で、評価セットによるチェックポイント選択があり、完全一致の重複除去では近傍重複による汚染を排除できない (p.10)。付録 F でも、近重複の除染処理は問題文の完全一致のみで、残存する重複・ベンチマーク汚染は除外できないと明記する (p.29)。Table 1 の結果は探索的な、評価セットで選択した結果と位置づけられる (p.29)。
- 難易度層の評価では、MC sampling が層の定義に使った同一プールを使うため独立ではなく、q̂=0 の層では MC sampling の回復が定義上 0。独立な難易度推定プールが必要と明記 (p.7, p.24)。
- accepted trace は意味的な重複除去をしておらず、カバレッジも意味的多様性を測らない (p.6, p.8)。
- 今後の課題: モデル規模・領域をまたぐ検証、post-training 全体にわたる適応的な trace マイニング（モデル能力の変化に応じて残った難問を狙う）、分解に小さいモデルを使うこと (p.3, p.10)。
- 付録 G.1（Broader impacts）: 推論能力の向上は数学以外にも含意があるが、本論文では評価していない (p.31)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 問題回復数 | 2,971/6,200（48%）対 MC sampling 2,168（35%）、+37% | DeepMath-103K の greedy-unsolved、約 8 完成 trace／問題 | (p.8, Fig. 5 / Table 2) |
| 試行問題あたり推定コスト | 0.31 対 0.22（×10^15 FLOPs）、+39% | 同上 | (p.8, Fig. 5) |
| 回復問題あたり推定コスト | 0.65 対 0.64（×10^15 FLOPs） | 同上 | (p.8, Fig. 5) |
| accepted trace あたり推定コスト | 0.24 対 0.35（×10^15 FLOPs）、−30% | 同上 | (p.8, Fig. 5) |
| accepted trace 総数 | 7,921 対 3,987（約 2 倍） | 同上 | (p.28, Table 2) |
| 回復問題あたり accepted 数 | 2.67 対 1.84（1.45 倍、論文序論では 45% 増） | 同上 | (p.8) |
| uncached トークン／因果トークン対 | +43%／+9% | DART 対 MC sampling | (p.8, Table 2) |
| ステップ選択: 最初の accepted trace の平均順位 | G-NLL_POS 4 弱 対 RAND 7 弱（約 40% 減） | MATH-500、125 問 | (p.4, Fig. 2) |
| MATH-500 被覆 | DART 394 対 ステップ MC（greedy 継続）372 | greedy-solved 224 を含む、ステップあたり 4 候補 | (p.5, Fig. 3 / p.23, Fig. 6) |
| MATH-500 回復数 | 170 対 148（約 15% 増）。w/o sol で 158（w/o rsn）／155（w/ rsn） | greedy-unsolved のうち正常終了 greedy trace を持つ問題 | (p.5) |
| 全 trace MC の被覆 | 256（pass@1）・380（pass@51）・417（pass@1024） | MATH-500、greedy-solved 224 を含む | (p.5, Fig. 3) |
| SFT 後 AIME 24+25（OMI2） | DART 28.12 対 MC sampling 23.05（+5.07） | Llama-3.1-8B-Instruct、Greedy ∪ pass@32 | (p.9, Table 1) |
| SFT 後 AIME 22+23（OMI2） | DART 24.25 対 21.66 | 同上 | (p.9, Table 1) |
| SFT 後 MATH-500（DeepMath） | DART 87.92 対 87.47 | 同上 | (p.9, Table 1) |
| Base（SFT 前） | MATH-500 82.23、AIME 22+23 15.90、AIME 24+25 16.94 | Greedy ∪ pass@32 | (p.9, Table 1) |
| 難易度層 8 | 層 8 は 512 本中 accepted 0 本（MC sampling の回復は定義上 0） | 8 層（255 問上限）の最難層 | (p.24, §D) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ範囲・DOI・arXiv ID: 研究内容ではない書誌情報のため。
- p.1 脚注の所属表記・p.31 §G.2 の外部資産の版・ライセンス名: 研究内容ではない。ライセンスは Table 3 の概要のみ収録（下記、本文中ではなくここに記録）。Table 3 の内容: Llama-3.1-8B-Instruct は Llama 3.1 Community License（Acceptable Use Policy 含む）、DeepMath-103K はデータカード上 MIT、OpenMathInstruct-2 は train_1M から利用でデータカード上 CC BY 4.0、MATH-500 は MATH と PRM800K のリポジトリが各 MIT、AIME 2022-2025（Ai2 編集版）は評価用でデータカードにライセンス記載なし (p.31, Table 3)。
- Fig. 4（p.7）・Fig. 7（p.25）・Fig. 8（p.26）・Fig. 9（p.27）・Fig. 10（p.30）の個々の棒・曲線の値: 図に数値ラベルがなく本文にも値が無いため確認できなかった。定性的な特徴のみ記載。
- Fig. 2（p.4）の各バーの値: 数値ラベルがなく、本文の「4 弱」「7 弱」のみ採用。
- 付録 A.2・C.2 の三角関数の例の式中の係数（1/3・3/5・4/5 など）: 例題の内容で、主要な結果ではない。要旨のみ収録。
- 付録 A.1・C.1 の分解／多様性プロンプトの全文: 規則の要旨を日本語で収録（逐語引用は避ける方針）。
- Table 1 の Base 行の括弧範囲: 収録済み。未収録の数値表はなし。

## What it changes in the wiki

- 推論データ合成の系譜に「rejected trace の局所的な書き換えによる難問マイニング」を追加する材料。STaR（rationalization）・RFT・ReST・rejection sampling との差分を、正解参照の使い方（全体再生成か局所代替か）で整理できる。
- RLVR（GRPO・DAPO 等）で難問が全 rollout 失敗して勾配が消える問題（序論が Yu et al. 2025b・Zheng et al. 2025 を参照）への、データ取得側の対処案として結び付けられる。論文は関連研究の節で、得られた accepted trace は標準的な教師あり・強化学習の目的関数の双方に供給できると述べるが (p.6)、実験は SFT のみで RL 上の検証は行っていない (p.9)。
- 不確実性指標（G-NLL）をデータ生成の「どこを変えるか」の選択に使う応用例。位置重み付けの有効性（ランダム比 約 40% 削減）が定量化されている。
- 評価の注意点の事例: 評価セットでのチェックポイント選択・近傍重複未検出・1 seed など、小さな差（OMI2 MATH-500 の +0.87 など）の解釈に注意が要る点を、論文自身が明示している。
- 更新候補の具体は writer-notes を参照。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/reinforcement-learning-verifiable-rewards]]（RLVR。難問で全 rollout 失敗する問題の背景）
- [[wiki/concepts/grpo]] / [[wiki/concepts/zero-variance-groups-in-grpo]]（難問で勾配が消える問題）
- [[wiki/concepts/supervised-fine-tuning]] / [[wiki/concepts/synthetic-dataset-generation]] / [[wiki/concepts/sft-data-selection]]（accepted trace を SFT データにする位置づけ）
- [[wiki/concepts/llm-reasoning-trace]] / [[wiki/concepts/chain-of-thought]] / [[wiki/concepts/process-reward-model]]（trace・ステップ単位の扱い、PRM を使わない点）
- [[wiki/concepts/uncertainty-quantification]]（G-NLL を選択規則に転用）
- [[wiki/concepts/kv-cache]]（保持接頭辞の KV 再利用によるコスト削減）
- [[wiki/concepts/llama-3]]（Llama-3.1-8B-Instruct を使用）
- [[wiki/sources/deepseek-r1-tech-report]]（検証可能報酬による推論学習の文脈）
- 関連トピック（wiki 内にページなし）: STaR・RFT・ReST（rejection sampling 系）、DAPO、tree search 系の trace 探索。

> Full text: [[raw/papers/Diverse_Alternative_Reasoning_Traces_for_Hard_Math_Problems]]
