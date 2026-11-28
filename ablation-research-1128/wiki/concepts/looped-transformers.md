---
type: concept
created: 2026-10-07
updated: 2026-11-28
sources: [wiki/sources/universal-transformers, wiki/sources/looped-transformers-are-better-at-learning-learning-algorithms, wiki/sources/looped-transformers-as-programmable-computers, wiki/sources/looped-transformers-for-length-generalization, wiki/sources/reasoning-with-latent-thoughts-on-the-power-of-looped-transformers, wiki/sources/relaxed-recursive-transformers-effective-parameter-sharing-with-layer-wise-lora, wiki/sources/scaling-up-test-time-compute-with-latent-reasoning-a-recurrent-depth-approach, wiki/sources/moeut-mixture-of-experts-universal-transformers, wiki/sources/mixture-of-recursions-learning-dynamic-recursive-depths-for-adaptive-token-level-computation, wiki/sources/scaling-latent-reasoning-via-looped-language-models, wiki/sources/less-is-more-recursive-reasoning-with-tiny-networks, wiki/sources/improving-test-time-scaling-with-adaptive-looped-transformers, wiki/sources/wavefront-decoding-parallelized-self-speculative-decoding-for-looped-language-models, wiki/sources/towards-looped-models-done-right-part-ii-rethinking-at-fixed-points, wiki/sources/alodlm-adaptively-looped-diffusion-language-models, wiki/sources/loopfold-parallelizing-recurrent-depth-in-looped-transformers, wiki/sources/stateloop-persistent-state-for-looped-transformers, wiki/sources/auto-research-arena-benchmarking-and-advancing-auto-research-in-language-modeling, wiki/sources/how-to-loop-your-transformer-loop-scaling-specialization-and-parallel-inference]
tags: [paper, looped-transformer, recursive-transformer, parameter-sharing, latent-reasoning, adaptive-computation]
confidence: medium
---

# ループ型・再帰型 Transformer（Looped / Recursive Transformers）

## Definition

同じ重みのブロック（1 層、または数層のまとまり）を、深さ方向に複数回繰り返し適用する Transformer の総称。層を積む代わりにループ回数で実効的な深さを稼ぐので、パラメータ数を増やさずに計算量を伸ばせる。ループ回数を固定するもの、入力や学習で変えるもの、推論時に任意に増やせるものがある。

用語は文献ごとに揺れる。looped（ループ）、recursive（再帰）、recurrent-depth（深さ方向の再帰）、universal（普遍）はほぼ同じ構造を指す。多くは「前処理層（prelude）→ 共有ブロックの反復 → 後処理層（coda）」の構成をとる。ブロックごとに別々の重みを持つ通常の Transformer と区別され、系列方向の再帰である [[wiki/concepts/recurrent-neural-network]] とも異なる（再帰は深さ方向に起こる）。実装の例は [[wiki/concepts/recurrent-depth-transformer]] を参照。

## Why it matters

- 重み共有によるパラメータ効率（小さなモデルで深い計算）。
- 反復回数を推論時に増やす test-time scaling を、出力トークン数を増やさずに潜在空間だけで行える可能性（潜在推論）。
- トークンごとに反復回数を変える [[wiki/concepts/adaptive-computation-time]] の自然な適用先。
- 一方で、反復ごとに計算と KV キャッシュが増えるため、訓練・デコード・プリフィルのコストが課題になる。

## Variants

論文ごとの位置づけ（数値・条件の詳細は各ソースページを参照）。

- **Universal Transformer**: 全位置に同じ重みを再帰的に適用し、位置ごとに ACT で停止を決める原型。[[wiki/sources/universal-transformers]]
- **Looped Transformers（in-context 学習・プログラム的計算）**: 1 層ブロックの反復で反復アルゴリズムを模す学習法を示し（[[wiki/sources/looped-transformers-are-better-at-learning-learning-algorithms]]）、重みを手で設計したループ Transformer が汎用計算機になりうることを構成的に示す理論論文（[[wiki/sources/looped-transformers-as-programmable-computers]]、実験なし）。
- **長さ汎化**: 課題に必要なステップ数だけループさせ、学習より長い入力への汎化を改善する。[[wiki/sources/looped-transformers-for-length-generalization]]
- **潜在思考としてのループ**: 推論課題では有効深さが重要でパラメータ数は必ずしも要らないと主張し、ループが推論に効く一方で perplexity は非ループに劣りうることも報告する。[[wiki/sources/reasoning-with-latent-thoughts-on-the-power-of-looped-transformers]]
- **既存モデルの再帰化**: 事前学習済み LLM を再帰構造へ変換し、層ごとの LoRA で重み共有を緩める。反復ごとに異なる深さのリクエストを連続処理する推論方式も提案する。[[wiki/sources/relaxed-recursive-transformers-effective-parameter-sharing-with-layer-wise-lora]]
- **推論時スケーリング（Recurrent-Depth, Huginn）**: 反復回数を学習時にサンプリングし、推論時に任意回数まで増やして推論系ベンチを伸ばす。[[wiki/sources/scaling-up-test-time-compute-with-latent-reasoning-a-recurrent-depth-approach]]
- **事前学習スケールのループ LM（Ouro / LoopLM）**: 共有重みスタックを事前学習段階から反復し、エントロピー正則化つきの目的関数で深さの割り当てを学習する。[[wiki/sources/scaling-latent-reasoning-via-looped-language-models]]
- **MoE との組み合わせ（MoEUT）**: 層共有でパラメータ数が減る問題を、MoE 化（FFN と注意）と層のグルーピングで補う。[[wiki/sources/moeut-mixture-of-experts-universal-transformers]]、[[wiki/concepts/mixture-of-experts]]
- **トークン適応の再帰深さ（MoR）**: 軽量ルーターでトークンごとの再帰回数を決め、再帰単位の KV キャッシュと併用する。[[wiki/sources/mixture-of-recursions-learning-dynamic-recursive-depths-for-adaptive-token-level-computation]]
- **小さな再帰ネットワーク（TRM）**: 階層型再帰モデル（HRM）を単一の 2 層ネットワークの再帰に簡素化し、パズル系課題で評価する。言語モデルではなく教師あり課題での報告。[[wiki/sources/less-is-more-recursive-reasoning-with-tiny-networks]]
- **適応ループの TTS 改善**: post-training でループ化した LLM の test-time scaling を、反復判定器を追加して改善する提案。[[wiki/sources/improving-test-time-scaling-with-adaptive-looped-transformers]]
- **デコード高速化**: 浅い深さでの draft と全深度での verify を 1 回の forward に融合する自己投機的デコード。[[wiki/sources/wavefront-decoding-parallelized-self-speculative-decoding-for-looped-language-models]]
- **不動点の観点（Part II）**: 再帰状態が不動点に近いほど終点が軌道の代役を務められるとして、切り詰め逆伝播・終端 KV 共有・蒸留プリフィル・RL の状態再利用を整理し、学習済み深さ事前分布と直交入力注入で不動点を整形する提案。最大 1.6B・1 シードの検証。[[wiki/sources/towards-looped-models-done-right-part-ii-rethinking-at-fixed-points]]
- **拡散 LM への適用（ALoDLM）**: 1 ノイズ除去ステップ内でトークンごとに再帰深さを変え、確定トークンは離散文脈に戻し、未確定トークンは潜在状態を保持して精緻化する。[[wiki/sources/alodlm-adaptively-looped-diffusion-language-models]]、[[wiki/concepts/diffusion-language-model]]
- **ループの並列化による遅延対策（LoopFold）**: 同一トークン接頭辞に対する複数の再帰深度を 1 バッチにまとめて並列評価する。軽量な predictor（線形写像）が後段ループの入力を先に推定し、corrector が前段の新しい結果で後段の出力を補正し、全体は次トークン予測の損失のみで同時学習する。トークン位置をずらして並走させる PLT とは別系統で、再帰深度と逐次デコード深度を一致させなくてよいという見方に立つ。1.4B・Pile 30B トークンで、同じ逐次段数のバニラ Looped と遅延がほぼ同じ条件（74.41 対 73.11 ms、98.66 対 98.40 ms、121.68 対 122.88 ms）で Avg-8 は 53.41 / 55.23 / 56.38（D=5/7/9）対 51.98 / 53.31 / 53.69。D=9 では 9 ループのバニラに対しデコード遅延 46% 減・Avg-8 が 2.20 ポイント高いと報告する。ただしこの 46% の分母（9 ループのバニラの遅延）は論文の表に数値がなく、Table 3 の値からの逆算（約 225 ms）はソースページ作成者の推定である。代償として総バックボーン計算と KV キャッシュが増える。[[wiki/sources/loopfold-parallelizing-recurrent-depth-in-looped-transformers]]
- **永続状態の追加（StateLoop）**: バックボーンの直接の隠れ状態経路は残したまま、トークンごとに 1 本の別系統の状態を持たせ、学習済みゲート（選択的 SSM 型の更新）で保持と書き込みを制御し、射影して次反復と最終予測に足す。Parcae・Hyperloop など再帰ストリーム自体を改変する系とは対照的な設計点である。1.4B・K=4 で Pile PPL 7.79 → 7.61、zero-shot Avg-8 53.31 → 54.28（追加パラメータ +1.18%）、デコード遅延の増加は 1.42%（5 反復目を足すと 25.00%）。410M で K=3〜7 とループを深くすると PPL 差が約 0.14 から 0.30 へ広がる。[[wiki/sources/stateloop-persistent-state-for-looped-transformers]]
- **自律研究が見つけた効率目標としてのループ（Auto-Research Arena）**: 言語モデル事前学習の自律研究ベンチマークで、パラメータ効率の目標のもと、LLM ベースの探索がまず再帰的な重み共有（実質ループ Transformer）を見つけ、さらに深さごとにアテンションと MLP の残差ゲインを別々に学習する形に至った。論文はこれを、ループ回数で残差更新をスケールする最近の研究と対応づけるが、厳密な再発見とは言っていない。参照 50.33M を 13.20M へ縮めた最良プログラムなどは探索中の複数変更の合成で、ループ化単体の寄与は分離されていない。ループ型を主題にした論文ではなく、ループが効率目標で自然に現れたという位置づけの傍証である。[[wiki/sources/auto-research-arena-benchmarking-and-advancing-auto-research-in-language-modeling]]

## Critiques

- **評価の指標差**: 同じ有効深さで非ループに並ぶ場合でも、perplexity では劣る、知識系ベンチマークでは劣る、といった結果の割れ方が報告されている（上記の潜在思考・LoopLM のソース）。「ループは何に効くか」は課題依存と読むのが安全。
- **推論時スケーリングの限界**: 反復を増やしても改善しないトークンが多いとする分析がある（[[wiki/sources/improving-test-time-scaling-with-adaptive-looped-transformers]]）。
- **KV 共有の可否をめぐる記述の食い違い（contested）**: Part II は Ouro が終端 KV 共有で崩れると述べるが、既存の [[wiki/sources/scaling-latent-reasoning-via-looped-language-models]] は最終ステップのみの KV 共有をほぼ無損失と記録しており、両者は矛盾する。条件の違いは未確認。
- **規模と再現性**: 検証が小〜中規模（Part II は最大 1.6B・1 シード）や proof-of-concept にとどまる例が多い。ALoDLM は TTFT の悪化と入力依存の速度を限界として挙げる。
- **コストの所在**: ループ数を増やすほど訓練・デコード・プリフィルのコストが増える。適応停止はバッチ推論で理論上の FLOPs 削減が実測に出にくい課題がある（[[wiki/concepts/adaptive-computation-time]]）。
- **LoopFold の限界と読み方**: 逐次深度を減らす代わりに総バックボーン FLOPs と KV キャッシュが増える（KV 共有で 7× から 5× に減らすと PPL・遅延がわずかに悪化）。学習計算量 1.20 ZFLOPs ではバニラ Looped が上回り（Avg-8 53.69 対 53.24）、D=5 の同一遅延比較でもバニラ 5 ループ相当にはわずかに届かない場面がある。PLT・Hidden Decoding のほうが遅延は小さい。実験は 1.4B / 410M・最大 30B トークンのみで、複数シードの分散は確認できなかった。[[wiki/sources/loopfold-parallelizing-recurrent-depth-in-looped-transformers]]
- **StateLoop の限界と読み方**: 効果の切り分けとして、状態を毎反復リセットしても PPL は 9.34 → 9.25 と改善し（追加ブランチ自体の効果）、反復をまたぐ持続でさらに 9.04 まで下がる（持続性の効果。いずれも 410M・K=7、差分はソースページの再計算値）。一方、状態を次入力に直接置き換える State-only 版は 9.44 でバニラより悪い。1.4B の個別指標では MeSH・Hyperloop が上回る列もあり、five-shot Avg-8 では MeSH 56.50・Hyperloop 56.39 が StateLoop 本体の 56.60 に近い。主比較は単一の学習設定で複数シードの記載はなく、1 ラン相当と推測される。[[wiki/sources/stateloop-persistent-state-for-looped-transformers]]
- **自律研究による発見の証拠力**: Arena の再発見は 1 回ずつの探索結果で、対照的な再スタートや複数シードの記載を確認できなかった。ループ Transformer への到達は「効率目標で選ばれやすい」ことの傍証にとどまり、品質面の優位は示さない（Arena の評価は品質閾値 BPB < 1.05 を満たす範囲での資源削減）。[[wiki/sources/auto-research-arena-benchmarking-and-advancing-auto-research-in-language-modeling]]

## 2026-11-01 追記: Full-Stack / Middle-Stack の使い分けとループ固有 LoRA、並列ループ
- [[wiki/sources/how-to-loop-your-transformer-loop-scaling-specialization-and-parallel-inference]]（FAIR at Meta）: 最大 1B パラメータ・約 155B トークン・最大 32 ループの dense decoder-only をスクラッチ学習し、3 軸で統一条件の比較を行った。パラメータ数固定ならフルスタックのループが最良、学習 FLOPs が制約ならミドルスタックが良く、ループ数を増やすと利得は飽和・反転・不安定化する（p.2）。
- ループごとの低ランクアダプタ（Loop LoRA / Loop Matrix / Loop Softmax）は L=2 では微小な効果だが L=4・8 で明確になり、300M で非埋め込みパラメータの増加は 1.1〜4.3% にとどまる（深さ 2 倍は 51.4% 増、p.6）。
- Parallel Loop Transformer（PLT）は元の定式化ではループの品質利得を保てないが、現在トークンの埋め込みを保持し、それと前トークンの隠れ状態を別々に RMSNorm してから合成すると品質が戻る（p.1）。
- 既存の「2 ループ最適」とする報告との相違は直接比較ではない。数値は図中心で、wiki では傾向として扱う。

## 2026-11-28 追記: Mixture-of-Loops Transformer（MoLT）

ループ間で受け渡すものを残差ではなく KV メモリにし、各層が現ループ・前ループ・異なる深さの KV を 1 つの softmax で読む（MoLA）。埋め込みから再出発して前ループの KV を厳密に過去の位置からだけ読む MoLT-KV は、1 トークン 1 トラバースの復号を可能にし、S サイズ・4,096 トークンで固定 2 ループ 1,980.1 ms を 989.5〜1,006.6 ms に下げる。メモリ構築と予測を分ける U-MoLT は 700M 密で 1.7 倍のトークン効率（学習 FLOPs は 2.01 倍で等計算比較ではない）。ablation は S サイズ・3B トークン・単一シードで差は小さい。詳細は [[wiki/sources/mixture-of-loops-transformer]]。Primula 設計の先行研究としては [[wiki/clips/primula-2b-pretraining-design]] §2.4 を参照。

## 2026-11-28 追記: LoopTitan（再訪単独の利得はノイズ内）

[[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]] は、Looped MoE（SMELT recipe）の利得を予算一致の非再訪対照（保存パラメータ・FLOPs・KV を一致）で分解した。保存 1.3B・5B トークンで、looped の利得（AdamW −6.3、Muon −3.2 mBPB）は再訪なしの対照がすべて保ち、再訪単独は +0.7/+0.6 でノイズ内（p.2 ほか）。主因は形状変更（深く細く細粒度）と AdamW 限定の residual scaling。結論は MoE・固定 visit・スクラッチ・2 スケール・test loss に限られ、dense には直接及ばない（推測を含む）。

## 2026-11-28 追記: Loop4D（拡散 Transformer への中間層ループ）
- [[wiki/sources/loop4d-embodied-world-modeling-with-4d-vaes-and-looped-diffusion-transformers]] は、ロボット世界モデルの Dual-Stream DiT で中間層を共有重みのまま R=2 でループさせる。5B では gFVD が 618.032 から 511.161 に下がる（約 17.3% 低減）が、1.3B ではループで δ1 が低下した。ロボット領域の非劣化制約と適応ゲートを併用する。

## Connections

- [[wiki/concepts/recurrent-depth-transformer]] — 実装の 1 例（OpenMythos）と深さ方向の再帰の整理
- [[wiki/concepts/adaptive-computation-time]] — トークン適応の停止・退出深さ
- [[wiki/concepts/mixture-of-experts]] — 層共有と MoE の組み合わせ（MoEUT）
- [[wiki/concepts/diffusion-language-model]] — ALoDLM による適用
- [[wiki/concepts/kv-cache]] — 反復ごとの KV 保持と共有の設計
- [[wiki/concepts/transformer]] — 基礎アーキテクチャ
- [[wiki/sources/llm-radar-digest-2026-10-05-looped-transformers]] — 2026-10 のループ型の動向ダイジェスト
- [[wiki/sources/slpo-scaling-latent-reasoning-via-a-surrogate-policy]] — 潜在推論の強化学習（関連）
- [[wiki/sources/loopfold-parallelizing-recurrent-depth-in-looped-transformers]] — ループの並列評価による遅延削減（predictor / corrector）
- [[wiki/sources/stateloop-persistent-state-for-looped-transformers]] — トークンごとの永続状態の追加
- [[wiki/sources/auto-research-arena-benchmarking-and-advancing-auto-research-in-language-modeling]] — 自律研究でループ Transformer が効率目標の解として現れた例
- [[wiki/sources/how-to-loop-your-transformer-loop-scaling-specialization-and-parallel-inference]] — ループの位置・特殊化・並列推論の統一比較
- [[wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]] — 等予算の Looped MoE。ループ内のゲート融合と Prelude→Coda 残差、R=2・Core 深さ比 25〜35%、浮いたパラメータを expert 増設へ回す設計。1T トークンで MLA 69B +1.16 pp・KDA 51B +2.29 pp（4 ベンチ平均）。2026-11-28 追記
- [[wiki/sources/flyingstart-learned-cross-token-warm-starts-for-fixed-point-decoding-in-recurrent-depth-language-models]] — 復号時の反復の開始点を前トークンの終了状態から線形写像で与えるウォームスタート。同精度の層数 14〜19% 減（Huginn-0125）。縮小率で節約ループ数を予測（2026-11-28 追記）
