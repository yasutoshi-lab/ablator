---
type: clip
created: 2026-11-26
updated: 2026-11-28
sources: [wiki/concepts/looped-transformers, wiki/concepts/recurrent-depth-transformer, wiki/concepts/fp8-training, wiki/sources/hyperloop-transformers, wiki/sources/parcae-scaling-laws-for-stable-looped-language-models, wiki/sources/simply-stabilizing-the-loop-via-fully-looped-transformer, wiki/sources/looping-deeper-without-growing-the-kv-cache-recurrent-depth-for-causal-encoder-decoders, wiki/sources/parallel-loop-transformer-for-efficient-test-time-computation-scaling, wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability, wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression, wiki/sources/glm-4-5-arc-tech-report, wiki/sources/scaling-latent-reasoning-via-looped-language-models, wiki/sources/scaling-up-test-time-compute-with-latent-reasoning-a-recurrent-depth-approach, wiki/sources/towards-looped-models-done-right-part-ii-rethinking-at-fixed-points, wiki/sources/benice-closing-looping-s-inference-memory-gap-via-kv-sharing, wiki/sources/how-to-loop-your-transformer-loop-scaling-specialization-and-parallel-inference, wiki/sources/nanbeige4-2-3b-unlocking-agentic-capabilities-in-a-compact-mode, wiki/sources/deepseek-v3-tech-report, wiki/sources/olmo-2-furious-tech-report, wiki/sources/mixture-of-loops-transformer, wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts, wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]
tags: [primula, llm, pretraining, mid-training, sft, looped-transformer, recurrent-depth, distyly, fp8, design, plan, ws3-arc, japanese]
confidence: low
---

# Primula-2B 学習設計書（Distyly 構成の Looped Transformer・事前学習〜SFT）

> **状態**: 設計案 v2.1（2026-11-27。v2 に Codex レビュー 17 件を反映）。v1（2026-11-26 起票。Umbel Residual・Calyx Stream・LoRA 型の Heterostyly）は、先行研究（Hyperloop・Parcae）との重なりが大きいため、Curator の判断で **Distyly（二型花）構成**に作り直した。合意済みの事項: 規模 2B・事前学習 42B（事前学習だけで Chinchilla の 20 倍以上）・Mid-Training の追加・Mid では effort ラベルを外す・Q4 の対照は 2B の減衰に縮小・v2 の方向。独自要素はすべて未検証で、段階1 の代理モデル実験で採否を決める。
>
> **用途**: 研究目的（Ranunculus・Freesia と同じ位置づけ）。既存のモデルとの性能競争は前提にせず、**Freesia と同じく固有のアーキテクチャと独自性の主張を持つこと**を優先する（Curator の方針）。

## Context

### 目的

Ranunculus（テキスト生成・1B dense）、Freesia（埋め込み・300M）に続く自作モデル。Looped Transformer（同じ重みの層スタックを深さ方向に繰り返し適用する構造。[[wiki/concepts/looped-transformers]]）を事前学習の段階から採用し、2B の dense モデルを ws3-arc で学習する。骨格・attention の配線・読み出しに Primula 固有の要素を持たせ、安定化の部品は中華系の最新オープンウェイトモデル（Qwen3.8・DeepSeek-V4.1・GLM 系）から一次情報で裏づけのあるものを借りる。

### 研究上の問い

1. **Q1（Distylous Loop）**: 重みを共有したループで、偶奇ごとに attention の届く範囲を切り替える（pin は全文脈、thrum は局所の窓）と、同じ計算量で全ループを全文脈にした場合と比べて品質がどう変わるか。型ごとの小さなパラメータだけを持たせた対照で、範囲の切り替えそのものの効果を切り分ける
2. **Q2（Pollination Attention）**: 各ループの Query が自分のループではなく直前の別の型のループの KV を読む配線は、自分の KV を読む通常の配線と比べて、品質・ループ間の収束・推論時の KV 共有の劣化をどう変えるか
3. **Q3（Corolla Readout）**: 最後の pin と最後の thrum の状態を並べて読み出す（周期 2 の軌道を表現として使う）と、最後の状態だけ・2 つの状態の平均を読む場合と比べて何が変わるか。状態が 1 点に収束するのか、2 点の周期軌道に収束するのかも測る
4. **Q4（Mid-Training）**: Mid-Training に思考付きの蒸留データを入れたモデルは、入れずに 2B トークンの減衰だけをかけたモデルと比べて、SFT での reasoning_effort の切り替えをどれだけ学びやすいか。蒸留データの有無だけでなく減衰のトークン数（6B 対 2B）も違うので、結論は「工程どうしの比較」に限る

### 背景となる知見（取り込み済みの一次情報。条件付き）

| 知見 | 条件 | 出典 |
|---|---|---|
| ループは知識の容量（約 2 bits/パラメータ）を増やさず、知識の操作を改善する。RL で SFT を超える改善は得られなかった | Ouro。7.7T トークン | [[wiki/sources/scaling-latent-reasoning-via-looped-language-models]] |
| 学習 FLOPs が制約のときは中間部だけのループが有利 | Meta。最大 1B・約 155B トークン | [[wiki/sources/how-to-loop-your-transformer-loop-scaling-specialization-and-parallel-inference]] |
| 入力を毎反復で注入し、初期状態をランダムにすると再帰が安定する。反復回数は学習時にサンプリングし、逆伝播は切り詰める | Huginn。3.5B・約 800B トークン | [[wiki/sources/scaling-up-test-time-compute-with-latent-reasoning-a-recurrent-depth-approach]] |
| 深さを固定して学習すると終端 KV 共有の劣化が大きく、確率的な深さで学習するとほぼ無損失 | Part II は最大 1.6B・1 シード | [[wiki/sources/towards-looped-models-done-right-part-ii-rethinking-at-fixed-points]]、[[wiki/sources/benice-closing-looping-s-inference-memory-gap-via-kv-sharing]] |
| 注入を負の対角＋離散化で縮小的にすると安定する。Prelude 出力の正規化で発散を解消。深さはシーケンスごとにサンプリングし、逆伝播の切り詰めは総ループ数を引いてから分ける | Parcae。最大 1.3B | [[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]] |
| hyper-connection はループ境界にだけ置くほうが良く、混合行列は対角が良い | Hyperloop。最大 2B 級・100B トークン | [[wiki/sources/hyperloop-transformers]] |
| ストリーム間の混合（H_res）はほぼ無意味。GatedNorm で損失スパイクが 1 万 step あたり 32.0 → 3.2 回に減る（AdamW・学習率 3 倍）。sigmoid のゲートが tanh・SiLU より良い。NoPE は事前学習中は差がなく、後段で無限生成率が上がる | Qwen3.8-Next の設計論文。25B-A3B MoE ほか | [[wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability]] |
| 下半分の層の隠れ状態から上半分の KV を層ごとの射影で直接作る（Causal Encoder-Decoder）。SWA の窓は 128 で、実効的な受容野は理論値より小さい | DeepSeek-V4.1-Flash（552B） | [[wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression]] |
| 幅より深さを取ると推論の性能が上がった。WSD は SimpleQA・MMLU で汎化が足りなくなるとして cosine を採った | GLM-4.5 | [[wiki/sources/glm-4-5-arc-tech-report]] |
| ループは encoder 側（global KV を作る側）に置くべきで、decoder 側のループは encoder 側の利得の 16〜40% にとどまる。確率的深度（Poisson 平均 8・逆伝播は最後の 4 ラウンド）でだけ不動点ができ、最終ラウンドの KV を全ラウンドで共有しても BPB の差は 0.0002 以内。固定深度では周期 4 の循環になり、共有で +0.0317 BPB 崩れる。KV は last-round の Looped Dense の 1/6 | Looped CED。150M〜29.6B、V4.1-Flash を 8 ラウンドでループ（重みはループ未学習） | [[wiki/sources/looping-deeper-without-growing-the-kv-cache-recurrent-depth-for-causal-encoder-decoders]] |
| 1 回目のループだけが KV を書き、2 回目以降の全ループが読む（Query は各ループのもの）。後続ループの自前の K/V は窓 64 の SWA にだけ使い、head ごとの sigmoid ゲートで共有 KV の出力と混ぜる。共有だけだと平均が 39.6 → 36.2 に落ち、窓 attention を足すと 39.7 に戻る。入力を 1 位置ずらしてループ間の依存を消し、遅延を素の 1 ループ並みに抑える | PLT。社内 680M/13B MoE ほか | [[wiki/sources/parallel-loop-transformer-for-efficient-test-time-computation-scaling]] |

### 過去の判断記録との整合

- [[raw/dialogues/2026-09-29-camellia-3b-over-mfu-gate]]: Camellia では「SFT/RL の土台なのでパラメータは大きいほうがよい」として 2B fallback を棄却した。今回は Curator が 2B を選んだ（研究目的・計算予算を優先）
- [[raw/dialogues/2026-08-03-scaled-down-own-model-over-external-repro]]: 学習目的の実験は自作モデルの縮小版で行う → 段階1 の 300M 代理モデルと整合
- Camellia の教訓: MoE と KDA の独自カーネルで MFU が 8.8〜9.1% まで落ちた（[[wiki/clips/camellia-3b-a0.76b-pretraining-design]]）。Primula は重い計算をすべて FlashAttention と dense の行列積に寄せる
- Ranunculus の教訓: 重みを丸ごと bf16 で学習すると、RMSNorm の重みが 40,500 step の間まったく更新されなかった（§5）
- Freesia の前例: コンセプトから導いた独自要素（Bloom Attention・Janus 事前学習・Petal Pooling）を、段階的なアブレーションで一つずつ確かめた（[[wiki/clips/freesia-300m-pretraining-design]]）。Primula も同じ進め方を取る

## Findings（設計本体）

### 1. 全体像

| 段階 | 内容 | 場所 | 所要（推測） |
|---|---|---|---|
| 0 | tokenizer 学習・データ準備・実装・単体テスト | このホスト／ws1・ws2 | 約 2 週間 |
| 1 | 300M 代理モデルでのアブレーション（9 アーム＋追加シード。初回 18B・追加シード込みで約 38B トークン） | ws1-arc・ws2-arc | 約 2〜4 週間（ws1＋ws2 合算で約 15k tok/s を仮定。段階0 で実測して見積もり直す） |
| 2 | ws3 での smoke（速度・メモリ・resume・勾配の照合） | ws3-arc | 約 2 日 |
| 3 | **事前学習 42.0B トークン**（序盤で FP8 の分岐比較を含む） | ws3-arc | **58〜82 日** |
| 4 | **Mid-Training 6B トークン** | ws3-arc | 13〜15 日 |
| 4' | Q4 の対照（pre-train の文書だけで 2B の減衰） | ws3-arc | 4〜5 日 |
| 5 | SFT（2 系統） | ws3-arc | 5〜6 日 |
| 6 | DPO / RL | 未定（データは別途作成を検討中） | — |

ws3 を専有する期間は段階2〜5 で **約 82〜110 日**（推測。表の単純合計）。事前学習の幅は activation checkpointing の要否で決まる（§3.1）。この幅とは別に、FP8 の分岐比較（約 0.7 日）、warmup 中の全ループ逆伝播（約 0.3〜0.4 日）、評価と checkpoint の保存（段階2 で実測して加える）がかかる。

### 2. アーキテクチャ

#### 2.0 コンセプト: Distyly（二型花）

サクラソウの花には、雌しべが長く雄しべが低い **pin** と、雌しべが短く雄しべが高い **thrum** の 2 つの型がある（異花柱性）。自分の花粉では実を結ばず（自家不和合）、**もう一方の型の花粉でだけ受粉する**（相互受粉）。Primula はこの性質を設計の芯にする。重みを共有したループを pin と thrum で交互に回し、**各ループは、もう一方の型のループが残した情報だけを読む**。

| 知見（一次情報） | そこから導いた設計 |
|---|---|
| 中間部だけをループさせるのが学習 FLOPs の制約下で有利（Meta）。幅より深さを取ると推論が伸びる（GLM-4.5） | **Rosette → Scape → Corolla の 3 部骨格**。深さはループで稼ぐ |
| 全文脈と局所窓の組み合わせは、PLT が同じループの中、RLT（Recurrent Looped Transformer）が同じブロックの中で行う。Gemma・Dory は層ごとに切り替える。LT2 はループ単位で単調に狭める・広げるスケジュールを試し、効果がなかった。SWA の実効的な受容野は小さい（DeepSeek-V4.1） | **① Distylous Loop**: 重みを共有したまま、型によって attention の届く範囲を切り替える（pin は全文脈、thrum は窓 128） |
| 別の部位の隠れ状態から層ごとの射影で KV を作れる（DeepSeek-V4.1 の CED）。PLT は後続のループが 1 回目のループの KV を共有する | **② Pollination Attention**: 各ループの Query は、直前の別の型のループの KV を読み、自分の KV を読まない（自家不和合） |
| 状態は不動点に収束するとは限らず、周期的に振動した例がある（失敗例として報告） | **③ Corolla Readout**: 最後の pin と最後の thrum の状態を並べて読み出し、周期 2 の軌道を表現として使う |
| 縮小的な入力注入と Prelude 出力の正規化で安定する（Parcae）。GatedNorm・sigmoid ゲート・SwiGLU の上限が安定化に効く（Qwen3.8・DeepSeek-V4.1） | 安定化の部品として借りる（独自性は主張しない） |

> ①〜③は、上の知見から導いた **Primula 独自の設計**（Maintainer の提案）である。§2.4 で比較した先行構成（PLT・Looped CED・DeepSeek-V4.1 の CED・Hyperloop・Parcae・Fully Looped Transformer・Gemma 系に加え、層をまたぐ KV 共有の系統と、ループ単位で範囲を変える LT2 など 14 本）の範囲では、全文脈と窓を偶奇で交互に切り替える構成・すべてのループが自分の KV を読まず直前の別の型のループの KV を読む配線・型の順序を固定した 2 状態の読み出しを組み合わせて検証した例は確認できなかった。ただし「ループごとに範囲を変える」こと一般は LT2 が、「前の反復の KV を読む」こと一般は KV Replay などが先に試しているので、これらは主張しない（§2.4 の結論）。名前も 2026-11-27 の Web 検索と wiki 内の検索では見つからなかった（いずれも網羅的な調査ではない）。段階1 のアブレーション（§3.5）で一つずつ確かめる。左列の知見は、Context の背景表に書いた条件（モデル規模・トークン数・設定）での結果であり、Primula の規模で成り立つかは確かめていない。

#### 2.1 骨格

| 部位 | 名前の由来 | 構成 |
|---|---|---|
| Prelude 6 層 | **Rosette**（根生葉） | 通常の Transformer 層（ストリーム 1 本・pre-norm）。出力 e を RMSNorm で正規化する（Parcae の Prelude Norm）。1 回目の pin が読む KV（「最初の花粉」）を、Core 各層の K/V 射影を e に当てて作る（追加パラメータなし） |
| Core 24 層 × R | **Scape**（花茎） | 奇数回目を pin、偶数回目を thrum として交互に回す。R ∈ {2, 3, 4} |
| Coda 6 層 | **Corolla**（花冠） | Corolla Readout の出力を受け取る通常の Transformer 層。出力ヘッドは入力埋め込みと共有 |

| 項目 | 値 | 由来 |
|---|---|---|
| 語彙 | 131,072（128K・新規学習の BPE＋byte-fallback）。入出力埋め込みを共有 | §4.1 |
| hidden | 2,048 | — |
| attention | GQA（Q 16 / KV 4・head_dim 128）、QK-Norm、**head ごとの sigmoid 出力ゲート**（ゲートの値は正規化済みの入力からの線形写像 2,048→16 で作る） | Qwen3.8（`attn_output_gate: true`・Flash-Next は `output_gate_type: "sigmoid"`）。要素単位のゲートは 36 層で約 151M のパラメータになるため head 単位にした（Primula の改変） |
| 位置符号化 | **partial RoPE 0.25**（head_dim 128 のうち 32 次元）・θ 1×10⁷ | Qwen3.8 系 3 モデルの config。NoPE は採らない（Qwen3.8 の論文が後段の無限生成を報告） |
| FFN | SwiGLU・中間 6,144・**活性化の上限 10** | DeepSeek-V4.1・GLM-5.3-Flash の `swiglu_limit` 10 |
| 正規化 | **ゼロ中心 RMSNorm**（重みを 1+w で持ち w を 0 で初期化）。Core のサブ層の pre-norm には **GatedNorm**（RMSNorm の後に、ボトルネック 256＝hidden/8 の低ランクの要素ごとの sigmoid ゲート） | Qwen3.8 の設計論文（ゼロ中心 RMSNorm は Qwen3-Next 由来、GatedNorm のボトルネックは d/8） |
| 入力注入（Core の各ループの開始時） | h ← Ā⊙h + B̄⊙e。A = −exp(log_A)（対角）、**Δ = softplus(δ)（常に正）**、Ā = exp(Δ⊙A)（常に 0〜1）、B̄ = Δ⊙B（B も対角） | Parcae（B は Parcae では制約なし。Primula はパラメータを抑えるため対角。Δ の正値化は Primula で明記） |
| 初期状態 h_0 | 要素ごとに標準正規分布の乱数（e は RMSNorm 済みで要素の RMS が 1 なので、同じスケール）。乱数は「グローバルシード・step・rank・micro-step・文書内の位置」から決め、一括実行・逐次実行・checkpoint からの再開で同じ位置に同じ値が出るようにする。推論では固定シード | Huginn・Parcae（初期状態を乱数にする） |
| ループ回数 R（学習） | **シーケンスごとに独立に**サンプリング。P(R=2,3,4) = 0.60 / 0.25 / 0.15（平均 2.55）。Corolla が pin と thrum の両方を要するので R≥2 | Parcae（シーケンス単位が安定） |
| ループ回数 R（推論） | 既定 2。外挿の評価で 2〜8 | — |
| 逆伝播 | 総ループ数 R を先に引き、最後の 2 ループ（pin と thrum 1 回ずつ）だけに逆伝播する（TBPTT）。最初の 2,000 step は全ループに逆伝播して温める。**窓の境界の定義**は下の「TBPTT の境界」 | Parcae（総ループ数を先に引く）、Part II（初期化直後からの切り詰めは不安定） |

**初期化（Codex v2 #5 への対応。値は代理実験で確かめる初期値）**

| 対象 | 初期化 | ねらい |
|---|---|---|
| 入力注入 | log_A = 0（A = −1）、δ は Δ ≈ 0.69 になる値、B = 1。初期は Ā ≈ 0.5・B̄ ≈ 0.69 | 前の状態を半分残し、e を毎回入れる |
| GatedNorm | ゲート = σ(W_up · SiLU(W_down · n) + b)。**W_down は乱数（標準偏差 0.02）、W_up は 0、b は +4**（初期のゲートは約 0.98） | W_up に勾配が届くよう片方だけ 0 にする。開き具合をバイアスで決め、学習開始時は通常の RMSNorm とほぼ同じにする |
| head の出力ゲート | 線形写像は乱数、バイアス 0（初期のゲートは平均約 0.5。Qwen 系のゲート付き attention と同じ） | ゲートが 2 段で重なって出力が 1/4 になるのを避けるため、GatedNorm 側を開いた状態から始める |
| 型ごとのパラメータ | pin・thrum とも、norm の w = 0（倍率 1）、ゲートのバイアス 0。学習開始時は 2 つの型が同じ関数 | 型の違いは学習で生まれるようにする |
| Corolla Readout | §2.3 ③（W_m = I・W_d = 0） | 初期出力を対照のアームとそろえる |

最初の数 step と、全ループ逆伝播から TBPTT へ切り替える前後（step 2,000）で、注入の前後の状態ノルム、各サブ層の出力と残差のノルムの比、型ごとの勾配ノルムを記録する。Ā が縮小的でも、残差付きの Scape と前のループの KV を含めた全体が安定するとは言えないので、この記録で確かめる。

**1 サブ層の演算順と dtype（Codex v2 #9 への対応）**

```
# attention サブ層（ループ r・Scape 層 l・型 τ ∈ {pin, thrum}）
n   = RMSNorm(h; ε=1e-6, 倍率 1+w_τ)  ⊙  σ(W_up·SiLU(W_down·RMSNorm(h)) + b)    # GatedNorm（型 τ）
q   = W_q n                         ;  k, v = 直前のループ（型 τ'）が作って渡した K/V（§2.3 ②）
q,k = RMSNorm_head(q), RMSNorm_head(k)     # QK-Norm: head_dim 軸・ε 1e-6・学習可能な倍率
q,k = RoPE(q, k)（先頭 32 次元のみ）       # 回転は QK-Norm の後。キャッシュには回転済みの k を 1 回だけ格納する
o_j = Attention_j(q, k, v)  ⊙  σ(g_j·n + b_{τ,j})    # head j ごとのゲートを、W_o の前の head 出力にかける
h   = h + W_o [o_1; …; o_16]              # 加算は fp32

# FFN サブ層
n'  = GatedNorm_τ(h)
g, u = W_gate n', W_up n'
y   = W_down( SiLU(min(g, 10)) ⊙ clip(u, −10, 10) )   # 上限 10
h   = h + y                                 # 加算は fp32
```

- K/V を作るときは、作る側のループ（型 τ'）の GatedNorm を通した n から W_k・W_v で射影し、QK-Norm と RoPE をかけたうえで次のループに渡す
- SwiGLU の上限のかけ方（gate 側は上だけ、up 側は両側。活性化は素の SiLU）は、DeepSeek-V4.1・GLM-5.3-Flash の実装と同じであることを 2026-11-27 に確認した:
  - DeepSeek-V4.1-Flash（-1017 も同じ）: 公式 HF リポジトリの `inference/model.py` の `Expert`。gate と up を fp32 にしてから `up` を ±`swiglu_limit`、`gate` を上側だけ `swiglu_limit` で clamp し、`silu(gate) * up`。ルーティングされる専門家と共有専門家の両方に使う。コメントに「clamp は学習時のもので、fp8/fp4 の活性化を範囲内に保つため」とある
  - GLM-5.3-Flash: 公式 HF リポジトリにも公式 GitHub（`zai-org/GLM-5`）にもモデルの実装がないため、モデルカードが案内する Transformers の `glm5_next` 実装で確かめた（ベンダー自身の実装ではない点に注意）。dense の MLP・ルーティングされる専門家・共有専門家・ビジョンの MLP のすべてで、同じ clamp（gate は上側だけ、up は両側）のあとに `silu(gate) * up`。`config.json` の `swiglu_limit` は 10.0
  - gpt-oss は clamp の位置は同じだが、活性化が `x·σ(1.702x)` で up 側に +1 を足し、上限は 7.0 なので、Primula の形とは違う
- Primula は DeepSeek-V4.1 と同じく、clamp の前に gate と up を fp32 にする（bf16 のままだと 10 付近の刻みは 0.0625 になる。Transformers の GLM-5.3-Flash 実装は入力の dtype のまま clamp している）
- **残差の流れ（h）は Scape の中では fp32 で持つ**（16K でも 1 状態あたり約 128MB）。サブ層の行列積の入力は bf16 に変換する。注入の差分が bf16 への変換で消えていないかを、§5.1 の監視で測る

**R のサンプリングと DDP（v1 の Codex H4 への対応を引き継ぐ）**

- per-device の micro-batch を **1 系列（4,096 トークン）**にし、勾配累積 128 回 × 2 GPU で 256 系列 / step とする。各系列が自分の R で回るので、バッチ内の最大 R に合わせて余分なループを回す無駄がない
- DDP の勾配同期は、累積の最後の micro-step だけで行う（それ以外は `no_sync`）。GPU 間の R の偏りは 128 回分で平均される
- R と初期状態の乱数は「グローバルシード・step・rank・micro-step 番号」（初期状態はさらに位置）から決め、checkpoint からの再開でも同じ系列を再現する
- **loss の正規化**: 各 rank は loss 対象トークンの loss の**和**を累積する。step の開始時に（データローダーがその step の micro-batch を先に読み込んで数える）、その step の全 rank・全 micro-step の loss 対象トークン数 N を all-reduce で求め、DDP が rank の勾配を平均することを打ち消すために、係数 W/N（W は rank 数 = 2）をかける。これで loss 対象数が micro-batch ごとに違っても global token mean になる
- 単体テスト: 2 GPU の勾配を単一プロセスでの参照勾配と照合する。loss 対象トークン数が rank・micro-step ごとに違うケースを含める

**TBPTT の境界（Codex v2 #3 への対応）**

- 窓の外から窓の中へ渡すものは、**ループ R−2 の最終状態 s_{R−2} と、ループ R−2 が射影済みの各層の K/V** の 2 つ。どちらも detach して渡す（K/V は「射影してから切る」。窓の中で、切った状態から K/V を射影し直すことはしない）。したがって R ≥ 3 では、W_k・W_v には窓の中のループ R−1 が作る K/V（ループ R が読む）を通してだけ勾配が届く
- R = 2 のときは窓の外のループがないので、ループ 1（pin）が読む Rosette の花粉の射影にも W_k・W_v の勾配が届き、花粉と e の注入を通して Rosette にも勾配が届く。R ≥ 3 でも e の注入は窓の中の各ループで勾配を保つ
- warmup（最初の 2,000 step）では detach せず、状態と K/V の両方の経路に勾配を流す
- 単体テスト: R = 2, 3, 4 のそれぞれで、この計算グラフの勾配を、手で組んだ参照実装と照合する

**packing と因果性**

- 1 系列に複数の文書を詰めるとき、全ループで文書の境界・位置 ID（文書ごとに 0 から）・窓の端点を同じにする。Pollination の K/V も同じ可変長マスクに従う
- 文書の最後のトークンから次の文書の最初のトークンを予測するラベルは、loss から除く
- 単体テスト: R と乱数を固定し、未来のトークンや別の文書を書き換えても、対象の位置の logits が変わらないことを確かめる

#### 2.2 パラメータの内訳（計算値）

| 部位 | パラメータ |
|---|---|
| 1 層（attention 10.5M＋FFN 37.7M＋norm） | 48.28M |
| 固有 36 層（Rosette 6・Scape 24・Corolla 6） | 1,738M |
| head の出力ゲートの射影（2,048 → 16 × 36 層） | 1.2M |
| 埋め込み（共有） | 268M |
| GatedNorm（Scape の 48 サブ層 × 2×2,048×256） | 50.3M |
| 型ごとのパラメータ（pin / thrum それぞれの norm の倍率と出力ゲートのバイアス） | 0.4M |
| Corolla Readout（4,096 → 2,048） | 8.4M |
| 入力注入（log_A・Δ・B、各 2,048） | 0.006M |
| **合計** | **約 2.067B** |

#### 2.3 Primula 独自の機構

**① Distylous Loop（二型花ループ）**

- Scape の重みは pin と thrum で共有する。違うのは attention の届く範囲と、型ごとの小さなパラメータだけ
  - **pin**（奇数回目）: 全文脈の causal attention
  - **thrum**（偶数回目）: 窓 128 の causal sliding-window attention（DeepSeek-V4.1 の SWA と同じ幅。代理実験で 1,024 と比べる）
  - 型ごとのパラメータ: 各サブ層の norm の倍率（ゼロ中心の w）と、出力ゲートのバイアス（16 個）。合計約 0.4M
- 窓 attention は FlashAttention が標準で対応するので、独自カーネルは要らない
- 16K の系列では、thrum のループの attention（QK と PV）の計算量が全文脈の causal attention の約 1/64 になる（全文脈は約 L²/2 対、窓は約 L·w 対）

**② Pollination Attention（受粉 attention）**

ループ r・Scape の層 l の attention を、次のように計算する。

```
Q   = W_q^l · GatedNorm(h_r^l)                  # 自分の状態から Query を作る
K,V = W_k^l, W_v^l · GatedNorm(h_{r-1}^l)       # 直前のループ（もう一方の型）の、同じ層の入力状態から K/V を作る
      （r = 1 の pin は、e から K/V を作る ＝ Rosette の花粉）
out = Attention(Q, K, V; 範囲は自分の型で決まる: pin は全文脈、thrum は窓 128)
```

- 自分のループの K/V は読まない（自家不和合）。位置 t 自身の K/V も、直前のループの状態から作ったものを使う
- **実装上の定義**: 各ループは、自分の型の GatedNorm（型ごとの倍率込み）で正規化した入力から、自分の Q と K/V を作る。Q は自分で使い、K/V は**次のループに渡す**（「花粉を作って相手に渡す」）。r=1 の pin が読む Rosette の K/V は、e を thrum の型の倍率で正規化してから、各層の K/V 射影に通して作る（「最初の花粉」）
- K/V の射影の重みは各層で 1 組（pin・thrum で共有）。直前のループの K/V は学習時に手元にあるので、全位置を並列に計算できる。最後のループが作る K/V は学習時には使われないので省き、代わりに Rosette の花粉を 1 回射影する。K/V の射影は合計 R 回（花粉 1 回＋ループ 1〜R−1）で、自分の KV を読む通常の attention と同じ回数になる（計算は花粉用に e へ GatedNorm をかける分だけ増える。パラメータは増えない）
- TBPTT の窓の外のループ（R≥3 のとき）が作った K/V は、射影してから detach して使う（§2.1 の「TBPTT の境界」）
- **キャッシュ上の指定**: K/V は「文書・位置・作ったループ・Scape の層」で一意に指定し、その層の入力状態から作る。現在の位置では直前のループの K/V を使い、終端の K/V はそのトークンの計算が終わってから、過去の位置用に登録する（§2.6）

**③ Corolla Readout（花冠読み出し）**

```
p, t = RMSNorm(s_pin), RMSNorm(s_thrum)
m = (p + t) / 2 ;  d = (p − t) / 2
c = W_m · m + W_d · d          # W_m, W_d: 2,048 → 2,048。W_m = I・W_d = 0 で初期化
```

- s_pin・s_thrum は、最後の pin のループと最後の thrum のループの、Scape の最終出力
- 和と差に分けて持つ（Codex v2 #4 への対応）。v2 当初の「[p; t] を 4,096 → 2,048 で射影し [I, 0] で初期化する」案は常に pin を選ぶので、R が偶数（全体の 75%）では最終状態（thrum）を読む対照と初期の読み取り位置がずれ、比較に交絡が入っていた。W_m = I・W_d = 0 なら学習開始時は 2 つの状態の平均を読み、対照（§3.5 の H）と初期出力が一致する。パラメータ数は 4,096 → 2,048 の 1 枚と同じ（8.4M）
- 主張は「周期 2 の軌道そのもの（差 d）を Coda への入力にする」こと。1 点に収束するなら d は 0 になり、平均だけを読むのと同じになる。どちらに当たるかは §6.2 で測り、評価時に d を 0 に置き換える介入で、差が NLL にどれだけ効いているかを測る

#### 2.4 先行研究との差分

| 先行研究 | わかったこと（一次情報） | Primula との違い |
|---|---|---|
| PLT（[[wiki/sources/parallel-loop-transformer-for-efficient-test-time-computation-scaling]]） | KV は 1 回目のループが書き、後続の全ループが読む一方向の共有。後続ループでは窓 64 の SWA を全文脈の attention と**同じループの中で並置**し、ゲートで混ぜる。ループ間の依存を 1 位置のずらしで消して並列化する | ① Primula は窓と全文脈を**ループの偶奇で切り替え**、同じループ内では併用しない。② Primula の各ループは**直前の別の型のループ**の KV を読み、読む相手がループごとに入れ替わる（PLT は常に 1 回目のループ）。PLT は並列化による遅延削減が目的で、Primula は配線そのものが研究対象 |
| Looped CED（[[wiki/sources/looping-deeper-without-growing-the-kv-cache-recurrent-depth-for-causal-encoder-decoders]]） | encoder 側をループし、過去トークンの最終ラウンドの KV を全ラウンドが読む規則に一本化する。層間でも KV を共有する。ラウンドごとに参照先を変える仕組みはない。不動点への収束を KV 共有の前提にしており、固定深度で生じる周期的な循環を失敗として扱う | 「ループしても KV が増えない」こと自体は Looped CED が先に実現しているので、Primula の主張には含めない。Primula は ② 読む相手を型ごとに入れ替える配線と、③ 周期 2 の軌道を表現として使う読み出しを主張する。**Looped CED の結果は、周期 2 を前提にした Primula の終端 KV 共有が崩れうることを示唆する**（§7） |
| DeepSeek-V4.1 の CED（[[wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression]]） | 上半分の層の KV を、下半分の最終層の隠れ状態から層ごとの射影で作る | Rosette の花粉（1 回目の pin の KV を e から作る）は、この発想を借りたもの。Primula は Core の既存の射影を使い、追加の射影を持たない |
| Hyperloop（[[wiki/sources/hyperloop-transformers]]） | ループ境界の hyper-connection・ループ固有のパラメータ・ループ数は 3 に固定 | Primula は型（偶奇）ごとのパラメータなので、任意の R で使うパラメータが決まる |
| Parcae（[[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]]） | 縮小的な入力注入・シーケンスごとの深さ・TBPTT の修正 | 土台として借りる（独自性は主張しない） |
| Fully Looped Transformer（[[wiki/sources/simply-stabilizing-the-loop-via-fully-looped-transformer]]） | 前ループの出力を全層の attention の Query にだけ入れる | Primula は逆に、前ループ（別の型）の状態を K/V にだけ使う。Query は自分の状態から作る |
| Gemma 系 | 層ごとに局所と全文脈を切り替える（重みは層ごとに別） | Primula は同じ重みのまま、ループの偶奇で切り替える |

**追加調査（2026-11-27。層をまたぐ KV 共有と、ループ単位での attention 範囲の切り替え）**

Pollination Attention はループを展開すると「24 層前の（重みが同じ）層の状態から作った KV を読む」形になるので、層をまたぐ KV 共有の系統とも比べた。各論文は arXiv の本文で確かめた（wiki に要約ページはない。†は Maintainer が本文の該当箇所を直接照合したもの、それ以外は調査エージェントが本文から抽出した内容）。

| 先行研究 | わかったこと（一次情報） | Primula との違い |
|---|---|---|
| **Architectures and KV Replay for Depth-Recurrent Language Models**（arXiv 2611.19446）† | 反復を writer（自分の K/V を作って保存し、自分で読む）と reader（Query だけ新しく作り、直近の writer の K/V を読む）に分け、stride s_c ごとに writer を置く。K/V は層ごとに管理し、この共有規則を学習の前向き計算にも入れる | **Pollination に最も近い**。s_c = 2 なら、reader の反復は「直前の反復の同じ層の K/V を読む」点で Primula と同じになる。違いは、writer が自分の K/V を読むこと（Primula では全ループが自分の K/V を読まない）、reader が K/V を作らないこと（Primula では全ループが作って次に渡す）、型ごとの範囲の違い（全文脈と窓）がないこと |
| **Loop-Count Schedules in Looped Transformers**（arXiv 2611.29704）† | Static KV: 1 回目のパスで射影した K/V を後のパスで使い回し、Query だけ更新する（MoR の 1 回目の共有と同じ向きと本文が明記） | 読む相手は常に 1 回目のパス。Primula は直前のループで、相手が毎回入れ替わる |
| **LSTM-Style Looped Transformers with Shared KV Caches**（arXiv 2610.33360）† | Core 全体で 1 つのキャッシュを使い、その中身は「最後の Core ブロックが最後の反復で作った K/V」（donor）。窓 2,048 と 1,024 の SWA を層ごとに置く | 読む相手は最後の反復で固定（Looped CED と同じ系統）。局所・全文脈は層ごとで、ループごとではない |
| **Layer-Condensed KV Cache（LCKV）**（arXiv 2405.10637）† | 全層の Query を最上層の K/V とだけ組む。並列に学習するため、各反復で「全層の Query」と「前の反復の最上層の K/V」を組む反復学習を使う（1 回目はゼロの K/V） | 「Query は今の反復、K/V は前の反復」の形は似るが、これは学習のための近似で、層ごとに重みが別のモデル。読むのは最上層の K/V で、同じ層ではない |
| Cross-Layer Attention（CLA。arXiv 2405.12981） | 一部の層だけが K/V を射影し、ほかの層は前の層の K/V を使い回す（CLA2 は隣接 2 層で共有） | ループも重み共有もない。層方向の容量削減が目的 |
| YOCO（arXiv 2405.05254） | 前半（self-decoder）の出力から K/V を 1 組だけ作り、後半の全層が cross-attention で読む | K/V の出どころが 1 か所に固定 |
| MLKV（arXiv 2406.09297） | K/V の head を層をまたいで共有する | ループなし |
| A Systematic Study of Cross-Layer KV Sharing（arXiv 2410.14442） | 層の分け方と参照先の層の位置で 9 通りの共有を比べ、CLA・YOCO・LCKV をその中に位置づける | 9 通りのどれも「重みが同じ層の、前のループの K/V」を読む配線ではない |
| Mixture-of-Recursions（arXiv 2507.10524） | recursion の間の K/V 共有は、1 回目の recursion の K/V を後の全 recursion が使う | 読む相手は 1 回目で固定 |
| CoTFormer（arXiv 2310.10845） | 各 repeat が、それより前の全 repeat の出力を文脈として読む | 自分を含む全 repeat を読む。Primula は直前の別の型のループだけを読む |
| **LT2: Linear-Time Looped Transformers**（arXiv 2605.20670）† | 重みを共有したループで、**ループ単位で attention の種類を変えるスケジュール**を試した（全文脈 → SWA 512 → 256 → 128 と、その逆順）。層ごとに全文脈と GDN を 1:4 で混ぜる既定の構成に比べて下流の平均が下がり、「反復をまたいだ不均一さは役に立たない」と結論した（同論文の設定・規模での結果） | **Distylous Loop と部分的に重なる**。「重みを共有したままループごとに範囲を変える」こと自体は LT2 が先に試している。違いは、Primula は全文脈と窓 128 を**偶奇で交互に**切り替え、同じ範囲の組を何度も繰り返すこと（LT2 は単調に狭める・広げる）、Pollination と組み合わせて、各ループが範囲の違う相手の K/V を読むこと。LT2 の負の結果は、Distylous Loop が品質で不利になりうる根拠として §7 に加えた |
| Memory-Efficient Looped Transformer（MELT。arXiv 2605.07721） | 直近 50 トークンはループごとの K/V、それより前は最後のループの K/V を使う | 切り替えの軸が位置で、ループの偶奇ではない |
| Dory1.0-4B（arXiv 2611.03998） | 共有ブロックの中で SWA と全文脈を層ごとに 3:1 で並べる | 層ごとに並べる（Gemma と同じ系統）。ループごとではない |
| Recurrent Looped Transformer（RLT。arXiv 2610.07591）† | encoder が作った K/V を cross-attention で読み、decoder 自身の K/V を SWA で読む。同じブロックの中で両方を使い、「再帰」はトークンの位置の方向 | 同じブロックでの併用で、ループの深さ方向の切り替えではない。§2.0 の「RLT」はこの論文を指す |

**結論**:
- **Pollination Attention**: 新規性を崩すほど重なる先行研究は、今回の範囲では見つからなかった。最も近いのは KV Replay で、stride 2 の reader の反復は Primula と同じく「直前の反復の同じ層の K/V を読む」。そのため主張は「**すべてのループが自分の K/V を読まず、直前の別の型のループの K/V を読む（自家不和合）**こと」と「範囲の違う 2 つの型が交互に読み合うこと」に絞る。「前の反復の K/V を読む」こと一般は主張しない
- **Distylous Loop**: 「重みを共有したままループごとに attention の範囲を変える」こと一般は LT2 が先に試しており、主張できない。主張は「**全文脈と窓を偶奇で交互に切り替える**こと」と「**Pollination と組み合わせ、範囲の違う型どうしが K/V を受け渡す**こと」に限る
- 網羅性の限界: 検索は arXiv に限った。reciprocal attention・ping-pong attention などの語では調べていない。公開の前に、これらの語と公式 GitHub を対象に再確認する

**追加調査（2026-11-28。LLM Radar 2026-11-28 で取り込んだループ型の論文 3 本）**

| 先行研究 | わかったこと（一次情報） | Primula との違い・示唆 |
|---|---|---|
| Mixture-of-Loops Transformer（[[wiki/sources/mixture-of-loops-transformer]]、arXiv 2611.34923） | ループ間の受け渡しを残差から KV メモリに変える（MoLA）。MoLT-KV は各ループを埋め込みから再出発させ、前ループの出力から層ごとに射影したメモリ KV を厳密に過去の位置（j<t）だけ読み、現ループの局所 KV は**自分の KV を含めて**読む。読む相手は常に直前のループ。S サイズ・3B トークン・単一シードの ablation では、深さ KV を持たず現在位置を読めない strict-prefix だけの構成（(7) dense・(8) sparse）が CE 3.322 / 3.310 で、2 ループの残差ベースライン 3.299 より悪かった (p.12, Table 2) | 「前のループの K/V を読む」こと自体は MoLT も行う。Primula の主張は §2.4 の結論どおり、型の違うループが互いの K/V だけを読み、自分の K/V は読まない（自家不和合）点に限る。MoLT の負の結果は「埋め込みからの再出発」と組み合わさった条件のものである。Primula は入力注入で前ループの状態 h を引き継ぐので、同じ位置の情報は残差の経路に残る（§2.1）。そのまま当てはまるとは限らないが、F（Pollination）が D より悪いときの説明候補として記録しておく（推測） |
| LoopTitan（[[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]]、arXiv 2611.34821） | Looped MoE の利得を、計算層数・residual scaling・予算をそろえた**非再訪の対照**で分解した。利得の大半は「深く細い形状への変更」と、AdamW でだけ効く residual scaling で説明でき、再訪そのものはノイズの範囲（1.3B・5B トークン）。residual scale は、出力射影の初期値・学習率・weight decay の再パラメータ化と等価（Proposition 1）。追加 visit と同じ計算量を再訪なしの深い対照で賄うと、Muon で追加 visit の利得の 90.2% を得る (p.9) | 結果は MoE で、dense の Primula にそのまま当てはまるとは限らない（推測）。ただし「ループの利得」を主張するには、形状をそろえた非ループの対照が要る、という点は Primula の段階1 にも効く（§3.5 の A の注記）。Primula は AdamW に固定している（§2.5）。そのため、型ごとのパラメータや入力注入の係数が実効的な学習率の差として働く可能性がある。この点は C と B の差の解釈に注意が要る（推測） |
| Scaling Looped MoE under Matched Budgets（[[wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]]、arXiv 2611.34276） | 同じパラメータ数・同じ FLOPs の条件で、反復は 2 回が最良だった（3 層固定の Prelude/Coda で R=2→7 にすると loss 1.5603→1.5684）。Core の深さ比は 25〜35% が良く、45% では悪化した (p.5)。R=3 で Core 18 層を実行する構成は発散した (p.5, Figure 3)。境界 RMSNorm と、状態保持 α・入力注入 Δ を独立にパラメータ化するゲート融合、Prelude→Coda の残差を提案した | この論文の深さ比 ρ（Core の固有層数 ÷ 展開後の総深さ）で数えると、Primula は R=2 で 24/60 = 40%、R=3 で 24/84 ≈ 29%、R=4 で 24/108 ≈ 22% になる。既定の R=2 は良い範囲（25〜35%）よりやや大きい。また、この論文では反復を増やすと悪化しており、Primula の R ∈ {2,3,4} の混合学習と外挿（R=5〜8）は逆の方向を試すことになる。ただし MoE・20〜32 層での結果で、2B dense への適用は未検証（推測）。Primula の入力注入（Ā・B̄ を別々の対角パラメータで持つ）は、α・Δ の独立化と同じ向きである。Prelude→Coda の残差は Primula にない部品で、段階1 の追加候補になりうる |

#### 2.5 採らない部品

| 部品 | 出典 | 理由 |
|---|---|---|
| n-gram 埋め込み・Engram | Qwen3.8-Flash-Next・DeepSeek-V4.1 | 表だけで数十億パラメータになり、「2B・事前学習だけで Chinchilla 倍」の前提が崩れる |
| GDN・KDA のハイブリッド | Qwen3.8・GLM-5.3-Flash | 独自カーネルが要り、Camellia で MFU が落ちた |
| mHC・多ストリーム残差（Gated Residual） | DeepSeek-V4.1・GLM-5.3-Flash・Qwen3.8 | Qwen3.8 の論文でストリーム間の混合はほぼ無意味だった。Primula の独自要素と変数が重なる |
| QSA・DSA | Qwen3.8・GLM 系 | 長文脈での計算量の削減が主目的の部品で、16K までの Primula では効果が小さいと見込む（推測。比較はしていない）。独自カーネルも要る |
| NoPE | GLM-5.3-Flash | Qwen3.8 の論文（同論文の MoE の設定）で後段の無限生成率が上がった。Primula の規模・構成では比べておらず、変数を増やさないために採らない |
| 要素単位の出力ゲート | Qwen3.8 | パラメータが約 151M 増えるので head 単位にする |
| MoE | — | Camellia でルーティング崩壊と MFU の低下が起きた |
| MTP・DSpark | DeepSeek・Qwen | ループ型は浅いループを下書きにした自己投機的デコードができる |
| Muon | Qwen3.8・DeepSeek-V4.1・GLM-4.5 | Camellia で LR のピーク付近でスパイクが続いた。AdamW に固定し、変数を増やさない |
| Ouro の出口ゲート | — | 事前学習後の追加課題とする |

#### 2.6 推論時の KV キャッシュ

射影済みの K/V で数える（Rosette・Corolla の 12 層分は両方式で同じなので別に数える）。GQA（KV 4・head_dim 128）・bf16・Scape 24 層では、16K の全文脈 1 組が約 0.75 GiB、窓 128 の 1 組が約 6 MiB。

| 方式 | 保持するもの | Scape の容量 |
|---|---|---|
| 通常 | pin が読む KV（Rosette の花粉と、pin の前の各 thrum が作ったもの）は全文脈、thrum が読む KV（各 pin が作ったもの）は窓 128。最後のループの KV は誰も読まないので持たない | 全文脈 ⌈R/2⌉ 組 ＋ 窓 ⌊R/2⌋ 組 |
| 終端共有 | Rosette の花粉（全文脈）、最後の pin が作った KV（窓 128。thrum が読む）、R ≥ 3 のときは最後の thrum が作った KV（全文脈。r ≥ 3 の pin が読む） | R = 2: 全文脈 1 ＋ 窓 1、R ≥ 3: 全文脈 2 ＋ 窓 1 |

| R | 通常 | 終端共有 | 16K での差 |
|---|---|---|---|
| 2 | 全文脈 1 ＋ 窓 1 | 同じ（**経路も通常と完全に一致**） | なし |
| 3 | 全文脈 2 ＋ 窓 1 | 全文脈 2 ＋ 窓 1（参照先は変わるが容量は同じ） | なし |
| 4 | 全文脈 2 ＋ 窓 2 | 全文脈 2 ＋ 窓 1 | 約 6 MiB |
| 8 | 全文脈 4 ＋ 窓 4 | 全文脈 2 ＋ 窓 1 | 約 1.5 GiB |

- **既定の R = 2 では終端共有は通常の経路と同じで、容量も減らない**（Codex v2 #1・#10）。共有が近似になるのは R ≥ 3（R = 3 では thrum 2 が過去の位置について pin 1 の代わりに pin 3 の KV を読む。R = 4 ではさらに pin 3 が thrum 2 の代わりに thrum 4 の KV を読む）で、容量が減るのは R ≥ 4。容量の利点が出るのは外挿で R を大きくしたとき
- デコードでは、ループ r の Query が、直前の型の KV を参照する。r=1 の pin は Rosette の花粉、r≥3 の pin は終端の thrum の KV、thrum は終端の pin の窓の KV を使う。現在のトークン自身の K/V は、そのトークンの直前のループの状態から作り、そのトークンの計算が終わってから終端の K/V を過去の位置用に登録する
- prefill は、どの方式も全ループを並列に計算する
- **評価の経路**: 通常の方式で、一括 prefill と逐次デコードの logits が許容誤差の中で一致することをまず確かめる。終端共有は、(a) 先頭から逐次デコードする経路と、(b) 通常の方式で prefill してから終端共有のデコードに切り替える実運用の経路の両方を、複数の prefill 長で測る。R = 2 は一致テスト、R = 3・4 は共有の採否、R = 5〜8 は外挿として扱う
- 測るもの: 実際に置き換わる K/V の差（pin は全履歴、thrum は窓の中で集計）、attention 出力の差、逐次デコードの NLL の差、生成の品質、R = 2・3・4・8 での容量と prefill・デコードの速度。通常の並列計算での PPL を基準として併記する

### 3. 学習の計算量と工程

#### 3.1 速度の見積もり（推測）

- 基準: Ranunculus 1B を ws3 で DDP 学習したときの実測 24,064 tok/s（系列長 8,192）。FLOPs に直すと 2 GPU 合計で約 210 TFLOPS（[[wiki/clips/ranunculus-1b-ddp-pretraining-report]] の値から計算）
- R の分布（平均 2.55）・TBPTT（勾配を流すのは 2 ループ、流さないのは平均 0.55 ループ）・thrum の窓 attention・GatedNorm（約 1.2%）を入れて数えた

| 条件 | GFLOP/token | 工程の所要（効率 80〜93% と仮定） |
|---|---|---|
| 4K・checkpointing なし | 23.2 | 事前学習 42B: 58〜67 日 |
| 4K・Scape に checkpointing | 28.4 | 事前学習 42B: 71〜82 日 |
| 16K・Scape に checkpointing | 35.6 | Mid 6B: 13〜15 日、Q4 の対照 2B: 4〜5 日、SFT 約 1.1B（処理トークン）× 2 系統: 5〜6 日 |

- **段階2 の smoke で、条件ごとに前向き・逆向き・再計算を分けて実測する**。この表は Ranunculus との FLOPs 比だけで出した推測である
- 内訳は、線形層・attention（QK と PV）・花粉の生成（Rosette の e への K/V 射影と GatedNorm）・出力ヘッド・再計算に分けて記録する
- warmup の約 2.10B トークン（2,000 step）は全ループ（平均 2.55 ループ）に逆伝播するので、表の「勾配を流すのは 2 ループ」より重い。その分は約 0.3〜0.4 日で、§1 の別枠に積んだ
- 代理実験（段階1）は初回の 9 アームだけで 18B トークン、追加シードは対象 1 アームごとに 4B 増える（§3.5）

#### 3.2 段階3: 事前学習

| 項目 | 値 |
|---|---|
| トークン数 | **42.00B**（40,055 step × 1,048,576 tok/step = 42,000,711,680）。Primula の tokenizer で数える |
| バッチ | 系列長 4,096 × 256 系列（per-device 1 × 勾配累積 128 × 2 GPU） |
| optimizer | AdamW（β1 0.9・β2 0.95・weight decay 0.1。norm・埋め込み・型ごとのパラメータ・入力注入・GatedNorm のゲートは decay なし） |
| 学習率 | ピーク 3e-4、warmup 2,000 step。**WSD**: 事前学習の間は一定に保ち、減衰は Mid-Training で行う（GLM-4.5 は WSD の汎化不足を報告しているので、代理実験で cosine と比べる。§3.5） |
| 精度 | §5 |
| メモリ | 重み・勾配・AdamW の状態（すべて fp32）だけで約 33GB/GPU。これに活性化・DDP のバケット・AdamW の一時領域・autocast の重みのコピー・cross-entropy の内部領域が加わる。per-device 1 系列なら 4K では checkpointing なしで収まる見込み（推測）。smoke で「4K・R=4・全ループ逆伝播（warmup 中の最悪ケース）」の実際のピークを、これらを含めて optimizer step まで測る |
| 所要 | 58〜82 日（§3.1） |

**Chinchilla との関係**: 総パラメータ 2.067B × 20 = 41.34B に対し、**事前学習の 42.00B だけで上回る**（20.32 倍）。これは Curator の方針として置いた事前学習の下限である。ただし 20 倍則は重み共有のない dense モデルの経験則で、重み共有・TBPTT・蒸留を含む Primula にそのまま当てはまるとは言えない。報告では比較用の目安として扱い、固有パラメータ数・R ごとの計算量・段階ごとの処理トークン数と loss 対象のトークン数を併記する。

#### 3.3 段階4: Mid-Training（WSD の減衰区間）

- **位置づけ**: SFT で思考を取り出しやすくする前段階（Curator の方針）。あわせて学習率を減衰させ、系列長を 16K に延ばす。OLMo 2 の Dolmino と同じ考え方（[[wiki/sources/olmo-2-furious-tech-report]]）
- **reasoning_effort のラベルは外す**（Curator 合意）。思考の有無（`<think>` ブロックがあるかどうか）だけを残す
- 混合（6B トークン。下の量は Qwen3.8 tokenizer 換算の推算で、段階0 で Primula の tokenizer で数え直す）:

| データ | 量 | 比率 |
|---|---|---|
| `yasutoshi-lab/qwen3.8-flash-next-self-distillation`（308,681 件・約 0.59B トークン）× 2 エポック | 約 1.2B | 20% |
| pre-train の math（事前学習で使っていない文書） | 1.5B | 25% |
| pre-train の code（同上） | 1.2B | 20% |
| pre-train の Wikipedia ja/en | 1.2B | 20% |
| pre-train の FineWeb 系（ja/en） | 0.9B | 15% |

- **バッチ（Codex v2 #11 への対応）**: 16,384 トークン × 64 系列（per-device 1 × 勾配累積 32 × 2 GPU）= 1,048,576 処理トークン/step にし、事前学習と 1 step あたりの処理トークン数をそろえる。Mid 6B は約 5,722 step、Q4 の対照 2B は約 1,907 step。学習率は step 単位で進める
- **loss の対象**: 蒸留データはプロンプトを除いた思考と最終回答の両方。pre-train の文書は全トークン。loss は §2.1 の「loss の正規化」のとおり、global batch の loss 対象トークン数で割った平均にする。処理トークン数と loss 対象トークン数の両方を記録する
- **長すぎる例は切り詰めない**: チャットテンプレートを含めて 16,384 トークンを超える例は除外し、件数を記録する
- **packing**: 文書の境界をまたいで attention しないよう可変長のマスクを使う（Pollination Attention の K/V も同じマスクに従う）
- 学習率: 3e-4 から 0 まで線形に減衰。所要は 13〜15 日

#### 3.4 段階5: SFT

- データ: `yasutoshi-lab/gpt-oss-20b-self-distillation`（243,807 件。推算で約 0.38B トークン。段階0 で数え直す）
- effort の内訳: none 114,204 / low 35,389 / medium 68,401 / high 25,813。english ドメインは計 5,234 件と少ない
- reasoning_effort は system 側の制御トークンで切り替える（none は思考なし）。effort ごとの件数の偏りは、エポック内のサンプリング重みで調整する
- 2〜3 エポック・系列長 16,384。loss は思考と最終回答にかける。16K を超える例は除外する
- バッチ: 16,384 トークン × 16 系列（per-device 1 × 勾配累積 8 × 2 GPU）= 262,144 処理トークン/step。処理トークン約 1.1B で約 4,200 step（v2 当初の累積 128 回のままだと約 262 step で、warmup 100 step が 38% を占めていた）
- 学習率の再始動: AdamW の状態は新しく作り、warmup 100 step、ピーク 2e-5、cosine で 2e-6 まで（初期値）。Q4 の 2 系統で同じ設定にする
- **Q4 の 2 系統に使う SFT の集合**: Mid のデータとプロンプトが重なる例を除いた**同一の集合**を、同一の提示順で使う（§4.3 の「重なりを除いた SFT」はこの共通の集合を指し、別の追加学習ではない）
- データの監査: effort・言語・ドメインのクロス集計。Mid のデータとの重なりを、正規化した文字列の近似重複（MinHash）と元データセット・シード番号の両方で調べる。effort が問題の難しさ・言語・出所と結びついていないかも、このクロス集計で確かめる

#### 3.5 段階1: 代理モデルでのアブレーション

- 300M（hidden 1,024・Rosette 2 + Scape 8 ×R + Corolla 2）・各 2B トークン・ws1-arc / ws2-arc で並行
- **学習の設定（Codex v2 #6 への対応）**: 系列長 4,096 × 64 系列 = 262,144 トークン/step で、2B は約 7,629 step。warmup と全ループ逆伝播は最初の 500 step（約 0.13B トークン）で、以降は TBPTT。本番の設定（1,048,576 トークン/step・warmup 2,000 step）をそのまま使うと 2B が約 1,907 step で終わり、TBPTT を一度も通らないため、代理実験では縮めた
- 学習率: WSD のアームは、ピークで一定に保ったあと、最後の 0.25B トークン（本番の「事前学習 42B ＋ Mid 6B」の減衰の比率 1/8 に合わせた）で 0 まで線形に減衰する。比較は減衰後の終点で行う。I（cosine）は同じ 2B で 0 まで下げる
- 安定化の借用部品（GatedNorm・ゼロ中心 RMSNorm・sigmoid ゲート・partial RoPE・SwiGLU の上限・入力注入）と、R の分布（{2,3,4}・0.60/0.25/0.15）・TBPTT はループ型の全アームに共通にする
- **A（dense）の決め方**: A には R も TBPTT もないので、B を基準に、通常の全層逆伝播での学習 FLOPs が B に最も近くなる層数を選び、残った FLOPs の差を報告する。アームごとに窓や読み出しが違うので、全アームの FLOPs を 1 つの層数で同時にそろえることはしない
- **A の形状（2026-11-28 追記・LoopTitan より）**: LoopTitan は、looped MoE の利得の大半が「深く細い形状への変更」で説明でき、形状と予算をそろえた非再訪の対照で消えることを示した（MoE での結果。dense に当てはまるかは未検証）。A を FLOPs だけでそろえると、A と B の差に形状の違いが混ざる。A の層数・幅を決めるときは、B の展開後の深さに近い深く細い形状を優先し、形状の違いが残る場合はその内容を報告に併記する
- Q1 の C→D は、同じトークン数で attention の範囲（マスク）だけを変えた比較として読む。「同じ計算量で比べたらどうか」には、累積の学習 FLOPs を横軸にした学習曲線で別に答える
- 語彙は本番と同じ 128K なので、代理モデルでは埋め込みが全体の約 45% を占める（本番は約 13%）。比較は埋め込み以外の部分の差として読み、採用した要素は段階2 の smoke で再確認する

| アーム | 構成 | 何を切り分けるか |
|---|---|---|
| A | 計算量（学習 FLOPs）をそろえた非ループ dense | ループそのものの効果 |
| B | 素のループ（全ループ全文脈・自分の KV・最後の状態を読む） | 基準 |
| C | B＋型ごとのパラメータ（範囲は全ループ全文脈） | Q1 の対照（型のパラメータだけの効果） |
| D | Distylous Loop（thrum は窓 128） | Q1（C との差） |
| E | D の窓を 1,024 に | 窓の幅の影響 |
| F | D＋Pollination Attention | Q2（D との差） |
| G | F＋Corolla Readout（c = W_m m + W_d d。**Primula 全体**） | Q3（H との差） |
| H | G から差の項を外したもの（c = W_m m。2 つの状態の平均を読む） | Q3 の対照。G と初期出力が一致する |
| I | B を cosine スケジュールで | WSD と cosine の比較（GLM-4.5 の報告の確認） |

- F の読み出しも G・H と同じ正規化と射影（最終状態を RMSNorm して W で射影、W = I で初期化）にそろえる。F→G には読み出しの形式の違いが入るので、Q3 の主な比較は H→G とし、F は参考にする。結果は R の奇数・偶数を分けて出す
- D→F では、r ≥ 2 の参照先の付け替えに加えて、1 回目の pin の Rosette の花粉と、TBPTT の境界での K/V 射影の勾配も変わる。したがって D→F は「Pollination 一式」の効果を測る。参照先の付け替えだけの効果を主張する場合は、D に Rosette の花粉だけを入れた短い対照 D′（0.5B トークン）を足して切り分ける
- **D の終端共有の規則**: 過去の位置の K/V を、そのトークンの最後のループが作った K/V で代用する（Part II・Looped CED と同じ形）。F は §2.6 の終端共有
- **判定の基準（実験前に固定する）**:
  - 品質: 対照に対して、ja・en の検証 NLL の悪化がそれぞれ 0.01 nats 以内（ja・en を個別に通す）
  - Q2: モデルごとに「終端共有での NLL − 通常の KV での NLL」（共有の劣化）を、同じ文書・同じ R・同じ prefill 長で求めてから比べる。R = 3・4 で判定する（R = 2 は F では一致するので判定に使わない）。**優越** = F の劣化が D より 0.005 nats 以上小さい、**同等** = 差の絶対値が 0.005 nats 未満。ja・en を個別に通す。参照先の数とキャッシュ容量を併記する
  - Q3: G が H より ja・en とも NLL が低い（差は 3 シードの平均で示し、評価時に d を 0 にしたときの NLL の悪化も併記する）
  - 外挿: R=5〜8 の NLL が R=4 より悪化しない（奇数・偶数のそれぞれで）
  - 速度: 対照に対する低下が 5% 以内。学習時の throughput と、§2.6 の逐次デコードの速度を別に測る
- 研究としての独自性の主張を優先するので（Curator の方針）、品質の基準を満たさない要素も、**負の結果として記録したうえで本番に残すかを Curator が判断する**
- **シード**: 採否に使う対照の組（C/D・D/F・G/H）は、初回のシードで差が出たかどうかにかかわらず、追加で 2 シード（計 3 シード）回して平均で判定する。それ以外のアームは、差が出たときだけ追加する。5 アーム分の追加で約 20B トークン、初回と合わせて約 38B（D′ を含めると約 38.5B）
- **本番への移し方（Codex v2 #15 への対応）**: 代理モデルは Scape が 8 層と浅く、1 ループでの変換の大きさが本番（24 層）と違う。段階2 の smoke の後に、採用した構成の本番の形で短く学習し（約 0.5B トークン。事前学習の序盤を兼ねる）、§6.2 の KV の差と型ごとの勾配を再確認する。速度対策で R の分布や Scape の層数を変えた場合（§7）は、影響を受ける判定（Q2 の共有・外挿）をやり直す

### 4. データ

#### 4.1 tokenizer

- pre-train の ja/en/math/code から抽出したサンプルで、128K の BPE を新しく学習する
- Camellia の 128K tokenizer は語彙の一部を独仏西中韓に割いているため、今回の混合には合わない。Qwen3.8 の tokenizer（248,320）は埋め込みが約 0.5B になり、2B の 1/4 を占める
- 特殊トークンの枠に、思考の開始・終了、reasoning_effort（none / low / medium / high）、チャットの役割を予約する

#### 4.2 事前学習データ: `yasutoshi-lab/pre-train`

在庫（README・Qwen3.8 tokenizer 換算）: ja 約 107.7B、en 約 144.0B、math 33.83B、code 20.00B。すべて重複除去・汚染除去済み。

| サブセット | 比率 | 量（42.0B） |
|---|---|---|
| ja | 40% | 16.8B |
| en | 40% | 16.8B |
| math（SwallowMath-v2） | 10% | 4.2B |
| code（SwallowCode-v2・Python） | 10% | 4.2B |

- どのサブセットも 1 エポック未満で済む。Mid-Training と Q4 の対照で使う文書と重ならないよう、文書 ID で区切る
- 汚染除去は JMTEB-lite と英語 MTEB のサブセットに対して行われている。生成系の評価に使うベンチマークについては、段階0 で別途照合する

#### 4.3 Mid / SFT データの注意点

- **プロンプトの出所が重なる**: WebInstructSub・glaive-code-assistant-v3・oasst2-33k-en・Trendyol サイバーが両方の蒸留データに入っている（Trendyol は Qwen 側 25,198 件・gpt-oss 側 52,525 件をシードに使った）。段階0 で照合し、重なる例を除いた SFT の集合を作って、Q4 の 2 系統に共通で使う（§3.4）
- **思考の言語**: Qwen3.8 の japanese ドメインは日本語の思考を許し、gpt-oss は英語の思考に限っている。最終的な挙動は SFT 側（英語の思考）に寄る
- **教師が abliterated 版**: Qwen3.8 蒸留データは、拒否を取り除いた（abliterated）GGUF 版で生成されている（データセットの README）。SFT 後に拒否の挙動を評価項目に加え、公開する場合は判断材料として明記する
- **ライセンス**: Qwen3.8 蒸留データは Qwen Community License 1.0。これで学習したモデルを公開するときに表記や命名の条件が及ぶかは、公開前に専門家へ確認する
- いずれのデータも、シードは各データセットの train split から取っている

### 5. 数値精度（FP8 を含む）

#### 5.1 既定（bf16 の混合精度）

- **重みの原本・勾配・AdamW の状態は fp32 で持つ**。計算は bf16 の autocast で行う。Ranunculus では `.to(torch.bfloat16)` で丸ごと変換したため、学習率 3e-4 での更新量（約 3e-4）が 1.0 付近の bf16 の刻み（2⁻⁸〜2⁻⁷）より小さく、RMSNorm の重みが 1.0 から動かなかった（Desktop/docs/02_知見レポート/ranunculus-v1-1b-insights.md の 3.2 節）
- **ゼロ中心 RMSNorm** は、保存するパラメータ w を 0 の近くに置く（倍率は 1+w）。0 の近くの浮動小数点は刻みが細かいので、同じ更新量でも丸めで消えにくい。fp32 の原本と合わせ、Ranunculus の問題を構造の面でも防ぐ
- 値が小さく更新も小さい重みは、すべて fp32 の原本で持つ: ゼロ中心の norm の w、GatedNorm の低ランク射影、型ごとのパラメータ、出力ゲート、入力注入（log_A・Δ・B）、Corolla Readout
- **小さな値の加算も丸めで消える**: 入力注入（Ā⊙h + B̄⊙e）と残差の加算は fp32 で行い、Scape の中の残差の流れも fp32 のまま持つ（§2.1 の演算順）。行列積の入力にするときだけ bf16 に変換する。Rosette・Corolla の残差を保存する精度は smoke でメモリと差を比べて決める
- **更新されない重みの検出を要素単位で行う**。100 step ごとに次を記録する:
  - テンソルごとの「fp32 の原本で値が変わらなかった要素の割合」と、更新量の絶対値の分位点（p50・p99）
  - 計算精度（bf16）に変換した値が、前回から変わった要素の割合
  - 型ごとのパラメータについて、pin / thrum ごとの使用回数と、勾配が 0 または未計算だった回数
  - bf16 に変換した後の実効の倍率（1+w）が、初期値の 1 から動いた要素の割合
  - 入力注入の差分（B̄⊙e と、Ā によって減った分）が、bf16 に変換した後の状態にどれだけ残っているか
- smoke で、加算を fp32 で行う参照実装と比べ、差が出る箇所を特定する

#### 5.2 FP8 は事前学習の序盤で分岐比較してから決める

- FP8 にするのは、Rosette・Scape・Corolla の線形層の行列積（q / k / v / o / gate / up / down）だけにする
- 元の精度のまま残すもの: 埋め込みと出力ヘッド、すべての正規化（GatedNorm を含む）、attention の計算、出力ゲート、入力注入、Corolla Readout、型ごとのパラメータ。DeepSeek-V3 の方針（埋め込み・出力ヘッド・正規化・attention を元の精度に残し、マスター重み・勾配・optimizer の状態を高精度で持つ。原典 p.15）と同じ考え方
- **形式**: 前向きは E4M3、勾配は E5M2、行列積の累積は fp32。スケールは呼び出しごとにその場で計算する（履歴を持たない）
- **候補は 2 つのレシピとして別々に定義する**（Codex v2 #13 への対応）: (a) テンソル単位のスケール、(b) MXFP8（32 要素ごとのスケール）。それぞれについて、前向き・入力の勾配・重みの勾配ごとの形式とスケールの粒度、activation checkpointing の再計算で同じ量子化が再現されるか、実際に呼ばれるカーネルを段階2 で確かめる。sm_120 で (b) が上の形式を全 GEMM で満たせなければ (a) を使う
- **ループ型に固有の懸念**: 同じ重みを R 回使うので、量子化誤差がループのたびに状態へ入る。Pollination Attention では、ある型のループの誤差がもう一方の型の K/V を通して伝わる。ループ番号・型ごとに、飽和と 0 への潰れの割合を記録する
- **比較の方法**: 分岐点は step 3,000 にする（step 2,000 は全ループ逆伝播から TBPTT への切り替えと重なり、切り替え直後の変動と FP8 の影響が混ざるため。2026-11-27 のセルフレビューで変更）。分岐の前に、step 3,000 の同じ checkpoint を bf16 と FP8 で前向き・逆向きに通し、層ごとの出力・K/V・勾配の差を測る（誤差がどこで生じるかを切り分ける）。そのうえで FP8 の分岐を 500 step 回し、本線の step 3,000〜3,500 と、同じバッチ・同じ R の系列で比べる（追加は約 0.5B トークン・約 0.7 日）。500 step 後は、両方の枝を共通の bf16 の評価で比べ、学習の軌跡の差を見る
- **採用の条件（実験前に固定）**: 速度が 15% 以上上がり、検証 loss の差が 0.01 nats 以内、§6.2 の収束の指標の差が 10% 以内、終端共有の KV での NLL の劣化の差が 0.005 nats 以内（**R = 3・4 の逐次デコードの経路で判定**。R = 2 では共有と通常が一致するため判定にならない）。満たせば FP8 の分岐を本線として続ける。どちらでも事前学習の総トークン数は 42.00B のまま
- 実装上の注意: ws3（sm_120）では、CUDA 12.9 系の時点で triton 3.7.1 が Illegal instruction になった記録がある。2026-11-16 にドライバと Toolkit を 13.0 へ更新済みなので再確認が必要。torch.compile なしの FP8 は BF16 より 4 倍遅かった（[[wiki/concepts/fp8-training]]）

#### 5.3 16K のメモリ

- per-device 1 系列でも、16K では、Scape の各層の入力状態（Pollination Attention の K/V の元として、直前のループ分も持つ）と出力ヘッドの logits（16,384 × 131,072。bf16 で約 4.3GB）が大きい
- **出力ヘッド（Codex v2 #8 への対応）**: logits を分割して計算するだけでは、各チャンクの loss を足してまとめて backward すると全チャンクの逆伝播用のテンソルが残る。そこで、全 logits を保存しない **fused linear cross-entropy**（チャンクごとに、隠れ状態の勾配と出力重みの勾配をその場で集約する方式）を仕様にする。共有した埋め込みへの勾配を含め、小さい形状で通常の cross-entropy と勾配を照合する。蒸留データでは loss 対象の位置だけ出力ヘッドに通す
- **Scape の activation checkpointing**: 再計算の単位は「1 ループの 1 層」とし、保存するのはその層の入力状態（fp32）だけにする。次のループに渡す K/V は checkpoint の外へ持ち出さず、保存した入力状態から逆伝播時に射影し直す（持ち出すと、その境界のテンソルは checkpointing をかけても消えない）。例外は TBPTT の窓の外から受け取る detach 済みの K/V（1 ループ分。16K で約 0.75 GiB）で、これは保持する
- smoke で「16K・R=4・TBPTT」の実際のピークを、DDP のバケット・AdamW の一時領域・autocast の重みのコピー・cross-entropy を含めて、optimizer step まで測る

### 6. 評価

#### 6.1 時点ごとの評価

| 時点 | 内容 |
|---|---|
| 事前学習の途中（2,000 step ごと） | ja/en/math/code の検証 loss、§6.2 の指標、R=2〜4 の検証 loss、§5.1 の更新の監視 |
| 事前学習の後 | §2.6 の KV の評価、R=2〜8 の外挿（奇数・偶数を分けて）、few-shot ベンチ（日英の知識・推論・数学・コード） |
| Mid の後 | 思考ありの数学・コードの正答率（effort ラベルなし） |
| SFT の後 | §6.4 の effort 評価、思考なしモードで思考ブロックが漏れる割合、拒否の挙動、Q4 の比較 |

比較対象は、Ranunculus-v1-1B と、公開されているループ型モデル（Ouro 1.4B など。量子化版は別モデルとして扱う）。tokenizer が違うモデルと言語モデルとしての loss を比べるときは、nats/token ではなく、同じ原文の範囲を採点した **BPB（bits per byte）**を使い、文脈の切り方と採点対象もそろえる。生成の評価では、チャットテンプレートと生成の上限を記録し、同じ問題の集合で比べる。

#### 6.2 収束と周期の指標

Pollination では、次のループが受け取るのは最終状態 s_r だけでなく、各層の K/V の組でもある。そこで反復の状態を z_r = (s_r, {K_r^l, V_r^l}_l) とし、同じ入力・同じ R で、次を**状態と K/V について別々に**測る（Codex v2 #2 への対応）。

- **隣接ループ間の差**: ‖s_r − s_{r−1}‖ / ‖s_{r−1}‖（1 点への収束なら小さくなる）
- **同じ型どうしの差**: ‖s_r − s_{r−2}‖ / ‖s_{r−2}‖ と、K/V についての同じ量（周期 2 の軌道への収束なら、隣接の差が残ってもこちらは小さくなる）
- **初期状態への感度**: 同じ e に対し、2 つの異なる初期状態から始めたときの、状態と K/V の差が反復で減るか
- **Corolla の使われ方**: W_d と W_m のノルムの比、差 d の大きさ、評価時に d を 0 にしたときの NLL の悪化（周期 2 の軌道が表現として使われているか）

「周期 2 の軌道に近づく」ことと「早いループに終端の K/V を代用できる」ことは別の性質なので、分けて判定する。後者は、各ループで**実際に置き換わる K/V** の差（pin は全履歴、thrum は窓の中で集計）、attention 出力の差、逐次デコードの NLL の差で判定する（§2.6）。1 回目の pin は Rosette の花粉を読むので立ち上がりの条件が違い、深いループで軌道が安定しても、置き換えられるループ 2・3 の K/V が軌道に近いとは限らない。

#### 6.3 Q4 の対照（2026-11-27 Curator 決定: 2B の減衰に縮小）

- 事前学習の終点から分岐し、pre-train の未使用文書だけで 2B トークンの減衰（16K・学習率を 3e-4 から 0 へ）をかけたものを「Mid なし版」とする。同じ SFT をかけて、Mid あり版と比べる
- 蒸留データの有無に加え、減衰のトークン数（6B 対 2B）と 16K への曝露量も違うので、結論は「工程どうしの比較」に限る
- 2 系統とも、§3.4 の同一の SFT 集合・同一の提示順・同一の設定を使う
- 「学びやすさ」は、同じ SFT トークン数での学習曲線と、同じ到達基準までに要したトークン数で比べる。曲線には処理トークン数と loss 対象トークン数の両方を添える
- **到達基準（2026-11-27 Curator 確定）**: 学習に使っていない effort 評価の問題集合（§6.4）で、(a) 同じ問題での思考の長さが none < low < medium < high の順になる問題が 90% 以上、(b) none で思考ブロックが漏れる割合が 1% 以下、の両方を満たすこと

#### 6.4 effort の評価

- 学習に使っていない同じ問題の集合（数学・コード・一般知識）を、4 つの effort すべてで解かせる。effort の指示への従い方・正答率・思考の長さ・生成の上限に達した割合・none で思考ブロックが漏れる割合を、同じ問題どうしの対応比較で集計する
- 評価の問題は、SFT データと文書群・出所の単位で分けて選ぶ（effort が問題の難しさや出所と結びついて学ばれていても、見分けられるようにする）

### 7. リスク

| リスク | 対策 |
|---|---|
| Pollination Attention が通常の attention から大きく外れ、品質が下がる | 代理実験で D（自分の KV）と比べる。悪くても独自性の主張として残すかは Curator が判断（Curator は許容済み） |
| 速度が見積もりを下回り、期間が延びる | トークン数は動かさない。R の分布を {2,3} に絞る、Scape を 24 → 20 層にする、の順で計算量を削る（段階2 で判断）。R = 4 を外すと終端共有の容量の利点が出る深さを学習で見なくなり、Scape の層数を変えると代理実験との対応が変わるので、影響を受ける判定をやり直す（§3.5） |
| 段階1 の計算量が足りない（追加シード込みで約 38B トークン） | 段階0 で ws1 / ws2 の実測の tok/s から見積もり直し、足りなければ追加シードの対象を採否に使う組に絞る |
| ループ学習の崩壊（損失スパイク・状態の発散） | GatedNorm・SwiGLU の上限・入力注入・Prelude の正規化・シーケンスごとの深さ・最初の 2,000 step は全ループに逆伝播。§6.2 の指標を監視する |
| 先行研究との違いの説明が不十分 | PLT・Looped CED を取り込み済み。§2.4 に一次情報に基づく差分を記載。層をまたぐ KV 共有の系統・LT2・KV Replay も 2026-11-27 に追加で比べ、主張の範囲を絞った |
| ループ単位で範囲を変えると品質が下がる（LT2 は単調なスケジュールで下流の平均が下がったと報告） | 代理実験の C（全ループ全文脈）と D（Distylous）の差で確かめる。LT2 とは切り替え方（単調か交互か）・規模・混合の構成が違うので、そのまま当てはまるとは限らない |
| 周期 2 の軌道と終端 KV 共有が両立しない（Looped CED は、固定深度で生じた周期 4 の循環が最終ラウンドの KV 共有を崩すと報告し、不動点への収束を共有の前提にしている。ただしその設定〔150M〜29.6B・確率的深度は Poisson 平均 8〕での観測で、一般則ではない） | Primula の終端共有は「型ごとに」最後の KV を持つ。ただし型ごとに収束していても、置き換えられる早いループの K/V が終端に近いとは限らないので、§6.2 の「実際に置き換わる K/V の差」と逐次デコードの NLL で R = 3・4 について判定する。成り立たなければ、通常の KV（ループごと）で評価し、負の結果として記録する |
| 自分の K/V を読まない配線で、同じ位置の情報が細る（MoLT は、埋め込みから再出発し現在位置を読めない strict-prefix だけの構成が 2 ループのベースラインより悪いと報告。S サイズ・単一シード） | Primula は入力注入で前ループの状態を引き継ぐので、同じ条件ではない。F が D より悪いときは、同じ位置の経路の不足を原因の候補として、F に「自分の K/V も読む」短い対照を足して切り分ける（2026-11-28 追記・推測） |
| 反復を増やすと悪化する・深い Core で発散する（Scaling Looped MoE は、同じ予算で R=2 が最良、R=3・Core 18 層の構成は発散と報告。MoE での結果） | R の分布と外挿の判定（§3.5）で確かめる。発散の監視は §6.2 の指標で行う（2026-11-28 追記） |
| 既定の R = 2 では終端共有に容量の利点がない（通常と一致。容量が減るのは R ≥ 4） | 終端共有の利点は外挿（大きな R）でのものとして主張する。§2.6 に R ごとの容量を明記した |
| R≥2 のため R=1 では推論できない | Corolla の制約として明記する |
| WSD の汎化不足（GLM-4.5 の報告） | 代理実験のアーム I で確かめる |
| 推論エコシステム（vLLM・llama.cpp）が非対応 | 研究用途では Transformers 実装で評価する。GGUF 化は対象外 |
| ws3 の専有（GLM-5.3 の llama-server が常駐、Qwen3.8 自己蒸留の再開予定、Camellia の停止中チェックポイント） | 段階2 の前に、どれを止めるか Curator が決める |
| 段階1 の ws1 / ws2 が空いていない（ws1 では Strata が常駐） | 段階1 の前に空き状況を確認し、必要なら Curator に停止を相談する |
| Mid の教師が abliterated 版で、拒否の挙動が弱まる | 拒否の挙動を評価項目に加える（§4.3） |

### 8. 段階0 の TODO

- [x] Qwen3.8・GLM-5.3・DeepSeek-V4.1 系の config をカタログに取り込む（2026-11-27）
- [x] PLT・Looped CED を取り込み、§2.4 を一次情報で書く（2026-11-27）
- [ ] RoPE の θ を決める（Qwen3.8 の 1×10⁷ は 262K 文脈向けの値で、partial RoPE の 32 次元と組み合わせると 4K・16K では位置の分解能が足りない可能性がある。代理モデルの共通設定を決める前に、B で 1×10⁶ と短く比べる。B は窓 128 と Pollination を通らないので、絞った後に採用構成でも 4K・16K の位置ごとの NLL と KV の一致を短く確かめる）
- [x] DeepSeek-V4.1・GLM-5.3-Flash の実装で、`swiglu_limit` のかけ方を確かめる（2026-11-27。どちらも gate は上側だけ・up は両側。§2.1）
- [ ] fused linear cross-entropy の実装を選び、共有埋め込みの勾配を含めて通常の cross-entropy と照合する（§5.3）
- [ ] §2.1 の TBPTT の境界（R = 2・3・4）・packing の因果性・loss の正規化（rank・micro-step ごとに loss 対象数が違うケース）の単体テストを書く
- [ ] 通常の KV での一括 prefill と逐次デコードの一致テストを書く（§2.6）
- [ ] ws1 / ws2 で 300M の tok/s を実測し、段階1 の日数を見積もり直す
- [ ] tokenizer を学習し、pre-train を Primula の tokenizer で数え直す（42.0B 分の pack）。Mid・SFT の処理トークン数と loss 対象のトークン数も集計する
- [ ] Mid と SFT のプロンプトの重なりを照合する
- [ ] 実装（Transformers のフォークにするか、独自の学習スクリプトにするか）を決める
- [ ] §2.1 の勾配照合と §5.1 の dtype の単体テストを書く
- [ ] DPO / RL のデータを作るかどうか決める

## Notes

### 決定事項（2026-11-26〜27・Curator）

1. コードネーム Primula。Looped Transformer を基本とし、中華系モデルの機構は一部だけ借り、独自性を持たせる
2. 規模は 2B（総パラメータ）
3. 事前学習は 42B（40,055 step）。事前学習だけで Chinchilla（総パラメータ × 20）を上回る（2026-11-27 変更。当初は 40B 以上 41B 未満で、Mid と合わせて満たす方針だった）
4. Mid-Training を追加する。位置づけは SFT で思考を取り出しやすくする前段階で、reasoning_effort のラベルは外す
5. データ: 事前学習 `yasutoshi-lab/pre-train`、Mid `yasutoshi-lab/qwen3.8-flash-next-self-distillation`、SFT `yasutoshi-lab/gpt-oss-20b-self-distillation`。DPO / RL は別途作成を検討中
6. FP8 は、小さな更新が丸めで消える問題（Ranunculus の RMSNorm）に注意したうえで検討する
7. Codex レビュー（v1）の指摘を本文に反映する
8. **研究目的として、Freesia と同じく固有のアーキテクチャと独自性の主張を持たせる**。性能の大幅な改善が見込めなくてもよい。v2（Distyly 構成）の方向で進める（2026-11-27）
9. 借用部品は最新世代（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系）から選ぶ（2026-11-27）
10. Q4（Mid-Training の効果）の対照は 2B の減衰に縮小する（2026-11-27）
11. Codex レビュー（v2）の指摘 17 件を本文に反映する（2026-11-27。v2.1）
12. Q4 の到達基準は初期値（思考の長さの順序が 90% 以上・none での思考の漏れが 1% 以下）で確定（2026-11-27）

### レビュー記録

#### v2.1 のレビュー（Codex v2 の反映後）

##### セルフレビュー（2026-11-27・Maintainer）

| # | 指摘 | 対応 |
|---|---|---|
| U1 | FP8 の分岐点 step 2,000 が、全ループ逆伝播から TBPTT への切り替えと重なる。切り替え直後の変動と FP8 の影響が混ざる | 分岐点を step 3,000 に移した（§5.2） |
| U2 | 「W_k・W_v には窓の中のループ R−1 の K/V を通してだけ勾配が届く」は R = 2 では誤り（窓の中のループ 1 が Rosette の花粉を読むので、花粉の射影にも勾配が届く） | R ≥ 3 に限定し、R = 2 の経路を書き分けた（§2.1） |
| U3 | 「花粉用の GatedNorm の分だけ増える」が、パラメータが増えるとも読める（Rosette の行には「追加パラメータなし」とある） | 増えるのは計算だけと明記（§2.3 ②） |
| U4 | loss の正規化で step の開始時に N を求めるには、その step の micro-batch を先に読み込む必要がある | データローダーで先に数えると明記（§2.1） |
| U5 | activation checkpointing で K/V を射影し直す方針でも、TBPTT の窓の外から受け取る detach 済みの K/V は保持が要る | 例外として明記（16K で約 0.75 GiB。§5.3） |
| U6 | head の出力ゲートの射影（2,048→16 × 36 層）がパラメータの内訳に入っていなかった | 1.2M を追加。合計 2.067B・Chinchilla 41.34B・事前学習 42.00B は 20.32 倍（§2.2・§3.2） |

#### v2 のレビュー

##### セルフレビュー（2026-11-27・Maintainer）

| # | 指摘 | 対応 |
|---|---|---|
| T1 | Pollination Attention の K/V を、読む側と書く側のどちらの型の norm の倍率で作るかが未定義 | 「各ループが自分の型で K/V を作り、次のループに渡す」と定義（§2.3 ②）。Rosette の K/V は thrum の倍率で作る |
| T2 | 最後のループが作る K/V は学習で使われず、射影の計算が無駄になる | 学習では省けると明記（約 4%） |
| T3 | 代理実験で R の分布・TBPTT がアームごとに違うと、比較に交絡が入る。A（dense）の層数の決め方も未定義 | 全アームで共通にし、A は平均の学習 FLOPs に合わせる（§3.5） |
| T4 | θ 1×10⁷ は Qwen3.8 の 262K 文脈向けの値で、partial RoPE の 32 次元と組み合わせると 4K・16K では位置の分解能が足りない可能性 | 段階0 の TODO に、B で 1×10⁶ と短く比べる項目を追加 |
| T5 | 出力ゲートは Qwen3.8 から借りるが、Primula は head 単位に変えている（Qwen3.8 の config からは、ゲートが要素単位か head 単位かを確認できない） | 「パラメータを抑えるため head 単位にした改変」と明記済み（§2.1）。借用元と同一とは書かない |
| T6 | Looped CED は、不動点への収束を最終ラウンドの KV 共有の前提にしている。周期 2 を前提にした Primula の終端共有は崩れうる | リスクに追加し、型ごとの収束（同じ型どうしの差）で成否を判断する（§7） |
| T7 | Pollination では、ある型のループの誤差がもう一方の型の K/V を通して伝わる。FP8 の量子化誤差も同じ経路で伝わる | §5.2 に記載済み。FP8 の比較で型ごとの飽和率を見る |

##### Codex レビュー（2026-11-27・gpt-6.2-sol・effort high）

設計書 v2 の全文（データセットの所有者名は伏せ字）を渡し、「独自要素は前提として、定式化・実装・実験計画の穴を探す」よう依頼した。判定は Maintainer が根拠で確かめた結果。2026-11-27 に Curator の指示で全件を本文に反映した（v2.1）。各指摘の反映先は下表の「反映先」。

| # | 重大度 | 指摘の要旨 | 判定 | 反映先 |
|---|---|---|---|---|
| 1 | high | 既定の R=2 では終端共有と通常経路が一致し、近似は R≥3 でしか生じない。Q2 と FP8 の共有耐性は R=3・4 で判定すべき。KV を「文書・位置・ラウンド・層」で指定し、通常経路で一括 prefill と逐次 decode の一致を確認、終端共有は通常 prefill から切り替える経路も複数の prefill 長で測る | 妥当（R=2 の一致を手計算で確認） | §2.3 ②・§2.6・§3.5・§5.2 |
| 2 | high | 周期 2 の判定には隠れ状態だけでなく、次のループに渡す KV も含めるべき。共有の判定は、実際に置き換わる KV の差・attention 出力の差・逐次 decode の NLL 差で行う | 妥当 | §6.2・§7 |
| 3 | high | TBPTT の境界で、隠れ状態と KV の両方をどこで detach するか（射影してから切るか、切ってから射影するか）で W_k・W_v の勾配が変わる。packing で文書の境界をまたぐ予測ラベルの除外、未来・別文書を書き換えても logits が変わらないテスト、初期状態の乱数の再現規則が必要 | 妥当 | §2.1（TBPTT の境界・packing と因果性）・§2.3 ② |
| 4 | high | Corolla の初期値 [I,0] は常に pin を選ぶので、R が偶数（75%）では F（最終状態＝thrum を読む）と G の比較に読取位相の違いが混ざる。m=(p+t)/2・d=(p−t)/2 に分け、G=W_m m+W_d d、H=W_m m とし W_m=I・W_d=0 から始めれば初期出力がそろう。d を 0 にする介入で位相差の寄与を測る | 妥当 | §2.3 ③・§3.5（G/H/F）・§6.2 |
| 5 | high | Δ>0 を保証するパラメータ化がないと Ā が 1 を超えうる。GatedNorm の 2 つの低ランク射影を両方 0 で初期化すると勾配が 0 になる。ゼロバイアスの sigmoid が 2 段重なると出力が半分ずつになる。初期化と初期の開き具合を明記すべき | 妥当 | §2.1（Δ の正値化・初期状態・初期化の表） |
| 6 | high | 代理実験で本番のバッチ（1,048,576 tok/step）と warmup 2,000 step を流用すると、2B トークンは約 1,907 step で終わり TBPTT を一度も使わない。A（dense）には R と TBPTT を適用できない | 妥当（計算で確認: 2×10⁹ / 1,048,576 ≈ 1,907） | §3.5（学習の設定・A の決め方） |
| 7 | high | D→F は参照元の付け替えに加え、Rosette の花粉と TBPTT 境界の勾配も変える。D の終端共有の規則が未定義で、「同程度」の許容幅もない | 妥当 | §3.5（D の共有規則・D′・判定の基準・シード） |
| 8 | high | logits を 1,024 ずつ計算しても、まとめて backward すると全チャンクのテンソルが残る。fused linear CE などで全 logits を保存しない実装を仕様にすべき。checkpoint の外に渡す KV は消えない | 妥当 | §3.2・§5.3 |
| 9 | medium | 出力ゲート・QK-Norm・RoPE・キャッシュ格納の順、SwiGLU の上限をかける対象、残差を保存する dtype が未定義 | 妥当 | §2.1（1 サブ層の演算順と dtype）・§5.1 |
| 10 | medium | §2.6 の通常経路の容量が過大。thrum が読む KV は窓分で足り、終端の thrum の全文脈 KV は R=2 では不要。R=2・3 では共有しても容量は減らない | 妥当 | §2.6・§7 |
| 11 | medium | 16K で累積 128 回だと約 4.19M tok/step になり、SFT 1.1B は約 262 step で warmup 100 step が 38% を占める。loss 対象数が micro-batch ごとに違うと、micro-batch 平均の累積は global token mean にならない | 妥当 | §2.1（loss の正規化）・§3.3・§3.4 |
| 12 | medium | 16K・窓 128 の attention は全文脈の約 1/64（本文の 1/128 は三角マスク分を落としている）。Rosette 花粉の射影の分、warmup の分も日程に積むべき。代理実験は初回だけで 18B トークンあり、2 週間には ws1+ws2 合算で約 14.9k tok/s が必要。段階2〜5 の合計は 82〜110 日 | 妥当（計算で確認） | §1・§2.3 ①・§2.3 ②・§3.1 |
| 13 | medium | FP8 の候補（テンソル単位・MXFP8）を実装単位で定義し、分岐前に同一 checkpoint で層ごとの出力・KV・勾配の差を測るべき。共有の採用条件は R=3・4 で判定 | 妥当 | §5.2 |
| 14 | medium | 「重なりを除いた SFT」が Q4 の 2 系統共通の訓練集合を指すのか不明。到達基準を事前に数値化すべき | 妥当 | §3.4・§4.3・§6.3・§6.4 |
| 15 | medium | 代理モデル（Scape 8 層）と本番（24 層）の差。構成を変えたときに再確認する範囲、θ の比較を B だけで行う限界 | 妥当 | §3.5（本番への移し方）・§7・§8 |
| 16 | low | 「効果はまだ誰も検証していない」は検索範囲から導けない。比較した先行構成の範囲で確認できなかった、と書くべき。借用元の結果も条件付きで書く | 妥当 | §2.0・§2.5・§7 |
| 17 | low | 外部モデル（Ranunculus・Ouro）と loss を比べるときは tokenizer が違うので BPB など共通の単位を使う | 妥当 | §6.1 |

#### v1 のレビュー（履歴。v1 の構成〔Umbel Residual・Calyx Stream・LoRA 型の Heterostyly〕に対するもの）

##### セルフレビュー（2026-11-26・Maintainer）

| # | 指摘 | 対応 |
|---|---|---|
| S1 | R をシーケンスごとにサンプリングすると、バッチ内で最大の R まで回すことになり計算が無駄になる。DDP では GPU 間で R がずれると遅い方を待つ | 当初は R を micro-batch ごとにそろえたが、Parcae がシーケンス単位のほうが安定すると報告していたため、2026-11-27 に「per-device 1 系列・シーケンスごとに独立・同期は累積の最後だけ」に改めた（§2.1） |
| S2 | WSD の減衰を Mid に置くと、Mid なし版（Q3 の対照）が減衰を経ず、比較が不公平になる | Codex H7 とあわせて §6.3 に整理 |
| S3 | Mid の教師（Qwen3.8）は abliterated 版で生成されており、拒否の挙動を弱める可能性がある | リスクと評価項目に追加（§4.3・§7） |
| S4 | Core の残差を 4 本にすると活性化メモリが増えるのに、メモリの見積もりがなかった | Codex H6 とあわせて §3.2・§5.3 に整理 |
| S5 | ws3 の triton の不具合は CUDA 12.9 時点の記録で、その後 13.0 に更新されている | 再確認が必要と明記（§5.2） |
| S6 | 逆伝播を最後の 2 ループに切り詰めると、R=1 のときは thrum アダプタに勾配が流れない | 分布の 70% が R≥2。位相ごとの使用回数と勾配を §5.1 で監視する |
| S7 | 学習時の R は最大 4 なので、R=5〜8 の外挿は劣化しうる（Ouro は学習した深さ 4 を超えると劣化したと報告） | Q2 の検証項目そのもの。劣化しても負の結果として記録する |
| S8 | 総パラメータは 2B ちょうどではない | 「2B」は丸めた呼び名とし、Chinchilla の計算には実数（2.071B）を使う |

##### Codex レビュー（2026-11-27・gpt-6.2-sol・effort high）

設計書の全文（データセットの所有者名は伏せ字）を渡し、アーキテクチャの穴・工程・数値精度・実験計画・言い過ぎの順に見てもらった。判定は Maintainer が根拠で確かめた結果。**2026-11-27 に Curator の指示で全件を本文に反映した**。

| # | 重大度 | 指摘の要旨 | 判定 | 反映先 |
|---|---|---|---|---|
| H1 | high | Calyx を混合行列の固定行として恒等に保存すると、列和の制約で他のストリームへの e の流入がゼロになる。二重確率の非拡大性だけでは Core 全体の収束は導けない。境界での上書き・各サブ層の読み出し／書き戻し・Coda への集約を式で定義すべき | 妥当 | §2.3 の式（Calyx は H_res から外し h_pre で読む）、Q1、§6.2 |
| H2 | high | pin / thrum を交互に使うと、奇数回と偶数回で別の点に収束しうる（周期 2 の安定）。隣接ループ差・同位相差・摂動感度を分けて測り、位相ごとの KV を持つ方式も比べるべき | 妥当 | Q2、§2.3、§2.6、§6.2 |
| H3 | high | 終端 KV 共有の参照規則（過去位置／現在位置、prefill の扱い）が未定義。実際の逐次デコードで K/V の差・NLL・生成品質・容量・速度を測るべき | 妥当 | §2.6 |
| H4 | high | R のサンプリング単位が曖昧。TBPTT 下で第 1 反復に勾配が届くのは R=1,2 の 75% だけ。thrum・型ベクトルの勾配と DDP 同期の検証、乱数の再開時の復元が必要 | 妥当 | §2.1（Parcae の一次情報も反映） |
| H5 | high | 22.4 GFLOP/token を全工程に流用している。16K では約 31 GFLOP/token で Mid は約 11〜13 日。FP8 比較の 2,000 step × 2 は計約 4.19B トークン | 妥当（計算で確認） | §1、§3.1、§5.2（本線からの分岐比較に変更） |
| H6 | high | 16K・per-device 4・4 ストリームでは、層境界 1 つの状態が約 1GiB、128K 語彙の logits が約 16GiB。16K の可否は 4K の smoke では判断できない | 妥当（計算で確認） | §5.3（per-device 1・logits の分割計算） |
| H7 | high | Q1・Q2・Q3 の対照がそれぞれ交絡している | 妥当 | Q1〜Q3、§3.5（8 アーム）、§6.3 |
| M1 | medium | 1 シード・PPL 1% の境界では判定できない。代理モデルは埋め込みが約 45% を占め、本番（約 13%）と構成が違う | 妥当 | §3.5（基準の事前固定・3 シード・本番構成での再確認） |
| M2 | medium | Mid と SFT のトークン数の換算がそろっていない。16K を超える例の切り詰めで最終回答が失われうる。思考への loss の有無が不明 | 妥当 | §3.3・§3.4 |
| M3 | medium | effort ごとに問題の構成が違い、平均の差に構成差が混ざる。SFT の LR 再始動の条件も未定義 | 妥当 | §3.4・§6.4 |
| M4 | medium | テンソル単位の判定では一部の要素の停止を見逃す。fp32 の原本が動いていても、小さな出力の bf16 加算で丸め落ちる | 妥当 | §5.1 |
| M5 | medium | FP8 の形式・スケール粒度・履歴の更新単位が未定義。checkpointing の再計算でスケール履歴が二重に更新されうる | 妥当 | §5.2（履歴を持たないその場のスケール） |
| M6 | medium | 出力ゲートと QK-Norm／RoPE の順序、LoRA の倍率、初期状態の分布、Sinkhorn の反復数が未定義 | 妥当 | §2.3、Notes の補遺（演算順） |
| L1 | low | 20 倍則を下限と扱っているが、Primula に当てはまるとは言えない | 一部妥当（Curator の方針として下限に置く。目安であることを併記） | §3.2 |
| L2 | low | 先行研究の結果を条件抜きで一般化している | 妥当 | 背景の表に条件の列を追加、§2.3 |

## Connections

- [[wiki/concepts/looped-transformers]] — ループ型の概念と先行研究の一覧
- [[wiki/concepts/recurrent-depth-transformer]] — Prelude / Core / Coda の構成
- [[wiki/concepts/fp8-training]] — FP8 学習の実測と注意点
- [[wiki/sources/parallel-loop-transformer-for-efficient-test-time-computation-scaling]] — 窓 attention と別ループの KV の共有（差分の確認先）
- [[wiki/sources/looping-deeper-without-growing-the-kv-cache-recurrent-depth-for-causal-encoder-decoders]] — ループしても KV が増えない構成（差分の確認先）
- [[wiki/sources/on-the-design-of-qwen3-8-next-architecture-evaluation-efficiency-and-training-stability]] — GatedNorm・出力ゲート・ゼロ中心 RMSNorm・NoPE の害
- [[wiki/sources/deepseek-v4-1-flash-pushing-the-limits-of-kv-cache-compression]] — CED・SWA の窓 128・SwiGLU の上限
- [[wiki/sources/parcae-scaling-laws-for-stable-looped-language-models]] — 安定な入力注入・深さのサンプリング
- [[wiki/sources/hyperloop-transformers]] — ループ境界の hyper-connection
- [[wiki/sources/mixture-of-loops-transformer]] — ループ間の KV メモリと strict-prefix の負の結果（2026-11-28 追加）
- [[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]] — 非再訪の対照と形状・オプティマイザの寄与（2026-11-28 追加）
- [[wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]] — 同じ予算での反復回数と Core 深さ比（2026-11-28 追加）
- [[wiki/catalog/model-architectures-catalog]] — 借用部品の config（Qwen3.8・GLM-5.3・DeepSeek-V4.1 系）
- [[wiki/clips/ranunculus-1b-pretraining-design]] — 前作のテキスト生成モデル
- [[wiki/clips/freesia-300m-pretraining-design]] — 固有アーキテクチャを段階的に検証した前例
- [[wiki/clips/camellia-3b-a0.76b-pretraining-design]] — MFU の低下とルーティング崩壊の教訓
- [[wiki/catalog/computational-resources]] — ws3-arc の構成
