---
type: concept
created: 2026-08-04
updated: 2026-11-28
sources: [wiki/sources/openmythos-repo-analysis]
tags: [transformer, architecture, recurrent-depth, adaptive-computation, moe, experimental]
confidence: medium
---

# Recurrent-Depth Transformer（深さ方向の再帰）

## 定義

固定した層スタックを 1 回通すのではなく、**同じブロックを複数回ループさせて「深さ」を
実行時に増やす**アーキテクチャ。パラメータ数を増やさずに実効的な計算深さを稼げる。
[[wiki/concepts/adaptive-computation-time]] と組み合わせると、
**トークンごとにループ回数を変える**ことができる。

⚠️ **confidence: medium の理由** — [[wiki/entities/openmythos]] は
**実在モデルの再現実装ではなく、著者が「Mythos はおそらくこうだろう」という仮説を
組み合わせて実装した独自のオープンソース研究用モデル**である
（[[wiki/sources/openmythos-repo-analysis]]）。
README の "Why This Explains Mythos" 以降は "suspected" / "likely" / "almost certainly" 等の
推測語で構成され、参照文献も arXiv 論文と X（Twitter）投稿の混在である。
**特定の商用モデルの構造の根拠にはならない**。以下はあくまで
「この構造をどう実装するか」の一例として読む。

## 実装の 1 ループ（OpenMythos の例）

1. **`loop_index_embedding`** — 隠れ状態 `h` の先頭 `loop_dim`（= `dim//8`）チャンネルに
   **ループ番号ごとの正弦波信号を加算**する
2. **`RMSNorm(h_loop + e)`** — 凍結入力 `e` と合成する
3. **`TransformerBlock`**（attention + MoE FFN）を適用する
4. **`LoRAAdapter` による深さ方向 LoRA デルタ**を加算する
5. **`LTIInjection`** — `h = A·h + B·e + transformer_out` という安定更新
6. **`ACTHalting`** — 各トークン位置の停止確率を累積し、閾値
   `act_threshold`（既定 **0.99**）を超えた位置は以降寄与しない

出力は **ACT 重み付き隠れ状態の総和**。

🔑 押さえるべき設計要素が 3 つある。

- **ループ番号を明示的に入力する**（手順 1）— 同じ重みを何度も通すため、
  「今何周目か」の情報がなければモデルは区別できない
- **元の入力 `e` を毎ループ再注入する**（手順 2・5）— 情報が薄れるのを防ぐ
- **深さごとに LoRA デルタを持つ**（手順 4）— 完全な重み共有ではなく、
  **ループごとに少量の差分を許す**中間的な設計

## 重要性

- **パラメータ効率と計算深さを分離する**: 層を増やせばパラメータが増えるが、
  ループを増やしても増えない。**メモリ制約下で実効深さを稼ぐ**方向の手段である。
- **推論時に計算量を調整できる**: ループ回数 `n_loops` を実行時に変えれば
  「速いが浅い」「遅いが深い」を切り替えられる。
  ACT と組み合わせれば入力の難しさに応じて自動調整される。
- **安定化の工夫が本質的に必要になる**: 同じブロックを何度も通すと
  発散・勾配爆発が起きやすい。`LTIInjection` の
  `h = A·h + B·e + transformer_out` という**線形時不変（LTI）系の形**は、
  状態空間モデルと同じ発想で安定性を確保する狙いと読める。

## バリアント / 関連手法

- **完全重み共有**（Universal Transformer 系）— ループ間で完全に同じ重みを使う
- **深さ方向 LoRA**（OpenMythos）— 共有重み + ループごとの低ランク差分
- **層のグループを繰り返す** — 数層のブロックを 1 単位としてループする
- **[[wiki/concepts/mixture-of-experts]] との併用** — OpenMythos は
  ループ内の FFN を MoE にしている。ループごとに異なるエキスパートが選ばれれば、
  実質的に深さ方向の多様性が生まれる
- **Attention の選択** — `cfg.attn_type` で
  [[wiki/concepts/grouped-query-attention]] か
  [[wiki/concepts/multi-head-latent-attention]] を選ぶ

## Critiques

- **⚠️ 一次的な裏づけが弱い**: 上記のとおり OpenMythos は仮説に基づく実装であり、
  性能評価も [[wiki/sources/openmythos-repo-analysis]] では確認していない。
  **この構造が有効であることの証拠は本 wiki には無い**。
- **KV キャッシュとの整合が難しい**: 実装では
  **KV キャッシュがある場合、全位置が停止しても `n_loops` まで回し続ける**
  （キャッシュの整合性維持のため）。
  🔑 **ACT による計算削減が推論時のキャッシュ運用と衝突する**という具体例である。
- **ループ回数がレイテンシに直結する**: 深さを増やすと逐次実行される計算が増える。
  層を並列化できないため、レイテンシは層数と同様に線形に伸びる。
- **安定化の手当てが多い＝壊れやすい**: ループ番号埋め込み・入力再注入・LTI 更新・
  深さ方向 LoRA と、安定化のための機構が重なっている。
  **どれが本質的に必要かの切り分けが行われていない**。
- **重み共有は表現力を制限する**: 層ごとに異なる変換を学ぶ通常の Transformer に対し、
  同じ変換の反復では表現できる関数族が狭くなる可能性がある。

## 2026-11-28 追記: 固定 visit モデルの visit 数依存

[[wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts]] によれば、固定 visit で学習した looped MoE は学習時の visit 数で最良になり、推論時に visit 数を変えると両側で劣化する（2 visit モデルを 1 visit で読むと +121.2 mBPB）。推論深さの可変性は再訪の副産物ではない、という読みが示される。

## 2026-11-28 追記: Loop4D のループ深度
- [[wiki/sources/loop4d-embodied-world-modeling-with-4d-vaes-and-looped-diffusion-transformers]]: 拡散 DiT の中間層を R=2 でループ。規模（1.3B / 5B）で効果の向きが異なり、固定の再訪回数の利得はモデル規模に依存しうる。

## Connections
- [[wiki/concepts/adaptive-computation-time]] — ループ回数をトークンごとに決める機構
- [[wiki/concepts/transformer]] — 基礎アーキテクチャ
- [[wiki/concepts/mixture-of-experts]] — ループ内 FFN に併用される
- [[wiki/concepts/grouped-query-attention]] / [[wiki/concepts/multi-head-latent-attention]] — 選択可能な attention
- [[wiki/concepts/lora]] — 深さ方向のデルタとして使われる
- [[wiki/concepts/kv-cache]] — ACT の計算削減と衝突する箇所
- [[wiki/entities/openmythos]] — 仮説に基づく実装
- [[wiki/sources/openmythos-repo-analysis]] — 1 ループの 6 手順・仮説である旨の一次確認
- [[wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation]] — MoE への再帰深度の適用。反復を増やすと悪化する結果と発散例も報告（2026-11-28 追記）
- [[wiki/sources/flyingstart-learned-cross-token-warm-starts-for-fixed-point-decoding-in-recurrent-depth-language-models]] — Huginn-0125 ほか 4 モデルでの復号時ウォームスタート。収束が遅いモデルほど節約が大きい（2026-11-28 追記）
