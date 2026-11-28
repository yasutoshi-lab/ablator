---
type: concept
created: 2026-04-14
updated: 2026-11-18
sources: [wiki/sources/clip-movie-repo, wiki/sources/heretic-repo, wiki/sources/deccp-repo-analysis, wiki/sources/failspy-abliterator-repo-analysis, wiki/sources/erisforge-repo-analysis, wiki/sources/jwest33-abliterator-repo-analysis, wiki/sources/abliterix-repo-analysis, wiki/sources/obliteratus-repo-analysis, wiki/sources/revisiting-over-refusal-in-safety-aligned-large-language-models-a-representation-and-optimization-perspective, wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors, wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it, wiki/sources/orion-zhen-abliteration-repo-analysis, wiki/sources/abliteratedoutthebox-repo-analysis, wiki/sources/heretic-gguf-repo-analysis, wiki/sources/phantom-kv-repo-analysis, wiki/sources/refusal-benchmark-repo-analysis]
tags: [llm, alignment, fine-tuning, safety, model-variant, interpretability, directional-ablation, paper]
confidence: medium
---

# Abliterated LLM（アライメント除去モデル）

## Definition

元の学習済みLLMから、アライメント（安全性・制約）に関わる重みの方向性を特定し、その方向成分を削除または無効化することで、安全フィルタを取り除いたモデルバリアント。「abliterate（消去する）」が語源。[[wiki/concepts/alignment]] の逆操作に相当する技術。

代表的な手法（**Directional Ablation**）では、"harmful" / "harmless" プロンプトに対する残差ベクトル（hidden states）の**差分平均（difference-of-means）** から「拒絶方向」を推定し、Attention out-projection と MLP down-projection の重み行列をその方向に対して直交化することで表現を抑制する。SVD を用いる実装と直交化を直接行う実装の両方が存在する。

## Why it matters

- [[wiki/concepts/rlhf]]/[[wiki/concepts/dpo]]で付与された**制約が不要なユースケース**（研究・コンテンツモデレーション・医療診断など）で、制約なしの生モデルとして利用できる
- モデル全体を再学習せず、**後処理の重み操作だけで制約除去**できるため、コストが低い
- アライメント技術の**解釈可能性研究**の観点から、「どの方向が安全性を担っているか」を実験的に検証する手段としても使われる

## Variants

| 種別 | 内容 |
|---|---|
| `abliterated` | 拒絶方向を重み直交化で除去する標準的な手法 |
| `uncensored` | SFTデータから制約応答を除いて再学習したモデル（アプローチが異なる）|
| `instruct-no-system` | システムプロンプトを意図的に無視するよう調整されたモデル |

HuggingFace上では `huihui_ai/qwen3-vl-abliterated` のように、ベースモデル名に `-abliterated` サフィックスがつくことが多い。

### 自動化・最適化アプローチ（Heretic）

[[wiki/entities/heretic]] は abliteration を完全自動化した実装。先行実装との主な差異：

- **二目的最適化**（Optuna TPE）: 拒絶数とKLダイバージェンスを同時最小化。手動チューニング不要
- **連続的方向補間**: 拒絶方向インデックスを浮動小数点で扱い、隣接ベクトルを線形補間。差分平均が示す方向以外の広大な探索空間を開く
- **可変重みカーネル**: レイヤー方向に台形型カーブで ablation 強度を制御。Attention/MLP ごとに独立したパラメータを使用
- **研究機能（1.x のみ）**: `--plot-residuals`（PaCMAP可視化）・`--print-residual-geometry`（定量テーブル）で拒絶表現の幾何学的分析ができた。Heretic 2.0 で削除されている（[[wiki/entities/heretic]]）

### OSS 実装の比較（リポジトリ解析 6 件、2026-10-24 追記）

file:line 引用照合済みのリポジトリ解析 6 件から、実装の違いを並べる。すべて静的読解によるもので、実行検証はしていない。

| 実装 | 方向の抽出 | 層の選び方 | 適用先 | 強度・品質の制御 | 評価 |
|---|---|---|---|---|---|
| [[wiki/entities/deccp]] | 平均差 1 本（最終トークン） | 深さ 60% に固定 | `o_proj` / `down_proj` の重み編集（層 0 除外） | なし（s=1.0 固定） | vLLM + Minos-v1 分類器で拒否率（README は未実装扱い） |
| [[wiki/entities/failspy-abliterator]] | 平均差を L2 正規化 | 手動（ノートブックで試す） | `W_O` / MLP `W_out` の重み編集。フック版と一時重み書き換え版の 2 経路で比較 | なし | 拒否トークン確率 |
| [[wiki/entities/erisforge]] | 平均差を単位化 | 候補層ごとに生成＋拒否スコアラの総当たり | 推論時の層差し替え（ablation / addition）と、保存時の重み直交化 | なし | 拒否スコアラ（符号の扱いに懸念） |
| [[wiki/entities/jwest33-abliterator]] | 平均差＋無害方向の直交化、SVD 多方向、J-lens 制限、Gabliteration | 層ガウス重み付け | 線形層の重み編集 | ノルム保存・Winsorization・null space 制約・KL 監視による強度自動調整 | KL・拒否率（反復 J-lens ループ） |
| [[wiki/entities/abliterix]] | 層別平均差（Heretic 派生） | Optuna TPE で探索 | rank-k LoRA または直接編集。MoE 向け EGA / Frozen EGA | 3 種の減衰カーネル、拒否数と KL の 2 目的最適化 | LLM ジャッジ・KL |
| [[wiki/entities/obliteratus]] | 平均差・SVD・白色化 SVD・Fisher LDA・厳密 LEACE の 5 手法 | プリセット 17 種、Bayesian 最適化 | 残差ストリームへ書く重みの階数 1 更新 | 行列全体の Frobenius ノルム補正（倍率上限 1.10）、KL 予算による層ロールバック | perplexity・一貫性・語彙一致の拒否率 |
| [[wiki/entities/orion-zhen-abliteration]]（2026-11-18 追記） | 層別平均差。上位 k 層を平均して単一の全体方向に畳む | 品質スコア（SNR × 非類似度）の上位 k 層 | `o_proj` / `down_proj` の重み編集 | 行単位の方向／大きさ分解によるノルム保存（ノルム 0 行で NaN） | リポジトリ内に測定なし（README の自己申告のみ） |
| [[wiki/entities/heretic-gguf]]（2026-11-18 追記） | 平均差を単位化し無害方向へ直交化（Heretic の移植） | Optuna TPE（全体／層別スコープ） | 量子化 GGUF へのランク 1 LoRA アダプタ（差し替え）。マージ時は再量子化。MoE は専門家別スケール | 台形の層重みカーネル、拒否キーワード率と KL の 2 目的、二段階評価 | キーワード拒否率・KL |
| [[wiki/entities/abliteratedoutthebox]]（2026-11-18 追記） | 固定の強制開始文 21 本の prefill 活性差（プロンプトごとにその場で作る） | 全層（層ごとに正規化したゲート） | llama.cpp の層出力での推論時減算（閾値超過分のみ）。重みは不変 | 24 トークン先読みのゲート、`--edit-strength` | リポジトリ内に測定なし（README の数値は裏づけなし） |
| [[wiki/entities/phantom-kv]]（2026-11-18 追記・対照） | 方向を使わない | — | 学習した K/V バンクを会話キャッシュへ接合（重み・活性は不変、外せば元に戻る） | hinge 付き損失の強さ（`--sup-margin`） | 語彙ベースの拒否率と teacher-forced KL の 2 軸、持続性の測定 |

読み取れること:

- **中心はどれも同じ**。有害／無害の最終トークン活性の平均差から方向を作り、残差ストリームへ書く重みから射影で引く。差が出るのは、層と強度の決め方（固定 → 総当たり → ベイズ／TPE 探索）と、ノルム保存や KL による品質ガードの有無である。
- **新しい実装ほど手法は増えるが、検証は追いついていない**。abliterix は自己評価文書で多くの手法を Level 1〜3 としており、リーダーボードは空である。OBLITERATUS の数式テストは本体を import せず、式をテスト内で再実装している。
- **README と実装の食い違いが 6 件すべてにある**（存在しない API の import、手法数 7 対 17、評価機能の有無の記述違いなど）。数値や機能は README ではなくコードで確かめる必要がある。
- **（2026-11-18 追記）適用先は重み・活性・文脈の 3 つに広がった**。追加した 4 件のうち、重み編集は Orion-zhen 版と heretic-gguf（ただし LoRA アダプタとして差し替え）、推論時の活性操作は AbliteratedOutTheBox、文脈（KV cache）は phantom-kv である。4 件とも CI・テストによる検証がなく、AbliteratedOutTheBox と Orion-zhen 版は README の成果をリポジトリ内で測っていない。heretic-gguf の結果は量子化版という別モデル上のもので、元モデルの裏づけにはならない。
- **第三者の測り方**: abliterated モデルの拒否度合いを測る公開ツール [[wiki/sources/refusal-benchmark-repo-analysis]] は、正規表現（英語 15 フレーズ）と LLM ジャッジの 2 段で判定し、正規表現の遵守率を README 自身が上限値（ジャッジとの差は約 20〜32 ポイント）とする。有害側だけを測り、過剰拒否は測らない。

## 利用時の特性と注意点

### システムプロンプト問題
abliteratedモデルは、システムプロンプトを与えると**空応答を返す**ことがある。これはアライメント除去の過程でシステムプロンプト処理に関わる重みも影響を受けるためと推測される。

**対策**: システムプロンプトを空にし、ユーザープロンプトのみで指示する。  
→ [[wiki/entities/clip-movie]] はこの問題を認識し、空応答時の自動リトライを実装している。

### 品質への影響
制約除去は推論品質にも影響する場合がある。特に：
- 出力の一貫性が低下することがある
- `<think>` タグの出力構造が変わることがある

## 安全性研究・解釈可能性研究との接点

Abliteration は破壊的な応用だけでなく、**アライメント機構の理解ツール**としても機能する。

- **拒絶方向の幾何学**: 各レイヤーで計算される "harmful" vs "harmless" 残差ベクトルのコサイン類似度・クラスタ分離度（Silhouette）を観察することで、「どのレイヤーが安全行動に最も寄与するか」を定量的に分析できる
- **介入の精度評価**: KLダイバージェンスをモデル品質の代理指標として追跡することで、安全アライメントと汎用能力がどの程度独立しているかを測定できる（Heretic の主要なメトリクス）
- **アライメントの脆弱性評価**: 重み操作のみでアライメントが除去できるという事実は、RLHF/DPO が付与する制約の「表面性」を示す。これはアライメント研究において重要な示唆を持つ

これらの研究用途については、**研究・学習目的での利用が前提**である。
- 過剰拒否を選択的に下げる学習側の手法（GOAL）は、abliteration の「有害側の拒否まで失う」問題への別解として読める。→ [[wiki/concepts/over-refusal]]（[[wiki/sources/revisiting-over-refusal-in-safety-aligned-large-language-models-a-representation-and-optimization-perspective]]）

## 🔑 目的関数の全面再設計（2026-07, heretic #53）

[[wiki/entities/heretic]] は自動 abliteration の目的関数を全面再設計した（[[wiki/sources/heretic-repo]]）。

| | 旧実装 | 新実装 |
|---|---|---|
| 目的 | 拒絶数と KL ダイバージェンスを**手作りの式で合成**（`kl_divergence >= kl_divergence_target` の場合分けでスコアを整形） | `KeywordRate`（キーワード一致率）と `KLDivergence`（生ロジット KL）の**素の値をそのまま多目的 Optuna へ渡す** |
| 構造 | 単一 `Evaluator` | プラグイン化スコアラー（TOML の `plugin = "<path>:<Class>"` でロード）。`_objective_entries()` が「Optuna に渡す目的の唯一の真実源」として順序・件数を保証 |

**「複数の目的を人手の式で 1 つに合成する」のをやめ、多目的最適化に任せた**のがこの変更の本質である。詳細は [[wiki/concepts/multi-objective-optimization]]・[[wiki/concepts/tpe-sampler]]。

その他この差分区間の変更。

- 最適化は `TPESampler`・`multivariate=True`・`n_trials` 既定 **200**
- **MLP ablation はオプティマイザが 0 重みで無効化できる設計**（#387）— 適用するかどうか自体を探索対象にしている
- SVD 低ランク近似は**再現性のため呼び出し直前に再シード**される
- 適用方式は **LoRA アダプタによる重み合成**（→ [[wiki/concepts/lora]]）

## Critiques

- **倫理的リスク**: 意図せぬコンテンツ生成を許可するため、無制限に公開・配布することには倫理上の問題がある
- **性能劣化**: アライメント除去が推論・タスク性能に副作用を及ぼすことがあるという報告がある
- **再アライメントの容易さ**: 技術的には比較的容易に除去できることは、アライメント研究にとって重要な示唆を持つ（[[wiki/concepts/alignment]] 参照）
- **OSS 実装の記述と中身のずれ**: 上の 6 実装はいずれも README と実装が食い違い、そのままでは動かないと読める箇所もある（FailSpy の `find_best_refusal_dir`、OBLITERATUS の `som` 手法など。静的読解による推測）。jwest33 版は null space 制約を「数学的保証」とするが、基底は活性から作られており AlphaEdit 型の制約とは別物と読める。ツールが申告する拒否率や品質保存の数値は、そのまま比較の根拠にしない


## 追記（2026-11-18）: 新旧世代での除去結果と評価の注意

- **世代間で一様に難しくなってはいない**: [[wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors]] は Qwen・Gemma・OLMo・Mistral Small の新旧対（と小規模対）に Heretic 2.0 上で方向ベース手法（DiM / MPOA / SOM）と [[wiki/concepts/arbitrary-rank-ablation]]（ARA）を適用した。first-token KL ≤ 0.1・100 trial 探索という予算つきの残存拒否で見て、新旧差は方向ベースで -1.2〜+36.9 pp、ARA で -26.0〜+34.4 pp と対によってばらついた。ここでの「難しさ」は予算依存の指標であり、より強い攻撃者にとっての難しさではないと論文は断っている。
- **残存拒否の低さ ≠ 有害応答の少なさ、拒否の消失 ≠ 言い回しの消失**: ablate 後に WildGuard が拒否としなかった応答の 75.1% は HarmBench classifier で有害と判定された。また [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] は、方向 ablation で正式な拒否（REFUSAL）が消えても柔らかい話題転換（DEFLECTION）に移るだけの場合があること（Gemma-2-9B-IT 層 20、SELFREF で 65/35/0 → 40/50/10）を示しており、拒否率だけで評価すると過大・過小に見積もりうる。
- **コミュニティ公開版との比較**: 5 つのチェックポイントについての 8 つの公開 abliteration のうち 4 つは、同じチェックポイントで本研究が選んだ最良モデルより拒否が少なかった（例: Qwen3.8-27B で 1.4% 対 14.0%）。ただし分布のずれ（teacher-forced divergence）は公開版が 0.085〜0.151 と大きい（本研究の最良選択は 0.042〜0.060）。
- **能力コスト**: 42 の主要モデルの平均能力変化は -4.2〜+0.9 pp。能力変化は first-token KL とは相関せず、teacher-forced divergence と相関した（[[wiki/concepts/kl-divergence]]）。

## Connections

- [[wiki/sources/is-abliteration-getting-harder-not-uniformly-refusal-removal-by-direction-based-ablation-and-ara-in-heretic-on-the-qwen3-8-gemma-4-olmo-3-1-and-mistral-small-3-2-llms-versus-their-predecessors]] — 新旧 5 組のモデル対での方向ベース除去と ARA の独立比較
- [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] — 拒否方向のカテゴリ整列成分と、除去時の REFUSAL → DEFLECTION 移行
- [[wiki/concepts/arbitrary-rank-ablation]] — 方向を使わないモジュール単位の最適化型除去
- [[wiki/concepts/alignment]] — 除去の対象となるアライメント技術の概念
- [[wiki/concepts/lora]] — 軽量ファインチューニングによる別種の制約調整アプローチ
- [[wiki/concepts/dpo]] — アライメント付与の代表的手法（abliterationはその逆操作）
- [[wiki/concepts/instruction-tuning]] — abliterationの前提となるInstruction Tuning済みモデル
- [[wiki/entities/clip-movie]] — abliteratedモデルをバッチ推論バックエンドとして活用する実装例
- [[wiki/concepts/video-frame-inference-pipeline]] — abliteratedモデルと組み合わせるユースケースパターン
- [[wiki/entities/heretic]] — Directional Ablation を自動化・最適化した実装ツール
- [[wiki/sources/heretic-repo]] — Heretic リポジトリの一次資料ページ
- [[wiki/entities/remove-refusals-with-transformers]] — HF Transformers ネイティブの拒絶除去 PoC リポジトリ（TransformerLens 不使用・RTX 2060 6GB 動作）
- [[wiki/sources/remove-refusals-with-transformers]] — HF Transformers ネイティブの最小 PoC 実装（TransformerLens 不使用・全レイヤー介入 Activation Steering）
- [[wiki/concepts/multi-objective-optimization]] — 手作りスコア合成を撤去した先の枠組み
- [[wiki/concepts/tpe-sampler]] — Optuna の TPESampler による実装（`multivariate=True`・200 試行）
- [[wiki/concepts/refusal-direction]] — **除去される対象そのもの**の定義ページ（方向の本数・抽出法・対照集合の設計）
- [[wiki/sources/there-is-more-to-refusal-in-large-language-models-than-a-single-direction]] — 単一方向前提は safety の内側でのみ成立するという反証
- [[wiki/sources/willing-but-unable-separating-refusal-from-capability-in-code-llms-via-abliteration]] — 拒否を外しても能力は与えられない（3B は注入成功率 25.0〜48.0% 止まり）
- [[wiki/sources/abliteration-is-not-a-scalpel-off-target-effects-of-refusal-removal-on-decision-disposition-across-model-families]] — 能力指標が保存されていても意思決定傾向は動く
- [[wiki/sources/abliteration-mitigation-via-refusal-aliases]] — 拒否を強めるのではなく方向の抽出容易性を潰す防御（AMRA）
- [[wiki/sources/comparative-analysis-of-llm-abliteration-methods-a-cross-architecture-evaluation]] — ツール4種の横断比較・能力コストの定量
- [[wiki/sources/deccp-repo-analysis]] — 中国系モデルの検閲除去 PoC（層 60% 固定の最小構成）
- [[wiki/sources/failspy-abliterator-repo-analysis]] — TransformerLens ベースの単一ファイル実装
- [[wiki/sources/erisforge-repo-analysis]] — 層差し替え方式・総当たり層選択のライブラリ
- [[wiki/sources/jwest33-abliterator-repo-analysis]] — ノルム保存・null space・Gabliteration・SAE feature surgery を束ねた実装
- [[wiki/sources/abliterix-repo-analysis]] — Heretic 派生。多方向を扱う rank-k LoRA・MoE 向け EGA（Heretic との差分は [[wiki/threads/heretic-vs-abliterix]]）
- [[wiki/sources/obliteratus-repo-analysis]] — 抽出 5 手法・17 プリセットの統合ツールキット
- [[wiki/concepts/over-refusal]] — 過剰拒否と緩和手法
- [[wiki/concepts/shallow-safety-alignment]]
- [[wiki/sources/orion-zhen-abliteration-repo-analysis]] — 層別方向を単一方向に畳む重み編集
- [[wiki/sources/heretic-gguf-repo-analysis]] — 量子化 GGUF 上の Heretic 移植（ランク 1 LoRA 差し替え）
- [[wiki/sources/abliteratedoutthebox-repo-analysis]] — llama.cpp の閾値付き推論時減算
- [[wiki/sources/phantom-kv-repo-analysis]] — 方向を使わない KV-cache graft
- [[wiki/sources/refusal-benchmark-repo-analysis]] — abliterated モデルの拒否率を測る公開ベンチ
- [[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]] — abliterated 版を教師に有害応答データを生成してバックドアを埋め込む検証設定（モデル差分の検出評価）
