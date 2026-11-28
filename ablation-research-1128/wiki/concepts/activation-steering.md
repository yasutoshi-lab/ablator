---
type: concept
created: 2026-10-11
updated: 2026-11-28
sources: [wiki/sources/bridge-routing-heads-where-multilingual-multi-hop-reasoning-lives-in-llms, wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression, wiki/sources/the-attribution-blind-spot-layerwise-trajectory-diagnostics-for-source-reliance-in-retrieval-augmented-language-models, wiki/sources/the-persona-hierarchy-model-understanding-contextual-generalization-in-fine-tuning-llms, wiki/sources/erisforge-repo-analysis, wiki/sources/failspy-abliterator-repo-analysis, wiki/sources/does-fine-tuning-undo-activation-steering-behavioural-recovery-without-weight-edit-reversal, wiki/sources/sensitivity-or-criterion-measuring-and-moving-when-language-models-act, wiki/sources/the-halt-vector-internalizing-a-causal-steering-intervention-for-efficient-reasoning, wiki/sources/midsteer-optimal-affine-framework-for-steering-generative-models, wiki/sources/safety-cost-of-steering-vectors-is-separable-and-reducible, wiki/sources/opium-mitigating-steering-externalities-and-over-refusal-via-dual-objective-latent-optimization, wiki/sources/selective-steering-norm-preserving-control-through-discriminative-layer-selection, wiki/sources/refusal-in-llms-is-an-affine-function, wiki/sources/when-are-sparse-feature-interventions-actually-localized-matched-evaluation-for-sae-based-safety-control, wiki/sources/weight-updates-as-activation-shifts-a-principled-framework-for-steering, wiki/sources/steering-language-models-with-weight-arithmetic, wiki/sources/compiling-activation-steering-into-weights-via-null-space-constraints-for-stealthy-backdoors, wiki/sources/targeted-neuron-modulation-via-contrastive-pair-search, wiki/sources/one-vector-or-many-clustered-optimal-transport-steering-under-quantization, wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it, wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training, wiki/sources/abliteratedoutthebox-repo-analysis, wiki/sources/phantom-kv-repo-analysis, wiki/sources/few-shot-visual-concept-extraction-for-steering-diffusion-transformers, wiki/sources/locus-causal-support-windows-for-attribute-control-in-autoregressive-image-generation, wiki/sources/counterfactual-feature-steering-for-adjacency-preserving-identity-unlearning]
tags: [interpretability, activation-steering, representation-engineering, llm-internals, paper]
confidence: medium
---

# 活性ステアリング（Activation Steering）

## Definition

推論時に、重みを更新せずに隠れ状態（残差ストリームや注意ヘッドの出力）へ特定の方向を足し引き・スケーリングして、モデルの挙動を制御する手法。方向の作り方には、2 つの条件の活性の平均差分（→ [[wiki/concepts/difference-of-means]]）、差分の主成分、特定ヘッドの出力の増幅などがある。refusal の方向を扱う研究（→ [[wiki/concepts/refusal-direction]]）と同じ系統に属する。

「どこで何が起きているか」を測る診断（→ [[wiki/concepts/activation-patching]]、[[wiki/concepts/linear-probe]]）とは目的が違う。診断は読み出せるか・効いているかを問い、ステアリングは出力を動かせるかを問う。本ページの根拠論文は、この 2 つが同じ表現で成り立つとは限らないことを示している。

## Why it matters

- 重み更新なしで、特定の挙動（ツールを呼ぶか否か、情報源の選択、言語ごとの推論の成否）を切り替えられることが、複数の論文で示されている。
- 診断で特定した方向を介入に使うと、方向の因果性（足せば起き、引けば消えるか）を確かめられる。
- 以下の数値は各論文の設定（モデル・データ）に限った結果である。

## Variants

- **符号付き PC1 の等ノルム介入**: [[wiki/sources/the-attribution-blind-spot-layerwise-trajectory-diagnostics-for-source-reliance-in-retrieval-augmented-language-models]] は、知識衝突の文脈ペア（congruent / conflict）の隠れ状態差から、訓練データだけで第 1 主成分（PC1）を学び、その符号付き射影を介入ベクトルとして使う。Llama の NQSwap 110 件で、等ノルム介入によって選好が動き（margin shift 0.412、greedy flip 24/110）、非標的挙動も保たれた（congruent 精度 97.8%）。符号なしの状態差の大きさ（L2）では選好が動かず（0.005、0/110）、非標的挙動も崩れた（70.1%）。凍結した方向は 7 つの転送経路すべてで効いた。ただし診断（予測）の面では、状態差の大きさのほうが強い場面があり、「診断に強い表現と制御に強い表現は一致しない」というのが論文の中心的な結果である。
- **単層・単位置のベクトルによる 2 値挙動の制御**: [[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]] は、ツールを呼ぶか直接答えるか（call-or-no-call）を、実行動詞と分析動詞の 1 語だけ違う最小対照ペアの平均差分（ツール呼び出しベクトル）で制御する。Qwen3-8B の層 24・予測位置の 1 点で、分析プロンプトに足すと top-1 が 0.00% から 100.00%、実行プロンプトから引くと 100.00% から 0.00% になる（保持 200 ペア）。全位置・全層の方向アブレーションでは呼び出しの 59.96% しか抑制できず、局所介入と大きく違う。形成機構は「呼び出しを生む」ではなく、足場が作る事前分布に対する抑制である。
- **ヘッド出力の α スケーリング**: [[wiki/sources/bridge-routing-heads-where-multilingual-multi-hop-reasoning-lives-in-llms]] は、橋渡しエンティティを最終回答に運ぶ注意ヘッド（Bridge Routing Heads）の出力を (1+α) 倍にして、学習なしで多言語 2-hop 推論の誤答を救済する。英語で正答・対象言語で誤答した項目の最大 51.7%（Llama-ja、α=1.0）を救済でき、英語 MMLU の変化は最大 2.1 ポイントだった。
- **abliteration ツールの推論時経路（2026-10-24 追記）**: 拒否方向（→ [[wiki/concepts/refusal-direction]]）を扱う OSS ツールにも、重みを書き換えない推論時の経路がある。[[wiki/entities/erisforge]] は `model.model.layers[i]` をラッパー層に差し替え、方向を射影で引く ablation 層と、方向を足す addition 層の両方を持つ（差し替えは破壊的で、元に戻す処理はない）。[[wiki/entities/failspy-abliterator]] は活性から方向を引くフック版を持ち、同じ方向を一時的に重みへ書き込む版と拒否トークン確率で比べられる。どちらも出典は静的読解で、介入の効果量はリポジトリ内で測られていない。
- **persona ベクトルは測定に使う（制御ではない）**: [[wiki/sources/the-persona-hierarchy-model-understanding-contextual-generalization-in-fine-tuning-llms]] の persona ベクトルは、FineWeb 10,000 例の最終入力トークンの hidden state の平均で、default persona との距離（コサイン距離）を測る指標である。介入の側は reverse activation patching（fine-tuned モデルの活性を基礎モデルの活性へ置換）で、ステアリングのように方向を足し引きするのではない。ステアリングと診断の区別を考える対比例として置く。
- **steering を重みに取り込む（内在化）系統（2026-10-25 追記）**: 推論時の足し引きを重み側に移す研究が複数ある。いずれも heal（abliteration 後の能力回復）を直接扱う論文ではなく、heal への転用は推測である。
  - 一次等価性と post-block 位置: [[wiki/sources/weight-updates-as-activation-shifts-a-principled-framework-for-steering]] は、GLU への小摂動では活性 steering と重み更新の一次的な差が (ΔW_d)m の 1 項だけだと示し、スキップ接続後（post-block）を表現力の高い介入位置とする。全層ボトルネックアダプタ（学習 0.04%）で SFT との平均差は 0.2〜0.9 だった。理論は局所・一次近似に限られ、摂動が大きい編集には及ばない。また「どこに介入するか」と「どう介入するか」の効果は切り分けられていない。
  - 軸外を固定した再構成損失: [[wiki/sources/the-halt-vector-internalizing-a-causal-steering-intervention-for-efficient-reasoning]] は、DeepSeek-R1-Distill-Qwen-7B の層 18 の平均差分（halt vector）を、軸外次元を固定した全ベクトル再構成損失（attention-only LoRA・24 問・RL なし）で重みへ内在化し、5 ベンチで think 20〜24% 削減・精度維持を得た。スカラー射影を目標にすると軸外を壊し（最大 +43% 長・acc 0.57）、軸外保存ペナルティだけを足すと軸上の達成まで潰れた。検証は数学のみ。
  - 自己のステアリング済みコピーからの蒸留: [[wiki/sources/sensitivity-or-criterion-measuring-and-moving-when-language-models-act]] は、when-to-act の基準 τ をステアリングで動かしたモデル（自己のコピー）から LoRA 蒸留し、4 生徒で τ が行動側へ動く一方、感度は有意に変わらなかった。無作為方向では同じ効果が作れない。
  - 重み差分演算（contrastive weight steering）: [[wiki/sources/steering-language-models-with-weight-arithmetic]] は、D+ と D- で別々に微調整した重みの差を足し引きし、Qwen2.5-7B-Instruct の sycophancy・evil などで単層 activation steering より多くの設定で OOD に効くと報告する（主結果は図のみで数値表は無い）。GSM8K 微調整後の Llama-2-7b-chat の拒否回復では、拒否データ由来の差分加算が訓練時に拒否例を混ぜる方式と同程度に有効だった（図の目視）。差を取らない加算は能力を壊した。
  - ヌル空間制約でのコンパイル: [[wiki/sources/compiling-activation-steering-into-weights-via-null-space-constraints-for-stealthy-backdoors]]（攻撃側の論文）は、平均差分の応諾方向を down_proj の重みへ閉形式で書き込み、クリーン活性の左零空間への射影で通常入力への波及を抑える。Llama-3-8B-Instruct の StrongREJECT で ASRw 53.5 / ASRw/o 2.3、零空間制約を外すと ASRw/o 63.7（制約は成功率を払って局所性を買う）。
  - 粒度を変える例: [[wiki/sources/targeted-neuron-modulation-via-contrastive-pair-search]] は、拒否の差分を MLP ニューロン上位 0.1% の 0 倍化に落とし、instruct 8 モデルで拒否率を下げつつ MMLU は基準から 1 ポイント以内だった（キーワード分類器中心の評価）。
- **回転型（Angular / Selective Steering）**: [[wiki/sources/selective-steering-norm-preserving-control-through-discriminative-layer-selection]] は、ノルム保存の回転と、逆符号射影の層だけへの介入（Selective Steering）を提案する推論時介入（重みは更新しない）。8 モデルで HarmBench ASR は Qwen2.5-1.5B で 74.04%（SAS 13.46%、AAS 比では約 1.88 倍）。ただし変換式の違い（絶対角と相対回転）をノルム保存だけに帰属はできず、ablation は制御性のみを測り能力保持の寄与は分離していない。
- **アフィン型（ACE・MidSteer）**: [[wiki/sources/refusal-in-llms-is-an-affine-function]] の ACE は v′ = v − proj∥r(v) + proj∥r(r⁻) + αr で CAA と方向除去を統一し、参照点を r⁻ に置く（α=0 で負例平均、α=1 で正例平均）。Llama 3 8B で CAA より標準化が良く、RWKV v5 では ablation 単独の崩壊を避けたが、結果は定性例と目視の曲線のみで、LEACE は逆効果だった。[[wiki/sources/midsteer-optimal-affine-framework-for-steering-generative-models]] の MidSteer は、標準化した活性では射影除去が LEACE の特殊例になることを証明し、ソース概念の交差共分散をターゲット概念へ写す閉形式（学習不要・重みへ畳み込み可）を導く。SDXL の horse→motorcycle で motorcycle prompt の CLIP score は vanilla 52.9 に対し 70.7 を保つ一方、Qwen2.5-14B の毒性切り替えでは MidSteer が最良ではない。
- **steering ベクトルの再最適化・安全劣化成分の除去**: [[wiki/sources/opium-mitigating-steering-externalities-and-over-refusal-via-dual-objective-latent-optimization]] の OPIUM は、有用側を元ベクトルで steering したモデル、有害側を unsteered モデルの下流表現に合わせる二目的 MSE（ノルム固定・32〜80 プロンプト・学習なし）でベクトルを再最適化する。Qwen2.5-7B の過剰拒否で CR 38.36→61.32、ASR 27.50（ベース 32.50）。Llama-3.1-8B は改善幅が小さく ASR は 15.31→20.31 に緩む。2 モデル・2 行動の小規模評価である。[[wiki/sources/safety-cost-of-steering-vectors-is-separable-and-reducible]] の CAST は、安全劣化を効果にほぼ寄与しない 1 方向とみなし、primal-dual 最適化（安全損失・効果 KL 制約・FRR 制約）で学習して射影除去する。α=1 の平均 ASR は Qwen-7B で 35.0→15.7%、既知の refusal 方向の除去では 33.6 にとどまった。
- **クラスタ化 OT ステアリングと量子化**: 2 クラスの平均差（DiM）にクラスタ間の最適輸送を足す方式（CHaRS）は、輸送計画によらずクラスタサイズ加重の変位平均が DiM に等しいため、DiM と異なり得るのはルーティング重みがクラスタサイズから離れる場合だけ（p.6, p.7）。INT8・NF4 量子化下の保持を Gemma-2-2B・Granite-3.1-2B の毒性低減で調べている。（[[wiki/sources/one-vector-or-many-clustered-optimal-transport-steering-under-quantization]]）

## Critiques

- **診断と制御の分離**: 診断に強い量（状態差の大きさ）と制御に強い量（符号付き PC1）は別で、片方の成功を他方の根拠にできない（上の attribution-blind-spot 論文）。また訓練露出の検出（メンバーシップ推論）には、この方向は効かなかった（AUC 0.505〜0.510）。
- **局所介入の位置依存**: ツール呼び出しベクトルの効果は層 24・予測位置という 1 点に強く依存する。全層・全位置に広げた同方向のアブレーションは効果が弱い。方向を見つけた設定（コーディング・動詞あり・単一ターン）を超える転移は論文内で確認されているが、他モデル・他タスクへの一般化は個別に確認が要る。
- **副作用の測定が論文ごとに違う**: ヘッド増幅では元の正答項目の劣化と MMLU の変化を別途測っているが、方向の足し引きの副作用の測り方は論文ごとに異なり、横断比較はできない。
- **因果の限定**: 方向が挙動を動かすことは示せても、モデルが通常その方向を使って決めている証拠とは別である（診断側の議論は [[wiki/concepts/activation-patching]] の限界の節を参照）。
- **埋め込んだ steering は後続 FT で失われうる（2026-10-25 追記）**: [[wiki/sources/does-fine-tuning-undo-activation-steering-behavioural-recovery-without-weight-edit-reversal]] は、重みに埋め込んだ拒否 ablation が全パラメータの OpenOrca SFT（拒否文約 0.1%）で効果の 69% を失う（P 平均 0.31）のに対し、hh-rlhf の PPO では 2% のみ（P 平均 0.98）だったと報告する（5 モデル 3B〜14B）。SFT と RLHF は別データなので、学習方式の優劣ではなくデータの逆圧の差と著者は読む。重み編集自体は戻らず（ρ は最大 0.0186、rev は最大 0.79%）、挙動と ρ の相関は r=+0.23（p=0.32）で、学習は編集を消さず迂回すると解釈される（機構は未特定）。再ステアリングと LoRA は未検証。モデル差も大きい（SOLAR-10.7B の P_sft は −0.04、Llama-3-8B は 0.56）。heal への含意は推測で、論文は heal を扱わない。
- **steering ベクトルは安全性を損なう**: [[wiki/sources/safety-cost-of-steering-vectors-is-separable-and-reducible]] は、ベクトルの安全劣化が分離可能な 1 方向で説明でき、既知の refusal 方向の除去だけでは戻らないと報告する（上の CAST）。[[wiki/sources/opium-mitigating-steering-externalities-and-over-refusal-via-dual-objective-latent-optimization]] も、過剰拒否と安全のトレードオフが残ることを示す（Qwen: ASR 14.06→27.50）。ただし OPIUM は本文の「常にベース ASR 以下」が付録表 2 の一部（Qwen 最終層）と食い違い、比較層の選択が結果を左右する。CAST も Table 2 と付録表の平均に不一致セルがある。
- **評価の落とし穴**: (1) 拒否率や ASR 単独は退化出力を誤判定する。[[wiki/sources/targeted-neuron-modulation-via-contrastive-pair-search]] では CAA の見かけの拒否率 100%（Qwen2.5-1.5B）が退化出力のキーワード誤判定で、[[wiki/sources/selective-steering-norm-preserving-control-through-discriminative-layer-selection]] では PolyGuard が劣化テキストを unsafe と判定して ASR が膨らんだ（Uniform で PolyGuard 0.981 対 HarmBench 0.308）。(2) [[wiki/sources/when-are-sparse-feature-interventions-actually-localized-matched-evaluation-for-sae-based-safety-control]] は、SAE 特徴 ablation の効率優位が全層密ベースラインに対しては +0.094〜+0.104（Gemma-2-9B）でも、同一層密・射影密に揃えると全 bin で反転する（最大 −0.286）ことを示し、比較対象の揃え方が結論を反転させると警告する。coherence gate・第 2 judge・能力 bootstrap の併用を提案し、ランダム SAE top1600 は jailbreak をほぼ起こさない（0.0146）のに GSM8K を 0.383 まで壊した。(3) [[wiki/sources/sensitivity-or-criterion-measuring-and-moving-when-language-models-act]] は、同程度の balanced accuracy（.65 と .64）でも感度と基準が別で逆の修正が要ると示す（gemma-2-9b と Phi-3.5-mini）。拒否・過剰拒否評価への転用は推測。精度は開始点が保守的なら上がり許容的なら下がる。
- **内在化の一般性の限界**: 内在化系の論文は検証範囲が狭い（halt vector は R1-Distill-Qwen-7B・数学のみ、ACE は拒否のみで集計表なし）。いずれも abliteration 後の heal は未検証で、本ページの heal への言及は推測である。


## 追記（2026-11-18）: 注入の層選択と加法ステアリングの限界

- **言い回しの因果的操作**: [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] は Gemma-2-9B-IT の層 20 で、有害 vs 通常の平均差（DoM）方向を自己参照プロンプトの残差に α ∈ {0.5, 1.0, 1.5, 2.0} で加えた。内容系の安全語彙は 100 トークンあたり 2.55 → 10.37（α=2.0）と用量に応じて増え、同じ大きさのランダム方向は 1.13〜2.16 にとどまった。拒否率は 0.80 以上のままで、変わったのは言い回し（[[wiki/concepts/refusal-register]]）。
- **層選択の実装上の注意**: 試した層 L ∈ {20, 25, 28, 31} のうち、係数を掃引しても出力が一貫したのは層 20 のみだった（層 31 は α=1.5 で出力の 100% が劣化）。Gemma-2-2B-IT では一貫して注入できる窓がさらに狭く（層 12 の α ∈ [0.5, 1.0] のみ）、小さなモデルほど活性の摂動を吸収する余裕が小さいと解釈されている。20 と 25 の間は未検証。
- **加法ステアリングは必要性の裏返しにならない**: [[wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training]] では、VL 軸の除去が空間タスクを選択的に壊すのに対し、同じ軸に沿った加法・乗算の正方向ステアリングや因果ハブへの注入は選択的な改善を生まなかった。除去後の rescue は、ランダム方向でも +6.8 ± 6.8 pp 回復するため方向特異性が示せていない。

## 追記（2026-11-21）: 画像生成モデルへの適用

- **DiT の画像側活性での DoM 方向**: [[wiki/sources/few-shot-visual-concept-extraction-for-steering-diffusion-transformers]] は、正例・負例プロンプト 5 組だけで DiT の画像側の中間活性から概念方向を取り出し、推論時に足して照明・天候・スタイル・色・顔属性などを連続的に動かす（学習不要）。画像全体に広がる概念は全トークンの平均差分、局所概念は SAM 3 のマスクで選んだトークンだけの平均差分（masked DoM）を使い、顔では LPIPS を 0.267 から 0.189 に下げた。FLUX.1-schnell で ΔVQA 0.32 と学習不要のベースライン（SAEdit 0.19・FluxSpace 0.17）より編集が強い一方、DINO・顔類似度の保存指標では劣る。4 ステップ蒸留版でも中間活性の方向で操作できる例でもある。
- **AR 画像生成での readability-steerability gap**: [[wiki/sources/locus-causal-support-windows-for-attribute-control-in-autoregressive-image-generation]] は、Janus-Pro で色の属性が潜在から読み取れても、画像トークン列の先頭（プレフィックス）に固定の色方向を足して矛盾するプロンプトを上書きできるのは 26.7% で、ランダム方向と同程度だったと報告する。同じ方向を全軌跡に掛けるとほぼすべて上書きできる。介入の効き目は層の深さだけでなく、デコードのどのステップに掛けるかで決まる。上の「診断と制御の分離」の画像版にあたる。
- **整合度に比例する有界な減算**: [[wiki/sources/counterfactual-feature-steering-for-adjacency-preserving-identity-unlearning]] の CFS は、SD 1.4 の CLIP テキストエンコーダ 9 層目の SAE 潜在で、全トークンに同じ強度を掛ける従来の SAE ステアリングの代わりに、トークンごとの対象方向への整合度 α_t だけを引く。強度 s∈[0,1] では retain 側の境界を越えず、整合度が 0 以下のトークンは変わらないことを命題として示す。固定強度の減算が「ある点を超えると急に出力が壊れる」問題への対処で、LLM の拒否方向除去とも比べられる（比較は Maintainer の整理）。

## 追記（2026-11-28）: 学習済み CoT Vector の異次元モデルへの射影転送

[[wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection]] は、教師で学習したタスクレベルの CoT Vector を線形プロジェクタ 1 枚（1.5B で 5.51M パラメータ）で残差次元の異なる Qwen2.5 系生徒へ写し、生徒の 1 ブロックへ加算する。両モデルは凍結し、生徒側は 200 例の最終回答だけで学習する。GSM8K/MATH で base 生徒は +10.37〜+21.98pt 改善する一方、強い 1.5B-Instruct 生徒はほぼ無変化。ablation ではランダム射影や直接学習が劣り、教師由来のベクトルが効くことを支持するが、MATH ではランダム射影も +4.55pt 出ており分離は完全でない。同一ファミリーのみの検証で、スケール選択に評価分割の一部を使う点に注意。

## Connections

- [[wiki/sources/few-shot-visual-concept-extraction-for-steering-diffusion-transformers]] — DiT 画像側活性の DoM / masked DoM による学習不要の視覚概念ステアリング
- [[wiki/sources/locus-causal-support-windows-for-attribute-control-in-autoregressive-image-generation]] — AR 画像生成の readability-steerability gap と属性別の介入窓
- [[wiki/sources/counterfactual-feature-steering-for-adjacency-preserving-identity-unlearning]] — SAE 潜在での整合度比例・有界な射影ステアリング（CFS）
- [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] — 層 20 の DoM 方向注入による拒否の言い回しの用量反応と、層・モデルサイズによる窓の違い
- [[wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training]] — 射影除去は選択的だが加法ステアリング・注入は選択的改善を生まない事例
- [[wiki/concepts/activation-patching]] — 診断側の手法。ステアリング方向の特定にも使われる
- [[wiki/concepts/difference-of-means]] — 平均差分で方向を作る基本形
- [[wiki/concepts/refusal-direction]] — 方向の足し引き／アブレーションで refusal を制御する先行系統
- [[wiki/concepts/linear-probe]] — 読み出しの診断。ステアリングは介入で因果を問う
- [[wiki/concepts/logit-lens]] — 層ごとの読み出し
- [[wiki/concepts/mixture-of-experts]] — ルーティング制御による挙動誘導（エージェント RL）は別の介入点の例
- [[wiki/sources/bridge-routing-heads-where-multilingual-multi-hop-reasoning-lives-in-llms]]
- [[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]]
- [[wiki/sources/the-attribution-blind-spot-layerwise-trajectory-diagnostics-for-source-reliance-in-retrieval-augmented-language-models]]
- [[wiki/sources/the-persona-hierarchy-model-understanding-contextual-generalization-in-fine-tuning-llms]]
- [[wiki/sources/erisforge-repo-analysis]] — ablation / addition 層による推論時介入の実装
- [[wiki/sources/failspy-abliterator-repo-analysis]] — フック版と一時重み書き換え版の比較
- [[wiki/sources/abliteratedoutthebox-repo-analysis]] — llama.cpp の層出力で、方向上の基準値を超えた分だけを引く推論時介入（ゲートが発火しなければ出力不変）
- [[wiki/sources/phantom-kv-repo-analysis]] — 活性の射影を使わず、学習した K/V バンクを文脈として接合する対照例（介入の座標を weight / activation / context で区別する）
- [[wiki/sources/does-fine-tuning-undo-activation-steering-behavioural-recovery-without-weight-edit-reversal]]
- [[wiki/sources/sensitivity-or-criterion-measuring-and-moving-when-language-models-act]]
- [[wiki/sources/the-halt-vector-internalizing-a-causal-steering-intervention-for-efficient-reasoning]]
- [[wiki/sources/midsteer-optimal-affine-framework-for-steering-generative-models]]
- [[wiki/sources/safety-cost-of-steering-vectors-is-separable-and-reducible]]
- [[wiki/sources/opium-mitigating-steering-externalities-and-over-refusal-via-dual-objective-latent-optimization]]
- [[wiki/sources/selective-steering-norm-preserving-control-through-discriminative-layer-selection]]
- [[wiki/sources/refusal-in-llms-is-an-affine-function]]
- [[wiki/sources/when-are-sparse-feature-interventions-actually-localized-matched-evaluation-for-sae-based-safety-control]]
- [[wiki/sources/weight-updates-as-activation-shifts-a-principled-framework-for-steering]]
- [[wiki/sources/steering-language-models-with-weight-arithmetic]]
- [[wiki/sources/compiling-activation-steering-into-weights-via-null-space-constraints-for-stealthy-backdoors]]
- [[wiki/sources/targeted-neuron-modulation-via-contrastive-pair-search]]
- [[wiki/concepts/directional-ablation]] — 拒否方向の除去手法と変種
- [[wiki/concepts/concept-erasure]] — 表現から概念を消し他の情報を保つ操作（LEACE・INLP・ACE・MidSteer・MANCE）。方向除去はその一種
- [[wiki/concepts/healing]] — 除去後の能力回復（heal）。後続学習で拒否が戻る証拠と評価の落とし穴
- [[wiki/sources/one-vector-or-many-clustered-optimal-transport-steering-under-quantization]] — クラスタ化 OT と量子化下の DiM 等価性
- [[wiki/concepts/platonic-representation-hypothesis]] — 表現の線形性・収束の議論
- [[wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination]] — アドレスで発火を制御する条件付きの対ベクトル（v+/v-）をメモリとして使う。ステアリング単独では事実を運べず（clean use 1.7%）、Text とのゲート併用が前提（2026-11-28 追記）
- [[wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection]] — CoT Vector の線形射影による異次元モデルへの転送（Qwen2.5 系・200 例）
