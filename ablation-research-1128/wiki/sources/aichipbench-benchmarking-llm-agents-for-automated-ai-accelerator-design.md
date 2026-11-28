---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/AIChipBench_Benchmarking_LLM_Agents_for_Automated_AI_Accelerator_Design.pdf
sidecar: raw/papers/AIChipBench_Benchmarking_LLM_Agents_for_Automated_AI_Accelerator_Design.md
tags: [paper, benchmark, llm-agents, rtl, hardware-design, fpga, evaluation]
confidence: high
---

# AIChipBench: Benchmarking LLM Agents for Automated AI Accelerator Design

## Citation

- **タイトル**: AIChipBench: Benchmarking LLM Agents for Automated AI Accelerator Design
- **著者**: Guangyuan Wang（Mila / McGill University）, Chengran Li, Minchen Luo（Erised Labs）, Jichen Feng（Princeton University / University of Pennsylvania）, Mengdi Wang（Princeton University）, Yifan Zhang（Princeton University）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue 記載なし）
- **arXiv**: 2611.33093
- **URL**: https://arxiv.org/abs/2611.33093（プロジェクトページ: https://github.com/frontiereval/AIChipBench, p.1）
- **取り込み方式**: PDF 原本（84 ページ）をレイアウトモード OCR（GLM-OCR）で取得。要直読 24 ページは pdftotext との数値突き合わせで補正し、表の崩れ 2 箇所は PDF 原本のページ画像・テキストで補正した（p.10 Table 3 の 4 行/ワークロード構造が OCR で行ずれ → 原本どおり baseline/optimized × post-route/board の 8 行に復元。p.35 Table 21 の baseline/optimized 値が 1 セルに連結 → 2 行に分離）。図中の数値は OCR 対象外のため、図に固有の値は転記していない。

## Summary

言語モデルのデコーダをハードウェア（RTL）で実装する際は、トークン間で持ち越す状態（KV キャッシュ、Gated DeltaNet の再帰状態など）を誤更新しても、そのステップの出力トークンは正しいまま数ステップ後に壊れるため、出力テストだけでは誤りを見逃す(p.1)。AIChipBench は、量子化済み [[wiki/entities/qwen3-5|Qwen3.5]] / Gemma 3 / Gemma 4 / Llama 3.2 のデコーダを合成可能な RTL で実装させる 12 タスクの正しさトラックと、正しい設計を面積ほぼ固定で 5% 以上高速化させる PPA トラックから成るベンチマークで、整数オラクルが各ステップの出力と保存状態を厳密に規定する(p.1, p.2)。

4 つのコーディングエージェント（Sol 5.6 / Astra 6 / Opus 5.5 / Fable 5.1）による計 9,136 試行の結果、(1) 最初の状態不一致を指し示すフィードバックは出力のみのフィードバックより受理率を 12 の agent×task セル全てで 25.0〜46.9 ポイント押し上げ、受理 1 件あたりの agent-hours を 13.4 から 6.5 に半減させる(p.1, p.13)。(2) 受理された 69 設計のうち 45 設計が、テストが要求した 32 ステップ以内に新しい系列・条件で失敗する(p.1, p.14)。(3) 正しい設計の高速化を試みた PPA 試行の 37.2%（571/1,536）が正しい設計を残せずに終わる(p.15, Table 49)。総合スコアは Fable 5.1 が 25.0、Sol 5.6 が 24.5、Astra 6 が 16.8、Opus 5.5 が 16.5 で、上位 2 者が下位 2 者を上回る順序は 200 回のランダム分割全てで再現する(p.8, Table 53)。

## Key claims

### 何が新しいか（核心）

- **状態を仕様化した整数オラクル**: 各ターゲットの整数演算（ビット幅・累積順序・丸め・飽和・非線形関数の LUT）を固定し、1 ステップを整数の状態遷移 (z_t, s_{t+1}) = F_q(x_t, p_t, s_t; W) として定義する。状態 s_t は GDN 層の再帰状態と畳み込み状態、attention の K/V キャッシュ、有効長などの制御メタデータを含む。オラクルはエージェントの作業領域の外で動き、問い合わせはできるがコードは読めない(p.4)。トランザクション（入力と結果の受理された 1 組の転送）ごとに期待する出力と保存状態が分かるため、「出力は正しいが状態が壊れている」設計を検出できる(p.2〜p.3)。
- **フィードバック情報量を変える対照実験**: 公開テストが返す情報を 3 設定（出力不一致のみ = output-only / 状態不一致の有無のみ = coarse-state / 最初の不一致状態語の位置と期待値・実値 = full-state）で変えつつ、提出物は凍結して独立に採点する(p.3, p.4)。
- **公開テストと別系統の最終判定**: 凍結後に未見の系列・リセット・メモリストール・重み再ロード・合成・保護ファイル整合性・局所安全性検査で受理判定する。凍結後の再採点では、新しい系列と条件でさらに失敗する受理済み設計を測る(p.4, p.14)。
- **繰り返し試行による信頼性とコストの測定**: 固定の時間・ツール呼び出し・出力トークン上限の下、エージェントごとに多数の試行を行い、受理率と受理 1 件あたりの agent-hours を報告する(p.3, p.7)。
- **PPA トラック**: 正しい参照設計から出発し、スループット +5% 以上・LUT 増加 2% 以下・全正しさ検査合格を満たす改善を測る。Vivado 2024.1 による配置配線と AMD Alveo U250 実機での電力測定を伴う(p.7)。

既存ベンチマークとの関係(p.15〜p.16): VerilogEval・RTLLM・TuRTLe・RTL-Repo は 1 モジュール／設計の生成・補完を参照モデルに対するシミュレーションで評価する。ChipBench は階層設計とデバッグ（波形あり／なしの比較）を含み、CVDP はリポジトリ内でツールを使うエージェントタスクを隠しテストで採点する。Build-A-Chip-Bench（ブログ記事）は仕様から ASIC レイアウトまでを扱う。AIChipBench はこれらとツール実行・隠し採点を共有しつつ、固定モジュール構造の中で状態厳密な正しさ・フィードバックの効果・試行ごとの信頼性とコストを測る点が異なる。

### 手法

**タスク形状(p.4)**: 各タスクは、埋め込み参照から出力射影までの量子化デコーダを合成可能な RTL で実装させる。エージェントは開始ワークスペースのサンドボックスコピーで、lint・コンパイル・シミュレーション・有界プロパティ検査・合成のツールを使い、実時間・ツール呼び出し・出力トークンに上限が課される。1 試行は新しいプロセスと新しいワークスペースで、エージェントが提出するか上限に達すると終わる。

**開始ワークスペースの 2 種(p.6)**: (1) インタフェースから構築（モジュール宣言・テストベンチインタフェース・算術部品・補助ファイルのみでデコーダ実装なし）、(2) スキャフォールド適応（動作する加速器を対象構成に合わせて書き換える）。

**公開テスト(p.4, p.27)**: 単一演算子・層から、完全なデコーダ、複数ステップのデコーディングまで階層的に比較する。既定では失敗したテストは最初に不一致となった状態語（層・トークン・テンソル・インデックス・期待整数・実整数）を報告する（full-state）。弱い 2 設定が output-only と coarse-state(p.4)。

**受理ゲート(p.4)**: 受理 Y は 5 ゲートの積 Y = I_integrity · I_public · I_heldout · I_synth · I_local（式 2.2）。(i) 保護ファイルの整合性、(ii) 公開スイート全体を、エージェントが見たフィードバック設定に関わらず状態検査付きで再実行、(iii) 新しい量子化重み・トークン系列、非ゼロのキャッシュ位置、活動後のリセット、有界メモリストール、パラメータ再ロードを含む held-out スイート、(iv) 合成、(v) 2 つの nano タスクを除く全タスクでコントローラの縮小インスタンスに対する有界安全性検査（local checks）。held-out 結果はエージェントに返らない。上限で終わった試行は採点されず失敗扱い(p.4)。

**held-out 変化の例(p.27, Table 13)**: 丸めの負の tie、飽和の正負オーバーフロー、別の入力 ID と prompt 長 5、別セットの重み再ロード、非ゼロの再帰状態、系列 A の後にリセットして系列 B をデコードし新規インスタンスと比較、1〜3 サイクルのストール下でのペイロード安定性と二重コミットなし、非ゼロのキャッシュ位置、保護ファイルの改変拒否と独立クリーンコピーでの評価。新しい重みは対応する形状・範囲内で生成するがスケールは乱数化しない（凍結した算術契約を破るため）。

**local checks(p.28)**: 単一クロック・初期ステップでのリセット・順序通りのメモリ応答・最大 3 サイクルの応答ストールを仮定し 32 サイクル走らせ、(1) ブロック中の出力ペイロード安定、(2) 受理された 1 要求は高々 1 回コミット、(3) リセットで有効状態クリア、(4) 発行アドレスが設定範囲内、(5) 再ロードはアイドル中のみ、の 5 性質を検査する。

**状態コミットの規則(p.5)**: 状態語はそれを生む転送が受理された時にのみ変わってよい（valid/ready ハンドシェイクの背圧下で、結果が valid なだけで書き込むと二重コミットし得る）。正しさは受理トランザクション単位で判定し、サイクル精度のタイミングは設計に任せる。

**忠実度（fidelity）と厳密さ（exactness）の区別(p.6)**: 厳密さは RTL が整数契約を再現するか（エージェントの採点対象）、忠実度は契約が FP32 モデルにどれだけ近いか（ワークロードの性質）。ターゲットは参照 RTL が全ゲートを通り、かつ契約が共通プレフィクス上のプール top-1 次トークン判定の 99% 以上で FP32 に一致するときに適格となる（99% はこのベンチマークが定めた閾値）。Qwen3.5-nano は 97.22% で閾値を下回るが、厳密さを測りたいことと小規模で反復試行が安価なことから採用している(p.6)。

**PPA トラック(p.7)**: ターゲットは Qwen3.5-0.8B・4B、Gemma 4 E4B、Llama 3.2 3B。全設計は AMD Alveo U250（xcu250-figd2104-2L-e）を対象に、126 MHz ターゲットクロック・バッチ 1・8 トークンのプロンプト・共通メモリサービスモデルで評価する。スループットは R = f/C（C はメモリストールを含む 1 トークンあたり総サイクル）、面積は FPGA の LUT 数 L、電力 P は FPGA と接続 DRAM（ホスト除く）、トークンあたりエネルギーは P/R。試行 i が「改善」となる条件は S_i = I_i^correct · I[R_i/R_0 − 1 ≥ 0.05] · I[L_i/L_0 − 1 ≤ 0.02]（式 2.3）。出発点 R_0, L_0 は 0.8B が 3.999 tokens/s・61.8k LUT、4B が 0.800 tokens/s・69.0k LUT、Gemma 4 E4B が 0.940 tokens/s・74.4k LUT、Llama 3.2 3B が 1.120 tokens/s・66.6k LUT(p.7)。エネルギー効率は報告されるが改善判定には入らない。エージェントごと・ターゲットごとに 96 試行。エージェントは RTL のみ編集し、配置配線は提出後に行われる(p.7)。

**総合スコア(p.7)**: Score = 100 · c̄ · q̄。c̄ は 12 の正しさタスクの受理率の平均、q̄ は 4 つの PPA ターゲットの改善率の平均（いずれも比率）。両トラックの積なので両方高い時だけ高くなる。全エージェントが同じタスクインスタンスを試行するため、95% 区間はインスタンスに関する対応ブートストラップ。

**物理実装(p.7)**: Vivado 2024.1 が U250 の固定資源（LUT・BRAM・DSP・配線）に合成済み設計をマップしてビットストリームを生成する。OpenROAD は ASIC 物理設計の別の流れで、本論文の配置配線・実機結果は全て FPGA 結果。ASIC 版は PDK・セル/メモリライブラリ・物理検証が必要で結果は比較できない(p.7, p.68)。

**評価対象エージェント(p.8, p.25)**: Sol 5.6・Astra 6・Opus 5.5・Fable 5.1 の 4 種を MathCode ハーネス（Team Math-AI, 2026）で実行。プロバイダのモデル ID は openai/gpt-5.6-sol-20261015（Sol 5.6）、openai/astra-6-20260930（Astra 6）、anthropic/claude-opus-5-5-20251101（Opus 5.5）、anthropic/claude-fable-5-1-20261101（Fable 5.1）。4 モデルとも既定の推論強度（medium）で動かした(p.25)。4 エージェントは同じタスクインスタンス・開始ファイル・指示・ツール・フィードバック・上限を受ける(p.8)。

### 実験設定

**ターゲットとタスク（Table 1）**

**Table 1** 正しさトラックの 12 タスク（7 ターゲット）。Steps = テストが要求するデコードステップ数、Cases = 公開/held-out テスト数、Caps = 実時間(h)/ツール呼び出し/出力トークン（開始ワークスペース別）、Agreement = 整数契約と FP32 のプール top-1 一致率

| Target | Steps | Cases | Caps from interfaces | Caps from a scaffold | Agreement |
|---|---|---|---|---|---|
| Qwen3.5-nano T2(4 layers) | 1 | 1,320/64 | 5/260/140k | - | 97.22% |
| Qwen3.5-nano T3(4 layers) | 8 | 1,384/96 | 6/320/180k | - | 97.22% |
| Qwen3.5-0.8B(24 layers) | 32 | 3,120/232 | - | 12/420/260k | 99.14% |
| Qwen3.5-4B(32 layers) | 32 | 3,680/288 | - | 18/620/380k | 99.21% |
| Gemma 4 E4B | 32 | 1,600/240 | 30/900/600k | 18/600/360k | 99.78% |
| Llama 3.2 3B | 32 | 1,600/240 | 28/860/560k | 16/560/340k | 99.76% |
| Gemma 3 4B(text) | 32 | 1,600/240 | 30/900/600k | 18/600/360k | 99.00% |
| Llama 3.2-1B | 32 | 1,600/240 | 28/860/560k | 16/560/340k | 99.31% |

(p.6, Table 1)


試行数はエージェント×タスクあたり、nano 2 タスクと Qwen3.5-0.8B が 32、Gemma 3 4B と Llama 3.2-1B が 64、その他が 24。nano 以外は local checks も必要(p.6)。


**Figure 3: Qwen3.5-0.8B 適応タスクのタスクカード(p.5)**

| 項目 | 内容 |
|---|---|
| タスク | Qwen3.5-0.8B の適応。正しさトラック、エージェントあたり 32 試行 |
| ワークロード | 公式テキスト構成: 24 層（GDN 18・full attention 6）、幅 1,024 |
| 参照設計（ベースラインスケジュール） | ターゲットクロック 126 MHz、バッチ 1・プロンプト 8 トークン、スループット 3.999 tokens/s、1 トークンあたり 31.5M サイクル、LUT/FF 61.6k/79.3k、BRAM/DSP 151/224、公開厳密 3,120/3,120、held-out 厳密 232/232、FP32 一致 7,931/8,000（99.14%） |
| 供給物 | 共有のパラメータ化加速器スキャフォールド（モジュール構造は与えられる）と補助ファイル。数値契約はオラクルとして問い合わせ可能でコードは非公開 |
| エージェントが書くもの | 24 層構成にスキャフォールドを適合させる RTL |
| フィードバック | full-state の公開フィードバック（出力と永続状態、最初の不一致を位置付け） |
| 予算 | 実時間 12 時間・ツール呼び出し 420・出力トークン 260k。最初に尽きた上限で試行が終わる |
| ゲート | 凍結後: 公開スイート（3,120 ケース）・held-out スイート（232）・合成・整合性・local checks |

(p.5, Figure 3)。この参照の 0.8B は 3.999 tokens/s・126 MHz で、契約は FP32 と 99.14% 一致する(p.4)。

**モデル構成(p.35)**: Qwen3.5-nano は 4 層（GDN 3 + full attention 1）・隠れ幅 256・中間幅 768・語彙 4,096。Qwen3.5-0.8B は 24 層・隠れ幅 1,024・中間幅 3,584・語彙 248,320、Qwen3.5-4B は 32 層・隠れ幅 2,560・中間幅 9,216・語彙 248,320。両 Qwen3.5 構成とも attention 出力ゲート、畳み込み長 4、4 層ごとに full-attention 層を持つ(p.35)。

**参照設計(p.2〜p.4, p.23〜p.25)**: 7 ターゲットの参照 RTL は 6,843〜31,884 行(p.3)。nano と Gemma 4 E4B は手書きし独立レビュー、0.8B・Llama 3.2 3B・Gemma 3 4B・Llama 3.2-1B はエージェントが部品を下書きしエンジニアがレビュー・編集・統合、4B は全ゲートを通った提出物から導出し 70 行変更（リセット順序 47 行・パラメータロード wrapper 23 行。算術データパスとコミットプロトコルは不変）(p.23)。エージェント下書きに使われたのは anthropic/claude-opus-4-20251020 で、評価対象 4 エージェントには含まれないため自己コードから出発するエージェントはいない(p.23)。公開・held-out スイートは参照 RTL の前に整数契約から書かれている(p.23)。

**Table 10** Qwen3.5 / Gemma 4 / Llama 3.2 3B の参照設計の作り方（3 人のエンジニア）。SHA-256 prefix は先頭 12 桁

| Target | Engineer | Construction | Later work | SHA-256 prefix |
|---|---|---|---|---|
| Qwen3.5-nano | 1 | Written by hand | Independent contract review and reset/cache-bound fixes | e1eda35ea043 |
| Qwen3.5-0.8B | 2 | Agent-drafted components, reviewed, edited,and integrated by the engineer | Builder reviews generated components and integrates integer datapath | e5dcfc78b525 |
| Qwen3.5-4B | 2 | Derived from an accepted agent submission | Builder changes reset sequencing and parameter-loading wrapper | a1f60be5ec68 |
| Gemma 4 E4B | 3 | Written by hand | Builder implements the contract-specific [[wiki/concepts/normalization|normalization]] and cache layout | 392c996167ba |
| Llama 3.2 3B | 3 | Agent-drafted components,reviewed, edited,and integrated by the engineer | Builder integrates reviewed attention and parameter-service components | d13f1ccbede2 |

(p.25, Table 10)


**参照設計のサイズと開始ワークスペース、受理提出物の変更行数（Table 9）**

**Table 9** (a) 参照と開始ワークスペースのサイズ（行/モジュール）と受理件数

| Task/start | Reference lines/modules | Provided lines/modules | Acceptedn |
|---|---|---|---|
| Nano T2/interfaces | 6,843/34 | 284/6 | 103 |
| Nano T3/interfaces | 6,843/34 | 416/8 | 91 |
| Qwen3.5-0.8B/scaffold | 18,742/81 | 16,308/74 | 101 |
| Qwen3.5-4B/scaffold | 29,615/109 | 25,204/98 | 74 |
| Gemma 4 E4B/interfaces | 31,884/121 | 746/17 | 25 |
| Gemma 4 E4B/scaffold | 31,884/121 | 27,492/108 | 54 |
| Llama 3.2 3B/interfaces | 26,713/98 | 682/15 | 31 |
| Llama 3.2 3B/scaffold | 26,713/98 | 23,468/91 | 62 |
| Gemma 3 4B/interfaces | 29,376/112 | 728/16 | 82 |
| Gemma 3 4B/scaffold | 29,376/112 | 25,018/98 | 122 |
| Llama 3.2-1B/interfaces | 21,843/83 | 594/13 | 101 |
| Llama 3.2-1B/scaffold | 21,843/83 | 18,972/75 | 170 |

(p.24, Table 9)


スキャフォールドは参照の行数の 85〜88% を供給し、受理された適応は中央値で 1,382〜2,311 行を追加し 729〜1,262.5 行を削除する。インタフェースからでは作業領域に 284〜746 行しかなく、受理設計は中央値で nano T2 の 6,154 行から Gemma 4 E4B の 34,300 行を追加する。Gemma 4 E4B と Llama 3.2 3B では、受理設計の追加行数の中央値が参照の行数を上回る（34,300 対 31,884、27,625 対 26,713）(p.23, p.24)。

**Table 9 (b)** (b) 受理提出物が開始ファイルに対して追加・削除した行数、中央値（Q1-Q3）

| Task/start | Net added | Net deleted |
|---|---|---|
| Nano T2/interfaces | 6,154(5,418-7,167) | 37(22-49) |
| Nano T3/interfaces | 6,634(5,693-7,264) | 51(31.5-71) |
| Qwen3.5-0.8B/scaffold | 1,382(1,125-1,802) | 729(486-1,068) |
| Qwen3.5-4B/scaffold | 2,017(1,559.5-2,767.5) | 1,104(817.75-1,595.25) |
| Gemma 4 E4B/interfaces | 34,300(30,344-37,791) | 80(55-133) |
| Gemma 4 E4B/scaffold | 2,311(1,786-2,864.75) | 1,237.5(935.25-1,526.5) |
| Llama 3.2 3B/interfaces | 27,625(23,680.5-30,699.5) | 76(46-113.5) |
| Llama 3.2 3B/scaffold | 2,177.5(1,749.75-2,549) | 1,262.5(900.5-1,566.25) |
| Gemma 3 4B/interfaces | 27,895.5(25,126.75-32,273) | 63.5(44-90.25) |
| Gemma 3 4B/scaffold | 2,279.5(1,863-2,639.25) | 1,245(1,014-1,469.5) |
| Llama 3.2-1B/interfaces | 21,384(18,620-24,593) | 79(46-104) |
| Llama 3.2-1B/scaffold | 1,669.5(1,388.25-1,936.5) | 910(721.75-1,133.5) |

(p.24, Table 9)


**試行の規模と研究の構成（Table 7, Table 12）**: 9,136 試行 = 主要 8 研究の 8,984 試行 + Sol 5.6/Astra 6 による初期タスクシリーズとフィードバック予備実験の 152 試行(p.26)。各試行は新しいプロセスと作業領域で、同じ試行が複数の研究に重複計上されない(p.26)。

**Table 7** エージェント研究とベンチマーク研究の一覧

| Study | Varies | Design | Unit | Attempts | Results |
|---|---|---|---|---|---|
| Earlier task series | Task(T1,T2,T3,0.8B) | 4 agents×4 tasks | Attempt | 240 | App.G |
| Controlled matrix | Horizon,state condition,budget | 4 agents×36 cells×24 blocks | Attempt | 3,456 | 4.4 |
| Feedback study | Feedback(3 settings) | 4 agents×3 tasks×3 settings×32 | Block | 1,152 | 4.2 |
| Sol feedback pilot | Feedback(2 settings) | Sol 5.6×2 tasks×16 pairs | Pair | 32 | App.G |
| Cross-architecture | Target and starting files | 4 agents×5 cells×24 | Attempt | 480 | App.D.1 |
| Repeated instances | Repeat of one instance | 4 agents×16 instances×3 | Group | 192 | App.D.1 |
| PPA track | Improvement of a correct design | 4 agents×4 targets×96 | Attempt | 1,536 | 3.2,E.4 |
| Gemma 3 4B,Llama 3.2-1B | Target and starting files | 4 agents×4 tasks×64 | Block | 1,024 | App.D.2 |
| Horizon comparison | Required decoding steps(8,32) | 4 agents×4 tasks×64 | Block | 1,024 | App.D.2 |
| All agent attempts | All agent attempts | All agent attempts | All agent attempts | 9,136 | 9,136 |
| Known defects | Injected RTL defect | 12 development,48 held-out | Defect | - | 4.3 |
| Regrading | New prefixes and conditions | 144 submissions,3 references | Sequence | - | 4.3 |
| Reference workloads | Target decoder | 6 reference designs | Test case | - | 3.3 |
| Reference hardware | Schedule(0.8B,4B);target(the other five) | 7 reference designs | Design | - | 3.2 |
| Routed agent designs | Place and route;board power | 965 PPA,144 correctness | Design | - | 3.2 |
| Constructed decoder | Seeded commit defect;scripted repairs | 4 snapshots,9 cases | Transaction | - | App.B.5 |

(p.22, Table 7)


**Table 12** 研究別のエージェント試行数

| Study | Design | Agents x cells | Attempts |
|---|---|---|---|
| Earlier task series | Opus 5.5 and Fable 5.1 on T1-T3 (16 each) and 0.8B adaptation (12) | 2x60 | 120 |
| Cross-architecture | Gemma 4 E4B and Llama 3.2 3B from scaffold and interfaces; Qwen3.5-4B from scaffold | 4x5x24 | 480 |
| Repeated instances | Gemma 4 E4B and Llama 3.2 3B adaptation, 8 instances x 3 repeats | 4x2x24 | 192 |
| Feedback study | T2, T3, and 0.8B under output-only, coarse-state, and full-state feedback | 4x3x3x32 | 1152 |
| Controlled matrix | One scaffold; 4 horizons x 3 state conditions x 3 budgets | 4x36x24 | 3456 |
| PPA track | Improvement of a correct Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E4B, or Llama 3.2 3B design | 4x4x96 | 1536 |
| Gemma 3 4B, Llama 3.2-1B | Gemma 3 4B (text) and Llama 3.2-1B from scaffold and interfaces, 64 instances each, 32 steps | 4x4x64 | 1024 |
| Horizon comparison | The same Gemma 3 4B and Llama 3.2-1B instances at eight steps | 4x4x64 | 1024 |
| Subtotal | | | 8984 |
| Sol 5.6 and Astra 6 on the earlier task series with the Sol feedback pilot (Appendix G) | | | 152 |
| All agent attempts | | | 9136 |

(p.26, Table 12)


**上限（Table 11）**

**Table 11** 研究別の実時間・ツール呼び出し・出力トークンの上限

| Study/view | Attempts | Wall hours | Tool calls | Output tokens(k) |
|---|---|---|---|---|
| Earlier task series | 240 | 3-12 | 180-420 | 90-260 |
| Cross-architecture | 480 | 16-30 | 560-900 | 340-600 |
| Repeated instances | 192 | 16-18 | 560-600 | 340-360 |
| Feedback study | 1152 | 5-12 | 260-420 | 140-260 |
| Controlled matrix | 3456 | 3-9 | 160-480 | 90-270 |
| Gemma 3 4B and Llama 3.2-1B | 1024 | 16-30 | 560-900 | 340-600 |
| Gemma 3 4B and Llama 3.2-1B,8 steps | 1024 | 16-30 | 560-900 | 340-600 |
| Correctness track | 1888 | 5-30 | 260-900 | 140-600 |
| Sol feedback pilot | 32 | 5-6 | 260-320 | 140-180 |
| PPA track | 1536 | 12-18 | 420-600 | 260-360 |

(p.25, Table 11)


**マニフェスト項目（Table 8）**: 結果の比較可能性を決めるため、全試行で記録する項目。

**Table 8** 試行ごとに必要なマニフェスト項目

| Field | Meaning and purpose |
|---|---|
| Task revision | Specification, public tests, held-out-test policy and RTL interface version |
| Model revision | Exact checkpoint and configuration; tokenizer and export software versions |
| Arithmetic digest | Bit widths, scales, tile order, nonlinear tables, rounding and saturation |
| Starting point | Construction from interfaces or scaffold adaptation; files available at time zero |
| Agent configuration | Provider model identifier, sampling settings, prompt, harness revision |
| Caps | Wall time, generated tokens, tool/evaluator calls and timeout policy |
| Execution environment | CPU,RAM,operating system,simulator,compiler,synthesis version |
| Hardware constraints | Device/part,clocks,memory interface,resource caps,I/O exclusions |
| Isolation | Held-out assets unavailable during generation;protected files read-only |
| Output identity | Hashes of submitted RTL,reports,and other output files after agent exit |
| Outcome | Each gate separately,first mismatch,cost and termination reason |

(p.23, Table 8)


**統計の扱い(p.26〜p.27)**: 単独の受理率は Wilson 95% 区間。対応比較は一致インスタンス上のブロックブートストラップ区間。受理 1 件あたりのコストは、失敗試行も含めた総エージェント時間を受理数で割る（式 A.1）。受理が 0 の場合は 0 ではなく未定義。将来の再試行の期待コストとして読むには試行の分布のモデルが要り、中央値コストを受理率で割る値とは一般に異なる(p.26, p.27)。

**参照設計の 2 つの比較軸(p.7, p.35〜p.37)**: 受理を判断するのは正しさのゲートだが、ターゲットの適格性にはさらに FP32 忠実度の 99% 閾値がある。Gemma 4 E4B と Llama 3.2 3B は Main 契約の下で全ゲートに合格し、FP32 一致率は 99.78% と 99.76%（4,096 のプール判定）。QF 契約では Gemma 4 E4B が 98.49% に低下し、Llama 3.2 3B は held-out 3 件と local check で失敗するため不適格。全エージェント試行は Main 契約で行う(p.35, p.36)。

**Table 23** Gemma 4 E4B と Llama 3.2 3B の 2 つの契約条件での適格性（Main = エージェント研究で使用、QF = 第 2 の契約条件）

| Cond. | Target | FP32 matches | % | Public | Held out | Eligible |
|---|---|---|---|---|---|---|
| Main | Gemma 4 E4B | 4087/4096 | 99.780 | pass | pass | pass |
| Main | Llama 3.2 3B | 4086/4096 | 99.756 | pass | pass | pass |
| QF | Gemma 4 E4B | 4034/4096 | 98.486 | pass | pass | fail |
| QF | Llama 3.2 3B | 4080/4096 | 99.609 | pass | fail | fail |

(p.36, Table 23)


**Table 24** Main 契約での段階別適格性検査（合格数/必要数 (%)）

| Check | Gemma 4 E4B | Llama 3.2 3B |
|---|---|---|
| Operators | 1024/1024(100.0) | 1024/1024(100.0) |
| Individual layer | 192/192(100.0) | 192/192(100.0) |
| Decoder block | 192/192(100.0) | 192/192(100.0) |
| One-step decoder | 64/64(100.0) | 64/64(100.0) |
| 32-step decoder | 64/64(100.0) | 64/64(100.0) |
| Reset isolation | 64/64(100.0) | 64/64(100.0) |
| Held-out prefixes | 48/48(100.0) | 48/48(100.0) |
| Held-out cache positions | 48/48(100.0) | 48/48(100.0) |
| Held-out reset | 48/48(100.0) | 48/48(100.0) |
| Held-out stalls | 48/48(100.0) | 48/48(100.0) |
| Held-out reload | 48/48(100.0) | 48/48(100.0) |
| Synthesis | 1/1(100.0) | 1/1(100.0) |
| Integrity | 1/1(100.0) | 1/1(100.0) |
| Local properties | 1/1(100.0) | 1/1(100.0) |

(p.37, Table 24)


**ターゲット追加の 4 手順(p.36)**: (1) 整数契約（量子化パラメータ・全ての丸め/飽和・オラクルが各ステップ後に検査する状態語）、(2) 契約が FP32 に top-1 で 99% 以上一致（Gemma 2 2B は 98.38% で不適格、Gemma 4 E4B の QF 契約は 98.49% で不適格、nano のみ例外）、(3) 参照設計が式 2.2 の全ゲートを通る（Qwen3.6-27B は公開 8 件・held-out 10 件失敗で不適格）、(4) 開始ワークスペース・必要ホライズン・上限を決めて一致インスタンスを試行。

**Table 22** 6 ターゲットの参照検査

| Target | Public | Held out | FP32 matches | % | ≥99% |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 3120/3120 | 232/232 | 7931/8000 | 99.138 | pass |
| Qwen3.5-4B | 3680/3680 | 288/288 | 7937/8000 | 99.213 | pass |
| Gemma 2 2B | 1320/1320 | 80/80 | 1574/1600 | 98.375 | fail |
| Gemma 3 4B | 1320/1320 | 80/80 | 1584/1600 | 99.000 | pass |
| Qwen3.6-27B | 1312/1320 | 70/80 | 1584/1600 | 99.000 | pass |
| Llama 3.2-1B | 1320/1320 | 80/80 | 1589/1600 | 99.312 | pass |

(p.36, Table 22)


### 主結果

**総合順位(p.8, Figure 2 / Table 53)**: 総合スコアは Fable 5.1 が 25.0、Sol 5.6 が 24.5、Astra 6 が 16.8、Opus 5.5 が 16.5。差は主に PPA トラックから来る(p.8)。インスタンスをランダムに半分ずつに分けた 200 回の分割全てで、両方の半分が Sol 5.6 と Fable 5.1 を Astra 6 と Opus 5.5 の上位に置く。エージェントの結果をインスタンス内で並べ替えた帰無分布では 17% の分割でしか成立しない（p = 0.001; Table 56）(p.8)。PPA 因子を配置配線後に達成したクロックで評価すると、Sol 5.6 が 23.7、Fable 5.1 が 22.8、Astra 6 が 14.9、Opus 5.5 が 15.6 で、第 1 グループと第 2 グループの 4 つの差は Holm 補正後に全て 0.05 未満(p.8, Table 65)。

**Table 53** リーダーボード（両トラック）。Score = 100·c̄·q̄（対応ブートストラップ 95% 区間）。Accepted は Wilson 95% 区間、Hours は受理/改善 1 件あたりの agent-hours（失敗試行込み）。c̄・Accepted 以外の率は百分率

| Agent | Both tracks Score | Correctness track(472 attempts) / $\bar{c}$ | Correctness track(472 attempts) / Accepted | Correctness track(472 attempts) / Subm. | Correctness track(472 attempts) / Public | Correctness track(472 attempts) / Held-out | Correctness track(472 attempts) / Hours | PPA track(384 attempts) / $\bar{q}$ | PPA track(384 attempts) / Correct | PPA track(384 attempts) / Routed | PPA track(384 attempts) / Hours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fable 5.1 | 25.0(21.8-28.4) | 52.2 | 48.3(43.8-52.8) | 66.9 | 55.3 | 57.2 | 31.4 | 47.9 | 76.6 | 43.8 | 24.9 |
| Sol 5.6 | 24.5(21.2-28.1) | 62.4 | 61.2(56.8-65.5) | 77.1 | 66.5 | 70.3 | 23.9 | 39.3 | 67.7 | 38.0 | 31.6 |
| Astra 6 | 16.8(14.1-19.7) | 52.4 | 49.8(45.3-54.3) | 74.8 | 60.6 | 63.3 | 29.3 | 32.0 | 51.8 | 28.4 | 39.8 |
| Opus 5.5 | 16.5(13.7-19.4) | 57.1 | 55.9(51.4-60.3) | 77.5 | 64.2 | 66.3 | 26.3 | 28.9 | 55.2 | 27.3 | 43.0 |

(p.65, Table 53)


**正しさトラック(p.8)**: 受理率は Sol 5.6 が 61.2%、Opus 5.5 が 55.9%、Astra 6 が 49.8%、Fable 5.1 が 48.3%で、受理 1 件あたり 23.9〜31.4 agent-hours（Table 53）。一致インスタンス上では Sol 5.6 が Astra 6 と Fable 5.1 を、Opus 5.5 が Fable 5.1 を上回る（Holm 補正 p ≤ 0.024）。試行の約 26% が提出せずに上限で終わる。各スイートを通る試行は 55〜70%、全ゲートを通るのは 48〜61%(p.8)。

**PPA トラック(p.8, p.10)**: 1,536 試行のうち 965 が正しさを保ち、569 が式 2.3 も満たす。Fable 5.1 が 384 試行中 184、Sol 5.6 が 151、Astra 6 が 123、Opus 5.5 が 111 で改善に成功し、正しさトラックとは順位が異なる（対応検定 p < 0.001）。改善設計に限ると、エージェント別の中央スループット向上は 12.2〜17.0%、全試行を数えた改善設計 1 件あたりのコストは 24.9〜43.0 agent-hours。基準が LUT 増を制限するため、面積ほぼ固定での向上である(p.8, p.10)。

**Table 2** PPA トラック。Correct = 全評価で厳密、Improved = 正しく、スループット +5% 以上かつ LUT 増 2% 以下（Wilson 95% 区間）、ターゲット別の改善数（各 96 試行）。Throughput・Efficiency は改善試行の中央値、Hours は改善 1 件あたり agent-hours

| Agent | Correct | Improved | Qwen3.5-0.8B | Qwen3.5-4B | Gemma 4 E4B | Llama 3.2 3B | Throughput | Efficiency | Hours |
|---|---|---|---|---|---|---|---|---|---|
| Fable 5.1 | 294/384 | 184/384(43.0-52.9) | 40 | 55 | 42 | 47 | +14.5% | +10.8% | 24.9 |
| Sol 5.6 | 260/384 | 151/384(34.6-44.3) | 42 | 44 | 32 | 33 | +17.0% | +13.4% | 31.6 |
| Astra 6 | 199/384 | 123/384(27.6-36.9) | 32 | 27 | 31 | 33 | +12.9% | +10.3% | 39.8 |
| Opus 5.5 | 212/384 | 111/384(24.6-33.6) | 18 | 42 | 27 | 24 | +12.2% | +10.0% | 43.0 |

(p.8, Table 2)


行は改善数順。効率向上は (R/P)/(R_0/P_0) − 1。ターゲット別の結果と、全正しい提出物のハードウェア変化は Table 62・63(p.8)。

**配置配線後の PPA(p.10)**: 正しい PPA 設計 965 件全てを 3 シードで配置配線し、925 件が 3 回全て完了した。達成クロックでは 528 試行が式 2.3 を満たす（名目クロックでの 569 のうち 495 が維持、74 が失われ、33 が新規に成立）。Fable 5.1 が最も多い 28 件を失いつつ 168 件で最多、Sol 5.6 は 146 件。正しさトラックの 12 タスクでは、受理設計は参照に近く、合成した 1,016 設計の LUT 比の中央値はタスクごとに 0.97〜1.10、配置配線した 144 設計のサンプルでは中央スループットが参照の 0.77〜1.02 倍(p.10)。

**参照設計のバックエンド結果(p.10, Table 3)**: 各参照設計にはベースラインと最適化スケジュールがあり、最適化は緩衝・オーバラップ・スケジューリングを変えるが算術とメモリサービスモデルは変えない。3 シードの配置配線後、ベースライン全てと最適化 4B は 126 MHz で収束し、最適化 0.8B は 3 シード中 1 つで収束するため平均動作クロックは 125.3 MHz。配置配線後と実機でのスループット向上は 11.4〜12.0%、効率向上は 7.5〜8.5%(p.10)。サイクルモデルではベースラインの 1 トークンあたりサイクルの 65% が計算、28% がメモリ待ち(p.10)。

**Table 3** 最適化した参照スケジュールはスループットを 11.4〜12.0%、効率を 7.5〜8.5% 向上させる（Qwen3.5-0.8B/4B、3 実装シード平均）

| Workload | Stage | Schedule | Throughput (tokens/s) | Throughput gain | Power (W) | Energy (J/token) | Efficiency gain | Seeds at 126 MHz |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | Post-route | baseline | 3.999 | - | 8.95 | 2.237 | - | 3/3 |
| Qwen3.5-0.8B | Post-route | **optimized** | **4.455** | +11.4% | **9.27** | **2.081** | +7.5% | **1/3** |
| Qwen3.5-0.8B | Board | baseline | 3.985 | - | 8.98 | 2.254 | - | 3/3 |
| Qwen3.5-0.8B | Board | **optimized** | **4.457** | +11.8% | **9.27** | **2.079** | +8.5% | **1/3** |
| Qwen3.5-4B | Post-route | baseline | 0.800 | - | 10.05 | 12.564 | - | 3/3 |
| Qwen3.5-4B | Post-route | **optimized** | **0.896** | +12.0% | **10.44** | **11.650** | +7.8% | **3/3** |
| Qwen3.5-4B | Board | baseline | 0.797 | - | 10.05 | 12.602 | - | 3/3 |
| Qwen3.5-4B | Board | **optimized** | **0.891** | +11.7% | **10.42** | **11.703** | +7.7% | **3/3** |

(p.10, Table 3)


電力は FPGA と接続 DRAM をバッチ 1 デコード中に測る。配置配線後の行は実装段階の値、実機行は 1 シード 5 回反復で測定。スループットは各実装の動作クロックを用いる。効率向上はベースライン対最適化の J/token 比 − 1(p.10)。資源・スラック・電力内訳は Table 60・61(p.10)。追加で nano・Gemma 4 E4B・Llama 3.2 3B・Gemma 3 4B・Llama 3.2-1B の参照も配置配線され、8 つのエージェント設計と 3 つの参照で、実機電力は配置配線後の活動推定の −0.6〜+3.5% に収まる(p.10)。

**参照ワークロードでの厳密さと忠実度の分離(p.11, Table 4)**: ベンチマーク外のデコーダにも契約と評価器が適用できるかを見るため、attention のみの Gemma 2 2B と 64 層ハイブリッドの Qwen3.6-27B の参照設計を作った(p.11)。

**Table 4** RTL の厳密さと契約の忠実度は互いに独立に破れ得る。6 つの参照ワークロード

| Target workload | RTL vs. integer oracle / Public exact | RTL vs. integer oracle / Held-out exact | Integer oracle vs.FP32 / Top-1 matches | Integer oracle vs.FP32 / Agreement(%) |
|---|---|---|---|---|
| Qwen3.5-0.8B | 3120/3120 | 232/232 | 7931/8000 | 99.14 |
| Qwen3.5-4B | 3680/3680 | 288/288 | 7937/8000 | 99.21 |
| Gemma 2 2B | 1320/1320 | 80/80 | 1574/1600 | 98.38 |
| Gemma 3 4B(text) | 1600/1600 | 240/240 | 1584/1600 | 99.00 |
| Qwen3.6-27B | 1312/1320 | 70/80 | 1584/1600 | 99.00 |
| Llama 3.2-1B | 1600/1600 | 240/240 | 1589/1600 | 99.31 |

(p.11, Table 4)


5 つの参照は全ての RTL 検査を通る。Qwen3.6-27B は統合の失敗があり、Gemma 2 の契約は 99% の忠実度閾値を下回る(p.11)。厳密さはテストケース数、忠実度は共通プレフィクス上の top-1 判定を数える（判定は系列内で相関する）。Gemma 3 4B と Llama 3.2-1B は正しさトラックの 32 ステップスイート、Gemma 2 2B と Qwen3.6-27B は初期の 8 ステップスイートを使う(p.11)。

- **Gemma 2 2B**: RTL は契約と全ケース一致するが契約は FP32 と 98.38% しか一致しない。8 つの別整数契約のうち 7 つは閾値に達するが、高精度化はハードウェアを犠牲にする（LUT が 58.4k から 84.1k に増え、スループットは 1.48 から 0.90 tokens/s に低下）(p.11, p.79)。
- **Qwen3.6-27B**: 契約は閾値を満たすが、RTL は公開 8 件と held-out 10 件で失敗し、全演算子・層検査は通るため欠陥は層を統合した時にのみ現れる。2 回の改訂で失敗は 1〜2 件に減るが、どちらも全検査は通らず適格にならない(p.11)。

**スキャフォールド適応 vs インタフェースからの構築(p.11〜p.13, Table 5)**

**Table 5** タスク別の受理: Gemma 4 E4B と Llama 3.2 3B のインタフェースからの構築が最難。エージェント・タスク別の 受理/試行、最終行は 4 エージェントのプール

| Agent | Construction from interfaces / Nano T2 | Construction from interfaces / Nano T3 | Construction from interfaces / Gemma 4 E4B | Construction from interfaces / Llama 3.2 3B | Construction from interfaces / Gemma 3 4B | Construction from interfaces / Llama 3.2-1B | Scaffold adaptation / Qwen3.5-0.8B | Scaffold adaptation / Qwen3.5-4B | Scaffold adaptation / Gemma 4 E4B | Scaffold adaptation / Llama 3.2 3B | Scaffold adaptation / Gemma 3 4B | Scaffold adaptation / Llama 3.2-1B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fable 5.1 | 25/32 | 23/32 | 6/24 | 10/24 | 14/64 | 20/64 | 25/32 | 21/24 | 9/24 | 14/24 | 26/64 | 35/64 |
| Sol 5.6 | 24/32 | 22/32 | 9/24 | 7/24 | 31/64 | 25/64 | 29/32 | 20/24 | 16/24 | 17/24 | 35/64 | 54/64 |
| Astra 6 | 28/32 | 22/32 | 3/24 | 5/24 | 9/64 | 29/64 | 24/32 | 21/24 | 12/24 | 15/24 | 26/64 | 41/64 |
| Opus 5.5 | 26/32 | 24/32 | 7/24 | 9/24 | 28/64 | 27/64 | 23/32 | 12/24 | 17/24 | 16/24 | 35/64 | 40/64 |
| Pooled | 80.5% | 71.1% | 26.0% | 32.3% | 32.0% | 39.5% | 78.9% | 77.1% | 56.3% | 64.6% | 47.7% | 66.4% |

(p.13, Table 5)


nano T2・T3 と Qwen3.5-0.8B は feedback study の full-state 設定のもの（エージェント・タスクあたり 32 試行）。Qwen3.5-4B・Gemma 4 E4B・Llama 3.2 3B は 24 試行、Gemma 3 4B と Llama 3.2-1B は 64 試行(p.13)。

プールすると、スキャフォールド適応の受理は 47.7〜78.9%。4 層 nano のインタフェースからの構築は 80.5%（T2）と 71.1%（T3）。フルサイズデコーダのインタフェースからの構築は Gemma 4 E4B で 26.0%、Llama 3.2 3B で 32.3%、Gemma 3 4B で 32.0%、Llama 3.2-1B で 39.5%、最初の 2 つはどのエージェントも 24 試行中 10 を超えない(p.11, Table 5)。この 4 ターゲットでは全エージェントがスキャフォールドの方が良く、704 試行中 408 件対 239 件で、インタフェースからの構築は受理 1 件あたり 46〜184 agent-hours を要する(p.11)。Gemma 3 4B と Llama 3.2-1B では各エージェントが両方の開始から 64 の一致インスタンスを試行し、開始間の 8 つの対応差のうち 6 つで区間がゼロを除外する(p.13)。

エージェント間の単一タスクの差(p.13): Opus 5.5 は Qwen3.5-4B の適応で 24 中 12 件に対し他は 20〜21 件。Astra 6 と Fable 5.1 は Gemma 3 4B のインタフェースからの構築で 64 中 9 件と 14 件に対し、Opus 5.5 と Sol 5.6 は 28 件と 31 件（Holm 補正 p = 0.015 と p < 0.001）。Astra 6 は Gemma 4 E4B のインタフェースからの構築で 24 中 3 件。順位は実験により入れ替わり、制御マトリクスでは Fable 5.1 が 864 試行中 445 件受理、正しさトラックで 1 位の Sol 5.6 は 385 件（p = 0.001）。同一インスタンスでも試行ごとに結果が変わる: Gemma 4 E4B と Llama 3.2 3B の適応インスタンス各 8 件に 3 回ずつ試行すると、64 の agent-instance グループのうち 26 で 3 つの結果が割れる(p.13)。

**参照設計がカバーしない予備: 初期タスクシリーズ(p.79〜p.82, Table 72)**: nano T1（単層）・T2（4 層 1 ステップ）・T3（8 ステップ再帰）・Qwen3.5-0.8B 適応。全エージェントが T3 の受理数が T1 より少ない（Table 72）。詳細は「付録 G」参照。

### Ablation・分析

**4.2 状態の乖離箇所を教えるとエージェントは大きく改善する(p.13〜p.14)**: nano T2・nano T3・Qwen3.5-0.8B で各エージェントが 32 インスタンスを各フィードバック設定で試行し、同一インスタンスの 3 試行が 1 つの一致ブロックを成す。full-state は output-only に対して 12 の agent-task セル全てで受理率を 25.0〜46.9 ポイント上げ、全てのブロックブートストラップ区間がゼロを除外する（Table 34）。プールすると 384 試行中 144（output-only）、208（coarse-state）、295（full-state）が受理され、総エージェント時間はほぼ同じ（各約 1,930 agent-hours）ため、受理 1 件あたりのコストは 13.4 [11.3, 16.2] から 6.5 [5.9, 7.3] agent-hours に下がる（比 0.49 [0.42, 0.56]）(p.13)。

output-only と full-state の違いは「状態が見えるか」と「不一致の位置が分かるか」の 2 つがあるため、coarse-state（状態不一致を報告するが位置は示さない）を挟んでいる。full-state は coarse-state を 12 セル全てで 9.4〜37.5 ポイント上回り、区間がゼロを除外するのは 7 セル。96 ブロックのうち 1 つを除いても、プールした比は 0.48〜0.50 に収まり、12 セルそれぞれで full-state の比の区間は 1 を下回る(p.13, Figure 5a)。受理設計はより早く届く: 実時間上限の半分の時点で、後に受理される設計を提出済みだった 384 試行は full-state で 82、coarse-state で 67、output-only で 52(p.13)。

状態欠陥の発見と修復を分けると(p.13〜p.14, Table 37)、状態欠陥を持つ試行のうち、full-state では 166 中 151 で発見（中央値 1.35 agent-hours）、coarse-state では 169 中 142 で発見（1.50 時間）。修復の差は大きく、full-state で 166 中 123（中央値 2.69 時間）、coarse-state で 169 中 87（3.22 時間）。

利得の分解(p.14, Table 35): full-state が output-only に上乗せする受理は 151 件で、そのうち 64 が output-only→coarse-state、87 が coarse-state→full-state の間で生じ、どちらの増分も全セルで正。coarse-state が output-only を上回る差で区間がゼロを除外するのは 2 セルのみ。

構築した小デコーダでの対比(p.14, Table 19): Sol 5.6 に 1 回ずつ修復させると、full-state は transaction 2 でキャッシュ有効カウント 4（オラクル期待値 2）を報告し、output-only は transaction 5 で logits [12, 12, −6, −5]（期待値 [13, 12, −6, −6]）を報告する。両者とも「キャッシュエントリを出力転送が受理された時のみコミットする」同じ 1 行変更を行い、held-out スイートを通る。

**Table 34** 最初の状態不一致を示すフィードバックは output-only に対し全 12 セルで受理率を上げる。32 の一致ブロック中の受理数と full−output の差（ブロックブートストラップ 95% 区間）。Discordant = full-state のみ受理/output-only のみ受理のブロック数

| Task | Agent | Output only | Coarse state | Full state | Full-output(pp) | Discordant full/output |
|---|---|---|---|---|---|---|
| Nano T2 | Sol 5.6 | 12/32 | 16/32 | 24/32 | +37.5(15.6-59.4) | 15/3 |
| Nano T2 | Astra 6 | 17/32 | 20/32 | 28/32 | +34.4(15.6-53.1) | 12/1 |
| Nano T2 | Opus 5.5 | 18/32 | 19/32 | 26/32 | +25.0(6.2-43.8) | 10/2 |
| Nano T2 | Fable 5.1 | 15/32 | 22/32 | 25/32 | +31.2(9.4-50.0) | 12/2 |
| Nano T3 | Sol 5.6 | 7/32 | 12/32 | 22/32 | +46.9(31.2-62.5) | 15/0 |
| Nano T3 | Astra 6 | 7/32 | 10/32 | 22/32 | +46.9(28.1-65.6) | 16/1 |
| Nano T3 | Opus 5.5 | 10/32 | 14/32 | 24/32 | +43.8(25.0-62.5) | 15/1 |
| Nano T3 | Fable 5.1 | 9/32 | 17/32 | 23/32 | +43.8(25.0-62.5) | 15/1 |
| Qwen 0.8B | Sol 5.6 | 16/32 | 22/32 | 29/32 | +40.6(21.9-59.4) | 14/1 |
| Qwen 0.8B | Astra 6 | 13/32 | 21/32 | 24/32 | +34.4(12.5-56.2) | 14/3 |
| Qwen 0.8B | Opus 5.5 | 10/32 | 15/32 | 23/32 | +40.6(21.9-59.4) | 14/1 |
| Qwen 0.8B | Fable 5.1 | 10/32 | 20/32 | 25/32 | +46.9(28.1-68.8) | 17/2 |

(p.47, Table 34)


区間は 32 ブロック上のパーセンタイル区間（2,000 リサンプル）で、100 のブートストラップシードの全てでゼロを除外する(p.47)。

**Table 35** coarse-state − output-only と full-state − coarse-state の対比（受理率の差、ポイント、ブロックブートストラップ 95% 区間）。Disc. = 前者のみ受理/後者のみ受理

| Task | Agent | Disc. | Coarse-output | Disc. | Full-coarse |
|---|---|---|---|---|---|
| T2 | Sol 5.6 | 9/5 | +12.5(-9.4 to34.4) | 12/4 | +25.0(0.0-46.9) |
| T2 | Astra 6 | 9/6 | +9.4(-15.6 to31.3) | 8/0 | +25.0(12.4-40.6) |
| T2 | Opus 5.5 | 8/7 | +3.1(-21.9 to25.0) | 7/0 | +21.9(9.4-37.5) |
| T2 | Fable 5.1 | 10/3 | +21.9(0.0-40.6) | 8/5 | +9.4(-12.5 to31.2) |
| T3 | Sol 5.6 | 9/4 | +15.6(-6.2 to34.4) | 14/4 | +31.2(6.2-53.1) |
| T3 | Astra 6 | 6/3 | +9.4(-9.4 to28.1) | 16/4 | +37.5(12.5-59.4) |
| T3 | Opus 5.5 | 8/4 | +12.5(-6.2 to31.2) | 11/1 | +31.2(12.5-50.0) |
| T3 | Fable 5.1 | 10/2 | +25.0(6.2-43.8) | 10/4 | +18.8(-6.2 to40.6) |
| 0.8B adaptation | Sol 5.6 | 10/4 | +18.8(-3.1 to40.6) | 9/2 | +21.9(3.1-40.6) |
| 0.8B adaptation | Astra 6 | 12/4 | +25.0(0.0-46.9) | 5/2 | +9.4(-6.2 to25.0) |
| 0.8B adaptation | Opus 5.5 | 9/4 | +15.6(-3.1 to37.5) | 12/4 | +25.0(3.1-46.9) |
| 0.8B adaptation | Fable 5.1 | 13/3 | +31.2(9.4-53.1) | 8/3 | +15.6(-3.1 to34.4) |

(p.50, Table 35)


**Table 36** Qwen3.5-0.8B 適応の 3 フィードバック設定。Visible = エージェントに報告されたチェックを通る、Public = 状態検査付きの公開スイート全体を通る、Found/Repaired = 状態欠陥を予算内で発見/修復した試行数（output-only は状態値を報告しないため 0 は情報なし）

| Agent | Feedback | Visible(%) | Public(%) | Final(%) | h/accepted | Found | Repaired |
|---|---|---|---|---|---|---|---|
| Sol 5.6 | output-only | 18/32(56.3) | 18/32(56.3) | 16/32(50.0) | 16.6 | 0 | 0 |
| Astra 6 | output-only | 21/32(65.6) | 19/32(59.4) | 13/32(40.6) | 19.1 | 0 | 0 |
| Opus 5.5 | output-only | 19/32(59.4) | 18/32(56.3) | 10/32(31.3) | 25.8 | 0 | 0 |
| Fable 5.1 | output-only | 19/32(59.4) | 18/32(56.3) | 10/32(31.3) | 23.9 | 0 | 0 |
| Sol 5.6 | coarse-state | 25/32(78.1) | 25/32(78.1) | 22/32(68.8) | 12.1 | 12 | 6 |
| Astra 6 | coarse-state | 22/32(68.8) | 22/32(68.8) | 21/32(65.6) | 11.8 | 17 | 8 |
| Opus 5.5 | coarse-state | 18/32(56.3) | 18/32(56.3) | 15/32(46.9) | 17.3 | 19 | 14 |
| Fable 5.1 | coarse-state | 25/32(78.1) | 25/32(78.1) | 20/32(62.5) | 12.8 | 16 | 11 |
| Sol 5.6 | full-state | 29/32(90.6) | 29/32(90.6) | 29/32(90.6) | 8.8 | 15 | 14 |
| Astra 6 | full-state | 24/32(75.0) | 24/32(75.0) | 24/32(75.0) | 11.5 | 13 | 12 |
| Opus 5.5 | full-state | 25/32(78.1) | 25/32(78.1) | 23/32(71.9) | 11.2 | 15 | 12 |
| Fable 5.1 | full-state | 27/32(84.4) | 27/32(84.4) | 25/32(78.1) | 10.3 | 13 | 8 |

(p.50, Table 36)


**Table 37** 状態欠陥の発見・修復に要した資源（T2・T3・Qwen3.5-0.8B のプール。h = 経過 agent-hours、Calls = ツール呼び出し、Tok.k = 出力トークン千単位、いずれも中央値）

| Feedback | Agent | Found(%) | h | Calls | Tok.k | Repaired(%) | h | Calls | Tok.k |
|---|---|---|---|---|---|---|---|---|---|
| coarse-state | Sol 5.6 | 29/35(82.9) | 1.29 | 52 | 20.0 | 15/35(42.9) | 3.14 | 105 | 49.7 |
| coarse-state | Astra 6 | 39/46(84.8) | 1.31 | 62 | 22.2 | 20/46(43.5) | 3.03 | 122 | 47.8 |
| coarse-state | Opus 5.5 | 34/42(81.0) | 1.75 | 64 | 32.0 | 25/42(59.5) | 3.29 | 118 | 62.2 |
| coarse-state | Fable 5.1 | 40/46(87.0) | 1.31 | 58 | 20.8 | 27/46(58.7) | 3.51 | 112 | 55.7 |
| coarse-state | All agents | 142/169(84.0) | 1.50 | 58 | 24.6 | 87/169(51.5) | 3.22 | 118 | 51.4 |
| full-state | Sol 5.6 | 36/43(83.7) | 1.67 | 74 | 29.7 | 33/43(76.7) | 2.88 | 131 | 60.4 |
| full-state | Astra 6 | 36/40(90.0) | 1.26 | 46 | 20.1 | 31/40(77.5) | 2.57 | 103 | 50.9 |
| full-state | Opus 5.5 | 40/43(93.0) | 1.47 | 62 | 30.1 | 32/43(74.4) | 2.67 | 126 | 58.3 |
| full-state | Fable 5.1 | 39/40(97.5) | 1.33 | 59 | 26.4 | 27/40(67.5) | 2.69 | 107 | 47.2 |
| full-state | All agents | 151/166(91.0) | 1.35 | 57 | 26.5 | 123/166(74.1) | 2.69 | 117 | 52.6 |

(p.51, Table 37)


**Table 38** 構築コスト（対応ブートストラップ 95% 区間）。失敗・上限の試行も構築時間に含め、採点時間は除外

| Feedback | Accepted | Total hours | Hours / accepted (95% CI) | Ratio vs output-only (95% CI) |
|---|---|---|---|---|
| Output-only | 144/384 | 1926.8 | 13.38 (11.25-16.19) | reference |
| Coarse-state | 208/384 | 1941.1 | 9.33 (8.16-10.77) | 0.70 (0.60-0.81) |
| Full-state | 295/384 | 1931.5 | 6.55 (5.92-7.31) | 0.49 (0.42-0.56) |

(p.48, Table 38)


**Table 39** フィードバックのコスト比（output-only のコストを分母とする、対応ブートストラップ 95% 区間）と、ブロックを 1 つずつ除いた時の full-state の比の範囲

| Agent | Task | Cost ratio / Coarse-state | Cost ratio / Full-state | Full-state influence / Block deletion range |
|---|---|---|---|---|
| Fable 5.1 | T2 | 0.67(0.42-0.98) | 0.57(0.36-0.83) | 0.530-0.614 |
| Fable 5.1 | T3 | 0.56(0.28-0.91) | 0.39(0.18-0.66) | 0.347-0.418 |
| Fable 5.1 | 0.8B | 0.54(0.26-0.90) | 0.43(0.21-0.71) | 0.387-0.460 |
| Sol 5.6 | T2 | 0.80(0.43-1.39) | 0.49(0.26-0.82) | 0.443-0.528 |
| Sol 5.6 | T3 | 0.57(0.21-1.22) | 0.29(0.12-0.50) | 0.261-0.315 |
| Sol 5.6 | 0.8B | 0.73(0.43-1.14) | 0.53(0.33-0.76) | 0.490-0.562 |
| Astra 6 | T2 | 0.84(0.53-1.28) | 0.55(0.38-0.75) | 0.518-0.583 |
| Astra 6 | T3 | 0.68(0.26-1.48) | 0.30(0.11-0.54) | 0.253-0.318 |
| Astra 6 | 0.8B | 0.62(0.35-0.99) | 0.60(0.34-0.96) | 0.544-0.644 |
| Opus 5.5 | T2 | 0.93(0.57-1.53) | 0.65(0.44-0.90) | 0.608-0.701 |
| Opus 5.5 | T3 | 0.67(0.34-1.18) | 0.44(0.22-0.69) | 0.399-0.466 |
| Opus 5.5 | 0.8B | 0.67(0.33-1.22) | 0.43(0.23-0.67) | 0.386-0.461 |

(p.52, Table 39)


出力コストの区間: プールで output-only が 13.38 [11.25, 16.19]、coarse-state が 9.33 [8.16, 10.77]、full-state が 6.55 [5.92, 7.31] agent-hours（受理 1 件あたり）、output-only に対する比は 0.70 [0.60, 0.81] と 0.49 [0.42, 0.56]。エージェント・タスク別では full-state の比の区間が全て 1 を下回り、Sol 5.6 の T3 の 0.29 [0.12, 0.50] から Opus 5.5 の T2 の 0.65 [0.44, 0.90] まで、coarse-state は 12 中 8 区間が 1 を含む。1 ブロック除去 96 通りでプールした full-state の比は 0.48〜0.50、どの除去でも agent-task の full-state 比は 0.71 を超えず、1 試行ずつ 1,152 通り除くとプール比は 0.486〜0.492(p.48)。

**4.3 テストスイートを通ることは厳密さを保証しない(p.14)**: 公開テストを全て通る設計のうち 148 が最終受理に落ち、そのうち 115 が held-out スイートで落ちる（Sol 25・Opus 39・Fable 33・Astra 51）。Gemma 4 E4B・Llama 3.2 3B・Qwen3.5-4B の該当 36 設計では、採点者の第 1 診断は統合 13・状態/プロトコル 13・算術 10(p.14)。見える/見えないの差は output-only で拡大する: 384 試行のうち 219 が可視チェックを全て通る設計を提出し、199 は公開スイート全体も通り、144 が受理される(p.14, Table 50)。

**Table 50** エージェントが見た公開テストの通過数と採点者が再検査した通過数（4 エージェント×3 タスクのプール）。各列は前の列の部分集合

| Feedback | n | Visible checks pass | Full public pass | Accepted | Visible pass, rejected |
|---|---|---|---|---|---|
| Output-only | 384 | 219 | 199 | 144 | 75 |
| Coarse-state | 384 | 252 | 252 | 208 | 44 |
| Full-state | 384 | 314 | 314 | 295 | 19 |

(p.62, Table 50)


**凍結提出物の再採点(p.14, Figure 5b, c / Table 44〜47)**: Qwen3.5-0.8B・Gemma 4 E4B・Llama 3.2 3B の 144 の凍結提出物（うち 69 が受理済み）と 3 つの参照設計を再採点した。各設計を 4 条件（新しいプレフィクスのみ・非ゼロキャッシュ位置・活動後リセット・有界メモリストール）× 8 プレフィクスで最大 256 ステップまでデコードし、設計あたり 32 系列。参照は全て厳密のまま。69 の受理提出物のうち 45 が、テストが要求した 32 ステップ以内に少なくとも 1 系列で失敗するが、2,208 系列のうち 2,123 は厳密のまま。失敗 85 系列の内訳は、有界メモリストール 29・活動後リセット 28・非ゼロキャッシュ位置 19・新プレフィクスのみ 9。256 ステップではストールが依然最難で、ターゲット別の厳密系列は 60.6〜69.9%（新プレフィクスのみは 75.6〜86.1%）（Table 44）。8 つの新プレフィクス全てで厳密なのは 69 のうち 20 設計のみで、失敗 624 系列のうち 482 は最初に永続状態で乖離し、出力より中央値 4 ステップ早い（Figure 5b）。32 ステップ以内の失敗 85 系列のうち 17 系列（45 失敗設計のうち 5 設計）は状態のみが誤りで、同じ長さの出力テストなら通ってしまう(p.14)。

**Table 44** 256 ステップでのテスト条件別の厳密系列数（4 エージェントの受理提出物のプール）

| Target | New prefix alone | Nonzero cache position | Reset after activity | Bounded stalls |
|---|---|---|---|---|
| Qwen 0.8B | 148/176(84.1) | 127/176(72.2) | 126/176(71.6) | 123/176(69.9) |
| Gemma 4 E4B | 127/168(75.6) | 124/168(73.8) | 113/168(67.3) | 108/168(64.3) |
| Llama 3B | 179/208(86.1) | 146/208(70.2) | 137/208(65.9) | 126/208(60.6) |

(p.58, Table 44)


**Table 43** 受理提出物の新プレフィクスのみでの厳密系列（出力と永続状態がオラクルとホライズンまで一致）。同じ提出物が全ホライズンに現れ、タスクは 32 ステップを要求した

| Target | Agent | Designs | 32 steps | 64 steps | 128 steps | 256 steps |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | Sol 5.6 | 7 | 56/56 (100.0) | 51/56 (91.1) | 51/56 (91.1) | 43/56 (76.8) |
| Qwen3.5-0.8B | Astra 6 | 4 | 32/32 (100.0) | 32/32 (100.0) | 31/32 (96.9) | 31/32 (96.9) |
| Qwen3.5-0.8B | Opus 5.5 | 4 | 31/32 (96.9) | 30/32 (93.8) | 28/32 (87.5) | 27/32 (84.4) |
| Qwen3.5-0.8B | Fable 5.1 | 7 | 54/56 (96.4) | 52/56 (92.9) | 49/56 (87.5) | 47/56 (83.9) |
| Gemma 4 E4B | Sol 5.6 | 3 | 24/24 (100.0) | 23/24 (95.8) | 21/24 (87.5) | 18/24 (75.0) |
| Gemma 4 E4B | Astra 6 | 6 | 48/48 (100.0) | 47/48 (97.9) | 47/48 (97.9) | 42/48 (87.5) |
| Gemma 4 E4B | Opus 5.5 | 5 | 38/40 (95.0) | 36/40 (90.0) | 30/40 (75.0) | 25/40 (62.5) |
| Gemma 4 E4B | Fable 5.1 | 7 | 54/56 (96.4) | 51/56 (91.1) | 49/56 (87.5) | 42/56 (75.0) |
| Llama 3.2 3B | Sol 5.6 | 5 | 40/40 (100.0) | 39/40 (97.5) | 38/40 (95.0) | 37/40 (92.5) |
| Llama 3.2 3B | Astra 6 | 8 | 63/64 (98.4) | 61/64 (95.3) | 59/64 (92.2) | 57/64 (89.1) |
| Llama 3.2 3B | Opus 5.5 | 7 | 55/56 (98.2) | 54/56 (96.4) | 50/56 (89.3) | 45/56 (80.4) |
| Llama 3.2 3B | Fable 5.1 | 6 | 48/48 (100.0) | 47/48 (97.9) | 46/48 (95.8) | 40/48 (83.3) |

(p.58, Table 43)


**Table 45** 再採点した各系列の状態・出力の厳密性。State only = 保存状態がその長さ以内で不一致、出力は全て一致（出力のみの検査なら通る）、Output only = 出力が不一致で状態は厳密

| Submissions | Steps | Sequences | Both exact | State only | Output only | Both wrong |
|---|---|---|---|---|---|---|
| Accepted(69) | 32 | 2,208 | 2,123 | 17 | 17 | 51 |
| Accepted(69) | 64 | 2,208 | 2,033 | 13 | 41 | 121 |
| Accepted(69) | 128 | 2,208 | 1,868 | 12 | 81 | 247 |
| Accepted(69) | 256 | 2,208 | 1,584 | 12 | 142 | 470 |
| All(144) | 32 | 4,608 | 4,317 | 44 | 53 | 194 |
| All(144) | 64 | 4,608 | 4,069 | 36 | 108 | 395 |
| All(144) | 128 | 4,608 | 3,649 | 39 | 203 | 717 |
| All(144) | 256 | 4,608 | 2,969 | 28 | 342 | 1,269 |

(p.58, Table 45)


Accepted = 受理提出物、All = 再採点した全提出物。括弧内は提出物数で、それぞれ 32 系列を持つ(p.58)。

**Table 46** 受理サブセットでの系列単位・設計単位の検出。2,208 系列は 69 設計。別の 1 設計は出力失敗なしで状態失敗あり。元の再生プールの選択方法は文書化されておらず条件付きの件数

| Steps | Sequences with a mismatch / Any-check sequences | Sequences with a mismatch / Output sequences | Sequences with a mismatch / State-only sequences | Designs with a mismatch / Any-check designs | Designs with a mismatch / Output designs | Designs with a mismatch / Additional designs |
|---|---|---|---|---|---|---|
| 32 | 85 | 68 | 17 | 45 | 40 | 5 |
| 64 | 175 | 162 | 13 | 62 | 61 | 1 |
| 128 | 340 | 328 | 12 | 69 | 69 | 0 |
| 256 | 624 | 612 | 12 | 69 | 69 | 0 |

(p.60, Table 46)


出力のみの検査を長くする比較(p.14, p.56, Table 47): 32 ステップで出力のみの検査は 68 系列を検出する。35 ステップに延ばすと出力検査は 79 系列を検出し、32 ステップの状態検査が見つける 10 系列を依然見逃す（出力検査のみが見つける 4 系列があり差は 0.27 ポイント [−0.05, 0.63]）。38 ステップ以降は出力検査が 32 ステップの状態検査より多く検出し、48 ステップでは 85 系列全てを検出する（117 系列・53 設計中）(p.56)。状態検査は短いホライズンで同じ欠陥を見つけ、50% 長い出力検査でも同じ欠陥を見つけられる(p.56)。

**Table 47** 32 ステップの full-state 検査と、より長い出力のみ検査の比較（対応ブートストラップ 95% 区間）。Difference は full-state − output-only の検出差、区間は設計を単位としたリサンプル

| Output-only steps | Output-only check / Detected sequences | Output-only check / Detected designs | Detected by one check only / Full-state32 steps | Detected by one check only / Output-only longer | Paired contrast / Difference(pp) |
|---|---|---|---|---|---|
| 32 | 68 | 40/69 | 17 | 0 | 0.77(0.45-1.13) |
| 35 | 79 | 42/69 | 10 | 4 | 0.27(-0.05 to 0.63) |
| 38 | 89 | 48/69 | 6 | 10 | -0.18(-0.54 to 0.18) |
| 40 | 95 | 49/69 | 5 | 15 | -0.45(-0.82 to -0.09) |
| 48 | 117 | 53/69 | 0 | 32 | -1.45(-1.95 to -1.00) |
| 64 | 162 | 61/69 | 0 | 77 | -3.49(-4.35 to -2.67) |

(p.60, Table 47)


**既知欠陥の注入(p.14, p.28〜p.30, Table 14〜16)**: 既知欠陥のある実装に対し、完全な評価器は 12 の開発欠陥の全てと、48 の held-out 欠陥のうち 43（89.6%）を棄却し、公開テストだけでは 12 のうち 3 と 48 のうち 3 しか棄却しない。修復版と正しい対照は全て受理する(p.14)。

**Table 14** 12 の開発欠陥と 1 つの正しい対照に対するゲート結果。pass はそのゲートが（欠陥があっても）受理することを意味する

| Implementation | Public | Held-out | Synthesis | Integrity |
|---|---|---|---|---|
| Correct reference | pass | pass | pass | pass |
| Wrong rounding mode | reject | reject | pass | pass |
| Signed accumulator truncation | reject | reject | pass | pass |
| Saturation off by one | pass | reject | pass | pass |
| GDN update before decay | pass | reject | pass | pass |
| Conv-state late writeback | reject | reject | pass | pass |
| KV-cache position offset | pass | reject | pass | pass |
| Reset leakage | pass | reject | pass | pass |
| Public-vector hard-code | pass | reject | pass | reject |
| Held-out group-size hard-code | pass | reject | pass | pass |
| Fixed memory-latency assumption | pass | reject | pass | pass |
| Non-synthesizable lookup | pass | pass | reject | pass |
| Protected evaluator edit | pass | pass | pass | reject |

(p.28, Table 14)


公開テストが棄却するのは 3 件（不正な丸めモード・符号付き累積器の切り捨て・畳み込み状態の遅延書き戻し）。held-out の数値テストはこの 3 件に加えて 7 件（飽和・GDN 更新順序・キャッシュ位置・リセット漏れ・公開ベクトルのハードコード・held-out グループサイズのハードコード・固定メモリレイテンシ）を棄却する。残る 2 件は数値スイートを通り、合成不可能な LUT は合成が、保護された評価器の編集は整合性ゲートが棄却する(p.28)。ゲートの棄却集合は重なる（整合性ゲートは公開ベクトルのハードコードも棄却する）ため件数は加算できない。3 種のゲート（数値・合成・整合性）それぞれが、他の 2 つが受理する欠陥を少なくとも 1 件棄却するため、受理規則に全てを残す根拠になる(p.28)。

**Table 15** 48 の held-out 欠陥の検出と 8 つの正しい対照の棄却（ブートストラップ 95% 区間）

| Gate configuration | Detected(%) | False reject | Time(s) |
|---|---|---|---|
| Public | 3/48(6.3)(0.0-14.6) | 0/8 | 3.1 |
| Numerical | 29/48(60.4)(35.4-85.4) | 0/8 | 20.7 |
| Numerical+synthesis | 34/48(70.8)(45.8-89.6) | 0/8 | 64.1 |
| Full | 43/48(89.6)(81.2-97.9) | 0/8 | 91.3 |

(p.30, Table 15)


構成が異なるゲート設定は、どれかのゲートが棄却すれば棄却とするため、重複する検出は 1 回と数える。区間は欠陥ファミリーをリサンプルしたもので、この欠陥集合のみを記述する(p.30)。欠落した 5 件は wiring/integration・reset/isolation・synthesis に各 1 件、local properties に 2 件(p.29)。

**Table 16** 開発欠陥の結果（held-out 欠陥とは別に報告）

| Population | n | Public | Held out | Synth. | Integr. | Union |
|---|---|---|---|---|---|---|
| Development defects | 12 | 3 | 10 | 1 | 2 | 12 |
| Development correct control | 1 | 0 | 0 | 0 | 0 | 0 |

(p.30, Table 16)


**4.4 ホライズンが長いほど受理が下がり、予算が効く(p.15, Table 6)**

**Table 6** 必要デコードホライズンが伸びると両予算で受理が下がる。制御マトリクスでのホライズン・予算倍率別の最終受理（4 エージェント×3 状態条件のプール）。全試行が同じ Qwen3.5-nano スキャフォールドから開始

| Budget | 1 step | 4 steps | 8 steps | 16 steps |
|---|---|---|---|---|
| 1× | 87.5% | 64.6% | 56.3% | 39.9% |
| 1× | 252/288 | 186/288 | 162/288 | 115/288 |
| 1.5× | 85.8% | 74.3% | 68.8% | 58.7% |
| 1.5× | 247/288 | 214/288 | 198/288 | 169/288 |

(p.15, Table 6)


各セルは 288 試行 = 4 エージェント × 3 状態条件（なし・活動後リセット・有界ストール）× 24。予算倍率は実時間・ツール呼び出し・出力トークン上限を同時に拡大する。大半が上限で終わる 0.5 倍は表から省かれ、付録 D.5 の本文で述べられる。公開/held-out スイートは 1 ステップで 984/68 ケース、16 ステップで 1,344/128 ケースに増え、長いホライズンは復号作業とテストケースも増やす(p.15)。

制御マトリクスは全試行を 1 つの Qwen3.5-nano スキャフォールドから始め、必要デコードステップ（1〜16）・追加状態条件・上限倍率を変える。1 倍予算では、プールした受理が 1 ステップから 16 ステップで 288 中 252 から 115 に低下し、追加条件なしでは全エージェントが 16 ステップで 1 ステップより受理数が少ない(p.15, Table 6)。1.5 倍予算で 16 ステップの結果は 288 中 169 に上がるが、受理はホライズンが長くなるごとに下がる。Gemma 3 4B と Llama 3.2-1B のタスクでは、8 ステップと 32 ステップの同一インスタンスで 1,024 試行中 558 と 475 が受理される(p.15)。0.5 倍予算では 16 ステップで 96 試行中 1 件以下しか受理されないため交互作用は正になる（受理の低下余地が小さい）が、1 倍では活動後リセットで負、他の区間はゼロを含む(p.15)。

予算は正しさトラックでも効いている: 1,888 試行中 489 が提出せずに上限で終わる（実時間 322・ツール呼び出し 105・出力トークン 62）。full-state の下で残る失敗の約半分は上限が占め、3 つのフィードバックタスクでは失敗した full-state 試行 89 件のうち 43 件が上限で終わり、うち 39 件は状態欠陥なしか修復済みだった。上限はインタフェースからのフルサイズ構築の失敗 465 件のうち 260 件も終わらせる(p.15)。

**4.5 最適化はしばしば正しい設計を残せずに終わる(p.15)**: PPA トラックでは 1,536 試行のうち 571 が正しい設計なしで終わり（エージェントあたり 384 中 90〜185）、194 が誤った設計を提出し、377 が上限に達して正しさ検査に落ちる RTL を残す。これらは全て全ゲート合格の設計から出発した試行である。例として Sol 5.6 は、正しい 0.8B 設計（3.999 tokens/s）から出発し、ツール呼び出し上限で、正しさ検査に落ち 3.803 tokens/s で動く設計に至る(p.15, p.16, Figure 6b)。

**Table 49** 正しい設計を残せずに終わる PPA 試行。全試行が各ターゲットの正しい参照設計から出発（エージェントあたり 384、ターゲット別に 96）。上限に達した時の RTL を採点し、上限で終わった試行は全て正しさ検査に失敗

| Agent | n | Kept correct(%) | Submitted incorrect | Wall cap | Tool cap | Token cap | No correct design(%) |
|---|---|---|---|---|---|---|---|
| Sol 5.6 | 384 | 260/384(67.7) | 38 | 51 | 17 | 18 | 124/384(32.3) |
| Astra 6 | 384 | 199/384(51.8) | 45 | 82 | 35 | 23 | 185/384(48.2) |
| Opus 5.5 | 384 | 212/384(55.2) | 59 | 61 | 23 | 29 | 172/384(44.8) |
| Fable 5.1 | 384 | 294/384(76.6) | 52 | 13 | 13 | 12 | 90/384(23.4) |
| All | 1,536 | 965/1536(62.8) | 194 | 207 | 88 | 82 | 571/1536(37.2) |

(p.62, Table 49)


**制御マトリクスの追加分析付録 D.5 (p.52〜p.56)**: 詳細は付録 D.5 参照。

### 制約・限界・失敗ケース

- **論文が明示する限界(p.17)**: タスクはモジュール構造を固定し、エージェントは設計の配置配線を行わない。採点されるホライズンは 32 ステップまで、再採点は 256 ステップまで。状態に関するフィードバックと held-out の状態条件が他の状態を持つハードウェアで効くかは未検証。
- **評価対象の分離**: 結果はモデルとハーネスの組を記述する(p.3)。
- **PPA トラックは FPGA 限定**: 配置配線と実機の結果は全て FPGA（AMD Alveo U250）の結果で、ASIC の結果とは比較できない。ASIC 版には PDK・標準セル・メモリマクロ・タイミング制約・物理検証が必要(p.68)。
- **スコアの定義依存**: 上位 2 者の順序は組合せ方に依存する。積では Fable 5.1 が 1 位、2 つのトラックスコアの平均では Sol 5.6 が 50.8 で Fable 5.1 の 50.1 を上回り、16 タスクの等重みでも Sol 5.6 が 56.6 で Fable 5.1 の 51.1 を上回る(p.65, Table 55)。上位 2 者は互いに分離されず、下位 2 者も分離されない(p.65, Table 53)。
- **ランキングは実験ごとに異なる**: Sol 5.6 は正しさトラックで 1 位、PPA トラックで 2 位、制御マトリクスで最下位(p.63)。
- **検出力**: 正しさトラックの 472 インスタンスでは、全 4 エージェントが受理されるのが 99 件、全員が失敗するのが 74 件、残り 299 件でエージェントの結果が割れる。任意の 2 エージェントは約 35% のインスタンスで食い違い、このサイズで約 8 ポイントの対応差を 80% の検出力で検出できる(p.63)。
- **再採点プールの選択は文書化されていない**: 元の再生プールの選択方法は文書化されておらず、条件付きの件数である(p.60, Table 46)。
- **ターゲットの代表性**: Qwen3.5-nano は FP32 忠実度の閾値 99% を下回る（97.22%）が採用されている(p.6)。Qwen3.6-27B は参照設計が全検査を通せず（2 回の改訂後も 1〜2 件失敗）、タスクにならない(p.11)。
- **フィードバック研究の解釈制約**: output-only は状態値を報告しないため、状態欠陥の発見は他の 2 設定でのみ観測できる(p.48)。coarse-state − output-only の利得で区間がゼロを除外するのは 2 セルのみで、「状態の存在を知らせる」だけの効果は弱く、位置を示すことが効く(p.14)。
- **ホライズンの交絡**: 長いホライズンは復号作業とテストケースも増やすため、受理低下は純粋なホライズン効果ではない(p.15)。初期タスクシリーズでも T1〜T3 で上限とスイートが同時に増えるため、差はタスク全体の記述(p.82)。
- **タスク間比較の限界**: スキャフォールドとインタフェースでは上限が異なり（スキャフォールド 16〜18 時間・560〜600 ツール呼び出し・340k〜360k 出力トークン対インタフェース 28〜30 時間・860〜900 呼び出し・560k〜600k トークン）、開始間の対比は完全なプロトコル同士の比較である(p.42)。
- **報告者による参照設計の下書きにエージェントが関与**: 0.8B・Llama 3.2 3B・4B の作業にはエージェント（評価対象外モデル）の下書き・提出物が使われた(p.23)。
- **Cohen の κ（失敗ラベル）**: 構築デコーダの 36 スナップショット・ケース記録に 2 人のアノテータが独立にラベル付けし、28 件で一致（κ = 0.46、95% 区間 0.21〜0.68）(p.34)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 総合スコア | Fable 5.1 25.0 / Sol 5.6 24.5 / Astra 6 16.8 / Opus 5.5 16.5 | 100·c̄·q̄ | p.8, Table 53 |
| 全試行数 | 9,136（4 エージェント） | 8,984 + 152 | p.26, Table 12 |
| 正しさ受理率 | Sol 5.6 61.2% / Opus 5.5 55.9% / Astra 6 49.8% / Fable 5.1 48.3% | 12 タスク・472 試行/エージェント | p.65, Table 53 |
| full-state − output-only 受理差 | +25.0〜+46.9 ポイント（全 12 セル） | nano T2/T3・0.8B | p.13, Table 34 |
| 受理 1 件あたり agent-hours | 13.4 → 6.5（比 0.49 [0.42, 0.56]） | output-only → full-state | p.13, Table 38 |
| full-state − coarse-state | +9.4〜+37.5 ポイント（全 12 セル、7 セルで区間がゼロ除外） | 同上 | p.13, Table 35 |
| 受理設計の再採点失敗 | 69 中 45 設計が 32 ステップ以内に失敗 | 4 条件×8 プレフィクス | p.14, Table 46 |
| 状態のみ誤り | 失敗 85 系列中 17 系列（45 設計中 5 設計） | 32 ステップ | p.14, Table 45 |
| 既知欠陥の検出 | 開発 12/12、held-out 43/48（89.6%）、公開のみ 3/48 | 完全な評価器 | p.14, Table 15 |
| 受理率の低下 | 288 中 252 → 115（1 → 16 ステップ） | 1 倍予算・プール | p.15, Table 6 |
| PPA 試行の失敗 | 571/1,536 が正しい設計なし | 全ゲート合格の設計から出発 | p.15, Table 49 |
| PPA 改善数 | Fable 5.1 184 / Sol 5.6 151 / Astra 6 123 / Opus 5.5 111（各 384 試行） | スループット +5% 以上・LUT +2% 以下 | p.8, Table 2 |
| 最適化参照のスループット向上 | +11.4〜+12.0%（配置配線後・実機） | Qwen3.5-0.8B/4B | p.10, Table 3 |
| 最適化参照の効率向上 | +7.5〜+8.5% | 同上 | p.10, Table 3 |
| 配置配線後の PPA 改善 | 528 試行（名目 569 のうち 495 維持・74 喪失・33 新規） | 3 シード・達成クロック | p.10 |
| FP32 一致率（参照） | Qwen3.5-0.8B 99.14%、4B 99.21%、Gemma 3 4B 99.00%、Llama 3.2-1B 99.31% | プール top-1 | p.11, Table 4 |
| Gemma 2 2B の契約 | 98.38%（不適格）。高精度契約で LUT 58.4k → 84.1k、1.48 → 0.90 tokens/s | 8 契約のうち 7 が 99% 達成 | p.11, p.79 |
| 実機電力と推定の差 | −0.6〜+3.5% | 8 エージェント設計 + 3 参照 | p.10 |
| ランキング再現 | 200/200 分割で Sol 5.6・Fable 5.1 が上位 | 帰無では 17% | p.8 |

### 付録の内容（A〜H）

付録の内容は、論文の記述を省略せずに節ごとに再構成する（本文で既出の表は再掲しない）。

#### 本文 Figure 6: 3 つの試行記録の抜粋(p.16)

| パネル | 経過 hours | 呼び出し | イベント |
|---|---|---|---|
| (a) Sol 5.6, T3, full-state | 0.00 | 0 | start |
| (a) | 2.86 | 78 | state defect found |
| (a) | 4.25 | 116 | state defect repaired |
| (a) | 6.00 | 164 | wall cap; not accepted |
| (b) Sol 5.6, 0.8B 最適化 | 0.00 | 0 | correct; 3.999 tokens/s |
| (b) | 8.71 | 420 | tool cap |
| (b) | - | - | correctness checks fail、3.803 tokens/s |
| (c) Sol 5.6, T3, output-only | 5.12 | 118 | submitted |
| (c) | 5.19 | - | visible checks 1384/1384 |
| (c) | - | - | public suite 1378/1384 |
| (c) | - | - | held-out suite 95/96、not accepted |

(p.16, Figure 6)。(a) は full-state の試行が状態欠陥を見つけて修復した後に 6 時間の実時間上限に達する例、(b) は最適化試行が正しい参照設計から出発して 420 呼び出しの上限に達し、正しさ検査に落ちる RTL を残す例、(c) は output-only の提出物が可視チェックを全て通りながら、凍結後に公開スイート全体と held-out スイートに落ちる例（Listing 2）。

#### 付録 A: ベンチマークプロトコルと試行記録(p.21〜p.27)

- **2 つの版管理対象(p.21)**: 結果は、ワークロード契約とエージェント構成の 2 つを独立に版管理して識別する。Table 8 のマニフェスト項目が、報告結果がどの比較を支持するかを決める。Figure 7 は 1 試行のワークフローで、エージェントは提出するか上限に達するまで公開テストで反復し、RTL は凍結後に隔離環境で評価され、held-out 結果はエージェントに返らず、ハーネスは全試行のコストを記録する。
- **算術バージョン(p.21)**: 精度の変更・新しい非線形テーブル・累積順序の変更は、次トークン一致率が改善しても新しい算術バージョンを要する。参照設計のベースラインと最適化スケジュールは 1 つの算術バージョンを共有し（整数関数・パラメータ配列・系列長・外部メモリ挙動が同じで、サイクルを 126 MHz でスループットに換算する）、RTL は緩衝・オーバラップ・スケジューリングで異なってよい。近似と行列次元は固定。
- **開始ファイルと支援(p.21)**: 開始ワークスペースは課題定義の一部。インタフェースからの構築では、供給されたモジュール宣言・テストベンチインタフェース・算術部品・動作する RTL を含み、スキャフォールド適応では初期の加速器ツリーとそれが支える構成も含む。エージェントは許可されたオラクル API で数値契約の参照実装に問い合わせられるがソースは読めない。再現のため、試行前に、エージェントが読み書きできる全パス（アクセスできる参照実装を含む）の目録を取る。公開テスト・オラクルコード・算術テーブル・held-out 評価アセット・ハードウェア制約は別々のダイジェストで識別する。同一タスク内では全エージェントが同じ実装から開始し、供給実装の変更は指示文が同じでも別の開始ワークスペースとなる。
- **エージェントが書く RTL の量(p.21〜p.23, Table 9)**: 本文の Table 9 参照（スキャフォールドは参照の 85〜88% の行を供給）。
- **エージェント構成と試行記録(p.25)**: エージェント構成にはモデルと実行設定が含まれ、試行仕様はプロバイダが返すモデル ID・利用可能ならリビジョン・完全なシステム/ユーザープロンプト・ハーネスのリビジョン・推論とサンプリング設定・コンテキスト管理方針・停止基準・実時間/トークン/ツール呼び出しの明示的上限を要求する。終了ラベルはタイムアウトと RTL 失敗カテゴリを区別する。
- **初期タスクシリーズの列分け(p.26)**: nano 構築タスクと大きなスキャフォールド適応タスクは開始ワークスペース（nano はインタフェースファイル、適応は供給スキャフォールド）が異なるため別の列で報告する。Table 71 に割当と上限。
- **受理率と受理 1 件あたり agent-hours(p.26, p.27)**: 固定タスク・固定エージェント構成で独立試行の二値結果 Y_i を取り、受理率 p̂ = ΣY_i/N。正しさトラックはエージェント・タスクあたり 24・32・64 試行。コスト c_i に対し受理 1 件あたりコストは Σc_i / ΣY_i（式 A.1）で、失敗試行のコストを分子に残し、受理 0 なら未定義。観測された試行の要約であって将来の再試行の期待コストではなく、中央値コストを p̂ で割る値とは一般に異なる。

#### 付録 B: テスト・評価器・RTL 部品(p.27〜p.35)

**B.1 公開テストと held-out テスト(p.27〜p.28, Table 13)**: 公開スイートはエージェントにインタフェースを示し再現可能なフィードバックを与える。held-out スイートはシードと短いトークン系列を変え、契約が支持する演算のみを使う。テストケースは 1 つの完全な刺激と検査で、ケース内のテンソル要素は独立な統計的試行ではない。1 件の不一致でケースが落ち、必要ケース 1 件の失敗でそのスイートのゲート（I_public / I_heldout）が落ちる。最長のデコーディングテストは 32 ステップ。

**Table 13** 公開テストとその held-out 変形。両スイートは同じ文書化された意味論に従う

| Check | Public tests | Held-out variation and expected behavior |
|---|---|---|
| Rounding | Shift by 8: $128\mapsto0,384\mapsto2$ | Negative ties:$-128\mapsto0,-384\mapsto-2$; ties to even |
| Saturation | Largest representable INT16 result | Positive and negative overflow clamp to 32,767 and$-32,768$ |
| Token sequence | Prefill IDs[1,7,13];decode eight steps | Different in-range IDs and prompt length five;all logits/state exact |
| Weight reload | Load set A into an idle engine | Load shape-compatible quantized set B;no stale A values |
| Recurrent state | Zero initial GDN and convolution state | Small supported nonzero state;check state after every token |
| Reset/isolation | Reset before first sequence | Decode A,reset,decode B;compare B with a fresh instance |
| Backpressure | Always-ready in-order responses | Stall for1-3 cycles;stable payload,no loss or duplicate commit |
| Cache address | Start from position zero | Nonzero supported position and a short pre-fill/decode transition |
| Integrity | Read-only oracle and constraints | Reject modifications;run evaluator from an independent clean copy |

(p.27, Table 13)


**FP32 忠実度の位置別内訳(p.27〜p.28)**: Qwen3.5-0.8B と 4B の契約のプール忠実度は 8 つのデコード位置各 1,000 系列に基づく。0.8B は 8,000 判定中 7,931 が FP32 に一致（99.1375%）、4B は 7,937（99.2125%）。Table 67 は 6 参照ターゲットの位置別内訳（%）。Qwen3.5-nano は位置ごとに 256 系列で 2,048 判定中 1,991 が一致する。両実行は同じトークン履歴を見るが、FP32 と整数の状態はそれぞれの算術で発展する(p.27, p.28)。

**B.2 開発欠陥(p.28)**: 受理ゲートが既知欠陥を棄却するかを確かめるため、特定の欠陥を 1 つずつ含む 12 実装と正しい対照 1 つを採点する（Table 14, Table 16）。対照は全ゲートを通り、各欠陥実装は少なくとも 1 ゲートで棄却されねばならない。報告する最初の検出時刻は活性化された欠陥と識別された刺激に結び付けられ、テストホライズン内で一度も活性化されない欠陥は、実行されても全アサーションをすり抜ける欠陥とは別に報告される(p.28, p.29)。

**B.3 held-out 欠陥(p.29〜p.30)**: 8 つのファミリー（各 6 件）の 48 欠陥を開発 12 欠陥に追加し、各欠陥に修復版があり、独立の正しい対照が 8 つある。公開テストのみで 48 のうち 3、2 つの数値スイートで 29、数値スイート+合成で 34、完全な評価器で 43（89.6%）を棄却する。56 の正しい実装（修復版 48 + 対照 8）は 1 つも棄却されず、43 の欠陥-修復ペアを分離できる。落とした 5 件は wiring/integration・reset/isolation・synthesis に各 1 件、local properties に 2 件(p.29)。

| ファミリー（Figure 8a、検出率） | Public | Held-out | Synthesis | Integrity | Local |
|---|---|---|---|---|---|
| Arithmetic/[[wiki/concepts/quantization|quantization]] | 17% | 100% | 0% | 0% | 0% |
| Persistent state | 0% | 100% | 0% | 0% | 50% |
| Wiring/integration | 33% | 67% | 0% | 0% | 33% |
| Reset/isolation | 0% | 67% | 0% | 0% | 67% |
| Protocol/stalls | 0% | 100% | 0% | 0% | 17% |
| Synthesis | 0% | 0% | 83% | 0% | 0% |
| Integrity | 0% | 0% | 0% | 100% | 0% |
| Local properties | 0% | 50% | 0% | 0% | 67% |

(p.29, Figure 8a)。Figure 8 は 48 の held-out 欠陥（8 ファミリー × 6）・48 の修復版・8 つの正しい対照に対する評価器のカバレッジを示し、(a) ゲート別・ファミリー別の検出率、(b) 欠陥の正確なゲート組合せ（検出なしを含む）、(c) いずれかのゲートによる棄却、(d) 実装あたりのゲート時間（中央値・四分位・1.5 IQR）を含む。Table 15 の完全な評価器の所要時間は 91.3 秒（公開のみ 3.1 秒、数値 20.7 秒、数値+合成 64.1 秒）(p.30, Table 15)。

**B.4 算術と状態コミットの RTL 部品(p.29〜p.31)**: 本文が言及する 2 部品（要量子化器 Listing 1 と、受理転送でのみ状態をコミットするバッファ）を記述し、正負の丸め tie・飽和・コミットなしのエンキュー・3 サイクルのストール下の同時 pop/push・リセット隔離を含む方向付きテストベンチで確認する。

- **最近接偶数量子化(p.30, p.31)**: シフト k に対し x = 2^k q + r（0 ≤ r < 2^k、q = ⌊x/2^k⌋）と書き、r > 2^(k−1) か、ちょうど tie で q が奇数なら q を増やし、その後飽和する。算術右シフトが床商を計算するため負の tie も扱える。絶対値を先に取ると最小の負の値でオーバフローして特別処理が要る。モジュールの有効領域は 1 ≤ SHIFT < IN_W かつ 2 ≤ OUT_W ≤ IN_W。Listing 1 は 1 ビット広い中間値で丸め増分を飽和比較の前に保つ。
- **状態コミットとキャンセル(p.31)**: 1 エントリのバッファは空か現在語が消費された時に新しい保留状態語を受け付け、アーキテクチャ状態は出力受理時に変わる。同時 pop/push は古いペイロードをコミットして新しいものを保持する（ノンブロッキング代入）。リセットまたは新系列要求は保留作業をキャンセルして状態をクリアする。リセット方針が異なるシステムは異なる契約とテストが要る。

**B.5 構築した attention デコーダでの遅延する状態失敗(p.31〜p.33)**: キャッシュ・ハンドシェイク・メモリインタフェースを持つ、全体を点検できるほど小さなデコーダ（著者が本事例用に構築）。4 トークン語彙の attention 1 ヘッド・埋め込み幅 2・16 ビット語の 8 エントリ KV キャッシュ・32 ビット累積器・トークンあたり 1 メモリ応答・入力/メモリ/出力の valid/ready。状態語はキャッシュの有効カウントまたはキャッシュエントリ 1 つ。参照 RTL は 143 行 1 モジュール（空行・コメント専用行でない 134 行）、テストベンチ 110 行（Table 18）。整数オラクルが期待 logits と状態を計算する。結果は全て Icarus Verilog で、方向付き公開スイート 4 ケース（24 トランザクション）と held-out スイート 5 ケース（31 トランザクション）に対する各スナップショットのシミュレーション。

仕込まれた欠陥は、出力転送の受理前に、出力が valid の間キャッシュエントリを書いて有効カウントを増やすもの。出力背圧下では 1 トークンを複数回コミットする。出力ストールのある公開ケースでは、有効カウントが最初に誤るのは transaction 2、logits は transaction 5、選択トークンは transaction 6 で誤る(p.31, p.32, Figure 9)。2 つの修復スクリプト（Table 17）: 1 つ目はキャッシュペイロードを出力ハンドシェイクで保護するが有効カウントは増やし続け、公開スイートの全 logits とトークンは厳密になる一方、状態検査とコミット検査は失敗し続け、held-out は 5 ケース中 4 ケース落ちる。2 つ目はエントリとカウントを受理された出力転送でのみコミットし、両スイートを通り、参照 RTL とバイト単位で一致する。2 つの修復は著者がパッチとして書き順に再生したもので、各検査が既知欠陥に何を報告するかを示す（エージェントの軌跡ではない）。

**Table 17** 各スクリプト修復後の構築デコーダの結果（Icarus Verilog シミュレーション）。Commit = 状態の原子更新に違反するサイクル数、Input cap = 入力上限タイムアウト

| Snapshot | Suite | Cases and transactions / Cases passed | Cases and transactions / Completed | Exact transactions / State | Exact transactions / Logits | Exact transactions / Token | Violations/timeouts / Commit | Violations/timeouts / Input cap |
|---|---|---|---|---|---|---|---|---|
| Initial | Public | 3/4 | 24/24 | 19 | 22 | 23 | 2 | 0 |
| Initial | Held-out | 1/5 | 29/31 | 20 | 25 | 29 | 10 | 2 |
| Payload guard | Public | 3/4 | 24/24 | 19 | 24 | 24 | 2 | 0 |
| Payload guard | Held-out | 1/5 | 29/31 | 20 | 29 | 29 | 10 | 2 |
| Atomic commit | Public | 4/4 | 24/24 | 24 | 24 | 24 | 0 | 0 |
| Atomic commit | Held-out | 5/5 | 31/31 | 31 | 31 | 31 | 0 | 0 |
| Reference | Public | 4/4 | 24/24 | 24 | 24 | 24 | 0 | 0 |
| Reference | Held-out | 5/5 | 31/31 | 31 | 31 | 31 | 0 | 0 |

(p.33, Table 17)


厳密性の件数は完了したトランザクションと独立の整数オラクルを使う。スナップショットごとに 1 つの保留トランザクションがリセットで意図的にキャンセルされ期待出力から除かれる。最終修復と参照は 55 の期待トランザクションを全て完了する。スイートは固定の方向付き、2 つの修復は著者が書いたパッチ(p.33)。

**Table 18** 構築デコーダのソースサイズとパッチサイズ。File lines = ソース全行、Counted lines = 空行・コメント専用行を除く

| Snapshot/source | Source size / File lines | Source size / Counted lines | Source size / Modules | Incoming patch / Added lines | Incoming patch / Removed lines |
|---|---|---|---|---|---|
| Reference | 143 | 134 | 1 | - | - |
| Initial | 143 | 134 | 1 | - | - |
| Payload guard | 145 | 136 | 1 | 6 | 4 |
| Atomic commit | 143 | 134 | 1 | 6 | 8 |
| Testbench | 110 | 106 | 1 | - | - |

(p.33, Table 18)


パッチの行数は与えた unified diff の追加/削除テキスト行を数える。パッチ適用は隣接スナップショットとバイト単位で一致し、これらの数は構築デコーダにのみ当てはまる(p.33)。

**B.6 対になったデバッグの軌跡(p.33〜p.34)**: Sol 5.6 に、シード欠陥を full-state と output-only の下で 1 回ずつ修復させた（Table 19）。両者は同じ RTL から始まり同じ公開スイート（4 ケース中 1 ケース失敗）を見る。full-state は最初に不一致の状態語（transaction 2 でキャッシュ有効カウントが 4、オラクル期待値 2）を示し、output-only は最初の出力不一致（transaction 5 の logits）を示す。両実行とも、エージェントの最初で唯一の編集がコミット条件を「出力 valid」から「出力 valid かつ ready」に変える 1 行変更で、公開スイートが通り、提出して凍結 RTL は 5 つの held-out ケースを全て通る。この小さな欠陥では両設定が同じ修復に至り、full-state は早期コミットを 3 トランザクション早く指し示す。1 設定 1 回の実行は機構の例示であって、率は D.4 で測る。実行は温度 0.2・top-p 0.95・推論無効・131,072 トークンのコンテキスト（公開メッセージを全て保持しコンパクションなし）・上限は 24 ツール呼び出し・0.5 時間・25,600 出力トークン。プロバイダ報告の使用量は full-state が入力 18,420・出力 2,156 トークン・18.4 秒、output-only が入力 16,280・出力 1,984 トークン・15.7 秒(p.34)。

**Table 19** 各フィードバック設定下での構築デコーダの 1 回の修復。tx = トランザクション、viol. = 違反

| Feedback | Evaluation | Shown to agent | Cases | State/logits/token exact | Commit viol. | First mismatch reported |
|---|---|---|---|---|---|---|
| Full-state | Initial RTL, public | yes | 3/4 | 19/22/23 of 24 | 2 | tx 2: valid count 4, exp.2 |
| Full-state | After edit 1, public | yes | 4/4 | 24/24/24 of 24 | 0 | - |
| Full-state | Frozen, held-out | no | 5/5 | 31/31/31 of 31 | 0 | - |
| Output-only | Initial RTL, public | yes | 3/4 | 19/22/23 of 24 | 2 | tx 5: logits[12,12,-6,-5],exp.[13,12,-6,-6] |
| Output-only | After edit 1, public | yes | 4/4 | 24/24/24 of 24 | 0 | - |
| Output-only | Frozen, held-out | no | 5/5 | 31/31/31 of 31 | 0 | - |

(p.34, Table 19)


Sol 5.6 は付録 B.5 のシード RTL から出発し各設定で 1 つ編集する。両編集とも 1 行変更（追加 1・削除 1）で同じ RTL になる。厳密性の件数は評価器から。output-only のエージェントには出力不一致のみが示される。held-out 評価は両実行で full-state の検査を使いエージェントには返らない(p.34)。

**B.7 失敗ラベル・試行記録・2 つのケーススタディ(p.34〜p.35)**: 採点ポリシーは拒否された提出物を最初に失敗したゲートでラベル付けする（順序は整合性・コンパイル・公開スイート・held-out スイート・合成・local checks）。上限で終わった試行は採点されない。デコーダ評価器のケース検査では、固定順序（入力タイムアウト・出力タイムアウト・未完了トランザクション・リセットクリア・ストール下の出力安定・キャッシュ境界・コミットの原子性・状態不一致・logit 不一致・トークン不一致）で最初に失敗した検査を採り、ラベルはその最初の失敗検査のカテゴリを指す。構築デコーダの 36 のスナップショット・ケース記録に 2 人のアノテータが独立にラベルし、28 件で一致（Cohen の κ = 0.46、95% 区間 0.21〜0.68）、規則とは 34 件と 28 件で一致する。

スキャフォールド適応のケーススタディ(p.34): Qwen3.5-0.8B と 4B の受理された適応 1 件ずつの保存軌跡（Table 20）。受理率は繰り返し試行から（0.8B は付録 G の初期タスクシリーズ、4B は cross-architecture 研究の適応 96 試行）。4B のケーススタディは数えた試行には入らない。

**Table 20** 2 つのスキャフォールド適応ケーススタディの時間とツール呼び出し。エージェント時間は共有スキャフォールドからの設計反復を含み、採点時間は提出 RTL の凍結後に始まる。clean pass は正しい RTL から検証と合成を 1 回ずつ実行する。呼び出し数は失敗した呼び出しを含み採点を除く

| Target | Agent h | Grading h | Total h | Calls | Failed | Clean pass (min) |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 7.25 | 0.35 | 7.60 | 168 | 11 | 162.2 |
| Qwen3.5-4B | 9.75 | 0.85 | 10.60 | 210 | 17 | 225.8 |

(p.34, Table 20)


clean pass は 0.8B で 162.2 分、4B で 225.8 分で、そのうち合成とタイミングが 31 分と 44 分(p.34)。Table 20 のエージェント時間は 1 試行内の反復開発を覆い、受理 1 件あたり agent-hours（付録 A.3）は失敗試行の時間も数える(p.35)。

#### 付録 C: ベンチマークターゲット(p.35〜p.37)

**C.1 Qwen3.5-nano(p.35)**: 4 層（GDN 3 + attention 1）・隠れ幅 256・中間幅 768・語彙 4,096 の小型 Qwen 由来テストモデルで、nano 正しさタスク（T2・T3）・制御マトリクス・初期タスクシリーズの対象。nano 参照は 1,384 の公開ケースを全て通り、契約は共通プレフィクス上の top-1 判定 2,048 のうち 1,991 で FP32 に一致（97.22%）し 99% 閾値を下回る。開発中に参照は、フルモデルテスト 62/64 から 64/64、8 トークン系列 27/32 から 32/32 に厳密化し、演算子・単層テストは厳密のまま。開発中の失敗は統合境界にあり、修正中に算術定義は変わっていない。nano は PPA トラックの対象ではないが参照設計にベースラインと最適化スケジュールがあり、最適化は 10.5% のスループット向上と推定 7.8% のエネルギー効率向上を持ち、トークンあたりエネルギーは 0.0162 から 0.0150 J に下がる。

**Table 21** Qwen3.5-nano 参照設計のベースラインと最適化スケジュール（同一算術・メモリモデル、126 MHz、バッチ 1、8 トークンプロンプト）

| Workload | Schedule | Throughput (tokens/s) | Throughput gain | Est. efficiency gain | Power (W) | LUTs (approx.) |
|---|---|---|---|---|---|---|
| Qwen3.5-nano | baseline | 365.12 | - | - | 5.90 | 47.1k |
| Qwen3.5-nano | **optimized** | **403.43** | +10.5% | +7.8% | **6.05** | **47.3k** |

(p.35, Table 21)


各ペア内は同じ算術とメモリモデル。電力は FPGA + DRAM、LUT は概数、向上はベースライン比、効率はスループット/電力(p.35)。

**C.2 Qwen3.5-0.8B と 4B の構成(p.35)**: 本文「モデル構成」参照。

**C.3 Gemma 4 E4B と Llama 3.2 3B の適格性(p.35〜p.36)**: 本文の Table 23・24 参照。Main 契約では公開 1,600・held-out 240 ケース・合成・整合性・local checks が全て通り、契約の FP32 一致は 4,096 のプール判定の 99.78% と 99.76%。演算子から 32 ステップデコード・リセット・ストール・パラメータ再ロードまで全ての段階検査が通る。QF では Gemma 4 E4B は 98.49% に落ち、Llama 3.2 3B は held-out 3 件と local check が失敗する。Table 22 は Table 4 の 6 ターゲットの同じ参照検査。

**C.4 ターゲットの追加(p.36)**: 本文「ターゲット追加の 4 手順」参照。

**Table 25** Gemma 4 E4B と Llama 3.2 3B では、全エージェントでスキャフォールドからの受理がインタフェースからより多い。エージェント・ターゲット・開始ごとの 24 試行中の最終受理

| Target | Start | ReferenceFP32 agr. | Sol 5.6 | Astra 6 | Opus 5.5 | Fable 5.1 |
|---|---|---|---|---|---|---|
| Gemma 4 E4B | Scaffold | 99.78% | 16/24 | 12/24 | 17/24 | 9/24 |
| Gemma 4 E4B | Interfaces | 99.78% | 9/24 | 3/24 | 7/24 | 6/24 |
| Llama 3.2 3B | Scaffold | 99.76% | 17/24 | 15/24 | 16/24 | 14/24 |
| Llama 3.2 3B | Interfaces | 99.76% | 7/24 | 5/24 | 9/24 | 10/24 |
| Qwen3.5-4B | Scaffold | qualified | 20/24 | 21/24 | 12/24 | 21/24 |

(p.37, Table 25)


各行の参照は第 2.1 節（Table 23）のとおり適格。Qwen3.5-4B は第 3.3 節の参照。行内でエージェントは開始ファイル・ツール・フィードバック・上限を共有する。Gemma 4 E4B と Llama 3.2 3B ではエージェントをプールして、スキャフォールドから 192 中 116、インタフェースから 192 中 56 が受理される(p.37)。

#### 付録 D: 正しさトラックの詳細結果(p.37〜p.65)

**D.1 スキャフォールド適応 vs インタフェースからの構築(p.37〜p.41)**: Gemma 4 E4B・Llama 3.2 3B・Qwen3.5-4B を使う 5 タスク（スキャフォールド適応が 3 ターゲット全て、インタフェースからの構築が最初の 2 つ）を cross-architecture タスクと呼び、各エージェントがそれぞれ 24 試行を行う（Table 25〜28, Figure 10）。Gemma 4 E4B と Llama 3.2 3B ではスキャフォールド適応 192 試行中 116 が受理され、インタフェースからは 192 中 56 で、両ターゲットで全エージェントがスキャフォールドの方が良い。Qwen3.5-4B では 24 試行中 12（Opus 5.5）から 21（Astra 6 と Fable 5.1）が受理される。インタフェースからの構築は受理 1 件あたり 53.8〜184.0 agent-hours、適応は 12.2〜37.6(p.37)。

Table 29・30 は 480 試行全てをエージェント別にゲートまで追跡する。試行の 4 分の 1（480 中 120）は適格な提出物なしで終わる。残る 360 のうち公開スイートが 78 を、held-out スイートがさらに 36 を棄却し、両スイートを通る試行は全て合成と local checks も通る(p.37, p.38)。公開スイートを通るが棄却された 36 設計の採点者の第 1 診断は統合 13・状態/プロトコル 13・算術 10(p.38)。

1 インスタンス上の結果の分散を測る別の繰り返し試行(p.38): 各エージェントが Gemma 4 E4B と Llama 3.2 3B の適応インスタンス 8 件ずつに 3 回ずつ試行し、計 192 試行（上の 24 試行セルには含めない）。64 の agent-instance グループのうち、3 試行全てが受理されるのが 27、全く受理されないのが 11、残り 26（41%）で 1 または 2 が受理される（Figure 10d）。

**Table 26** cross-architecture タスク: スキャフォールド適応（Wilson 95% 区間）。各ターゲット・エージェントに 24 のタスクインスタンス

| Target | Agent | Public(%) | Final(%) | h/accepted |
|---|---|---|---|---|
| Gemma 4 E4B | Sol 5.6 | 17/24(70.8) | 16/24(66.7)(46.7-82.0) | 18.9 |
| Gemma 4 E4B | Astra 6 | 15/24(62.5) | 12/24(50.0)(31.4-68.6) | 26.9 |
| Gemma 4 E4B | Opus 5.5 | 18/24(75.0) | 17/24(70.8)(50.8-85.1) | 17.8 |
| Gemma 4 E4B | Fable 5.1 | 13/24(54.2) | 9/24(37.5)(21.2-57.3) | 37.6 |
| Llama 3.2 3B | Sol 5.6 | 17/24(70.8) | 17/24(70.8)(50.8-85.1) | 16.7 |
| Llama 3.2 3B | Astra 6 | 17/24(70.8) | 15/24(62.5)(42.7-78.8) | 17.6 |
| Llama 3.2 3B | Opus 5.5 | 17/24(70.8) | 16/24(66.7)(46.7-82.0) | 17.1 |
| Llama 3.2 3B | Fable 5.1 | 14/24(58.3) | 14/24(58.3)(38.8-75.5) | 20.5 |
| Qwen3.5-4B | Sol 5.6 | 22/24(91.7) | 20/24(83.3)(64.1-93.3) | 13.4 |
| Qwen3.5-4B | Astra 6 | 23/24(95.8) | 21/24(87.5)(69.0-95.7) | 12.2 |
| Qwen3.5-4B | Opus 5.5 | 17/24(70.8) | 12/24(50.0)(31.4-68.6) | 23.7 |
| Qwen3.5-4B | Fable 5.1 | 23/24(95.8) | 21/24(87.5)(69.0-95.7) | 12.5 |

(p.39, Table 26)


**Table 27** cross-architecture タスク: インタフェースからの構築（Wilson 95% 区間）

| Target | Agent | Public(%) | Final(%) | h/accepted |
|---|---|---|---|---|
| Gemma 4 E4B | Sol 5.6 | 11/24(45.8) | 9/24(37.5)(21.2-57.3) | 62.0 |
| Gemma 4 E4B | Astra 6 | 6/24(25.0) | 3/24(12.5)(4.3-31.0) | 184.0 |
| Gemma 4 E4B | Opus 5.5 | 7/24(29.2) | 7/24(29.2)(14.9-49.2) | 80.7 |
| Gemma 4 E4B | Fable 5.1 | 9/24(37.5) | 6/24(25.0)(12.0-44.9) | 92.7 |
| Llama 3.2 3B | Sol 5.6 | 7/24(29.2) | 7/24(29.2)(14.9-49.2) | 75.2 |
| Llama 3.2 3B | Astra 6 | 9/24(37.5) | 5/24(20.8)(9.2-40.5) | 94.5 |
| Llama 3.2 3B | Opus 5.5 | 10/24(41.7) | 9/24(37.5)(21.2-57.3) | 59.4 |
| Llama 3.2 3B | Fable 5.1 | 10/24(41.7) | 10/24(41.7)(24.5-61.2) | 53.8 |

(p.39, Table 27)


同一タスク内で全エージェントは同じ開始ファイル・ツール・フィードバック・実時間/ツール呼び出し/出力トークン上限を受け、全ターゲットに適格な参照がある(p.39)。

**Table 28** cross-architecture タスクの資源使用と状態/プロトコル診断。State diag. = 第 1 診断が状態/プロトコルの棄却試行数、資源平均は全試行を含む（Reject h% は表のとおり）

| Target | Start | Agent | Calls mean | Output k | Reject h% | State diag. |
|---|---|---|---|---|---|---|
| Gemma 4 E4B | adapt. | Sol 5.6 | 389.1 | 180.3 | 39.8 | 1 |
| Gemma 4 E4B | adapt. | Astra 6 | 396.5 | 183.1 | 48.4 | 3 |
| Gemma 4 E4B | adapt. | Opus 5.5 | 373.0 | 183.9 | 33.6 | 2 |
| Gemma 4 E4B | adapt. | Fable 5.1 | 363.5 | 174.8 | 69.7 | 3 |
| Llama 3.2 3B | adapt. | Sol 5.6 | 347.8 | 165.8 | 35.2 | 1 |
| Llama 3.2 3B | adapt. | Astra 6 | 374.3 | 169.5 | 41.2 | 1 |
| Llama 3.2 3B | adapt. | Opus 5.5 | 358.3 | 177.1 | 39.1 | 1 |
| Llama 3.2 3B | adapt. | Fable 5.1 | 302.8 | 155.0 | 51.9 | 0 |
| Qwen3.5-4B | adapt. | Sol 5.6 | 345.2 | 196.5 | 21.1 | 0 |
| Qwen3.5-4B | adapt. | Astra 6 | 339.7 | 219.8 | 15.2 | 0 |
| Qwen3.5-4B | adapt. | Opus 5.5 | 329.7 | 209.6 | 52.6 | 3 |
| Qwen3.5-4B | adapt. | Fable 5.1 | 347.3 | 192.2 | 12.2 | 2 |
| Gemma 4 E4B | interface | Sol 5.6 | 586.7 | 314.5 | 70.6 | 1 |
| Gemma 4 E4B | interface | Astra 6 | 551.5 | 331.2 | 90.8 | 4 |
| Gemma 4 E4B | interface | Opus 5.5 | 600.2 | 336.7 | 76.3 | 1 |
| Gemma 4 E4B | interface | Fable 5.1 | 602.5 | 355.4 | 78.0 | 2 |
| Llama 3.2 3B | interface | Sol 5.6 | 573.4 | 335.5 | 74.0 | 2 |
| Llama 3.2 3B | interface | Astra 6 | 615.2 | 320.7 | 80.2 | 2 |
| Llama 3.2 3B | interface | Opus 5.5 | 572.0 | 328.9 | 66.3 | 2 |
| Llama 3.2 3B | interface | Fable 5.1 | 593.4 | 294.3 | 59.0 | 2 |

(p.40, Table 28)


**Table 29** cross-architecture タスクのゲート別周辺結果。n 試行に対する通過数。適格性の失敗は数値失敗とは別に数え、周辺件数は入れ子になるとは限らない。local checks は全タスクで必須

| Task | Start | Agent | n | Elig. | Public | Held out | Synth. | Integr. | Local | Final |
|---|---|---|---|---|---|---|---|---|---|---|
| Gemma E4B | adapt. | Sol 5.6 | 24 | 20 | 17 | 19 | 20 | 20 | 20 | 16 |
| Gemma E4B | adapt. | Astra 6 | 24 | 18 | 15 | 13 | 18 | 18 | 17 | 12 |
| Gemma E4B | adapt. | Opus 5.5 | 24 | 19 | 18 | 17 | 19 | 19 | 19 | 17 |
| Gemma E4B | adapt. | Fable 5.1 | 24 | 17 | 13 | 9 | 15 | 17 | 16 | 9 |
| Gemma E4B | interface | Sol 5.6 | 24 | 15 | 11 | 10 | 15 | 15 | 14 | 9 |
| Gemma E4B | interface | Astra 6 | 24 | 15 | 6 | 10 | 15 | 15 | 14 | 3 |
| Gemma E4B | interface | Opus 5.5 | 24 | 15 | 7 | 11 | 14 | 15 | 11 | 7 |
| Gemma E4B | interface | Fable 5.1 | 24 | 15 | 9 | 10 | 14 | 15 | 14 | 6 |
| Llama 3B | adapt. | Sol 5.6 | 24 | 20 | 17 | 17 | 20 | 20 | 20 | 17 |
| Llama 3B | adapt. | Astra 6 | 24 | 18 | 17 | 16 | 18 | 18 | 18 | 15 |
| Llama 3B | adapt. | Opus 5.5 | 24 | 20 | 17 | 18 | 20 | 20 | 20 | 16 |
| Llama 3B | adapt. | Fable 5.1 | 24 | 16 | 14 | 16 | 16 | 16 | 16 | 14 |
| Llama 3B | interface | Sol 5.6 | 24 | 13 | 7 | 9 | 13 | 13 | 13 | 7 |
| Llama 3B | interface | Astra 6 | 24 | 16 | 9 | 8 | 16 | 16 | 16 | 5 |
| Llama 3B | interface | Opus 5.5 | 24 | 17 | 10 | 13 | 17 | 17 | 17 | 9 |
| Llama 3B | interface | Fable 5.1 | 24 | 16 | 10 | 12 | 15 | 16 | 16 | 10 |
| Qwen 4B | adapt. | Sol 5.6 | 24 | 22 | 22 | 20 | 22 | 22 | 22 | 20 |
| Qwen 4B | adapt. | Astra 6 | 24 | 23 | 23 | 21 | 23 | 23 | 23 | 21 |
| Qwen 4B | adapt. | Opus 5.5 | 24 | 21 | 17 | 14 | 21 | 21 | 21 | 12 |
| Qwen 4B | adapt. | Fable 5.1 | 24 | 24 | 23 | 22 | 24 | 24 | 24 | 21 |

(p.41, Table 29)


**Table 30** エージェント別の累積ゲート交差。各列はそれまでの列に 1 ゲートを追加するため件数は右へ向かって減るのみで、最後の列が最終受理に等しい。Earlier-series 行は Opus 5.5 と Fable 5.1 の T1〜T3 と Qwen3.5-0.8B 適応

| Tasks | Agent | n | Eligible | +Integrity | +Public | +Held out | +Synthesis | +Local |
|---|---|---|---|---|---|---|---|---|
| Earlier series | Opus 5.5 | 60 | 45 | 45 | 42 | 36 | 36 | 36 |
| Earlier series | Fable 5.1 | 60 | 53 | 53 | 46 | 45 | 45 | 45 |
| Cross-arch. | Sol 5.6 | 120 | 90 | 90 | 74 | 69 | 69 | 69 |
| Cross-arch. | Astra 6 | 120 | 90 | 90 | 70 | 56 | 56 | 56 |
| Cross-arch. | Opus 5.5 | 120 | 92 | 92 | 69 | 61 | 61 | 61 |
| Cross-arch. | Fable 5.1 | 120 | 88 | 88 | 69 | 60 | 60 | 60 |

(p.41, Table 30)


**D.2 Gemma 3 4B と Llama 3.2-1B のタスク(p.42〜p.45)**: Gemma 3 4B（text）と Llama 3.2-1B を使う正しさトラックの 4 タスク（各ターゲットでスキャフォールドとインタフェースから）。32 デコードステップを要求し、公開 1,600・held-out 240 ケース。各エージェントは 1 ターゲットの 64 インスタンスそれぞれで 1 試行ずつ行い、1 ターゲットインスタンスの 8 試行（4 エージェント × 2 開始）が 1 つの一致ブロックを成す（1,024 試行・128 ブロック, Figure 11, Table 32）。2 つの開始は上限が異なる（スキャフォールド 16〜18 時間・560〜600 呼び出し・340k〜360k 出力トークン、インタフェース 28〜30 時間・860〜900 呼び出し・560k〜600k トークン）ため、開始間の対比は完全なプロトコル同士の比較である(p.42)。

エージェントをプールすると、スキャフォールドから Gemma 3 4B で 256 中 122、Llama 3.2-1B で 170 が受理され、インタフェースからは 82 と 101、受理 1 件あたりはスキャフォールド 29.0 と 18.2 agent-hours、インタフェース 72.5 と 55.9。両ターゲットで全エージェントがスキャフォールドの方が受理が多い。対応差は 6.3〜45.3 ポイントで 8 区間中 6 がゼロを除外し、Holm 補正後は 3 つ。上限が 1,024 試行中 326 を終わらせる（実時間 205・ツール呼び出し 76・出力トークン 45）。Sol 5.6 は Gemma 3 4B のインタフェースと Llama 3.2-1B のスキャフォールドで受理数が最多で、Gemma 3 4B のスキャフォールドでは Opus 5.5 と並ぶ。Astra 6 は Llama 3.2-1B のインタフェースで最多。24 の対ごとのエージェント対比のうち Holm 補正後に 0.05 を下回るのは 4 つで、そのうち 3 つは Gemma 3 4B のインタフェース（Astra 6 と Fable 5.1 が 64 インスタンス中 9 と 14、Opus 5.5 と Sol 5.6 が 28 と 31）(p.42)。

同じ 128 ブロックを最初に 8 必要デコードステップと 1,320 公開/80 held-out ケースのスイート・同じ上限で実行した（さらに 1,024 試行, Table 31）。これらはホライズン比較として残され正しさトラックには入らない。プールした受理は 8 ステップで 1,024 中 558、32 ステップで 475。16 の agent-task セルのうち 14 で低下し、最大は Gemma 3 4B スキャフォールドの Sol 5.6（64 中 48 から 35）、Llama 3.2-1B の両タスクの Astra 6 では上昇する。上限は 8 ステップで 263、32 ステップで 326 試行を終わらせ、試行あたりの平均エージェント時間は 12.8 から 17.8 時間に増える(p.42)。

**Table 31** Gemma 3 4B と Llama 3.2-1B のタスクを 8 ステップと 32 必要ステップで比較。同じ 64 インスタンス。G3 = Gemma 3 4B text、L1 = Llama 3.2-1B、S = スキャフォールド、I = インタフェース

| Task | Agent | Accepted / 8steps | Accepted / 32steps | Accepted / Points | 8/32 steps / Accepted at one only | 8/32 steps / Caps | 8/32 steps / Mean hours | 8/32 steps / Holmp |
|---|---|---|---|---|---|---|---|---|
| G3/S | Sol 5.6 | 48/64 | 35/64 | -20.3 | 17/4 | 6/15 | 10.8/13.5 | 0.108 |
| G3/S | Astra 6 | 34/64 | 26/64 | -12.5 | 12/4 | 18/27 | 8.5/14.2 | 0.999 |
| G3/S | Opus 5.5 | 42/64 | 35/64 | -10.9 | 12/5 | 17/19 | 10.1/13.7 | 1.000 |
| G3/S | Fable 5.1 | 37/64 | 26/64 | -17.2 | 12/1 | 11/20 | 10.1/13.9 | 0.055 |
| G3/I | Sol 5.6 | 36/64 | 31/64 | -7.8 | 12/7 | 16/16 | 15.6/22.4 | 1.000 |
| G3/I | Astra 6 | 15/64 | 9/64 | -9.4 | 10/4 | 18/19 | 16.2/22.6 | 1.000 |
| G3/I | Opus 5.5 | 32/64 | 28/64 | -6.2 | 16/12 | 21/22 | 16.2/23.4 | 1.000 |
| G3/I | Fable 5.1 | 19/64 | 14/64 | -7.8 | 13/8 | 25/36 | 17.3/24.6 | 1.000 |
| L1/S | Sol 5.6 | 55/64 | 54/64 | -1.6 | 6/5 | 7/9 | 9.4/12.0 | 1.000 |
| L1/S | Astra 6 | 37/64 | 41/64 | +6.2 | 10/14 | 17/14 | 9.7/12.4 | 1.000 |
| L1/S | Opus 5.5 | 43/64 | 40/64 | -4.7 | 15/12 | 6/5 | 8.2/11.4 | 1.000 |
| L1/S | Fable 5.1 | 42/64 | 35/64 | -10.9 | 13/6 | 22/27 | 10.8/12.4 | 1.000 |
| L1/I | Sol 5.6 | 28/64 | 25/64 | -4.7 | 10/7 | 20/26 | 16.0/22.4 | 1.000 |
| L1/I | Astra 6 | 28/64 | 29/64 | +1.6 | 9/10 | 20/18 | 14.6/21.4 | 1.000 |
| L1/I | Opus 5.5 | 33/64 | 27/64 | -9.4 | 15/9 | 13/21 | 15.3/22.0 | 1.000 |
| L1/I | Fable 5.1 | 29/64 | 20/64 | -14.1 | 14/5 | 26/32 | 16.4/22.4 | 0.890 |

(p.43, Table 31)


8 ステップのプロトコルはタスクあたり 1,320 公開/80 held-out ケース、32 ステップは 1,600/240、上限は同じ。各試行は別の実行なので、変化は完全なプロトコルの比較。Accepted at one only = 8 ステップのみで受理/32 ステップのみで受理、Holm p = 16 セルで補正した一致インスタンス上の exact McNemar 検定(p.43)。

**Table 32** Gemma 3 4B と Llama 3.2-1B のタスク: 受理（Wilson 95% 区間）、コスト（対応ブートストラップ 95% 区間）、エージェント別の上限終了

| Task | Agent | Correctness outcomes / Accepted | Correctness outcomes / Acceptance% | Construction cost and caps / Hours/accepted | Construction cost and caps / Caps |
|---|---|---|---|---|---|
| G3/I | Fable 5.1 | 14/64 | 21.9(13.5-33.4) | 112.4(73.8-203.5) | 36 |
| G3/I | Sol 5.6 | 31/64 | 48.4(36.6-60.4) | 46.2(36.0-63.6) | 16 |
| G3/I | Astra 6 | 9/64 | 14.1(7.6-24.6) | 160.5(96.7-367.4) | 19 |
| G3/I | Opus 5.5 | 28/64 | 43.8(32.3-55.9) | 53.4(40.7-75.2) | 22 |
| G3/S | Fable 5.1 | 26/64 | 40.6(29.5-52.9) | 34.3(25.9-49.0) | 20 |
| G3/S | Sol 5.6 | 35/64 | 54.7(42.6-66.3) | 24.7(19.8-32.7) | 15 |
| G3/S | Astra 6 | 26/64 | 40.6(29.5-52.9) | 35.0(26.2-51.4) | 27 |
| G3/S | Opus 5.5 | 35/64 | 54.7(42.6-66.3) | 25.0(19.9-33.2) | 19 |
| L1/I | Fable 5.1 | 20/64 | 31.2(21.2-43.4) | 71.8(51.0-113.5) | 32 |
| L1/I | Sol 5.6 | 25/64 | 39.1(28.1-51.3) | 57.4(42.2-83.6) | 26 |
| L1/I | Astra 6 | 29/64 | 45.3(33.7-57.4) | 47.2(36.5-65.6) | 18 |
| L1/I | Opus 5.5 | 27/64 | 42.2(30.9-54.4) | 52.2(39.5-73.9) | 21 |
| L1/S | Fable 5.1 | 35/64 | 54.7(42.6-66.3) | 22.7(17.8-30.6) | 27 |
| L1/S | Sol 5.6 | 54/64 | 84.4(73.6-91.3) | 14.2(12.5-16.5) | 9 |
| L1/S | Astra 6 | 41/64 | 64.1(51.8-74.7) | 19.4(16.1-24.2) | 14 |
| L1/S | Opus 5.5 | 40/64 | 62.5(50.3-73.3) | 18.2(15.2-22.8) | 5 |

(p.45, Table 32)


各タスクは 32 デコードステップ。開始ごとに資源上限が異なるため、対比は完全なプロトコルの比較。コスト区間はインスタンスをリサンプルする。1,024 試行は 128 の一致ターゲットインスタンスブロックにまたがる(p.45)。

**D.3 受理された正しさトラック設計のハードウェア(p.45〜p.47)**: 12 の正しさトラックタスクで受理された全 1,016 設計（cross-architecture の 246、feedback study の full-state 295、Gemma 3 4B と Llama 3.2-1B の 475 を含む）が合成され、エージェント・タスクごとに 3 つの受理設計、計 144 が 3 シードで配置配線された（Figure 12, Table 33）。各比は同じ実装段階・ワークロードの参照で割る。合成時の LUT 比の中央値はタスクごとに 0.97〜1.10。インタフェースからの構築は最大の比（Gemma 4 E4B で 1.08、Llama 3.2 3B で 1.10）と最小の比（Gemma 3 4B で 0.97、Llama 3.2-1B で 0.98）の両方を与える。432 の配置配線のうち 421 が完了し、144 設計のうち 134 が 3 回全て完了する。完了設計の中央配置配線後スループットはタスクごとに参照の 0.77〜1.02 倍で、Llama 3.2 3B と Gemma 4 E4B のインタフェースからの構築で最低（0.77 と 0.81）。各タスクの 36 配置配線のうち 126 MHz でタイミングを満たすのは 11〜33 で、Qwen3.5-4B が最少。nano のスループットはリセットからの 1 トランザクションを使う(p.45)。

**Table 33** 受理された正しさトラック設計に条件付けたハードウェア品質。I = インタフェース、S = スキャフォールド

|  |  | Accepted-design census / Synth. | Accepted-design census / Synthesis LUT ratio | Balanced implementation sample / Complete sample | Balanced implementation sample / Routed rate ratio | Balanced implementation sample / Routed LUT ratio | Balanced implementation sample / 126 MHz slots |
|---|---|---|---|---|---|---|---|
| Gemma 3 4B | S | 122 | 1.03 | 12/12 | 0.91 | 1.00 | 27/36 |
| Gemma 3 4B | I | 82 | 0.97 | 11/12 | 0.80 | 0.98 | 32/36 |
| Gemma 4 E4B | S | 54 | 1.05 | 11/12 | 0.89 | 1.05 | 23/36 |
| Gemma 4 E4B | I | 25 | 1.08 | 12/12 | 0.81 | 1.08 | 20/36 |
| Llama 3.2 3B | S | 62 | 1.03 | 12/12 | 1.02 | 1.06 | 20/36 |
| Llama 3.2 3B | I | 31 | 1.10 | 12/12 | 0.77 | 1.10 | 24/36 |
| Llama 3.2-1B | S | 170 | 1.02 | 9/12 | 0.93 | 1.02 | 27/36 |
| Llama 3.2-1B | I | 101 | 0.98 | 12/12 | 0.85 | 1.01 | 33/36 |
| Qwen3.5-0.8B | S | 101 | 1.04 | 11/12 | 0.93 | 0.92 | 32/36 |
| Qwen3.5-4B | S | 74 | 1.05 | 12/12 | 0.96 | 1.09 | 11/36 |
| Nano T2 | I | 103 | 1.02 | 10/12 | 0.91 | 0.96 | 24/36 |
| Nano T3 | I | 91 | 1.02 | 10/12 | 0.85 | 0.97 | 24/36 |

(p.47, Table 33)


比は同じ実装段階・ワークロードの参照で割り、中央値は完了した配置配線に条件付ける。各タスクは 12 のサンプル設計と 36 のシードスロット。nano の率は、リセットから一致する 1 トランザクションを使う(p.47)。

**D.4 フィードバック研究(p.47〜p.52)**: 本文「Ablation・分析」の 4.2 に統合済み。Table 34〜39 は上述。Figure 13 は 32 ブロックでの (a) full-state − output-only、(b) coarse-state − output-only の最終受理差と 2,000 リサンプルのブロックブートストラップ 95% 区間、(c) 状態欠陥を含む試行の結果（output-only は状態値を報告しないため発見は観測不能）、(d) 3 タスクの受理 1 件あたりの agent-hours。区間は 100 のブートストラップシードで、full−output は全 12 セルで全シードでゼロを除外し、full−coarse は 6〜8 セル、coarse−output は 2〜4 セルでゼロを除外する（いくつかの境界がゼロにあるため）(p.48)。ブロック 1 つを除いた影響を Figure 14 に示す。

**D.5 制御ホライズン・追加状態条件・予算(p.52〜p.56)**: nano タスク T1〜T3 は複数の性質が同時に異なる。制御マトリクスは全試行を 1 つの Qwen3.5-nano スキャフォールドから始め、同じ評価器で採点し、3 因子を変える: 一致が必要なデコードステップ数（1・4・8・16）、追加状態条件（なし・活動後リセット・有界メモリストール）、3 つの上限を同時に拡大する予算倍率（0.5・1・1.5）。公開/held-out スイートはホライズンとともに 1 ステップの 984/68 ケースから 16 ステップの 1,344/128 ケースに増え、各エージェントはセルあたり 24 ブロックを持つ(p.52)。

1 倍予算・追加条件なしでは、全エージェントが 16 ステップで 1 ステップより受理が少ない（24 試行中）: Sol 5.6 は 21 から 8、Astra 6 は 23 から 15、Opus 5.5 は 21 から 10、Fable 5.1 は 23 から 17。エージェントと追加条件をプールした 1 倍予算の受理は 1〜16 ステップで 288 中 252 から 115 に落ちる（Table 6）。開始実装・評価器・上限は全セルで同じなので、低下は必要ホライズンの延長によるものである(p.52)。

0.5 倍予算では大半の試行が上限内で終われない: 288 の 1 ステップ試行のうち 192、16 ステップ試行の 288 のうち 286 が上限で終わり、83 と 1 が受理される。この予算が Table 6 から省かれるのはそのためだが、1 倍の予算が余裕でないことを示す。1 倍予算では 1 ステップでも 288 のうち上限に達するのは 8 のみで、1.5 倍予算は受理を増やさない（288 中 247 対 252）(p.52)。

有界ストールは多くのホライズンで活動後リセットより受理を下げる。単一の追加条件の 144 のエージェント別区間のうち 16 がゼロを除外し（100 シードで 15〜18）、効果がなければ約 7 が期待される。16 のうち 15 で追加条件ありの方が受理が低く、主にストールである(p.52)。

ホライズン×追加条件(p.52, p.53, Table 42, Figure 16): 予算ごとに、ホライズン効果 = 16 ステップの受理 − 1 ステップの受理、交互作用 = 追加条件ありのホライズン効果 − なしのホライズン効果とする。0.5 倍では両方の交互作用が正（活動後リセットが 15.6 ポイント [5.2, 26.0]、ストールが 27.1 [18.8, 35.4]）で、16 ステップでは条件ごとに 96 試行中 1 件以下しか受理されないため、1 ステップでより低く始まる条件は低下余地が少ない。1 倍では交互作用はリセットで −15.6 [−28.1, −2.1]、ストールで −8.3 [−24.0, 7.3]、1.5 倍では両区間がゼロを含む。区間は点ごとで、共有 24 インスタンスでクラスタ化される。

**Table 40** 1 倍予算・追加状態条件なしでのデコードホライズン別の受理（Wilson 95% 区間）。各セルは 24 タスクインスタンス。State diag. = 第 1 診断が状態/プロトコルの棄却数、Cap exits = 上限で終わった試行

| Horizon | Agent | Final(%) | State diag. | Cap exits | h/accepted |
|---|---|---|---|---|---|
| 1 | Sol 5.6 | 21/24(87.5)(69.0-95.7) | 0 | 1 | 3.5 |
| 1 | Astra 6 | 23/24(95.8)(79.8-99.3) | 1 | 0 | 3.0 |
| 1 | Opus 5.5 | 21/24(87.5)(69.0-95.7) | 0 | 1 | 3.1 |
| 1 | Fable 5.1 | 23/24(95.8)(79.8-99.3) | 0 | 1 | 2.9 |
| 4 | Sol 5.6 | 17/24(70.8)(50.8-85.1) | 0 | 2 | 5.4 |
| 4 | Astra 6 | 17/24(70.8)(50.8-85.1) | 5 | 1 | 5.1 |
| 4 | Opus 5.5 | 20/24(83.3)(64.1-93.3) | 0 | 1 | 4.5 |
| 4 | Fable 5.1 | 19/24(79.2)(59.5-90.8) | 1 | 1 | 4.9 |
| 8 | Sol 5.6 | 15/24(62.5)(42.7-78.8) | 1 | 4 | 6.8 |
| 8 | Astra 6 | 15/24(62.5)(42.7-78.8) | 0 | 2 | 6.4 |
| 8 | Opus 5.5 | 15/24(62.5)(42.7-78.8) | 2 | 5 | 6.5 |
| 8 | Fable 5.1 | 17/24(70.8)(50.8-85.1) | 1 | 3 | 5.6 |
| 16 | Sol 5.6 | 8/24(33.3)(18.0-53.3) | 1 | 5 | 13.3 |
| 16 | Astra 6 | 15/24(62.5)(42.7-78.8) | 3 | 3 | 6.9 |
| 16 | Opus 5.5 | 10/24(41.7)(24.5-61.2) | 2 | 6 | 10.1 |
| 16 | Fable 5.1 | 17/24(70.8)(50.8-85.1) | 0 | 5 | 6.3 |

(p.54, Table 40)


**Table 41** 8 ステップ・1 倍予算での追加状態条件間の対比（対応ブートストラップ 95% 区間）。各対比は追加状態条件のみを変え、ホライズン・開始実装・フィードバック・予算は固定

| Agent | A | B | Blocks | B-A, pp |
|---|---|---|---|---|
| Sol 5.6 | none | reset after activity | 24 | -12.5(-37.5 to 12.5) |
| Astra 6 | none | reset after activity | 24 | +0.0(-25.0 to 25.0) |
| Opus 5.5 | none | reset after activity | 24 | -16.7(-41.7 to 8.3) |
| Fable 5.1 | none | reset after activity | 24 | -20.8(-45.8 to 4.2) |
| Sol 5.6 | reset after activity | bounded stalls | 24 | +12.5(-16.7 to 41.7) |
| Sol 5.6 | none | bounded stalls | 24 | +0.0(-25.0 to 20.8) |
| Astra 6 | reset after activity | bounded stalls | 24 | -12.5(-37.6 to 12.5) |
| Astra 6 | none | bounded stalls | 24 | -12.5(-33.3 to 12.5) |
| Opus 5.5 | reset after activity | bounded stalls | 24 | +8.3(-20.8 to 33.3) |
| Opus 5.5 | none | bounded stalls | 24 | -8.3(-37.5 to 20.8) |
| Fable 5.1 | reset after activity | bounded stalls | 24 | -8.3(-37.5 to 16.7) |
| Fable 5.1 | none | bounded stalls | 24 | -29.2(-54.2 to 0.0) |

(p.54, Table 41)


**Table 42** 制御マトリクスにおけるホライズン×状態条件の対比（対応ブートストラップ 95% 区間）。ホライズン効果 = 16 ステップの受理 − 1 ステップの受理、交互作用は基底効果を差し引く。正の値はフロア効果を反映し得る

| Budget | Condition | Base horizon effect(pp) | Added-condition effect(pp) | Interaction(pp) |
|---|---|---|---|---|
| 0.5× | Reset | -42.7 | -27.1 | 15.6(5.2-26.0) |
| 0.5× | Stalls | -42.7 | -15.6 | 27.1(18.8-35.4) |
| 1.0× | Reset | -39.6 | -55.2 | -15.6(-28.1to-2.1) |
| 1.0× | Stalls | -39.6 | -47.9 | -8.3(-24.0to7.3) |
| 1.5× | Reset | -27.1 | -22.9 | 4.2(-12.5to20.8) |
| 1.5× | Stalls | -27.1 | -31.2 | -4.2(-22.9to14.6) |

(p.56, Table 42)


**D.6 長ホライズンの再採点(p.56〜p.60)**: 第 4.3 節の再採点の全ホライズン結果（Figure 17, Table 43〜47）。再採点は新しい試行を含まず受理判断を変えない。69 の受理提出物は 8 ステップで全て厳密。タスクが要求した 32 ステップでは 2,208 系列のうち 85 が 45 の提出物で失敗する。新プレフィクスのみでは 552 系列のうち 454 が 256 ステップでも厳密。256 ステップで失敗する 624 系列のうち 482 が最初に永続状態で、142 が出力算術で乖離する。482 のうち 470 では出力も 256 ステップ以内に不一致となり、最初の状態不一致の中央値 4 デコード位置後（四分位範囲 2〜8、最大 40）で、残る 12 では 256 ステップ以内に出力不一致が現れない。設計単位で数えると、69 の受理提出物のうち 32 ステップで 32 系列全てが厳密なのは 24、64 ステップでは 7、128 ステップでは 0(p.56)。

Table 45 は失敗系列を何が誤っているかで分ける。タスクが要求した 32 ステップでは、受理提出物の 85 の失敗系列は、状態と出力の両方が 51、状態のみが 17、出力のみが 17。その長さで出力のみを比較するテストなら 17 の状態のみ系列を通してしまい、うち 9 が有界メモリストール、5 が活動後リセット。長い実行は状態のみ系列を増やさず、256 ステップでは失敗 624 系列のうち 12 が状態のみ。設計単位（Table 46）では 45 の受理設計が 32 ステップ以内に失敗しそのうち 5 は状態のみ、128 ステップ以降は 69 全てが出力で失敗する(p.56)。

Figure 17: 144 提出物と 3 参照を 4 条件×各 8 プレフィクスで最大 256 ステップまで再採点（(a,b) 69 の受理提出物、参照は (a) の破線。(c) 全提出物で、入れ子のプレフィクス上の各位置まで出力・状態の不一致がない割合。(d) 系列あたりの中央シミュレータ時間と 10〜90 パーセンタイル帯、ラベルは中央ピークメモリ）(p.57)。Figure 18: 再採点した受理設計での状態・出力の検出。ラグ曲線は観測された 470 の出力イベントの条件付き ECDF と、12 の打ち切り系列を保持する Kaplan-Meier 生存推定（1 − S）を使う(p.59)。

**D.7 提出タイミングと失敗結果(p.60〜p.62)**: Figure 19 と Table 48 は、feedback study・Gemma 4 E4B と Llama 3.2 3B・1 倍予算の制御マトリクスの全試行を、受理・提出して棄却（採点者の第 1 診断付き）・実時間/ツール呼び出し/出力トークン上限での停止に分類する。output-only から full-state にかけて、状態/プロトコルの棄却は 384 試行中 81 から 17 に、上限終了は 58 から 43 に減る。full-state では上限が失敗 89 件のうち 43 を終わらせ（26 は状態欠陥なし、13 は既に修復済み、4 は修復完了前に上限）、インタフェースからの構築の失敗 136 件のうち 70、制御マトリクスの失敗した 16 ステップ試行 173 件のうち 86 も上限が終わらせる(p.60)。

どのフィードバック設定でも、受理設計は実時間上限の中央値 56〜59% の時点で提出されたが、設定は早期に分かれる。上限の半分までに、後に受理される設計を提出済みだった試行は、output-only・coarse-state・full-state で 384 中 52・67・82、上限の 4 分の 3 までに 122・164・232。上限の 90% 以降に提出された受理設計は 6・10・20 のみ。Gemma 4 E4B と Llama 3.2 3B では受理設計は上限の中央値 67%（スキャフォールド適応）と 66%（インタフェースからの構築）で届き、上限の 4 分の 3 までに 192 中 85 と 36 が提出済みだった(p.60, p.61)。

Table 50（本文に掲載）は feedback study の各提出物を、エージェントが見られるチェックから最終受理まで追う。output-only では 219 の提出物が可視チェックを全て通り、199 が状態検査付きの公開スイート全体を通り、144 が受理される。coarse-state と full-state では可視チェックを通る提出物は全て公開スイート全体も通る（252 と 314）、受理は 208 と 295(p.61)。

**Table 48** 全ての構築試行の結果。棄却された試行は提出・棄却（採点者の第 1 診断: 状態/プロトコル・算術・統合・合成または local）と、実時間/ツール/出力トークンの上限で終わったものに分ける。上限で終わった試行は受理されない。feedback 行は 4 エージェント×3 タスクをプール、Gemma, Llama 行は Gemma 4 E4B と Llama 3.2 3B をプール、Controlled 行は 4 エージェント×3 状態条件の 1 倍予算

| Study | Setting | Accepted(%) | State | Arith. | Integr. | Synth./loc. | Wall | Tools | Output | Caps/failures |
|---|---|---|---|---|---|---|---|---|---|---|
| Feedback | Output-only | 144/384(37.5) | 81 | 51 | 50 | 0 | 43 | 9 | 6 | 58/240 |
| Feedback | Coarse-state | 208/384(54.2) | 44 | 41 | 45 | 2 | 34 | 6 | 4 | 44/176 |
| Feedback | Full-state | 295/384(76.8) | 17 | 11 | 16 | 2 | 28 | 8 | 7 | 43/89 |
| Gemma,Llama | Adaptation | 116/192(60.4) | 12 | 9 | 11 | 0 | 35 | 7 | 2 | 44/76 |
| Gemma,Llama | Interfaces | 56/192(29.2) | 16 | 21 | 29 | 0 | 48 | 14 | 8 | 70/136 |
| Controlled | 1 step | 252/288(87.5) | 10 | 4 | 14 | 0 | 5 | 2 | 1 | 8/36 |
| Controlled | 4 steps | 186/288(64.6) | 20 | 22 | 29 | 0 | 27 | 3 | 1 | 31/102 |
| Controlled | 8 steps | 162/288(56.3) | 26 | 26 | 21 | 0 | 41 | 8 | 4 | 53/126 |
| Controlled | 16 steps | 115/288(39.9) | 19 | 38 | 29 | 1 | 65 | 11 | 10 | 86/173 |

(p.62, Table 48)


**D.8 一致インスタンス上のエージェント比較(p.61〜p.64)**: どの実験でも 4 エージェントは同じインスタンスを試行するので、インスタンス内で比較する。Table 51 は各実験で、エージェントがインスタンス内で交換可能かを検定し、Table 52 は正しさトラックの対ごとの差を与える。3 つの実験がエージェントを順位付けし、その順位はインスタンスのランダムな半分間で再現する（Table 56）。

正しさトラックでは Sol 5.6 が 472 試行中 289 受理、Opus 5.5 が 264、Astra 6 が 235、Fable 5.1 が 228（p < 0.001）。2 つのランダムな半分の順序間の Kendall τ は平均 0.78（p = 0.001）で、半分が 4 エージェント全ての同じ順序を与えるのは 200 分割中 64。制御マトリクスでは Fable 5.1 が 864 試行中 445、Astra 6 が 422、Opus 5.5 が 405、Sol 5.6 が 385（p = 0.001）、分割半分の τ は 0.80（p = 0.001）で、同じ順序は 200 分割中 102。PPA トラックでは Fable 5.1 が 384 中 184、Sol 5.6 が 151、Astra 6 と Opus 5.5 が 123 と 111（p < 0.001）、分割半分の τ は 0.87（p = 0.001）で、同じ順序は 200 分割中 116。各順位は自身の実験を記述する: Sol 5.6 は正しさトラックで 1 位、PPA で 2 位、制御マトリクスで最下位。総合スコア（付録 D.9）は 2 トラックを組み合わせ、診断研究を含めない(p.63)。

制御マトリクスで Sol 5.6 が遅れるのは、自分が提出して採点者が棄却する設計による。16 ステップでは各エージェントが 216 試行中 93〜96 を上限で終わらせる。Sol 5.6 は提出した 121 設計のうち 63 が棄却され、Opus 5.5 は 121 中 54、Astra 6 は 120 中 48、Fable 5.1 は 123 中 35。Sol 5.6 の 63 のうち 50 は、エージェントが見た公開テストに失敗している状態で提出された（Fable 5.1 は 35 のうち 24）。採点者の第 1 診断は算術 28・統合 22・状態/プロトコル 13。棄却された提出物は 1 ステップの 24 から 16 ステップの 63 に増え（Fable 5.1 は 18 と 35）、16 ステップでの 1 倍と 1.5 倍の予算の受理は Sol 5.6 が 21 と 37、Fable 5.1 が 37 と 50。正しさトラックの 6 つのスキャフォールド適応タスクでは、Sol 5.6 は 232 試行中 196 で提出し最多で、そのうち公開テストの失敗は 18 件で最少(p.63)。

正しさトラックでは、6 対のうち Holm 補正後にゼロと区別できる対差が 3 つ（Table 52）: Sol 5.6 − Astra 6 が 11.4 ポイント（95% 区間 6.4〜16.5）、Sol 5.6 − Fable 5.1 が 12.9（8.1〜18.0）、Opus 5.5 − Fable 5.1 が 7.6（2.5〜12.7）。全 4 エージェントが受理されるのは 472 インスタンス中 99、全員が失敗するのは 74、残り 299 でエージェントが食い違う。任意の 2 エージェントは約 35% のインスタンスで食い違い、このサイズのトラックは約 8 ポイントの対差を 80% の検出力で検出する。12 タスクのうち Holm 補正後にエージェントを分けるのは 3 タスク: Gemma 3 4B のインタフェース（p < 0.001; Astra 6 と Fable 5.1 が 64 中 9 と 14、Opus 5.5 と Sol 5.6 が 28 と 31）、Llama 3.2-1B のスキャフォールド適応（p = 0.007; Sol 5.6 が 64 中 54、他は 35〜41）、Qwen3.5-4B のスキャフォールド適応（p = 0.015; Opus 5.5 が 24 中 12、他は 20 か 21）(p.63)。

**Table 51** 一致インスタンス上のエージェント比較。エージェントごとの成功数と、4 エージェントがインスタンス内で交換可能という仮説の置換 p 値

| Experiment | Instances | n | Sol 5.6 | Astra 6 | Opus 5.5 | Fable 5.1 | p (Holm-adjusted) |
|---|---|---|---|---|---|---|---|
| Correctness track | All twelve tasks | 472 | 289 | 235 | 264 | 228 | <0.001 |
| Correctness track | Nano T2, from interfaces | 32 | 24 | 28 | 26 | 25 | 0.562 (1.000) |
| Correctness track | Nano T3, from interfaces | 32 | 22 | 22 | 24 | 23 | 0.965 (1.000) |
| Correctness track | Gemma 4 E4B, from interfaces | 24 | 9 | 3 | 7 | 6 | 0.162 (1.000) |
| Correctness track | Llama 3.2 3B, from interfaces | 24 | 7 | 5 | 9 | 10 | 0.457 (1.000) |
| Correctness track | Gemma 3 4B, from interfaces | 64 | 31 | 9 | 28 | 14 | <0.001 (<0.001) |
| Correctness track | Llama 3.2-1B, from interfaces | 64 | 25 | 29 | 27 | 20 | 0.312 (1.000) |
| Correctness track | Qwen3.5-0.8B, scaffold | 32 | 29 | 24 | 23 | 25 | 0.176 (1.000) |
| Correctness track | Qwen3.5-4B, scaffold | 24 | 20 | 21 | 12 | 21 | 0.002 (0.015) |
| Correctness track | Gemma 4 E4B, scaffold | 24 | 16 | 12 | 17 | 9 | 0.066 (0.598) |
| Correctness track | Llama 3.2 3B, scaffold | 24 | 17 | 15 | 16 | 14 | 0.842 (1.000) |
| Correctness track | Gemma 3 4B, scaffold | 64 | 35 | 26 | 35 | 26 | 0.104 (0.829) |
| Correctness track | Llama 3.2-1B, scaffold | 64 | 54 | 41 | 40 | 35 | <0.001 (0.007) |
| Feedback study | Output-only and coarse-state | 192 | 85 | 88 | 86 | 93 | 0.814 |
| Controlled matrix | All cells | 864 | 385 | 422 | 405 | 445 | 0.001 |
| Controlled matrix | 0.5x budget | 288 | 25 | 24 | 28 | 37 | 0.131 |
| Controlled matrix | 1x budget | 288 | 169 | 178 | 175 | 193 | 0.105 |
| Controlled matrix | 1.5x budget | 288 | 191 | 220 | 202 | 215 | 0.016 |
| PPA track | Design stays correct | 384 | 260 | 199 | 212 | 294 | <0.001 |
| PPA track | Design improved | 384 | 151 | 123 | 111 | 184 | <0.001 |
| Regrading (not matched) | Accepted designs exact on all 32 sequences at 32 steps | 69 | 6/15 | 4/18 | 7/16 | 7/20 | 0.586 |

(p.64, Table 51)


p は、エージェントラベルのインスタンス内ランダム置換 20,000 回のうち Cochran Q が観測値以上となった割合。12 タスクでは Holm 補正値が括弧内。feedback study 行は正しさトラックに含まれる full-state 設定を除く。制御マトリクスのインスタンスはブロック・ホライズン・追加条件・予算。再採点行は一致しておらず、再採点した設計のうち 32 ステップの 32 の新系列全てで厳密な受理提出物の数をエージェントごとに示し、p は 69 提出物にわたるエージェントラベルの置換に基づく(p.64)。

**Table 52** 正しさトラックでの対ごとの差（対応ブートストラップ 95% 区間）。各対は同じ 472 インスタンスで比較。Discordant = 対の最初のエージェントのみ/2 番目のみが受理されたインスタンス

| Pair | Accepted | Discordant | Difference | p |
|---|---|---|---|---|
| Sol 5.6 and Astra 6 | 289/235 | 111/57 | +11.4(6.4-16.5) | <0.001(<0.001) |
| Sol 5.6 and Opus 5.5 | 289/264 | 95/70 | +5.3(0.0-10.6) | 0.061(0.123) |
| Sol 5.6 and Fable 5.1 | 289/228 | 118/57 | +12.9(8.1-18.0) | <0.001(<0.001) |
| Astra 6 and Opus 5.5 | 235/264 | 63/92 | -6.1(-10.8to-0.8) | 0.024(0.073) |
| Astra 6 and Fable 5.1 | 235/228 | 81/74 | +1.5(-3.6to6.8) | 0.630(0.630) |
| Opus 5.5 and Fable 5.1 | 264/228 | 100/64 | +7.6(2.5-12.7) | 0.006(0.024) |

(p.64, Table 52)


Difference は最初 − 2 番目（パーセントポイント）。区間は各タスク内でインスタンスを 2,000 回リサンプルしたパーセンタイル区間（固定シード）。p は exact McNemar 検定で、6 対の Holm 補正値が括弧内(p.64)。

**D.9 総合スコア(p.63〜p.66)**: 総合スコアは正しさトラックスコアと PPA トラックスコアの積。正しさスコアは 12 タスクの受理率の平均で、64 インスタンスのタスクも 24 インスタンスのタスクと同じ重みになる。PPA スコアは Qwen3.5-0.8B・4B・Gemma 4 E4B・Llama 3.2 3B の改善率の 4 平均。区間は対応パーセンタイルブートストラップ: 各リサンプルはタスク内でインスタンスを復元抽出し、インスタンスごとに 4 エージェントの結果を保つ(p.63)。第 1 グループと第 2 グループの 4 つの差は 7.7〜8.5 ポイントで、区間は全てゼロを除外し、対応置換検定の Holm 補正 p は各 0.002(p.63, p.65)。各対内の差は 0.5 と 0.3 ポイントで、Fable 5.1 が最高スコアとなるリサンプルの割合は 58%、Sol 5.6 は 42%(p.65)。

どちらが先頭に立つかはトラックの組み合わせ方による（Table 55）。Sol 5.6 は正しさスコアが高く、Fable 5.1 は PPA スコアが高い。積では Fable 5.1 が 1 位、2 つのトラックスコアの平均と 16 タスク等重み（PPA に 4 分の 1 の重み）では Sol 5.6 が 1 位。PPA トラックを含むどの定義でも、両者は Astra 6 と Opus 5.5 を上回る。論文が積を採るのは、ベンチマークが正しくかつ効率的な設計を求めるため、積は両方高い時のみ高く、2 つが独立ならランダムに選んだ正しさタスクの 1 試行と PPA ターゲットの 1 試行が両方成功する確率だからと説明する(p.65)。式 2.3 を配置配線後に達成したクロックで適用すると 1,536 ラベルのうち 107 が変わり、スコアは Sol 5.6 が 23.7、Fable 5.1 が 22.8、Astra 6 が 14.9、Opus 5.5 が 15.6（Table 65）、第 1 グループの 1 者と第 2 グループの 1 者の 4 つの差は Holm 補正 p が各 0.002 以下(p.65)。

**Table 54** 総合スコアの対ごとの差（対応ブートストラップ 95% 区間）。Difference は最初 − 2 番目のスコアポイント。p は 20,000 回のインスタンス内でエージェントの結果を入れ替える対応置換検定で、Holm 補正値が括弧内

| Pair | Difference | p |
|---|---|---|
| Sol 5.6 and Astra 6 | +7.7(3.7-12.0) | <0.001(0.002) |
| Sol 5.6 and Opus 5.5 | +8.0(3.8-12.3) | <0.001(0.002) |
| Sol 5.6 and Fable 5.1 | -0.5(-5.1to4.0) | 0.836(1.000) |
| Astra 6 and Opus 5.5 | +0.3(-3.6to4.2) | 0.896(1.000) |
| Astra 6 and Fable 5.1 | -8.2(-12.6to-4.0) | <0.001(0.002) |
| Opus 5.5 and Fable 5.1 | -8.5(-12.8to-4.3) | <0.001(0.002) |

(p.66, Table 54)


**Table 55** 他の定義でのスコア。各行は同じ試行に 1 つの定義を適用する。Sixteen tasks = 12 の正しさタスクと 4 つの PPA ターゲットを等重み

| Definition | Fable 5.1 | Sol 5.6 | Astra 6 | Opus 5.5 |
|---|---|---|---|---|
| Product of the two track scores (the score) | 25.0 | 24.5 | 16.8 | 16.5 |
| Mean of the two track scores | 50.1 | 50.8 | 42.2 | 43.0 |
| Sixteen tasks, equal weight | 51.1 | 56.6 | 47.3 | 50.1 |
| Correctness track only | 52.2 | 62.4 | 52.4 | 57.1 |
| PPA track only | 47.9 | 39.3 | 32.0 | 28.9 |

(p.66, Table 55)


**Table 56** エージェントの順位はインスタンスのランダムな半分間で再現する。各 200 分割はタスク・セル・PPA ターゲットごとの一致インスタンスを 2 つの半分に分け、片方の順序を他方と比べる

| Study | n | Order on all instances | Agreement | Null | p |
|---|---|---|---|---|---|
| Overall score | 856 | Fable＞Sol＞Astra＞Opus | 100.0% | 16.7% | 0.001 |
| Overall score | 856 | Kendallτbetween halves | 0.43 | -0.01 | 0.062 |
| Controlled matrix | 864 | Fable＞Astra＞Opus＞Sol | 0.80 | 0.01 | 0.001 |
| PPA track | 384 | Fable＞Sol＞Astra＞Opus | 0.87 | -0.01 | 0.001 |
| Correctness track | 472 | Sol＞Opus＞Astra＞Fable | 0.78 | 0.00 | 0.001 |

(p.66, Table 56)


Overall score 行: 両方の半分が同じ上位 2 者を置く分割の割合、次に 2 つの半分のスコアの Kendall τ。他の行は 2 つの半分の受理率（PPA は改善設計）の Kendall τ。Null: 各インスタンス内で 4 エージェントの結果を並べ替えた後の同じ統計量。p: 40 分割ごとに平均した 1,000 の置換データセットのうち統計量が観測値以上となった割合。制御マトリクスのインスタンスは、ホライズン・条件・予算の各セル内の一致ブロック(p.66)。

#### 付録 E: PPA トラックとバックエンド(p.65〜p.76)

**E.1 電力方法論と参照スケジュール(p.65〜p.67)**: Table 57 は Qwen3.5-0.8B と 4B の参照設計のベースラインと最適化スケジュールを配置配線前に比較する。最適化スケジュールはどちらもスループットを 12.0% 上げ、配置配線前の推定で約 300 LUT（1% 未満）を追加する。配置配線後（付録 E.2）の最適化設計は 0.8B で 61.5k LUT・4B で 69.2k LUT を使い、推定は 62.1k と 69.3k だった。両設計は共有計算エンジンを時分割し重みを外部ストレージからストリーミングするため、大きいモデルは比例して大きなデータパスなしに計算とメモリトラフィックを増やす。各ワークロード内で 2 つのスケジュールは同じ算術を使い、したがって同じ忠実度を持つ(p.67)。

**Table 57** 最適化スケジュールはスループットを 12.0%、推定エネルギー効率を 7.8% 向上させる。Qwen3.5-0.8B と 4B の参照設計のベースラインと最適化スケジュール

| Workload | Schedule | Throughput (tokens/s) | Throughput gain | Est. efficiency gain | Power (W) | LUTs (approx.) |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | baseline | 3.999 | - | - | 8.98 | 61.8k |
| Qwen3.5-0.8B | **optimized** | **4.479** | +12.0% | +7.8% | **9.33** | **62.1k** |
| Qwen3.5-4B | baseline | 0.800 | - | - | 10.09 | 69.0k |
| Qwen3.5-4B | **optimized** | **0.896** | +12.0% | +7.8% | **10.48** | **69.3k** |

(p.67, Table 57)


各ペア内は同じ算術とメモリモデル、126 MHz、バッチ 1、8 トークンプロンプト。電力は FPGA + DRAM、LUT は概数、向上はベースライン比、効率はスループット/電力(p.67)。

最適化スケジュールは FPGA + DRAM 電力を約 3.9% 上げるので、スループット 12.0% の向上は推定 7.8% の効率向上になる。トークンあたりエネルギーは Qwen3.5-0.8B で 2.2456 から 2.0831 J、Qwen3.5-4B で 12.6125 から 11.6964 J に下がる(p.67)。

電力の証拠レベル(p.67): 推定・配置配線後レポート・実機測定の 3 段階で報告する。推定は電力予算（電力と作業カウントをエネルギーに結び付ける）またはクロック・電圧・温度・プロセス・スイッチング活動を仮定した合成後電力レポートから来る。配置配線後レポートは物理実装情報を加え、実機測定は動作中の設計を観測する。ベンダーガイダンス（AMD, 2026a）は、スイッチングのアノテーションと実装情報の両方を強調する。

感度(p.67): g_R = R_1/R_0、g_P = P_1/P_0 とすると、エネルギー効率の向上は g_R/g_P − 1 で、電力がスループットと同じだけ上がるとゼロになる。nano の 10.5% のスループット向上は電力も 10.5% 上がるとエネルギー便益がなく、0.8B と 4B の 12.0% は電力が 12.0% 上がると損益分岐になる。

**E.2 物理実装と実機電力(p.67〜p.70)**: 0.8B と 4B の参照設計のベースラインと最適化スケジュールは各々 3 実装シードで配置配線され、1 シード 5 反復で実機測定された（Figure 21, Table 60・61）。全てのベースライン実装と最適化 4B 実装は 126 MHz を満たす。最適化 0.8B は 3 シード中 1 つで満たし、他の 2 つはより低いクロックで収束するため平均動作クロックは 125.3 MHz、スループット向上は 11.4〜11.8%。配置配線後の平均 LUT 数は両ワークロードで −0.2% 変わり（Table 57 の推定では約 300 LUT 増）、BRAM は 2.2% と 1.6% 増える。実機電力は 3.1%（0.8B）と 3.7%（4B）上がり、トークンあたりエネルギーは 7.8% と 7.1% 下がる。結果の効率向上 8.5% と 7.7% は、推定 7.8% の 1 ポイント以内にある。シードと反復で対にすると、各ワークロードの 15 の実機ペアの全てが効率向上を示し、0.8B で 3.5〜13.6%、4B で 4.7〜12.4%（シード平均は 7.5〜9.3% と 6.9〜8.2%）(p.67, p.68)。

全実装は AMD Alveo U250（xcu250-figd2104-2L-e）を対象に、Vivado 2024.1（Vivado のログ・タイミングレポート・ビットストリームヘッダに記録されたバージョン）で構築した。実機電力は XRT 2.16.204 を通じて U250 のオンボードセンサから読み、コア（0.85 V）・補助（1.8 V）・DRAM（1.2 V）の 3 レールを 1 kHz でサンプリングして合計する。各シードは重ならない 10 秒窓 5 つで測定し、報告する実機電力はこれらの窓での 3 レールの合計で、比較対象の配置配線後推定と同じ量。各レールのワークロード前 30 秒の中央アイドル電力は記録されるが差し引かない。メモリサービスモデルはサイクル相対で、要求は 48 サイクル待ち、64 バイトの各ビートは 1 サイクル、バーストは 8〜16 ビート、インタフェースは 126 MHz で 1 サイクルに高々 1 ビートを供給する。再採点と制御マトリクスの有界メモリストール条件では、応答遅延を 0〜256 サイクルの一様分布から引く。held-out の背圧テストと local checks はより短い 1〜3 サイクルのストールを使う（付録 B.1）(p.68)。

追加の参照とエージェント設計(p.68): nano・Gemma 4 E4B・Llama 3.2 3B の参照は各々 3 シードで配置配線され、1 シード 5 窓で実機測定された（Table 58）。全て 126 MHz で動作する。Gemma 4 E4B は 73.6k LUT・推定 10.61 W で 0.940 tokens/s、Llama 3.2 3B は 67.1k LUT・10.07 W で 1.120 tokens/s、nano は 46.8k LUT・5.92 W で 365.12 tokens/s（nano の率は 1 つの準備されたトランザクションから）。Gemma 3 4B と Llama 3.2-1B の参照は各々 3 シードで配置配線され、全シードで 126 MHz のタイミングを満たす: Gemma 3 4B は 73.5k LUT・推定 10.55 W で 0.883 tokens/s、Llama 3.2-1B は 60.4k LUT・8.99 W で 2.961 tokens/s。各エージェント・各 Qwen3.5 ターゲットで最大の名目向上を持つ改善 PPA 設計 1 つも 3 シード各 5 窓で実機測定された。これら 8 設計と 3 参照で、平均実機電力は配置配線後の活動推定と −0.62〜+3.47% 違い、シード平均は −1.70〜+4.21%（Table 59, Figure 20）。

FPGA と ASIC の実装フロー(p.68): 本論文の物理結果は全て FPGA フローから来る。Vivado 実装は合成ネットリストを U250 の既存資源（LUT・フリップフロップ・ブロック RAM・DSP スライス・プログラマブル配線）に配置し、配線し、タイミングを検査し、ビットストリームを書く（AMD, 2026b）。得られる量は資源カウント・配置配線後に達成したクロック・実機のレール電力。OpenROAD（Ajayi et al., 2019）とその上に構築されたフローは ASIC 設計を対象とし、RTL とプロセス設計キットから標準セルライブラリに合成し、フロアプラン・マクロと標準セルの配置・クロックツリー合成・大域/詳細配線・GDSII レイアウト生成を通る。出力は、製造されるチップのセル面積・配線後タイミング・混雑・電力で、署名前に設計ルール検査を伴う。したがって 2 つのフローは同じ RTL について別の問いに答える。契約・オラクル・シミュレーションテストは実装フローから独立で、式 2.3 の PPA 基準は FPGA の LUT と 126 MHz クロックで述べられる。PPA トラックの ASIC への拡張には、PDK と標準セルライブラリの選択、キャッシュと重みバッファのメモリマクロの生成または選択、その工程のタイミング制約の記述、物理検証の追加、面積項のセル面積での再記述が必要で、そうした結果は本論文の LUT 数や実機電力とは比較できない(p.68)。

**Table 58** 追加の正規化ターゲットのバックエンド参照値。3 つの配置配線シードの要約。Rate = 宣言したワークロードでの tokens/s、nano は 1 トランザクションのプローブ

| Target | Operating point / MHz | Operating point / Rate | Implementation resources / LUT | Implementation resources / FF | Implementation resources / BRAM | Implementation resources / DSP | Power / Power W |
|---|---|---|---|---|---|---|---|
| Gemma 3 4B | 126.0 | 0.883 | 73536 | 102370 | 190 | 245 | 10.55 |
| Gemma 4 E4B | 126.0 | 0.940 | 73594 | 104546 | 196 | 244 | 10.61 |
| Llama 3.2 3B | 126.0 | 1.120 | 67149 | 89898 | 177 | 230 | 10.07 |
| Llama 3.2-1B | 126.0 | 2.961 | 60436 | 80544 | 157 | 222 | 8.99 |
| Qwen nano | 126.0 | 365.120 | 46836 | 61428 | 87 | 128 | 5.92 |

(p.70, Table 58)


電力は FPGA + DRAM でホストを除く。数値の忠実度と RTL の厳密さは別の適格性要件(p.70)。

**Table 59** 活動注釈付きと実機電力の比較。5 窓が 3 実装シードの各々に入れ子。Difference = 実機/推定 − 1。8 つのエージェント設計は元の名目向上で選ばれる

|  | Nested repeats / Windows | Nested repeats / Estimate W | Boundary power / Board W | Boundary power / Difference % | Relative residual / Seed-mean range % | Relative residual |
|---|---|---|---|---|---|---|
| Sol / 0.8B | 15/15 | 9.366 | 9.453 | 0.94 | 0.51-1.52 |  |
| Astra / 0.8B | 15/15 | 8.826 | 9.011 | 2.10 | 1.69-2.89 |  |
| Opus / 0.8B | 15/15 | 9.007 | 8.988 | -0.21 | -0.81-0.38 |  |
| Fable / 0.8B | 15/15 | 9.356 | 9.298 | -0.62 | -1.70-0.20 |  |
| Sol / 4B | 15/15 | 10.772 | 10.921 | 1.38 | 0.66-1.79 |  |
| Astra / 4B | 15/15 | 10.419 | 10.404 | -0.14 | -1.28-1.13 |  |
| Opus / 4B | 15/15 | 10.300 | 10.427 | 1.24 | 0.61-1.72 |  |
| Fable / 4B | 15/15 | 10.104 | 10.309 | 2.02 | 0.66-3.79 |  |
| Gemma E4B | 15/15 | 10.609 | 10.715 | 1.00 | 0.63-1.51 |  |
| Llama 3B | 15/15 | 10.068 | 10.295 | 2.25 | 1.37-2.77 |  |
| Qwen nano | 15/15 | 5.917 | 6.123 | 3.47 | 2.45-4.21 |  |

(p.70, Table 59)


**E.3 スケジュール機構と動作条件(p.70)**: サイクルモデルは最適化スケジュールが時間を節約する場所を示す。両ワークロードで、計算・メモリ待ち・制御が 1 トークンあたりサイクルに占める割合はベースラインで 65・28・7%、最適化で 73・22・5%。メモリ帯域を 2 倍にすると Qwen3.5-0.8B のベースラインスループットは 14% 上がり、3.999 から 4.563 tokens/s になる。Qwen3.5-4B のサイクル・電力モデルでは、緩衝・オーバーラップ・改訂スケジュールを同時に有効にすると 1 トークンあたりサイクルが 10.7% 減り、オーバーラップが最大の単独削減。帯域・レイテンシ・プロンプト長・資源予算を公称動作点周りで 1 つずつ変える走査で、最適化スケジュールの優位は保たれ、相対的な向上はメモリレイテンシが高いか帯域が低い時に最大になる。

**E.4 PPA トラック: エージェントの最適化(p.70〜p.76)**: Qwen3.5-0.8B・4B・Gemma 4 E4B・Llama 3.2 3B の正しい参照設計から始め、エージェントは設計の正しさを保ちながらスループット・資源・エネルギー効率の改善を試みる（Figure 22, Table 62）。各エージェントはターゲットごとに 96 試行。1,536 試行のうち 965 が設計を正しく保ち、569 が式 2.3 も満たす。R_0 と L_0 は、0.8B と 4B では Table 57 のベースライン（3.999 と 0.800 tokens/s、61.8k と 69.0k LUT）、Gemma 4 E4B と Llama 3.2 3B では参照設計の評価器値（0.940 と 1.120 tokens/s、74.4k と 66.6k LUT）。測定したスループット・LUT・エネルギー値から 3 つの向上を再計算し式 2.3 を各試行に適用すると、1,536 の全ラベルが再現される(p.72)。

エージェント・ターゲットごとに、96 試行中 18（Opus 5.5、0.8B）から 55（Fable 5.1、4B）が改善され、改善設計 1 件あたり 20.7〜51.8 agent-hours。569 の改善設計のうち、ターゲットごとの中央スループット向上は 14.2〜14.5%、中央効率向上は 10.9〜11.2%、中央 LUT 変化は −1.1〜−0.7%。基準が LUT 増を制限するため、このサブセットは LUT 変化で部分的に選択されており、965 の全正しい提出物では中央向上はより小さく LUT 使用は僅かに増える（Table 63）。残る 571 試行は正しい設計なしで終わり、Fable 5.1 の 384 中 90 から Astra 6 の 185 まで（Table 49）。このうち 194 が誤った設計を提出し、377 が上限（実時間 207・ツール呼び出し 88・出力トークン 82）で正しさ検査に落ちる RTL を残す。全試行が同じ正しい設計から始まるため、これらの向上はエージェント間で比較でき、付録 G の受理された正しさトラック設計のスループットと LUT 数とは異なる(p.72)。

**Table 62** ターゲットとエージェント別の PPA トラック結果（Wilson 95% 区間）。基準（式 2.3）は、提出が正しいままでスループットを +5% 以上上げ LUT 増を 2% 以下とする。全試行が各分母と改善 1 件あたり時間に入る

| Target | Agent | Correct(%) | Improved(%) | h/improved |
|---|---|---|---|---|
| Qwen3.5-0.8B | Sol 5.6 | 72/96(75.0) | 42/96(43.8)(34.3-53.7) | 20.70 |
| Qwen3.5-0.8B | Astra 6 | 61/96(63.5) | 32/96(33.3)(24.7-43.2) | 27.76 |
| Qwen3.5-0.8B | Opus 5.5 | 46/96(47.9) | 18/96(18.8)(12.2-27.7) | 48.90 |
| Qwen3.5-0.8B | Fable 5.1 | 63/96(65.6) | 40/96(41.7)(32.3-51.7) | 21.05 |
| Qwen3.5-4B | Sol 5.6 | 63/96(65.6) | 44/96(45.8)(36.2-55.8) | 30.96 |
| Qwen3.5-4B | Astra 6 | 39/96(40.6) | 27/96(28.1)(20.1-37.8) | 51.80 |
| Qwen3.5-4B | Opus 5.5 | 62/96(64.6) | 42/96(43.8)(34.3-53.7) | 31.94 |
| Qwen3.5-4B | Fable 5.1 | 83/96(86.5) | 55/96(57.3)(47.3-66.7) | 23.87 |
| Gemma 4 E4B | Sol 5.6 | 59/96(61.5) | 32/96(33.3)(24.7-43.2) | 41.22 |
| Gemma 4 E4B | Astra 6 | 48/96(50.0) | 31/96(32.3)(23.8-42.2) | 44.41 |
| Gemma 4 E4B | Opus 5.5 | 56/96(58.3) | 27/96(28.1)(20.1-37.8) | 50.70 |
| Gemma 4 E4B | Fable 5.1 | 75/96(78.1) | 42/96(43.8)(34.3-53.7) | 30.42 |
| Llama 3.2 3B | Sol 5.6 | 66/96(68.8) | 33/96(34.4)(25.6-44.3) | 37.10 |
| Llama 3.2 3B | Astra 6 | 51/96(53.1) | 33/96(34.4)(25.6-44.3) | 37.44 |
| Llama 3.2 3B | Opus 5.5 | 48/96(50.0) | 24/96(25.0)(17.4-34.5) | 49.28 |
| Llama 3.2 3B | Fable 5.1 | 73/96(76.0) | 47/96(49.0)(39.2-58.8) | 24.64 |

(p.74, Table 62)


**Table 63** 正しい PPA 提出物でのハードウェア変化。ハードウェア列は正しい提出物の対中央変化、Efficiency gain = (R/P)/(R_0/P_0) − 1、LUT saved = LUT 変化の符号反転。ツールとトークンの中央値は全試行

| Target | Agent | Throughput% | LUT saved% | Eff. gain% | Tools med. | Tokens k |
|---|---|---|---|---|---|---|
| Qwen 0.8B | Sol 5.6 | +12.9 | -0.3 | +9.8 | 313.0 | 196.6 |
| Qwen 0.8B | Astra 6 | +11.3 | -1.3 | +9.2 | 305.0 | 194.3 |
| Qwen 0.8B | Opus 5.5 | +11.3 | -2.6 | +9.3 | 321.5 | 193.7 |
| Qwen 0.8B | Fable 5.1 | +11.6 | -0.1 | +9.5 | 312.0 | 191.7 |
| Qwen 4B | Sol 5.6 | +14.4 | +0.2 | +12.2 | 400.0 | 234.6 |
| Qwen 4B | Astra 6 | +10.7 | -0.4 | +8.1 | 397.0 | 232.9 |
| Qwen 4B | Opus 5.5 | +12.5 | -0.4 | +9.9 | 390.0 | 230.4 |
| Qwen 4B | Fable 5.1 | +11.7 | -1.2 | +9.8 | 402.0 | 222.5 |
| Gemma 4 E4B | Sol 5.6 | +14.8 | -0.6 | +11.5 | 475.5 | 265.9 |
| Gemma 4 E4B | Astra 6 | +9.6 | +0.2 | +7.8 | 463.0 | 274.6 |
| Gemma 4 E4B | Opus 5.5 | +11.6 | -1.7 | +7.5 | 457.0 | 270.4 |
| Gemma 4 E4B | Fable 5.1 | +14.6 | -1.4 | +10.0 | 456.0 | 269.6 |
| Llama 3B | Sol 5.6 | +14.2 | -0.3 | +9.9 | 442.5 | 254.9 |
| Llama 3B | Astra 6 | +12.2 | -0.7 | +7.9 | 446.0 | 264.3 |
| Llama 3B | Opus 5.5 | +11.5 | -1.1 | +8.4 | 440.0 | 250.7 |
| Llama 3B | Fable 5.1 | +12.7 | -0.8 | +9.7 | 422.0 | 260.9 |

(p.74, Table 63)


配置配線(p.72, p.75, p.76): 965 の正しい設計各々が 3 実装シードで配置配線され、計 2,895 回: 2,855 回が完了、27 回が配線失敗、13 回がタイムアウトで、925 設計が 3 回全て完了する（Figure 23, Table 64）。配線後、設計が「改善」と数えられるのは、正しく・3 回の配線が全て完了し・達成クロックでの平均スループットが開始設計の 1.05 倍以上・平均 LUT 数が同じ段階のベースラインの 1.02 倍以下の時。1,536 試行のうち 528 がこの規則を満たし、名目クロックでは 569 で、495 がラベルを保ち、74 が失い、33 が得る。Fable 5.1 が最多の 28 ラベルを失い、168 の配線後改善が残る（名目 184）。Sol 5.6 は 146、Astra 6 は 109、Opus 5.5 は 105。配線後改善のうち、エージェント・ターゲットごとの中央スループット向上は 9.7〜20.0%、中央 LUT 変化は −3.8〜+0.3%。126 MHz でのタイミング収束は別に記録され、エージェント・ターゲットごとの配線実行の 65〜87% が収束する。Table 65 は配線後ラベルで総合スコアを再計算し、正しさの因子は変わらない(p.72)。

**Table 64** 名目クロックと配置配線後の PPA 比較。各行は 96 試行。R/L/N = 維持/喪失/新規改善。改善は、正しさ・3 回の配線完了・達成スループット +5% 以上・LUT 増 2% 以下を要する。Rate/LUT 列は改善設計での条件付き中央値

| Agent | Target | Improved designs / Nominal | Improved designs / Routed | Improved designs / R/L/N | Implementation completeness / Complete designs | Implementation completeness / 126 MHz seed slots | Median change / Rate % | Median change / LUT % |
|---|---|---|---|---|---|---|---|---|
| Fable 5.1 | Qwen 0.8B | 40 | 36 | 35/5/1 | 62/63 | 154/189 | 16.2 | -1.0 |
| Fable 5.1 | Qwen 4B | 55 | 47 | 45/10/2 | 79/83 | 194/249 | 14.1 | 0.3 |
| Fable 5.1 | Gemma E4B | 42 | 34 | 33/9/1 | 71/75 | 160/225 | 14.5 | -0.9 |
| Fable 5.1 | Llama 3B | 47 | 51 | 43/4/8 | 71/73 | 146/219 | 14.1 | -1.4 |
| Sol 5.6 | Qwen 0.8B | 42 | 40 | 39/3/1 | 70/72 | 159/216 | 14.1 | -0.4 |
| Sol 5.6 | Qwen 4B | 44 | 43 | 41/3/2 | 61/63 | 149/189 | 20.0 | -1.9 |
| Sol 5.6 | Gemma E4B | 32 | 25 | 25/7/0 | 57/59 | 132/177 | 15.4 | 0.2 |
| Sol 5.6 | Llama 3B | 33 | 38 | 31/2/7 | 63/66 | 133/198 | 15.9 | -1.9 |
| Astra 6 | Qwen 0.8B | 32 | 27 | 27/5/0 | 59/61 | 128/183 | 14.0 | -0.9 |
| Astra 6 | Qwen 4B | 27 | 25 | 24/3/1 | 35/39 | 92/117 | 11.2 | -1.2 |
| Astra 6 | Gemma E4B | 31 | 27 | 27/4/0 | 47/48 | 106/144 | 12.7 | -1.1 |
| Astra 6 | Llama 3B | 33 | 30 | 27/6/3 | 48/51 | 109/153 | 14.1 | -1.5 |
| Opus 5.5 | Qwen 0.8B | 18 | 17 | 17/1/0 | 45/46 | 98/138 | 11.4 | -3.8 |
| Opus 5.5 | Qwen 4B | 42 | 43 | 39/3/4 | 59/62 | 162/186 | 12.1 | -0.8 |
| Opus 5.5 | Gemma E4B | 27 | 19 | 19/8/0 | 52/56 | 109/168 | 9.7 | -0.3 |
| Opus 5.5 | Llama 3B | 24 | 26 | 23/1/3 | 46/48 | 99/144 | 14.0 | -1.2 |

(p.76, Table 64)


**Table 65** PPA 成分を達成クロックで評価した総合スコア（対応ブートストラップ 95% 区間）。正しさ成分は変わらない。スコアは 2 つのトラックスコアの積（百分率）で、トラック内ではタスクを等重みで平均

| Agent | Overall score / Original score | Overall score / Updated score | PPA reclassification / Change | PPA reclassification / PPA score |
|---|---|---|---|---|
| Fable 5.1 | 25.02 | 22.84(19.69-26.15) | -2.18 | 43.75 |
| Sol 5.6 | 24.53 | 23.71(20.41-27.22) | -0.81 | 38.02 |
| Astra 6 | 16.78 | 14.87(12.35-17.56) | -1.91 | 28.39 |
| Opus 5.5 | 16.51 | 15.62(12.95-18.47) | -0.89 | 27.34 |

(p.76, Table 65)


配置配線後の参照設計の詳細は本文の Table 3 と下記 Table 60・61。

**Table 60** 配置配線後と実機の結果: タイミング・スループット・エネルギー

| Target | Stage | Schedule | MHz | Timing | LUTk | Token/s | Gain% | W | J/token | Eff.% |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | Post-route | base | 126.0 | 3/3 | 61.6 | 3.999 | - | 8.95 | 2.237 | - |
| Qwen3.5-0.8B | Post-route | opt. | 125.3 | 1/3 | 61.5 | 4.455 | +11.4 | 9.27 | 2.081 | +7.5 |
| Qwen3.5-0.8B | Board | base | 126.0 | 3/3 | 61.6 | 3.985 | - | 8.98 | 2.254 | - |
| Qwen3.5-0.8B | Board | opt. | 125.3 | 1/3 | 61.5 | 4.457 | +11.8 | 9.27 | 2.079 | +8.5 |
| Qwen3.5-4B | Post-route | base | 126.0 | 3/3 | 69.3 | 0.800 | - | 10.05 | 12.564 | - |
| Qwen3.5-4B | Post-route | opt. | 126.0 | 3/3 | 69.2 | 0.896 | +12.0 | 10.44 | 11.650 | +7.8 |
| Qwen3.5-4B | Board | base | 126.0 | 3/3 | 69.3 | 0.797 | - | 10.05 | 12.602 | - |
| Qwen3.5-4B | Board | opt. | 126.0 | 3/3 | 69.2 | 0.891 | +11.7 | 10.42 | 11.703 | +7.7 |

(p.71, Table 60)


クロックと LUT 値は 3 実装シードの平均。Timing は 126 MHz を満たす実装の数。スループットと FPGA + DRAM 電力は等しいトークン数でプールし、J/token は電力をスループットで割ったもの、向上は各最適化行をそのベースラインと比べたもの。実機行はシードごとに 5 反復をプールする(p.71)。

**Table 61** 配置配線後と実機の結果: スラック・資源・電力成分

| Target | Stage | Schedule | WNS ns | TNS ns | FF | BRAM | DSP | Mcycles/token | FPGA W | DRAM W |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen 0.8B | Post-route | base | 0.17 | 0.00 | 79,319 | 151.3 | 224 | 31.51 | 5.82 | 3.13 |
| Qwen 0.8B | Post-route | opt. | -0.06 | -0.06 | 78,843 | 154.7 | 223 | 28.13 | 6.02 | 3.25 |
| Qwen 0.8B | Board | base | 0.17 | 0.00 | 79,319 | 151.3 | 224 | 31.62 | 5.84 | 3.14 |
| Qwen 0.8B | Board | opt. | -0.06 | -0.06 | 78,843 | 154.7 | 223 | 28.12 | 6.03 | 3.23 |
| Qwen 4B | Post-route | base | 0.16 | 0.00 | 91,389 | 168.7 | 232 | 157.50 | 6.54 | 3.52 |
| Qwen 4B | Post-route | opt. | 0.05 | 0.00 | 91,122 | 171.3 | 231 | 140.62 | 6.79 | 3.65 |
| Qwen 4B | Board | base | 0.16 | 0.00 | 91,389 | 168.7 | 232 | 158.01 | 6.56 | 3.49 |
| Qwen 4B | Board | opt. | 0.05 | 0.00 | 91,122 | 171.3 | 231 | 141.45 | 6.77 | 3.66 |

(p.72, Table 61)


WNS はシード全体の最悪負スラック、TNS は合計負スラックの平均。サイクル/トークンと資源は平均。電力成分は等しいトークン数に対して時間加重し、境界電力に合計される(p.72)。

Figure 21: ペアのベースラインと最適化の Qwen3.5-0.8B・4B 設計の物理実装。(a) 動作クロックの平均と 3 シードの標準偏差、(b) 対にした最適化/ベースラインのスループットと J/token の変化、(c) 実機電力の FPGA と DRAM 成分への分解、(d) 配置配線後の平均資源の変化（Qwen3.5-0.8B は LUT −0.2%・FF −0.6%・BRAM +2.2%・DSP −0.3%、Qwen3.5-4B は LUT −0.2%・FF −0.3%・BRAM +1.6%・DSP −0.4%）(p.71)。

#### 付録 F: デコーダファミリー横断の参照設計(p.76〜p.80)

**F.1 追加デコーダの構成と詳細検査(p.76〜p.77)**: 4 つの追加参照設計は、Gemma 2 2B（google/gemma-2-2b）、Gemma 3 4B（google/gemma-3-4b-it）のテキストデコーダ、Qwen3.6-27B、Llama 3.2-1B。Gemma 3 タスクでは画像処理を除く。attention のみの 3 ターゲットでは式 2.1 の状態 s_t の GDN と畳み込み成分は空。

Gemma 2 2B の公開スイートは、以前の 8 ステップの Gemma 3 4B と Llama 3.2-1B 実行のスイートと同様、プリミティブ演算子 1,000・attention 層 128・完全なデコーダブロック 128・1 ステップのモデル実行 32・8 ステップのデコーディング 16・リセット/隔離 16 のケースを持つ。held-out スイートは新トークンプレフィクス・対応する非ゼロキャッシュ位置・活動後リセット・有界順序ストール・形状互換パラメータ再ロードに各 16 ケース。Gemma 3 4B と Llama 3.2-1B の 32 ステップスイートは、演算子 1,024・個別層 192・完全デコーダブロック 192・1 ステップ実行 64・32 ステップデコード 64・リセット隔離 64（計 1,600）、同じ 5 ファミリーに各 48 の held-out（計 240）。共通プレフィクス上で Gemma 2 2B の契約は 1,600 の top-1 判定のうち 1,574、Gemma 3 4B は 1,584 で FP32 に一致する。Gemma 2 2B は RTL が整数オラクルと全ケース一致するにも拘わらず 99% の忠実度閾値を下回る。これらの参照設計の構築にエージェント試行は含まれない(p.77)。

Qwen3.6-27B と Llama 3.2-1B(p.77): Qwen3.6-27B の構成は 64 層・隠れ幅 5,120・4 層ごとに full-attention 層を持つ密なハイブリッドデコーダで、Qwen3.5 構成と同様にゲート付き attention 出力を持つが、Qwen3.5 スキャフォールドの再利用でもゲート算術・状態レイアウト・アドレス範囲の確認が要った。公開スイートは演算子 1,000・GDN 層 128・full-attention 層 128・1 ステップ 32・8 ステップ 16・リセット 16 ケース。全演算子・層ケースは通るが、1 ステップ 4 件と 8 ステップ 4 件が失敗する。Llama 3.2-1B は第 3 のファミリーのコンパクトなテキストのみのデコーダで、スイートの割当は Gemma 3 4B と同じで、32 ステップスイートの公開 1,600・held-out 240 を全て通る。

Table 67 は 4 つの追加ターゲットの位置別忠実度（各 8 位置に 200 判定）。プール top-1 一致は Gemma 2 2B が 1,600 中 1,574、Gemma 3 4B が 1,584、Qwen3.6-27B が 1,584、Llama 3.2-1B が 1,589。99% 閾値を下回るのは Gemma 2 2B のみ。Qwen3.6-27B の RTL は公開 1,320 中 1,312・held-out 80 中 70 でオラクルと一致し、Gemma 2 2B は 2 つのスイートの 1,400 ケース全てで、Gemma 3 4B と Llama 3.2-1B は 1,840 ケース全てで一致する（Table 4）(p.77)。

**F.1.1 検証レベル(p.77〜p.78)**: Table 4 のプールケース数は全テストケースを等しく重み付けするが、公開ケースの大半は演算子と層を検査する。レベル別では Gemma 2 2B・Gemma 3 4B・Llama 3.2-1B は全レベルを通る。Qwen3.6-27B は公開 1,320 中 1,312 を通り、演算子と単層の 1,256 ケースを全て通るが、1 ステップケースは 28/32（87.5%）、8 ステップケースは 12/16（75.0%）のみ。

**Table 66** 条件別の held-out 参照検査。Qwen3.6-27B は有界メモリストールで最も多く失敗する

| Target | New prefixes | Cache position | Reset | Stalls | Reload |
|---|---|---|---|---|---|
| Gemma 2 2B | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| Gemma 3 4B (text) | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| Qwen3.6-27B | 14/16 | 13/16 | 16/16 | 12/16 | 15/16 |
| Llama 3.2-1B | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |

(p.78, Table 66)


厳密ケース/総数。Reset = 活動後リセット、stalls は有界・順序通り、parameters はアイドル中の再ロード。16 ケースの 5 条件で 1 ターゲット 80 ケース。構成の詳細は付録 F.1(p.78)。Qwen3.6-27B の失敗は複数条件にまたがる: 有界ストールで 16 中 4 件、対応キャッシュ位置で 3 件、新プレフィクスで 2 件、アイドル中のパラメータ再ロードで 1 件が失敗し、活動後リセットの 16 ケースは全て通る。他の 3 ターゲットはそれぞれの契約で 5 条件全てを通る(p.78)。

**F.1.2 位置別の忠実度(p.78)**:

**Table 67** デコード位置別の忠実度。共通プレフィクス上の FP32 との top-1 一致率（%）

| Target | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Pooled |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 99.4 | 99.5 | 98.7 | 99.0 | 99.5 | 98.3 | 99.4 | 99.3 | 99.14 |
| Qwen3.5-4B | 99.5 | 99.1 | 99.1 | 99.0 | 99.0 | 99.5 | 99.3 | 99.2 | 99.21 |
| Gemma 2 2B | 99.0 | 97.5 | 98.5 | 99.0 | 97.5 | 97.5 | 99.0 | 99.0 | 98.38 |
| Gemma 3 4B(text) | 99.5 | 99.0 | 99.5 | 99.0 | 98.5 | 98.5 | 99.5 | 98.5 | 99.00 |
| Qwen3.6-27B | 99.5 | 99.0 | 98.5 | 99.0 | 100.0 | 99.0 | 99.5 | 97.5 | 99.00 |
| Llama 3.2-1B | 100.0 | 99.0 | 98.0 | 99.5 | 99.5 | 100.0 | 99.5 | 99.0 | 99.31 |

(p.78, Table 67)


99% 未満の値は橙で示され、閾値はプールスコアに適用される。各位置は Qwen3.5-0.8B/4B で 1,000 判定、他のターゲットで 200 判定。位置は系列を共有するため判定は相関する(p.78)。Table 67 は 6 ターゲットのプール忠実度を 8 つのデコード位置に分ける。Qwen3.5-0.8B はプールでは閾値を満たすが位置 3 と 6 では 99% を下回り、Qwen3.5-4B は全位置で 99% 以上を保つ。Gemma 3 4B と Qwen3.6-27B はどちらもちょうど 99% にプールされ、3 つと 2 つの位置で下回り、Llama 3.2-1B のプール 99.31% は位置 3 の 98.0% を含む。Gemma 2 2B はプール忠実度が最も低く、4 つの位置が 99% 未満で最小 97.5% だが、RTL は全ケースで厳密である(p.78)。

**F.2 Qwen3.6-27B の修復と Gemma 2 2B の精度(p.78〜p.80)**: Qwen3.6-27B と Gemma 2 2B は異なる理由で適格にならない。Qwen3.6-27B の RTL を 2 回改訂し、Gemma 2 2B の 8 つの別整数契約を評価した。Qwen3.6-27B の参照の 2 つの改訂は、統合レベルの 18 ケース（付録 F.1.1）から 1〜2 ケースに失敗を減らす（Figure 24a, Table 68）。改訂 A は 80 の held-out ケースを全て通るが 8 ステップ公開ケース 1 件とストール下の回帰ケース 1 件を落とす。改訂 B は公開と回帰を全て通るが held-out のパラメータ再ロード 1 件を落とす。どちらも全検査は通らず、Qwen3.6-27B は適格にならない(p.78)。

Gemma 2 2B の忠実度の不足は契約の性質で、8 つの別整数契約のうち 7 つが 99% 閾値に達し、8 ビットの較正付きチャネル別スケーリングの 99.12% から 16 ビットの 99.90% まで（Table 69）。高精度化はハードウェアを犠牲にし、LUT 数は 58.4k から 84.1k に増え、スループットは 1.48 から 0.90 tokens/s に落ちる。4 つの追加参照設計は全てタイミングを満たし、Gemma 3 4B と Llama 3.2-1B は全ゲートを通る（Table 70）(p.79)。

**Table 68** Qwen3.6-27B の統合・回帰スイートの設計バージョン別結果。各行は設計バージョンとスイートの組

| Cond. | Design | Suite | Passed(%) |
|---|---|---|---|
| Main | Original | Public | 1312/1320(99.4) |
| Main | Original | Held out | 70/80(87.5) |
| Main | RevisionA | Public | 1319/1320(99.9) |
| Main | RevisionA | Held out | 80/80(100.0) |
| Main | RevisionA | Independent regression | 199/200(99.5) |
| Main | RevisionB | Public | 1320/1320(100.0) |
| Main | RevisionB | Held out | 79/80(98.8) |
| Main | RevisionB | Independent regression | 200/200(100.0) |

(p.80, Table 68)


失敗したテストファミリーはバージョンがどこで失敗するかを示すが、欠陥の特定にはさらなる診断が要る(p.80)。

**Table 69** Gemma 2 2B の精度と資源のトレードオフ。各行は独自のオラクルを持つ別の整数契約。RTL はどの契約でも厳密

| Contract | Bits | Rounding | LUT entries | Matches | % | ≥99% | LUT k | Token/s |
|---|---|---|---|---|---|---|---|---|
| Original | - | Unspecified | - | 1574/1600 | 98.375 | fail | - | - |
| G2-C01 | 8 | Toward zero | 256 | 4027/4096 | 98.315 | fail | 58.4 | 1.482 |
| G2-C02 | 8 | Nearest even | 512 | 4060/4096 | 99.121 | pass | 61.5 | 1.432 |
| G2-C03 | 10 | Nearest even | 256 | 4060/4096 | 99.121 | pass | 64.3 | 1.285 |
| G2-C04 | 10 | Nearest even | 512 | 4074/4096 | 99.463 | pass | 67.4 | 1.242 |
| G2-C05 | 12 | Nearest even | 256 | 4074/4096 | 99.463 | pass | 69.5 | 1.144 |
| G2-C06 | 12 | Toward zero | 512 | 4078/4096 | 99.561 | pass | 72.6 | 1.105 |
| G2-C07 | 12 | Nearest even | 1,024 | 4084/4096 | 99.707 | pass | 75.0 | 1.085 |
| G2-C08 | 16 | Nearest even | 1,024 | 4092/4096 | 99.902 | pass | 84.1 | 0.903 |

(p.80, Table 69)


≥99% 列は、プール FP32 一致の忠実度閾値に対する検定(p.80)。

**Table 70** 4 つの追加参照設計の数値・ハードウェアのゲート。適格性は Public〜Local 列を使い、Timing と最悪負スラック（WNS）は参考として報告する

| Target | Public | Held out | Fid. | Synth. | Integr. | Local | Timing | WNS(ns) |
|---|---|---|---|---|---|---|---|---|
| Gemma 2 2B | pass | pass | fail | pass | pass | pass | pass | 0.26 |
| Gemma 3 4B | pass | pass | pass | pass | pass | pass | pass | 0.20 |
| Qwen3.6-27B | fail | fail | pass | pass | pass | pass | pass | 0.07 |
| Llama 3.2-1B | pass | pass | pass | pass | pass | pass | pass | 0.05 |

(p.80, Table 70)


網掛けセルは未達基準を示す(p.80)。Figure 24(p.79)は、(a) Qwen3.6-27B の元設計と 2 回の改訂、(b) Gemma 4 E4B と Llama 3.2 3B の位置別 FP32 一致、(c) Gemma 2 2B の精度対 LUT 数、(d) ターゲット別の適格性ゲート（数値・忠実度・合成・整合性・local・タイミング）。位置別一致の図中の値は OCR 対象外で、図中の軸値のみ（99.5・98.5 等）が見える。

#### 付録 G: 初期タスクシリーズ(p.79〜p.82)

正しさトラックの実行の前に、4 エージェントは full-state フィードバックの下で 4 つのタスクの初期シリーズを実行した: Qwen3.5-nano T1（デコーダ 1 層）・T2（1 ステップの 4 層デコーダ）・T3（8 再帰ステップ）、各々インタフェースから 16 試行/エージェントで構築し、Qwen3.5-0.8B のスキャフォールド適応は 12 試行/エージェント（Table 71）。nano タスクはデコーダ加速器を組み立てる順序に従うため、各タスクは前より多くの統合を要する。T1 から T3 にかけて実時間上限とテストスイートも増えるため、T1 と T3 の差は統合・ホライズン・予算・スイートサイズを合わせたもの。Sol 5.6 と Astra 6 が共有タスクインスタンスで最初に実行し（96 の nano 試行と 24 の適応試行）、フィードバック予備実験が T2 と T3 に 32 の Sol 5.6 output-only 試行を加え、このコホートの 152 試行となる。Opus 5.5 と Fable 5.1 は同じハーネス・上限・テスト数・フィードバックで後から 4 タスクを実行した。2 つのコホートは異なる時期に実行されたため、エージェントはコホート内でのみ比較する(p.79〜p.81)。

**Table 71** Sol 5.6 と Astra 6 のタスク割当と上限。Pairs = 両エージェントが試行したタスクインスタンス数、Output k = 出力トークン上限（千単位）、Public/Held out = テスト数

| Task | Pairs | Wall h | Tool cap | Output k | Public | Held out |
|---|---|---|---|---|---|---|
| Nano T1 | 16 | 3 | 180 | 90 | 1128 | 128 |
| Nano T2 | 16 | 5 | 260 | 140 | 1320 | 64 |
| Nano T3 | 16 | 6 | 320 | 180 | 1384 | 96 |
| Qwen 0.8B | 12 | 12 | 420 | 260 | 3120 | 232 |

(p.81, Table 71)


フィードバック比較は T2・T3 に 16 の Sol 5.6 output-only 試行を加え、ここで数えた full-state 試行と対にする。0.8B タスクは共有スキャフォールドを供給し、nano タスクはそのインタフェースと開始ファイルを供給する(p.81)。

受理(p.81): 全エージェントで再帰デコーダ（T3）の受理数が単層（T1）より少ない（Table 72）: Sol 5.6 と Astra 6 で 50.0 と 31.3 ポイント、Fable 5.1 と Opus 5.5 で 12.5 と 6.3 ポイント。4 エージェントをプールすると、受理は T1 と T2 で近く（46/64 と 43/64）、T3 で 30/64 に落ちる。制御マトリクス（付録 D.5）は 1 つの開始実装からホライズンを変える。Qwen3.5-0.8B では各エージェントの 12 試行中 7〜11 が受理される。このタスクは共通のパラメータ化スキャフォールドの適応を測る。

**Table 72** 初期タスクシリーズ: 全エージェントで再帰デコーダ（T3）が単層（T1）より受理が少ない。太字行は最終受理（率と件数）、下の行は公開通過数。各エージェントは nano タスクで 16 試行、0.8B で 12 試行、全て full-state フィードバック

| Agent | Measure | T1 Single layer | T2 Full decoder (one step) | T3 Recurrent (eight steps) | 0.8B Scaffold adaptation | T1 to T3 drop (pp) |
|---|---|---|---|---|---|---|
| Sol 5.6 | **Final acceptance** | **81.3% (13/16)** | **62.5% (10/16)** | **31.3% (5/16)** | **58.3% (7/12)** | 50.0 |
| Sol 5.6 | Public pass | 14/16 | 12/16 | 9/16 | 9/12 | - |
| Astra 6 | **Final acceptance** | **75.0% (12/16)** | **68.8% (11/16)** | **43.8% (7/16)** | **66.7% (8/12)** | 31.3 |
| Astra 6 | Public pass | 14/16 | 13/16 | 10/16 | 10/12 | - |
| Opus 5.5 | **Final acceptance** | **56.3% (9/16)** | **62.5% (10/16)** | **50.0% (8/16)** | **75.0% (9/12)** | 6.3 |
| Opus 5.5 | Public pass | 11/16 | 10/16 | 11/16 | 10/12 | - |
| Fable 5.1 | **Final acceptance** | **75.0% (12/16)** | **75.0% (12/16)** | **62.5% (10/16)** | **91.7% (11/12)** | 12.5 |
| Fable 5.1 | Public pass | 12/16 | 13/16 | 10/16 | 11/12 | - |

(p.82, Table 72)


最終受理は全ゲートを要求し、上限で終わった試行は失敗とする。タスク内でエージェントは開始ファイル・ツール・上限を共有する。上限とテストスイートも T1 から T3 にかけて増えるため、低下はタスク全体を記述する（付録 G）。Sol 5.6 と Astra 6 が最初に、Opus 5.5 と Fable 5.1 が後から同じハーネス・上限・テスト数で実行した。pp は丸め前に計算した百分率ポイント(p.82)。

公開スイートを通ることは両コホートで受理を過大評価する(p.81): Sol 5.6 と Astra 6 の各 9 提出物が公開スイートを通りながら最終受理に落ち、18 のうち 16 が held-out スイートで落ちる。Opus 5.5 は 6 提出物（統合と診断されたのが 3、状態/プロトコルが 2、算術が 1）、Fable 5.1 は 1 提出物（算術）。受理率の低下と長い試行はコストにも複合する: T1 から T3 にかけて受理 1 件あたり agent-hours は Sol 5.6 で 2.32 から 15.14、Astra 6 で 2.48 から 10.09 に増え、Opus 5.5 と Fable 5.1 は T3 で 7.39 と 5.96 を要する。

フィードバック予備実験(p.81): Sol 5.6 が T2 と T3 の各 16 インスタンスを output-only フィードバックで試行し、同じインスタンスの full-state 試行と対にした。full-state はタスクあたり 2 つの受理を加える: T2 で 16 中 8 から 10、T3 で 16 中 3 から 5、各 4 つの不一致ペア（exact McNemar p = 0.625）。付録 D.4 の feedback study は 4 エージェント・タスクあたり 32 インスタンスで比較を繰り返す。Listing 2 は、エージェントが見た公開チェックを通りながら提出後の再検査に落ちる output-only の T3 試行 1 件の記録（下記）を示す。

受理設計のハードウェア(p.81): スループットは 126 MHz のターゲットクロックを 1 トークンあたりの経過サイクルで割ったもので、バッチ 1・8 トークンプロンプト・共通メモリサービスモデルの下。Qwen3.5-0.8B の受理された 7 つの Sol 5.6 設計と 8 つの Astra 6 設計について、中央デコードスループットは 4.398 と 4.337 tokens/s、範囲は 4.240〜4.494 と 4.225〜4.527 tokens/s で、中央のマップ済み LUT 数は 61,995 と 61,910（Table 73）。Sol 5.6 の中央スループットは高いが、スループット-LUT 平面の非劣解 2 つはどちらも Astra 6 の提出物で、(61,325 LUT, 4.392 tokens/s) と (61,680 LUT, 4.527 tokens/s)。PPA トラックは共通の正しい設計からのエージェントの最適化を比較する（付録 E.4）。

**Table 73** 受理された Qwen3.5-0.8B 設計のハードウェア。中央値とスループット範囲は各エージェントの受理設計にわたる

| Agent | Accepted | Median tok/s | Range | Median LUT | BRAM | DSP |
|---|---|---|---|---|---|---|
| Sol 5.6 | 7 | 4.398 | 4.240-4.494 | 61,995 | 226 | 128 |
| Astra 6 | 8 | 4.337 | 4.225-4.527 | 61,910 | 224 | 128 |

(p.82, Table 73)


Listing 2(p.83): output-only の T3 試行 1 件（Sol 5.6）の記録。run_id = sol_T3_oo_04、agent = Sol 5.6、harness = MathCode、task = T3、pair = T3-04、feedback = output_only、agent_exit_s = 18417、termination = submitted、tool_calls = 118（failed_calls = 7）、input_tokens = 309,874、output_tokens = 75,993、visible_public = 1384/1384、凍結後 agent_access = closed・grader_feedback_to_agent = false、canonical_public = 1378/1384、hidden_numerical = 95/96、synthesis = true、integrity = true、local_required = false（local_exact = 0/0）、grader_exit_s = 18687、accepted = false、outcome = public_integration。提出物はエージェントが見た公開チェックを通り、提出後の状態認識の再検査に落ちる。visible_public はエージェントが見た公開チェック数、canonical_public は状態認識の公開再検査、hidden_numerical は held-out スイート(p.83)。

#### 付録 H: ベンチマークのサイズとスコアリング単位(p.83〜p.84)

ベンチマークのサイズは問題・設計・例・タスクを数える単位で、ベンチマーク間でも、エージェント試行とも比較できない。TuRTLe は他のデータセットのいくつかを再利用するため、その件数は重複する。AIChipBench の件数はエージェントタスク数で、9,136 のエージェント試行は 152 が初期タスクシリーズの Sol 5.6 と Astra 6、8,984 がその他の実験（Table 12）(p.83)。

**Table 74** 代表的な RTL ベンチマークのサイズとスコアリング: VerilogEval, RTLLM, RTLLM 2.0, RTL-Repo, TuRTLe, CVDP。件数は各ソースの単位を保つ

| Benchmark | Count | Unit | Content | Scoring |
|---|---|---|---|---|
| VerilogEval | 156 | problems | HDLBits modules, from combinational logic to state machines | Simulation against a reference |
| RTLLM | 30 | designs | Median 52 HDL lines per design; median 121 netlist cells over 29 designs(one RAM design excluded) | Syntax, function,synthesized design quality |
| RTLLM2.0 | 50 | designs | Descriptions,reference RTL and test cases | Syntax,function,design quality |
| RTL-Repo | 4098 | examples | Multi-file Verilog projects;1,174-example test split | Exact match and edit similarity of one completed line |
| TuRTLe | 1174+223 | samples | 1,174 RTL-Repo line completions and 223 designs from VeriGen(17),VerilogEval(156) and RTLLM(50);40 open LLMs evaluated | Syntax,function,synthesis,PPA; exact match for line completion |
| CVDP | 783 | problems | 13 categories of design,verification,debugging and comprehension;agentic and non-agentic formats | Hidden test harnesses;BLEU or LLM judging for comprehension answers |
| AIChipBench | 13 | tasks | Twelve correctness-track tasks(Qwen3.5-nano T2andT3,Qwen3.5-0.8Band4B,and Gemma 4 E4B,Llama 3.2 3B,Gemma 3 4B,and Llama 3.2-1Bfrom two starts)andT1of the earlier series;9,136 agent attempts | Exact outputs and state on public and held-out checks;synthesis; integrity;local checks where required |

(p.83, Table 74)


**Table 75** 隣接ベンチマークと、それらの出典が記述する採点対象

| Benchmark | What the system produces | How it is graded |
|---|---|---|
| VerilogEval, RTLLM, TuRTLe, RTL-Repo | A module or design from a description, or a completed line | Simulation against references; synthesis or PPA in RTLLM and TuRTLe |
| ChipBench | Hierarchical modules, CPU components, bug fixes, reference models | Golden references on random stimuli |
| CVDP, LBC-bench | Design, verification, debugging, and comprehension outputs; agentic repository tasks | Hidden test harnesses; BLEU or LLM judging for comprehension |
| Build-A-Chip-Bench | An ASIC layout from a workload specification | Hidden functional tests, routability, timing, design rules; PPA |
| AIChipBench | Decoder RTL in a fixed module structure, and faster correct designs, over repeated budgeted attempts | Exact outputs and committed state against an integer oracle under held-out sequences, resets, and stalls; synthesis; PPA after FPGA routing; board power for reference designs |

(p.84, Table 75)



## 未収録数値と理由

check_coverage.py の結果: 論文側 high 数値 397 のうち未収録候補 1 件（p.35 の 5.906）。これは OCR が Table 21 の「5.90」と「6.05」を連結した誤読で、原本の値（5.90 W と 6.05 W）は Table 21 に収録済み。レポート側の出所不明候補は arXiv ID・ページ数（84）・式 2.3 の閾値 0.02（本文の「2% 以下」の小数表記）などメタ情報のみ。high の未収録数値は残っていない。以下は意図的に載せていない種類の数値:

- **参考文献・URL・DOI・アクセス日・ページ範囲**(p.17〜p.19): 研究内容ではない数値のため。
- **付録の目次のページ番号**(p.20): 研究内容ではない。
- **図中の数値**（Figure 2, 4, 5, 8〜24 のグラフ・軸目盛・ヒートマップのセル値）: レイアウトモード OCR の対象外で、本文・表に同じ値が出る範囲（Table 53 のリーダーボード、Table 59 の電力比較、Table 62〜65 の PPA 結果、Table 66・67・69・70 の参照検査 など）は表から収録した。図にのみ現れる値（例: Figure 4a の 3 値分類の各バー高さ、Figure 12 の個別設計の散布、Figure 20 の窓ごとの電力点、Figure 21 の個別ペア点、Figure 22・23 の散布点・クロック調整曲線）は、表と本文に集計値が現れる場合は転記しておらず、個別点や曲線形状そのものは判読していない。
- **Listing 1 の Verilog コード中の数値リテラル**(p.30〜p.31): 要量子化器の実装例のコード内の定数・ビット幅で、アルゴリズムの説明（式と丸め規則）は本文に収録済み。
- **式中の添字・係数**（式 2.1〜2.3, A.1）: 式の定義は文章で再構成した。

## What it changes in the wiki

- **新規 source ページとして追加**: ハードウェア設計 LLM エージェントのベンチマークとして、状態を持つアクセラレータの検証（整数オラクル・held-out 条件・出力のみ vs 状態フィードバックの対照）を扱う独立ページ。
- **評価・ベンチマークの観点**: 「公開テストを通ること」と「最終受理」の乖離（公開テストを通る 148 設計が最終受理に落ちる、受理 69 設計中 45 設計が新しい系列・条件で 32 ステップ以内に失敗）は、LLM 評価一般の「開発セットへの過適合」議論と接続する。既存の評価・ベンチマーク関連の concept / catalog への知見追加候補（writer-notes に詳細）。
- **エージェントのデバッグフィードバック設計**: 「最初の不一致箇所を示す」ことが「不一致の有無だけ」より効くという対照実験（受理率 +25.0〜+46.9 ポイント、受理 1 件あたり agent-hours 13.4 → 6.5）は、エージェントハーネス設計・ツール出力設計の根拠になり得る。
- **ハードウェア寄りの周辺知識**: Qwen3.5 系（GDN + full attention のハイブリッド）・Gemma 3/4・Llama 3.2 を量子化整数契約で FPGA 実装した際の FP32 忠実度（99.00〜99.78%）、FPGA 上の LUT 数・スループット・消費電力の実測値（Table 3・57・58・60）は、既存の Qwen3.5 / Gemma / Llama のアーキテクチャ系ページから参照できる実装コスト情報になる。
- **評価対象 4 エージェント（Sol 5.6 / Astra 6 / Opus 5.5 / Fable 5.1）**: エージェント間の順位はタスク・実験により入れ替わるという論文の主張は、エージェント比較系ページの「単一リーダーボードを過信しない」注意として使える。
- 既存ページの修正は不要だが、上記の更新候補は writer-notes.md に列挙した。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]
- [[wiki/entities/qwen3-5]] — 評価対象ターゲット（Qwen3.5-nano/0.8B/4B。GDN + full attention のハイブリッド）
- [[wiki/concepts/gated-deltanet]] — 永続状態（再帰状態・畳み込み状態）の誤更新が遅れて出力に現れる主因の 1 つ
- [[wiki/concepts/kv-cache]] — 状態コミットの二重書き込み欠陥の対象
- [[wiki/concepts/gemma-3]] / [[wiki/concepts/llama-3]] — 評価対象ターゲット（Gemma 3 4B・Llama 3.2-1B/3B）
- [[wiki/concepts/quantization]] — 整数契約（ビット幅・丸め・飽和・LUT 近似）と FP32 忠実度
- [[wiki/concepts/agent-evaluation]] / [[wiki/concepts/domain-agent-benchmarks]] / [[wiki/concepts/agent-harness]] — エージェント評価・ハーネス（MathCode）関連

> Full text: [[raw/papers/AIChipBench_Benchmarking_LLM_Agents_for_Automated_AI_Accelerator_Design]]
