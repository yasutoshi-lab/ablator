---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Solve_Vision_with_Code_Coding_Agents_Are_Stronger_Visual_Reasoners_Than_Video_Models.pdf
sidecar: raw/papers/Solve_Vision_with_Code_Coding_Agents_Are_Stronger_Visual_Reasoners_Than_Video_Models.md
tags: [paper, video-generation, visual-reasoning, coding-agent, benchmark, vbvr-pro]
confidence: high
---

# Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models

## Citation

- **タイトル**: Solve Vision with Code: Coding Agents Are Stronger Visual Reasoners Than Video Models
- **著者**: Dezhi Luo (UCL) et al.（Fengyuan Yu, Haotian Zhang, Zehong Zhao, Ran Ji, Siyuan An, Huayi Qin, Kaia Gao, Zhongang Cai, Lei Yang, Ziqi Huang, Ruisi Wang, Mark Wang, Hokin Deng。所属は UCL・NTU・USC・UCSD・CMU・JHU・CUHK・UC Berkeley）(p.1)
- **発表**: 2026-11 頃（PDF 本文に発表年月・venue の記載なし。参考文献に 2026 年付きの引用あり）
- **arXiv**: — （PDF 本文に arXiv ID の記載なし。確認できなかった）
- **URL**: 本文に記載なし（ヘッダに solve-vision-with-code.com の表記あり）(p.4)
- **OCR 方式**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]・レイアウトモード）。要直読ページ p.4 / p.6 / p.7 / p.18 を PDF 原本のページ画像と pdftotext -layout で照合し、Table 1・Table 3・Fig. 2 周辺・Table 5 末尾の数値は OCR と一致していた（補正なし）。Table 5 の太字位置は p.16〜17 のページ画像で確認し、OCR が落とした太字は「3 者中の最大値（同点は全て太字）」で復元した。

## Summary

動画生成モデルを「最初のフレームとプロンプトから課題を解く視覚推論器」として評価する VBVR-Pro-Bench（500 インスタンス・100 タスクファミリー・5 カテゴリ）に対し、同じ入力・同じ出力仕様・同じ公式評価器のまま、解答媒体だけを「ピクセルの denoise」から「動画を描画するプログラムを書く」に差し替えて比較した研究 (p.1, p.2)。クローズドモデルの 3 エージェント（Codex + gpt-6-astra / Claude Code + Fable 5.1 / Gemini CLI + Gemini 3.1 Pro）は 0.923 / 0.894 / 0.893 を記録し、最強の動画モデル（RL で学習した VBVR-Pro-Wan2.2-I2V-A14B）の 0.670 を 0.22 以上上回った (p.2, Table 2)。OSS（open-weight）モデルでは GLM-5 が 0.572 で、RL 学習済みの 1 つを除く全動画モデルより上だった (p.2, Table 2)。さらにエージェントのプログラムを、画像から答えを実行時に取り出す depictive と、セッション内で決めた値を埋め込んで描画するだけの propositional に分類し、前者は Perception・Transformation で、後者は Abstraction・Knowledge で多いことを示した (p.7, p.8)。

## Key claims

### 何が新しいか（核心）

- 動画モデルを視覚推論器として評価する流れ（Veo 3 の chain-of-frames など）に対し、「ネイティブな動画生成の経路が、記号的な代替経路より信頼できるか」を同一条件で初めて直接比較した、と著者は位置づける (p.1)。比較の対象は同一ベンチマーク・同一評価器の上で、動画モデルは公開リーダーボード値を流用し再実行していない (p.2, p.4)。
- 中心の観察は、VBVR-Pro の大半のタスクで正解出力が「最初のフレームとプロンプトの決定的関数」であること。動画モデルはこの関数を生成過程の中で暗黙に復元する必要があるのに対し、コードを書くモデルは関数を明示し、描画をインタプリタに任せられる (p.2)。
- 追加の貢献は、エージェントが書いたプログラム 1,385 本を「再実行テスト」で振る舞い的に分類する depictive / propositional の区分（メンタルイメージ論争の depictive / propositional 表象に由来する命名）(p.3, p.7)。スコアが同じでもプログラムの一般性は異なり、スコアだけではモードを識別できないと示した (p.8)。
- 著者は 3 点を提供すると述べる。(1) 同一入力・出力コンテナ・公式評価器での比較（クローズド 3 エージェント＋ OSS 23 モデル対公開動画モデル、500 インスタンス全件・カテゴリ別スコア付き）、(2) 配信失敗と内容失敗を切り分ける効率分析、(3) プログラムの推論戦略の分析 (p.3)。
- 結論は「最初のフレームとプロンプトから計算で解ける課題に限れば、プログラム合成は現時点で動画生成よりかなり信頼できる経路」。ただし動画生成モデルが学習しうる限界を原理的に示すものではない、と明示している (p.9)。

### 手法

**評価プロトコル（Sec. 2）**

1. **タスク提示（Sec. 2.1）**: インスタンスごとに新しいコンテナを用意し、入力（最初のフレームとプロンプト）とハーネスが生成するタスク文を置く。タスク文は全エージェント・全インスタンスで構造が同じで、出力形式のみインスタンス固有。制約は 3 つ：画像・動画生成モデルを呼ばない、プロンプトが要求するものだけを変える、アクションをクリップ全体に渡って展開する (p.3)。エージェントには出力コンテナ仕様（フレームサイズ・フレームレート・フレーム数・長さ）も与える (p.2)。
2. **サンドボックス**: CPU のみの Python 環境、標準の画像・科学計算ライブラリとフォント導入済み。非特権ユーザー、固定のリソース上限、30 分の wall-clock 予算。ネットワークは API 呼び出しとパッケージ導入のため有効。生成系画像・動画モデル不使用は全イベントログと保持プログラムの監査で確認した。各インスタンス 1 回の試行でリトライなし。終了時に動画が無ければ 0 点 (p.3)。
3. **エージェント**: 市販のコマンドラインコーディングツールをそのまま使う（ファイル読み取り・コマンド実行・コード編集・完了判断まで反復）。公式の非対話モード・承認バイパス・既定設定で、システムプロンプト・スキル等の追加なし (p.3)。
4. **ベンチマーク（Sec. 2.2）**: VBVR-Pro-Bench に準拠。入力は 1024×1024 の画像とタスクプロンプト。評価キットは各ファミリーに 5 カテゴリのラベルを 1 つ以上付与し、k 個のラベルを持つファミリーは各カテゴリへ 1/k として数える。カテゴリのスコアは該当ファミリーのインスタンスの重み付き平均。16 ファミリーが複数ラベル (p.3, p.4)。
5. **採点（Sec. 2.3）**: 公式 VBVR-Pro-Bench 評価キットを無改変で、公開リーダーボードと同じモードで使用。各ファミリーのルールベース評価器が、古典的コンピュータビジョンと OCR で動画を記号的な正解と比較し [0,1] を返す。システムのスコアは 500 インスタンスの平均 (p.4)。
6. **効率指標（Sec. 2.4）**: 各 CLI の機械可読ログから、ツール呼び出し数・トークン（エージェント報告の入出力）・wall-clock 時間（コンテナ開始から終了までのモデル遅延込み）を導出。ツール呼び出しとトークンは 500 インスタンスの平均、時間は中央値。ツール使用の有無・タイムアウト到達・失敗インスタンスでのツール使用有無も記録。トークン数は同一エージェント内でのみ比較可能で、エージェント間は参考値（トークナイザとキャッシュが異なるため）(p.4)。

**depictive / propositional の分類（Sec. 3.4）**

- 対象は 3 つのクローズドエージェントが「自分のインスタンスを解いた」プログラム 1,385 本 (p.7)。
- depictive プログラム：最初のフレームのピクセル配列を操作（色フィルタ・領域計測・物体位置特定）し、そこで見つけたものから答えを導く。手順がインスタンスでなくタスクファミリーに紐づき、同一ファミリーの任意のインスタンスに転移する (p.7)。
- propositional プログラム：エージェントが事前に確定した座標・色値・セル番号などのハードコード値を、プログラムは描画するだけ。結論は外在化するが、結論に至る手順は外在化しない。別インスタンスで実行すると同じ（誤った）答えを描く (p.7)。
- 分類は振る舞いで行う。各プログラムを同一ファミリーの別インスタンス（VBVR-Pro-Bench が用意する 4 つの代替インスタンスの中から）で再実行する (p.7)。Fig. 3 の定義は次のとおり：新しい入力に答えが追随する（以前と同等に採点される、または新フレームの計測中に失敗する）なら depictive、実行は成功するが同じ（今は誤った）答えを描くなら propositional。判定は 2 インスタンスの最終フレームで変化した領域の重なりで行う。中間のグレー帯は、答えの一部しか転移しない、または異なるが誤った答えを描くプログラム (p.8, Fig. 3 キャプション)。2 ラベル持つファミリーは両カテゴリへ半分ずつ、3 ラベルは 3 等分（Table 3 と同様）(p.8)。
- 命名の根拠：メンタルイメージ論争（Kosslyn, 1980 / Pylyshyn, 1981）。depictive 表象は表現対象の空間構造を保ち、保持された配列的構造の「検査」で推論する。propositional 表象は離散的な記号的断言を amodal な媒体で保持し、空間的な検査でなく検索で取り出す (p.7)。著者は depictive プログラムも厳密な意味でアナログではなく（画像を表す配列を操作する記号的コード）、人間の視覚認知との対応は未解決であることを断った上で、比較として有用と述べる (p.7)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベンチマーク | VBVR-Pro-Bench（Xu et al., 2026）：100 タスクファミリー × 5 インスタンス = 500。5 カテゴリ（abstraction / perception / spatiality / transformation / knowledge）、記号的正解付き | (p.2) |
| 各カテゴリのファミリー数 | Perception 39 / Abstraction 25 / Knowledge 20 / Transformation 19 / Spatiality 17。16 ファミリーが複数ラベル（k ラベルなら各カテゴリに 1/k） | (p.3, p.4) |
| 入力 | 1024×1024 の最初のフレーム画像 + タスクプロンプト（+ 出力コンテナ仕様：フレームサイズ・fps・フレーム数・長さ） | (p.2, p.3) |
| 実行環境 | インスタンスごとに新規コンテナ、CPU のみ、非特権ユーザー、30 分 wall-clock（タイムアウト 1,800 s）、1 試行・リトライなし、ネットワーク有効（API・パッケージ導入用） | (p.2, p.3) |
| 制約 | 画像・動画生成モデルの呼び出し禁止（全ログ・保持プログラムを監査）、真値・生成器・メタデータへのアクセスなし | (p.2, p.3) |
| クローズドエージェント | Codex CLI 0.154.0 + gpt-6-astra / Claude Code 2.1.268 + Claude Fable 5.1（Amazon Bedrock）/ Gemini CLI 0.59.0 + gemini-3.1-pro-preview（公式非対話モード・承認バイパス・既定設定） | (p.4, Table 1) |
| OSS モデル | OpenCode（1.18.30）で 24 モデルを Amazon Bedrock 経由で評価（GLM・Kimi・MiniMax・DeepSeek・Qwen・[[wiki/entities/gpt-oss|gpt-oss]]・Nemotron・Mistral・Llama・Gemma 系）。DeepSeek R1 は Bedrock でツール呼び出し不可のため除外し 23 モデルがスコア対象 | (p.4, p.12 参考文献) |
| 動画モデル | VBVR-Pro 公開リーダーボードの値（14 モデル中の上位 11 を掲載）。再実行せず、同一キットで算出済みの値 | (p.4, Table 2) |
| 採点 | 公式評価キットを無改変・リーダーボードと同じモード。500 インスタンス平均 | (p.4) |
| 比較システム数 | 37（3 + 23 + 11） | (p.4, Table 2) |
| 学習 | 該当なし（エージェントはオフザシェルフで学習・微調整なし。動画モデル側は VBVR-Pro の学習済み公開チェックポイント）。計算資源（GPU 等）の記載なし | (p.3) |

### 主結果

**Table 2: VBVR-Pro-Bench の総合順位（500 インスタンス）**

各システムの Score は 500 インスタンスの平均、Videos は動画を書き出せたインスタンス数（動画モデルは未実行のため「—」）。Rank は 37 システム中の順位。† は全試行で動画なし（ツールを一度も呼ばない）(p.5, Table 2)。コーディングエージェント行は本研究の実行、動画モデル行は公開値。キャプションによれば最良のコーディングエージェント（Codex）と最良の動画モデル（VBVR-Pro-Wan2.2-I2V-A14B (RL)）が網掛けされ、Codex のスコアは太字。

| Rank | System | Score | Videos |
|---|---|---|---|
| 1 | Codex (gpt-6-astra) | **0.923** | 500 |
| 2 | Claude Code (Fable 5.1) | 0.894 | 500 |
| 3 | Gemini CLI (Gemini 3.1 Pro) | 0.893 | 500 |
| 4 | VBVR-Pro-Wan2.2-I2V-A14B (RL)（動画モデル） | 0.670 | — |
| 5 | GLM-5（OpenCode） | 0.572 | 495 |
| 6 | VBVR-Pro-Wan2.1-I2V-14B（動画モデル） | 0.562 | — |
| 7 | [[wiki/entities/kimi-k2-5|Kimi K2.5]] | 0.557 | 498 |
| 8 | VBVR-Wan2.2（動画モデル） | 0.517 | — |
| 9 | Seedance 2.0（動画モデル） | 0.499 | — |
| 10 | VBVR-Pro-Wan2.2-TI2V-5B（動画モデル） | 0.470 | — |
| 11 | MiniMax M2.5 | 0.451 | 488 |
| 12 | VBVR-Pro-LTX2.3（動画モデル） | 0.425 | — |
| 13 | Kling VIDEO 3.0（動画モデル） | 0.392 | — |
| 14 | DeepSeek V3.2 | 0.378 | 475 |
| 15 | Devstral 2 123B | 0.350 | 494 |
| 16 | Kimi K2 Thinking | 0.313 | 406 |
| 17 | Veo 3.1（動画モデル） | 0.309 | — |
| 18 | gpt-oss-120b | 0.270 | 380 |
| 19 | Qwen3-Coder-Next | 0.264 | 498 |
| 20 | Nemotron Super 3 120B | 0.200 | 436 |
| 21 | Wan2.2-I2V-A14B（動画モデル） | 0.182 | — |
| 22 | Qwen3-Coder-30B-A3B | 0.143 | 480 |
| 23 | Mistral Large 3 675B | 0.127 | 254 |
| 24 | LTX-2.3-I2AV（動画モデル） | 0.112 | — |
| 25 | GLM-4.7-Flash | 0.104 | 470 |
| 26 | Wan2.1-I2V-14B-720P（動画モデル） | 0.100 | — |
| 27 | gpt-oss-20b | 0.079 | 148 |
| 28 | Qwen3-Next-80B-A3B | 0.070 | 167 |
| 29 | Llama 4 Scout | 0.049 | 269 |
| 30 | Nemotron Nano 3 30B | 0.028 | 91 |
| 31 | Qwen3-VL-235B-A22B | 0.025 | 70 |
| 32 | Qwen3-32B | 0.004 | 25 |
| 33 | Llama 4 Maverick | 0.001 | 7 |
| 34 | Gemma 3 27B | 0.000 | 0† |
| 35 | Gemma 3 12B | 0.000 | 0† |
| 36 | Magistral Small | 0.000 | 0† |
| 37 | Llama 3.3 70B | 0.000 | 0† |

(p.5, Table 2) 補足：原表は左右 2 段組で、動画モデルと OSS 続きは右段。PDF 原本のページ画像と OCR の順位・スコア・Videos が一致することを確認。

- 本文の説明：クローズド 3 エージェントが上位 3 位を占め、全 500 インスタンスで動画を提出した。最良の動画モデル VBVR-Pro-Wan2.2-I2V-A14B は域内タスクファミリーで評価器を報酬に RL 学習されたもので、0.670（Codex より 0.253 低い）。次点の動画モデル VBVR-Pro-Wan2.1-I2V-14B はさらに 0.108 低い (p.4)。再計算：0.923 − 0.670 = 0.253、0.670 − 0.562 = 0.108 で本文と一致。
- 本文は 3 エージェントがいずれも最強動画モデルを 0.22 以上上回るとも述べる (p.2)。再計算：0.893 − 0.670 = 0.223。

**Table 1: 3 つのクローズドエージェント**

| Agent (CLI) | Version | Model |
|---|---|---|
| Codex CLI (OpenAI, 2026) | 0.154.0 | gpt-6-astra |
| Claude Code ([[wiki/entities/anthropic|Anthropic]], 2026) | 2.1.268 | Claude Fable 5.1 (Amazon Bedrock) |
| Gemini CLI (Google, 2026) | 0.59.0 | gemini-3.1-pro-preview |

(p.4, Table 1)

**Table 3: カテゴリ別スコア**

括弧内は各ラベルを持つファミリー数。キャプションによれば、エージェント間の列ごとの最良を太字、2 位を下線（表では 2 位の下線を `_` で表記）。最終行の最良動画モデルのカテゴリスコアは VBVR-Pro 公開のスプリット別カテゴリスコア（Xu et al., 2026, Table 4）を同じ重みで結合したもの（入力は小数 3 桁に丸め）で、Overall は公開リーダーボード値 (p.6, Table 3)。

| System | Abstraction (25) | Perception (39) | Spatiality (17) | Transformation (19) | Knowledge (20) | Overall (100) |
|---|---|---|---|---|---|---|
| **クローズド（コーディングエージェント）** | | | | | | |
| Codex (gpt-6-astra) | **0.964** | _0.942_ | **0.903** | _0.908_ | **0.872** | **0.923** |
| Claude Code (Fable 5.1) | 0.828 | 0.934 | _0.901_ | **0.933** | _0.851_ | _0.894_ |
| Gemini CLI (Gemini 3.1 Pro) | _0.887_ | **0.960** | 0.816 | 0.884 | 0.850 | 0.893 |
| **OSS（OpenCode）** | | | | | | |
| GLM-5 | 0.477 | 0.723 | 0.482 | 0.546 | 0.492 | 0.572 |
| Kimi K2.5 | 0.413 | 0.697 | 0.528 | 0.543 | 0.488 | 0.557 |
| MiniMax M2.5 | 0.351 | 0.602 | 0.427 | 0.403 | 0.334 | 0.451 |
| DeepSeek V3.2 | 0.308 | 0.521 | 0.368 | 0.277 | 0.276 | 0.378 |
| Devstral 2 123B | 0.289 | 0.465 | 0.375 | 0.282 | 0.234 | 0.350 |
| Kimi K2 Thinking | 0.233 | 0.453 | 0.348 | 0.201 | 0.195 | 0.313 |
| gpt-oss-120b | 0.224 | 0.344 | 0.295 | 0.166 | 0.245 | 0.270 |
| Qwen3-Coder-Next | 0.256 | 0.368 | 0.199 | 0.176 | 0.209 | 0.264 |
| **最良の動画モデル** | | | | | | |
| VBVR-Pro-Wan2.2-I2V-A14B (RL) | 0.741 | 0.488 | 0.771 | 0.840 | 0.699 | 0.670 |

(p.6, Table 3) 補足：PDF 原本のページ画像と pdftotext -layout の双方で OCR 値と一致を確認（ただし最終行の最良動画モデルは OCR で欠落しており原本から補った）し、太字・下線位置もページ画像から転記。

- 本文：3 エージェントはどのカテゴリでも 0.8 超。Abstraction・Knowledge・Spatiality は Codex、Perception は Gemini CLI、Transformation は Claude Code が首位 (p.5)。
- 3 エージェントは最良動画モデルをどのカテゴリでも上回り、差が最小なのは Transformation、最大は Perception (p.5)。再計算（Codex 基準の差）：Perception 0.942 − 0.488 = 0.454、Transformation 0.908 − 0.840 = 0.068（Claude Code の Transformation 差は 0.933 − 0.840 = 0.093、Gemini CLI は 0.884 − 0.840 = 0.044）。
- 動画モデル自身のプロファイルも Transformation が最高（0.840）、Perception が最低（0.488）で、エージェントは 5 カテゴリを通して範囲が狭い (p.5)。
- Perception の差は注意して解釈すべきとされる：位置特定・計測が中心で、連結成分解析や色フィルタといった規則ベースのコードが厳密に実行できる処理のため、見かけの優位が膨らむ。Transformation の小さい差は逆に、時間的な物体変形は明示的なアルゴリズム構築よりも動画データから自然に獲得できる能力であることを反映しうる (p.5)。
- OSS モデルは異なるプロファイル：最強カテゴリは Perception で、クローズドエージェント平均との差が最小なのも Perception、最大は Abstraction (p.5)。最初のフレームを正しく読むのは最強 OSS なら届くが、規則推論で最も遅れる (p.5)。

### Ablation・分析

本論文は構成要素を抜く ablation を行っていない。以下は分析（配信失敗・効率・戦略分類・挙動）である。

**配信失敗と効率（Sec. 3.3, Appendix B）**

- GLM-5（OpenCode）は 37 システム中 5 位、Kimi K2.5 は 7 位。この 2 つより下はスコアが急落し、配信した動画数に追随する（Spearman ρ = 0.93, n = 23）(p.6)。動画が出なければ 0 点のため、配信失敗が最低スコアの主因。
- 配信失敗は 3 パターン (p.6)：
  - **ツール未使用**: Gemma 3 27B・Gemma 3 12B・Llama 3.3 70B・Magistral Small は 500 回の試行で一度もツールを呼ばず散文で応答。ツール呼び出しをプレースホルダコード付きのリテラル文字列として出力し、何も実行せずファイルも書かないものもある。
  - **早期終了**: Qwen3-32B と Llama 4 Maverick はインスタンスあたり平均 3 回未満のツール呼び出しで、それぞれ 25・7 本の動画しか納品しない。Qwen3-32B は通常コードの骨組みを書いて実行せずに終了、Llama 4 Maverick は存在しない sub-agent 種別へ委任して止まる。
  - **タイムアウト**: Qwen3-Coder-Next は 93 インスタンスで 1,800 s の制限に達した（他の全モデルの合計より多い）が、うち 2 件を除き制限前に動画を書いており 498 本を納品する。スコア 0.264 は配信ではなく内容の品質を反映する。
- 動画を出した OSS エージェントの中ではツール呼び出しが多いほど高スコア（Spearman ρ = 0.88; Fig. 2）。ただし最低スコアのエージェントが動画納品前に終了するためで、上位では成り立たない。クローズドは 1 インスタンスあたり 3〜25 回で到達し、上位 2 OSS は約 40〜50 回・Codex の 20 倍超の入力トークンを使いながら 0.3 超低い (p.6)。動画納品に必要な最低限を超えると呼び出し数はスコアを予測しない (p.6)。
- 3 つのクローズドエージェントは 0.030 以内の差だがコストは大きく異なる。Codex 比で Claude Code は約 3 倍のツール呼び出しと 4 倍の入力トークン、Gemini CLI は約 8 倍の呼び出しと 12 倍のトークンを使い、スコアは 0.029 と 0.030 低いだけ。同等の性能がほぼ 1 桁のコスト幅にまたがる (p.7)。
- 同一エージェント内では呼び出しが多いインスタンスほど難しい。エージェントごとに 500 インスタンスをツール呼び出し数の四分位に分けると、最多呼び出し四分位が最低スコアになるのは Claude Code（0.843）と Gemini CLI（0.819）。呼び出し数は思考の丁寧さでなくインスタンスの難易度の指標と読むのが妥当 (p.7)。
- Fig. 2 は、動画を 1 本以上出した 22 エージェントについて、平均ツール呼び出し数（対数軸）対スコアを示す散布図。円の面積は 500 本中の納品動画数に比例。濃い青がクローズド、薄い青が OpenCode 下の OSS。動画ゼロの 4 エージェントは除外。上位 9 エージェントの値は Table 4 (p.7, Fig. 2)。図中の数値は直読しておらず、軸ラベルと凡例のみ確認（散布図の個々の点の座標は未読）。

**Table 4: 1 インスタンスあたりのコスト**

値は 500 インスタンスの平均（実行時間のみ秒の中央値）。Tool use は 1 回以上ツール呼び出しをしたインスタンスの割合、In / Out は 1 インスタンスあたりの入力・出力トークン（千単位）、Timeouts は 1,800 s 制限で終了したインスタンス数（制限前に書かれた動画は採点される）。Claude Code のトークン数はメインモデルのみで、補助的な Sonnet 5 の呼び出しは 0.6% 加算 (p.16, Table 4)。

| Agent | Score | Videos | Tool use | Calls | Median s | In (k) | Out (k) | Timeouts |
|---|---|---|---|---|---|---|---|---|
| Codex (gpt-6-astra) | **0.923** | **500** | **1.00** | **3.2** | **22** | **57** | **1.2** | **0** |
| Claude Code (Fable 5.1) | 0.894 | 500 | 1.00 | 9.2 | 105 | 233 | 7.3 | 0 |
| Gemini CLI (Gemini 3.1 Pro) | 0.893 | 500 | 1.00 | 25.3 | 218 | 659 | 7.5 | 0 |
| GLM-5 | 0.572 | 495 | 1.00 | 48.0 | 378 | 1569 | 16.3 | 12 |
| Kimi K2.5 | 0.557 | 498 | 0.99 | 41.9 | 336 | 1213 | 19.2 | 0 |
| MiniMax M2.5 | 0.451 | 488 | 0.99 | 45.7 | 420 | 1295 | 19.8 | 0 |
| DeepSeek V3.2 | 0.378 | 475 | 1.00 | 32.9 | 277 | 636 | 13.6 | 0 |
| Devstral 2 123B | 0.350 | 494 | 0.99 | 38.7 | 344 | 839 | 13.1 | 0 |
| Kimi K2 Thinking | 0.313 | 406 | 0.96 | 21.8 | 125 | 509 | 15.5 | 1 |

(p.16, Table 4) 補足：Codex 行の太字は p.16 のページ画像で確認。

再計算：Claude Code / Codex は 9.2 / 3.2 = 2.9 倍の呼び出し・233 / 57 = 4.1 倍の入力、Gemini CLI / Codex は 25.3 / 3.2 = 7.9 倍・659 / 57 = 11.6 倍で本文の「約 3・4・8・12 倍」と整合。GLM-5 の入力 1569 / 57 = 27.5 倍で「20 倍超」と整合。

**depictive / propositional の分布（Sec. 3.4, Fig. 3）**

- depictive の割合：Perception 67%、Transformation 45%（物体を位置特定・計測・移動する、コードがピクセルから見つけられるタスク）。Abstraction で 33%、Knowledge で 27% に低下する (p.7, p.8)。propositional の割合は Abstraction 26%、Knowledge 28% で最大、Transformation は 6% (p.8)。ルール認識や蓄積知識の適用が要るタスクでは、エージェントがセッション内で答えを確定することが多い。
- Spatiality は中間で、場面読み取りと経路・関係の計算が混在 (p.8, Sec. D.3)。
- エージェント別：Claude Code は計測をプログラム内に保つ率が高く（depictive 61%）、Codex は 35%。Gemini CLI は 500 インスタンス中 10 件（2.0%）しか画像を開かないが、プログラムの 17% が propositional（定数がセッション中の探索スクリプトで得られたため）(p.8, Sec. D.1)。
- どちらのモードもスコアを予測しない：Codex は 3 者中最高だが、Abstraction のプログラムのうち depictive は 24% のみ (p.8)。カテゴリとの対応は、モードが必要な推論の性質に追随することを示唆する：フレームへの空間操作を要するタスクは depictive を、規則推論・知識検索を要するタスクは propositional を多く生む (p.8)。

**G-131 の事例（Fig. 4）**

G-131（増大サイズ系列課題）の 1 インスタンス。最初のフレームには、1 行に並ぶ位置のうち先頭 3 つにオレンジ色の円が大きくなる順に置かれ、4 番目は空欄で、4 つの候補が提示される。Claude Code と Codex は同じ正解候補を選び、同じスコアを得るが、プログラムは異なる (p.8)。
- Claude Code：色付き領域を抽出し、円の幅を測り（21、39、57 ピクセル）、一定の差（18 ピクセル）を計算して次の幅（75 ピクセル）を予測し、各候補を色・形・サイズの復元した制約に照らして検証する。手順の全体を保持する depictive で、別インスタンスでも答えを再計算する。
- Codex：セッション中に答えを確定し、プログラムは固定ピクセル座標と、説明の再現と選択肢のハイライトのための描画操作しか含まない propositional で、別インスタンスでも同じ位置をハイライトする。
- 同一出力が一般性の異なるプログラムを隠すため、スコアだけではモードは識別できない (p.8)。他の 2 例は付録 D.4 (p.8)。

**付録 D: クローズドエージェントの挙動分析**

- **D.1 ツール使用プロファイル (p.18, p.19)**：1,500 のクローズドエージェントのトレース（3 エージェント × 500）の全ツール呼び出しを、画像閲覧・ピクセル探査・OCR・コード作成・プログラム描画・出力確認・パッケージ導入・環境設定に分類した。Codex はマルチモーダル画像入力を直接使って最初のフレームを解釈し、少数のピクセル探査の後にコードを書き始める。Claude Code は直接の目視とピクセル計測を併用し、最初のプログラムの後に自分の描画出力を頻繁に再確認する。Gemini CLI は画像ファイルをほとんど開かず、ピクセル値を調べるスクリプトで場面の内容を再構成し、テキストの抽出が必要なときは OCR を呼ぶ。各[[wiki/concepts/agent-tool-use|エージェントのツール使用]]の配分は 5 カテゴリを通じて比較的安定し、エージェント間でプロファイルが明確に異なる (p.19, Fig. 5)。数値：Claude Code は 1 タスクあたり平均 2.8 回の画像閲覧と 3.3 回のピクセル探査で、タスクの 94.0% で自分の描画出力を検証する。Codex の自己検証はタスクの 13.8% のみ。Gemini CLI は 1 タスクあたり平均 17.1 回のピクセル探査で、画像ファイルを直接開くのはタスクの 2.0% 未満。3 トレース集合で観測された 53 回のパッケージ導入イベントはすべて Gemini CLI によるもの。OCR は Knowledge タスクの 13.0% で呼ばれるが、Perception タスクでは 0%。Fig. 5 のパネル見出しは Codex 3.2 calls・Claude 9.2 calls・Gemini 25.3 calls（Table 4 の Calls と一致）(p.18, Fig. 5)。
- **D.2 セッションの時間構造 (p.19)**：3 エージェントともプログラム構築の前にタスクを知覚する大枠は同じだが、情報収集からプログラム構築への移行時期と、両フェーズの重なり方が異なる。solve.py への最初の書き込みの前のツール呼び出し数の中央値は Codex 3、Claude Code 7、Gemini CLI 19。Codex は離散的なフェーズ遷移が乏しく、必要な情報を得ると完全なプログラムを書いて提出する、ほぼ 1 パスの軌跡で反復が最小。Claude Code は inspect-author-verify（観察→作成→検証）の構造が顕著で、初期は画像の閲覧と計測、中期はプログラム構築、後期は自分の描画出力の視覚的検証が中心（後期のツール呼び出しの 56% が画像閲覧）。Gemini CLI は知覚とコーディングの境界が明確でなく、ピクセル探査がセッションを通じて続き、プログラム更新と交互に行われる。1 タスクあたり平均約 3.4 回のコード作成・修正を行い、段階的でなく反復的な probe-and-adjust の軌跡を示す。この違いはカテゴリとインスタンスを通じて一貫する。
- **D.3 カテゴリ別のプログラム構造 (p.19)**：Spatiality ではプログラムの 39% が明示的な組合せ探索（幅優先探索や最短経路アルゴリズム）を含み、空間タスクの相当部分が離散的な経路計画に帰着することを示す。Knowledge は数値物理シミュレーションが目立つ唯一のカテゴリで、約 14% のプログラムが離散時間ステップ・速度成分・反発係数で必要な力学をモデル化する。Abstraction はピクセルの直接コピーが最多で約 17%（Raven 型タスクで、プログラムが行列セル間でピクセル領域をそのままコピーし、図形を手続き的に描き直さずに元の色と線を保つ）。カテゴリは推論モードだけでなく、プログラム内の計算戦略も異にする。
- **D.4 追加の事例**：下の 2 例。

**G-161（depictive・実行時に計測）(p.19, p.20, Fig. 6)**

G-161 は、複数の円のうち 2 番目に大きいものの周囲に赤いリングを描く課題（out-of-domain・インスタンス 00000）。Codex は最初のフレームを画像添付として受け取り、2 回のツール呼び出し（1 回目はディレクトリ一覧とプロンプトの読み取り、2 回目はプログラムの作成と実行）で解く。メッセージ上では答えを散文で述べる（「右下の中くらいの円」）が、プログラムはその文を使わない。色の彩度でフレームを閾値化し、連結成分にラベルを付け、ピクセル面積で並べて 2 番目を取り（5〜10 行目）、リングの中心と半径をその成分の外接矩形から求める（10〜12 行目）。コードに書き込まれた数値は、彩度の閾値、リングの余白と幅、フレーム数だけ。円が 4 つあり大きさ・色・位置が異なるインスタンス 00001 で再実行すると、再び 2 番目に大きい円にリングを描いてスコア 1.0（コメントは「3 つの塗り円」と述べたまま）。G-161 のクローズドエージェントの 15 本のプログラム全てが転移テストでこのように振る舞った：12 本が 1.0 で転移し、3 本は新フレームでクラッシュ。古い答えを描くものはない。実行には出力 780 トークン (p.19, p.20, Fig. 6)。Fig. 6 のコードは、フレーム 40 枚（`range(40)`）、彩度閾値 50（`rng > 50`）、半径に 13 を加える、リング幅 20、4 倍スーパーサンプリング（4096×4096 から 1024×1024 へ LANCZOS 縮小）、赤 (255, 0, 0) で arc を 360×frame/39 度まで描く構成 (p.20, Fig. 6)。

**G-13（propositional・ピクセル厳密な描画）(p.20, p.21, Fig. 7)**

G-13 は番号付きセルのグリッド上でスプライトをゴールセルまで有効な最短経路で動かす課題（インスタンス 00000）。Codex はフレームを 1 回探査してスプライトの外接矩形を確定した後、視覚的な読み取りから経路の 9 つの角セルを直接書き下し、各区間にマンハッタン長をコメントで付し（5, 8, 8, 8）、その角の列をセル単位の軌跡へ展開する。出力動画の各フレームは、入力画像から開始セルのスプライトを背景ピクセルの復元で消し、経路上の補間位置にスプライトをピクセル単位で再スタンプして構成され、グリッド（番号・線・色）は一切変更されない。結果は物理タスクのシミュレーションで作ったように見えるが、実際にはセッションで導いた経路をそのまま描画しただけ。3 回のツール呼び出し・20 秒・スコア 1.0 (p.20, p.21, Fig. 7)。Fig. 7 のコード：スプライトのオレンジ (255,165,0)、角セル列は (2,4)→(2,8)→(1,8)→(3,8)→(3,2)→(8,2)→(8,5)→(8,4)→(1,4)、セル中心は (51+102x, 51+102y)、フレーム数 107（hold, travel, hold）(p.21, Fig. 7)。

**Table 5: クローズドエージェントのタスク別スコア（100 ファミリー）**

各エントリは 5 インスタンスの公式評価器スコアの平均（動画なしは 0）、3 者中の最良を太字。In-Domain（ID）50 タスクは VBVR-Pro に学習データがあり、Out-of-Domain（OOD）50 タスクは全学習から除外 (p.16, Table 5)。カテゴリは各ファミリーの最初のラベルで数えた値（Fig. 3 と同様。Sec. 2.2 は全ラベルを数えるため合計が 100 を超える）。太字は PDF 原本のページ画像（p.16, p.17）で確認し、同点の最良は全て太字。OCR が落とした太字は 3 者中の最大値で復元した。p.18 の末尾 13 行は PDF 原本と pdftotext の双方で OCR と一致（OCR は generator 名を下線付き、PDF のテキストレイヤーは空白区切りで同一）。

| Task | Generator | Split | Category | Codex | Claude Code | Gemini CLI |
|---|---|---|---|---|---|---|
| G-3 | stable_sort | ID | Perception | **1.000** | **1.000** | **1.000** |
| G-5 | multi_object_placement | ID | Transformation | **1.000** | **1.000** | **1.000** |
| G-8 | track_object_movement | ID | Spatiality | **1.000** | **1.000** | **1.000** |
| G-9 | identify_objects_in_region | ID | Perception | 0.898 | **0.938** | 0.627 |
| G-13 | grid_number_sequence | ID | Spatiality | **1.000** | **1.000** | **1.000** |
| G-15 | grid_avoid_obstacles | ID | Spatiality | 0.414 | **0.805** | 0.609 |
| G-16 | grid_go_through_block | ID | Spatiality | **0.845** | 0.843 | 0.758 |
| G-18 | grid_shortest_path | ID | Spatiality | **1.000** | **1.000** | **1.000** |
| G-21 | multiple_occlusions_vertical | ID | Knowledge | **0.996** | **0.996** | **0.996** |
| G-25 | seperate_object_spinning | ID | Transformation | **0.999** | **0.999** | 0.857 |
| G-29 | chart_extreme_with_data | ID | Knowledge | **0.586** | 0.566 | 0.320 |
| G-31 | directed_graph_navigation | ID | Spatiality | 0.987 | **0.989** | **0.989** |
| G-39 | attention_shift_different | ID | Transformation | 0.620 | **0.740** | 0.618 |
| G-41 | grid_highest_cost | ID | Knowledge | **1.000** | 0.770 | **1.000** |
| G-43 | understand_scene_structure | ID | Knowledge | 0.215 | 0.003 | **0.770** |
| G-45 | key_door_matching | ID | Spatiality | **1.000** | **1.000** | **1.000** |
| G-51 | predict_next_color | ID | Abstraction | 0.926 | 0.934 | **0.995** |
| G-131 | select_next_figure_increasing_size_sequence | ID | Abstraction | **1.000** | 0.799 | 0.786 |
| G-134 | select_next_figure_large_small_alternating_sequence | ID | Abstraction | **1.000** | **1.000** | 0.971 |
| G-138 | spot_unique_non_repeated_color | ID | Perception | 0.804 | **0.883** | 0.874 |
| G-158 | identify_all_hollow_points | ID | Perception | **1.000** | **1.000** | **1.000** |
| G-194 | construct_concentric_ring | ID | Transformation | **1.000** | **1.000** | **1.000** |
| O-10 | shape_outline_fill | ID | Abstraction | **0.998** | 0.977 | 0.794 |
| O-12 | shape_color_then_scale | ID | Abstraction | **0.970** | 0.969 | 0.964 |
| O-13 | shape_outline_then_move | ID | Abstraction | **0.941** | 0.011 | 0.591 |
| O-14 | shape_scale_then_outline | ID | Abstraction | **0.779** | 0.008 | 0.576 |
| O-15 | ball_bounces_given_time | ID | Knowledge | **0.675** | 0.547 | 0.542 |
| O-16 | color_addition | ID | Knowledge | **1.000** | **1.000** | **1.000** |
| O-18 | glass_refraction | ID | Knowledge | **1.000** | 0.999 | 0.995 |
| O-19 | mirror_reflection | ID | Knowledge | 0.765 | **0.840** | 0.797 |
| O-21 | construction_blueprint | ID | Spatiality | **0.798** | 0.619 | 0.243 |
| O-23 | domino_chain_branch_path_prediction | ID | Knowledge | **0.833** | 0.482 | 0.588 |
| O-24 | domino_chain_gap_analysis | ID | Knowledge | 0.758 | **0.886** | 0.758 |
| O-25 | LEGO_construction_assembly | ID | Spatiality | **1.000** | 0.852 | 0.662 |
| O-29 | ballcolor | ID | Abstraction | **0.728** | 0.411 | 0.487 |
| O-30 | bookshelf | ID | Abstraction | **0.938** | 0.923 | **0.938** |
| O-31 | ball_eating | ID | Abstraction | 0.793 | **0.890** | 0.629 |
| O-32 | rolling_ball | ID | Transformation | 0.324 | **0.697** | 0.612 |
| O-33 | counting_object | ID | Perception | **0.935** | 0.693 | 0.872 |
| O-34 | dot_to_dot_task | ID | Knowledge | 0.970 | 0.970 | **0.980** |
| O-36 | grid_shift | ID | Transformation | 0.993 | 0.996 | **0.999** |
| O-37 | light_sequence | ID | Perception | **1.000** | **1.000** | **1.000** |
| O-38 | majority_color | ID | Perception | **1.000** | **1.000** | **1.000** |
| O-44 | rotation_puzzle | ID | Abstraction | 0.990 | **0.993** | 0.893 |
| O-45 | sequence_completion | ID | Abstraction | **1.000** | **1.000** | **1.000** |
| O-47 | sliding_puzzle | ID | Abstraction | **1.000** | **1.000** | **1.000** |
| O-52 | traffic_light | ID | Knowledge | 0.799 | **0.876** | 0.835 |
| O-53 | clock | ID | Knowledge | 0.977 | **0.983** | 0.980 |
| O-55 | rotation | ID | Spatiality | **0.681** | 0.635 | 0.412 |
| O-75 | communicating_vessels | ID | Knowledge | 0.992 | **1.000** | 0.999 |
| G-24 | separate_objects_no_spin | OOD | Transformation | **0.964** | **0.964** | **0.964** |
| G-47 | multiple_keys_for_onedoor | OOD | Spatiality | **0.999** | **0.999** | **0.999** |
| G-54 | connecting_color | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-135 | select_next_figure_small_large_alternating_sequence | OOD | Abstraction | **1.000** | **1.000** | **1.000** |
| G-136 | locate_point_in_overlapping_area | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-140 | locate_topmost_unobscured_figure | OOD | Spatiality | 0.966 | 0.978 | **0.988** |
| G-147 | identify_unique_figure_in_uniform_set | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-160 | circle_largest_numerical_value | OOD | Knowledge | **1.000** | **1.000** | **1.000** |
| G-161 | mark_second_largest_shape | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-167 | select_longest_polygon_side | OOD | Perception | **1.000** | 0.800 | **1.000** |
| G-168 | identify_nearest_to_square_rectangle | OOD | Perception | **1.000** | **1.000** | 0.999 |
| G-169 | locate_intersection_of_segments | OOD | Perception | 0.993 | **1.000** | 0.986 |
| G-174 | arrange_circles_by_circumference | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-189 | draw_midpoint_perpendicular_line | OOD | Perception | 0.986 | **0.992** | 0.978 |
| G-193 | draw_next_sized_shape | OOD | Abstraction | **0.989** | **0.989** | 0.987 |
| G-202 | mark_wave_peaks | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-206 | identify_pentagons | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-212 | find_incorrect_arrow_direction | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-217 | circle_central_dot | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-218 | identify_largest_angle_in_triangle | OOD | Perception | 0.200 | 0.600 | **1.000** |
| G-219 | select_leftmost_shape | OOD | Spatiality | **0.988** | **0.988** | 0.789 |
| G-221 | outline_innermost_square | OOD | Spatiality | 0.777 | **0.818** | 0.808 |
| G-222 | mark_tangent_point_of_circles | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-223 | highlight_horizontal_lines | OOD | Perception | 0.988 | **1.000** | **1.000** |
| G-240 | add_borders_to_unbordered_shapes | OOD | Perception | **0.946** | 0.930 | 0.905 |
| G-247 | identify_chinese_character | OOD | Knowledge | **1.000** | **1.000** | **1.000** |
| G-248 | mark_asymmetrical_shape | OOD | Perception | **1.000** | **1.000** | **1.000** |
| G-250 | color_triple_intersection_red | OOD | Perception | 0.982 | 0.972 | **0.983** |
| G-273 | high_density_liquid | OOD | Knowledge | 0.905 | **0.935** | 0.900 |
| O-2 | pigment_color_mixing_subtractive | OOD | Knowledge | **1.000** | **1.000** | **1.000** |
| O-5 | symbol_deletion | OOD | Abstraction | **1.000** | 0.606 | **1.000** |
| O-6 | 2d_geometric_transformation | OOD | Transformation | **0.970** | **0.970** | 0.842 |
| O-9 | shape_scaling | OOD | Abstraction | **0.990** | 0.982 | 0.988 |
| O-11 | shape_color_then_move | OOD | Abstraction | **0.998** | 0.732 | 0.991 |
| O-22 | construction_stack | OOD | Abstraction | **0.983** | 0.850 | 0.745 |
| O-27 | move_2_object_to_2_target | OOD | Transformation | **1.000** | **1.000** | 0.948 |
| O-39 | maze | OOD | Spatiality | **1.000** | **1.000** | **1.000** |
| O-43 | object_subtraction | OOD | Perception | 0.949 | **0.981** | **0.981** |
| O-46 | shape_sorter | OOD | Transformation | 0.998 | **0.999** | 0.949 |
| O-49 | symmetry_completion | OOD | Spatiality | **1.000** | **1.000** | 0.800 |
| O-54 | control_panel | OOD | Abstraction | **0.949** | 0.870 | 0.837 |
| O-56 | raven | OOD | Abstraction | **1.000** | **1.000** | 0.935 |
| O-58 | symbol_delete | OOD | Abstraction | **1.000** | **1.000** | **1.000** |
| O-59 | symbol_insert | OOD | Abstraction | 0.960 | **1.000** | 0.936 |
| O-60 | symbol_substitute | OOD | Abstraction | **1.000** | **1.000** | **1.000** |
| O-61 | symbol_edit | OOD | Abstraction | **1.000** | **1.000** | 0.896 |
| O-62 | gravity_physics | OOD | Knowledge | 0.924 | **1.000** | 0.905 |
| O-64 | animal_matching | OOD | Transformation | **0.991** | **0.991** | 0.982 |
| O-65 | animal_size_sorting | OOD | Perception | **1.000** | **1.000** | **1.000** |
| O-85 | 2d_object_rotation | OOD | Transformation | 0.960 | **0.962** | 0.961 |

Table 5 の集計（再計算）：Codex の平均 0.92282 → 0.923、Claude Code 0.8943 → 0.894、Gemini CLI 0.89298 → 0.893 で、末尾行 Overall mean (100 tasks) の 0.923 / 0.894 / 0.893 と一致 (p.18, Table 5)。split × 最初のラベルの件数も本文と一致：ID は Knowledge 14・Abstraction 13・Spatiality 10・Perception 7・Transformation 6、OOD は Perception 21・Abstraction 12・Spatiality 6・Transformation 6・Knowledge 5 (p.16)。3 者とも全 5 インスタンスで 1.000 のファミリーは 32 件（再計算で一致）(p.16)。

- 本文が挙げる 3 者平均の最低は G-43 understand_scene_structure（Codex 0.215・Claude Code 0.003・Gemini CLI 0.770）、O-14 shape_scale_then_outline（0.779・0.008・0.576）、G-29 chart_extreme_with_data（0.586・0.566・0.320）(p.16)。再計算の 3 者平均の下位 3 件も G-43 / O-14 / G-29 で一致。
- Claude Code が極端に低いタスクに O-13（0.011）・O-14（0.008）・G-43（0.003）があり、O-5 は 0.606（Codex・Gemini は 1.000）。Codex が極端に低いのは G-218（0.200）、G-43（0.215）、O-32（0.324）(p.16, p.17, Table 5)。

### 制約・限界・失敗ケース

- **ベンチマークの性質**：VBVR-Pro-Bench は動画モデル向けに設計されているが、タスクはコードで生成・描画され、フラットな色・厳密な幾何・決定的評価器を持つ。プログラムによる解法が特に自然な設定。エージェントは場面を色マスク・連結成分・グリッドセルに分解し、フレームの描画元となった記号的記述を事実上復元してからピクセルを編集して答えを作れる (p.9, p.10)。
- **一般化の限界**：物体にテクスチャ・遮蔽・照明の変化があり、記号的な正解がなく、生成モデル抜きに最初のフレームの少数の領域の編集では答えを作れない実世界のシナリオには移らない可能性がある (p.10)。
- **比較の非対称性**：エージェントはツール・サンドボックス・最大 30 分の反復を使えるが、動画モデルは単一サンプルを出す。エージェントのコストはモデル間で 1 桁以上異なる (p.10)。動画モデルの値は再実行していない公開リーダーボード値 (p.4)。
- **解釈の限定**：結果は現時点の動画推論の状態を記述するもので、生成動画モデルが学習しうるものの原理的限界を確立しない (p.9)。「ネイティブな視覚推論は記号的・言語的操作に依存しない問題に向くかもしれない」というのは探索的解釈と断られている (p.9)。
- **ツール利用側の失敗**：OSS では配信失敗（ツール未使用・早期終了・タイムアウト）がスコアの主因 (p.6)。内容失敗の例として Claude Code が O-13 / O-14 でほぼ 0（0.011 / 0.008）、Codex が G-218 で 0.200 (p.16, p.17)。
- **転移テストの失敗**：G-161 では 15 本中 3 本が新フレームでクラッシュ（古い答えを描くものはなし）(p.19)。
- **トークン数の比較可能性**：トークナイザ・キャッシュが異なるため、エージェント間は参考値 (p.4, p.7)。
- **今後の課題（著者）**：評価器が決定的なため報酬に使え、コード生成ポリシーを GRPO（Shao et al., 2024）で学習するのが自然な次の一手（VBVR-Pro が動画モデルに適用した RL に対応）。最初のフレーム 1 枚から、WROP（Zhang et al., 2026）のような 3 次元の video-to-video 設定（Blender 描画クリップの物体恒常性・固体性を保つ継続）への拡張も。ただし WROP は主に人手の選好で判定されるため検証可能なスコアラーが要る。さらに、実世界の映像でも優位が続くか、コーディングエージェントと生成レンダラーを組み合わせたハイブリッドが両者の強みを併せ持てるかは未解決 (p.10)。

### 考察（著者の解釈）

- 人間では、心的回転・機械的推論・直観物理は視覚空間シミュレーションに帰される一方、規則推論や蓄積知識の適用は言語的思考の離散的・構成的な記述に近い、という対応を引き、コーディングエージェントのモード分布（空間操作は depictive、規則推論・知識は propositional）に同様の対応があるとする (p.9)。
- 言語バックボーンを持つコーディングエージェントが、人間が配列的なメンタルイメージを操作する様式に対応する機構的性質を持つかもしれない。ただし、推論自体がアナログ表象の変換に具現化されるという最強の depictive 主張までは立てない (p.9)。
- 言語が言語モデルの推論を支える（特に [[wiki/concepts/chain-of-thought|chain-of-thought]]）のと同様に、コードと視覚情報の組合せは、言語的負荷の少ない媒体として構造化された視覚表象を記号操作で辿り、視覚的に接地されたエージェントで同様の役割を果たしうる。したがって「ネイティブな視覚推論」は視覚情報のみを操作する系（動画モデル）の専有ではない (p.9)。
- 結論では、コードは保存された値に基づく抽象推論の媒体になるだけでなく、必要なら画像を記述的に辿ることでイメージ的な推論を支えうる、とまとめる (p.10)。

### 関連研究（付録 A）

- **動画モデルを視覚推論器として扱う研究**：Wiedemer et al. (2025) は Veo 3 の zero-shot「chain-of-frames」を知覚・操作・迷路で示した。Tong et al. (2026) は動画生成を汎用のマルチモーダル推論パラダイムとして位置づける。Wang et al. (2026b) は denoise 軌跡上で結論が形成される「chain-of-steps」を同定し、Newman et al. (2026) は解の確定が最初の数 denoise ステップ内で起こると示す。VR-Bench（Yang et al., 2025a）は迷路で空間推論を評価し、ファインチューン動画モデルが手続き的空間タスクで VLM を上回ると報告。V-ReasonBench・RULER-Bench・MME-CoF-Pro は広い次元を扱い、短期的な空間的整合性は有望だが長期の因果推論と抽象論理は不安定という慎重な結論。VBVR（Wang et al., 2026a）とその後継 VBVR-Pro は規模を拡大し、手続き的ジェネレータが最初のフレーム・プロンプト・答え動画の三つ組を生成、ファミリーごとにルールベース評価器で採点し、VBVR-Pro-Bench は 50 ファミリーを全学習から除外して域内性能と一般化を分ける。VBVR-Pro は同じ評価器を検証可能な報酬として GRPO（flow・diffusion 向けに適応）で動画モデルを事後学習し、その RL チェックポイントがベンチマーク上で最強の動画モデル (p.15)。
- **評価器の性質**：多くの動画生成ベンチマークは学習済み部品で採点する（VBench は特徴ベースの知覚指標、VideoScore は動画言語ジャッジ、LLM-as-a-judge は位置・冗長性バイアスが既知）。VBVR-Pro は古典的 CV と記号的正解で評価するため、同じ動画は常に同じスコアを受け、報酬信号にも使える。これが本比較を厳密にする (p.15)。
- **コード駆動の視覚推論**：Visual Programming・ViperGPT は言語モデルが視覚モジュール呼び出しを Python に合成。Visual Sketchpad は中間結果を描画画像として外在化。これらの出力はテキスト回答。PAL・Program of Thoughts・Code as Policies は計算をインタプリタへ委譲して信頼性を高める。評価パターンは SWE-bench / SWE-agent に倣う（インスタンスごとにサンドボックスコンテナ 1 つ・1 試行・検証器が判定）(p.15)。
- **コードで視覚コンテンツを作る近接研究（4 件）**：Kubrick（監督・プログラマ・レビュアのエージェントが Blender スクリプトを書き、7 つの text-to-video ベースラインを FVD・FID・CLIP 類似度・ユーザースタディで上回る）、VIGA（参照画像を render-and-inspect ループで実行可能な 3D シーンとして再構成、専用スキルライブラリと外部アセット生成器を使い、物理エンジンで 4D 動力学をシミュレート）、BVB（実室内動画を Blender のアニメーションシーンとして再構成、VLM ジャッジと潜在類似度で採点、最良構成でも元動画の時空間事実の約半分しか保持しない）、VideoCoCo（コーディングエージェントが書く Blender プログラムのシミュレーション草稿で生成動画エンジンを条件付けし、写実的に合成）(p.15)。
- **本研究との違い（3 点）**：①ターゲットが検証可能な推論ベンチマークで決定的評価器が正否を決める（分布指標・ユーザースタディ・VLM ジャッジでない）、②エージェントはオフザシェルフの CLI で、専用スキルライブラリ・アセット検索・画像動画生成モデルなしに、3D エンジンでなく標準の画像ライブラリでピクセルを直接書く、③動画モデル（ベンチマークで学習したものを含む）と同じリーダーボードで採点され、2 つの経路の直接比較ができる (p.15, p.16)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 総合スコア（最高） | 0.923 | Codex + gpt-6-astra・VBVR-Pro-Bench 500 件 | (p.5, Table 2) |
| 総合スコア | 0.894 / 0.893 | Claude Code + Fable 5.1 / Gemini CLI + Gemini 3.1 Pro | (p.5, Table 2) |
| 最良の動画モデル | 0.670 | VBVR-Pro-Wan2.2-I2V-A14B（域内ファミリーで評価器を報酬に RL 学習） | (p.5, Table 2) |
| Codex と最良動画モデルの差 | 0.253 | 0.923 − 0.670 | (p.4) |
| 最良 OSS エージェント | 0.572 | GLM-5（OpenCode・495 本納品・全体 5 位） | (p.5, Table 2) |
| 2 位の OSS | 0.557 | Kimi K2.5（498 本・7 位） | (p.5, Table 2) |
| RL 動画モデル以外の最強動画モデル | 0.562 | VBVR-Pro-Wan2.1-I2V-14B | (p.5, Table 2) |
| 商用動画モデル | 0.499 / 0.392 / 0.309 | Seedance 2.0 / Kling VIDEO 3.0 / Veo 3.1 | (p.5, Table 2) |
| カテゴリ別（Codex） | Abstraction 0.964・Perception 0.942・Spatiality 0.903・Transformation 0.908・Knowledge 0.872 | 5 カテゴリ | (p.6, Table 3) |
| カテゴリ別（動画モデル RL） | 0.741 / 0.488 / 0.771 / 0.840 / 0.699 | Abstraction / Perception / Spatiality / Transformation / Knowledge | (p.6, Table 3) |
| 配信数と順位相関 | ρ = 0.93 | OSS 23 モデル | (p.6) |
| ツール呼び出しとスコアの相関 | ρ = 0.88 | 動画を出した OSS エージェント | (p.6) |
| 平均ツール呼び出し | 3.2 / 9.2 / 25.3 | Codex / Claude Code / Gemini CLI | (p.16, Table 4) |
| 入力トークン（千） | 57 / 233 / 659 | 同上 | (p.16, Table 4) |
| 実行時間中央値 | 22 s / 105 s / 218 s | 同上 | (p.16, Table 4) |
| 最高呼び出し四分位のスコア | 0.843（Claude Code）・0.819（Gemini CLI） | ツール呼び出し数の四分位 | (p.7) |
| Qwen3-Coder-Next のタイムアウト | 93 件 | 1,800 s 制限・498 本納品 | (p.6) |
| depictive の割合 | Perception 67%・Transformation 45%・Abstraction 33%・Knowledge 27% | closed 1,385 プログラム | (p.7, p.8) |
| propositional の割合 | Abstraction 26%・Knowledge 28%・Transformation 6% | 同上 | (p.8) |
| エージェント別 depictive | Claude Code 61%・Codex 35% | closed | (p.8) |
| Claude Code の自己検証率 | 94.0% | 描画出力の確認 | (p.19) |
| Codex の自己検証率 | 13.8% | 同上 | (p.19) |
| 3 者満点ファミリー | 32 / 100 | 全 5 インスタンスで 1.000 | (p.16) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ・arXiv ID（p.11〜p.14）：書誌情報であり本論文の結果ではないため。
- Fig. 2 の散布図の各点の座標（p.7）と Fig. 3 の各セグメントの数値（p.8）、Fig. 5 のスタック棒の値（p.18）：グラフ内の値は本文・表に無い分は直読しても読み取り値が不確かで、本文が引用する値（67%・45%・33%・27%・26%・28%・6%・61%・35% など）のみ収録。
- Table 5 の全 100 行は上に完全転記済み（省略なし）。Fig. 6・7 のコードは本文が議論する要点（行番号・閾値・定数）に絞って記述し、全行は転記していない（コード片で結果ではないため）。
- 「327B」「312B」（check_coverage の未収録候補）：OCR が「Gemma 3 27B」「Gemma 3 12B」の空白を落として結合した誤認識で、実体の「Gemma 3 27B / 12B」は Table 2 と本文に収録済み (p.6)。
- Table 3 の最終行（最良動画モデル）は OCR サイドカーで値が欠落しており、PDF 原本のページ画像と pdftotext で補った（0.741 / 0.488 / 0.771 / 0.840 / 0.699 / 0.670）(p.6)。
- Table 2 の「Rank」列は 37 位まで全て転記済み。未収録の動画モデル 3 件（14 モデル中の下位 3 件）は論文自身が本文に載せていないため、記載できない（p.4）。

## What it changes in the wiki

- 「動画生成による視覚推論（chain-of-frames、VBVR / VBVR-Pro）」の既存ページがあれば、その評価の対照軸として「同一評価器でのコード合成経路」を追記する候補。動画モデルの最高が 0.670（RL 学習済み）に対し、クローズド 3 エージェントが 0.893〜0.923、最強 OSS が 0.572 (p.5, Table 2)。
- OSS モデルの tool-use / コーディングエージェント適性の実測データとして、GLM-5（0.572）・Kimi K2.5（0.557）・MiniMax M2.5（0.451）・DeepSeek V3.2（0.378）・Qwen3-Coder-Next（0.264）の比較値と、配信失敗の 3 パターン（ツール未使用・早期終了・タイムアウト）を記録する候補 (p.5, Table 2; p.6)。Curator の重点の中華系モデルでは GLM-5 が OSS 首位で、Qwen3-Coder-Next は 1,800 s タイムアウト 93 件が特徴 (p.6)。なお評価されたのは GLM-5・Kimi K2.5・DeepSeek V3.2・MiniMax M2.5 で、Qwen3.8・GLM-5.3・DeepSeek-V4.1 は対象外（論文の評価時点の古い世代。推測：論文のモデル選択は Bedrock で提供されていた範囲に依存）。
- エージェント評価の方法論（1 インスタンス 1 コンテナ・1 試行・決定的検証器・ログの監査）、および「同じスコアでも一般性の異なるプログラム」を識別する再実行による振る舞い分類は、評価設計の知見として concepts 化の候補 (p.7, p.8)。
- 学習手法の観点では、決定的評価器を報酬に使う RL（VBVR-Pro が動画モデルに GRPO を適用）が域内で最強の動画モデルを作った一方、そのモデルでもオフザシェルフのコーディングエージェントに届かない、という対比が得られる (p.2, p.4)。次の一手として著者はコード生成ポリシーの GRPO 学習を挙げる (p.10)。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- [[wiki/catalog/claude-code-skills-catalog]]

> Full text: [[raw/papers/Solve_Vision_with_Code_Coding_Agents_Are_Stronger_Visual_Reasoners_Than_Video_Models]]
