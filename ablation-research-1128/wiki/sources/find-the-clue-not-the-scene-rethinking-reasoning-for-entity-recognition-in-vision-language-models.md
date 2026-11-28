---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Find_the_Clue_Not_the_Scene_Rethinking_Reasoning_for_Entity_Recognition_in_Vision_Language_Models.pdf
sidecar: raw/papers/Find_the_Clue_Not_the_Scene_Rethinking_Reasoning_for_Entity_Recognition_in_Vision_Language_Models.md
tags: [paper, vlm, reinforcement-learning, grpo, entity-recognition, reasoning, qwen]
confidence: high
---

# Find the Clue, Not the Scene: Rethinking Reasoning for Entity Recognition in Vision-Language Models

## Citation

- **タイトル**: Find the Clue, Not the Scene: Rethinking Reasoning for Entity Recognition in Vision-Language Models
- **著者**: Kyungmin Min（IPAI, Seoul National University）, Soyeon Kim（LG AI Research）, Junseok Kim（IPAI, Seoul National University）, Kyomin Jung（IPAI / Dept. of ECE, Seoul National University。責任著者）(p.1)。Kyungmin Min の仕事の一部は LG AI Research でのインターン中に実施(p.1)
- **発表**: 2026-11（arXiv ID 2611.34681 より推測。venue は本文に記載なし）
- **arXiv**: 2611.34681
- **URL**: https://arxiv.org/abs/2611.34681
- **OCR 方式と直読補正**: OCR はレイアウトモード（GLM-OCR + PP-DocLayoutV3）。直読ページ p.3, p.4, p.7, p.13 は PDF 原本の画像と pdftotext で照合した。本文・表の数値は OCR と一致し、補正は不要だった。図ページ（Figure 2 は p.3、Figure 4 は p.4、Figure 6 は p.7、Figure 8・9 は p.13、Figure 12〜14 は p.17〜18）は図中の数値が OCR に無かったため原本から読み取って補った。

## Summary

思考型（thinking）VLM が知識ベース VQA で間違える原因を二段階（画像中の実体の認識 → その実体に関する知識の想起）に分けて分析した論文。ViQuAE 上で 4 モデルの誤答の 76.3% は実体の誤認識で、そのうち 84.9% は質問に実体名を与えると正解に転じる(p.1, p.3, Figure 2)。認識を左右するのは画像の一般的な描写ではなく「実体想起の手がかり（entity-recall clue）」で、思考に手がかりを注入すると正答率が +13.3 点（一般描写は +2.1 点）上がる(p.2, p.4, Figure 4)。この知見から、手がかりを述べた思考トークンにだけ局所的な advantage を足す GRPO 拡張 ClueRL を提案する(p.4–5)。Qwen3.5-4B / 9B で、実体認識 3 ベンチマークの平均が base 比 +1.9 / +2.1 点、知識ベース VQA が +2.0 / +1.6 点、MMStar の ScienceQA 問題と MMMU 問題が Qwen3.5-4B で +4.4 / +4.0 点(p.1, p.2, Table 1, Table 3, Table 4)。学習に使うのは実体認識の質問だけである。

## Key claims

### 何が新しいか（核心）

- **分析面の主張 1（認識がボトルネック）**: 知識ベース VQA の誤りの大半は知識不足ではなく実体の誤認識である。4 モデル平均で誤答の 76.3% が Recognition Failure で、その 84.9% は実体名を質問に含めると解決する(p.2, p.3, Figure 2)。
- **分析面の主張 2（効くのは手がかり）**: 思考に「実体を想起させる際立った視覚的詳細（例: ペテロを想起させる鍵）」を入れると認識精度が大きく上がり、画像の一般描写を足してもほとんど上がらない(p.1, p.4, Figure 4)。
- **手法面の主張（ClueRL）**: GRPO の結果 advantage に加え、LLM judge が思考中の「手がかり記述スパン」を特定し、そのスパンのトークンだけに別途正規化した clue advantage を加算する(p.4–5, Eq. 3)。新しい実体知識を注入するのではなく「どう考えるか」を変え、モデルが既に持つ知識を使えるようにする点が核心である(p.1)。
- **既存手法との差分**: 結果のみを報酬とする GRPO 系（Vision-R1, VLM-R1 など）や、画像の記述・教師モデルの視覚文の網羅度を報酬にする Perception 系（Perception-R1 など）は主に数学推論を対象とし、応答全体の視覚内容に報酬を与える。ClueRL は手がかりだけを報酬にし、その記述トークンだけにクレジットを割り当てる(p.3)。
- **転移**: 学習は実体認識の質問のみだが、手がかりを探す思考が知識ベース VQA と一般マルチモーダル推論（MMStar）へ転移すると主張している(p.1, p.2)。

### 手法

#### 問題設定（Section 4.1）

- 画像 I と、その画像に写る実体についての質問 q が与えられ、方策 π_θ が応答 o を生成する。o は思考と回答の連結 o = [o^think; o^ans] で、o^think は `<think>` と `</think>` の間、o^ans は `</think>` 以降である。正誤は o^ans のみで判定し、手がかりは o^think のみから探す(p.5)。

#### 実体想起クルーの構築（Section 3.2, Figure 3）

4 段階で各画像の手がかりを作る(p.4, p.3)。

1. GPT-6.1 Sol が画像・質問・正解から候補手がかりを提案する(p.4)。
2. 幻覚チェック: GPT-6 Luna が、画像に見えない候補を除く(p.4)。
3. 漏洩チェック: 答えそのものを明かす候補（視覚的手がかりではなくショートカットになるもの）を除く(p.4)。
4. 決定性チェック: GPT-6 Luna が画像なしで手がかりだけを与えられ、正しい実体を想起できた候補だけを残す(p.4)。

候補生成プロンプト(Figure 14a, p.18)は、答えを知っている人がその手がかりだけで答えを思い出せる「視覚的な cue」を列挙させ、同種の多数の実体に当てはまる一般描写は除外する。文字は書かれた通りに写し、画像内に文字として現れない限り答えの名前を cue に書かない。各 cue に「what（15 語以内）」と画像比の bounding box を付ける。幻覚チェック（Figure 14b）は、候補ごとの拡大クロップと全体画像を見て yes / no / unsure で判定する。決定性チェック（Figure 14c）は画像なしで質問と詳細だけから最も可能性の高い実体名を答えさせ（分からなければ unknown）。Figure 14d は実体回答 judge（Gold / Other / None）である。漏洩チェック用のプロンプトは Figure 14 に掲載されていない(p.18)。

#### 報酬（Section 4.2）

- **結果報酬**: LLM judge が o_i^ans を目標実体と比べ、正解なら r_i = 1、そうでなければ 0(p.5)。
- **手がかり報酬**: 学習質問の手がかり集合を C とする。judge が o_i^think について C の各手がかりを述べているかを判定し、述べていれば最初に述べたスパンを抽出する。少なくとも 1 つの手がかりを正しく述べていれば c_i = 1 とし、手がかりスパン S_i を抽出スパンのトークン集合とする。そうでなければ c_i = 0、S_i = ∅。C = ∅ の質問ではすべてのロールアウトで c_i = 0(p.5)。

#### 局所的 clue advantage（Section 4.3）

- 結果 advantage: Â_i = (r_i − mean({r_j})) / std({r_j})（グループ内正規化。G 個のロールアウト）(p.5, Eq. 1)。
- clue advantage: Â_i^c = (c_i − mean({c_j})) / std({c_j})（同様に別々に正規化）(p.5, Eq. 2)。
- トークン t の advantage(p.5, Eq. 3):
  - t が S_i に属する場合: A_{i,t} = Â_i + λ · (L̄ / |S_i|) · Â_i^c
  - それ以外: A_{i,t} = Â_i
  - λ は clue advantage の重み、L̄ はバッチ内の平均ロールアウト長。手がかりスパンは思考トークンのごく一部なので、係数 L̄/|S_i| でスパンへの学習信号を増幅する(p.5)。
- 最適化は GRPO 目的関数に A_{i,t} を使う(p.5, Eq. 4)。トークンごとに min(ρ_{i,t} A_{i,t}, clip(ρ_{i,t}, 1−ε, 1+ε) A_{i,t}) − β D_KL[π_θ ‖ π_ref] を、バッチ B の全トークン数 Σ|o_i| で正規化して平均する。ρ_{i,t} は重要度比 π_θ(o_{i,t}|I,q,o_{i,<t}) / π_θold(同)、ε はクリッピング幅、β は基底モデル π_ref への KL 正則化の重み(p.5)。
- 図の構造(Figure 5, p.5): 各ロールアウトに結果報酬 r_i と手がかり報酬 c_i、および手がかりスパン S_i（橙）を与える。2 つの報酬は別々にグループ内正規化し、clue advantage は S_i のトークンにのみ加わる（o_G は S が空）。ロールアウト o_2 は手がかりスパンでは正の advantage を受け、残り（誤答を含む）は負の結果 advantage のままとなる。

### 実験設定

#### 分析（Section 3）の設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 分析対象モデル | Qwen3.5-9B / Gemma-4-12B / Qwen3.8-27B / Muse Glimmer 30B（いずれも thinking モード） | p.3, p.12 |
| Section 3.1 のベンチマーク | ViQuAE（テスト 1,257 問） | p.3 |
| Recognition Failure の判定 | LLM judge（GPT-6 Luna）が誤答とその思考を読み、画像中の実体を別の実体と誤認識したかを判定 | p.3 |
| Section 3.2 のデータ | 実体識別質問。ViQuAE の画像（train/validation、1,610 問）と PopVQA の画像（2,446 問） | p.4 |
| 注入実験の対象 | partially solved 質問（8 サンプル中 1〜7 回正答）。各質問から誤った実体で終わる思考を 1 本選ぶ | p.4 |
| 注入位置 | 最初の誤り候補実体の直前または直後。注入なし（ベースライン）・手がかり・一般描写の 3 条件 | p.4 |
| 再開 | 各注入点から思考を 8 回再開し、LLM judge が最終回答の正誤を判定 | p.4 |
| 統計 | 95% ブートストラップ信頼区間（質問単位） | p.4 |

#### 学習（Section 5.1・付録 A・H）

| 項目 | 値 | 出典 |
|---|---|---|
| 学習モデル | Qwen3.5-4B、Qwen3.5-9B（thinking モデル） | p.5 |
| 学習データ | 実体識別質問（ViQuAE train/validation と PopVQA の画像）。テストセットに実体が出る画像は除外 | p.5, p.6 |
| ロールアウト数 G | 8 / 質問 | p.6, Table 6 |
| 報酬 judge | GPT-6 Luna（結果報酬・手がかり報酬の両方） | p.6 |
| 学習方式 | 言語モデルに LoRA（rank 16, α = 32）。vision encoder は凍結。2 エポック | p.6, Table 6 |
| LoRA 対象 | attention と MLP の projection | Table 6(p.14) |
| 学習率 | 5×10⁻⁵（定数）。weight decay 0 | Table 6(p.14) |
| 1 ステップの質問数 | 27（= 27 問 × 8 ロールアウト） | p.14, Table 6 |
| サンプリング | [[wiki/concepts/temperature|temperature]] 0.6, top-p 0.95 | Table 6(p.14) |
| クリッピング幅 ε / KL 重み β | 0.2 / 0.01 | Table 6(p.14) |
| λ（clue advantage の重み） | Qwen3.5-4B で 0.7、Qwen3.5-9B で 0.4（held-out 検証セットで最良のもの） | p.6, 付録 C(p.13) |
| 計算資源 | 主として [[wiki/entities/nvidia|NVIDIA]] A100 × 4（所要時間は記載なし） | p.14 |
| 推論エンジン | [[wiki/concepts/vllm|vLLM]]（生成すべてに使用） | p.12 |
| 思考予算 | 思考を 4,096 トークンに制限。超過時は打ち切り end-of-thinking タグを追加して回答させ、回答部分のみを判定 | p.12 |
| 推論の温度 | Qwen 系: temperature 0.6, top-p 0.95。Gemma-4-12B / Muse Glimmer 30B: 推奨値（temperature 1.0, top-p 0.95, top-k 64） | p.12 |
| 推論レベル | Qwen3.8-27B と Muse Glimmer 30B は reasoning level を medium に設定。チャットテンプレートは既定、system prompt なし | p.12 |

Table 6 の共通ハイパーパラメータは GRPO / Perception-R1 / ClueRL で同一である(p.14, Table 6)。

#### 評価ベンチマーク（Section 5.1・付録 G）

| タスク | ベンチマーク | 問題数 | 出典 |
|---|---|---|---|
| 実体認識（1-hop） | WorldVQA（英語のみ） | 1,874 | p.14 |
| 実体認識（1-hop） | SimpleVQA の atomic 問題（英語のみ） | 1,007 | p.14 |
| 実体認識（1-hop） | ViQuAE の識別質問（各テスト質問の画像に作成。付録 E） | 1,257 | p.14, p.13 |
| 知識ベース VQA（2-hop） | ViQuAE（公式テスト split） | 1,257 | p.14 |
| 知識ベース VQA（2-hop） | SimpleVQA（原問題） | 1,007 | p.14 |
| 知識ベース VQA（2-hop） | VisualSimpleQA | 500 | p.14 |
| 一般マルチモーダル | MMStar（6 つの元ベンチマークからの多肢選択） | 1,500 | p.14 |

- 指標は Avg@8（質問あたり 8 応答の平均正解率）と、8 回の実行にわたる標準偏差(p.6)。
- 正誤判定は GPT-6 Luna。Figure 11（a）のプロンプトを WorldVQA・SimpleVQA・ViQuAE 識別質問に、（b）を ViQuAE の 2-hop 質問と VisualSimpleQA に使う。MMStar は VLMEvalKit を使う(p.14)。
- 手がかり言及率は Figure 12 の judge プロンプトの出力のうち "hints" フィールドのみを使って測る(p.14)。
- ViQuAE の識別質問(付録 E, p.13): ViQuAE は各画像に Wikidata の実体ラベルを付けているが、実体自体への質問が無い。そこで実体タイプに応じた識別質問（例: 場所・建物なら「What is the name of the place or building in this image?」）を同じ画像に追加し、ラベルの実体を答えとした。タイプは GPT-6 Luna が実体名と ViQuAE の質問から判定する。これでテスト 1,257 組（1-hop と 2-hop の質問が同じ画像に対応）となる。

#### 比較対象（Baselines）

1. **Base**: 追加学習なしの基底モデル(p.6)。
2. **SFT**: 学習質問に対するモデル自身の正解応答（思考トレースを含む）で微調整(p.6)。
3. **GRPO**: 結果報酬のみ。ClueRL から clue advantage を除いたものと等価(p.6)。
4. **Perception-R1**: 視覚知覚報酬を加える。報酬は、応答が参照視覚文をカバーした割合で、参照は教師モデルの CoT 応答から抽出する。この項を重み 0.7 で結果報酬に加え、n-gram 反復ペナルティも適用する。元論文の報酬設計とハイパーパラメータに従い、本論文の実体認識データで学習し、教師モデルには GPT-6.1 Sol を使う(p.6)。

### 主結果

#### 分析結果（Section 3）

**Figure 2: 実体認識がボトルネック（ViQuAE, %）**(p.3, Figure 2。pdftotext と原本画像で照合済み)

(a) 誤答の理由（Recognition Failure と Recognition Success の割合）

| モデル | Recognition Failure | Recognition Success |
|---|---|---|
| Qwen3.5-9B | 76.2 | 23.8 |
| Gemma-4-12B | 78.9 | 21.1 |
| Qwen3.8-27B | 82.5 | 17.5 |
| Muse Glimmer 30B | 67.6 | 32.4 |
| Average | 76.3 | 23.7 |

(b) Recognition Failure のうち、画像を実体名に置き換えると正解になる割合

| モデル | Incorrect → Correct | Still Incorrect |
|---|---|---|
| Qwen3.5-9B | 83.1 | 16.9 |
| Gemma-4-12B | 76.9 | 23.1 |
| Qwen3.8-27B | 85.5 | 14.5 |
| Muse Glimmer 30B | 94.0 | 6.0 |
| Average | 84.9 | 15.1 |

（平均は 4 モデルの単純平均: 76.3 / 84.875 を再計算で確認。）

**Figure 4: 実体想起の手がかり注入による「正しい実体を答える率」の増分（注入なし比、pts）**(p.4, Figure 4。ページ画像で棒のラベルを読み取った。誤差棒は 95% ブートストラップ CI だが具体値は図中で読み取れない)

| モデル | (a) 直前: Entity-recall clue | (a) 直前: General description | (b) 直後: Entity-recall clue | (b) 直後: General description |
|---|---|---|---|---|
| Qwen3.5-9B | +11.1 | +2.1 | +5.4 | −0.8 |
| Gemma-4-12B | +9.3 | +2.8 | +7.3 | +0.9 |
| Qwen3.8-27B | +20.0 | +0.6 | +6.7 | −2.9 |
| Muse Glimmer 30B | +10.8 | +4.1 | +12.9 | +2.2 |
| All (pooled) | +13.3 | +2.1 | +7.2 | −0.7 |

- All（プール）は 4 モデルの質問をまとめた値で、単純平均ではない（4 モデル単純平均は 12.8 / 2.4 / 8.1 / −0.15 で、プール値とは一致しない）(p.4, Figure 4)。
- 手がかりの効果は両方の注入位置・すべてのモデルで正である(p.4)。一般描写は直後注入で Qwen3.5-9B（−0.8）と Qwen3.8-27B（−2.9）で負、全体で −0.7(p.4, Figure 4)。

#### 実体認識（1-hop）

**Table 1: 実体認識タスクのテスト精度（Avg@8, %）**(p.6, Table 1。OCR の表を転記し、Overall は 3 ベンチマークの単純平均で再計算して一致を確認)

| Method | WorldVQA | SimpleVQA | ViQuAE | Overall |
|---|---|---|---|---|
| **Qwen3.5-4B** | | | | |
| Base | 17.5±0.5 | 43.6±0.6 | 36.6±0.3 | 32.6 |
| SFT | 17.7±0.7 | 44.0±0.9 | 38.4±0.7 | 33.4 |
| GRPO | 18.3±0.8 | 43.9±0.3 | 39.3±0.6 | 33.8 |
| Perception-R1 | 18.1±0.4 | 45.0±0.7 | 38.7±0.8 | 33.9 |
| ClueRL (ours) | 19.0±0.6 | 45.1±0.6 | 39.5±0.6 | 34.5 |
| **Qwen3.5-9B** | | | | |
| Base | 20.5±0.5 | 44.6±0.3 | 41.6±0.6 | 35.6 |
| SFT | 21.0±0.4 | 44.8±0.7 | 43.2±0.5 | 36.3 |
| GRPO | 21.1±0.6 | 45.0±0.7 | 44.4±0.8 | 36.8 |
| Perception-R1 | 21.0±0.8 | 44.9±0.4 | 43.7±0.6 | 36.5 |
| ClueRL (ours) | 22.3±0.8 | 45.4±0.7 | 45.4±0.7 | 37.7 |

- ClueRL の Overall の base 比は Qwen3.5-4B で 34.5 − 32.6 = +1.9、Qwen3.5-9B で 37.7 − 35.6 = +2.1(p.6)。GRPO 比では 4B で +0.7、9B で +0.9（再計算）。
- 論文は、ClueRL が GRPO と Perception-R1 を全ベンチマークで上回ると述べる(p.6, Table 1 キャプション)。評価対象の実体は学習から除外されているので、この改善は新規知識の獲得では説明できない(p.6)。ClueRL は GRPO と clue advantage だけが違うため、GRPO に対する優位は手がかりを報酬にすることの効果を示すと論じる(p.6)。Perception-R1 は GRPO と同程度で ClueRL に及ばない(p.7)。

#### 思考の変化（Section 5.3）

**Table 2: テスト時の実体想起の手がかり（WorldVQA, %）**(p.6, Table 2。小さい数字は Base からの変化。OCR の表を転記し、差分を再計算して一致を確認)

| Method | Clue mention rate | Accuracy: Clue in image | Accuracy: No clue in image |
|---|---|---|---|
| **Qwen3.5-4B** | | | |
| Base | 59.0 | 25.9 | 13.9 |
| GRPO | 56.7 (−2.3) | 27.1 (+1.2) | 14.4 (+0.5) |
| Perception-R1 | 60.3 (+1.3) | 26.5 (+0.6) | 14.4 (+0.5) |
| ClueRL (ours) | 63.2 (+4.2) | 28.2 (+2.3) | 14.9 (+1.0) |
| **Qwen3.5-9B** | | | |
| Base | 62.2 | 30.3 | 16.3 |
| GRPO | 63.1 (+0.9) | 30.4 (+0.1) | 17.0 (+0.7) |
| Perception-R1 | 64.1 (+1.9) | 30.5 (+0.2) | 16.9 (+0.6) |
| ClueRL (ours) | 66.7 (+4.5) | 32.6 (+2.3) | 17.8 (+1.5) |

- 手がかり言及率は「画像に手がかりがある質問」での思考が手がかりに言及する割合。精度は手がかりのある画像とない画像で別々に報告する(p.6, Table 2 キャプション)。
- WorldVQA テスト画像に対して Section 3.2 のパイプラインで手がかりを付与すると、少なくとも 1 つの手がかりが付く質問は 30.4%(p.7)。
- ClueRL は両モデルで言及率の上昇が最大。GRPO は Qwen3.5-4B で言及率が下がる(p.7, Table 2)。これは結果のみの報酬では手がかりに言及するようにならないことを示すと論じる(p.7)。
- 手がかりありの画像での base 比の伸びは両モデルとも +2.3 で、なしの画像（+1.0 と +1.5）より大きい(p.7)。
- Perception-R1 は GRPO より言及率が高い（+3.6 と +1.0 点。Table 2 から 60.3 − 56.7、64.1 − 63.1 と一致）のに、手がかりありの画像での精度は GRPO より低いか同程度（−0.6 と +0.1 点）である(p.7)。言及率の上昇だけでは認識改善は保証されない。論文の仮説は、Perception-R1 は一般描写を含むすべての参照視覚文を等しく報酬にするため、手がかりベースの思考へのクレジットが希釈され、手がかりに言及しても決定に使わなくなる、というものである(p.7)。

#### 知識ベース VQA（2-hop）

**Table 3: 知識ベース VQA タスクのテスト精度（Avg@8, %）**(p.7, Table 3。OCR の表を直読で原本と照合済み)

| Method | ViQuAE | SimpleVQA | VisualSimpleQA | Overall |
|---|---|---|---|---|
| **Qwen3.5-4B** | | | | |
| Base | 44.6±0.8 | 41.3±0.3 | 45.2±0.7 | 43.7 |
| SFT | 45.1±0.8 | 41.5±0.1 | 45.8±0.8 | 44.1 |
| GRPO | 46.9±0.9 | 41.8±0.3 | 46.8±1.0 | 45.1 |
| Perception-R1 | 47.6±0.6 | 42.2±0.6 | 46.6±1.2 | 45.5 |
| ClueRL (ours) | 47.9±0.5 | 42.4±0.7 | 46.9±0.9 | 45.7 |
| **Qwen3.5-9B** | | | | |
| Base | 55.9±1.1 | 43.8±0.5 | 51.2±0.8 | 50.3 |
| SFT | 56.3±1.0 | 43.9±0.9 | 52.0±0.8 | 50.8 |
| GRPO | 57.6±0.6 | 43.7±0.7 | 51.9±1.2 | 51.0 |
| Perception-R1 | 57.4±0.5 | 43.9±0.8 | 52.2±0.7 | 51.2 |
| ClueRL (ours) | 58.3±0.9 | 44.8±0.8 | 52.6±1.1 | 51.9 |

- Overall の差: 4B で 45.7 − 43.7 = +2.0、9B で 51.9 − 50.3 = +1.6(p.7)。ClueRL は 3 ベンチマークすべてで最高値。
- 注: Overall 列は表記の丸め（例: 4B GRPO の単純平均は 45.17 → 表は 45.1、9B SFT は 50.73 → 50.8）により、単純平均の四捨五入と 0.1 ずれる行がある（再計算）。値は論文の表記どおり転記した。

**Figure 6: 知識ベース VQA の改善は認識の改善に追従する**(p.7, Figure 6。ページ画像を拡大して棒のラベルを読み取り)

base モデルが 8 回中何回、その実体を正しく認識したかで画像を二群に分ける。低認識群は 0〜3 回、高認識群は 4〜8 回(p.7–8)。対象は ViQuAE と SimpleVQA の 2,264 画像で、各画像に同じ実体についての実体認識質問と知識ベース質問が対になっている(p.7)。数値は base 比の改善（pts）。

| モデル | 群（n） | 評価 | GRPO | Perception-R1 | ClueRL |
|---|---|---|---|---|---|
| Qwen3.5-4B | 低認識（n = 1,348） | Recognition (1-hop) | +2.6 | +2.3 | +3.1 |
| Qwen3.5-4B | 低認識（n = 1,348） | Knowledge-based VQA (2-hop) | +1.7 | +2.5 | +2.9 |
| Qwen3.5-4B | 高認識（n = 916） | Recognition (1-hop) | +0.3 | +1.1 | +1.3 |
| Qwen3.5-4B | 高認識（n = 916） | Knowledge-based VQA (2-hop) | +1.2 | +1.5 | +1.5 |
| Qwen3.5-9B | 低認識（n = 1,274） | Recognition (1-hop) | +2.6 | +2.4 | +3.2 |
| Qwen3.5-9B | 低認識（n = 1,274） | Knowledge-based VQA (2-hop) | +1.5 | +1.4 | +2.4 |
| Qwen3.5-9B | 高認識（n = 990） | Recognition (1-hop) | +0.6 | 0.0 | +1.6 |
| Qwen3.5-9B | 高認識（n = 990） | Knowledge-based VQA (2-hop) | +0.2 | +0.2 | +1.1 |

- 群のサイズは 1,348 + 916 = 2,264、1,274 + 990 = 2,264 で一致（再計算）。
- 両群で ClueRL の認識改善が最大で、知識ベース精度も連動して上がる(p.8)。Qwen3.5-9B の高認識群では GRPO と Perception-R1 の知識ベース精度の改善は +0.2 点にとどまり、ClueRL は +1.1 点(p.8)。
- Qwen3.5-9B で 8 サンプルすべてで実体を認識できる画像の数は、base の 693 から ClueRL で 794（2,264 枚中）に増え、GRPO（750）と Perception-R1（756）を上回る(p.8)。これは、手がかりを述べることで認識が安定し、知識ベース VQA が改善する、という論文の仮説を支持する(p.8)。

#### 一般マルチモーダル（MMStar）

**Table 4: MMStar の一般能力（Avg@8, %）。質問の元ベンチマーク別**(p.8, Table 4。Δ は ClueRL の Base からの変化。OCR の表を転記し、Avg. と Δ を再計算して一致を確認)

| Method | AI2D | MMBench | MMMU | MathVista | SEEDBench | ScienceQA | Avg. |
|---|---|---|---|---|---|---|---|
| **Qwen3.5-4B** | | | | | | | |
| Base | 64.8 | 85.7 | 68.4 | 86.2 | 56.9 | 79.3 | 73.5 |
| GRPO | 63.7 | 85.9 | 68.2 | 86.4 | 57.2 | 77.4 | 73.1 |
| ClueRL | 64.3 | 85.7 | 72.4 | 87.3 | 56.7 | 83.7 | 75.0 |
| Δ vs. Base | −0.5 | ±0.0 | +4.0 | +1.1 | −0.2 | +4.4 | +1.5 |
| **Qwen3.5-9B** | | | | | | | |
| Base | 69.1 | 88.1 | 72.4 | 88.5 | 59.7 | 84.6 | 77.1 |
| GRPO | 70.0 | 88.2 | 71.5 | 88.2 | 58.1 | 86.4 | 77.1 |
| ClueRL | 71.4 | 88.3 | 73.1 | 88.2 | 58.3 | 88.8 | 78.0 |
| Δ vs. Base | +2.3 | +0.2 | +0.7 | −0.3 | −1.4 | +4.2 | +0.9 |

- ClueRL は両モデルで Avg. が最高で、実体認識の学習が一般能力を損なっていないと論じる(p.8)。
- 伸びが大きいのは ScienceQA 由来と MMMU 由来の質問。Qwen3.5-4B で base 比 +4.4 と +4.0 点(p.8)。Qwen3.5-9B でも ScienceQA は +4.2 点だが、MMMU は +0.7 点にとどまる(p.8, Table 4)。
- 下がる項目もある: 4B の AI2D（−0.5）・SEEDBench（−0.2）、9B の MathVista（−0.3）・SEEDBench（−1.4）(p.8, Table 4)。GRPO は 4B で ScienceQA が 77.4（base 79.3 から −1.9）、Avg. 73.1（−0.4）で、9B の Avg. は 77.1 で base と同じ（再計算）。
- これらの問題は科学図表を含み、答えが「2 つの物体の相対サイズ」「部品に付いたラベル」「部品のつながり方」のような細かな視覚的詳細に依存する、という説明が付されている(p.8)。

**事例(Figure 7, p.8)**: (a) ScienceQA の物理問題（2 組の磁石の間の磁力、Qwen3.5-9B）。base は 2 組の磁石を同一と解釈して力が等しいと結論するが、ClueRL は Pair 2 の磁石が大きいことに気づいて正答する。(b) MMMU のデータ構造問題（Qwen3.5-4B）。GRPO は V1 の隣接リストの最初の要素だけを読んで唯一の隣接頂点とみなすが、ClueRL はリストの最後まで読み V3 と V2 も見つけ、正しい走査順を得る。選択肢は短縮され、要の記述が強調されている。これらは、実体認識で身についた「決定的な視覚的詳細を探す」傾向が転移したことを示すと解釈されている(p.8)。

### Ablation・分析

#### Table 5: clue advantage の局所化の ablation（Qwen3.5-4B, λ = 0.7, %）

（付録 B, p.12 の Table 5。OCR の表を転記）

| 変種 | Separate norm. | Clue span | Span scaling | Clue mention | Val. acc. |
|---|---|---|---|---|---|
| GRPO | - | - | - | 56.6 | 44.4 |
| (a) Scalar clue reward | | | | 55.8 | 42.4 |
| (b) Without localization | ✓ | | ✓ | 57.7 | 43.1 |
| (c) Without span scaling | ✓ | ✓ | | 57.7 | 44.4 |
| ClueRL | ✓ | ✓ | ✓ | 67.1 | 47.9 |

- Clue mention は、2 エポック目の「手がかりのある学習質問」での学習ロールアウトの思考が手がかりを述べる割合。Val. acc. は学習セットから取り分けた検証セット（質問の 8%）での最終モデルの正解率で、質問あたり 4 サンプルの平均(p.12, Table 5 キャプション)。
- 変種の定義(付録 B, p.12–13):
  - (a) Scalar clue reward: 3 要素（別正規化・局所化・スパン拡大）をすべて除く。r̃_i = r_i + λ c_i を作り、その和を正規化して全トークンに同じ advantage を与える（Eq. 7）。
  - (b) Without localization: 別正規化は残し、clue advantage を手がかりを述べたロールアウトの全 |o_i| トークンに広げる: A_{i,t} = Â_i + λ (L̄/|o_i|) c_i Â_i^c（Eq. 8）。ロールアウト全体で足し上げた clue advantage は ClueRL と同じ λ L̄ Â_i^c になり、置き場所だけが違う(p.13)。
  - (c) Without span scaling: 別正規化と局所化は残し、係数 L̄/|S_i| を外す: A_{i,t} = Â_i + λ Â_i^c（t ∈ S_i）（Eq. 9）。手がかりスパンの各トークンが受ける clue advantage は ClueRL の |S_i|/L̄ 倍になる(p.13)。
- 結果: 3 変種は手がかり言及率が GRPO に近く（55.8〜57.7% 対 GRPO の 56.6%）、検証精度も GRPO に近い（42.4〜44.4% 対 44.4%）。ClueRL だけが言及率を 67.1% に、検証精度を 47.9% に上げる。局所化とスパン拡大の両方が、手がかり報酬が効くために必要だと結論している(p.13)。

#### Figure 8: λ の ablation（検証精度, %）

（付録 C, p.13, Figure 8。棒のラベルをページ画像から読み取った。λ = 0 は GRPO。λ ∈ {0.4, 0.7, 1} を試した）

| λ | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| 0（GRPO） | 44.4 | 45.5 |
| 0.4 | 46.2 | 47.9 |
| 0.7 | 47.9 | 47.2 |
| 1 | 42.4 | 44.4 |

- 最良は Qwen3.5-4B が λ = 0.7、Qwen3.5-9B が λ = 0.4(p.13)。λ = 1 は 4B で 42.4 と GRPO（44.4）を下回り、9B でも 44.4 と GRPO（45.5）を下回る(p.13, Figure 8)。学習前の精度は破線で示されるが、値は図から読み取れない。

#### Figure 9: 手がかり言及率の推移（付録 D）

- GRPO・Perception-R1・ClueRL は学習開始時の言及率が近く、学習が進むと ClueRL が 2 つのベースラインより高い言及率を保つ(p.13, Figure 9)。
- 2 エポック目の学習ロールアウトの平均言及率: ClueRL は Qwen3.5-4B で 67.1%、Qwen3.5-9B で 61.4%。GRPO は 56.6% と 55.4%(p.13)。ClueRL は両モデルで検証精度も最高(p.13)。
- 検証精度（Figure 9 下段、棒ラベルをページ画像から読み取り）: Qwen3.5-4B は GRPO 44.4 / Perception-R1 46.5 / ClueRL 47.9。Qwen3.5-9B は GRPO 45.5 / Perception-R1 45.5 / ClueRL 47.9(p.13, Figure 9)。
- 全手法が同じバッチを同じ順序で 2 エポックにわたり見るため、曲線のパターンが共通する(p.13, Figure 9 キャプション)。移動平均は 15 ステップ(p.13)。
- テスト画像（学習に出ない実体）への持ち越し: WorldVQA での base の言及率を、ClueRL は Qwen3.5-4B で 59.0% から 63.2%、Qwen3.5-9B で 62.2% から 66.7% に上げ、全手法で最大の上げ幅(p.13, Table 2)。ClueRL は学習画像の手がかりを暗記するのではなく、未知の実体の画像でも手がかりを探す思考行動を学ぶ、と論文は述べる(p.13)。

#### 事例分析(付録 F, Figure 10, p.14)

WorldVQA の湖の画像（Qwen3.5-9B。質問・画像・実体は学習に出ない。正解は The Dead Sea）。手がかりは「南側の盆地が長方形の蒸発池に区切られている」。Base・GRPO・Perception-R1 は湖の細長い形から判断し、池を水路系または太陽光発電所と取り違えて Sea of Galilee と答える。ClueRL は南側（右下）の長方形の青緑色の池を太陽光蒸発池と見抜き、これを大きな手がかりとして Dead Sea と答える(p.14, Figure 10)。

#### その他の議論(付録 I, p.14–15)

- **手がかりと基底モデルの知識**: 手がかりは GPT-6.1 Sol が生成し、GPT-6 Luna が手がかりだけから実体を想起できた場合のみ通過する（Figure 14）。大規模モデルの世界知識を使うのは、どの視覚的詳細が実体を指すかを決めるには実体を知っている必要があるためである。手がかりは学習時にモデルの思考へ報酬を与えるためだけに使われ、モデルが手がかりから実体を想起できるかは自身のパラメトリック知識に依存する。したがって小型モデルでは効果が乏しいと予想されるが、Qwen3.5-4B / 9B は学習に出ない実体で改善した。これは小型モデルでも既定の思考が使っていない知識を持つことを示す、と述べる。パラメトリック知識の多いモデルほど効果が高いと予想している(p.14)。
- **WorldVQA との補完性**: WorldVQA は、実体認識の難しさが実体の希少性に従い、視覚的な曖昧さではなく長尾実体の知識不足に由来すると指摘し、より多様な事前学習データを解決策として挙げる。ClueRL は知識を広げず、モデルの知識をほぼ変えないまま思考行動を変えて既存知識を使い切るもので、両者は補完的である(p.15)。学習に出ない実体でも改善する点（Table 1）が、新規に暗記した実体では説明できない根拠とされる(p.15)。
- **倫理**: オープンウェイトモデルは公式リリースから、プロプライエタリモデルは公式 API 経由で入手し、ライセンスと利用規約に従う。データは研究用の公開ベンチマークのみで、新しい画像や個人データは収集していない。実体認識を改善するため人物の識別を容易にし得るので、人物の識別への利用ではプライバシーと関連規制を守るべきだと記す(p.15)。
- **LLM 利用の開示**: 原稿の推敲に ChatGPT と Claude、実験コードと図の生成に Claude Code を使い、LLM 生成物は著者が確認した(p.9)。

#### 判定・生成プロンプト（付録 J, Figure 11〜14, p.16–18）

- **Figure 11（a）正誤判定（WorldVQA・SimpleVQA・ViQuAE 識別質問用）**: 判定者の役割を与え、応答を Correct / Incorrect / Unattempted の 3 区分に分類させる。書式・句読点・言語（中国語と英語）・略称と正式名の違いは無視し、核心の意味と粒度（granularity）で判断する。Correct は正解の核心情報を含み矛盾せず、粒度が正解と同じかより細かい場合（無関係な追加情報は矛盾しない限り許容）。Incorrect は矛盾する情報、誤った具体的実体・値・記述、粒度が正解より粗い場合、不確実性を表明しつつ誤答を続ける場合（例: 「B かもしれません」で真は A）。Unattempted は「分からない」と明言、他所での検索を勧める、正解の情報を含まず誤情報も含まない場合。出力は 2 行（Evaluation と Label）。6 つの例は省略されている(p.16)。
- **Figure 11（b）正誤判定（ViQuAE の 2-hop・VisualSimpleQA 用）**: 質問・正解（選択肢のどれか 1 つで可）・モデル回答を示し、Correct か Incorrect の 1 語で答えさせる。Correct は最終回答が正解選択肢のいずれかと一致する場合（綴り・言い回し・言語の違いは可。選択肢を含むより具体的な回答も可。例: 「Germany」に対する「Munich, Germany」）。Incorrect は異なる回答・曖昧な回答・矛盾する複数回答・確定回答なし。判定者の自分の知識は使わず、正解選択肢のみ使う(p.16)。
- **Figure 12（手がかり言及率の judge）**: 質問・目標実体・画像に存在する視覚的ヒントのリスト・モデルの推論を与え、JSON で `first_candidate`（推論が最初に具体的な候補を提示した箇所）、`target_mention`（目標を可能性として初めて挙げた箇所）、`turn_away`（目標を挙げた後に否定・疑い・別の実体に着地した箇所）、`hints`（各ヒントについて same / different / omits / absent の 4 値と引用）を返させる。手がかり言及率では "hints" フィールドのみを使う(p.17)。各値の意味: same はその視覚的詳細を（言い方や精度が違っても）述べている、different は同じ物体・人物・文字・領域を別の読みで述べている、omits はその物体や領域に触れるが詳細は述べず矛盾もしない、absent はその対象に全く触れない(p.17)。
- **Figure 13（Recognition Failure / Success の judge）**: 実体名（型の説明 desc と別名 aliases 付き）と応答を示し、(1) Final: 画像自体が何を写すとモデルが最終的に認識したか（Gold = 正解実体、Other = 別の具体的実体、None = 具体的実体に落ち着かない）、(2) Mentioned: 応答が正解実体をどこかで名指ししたか（後で否定していても Yes）を、「Final: <Gold|Other|None>; Mentioned: <Yes|No>」の形で答えさせる(p.17)。
- **Figure 14（手がかりの構築用プロンプト）**: 前述の 4 つ（a 候補生成、b 幻覚チェック、c 決定性チェック、d 実体回答 judge）(p.18)。

### 制約・限界・失敗ケース

- **外部 LLM judge への依存**: 手がかり報酬は外部の LLM judge に頼る。厳密一致のルールベース判定は、同じ手がかりが別の言葉で述べられるため厳しすぎる、と論文は述べる(p.15)。
- **手がかりのない画像**: ClueRL は実体想起の手がかりを対象にするため、画像に手がかりが無いと効果が小さくなり得る。Table 2 では手がかりありの画像で伸びが大きい一方、手がかりなしの画像でもベースラインより伸びている（+1.0 と +1.5 点。GRPO は +0.5 と +0.7）ため、手がかりが無くても細部を見る思考が促されると解釈している(p.15, Table 2)。
- **幻覚の抑制はしない**: ClueRL は、モデルがそのような詳細を幻覚することを明示的には防がず、VLM の未解決問題として残る(p.15)。
- **モデルの知識への依存**: 手がかりから実体を想起できるかは自モデルのパラメトリック知識に依存する。小型モデルでは効果が乏しいと予想し得るが、Qwen3.5-4B / 9B では改善が見られた(p.14)。
- **スコープの制約（筆者の観察。論文が限界として明記してはいない）**: 学習・分析対象は Qwen3.5-4B / 9B の 2 モデル（学習）と 4 モデル（分析）、学習は LoRA 2 エポック、ベンチマーク差は数点（Table 1, Table 3）。標準偏差は 8 回の実行間のもの(p.6)で、学習の再現（シード）間の分散は報告されていない。Qwen3.8-27B などより大きいモデルでの ClueRL 学習は報告されていない。正誤判定や手がかり構築が GPT-6 系の商用モデルに依存する。
- **dual-use の注意**: 人物の識別を容易にし得るため、利用ではプライバシーと規制に配慮が必要(p.15)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 誤答中の Recognition Failure の割合 | 76.3%（Qwen3.5-9B 76.2 / Gemma-4-12B 78.9 / Qwen3.8-27B 82.5 / Muse Glimmer 30B 67.6） | ViQuAE、4 モデル平均 | p.3, Figure 2a |
| Recognition Failure のうち実体名の提示で解決する割合 | 84.9%（83.1 / 76.9 / 85.5 / 94.0） | 同上 | p.3, Figure 2b |
| 手がかり注入（直前）の増分 | +13.3 pts | 4 モデルのプール、注入なし比 | p.4, Figure 4 |
| 一般描写注入（直前）の増分 | +2.1 pts | 同上 | p.4, Figure 4 |
| 手がかり注入（直後）の増分 | +7.2 pts | 同上 | p.4, Figure 4 |
| 一般描写注入（直後）の増分 | −0.7 pts | 同上 | p.4, Figure 4 |
| 手がかり注入（直前）が最大のモデル | +20.0 pts（Qwen3.8-27B） | 一般描写は +0.6 | p.4, Figure 4 |
| 実体認識 Overall（4B）| Base 32.6 → ClueRL 34.5（+1.9）、GRPO 33.8、Perception-R1 33.9 | Avg@8、3 ベンチマーク平均 | p.6, Table 1 |
| 実体認識 Overall（9B）| Base 35.6 → ClueRL 37.7（+2.1）、GRPO 36.8、Perception-R1 36.5 | 同上 | p.6, Table 1 |
| WorldVQA 手がかり言及率（4B）| 59.0 → 63.2（+4.2）、GRPO 56.7（−2.3） | WorldVQA | p.6, Table 2 |
| WorldVQA 手がかり言及率（9B）| 62.2 → 66.7（+4.5） | WorldVQA | p.6, Table 2 |
| 手がかりのある画像の質問比率（WorldVQA テスト） | 30.4% | Section 3.2 のパイプラインで注釈 | p.7 |
| 知識ベース VQA Overall（4B）| Base 43.7 → ClueRL 45.7（+2.0） | Avg@8、3 ベンチマーク平均 | p.7, Table 3 |
| 知識ベース VQA Overall（9B）| Base 50.3 → ClueRL 51.9（+1.6） | 同上 | p.7, Table 3 |
| 8 サンプルすべてで認識できる画像数（9B） | 693 → 794（GRPO 750、Perception-R1 756）/ 2,264 | ViQuAE + SimpleVQA | p.8 |
| MMStar ScienceQA（4B）| 79.3 → 83.7（+4.4） | Avg@8 | p.8, Table 4 |
| MMStar MMMU（4B）| 68.4 → 72.4（+4.0） | Avg@8 | p.8, Table 4 |
| MMStar Avg.（4B / 9B）| 73.5 → 75.0（+1.5）/ 77.1 → 78.0（+0.9） | Avg@8 | p.8, Table 4 |
| ablation: Clue mention / Val. acc. | GRPO 56.6 / 44.4、ClueRL 67.1 / 47.9 | Qwen3.5-4B、λ = 0.7 | p.12, Table 5 |
| λ 最良値 | 4B: 0.7（47.9）、9B: 0.4（47.9） | 検証精度 | p.13, Figure 8 |
| 2 エポック目の平均言及率 | ClueRL 67.1% / 61.4%、GRPO 56.6% / 55.4%（4B / 9B） | 学習ロールアウト | p.13 |
| 学習資源 | A100 × 4、LoRA rank 16 / α 32、lr 5×10⁻⁵、2 エポック、27 問 × 8 ロールアウト / ステップ | — | p.14, Table 6 |

## 未収録数値と理由

- check_coverage.py の high 未収録候補は 5 件（19, 33, 22, 31, 43）。いずれも本文中の参考文献番号（[19, 33] など）で、研究内容の数値ではないため収録しない。
- 参考文献(p.9–11)の年号・ページ番号・arXiv ID・巻号、各参考文献末尾の被引用ページ番号: 書誌情報であり研究内容ではないため。
- Figure 4 の 95% ブートストラップ信頼区間の幅、Figure 8 / Figure 9 の学習前精度の破線、Figure 9 上段の曲線の各ステップの値: 図中から数値を読み取れなかったため（読み取れた棒ラベルのみ転記した）。
- Figure 3・5・7・10 の例示の画像・文字: 例示のための図であり数値データではないため。内容は言葉で再構成した。
- Figure 11 の 6 つの判定例: 論文自身が省略しているため(p.16)。
- モデル型番（[[wiki/entities/qwen3-5|Qwen3.5]] / Gemma 4 / GPT-6 など）・式番号・節番号・図表番号の数字: 識別子であり測定値ではないため。

## What it changes in the wiki

- **VLM の RL 学習（GRPO 系）の知見**: ClueRL は GRPO に「別正規化した補助報酬を、該当トークンのスパンだけに加算する」token-level credit assignment を足す設計で、トークンへのクレジット割り当てを局所化することが決定的であることを ablation で示した（局所化なし・スパン拡大なしはいずれも GRPO と同等、p.13, Table 5）。GRPO / DAPO 系や process reward 系の concept ページに「スパン局所化 advantage」のバリアントとして追記する候補。
- **中華系モデルの観点（重点）**: 学習対象は Qwen3.5-4B / 9B で、分析対象に Qwen3.8-27B が入る。Qwen3.8-27B は Recognition Failure の割合が 82.5% と 4 モデル中最大だが、実体名の提示で解決する割合は 85.5%、手がかり注入（直前）の増分が +20.0 pts と最大だった(p.3, p.4, Figure 2, Figure 4)。Qwen3.5 / Qwen3.8 の VLM 能力・既定思考の振る舞い（思考予算 4,096 トークン、reasoning level medium、p.12）を記述する entities ページ候補。GLM-5.3 / DeepSeek-V4.1 系は本論文では扱われていない（本文に登場しない）。参照されている GLM-4.5V / GLM-4.1V-Thinking（arXiv:2507.01006）と DeepSeek-R1 は、思考が RL で内面化されている例として引かれるのみ(p.2)。
- **最近のモデルの学習手法・[[wiki/concepts/alignment|アライメント]]**: 結果のみの報酬（outcome reward）では思考が手がかりに言及するようにならず、4B では GRPO で言及率がむしろ低下した（59.0 → 56.7、p.6, Table 2）。一方、視覚知覚報酬（Perception-R1）は言及率を上げても認識精度を上げない。「報酬が測る対象がモデルの実際の判断経路と合っているか」の観点で、報酬設計の論点（thread 候補）に使える。
- **LoRA による RL 微調整の実例**: rank 16 / α 32、lr 5×10⁻⁵、27 問 × 8 ロールアウト、2 エポック、A100 × 4 という小規模構成で効果が出ている(p.14, Table 6)。[[wiki/concepts/fine-tuning|fine-tuning]] 知見カタログ（[[wiki/catalog/llm-finetuning-knowhow-catalog]]）に載せる場合は、各行を知見・根拠の数値・出典で完結させる。
- **思考型モデルの分析**: 「思考に何を入れると効くか」を注入実験で因果的に確かめる手法（直前・直後・注入なし、8 回再開、p.4）は、thinking モデルの評価・分析の手法として concept 化できる。
- **ベンチマーク**: WorldVQA・SimpleVQA・ViQuAE・VisualSimpleQA・PopVQA・MMStar を知識ベース VQA / 実体認識の評価として使う。[[wiki/catalog/llm-benchmarks-catalog]] への追記候補（既存の掲載有無は未確認）。
- **既存知見との関係（要確認）**: 「知識が無いのではなく思考が引き出せていない」という見立ては、LLM 側の parametric knowledge recall の研究（Gekhman ら, Ma & Hewitt, Calderon ら。p.1 で引用）の VLM 版にあたる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/catalog/llm-finetuning-knowhow-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- 関連概念（wiki 側のページ名は未確認。マネージャーによる link_known_pages での照合に委ねる）: GRPO、LoRA、Perception-R1、Qwen3.5、Qwen3.8、Gemma 4、Muse Glimmer、WorldVQA、ViQuAE、MMStar

> Full text: [[raw/papers/Find_the_Clue_Not_the_Scene_Rethinking_Reasoning_for_Entity_Recognition_in_Vision_Language_Models]]
