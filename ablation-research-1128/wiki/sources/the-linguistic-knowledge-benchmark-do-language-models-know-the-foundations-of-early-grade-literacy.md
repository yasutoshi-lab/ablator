---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/The_Linguistic_Knowledge_Benchmark_Do_Language_Models_Know_the_Foundations_of_Early_Grade_Literacy.pdf
sidecar: raw/papers/The_Linguistic_Knowledge_Benchmark_Do_Language_Models_Know_the_Foundations_of_Early_Grade_Literacy.md
tags: [paper, benchmark, low-resource-language, kiswahili, evaluation, item-response-theory, llm-as-a-judge, on-device]
confidence: high
---

# The Linguistic Knowledge Benchmark: Do Language Models Know the Foundations of Early-Grade Literacy?

## Citation

> **実行注記**: 無人実行中にマネージャー引き継ぎ再起動 1 回（P1）。執筆ワーカーも再起動して仕上げた。検証は PASS（high 0）。

- **タイトル**: The Linguistic Knowledge Benchmark: Do Language Models Know the Foundations of Early-Grade Literacy?
- **著者**: Maxime Lelièvre, Alasdair Mackintosh, Dominic Andrews, Tobias Murray, Moritz Boos, Oliver G.B. Garrod（所属: Fab AI）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue 記載なし）
- **arXiv**: 2611.34823
- **URL**: https://arxiv.org/abs/2611.34823
- **コード**: https://github.com/Fab-Inc/qa-benchmarks-monorepo (p.4)。公開サンプルは Hugging Face のコレクション AI-for-Education/linguistic-knowledge-benchmark、リーダーボードは fab-ai.org/benchmarks (p.11)
- **OCR 方式と直読補正**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]・レイアウトモード）で取得。要直読の p.27（Table A9）は PDF 原本のページ画像と pdftotext の両方を OCR と突き合わせ、121 行の順位・モデル名・数値が一致（モデル名の空白のみ原本に合わせて補正）。p.22（Table A2 の英語列）と p.26（Table A8）も pdftotext と照合し、p.22 は英語列のセル連結崩れ（「consonant doubling, yi」+「verbatim word/phrase」の連結 → 「y→i」と別セル）を補正。p.26 では、OCR の会社名誤り 1 件（Llama-3.2 3B の Company: OCR は「Metal」→ 原本は「Meta」）を補正。Figure 6 の各 tier の n（クラウド 104 / 106）は p.10 の図の画像から読み取り（本文 p.9 には workstation 4・mobile+tablet 11 のみ記載）。
- **引き継ぎ**: 前任マネージャーの停止に伴う引き継ぎ再起動（S2）があり、執筆ワーカーも再起動して草稿の通読・p.27 再照合・coverage・リンク化を行い仕上げた。

## Summary

Fab AI が、カリキュラム文書・教師用ガイド・児童用教科書から「初等教育の読み書き指導が前提とする言語知識」を問う評価セットを、ほぼ自動で作るパイプラインと、その Kiswahili 版（135 問）・英語版（137 問）を提案した (p.1)。9 つの言語学ドメイン × 7 つの学年タグの固定グリッド上に設問を置き、項目反応理論（IRT）に着想を得た項目選択と専門家レビューで品質を担保する (p.1, p.2)。Kiswahili 121 モデル・英語 119 モデルを評価した結果、フロンティアモデルは両言語で 90% 超、最高は 99.27%（英語）・97.78%（Kiswahili）だが (Table A8, Table A9)、小型モデルほど急落し Kiswahili で落差が大きい (p.7)。10B 未満の上位 2 モデル（Qwen3.5 9B と Gemma-4 E2B）は英語 91.7% / 73.0% に対し Kiswahili は 51.9% / 40.7%、モバイル・タブレット級の平均精度は英語 47% 対 Kiswahili 24% (p.1, p.9)。「実運用に向く安価・小型モデルほど、現地語の知識が乏しい」という含意を示す。

## Key claims

### 何が新しいか（核心）

- **評価対象の切り分け**: 目標は「デコーダブルテキスト（既習の文字-音だけで読める文章）を AI が作れるか」の評価である。単一のエンドツーエンドスコアでは失敗の理由が分からないので、3 段のベンチマーク階段（ladder）に分けた。第 1 段 Linguistic Knowledge は言語の主要な特徴についてモデルが何を知っているかを測る。第 2 段 Decodability Assessment は、指定された指導順序のもとで子どもがまだ読めない語を特定できるかを測る。第 3 段 Decodable Text Generation は、デコーダブルな文章を実際に書けるかを測る。本論文は第 1 段のみを扱い、上位 2 段は開発中である (p.2, p.10)。
- **再現可能で言語非依存のパイプライン**: 一次資料の調査（source survey）、特徴の統合、項目生成、品質管理を LLM で自動化し、IRT 着想の項目選択と最終の専門家レビューを組み合わせる。新言語への適用は、資料の差し替えとプロンプトの言語固有部分の改訂だけで済む (p.2, p.3, Table A2)。
- **評価対象は形式的言語能力**: 言語の形式を正しく扱う formal competence を測り、目的達成のために言語を使う functional competence は測らない (p.2)。上位 2 段が functional competence を扱う。
- **2 言語での実証**: Kiswahili（ケニア向け資料、135 問）と英語（英国向け資料、137 問）を作り、121 / 119 モデルを評価。大型・高価なモデルは高得点、小型・安価なモデルは低得点で、Kiswahili の方が欠損が大きい (p.2)。

### 手法

**固定グリッドとタグ付け (p.2, Table A1, Table A5)**

- すべての設問は 9 つの言語学ドメイン（D1 Phonics and orthography、D2 Phonology、D3 Nominal morphology、D4 Verbal morphology、D5 Syntax、D6 Semantics and lexicon、D7 Pragmatics and discourse、D8 Sociolinguistics and register、D9 Metalinguistic reasoning）と学年タグの格子上に置かれる (Table A1)。
- 学年タグ（G0〜G5・beyond_primary）は、その内容がカリキュラムで最初に導入される学年であり、設問の難しさではない。Kiswahili（ケニア）では G0 が Pre-primary、G1〜G5 が Grade 1〜5、beyond_primary が Grade 5 超。英語（England）では G0 が Reception / below Year 1、G1〜G5 が Year 1〜5、beyond_primary が Year 5 超 (Table A1)。
- 各設問は 2 つのフレームワークタグも持つ。Simple View of Reading（SVR; Gough and Tunmer, 1986）のどのストランド（decoding か language comprehension）を支える知識か、および GEEAP（Global Education Evidence Advisory Panel）が定める中核指導要素のうち、設問の誤りがどれを損なうか（Table A5）。方法論とドメインは教育分野の専門家とレビューした (p.2)。

**設計原則（3 点）(p.2, p.3)**

1. 専門家のワークフローを模倣する: 資料の確認、検証可能な事実の棚卸し、言語の統一マップへの統合、そのマップに沿った設問の起草、品質チェック、バランスの取れた最終セットの選択、という段階を分離して保つ。段階を分けることで、どこで品質が落ちたかを専門家が追跡しやすくなる。
2. 専門家を選択的に使う: 資料分析・抽出・設問起草・初期の品質管理は自動化し、最終レビューにだけドメイン専門家を使う。ベンチマーク 1 つあたりの専門家の工数を減らしつつ人間の判断を残す。
3. 言語間で再利用する: 各段階は言語非依存のプロンプトを使うので、新言語への適応は資料の差し替えとプロンプトの言語固有部分の改訂だけで済む (Table A2)。

**オーケストレーション（5 段階）(p.3, Figure 1)**

開発チームが、対象言語の標準的な読み書き指導トピックを覆う資料群（通常 6〜11 点）を用意する。カリキュラム文書・教師用ガイド・児童用書籍が含まれ、Kiswahili 版と英語版の資料は Table A6 / A7 に列挙されている。パイプラインは各資料を curriculum・teacher material・student material・other（文法書など）の 4 tier のいずれかに分類する (p.3)。

1. **資料の調査（Prompt A1）**: 1 文書ずつ言語事実のリストを作る。各事実について、verbatim の例、文書内の位置（ファイル・ページ・見出し）、ドメイン、内容が最初に導入される学年を記録する。文書単位で処理するので、並列化や後からの資料追加ができる。
2. **事実の統合（Prompt A2）**: すべての事実を、ドメイン別・学年順の単一の feature map に統合する。重複は 1 つの特徴にまとめ、寄与した全資料を列挙する。2 資料で学年が食い違う場合は、プロンプトに書かれた手動の階層に従い上位 tier の資料を採る。
3. **設問項目の生成（Prompt A3）**: 事実の性質に応じて、多肢選択（multiple choice）か短答（short answer）にする。対比や判断は多肢選択、形式の産出に関する事実は短答で出題する。2 形式を併用して、補助なしの想起と、もっともらしい診断的誤りからの正形判別の両方を測る。コンテキストウィンドウに収まる資料の部分集合ごとに 1 回実行し、あえて過剰生成（特徴ごとに複数候補）し、件数やバランスの全体判断はしない。
4. **項目の品質チェック（Prompt A4）**: 全候補をプールし、明示的な anti-gaming ルールと形のルールに照らして検査する。例えば、答えを設問文で与えない、選択肢の長さをそろえ機能的にもっともらしくする、一般的な推論だけでは解けないようにする、など。重複はグループ化して順位付けし、削除しないので、記録なしに捨てられる候補はない。
5. **作業用データセットの編成**: IRT（Lord, 1980）に着想を得た手法で項目を選ぶ。IRT は各設問が強い・弱い成績者をどれだけ分けるかを判断する統計的枠組みである。異なる提供元と広い性能幅をもつ 10 モデルのパネル（Table A3）の回答を用いて、(a) 全モデルが正解する項目を落として飽和を避ける、(b) 識別力の高い項目を優先して差別化を最大化する、(c) ドメイン × 学年の釣り合いを保つ、の 3 条件で絞り込む。全モデルが不正解の項目は意図的に残し、人間の専門家のレビュー用にフラグを付ける。

その後、言語学者または第一言語話者が全設問を確認し、問題の残る項目を修正または破棄して最終データセットを作る。自動工程は資料の追跡を保つので、構築過程が検証可能になり、人間の専門性が品質レビューに集中し、全体コストが抑えられる (p.3, p.4)。最終レビュー後に、多肢選択の正解が 4 つの選択肢にほぼ均等に分布していることを確認し、位置が手がかりにならないようにする (p.4)。

**英語で出題する理由と形式 (p.4)**

- すべての設問は対象言語について尋ねるが、英語で書かれている。対象言語で言語構造を尋ねると、言語知識と同じ言語での読解・指示追従が交絡し、誤答の原因を特定しにくくなる。英語で提示すれば、対象言語の形式的性質をモデルが知っているかだけを切り分けられる。英語で操作するツールが現地語のコンテンツを生成する実運用の一部とも合う。これは有利な設定なので、結果は上限として読むべきである（Section 4）。後で項目を翻訳する選択肢も残る。
- Table 1 に公開 Kiswahili サンプルの 2 問が載っている (p.4, Table 1)。

| Domain（grade） / 形式 | 項目 |
|---|---|
| Phonics and orthography（Grade 1）/ multiple choice | In the written word fedha, the letters d and h together stand for how many consonant sounds? (A) one single sound (B) three separate sounds (C) two separate sounds (D) no sound at all。Correct answer: A |
| Metalinguistic reasoning（Grade 3）/ short answer | What is the Swahili term for the negated form of a verb (the negation)? Correct answer: ukanusho |

（p.4, Table 1。学年は Kenyan curriculum で内容が初めて導入される学年であり、項目の難しさではない。）

**設問・フレームワークタグの生成ルール（Appendix A のプロンプト）(p.13〜p.21)**

プロンプト A1〜A6 は Kiswahili 版の全文が付録にあり、英語版は同じ構造（段階・ドメイン軸・JSON スキーマ・ルール番号）で言語固有部分だけが書き換えられている (p.13, Table A2)。

- **Prompt A1（資料調査, p.13, p.14）**: 記述言語学者・初等リテラシー専門家の役割で、各資料を 1 つずつ読み、9 ドメイン × 学年のグリッド上で事実を整理した resource_digest を JSON で出力させる。設問や件数の割当はこの段階ではしない。ドメイン分類は「その設問に答えるために解答者が何を知っている必要があるか」で決め、話題では決めない。Swahili の文法・メタ言語用語 → D9、語の意味・何かを指す語 → D6、話者間の変異（レジスタ・敬称・諺・方言）→ D8。境界事例として、諺・固定表現 → D8、普通の語の比喩的用法 → D6、談話構造（テキストの構成）→ D7、その構造の Swahili ラベル → D6。各事実は最初に導入される学年に置く。学年の根拠は enum（language_empirical / related_language_extrapolated / curriculum_anchored / typologist_judgement / source_attested）で正直に記録させ、自分の判断なら typologist_judgement とする。各資料は最初に tier（curriculum / teacher_material / student_material / other）を分類し、「absent」を第一級の値として要求する。例示は資料からの verbatim 引用とし、記憶から再構成させない。
- **Prompt A2（統合, p.15, p.16）**: JSON から JSON への統合。digest が記録した全事実を含め（数や重要度での絞り込みはしない）、同じ事実を複数資料が裏づけるなら 1 つの feature にまとめて全 source を tier 付きで残す（ラベルが違っても事実で統合）。学年が食い違う場合は最上位 tier の学年を採り、食い違いを description に記す。誤分類された事実は正しいドメインへ移す（学年は変えない）。各 feature に emergent な subdomain タグを付ける。
- **Prompt A3（項目生成, p.16〜p.19）**: 英語で Swahili について書く。共有（shard）実行で、添付された資料を引用する feature のみ候補を作る。各 feature に 1〜K 件（既定 K=2）。難易度は「その学年を担当する教師の知識」に合わせ、生徒レベルの想起ではない。SVR ストランドと GEEAP 要素のタグ付けは、機能テスト（書字形を語にするのが decoding、語を意味にするのが language_comprehension）で行う。ドメイン別の既定と上書き条件の対応表（crosswalk）が与えられている。例えば D1 の既定は decoding / systematic_phonics（綴り・句読点の規約は geeap=writing）、D2 は decoding / phonological_awareness（強勢・韻律は reading_fluency）、D3・D4・D5・D6・D8 の既定は language_comprehension / oral_language、D7 の既定は language_comprehension / reading_comprehension、D9 は対象ルールに応じて継承する。decoding と comprehension のどちらにも関わらない outside_flr_construct は、項目を書かないことを正当化するためだけに使う。
- **anti-gaming 11 ルール（Prompt A3, p.18）**: (1) 答えを設問文中に出さない（音素スラッシュ内や gloss、結合するだけの部品を含む）、(2) 検証対象の規則を述べたり実演したりしない、(3) 表層一致が失敗する不規則形・例外・非同音（non-alliterative）クラスを使う、(4) 選択肢の長さを 15 文字以内にそろえ正解を最長・最完全にしない（hard constraint）、(5) gloss は 4 選択肢すべてにあるか全くないか、(6) 選択肢の文法形式・語域をそろえる、(7) 誤答選択肢は学習者がしうる名指しできる誤りを表し、正解は 1 つ、(8) 設問文を隠して選択肢だけ見ても正解が特定できないこと（shortcut check）、(9) 対象言語固有の事実に依存すること（construct check）、(10) 設問文が単独で完結する（教材・学年への言及なし）、(11) 描写的ヒントが答えを漏らさない（scaffolding clue なし）。正のテンプレートとして、産出（部品を与えて組み立てた形を求める）・例外・判断（どの形が正しいか）・対比（表層で区別できない最小対）が示される (p.18)。
- **Prompt A4（品質管理と重複排除, p.19, p.20）**: 15 の品質ルール（1〜15）を各候補に当て、qc_verdict（pass・failed_rules・15 語以内の理由）、dup_group_id、quality_rank を付加する。候補のテキストは変更・追加・削除せず、入力件数と出力件数を一致させる。ルール 3〜7 は多肢選択のみに適用、短答は免除。重複は事実で判断し、グループ内の最良を rank 1 とする。
- **Prompt A5（回答用プロンプト, p.20, p.21）**: 評価時の質問応答は、多肢選択「文字のみ答えよ。文字の直後で止めよ」、短答「1〜3 語のみで答え、説明しない」。LANGUAGE は実行時に対象言語に置換する。
- **Prompt A6（LLM ジャッジ, p.20, p.21）**: 短答用は「期待回答のいずれかに合致するときだけ正解。同義語・言い換え・列挙外の形は受理しない。許容は大文字小文字・前後のハイフン・空白のみ」。多肢選択のフォールバック用は、正規表現で解析できなかった応答が正しい文字を示しているかを判定。どちらも構造化出力で真偽値と短い根拠を返す。

**Kiswahili・英語への適応 (Table A2, p.22)**

パイプラインの骨格（4 段のプロンプト、スクリプトによる IRT 着想の選択、D1〜D9 の軸、G0・G1〜G5・beyond_primary、出力スキーマ、11 の anti-gaming ルールと 15 の品質ルール）は両言語で同一。言語固有の部分だけが異なる。

| 項目 | Kiswahili | English |
|---|---|---|
| Language and region | Swahili (Standard/Kenya) | English (United Kingdom) |
| Grade vocabulary | Grades 1-5; pre-primary; above Grade 5 | Years 1-5; Reception; above Year 5 |
| Reference curriculum | National Kiswahili syllabus | National Curriculum for England |
| Domain glosses (D2, D3, D4, D8) | stress/tone; gender/class; tense/aspect/mood, valency; honorifics | stress/intonation; plural formation; tense/aspect, derivation; formality |
| Worked examples in rules | atakaa/atasoma; ng'ombe vs ngao; "animate" | stopped/stop; comb vs card; "uncountable" |
| Morphology-specific rules | noun-class and alliterative concord; agglutinative segmentation; vowel-merger morphophonology | spelling rules and irregular plurals; multi-morpheme segmentation (un-lock-ing); consonant doubling, y→i |
| Glossing convention | verbatim form + English gloss; "translation answer-neutral" | verbatim word/phrase; "answer-neutral glossing" |
| Stages | Four prompted stages; IRT-inspired selection by script | identical |
| Domain spine | D1-D9, language-agnostic | identical |
| Grade grid | G0, G1-G5, beyond_primary | identical |
| Output schemas | resource_digest, feature_map, candidate item, QC verdict | identical |
| Rule sets | 11 anti-gaming rules; 15 quality-control rules | identical |

（p.22, Table A2。OCR では英語列の Morphology-specific rules と Glossing convention が連結し「yi」と崩れていたため、pdftotext で補正した。）

**採点 (p.6, p.7)**

- **多肢選択**: 正規表現でパース。6 つのパターンで一般的な応答形式（括弧で囲んだ回答、閉じた推論ブロックの後に続く回答など）を拾う。どれにも合致しない応答は、解析できない行だけをフォールバックの単一 LLM ジャッジに送り、応答が正しい文字を示しているかを判定させる。パースできない多肢選択回答は、フォールバックで解決するか、正解率の分母から除外し、不正解としては数えない。各行は判定手段（regex / llm_judge / llm_fallback / unscored）を記録し、厳密形式でのスコアと救済されたスコアを区別できるようにする。正解率は採点済み行のみで算出し、未採点件数を併記する。
- **短答**: 3 つの提供元の 3 ジャッジ（Claude Sonnet 5 ([[wiki/entities/anthropic|Anthropic]])、GPT-5.6 Terra (OpenAI)、Gemini-3.6 Flash (Google)）の多数決。単一ジャッジの偏りとプロンプト感度を避けるため（Verga et al., 2024）。ジャッジプロンプトは厳格で、大文字小文字・ハイフン・空白の違いのみ許容し、同義語・言い換えは認めない。モデルの推論の [[wiki/concepts/chain-of-thought|chain-of-thought]] ブロックはジャッジに送るテキストから除去し、長い推論痕跡が実際の回答を埋もれさせないようにする。各ジャッジは真偽値の verdict と文章の justification を構造化形式で返す。justification は、ジャッジに検証可能な事実に基づく判定を求め、ジャッジ間の不一致を検査可能にする。開発中に、多くのモデルが期待回答リストにない有効な同義語で一貫して答えるため、一部の短答項目で有効回答が expected_answers から欠けていることに気づいた。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| 評価対象モデル数 | Kiswahili 121、英語 119 | (p.1, Table A8, Table A9) |
| 設問数 | Kiswahili 135、英語 137（最終） | (p.1) |
| 項目選択パネル | 10 モデル / 4 提供元（Anthropic・Google・Mistral・OpenAI） | (p.3, Table A3, Table A4) |
| 資料の数 | Kiswahili 11 点、英語 7 点（通常 6〜11 点） | (p.3, Table A6, Table A7) |
| 設問形式 | 多肢選択（4 択）・短答（1〜3 語） | (p.3, Table A5) |
| 正解率の算出 | 採点済み行のみ。パース不能な多肢選択は分母から除外 | (p.6) |
| 信頼区間 | 項目の 1,000 回ブートストラップ（リーダーボード向け 49 モデルの図） | (p.8, Figure 3, Figure 4) |
| 推論条件 | 全モデル単一の固定設定。[[wiki/concepts/temperature|temperature]] 等はデフォルト、推論努力・拡張思考予算は変えない | (p.10, p.11) |
| 短答のジャッジ | 3 提供元の 3 ジャッジの多数決 | (p.6) |
| 計算資源（GPU 種別×台数×時間） | 記載なし（API 経由での実行と推測。本文に明記はない） | — |
| 比較対象ベースライン | 人間ベースラインは未実施。専門家との議論では訓練を受けた Kiswahili の初等低学年教師は約 80〜90% と見込む | (p.9) |

**Table A3: 項目選択に用いたモデルパネル**（p.23, Table A3。10 モデルは 4 提供元でオープンウェイト・プロプライエタリ両方を含み、パラメータ数はオープンウェイトのみ記載）

| Model | Provider | Size (B params) |
|---|---|---|
| Claude Haiku 4.5 | Anthropic | （記載なし） |
| Claude Sonnet 4.6 | Anthropic | （記載なし） |
| Gemini-3.1 Flash-Lite | Google | （記載なし） |
| Gemini-3.1 Pro | Google | （記載なし） |
| [[wiki/concepts/gemma-3|Gemma-3]] 12B | Google | 12 |
| Gemma-4 31B | Google | 31 |
| Ministral 3 8B | Mistral | 8 |
| Mistral Small 4 | Mistral | 119 |
| GPT-4.1 | OpenAI | （記載なし） |
| GPT-5.4 Nano | OpenAI | （記載なし） |

**資料（Table A6, Table A7）**: Kiswahili は Tusome の Grade 1 児童用書籍・教師用ガイド、Class 2 児童用書籍・教師用ガイド、Grade 3 の Mazoezi ya Lugha の児童用書籍・教師用ガイド、KICD の Lower Primary Curriculum Designs（Volume One, 2017）、Grade 4 Curriculum Designs（Volume 1, 2019）、Grade 5 Curriculum Design: Kiswahili（2019）、Swahili Learners' Reference Grammar（Thompson & Schleicher, 2001）、Swahili Grammar for Introductory and Intermediate Levels（Almasi, Fallon & Wared, 2014）の 11 点 (p.24, Table A6)。英語は English programmes of study: key stages 1 and 2（National curriculum, September 2013）、2026 KS1 English GPS test mark schemes、2026 KS2 English GPS mark schemes、2026 phonics screening check scoring guidance、Letters and Sounds（DfES, 2007）、Development Matters（revised September 2023）、The reading framework（July 2023）の 7 点 (p.25, Table A7)。

**Table A5: 設問項目のスキーマ**（p.24, Table A5。両言語で同一スキーマ）

| Field | Type / values | Description |
|---|---|---|
| question_id | int; 1-N, contiguous, unique | Question identifier |
| domain | D1-D9 | Linguistic domain the item is filed under |
| subdomain | free text | Language-specific sub-topic within the domain |
| grade | G0-G5, beyond_primary | Grade at which the content is first introduced |
| answer_type | multiple_choice, short_form | Item format |
| question | text | Question stem |
| options | dict; keys A-D | Answer options; present only when answer_type=multiple_choice |
| expected_answers | list[str] | Accepted answers: exactly one letter for multiple_choice; 1-3 strings for short_form |
| linguistic_feature | text | The specific linguistic fact the item tests |
| svr_strand | decoding, language_comprehension, outside_flr_construct | Simple View of Reading strand the tested knowledge serves |
| geeap_component | systematic_phonics, phonological_awareness, oral_language, reading_fluency, reading_comprehension, writing, none | GEEAP core instructional skill an error in the item would corrupt |
| sources | list of {locator, tier} | Source material the item is grounded in (1-3 per item); tier is one of curriculum, teacher_material, student_material, other |
| grade_placement_evidence | curriculum_anchored, language_empirical, source_attested, typologist_judgement, related_language_extrapolated | How the grade assignment was justified in the pipeline |

（OCR では geeap_component の値列が「phonological awareness,...,writing:none」と崩れていたため、本文 Prompt A3 の enum に合わせて区切りを補正。）

### 主結果

**全体の傾向 (p.7)**

- 正解率はほぼ全範囲に広がり、最高モデルの 99% から最低の 10% までである。フロンティアモデルは 90% 超に集まり、中規模以下のモデルでは急落する（Figure 3, Figure 4）。
- 英語は 90% 超の高原が長く裾が浅いが、Kiswahili は早く下がり始め、より低くまで伸びる（Figure 4）。したがって任意のしきい値を満たすモデルの集合は、Kiswahili の方がかなり小さい。
- 公開リーダーボード用に選んだ 49 モデルの図が Figure 3（英語）・Figure 4（Kiswahili）で、全モデルの正解率は Table A8 / A9 に載る。

**図の内容（数値は図中のみ・OCR 対象外）**: Figure 3（英語, n=137, 49 モデル/119 中）と Figure 4（Kiswahili, n=135, 49 モデル/121 中）は、モデルごとの正解率と 95% 信頼区間（項目の 1,000 回ブートストラップ）の棒グラフ (p.8, Figure 3, Figure 4)。Figure 5 は推論コスト（左）・モデルサイズ（右）に対する正解率で、英語（上）と Kiswahili（下）。点が 1 モデル、色が提供元、両 x 軸は対数、破線の階段状の線は各コスト・サイズ以下で達成できる最高正解率の Pareto フロンティア (p.9, Figure 5)。

**デプロイ制約下の含意 (p.7)**

- 強いモデルは最大かつ提供コストが高く、安価でオフライン可能なモデル（低リソースの教室で動かしうるもの）は、読み書きアプリが依拠する言語知識を最も持たない。
- 100 万トークンあたり $0.10 以下（入出力比 3:1 を仮定）の価格帯で、執筆時点で最良のモデルは Qwen3.7 Flash で、英語 96.4%、Kiswahili 69.6% (p.7, Table A8, Table A9)。
- スマートフォン・タブレットで動かせる規模（10B 未満）では、上位 2 モデルは Qwen3.5 9B と Gemma-4 E2B で、英語 91.7% と 73.0%、Kiswahili 51.9% と 40.7% (p.7, Table A8, Table A9)。したがって高性能は達成可能だが、そうしたツールを実用的にする価格帯や運用制約では達成できず、小型モデルでの差は Kiswahili の方が大きい (p.7, Figure 5)。

**ハードウェア tier 別の正解率 (p.9, Figure 6)**

| Tier（想定機器） | 英語の平均正解率 | Kiswahili の平均正解率 | Kiswahili の欠損（pp） | n（英語 / Kiswahili） |
|---|---|---|---|---|
| Cloud | 91% | 79% | 12 | 104 / 106 |
| Workstation | 61% | 41% | 20 | 4 / 4 |
| Mobile + Tablet | 47% | 24% | 23 | 11 / 11 |

（p.9 本文の平均値と差、p.10 Figure 6 の n。n はクラウド tier のみ図の画像から読み取り。104+4+11=119、106+4+11=121 で評価モデル数と一致。差は本文 12 / 20 / 23 で、表の整数値の差（91-79=12、61-41=20、47-24=23）と一致。）

- 正解率は、メモリ予算が減るにつれて両言語で単調に低下する (p.9)。Kiswahili の欠損はすべての tier に残り、ハードウェアが小さくなるほど広がる (p.9)。
- ただし workstation tier は 4 モデル、mobile + tablet tier は 11 モデルに基づくので、平均は参考値として読む (p.9)。「セルの数が少なく偏っているので、セルごとの正解率は解釈しない」(p.10)。
- Figure 6 の各マーカーは tier の平均正解率、エラーバーは 1,000 回のブートストラップ（モデルでの再標本化）による 95% 信頼区間。正解率は各モデルの最良の利用可能な精度（ほぼすべて 16 ビット）で測定した一方、tier は mobile / tablet で 4 ビット、workstation で 8 ビットの量子化を想定するため、デバイス上の実際の正解率はここに示す値より低くなる (p.10, Figure 6)。
- 人間ベースライン: 公式には実施していないが、専門家との議論では、訓練を受けた Kiswahili の初等低学年教師は約 80〜90% を取ると見込む (p.9)。ドメイン・学年の網羅は、カリキュラムを覆うことが目的であり、個別のドメイン・学年での性能主張を支えるためではない (p.9)。

**全モデルの正解率**

Table A8 と Table A9 は評価した全モデルを高い順に並べる。以下に原表（2 段組を 1 列に展開）を転記する。正解率は 137 問（英語）・135 問（Kiswahili）に対する正答率（%）で、採点済み行のみで計算 (p.26, Table A8; p.27, Table A9)。

**Table A8: 英語 Linguistic Knowledge Benchmark の全 119 モデルの正解率（%）**（p.26, Table A8）

| # | Model | Acc. | Company |
|---|---|---|---|
| 1 | Grok-4.6 | 99.27 | xAI |
| 2 | Qwen3.8 Max | 99.27 | Alibaba |
| 3 | GLM-5.3 | 99.27 | Z.ai |
| 4 | Deepseek V4 Pro | 98.54 | DeepSeek-AI |
| 5 | Gemini-3.1 Pro | 98.54 | Google |
| 6 | [[wiki/entities/kimi-k2-6|Kimi K2.6]] | 98.54 | Moonshot AI |
| 7 | Grok-4.20 Reasoning | 98.54 | xAI |
| 8 | GPT-5.5 | 98.54 | OpenAI |
| 9 | Deepseek V4 Pro (0813) | 98.54 | DeepSeek-AI |
| 10 | Qwen3.8 2.4T A95B | 98.54 | Alibaba |
| 11 | Qwen3.6 Max Preview | 98.54 | Alibaba |
| 12 | [[wiki/entities/inkling|Inkling]] | 98.54 | Thinking Machines |
| 13 | Qwen3.7 Max | 98.54 | Alibaba |
| 14 | Claude Fable 5 | 98.54 | Anthropic |
| 15 | Grok-4.5 | 98.54 | xAI |
| 16 | GLM-5.1 | 98.54 | Z.ai |
| 17 | Qwen3.5 122B A10B | 97.81 | Alibaba |
| 18 | o3 | 97.81 | OpenAI |
| 19 | Kimi K3 | 97.81 | Moonshot AI |
| 20 | Deepseek V4 Flash | 97.81 | DeepSeek-AI |
| 21 | Gemini-3.5 Flash | 97.81 | Google |
| 22 | GPT-5 (Medium) | 97.08 | OpenAI |
| 23 | Gemini-2.5 Pro | 97.08 | Google |
| 24 | Qwen3.5 Plus | 97.08 | Alibaba |
| 25 | GPT-5.4 | 97.08 | OpenAI |
| 26 | GPT-5.6 Terra | 97.08 | OpenAI |
| 27 | GPT-5.6 Sol | 97.08 | OpenAI |
| 28 | Inkling Small | 97.08 | Thinking Machines |
| 29 | GPT-5.4 (Medium) | 97.08 | OpenAI |
| 30 | Qwen3.6 Plus | 97.08 | Alibaba |
| 31 | Grok-4.3 | 97.08 | xAI |
| 32 | [[wiki/entities/kimi-k2-5|Kimi K2.5]] | 97.08 | Moonshot AI |
| 33 | Qwen3.5 397B A17B | 96.95 | Alibaba |
| 34 | Qwen3.6 35B A3B | 96.35 | Alibaba |
| 35 | Qwen3.7 Flash | 96.35 | Alibaba |
| 36 | Gemini-3.6 Flash | 96.35 | Google |
| 37 | Muse Spark 1.2 | 96.35 | Meta |
| 38 | Claude Opus 4.6 | 96.35 | Anthropic |
| 39 | Qwen3.8 27B | 96.32 | Alibaba |
| 40 | Qwen3.6 27B | 96.30 | Alibaba |
| 41 | Claude Opus 4.5 | 95.62 | Anthropic |
| 42 | Claude Opus 4.8 | 95.62 | Anthropic |
| 43 | o4-Mini | 95.62 | OpenAI |
| 44 | Claude Opus 4.7 | 95.62 | Anthropic |
| 45 | Qwen3.5 27B | 95.62 | Alibaba |
| 46 | Claude Opus 4.7 Adaptive Thinking | 95.62 | Anthropic |
| 47 | Gemini-3.7 Flash | 95.62 | Google |
| 48 | Seed 1.6 | 95.59 | ByteDance |
| 49 | GPT-5.6 Luna | 94.89 | OpenAI |
| 50 | MiMo-V2.5 Pro | 94.89 | Xiaomi |
| 51 | GPT-5.2 (Medium) | 94.89 | OpenAI |
| 52 | MiMo-V2.5 | 94.89 | Xiaomi |
| 53 | Qwen3.6 Flash | 94.89 | Alibaba |
| 54 | Qwen-3 235B A22B Thinking | 94.85 | Alibaba |
| 55 | Gemini-2.5 Flash | 94.85 | Google |
| 56 | Qwen3.5 35B A3B | 94.78 | Alibaba |
| 57 | Claude Sonnet 4.5 | 94.16 | Anthropic |
| 58 | MiniMax-M2.7 | 94.16 | MiniMax |
| 59 | GPT-5.4 Mini (Medium) | 94.16 | OpenAI |
| 60 | Gemini-3.1 Flash-Lite | 94.16 | Google |
| 61 | Gemini-3.1 Flash-Lite (Preview) | 93.43 | Google |
| 62 | GPT-5.1 (Medium) | 93.43 | OpenAI |
| 63 | GPT-5 Mini (Medium) | 93.43 | OpenAI |
| 64 | Claude Sonnet 5 | 93.43 | Anthropic |
| 65 | [[wiki/entities/claude-opus-5|Claude Opus 5]] | 92.70 | Anthropic |
| 66 | Gemini-3.5 Flash-Lite | 92.70 | Google |
| 67 | Qwen3.5 Flash | 92.70 | Alibaba |
| 68 | GPT-5 Nano (Medium) | 92.70 | OpenAI |
| 69 | [[wiki/entities/gpt-oss|gpt-oss]] 120B | 92.70 | OpenAI |
| 70 | Gemini-3 Flash | 91.97 | Google |
| 71 | o3-Mini | 91.97 | OpenAI |
| 72 | Claude Sonnet 4.6 | 91.97 | Anthropic |
| 73 | Seed 1.6 Flash | 91.97 | ByteDance |
| 74 | Nemotron-3.5 Lightning | 91.97 | [[wiki/entities/nvidia|NVIDIA]] |
| 75 | Qwen3.5 9B | 91.73 | Alibaba |
| 76 | Muse Glimmer 30B | 91.24 | Meta |
| 77 | Gemma-4 31B | 91.24 | Google |
| 78 | GPT-4.1 | 91.24 | OpenAI |
| 79 | Grok-4.20 | 89.78 | xAI |
| 80 | GLM-4.6V | 89.78 | Z.ai |
| 81 | Nemotron-3 Nano | 89.78 | NVIDIA |
| 82 | Gemma-4 26B A4B | 88.32 | Google |
| 83 | Mistral Large 3 | 88.32 | Mistral |
| 84 | GLM-4.7 Flash | 88.06 | Z.ai |
| 85 | GPT-5.4 Nano (Medium) | 86.86 | OpenAI |
| 86 | GPT-5.4 Mini | 84.67 | OpenAI |
| 87 | Deepseek V3 0324 | 84.67 | DeepSeek-AI |
| 88 | GPT-4.1 Mini | 83.94 | OpenAI |
| 89 | Sonar | 83.21 | Perplexity |
| 90 | Qwen-3 235B A22B | 82.48 | Alibaba |
| 91 | Llama-4 Maverick | 81.02 | Meta |
| 92 | Mistral Medium 3.5 | 79.56 | Mistral |
| 93 | Mistral Medium 3 | 77.37 | Mistral |
| 94 | Mistral Medium 3.1 | 77.37 | Mistral |
| 95 | Claude Haiku 4.5 | 76.64 | Anthropic |
| 96 | Gemma-4 12B | 75.91 | Google |
| 97 | Mistral Small 4 | 74.45 | Mistral |
| 98 | Gemma-4 E2B | 72.99 | Google |
| 99 | Llama-4 Scout | 70.07 | Meta |
| 100 | Command-R+ August | 65.69 | Cohere |
| 101 | Command A | 65.69 | Cohere |
| 102 | GPT-4.1 Nano | 64.96 | OpenAI |
| 103 | Phi-4 | 63.24 | Microsoft |
| 104 | Gemma-3 27B | 62.04 | Google |
| 105 | Gemma-3 12B | 61.31 | Google |
| 106 | Mistral Small 3 | 58.39 | Mistral |
| 107 | Gemma-2 27B | 52.99 | Google |
| 108 | Nova 2 Lite | 52.55 | Amazon |
| 109 | GPT-5.4 Nano | 51.82 | OpenAI |
| 110 | Qwen-3 1.7B | 48.91 | Alibaba |
| 111 | Mistral Nemo | 44.53 | Mistral |
| 112 | Command R7B | 43.80 | Cohere |
| 113 | Qwen-3 4B | 43.80 | Alibaba |
| 114 | Ministral 3 8B | 42.34 | Mistral |
| 115 | Ministral 3 3B | 41.61 | Mistral |
| 116 | Gemma-3 4B | 37.23 | Google |
| 117 | Llama-3.2 3B | 33.09 | Meta |
| 118 | Qwen-3 0.6B | 29.20 | Alibaba |
| 119 | Llama-3.2 1B | 27.01 | Meta |

**Table A9: Kiswahili Linguistic Knowledge Benchmark の全 121 モデルの正解率（%）**（p.27, Table A9。PDF 原本のページ画像と pdftotext の両方で OCR と照合済み）

| # | Model | Acc. | Company |
|---|---|---|---|
| 1 | GPT-5.4 (Medium) | 97.78 | OpenAI |
| 2 | Gemini-3.7 Flash | 97.04 | Google |
| 3 | Gemini-3 Flash | 96.30 | Google |
| 4 | Gemini-3.1 Pro | 95.56 | Google |
| 5 | Gemini-3.5 Flash | 95.56 | Google |
| 6 | Deepseek V4 Pro | 95.56 | DeepSeek-AI |
| 7 | Claude Opus 4.7 Adaptive Thinking | 95.56 | Anthropic |
| 8 | GPT-5.6 Sol | 95.56 | OpenAI |
| 9 | GPT-5.5 | 95.56 | OpenAI |
| 10 | Claude Opus 4.7 | 95.56 | Anthropic |
| 11 | Claude Fable 5 | 95.56 | Anthropic |
| 12 | Grok-4.5 | 95.56 | xAI |
| 13 | Deepseek V4 Flash | 95.49 | DeepSeek-AI |
| 14 | Claude Opus 4.8 | 94.81 | Anthropic |
| 15 | Deepseek V4 Pro (0813) | 94.81 | DeepSeek-AI |
| 16 | Grok-4.6 | 94.07 | xAI |
| 17 | Kimi K3 | 94.07 | Moonshot AI |
| 18 | GPT-5.6 Terra | 93.33 | OpenAI |
| 19 | Claude Opus 4.6 | 92.59 | Anthropic |
| 20 | o3 | 92.59 | OpenAI |
| 21 | Claude Opus 5 | 92.59 | Anthropic |
| 22 | Grok-4.20 Reasoning | 92.59 | xAI |
| 23 | Inkling | 92.59 | Thinking Machines |
| 24 | GPT-5 (Medium) | 91.85 | OpenAI |
| 25 | Gemini-2.5 Pro | 91.85 | Google |
| 26 | Muse Spark 1.2 | 91.85 | Meta |
| 27 | Qwen3.6 Max Preview | 91.85 | Alibaba |
| 28 | GPT-5.6 Luna | 91.11 | OpenAI |
| 29 | Claude Sonnet 5 | 91.11 | Anthropic |
| 30 | GPT-5.4 Mini (Medium) | 91.11 | OpenAI |
| 31 | Gemini-3.1 Flash-Lite (Preview) | 91.11 | Google |
| 32 | Gemini-3.6 Flash | 91.11 | Google |
| 33 | Grok-4.3 | 91.11 | xAI |
| 34 | Claude Opus 4.5 | 91.11 | Anthropic |
| 35 | GPT-5.2 (Medium) | 91.11 | OpenAI |
| 36 | Gemini-2.5 Flash | 90.37 | Google |
| 37 | Claude Sonnet 4.6 | 90.37 | Anthropic |
| 38 | Kimi K2.6 | 90.37 | Moonshot AI |
| 39 | Gemini-3.5 Flash-Lite | 90.37 | Google |
| 40 | GPT-5.1 (Medium) | 89.63 | OpenAI |
| 41 | Qwen3.7 Max | 89.63 | Alibaba |
| 42 | Inkling Small | 88.89 | Thinking Machines |
| 43 | GPT-5.4 | 88.89 | OpenAI |
| 44 | Qwen3.5 397B A17B | 88.55 | Alibaba |
| 45 | Qwen3.8 2.4T A95B | 88.15 | Alibaba |
| 46 | Kimi K2.5 | 87.41 | Moonshot AI |
| 47 | Gemini-3.1 Flash-Lite | 87.41 | Google |
| 48 | Qwen3.8 Max | 87.41 | Alibaba |
| 49 | Qwen3.5 Plus | 86.67 | Alibaba |
| 50 | MiMo-V2.5 Pro | 86.67 | Xiaomi |
| 51 | GLM-5.1 | 85.93 | Z.ai |
| 52 | Qwen3.6 Plus | 85.93 | Alibaba |
| 53 | GLM-5.2 | 85.82 | Z.ai |
| 54 | GLM-5.3 | 85.19 | Z.ai |
| 55 | Gemma-4 31B | 85.19 | Google |
| 56 | Grok-4.20 | 85.19 | xAI |
| 57 | Claude Sonnet 4.5 | 81.48 | Anthropic |
| 58 | GPT-5 Mini (Medium) | 80.74 | OpenAI |
| 59 | Qwen3.5 122B A10B | 80.74 | Alibaba |
| 60 | GPT-4.1 | 80.74 | OpenAI |
| 61 | GPT-5.4 Nano (Medium) | 80.00 | OpenAI |
| 62 | o4-Mini | 80.00 | OpenAI |
| 63 | Llama-4 Maverick | 80.00 | Meta |
| 64 | Sonar | 80.00 | Perplexity |
| 65 | GPT-5.4 Mini | 80.00 | OpenAI |
| 66 | MiniMax-M3 | 79.55 | MiniMax |
| 67 | Muse Glimmer 30B | 79.26 | Meta |
| 68 | MiMo-V2.5 | 77.78 | Xiaomi |
| 69 | Gemma-4 26B A4B | 77.78 | Google |
| 70 | MiniMax-M2.7 | 76.30 | MiniMax |
| 71 | Mistral Large 3 | 76.30 | Mistral |
| 72 | Qwen3.5 27B | 74.81 | Alibaba |
| 73 | o3-Mini | 74.07 | OpenAI |
| 74 | GPT-5 Nano (Medium) | 74.07 | OpenAI |
| 75 | Qwen3.5 Flash | 74.07 | Alibaba |
| 76 | Qwen-3 235B A22B Thinking | 73.88 | Alibaba |
| 77 | Qwen3.6 35B A3B | 73.13 | Alibaba |
| 78 | Deepseek V3 0324 | 72.59 | DeepSeek-AI |
| 79 | gpt-oss 120B | 71.85 | OpenAI |
| 80 | Qwen3.5 35B A3B | 71.64 | Alibaba |
| 81 | Qwen3.7 Flash | 69.63 | Alibaba |
| 82 | GPT-4.1 Mini | 68.15 | OpenAI |
| 83 | Qwen3.8 27B | 67.91 | Alibaba |
| 84 | Qwen3.6 27B | 66.92 | Alibaba |
| 85 | Claude Haiku 4.5 | 65.93 | Anthropic |
| 86 | Gemma-4 12B | 65.67 | Google |
| 87 | Seed 1.6 | 63.91 | ByteDance |
| 88 | Mistral Medium 3 | 63.70 | Mistral |
| 89 | Mistral Medium 3.1 | 62.22 | Mistral |
| 90 | Qwen3.6 Flash | 62.22 | Alibaba |
| 91 | Mistral Small 4 | 61.48 | Mistral |
| 92 | Mistral Medium 3.5 | 60.00 | Mistral |
| 93 | GLM-4.6V | 59.26 | Z.ai |
| 94 | GPT-5.4 Nano | 56.30 | OpenAI |
| 95 | Qwen-3 235B A22B | 55.56 | Alibaba |
| 96 | Gemma-3 27B | 54.81 | Google |
| 97 | GPT-4.1 Nano | 54.07 | OpenAI |
| 98 | Llama-4 Scout | 54.07 | Meta |
| 99 | Qwen3.5 9B | 51.85 | Alibaba |
| 100 | Command A | 50.37 | Cohere |
| 101 | GLM-4.7 Flash | 46.56 | Z.ai |
| 102 | Gemma-2 27B | 45.93 | Google |
| 103 | Command-R+ August | 42.22 | Cohere |
| 104 | Gemma-4 E2B | 40.74 | Google |
| 105 | Nemotron-3.5 Lightning | 40.30 | NVIDIA |
| 106 | Mistral Small 3 | 40.00 | Mistral |
| 107 | Gemma-3 12B | 39.26 | Google |
| 108 | Nemotron-3 Nano | 38.93 | NVIDIA |
| 109 | Nova 2 Lite | 35.56 | Amazon |
| 110 | Seed 1.6 Flash | 33.83 | ByteDance |
| 111 | Mistral Nemo | 29.63 | Mistral |
| 112 | Phi-4 | 28.89 | Microsoft |
| 113 | Gemma-3 4B | 26.67 | Google |
| 114 | Ministral 3 3B | 23.70 | Mistral |
| 115 | Ministral 3 8B | 22.96 | Mistral |
| 116 | Command R7B | 22.22 | Cohere |
| 117 | Llama-3.2 3B | 21.48 | Meta |
| 118 | Qwen-3 4B | 20.74 | Alibaba |
| 119 | Llama-3.2 1B | 14.07 | Meta |
| 120 | Qwen-3 1.7B | 11.11 | Alibaba |
| 121 | Qwen-3 0.6B | 10.37 | Alibaba |

### Ablation・分析

本論文には、手法の構成要素を外して効果を測る典型的な ablation はない。代わりに、パイプラインと採点の妥当性検証（Section 2.4、2.6）と、ハードウェア tier の割り当て（Appendix D）が分析にあたる。以下に全て記す。

**項目選択の効果 (p.4, p.5, Table A4)**

- **Kiswahili**: 候補 307 問から 150 問へ。目標 150 に一致する。除去された 157 問のうち 85 問は 10 モデル全員が正解で、識別力がない。残りは難易度・識別力・ドメインと学年の広がりで削られた (p.4)。
- **英語**: 377 問から 140 問へ。目標をわずかに下回る。217 問は全モデルが正解したため (p.4)。
- 削減はおおむね一様で、ほとんどのドメイン・学年が 40〜60% を失い、特定の層が不均衡に削られていない。例外は 2 層で、どちらも全体の問題バンクでは項目が少なかった。D7（Pragmatics and Discourse）は 80% を失い、Grade 0 は全て落ち、公開セットには含まれない。それ以外のドメイン・学年は網羅が残る (p.4, p.5)。Kiswahili の選択前後の網羅は Figure 2、英語は Figure A1（いずれも図）(p.5, p.28)。
- **順位の保存**: 両言語とも、全プールと選択後セットでモデルの正解率順位は変わらない（Spearman ρ=1.00、Kendall τ=1.00）。選択後セットは全プールと同じモデルの順序を導く (p.5, Table A4)。
- **パネル依存性（leave-two-out）**: パネル 10 モデルから 2 モデルを除く全組み合わせ（45 通り）で選択を再実行し、選択後セットの各項目が再び選ばれた割合を記録。その平均は英語 0.90、Kiswahili 0.89 で、選択項目はパネル構成の変化に対しおおむね安定 (p.5, Table A4)。

**Table A4: 項目選択と検証の要約**（p.23, Table A4）

| | English | Kiswahili |
|---|---|---|
| Panel (models/providers) | 10/4 | 10/4 |
| Candidate items | 377 | 307 |
| of which scored by the panel | 370 | 298 |
| Excluded (all models correct) | 217 | 85 |
| Selected for review | 140 | 150 |
| Overall retention (of candidates) | 37.1% | 48.9% |
| Retention range, domains | 16.0-71.8% | 20.0-59.0% |
| Retention range, grades | 24.3-54.1% | 0-58.2% |
| Spearman ρ / Kendall τ | 1.00/1.00 | 1.00/1.00 |
| Mean leave-two-out selection frequency | 0.90 | 0.89 |

（注: 項目選択には完全な応答行列が必要なので、いずれかのモデルの多肢選択回答がパースできなかった英語 7 問・Kiswahili 9 問を除外した (p.23, Table A4)。検算: 370+7=377、298+9=307。Kiswahili の学年別保持率の下限 0 は Grade 0 が全て落ちることに対応する。）

**専門家レビュー (p.5, p.6)**

- 項目選択を通った全候補を人間の専門家が読んでから最終セットに入れた。固定ルーブリックで 2 つの判断を分ける。項目自体が妥当か（そのまま採用・編集・修復不能な欠陥なら却下）、独立にメタデータ（ドメイン・学年・SVR ストランド・GEEAP 要素、Table A5）が正しいか (p.5)。
- Kiswahili は逐次 2 回レビュー。教育学の専門家が 150 候補を全て確認し、12 問を落とし 9 問を修正。残った 138 問を、早期リテラシー専門家で Kiswahili の母語話者が確認し、さらに 3 問を落とし 10 問を編集して、最終 135 問となった (p.5, p.6)。
- 英語は 1 回で、教育学の専門家で英語母語話者が 140 候補を確認し、3 問を落とし 7 問を書き直して、最終 137 問 (p.6)。
- 編集・削除には繰り返しのパターンがあった。却下の原因は項目生成の問題で、両言語に共通していた。Kiswahili では冗長性が支配的で、最初のパスでの削除の大半は他で扱われる言語特徴の重複。答えの漏洩（設問文から正解が復元できる）はそれより少ない割合。残りは、両言語で、複数の妥当な答えがある項目と、誤ったものを測る項目（教師の知識でなく言語学の専門性を問う、学校で教えられない内容を扱う）。編集は言語で異なり、英語の修正はほぼ全てメタデータ（主に SVR ストランドか GEEAP 要素の付け替え）、Kiswahili の第 2 パスの編集は主に項目の受理回答集合（expected_answers）に、生成段階が見落とした妥当な回答を追加する内容 (p.6)。

**採点の検証 (p.6, p.7)**

- **ジャッジ間一致**: 3 つの LLM ジャッジの短答応答への一致を、生の対ごとの一致率と Cohen's κ（大半の応答が正解のときに生の一致が膨らむ分を補正）で報告する。対ごとの一致は Kiswahili（97.5〜98.7%、κ 0.944〜0.970）の方が英語（92.8〜96.4%、κ 0.773〜0.897）より高い。3 者完全一致は、判定された短答応答のうち Kiswahili 97.0%、英語 92.1%。残りは 2 対 1 に割れ、多数決で解決 (p.7)。
- **自己選好バイアス**: LLM ジャッジは自分の出力を好む可能性がある（Panickssery et al., 2024）ため、各ジャッジが自社提供元のモデルの応答に甘いかを調べた。甘さ（leniency）は、他の 2 ジャッジが不正解とする項目を正解とすること（他の 2 者が割れた行は除く）。どちらの言語でも採点に意味のある自己選好効果は見られなかった (p.7)。
- **フォールバック率**: 多肢選択でパースに失敗した行を単一ジャッジ（Claude Sonnet 5）で再採点（Prompt A6）。フォールバックが一度も呼ばれなかったモデルは、英語で 90%、Kiswahili で 91%。必要としたモデルのうち高得点のモデルは、正解率が上がるか変わらなかった。回収された回答は通常パースされた回答と同程度に正しい。最小クラスのモデルは得をせず、一部は下がった。回収された回答は大半が誤りだった (p.7)。

| モデル | 言語 | フォールバック前（正解数/採点行） | フォールバック後（正解数/全項目） | 出典 |
|---|---|---|---|---|
| Claude Sonnet 4.5 | 英語 | 92.2%（95/103） | 94.2%（129/137） | (p.7) |
| Claude Sonnet 4.5 | Kiswahili | 78.2%（79/101） | 81.5%（110/135） | (p.7) |
| Kimi K2.5 | 英語 | 97.0%（127/131） | 97.1%（133/137） | (p.7) |
| Qwen3-1.7B | 英語 | 53.6%（52/97） | 48.9%（67/137） | (p.7) |
| Llama-3.2-1B | 英語 | 27.3%（36/132） | 27.0%（37/137） | (p.7) |

（検算: 95/103=92.2%、129/137=94.2%、79/101=78.2%、110/135=81.5%、127/131≈96.95%（本文 97.0%）、133/137=97.1%、52/97=53.6%、67/137=48.9%、36/132=27.3%、37/137=27.0%。いずれも本文と一致。Table A8 の Claude Sonnet 4.5 は 94.16、Table A9 は 81.48、Qwen-3 1.7B は 48.91、Llama-3.2 1B は 27.01 で、フォールバック後の値と整合。）

- **モデルファミリー内の整合性**: 6 つのモデルファミリー（Claude、GPT、Gemini、Gemma、Llama、Qwen）を両言語で確認した。正解率は全体としてモデルサイズと tier に従い、同世代・同 tier の変種（GPT と Qwen の中など）に孤立した逆転があるのみ。これは、モデルサイズに応じて伸びる能力を測っていることと整合する (p.7, Figures A2, A3)。

**ハードウェア tier の割り当て（Appendix D, p.29, p.30）**

- **目的と前提**: 総パラメータ数をメモリ必要量の代理として、各モデルを実行可能な最小のデバイスクラスに分類する。どのモデルも実際にこれらの機器では動かしておらず、要件はすべて推定。tier は「許容できる品質でのデプロイ可能性」を表し、メモリに収まるかだけではない。2 つの前提がさらに限定する。(1) モデルが前面の主タスクで他アプリは閉じている（複数アプリを開いた通常利用は表さない）、(2) tier は量子化デプロイを想定するが、ベンチマークは各モデルの最良の利用可能な精度で実行した (p.29)。
- **3 つのゲート（順に適用）**: 第 1 はデプロイ・アクセス（重みを入手できるか）。クローズドウェイトのモデルは、サイズに関係なくクラウド tier（ベンダー API 経由でしか使えないため）。第 2 はデータの十分性で、パラメータ数が公開されていないオープンウェイトモデルは、既定 tier に割り当てずに比較から除外する。第 3 はハードウェア容量 (p.29)。
- **必要メモリの推定**: 総パラメータ数 × その tier で想定する精度の 1 パラメータあたりバイト数 + 25%。25% は実行時オーバーヘッド・活性化・短〜中コンテキストの KV キャッシュの余裕。KV キャッシュはパラメータ数ではなくコンテキスト長と層数に応じて増えるので、最小モデルには余裕が小さく、最大モデルには余裕が大きい (p.29)。
- **使える割合**: モデルが使えるメモリはデバイス総 RAM の一部で、OS と共有か、アクセラレータ専用かで異なる。モバイル・タブレットは総量の 50%（well-behaved なアプリの上限であり典型値ではない）。ワークステーションは GPU の専用メモリに置くので 85% (p.29)。
- **精度**: モバイル・タブレットは 4 ビット（メモリが限られ、4 ビット量子化が通常のデプロイ手段）。ワークステーションは 8 ビット（メモリが制約でなくなり精度が実際の選択肢になるため、最低品質水準として想定）。クラウドではメモリの制約が小さいので精度が tier を変えない (p.29)。
- **ストレージ**: 割り当てには使わない。各 tier の量子化では、モデルのディスク上サイズは、その機器クラスの空き容量を十分に下回る。モバイル tier の上端で 1.6 GB、タブレット tier の上端で 4.8 GB、ワークステーション tier の上端で 21.8 GB (p.29)。
- **tier 境界**: RAM の値は仕様書上のデバイス総量。4 GB は入門レベルの Android 端末、12 GB はプレミアム端末またはタブレット、32 GB は高性能コンシューマ向けグラフィックスカードのメモリに相当。メモリが唯一の実質的制約なので、割り当てはパラメータ数のしきい値に帰着する。Figure 6 ではモバイルとタブレットをまとめて示す (p.29)。

**Table A10: デプロイクラスで分けるハードウェア tier**（p.30, Table A10）

| Tier | Device RAM | Usable share | Model budget | Precision | Max. params | Indicative device |
|---|---|---|---|---|---|---|
| Mobile | 4GB | 50% | 2.0GB | 4-bit | 3.2B | Entry-level Android, edge device |
| Tablet | 12GB | 50% | 6.0GB | 4-bit | 9.6B | Premium phone, tablet |
| Workstation | 32GB | 85% | 27.2GB | 8-bit | 21.8B | Single high-end consumer GPU |
| Cloud | - | - | unbounded | 8/16-bit | above | Datacentre GPU, multi-GPU server |

（検算: 4GB×0.5=2.0GB、12GB×0.5=6.0GB、32GB×0.85=27.2GB。最大パラメータ数は budget ÷（バイト/パラメータ × 1.25）で、2.0÷(0.5×1.25)=3.2B、6.0÷(0.5×1.25)=9.6B、27.2÷(1×1.25)=21.76≒21.8B となり表と一致。）

- **疎（[[wiki/concepts/mixture-of-experts|MoE]]）モデルの扱い**: 疎モデルは、1 トークンあたりの活性パラメータが少なくても削減しない。ルーターは任意のトークンに任意のエキスパートを選びうるので、モデル全体をメモリに置く必要があり、総パラメータ数が密モデルと同様にメモリを決める。当初は逆を仮定したが、gpt-oss-120b が実践で誤りを示した。このモデルは総パラメータ 117B で、トークンあたり 5.1B が活性なので、後者だけを考えるとタブレット tier になる。しかし公表要件は 80 GB のメモリ内で、ユーザー報告のローカル運用では約 64 GB 必要。4 ビットと 25% の余裕での推定は 73 GB で、公表値に近い。ただしこの一致は部分的に偶然で、余裕はこのサイズのモデルに最も不適切で、モデルのネイティブ形式は 4 ビットをわずかに超えるため、2 つの誤差が部分的に相殺している (p.29, p.30)。
- **クラウド tier の意味**: クラウド tier には 2 種類のモデルが入る（重みを入手できないもの、消費者向けハードには大きすぎるもの）。したがってクラウド tier に属することを、そのモデルが大きいことを意味すると解釈すべきではない (p.30)。

**言語・モデル別の観察（Table A8, A9 からの集計。論文本文の記述ではなく転記表からの観察）**

- 90% 超のモデルは、英語で 119 モデル中 78、Kiswahili で 121 モデル中 39（Table A8 / A9 から集計）。全モデルの単純平均は英語 85.59%、Kiswahili 72.90%（Table A8 / A9 から算出。論文は全モデル平均を報告していない）。
- 最高は英語で 99.27%（Grok-4.6、Qwen3.8 Max、GLM-5.3 が同点の 1〜3 位）、Kiswahili は 97.78%（GPT-5.4 (Medium)）(Table A8, Table A9)。
- 中国系モデル（Alibaba / Z.ai / DeepSeek-AI）の英語と Kiswahili の正解率（Table A8, Table A9 より。順位は各表の # 列で、同点は表の並び順）:

| モデル | 英語 | Kiswahili |
|---|---|---|
| Qwen3.8 Max | 99.27（2 位） | 87.41（48 位） |
| Qwen3.8 2.4T A95B | 98.54（10 位） | 88.15（45 位） |
| Qwen3.8 27B | 96.32（39 位） | 67.91（83 位） |
| Qwen3.7 Max | 98.54（13 位） | 89.63（41 位） |
| Qwen3.7 Flash | 96.35（35 位） | 69.63（81 位） |
| Qwen3.6 Max Preview | 98.54（11 位） | 91.85（27 位） |
| Qwen3.6 27B | 96.30（40 位） | 66.92（84 位） |
| Qwen3.5 27B | 95.62（45 位） | 74.81（72 位） |
| Qwen3.5 9B | 91.73（75 位） | 51.85（99 位） |
| GLM-5.3 | 99.27（3 位） | 85.19（54 位） |
| GLM-5.1 | 98.54（16 位） | 85.93（51 位） |
| GLM-5.2 | （Table A8 に記載なし） | 85.82（53 位） |
| DeepSeek V4 Pro | 98.54（4 位） | 95.56（6 位） |
| DeepSeek V4 Flash | 97.81（20 位） | 95.49（13 位） |
| DeepSeek V3 0324 | 84.67（87 位） | 72.59（78 位） |

### 制約・限界・失敗ケース

論文自身が挙げる限界は 3 つ (p.10, p.11)。

1. **設問の媒体（Medium of the items）**: 設問は英語で書かれ、対象言語について尋ねる。同じ言語での読解・指示追従から言語知識を切り分けるが、対象言語で操作するより易しいタスクなので、同じ内容を対象言語で提示した場合の達成度を過大評価しやすい。フロンティアモデルのほぼ天井のスコアは、英語媒体を部分的に反映している可能性がある。結果は上限として読むべきで、設問を対象言語で書いた版ならおそらく全体で下がる。プログラムによる翻訳の選択肢は残る (p.10)。
2. **構成概念の範囲（Scope of the construct）**: ベンチマークは設計上の検索（retrieval）テストで、モデルが言語事実を保持しているかを確かめるが、教室ツールが求める状況でその事実を適用できるかは確かめない。これが 3 つのベンチマーク（Linguistic Knowledge、Decodability Assessment、Decodable Text Generation）の第 1 段としての位置づけを動機づける。後の 2 つは、学習者がまだ読めない語を特定し、与えられた指導順序のなかで文章を書く、という応用を試す。モデルは本ベンチマークに合格して、どちらかに不合格でありうる。検索は decodable text 生成の必要条件であり十分条件ではなく、フロンティアのほぼ天井のスコアを、最終目標が達成された証拠と読んではならない (p.10)。
3. **推論条件（Inference conditions）**: 全モデルを単一の固定設定で実行し、ランキングを変えうるデコードや推論のパラメータを探索していない。temperature などのサンプリング設定はデフォルトのままで、回答の安定性が設定に敏感な小型モデルで最も影響しうる。出力を点検し、低スコアがパースや回答抽出の失敗による人為的結果でないことを確認したので、報告する差は書式の artifact ではないが、別のデコード設定が小型モデルの正解率を上げる可能性は排除できない。推論努力や拡張思考の予算も、対応する大型モデルで変えていないので、報告された正解率は能力のフロンティアでなく 1 つの動作点を反映する。報告値は 1 つの特定の設定での正解率であり、モデル能力の上限ではない (p.10, p.11)。

その他、本文から読み取れる制約:

- tier ごとの平均は、workstation 4 モデル・mobile + tablet 11 モデルに基づくため参考値 (p.9)。セルごとの正解率は解釈しない (p.10)。
- tier の想定は量子化デプロイだが正解率は最良精度（ほぼ 16 ビット）で測ったので、デバイス上の実際の正解率は図の値より低い (p.10, Figure 6)。
- 公開は各言語 20 問のみで、残りは学習コーパスへの漏洩を抑えるため非公開。完全版は研究者に申請に応じて提供 (p.11)。
- 人間ベースラインは正式には実施していない (p.9)。
- 短答は期待回答リストを厳格に照合するため、リストにない有効な同義語は不正解になりうる。開発中にこの問題を見つけ、Kiswahili の第 2 パスのレビューで受理回答の拡張を行った (p.6, p.7)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 最終設問数 | Kiswahili 135 / 英語 137 | 専門家レビュー後 | (p.1, p.6) |
| 評価モデル数 | Kiswahili 121 / 英語 119 | — | (p.1) |
| 最高正解率（英語） | 99.27% | Grok-4.6・Qwen3.8 Max・GLM-5.3（同点） | (p.26, Table A8) |
| 最高正解率（Kiswahili） | 97.78% | GPT-5.4 (Medium) | (p.27, Table A9) |
| 最低正解率 | 英語 27.01%（Llama-3.2 1B）/ Kiswahili 10.37%（Qwen-3 0.6B） | 全モデル中 | (p.26, Table A8; p.27, Table A9) |
| 価格 $0.10/100 万トークン以下の最良モデル | Qwen3.7 Flash: 英語 96.4%、Kiswahili 69.6% | 入出力 3:1 想定 | (p.7) |
| 10B 未満の上位 2 モデル | Qwen3.5 9B と Gemma-4 E2B: 英語 91.7% / 73.0%、Kiswahili 51.9% / 40.7% | モバイル・タブレット級 | (p.7) |
| tier 平均（クラウド） | 英語 91% / Kiswahili 79%（差 12 pp） | Figure 6 | (p.9) |
| tier 平均（workstation） | 英語 61% / Kiswahili 41%（差 20 pp） | n=4 | (p.9) |
| tier 平均（mobile + tablet） | 英語 47% / Kiswahili 24%（差 23 pp） | n=11 | (p.9) |
| 候補→選択（Kiswahili） | 307→150、全員正解で除外 85 | 保持率 48.9% | (p.4, Table A4) |
| 候補→選択（英語） | 377→140、全員正解で除外 217 | 保持率 37.1% | (p.4, Table A4) |
| 順位保存 | Spearman ρ=1.00、Kendall τ=1.00 | 全プール対選択後セット | (p.5, Table A4) |
| leave-two-out 選択頻度の平均 | 英語 0.90 / Kiswahili 0.89 | 45 回の再実行 | (p.5, Table A4) |
| 専門家レビュー（Kiswahili） | 150→138（12 drop・9 修正）→135（3 drop・10 編集） | 2 段階 | (p.5, p.6) |
| 専門家レビュー（英語） | 140→137（3 drop・7 書き直し） | 1 回 | (p.6) |
| ジャッジ間の対ごとの一致 | Kiswahili 97.5〜98.7%（κ 0.944〜0.970）/ 英語 92.8〜96.4%（κ 0.773〜0.897） | 短答 3 ジャッジ | (p.7) |
| 3 者完全一致 | Kiswahili 97.0% / 英語 92.1% | 短答 | (p.7) |
| フォールバック未使用モデル | 英語 90% / Kiswahili 91% | — | (p.7) |
| 人間（教師）の想定正解率 | 約 80〜90% | 正式測定なし・専門家との議論 | (p.9) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ・DOI（Gough and Tunmer 1986、Lord 1980、Mahowald et al. 2024、Panickssery et al. 2024、Verga et al. 2024、Alvarez-Marinelli et al. 2025、Common Crawl 2026 など）(p.1, p.11, p.12): 研究内容ではない書誌情報のため。
- 資料リスト中の URL・リソース番号・出版年・版数（Table A6, Table A7）: 資料の特定は上のタイトル列挙で足りるため、URL の文字列は転記しない。
- プロンプト本文中の制約値（「9 domains」「K=2」「4 options」「1-3 words」「15 文字」、ルール番号 1〜15）(p.13〜p.21): ルールの内容は本文に要約しており、番号の網羅は付録 A の原文に委ねる。
- 脚注番号・謝辞の人名・図の目盛りやグラフ内の数値（Figure 2〜6、Figure A1〜A3）: 図中の値は OCR 対象外で、主結果は Table A8 / A9 と本文の数値に載る。Figure 6 の個別点の値は読み取らず、tier の平均・n・本文の差のみ採録。
- Table A8 / A9 の全行は上に転記済み。

## What it changes in the wiki

- 評価ベンチマークの構築法の事例として、IRT 着想の項目選択（飽和項目除去・識別力優先・ドメイン×学年の釣り合い・leave-two-out 安定性）を [[wiki/concepts/benchmark-difficulty-measure]] と [[wiki/concepts/llm-benchmark-framework]] に追記する候補。
- 3 提供元の多数決ジャッジ・自己選好バイアスの検査（影響なし）・厳格な短答ジャッジ・フォールバック採点の運用を [[wiki/concepts/llm-as-a-judge]] に追記する候補。
- 低リソース言語（Kiswahili）で小型モデルほど落差が大きいことを [[wiki/concepts/small-language-model]] の限界節に追記する候補。
- 量子化とデプロイ tier（MoE は総パラメータで見積もる、4 ビット +25% 余裕）の考え方を [[wiki/concepts/quantization]] の関連として追記する候補。
- 最新の中国系モデル（Qwen3.5〜3.8、GLM-5.1〜5.3、DeepSeek V4 系）の言語知識の水準: 英語は 98〜99% だが、Kiswahili は同世代で揺れが大きい（Qwen3.8 27B 67.91% が Qwen3.5 27B 74.81% を下回る）。[[wiki/entities/qwen3-5]]、[[wiki/entities/glm-5-2]]、[[wiki/entities/deepseek]]、[[wiki/entities/kimi-k3]] に評価結果として追記する候補。
- DeepSeek V4 系は Kiswahili で 95% 台と上位（V4 Pro 95.56%）で、同一ベンチマーク上の Qwen / GLM との差が目立つ（ただし 1 ベンチマーク・単一設定のため一般化しない）。

## Connections

- [[wiki/entities/glm-5-3]] --- GLM-5.3 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/llm-as-a-judge]]
- [[wiki/concepts/benchmark-difficulty-measure]]
- [[wiki/concepts/llm-benchmark-framework]]
- [[wiki/concepts/llm-evaluation]]
- [[wiki/concepts/small-language-model]]
- [[wiki/concepts/quantization]]
- [[wiki/concepts/benchmark-contamination]]

> Full text: [[raw/papers/The_Linguistic_Knowledge_Benchmark_Do_Language_Models_Know_the_Foundations_of_Early_Grade_Literacy]]
