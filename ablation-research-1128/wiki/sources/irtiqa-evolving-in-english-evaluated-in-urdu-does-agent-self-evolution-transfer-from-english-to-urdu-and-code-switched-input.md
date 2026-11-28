---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/IRTIQA_Evolving_in_English_Evaluated_in_Urdu_Does_Agent_Self_Evolution_Transfer_from_English_to_Urdu_and_Code_Switched_Input.pdf
sidecar: raw/papers/IRTIQA_Evolving_in_English_Evaluated_in_Urdu_Does_Agent_Self_Evolution_Transfer_from_English_to_Urdu_and_Code_Switched_Input.md
tags: [paper, self-evolving-agents, multilingual, code-switching, urdu, benchmark, agent-evaluation]
confidence: high
---

# IRTIQA: Evolving in English, Evaluated in Urdu -- Does Agent Self-Evolution Transfer from English to Urdu and Code-Switched Input?

## Citation

- **タイトル**: IRTIQA: Evolving in English, Evaluated in Urdu -- Does Agent Self-Evolution Transfer from English to Urdu and Code-Switched Input?
- **著者**: Abdullah Hashmat, Usman Naseem（Macquarie University）, Danish Javed, Agha Ali Raza（Lahore University of Management Sciences, パキスタン）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue 記載なし）
- **arXiv**: 2611.34303
- **URL**: https://arxiv.org/abs/2611.34303
- **OCR 取得方式**: layout モード（GLM-OCR + PP-DocLayoutV3）。要直読ページは 0 件で、直読による補正は無し。図 1・3・4・5 は OCR 対象外で、これらの図は主結果の根拠ではない（主結果は Table 1-5 にある）。Table 5 の太字（基盤モデル超え）は OCR で失われている。

## Summary

自己進化エージェントは英語でしか進化・評価されていない。本論文は、英語で自己進化した能力が英語から Urdu（翻訳）と Urdu コードスイッチ（Urdu を文法の骨格、英語を内容語に使う混合）入力へ転移するかを、DROP・SNIPS・[[wiki/entities/appworld|AppWorld]]・SkillsBench の 3 言語条件アラインド版ベンチマーク IRTIQA で調べた (p.1)。Tool-R0（自己対戦 RL）・AgentEvolver（経験誘導 RL）・Autogenesis（プロトコルレベル進化）を、未進化のバックボーンおよび共有 Gemma-4 31B と比較した (p.1, p.5)。進化で能力は上がる（AgentEvolver は AppWorld goal を 0〜2.38% から 20.24〜35.71% へ、Autogenesis は SkillsBench の pass rate を 16.48% から 22.22% へ）(p.6, Table 2; p.7, Table 4) が、英語優位は閉じない（最大で DROP F1 0.26・AppWorld goal 30 ポイント差）(p.1)。28 エントリ中、進化後にギャップが縮んだのは 3 件だけで、縮み幅は最大でも F1 0.007 または goal 0.5 ポイント (p.8, 5.4 節; p.14, Table 13)。共有 Gemma 上では RL 系 2 手法の DROP F1 がベースより下がり、その下げ幅は Urdu のほうが大きい (p.7)。

## Key claims

### 何が新しいか（核心）

- IRTIQA: SNIPS / DROP / AppWorld / SkillsBench の各インスタンスについて、英語原文・人手監査済み Urdu 翻訳・Urdu コードスイッチの 3 条件を、同一の正解（または実行可能なゴール）で揃えたベンチマークを公開する (p.2, p.3)。名称の IRTIQA は Urdu で「進化」「緩やかな上昇」の意（脚注）(p.2)。
- 行列言語（matrix language）制約つきコードスイッチ: Urdu が SOV 語順・動詞活用・接続詞・代名詞・後置詞を担い、英語は固有名詞・定着した借用語・専門語に限る。単なる語彙置換ではない (p.2, p.3)。
- 自己進化フレームワーク 3 種（自己対戦 RL・経験誘導 RL・プロトコルレベル）を、自前のバックボーンと共有バックボーン（Gemma-4 31B）の両方で、未進化ベースと対にして英語→Urdu の転移を測る最初の横断研究（著者の主張）(p.2)。
- 回答型・ドメイン・インテント・難易度別の結果レベル失敗分析と、対応あり有意差検定 (p.2)。
- 位置づけ: 先行の自己進化系（Tool-R0, AgentEvolver, Autogenesis, EvoSkills, ASI-Evolve, InfiAgent）はすべて英語ベンチマークで進化・評価され、翻訳やコードスイッチ入力でのテストは無い（著者の把握）。多言語エージェントベンチ（ToolBench, API-Bank, NexusRaven, BFCL, SkillsBench, AppWorld）と DROP/MMLU/GAIA/GPQA は英語中心で、コードスイッチベンチ（GLUECoS, LinCE）は単発の NLU でツールも自己改善も無い (p.2, p.3)。
- 動機の論理: 閉ループの自己進化では、入力を誤読したモデルが自分で軌跡を検証するため、言語起因の誤りが経験やスキルとして蓄積・強化されうる。ただし本論文は進化中の誤り伝播は測らず、評価時の転移のみを扱う（将来課題）(p.1)。

### 手法

**3.1 データ変種の構築 (p.3)**
- 各ソースインスタンスから英語・Urdu 翻訳・Urdu コードスイッチを作り、同一の正解（DROP は Urdu 文字形も併記）または実行可能ゴールを共有させる。実行系タスクではコードブロック・パス・JSON キー・コマンド・ツールスキーマ・識別子・環境状態は不変。ユーザー向け言語のみを変え、タスク本体を保つ。
- 翻訳器の選定: 保留サブセットで、指示チューニング済み多言語 LLM（GPT-4o-mini・Gemma-4 31B・LLaMA-3 70B）と専用 MT（SeamlessM4T・NLLB・Google Translate）を比較し、人手が流暢性・妥当性・文化的言語的正しさを採点した。Gemma-4 31B が最高で、最終セットの生成に採用した（翻訳品質の交絡を減らすため）。
- 一般プロンプトは自然言語フィールドを翻訳し、答えに必須の構造を保つ。SkillsBench 用テンプレートは追加でコード・パス・JSON・コマンド・識別子・技術リテラルを凍結する（付録 C.1）。
- コードスイッチ: Urdu を文法の行列言語に固定し、英語を内容語位置に限る言語特化プロンプト（付録 C.2）。
- 検証と確定: 注釈者が層化サンプルを意味等価・ラベル正当性・タスク完全性で監査し、頻出誤りに合わせてプロンプトと制約を改訂して再生成する。

**3.2 言語学的制約つきコードスイッチ (p.3)**
- Urdu が SOV 語順・動詞形態・接続詞・代名詞・後置詞を供給し、一般テンプレートでは内容語彙の少なくとも 50〜60% を Urdu に保つ。英語は固有名詞・定着した借用語・専門語に限定。必要なら英語動詞に Urdu 形態を付与する。数字列と英語固有名詞はそのまま残し、答え・意図は導出可能、推論構造は保存される。生成と人手監査に同じ制約を使う。

**3.3 注釈プロトコル (p.3, p.4)**
- 注釈者は各サンプルを英語原文と元の答え／ラベルと独立に比較する。翻訳は流暢性と意味保存を 0〜2 で採点し、タスク完全性は YES/NO。コードスイッチは自然さ（0〜2）と Urdu 文法忠実度（YES/PARTIAL/NO）、同じ完全性基準で判定する。
- 却下: いずれかの得点が 0・完全性不合格・数や実体の変化・理解不能のとき。フラグ: 翻訳で流暢性と意味保存がともに 1、コードスイッチで自然さ 1 かつ文法忠実度 PARTIAL。英語を全く含まない、または動機のない置換で Urdu 文法を無視するコードスイッチ出力も却下。
- 一致度は Gwet の AC1（Gwet, 2008）で測り、最終判定は多数決、同数は却下側に倒す。

**付録 A: 判定ルール・注釈者 (p.12)**
- 判定は却下条件が最優先、次にフラグ条件、残りの有効項目を受理する。翻訳の有効条件は Q1≥1・Q2≥1・Q3=YES。コードスイッチの有効条件は Q1≥1・Q2∈{YES, PARTIAL}・Q3=YES (p.12, Table 7, Table 8)。
- 最終注釈は学部生 4 名（男性 2・女性 2）で、全員が Urdu-英語の流暢なバイリンガルで多言語注釈と Urdu-英語コードスイッチの経験があった。事前に評価基準・採点尺度・保存要件・受理/フラグ/却下の手順を書面で受け、曖昧な事例は判断を強制せずフラグを立てるよう指示された (p.12)。

表（Table 6: 0〜2 尺度のルーブリック）(p.12, Table 6):

| 得点 | 翻訳の流暢性 | 意味保存 | コードスイッチの自然さ |
|---|---|---|---|
| 2 | Natural and fluent | Fully preserved | Realistic bilingual mixing |
| 1 | Understandable but awkward | Minor difference, core intact | Somewhat realistic, minor oddities |
| 0 | Broken or unnatural | Meaning changed/lost | Forced, mechanical, or bad translation |

表の脚注: 翻訳の Q3（完全性）は二値 YES/NO、コードスイッチの Q2（文法忠実度）は YES/PARTIAL/NO、Q3 は翻訳と同じ。

Table 7（翻訳サンプルの判定規則）(p.12, Table 7):

| 判定 | 条件 |
|---|---|
| Accept | Valid かつ (Q1,Q2)≠(1,1) |
| Flag | Q1=1, Q2=1, Q3=YES |
| Reject | Q1=0 または Q2=0 または Q3=NO |

Table 8（コードスイッチサンプルの判定規則）(p.12, Table 8):

| 判定 | 条件 |
|---|---|
| Accept | Valid かつ (Q1,Q2)≠(1,PARTIAL) |
| Flag | Q1=1, Q2=PARTIAL, Q3=YES |
| Reject | Q1=0 または Q2=NO または Q3=NO |

Table 9（タスク別メトリクス）(p.12, Table 9):

| データセット | 指標 | 測るもの |
|---|---|---|
| SNIPS | Accuracy | Intent classification |
| DROP | EM/F1 | Exact match/token overlap |
| SkillsBench | Pass rate | Verifier-confirmed success |
| AppWorld | Reward/Goal | Partial/end-to-end success |

**付録 C: プロンプトテンプレート (p.15, p.16)**
- 翻訳（C.1, DROP/SNIPS/AppWorld の一般フィールド）: 専門翻訳者・注釈スペシャリストとして英語を Urdu に訳す。出力は原則すべて Urdu 文字で、厳格な不変要素以外に英語・ラテン文字を使わない。内容語は音写せず自然な Urdu に訳し、人名・地名・組織名・チーム・ブランド・肩書・イベントは Urdu 文字に音写。通常の数字は東アラビア数字に変換。NLU のインテント/スロットタグ・コード・JSON キー・コマンド・パス・URL・識別子文字列・API/HTML/URL/SQL/HTTP などの計算プロトコルは不変。英語の注釈は付けない。形式的な Urdu で SOV・節末動詞、英語構文をなぞらない。答えに必須の数量・日付・実体・ラベル・論理関係を保つ。返す前にラテン文字が許容された不変要素かを確認し、翻訳のみを返す。ユーザーメッセージは {SOURCE}（未加工フィールド）。
- SkillsBench 用のより厳格なテンプレート: 「ソフトウェア工学タスク記述の技術翻訳者」として始まり、フェンス付き／インラインコード・パス・拡張子・JSON キーと構造・シェルコマンド・関数/クラス/変数名・URL・メール・数値・単位をバイト単位で同一に保つ。翻訳するのは自然言語の段落・箇条書き・説明見出しのみで、Markdown 構造は厳密に保つ。これらの不変規則は一般の数字変換規則に優先し、散文の数字と実行用の技術リテラルの扱いの衝突を避ける (p.15, p.16)。
- コードスイッチ（C.2）: コードスイッチ生成の専門家として、流暢なバイリンガルが書くような自然な Urdu-英語混合に書き直す。Urdu が行列言語（文法・SOV・動詞形態・接続詞・代名詞・後置詞・助詞と内容語の大半）、英語は (a) 固有名詞 (b) 一般的な Urdu 対応語のない専門語 (c) 定着した借用語のみ。標準的な Urdu 対応語がある語は Urdu のまま。英語動詞には Urdu 形態を付け、ローマ字化でなく Urdu 文字を使い、内容語の少なくとも 50〜60% を Urdu に保つ。数字列は原文どおり。固有名詞は音写せず英語のまま。正解・インテント・推論構造・スロット値は導出可能で不変。表面は「英語に Urdu が散らばる」ではなく「Urdu に英語の島が浮かぶ」。後置詞・接続詞・代名詞・疑問語・節末動詞・日付と数字の自然な相対位置を保ち、コードスイッチ後テキストのみを返す (p.15)。
- SkillsBench のコードスイッチ用は同じ行列言語規則を保ち、フェンス／インラインコード・パス・拡張子・JSON・シェルコマンド・関数/クラス/変数名・URL・数値を凍結する。自然言語の散文のみをコードスイッチし、Markdown 書式は不変。実行成功が翻訳された API 名や壊れた機械可読内容に依存しないための制約 (p.15, p.16)。
- 評価・エージェントプロンプト（C.3）: フレームワークのシステムプロンプト・ツール記述・出力制約・検証ロジック・メモリ指示・再試行ポリシー・終了条件は公式 Tool-R0・AgentEvolver・Autogenesis のリリースのまま。条件ごとの置換は整合した自然言語タスクフィールド（英語原文・Urdu 翻訳・Urdu 行列コードスイッチ）のみで、ツールスキーマ・コード・識別子・正解・決定的 verifier・環境状態は条件間で同一。したがって言語効果はツールインターフェースや評価プロンプトの違いから生じえない (p.16)。
- 生成は google/gemma-4-31B-it（スナップショット ec8132485ffec096d09b09d60f8937f032904267）を [[wiki/concepts/vllm|vLLM]] 経由で A100 80GB 2 枚で実行。変換プログラムはデータセットに応じて一般／SkillsBench 用システムテンプレートを切り替え、生のソースフィールドをユーザーメッセージに使う。最終リリースに実行可能なプロンプトファイルを含める (p.16)。

### 実験設定

各進化システムを、同一インターフェース・同一言語条件のもとで未進化バックボーンと比較する。多言語入力は評価時にのみ導入される。公開システムと共有バックボーンの再実行はいずれも英語で進化させている。EN→Urdu の差が英語-Urdu 劣化、翻訳→コードスイッチの差が変換タイプの効果、ペア内の変化が自己進化に伴う利得を表す (p.4)。

**データセット (p.4)**

| データセット | 評価規模 | 指標・備考 | 出典 |
|---|---|---|---|
| SNIPS | 各条件 5,000 インスタンス | インテント精度を評価試行で平均。推測統計用に固定 700 件の対応サブセット（付録 B） | (p.4, 4.1 節; p.13, 付録 B) |
| DROP | 各条件 10,000 インスタンス | EM とトークン単位 F1 | (p.4, 4.1 節) |
| SkillsBench | 全 87 タスク（約 20 の専門ドメイン; Core 6 / Extended 53 / Extreme 28） | 決定的 verifier による試行平均 pass rate（Core/Extended/Extreme 別と全体） | (p.4, 4.1 節; p.16, 付録 D) |
| AppWorld | スプリット全 168 タスク（test_normal） | greedy デコード。Normalized reward（部分進捗）と goal completion（エンドツーエンド成功）。アプリ状態・実体・制約・ツールは条件間で保存 | (p.4, 4.1 節; p.13, 付録 B) |

**評価指標 (p.4)**: 各ベンチマークの標準プロトコルに従う。DROP は元の正解と整合した Urdu 文字版（例: 284 は東アラビア数字でも保存）を保持し、Urdu 文字での回答がスクリプト差で不利にならないようにする。F1 を主指標（部分一致を評価するため）、EM を併記。

**フレームワーク (Figure 2) (p.5)**

| フレームワーク | 何が進化するか | 自己生成シグナル | 重み更新 | ネイティブ基盤 | 共有基盤 | DROP | SNIPS | AppWorld | SkillsBench |
|---|---|---|---|---|---|---|---|---|---|
| Tool-R0（自己対戦 RL） | Generator と solver が共進化しカリキュラム化 | Generator が作ったタスクとラベルが solver に報酬を与える | あり | Qwen-2.5 3B | Gemma-4 31B | ○ | ○ | ○ | - |
| AgentEvolver（経験誘導 RL） | 方策（self-questioning・self-navigating・self-attributing） | 自己提案タスク・再利用軌跡・ステップ単位のクレジット | あり | Qwen-2.5 7B | Gemma-4 31B | ○ | ○ | ○ | - |
| Autogenesis（プロトコルレベル） | プロンプト・ツール・エージェント・メモリをバージョン付きリソースとして | Propose-evaluate-commit とロールバック | なし | Gemini 3.1 Flash Lite | Gemma-4 31B | ○ | ○ | ○ | ○ |

- Tool-R0（Acikgoz et al., 2026）: 外部データなしで学習。タスク生成器とツール利用 solver が対戦し、生成器のタスクは難しくなるが解ける水準を保って自動カリキュラムになる。公開の Qwen-2.5 3B システムを対応するベースモデルと対にする (p.5)。
- AgentEvolver（Zhai et al., 2025）: self-questioning・self-navigating・self-attributing によりタスク生成・経験再利用・軌跡レベルのクレジット割当を行う。Qwen-2.5 7B システムとそのベースを使う (p.5)。
- Autogenesis（Zhang et al., 2026b）: バージョン付きのプロンプト・エージェント・ツール・環境・メモリを propose-evaluate-commit 更新とロールバックで進化させる。Gemini 3.1 Flash Lite 実装を、同一バックボーンで Autogenesis 無しと比較する (p.5)。公式の実装・チェックポイント・インターフェース・評価手順は、対応する限り維持した。
- 共有バックボーン設定: ネイティブ基盤では進化パラダイムとモデルファミリー・規模が交絡するため、3 フレームワークを google/gemma-4-31B-it に再インスタンス化し、それぞれを未進化基盤と比較する。進化はやはり各フレームワークの英語手順のみに依存し、公式ハイパーパラメータを維持。Tool-R0 と AgentEvolver は英語レシピで Gemma の重みを更新し、Autogenesis は重みを変えずプロンプト・ツール・メモリを進化させる。ベースを含む全システムを vLLM で greedy デコード。Gemma-4 31B は翻訳・コードスイッチ変種の生成にも使われたため、この設定では表面形式で有利になりうる (p.5)。
- 実行条件の追加: 公式の英語進化済みリリースは追加の多言語進化なしで評価。DROP/SNIPS はネイティブ基盤で試行平均、共有 Gemma は単一 greedy 実行。SkillsBench は native Gemini で 3 試行平均、shared Gemma は単一 greedy 実行。AppWorld は単一 greedy 実行 (p.13, 付録 B; p.16, 付録 D)。

**共有 Gemma の推論設定 (Table 17) (p.16, Table 17)**

| 設定 | 値 |
|---|---|
| Model | google/gemma-4-31B-it, snapshot ec8132485ffec096d09b09d60f8937f032904267, BF16 base model |
| Evolution | Tool-R0 と AgentEvolver: 英語 RL レシピで重みを更新; Autogenesis: ベース重みの上でプロンプト・ツール・メモリを進化 |
| Evaluation | 進化済みシステムは固定; Urdu 入力での更新なし |
| Temperature | 0（greedy）、全データセット・全フレームワーク |
| DROP | コンテキスト長 / 最大出力トークン 8,192 / 128 |
| SNIPS | 8,192 / 256（Tool-R0）, 128（AgentEvolver） |
| AppWorld | 16,384 / 1,024 per turn, up to 15 turns |

全ベース・進化システムを vLLM（v0.23.0）で提供 (p.16, Table 17)。この設定は SkillsBench・計算資源（学習 GPU 時間）については記載が無い。生成に A100 80GB×2 を使ったことのみ記載 (p.16)。

### 主結果

**5.1.1 Tool-R0（Qwen-2.5 3B）(p.5)**: 選択的な利得。DROP の F1・EM は全条件で上がるが、進化後も英語→翻訳 Urdu で F1 が 0.263 落ちる。SNIPS の総合精度は上がるが、Urdu の個別インテントは悪化するものがある。AppWorld は reward 変化が小さく goal completion は 0 のまま。短い推論・分類には転移するが、長期のアプリ制御に要る計画能力は得られていない。

Table 1: Tool-R0 とそのバックボーン Qwen-2.5 3B（Base）の比較 (p.6, Table 1)

| Dataset | Metric | Variant | Base | Tool-R0 |
|---|---|---|---|---|
| DROP | F1 | EN | 0.305 | 0.453 |
| DROP | F1 | UR-TR | 0.0997 | 0.190 |
| DROP | F1 | UR-CS | 0.1567 | 0.234 |
| DROP | EM | EN | 0.264 | 0.394 |
| DROP | EM | UR-TR | 0.071 | 0.136 |
| DROP | EM | UR-CS | 0.125 | 0.190 |
| SNIPS | Accuracy | EN | 90.71 | 91.70 |
| SNIPS | Accuracy | UR-TR | 70.57 | 72.90 |
| SNIPS | Accuracy | UR-CS | 82.14 | 83.30 |
| AppWorld | Reward | EN | 0.02 | 0.03 |
| AppWorld | Reward | UR-TR | 0.00 | 0.00 |
| AppWorld | Reward | UR-CS | 0.00 | 0.01 |
| AppWorld | Goal | EN | 0 | 0 |
| AppWorld | Goal | UR-TR | 0 | 0 |
| AppWorld | Goal | UR-CS | 0 | 0 |

注: SNIPS 精度と AppWorld goal は百分率。DROP と SNIPS は全実行の試行平均集計、AppWorld は 168 タスクスプリットでの単一 greedy 実行 (p.6, Table 1)。

**5.1.2 AgentEvolver（Qwen-2.5 7B）(p.5, p.6)**: 明確なタスク横断の利得。DROP F1 は英語 +0.100、翻訳 +0.106、コードスイッチ +0.086。SNIPS は翻訳 Urdu で最大（+3.09 ポイント）、英語 +1.70、コードスイッチ +1.46 で、経験再利用と軌跡レベルのクレジット割当の正の転移を示す。AppWorld の goal は英語 2.38%→35.71%、翻訳 0%→20.24%、コードスイッチ 0.6%→24.4%（報酬も並行して上昇。難易度別は Table 18）。ほぼ機能しないバックボーンが、レベル 1・2 のかなりの割合を完遂するエージェントになる。ただし全体で英語が 11〜15 ポイント上回り、レベル 3 は 1 つも完遂できない。

Table 2: AgentEvolver とそのバックボーン Qwen-2.5 7B（Base）の比較 (p.6, Table 2)

| Dataset | Metric | Lang. | Base | AgentEvolver |
|---|---|---|---|---|
| DROP | F1 | EN | 0.4345 | 0.534 |
| DROP | F1 | UR-TR | 0.2337 | 0.340 |
| DROP | F1 | UR-CS | 0.2271 | 0.313 |
| DROP | EM | EN | 0.361 | 0.462 |
| DROP | EM | UR-TR | 0.177 | 0.287 |
| DROP | EM | UR-CS | 0.169 | 0.271 |
| SNIPS | Accuracy | EN | 90.00 | 91.70 |
| SNIPS | Accuracy | UR-TR | 84.71 | 87.80 |
| SNIPS | Accuracy | UR-CS | 91.14 | 92.60 |
| AppWorld | Reward | EN | 0.06 | 0.37 |
| AppWorld | Reward | UR-TR | 0.01 | 0.25 |
| AppWorld | Reward | UR-CS | 0.02 | 0.30 |
| AppWorld | Goal | EN | 2.38 | 35.71 |
| AppWorld | Goal | UR-TR | 0.00 | 20.24 |
| AppWorld | Goal | UR-CS | 0.60 | 24.40 |

注: SNIPS 精度と AppWorld goal は百分率 (p.6, Table 2)。

**5.1.3 Autogenesis（Gemini 3.1 Flash Lite）(p.6)**: すでに強い Gemini ベースを全集計で改善する。DROP F1 の利得は英語 +0.015、翻訳 +0.015、コードスイッチ +0.021 と小さいが一貫し、残る英語-翻訳ギャップ（0.806 対 0.634 F1）より遥かに小さい。両システムとも SNIPS はほぼ天井で言語間に有意差なし。AppWorld goal は 7.73・5.95・7.14 ポイント上がり、reward も全条件で改善。SkillsBench の 3 試行 overall pass rate は EN/UR-TR/UR-CS で 16.48/12.64/14.18% から 22.22/17.24/19.16% へ。Core の利得は全条件で 11 ポイント超、Extreme の pass rate は全条件で 2 倍超。それでも EN-UR-TR の overall ギャップは 4.98 ポイント残り、Extreme の解決率は全言語で 9% 未満。強いバックボーンでも計画上の限界と英語-Urdu ギャップは取り除けない。

Table 3: Autogenesis と対応する Gemini 3.1 Flash Lite ベースラインの比較 (p.7, Table 3)

| Dataset | Metric | EN Gemini base | EN Autogenesis | UR-TR Gemini base | UR-TR Autogenesis | UR-CS Gemini base | UR-CS Autogenesis |
|---|---|---|---|---|---|---|---|
| DROP | F1 | 0.791 | 0.806 | 0.619 | 0.634 | 0.742 | 0.763 |
| DROP | EM | 0.712 | 0.727 | 0.498 | 0.507 | 0.651 | 0.673 |
| SNIPS | Accuracy (%) | 97.70 | 98.33 | 98.00 | 98.67 | 97.80 | 98.33 |
| AppWorld | Reward | 0.710 | 0.783 | 0.660 | 0.731 | 0.640 | 0.706 |
| AppWorld | Goal (%) | 64.29 | 72.02 | 50.00 | 55.95 | 52.98 | 60.12 |

注: 太字は高い方のスコア（OCR では太字位置は判別できない）(p.7, Table 3)。

Table 4: SkillsBench の verifier 確認済み pass rate（難易度別。Core/Extended/Extreme = easy/medium/hard）(p.7, Table 4)

| System | Variant | Core | Extended | Extreme | Overall |
|---|---|---|---|---|---|
| Gemini | EN | 55.56% | 18.87% | 3.57% | 16.48% |
| Gemini | UR-TR | 44.44% | 15.09% | 1.19% | 12.64% |
| Gemini | UR-CS | 50.00% | 16.35% | 2.38% | 14.18% |
| Autogenesis | EN | 66.67% | 24.53% | 8.33% | 22.22% |
| Autogenesis | UR-TR | 55.56% | 19.50% | 4.76% | 17.24% |
| Autogenesis | UR-CS | 61.11% | 21.38% | 5.95% | 19.16% |

注: 87 タスク全部で 3 試行平均。太字は Gemini ベースライン比の改善 (p.7, Table 4)。

**5.2 共有バックボーン対照: Gemma-4 31B (p.6, p.7)**

Table 5: 共有バックボーンの結果。全フレームワークと未進化ベースを Gemma-4 31B 上で比較 (p.6, Table 5)

| System | Lang. | DROP EM | DROP F1 | SNIPS Acc. | AppWorld Reward | AppWorld Goal | Skills. Pass |
|---|---|---|---|---|---|---|---|
| Gemma base | EN | 0.665 | 0.758 | 99.4 | 0.784 | 60.7 | 36.78 |
| Gemma base | UR-TR | 0.321 | 0.610 | 99.3 | 0.655 | 50.0 | 20.69 |
| Gemma base | UR-CS | 0.588 | 0.736 | 99.5 | 0.700 | 49.4 | 24.14 |
| Tool-R0 | EN | 0.504 | 0.658 | 100.0 | 0.849 | 73.2 | - |
| Tool-R0 | UR-TR | 0.342 | 0.496 | 100.0 | 0.759 | 56.5 | - |
| Tool-R0 | UR-CS | 0.413 | 0.567 | 100.0 | 0.687 | 43.5 | - |
| AgentEvolver | EN | 0.470 | 0.633 | 97.0 | 0.827 | 66.7 | - |
| AgentEvolver | UR-TR | 0.220 | 0.425 | 95.0 | 0.749 | 56.5 | - |
| AgentEvolver | UR-CS | 0.340 | 0.502 | 97.0 | 0.698 | 50.0 | - |
| Autogenesis | EN | 0.684 | 0.776 | 100.0 | 0.862 | 70.2 | 42.53 |
| Autogenesis | UR-TR | 0.334 | 0.621 | 100.0 | 0.721 | 56.5 | 24.14 |
| Autogenesis | UR-CS | 0.605 | 0.752 | 100.0 | 0.760 | 56.0 | 28.74 |

注: SNIPS 精度・AppWorld goal・SkillsBench pass rate は百分率、DROP EM/F1 と AppWorld reward は [0,1]。太字はベース超え（OCR で太字位置は判別不能）。単一 greedy 実行・全評価セット。AppWorld の難易度別は Table 18 (p.6, Table 5)。

- ベース Gemma-4 31B はすでに強いが、ネイティブ基盤と同じ英語優位を主要な推論・実行指標で示す。EN-UR-TR ギャップは DROP F1 0.148、AppWorld goal 10.7 ポイント、SkillsBench 16.09 ポイント。SNIPS は精度がほぼ天井（99.3〜99.5%）で有意なギャップなし。したがってギャップは進化の前から存在し、小さな Qwen バックボーンの産物ではない (p.6, p.7)。
- Autogenesis は全集計を改善するが、EN-UR-TR の DROP ギャップを 0.148 から 0.155 へ僅かに広げ、SkillsBench ギャップは 16.09 から 18.39 ポイントへ拡大する (p.7)。
- RL 2 手法（AgentEvolver・Tool-R0）はこの強いバックボーン上で挙動が異なる。AppWorld goal は英語と翻訳 Urdu で上がるが、コードスイッチではベース付近かそれ以下（AgentEvolver 50.0%、Tool-R0 43.5%、ベース 49.4%）。DROP F1 は全条件でベースを下回り、下げ幅は Urdu で大きい。AgentEvolver は英語 -0.125、翻訳 -0.185、コードスイッチ -0.234、Tool-R0 は -0.100、-0.114、-0.169。両 RL レシピは自由形式の回答でなくツール利用軌跡を最適化するため、下落の一部は出力形式のずれかもしれず、RL の共有基盤 DROP スコアは下限として読むよう著者は述べる (p.7)。
- 共有基盤でも DROP と AppWorld は全システムで英語が先行し、SkillsBench は評価した 2 システムとも英語が先行する。Gemma ベースの DROP は翻訳 EM が翻訳 F1 を大きく下回る（0.321 対 0.610）ため、多くの回答が正解と重なるが完全一致しないと解釈でき、DROP のギャップは主に F1 で読む。対応あり有意差検定（付録 B）はネイティブ基盤の実行のみが対象 (p.7)。

### Ablation・分析

本論文はアルゴリズム要素のアブレーションを行わない。代わりに、以下の層別・統計分析がある。

**5.3 横断的失敗分析 (p.7, p.8)**

分析は同一の実行を層別したもので記述的（バックボーン・フレームワークの対を保つ）。

- 回答型（Figure 3, 図は OCR 対象外で本文記載の数値のみ）: Qwen 系は数値が最も弱い。Qwen 2.5 3B は UR-TR の数値で F1 0.067、AgentEvolver は 0.291（自身の翻訳スパン 0.254 より上、日付 0.574 よりは大きく下）。Gemini は数値と日付に強いが、翻訳スパン抽出はベースライン 0.373、Autogenesis 0.395 に落ちる。小さいモデルは量の保持・操作に苦しみ、強いモデルは推論を回復するが自由形式スパンを翻訳された参照に合わせきれない。コードスイッチは Autogenesis のスパン F1 を 0.395 から 0.670 に上げ、残した英語内容が語彙アライメントと回答境界誤りを減らすことを示唆する (p.7)。
- ドメイン（Figure 4）: 単一の話題が言語効果を駆動するわけではなく、History と NFL は全モデルで Urdu 下で低下する。Autogenesis は英語の History と NFL でほぼ同等（0.798 対 0.813）だが、翻訳では History が 0.538 に落ちる一方 NFL は 0.716 を保つ。密な叙述や時間的文脈で歴史的事実が翻訳に敏感になる可能性がある。コードスイッチでは差が縮む（0.715 対 0.805）（図 4 の棒の数値は OCR 対象外）(p.8)。
- インテント（付録 Table 19）: 誤りは重なり合う検索系インテントに集中する。Qwen-2.5 3B は翻訳の SEARCHCREATIVEWORK と SEARCHSCREENINGEVENT で 0.57 と 0.68。Tool-R0 はこれを 0.49 と 0.42 に下げ、翻訳 RATEBOOK も英語 0.97 から 0.49 に落とす。AgentEvolver は頑健で、この 3 インテントの翻訳で 0.77・0.93・0.98。Tool-R0 の SNIPS 総合の利得は、Urdu 入力でインテント境界が最も曖昧な箇所の後退を隠している。Gemini 系は天井近く、残る誤りは SEARCHCREATIVEWORK に集中。本文の 0.77・0.93・0.98 は Table 19 の AgentEvolver 翻訳列（SearchCreativeWork・SearchScreeningEvent・RateBook）と一致する(p.8, p.18)。
- SkillsBench 難易度（Table 4）: 得点は Urdu 入力でも難易度でも下がる。Autogenesis は全スコアを改善し、翻訳 Extreme を 1.19% から 4.76% に上げるが、英語が先行（EN > UR-CS > UR-TR）で Extreme は 9% 未満。自動 verifier なので採点ノイズではなく実際の実行失敗 (p.8)。
- AppWorld 難易度（Figure 5, Table 18）: 難易度で急落。AgentEvolver は英語レベル 1 の 78.9%、レベル 2 の 31.3% を解くが、どの言語でもレベル 3 は 0。Autogenesis は英語レベル 1 で 96.5%、レベル 3 で 42.9% で、翻訳では 78.9% と 31.7%（コードスイッチは 84.2% と 34.9%）に落ちる。Gemini ベースラインも難易度が上がると下がる。全システムで、全難易度で英語が先行するが、難しいタスクほどステップが多いとは限らない (p.8)。

Table 18: AppWorld の難易度別 normalized reward（R.）と goal completion (p.17, Table 18)

| Model | Difficulty | EN R. | EN Goal | UR-TR R. | UR-TR Goal | UR-CS R. | UR-CS Goal |
|---|---|---|---|---|---|---|---|
| **Native model backbones** | | | | | | | |
| AgentEvolver (Qwen-2.5 7B) | 1 | 0.79 | 78.9% | 0.56 | 52.6% | 0.66 | 59.6% |
| AgentEvolver (Qwen-2.5 7B) | 2 | 0.31 | 31.3% | 0.17 | 8.3% | 0.21 | 14.6% |
| AgentEvolver (Qwen-2.5 7B) | 3 | 0.04 | 0.0% | 0.03 | 0.0% | 0.04 | 0.0% |
| Qwen-2.5 7B baseline | 1 | 0.13 | 7.0% | 0.02 | 0.0% | 0.05 | 1.8% |
| Qwen-2.5 7B baseline | 2 | 0.04 | 0.0% | 0.01 | 0.0% | 0.01 | 0.0% |
| Qwen-2.5 7B baseline | 3 | 0.01 | 0.0% | 0.00 | 0.0% | 0.00 | 0.0% |
| Autogenesis (Gemini 3.1 Flash Lite) | 1 | 0.980 | 96.5% | 0.910 | 78.9% | 0.890 | 84.2% |
| Autogenesis (Gemini 3.1 Flash Lite) | 2 | 0.850 | 81.3% | 0.760 | 60.4% | 0.740 | 64.6% |
| Autogenesis (Gemini 3.1 Flash Lite) | 3 | 0.554 | 42.9% | 0.547 | 31.7% | 0.514 | 34.9% |
| Gemini 3.1 Flash Lite baseline | 1 | 0.930 | 89.5% | 0.850 | 71.9% | 0.830 | 77.2% |
| Gemini 3.1 Flash Lite baseline | 2 | 0.760 | 72.9% | 0.690 | 54.2% | 0.670 | 56.3% |
| Gemini 3.1 Flash Lite baseline | 3 | 0.473 | 34.9% | 0.465 | 27.0% | 0.445 | 28.6% |
| **Shared model backbone (Gemma-4 31B)** | | | | | | | |
| Gemma-4 31B baseline | 1 | 0.92 | 86.0% | 0.83 | 73.7% | 0.86 | 73.7% |
| Gemma-4 31B baseline | 2 | 0.81 | 66.7% | 0.69 | 52.1% | 0.72 | 52.1% |
| Gemma-4 31B baseline | 3 | 0.64 | 33.3% | 0.47 | 27.0% | 0.54 | 25.4% |
| Tool-R0 | 1 | 0.95 | 91.2% | 0.92 | 86.0% | 0.84 | 75.4% |
| Tool-R0 | 2 | 0.90 | 81.3% | 0.75 | 54.2% | 0.66 | 33.3% |
| Tool-R0 | 3 | 0.72 | 50.8% | 0.62 | 31.7% | 0.57 | 22.2% |
| AgentEvolver | 1 | 0.94 | 89.5% | 0.92 | 86.0% | 0.91 | 84.2% |
| AgentEvolver | 2 | 0.86 | 64.6% | 0.73 | 52.1% | 0.68 | 43.8% |
| AgentEvolver | 3 | 0.70 | 47.6% | 0.61 | 33.3% | 0.52 | 23.8% |
| Autogenesis | 1 | 0.95 | 91.2% | 0.84 | 78.9% | 0.90 | 82.5% |
| Autogenesis | 2 | 0.89 | 75.0% | 0.74 | 54.2% | 0.75 | 52.1% |
| Autogenesis | 3 | 0.76 | 47.6% | 0.60 | 38.1% | 0.64 | 34.9% |

注: 本文の「全体の AppWorld スコアは難易度別のタスク重み付き平均」(p.16, 付録 D)。Gemma 上の本文要約: レベル 1 は英語 86.0〜91.2% に対し Urdu 73.7〜86.0%、レベル 2 は英語 64.6〜81.3% から Urdu 33.3〜54.2% へ、レベル 3 は 33.3〜50.8% から 22.2〜38.1% へ低下し、難しいタスクでギャップが広がる (p.16)。

Table 19: インテント別 SNIPS 精度（記述的な要約で、全実行のマイクロ精度の非加重分解ではない）(p.18, Table 19)

| Model | Intent | EN | UR-TR | UR-CS |
|---|---|---|---|---|
| Qwen-2.5 3B | AddToPlaylist | 0.98 | 0.94 | 0.98 |
| Qwen-2.5 3B | BookRestaurant | 1.00 | 0.80 | 0.95 |
| Qwen-2.5 3B | GetWeather | 0.96 | 0.56 | 0.96 |
| Qwen-2.5 3B | PlayMusic | 0.97 | 0.72 | 0.95 |
| Qwen-2.5 3B | RateBook | 0.94 | 0.71 | 0.95 |
| Qwen-2.5 3B | SearchCreativeWork | 0.63 | 0.57 | 0.43 |
| Qwen-2.5 3B | SearchScreeningEvent | 0.91 | 0.68 | 0.65 |
| Qwen-2.5 7B | AddToPlaylist | 0.97 | 0.92 | 0.98 |
| Qwen-2.5 7B | BookRestaurant | 1.00 | 0.92 | 0.99 |
| Qwen-2.5 7B | GetWeather | 0.99 | 0.71 | 0.97 |
| Qwen-2.5 7B | PlayMusic | 0.95 | 0.85 | 0.95 |
| Qwen-2.5 7B | RateBook | 0.99 | 0.96 | 0.99 |
| Qwen-2.5 7B | SearchCreativeWork | 0.72 | 0.69 | 0.71 |
| Qwen-2.5 7B | SearchScreeningEvent | 0.87 | 0.90 | 0.81 |
| Tool-R0 (Qwen-2.5 3B) | AddToPlaylist | 0.96 | 0.85 | 0.87 |
| Tool-R0 (Qwen-2.5 3B) | BookRestaurant | 0.99 | 0.81 | 0.97 |
| Tool-R0 (Qwen-2.5 3B) | GetWeather | 0.99 | 0.91 | 0.99 |
| Tool-R0 (Qwen-2.5 3B) | PlayMusic | 0.98 | 0.93 | 0.97 |
| Tool-R0 (Qwen-2.5 3B) | RateBook | 0.97 | 0.49 | 0.90 |
| Tool-R0 (Qwen-2.5 3B) | SearchCreativeWork | 0.69 | 0.49 | 0.54 |
| Tool-R0 (Qwen-2.5 3B) | SearchScreeningEvent | 0.82 | 0.42 | 0.41 |
| AgentEvolver (Qwen-2.5 7B) | AddToPlaylist | 0.98 | 0.95 | 0.99 |
| AgentEvolver (Qwen-2.5 7B) | BookRestaurant | 1.00 | 0.95 | 1.00 |
| AgentEvolver (Qwen-2.5 7B) | GetWeather | 0.99 | 0.82 | 0.98 |
| AgentEvolver (Qwen-2.5 7B) | PlayMusic | 0.97 | 0.90 | 0.96 |
| AgentEvolver (Qwen-2.5 7B) | RateBook | 1.00 | 0.98 | 1.00 |
| AgentEvolver (Qwen-2.5 7B) | SearchCreativeWork | 0.81 | 0.77 | 0.78 |
| AgentEvolver (Qwen-2.5 7B) | SearchScreeningEvent | 0.91 | 0.93 | 0.87 |
| Autogenesis (Gemini 3.1 Flash Lite) | AddToPlaylist | 1.000 | 0.974 | 1.000 |
| Autogenesis (Gemini 3.1 Flash Lite) | BookRestaurant | 1.000 | 1.000 | 1.000 |
| Autogenesis (Gemini 3.1 Flash Lite) | GetWeather | 1.000 | 1.000 | 1.000 |
| Autogenesis (Gemini 3.1 Flash Lite) | PlayMusic | 0.979 | 0.979 | 0.957 |
| Autogenesis (Gemini 3.1 Flash Lite) | RateBook | 1.000 | 1.000 | 1.000 |
| Autogenesis (Gemini 3.1 Flash Lite) | SearchCreativeWork | 0.905 | 0.952 | 0.929 |
| Autogenesis (Gemini 3.1 Flash Lite) | SearchScreeningEvent | 1.000 | 1.000 | 1.000 |
| Gemini baseline | AddToPlaylist | 0.99 | 0.96 | 0.99 |
| Gemini baseline | BookRestaurant | 1.00 | 1.00 | 1.00 |
| Gemini baseline | GetWeather | 1.00 | 0.99 | 1.00 |
| Gemini baseline | PlayMusic | 0.97 | 0.97 | 0.95 |
| Gemini baseline | RateBook | 0.99 | 0.99 | 0.99 |
| Gemini baseline | SearchCreativeWork | 0.88 | 0.93 | 0.91 |
| Gemini baseline | SearchScreeningEvent | 0.99 | 1.00 | 0.99 |

注: 各モデルとも SNIPS の 7 インテントを示す（OCR 表の rowspan は 8 だが行は 7 件）。

**5.4 統計的証拠 (p.8)**: Qwen-2.5 3B と 7B のベースライン、Gemini ベースライン、Autogenesis に対する対応サブセット検定（付録 B）は、ギャップが少数の例に依存しないことを示す。英語-Urdu の有意差は全システムの DROP と Qwen-2.5 7B の AppWorld で見られる。差がほぼ消えるのは SNIPS（天井近い Gemini 系、および Qwen-2.5 7B の EN と UR-CS 間）のみ。これらは言語間のシステム内比較であり、進化がギャップを縮めるかを見るため、付録 Table 13 に各バックボーン比のギャップ変化を示す。値は信頼区間のない集計スコア由来なので記述的に読む。結論として、進化はギャップを同じか大きくする。28 エントリのうち縮むのは 3 件で、縮み幅は F1 0.007 以下または goal 0.5 ポイント以下 (p.8)。

**付録 B 統計検定の詳細 (p.13)**
- 全実行集計の対象: DROP 10,000、SNIPS 5,000、SkillsBench 87 タスク（native Gemini は 3 試行平均、shared Gemma は単一 greedy）、AppWorld 168 の test_normal タスク（単一 greedy）。推測統計は固定の対応サブセット（DROP 1,000・SNIPS 700）で実施し、選ばれた各項目が整合した EN・UR-TR・UR-CS の 3 版を持つ。全実行集計・対応検定サブセット・記述的なインテント／難易度別内訳は異なる報告レベル。
- 検定: 二値結果（EM・インテント精度・合否）は McNemar 検定、連続値（DROP F1 等）は Wilcoxon 符号順位検定。Holm 補正を各システム・データセット・指標の族内の 3 言語対比較に適用し、α=0.05。McNemar の効果量は符号なしの不一致の不均衡 |b-c|/(b+c)（b, c は 2 方向の不一致）。Wilcoxon の効果量は第 1 条件から第 2 条件を引いた符号付き順位双列相関で、UR-TR - UR-CS が負なら UR-CS が高い傾向。両者の符号は比較できない。
- B.1 Qwen-2.5 3B: Holm 補正後、DROP と SNIPS で 3 つの言語対すべてが有意。DROP の英語-Urdu 差は EM・F1 とも大効果。UR-CS は UR-TR より有意に高い（UR-TR - UR-CS の F1 Wilcoxon 効果が負）。ベースが言語シフトとそのシフトの形式の両方に強く敏感。
- B.2 Qwen-2.5 7B: DROP で英語-Urdu ギャップは有意（EM・F1 とも中〜大効果）。UR-TR と UR-CS の差は DROP で有意でなく、大きいモデルは 2 つの Urdu 変換に同程度に影響される。SNIPS は UR-TR を含む比較が有意で、EN と UR-CS は有意差なし（コードスイッチ精度が高い主結果と整合）。
- B.3 ギャップ変化: 各進化システムについて、英語-Urdu ギャップから自身の未進化基盤のギャップを引いた差を、主表の集計から算出。正の値は進化でギャップが広がったことを示す。値は記述的で、ネイティブ AgentEvolver の AppWorld はバックボーンが床にあることを部分的に反映する。
- B.4 Gemini と Autogenesis の DROP: 両者とも英語-Urdu 差が有意。最大の差は EN と UR-TR 間で、EN-UR-CS 効果は小さいが 0.05 水準で有意。UR-TR と UR-CS も両者で有意に異なり、翻訳とコードスイッチを別の評価条件とみなす根拠になる。Autogenesis は絶対性能を上げるが、言語に敏感な根本パターンは取り除かない。
- B.5 Gemini と Autogenesis の SNIPS: どちらにも統計的に有意な言語差なし。効果も 0 に近く、有意差が無いのは検出力不足でなく近い等価性と整合する。
- B.6 Qwen-2.5 7B の AppWorld: 英語が UR-TR と UR-CS の両方より有意に良い。EN-UR-TR の効果が大きく、EN-UR-CS は小さいが有意。UR-TR と UR-CS の差は有意でなく、長期のアプリ操作では両シフトが同程度の困難を生む。
- 解釈: McNemar は 2 方向の不一致が釣り合うかを、Wilcoxon は対応差が 0 中心かを問う。Holm は 3 言語対の族ごとの誤り率を制御する。補正後 p<0.05 は検定の仮定の下で等しい対応性能に反する証拠だが、実用的重要性は効果量と全集合の集計で判断する (p.14)。

Table 10: 注釈者間一致（保持した 4 注釈者で算出）(p.13, Table 10)

| Set | Decision AC1 | Keep vs. reject (agree %/AC1) | Integrity (agree %/AC1) | Q1/Q2 within 1 point |
|---|---|---|---|---|
| SNIPS UR-TR | 0.82 | 92%/0.89 | 96%/0.94 | 99%/97% |
| DROP UR-TR | 0.71 | 88%/0.83 | 93%/0.90 | 97%/96% |
| SkillsBench UR-TR | 0.66 | 84%/0.76 | 90%/0.85 | 95%/92% |
| AppWorld UR-TR | 0.74 | 89%/0.84 | 93%/0.90 | 97%/95% |
| SNIPS UR-CS | 0.68 | 86%/0.78 | 97%/0.95 | 94%/93% |
| DROP UR-CS | 0.63 | 83%/0.72 | 91%/0.86 | 93%/90% |
| SkillsBench UR-CS | 0.61 | 82%/0.70 | 89%/0.83 | 92%/89% |
| AppWorld UR-CS | 0.65 | 84%/0.74 | 91%/0.86 | 93%/91% |

注: AC1 は Gwet (2008) の AC1（Landis and Koch, 1977 の区分で解釈）。Decision AC1 は accept/flag/reject の 3 値判定、Keep は accept または flag、Agree % は生のペア一致、Within 1 point は 0〜2 得点の差が高々 1 の注釈者ペア割合。最終判定は多数決で、同数は却下 (p.13, Table 10)。本文要約: keep-vs-reject と完全性の一致は実質的〜ほぼ完全（AC1 0.70-0.95）、3 値判定の一致は実質的（AC1 0.61-0.82）、コードスイッチは翻訳より一致がやや低く（自然さ判断の主観性）、争いのある項目は残さず除去する (p.12)。

Table 11: Qwen-2.5 3B ベースラインの対応言語比較 (p.14, Table 11)

| Dataset | Comparison | Metric/test | p | Effect | Holm p |
|---|---|---|---|---|---|
| DROP | EN vs. UR-TR | EM/McNemar | 3.903×10^-35 | 0.801 | 1.171×10^-34 |
| DROP | EN vs. UR-TR | F1/Wilcoxon | 1.530×10^-36 | 0.774 | 4.589×10^-36 |
| DROP | EN vs. UR-CS | EM/McNemar | 3.468×10^-22 | 0.685 | 6.936×10^-22 |
| DROP | EN vs. UR-CS | F1/Wilcoxon | 1.159×10^-23 | 0.666 | 2.318×10^-23 |
| DROP | UR-TR vs. UR-CS | EM/McNemar | 2.805×10^-6 | 0.422 | 2.805×10^-6 |
| DROP | UR-TR vs. UR-CS | F1/Wilcoxon | 7.384×10^-7 | -0.393 | 7.384×10^-7 |
| SNIPS | EN vs. UR-TR | Accuracy/McNemar | 4.972×10^-22 | 0.705 | 1.492×10^-21 |
| SNIPS | EN vs. UR-CS | Accuracy/McNemar | 4.902×10^-9 | 0.671 | 5.484×10^-9 |
| SNIPS | UR-TR vs. UR-CS | Accuracy/McNemar | 2.742×10^-9 | 0.448 | 5.484×10^-9 |

Table 12: Qwen-2.5 7B ベースラインの対応言語比較 (p.14, Table 12)

| Dataset | Comparison | Metric/test | p | Effect | Holm p |
|---|---|---|---|---|---|
| DROP | EN vs. UR-TR | EM/McNemar | 5.277×10^-24 | 0.561 | 1.055×10^-23 |
| DROP | EN vs. UR-TR | F1/Wilcoxon | 2.144×10^-28 | 0.566 | 4.289×10^-28 |
| DROP | EN vs. UR-CS | EM/McNemar | 5.140×10^-31 | 0.706 | 1.542×10^-30 |
| DROP | EN vs. UR-CS | F1/Wilcoxon | 1.857×10^-36 | 0.694 | 5.572×10^-36 |
| DROP | UR-TR vs. UR-CS | EM/McNemar | 6.134×10^-1 | 0.042 | 6.134×10^-1 |
| DROP | UR-TR vs. UR-CS | F1/Wilcoxon | 5.892×10^-1 | 0.034 | 5.892×10^-1 |
| SNIPS | EN vs. UR-TR | Accuracy/McNemar | 1.699×10^-8 | 0.624 | 5.096×10^-8 |
| SNIPS | EN vs. UR-CS | Accuracy/McNemar | 2.684×10^-1 | 0.200 | 2.684×10^-1 |
| SNIPS | UR-TR vs. UR-CS | Accuracy/McNemar | 9.772×10^-6 | 0.455 | 1.954×10^-5 |

Table 13: 進化後の英語-Urdu ギャップの変化 Δgap = (EN-UR)_evolved - (EN-UR)_base（TR・CS）。DROP は F1、AppWorld goal と SkillsBench は百分率ポイント。正の値は進化後にギャップが広がったことを示す (p.14, Table 13)

| System | DROP F1 TR | DROP F1 CS | AppWorld Goal TR | AppWorld Goal CS | SkillsBench TR | SkillsBench CS |
|---|---|---|---|---|---|---|
| **Native backbones** | | | | | | |
| Tool-R0 (Qwen-2.5 3B) | +0.058 | +0.071 | 0.0 | 0.0 | - | - |
| AgentEvolver (Qwen-2.5 7B) | -0.007 | +0.014 | +13.1 | +9.5 | - | - |
| Autogenesis (Gemini) | 0.000 | -0.006 | +1.8 | +0.6 | +1.14 | +0.76 |
| **Shared backbone (Gemma-4 31B)** | | | | | | |
| Tool-R0 | +0.014 | +0.069 | +6.0 | +18.4 | - | - |
| AgentEvolver | +0.060 | +0.109 | -0.5 | +5.4 | - | - |
| Autogenesis | +0.007 | +0.002 | +3.0 | +2.9 | +2.30 | +1.15 |

Table 14: Gemini と Autogenesis の DROP 対応サブセット比較 (p.15, Table 14)

| System | Comparison | Metric/test | p | Effect | Holm p |
|---|---|---|---|---|---|
| Gemini baseline | EN vs. UR-TR | EM/McNemar | 2.4×10^-7 | 0.33 | 7.2×10^-7 |
| Gemini baseline | EN vs. UR-TR | F1/Wilcoxon | 6.8×10^-8 | 0.35 | 2.0×10^-7 |
| Gemini baseline | EN vs. UR-CS | EM/McNemar | 0.031 | 0.16 | 0.031 |
| Gemini baseline | EN vs. UR-CS | F1/Wilcoxon | 0.028 | 0.15 | 0.028 |
| Gemini baseline | UR-TR vs. UR-CS | EM/McNemar | 0.004 | 0.20 | 0.008 |
| Gemini baseline | UR-TR vs. UR-CS | F1/Wilcoxon | 0.006 | 0.18 | 0.012 |
| Autogenesis | EN vs. UR-TR | EM/McNemar | 7.0×10^-8 | 0.34 | 2.1×10^-7 |
| Autogenesis | EN vs. UR-TR | F1/Wilcoxon | 2.0×10^-8 | 0.36 | 6.0×10^-8 |
| Autogenesis | EN vs. UR-CS | EM/McNemar | 0.041 | 0.14 | 0.041 |
| Autogenesis | EN vs. UR-CS | F1/Wilcoxon | 0.038 | 0.14 | 0.038 |
| Autogenesis | UR-TR vs. UR-CS | EM/McNemar | 0.005 | 0.18 | 0.010 |
| Autogenesis | UR-TR vs. UR-CS | F1/Wilcoxon | 0.007 | 0.17 | 0.014 |

Table 15: Gemini と Autogenesis の SNIPS 対応言語比較 (p.15, Table 15)

| System | Comparison/test | p | Effect |
|---|---|---|---|
| Gemini baseline | EN vs. UR-TR/McNemar | 0.74 | 0.03 |
| Gemini baseline | EN vs. UR-CS/McNemar | 0.91 | 0.01 |
| Gemini baseline | UR-TR vs. UR-CS/McNemar | 0.83 | 0.02 |
| Autogenesis | EN vs. UR-TR/McNemar | 0.88 | 0.01 |
| Autogenesis | EN vs. UR-CS/McNemar | 1.00 | 0.00 |
| Autogenesis | UR-TR vs. UR-CS/McNemar | 0.89 | 0.01 |

Table 16: Qwen-2.5 7B の AppWorld 対応言語比較 (p.15, Table 16)

| Comparison | Metric/test | p | Effect | Holm p |
|---|---|---|---|---|
| EN vs. UR-TR | Reward/Wilcoxon | 4×10^-4 | 0.40 | 1.2×10^-3 |
| EN vs. UR-CS | Reward/Wilcoxon | 0.018 | 0.25 | 0.036 |
| UR-TR vs. UR-CS | Reward/Wilcoxon | 0.51 | 0.05 | 0.51 |

**6 考察: 論文の主張の整理 (p.9, p.10)**
- 能力向上は言語ギャップを消さない: 自己進化は主に既存の能力を強化し、言語ギャップをほぼ残す。AgentEvolver は Qwen-2.5 7B を動く AppWorld エージェントにするが、DROP ギャップはなお 0.194 F1 で、ベースの値をわずかに下回るだけ。Autogenesis は全集計を改善する一方、AppWorld ギャップを 14.29 から 16.07 ポイント、SkillsBench ギャップを 3.84 から 4.98 ポイントへ広げる。Urdu 性能が高くても言語不変な挙動を意味しない (p.9)。
- バックボーンの選択はギャップを説明しない: 共有 Gemma-4 31B では、ベースと全 3 フレームワークで DROP・AppWorld とも英語が Urdu を上回り、SkillsBench もベースと Autogenesis（評価した 2 システム）で同様。より強いバックボーンは絶対スコアを上げるがギャップを閉じず、英語のみの進化でも閉じない。進化レシピの利得はバックボーン間で異なるため、フレームワークの比較はバックボーン内に限る (p.9)。
- 翻訳とコードスイッチは別のシフト: コードスイッチは翻訳より易しいことが多い（DROP の 3B・Gemini、SNIPS と AppWorld の Qwen 系）。Autogenesis のスパン F1 が翻訳 0.395 からコードスイッチ 0.670 に上がることは、残った英語が実体・インテント・ツール引数を固定し、ツールがリテラル文字列を期待する場面の語彙ミスマッチを減らすことを示唆する。ただし常に成り立つわけではなく、AgentEvolver はコードスイッチの DROP が翻訳よりやや悪く、Gemini の AppWorld reward も同じ傾向。混合は有用な語彙を残す一方で文字種をまたぐ依存を生みうるので、2 条件を 1 つの非英語スコアに潰してはならない。共有基盤では、UR-CS が UR-TR を DROP F1 で上回るのは Gemma 4 システム全て（ベース・Tool-R0・AgentEvolver・Autogenesis）だが、コードスイッチの AppWorld 完遂は全システムで翻訳と同等かそれ以下で、最大差は Tool-R0（56.5% から 43.5%）(p.9)。
- 長いホライズンは転移の限界を露わにする: 言語効果は天井近い SNIPS 分類で最小、DROP・SkillsBench・AppWorld で大きい（パッセージのアライメント・状態追跡・ツール利用・遅延した結果が累積）。SNIPS の誤解は 1 予測に影響するのに対し、AppWorld の初期の誤りは環境を変えて後続の行動を無効にしうる、という仮説を著者は置く。AgentEvolver がレベル 3 を 1 つも完遂できないこと、Autogenesis の Extreme SkillsBench が 9% 未満であることは、誤りの累積と整合するが確立はしない。確立されたのは言語に敏感な転移誤りが残ること。その起源と、進化が強化するかは将来課題。英語の自己進化は、英語-Urdu の格差を縮めるより、タスク性能を引き上げることのほうが確実 (p.9, p.10)。

**7 結論 (p.9)**: 3 フレームワークを未進化バックボーンと比べ、ネイティブ・共有の両設定で評価した。自己進化は推論・多段タスクで言語パリティをもたらさず、能力が増えるかはバックボーン次第。AgentEvolver は近ゼロのバックボーンを AppWorld goal 20-36% に引き上げる。ギャップは残り、コードスイッチは単なる劣化翻訳ではない。共有 Gemma 4 31B では進化前からギャップがあり、RL 2 手法は英語より Urdu で DROP F1 をより下げる。ギャップを閉じるには、英語進化を増やすより対象言語のフィードバックや検証が要るかもしれない、と示唆する。IRTIQA を、全翻訳・コードスイッチのプロンプト、生成スクリプト、評価コードとともに公開する (p.9)。

### 制約・限界・失敗ケース

論文自身が認める限界 (p.9, p.10):
1. Urdu のみ・単一のコードスイッチ設定。他言語・文字種・資源状況への一般化は未検証。
2. 各フレームワークは自前のバックボーンと単一の共有バックボーン（Gemma-4 31B）でのみ評価。1 つのモデルサイズ・ファミリーに限る。Gemma-4 31B は Urdu 変種も生成したため、表面形式への馴染みでスコアが影響されうる。
3. 評価フレームワークは 3 つのみ（自己対戦 RL・経験誘導 RL・プロトコルレベルのリソース進化）。追加の手法で広がりを確認すべき。
4. エージェントは英語でのみ進化し、分析は結果レベル。進化中の誤り伝播や、誤読と検証失敗の切り分けは測っていない。
- 倫理: 注釈者は Urdu-英語に堪能なバイリンガルで、研究目的を説明され、曖昧な事例は判断を強制せずフラグを立てられた。派生変種は元ベンチマークのライセンスに従って公開する (p.10)。
- 本レポート側の読解上の注意（本文の記述に基づく）: ①Table 5 の RL 系 DROP の落ち込みは出力形式のずれの可能性があり、著者自身が下限として読むよう述べる (p.7)。②対応検定はネイティブ基盤のみで、共有 Gemma には適用されていない (p.7)。③Table 13 は信頼区間のない集計由来で記述的（ネイティブ AgentEvolver の AppWorld は基盤が床で、利得の見かけの拡大を含む）(p.8, p.13)。④AppWorld は単一 greedy 実行で、168 タスクでの 1 タスク = 約 0.6 ポイント（Table 18 のパーセントから各難易度は 57・48・63 タスク程度と推定される。これは本レポートの推測で、論文に記載は無い）。⑤SkillsBench の native Tool-R0・AgentEvolver は未評価（Table 5 の "-"）(p.5, p.6)。
- 将来課題 (p.10): 共有バックボーン対照を複数サイズ・ファミリー（フロンティアを含む）に拡張、Urdu・コードスイッチデータ上で直接進化ループを回す、軌跡と verifier 判断に注釈を付け言語起因の誤りが保存・強化されるかを測る、パイプラインを Urdu 以外の類型的に多様な言語へ拡張、科学・推論集約タスクへの評価拡張。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| AppWorld goal (AgentEvolver) | 2.38% → 35.71%（EN）、0.00% → 20.24%（UR-TR）、0.60% → 24.40%（UR-CS） | Qwen-2.5 7B、ネイティブ | (p.6, Table 2) |
| SkillsBench overall (Autogenesis) | 16.48% → 22.22%（EN）、12.64% → 17.24%（UR-TR）、14.18% → 19.16%（UR-CS） | Gemini 3.1 Flash Lite、87 タスク 3 試行平均 | (p.7, Table 4) |
| DROP F1 EN-UR-TR 差（Tool-R0 進化後） | 0.263（0.453 vs 0.190） | Qwen-2.5 3B | (p.6, Table 1) |
| DROP F1 EN-UR-TR 差（Gemma base / Autogenesis） | 0.148 / 0.155 | 共有 Gemma-4 31B | (p.6, Table 5) |
| AppWorld goal EN-UR-TR 差（Gemma base） | 10.7 ポイント（60.7 vs 50.0） | 共有 Gemma-4 31B | (p.6, Table 5) |
| SkillsBench EN-UR-TR 差 | 16.09（base）→ 18.39（Autogenesis） | 共有 Gemma-4 31B | (p.6, Table 5) |
| AppWorld goal EN-UR-CS 差（Tool-R0） | 73.2 vs 43.5（約 30 ポイント） | 共有 Gemma-4 31B | (p.6, Table 5) |
| DROP F1 の RL 後の低下 | AgentEvolver 0.125/0.185/0.234、Tool-R0 0.100/0.114/0.169（EN/UR-TR/UR-CS） | 共有 Gemma-4 31B | (p.7, 5.2 節; p.6, Table 5) |
| ギャップが縮んだエントリ | 28 中 3、最大 F1 0.007 または goal 0.5 ポイント | Table 13 | (p.8, 5.4 節; p.14, Table 13) |
| Autogenesis スパン F1 | 0.395（翻訳）→ 0.670（コードスイッチ） | DROP | (p.7, 5.3 節) |
| AppWorld level-3（AgentEvolver） | 0.0%（全言語） | Qwen-2.5 7B | (p.17, Table 18) |
| 注釈一致 Decision AC1 | 0.61〜0.82 | 8 セット | (p.13, Table 10) |

## 未収録数値と理由

- 著者メール・所属などの識別子、参考文献の年号・ページ番号・arXiv 番号、脚注 URL 内のハッシュ（p.1, p.2, p.3, p.10〜p.11, p.15）: 研究内容ではないため。スナップショットのハッシュは設定として収録済み。
- Figure 3・4・5（p.7, p.8）の棒・線の数値: 図は OCR 対象外。主結果は Table 1-5 にあるため直読は不要と判断。本文が引用した値のみ収録（図内の値は未確認）。
- Figure 1（p.4）: パイプライン概観図で数値なし。
- 「2.3」「4.2」「2.53B」（p.2, p.5）: 節番号と OCR 上の結合（「Qwen 2.5 3B」の誤結合）で、数値データではない。
- arXiv ID「2611.34303」: 論文本文には無く、取得元 URL（依頼側確定）由来。
- 脚注の区切り・節番号・表番号・ステップ数等の整数（"Section 4.3" 等）: 構造上の番号で数値データではない。

## What it changes in the wiki

- [[wiki/concepts/self-evolving-agents]]: 評価が英語に偏る点への反証的データ。英語自己進化の利得は言語ギャップを縮めない（28 中 3 のみ縮小）。Tool-R0・AgentEvolver・Autogenesis の比較値を追記する候補。
- [[wiki/concepts/agent-evaluation]]: 言語条件を揃えた 3 変種ベンチマークの設計（同一正解・同一 verifier・翻訳とコードスイッチを別条件として扱う）。
- 新規 concepts 候補: code-switching evaluation（行列言語制約つき生成と注釈プロトコル）、multilingual-agent-evaluation。
- 中華系モデル（Qwen3.8・GLM-5.3・DeepSeek-V4.1）に直接の知見は無い。使用バックボーンは Qwen-2.5 3B/7B・Gemini 3.1 Flash Lite・Gemma-4 31B。AgentEvolver・Tool-R0 が Qwen-2.5 系を RL で進化させる点は、Qwen 系 RL 学習の参照事例になりうる。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/self-evolving-agents]]
- [[wiki/concepts/agent-evaluation]]

> Full text: [[raw/papers/IRTIQA_Evolving_in_English_Evaluated_in_Urdu_Does_Agent_Self_Evolution_Transfer_from_English_to_Urdu_and_Code_Switched_Input]]
