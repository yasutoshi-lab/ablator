---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Sage_Med_Scaling_Medical_Multimodal_Intelligence.pdf
sidecar: raw/papers/Sage_Med_Scaling_Medical_Multimodal_Intelligence.md
tags: [paper, medical-mllm, vlm, scaling, data-curation, sft, rl, grpo, benchmark]
confidence: high
---

# Sage-Med: Scaling Medical Multimodal Intelligence

## Citation

- **タイトル**: Sage-Med: Scaling Medical Multimodal Intelligence
- **著者**: Sage-Med Team（Shanghai Artificial Intelligence Laboratory。コア貢献者は Ming Hu、Cheng Tang、Wei Li（同等貢献）、プロジェクトリードは Junjun He と Yirong Chen。ほか contributors・Clinical Committee・Advisory Committee 多数。所属は上海 AI Lab、上海交通大学、Westlake University、Monash University、UCL、香港大学、スタンフォード大学、オックスフォード大学ほか）(p.1, p.17-18)
- **発表**: 2026-11 / arXiv プレプリント（技術レポート）。成果物リンクとして Website・GitHub・HuggingFace・Leaderboard を掲げる(p.1)
- **arXiv**: 2611.34575
- **URL**: https://arxiv.org/abs/2611.34575
- **取得・OCR 方式**: OCR は GLM-OCR（layout モード、[[wiki/concepts/vllm|vLLM]]）で取得した全 101 ページ。表は HTML 表で出力される。
- **直読で補正した箇所**: 巨大表 Table 1(p.40-41)・Table 2(p.42)・Table 4-9(p.44-58)は OCR が truncated／繰り返しループになっており、また小数の読み誤りがあったため、PDF 原本の機械抽出（pdftotext の語座標＋フォント情報で太字・内部の罫線で下線を判定）とページ画像で再構成して全行を転記した（例: p.40 Qwen3-VL-Instruct-235B-A22B の MMMU Pro-Med 4-opt. は OCR 0.6450 → 原本 0.4650、p.40 InternVL3.5-30B-A3B の MMMU-Med val は OCR 0.6000 → 原本 0.6600）。p.86-87 の qualitative 図中のボックス座標・IoU も原本の文字層で補正した（例: p.86 の GT ボックス OCR「[592,304,815 580]」→ 原本 [592,304,815,589]、Claude-Opus-4.6 の IoU 0.18 を OCR は 0.26 側に混在）。

## Summary

- 医療 MLLM を「どうスケールさせるか」を実証する技術レポート。35B 総パラメータ・3B 活性の MoE モデル Sage-Med-Preview を、Intern-S2-Preview から初期化し、候補レコード 322.7M 件（マルチモーダル 233.8M・テキスト 88.9M）から段階別 6 ステップのキュレーションを経て、医療 pretraining（継続事前学習 83.8M 件＋mid-training 28.1M 件）→ 3 段階の SFT（6.1M / 9.6M / 6.2M 件）→ 適応的 RL（GRPO、約 298K 件）で学習した(p.1, p.5-7, Table S11)。
- 77 モデル（OSS 68・プロプライエタリ 9）・74 ベンチマーク（公開 61・非公開 13、238 タスク、40 超のモダリティ）で評価した。既存の医療 MLLM は一般 MLLM に及ばず（45 コア公開ベンチ中 43 で劣後）、モデルを大きくしても伸びるのは主にテキスト能力で画像知覚は伸びにくく、reasoning モードにも知覚改善効果が見られないという構造的ボトルネックを報告する(p.9-10)。
- 公開マルチモーダル 31 ベンチの平均は 58.26%。基盤の Intern-S2-Preview の 52.24%、OSS 医療モデル Hulu-Med-235B-A22B の 50.99% を上回る(p.1)。非公開マルチセンター評価（9 タスク 11 スコア）では 57.72% で、GPT-6.2-Sol の 51.24% を上回る(p.12)。
- 学習分析は 20 ベンチのマクロ平均で行われ、情報密度とモダリティバランスを整えた 30M 件の絞り込み CPT が全量 CPT を 1.56 pt 上回る（62.82 対 61.26）、SFT2→SFT3→RL で 61.45→62.02→63.03 と段階的に伸びる、といった結果を示す(p.14)。複雑な医療推論と多段階の臨床ワークフローには課題が残ると自ら述べる(p.1, p.15)。

## Key claims

### 何が新しいか（核心）

論文が挙げる貢献は 3 点である(p.3)。

1. **スケーラブルな医療データキュレーション**: 公開データセット 200 超、生物医学文献由来 120M 件超（原文書 25M 件）、非公開資源 100 超から 322.7M 件の「段階別候補レコード」を構築し、PT 用 232.8M・SFT 用 87.4M・RL 用 2.5M に分けて、それぞれ別の 6 ステップ経路で絞り込む。絞り込み後の保持プールは PT 約 93.8M・SFT 約 69.6M・RL 約 0.3M 件で、51 の細分モダリティ・31 の解剖学カテゴリに及ぶ(p.3-5)。
2. **段階的な医療マルチモーダル[[wiki/concepts/alignment|アライメント]]**: 継続事前学習 83.8M 件と task 指向の mid-training 28.1M 件、3 段階の SFT、方策条件付き難易度サンプリングと独立参照リプレイを組み合わせた適応的 RL。専門化の間も汎用データを維持する(p.3)。
3. **包括的評価**: 77 モデル × 238 タスクを統一分割・標準化スコアリングで評価し、14 病院・機関提供の非公開マルチセンター 13 ベンチも含める(p.3)。

既存手法との差分として論文が強調するのは、(a) スケーリングの焦点をパラメータ数や生データ量ではなく、教師信号の質・モダリティ配分・学習カリキュラムに置いたこと、(b) 評価を通じて「サイズ拡大も reasoning モードも画像知覚のギャップを埋めない」ことを実証したこと、(c) 学習ログに基づく設計知見（絞り込み CPT、SFT 段階の効果、初期化モデルの効果、テキスト比率と短答比率の最適点）を提示したこと、である(p.14-16)。

### 手法

#### 全体構成

Sage-Med は 35B パラメータ・3B 活性のモデル Intern-S2-Preview（科学向けマルチモーダル基盤モデル）から初期化される(p.5)。学習は「医療適応（継続事前学習＋mid-training）」→「段階的 SFT（3 段階）」→「適応的 RL」の順で、重心を医療知識と視覚-意味の整合から、指示追従、報酬に導かれた方策の洗練へと移していく(p.5, Fig. 2c, p.27)。論文は MoE の専門家数・層数・ビジョンエンコーダなど、アーキテクチャの詳細は本文に記載していない（初期化元のモデルに依拠する）。

#### データ収集と出典の整理（2.1.1, S1.1-S1.2）

- **ソース統合**: PDF 文書・Web ページは MinerU で本文と図を抽出する。既存のマルチモーダルデータは、メディア参照と画像-テキスト対応を検査し、メタデータを正規化して元の注釈と出典文脈を保つ。テキスト単独データやタスク指向データは、参照・出典リンク・教師ターゲットを保持して整理する(p.3-4)。
- **根拠連結型の整理**: 抽出した図は元の凡例・本文中の言及・周辺文章と結びつけ、データセット由来のレコードは付随テキスト・注釈・出典文脈を保つ。これにより (1) 使える教師をそのまま保持、(2) 不十分な記述・応答を改良、(3) 出典で支えられる追加タスクを合成、の 3 操作を行う(p.4)。生成した記述や回答は独立した参照とはみなさず、あくまで学習ターゲット候補として扱う(p.60)。
- **教師信号の 4 グループ**: 画像記述、質問応答・推論、レポート生成、視覚グラウンディング。レポートは病歴・所見・印象などの節構造を保ち、グラウンディングは適切な局所化参照や注釈を必須とする（器官名の言及だけではボックスやマスクを定義できないとする）(p.4, p.60)。
- **候補レコードの定義**: 候補レコードは「想定する段階ファミリー（PT/SFT/RL）で索引付けされた学習項目」で、1 つのソース項目が複数タスク・複数段階の候補になり得る。総数 322.7M は段階ファミリーを横断した合計で、グローバルに重複除去した規模ではない(p.59)。

#### 候補在庫と保持プール(Table S1, Table S2)

以下は p.59 の値。Table S1 の保持レコード数は図 3c と整合する「例示的な推定値」で、トークン量は絞り込み後のプールのものであり、累積の学習露出ではない。

| ファミリー | 候補（M） | マルチモーダル（M） | テキストのみ（M） | 保持（M） | トークン（B） |
|---|---|---|---|---|---|
| PT | 232.8 | 218.9 | 13.9 | ≈93.8 | 180 |
| SFT | 87.4 | 12.9 | 74.5 | ≈69.6 | 45 |
| RL | 2.5 | 2.0 | 0.5 | ≈0.3 | 1.3 |
| 候補合計 | 322.7 | 233.8 | 88.9 | — | — |

（p.59, Table S1。マルチモーダル/テキストの割合は図 3b で PT 94.0%/6.0%、SFT 14.8%/85.2%、RL 80.0%/20.0%(p.28)。公開/非公開の由来比率は PT が 91.2%/8.8%、SFT が 55.7%/44.3%(p.59)。）

6 ステップ経路に沿った各段階後の件数（百万件、例示的な推定値）は次のとおり(p.59, Table S2)。図 3c(p.28)には各段階の除外数が併記されている。

| ファミリー | Input | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---|---|---|---|---|---|---|
| PT | 232.8 | 227.8 | 108.2 | 103.2 | 98.2 | 94.2 | 93.8 |
| SFT | 87.4 | 84.0 | 80.4 | 76.2 | 72.8 | 71.2 | 69.6 |
| RL | 2.5 | 2.4 | 2.1 | 1.7 | 1.2 | 0.8 | 0.3 |

図 3c が示す各段階の除外数（百万件）: PT は S1 ≈5.0、S2 ≈119.6、S3 ≈5.0、S4 ≈5.0、S5 ≈4.0、S6 ≈0.4。SFT は S1 ≈3.4、S2 ≈3.6、S3 ≈4.2、S4 ≈3.4、S5 ≈1.6、S6 ≈1.6。RL は S1 ≈0.1、S2 ≈0.3、S3 ≈0.4、S4 ≈0.5、S5 ≈0.4、S6 ≈0.55(p.28, Fig. 3c)。PT の最大の絞り込みは S2（医療内容の選択）で、232.8M のうち約 119.6M を除外する。

#### 事前学習用キュレーション経路（2.1.2, S1.3, Table S4）

6 ステップ(p.4, p.61)。テキスト単独レコードは該当するテキスト検査のみを受け、画像依存の評価は飛ばす。

| 段階 | 操作 | 内容 |
|---|---|---|
| S1 | 視覚・テキストの使用可否 | メディアのアクセス性・可読性、必要なテキストの有無、レコード欄の完全性を検査し、読めない入力や意図する教師を支えられないものを除外する。詳細な画質評価ではなく基本的な使用可否の判定。 |
| S2 | 医療内容の選択 | テキスト・視覚内容・出典文脈から、医療・生物医学の学習に関連するかを判定する。アクセスできても領域外の内容は除く。出典の素性だけではレコード単位の関連性を保証しない。 |
| S3 | 重複除去 | テキストの重複・準重複は MinHash ベースの照合、画像の重複は差分ハッシュ（dHash）で検出する。候補一致は画像・ターゲット・出典リンクの文脈で比較し、異なる証拠に支えられた正当なタスクは区別する。 |
| S4 | 画像-テキスト整合 | 対応する記述を、画像・元の注釈や凡例・リンクされた本文と突き合わせ、取り違え・矛盾・根拠のない主張を特定する。整合するものは保持し、修正可能な欠陥と、信頼できる根拠のない不一致を区別する。 |
| S5 | キャプション書き換えと再検査 | 不完全・反復的・整合の弱い記述を、画像と出典の証拠を使って改良する。十分な記述はそのまま残す。改良後は完全性・医学的妥当性・証拠との整合を再評価し、未解決の矛盾は除外する。 |
| S6 | 画質評価 | モダリティに応じた基準で鮮明さ・露出・コントラスト・ノイズ・アーチファクトを評価し、劣化が信頼できる判読を妨げる画像を除外する。珍しい病変外観を低画質と同一視しない。 |

重複検出の補足(p.61): テキストの重複候補検索には MinHash と局所性鋭敏ハッシュ（LSH）を使い、トークン／シングル集合の Jaccard 類似度で確認する。画像は差分ハッシュのハミング距離で補完する。これらは重複「候補」の信号にとどまり、教師の同一性は定めない（例: 同じ質問文が別の画像と対になっていても重複ではなく、同じ画像が複数の有効なターゲットを支え得る）。

キャプション改良(p.61): Qwen-VL-2.5-235B に画像・元の凡例・リンクされた本文を与え、自己完結した記述へ書き換える。観察と、出典文で支えられる解釈の区別を保つ。文脈は解剖学的参照の解決やパネルの説明には使えるが、根拠のない所見を正当化するためには使わない。5 点尺度の審査は、言語的完全性・反復・医学的妥当性・画像-テキスト整合・証拠の裏づけを見る。短いだけでは書き換えの理由にしない。多パネル図ではパネル単位の記述を、視覚入力と出典文脈が支える場合のみ残す。再検査では、流暢になっただけでは受け入れない。

#### SFT 用キュレーション経路（2.1.2, S1.4, Table S5）

87.4M の候補から約 69.6M を保持(p.4-5, p.62)。

| 段階 | 操作 | 内容 |
|---|---|---|
| S1 | ルールベース選別 | 必須欄・会話の役割と構造・有効なメディア参照・空でないアシスタント応答を検査し、不正・不完全なものを除く。 |
| S2 | 重複除去 | タスク内容と入力に基づき、重複する指示-応答を除く。ただし、画像条件付きの別タスクや有効なターゲットが異なる例は残す。 |
| S3 | LLM 支援の品質スコアリング | Qwen-2.5-235B が医学的正確性・指示との関連・完全性・論理的一貫性・証拠の裏づけを 5 点尺度で採点し、主分岐では 3 以上を要求する。他分岐には出典別の受理規則を適用する。 |
| S4 | 長さ・形式検査 | タスクに対する応答長と、期待される回答表現・会話形式・構造化出力欄を検査する。簡潔な回答は必要内容に照らして評価し、一律の最小長は課さない。 |
| S5 | タスク・推論の検証 | 直接回答は参照ターゲットと、構造化出力は必須欄と、画像に基づく主張は視覚証拠や注釈と照合する。明示的な推論は結論との整合と中間主張の裏づけを確認し、未解決の実質的誤りは棄却する。 |
| S6 | 保持プールの統合 | 出典別・タスク別の分岐の出力を共通の指示プールに統合する。カリキュラム固有のサンプリングとリプレイ配分は学習段階の選択へ回す。 |

品質評価の解釈(p.62): 評価ルーブリックは、医学的に誤った記述・矛盾・根拠のない主張・不完全な回答・主題外の応答・欠陥のあるマルチモーダル教師を対象とする。スコア 1 は使用不可または医学的に誤った教師、3 は軽微な欠陥のある使える教師、5 は強く完全な教師を指す。閾値を通過してもその後の形式・タスク検証を免除しない。スコアが欠落・解析不能な場合は受理扱いにしない。タスクの難しさ・専門性・推論の有無は正しさとは別に扱い、難しい・詳細だという理由だけで高品質とはみなさない。タスク依存の出力検証では、選択肢ラベルや器官名だけでも完全な回答になり得る一方、レポートや説明は十分な内容を要する。正しい結論があっても、捏造された中間観察や矛盾した裏づけで埋め合わせられない(p.62-63)。

#### RL 用キュレーション経路（2.1.2, S1.5, Table S6-S8）

2.5M の候補から約 0.3M を保持(p.5, p.63)。参照検証で「何が裏づけられた回答か」を先に確立してから、モデル性能で難易度を推定する。以下は方策更新や適応サンプリングを含まない、オフラインのデータ準備と初期ルーティングである。

| 段階 | 操作 | 内容 |
|---|---|---|
| S1 | プロンプト・スキーマ検査 | プロンプト・必須入力・回答仕様・参照欄が有効なタスクを構成するか検査し、不完全な仕様を除く。 |
| S2 | タスク類型付け | 出力に応じてタスクファミリーと評価器を割り当てる（閉形式・自由記述・空間）。参照と出力形式が適切な評価手続きを支えるものを保持する。 |
| S3 | 参照検証 | 参照ターゲットを元の注釈や出典の証拠と照合し、回答表現・数値の単位・空間参照の規約を解決する。正しさや根拠を確立できないターゲットは除外する。 |
| S4 | ブラインドロールアウト・タスク評価 | 参照を伏せたままタスク入力で応答をサンプルし、割り当てた検証器で評価する。閉形式の分岐では 1 プロンプトにつき 8 応答で成功率を推定する。 |
| S5 | 難易度ベースのルーティング | 閉形式で 8 回中 2〜6 回正解のプロンプトを優先し、それ以外の成功率グループは拡張選択・レビュー・能力維持へ回す(Table S8)。失敗を自動的に有用な難問の証拠とは扱わない。 |
| S6 | 意味検査・リプレイのルーティング | 参照結論・裏づけとの整合（矛盾・根拠のない推論を含む）を評価し、グラウンディングでは空間検証を保つ。適格なレコードを RL のタスクファミリーか教師ありリプレイに割り当て、未解決の不整合は除外する。 |

**タスク別の参照検証(Table S7)**(p.64): 評価器は出力種別に応じて選ばれ、全応答への完全一致は使わない。

| 出力種別 | 参照・応答の検査 |
|---|---|
| 閉形式選択 | 選択肢集合と参照ラベルを検証し、選ばれた回答を解析してターゲットと比較する。 |
| 数値回答 | 参照の量と単位を確認し、等価な表現を正規化して、タスクの数値許容幅を適用する。 |
| エンティティ集合 | 参照エンティティと命名規約を確認し、正規化したエンティティを注釈ターゲット集合と比較する。 |
| 構造化出力 | スキーマと必須欄を検証し、欄の内容を参照値と比較する（形式が正しいだけでは正解としない）。 |
| 臨床推論 | 参照結論と裏づけを確認し、生成された結論と中間主張が互いに整合し支えられているかを評価する。 |
| 医療レポート | 臨床的に重要な所見・解剖学的部位・左右・否定を、参照と出典証拠に照らして比較する。 |
| 空間グラウンディング | 空間注釈と座標規約を検証し、予測位置をタスクごとの空間指標でターゲットと比較する。 |

数値許容幅と空間一致の指標はタスク固有とされる(p.64)。

**ブラインドロールアウトと難易度推定**(p.63-64): 回答する方策は入力 $x_i$（画像と選択肢を含む）を受け取り、参照ターゲット $r_i$ は評価器のみに与える。閉形式分岐では 8 個のサンプル応答 $\hat y_{ij}\sim\pi_\theta(\cdot|x_i)$ をタスク別の 2 値正誤関数 $V_i$ で評価し、$k_i=\sum_{j=1}^{8}V_i(\hat y_{ij},r_i)$、難易度推定を $\hat d_i = 1-k_i/8$ とする（式 (1)）。この推定は臨床的な内在的複雑さではなく、評価対象の方策とデコード手続きに対する相対的難しさを表す。

**難易度ベースのルーティング(Table S8)**(p.64):

| 正解数 | ルーティング | 解釈 |
|---|---|---|
| 2 ≤ k_i ≤ 6 | 主な学習候補 | 評価した方策にとって成功が可能だが不安定。 |
| k_i ∈ {1, 7} | 拡張候補 | 主要な難易度区間の外だが、さらなる選択のために保持。 |
| k_i = 0 | レビュー | 参照の妥当性・曖昧さ・能力限界を確認してから利用。 |
| k_i = 8 | 能力維持 | 難易度主導の学習ではなく、既に示した能力の維持のために検討。 |

これらのグループはオフライン選択の指針で、RL 最適化中のサンプリング比率を定めるものではない(p.64)。8 応答・離散境界の規則は閉形式分岐に適用され、自由記述とグラウンディングはタスクに応じた評価手続きを保つ。最終の意味検査では、説明的応答について「裏づけられた結論」と「表面的に正しいが矛盾した・根拠のない推論を伴う回答」を区別し、レポートでは臨床的に重要な内容（否定・解剖学的特異性）を重視し、グラウンディングでは意味的一致が空間検証の代わりにならない(p.64-65)。

#### データのカバレッジ（2.1.2 末尾, S1.6, Table S9-S10）

注釈付き画像参照サブセットを対象とした分析で、数える単位は記録ごとのラベル付き画像インスタンス（記録間の画像重複除去なし）。したがってこの分布は全 322.7M 件の候補やユニークな患者・検査の分布ではない。Unknown と Other はモダリティ・解剖学で別々に除外するため、分母が異なる(p.65)。51 の細分モダリティ→15 カテゴリ、31 の解剖学ラベル→10 カテゴリへの運用上のグルーピングで、医学的分類標準の提案ではない(p.65)。

**Table S9 モダリティ分布**（Unknown 4.10% と Other 10.40% を除外し、残りを 100% に再正規化。n は割り当てられた細分ラベル数）(p.65):

| Modality group | n | Share(%) | Fine-grained labels |
|---|---|---|---|
| Pathology | 4 | 24.67 | WSI; Pathology; IHC; Cytology |
| MRI | 1 | 23.29 | MRI |
| CT | 2 | 23.03 | CT; Endodontic-CBCT |
| X-ray | 6 | 8.42 | XR; CR; DX; DXA; Mammography; PanoramicXR |
| Clinical photography | 3 | 6.25 | ClinicalPhoto; ClinicalSkinPhoto; Photo |
| Endoscopy | 10 | 3.29 | Endoscopy; Arthroscopy; Bronchoscopy; CapsuleEndoscopy; Colonoscopy; Colposcopy; Cystoscopy; ERCP; Gastroscopy; Laryngoscopy |
| Ultrasound | 1 | 3.07 | Ultrasound |
| RCM | 1 | 1.55 | RCM |
| Dermoscopy | 1 | 1.50 | Dermoscopy |
| Nuclear medicine | 5 | 1.28 | NM; PET; PET-CT; PET-MRI; SPECT |
| Non-OCT ophthalmic imaging and tests | 7 | 1.23 | Fundus; FundusPhoto; FFA; ICGA; SlitLamp; Corneal-Topo; VisualField |
| Angiography | 3 | 1.17 | Angiography; DSA; Fluoroscopy |
| OCT | 4 | 0.81 | OCT; OCT-Eye; OCT-Skin; OCTA-Eye |
| Electrophysiology | 2 | 0.34 | ECG; EEG |
| Thermography | 1 | 0.10 | Thermography |
| Total | 51 | 100.00 | 15 modality groups |

**Table S10 解剖学分布**（Unknown 1.65% と Other 10.41% を除外して再正規化。Extremity-Other は limbs and joints に含める）(p.66):

| Anatomical group | n | Share(%) | Fine-grained labels |
|---|---|---|---|
| Head and neck | 5 | 31.22 | Head;Brain;Neck;Thyroid;Sinus |
| Thorax | 4 | 26.87 | Chest;Lung;Heart;Breast |
| Abdomen/pelvis | 3 | 20.02 | Abdomen;Liver;Pelvis |
| Limbs and joints | 10 | 5.33 | Extremity;Extremity-Other;Shoulder;Elbow;Wrist;Hand;Hip;Knee;Ankle;Foot |
| Skin | 1 | 4.92 | Skin |
| Eye and orbit | 3 | 3.93 | Eye;Retina;Orbit |
| Spine | 1 | 2.25 | Spine |
| Oral/maxillofacial | 2 | 2.24 | Dental;Maxillofacial |
| Whole body | 1 | 1.82 | Whole-Body |
| Vascular | 1 | 1.40 | Vascular |
| Total | 31 | 100.00 | 10 anatomical groups |

分布の要約(p.66): モダリティは Pathology（24.67%）、MRI（23.29%）、CT（23.03%）が上位、解剖学は Head and neck（31.22%）、Thorax（26.87%）、Abdomen/pelvis（20.02%）が上位。t-SNE（図 3e, 3g）は BiomedCLIP ファミリー（PubMedBERT テキストエンコーダと ViT-B/16 画像エンコーダ）の画像特徴で、サンプルした画像表現を投影したもので、点の密度や 2 次元距離はコーパス頻度・分類精度・意味的純度の推定には使わない(p.66)。論文は「Pathology・MRI・CT が最頻で、カバレッジは広いが偏りがある」と述べる(p.5)。

#### 学習配分・出典追跡・ガバナンス（S1.7, Table S11）

- **配分**(p.66): PT ファミリーの保持プール約 93.8M から、pretraining に 83.8M、mid-training に 28.1M を選ぶ。mid-training の内訳は pretraining と重複する 18.1M と、キュレーション済みプールから追加する 10.0M。SFT は約 69.6M の保持プールを 3 つのカリキュラム用データの共通ソースとし、段階ごとのダウンサンプリングで 6.1M・9.6M・6.2M 件を得る(p.66)。
- **RL の 5 タスク配分**(p.67, Table S11): 閉形式主体 132K、短答・構造化 50K、臨床推論 30K、レポート生成 37K、空間グラウンディング 49K、合計 298K。これは図 3c の約 0.3M と整合するが、保持レコードと下流用途の厳密な 1 対 1 対応を意味しない。

| 学習レシピ／タスクファミリー | 選択レコード |
|---|---|
| Pretraining | 83.8M |
| Mid-training | 28.1M |
| SFT カリキュラム Stage 1 | 6.1M |
| SFT カリキュラム Stage 2 | 9.6M |
| SFT カリキュラム Stage 3 | 6.2M |
| RL closed-primary | 132K |
| RL short/structured | 50K |
| RL clinical reasoning | 30K |
| RL report generation | 37K |
| RL spatial grounding | 49K |
| RL タスクレコード合計 | 298K |

(p.67, Table S11)

- **出典追跡**(p.67): 各学習レコードは元のデータセット・文書と、画像・凡例・注釈・補助文などの利用可能な証拠への連結を保持する。ソース ID は同じ素材から派生したタスクを結び、レコード ID は各段階で選ばれた個別項目を追跡する。これにより、カリキュラム間の再利用のレコード単位の会計と、タスク定式化をまたぐ共有証拠のソース単位の追跡ができる。
- **ソース単位のガバナンス**(p.67): 由来・アクセス条件・許可された研究利用・再配布条件を記録し、臨床情報を含む資源には必要な匿名化要件も記録する。保持・改良・タスク合成を通じて元資源への連結を保ち、派生レコードのアクセス・共有の判断を元の条件に照らして行えるようにする。

#### 継続事前学習と mid-training（2.2.1）

- **継続事前学習**: 83.8M 件で、医療画像-テキスト対、文書由来の証拠、テキストの医療知識、補助的な科学内容から成る。画像に付随するテキストが視覚内容と医療記述・概念を結び、テキスト単独レコードが医療用語・知識の範囲を広げる。task 指向の混合に入る前の広い医療ドメイン曝露を担う(p.6)。
- **mid-training**: 28.1M 件で、タスク構造を、医療・科学の教師を継続しながら導入する。混合は、医療タスクデータ、知識・推論例、サンプルした pretraining レコード、一般科学例から成る。質問応答形式は知識を明示的な要求に使うことを重視させ、残した pretraining 素材が内容の広さを保つ(p.6)。

#### 段階的 SFT（2.2.2）

3 段階の優先順位（指示アライメント→タスク多様化→選択的洗練）。医療と汎用の教師は段階をまたいで保持され、前段階の例の一部が後段階の混合に入る。報告される段階サイズはリプレイを含む完全な学習混合であり、互いに排他的な件数ではない(p.6)。

| 段階 | 規模 | 構成・要点 |
|---|---|---|
| Stage 1 指示アライメント | 6.1M 件 | テキストのみ・単一画像・複数画像入力にわたり、医療応答を明示的な指示に整合させる。医療 QA・レポート生成・視覚グラウンディング・一部の推論タスクを含む。長さ層別の医療サブセットは参照応答の約 25% が短（64 文字以下）、約 50% が中（65〜512 文字）、約 25% が長（512 文字超）。簡潔な回答と説明的な長い応答を対応づけ、会話例は複数ターンでの文脈利用を教える。汎用の指示追従例も加える(p.6)。 |
| Stage 2 タスク多様化 | 9.6M 件 | 追加の医療視覚タスクとタスク集合で画像条件付き指示学習を広げる。約 60% がマルチモーダル、約 40% がテキストのみ。参照出力は焦点を絞った回答や局所化出力から長い医療記述まで。Stage 1 のリプレイ成分が混合全体の約 1.6%(p.6)。 |
| Stage 3 選択的洗練 | 6.2M 件 | 難タスクへの標的教師と明示的推論を、より広い医療指示学習と組み合わせる。約 53% がマルチモーダル、約 47% がテキストのみ。難例プールと [[wiki/concepts/chain-of-thought|chain-of-thought]] プールがそれぞれ混合全体の約 8.5% と約 13%。Stage 1・2 からのリプレイ成分が約 7%。直接回答の例も残し、明示的推論の教師と簡潔な応答の継続学習を併存させる(p.6-7)。 |

#### 適応的強化学習（2.2.3）

- **アルゴリズム**: GRPO（group relative policy optimization）[41] を使い、参照ベースの指示学習を、タスク固有の報酬フィードバックで拡張する。枠組みは、方策依存の難易度評価、タスク固有報酬、独立した参照リプレイを伴う適応サンプリングの 3 点を組み合わせる(p.7)。
- **プール構成**: RL プールとリプレイプールはそれぞれ 80% がマルチモーダル・20% がテキストのみ。RL 内のタスク設計クォータは 85% が閉形式・15% が自由記述。初期の方策ベース評価では、評価したプロンプトの 14.98% が難、73.37% が中間または不安定、11.65% が比較的易と分類された(p.7)。
- **方策依存の難易度・報酬評価**: プロンプトの難易度は方策の学習につれて変わるため、難易度推定は SFT チェックポイントの応答から初期化し、RL 中の新しいロールアウトで更新する。閉形式タスクでは、タスク固有の検証器が応答を参照ターゲットと比較し、プロンプト単位の成功率推定に使う正誤観測を与える。自由記述（レポート生成や説明的応答を含む）では、固定のジャッジがタスク固有のルーブリックを、参照回答と利用可能な裏づけ証拠を用いて適用する。ルーブリックは医療内容と証拠との整合（臨床的に重大な誤りを含む）を評価する。難易度追跡では、整形などの補助報酬とは分離した評価を用い、書式の改善だけでは医学的正しさの改善とみなされないようにする(p.7)。
- **適応サンプリングと独立参照リプレイ**: 閉形式タスクでは、平滑化した成功率推定から、ロールアウト群内で正解と不正解の両方が得られる確率を推定する。自由記述では、ジャッジのばらつきを考慮したうえでのルーブリックスコアの群内変動を優先度に反映し、信頼できる較正がない場合は一様サンプリングを保つ。優先度は、マルチモーダル/テキストのみ × 閉形式/自由記述の 4 カテゴリ内で更新され、累積カバレッジのクォータに従う。露出ベースの重み低減で個別プロンプトへの集中を防ぎ、一様な探索成分で各プロンプトの非ゼロのサンプリング確率を保つ。適応 RL ストリームと並行して、別の分布からサンプルした参照応答に対する teacher-forcing の教師（独立参照リプレイ）を与える。リプレイは適応サンプラーの外にあり、そのサンプリング重みを継承しない。リプレイ損失は GRPO 損失と組み合わされて同じ方策を更新し、RL のサンプリング優先度が変化しても参照ベースの直接教師を保つ(p.7)。

#### 事前学習の効率化（S1.8、Ascend A3 supernode 上の XTuner）

Ascend A3 supernode 上の XTuner ベースの構成は、SWIFT [109] を含む評価対象のフレームワーク基準に対し、Sage-Med-Preview-35B-A3B の継続事前学習スループットで約 3 倍を達成した(p.67)。XTuner は FSDP に、ピークデバイスメモリの削減・通信と計算の重ね合わせ・データ並列ランク間の負荷均衡の 3 つの最適化を組み合わせる(p.67-68)。

- **メモリ最適化**: Liger に着想を得たチャンク化損失（出力射影とクロスエントロピーをトークン位置のブロック単位で計算し、語彙サイズのロジットを一度にデバイスメモリへ載せる量を制限）。MindSpeed に着想を得た非同期の活性スワップ（再計算用に保存した活性をフォワード中にホストメモリへ転送し、逆伝播中は前層の活性を現在層の実行中にプリフェッチして使用後に解放）。swap_optimizer=True でオプティマイザ状態を更新の間ホストに置く。TorchNPU のクロスストリームメモリ再利用（MULTI_STREAM_MEMORY_REUSE=2）で、計算と通信の重なり時にデバイスメモリを回収する。これらで長いパック系列が可能になり、より高い系列並列度の必要性が下がる(p.67-68)。
- **通信重ね合わせとトポロジー**: FSDP は現在層の計算中に次層のパラメータをプリフェッチする。メモリ節減で系列が長くなり、A3 supernode の高帯域インターコネクト上での all-gather 遅延を隠す計算量が増える。HCCL のゼロコピー集団通信（TORCH_HCCL_ZERO_COPY=1）と拡張可能な仮想メモリセグメント（PYTORCH_NPU_ALLOC_CONF=expandable_segments:True）を有効にし、通信バッファはプロセスグループごとのトラフィックに応じて決める。構成は、ビジョンエンコーダとゼロコピーのグループに 4 MB、言語モデルのエキスパート並列グループに 800 MB、言語モデルのデータ並列グループに 512 MB。トポロジー認識のランク配置でデータ並列トラフィックをノード内リンクに多く載せ、解析したトポロジーでの all-gather と reduce-scatter の推定時間を約半分にする。エキスパート並列を有効にすると、Intra-Node Domino-EP が層ごとのパラメータ集約トラフィックを減らし、追加の all-to-all 通信を計算と重ねる(p.68)。
- **データ並列の負荷均衡と演算子チューニング**: トークン数が等しいパックでも注意計算コストは大きく異なり得る（例: 1K トークン × 32 系列のパックは、16K トークン × 2 系列のパックよりはるかに注意計算が少ない）。XTuner は、パック済みバッチを短い窓内で並べ替え、各ステップでデータ並列ランク間の最長系列が同程度になるようにし、全体のデータ順序への影響を抑えながら同期待ちを減らす。演算子レベルでは、損失経路の indexAiCore を IndexSelect_GatherV3 に置換し、foreach によるオプティマイザ更新でカーネル起動オーバーヘッドを減らし、torch_npu.npu_rotary_mul を [B, S, N, D] 配置に直接適用して 2 回の転置を省く。ランタイムのスレッドグループを CPU コアに束縛し、jemalloc を事前ロードしてホスト側のオーバーヘッドをさらに減らす(p.68)。
### 実験設定

**モデルと学習の規模**（論文に明記された範囲。学習率・バッチサイズ・エポック数・GPU/NPU の台数と学習時間・総学習トークン数は本文・付録とも記載が見当たらない）:

| 項目 | 値 | 出典 |
|---|---|---|
| モデル | Sage-Med-Preview-35B-A3B（総 35B・活性 3B の MoE マルチモーダル。初期化元 Intern-S2-Preview） | p.2, p.5 |
| 計算基盤（事前学習） | Ascend A3 supernode 上の XTuner（FSDP＋3 種の最適化。SWIFT 等の基準に対し継続事前学習スループットで約 3 倍） | p.67-68 |
| 継続事前学習 | 83.8M レコード | p.6 |
| mid-training | 28.1M レコード（pretraining と重複 18.1M＋追加 10.0M） | p.6, p.66 |
| SFT Stage 1 / 2 / 3 | 6.1M / 9.6M / 6.2M レコード（リプレイを含む混合） | p.6-7, Table S11 |
| SFT Stage 2 のモダリティ比 | マルチモーダル約 60%・テキスト約 40% | p.6 |
| SFT Stage 3 のモダリティ比 | マルチモーダル約 53%・テキスト約 47% | p.6 |
| SFT Stage 3 の特別プール | 難例約 8.5%・chain-of-thought 約 13%・リプレイ約 7% | p.6-7 |
| 長さ層別の医療サブセット（Stage 1） | 短 25%（64 文字以下）・中 50%（65〜512 文字）・長 25%（512 文字超） | p.6 |
| RL アルゴリズム | GRPO ＋方策依存の難易度評価＋適応サンプリング＋独立参照リプレイ | p.7 |
| RL データ | 298K タスクレコード（閉形式 132K・短答/構造化 50K・臨床推論 30K・レポート 37K・グラウンディング 49K） | p.67, Table S11 |
| RL プール/リプレイプールの構成 | 各 80% マルチモーダル・20% テキスト。RL 内クォータは閉形式 85%・自由記述 15% | p.7 |
| RL の初期難易度分類 | 難 14.98%・中間/不安定 73.37%・易 11.65% | p.7 |
| 難易度推定のロールアウト | プロンプトあたり 8 応答（閉形式） | p.5, p.63 |
| 保持プールのトークン量 | PT 180B・SFT 45B・RL 1.3B（絞り込み後プールのトークン量。累積の学習露出ではない） | p.59, Table S1 |
| 比較対象 | 77 モデル（OSS 68・プロプライエタリ 9。モデル規模は BiomedGPT の 0.182B から Intern-S1-Pro の 1T まで） | p.7-8 |
| 評価ベンチマーク | 238 タスク・74 ベンチ（公開 61＝222 タスク・非公開 13＝16 タスク）、40 超のモダリティ | p.8 |

**比較モデル(p.8)**: 一般ドメインの OSS LLM は SDAR-Chat と DeepSeek-V3.2。一般 MLLM は [[wiki/entities/qwen3-vl|Qwen3-VL]]（Instruct/Thinking）、[[wiki/entities/qwen3-5|Qwen3.5]]（4B・9B・35B-A3B）、Qwen3.8、InternVL3.5、LLaVA-OneVision、LLaVA-OneVision-1.5、MiniCPM-V 2.6、Llama 3.2-Vision、Gemma-4-IT。科学マルチモーダルは Intern-S1 と Intern-S2-Preview。一般の統合理解・生成モデルは Show-o2、BAGEL、Janus-Pro、Lumina-DiMOO、InternVL-U、MMaDA-Base、SenseNova-U1、Lance。医療の OSS LLM は MMed-Llama-3、Baichuan-M3、AntAngelMed。医療 MLLM は BiomedGPT、LLaVA-Med、MedDr、HuatuoGPT-Vision、BiMediX2、GMAI-VL、MedGemma、MedGemma 1.5、Lingshu、Hulu-Med、ClinFusion、さらに強化学習で医療推論を強化した MedVLM-R1 と QoQ-Med。医療の統合理解・生成は HealthGPT と UniMedVL。プロプライエタリは GPT-4o、GPT-5.4、Gemini-2.5-Flash、Claude-Sonnet-4、Claude-Opus-4.6 と、一部ベンチのみ評価した GPT-6.2-Sol、GPT-6.2-Astra、Gemini-4-Argon、Claude-Opus-5.5。拡散型 LLM は SDAR-Chat、Lumina-DiMOO、MMaDA-Base で、他の OSS モデルは自己回帰型(p.7-8)。

**評価プロトコル(p.8, S2.1, S2.5)**:

- すべての OSS 自己回帰モデルと、公式 API 経由のプロプライエタリモデルに同じ推論ハイパーパラメータ(Table S15)を適用し、拡散 LLM は各モデル既定の推論設定を保つ。非 reasoning モデルには直接回答、reasoning モデルには思考過程を出してから最終回答するよう促す(p.8)。
- 閉形式ベンチはルールベースの照合による正解率。自由記述ベンチは公式指標があればそれに従い、ジャッジがあればそれを使う。それ以外は GPT-6-Luna-High をジャッジとする正解率。レポート生成は BLEU・METEOR・ROUGE で意味類似度を、RaTEScore で主要な医療エンティティの臨床的正しさを測る(p.8)。
- 各ベンチは公式の分割に従いテストセットで評価し、情報が不完全・破損した問題は除外する。レポート生成では所見または印象の節が空のサンプルを除く。汎用ベンチ（MMMU、MMMU-Pro、HLE、MMLU-Pro、SuperGPQA-Med、CMMLU、MMLU）は医療サブセットのみで評価する。PlaTiF・UWF-DR・SMC-LUD はもともと分類データセットで、クラスラベルを選択式問題に変換する(p.68)。
- 公開ベンチの 16 件で LLM ジャッジを使う。以前のジャッジ（GPT-4o、GPT-4 等）は廃止されたため GPT-6-Luna-High に置き換える。14 件（VQA-RAD、SLAKE、PathVQA、MMOral-OPG-Bench、OphthalWeChat、SurgeryVideoQA、HLE-Med、RareBench、MedR-Bench、Endometriosis Ultrasound、BC-MultiSet、U2-BENCH、LungCURE、ClinHallu）を GPT-6-Luna-High、[[wiki/entities/healthbench|HealthBench]] と OmniBrainBench は公式ジャッジの GPT-4.1 を維持する(p.68)。RaTEScore は RaTE-NER-DeBERTa でエンティティを抽出し BioLORD-2023-C で照合する(p.68)。
- 推論構成(Table S15, p.74): 自己回帰 LLM/MLLM とプロプライエタリモデルは最大生成トークン 16384、[[wiki/concepts/temperature|temperature]] 0.01、top-p 10^-4（ほぼ貪欲デコーディング）。思考型モデルが推論連鎖を完了できるよう 16,384 トークンの予算を与える。拡散 LLM は各モデルの既定設定。OSS 自己回帰モデルは vLLM で、プロプライエタリは公式 API で推論する(p.73-74)。

**評価対象ベンチの区分(p.8)**: 45 コア公開ベンチは 11 カテゴリ。総合マルチモーダル理解 5（OmniMedVQA、GMAI-MMBench など）、知識集約的理解 2（MMMU-Med、MMMU Pro-Med）、マルチフレーム理解 1（MedFrameQA）、医療視覚グラウンディング 1（MedSG-Bench）、専門マルチモーダル理解 15（PathVQA など）、医療推論 7（MedXpertQA など）、総合テキスト理解 5（MedQA など）、医療試験 2（MedMCQA、MMLU-Med）、実臨床ワークフロー 3（MedR-Bench など）、多言語理解 1（MMedBench）、レポート生成 3（MIMIC-CXR など）。残る公開 16 ベンチは ClinHallu（臨床ハルシネーション識別）と、付録 S2.3 の 15 の追加専門モダリティベンチ(p.8)。非公開ベンチは 10 のイメージングモダリティに及ぶ 14 病院・機関提供のデータで、疾患分類・がん病期分類・転帰予測・病変局所化・レポート生成を含む(p.8)。

#### ベンチマーク一覧(Table S12・S13)

**Table S12 公開 61 ベンチの概要**（12 カテゴリ。45 コア＋追加 15＋ClinHallu。Size は評価サンプル数）(p.69-71):

| Benchmark | Modality | Data format | Size | Subtasks | Task type | Metric | Computation | Judge model |
|---|---|---|---|---|---|---|---|---|
| Comprehensive multimodal understanding |  |  |  |  |  |  |  |  |
| OmniMedVQA[86] | 12 modalities,incl.CT,MRI,X-ray,Ultrasound,Color fundus photography | 2D | 88,996 | 5: Modality and anatomy recognition,Disease diagnosis,Lesion grading | MCQ | Accuracy | Rule-based matching | - |
| PMC-VQA[110] | Literature figures | 2D | 33,430 | 1: Biomedical figure understanding | MCQ | Accuracy | Rule-based matching | - |
| GMAI-MMBench[87] | 38 modalities,incl.CT,MRI,X-ray,Ultrasound,Pathology | 2D | 25,831:val4,550,test21,281 | 18:Anatomy and lesion recognition,Diagnosis,Grading,Surgical workflow | MCQ | Accuracy | Rule-based matching | - |
| VQA-RAD[111] | X-ray,CT,MRI | 2D | 451 | 10:Modality and organ recognition,Abnormality detection,Localization,Attribute analysis | Closed-ended QA,Open-ended QA | Accuracy | Rule-based matching for closed-ended questions;LLM judge for open-ended questions | GPT-6-Luna-High |
| SLAKE[112] | CT,MRI,X-ray | 2D | 2,094:EN1,061,ZH1,033 | 10:Modality and organ recognition,Abnormality detection,Localization,Attribute analysis | Closed-ended QA,Open-ended QA | Accuracy | Rule-based matching for closed-ended questions;LLM judge for open-ended questions | GPT-6-Luna-High |
| Knowledge-intensive understanding |  |  |  |  |  |  |  |  |
| MMMU-Med[88] | Exam figures | 2D,Multi-image | 1,902:val150,test1,752 | 1:College-level medical image understanding | MCQ,Open-ended QA | Accuracy | Rule-based matching | - |
| MMMU Pro-Med[89] | Exam figures | 2D | 858:4-option286,10-option286,vision286 | 1:College-level medical image understanding | MCQ | Accuracy | Rule-based matching | - |
| Multi-frame understanding |  |  |  |  |  |  |  |  |
| MedFrameQA[90] | CT,MRI,X-ray,Ultrasound | Multi-image | 2,851 | 1:Multi-image clinical reasoning | MCQ | Accuracy | Rule-based matching | - |
| Medical visual grounding |  |  |  |  |  |  |  |  |
| MedSG-Bench[91] | CT,CTA,CBCT,MRI,X-ray,Ultrasound,Color fundus photography,Dermoscopy,Endoscopy | Multi-image | 9,630 | 8:Difference and multi-view grounding,Cross-modal grounding,Referring grounding,Object tracking | Grounding | ACC@IoU≥0.5 | IoU between the first predicted box and the reference box | - |
| Specialized multimodal understanding |  |  |  |  |  |  |  |  |
| PathVQA[92] | Pathology | 2D | 6,719 | 8:Pathological finding recognition and localization | True/False,Open-ended QA | Accuracy | Rule-based matching for closed-ended questions;LLM judge for open-ended questions | GPT-6-Luna-High |
| MMOral-OPG-Bench[113] | Dental panoramic X-ray | 2D | 1,069 | 5:Teeth,Jawbone,Pathological findings,Treatment history,Clinical summary | Closed-ended QA,Open-ended QA | Accuracy | Rule-based matching for closed-ended questions;LLM judge for open-ended questions | GPT-6-Luna-High |
| Fundus-MMBench[114] | Color fundus photography | 2D | 620 | 4:Lesion and structure recognition,Severity grading,Disease diagnosis | MCQ | Accuracy | Rule-based matching | - |
| ChestAgentBench[115] | Chest X-ray | 2D,Multi-image | 2,500 | 5:Finding analysis,Spatial reasoning,Diagnosis,Clinical decision making | MCQ | Accuracy | Rule-based matching | - |
| OphthalWeChat[116] | Color fundus photography,OCT,Slit lamp,Angiography | 2D | 29,868 | 1:Ophthalmic image interpretation | MCQ,True/-False,Open-ended QA | Accuracy | Rule-based matching for closed-ended questions;LLM judge for open-ended questions | GPT-6-Luna-High |
| MIMIC-EchoQA[117] | Echocardiography | Video | 622 | 1:Echocardiogram interpretation | MCQ | Accuracy | Rule-based matching | - |
| OmniBrainBench[118] | Brain CT,MRI,PET/SPECT,Pathology | 2D,Multi-image | 9,527 | 15:Brain anatomy,Lesion analysis,Diagnosis,Prognosis,Treatment planning | Closed-ended QA,Open-ended QA | Accuracy | Mean of closed-ended accuracy by rule-based matching and open-ended accuracy by LLM judge | GPT-4.1 |
| TemMed-Bench[119] | Chest X-ray | Multi-image | 3,862:VQA2,000,pair selection862,report1,000 | 3:Temporal change VQA,Report generation,Image-pair selection | True/False,Retrieval,Report generation | Mean score | Mean of pair selection accuracy,VQA accuracy,BLEU-1,ROUGE-L,and METEOR | - |
| SurgWound-Bench[120] | Surgical wound photographs | 2D | 1,479 | 8:Wound attributes,Healing status,Infection risk | MCQ | Accuracy | Rule-based matching | - |
| SurgeryVideoQA[117] | Open surgery video | Video | 2,654 | 6:Procedures,Anatomy,Instruments,Complications,Intraoperative decisions | Open-ended QA | Accuracy | LLM judge | GPT-6-Luna-High |
| PET-Bench[121] | PET | 2D | 52,779 | 6:Tracer and organ recognition,Image quality,Abnormality detection,Diagnosis | MCQ | Accuracy | Rule-based matching | - |
| FETAL-GAUGE[122] | Fetal ultrasound | 2D | 21,468 | 5:Fetal plane identification,View assessment,Orientation assessment,Diagnosis,Grounding | MCQ | Accuracy | Rule-based matching | - |
| PlaTiF[123] | Knee X-ray | 2D | 421 | 1:Tibial plateau fracture classification | MCQ | Accuracy | Rule-based matching | - |
| UWF-DR[124] | Ultra-widefield fundus photography | 2D | 326 | 1:Diabetic retinopathy grading | MCQ | Accuracy | Rule-based matching | - |
| SMC-LUD[125] | B-mode liver ultrasound | 2D | 540 | 1:Liver lesion classification | MCQ | Accuracy | Rule-based matching | - |
| Brain MRI Motion Artifact[126] | Brain MRI | 2D | 1,058 | 1:Motion artifact detection | MCQ | Accuracy | Rule-based matching | - |
| Pulmonary Ultrasound Tumor[127] | Pulmonary ultrasound | 2D | 552 | 1: Benign versus malignant tumor classification | MCQ | Accuracy | Rule-based matching | - |
| BDCXR-3257[128] | Chest X-ray | 2D | 326 | 1: Normal, bacterial, and viral pneumonia classification | MCQ | Accuracy | Rule-based matching | - |
| MR-US Prostate Holdout[129] | Prostate MRI, Ultrasound | 2D | 5,265 | 1: Reference-region localization on the holdout test set | Grounding | mIoU,F1@0.5 | IoU between the predicted box and the reference box | - |
| MMOTU[130] | Ovarian ultrasound | 2D | 1,469 | 1: Ovarian tumor localization | Grounding | mIoU,F1@0.5 | Same as MR-US Prostate Holdout | - |
| RCC-AID[131] | Renal CT | 2D, Multi-image | 3,573 | 1: Lesion localization | Grounding | mIoU,F1@0.5 | Same as MR-US Prostate Holdout | - |
| Endometriosis Ultrasound[132] | Pelvic ultrasound | 2D | 78 | 1: Endometriotic lesion description | Open-ended QA | Accuracy | LLM judge of semantic equivalence to the reference | GPT-6-Luna-High |
| Coronary Angiography ISR[133] | Coronary X-ray angiography | 2D | 100:50 external test cases,2 tasks per case | 2: In-stent restenosis code classification,Vessel-region localization | MCQ,Grounding | Accuracy,mIoU,F1@0.5 | Rule-based matching;IoU for localization | - |
| Cesarean Scar Defect[134] | Transvaginal ultrasound | 2D | 100 | 1: Cesarean scar defect localization | Grounding | mIoU,F1@0.5 | Same as MR-US Prostate Holdout | - |
| EAY131-Tumor-Annotations[135,136] | CT,MRI,PET | 2D | 5,351:CT 2,090,MRI 1,435,PET 1,826 | 1: Tumor region localization across modalities | Grounding | mIoU,F1@0.5 | Same as MR-US Prostate Holdout;boxes of the same image and region form one query | - |
| FAR-POLYP-SEG[137] | Colonoscopy | 2D | 432 | 1: Polyp localization on positive frames | Grounding | mIoU,F1@0.5 | Same as MR-US Prostate Holdout | - |
| BC-MultiSet[138] | Breast histopathology | 2D,Multi-image | 11,257:nuclei 11,210,case QA 47 | 2:Class-conditioned nuclei localization,Receptor and molecular status QA30:Nine task groups,incl.Diagnosis,Findings,Management | Grounding,Open-ended QA | mIoU,F1@0.5,Accuracy | IoU for nuclei;LLM judge of semantic equivalence for case QA | GPT-6-Luna-High for case QA |
| EndoSCOP-V[139] | Endoscopy video | Video | 20,273 from 1,307 videos:binary 8,940,MCQ 7,668,multi-select 3,665 | 30:Dine task groups,incl.Diagnosis,Findings,Management | Binary QA,MCQ,Multi-select QA | Strict accuracy,partial accuracy,F1,NDR | Exact option or set matching;official partial-credit and disease-rejection rules | - |
| U2-BENCH[140] | Multi-organ ultrasound | 2D | 8,791:diagnosis 1,411,view 1,572,lesion 503,organ 3,610,keypoint 480,value 415,report 600,caption 200 | 8:Diagnosis,View recognition,Lesion localization,Organ localization,Keypoint localization,Clinical value estimation,Report generation,Caption generation | MCQ,Numeric QA,Report generation | Composite score;per-task accuracy,nRMSE,BLEU,ROUGE-L,BERTScore | Rule-based matching with binned spatial targets;normalized numeric tolerance;text metrics and LLM judge;weighted aggregation | GPT-6-Luna-High for report and caption;multilingual BERT for BERTScore |
| Medical reasoning |  |  |  |  |  |  |  |  |
| HLE-Med[141] | Biomedical exam questions | 2D,Text | 280 | 1:Expert-level biomedical reasoning | MCQ,Open-ended QA | Accuracy | Rule-based matching for multiple-choice questions;LLM judge for exact-answer questions | GPT-6-Luna-High |
| MMLU-Pro-Med[142] | Medical exam questions,Clinical cases | Text | 818 | 1:Health knowledge reasoning | MCQ | Accuracy | Rule-based matching | - |
| Medbullets[143] | Clinical cases,Medical exam questions | Text | 616:op4 308,op5 308 | 1:Clinical case reasoning | MCQ | Accuracy | Rule-based matching | - |
| SuperGPQA-Med[144] | Medical exam questions,Clinical cases | Text | 2,755 | 1:Graduate-level medical reasoning | MCQ | Accuracy | Rule-based matching | - |
| MedXpertQA[155] | Radiology,Pathology,Clinical photographs,Vital signs,Charts | 2D,Text | 4,450:Text 2,450,MM 2,000 | 3:Diagnosis,Treatment,Basic science | MCQ | Accuracy | Rule-based matching | - |
| RareBench[145] | Phenotype terms | Text | 1,122:HMS 88,LIRICAL 370,RAMEDIS 624,MME 40 | 1:Rare disease diagnosis | Open-ended QA | Recall@1 | LLM judge ranks the reference diagnosis among the top ten predictions | GPT-6-Luna-High |
| DiagnosisArena[146] | Clinical cases,Lab results | Text | 915 | 1:Clinical case diagnosis | MCQ | Accuracy | Rule-based matching | - |
| Comprehensive text understanding |  |  |  |  |  |  |  |  |
| PubMedQA[147] | Biomedical literature | Text | 500 | 4:Factor effect analysis,Therapy evaluation,Statement verification | MCQ | Accuracy | Rule-based matching | - |
| MedQA[93] | Medical exam questions,Clinical cases | Text | 6,112:USMLE 1,273,MCMLE 3,426,TWMLE 1,413 | 2:Medical knowledge,Clinical case analysis | MCQ | Accuracy | Rule-based matching | - |
| CMB[148] | Medical exam questions,Clinical cases | Text | 240 | 1:Medical licensing knowledge | MCQ | Accuracy | Rule-based matching | - |
| CMExam[149] | Medical exam questions,Clinical cases | Text | 6,811 | 4:Medical fundamentals,Diagnosis,Treatment,Law and ethics | MCQ | Accuracy | Rule-based matching | - |
| CMMLU[150] | Medical exam questions,Clinical cases | Text | 1,333 | 1:Chinese medical knowledge | MCQ | Accuracy | Rule-based matching | - |
| Medical examination |  |  |  |  |  |  |  |  |
| MedMCQA[94] | Medical exam questions,Clinical cases | Text | 4,183 | 1:Medical entrance exam knowledge | MCQ | Accuracy | Rule-based matching | - |
| MMLU-Med[95] | Medical exam questions,Clinical cases | Text | 1,089 | 1:Clinical and biomedical knowledge | MCQ | Accuracy | Rule-based matching | - |
| Real-world clinical workflow |  |  |  |  |  |  |  |  |
| MedR-Bench[96] | Clinical cases,Clinical dialogue,Lab results | Text | 3,367:OneTurn 957,FreeTurn 957,Oracle-Diagnose 957,OracleTreatment 496 | 4:Examination recommendation,Diagnosis,Treatment planning | Open-ended QA,Multi-turn interaction | Accuracy | LLM judge on the final diagnosis or treatment plan | GPT-6-Luna-High |
| LiveClin[151] | CT,X-ray,MRI,Pathology,Tables | 2D,Text | 6,605 | 5:Clinical stages from assessment to follow-up | MCQ,Multi-turn interaction | Question accuracy,case accuracy | Rule-based matching;a case is correct only when all its questions are correct | - |

**Table S13 非公開 13 ベンチの概要と提供機関**(p.71-72)。PET/CT の画像は公開データ由来で、参照レポートは Nanfang Hospital の医師が作成する(p.71)。16 タスクを含み、PET/CT 以外はトレーニングデータから機関・症例の両レベルで分離されている(p.12):

| Benchmark | Modality | Data format | Size | Subtasks | Task type | Metric | Computation | Judge model | Source institution |
|---|---|---|---|---|---|---|---|---|---|
| Melanoma | Dermoscopy | 2D, Multi-image | 388: metastasis outcome 388 | 1: Metastasis outcome prediction | MCQ | Accuracy | Rule-based matching | - | Monash University; The Alfred Hospital |
| Fundus | Color fundus photography | 2D | 538: disease classification 273, report 265 | 2: Fundus disease classification, Report generation | MCQ, Report generation | Accuracy; report metrics | Rule-based matching; same as MIMIC-CXR | RaTE-NER-DeBERTa,BioLORD-2023-C | Beijing Tongren Hospital |
| Nasopharyngeal carcinoma | MRI | 2D, Multi-image | 1,342: patient-level staging 122, slice-level staging 1,220 | 2: Patient-level and slice-level cancer staging | MCQ | Accuracy | Rule-based matching | - | Central Hospital of Guangdong Provincial Nongken |
| Orthopedic admission | EHR notes | Text | 80 | 1: Orthopedic admission diagnosis | MCQ, True/-False | Accuracy | Rule-based matching | - | Ruijin Hospital, Shanghai Jiao Tong University School of Medicine |
| Pneumonia | Chest X-ray | 2D | 184 | 1: Pneumonia detection and localization | Grounding | ACC@IoU>0.3,mIoU | IoU between the merged predicted box and the merged reference box | - | Huashan Hospital,Fudan University |
| Surgical attention | Laparoscopy | 2D | 2,000 | 1: Surgical attention region localization | Grounding | ACC@IoU>0.3,mIoU | Same as Pneumonia | - | Shenzhen People's Hospital |
| Ear disease | Otoscopy | 2D | 2,000 | 1: Ear disease classification | MCQ | Accuracy | Rule-based matching | - | Shenzhen University General Hospital |
| Lung cancer | CT | Multi-image | 86 | 1: Lung CT report generation | Report generation | Report metrics | Same as MIMIC-CXR | RaTE-NER-DeBERTa,BioLORD-2023-C | The First Affiliated Hospital of Wenzhou Medical University |
| Intracranial tumor | MRI | Multi-image | 70 | 1: Intracranial tumor classification | MCQ | Accuracy | Rule-based matching | - | Beijing Tiantan Hospital,Capital Medical University |
| Intraoral | Intraoral photography | Multi-image | 49 | 1: Intraoral photograph report generation | Report generation | Report metrics | Same as MIMIC-CXR | RaTE-NER-DeBERTa,BioLORD-2023-C | Shanghai Ninth People's Hospital, Shanghai Jiao Tong University School of Medicine |
| PET/CT | PET/CT | Multi-image | 133 | 1: PET/CT report generation | Report generation | Report metrics | Same as MIMIC-CXR | RaTE-NER-DeBERTa,BioLORD-2023-C | Nanfang Hospital,Southern Medical University;public images from AutoPET-RG-Lym[156],derived from AutoPET[157] |
| Lung diagnosis and progression | Chest X-ray,Longitudinal chest X-ray | 2D,Multi-image | 572:diagnosis410,interval progression162 | 2: Lung imaging diagnosis,Interval progression assessment on images from different time points | MCQ | Accuracy | Rule-based matching | - | The First Affiliated Hospital,Zhejiang University School of Medicine |
| Endoscopic location | Endoscopy | 2D | 300 | 1: Anatomical location recognition from 27 options | MCQ | Accuracy | Same as Lung diagnosis and progression | - | Shanghai Chest Hospital, Shanghai Jiao Tong University |

**付録 S2.3 の追加専門モダリティ 15 ベンチ**(p.72): 53 の臨床タスクを含み、うち 3 つは公開済みベンチ（EndoSCOP-V、U2-BENCH、LungCURE）、他の 12 は公開データセットをラベルから選択式・グラウンディング・自由記述に変換したもの（Brain MRI Motion Artifact、Pulmonary Ultrasound Tumor、BDCXR-3257、MR-US Prostate Holdout、MMOTU、RCC-AID、Endometriosis Ultrasound、Coronary Angiography ISR、Cesarean Scar Defect、EAY131-Tumor-Annotations、FAR-POLYP-SEG、BC-MultiSet）。これらはすべて 2026 年以降に公開された。脳 MRI、腎 CT、冠動脈 X 線血管造影、胸部 X 線、CT・MRI・PET の腫瘍画像、前立腺・卵巣・骨盤・経腟・肺・多臓器の超音波、大腸内視鏡、内視鏡動画、乳腺病理、肺がんの臨床記録をカバーする(p.72)。

**倫理承認（S4, p.101）**: 非公開ベンチの臨床研究は、Alfred Hospital（Melanoma。承認番号 349/23）、Central Hospital of Guangdong Provincial Nongken（鼻咽頭がん）、Ruijin Hospital（整形外科入院。2025-42）、Shenzhen People's Hospital（術中注視。LL-KY-2024170-01）、Shenzhen University General Hospital 耳鼻咽喉科（耳疾患。KYLLMS-2025-25）、First Affiliated Hospital of Wenzhou Medical University（肺がん。KY2024-R173）、Beijing Tiantan Hospital（頭蓋内腫瘍。KY2024-380-02）、Shanghai Ninth People's Hospital（口腔内。SH9H-2026-T222-1）、Shanghai Chest Hospital（内視鏡部位。KS(Y)21328）の倫理委員会等の承認を得た。肺炎は Huashan Hospital の生物医学倫理委員会（[2024] Clinical Review (1440)）、眼底は Beijing Tongren Eye Disease Clinical Database Biobank（TRECKY2018-056-GZ (2022)-07）、肺の診断・進行は MASS コホート（Zhejiang University 第一附属病院。IIT20230371B・IIT20230183B-R1。ClinicalTrials.gov NCT06114784）。鼻咽頭がん研究は ChiCTR2400080515 に登録された。後ろ向きの melanoma・鼻咽頭がん・頭蓋内腫瘍研究はインフォームドコンセントを免除。術中注視・耳疾患・口腔内の研究は書面同意を取得し、データは匿名化・非識別化された。PET/CT ベンチは倫理承認不要(p.101)。

**Figure 1 のパネル構成（S2.4, Table S14）**(p.72-73): 全パネルは「ベンチ内でサブセット・設定・サブ指標を等重みで平均してから、パネル内のベンチを等重みで平均する」規則に従い、パネルに描くすべてのモデルが完全なスコアを持つベンチのみを含める。値は 0〜100 の 1 桁表示。

| Panel | Benchmarks | Metric and aggregation | Compared models |
|---|---|---|---|
| First row of Figure 1 |  |  |  |
| Multimodal benchmarks,31 public benchmarks | Comprehensive multimodal understanding:OmniMedVQA,PMC-VQA,GMAI-MMBench,VQA-RAD,SLAKE. Knowledge-intensive understanding:MMMU-Med,MMMU Pro-Med.Multi-frame understanding:MedFrameQA.Medical visual grounding:MedSG-Bench.Specialized multimodal understanding:PathVQA,MMOral-OPG-Bench,Fundus-MMBench,ChestAgentBench,OphthalWeChat,MIMIC-EchoQA,OmniBrainBench,TemMed-Bench,SurgWound-Bench,SurgeryVideoQA,PET-Bench,FETAL-GAUGE,PlaTiF,UWF-DR,SMC-LUD.Medical reasoning:HLE-Med,the MM subset of MedXpertQA.Real-world clinical workflow:LiveClin.Medical report generation:MIMIC-CXR,CheXpertPlus,IU X-ray.Clinical hallucination identification:ClinHallu. | Average score over the 31 benchmarks.Averaged first within a benchmark:the val and test splits of GMAI-MMBench and MMMU-Med;the 4-option,10-option,and vision settings of MMMU Pro-Med;accuracy at IoU thresholds of0.3,0.5,and0.7andmIoU of MedSG-Bench;question and case accuracy of LiveClin;BLEU-1 to BLEU-4,METEOR,ROUGE-1,ROUGE-2,ROUGE-L,andRaTEScore of each report generation benchmark. | Default |
| Text-only benchmarks,14 public benchmarks | Comprehensive text understanding:PubMedQA,MedQA,CMB,CMExam,CMMLU.Medical examination:MedMCQA,MMLU-Med.Medical reasoning:MMLU-Pro-Med,Medbullets,SuperGPQA-Med,the Text subset of MedXpertQA,RareBench,DiagnosisArena.Multilingual understanding:MMedBench. | Average score over the 14 benchmarks.Averaged first within a benchmark:the USMLE,MCMLE,and TWMLE subsets of MedQA;the four- and five-option sets of Medbullets;Recall@1 on the HMS,LIRICAL,RAMEDIS,and MME subsets of RareBench.HealthBench and MedR-Bench are left out because some default models lack their scores. | Default |
| Comprehensive multimodal understanding,5 benchmarks | OmniMedVQA,PMC-VQA,GMAI-MMBench,VQA-RAD,SLAKE. | Accuracy,equal-weight mean of the five benchmarks.The val and test splits of GMAI-MMBench are averaged first. | Default |
| Specialized multimodal understanding,15 benchmarks | PathVQA,MMOral-OPG-Bench,Fundus-MMBench,ChestAgentBench,OphthalWeChat,MIMIC-EchoQA,OmniBrainBench,TemMed-Bench,SurgWound-Bench,SurgeryVideoQA,PET-Bench,FETAL-GAUGE,PlaTiF,UWF-DR,SMC-LUD. | Accuracy,equal-weight mean of the 15 benchmarks.each with the score of Table2. | Claude-Opus-5.5,Gemini-4-Argon,and GPT-6.2-Astra in place of Claude-Opus-4.6,Gemini-2.5-Flash,and GPT-6.2-Sol |
| Comprehensive text understanding,5 benchmarks | PubMedQA,MedQA,CMB,CMExam,CMMLU. | Accuracy,equal-weight mean of the five benchmarks.The USMLE,MCMLE,and TWMLE subsets of MedQA are averaged first. | Default |
| Second row of Figure 1 |  |  |  |
| Report generation,6 benchmarks | Public:MIMIC-CXR,CheXpert Plus.Private:the report generation tasks of Fundus,Lung-Cancer,Intraoral,and PET/CT.IU X-ray is not included. | RaTEScore only,equal-weight mean of the six benchmarks. | Default |
| Medical visual grounding,3 benchmarks | Public:MedSG-Bench.Private:Pneumonia,Surgical attention. | mIoU only,equal-weight mean of the three benchmarks. | Default |
| Knowledge-intensive understanding,MMMU Pro-Med | MMMU Pro-Med. | Accuracy in the 4-option setting only. | Default |
| Medical reasoning,SuperGPQA-Med | SuperGPQA-Med. | Accuracy. | Default |
| Private multi-center benchmarks,6 benchmarks | Melanoma,Fundus,Nasopharyngeal carcinoma,Orthopedic admission,Ear disease,Intracranial tumor.Lung diagnosis and progression and Endoscopic location are not included because the proprietary models lack their results.Pneumonia and Surgical attention appear in the grounding panel. | Accuracy,equal-weight mean of the six benchmarks.Melanoma uses its metastasis outcome task only.Averaged first within a benchmark:patient-level and slice-level staging of Nasopharyngeal carcinoma. | Default |

補足(p.72-73): 「Multimodal benchmarks」パネルは画像・動画入力を含む公開 31 ベンチの平均で、HLE-Med と LiveClin もサブセット分割がないため含み、MedXpertQA は MM サブセットのみを使う。「Text-only」パネルは結果表のうちマルチモーダルパネルにないもの 14 ベンチで、MedXpertQA は Text サブセットのみ。2 パネルで公開 61 ベンチのうち 44 件をカバーする。HealthBench は ClinFusion-32B にスコアがないためテキストパネルに入らず、MedR-Bench は ClinFusion-32B・Claude-Opus-4.6・Gemini-2.5-Flash の 4 設定の完全なスコアがないため入らない。付録 S2.3 の追加 15 ベンチはプロプライエタリモデルを評価していないため Figure 1 に入らない。2 つの総合パネルは指標の異なるベンチを平均するため「accuracy」でなく「average score」と表記する。各パネルは 7 モデルを比較する（既定は Sage-Med-Preview-35B-A3B、Hulu-Med-30B-A3B、Hulu-Med-235B-A22B、ClinFusion-32B、GPT-6.2-Sol、Claude-Opus-4.6、Gemini-2.5-Flash）。専門マルチモーダルのパネルのみ、Claude-Opus-5.5・Gemini-4-Argon・GPT-6.2-Astra を Claude-Opus-4.6・Gemini-2.5-Flash・GPT-6.2-Sol に代えて表示する(p.73)。

**プロンプト・ジャッジ（S2.6, p.74-81）**: 選択式・自由記述の全ベンチのプロンプトを 4 テンプレートから作る。(1) 選択式・直接回答（選択肢の文字のみを出力させる）、(2) 選択式・推論あり（`<think></think>` 内で内的独白として推論し、選択肢の文字を `\boxed{}` に入れる）、(3) 自由記述・直接回答（簡潔に答える）、(4) 自由記述・推論あり（`<think>` 内で推論し、簡潔な最終回答を `\boxed{}` に入れる）。レポート生成・長い臨床症例・多ターン診断はベンチ固有のテンプレートを使う(p.74-75)。ジャッジ用プロンプトは次のとおり。

- VQA-RAD・SLAKE・PathVQA・MMOral-OPG-Bench・OphthalWeChat の自由記述: GPT-6-Luna-High が参照回答との一致を判定し、正解なら 0、不正解なら 1 を `<judge>` タグ内に出力する。ユーザー回答が選択肢の文字であれば選択肢内容に写像してから、思考と最終回答を含む場合は最終回答で判定する(p.75-76)。
- HealthBench: 公式ジャッジに従い、会話とルーブリック項目 1 つに対し、最後のアシスタント応答が基準を満たすかを JSON（explanation と criteria_met）で返す。負の点数の基準（望ましくない性質）でも「基準に該当するか」を返す(p.76-77)。
- MedR-Bench: 診断ジャッジは予測診断が検証済み正解診断と一致するか（別名・言語表現の多様性・合併症の付記を許容）を Correct/Wrong で返す。治療ジャッジは予測治療が正解治療と同義か（余分なケアの付記を許容。同じ疾患でも治療が複数あり得ることを考慮し、追加情報で適用可能と支持されれば正とする）を Correct/Wrong で返す(p.77-79)。
- RareBench: 上位 10 件の予測診断における標準診断の順位（1〜10）か「No」を返す(p.79)。
- HLE（正確な回答の問題）: 最終回答を抽出し、正解との一致を yes/no と確信度で返す(p.79-80)。
- OmniBrainBench: 0（正）/1（誤）判定の公式ジャッジ。
- SurgeryVideoQA: 金回答との類似度を 0/1 で判定(p.80-81)。

**主な設計判断の記録（論文が述べる範囲）**: ベンチ側の品質欠陥（誤った参照回答、画像を見なくても答えられる問題）と、訓練コーパスと公開テストデータの重複による汚染リスクを問題として挙げている(p.2)。評価側では公式分割の使用と非公開ベンチの機関・症例レベルの分離で対応するが、汚染検査の具体的手続きは本文に記載がない。

### 主結果

#### 3.2.1 モデル・タスクをまたぐ性能パターン(p.9-10, Fig. 4)

論文はまず、評価した 68 のマルチモーダルモデル（45 コア公開ベンチで結果があるもの）から、次の 4 つの観察を報告する。

**(1) 医療 MLLM は一般の基盤モデルにまだ及ばない**(p.9):

- 22 の医療 MLLM と、GPT-6.2-Sol を含む 29 の一般 MLLM を比較すると、医療グループは 11 カテゴリすべてで、45 コア公開ベンチのうち 43 で劣る（例外は PathVQA と TemMed-Bench）。ギャップが最大なのは知識・テキスト系で、医療 MLLM の平均は知識集約的理解 42.71%・総合テキスト理解 65.00%、一般 MLLM は 57.12% と 78.14%。ギャップが最小の医療レポート生成でも 49.22% 対 52.19%(p.9)。
- 最強モデルでは差がさらに開く。Hulu-Med-235B-A22B は 45 コア公開ベンチ平均 59.84% で他のどの医療 MLLM よりも高いが、GPT-6.2-Sol は 71.49% で、劣るのは 7 ベンチのみ。GPT-6.2-Sol は 11 カテゴリ中 9 カテゴリですべての医療 MLLM を上回り、知識集約的理解で 86.18%（医療 MLLM の最大 57.16%）、医療視覚グラウンディングで 64.25%（同最大 5.65%）。
- 活性パラメータの少ない OSS 一般モデルがすでに最強の医療 MLLM に並ぶ。Intern-S2-Preview-35B-A3B は活性 3B（Hulu-Med-235B-A22B は 22B）で平均 59.90%。Hulu-Med-235B-A22B は両者 45 ベンチのうち 17 で勝つ。Hulu-Med-30B-A3B は Qwen3.5-35B-A3B と同じ活性 3B で、平均 56.17% 対 58.18%、12 ベンチで勝つ。プロプライエタリでは、共通 44 コアベンチで GPT-5.4 が 61.47%、Hulu-Med-235B-A22B が 60.02%。
- 医療 MLLM が明確に勝つのは、1 つ前の Qwen3-VL 世代のみ。ClinFusion-32B は 57.34%、Qwen3-VL-Instruct-32B は 53.85% で、共通 43 ベンチ中 31 で勝つ。「ドメイン学習がもたらす改善は、一般基盤モデルの 1 世代更新より小さい」と論文は結論づける。

**(2) タスク種別をまたぐ大きな性能の不均一**(p.9, Fig. 4b):

- 68 モデルの平均は、テキストのみの理解 8 ベンチで 68.93%、マルチモーダル理解 24 ベンチで 44.59%。マルチモーダル内でも総合 5 ベンチは 63.02%、マルチフレーム 1 ベンチは 50.26%、知識集約的 2 ベンチは 48.93%、専門マルチモーダル 15 ベンチは 40.09% と、総合から専門へ急落する。医療視覚グラウンディングが最も弱く、MedSG-Bench のモデル平均は 5.56%。
- 医療推論 7 ベンチの平均は 36.36% で、マルチモーダル理解（44.59%）・テキストのみ理解（68.93%）より低い。複数ステップの意思決定を要する実臨床ワークフローでは平均 31.97% まで下がる。
- 論文はここから学習データの 2 つのギャップを読み取る。第 1 に、高品質でモダリティバランスの取れた対応付きマルチモーダルデータが公開では不足し、マルチモーダル理解に持続的な弱点が残る。第 2 に、単一ターン・完全情報の質問と短い回答が学習データで優勢で、情報を求める・ターンをまたいで不確実性を扱う教師がほとんどない(p.9)。

**(3) モデルファミリーごとの偏り**(p.9-10, Fig. 4c, 4e):

- Qwen3-VL の 9 モデルは、総合テキスト・医療試験・多言語の 8 ベンチで平均 80.92% だが、VQA-RAD・SLAKE・PathVQA の放射線・病理 VQA では 59.65% と、22 の医療 MLLM の平均 62.86% を下回る。Alibaba DAMO の ClinFusion と Lingshu は、この 3 ベンチで平均 75.66%（全モデル平均より 14.82% 高い）だが、専門マルチモーダル理解 15 ベンチでは 44.55% で、全モデル平均に対する優位は 4.47% に縮む。Hulu-Med の 5 モデルは、この 3 つの VQA と PMC-VQA で平均 74.30% だが、知識集約的理解では 48.95%(p.9-10)。
- 同一ファミリー内でのスケーリングは主にテキスト能力を伸ばす。10 シリーズにわたり、最大モデルは最小モデルに対し、テキストのみ理解で 9.90%、テキストのみ推論で 12.37% 伸びるが、マルチモーダル理解は 4.34% のみ(p.10)。Fig. 4e のキャプションでは、モデル規模を増やしたときのマルチモーダル理解の平均上昇が一般シリーズで 5.96%、医療シリーズで 2.73% で、テキスト系カテゴリでは 9.56% から 13.58% とされる(p.31)。論文はこれを、一般コーパスに放射線・病理 VQA が少ない Qwen3-VL、放射線・病理 VQA を持つ DAMO 系、放射線・生物医学文献図の VQA を持つ Hulu-Med という、学習データ構成の違いの反映と解釈する(p.10。論文は「likely」と述べる)。

**(4) reasoning モードは知覚を改善しない**(p.10, Fig. 4d):

- 一般 MLLM のうち reasoning モデル（Qwen3-VL-Thinking と Intern-S1 の各シリーズ、GPT-6.2-Sol の 8 モデル）は、テキスト推論・知識課題で大きく伸びるが画像知覚では伸びない。45 コアベンチ平均は reasoning 群 55.35%、非 reasoning 群（Qwen3-VL-Instruct、InternVL3.5、Gemma-4 シリーズなど 21 モデル）50.81%。reasoning 群が高いのは医療推論 +9.62%、総合テキスト理解 +7.70%、知識集約的理解 +16.01% で、これら 3 カテゴリの 14 ベンチすべてで上回る。
- 知覚系 4 カテゴリでは一貫した差がない。総合マルチモーダル理解 65.92% 対 67.68%、マルチフレーム理解 50.07% 対 53.08%、専門マルチモーダル理解 44.22% 対 43.08%。医療視覚グラウンディングの優位（14.86% 対 8.43%）は主に GPT-6.2-Sol（MedSG-Bench 64.25%）による。他の 7 つの reasoning モデルは平均 7.80%。知覚ベンチ 22 件を等重みにすると、2 群は 48.09% 対 47.55% で差は 0.54% のみ。
- 同一バックボーン内でも、reasoning モードは知覚を改善せず、むしろ損なう。Qwen3-VL の同サイズ・同バックボーンの 4 ペアすべてで、Thinking 版は知識集約的理解と医療推論で伸びる一方、総合・専門マルチモーダル理解では落ちる。医療 MLLM では、Lingshu-7B・32B と同バックボーンの QoQ-Med-VL（推論モデル 2 種）が、総合マルチモーダル理解で平均 13.55% 落ち、医療推論では 5.35% の低下にとどまる(p.10)。

#### 3.2.2 Sage-Med-Preview の結果(p.10-12)

比較対象の 12 モデルは 3 シリーズ: OSS 7B〜30B（Qwen3.8-27B、InternVL3.5-30B-A3B、ClinFusion-8B、Hulu-Med-30B-A3B）、OSS 30B 超（Intern-S2-Preview-35B-A3B、Qwen3.5-35B-A3B、ClinFusion-32B、Hulu-Med-235B-A22B）、プロプライエタリ（GPT-5.4、Claude-Opus-4.6、Gemini-2.5-Flash、GPT-6.2-Sol）。以降の節と 3.3 でこの 12 モデルを使う(p.10)。

**医療マルチモーダル理解**(p.10):

- 3 カテゴリ 8 ベンチの平均は Sage-Med-Preview が 75.61% で、OSS 8 モデルの平均の最大 71.46%（ClinFusion-32B）を上回る。Claude-Opus-4.6（67.74%）、GPT-5.4（67.22%）、Gemini-2.5-Flash（65.22%）も上回る。
- 総合マルチモーダル 5 ベンチの平均は 80.05% で 12 比較対象すべてを上回る（Hulu-Med-235B-A22B 78.37%、GPT-6.2-Sol 76.81%）。OmniMedVQA は 95.54% で 12 比較対象すべてより高い。GMAI-MMBench の validation と test は 70.07% と 71.26% で、OSS 8 モデルと GPT-5.4・Claude-Opus-4.6・Gemini-2.5-Flash を上回る。
- 知識集約・マルチフレーム・ClinHallu を表すレーダー図で、7B〜30B シリーズに対し 7 軸すべてで上回る。知識集約の平均は 69.54% で、OSS 8 モデル（最大 61.64%、Intern-S2-Preview-35B-A3B）と GPT-5.4（67.09%）を上回る。MedFrameQA は 65.52% で、GPT-6.2-Sol の 62.78% を含むプロプライエタリ 4 モデルすべてを上回る。

**専門マルチモーダル理解**(p.10-11, Fig. 6):

- 15 ベンチ平均は Sage-Med-Preview が 59.81%、OSS 8 モデルの最大は Intern-S2-Preview-35B-A3B の 51.62% と Hulu-Med-235B-A22B の 51.55%。GPT-5.4（54.27%）、Claude-Opus-5.5（52.95%）、Gemini-2.5-Flash（48.29%）、Claude-Opus-4.6（46.94%）よりも高い。各 OSS モデルに少なくとも 11/15 ベンチで勝ち、Claude-Opus-4.6 には 13 ベンチで勝つ。
- 5 モダリティ・9 ベンチ（Fundus-MMBench・UWF-DR、PET-Bench、TemMed-Bench、MMOral-OPG-Bench・PlaTiF、FETAL-GAUGE・SMC-LUD、SurgWound-Bench）で OSS 8 モデルすべてを上回る。そのうち 2 つでは 15 モデルすべてを上回る。
- 胸部 X 線の経時変化評価で TemMed-Bench は 46.55%（GPT-6.2-Sol は 40.01%）。B モード超音波の肝病変分類 SMC-LUD は 99.81%（ClinFusion-8B は 72.78%）。TemMed-Bench のサブタスク表（下表）では、時間変化 VQA の正解率 91.15% が Gemini-4-Argon の 83.25% を上回る。レポート生成の BLEU-1・ROUGE-L・METEOR は 14 モデルすべてを上回る(p.11, Fig. 6c)。

**医療言語理解・知識・ハルシネーション識別**(p.11):

- 総合テキスト理解・医療試験・多言語の 8 ベンチ平均は Sage-Med-Preview が 89.58% で、Intern-S2-Preview-35B-A3B（87.43%）、GPT-5.4（85.86%）、Claude-Opus-4.6（85.84%）を上回る。PubMedQA と CMB は 81.00% と 92.50% で 12 比較対象すべてを上回る。中国語 3 ベンチ（CMB、CMExam、CMMLU）の平均は 92.35% で、GPT-6.2-Sol の 91.79%、Intern-S2-Preview-35B-A3B の 91.31% を含む 12 比較対象すべてを上回る。
- MMedBench の中国語正解率は 96.12%（Intern-S2-Preview-35B-A3B は 94.78%）、全体は 91.71% で、OSS 8 モデル（最大 90.01%）と GPT-5.4（91.34%）を上回る。ClinHallu は 77.48% で、OSS 8 モデル（最大 74.76%、Qwen3.5-35B-A3B）と、Claude-Opus-4.6（76.20%）、GPT-5.4（75.90%）、Gemini-2.5-Flash（71.63%）を上回る。

**臨床レポート生成**(p.11):

- RaTEScore は CheXpert Plus で 53.20%（Intern-S2-Preview-35B-A3B は 53.10%）で 12 比較対象すべてを上回り、MIMIC-CXR は 54.63% で 11 比較対象を上回る。MIMIC-CXR の BLEU-3・BLEU-4・ROUGE-1・ROUGE-2・ROUGE-L は 12 比較対象すべてを上回り、ROUGE-L は 33.37%（Intern-S2-Preview-35B-A3B は 31.90%）。3 ベンチ平均で、BLEU-3・BLEU-4・ROUGE-1・ROUGE-2・ROUGE-L はプロプライエタリ 4 モデルすべてを上回り、平均 ROUGE-L は 37.14%（GPT-6.2-Sol は 35.09%）。
- 3 ベンチ × 指標の 27 組で、Claude-Opus-4.6・Gemini-2.5-Flash・Hulu-Med-30B-A3B の各々に対して 26 組、ClinFusion-32B に対して 24 組、GPT-5.4 に対して 23 組、Hulu-Med-235B-A22B に対して 21 組で上回る。

**医療視覚グラウンディング**(p.11-12, Fig. 5b):

- MedSG-Bench と、付録 S2.3 の 8 つの局所化タスク（超音波・CT・MRI・PET・X 線血管造影・大腸内視鏡・病理）の mIoU を 6 モデルで比べ、Sage-Med-Preview は他 5 モデルを 9 ベンチすべてで上回る。8 局所化タスクの平均 mIoU は 36.45%（Intern-S2-Preview-35B-A3B 25.63%、ClinFusion-32B 20.28%、Hulu-Med-235B-A22B 13.91%、Hulu-Med-30B-A3B 13.86%、Lingshu-32B 5.04%）。腎 CT の病変局所化 RCC-AID は 58.20%（他 5 モデルの最大は 27.76%）。
- MedSG-Bench では、68 のマルチモーダルモデルの ACC@.5 平均が 5.56% にとどまる。Sage-Med-Preview は ACC@.5 30.74%（OSS 8 モデルの最大は Intern-S2-Preview-35B-A3B の 28.22%）、GPT-5.4・Claude-Opus-4.6・Gemini-2.5-Flash は 9.57% 以下。より厳しい ACC@.7 では 16.93%（OSS の最大 11.55%）。

**実臨床ワークフローと推論**(p.12, Fig. 7d-e):

- LiveClin は症例を評価から経過観察まで追い、全問正解の症例のみを正解とする。Sage-Med-Preview の症例正解率は 47.48%、問題正解率は 84.83%。30B 超シリーズの最大は Hulu-Med-235B-A22B の 40.23% と 81.88%、Gemini-2.5-Flash は 41.22% と 83.16%。
- MedR-Bench は検査推奨・診断・治療計画を、シングルターン・フリーターン・オラクル設定で評価する。OneTurn は 52.14% で、InternVL3.5-30B-A3B、ClinFusion-8B、Hulu-Med-30B-A3B、Hulu-Med-235B-A22B を上回る。OracleTreatment は 29.03% で、Qwen3.8-27B、ClinFusion-8B、Hulu-Med-30B-A3B、ClinFusion-32B を上回る。
- 医療推論 7 ベンチ(Fig. 7a)の平均は 49.39% で、OSS 8 モデルのうち 7 モデルを上回る（Intern-S2-Preview-35B-A3B 48.97%、Hulu-Med-30B-A3B 48.85%、Qwen3.8-27B 47.21%）。MMLU-Pro-Med は 80.07% で、OSS 8 モデル・GPT-5.4・Gemini-2.5-Flash を上回る。Medbullets・SuperGPQA-Med・MedXpertQA は 75.81%・59.35%・38.53%（7B〜30B シリーズの最大は 71.27%・48.13%・36.82%）。論文は、7B〜30B シリーズに対しては 7 ベンチ中 4 ベンチで上回ると述べる(p.12)。

#### 3.3 非公開データでのマルチセンター評価(p.12-14, Fig. 8)

13 ベンチ・16 タスク・14 病院・機関(Table S13)。PET/CT 以外はトレーニングデータから機関・症例の両レベルで分離されており、「未見」の結果は PET/CT を除く。同じ 12 比較対象と比べる(p.12)。

- 未見の理解 12 タスクから 14 スコアが得られる。Lung-DP と EndoLoc は Hulu-Med-30B-A3B、Intern-S2-Preview-35B-A3B、ClinFusion-32B、Hulu-Med-235B-A22B の 4 モデルしか結果がない。全 12 比較対象が完了する 9 タスク 11 スコアでは、Sage-Med-Preview の平均が 57.72% で、GPT-6.2-Sol の 51.24% を上回り、他の 11 比較対象は最大 42.97%。14 スコア全体では 58.55%、完全な結果をもつ 4 比較対象は最大 45.61%。14 スコア中 5 つで、結果をもつ全比較対象を上回る(p.12)。
- **Melanoma 転移転帰予測**: 76.80% で 12 比較対象中 11 を上回る（GPT-6.2-Sol 75.26%、Qwen3.5-35B-A3B 74.74%、Intern-S2-Preview-35B-A3B 72.94%、Hulu-Med-30B-A3B 72.42%、Claude-Opus-4.6 71.91%、GPT-5.4 59.79%）(p.12)。
- **眼底の疾患分類・レポート生成**: 疾患分類 70.70%（Hulu-Med-30B-A3B 69.60%、Intern-S2-Preview-35B-A3B 64.10%、Qwen3.5-35B-A3B 59.71%、GPT-5.4 57.14%）で 12 中 10 を上回る。レポート生成の ROUGE-2 は 13.79% で OSS 8 モデル（最大 ClinFusion-8B 13.55%）と、Claude-Opus-4.6（11.96%）・Gemini-2.5-Flash（11.16%）を上回る(p.12-13)。
- **鼻咽頭がん（NPC）病期分類（MRI）**: スライドレベル 62.70%（GPT-6.2-Sol 57.79%、InternVL3.5-30B-A3B 52.05%、Hulu-Med-235B-A22B 51.97%、Intern-S2-Preview-35B-A3B 50.41%）で 12 比較対象すべてを上回る。患者レベルは 49.18%（GPT-6.2-Sol 43.44%、Intern-S2-Preview-35B-A3B 31.15%、GPT-5.4 27.87%）で 10 を上回る。2 レベル平均は 55.94%（GPT-6.2-Sol 50.62%、Qwen3.5-35B-A3B 49.67%）(p.13)。
- **整形外科入院診断（Ortho-Admission、EHR ノートのテキストのみ）**: 61.25% で 12 中 9 を上回る（GPT-5.4・Gemini-2.5-Flash 60.00%、Hulu-Med-235B-A22B 58.75%、Intern-S2-Preview-35B-A3B・Qwen3.5-35B-A3B 55.00%）(p.13)。
- **肺炎の検出・局所化（胸部 X 線）**: ACC@.3 61.41%・mIoU 44.18% で両指標とも 12 中 11 を上回る。OSS の最大は Qwen3.5-35B-A3B の 56.52% と 40.92%、Claude-Opus-4.6 は 52.17% と 33.86%。医療 MLLM（Hulu-Med、ClinFusion）は ACC@.3 30.43% 以下・mIoU 19.69% 以下(p.13)。
- **術中注視領域の局所化（Surg-Attention、腹腔鏡）**: ACC@.3 78.85%・mIoU 48.50% で 12 比較対象すべてを上回る。最強の比較対象は GPT-5.4 の 58.90% と 35.06%。Hulu-Med-30B-A3B と ClinFusion-8B は ACC@.3 が 42.90% と 38.35%。論文は、公開データと社内データでのグラウンディング教師が未見の術中場面へ転移したと解釈する(p.13)。
- **耳疾患分類（耳鏡）**: 41.40% で 12 比較対象すべてを上回る（Hulu-Med-235B-A22B 27.95%、Hulu-Med-30B-A3B 27.10%、ClinFusion-32B 26.90%、Qwen3.8-27B 26.05%、GPT-6.2-Sol 23.00%、Gemini-2.5-Flash 22.30%）(p.13)。
- **頭蓋内腫瘍分類（複数 MRI 画像の統合）**: 40.00% で 12 中 10 を上回る（GPT-5.4 37.14%、Intern-S2-Preview-35B-A3B と Claude-Opus-4.6 が 34.29%、Qwen3.5-35B-A3B 32.86%、Hulu-Med-235B-A22B 30.00%）(p.13)。
- **肺の診断・進行（Lung-DP）と内視鏡部位認識（EndoLoc、27 選択肢）**: 結果をもつ 4 モデルのみとの比較。間隔進行は 82.10%（Hulu-Med-235B-A22B 80.86%、Hulu-Med-30B-A3B 80.25%、Intern-S2-Preview-35B-A3B 64.81%、ClinFusion-32B 56.79%）(p.13)。
- **肺 CT レポート生成（Lung-Cancer）**: RaTEScore 66.52% で 12 中 9 を上回る（Hulu-Med-235B-A22B 66.13%、Qwen3.8-27B 65.74%、GPT-5.4 64.32%、GPT-6.2-Sol 58.80%、Claude-Opus-4.6 58.56%）。ROUGE-2 は 13.81% で 12 中 9 を上回る(p.13-14)。
- **口腔内写真レポート生成（Intraoral）**: ROUGE-1 32.21%・ROUGE-2 8.25%・ROUGE-L 28.59% で 3 指標とも 12 比較対象すべてを上回る（比較対象の最大はそれぞれ 30.45%・7.32%・26.95%）。RaTEScore 54.15% はプロプライエタリ 4 モデル（最高 GPT-5.4 の 53.36%）と、Intern-S2-Preview-35B-A3B（52.63%）・Hulu-Med-235B-A22B（52.59%）を上回る。BLEU-4 は 1.61% で 12 中 11 を上回る(p.14)。
- **PET/CT レポート生成**: 医師が書いた 133 件の参照レポートと比較する。BLEU-4 7.88%・ROUGE-2 13.66% で、両指標とも 12 中 11 を上回る。RaTEScore 66.90% は 12 中 10 を上回る（Qwen3.5-35B-A3B 66.28%、GPT-5.4 65.44%、Hulu-Med-235B-A22B 64.49%、GPT-6.2-Sol 64.38%、Claude-Opus-4.6 57.27%、Gemini-2.5-Flash 46.78%）(p.14)。

#### 主結果の全表

以下、論文の Table 1〜9 を全行転記する。値は OCR ではなく PDF 原本の機械抽出（語座標とフォントで太字、罫線で下線を判定）を正とし、ページ画像で構造を照合した。表記は **太字**＝その列の最良、<u>下線</u>＝2 位（論文の凡例どおり）。「–」は利用不可。小数表記（0〜1 のスコア）は論文のまま。Table 1〜6 の Sage-Med-Preview の行は各表の末尾にある。

**Table 1 総合マルチモーダル理解・知識集約的理解・マルチフレーム理解・医療視覚グラウンディング**（OmniMed=OmniMedVQA、MedFrame=MedFrameQA、MMMU Pro-Med の 4-opt./10-opt.＝4 択・10 択設定。MedSG-Bench は IoU 閾値 0.3・0.5・0.7 の正解率 ACC@.3/.5/.7 と平均 IoU）:

| Model | Size | OmniMed | PMC-VQA | GMAI-MMBench val | GMAI-MMBench test | VQA-RAD | SLAKE | MMMU-Med val | MMMU-Med test | MMMU Pro-Med 4-opt. | MMMU Pro-Med 10-opt. | MMMU Pro-Med vision | MedFrame | MedSG ACC@.3 | MedSG ACC@.5 | MedSG ACC@.7 | MedSG mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **General MLLMs** | | | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.7441 | 0.5692 | 0.4560 | 0.4523 | 0.6807 | 0.6394 | 0.4533 | 0.4252 | 0.3846 | 0.2308 | 0.1189 | 0.4532 | 0.0002 | 0.0000 | 0.0000 | 0.0009 |
| LLaVA-OneVision-1.5 | 8B | 0.7164 | 0.5833 | 0.4213 | 0.4248 | 0.6430 | 0.5941 | 0.6133 | 0.5519 | 0.4965 | 0.3287 | 0.2133 | 0.5093 | 0.0017 | 0.0005 | 0.0003 | 0.0044 |
| MiniCPM-V 2.6 | 8B | 0.6955 | 0.6560 | 0.4319 | 0.4253 | 0.5831 | 0.6328 | 0.4533 | 0.3830 | 0.3182 | 0.1888 | 0.1224 | 0.4784 | 0.0000 | 0.0001 | 0.0000 | 0.0000 |
| Intern-S1-mini | 8B | 0.8254 | 0.5440 | 0.5138 | 0.5297 | 0.6253 | 0.7044 | 0.6800 | 0.6981 | 0.6713 | 0.5245 | 0.4441 | 0.4598 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| InternVL3.5 | 8B | 0.8928 | 0.5909 | 0.5890 | 0.6047 | 0.6519 | 0.7521 | 0.6533 | 0.5982 | 0.5455 | 0.3916 | 0.3217 | 0.5861 | 0.1695 | 0.0816 | 0.0307 | 0.1262 |
| Qwen3-VL-Instruct | 4B | 0.7769 | 0.5187 | 0.5363 | 0.5268 | 0.5698 | 0.6958 | 0.5867 | 0.5662 | 0.4161 | 0.3217 | 0.3042 | 0.4307 | 0.1194 | 0.0298 | 0.0090 | 0.0867 |
| Qwen3-VL-Instruct | 8B | 0.7729 | 0.5443 | 0.5376 | 0.5419 | 0.6253 | 0.7139 | 0.6333 | 0.6393 | 0.4476 | 0.3427 | 0.3497 | 0.4349 | 0.1218 | 0.0380 | 0.0064 | 0.0928 |
| Qwen3-VL-Thinking | 8B | 0.7100 | 0.5078 | 0.4752 | 0.4861 | 0.6098 | 0.6705 | 0.7200 | 0.6284 | 0.6014 | 0.4860 | 0.4755 | 0.4423 | 0.0808 | 0.0278 | 0.0078 | 0.0644 |
| Qwen3.5 | 4B | 0.8145 | 0.5779 | 0.5945 | 0.6025 | 0.7051 | 0.7837 | 0.7600 | 0.7163 | 0.6678 | 0.6154 | 0.3986 | 0.5202 | 0.0925 | 0.0355 | 0.0087 | 0.0743 |
| Qwen3.5 | 9B | 0.8249 | 0.5997 | 0.6101 | 0.6117 | 0.7273 | 0.7970 | 0.7200 | 0.6826 | 0.6958 | 0.5979 | 0.4720 | 0.5324 | 0.1038 | 0.0429 | 0.0124 | 0.0805 |
| **— Models > 10B —** | | | | | | | | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.6588 | 0.5381 | 0.4958 | 0.5029 | 0.5588 | 0.6562 | 0.4667 | 0.5017 | 0.4126 | 0.2273 | 0.1364 | 0.4921 | 0.0002 | 0.0000 | 0.0000 | 0.0008 |
| Llama 3.2-Vision | 90B | 0.7410 | 0.5600 | 0.5468 | 0.5534 | 0.6009 | 0.6867 | 0.5867 | 0.5925 | 0.4895 | 0.3811 | 0.1503 | 0.5282 | 0.0000 | 0.0001 | 0.0000 | 0.0000 |
| Intern-S1 | 235B-A22B | 0.8331 | 0.5903 | 0.5969 | 0.6054 | 0.6430 | 0.7335 | 0.8000 | 0.7180 | 0.7413 | 0.6014 | 0.5524 | 0.5037 | 0.1729 | 0.0789 | 0.0247 | 0.1346 |
| Intern-S1-Pro | 1T-A22B | 0.8335 | 0.5947 | 0.6035 | 0.6225 | 0.6829 | 0.7412 | <u>0.8133</u> | 0.7700 | 0.7308 | 0.6503 | 0.6014 | 0.5409 | 0.2548 | 0.1140 | 0.0326 | 0.1777 |
| Intern-S2-Preview | 35B-A3B | 0.9112 | 0.6615 | 0.6842 | 0.6880 | 0.7184 | 0.8305 | 0.7067 | 0.6587 | 0.6189 | 0.5245 | 0.5070 | 0.5872 | <u>0.4699</u> | 0.2822 | 0.1155 | 0.3073 |
| InternVL3.5 | 14B | 0.8907 | 0.6065 | 0.6169 | 0.6295 | 0.6918 | 0.7383 | 0.6333 | 0.6370 | 0.5874 | 0.4441 | 0.3462 | 0.5728 | 0.2552 | 0.1417 | 0.0505 | 0.1757 |
| InternVL3.5 | 38B | 0.8977 | 0.6387 | 0.6371 | 0.6492 | 0.7140 | 0.7603 | 0.7333 | 0.6547 | 0.6014 | 0.4301 | 0.3811 | 0.5626 | 0.2220 | 0.1187 | 0.0508 | 0.1636 |
| InternVL3.5 | 20B-A4B | 0.8813 | 0.6103 | 0.6009 | 0.6171 | 0.6585 | 0.7006 | 0.6000 | 0.5422 | 0.5420 | 0.4091 | 0.2552 | 0.5738 | 0.1659 | 0.0913 | 0.0398 | 0.1279 |
| InternVL3.5 | 30B-A3B | 0.9165 | 0.6364 | 0.6382 | 0.6585 | 0.6807 | 0.8166 | 0.6600 | 0.6433 | 0.5804 | 0.4406 | 0.3427 | 0.5875 | 0.2475 | 0.1406 | 0.0622 | 0.1750 |
| Qwen3-VL-Instruct | 32B | 0.7759 | 0.5751 | 0.5670 | 0.5597 | 0.6829 | 0.7603 | 0.6933 | 0.6416 | 0.5734 | 0.4406 | 0.4476 | 0.5209 | 0.1360 | 0.0428 | 0.0113 | 0.0982 |
| Qwen3-VL-Thinking | 32B | 0.6132 | 0.5455 | 0.5396 | 0.5507 | 0.6408 | 0.7144 | 0.7467 | 0.6581 | 0.6573 | 0.5559 | 0.5315 | 0.4942 | 0.2385 | 0.1209 | 0.0414 | 0.1624 |
| Qwen3-VL-Instruct | 30B-A3B | 0.7978 | 0.5303 | 0.5727 | 0.5843 | 0.6696 | 0.7541 | 0.7067 | 0.6798 | 0.5280 | 0.3951 | 0.2448 | 0.5065 | 0.2613 | 0.0907 | 0.0260 | 0.1781 |
| Qwen3-VL-Thinking | 30B-A3B | 0.7972 | 0.5211 | 0.5356 | 0.5600 | 0.5388 | 0.7030 | 0.7667 | 0.6986 | 0.6818 | 0.5490 | 0.5070 | 0.4469 | 0.2470 | 0.0957 | 0.0264 | 0.1681 |
| Qwen3-VL-Instruct | 235B-A22B | 0.8109 | 0.5879 | 0.6029 | 0.6093 | 0.7761 | 0.7837 | 0.7333 | 0.7061 | 0.6329 | 0.4650 | 0.3951 | 0.5230 | 0.1606 | 0.0621 | 0.0178 | 0.1151 |
| Qwen3-VL-Thinking | 235B-A22B | 0.7702 | 0.5625 | 0.5721 | 0.5799 | 0.6319 | 0.7555 | 0.7933 | 0.7266 | 0.7063 | 0.6329 | 0.5839 | 0.4897 | 0.2436 | 0.1089 | 0.0320 | 0.1671 |
| Qwen3.5 | 35B-A3B | 0.8719 | 0.6626 | 0.6398 | 0.6388 | 0.7672 | 0.7741 | 0.7267 | 0.6724 | 0.6014 | 0.4825 | 0.4615 | 0.5398 | 0.2665 | 0.1008 | 0.0294 | 0.1847 |
| Qwen3.8 | 27B | 0.8798 | 0.6192 | 0.6018 | 0.6114 | 0.7007 | 0.7650 | 0.6867 | 0.6781 | 0.6224 | 0.4790 | 0.4790 | 0.6117 | 0.4212 | 0.2415 | 0.1047 | 0.2889 |
| Gemma-4-IT | 31B | 0.8009 | 0.6064 | 0.6002 | 0.6072 | 0.6874 | 0.7545 | 0.7200 | 0.7055 | 0.6643 | 0.5979 | 0.1993 | 0.5956 | 0.3863 | 0.2303 | 0.1204 | 0.2687 |
| **General understanding–generation models** | | | | | | | | | | | | | | | | | |
| Janus-Pro | 7B | 0.5702 | 0.3966 | 0.3771 | 0.3703 | 0.4945 | 0.5621 | 0.3867 | 0.3487 | 0.3252 | 0.1993 | 0.1224 | 0.4669 | 0.0007 | 0.0003 | 0.0002 | 0.0013 |
| BAGEL | 14B-A7B | 0.7522 | 0.6088 | 0.4754 | 0.4801 | 0.6984 | 0.6724 | 0.5533 | 0.5177 | 0.5070 | 0.3706 | 0.3287 | 0.5384 | 0.1008 | 0.0331 | 0.0075 | 0.0788 |
| MMaDA-Base | 8B | 0.3072 | 0.3421 | 0.2723 | 0.2727 | 0.3326 | 0.2273 | 0.3200 | 0.2500 | 0.2098 | 0.1573 | 0.0839 | 0.3423 | 0.0169 | 0.0084 | 0.0040 | 0.0119 |
| Show-o2 | 7B | 0.7505 | 0.5406 | 0.4029 | 0.4023 | 0.5987 | 0.5573 | 0.4667 | 0.4486 | 0.3531 | 0.2483 | 0.1538 | 0.5230 | 0.0000 | 0.0000 | 0.0000 | 0.0004 |
| Lumina-DiMOO | 8B | 0.4315 | 0.3372 | 0.3035 | 0.3106 | 0.3392 | 0.3013 | 0.2600 | 0.1336 | 0.3566 | 0.1993 | 0.1573 | 0.4374 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| InternVL-U | 4B | 0.7851 | 0.5589 | 0.5053 | 0.5218 | 0.6009 | 0.6839 | 0.4800 | 0.4669 | 0.4301 | 0.3252 | 0.1573 | 0.4325 | 0.0431 | 0.0197 | 0.0093 | 0.0448 |
| SenseNova-U1-MoT | 8B | 0.7743 | 0.5938 | 0.5286 | 0.5472 | 0.6541 | 0.7225 | 0.6200 | 0.5776 | 0.5664 | 0.4231 | 0.2203 | 0.5174 | 0.4434 | 0.2781 | 0.1439 | 0.3089 |
| Lance | 3B | 0.3858 | 0.3106 | 0.2958 | 0.2919 | 0.3769 | 0.3138 | 0.2467 | 0.2300 | 0.3042 | 0.1154 | 0.1538 | 0.4697 | 0.0072 | 0.0030 | 0.0016 | 0.0047 |
| **Medical MLLMs** | | | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.2964 | 0.2670 | 0.2580 | 0.2655 | 0.2106 | 0.3056 | 0.0267 | 0.0251 | 0.2622 | 0.1434 | 0.1329 | 0.1421 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LLaVA-Med | 7B | 0.4467 | 0.2947 | 0.3185 | 0.3200 | 0.4368 | 0.4823 | 0.3533 | 0.2751 | 0.3322 | 0.1643 | 0.1678 | 0.3928 | 0.1293 | 0.0413 | 0.0100 | 0.1025 |
| HuatuoGPT-V | 7B | 0.7546 | 0.5340 | 0.5112 | 0.5171 | 0.6718 | 0.6882 | 0.5200 | 0.4932 | 0.4755 | 0.3112 | 0.1608 | 0.5079 | 0.1343 | 0.0408 | 0.0162 | 0.1020 |
| GMAI-VL | 7B | <u>0.9403</u> | 0.5591 | 0.6235 | 0.6362 | 0.5854 | 0.6523 | 0.4400 | 0.4281 | 0.3671 | 0.2587 | 0.1364 | 0.4826 | 0.0160 | 0.0091 | 0.0035 | 0.0117 |
| BiMediX2 | 8B | 0.6337 | 0.4361 | 0.3545 | 0.3647 | 0.5477 | 0.5755 | 0.3933 | 0.4195 | 0.3706 | 0.2552 | 0.1434 | 0.3904 | 0.0088 | 0.0007 | 0.0001 | 0.0089 |
| MedVLM-R1 | 2B | 0.7701 | 0.4897 | 0.4154 | 0.4294 | 0.4878 | 0.5688 | 0.4000 | 0.3522 | 0.3182 | 0.2238 | 0.1783 | 0.4269 | 0.0003 | 0.0002 | 0.0000 | 0.0020 |
| MedGemma-IT | 4B | 0.6938 | 0.4929 | 0.4501 | 0.4600 | 0.7162 | 0.7713 | 0.5200 | 0.4344 | 0.3951 | 0.2832 | 0.1643 | 0.4732 | 0.0128 | 0.0020 | 0.0004 | 0.0173 |
| MedGemma-1.5-IT | 4B | 0.7147 | 0.4904 | 0.4587 | 0.4597 | 0.5854 | 0.6886 | 0.4733 | 0.4463 | 0.4476 | 0.2762 | 0.1818 | 0.3764 | 0.1000 | 0.0292 | 0.0070 | 0.0753 |
| QoQ-Med-VL | 7B | 0.6229 | 0.4783 | 0.4314 | 0.4307 | 0.5876 | 0.6700 | 0.5467 | 0.5034 | 0.4266 | 0.3287 | 0.2832 | 0.3767 | 0.0001 | 0.0000 | 0.0000 | 0.0017 |
| Lingshu | 7B | 0.8285 | 0.5462 | 0.5233 | 0.5352 | 0.6696 | 0.8238 | <u>0.8133</u> | 0.5360 | 0.6119 | 0.3986 | 0.3462 | 0.5752 | 0.0280 | 0.0040 | 0.0003 | 0.0380 |
| Hulu-Med | 7B | 0.8090 | 0.6702 | 0.5413 | 0.5418 | 0.7273 | 0.8204 | 0.5533 | 0.4983 | 0.4720 | 0.2902 | 0.2622 | 0.5517 | 0.0004 | 0.0000 | 0.0000 | 0.0016 |
| ClinFusion | 8B | 0.8984 | 0.6938 | 0.5969 | 0.6011 | 0.7494 | **0.9188** | 0.6400 | 0.5685 | 0.5350 | 0.4126 | 0.3392 | 0.6236 | 0.0845 | 0.0341 | 0.0114 | 0.0652 |
| **— Models > 10B —** | | | | | | | | | | | | | | | | | |
| MedDr | 40B | 0.7321 | 0.1742 | 0.4433 | 0.4540 | 0.6031 | 0.6686 | 0.4533 | 0.4817 | 0.4301 | 0.2972 | 0.1503 | 0.3648 | 0.0555 | 0.0272 | 0.0086 | 0.0408 |
| HuatuoGPT-V | 34B | 0.7394 | 0.5642 | 0.5290 | 0.5424 | 0.6386 | 0.7216 | 0.5733 | 0.5497 | 0.4790 | 0.3706 | 0.1538 | 0.5163 | 0.0256 | 0.0144 | 0.0071 | 0.0181 |
| MedGemma-IT | 27B | 0.5943 | 0.4492 | 0.3789 | 0.3929 | 0.6452 | 0.7402 | 0.5800 | 0.5896 | 0.4336 | 0.3706 | 0.1294 | 0.4514 | 0.0912 | 0.0238 | 0.0025 | 0.0695 |
| QoQ-Med-VL | 32B | 0.6543 | 0.4730 | 0.4290 | 0.4203 | 0.5854 | 0.6686 | 0.6600 | 0.5908 | 0.5455 | 0.4091 | 0.3077 | 0.4283 | 0.0002 | 0.0001 | 0.0000 | 0.0022 |
| Lingshu | 32B | 0.8289 | 0.5526 | 0.5422 | 0.5510 | 0.7583 | 0.8672 | 0.6467 | 0.6159 | 0.5629 | 0.4231 | 0.3427 | 0.5819 | 0.0049 | 0.0003 | 0.0000 | 0.0094 |
| Hulu-Med | 14B | 0.8536 | 0.6911 | 0.5712 | 0.5744 | 0.7428 | 0.8453 | 0.5400 | 0.5377 | 0.4825 | 0.3322 | 0.2727 | 0.5942 | 0.0016 | 0.0004 | 0.0000 | 0.0041 |
| Hulu-Med | 32B | 0.8487 | 0.6960 | 0.5888 | 0.5956 | 0.7827 | 0.8515 | 0.5867 | 0.5970 | 0.5524 | 0.3531 | 0.3392 | 0.5777 | 0.0001 | 0.0000 | 0.0000 | 0.0005 |
| Hulu-Med | 30B-A3B | 0.8557 | 0.7007 | 0.6053 | 0.5993 | 0.7894 | 0.8524 | 0.6067 | 0.6022 | 0.5490 | 0.3671 | 0.3147 | 0.6124 | 0.0296 | 0.0083 | 0.0021 | 0.0307 |
| Hulu-Med | 235B-A22B | 0.8646 | **0.7197** | 0.6231 | 0.6260 | **0.8559** | 0.8539 | 0.6400 | 0.6627 | 0.5664 | 0.4266 | 0.3671 | 0.6054 | 0.0007 | 0.0001 | 0.0000 | 0.0007 |
| ClinFusion | 32B | 0.9111 | <u>0.7178</u> | 0.6158 | 0.6150 | 0.7450 | <u>0.9155</u> | 0.6867 | 0.6370 | 0.6049 | 0.4650 | 0.3741 | **0.6685** | 0.1746 | 0.0565 | 0.0160 | 0.1232 |
| **Medical understanding–generation models** | | | | | | | | | | | | | | | | | |
| HealthGPT-M | 3B | 0.4772 | 0.2022 | 0.3349 | 0.3514 | 0.5721 | 0.5845 | 0.0533 | 0.0365 | 0.2972 | 0.1923 | 0.1993 | 0.1659 | 0.0458 | 0.0245 | 0.0101 | 0.0321 |
| HealthGPT-L | 14B | 0.7646 | 0.5733 | 0.4596 | 0.4606 | 0.6275 | 0.6839 | 0.4800 | 0.4949 | 0.4126 | 0.2937 | 0.1294 | 0.6089 | 0.0598 | 0.0289 | 0.0104 | 0.0420 |
| HealthGPT-XL | 32B | 0.7428 | 0.5389 | 0.4640 | 0.4715 | 0.6541 | 0.6963 | 0.5733 | 0.5211 | 0.5105 | 0.3392 | 0.1399 | 0.5668 | 0.0791 | 0.0367 | 0.0144 | 0.0602 |
| UniMedVL | 14B | 0.8403 | 0.5891 | 0.5635 | 0.5717 | 0.6608 | 0.7770 | 0.4200 | 0.4292 | 0.3986 | 0.2622 | 0.1573 | 0.5033 | 0.0031 | 0.0010 | 0.0002 | 0.0036 |
| **Proprietary MLLMs** | | | | | | | | | | | | | | | | | |
| GPT-4o | – | 0.7106 | 0.5623 | 0.5727 | 0.5688 | 0.6408 | 0.7211 | 0.7267 | 0.6473 | 0.6119 | 0.5105 | 0.3322 | 0.5500 | 0.0002 | 0.0000 | 0.0000 | 0.0022 |
| GPT-5.4 | – | 0.7590 | 0.5745 | 0.5965 | 0.6068 | 0.7406 | 0.8037 | 0.7733 | 0.7237 | 0.6818 | 0.5944 | 0.5035 | 0.5563 | 0.0002 | 0.0000 | 0.0000 | 0.0023 |
| GPT-6.2-Sol | – | 0.8256 | 0.6504 | **0.7448** | **0.7526** | <u>0.7960</u> | 0.8200 | **0.8867** | **0.8938** | **0.8776** | **0.8182** | **0.8042** | 0.6278 | **0.7281** | **0.6425** | **0.5295** | **0.5883** |
| Gemini-2.5-Flash | – | 0.7133 | 0.5615 | 0.5905 | 0.6063 | 0.6741 | 0.7249 | 0.7600 | <u>0.7985</u> | 0.7203 | <u>0.6678</u> | 0.6049 | 0.5019 | 0.2584 | 0.0957 | 0.0234 | 0.1765 |
| Claude-Sonnet-4 | – | 0.6322 | 0.5578 | 0.4426 | 0.4528 | 0.6142 | 0.7111 | 0.7867 | 0.7380 | 0.6573 | 0.5559 | 0.4510 | 0.5388 | 0.0022 | 0.0001 | 0.0000 | 0.0075 |
| Claude-Opus-4.6 | – | 0.7802 | 0.6142 | 0.5560 | 0.5651 | 0.7007 | 0.7536 | 0.7467 | 0.7671 | 0.7273 | 0.6643 | <u>0.6154</u> | 0.5837 | 0.0003 | 0.0001 | 0.0000 | 0.0046 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | **0.9554** | 0.6945 | <u>0.7007</u> | <u>0.7126</u> | 0.7650 | 0.8811 | 0.7800 | 0.7546 | <u>0.7448</u> | 0.6434 | 0.4825 | <u>0.6552</u> | 0.4443 | <u>0.3074</u> | <u>0.1693</u> | <u>0.3173</u> |

(p.40-41, Table 1。原本で Sage-Med-Preview の行は p.41 に続く。)

**Table 2 専門マルチモーダル理解ベンチ**（OmniBrainBench は closed 正解率と open ジャッジ正解率の平均。TemMed-Bench は 3 サブタスクを、画像対選択の正解率・VQA の正解率・レポート生成の BLEU-1/ROUGE-L/METEOR の平均で合成。MMOral=MMOral-OPG-Bench、Fundus=Fundus-MMBench、ChestAg=ChestAgentBench、Ophthal=OphthalWeChat、EchoQA=MIMIC-EchoQA、OmniBr=OmniBrainBench、TemMed=TemMed-Bench、SurgWd=SurgWound-Bench、SurgVid=SurgeryVideoQA、PET=PET-Bench、FETAL=FETAL-GAUGE）:

| Model | Size | PathVQA | MMOral | Fundus | ChestAg | Ophthal | EchoQA | OmniBr | TemMed | SurgWd | SurgVid | PET | FETAL | PlaTiF | UWF-DR | SMC-LUD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **General MLLMs** | | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.3733 | 0.2320 | 0.3661 | 0.3044 | 0.4518 | 0.4228 | 0.2848 | 0.2867 | 0.3725 | 0.1198 | 0.3403 | 0.2990 | 0.1568 | 0.4172 | 0.5074 |
| LLaVA-OneVision-1.5 | 8B | **0.7375** | 0.3265 | 0.3484 | 0.6756 | 0.5305 | 0.5000 | 0.3020 | 0.2720 | 0.2975 | 0.2076 | 0.3061 | 0.2195 | 0.2684 | 0.4448 | 0.5556 |
| MiniCPM-V 2.6 | 8B | 0.3526 | 0.2797 | 0.2935 | 0.6368 | 0.5521 | 0.3521 | 0.2454 | 0.2424 | 0.2779 | 0.1341 | 0.2542 | 0.2285 | 0.1639 | 0.3896 | 0.4963 |
| Intern-S1-mini | 8B | 0.4580 | 0.4051 | 0.4565 | 0.5956 | 0.4799 | 0.3392 | 0.4254 | 0.1441 | 0.3313 | 0.2619 | 0.3710 | 0.2886 | 0.0831 | 0.4387 | 0.4796 |
| InternVL3.5 | 8B | 0.4487 | 0.2535 | 0.4694 | 0.6896 | 0.6078 | 0.5048 | 0.4488 | 0.3250 | 0.3448 | 0.1726 | 0.3584 | 0.3254 | 0.2542 | 0.5521 | 0.4944 |
| Qwen3-VL-Instruct | 4B | 0.4024 | 0.2872 | 0.4468 | 0.5420 | 0.5994 | 0.3601 | 0.3633 | 0.2926 | 0.3036 | 0.1869 | 0.4340 | 0.3777 | 0.2708 | 0.5982 | 0.4111 |
| Qwen3-VL-Instruct | 8B | 0.4270 | 0.3770 | 0.4565 | 0.5484 | 0.6228 | 0.4582 | 0.3607 | 0.2821 | 0.3225 | 0.2313 | 0.5123 | 0.3087 | 0.3302 | 0.5215 | 0.5019 |
| Qwen3-VL-Thinking | 8B | 0.3282 | 0.3639 | 0.3968 | 0.5088 | 0.6164 | 0.4421 | 0.3773 | 0.1683 | 0.4111 | 0.2483 | 0.4866 | 0.2938 | 0.2613 | 0.5153 | 0.5000 |
| Qwen3.5 | 4B | 0.5434 | 0.3994 | 0.5323 | 0.6924 | 0.5200 | 0.3055 | 0.3577 | 0.2284 | 0.4165 | 0.2852 | 0.4773 | 0.5293 | 0.1235 | 0.7669 | 0.5389 |
| Qwen3.5 | 9B | 0.5732 | 0.4107 | 0.5403 | 0.7428 | 0.5535 | 0.3344 | 0.3631 | 0.2329 | 0.4104 | 0.3271 | 0.5350 | 0.5468 | 0.2375 | 0.7423 | 0.5611 |
| **— Models > 10B —** | | | | | | | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.4684 | 0.2077 | 0.3210 | 0.3660 | 0.4468 | 0.3730 | 0.3473 | 0.2012 | 0.2853 | 0.2246 | 0.3693 | 0.4332 | 0.1520 | 0.3988 | 0.4963 |
| Llama 3.2-Vision | 90B | 0.4980 | 0.3078 | 0.4452 | 0.5644 | 0.4607 | 0.3248 | 0.3581 | 0.0459 | 0.4692 | 0.2762 | 0.4364 | 0.4865 | 0.2827 | 0.6411 | 0.4963 |
| Intern-S1 | 235B-A22B | 0.4876 | 0.4556 | 0.4758 | 0.4888 | 0.5292 | 0.4887 | 0.0261 | 0.1566 | 0.3888 | 0.0931 | 0.5002 | 0.3477 | 0.2185 | 0.6472 | 0.5222 |
| Intern-S1-Pro | 1T-A22B | 0.5002 | 0.3835 | 0.5129 | 0.7400 | 0.5986 | 0.4196 | 0.3887 | 0.3049 | 0.2819 | 0.3007 | 0.5477 | 0.4482 | 0.2850 | 0.6196 | 0.4556 |
| Intern-S2-Preview | 35B-A3B | 0.5688 | 0.3003 | 0.5597 | 0.8436 | 0.6958 | 0.5209 | 0.3543 | 0.3806 | 0.4172 | 0.2800 | 0.5360 | 0.5647 | 0.3729 | 0.6442 | 0.7037 |
| InternVL3.5 | 14B | 0.4273 | 0.3031 | 0.5161 | 0.7620 | 0.6223 | 0.3859 | 0.4220 | 0.3155 | 0.3550 | 0.2317 | 0.4030 | 0.3872 | 0.1663 | 0.6380 | 0.4685 |
| InternVL3.5 | 38B | 0.4886 | 0.3040 | 0.5452 | 0.7644 | 0.6339 | 0.4614 | 0.4196 | 0.3277 | 0.3428 | 0.2649 | 0.3993 | 0.4102 | 0.2874 | 0.6994 | 0.5019 |
| InternVL3.5 | 20B-A4B | 0.4402 | 0.3321 | 0.4823 | 0.7600 | 0.6211 | 0.4871 | 0.3527 | 0.2954 | 0.4124 | 0.1967 | 0.3592 | 0.3693 | 0.2352 | 0.5552 | 0.4926 |
| InternVL3.5 | 30B-A3B | 0.5008 | 0.2413 | 0.4694 | 0.7588 | 0.6565 | 0.4630 | 0.4670 | 0.3270 | 0.3746 | 0.2611 | 0.4682 | 0.4240 | 0.3183 | 0.6442 | 0.4963 |
| Qwen3-VL-Instruct | 32B | 0.4922 | 0.4051 | 0.4629 | 0.6456 | 0.6789 | 0.5064 | 0.4145 | 0.2871 | 0.2860 | 0.3124 | 0.4083 | 0.4181 | 0.3420 | 0.6626 | 0.4963 |
| Qwen3-VL-Thinking | 32B | 0.4261 | 0.4471 | 0.4613 | 0.5448 | 0.6355 | 0.4164 | 0.4671 | 0.1541 | 0.3401 | 0.2950 | 0.5466 | 0.3983 | 0.2945 | 0.5798 | 0.5278 |
| Qwen3-VL-Instruct | 30B-A3B | 0.4276 | 0.3779 | 0.4613 | 0.5912 | 0.6493 | 0.3859 | 0.3993 | 0.2590 | 0.3144 | 0.2724 | 0.5048 | 0.4189 | 0.2043 | 0.5951 | 0.4963 |
| Qwen3-VL-Thinking | 30B-A3B | 0.4440 | 0.3817 | 0.4548 | 0.5392 | 0.6342 | 0.4277 | 0.4208 | 0.1580 | 0.4158 | 0.2886 | 0.5404 | 0.3774 | 0.2019 | 0.4448 | 0.5000 |
| Qwen3-VL-Instruct | 235B-A22B | 0.4542 | 0.3994 | 0.5145 | 0.6660 | 0.6811 | 0.4759 | 0.3579 | 0.2960 | 0.3212 | 0.3195 | 0.5119 | 0.4448 | 0.3302 | 0.6227 | 0.4241 |
| Qwen3-VL-Thinking | 235B-A22B | 0.4081 | 0.4004 | 0.4839 | 0.6064 | 0.5796 | 0.4598 | 0.4728 | 0.1410 | 0.3725 | 0.3429 | 0.5614 | 0.3987 | 0.3397 | 0.5828 | 0.4926 |
| Qwen3.5 | 35B-A3B | 0.6455 | 0.3396 | 0.5161 | 0.8080 | 0.7106 | 0.4325 | 0.3883 | 0.3357 | 0.3901 | 0.3372 | 0.5603 | 0.5630 | 0.3444 | 0.7117 | 0.5500 |
| Qwen3.8 | 27B | 0.4669 | 0.4341 | 0.5242 | 0.7888 | 0.6547 | <u>0.5643</u> | 0.3782 | 0.2682 | 0.4746 | 0.2751 | 0.5560 | 0.5130 | 0.2755 | 0.7117 | 0.5370 |
| Gemma-4-IT | 31B | 0.5309 | 0.3555 | 0.4629 | 0.6788 | 0.6481 | 0.3232 | 0.3368 | 0.3234 | 0.3895 | 0.3316 | 0.4692 | 0.5878 | 0.4561 | 0.6933 | 0.5741 |
| **General understanding–generation models** | | | | | | | | | | | | | | | | |
| Janus-Pro | 7B | 0.3545 | 0.1815 | 0.3629 | 0.3716 | 0.4084 | 0.2765 | 0.2184 | 0.2381 | 0.3807 | 0.0011 | 0.3228 | 0.2132 | 0.0618 | 0.3558 | 0.5037 |
| BAGEL | 14B-A7B | 0.4661 | 0.2760 | 0.3629 | 0.6508 | 0.5376 | 0.4405 | 0.3284 | 0.2578 | 0.4043 | 0.1910 | 0.4062 | 0.3703 | 0.1354 | 0.3957 | 0.5167 |
| MMaDA-Base | 8B | 0.2682 | 0.1497 | 0.2387 | 0.2396 | 0.2178 | 0.2990 | 0.1409 | 0.1642 | 0.2373 | 0.0151 | 0.2151 | 0.2366 | 0.1378 | 0.3006 | 0.5037 |
| Show-o2 | 7B | 0.3517 | 0.2161 | 0.4113 | 0.5680 | 0.4313 | 0.4550 | 0.2890 | 0.2797 | 0.4097 | 0.1274 | 0.3073 | 0.2209 | 0.3302 | 0.3957 | 0.5407 |
| Lumina-DiMOO | 8B | 0.3757 | 0.1300 | 0.2081 | 0.1092 | 0.3119 | 0.3875 | 0.1584 | 0.1620 | 0.3827 | 0.0249 | 0.2132 | 0.2510 | 0.1496 | 0.3988 | 0.5037 |
| InternVL-U | 4B | 0.4157 | 0.2488 | 0.4306 | 0.5312 | 0.5104 | 0.3151 | 0.3124 | 0.2766 | 0.2454 | 0.1323 | 0.3319 | 0.2459 | 0.3278 | 0.5399 | 0.5037 |
| SenseNova-U1-MoT | 8B | 0.4962 | 0.3573 | 0.4565 | 0.6400 | 0.6044 | 0.1768 | 0.3033 | 0.2509 | 0.2718 | 0.2072 | 0.5046 | 0.3037 | 0.2779 | 0.5644 | 0.5463 |
| Lance | 3B | 0.2575 | 0.1235 | 0.2355 | 0.1628 | 0.0999 | 0.2492 | 0.1122 | 0.1987 | 0.0311 | 0.0181 | 0.2055 | 0.3028 | 0.0166 | 0.3988 | 0.4370 |
| **Medical MLLMs** | | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.4889 | 0.1113 | 0.2032 | 0.1392 | 0.0848 | 0.3392 | 0.0891 | 0.0992 | 0.0000 | 0.0053 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| LLaVA-Med | 7B | 0.3114 | 0.1731 | 0.2565 | 0.3264 | 0.2031 | 0.3167 | 0.0458 | 0.2074 | 0.2847 | 0.0957 | 0.2736 | 0.0350 | 0.0000 | 0.3896 | 0.0000 |
| HuatuoGPT-V | 7B | 0.4401 | 0.3012 | 0.3984 | 0.5540 | 0.4673 | 0.3875 | 0.3983 | 0.2706 | 0.4503 | 0.1812 | 0.3526 | 0.3109 | 0.3183 | 0.5828 | 0.4981 |
| GMAI-VL | 7B | 0.4286 | 0.1993 | 0.4806 | 0.5392 | 0.4439 | 0.4646 | 0.4026 | 0.3588 | 0.2955 | 0.1884 | 0.3753 | 0.3098 | 0.1425 | 0.4325 | 0.4981 |
| BiMediX2 | 8B | 0.3562 | 0.2535 | 0.2323 | 0.5180 | 0.4053 | 0.4711 | 0.3021 | 0.2658 | 0.3644 | 0.0106 | 0.2127 | 0.2199 | 0.1663 | 0.3190 | 0.5130 |
| MedVLM-R1 | 2B | 0.3593 | 0.2180 | 0.2613 | 0.4452 | 0.4879 | 0.4469 | 0.2612 | 0.2312 | 0.2677 | 0.1300 | 0.3179 | 0.2875 | 0.2090 | 0.3957 | 0.5407 |
| MedGemma-IT | 4B | 0.4867 | 0.3040 | 0.4984 | 0.5560 | 0.4296 | 0.5209 | 0.2958 | 0.2843 | 0.3056 | 0.1760 | 0.3401 | 0.3033 | 0.1520 | 0.6258 | 0.5000 |
| MedGemma-1.5-IT | 4B | 0.4874 | 0.2554 | 0.4565 | 0.4536 | 0.3843 | 0.5386 | 0.3055 | 0.3032 | 0.2799 | 0.1790 | 0.2961 | 0.2790 | 0.1900 | 0.3773 | 0.4926 |
| QoQ-Med-VL | 7B | 0.3990 | 0.3386 | 0.3581 | 0.4276 | 0.5739 | 0.4421 | 0.3018 | 0.2556 | 0.3414 | 0.1812 | 0.3547 | 0.3005 | 0.3420 | 0.3405 | 0.5037 |
| Lingshu | 7B | 0.5985 | 0.2189 | 0.4694 | 0.7312 | 0.4860 | 0.3955 | 0.3176 | 0.2927 | 0.4023 | 0.1952 | 0.3316 | 0.4390 | 0.2755 | 0.6411 | 0.4296 |
| Hulu-Med | 7B | 0.6212 | 0.2666 | 0.4161 | 0.7588 | 0.5514 | 0.3521 | 0.4098 | 0.3578 | 0.3502 | 0.2468 | 0.3664 | 0.3358 | 0.2067 | 0.6043 | 0.4630 |
| ClinFusion | 8B | 0.6854 | 0.3499 | 0.4726 | 0.7684 | 0.5100 | 0.4212 | 0.3622 | 0.3969 | 0.5598 | 0.1816 | 0.4408 | 0.4433 | 0.2328 | 0.6012 | <u>0.7278</u> |
| **— Models > 10B —** | | | | | | | | | | | | | | | | |
| MedDr | 40B | 0.4663 | 0.2442 | 0.4048 | 0.6072 | 0.5313 | 0.4389 | 0.3317 | 0.3335 | 0.2197 | 0.1982 | 0.3104 | 0.2438 | 0.3349 | 0.5245 | 0.4944 |
| HuatuoGPT-V | 34B | 0.4459 | 0.2385 | 0.4597 | 0.5552 | 0.5090 | 0.2765 | 0.4300 | 0.2907 | 0.3394 | 0.2272 | 0.3572 | 0.3526 | 0.2399 | 0.6319 | 0.5778 |
| MedGemma-IT | 27B | 0.4718 | 0.2984 | 0.5113 | 0.6192 | 0.4228 | 0.4855 | 0.4177 | 0.3076 | 0.2508 | 0.2445 | 0.4202 | 0.3113 | 0.3230 | 0.6350 | 0.4889 |
| QoQ-Med-VL | 32B | 0.3819 | 0.3162 | 0.4548 | 0.5596 | 0.5833 | 0.4968 | 0.2590 | 0.2780 | 0.2792 | 0.2114 | 0.3168 | 0.2789 | 0.3325 | 0.6472 | 0.4704 |
| Lingshu | 32B | 0.6422 | 0.2544 | 0.4258 | 0.7844 | 0.6050 | 0.3907 | 0.3438 | 0.3038 | 0.4280 | 0.2671 | 0.2929 | 0.4216 | 0.2423 | 0.3037 | 0.4111 |
| Hulu-Med | 14B | 0.6303 | 0.2919 | 0.4484 | 0.7908 | 0.5395 | 0.4116 | 0.4381 | 0.3406 | 0.3584 | 0.2509 | 0.4213 | 0.3993 | 0.2233 | 0.6442 | 0.4556 |
| Hulu-Med | 32B | 0.6495 | 0.3059 | 0.5000 | 0.7844 | 0.5673 | 0.4100 | 0.4428 | 0.3804 | 0.3185 | 0.2841 | 0.4690 | 0.4745 | 0.2803 | 0.6380 | 0.4944 |
| Hulu-Med | 30B-A3B | 0.6782 | 0.3087 | 0.5258 | 0.7832 | 0.6293 | 0.3746 | 0.4778 | 0.3200 | 0.3435 | 0.2739 | 0.5523 | 0.4743 | 0.2114 | 0.7362 | 0.5315 |
| Hulu-Med | 235B-A22B | 0.6818 | 0.3966 | 0.5790 | 0.8256 | 0.6845 | 0.4277 | 0.5053 | 0.3622 | 0.3847 | 0.3252 | 0.5121 | 0.4958 | 0.3610 | 0.6534 | 0.5370 |
| ClinFusion | 32B | <u>0.7049</u> | 0.3471 | 0.4887 | 0.8044 | 0.5008 | 0.4936 | 0.3948 | 0.3938 | 0.4598 | 0.2491 | 0.4236 | 0.4527 | 0.3397 | 0.6442 | 0.5407 |
| **Medical understanding–generation models** | | | | | | | | | | | | | | | | |
| HealthGPT-M | 3B | 0.4140 | 0.1890 | 0.2871 | 0.0580 | 0.3010 | 0.3585 | 0.2324 | 0.2550 | 0.3976 | 0.1225 | 0.0017 | 0.2397 | 0.3183 | 0.3865 | 0.4963 |
| HealthGPT-L | 14B | 0.4285 | 0.2937 | 0.3242 | 0.7544 | 0.4807 | 0.3328 | 0.3525 | 0.2436 | 0.3712 | 0.1925 | 0.3585 | 0.2568 | 0.1710 | 0.4785 | 0.4963 |
| HealthGPT-XL | 32B | 0.6374 | 0.2900 | 0.3323 | 0.7180 | 0.5075 | 0.5080 | 0.3668 | 0.1994 | 0.4571 | 0.2238 | 0.3759 | 0.2629 | 0.3420 | 0.5798 | 0.6556 |
| UniMedVL | 14B | 0.5126 | 0.1796 | 0.4774 | 0.6576 | 0.3592 | 0.3617 | 0.3495 | 0.3379 | 0.2711 | 0.1458 | 0.3514 | 0.3571 | 0.1330 | 0.5521 | 0.4852 |
| **Proprietary MLLMs** | | | | | | | | | | | | | | | | |
| GPT-4o | – | 0.5450 | 0.3358 | 0.4161 | 0.6344 | 0.6440 | 0.4148 | 0.4861 | 0.3026 | 0.3374 | 0.0192 | 0.3484 | 0.4178 | 0.3112 | 0.6411 | 0.5019 |
| GPT-5.4 | – | 0.5745 | 0.4378 | 0.4548 | 0.7344 | 0.6948 | 0.4775 | **0.6132** | 0.3583 | 0.3766 | 0.3858 | 0.6003 | 0.6006 | 0.4798 | 0.7331 | 0.6185 |
| GPT-6.2-Astra | – | 0.6120 | **0.5875** | <u>0.6629</u> | **0.8732** | <u>0.8046</u> | **0.5740** | 0.4702 | 0.3842 | 0.5389 | **0.5739** | 0.6598 | <u>0.7861</u> | **0.6247** | **0.8926** | 0.6981 |
| GPT-6.2-Sol | – | 0.6200 | <u>0.5557</u> | 0.6194 | 0.8492 | 0.8033 | 0.5386 | <u>0.5466</u> | <u>0.4001</u> | 0.5389 | 0.5177 | <u>0.7026</u> | 0.7746 | <u>0.5796</u> | <u>0.8006</u> | 0.7259 |
| Gemini-2.5-Flash | – | 0.5685 | 0.3658 | 0.4048 | 0.6208 | 0.6796 | 0.2878 | 0.3829 | 0.3177 | 0.3502 | 0.3595 | 0.4899 | 0.6375 | 0.4299 | <u>0.8006</u> | 0.5481 |
| Gemini-4-Argon | – | 0.6953 | 0.5500 | **0.6855** | <u>0.8664</u> | **0.8201** | 0.5080 | 0.5161 | 0.3852 | **0.6673** | <u>0.5603</u> | **0.7380** | **0.7881** | 0.5392 | 0.7853 | 0.6944 |
| Claude-Sonnet-4 | – | 0.4517 | 0.3835 | 0.3355 | 0.6960 | 0.5933 | 0.3955 | 0.3547 | 0.2300 | 0.2204 | 0.1613 | 0.3549 | 0.3855 | 0.2304 | 0.5798 | 0.4963 |
| Claude-Opus-4.6 | – | 0.5849 | 0.4238 | 0.4516 | 0.7860 | 0.7394 | 0.2942 | 0.3839 | 0.2496 | 0.4550 | 0.4604 | 0.4167 | 0.4678 | 0.2589 | 0.5798 | 0.4889 |
| Claude-Opus-5.5 | – | 0.5330 | 0.4135 | 0.5145 | 0.8028 | 0.7155 | 0.3907 | 0.3936 | 0.3121 | 0.4408 | 0.4382 | 0.6483 | 0.7391 | 0.3563 | 0.6902 | 0.5537 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.6693 | 0.4687 | 0.6274 | 0.8372 | 0.6775 | 0.5177 | 0.4082 | **0.4655** | <u>0.5977</u> | 0.3176 | 0.5856 | 0.6167 | 0.3990 | 0.7853 | **0.9981** |

(p.42, Table 2)

**Table 3 追加の専門モダリティベンチ**（(a) は各指標、(b) は指標を 0〜1 に写像した等重み平均で、nRMSE は 1−nRMSE として入る。同一ベンチ内の同一指標のサブスコアは平均し、U2-BENCH の公式合成スコアは除外。Brain-MA=Brain MRI Motion Artifact、Pulm-US=Pulmonary Ultrasound Tumor、BDCXR=BDCXR-3257、MR-US=MR-US Prostate Holdout、Endo-US=Endometriosis Ultrasound、Cor-ISR=Coronary Angiography ISR、CSD=Cesarean Scar Defect、EAY131=EAY131-Tumor-Annotations、FAR-Polyp=FAR-POLYP-SEG、BC-MS=BC-MultiSet）。(a) 画像分類・局所化・記述:

| Model | Size | Brain-MA Acc | Pulm-US Acc | BDCXR Acc | MR-US mIoU | MMOTU mIoU | RCC-AID mIoU | Endo-US Acc | Cor-ISR Acc | Cor-ISR mIoU | CSD mIoU | EAY131 mIoU | FAR-Polyp mIoU | BC-MS mIoU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **(a) Image classification, localization, and description** | | | | | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | | | | | |
| Intern-S2-Preview | 35B-A3B | 0.5397 | 0.5091 | 0.2975 | 0.0723 | 0.4402 | <u>0.2776</u> | 0.0641 | <u>0.5000</u> | <u>0.1141</u> | <u>0.2153</u> | <u>0.1997</u> | <u>0.6813</u> | <u>0.0501</u> |
| **Medical MLLMs** | | | | | | | | | | | | | | |
| Lingshu | 32B | 0.6512 | 0.4293 | 0.3436 | 0.1321 | 0.1707 | 0.0549 | <u>0.1154</u> | <u>0.5000</u> | 0.0000 | 0.0033 | 0.0003 | 0.0417 | 0.0000 |
| Hulu-Med | 30B-A3B | 0.5312 | <u>0.6268</u> | <u>0.3589</u> | <u>0.2818</u> | 0.3969 | 0.0260 | 0.0000 | <u>0.5000</u> | 0.0762 | 0.0252 | 0.0180 | 0.2692 | 0.0153 |
| Hulu-Med | 235B-A22B | 0.6021 | 0.6141 | 0.3436 | 0.2752 | 0.2928 | 0.1953 | 0.0000 | **0.5600** | 0.0291 | 0.0185 | 0.0317 | 0.2610 | 0.0091 |
| ClinFusion | 32B | **0.6994** | 0.5634 | **0.3773** | 0.1690 | <u>0.4739</u> | 0.2151 | 0.0256 | <u>0.5000</u> | 0.0946 | 0.0845 | 0.0792 | 0.5014 | 0.0045 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | <u>0.6909</u> | **0.6359** | 0.3436 | **0.3172** | **0.5730** | **0.5820** | **0.2308** | <u>0.5000</u> | **0.1494** | **0.2707** | **0.2457** | **0.6920** | **0.0864** |
| **(b) Normalized scores on video, ultrasound, and clinical record benchmarks** | | | | | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | | | | | |
| **Medical MLLMs** | | | | | | | | | | | | | | |

(b) 動画・超音波・臨床記録ベンチの正規化スコア:

| Model | Size | EndoSCOP-V Score | U2-BENCH Score | LungCURE Score |
|---|---|---|---|---|
| **(a) Image classification, localization, and description** | | | | |
| **General MLLMs** | | | | |
| **Medical MLLMs** | | | | |
| **(b) Normalized scores on video, ultrasound, and clinical record benchmarks** | | | | |
| **General MLLMs** | | | | |
| Intern-S2-Preview | 35B-A3B | **0.5353** | **0.4964** | <u>0.4603</u> |
| **Medical MLLMs** | | | | |
| Lingshu | 32B | 0.4822 | 0.3987 | 0.4510 |
| Hulu-Med | 30B-A3B | 0.4711 | 0.4052 | 0.3884 |
| Hulu-Med | 235B-A22B | 0.4875 | 0.4721 | 0.4480 |
| ClinFusion | 32B | 0.4624 | 0.3956 | 0.3913 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | <u>0.5130</u> | <u>0.4952</u> | **0.4809** |

(p.43, Table 3)

**Table 4 医療推論ベンチ**（RareBench は Recall@1。MMLU-Pro=MMLU-Pro-Med、SuperGPQA=SuperGPQA-Med、DiagArena=DiagnosisArena。LIR と RAM は RareBench の LIRICAL と RAMEDIS サブセット。HMS・MME は論文の表では注記なしの RareBench サブセット名）:

| Model | Size | HLE-Med | MMLU-Pro | Medbullets op4 | Medbullets op5 | SuperGPQA | MedXpertQA Text | MedXpertQA MM | RareBench HMS | RareBench LIR | RareBench RAM | RareBench MME | DiagArena |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Medical LLMs** | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | |
| MMed-Llama-3 | 8B | 0.0225 | 0.3032 | 0.4383 | 0.3831 | 0.1662 | 0.1004 | 0.1995 | 0.1818 | 0.2297 | 0.4119 | 0.0500 | 0.3268 |
| **— Models > 10B —** | | | | | | | | | | | | | |
| AntAngelMed | 103B | 0.0964 | 0.2054 | 0.7403 | 0.6591 | 0.4947 | 0.2535 | – | 0.3523 | 0.2784 | 0.3718 | 0.2000 | 0.3803 |
| Baichuan-M3 | 235B | 0.1321 | 0.7335 | <u>0.8929</u> | 0.8182 | 0.5724 | 0.3020 | – | 0.4659 | 0.2865 | 0.3974 | 0.1750 | 0.4459 |
| **General LLMs** | | | | | | | | | | | | | |
| SDAR-Chat | 8B | 0.0964 | 0.5244 | 0.4935 | 0.4416 | 0.2632 | 0.1327 | – | 0.0909 | 0.1459 | 0.3173 | 0.0250 | 0.3322 |
| SDAR-Chat | 30B-A3B | 0.0107 | 0.5966 | 0.5325 | 0.5097 | 0.3289 | 0.1543 | – | 0.2727 | 0.1838 | 0.2997 | 0.0750 | 0.3760 |
| DeepSeek-V3.2 | 671B-A37B | 0.0857 | 0.7616 | 0.7143 | 0.6331 | 0.4621 | 0.2429 | – | 0.5000 | 0.3541 | 0.3526 | 0.0000 | 0.5027 |
| **General MLLMs** | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.0821 | 0.4340 | 0.3961 | 0.3442 | 0.2261 | 0.1131 | 0.2210 | 0.1477 | 0.1189 | 0.1987 | 0.0000 | 0.3322 |
| LLaVA-OneVision-1.5 | 8B | 0.0821 | 0.5868 | 0.5292 | 0.4513 | 0.3143 | 0.1449 | 0.2230 | 0.2045 | 0.2000 | 0.4824 | 0.0000 | 0.4361 |
| MiniCPM-V 2.6 | 8B | 0.1036 | 0.3496 | 0.4026 | 0.3312 | 0.2022 | 0.1114 | 0.2000 | 0.0909 | 0.0973 | 0.3542 | 0.0750 | 0.4131 |
| Intern-S1-mini | 8B | 0.0929 | 0.3704 | 0.6039 | 0.5747 | 0.3844 | 0.2065 | 0.3070 | 0.4659 | 0.3297 | 0.4022 | 0.1250 | 0.4623 |
| InternVL3.5 | 8B | 0.0964 | 0.5844 | 0.5584 | 0.4675 | 0.3053 | 0.1453 | 0.2515 | 0.1818 | 0.1703 | 0.3974 | 0.0750 | 0.3923 |
| Qwen3-VL-Instruct | 4B | 0.1071 | 0.5037 | 0.4610 | 0.4351 | 0.2831 | 0.1367 | 0.2285 | 0.1250 | 0.1649 | 0.2821 | 0.0000 | 0.3913 |
| Qwen3-VL-Instruct | 8B | 0.0714 | 0.6112 | 0.5584 | 0.4903 | 0.3521 | 0.1494 | 0.2485 | 0.2159 | 0.2027 | 0.4087 | 0.0000 | 0.4339 |
| Qwen3-VL-Thinking | 8B | 0.0964 | 0.6895 | 0.6721 | 0.5844 | 0.3615 | 0.1588 | 0.2945 | 0.3636 | 0.2108 | 0.3590 | 0.0250 | 0.4459 |
| Qwen3.5 | 4B | 0.1464 | 0.7494 | 0.8182 | 0.7662 | 0.4272 | 0.2420 | 0.4295 | 0.4091 | 0.1838 | 0.4167 | 0.3500 | 0.6000 |
| Qwen3.5 | 9B | 0.1714 | 0.6980 | 0.8247 | 0.7370 | 0.4192 | 0.2212 | 0.4650 | 0.4773 | 0.3541 | 0.5401 | 0.1750 | 0.6393 |
| **— Models > 10B —** | | | | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.0750 | 0.4927 | 0.5000 | 0.4675 | 0.2599 | 0.1396 | 0.2355 | 0.2727 | 0.1784 | 0.3157 | 0.0250 | 0.3803 |
| Llama 3.2-Vision | 90B | 0.0679 | 0.7054 | 0.6721 | 0.6299 | 0.3760 | 0.2139 | 0.3215 | 0.3864 | 0.2568 | 0.3942 | 0.0000 | 0.5377 |
| Intern-S1 | 235B-A22B | 0.0750 | 0.7910 | 0.8214 | 0.7825 | 0.4893 | 0.2971 | 0.4510 | 0.5227 | 0.3865 | 0.3894 | 0.1250 | 0.5738 |
| Intern-S1-Pro | 1T-A22B | 0.0857 | 0.8093 | 0.8377 | 0.8052 | 0.6348 | 0.3445 | 0.4555 | 0.4545 | 0.2757 | 0.1314 | 0.0500 | 0.5847 |
| Intern-S2-Preview | 35B-A3B | 0.0893 | 0.7995 | 0.7338 | 0.6948 | 0.5953 | 0.2951 | 0.4255 | 0.3750 | 0.2243 | 0.3365 | 0.0000 | 0.6350 |
| InternVL3.5 | 14B | 0.0893 | 0.6357 | 0.5455 | 0.4935 | 0.3488 | 0.1571 | 0.2655 | 0.2614 | 0.1811 | 0.4199 | 0.0250 | 0.4601 |
| InternVL3.5 | 38B | 0.0857 | 0.7090 | 0.6136 | 0.5617 | 0.4181 | 0.1580 | 0.2880 | 0.2841 | 0.2270 | 0.4327 | 0.0250 | 0.4962 |
| InternVL3.5 | 20B-A4B | 0.0929 | 0.6381 | 0.5292 | 0.4903 | 0.2958 | 0.1567 | 0.2580 | 0.1705 | 0.1757 | 0.4167 | 0.0000 | 0.5115 |
| InternVL3.5 | 30B-A3B | 0.0679 | 0.6932 | 0.6526 | 0.5455 | 0.3662 | 0.1784 | 0.2840 | 0.3295 | 0.2054 | 0.4231 | 0.0250 | 0.4568 |
| Qwen3-VL-Instruct | 32B | 0.0750 | 0.7249 | 0.6461 | 0.5390 | 0.4682 | 0.1918 | 0.2975 | 0.3750 | 0.1946 | 0.4087 | 0.0000 | 0.5290 |
| Qwen3-VL-Thinking | 32B | 0.1429 | 0.7127 | 0.7662 | 0.6786 | 0.4261 | 0.2253 | 0.3730 | 0.5227 | 0.4324 | 0.4343 | 0.3500 | 0.5322 |
| Qwen3-VL-Instruct | 30B-A3B | 0.0429 | 0.6883 | 0.6429 | 0.5487 | 0.4530 | 0.1804 | 0.2880 | 0.3295 | 0.2162 | 0.3814 | 0.0000 | 0.4612 |
| Qwen3-VL-Thinking | 30B-A3B | 0.0857 | 0.7665 | 0.7760 | 0.7045 | 0.5136 | 0.2286 | 0.3505 | 0.3750 | 0.3459 | 0.4054 | 0.0750 | 0.5049 |
| Qwen3-VL-Instruct | 235B-A22B | 0.0643 | 0.7604 | 0.7273 | 0.6623 | 0.5318 | 0.2388 | 0.3605 | 0.3636 | 0.2838 | 0.3798 | 0.0000 | 0.5705 |
| Qwen3-VL-Thinking | 235B-A22B | 0.1500 | 0.7249 | 0.7760 | 0.6818 | 0.5495 | 0.2322 | 0.4325 | 0.4773 | 0.2838 | 0.3670 | 0.2000 | 0.5770 |
| Qwen3.5 | 35B-A3B | 0.0964 | 0.7225 | 0.7240 | 0.6916 | 0.4610 | 0.2702 | 0.4215 | 0.4432 | 0.2108 | 0.3413 | 0.0500 | 0.5585 |
| Qwen3.8 | 27B | 0.1000 | 0.7433 | 0.7370 | 0.7045 | 0.4813 | 0.2784 | 0.4580 | 0.4545 | 0.2243 | 0.3333 | 0.0000 | 0.6383 |
| Gemma-4-IT | 31B | 0.1071 | 0.7775 | 0.7273 | 0.6851 | 0.5550 | 0.4216 | 0.4910 | 0.3977 | 0.2865 | 0.4567 | 0.0500 | 0.5268 |
| **General understanding–generation models** | | | | | | | | | | | | | |
| Janus-Pro | 7B | 0.0964 | 0.1773 | 0.2825 | 0.2240 | 0.1546 | 0.1082 | 0.2105 | 0.0909 | 0.1081 | 0.2163 | 0.1250 | 0.3301 |
| BAGEL | 14B-A7B | 0.0929 | 0.4144 | 0.4091 | 0.3279 | 0.2370 | 0.1306 | 0.2170 | 0.0682 | 0.0703 | 0.3013 | 0.0250 | 0.4273 |
| MMaDA-Base | 8B | 0.1143 | 0.1430 | 0.2922 | 0.2403 | 0.1445 | 0.0967 | 0.2150 | 0.0795 | 0.2135 | 0.0689 | 0.2250 | 0.2383 |
| Show-o2 | 7B | 0.0643 | 0.1968 | 0.3019 | 0.2305 | 0.1314 | 0.1147 | 0.2245 | 0.0909 | 0.1162 | 0.2853 | 0.0500 | 0.1421 |
| Lumina-DiMOO | 8B | 0.1500 | 0.1333 | 0.3019 | 0.2532 | 0.1361 | 0.1127 | 0.2140 | 0.0341 | 0.1270 | 0.1202 | 0.2750 | 0.2437 |
| InternVL-U | 4B | 0.0536 | 0.3301 | 0.3571 | 0.2630 | 0.1815 | 0.1086 | 0.1940 | 0.1023 | 0.1135 | 0.4038 | 0.1000 | 0.3126 |
| SenseNova-U1-MoT | 8B | 0.0643 | 0.5183 | 0.5000 | 0.4578 | 0.3053 | 0.1596 | 0.2370 | 0.1477 | 0.1297 | 0.5096 | 0.0000 | 0.4776 |
| Lance | 3B | 0.0250 | 0.0807 | 0.1721 | 0.1656 | 0.1009 | 0.0678 | 0.2075 | 0.0227 | 0.0459 | 0.0208 | 0.0750 | 0.0514 |
| **Medical MLLMs** | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.1107 | 0.1284 | 0.2727 | 0.2078 | 0.0904 | 0.0922 | 0.2135 | 0.0000 | 0.0324 | 0.0160 | 0.0500 | 0.2230 |
| LLaVA-Med | 7B | 0.0000 | 0.2946 | 0.3636 | 0.3052 | 0.1688 | 0.1008 | 0.2115 | 0.2614 | 0.1595 | 0.1362 | 0.0250 | 0.3989 |
| HuatuoGPT-V | 7B | 0.0893 | 0.4340 | 0.4481 | 0.3669 | 0.2221 | 0.1037 | 0.2265 | 0.1023 | 0.1595 | 0.1571 | 0.0000 | 0.3913 |
| GMAI-VL | 7B | 0.0750 | 0.4621 | 0.4383 | 0.3766 | 0.2377 | 0.1265 | 0.2280 | 0.1023 | 0.1486 | 0.4038 | 0.1000 | 0.3803 |
| BiMediX2 | 8B | 0.1000 | 0.4670 | 0.4805 | 0.4188 | 0.2428 | 0.1392 | 0.2275 | 0.2500 | 0.1865 | 0.3269 | 0.0250 | 0.4317 |
| MedVLM-R1 | 2B | 0.1039 | 0.2592 | 0.3571 | 0.3019 | 0.1811 | 0.1139 | 0.2090 | 0.1023 | 0.0973 | 0.1378 | 0.0750 | 0.3377 |
| MedGemma-IT | 4B | 0.0929 | 0.4108 | 0.4740 | 0.4318 | 0.2178 | 0.1290 | 0.2105 | 0.2159 | 0.1297 | 0.4167 | 0.0500 | 0.4393 |
| MedGemma-1.5-IT | 4B | 0.0893 | 0.2335 | 0.4026 | 0.3117 | 0.1354 | 0.1020 | 0.2285 | 0.2045 | 0.1595 | 0.3606 | 0.0500 | 0.4208 |
| QoQ-Med-VL | 7B | 0.0750 | 0.4939 | 0.4740 | 0.3669 | 0.2613 | 0.1265 | 0.2115 | 0.1705 | 0.1622 | 0.3734 | 0.0000 | 0.3672 |
| Lingshu | 7B | 0.1036 | 0.5232 | 0.6331 | 0.5357 | 0.2791 | 0.1645 | 0.2630 | 0.0909 | 0.1973 | 0.3221 | 0.0500 | 0.4066 |
| Hulu-Med | 7B | 0.0964 | 0.6174 | 0.6461 | 0.5747 | 0.3162 | 0.1829 | 0.2770 | 0.2045 | 0.2432 | 0.3718 | 0.0000 | 0.4907 |
| ClinFusion | 8B | 0.0750 | 0.6284 | 0.7013 | 0.6623 | 0.3546 | 0.2147 | 0.3300 | 0.2500 | 0.2000 | 0.4663 | 0.0250 | 0.4863 |
| **— Models > 10B —** | | | | | | | | | | | | | |
| MedDr | 40B | 0.0786 | 0.4939 | 0.5260 | 0.4286 | 0.2806 | 0.1257 | 0.2345 | 0.2273 | 0.1838 | 0.2740 | 0.0250 | 0.4503 |
| HuatuoGPT-V | 34B | 0.0893 | 0.5293 | 0.4416 | 0.4026 | 0.2857 | 0.1188 | 0.2295 | 0.2500 | 0.1892 | 0.2885 | 0.0500 | 0.4634 |
| MedGemma-IT | 27B | 0.0714 | 0.6308 | 0.6851 | 0.6948 | 0.3412 | 0.2147 | 0.3430 | 0.3409 | 0.2757 | 0.3862 | 0.0750 | 0.4995 |
| QoQ-Med-VL | 32B | 0.0679 | 0.6430 | 0.5519 | 0.4643 | 0.3448 | 0.1469 | 0.2385 | 0.2045 | 0.2865 | 0.4679 | 0.0250 | 0.4765 |
| Lingshu | 32B | 0.0750 | 0.7005 | 0.6981 | 0.6364 | 0.4142 | 0.2282 | 0.3025 | 0.2614 | 0.2622 | 0.3750 | 0.0250 | 0.5628 |
| Hulu-Med | 14B | 0.0321 | 0.6834 | 0.7013 | 0.6721 | 0.3793 | 0.2367 | 0.2960 | 0.3068 | 0.2730 | 0.4583 | 0.0500 | 0.4885 |
| Hulu-Med | 32B | 0.0464 | 0.7311 | 0.7208 | 0.6753 | 0.4192 | 0.2384 | 0.3345 | 0.2614 | 0.2568 | 0.5256 | 0.0250 | 0.5279 |
| Hulu-Med | 30B-A3B | 0.0929 | 0.6993 | 0.7403 | 0.6851 | 0.3891 | 0.2727 | 0.3885 | <u>0.5341</u> | <u>0.7514</u> | <u>0.6074</u> | **0.8500** | 0.5093 |
| Hulu-Med | 235B-A22B | 0.0679 | 0.7372 | 0.8247 | <u>0.8344</u> | 0.4995 | 0.3829 | 0.4655 | 0.5114 | **0.8135** | **0.6362** | <u>0.7750</u> | 0.6055 |
| ClinFusion | 32B | 0.1071 | 0.7323 | 0.8019 | 0.7208 | 0.4780 | 0.3106 | 0.3910 | 0.3523 | 0.2486 | 0.4071 | 0.0500 | 0.6066 |
| **Medical understanding–generation models** | | | | | | | | | | | | | |
| HealthGPT-M | 3B | 0.1036 | 0.2604 | 0.3312 | 0.2565 | 0.1394 | 0.1253 | 0.2135 | 0.1591 | 0.2000 | 0.3237 | 0.0500 | 0.1552 |
| HealthGPT-L | 14B | 0.0821 | 0.6430 | 0.5714 | 0.4968 | 0.2871 | 0.1429 | 0.2415 | 0.1705 | 0.2135 | 0.4679 | 0.0500 | 0.4995 |
| HealthGPT-XL | 32B | 0.1000 | 0.7017 | 0.6136 | 0.5000 | 0.3985 | 0.1620 | 0.2730 | 0.2159 | 0.2243 | 0.5128 | 0.1750 | 0.5475 |
| UniMedVL | 14B | 0.0036 | 0.3998 | 0.4805 | 0.3929 | 0.1862 | 0.1771 | 0.2510 | 0.0682 | 0.0730 | 0.1490 | 0.1000 | 0.3344 |
| **Proprietary MLLMs** | | | | | | | | | | | | | |
| GPT-4o | – | 0.0571 | 0.7592 | 0.7727 | 0.7045 | 0.4711 | 0.2620 | 0.3810 | 0.3977 | 0.3270 | 0.4087 | 0.0500 | 0.5169 |
| GPT-5.4 | – | 0.1357 | 0.7971 | 0.8442 | 0.8117 | 0.5619 | 0.4420 | <u>0.5855</u> | 0.5227 | 0.3189 | 0.2756 | 0.2500 | 0.7344 |
| GPT-6.2-Sol | – | **0.3607** | **0.8435** | **0.9188** | **0.9058** | **0.7230** | **0.6131** | **0.8820** | **0.5795** | 0.4270 | 0.3974 | 0.7250 | **0.8186** |
| Gemini-2.5-Flash | – | 0.1179 | 0.7800 | 0.8377 | 0.7695 | 0.5430 | 0.3739 | 0.5300 | 0.5000 | 0.3297 | 0.3750 | 0.0750 | 0.6262 |
| Claude-Sonnet-4 | – | 0.0857 | 0.8301 | 0.8052 | 0.7403 | 0.5590 | 0.3045 | 0.4015 | 0.3977 | 0.2973 | 0.4423 | 0.0000 | 0.5716 |
| Claude-Opus-4.6 | – | <u>0.2036</u> | <u>0.8411</u> | 0.8506 | 0.7825 | <u>0.6751</u> | <u>0.4543</u> | 0.5535 | 0.4773 | 0.3162 | 0.3894 | 0.3000 | <u>0.7388</u> |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.0821 | 0.8007 | 0.7825 | 0.7338 | 0.5935 | 0.3106 | 0.4600 | 0.3750 | 0.1703 | 0.3125 | 0.0000 | 0.6230 |

(p.44-45, Table 4)

**Table 5 総合テキスト理解・医療試験・多言語理解ベンチ**:

| Model | Size | PubMedQA | MedQA USMLE | MedQA MCMLE | MedQA TWMLE | CMB | CMExam | CMMLU | MedMCQA | MMLU-Med | MMedBench |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Medical LLMs** | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | |
| MMed-Llama-3 | 8B | 0.5540 | 0.5475 | 0.2913 | 0.3977 | 0.3417 | 0.3715 | 0.4141 | 0.4174 | 0.5069 | 0.4181 |
| **— Models > 10B —** | | | | | | | | | | | |
| AntAngelMed | 103B | 0.6940 | 0.7533 | 0.8777 | 0.8379 | 0.7958 | 0.8661 | 0.8935 | 0.6880 | 0.8871 | 0.8211 |
| Baichuan-M3 | 235B | 0.7400 | <u>0.9379</u> | 0.9016 | 0.9009 | 0.8000 | 0.8840 | 0.9002 | 0.7958 | 0.9394 | 0.9060 |
| **General LLMs** | | | | | | | | | | | |
| SDAR-Chat | 8B | 0.6600 | 0.6025 | 0.7300 | 0.6780 | 0.6375 | 0.6923 | 0.7232 | 0.5446 | 0.7677 | 0.7141 |
| SDAR-Chat | 30B-A3B | 0.7320 | 0.6936 | 0.8307 | 0.7714 | 0.7000 | 0.7827 | 0.8170 | 0.6228 | 0.8347 | 0.7906 |
| DeepSeek-V3.2 | 671B-A37B | 0.7480 | 0.7918 | 0.9075 | 0.8620 | 0.7833 | 0.8623 | 0.8567 | 0.7198 | 0.9027 | 0.8754 |
| **General MLLMs** | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.7560 | 0.5342 | 0.7601 | 0.6185 | 0.6667 | 0.7175 | 0.7187 | 0.5020 | 0.7006 | 0.6520 |
| LLaVA-OneVision-1.5 | 8B | 0.7180 | 0.6473 | 0.8374 | 0.7311 | 0.7042 | 0.7520 | 0.7727 | 0.5998 | 0.7925 | 0.7620 |
| MiniCPM-V 2.6 | 8B | 0.7400 | 0.4878 | 0.6308 | 0.5655 | 0.4833 | 0.5497 | 0.5746 | 0.4659 | 0.6189 | 0.5609 |
| Intern-S1-mini | 8B | 0.7460 | 0.7549 | 0.5657 | 0.7693 | 0.6708 | 0.7363 | 0.7944 | 0.6153 | 0.8200 | 0.7874 |
| InternVL3.5 | 8B | 0.7120 | 0.6551 | 0.7919 | 0.7304 | 0.6667 | 0.7037 | 0.7269 | 0.5764 | 0.7897 | 0.6622 |
| Qwen3-VL-Instruct | 4B | 0.7160 | 0.5994 | 0.7887 | 0.6907 | 0.6708 | 0.7018 | 0.7209 | 0.5613 | 0.7612 | 0.7229 |
| Qwen3-VL-Instruct | 8B | 0.6980 | 0.6591 | 0.8538 | 0.7565 | 0.7292 | 0.7594 | 0.7907 | 0.5977 | 0.8127 | 0.7760 |
| Qwen3-VL-Thinking | 8B | 0.7720 | 0.8107 | 0.8689 | 0.8132 | 0.7583 | 0.8049 | 0.8387 | 0.6742 | 0.8797 | 0.8434 |
| Qwen3.5 | 4B | 0.7880 | 0.8562 | 0.8771 | 0.8613 | 0.7375 | 0.8075 | 0.8635 | 0.7019 | 0.8972 | 0.8416 |
| Qwen3.5 | 9B | **0.8120** | 0.9104 | 0.9057 | 0.9030 | 0.7750 | 0.8441 | 0.8980 | 0.7459 | 0.9183 | 0.8617 |
| **— Models > 10B —** | | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.7660 | 0.6002 | 0.5782 | 0.5442 | 0.4417 | 0.5086 | 0.4944 | 0.5446 | 0.7163 | 0.6055 |
| Llama 3.2-Vision | 90B | 0.7820 | 0.7761 | 0.8368 | 0.8301 | 0.7667 | 0.7274 | 0.7539 | 0.7177 | 0.8678 | 0.8267 |
| Intern-S1 | 235B-A22B | 0.7700 | 0.9049 | 0.7966 | 0.7870 | 0.7792 | 0.8250 | 0.8800 | 0.7602 | 0.8962 | 0.8737 |
| Intern-S1-Pro | 1T-A22B | 0.7600 | 0.9175 | 0.9372 | 0.9165 | 0.8833 | 0.9207 | 0.9175 | 0.7779 | 0.9449 | 0.9177 |
| Intern-S2-Preview | 35B-A3B | 0.8020 | 0.8390 | 0.9413 | 0.8882 | <u>0.9042</u> | <u>0.9245</u> | 0.9107 | 0.7366 | 0.9265 | 0.9001 |
| InternVL3.5 | 14B | 0.7600 | 0.6764 | 0.8290 | 0.7714 | 0.6625 | 0.7459 | 0.7742 | 0.6156 | 0.8292 | 0.7332 |
| InternVL3.5 | 38B | 0.7780 | 0.7659 | 0.7297 | 0.7636 | 0.7542 | 0.8036 | 0.8027 | 0.6639 | 0.8797 | 0.6728 |
| InternVL3.5 | 20B-A4B | 0.7460 | 0.6748 | 0.7373 | 0.7417 | 0.5875 | 0.6303 | 0.6647 | 0.6034 | 0.8108 | 0.7222 |
| InternVL3.5 | 30B-A3B | 0.7620 | 0.7612 | 0.8611 | 0.8103 | 0.7458 | 0.7899 | 0.8185 | 0.6627 | 0.8595 | 0.8023 |
| Qwen3-VL-Instruct | 32B | 0.7260 | 0.7793 | 0.8978 | 0.8641 | 0.8208 | 0.8436 | 0.8672 | 0.6935 | 0.8834 | 0.8599 |
| Qwen3-VL-Thinking | 32B | 0.7440 | 0.8782 | 0.9098 | 0.8903 | 0.7917 | 0.8762 | 0.8912 | 0.7349 | 0.9118 | 0.8915 |
| Qwen3-VL-Instruct | 30B-A3B | 0.7660 | 0.7714 | 0.8961 | 0.8471 | 0.7958 | 0.8439 | 0.8620 | 0.6756 | 0.8733 | 0.8544 |
| Qwen3-VL-Thinking | 30B-A3B | 0.7920 | 0.8892 | 0.9063 | 0.8882 | 0.8125 | 0.8745 | 0.8897 | 0.7320 | 0.9137 | 0.8902 |
| Qwen3-VL-Instruct | 235B-A22B | 0.7620 | 0.8594 | 0.9299 | 0.8854 | 0.8333 | 0.8878 | 0.8972 | 0.7468 | 0.9174 | 0.9006 |
| Qwen3-VL-Thinking | 235B-A22B | 0.7940 | 0.8861 | 0.9367 | 0.9094 | 0.8708 | 0.8963 | 0.9092 | 0.7705 | 0.9421 | 0.8806 |
| Qwen3.5 | 35B-A3B | 0.7860 | 0.8531 | 0.9008 | 0.8832 | 0.8167 | 0.8533 | 0.8867 | 0.7330 | 0.9100 | 0.8778 |
| Qwen3.8 | 27B | 0.8060 | 0.8405 | 0.8903 | 0.8754 | 0.7875 | 0.8325 | 0.8492 | 0.7098 | 0.9027 | 0.8712 |
| Gemma-4-IT | 31B | 0.7680 | 0.8405 | 0.8325 | 0.8804 | 0.7125 | 0.7507 | 0.8057 | 0.7406 | 0.9164 | 0.8615 |
| **General understanding–generation models** | | | | | | | | | | | |
| Janus-Pro | 7B | 0.6840 | 0.3370 | 0.2843 | 0.3581 | 0.3375 | 0.3308 | 0.3758 | 0.3469 | 0.4444 | 0.3652 |
| BAGEL | 14B-A7B | 0.7280 | 0.5287 | 0.6255 | 0.6037 | 0.5833 | 0.6255 | 0.6639 | 0.4822 | 0.6924 | 0.6100 |
| MMaDA-Base | 8B | 0.4420 | 0.2797 | 0.1083 | 0.2173 | 0.1875 | 0.2158 | 0.2318 | 0.2819 | 0.3416 | 0.2063 |
| Show-o2 | 7B | 0.7320 | 0.3213 | 0.2344 | 0.3475 | 0.2500 | 0.3208 | 0.4164 | 0.3220 | 0.2185 | 0.3598 |
| Lumina-DiMOO | 8B | 0.5660 | 0.2789 | 0.2583 | 0.2732 | 0.2875 | 0.2418 | 0.2716 | 0.3070 | 0.3140 | 0.2892 |
| InternVL-U | 4B | 0.7220 | 0.4171 | 0.3958 | 0.4161 | 0.4333 | 0.4665 | 0.4539 | 0.4341 | 0.5840 | 0.4749 |
| SenseNova-U1-MoT | 8B | 0.7280 | 0.6088 | 0.8313 | 0.6964 | 0.6833 | 0.7312 | 0.7472 | 0.5403 | 0.7741 | 0.7145 |
| Lance | 3B | 0.5520 | 0.2184 | 0.0584 | 0.2399 | 0.2125 | 0.1793 | 0.2431 | 0.1831 | 0.2029 | 0.2155 |
| **Medical MLLMs** | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.2060 | 0.2608 | 0.2367 | 0.2449 | 0.2042 | 0.1846 | 0.2266 | 0.2496 | 0.2663 | 0.2320 |
| LLaVA-Med | 7B | 0.4400 | 0.4321 | 0.2860 | 0.3475 | 0.2250 | 0.2872 | 0.3211 | 0.4349 | 0.5647 | 0.3950 |
| HuatuoGPT-V | 7B | 0.7400 | 0.5318 | 0.7396 | 0.6384 | 0.6458 | 0.6956 | 0.7112 | 0.5190 | 0.6924 | 0.6665 |
| GMAI-VL | 7B | 0.7300 | 0.4839 | 0.7011 | 0.6299 | 0.7333 | 0.7702 | 0.7899 | 0.5078 | 0.7337 | 0.6557 |
| BiMediX2 | 8B | 0.7540 | 0.5695 | 0.4092 | 0.5902 | 0.4667 | 0.5084 | 0.5154 | 0.5219 | 0.7052 | 0.6034 |
| MedVLM-R1 | 2B | 0.6140 | 0.3991 | 0.5190 | 0.3694 | 0.3917 | 0.4851 | 0.4711 | 0.3870 | 0.5482 | 0.4880 |
| MedGemma-IT | 4B | 0.7300 | 0.5617 | 0.4247 | 0.5400 | 0.3500 | 0.4167 | 0.4389 | 0.5214 | 0.6685 | 0.5483 |
| MedGemma-1.5-IT | 4B | 0.6000 | 0.4383 | 0.3882 | 0.4034 | 0.2500 | 0.3424 | 0.3488 | 0.4325 | 0.4821 | 0.4395 |
| QoQ-Med-VL | 7B | 0.7520 | 0.5679 | 0.7659 | 0.6667 | 0.5917 | 0.6801 | 0.6902 | 0.5288 | 0.7438 | 0.6938 |
| Lingshu | 7B | 0.7520 | 0.6371 | 0.7458 | 0.6787 | 0.6000 | 0.6708 | 0.7029 | 0.5599 | 0.7686 | 0.6992 |
| Hulu-Med | 7B | 0.7700 | 0.7376 | 0.7922 | 0.7481 | 0.6208 | 0.6835 | 0.7142 | 0.6706 | 0.8026 | 0.7560 |
| ClinFusion | 8B | 0.7900 | 0.7298 | 0.8692 | 0.7580 | 0.8625 | 0.7956 | 0.8035 | 0.6342 | 0.8365 | 0.7965 |
| **— Models > 10B —** | | | | | | | | | | | |
| MedDr | 40B | 0.7800 | 0.6143 | 0.7437 | 0.6617 | 0.6625 | 0.7212 | 0.6924 | 0.4645 | 0.7511 | 0.7297 |
| HuatuoGPT-V | 34B | 0.7160 | 0.5915 | 0.7764 | 0.6780 | 0.7292 | 0.7597 | 0.7742 | 0.5541 | 0.7502 | 0.6954 |
| MedGemma-IT | 27B | 0.7640 | 0.7973 | 0.6375 | 0.7006 | 0.5083 | 0.5501 | 0.6069 | 0.6314 | 0.8320 | 0.7367 |
| QoQ-Med-VL | 32B | 0.7060 | 0.6905 | 0.8605 | 0.7672 | 0.7875 | 0.7782 | 0.7944 | 0.6077 | 0.8375 | 0.7948 |
| Lingshu | 32B | 0.7780 | 0.7471 | 0.8681 | 0.8068 | 0.7708 | 0.7933 | 0.8140 | 0.6519 | 0.8567 | 0.8170 |
| Hulu-Med | 14B | 0.7860 | 0.7855 | 0.8120 | 0.8004 | 0.6625 | 0.7229 | 0.7569 | 0.7057 | 0.8448 | 0.8150 |
| Hulu-Med | 32B | 0.8020 | 0.8028 | 0.8228 | 0.8153 | 0.6875 | 0.7325 | 0.7584 | 0.7272 | 0.8751 | 0.8157 |
| Hulu-Med | 30B-A3B | 0.7880 | 0.8327 | 0.8622 | 0.8273 | 0.6875 | 0.7591 | 0.7907 | 0.7872 | 0.8595 | 0.8423 |
| Hulu-Med | 235B-A22B | 0.8020 | 0.8963 | 0.9130 | 0.8882 | 0.7792 | 0.8285 | 0.8627 | <u>0.8606</u> | 0.9082 | 0.8950 |
| ClinFusion | 32B | 0.8000 | 0.8240 | 0.4288 | 0.8287 | <u>0.9042</u> | 0.8538 | 0.8687 | 0.7181 | 0.9017 | 0.8646 |
| **Medical understanding–generation models** | | | | | | | | | | | |
| HealthGPT-M | 3B | 0.6720 | 0.4030 | 0.2636 | 0.3454 | 0.2208 | 0.2218 | 0.2963 | 0.3997 | 0.2277 | 0.3757 |
| HealthGPT-L | 14B | 0.6680 | 0.6850 | 0.5429 | 0.7219 | 0.4375 | 0.5061 | 0.5581 | 0.6383 | 0.8485 | 0.6896 |
| HealthGPT-XL | 32B | 0.7760 | 0.7235 | 0.8147 | 0.7891 | 0.7542 | 0.7611 | 0.7727 | 0.6646 | 0.8558 | 0.7987 |
| UniMedVL | 14B | 0.7360 | 0.4894 | 0.4206 | 0.4352 | 0.3250 | 0.3164 | 0.3833 | 0.4743 | 0.7264 | 0.4833 |
| **Proprietary MLLMs** | | | | | | | | | | | |
| GPT-4o | – | 0.7360 | 0.6245 | 0.8412 | 0.9023 | 0.7167 | 0.7736 | 0.7997 | 0.7593 | 0.9155 | 0.8691 |
| GPT-5.4 | – | 0.8060 | 0.9269 | 0.9005 | 0.9214 | 0.7917 | 0.8469 | 0.8657 | 0.7932 | 0.9357 | 0.9134 |
| GPT-6.2-Sol | – | 0.8000 | **0.9662** | <u>0.9475</u> | **0.9505** | 0.8917 | **0.9364** | **0.9257** | **0.8702** | **0.9633** | **0.9436** |
| Gemini-2.5-Flash | – | 0.7500 | 0.9309 | 0.8430 | 0.9222 | 0.7292 | 0.8216 | 0.8597 | 0.7927 | 0.9256 | 0.8948 |
| Claude-Sonnet-4 | – | 0.7720 | 0.8680 | 0.8710 | 0.8938 | 0.7583 | 0.8063 | 0.8440 | 0.7683 | 0.9440 | 0.8855 |
| Claude-Opus-4.6 | – | 0.6360 | 0.9222 | 0.9232 | <u>0.9349</u> | 0.8458 | 0.8777 | 0.8942 | 0.8135 | <u>0.9495</u> | <u>0.9238</u> |
| **Sage-Med-Preview (Ours)** | 35B-A3B | <u>0.8100</u> | 0.9065 | **0.9536** | 0.9122 | **0.9250** | 0.9228 | <u>0.9227</u> | 0.8016 | 0.9431 | 0.9171 |

(p.46-47, Table 5)

**Table 6 実臨床ワークフローと臨床ハルシネーション識別**（MedR-Bench は全体正解率、LiveClin は症例正解率と問題正解率、HealthBench は総ルーブリックスコア。ClinHallu は VQA-RAD・PathVQA・MedFrameQA・MedXpertQA の各サブセットの正解率の等重み平均）:

| Model | Size | MedR-Bench OneTurn | MedR-Bench FreeTurn | MedR-Bench OracleDiagnose | MedR-Bench OracleTreatment | LiveClin case acc. | LiveClin question acc. | HealthBench | ClinHallu |
|---|---|---|---|---|---|---|---|---|---|
| **Medical LLMs** | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | |
| MMed-Llama-3 | 8B | 0.1473 | 0.1484 | 0.6583 | 0.0464 | – | – | 0.0000 | – |
| **— Models > 10B —** | | | | | | | | | |
| AntAngelMed | 103B | 0.3354 | 0.4284 | 0.7429 | 0.2258 | – | – | 0.3322 | – |
| Baichuan-M3 | 235B | 0.5266 | 0.5956 | 0.8109 | 0.2500 | – | – | **0.6510** | – |
| **General LLMs** | | | | | | | | | |
| SDAR-Chat | 8B | 0.1421 | 0.1996 | 0.5486 | 0.1976 | – | – | 0.0677 | – |
| SDAR-Chat | 30B-A3B | 0.1254 | 0.1850 | 0.5068 | 0.1210 | – | – | 0.0652 | – |
| **General MLLMs** | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.2382 | – | 0.6144 | 0.1714 | 0.1230 | 0.6269 | 0.0368 | 0.4927 |
| LLaVA-OneVision-1.5 | 8B | 0.4127 | 0.4838 | 0.6646 | 0.2077 | 0.2068 | 0.7117 | 0.0876 | 0.6154 |
| MiniCPM-V 2.6 | 8B | 0.3469 | – | 0.6270 | 0.1331 | 0.1151 | 0.6086 | 0.0099 | 0.4583 |
| Intern-S1-mini | 8B | 0.2790 | 0.4838 | 0.8307 | 0.2883 | 0.2623 | 0.7387 | 0.3774 | 0.3237 |
| InternVL3.5 | 8B | 0.4316 | 0.4441 | 0.7732 | 0.2198 | 0.2480 | 0.7281 | 0.1173 | 0.5982 |
| Qwen3-VL-Instruct | 4B | 0.4232 | 0.4399 | 0.8276 | 0.2601 | 0.2146 | 0.7149 | 0.3692 | 0.4949 |
| Qwen3-VL-Instruct | 8B | 0.5099 | 0.5371 | 0.7294 | 0.1996 | 0.2281 | 0.7305 | – | 0.5259 |
| Qwen3-VL-Thinking | 8B | 0.3626 | 0.3354 | 0.7147 | 0.1794 | 0.2516 | 0.7319 | – | 0.5209 |
| Qwen3.5 | 4B | 0.4650 | 0.5266 | 0.7367 | 0.1996 | 0.3696 | 0.8036 | – | 0.6671 |
| Qwen3.5 | 9B | 0.5225 | 0.5643 | 0.7858 | 0.2278 | 0.3660 | 0.7947 | – | 0.7293 |
| **— Models > 10B —** | | | | | | | | | |
| Llama 3.2-Vision | 11B | – | – | – | – | 0.2146 | 0.6536 | – | 0.5110 |
| Llama 3.2-Vision | 90B | – | – | – | – | 0.2992 | 0.7731 | – | 0.5864 |
| Intern-S1 | 235B-A22B | 0.5392 | 0.6437 | 0.8840 | 0.3609 | 0.1471 | 0.5273 | 0.4437 | 0.3391 |
| Intern-S1-Pro | 1T-A22B | 0.3918 | 0.4368 | 0.6029 | 0.2863 | 0.4335 | 0.8338 | 0.3803 | 0.6881 |
| Intern-S2-Preview | 35B-A3B | 0.5716 | 0.6071 | 0.8171 | 0.3569 | 0.3184 | 0.7820 | 0.2747 | 0.6690 |
| InternVL3.5 | 14B | 0.4389 | – | 0.7544 | 0.2339 | 0.2566 | 0.7379 | 0.1340 | 0.4521 |
| InternVL3.5 | 38B | 0.4692 | 0.5810 | 0.7503 | 0.2661 | 0.2871 | 0.7584 | – | 0.6110 |
| InternVL3.5 | 20B-A4B | 0.4692 | 0.4963 | 0.7043 | 0.2278 | 0.0903 | 0.5888 | 0.1223 | 0.6068 |
| InternVL3.5 | 30B-A3B | 0.4838 | – | 0.8234 | 0.3609 | 0.3028 | 0.7737 | 0.1421 | 0.5968 |
| Qwen3-VL-Instruct | 32B | 0.4504 | 0.4922 | 0.8694 | 0.3246 | 0.3213 | 0.7806 | 0.4769 | 0.6199 |
| Qwen3-VL-Thinking | 32B | 0.3950 | 0.4002 | 0.7659 | 0.2480 | 0.3021 | 0.7740 | – | 0.6398 |
| Qwen3-VL-Instruct | 30B-A3B | 0.4671 | 0.5152 | 0.7816 | 0.2359 | 0.3241 | 0.7805 | – | 0.5693 |
| Qwen3-VL-Thinking | 30B-A3B | 0.2832 | 0.4002 | 0.7503 | 0.2077 | 0.3063 | 0.7768 | – | 0.5959 |
| Qwen3-VL-Instruct | 235B-A22B | 0.5256 | 0.5695 | 0.8840 | 0.3286 | 0.4136 | 0.8260 | 0.5122 | 0.6726 |
| Qwen3-VL-Thinking | 235B-A22B | 0.4138 | 0.4441 | 0.7827 | 0.2157 | 0.3973 | 0.8156 | 0.5106 | 0.3619 |
| Qwen3.5 | 35B-A3B | <u>0.6270</u> | <u>0.6907</u> | 0.8621 | 0.3790 | 0.3838 | 0.8126 | 0.3557 | 0.7476 |
| Qwen3.8 | 27B | 0.5444 | 0.6458 | 0.8297 | 0.2540 | 0.4989 | 0.8581 | – | 0.6193 |
| Gemma-4-IT | 31B | 0.5590 | 0.6604 | 0.8234 | 0.2823 | 0.4072 | 0.8162 | – | 0.6733 |
| **General understanding–generation models** | | | | | | | | | |
| Janus-Pro | 7B | 0.2236 | – | 0.5862 | 0.1210 | 0.0846 | 0.4531 | 0.0000 | 0.4475 |
| BAGEL | 14B-A7B | 0.2685 | 0.2153 | 0.6803 | 0.1331 | 0.1898 | 0.6583 | 0.0338 | 0.5791 |
| MMaDA-Base | 8B | – | – | – | – | 0.0185 | 0.3799 | – | 0.3026 |
| Show-o2 | 7B | 0.2132 | – | 0.5873 | 0.1190 | 0.1613 | 0.6690 | – | 0.4989 |
| Lumina-DiMOO | 8B | – | – | – | – | 0.1308 | 0.4934 | – | 0.4033 |
| InternVL-U | 4B | 0.2853 | 0.1923 | 0.6249 | 0.1310 | 0.1031 | 0.5346 | 0.0000 | 0.3756 |
| SenseNova-U1-MoT | 8B | – | – | 0.0867 | 0.0343 | 0.1926 | 0.6813 | – | 0.5987 |
| Lance | 3B | – | – | – | – | 0.0441 | 0.3950 | – | 0.2074 |
| **Medical MLLMs** | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0000 | 0.0021 | 0.5935 | 0.2802 | 0.0000 | 0.0000 | – | 0.2359 |
| LLaVA-Med | 7B | – | – | 0.5549 | 0.1230 | 0.0291 | 0.3164 | – | 0.3070 |
| HuatuoGPT-V | 7B | 0.3469 | 0.3103 | 0.7377 | 0.2802 | 0.2054 | 0.6981 | 0.0935 | 0.5619 |
| GMAI-VL | 7B | 0.2456 | 0.3866 | 0.5444 | 0.1190 | 0.1535 | 0.6562 | 0.0809 | 0.5084 |
| BiMediX2 | 8B | 0.3563 | 0.3062 | 0.7691 | 0.2480 | 0.2630 | 0.7403 | 0.0528 | 0.4803 |
| MedVLM-R1 | 2B | 0.1306 | – | 0.5507 | 0.1351 | 0.0583 | 0.5335 | – | 0.4435 |
| MedGemma-IT | 4B | 0.3480 | 0.3542 | 0.6991 | 0.2157 | 0.0391 | 0.4153 | 0.2477 | 0.5583 |
| MedGemma-1.5-IT | 4B | 0.3668 | 0.3448 | 0.7388 | 0.2056 | 0.0640 | 0.5148 | 0.3137 | 0.4395 |
| QoQ-Med-VL | 7B | 0.4253 | 0.4159 | 0.7680 | 0.3004 | 0.1478 | 0.6551 | 0.0879 | 0.4785 |
| Lingshu | 7B | 0.3741 | 0.3720 | 0.7555 | 0.2823 | 0.2075 | 0.7120 | 0.0740 | 0.6237 |
| Hulu-Med | 7B | 0.4180 | 0.5078 | 0.8025 | 0.3145 | 0.2189 | 0.7167 | 0.2747 | 0.6681 |
| ClinFusion | 8B | 0.4431 | 0.4796 | 0.7231 | 0.2157 | 0.2353 | 0.7302 | – | 0.6982 |
| **— Models > 10B —** | | | | | | | | | |
| MedDr | 40B | – | – | – | – | 0.1365 | 0.6301 | – | 0.5241 |
| HuatuoGPT-V | 34B | 0.3678 | 0.3501 | 0.7659 | 0.2661 | 0.2886 | 0.7520 | 0.1012 | 0.5590 |
| MedGemma-IT | 27B | 0.4702 | 0.5559 | 0.8276 | 0.2440 | 0.0128 | 0.3594 | 0.4086 | 0.5558 |
| QoQ-Med-VL | 32B | 0.3427 | 0.3981 | 0.6301 | 0.2056 | 0.2751 | 0.7531 | – | 0.4955 |
| Lingshu | 32B | 0.4451 | 0.5235 | 0.8245 | <u>0.3810</u> | 0.3433 | 0.7861 | 0.1533 | 0.6934 |
| Hulu-Med | 14B | 0.3971 | 0.4577 | 0.8234 | 0.3266 | 0.2992 | 0.7690 | 0.3230 | 0.6820 |
| Hulu-Med | 32B | 0.4859 | 0.5486 | 0.8642 | 0.2944 | 0.2935 | 0.7581 | 0.3018 | 0.7148 |
| Hulu-Med | 30B-A3B | 0.4629 | 0.5413 | 0.8297 | 0.2681 | 0.3547 | 0.7933 | 0.3427 | 0.7429 |
| Hulu-Med | 235B-A22B | 0.5078 | 0.3866 | 0.8788 | 0.3044 | 0.4023 | 0.8188 | 0.3346 | 0.6175 |
| ClinFusion | 32B | – | – | 0.7555 | 0.2137 | 0.2132 | 0.7152 | – | 0.7459 |
| **Medical understanding–generation models** | | | | | | | | | |
| HealthGPT-M | 3B | 0.3824 | – | 0.7450 | 0.2218 | 0.1862 | 0.6907 | 0.0801 | 0.4453 |
| HealthGPT-L | 14B | 0.4556 | 0.5068 | 0.8036 | 0.3206 | 0.2871 | 0.7578 | 0.1299 | 0.6247 |
| HealthGPT-XL | 32B | – | – | 0.8098 | 0.2581 | 0.2658 | 0.7469 | 0.1218 | 0.6297 |
| UniMedVL | 14B | 0.1526 | 0.1264 | 0.7116 | 0.2419 | 0.0249 | 0.3870 | 0.0000 | 0.5096 |
| **Proprietary MLLMs** | | | | | | | | | |
| GPT-4o | – | – | – | 0.8746 | 0.3286 | 0.3440 | 0.7734 | 0.2951 | 0.6732 |
| GPT-5.4 | – | – | – | – | – | <u>0.5544</u> | 0.8696 | <u>0.5570</u> | 0.7590 |
| GPT-6.2-Sol | – | **0.6688** | **0.7691** | **0.9154** | 0.3649 | **0.7100** | **0.9298** | 0.4337 | **0.8629** |
| Gemini-2.5-Flash | – | – | – | <u>0.8892</u> | **0.4093** | 0.4122 | 0.8316 | 0.4504 | 0.7163 |
| Claude-Sonnet-4 | – | – | – | – | – | 0.3873 | 0.7906 | – | 0.6192 |
| Claude-Opus-4.6 | – | – | – | – | – | 0.5529 | <u>0.8793</u> | 0.4670 | 0.7620 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.5214 | 0.5183 | 0.7753 | 0.2903 | 0.4748 | 0.8483 | 0.1972 | <u>0.7748</u> |

(p.48-49, Table 6)

**Figure 6c の表: TemMed-Bench のサブメトリクス**（画像対選択・VQA は正解率、レポート生成は RaTEScore・BLEU-1・ROUGE-L・METEOR。単位は %。Sage-Med-Preview は画像対選択正解率を除く全指標で 14 モデルすべてを上回る）:

| モデル | 画像対選択 Acc | VQA Acc | RaTEScore | BLEU-1 | ROUGE-L | METEOR |
|---|---|---|---|---|---|---|
| Sage-Med-Preview-35B-A3B（ours） | 41.88 | 91.15 | 52.91 | 32.32 | 35.44 | 31.94 |
| Qwen3.8-27B | 14.62 | 56.60 | 47.04 | 18.20 | 21.45 | 23.24 |
| InternVL3.5-30B-A3B | 34.11 | 60.80 | 50.09 | 20.37 | 22.20 | 26.03 |
| ClinFusion-8B | 37.94 | 68.65 | 45.26 | 30.64 | 31.33 | 29.90 |
| Hulu-Med-30B-A3B | 32.02 | 61.25 | 47.67 | 22.37 | 23.38 | 20.96 |
| Intern-S2-Preview-35B-A3B | 38.17 | 65.60 | 48.12 | 27.95 | 29.20 | 29.39 |
| Qwen3.5-35B-A3B | 35.15 | 67.25 | 48.64 | 17.09 | 21.27 | 27.09 |
| ClinFusion-32B | 35.61 | 72.50 | 46.14 | 27.84 | 30.55 | 30.39 |
| Hulu-Med-235B-A22B | 36.77 | 72.55 | 50.74 | 23.56 | 25.77 | 22.46 |
| GPT-5.4 | 45.94 | 71.15 | 47.85 | 21.96 | 19.21 | 20.91 |
| GPT-6.2-Sol | 56.61 | 78.85 | 48.31 | 21.71 | 22.91 | 19.95 |
| Gemini-2.5-Flash | 38.52 | 53.50 | 46.01 | 21.52 | 21.35 | 23.99 |
| Gemini-4-Argon | 54.18 | 83.25 | 44.38 | 18.09 | 18.77 | 18.29 |
| Claude-Opus-4.6 | 19.37 | 50.90 | 47.04 | 14.93 | 16.93 | 22.65 |
| Claude-Opus-5.5 | 39.10 | 58.75 | 45.07 | 14.94 | 18.65 | 24.61 |

(p.34, Figure 6c の表。OCR の HTML 表と原本の文字層が一致することを確認。)

**Figure 7f（MMedBench の 6 言語別正解率、%）**:

| モデル | サイズ | English | Chinese | Japanese | French | Russian | Spanish | Overall |
|---|---|---|---|---|---|---|---|---|
| Sage-Med-Preview-35B-A3B（ours） | 35B-A3B | 90.81 | **96.12** | 87.44 | 82.80 | 83.59 | 89.72 | 91.71 |
| Qwen3.8-27B | 27B | 84.21 | 90.13 | 82.91 | 78.30 | 82.81 | 87.42 | 87.12 |
| InternVL3.5-30B-A3B | 30B-A3B | 74.00 | 85.79 | 70.85 | 67.20 | 77.73 | 80.05 | 80.23 |
| ClinFusion-8B | 8B | 72.98 | 89.23 | 62.81 | 59.16 | 71.88 | 77.39 | 79.65 |
| Hulu-Med-30B-A3B | 30B-A3B | 83.27 | 88.88 | 76.38 | 73.15 | 79.30 | 82.42 | 84.23 |
| Intern-S2-Preview-35B-A3B | 35B-A3B | 83.97 | 94.78 | 82.41 | 82.64 | 85.55 | 89.50 | 90.01 |
| Qwen3.5-35B-A3B | 35B-A3B | 84.92 | 90.72 | 84.42 | 77.81 | 84.38 | 88.26 | 87.78 |
| ClinFusion-32B | 32B | 82.40 | 92.70 | 77.89 | 67.04 | 81.64 | 86.03 | 86.46 |
| Hulu-Med-235B-A22B | 235B-A22B | 89.55 | 92.18 | 86.43 | 82.15 | 82.03 | 88.73 | 89.50 |
| GPT-5.4 | – | 93.01 | 90.63 | 91.96 | 87.78 | 84.77 | 92.82 | 91.34 |
| Claude-Opus-4.6 | – | 92.07 | 92.44 | 91.96 | 92.60 | 87.11 | 92.92 | 92.38 |
| Gemini-2.5-Flash | – | 92.62 | 87.36 | 92.96 | 87.78 | 84.77 | 91.25 | 89.48 |
| GPT-6.2-Sol | – | **96.62** | 94.22 | **95.48** | **92.93** | **87.50** | **94.38** | **94.36** |

(p.36, Figure 7f の表。太字は原本のフォント情報から判定。)

**Table 7 医療レポート生成ベンチ**（(a) MIMIC-CXR、(b) CheXpert Plus、(c) IU X-ray。サブ表ごとの最良を太字・2 位を下線。RaTE は RaTEScore）:

| Model | Size | METEOR | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | RaTE |
|---|---|---|---|---|---|---|---|---|---|---|
| **(a) MIMIC-CXR** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.1805 | 0.1831 | 0.0677 | 0.0188 | 0.0036 | 0.2193 | 0.0292 | 0.2065 | 0.4515 |
| LLaVA-OneVision-1.5 | 8B | 0.2048 | 0.2212 | 0.1020 | 0.0397 | 0.0095 | 0.2446 | 0.0445 | 0.2315 | 0.4526 |
| MiniCPM-V 2.6 | 8B | 0.1606 | 0.1552 | 0.0593 | 0.0172 | 0.0036 | 0.2118 | 0.0303 | 0.2001 | 0.4594 |
| Intern-S1-mini | 8B | 0.2130 | 0.1013 | 0.0495 | 0.0232 | 0.0086 | 0.1835 | 0.0367 | 0.1763 | 0.5402 |
| InternVL3.5 | 8B | 0.2395 | 0.2575 | 0.1274 | 0.0646 | 0.0254 | 0.2920 | 0.0680 | 0.2772 | 0.5326 |
| Qwen3-VL-Instruct | 4B | 0.2173 | 0.1885 | 0.0851 | 0.0362 | 0.0088 | 0.2288 | 0.0441 | 0.2149 | 0.4892 |
| Qwen3-VL-Instruct | 8B | 0.2175 | 0.2011 | 0.0882 | 0.0364 | 0.0107 | 0.2298 | 0.0422 | 0.2171 | 0.4850 |
| Qwen3-VL-Thinking | 8B | 0.1538 | 0.0584 | 0.0259 | 0.0098 | 0.0026 | 0.1513 | 0.0218 | 0.1463 | 0.5074 |
| Qwen3.5 | 4B | 0.2527 | 0.2632 | 0.1399 | 0.0761 | 0.0366 | 0.3033 | 0.0836 | 0.2909 | **0.5572** |
| Qwen3.5 | 9B | 0.2467 | 0.2558 | 0.1349 | 0.0719 | 0.0349 | 0.2961 | 0.0822 | 0.2836 | <u>0.5569</u> |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1402 | 0.1466 | 0.0513 | 0.0147 | 0.0024 | 0.1850 | 0.0292 | 0.1734 | 0.4348 |
| Llama 3.2-Vision | 90B | 0.1061 | 0.0964 | 0.0342 | 0.0081 | 0.0011 | 0.1369 | 0.0211 | 0.1282 | 0.4616 |
| Intern-S1 | 235B-A22B | 0.2221 | 0.0981 | 0.0530 | 0.0277 | 0.0121 | 0.1912 | 0.0437 | 0.1841 | 0.5497 |
| Intern-S1-Pro | 1T-A22B | 0.1981 | 0.2157 | 0.1018 | 0.0479 | 0.0187 | 0.2616 | 0.0556 | 0.2508 | 0.5130 |
| Intern-S2-Preview | 35B-A3B | **0.2573** | **0.2825** | **0.1627** | <u>0.0991</u> | <u>0.0610</u> | <u>0.3329</u> | <u>0.1101</u> | <u>0.3190</u> | 0.5456 |
| InternVL3.5 | 14B | 0.2346 | 0.2550 | 0.1299 | 0.0692 | 0.0320 | 0.3025 | 0.0769 | 0.2886 | 0.5407 |
| InternVL3.5 | 38B | 0.2181 | 0.2031 | 0.1059 | 0.0573 | 0.0309 | 0.2865 | 0.0807 | 0.2749 | 0.5305 |
| InternVL3.5 | 20B-A4B | 0.0777 | 0.0799 | 0.0346 | 0.0162 | 0.0107 | 0.1281 | 0.0285 | 0.1257 | 0.4926 |
| InternVL3.5 | 30B-A3B | 0.2425 | 0.2580 | 0.1372 | 0.0764 | 0.0403 | 0.3169 | 0.0885 | 0.3040 | 0.5459 |
| Qwen3-VL-Instruct | 32B | 0.2141 | 0.1481 | 0.0672 | 0.0293 | 0.0083 | 0.2053 | 0.0395 | 0.1943 | 0.4934 |
| Qwen3-VL-Thinking | 32B | 0.1779 | 0.0746 | 0.0342 | 0.0136 | 0.0035 | 0.1662 | 0.0274 | 0.1593 | 0.5178 |
| Qwen3-VL-Instruct | 30B-A3B | 0.2121 | 0.2012 | 0.0918 | 0.0391 | 0.0105 | 0.2317 | 0.0461 | 0.2207 | 0.4831 |
| Qwen3-VL-Thinking | 30B-A3B | 0.1679 | 0.0750 | 0.0338 | 0.0131 | 0.0035 | 0.1705 | 0.0268 | 0.1643 | 0.5274 |
| Qwen3-VL-Instruct | 235B-A22B | 0.1331 | 0.1127 | 0.0476 | 0.0189 | 0.0043 | 0.1724 | 0.0226 | 0.1648 | 0.4901 |
| Qwen3-VL-Thinking | 235B-A22B | 0.1890 | 0.0962 | 0.0416 | 0.0152 | 0.0037 | 0.1807 | 0.0277 | 0.1740 | 0.5182 |
| Qwen3.5 | 35B-A3B | 0.2397 | 0.2617 | 0.1426 | 0.0812 | 0.0452 | 0.3201 | 0.0934 | 0.3077 | 0.5449 |
| Qwen3.8 | 27B | 0.2375 | 0.2428 | 0.1320 | 0.0729 | 0.0373 | 0.3004 | 0.0849 | 0.2888 | 0.5432 |
| Gemma-4-IT | 31B | 0.2289 | 0.2460 | 0.1160 | 0.0522 | 0.0195 | 0.2706 | 0.0585 | 0.2559 | 0.5273 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.1521 | 0.1534 | 0.0567 | 0.0148 | 0.0025 | 0.2180 | 0.0316 | 0.2069 | 0.4483 |
| BAGEL | 14B-A7B | 0.1863 | 0.1866 | 0.0721 | 0.0222 | 0.0056 | 0.2119 | 0.0310 | 0.2000 | 0.4525 |
| MMaDA-Base | 8B | 0.0057 | 0.0027 | 0.0001 | 0.0000 | 0.0000 | 0.0114 | 0.0001 | 0.0104 | 0.3459 |
| Show-o2 | 7B | 0.1767 | 0.1695 | 0.0708 | 0.0231 | 0.0066 | 0.2254 | 0.0358 | 0.2109 | 0.4418 |
| Lumina-DiMOO | 8B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| InternVL-U | 4B | 0.2152 | 0.2309 | 0.1054 | 0.0456 | 0.0164 | 0.2599 | 0.0521 | 0.2463 | 0.5028 |
| SenseNova-U1-MoT | 8B | 0.2049 | 0.1867 | 0.0831 | 0.0346 | 0.0095 | 0.2117 | 0.0415 | 0.1996 | 0.4831 |
| Lance | 3B | 0.1085 | 0.1217 | 0.0363 | 0.0056 | 0.0005 | 0.1224 | 0.0159 | 0.1138 | 0.3981 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0381 | 0.0436 | 0.0136 | 0.0015 | 0.0001 | 0.0602 | 0.0080 | 0.0548 | 0.2927 |
| LLaVA-Med | 7B | 0.0827 | 0.0673 | 0.0134 | 0.0003 | 0.0001 | 0.1670 | 0.0215 | 0.1559 | 0.4213 |
| HuatuoGPT-V | 7B | 0.1926 | 0.2035 | 0.0862 | 0.0284 | 0.0072 | 0.2312 | 0.0395 | 0.2184 | 0.4769 |
| GMAI-VL | 7B | 0.0838 | 0.0798 | 0.0446 | 0.0266 | 0.0153 | 0.1450 | 0.0353 | 0.1415 | 0.5088 |
| BiMediX2 | 8B | 0.1251 | 0.1572 | 0.0434 | 0.0042 | 0.0005 | 0.2077 | 0.0208 | 0.1959 | 0.4432 |
| MedVLM-R1 | 2B | 0.1489 | 0.1733 | 0.0590 | 0.0106 | 0.0016 | 0.2111 | 0.0245 | 0.1980 | 0.4161 |
| MedGemma-IT | 4B | 0.2021 | 0.2372 | 0.1117 | 0.0503 | 0.0175 | 0.2734 | 0.0558 | 0.2583 | 0.5229 |
| MedGemma-1.5-IT | 4B | 0.2001 | 0.2111 | 0.1126 | 0.0634 | 0.0325 | 0.3063 | 0.0810 | 0.2949 | 0.5486 |
| QoQ-Med-VL | 7B | 0.1771 | 0.1073 | 0.0470 | 0.0180 | 0.0049 | 0.1724 | 0.0309 | 0.1630 | 0.4820 |
| Lingshu | 7B | 0.1995 | 0.2069 | 0.1007 | 0.0442 | 0.0218 | 0.3039 | 0.0819 | 0.2923 | 0.5037 |
| Hulu-Med | 7B | 0.2241 | 0.2448 | 0.1393 | 0.0823 | 0.0470 | 0.2905 | 0.0962 | 0.2800 | 0.5382 |
| ClinFusion | 8B | 0.2221 | 0.2385 | 0.1215 | 0.0590 | 0.0287 | 0.3100 | 0.0876 | 0.2961 | 0.5110 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.1741 | 0.1881 | 0.0867 | 0.0398 | 0.0184 | 0.2757 | 0.0615 | 0.2617 | 0.4845 |
| HuatuoGPT-V | 34B | 0.1933 | 0.2008 | 0.0803 | 0.0275 | 0.0078 | 0.2314 | 0.0378 | 0.2194 | 0.4770 |
| MedGemma-IT | 27B | 0.2052 | 0.2098 | 0.0973 | 0.0427 | 0.0147 | 0.2413 | 0.0513 | 0.2294 | 0.5015 |
| QoQ-Med-VL | 32B | 0.1396 | 0.1097 | 0.0395 | 0.0079 | 0.0011 | 0.1446 | 0.0177 | 0.1369 | 0.4111 |
| Lingshu | 32B | 0.1839 | 0.1918 | 0.0898 | 0.0375 | 0.0183 | 0.2894 | 0.0714 | 0.2778 | 0.5018 |
| Hulu-Med | 14B | 0.2304 | 0.2484 | 0.1432 | 0.0850 | 0.0509 | 0.2864 | 0.1020 | 0.2726 | 0.5295 |
| Hulu-Med | 32B | 0.2418 | 0.2631 | 0.1471 | 0.0854 | 0.0486 | 0.3218 | 0.0958 | 0.3106 | 0.5405 |
| Hulu-Med | 30B-A3B | 0.2339 | 0.2553 | 0.1449 | 0.0854 | 0.0490 | 0.2868 | 0.0976 | 0.2734 | 0.5335 |
| Hulu-Med | 235B-A22B | 0.2475 | 0.2720 | 0.1517 | 0.0874 | 0.0490 | 0.3087 | 0.0946 | 0.2956 | 0.5318 |
| ClinFusion | 32B | 0.2194 | 0.2267 | 0.1137 | 0.0539 | 0.0269 | 0.3055 | 0.0826 | 0.2930 | 0.5079 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.2080 | 0.2074 | 0.0913 | 0.0293 | 0.0081 | 0.2264 | 0.0395 | 0.2137 | 0.4588 |
| HealthGPT-L | 14B | 0.1800 | 0.2024 | 0.0829 | 0.0218 | 0.0051 | 0.2261 | 0.0357 | 0.2140 | 0.4647 |
| HealthGPT-XL | 32B | 0.0547 | 0.0302 | 0.0018 | 0.0001 | 0.0000 | 0.1587 | 0.0120 | 0.1523 | 0.4829 |
| UniMedVL | 14B | 0.2143 | 0.2267 | 0.1103 | 0.0551 | 0.0235 | 0.2831 | 0.0693 | 0.2711 | 0.5082 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.1954 | 0.1768 | 0.0745 | 0.0277 | 0.0070 | 0.2354 | 0.0420 | 0.2232 | 0.4869 |
| GPT-5.4 | – | 0.2337 | 0.2497 | 0.1163 | 0.0568 | 0.0271 | 0.2728 | 0.0568 | 0.2635 | 0.5365 |
| GPT-6.2-Sol | – | 0.2260 | 0.2550 | 0.1309 | 0.0660 | 0.0296 | 0.3164 | 0.0784 | 0.3031 | 0.5481 |
| Gemini-2.5-Flash | – | 0.2249 | 0.2084 | 0.0931 | 0.0372 | 0.0116 | 0.2461 | 0.0477 | 0.2351 | 0.4966 |
| Claude-Sonnet-4 | – | 0.0345 | 0.0317 | 0.0124 | 0.0038 | 0.0008 | 0.0328 | 0.0048 | 0.0306 | 0.4950 |
| Claude-Opus-4.6 | – | 0.2250 | 0.1402 | 0.0699 | 0.0315 | 0.0105 | 0.1973 | 0.0439 | 0.1874 | 0.5084 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | <u>0.2557</u> | <u>0.2810</u> | <u>0.1626</u> | **0.1009** | **0.0639** | **0.3464** | **0.1166** | **0.3337** | 0.5463 |
| **(b) CheXpert Plus** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.1692 | 0.1541 | 0.0545 | 0.0135 | 0.0019 | 0.2183 | 0.0306 | 0.2072 | 0.4251 |
| LLaVA-OneVision-1.5 | 8B | 0.1946 | 0.2077 | 0.0796 | 0.0267 | 0.0061 | 0.2489 | 0.0410 | 0.2387 | 0.4222 |
| MiniCPM-V 2.6 | 8B | 0.1579 | 0.1290 | 0.0457 | 0.0117 | 0.0029 | 0.2051 | 0.0281 | 0.1968 | 0.4250 |
| Intern-S1-mini | 8B | 0.1895 | 0.0794 | 0.0363 | 0.0150 | 0.0055 | 0.1713 | 0.0331 | 0.1660 | 0.4970 |
| InternVL3.5 | 8B | 0.2199 | 0.2228 | 0.0937 | 0.0392 | 0.0137 | 0.2938 | 0.0606 | 0.2814 | 0.4892 |
| Qwen3-VL-Instruct | 4B | 0.1712 | 0.1265 | 0.0474 | 0.0120 | 0.0029 | 0.2168 | 0.0336 | 0.2070 | 0.4488 |
| Qwen3-VL-Instruct | 8B | 0.2038 | 0.1781 | 0.0681 | 0.0235 | 0.0053 | 0.2323 | 0.0372 | 0.2209 | 0.4444 |
| Qwen3-VL-Thinking | 8B | 0.1457 | 0.0540 | 0.0223 | 0.0070 | 0.0017 | 0.1513 | 0.0208 | 0.1460 | 0.4708 |
| Qwen3.5 | 4B | 0.1517 | 0.0450 | 0.0248 | 0.0130 | 0.0062 | 0.1554 | 0.0329 | 0.1511 | 0.5283 |
| Qwen3.5 | 9B | 0.1559 | 0.0465 | 0.0254 | 0.0129 | 0.0056 | 0.1516 | 0.0333 | 0.1474 | 0.5224 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1187 | 0.0936 | 0.0268 | 0.0051 | 0.0007 | 0.1583 | 0.0195 | 0.1476 | 0.4105 |
| Llama 3.2-Vision | 90B | 0.1302 | 0.1142 | 0.0395 | 0.0102 | 0.0021 | 0.1796 | 0.0296 | 0.1689 | 0.4283 |
| Intern-S1 | 235B-A22B | 0.1970 | 0.0785 | 0.0387 | 0.0162 | 0.0059 | 0.1829 | 0.0366 | 0.1764 | 0.5069 |
| Intern-S1-Pro | 1T-A22B | 0.1851 | 0.1798 | 0.0781 | 0.0330 | 0.0138 | 0.2552 | 0.0534 | 0.2436 | 0.4841 |
| Intern-S2-Preview | 35B-A3B | <u>0.2415</u> | 0.2511 | <u>0.1310</u> | <u>0.0698</u> | 0.0350 | **0.3773** | **0.1184** | **0.3666** | <u>0.5310</u> |
| InternVL3.5 | 14B | 0.2103 | 0.2367 | 0.1007 | 0.0475 | 0.0221 | 0.3045 | 0.0661 | 0.2908 | 0.5035 |
| InternVL3.5 | 38B | 0.1839 | 0.2132 | 0.1020 | 0.0475 | 0.0212 | 0.3287 | 0.1013 | 0.3184 | 0.4813 |
| InternVL3.5 | 20B-A4B | 0.0949 | 0.1036 | 0.0353 | 0.0119 | 0.0061 | 0.1292 | 0.0252 | 0.1234 | 0.5014 |
| InternVL3.5 | 30B-A3B | 0.2129 | 0.2410 | 0.1103 | 0.0462 | 0.0171 | 0.3206 | 0.0734 | 0.3073 | 0.5006 |
| Qwen3-VL-Instruct | 32B | 0.1988 | 0.1316 | 0.0542 | 0.0177 | 0.0045 | 0.2080 | 0.0365 | 0.1987 | 0.4572 |
| Qwen3-VL-Thinking | 32B | 0.1650 | 0.0660 | 0.0284 | 0.0094 | 0.0020 | 0.1650 | 0.0262 | 0.1585 | 0.4825 |
| Qwen3-VL-Instruct | 30B-A3B | 0.1984 | 0.1746 | 0.0687 | 0.0244 | 0.0055 | 0.2322 | 0.0389 | 0.2219 | 0.4456 |
| Qwen3-VL-Thinking | 30B-A3B | 0.1628 | 0.0739 | 0.0307 | 0.0104 | 0.0029 | 0.1745 | 0.0269 | 0.1680 | 0.4900 |
| Qwen3-VL-Instruct | 235B-A22B | 0.0836 | 0.0622 | 0.0239 | 0.0078 | 0.0010 | 0.1417 | 0.0126 | 0.1378 | 0.4791 |
| Qwen3-VL-Thinking | 235B-A22B | 0.1704 | 0.0846 | 0.0341 | 0.0102 | 0.0025 | 0.1810 | 0.0267 | 0.1751 | 0.4771 |
| Qwen3.5 | 35B-A3B | 0.2296 | 0.2469 | 0.1180 | 0.0545 | 0.0229 | 0.3237 | 0.0830 | 0.3087 | 0.5185 |
| Qwen3.8 | 27B | 0.2145 | 0.2351 | 0.1124 | 0.0550 | 0.0220 | 0.3309 | 0.0848 | 0.3190 | 0.5059 |
| Gemma-4-IT | 31B | 0.2102 | 0.2126 | 0.0881 | 0.0341 | 0.0127 | 0.2618 | 0.0530 | 0.2491 | 0.4779 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.0806 | 0.0672 | 0.0220 | 0.0044 | 0.0006 | 0.1587 | 0.0138 | 0.1543 | 0.4491 |
| BAGEL | 14B-A7B | 0.1794 | 0.1657 | 0.0566 | 0.0150 | 0.0036 | 0.2258 | 0.0316 | 0.2133 | 0.4208 |
| MMaDA-Base | 8B | 0.0071 | 0.0014 | 0.0001 | 0.0000 | 0.0000 | 0.0160 | 0.0003 | 0.0146 | 0.3550 |
| Show-o2 | 7B | 0.1682 | 0.1499 | 0.0534 | 0.0156 | 0.0045 | 0.2280 | 0.0337 | 0.2133 | 0.4153 |
| Lumina-DiMOO | 8B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| InternVL-U | 4B | 0.2034 | 0.1977 | 0.0784 | 0.0263 | 0.0066 | 0.2571 | 0.0454 | 0.2441 | 0.4694 |
| SenseNova-U1-MoT | 8B | 0.1821 | 0.1508 | 0.0586 | 0.0185 | 0.0045 | 0.2237 | 0.0358 | 0.2147 | 0.4520 |
| Lance | 3B | 0.1154 | 0.1403 | 0.0424 | 0.0070 | 0.0005 | 0.1411 | 0.0204 | 0.1312 | 0.3492 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0379 | 0.0445 | 0.0108 | 0.0010 | 0.0002 | 0.0598 | 0.0068 | 0.0540 | 0.2551 |
| LLaVA-Med | 7B | 0.0811 | 0.0829 | 0.0194 | 0.0006 | 0.0000 | 0.1758 | 0.0247 | 0.1648 | 0.4105 |
| HuatuoGPT-V | 7B | 0.1828 | 0.1818 | 0.0662 | 0.0173 | 0.0027 | 0.2292 | 0.0338 | 0.2166 | 0.4419 |
| GMAI-VL | 7B | 0.2188 | 0.2231 | 0.1126 | 0.0580 | 0.0294 | 0.3307 | 0.1070 | 0.3194 | 0.4844 |
| BiMediX2 | 8B | 0.1119 | 0.1444 | 0.0309 | 0.0022 | 0.0002 | 0.1931 | 0.0169 | 0.1836 | 0.4099 |
| MedVLM-R1 | 2B | 0.1467 | 0.1659 | 0.0487 | 0.0092 | 0.0008 | 0.2265 | 0.0249 | 0.2140 | 0.3942 |
| MedGemma-IT | 4B | 0.2059 | 0.2324 | 0.0983 | 0.0457 | 0.0190 | 0.2782 | 0.0593 | 0.2625 | 0.4826 |
| MedGemma-1.5-IT | 4B | 0.1863 | 0.2010 | 0.0856 | 0.0413 | 0.0175 | 0.3076 | 0.0705 | 0.2961 | 0.5036 |
| QoQ-Med-VL | 7B | 0.1619 | 0.0926 | 0.0374 | 0.0110 | 0.0023 | 0.1798 | 0.0268 | 0.1728 | 0.4468 |
| Lingshu | 7B | 0.1659 | 0.1945 | 0.0689 | 0.0229 | 0.0075 | 0.2862 | 0.0563 | 0.2740 | 0.4566 |
| Hulu-Med | 7B | 0.1841 | 0.2118 | 0.0985 | 0.0443 | 0.0181 | 0.2648 | 0.0744 | 0.2509 | 0.5005 |
| ClinFusion | 8B | **0.2478** | **0.2745** | **0.1438** | **0.0794** | **0.0397** | 0.3560 | 0.1053 | 0.3398 | 0.4715 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.1418 | 0.1641 | 0.0626 | 0.0240 | 0.0094 | 0.2586 | 0.0476 | 0.2478 | 0.4525 |
| HuatuoGPT-V | 34B | 0.1812 | 0.1667 | 0.0625 | 0.0174 | 0.0036 | 0.2504 | 0.0335 | 0.2407 | 0.4304 |
| MedGemma-IT | 27B | 0.1683 | 0.1312 | 0.0556 | 0.0207 | 0.0061 | 0.1926 | 0.0436 | 0.1812 | 0.4656 |
| QoQ-Med-VL | 32B | 0.1432 | 0.1079 | 0.0377 | 0.0062 | 0.0011 | 0.1681 | 0.0174 | 0.1623 | 0.3782 |
| Lingshu | 32B | 0.1587 | 0.1859 | 0.0720 | 0.0258 | 0.0103 | 0.2855 | 0.0614 | 0.2749 | 0.4565 |
| Hulu-Med | 14B | 0.1798 | 0.2121 | 0.0961 | 0.0423 | 0.0171 | 0.2483 | 0.0684 | 0.2324 | 0.4830 |
| Hulu-Med | 32B | 0.2053 | 0.2472 | 0.1102 | 0.0459 | 0.0205 | 0.3107 | 0.0717 | 0.2963 | 0.4996 |
| Hulu-Med | 30B-A3B | 0.1899 | 0.2329 | 0.1050 | 0.0449 | 0.0179 | 0.2659 | 0.0667 | 0.2494 | 0.4919 |
| Hulu-Med | 235B-A22B | 0.2057 | 0.2428 | 0.1095 | 0.0501 | 0.0217 | 0.2878 | 0.0716 | 0.2733 | 0.4915 |
| ClinFusion | 32B | 0.2270 | 0.2382 | 0.1164 | 0.0560 | 0.0247 | 0.3221 | 0.0816 | 0.3074 | 0.4713 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.1957 | 0.1667 | 0.0620 | 0.0170 | 0.0041 | 0.2188 | 0.0337 | 0.2061 | 0.4147 |
| HealthGPT-L | 14B | 0.1744 | 0.1855 | 0.0630 | 0.0119 | 0.0019 | 0.2289 | 0.0311 | 0.2167 | 0.4434 |
| HealthGPT-XL | 32B | 0.0446 | 0.0138 | 0.0012 | 0.0000 | 0.0000 | 0.1478 | 0.0076 | 0.1447 | 0.4443 |
| UniMedVL | 14B | 0.2345 | 0.2430 | 0.1223 | 0.0579 | 0.0237 | 0.3358 | 0.0947 | 0.3252 | 0.4912 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.1641 | 0.1419 | 0.0555 | 0.0166 | 0.0038 | 0.2355 | 0.0403 | 0.2239 | 0.4431 |
| GPT-5.4 | – | 0.2311 | 0.2252 | 0.1004 | 0.0445 | 0.0171 | 0.2831 | 0.0617 | 0.2722 | 0.5079 |
| GPT-6.2-Sol | – | 0.2144 | 0.2486 | 0.1124 | 0.0490 | 0.0234 | 0.3256 | 0.0750 | 0.3112 | 0.5082 |
| Gemini-2.5-Flash | – | 0.2094 | 0.1615 | 0.0670 | 0.0242 | 0.0066 | 0.2444 | 0.0452 | 0.2352 | 0.4547 |
| Claude-Sonnet-4 | – | 0.0508 | 0.0453 | 0.0138 | 0.0033 | 0.0009 | 0.0605 | 0.0068 | 0.0577 | 0.4916 |
| Claude-Opus-4.6 | – | 0.2131 | 0.1399 | 0.0631 | 0.0233 | 0.0065 | 0.2121 | 0.0424 | 0.2030 | 0.4710 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.2248 | <u>0.2516</u> | 0.1272 | 0.0668 | <u>0.0361</u> | <u>0.3729</u> | <u>0.1179</u> | <u>0.3601</u> | **0.5320** |
| **(c) IU X-ray** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.2501 | 0.2076 | 0.0844 | 0.0283 | 0.0080 | 0.2831 | 0.0451 | 0.2717 | 0.5237 |
| LLaVA-OneVision-1.5 | 8B | 0.2717 | 0.2359 | 0.1154 | 0.0434 | 0.0143 | 0.2761 | 0.0500 | 0.2665 | 0.4825 |
| MiniCPM-V 2.6 | 8B | 0.1879 | 0.1209 | 0.0473 | 0.0165 | 0.0041 | 0.2275 | 0.0311 | 0.2202 | 0.5262 |
| Intern-S1-mini | 8B | 0.2660 | 0.0995 | 0.0559 | 0.0301 | 0.0138 | 0.2061 | 0.0526 | 0.2001 | 0.5995 |
| InternVL3.5 | 8B | 0.3239 | 0.2747 | 0.1417 | 0.0724 | 0.0287 | 0.3473 | 0.0876 | 0.3280 | 0.5830 |
| Qwen3-VL-Instruct | 4B | 0.2390 | 0.1505 | 0.0688 | 0.0283 | 0.0086 | 0.2563 | 0.0462 | 0.2457 | 0.5441 |
| Qwen3-VL-Instruct | 8B | 0.2658 | 0.1986 | 0.0906 | 0.0345 | 0.0117 | 0.2626 | 0.0489 | 0.2521 | 0.5210 |
| Qwen3-VL-Thinking | 8B | 0.1377 | 0.0368 | 0.0198 | 0.0097 | 0.0043 | 0.1370 | 0.0233 | 0.1337 | 0.5426 |
| Qwen3.5 | 4B | 0.3271 | 0.3770 | 0.2300 | 0.1459 | 0.0873 | 0.4490 | 0.1695 | 0.4270 | **0.6638** |
| Qwen3.5 | 9B | 0.2610 | 0.0780 | 0.0512 | 0.0334 | 0.0207 | 0.2105 | 0.0623 | 0.2053 | 0.6190 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1621 | 0.1579 | 0.0473 | 0.0150 | 0.0027 | 0.2242 | 0.0288 | 0.2089 | 0.5003 |
| Llama 3.2-Vision | 90B | 0.1904 | 0.1668 | 0.0751 | 0.0303 | 0.0075 | 0.2500 | 0.0558 | 0.2377 | 0.5383 |
| Intern-S1 | 235B-A22B | 0.2688 | 0.0962 | 0.0579 | 0.0336 | 0.0170 | 0.2166 | 0.0608 | 0.2100 | 0.6058 |
| Intern-S1-Pro | 1T-A22B | 0.2570 | 0.2080 | 0.1021 | 0.0518 | 0.0237 | 0.2883 | 0.0660 | 0.2733 | 0.4869 |
| Intern-S2-Preview | 35B-A3B | 0.3302 | <u>0.3781</u> | 0.2300 | 0.1390 | 0.0827 | **0.4707** | 0.1764 | <u>0.4399</u> | 0.6240 |
| InternVL3.5 | 14B | 0.3010 | 0.2999 | 0.1605 | 0.0858 | 0.0319 | 0.3767 | 0.0976 | 0.3564 | 0.6238 |
| InternVL3.5 | 38B | 0.2930 | 0.3163 | 0.1950 | 0.1199 | 0.0583 | 0.4277 | 0.1661 | 0.4106 | 0.5933 |
| InternVL3.5 | 20B-A4B | 0.3104 | 0.2848 | 0.1679 | 0.1021 | 0.0542 | 0.3770 | 0.1370 | 0.3622 | 0.6029 |
| InternVL3.5 | 30B-A3B | <u>0.3430</u> | 0.3549 | 0.2036 | 0.1165 | 0.0604 | 0.4188 | 0.1432 | 0.3951 | 0.6335 |
| Qwen3-VL-Instruct | 32B | 0.3042 | 0.1794 | 0.0882 | 0.0449 | 0.0194 | 0.2638 | 0.0572 | 0.2510 | 0.5704 |
| Qwen3-VL-Thinking | 32B | 0.2055 | 0.0669 | 0.0352 | 0.0174 | 0.0073 | 0.1750 | 0.0344 | 0.1704 | 0.5596 |
| Qwen3-VL-Instruct | 30B-A3B | 0.2487 | 0.1957 | 0.0891 | 0.0369 | 0.0141 | 0.2566 | 0.0482 | 0.2468 | 0.5201 |
| Qwen3-VL-Thinking | 30B-A3B | 0.1974 | 0.0672 | 0.0357 | 0.0178 | 0.0078 | 0.1789 | 0.0349 | 0.1749 | 0.5871 |
| Qwen3-VL-Instruct | 235B-A22B | 0.2688 | 0.1837 | 0.0828 | 0.0350 | 0.0120 | 0.2530 | 0.0454 | 0.2440 | 0.5384 |
| Qwen3-VL-Thinking | 235B-A22B | 0.2186 | 0.0761 | 0.0402 | 0.0203 | 0.0093 | 0.1882 | 0.0380 | 0.1829 | 0.5833 |
| Qwen3.5 | 35B-A3B | 0.3414 | **0.3863** | 0.2365 | 0.1493 | 0.0886 | 0.4658 | 0.1738 | **0.4430** | 0.6378 |
| Qwen3.8 | 27B | **0.3454** | 0.3173 | 0.1871 | 0.1108 | 0.0611 | 0.3781 | 0.1275 | 0.3556 | 0.6080 |
| Gemma-4-IT | 31B | 0.3110 | 0.3175 | 0.1759 | 0.1029 | 0.0544 | 0.3883 | 0.1203 | 0.3610 | 0.6237 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.1770 | 0.1748 | 0.0604 | 0.0138 | 0.0032 | 0.2517 | 0.0255 | 0.2420 | 0.5080 |
| BAGEL | 14B-A7B | 0.2478 | 0.1935 | 0.0858 | 0.0346 | 0.0091 | 0.2634 | 0.0489 | 0.2533 | 0.5437 |
| MMaDA-Base | 8B | 0.0020 | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0037 | 0.0000 | 0.0037 | 0.3988 |
| Show-o2 | 7B | 0.2323 | 0.1883 | 0.0946 | 0.0408 | 0.0192 | 0.3008 | 0.0574 | 0.2881 | 0.5191 |
| Lumina-DiMOO | 8B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| InternVL-U | 4B | 0.3060 | 0.2728 | 0.1334 | 0.0593 | 0.0242 | 0.3443 | 0.0802 | 0.3289 | 0.5861 |
| SenseNova-U1-MoT | 8B | 0.2958 | 0.1703 | 0.0874 | 0.0465 | 0.0200 | 0.2459 | 0.0617 | 0.2318 | 0.5650 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0274 | 0.0357 | 0.0090 | 0.0006 | 0.0000 | 0.0426 | 0.0032 | 0.0405 | 0.2376 |
| LLaVA-Med | 7B | 0.0901 | 0.0713 | 0.0285 | 0.0008 | 0.0000 | 0.2023 | 0.0364 | 0.1925 | 0.4007 |
| HuatuoGPT-V | 7B | 0.2774 | 0.2459 | 0.1214 | 0.0449 | 0.0124 | 0.2996 | 0.0602 | 0.2845 | 0.5273 |
| GMAI-VL | 7B | 0.3034 | 0.3391 | 0.2094 | 0.1259 | 0.0733 | 0.4474 | 0.1593 | 0.4221 | 0.5863 |
| BiMediX2 | 8B | 0.1277 | 0.1577 | 0.0412 | 0.0030 | 0.0002 | 0.2032 | 0.0160 | 0.1943 | 0.3965 |
| MedVLM-R1 | 2B | 0.1584 | 0.1555 | 0.0497 | 0.0106 | 0.0023 | 0.2233 | 0.0226 | 0.2160 | 0.4467 |
| MedGemma-IT | 4B | 0.3030 | 0.3246 | 0.1824 | 0.1042 | 0.0600 | 0.3767 | 0.1099 | 0.3582 | 0.6069 |
| MedGemma-1.5-IT | 4B | 0.3065 | 0.3501 | 0.2054 | 0.1238 | 0.0752 | 0.4415 | 0.1583 | 0.4133 | 0.6428 |
| QoQ-Med-VL | 7B | 0.2386 | 0.1395 | 0.0637 | 0.0263 | 0.0082 | 0.2385 | 0.0440 | 0.2272 | 0.5446 |
| Lingshu | 7B | 0.2970 | 0.3277 | 0.2169 | 0.1440 | 0.1031 | 0.4287 | 0.1603 | 0.4070 | 0.5861 |
| Hulu-Med | 7B | 0.3313 | 0.3627 | <u>0.2408</u> | <u>0.1579</u> | <u>0.1039</u> | 0.4362 | 0.1646 | 0.4150 | 0.6101 |
| ClinFusion | 8B | 0.3196 | 0.3676 | **0.2435** | **0.1613** | **0.1158** | 0.4503 | 0.1731 | 0.4267 | 0.5951 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.2702 | 0.3146 | 0.1898 | 0.1181 | 0.0669 | 0.4234 | 0.1498 | 0.4088 | 0.6121 |
| HuatuoGPT-V | 34B | 0.2775 | 0.2139 | 0.0957 | 0.0437 | 0.0164 | 0.2957 | 0.0613 | 0.2844 | 0.5598 |
| MedGemma-IT | 27B | 0.2375 | 0.2603 | 0.1225 | 0.0589 | 0.0284 | 0.3213 | 0.0710 | 0.3035 | 0.5674 |
| QoQ-Med-VL | 32B | 0.1568 | 0.0837 | 0.0255 | 0.0040 | 0.0003 | 0.1378 | 0.0125 | 0.1339 | 0.4542 |
| Lingshu | 32B | 0.2942 | 0.3247 | 0.2125 | 0.1366 | 0.0846 | 0.4484 | <u>0.1790</u> | 0.4344 | 0.6403 |
| Hulu-Med | 14B | 0.2143 | 0.1942 | 0.1283 | 0.0825 | 0.0528 | 0.3407 | 0.1369 | 0.3257 | 0.5861 |
| Hulu-Med | 32B | 0.2185 | 0.2281 | 0.1399 | 0.0935 | 0.0645 | 0.3416 | 0.1239 | 0.3199 | 0.5747 |
| Hulu-Med | 30B-A3B | 0.2185 | 0.2485 | 0.1442 | 0.0921 | 0.0623 | 0.3423 | 0.1232 | 0.3156 | 0.5987 |
| Hulu-Med | 235B-A22B | 0.2602 | 0.2883 | 0.1755 | 0.1120 | 0.0735 | 0.3768 | 0.1356 | 0.3515 | 0.6026 |
| ClinFusion | 32B | 0.2802 | 0.3046 | 0.1687 | 0.0863 | 0.0430 | 0.3632 | 0.0979 | 0.3458 | 0.5455 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.2675 | 0.1770 | 0.0892 | 0.0376 | 0.0164 | 0.2619 | 0.0537 | 0.2505 | 0.5176 |
| HealthGPT-L | 14B | 0.2294 | 0.2206 | 0.0974 | 0.0293 | 0.0097 | 0.2633 | 0.0382 | 0.2520 | 0.5176 |
| HealthGPT-XL | 32B | 0.0637 | 0.0180 | 0.0020 | 0.0001 | 0.0000 | 0.1743 | 0.0162 | 0.1707 | 0.4706 |
| UniMedVL | 14B | 0.3327 | 0.3245 | 0.1937 | 0.1162 | 0.0619 | 0.3889 | 0.1319 | 0.3709 | 0.5800 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.2898 | 0.2029 | 0.0966 | 0.0461 | 0.0177 | 0.2916 | 0.0606 | 0.2788 | 0.5668 |
| GPT-5.4 | – | 0.3329 | 0.3187 | 0.1706 | 0.0912 | 0.0399 | 0.3445 | 0.0929 | 0.3231 | 0.5929 |
| GPT-6.2-Sol | – | 0.3235 | 0.3583 | 0.2257 | 0.1445 | 0.0912 | <u>0.4682</u> | **0.1793** | 0.4385 | <u>0.6621</u> |
| Gemini-2.5-Flash | – | 0.3262 | 0.2655 | 0.1406 | 0.0744 | 0.0353 | 0.3375 | 0.0928 | 0.3198 | 0.5497 |
| Claude-Sonnet-4 | – | 0.2761 | 0.2173 | 0.1016 | 0.0409 | 0.0143 | 0.2733 | 0.0494 | 0.2594 | 0.5404 |
| Claude-Opus-4.6 | – | 0.3333 | 0.2408 | 0.1383 | 0.0805 | 0.0442 | 0.3330 | 0.0953 | 0.3196 | 0.5716 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.2517 | 0.2835 | 0.1725 | 0.1026 | 0.0652 | 0.4421 | 0.1658 | 0.4205 | 0.5784 |

(p.50-52, Table 7)

**Table 8 非公開の医療理解ベンチ**（ラベルのない列は ACC。Lung-DP: 肺の診断と進行（Dx は肺画像診断、Prog は間隔進行）。EndoLoc: 内視鏡の解剖学的部位認識。Melanoma: 皮膚鏡による転移転帰予測。Fundus: カラー眼底写真での眼底疾患分類。NPC: MRI による鼻咽頭がんの患者レベル・スライドレベル病期分類。Ortho.: Ortho-Admission＝EHR ノートからの整形外科入院診断。Pneumonia: 胸部 X 線の肺炎検出・局所化。Surg-Attention: 腹腔鏡の術中注視領域局所化。Ear: 耳鏡による耳疾患分類。Intracr.: MRI の頭蓋内腫瘍分類。ACC@.3 は IoU>0.3 での正解率で、Pneumonia と Surg-Attention の局所化タスクに使う）:

| Model | Size | Melanoma | Fundus | NPC Patient | NPC Slice | Ortho. | Pneumonia ACC@.3 | Pneumonia mIoU | Surg-Attention ACC@.3 | Surg-Attention mIoU | Ear | Intracr. | Lung-DP Dx | Lung-DP Prog | EndoLoc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Medical LLMs** | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | |
| MMed-Llama-3 | 8B | – | – | – | – | 0.3625 | – | – | – | – | – | – | – | – | – |
| **— Models > 10B —** | | | | | | | | | | | | | | | |
| AntAngelMed | 103B | – | – | – | – | <u>0.6250</u> | – | – | – | – | – | – | – | – | – |
| Baichuan-M3 | 235B | – | – | – | – | 0.5125 | – | – | – | – | – | – | – | – | – |
| **General LLMs** | | | | | | | | | | | | | | | |
| SDAR-Chat | 8B | – | – | – | – | 0.4375 | – | – | – | – | – | – | – | – | – |
| SDAR-Chat | 30B-A3B | – | – | – | – | 0.4250 | – | – | – | – | – | – | – | – | – |
| DeepSeek-V3.2 | 671B-A37B | – | – | – | – | 0.4625 | – | – | – | – | – | – | – | – | – |
| **General MLLMs** | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.7088 | 0.2088 | 0.2787 | 0.3779 | 0.4625 | 0.0000 | 0.0070 | 0.1840 | 0.1514 | 0.1110 | 0.1714 | – | – | – |
| LLaVA-OneVision-1.5 | 8B | 0.4974 | 0.1502 | 0.4754 | 0.4082 | 0.4875 | 0.0000 | 0.0000 | 0.0270 | 0.0384 | 0.1775 | 0.1857 | – | – | – |
| MiniCPM-V 2.6 | 8B | 0.1443 | 0.1136 | 0.2787 | 0.4344 | 0.4750 | 0.0163 | 0.0116 | 0.3045 | 0.2156 | 0.1770 | 0.1857 | – | – | – |
| Intern-S1-mini | 8B | 0.2139 | 0.3187 | 0.2377 | 0.2328 | 0.5250 | 0.1902 | 0.1618 | 0.3665 | 0.2505 | 0.1325 | 0.0714 | – | – | – |
| InternVL3.5 | 8B | 0.7165 | 0.3663 | 0.3689 | 0.1221 | 0.5375 | 0.0761 | 0.1001 | 0.2900 | 0.2284 | 0.1420 | 0.2143 | – | – | – |
| Qwen3-VL-Instruct | 4B | 0.6804 | 0.3590 | 0.2787 | 0.2656 | 0.6000 | 0.2391 | 0.1617 | 0.1385 | 0.1782 | 0.0580 | 0.2714 | – | – | – |
| Qwen3-VL-Instruct | 8B | 0.5928 | 0.4249 | 0.2787 | 0.4762 | 0.6000 | 0.3913 | 0.2680 | 0.2120 | 0.2109 | 0.1165 | 0.2286 | – | – | – |
| Qwen3-VL-Thinking | 8B | 0.4459 | 0.3077 | 0.3770 | 0.3631 | 0.5125 | 0.3315 | 0.2203 | 0.2235 | 0.2231 | 0.1300 | 0.2143 | – | – | – |
| Qwen3.5 | 4B | 0.6804 | 0.5751 | 0.2541 | 0.4787 | 0.5500 | 0.5109 | 0.3005 | 0.3510 | 0.2654 | 0.1455 | 0.2714 | – | – | – |
| Qwen3.5 | 9B | 0.6727 | 0.6007 | 0.2459 | 0.4902 | 0.5125 | 0.6087 | 0.3765 | 0.2850 | 0.2428 | 0.1725 | 0.2571 | – | – | – |
| **— Models > 10B —** | | | | | | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.7165 | 0.2234 | 0.4754 | 0.1795 | 0.4750 | 0.1902 | 0.1469 | 0.2125 | 0.1634 | 0.0595 | 0.2571 | – | – | – |
| Llama 3.2-Vision | 90B | 0.7216 | 0.3773 | 0.2705 | 0.4869 | 0.5000 | 0.0435 | 0.0419 | 0.3360 | 0.2333 | 0.1595 | 0.3143 | – | – | – |
| Intern-S1 | 235B-A22B | 0.1031 | 0.5604 | 0.2213 | 0.3820 | 0.5375 | 0.3478 | 0.2298 | 0.4800 | 0.3006 | 0.1915 | 0.0571 | – | – | – |
| Intern-S1-Pro | 1T-A22B | 0.4124 | 0.5714 | 0.3197 | 0.5402 | 0.5625 | 0.1793 | 0.1535 | 0.5125 | 0.3209 | 0.1115 | 0.2429 | – | – | – |
| Intern-S2-Preview | 35B-A3B | 0.7294 | 0.6410 | 0.3115 | 0.5041 | 0.5500 | 0.5163 | 0.3908 | 0.2645 | 0.2125 | 0.1895 | 0.3429 | **0.9146** | 0.6481 | 0.1700 |
| InternVL3.5 | 14B | 0.7577 | 0.4799 | 0.3525 | 0.2885 | 0.5125 | 0.4565 | 0.2995 | 0.2905 | 0.2273 | 0.1040 | 0.3143 | – | – | – |
| InternVL3.5 | 38B | 0.5103 | 0.5678 | 0.3607 | 0.5328 | 0.5000 | 0.2065 | 0.1236 | 0.2535 | 0.2045 | 0.1185 | 0.2571 | – | – | – |
| InternVL3.5 | 20B-A4B | 0.7062 | 0.3956 | 0.4836 | 0.3566 | 0.4500 | 0.1141 | 0.0830 | 0.2070 | 0.1855 | 0.1505 | 0.1857 | – | – | – |
| InternVL3.5 | 30B-A3B | **0.7732** | 0.4835 | 0.3525 | 0.5205 | 0.5250 | 0.4022 | 0.2754 | 0.2060 | 0.1913 | 0.2120 | 0.2857 | – | – | – |
| Qwen3-VL-Instruct | 32B | 0.5979 | 0.4945 | 0.2787 | 0.5246 | 0.5625 | 0.5163 | 0.3607 | 0.2255 | 0.2191 | 0.1950 | 0.2571 | – | – | – |
| Qwen3-VL-Thinking | 32B | 0.7191 | 0.4139 | 0.2705 | 0.4828 | 0.4250 | 0.5380 | 0.3729 | 0.4145 | 0.2869 | 0.1985 | 0.2714 | – | – | – |
| Qwen3-VL-Instruct | 30B-A3B | 0.7371 | 0.3553 | 0.2787 | 0.5107 | 0.5750 | 0.3641 | 0.2406 | 0.2020 | 0.2044 | 0.2740 | 0.0000 | – | – | – |
| Qwen3-VL-Thinking | 30B-A3B | 0.7345 | 0.4029 | 0.2869 | 0.5049 | 0.5000 | 0.4022 | 0.2593 | 0.2650 | 0.2291 | 0.1905 | 0.3143 | – | – | – |
| Qwen3-VL-Instruct | 235B-A22B | 0.7371 | 0.6374 | 0.2787 | 0.4648 | 0.6000 | 0.4728 | 0.3559 | 0.2355 | 0.2154 | 0.1750 | 0.1857 | – | – | – |
| Qwen3-VL-Thinking | 235B-A22B | 0.7320 | 0.5018 | 0.2869 | 0.5172 | 0.4375 | 0.4946 | 0.3427 | 0.4405 | 0.2923 | 0.1630 | 0.3286 | – | – | – |
| Qwen3.5 | 35B-A3B | 0.7474 | 0.5971 | **0.5000** | 0.4934 | 0.5500 | 0.5652 | 0.4092 | 0.1925 | 0.1989 | 0.1445 | 0.3286 | – | – | – |
| Qwen3.8 | 27B | 0.7139 | 0.5788 | **0.5000** | 0.4197 | 0.6125 | 0.3750 | 0.2732 | 0.2690 | 0.2231 | 0.2605 | 0.2714 | – | – | – |
| Gemma-4-IT | 31B | 0.7294 | 0.5861 | 0.2787 | 0.4967 | 0.5375 | 0.4728 | 0.3273 | 0.2320 | 0.2162 | 0.1875 | 0.3143 | – | – | – |
| **General understanding–generation models** | | | | | | | | | | | | | | | |
| Janus-Pro | 7B | 0.1624 | 0.1172 | 0.2131 | 0.0000 | 0.4875 | 0.0598 | 0.0541 | 0.0075 | 0.0209 | 0.2045 | 0.0000 | – | – | – |
| BAGEL | 14B-A7B | 0.3505 | 0.1685 | 0.4262 | 0.3787 | 0.3625 | 0.2065 | 0.1471 | 0.2555 | 0.2346 | <u>0.3800</u> | 0.2571 | – | – | – |
| MMaDA-Base | 8B | 0.0619 | 0.1319 | 0.4836 | 0.1852 | 0.3125 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0710 | 0.1857 | – | – | – |
| Show-o2 | 7B | 0.6830 | 0.2491 | 0.4754 | 0.5041 | 0.3750 | 0.0000 | 0.0000 | 0.0045 | 0.0172 | 0.1910 | 0.1714 | – | – | – |
| Lumina-DiMOO | 8B | 0.0773 | 0.0842 | 0.0902 | 0.0000 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1920 | 0.2429 | – | – | – |
| InternVL-U | 4B | 0.7423 | 0.2344 | <u>0.4918</u> | 0.3410 | 0.3750 | 0.2500 | 0.1772 | 0.0500 | 0.0846 | 0.1460 | 0.1714 | – | – | – |
| SenseNova-U1-MoT | 8B | 0.4098 | 0.2491 | 0.2705 | 0.2713 | 0.5875 | 0.4511 | 0.3048 | 0.1835 | 0.1923 | 0.1020 | 0.1714 | – | – | – |
| Lance | 3B | 0.0026 | 0.1319 | <u>0.4918</u> | 0.2541 | 0.2000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0535 | 0.3000 | – | – | – |
| **Medical MLLMs** | | | | | | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0000 | 0.0476 | 0.2213 | 0.2844 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0295 | 0.0000 | – | – | – |
| LLaVA-Med | 7B | 0.6907 | 0.0256 | 0.0000 | 0.2451 | 0.1500 | 0.0000 | 0.0000 | 0.0000 | 0.1446 | 0.1420 | 0.1714 | – | – | – |
| HuatuoGPT-V | 7B | 0.7191 | 0.3333 | 0.4836 | 0.5016 | 0.4750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1750 | 0.3857 | – | – | – |
| GMAI-VL | 7B | 0.6289 | 0.3004 | 0.2869 | 0.3967 | 0.4375 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1015 | 0.2857 | – | – | – |
| BiMediX2 | 8B | 0.3995 | 0.1209 | 0.2377 | 0.5041 | 0.2375 | 0.0000 | 0.0037 | 0.0000 | 0.0000 | 0.0965 | 0.0000 | – | – | – |
| MedVLM-R1 | 2B | 0.0412 | 0.1282 | 0.2787 | 0.4730 | 0.4125 | 0.0000 | 0.0006 | 0.0885 | 0.0888 | 0.1355 | 0.1857 | – | – | – |
| MedGemma-IT | 4B | 0.6598 | 0.3443 | 0.3279 | 0.5139 | 0.3875 | 0.3098 | 0.2024 | 0.4360 | 0.2818 | 0.2310 | 0.2000 | – | – | – |
| MedGemma-1.5-IT | 4B | 0.4665 | 0.1941 | 0.1885 | 0.5000 | 0.4125 | 0.4620 | 0.3090 | 0.2110 | 0.2014 | 0.1960 | 0.1857 | – | – | – |
| QoQ-Med-VL | 7B | 0.7397 | 0.2491 | 0.2787 | 0.3467 | 0.4500 | 0.2826 | 0.2063 | 0.0900 | 0.0773 | 0.1440 | 0.2000 | – | – | – |
| Lingshu | 7B | 0.7139 | 0.2711 | <u>0.4918</u> | 0.4943 | 0.4625 | 0.2000 | 0.1801 | 0.2660 | 0.2068 | 0.2075 | 0.2286 | – | – | – |
| Hulu-Med | 7B | 0.5876 | 0.1832 | **0.5000** | 0.3566 | 0.5000 | 0.0163 | 0.0168 | 0.2830 | 0.2307 | 0.2170 | 0.2571 | – | – | – |
| ClinFusion | 8B | 0.4459 | 0.3553 | 0.2541 | 0.4566 | 0.4375 | 0.1739 | 0.1226 | 0.3835 | 0.2603 | 0.1940 | 0.2429 | – | – | – |
| **— Models > 10B —** | | | | | | | | | | | | | | | |
| MedDr | 40B | 0.4613 | 0.1319 | 0.2787 | 0.4443 | 0.6000 | 0.0652 | 0.0677 | 0.1340 | 0.1705 | 0.3555 | 0.1714 | – | – | – |
| HuatuoGPT-V | 34B | 0.3299 | 0.2857 | 0.2787 | 0.4443 | 0.4750 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1365 | 0.2714 | – | – | – |
| MedGemma-IT | 27B | 0.7320 | 0.3407 | 0.2787 | 0.5057 | 0.4500 | 0.4402 | 0.2696 | 0.4280 | 0.2871 | 0.3245 | 0.2857 | – | – | – |
| QoQ-Med-VL | 32B | 0.7500 | 0.2674 | 0.3197 | 0.4451 | 0.5000 | 0.0815 | 0.0892 | 0.2415 | 0.1917 | 0.2245 | 0.2000 | – | – | – |
| Lingshu | 32B | 0.6727 | 0.2784 | <u>0.4918</u> | 0.5033 | 0.5250 | 0.2228 | 0.1559 | 0.2540 | 0.2016 | 0.2190 | 0.2429 | 0.8049 | 0.7160 | 0.1867 |
| Hulu-Med | 14B | 0.6546 | 0.3956 | 0.4262 | 0.4074 | 0.4875 | 0.0054 | 0.0213 | 0.1475 | 0.1685 | 0.2150 | 0.2429 | – | – | – |
| Hulu-Med | 32B | 0.7345 | 0.5385 | 0.3443 | 0.4738 | 0.4625 | 0.0163 | 0.0235 | 0.2330 | 0.1836 | 0.2065 | 0.2429 | – | – | – |
| Hulu-Med | 30B-A3B | 0.7242 | 0.6960 | 0.2705 | 0.5082 | 0.5375 | 0.2337 | 0.1659 | 0.4290 | 0.2862 | 0.2710 | <u>0.4000</u> | 0.8024 | 0.8025 | <u>0.1900</u> |
| Hulu-Med | 235B-A22B | 0.6443 | <u>0.7436</u> | 0.2787 | 0.5197 | 0.5875 | 0.0435 | 0.0306 | 0.0520 | 0.0454 | 0.2795 | 0.3000 | <u>0.8878</u> | <u>0.8086</u> | **0.2467** |
| ClinFusion | 32B | 0.2990 | 0.4505 | 0.2787 | 0.5197 | 0.4625 | 0.3043 | 0.1969 | 0.2075 | 0.1994 | 0.2690 | 0.2429 | 0.8512 | 0.5679 | <u>0.1900</u> |
| **Medical understanding–generation models** | | | | | | | | | | | | | | | |
| HealthGPT-M | 3B | 0.5464 | 0.1172 | 0.4590 | 0.5049 | 0.4375 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1920 | 0.1714 | – | – | – |
| HealthGPT-L | 14B | 0.7216 | 0.2198 | 0.4016 | 0.3615 | 0.4625 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1925 | 0.1429 | – | – | – |
| HealthGPT-XL | 32B | 0.5619 | 0.2418 | **0.5000** | 0.5000 | 0.5375 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2105 | 0.1571 | – | – | – |
| UniMedVL | 14B | 0.7062 | 0.4139 | 0.4262 | 0.2459 | 0.3625 | 0.0326 | 0.0273 | 0.0165 | 0.0125 | 0.2100 | 0.3000 | – | – | – |
| **Proprietary MLLMs** | | | | | | | | | | | | | | | |
| GPT-4o | – | 0.3247 | 0.4286 | 0.4344 | 0.5057 | 0.5125 | 0.1196 | 0.0865 | 0.1570 | 0.1652 | 0.3230 | 0.2571 | – | – | – |
| GPT-5.4 | – | 0.5979 | 0.5714 | 0.2787 | 0.4459 | 0.6000 | 0.4185 | 0.2678 | <u>0.5890</u> | <u>0.3506</u> | 0.1825 | 0.3714 | – | – | – |
| GPT-6.2-Sol | – | 0.7526 | **0.7509** | 0.4344 | <u>0.5779</u> | 0.6125 | **0.6304** | **0.4419** | 0.4225 | 0.2834 | 0.2300 | **0.5000** | – | – | – |
| Gemini-2.5-Flash | – | 0.1933 | 0.4066 | 0.2869 | 0.2828 | 0.6000 | 0.3043 | 0.1911 | 0.4325 | 0.2868 | 0.2230 | 0.2571 | – | – | – |
| Claude-Sonnet-4 | – | 0.0129 | 0.1612 | 0.2787 | 0.3705 | 0.5125 | 0.1902 | 0.1475 | 0.4330 | 0.2829 | 0.1240 | 0.1857 | – | – | – |
| Claude-Opus-4.6 | – | 0.7191 | 0.5568 | 0.2787 | 0.1902 | **0.6500** | 0.5217 | 0.3386 | 0.5270 | 0.3185 | 0.1535 | 0.3429 | – | – | – |
| **Sage-Med-Preview (Ours)** | 35B-A3B | <u>0.7680</u> | 0.7070 | <u>0.4918</u> | **0.6270** | 0.6125 | <u>0.6141</u> | <u>0.4418</u> | **0.7885** | **0.4850** | **0.4140** | <u>0.4000</u> | 0.8537 | **0.8210** | 0.1733 |

(p.53-54, Table 8)

**Table 9 非公開の医療レポート生成ベンチ**（(a) Fundus: カラー眼底写真からのレポート、(b) Lung-Cancer: 肺 CT レポート、(c) Intraoral: 口腔内写真からのレポート、(d) PET/CT レポート。サブ表ごとの最良を太字・2 位を下線）:

| Model | Size | METEOR | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L | RaTE |
|---|---|---|---|---|---|---|---|---|---|---|
| **(a) Fundus: fundus reports** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.2221 | 0.3151 | 0.1620 | 0.1020 | 0.0659 | 0.3122 | 0.1100 | 0.2991 | 0.6792 |
| LLaVA-OneVision-1.5 | 8B | 0.2362 | 0.3379 | 0.1802 | 0.1123 | 0.0715 | 0.3360 | 0.1233 | 0.3221 | 0.6891 |
| MiniCPM-V 2.6 | 8B | 0.2336 | 0.3413 | 0.1749 | 0.1084 | 0.0693 | 0.3158 | 0.1082 | 0.3019 | 0.6767 |
| Intern-S1-mini | 8B | 0.2614 | 0.2280 | 0.1140 | 0.0594 | 0.0307 | 0.3283 | 0.0987 | 0.3126 | 0.6932 |
| InternVL3.5 | 8B | 0.2569 | 0.3666 | 0.1942 | 0.1201 | 0.0765 | 0.3671 | 0.1261 | 0.3467 | 0.6885 |
| Qwen3-VL-Instruct | 4B | 0.2892 | 0.3027 | 0.1586 | 0.0935 | 0.0577 | 0.3511 | 0.1103 | 0.3311 | 0.6865 |
| Qwen3-VL-Instruct | 8B | 0.3022 | 0.2979 | 0.1600 | 0.0949 | 0.0581 | 0.3632 | 0.1140 | 0.3433 | 0.6935 |
| Qwen3-VL-Thinking | 8B | 0.2386 | 0.1309 | 0.0669 | 0.0348 | 0.0181 | 0.3061 | 0.0848 | 0.2924 | 0.6870 |
| Qwen3.5 | 4B | 0.2705 | 0.1342 | 0.0746 | 0.0437 | 0.0255 | 0.2971 | 0.0846 | 0.2854 | 0.6932 |
| Qwen3.5 | 9B | 0.2760 | 0.1317 | 0.0738 | 0.0432 | 0.0252 | 0.2950 | 0.0824 | 0.2840 | 0.6941 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1665 | 0.2620 | 0.1057 | 0.0468 | 0.0245 | 0.2475 | 0.0522 | 0.2351 | 0.6749 |
| Llama 3.2-Vision | 90B | 0.1784 | 0.2818 | 0.1197 | 0.0548 | 0.0280 | 0.2687 | 0.0608 | 0.2519 | 0.6826 |
| Intern-S1 | 235B-A22B | 0.2619 | 0.3693 | 0.1883 | 0.1031 | 0.0587 | 0.3723 | 0.1289 | 0.3518 | 0.6935 |
| Intern-S1-Pro | 1T-A22B | 0.2403 | 0.3531 | 0.1836 | 0.1031 | 0.0600 | 0.3564 | 0.1286 | 0.3396 | 0.6697 |
| Intern-S2-Preview | 35B-A3B | 0.3165 | 0.3625 | 0.1983 | 0.1191 | 0.0731 | 0.3814 | 0.1288 | 0.3590 | 0.7008 |
| InternVL3.5 | 14B | 0.2574 | 0.3735 | 0.2004 | 0.1239 | 0.0787 | 0.3634 | 0.1277 | 0.3420 | 0.6923 |
| InternVL3.5 | 38B | 0.2605 | 0.3743 | 0.1974 | 0.1209 | 0.0767 | 0.3609 | 0.1236 | 0.3414 | 0.6944 |
| InternVL3.5 | 20B-A4B | 0.2491 | 0.3600 | 0.1920 | 0.1189 | 0.0759 | 0.3472 | 0.1213 | 0.3271 | 0.6828 |
| InternVL3.5 | 30B-A3B | 0.2491 | 0.3611 | 0.1893 | 0.1169 | 0.0743 | 0.3446 | 0.1207 | 0.3241 | 0.6911 |
| Qwen3-VL-Instruct | 32B | 0.3142 | 0.2838 | 0.1536 | 0.0912 | 0.0559 | 0.3697 | 0.1168 | 0.3478 | 0.7006 |
| Qwen3-VL-Thinking | 32B | 0.2754 | 0.1796 | 0.0956 | 0.0538 | 0.0308 | 0.3259 | 0.0971 | 0.3112 | 0.6978 |
| Qwen3-VL-Instruct | 30B-A3B | 0.2916 | 0.2935 | 0.1562 | 0.0933 | 0.0577 | 0.3562 | 0.1151 | 0.3356 | 0.6965 |
| Qwen3-VL-Thinking | 30B-A3B | 0.2582 | 0.1836 | 0.0949 | 0.0511 | 0.0277 | 0.3332 | 0.1009 | 0.3190 | 0.6931 |
| Qwen3-VL-Instruct | 235B-A22B | <u>0.3218</u> | 0.3439 | 0.1892 | 0.1137 | 0.0698 | 0.3895 | 0.1276 | 0.3659 | 0.7004 |
| Qwen3-VL-Thinking | 235B-A22B | 0.2674 | 0.2165 | 0.1121 | 0.0600 | 0.0320 | 0.3409 | 0.1024 | 0.3262 | 0.6936 |
| Qwen3.5 | 35B-A3B | 0.2691 | 0.3807 | 0.2037 | 0.1188 | 0.0696 | 0.3667 | 0.1209 | 0.3461 | 0.6838 |
| Qwen3.8 | 27B | 0.3012 | 0.3474 | 0.1885 | 0.1141 | 0.0705 | 0.3716 | 0.1271 | 0.3501 | 0.6909 |
| Gemma-4-IT | 31B | 0.2623 | 0.3586 | 0.1976 | 0.1220 | 0.0764 | 0.3510 | 0.1263 | 0.3311 | 0.6666 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.2073 | 0.2796 | 0.1461 | 0.0937 | 0.0612 | 0.3105 | 0.1143 | 0.2986 | 0.6788 |
| BAGEL | 14B-A7B | 0.2299 | 0.3342 | 0.1708 | 0.1059 | 0.0676 | 0.3110 | 0.1087 | 0.3000 | 0.6826 |
| MMaDA-Base | 8B | 0.0233 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1638 | 0.0708 | 0.1638 | 0.6745 |
| Show-o2 | 7B | 0.2216 | 0.3160 | 0.1649 | 0.1030 | 0.0661 | 0.3103 | 0.1133 | 0.3000 | 0.6754 |
| Lumina-DiMOO | 8B | 0.0017 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0095 | 0.0000 | 0.0095 | – |
| InternVL-U | 4B | 0.2575 | 0.3506 | 0.1787 | 0.1094 | 0.0691 | 0.3258 | 0.1090 | 0.3075 | 0.6836 |
| SenseNova-U1-MoT | 8B | 0.2388 | 0.2910 | 0.1388 | 0.0712 | 0.0330 | 0.3367 | 0.0959 | 0.3183 | 0.6774 |
| Lance | 3B | 0.0707 | 0.0794 | 0.0312 | 0.0084 | 0.0028 | 0.1378 | 0.0301 | 0.1347 | 0.5248 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0123 | 0.0003 | 0.0001 | 0.0000 | 0.0000 | 0.0360 | 0.0025 | 0.0348 | 0.3162 |
| LLaVA-Med | 7B | 0.0371 | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.1383 | 0.0270 | 0.1339 | 0.4472 |
| HuatuoGPT-V | 7B | 0.2206 | 0.3124 | 0.1662 | 0.1055 | 0.0681 | 0.3179 | 0.1194 | 0.3010 | 0.6851 |
| GMAI-VL | 7B | 0.2210 | 0.3167 | 0.1674 | 0.1056 | 0.0680 | 0.3193 | 0.1122 | 0.3021 | 0.6651 |
| BiMediX2 | 8B | 0.1778 | 0.2132 | 0.1156 | 0.0770 | 0.0516 | 0.2929 | 0.1137 | 0.2818 | 0.6744 |
| MedVLM-R1 | 2B | 0.2035 | 0.2838 | 0.1474 | 0.0947 | 0.0621 | 0.2898 | 0.0995 | 0.2767 | 0.6546 |
| MedGemma-IT | 4B | 0.2204 | 0.3120 | 0.1660 | 0.1035 | 0.0652 | 0.3233 | 0.1185 | 0.3070 | 0.6823 |
| MedGemma-1.5-IT | 4B | 0.1983 | 0.2468 | 0.1332 | 0.0855 | 0.0557 | 0.3168 | 0.1215 | 0.3018 | 0.6921 |
| QoQ-Med-VL | 7B | 0.2370 | 0.1972 | 0.0997 | 0.0596 | 0.0370 | 0.2911 | 0.0920 | 0.2772 | 0.6658 |
| Lingshu | 7B | 0.2242 | 0.3099 | 0.1709 | 0.1085 | 0.0698 | 0.3229 | 0.0971 | 0.3043 | 0.6427 |
| Hulu-Med | 7B | 0.2363 | 0.3380 | 0.1798 | 0.1141 | 0.0728 | 0.3496 | 0.1276 | 0.3358 | 0.7003 |
| ClinFusion | 8B | 0.2272 | 0.2975 | 0.1689 | 0.1068 | 0.0692 | 0.3560 | 0.1355 | 0.3388 | 0.6953 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.1948 | 0.2574 | 0.1327 | 0.0863 | 0.0571 | 0.2807 | 0.0908 | 0.2724 | 0.6628 |
| HuatuoGPT-V | 34B | 0.2154 | 0.2840 | 0.1533 | 0.0976 | 0.0635 | 0.3324 | 0.1243 | 0.3125 | 0.6922 |
| MedGemma-IT | 27B | 0.2716 | 0.3389 | 0.1797 | 0.1070 | 0.0646 | 0.3491 | 0.1175 | 0.3326 | 0.6911 |
| QoQ-Med-VL | 32B | 0.2154 | 0.2645 | 0.1345 | 0.0837 | 0.0538 | 0.2897 | 0.0912 | 0.2769 | 0.6551 |
| Lingshu | 32B | 0.1888 | 0.2715 | 0.1384 | 0.0810 | 0.0494 | 0.3346 | 0.1176 | 0.3176 | 0.6752 |
| Hulu-Med | 14B | 0.2049 | 0.2581 | 0.1454 | 0.0943 | 0.0614 | 0.3233 | 0.1319 | 0.3083 | 0.6812 |
| Hulu-Med | 32B | 0.2173 | 0.2839 | 0.1590 | 0.1027 | 0.0665 | 0.3374 | 0.1327 | 0.3237 | 0.6944 |
| Hulu-Med | 30B-A3B | 0.2128 | 0.2751 | 0.1524 | 0.0975 | 0.0627 | 0.3332 | 0.1269 | 0.3187 | 0.6858 |
| Hulu-Med | 235B-A22B | 0.2408 | 0.3329 | 0.1826 | 0.1156 | 0.0740 | 0.3542 | 0.1319 | 0.3383 | 0.6993 |
| ClinFusion | 32B | 0.2308 | 0.3154 | 0.1715 | 0.1077 | 0.0692 | 0.3540 | 0.1319 | 0.3361 | 0.6939 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.1670 | 0.2631 | 0.1096 | 0.0530 | 0.0271 | 0.2817 | 0.0586 | 0.2657 | 0.6432 |
| HealthGPT-L | 14B | 0.2307 | 0.3396 | 0.1730 | 0.1091 | 0.0705 | 0.3304 | 0.1151 | 0.3123 | 0.6889 |
| HealthGPT-XL | 32B | 0.1682 | 0.2450 | 0.1222 | 0.0707 | 0.0426 | 0.2967 | 0.0897 | 0.2822 | 0.6298 |
| UniMedVL | 14B | 0.1552 | 0.2095 | 0.1073 | 0.0624 | 0.0376 | 0.2815 | 0.0926 | 0.2688 | 0.6279 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.2401 | 0.3448 | 0.1828 | 0.1145 | 0.0739 | 0.3456 | 0.1231 | 0.3278 | 0.6981 |
| GPT-5.4 | – | **0.3267** | **0.4248** | **0.2485** | **0.1564** | **0.0988** | **0.4216** | <u>0.1518</u> | **0.3995** | **0.7097** |
| GPT-6.2-Sol | – | 0.2838 | <u>0.3948</u> | <u>0.2313</u> | <u>0.1455</u> | <u>0.0921</u> | <u>0.4114</u> | **0.1524** | <u>0.3891</u> | <u>0.7031</u> |
| Gemini-2.5-Flash | – | 0.2983 | 0.2876 | 0.1564 | 0.0934 | 0.0570 | 0.3442 | 0.1116 | 0.3271 | 0.6718 |
| Claude-Sonnet-4 | – | 0.2753 | 0.3798 | 0.2064 | 0.1254 | 0.0780 | 0.3728 | 0.1235 | 0.3516 | 0.6862 |
| Claude-Opus-4.6 | – | 0.3092 | 0.2981 | 0.1648 | 0.0976 | 0.0586 | 0.3673 | 0.1196 | 0.3481 | 0.6813 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.2244 | 0.2879 | 0.1625 | 0.1045 | 0.0678 | 0.3514 | 0.1379 | 0.3342 | 0.6889 |
| **(b) Lung-Cancer: CT reports** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.2380 | 0.2187 | 0.1103 | 0.0565 | 0.0316 | 0.3380 | 0.0834 | 0.2470 | 0.6038 |
| LLaVA-OneVision-1.5 | 8B | 0.1893 | 0.2299 | 0.1267 | 0.0688 | 0.0389 | 0.3733 | 0.1079 | 0.2300 | 0.6649 |
| MiniCPM-V 2.6 | 8B | 0.2362 | 0.1697 | 0.0884 | 0.0490 | 0.0295 | 0.3449 | 0.0879 | 0.2373 | 0.5346 |
| Intern-S1-mini | 8B | 0.3038 | 0.1988 | 0.1124 | 0.0650 | 0.0385 | 0.3835 | 0.1061 | 0.2847 | 0.6610 |
| InternVL3.5 | 8B | 0.2398 | 0.2392 | 0.1303 | 0.0738 | 0.0449 | 0.3741 | 0.1031 | 0.2618 | 0.6123 |
| Qwen3-VL-Instruct | 4B | 0.2873 | 0.1911 | 0.1100 | 0.0641 | 0.0382 | 0.3872 | 0.1158 | 0.2725 | 0.6267 |
| Qwen3-VL-Instruct | 8B | 0.2976 | 0.1806 | 0.1053 | 0.0629 | 0.0393 | 0.3830 | 0.1108 | 0.2706 | 0.6709 |
| Qwen3-VL-Thinking | 8B | 0.2254 | 0.0668 | 0.0419 | 0.0255 | 0.0156 | 0.1731 | 0.0407 | 0.1398 | 0.3450 |
| Qwen3.5 | 4B | 0.0439 | 0.0134 | 0.0082 | 0.0048 | 0.0029 | 0.0604 | 0.0144 | 0.0480 | 0.1282 |
| Qwen3.5 | 9B | 0.1969 | 0.0684 | 0.0422 | 0.0256 | 0.0159 | 0.2609 | 0.0673 | 0.2050 | 0.4780 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1070 | 0.1036 | 0.0486 | 0.0243 | 0.0138 | 0.1594 | 0.0357 | 0.1062 | 0.3444 |
| Llama 3.2-Vision | 90B | 0.0023 | 0.0022 | 0.0004 | 0.0002 | 0.0001 | 0.0076 | 0.0004 | 0.0064 | 0.3081 |
| Intern-S1 | 235B-A22B | 0.0222 | 0.0230 | 0.0065 | 0.0027 | 0.0013 | 0.0353 | 0.0055 | 0.0297 | 0.2759 |
| Intern-S1-Pro | 1T-A22B | 0.1616 | 0.1691 | 0.0827 | 0.0351 | 0.0186 | 0.2691 | 0.0585 | 0.1742 | 0.5631 |
| Intern-S2-Preview | 35B-A3B | 0.1729 | 0.1735 | 0.1044 | 0.0636 | 0.0394 | 0.3099 | 0.1097 | 0.2261 | 0.6850 |
| InternVL3.5 | 14B | 0.1198 | 0.0939 | 0.0485 | 0.0234 | 0.0109 | 0.2939 | 0.0703 | 0.2024 | 0.5498 |
| InternVL3.5 | 38B | 0.2833 | 0.2282 | 0.1278 | 0.0714 | 0.0414 | 0.3944 | 0.1139 | 0.2979 | 0.6689 |
| InternVL3.5 | 20B-A4B | 0.2474 | 0.2061 | 0.1126 | 0.0602 | 0.0340 | 0.3594 | 0.0986 | 0.2666 | 0.6039 |
| InternVL3.5 | 30B-A3B | 0.0610 | 0.0192 | 0.0108 | 0.0063 | 0.0035 | 0.2100 | 0.0429 | 0.1457 | 0.6779 |
| Qwen3-VL-Instruct | 32B | <u>0.3205</u> | 0.1574 | 0.0960 | 0.0587 | 0.0367 | 0.3788 | 0.1110 | 0.2805 | 0.6425 |
| Qwen3-VL-Thinking | 32B | 0.2644 | 0.0907 | 0.0570 | 0.0356 | 0.0224 | 0.2162 | 0.0543 | 0.1680 | 0.3970 |
| Qwen3-VL-Instruct | 30B-A3B | 0.3041 | 0.2759 | 0.1649 | <u>0.1005</u> | 0.0635 | 0.4107 | 0.1356 | 0.2692 | 0.6513 |
| Qwen3-VL-Thinking | 30B-A3B | 0.2388 | 0.0825 | 0.0491 | 0.0297 | 0.0182 | 0.2025 | 0.0477 | 0.1554 | 0.3720 |
| Qwen3-VL-Instruct | 235B-A22B | 0.3087 | 0.1853 | 0.1081 | 0.0636 | 0.0391 | 0.3900 | 0.1126 | 0.2755 | 0.6436 |
| Qwen3-VL-Thinking | 235B-A22B | 0.0730 | 0.0255 | 0.0166 | 0.0107 | 0.0070 | 0.0892 | 0.0241 | 0.0696 | 0.1843 |
| Qwen3.5 | 35B-A3B | 0.3097 | 0.2161 | 0.1268 | 0.0753 | 0.0464 | 0.3895 | 0.1172 | 0.2824 | 0.6411 |
| Qwen3.8 | 27B | 0.3201 | 0.2480 | 0.1472 | 0.0907 | 0.0581 | 0.4140 | 0.1291 | 0.3031 | 0.6574 |
| Gemma-4-IT | 31B | 0.3077 | 0.1976 | 0.1122 | 0.0640 | 0.0381 | 0.3769 | 0.1024 | 0.2570 | 0.6478 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.0002 | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0028 | 0.0000 | 0.0028 | 0.4968 |
| BAGEL | 14B-A7B | 0.2283 | 0.2381 | 0.1296 | 0.0753 | 0.0462 | 0.3552 | 0.1103 | 0.2760 | 0.4998 |
| MMaDA-Base | 8B | 0.0005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0035 | 0.0000 | 0.0035 | 0.4000 |
| Show-o2 | 7B | 0.0120 | 0.0077 | 0.0027 | 0.0011 | 0.0006 | 0.0269 | 0.0065 | 0.0203 | 0.2392 |
| Lumina-DiMOO | 8B | 0.0003 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0023 | 0.0000 | 0.0023 | 0.5000 |
| InternVL-U | 4B | 0.1566 | 0.1107 | 0.0548 | 0.0279 | 0.0151 | 0.0995 | 0.0251 | 0.0600 | 0.1950 |
| SenseNova-U1-MoT | 8B | 0.0165 | 0.0138 | 0.0078 | 0.0045 | 0.0026 | 0.0216 | 0.0060 | 0.0165 | 0.0397 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 | 0.0000 | 0.0002 | 0.1722 |
| LLaVA-Med | 7B | 0.0002 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 0.0000 | 0.0014 | 0.0809 |
| HuatuoGPT-V | 7B | 0.2078 | 0.2744 | 0.1400 | 0.0751 | 0.0428 | 0.3411 | 0.0860 | 0.2200 | 0.6813 |
| GMAI-VL | 7B | 0.1724 | 0.2115 | 0.1119 | 0.0609 | 0.0344 | 0.3326 | 0.0899 | 0.2099 | 0.6944 |
| BiMediX2 | 8B | 0.0010 | 0.0002 | 0.0000 | 0.0000 | 0.0000 | 0.0056 | 0.0001 | 0.0055 | 0.2606 |
| MedVLM-R1 | 2B | 0.1741 | 0.1889 | 0.0828 | 0.0392 | 0.0212 | 0.2906 | 0.0558 | 0.2023 | 0.6151 |
| MedGemma-IT | 4B | 0.2049 | 0.1511 | 0.0724 | 0.0355 | 0.0199 | 0.2493 | 0.0536 | 0.1398 | 0.5234 |
| MedGemma-1.5-IT | 4B | 0.0263 | 0.0170 | 0.0078 | 0.0034 | 0.0018 | 0.0492 | 0.0085 | 0.0331 | 0.2521 |
| QoQ-Med-VL | 7B | 0.2165 | 0.1549 | 0.0810 | 0.0423 | 0.0223 | 0.3098 | 0.0740 | 0.2148 | 0.5956 |
| Lingshu | 7B | 0.2079 | 0.2602 | 0.1331 | 0.0659 | 0.0300 | 0.3460 | 0.0873 | 0.2490 | <u>0.7064</u> |
| Hulu-Med | 7B | 0.2153 | 0.2831 | 0.1527 | 0.0828 | 0.0468 | 0.3702 | 0.1048 | 0.2664 | 0.6919 |
| ClinFusion | 8B | 0.2077 | 0.2077 | 0.1298 | 0.0818 | 0.0519 | 0.4114 | <u>0.1482</u> | 0.2848 | 0.5411 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.1264 | 0.1049 | 0.0501 | 0.0258 | 0.0141 | 0.2309 | 0.0598 | 0.1630 | 0.4789 |
| HuatuoGPT-V | 34B | 0.2506 | <u>0.2984</u> | 0.1541 | 0.0802 | 0.0426 | 0.3635 | 0.0971 | 0.2531 | 0.5845 |
| MedGemma-IT | 27B | 0.2903 | 0.1732 | 0.0985 | 0.0560 | 0.0339 | 0.3562 | 0.0975 | 0.2302 | 0.6589 |
| QoQ-Med-VL | 32B | 0.2339 | 0.1409 | 0.0720 | 0.0356 | 0.0192 | 0.3352 | 0.0706 | 0.2303 | 0.6907 |
| Lingshu | 32B | 0.2196 | 0.2527 | 0.1409 | 0.0744 | 0.0370 | 0.3472 | 0.1023 | 0.2215 | 0.6620 |
| Hulu-Med | 14B | 0.2165 | 0.2590 | 0.1403 | 0.0789 | 0.0442 | 0.3598 | 0.1043 | 0.2510 | 0.6357 |
| Hulu-Med | 32B | 0.0006 | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0029 | 0.0000 | 0.0028 | 0.2499 |
| Hulu-Med | 30B-A3B | 0.0966 | 0.0996 | 0.0602 | 0.0366 | 0.0206 | 0.1871 | 0.0664 | 0.1298 | 0.3164 |
| Hulu-Med | 235B-A22B | 0.1756 | 0.1844 | 0.1095 | 0.0620 | 0.0343 | 0.3573 | 0.1147 | 0.2317 | 0.6613 |
| ClinFusion | 32B | 0.2719 | 0.2536 | 0.1564 | 0.0982 | <u>0.0636</u> | 0.4256 | **0.1552** | **0.3374** | 0.6127 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.1625 | 0.2051 | 0.0885 | 0.0252 | 0.0095 | 0.2664 | 0.0500 | 0.1717 | 0.6506 |
| HealthGPT-L | 14B | 0.1481 | 0.1738 | 0.0882 | 0.0483 | 0.0281 | 0.3067 | 0.0746 | 0.1925 | 0.6893 |
| HealthGPT-XL | 32B | 0.1975 | 0.2611 | 0.1431 | 0.0831 | 0.0520 | 0.3495 | 0.0979 | 0.2350 | **0.7131** |
| UniMedVL | 14B | 0.0070 | 0.0081 | 0.0000 | 0.0000 | 0.0000 | 0.0145 | 0.0000 | 0.0144 | 0.2456 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.2967 | 0.2127 | 0.1184 | 0.0671 | 0.0397 | 0.4108 | 0.1136 | 0.3013 | 0.6480 |
| GPT-5.4 | – | **0.3245** | 0.2821 | <u>0.1655</u> | 0.0983 | 0.0602 | <u>0.4312</u> | 0.1347 | <u>0.3159</u> | 0.6432 |
| GPT-6.2-Sol | – | 0.3081 | **0.3402** | **0.2055** | **0.1255** | **0.0763** | **0.4388** | 0.1442 | 0.2819 | 0.5880 |
| Gemini-2.5-Flash | – | 0.3203 | 0.2355 | 0.1380 | 0.0807 | 0.0491 | 0.4156 | 0.1254 | 0.2854 | 0.6717 |
| Claude-Sonnet-4 | – | 0.2822 | 0.2553 | 0.1445 | 0.0800 | 0.0470 | 0.4044 | 0.1163 | 0.3045 | 0.5668 |
| Claude-Opus-4.6 | – | 0.3089 | 0.2354 | 0.1345 | 0.0756 | 0.0416 | 0.4108 | 0.1166 | 0.2982 | 0.5856 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.0938 | 0.0680 | 0.0452 | 0.0305 | 0.0204 | 0.3490 | 0.1381 | 0.2373 | 0.6652 |
| **(c) Intraoral: intraoral photograph reports** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.2148 | <u>0.2877</u> | 0.1242 | 0.0167 | 0.0054 | 0.2733 | 0.0525 | 0.2317 | 0.5121 |
| LLaVA-OneVision-1.5 | 8B | 0.1548 | 0.2274 | 0.0877 | 0.0061 | 0.0013 | 0.2296 | 0.0352 | 0.2009 | 0.4815 |
| MiniCPM-V 2.6 | 8B | 0.1831 | 0.0871 | 0.0383 | 0.0069 | 0.0005 | 0.2228 | 0.0365 | 0.2044 | 0.4973 |
| Intern-S1-mini | 8B | 0.1482 | 0.0784 | 0.0208 | 0.0011 | 0.0000 | 0.1277 | 0.0133 | 0.1237 | 0.4620 |
| InternVL3.5 | 8B | 0.1557 | 0.1362 | 0.0293 | 0.0003 | 0.0002 | 0.1579 | 0.0125 | 0.1357 | 0.4706 |
| Qwen3-VL-Instruct | 4B | 0.2144 | 0.0958 | 0.0463 | 0.0145 | 0.0038 | 0.2007 | 0.0415 | 0.1858 | 0.5167 |
| Qwen3-VL-Instruct | 8B | 0.2058 | 0.0897 | 0.0462 | 0.0110 | 0.0020 | 0.1766 | 0.0380 | 0.1682 | 0.5121 |
| Qwen3-VL-Thinking | 8B | 0.0838 | 0.0191 | 0.0087 | 0.0027 | 0.0003 | 0.0861 | 0.0099 | 0.0827 | 0.5105 |
| Qwen3.5 | 4B | 0.0862 | 0.0200 | 0.0112 | 0.0058 | 0.0013 | 0.1359 | 0.0232 | 0.1315 | 0.5539 |
| Qwen3.5 | 9B | 0.0792 | 0.0174 | 0.0100 | 0.0052 | 0.0010 | 0.1379 | 0.0252 | 0.1329 | 0.5642 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.1655 | 0.0941 | 0.0359 | 0.0018 | 0.0000 | 0.2138 | 0.0287 | 0.1976 | 0.4916 |
| Llama 3.2-Vision | 90B | 0.0562 | 0.0349 | 0.0146 | 0.0037 | 0.0000 | 0.0897 | 0.0128 | 0.0822 | 0.4156 |
| Intern-S1 | 235B-A22B | 0.1583 | 0.0915 | 0.0295 | 0.0016 | 0.0000 | 0.1416 | 0.0172 | 0.1344 | 0.4714 |
| Intern-S1-Pro | 1T-A22B | 0.1818 | 0.1387 | 0.0442 | 0.0046 | 0.0018 | 0.1876 | 0.0225 | 0.1610 | 0.4781 |
| Intern-S2-Preview | 35B-A3B | 0.1024 | 0.1379 | 0.0613 | 0.0175 | 0.0078 | 0.2164 | 0.0447 | 0.1809 | 0.5263 |
| InternVL3.5 | 14B | 0.2122 | 0.1430 | 0.0641 | 0.0098 | 0.0049 | 0.2289 | 0.0509 | 0.2044 | 0.5022 |
| InternVL3.5 | 38B | 0.2128 | 0.1809 | 0.0966 | 0.0445 | 0.0174 | 0.2991 | 0.0850 | 0.2824 | 0.5417 |
| InternVL3.5 | 20B-A4B | 0.2214 | 0.1765 | 0.0815 | 0.0268 | 0.0049 | 0.2745 | 0.0616 | 0.2548 | 0.5065 |
| InternVL3.5 | 30B-A3B | 0.2262 | 0.1838 | 0.0763 | 0.0111 | 0.0068 | 0.2424 | 0.0476 | 0.2165 | 0.4955 |
| Qwen3-VL-Instruct | 32B | 0.1698 | 0.0574 | 0.0282 | 0.0091 | 0.0011 | 0.1278 | 0.0240 | 0.1196 | 0.5204 |
| Qwen3-VL-Thinking | 32B | 0.1153 | 0.0299 | 0.0145 | 0.0067 | 0.0011 | 0.1071 | 0.0160 | 0.1027 | 0.5347 |
| Qwen3-VL-Instruct | 30B-A3B | 0.2038 | 0.0849 | 0.0454 | 0.0195 | 0.0041 | 0.1767 | 0.0465 | 0.1640 | 0.5272 |
| Qwen3-VL-Thinking | 30B-A3B | 0.1042 | 0.0258 | 0.0121 | 0.0055 | 0.0009 | 0.1044 | 0.0141 | 0.1016 | 0.5388 |
| Qwen3-VL-Instruct | 235B-A22B | 0.1792 | 0.0612 | 0.0300 | 0.0063 | 0.0016 | 0.1618 | 0.0273 | 0.1525 | 0.5435 |
| Qwen3-VL-Thinking | 235B-A22B | 0.1142 | 0.0306 | 0.0131 | 0.0042 | 0.0005 | 0.1037 | 0.0116 | 0.0983 | 0.5342 |
| Qwen3.5 | 35B-A3B | 0.2632 | 0.1461 | 0.0763 | 0.0265 | 0.0111 | 0.2437 | 0.0662 | 0.2198 | 0.5332 |
| Qwen3.8 | 27B | 0.2046 | 0.0727 | 0.0382 | 0.0142 | 0.0032 | 0.1615 | 0.0357 | 0.1505 | 0.5302 |
| Gemma-4-IT | 31B | 0.2083 | 0.1146 | 0.0436 | 0.0065 | 0.0020 | 0.1864 | 0.0287 | 0.1654 | 0.5041 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.1724 | 0.1236 | 0.0375 | 0.0032 | 0.0009 | 0.1940 | 0.0219 | 0.1716 | 0.4946 |
| BAGEL | 14B-A7B | 0.1295 | 0.1123 | 0.0404 | 0.0000 | 0.0000 | 0.2446 | 0.0409 | 0.2003 | 0.4453 |
| MMaDA-Base | 8B | 0.1029 | 0.0258 | 0.0066 | 0.0000 | 0.0000 | 0.2167 | 0.0245 | 0.1765 | 0.4596 |
| Show-o2 | 7B | 0.1736 | 0.2480 | 0.0751 | 0.0027 | 0.0000 | 0.2205 | 0.0129 | 0.1893 | 0.4734 |
| Lumina-DiMOO | 8B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| InternVL-U | 4B | 0.1444 | 0.1191 | 0.0507 | 0.0065 | 0.0035 | 0.2038 | 0.0418 | 0.1685 | 0.4790 |
| SenseNova-U1-MoT | 8B | 0.1905 | 0.0840 | 0.0404 | 0.0145 | 0.0027 | 0.1722 | 0.0336 | 0.1572 | 0.4980 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0117 | 0.0019 | 0.0002 | 0.0001 | 0.0000 | 0.0346 | 0.0041 | 0.0336 | 0.2469 |
| LLaVA-Med | 7B | 0.0710 | 0.0674 | 0.0233 | 0.0025 | 0.0000 | 0.1423 | 0.0185 | 0.1346 | 0.4070 |
| HuatuoGPT-V | 7B | 0.2624 | 0.2248 | 0.1123 | 0.0258 | 0.0060 | 0.2852 | 0.0728 | 0.2623 | 0.5678 |
| GMAI-VL | 7B | 0.1606 | 0.1360 | 0.0703 | 0.0265 | 0.0098 | 0.3005 | 0.0777 | **0.2869** | 0.5312 |
| BiMediX2 | 8B | 0.2262 | 0.2284 | 0.0952 | 0.0122 | 0.0068 | 0.3160 | 0.0557 | 0.2745 | 0.5211 |
| MedVLM-R1 | 2B | 0.1662 | 0.2147 | 0.0805 | 0.0217 | 0.0000 | 0.2496 | 0.0360 | 0.2251 | 0.4881 |
| MedGemma-IT | 4B | 0.1702 | 0.1118 | 0.0393 | 0.0100 | 0.0015 | 0.1668 | 0.0194 | 0.1466 | 0.4724 |
| MedGemma-1.5-IT | 4B | 0.1772 | 0.0961 | 0.0388 | 0.0062 | 0.0017 | 0.1546 | 0.0215 | 0.1437 | 0.4989 |
| QoQ-Med-VL | 7B | 0.1568 | 0.0620 | 0.0262 | 0.0027 | 0.0015 | 0.1512 | 0.0199 | 0.1410 | 0.4781 |
| Lingshu | 7B | 0.2502 | 0.1963 | 0.0992 | 0.0366 | 0.0088 | 0.2632 | 0.0626 | 0.2451 | 0.5514 |
| Hulu-Med | 7B | **0.2868** | 0.1829 | 0.1003 | 0.0340 | 0.0167 | 0.2948 | <u>0.0861</u> | 0.2704 | <u>0.5721</u> |
| ClinFusion | 8B | 0.2422 | 0.2077 | 0.1048 | 0.0362 | 0.0083 | 0.2845 | 0.0732 | 0.2603 | 0.5455 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.0942 | 0.0328 | 0.0123 | 0.0004 | 0.0000 | 0.2228 | 0.0331 | 0.1899 | 0.4823 |
| HuatuoGPT-V | 34B | <u>0.2715</u> | 0.2072 | 0.1200 | **0.0614** | **0.0256** | 0.2847 | **0.0892** | 0.2649 | **0.5727** |
| MedGemma-IT | 27B | 0.1988 | 0.1001 | 0.0459 | 0.0131 | 0.0015 | 0.1764 | 0.0332 | 0.1604 | 0.5245 |
| QoQ-Med-VL | 32B | 0.1171 | 0.0427 | 0.0124 | 0.0009 | 0.0005 | 0.1663 | 0.0156 | 0.1547 | 0.4707 |
| Lingshu | 32B | 0.2502 | 0.1928 | 0.0944 | 0.0238 | 0.0058 | 0.2486 | 0.0598 | 0.2268 | 0.5482 |
| Hulu-Med | 14B | 0.2484 | 0.2177 | 0.0989 | 0.0221 | 0.0086 | 0.2698 | 0.0574 | 0.2446 | 0.5515 |
| Hulu-Med | 32B | 0.2629 | 0.1960 | 0.0956 | 0.0292 | 0.0140 | 0.2798 | 0.0678 | 0.2555 | 0.5376 |
| Hulu-Med | 30B-A3B | 0.2075 | 0.1464 | 0.0630 | 0.0150 | 0.0060 | 0.2645 | 0.0514 | 0.2375 | 0.5417 |
| Hulu-Med | 235B-A22B | 0.2523 | 0.2297 | 0.1098 | 0.0343 | 0.0127 | 0.2749 | 0.0623 | 0.2549 | 0.5259 |
| ClinFusion | 32B | 0.2544 | 0.2511 | 0.1224 | 0.0394 | 0.0155 | 0.3045 | 0.0722 | 0.2695 | 0.5447 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.2046 | 0.2726 | 0.0967 | 0.0076 | 0.0019 | 0.2585 | 0.0325 | 0.2156 | 0.5160 |
| HealthGPT-L | 14B | 0.2288 | 0.2761 | 0.1130 | 0.0235 | 0.0098 | **0.3339** | 0.0504 | 0.2854 | 0.5360 |
| HealthGPT-XL | 32B | 0.2393 | **0.3080** | **0.1469** | 0.0374 | <u>0.0241</u> | 0.2929 | 0.0728 | 0.2713 | 0.5195 |
| UniMedVL | 14B | 0.1410 | 0.1469 | 0.0549 | 0.0168 | 0.0057 | 0.2417 | 0.0373 | 0.2069 | 0.5053 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.2114 | 0.1058 | 0.0429 | 0.0062 | 0.0025 | 0.2103 | 0.0324 | 0.1912 | 0.5203 |
| GPT-5.4 | – | 0.1888 | 0.1387 | 0.0397 | 0.0059 | 0.0007 | 0.1831 | 0.0195 | 0.1467 | 0.5336 |
| GPT-6.2-Sol | – | 0.2567 | 0.2547 | <u>0.1261</u> | <u>0.0531</u> | 0.0175 | 0.2849 | 0.0697 | 0.2520 | 0.5310 |
| Gemini-2.5-Flash | – | 0.2214 | 0.0878 | 0.0378 | 0.0089 | 0.0037 | 0.1773 | 0.0300 | 0.1686 | 0.5192 |
| Claude-Sonnet-4 | – | 0.1926 | 0.1143 | 0.0463 | 0.0059 | 0.0006 | 0.1761 | 0.0323 | 0.1394 | 0.5405 |
| Claude-Opus-4.6 | – | 0.2211 | 0.1107 | 0.0502 | 0.0099 | 0.0009 | 0.2009 | 0.0382 | 0.1606 | 0.5130 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.2264 | 0.1786 | 0.0947 | 0.0383 | 0.0161 | <u>0.3221</u> | 0.0825 | <u>0.2859</u> | 0.5415 |
| **(d) PET/CT: PET/CT reports** | | | | | | | | | | |
| **General MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| LLaVA-OneVision | 7B | 0.1506 | 0.2331 | 0.1145 | 0.0623 | 0.0355 | 0.3121 | 0.0526 | 0.2534 | 0.6252 |
| LLaVA-OneVision-1.5 | 8B | 0.0659 | 0.0522 | 0.0209 | 0.0079 | 0.0005 | 0.2326 | 0.0329 | 0.1605 | 0.6099 |
| MiniCPM-V 2.6 | 8B | 0.1385 | 0.1959 | 0.0702 | 0.0245 | 0.0049 | 0.2771 | 0.0284 | 0.2240 | 0.5496 |
| Intern-S1-mini | 8B | 0.0121 | 0.0197 | 0.0093 | 0.0000 | 0.0000 | 0.0215 | 0.0000 | 0.0215 | 0.2512 |
| InternVL3.5 | 8B | 0.1501 | 0.2324 | 0.1055 | 0.0531 | 0.0241 | 0.3419 | 0.0657 | 0.2745 | 0.6396 |
| Qwen3-VL-Instruct | 4B | 0.2076 | 0.2625 | 0.1209 | 0.0573 | 0.0247 | 0.3791 | 0.0794 | 0.3095 | 0.6441 |
| Qwen3-VL-Instruct | 8B | 0.2193 | 0.2470 | 0.1145 | 0.0540 | 0.0257 | 0.3955 | 0.0786 | 0.3197 | 0.6319 |
| Qwen3-VL-Thinking | 8B | 0.2456 | 0.1358 | 0.0666 | 0.0330 | 0.0168 | 0.2349 | 0.0439 | 0.1966 | 0.4060 |
| Qwen3.5 | 4B | 0.1255 | 0.0726 | 0.0383 | 0.0216 | 0.0126 | 0.1819 | 0.0401 | 0.1464 | 0.3087 |
| Qwen3.5 | 9B | 0.1278 | 0.0734 | 0.0400 | 0.0235 | 0.0144 | 0.1874 | 0.0412 | 0.1504 | 0.3224 |
| **— Models > 10B —** | | | | | | | | | | |
| Llama 3.2-Vision | 11B | 0.0281 | 0.0300 | 0.0098 | 0.0039 | 0.0016 | 0.0688 | 0.0088 | 0.0547 | 0.3444 |
| Llama 3.2-Vision | 90B | 0.0012 | 0.0019 | 0.0000 | 0.0000 | 0.0000 | 0.0095 | 0.0000 | 0.0095 | 0.1983 |
| Intern-S1 | 235B-A22B | 0.0193 | 0.0224 | 0.0115 | 0.0044 | 0.0024 | 0.0412 | 0.0052 | 0.0374 | 0.2708 |
| Intern-S1-Pro | 1T-A22B | 0.0909 | 0.1158 | 0.0533 | 0.0243 | 0.0117 | 0.2443 | 0.0354 | 0.1869 | 0.5293 |
| Intern-S2-Preview | 35B-A3B | 0.1808 | 0.2404 | 0.1352 | 0.0829 | 0.0532 | 0.3768 | 0.0932 | 0.2967 | 0.6708 |
| InternVL3.5 | 14B | 0.1284 | 0.1837 | 0.0776 | 0.0324 | 0.0089 | 0.3104 | 0.0540 | 0.2437 | 0.6587 |
| InternVL3.5 | 38B | 0.1189 | 0.1376 | 0.0679 | 0.0388 | 0.0219 | 0.3026 | 0.0613 | 0.2363 | 0.6453 |
| InternVL3.5 | 20B-A4B | 0.1289 | 0.2048 | 0.0932 | 0.0457 | 0.0192 | 0.3042 | 0.0542 | 0.2660 | <u>0.7037</u> |
| InternVL3.5 | 30B-A3B | 0.0942 | 0.1120 | 0.0593 | 0.0342 | 0.0180 | 0.2746 | 0.0597 | 0.2087 | 0.5930 |
| Qwen3-VL-Instruct | 32B | **0.2847** | 0.2648 | 0.1451 | 0.0847 | 0.0519 | 0.4376 | 0.1099 | **0.3547** | 0.6701 |
| Qwen3-VL-Thinking | 32B | 0.2429 | 0.1626 | 0.0797 | 0.0402 | 0.0206 | 0.3227 | 0.0618 | 0.2702 | 0.5626 |
| Qwen3-VL-Instruct | 30B-A3B | 0.1586 | 0.2376 | 0.1088 | 0.0512 | 0.0188 | 0.3559 | 0.0753 | 0.2368 | 0.6320 |
| Qwen3-VL-Thinking | 30B-A3B | 0.2273 | 0.1674 | 0.0757 | 0.0345 | 0.0136 | 0.2885 | 0.0507 | 0.2321 | 0.5247 |
| Qwen3-VL-Instruct | 235B-A22B | 0.2445 | 0.2775 | 0.1483 | 0.0840 | 0.0499 | 0.4286 | 0.1079 | <u>0.3461</u> | 0.6415 |
| Qwen3-VL-Thinking | 235B-A22B | 0.2384 | 0.1740 | 0.0959 | 0.0553 | 0.0339 | 0.3467 | 0.0822 | 0.2927 | 0.5600 |
| Qwen3.5 | 35B-A3B | 0.2357 | 0.2940 | 0.1598 | 0.0942 | 0.0577 | 0.4263 | 0.1069 | 0.3289 | 0.6628 |
| Qwen3.8 | 27B | 0.2421 | 0.3199 | 0.1790 | 0.1076 | 0.0667 | <u>0.4431</u> | 0.1183 | 0.3371 | 0.6025 |
| Gemma-4-IT | 31B | 0.2302 | 0.2676 | 0.1307 | 0.0684 | 0.0314 | 0.3998 | 0.0826 | 0.3029 | 0.6319 |
| **General understanding–generation models** | | | | | | | | | | |
| Janus-Pro | 7B | 0.0067 | 0.0046 | 0.0001 | 0.0000 | 0.0000 | 0.0044 | 0.0000 | 0.0044 | 0.4850 |
| BAGEL | 14B-A7B | 0.1699 | 0.2283 | 0.1321 | 0.0757 | 0.0448 | 0.3162 | 0.0803 | 0.2775 | 0.5793 |
| MMaDA-Base | 8B | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0004 | 0.0000 | 0.0004 | 0.4337 |
| Show-o2 | 7B | 0.0160 | 0.0223 | 0.0046 | 0.0022 | 0.0012 | 0.0235 | 0.0039 | 0.0204 | 0.2565 |
| Lumina-DiMOO | 8B | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0003 | 0.0000 | 0.0003 | 0.5000 |
| InternVL-U | 4B | 0.1184 | 0.1180 | 0.0515 | 0.0223 | 0.0092 | 0.0898 | 0.0141 | 0.0680 | 0.2204 |
| SenseNova-U1-MoT | 8B | 0.0051 | 0.0073 | 0.0035 | 0.0017 | 0.0008 | 0.0102 | 0.0024 | 0.0082 | 0.0189 |
| **Medical MLLMs** | | | | | | | | | | |
| **— Models < 10B —** | | | | | | | | | | |
| BiomedGPT | 0.182B | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0000 | 0.0008 | 0.1666 |
| LLaVA-Med | 7B | 0.0003 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0015 | 0.0000 | 0.0015 | 0.0748 |
| HuatuoGPT-V | 7B | 0.0728 | 0.0728 | 0.0263 | 0.0094 | 0.0013 | 0.2202 | 0.0295 | 0.1516 | 0.5600 |
| GMAI-VL | 7B | 0.0592 | 0.0339 | 0.0126 | 0.0048 | 0.0005 | 0.2198 | 0.0280 | 0.1566 | 0.6419 |
| BiMediX2 | 8B | 0.0023 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0050 | 0.0000 | 0.0050 | 0.2082 |
| MedVLM-R1 | 2B | 0.1414 | 0.2091 | 0.0957 | 0.0405 | 0.0154 | 0.2929 | 0.0524 | 0.2465 | 0.6098 |
| MedGemma-IT | 4B | 0.1505 | 0.1935 | 0.0777 | 0.0299 | 0.0086 | 0.0403 | 0.0050 | 0.0269 | 0.0904 |
| MedGemma-1.5-IT | 4B | 0.0165 | 0.0132 | 0.0065 | 0.0030 | 0.0015 | 0.0223 | 0.0033 | 0.0183 | 0.1562 |
| QoQ-Med-VL | 7B | 0.1598 | 0.2205 | 0.0974 | 0.0426 | 0.0184 | 0.2871 | 0.0531 | 0.2307 | 0.6241 |
| Lingshu | 7B | 0.0881 | 0.0984 | 0.0429 | 0.0163 | 0.0050 | 0.2808 | 0.0445 | 0.2265 | 0.6419 |
| Hulu-Med | 7B | 0.1037 | 0.1184 | 0.0510 | 0.0235 | 0.0090 | 0.2785 | 0.0465 | 0.2196 | 0.7022 |
| ClinFusion | 8B | 0.1116 | 0.1155 | 0.0590 | 0.0303 | 0.0138 | 0.3360 | 0.0769 | 0.2713 | 0.3563 |
| **— Models > 10B —** | | | | | | | | | | |
| MedDr | 40B | 0.0522 | 0.0622 | 0.0314 | 0.0149 | 0.0077 | 0.0351 | 0.0080 | 0.0294 | 0.1212 |
| HuatuoGPT-V | 34B | 0.1002 | 0.0941 | 0.0440 | 0.0191 | 0.0073 | 0.2816 | 0.0574 | 0.2212 | 0.6514 |
| MedGemma-IT | 27B | 0.2147 | 0.2190 | 0.1022 | 0.0507 | 0.0248 | 0.2528 | 0.0460 | 0.1958 | 0.4613 |
| QoQ-Med-VL | 32B | 0.2157 | 0.2407 | 0.1136 | 0.0542 | 0.0280 | 0.3424 | 0.0630 | 0.2827 | **0.7084** |
| Lingshu | 32B | 0.1611 | 0.2266 | 0.1289 | 0.0789 | 0.0486 | 0.3645 | 0.0982 | 0.2932 | 0.6504 |
| Hulu-Med | 14B | 0.1165 | 0.1144 | 0.0603 | 0.0333 | 0.0195 | 0.3139 | 0.0740 | 0.2432 | 0.6640 |
| Hulu-Med | 32B | 0.1027 | 0.0965 | 0.0439 | 0.0194 | 0.0049 | 0.2904 | 0.0494 | 0.2269 | 0.6831 |
| Hulu-Med | 30B-A3B | 0.0822 | 0.0561 | 0.0287 | 0.0152 | 0.0074 | 0.2740 | 0.0538 | 0.2000 | 0.6906 |
| Hulu-Med | 235B-A22B | 0.0907 | 0.0780 | 0.0342 | 0.0143 | 0.0037 | 0.2761 | 0.0443 | 0.2106 | 0.6449 |
| ClinFusion | 32B | 0.1589 | 0.1962 | 0.1050 | 0.0565 | 0.0304 | 0.3574 | 0.0903 | 0.2914 | 0.5376 |
| **Medical understanding–generation models** | | | | | | | | | | |
| HealthGPT-M | 3B | 0.0801 | 0.0965 | 0.0371 | 0.0102 | 0.0011 | 0.2327 | 0.0225 | 0.1814 | 0.6214 |
| HealthGPT-L | 14B | 0.0627 | 0.0255 | 0.0109 | 0.0042 | 0.0013 | 0.2498 | 0.0399 | 0.1803 | 0.6820 |
| HealthGPT-XL | 32B | 0.0719 | 0.0425 | 0.0199 | 0.0081 | 0.0031 | 0.2686 | 0.0470 | 0.2045 | 0.6321 |
| UniMedVL | 14B | 0.0086 | 0.0040 | 0.0013 | 0.0001 | 0.0000 | 0.0175 | 0.0004 | 0.0170 | 0.2542 |
| **Proprietary MLLMs** | | | | | | | | | | |
| GPT-4o | – | 0.1274 | 0.1950 | 0.0926 | 0.0479 | 0.0237 | 0.3370 | 0.0599 | 0.2565 | 0.6462 |
| GPT-5.4 | – | <u>0.2762</u> | **0.3575** | **0.2121** | **0.1318** | **0.0799** | **0.4506** | **0.1466** | 0.3450 | 0.6544 |
| GPT-6.2-Sol | – | 0.2012 | 0.3074 | 0.1642 | 0.0963 | 0.0502 | 0.4163 | 0.1038 | 0.2902 | 0.6438 |
| Gemini-2.5-Flash | – | 0.2605 | 0.2823 | 0.1475 | 0.0833 | 0.0452 | 0.3205 | 0.0838 | 0.2548 | 0.4678 |
| Claude-Sonnet-4 | – | 0.1576 | 0.2159 | 0.1278 | 0.0757 | 0.0475 | 0.3747 | 0.0939 | 0.3009 | 0.6062 |
| Claude-Opus-4.6 | – | 0.2551 | <u>0.3353</u> | <u>0.1895</u> | <u>0.1149</u> | 0.0684 | 0.4382 | 0.1246 | 0.3096 | 0.5727 |
| **Sage-Med-Preview (Ours)** | 35B-A3B | 0.1959 | 0.2274 | 0.1514 | 0.1073 | <u>0.0788</u> | 0.3860 | <u>0.1366</u> | 0.2929 | 0.6690 |

(p.55-58, Table 9)

#### Figure 1・図 5〜8 のパネルについて

Figure 1(p.1)は 10 パネルの棒グラフで、数値は Table S14 の定義（上記）に従う。論文本文が引用するパネル値は、Multimodal benchmarks の Sage-Med-Preview 58.26%(p.1)、Hulu-Med-235B-A22B 50.99%、Intern-S2-Preview 52.24%(p.1)である。それ以外のバーの値は図中のラベルとモデルの対応が文字層だけでは判別できないため、本稿では転記しない(Figure 5〜8 の各パネルの値は上記 Table 1〜9 と本文に包含される)。
### Ablation・分析

論文の Section 4(p.14-15, Fig. 9)が学習設計の分析を与える。評価は 20 ベンチ（マルチモーダル 14・テキストのみ 6）のマクロ平均で、差は pt（パーセンテージポイント）で報告される(p.14, p.39)。いずれも Fig. 9 の図示値は 1 点ごとの単一実行であり、分散や反復の記述は論文にない。

**(1) 事前学習データの構成 — 全量より絞り込み＋バランス**(p.14, Fig. 9a): 標準 CPT は事前学習データセット全体、洗練 CPT はモダリティ分布をより均衡させた選抜 30M 件のサブセットを使い、どちらも同じ SFT1 で続ける。標準 CPT→SFT1 でマクロ平均は基盤モデルの 56.33 から 61.26（+4.93）、洗練 CPT→SFT1 は 62.82（+6.50。図示値。56.33 との差は 6.49 に見え、図の丸めの違いと思われる）。洗練 CPT は全量レシピを 1.56 pt 上回る。論文は「小さい混合のほうが強いのは、情報密度を上げ補完的な教師源をバランスさせる価値を示す」とし、異種の医療コーパスでは、データ量を拡大する前に内容選択とモダリティ構成を改善することを支持する、と述べる(p.14)。なお標準 CPT の「全量」の件数は本文に明記がない（継続事前学習の 83.8M 件を指すかは本稿の推測）。

**(2) 段階的 SFT と RL — 後段の標的洗練と RL が初期アライメント後の改善の大半**(p.14, Fig. 9b): CPT と SFT1 の後、マクロ平均は 61.26 → SFT2 で 61.45（+0.19）→ SFT3 で 62.02（+0.57）→ RL で 63.03（+1.01）。SFT1 に対する累積改善は 1.77 pt。論文は、「広い指示学習とタスク拡張の後にも、標的洗練と報酬最適化で大きな改善余地が残っていた」「3 段階の教師あり学習の後でもタスク固有の報酬フィードバックが有効」と述べ、段階ごとにタスク範囲を広げ・集中教師で洗練し・報酬ベース最適化で応答をさらに改善するカリキュラムを動機づける。訓練損失(Fig. 9e、Sage-Med-Preview-35B-A3B の pretraining・mid-training・SFT 3 段階)は、各フェーズ内で概ね減少し、段階境界で変化した後に次のレシピでさらに低下する(p.14, p.39)。図の目視概算では、pretraining の損失は約 1.0 付近、mid-training で約 0.7 前後、SFT で約 0.55〜0.65 の範囲を推移し、累積学習ステップは SFT 終了で約 12,700（pretraining 約 5,600、mid-training 約 9,600 まで）に見える(p.39, 図からの概算で本文に数値なし)。

**(3) 初期化モデルの選択**(p.14-15, Fig. 9c): Intern-S2-Preview 初期化の優位は 3 つの SFT 段階すべてで続く。Qwen3.5-35B-A3B 初期化に対する差は SFT1・SFT2・SFT3 の後で 4.31・2.54・2.72 pt。Intern 初期化は 61.26 → 62.02、Qwen 初期化は 56.95 → 59.30。図示の SFT2 の値は Intern 61.45、Qwen 58.91(p.39)。Qwen 初期化は SFT1〜SFT3 の間に 2.35 pt 伸び、Intern 初期化の 0.76 pt より大きく、ギャップは縮まるが最終のマクロ平均は低いままである。論文はこれを「適応中に改善する能力」と「最終的に到達する能力」の区別と呼び、初期化の選択を連続したチェックポイントで評価する意義を説く。Intern-S2-Preview を基盤に選んだ根拠はこの結果である(p.15)。

**(4) モダリティ構成と応答長構成（パイロット実験）**(p.15, Fig. 9d):

| パイロット | 条件 | 結果（20 ベンチのマクロ平均） | 出典 |
|---|---|---|---|
| Qwen3-VL-8B、テキスト比率 | テキスト 29.4%／マルチモーダル 70.6% → テキスト 38%／マルチモーダル 62% | 48.70 → 49.79（+1.09 pt） | p.15, Fig. 9d 左 |
| Qwen3-VL-4B、短答比率 | 短答 15% → 25% | +1.87 pt（15% 基準の利得） | p.15, Fig. 9d 右 |
| Qwen3-VL-4B、短答比率 | 短答 15% → 30% | +1.44 pt（15% 基準） | p.15, Fig. 9d 右 |

論文の解釈は、(a) テキスト教師の配分を増やすと、マルチモーダル優位の混合を保ったまま総合的な医療性能が上がる、(b) 応答長は試した設定の中で中間に最適点があり、短答 25% が最良で、簡潔なターゲットと、文脈的説明・拡張推論の十分な教師を併せもつ「長さが多様な」混合を支持する、というものである。この比較に基づき、最終の長さ層別医療サブセットは短 25%・中 50%・長 25% とした。これらのパイロットは、モダリティ配分と応答長分布を「実行可能なデータ設計要素」と位置づけ、価値は下流の医療性能で評価するとされる(p.15)。図の 20% 地点（15% 基準でおよそ +1 前後）は数値ラベルがなく、本稿では読み取った値を採らない。

**(5) 学習設計に関するその他の観察（本文の主張）**: RL の難易度推定を、書式報酬などの補助成分と分離するのは、書式改善だけで医学的正しさが向上したとみなさないため(p.7)。独立参照リプレイを適応サンプラー外に置くのは、適応サンプリング重みを継承させず、RL の優先度が変化しても参照教師を保つため(p.7)。論文は、RL における適応難易度サンプリングとリプレイ個別の寄与を切り分ける追加アブレーションは今後の課題と述べる(p.15)。

### 定性分析(付録 S3, p.82-100)

Sage-Med-Preview と、Hulu-Med-235B-A22B、GPT-6.2-Sol、Claude-Opus-4.6 または Claude-Opus-5.5、Gemini-4-Argon、ClinFusion-32B の出力を、VQA-RAD・SLAKE・PathVQA・MedSG-Bench・MMOTU・FAR-POLYP-SEG・MMOral-OPG-Bench・OphthalWeChat・OmniBrainBench・SurgeryVideoQA・U2-BENCH・MIMIC-CXR・CheXpert Plus・IU X-ray・TemMed-Bench・ClinHallu・MedR-Bench の 29 症例で比べる。緑太字は正解と一致、赤字は矛盾または重要所見の欠落、`[...]` は中立的な省略、グラウンディングでは青の破線が正解ボックスで緑の実線がモデル予測(p.82)。図ページの多くは OCR 対象外の画像で、以下は文字層から読み取れた範囲である。

- **総合マルチモーダル理解（図 10-12、p.82-84）**: VQA-RAD・SLAKE（放射線画像）と PathVQA（肉眼・顕微鏡の病理）で各 2 症例の自由記述 VQA。本稿では回答文の判読に限界があり個別の転記は行わない（図ページで OCR 対象外）。
- **視覚グラウンディング（図 13-16、p.85-88）**: MedSG-Bench は一方の画像で指定された対象をもう一方で局所化させる。図には各予測の IoU が画像の下に示される。
  - MedSG-Bench 症例 1（領域対応）: 正解ボックス [592,304,815,589]。Sage-Med-Preview は IoU 0.93 [589,304,821,589]、Hulu-Med-235B-A22B 0.00、GPT-6.2-Sol 0.10、Claude-Opus-4.6 0.04、ClinFusion-32B 0.00(p.86)。
  - MedSG-Bench 症例 2（共通物体の認識・局所化）: 正解 [280,524,497,797]。Sage 0.89 [281,545,495,797]、Hulu-Med-235B-A22B 0.00、GPT-6.2-Sol 0.00、Claude-Opus-4.6 0.18、ClinFusion-32B 0.26(p.86)。
  - MMOTU（卵巣腫瘍・超音波）症例 1: 正解 [285,517,717,740]。Sage 0.69 [264,536,696,740]、Hulu-Med-235B-A22B は無効ボックス（IoU 算出不能）、GPT-6.2-Sol 0.00、Claude-Opus-5.5 0.00、ClinFusion-32B 0.03。症例 2: 正解 [244,355,500,583]。Sage 0.89 [248,343,494,577]、Hulu-Med-235B-A22B は無効ボックス、続く 4 モデルが 0.299・0.29・0.28・0.27（配置順は GPT-6.2-Sol・Claude-Opus-5.5・Gemini-4-Argon・ClinFusion-32B と推定。文字層だけでは対応を確定できない）(p.87)。
  - FAR-POLYP-SEG（大腸ポリープ）症例 1: 正解 [469,334,762,530]。Sage 0.86 [477,333,742,522]、他 2 モデルが 0.27 と 0.13（モデル対応は判読不能）。症例 2(p.88): 正解 [311,562,436,771]。Sage 0.95 [309,562,432,772]、Hulu-Med-235B-A22B 0.08、ClinFusion-32B 0.14(p.87-88)。
- **専門マルチモーダル理解（図 17-21、p.88-93）**:
  - MMOral-OPG-Bench（歯科パノラマ X 線、図 17）: 親知らずの予防的措置を問う症例で、正解は「放射線学的経過観察でモニタリングする」。Sage は経過観察を推奨して一致した一方、Hulu-Med-235B-A22B・GPT-6.2-Sol・Claude-Opus-5.5・Gemini-4-Argon は予防的抜歯、ClinFusion-32B はシーラントと答えた。2 症例目（#28・#38 の萌出状態の定期経過観察が正解）では、Sage は「定期的モニタリング」、GPT-6.2-Sol は予防抜歯、Claude-Opus-5.5 は「#28・#38 は不在で予防処置は不要」、Gemini-4-Argon は抜歯、ClinFusion-32B は歯冠切除術（coronectomy）と答えた(p.89)。
  - OphthalWeChat（眼底、図 18）: 症例 1 の正解は黄斑円孔で Sage が一致、Hulu-Med-235B-A22B・GPT-6.2-Sol・Gemini-4-Argon は中心網膜動脈閉塞、Claude-Opus-5.5 は緑内障性視神経症、ClinFusion-32B は視神経乳頭の蒼白・陥凹。症例 2 の正解は中心性漿液性脈絡網膜症で Sage が一致、Hulu-Med-235B-A22B と GPT-6.2-Sol は黄斑円孔、Claude-Opus-5.5 と Gemini-4-Argon は緑内障性視神経症に黄斑円孔を併記する回答、ClinFusion-32B は drusen(p.90)。なお、図上では 2 症例の正解ラベルの対応（Choroidal osteoma の記載が混在）が判読しにくい。
  - OmniBrainBench（下垂体 MRI、図 19、p.91）、SurgeryVideoQA（手術動画、図 20、p.92）: 図ページで OCR 対象外のため内容は転記しない。
  - U2-BENCH（超音波、図 21、p.93）: 甲状腺の超音波レポート生成と胎児キャプション生成。甲状腺の正解は「大きさ・形状正常、実質均一、占拠性病変なし、リンパ節腫大なし」で、Sage は大きさ・形状正常で均一・病変なしと記述して一致、Hulu-Med-235B-A22B は「びまん性腫大・不均一低エコー」、ClinFusion-32B は「腫大・均一」と記述した。胎児キャプションの正解は腹囲（AC）計測の標準断面を示す胎児ファントム超音波画像で、他のモデルは頭部軸位断や腹部横断などと記述した（モデルごとの対応は文字層から確定できない）。
- **医療レポート生成（図 22-25、p.94-97）**: MIMIC-CXR・CheXpert Plus・IU X-ray の胸部 X 線レポートと、TemMed-Bench（前後の X 線の変化を述べる印象）。IU X-ray の症例（図 24）では、正解は「過膨張した肺（肺気腫）、右中葉の斑状の気腔病変（肺炎の可能性）」で、Sage は「肺の過膨張、右中葉の気腔の混濁、肺炎を懸念」と報告して一致した。Claude-Opus-5.5 は「有意な心肺異常なし」と述べて病変を見落とし、ClinFusion-32B は新規の右中葉の混濁（肺炎と整合）と左下葉の混濁を報告した(p.96)。MIMIC-CXR（図 22、p.94）・CheXpert Plus（図 23、p.95）・TemMed-Bench（図 25、p.97）は図ページで OCR 対象外。
- **臨床ハルシネーション識別（図 26、p.98）**: ClinHallu の PathVQA サブセットから 2 症例。画像が何を示すかを問う自由記述で、所見を捏造しないかを見る。図ページのため回答は転記しない。
- **医療推論（図 27-28、p.98-100）**: MedR-Bench の OracleTreatment 設定（最終診断つきのテキスト症例要約を与えて治療計画を求める）から 2 症例。症例 1（図 27）は遠位胆管がんで膵頭十二指腸切除（PD）を受けた患者の残存膵体部に生じた膵神経内分泌腫瘍（G1、19 mm）で、正解は「残存膵の再建なしで中央膵切除を行う」。Sage は推論の過程（step 5）で、遠位膵切除＋脾摘は膵機能の大きな喪失につながり得るとして中央膵切除（CP）を選び、一致した。Hulu-Med-235B-A22B は遠位膵切除（実質的に全膵摘除となる）を主とした。症例 2（図 28）は右中大脳動脈 M1 部の解離性動脈瘤で、正解は「フローダイバーターステントとプラチナコイルによる血管内治療」。Sage の推奨は血管内治療の方向だった(p.99-100、症例文は人口統計・病歴を含むためここでは要点のみ)。

### 制約・限界・失敗ケース

論文自身が述べる限界(p.15)と、結果から読み取れる課題を分けて記す。

**論文が認める限界(p.15)**:

- 定量的なスケーリング則の形式的な特徴づけは、より広いパラメータ・データ・計算の領域をカバーする体系的なマルチスケール調査が必要。特に、複数のモデル規模・計算予算での実験によって能力の創発を予測すること、コーパスサイズと画像に基づく教師密度を独立に変えて「症例カバレッジの拡大」と「より豊かな注釈」の効果を区別することが必要。
- 後段の学習段階でモダリティ比率がタスク構成・難易度とともに変化している（SFT 第 2・第 3 段階でそれぞれ約 60%・53% がマルチモーダル、RL プールで 80%）ため、モダリティバランスの独立効果を切り分けるのは難しい。適応的な難易度サンプリングや独立参照リプレイといった各教師信号が、特定能力の獲得と保持をどう支配するかを明らかにするには、統制した混合実験・中間チェックポイント評価・標的アブレーションが要る。
- 固定の視覚トークン予算の下で、「より高い空間解像度」と「より広いボリュームスライスまたは時間フレームのカバレッジ」のどちらが診断上の利得を生むかを、タスク・モダリティ別に体系的に比較する必要がある。
- API・計算コストの制約により、最新のフロンティア汎用モデルを全ベンチに評価していない。最近のプロプライエタリ公開物の一部は選択したサブセットでのみ評価した（GPT-6.2-Sol・GPT-6.2-Astra・Gemini-4-Argon・Claude-Opus-5.5）。それでも、ツールやタスク固有のハーネスなしの単独推論でも、これらのフロンティアモデルが医療マルチモーダル能力をすでに非常に強く示すことは明らかだとし、専門的な臨床ツール・反復的検証・構造化ハーネスを備えたエージェント的枠組みへの統合を有望な経路として挙げる。
- Abstract(p.1)は、複雑な医療推論と多段階の臨床ワークフローに大きな課題が残ると述べる。結論(p.16)は、将来のシステムが細かな視覚証拠と複雑な推論を、エンドツーエンドの臨床ワークフローで緊密に統合することを課題とする。

**結果から読み取れる課題・注意点（本稿の整理。論文の主張と区別する）**:

- 医療推論 7 ベンチの平均 49.39% は OSS 比較対象の最良に僅差（Intern-S2-Preview-35B-A3B 48.97%）で、MedXpertQA は 38.53%、HLE-Med は 8.21%(Table 4)と低い。OSS 8 モデルのうち 7 を上回るにとどまり、全勝ではない(p.12)。
- 一部ベンチではプロプライエタリ最新モデルに及ばない。MedSG-Bench のグラウンディングでは GPT-6.2-Sol の ACC@.5 が 64.25%(p.9)、Table 1 の mIoU が 0.5883 で、Sage の 0.3173 を大きく上回る。論文の主張(p.3)は「グラウンディングで同等」で、3 グラウンディングベンチ（MedSG-Bench・Pneumonia・Surg-Attention）の mIoU を単純平均した本稿の計算では Sage 41.47%、GPT-6.2-Sol 43.79% で、差は 2.3 pt である(Table 1・Table 8 から算出)。肺炎では GPT-6.2-Sol が ACC@.3 63.04%・mIoU 44.19% で Sage（61.41%・44.18%）を僅差で上回る(Table 8)。
- 汎用 MLLM との比較で、MMedBench の総合は GPT-6.2-Sol 94.36%・Claude-Opus-4.6 92.38% が Sage の 91.71% を上回る(Fig. 7f の表、p.36)。実臨床ワークフロー（MedR-Bench OracleTreatment 29.03% など）も絶対値が低い。
- 非公開ベンチの比較は、Lung-DP と EndoLoc で結果をもつのが 4 モデルのみ、他は 12 比較対象の一部で完全でない。評価スコアの多くは単一実行で、分散・信頼区間は報告されていない（本稿の観察）。
- LLM ジャッジ（GPT-6-Luna-High など）依存の自由記述指標があり、ジャッジの較正の詳細は付録に記載がない（RL でも固定ジャッジを使う旨のみ。p.7）。
- RL の報酬ハッキングや難易度推定のロバスト性を検証する実験は本文にない。
- 論文は「Preview」版の位置づけで、学習率・バッチサイズ・総学習トークン・計算量など再現に必要なハイパーパラメータを公開していない（本文・付録に記載なし）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 候補レコード総数 | 322.7M（マルチモーダル 233.8M・テキスト 88.9M） | PT 232.8M・SFT 87.4M・RL 2.5M の合計 | p.3, Table S1 |
| 保持プール | PT 約 93.8M・SFT 約 69.6M・RL 約 0.3M | 6 ステップのキュレーション後 | p.3, Table S2 |
| 公開マルチモーダル 31 ベンチ平均 | Sage-Med-Preview 58.26% | 基盤 Intern-S2-Preview 52.24%、Hulu-Med-235B-A22B 50.99% | p.1, p.16 |
| 非公開（未見 9 タスク 11 スコア）平均 | 57.72% | GPT-6.2-Sol 51.24%、他 11 比較対象の最大 42.97% | p.12 |
| 非公開（14 スコア）平均 | 58.55% | 完全な結果をもつ 4 比較対象の最大 45.61% | p.12 |
| 総合マルチモーダル 5 ベンチ平均 | 80.05% | 12 比較対象すべてを上回る（Hulu-Med-235B-A22B 78.37%、GPT-6.2-Sol 76.81%） | p.10 |
| OmniMedVQA | 95.54% | 12 比較対象すべてを上回る | p.10, Table 1 |
| 専門マルチモーダル 15 ベンチ平均 | 59.81% | OSS 最大 51.62%、GPT-5.4 54.27%、Claude-Opus-5.5 52.95% | p.10-11 |
| SMC-LUD（肝病変 B モード US 分類） | 99.81% | ClinFusion-8B 72.78% | p.11, Table 2 |
| TemMed-Bench（変化評価） | 46.55% | GPT-6.2-Sol 40.01% | p.11, Table 2 |
| TemMed 時間変化 VQA | 91.15% | Gemini-4-Argon 83.25% | p.11, p.34 |
| 総合テキスト・医療試験・多言語 8 ベンチ平均 | 89.58% | Intern-S2-Preview-35B-A3B 87.43%、GPT-5.4 85.86% | p.11 |
| MMedBench 総合 | 91.71%（中国語 96.12%） | GPT-5.4 91.34%、OSS 最大 90.01% | p.11, p.36 |
| ClinHallu | 77.48% | OSS 最大 74.76%、Claude-Opus-4.6 76.20% | p.11 |
| CheXpert Plus RaTEScore | 53.20% | Intern-S2-Preview-35B-A3B 53.10% | p.11 |
| MIMIC-CXR ROUGE-L | 33.37% | Intern-S2-Preview-35B-A3B 31.90% | p.11 |
| 8 局所化タスク平均 mIoU | 36.45% | Intern-S2-Preview-35B-A3B 25.63%、ClinFusion-32B 20.28% | p.11-12 |
| RCC-AID（腎 CT 病変局所化） mIoU | 58.20% | 他 5 モデルの最大 27.76% | p.12 |
| MedSG-Bench ACC@.5 | 30.74% | OSS 最大 28.22%、68 モデル平均 5.56%、GPT-6.2-Sol 64.25% | p.9, p.12 |
| MedSG-Bench ACC@.7 | 16.93% | OSS 最大 11.55% | p.12 |
| LiveClin（症例/問題正解率） | 47.48% / 84.83% | 30B 超 OSS の最大 40.23% / 81.88% | p.12 |
| MedR-Bench OneTurn / OracleTreatment | 52.14% / 29.03% | 一部の OSS を上回る | p.12 |
| 医療推論 7 ベンチ平均 | 49.39% | Intern-S2-Preview-35B-A3B 48.97%、Hulu-Med-30B-A3B 48.85% | p.12 |
| MMLU-Pro-Med | 80.07% | OSS 8 モデルと GPT-5.4・Gemini-2.5-Flash を上回る | p.12 |
| Surg-Attention（術中注視） ACC@.3 / mIoU | 78.85% / 48.50% | GPT-5.4 58.90% / 35.06% | p.13 |
| 耳疾患分類 | 41.40% | Hulu-Med-235B-A22B 27.95% | p.13 |
| 肺炎検出・局所化 ACC@.3 / mIoU | 61.41% / 44.18% | OSS 最大 56.52% / 40.92% | p.13 |
| NPC スライドレベル病期分類 | 62.70% | GPT-6.2-Sol 57.79% | p.13 |
| 標準 CPT→SFT1 / 洗練 CPT→SFT1 | 61.26 / 62.82（基盤 56.33） | 20 ベンチのマクロ平均 | p.14 |
| SFT2 / SFT3 / RL 後 | 61.45 / 62.02 / 63.03 | SFT1 から累積 +1.77 pt | p.14 |
| 初期化の比較 | Intern 初期化 61.26/61.45/62.02 対 Qwen 初期化 56.95/58.91/59.30 | SFT1/2/3 | p.14-15, p.39 |
| テキスト比率 29.4%→38% | 48.70 → 49.79（+1.09 pt） | Qwen3-VL-8B パイロット | p.15 |
| 短答比率 15%→25% / 30% | +1.87 pt / +1.44 pt | Qwen3-VL-4B パイロット | p.15 |
| 医療 MLLM 対 一般 MLLM | 知識集約的理解 42.71% 対 57.12%、総合テキスト 65.00% 対 78.14% | 22 医療 MLLM 対 29 一般 MLLM、45 コア公開ベンチ | p.9 |
| GPT-6.2-Sol 45 コア平均 | 71.49% | Hulu-Med-235B-A22B 59.84% | p.9 |
| reasoning 群 対 非 reasoning 群 | 55.35% 対 50.81%（知覚 22 ベンチは 48.09% 対 47.55%、差 0.54%） | 45 コア公開ベンチ | p.10 |
| XTuner の継続事前学習スループット | 約 3 倍 | Ascend A3 supernode、SWIFT 等との比較 | p.67 |

## 未収録数値と理由

- **check_coverage.py の high 未収録候補 5 件**（33、3.1、105、106、102）: いずれも文献番号（[33]・[105, 106]・[102]）または節番号（3.1）で、研究内容の数値ではない。
- **参考文献の巻号・ページ・年号・arXiv 番号、著者の所属番号・承認番号等**(p.17-25): 研究内容ではない書誌・事務情報。ただし倫理承認の機関名・承認番号の要点は p.101 の内容として「実験設定」に記載した。
- **Figure 1・Figure 4〜8 の棒グラフ・レーダー・散布図内の個別数値**(p.1, p.26, p.30, p.32, p.34-36, p.38): ラベルとモデルの対応を文字層から確定できない。ただしそれらの図が表す値は Table 1〜9 と本文に収録済み。Figure 6c の表と Figure 7f の表（実表）は転記した。
- **Figure 9d 右の 20% 地点・Figure 9e の損失曲線の各点**(p.39): 数値ラベルがない。曲線は「図の目視概算」として概況のみ記載した。
- **Figure 2・Figure 3 の画像・アイコン・t-SNE の点**(p.26-29): 数値ではなく図像。Figure 3b・3c の件数・割合は収録した。
- **定性分析の図中の長い応答文・座標以外の細部**(p.82-100): 図ページで OCR 対象外のものは判読できた範囲のみ記載した(p.82-84 の VQA 症例回答文、p.91 OmniBrainBench、p.92 SurgeryVideoQA、p.94-95・97 のレポート例、p.98 ClinHallu は個別転記なし)。
- **付録のプロンプトテンプレートの文面**(p.74-81): 趣旨を日本語で要約した。数値は含まれない。
- **Table S12 のサブタスク列挙の詳細**(p.69-71): 全行を転記したが、OCR の HTML 由来のためカンマ後の空白などの表記揺れは論文のままで整えていない。
- **Table 1〜9 の下線（2 位）**: 罫線の座標から判定した。まれに同点・隣接セルで判定が曖昧な箇所があり得る（太字は原本のフォントから確定）。

## What it changes in the wiki

- **医療 VLM の実証データ点**: 「医療ドメイン学習は一般基盤モデルの 1 世代更新より小さい利得」「サイズ拡大はテキスト能力を主に伸ばす」「reasoning モードは知覚を改善しない」という主張は、VLM 評価・学習方針の一般的な知見として concepts に反映する価値がある（ただし本論文の 68 モデルの 45 コアベンチ平均に基づく観察で、因果は未検証。論文自身も「likely」と述べる）。
- **データキュレーションの具体レシピ**: 6 ステップの段階別経路、特に RL 用データの難易度ルーティング（8 ロールアウト中 2〜6 回正解を優先）と、独立参照リプレイを適応サンプラーの外に置く設計は、RL データ設計・GRPO 運用のページの更新候補。
- **カリキュラム学習の数値**: 絞り込み 30M の CPT が全量に勝つ（+1.56 pt）、SFT2→SFT3→RL の段階的利得（+0.19→+0.57→+1.01）、初期化モデルの効果（+4.31→+2.72）、テキスト比率と短答比率の最適点は、ablation の事例として wiki の学習手法ページに追記候補。
- **Intern-S2-Preview / Hulu-Med / ClinFusion / Lingshu / GPT-6.2-Sol などの既存 entity**: 医療ベンチでの位置づけを追記できる。
- **ベンチマーク**: 医療ベンチ（OmniMedVQA・GMAI-MMBench・MedXpertQA・MedR-Bench・LiveClin・MedSG-Bench・RaTEScore 等）を llm-benchmarks-catalog へ追加する候補。
- **事実確認の注意**: 論文内のモデル名（GPT-6.2-Sol、Claude-Opus-5.5、Gemini-4-Argon、Qwen3.8、Intern-S2-Preview など）は論文の記載をそのまま扱う。Figure 1・各種比較は論文の数値であり、本 wiki の他ページの値と食い違う場合は一次情報（各公式モデルカード）での確認が必要。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- [[wiki/catalog/model-architectures-catalog]]

> Full text: [[raw/papers/Sage_Med_Scaling_Medical_Multimodal_Intelligence]]
