---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/OS_Omni_Benchmarking_Generalist_Computer_Using_Agents_on_Long_Horizon_Workflows_Across_Platforms.pdf
sidecar: raw/papers/OS_Omni_Benchmarking_Generalist_Computer_Using_Agents_on_Long_Horizon_Workflows_Across_Platforms.md
tags: [paper, benchmark, computer-use-agent, gui-agent, vlm, evaluation]
confidence: high
---

# OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms

## Citation

- **タイトル**: OS-Omni: Benchmarking Generalist Computer-Using Agents on Long-Horizon Workflows Across Platforms
- **著者**: OS-Omni Team（筆頭 Hui Shen, Zhuhan Bao et al.。所属は Touchstone AI、UMich、MIT、HKU、Ohio State、SGLang Omni、Together AI など。連絡先として Hui Shen と Qiushi Sun が記載されている）(p.2)
- **発表**: 2026-11 / arXiv プレプリント（査読会議の記載なし）
- **arXiv**: 2611.34232
- **URL**: https://arxiv.org/abs/2611.34232
- **OCR 方式と直読補正**: GLM-OCR（PP-DocLayoutV3 によるレイアウトモード）で全 77 ページを取得。要直読の p.13(Figure 5 の分類件数)と p.21(Figure 7 の人間の所要時間・ステップ数の棒グラフ値)は PDF 画像と pdftotext -layout を突き合わせて補正し、OCR に無かった図中の数値を追加した。Table 1(p.15)も pdftotext と照合して一致を確認した。

## Summary

OS-Omni は、Windows・Ubuntu・macOS・iOS・Android・Web の 6 環境と、デスクトップと Android 端末を組み合わせたクロスプラットフォーム workflow を 1 つの枠組みで評価する、ライブ型のベンチマーク兼実行環境である(p.1)。v1 は 300 タスクで、各プラットフォーム 48 タスクとクロスプラットフォーム workflow 12 本から成る(p.12)。成功判定は操作経路ではなく、実行終了時の最終状態（ファイル・DB・カート・カレンダーなど）だけで決める(p.8)。人間は 1 タスクあたり平均 67.54 ステップを要し、OSWorld の参照値 15.0 ステップを大きく上回る(p.1, p.3)。

9 モデルの評価では、最良の Claude Opus 5.5 が Macro-Avg. 68.5% で、人間の参照値 77.3% を 8.8 ポイント下回る(p.15, Table 1)。Linux では GPT-6-Astra・Claude Opus 5.5・Gemini 4 Argon の 3 モデルが人間（74.6%）を上回る一方、iOS と macOS では最良モデルでも人間より 33.5 ポイント・25.6 ポイント低い(p.15)。中華系モデルは DeepSeek V4.1 Flash が 30.4%、GLM-5.3-753B が 23.5%、[[wiki/entities/kimi-k3|Kimi K3]] 2.8T が 22.0%、Qwen 3.8 Max が 13.1%、Qwen 3.8 27B が 1.2%、Qwen 3.8 9B が 0.0% で、フロンティア 3 モデルとの差が大きい(p.15, Table 1)。論文は学習手法の提案を含まず、評価のみを行うベンチマーク論文である。

## Key claims

### 何が新しいか（核心）

- 既存のベンチマークは Web・モバイル・デスクトップのいずれか 1 つの面を対象にすることが多く、プラットフォーム、行動インターフェース、タスク様式、採点方式がバラバラである。そのため 1 つの環境での成績が「汎用的な計算機操作能力」の証拠になりにくい、と論文は主張する(p.3)。
- OS-Omni は 2 つの軸を同時に広げる。1 つはクロスプラットフォーム評価（6 環境と、デスクトップ+Android の同一画面 workflow）、もう 1 つは長期 workflow（人間 67.54 ステップ）である(p.3)。
- 採点は最終状態の正しさに限る。見た目が完成していても、エクスポートしたファイルや内部書式が誤っていれば失敗とし、買い物 workflow でカートや予算記録が不整合なら失敗とする(p.4)。
- 外部サービスに依存せずに状態付きタスクを出すため、18 個の自作アプリ（Open シリーズ）を用意した。v1 の 300 タスクのうち 180 タスク（60.0%）がこれらを使う(p.10)。
- 300 タスクずつの版（v1、v2、…）で公開する「ライブ」型を採る。静的なタスク集合は飽和や学習データへの漏洩が起きるので、版ごとにモック・アプリを増やし、タスクを難しくする設計である(p.11)。
- 比較表(Figure 3)では、iOS 対応を含む 6 プラットフォーム全対応、クロスプラットフォーム、自作アプリ（Curated Apps）の 3 項目で √ が付くのは OS-Omni のみで、他のベンチマークはいずれも X である(p.9, Figure 3)。Figure 3 の OS-Omni は 300 タスク、18 アプリ／サイトと記載される。

### 手法

論文は学習手法を持たず、環境と評価プロトコルの設計が手法に当たる。

**タスク定義と最終状態評価**(p.8)

- 各タスクは、安定した ID、対象プラットフォーム、整形済みの指示文、任意の初期化、評価ロジック、記述属性を持つ。
- 成功は $R(\tau)=g(s_T)$ で定義する。$\tau=(o_0,a_0,\dots,o_T)$ は対話の軌跡、$s_T$ は最終環境状態、$g(\cdot)$ はタスク固有の評価器である。
- 各ステップでエージェントは指示と現在の観測 $o_t$ を受け取り、行動 $a_t$ を出す。行動はプラットフォームのコントローラが検証して実行する。
- クロスプラットフォームのタスクは単一画面方式である。Ubuntu または Windows のデスクトップに scrcpy で Android 端末を映し、エージェントはデスクトップのマウスとキーボードだけで両方を操作する。端末間のファイル受け渡しも同じ画面上で行う。
- エピソードは、agent が done または fail を出す、ステップ数か時間の上限に達する、その他の停止条件のいずれかで終わる。得点は参照軌跡との類似度ではなく最終状態で決まる。

**環境基盤と初期化**(p.8, p.22, p.28-29)

- 共有のオーケストレーション層とプラットフォーム別アダプタで構成する。コンテナ版と非コンテナ版の両方で展開できる。
- 初期化は汎用手順（古いプロセスの掃除、アセット準備、データ書き込み、アプリ起動、ウィンドウ配置）とアプリ固有手順（DB のシード、ローカルメール設定、モバイルのストレージ準備、サポート資産の導入、ローカルサービスへの接続）に分かれる。
- 状態リセットはプラットフォームごとに異なる。Linux はクリーンな VM スナップショットに戻し、Windows は golden VM ストレージを復元し、macOS は Tart の基準 VM からクローンし、iOS はシミュレータをクローンし、Android は ADB 経由で app とデバイスの状態をリセットする。
- 流れは、プラットフォームの基準状態を復元し、タスク固有データを展開し、最後に agent が見るアプリを配置する、の順である。
- タスクは空のアプリではなく、開いた文書、シード済みメールボックス、予定が入ったカレンダー、保存状態付きのモバイルアプリといった「途中の状態」から始まる。妨害用の成果物（distractor）も置く。
- 各ゲストは毎タスクの前に基準状態へ戻し、1 台のホストで複数ゲストを並列実行できる(p.22)。
- 以前のクロスプラットフォーム workflow（2 つのプラットフォームのエピソードを順に実行し、ホスト経由で成果物を渡す方式）は廃止され、単一画面方式に置き換えられた(p.22, p.35)。

**観測空間**(p.9, p.22-23)

- 観測モードは、スクリーンショットのみ、アクセシビリティツリーのみ、両方の併用の 3 種類をサポートする。主実験はすべてスクリーンショットのみで行う。理由は、全プラットフォームで取得でき、汎用エージェントに最も均一なインターフェースを与えるためで、視覚中心の CUA が増えている傾向にも合わせている。アクセシビリティツリーはプラットフォームやアプリごとに内容が欠けたり使えなかったりする。
- ターミナル出力は補助チャネルで、メイン実験には含めない。
- スクリーンショットは画面全体を毎ステップ取得し、マウスカーソルも含める。デスクトップの解像度は既定で 1920×1080（16:9）、モバイルは端末のネイティブ解像度である。VM の解像度を変更して、絶対ピクセル値の記憶を避ける研究もできる。
- アクセシビリティツリーは、Windows の UIA と MSAA、macOS の NSAccessibility / AX、Ubuntu の GNOME 向け ATSPI、Android の view-hierarchy ダンプ、iOS の XCUITest 要素ツリーを共通のノード・スキーマ（識別子、種別、表示テキスト、セレクタ、enabled / focused / active フラグ、画面上の矩形）に正規化する。論文はこれを特権的なオラクルではなく、診断と ablation 用のチャネルと位置づける。
- 軌跡の成果物（毎ステップのスクリーンショット、モデル応答、コントローラの状態、最終の評価出力）は事後検査用に記録するが、決定時に agent へは見せない。

**行動空間**(p.9-10, p.23-25)

- 2 層構造である。基本層は、ポインタ操作、キーボードショートカット、テキスト入力、スクロール、ドラッグ、タッチ系ジェスチャ、待機、終了判断 DONE と FAIL を含む、プラットフォーム非依存の層で、PyAutoGUI 流の意味論に従う。カスタム層は、各行動の意図を各エンドポイントで最も信頼できるネイティブ実装に対応づける。
- 例えば click は、Linux では PyAutoGUI のデスクトップイベント、Windows と macOS ではランタイム呼び出し、Android では ADB の tap、iOS では Appium / XCUITest の操作として実行される。
- 実装上は 2 種類の行動空間がある。デスクトップの主インターフェースである自由形式の PyAutoGUI と、全プラットフォームの runner が出す構造化スキーマである。PyAutoGUI は行動空間を記述するトークンが少なくて済み、OSWorld のベースラインと揃う。構造化スキーマは有限でパラメータ化されているため、ツール呼び出し API、制約付きデコーディング、強化学習型の学習に向く(p.23)。両者は同じエピソードライフサイクルと同じ最終状態評価器を共有するので、別のベンチマークではなく実験上の選択肢である。
- WAIT は UI が落ち着くまで待つ非終端行動で、ステップ予算を消費する(p.23)。
- PyAutoGUI の流儀では、agent はまず現在のスクリーンショットと直前の行動について短い振り返りを書き、次に 1 つの python コードブロックを返す。特別ブロックとして WAIT、FAIL、DONE も返せる。ゲスト側のサンドボックスは import pyautogui、import time、pyautogui の直接呼び出し、単純なループ、print だけを許し、os、subprocess、tkinter は import できない。pyautogui.screenshot() と pyautogui.locateCenterOnScreen は明示的に禁止される。これは「マウスとキーボードを動かす」ことを「ファイル編集やシェル実行」から切り分け、スクリーンショットのみの成功が別の自動化 API で水増しされないようにするためである(p.24)。
- 表現例として、Calc で B10 を click して `=SUM(B2:B9)` を typewrite し enter を押す 1 ステップが示されている(p.24)。

デスクトップ行動スキーマ（Ubuntu/Linux、Windows、macOS 共通）(p.25, Table 2):

| Action Type | Parameters | Note |
|---|---|---|
| TAP | target | 指定した要素または位置をクリックする |
| DOUBLE_TAP | target | 指定した要素または位置をダブルクリックする |
| RIGHT_CLICK | target | 指定した要素または位置を右クリックする |
| DRAG | from_target, to_target, duration_ms | 左ボタンを押したまま 1 つの位置から別の位置へドラッグする |
| SCROLL | direction, distance, target | 上・下・左・右にスクロールする。任意のアンカー target を持てる |
| TYPE_TEXT | text, target, clear_first | テキストを入力する。必要なら先に target 欄にフォーカスする |
| KEYBOARD | action, count | 1 つのキー（enter, escape, backspace, ...）を 1 回以上押す |
| HOTKEY | keys | キーボードショートカットを押す。例 [ctrl,c] |
| WAIT | ms | UI が落ち着くまで待つ |
| DONE | message | タスクが完了したと判断する |
| FAIL | message | タスクを実行できないと判断する |

モバイル行動スキーマ（A は Android、I は iOS で利用可）(p.37, Table 3):

| Action Type | Platform | Parameters | Note |
|---|---|---|---|
| TAP | A,I | target | 指定した要素または位置をタップする |
| DOUBLE_TAP | I | target | 指定した要素または位置をダブルタップする |
| LONG_PRESS | A,I | target, duration_ms | target を押し続ける |
| SWIPE | A | from_target, to_target, duration_ms | 1 つの位置から別の位置へスワイプする |
| DRAG | I | from, to, duration_ms | 1 つの要素・位置から別へドラッグする。例: 並べ替え |
| SCROLL | A,I | direction, distance, target, duration_ms | 画面または指定コンテナをスクロールする |
| TYPE_TEXT | A,I | text, target, clear_first | テキストを入力する。必要なら先に target 欄をタップする |
| KEYBOARD | A,I | action, count | キーボードまたはシステムキー（enter, back, home, escape, ...）を送る |
| CLIPBOARD | I | action, text | クリップボードの内容を設定・取得・貼り付けする |
| ALERT | I | action | システムのアラートやポップアップを承認または却下する |
| SYSTEM | I | action | システム操作（home, hideKeyboard） |
| LAUNCH_APP | A,I | name | パッケージまたはバンドル識別子でアプリを起動する |
| WAIT | A,I | ms | UI が落ち着くまで待つ |
| DONE | A,I | message | タスクが完了したと判断する |
| FAIL | A,I | message | タスクを実行できないと判断する |

構造化スキーマの pointing 行動の target は、絶対ピクセル座標 [x,y]、正規化座標 {"x":0.5,"y":0.5}、またはアクセシビリティツリーを agent に出す場合はそのノード識別子を受け付ける(p.24)。DONE と FAIL はエピソードを終了させ、WAIT は終了させない(p.25)。

**Open シリーズ（自作アプリ）**(p.10-11, p.27)

- 外部サービスに依存すると、アカウント・決済・実サービスの変動で再現性が崩れる。そこで 18 アプリを自作した。
- コントロール下のクロスプラットフォーム・アプリ 9 本は、OpenNote（社会的ノート共有。投稿・いいね・ブックマーク・コメント）、OpenShop（EC。カート・チェックアウト・レビュー）、OpenTwitter（SNS）、OpenBank（オンラインバンキング。送金・取引異議）、OpenDriver（配車。乗客側と運転手側の画面）、OpenTrip（航空券・ホテル予約）、OpenFood（フードデリバリー。クーポン・サポート）、OpenNavigation（経路計画・経由地・事故報告）、OpenPhotoEdit（画像編集・エクスポート）である。
- ソフトウェア・カバレッジの穴を埋める Web 版アプリ 9 本は Linux 環境でホストする。OpenDoc（文書編集）、OpenSheet（表計算）、OpenSlide（プレゼン）、OpenMail（メールと連絡先）、OpenFinance（個人財務・予算・ポートフォリオ）、OpenCode（コード編集・デバッグ・バージョン管理）、OpenBlender（3D シーン編集）、OpenWireshark（パケット解析）、OpenZotero（文献管理）である。
- 設計原則は次の 5 つ(p.27)。(1) 制御されたデータ: アカウント・商品・便とホテル・投稿・ノート・取引・文書は固定のシードから来て、レコード ID は実行間で安定する。(2) 決定的な時間: 日付に依存するアプリは固定の営業日で動く（例: OpenBank は 2026-06-01 を今日として扱う）。(3) 永続的で検査可能な状態: Web 版はブラウザストレージ、モバイル版は組み込み DB か JSON ストア、デスクトップ版は同梱のローカルサービスに状態を書き、評価器は最終画面から推測せずレコードを直接読む。(4) 業務イベント記録: 送信済みチェックアウト、投稿済みレビュー、作成済み送金などを追記し、評価器は現エピソードへの帰属と重複行動の検出に使う。順序が必要なのは指示文が明示した場合だけで、検索・ページを開く・タブ切り替えといった閲覧行動は指示が求めない限り要求も計数もされない。(5) ビルド間で 1 つのデータモデル: 9 本のクロスプラットフォーム・アプリはビルド間でデータモデルとシードを共有し、同種の workflow を異なるエンドポイントで出題・比較できる。
- 展開: Windows と macOS では VM イメージにデスクトップビルドを入れ、Android と iOS ではエミュレータ／シミュレータにモバイルビルドを入れる。9 本の Web 版アプリと複数のクロスプラットフォーム・アプリの Web ビルドは Ubuntu VM 内で配信し Chrome で開く。状態は Chrome の local storage にあり、harness が評価前にディスクへ書き出し、評価器が LevelDB リーダーで復号する。初期化は、アプリのストアをシードに戻し、タスク固有のレコード（既存の注文、既存レビュー、保存済みノート、シード済みメッセージ）を追加し、アプリを起動し、agent に制御を渡す前に開始状態を検証する(p.27)。
- Windows のタスクはユーザーによる Windows のライセンス認証が必要で、macOS と iOS のタスクは Apple のハードウェアが必要である(p.10)。

Open シリーズの v1 タスク数（プラットフォーム別、p.38, Table 4）:

| Application | Domain and main operations | Win | Linux | macOS | iOS | Android | Web | Total |
|---|---|---|---|---|---|---|---|---|
| OpenShop | E-commerce: search, product options, cart, checkout, order notes, reviews | 5 | 2 | 4 | 4 | 6 | 2 | 23 |
| OpenNote | Social note sharing: posting, liking, bookmarking, commenting, following, profile | 4 | - | 4 | 4 | 6 | 3 | 21 |
| OpenTwitter | Social networking: posts, replies, reposts, likes, saves, direct messages, profile | 4 | - | 4 | 4 | 6 | 2 | 20 |
| OpenBank | Online banking: recipients, transfers, bill payments, disputes, alerts, statements | 4 | - | 3 | 3 | 6 | 3 | 19 |
| OpenDriver | Ride-hailing with rider and driver interfaces: rides, documents, support tickets, payouts | 4 | - | 4 | 4 | 4 | 3 | 19 |
| OpenTrip | Flight and hotel booking: search, check-out, vouchers, reviews, rescheduling | 4 | - | 4 | 4 | 4 | 2 | 18 |
| OpenPhotoEdit | Image editing: adjustments, filters, calibrated exports | - | - | 4 | 4 | 4 | 3 | 15 |
| OpenFood | Food delivery: ordering, coupons, merchant and courier roles, customer support | 4 | - | - | - | 4 | 3 | 11 |
| OpenNavigation | Route planning: destinations, waypoints, travel modes, incident reports | 4 | - | - | - | 3 | 3 | 10 |
| OpenDoc | Document editing, comments, and export | - | - | - | - | - | 3 | 3 |
| OpenSheet | Spreadsheets: formulas, filters, and export | - | - | - | - | - | 3 | 3 |
| OpenSlide | Presentations: layouts, shapes, notes, comments, slide show | - | - | - | - | - | 2 | 2 |
| OpenMail | Email, attachments, and contact management | - | - | - | - | - | 3 | 3 |
| OpenFinance | Personal finance, budgeting, and portfolio management | - | - | - | - | - | 3 | 3 |
| OpenCode | Code editing, debugging, and version control | - | - | - | - | - | 3 | 3 |
| OpenBlender | 3D scene editing and animation | - | - | - | - | - | 3 | 3 |
| OpenWireshark | Network packet analysis | - | - | - | - | - | 2 | 2 |
| OpenZotero | Reference management | - | - | - | - | - | 2 | 2 |
| Total |  | 33 | 2 | 27 | 27 | 43 | 48 | 180 |

（表の上段 9 本が「Controlled cross-platform applications」、下段 9 本が「Web-based applications for software coverage gaps (served in the Ubuntu VM)」。クロスアプリのタスクは所属プラットフォームで数え、うち 3 タスクは OpenShop と Thunderbird Calendar の組合せ（Windows 1、Linux 2）(p.38, Table 4)。）

**タスク構成とアノテーション**(p.12-13)

- v1 は 300 の整形済み CUA タスクで、macOS・Windows・Ubuntu・iOS・Android・Web の各 48 タスクと、12 本のクロスプラットフォーム workflow から成る。Web タスクは Ubuntu VM 上の Chrome または Chromium で動く。クロスプラットフォーム workflow は 6 本が Ubuntu+Android、6 本が Windows+Android である(p.12)。
- 作成は計算機科学の大学院生 30 人が 2 か月で行い、アノテーションに約 2,400 人時、ダブルチェックにさらに 400 人時を要した(p.12)。
- 5 段階のパイプライン(p.12-13, Figure 4): (1) 経験に基づくタスク設計: 対象ソフトの実使用経験があるアノテータが、指示文・初期化手順・評価器を設計する。(2) 独立したタスクレビュー: 別のアノテータが実現可能性と曖昧さを確認する。(3) プラットフォーム間の難易度較正: 人間が必要とする操作ステップ数の見込みを比較し、プラットフォーム間の難易度差が大きいタスクは改訂する。(4) オラクル軌跡による実行検証: 初期化済み環境からオラクル軌跡を実行して、初期化器と評価器の両方を検証する。(5) 失敗状態テストと最終改訂: 代表的な失敗例で評価器が誤答を拒否することを確かめる。いずれかの段階で不合格のタスクは再検査で改訂するか、除外する。
- 全 300 タスクにオラクル仕様があり、カバレッジは 300/300 である。オラクル版は別のベンチマーク・タスクではなく、実現可能性・初期化器・ランタイム安定性・評価器動作の検査用の参照である(p.28, p.39, Table 5)。
- タスクは YAML 仕様（指示、初期化器、上限、メタデータ、評価器）で表す(p.28)。
- タスクの出典は、公式ドキュメント、アプリのチュートリアル、コミュニティ Q&A、ハウツー資料、一般的な生産性 workflow、制御アプリ、クロスアプリのシナリオで、初期状態を作れて最終結果を隠れた参照軌跡なしに評価できるものに限る(p.28)。
- 難易度を揃える際は、1 回の明白なクリックで済むのではなく、意味のある計画が要るように調整する(p.28)。

タスク分布(p.39, Table 5):

| Platform group | Tasks | Oracle coverage | Representative task families |
|---|---|---|---|
| Windows | 48 | 48/48 | Office editing, communication, shopping, diagrams, packet analysis, reference management, and development workflows |
| Ubuntu | 48 | 48/48 | Office editing, email and chat, finance, graphics, 3D editing, packet analysis, references, media, and file workflows |
| macOS | 48 | 48/48 | Text and code editing, office workflows, email and calendar tasks, references, media, graphics, and productivity applications |
| iOS | 48 | 48/48 | Notes, browsing, mail, calendar, reminders, contacts, finance, shopping, and mobile productivity workflows |
| Android | 48 | 48/48 | Mail, notes, chat, calendar, finance, shopping, file management, media management, contacts, and system utilities |
| Web | 48 | 48/48 | Browser-based workflows in Chrome or Chromium on the Ubuntu VM |
| Cross-device | 12 | 12/12 | Phone-to-desktop round trips: Markor on Android, LibreOffice on the Ubuntu or Windows desktop, results returned to the phone |
| Total | 300 | 300/300 | v1 task collection |

タスク分類(p.13, Figure 5。p.13 は PDF 原本の図を直読して件数を転記した): 主カテゴリは日常 138（46.0%）、専門業務 59（19.7%）、クロスアプリ 53（17.7%）、Web 50（16.7%）で、34 の二次カテゴリに分かれる(p.13)。各タスクはちょうど 1 つの主カテゴリに属し、クロスアプリが優先される。Web カテゴリには Web トラックの 48 タスクと iOS トラックの Safari 閲覧 2 タスクが含まれる(p.14)。

| 主カテゴリ | 二次カテゴリ: 件数 |
|---|---|
| Daily（138） | Social & Community: 36 / Transport & Travel: 33 / Shopping & Food: 26 / Mail, Chat & Contacts: 18 / Payments & Finance: 18 / Music & Playback: 4 / Habit Routines: 2 / Photo Organization: 1 |
| Professional（59） | Visual & Design: 20 / Scheduling & Tasks: 10 / 3D Authoring: 7 / Documents & Notes: 7 / Code & Config: 4 / Presentations: 4 / Sheets & Data: 4 / Research & References: 2 / Network Analysis: 1 |
| Cross-App（53） | Documents + Messaging: 12 / Phone + Office: 12 / Travel + Notes: 8 / Analysis + Office: 7 / Visual + Office: 4 / Banking + Notes: 3 / Office + Office: 3 / Shopping + Calendar: 3 / Browser + Docs: 1 |
| Web（50） | Shopping & Travel: 13 / Docs, Sheets & Slides: 8 / Mail & Social: 8 / Finance & Transactions: 6 / Visual & Design: 6 / Research & Analysis: 4 / Code Editing: 3 / Browsing & Bookmarks: 2 |

（p.13, Figure 5。各主カテゴリの二次件数の合計は 138、59、53、50 に一致する。Figure 6 は 6 プラットフォームが各 16%、クロスデバイスが 4% と示す(p.13, Figure 6)。）

**評価器の構成**(p.9, p.29-35)

- 各タスクは評価器とそのパラメータを宣言する。エージェント終了後に runner が最終環境状態に対して評価器を呼び、成功可否と、失敗メッセージ・抽出値・保存出力・ステップ数などの診断情報を構造化して記録する(p.9)。
- 評価器は Python クラスで、`evaluators.linux.OpenShop:OpenShopApiEvaluator` のような import パスで読み込まれる。全評価器が共通の BaseEvaluator を実装し、status・任意の message・開いたメタデータ辞書を含む EvalResult を返す。結果は PASS、FAIL、UNDETERMINED、ERROR のいずれかである。文脈には常にタスクパラメータ、ランタイムのコントローラ、最終観測が入る。デスクトップ runner は run ディレクトリと軌跡パスも渡す。Windows は主評価器が通った後に走る補助のファイル検査・PowerShell 検査も持つ(p.29)。
- 多くの評価器は 3 段階である。(1) getter が最終環境から証拠（保存ファイル、アプリ DB、プロファイルフォルダ、ローカルサービスの応答、UI ツリー、シミュレータコンテナ、デバイスのストレージパス）を取得する。(2) 取得物を構造化レコード（ワークブックのセル、文書の段落、図のラベル、メール、カレンダー予定、カート項目、予算取引、ブラウザのブックマーク）に正規化する。(3) タスク固有の述語で、構造化レコードを YAML の仕様と比較する(p.29-30)。失敗時は、足りない行、予期しないファイル、一致しない予定、観測されたカート内容などの具体的な不一致メッセージが残る(p.30)。
- 実行上限: 単一プラットフォームのタスクは limits.max_steps: 300、limits.step_timeout_seconds: 180。クロスデバイス workflow は 300〜650 ステップとステップ・タイムアウト 120 秒。ステップ・タイムアウトはエピソード全体の壁時計制限ではなく、1 回のモデル・行動ターンの上限で、固まった行動やツール呼び出しが実行を永久に止めるのを防ぐ。step_timeout_seconds を省略した場合は共有ローダが 120 秒にフォールバックする(p.29)。評価器は agent が DONE か FAIL を出した後、ステップ予算に達した後、その他の終端条件の後に呼ばれる(p.29)。
- 手動検証: 決定的評価器が許容できる結果をすべて表現できない曖昧なケースだけに使い、通常のモデル失敗を救済するためには使わない。審査者は保存された指示、スクリーンショット、行動トレース、最終成果物、評価器の診断を見て、手動で上書きした場合は受理した最終状態と自動検査が不十分だった理由を記録する(p.35)。
- 最終状態の信号の種類(p.39, Table 6):

| Signal | Access path | Examples |
|---|---|---|
| Office/text artifacts | Guest file retrieval; host-side parsers | XLSX, DOCX, PPTX, plain text |
| App stores and profiles | SQLite, JSON, XML, plist, profile files | mail, calendar, finance, Zotero |
| Controlled services | Local API or localStorage | OpenShop session, cart, order |
| Creative/analysis files | Project parsing and app scripts | GIMP, Blender, draw.io, Wireshark |
| Mobile state | ADB, device storage, simulator containers, UI state | notes, contacts, Safari, reminders |
| Cross-application state | Child evaluators plus transfer artifacts | attachments and follow-ups |

- プラットフォーム別の評価の例(p.30-34)。Linux の LibreOffice は保存済みのワークブック・文書・プレゼンを読み、セル・数式・シート順・フィルタ範囲、文書のテキスト・表・改ページ、スライド内容・遷移を比べる。Thunderbird は設定ファイル・フィルタ定義・SQLite 状態に加え、送信せず作成画面を開いたままにする場合は最終のアクセシビリティツリーを調べる。Actual Budget はローカルの予算ストアと SQLite を読み、金額の内部表現を許容しつつ口座・開始残高・カテゴリ・予算額・取引・振替ペアを探す。OpenShop はローカル API に問い合わせ、セッション・カート件数・商品 ID・数量・選択仕様・合計・住所ラベル・支払方法・注文メモを確認する。Blender は guest 側スクリプトでシーン属性を取り出す。GIMP はエクスポートされた画像の寸法・モード・ピクセル差を見る。draw.io は保存された図の XML を復号してページとセルのラベルを比べる。Windows は PowerShell スクリプトと openpyxl、python-docx、python-pptx 等の Python 検査を使い、必要に応じて強制保存する。macOS は Tart ゲストから成果物を取得して ZIP/XML 構造を解析し、Actual Budget は global-store.json から有効な db.sqlite を探して WAL/SHM を複製して問い合わせる。Android は K-9 Mail、Delta Chat、Fossify Calendar と Contacts、Tasks.org、Markor、Oinkoin（movements.db を ADB の root アクセスで取得）などを ADB 経由で調べる。iOS はシミュレータの Calendar.sqlitedb、AddressBook.sqlitedb、FSNotes のノート、Flow の ObjectBox 状態、Habit の DB、Safari の履歴・ブックマーク・タブを調べ、非同期の永続化による偽陰性を減らすため短くポーリングする。Web は Chrome、Edge、Firefox、Safari のセッション、フォーム送信、カート、注文、ブックマーク、タブ、履歴、ダウンロード、local storage、DB レコードを確認する。
- クロスアプリ評価器は途中の受け渡しだけでは報酬を与えず、必要なすべての宛先成果物とアプリ記録の最終状態を調べる(p.34)。クロスデバイス workflow では、agent が電話側の Markor でファイルを編集または作成し、同期クリップボードなどで自分でデスクトップに移し、LibreOffice で成果物を作り、デスクトップで計算した結果を Markor のノート、Tasks 項目、Calendar イベント、エクスポート済みファイルとして電話に戻す。評価器は電話側のソースファイル、戻されたレコード（期待したものがちょうどで、それ以外が無いこと）、電話上のコピーがデスクトップのファイルと一致すること、デスクトップの文書を確認する。agent が adb や scrcpy を呼び出す、または入力する行動はタスクを失敗にする(p.34)。子評価器の結果は別々に報告され、失敗を元アプリ、先アプリ、受け渡し段階のどれに帰属できるかが分かる(p.33)。

**エージェントと評価プロトコル**(p.14, p.35-36, p.46-47)

- 実行仕様がタスク一覧、モデル識別子、観測モード、行動モード、履歴ウィンドウを束ねる。モデルのエンドポイント、プロバイダ固有の識別子、認証変数、生成パラメータは共有のモデルレジストリ（リリースでは configs/models.yaml）で指定する。モデル選択はタスクの初期化・評価から独立する(p.35)。
- 既定では、現在のスクリーンショットと直近 3 ステップの対話・スクリーンショットを渡す(p.14, p.35)。
- プロンプトはタスクの指示、プラットフォーム固有の制御インターフェース、現在の観測、直近履歴で構成する。agent には、見える画面に行動を根拠づける、現在のスクリーンショットの座標系を使う、隠れたアプリ状態や評価器の内部を使わない、1 度に実行可能な行動を 1 つ返す、ことを指示する。行動の前に短い振り返りを出させる(p.35-36)。
- 各 OS 用のシステムプロンプト(p.41-45, Figures 8-12)は共通の構造を持つ。Ubuntu・Windows・macOS は PyAutoGUI 用で、`import pyautogui` と `import time` など許可リストを定め、locateCenterOnScreen と screenshot() を禁止する。複数行の場合は小さな sleep（例 0.5 秒）を入れ、各予測は完結したコード片とし、変数や関数を前のステップから共有できず、座標は現在のスクリーンショットから自分で指定する。Linux は明示的な指示がない限り Alt+F4 やウィンドウを閉じる操作を禁止し、macOS は Command-Q を禁止する。Windows は cmd.exe、PowerShell、pwsh、Windows Terminal、Win+R によるシェル起動をすべて禁止し、対象アプリ UI の内部で作業を完結させる。Android は adb コマンド（`input swipe`、`input keyevent` など）を 1 つのフェンス付きブロックで返し、ソフトキーボードのキーを個別にタップしなくてよく、ボタンは中心を狙う。iOS は正規化座標（例 {"x": 0.42, "y": 0.77}）または画素座標配列を使った JSON の行動を 1 つのフェンス付きブロックで返し、アクセシビリティのノード ID や隠れたツリー・メタデータは参照しない(p.41-45)。
- 応答は、実行されない短い振り返りと実行可能な行動ブロックの 2 部に解析され、振り返りは分析用に軌跡へ保存される。デスクトップの行動は制限付き PyAutoGUI 流サンドボックスか対応するデスクトップランタイムのコントローラで実行され、シェル、スクリーンショット API、画像位置検索 API、クリップボードのショートカット、アプリ内部のスクリプトは使えない。モバイルは ADB 経由の Android 制御か Appium/XCUITest 経由の iOS 制御に対応づけ、Web はブラウザとホストに応じたランタイムのバックエンドで行う。各行動の後、環境は UI が落ち着くのを待って次のスクリーンショットを取り、応答・行動・コントローラの状態・観測成果物を軌跡に追記する(p.46)。
- Set-of-Mark（SoM）は任意の視覚的な接地補助で、既定の観測ではない。SoM 実行は候補領域にマークを描き、マーク識別子を agent に見せる。これは「対象を局在化できない」のか「局在化の後に workflow を計画できない」のかを切り分けるのに使える。入力が変わるので、スクリーンショットのみの結果と混ぜず ablation として報告すべきとされる(p.46)。ただし本文に SoM の結果は無い。
- 結果報告の規約(p.46-47): クロスプラットフォームの結果表が有効になるのは、宣言されたタスク一覧、モデルレジストリ、観測プロトコル、行動モード、失敗の計上方針のもとで走らせた場合に限る。タスク失敗と、ランタイム設定・モデルサービスのエラー・評価器の例外による無効な実行を区別する。推奨する報告項目は、版（例 v1）、タスク数、成功率、無効実行率、成功タスクの平均ステップ数、タイムアウト率、観測モード、行動モード、実行仕様である。集計表は、スクリーンショットのみ、アクセシビリティツリーのみ、併用、SoM の設定を分け、視覚だけの実行とメタデータ付きの実行を同じ情報量として比べないようにする。人間研究にも同じ初期化器と最終状態評価器を使い、所要時間と曖昧さのメモを残し、VM 復元エラー、シミュレータのクラッシュ、アプリサービスの停止、評価器の例外といったインフラ失敗は人間対エージェントの比較から除き、ベンチマーク・システム失敗として別に報告する(p.47-48)。本論文の主表(Table 1)は成功率のみで、無効実行率・平均ステップ・タイムアウト率は掲載されていない。

**人間評価**(p.14, p.21)

- 基本的なソフト利用スキルを持つがタスクを事前に見ていないアノテータが評価し、各人間軌跡で対話ステップ数と壁時計の完了時間を記録し、プラットフォーム別に集計した(p.14)。人間の成功率は Table 1 の「Human Performance」行である。

### 実験設定

| 項目 | 設定 | 出典 |
|---|---|---|
| ベンチマーク | OS-Omni v1（300 タスク: 6 プラットフォーム各 48 + クロスプラットフォーム 12） | p.12 |
| 評価モデル数 | 9（GPT-6-Astra, Claude Opus 5.5, Gemini 4 Argon, GLM-5.3-753B, Kimi K3, Qwen 3.8 Max, Qwen 3.8 27B, Qwen 3.8 9B, DeepSeek V4.1 Flash） | p.4, p.14 |
| 観測モード | screenshot_only | p.40, Table 7 |
| 行動モード | 実行仕様が選ぶプラットフォーム固有コントローラ | p.40, Table 7 |
| 履歴ウィンドウ | 直近 3 ステップ | p.40, Table 7 |
| 最大ステップ | 単一プラットフォーム 300、クロスデバイス 300〜650 | p.40, Table 7 |
| ステップ・タイムアウト | 単一プラットフォーム 180 秒、クロスデバイス 120 秒 | p.40, Table 7 |
| デスクトップ解像度（既定） | 1920×1080 | p.22 |
| 人間の参照 | Table 1 の Human Performance 行。比較用に Micro-Avg. はタスク重み付き平均 | p.15, Table 1 |
| 比較基準（OSWorld） | 1 タスクあたり 15.0 ステップ、111.94 秒（中央値）。人間精度 72.36%。WebArena は 88% | p.3, p.21 |

論文は、各モデルのパラメータ数（GLM-5.3-753B と Kimi K3 2.8T 以外）、推論モード（思考の有無）、温度、API の提供元、計算資源、試行回数（seed）、実行環境の GPU について記載していない。Kimi K3 は本文では "Kimi K3"、Table 1 では "Kimi K3 2.8T" と表記される(p.4, p.15, Table 1)。Table 1 の Macro-Avg. は 7 列（6 プラットフォーム + クロスプラットフォーム）の単純平均、Micro-Avg. は 300 タスクの成功割合（単一プラットフォーム 288 + クロスプラットフォーム 12）である(p.15, Table 1)。

### 主結果

OS-Omni v1 のタスク成功率（%）(p.15, Table 1。pdftotext の抽出値と OCR 表を突き合わせ、一致を確認した)。各モデル列で最良は太字、次点は下線と原文にあるが、OCR からは強調の位置を復元できなかったため強調は転記しない:

| Model/Agent | Windows | Linux | macOS | iOS | Android | Web | Cross-Platform | Macro-Avg. | Micro-Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Human Performance | 78.4 | 74.6 | 79.8 | 75.2 | 72.6 | 76.9 | 83.3 | 77.3 | 76.5 |
| GPT-6-Astra | 66.7 | 89.6 | 50.0 | 33.3 | 77.1 | 87.5 | 58.3 | 66.1 | 67.0 |
| Claude Opus 5.5 | 62.5 | 85.4 | 54.2 | 41.7 | 81.3 | 70.8 | 83.3 | 68.5 | 66.7 |
| Gemini 4 Argon | 58.3 | 95.8 | 39.6 | 18.8 | 66.7 | 81.3 | 50.0 | 58.6 | 59.7 |
| DeepSeek V4.1 Flash | 22.9 | 62.5 | 16.7 | 12.5 | 41.7 | 22.9 | 33.3 | 30.4 | 30.0 |
| GLM-5.3-753B | 6.3 | 68.8 | 8.3 | 10.4 | 8.3 | 45.8 | 16.7 | 23.5 | 24.3 |
| Kimi K3 2.8T | 20.8 | 50.0 | 4.2 | 12.5 | 16.7 | 25.0 | 25.0 | 22.0 | 21.7 |
| Qwen 3.8 Max | 6.3 | 6.3 | 4.2 | 12.5 | 31.3 | 6.3 | 25.0 | 13.1 | 11.7 |
| Qwen 3.8 27B | 0.0 | 0.0 | 2.1 | 6.3 | 0.0 | 0.0 | 0.0 | 1.2 | 1.3 |
| Qwen 3.8 9B | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

本文が述べる主結果(p.14-16):

- 最強の agent でも人間を下回り、大半のモデルは大きく遅れる。Claude Opus 5.5 が Macro-Avg. 68.5% で最良で、人間平均 77.3% より 8.8 ポイント低い。次が GPT-6-Astra の 66.1% と Gemini 4 Argon の 58.6% である(p.14, p.15, Table 1)。
- Micro-Avg. では全タスクを等しく重み付けするため、GPT-6-Astra（67.0%）と Claude Opus 5.5（66.7%）がほぼ同点で、解決タスク数は 201 と 200 である。Macro-Avg. は 12 本のクロスプラットフォーム workflow に、48 タスクの各プラットフォームと同じ重みを与える。その 12 本で Claude Opus 5.5 は 3 タスク多く解いている(p.15)。
- 残りのモデルは大きく遅れる。DeepSeek V4.1 Flash が 30.4%、Qwen 3.8 Max が 13.1%、Qwen 3.8 27B と 9B はほとんど解けない（1.2% と 0.0%）(p.15, Table 1)。
- 人間はプラットフォーム間で一貫している（72.6〜83.3%）が、agent は OS によって大きく変わる。Gemini 4 Argon は Linux で 95.8%、iOS で 18.8%。Claude Opus 5.5 は Linux の 85.4% から iOS の 41.7% まで動く。Linux では上位 3 モデルすべてが人間の成功率 74.6% を超えるが、iOS と macOS では最良モデルが人間より 33.5 ポイント・25.6 ポイント低い(p.15, Table 1)。
- 著者らは、問題は特定のプラットフォームで良い成績を出すことだけでなく、すべてのプラットフォームで一貫して成功することだ、と解釈する(p.15)。

クロスプラットフォーム workflow の列(p.16, Table 1):

- Claude Opus 5.5 は人間の成功率 83.3% に並ぶ。GPT-6-Astra は 58.3%、Gemini 4 は 50.0% で、それぞれ 6 つの単一プラットフォームの平均を下回る。Qwen 3.8 27B と 9B は 1 本も解けない。
- 順位も入れ替わる。Qwen 3.8 Max（25.0%）と DeepSeek V4.1 Flash（33.3%）は、この分割の方が大半の単一プラットフォームより高い。ただし 12 本しかないので、1 タスクで成功率が 8.3 ポイント動く。著者は、差を慎重に読むべきとする(p.16)。
- 著者の解釈は、クロスプラットフォーム CUA は単に大きなタスク集合ではなく、異なる UI 慣習と入力プリミティブを含む別の汎化問題だ、というものである(p.16)。

人間の作業量(p.21, Appendix A、Figure 7 は p.21 の図を直読):

| プラットフォーム | 人間の平均完了時間（秒、Figure 7a） | 人間の平均ステップ数(Figure 7b) |
|---|---|---|
| Windows | 207.8 | 70.6 |
| Linux | 211.9 | 59.5 |
| macOS | 165.4 | 89.4 |
| iOS | 212.8 | 72.5 |
| Android | 207.0 | 45.6 |
| OSWorld（参照） | 111.9（中央値） | 15.0 |

（p.21, Figure 7。図中の値は pdftotext のテキストレイヤーで取得し、ページ画像で棒との対応を確認した。本文の値は、5 プラットフォーム平均 67.54 ステップ・200.97 秒、macOS 165.41 秒と 89.43 ステップ、Android 45.63 ステップ・207.00 秒、他は 207.00〜212.79 秒の範囲(p.21)。）

- 5 プラットフォーム平均の 200.97 秒は OSWorld 中央値 111.94 秒の 1.80 倍である。最速の macOS（165.41 秒）でも 1.48 倍、iOS・Linux・Windows・Android は 207.00〜212.79 秒で 1.85〜1.90 倍である(p.21)。
- 作業量は行動数だけでは決まらない。Android は人間のステップが最少（45.63）でも 207.00 秒かかり、macOS はステップが最多（89.43）でも OS-Omni のプラットフォームのなかで所要時間が最短である。人間の労力は、プラットフォーム固有のフィードバック遅延、アプリ起動とナビゲーションのコスト、ファイルや状態の確認、永続成果物の検証に左右される、と著者は述べる(p.21)。
- OSWorld は人間精度 72.36%、WebArena は 88% で、実行可能なデスクトップのタスクは Web だけのタスクより既に難しい、という論拠を挙げる(p.21)。

### Ablation・分析

論文に、要素ごとの寄与を測る定量的な ablation（観測モード別、SoM 有無別、履歴長別、行動空間別、ステップ上限別など）は無い。観測モード（アクセシビリティツリー、併用）と SoM は環境がサポートする旨と、報告時は別集計にすべきという方針だけが書かれている(p.9, p.22, p.46-47)。定性的な分析は次のとおり。

**クロスアプリ workflow は単一アプリ命令より難しい**(p.15-16): 第 2 の難しさとして、ウィンドウ切替をまたいで情報を保持し、各副目標をどのアプリが担うかを識別し、止まる前にすべての宛先の状態を更新する必要がある。失敗も質的に異なり、エージェントは見た目に妥当な途中の行動を完了するが、カレンダー予定やフォローアップのメッセージが欠けたり不整合だったりして最終評価器で落ちる。

**クロスプラットフォーム workflow が最強モデルを他から分ける**(p.16): v1 の workflow では、Android 端末でファイルを編集または作成し、自分でデスクトップへ移し、LibreOffice で成果物を作り、デスクトップで計算した結果を端末へ戻す。

**エラー分析**(p.16): 軌跡を調べて、最も多い失敗を 4 群に分類している。(1) 視覚的接地の誤り: 近くのコントロールをクリックする、密な文書や図のインターフェースを誤読する。(2) 状態追跡の誤り: アプリ間でコピーした情報を失う、必要な宛先ファイルを忘れる。(3) 永続化の誤り: 画面は正しく見えるが、耐久的な最終状態が評価器の期待する形式で保存・確定されていない。(4) プラットフォームとタイミングの誤り: モーダル・ダイアログ、遅れるアプリ読み込み、確認ステップの欠落。これが、スクリーンショットのみの agent がもっともらしい軌跡を出してもタスクに失敗する理由だとする。

失敗の分類表（付録 E.2、p.48, Table 8。スクリーンショットのみの実行）:

| Failure type | Typical symptom | Where it is especially visible |
|---|---|---|
| Visual grounding | Selects a neighboring button, wrong cell, hidden tab, or stale menu item | Dense office files, diagrams, packet views, mobile settings |
| Semantic interpretation | Misreads visible text, UI labels, document content, or task-relevant state | Forms, calendars, references, packet views, canvas-heavy apps |
| Long-horizon state tracking | Forgets copied values, loses schedule details, or repeats a completed subgoal | Multi-app desktop tasks; Android and iOS coordination tasks |
| Persistence | Performs the visible edit but fails to save, export, send, or confirm it | Office suites, image editors, mail clients, notes, shopping carts |
| Timing or modal handling | Acts before loading finishes, ignores a permission prompt, or types into a dialog | Mobile apps, browser tasks, app launches, restored desktop sessions |
| Input or tool syntax | Enters text in the wrong field, hits keyboard occlusion, or uses a platform-specific shortcut incorrectly | Android, iOS, macOS, and Windows text-entry tasks |
| Transfer | Produces an incomplete source artifact or consumes the wrong transferred object | Cross-platform workflows |
| Benchmark system | Initializer drift, runtime failure, or evaluator mismatch prevents a clean judgment | Reported separately from model failure |

(p.48, Table 8。この表は失敗の種類の定義であり、各種類の件数や割合は示されていない。)

**付録 E の定性分析**(p.47-48): 保存された軌跡、ランタイムのメタデータ、最終成果物に基づく。各検査対象の実行は、プラットフォーム、タスク ID、モデル、観測モード、行動モード、エピソード状態、評価器結果、軌跡が妥当な解から最初に外れたステップを記録する。成功したエピソードに共通するのは、アプリ遷移をまたいでユーザー目標を保つこと、現在の観測に行動を根拠づけること、対象成果物やアプリ記録を検証可能な保存状態で残すことの 3 点である。失敗は最終評価器の前に分岐することが多い（隣のコントロールのクリック、モーダルの見落とし、誤ったフィールドへの入力、受け渡した情報の喪失、見た目はもっともらしいが不完全な状態での停止）。人間と agent の難しさは乖離しうる。人間は小さな UI の違い、隠れた保存状態、モーダルに強いが、繰り返しのデータ入力は遅いことがある。agent はインターフェースが視覚的に単純で目標状態が明示的なときは効率的だが、密なレイアウト、長期記憶の要件、プラットフォーム固有のショートカット、保存・エクスポートの確認に依存するタスクでは脆い(p.47-48)。モデル比較は逸話的なタスク結果ではなく失敗機構ごとに整理すべきとし、例として、2 つの VLM が表計算で失敗しても、一方は画面を読み誤り、他方は正しいセルを特定した後に編集の永続化に失敗する、というように分けることを挙げる。アクセシビリティ・メタデータを使うテキスト指向モデルは、ラベル付きフォームでは良いが、キャンバス中心の画像・図のタスクで失敗しうる、とも述べる(p.48)。SoM は離散的な視覚マークを扱えるモデルでは局在化を改善しうるが、雑然さを増やしたり、意味的に関係のないマーク領域へ偏らせたりもしうる、とされる(p.48)。

**エンドポイント別のエラー事例**(p.48, p.72-77, Figures 36-41): Ubuntu/Linux、Windows、macOS、Android、iOS、Web の代表的な失敗事例が図として掲載されているが、本文の説明は「異なる失敗機構を示すものを選んだ」にとどまり、図の中身は OCR に無い。結論では、OpenBank で agent が同じ送金を 2 度送信した例、OpenTrip で確認済みの予約を 5 件作る際に 1 件を重複させて 1 件を落とした例が挙げられている(p.17)。

**タスク例**（付録 C.8、p.49-71, Figures 13-35）: 画像中心の図で、本文の OCR には断片的な指示文しか残らない。読み取れた範囲では次のとおり。Linux-Actual Budget は、予算ファイルが無ければ `Bench Household Budget` というローカル予算を作成し、作成した口座にまたがる 12 件の支払取引を入れ、12 件の振替がすべて記録されるまで終了しない。Linux-Blender は、準備済みの製品ステージ・シーンで、レンダーエンジンを EEVEE、出力解像度を 1800×1000（100% スケール）に設定する。Linux-Thunderbird Calendar は、Home カレンダーの 2026 年 5 月 1 日 16:30〜17:00 に "Bench Coffee Cart Review" という予定を作り、該当週を表示したまま Thunderbird を開いておく。Linux-Zotero は、22 個のコレクションを作り、手動の文献項目・タグ・ノート・受け渡しファイルを整える。Linux-Gedit は `notes/launch-note.txt` の 1 行目を `Launch note draft` から `Launch note final` に変え、保存する。Windows-Spotube は、Marketplace Region を Canada (CA) にし、Endless Playback をオフにして、メタデータ・プロバイダ／プラグインのページで止める。Windows-Thunderbird は、ニックネーム hello2026 で連絡先を作り、メールアドレスを入力せずニックネームだけで宛先を指定して、件名 "Morning"、本文 "Good Morning" のメールを送る。Windows-Zotero は DOI 10.1038/nature14539 を "Add Item by Identifier" で追加する。Windows-Actual Budget は、初期残高 $5,000 の "Checking Account" を作る。Windows-Blender は、デフォルトの立方体を "MarkerCube" と改名し、位置を X = 2, Y = -1, Z = 1 にして保存する。Windows-Calc は、A2 を固定点として先頭行を固定し、オートフィルタを有効にして保存する。Windows-Calendar は、翌日 14:00 から 1 時間の "Team Meeting" を作る。Windows-Wireshark は、display filter を http にして、表示中のパケットを http_only.pcapng に保存する。Windows-VS Code は、設定 JSON でミニマップを無効にし、Auto Save を afterDelay にする。macOS-LibreOffice Calc は B7 に数量合計、D7 に金額合計を入れて保存する。macOS-Thunderbird Calendar は、毎週月曜 9:00 から 1 時間の "Weekly Standup" を繰り返し予定として作る。macOS-Thunderbird Mail は、件名・本文の冒頭が似た 3 通を指定の順に 1 通ずつ送り、再送しない(p.49-67)。macOS-Delta Chat(p.64)は、会話から値を取り出して Ops Sprint 宛てのエスカレーション更新を送るタスクで、メッセージは指示中のテンプレートに沿って埋める。macOS-draw.io（release_board_refresh）、macOS-OpenShop、Android と iOS のタスク例(p.68-71)は、図の中身が OCR 対象外で指示文を判読できなかった。

### 制約・限界・失敗ケース

論文自身が述べる限界と、記載から読み取れる範囲を分けて列挙する。

論文自身が明示するもの:

- 12 本のクロスプラットフォーム workflow は少数で、1 タスクで成功率が 8.3 ポイント動くため、そこでの差やランキングの入れ替わりは慎重に読むべき、と著者が述べる(p.16)。
- Windows のタスクはユーザーによる認証が必要で、macOS と iOS のタスクは Apple のハードウェアが必要であり、再現には制約がある(p.10)。
- 主実験はスクリーンショットのみで、アクセシビリティツリー、併用、SoM は将来の研究のために環境がサポートするが、本論文では報告されていない(p.9, p.46)。
- 現行の agent は、視覚的に明示的な短期タスクは一部解けるが、長期計画、正確な GUI 接地、状態追跡、最終状態の永続化の頑健さを欠く、と結論づける(p.15)。
- 失敗例として、OpenBank での同一送金の二重送信、OpenTrip での 5 件の確認済み予約のうち 1 件の重複と 1 件の欠落が挙がる(p.17)。

記載から読み取れる範囲の留意点（論文が限界として明示していないもの。推測を含む）:

- モデルの設定（推論モードの有無、温度、試行回数、API 提供元、エージェントのフレームワーク）が主文・付録の範囲で示されておらず、同じ screenshot-only のプロンプトと PyAutoGUI 等の行動形式で 9 モデルを比較した結果である。形式への適応や CUA 向けの事後学習の有無が成績差にどの程度影響したかは本論文からは分からない（推測）。
- 特に Qwen 3.8 27B と 9B がほぼ 0% である理由（接地能力の不足か、行動形式の不一致か、ステップ上限での打ち切りか）は、失敗内訳が示されておらず切り分けられない。Table 8 の失敗分類も件数を含まない。
- 付録 D.5 が推奨する報告項目（無効実行率、成功タスクの平均ステップ数、タイムアウト率）は、本文の Table 1 に載っていない。付録 E.5 の SoM 分析も結果数値がない。
- 人間の成功率の算出方法（人数、各タスクの試行回数、時間制限）の詳細は本文に記載がない。Table 1 の脚注は、人間の Micro-Avg. を各列の成功率のタスク重み付き平均と説明するだけである(p.15, Table 1)。
- 抄録の「iOS と macOS で人間を 25 ポイント以上下回る」は、最良モデルについての比較である(p.1, p.15)。Table 1 から、上位 3 モデルの iOS はすべて人間の 75.2% を 33.5 ポイント以上下回る一方、macOS は Claude Opus 5.5 が 25.6 ポイント差で、GPT-6-Astra と Gemini 4 Argon はそれ以上に低い。
- Figure 3 は OS-Omni の #Apps/Sites を 18 と記載するが、Open シリーズの自作アプリ数も 18 であり、実際に Thunderbird や LibreOffice など実アプリも使うタスク（付録 C.7）との関係は本文からは確定できない(p.9, p.26)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| タスク数 | 300 | v1。6 プラットフォーム各 48 + クロスプラットフォーム 12 | p.12 |
| 人間の平均ステップ数 | 67.54 | OS-Omni タスク（5 プラットフォーム平均） | p.21 |
| OSWorld の参照ステップ数 | 15.0 | 人間 | p.3 |
| 人間の平均所要時間 | 200.97 秒 | OS-Omni | p.3, p.21 |
| OSWorld の参照所要時間 | 111.94 秒 | 中央値 | p.3, p.21 |
| 最良モデルの Macro-Avg. | 68.5% | Claude Opus 5.5 | p.15, Table 1 |
| 人間の Macro-Avg. | 77.3% | 人間参照 | p.15, Table 1 |
| 人間との差 | 8.8 ポイント | 77.3 − 68.5 | p.15 |
| GPT-6-Astra の Macro-Avg. | 66.1% | v1 | p.15, Table 1 |
| Gemini 4 Argon の Macro-Avg. | 58.6% | v1 | p.15, Table 1 |
| DeepSeek V4.1 Flash の Macro-Avg. | 30.4% | v1 | p.15, Table 1 |
| GLM-5.3-753B の Macro-Avg. | 23.5% | v1 | p.15, Table 1 |
| Kimi K3 2.8T の Macro-Avg. | 22.0% | v1 | p.15, Table 1 |
| Qwen 3.8 Max の Macro-Avg. | 13.1% | v1 | p.15, Table 1 |
| Qwen 3.8 27B の Macro-Avg. | 1.2% | v1 | p.15, Table 1 |
| Qwen 3.8 9B の Macro-Avg. | 0.0% | v1 | p.15, Table 1 |
| Micro-Avg.（GPT-6-Astra / Claude Opus 5.5） | 67.0% / 66.7% | 解決数 201 / 200 | p.15, Table 1 |
| Linux の Gemini 4 Argon | 95.8% | 人間は 74.6% | p.15, Table 1 |
| iOS の Gemini 4 Argon | 18.8% | 人間は 75.2% | p.15, Table 1 |
| iOS の最良モデル（Claude Opus 5.5） | 41.7% | 人間より 33.5 ポイント低い | p.15, Table 1 |
| macOS の最良モデル（Claude Opus 5.5） | 54.2% | 人間より 25.6 ポイント低い | p.15, Table 1 |
| クロスプラットフォームの Claude Opus 5.5 | 83.3% | 人間と同じ | p.15, Table 1 |
| DeepSeek V4.1 Flash の Linux | 62.5% | 単一プラットフォームで最良 | p.15, Table 1 |
| GLM-5.3-753B の Linux | 68.8% | Windows は 6.3%、Android は 8.3% | p.15, Table 1 |
| Open アプリ使用タスク | 180 / 300（60.0%） | 18 の自作アプリ | p.10 |
| アノテーション作業量 | 約 2,400 人時 + 検査 400 人時 | 大学院生 30 人、2 か月 | p.12 |
| 日常 / 専門 / クロスアプリ / Web | 138 / 59 / 53 / 50 | 主カテゴリ（46.0 / 19.7 / 17.7 / 16.7%） | p.13, Figure 5 |
| macOS の人間の完了時間 | 165.41 秒 | OSWorld 比 1.48 倍 | p.21 |

## 未収録数値と理由

- 参考文献 [1]〜[31] の年号・ページ番号・arXiv ID、著者・所属の一覧、助成番号（T41-517/25-N）は、研究内容の数値ではないため収録しない。
- 付録 C.1 の StatCounter 統計（デスクトップの Windows 60.8%、macOS 14.76%、Linux 3.16%、ChromeOS 1.62%、モバイルの Android 67.46%、iOS 32.27%）はプラットフォーム選定の背景数値で、論文の結果ではないため本文には載せず、ここに値のみ記録する(p.25-26)。
- check_coverage.py の未収録候補（2.3、2.4、3.1、3.3〜3.7、4.3、2.2 の 10 件）はすべて目次(p.6)と節番号(p.9)の節番号表記で、研究内容の数値ではないため収録しない。
- 付録 B の画面解像度 1920×1080 は実験設定として本文に収録済み。
- Figure 4・Figure 13〜41 の図中のスクリーンショット内の文字・数値（日付、金額、座標など）は OCR 対象外の画像で、タスク例として判読できた指示文のみ転記した。判読不能の図中の値は収録していない。
- p.13 の Figure 5 は 34 の二次カテゴリの件数を全て転記した。Figure 6 の円グラフの割合（16%、4%）も本文に収録済み。
- Table 4 の 18 アプリのプラットフォーム別内訳は全行を転記した。

## What it changes in the wiki

- **中華系モデルの CUA 能力の位置づけ（更新候補）**: 同じ screenshot-only・同一プロンプトの条件で、DeepSeek V4.1 Flash（30.4%）、GLM-5.3-753B（23.5%）、Kimi K3 2.8T（22.0%）、Qwen 3.8 Max（13.1%）は、フロンティア 3 モデル（58.6〜68.5%）に大きく及ばず、Qwen 3.8 27B と 9B はほぼ 0%(p.15, Table 1)。各モデルの entities ページに「OS-Omni v1 の CUA 成績」を追記できる。ただしモデルの推論設定が論文に無く、プロンプト形式への適応度も不明なため、能力の序列ではなく「この条件での成績」と書く。
- **プラットフォーム偏りの観察**: GLM-5.3-753B は Linux 68.8%・Web 45.8% に対し Windows 6.3%・Android 8.3%、DeepSeek V4.1 Flash は Linux 62.5% に対し iOS 12.5%・macOS 16.7% と、Linux 偏重が大きい(p.15, Table 1)。Linux 向けの学習データの比重が大きい可能性は推測に過ぎず、論文は原因を調べていない。
- **ベンチマーク概念**: CUA / GUI エージェント評価の概念ページ（OSWorld 系）に、最終状態評価・ライブ版管理・自作アプリによる再現性確保という設計を追加できる。OSWorld（人間 72.36%・15.0 ステップ）との比較数値も追記候補(p.21)。
- **学習への含意**: 構造化行動スキーマが「制約付きデコーディングと強化学習型の学習に向く」と明記され(p.23)、環境は「対話型のエージェント学習」にも使えると位置づけられている(p.8)。agentic RL の環境基盤として参照できるが、本論文自体に学習結果はない。
- **未確認事項**: 評価モデルの推論モードや提供元が不明なので、wiki へ数値を書くときは「報告された値」と明示し、他ベンチマーク（OSWorld 等）の同モデル値と並べて比較しない。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]
- [[wiki/concepts/gui-agent]]
- [[wiki/concepts/dynamic-benchmark]]
- [[wiki/concepts/benchmark-contamination]]
- [[wiki/concepts/domain-agent-benchmarks]]

> Full text: [[raw/papers/OS_Omni_Benchmarking_Generalist_Computer_Using_Agents_on_Long_Horizon_Workflows_Across_Platforms]]
