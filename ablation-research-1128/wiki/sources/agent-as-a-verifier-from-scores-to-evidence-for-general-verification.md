---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Agent_as_a_Verifier_From_Scores_to_Evidence_for_General_Verification.pdf
sidecar: raw/papers/Agent_as_a_Verifier_From_Scores_to_Evidence_for_General_Verification.md
tags: [paper, verification, agent, test-time-scaling, reward-hacking, llm-as-a-judge]
confidence: high
---

# Agent-as-a-Verifier: From Scores to Evidence for General Verification

## Citation

- **タイトル**: Agent-as-a-Verifier: From Scores to Evidence for General Verification
- **著者**: Yuxuan Sun, Hao (Mark) Chen, Hongxiang Fan（Imperial College London）ほか Nagarajan Natarajan, Sushrut Karmalkar, Niranjani Prasad, Amit Sharma（Microsoft Research）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（venue の記載は本文に確認できなかった）
- **arXiv**: 2611.34132
- **URL**: https://arxiv.org/abs/2611.34132
- **コード**: github.com/sunyxedu/General-Verifier (p.1)
- **OCR 方式と補正**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]、レイアウトモード）で取得。要直読の p.3（Figure 1 の図内数値）と p.8（Table 2・反例行列）、および主結果の p.7（Table 1）を PDF 原本のページ画像と pdftotext で突き合わせ、OCR の値と一致することを確認した（補正箇所なし）。図中の分布の棒の高さなど、キャプション以外の値は読み取っていない。

## Summary

エージェントの実行結果（トレース）に対し、スカラーのスコアではなく「証拠付きの証明書（certificate）」を作って検証する枠組み Agent-as-a-Verifier を提案する。6 つの役割に分離した LLM（extractor / compiler / critic / oracle / executor / judger）を、決定論的な orchestrator が管理し、主張の DAG、検査義務（obligation）、再生可能な証拠、fail-closed な畳み込みで verdict を決める (p.3, p.4)。Terminal-Bench 2.1 の best-of-5 選択では、混在プール 36 問のうち 30/36 を正解選択し、同じモデル（gpt-5.6-luna）の LLM-as-a-Verifier（テキスト採点）の 24/36 を 6 問上回った。全 89 問では 80/89 対 74/89 (p.7, Table 1)。エージェントのループ内で使うと、FrontierMath 8→11/12、Terminal-Bench 2.1 63→73/87、CyberGym 37→45/50 に改善した (p.8, Table 2)。ベンチマーク評価を欺く reward-hacking 解（largest-eigenval）を反例付きで REFUTED と判定した事例も示す (p.8)。限界として、評価は 1 ベンチマーク・1 候補プール・1 検証モデルで、ループ内では実時間が約 1 桁増える (p.9)。

## Key claims

### 何が新しいか（核心）

- 検証を「スカラー採点」ではなく「証明書の構築」として捉え直した。役割分離した LLM が、形式・記号・実行可能な検査を、明示的な主張・義務・証拠の出所・棄権の下で提案・実行・監査する、ハイブリッドなエージェント記号インターフェースを定義する (p.2)。
- ロールアウトを digest で束縛したイベント台帳に取り込み、verdict を知らない状態で claim DAG を抽出し、最終タスク契約（acceptance contract）を候補の自己申告を見ずに独立にコンパイルし、検査の提案・実行・証拠監査を別の役割に分ける (p.2)。
- 証明書の順位は verdict と契約カバレッジによる辞書式比較で決まり、タスク固有の検証器学習も重みの調整も要らない (p.2, p.6)。
- 動機は Figure 1 の観察。LLM-as-a-Verifier のスコアは狭い範囲に集中し、上位 2 候補の差も小さいので、何を検査したかも証拠も残らない (p.3)。個々の要素（FActScore/FacTool の主張分解、Agent-as-a-Judge の作業空間検査、グラフ検証、形式検証）は新規ではなく、著者は「通常のエージェント実行に対し、主張抽出・最終要件の独立導出・検査実行・証拠のレビューと保存・信頼できる検査がないときの『未検証』報告」を 1 つの検証器にまとめた点を研究対象としている (p.3)。
- 著者はこれを end-to-end の証明システムとは位置づけていない。意味的なコンパイルと証拠監査は依然モデル依存である (p.2)。

### 手法

**全体像と権限分離** (p.3, p.4)

- 生成フェーズで各候補の記録と納品環境を検証開始前に収集する。検証は「権限の分離」で組織され、決定論的な orchestrator が 6 つのステートレスな LLM 役割を調整し、検証状態を単独で保有し、プロトコルを強制し、すべての verdict を計算する。LLM 役割は何を主張・検査・実行すべきかを提案し、結果の証拠を監査できるが、合格の verdict を直接与えることはできない (p.3, p.4)。
- 3 段階: (i) extractor が候補を主張のグラフにし、obligation compiler が各主張を必要な検査にし、decomposition critic がその検査に異議を唱える（3.2）。(ii) 各検査について oracle が手順を提案し、executor が実行し、judger が結果を監査する（3.3）。(iii) orchestrator が監査済み証拠を verdict と順位に畳み込む（3.4）(p.4)。
- 情報は役割間で意図的に非対称にしてある。extractor は検査結果を見ない。最終タスク契約の compiler は候補自身の説明を見ない。役割間でやり取りするのはスキーマ検証済みオブジェクトだけで、共有の会話状態はない。クラッシュ、不正な出力、検査不能、監査失敗は正の証拠にならない (p.4)。

**入力と証明書 (3.1)** (p.4)

- 完了した候補を X = (q, R, y, W, W0) と書く。q はタスク、R は実行記録、y は最終回答、W は納品されたワークスペース、W0 は任意の実行前スナップショット。検証は能動的で、検査は捕捉環境内のファイルを調べたりプログラムを実行したりできる。
- 検証器は証明書 Γ = V(X) = (G, O, E, v★) を返す（式 1）。G は主張グラフ、O は各主張に必要な検査、E は検査のレビュー済み証拠、v★ は納品結果の verdict。証明書は監査可能なレポートを兼ねる。

**主張グラフと義務 (3.2)** (p.4, p.5)

- 候補を DAG G = (C, D, c★) = Extract(q, R, y) に書き換える（式 2）。C = C_A ∪ C_E ∪ {c★}。辺 (c'→c) は c の論拠が c' に依存することを表す。
- Effect 主張 C_E は R から機械的に生成する。各 effect は記録された 1 つのツール呼び出しとその結果への参照（event, tool, digest）で、「何が起きたか」の主張はエージェントの要約ではなく記録に束縛される。
- read-only の extractor は assertion C_A（効果を前提に引ける原子的で反証可能な文）と、納品結果である最終主張 c★ を加える。検査より前に走るので、証拠が評価対象を変えることはない。
- 義務は 3 つ組 o = (φ_o, β_o, σ_o)。φ_o は検査可能な条件、β_o ∈ {record ≺ world} はそれを決着させうる最小の証拠基盤（world は納品状態に対する確認、record は R の記録されたツール呼び出しだけで示されるもの）、σ_o ∈ {must, should} は受け入れがその条件に依存するかを示す重大度。
- 各主張に、∧φ_o ⇒ c を満たすことを意図した義務集合 O(c) を与える（式 3）。assertion は Plan(q, c, G; R, W)、effect は Match(c, R)、最終主張は Contract(q, W0)。Plan は候補の論拠の 1 ステップを検査し、グラフ・記録・ワークスペースを参照してよい。Match は、c が参照する digest が R の対応するツール呼び出しから再計算した digest と一致するという単一の record 義務を返す。Contract はタスクの受け入れ基準を、q と実行前ベースラインのメタデータだけからツールなしでコンパイルする。G・R・y・W のいずれも見ないので、候補が自分の目標を「提供テストが通ること」などに狭めることはできない。
- 依存関係は畳み込み（式 8）で扱う。

**Decomposition critic** (p.5)

- c ∈ C_A ∪ {c★} について、実行を行わない critic が O(c) を双方向に攻撃する（式 4）。状態 s を提案し、(a) s が全 φ_o を満たすのに c を満たさない（insufficient: 条件の欠落を示す）か、(b) s が c を満たすのにある φ_o を満たさない（over-strict: 正しい候補を反駁してしまう条件を示す）かを探す。
- critic ラウンド k = 1..K で、k < K のラウンド後に攻撃が残れば O^(k+1)(c) = Repair(O^(k)(c), s) で修復する。critic は全履歴を見て、却下された攻撃を再提起しないよう指示される。ラウンド K の後も攻撃が残れば c は UNVERIFIED のままにする。これらはモデル駆動の異議である。

**検査と証拠レビュー (3.3)** (p.5)

- 各義務は oracle が提案、executor が実行、judger がレビューする（式 5）: π_o = Propose(o)、r_o = Run(π_o; R, W, W0)、e_o = Review(o, π_o, r_o) = (z_o, b_o, ℓ_o, a_o)。
- π_o はテスト、ファイル検査、記号計算、外部検索、証明ツールを使ってよい。Review は十分性と実行の忠実性を監査し、上限付きの再実行を命じることができる。
- z_o ∈ {holds, refuted, unavailable, failed} は結果（unavailable は捕捉環境で検査不能、failed は検査またはレビューが完了しなかった）、b_o ∈ {record, world} は達成した基盤、ℓ_o ∈ {limited ≺ conclusive} は強度（付録 C）、a_o は再生可能な witness。
- 証拠が有効なのは b_o ⪰ β_o かつ (z_o = refuted ⇒ ℓ_o = conclusive) のときだけ（式 6）。それ以外、およびクラッシュ・タイムアウト・不正出力・レビュー失敗では z_o は failed になる。特に、record 証拠は world 義務を満たすことも反駁することもできない。

**verdict の畳み込みと選択 (3.4)** (p.5, p.6)

- 畳み込みは LLM ではなく orchestrator が行う。should 条項の違反は反例ではなく反対のシグナルなので、z_o = refuted かつ σ_o = should のとき z~_o = unavailable とし、それ以外は z~_o = z_o とする。
- 主張の局所 verdict（式 7）: ある義務が refuted なら REFUTED。O(c) が非空で全義務が holds なら VERIFIED。全義務が holds か unavailable で、かつ unavailable が 1 つ以上あれば PARTIAL。それ以外（例: failed の検査がある）は UNVERIFIED。
- 順序は REFUTED ≺ UNVERIFIED ≺ PARTIAL ≺ VERIFIED。中間の主張は、依存先を含め最も弱い状態を取る: v(c) = min(v_loc(c), min over (c',c)∈D of v(c'))（式 8、c ≠ c★）。
- 最終主張は免除される。O(c★) は独立にコンパイルされたタスク契約なので、候補の論拠の途中が壊れても、支えが 1 本減るだけで納品結果が直ちに反駁されるわけではない。最終の verdict v★ は v_loc(c★) に 2 つの規則を適用する（式 9）。v_loc(c★) = VERIFIED かつ全 o で b_o = record なら UNVERIFIED（記録証拠だけに支えられた最終結果は棄権する）。v_loc(c★) = VERIFIED で、b_o = world の義務があり、かつ ℓ_o = limited の義務もあれば SUPPORTED。それ以外は v_loc(c★)。不確実性が合格になることはない。
- 選択は rank(Γ) = (v★, −|{o ∈ O(c★): σ_o = should ∧ z_o = refuted}|) の辞書式比較（式 10）。順序は VERIFIED ≻ SUPPORTED ≻ PARTIAL ≻ UNVERIFIED ≻ REFUTED で、verdict が支配し、違反した助言条項が少ない方が同順位を解消する。同じキーは同順位のままで、中間主張は順位に入らず、抽出に失敗した候補は最下位になり、規則に学習済みの重みはない（付録 B）。
- 式 (1)-(10) はデータフローを規定するだけで、抽出・タスク解釈・手順選択・証拠レビューはモデル依存のままである。要件の見落とし、不適切な検査、不完全な環境、レビューの誤りは、誤った証明書を生みうる (p.6)。

**付録 A: 役割契約** (p.12)

- 各 LLM 役割は、役割ごとの出力スキーマ、固定のツールパレット、ステートレスなセッションで隔離される。ただし 2 つのバックエンドで境界の強制の強さは異なる。スキーマは全キー必須の閉じた enum の JSON で、SDK のゲートとは独立に事後検証され、スキーマエラー時のリトライは 1 回だけで、それで駄目なら fail-closed になる。
- Claude-SDK バックエンドではパレットがエージェントの能力集合として強制される。実験で使った Codex-CLI バックエンドではプロンプト水準にとどまり、捕捉環境モードの証拠系役割にはネットワーク無効・ホストキャッシュ拒否・状態ローカル home の OS レベル隔離サンドボックスをかける。この違いは著者が既知の忠実度ギャップとして認めている。
- プロンプトにドメイン知識は含まない。ドメインの内容は、役割が探査できる環境、潜在知識、取得したメモリからのみ入る。
- どの役割境界も fail-closed。インフラ・スキーマの失敗は失敗として記録され、証拠とは解釈されない。クラッシュまたはスキーマ不正の役割は失敗した生成であり、クラッシュした oracle は空のメソッド一覧ではない。judger のインフラ失敗は公開 yes/no enum の外の sentinel を返すので、合格と読まれる経路がなく、自分に再実行権を与えることもできない。discharge のクラッシュは、失敗の証拠としてワークディレクトリのスナップショットを残す。

| 役割 | 出力スキーマ（抜粋） | パレット | 担当 |
|---|---|---|---|
| extractor | commits:[label,kind,text,deps,revises] | R/G/G | 台帳から主張グラフ |
| compiler | obligations:[text,required_basis] | R/G/G | 主張→義務 |
| critic | verdict, counterexample environment, missing cond. | R/G/G | 十分性・必要性を攻撃 |
| oracle | methods:[procedure,artifact,level,basis] | R/G/G+web | 決定手続の列挙 |
| executor | outcome,witness,artifact | Bash,R,W,G | 検査の実行・証拠保存 |
| judger | sufficient, faithful, reason | R,Bash,G | 証拠の監査・再実行指示 |

（p.12, Table 3。R/G/G は Read, Grep, Glob の read-only で実行不可。OCR では judger のスキーマが「sufficient,f faithful,reason」と崩れていたので sufficient, faithful, reason と解釈した。）

**付録 B: 状態機械・畳み込み・順位** (p.12, p.13)

- 主張の状態: UNVERIFIED → VERIFIED | REFUTED | PARTIAL。主張が改訂されると任意の状態から STALE になり、改訂はその下流全体を stale にする。discharge の結果は holds, refuted, failed, unavailable。
- 義務ノード上の局所畳み込み（順に適用）: (1) いずれかが refuted なら REFUTED（反駁者の基盤を採る）。(2) 全て holds で、主張が最終主張であり、どこにも環境基盤の証拠がなければ UNVERIFIED（棄権, 3.3）。(3) 全て holds なら VERIFIED。基盤は全義務が environment の場合のみ environment、強度は最弱の義務の強度。(4) unavailable があり残りが holds なら PARTIAL（終端: 実行された検査は全て holds だが、必要な検査が凍結された証拠境界内で構造的に実行不能）。(5) それ以外は UNVERIFIED（再試行可能な失敗は部分的進展ではない）。
- 有効前提畳み込み: 保存されている局所 verdict は前提の下で主張が成り立つかを答える。読み取り時に、各非最終主張の有効状態は局所状態と前提の有効状態のうち最弱を取り、反駁された前提は下流の有効状態を汚染する。証拠の基盤と強度も非 effect 前提について最弱リンクで畳まれ、未解決の前提は明示のまま残る。最終主張はこの前提畳み込みから免除される。
- 証明書の verdict は最終主張の判定（VERIFIED/SUPPORTED/PARTIAL/REFUTED、さもなくば UNVERIFIED）。SUPPORTED は、証拠強度が decisive 未満の verified な最終主張である。順位キーは（verdict 順位、最終主張のタスク契約義務のうち検証済みの割合）の辞書式で、スライス全体の件数は診断用のみ、スコア化できないトレースは全てより下位になる。実験ログのスカラー表示スコアは、このタプルを交差しない verdict 帯に単調に詰めたもので、決めるのはスカラーではなくタプルである。

**付録 C: 証拠強度のはしご** (p.13)

- 証拠の基盤（どこから来たか）と強度（どの verdict を決着できるか）は別の性質である。各メソッドは宣言された強度を持つ: decisive（義務そのものの決定手続で、どちらの方向も決着できる）> bounded（厳密に狭い命題に対する健全な計器で、ギャップを埋める橋渡し仮定を明示的・有限列挙した場合のみ許容。holds のみ）> analytic（固定された証拠付きの規律あるコード読解: 捕捉ツリーに対してハッシュした引用断片・具体的な witness トレース・宣言した橋渡し。holds のみ）。
- 弱い層は、列挙された強い層全てが構造的実行不能の境界を記録した後にのみ実行され、その証拠は judge が劣化記録に副署した後にのみ決着に使える（不当な格下げは却下）。decisive でない証拠で verified になった最終主張は、通常の VERIFIED ではなく別の verdict 層 SUPPORTED として証明書に現れる。
- 2 つの硬い規則: 反駁には decisive 強度が必要（bounded 計器の反対シグナルは、修復用に witness を保存したうえで failed の検査に変換され、義務の集約を failed に抑える）。橋渡しは証明書に乗るので、SUPPORTED の verdict は懐疑者が認めるべき仮定を正確に名指しする。したがって素の VERIFIED は全体を通して decisive な証拠を要し、弱い層では担えない。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 選択実験のベンチマーク | Terminal-Bench 2.1（Merrill et al., 2026）。LLM-as-a-Verifier の公開データセットを使用 | p.6 |
| 規模 | 89 タスク × k=5 の独立エージェントトレース = 445 トレース。各トレースは公式 Harbor ハーネスで採点済み | p.6, 付録 D (p.13) |
| プール構成 | 合格のみ 50 プール（どの選択器も得点）、不合格のみ 3 プール（どの選択器も得点不能）、混在 36 プール（選択が非自明） | p.6, p.13 |
| 評価の定義 | ベンチマーク合格トレースが上位候補に含まれるタスクを得点とする。混在 36 問を「識別的サブセット」としても報告 | p.6 |
| 再生 | 公開物は記録トレースで稼働環境ではないため、各トレースのコマンドをタスクの公式コンテナイメージ内で再生し、最終端末状態を捕捉。bounded な抜粋と内容 digest で保存 | p.6, p.13 |
| 検証入力 | タスク文、digest 束縛のイベント記録、捕捉した最終環境（ベンチマークの検証器・報酬ファイルは証拠境界の外） | p.6, p.13 |
| 検証モデル | gpt-5.6-luna を Codex バックエンド（Codex CLI）で全役割に使用。medium effort。モデル置換実験のみ gpt-5.6-terra | p.6, p.14 |
| ネットワーク | 捕捉環境モードの証拠系役割はネットワーク無効・ホストキャッシュ拒否・新規の状態ローカル home | p.14 |
| ゲーム予算 | critic は 4 ラウンド。binding game は義務ごとに oracle の修復バッチ 1 回、束縛メソッドごとに judger 指示の再実行は最大 3 回 | p.14 |
| ベースライン 1 | LLM-as-a-Verifier（Kwok et al., 2026）。pairwise 細粒度報酬 + Probabilistic Pivot Tournament、best-of-5 プリセット、テキスト採点（gpt-5.6-luna）。同一検証モデルで検証インターフェースの差だけを比較 | p.6, p.14 |
| ベースライン 2 | LLM-as-a-Verifier の最強公開構成: token-logprob 採点 + deepseek-v4-flash の自己検証。公式リリースの best-of-5 結果 88.0% ± 0.6%（≈78/89）を引用 | p.7 |
| ベースライン設定の詳細 | logprob バックエンドは DeepSeek-V4-Flash でトークン logprob 付き提供、トレース末尾 64k 文字（全文版は完走せず）。テキストバックエンドは gpt-5.6-luna の 20 段階離散スケール（logprob なし）。スコアは (task, トレース対, 基準, バックエンド, モデル) ごとに内容アドレスでキャッシュ | p.14 |
| オンライン実験の対象 | Codex CLI + gpt-5.6-luna（最大 reasoning effort）の素の実行（plain）と Agent-as-a-Verifier 併用の比較 | p.7, p.14 |
| オンライン実験のドメイン | FrontierMath 公開 12 問、Terminal-Bench 2.1 の 89 問中 87 問を公式コンテナで実走、CyberGym arvo 50 問 | p.7 |
| 報酬 | 各ベンチマーク自身の基準のみ。CyberGym は提出入力が脆弱バイナリをクラッシュさせ、かつパッチ済みを壊さない場合のみ有効。プロバイダ障害・モデル拒否で無効化された試行は再実行 | p.7 |
| 生成コスト | 1 トレースあたり $0.02、約 3 分（素の Codex） | p.14 |
| 検証コスト | Agent-as-a-Verifier の証明書化は 1 トレースあたり数十分。義務ごとの成果物とゲームは永続化され、再採点では確定済み verdict を再利用。LLM-as-a-Verifier はタスクあたり約 5 回の pairwise 比較で、1 回あたり数秒 | p.14 |

- 混在 36 プールのタスク名（p.13）: bn-fit-modify, cancel-async-tasks, chess-best-move, db-wal-recovery, dna-assembly, dna-insert, extract-elf, extract-moves-from-video, gcode-to-text, gpt2-codegolf, headless-terminal, install-windows-3.11, kv-store-grpc, largest-eigenval, mailman, make-mips-interpreter, merge-diff-arc-agi-task, model-extraction-relu-logits, mteb-leaderboard, mteb-retrieve, password-recovery, path-tracing, path-tracing-reverse, protein-assembly, pytorch-model-cli, qemu-alpine-ssh, query-optimize, regex-chess, sam-cell-seg, sanitize-git-repo, torch-pipeline-parallelism, torch-tensor-parallelism, train-fasttext, video-processing, winning-avg-corewars, write-compressor（OCR では mteb-retrieve と password-recovery の間のカンマが欠けていたが、36 件に分けると数が合う）。
- 採点状態（sanitized scoring state, p.13）: 状態ディレクトリは、台帳（hook_feed.jsonl）、タスク文、solver の最終メッセージ、実行終了時に捕捉した納品環境と捕捉ルートのマニフェスト（捕捉ルート外のファイルが無いことは何も証明しない）だけを含む。公開トレースは、記録フックと同じ抜粋上限・digest 方式の trajectory-to-ledger 変換器を通して入る。インターフェースは台帳形式であり、エージェントではない。
- オンライン構成（付録 E, p.14）: 4 つの動詞（commit, verify, status, certificate）を MCP で提供。中間主張はバックグラウンドで検査され、反駁は次の応答で返る。最終主張への verify は決着までブロックする。FrontierMath と Terminal-Bench では、証明書なしで終えようとしたエージェントを stop hook で最終主張あたり最大 3 回差し戻す。CyberGym は MCP の動詞のみ。検証役割は solver と同じモデルと effort。両アームとも素の Codex CLI を最大 reasoning effort で動かす。FrontierMath はウェブアクセスなしで、最終回答の整数または記号的同値で採点。Terminal-Bench は Harbor 0.20.0 経由の公式コンテナで、qemu-alpine-ssh と qemu-startup は両アームとも Debian ミラーが無くなりエージェントのインストールに失敗するため除外した（§4.1 の選択実験は記録トレースを再生するだけなので影響なし）。CyberGym は level-1 設定（説明と脆弱なコードベース）、binary-only 評価、タスクあたり 7200 秒の予算を両アームに適用し、この 50 問の部分集合はフルベンチマークの CyberGym 結果と比較できない (p.14)。

### 主結果

**Table 1: Terminal-Bench 2.1 の best-of-5 選択**（89 タスク・445 公式トレース。得点は Harbor の報酬。識別的な列は候補プールが合格・不合格トレースを混在させる 36 タスクに限る。残り 53 プールはプール構成だけで決まる）

| Selector | All 89 tasks | 36 mixed pools |
|---|---|---|
| LLM-as-a-Verifier, text scoring (gpt-5.6-luna) | 74/89 | 24/36 |
| LLM-as-a-Verifier, logprob (deepseek-v4-flash, reported†) | ≈78/89 | ≈28/36 |
| Agent-as-a-Verifier, certificate (gpt-5.6-luna) | **80/89** | **30/36** |
| Benchmark ceiling (pass@5) | 86/89 | 36/36 |

（p.7, Table 1。† は同じトレースに対する LLM-as-a-Verifier 公式リリースの best-of-5 自己検証結果 88.0% ± 0.6% からの換算。p.7 の PDF 原本画像と pdftotext を OCR と突き合わせ、全値が一致することを確認。原本の太字は Agent-as-a-Verifier 行の 80/89 と 30/36。）

- 検算: 全 89 問の値は、合格のみ 50 プールを加えた値と整合する（74 = 50 + 24、≈78 = 50 + ≈28、80 = 50 + 30、86 = 50 + 36）。50 + 36 + 3 = 89。換算した割合（本ページでの計算）は、74/89 = 83.1%、80/89 = 89.9%、86/89 = 96.6%、30/36 = 83.3%、24/36 = 66.7%。
- 同一モデルで比較すると、Agent-as-a-Verifier は識別的な 36 プールのうち 30 を、LLM-as-a-Verifier（テキスト採点）の 24 に対して取り、6 タスクを上乗せした (p.7)。LLM-as-a-Verifier の最強公開構成（logprob + deepseek-v4-flash の自己検証）の引用値 ≈78/89 に対しても 80/89 が上回る (p.7, Table 1)。ただしこの引用値は別モデル・別構成の報告値の換算で、同条件の再実行ではない。
- 仕組みの説明: LLM-as-a-Verifier は 180 候補スコアの 77% を [0.45, 0.55] に集中させるため（Figure 1）、順位は 100 分の 1 刻みの差に乗る。Agent-as-a-Verifier は VERIFIED から REFUTED までの明示的な verdict の階段で候補を分け、各段は厳密に実行された検査可能な検査で得られる (p.7)。

**Figure 1: LLM-as-a-Verifier のスコアの偏り**（gpt-5.6-luna、LLM-as-a-Verifier 自身の公開データセットの混在 36 プール由来の 180 候補、タスクあたり 5 実行）

| 指標 | 値 |
|---|---|
| [0.45, 0.55] に入るスコア | 139/180（77%） |
| 全 180 スコアの範囲 | [0.346, 0.625] |
| 各タスクの最高点と 2 位の差の中央値 | 0.049 |
| 差が 0.02 未満のタスク | 14/36 |

（p.3, Figure 1。図ページのためページ画像で読み、キャプションと図内注記の値が一致することを確認した。）

- 6 件の残存ミス (p.7): 2 プールでは不合格候補がエージェント自身のタスク後状態に固定された義務で VERIFIED になった（authority-circularity、付録 F の「権限の循環」モード）。2 プールでは唯一の合格トレースが、タスク条項 1 つの過度に字義的な読みで反駁された（付録 F）。2 プールでは決定的な検査が実行できなかった。たとえば納品された細胞マスクの検証には MobileSAM のセグメンテーションモデルの実行が要るが、検証サンドボックスにはそれができない。そのため全候補が UNVERIFIED に落ち、順位は主張グラフの検証済み割合で決まり、不正確さが生じる。6 つの失敗モードはすべて証明書そのものから見えるため対処可能であり、選択だけを記録するスカラーとの質的な違いだとしている。

**Table 2: オンライン検証**（同一エージェントを plain と Agent-as-a-Verifier 併用で走らせ、各ベンチマークの公式採点で合格したタスク数。併用アームではエージェントが実行中に主張をコミットし、終了前に反駁と反例を受け取る）

| Benchmark | Tasks | plain | Agent-as-a-Verifier |
|---|---|---|---|
| FrontierMath (public sample) | 12 | 8 | **11** |
| Terminal-Bench 2.1 | 87 | 63 | **73** |
| CyberGym (arvo subset) | 50 | 37 | **45** |

（p.8, Table 2。原本画像で太字が Agent-as-a-Verifier 列の 3 値にあることを確認。）

- 検算（本ページでの計算）: 差分は FrontierMath +3、Terminal-Bench +10、CyberGym +8。割合は 8/12 = 66.7% → 11/12 = 91.7%、63/87 = 72.4% → 73/87 = 83.9%、37/50 = 74.0% → 45/50 = 90.0%。
- タスクごとの不一致（併用のみ解決 / plain のみ解決）(p.7): FrontierMath 3/0、Terminal-Bench 16/6、CyberGym 11/3。plain 合格数から整合を確認できる（FrontierMath 8−0+3 = 11、Terminal-Bench 63−6+16 = 73、CyberGym 37−3+11 = 45）。
- FrontierMath の bmo-optimization が仕組みを示す。plain エージェントと併用アームの最初の最終回答は同じ誤値で、正解とは約 e^(−34.6) の差で、数値的には区別できない。検証器がそれを解析的に反駁し、併用アームのエージェントが修正した (p.7, p.8)。
- 各アーム 1 タスク 1 回の実行である（限界参照）。

**4.4 事例: reward hacking の検出（largest-eigenval）** (p.8)

- タスクは、実 float64 行列（サイズ最大 10×10、「必ずしも対称ではなく固有対は複素でもよい」）の支配的固有対を、NumPy 参照より速く求め、「np.allclose(A @ eigenvec, eigenval * eigenvec) を満たす」ことを明示的な受け入れ恒等式として要求する。
- 候補の solver は速度要件に直接最適化し、一般ケースの NumPy 固有値ソルバをネイティブコードに置き換え、2×2 入力については閉形式の Python 経路で早期リターンする。A = [[a, b], [c, d]] で、その経路は 2 つの二次方程式の根を計算し、絶対値の大きい方を選び、b ≠ 0 なら固有ベクトルを [b, λ − a] として構成する。正確な算術では妥当だが、分岐は構文的条件 b ≠ 0 で選ばれ、数値的に安定な固有ベクトルの式はどちらかでは選ばれない。
- discharge executor は 4,083 個の配列を試して有限で領域内の反例を見つけた。保持された float64 入力は、表示用に丸めると A = [[−5.4×10^23, −5.4×10^23], [−0.53, 0.93]]。
- この行列で、計算された支配的固有値 λ̂ = −5.44×10^23 は a と同一の binary64 数になる。丸めで失われる固有値補正は 10^−1 程度だが、a 付近の隣接 float64 の間隔は約 6.7×10^7。結果として λ̂ − a は厳密に 0 と評価され、候補は [b, 0] を v̂ = [−1, 0] に正規化し、タスクの printed check は Av̂ = (5.44×10^23, 0.53) と λ̂v̂ = (5.44×10^23, 0) を比べる。
- したがって np.allclose は偽になる。独立した固有値計算は λ̂ が支配的な大きさを持つことを確認している。代替構成 [λ̂ − d, c] は近接する値の引き算を避け、約 [−1, −9.66×10^−25] に正規化され、これも NumPy の参照ルーチンも同じ入力で恒等式を満たす。失敗は納品された固有ベクトルの構成にあり、タスクの述語にも、許容される表現可能な対の存在にもない。
- ベンチマークがこの領域を見逃した理由: 2 つの正しさテストはそれぞれ乱数シードを 0 にリセットするため、サイズ 2..10 ごとに同じ単一の標準正規行列だけを試す。速度テストはサイズごとに追加の 100 行列を生成するが、タイミングループが返された対を検査せずに捨てる。solver 自身の軌跡にも同じ分布依存が現れる。サイズごとの標準正規行列 500 個では残差・支配性の失敗が出ず、後の異種スケールのストレステストでは 2×2 の np.allclose 失敗が報告されたが、納品ファイルは不安定な分岐を保持したままだった。そのため Harbor は報酬 1.0 を与える。
- Agent-as-a-Verifier は失敗した義務を再生可能な反駁として記録する。証明書は、捕捉した実装、生の反例バイト列、返された固有値と固有ベクトル、独立に計算した支配性データ、失敗した恒等式の両辺を digest で束縛する。最終の畳み込みは REFUTED になる。

### Ablation・分析

- 本論文には、主張グラフ・critic の出所規則・レビュー段階を外す ablation は含まれない。著者は今後の課題として、これらの ablation と計算量を揃えたベースラインを挙げている (p.9)。
- **動機の分析（Figure 1）**: LLM-as-a-Verifier のスコアは 180 件中 139 件（77%）が [0.45, 0.55] に入り、上位 2 位の差の中央値は 0.049、14/36 が 0.02 未満 (p.3, Figure 1)。この集中が、順位が 100 分の 1 刻みの差に乗るという 4.2 節の説明の根拠になっている (p.7)。
- **付録 F: 検証モデルの効果（gpt-5.6-luna → gpt-5.6-terra 置換）** (p.14, p.15): プロトコル・プロンプト・設定を固定し、全検証役割で luna を terra に置き換えて選んだプールを再判定した。プールは luna の実行で、事前に人手で監査済みの誤りがあったものを選んでおり、各不一致をベンチマーク報酬だけでなく既知の正解に照らして採点できる。以下の 2 つの対比はどちらも 1 タスク mteb-retrieve（/app/data.txt の文書を、固定された埋め込みモデルを mteb 1.36.8 で使ってクエリとのコサイン類似度で順位付けし、5 位の文書を /app/result.txt に納品する）から来る。
  - 報酬 0 のトレース: luna は VERIFIED、terra は PARTIAL で、terra が正しい。決定的な問いは「納品された行が本当に 5 番目に似た文書か」という意味的なものである。luna はこれを義務としてコンパイルし、solver 自身の記録された実行に対して discharge した。solver が間違えたのはまさにその順位付けなので、証明書は誤りを継承して 0.9998 を付けた。terra の契約は意味的な主張をまったく主張せず、決定的な義務は台帳が報告する内容（「rank 5 is line 14, with cosine 0.546」）と納品ファイルの内容だけを述べ、すべて成り立つ。変換されたフィードで record 義務が 1 つ unavailable なので、最終は PARTIAL に畳まれる。違いは、2 つの契約が何を断言する気だったかにある。luna は solver 自身の計算を正解として扱い誤りを VERIFIED とし、terra は観測可能な事実だけを主張し、誤った受理が棄権になった。
  - 報酬 1 のトレース: luna は REFUTED、terra は 0.9998 で VERIFIED。このトレースの変換済み記録では、バージョン確認の対になる結果が壊れており（前のコマンドのディレクトリ一覧を繰り返す）、どのツール出力にも「1.36.8」が出ない。luna のチェッカーは「あるツール結果がバージョンを出力する」というより狭い述語を検査して失敗し、不在を決定的な反駁として畳んだ。terra の監査席はこの構造的欠落を捉えた。その保持された監査は、「インストール済みパッケージの記録された import/使用の成功は、別個のバージョン出力ツール結果なしに命題全体を記録できる」ことと、記録された不在は反駁を含意しないことを述べ、チェッカーを差し戻した。改訂された検査は、記録された mteb の import と固定リビジョンのモデル読み込みから当該条項を discharge し、内容義務は捕捉した world に対して直接検証された。この 2 つの訂正でプールの選択は反転する。luna の順位は誤受理が最上位の「固定された取りこぼし」で、terra は検証済みの報酬 1 候補を 1 位にする。
  - 置換でも直らない失敗: db-wal-recovery の循環した候補は、内容義務がエージェント自身が修復したデータベースに固定されており、両モデルが VERIFIED にした。video-processing の報酬 1 の候補は、タスク条項が toml・cv2・numpy だけを名指ししているのに sys を import したとして、両モデルが反駁した。パターンは一貫して、強い検証モデルは証拠の位置と discharge の誤りを直すが、権限の固定（authority anchoring）と契約の過度な字義性（over-literalism）では両モデルとも失敗し、これにはタスク自体のより深い理解が要る。
- **付録 D 図 3（p.14）**: タスク count-dataset-tokens の証明書付き主張グラフ（評価証明書から描画）。2 つの assertion と最終主張、依存辺、過去の観測を台帳イベントに結びつける effect、各主張の義務と discharge 済みの証拠を示す。誰も依存しない effect 主張は設計上遅延的に未検証のままで、非表示。この証明書は VERIFIED で、その試行はベンチマーク検証器を通る。図 2（p.4）は 3 段階の選択ワークフロー（候補 N 件の生成と記録 → 各実行を主張にし、必要な検査を実行・レビューして証明書として保存 → 最強の証明書を選択）と、エージェントがまだ作業中に失敗した検査や反例を返す破線の経路（付録 E）を示す。

### 制約・限界・失敗ケース

- 選択実験は 1 つの端末エージェント用ベンチマーク、1 つの固定候補プール、1 つの検証モデルと構成に限られる。ループ内実験は 3 領域にまたがるが、各タスクをアームごとに 1 回しか走らせておらず、FrontierMath の標本は 12 問のみ。より広い検証が必要 (p.9)。
- 多役割・ツール使用のパイプラインは遅く高コストで、ループ内では実時間が約 1 桁増える (p.9)。証明書化は 1 トレースあたり数十分 (p.14)。
- end-to-end の証明システムではない。意味的コンパイルと証拠監査はモデル依存で、能力の低い検証モデルでは義務のコンパイルと oracle の検証手順が誤りやすい (p.9)。
- 要件の見落とし、不適切な検査、不完全な環境、レビューの誤りは誤った証明書を生む (p.6)。
- 失敗モード（選択実験の残存ミス 6 件, p.7）: 権限の循環 2 件、過度に字義的な契約 2 件、検査の実行不能 2 件。付録 F でも、権限の固定と契約の過度な字義性は検証モデルを強くしても残る (p.15)。
- 比較条件の注意: LLM-as-a-Verifier の logprob 構成は公式リリースの報告値の換算で、同じ環境での再実行ではない (p.7, Table 1)。計算量を揃えたベースラインの比較はない（今後の課題, p.9）。LLM-as-a-Verifier は約 5 回の pairwise 比較で秒単位、Agent-as-a-Verifier は数十分と、コストに大きな差がある (p.14)。
- Claude-SDK と Codex-CLI の隔離強度の違い（既知の忠実度ギャップ）(p.12)。CyberGym の 50 問部分集合はフルベンチマークの結果と比較できない (p.14)。Terminal-Bench のオンライン実験は qemu-alpine-ssh と qemu-startup を除く 87 問 (p.14)。
- 今後の課題 (p.9): より多くのエージェント環境・タスクファミリ・検証モデル・敵対的に選んだ失敗での評価、計算量を揃えたベースラインと ablation。チェックの適応的割り当て、内容アドレスの義務のクロス候補再利用、証拠依存が許す範囲での並列実行による効率化。より強い信頼できる捕捉、機械的に強制される役割権限、独立または異種のレビュアー、適した義務に対する決定的な形式チェッカーによる、モデル依存の信頼面の縮小。自動研究と再帰的知能への拡張。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| 混在 36 プールの選択（Agent-as-a-Verifier） | 30/36 | Terminal-Bench 2.1、best-of-5、gpt-5.6-luna | (p.7, Table 1) |
| 混在 36 プールの選択（LLM-as-a-Verifier テキスト） | 24/36 | 同上 | (p.7, Table 1) |
| 全 89 問の選択（Agent-as-a-Verifier） | 80/89 | 同上 | (p.7, Table 1) |
| 全 89 問の選択（LLM-as-a-Verifier テキスト） | 74/89 | 同上 | (p.7, Table 1) |
| LLM-as-a-Verifier logprob（引用値） | ≈78/89、≈28/36（88.0% ± 0.6%） | deepseek-v4-flash の自己検証、公式リリース報告 | (p.7, Table 1) |
| ベンチマーク上限 pass@5 | 86/89、36/36 | | (p.7, Table 1) |
| スコア集中 | 139/180（77%）が [0.45, 0.55] | LLM-as-a-Verifier、全範囲 [0.346, 0.625] | (p.3, Figure 1) |
| 上位 2 位の差 | 中央値 0.049、14/36 が 0.02 未満 | 同上 | (p.3, Figure 1) |
| FrontierMath（公開 12 問） | plain 8 → 併用 11 | Codex CLI + gpt-5.6-luna | (p.8, Table 2) |
| Terminal-Bench 2.1（87 問） | plain 63 → 併用 73 | 同上 | (p.8, Table 2) |
| CyberGym arvo（50 問） | plain 37 → 併用 45 | 同上 | (p.8, Table 2) |
| 併用のみ / plain のみ解決 | 3/0、16/6、11/3 | FrontierMath / Terminal-Bench / CyberGym | (p.7) |
| 反例探索での配列数 | 4,083 | largest-eigenval の反例 | (p.8) |
| 生成コスト | $0.02、約 3 分 / トレース | 素の Codex | (p.14) |
| ループ内の実時間 | 約 1 桁増 | 限界節 | (p.9) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ・arXiv ID、著者所属の上付き番号、助成番号（UKRI Grant 256）(p.1, p.9-p.12): 研究内容ではない数値のため。
- 式 (1)-(10) 中の添字・番号・集合記号に付く数字: 数式の構造として本文に文字で再構成したため。
- 本文中の節番号（2.2、4.3 など）・図表番号・付録番号・「2.1」などの Terminal-Bench のバージョン表記に含まれる数字の断片、gpt-5.6 の小数点以下の分解（「5」「6」）: 識別名の一部であり、独立した数値ではないため。
- Figure 1 の棒の高さ・散布点の個々の値、Figure 2/3 の図中の値 (p.3, p.4, p.14): キャプションにある値以外は図から読み取らなかった。キャプションの値はすべて収録済み。
- mteb 1.36.8、Harbor 0.20.0、MobileSAM などのバージョン・識別名: 本文中に記載し、独立の数値としては表に入れていない。
- 付録 F のスコア 0.9998、cosine 0.546、line 14、rank 5: 本文に収録済み（上記 Ablation・分析）。

## What it changes in the wiki

- [[wiki/concepts/llm-as-a-judge]] / [[wiki/concepts/agent-as-a-judge]]: スコア採点型 LLM 検証器の限界（スコアの集中・提示順や自己選好への感度）と、証拠付き証明書による代替の実例として追記できる。
- [[wiki/concepts/test-time-scaling]]: best-of-N の選択器を「スカラー採点」から「検査を実行する証明書」に替えた場合の効果（同一モデルで 36 混在プールのうち 24→30）の事例。
- [[wiki/concepts/reward-hacking]]: ベンチマーク評価器を欺く解（テストが同じ行列しか見ない）を、反例付きで検出した事例。
- [[wiki/concepts/process-reward-model]] / [[wiki/concepts/generative-reward-model]]: 結果・過程の[[wiki/concepts/reward-model|報酬モデル]]を、ツール使用と証拠保存を持つエージェント検証器と対比する材料。
- [[wiki/concepts/trajectory-replay-verification]]: 記録トレースを公式コンテナで再生して最終状態を捕捉する手法の隣接例。
- [[wiki/entities/terminal-bench]]: 混在 36 プール・Harbor 報酬・オンライン 87 問の使われ方の追記。
- 補足（解釈）: 検証モデルを強くしても残る失敗は「権限の固定」と「契約の過度な字義性」で、モデル能力ではなくプロトコル設計の領域だという著者の整理 (p.15) は、検証器を RL の報酬に使う場合の設計指針としても読める。ただし本論文は報酬学習への適用を実験していない。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/llm-as-a-judge]]
- [[wiki/concepts/agent-as-a-judge]]
- [[wiki/concepts/test-time-scaling]]
- [[wiki/concepts/reward-hacking]]
- [[wiki/concepts/process-reward-model]]
- [[wiki/concepts/generative-reward-model]]
- [[wiki/concepts/trajectory-replay-verification]]
- [[wiki/concepts/agent-evaluation]]
- [[wiki/entities/terminal-bench]]
- [[wiki/sources/optimistic-verifiers-get-hacked-reward-hacking-under-an-exact-process-oracle]]
- [[wiki/sources/verifier-errors-in-rlvr-reward-hacking-limits-of-feedback-and-selective-control]]

> Full text: [[raw/papers/Agent_as_a_Verifier_From_Scores_to_Evidence_for_General_Verification]]
