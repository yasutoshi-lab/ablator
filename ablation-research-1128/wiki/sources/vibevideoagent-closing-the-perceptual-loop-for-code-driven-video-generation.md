---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/VibeVideoAgent_Closing_the_Perceptual_Loop_for_Code_Driven_Video_Generation.pdf
sidecar: raw/papers/VibeVideoAgent_Closing_the_Perceptual_Loop_for_Code_Driven_Video_Generation.md
tags: [paper, agent, video-generation, vlm, code-agent, evaluation]
confidence: high
---

# VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation

## Citation

> **実行注記**: 無人実行中に引き継ぎ再起動 1 回（P1: 前任マネージャー・執筆ワーカー停止）。検証は PASS（修正 0 ラウンド）。

- **タイトル**: VibeVideoAgent: Closing the Perceptual Loop for Code-Driven Video Generation
- **著者**: Xuanyu Zheng*, Luoyuan Zhang*, Yancheng Long*, Haoyang Xu* (*equal contribution), Muxi Diao, Yuzhe Chen, Kaiyu Jiang, Bin Wen (corresponding), Tingting Gao（KlingAI Research）(p.1)
- **発表**: 2026-11（論文の日付は November 25, 2026）(p.1) / venue 記載なし
- **arXiv**: 2611.34237
- **URL**: https://arxiv.org/abs/2611.34237
- **OCR・直読の記録**: GLM-OCR レイアウトモード（[[wiki/concepts/vllm|vLLM]]）で取得。要直読の p.17・p.18 は PDF 原本の画像と pdftotext の両方で確認し、本文は OCR と一致、Figure 3・4 の図中テキスト（下記）は OCR に無く原本から補った。Table 1〜3 も pdftotext と突き合わせて一致を確認した。
- **執筆の経緯**: 前任ワーカー停止による引き継ぎ再起動（無人実行中・P1）。残ったドラフトを全体確認し、サイドカー全文と照合して補完した。p.17・p.18 は再起動後のワーカーが PDF 画像と pdftotext で改めて確認し直した。

## Summary

コーディングエージェント（Claude Code / Codex CLI）が「コードで動画を作る」Code-driven video generation（Vibe Video）では、プログラムが正常終了しても、ラベル重なり・カメラ向きの誤り・音声ずれなどの欠陥が実行エラーにならず残る。VibeVideoAgent は学習なし（training-free）の枠組みで、生メディアをコーダーの文脈に入れず、短命な知覚ワーカー（固定の Gemini 3.8 Flash）が簡潔な Findings だけを返す。7 つのプリミティブと段階的な制作プロトコルで、下書きを制作の途中から検査する (p.1)。

VibeVideoBench 全 239 タスクで、ネイティブエージェントに対し L3（総合的な視聴覚品質）が Claude Opus 5.5 で 4.03 → 4.43、GPT-6 Astra で 4.03 → 4.27、Claude Sonnet 5.5 で 3.97 → 4.10 に上がり (p.6, Table 1)、音声・映像同期（AQ）の改善が最大（Opus で +0.56）(p.7)。Opus の L2 は 98.87% → 99.35% (p.6, Table 1)。一方 Sonnet 5.5 は L2 が 96.36% → 94.61% に下がり (p.6, Table 1)、論文は「編集を局所に保てるかどうか」が L2 と L3 の両立を決めると分析している (p.8)。

## Key claims

### 何が新しいか（核心）

- 動画制作に特有の 3 つの問題を挙げる (p.1)。(1) 正常終了しても視聴者に見える結果が正しいとは限らない。(2) 生のフレームや音声をコーダーの履歴に足すと文脈が肥大し、長期のコード保守が劣化する。(3) 最終のフル解像度の描画だけを講評すると、早期の設計ミスが全面書き直しになり、版をまたいだ追跡もできない。
- 知覚をコーダーの文脈から切り離す（VideoNexus [26] の発想を、固定の完成動画への質問応答から「変化し続ける下書きの制作」へ拡張）(p.2)。
- 新規要素は、複数の時計を扱う統一メディア表現、モダリティを必須とする検証、版をまたいだ比較、決定的な信号プローブ、軽量な段階プロトコルの 5 点 (p.3)。
- 描画エンジン別のアダプタを要さず、3D WebGPU/Canvas、React/Remotion、Cairo、Manim、SVG ゲームシミュレーション、TTS/FFmpeg 音声に同じ 7 つのプリミティブを使う (p.2, Appendix D は p.15)。MCP で Claude Code と Codex CLI に提供する (p.2)。

### 手法

**3.1 分離された知覚ループ**(p.3-4)
- コーディングエージェントは公開ブリーフ B と読み取り専用アセット A={A1..Am}から、各ステップ t=1..T でコードベース P_t と推論文脈 C_t を保ち、描画 M_t = R(P_t, ω_t)（ω_t は描画範囲。1 枚のデザインフレーム、Shot 2 の 3 秒プレビュー、混合音声つきラフカット等）を生成する (p.3)。
- 結合型のループでは、時間幅 Δt・フレームレート f の観測が C_t に生トークンを追加する。C_{t+1} = C_t ⊕ a_t ⊕ o_t^coupled、|o_t^coupled| ≈ Δt(f τ_v + τ_a)（τ_v, τ_a は 1 フレームと 1 秒の音声のトークンコスト）。これが数百行のコードと並んで蓄積され、注意コストが上がり長期のプログラミングを損なう (p.3-4)。
- 分離型では生メディアは C_t に入らない。各知覚クエリは状態を持たないワーカー Φ（隔離された短命の文脈）またはローカルの決定的な解析器 Ψ に送られ、簡潔な構造化 Finding f_t = Φ(E(M_t, σ_t), q_t)（|f_t| ≪ |E(M_t, σ_t)|）を返す。E は標本化仕様 σ_t のもとで有界な抜粋を取り出す (p.4)。
- Finding は (id, verdict, summary, V) を持ち、証拠 V は時間区間・モダリティ μ∈{visual, audio}・正規化ボックス b^box∈[0,1]^4 で局所化される。フレームと音声は呼び出しの中だけに残り、終了後に破棄される (p.4)。

**3.2 統一マルチクロック下書き表現**(p.4-5)
- Media 仕様 σ = (path, [s,e], t_offset, μ, f_req, crop, S_src) で、入力の 45 秒素材・静止画のキャラクターシート（1920×1080）・Scene 3（フィルム上 12.0 s 開始）のみの 4 秒プレビュー・30 秒のラフカットを同じ形で扱う (p.4)。
- 3 時計の時間写像: 区間 [s,e] はパスのソース時計で与え（静止画は s=e=0）、知覚モデルに見せるクリップは自身の抜粋時計 τ∈[0,e−s] で 0 から始める（事前にカットしたクリップでタイムスタンプを幻覚させないため）。証拠区間 [a_i,b_i] はソース範囲 [s+a_i, s+b_i] に決定的に戻し、t_offset があれば映画タイムライン [t_offset+s+a_i, t_offset+s+b_i] に写像する (p.4)。
- Crop-before-scale 拡大: crop=[x,y,w,h]（ソース画素）を原寸で切り出してから拡大する（上限は動画 1280 px・静止画 2048 px）。ボックスは切り出し後の画面に対する相対値 (p.5)。
- 適応サンプリングとモダリティルーティング: μ=auto ならコンテナを調べ audiovisual/visual/audio を選び、視覚と音が同時に要る場合のみ両ストリームを送る。実効フレームレートは f_eff = min(f_req, f_max, B_frames/(e−s), f_native)、f_max=16 fps (p.5)。
- 不変スナップショットと来歴キャッシュ: サンプリング中のファイル安定性を検査し、SHA-256 で識別される不変の抜粋を保存し、宣言された編集可能ソース S_src（例 scene.py）の SHA-256 を記録する。同じバイト列・同じパラメータの再クエリはタスク内 Finding キャッシュから返す (p.5)。

**3.3 7 つの知覚・検証プリミティブ**(p.5-6, Table 4 は p.13)
- I. 資産や下書きに何があるか（粗→細の探索）:
  - describe_media: 1 fps のシーン・文字・音の索引（静止画ならレイアウト）。疎なサンプリングで見落とした事象を「無い」と扱わないよう指示する。
  - locate_event: 対象の物体・動作・音を探す。疎な走査（f_eff < 8 fps）では最大 2 つの候補窓を 8 fps で自動再クエリし、開始点とカットを特定する。
  - inspect_segment: 選んだ窓または画素クロップへの診断質問に 4 fps で答え、最大 6 枚の証拠フレームをコーダーに返せる。
  - transcribe_speech: 音声のみを送り、タイムスタンプ付きの逐語の発話を返す (p.5)。
- II. 下書きは要件を満たすか: check_requirement は 1 つの観測可能な主張（既定 2 fps）を、その引用元と必須モダリティ M_req⊆{visual, audio} とともに検査する。主張は直接渡すか production plan 内の requirement_id で参照する。inputs/ 内のパスは拒否され、検証は常に制作された下書きに向く。決定的な後検証は、V=∅ または M_req が μ(V) に含まれない場合に v_final=uncertain、それ以外は ŷ（pass/fail/uncertain）とする（式 6）。μ(V) は、抜粋を超える区間や不正ボックスの証拠を捨てた後に計算する。例として「ナレーターが 'peak' と言うときピークのマーカーが見える」は {visual, audio} を要し、音声が無い・視覚証拠だけの場合は uncertain になる (p.5)。
- III. 参照に合うか・編集で直ったか: compare_media は 2 つの抜粋 [E0,E1] を 1 回の呼び出しで、それぞれ独自の 0 始まりの時計に置き、両方の証拠を要求する（無ければ uncertain）。参照モードは参照画像・クリップ E0 と下書き E1 を指定の注目属性（レイアウト・カメラ経路・パレット・振付）で比較し changed/unchanged/uncertain を返す。改訂モードは以前の欠陥の finding_id を取り、その失敗時に保存した不変の抜粋（ハッシュ検証後）を新しい描画と組にして、resolved か persists かを問い、近傍の退行も報告する。親 Finding の必須モダリティを継承する。SHA256(M0)=SHA256(M1) なら resolved を unchanged に落とす（再描画されていない編集を捕捉）。台帳は宣言した source_files のハッシュを差分し、欠陥を コード編集とその解決に結びつける (p.5-6)。
- IV. ファイルは再生可能で信号仕様に合うか: probe_media は ffprobe/[[wiki/entities/ffmpeg|ffmpeg]] でローカル実行し、API を呼ばない。ストリームのメタデータに加え 4 つの測定を行う。厳密な全ストリームデコード（ffmpeg -xerror）、ラウドネス（統合ラウドネス・ラウドネスレンジ・トゥルーピーク）、無音（−50 dB 未満が 0.25 s 以上続く区間）、モーション（正確なフレーム数・凍結フレームの最長連続・ループ継ぎ目のための最初と最後のフレームの RGB 差）(p.6)。

**3.4 段階的制作プロトコル**(p.6)
- Stage 0 プランゲート（plan_production）: ブリーフを読み inputs/ を列挙した後、コード編集・描画・メディア呼び出しの前に（実行時の PreToolUse ゲートで強制）計画 (G, D, Q, B_beats, C_choice, r_first, p_min) を記録する。各要件 r∈Q はブリーフからの逐語引用（B に対しプログラム的に検査）、観測可能な現象、必須モダリティを持ち、順序付きビート 1 つ以上に結び付く。ユーザーの依頼とエージェントに任された創作上の選択 C_choice を分け、最もやり直しが大きくなる最高リスクの要件 r_first と、それを試せる最小の描画 p_min を名指しする。
- Stage 1 プレビュー（stage=preview）: 不慣れな資産を探索し、p_min（タイポグラフィやキャラ設計なら静止画、動きやカメラなら短いクリップ、ナレーション同期なら視聴覚スライス）を描画して r_first を検査してから残りのビートを作る。
- Stage 2 組み立て（stage=assembly）: 順序・遷移・字幕の可読性・音声とグラフィクスの同期など、ショット間の性質を安価なラフカットで検証する。
- Stage 3 修復（stage=revision）: uncertain は推測編集ではなく窓・フレームレート・クロップ・モダリティの見直しにつなげ、fail は修正箇所を示す。影響した範囲を再描画し compare_media(finding_id, media) で resolved と近傍のずれを確認する。
- Stage 4 検証つき納品（stage=final）: エンコード済み MP4 に probe_media を実行し、合成やミキシングで壊れうる要件を再検証し、不変の出力をソースと再生可能な描画コマンドと共に登録して提出する。

**付録のインタフェース詳細**(p.13-15)
- Table 4 の 7 プリミティブ（検証値集合・目的）と Table 5 の MCP インタフェース全体は下記「付録表」に転記した。
- 共通の Media オブジェクト: path（必須）、start/end（既定 0 と None。0 ≤ start < end ≤ duration、静止画は省略）、timeline_offset、modality（"auto"|"visual"|"audio"|"audiovisual"）、fps（0 < fps ≤ 16、フレーム予算 B_frames は本番ワークフローで 128、スキーマ既定は 256 で自動的に上限化）、crop、source_files（最大 32 個、検査時に SHA-256）(p.13-14)。
- locate_event は事象境界の不確実区間を返す。refine=True かつ疎な走査（f_eff < 8 fps）のとき、候補窓を ±1/f_eff 秒で広げて最大 2 つ 8 fps で再クエリする。inspect_segment の evidence_frames=True は、知覚モデルが見た定フレームレート抜粋から代表 JPEG を最大 6 枚コーダーに返す。transcribe_speech は映像トラックを捨てて軽量 Opus 音声（audio/ogg、64 kbps）のみ送り、不明瞭な語に印を付け、音声トラックが無ければモデル呼び出しなしでローカルに答える。compare_media は両方の抜粋に証拠引用を要求し、改訂モードでは親 Finding の required_evidence モダリティを両方に要求する。probe_media はコーデック・解像度・フレームレート・サンプルレート・チャンネル・長さも報告する。plan_production は、ビートに結び付かない要件・逐語でない引用・不正な inputs/ パスについて、重複排除した診断を 1 ターンで返す (p.13)。
- 決定的な Finding 検証規則（media_worker.py の構造化 JSON 応答 {summary, verdict, evidence} が state.json に入る前に 5 つを通る）(p.14-15): (1) 抜粋インデックスの範囲（単一メディアは 0、compare_media は {0,1}）。(2) 時間とモダリティの包含（0 ≤ start ≤ end ≤ duration+10^-3、抜粋のトラックと整合）。(3) 正規化ボックスの妥当性（視覚証拠のみ、0 ≤ x1 < x2 ≤ 1、0 ≤ y1 < y2 ≤ 1）。(4) 抜粋間・モダリティ間の完全性（抜粋に証拠が無い、または必須モダリティの証拠が欠ければ uncertain に格下げ）。(5) 比較モードとバイト同一性のガード（参照モードは resolved/persists を出せず、改訂モードで SHA256 が同一なのに resolved なら unchanged に格下げ）。
- 制作ワークフローの方針（システムプロンプトに追加する 5 段階の短い指針）(p.15): (1) prompt.txt・task.json・入力一覧を読み plan_production で引用された要件と創作選択を分け、最高リスクの判断を試せる最小描画を選ぶ。(2) 不慣れな入力資産を describe_media / locate_event / transcribe_speech / inspect_segment で解決する。(3) 最小プレビューを早く描画し stage=preview で first_requirement を検証してから拡張する。(4) 残りのビートを組み立て、カット境界と音声・映像同期を stage=assembly で検査し、コード修復を compare_media(finding_id, media) で検証する。(5) エンコード済み納品ファイルに probe_media と stage=final の検査をかけてから register_artifact と submit_delivery を呼ぶ。
- エンジン別アダプタ不要の例 (p.15): ヘッドレスブラウザ・対話的 3D（Playwright、HTML/CSS、Three.js、React/Remotion）はビューポート静止画や短いクリップでレイアウトの可読性・3D カットアウェイの構図・CSS/Canvas のイージングを事前に確認する。Python のベクタ・科学・ゲームシミュレーション（Cairo、Pillow、SVG、Manim）は座標幾何・数式表記・スプライト状態遷移を早期に確認し、compare_media(reference, focus) で参照ビジュアルや動きの仕様に合わせる。ナレーション・音楽駆動（edge-tts、SciPy 合成、FFmpeg フィルタグラフ）は transcribe_speech・視聴覚 check_requirement・probe_media(loudness, silence) で音声とグラフィクスのタイミングとクリーンなミックスを強制する。
- 実行時の隔離（Appendix E, p.15）: 各タスクは隔離された Linux のユーザー・マウント・PID 名前空間と専用の CLI 設定ディレクトリ、固定の MCP 設定で動く。perception_gate.py フックが PreToolUse を横取りし、判断を perception_gate.jsonl に記録して次を拒否する。(i) 画像・音声・動画・PDF のバイナリへの直接 Read、(ii) サブエージェントや別 MCP の呼び出し、(iii) workspace/ 外や読み取り専用の workspace/inputs/ への書き込み、(iv) 外部モデルのエンドポイント呼び出しや API 資格情報の参照を試みるシェルコマンド。公式の rubric と VLM/シーン判定器はタスクのファイルシステムの外にあり、run.json が終了状態になり納品 MP4 のハッシュが固定された後にのみ実行される。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベンチマーク | VibeVideoBench [10]、239 タスク・12 の英中制作カテゴリ（データ物語、論文解説、モーショングラフィクス、対話的 3D デモ、ゲームシミュレーション、物語アニメーション、参照ガイド再構成、音楽駆動編集など）| (p.6-7) |
| タスク条件 | 自然言語ブリーフ + 読み取り専用アセット。ピクセル生成 API は呼べず、再生可能な MP4 と編集可能なソースリポジトリを納品する | (p.7) |
| 判定器 | 公式マルチモーダル判定器 2 つ（Gemini 3.8 Flash と Gemini 4 Argon）。等重み平均と判定器別の結果を報告 | (p.7) |
| L1 | 技術的納品仕様への準拠（%） | (p.7) |
| L2 | 数千の二値 rubric 項目の合格率（%） | (p.7) |
| L3 | 5 つの知覚次元を 1〜5 で評価: VQ（Visual Quality）、VA（Visual Aesthetics）、CL（Content Logic）、TM（Timing & Motion）、AQ（Audio Quality / A-V Sync）と、その平均 | (p.7) |
| コーディングモデル | Claude Opus 5.5・Claude Sonnet 5.5（Claude Code、claude -p、effort max）、GPT-6 Astra（Codex CLI） | (p.7) |
| 実行環境 | 分離された 16 vCPU の Linux 名前空間、同一の描画ライブラリ、読み取り専用入力（0444）| (p.7) |
| + VibeVideoAgent の実行 | 同一の MCP サーバと、生メディアの直接 Read・サブエージェント・アドホックな外部 API 呼び出しを遮断する PreToolUse フックを登録。知覚は 7 つの監査済みプリミティブのみ。実行時間・プロバイダートークン・リトライを記録 | (p.7) |
| 知覚モデル | Gemini 3.8 Flash（gemini-3.8-flash）に固定 | (p.7) |
| 比較 | 各 + VibeVideoAgent 納品を、同じタスクの公式 Native Agent と対にする。コンポーネントの ablation は Claude Opus 5.5 を 36 タスクの診断サブセットで実施 | (p.7) |
| 評価の隔離 | 隠し rubric と判定器は作成環境の外に置き、出力 MP4 とソースのスナップショットを SHA-256 で固定した後にのみ実行 | (p.7) |
| 学習 | なし（training-free）。モデル規模・データ量・GPU 時間の記載は本文に無い | (p.1) |

### 主結果

**Table 1: VibeVideoBench 主結果（239 タスク・12 カテゴリ）。各コーディングモデルの公式 Native Agent と + VibeVideoAgent（Gemini 3.8 Flash 知覚）を同一サンドボックスで比較。スコアは公式 Gemini 3.8 Flash と Gemini 4 Argon の平均（L1/L2 は %、L3 は 1〜5）。太字は良い方の構成。**

| Coding backbone | Configuration | L1 Spec↑ | L2 Rubric↑ | VQ↑ | VA↑ | CL↑ | TM↑ | AQ↑ | L3 Mean↑ |
|---|---|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | Native Agent | 99.92 | 98.87 | 4.04 | 4.08 | 4.09 | 4.03 | 3.89 | 4.03 |
| Claude Opus 5.5 | + VibeVideoAgent | 98.59 | 99.35 | 4.37 | 4.43 | 4.46 | 4.42 | 4.45 | 4.43 |
| Claude Sonnet 5.5 | Native Agent | 99.18 | 96.36 | 3.97 | 4.02 | 4.03 | 3.96 | 3.85 | 3.97 |
| Claude Sonnet 5.5 | + VibeVideoAgent | 95.75 | 94.61 | 3.98 | 4.05 | 4.15 | 4.07 | 4.25 | 4.10 |
| GPT-6 Astra | Native Agent | 98.93 | 98.67 | 4.07 | 4.09 | 4.08 | 3.98 | 3.94 | 4.03 |
| GPT-6 Astra | + VibeVideoAgent | 99.51 | 99.15 | 4.26 | 4.31 | 4.29 | 4.20 | 4.26 | 4.27 |

(p.6, Table 1。OCR の HTML 表を pdftotext と突き合わせて確認。太字の位置は OCR・pdftotext では判別できず、本文の「Opus が最高の L2・L3（全 5 次元で 4.37〜4.46）、Astra が最高の L1」(p.7) で補足する。L1 は Opus Native の 99.92 が最大で、Astra の + VibeVideoAgent は 99.51。本文の「Astra が最高 L1」は + VibeVideoAgent 構成間での記述と読める。)

再計算（差分）: L3 Mean は Opus +0.40、Astra +0.24、Sonnet +0.13（本文と一致、p.7）。AQ は Opus +0.56（4.45−3.89）、Sonnet +0.40（4.25−3.85）、Astra +0.32（4.26−3.94）で本文と一致 (p.7)。L2 は Opus +0.48 pp、Astra +0.48 pp（99.15−98.67）、Sonnet −1.75 pp（94.61−96.36）、L1 は Opus −1.33 pp、Sonnet −3.43 pp、Astra +0.58 pp（99.51−98.93）。

本文の主張 (p.7):
- (i) 最大の向上は時間・クロスモーダル。AQ はすべてのモデルで最大（Opus +0.56、Sonnet +0.40、Astra +0.32）、次いで TM と CL。ネイティブは有効な FFmpeg/TTS パイプラインを書いてもナレーションが遷移より遅れる・ショット境界で切れる・無音が残ることが多く、モダリティ必須の check_requirement・transcribe_speech・probe_media が制作中に露呈させる。
- (ii) 向上は 1 つの判定器に依存しない。Gemini 3.8 Flash は知覚モデルであり判定器の 1 つでもある。この判定器では L3 が Opus で 4.14 → 4.60（124 勝 11 敗）、Sonnet で 4.10 → 4.43、Astra で 4.11 → 4.59（121 勝 16 敗）。独立でより厳しい Argon 判定器では Opus が L2 を 0.80 pp（98.36% → 99.15%）、L3 を 0.33（3.91 → 4.25、132 勝 37 敗）上げ、Astra の L2 は 98.38% → 99.00%。
- (iii) インタフェースは CLI 実行環境をまたいで転移する。Opus は Table 1 で最高の L2 と L3、Astra は最高の L1 を得て、同じ MCP が Claude Code と Codex CLI の両方で働く。

**Table 2: 文脈分離と修復ファネルのテレメトリ（タスクあたり）。ワーカー呼び出し・Findings・サンプルされたメディアは短命な知覚文脈に留まる。Coding Out Tok はコーディングモデルの出力トークン。後ろ 3 列は段階的検証と修復の収束を追う。**

| Coding backbone | Calls / Findings | Sampled Media (Fr. / Audio) | Coding Out Tok / Task | Preview Gate Checked (%) | Failed Checks Edited (%) | Dual-Clock Resolved (%) |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 12.0 / 6.2 | 386 / 171 s | 147.9k | 93.9‡ | 77.4 | 58.3 |
| Claude Sonnet 5.5 | 12.2 / 7.8 | 303 / 138 s | 206.8k | 84.3 | 75.3 | 42.5 |
| GPT-6 Astra | 50.6 / 23.1 | 1,297 / 660 s | 179.3k | 100.0 | 84.2 | 65.6 |

‡ 93.9%（138/147）は受理されたワーカー Findings のある軌跡での値で、全 239 タスクでは 57.7%。上流の plan_production は 3 モデルとも全タスクの 100.0% で成功 (p.7, Table 2)。

**検証頻度と編集粒度（Table 2 のテレメトリが示す 3 つの挙動）**(p.7)
- Claude Opus 5.5: 選択的に検査し小さなパッチを当てる（L2 +0.48 pp、L3 +0.40）。失敗した検査の 77.4%（171/221）の後に編集し、二重時計の再検査の 58.3%（88/151）を解決、3 モデルで最小のコーディング出力。Argon 判定器では物語アニメ [N*] の 26 タスクすべてで L2 100.00%、論文解説（PA*）で L2 が 3.03 pp 上がる。
- GPT-6 Astra: 頻繁に検査し多数の改訂にわたってパッチを当てる（L1 +0.58 pp、L2 +0.48 pp、L3 +0.24）。タスクあたり 50.6 回のワーカー呼び出しで、二重時計の解決率が最高（65.6%、419/639）。出力トークンは 7.0 版（各約 25.7k）に分散し、見逃した rubric 項目を直す局所的な diff で、動くコードを触らない。
- Claude Sonnet 5.5: 欠陥を見つけるが粗く直す（L3 +0.13、L2 −1.75 pp）。312 件の fail と 214 件の uncertain を出し、それに対処して AQ が 0.40 上がる。しかし最大のコーディング出力で、改訂比較の 42.5%（34/80）しか解決しない。単一関数をパッチせず描画スクリプト全体を書き直しがちなため。書き直しはペーシングと同期を改善するが副次的な静的ディテールを失う（Argon L2 で 95.87% → 92.37%）(p.7-8)。したがって知覚フィードバックが L2 と L3 を同時に改善するのは、エージェントが編集を局所に保つときだけ (p.8)。

### Ablation・分析

**診断サブセット**(p.8, Appendix F は p.16)
- Native Opus 5.5 で 80% 超のタスクがすでに L2 100% に達するため、ランダムサブセットでは差が出にくく、VibeVideoAgent の利得で選ぶと選択と平均への回帰でバイアスがかかる。そこでネイティブのベースライン診断と公開タスクメタデータだけから、ablation の実行前に決定的に 36 タスク（ベンチマークの 15%）を作った（treatment-blind・capability-stratified）。
- 4 つの層（p.8, p.16）: rubric ボトルネック（12 タスク。複数制約のブリーフで Native L2 < 98.0%、上流の要件分解と引用検証を負荷する）、参照ベースの資産（8。inputs/ に外部の動画・画像・音声があり Native L3 の低い順、粗→細の探索と参照モードの compare_media）、視聴覚・時間のボトルネック（10。音声必須でベースライン L3 と AQ が最低、モダリティ必須の check_requirement・transcribe_speech・probe_media）、中央値ベースラインのガードレール（6。主要カテゴリ（D, W, ZH）の標準タスクで Native L2 = 100%・Native L3 の中央値 ≈ 4.00、閉ループ検査が既に準拠した下書きを編集しすぎないことの確認）。

**Table 3: 36 タスクの treatment-blind・能力層別サブセットでのコンポーネント ablation（Claude Opus 5.5、Gemini 3.8 Flash 知覚、二判定器平均）。(a) 個別プリミティブの除去。(b) 7 プリミティブを保ったまま段階的制作プロトコルを除去。**

| Ablation variant | L1 Spec↑ | L2 Rubric↑ | VQ↑ | VA↑ | CL↑ | TM↑ | AQ↑ | L3 Mean↑ |
|---|---|---|---|---|---|---|---|---|
| (a) Native coding agent (no perception tools) | 100.00 | 96.06 | 3.87 | 3.90 | 3.89 | 3.76 | 3.80 | 3.84 |
| (a) VibeVideoAgent w/o check_requirement | 98.43 | 98.35 | 4.27 | 4.26 | 4.31 | 4.26 | 4.33 | 4.29 |
| (a) VibeVideoAgent w/o compare_media | 97.38 | 99.11 | 4.20 | 4.37 | 4.39 | 4.26 | 4.28 | 4.30 |
| (a) VibeVideoAgent w/o probe_media | 95.81 | 99.03 | 4.26 | 4.33 | 4.40 | 4.31 | 4.36 | 4.33 |
| (b) Tools-Only (w/o plan gate & preview gate) | 98.95 | 99.03 | 4.26 | 4.27 | 4.43 | 4.29 | 4.34 | 4.32 |
| (b) VibeVideoAgent (Full) | 98.43 | 99.50 | 4.34 | 4.41 | 4.46 | 4.39 | 4.41 | 4.40 |

(p.8, Table 3。行見出しの (a)/(b) は原表のグループ見出しを各行に展開した。)

再計算: Full の L2 は Native より 3.44 pp 高く（99.50−96.06）、L3 Mean は +0.56（4.40−3.84）で本文と一致 (p.8)。w/o check_requirement の L2 低下は 1.15 pp（99.50−98.35）、Tools-Only の L2 低下は 0.47 pp（99.50−99.03）、w/o probe_media の L1 低下は 2.62 pp（98.43 の Full に対し 95.81）で本文と一致。w/o compare_media の L1 は 97.38（Full 比 −1.05 pp、本文に記述なし）。w/o check_requirement の CL（4.31 vs 4.46）と VA（4.26 vs 4.41）はいずれも 0.15 低下で本文と一致。

要素ごとの所見 (p.8):
- Full は L2 最高（Native より 3.44 pp 上。Argon では 94.28% → 99.11%）かつ L3 全次元で最高（L3 Mean +0.56）。各 ablation は出力の別の側面を損なう。
- check_requirement を外すと rubric の精度と整合が最も落ちる。L2 が 1.15 pp 低下（Argon では 1.73 pp）、CL と VA が各 0.15 低下。引用された主張と必須の音声・視覚の証拠が無いアドホックな検査は、微妙な制約を見逃し単一モダリティからの推測を受け入れる。
- compare_media を外すと修復とタイミングが落ちる。L3 は 4.30 に低下し、VQ・TM・AQ の低下が最大。失敗した検査の後に編集が入る割合が 94.0%（47/50）から 78.3%（65/83）に下がり、動きの修正・参照との不一致・編集で入った音声のずれが未検証になる。
- probe_media を外すと再生可能性が落ちる。L1 が最大に低下（−2.62 pp）し、Argon で L3 が 0.16 低下する。疎なフレーム標本は、厳密なデコード・LUFS ラウドネス・−50 dB 無音・凍結フレーム解析の代わりにならない。
- 段階プロトコルを外す（Tools-Only: 7 プリミティブは残し plan_production とプレビューゲートを外す）と、L2 が 0.47 pp（Argon で 1.05 pp）低下し、L3 は 4.32 に。プレビューゲート順守は 97.2% から 0.0% に、二重時計の解決は 70.6%（24/34）から 52.2%（12/23）に落ちる。検証されていないレイアウトやリグの選択が、高くつく後半の書き直しになるため。

**文脈分離**(p.8)
- タスクあたり、知覚ワーカーは Opus 5.5 で 386 フレーム・171 秒の音声、Sonnet 5.5 で 303 フレーム・138 秒（プロンプト 75.2k トークン）、GPT-6 Astra で 1,297 フレーム・660 秒（プロンプト 335.0k トークン）を、コーディングセッションの外で処理する。state.json に保存される Findings の平均は 0.3k〜1.4k トークンにとどまる。
- 同じメディアを 30〜50 ターンのコーディング履歴で再生すると、タスクあたり数千万の入力トークンになると論文は見積もる（試算の根拠式は未記載）。
- 単一ターンの応答サイズを正確に測った 8 タスクスイート（Appendix G）では、返された Findings は知覚されたメディアより 6.5 倍小さい（長尺の解説 PA02 では 12.0 倍）。L2 は 90.2% → 96.0%（Flash）、85.0% → 94.5%（Argon）。

**Table 6（付録 G）: 8 タスクの診断用ペイロード圧縮と二判定器監査（Claude Opus 5.5 + VibeVideoAgent、CC 2.1.325 と、アーカイブ済みの公式 Native Opus 5.5 ロールアウト v4_claude_opus_sub の比較）。タスクは 5 つの開発ケース（W0448, W0100, D0032, D0054, D0060）と、生成前に paired ベースライン合格率が最低のタスクとして選んだ 3 つの held-out 難ケース（W0154, R0009, PA02）。Calls (Find.)/Fr. はワーカー呼び出し総数・決定的な後検証後に受理された Findings・標本フレーム。Perceived と Returned は、受理 Findings に対する Gemini 3.8 Flash プロンプトトークン（全ワーカー試行の平均 38.1k）と、直列化した MCP Finding JSON 全体のトークン（≈ 4 B/token、証拠フレーム JPEG は要求なし）を比較。L3 は 1〜5 の次元の平均（ブリーフが無音納品を許す W0448 と W0154 では AQ を除く）。†は held-out 難タスクで、L2/L3 は Native → Ours。**

| Task | Calls (Find.) / Fr. | Perceived | Returned | Flash L2 (%) | Flash L3 | Argon L2 (%) | Argon L3 |
|---|---|---|---|---|---|---|---|
| W0448 | 13 (12) / 412 | 32.1k | 5.8k (5.5x) | 76.0→96.0 | 3.60→4.75 | 95.8→95.8 | 3.60→3.75 |
| W0100 | 6 (5) / 180 | 15.2k | 2.2k (6.8x) | 95.5→100.0 | 3.60→4.00 | 89.6→88.7 | 3.20→3.40 |
| D0032 | 15 (11) / 243 | 16.7k | 5.1k (3.3x) | 100.0→100.0 | 4.00→4.00 | 100.0→100.0 | 5.00→4.80 |
| D0054 | 17 (15) / 362 | 39.7k | 8.4k (4.7x) | 100.0→100.0 | 4.00→4.00 | 100.0→100.0 | 4.00→4.00 |
| D0060 | 14 (8) / 362 | 25.0k | 4.5k (5.6x) | 100.0→100.0 | 5.00→5.00 | 100.0→100.0 | 3.80→4.00 |
| W0154† | 5 (4) / 100 | 9.1k | 2.0k (4.4x) | 62.7→83.1 | 2.40→3.75 | 13.8→84.8 | 1.60→3.50 |
| R0009† | 14 (13) / 562 | 42.8k | 7.0k (6.1x) | 92.7→92.7 | 3.60→4.80 | 91.9→92.1 | 3.60→3.80 |
| PA02† | 13 (13) / 1106 | 105.6k | 8.8k (12.0x) | 94.5→96.4 | 4.00→5.00 | 89.3→94.5 | 3.80→3.80 |
| Mean (8) | 12.1 (10.1) / 416 | 35.8k | 5.5k (6.5x) | 90.2→96.0 | 3.77→4.41 | 85.0→94.5 | 3.58→3.88 |

(p.16, Table 6。OCR の HTML 表を再計算し、Flash L2 の Native 平均は (76.0+95.5+100+100+100+62.7+92.7+94.5)/8=90.2 で一致。)

† held-out の難タスク。stage=preview ゲートは 8/8（100%）のタスクで検査された (p.16, Table 6)。

付録 G の本文 (p.16): エージェントは 8 タスクすべてで上流の plan_production と stage=preview ゲートを通過し、evidence_frames の添付を要求せず、コーディング文脈は純粋にテキストのまま。タスクあたり平均 12.1 回のワーカー呼び出しのうち 10.1 回が受理 Findings になり、約 2.0 回は証拠が抜粋範囲外になるため決定的な Finding 検証器に却下される。短命なワーカー呼び出しはタスクあたり 35,767 のマルチモーダルプロンプトトークン（長尺論文解説 PA02 では 1,106 フレーム・884 s のナレーションで最大 105,606）を取り込み、コーディングセッションには直列化 Finding 5,465 トークンだけを返す。1 パスで 6.5 倍の削減（PA02 で 12.0 倍）で、複数ターン履歴の再生を考慮する前の値。これらの難しい診断ケースで L2 は Flash で 90.2% → 96.0%（L3 3.77 → 4.41）、Argon で 85.0% → 94.5%（L3 3.58 → 3.88）に上がり、held-out の難タスク W0154 では 71.1 pp（13.8% → 84.8%）の向上を含む。

**付録表（Table 4 と Table 5）**

Table 4: VibeVideoAgent の 7 つの制作プリミティブ。最初の 6 つは分離された知覚ワーカーを有界な抜粋に呼び、probe_media はローカルホストで決定的に動きモデルを呼ばない (p.13, Table 4)。

| Role | Primitive | Verdict set | Primary in-production purpose |
|---|---|---|---|
| I. Coarse-to-fine exploration | describe_media | observed, uncertain | 1 fps の全体タイムライン索引または静止画のレイアウト概観 |
| I. Coarse-to-fine exploration | locate_event | observed, uncertain | クエリ検索 + ≤2 窓の自動 8 fps 精査 |
| I. Coarse-to-fine exploration | inspect_segment | observed, uncertain | 焦点を絞った局所・クロップ Q&A（既定 4 fps）+ ≤6 枚の証拠フレーム |
| I. Coarse-to-fine exploration | transcribe_speech | observed, uncertain | 原語・タイムスタンプ付きの音声のみの書き起こし |
| II. Sourced contract check | check_requirement | pass, fail, uncertain | 強制された複数ストリーム証拠で、出典付きの主張 1 つを検査 |
| III. Dual-clock comparison | compare_media | resolved, persists, changed, unchanged, uncertain | 参照と下書きの照合、または finding_id に固定した改訂検証のため、2 つの独立な時計を整列 |
| IV. Signal probing | probe_media | measured JSON | ローカルのストリーム仕様・厳密デコード・LUFS ラウドネス・−50 dB 無音・同一フレーム連続・RGB ループ継ぎ目差 |

Table 5: VibeVideoAgent MCP インタフェース全体。管理系（plan_production, register_artifact, submit_delivery, status）はモデル呼び出しなしでローカル実行 (p.14, Table 5)。

| Tool | Key arguments | Returned payload and invariants |
|---|---|---|
| plan_production | goal, deliverables, requirements, beats, creative_choices, firstRequirement, preview, risk | 各 prompt_quote を prompt.txt に対し検証し、要件からビートへの完全な被覆（重複排除した診断）を確認して、コーディングと描画のロックを解除する |
| describe_media | media, focus | 1 fps の疎なシーン・文字・音のタイムラインまたは静止画レイアウト。ナビゲーション専用 |
| locate_event | media, query, refine=True | 境界区間つきの候補出現 + 最大 2 つの自動 8 fps 精査 Findings |
| inspect_segment | media, question, evidence_frames=False | 4 fps の局所診断 Finding。任意で ≤6 枚の CFR 標本 JPEG を MCP 応答に添付 |
| transcribe_speech | media | 64 kbps Opus 音声のみを抽出し、タイムスタンプ付きの逐語セグメントと言語タグを返す（無音なら API 呼び出しなし） |
| check_requirement | requirement_id, media, stage∈{preview, assembly, final} | 計画された観測可能物・prompt_quote・必須証拠モダリティを引き、inputs/ のパスを拒否し、pass/fail/uncertain を返す |
| compare_media | media, (reference+focus) ⊕ finding_id | [E0,E1] の二重時計比較。required_evidence を継承し、changed_declared_sources を追跡し、同一 SHA の resolved を遮断する |
| probe_media | path, measurements ⊆ {decode, motion, loudness, silence} | ローカル ffprobe/ffmpeg のストリーム仕様・厳密デコード検査・LUFS とトゥルーピーク・−50 dB 無音区間・凍結連続・RGB 継ぎ目差 |
| register_artifact | video, source_files, render_command, role="output" | 不変の 0444 MP4 とソースツリーを SHA-256 マニフェスト付きで artifacts/vXXXX/ にスナップショット（任意で repair_id, runtime_trace） |
| submit_delivery | artifact_id=None, notes='' | 全ストリームのデコード・納品仕様・プレビューゲート完了（または明示の例外メモ）を検証し、verification.json を書く |
| status | （なし） | 記録済みの production_plan・累積の観測予算・登録済み成果物・workflow_checks 台帳（文脈圧縮を生き延びる）を返す |

**質的な軌跡（Appendix H, Figure 3・4, p.17-18）**
- 対象は VibeVideoBench のタスク W0448（Claude Opus 5.5）。20.0 s（1920×1080、30 fps）の無言の人生物語を 6 段階（Childhood, Youth, 9–5, Family, Aging, Farewell）で作る課題で、赤いボタン（#D94C3A）が映像の冒頭と末尾に現れ、シームレスなループになる (p.17)。
- コードを書く前に plan_production が 7 つのビートにわたる 13 個の逐語引用の要件を抽出し、多年齢のキャラクター同一性（R_identity）を最高リスクの判断とする。最初に 1 枚のラインナップ静止画（previews/lineup.png）を check_requirement(stage=preview) で検証して pass（box [0.07, 0.44, 0.55, 0.82]）。検証したリグを最初の 600 フレームの映画 v1.mp4 に拡大すると、冒頭・オフィス・老いの検査は通るが、組み立て段階の検査で 3 つの fail が出る (p.17)。
  - Youth（[4.18, 5.05] s、box [0.69, 0.48, 0.81, 0.82]）: 主人公がバックパックを受け取り、肩に掛けず手に提げたまま。
  - Family（[9.90, 11.65] s）: 立ち上がる前にノート PC の蓋が閉じない（[9.90, 10.65] s）、子 C が画面外から走って入らず既に戸口で待っている（[10.90, 11.65] s）。
  - Farewell（[17.38, 19.00] s）: コートは空の椅子の横のスタンドに掛かる。エージェント自身が書いたより厳しい観測可能物（「draped on it」）には失敗するが、逐語の prompt_quote（「Beside an empty chair, place P's coat」）は満たす。check_requirement が両方の文字列を保持するので、エージェントはプロンプトに従う Farewell の演出を保ち、submit_delivery.notes にその旨を記す。
- Youth と Family の本当のバグ 3 つについて project/render.py をパッチし、v2.mp4 を描画して、以前の Finding ID で compare_media を呼ぶ。アーカイブ済みの v1 抜粋に対し二重時計の再検査が 2 つとも resolved（R_youth は [4.68, 6.18] s、R_family は [9.90, 10.40] s と [11.15, 11.65] s）(p.17)。Figure 3・4 の図中では、パッチは bag.anchor = hand_R → bag.anchor = shoulder; strap=on、蓋が [9.90, 10.40] s で閉じ、C が [11.15, 11.65] s で走り込むと注記されている (p.18)。
- その後 R_end_zoom を stage=final で、終端の抜粋 [18.50, 20.00] s 単独で検査する（[18.60, 20.00] s の先の呼び出しは決定的な後検証に却下された）。check_requirement は赤へのズーム（[19.13, 19.88] s）を確認するが、冒頭のズームアウトがその窓の外にあるため、pass を推測せず uncertain を返す。probe_media(decode) は通り、ローカルの RGB 継ぎ目検査でループが確認される (p.17)。
- 実行は 13 回の知覚ワーカー呼び出し（412 フレーム、受理 Findings 12）で、受理 Findings のプロンプトが 32,079 トークン（総計 32,320）、直列化 Finding が 5,811 トークン、モデル出力が 4,561 トークン。Gemini 3.8 Flash 判定器で、タスク rubric 合格率がネイティブ Opus 5.5 の 76.0%（19/25）から 96.0%（24/25）に上がり、Content Logic が 3 → 5、Timing & Motion が 3 → 4 に上がる (p.17)。
- Figure 3 の最下段: 知覚コスト 13 回の呼び出し・412 フレーム・受理 Findings 12、文脈圧縮 32.1k → 5.8k トークン（C_t に届くトークンが 5.5 倍少ない）、Flash 判定の結果 L2 76.0% → 96.0%・L3 3.60 → 4.75 (p.17, Figure 3)。
- Figure 3 の図中（p.17、原本で確認）: 6 段階は 1 Plan・2 Preview・3 v1 assembly・4 Surgical patch・5 v2 recheck・6 Final probe。13 個の引用要件を 7 ビート（Ch, Yo, 9–5, Fa, Ag, Fw, Rt）に結び付ける。v1 の検査では R_office・R_aging・R_open_shrink・R_ball_catch が pass（R_open_shrink と R_ball_catch は冒頭 [0, 3.0] s）、R_youth・R_family・R_farewell が fail（R_farewell は厳しい観測可能物に対する fail* で、満たされた prompt_quote を保持）。パッチ（strap→shoulder、lid [9.9, 10.4] s、C x0 off-screen）は Finding が span・box・quote を持つため 2 つの要件（3 つの staging バグ）だけを編集する。v2 再検査は新しい SHA-256 で v1 を media 0 として保持し、R_youth（[4.68, 6.18] s、ストラップが背中側）と R_family（[9.90, 10.40] s で蓋が閉じる、[11.15, 11.65] s で C が走り込む）が resolved、最終段で R_labels が pass、probe_media(decode) が passed、#D94C3A の継ぎ目が ok、R_end_zoom は [18.5, 20.0] s の窓外に冒頭があるため uncertain（「正直な境界」として pass を強制しない）。submit_delivery の notes に R_farewell の演出を記録する (p.17, Figure 3)。
- Figure 4(a) の注記: Youth の v1 は 4.18 s、v2 は 4.68 s の時点の画面。キャラクター同一性の検証項目は「bun, two freckles, red button」。Figure 4(a) の分離された知覚バスは 13 回の呼び出し・412 フレーム、32.1k の生メディアトークン → 5.8k の JSON Findings（5.5 倍小さいテキストのみのペイロード）で、コーディング文脈は 100% テキスト+コード・生フレーム 0 (p.18, Figure 4)。
- Figure 4(b): 同じ 7 プリミティブがエンジン別アダプタ 0 で 3 タスクに働く (p.18, Figure 4)。W0154（対話的 3D システムとたそがれのカットアウェイ。4 系統の X 線・分解図・可動断面・昼↔夕のリライト、いずれも組み立て前に stage=preview 静止画で検査）は Argon で L2 13.8% → 84.8%（+71.1 pp）。PA02（長尺の同期した A-V 解説。1,106 フレーム + 884 s のナレーション、知覚 105.6k → 返却 8.8k トークンで 12.0 倍小さい。ResNet の「residual」「F(x)+x」「identity」「skip」に合わせた transcribe_speech、check_requirement(A-V) pass、図中の L3 は 5.00 / 5.00）。R0009（参照ガイドの A-V 再構成。Cairo/SVG と FFmpeg、E0 inputs/ref.mp4・E1 draft v2.mp4 の二重時計、probe_media は decode ✓・−16.4 LUFS・凍結 0、562 フレーム、42.8k → 7.0k トークンの返却で 6.1 倍小さい、Flash 判定の L3 が 3.60 → 4.80（+1.20））(p.18, Figure 4)。PA02 の図中「5.00 / 5.00」は Table 6 の Flash 5.00 と Argon 3.80 とは一致せず、何の 2 値かは図から判読できない。

### 制約・限界・失敗ケース

- 知覚は有界なフレームレート（≤ 16 fps）と選択した区間を標本化するため、8 fps の精査と全ストリームのデコードがあっても、サブフレームの不具合や一度も検査されなかった窓は見逃されうる (p.8)。
- 観測されなかった区間と欠けたモダリティは uncertain として報告する。納品検査はファイルが正しく再生されることを証明するが、意味的な欠陥が無いことは証明しない (p.8-9)。
- 編集の前後でハッシュに束ねたクリップを比べると、宣言された編集の後に描画上の症状が変わったことが分かる。これは観測であり、プログラム分岐に対する因果の証明ではない。共有のアニメーションヘルパーの編集は、エージェントが近傍の検査を省くと、一度も検査されなかったビートに影響しうる (p.9)。
- 外部の知覚モデル（Gemini 3.8 Flash）は、クロップや証拠フレームを要求しないと、密に重なったテキストや細かい 3D の奥行き順を読み違えうる。途中の描画は計算とレイテンシを増やし、商用 API の挙動はプロバイダの更新で変わりうる (p.9)。
- 実験上の注意（論文が示す事実からの整理）: Sonnet 5.5 では L1 が 99.18 → 95.75、L2 が 96.36 → 94.61 に下がる (p.6, Table 1)。Opus でも L1 は 99.92 → 98.59 に下がる (p.6, Table 1)。Gemini 3.8 Flash は知覚モデルと判定器の 1 つを兼ねる (p.7)。Table 3 の ablation は 36 タスク・Opus 5.5 のみ (p.8)。
- 今後の課題として、小さなコーディングモデル向けの編集局所性のガイダンス、プレビュー忠実度の適応スケジューリング、オープンウェイトの知覚モデル、4D previsualization 専用エンジンを挙げる (p.9)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| L3 Mean | 4.03 → 4.43 | Claude Opus 5.5、Native → + VibeVideoAgent、239 タスク | (p.6, Table 1) |
| L3 Mean | 4.03 → 4.27 | GPT-6 Astra | (p.6, Table 1) |
| L3 Mean | 3.97 → 4.10 | Claude Sonnet 5.5 | (p.6, Table 1) |
| L2 Rubric | 98.87 → 99.35 % | Claude Opus 5.5 | (p.6, Table 1) |
| L2 Rubric | 96.36 → 94.61 % | Claude Sonnet 5.5（低下） | (p.6, Table 1) |
| AQ | +0.56 / +0.40 / +0.32 | Opus / Sonnet / Astra | (p.7) |
| Gemini 3.8 Flash 判定の L3 | 4.14 → 4.60（124 勝 11 敗） | Opus | (p.7) |
| Argon 判定の L3 | 3.91 → 4.25（132 勝 37 敗） | Opus | (p.7) |
| Argon 判定の L2 | 98.36 → 99.15 % | Opus | (p.7) |
| 二重時計の解決率 | 58.3 / 42.5 / 65.6 % | Opus / Sonnet / Astra | (p.7, Table 2) |
| ワーカー呼び出し/タスク | 12.0 / 12.2 / 50.6 | Opus / Sonnet / Astra | (p.7, Table 2) |
| ablation L2（Full） | 99.50 % | 36 タスク、Opus、Native 96.06 % | (p.8, Table 3) |
| ablation L1（w/o probe_media） | 95.81 % | Full は 98.43 % | (p.8, Table 3) |
| プレビューゲート順守 | 97.2 → 0.0 % | Full → Tools-Only | (p.8) |
| Findings の縮小率 | 6.5 倍（PA02 で 12.0 倍） | 8 タスク、知覚 35.8k → 返却 5.5k トークン | (p.16, Table 6) |
| W0154 の L2 | 13.8 → 84.8 %（+71.1 pp） | Argon 判定、held-out 難タスク | (p.16, Table 6) |
| W0448 の L2 | 76.0 → 96.0 %（19/25 → 24/25） | Flash 判定、Opus | (p.17) |

## 未収録数値と理由

- 参考文献の番号（[12,42]・[54]・[56] など）と節番号 4.1、参考文献の年号・arXiv ID・ページ番号・巻号: 研究内容ではない書誌情報のため。ただし本文中で触れた関連論文の ID は Citation 内に必要なものだけ記した。
- Table 3 と Table 6 の細かな差分の逐一の再計算値のうち、本文で言及のないもの: 表の値自体はすべて転記済みで、差分は読者が表から求められるため。
- 判読不能だった数値: なし（p.17・p.18 は PDF 画像と pdftotext で確認）。Figure 2 の図中の数値は OCR 対象外で、本文・付録に同内容の記述があるため直読していない。
- 出所不明候補のうち 1.33・3.43 は Table 1 からの再計算差分、16.4・1.20 は Figure 4 の図中値（原本で確認）、60 は本ページの記述上の語であり、論文に無い数値の混入ではない。追加した Figure 3 の記述中の 3.0・9.9・10.4・18.5 も図中値（p.17 を原本で確認）。arXiv ID 2611.34237 は論文本文に記載が無く、取得元 URL による（本文からは確認できない）。
- Table 1 の太字の位置: OCR・pdftotext では判別できない。

## What it changes in the wiki

- 「生メディアをコーダー文脈に入れず、短命な知覚ワーカーが有界な抜粋から Findings だけを返す」設計は、エージェントの文脈管理（context engineering）の具体例として、既存の agent 系 concepts へ追記できる。
- 引用の逐語検査・必須モダリティ・ハッシュ固定・SHA 同一なら resolved を落とす決定的な後検証は、[[wiki/concepts/llm-as-a-judge|LLM-as-a-Judge]] や VLM 検証の「証拠を強制する」設計として、評価系の concept に結び付けられる。
- ablation の読み方（treatment-blind の層別 36 タスク、80% 超が L2 100% の天井）と、Sonnet 5.5 が書き直しで L2 を下げた観察は、エージェントへの検証フィードバックの効き方（編集局所性）の根拠として使える。
- 登場するモデル名は Claude Opus 5.5・Claude Sonnet 5.5・GPT-6 Astra・Gemini 3.8 Flash・Gemini 4 Argon（コーダー・知覚・判定）で、中華系モデル（Qwen・GLM・DeepSeek）は本文に登場しない。オープンウェイトの知覚モデルは今後の課題 (p.9)。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]（VibeVideoBench の追加候補）
- 関連論文（本文が参照）: VideoNexus [26]、VibeVideoBench [10]、VibePrevisBench [8]、Sprout [4]
- 関連分野: coding agent、VLM-as-a-judge、video generation、context management

> Full text: [[raw/papers/VibeVideoAgent_Closing_the_Perceptual_Loop_for_Code_Driven_Video_Generation]]
