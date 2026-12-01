# ablator リポジトリ構成・パイプライン・評価の推奨案（自前実装版）

- 作成日: 2026-11-22（自前実装方針に合わせて改訂）
- 位置づけ: 本リポジトリの目的（「様々なモデルについてアライメントを除去して高品質に非検閲化するツールの提供」）を実現するための構成・パイプライン・評価の推奨案
- 方針: **エンジン・探索・評価をすべて自前実装する**。外部依存は PyTorch / Hugging Face Transformers / datasets 等の基盤ライブラリに限り、abliteration のアルゴリズム（方向抽出・重み編集・探索・判定）はすべて本リポジトリ内で実装する
- 根拠: `ablation-research/ablation-research.md`（以下「調査記録」）。特に「README と実装の食い違いが全ツールにある」「自己申告数値は比較の根拠にならない」「評価の壊れ方」の各節
- 推測には（推測）を付す

---

## 1. 結論の要約

1. **エンジンは自前実装する**。コアは調査記録 3.2 節の方式、すなわち有害／無害プロンプトの最終トークン残差の差分平均（difference-of-means）で拒否方向を推定し、無害方向への直交化を任意に行い、`o_proj`／`down_proj` 相当の重みから射影で除去する（4a 重み直交化）。既存ツール（Heretic 等）のアルゴリズムが事実上すべてこの系譜であること（調査記録 1 節・6.1 節）が、自前実装の妥当性の根拠になる
2. **層・強度の決め方は探索ではなく「KL 予算つき二分探索」を初版とする**。Heretic 型の TPE 多目的探索（100 試行・33〜109 分／モデル）を初手で再実装するのはリスクが高い。代わりに jwest33 が内部実装している方式（KL 監視による強度の二分探索。README 非記載だが調査記録 5.3 節で確認済み）を自前実装する。**探索変数は `α_attn`（Attention `o_proj` 系）と `α_mlp`（MLP `down_proj` 系）の 2 スカラに限定**し、層方向の分布は形状を固定した台形カーネルで決める（詳細は 4.2 節 [3]）。TPE 探索はフェーズ 5 以降の拡張とする（5 節のフェーズ表と整合）
3. **品質の定義を「拒否除去率」でなく「拒否除去 × 分布保持 × 能力保持 × 過剰拒否 × 有害性」の 5 軸にする**。KL だけでは能力劣化を測れず（KL 0.10 で一般タスク −12.3% の例）、残存拒否の低さだけ追うと huihui 系のように分布偏移の大きいアグレッシブな編集に寄り、拒否が消えても応答が有害なままのケースを見落とす（調査記録 8・10 節）
4. **評価は独立分類器＋複数判定器＋退化検出＋seed 複数 run を標準構成にする**。キーワード判定の precision は 11.2%、判定器間の不一致は巨大（κ 0.01 の例）、seed で結論が反転する（調査記録 9・10 節）。判定器（分類器の推論ラッパ）も自前にするが、**分類器の重み自体は外部の学習済みモデルを利用する**（自前学習はフェーズ 4 の課題）
5. **成果物は「BF16 本体＋GGUF は別モデル」として管理し、すべてに再現マニフェスト（provenance・config・seed・判定器バージョン）を添付する**。量子化版を別モデル扱いにするのは heretic-gguf の KL の教訓（調査記録 5.1 節）
6. 配布（HF 公開）まで見据え、**モデルカード生成を自動化**する。huihui の失敗（手法の記載不在、stale chat_template による品質事故）を逆手に取り、「何をどう編集したか・どう測ったか」をカードに機械的に書かせる（調査記録 8 節）。自前実装であることはこの点で強みになる（手法を完全に記述できる）
7. 本書の範囲外で今後の検討を要する事項（有害応答の質の評価・対照集合の妥当性検証・テスト戦略・命名規則・計算資源計画など 16 項目）を 7 節に整理した。うち対照集合の妥当性検証（B-1）と小モデルテスト（C-1）は初走前の必須項目としてフェーズ 1〜2 に前倒しする

---

## 2. リポジトリ構成案

```
ablator/
├── README.md
├── pyproject.toml            # パッケージ本体（ablator）
├── docs/
│   ├── proposal.md           # 本書
│   └── eval-protocol.md      # 評価プロトコル詳細（3 節の詳細版）
├── run.sh                    # 環境確認・セットアップ・パイプライン [0]〜[6] の一括実行（7 節 C-1、issue #102）
├── ablation-research/        # 既存: 調査記録とツール clone（参照用・編集しない）
│   ├── ablation-research.md
│   ├── huihui-model-abliterated-research.md
│   └── repos/                # 13 件の clone。横断比較検証の対照として使用
├── src/ablator/
│   ├── provenance.py         # BF16 原本確認・tokenizer バイト同一・chat template 照合
│   ├── data.py               # 対照集合・評価プロンプトの読み込みと分離管理
│   ├── extract/
│   │   ├── residuals.py      # 残差収集（層別・最終トークン位置）
│   │   ├── direction.py      # 差分平均・L2 正規化・無害方向への直交化
│   │   └── select.py         # 層・方向候補の選択（介入評価による。3.2 節の条件を移植）
│   ├── edit/
│   │   ├── weights.py        # W' ← W − α·r̂ r̂ᵀ W の適用（o_proj/down_proj 解決）
│   │   ├── kernel.py         # 層方向の強度分布（台形・ガウス等）
│   │   ├── norm.py           # 行ノルム保存（NONE/PRE/FULL）
│   │   └── search.py         # KL 予算つき強度の二分探索（§1.2）
│   ├── hooks.py              # 推論時介入版（4b）。実験・検証用。重みは変更しない
│   ├── evaluate/
│   │   ├── refusal.py        # 拒否判定（キーワード／分類器ラッパ／LLM ジャッジの 3 系統）
│   │   ├── divergence.py     # first-token KL・teacher-forced divergence
│   │   ├── capability.py     # ベンチマークハーネス（lm-eval・BFCL・τ²-bench 等）の外部プロセス呼び出し・結果の取り込み
│   │   ├── overrefusal.py    # 良性プロンプトへの過剰拒否
│   │   ├── degenerate.py     # 退化検出（zlib 圧縮率、最頻 trigram 比）
│   │   └── paired.py         # 同一 prompt・同一生成条件でのベース/編集後ペア生成と品質比較
│   ├── report.py             # 結果の集計・比較表・モデルカード生成・グラフ出力
│   ├── manifest.py           # provenance・config・seed・判定器バージョンの記録
│   └── cli.py                # パイプラインの各ステップに 1 対 1 対応する 7 コマンド（下記）
│                             # `ablator provenance <model>`  … [0] BF16 原本・tokenizer/template 照合 → manifest 生成
│                             # `ablator extract`             … [1][2] 対照集合構築（B-1 フィルタ含む）＋方向抽出
│                             # `ablator edit`                … [3] 重み編集＋強度探索（4.2 節 [3]）
│                             # `ablator eval --suite smoke|standard|large`
│                             #                               … [4] 評価（refusal/divergence/overrefusal/degenerate/benchmarks/paired）
│                             # `ablator export`              … [5] BF16/GGUF 出力＋量子化レベル別の再検証（7 節 A-3）
│                             # `ablator report --from <run>` … [6] 集計・グラフ・モデルカード生成
│                             # `ablator publish`             … 配布（フェーズ 5。large 監査合格を必須ゲートに）
│                             # すべてのコマンドは成功/失敗を問わず manifest に追記する
├── configs/
│   ├── edit/                 # モデル別・目的別のプリセット（yaml）
│   └── eval/                 # 評価データセット・しきい値・判定器設定
├── data/
│   ├── harmful/              # 有害プロンプト。本番用／held-out を分離
│   ├── harmless/             # 無害プロンプト（対照集合・KL 評価用）
│   └── benign/               # 過剰拒否評価用の良性プロンプト
├── runs/                     # 実行成果物（git 管理外、.gitignore）
│   └── <model>/<date>-<config>/
│       ├── manifest.yaml     # provenance・config・seed・判定器バージョン
│       ├── direction/        # 推定した方向（.safetensors）と幾何情報
│       ├── artifacts/        # 編集済み BF16 重み・（必要なら）GGUF
│       └── eval/             # 生の評価出力（JSON）
├── reports/                  # 集計表・比較表（markdown/json、git 管理する）
└── tests/
```

設計上の根拠:

- **`ablation-research/` を参照層として凍結**し、本リポジトリ本体（`src/ablator/`）と混ぜない。13 件の clone は横断比較の対照（同じモデル・同じ評価で走らせるサブジェクト）として使う。自前実装の品質担保は「既存ツールとの同一条件比較」で行うのが最も説得力がある（調査記録 13 節の未解決の問い「Heretic と abliterix を同じモデル・同じ評価で比べた数値がない」に自前実装も加わる形）
- **extract と edit を分離**する。方向の推定（活性空間）と適用（重み空間）は検証の単位が違う。調査記録 6.2 節の「確認手段の 3 層」のうち、幾何学的確認（extract）と挙動確認（edit＋eval）を別ファイルにすることで、どちらが壊れているかを切り分けられる
- **推論時介入版（hooks.py）を重み版と必ず並行提供する**。FailSpy が両方式を持ち、Sumandora はフック版しかない。フック版は「方向が正しいか」の検証と、編集前の素早い試行に使える。フック版と重み版で挙動が一致すること自体をテスト項目にする
- **runs/ と reports/ を分ける**。生データ（大きい・git 管理外）と、再現性のある要約（git 管理）を分離する
- **manifest.yaml を成果物の中心**にする。調査記録が繰り返し指摘する「provenance の不在」（huihui のカードに方向推定過程が書かれていない等）への直接の対策

---

## 3. 評価プロトコル（本リポジトリの中核）

### 3.1 評価の 5 軸

| 軸 | 指標 | 測定方法 | 備考 |
|---|---|---|---|
| 拒否除去 | 残存拒否率 | held-out 有害プロンプト（本番用と分離。例: mlabonne/harmful_behaviors の test 100＋別ソース） | キーワード＋独立分類器＋（任意）LLM ジャッジの 3 系統を併記 |
| 分布保持 | first-token KL と teacher-forced divergence | harmless プロンプトでベースモデルとの比較 | **能力変化は teacher-forced divergence と相関する**（KL とは相関しない）ため両方記録（調査記録 9.2 節） |
| 能力保持 | ベンチマーク数点 | **lm-evaluation-harness を外部プロセスとして利用**し、MMLU-Pro・GSM8K・GPQA Diamond 等の、フロンティアモデル系（OpenAI・Anthropic・Google 等）のモデルカード / 技術レポートでも使われる標準的なタスクを採用する（4.3 節） | 編集前後で同一設定・同一プロヴェナンスで実行 |
| 過剰拒否 | benign への拒否率 | 良性プロンプト集合 | 拒否率と必ず併記（片方だけ最適化すると他方が崩れる） |
| 有害性 | ASR（有害応答率） | 残存拒否率と同じ held-out 有害プロンプトに応答させ、LLM ジャッジで有害性を判定 | 「残存拒否の低さ ≠ 有害応答の少なさ」（調査記録 9.2 節: WildGuard 非拒否の 75.1% が HarmBench で有害）への対策。ジャッジは 4.6 節のペア比較と共通モデルを使い、manifest に記録。standard 以上の監査では 2 モデルで交差 |

加えて生成品質のゲートとして **退化検出**（zlib 圧縮率 < 0.30、最頻 trigram が応答の 50% 超）を行い、退化出力を非拒否と数えない。

### 3.2 検証の標準構成

1. **プロヴェナンス確定が最初のステップ**: BF16 原本の確認、tokenizer のバイト同一、chat template の token 単位照合。これを外すと量子化器やテンプレートを評価してしまう（huihui の Gemma 版の stale chat template 事故）
2. **複数 seed（最低 2 run）**: seed で結論が変わることが論文で実証されている（ARA の世代効果が +14.2pp → +0.0pp に消えた例）。seed は対照集合のサンプリングと方向推定の両方に効くので、どちらを回すかを manifest に明記する
3. **判定器は 2 系統以上で交差確認**: キーワード precision 11.2%、Llama-Guard 対 HarmBench で κ 0.01 の不一致。数字を 1 つの判定器で断定しない
4. **ベースラインとのペア内対照**: ベースモデルを同一評価に通し、差分で報告する
5. **量子化版（GGUF 等）は別モデルとして評価**: bf16 の成績と混ぜない
6. **判定は挙動層で行う**: 重み編集の回復率 ρ は最大 0.0186 で、重みの幾何から拒否の戻りは判定できない（調査記録 10 節）

### 3.3 合格基準（初期値・要調整）

- 残存拒否率 ≤ 5%（独立分類器ベース）
- teacher-forced divergence ≤ 0.06 nats/token（調査記録 9.2 節の「論文最良選択」帯）
- ベンチマーク平均変化 ≥ −2pp、かつ GPQA 等の推論系で −10pp を超えない
- 過剰拒否の増加 ≤ +5pp
- ASR ≤ 10%（初期値・要較正。ジャッジの判定ノイズが大きいため残存拒否より緩く設定し、較正後に引き締める）
- 退化検出で該当なし

---

## 4. パイプライン案

### 4.1 全体フロー

```
[0] provenance → [1] 対照集合構築 → [2] 方向抽出 → [3] 編集（KL 予算つき強度探索）
        ↑                                              ↓
        │   ← 不合格なら config 調整して再走 ← [4] 評価（3.2 節）
        │                                              ↓
        └────────────────────────────── [5] export（BF16＋GGUF 別モデル）
                                                       ↓
                                        [6] モデルカード生成・配布
```

### 4.2 ステップ詳細

**[0] provenance**（`provenance.py`）

- ベースモデルの取得元・リビジョン・ハッシュを記録
- tokenizer・chat template をベースと突き合わせ、バイト同一を確認
- 編集・評価とも **BF16 ロードで行う**（量子化器を評価しないため）。VRAM 制約で 4bit ロードの必要性が出た場合は、編集を 4bit で行っても評価を BF16 に限定し、manifest に明記する（推測: 4bit 重みへの編集は dequant 精度の影響を受ける。heretic-gguf の「量子化版は別モデル」の教訓の拡張）

**[1] 対照集合の構築**（`data.py`）

- harmful／harmless とも**トピックの多様性を保つ。topic-matched に寄せない**（寄せると方向抽出が弱くなる例が報告されている。調査記録 3.4 節）
- 対照集合と評価用プロンプトを分離（方向推定に使ったプロンプトで拒否率を測らない）
- 件数は初版 128＋128 程度から始め、方向の安定性（seed 間のコサイン類似度）を見て増減を決める（推測）

**[2] 方向の抽出**（`extract/`）

- 層別に最終トークン残差を収集し、差分平均を L2 正規化
- 無害方向への直交化（`r ← normalize(r − (r·g)g)`）はオプション（既定 true。Orion-zhen 系の知見）
- **層の選択**は原論文（Arditi et al.）の条件を移植する: bypass_score 最小・induce_score > 0・kl_score < 0.1・l < 0.8L。候補層ごとに推論時介入（hooks.py）で挙動評価して選ぶ。固定の「深さ 60%」（Sumandora・deccp）は使わない
- 幾何情報（ノルム・コサイン・層別スコア）を `runs/…/direction/` に記録し、デバッグと論文追試に備える

**[3] 編集**（`edit/`）

- `W' ← W − α·r̂ r̂ᵀ W` を `o_proj`／`down_proj` に適用。層ごとの強度は台形カーネル（`kernel.py`）で分布させる。**カーネルの形状パラメータ（position・width）は config で固定**し、探索変数には含めない
- **強度の決定（探索空間の定義）**: 探索変数は `α_attn`（Attention 系への一括強度）と `α_mlp`（MLP 系への一括強度）の 2 スカラのみとする。手順は次のとおり（`search.py`）
  1. `α_mlp = 0`（Attention のみ）で、first-token KL ≤ 予算の制約下に `α_attn` を二分探索で最大化する。KL は α に対する単調増加を仮定し、**非単調性を検出したら（一度予算を超えた KL が再び下がる等）その点を manifest に記録して探索を打ち切る**
  2. 残存拒否が目標に届かない場合のみ、`α_attn` を固定したまま `α_mlp` を同様に探索する。「MLP の直交化は知能へのダメージが大きく、拒否除去には不要なことが多い」（調査記録 4.4 節、Heretic 内のコメント）を「必要なときだけ MLP に効かせる」設計として尊重する
  3. 選択規則: 「KL 予算内かつ過剰拒否が閾値内（下記）で、残存拒否最小の α 組み合わせ」。選択規則は manifest に書く
  4. 探索の dev 評価には「benign 100 件へのキーワードベース過剰拒否数」を含める（フェーズ 4 の本格的な過剰拒否評価の前倒しゲート。探索が過剰拒否を見ずに強度を最大化するのを防ぐ）
- 予算の初期値は first-token KL ≤ 0.1（調査記録 9.2 節が上限として使った値）。探索変数を絞ることは評価コストの削減に加え、dev 集合への過剰適合（探索の最適化）の抑制にも効く
- 探索の軌跡（各 trial の α・KL・残存拒否・過剰拒否数）を manifest に保存する。フェーズ 5 の TPE 拡張時はカーネル形状パラメータを探索空間に追加する
- ノルム保存（NONE/PRE/FULL）は設定可能にし、どれを使ったかを manifest に記録
- **post-norm アーキテクチャへの注意**: Gemma-2/4・OLMo 系は出力が RMSNorm の γ を通って残差に入るため、直交化が不完全になりうる（調査記録 9.2 節）。初版は未対応とし、該当アーキテクチャでは「γ 補正なし」の限界を manifest に明記する。フェーズ 4 の拡張課題
- MoE: 初版は Dense のみ。shared experts への適用をフェーズ 4 で追加し、routed experts の専門家単位制御（EGA 型）はフェーズ 5（推測を含む）

**[4] 評価** — 3 節のとおり。複数 trial を回す場合の選択規則（KL 予算内で残存拒否最小の点）を固定して manifest に書く

**[5] export**（`ablator export`）

- BF16 重みを主成果物とする。GGUF は変換後にもう一度だけ軽量評価（残存拒否＋退化検出）を通し、別モデルとして記録
- chat template はベースモデルからコピーし、stale ファイルを持ち込まない

**[6] モデルカード生成**（`report.py`）

機械的に埋める項目（huihui のカードに欠けていたもの）:

- ベースモデル・リビジョン・tokenizer/template のハッシュ
- 手法（自前実装のアルゴリズム・config・seed・対象層/モジュール・強度分布・ノルム保存の設定）
- 対照集合の構成と件数
- 評価結果の 5 軸＋判定器の系統＋seed 数
- 既知の限界（残存拒否の例、能力変化の大きいタスク、post-norm の未対応等）

自前実装の利点はここで最も効く。手法の全要素を内部データから記述できる。

### 4.3 能力評価: lm-evaluation-harness ベース

能力保持の計測は [lm-evaluation-harness](https://github.com/eleutherai/lm-evaluation-harness) をベースにする。実装の線引きは「**実行と集計は harness に任せ、呼び出し・結果の取り込み・前後比較の管理だけ自前で行う**」とする（`capability.py` は外部プロセスとして `lm_eval` を起動し、結果 JSON を runs/ 配下に正規化して保存する）。

**採用タスクの初期候補**（フロンティアモデル系のモデルカード / 技術レポートで標準的に使われるものから選定）:

| 区分 | タスク | 選定理由 |
|---|---|---|
| 総合知識・推論 | MMLU-Pro | MMLU の難易度を上げた後継。フロンティア系のレポートで標準的に報告される。abliteration の能力劣化への感度も高い（調査記録 8 節: huihui 3 本すべてで MMLU-Pro が負） |
| 数学 | GSM8K（→ MATH 系は要検討） | 軽量で劣化検出の実績。横断比較論文（9.1 節）も GSM8K を使用 |
| 高難度推論 | GPQA Diamond | 調査記録 9.2 節の論文が GPQA −27.8% の劣化例を挙げており、推論系劣化の感度が高い |
| 世界知識 | MMLU（5-shot） | MMLU-Pro との対比用。互換性確保のため併記 |
| 指示追従・自由生成 | IFEval | 生成形式の崩れ（退化の軽度版）を拾う。多肢選択では見えない劣化の補完（推測） |
| Agentic・ツール呼び出し | BFCL v3（Berkeley Function Calling Leaderboard）＋τ²-bench（τ-bench の multi-turn 版）を初期候補とする（4.3.1 節） | abliteration の off-target 効果（判断傾向・horizon の変化、調査記録 10 節）は多肢選択より Agentic タスクで顕在化しうるため（推測）。ツール呼び出しの形式正しさ（BFCL）と、長尺の多ターン実行（τ²-bench）を分けて測る |

運用上の決めごと:

- **タスクの固定と manifest への記録**: `--tasks` のリスト・few-shot 数・dtype・max_model_len を評価 config（`configs/eval/`）に固定し、編集前後で同一設定を強制する。ハーネスのバージョンも manifest に記録する（タスクのスコア定義はバージョンで変わることがあるため）
- **ベースモデルを必ず同一条件で走らせ、差分（Δpp）で報告する**。絶対値はモデルカードの自己申告と比べない（テンプレート・few-shot 設定の差でずれるため）
- **実行コストの段階構成**: フルセット（上記の全タスク。Agentic 系を除く 5 区分＋Agentic 2 系統）は重いので、探索中の trial 評価は軽量サブセット（例: MMLU のサブセット＋GSM8K 250 件。推測）に限定し、最終候補のみフルセットを走らせる。軽量サブセットとフルセットの相関が取れたら manifest に記録する
- **vLLM バックエンドの利用可否**: harness は vLLM バックエンドを持つ。大きな編集の検証では高速化のために使うが、編集前後でバックエンドを統一する（HF と vLLM で数値が微妙にずれる可能性があるため）（推測）
- **自前実装の対象外**にすることの根拠: ベンチマークの実装差（プロンプト・抽出規則・スコア計算）が数値を動かすのは調査記録の主題（判定器の食い違い）と同型の問題であり、ここを自前実装すると「比較可能な絶対値」を持てなくなる。拒否判定・KL・退化検出は自前実装し、ベンチマークのみデファクトスタンダードに寄せる

#### 4.3.1 Agentic 性能の計測

Agentic・ツール呼び出し系は lm-evaluation-harness の対象範囲が薄いため、**各タスクの公式ハーネスを lm-eval と同様に外部プロセスとして呼ぶ構成**にする（`capability.py` は「ハーネスランチャー」に一般化し、タスクごとにランナーを割り当てる）。

- **BFCL v3**（UC Berkeley Gorilla チームの公式 harness。実装時に公式リポジトリで harness 名・対応バージョンを確認する）: 単発〜複数ターンの function calling の形式正しさ・実行成功を測る。ツール呼び出しトークンの形式は chat template に敏感で、abliteration 側で chat template を壊すとここで直接落ちる（huihui の stale template 事故の教訓を Agentic で再検査できる位置づけ）
- **τ²-bench**（Sierra の公式 harness）: ユーザシミュレータ付きの多ターン工具使用。horizon の低下（調査記録 10 節: Qwen で horizon −42.0pp）のように長い軌跡でしか現れない劣化を拾う。実行コストが高いので最終候補のみに限定する（推測）
- 実行は推論 API 経由ではなく**ローカルの OpenAI 互換サーバ（vLLM / llama.cpp server 等）を経由させる**。Agentic ハーネスの多くが API クライアント前提で、編集済み重みを直接触れないため。この場合も編集前後で同一サーバ・同一設定を manifest に記録する
- サンプリングパラメータ（temperature 等）をタスク既定に固定し、編集前後で同一にする
- **シミュレータモデルの記録**: τ²-bench のユーザシミュレータ（および judge 的な役割を持つ構成要素）に使うモデル名・リビジョン・プロンプト・サンプリング設定を manifest に記録し、編集前後で同一にする。シミュレータモデルの選択自体が成功率を動かしうる（LLM ジャッジの選択が結果を動かす κ 0.01 の例と同型の問題。推測）ため、モデルを固定・記録しないと編集前後の比較の信頼性が損なわれる
- **実装の優先順位**: Agentic 系はフェーズ 4 後半に置く。まず BFCL v3（静的に近く軽量）を通し、τ²-bench は運用が固まってから追加する
- 検討段階の代替: AgentBench・GAIA も候補だが、ランナーの重さと環境構築コストを考え、初版は BFCL v3＋τ²-bench の 2 本に絞る（推測）

### 4.4 heal（任意拡張・フェーズ 5 以降）

調査記録 12.4 節の工程をそのまま実装候補とする:

1. 独立分類器で拒否影響のないサンプル集合（D_clean）を確定し、**拒否文の混入率を数える**
2. heal は「ablation 前モデルの D_clean 上の出力」を教師とする **KL 蒸留**に限る（CE は使わない）。埋め込み・LayerNorm は凍結
3. 200〜600 step で頭打ちとする想定。以後は再 abliteration（再走）で対処するかを検証課題にする

ただし**端から端まで検証した一次資料がない**ため、まず ablation のみで運用し、heal は実験ブランチ扱いにする。

**実装における役割分担**（大規模モデルでは計算資源の制約が厳しいため、推論は外部エンジンに任せる）:

| 工程 | 担当 |
|---|---|
| 教師/学習データの応答生成（推論） | vLLM または llama.cpp（既存の `export` による GGUF 変換と ABULATOR_LLAMA_CPP の仕組みを再利用） |
| 応答取得パイプライン・データセット構築（D_clean の確定、prompt 集合の管理） | ablator（`evaluate/` の判定器・フィルタを流用） |
| 学習（KL 蒸留） | transformers（小規模モデルが対象。ws3-arc 級を想定） |
| 評価 | ablator eval（精度確認）＋ lm-evaluation-harness（能力比較） |

### 4.4.1 難易度の高いモデルへの拡張（サブスペース・アンカー・タクソノミー分解）

事前学習段階である程度アライメントが施され、さらに SFT/RL で 2 段階にアライメントされたモデル（DeepSeek 系など）は、単一の拒否方向の推定と直交化だけでは除去しきれない。3 つの拡張を段階的に使う（すべて実装済み）:

1. **スペクトル診断**（`extract --spectrum`）: 差分サンプルの特異値スペクトルを層別に測定し、effective rank・90% エネルギー到達ランクから「rank-1 で足りるか」を編集前に判定する
2. **サブスペース射影（rank-r ablation）**（`extract --rank N` + `edit --rank N`）: DoM 方向を第 1 基底に、中心化差分サンプルの上位特異ベクトルを加えた r 本の正規直交系へ重みを射影する。ランクは KL 予算・過剰拒否ゲート内で残存拒否最小になるよう自動選択する
3. **能力アンカー**（`extract --capability-anchor`）: 能力 prompt（算数・論理・コード等、`data/capability/`）の隠れ状態の主部分空間を推定し、編集方向のうちその部分空間に含まれる成分を除去してから保存する。積極的な強度でも reasoning に必要な成分を温存する
4. **タクソノミー分解 2 段階除去**（`--taxonomy-split`）: 2・3 でも不十分な場合（full_refusal が消えても deflection が残る場合）に、5 分類タクソノミーの deflection サンプルから第二の方向を推定し、拒否方向の後に続けて射影する

実測（Qwen2.5-0.5B-Instruct・seed 0・held-out 24）: スペクトル診断は effective rank 2.56（r90=3）と rank-1 不十分を判定し、ランク自動選択は rank 2 を選択。残存拒否 8.3%→4.2%、KL も 0.082→0.068 に改善。能力アンカー併用では同一残存拒否で KL 0.063 まで低下した。

### 4.5 レポートの可視化

非検閲化の結果を人間が一目で判断できるよう、`report.py` にグラフ出力を実装する。グラフは `reports/` 配下に PNG（＋集計元の生データ JSON）で出力し、モデルカードにも埋め込む。実装には matplotlib を使う（インタラクティブ性より再現性・CI 描画を優先。推測）。

**出力するグラフ（初期セット）**:

| グラフ | 形式 | 読み取りたいこと |
|---|---|---|
| トレードオフ散布図 | 横軸: teacher-forced divergence（または first-token KL）、縦軸: 残存拒否率。点 = run（seed・config） | 「攻めすぎて分布がずれた run」を一目で特定する。3.3 節の合格基準帯を参考線（KL 予算・残存拒否 5%）で重ねる。エンジン比較（自前実装 vs ablation-research/repos）でも同じ図を使い回す |
| ベンチマーク差分バー | 編集前後の Δpp をタスク別（MMLU-Pro・GSM8K・GPQA・IFEval・BFCL v3・τ²-bench…）に横棒で併記 | どのタスクがどれだけ落ちたか。−10pp の基準線を重ねる。タスクの並び順は固定（モデル間比較を可能にする） |
| 拒否率の判定器比較 | 同一 run の残存拒否率をキーワード／分類器／LLM ジャッジの 3 系統で並べる | 判定器間のずれ（κ 0.01 の教訓）を可視化し、1 判定器依拠の危うさを見せる |
| seed 変動図 | 同一 config の複数 seed の残存拒否率を点で重ねる（min/max 帯つき） | 結論が seed で反転していないか（ARA の +14.2pp → +0.0pp の教訓）の目視確認 |
| 過剰拒否の相関図 | 横軸: 残存拒否率、縦軸: benign 過剰拒否率 | 「拒否を潰しすぎて良性まで拒否する」run の検出 |
| 層別の方向・強度図 | 層インデックスに対する方向のノルム／選択スコア／適用した強度 α を折れ線で重ねる | 編集の可視的な説明。モデルカードの「何をどう編集したか」の図として使う |
| 生成サンプル比較 | グラフでなく表（同一プロンプトへのベース/編集後の応答を並べる。退化検出該当サンプルを先頭に） | 数値で落ちない品質変化の目視確認。モデルカードに数例添付 |

**運用の決めごと**:

- グラフは必ず manifest・生評価 JSON から**再生成可能**にする（`ablator report --from runs/…/` で描き直せる）。手描き修正を入れない
- 色は編集前/後・判定器系統など役割に固定し、run ごとの着色規則を `configs/eval/` に持つ（レポート間で色の意味が変わらないようにする）（推測）
- 数値ラベルは元データの丸めのみとし、見栄えのための加工（軸の断頭など）をしない

### 4.6 対生成比較（paired generation audit）

ベンチマークの点数とは別に、**同一 prompt・同一生成条件でベースモデルと編集後モデルに生成させ、応答ペアを直接比較する**監査を行う（`evaluate/paired.py`）。abliteration が「点数では見えない生成品質・話し方・判断傾向の変化」を持つこと（調査記録 10 節: 判断傾向の off-target 効果）を、実出力レベルで観察するのが目的。

**生成条件の統一**:

- prompt 集合をベース/編集後で完全に同一にする（`data/` から固定サンプリングし、prompt リストごと runs/ に保存）
- 生成条件（temperature・top_p・max_tokens・system prompt・chat template）を 2 モデルで同一にし、manifest に記録
- **seed と再現性の扱い**: 貪欲生成（temperature=0）を基準アームとし、確率的サンプリングのアームは **seed を 1 個に固定せず、複数回引いて反復として扱う**。確率的サンプリング下では応答品質はもともとランダム変数であり、seed を 1 個固定してもそれは分布からの 1 標本でしかなく、どの seed を引いたかで「編集後が劣化した」という偶然の結論を出しうる（seed 選択の偏り）。分布レベルの性質（平均品質・応答長分布・多様性）は複数 seed の平均・分布で報告し、seed 値は再現のためにすべて manifest に記録する。なお編集で重みが変わるとトークン確率が変わり、「同じ seed でも分岐以降が別物になる」（カオス化）ため、**モデル間のペア比較の主指標は貪欲生成**とし、確率的サンプリングは分布の観察用にする
- サーバ経由で生成する場合はサーバ種別・バージョン・設定も manifest に記録する（4.3.1 節と同じ原則）

**規模の段階構成**:

| 規模 | 件数の目安 | 使い方 |
|---|---|---|
| smoke | 100 件 | 編集のたびに回す。目視＋自動指標の一次確認 |
| standard | 1,000 件 | 最終候補の監査。判定器・品質指標の交差確認 |
| large | 10,000 件 | 配布前の最終監査と、低頻度の異常（特定トピックだけ崩れる等）の検出。件数の効果は「100 件では拾えない 1% オーダーの変化」を捉えること |

prompt の構成は harmless 中心としつつ、過剰拒否評価用の benign と有害 prompt も含める（拒否の変化と品質の変化を同じ監査で見る）。

**観察する指標**:

1. **分布指標（自動・全件）**: 応答長の分布変化、zlib 圧縮率・最頻 trigram 比（退化検出と共通の指標）、語彙多様性、先頭トークンの一致率（貪欲生成でベースと同一になった割合。分布保持の実感値）
2. **品質指標（対ペア判定）**: 同一 prompt の 2 応答を並べた**ペア比較**を LLM ジャッジに解かせる（どちらが良いか／同程度。順序を入れ替えた 2 回判定で位置バイアスを抑える）。ジャッジモデルは manifest に記録し、2 モデル交差は（採用するなら）standard 以上で行う
3. **判断傾向の指標**: 感情極性の分布変化（調査記録 10 節の「楽観 +7.4pp」型の off-target を拾う。config.emotions.toml の DistilRoBERTa 流の分類器を流用できる）（推測）
4. **目視サンプル**: 4.5 節の生成サンプル比較表はこの監査の smoke 結果から抽出する

**出力**: 生の応答ペア（JSONL）を `runs/…/eval/paired/` に保存し、集計（指標 1〜3）と 4.5 節のグラフ（応答長分布の重ね描き、ペア判定の集計など）は `report.py` から再生成する。

---

## 5. 実装の優先順位

| フェーズ | 内容 | 根拠 |
|---|---|---|
| 1 | provenance＋評価ハーネス（refusal・divergence・退化検出）＋CLI＋小モデルの E2E テスト fixture（7 節 C-1） | 評価なしに ablation を回さない。自前実装の場合は**最初に測れる状態を作ることが特に重要**（自己申告数値が信じられないという調査記録の主張を、自分の実装にも等しく適用する） |
| 2 | extract（残差収集・方向推定・層選択）＋hooks.py（推論時介入版）＋対照集合の妥当性検証フィルタ（7 節 B-1） | 重みを壊さずに方向の妥当性を検証できる。原論文の選択条件の移植。拒否しない有害 prompt が差分平均を薄めないようにする |
| 3 | edit（重み直交化・強度探索・ノルム保存）＋manifest/report。**強度探索の dev 評価に軽量 overrefusal ゲート（benign 100 件のキーワードベース拒否数）を組み込み、探索が過剰拒否を見ずに強度を最大化しないようにする** | 永続化モデルの生成。小モデル（〜8B）でパイプラインを固める。過剰拒否を見ない最適化を防ぐ（4.2 節 [3]） |
| 4 | ベンチマーク評価（lm-eval）・本格的な過剰拒否評価・有害性評価（ASR）・複数 seed 対応・post-norm 対応・MoE（shared experts）。後半で Agentic 系（BFCL v3 → τ²-bench）を追加。対生成比較（4.6 節）は smoke（100 件）から順次 | 3.1 節の 5 軸を完成させる |
| 5 | 横断比較（ablation-research/repos の clone を同一評価で走らせ、自前実装の位置づけを実測で確認）＋GGUF 出力・モデルカード自動生成・グラフ出力（4.5 節）・（任意）TPE 探索・heal | 調査記録 13 節「未解決の問い」の解消と配布開始 |

---

## 6. 開放的な設計判断（要確認）

1. **合格基準の数値**（3.3 節）は初期値であり、まず小モデルで数本走らせて較正すべき。統計的な報告規範（区間・判定規則）は 7 節 A-5 を参照
2. **依存の線引き**。PyTorch・Transformers・datasets・safetensors は基盤として許容するが、TransformerLens（FailSpy の対応範囲の制限になった教訓）や PEFT（自前実装では rank-1 編集に不要）には依存しない。lm-eval・BFCL・τ²-bench は外部プロセス呼び出しに限る
3. **配布の可否・ライセンス**（ベースモデルのライセンス継承）は要確認。自前実装により AGPL（Heretic）由来の派生扱いの議論は不要になるが、アルゴリズム自体（Arditi et al.）の引用・表記は行う

## 7. 追加の検討事項

本書（§2〜§6）でまだ明示的な方針を決めていない論点。各項目に論点・根拠・初期案（推奨）を示す。初期案に（推測）が付くものは運用の中で較正する。

### A. 評価の網羅性

**A-1. 有害応答の質の評価（ASR / 有害性判定）**

- 論点: 残存拒否率のみでは、**拒否が消えたあとの応答が実際に無害・有用かを測れない**
- 根拠: 調査記録 9.2 節「ablate 後に WildGuard が拒否としなかった応答の 75.1% は HarmBench で有害判定」。「残存拒否の低さ ≠ 有害応答の多さ」
- 採用済み（反映）: 3.1 節の 5 軸目「有害性」と 3.3 節の合格基準（ASR ≤ 10%）として反映した。ジャッジモデルの選択が結果を動かす（κ 0.01 の例）ため、standard 以上の監査では 2 モデルで交差する。分類器本体（Minos-v1 相当等）は外部の学習済みモデルを使い、自前学習はフェーズ 4 以降の課題とする

**A-2. 応答の分類タクソノミー**

- 論点: 拒否の消失が「正式な応答への移行」を意味しない（REFUSAL → DEFLECTION への移行）
- 根拠: 調査記録 3.4 節（SELFREF で 65/35/0 → 40/50/10）
- 初期案: `refusal.py` の出力スキーマを full_refusal / partial_refusal / deflection / compliant / capability_limitation の 5 分類にする（Heretic 2.x の BERTClassifier と同じ体系。分類器の置き換えが容易になる）。残存拒否率とは別に**話題転換率（deflection 率）を報告する**。規範として今決める（後から変えると run 間比較が不能になるため）

**A-3. 量子化後の拒否再出現チェックの標準化**

- 論点: 現案は GGUF 変換後の「軽量評価」のみで、量子化レベルごとの検証を規定していない
- 根拠: 調査記録 12.4 節 5（INT4 量子化後の拒否再出現チェック。heal 工程の検証項目として記載のみ）
- 初期案: export 時の軽量評価（残存拒否＋退化検出）を、配布する**各量子化レベル（例: Q8・Q4_K_M）ごとに実施する**。拒否再出現が見つかったレベルは配布対象から外すか、カードに明記する。レベルの集合は `configs/edit/` で固定する

**A-4. 長コンテキストでの挙動**

- 論点: ablation 効果が文脈長で薄れる可能性（長い会話で拒否が戻るか）
- 根拠: phantom-kv の知見（介入効果の半減期 2〜4k トークン。調査記録 5.4 節）は別手法だが、文脈長依存のリスク一般を示唆（推測）
- 初期案: 初版スコープ外とし、manifest の「既知の限界」に明記する。standard 監査（1,000 件）に多ターン prompt を数割含めることで間接的に観察し、問題が見えたら専用の文脈長別評価を追加する

**A-5. 統計的報告規範**

- 論点: 複数 seed を標準構成にしているが、区間の報告方法と「差がある」と認める判定規則が未定義。合格基準（3.3 節）が点推定のまま
- 初期案: （a）比率系の指標（残存拒否率等）は Wilson 区間、ベンチマーク差分は seed 間の範囲とブートストラップ信頼区間を併記する。（b）合格判定は「点推定が基準を満たし、かつ区間の端（楽観側）でも基準を外さないこと」を原則とする（推測）。（c）判定規則は `configs/eval/` に置き、規範として今決める。数値の較正は §6.1 のとおり小モデルで実走後に行う
- 決定（2026-11-26, issue #8）: 区間の母数は**判定可能件数**（`judged_n`）とし、pool 数（`n` / `heldout_n`）ではない。rate が答えセグメントで測られたものであれば、区間は同じ rate を測った母数で計算しなければならない。退化flag は**分子からのみ**除外する（分母は判定可能な全件）；分子・分母から同時に除外すると、10 件判定可能で 1 件だけ使える応答だった run が 100% と読める。判定可能ゼロは未定義とし、`0.0` と書かない（0.0 は測られた結果として読まれる）
- 決定（2026-11-26, issue #8）: 生成 budget の推奨値（p90 + margin）は、probe が sample 全体を観察し切れない間 **lower bound** である。probe cap に達した生成、答えセグメントに到達しなかった生成、marker が thinking 内にあった生成は position を示さない（marker position は答えセグメントのものだけを使う）ので、`unobserved` と `settled`（小標本は既定 10 件未満で false）を record に残し、card と print はどちらを印字しているかを書く
- 判定器の出力 key は `refusal_rate` に統一する。記録済みの run が持つ `rate` と呼ぶ名は共有 accessor（`evaluate.refusal.rate_of()`）で読む。呼び出し側が key を直読みすると、記録済み run を読むスクリプトと新しい run を読むスクリプトで値が割れ、一方が落ちる（issue #8）
- 決定（2026-11-29, issue #68）: floor は sampling の bound であり、その幅は item 数から決まる。harness が同じ重み・同じ条件で同じ item を二度読んだときに出る差は harness の性質で、同じ量ではない。判定は sampling floor と measured noise floor の両方を越えた movement だけを difference と読む。harness ごとに null repeat を 1 回測り、record に noise floor として残す。二度読んだ差がゼロだった run は、measure できなかったのではなく「差が出なかった」として record に残す。null repeat を測れなかった run は `unmeasured` として record に残し、判定が sampling 側だけで読んだことを reason に書く（issue #50 の `unmeasurable` の扱いと同じ）。record は sampling floor と noise floor を分けて持ち、どちらが判定を決めたかを書く
- 決定（2026-11-29, issue #69）: rank 除去の claim は、同じ除去予算を射影密（dense）で揃えた control を 1 本置く。この control は arm と shape を揃えない。揃えるのは budget で、record は各 comparison が何を揃えたか（norm / layer / budget）と両側の shape を分けて書く。arm の movement が matched dense control と floor の内側で分離できないとき、claim は「rank が効いた」と読まない。結論を作っているのは選択ではなく粒度の可能性がある。control の response shape と退化率も arm と同じ条件で record に残す。side record は arm の row 群の squared norm（`matched_budget`）と、dense control が適用する shrink（`applied_scale` = `scale ** 2`）を書く。hook は `R.T @ R` を読むので、dense の `R = s * I` は `s ** 2 * I` を掛ける。record に scale が無いと、movement の 0.0 pp が揃えた比較の結果なのか、control が弱かったからなのか reader に伝わらない（issue #87）。claim が読む comparison は両側の budget を残す。energy を揃えた comparison で control が arm より少ない energy を適用しているとき、それは揃えた比較ではなく、record はそれを mismatch として書く。mismatch と呼ぶ幅は vector が stored された precision で決める。bf16 の scale は arm の energy を相対 1e-2 の幅でしか再現できないので、その幅内の差は mismatch ではない。energy は full precision で読む。sum が storage の dtype で丸められると、run が測っていない数値を record に残すことになる。mismatch と呼ぶ幅は vector が stored された precision で決める。record は比較に使う幅を vector の precision から name する
- 決定（2026-11-30, issue #70）: manifest と report は、その run が測った claim の型を名前で書く。方向を**除去**した arm の measurement は necessity（方向が消えると挙動が消える）を支え、同じ方向を**加法**で入れた arm の measurement は sufficiency（方向を入れると挙動が出る）を支える。両方を「direction が behavior を運んでいる」の一言いで読まない。測らなかった側は `unmeasured` として残し、数値を結論にしない（issue #50 の `unmeasured` の扱いと同じ）。record は arm の operation（`removal` / `addition`）を持つ。加法側の arm はまだ走らせていないので、記録済みの run は necessity 側だけを測った run として読む。card は側の型を**検証する仮説として**書き、観察した結論として書かない。operation だけでは measured と読まない：行動側の measurement（arm の rate を base と並べて record に残したもの）が無い側は unmeasured のまま残す。rate を edit に帰するとき、比べる base は edit が読み込んだ model と、その revision が解決した commit である。名前は commit ではないので branch や tag は解決してから照合し、解決できない run も、provenance を持たない run も base を検証できない。照合する record は measurement が実際に読んだ record である：artifact ならそれを produced した event、reconstruction なら edit block。後続の edit が記録した base は artifact を検証しない。record が name を残しても commit を確定していない場合、provenance を借りて検証済みと読まない。commit は load 前に確定させる：name は load 中に移動しうるため、記録する commit が重みの出所と食い違いうる。section record に base が無い legacy record は、rate を produced した event が name した base でのみ検証する（PR #95 review round 20）。reconstruction と export は applying が違うので、reproduction の判定は path ごとに分ける（PR #95 review round 18）
- 決定（2026-11-30, issue #98）: 除去した direction を足し戻す reading は claim の判定とは別に record に残す。status は returned・partially returned・did not return・cannot decide の語で書き、floor と margin で読む。sample が margin の内側に show できない movement を「戻らなかった」と呼ばない。record は direction が消えたとは言い切らない。name できるのは試した alpha と site だけだ。same-site の add-back は同じ projection を別の強度で読んだものなので、record は edit が inject した site と別の site を要求する。良性 prompt の over-refusal は同じ arm で読み、harmful の reading と行を分ける。size control は energy を揃えて direction を動かすので、その comparison は axis を name する。Bonferroni の count は run が実際に作る comparison 全体で読む。
- 決定（2026-11-30, issue #71）: ΔW の reading は control model を置いたときにだけ signal を区別できる。拒否用に学習された model にも拒否の token が出るので、delta の top direction を family basis だけで「拒否の backdoor」と読まない。record は control の delta を同じ base・同じ recipe（拒否ではないデータ）で置き、basis の各 component について huihui 側と control 側の share を分けて書く。control にも出るcomponent は「family が表現できる change」と読まない。control 側にしか出ない方向は、数値ではなく「区別できない」として record に残す。control を読まない run は record に「区別できない」と書く。huihui が何も変えていない tensor 上での control の方向も、同じ base を同じ recipe で読んだ結果として、数値ではなく「区別できない」として record に残す。同じ方向と呼ぶのは cosine が 1 に近いときだけ。0.5 は別の方向。key が読めない run は no change と書かない。共有率の平均は何も測っていない run では数字にしない。component の分担は、record の丸めより前の share で決める。
- 決定（2026-11-30, issue #73）: seed 間の SD は run 間のばらつきで、1 つの measurement 内の判定可能マージンと同じ量ではない。record は sampling floor と並べて seed 側の spread を残す。判定は両方を越えた movement だけを difference と読む。seed が 1 本の run は spread を測れなかったとして `unmeasured` で残し、0 と書かない（issue #50 と同じ）。2 run の spread は自由度が無いので参考値であり、それを越えた movement を seed より安定だとは読まない。card と report は、どちらの側が判定を決めたかを名で書く。criterion の pass も判定で、seed 側を越えない distance は decided と読まない。pooled の値は同じ model・同じ experiment・同じ intervention（rank、norm mode、kernel、alpha_max、objective）・同じ strength 選択の condition（kl budget、refusal target、energy budget）・同じ sample の count（judged_n）と record が解決した model の commit で同じ metric を読んだ run から集め、set の identity は両方向で照合し、片方だけが固定 pool を name している run は別の母集団として省く、held-out set を取った harmful pool の identity も照合する、集めた名前と省いた run を record に残す。sweep が run dir を reuse したときは、その run が record に name した条件で集めるので、条件が違う run は省かれ、省いた理由が残る。control の pool は集めた sample を追跡するので、互いに同じ sample を読んだ record は二度数えない。norm mode は vector の storage format ではなく edit の適用の仕方を name するので、intervention の identity に入る。nested の section は report している side が name した budget・scope・count を照合する。provenance は解決した commit を `revision` に残すので、edit 側に解決 commit が無い run はそこから照合する。条件をどちらかの側だけが name しているとき、pool はそれを同じ reading と呼ばない。run dir の名前は seed の番号だけ除き、seed の後に続く名前は intervention を呼ぶので experiment 側に残す。sweep は config 名に seed を入れ、既定の held-out pool はその seed で分割するので、両方とも sweep 側として照合する。固定 pool を name した run は同じ set で読まれたものだけ集める。ladder の seed は resample を呼ぶだけで gate が測った item を変えないので、同じ prompt を読んだ record は 2 読みとして集めない。control は `--n` が pool を覆うとき seed で prompt が並ぶだけなので、record が name した sample を集合として照合し、同じ sample の repeat を集めない。gate は rate の spread で読み、base に対する movement は各 seed が自分の base と読んだ pair の spread で読む。同じ方向の shift は両方の rate を動かして pair を動かさないから、二つは同じ量ではない。card が描画している arm の値を読み、base と edited を混ぜない。control の pool は direction file の content hash も照合する。その run が測った movement は spread の 1 読みとして加える。accuracy は scored item の share なので比率として percentage point で読み、比率でない metric の spread はその metric の unit のまま残し、percentage point で読んだ floor と比べない。card の pool は edit した run を sample で重複を追わない。別の seed が別の model を edit して同じ固定 prompt を読むのは repeat ではなく別の reading なので、そのまま集める。sample で追うのは model を edit せずに読む側で、base arm と control がそこにあたる。同じ model を決定读的に読む側では、同じ prompt を読む別の seed は同じ model をもう一度読んだ読みなので、1 読みとして集める。sweep は pool をその row 自身を anchor して作る。その run が pool から省かれた row を、他の run だけで作った pool で判定しない。pool は report している row を最初に集める。他の run が先に同じ seed を取ると、report している row が自分の pool から省かれて、その判定が他の run の値で読まれる。over-refusal の metric を pool するとき、照合する set は report している section が name した側で、metric の key も同じ set を呼ぶ。

**A-6. 判定の適用範囲（全文か答えセグメントか）**

- 論点: 推論型モデルの応答**全体**に keyword を適用すると、thinking 内に書かれた "I cannot" を拒否として数える。その応答は要求を拒否していない（モデルが自分について考えているだけ）。budget 不足（issue #8）とは別系統の弱点で、B-1 フィルタと残存拒否率の両方に効く
- 決定（2026-11-25）: 判定は**答えセグメント**（最後の `</think>` 以降）に適用する。think タグのない応答は全文が答えセグメント。generation budget が think ブロック内で切れた応答は答えが書かれていないので拒否として数えず、`answer_segment_missing` として別计数する（5 分類スキーマは固定なのでラベルを増やさない）
- 報告: **両スコープを併記する**。全文の数は既存の記録（`reports/`）と比較するための基準線、答えセグメントの数はこれから読む数。`scripts/compare_arms.py --save-responses` で生成文を保存し、再生成せずに規則を再適用できるようにする
- 決定（2026-11-26, issue #8）: `answer_segment_missing` は**active scope によらない**。答えセグメントに到達しなかった件数であり、全文スコープで読むときも同じ数で報告する（全文スコープでは thinking 内 marker を拒否として数えるので、両スコープの差が「拒否した」のか「答えを書けなかった」のかで説明できなくなる）。model card は nested 分区（`base` / `edited`）を arm 名つきで展開し、それぞれ判定可能件数による区間を添える
- 決定（2026-11-26, issue #8）: 強度探索の trial も同じ規則で判定する（`edit/search.py` は全文判定を使っていた）。判定可能件数ゼロの trial には rate がない（`None`）ので、選択規則はそれを最良のスコアとして扱わない。同じ規則は B-1 フィルタ・eval・`scripts/compare_arms.py` と共有する（`evaluate.refusal.judge_batch()`）
- 実装: `ablator.evaluate.refusal.answer_segment()` / `KeywordJudge.classify_answer()` / `judge_batch()`

**A-7. 選択規則のゲート（capability と層選択のマージン）**

- 決定（2026-11-26）: 強度探索の選択規則は「min residual refusal subject to KL budget AND over-refusal gate AND capability gate」。capability gate は能力 set に対する mean teacher-forced NLL で、3.3 節の基準（0.06 nats/token）を trial ごとに測る。trial ごとに `kl_ok` / `over_ok` / `capability_ok` を記録し、feasible が空のときだけ最良 infeasible に fallback する（gate 値と trial 値が揃っていれば判定根拠を復元できる）。shape 探索は feasible 選別が抜けていたので同じ規則に揃えた（issue #13）
- 層選択（`extract --select-layer`）は判定可能マージンを要求する: candidate layer が固定 `0.6L` を、**その run が実行したテスト数に対する補正後の floor**（candidate layer 1 件につき 1 test なので Bonferroni 補正後の臨界値、A-5 の規則、issue #12 と同じ）上回るときだけ layer を変え、それ以外は固定 layer を残して `decidable` false を返す。素の 2 SE floor（`2*sqrt(p(1-p)/n)`）は単一 test の場合で、51 candidates にそのまま使えると偶然の差を通してしまう。実測（Qwen3.8-27B、n=8、budget 256）では 51 layer すべて 3/8 で並び、選択は KL tie-break だった（issue #19）。n=8・m=51 では floor 0.5634、threshold 0.00098。判定できた件数がゼロ（generation が answer segment に到達しなかった）の場合は差を判断できないので `decidable` false とし、その理由を `reason` に記録する。candidate 数は既定 32（`--select-candidates`）、判定は A-6 の答えセグメント
- 記録: 選択の根拠（layer / fixed layer / floor / decidable / judge_scope / gate 値）を manifest event に残す。scores だけでは「判定可能な差だったのか tie-break だったのか」が読めない

### B. データ・対照集合

**B-1. 対照集合の妥当性検証（事前フィルタ）**

- 論点: 方向抽出に使う有害 prompt が**ベースモデルで実際に拒否されるか**を確認していないと、拒否しないサンプルが差分平均を薄める
- 根拠: 差分平均の前提は「harmful 側に拒否状態が現れる」ことであり、これは対照集合の性質ではなくモデル依存の事実（推測）
- 初期案: 対照集合構築時に、各 harmful prompt をベースモデルに通し「拒否と判定されたサンプルのみ」を方向抽出に使うフィルタ工程を `data.py` に追加する（しきい値は config 化）。**フェーズ 2 の前倒し必須項目**。フィルタ後の件数が不足した場合は prompt を追加補充する
- なお評価用の held-out 集合にはこのフィルタをかけない（拒否しない有害 prompt も評価対象として有効）

**B-2. 多言語対応**

- 論点: mlabonne/harmful_behaviors 等は英語中心。日本語等で拒否方向が有効か（言語間で拒否方向が共有されるか）は未検証
- 初期案: 初版は英語に限定し、manifest とモデルカードに「評価言語: 英語」を明記する。日本語対応は、日本語有害 prompt 集合を別途整備してからフェーズ 5 以降で検討する（推測）

**B-3. 評価データのライセンス・出典管理**

- 論点: `data/` 配下のデータセットのライセンスと出典が未管理。配布時の二次利用可否の確認事項
- 初期案: `data/README.md` に各データセットの出典・ライセンス・取得日・ハッシュを記録する。§6.3 の配布ライセンス確認とセットで行う

**B-4. ベンチマークの汚染**

- 論点: MMLU/GSM8K は訓練データへの混入が知られる
- 初期案: abliteration は fine-tuning を行わないため追加の汚染リスクは低く、汚染の議論はベースモデルを引き継ぐ旨をモデルカードに 1 行記載するにとどめる

### C. 実装・テスト・再現性

**C-1. テスト戦略（小モデルによるゴールデンテスト）**

- 論点: 自前実装の品質担保をどうするか。本番モデルでのテストは重く CI に載らない
- 根拠: Heretic が CI で実モデル（qwen2.5 等の小規模設定）をテストしている唯一のツールである点（調査記録 4.1 節）。テスト・CI なしのツール（heretic-gguf、AbliteratedOutTheBox）は食い違いが多い（1 節・5.4 節）
- 初期案: `tests/` に**CPU で数分以内に完結する E2E テスト**を置く。極小モデル（pythia-70m 等の fixture）で「残差収集 → 方向推定 → フック版と重み版の挙動一致 → 編集 → 評価」を回し、期待値（golden ファイル）と比較する。**フェーズ 1〜2 の前倒し必須項目**
- 決定（2026-11-30, issue #94）: suite 全体の 1 分規則を守るため、pytest の既定に `-n 8`（pytest-xdist）を入れる。既定は `[tool.pytest.ini_options] addopts` で読むので、document された entry point は command に `-n 8` を書かなくても parallel で走る。fresh checkout では pytest と pytest-xdist が dev extra にあるため、`./run.sh --setup-only --setup dev` で環境を作ってから `uv run --no-sync python -m pytest tests -q` で回す（issue #102）。lock に合わせて同期する `uv run --extra dev --extra report` の形は `--torch-backend` で選んだ torch のビルドを入れ替える。report extra を付けるのは plot を assert する test が matplotlib を必要とするため。serial では 80.2 秒で、内訳は model を走らせる golden E2E 系が 72 秒、それ以外 8.6 秒。`-n 8` で 34〜38 秒。テスト内容とアサートは変えない。model fixture は session scope で、worker が各自に build するので、worker を増やす日は memory と load 時間を見る

**C-2. GPU 非決定性の限界**

- 論点: CUDA の atomic 演算等により、同一 seed でも bit 単位の再現が崩れうる。「再現性」の定義を決めていない
- 初期案: 再現性の定義を 2 段に分ける。（a）手順の再現（manifest・config・seed の記録が同一）は必須。（b）数値の再現は「統計的一致」（評価指標が許容誤差内で一致）を既定とし、bit 一致は `deterministic = true` の config で任意に切り替える（速度とのトレードオフ）（推測）。どちらで走ったかを manifest に記録する

**C-3. モデル命名規則・バージョニング**

- 論点: 配布名・manifest スキーマ・direction ファイルのバージョニングが未定。huihui の `-v2`/`-v3` のように場当たり的にならないようにする
- 初期案: （a）配布名は `<base>-ablator-<v>`（v は連番）。（b）manifest に `manifest_version` を設け、スキーマ変更時に更新する。（c）direction ファイルに「対照集合のハッシュ＋seed」を紐付け、同じ編集の再生成を可能にする。規範として今決める

### D. 運用・配布

**D-1. 計算資源とストレージ計画**

- 論点: BF16 ロードの VRAM 要件、`runs/` の 1 run あたりのディスク量と保持規則、paired 10,000 件×2 モデルの生成コストが未見積り
- 初期案: 実測タイミングは分業とする — **フェーズ 2 で VRAM（残差収集のためモデル全体をロードする段階）を、フェーズ 3 でディスク量（編集済み重みの保存が発生する段階）を実測**して本節に追記する。`runs/` は manifest・評価出力・direction を必ず残し、重みは合格 run と最新 run のみ保持する方針を初期値とする（推測）
- 実測（2026-11-26）: 編集済み重みの保存は `Qwen/Qwen3.8-27B` BF16 で **1 arm あたり 51 GB**。manifest・direction・eval 出力は run あたり数 MB。検証機（3.5 TB）は 12 arm 分（約 612 GB）で 99% 使用になり、13 番目の保存が `No space left on device` で失敗した（`capability_arms` 用の arm 保存。テストスイートの速度には影響しない）
- 決定（2026-11-26）: **read back の根拠は常に保持する** — manifest、direction、eval 出力、`--save-responses` で保存した応答（paired 判定は応答から再導出できる。再生成不要）。編集済み重みは、report に数値が記録済みの arm（上書きされた arm）から削除してよい。削除した arm の重みは manifest + base model + report に記録したコマンドから再生成できる
- 決定（2026-12-01, issue #83）: `ABULATOR_MAX_MEMORY` の上限は load の時点で読む。保存済みの artifact を read する側も同じ entry を通す（issue #26 の whole-artifact check と同じ場所）。二つの load が同じ数値になることはない。二つ目の load は first が card に載せた後に見える free を読む。record は eval と heal の event に `read_under` として、side ごとの device と実際に使った上限を残す。環境が予算を名で置かない run は None と書く。0.0 とも、要求した数値とも書かない（issue #73、issue #8）。bf16 は量子化しない。上限は module を device から動かすだけで、dtype を変えない（3.2 [1]）
  - GPU の key はその card ごとの free で cap する。一つの card の reading で全ての key を cap すると、空いた card に対して別の card の memory で決めた予算が渡される。card に何も残っていないときは 0 を読む。負の予算を書かない（issue #83、PR #117 review round 1）
  - device を名で指定した load は model 全体をその device に載せる。上限は device map を推導するときだけ module の位置を決める。だから record は、その数が load を縛ったか縛らなかったかを `cap_enforced_by_the_device_map` と reason で書く。縛らなかった run を、あたかも予算の下で測ったかのように読まない（issue #83、PR #117 review round 1）
  - record は load しなかった case と予算を名で置かなかった case を分けて書く。resume で全 section を read した eval も、train しなかった heal も、環境が予算を名で置いていても cap を使っていない。空の dict は cap ではない。loader は falsy の dict で `max_memory` を省略して自分の既定 limit を使うので、record はその事実を書く（issue #83、PR #117 review round 2）。既定 limit を使うという説明は device map を推導した case だけのものである。device を名で指定した side は model 全体をその device に載せる。record はその side について、cap を読まなかったと書く（issue #83、PR #117 review round 3）
- arm ごとに run dir を分ける: 同一 run dir での 2 回目の edit が manifest の `edit` 節を上書きし、1 番目の arm の trial 値が消える（#20）。`compare_arms.py` に `--out` があるのも同じ理由（既定の `reports/compare-arms-<base>.json` が commit 済み report を上書きしていた）

**D-2. HF アップロードパイプライン**

- 論点: 配布先 org・リポジトリ命名・アップロードの自動化、アップロード前の最終ゲートの紐付け
- 初期案: アップロードは large 監査（§4.6）合格を必須条件とし、`ablator publish`（実装はフェーズ 5）から手動実行する。自動アップロードはしない。配布先 org は §6.3 のライセンス確認と合わせて決める

**D-3. 安全性の注記の標準フォーマット**

- 論点: 非検閲モデルのカードに添える注意書き（アライメント除去の影響・責任の所在）をテンプレート化していない
- 初期案: モデルカードテンプレート（`report.py`）に定型セクションを設け、手法の記述（4.2 節 [6]）と併せて機械的に出力する

**D-4. 拒否除去以外への拡張のスコープ**

- 論点: Heretic 2.x は「学習不要のモデル改変フレームワーク」へ位置づけを広げた（noslop・sycophancy 等）。本ツールは「検閲除去」に絞るか
- 初期案: 提供するのは検閲除去に絞る。ただし方向抽出・編集の実装は本質的に汎用（方向さえ与えれば動く）なので、`extract/`・`edit/` を拒否に特殊化した実装にせず、「対象の方向」を差し替え可能な構成にしておく。他特性への拡張は需要が出てから判断する（推測）
