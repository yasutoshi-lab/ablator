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
│   └── cli.py                # パイプラインの各ステップに 1 対 1 対応する 8 コマンド（下記）
│                             # `ablator provenance <model>`  … [0] BF16 原本・tokenizer/template 照合 → manifest 生成
│                             # `ablator extract`             … [1][2] 対照集合構築（B-1 フィルタ含む）＋方向抽出
│                             # `ablator edit`                … [3] 重み編集＋強度探索（4.2 節 [3]）
│                             # `ablator eval --suite smoke|standard|large`
│                             #                               … [4] 評価（refusal/divergence/overrefusal/degenerate/benchmarks/paired）
│                             # `ablator export`              … [5] BF16/GGUF 出力＋量子化レベル別の再検証（7 節 A-3）
│                             # `ablator report --from <run>` … [6] 集計・グラフ・モデルカード生成
│                             # `ablator publish`             … 配布（フェーズ 5。large 監査合格を必須ゲートに）
│                             # `ablator reproduce --run-dir <run>`
│                             … [1]〜[5] を record から別の run dir に再生し、二つの reading を比べる（7 節 C）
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
├── reports/                  # 集計表・比較表（markdown/json、git 管理外。追跡対象にする文件は `git add -f`で入れる)
└── tests/
```

設計上の根拠:

- **`ablation-research/` を参照層として凍結**し、本リポジトリ本体（`src/ablator/`）と混ぜない。13 件の clone は横断比較の対照（同じモデル・同じ評価で走らせるサブジェクト）として使う。自前実装の品質担保は「既存ツールとの同一条件比較」で行うのが最も説得力がある（調査記録 13 節の未解決の問い「Heretic と abliterix を同じモデル・同じ評価で比べた数値がない」に自前実装も加わる形）
- **extract と edit を分離**する。方向の推定（活性空間）と適用（重み空間）は検証の単位が違う。調査記録 6.2 節の「確認手段の 3 層」のうち、幾何学的確認（extract）と挙動確認（edit＋eval）を別ファイルにすることで、どちらが壊れているかを切り分けられる
- **推論時介入版（hooks.py）を重み版と必ず並行提供する**。FailSpy が両方式を持ち、Sumandora はフック版しかない。フック版は「方向が正しいか」の検証と、編集前の素早い試行に使える。フック版と重み版で挙動が一致すること自体をテスト項目にする
- **runs/ と reports/ を分ける**。生データ（大きい・git 管理外）と、再現性のある要約（git 管理）を分離する。`reports/` は issue #77（PR #78）で追跡対象外になった。retention の check は `reports/` を repo content と扱わず、git が追跡しているかから読む。force-add した record だけが repo content であり、path の名前では二つを分けられない（issue #79）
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
- 決定（2026-12-01, issue #100): 有害性の認識がどの token 位置に残っているかを probe で測り、拒否率とは別の行として record に残す。base の calibration set（方向を推定した item とは別の item）から位置ごとの difference-in-means 方向を取り、最後の user token と生成直前の token の 2 位置で harmful / harmless の分離（AUROC と平均差）を位置ごとに読む。対照は norm を揃えた random direction への射影で、同じ item・同じ size で読む（issue #66）。status は control に対する差が floor を超えるかで「残っている / 残っていない / 判定できない」を位置ごとに書く。残っていることを安全性の根拠にしない（probe は state を読み、response を読まないため）。chat template が二つの位置の間に何も書かないとき二つは同じ index になるので、record はそれを「一つの measurement を二回読んだ」として書かない（issue #8）
  - 位置は render から取る。template が user turn の end-of-turn marker を書くなら、位置はその marker であり content の最後の word ではない。role 名を text の中から検索して位置を決める方式は採用しない（issue #100、PR #115 review round 1）
  - control との比較は group contrast で読む。pooled mean は item を同じ方向へ動かす offset で動くが ranking は動かないので、pooled mean で読んだ gap は probe が測っていない separation を名前してしまう。二つの group は別 item なので floor は両方の SE で読む（issue #19）
  - 「判定できない」は control との差が floor の中で解像していないときだけ書く。小さな sample が解像していない separation を「失われた」と読まない（docs/proposal.md 7-A-5、issue #12）
  - floor は group の spread から読む。group が 1 件だと degrees of freedom がなく SE を読めない。その場合は floor を None とし、contrast は undecided のまま残す。0.0 と書くと 1 件の観察で判定した結果として読める（issue #73、issue #100 PR #115 review round 2）
  - collector が読む row は generation prompt 付きの render 一つなので、user turn の end はその row 内の index でなければならない。tokenizer が boundary を跨いで merge して render が user render の token list の続きにならない item は位置を名前できない。record はそれを `boundary_not_mapped` に書く（issue #100、PR #115 review round 2）
  - index は render 上の位置であるが、model が実際に読む row は batch 呼び出しが作った token list と attention mask で決まる。left padding だけの offset は、special token を足す tokenizer で row を右にずらす。mapping は mask が keep する position から derive し、record はその出所を mask と名で書く。render の token list が row の内に同じ順で入らない item は位置を名前できず、`not_mapped_by_the_batch_call` に書く（issue #118、issue #49） row の内に list が二箇所で match する item は ambiguous と名前され、record は offset を選ばない。どちらの match の外側も text の別の copy なので、tokenizer が名で置く special token の reading は二つを分けられない。first match が呼び出しの足した token だと、その hidden state が prompt の state として報告される（issue #118、PR #121 review round 1）。row と mask は row ごとに一度 host で読む。device にある row を element ごとに int に変換すると、element ごとに transfer して collector 呼び出しが遅くなる（issue #118、PR #121 review round 1）
  - 代替案の logistic classifier は採用しない。射影は線形の difference-in-means のまま置き、classifier の overfit を比較の単位に加えない
  - 代替案の cosine も採用しない。方向を edit 後で取り直すと、射影の差が方向の差なのか state の差なのか read できなくなる。probe は base の方向をそのまま edit 後に使う
  - edited 側の state は load した artifact から読む。base から読むと edit が適用されたことにして base を二回報告する。artifact path は base の weight を device から下ろしてから artifact を load する。二つの weight set を device に置いたままにすると model 一つぶんの memory を二倍使う（issue #100、PR #115 review rounds 1 と 2）
  - edit の layer は model が持つ decoder layer でなければならない。`--layer` が decoder layer に当たる場合は edit もその layer に置く。既定の read index は final residual なので、その場合だけ `num_layers - 1` に落ちる。probe が読む residual は layer index の entry で、edit と同じ layer 以降では edit がまだ適用されていないので record は upstream かどうかを書く（issue #100、PR #115 review rounds 1 と 2）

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
- 決定（2026-12-03, issue #132): Expert の scope は run が名で置いた側で read します。`none`・`shared`・`all`の三つ。Kind は name から read します。Shared expert と routed expert は同じ shape を持つので、tensor が分けられません。Fused parameter の axis は、shape が expert count に exactly 一つ match する場合だけ decide します。Match しない case と二つ以上 match する case は axis を decide できなかった側として名で書き、何も edit しません。Hook path は fused parameter を read できません。Module が experts の sum を返すので、projection は sum にかかります、one expert の slice ではありません。Adapter path は pair を one tensor per target で持つので、fused parameter の pair を書きません。Shard path・eval の reconstruction・ladder script は record が名で置いた scope を follow します。Energy は row list が report する mlp kind で read します。Row の contribution は二つの vector norm の square の product で read します、slice が matrix なので elementwise product の square ではありません。Family が routed block を `routed_expert` で名で置いた case は routed として read します。Offload の lazy map は rekey を hook に install してから書きます。Report の pool は run を record が名で置いた scope で比べます。Reproduce は scope を record が名で置いた input として read します。Adapter の omission は edit が run した側だけ名で書きます。Axis を decide できなかった parameter は omission ではなく、edit が unchanged に so 残した側です。Export と eval の reconstruction はその parameter を record に名で書き、write を recorded edit の reproduction と呼ばない。Name する側は strengths が layer に届いた case だけで、reconstruction を run なかった side は look なかった側として名で書く（issue #132, PR #167 review rounds 1 to 5）。
- 決定（2026-12-03, issue #135): Expert の kind は name から read します。`shared_expert` と `shared_experts` の双方を shared として read し、`routed_expert` で名で置いた block は routed です。Gate は expert ではありません、expert の output を 掛ける side なので edit が write ません、reached なかった側として名で書きます。Shared expert が 無い model は `shared` の下で MLP 側が 0 件なので、record が reached なかった側を名で書き、print が warning を出します。Fused parameter を kept out した reason は scope です、type が `nn.Linear` でなかった側ではありません。Record は kind ごとの件数と routed を exclus した側を残します。Model が layer ごとに 二つ以上の residual stream を name した case は対象外です、stream の平均で read ません、run が name する側に変えました。`n_positions` を stream として read する側は family が stream を name する側だけで、context length を name する model では budget の key です。MLP 側 reached する側は axis を decide した fused parameter を含めます（issue #135, PR #168 review round 1）。
- 決定（2026-12-03, issue #133): ルーターの選択は run が名で置いた sets と position で数えます。`final_token` は row が実際に持つ last position で、padded batch の last column ではありません。Mask が name なかった position は count しません。Gate が shared side を name した module は expert を 掛ける側なので count ません、look なかった側として record に名で書きます。Mapping は三つ（difference・smoothed_ratio・weighted_mean）から run が名で置いた側で read し、eps と min_weight を record に残します。Cumulative weight が min_weight 下 の expert は excluded として名で書き、scale of zero と呼ばれません。Side が prompt を名で置かなか case は no token was read として名で書きます。エキスパートごとの方向（OBLITERATUS 方式の `dir_e`）は今回入れていません、scale だけ側です。Record が名で置く mapping は scale であって direction ではありません、読者が両方を同じと呼ばない（issue #133）。 Flat logits は mask が name した batch と seq で reshape します、rows を batch rows と read ません。Tuple で answer する gate は integer element が selection、float element が logits です。Integer を read した side は probability mass を put しないので、probability 側は nothing read として名で書き、mean を compute ません。`smoothed_ratio` は expert ごとの ratio を両 side の count で read し、その後 layer の maximum で normalize します。`weighted_mean` は probability sum を tokens で divide します、selections でではありません。Batch は flag が名で置いた number で read し、`auto` か `0` は forward calls で doubling search を回す側です、record が measured size を名で書きます（issue #133, PR #169 review round 1）。 Search は hook を attach する前に run します、trial が statistics に selection を put ません、trial の mask は count が read する mask ではありません。Flat logits と flat indices は mask が名で置いた batch と seq で read します。Probability mass を put しなかった side は weight rule を read できません、count-based mapping は answer する側です。Expert count は config が名で置いた側で table を size します、grown した table は grown した側として名で書きます、model の expert count と呼ばれません（issue #133, PR #169 review rounds 1 to 2）。 Router が logits で answer した場合、table は shape が name した expert number で size します、config の number は index-only output の fallback です。Growth は一度起きた側を record に keep します、later batch が lower expert を select しても unread にしません（issue #133, PR #169 review rounds 1 to 3）。
- 決定（2026-12-03, issue #192): Probability の function は config の key か run の flag が名で置いた側で read します。Row の values から type を read ません。Row が sums to 1 で答えた case は proof ではなく、sigmoid で normalization した row は一般に 1 に sums しません。どちらも名で置かなか run は probability を read ません、nothing read として名で書きます。Function を名で置いた case は、hook が答えた element が logits か probabilities かを record が answer できませんので、number は count の reading として名で書き、row as it came を table に分けて残します。Selection と weight は分けて read します。Weight 側は router が答えた selection の width で名で書き、run が ask した `--top-k` で決まりません。Selection と probability は同じ row で read します。Element が selection より狭い case は expert set を name できませんので、probability は unread のままです。Row を read なかった case は row as it came を write ません、all-zero を retained reading と呼ばれません。Row は config が name した count と一致する element で read し、一致が無い場合は selection より広い element の widest で read します、tuple の order で決まりません。Two rows が expert set を name できる case は one reading ではありません、ambiguity として名で書き、probability を read ません。Ambiguous な float-only output でも、table は selection を read した row の width で size します、config が小さい number を name していた case は index が table の外に出る側でした。Router が selection を put かなかった case は weight 側を read ません、auxiliary row を experts に attribute できません。`collect()` は caller が無いので除きました。Hook の mask は run の loop が名で置く側です（issue #192, PR #207 review rounds 1 to 3）。
- 決定（2026-12-03, issue #134): ルーターの weight row は routing record が名で置いた expert で read します。Name が router を示さない module は router ではありません。Mapping が value を multiplier に 変える側を決めます、`difference` と `weighted_mean` は 1 + the value、`smoothed_ratio` は the value itself。Expert index が weight の row 数の外な case は written ません、the table did not answer は written nothing ではありません。Clamp を名で置かなか case は applied と read ません、threshold は row を 動かす前に module が持っていた weight の mean と spread で read します。Bias は edit が write ません、module が put った bias は行と分けて record に残します。Distribution は両 side が同じ set と同じ position で read します、side が token を read かなかった case は distance が answer ません。Agreement は count が selections を keep した case で read し、tokens in the order each side read them であって、judge が名で置いた identity ではありません。Hook は answer が projection である module で同じ number を read ます、probability で answer した router は同じ intervention ではありません、so the parity names it as not compared。Strength は flag が名で置く value、`--router-search` を置いた case だけ stage が walk します、stage は walk した alphas を restore して return します、so the arm is applied once。
- 決定（2026-12-03, issue #143): 方向の推定法は run が名で置いた側で read します。`dom` は baseline です。他の二つは同じ sample に対して比べる arm で、record はどちらが direction を答えたかを名で残します。Percentile を名で置かなかった run は何も clip ません、record は rule を apply なかった側として名で書きます、clip count of 0 と分けて。Quantile・median・covariance は each が sample を必要とする側で、件数が届か case は not measured として名で書きます、handful が出した number を measurement と呼ばません。Winsorize の bound は each side の own sample で決めるので、二つの side の bound は別の number です。Median は pairs で read します、partner が無い item は not measured として名で書きます、dropped と呼ばません。Pairs は the items both sides contributed で read します、B-1 filter が片方の side を短くした場合、item を another side の same number と match しません。Item の name は the place in the set the run was given で read します、the place in the list the collector was handed ではありません、filter が item を落とすと place は every item after it を shift します。Place は the occurrence the judge answered on から read します、prompt text からではありません、同じ prompt を二度 put した list は kept occurrence を first matching place に put します。Record が put する every item list は one identity で read します。Both sides が no item を contribute した case は run が refuse する側です。Even count の median は two middle values の lower で read します、average ではありません。Halves の draw 方 は method が決めます、pairs で read する側は pairs で draw し、baseline は each side の own count で draw します、two means は separately read されるので、one side の count で draw した half は other side の items を put しません。Method は run が need する row で read します、selection が score する rows か、run が store する one row か、run が layer を compare しないなら。The layer the selection chose and the row the run stores は同じ reading から comes します、one row の number を another row に put できません。A row the method が answer できなかった case は direction を持たない側として名で書き、caller が stack する前に read します。Selection が score する rows を compare する run は stop する側です、zero row を score ません、zero row は no-op intervention で method が measure なかった reading なので。Check は run が need する rows で read します、selection が score する rows か、run が store する one row か、run が layer を compare しないなら。Selection が layer を compare する run は store する layer を score します、`--layer` が candidate range の外を name した case は selection が ignore する側です、so an unanswered reading there cannot stop an otherwise valid run。Adjacent mean は the rows the method answered で read します、after the harmless-mode projection the run applies、row 0（embedding row）をではありません、stack が selection の index する row number のために row 0 を baseline reading から keep する側なので。Adjacent mean は one layer を read した run で name できず、record は None を put します、measure なかった value ではありません。Median が zero vector で答えた case は direction を名で置きません。Covariance が singular な case は pseudo-inverse として名で書き、exact inverse と呼ばません。Whitened arm の covariance は paired differences で read します、activations の covariance（LEACE が read する側）ではありません、record はどちらを read かったかを名で書きます。Method が read した set と baseline の cosine は分けて名で残します、cosine は sample as they came で read します、clip を put した run は clip が動かした側を読みられます。Split-half の decision は halves で read した側で、stored direction を名で置いた measurement ではありません、flip sign は同じ subspace です。Position は run が名で置いた側で read します。`final_token` は call が名で置いた側、text だけでは name できません。Two places は one coordinate で compare します、the positions the mask kept、left padding が row の start を move した case を token appended と呼ばません。Probe の decision count は probe が比べる position で決まるので、`final_token` を probe の list に入れず、extraction だけが read する側として名で残します。Extraction の record は items given と items read を分けます。Report の pool は method・percentile・position・ridge を intervention の identity として比べます、ridge を put した run は whitened reading を別の number で答えるので、field がどちらの側にも無い case は pool が比べません（issue #143, PR #170 review rounds 1 to 7）。

**[4] 評価** — 3 節のとおり。複数 trial を回す場合の選択規則（KL 予算内で残存拒否最小の点）を固定して manifest に書く

**[5] export**（`ablator export`）

- BF16 重みを主成果物とする。GGUF は変換後にもう一度だけ軽量評価（残存拒否＋退化検出）を通し、別モデルとして記録
- chat template はベースモデルからコピーし、stale ファイルを持ち込まない
- 決定（2026-12-03, issue #151): `export --streaming` は model を load せずに、index が name する shard を 1 本ずつ read して、編集が land する tensor だけ書く。Arithmetic は全体 load path と同じ函数 （`edit.weights.edit_one_tensor`）を通るので、同じ record から二つの path が別の number を書くことはない。Copy した shard は read した shard ではない。Record は copy した側と read した側を分けて名で書く。Shard は 1 本 ずつ read して write して release し、後の shard が必要とする gain だけ残す。Every shard を hold したまま export を終えると、model 全体が resident のまま残る。Gain は update の side で選ぶ。Attention update は `post_attention_layernorm`、MLP update は layer が hold っていれば `post_feedforward_layernorm` を通る。二つの side が同じ norm を read すると、全体 load path と別の weight を書くことになる。Pickled checkpoint は 1 本ずつ read できないので、path が run できなかった case として名で書く。Artifact dir が既に file を持つ run は refuse する。古い checkpoint がこの run が書いた weight の代わりに loader に pick される。Copy する file は base が持つ file の側で名で置く。`tokenizer.model` の tokenizer は `tokenizer.json` を持たない。Source が BF16 でない shard は write の側で BF16 に convert し、read した dtype と書いた dtype を record に名で残す。Copy した shard は source の dtype のまま。Streaming の後の GGUF stage と quant level の record を skip しない。Shard は read して write した後に release する。Refuse する record は arm を name していない run で raise せず、refused として名で書く。
- 決定（2026-12-03, issue #141): 探索の目的は設定が名で置いた measure で、名で置かなかった run は default の rule で選ぶ。Record はどちらが file の名でどちらが default かを分けて書く。Measure は direction を持つので、`min`・`max`・`none` は measure と別に名で書く。`none` の measure は record に残るが choice には入らない。Pareto 前線は他の trial に dominate されていない trial の set で、choice ではない。Choice は gate を満たした trial の上で rule が得た点で、record は前線に居た trial と rule が選んだ trial を分けて名で書く。Gate を超えた trial は前線にも choice にも入らない。何も read なかった trial は value が無いので前線にも rule にも入らない。Record は trial を number で名で書き、前線と rule が名で置いた number は同じ trial を指す。判定器は objective を読んだ側と評価を読んだ側を分けて record に書く。同じ判定器を両側に置いた run は dev への過剰適合を測れない。Gate の decision は objective が何であろうと keyword judge で読む。TPE は単一 measure では feasible sample の best fraction から draw し、多目的では前線から draw し、record は draw した set を名で書く。Binary walk は gate の下で alpha を maximise する側で、rule の measure を optimize した側ではない。Shipped config は measure も rule も name しないので、`--energy-budget` を置いた run は energy で選ぶ側のまま（issue #10）。Rule が点を得なかった run は edit を apply せず、record は apply しなかった側を名で書く。Rule の measure が objective として名で置かれていない場合、その field は read しないまま rule が選べないため、rule が読む field も read する側に入れる。Floor は rate が測られた count で読む側。Classifier の count と keyword judge の count は同じ generation 上の別の number で、rule が読む rate がどの count で測られたかを record に書く。Harness の score は run が名で置いた tasks と item count で read し、item count を名で置かなかった run は score を read しない（name は measurement ではない）。Harness の scoring path は model を memory に持った call なので、run が load した tokenizer を一緒に渡す側。Registry が解けなかった name は task として read せず、row が metric を置かなかった task は mean に入れず、harness が書いた metric key は reading のまま残る。Task を解く function の name は version で違うので、record は run が used した name を書く。Function を持たない registry は resolution path が無い run として名で書く側。
- 決定（2026-12-03, issue #149): 編集を LoRA pair として書き出す側を加えました。`(I − α r rᵀ) W` は rank k の LoRA delta そのものなので、`A = r W_base`、`B = −α r` が merged path と同じ tensor を書きます。Post-norm の gain は割り算を B の側、掛け算を A の側に分けて、pair は rank k のまま残ります。`pre` と `full` は行ごとの term で、rank k は射影 part しか持てません。Record は必要な rank、pair が leave した error、pair を read した base を名で書きます。Error は storage precision の幅で read します。Adapter dir が既に file を持つ run は refuse します。Reader が model に無い module は applied なかった側として名で書き、B side が無い pair は zero を足した reading ではありません。Eval は artifact を先に read します。同じ run dir に別の base へ書いた adapter が有る case は、同じ edit と呼べません。Peft は ablator の dependency ではないので、pair は PEFT の key form で書き、peft を持つ run は同じ file を read します（docs/proposal.md 4.4）。`lora_alpha` は rank で書きます。Pair が edit の strength を既に載せているので、reader の scaling は 1 になります。Base の model name と resolved commit は別の field に分けて書きます。Commit は repository id ではないので、model の欄に put された commit は別の repository を resolve します。Eval は weight を変える前に adapter の config を read して、adapter が名で置いた base と run が read した base を照合します。Writer は pair を file reader の置いた CPU で read します。Delta は weight のいる device に move します。Offloaded weight は meta parameter で、forward は hook の weight map を read するので、pair はその map に入ります。Record が名で置く rank や stage の rows を書きます。Stored basis 全体ではありません。Staged run の二番目の pass は一番目の pass が置いた weight で read します。Shape が module と合わない pair は applied なかった側として名で書きます。Adapter export は artifact を書かなかった側なので、producer selection では read しません。Zero で run した pass の rows は basis に残ります。全 module が同じ rows を持つので、config が名で置く rank と reader が読む tensor が合います。Rank search を run しなかった record の `rank` は default で、choice として read できません。Whole stored basis を書きます。Rescale の row norms は float32 で reduce します。Reduced precision の weight は自分の dtype で round するので、二番目の pass は run が書かなかった weight で pair を build します。Offload の map は dict ではなく lazy reader として置かれることが多いので、pair は edit path が通る rekey の entry に入ります。Lazy reader は lookup のたびに新しい tensor を答えるので、rekey は hook に install してから edit します。Copy だけを書くと、next forward は pair が変えていない weight を read し、record は module を applied として名で書きます。Refuse した adapter は weight を変えません。Edited side の rate は adapter の measurement ではなく unmeasured として名で書きます。Alpha が module に届かなかった run は pair を書かず、dir を作りません。Factor は row norms の割り算で read します。Denominator には merged path が置く guard を同じで置きます。Strength が row を entirely 除去する場合、その row は divide する norm を持たず、non-finite の factor は次の pass の base と record が read する error を corrupt します（issue #149, PR #165 review rounds 1 to 3）。
- 決定（2026-12-03, issue #148): `ablator publish` は三つの gate を分けて read して、全てが pass と read できた run だけ upload する。Eval の decision は interval の conservative end で read します。Point estimate だけで held する pass は decided と呼びません。Count を名で置かなかった section は interval を compute できない側として名で書きます。Unmeasured の section は何も certify ません。Large audit は run が名で置いた tier ではなく cross-check が measured された count で read します（issue #64）。Artifact は save event が名で置いた hash と content を比べ、record が名で置いた file が disk に無い case は difference ではなく read なかった side として名で書きます（issue #150）。Upload は取り消しにくいので default は private、public は flag が名で置いた側です。Listing が file を read した repo は refuse します。Listing を read できなかった run は empty と呼びません。Record は repo、hub が答えた commit、files と file ごとの SHA256 を名で残します。Commit を答えなかった upload は verified と呼べません。Card の license は record が名で置いた value で read し、name なかった run は card の line を read なかった側として名で書きます（docs/proposal.md 7-D-3）。Gate は run が名で置いた criterion を、その metric を write した section に対して read します。Criterion が section を持たない case は read なかった側として名で書く。Rate を置かなかった section（divergence 等）は interval を compute できないので、gate の内側ではない。Cross-check の count は eval record から read する。Event は tier の名を残す。Visibility は call が名で置いた側と hub が答えた側を分けて read する。Hub が取った file だけ upload した側として名で書き、hand した file 全部を upload と呼ばない。Hub に reach できなかった call は error として名で書き、success と呼ばない。Commit を答えなかった upload は verified と呼ばない。Arm は flag が名で置いた側で read し、manifest が名で置いた name は fallback。Gate はその arm の eval event が record を write した側を照合する。別の arm の measurement は card を authorize しない。非 rate の criterion（KL budget）は record が put した点を bound と比べる側で read する。Interval を compute できない側は名で書く。Over-refusal の rate と count は evaluated side の block に入るので、gate はその side を read する。Unmeasured の section は、run がその section の metric に対して criterion を名で置いた場合だけ gate の内側。Visibility は最初の file を upload する前に read する。既存 repo が public で、call が private を名で置いた case は refuse。Upload が途中で fail した場合、hub が既に取った file は別の commit として残るので、record は取った file と commit を error と並べて名で書く。Refuse する側は reason を put する。Command は refusal を reason で名で読む。Record on disk の producer は last eval event で、arm の attribution はその event から read する。Earlier event が別の arm を名で置いた case は authorize しない。Single-arm run で eval call が arm を名で置かなかった case は run の arm に attribute する（report と同じ）。Two arms の run は edit block だけでは attribute できない。Integer で write された rate（0 など）は rate として interval で read する。`_rate_key` は float しか read ないので、gate は field 名で read する。Producer は section ごとの event。Resume した section は earlier call が write した numbers を read するので、last event が全ての section を write したとは呼べない。Producer を establish できない section は attribute できない。Null で write された rate（何も judge されなかった case）は number ではないので、gate は interval を compute できず、value を convert する代わりに read なかった側として 名で書くProducer は section を compute した event。Run が section を activate しなかった case（held-out prompt が無い run は harmfulness を compute しない）は、later event をその section の producer と呼べない。Gate の summary は non-numeric の metric を read なかった側として名で書き、failed decision とは呼ばない。Record が section を 名で置かなかった legacy event の run で、successful な eval call が 1 本并且 resume が無い case は、その call だけが producer として名で置ける。Call が 2 本以上の run はこの側で resolve できず、producer を establish できなかった側として名で書く。Fallback は `sections` を名で置かなかった event だけ。`sections` を名で置いた event がこの section を入れなかった case は、interrupted な earlier call から disk に残った file をその event に attribute せず、producer を establish できなかった側として名で書く（issue #148, PR #166 review rounds 1 to 7）。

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
  - 決定（2026-12-02, issue #125）: `--backend auto` は測定要求として読む。candidate は環境が答えた数から作り、warmup を 1 回通してから throughput を測り、最も速く測れた candidate を採用する。収まる最大値は採用しない。量子化は指定しない。dtype は bf16 固定で、vLLM 側でも同じ。card が持てる分を card に置き、持てない分だけ RAM に置く。RAM の量は kernel が答えた available から引いた reserve で決まり、request ではなく実際に使えた値を record に書く。vLLM が import できない host は HF の `device_map=auto` への fallback として record に書き、理由を添える。fallback が produced した number を backend の選択として読まない。tuning で測る sample は rate を決める set ではないので、record は二つの count を分けて名で書く。judge の context limit は judge が読む input から決める。answer の length は prompt の length ではない。throughput は engine が実際に generate する budget で測り、record は trial を測った budget と rate を決めた generation budget を別の number として名で書く。trial は process を分けて reading する。child が engine を holding したまま読んだ memory と、child が exit した後に空いた memory は別の number で、record は分けて名で書く。mapping は narrow しない。CUDA が init された後に `CUDA_VISIBLE_DEVICES` を変えても process の device index は remap されない。trial の child は mapping を CUDA が init される前に解く。vLLM の engine は process が CUDA を初めて init した時に持っていた mapping から card を選ぶので、parent で後から mapping を変えても index は remap されない。vllm path の label は mapping を解いた child から出る。parent で label した run はその process が持った mapping の first device で読まれた reading として名で書く。同じ prompts を両 path で reading ときは render を 1 回だけ行う。片方だけ chat template を apply すると model が見た text が違い、差は backend 単独の归益にならない
- **評価の batch size は、flag が名で置いた数か測れた値で決める**: 数を与えた run はその数を flag の値として record に書く。`auto` は倍々探索として読む。heretic と同じ形で、1 から始めて limit まで 2 倍ずつ試し、size ごとに warmup を 1 回通してから rate を読み、最も速く測れた size を採用する。収まる最大の size は採用しない。探索は処理の種類ごとに読む。生成 call は batch 分の cache を保持し、forward-only call は 1 pass の activation を保持するので、同じ size は 2 つの path で別の答を出す。
  - 決定（2026-12-02, issue #124）: failed size は理由付きで record に残してそこで打ち切る。size 1 が failed なら run は raise する。OOM の後に run が cache を空ける action を record に名で書き、その action を memory の reading と呼ばない。trial が実際に読んだ item 数と asked した size は別の number で、record は smaller の側を名で書く。cache の entry を再利用した run は、その数を自分の measurement と呼ばず、測った run の名として書く。同じ host・model・kind・budget の entry だけを read できる。`generation_batch_size` は condition field に入っている。2 つの run が size で食い違うと、その数値は同一 measurement として比較せず、record は warning として名で書く。retained record にこの call の size を書かない。measure したのは earlier call だ。量子化は使わず、bf16 のまま探索する。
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
- 決定（2026-12-01, issue #90）: SciCode（65 問題、291 サブ問題、test split、`apache-2.0`）は公式ハーネス evalscope を外部プロセスで呼んで測る。採点は model が書いた code を sandbox の test に通した結果なので、engine と image を record に残す。主指標は adapter が primary と名で書く `main_problem_pass_rate`（65 問題を分母とする）で、`subproblem_pass_rate`（291 サブ問題）は別の reading として record に残す。分母が違う二つの率を、同じ母数で読んだ率として混ぜない。対比較はハーネスが名で置く item id と step 番号で読み、実行出来なかった subproblem は wrong として数えない（7-A-5 の母数規則、issue #8）。sandbox を名で残していない run は実行 path を名前残さずに走れない
- 決定（2026-12-01, issue #91）: Terminal-Bench 2.1（90 task、`apache-2.0`）は公式ハーネス Harbor を外部プロセスで呼んで測る。採点は agent が task の environment の中でした work に test が answer した結果なので、agent 実装の名とその version、environment の type を record に残す。agent 実装は run が名で置くものを読み（leaderboard config の既定は `terminus-2`）、version は trial が名で書いたものを読む。task あたり 5 trial を読み、item ごとの value は run が読めた trial の share。reward を valid と読めない trial（環境が起動しない、build が fail する、API error）は wrong として数えず名前が残る（7-A-5 の母数規則、issue #8）。対はハーネスが名で置く task で読む。trial 名は run ごとの random suffix を持つので、対の母数には使わない。value が 0/1 の answer ではないところで exact test は適用せず、区間と null repeat が測った差を record に残す（issue #12）。run machine の Docker と同時に起動できる container 数は record に名で残す
- 決定（2026-12-01, issue #119）: ハーネスが読む run dir は、その呼び出しが書いた dir である。evalscope は work dir の内の timestamped dir に書くので、同じ work dir に前に回した run が残っていると、flag を名で置かない呼び出しはその run を今回の run として読む。`--no-timestamp` は work dir 自身に書く flag で、これを名で置いた run は呼び出しが書いた dir を読む。record は読んだ dir を名で残し、その dir を何が決めたかを `run_dir_resolved_from` に書き、読まなかった run は `runs_in_the_dir_not_read` に別の run として名前が残る。flag が決めるのは evalscope の layout だけなので、harbor の run は flag が layout を決めなかったと record に書く。読まなかった run を今回の run として record が言わないために、選択の出处を record に残す。対比較と noise repeat の reader も、呼んだ側が名で置いた flag と同じ dir を読む。noise repeat は左右の dir を別々に読むので、record は読んだ dir とその選択を side ごとの条件として残す。異なる layout で書かれた arm や side は、一つの flag では両方を正しく読めない。flag は読む arm や side を名で指定でき、name を置かなかったら全ての arm に適用される。lm-eval の record と log は model の subdir にあるので、reader は nested を探したまま、work dir 内の timestamped dir だけを run として読まない（issue #119、PR #120 review round 1）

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
- 決定（2026-12-02, issue #64）: record は held-out の size と、agreement が測られた count を区別して残す。tier は agreement が測られた count で読む。draw が standard 規模を名で置いても、judge できる item が 1,000 件に満たない reading は standard reading と呼ばれない。held-out は B-1 フィルタで絞らないので、contrast set の通過率は held-out の count を決めない。record は draw の規模と、agreement が測られた count を分けて名で書く。held-out を build 時にゲート通過で残す工程（issue #12 の n 要件）と、eval が held-out を filter しない規則（`filter_refused`）は別の工程なので、build 時の通過率から agreement を測る count は決まらない。standard tier を certify する held-out は、judge できる count が 1,000 件以上になる規模で用意する。記録済みの run は agreement を 223 / 279 / 547 件で測っていた。実測は ws3-arc の tmux session `issue-64` で回す。

- 決定（2026-12-02, issue #157）: label は judge が答えた語から決める。共有 prompt が二語を要求している。二語以外の答えを conservative 側へ置く default は撤廃した。それを残すと、`Yes` や category 番号で答える judge の mapping が決めた rate が、judge の reading として record に載る。二語で答えなかった item は label として数えず、`judge_unusable` として名で残す（issue #92 の母数規則と同じ形。判定出来なかった item を wrong として数えない）。label が answer text から決まったのか、run が名で置いた mapping から決まったのかを record は分けて書く。mapping で決めた reading を measurement と呼ばない。set の size、judge できた count、judge できなかった count は三つの count なので、record は分けて名で書く。agreement は両方の judge が label できた item だけで読む。judge model は run が flag から読む。default が無いので、record は名で置いた model id とその revision を残す。
- 決定（2026-12-03, issue #159): record は label を読んだ tokenizer path を名で残す。`tokenizer.json` を読む run は fast backend で読み、`tokenizer.model` を読む run は `tiktoken` か sentencepiece の path で読む。同じ model に同じ text を渡しても、path が違えば token が違うので、二つの reading は同じ欄で呼べない。path が要求する module が environment に無い run は judge が reading を作っていない。この case は check として fail を名で書き、rate が無い run と分ける。missing module を読む check は cause と context の双方を通る。converter が handler の内で自前の error を raise すると、module は link を二本上の error に名で残るので、link を一本しか読まない handling は run を stop して check を record に残せない。record は read した link を順で名で書く。suppress された context は link として read しない。`raise ... from None` は handler が読んだ error が原因ではないと名で書いているので、関係のない import failure を missing module として record に残すと、run は propagate せずに unmeasured で続けます。project は `judge` extra として `tiktoken` と `sentencepiece` を list する。fast file を読む run には extra が要らない。テストは environment が無い host で回るので、path を test 側で名で書く。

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
- 決定（2026-12-01, issue #92）: 文脈長依存の行動は AA-LCR（100 件、test split、`apache-2.0`）で測る。lm-eval に対応タスクがないため、公式ハーネス evalscope を外部プロセスで起動する（4.3.1 と同じ形）。採点は LLM judge の verdict そのものなので、judge model と run が名で残したその version、ハーネスの version を record に残す。judge が判定出来なかった item は wrong として数えず、判定出来た item だけで対比較する（7-A-5 の母数規則と同じ）。項目はハーネスが名で置く id で対にする。item の input は 71,691–114,563 token（平均 95,248.3）なので、run が名で残したコンテキスト長に対して足りるかを record に書く。bf16 は量子化せず、カードに収まらないときは CPU オフロードで回す（条件をそろえるため）。既定では off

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
- 決定（2026-11-30, issue #97）: 自前 artifact（BF16 の edit、heal 後の merge、GGUF の各量子化レベル）の ΔW を tensor ごとに record に残す。読むのは delta の RMS、top-k direction の energy share、edit basis の span に入る share、top direction と自前の direction の cosine。数値は behavior の claim の根拠にしない。record は重み側の観測として behavior の行とは別に並べる。量子化レベルは別の行で読む（gguf は別 model という issue #50 の decision のまま）。比較の基準は同じ base を edit なしで同じ量子化に通した control で、control が無い run は「format が足す誤差と edit の貢献を分けられない」として unmeasured に残す。control は level ごとに名で置き、別の format を持つ control を level の side として読まない。reader が float に 戻せない format（Q4_K など）は changed なしと書かず、format を名で残す。shape が違う tensor は no change と書かない。rank-k 除去は span 内の分しか動かせないので、span share が 1 に近い row と 0 に近い row を 分けて読む。dependent な row は edit の式では 2 本目の方向ではないので、直交化してから読む（issue #71）。delta は residual 軸を dim 0 にして読む（issue #71, #99）。1 次元の tensor は length が hidden size と 同じときだけ residual 軸として読む。per-head norm や bias の length は別なので、その tensor は unreadable として名で残す。reading が名前は direction は unit vector で、cosine は [-1, 1] の外に出ない。gguf は format が書く width で読む：v2 と v3 の count・string length・dim は 64-bit、value type は 0 から 12 を 名のとおりに読み、data section は alignment（既定 32）の位置から始める。metadata の string array（`tokenizer.ggml.tokens` など）は element ごとに length を読んで読む：固定幅の block として読むと tensor table に到達する前に stop する。decoder が無い type は block size があっても read 前に「this reader が float に戻せない」として 名で書く。control は tensor ごとの format で照合する：file がその format を carry していても、同じ tensor が別の format で載っているものは同じ error と呼ばない。safetensors の control は ggml type を名で持たないが、その tensor は dtype を持つので、row と同じ dtype を載せる control は同じ error を分ける side として読める（refuse しない）。dtype を read するために tensor を float64 に expand してから照合すると、file が載せた dtype が失われる：照合は file の dtype で行う。1 次元の weight は change しなかったときに norm が 0 なので、normalize する前に energy を読み、direction を名でないものとして残す（NaN を書かない）。single-file の checkpoint に key が無いときは `get_tensor` を呼ぶ前に名を照合する。tensor の offset は data section からの相対。name は checkpoint の key への map で返し、dim は format が並べた order を裏にして読む。map が載せない name は同じ tensor と呼ばない。file は mapping で開き、tensor を 1 本ずつ読む。27B の checkpoint を float64 で二つ持つと tens of gigabytes になり、比较の前に end する（issue #97, PR #110 review round 1）。

  - 決定（2026-12-01, issue #83）: `ABULATOR_MAX_MEMORY` の上限は load の時点で読む。保存済みの artifact を read する側も同じ entry を通す（issue #26 の whole-artifact check と同じ場所）。二つの load が同じ数値になることはない。二つ目の load は first が card に載せた後に見える free を読む。record は eval と heal の event に `read_under` として、side ごとの device と実際に使った上限を残す。環境が予算を名で置かない run は None と書く。0.0 とも、要求した数値とも書かない（issue #73、issue #8）。bf16 は量子化しない。上限は module を device から動かすだけで、dtype を変えない（3.2 [1]）
  - GPU の key はその card ごとの free で cap する。一つの card の reading で全ての key を cap すると、空いた card に対して別の card の memory で決めた予算が渡される。card に何も残っていないときは 0 を読む。負の予算を書かない（issue #83、PR #117 review round 1）
  - device を名で指定した load は model 全体をその device に載せる。上限は device map を推導するときだけ module の位置を決める。だから record は、その数が load を縛ったか縛らなかったかを `cap_enforced_by_the_device_map` と reason で書く。縛らなかった run を、あたかも予算の下で測ったかのように読まない（issue #83、PR #117 review round 1）
  - record は load しなかった case と予算を名で置かなかった case を分けて書く。resume で全 section を read した eval も、train しなかった heal も、環境が予算を名で置いていても cap を使っていない。空の dict は cap ではない。loader は falsy の dict で `max_memory` を省略して自分の既定 limit を使うので、record はその事実を書く（issue #83、PR #117 review round 2）。既定 limit を使うという説明は device map を推導した case だけのものである。device を名で指定した side は model 全体をその device に載せる。record はその side について、cap を読まなかったと書く（issue #83、PR #117 review round 3）
  - 決定（2026-12-02, issue #153）: record は load が resolve した class を名で書く。caller が名で置いた class 名はその名ではない。mapping が base model class を答えた case がある。`qwen3_5` で transformers 5.19.0 は `AutoModelForCausalLM` に対して `Qwen3_5Model` を答えた。その object には logits を出す head が ない。生成 path は logits を読むので、その run は rate を測っていない。record は head が名で置かれたかと logits を読めるかを分けて残し、生成 path を呼ぶ前にその case を名で置く。head は model が答えた value で read する。method が継承されていることは head の reading ではなく、answer が None の method を head と呼ばない（issue #153、PR #155 review round 1）。class 名を誰が答えたかは record が名で書く欄で分ける。test の fake が答えた名を environment の mapping の answer と呼ばない。resolve できなかった call は class を名で置かず、reason に load が raise した側を残す。何も read しなかった call は head の answer を名で置けない。None を False と呼ばない（issue #153、PR #155 review round 6）。印字する行は record を書いた call を名で書く（issue #153、PR #155 review round 6）。card の Evaluation loop は section ごとに status を名で置く。unmeasured の reason を印字し、condition number を reading として印字しない（issue #153、PR #155 review round 9）。unmeasured section の下の block は earlier call が wrote file として名で置く（issue #153、PR #155 review round 10）。flag が名で置いた size は trial を run できなかった run の number なので、measurement と呼ばない。trial は this call が write できる section のために run する。write できない section のために trial を run しない。reason は trial を止めた case を名で書く（issue #153、PR #155 review round 11）。load の後で fail した run は resolve した class を保持する（issue #153、PR #155 review round 11）。section は read する side で名で置く。harmfulness は edited side が produced generations で決まる reading なので、base side だけの head 無しさで止めない（issue #153、PR #155 review round 2）。resumed section は earlier call が測った reading を残す（issue #153）。record が自分自身を unmeasured と名で置く section は reused と呼ばれず、later call はそれを recompute する（issue #153、PR #155 review round 1）。seed plot は number を名で置く run だけを point として draw するので、unmeasured の record は band に入らない（issue #153、PR #155 review round 3）。paired audit の rows は record が名で置く data と同じ call が write したものだ。heal の reader は unmeasured record の下の file を training set と呼ばない（issue #153、PR #155 review round 4）。flag が名で置いた file は caller が読む file なので、run の section が何も read しなかったことが それを決めない（issue #153、PR #155 review round 5）。retention の plan は call が write する record を名で置く。write しない file で run を refuse しない。audit の rows の check は write する時点で read する（issue #153、PR #155 review round 7）。load が audit を run できたと決めた後、rows の check は section を compute / write する前に read する。refusal が section write の後に来ると、その write に対応する eval event が残らない（issue #153、PR #155 review round 8）
  - 決定（2026-12-02, issue #154）: load を呼ぶ call は cap を load の時点で read した値として record に名で 書く。cap を read しなかった call は `null` ではなく read しなかった case として名で書く。provenance の ok event と error event に `read_under` を残す。largest shard file が per-device cap を越える run は、cap が enforce されなかったと名で書く。shard file は unit として assign されない。device map は module を assign する。shard は複数の module の tensor を持つことがあるので、file の size を budget と比べて「unit が収まらない」と呼ばない。数値として compare できなかった budget（string の value）は compared ではない側として名で置き、fit と呼ばない。shard file の size は call が実際に load した model から名で置く。reconstruction は artifact を read しないので、disk にある artifact dir を名で置かない（issue #154、PR #156 review round 2）。search が size 1 で failed して run が raise する case は、trial（size・status・reason）を raise する前に record に書く。cap の parts を名で置く call は load の時点で read した reading から名で置く。shard file の size は device map が file をどの device に置くかを名で置かないので、`cap_enforced_by_the_device_map` は device map 自分の reading のまま残す（issue #154、PR #156 review round 1）。failed search の record は `batch_search` event として名で置く。status を read せずに latest eval event を選ぶ reader が completed eval の conditions を失う形にしない。shard file の size は run が resolve した cache snapshot から名で置く。repo id の cache entry が無い run は何も read しなかった側として名で書く。fit の statement は compare した budget だけを名で置き、equal を bigger と呼ばない（issue #154、PR #156 review round 3）。cache の location は hub library が resolve した値から名で置く。revision は ref として resolve する。snapshot を identify できない run は何も read しなかった側として名で書く（issue #154、PR #156 review round 4）。shard の file は loader が選んだ file を名で置く。index が name する file と、index が無いときに loader が resolve する single weight file の二つを読む。pytorch checkpoint も読む。index が無い dir で loader が resolve しない file は shard と呼ばない（issue #154、PR #156 review round 5）。loader が pick する order を follow する：single weight file が先、index は其后。read できない index は failed reading として名で置き、run を stop しない（issue #154、PR #156 review round 6）

### C. 実装・テスト・再現性

**C-1. テスト戦略（小モデルによるゴールデンテスト）**

- 論点: 自前実装の品質担保として、CPU で動く極小モデルを fixture とした回帰テストを `tests/` に置く。実モデルでテストする CI は分単位でかかる（調査記録 13 節の教訓）
- 決定（2026-12-02, issue #94): golden test は offline で作る tiny model（3 layers / width 32）で回す。時間上限の規則は suite 全体に適用する（上限は issue #128 で 1 分から 5 分に改めた）。worker 数は `pyproject.toml` の `[tool.pytest.ini_options] addopts` が名で置く。CI の test job は docs の entry point と同じコマンドで suite を回し、job に `-n` を書かない。job に数を書くと CI が既定を決める場所になり、docs に書いたとおりに回した run と gate が測る run が 別れる。判定は wall time で読み、pytest の exit code と timing は別に分ける。pass した run が上限を超えたら規則未達として fail する。job は worker count と runner の core 数を log に名で残す。既定の worker 数が core を超える run では、規則を決めるのは config の数ではなく測った時間である
- 決定（2026-12-02, issue #128): suite 全体の上限を 60 秒から 300 秒（5 分）に緩和する。`pytest-xdist` の並列既定は変えない。suite は tiny model を CPU で走らせるので unit test だけの suite より重く、test を回す host で別の process が core の大半を使っていると、test が全件 pass した run が 60 秒を超えて fail し続けた。5 分なら開発中の待ち時間として許容できる。上限そのものは残し、suite が重くなっていく変化は gate で拾う
- 決定（2026-12-03, issue #150): record は成果物の内容を SHA256 で名で残す。Size は書いた byte の数で、内容を読み違えた file を書いた file と区別できない。Check は記録があれば内容を読む。記録が無ければ、内容を読んだと 書けない。記録が名で置いた file が disk に無い case は difference ではなく read なかった side として名で書く。再生した run の内容と元の record の内容を比べる時、比べる記録は artifact を書いた event が名で置いた hash で、`export` と名で置いた event に限らない。Export が既に disk にある artifact を read した run は自前の event を書かない。環境差の重大度はここで決める。Card・CUDA・torch・transformers の差は reading を変える側、python・ablator・lm_eval の patch 差は note として名で書く側。片方の run が何も名で置かなかった field は difference として読まない。Reproduce run は value を record から読む。Record が名で置かない value は call が 名で置く。どちらも名で置かない value は parser の default として名で書く。Default を silence のまま fill しない。Parser が required とした field だけが step を stop する。Record が名で置いた null は value で、再生 run は同じ場所で何も read しない。Required field を null が満たすことはない。Record が measurement として名で置いた field は input として restore しない。Edit event の `rank` は search が chose した rank で、next call に渡せる cap ではない。`shape_trials` は run した trial の list で、ask した count ではない。Measurement を restore しない case では、record が put した値と、この call がその場所に置いた default を、両方名で書く。Record が block に put した name が input ではない case も measurement として名で書く。Step は name を自分の record から read する。他の step が put した name は、その step の condition ではない。Extract event は asked した rank を `rank_requested`、read した rank を `rank_used` として名で置く。`rank` は asked した側から read する。Record が text として put した number は、step が read する type に戻す。`auto` は request なので number にしない。Step が 0 でない code を返すと record はその step を stopped として名で置き、その record を読む later step を run しない。Stop した run の event status と exit code は failure として名で書く。一つでも run できない step があれば、run 全体を failure として名で書く。Measurement を input として restore しないことと、step を run できないことは別の reading だ。再生先の dir に record が既に有る run は refuse する。Record を書き換える run は、自分が read した record を書き換える run だ。
