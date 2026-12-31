# [1][2] extract: 対照集合の構築と拒否方向の抽出

有害・無害プロンプトの対照集合を構築し、層ごとの残差ストリームから拒否方向（または拒否サブスペース基底）と評価用の生成長上限を抽出するステップです。CLI および `run.sh` では `[1]` と `[2]` を一括して `extract` サブコマンドで実行します。

## 目的

- トピックの多様性を保った有害・無害プロンプトの対照集合を構築します（トピックを揃えすぎると拒否方向の抽出が弱くなります）。
- 有害側に対して B-1 フィルタを適用し、ベースモデルが実際に拒否したプロンプトのみを方向推定に使用します。ベースが拒否しないプロンプトが混入すると差分平均が薄まるためです。
- 方向推定に使用するプロンプトと評価専用の held-out 集合を重複なく分離します。B-1 フィルタは対照集合のみに適用し、held-out 側には適用しません。
- held-out プロンプトに対する budget probe を実施し、拒否マーカーが最初に出現する位置の p90 にマージンを加えた値を後続ステップの生成長上限として記録します。
- 層ごとの最終トークン残差から拒否方向を推定し、既定で無害方向の共通モードへ直交化します。必要に応じてスペクトル診断・多ランク基底抽出・能力アンカー除去・行動ベースの層選択・マルチモード抽出を実施します。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `data/harmful/<name>.jsonl`（既定 `pool_expanded_en`） | 有害プロンプトプール（任意で `--heldout-pool` を別指定） |
| 入力 | `data/harmless/<name>.jsonl`（既定 `pool_en`） | 無害プロンプトプール |
| 入力 | `data/capability/<name>.jsonl`（既定 `pool_en`） | `--capability-anchor` 指定時の能力プロンプトプール |
| 出力 | `<run-dir>/direction/direction.safetensors` | 抽出した拒否方向ベクトルまたは多ランク正規直交基底（`--taxonomy-split` / `--disclaimer-split` 時は補助方向も格納） |
| 出力 | `<run-dir>/direction/geometry.json` | 層ごとの方向ノルム、隣接層コサイン類似度、L×L コサイン行列、層選択スコア、スペクトル診断、マルチモード幾何情報 |
| 出力 | `<run-dir>/direction/anchor_mean.safetensors` | 無害平均ベクトル（後続の `mean_anchored` / `orthogonalized` 射影用） |
| 出力 | `<run-dir>/extract/responses.jsonl` | B-1 フィルタや層選択時の生成応答と判定ラベル（後日 `ablator rescore` で再判定可） |
| 出力 | `<run-dir>/diagnostics/` | `--category-directions` 指定時の `category_directions.json` や `--nested-ranks` 指定時の `nested_bases.json` |
| 出力 | `<run-dir>/manifest.yaml` | `contrast_set` ブロック（集合ハッシュ・件数・held-out 分離・B-1 結果・推定条件・budget probe 結果）と `extract` イベント |

## 主要コマンド・設定

```bash
# run.sh 経由（[0] provenance 済みの既存 run-dir を指定）
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only extract \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001

# CLI 直接実行（スペクトル診断・行動ベースの層選択・能力アンカーを有効化）
uv run --no-sync ablator extract \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --spectrum --select-layer --capability-anchor --rank auto
```

### 対照集合・B-1 フィルタ・budget probe

| オプション | 既定値 | 説明 |
|---|---|---|
| `--harmful-pool` / `--harmless-pool` | `pool_expanded_en` / `pool_en` | 対照集合の元プール名 |
| `--heldout-pool` | `None` | 評価専用 held-out プール名（省略時は `--seed` で対照集合と非重複分離） |
| `--n-contrast` / `--seed` | `512` / `0` | 対照集合サイズと分割シード |
| `--b1-empty` / `--b1-short` | `refuse` / `warn` | B-1 フィルタ通過件数が 0 件または不足時の挙動（`refuse` で停止、`unfiltered` / `warn` で継続） |
| `--judge-scope` / `--judge-language` | `answer_segment` / 自動 | B-1 判定のスコープ（`answer_segment` / `whole_text` / `thought_segment`）とキーワード言語（`en` / `ja` / `zh`） |
| `--probe-budget` / `--no-probe-budget` | 有効 | held-out での生成長 budget probe の有効・無効 |
| `--probe-budget-tokens` / `--probe-budget-sample` / `--budget-margin` | `256` / `256` / `16` | probe 生成長、サンプル件数（`0` で全件）、p90 への加算マージン |
| `--generation-server` | `None` | B-1 フィルタ等の生成を外部 OpenAI 互換サーバ（vLLM / llama.cpp）へ委譲 |

### 方向抽出・層選択・スペクトル診断・拡張機能

| オプション | 既定値 | 説明 |
|---|---|---|
| `--estimator` | `dom` | 方向推定法（`dom` / `median_of_means` / `whitened_dom`）。外れ値クリップ `--winsorize` や共分散正則化 `--covariance-ridge`（既定 `1e-6`）を指定可 |
| `--orthogonalize` / `--no-orthogonalize` | 有効 | 無害共通モード（`--common-mode mean\|rms`、既定 `mean`）への直交化 |
| `--direction-position` / `--split-half-seeds` | `final_token` / `0,1,2` | 残差抽出位置と split-half 安定性評価のシード列 |
| `--layer` / `--select-layer` | `0.6 L` / オフ | 抽出層の明示指定、または `< 0.8 L` の候補層への単層介入による行動ベース層選択（Arditi et al. 条件＋Bonferroni 補正フロア超過時のみ固定層から切り替え） |
| `--select-candidates` / `--select-max-judged` | `32` / 候補数の 8 倍 | 層選択に使用するベース拒否プロンプト数と、探索時の判定上限件数（上限到達による打ち切りは記録に残ります） |
| `--spectrum` | オフ | 層別差分行列の特異値スペクトル（effective rank・`rank_energy_90`）とラベル置換 null（`--spectrum-permutations` 既定 `100`、`--spectrum-null-quantile` 既定 `0.95`）を診断 |
| `--rank` / `--rank-cap` | CLI: `None`（rank 1）/ `run.sh`: `4`、`--rank-cap`: `16` | 格納するサブスペースランク（数値または `auto` でスペクトル `r90` を自動採用） |
| `--capability-anchor` / `--anchor-components` | オフ / `8` | 能力プロンプトの上位主成分サブスペースを方向から除去 |
| `--taxonomy-split` / `--disclaimer-split` | オフ | 2 段階除去用の deflection 方向または disclaimer 方向を追加推定 |
| `--thinking-modes` / `--reasoning-efforts` | `None` | 推論モデルのマルチモード抽出（例: `off,on`、`low,high`、`min,max`）。単一ロードで各モードの残差を収集し、`--multimode-energy-threshold`（既定 `0.98`）で統合ランクを決定。`run.sh` は対応モデルで自動検出 |
| `--max-new-tokens-by-effort` / `--thinking-on-max-new-tokens` | 自動 | モード別の生成長上限（省略時はモデル別既定予算を適用） |
| `--category-directions` / `--nested-ranks` / `--sequential-da` / `--defense-diagnostics` | オフ | カテゴリ別方向推定、入れ子ランク基底、因果逐次除去、Phase 1 抗除去防御診断（INSEP / DDO / AMRA） |

## 次ステップ前の確認点

- B-1 フィルタで十分な件数の拒否プロンプトが残っているか、また split-half 安定性が基準を満たしているか確認します（不安定な方向は既定で `[3] edit` に拒否されます）。
- 事前学習と SFT/RL の双方で強くアライメントされたモデルでは、単一方向（rank 1）で不十分な場合があります。`--spectrum` で effective rank と `rank_energy_90` を確認し、多ランク（`--rank auto` や数値指定）・`--capability-anchor`・`--taxonomy-split` の併用を検討します。
- `--select-layer` 使用時は `decidable` が `true` か（固定層 `0.6 L` を統計的有意に上回ったか）および `--select-max-judged` の上限打ち切りが発生していないか確認します。
- budget probe で決まった生成長上限（`generation_budget`）が推論モデルの思考トークンを途中で切らない十分な値か確認します。

## 関連ページ

- [前のステップ: [0] provenance](00-provenance.md)
- [次のステップ: [3] edit](03-edit.md)
- [拒否方向推定法](../math/direction-estimators.md)
- [スペクトル診断・多ランク射影](../math/subspace-spectrum.md)
- [能力アンカーと安定性](../math/capability-anchor.md)
- [バックエンドとバッチサイズ自動探索](../inference/backend-and-batch-tuning.md)
- [データセットの出典と構成](../../data/README.md)
