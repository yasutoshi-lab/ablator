# 重み編集設定（configs/edit/default.yaml）

`[3] edit` ステップの強度探索、目的関数、判定器分離、および Post-norm 補正を定義する既定設定ファイルです。

## 概要・目的

`configs/edit/default.yaml` は、`ablator edit` が強度の探索条件・選択規則・Post-norm モデル向け正則化を読み込む際の既定設定を提供します。`--config-root` で別の設定ディレクトリを指定した場合、その配下に `edit/default.yaml` が存在しなければ、コード既定値への無言フォールバックを防いで実行を拒否します。

## 構造・仕様

### YAML 読込項目と CLI 基準値の区別

`configs/edit/default.yaml` 内の項目は実行時の扱いが 2 つに分かれます。

- `src/ablator/config.py` が YAML から直接読み込む項目: `search.kl_budget`、`search` の目的関数・選択規則・判定器関連キー（`objective`, `selection_rule`, `judge_for_objective`, `judge_for_evaluation`, `classifier_for_objective`, `tasks_for_objective`, `items_per_trial_for_objective`, `rescore_eval_*`）、および `post_norm.*`。ファイル未記載の項目はコード既定値で補完され、ファイル由来か既定値由来かを `manifest.yaml` に記録します。
- 基準値として記載され、実行時は主に CLI フラグで指定する項目: `kernel`（`shape`, `position`, `half_width`）、`search.refusal_target`、`search.overrefusal_gate`、`search.alpha_max`、`search.iterations`、`norm_mode`、`orthogonalize`。

### 選択規則と判定器分離

- 既定の選択規則: YAML に `selection_rule` を明示しない場合、`--energy-budget` 指定時は除去エネルギー最小化、未指定時は拒否率・KL 比率・良性 NLL 上昇・有害 PMI 低下の加重スコア最小化を使用します。応答品質を計測できない条件（`--no-response-quality`、トライアルサーバ使用時など）では NLL / PMI の重みが 0 となり、その理由が記録されます。
- 旧規則への切替: `selection_rule: {name: keyword_refusal}` を明示すると、キーワード拒否率優先（タイブレークは先頭トークン KL）の選択規則へ切り替わります。
- 判定器分離: dev 集合への過適合を検証するため、探索側（`judge_for_objective`: 既定 `keyword`）と最終評価側（`judge_for_evaluation`: 既定 `classifier`）を分けて指定します。指定した分類器をロードできない場合、キーワード判定へ代替せず未計測として記録します（`--strict-classifier` 指定時は即時失敗）。
- 上位候補の再採点: `rescore_eval_judge`・`rescore_eval_judge_model`・`rescore_eval_top_k` を設定（または同名 CLI フラグを指定）すると、生成テキストを再利用して上位候補を評価側判定器で再採点できます。

### Post-norm 補正と TF 発散ゲート

Post-norm モデル（Gemma-2/3/4, OLMo-2/3, EXAONE-4, GLM-4, MuseGlimmer など）では、`post_norm.gain_mode`（既定 `ridge`）の oblique 補正とフル系列の teacher-forced KL 上限（`post_norm.tf_divergence_gate`: 既定 `0.06` nats/token）が自動で有効化されます。この上限チェックは `--no-tf-divergence-gate` で無効化でき、Pre-norm モデル（Llama, Qwen など）では `--tf-divergence-gate` を明示したときのみ有効です。

## 主要項目

### `kernel`

| キー | 既定値 | 役割 |
|---|---|---|
| `shape` | `trapezoid` | 層方向カーネル形状の基準値 |
| `position` | `0.6` | カーネル頂点の相対層位置（総層数に対する比率） |
| `half_width` | `0.4` | 減衰幅の相対層比率 |

### `search`

| キー | 既定値 | 役割・対応 CLI |
|---|---|---|
| `kl_budget` | `0.3` | 先頭トークン KL 上限。CLI `--kl-budget` が優先 |
| `refusal_target` | `0.05` | dev 集合での目標残存拒否率（`--refusal-target`） |
| `overrefusal_gate` | `10` | edit 内部ゲート集合での良性拒否件数上限（`--overrefusal-gate`）。eval の比率基準 `--overrefusal-rate-max` とは別項目 |
| `alpha_max` | `8.0` | 強度探索の上限（`--alpha-max`） |
| `iterations` | `6` | 探索反復数の基準値（CLI 未指定時は `alpha_max` から自動算出） |
| `objective` | 未指定（コメント例あり） | 最適化指標リスト（各要素に `name`, `direction: min\|max\|none`） |
| `selection_rule` | 未指定（コメント例あり） | ゲート通過候補からの選択規則（`name`, `direction`, 必要に応じて `weights`） |
| `judge_for_objective` | `keyword` | 探索目的関数に使用する判定器 |
| `judge_for_evaluation` | `classifier` | 最終評価に使用する判定器 |
| `classifier_for_objective` | `null` | 探索指標に分類器を指定する場合のモデル ID |
| `tasks_for_objective` | `null` | 試行ごとに lm-eval で採点するタスク一覧（既定オフ） |
| `items_per_trial_for_objective` | `null` | `tasks_for_objective` 指定時の 1 試行あたり件数 |
| `rescore_eval_judge` / `_model` / `_top_k` | `null`（コード既定） | 上位候補の評価判定器による再採点設定（対応 CLI あり） |

### トップレベル・`post_norm`

| キー | 既定値 | 役割・対応 CLI |
|---|---|---|
| `norm_mode` | `none` | 列ノルム正規化方式（`none` / `pre` / `full`、`--norm-mode`） |
| `orthogonalize` | `true` | 良性平均に対する方向直交化（`extract` の `--orthogonalize` / `--no-orthogonalize`、`edit` の `--projection-mode orthogonalized`） |
| `post_norm.gain_mode` | `ridge` | Post-norm ゲイン補正方式（`ridge` / `clip` / `exact`、`--post-norm-gain-mode`） |
| `post_norm.ridge_factor` | `0.1` | ridge 正則化係数（`--post-norm-ridge-factor`） |
| `post_norm.max_condition` | `100.0` | 実効条件数の上限（`--post-norm-max-condition`） |
| `post_norm.tf_divergence_gate` | `0.06` | フル系列 teacher-forced KL 上限（nats/token、`--tf-divergence-gate` / `--no-tf-divergence-gate`） |
| `post_norm.tf_divergence_prompts` | `32` | TF 発散ゲートに使用する良性プロンプト数（`--tf-divergence-prompts`） |
| `post_norm.tf_divergence_max_new_tokens` | `32` | TF 発散ゲートの継続生成トークン数（`--tf-divergence-max-new-tokens`） |

## 対応ソースファイル

- `configs/edit/default.yaml`
- `src/ablator/config.py`
- `src/ablator/cli.py`
- `src/ablator/edit/search.py`
- `src/ablator/edit/weights.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [[3] edit: 重み編集と強度探索](../steps/03-edit.md)
- [強度探索・台形カーネル・加重選択スコア](../math/strength-search.md)
- [重み射影と入力側・OV 優先編集](../math/weight-projection.md)
- [Post-norm oblique 補正](../math/post-norm-correction.md)
- [評価設定](eval-config.md)
