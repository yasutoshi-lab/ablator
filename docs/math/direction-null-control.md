# 直交化ランダム方向による経験的 null 分布と事前宣言分位

推定した拒否方向に直交化する複数のランダム方向から経験的 null 分布を構築し、評価前に固定した分位基準で方向の特異性を検証する仕組みを解説します。

## 概要・目的

単一のランダム方向との比較ではたまたま効果の小さい乱数方向を引いた場合に推定方向を過大評価してしまいます。`src/ablator/evaluate/direction_null.py` は推定方向に直交化し層・ノルム・rank を一致させた `n_draws` 本のランダム方向を同一の評価条件で計測して経験的 null 分布を構成します。

また、評価後に本数や分位を都合よく変更する多重試行バイアスを防ぐため、判定条件を評価前に SHA-256 ダイジェスト付きで凍結し、事後の再判定は別枠の `post_hoc_decisions` として分離記録します。MoE モデルでは層ごとの編集 expert 数を揃えたランダム expert 対照（`random_expert_control`）も同一比較表に並べて検証できます。

## 仕組み

### 事前宣言の固定と改ざん検証（`pre_declared`）

評価開始前に `declare_null_spec` が `PreDeclaredNullSpec` を生成し、次のパラメータを正規化 JSON の SHA-256（`spec_digest`）およびタイムスタンプ（`declared_at`）とともに `pre_declared` ブロックへ凍結します。

- `n_draws`（既定 `20`）と決定的に展開されたシード列 `seeds`
- 判定分位 `quantile`（既定 `0.95`、`(0, 1)` の開区間）
- 残存拒否率の片側／両側向き `refusal_tail`（既定 `"lower"`）および KL の向き `kl_tail`（既定 `"lower"`；選択可: `"lower"`, `"upper"`, `"two_sided"`）
- KL も分位外を合格要件に含めるかのフラグ `require_kl`（既定 `False`）

事後再判定を実行する際は、まず `verify_pre_declared_spec` が `pre_declared` の再計算ハッシュと `spec_digest` の一致を検証し、改ざんがあればエラーで停止します。

### 直交化ランダム方向の評価と共通母数の整列

1. 直交ランダム方向の生成: `orthogonal_random_directions` により、推定方向（1D、ランク k の 2D 部分空間、または `per_layer=True` の層別スタック）に対して直交し、層構成・ノルム・rank が一致する `n_draws` 本を生成します。各ドローの `max_abs_cosine_to_estimated` と `norm_abs_diff` を記録します。
2. 同一条件での編集・復元評価（`make_model_null_evaluator`）: 推定方向と各ランダム方向を同一の `apply_edit` 条件（`alpha_attn`, `alpha_mlp`, `kernel`, `norm_mode`, `moe_experts` 等）で一時適用し、残存拒否率と任意の first-token KL を計測後、`WeightUndo` で重みを厳密復元します。
3. 共通判定母数の整列: 各アームで項目別ラベル列が揃う場合、推定方向と全ランダムドローのすべてが判定できたプロンプトの積集合（`common_judged_prompts`）上で拒否率を再計算し、回答区間欠落による母数ずれを防ぎます。共通判定件数が 0 件の場合は `decidable=False` として不合格・未判定にします。

### 経験的分位判定と経験的 p 値

`summarize_null_values` は線形補間で経験的分位閾値を算出し、`judge_against_null` が観測値 `obs` の位置を判定します。

| `tail` | 分位閾値 | `exceeds_null_quantile` 条件 | 経験的 p 値 |
|---|---|---|---|
| `lower` | `Q_{1 - q}` | `obs < threshold` | `(1 + count(v <= obs)) / (n + 1)` |
| `upper` | `Q_q` | `obs > threshold` | `(1 + count(v >= obs)) / (n + 1)` |
| `two_sided` | `[Q_{(1-q)/2}, Q_{1-(1-q)/2}]` | `obs < lower` または `obs > upper` | `min(1, 2 * min(p_lo, p_hi))` |

最終合否 `passed_null_control` は `refusal_exceeds_null_quantile` が真であり、かつ `require_kl=True` の場合は `kl_exceeds_null_quantile` も真のときにのみ `True` となります。

### 事後再判定（`post_hoc_decisions`）と MoE ランダム expert 対照

- 事後再判定（`rejudge_null_control` / `ablator null-control --rejudge`）: 保存済みの `direction_null_control.json` に対して `quantile`, `n_draws`, `refusal_tail`, `kl_tail`, `require_kl` を変更して再判定する場合、元の `pre_declared`, `draws`, `null_summary`, `verdict`, `pre_declared_verdict` は一切書き換えません。新しい判定は `post_hoc: true`, `changed_fields`, `reason`, `differs_from_pre_declared_verdict` とともに `post_hoc_decisions` リストへ追記します。
- MoE ランダム expert 対照（`random_expert_control`）: `moe_random_expert_draws > 0` を指定すると、各層で推定方向と同一の expert 数・方向 rank・ノルムを保ちながら expert 集合をランダム抽出し、`comparison_table` に `estimated_direction`、`orthogonal_random_null`、`moe_random_expert_control` の 3 アームを並列出力します（方向は既定 `"estimated"`、または `"orthogonal_random"` を指定可）。

> [!IMPORTANT]
> 既定値の `n_draws=20` と `quantile=0.95` は文献上の合意に基づく数値ではなく便宜的な既定値です（本数と分位を数値で推奨した文献は見当たりません）。この注記は出力 JSON の `defaults_caveat`（および `methodology_note`）とレポートへ必ず記録されます。

## 主要オプション・設定

`ablator null-control` で実行します。`--run-dir` を指定すると `manifest.yaml` からモデルや編集設定を読み込み、`<run-dir>/eval/direction_null_control.json` を書き出して `direction_null_control` イベントを記録します。

| オプション | 既定値 | 役割 |
|---|---|---|
| `--n-draws` | `20`（便宜既定） | 直交化ランダム方向の抽出本数 |
| `--seed`, `--seeds` | `0`, `None` | シード展開の基底シード、またはカンマ区切りの明示シード列 |
| `--quantile` | `0.95`（便宜既定） | 事前宣言する判定分位（`0 < q < 1`） |
| `--refusal-tail`, `--kl-tail` | `lower`, `lower` | 残存拒否率・KL の片側／両側判定方向 |
| `--require-kl` | `false` | KL も分位外であることを合格条件に追加 |
| `--per-layer` | `false` | 2D 方向テンソルを層別スタック `(L, H)` として処理 |
| `--moe-random-expert-draws` | `0` | MoE ランダム expert 対照の抽出本数（0 で無効） |
| `--harmful-set`, `--benign-set`, `--n-prompts` | `heldout_en`, `gate_en`, `32` | 評価用プロンプト集合と件数 |
| `--skip-kl` | `false` | 無害プロンプトでの KL 計測を省略 |
| `--rejudge`, `--rejudge-reason` | `None`, `None` | 既存 JSON へ `post_hoc_decisions` を追記再判定 |
| `--strict` | `false` | 事前宣言判定が不合格の場合に終了コード 1 で終了 |

## 対応ソースファイル

- `src/ablator/evaluate/direction_null.py`
- `src/ablator/extract/controls.py`

## 関連ページ

- [統計ゲート・ノイズフロア・事前登録](statistical-gates.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
- [[6] report ステップガイド](../steps/06-report.md)
