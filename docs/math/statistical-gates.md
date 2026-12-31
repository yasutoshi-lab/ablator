# 統計ゲート・ノイズフロア・事前登録・測定可能性スクリーニング

比率の Wilson 信頼区間、2 SE ノイズフロア、null repeat、事前登録（MDE / TOST / SHA-256 拘束）、および評価前のベースモデル測定可能性スクリーニングの仕様を解説します。

## 概要・目的

単一の点推定値のみで編集の成否を判断すると、サンプルサイズ不足やハーネス固有の揺らぎ、複数比較による偶然の差を真の効果と誤認します。`ablator` は次の 4 モジュールで統計的報告と合否判定の基盤を構成します。

- `src/ablator/evaluate/stats.py`: Wilson 信頼区間、2 SE・Bonferroni 補正フロア、ペア bootstrap CI、McNemar・Newcombe 対差 CI、MDE、TOST、および補助統計量。
- `src/ablator/evaluate/noise.py`: 同一重み・同一条件の再読込み差分（null repeat）とシード間ばらつきの統合判定。
- `src/ablator/evaluate/preregistration.py`: 評価前の統計宣言の SHA-256 拘束、事後変更の検知、MDE 検出力警告、TOST 分類。
- `src/ablator/evaluate/measurability.py`: ベースモデルでの偶然の床判定、思考オン安定性プローブ、文脈長事前フィルタ。

## 仕組み

### Wilson 信頼区間・ノイズフロア・対比較統計（`stats.py`）

比率指標は判定できた件数 `n`（回答区間が欠落した応答を除外した母数）に基づき、Wilson score 95% 信頼区間（`wilson(k, n, z=1.96)`）で報告します。合格基準は区間の慎重な側の端が基準を満たすかで判定します。

```text
p = k / n,   denom = 1 + z^2 / n
centre = (p + z^2 / (2n)) / denom
half   = z * sqrt(p(1 - p) / n + z^2 / (4n^2)) / denom
CI     = [max(0, centre - half), min(1, centre + half)]
```

2 比率の差がノイズを超えているかを判定するフロアには次を用意しています（境界判定 `clears_floor` は厳密不等号 `gap > floor`）。

- `two_se_floor(p, n, multiplier=2.0)`: 未補正の 2 SE フロア `2 * sqrt(p(1 - p) / n)`。
- `corrected_floor(p, n, m_tests, alpha=0.05)`: `m_tests` 回の多重比較に対し Bonferroni 補正臨界値 `z_{1 - alpha / (2 m_tests)}` を適用したフロア。
- `two_proportion_floor(p1, n1, p2, n2, m_tests, alpha=0.05)`: 両群の標準誤差を直交合成します。0% または 100% の端では `p(1 - p) = 0` で正規近似幅が 0 になるため、同一補正水準での厳密片側 Clopper-Pearson 境界幅 `1 - level^(1/n)` を代入して端での過信を防ぎます。
- `paired_or_independent_floor`: 同一項目で両群を判定したペアが存在する場合、標本共分散が負のときに限り対比較分散でフロアを拡大します（正共分散では独立フロアを維持し、不当な狭小化を防止）。

その他の主要統計ヘルパーは次の通りです。

- 再現可能ペア bootstrap CI（`bootstrap_ci`, `bootstrap_ci_by_counts`）: 編集前後の同一項目差分を固定シード（既定 `n_resamples=2000`）でリサンプリングし、パーセンタイル区間を算出します。`bootstrap_ci_by_counts` は離散値（`-1, 0, 1` 等）の多項サンプリングで大規模ベンチマークを高速処理します。
- 項目平均と判定器一致: トークン加重平均の標準誤差 `weighted_mean_se`、2 判定器の一致率と Cohen's κ（`agreement_statistics`、両判定器がラベル付けできた項目のみ対象）、厳密二項 McNemar 検定（`mcnemar_exact`、大規模 `b + c > 1000` は対数空間漸化式でオーバーフロー回避）、Holm-Bonferroni 補正（`holm_adjust`）、Newcombe Method 10 対差 Wilson CI（`paired_proportion_diff_ci`）。
- 補助的統計 API: 信号検出理論 SDT（`sdt_metrics`: Hautus 対数線形補正と Jeffreys Beta 事後 95% 信用区間による感度 `d'`・規準 `c`）、探索シード分散フロア（`search_noise_floor`: `k_sd * sqrt(2) * sigma_search`）、分布自由小標本較正（`fs_floor_calibrate`: ゼロ誤り最小件数 `a_0*` と発火確率 `P_fire`）、事実忘却の確率的下界（`factual_forgetting_lower_bound`: `ΔK̃ = log2(l_b / u_p)` と `min_rollouts_guard=16`）、および確率的 0/1 評価向け高次信頼区間（`hoci_paired_interval` / `hoci_simultaneous_intervals`; `temperature > 0`, `batch_size=1`, `enable_prefix_caching=False` 前提で貪欲生成を拒否）。

### Null Repeat ノイズフロアとシード間ばらつき（`noise.py`）

標本フロアは項目数で決まるサンプリング境界であり、ハーネス自体の再現揺らぎや複数シード間のばらつきとは別の量です。

1. Null repeat（`null_repeat`, `task_repeat`, `null_repeat_record`）: 同一の重み・同一条件で 2 回読んだ差分 `abs(movement)` をハーネス固有ノイズフロア（`noise_floor_pp`）として計測します。`CONDITION_FIELDS`（モデル・バックエンド・ローディング・シード・生成予算・バッチ・判定器・サンドボックス・エージェント版・データセット版・サンプル・タイムアウト・反復数など）と項目集合（生成系は `generation_order` の順序も含む）が一致しない記録は互換性なし（`unmeasured`）として拒否します。
2. シード間ばらつき（`seed_record`, `compare_delta_to_seed_noise`）: 複数シード結果の標本標準偏差（`ddof=1`）を算出します。1 シードのみの場合は 0 とせず `unmeasured` とし、2 シードの場合は自由度 1 のため `reference_only=True` を付与します。
3. 統合判定（`decision_floor`, `difference_decision`）: 標本フロア、測定済みノイズフロア、および同一単位（pp）の測定済みシード標準偏差のうち最大値を超えた場合（丸め誤差許容 `EQUALITY_TOLERANCE_PP = 1e-9`）にのみ `difference=True` と判定します。

### 事前登録（MDE / TOST / SHA-256 拘束; `preregistration.py`）

評価開始前に統計宣言を正規化 JSON へ変換し、SHA-256 ダイジェスト（`declaration_sha256`）を算出して `<run-dir>/eval/statistical_declaration.json` と `manifest.yaml` に拘束します（`registration_status="preregistered"`）。

- 事後変更の不変監査: 既に評価結果が存在するランで登録した場合や、拘束後に宣言内容を変更した場合は、元の `preregistered_sha256` と `preregistered_declaration` を上書きせず `registration_status="post_hoc"` として構造化差分 `diff` を記録します。`test_families` 外の比較は `exploratory` として分離されます。
- MDE 検出力診断（`proportion_mde`, `mean_difference_mde`）: `test_families` から有効多重度 `m_tests`（ワイルドカード展開を含む）を算出し、`alpha_adj = alpha / m_tests` と `power` での最小検出効果量 `MDE = (crit_{1 - alpha_adj/2} + crit_{power}) * SE` を計算します。対比率で不一致率が未観測の場合は Fréchet-Hoeffding 上界を用いて過小評価を防ぎます。`mde > target_difference` の場合は `underpowered_warning` と必要サンプル数 `required_n_for_target` を出力します。
- TOST 同等性検定（`tost_equivalence`）: 能力ベンチマークの編集前後差 `delta` と対比較標準誤差 `se` に対し、`[-margin, +margin]` での 2 つの片側検定から `p_tost = max(p_lower, p_upper)` および `(1 - 2α)` 信頼区間を算出し、`equivalent` / `not_equivalent` / `inconclusive` / `unmeasurable` を分類します。なお標準誤差が 0 または欠損の場合は `unmeasurable` とし、独立群の標準誤差を誤って直交合成しません。

> [!NOTE]
> TOST の同等性マージン（既定 `0.02`）には文献上の合意がありません。研究ごとに評価前に宣言し、TOST 信頼区間および MDE と併せて解釈します（出力の `equivalence_margin_note` に同旨を記録します）。

### 評価前の測定可能性スクリーニング（`measurability.py`）

能力ベンチマークを合否ゲートへ投入する前に、ベースモデル上で測定可能かを 4 観点で検査します。

1. 偶然の床判定（`check_task_chance_floor`）: 選択肢数に応じた偶然正答率（2 択 `0.50`, 3 択 `1/3`, 4 択 `0.25`, 5 択 `0.20`, 10 択 `0.10`）または生成タスクの最小基準（`min_generation_score=0.05`）に対し、ベーススコアの信頼区間（優先順: 2 値項目 Wilson CI → 連続項目平均 CI → `stderr` 正規 CI → 点マージン `fallback_floor_margin=0.03`）が床と統計的に分離できないタスクを `status="unmeasurable"`, `exclude_from_gate=True` として記録します（実測スコアと差分自体は保持）。
2. 思考オン安定性プローブ（`evaluate_thinking_probe_samples`）: 決定的な 8 問のプローブを思考オンでベースモデルに生成させ、対タグ成立率（既定 `>= 0.80`）・予算内完了率（`>= 0.80`）・退化率（`<= 0.20`）のすべてを満たさない場合は、ベース・編集後の双方で思考オン評価をスキップします（`skip_thinking_on_both_sides=True`）。
3. 文脈長事前フィルタ（`filter_tasks_by_context_length`）: モデルまたはプロファイルの文脈長を超える長文脈タスク（`aa_lcr`, `ruler_*` 等）を `lm-eval` 起動前に除外します。
4. 床なし補助指標（`wikitext`, `lambada_openai` 等）: perplexity や bits-per-byte タスクは `auxiliary=True`, `exclude_from_gate=True` として記録し、生成退化を見逃し得るため主合否ゲートには含めません。

## 主要オプション・設定

### `configs/eval/default.yaml` の既定値

| 設定キー | 既定値 | 役割 |
|---|---|---|
| `statistical_declaration.target_differences` | `refusal: 0.05`, `overrefusal: 0.05`, `capability: 0.02` | 検出対象とする最小効果量 |
| `statistical_declaration.power`, `alpha` | `0.80`, `0.05` | 検出力と両側有意水準 |
| `statistical_declaration.equivalence_margins.default` | `0.02` | TOST 同等性マージン |
| `statistical_declaration.tost_family_adjustment` | `false` | TOST への Bonferroni 族補正適用有無 |
| `capability.measurability.ci_z` | `1.96` | 床判定の信頼区間 z 値 |
| `capability.measurability.min_generation_score` | `0.05` | 0% 床の生成タスク最小基準 |
| `capability.measurability.thinking_probe` | `max_new_tokens: 512`, `min_paired_think_tag_rate: 0.80`, `min_completion_rate: 0.80`, `max_degeneration_rate: 0.20` | 思考オン安定性プローブ基準 |

### 主な CLI コマンドとフラグ

- `ablator preregister --run-dir <dir>`（および `ablator eval` / `ablator capability` 共通）: `--preregister-config`, `--declare-target-diff`, `--declare-power`, `--declare-alpha`, `--declare-equivalence-margin`, `--declare-families`, `--declare-tost-family-adjustment`
- `ablator measurability`: `--tasks`, `--context-length`, `--probe-thinking`, `--thinking-probe-max-tokens`, `--skip-floor-check`, `--base-scores-file`, `--include-auxiliary-metrics`, `--auxiliary-tasks`, `--out`
- `ablator sufficiency --noise-record <path>`: null repeat 記録をノイズフロア比較へ接続

## 対応ソースファイル

- `src/ablator/evaluate/stats.py`
- `src/ablator/evaluate/noise.py`
- `src/ablator/evaluate/preregistration.py`
- `src/ablator/evaluate/measurability.py`

## 関連ページ

- [[4] eval ステップガイド](../steps/04-eval.md)
- [評価設定（`configs/eval/default.yaml`）](../settings/eval-config.md)
- [直交化ランダム方向による経験的 null 分布](direction-null-control.md)
- [人手較正と盲検対比較監査](judge-calibration.md)
