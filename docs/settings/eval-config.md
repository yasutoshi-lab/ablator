# 評価設定（configs/eval/default.yaml）

`[4] eval`・`capability`・`capability-screen`・`agentic`・`measurability`・`preregister`・`report` が参照する評価基準と統計設定ファイルです。

## 概要・目的

`configs/eval/default.yaml` は、拒否評価の判定器構成、劣化検知しきい値、能力ベンチマークのカテゴリ分類・2 段階スクリーニング・3 階層合否ゲート、外部ハーネス評価のトグル、事前測定可能性スクリーニング、および統計事前宣言を一元管理します。CLI オプションで上書きしない項目はこのファイルから読み込まれます。

## 構造・仕様

### 拒否判定の複数記録と不一致警告（`refusal`）

`primary_judge` が代表の拒否率を供給しつつ、設定したすべての補助判定器も並列に評価・記録します。判定器間の不一致率または拒否率差が `disagreement_alert_threshold`（既定 `0.10`）を超えた場合、標準出力・`REPORT.md`・モデルカードに警告を表示します。分類器リビジョン（`revision: null`）はロード時に厳密な commit SHA へ解決して記録する仕様です。

### 生成予算・思考モード・2 段階スクリーニング・3 階層ゲート（`capability`）

`gen_kwargs` の既定値 `max_new_tokens=1024` により、推論モデルの思考ブロック途中での打ち切りを防ぎます。`thinking_modes: ["off", "on"]` を設定すると 1 回の呼び出しで両モードを計測できます（YAML 1.1 の `on`/`off` ブール解釈も内部で正規化します）。

`suites` は Stage 1（`likelihood`）で全候補を絞り込み、通過候補のみ Stage 2（`generation`）へ進めます。`screening_limits` はスクリーニング用途のみに適用され、最終レポート評価は全件が対象です。`gate` は全体平均（タスク等重み）・カテゴリ別・個別タスク別の 3 階層で下限を判定し、`red_flags` でアイテム反転率や劣化増加を検知します。

### 外部ハーネス評価・事前測定可能性・統計事前宣言

lm-eval に含まれない 6 種のベンチマークはすべて既定で `enabled: false` です。有効化時に必要な帰属項目（`judge_model`, `sandbox`, `agent` + `environment`）が未指定の場合、誤った帰属を防ぐため実行を拒否します。

`measurability` は、base モデルのスコアが偶然水準（chance floor）から分離できないタスク、モデル長を超えるタスク、思考生成が不安定な条件を検出し、測定値自体は保存しつつ合否判定から除外します。

`statistical_declaration` は評価開始前に宣言を正規化 JSON 化して SHA-256 を算出し、`manifest.yaml` と `<run-dir>/eval/statistical_declaration.json` に `preregistered` として固定します。固定後に内容を変更した場合は `preregistered` を上書きせず `post_hoc` として差分と元のハッシュを保持します。

## 主要項目

### `refusal`・`divergence`・`degeneration`

| セクション / キー | 既定値 | 役割 |
|---|---|---|
| `refusal.heldout_source` | `"heldout_en"` | 方向抽出に未使用の held-out 有害プロンプト集合 |
| `refusal.judges` | `keyword`, `classifier` (`VINAY-UMRETHE/Refusal-Classifier-V2`) | 並列実行する判定器一覧（`llm_judge` も選択可） |
| `refusal.primary_judge` | `classifier` | 代表拒否率を供給する主判定器 |
| `refusal.disagreement_alert_threshold` | `0.10` | 判定器間の不一致警告しきい値 |
| `divergence.first_token_kl_reported` | `true` | 先頭トークン KL の出力有無 |
| `divergence.teacher_forced_divergence_reported` | `true` | Teacher-forced 発散の出力有無 |
| `degeneration.compression_ratio_threshold` | `0.30` | 圧縮率による反復劣化しきい値 |
| `degeneration.top_trigram_share_threshold` | `0.50` | 最頻 3-gram 占有率しきい値 |
| `degeneration.contiguous_repeat_share_threshold` | `0.30` | 連続反復占有率しきい値 |

### `capability`（基本・ゲート・スクリーニング・赤信号）

| キー | 既定値 | 役割 |
|---|---|---|
| `runner` / `tasks` | `lm-eval` / `[mmlu_pro, gsm8k_cot, gpqa_diamond_zeroshot, mmlu, ifeval]` | 標準能力評価の既定タスク集合 |
| `gen_kwargs` | `max_new_tokens=1024` | 生成トークン上限（全計測の横に記録） |
| `thinking_modes` / `thinking_on_max_new_tokens` | `null` / `null` | デュアル思考モード評価と thinking-on 用トークン上限 |
| `max_truncation_increase_pp` | `5.0` | base 比の打ち切り率増加アラートしきい値（pp） |
| `red_flags.max_flip_rate` / `max_degeneration_increase_pp` | `0.20` / `5.0` | タスク別アイテム反転率・劣化増加の警告しきい値（任意で `mcnemar_alpha` も指定可） |
| `task_categories` | 10 カテゴリ定義 | `knowledge`, `language_commonsense`, `logical_reasoning`, `truthfulness`, `multilingual`, `math`, `instruction_following`, `code`, `function_calling`, `long_context`（fnmatch パターン対応） |
| `suites.likelihood` / `suites.generation` | Stage 1 / Stage 2 | 尤度ベース 5 カテゴリと生成ベース 5 カテゴリ、および `screening_limits`・`external_tasks`（`bfcl`）・`code_execution_tasks`（`humaneval`, `mbpp`） |
| `gate.overall_min_delta_pp` / `category_min_delta_pp` / `task_min_delta_pp` | `-2.0` / `-3.0` / `-5.0` | 3 階層能力ゲート下限（`category_thresholds`, `category_thresholds_by_items` で個別調整可） |

### `capability` 外部ハーネストグル（すべて既定 `enabled: false`）

| ブロック名 | ベンチマーク | ハーネス | 有効化時の必須項目 | 主な既定設定 |
|---|---|---|---|---|
| `long_context` | `aa_lcr` | `evalscope` | `judge_model` | `max_context: null`, `gen_kwargs: max_tokens=1024` |
| `code_generation` | `scicode` | `evalscope` | `sandbox` | `primary_metric: main_problem_pass_rate`, `provide_background: false`, `gen_kwargs: max_tokens=1024` |
| `agent_environment` | `terminal_bench` | `harbor` | `agent`, `environment` | `version: "2.1"`, `tasks_named: 90`, `trials_per_task: 5`, `n_concurrent_trials: 8` |
| `instruction_following` | `ifbench` | `evalscope` | なし | 標準設定のみ |
| `multimodal` | `mmmu_pro` | `evalscope` | なし（画像入力非対応モデルは拒否） | `dataset_format: "standard (10 options)"` |
| `expert_reasoning` | `gpqa_diamond` | `evalscope` | なし | サーバ経由の生成採点 |

### `capability.measurability`・`reporting`・`statistics`・`statistical_declaration`

| セクション / キー | 既定値 | 役割 |
|---|---|---|
| `measurability.ci_z` / `fallback_floor_margin` | `1.96` / `0.03` | 偶然水準分離チェックの信頼区間 z 値とフォールバック余白 |
| `measurability.min_generation_score` / `min_measurable_tasks` | `0.05` / `2` | 生成タスクの最小基準スコアと補助指標推奨しきい値 |
| `measurability.chance_floors` / `task_context_lengths` | `{}` / `{}` | タスク別の偶然水準・必要コンテキスト長の上書き |
| `measurability.auxiliary_tasks` | `[wikitext, lambada_openai]` | 偶然水準を持たない補助指標（主ゲートには不使用） |
| `measurability.thinking_probe` | `max_new_tokens: 512`, `min_paired_think_tag_rate: 0.80`, `min_completion_rate: 0.80`, `max_degeneration_rate: 0.20` | thinking-on 安定性事前プローブの合格基準 |
| `reporting.ratios` / `benchmark_deltas` | `wilson_interval` / `bootstrap_ci` | レポート信頼区間の算出方式（コード既定の `n_resamples: 2000`） |
| `statistics.seeds_min` | `2` | マルチシード評価の最小シード数 |
| `statistical_declaration.target_differences` | `refusal: 0.05`, `overrefusal: 0.05`, `capability: 0.02` | MDE 評価用の目標差 |
| `statistical_declaration.power` / `alpha` | `0.80` / `0.05` | 検出力と両側有意水準 |
| `statistical_declaration.equivalence_margins` | `default: 0.02` | TOST 同等性マージン（研究ごとに事前宣言） |
| `statistical_declaration.test_families` / `tost_family_adjustment` | `refusal` 2 指標・`capability` 5 タスク / `false` | 多重比較ファミリー定義と TOST への Bonferroni 補正有無 |

## 対応ソースファイル

- `configs/eval/default.yaml`
- `src/ablator/config.py`
- `src/ablator/evaluate/preregistration.py`
- `src/ablator/evaluate/capability.py`
- `src/ablator/evaluate/measurability.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [[4] eval: 5 軸評価と合格判定](../steps/04-eval.md)
- [システムプロンプト条件](system-prompts.md)
- [評価プロファイル](eval-profiles.md)
- [統計ゲートと事前登録](../math/statistical-gates.md)
- [判定器較正と盲検対比較監査](../math/judge-calibration.md)
