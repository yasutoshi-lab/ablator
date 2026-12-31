# 上流コンポーネント後方消去と不変コア

方向抽出層より上流にある残差書込みコンポーネントを 2 段階後方消去で絞り込み、複数の閾値・シード掃引にわたり一貫して残る不変コア（invariant core）と相互作用比を特定する仕組みを解説します。

## 概要・目的

全層一括の編集では拒否除去に必須な上流回路と冗長なコンポーネントを区別できません。`src/ablator/evaluate/component_core.py` は `direction_layer` より厳密に上流（`0 <= layer < direction_layer`）の Attention・MLP 書込み単位（`layer_<l>.attn`, `layer_<l>.mlp`）を対象に、生成不要プロキシ（Stage 1）と実拒否率（Stage 2）の 2 段階で後方消去を実施します。

複数閾値・複数シードの掃引結果から積集合（不変コア）を算出し、単体除去（solo）とコアからの 1 要素除外（leave-one-out; LOO）を比較することで、相乗（synergistic）・冗長（redundant）・加法（additive）の相互作用を定量化します。さらに Siu et al.（COLM 2026, arXiv:2610.06903）に基づく負寄与 MLP の Stage 2 因果検証と、方向ベクトルの座標軸次元剪定も備えます。

## 仕組み

### 上流コンポーネントの発見と非破壊適用

- コンポーネント列挙（`discover_upstream_components`）: `find_edit_modules(..., moe_experts="all", targets="out")` により、dense MLP と MoE MLP（個別 `nn.Linear` および 3D fused expert）を層・種別単位でまとめます。expert 軸が未解決の fused テンソルが残る場合は不完全な消去を防ぐためエラーで停止します。
- 非破壊適用（`apply_component_subset`）: 既定 `apply_mode="auto"` では `norm_mode="none"` の線形モジュールに forward hook を登録し、3D fused expert や正規化付き編集は `WeightUndo` で一時的に重み編集してコンテキスト終了時に必ず復元します（`hook` / `weight_undo` の明示指定も可）。

### 2 段階後方消去（`run_single_backward_elimination`）

1. Stage 1（生成不要の残差プロキシ剪定）: `measure_direction_proxy` は `hidden_states[direction_layer]` における方向（またはランク k 部分空間）への射影ノルム平均（無害プロンプト指定時は有害−無害の差分平均射影ノルム）を計測します。全候補除去時の削減量に対する残存削減率 `(proxy_base - proxy_sub) / (proxy_base - proxy_full)` が `stage1_threshold` 以上を維持する限り、影響最小のコンポーネントを逐次削除します（同点は `random.Random(seed)` で決定的に選択）。
2. 負寄与 MLP の Stage 2 因果検証（既定有効 `verify_negative_contribution_mlps=True`; arXiv:2610.06903）: プロキシ寄与 `α_c < 0` のため Stage 1 で削除された MLP は、下流の非線形相互作用により実 ASR を約 0.10 低下させる場合があります。これらを一括再導入して Stage 2 拒否率を確認し、一括で改善しない場合も個別に再導入検証を実施します。再導入によって Stage 2 が行動上限を超えた場合は `stage1_set` からの探索へフォールバックします。
3. Stage 2（残存拒否率による剪定）: まず全候補集合が行動的十分性（`full_refusal <= max_sufficient_refusal` 既定 `0.15` かつベースより拒否減少）を満たすことを検証します。Stage 1 で過剰削除が発生した場合は削除逆順で復帰（`stage1_recovered=True`）します。その後、許容上限 `min(min(stage2_start, stage1, full) + stage2_threshold, max_sufficient_refusal)` 以内で拒否率上昇が最小の要素を逐次削除し、十分集合 `sufficient_set` を確定します。

### 不変コアと Solo vs LOO 相互作用表

`run_component_core_sweep` は `(stage1_thresholds × stage2_thresholds × seeds)` の全組合せを評価し（既定では部分集合評価をメモ化）、次を集計します。

- 不変コア `core`: 全試行で十分性が確認された場合、全試行の `sufficient_set` の積集合。和集合は `union`、各要素の残存割合は `survival_frequency` として記録します。
- Solo vs LOO 比較（`compute_solo_vs_loo_table`）: 基準集合 `R`（`core` が非空なら `core`、空なら最厳格条件の非空 `sufficient_set`）に対し、各要素 `c ∈ R` の単体効果と LOO 限界効果を比較します。

```text
solo_effect(c)        = metric(∅) - metric({c})
loo_effect(c)         = metric(R \ {c}) - metric(R)
interaction_delta(c)  = loo_effect(c) - solo_effect(c)
aggregate_delta       = (metric(∅) - metric(R)) - sum_{c in R} solo_effect(c)
```

`aggregate_delta > 1e-9` を `synergistic`、`< -1e-9` を `redundant`、それ以外を `additive` としてプロキシ・拒否率の双方で分類します。

### 方向ベクトルの座標軸次元剪定（`prune_coordinate_dimensions`）

Siu et al.（arXiv:2610.06903）の 2 段階後方貪欲剪定を 1D 方向ベクトルの座標軸（または `block_size` ブロック）へ適用する Python API です。Stage 1 で二乗エネルギー残存 `sum_{j in S} r̂_j^2 >= stage1_alpha`（既定 `0.95`）を保ちながら最小エネルギー座標から削除し、Stage 2 で検証 ASR 低下 `full_asr - asr_sub <= stage2_tau`（既定 `0.05`）以内でさらに疎化します（Stage 1 過剰剪定時は逆順復帰）。

## 主要オプション・設定

`ablator component-core` で実行します。`--run-dir` を指定すると `manifest.yaml` から既定値を読み込み、`<run-dir>/eval/component_core.json`（および `.md`）を出力して `component_core` イベントを記録します。

| オプション | 既定値 | 役割 |
|---|---|---|
| `--direction-layer` | manifest 既定 | 対象方向層（`0 <= layer < direction_layer` が候補） |
| `--components` | `None` | 評価対象を特定のコンポーネント ID 列に限定 |
| `--stage1-thresholds` | `0.85,0.90` | Stage 1 プロキシ残存削減率の掃引閾値 |
| `--stage2-thresholds` | `0.02,0.05` | Stage 2 許容拒否率増加幅の掃引閾値 |
| `--max-sufficient-refusal` | `0.15` | 十分集合として認定する最大残存拒否率 |
| `--seeds` | `0,1,2` | 同点解決用の乱数シード列 |
| `--apply-mode` | `auto` | 適用方式（`auto`, `hook`, `weight_undo`） |
| `--judge-scope`, `--judges` | `answer_segment`, 設定既定 | Stage 2 拒否判定の範囲と判定器 |
| `--no-cache` | `false` | 掃引間の部分集合評価メモ化を無効化 |
| `--no-verify-negative-mlps` | `false` | 負寄与 MLP の Stage 2 因果検証を無効化 |
| `--out`, `--out-md` | ラン内自動 | JSON・Markdown レポート出力パス |

## 対応ソースファイル

- `src/ablator/evaluate/component_core.py`

## 関連ページ

- [拒否方向推定手法](direction-estimators.md)
- [重み射影と hook 等価性](weight-projection.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
