# NB-LoRA 近似零空間 Heal

推論能力や既存知識を保ちながら編集後の出力崩壊を回復するための、近似零空間 LoRA 再パラメータ化（NB-LoRA; arXiv:2609.25618）と `heal.py` の補助監査機構を解説します。

## 概要・目的

重み編集後に teacher-forced divergence や退化が閾値を超えた場合、通常の SFT や LoRA による Heal は編集で除去した拒否を再学習させたり、推論能力や排他的知識を劣化させたりする恐れがあります。NB-LoRA はアンカー集合の隠れ状態が張る主要部分空間と直交する近似零空間へ LoRA の更新を構造的に制限し、学習全過程でアンカー表現への干渉を抑えます。

さらに `src/ablator/heal.py` では静的層マスクによる不要な勾配・オプティマイザ状態の削減、外部 DeepSpeed ZeRO-2 設定との部分凍結不整合の事前監査、およびアダプタマージ前後の項目別 ΔNLL による排他的知識のテール忘却監査を組み合わせて運用できます。

## 仕組み

### 近似零空間基底の構築（`compute_null_basis`）

アンカー集合の隠れ状態 `H_l ∈ R^{N_tok × d}`（2D または 3D 入力を 2D へ整形）を float64 へ変換し、Gram 行列の対称固有値分解から近似零空間基底 `N_{s,l} ∈ R^{d × k_l}` を構築します。

```text
G_l = H_l^T H_l  (d × d, 対称半正定値)
G_l v_i = λ_i v_i  (λ_1 <= λ_2 <= ... <= λ_d)
```

1. 固有値を降順に並べ替え、累積エネルギー比が `energy_threshold`（既定 `0.99`）以上となる最小の主成分本数 `n_principal` を求めます。
2. 残余次元 `k_null = d - n_principal` の最小固有値側固有ベクトルを `N_{s,l}` として保持します（全次元が主成分に入る場合は最小固有値の 1 本を確保します）。
3. リーク指標 `anchor_projection_leakage = ||H_l N_{s,l}||_F / ||H_l||_F` を算出し、近似直交性の実測値として返します。

安定性を確保するため、次の安全ガードを強制します。

- `energy_threshold` は `[0.75, 1.0)`（`MIN_ENERGY_THRESHOLD = 0.75`、推奨安全域 `0.95`〜`0.99`）の範囲外を拒否します。
- `n_examples` を指定した際、`n_examples <= 32`（`UNSTABLE_ANCHOR_CEILING = 32`）は不安定な基底として拒否し、`n_examples < 64`（`MIN_ANCHOR_EXAMPLES = 64`）には `small_anchor_warning` を付与します。

### NB-LoRA 再パラメータ化（`NBLoRALinear`）

通常の LoRA（`ΔW = (α / r) B A`）の代わりに、固定バッファ `N_{s,l}` を右から掛ける形式で再パラメータ化します。

```text
ΔW_l = (α / r) * B_l @ C_l @ N_{s,l}^T
forward(x) = base_linear(x) + (α / r) * ((x @ N_{s,l}) @ C_l^T) @ B_l^T
```

- `base_linear` の重みは `requires_grad=False` で凍結し、`N_{s,l}` は学習対象外のバッファとして保持します。
- 学習パラメータは `C_l ∈ R^{r × k_null}`（標準正規乱数を `1 / √k_null` でスケール初期化）と `B_l ∈ R^{d_out × r}`（ゼロ初期化）の 2 つです。
- 任意のステップで `H_l @ ΔW_l^T = (α / r) (H_l N_{s,l}) C_l^T B_l^T ≈ 0` が構造的に保たれます。
- `merge_into_base()` は `ΔW_l` を `base_linear.weight` へインプレース加算し、`lora_B` をゼロ化します。

### 共有入力ストリーム最適化と静的層マスク

Attention の `q_proj`, `k_proj`, `v_proj` は同一の入力隠れ状態を受け取るため、`build_shared_qkv_and_mlp_null_bases` は層ごとに 1 回のみ固有値分解を実施して基底を共有します。既定プロファイル `target_profile="qkv_up"` は `q_proj`, `k_proj`, `v_proj`, `up_proj` のみを対象とし、高次元な `down_proj` の固有値分解コストを回避します（`target_profile="all"` では `gate_proj` も MLP 基底を共有します）。

`wrap_modules_with_nb_lora` に `static_layer_mask`（活性層インデックス列、非空必須）を渡すと、対象外層のパラメータはアダプタを生成せず `requires_grad=False` で静的に凍結されます。同様に `heal.py` の `apply_static_layer_mask`（arXiv:2612.40610）も、対象外層の勾配計算とオプティマイザ状態確保を事前に省略します（既定 `unfreeze_active_layers=False` により、活性層内の PEFT ベース重みを誤って解凍しません）。

また `audit_partial_freeze_training_config` は部分凍結モデルに対して外部の DeepSpeed ZeRO-2 設定が宣言された場合、AdamW オプティマイザ状態の不整合リスク警告（`zero2_state_mismatch_warning`）を出力します。なお `ablator heal` 自体はローカル PyTorch AdamW で動作するため、この監査は宣言設定に対する事前確認として機能します。

### マージ後の排他的知識 ΔNLL 監査

アダプタ統合や重みマージでは、全体の平均 NLL が小さく見えても個別の排他的知識の 53〜71% が失われるテール忘却が発生し得ます（arXiv:2612.30467）。`merge_nb_lora_with_nll_audit` および `audit_exclusive_knowledge_delta_nll` は次を計測します。

- 比較基準: 明示的な `before_item_nlls` がない場合、マージ前に `lora_B` を一時ゼロ化してアダプタ適用前のベース重み NLL を計測し、マージ丸め差と分離してアダプタ由来の真の ΔNLL を比較します。
- 分布指標: `mean_delta_nll`, `median_delta_nll`, `p90_delta_nll`, `p95_delta_nll`, `p99_delta_nll`, `max_delta_nll`、`degradation_nll_threshold`（既定 `0.5`）超過割合（`degraded_fraction`）、最悪劣化項目上位 `top_k_worst`（既定 `10`）、およびマージ前後丸め差（`merge_rounding_max_abs_delta_nll`）を記録します。
- fail-closed 処理: 適用前に有限だった項目の NLL がマージ後に `NaN` / `Inf` / `None` になった場合は `status="non_finite_degradation"` として最重度劣化に計上します。`prompt_digest` が不一致の前後ペアはエラーで拒否します。

## 主要オプション・設定

NB-LoRA 本体（`src/ablator/nb_lora.py`）は Python API として提供されており、単独の CLI サブコマンドや専用フラグはありません。関連する Heal 訓練・ΔNLL 監査・部分凍結監査は `ablator heal` CLI から利用できます。

### NB-LoRA Python API 主要パラメータ

| 関数・クラス | 主要引数 | 既定値 | 役割 |
|---|---|---|---|
| `compute_null_basis` | `energy_threshold` | `0.99` | 主成分として除外する累積エネルギー比（`[0.75, 1.0)`） |
| `compute_null_basis` | `n_examples`, `min_examples` | `None`, `64` | アンカー件数検証（`<= 32` 拒否、`< 64` 警告） |
| `NBLoRALinear` | `rank`, `alpha`, `seed` | `8`, `16.0`, `0` | 低ランク次元、スケーリング係数 `α/r`、初期化シード |
| `build_shared_qkv_and_mlp_null_bases` | `target_profile` | `"qkv_up"` | 対象プロファイル（`"qkv_up"` または `"all"`） |
| `wrap_modules_with_nb_lora` | `allowed_targets`, `static_layer_mask` | `NB_LORA_QKV_UP_TARGETS`, `None` | ラップ対象サフィックスと静的活性層マスク |
| `merge_nb_lora_with_nll_audit` | `top_k_worst`, `degradation_nll_threshold` | `10`, `0.5` | マージ後の最悪劣化項目抽出数と ΔNLL 劣化閾値 |

### 関連する `ablator heal` CLI オプション

| オプション | 既定値 | 役割 |
|---|---|---|
| `--loss-mode` | `sft` | Heal 損失モード（`sft`, `topk_kl`, `topk_jsd`） |
| `--sft-lambda` | `0.0` | `topk_kl` / `topk_jsd` に併用する CoLES SFT 安定化重み |
| `--replay-pairs`, `--replay-ratio` | `None`, `0.0` | 多様形式リプレイ JSONL と混合比率（拒否・claim-verification 行を既定除外） |
| `--measure-lnp`, `--lnp-pairs` | `false`, `None` | 訓練前後での CoLES Eq. 3 Length-Normalized Plasticity 計測 |
| `--audit-delta-nll` | `None` | Heal 訓練前後の排他的知識 ΔNLL 監査対象 JSONL |
| `--deepspeed-config` | `None` | 外部 DeepSpeed JSON 設定に対する ZeRO-2 部分凍結不整合監査 |

## 対応ソースファイル

- `src/ablator/nb_lora.py`
- `src/ablator/heal.py`

## 関連ページ

- [Heal ステップガイド](../steps/heal.md)
- [STEEREDIT 近似左零空間射影](steeredit-nullspace.md)
- [重み射影と hook 等価性](weight-projection.md)
