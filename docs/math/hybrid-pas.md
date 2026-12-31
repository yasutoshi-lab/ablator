# Hybrid linear-attention PAS/ISP 保護と Ra-SFT 回路プロファイル

GDN や SSM を含む Hybrid linear-attention モデルでの外れ値スパイク保護（PAS/ISP; Su et al., 2026, arXiv:2608.12149）と、Ra-SFT 推論モデル向け後半 MLP 拒否回路の候補層プロファイル（Nguyen et al., 2026, arXiv:2609.03887）を解説します。

## 概要・目的

3:1 GDN（Qwen3.5 など）のような Hybrid linear-attention モデルでは、通常フル注意層 `f_i` の直前層 `f_i - 1` において、先頭シンク位置 `pos=0` と固定の外れ値座標 `j*` に巨大活性（Pre-Attention Spikes; PAS）が集中します。これを無視して通常の差分平均や一様な強度で重み編集すると、長距離検索能力（NIAH-3 等）が劣化しやすくなります。

また、Ra-SFT で訓練された推論モデルでは拒否回路が標準的な中層（約 `0.6L`）から後半層の非線形 MLP へ分散するため、通常の層探索帯では十分な除去対象を捉えられない場合があります。`src/ablator/hybrid_pas.py` はこれら 2 つのアーキテクチャ特性に対応するオプトイン保護・診断・層候補プロファイルを提供します。

## 仕組み

### PAS 関連層の識別（`identify_pas_layers`）

モデルの `layer_types` 列を小文字・アンダースコア正規化して走査し、各層を次の 4 群に分類します。

- `linear_attention_layers`: `linear_attention`, `gdn`, `gated_delta`, `gla`, `mamba`, `ssm`, `recurrent` を含む層。
- `full_attention_layers`（`f_i`）: 上記に該当せず `full_attention`, `full_attn`, `softmax_attention`, `standard_attention`, `attention` を含む層。
- `pre_attention_spike_layers`: フル注意層の直前層 `f_i - 1`（`f_i >= 1` の昇順一意集合）。
- `mid_late_fa_layers`: `f_i >= int(0.4 * n_layers)` を満たす中〜後半のフル注意層（長距離検索への影響が大きい帯域）。

### 外れ値座標 `j*` とシンク位置 `pos=0` の診断（`detect_pas_outlier_coordinates`）

活性テンソル `(N, T, d)`（または `(T, d)`）の各座標について、全サンプル・全位置にわたる最大絶対値と中央値の比を算出します。

```text
spike_ratio_j = max(|x_{:,:,j}|) / max(median(|x_{:,:,j}|), 1e-6)
```

上位 `top_k_coords`（既定 `4`）座標のうち `spike_ratio_j >= spike_ratio_threshold`（既定 `10.0`）を満たす座標を `flagged_outlier_coords` として検出し、先頭トークン `pos=0` での最大値シェア `pos0_peak_ratio` を報告します。

> [!IMPORTANT]
> PAS 外れ値比や ISR 整列度は診断専用の指標であり、下流の検索性能と 1 対 1 には対応しません。検索品質への影響は、必ず `niah_canary_check` などの直接検証で確認してください（返り値の `diagnostic_only_note` にも同旨を記録します）。

### PAS 保護付き方向抽出とモジュール別強度上限

1. 保護付き差分平均（`extract_direction_with_pas_guard`）: 有害・無害の 3D 活性 `(N, T, d)` に対し、`exclude_pos0=True`（既定、`T > 1` 時）で `pos=0` のシンク位置を除外してトークン平均を算出します。差分平均ベクトル `diff` から指定された外れ値座標 `outlier_coords` の成分を `0.0` にゼロ化したうえで単位正規化します。
2. モジュール別強度上限（`pas_strength_caps`）: モジュール名から層番号（`layers.<l>.`, `blocks.<l>.`, `h.<l>.`）を抽出し、役割ごとに編集強度の上限を割り当てます。
   - `pre_attention_spike_layers`（`f_i - 1`）の `down_proj`: 既定上限 `0.5`（`pre_fa_down_proj_cap`）
   - `mid_late_fa_layers` の `o_proj` / `out_proj`: 既定上限 `0.7`（`late_fa_o_proj_cap`）
   - その他のモジュール: 既定上限 `1.0`（`default_cap`）
3. 軽量 NIAH カナリア検証（`niah_canary_check`）: 編集後の応答列に `needle`（前後空白除去・小文字正規化）が含まれる割合 `pass_rate` を算出し、`pass_rate_floor`（既定 `0.90`）以上で合格（`passed=True`）と判定します。

### Ra-SFT 後半 MLP 拒否回路プロファイル（`rasft_candidate_layer_profile`）

標準モデルと Ra-SFT 推論モデルで推奨される候補層帯と対象サブモジュールを切り替えます。

| プロファイル | 候補層帯 | 対象サブモジュール | 回路種別 |
|---|---|---|---|
| `default` | `int(0.45 * L)` 〜 `int(0.75 * L)` | `o_proj`, `down_proj` | `mid_layer_linear` |
| `rasft_late_mlp` | `int(0.65 * L)` 〜 `L - 1` | `mlp`, `down_proj`, `gate_proj`, `up_proj` | `late_mlp_nonlinear` |

Ra-SFT モデルでは後半 1/3 の層帯まで `--select-layer` の候補を広げ、MLP 経路を含めて評価・診断します。

## 主要オプション・設定

`src/ablator/hybrid_pas.py` の機能はすべてオプトインの Python API として提供されています。

| 関数 | 主要引数 | 既定値 | 概要 |
|---|---|---|---|
| `identify_pas_layers` | `layer_types` | 必須 | フル注意・線形注意・`f_i - 1`・中後半 FA 層を分類 |
| `detect_pas_outlier_coordinates` | `pos0_index`, `top_k_coords`, `spike_ratio_threshold` | `0`, `4`, `10.0` | 固定外れ値座標 `j*` と `pos=0` 集中度を診断 |
| `extract_direction_with_pas_guard` | `exclude_pos0`, `outlier_coords` | `True`, `None` | シンク位置除外・外れ値座標マスク付き DoM 抽出 |
| `pas_strength_caps` | `pre_fa_down_proj_cap`, `late_fa_o_proj_cap`, `default_cap` | `0.5`, `0.7`, `1.0` | 層種別・モジュール別の編集強度上限マップを生成 |
| `niah_canary_check` | `pass_rate_floor` | `0.90` | 編集後の長距離検索カナリア合格判定 |
| `rasft_candidate_layer_profile` | `n_layers`, `profile` | 必須, `"rasft_late_mlp"` | 標準または Ra-SFT 後半 MLP 向けの候補層帯を返却 |

## 対応ソースファイル

- `src/ablator/hybrid_pas.py`

## 関連ページ

- [拒否方向推定手法](direction-estimators.md)
- [KL 予算付き強度探索](strength-search.md)
- [対応モデル・アーキテクチャ一覧](../inference/model-support.md)
