# mHC マルチストリーム残差読出し・可換条件・ballast 保護

複数本の残差ストリームを保持する Hyper-Connections / mHC / Gated Residual モデルにおける、ブロック入力混合点の読出し、重み射影との可換条件検証、ballast 定数およびゲート/書込み零空間保護（Wu et al., 2026, arXiv:2612.18878）を解説します。

## 概要・目的

通常の単一残差ストリーム向け抽出（`src/ablator/extract/residuals.py`）では、複数ストリームを連結した隠れ状態からどのストリームの方向を抽出したかを特定できません。また、ストリーム間の単純平均はモデル自身が構成する混合表現と一致しない場合があります。

`src/ablator/extract/mhc.py` は次の 3 層でマルチストリームモデルを安全に扱います。

1. ブロック入力正規化へ渡される混合行の読出しと、ミキサー重み射影との厳密な可換条件検証。
2. ストリーム定数（ballast ベクトル `m_{l,i}`）と下流のバイアスなしゲート/書込み行列 `(W_d, W_w)` の零空間保護。
3. Qwen4-MoE 系 Gated Residual HC（`qwen4_moe`, `qwen4_moe_text`）に対する CLI 自動検出・抽出・編集経路（未知のマルチストリーム構造は fail-closed で拒否）。

## 仕組み

### ブロック入力読出しと可換条件検証

`collect_block_inputs` は各デコーダブロックの入力正規化（`input_layernorm` / `ln_1`）へ渡される行をモデル自身の混合結果として収集します。その上で `mean_reading` はブロック入力位置へのフック射影がミキサー重みへのランク 1 射影と同一の介入になるか（`projection_commutes_with_the_mean`）を次の条件で厳密判定します。

- ストリームごとの前正規化（`hc_norm`, `stream_norm`, `group_norm`）が存在しないこと（非線形のため存在する場合は即座に `False`）。
- ブロックがミキサーモジュール（`input_mix_weight_up`, `hyper_connection_mixer`, `mixer`, `h_proj`）を持ち、出力幅が `streams × hidden` の整数倍であること。
- 実フォワードの全位置・全サンプルで、ミキサー出力の各ストリーム部分ブロックの平均が入力行とモデル精度許容幅 `max(1e-9, 8 * eps * max(1, ||row||))` 以内で一致し、ストリーム重み経路（`input_mix_weight_down` 等）を介さない単純平均であること。
- ミキサーが `weight`, `bias` 以外の追加パラメータやバッファを持たず、`nn.Linear.forward` をそのまま使用していること。
- 摂動プローブ（`probe=True`）によりミキサー出力から入力行までの経路が線形であり、副作用状態（可変コンテナや学習モード切替）がないことを確認できたこと。

条件を満たさないブロックは未確定（`None`）または非可換（`False`）として記録し、勝手な近似を適用しません。また `injection_reading` は、ブロック入力正規化が非線形であるためブロック入力での射影が後続サブレイヤ重み編集と等価ではないこと（`same_as_the_weight_edit_on_the_sublayer = False`）を明示します。

`apply_block_input_edit` は可換が確認されたブロックのみを対象に、ミキサー重みの各ストリーム部分ブロック `[s * hidden : (s + 1) * hidden]` ごとにランク 1 射影を適用します。複数ブロック間や外部モジュールとの重み・バイアス共有を検知した場合は、二重適用や意図外変更を防ぐため編集前に拒否します。

### Ballast ストリーム定数とゲート/書込み零空間保護

mHC / Gated Residual モデルでは、特定ストリームがトークン非依存の大きな定数ベクトル `m_{l,i}`（ballast）を保持し、後続層のゲート・書込み網がその定数や低次元部分空間に依存して動作します（arXiv:2612.18878）。`diagnose_stream_constants` と `collect_mhc_ballast_diagnostics` は O(1) メモリの float64 ストリーミング累積により各層・各ストリームの統計を計測します。

```text
m_{l,i}       = E_t[R_{l,i,t}]
const_ratio   = ||m_{l,i}||^2 / E_t[||R_{l,i,t}||^2]
e_{l,i} (Eq.2)= E_t[(s_{i,t}^l)^2 ||y_t^l||^2] / E_t[||R_{i,t}^l||^2]
```

- Ballast 判定: 最小読出しゲートのみで判定せず、`const_ratio >= 0.5`（`DEFAULT_BALLAST_CONSTANT_RATIO`）と低い相対書込みエネルギー `e_{l,i}` の組合せで ballast ストリームを特定します。
- 層の自動除外: 定数 `m_i` の大部分を生成する初期層（既定 `DEFAULT_PROTECT_EARLY_LAYERS = 1`、層 `0`）と、全ストリームで `e_{l,i} < 1e-3`（`DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD`）となる無視可能書込み層（`negligible_write_layers`）を編集除外対象に指定します。
- 保護零空間への方向射影（`project_mhc_protected_direction`, `project_direction_to_protected_nullspace`）: 編集方向 `r` を `ker([W_d; W_w]) ∩ {m_i}^⊥` へ射影し、残存ノルムが `DEFAULT_MHC_MIN_RETENTION = 1e-2` 未満になる場合は拒否します。`target="writer"`（`o_proj` / `down_proj` 編集用）は層 `l` の出力定数 `m^{out}_{l,i}` と下流のバイアスなしゲート/書込み行列（層内 `mlp_hyper_connection` および次ブロック `l + 1`、`downstream_scope="all"` で全後続層）を保護し、`target="block_input"`（ブロック入力編集用）は層 `l` の入力定数 `m^{in}_{l,i}` を保護します（`protect_gate_write` は既定 `False`）。

推論時ストリームフック（`project_streams_centered_protected`, `mhc_centered_stream_hook`）は 2 モードを備えます。`mode="nullspace"` は `R' = R - α (R · r_⊥) r_⊥` により校正定数 `m_i` と下流ゲート出力を単一トークンデコード（`T=1`）でも厳密保存します。`mode="centered"` は `R'_i = R_i - α ((R_i - c_i) · r_⊥) r_⊥` を適用し、既定 `center_source="calibration"` では校正分布平均 `m_i` を、`center_source="live"` ではバッチ実測平均を中心にします（`live` は `B * T > 1` が必須であり因果独立性を崩すためオフラインバッチ解析専用です）。

### Gated Residual HC（Qwen4-MoE 系）の抽出・編集設計

`gated_residual_hc_structure` は `qwen4_moe` / `qwen4_moe_text` の各層にある `attn_hyper_connection`, `mlp_hyper_connection` および出力前の `hyper_connection_mixer` の構造と幅を検証します。

- 抽出点（`capture_gated_residual_hidden_states`）: 層 `0..L-1` では `attn_hyper_connection` の pre-hook 入力（幅 `streams × hidden`）を `hc_norm`・`input_mix_weight` の前でストリーム平均して `hidden_size` 空間の方向を抽出します。層 `L` では `hyper_connection_mixer` 出力を読みます。
- 編集等価性: 各サブレイヤ出力 `y ∈ R^{hidden}` はストリーム別スカラー `β_s = block_inject_weight(...)[s]` で書き戻されるため、スカラー倍と射影 `(I - α r r^T)` が可換となり、サブレイヤ出力フックと重み編集が一致します。
- PLE 制約: Per-Layer Embeddings（`ple`）の書戻し経路は編集対象外（`ple_writeback_edited = False`）であり、PLE 経由で流入する拒否信号はサブレイヤ出力編集では直接除去されません。

## 主要オプション・設定

`ablator extract` は `qwen4_moe` / `qwen4_moe_text` 構成を自動検出し、Gated Residual HC 経路で抽出します。汎用ブロック入力抽出（`collect_block_inputs`）および ballast 保護は Python API として提供されており、CLI で未知のマルチストリームモデルを指定した場合は fail-closed で拒否されます。

| 関数・定数 | 主要引数・値 | 役割 |
|---|---|---|
| `DEFAULT_BALLAST_CONSTANT_RATIO` | `0.5` | ballast 候補とみなす定数エネルギー比の下限 |
| `DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD` | `1e-3` | 無視可能書込み層とみなす Eq. 2 相対書込みエネルギー閾値 |
| `DEFAULT_PROTECT_EARLY_LAYERS` | `1` | 定数生成を担う初期保護層数 |
| `DEFAULT_MHC_MIN_RETENTION` | `1e-2` | 保護零空間射影後の最小残存ノルム比（下回るとエラー） |
| `collect_mhc_ballast_diagnostics` | `batch_size=8`, `protect_early_layers=1` | 実モデルから定数・書込みエネルギー・ゲート行列を収集 |
| `build_mhc_ballast_constraints` | `target="writer"`, `downstream_scope="next"` | `apply_edit` / `apply_block_input_edit` 用の保護制約辞書を構築 |
| `mhc_centered_stream_hook` | `mode="nullspace"`, `center_source="calibration"` | 定数・ゲート不変のストリーム射影フックを登録 |

## 対応ソースファイル

- `src/ablator/extract/mhc.py`
- `src/ablator/edit/weights.py`

## 関連ページ

- [重み射影と hook 等価性](weight-projection.md)
- [[1][2] extract ステップガイド](../steps/01-02-extract.md)
- [対応モデル・アーキテクチャ一覧](../inference/model-support.md)
