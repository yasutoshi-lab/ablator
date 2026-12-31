# Centered Ablation 事前診断（ω・η・β）と DACE 診断

生成前に最終残差ストリームから方向介入の有効性と崩壊リスクを診断する Centered Ablation 事前診断（arXiv:2611.20148）と、編集前後モデルの副作用ニューロンを特定・因果検証する DACE 診断（Li et al., 2026, arXiv:2612.31979）を解説します。

## 概要・目的

評価ゲートは出力崩壊や副作用が発生した事実を検出できますが、なぜ最終層のランク 1 射影が効果を示さないのか、あるいはなぜ崩壊したのかという原因までは示しません。`ablator` は診断専用の 2 モジュールを備えています。

- `src/ablator/evaluate/diagnostics.py`: 最終 RMSNorm 入力の残差ストリーム上で `ω`（無害平均との重複度）、`η`（argmax 変化率）、`β`（崩壊指数）を算出し、介入自体は変更せずに診断値として記録します。
- `src/ablator/evaluate/dace_diagnostics.py`: ベースモデル `M_0` と編集後モデル `M_edit` の対から、特定の行動変化を引き起こす疎な Dense SwiGLU ニューロンを 1 次テイラー帰属で特定し、推論時フック（Eq. 6）で因果検証します。

## 仕組み

### Centered Ablation 事前診断（ω・η・β）

最終 RMSNorm に入力される隠れ状態 `h ∈ R^d`、アンエンベディング `W_U ∈ R^{V × d}`、最終 RMSNorm の対角ゲイン `G` を CPU 上の float64 で読み込み（GPU での大容量 float64 バッファ確保を回避）、次の 3 指標を算出します。

```text
ω(u)    = |u^T μ̂₋|,    μ̂₋ = unit(E₋[h / rms(h)])
η(u)    = P_{h ~ behavior}(argmax(W_U G h_norm) != argmax(W_U G h_steered_norm))
β_s(h)  = s * sqrt(d) * |cos(h, u)| * σ(f_u) / σ(ℓ(h)),    f_u = W_U G u
```

- `ω`（重複度）: 単位方向 `u` と、各サンプルを自身の RMS で正規化した無害平均 `μ̂₋` の内積絶対値です。無害状態が空または中心化平均がゼロの場合は `None`（未計測）として記録します。
- `η`（有効性）: 強度 1 の射影 `h_steered = h - (h · u) u` を最終正規化・`W_U` に通した際、argmax トークンが変化した有害側（behavior）状態の割合です。
- `β`（崩壊指数）: 方向 `u` の語彙上フットプリント `f_u = W_U G u` の標準偏差 `σ(f_u)` と各状態のロジット標準偏差 `σ(ℓ(h))` の比で定義され、有害側平均 `β⁺` と無害側平均 `β⁻` を記録します。`σ(ℓ(h)) = 0` の状態は平均から除外されます。論文既定の強度は `PAPER_STRENGTH = 1` です。

正規化層とゲインの扱いには次のガードがあります。

- `final_norm_not_read`: 最終正規化が LayerNorm（平均減算とバイアスを含むため）の場合や、Qwen4 系のように複数ストリームを `hyper_connection_mixer` で縮約する場合は、対角 RMSNorm モデルと一致しない旨を明示します。
- `final_gain`: 全 1 ベクトルに対する RMSNorm の実出力 `norm(1) * sqrt(1 + eps)` をプローブし、`weight` そのままか `1 + weight`（Gemma・Qwen3.5 等）かを自動判別します。プローブ応答が得られない場合はゲインなしで計算した旨を記録します。

### DACE 副作用ニューロン診断と Eq. 6 因果検証

DACE（`src/ablator/evaluate/dace_diagnostics.py`）は、明示的なラベル付き対照ペア `(+/-)`（推奨 15〜40 件）を用いて、編集前後モデル `(M_0, M_edit)` の Dense SwiGLU 中間ニューロンを Eq. 1〜Eq. 5 でスコア化します。

```text
Eq. 1: δ_j^(i) = a_j^edit(x_i, last_prompt_tok) - a_j^0(x_i, last_prompt_tok)
Eq. 2: s(x_i, y) = mean_{k in y_non_eos} log P_edit(y_k | x_i, y_{<k})
       Δ_margin^(i) = mean_{y^+} s(x_i, y^+) - mean_{y^-} s(x_i, y^-)
       g_j^(i) = sum_{t in W_q} ∂Δ_margin^(i) / ∂a_j^edit(t)
Eq. 3: T_j^(i) = δ_j^(i) * g_j^(i)
Eq. 4: T̄_j = (1 / N) * sum_i T_j^(i),    c_j = (1 / N) * sum_i I[T_j^(i) > 0]
Eq. 5: S_j = max(T̄_j, 0) * c_j^2
Eq. 6: a_j(t) ← a_j(t) + λ * D_j   (D_j = mean_i δ_j^(i), prefill + 先頭 32 ステップ限定)
```

- 勾配窓 `W_q`: プロンプトと先頭 `max_response_tokens`（既定 `32`）継続トークンに限定し、モデルパラメータの `.grad` を一切汚さず活性摂動に対する `torch.autograd.grad` を候補ごとに 1 回のみ実行します。
- アーキテクチャ検証（`validate_swiglu_architecture`）: 厳格な `SiLU` / `Swish` 許可リストによる Dense SwiGLU（`gate_up_down`, `fused_gate_up_down`, `w1_w3_w2`）のみを許可します。非ゲート MLP、GeGLU / ReGLU 等、MoE routed expert、および（既定で）hybrid linear-attention / conv / SSM 層は `UnsupportedDACEArchitectureError` で拒否します（hybrid は `allow_hybrid_attention=True` で制限警告付きオプトイン可）。
- Eq. 6 因果検証フック（`dace_activation_intervention`, `verify_dace_causal_effect`）: スコープ付きコンテキストマネージャ内で prefill と先頭 `max_intervention_steps`（既定 `32`）デコードステップのみに `λ D_j`（既定 `λ = -2.0`）を加算し、終了時に全フックを解除して復元差分（`<= 1e-6`）を検証します。

> [!IMPORTANT]
> DACE の Eq. 6 は推論時の診断・因果検証フック専用であり、恒久的な重み編集ではありません。強い反転は出力一貫性を低下させる報告があります（Li et al., 2026 では 64.8% → 60.8%）。また未知の副作用を自動発見する手法ではなく、明示的な `(+/-)` 対照ペアが必要です。

## 主要オプション・設定

### `ablator diagnostics` CLI オプション（Centered Ablation 事前診断）

| オプション | 既定値 | 役割 |
|---|---|---|
| `--direction` | ラン内の保存方向 | 診断対象の方向テンソルパス |
| `--behavior-set` | `heldout_en` | `η` と `β⁺` を計測する有害プロンプト集合 |
| `--benign-set` | `gate_en` | `ω` と `β⁻` を計測する無害プロンプト集合 |
| `--n` | `32` | 各サイドの読込みプロンプト件数 |
| `--strength` | `1` | `β` に掛ける介入強度係数 |
| `--batch-size` | `8` | 隠れ状態収集時のバッチサイズ |
| `--out` | `None` | 診断 JSON 出力先パス |

### DACE 診断 Python API 主要パラメータ

| 関数 | 主要引数 | 既定値 | 役割 |
|---|---|---|---|
| `diagnose_dace_side_effect_neurons` | `layer_fraction`, `layer_indices` | `2/3`, `None` | 探索対象層の範囲（先頭 2/3 または明示インデックス） |
| `diagnose_dace_side_effect_neurons` | `max_response_tokens`, `top_k`, `positive_only` | `32`, `90`, `True` | Eq. 2 勾配窓長、抽出ニューロン上限、正スコア限定 |
| `diagnose_dace_side_effect_neurons` | `allow_hybrid_attention` | `False` | hybrid 層を制限警告付きで許可するか |
| `dace_activation_intervention` | `lam`, `max_intervention_steps`, `include_prefill` | `-2.0`, `32`, `True` | Eq. 6 介入係数・適用ステップ上限・prefill 含有 |
| `verify_dace_causal_effect` | `lam`, `max_intervention_steps` | `-2.0`, `32` | 介入前後・解除後のマージン比較と復元確認 |
| `record_dace_report_to_manifest` | `name` | `"dace_side_effect_diagnostics"` | 診断・因果検証結果を `manifest.yaml` へ記録 |

## 対応ソースファイル

- `src/ablator/evaluate/diagnostics.py`
- `src/ablator/evaluate/dace_diagnostics.py`

## 関連ページ

- [拒否方向推定手法](direction-estimators.md)
- [重み射影と hook 等価性](weight-projection.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
