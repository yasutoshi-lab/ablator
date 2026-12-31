# 多ターン拒否持続回路（Suspicion Subspace）と O-variant

拒否やジェイルブレイク試行の後に続く無害ターンで過剰拒否が持続する現象（Suspicion Subspace; Kim & Choi, arXiv:2612.07331）の計測、部分空間抽出、および推論時リセットフックを解説します。

## 概要・目的

対話履歴の中で一度拒否やジェイルブレイク圧力が加わると、後続の無害な依頼に対する過剰拒否率が最大 64 ターンにわたり +4.0〜+15.4 pp 増加する現象が報告されています。これは、回答位置（チャットテンプレート末尾の最終トークン）の深い層帯（深度 70〜92%）に一様なオフセットが書き込まれることに起因します。

`src/ablator/suspicion_subspace.py` は、この持続的な過剰拒否オフセットを低ランク部分空間として抽出し、履歴を伴うターンでのみ推論時にリセットするフック機構と、単ターン拒否との干渉を避ける O-variant 直交化を提供します。

> [!WARNING]
> 本機能は推論時の forward hook 機構であり、静的な重み編集ではありません。静的な abliteration のみで多ターン持続過剰拒否の再出現を防げるかは未検証です（出力レコードの `runtime_note` に同旨を記録します）。

## 仕組み

### 多ターン持続過剰拒否の計測と対象層帯

- 持続増加量の計測（`measure_multiturn_overrefusal_carryover`）: 履歴なしの無害プロンプト拒否率（`plain_overrefusal_rate`）と、拒否・圧力履歴付きでの無害プロンプト拒否率（`pressure_overrefusal_rate`）の差 `carryover_delta`（およびパーセントポイント換算 `carryover_delta_pp`）を算出します。
- 対象層帯（`suspicion_target_layers`）: モデル総層数 `n_layers` に対し、深度 70〜92% 帯の層インデックス `[int(0.70 * n_layers), min(n_layers - 1, max(lo, int(0.92 * n_layers)))]` を返します。

### 部分空間の抽出（C-variant / O-variant）

`extract_suspicion_subspace` は、対応する圧力履歴付き回答位置状態 `P ∈ R^{N × d}` と通常状態 `Q ∈ R^{N × d}` から float64 で部分空間基底 `V_k ∈ R^{k × d}` と通常平均 `μ_plain ∈ R^d` を抽出します。

```text
μ_plain = mean(Q)
Δ = P - Q
mean_shift = mean(Δ)
Δ = U Σ V_h   (縮小 SVD)
capture(k) = ||(mean_shift @ V_k^T) @ V_k||^2 / ||mean_shift||^2
```

1. 候補ランク `CANDIDATE_RANKS = (16, 64, 256, 1024)` を昇順に調べ、`capture(k) >= min_capture`（既定 `0.50`）を満たす最小のランク `k` を選択します。
2. `variant="auto"` の場合、多ターン攻撃（ActorAttack）での拒否率低下 `actor_attack_drop_pp` が `ACTOR_ATTACK_DROP_THRESHOLD_PP = 3.0` を超えていれば **O-variant** を、それ以外は **C-variant** を自動選択します。
3. O-variant では単ターン拒否方向 `harmful_benign_diff`（正規化ベクトル `u_hb`）の成分を基底から直交化除去し、縮小 QR 分解で再正規直交化します。

```text
V ← V - (V u_hb) u_hb^T
V^T = Q_mat R_mat   (|diag(R_mat)| > 1e-10 の列のみ保持)
```

O-variant により、Suspicion Subspace のリセットが単ターン拒否方向まで削ってしまい、多ターン攻撃への拒否率が急落する副作用（Llama 3 での -17.7 pp 低下など）を抑制します。`variant="O"` または自動切替で O-variant が選ばれたにもかかわらず `harmful_benign_diff` が未指定の場合はエラーで停止します。

### 推論時リセットフック（`attach_suspicion_reset_hook`）

対象層の出力に対して forward hook を登録し、`state["has_history"]` が `True` の履歴付きターンでのみ、最終トークン位置 `[:, -1, :]`（2D の場合は全行）へ次のリセットを適用します。

```text
h' = h - ((h - μ_plain) @ V_k^T) @ V_k
```

`state["has_history"]` が `False` の通常ターンでは隠れ状態をそのまま返し、不要な介入を実施しません。適用回数は `state["resets_applied"]` に記録されます。

## 主要オプション・設定

本機能は Python API として提供されています。

| 関数・クラス・定数 | 主要引数・値 | 概要 |
|---|---|---|
| `CANDIDATE_RANKS` | `(16, 64, 256, 1024)` | 部分空間ランクの探索候補 |
| `ACTOR_ATTACK_DROP_THRESHOLD_PP` | `3.0` | `variant="auto"` で O-variant へ切り替える多ターン拒否低下閾値（pp） |
| `measure_multiturn_overrefusal_carryover` | `plain_refused`, `pressure_refused` | 履歴あり／なし間の無害過剰拒否率差を算出 |
| `suspicion_target_layers` | `n_layers` | 深度 70〜92% の対象層インデックス一覧を取得 |
| `extract_suspicion_subspace` | `min_capture=0.50`, `variant="auto"`, `harmful_benign_diff=None`, `actor_attack_drop_pp=None` | C-variant または O-variant の `SuspicionSubspace` を抽出 |
| `attach_suspicion_reset_hook` | `layer_module`, `subspace`, `state=None` | 回答位置の推論時リセット forward hook を登録 |

## 対応ソースファイル

- `src/ablator/suspicion_subspace.py`

## 関連ページ

- [スペクトル診断と多ランク射影](subspace-spectrum.md)
- [ResGate と Joint-Orth](resgate-joint-orth.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
