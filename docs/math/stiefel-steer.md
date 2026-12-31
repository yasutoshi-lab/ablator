# StiefelSteer（SO(d) ノルム保存回転）

隠れ状態の L2 ノルムを厳密に保存し完全可逆な低次元特殊直交回転 $M \in \mathrm{SO}(d)$ を学習・適用する StiefelSteer の実装仕様を説明します。

## 概要・目的

通常の方向射影は拒否方向成分を差し引くため、隠れ状態の L2 ノルムが縮小し後続の LayerNorm / RMSNorm や非線形活性化の動作点を変化させることがあります。StiefelSteer（arXiv:2608.30986）は、Stiefel 多様体上の低次元基底 $B \in \mathrm{St}(d, n)$ と特殊直交群上の回転行列 $Q \in \mathrm{SO}(n)$ で構成される回転作用素 $M \in \mathrm{SO}(d)$ を残差へ適用することで、任意の活性ベクトル $x$ に対してノルム保存性と可逆性を厳密に維持しながら挙動を制御します。

## 仕組み

### 低次元 SO(d) 回転作用素（`StiefelRotationLayer`）

隠れ次元 $d$ と部分空間ランク $n$（$1 \le n \le d$、既定 `35`）に対し、回転作用素 $M \in \mathrm{SO}(d)$ を次のように定義します。

$$M = I_d + B (Q - I_n) B^\top, \qquad B^\top B = I_n, \qquad Q^\top Q = I_n, \qquad \det(Q) = +1$$

$d \times d$ 行列を実体化せず、行ベクトル $x$ に対して `float32` で低ランク更新を適用します。

```python
proj = x32 @ b                    # (..., n)
delta = (proj @ (q.T - eye)) @ b.T  # (..., d)
y = (x32 + delta).to(dtype=x.dtype)
```

この定式化により、次の性質を満たします。

- 厳密ノルム保存: 任意の入力 $x$ について $\|M x\|_2 = \|x\|_2$。
- 厳密可逆性: 転置適用 `inverse(y)`（$M^\top y = y + (y B)(Q - I_n) B^\top$）により $M^\top (M x) = x$ を復元可能。
- 低演算コスト: トークンあたりの積和演算数（`macs_per_token()`）は $2 d n + n^2$ 回のみ。

### 多様体リトラクション（`RETRACTIONS`）

各最適化ステップでパラメータを多様体上へ射影するため、基底 $B$ と回転 $Q$ に `float64` のリトラクションを適用します。

| 対象 | 関数・方式 | 処理内容 |
|---|---|---|
| Stiefel 基底 $B \in \mathrm{St}(d, n)$ | `qr_stiefel_retract` | `float64` 縮小 QR 分解 $B = Q_r R_r$ を求め、$R_r$ の対角成分が正になるよう列符号を調整 |
| 回転 $Q \in \mathrm{SO}(n)$ | `cayley`（既定、`cayley_so_n`） | 反対称化 $A = \frac{1}{2}(W - W^\top)$ からケイリー変換 $Q = (I + A)^{-1}(I - A)$ を算出（初期値 $W = 0$ で恒等回転 $Q = I_n$） |
| 回転 $Q \in \mathrm{SO}(n)$ | `polar`（`polar_so_n`） | SVD $W = U \Sigma V^\top$ から $Q = U V^\top$ を構成し、$\det(Q) < 0$ のときは $U$ の最終列符号を反転して $\det(Q) = +1$ を保証 |

### 学習ループと安全性検証（`train_stiefel_steer`）

1. 指定された `target_layer_indices` の各デコーダ層出力へ `StiefelRotationLayer` のフォワード hook を装着します（hook は `finally` 節で必ず解除されます）。
2. 各ステップで呼び出し元が与える `step_loss_fn()` から `(ce_loss, retain_kl_loss)` を受け取り、$\mathcal{L} = \mathcal{L}_{\text{CE}} + w_{\text{kl}} \mathcal{L}_{\text{KL}}$ を Adam で最小化し、更新直後に `retract_inplace()` で多様体制約を回復します。
3. 学習完了後、決定的な乱数プローブテンソル上で全層の最大ノルム保存誤差（`max_norm_preservation_error`）と最大逆変換誤差（`max_inverse_error`）を検証して返却します。
4. MoE 適用ガード: 原論文の検証範囲は 1.5B〜7B の dense モデルに限定されるため、`is_moe=True` で呼び出す場合は `experimental_moe=True` を明示しない限り `ValueError` で拒否します。

## 主要オプション・設定

StiefelSteer はライブラリ API として提供されており、単独の CLI フラグはありません。主なパラメータは次のとおりです。

| API・パラメータ | 既定値 | 説明 |
|---|---|---|
| `StiefelRotationLayer(hidden_dim, rank=35, retraction="cayley", seed=0)` | `rank=35`, `retraction="cayley"` | 単層の低次元 $\mathrm{SO}(d)$ 回転モジュール（`retraction`: `cayley` / `polar`） |
| `train_stiefel_steer(layers, target_layer_indices, step_loss_fn, ...)` | 必須引数 | 対象層群へ回転 hook を装着し CE＋保持 KL で最適化 |
| `steps` / `lr` / `kl_weight` | `10` / `1e-2` / `1.0` | Adam ステップ数・学習率・保持 KL 損失の重み |
| `is_moe` / `experimental_moe` | `False` / `False` | MoE モデル適用時の明示オプトインガード |

## 対応ソースファイル

- `src/ablator/edit/stiefel.py`

## 関連ページ

- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [ResGate（bit-exact 選択的サービング）と Joint-Orth](resgate-joint-orth.md)
- [勾配法による層別強度探索](layer-gradient.md)
