# STEEREDIT 近似左零空間射影

無害および能力プロンプトのライターモジュール入力活性から近似左零空間基底 $Q$ を抽出し、重み更新をその零空間内へ制限する STEEREDIT 手法の実装仕様を説明します。

## 概要・目的

通常の重み射影 $W' = (I - \alpha R^\top R) W$ は入力活性の分布を考慮せず全入力列へ一様に作用するため、無害プロンプトや推論・数学タスクが使用する表現にも摂動を与えます。

STEEREDIT 近似左零空間射影（Yin et al., 2026 / Dai & Xu, 2026 系統）は、`o_proj` や `down_proj` といったライターモジュールの無害・能力入力キー $K_0$ に対して $K_0 Q \approx 0$ となる低エネルギー特異部分空間 $Q$ を求め、重み更新を $P = Q Q^\top$ 上に制限することで無害・能力出力の保存性を高めます。

## 仕組み

### 近似左零空間基底の抽出（`nullspace.py`）

無害プロンプトのライター入力活性 $K_h \in \mathbb{R}^{N_h \times d_{\text{in}}}$（および任意の能力プロンプト入力活性 $K_c \in \mathbb{R}^{N_c \times d_{\text{in}}}$）を `collect_writer_inputs` で収集し、`float64`（CPU）で下位 $m$ 個の特異ベクトルからなる正規直交基底 $Q \in \mathbb{R}^{d_{\text{in}} \times m}$ を算出します。

$$m = \max\!\left(1,\; \min\!\left(d_{\text{in}},\; \mathrm{round}(d_{\text{in}} \cdot p)\right)\right)$$

ここで $p = \text{nullspace\_fraction} \in (0, 1]$（既定 `0.5`）です。無害活性と能力活性を併用する `compute_combined_nullspace_basis` では、サンプル数の少ない能力プール（例: GSM8K）が無害プールに埋もれないよう、各ドメインを自身のサンプル数で正規化して結合共分散を構成します。

$$C_{\text{comb}} = \frac{1}{N_h} K_h^\top K_h + w_{\text{cap}} \frac{1}{N_c} K_c^\top K_c + \lambda I$$

- $N_{\text{total}} < d_{\text{in}}$ かつ `ridge == 0.0` の場合: 条件数の二乗を避けるため、サンプル数正規化済みの結合行列 $[K_h / \sqrt{N_h};\; K_c \sqrt{w_{\text{cap}} / N_c}]$ に完全 SVD（`full_matrices=True`）を直接適用し、下位 $m$ 行の右特異ベクトルを転置して $Q$ を得ます。
- それ以外の場合: 対称行列 $C_{\text{comb}}$ を `torch.linalg.eigh` で固有値分解し、最小固有値側 $m$ 本の固有ベクトルを $Q$ とします。

返り値の `NullSpaceBasis` には `float32` CPU テンソル `basis` のほか、零空間内へ残存したエネルギー比（`retained_energy_ratio`、`harmless_retained_energy_ratio`、`capability_retained_energy_ratio`）と `source_mode`（`harmless_only` または `harmless_plus_capability`）を記録します。

### 巨大射影行列を展開しないブロック重み射影（`weights.py`）

`project_out_rows_nullspace`（および `project_out_rows(..., nullspace_basis=...)`）は、$d_{\text{in}} \times d_{\text{in}}$ の射影行列 $P = Q Q^\top$ をメモリ上に展開せず、列ブロック単位（`GAIN_BLOCK`）で次の更新を実施します。

$$\Delta W_{\text{ns}} = -\alpha A \left((R D W) Q\right) Q^\top$$

ここで $R$ は正規直交な拒否基底、$D = \mathrm{diag}(\gamma)$ は post-norm ゲイン（pre-norm では単位行列）、$A^\top$ は `post_norm_left_factors` による左因子（pre-norm では $R^\top$）です。まず全列ブロックを走査して小行列 $(R D W) Q \in \mathbb{R}^{k \times m}$ を累積し、2 パス目で各列ブロックへ $-\alpha A ((R D W) Q) Q_{\text{block}}^\top$ を減算します。

### 整合性ガードと適用制約

コード上で次の制約を fail-closed で強制しています。

- 正規直交性検証: `_resolve_nullspace_basis` が $\max |Q^\top Q - I| \le \text{ORTHONORMAL\_TOLERANCE}$ と有限値を検査し、違反時は `ValueError` を送出します。
- 出力側ライター限定: 入力側モジュール（`side == "in"`）への `nullspace_bases` 指定は拒否されます。
- 排他・非互換条件: 同一モジュールへの Sparbliteration 列マスク（`column_masks`）との併用、および `norm_mode="full"` との併用（列ノルム再スケーリングが零空間直交成分を乱すため）は禁止されています。
- MoE routed expert の扱い: `collect_writer_inputs` は dense および shared-expert ライターのみ対応し、トークン部分集合を受ける routed MoE expert は拒否します。
- `collect_combined_nullspace_bases(..., strict=True)` は、対象モジュールのいずれかで無害活性または指定した能力活性が収集できなかった場合、無保護のまま継続せず例外を送出します。

## 主要オプション・設定

STEEREDIT 近似左零空間射影はライブラリ API として提供されており、単独の `ablator edit` CLI フラグは持ちません。主な関数パラメータは次のとおりです。

| API・パラメータ | 既定値 | 説明 |
|---|---|---|
| `compute_nullspace_basis(key_activations, ...)` | 必須引数 | 無害キー活性のみから `NullSpaceBasis` を算出 |
| `compute_combined_nullspace_basis(harmless, capability, ...)` | 必須引数 | 無害＋能力キー活性の統合近似左零空間基底を算出 |
| `collect_combined_nullspace_bases(model, tokenizer, ...)` | `strict=True`, `position="last"` | 対象モジュール群の入力活性収集と基底算出を一括実行 |
| `nullspace_fraction` | `0.5` | 近似左零空間として保持する入力次元割合 $p \in (0, 1]$ |
| `capability_weight` | `1.0` | 結合共分散における能力ドメインの相対重み $w_{\text{cap}} \ge 0$ |
| `ridge` | `0.0` | 共分散対角への非負正則化項 $\lambda \ge 0$ |
| `project_out_rows_nullspace` / `apply_edit(..., nullspace_bases=...)` | `strength=1.0` | 抽出した基底 $Q$ を用いてライター重みへ零空間制限射影を適用 |
| `run_online_orthogonal_peeling(..., use_nullspace=True)` | 必須引数 | オンライン直交ピーリングと組み合わせた零空間保護編集（`src/ablator/edit/search.py`） |

## 対応ソースファイル

- `src/ablator/extract/nullspace.py`
- `src/ablator/edit/weights.py`
- `src/ablator/edit/search.py`

## 関連ページ

- [Sparbliteration 疎列選択](sparbliteration.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [Post-norm oblique 補正](post-norm-correction.md)
- [能力アンカーと split-half 安定性](capability-anchor.md)
