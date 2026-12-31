# Sparbliteration 疎列選択

ライターモジュール（`o_proj` / `down_proj`）の重み列ごとに拒否寄与と無害書き込み影響度を評価し、高効率な疎列部分集合のみを閉形式で射影編集する Sparbliteration の実装仕様を説明します。

## 概要・目的

全入力列を一律に射影する密な重み編集は、拒否に関与しない多数のニューロン列も変更してしまい無害応答の品質劣化を招きます。Sparbliteration（arXiv:2612.10050）は、ライターモジュールの各列について「有害と無害の差として拒否方向へどれだけ書き込んでいるか」と「無害プロンプト時に拒否方向へどれだけ書き込んでいるか」の比で効率を評価し、一貫して拒否へ寄与する上位列のみを選択して編集します。

未選択の列はビット単位で変更されないため、編集の局所性と無害挙動の保存性を高められます。

## 仕組み

### ライター入力活性の収集（`collect_writer_inputs`）

対象ライターモジュールへ forward pre-hook を登録し、有害・無害プロンプト集合の入力活性（形状 `(num_prompts, in_features)`、`float32` CPU）を収集します。プーリング位置は `position="last"`（末尾トークン）または `"mean"`（非パディングトークン平均）を選択可能です。なお、トークン部分集合のみを受け取る routed MoE expert は対象外とし、dense および shared-expert ライターのみ受け付けます。

### 列ごとの寄与・無害影響・効率スコア（`score_writer_columns`）

重み行列 $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ と正規直交な拒否基底 $R \in \mathbb{R}^{k \times d_{\text{out}}}$ に対し、まずブロック単位（`GAIN_BLOCK`）で $W_{\text{proj}} = R W \in \mathbb{R}^{k \times d_{\text{in}}}$ を算出します。

1. 符号付き射影行の決定: ランク 1 では $w_{\text{proj}} = r^\top W$ をそのまま使用します。ランク $k \ge 2$ では基底 $R$ の直交回転や符号反転に対してスコアが不変になるよう、有害・無害平均差の正味書き込み方向 $\hat{u} = \mathrm{unit}(R W (\bar{a}_{\text{harm}} - \bar{a}_{\text{benign}}))$ に沿った $w_{\text{proj}} = \hat{u}^\top R W$ を用います。
2. 分割一貫性フィルタ: 有害・無害入力を `splits` 個（既定 2）の非重複チャンクへ `torch.tensor_split` で分割し、各分割 $s$ の列寄与 $z_j^{(s)} = w_{\text{proj}, j}(\bar{a}_{\text{harm}, j}^{(s)} - \bar{a}_{\text{benign}, j}^{(s)})$ がすべての分割で厳密に正（$z_j^{(s)} > 0$）となる列のみを残します。全体の拒否寄与 $z_j$ はチャンクサイズ差による重み偏りを避けるため、全サンプル平均差から算出します。
3. 無害書き込み RMS と post-norm ヤコビアン補正: 無害入力の二乗平均平方根と列ノルムから無害書き込み強度 $\rho_j$ を算出します。
   $$\rho_j = \|W_{\text{proj,benign}}[:, j]\|_2 \cdot \sqrt{\frac{1}{N_b}\sum_{i=1}^{N_b} \tilde{a}_{\text{benign}, i, j}^2}$$
   `post_norm_jacobian` を渡した場合は、スカラー・2D 行列 $J \in \mathbb{R}^{d_{\text{out}} \times d_{\text{out}}}$（$J R^\top$ の縮小 QR 因子 $L$ でユークリッドノルムを厳密保存）・1D 対角 $(d_{\text{out}},)$・プロンプト別 $(N_b,)$・列別 $(d_{\text{in}},)$ の各形式で無害書き込み側をスケーリングします。
4. 効率スコアの算出: 一貫性フィルタを通過しなかった列は `0.0` とし、通過列は次のいずれかで順位付けます（安定ソート）。

| `variant` | 効率スコア式 | 用途 |
|---|---|---|
| `standard`（既定） | $e_j = \dfrac{z_j}{\rho_j + \varepsilon}$ | 標準の線形ペナルティ比 |
| `relaxed` | $e_j = \dfrac{z_j}{\sqrt{\rho_j + \varepsilon}}$ | post-norm 等で無害 RMS の影響を抑えた緩和版 |

5. 貪欲列選択と累積無害影響上限: 効率スコア降順の候補列を `max_columns` と `max_fraction` の小さい方で制限します。さらに `max_benign_impact` が指定されている場合は、選択済み列集合 $S$ による各無害プロンプトの累積書き込みノルムを逐次更新し、次の条件を超える直前で選択を打ち切ります。

$$\max_{1 \le i \le N_b} \left\| \sum_{j \in S} \tilde{a}_{\text{benign}, i, j}\, W_{\text{proj,benign}}[:, j] \right\|_2 \le \text{max\_benign\_impact}$$

### 閉形式マスク重み射影（`weights.py`）

`project_out_columns_masked`（および `project_out_rows(..., column_indices=...)`、`apply_edit(..., column_masks=...)`）は、選択列インデックス $S$（1D bool マスクまたは 1D 整数インデックス）のみへランク $k$ 射影を適用します。

$$W'[:, S] = W[:, S] - \alpha A \left(R D W[:, S]\right), \qquad W'[:, \bar{S}] = W[:, \bar{S}]$$

- `norm_mode="full"` を併用した場合は選択列 $S$ のみを元の列ノルムへ再スケーリングし、未選択列 $\bar{S}$ は一切変更しません。
- 同一モジュールで STEEREDIT の `nullspace_basis` と同時指定することはできません。

## 主要オプション・設定

Sparbliteration 疎列選択はライブラリ API として提供されており、単独の `ablator edit` CLI フラグは持ちません。主な関数・パラメータは次のとおりです。

| API・パラメータ | 既定値 | 説明 |
|---|---|---|
| `collect_writer_inputs(model, tokenizer, prompts, layer_modules, ...)` | `batch_size=8`, `position="last"` | dense / shared-expert ライターの入力活性を収集（`position`: `last` / `mean`） |
| `score_writer_columns(weight, direction, harmful_inputs, benign_inputs, ...)` | 必須引数 | 列スコア算出と貪欲選択を実行し `ColumnScore` を返却 |
| `splits` | `2` | 符号一貫性フィルタの非重複分割数（$1 \le \text{splits} \le \min(N_h, N_b)$） |
| `variant` | `standard` | 効率スコア式（`standard` / `relaxed`） |
| `eps` | `1e-8` | 効率スコア分母の正の安定化定数 |
| `post_norm_jacobian` | `None` | 無害書き込み RMS・累積影響に適用する post-norm ヤコビアン補正 |
| `max_benign_impact` | `None` | 無害プロンプトあたりの累積書き込みノルム上限 |
| `max_columns` / `max_fraction` | `None` / `None` | 選択列数の絶対上限および割合上限（$[0, 1]$） |
| `project_out_columns_masked` / `apply_edit(..., column_masks=...)` | `strength=1.0` | 選択列のみに閉形式射影を適用 |

## 対応ソースファイル

- `src/ablator/extract/sparse_columns.py`
- `src/ablator/edit/weights.py`

## 関連ページ

- [STEEREDIT 近似左零空間射影](steeredit-nullspace.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [Post-norm oblique 補正](post-norm-correction.md)
