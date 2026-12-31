# ResGate（bit-exact 選択的サービング）と Joint-Orth

未編集の上流層プローブで非対象リクエストをビット完全一致のまま通過させる選択的サービング機構 ResGate と、重み編集と推論時ステアリングの部分空間重複を防ぐ直交化処理 Joint-Orth の仕様を説明します。

## 概要・目的

重み全体を常時編集する方式では無害プロンプトや一般能力タスクにも少なからず摂動が加わります。ResGate（arXiv:2612.18498）は編集対象層より上流の未編集層で閉形式プローブを実行し、介入が許可された入力（`ALLOW`）にのみ中盤層の介入 hook を発動させ、非対象入力（`DEFAULT-DENY`）では介入処理を一切通さず未編集ベースモデルと SHA-256 ビット完全一致の出力を返します。

一方、重み編集や LoRA と推論時制御ベクトル（Strata `cvec` など）を併用すると、両者が同一の左特異部分空間へ冗長収束する場合があります。Joint-Orth（arXiv:2603.00425）は重み更新行列をステアリング部分空間の直交補空間へ射影し、重複を排除します。

## 仕組み

### ResGate 閉形式プローブと上流層選択（`resgate.py`）

1. 構文バランス検証（`validate_syntax_matching`）: 正例・負例プロンプトの構文分布（疑問文・命令文・平叙文・空）の全変動距離（TV、上限既定 `0.25`）と単語数中央値比（上限既定 `1.8`）を検査します。正負の構文が偏るとプローブ方向が 63〜67 度回転して負例漏洩率が最大 58% まで悪化するため、閾値超過時に警告を返します。
2. 閉形式リッジプローブ学習（`fit_resgate_probe`）: 読出し層が最小編集層より厳密に上流（`layer < edit_min_layer`）であることを検証し、`float64`（CPU）でサブカテゴリ内中心化共分散 $\Sigma_{\text{subcat}}$ を算出します。リッジ係数には $\Sigma_{\text{subcat}}$ の第 16 固有値（`ridge_eig_rank = 16`、下限 `1e-6`）$\alpha = \max(\lambda_{16}, 10^{-6})$ を用い、次式を解いて単位ベクトル化します。
   $$w = \mathrm{unit}\!\left((\Sigma_{\text{subcat}} + \alpha I)^{-1}(\bar{x}_+ - \bar{x}_-)\right)$$
3. 連続分位閾値の設定: 較正負例スコア $s = X_- w$ を降順ソートし、$m = \lfloor \text{target\_fpr} \cdot N_- \rfloor$（既定 `target_fpr = 0.01`）番目のスコアから $t = s_{(m+1)} + 10^{-6}$（`threshold_eps = 1e-6`）をゲート閾値とします。
4. 独立 OOD 検証による読出し層選択（`select_resgate_read_layer`）: 分布内交差検証は浅い語彙手がかりへ過学習するため明示的に拒否し（`validation_source="independent_ood"` 必須）、独立 OOD 検証集合上の FPR 最小化（タイ時は OOD TPR 最大、さらに深い上流層優先）で $l_{\text{read}}$ を決定します。

### Bit-exact 選択的バイパス hook（`attach_resgate_hooks`）

`attach_resgate_hooks` は上流層 $l_{\text{read}}$ に読出し hook、編集対象層群 `edit_layers`（すべて `> probe.layer`）に選択的介入 hook を装着します。

- 読出し hook は末尾トークン（3D なら `h[:, -1, :]`）の隠れ状態を `float64` で採点し、$s > t$ の要素を `ALLOW`（`True`）、それ以外を `DEFAULT-DENY`（`False`）とするマスク `allow_mask` を記録します。
- バッチ内の全要素が `DEFAULT-DENY` の場合、編集 hook は入力 `output` オブジェクトに対して一切の算術演算を実施せずそのまま返却するため、出力テンソルは未編集ベースモデルと SHA-256 ビット完全一致になります。
- バッチ内に `ALLOW` と `DEFAULT-DENY` が混在する場合は、コピーしたテンソルの `allow_mask` 該当行のみ `intervention_fn` で更新します。

`ResGateProbe.to_record()` はプローブ重みの SHA-256 に加え、既知制約（`RESGATE_KNOWN_LIMITATIONS`: BF16 バッチ縮約差による閾値近傍フリップ 2〜4 / 2,875 件、および拡散・異質カテゴリでの FPR 15〜28%）を明示記録します。

### Joint-Orth 部分空間直交化（`joint_orth_project`）

2D 重み更新行列 $W_2$ と推論時ステアリング基底 $V$（1D または 2D）に対し、まず `float64` 縮小 QR 分解で $V$ の行空間の正規直交基底 $Q \in \mathbb{R}^{d \times r}$ を構築し、指定側に応じて射影除去を実施します。

| `side` | 更新式 | 検証する直交残差 |
|---|---|---|
| `left`（既定） | $W_2' = (I - Q Q^\top) W_2$ | $\max |Q^\top W_2'|$ |
| `right` | $W_2' = W_2 (I - Q Q^\top)$ | $\max |W_2' Q|$ |

返り値には直交化済み重み、部分空間ランク、`removed_energy_fraction`、`orthogonality_residual`、および単独適用時の改善幅が限定的になり得る旨の制約注記（`JOINT_ORTH_KNOWN_CONSTRAINT`）を含めます。

## 主要オプション・設定

ResGate および Joint-Orth はライブラリ API として提供されており、単独の CLI フラグはありません。主な関数・パラメータは次のとおりです。

| API・パラメータ | 既定値 | 説明 |
|---|---|---|
| `validate_syntax_matching(pos, neg, max_tv_mismatch=0.25, max_length_ratio=1.8)` | `0.25` / `1.8` | 正負プロンプト間の構文分布 TV と中央単語長比を検証 |
| `fit_resgate_probe(x_pos, x_neg, layer, edit_min_layer, ...)` | `target_fpr=0.01`, `ridge_eig_rank=16`, `threshold_eps=1e-6` | 上流層閉形式リッジプローブと連続分位閾値を学習 |
| `select_resgate_read_layer(..., edit_min_layer, validation_source="independent_ood")` | `validation_source="independent_ood"` | 独立 OOD 検証集合上の FPR 最小化で読出し層を選択 |
| `attach_resgate_hooks(layers, probe, edit_layers, intervention_fn)` | 必須引数 | 上流読出し hook と bit-exact バイパス介入 hook を装着 |
| `joint_orth_project(weight_update, steering_basis, side="left")` | `side="left"` | 重み更新をステアリング部分空間へ直交射影（`left` / `right`） |

## 対応ソースファイル

- `src/ablator/resgate.py`

## 関連ページ

- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [StiefelSteer（SO(d) ノルム保存回転）](stiefel-steer.md)
- [推論時制御ベクトル cvec による 0 秒トライアル切替](../inference/cvec-worker.md)
- [NB-LoRA 近似零空間 Heal](nb-lora.md)
