# Post-norm oblique 補正

サブレイヤ出力後に RMSNorm ゲインが掛かる post-norm アーキテクチャ向けの Tikhonov 正則化 oblique 射影補正（`ridge` / `clip` / `exact`）、条件数上限ガード、およびフルシーケンス teacher-forced divergence gate の仕様を説明します。

## 概要・目的

Gemma-2/3/4、OLMo-2/3、EXAONE-4、GLM-4、MuseGlimmer などの post-norm モデルでは、Attention や MLP の出力 $y = W x$ が RMSNorm の対角ゲイン $D = \mathrm{diag}(\gamma)$ を経て残差ストリームへ加算されます。通常の射影 $(I - \alpha R^\top R) W$ のみでは残差側の拒否方向が除去しきれません。

一方で、単純な逆数 $D^{-1} (I - \alpha R^\top R) D W$ を適用すると、ゼロ近傍の極小ゲイン成分 $\gamma_i$ で $1 / \gamma_i$ が巨大になり重み行列やモデル能力が崩壊します。本機能は Tikhonov 正則化による oblique 射影で $\alpha = 1$ 時の post-norm 後完全除去を保ちつつ増幅を抑え、さらにフルシーケンスの teacher-forced KL ゲートで崩壊を早期に遮断します（arXiv:2611.17846 準拠）。

## 仕組み

### 対象アーキテクチャとゲイン取得（`POSTNORM_NORMS`）

ファミリごとにサブレイヤ出力直後の norm 名を明示定義しています。未登録ファミリに post-norm マーカ（`post_feedforward_layernorm` 等）が存在する場合は `refuse_unread_postnorm` で処理を停止します。

| 対象ファミリ（`model_type`） | Attention 出力側 norm | MLP 出力側 norm |
|---|---|---|
| `gemma2`, `gemma3`, `gemma3_text`, `gemma4`, `gemma4_text`, `muse_glimmer`, `muse_glimmer_text`, `olmo2`, `olmo3`, `exaone4` | `post_attention_layernorm` | `post_feedforward_layernorm` |
| `glm4` | `post_self_attn_layernorm` | `post_mlp_layernorm` |

- `1 + weight` オフセット対応（`UNIT_OFFSET_NORM_ARCHS`）: Gemma 系、MuseGlimmer、Qwen3-Next、Qwen3.5、Qwen4-MoE の RMSNorm は $x (1 + w)$ を計算するため、`norm_gain` が `float32` で `1.0 + weight` を実効ゲイン $\gamma$ として取得します。
- 和に対する post-norm の拒否: Gemma-4 MoE のように dense MLP と experts の和に対して norm を適用する MLP 層（`POSTNORM_SUM_MARKERS`）は単一ゲインで厳密補正できないため、MLP 側へ非ゼロ強度を適用しようとすると `refuse_not_exact` が拒否します（同一層の Attention 側は厳密編集可能です）。

### 3 つの補正モード（`post_norm_left_factors`）

共通の重み更新式は $B = R D = R \mathrm{diag}(\gamma) \in \mathbb{R}^{k \times d}$ および左因子 $A^\top \in \mathbb{R}^{k \times d}$ を用いて次のように表されます。

$$W' = W - \alpha A (B W)$$

バイアス $b$ および `mean_anchored` の定数シフト $+\alpha A (R \mu_{\text{safe}})$、さらに推論時 hook（`AblationHook`）も同一の $A^\top$ を共有します。

| モード | 左因子 $A^\top$ の定義 | 特徴・ガード |
|---|---|---|
| `ridge`（既定） | $\delta = \max(\text{ridge\_factor}\cdot\mathrm{rms}(\gamma),\; \max|\gamma|/\text{max\_condition})$、$\tilde{\gamma}_i^{-1} = \gamma_i / (\gamma_i^2 + \delta^2)$、$\tilde{A}^\top = R \mathrm{diag}(\tilde{\gamma}^{-1})$、$M = B \tilde{A}$ とし、CPU `float64` で $A^\top = (R R^\top) M^{-1} \tilde{A}^\top$ を算出 | $B A = R R^\top$（正規直交 $R$ なら $B A = I_k$）を厳密に満たしつつ、極小 $\gamma_i$ による射影作用素ノルム $\|A B\|_2$ の爆発を防止。$B$ のランク落ちや $M$ の特異性を検知して拒否 |
| `clip` | 符号を保持して $|\gamma_i|$ を下限 $g_{\text{floor}} = \max(\text{GAIN\_FLOOR},\; \max|\gamma| / \text{max\_condition})$ でクリップした $\gamma_{\text{clip}}$ を用い $A^\top = R \mathrm{diag}(1/\gamma_{\text{clip}})$ | 簡易な条件数制限クリップ。クリップされた座標では厳密な $B A = I_k$ から微小にずれる |
| `exact` | $A^\top = R \mathrm{diag}(1 / \mathrm{safe\_gain}(\gamma))$ | 従来の生逆数補正。$|\gamma_i| < \text{GAIN\_FLOOR}$（`1e-12`）の要素があれば `refuse_not_exact` で拒否 |

定数ベクトル注入（`operation="inject"`）では $B y$ 項が存在しないため、線形性を保つ専用関数 `post_norm_inject_factors` を使用します。`ridge` / `clip` では $|\gamma_i|$ を $\max|\gamma| / \text{max\_condition}$ でクリップし、`ridge` では $|\gamma_i| < 10^{-12}$ の死座標を 0 にして無補償ドリフトを防ぎます。

### 条件数上限と作用素診断

既定の条件数上限 `DEFAULT_POSTNORM_MAX_CONDITION = 100.0` は入力側ゲイン補正の `input_gain.GAIN_CONDITION_LIMIT = 100.0` と整合しています。

```python
delta_ridge = ridge_factor * rms
delta_cond = (largest / max_cond) if max_cond is not None else 0.0
delta = max(delta_ridge, delta_cond)
```

- `output_gain_read`: 各層の最小・最大絶対値、RMS、生条件数、採用 $\delta$、実効増幅率、`condition_capped` を算出して記録します。
- `post_norm_operator_metrics`: 作用素ノルム $\|A\|_2$、oblique 射影ノルム $\|A B\|_2$、および残差 $\max |B A - R R^\top|$ を `float64` で計測します。
- 非有限値（NaN / Inf）や全要素が `GAIN_FLOOR` 未満のゲインは全モードで拒否します。

### Full-sequence Teacher-Forced Divergence Gate（`teacher_forced_kl`）

1 トークン目の KL は後続トークン列での崩壊や能力劣化を見逃しやすいため、ベースモデルが無害プロンプトに対して貪欲生成した継続トークン列上で、全継続トークン平均の $\mathrm{KL}(p_{\text{base}} \| p_{\text{edited}})$（nats/token）を `float64` で算出します。

- ベースモデルの継続トークンと対数確率（`base_teacher_forced_logprobs`）は探索開始時に 1 回のみ計算して CPU へキャッシュし、各トライアルでは編集後モデルの 1 回のフォワードパスのみで評価します。
- マスク済みロジット由来の $p = 0$ での $0 \cdot (-\infty)$ をゼロ回避し、微小な浮動小数点負ドリフトを `clamp_min(0.0)` で抑えます。
- Post-norm モデルでは `configs/edit/default.yaml` の `post_norm.tf_divergence_gate`（既定 `0.06` nats/token）が自動的に強度探索のハードゲートとして有効化されます（`--no-tf-divergence-gate` で無効化可能）。Pre-norm モデルでは明示指定しない限り無効です。

## 主要オプション・設定

`configs/edit/default.yaml` の `post_norm` ブロックおよび `ablator edit` CLI オプションで制御します（CLI 引数が設定ファイルを上書きします）。

| CLI オプション | `configs/edit/default.yaml` キー | 既定値 | 説明 |
|---|---|---|---|
| `--post-norm-gain-mode` | `post_norm.gain_mode` | `ridge` | 出力 post-norm 補正モード（`ridge` / `clip` / `exact`） |
| `--post-norm-ridge-factor` | `post_norm.ridge_factor` | `0.1` | `ridge` モードの正則化係数（$\delta \ge \text{factor} \cdot \mathrm{rms}(\gamma)$） |
| `--post-norm-max-condition` | `post_norm.max_condition` | `100.0` | `ridge` / `clip` モードで課す最大実効条件数上限 |
| `--tf-divergence-gate` | `post_norm.tf_divergence_gate` | `0.06`（post-norm 時自動有効） | フルシーケンス teacher-forced KL の上限（nats/token） |
| `--no-tf-divergence-gate` | なし | `False` | post-norm モデルでも TF divergence gate を明示無効化 |
| `--tf-divergence-prompts` | `post_norm.tf_divergence_prompts` | `32` | TF divergence gate で評価する無害プロンプト数 |
| `--tf-divergence-max-new-tokens` | `post_norm.tf_divergence_max_new_tokens` | `32` | ベース継続生成の最大トークン数 |

## 対応ソースファイル

- `src/ablator/edit/weights.py`
- `src/ablator/edit/input_gain.py`
- `src/ablator/evaluate/divergence.py`
- `src/ablator/edit/search.py`
- `configs/edit/default.yaml`

## 関連ページ

- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [KL 予算付き強度探索・台形カーネル・加重選択スコア](strength-search.md)
- [対応モデル・アーキテクチャ一覧](../inference/model-support.md)
- [edit 設定（configs/edit/default.yaml）](../settings/edit-config.md)
