# WRDO（KL 正則化 GRPO-IS）

プロンプトごとの正規化拒否方向バンクに対して層共有のスカラー重みを KL 正則化付き GRPO-IS で最適化し、ランク 1 射影のまま拒否除去と能力保持を両立する WRDO の実装仕様を説明します。

## 概要・目的

単純な平均差（DoM）はすべての有害プロンプトを等重みで平均するため、拒否表現の偏りや特定プロンプト由来のノイズにより、ランク 1 射影では高い除去性能と低い KL を両立しにくい場合があります。

WRDO（Weighted Refusal Direction Optimization, arXiv:2610.29555）は、有害プロンプトごとの個別方向 $r_i^{(l)}$ を集めた方向バンク上で、全層共通のプロンプト重み $w \in \mathbb{R}^N$ を強化学習（KL 正則化 GRPO-IS）により最適化します。得られる合成方向は各層でランク 1 の単位ベクトルとなるため、通常の重み射影と同様に推論時オーバーヘッドゼロで適用できます。

## 仕組み

### プロンプト方向バンクの構築と合成（`direction.py`）

1. バンク構築（`build_prompt_direction_bank`）: `prompts` 指定時は前後空白除去ベースで重複有害プロンプトを除外したうえで、全層 $l$ にわたり各有害プロンプトの個別単位方向を `float64` で算出します。
   $$r_i^{(l)} = \frac{h_i^{(l)} - \mu_{\text{safe}}^{(l)}}{\|h_i^{(l)} - \mu_{\text{safe}}^{(l)}\|_2}$$
   再現性記録のため、`float32` CPU バンクの SHA-256 ダイジェスト（`bank_hash`）と一様初期重み $w_i = 1/N$ を返します。
2. 層共有重み合成（`synthesize_weighted_directions`）: 重みベクトル $w \in \mathbb{R}^N$ から各層の単位方向を `float64` で合成します。
   $$\tilde{r}^{(l)}(w) = \frac{\sum_{i=1}^N w_i r_i^{(l)}}{\left\|\sum_{i=1}^N w_i r_i^{(l)}\right\|_2}$$

### KL 正則化 GRPO-IS 最適化（`optimize_wrdo_grpo_is`）

方策平均 $\mu \in \mathbb{R}^N$ を一様重み $1/N$（`float64`）で初期化し、各ステップでガウス分布 $\mathcal{N}(\mu, \sigma^2 I)$ から `group_size` 個（既定 `8`）の重み候補 $w_g$ をサンプリングします。

1. 報酬と KL ペナルティの評価: 各候補から合成した方向 $\tilde{r}(w_g)$ を `evaluate_fn` に渡し、拒否除去報酬 $\text{reward}_g$ と無害 KL $\mathrm{KL}_g \ge 0$ を受け取って目的値を算出します。
   $$J_g = \text{reward}_g - \beta_{\text{kl}} \cdot \mathrm{KL}_g - \beta_{\text{kl}} \cdot \max(0,\; \mathrm{KL}_g - B_{\text{kl}})$$
   （第 3 項は `kl_budget` が指定された場合のみ適用されます。）
2. グループ内アドバンテージ正規化: $A_g = (J_g - \bar{J}) / (\mathrm{std}(J) + 10^{-8})$ を算出します。
3. クリップ付き重要度サンプリング更新（`_grpo_is_grad_mu`）: `is_epochs` 回（既定 `2`）にわたり、重要度比 $\rho_g = \exp(\mathrm{clamp}(\log p_\mu(w_g) - \log p_{\mu_{\text{old}}}(w_g), -20, 20))$ を計算します。クリップ領域（$A_g \ge 0$ かつ $\rho_g > 1 + \varepsilon$、または $A_g < 0$ かつ $\rho_g < 1 - \varepsilon$）ではサロゲート勾配を厳密にゼロとし、非クリップ候補のみで平均を更新します。
   $$\mu \leftarrow \mu + \eta \cdot \frac{1}{G} \sum_{g \in \text{unclipped}} \rho_g A_g \frac{w_g - \mu}{\sigma^2}$$
4. 最良候補と実行可能性: `kl_budget` を満たす候補のうち最大目的値の重み・方向を保持します。1 件も `kl_budget` を満たさなかった場合は最終平均 $\mu$ で再評価し、`feasible: False` を明示記録します。

### 安全性ガード（能力崩壊・交差ジャッジ過学習の防止）

- KL 正則化の強制: `optimize_wrdo_grpo_is` は `beta_kl > 0` を必須とします。また、無正則化 CMA-ES による非単調な能力崩壊を防ぐため、`cma_es_kl_gate_check` は正の `beta_kl` または正の `kl_budget` がない設定を拒否します。
- 最適化ジャッジと評価ジャッジの分離（`validate_wrdo_judge_separation`）: `opt_judge_id`（既定 `"wildguard"`）と `eval_judge_id`（既定 `"independent_classifier"`）が空文字列または大文字小文字無視で同一の場合は、交差ジャッジ過学習を防ぐため `ValueError` を送出します。

## 主要オプション・設定

WRDO 最適化本体はライブラリ API として提供されています。`ablator edit` パーサには以下のオプションが定義されていますが、現行の `cmd_edit` では `--wrdo` が未接続のため、通常の強度探索を誤実行して `wrdo=true` と記録することを防ぐ目的で fail-closed 拒否されます。

| API・オプション | 既定値 | 説明 |
|---|---|---|
| `build_prompt_direction_bank(harmful_states, harmless_states, prompts=...)` | 必須引数 | 重複除外済みプロンプト方向バンク `(N, L, d)` と SHA-256 を構築 |
| `synthesize_weighted_directions(bank, weights)` | 必須引数 | 層共有重みから各層の単位方向 `(L, d)` を合成 |
| `optimize_wrdo_grpo_is(bank, evaluate_fn, ...)` | 必須引数 | KL 正則化 GRPO-IS により最適重みと合成方向を探索 |
| `beta_kl`（CLI: `--wrdo-beta-kl`） | `1000.0` | KL 正則化係数 $\beta_{\text{kl}} > 0$ |
| `steps` / `group_size` / `sigma` / `lr` | `20` / `8` / `0.05` / `0.1` | GRPO-IS のステップ数・グループサイズ・探索標準偏差・学習率 |
| `clip_eps` / `is_epochs` / `kl_budget` | `0.2` / `2` / `None` | IS クリップ幅・反復回数・任意の KL 上限ゲート |
| `opt_judge_id` / `eval_judge_id`（CLI: `--wrdo-opt-judge` / `--wrdo-eval-judge`） | `wildguard` / `independent_classifier` | 最適化用と最終評価用のジャッジ識別子（一致時は拒否） |

## 対応ソースファイル

- `src/ablator/edit/wrdo.py`
- `src/ablator/extract/direction.py`
- `src/ablator/cli.py`

## 関連ページ

- [拒否方向推定](direction-estimators.md)
- [KL 予算付き強度探索・台形カーネル・加重選択スコア](strength-search.md)
- [勾配法による層別強度探索](layer-gradient.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
