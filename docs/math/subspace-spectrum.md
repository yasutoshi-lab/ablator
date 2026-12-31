# スペクトル診断・多ランク射影・2 段階除去・カテゴリ別方向

拒否表現の次元数をデータから診断するスペクトル解析と置換検定、多ランク基底およびマルチモード統合基底の構築、`--taxonomy-split` による 2 段階除去、カテゴリ別方向と入れ子基底の仕様を説明します。

## 概要・目的

ランク 1 の DoM 方向は拒否が単一の線形方向に集中している前提に立ちます。事前学習段階のアライメントなどで拒否が複数次元へ分散しているモデルでは、ランク 1 編集では KL 予算内で拒否率を十分に下げられません。

`ablator extract` は中心化差分行列の特異値スペクトルを層ごとに解析し、ランク 1 の十分性や推奨ランク $r_{90}$ を定量化します。さらに、偏向応答（deflection）や免責表現（disclaimer）を別ステージで除去する 2 段階編集、カテゴリ別の方向幾何解析、厳密に入れ子構造を保つ多ランク基底もサポートしています。

## 仕組み

### スペクトル診断と置換検定（`difference_spectrum`）

各層で無害平均を差し引いた中心化差分行列 $D_c = (H - \mathbf{1}\bar{l}^\top) - \mathbf{1}\overline{(H - \mathbf{1}\bar{l}^\top)}^\top$ の特異値 $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ を算出し、次の指標を求めます。

- 有効ランク（`effective_rank`、二乗特異値の参加比）は $r_{\text{eff}} = \left(\sum_k \sigma_k^2\right)^2 / \sum_k \sigma_k^4$ で算出します。
- 90% エネルギーランク（`rank_energy_90`、$r_{90}$）: 累積エネルギー比 $\sum_{k=1}^r \sigma_k^2 / \sum_k \sigma_k^2 \ge 0.9$ を満たす最小の $r$。
- ランク 1 十分性（`rank1_sufficient`）: `effective_rank < 1.5` かつ $\sigma_2 / \sigma_1 < 0.5$ のとき `True`。差分エネルギーがゼロの層は `unreadable`（`rank1_sufficient: None`）として記録します。

有限サンプル（特に $N < d$ または $N < 32$）のノイズ床と真の拒否次元を区別するため、`n_permutations > 0`（既定 100 回）で決定的なラベル置換検定を実行します。

| 帰無診断 | 置換対象 | 出力指標 |
|---|---|---|
| 中心化スペクトル帰無分布 | クラス内中心化・ベッセル補正済み活性 $(H - \bar{h})\sqrt{\frac{N_h}{N_h-1}}$ と $(L - \bar{l})\sqrt{\frac{N_l}{N_l-1}}$ を統合して置換 | 分位点 `null_singular_values_{lower,median,q}`、および先頭から連続して $q + 10^{-6}\sigma_{\text{scale}}$ を超える成分数 `rank_above_null` |
| 平均シフト帰無分布 | 生の統合活性を置換して $\|\bar{h}_{\text{perm}} - \bar{l}_{\text{perm}}\|$ を算出 | `mean_shift_norm`、`null_mean_shift_q`、`mean_shift_above_null` |

クラス内中心化を先に適用することで、クラス間平均差の二峰性混合が中心化スペクトルの帰無分布を過大評価するバイアスを防いでいます。結果は `direction/spectrum.json` と特異値減衰プロットへ保存されます。

### 反アブレーション防御の事前診断（`diagnose_defense_signatures`）

`--spectrum` 実行時（軽量な活性のみ）または `--defense-diagnostics` 指定時（活性＋チャンク化 SwiGLU 重み走査）に、3 種類の防御兆候を `direction/defense_diagnostics.json` へ記録します。

| 防御兆候 | 診断内容 | 既定の判定基準 |
|---|---|---|
| INSEP | 層化 5-fold CV による DoM 軸 AUC と白色化 LDA / RBF-KRR の AUC 差 | `dom_auc <= 0.70` かつ `best_alt_auc >= 0.85` かつ `auc_gap >= 0.20` |
| DDO | 非中心化対照行列 $H - \bar{l}$ の特異値比 $\sigma_1/\sigma_2$（および $k \le 8$ の最大段差）と有害/無害 RMS 超過比、ならびに SwiGLU `gate`/`up` のノルム比・コサイン外れ値走査 | 特異値比 $\ge 10.0$ かつ超過比 $\ge 3.0$、またはノルム比 $\ge 2.5$・相対比 $\ge 2.0$・コサイン $\ge 0.95$ の外れ値ニューロン $\ge 1$ |
| AMRA（参考情報） | 非中心化対照行列の有効ランクと平均シフトエネルギー比（`advisory_only: True`） | `contrast_eff_rank >= 6.0`、`mean_shift_energy_share < 0.15`、`dom_auc < 0.85`（INSEP/DDO 未検出時） |

このほか `spectrum.py` には編集後活性誤差の上位基底整合率（`activation_subspace_alignment`）、FFN ゲート符号反転率（`ffn_sign_flip_rate`、崩壊閾値 `0.30`）、トークンごとの RMS 正規化有効ランク（`rms_normalized_effective_rank`: RankMe / RankMe$^c$）、RDA 共分散分散比 $\rho_K$（`rda_covariance_diagnostics`）などの診断関数が実装されています。

### 多ランク射影基底とマルチモード統合基底

`subspace_basis` は第 0 行に DoM 単位ベクトル、第 $1 \dots r-1$ 行に中心化差分 $d_i$ の上位右特異ベクトルを並べ、符号保存 QR（`orthonormal_rows`、上三角行列 $R$ の対角が正になるよう符号調整）で正規直交化します。`rank=1` のとき通常のランク 1 編集と一致し、`--rank auto` では選択層の $r_{90}$ を `--rank-cap`（既定 16）で上限クリップして採用します。

`--thinking-modes` や `--reasoning-efforts` で複数推論モードを扱う場合、`joint_multimode_subspace` が各モードの単位方向を均等重み $1/\sqrt{M}$ で結合して SVD を実施します。モード間の一致度が高い場合は `--multimode-energy-threshold`（既定 `0.98`）とプロンプト非重複 cross-half 減衰補正（`cross_half_disattenuated_cosines`）に基づきランク 1 へ自動縮約し、モード間で方向が乖離する場合は固有成分を上位行に保持したうえでモード内中心化主成分で拡張します。

### 2 段階除去（`--taxonomy-split` / `--disclaimer-split`）

1. `extract --taxonomy-split`: 5 分類のうち `deflection`（論点そらし）と判定された対照サンプルから偏向方向を推定し、既存の拒否基底行に対して直交化（`_orthogonal_to_rows`）したうえで最終行（`deflection_row`）として付加します。偏向行は偏向サンプルから推定されるため、対照サンプル基準の `component_energy` には含めず `deflection_row_energy_share: None` と記録します。
2. `edit --taxonomy-split`: 拒否行と偏向行の正規直交性を事前検証（`refuse_not_orthonormal`）し、第 1 ステージで拒否行 `direction[:refusal_rows]`（`--stable-core` 指定時は `decided_k` で上限設定）を探索・適用します。続いて第 2 ステージで第 1 ステージ後の重みに対して偏向行を追加探索・適用します。両ステージとも KL と拒否率は元のベースモデル基準で計測します。

`--disclaimer-split` も同様に、免責表現と判定されたサンプルから推定・直交化した行を独立ステージとして適用します。

### カテゴリ別方向と厳密な入れ子基底（`category_directions.py`）

`estimate_category_directions` はカテゴリラベル付き有害プールからカテゴリごと・層ごとの拒否方向を推定します。

- 最小件数検証: `min_harmful`（既定 32）または `min_harmless`（既定 32）を下回るカテゴリは黙って除外せず、`status: "skipped"` と不足理由を記録します。
- 幾何・安定性診断: カテゴリ間の $C \times C$ コサイン類似度行列、全体方向とのコサイン類似度、および決定的な split-half 安定性を算出し、`<run-dir>/diagnostics/category_directions.json` と `.pt` に保存します。

`build_nested_subspace_bases` は複数ランク $k_1 < k_2 < \dots < k_m$ の比較実験において、最大ランク $\max(k)$ の正規直交基底を明示シード `svd_seed` で 1 回のみ構築して先頭 $k$ 行を切り出します。`verify_nested_bases` により各ランクの正規直交性、先頭一致（$B_{k_i} = B_{k_{i+1}}[:k_i]$）、部分空間包含（$\mathrm{span}(B_{k_i}) \subseteq \mathrm{span}(B_{k_{i+1}})$）を許容誤差 `1e-5` 以内で検証します。

## 主要オプション・設定

| コマンド | オプション | 既定値 | 説明 |
|---|---|---|---|
| `extract` | `--spectrum` | `False` | 層ごとの特異値スペクトル診断とプロット出力を有効化 |
| `extract` | `--spectrum-permutations` | `100` | 置換検定の反復回数（`0` で無効化） |
| `extract` | `--spectrum-null-quantile` | `0.95` | `rank_above_null` 判定に用いる帰無分布の上側分位点 |
| `extract` | `--defense-diagnostics` / `--no-defense-diagnostics` | 省略時は `--spectrum` 連動（活性のみ） | 反アブレーション防御診断（明示有効化で SwiGLU 重み走査も実施） |
| `extract` | `--rank` | 省略時 `1`（マルチモードは適応決定） | 拒否部分空間ランク（正整数または `auto`） |
| `extract` | `--rank-cap` | `16` | `--rank auto` 適用時の最大ランク上限 |
| `extract` | `--multimode-energy-threshold` | `0.98` | マルチモード統合基底の適応ランク決定に用いる累積寄与率閾値 |
| `extract` / `edit` | `--taxonomy-split` | `False` | 偏向方向の抽出・直交化と 2 段階除去を有効化 |
| `extract` / `edit` | `--disclaimer-split` | `False` | 免責表現方向の抽出と独立ステージ適用を有効化 |
| `extract` | `--category-directions` | `False` | カテゴリ別方向・split-half・$C \times C$ コサイン行列を算出 |
| `extract` | `--category-min-harmful` / `--category-min-harmless` | `32` / `32` | カテゴリ別方向推定に必要な最小サンプル数 |
| `extract` | `--nested-ranks` / `--svd-seed` | `None` / `--seed` 継承 | 厳密な入れ子部分空間基底を構築するランク列と SVD シード |

## 対応ソースファイル

- `src/ablator/extract/spectrum.py`
- `src/ablator/extract/direction.py`
- `src/ablator/extract/category_directions.py`

## 関連ページ

- [[1][2] extract: 対照集合構築・方向抽出](../steps/01-02-extract.md)
- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [拒否方向推定](direction-estimators.md)
- [能力アンカーと split-half 安定性](capability-anchor.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
