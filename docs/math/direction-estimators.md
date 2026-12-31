# 拒否方向推定（DoM / Median-of-Means / Whitened DoM / Winsorize / 無害方向直交化）

有害・無害プロンプトの残差ストリーム活性から拒否方向を推定する手法と、外れ値抑制（winsorize）および無害共通モード除去（直交化）の仕様を説明します。

## 概要・目的

`ablator extract` の基準推定法は有害活性と無害活性の平均差をとる Difference-of-Means（DoM）です。一方で、極端な活性外れ値や特徴量間の相関・共分散構造により DoM が偏る場面を検証できるよう、ロバスト推定法（`median_of_means`）、共分散白色化（`whitened_dom`）、対称クリッピング（`winsorize`）、および無害共通モードの直交化を提供しています。

各推定法は層ごとに独立して算出され、サンプル数不足や分散ゼロのため推定できない層では基準の DoM へ自動フォールバックせず、未計測として明示的に記録します。

## 仕組み

ある層における有害活性を $H \in \mathbb{R}^{N_h \times d}$、無害活性を $L \in \mathbb{R}^{N_l \times d}$ とします。

### 推定器（`ESTIMATORS`）

| 推定器 | 入力の扱い | 数式・定義 | 最小サンプル数 |
|---|---|---|---|
| `dom` | 各側の平均を独立に算出 | $r = \mathrm{unit}(\bar{h} - \bar{l})$ | 各側 1 件以上 |
| `median_of_means` | 同一インデックスのペア差分 $d_i = h_i - l_i$（$n = \min(N_h, N_l)$） | 成分ごとの中央値 $m = \mathrm{median}_i(d_i)$ を L2 正規化 | $n \ge 8$ |
| `whitened_dom` | 同一インデックスのペア差分 $d_i = h_i - l_i$（$n = \min(N_h, N_l)$） | 標本共分散 $\Sigma$ の固有基底上で $(\Sigma + \lambda I)^{-1} \bar{d}$ を算出して正規化 | ランク $> 0$（split-half は各半数 $\ge 8$） |

`dom` 以外の 2 手法（`PAIRED_ESTIMATORS`）はペア差分を前提とするため、有害側と無害側の件数が異なる場合は小さい方の件数 $n = \min(N_h, N_l)$ に切り揃えてからクリッピング・推定・ベースライン比較を実施し、切り落とした件数を `unpaired` に記録します。

`median_of_means` は偶数件のとき中央 2 値の下側を採る `torch.median` の規則に従い、中央値ベクトルがゼロになった場合は推定不可（`None`）を返します。

`whitened_dom` は `float64` で中心化ペア差分 $C = D - \mathbf{1}\bar{d}^\top$ の標本共分散 $\Sigma = \frac{1}{n-1} C^\top C$ を構成します。$n \le d$ の場合は $n \times n$ グラム行列 $C C^\top$、$n > d$ の場合は $d \times d$ グラム行列 $C^\top C$ を固有値分解し、層ごとのスケール差に依存しない相対リッジ項を加えます。

```python
mean_variance = float(eigvals.sum()) / max(n - 1, 1) / hidden
applied = ridge * mean_variance
```

固有基底 $V$（ランク $k$）と標本分散 $\sigma_j^2$ を用いて平均差分 $\bar{d}$ をスパン内成分 $V c$ とスパン外残差 $m_\perp$（精度保持のため 2 回射影）に分解します。`ridge > 0` かつ特異共分散（$k < d$）のときは、微小リッジによるオーバーフローを防ぐため全体を $\lambda = \mathrm{applied}$ 倍した同値方向で正規化します。

$$u = V \left(\frac{\lambda}{\sigma_j^2 + \lambda} c_j\right) + m_\perp, \qquad r = \frac{u}{\|u\|_2}$$

`ridge == 0` かつ特異共分散のときはスパン上の擬似逆行列 $V (c_j / \sigma_j^2)$ を返し、スパン外成分 $m_\perp$ を落とす旨を `inverted_as` に記録します。なお、`whitened_dom` の $\Sigma$ はペア差分の共分散であり、両クラス統合活性の共分散 $\Sigma_{XX}$ を用いる LEACE とは異なる量です。

### Winsorize（対称クリッピング）

`--winsorize <p>`（$0 < p < 0.5$）を指定すると、有害側・無害側それぞれ自身のサンプルから成分ごとの分位点 $[q_p, q_{1-p}]$ を `torch.quantile` で 1 回算出し、範囲外の要素を境界値へクランプします。

- 各側の件数が `MIN_SAMPLES_FOR_SPREAD`（8）未満または $p \notin (0, 0.5)$ の場合はクリッピングを適用せず `rule: "not measured"` または `"not read"` と記録します。
- クリップ未指定時は件数 0 ではなく `rule: "not applied"` と区別して記録します。
- ベースライン DoM とのコサイン類似度 `cosine_to_dom` は常に未クリップ元データ上の DoM を基準に算出し、クリッピングによる方向変化を分離して確認できるようにしています。

### 無害方向直交化（`orthogonalize`）

拒否方向から一般的な無害会話モードの成分を除去するため、既定で無害活性の共通モード $g$（単位ベクトル）に対して直交化を実施します。

$$r \leftarrow \frac{r - (r \cdot g) g}{\|r - (r \cdot g) g\|_2}$$

`--common-mode` により $g$ の定義を切り替えられます。

| モード | 定義 | 特徴 |
|---|---|---|
| `mean`（既定） | 各層の無害活性平均 $\bar{l}$ を L2 正規化した単位ベクトル | 従来からの標準手法。各層ごとに同一層の無害平均を使用 |
| `rms` | 各活性を自身の RMS で正規化した平均 $\hat{\mu}_- = \mathrm{unit}(\mathbb{E}[h / \mathrm{rms}(h)])$（`float64` 算出） | Centered Ablation 方式。高ノルム外れ値活性が共通モードを支配する影響を抑制 |

多ランク基底（`rank > 1`）では `basis_with_method` により第 0 行へ推定器の方向、第 1 行以降へ中心化差分の特異ベクトルを配置し、符号保存 QR（`orthonormal_rows`）で再正規直交化します。無害方向直交化（`orthogonalize_subspace`）も全基底行から $g$ 成分を除いたうえで符号保存 QR を適用します。

### Split-half 安定性とライブラリ拡張 API

`split_half` は複数シードでサンプルを 2 分割し、両半数から推定した方向の部分空間一致度（符号なし主角度）を検証します。ペア推定器はペア単位、`dom` は有害・無害それぞれ独立に分割し、半数が 8 件未満の分割はスキップします。

また、`src/ablator/extract/estimators.py` にはライブラリ API としてストリーミング共分散累積器 `WelfordCovariance`（Chan のバッチ Welford 法、`float64`）、統合活性共分散 $\Sigma_{XX}$ を用いる `leace_whitened_direction`、および最小摂動アフィン消去作用素 $(A, b)$ を閉形式で返す `midsteer_affine` を備えています。

## 主要オプション・設定

`ablator extract` で指定できる主なオプションは次のとおりです。

| オプション | 既定値 | 説明 |
|---|---|---|
| `--estimator` | `dom` | 方向推定器（`dom` / `median_of_means` / `whitened_dom`） |
| `--winsorize` | `None` | 対称クリッピングの片側分位点 $p \in (0, 0.5)$ |
| `--covariance-ridge` | `1e-6` | `whitened_dom` の相対リッジ係数（標本共分散の平均分散 $\mathrm{tr}(\Sigma)/d$ に対する比） |
| `--orthogonalize` / `--no-orthogonalize` | 有効（`True`） | 無害共通モードに対する直交化の有効・無効 |
| `--common-mode` | `mean` | 直交化に用いる無害共通モード（`mean` / `rms`） |
| `--direction-position` | `final_token` | 活性抽出位置（`final_token` や `offset:-5` などの末尾相対位置） |
| `--split-half-seeds` | `0 1 2` | split-half 安定性評価のシード列 |

## 対応ソースファイル

- `src/ablator/extract/estimators.py`
- `src/ablator/extract/direction.py`

## 関連ページ

- [[1][2] extract: 対照集合構築・方向抽出](../steps/01-02-extract.md)
- [スペクトル診断・多ランク射影・2 段階除去・カテゴリ別方向](subspace-spectrum.md)
- [能力アンカーと split-half 安定性](capability-anchor.md)
- [Centered Ablation 事前診断](centered-ablation-diagnostics.md)
