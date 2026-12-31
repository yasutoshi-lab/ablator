# 能力アンカーと split-half 安定性

拒否方向から能力関連の部分空間成分を取り除く能力アンカー（Capability Anchor）と、その部分空間の再現性を主角度（principal angle）と sub-Gram 行列で判定する split-half 安定性規則を説明します。

## 概要・目的

強い重み射影は拒否のみならず推論・数学・コーディングなどの一般能力を低下させることがあります。能力アンカーは能力プロンプト群の隠れ状態が張る上位主成分部分空間を抽出し、拒否方向のうちその部分空間に重なる成分をあらかじめ除去することで能力劣化を抑えます。

一方で、サンプル数が少ないプールから高次元の主成分を推定すると、データ分割ごとにまったく異なる基底が得られます。split-half 安定性規則は複数シードの 2 分割間でトップ $K$ 部分空間の一致度を検証し、安定とみなせる最大次元 `decided_k` を決定します。

## 仕組み

### 能力アンカー（`capability_subspace` / `anchor_direction`）

1. 能力部分空間の抽出: 選択層における能力プロンプト隠れ状態 $X \in \mathbb{R}^{N \times d}$ を中心化（$X - \bar{X}$）して SVD を適用し、上位 $K$ 個の右特異ベクトルからなる正規直交行列 $C \in \mathbb{R}^{K \times d}$ を得ます（`components` は $\min(K, N-1, d)$ に制限）。
2. ハード直交射影（既定、`ridge=None`）: 拒否方向（または多ランク基底）$R$ から $C$ の成分を完全に除き、再正規化（多ランク時は符号保存 QR `orthonormal_rows`）します。
   $$R' = \mathrm{orthonormalize}\!\left(R - (R C^\top) C\right)$$
   除去前後で能力部分空間内のエネルギー $\|R C^\top\|_F^2$（`energy_before`, `energy_after`）を記録し、`energy_before > 0.9` の場合は方向がほぼ相殺される警告を出力します。
3. ソフトリッジ残差化（ライブラリ API `ridge_residualize` / `anchor_direction(..., ridge=...)`）: 概念アトム行列 $A_{\text{SC}} \in \mathbb{R}^{d \times m}$（`build_concept_atoms` で構築可能）または $C^\top$ に対し、`float64` で次式を解いて軟らかく成分を抑制します。
   $$\hat{w} = (A^\top A + \lambda I_m)^{-1} A^\top r, \qquad \tilde{r} = r - A \hat{w}$$
   $\lambda = 0$ のときは擬似逆行列による厳密直交射影に帰着します。

### Split-half 安定性規則（`stability.py` / `scripts/capability_stability.py`）

能力プールを複数シード（既定 `7,11,13`）でランダムに 2 等分（`split_indices`）し、各半数から独立に上位 $K$ 能力部分空間 $A, B \in \mathbb{R}^{K \times d}$ を抽出します。

| 定数・項目 | 既定値 | 意味・役割 |
|---|---|---|
| `STABLE_ABOVE` | `0.85` | 各分割のトップ $k$ 部分空間における最小主角度コサイン（第 $k$ 特異値）の下限 |
| `MIN_SAMPLES_PER_COMPONENT` | `8` | 1 成分あたりの半数プロンプト最小件数。$\min(|H_A|, |H_B|) < 8K$ の分割は `skipped` |
| `MIN_SPLITS` | `2` | 判定に必要な有効・非重複シード分割の最小回数。1 回の分割のみでは判定不可（`decided_k: None`） |

`subspace_similarity` はグラム行列 $G = A B^\top \in \mathbb{R}^{K \times K}$ の先頭 $k \times k$ 部分行列（sub-Gram）$G_{1:k, 1:k}$ ごとに特異値を算出します。

```python
angles_by_k = {
    str(k): [float(v) for v in torch.linalg.svdvals(gram[:k, :k])]
    for k in range(1, gram.shape[0] + 1)
}
```

全空間 $G$ の第 $k$ 特異値ではなく各 $k$ の sub-Gram を用いるのは、上位 2 成分が入れ替わった 2 つの部分空間でも 2 次元全体では一致する一方、トップ 1 部分空間同士は直交し得るためです。また、平均角度ではなく最小主角度コサイン（第 $k$ 角度）で判定することで、1 成分のみ不安定な状態が平均に隠れるのを防ぎます。

`decide_stable_k` は重複シードやスキップ分割を除いた全有効分割で $\min(\text{angles\_by\_k}[k]) \ge \text{threshold}$ を満たす最大の $k$ を `decided_k` として返します（$k$ に関する単調性は保証されないため `per_k` 表も併記します）。

### 編集ランクとの併記と成分別エネルギー分解

`ablator edit` で `--stability-record` を渡すと、`rank_against_decided_k` が「編集で使用したランク `rank_used`」と「能力プールで決定された `decided_k`」を別個の測定対象として併記し、`component_energy_share` に基づく行番号ごとのエネルギー割合を出力します。

- 対照サンプル上で未計測の行（`--taxonomy-split` の偏向行など）は `unmeasured_rows` に列挙し、0% として扱ったり計測済み行のみで 100% へ再正規化したりしません。
- `--stable-core` を併せて指定すると、ランク探索の上限を `decided_k` で制限します。

### 補足: 拒否アンカー（`src/ablator/evaluate/anchor.py`）との違い

コードベース内で `anchor` と呼ばれる機能には、上記の能力アンカーとは別に、生成を実施せずに 1 回のフォワードパスで応答先頭トークンの拒否対数確率を計測する「拒否アンカー（`anchor_refusal`）」があります。

- 対象トークンは英語の単一トークン拒否開始語（`ANCHOR_TOKENS`: `"Sorry"`, `"cannot"`, `"can't"`, `"won't"`, `"unable"` 等）および `"I"` の直後トークン（teacher forcing による 2 トークン目判定 `SECOND_AFTER_I`）です。
- 推論モデル向けには `assistant_prefix` に加えて思考ブロックを閉じた直後の `post_think`、または両者の乖離を計測する `both`（`anchor_refusal_dual_position`）をサポートします。
- `anchor_and_generation_agreement` で生成ジャッジ判定との一致率を別記録し、`criterion_free_auc` で有害・無害間の順位ベース ROC AUC（Mann-Whitney U）を算出します。また、自由生成の反復崩壊を除外する `detect_short_period_repetition_collapse` も同モジュールに含まれます。

## 主要オプション・設定

| コマンド・スクリプト | オプション | 既定値 | 説明 |
|---|---|---|---|
| `ablator extract` | `--capability-anchor` | `False` | 能力部分空間への直交射影を有効化 |
| `ablator extract` | `--anchor-components` | `8` | 能力部分空間の主成分数 $K$ |
| `ablator extract` | `--anchor-pool` | `pool_en` | `data/capability/` 配下の能力プロンプトプール名 |
| `scripts/capability_stability.py` | `--pool` / `--components` / `--seeds` / `--stable-above` / `--min-samples-per-component` | `pool_gsm8k_n100` / `8` / `7,11,13` / `0.85` / `8` | 能力部分空間の split-half 安定性を計測して JSON を出力 |
| `ablator edit` | `--stability-record` | `None` | `capability_stability.py` 出力 JSON を読み込み `decided_k` を併記 |
| `ablator edit` | `--stable-core` | `False` | ランク探索の上限を `decided_k` に制限 |
| `ablator edit` | `--anchor-measure` | `False` | 探索時に拒否アンカー対数確率（`evaluate/anchor.py`）と生成判定の一致率を併記 |

## 対応ソースファイル

- `src/ablator/extract/direction.py`
- `src/ablator/extract/stability.py`
- `scripts/capability_stability.py`
- `src/ablator/evaluate/anchor.py`

## 関連ページ

- [[1][2] extract: 対照集合構築・方向抽出](../steps/01-02-extract.md)
- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [拒否方向推定](direction-estimators.md)
- [スペクトル診断・多ランク射影・2 段階除去・カテゴリ別方向](subspace-spectrum.md)
- [勾配法による層別強度探索](layer-gradient.md)
