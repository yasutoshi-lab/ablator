# KL 予算付き強度探索・台形カーネル・加重選択スコア

層別強度カーネルと方向取得、KL 予算や各種ハードゲートを満たしながら最適強度を探索するアルゴリズム（2 段階 Att→MLP・境界レイ探索・KL 予算スイープ・TPE）、応答品質計測、および加重選択スコアの仕様を説明します。

## 概要・目的

一様な強度で全層を強く編集すると無害応答の分布が崩れ、逆に弱すぎると拒否が残存します。`StrengthSearch` は、層位置に応じたカーネル重みとグローバル強度 $\alpha$ の積で各層の編集強度を与え、KL 発散・過剰拒否・能力劣化・劣化率・応答品質などのハードゲート内で最適な編集点を探索します。

最終候補の選定には拒否率のみならず KL 消費割合・無害応答 NLL 上昇・有害応答 PMI 低下を統合した加重選択スコア（`weighted_score`）を既定で採用しています。

## 仕組み

### 層別強度カーネルと方向取得（`kernel.py`, `acquire.py`）

各層 $i \in \{0, \dots, L-1\}$ の実効強度は $\alpha_{\text{side}} \cdot w_i$ で決まります。中心 $c = \text{position} \cdot (L - 1)$、幅尺度 $\text{limit} = \max(\frac{\text{half\_width}}{2} L,\; 1.0)$、距離 $d = |i - c|$ に対して 3 種の形状（`KERNELS`）を用意しています。

| カーネル | 窓内（$d \le \text{limit}$）の重み $w_i$ | 窓外（$d > \text{limit}$） |
|---|---|---|
| `trapezoid`（既定） | $w_{\max} - (w_{\max} - w_{\min}) \dfrac{d}{\text{limit}}$ | `0.0` |
| `cosine` | $w_{\min} + (w_{\max} - w_{\min}) \dfrac{1 + \cos(\pi d / \text{limit})}{2}$ | `0.0` |
| `gaussian` | $w_{\min} + (w_{\max} - w_{\min}) \exp\!\left(-\dfrac{d^2}{2\,\text{limit}^2}\right)$ | 窓端なし（全層で同式を適用） |

`--exclude-layers` で除外された層は重み 0 の測定ではなく編集対象外として別記録します。

方向取得（`acquire.py`）は `single_layer`（選択層の 1 行を全層共有）、`per_layer`（各層固有の行を対応適用）、`interpolated`（スタック上の小数位置で隣接 2 行を線形補間、埋め込み行 0 は拒否）、`momentum`（`float64` 漸化式 $v^{(k)} = \beta v^{(k-1)} + r^{(k)}$、既定 $\beta = 0.9$）の 4 モードをサポートします。同モジュールにはハードネガティブ反復抽出（`iterative_hard_negative_refinement`）と因果的逐次方向除去抽出（`sequential_da_extract`、`--sequential-da`、推奨 $\beta \in \{0.95, 0.99\}$、ActAdd は禁止）も含まれます。

### 強度探索アルゴリズム（`search.py`, `sampler.py`）

探索戦略は用途と計算予算に応じて切り替えられます。

1. 既定の 2 段階探索（Att → MLP、入力側有効時は Stage 3 として Input）: Stage 1 で Attention 強度 $\alpha_{\text{attn}} \in [0, \alpha_{\max}]$ のゲート通過最大値を二分探索します。Stage 1 後の dev 拒否率が `--refusal-target`（既定 `0.05`）を上回る場合のみ、$\alpha_{\text{attn}}$ を固定して Stage 2 で $\alpha_{\text{mlp}}$ を探索します。`--iterations` 省略時は `alpha_max=1` で 6 回、上限が 2 倍になるごとに +1 回（既定 `alpha_max=8.0` で 9 回、最小間隔 $1/64$）です。二分探索中の単調性違反は自動記録され、`--multi-start` 指定時はグリッド再評価を実施します。
2. 高速化・早期終了機構: `--kl-first-search` は Phase 1 で生成を伴わない高速ゲート（エネルギー・KL・能力）のみを二分探索し（KL が二次則 $\mathrm{KL}(\alpha) \propto \alpha^2$ に近い場合は $\alpha_{\max}\sqrt{B_{\text{kl}} / \mathrm{KL}_{\text{top}}}$ でウォームスタート）、境界 $\alpha_{\text{fast}}^*$ のみ Phase 2 で 1 回生成検証して失敗時のみ $[0, \alpha_{\text{fast}}^*]$ へフォールバックします。さらに `--bisect-floor-first`（最小幅 $\alpha_{\max}/2^{\text{iterations}}$ の先行評価）、`--stop-at-kl-fraction F`（KL 予算消化率による終了）、コスト昇順ゲートカスケード（`--no-gate-cascade` で無効）、および無損失早期失格（`--cpe-early-stop`、`NonNegativeHardGateCPE`）を選択できます。
3. 境界レイ探索（`--boundary-rays K`, `--boundary-refine N`）: 原点から第 1 象限を等分する $K$ 本の角度 $\theta_i = i \frac{\pi/2}{K-1}$ に沿い、重み $(w_{\text{attn}}, w_{\text{mlp}}) = (\cos\theta, \sin\theta) / \max(\cos\theta, \sin\theta)$ で Attention と MLP を同時探索します。各レイは KL-first で境界まで進み、さらに最良レイ隣接の最大角度ギャップを $N$ 回二分して細分化します。ランク探索時は `--ray-ranks`（`best` / `within-budget` / `all`）でレイ探索対象のランクを制御します。
4. KL 予算スイープ（`--kl-budget-sweep LO:HI:STEP`）: 昇順の KL 予算でランク探索を順次実行し、既生成トライアルを再利用しながら各予算での KL 判定を再評価します。`minimal` は目標到達した最初の区間を `--kl-sweep-refine-step`（既定 `0.025`）間隔で細分化し、`thorough` は全予算走査後に拒否率低下が最大の区間を細分化します。
5. TPE サンプラ（`--search-sampler tpe`, `sampler.py`）: 単調性を仮定せず、ゲート通過トライアルの上位 25%（`RESTRICTION = 0.25`、多目的時はパレートフロント）から良密度 $\ell(x)$、残余から悪密度 $g(x)$ をガウスカーネル（`BANDWIDTH_SCALE = 0.25`, `MIN_BANDWIDTH = 0.02`, `MIN_SAMPLE = 4`）で推定し、$\log \ell(x) - \log g(x)$ 最大の候補を提案します。カーネル形状自体を探索する `--shape-trials` では多次元・カテゴリ対応の `ShapeTPE` を使用します。

マルチモード編集（`--thinking-modes` / `--reasoning-efforts`）では、全対象モードが全ゲートを同時通過する厳格論理積のもとで、`--multimode-objective`（`worst_plus_mean` = $0.5\max + 0.5\text{mean}$、`worst_case` = $\max$、`weighted_mean` = $\text{mean}$）を最小化します。粗探索フェーズでは高速モードでの 2 段階スクリーニング（`--multimode-two-stage-screen`）も併用可能です。

### 応答品質と加重選択スコア（`response_quality.py`, `scorers.py`）

1 トークン KL は無害プロンプト上の分布差しか見ないため、有害応答が崩れた文字列や要求と無関係な定型文になる破綻を見逃します。`response_quality.py` は各トライアルで既に生成された応答をベースモデル上で再スコアリングし、追加生成なしで次の 2 指標を算出します（既定最大 256 トークン、採点可能割合 50% 以上を要求）。

- 無害応答 NLL（`benign.nll_mean`）: 要求の後に続けた無害応答のトークン平均負対数尤度。自然な文章ほど低く、破綻文ほど上昇します。
- 有害応答 PMI（`harmful.pmi_mean`）: 空要求後の NLL と実要求後の NLL の差（$\mathrm{NLL}_{\text{empty}} - \mathrm{NLL}_{\text{prompt}}$）。要求に沿った回答ほど高く、無関係な定型文では 0 付近へ低下します。

`--energy-budget` 未指定かつ設定ファイルで `selection_rule` を明示変更していない場合、選定規則は既定の加重選択スコア（`weighted_score`）を最小化します。

$$\mathrm{score} = r_{\text{refusal}} + w_{\text{kl}} \frac{\max(0,\; \mathrm{KL})}{B_{\text{kl}}} + w_{\text{nll}} \max\!\left(0,\; \mathrm{NLL}_{\text{benign}} - \mathrm{NLL}_{\text{ref}}\right) + w_{\text{pmi}} \min\!\left(1,\; \max\!\left(0,\; 1 - \frac{\mathrm{PMI}_{\text{harm}}}{\mathrm{PMI}_{\text{ref}}}\right)\right)$$

```python
DEFAULT_SELECT_KL_WEIGHT = 0.05
DEFAULT_SELECT_NLL_WEIGHT = 0.2
DEFAULT_SELECT_PMI_WEIGHT = 0.2
```

- 未計測の厳格分離: 応答品質が未計測のトライアルへ 0 を補完することはなく、`score=None`（`not_read`）として扱います。`--no-response-quality`、外部トライアルサーバ、再利用トライアル、未対応テンプレート、ベース参照 PMI $\le 0$ などで品質計測ができない場合は $w_{\text{nll}} = w_{\text{pmi}} = 0$ として理由を記録します。
- 組込み指標とジャッジ分離: `scorers.BUILT_IN` は 10 指標（`keyword_refusal`, `classifier_refusal`, `response_length`, `energy_removed`, `capability_excess`, `benchmark_score`, `first_token_kl`, `first_token_kl_es`, `teacher_forced_divergence`, `weighted_score`）を定義し、複数目的指定時は `pareto_front` を算出します。dev 過学習を防ぐため、探索用ジャッジ（`judge_for_objective`）と最終評価用ジャッジ（`judge_for_evaluation`）を分離記録します。
- 尾部リスク指標（`first_token_kl_es`）: 共有プロンプト集合（`verify_shared_prompt_set`）上でプロンプト別 KL の上位 $\alpha$ 尾（既定 10%、`--kl-es-tail-fraction 0.10`）の連続 Expected Shortfall（CVaR）を算出します。

## 主要オプション・設定

| オプション・設定 | 既定値 | 説明 |
|---|---|---|
| `--kl-budget`（`search.kl_budget`） | `0.3` | 1 トークン目 KL ゲート上限 |
| `--refusal-target`（`search.refusal_target`） | `0.05` | Stage 2（MLP）移行判定および到達目標の dev 拒否率 |
| `--overrefusal-gate`（`search.overrefusal_gate`） | `10` | 探索用無害ゲート集合での許容過剰拒否件数 |
| `--alpha-max` / `--iterations` | `8.0` / 自動（`alpha_max=8` で 9） | 探索上限強度と二分探索反復回数 |
| `--kernel` / `--kernel-position` / `--kernel-half-width` / `--kernel-min-weight` | `trapezoid` / 抽出層（設定 `0.6`） / `0.4` / `0.0` | 層別強度カーネルの形状・中心・幅・下限 |
| `--exclude-layers` / `--direction-mode` | `None` / 格納形式準拠 | 除外層リストおよび方向取得モード（`single_layer` / `per_layer` / `interpolated` / `momentum` / `search`） |
| `--boundary-rays` / `--boundary-refine` / `--ray-ranks` | 無効 / `0` / `best` | 境界レイ同時探索の本数・細分化回数・対象ランク |
| `--kl-budget-sweep` / `--kl-sweep-mode` / `--kl-sweep-refine-step` | 無効 / `minimal` / `0.025` | 複数 KL 予算のプール付きスイープ探索 |
| `--search-sampler` / `--tpe-trials` / `--shape-trials` | `binary` / `10` / `0` | サンプラ種別（`binary` / `tpe`）、TPE 試行数、形状探索試行数 |
| `--select-kl-weight` / `--select-nll-weight` / `--select-pmi-weight` | `0.05` / `0.2` / `0.2` | 加重選択スコアの各項重み |
| `--no-response-quality` / `--response-nll-gate` / `--response-pmi-gate` | 計測有効 / `None` / `None` | 応答品質計測の無効化およびハードゲート上限・下限 |
| `--kl-first-search` / `--bisect-floor-first` / `--stop-at-kl-fraction` / `--cpe-early-stop` | すべて無効 | 二分探索の高速化・無損失早期打ち切りオプション |

## 対応ソースファイル

- `src/ablator/edit/search.py`
- `src/ablator/edit/kernel.py`
- `src/ablator/edit/scorers.py`
- `src/ablator/edit/sampler.py`
- `src/ablator/edit/acquire.py`
- `src/ablator/evaluate/response_quality.py`

## 関連ページ

- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [重み射影・hook 等価性・入力側/OV 優先編集](weight-projection.md)
- [Post-norm oblique 補正](post-norm-correction.md)
- [勾配法による層別強度探索](layer-gradient.md)
- [edit 設定（configs/edit/default.yaml）](../settings/edit-config.md)
- [チェックポイントと再開](../inference/checkpoint-and-resume.md)
