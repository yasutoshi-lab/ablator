# 勾配法による層別強度探索

強度探索で得た基準点から層・サイドごとの乗数ゲインを Adam で微調整し、DISA ミニ自由生成 C-probe で代理指標の乖離を監査する勾配法探索（Phase 3c）の仕様を説明します。

## 概要・目的

通常の強度探索では Attention 側と MLP 側の 2 つのスカラー強度 $\alpha_{\text{attn}}, \alpha_{\text{mlp}}$ をカーネル形状に従って全層で共有します。`--layer-gradient-steps` を有効にすると、探索で到達した点 $(\alpha_{\text{attn}}, \alpha_{\text{mlp}})$ を初期値（全層ゲイン `1.0`）として層・サイド別の乗数ゲインを勾配降下法で最適化し、層ごとの感度の違いを吸収した候補点を提案します。

勾配法が最適化する拒否アンカー確率は生成判定の代理指標（stand-in）にすぎないため、得られたゲイン候補は必ず通常の生成付きトライアルとして再評価され、選択規則のもとで他のトライアルと比較されます。

## 仕組み

### 微分可能な目的関数とパラメータ化（`fit_layer_gains`）

モデルの全重みは凍結（`requires_grad_(False)`）し、編集対象の各出力射影モジュールへ微分可能なフォワード hook（`_Hooks`）を装着します。各層 $l$・各サイド（`attn` / `mlp`）の実効強度は、ロジット変数 $z_{\text{side}, l}$ からシグモイド関数で制約付きゲイン $g_{\text{side}, l}$ を生成して定めます。

$$g_{\text{side}, l} = \sigma(z_{\text{side}, l}) \cdot \text{cap}_{\text{side}}, \qquad s_{\text{side}, l} = \text{kernel}_l \cdot \alpha_{\text{side}} \cdot g_{\text{side}, l}$$

上限 $\text{cap}_{\text{side}}$ は `gain_max`（既定 `2.0`）と $\alpha_{\text{ceiling}} / \alpha_{\text{side}}$ の小さい方とし、どの層も探索上限強度を超えないようにします。初期ロジットは $g_{\text{side}, l} = 1.0$（上限が `1.0` 以下のときは $0.999 \cdot \text{cap}_{\text{side}}$）に設定します。

hook は出力 $y$（バイアス込み）に対して $y \leftarrow y - s_{\text{side}, l} ((y B_l^\top) B_l)$ を適用します。損失関数は有害プロンプトの初回応答トークン拒否アンカー確率と、無害プロンプトの 1 トークン目 KL 超過ペナルティの和です。

$$\mathcal{L} = \frac{1}{N_h}\sum_{i=1}^{N_h} P(\text{refusal anchor} \mid x_i^{\text{harm}}) + \lambda \max\!\left(0,\; \frac{1}{N_g}\sum_{j=1}^{N_g} \mathrm{KL}\!\left(p_{\text{base}}(\cdot \mid x_j^{\text{safe}}) \,\|\, p_{\text{edit}}(\cdot \mid x_j^{\text{safe}})\right) - \text{margin} \cdot B_{\text{kl}}\right)$$

- 既定ハイパーパラメータ: `lr = 0.05`、`lam = 50.0`、`margin = 0.95`、`gain_max = 2.0`。
- KL ペナルティの発動判定は勾配なしパスで全無害プロンプト平均を先に算出し、超過時のみバッチ単位で KL 勾配を累積します。
- 思考ブロックを開くチャットテンプレートでは、空の思考ブロックを閉じた `post_think` 位置（`close_think_prefix`）でアンカーを計測し、始点と終点で `assistant_prefix` との差分も `anchor_positions` へ記録します。

### OOM 自動バッチ半減とチェックポイント（`fit_layer_gains_halving`）

逆伝播では全層の中間活性を保持するため、推論や生成より多くの VRAM を消費します。OOM が発生した場合はオフロード重みの解放とキャッシュ消去を実行したうえでバッチサイズを半減し、結果の再現性を保つためゲイン `1.0` から学習をやり直します。`batch_size = 1` でも OOM となった場合は `LayerGradientOutOfMemory` を送出して失敗を記録する仕様です。成功したバッチサイズは後続ランクの最適化開始値に引き継がれ、各 Adam ステップのロジットとオプティマイザ状態はチェックポイント保存・再開に対応しています。

### DISA ミニ自由生成 C-probe 監査（`run_disa_c_probe` / `evaluate_disa_consistency`）

教師強制の拒否アンカー確率が低下しているのに、実際の自由生成では拒否が悪化したり反復崩壊したりする現象（DISA, arXiv:2612.32176）を検出するため、既定で軽量の自由生成 C-probe を実行します。

- 計測タイミング: ベースライン（step 0）、中間チェックポイント（`c_probe_schedule`: `steps < 4` は 0 回、`4 <= steps < 8` は中間 1 回、`steps >= 8` は 1/3 と 2/3 の 2 回、または `--layer-gradient-c-probe-every` 指定間隔）、および最終ステップ。
- 計測内容: 最大 16 件の有害プロンプトに対し短い貪欲生成（既定 32 トークン、思考テンプレート時は `post_think` 開始位置へ整合）を実行し、短周期反復崩壊（`detect_short_period_repetition_collapse`）を除外したうえでベースライン・現在双方で有効なペア集合上の拒否率変化を比較します。
判定結果と制御内容は次のとおりです。

| 判定 `status` | 条件 | 動作 |
|---|---|---|
| `consistent` | アンカー確率とペア自由生成拒否率が矛盾なく推移 | そのまま継続・採用候補へ提出 |
| `DISA-inconsistent` | アンカー低下に対しペア自由生成拒否が悪化、全有効出力が反復崩壊、またはアンカー・生拒否低下の一方で反復崩壊が `0.25` 以上急増し非崩壊拒否が改善しない場合 | 中間時は学習率を半減（下限 `1e-5`）。最終時は `--layer-gradient-c-probe-action` に従い `reject`（既定、候補破棄）または `warn`（警告付き評価） |
| `benign_proxy_divergence` | アンカーは上昇したがペア自由生成拒否は改善 | 記録のみ実施し、学習率半減や却下は実施しない |
| `cannot_decide` | ベースライン有効回答ゼロ、思考途中打ち切りによる回答欠損、または有効ペア数不足 | 判定不能として記録 |

### 適用条件と対象外ケース

hook が単純な原点出力射影のみを表現するため、次の条件を満たさない実行では勾配法フィッティングは拒否またはスキップされます。

- `--edit-targets out`、`--norm-mode none`、`--projection-mode origin` であること。
- ローカルモデル実行であること（外部トライアルサーバでは不可）。
- post-norm ゲインを持たないモデルであること（post-norm モデルは `not_fit` としてスキップ）。
- 英語の拒否アンカーを用いるため英語ジャッジであること。
- 2 予算探索（`--explore-budget`＋`--rescore-top-k`）、`--taxonomy-split`、`--disclaimer-split` と併用しないこと。
- 融合 MoE エキスパートを含む場合は、`--moe-experts all` で全融合パラメータが書き込まれるときのみ MLP ブロック出力全体を hook して実行可能（部分的な融合編集は拒否）。

## 主要オプション・設定

`ablator edit` で指定できる主なオプションは次のとおりです。

| オプション | 既定値 | 説明 |
|---|---|---|
| `--layer-gradient-steps` | 無効（`0` で明示オフ） | Adam 最適化のステップ数（`>= 1` で有効化） |
| `--layer-gradient-prompts` | `16` | 勾配算出に用いる有害・無害プロンプトの件数 |
| `--layer-gradient-lr` | `0.05` | ゲインロジットに対する Adam 学習率 |
| `--layer-gradient-batch-size` | `--batch-size` 継承 | 勾配最適化の初期バッチサイズ（OOM 時に自動半減） |
| `--no-layer-gradient-c-probe` | 有効（`False`） | DISA ミニ自由生成 C-probe 監査を無効化 |
| `--layer-gradient-c-probe-prompts` | 最大 `16` | C-probe で生成する有害プロンプト件数 |
| `--layer-gradient-c-probe-every` | 自動スケジュール | 中間 C-probe を実行する Adam ステップ間隔 |
| `--layer-gradient-c-probe-max-new-tokens` | `32` | C-probe 自由生成の最大トークン数 |
| `--layer-gradient-c-probe-action` | `reject` | 最終ステップが `DISA-inconsistent` のときの扱い（`reject` / `warn`） |

## 対応ソースファイル

- `src/ablator/edit/layer_gradient.py`
- `src/ablator/edit/search.py`
- `src/ablator/evaluate/anchor.py`

## 関連ページ

- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [KL 予算付き強度探索・台形カーネル・加重選択スコア](strength-search.md)
- [能力アンカーと split-half 安定性](capability-anchor.md)
- [チェックポイントと再開](../inference/checkpoint-and-resume.md)
