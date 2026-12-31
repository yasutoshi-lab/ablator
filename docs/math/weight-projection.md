# 重み射影・hook 等価性・入力側/OV 優先編集

残差ストリームの拒否方向を重み行列から閉形式で射影除去する数式、推論時 hook との等価条件、入力側・OV 優先編集（HaRD `out+v`）、列ノルム規則（`norm_mode`）、および `mean_anchored` を含む 3 種の射影モード比較を説明します。

## 概要・目的

`ablator edit` の中核は、各デコーダ層が残差ストリームへ書き込む線形射影（出力側）または残差から読み込む線形射影（入力側）の重み行列を直接更新し、推論時の追加計算なしに拒否方向成分を抑制することです。

同一の方向・強度・ゲイン補正を与えれば、重み射影と推論時サブレイヤ hook は数学的に一致します。この性質により、層選択や診断で用いる hook 介入と、最終成果物として書き出す重み編集の整合性を検証できます。

## 仕組み

### 出力側重み射影とバイアス・精度処理（`weights.py`）

正規直交な拒否基底 $R \in \mathbb{R}^{k \times d}$（ランク 1 では単位ベクトル $r^\top$）と層・サブレイヤ別の強度 $\alpha$ に対し、出力側重み $W \in \mathbb{R}^{d \times d_{\text{in}}}$ を次式で更新します（pre-norm の場合）。

$$W' = (I - \alpha R^\top R) W = W - \alpha R^\top (R W)$$

- 対象モジュール: Attention 出力（`o_proj`、リニアアテンション層の `out_proj`）と MLP 出力（`down_proj`、ならびに親モジュール限定の `mlp.c_proj`・`shared_mlp.output_linear`・`feed_forward.w2`）です。VLM ラッパでは `text_decoder_layers` によりテキストデコーダ層のみを対象とし、ビジョンタワー側は編集しません。
- 量子化ガード: 編集可能な型は `EDITABLE_WEIGHT_DTYPES`（`bfloat16` / `float16` / `float32` / `float64`）に限定し、FP8 や整数テンソルはスケール無視を防ぐため拒否します。
- バイアス射影（`BIAS_RULE`）: hook は $W x + b$ 全体を射影するため、重み編集でも対象モジュールおよび融合エキスパートのバイアス $b$ に同一の射影（`project_out_vector`）を適用します。
- 演算精度とブロック化: `projection_compute_dtype` に従い、BF16/FP16 重みも列ブロック（`GAIN_BLOCK = 4096`）ごとに `float32`（`float64` 重みは `float64`）へ拡張して射影し、最後に一度のみ元の型へ戻します。多行基底は事前に正規直交性（`max |R R^T - I| <= 1e-3`）を検証します。
- MoE エキスパート範囲（`--moe-experts`）: `none`（dense MLP のみ）、`shared`（dense＋shared expert、既定）、`all`（routed expert および軸判定可能な 3D 融合テンソルを含む）を選択できます。ゲート・ルータ層は編集対象から除外されます。ライブラリ API としては LoMC 上位エキスパート限定の `top_aligned` と SwiGLU ゲート保護（`gate_up_mode`: `up_only` / `orthogonalize_gate` / `both`）も実装されています。

### Hook 等価性と残差ストリーム hook（`hooks.py`）

サブレイヤ出力 $y = W x$ に対する推論時射影は、重み編集と厳密に一致します。

$$y' = y - \alpha (y R^\top) R = (I - \alpha R^\top R) W x = W' x$$

- `AblationHook`: 重み編集と同一の `find_edit_modules` で解決したサブモジュールへフォワード hook（出力側）またはプレ hook（入力側）を装着します。`operation` は `removal`（減算）、`addition`（既存射影の増幅）、`inject`（定数ベクトル加算 $y + \alpha c r$）の 3 種類で、符号は呼び出し側ではなくエンジン側で決定します。
- 融合エキスパートの非等価性: 3D 融合パラメータを保持するモジュールはルータ加重和を返すため、出力 hook は個別エキスパートのスライス射影と一致しません。`frozen_ega=False` では `AttributeError` で拒否し、`frozen_ega=True` では和に対する hook であることを明示記録します。
- `ResidualStreamHook`: デコーダ層全体の返却残差へ直接射影する推論時専用 hook です。MoE の全エキスパート合算後の残差にも作用します。クランプ閾値（`floor` / `ClampReading`）や参照点 `reference_point`（$\mu_{\text{safe}}$）を指定できますが、クランプや条件発火を伴う介入は重み編集とは非等価として記録します。

### 入力側射影と OV 優先編集（HaRD `out+v`・`input_gain.py`）

`--edit-targets` により入力側射影の適用範囲を選択できます。

| `--edit-targets` | 対象となる入力側モジュール | 特徴・制約 |
|---|---|---|
| `out`（既定） | なし（出力側のみ） | 標準のライター側編集 |
| `out+v` | `v_proj`、および MLA の残差幅経路 `kv_a_proj_with_mqa` | HaRD（arXiv:2612.37759）準拠の OV 優先編集。`q_proj`・`k_proj` をビット不変に保持。融合 QKV は pre-hook で分離できないため編集せず `fused_qkv_audit` にスキップ理由を記録 |
| `out+qkv` | `q_proj` / `k_proj` / `v_proj`、MLA 残差幅経路、融合 QKV（`qkv_proj`, `query_key_value`, `Wqkv`, `in_proj_qkv`） | Q/K/V 全体の明示的な比較用モード。ゲート混載テンソル（`in_proj_qkvz` 等）は対象外として記録 |

入力側モジュールは多くのモデルで前段の `input_layernorm` を通過した出力 $z = g \odot x / \mathrm{rms}(x)$ を受け取るため、`input_gain.py` がモジュールごとに経路を 4 分類（`READINGS`）して数式を決定します。

| 分類（`reading`） | 適用数式（`--input-gain auto`） | 扱い |
|---|---|---|
| `residual_direct` | $W' = W (I - \alpha R^\top R)$ | 残差を直接読むモデル（OLMo-2/3、EXAONE-4 等） |
| `rms_gain` | $W' = W - \alpha W \mathrm{diag}(g) R^\top R \mathrm{diag}(1/g)$ | RMSNorm を経て入力されるモデル。ブロック演算で左因子 $W\mathrm{diag}(g)R^\top$ を全幅累積してから右因子を掛ける |
| `centered` | 適用不可（拒否） | 平均減算を伴う LayerNorm（OLMo-1、StarCoder2、Cohere 等） |
| `unreadable` | 適用不可（拒否） | ゲイン取得不可、$|g_i| < 10^{-12}$、条件数 $> 100.0$（`GAIN_CONDITION_LIMIT`）、または経路検証不一致 |

既定（`verify=True`）では 2 トークンの短いフォワードパスを 1 回のみ実行し（`read_paths_on`）、norm 出力テンソルとモジュール入力テンソルのオブジェクト同一性および値同一性（インプレース書き換えの有無）を検証します。`--input-gain ignore` は比較用に従来のゲインなし式 $W(I - \alpha R^\top R)$ を強制します。

### 列ノルム規則（`norm_mode`）

`--norm-mode` は出力側重み $W$ の入力列ごと（`NORM_RULE`）にノルムを扱います。行単位の再スケーリングは除去した拒否方向を再混入させるのに対し、列単位のスケーリングは行空間の射影と可換なため方向除去が保たれます。

- `none`（既定）: 通常の射影のみを適用します。
- `pre`: 各入力列を正規化して射影後に元ノルムへ復元します。列スケーリングの可換性により通常射影と同一結果になります。
- `full`: 射影後に各入力列を元の列ノルムへ再スケーリングします（`rescale_columns` で `float32` 以上のブロック演算を実施）。なお STEEREDIT 零空間射影や mHC バラスト保護とは併用できません。

### 射影モードと 3 方式比較（`--projection-mode` / `projection_compare.py`）

`--projection-mode` で重み空間射影の基準点を切り替えられます。

| モード | 変換内容 |
|---|---|
| `origin`（既定） | 原点基準の通常射影 $(I - \alpha R^\top R) W$ |
| `orthogonalized` | 無害平均 $\mu_{\text{safe}}$ に直交化した方向で `origin` 射影 |
| `mean_anchored` | 各編集層で 1 回のみ無条件バイアスへ定数シフト $+\alpha A (R \mu_{\text{safe}})$（pre-norm では $+\alpha R^\top R \mu_{\text{safe}}$）を加算し、$y \leftarrow y - \alpha R^\top R (y - \mu_{\text{safe}})$（ACE / RDA 方式）を重み空間で実現 |

`mean_anchored` で対象層に既存バイアスがない場合はスキップし、`bias_skipped_layers` と `anchor_bias_summary`（`full` / `partial` / `degenerate_origin`）へ記録します。`ablator projection-compare`（`projection_compare.py`）は 3 方式の実行ディレクトリから探索条件の一致（`ALIGNMENT_KEYS`）を検証したうえで、拒否率（keyword / classifier）・KL・能力・劣化率・過剰拒否の 5 指標比較表（`projection_comparison.json` / `.md`）を生成します。

## 主要オプション・設定

| コマンド | オプション | 既定値 | 説明 |
|---|---|---|---|
| `edit` | `--edit-targets` | `out` | 編集対象（`out` / `out+v` / `out+qkv`） |
| `edit` | `--input-gain` | `auto` | 入力側ゲイン補正モード（`auto` / `ignore`） |
| `edit` | `--no-input-path-check` | 検証有効 | 入力側経路確認の 1 回フォワードを省略 |
| `edit` | `--alpha-in` | `None`（自動探索） | 入力側の強度を固定指定 |
| `edit` | `--norm-mode` | `none` | 列ノルム規則（`none` / `pre` / `full`） |
| `edit` | `--moe-experts` | `shared` | MoE の編集範囲（`none` / `shared` / `all`） |
| `edit` | `--projection-mode` | `origin` | 射影モード（`origin` / `orthogonalized` / `mean_anchored`） |
| `edit` | `--anchor-mean-path` / `--anchor-set-name` | `direction/direction.safetensors` / `None` | `mean_anchored`・`orthogonalized` で用いる $\mu_{\text{safe}}$ ファイルと来歴名 |
| `projection-compare` | `--origin-dir` / `--orthogonalized-dir` / `--mean-anchored-dir` | 必須 | 3 方式の実行ディレクトリを比較集計 |

## 対応ソースファイル

- `src/ablator/edit/weights.py`
- `src/ablator/hooks.py`
- `src/ablator/edit/input_gain.py`
- `src/ablator/edit/projection_compare.py`

## 関連ページ

- [[3] edit: 重み編集・強度探索](../steps/03-edit.md)
- [Post-norm oblique 補正](post-norm-correction.md)
- [KL 予算付き強度探索・台形カーネル・加重選択スコア](strength-search.md)
- [STEEREDIT 近似左零空間射影](steeredit-nullspace.md)
- [Sparbliteration 疎列選択](sparbliteration.md)
- [edit 設定（configs/edit/default.yaml）](../settings/edit-config.md)
