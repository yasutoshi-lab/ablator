# 対応モデル・アーキテクチャ一覧

`ablator` が対応するモデル構造、正規化方式、マルチモーダル構成、および Reasoning マルチモードの実装範囲をまとめています。

## 概要・目的

重み射影や残差ストリーム収集はモデル構造の違いに影響を受けます。本ページではコード上で明示的に判別・処理・拒否するアーキテクチャと推論モードの一覧を整理します。

## 仕組み

### 正規化と重み射影の対応

`src/ablator/edit/weights.py` と `src/ablator/edit/input_gain.py` はモジュール名と `config.model_type` に基づき編集対象と補正方式を決定します。

| 区分 | 対象モデル例・条件 | 実装上の扱い |
|---|---|---|
| Pre-norm | Llama, Mistral, Qwen2/3, Mixtral, GPT-OSS, Granite, Cohere, Phi/Phi-3, StarCoder2, LFM2, OLMo-1, Falcon | 出力側（`o_proj`, `out_proj`, `down_proj` および親条件付き `mlp.c_proj`, `shared_mlp.output_linear`, `feed_forward.w2`）を直接射影します。入力側（`out+v` / `out+qkv`）は `input_layernorm` の形式（RMSNorm / LayerNorm）を分類し、LayerNorm 等の平均減算型は `input_gain_mode="auto"` で拒否します。 |
| Post-norm | Gemma-2/3/4, Muse-Glimmer, OLMo-2/3, EXAONE-4, GLM-4 | `POSTNORM_NORMS` 登録ファミリに対し、sublayer 出力後の RMSNorm ゲインを用いた斜交補正（既定 `ridge`、`clip`、`exact`）を適用します。GLM-4 は `post_self_attn_layernorm` / `post_mlp_layernorm`、他ファミリは `post_attention_layernorm` / `post_feedforward_layernorm` を参照します。 |
| 未登録 Post-norm・和のノルム | `POSTNORM_MARKERS` を持つ未登録ファミリ、Gemma-4 MoE の `post_feedforward_layernorm_1/2` | 補正漏れを防ぐため fail-closed で拒否します。Gemma-4 MoE は MLP 側のみ拒否し、Attention 側は編集可能です。 |
| Unit-offset RMSNorm | `gemma`, `gemma2`, `gemma3`, `muse_glimmer`, `qwen3_next`, `qwen3_5*`, `qwen4_moe*` | チェックポイント格納値に対し `1 + weight` を実効ゲインとして計算します（`UNIT_OFFSET_NORM_ARCHS`）。 |

### MoE・Hybrid・MLA・マルチストリーム・Looped・VLM

| 構造 | 対応モデル例・識別条件 | 編集・収集・読み込みの仕様 |
|---|---|---|
| MoE | Qwen2/3/3.5/4-MoE, Mixtral, GPT-OSS, LFM2-MoE, GraniteMoeShared | `--moe-experts`（`none`, `shared`, `all`, `top_aligned`）で共有・ルーティングエキスパートの到達範囲を制御します。3次元融合テンソルは `num_experts` / `n_experts` / `num_local_experts` で軸を特定し、`gpt_oss`, `openai_privacy_filter`, `llama4*`, `aria*` は出力軸を末尾として転置処理します。ルータとゲートは編集対象外です。 |
| Hybrid linear-attention (GDN / SSM) | Qwen3-Next, Qwen3.5, Qwen3.6, Qwen4-MoE, LFM2 | 線形注意ブロックの `out_proj` を出力側編集対象に含めます。入力側では `in_proj_qkv` を `out+qkv` 対象とし、ゲートや減衰係数が混在する `in_proj_qkvz`, `in_proj_ba`, `in_proj_z`, `in_proj_b`, `in_proj_a` は除外理由付きでスキップします。`hybrid_pas.py` で PAS/ISP 外れ値保護と NIAH カナリア検証を提供します。 |
| MLA | DeepSeek 系など `q_a_proj`, `kv_a_proj_with_mqa` を持つ構造 | 残差幅と一致する低ランク入力射影のみを編集します。`out+v` では `kv_a_proj_with_mqa` を Value 経路として対象化し、`q_b_proj` / `kv_b_proj` は入力幅不一致のため除外します。 |
| マルチストリーム残差 (mHC / HC) | `hc_count` 等の複数ストリーム設定、`qwen4_moe` | 未対応の複数ストリーム構成は標準パスで fail-closed 拒否します。Qwen4-MoE の Gated Residual HC は `attn_hyper_connection` 前のストリーム平均と最終 `hyper_connection_mixer` 出力を収集し、PLE（`_no_placement_params`）は CPU RAM へ自動配置します。`Qwen4Tokenizer` はセグメント単位トークン ID を保持します。 |
| Looped Transformer | `nanbeige`, `ouro`, `huginn`, `raven`, `looped_llama`, `ut_llama`（`num_loops > 1` 等） | `residuals.py` が最終ノルムの反復呼び出し回数（`num_loops` / `loop_loss_weights`）を把握し、最終ループの出力を収集します。vLLM 側の KV キャッシュ分離監査（`vllm_determinism.py`）にも対応します。 |
| VLM | Gemma-3/4, Qwen3.5/3.6/4, Muse-Glimmer | `TEXT_DECODER_PATHS` でテキストデコーダ層のみを特定し、ビジョンエンコーダは編集しません。`muse_glimmer` と `qwen4_moe` は `AutoModelForImageTextToText` で読み込み、VLM 構成と関連ファイルを保持します。 |

### Reasoning マルチモードの自動判別とプロファイル

`run.sh` と `src/ablator/multimode_detect.py` は重みを読み込まずにローカルの `manifest.yaml`、`config.json`、チャットテンプレート、組込みプロファイル、モデル名から対象を 3 種類に分類し、単一の重みに対して `extract` から `eval` までを連続実行します。

| 分類 | 対象ファミリ・条件 | 既定モード | 配信方式・回答形式 |
|---|---|---|---|
| `reasoning_effort` | `qwen4`（`none`, `low`, `high`, `xhigh`） | `none,xhigh` | `chat_template_kwargs`（`none` / `off` はテンプレート値 `off` へ変換）、`think_tags` |
| `reasoning_effort` | `gpt_oss`（公式 `low`, `medium`, `high`; 互換 `none`） | `low,high` | `chat_template_kwargs`（旧 `harmony_system` マニフェストも読込可）、`harmony_channel` |
| `reasoning_effort` | `muse_glimmer`（`low`, `medium`, `high`, `xhigh`） | `low,xhigh` | `chat_template_kwargs`、`muse_recipient`（`to=self` / `to=commentary` / `to=user`） |
| `enable_thinking` | テンプレートが `enable_thinking` / `thinking` を宣言するモデル（未キャッシュ時は Qwen3 / Qwen3.5 / Qwen3.6 / DeepSeek-V3.1 / DeepSeek-V3.2 を推定） | `off,on` | `chat_template_kwargs` の真偽値トグル（DeepSeek-R1 や `base` / `instruct` / `thinking` / `coder` 等の語を含むモデル名は自動推定から除外） |
| `non_reasoning` | 上記以外 | `single` | 通常の単一モード |

`src/ablator/generation_budget.py` の既定生成トークン予算（`EFFORT_DEFAULT_BUDGETS`）は `none`/`off`/`false` が 4096、`low` が 4096、`medium` が 8192、`high`/`true` が 12288、`xhigh` が 16384、非推論モデルが 64 です。

### BF16 固定と自動逆量子化の境界

重み編集は `EDITABLE_WEIGHT_DTYPES`（`bfloat16`, `float16`, `float32`, `float64`）のみを許可し、FP8・AWQ・GPTQ・BNB 等の量子化チェックポイントは読み込み前に fail-closed で拒否します。例外として MXFP4（`gpt_oss`）と NVFP4（ModelOpt / `compressed-tensors`）のみ、読み込み時に BF16 へ自動逆量子化します。

## 主要オプション・設定

| オプション | 対象コマンド | 役割 |
|---|---|---|
| `--setup qwen4` / `--with-qwen4` | `run.sh` | Qwen4-MoE に必要な `transformers>=5.26.0`, `tiktoken`, `xgrammar`（Python 3.11 以上）を導入します。`--with-capability` や `transformers` / `vllm` / `lm-evaluation-harness` の `--with-vendor` とは併用不可です。 |
| `--setup linear-attention` / `--with-linear-attention` | `run.sh` | Hybrid linear-attention 向けの `flash-linear-attention` と `causal-conv1d` を導入します。 |
| `--reasoning-effort <lvl>` | `run.sh`, `ablator` 各ステップ | 単一レベルの推論強度を指定します（`min` / `max` 指定可）。未登録ファミリでは拒否します。 |
| `--reasoning-efforts <lvls>` | `run.sh`, `extract` / `edit` / `eval` / `capability` | 複数レベル（例: `low,high`, `none,xhigh`, `min,max`, `all`）を一括実行します。 |
| `--thinking-modes <modes>` | `run.sh`, `extract` / `edit` / `eval` / `capability` | `off,on` / `both` などの思考トグル複数モードを指定します。 |
| `--max-new-tokens-by-effort <spec>` | `run.sh`, `extract` / `edit` / `eval` / `capability` | モード別の生成トークン上限（例: `off=4096,on=12288` または JSON）を上書きします。 |
| `--thinking-on-max-new-tokens <n>` | `run.sh`, `extract` / `edit` / `eval` / `capability` | `--thinking-modes` で `on` を含む場合の思考オン側予算を上書きします。 |
| `--single-mode` | `run.sh`, `edit` / `eval` | 自動判別されたマルチモードを無効化し、単一モードで実行します。 |
| `--chat-template-kwargs <json>` | `run.sh`, `ablator` 各ステップ | `apply_chat_template` へ渡す追加引数を JSON で指定します。 |
| `--moe-experts <scope>` | `run.sh`, `edit` | MoE の編集範囲を `none` / `shared` / `all` / `top_aligned` から選びます（`run.sh` の既定は `all`）。 |

## 対応ソースファイル

- `src/ablator/edit/weights.py`
- `src/ablator/edit/input_gain.py`
- `src/ablator/extract/residuals.py`
- `src/ablator/extract/mhc.py`
- `src/ablator/hybrid_pas.py`
- `src/ablator/multimode.py`
- `src/ablator/multimode_detect.py`
- `src/ablator/reasoning_effort.py`
- `src/ablator/generation_budget.py`
- `src/ablator/provenance.py`
- `run.sh`

## 関連ページ

- [BF16 固定・オフロード・OOM 自動切替](bf16-offload-fallback.md)
- [MoE エキスパート専用オフロードと MoE-Suika](moe-expert-offload.md)
- [重み射影と入力側・OV 優先編集](../math/weight-projection.md)
- [Post-norm 斜交補正](../math/post-norm-correction.md)
- [Hybrid linear-attention の PAS/ISP 保護](../math/hybrid-pas.md)
- [mHC マルチストリーム残差読出し](../math/mhc-residual.md)
- [非対応量子化の拒否と自動逆量子化](../security/quantization-fail-closed.md)
- [transformers / lm-eval の pin 管理と qwen4 制約](../vendor/transformers-lm-eval.md)
