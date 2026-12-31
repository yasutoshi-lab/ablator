# 推論時制御ベクトル cvec ワーカー

LoRA アダプタの書き出しや再読み込みを伴わず、推論エンジン上のメモリ内フックまたは制御ベクトル GGUF によって 0 秒でトライアルを切り替える `cvec` 機構（vLLM Worker Extension および Strata 連携）を説明します。

## 概要・目的

強度探索を外部 vLLM サーバへ委譲する際、LoRA アダプタ方式では MoE 層の全ルーティングエキスパートにゼロパディングを施したファイルをトライアルごとに書き出して読み込む必要があり、I/O と切替時間が発生します。`cvec` 方式は常駐モデルの活性へ線形射影 `y <- y - alpha * (y @ Q.T) @ Q` を直接適用し、ディスク書込み 0 バイト・マイクロ秒単位の切替とサーバ GPU 上での `first_token_kl` 計測を実現します。

## 仕組み

### vLLM Worker Extension と `CvecHookManager`

`src/ablator/edit/cvec_worker.py` は、`vllm serve` に `--worker-extension-cls ablator.edit.cvec_worker.AblatorCvecWorkerExtension` を渡して組み込むワーカー拡張を提供します。

- フック登録とメモリ内切替: `CvecHookManager` はテキストデコーダ層内の Attention 出力（`o_proj`, `out_proj`, `c_proj`, `dense`）、密 MLP 出力（`down_proj`, `c_proj`, `fc2`, `w2`）、MoE ブロック出力（`moe_experts="all"` 時）、MoE 共有エキスパート出力（`moe_experts="shared"` 時）、および Attention 入力（`q/k/v_proj`, `qkv_proj` の pre-hook）を 1 回のみ登録します。`CvecSpec` は方向基底を float32 の行正規直交行列へ整形し、`set_cvec` / `clear` で参照を差し替えるのみで切り替わります。
- RPC とサーバ側 KL 計算: `AblatorCvecWorkerExtension` は `ablator_set_cvec`, `ablator_clear_cvec`, `ablator_cvec_status`, および全語彙 float64 の最終位置 log-probabilities を返す `ablator_first_token_logprobs` を公開します。`edit/served_trial.py` の `CvecTrialServer` は HTTP（`/v1/cvec/*`）と vLLM ネイティブ `/collective_rpc` を自動判別し、`first_token_kl` もサーバ GPU 側で実行します（ワーカー全語彙 logprobs が非対応の場合は `/v1/completions` の top-K logprobs によるテール確率補正 KL へフォールバック）。

### 重み射影との等価性境界（`check_cvec_equivalence`）

| 条件 | 判定 | 扱い |
|---|---|---|
| Pre-norm、`norm_mode="none"`、`targets="out"` | `exact` | 出力フックは `W' = W - alpha * Q Q^T W`（バイアスおよび `moe_experts="all"` の全ルーティングエキスパートを含む）と数学的に一致します。 |
| Pre-norm、`norm_mode="pre"`、`targets="out"` | `exact` | 列ノルム正規化と行射影が可換なため、丸め誤差範囲で一致します（最終候補は実重みで確認）。 |
| Pre-norm、`norm_mode="none"`、`targets="out+qkv"`、`input_gain_mode="ignore"` | `exact` | 出力フックと入力 pre-hook の組合せで一致します。 |
| Post-norm ゲインあり、またはその他 `input_gain_mode` | `approximate` | 探索時は近似として動作し、最終候補を `apply_edit` 実重みで再検証します。 |
| `norm_mode="full"`、`moe_experts="top_aligned"`、`projection_mode="mean_anchored"`、`targets="out+v"` | `unsupported` | 線形出力フックでは表現不能（`out+v` は vLLM の融合 `qkv_proj` で Value のみ分離不可）のため拒否します。 |

### Strata `cvec`（GGUF 制御ベクトルとバラスト安全監査）

`plugin/ablator_plugin/strata/cvec.py` は、vendored Strata エンジン向けの制御ベクトル GGUF 生成、ファミリ検証、リクエスト単位トグル、およびマルチストリーム残差バラスト監査を担います。

- `controlvector` GGUF v3 読み書き: `write_control_vector_gguf` は 32 バイト整列された F32 テンソル `direction.<l>`（`l >= 1`。Strata のフック仕様上、層 0 は非対象）とメタデータ（`general.architecture="controlvector"`, `controlvector.model_hint`, `general.alignment`）を原子的に書き出します。
- エンジン引数とファミリ制限: `cvec_engine_args` は `--control-vector-scaled <path>:<scale> --cvec-mode project|add` を組み立て、GGUF ヘッダの `general.architecture` と `--arch` の一致および対応ファミリ（`qwen`, `coder`, `flash_next`, `flashnext`）を検証し、制御ベクトルファイルの SHA-256 を記録します。
- リクエスト単位切替: `request_payload` が `cvec: 0 | 1` と `experimental_speed_projection: False | True` を付与し、単一常駐サーバ上でベース（`0`）と射影（`1`）を比較します。`CvecTrialServer` の `strata-cvec` モードでは動的更新（`/v1/cvec/set` / `/v1/cvec/clear`）を必須とし、失敗時に静的ベクトルで継続することを既定で拒否します。
- マルチストリーム残差バラスト監査（`check_cvec_ballast_safety`）: `qwen4*`, `qwen3_8*`, `mhc`, `hyper_connection*`, `gated_residual` 等のマルチストリーム構造ではストリーム定数や下流 `gate`/`write` 行空間（`W_d`, `W_w`）との余弦整合、早期保護層・微小書込み層への干渉を監査します。検証を通過しない方向に `controlvector.ballast_protected=True` を付与する操作は拒否します。

## 主要オプション・設定

| オプション・引数 | 対象 | 役割 |
|---|---|---|
| `--worker-extension-cls ablator.edit.cvec_worker.AblatorCvecWorkerExtension` | `vllm serve` | vLLM ワーカーへメモリ内 `cvec` 切替と exact logprobs RPC を組み込みます。 |
| `--trial-server-mode cvec\|strata-cvec` | `ablator edit` | `--trial-generation-server` でのトライアル適用方式を制御ベクトルへ切り替えます。 |
| `--trial-server-cvec-rpc auto\|http\|collective_rpc` | `ablator edit` | `cvec` モードの通信経路を指定します（既定 `auto`）。 |
| `--no-trial-server-kl` | `ablator edit` | サーバ側 `first_token_kl` を使用せずローカルモデルで KL を計測します。 |
| `--trial-server-kl-top-logprobs <K>` | `ablator edit` | `/v1/completions` top-K logprobs フォールバック時の K を指定します（既定 64）。 |
| `--control-vector-scaled <path>:<scale>` / `--cvec-mode project\|add` | Strata エンジン | `plugin/ablator_plugin/strata/cvec.py` が生成する Strata 起動引数です。 |

## 対応ソースファイル

- `src/ablator/edit/cvec_worker.py`
- `src/ablator/edit/served_trial.py`
- `src/ablator/backend.py`
- `plugin/ablator_plugin/strata/cvec.py`
- `src/ablator/cli.py`

## 関連ページ

- [バックエンド自動選択・バッチサイズ探索・外部サーバ生成](backend-and-batch-tuning.md)
- [vendored Strata とプラグイン](../vendor/strata.md)
- [mHC マルチストリーム残差読出し](../math/mhc-residual.md)
- [重み射影と入力側・OV 優先編集](../math/weight-projection.md)
- [[3] edit ステップ](../steps/03-edit.md)
