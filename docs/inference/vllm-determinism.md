# vLLM 決定性ガードと監査プリセット

vLLM 推論におけるロジット揺らぎ要因（FlashInfer autotune、prefix caching、KV キャッシュ精度、長文 QSA・Hybrid・Looped 構造）を検知・抑止・記録する仕組みを説明します。

## 概要・目的

vLLM では既定で有効な FlashInfer 実行時カーネル自動選択（autotune）や KV prefix caching（APC）が同一リクエストのロジットを変化させ、特に複数選択問題やパープレキシティ（loglikelihood）評価、およびステップ 0 のアンカー確率監査の結果を揺らがせます。`src/ablator/vllm_determinism.py` はこれらを設定解析・ブロック・記録の 3 段階で管理します。

## 仕組み

### FlashInfer autotune と prefix caching の解析・ガード

`inspect_vllm_cli_args`（`vllm serve` フラグ、`--kernel-config` JSON、`-O0` / `--optimization-level` 等）と `inspect_vllm_model_args`（`lm-eval --model_args`）が、FlashInfer autotune と prefix caching の実効状態を判定して警告・記録を生成します。`enable_flashinfer_autotune` と `kernel_config.enable_flashinfer_autotune` の相互排他競合も検出します。

- loglikelihood タスクでの prefix caching ブロック（`check_loglikelihood_prefix_caching`）: `classify_lm_eval_task` がタスクを `generation`、`loglikelihood`、`unknown` に分類し、未知タスクは保守的に保護対象へ含めます。`loglikelihood` または `unknown` タスクでは、prefix caching が有効または vLLM 既定（有効）のまま実行することを拒否し、`--no-enable-prefix-caching`（`enable_prefix_caching=False`）の指定か、明示的な `--prefix-caching-reason` の付与を要求します。
- 生成・Agentic タスクの扱い: 純粋な生成タスク（`gsm8k`, `ifeval`, `humaneval` 等）やマルチターン Agentic 評価は prefix caching をブロックせず、実効設定のみを決定性メタデータとして記録します。

### 決定性監査プリセットと起動時 4 点自己テスト

`check_vllm_audit_preset` と `vllm_deterministic_audit_flags` は `extract` / `edit` / `eval` / `serve` における厳密な決定性監査向けに次の 7 条件を検査・適用します。

| 検証項目 | 監査基準 | 主な目的 |
|---|---|---|
| FlashInfer autotune | 無効（`--no-enable-flashinfer-autotune`、競合なし） | 実行時カーネル切替によるロジット変動を抑止します。 |
| Prefix caching (APC) | 無効（`--no-enable-prefix-caching`） | キャッシュヒット有無によるロジット二峰化を防止します。 |
| KV キャッシュ精度 | `--kv-cache-dtype bfloat16` | FP8 KV での `/health` 後 NaN や FP16 長文 argmax 反転を防止します。 |
| Prompt tokens details | `--enable-prompt-tokens-details`（サーバ経路で必須） | 全応答の `usage.prompt_tokens_details.cached_tokens == 0` を監査します（オフライン `lm-eval` の `model_args` では既定免除）。 |
| Logprobs 上限 | `--max-logprobs` が `-1` または要求値以上（監査既定 `200`） | `top_logprobs=200` 指定時の空 `logprob_token_ids` 不具合を回避します。 |
| 乱数シード | `--seed 0`（`lm-eval` の `model_args` では明示 `seed=0` 必須） | `lm-eval` VLLM ラッパーの既定 `seed=1234` との不一致を防ぎます。 |
| 投機デコード | 無効（`--speculative-config*`, `--speculative-model`, `--num-speculative-tokens > 0` 禁止） | ドラフト受諾による出力変動を排除します。 |

- `ablator serve --deterministic-audit` は上記の推奨フラグを自動付与し、既定で起動後スモーク検証（`--smoke-check`）を実施します。
- `--generation-server-audit` / `--trial-generation-server-audit` は、対応する server record に対してプリセット検証と起動時 4 点自己テスト（`ServedGeneration.startup_self_test`）を実行し、応答で `cached_tokens > 0` または NaN/Inf を検出した場合に即座にエラー停止します。
- `ablator serve --batch-invariant` は `VLLM_BATCH_INVARIANT=1` を有効にして MoE のバッチ依存性を抑止します（非互換の GDN / 線形注意アーキテクチャでは起動前に拒否します）。

### アーキテクチャ固有の決定性ガード

| 対象構造 | 検査関数・閾値 | 挙動 |
|---|---|---|
| QSA（Qwen4 等） | `check_qsa_visible_length_guard`（閾値 `2,052` トークン） | 可視長（プロンプト＋生成）または未観測時の `max_model_len` が 2,052 トークン（513 候補）以上に達するとネイティブ GPU 非決定性リスクを警告し、`strict=True` 時は拒否します。 |
| Hybrid 線形注意 / SSM | `diagnose_hybrid_apc_granularity`（既定ページ粒度 `2,112` トークン） | ページ粒度より短いプロンプトで APC ヒット率 0% のまま TTFT のみ悪化する構成を検知し、APC 無効化またはハッシュ・物理ブロック分離（推奨 `prefix_match_unit=64`）を案内します。 |
| チャンクプリフィル | `record_chunked_prefill_alignment` | 各プロンプト長の `chunk_size` 剰余が一様かどうかを監査記録へ保存します。 |
| Looped Transformer | `audit_looped_kv_cache_policy`, `looped_kv_cache_key` | パス番号と 2 スロット prefix class `(j, s_j)` のキャッシュキー分離、非 FP32 での cross-depth `rtr_ro` 禁止、中間読出し未検証モデルでの `wavefront` 自己投機禁止、`last_loop` 時の J-lens 監査推奨を判定します。 |

## 主要オプション・設定

| オプション | 対象コマンド | 役割 |
|---|---|---|
| `--deterministic-audit` | `ablator serve` | 決定性監査プリセットのフラグ群を自動設定し、起動後スモーク検証を有効化します。 |
| `--smoke-check` / `--no-smoke-check` | `ablator serve` | `/v1/models` 準備完了後に 1 リクエストの非空・非 NaN logprobs 検証を実施します。 |
| `--batch-invariant` | `ablator serve` | `VLLM_BATCH_INVARIANT=1` を有効化します（非互換 GDN 構造では起動前拒否）。 |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | `ablator capability`, `capability-screen` | vLLM の prefix caching を明示制御します（loglikelihood / 未知タスクは既定無効）。 |
| `--prefix-caching-reason <text>` | `ablator capability`, `capability-screen` | loglikelihood タスクで prefix caching を有効化する際に必須の理由を記録します。 |
| `--enable-flashinfer-autotune` / `--no-enable-flashinfer-autotune` | `ablator capability`, `capability-screen` | vLLM の FlashInfer autotune を明示制御します（既定無効）。 |
| `--generation-server-record <PATH>` / `--generation-server-audit` | `extract`, `edit`, `eval` | 外部 vLLM サーバの server record を監査し、厳密プリセット・自己テスト・APC ヒット 0 を強制します。 |
| `--trial-generation-server-record <PATH>` / `--trial-generation-server-audit` | `edit` | トライアル用 vLLM サーバに同等の厳密監査（`top_logprobs=200` を含む）を適用します。 |

## 対応ソースファイル

- `src/ablator/vllm_determinism.py`
- `src/ablator/serve.py`
- `src/ablator/served.py`
- `src/ablator/backend.py`
- `src/ablator/cli.py`

## 関連ページ

- [バックエンド自動選択・バッチサイズ探索・外部サーバ生成](backend-and-batch-tuning.md)
- [対応モデル・アーキテクチャ一覧](model-support.md)
- [vLLM のソースビルドと GPU arch 検証](../vendor/vllm.md)
- [永続 lm_eval_worker と capability キャッシュ](capability-worker-and-cache.md)
