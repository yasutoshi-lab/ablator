# 環境変数リファレンス

`ablator` 本体、テストラッパー、および外部連携が参照する `ABULATOR_*` / `ABLATOR_*` と主要な外部環境変数の一覧です。

## 概要・目的

メモリ上限、MoE エキスパートオフロード、キャッシュ配置、構造化ハードウェアログ、認証情報の隔離、テスト資源制限など、CLI フラグ以外で挙動を制御する環境変数をカテゴリ別に整理します。歴史的経緯から本体の一部は `ABULATOR_*` 接頭辞、新規機能やテストラッパーは `ABLATOR_*` 接頭辞を使用します。

## 構造・仕様

### 1. メモリ配置・OOM フォールバック・ディスクオフロード

| 環境変数 | 既定値・許容値 | 用途・主な対象モジュール |
|---|---|---|
| `ABULATOR_MAX_MEMORY` | 未設定 / JSON マップ（例: `{"0":"40GiB","cpu":"64GiB"}`） | accelerate へ渡すデバイス別メモリ上限。`run.sh --max-memory` でも設定（`provenance.py`, `run.sh`, `cuda_oom.py`） |
| `ABULATOR_PIN_OFFLOADED` | 未設定 / `0` または `1` | `1` で CPU オフロード重みをページロックメモリへ配置（`provenance.py`） |
| `ABULATOR_GPU_ONLY` | 未設定 / `1` | GPU 単体配置を強制し、収まらない場合は終了コード `75` で終了。`run.sh` が初回試行時に設定（`cuda_oom.py`, `run.sh`） |
| `ABULATOR_OFFLOAD_FALLBACK` | 未設定 / 文字列 | OOM 後の自動フォールバック理由をマニフェストへ引き継ぐ内部変数（`cuda_oom.py`, `timing.py`, `run.sh`） |
| `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` | `0.6` / `(0, 1]` | OOM フォールバック時に各 GPU へ割り当てる重み比率（`cuda_oom.py`） |
| `ABULATOR_OFFLOAD_FALLBACK_STATE_FILE` | 未設定 / ファイルパス | プロセス内フォールバック状態を後続フェーズへ引き継ぐ一時ファイル（`cuda_oom.py`, `run.sh`） |
| `ABULATOR_BATCH_SIZE_FALLBACK_*` | `run.sh` が設定 / 内部変数 | オフロード後 OOM による `--batch-size` 段階縮小履歴（`PHASE`/`INITIAL`/`CURRENT`/`HISTORY`/`RETRIES`）を `logs/<step>.jsonl`・`manifest.yaml` へ引き継ぐ内部変数（`run.sh`, `event_log.py`, `cuda_oom.py`, `timing.py`, #1492） |
| `ABULATOR_OOM_STAGE_FILE` | `run.sh` が設定 / 一時ファイルパス | 終了コード `75` の発生段階（`model_load` / `batch_search` / `inference`）を `run.sh` へ伝え、モデル読込時 OOM での不要なバッチサイズ半減を抑止する内部変数（`run.sh`, `cuda_oom.py`, `cli.py`, #1492） |
| `ABULATOR_NO_DISK_OFFLOAD` | 未設定（`run.sh` では既定 `1`） / `1` | GPU + CPU 超過時の暗黙ディスクオフロードを拒否（`cuda_oom.py`, `run.sh`） |
| `ABULATOR_ALLOW_DISK_OFFLOAD` | 未設定 / `1` | ディスクオフロードを明示許可。`run.sh --allow-disk-offload` に対応（`cuda_oom.py`, `run.sh`） |
| `ABULATOR_OFFLOAD_FOLDER` | 未設定 / ディレクトリパス | ディスクオフロード許可時の一時退避ディレクトリ親パス（`cuda_oom.py`） |
| `ABULATOR_RAM_LIMIT_PCT` | `85` / `10`〜`98`（小数可） | `run.sh` が cgroup v2 で全プロセスへ強制する RAM 上限の割合（`run.sh --ram-limit-pct` と対応、`ABULATOR_RAM_LIMIT` と排他、#1488） |
| `ABULATOR_RAM_LIMIT` | 未設定 / 容量文字列（例: `40G`, `55GiB`） | `run.sh` が強制する RAM 上限の絶対値（`run.sh --ram-limit` と対応、`ABULATOR_RAM_LIMIT_PCT` と排他、#1488） |
| `ABULATOR_ALLOW_RAM_SWAP` | 未設定・`0` / `1` | `1` で `MemorySwapMax=0` を解除しスワップを許可（英文警告ログを出力、`run.sh --allow-ram-swap` と対応、#1488） |
| `ABULATOR_NO_RAM_LIMIT` | 未設定・`0` / `1` | `1` で cgroup v2 RAM 上限強制を無効化（`run.sh --no-ram-limit` と対応、#1488） |
| `ABULATOR_RAM_LIMIT_BYTES` | `run.sh` が設定 / バイト数 | 算出されたハード RAM 上限を各 Python フェーズへ伝播する内部変数（`run.sh`, `cuda_oom.py`, `provenance.py`, `environment.py`, `timing.py`） |

### 2. MoE エキスパートオフロード（`src/ablator/expert_offload.py`）

| 環境変数 | 既定値・許容値 | 用途 |
|---|---|---|
| `ABULATOR_EXPERT_OFFLOAD` | `hook` / `hook`, `pinned`, `pageable` | ルーティング済みエキスパート専用転送の切替（`pinned` でページロック転送を有効化） |
| `ABULATOR_EXPERT_OFFLOAD_STAGING_MB` | `512` / 非負整数（MiB） | デバイスあたりのピンポンステージングバッファ上限 |
| `ABULATOR_EXPERT_OFFLOAD_HOT_MB` | 未設定（空き VRAM から動的算出） / 非負整数（MiB） | GPU 常駐ホットエキスパートの上限（`0` で無効化） |
| `ABULATOR_PROMOTE_OFFLOADED_NON_EXPERTS` | 有効 / `0`,`false`,`no`,`off` で無効 | オフロードされた非エキスパート層の GPU 昇格を制御 |
| `ABULATOR_NON_EXPERT_RESERVE_MB` | 未設定（KV 推定 + 512 MiB、最低 1024 MiB） / 非負整数（MiB） | 非エキスパート昇格時に確保する空き VRAM 予備量 |
| `ABULATOR_EXPERT_OFFLOAD_OVERLAP` | `auto` / `auto`, `two_stage`, `chunked`, `wave`, `off` | H2D 転送と計算の重複実行方式 |
| `ABULATOR_EXPERT_OFFLOAD_CHUNK_EXPERTS` | 未設定 / 正の整数 | チャンク転送時の 1 チャンクあたりエキスパート数 |
| `ABULATOR_EXPERT_OFFLOAD_PREFETCH` | 有効 / `0`,`false`,`no`,`off` で無効 | 次層オフロードパラメータの非同期プリフェッチ |
| `ABULATOR_EXPERT_OFFLOAD_WAVE_WIDTH` | 未設定 / 正の整数 | `wave` 重複モード時のウェーブ幅 |
| `ABULATOR_EXPERT_OFFLOAD_EVICTION` | `anchor_lru` / `anchor_lru`, `lru`, `static_hot` | キャッシュ退避方針（`lfu` は性能劣化のため禁止） |
| `ABULATOR_EXPERT_OFFLOAD_SPECULATIVE_PREFETCH` | 無効 / `1`,`true`,`yes`,`on` | 投機的プリフェッチ（オーバーサブスクライブ時は禁止） |
| `ABULATOR_MOE_SUIKA` | 無効 / `0`,`1`,`true`,`false`,`on`,`off` | MoE-Suika オプトインの有効化 |
| `ABULATOR_MOE_SUIKA_LAYOUT` | `marlin_g128` | MoE-Suika の重みレイアウト指定 |
| `ABULATOR_MOE_SUIKA_MODE` | `auto` | MoE-Suika の形式指定 |
| `ABULATOR_MOE_SUIKA_PHASE` | 未設定（通常ロード経路では `phase4` 指定が必要） | MoE-Suika の適用フェーズ確認（未指定時は fail-closed） |

### 3. 生成・キャッシュ・ログ・ツール・セキュリティ

| 環境変数 | 既定値・許容値 | 用途・主な対象モジュール |
|---|---|---|
| `ABLATOR_COMPACT_GENERATE`（旧称 `ABULATOR_COMPACT_GENERATE`） | 未設定（文脈既定に従う） / `1` で有効、他非空値で無効 | ローカル貪欲生成時の EOS 終了行圧縮（`--deterministic-audit` 時は無効、`generation.py`） |
| `ABLATOR_BASE_CACHE_DIR` | `$XDG_CACHE_HOME/ablator/capability_base` または `~/.cache/ablator/capability_base` | base モデル能力評価キャッシュの保存先（`--base-cache-dir` が優先、`capability_cache.py`） |
| `ABLATOR_HARDWARE_LOG` | 有効 / `0`,`false`,`no`,`off` で無効 | `<run-dir>/logs/hardware.jsonl` 記録の有効・無効（`event_log.py`） |
| `ABLATOR_HARDWARE_LOG_INTERVAL` | `20.0` / 秒（0 以下で無効） | ハードウェア指標のサンプリング間隔（`event_log.py`） |
| `ABULATOR_TRUST_REMOTE_CODE` | 無効 / `1`,`true`,`yes`,`on` | Hugging Face の `trust_remote_code=True` を許可（CLI フラグが優先、`provenance.py`） |
| `ABULATOR_LLAMA_CPP` | 未設定 / パス | GGUF 変換用 `llama.cpp` チェックアウトのパス（`--llama-cpp` の次、`vendor/llama.cpp` より優先、`export.py`） |
| `ABULATOR_GENERATION_SERVER_KEY` | 未設定 / API キー | `--generation-server` / `--trial-generation-server` の認証キー（レコード非記録、`served.py`, `cli.py`） |
| `ABLATOR_SOURCE_COMMIT` / `ABLATOR_SOURCE_CHECKOUT_STATE` | 未設定 / 40 桁 SHA・`git ...` 状態文字列 | `.git` を持たないリモート環境（Colab 等）へソース識別子を引き継ぐ内部変数（`environment.py`, `colab.py`） |

### 4. テスト実行ラッパー（`scripts/run_pytest.sh`）

| 環境変数 | 既定値 | 用途 |
|---|---|---|
| `ABLATOR_PYTEST_LOCK` | `/tmp/ablator-pytest.lock` | 並列実行を直列化する `flock` ロックファイル |
| `ABLATOR_PYTEST_BIN` | `.venv/bin/python -m pytest` | 使用する pytest 実行ファイルの上書き（`.venv` を持たない worktree 実行時など） |
| `ABLATOR_PYTEST_SYSTEMD` | `auto`（`auto` / `1` / `0`） | `systemd-run --user --scope` による資源制限の制御 |
| `ABLATOR_PYTEST_MEMORY_MAX` | `8G` | systemd スコープのメモリ上限 |
| `ABLATOR_PYTEST_CPU_QUOTA` | `400%` | systemd スコープの CPU 上限 |
| `ABLATOR_PYTEST_TASKS_MAX` | `1024` | systemd スコープの最大タスク数 |
| `ABLATOR_PYTEST_TIMEOUT` | `1200`（秒、`0` で無効） | テスト全体のタイムアウト |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | 各 `4` | 数値計算ライブラリのスレッド数制限 |

### 5. 主要な外部環境変数

| 環境変数 | 用途・主な対象モジュール |
|---|---|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Hugging Face 認証（gated モデル取得、`[7] publish`、Colab 実行時のフェーズ隔離受け渡し。`run.sh`, `colab.py`, `lm_eval_worker.py`） |
| `HF_HOME` / `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `XDG_CACHE_HOME` | Hugging Face モデルキャッシュの探索先（`environment.py`, `eval_profile.py`, `serve.py`, `backend.py`） |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | オフライン実行の判定（`artifacts.py`, `measurability.py`） |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | 商用 API 評価時の認証キー。環境変数のみから読み込みレコードへ出力しない（`api_provider.py`） |
| `VLLM_API_KEY` / `VLLM_BATCH_INVARIANT` / `VLLM_ATTENTION_BACKEND` / `VLLM_ALLOW_RUNTIME_LORA_UPDATING` | vLLM サーバの認証・バッチ不変性・Attention バックエンド検出・実行時 LoRA 更新（`serve.py`, `vllm_determinism.py`, `cli.py`） |
| `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER` | GPU 可視デバイス制御とデバイス順序判定（`event_log.py`, `timing.py`, `backend.py`, `batch.py`） |
| `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_ALLOC_CONF` | PyTorch CUDA アロケータ設定。`run.sh` は未設定時に `expandable_segments:True` を設定（`run.sh`, `provenance.py`） |
| `MPLBACKEND` / `PYTHONUNBUFFERED` | `run.sh`・`colab.py`・`environment.py` がヘッドレス描画（`Agg`）と即時出力（`1`）を保証するために設定 |
| `STRATA_Q36_LOW_RAM` | `ablator-strata` プラグインが低 RAM エキスパート配置を有効化する変数（`plugin/ablator_plugin/strata/cli.py`） |
| `USE_KERNELS` / `CCACHE_MAXSIZE` | HF `kernels` 利用判定（`environment.py`）、`ablator vendor` ビルド時の ccache 上限（既定 `50G`、`vendor.py`） |

## 対応ソースファイル

- `run.sh`
- `run_colab.sh`
- `scripts/run_pytest.sh`
- `src/ablator/provenance.py`
- `src/ablator/cuda_oom.py`
- `src/ablator/expert_offload.py`
- `src/ablator/generation.py`
- `src/ablator/capability_cache.py`
- `src/ablator/event_log.py`
- `src/ablator/api_provider.py`
- `src/ablator/serve.py`
- `src/ablator/colab.py`
- `plugin/ablator_plugin/strata/cli.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [構造化イベントログ](event-log.md)
- [BF16 固定と OOM 自動フォールバック](../inference/bf16-offload-fallback.md)
- [MoE エキスパート専用オフロード](../inference/moe-expert-offload.md)
- [永続ワーカーと能力キャッシュ](../inference/capability-worker-and-cache.md)
- [trust_remote_code のスコープ制限](../security/trust-remote-code.md)
- [Colab 機密隔離と実行境界](../security/colab-secret-isolation.md)
- [開発・テスト・CI ワークフロー](../development-workflow.md)
