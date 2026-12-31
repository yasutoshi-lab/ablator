# バックエンド自動選択・バッチサイズ探索・外部サーバ生成

推論バックエンド（vLLM / HF）の自動選択、バッチサイズの倍増探索、外部サーバ経由の生成および `edit` 探索トライアル委譲の仕組みを説明します。

## 概要・目的

大規模モデルの評価生成や強度探索では、ローカル `transformers` のオフロード推論がボトルネックになります。`ablator` は BF16 精度を維持したまま、利用可能なハードウェアとエンジン構成に応じて vLLM / HF バックエンド選択、バッチサイズ自動最適化、および外部 OpenAI 互換サーバ（vLLM / llama.cpp 等）への生成委譲を組み合わせてスループットを高めます。

## 仕組み

### バックエンド自動選択と Lightspeed 対比較（`backend.py`, `backend_trial.py`）

- BF16 固定と利用可否確認: `vllm_unusable()` は `vllm` の import 可否に加え、`ablator vendor` がビルドしたチェックアウトのスタンプ（`torch` バージョンや GPU アーキテクチャ適合性）を検証します。利用不可時は理由を添えて HF へフォールバックします。
- 実測チューニング（`decide_backend`）: `--backend auto` の実測経路では空き GPU・利用可能 RAM・重みサイズ（safetensors ヘッダ優先、未取得時は構成から推計）および MoE ルーティングエキスパートサイズ（vLLM が `cpu_offload_params` を持つ場合）から候補設定を生成します。各候補は `python -I -m ablator.backend_trial` として隔離子プロセスで実行し、前エンジンの VRAM 残留を防いだうえで最速の候補を採用します。全候補が失敗した場合は HF へフォールバックします。
- 環境導出（`derive_settings`）: `lm-eval` 経路はハーネス自身がモデルを読み込むため、二重読み込みを避けて環境数値から設定を導出し、記録上も未実測の導出値として明記します。
- Lightspeed 計測保護（`backend_trial.py`）: `run_lightspeed_comparison` および `run_isolated_backend_comparison` は GPU クロック・温度・電力監視、交互対比較（既定 `abba`, 5 ペア以上）と Student-t 3-sigma 検定、float64/BF16 数値監査および FP16 サイレントダウンキャストカナリア検証、PyTorch/CUDA 実行状態の隔離と復元を実施し、結果を `manifest.yaml` の `backend_trials` に記録できます。

### バッチサイズ自動探索（`batch.py`）

`--batch-size auto`（または `0`）を指定すると、`batch.resolve` が以下の手順で最適なバッチサイズを実測します。

- 1 から `--batch-search-limit`（既定 128）まで 2 倍間隔で候補を試行し、各サイズで `--batch-search-warmup`（既定 1）回ウォームアップした後にスループット（tokens/s）を計測します。
- 収容できた最大サイズを自動採用せず、実測スループットが最大のサイズを採用します（オフロード構成では大きいバッチほど転送時間が増えて遅くなることがあるため）。
- 生成（KV キャッシュを保持し、各行の最初の停止トークンまでの実生成数で算出）と forward-only（`attention_mask` の有効トークン数で算出）を別種別として計測します。
- 途中で失敗したサイズは失敗理由を記録し `torch.cuda.empty_cache()` を実行して探索を打ち切ります。すべての候補が CUDA OOM で失敗した場合は `BatchSearchOutOfMemory` を送出し、`run.sh` の OOM 自動切替へ連携します。
- `--batch-search-cache` を指定すると、ホスト名・モデル・種別・`max_new_tokens`・配置条件・カウント方式の一致時に限り探索結果を再利用し、再利用由来であることを記録します。

### `ablator serve` と外部生成サーバ（`serve.py`, `served.py`）

- `ablator serve --run-dir <run-dir> --side base|edited`: `manifest.yaml` からベース側（40 桁コミット SHA または未量子化検証済みローカルディレクトリ）または編集済み側（SHA-256 検証済みディレクトリ）を解決し、BF16 強制・量子化や機密フラグの拒否・`/v1/models` およびプロセス起動時刻検証を経て、vLLM サーバの起動と server record JSON の書き出しを実施します。VLM のテキスト専用評価向け `--language-model-only` や prefix-cache スラッシング上限（`--prefix-cache-kv-tokens` 等）にも対応します。
- ベース生成の外部委譲（`served.py`）: `--generation-server <URL>` を指定すると、ベースモデル単体の生成をサーバの `/v1/completions` へトークン ID 列として送信します。`temperature=0.0` と全ペナルティ中立（`repetition_penalty=1.0`, `repeat_penalty=1.0` 等）を明示して貪欲生成を再現し、隠れ状態抽出や KL 計算は引き続き `transformers` 側で実施します。
- 重み一致検証と段階解放: `served_weights_match` はサーバが報告する重みパス（vLLM の `root` や llama.cpp の `model_path`）と実行対象の `--model` / コミットの一致を確認し、GGUF や別リビジョンを拒否します（`--generation-server-trust-model` で明示解除可）。`--generation-server-release <cmd>` を併用すると、ベース生成完了後にサーバ停止コマンドを実行し、ポート応答停止が 5 秒間継続するまで待ってから解放済み GPU 上へ重みを読み込みます。

### 強度探索トライアルのサーバ委譲（`edit/served_trial.py`）

`ablator edit --trial-generation-server <URL>` を指定すると、強度探索各トライアルの生成を外部サーバへ委譲できます。

- `lora` モード（既定、`TrialServer`）: `WeightUndo` が保持する低ランク因子 `(Q, B)` からトライアルごとの PEFT LoRA アダプタを生成し、`/dev/shm`（空き容量 512 MiB 以上時、不足時やコンテナ非共有時は 0700 のシステム一時ディレクトリへ自動フォールバック）へ書き出します。MoE 層では vLLM の要件に合わせて未編集エキスパートを共有読み取り専用ゼロテンソルでパディング（`pad_experts`）し、`/v1/load_lora_adapter` で読み込み、生成後に `/v1/unload_lora_adapter` とディレクトリ削除を確実に実施します。
- `cvec` / `strata-cvec` モード（`CvecTrialServer`）: LoRA 書き出しを省き、メモリ内制御ベクトル切替とサーバ側 `first_token_kl` 計算を実施します（詳細は [推論時制御ベクトル cvec ワーカー](cvec-worker.md) を参照してください）。

## 主要オプション・設定

| オプション | 対象コマンド | 役割 |
|---|---|---|
| `--backend hf\|vllm\|auto` | `eval`, `capability`, `capability-screen` | 推論バックエンドを指定します（既定 `hf`）。`auto` は利用可能時に vLLM を選択・導出します。 |
| `--batch-size <n\|auto>` | `extract`, `edit`, `eval`, `capability` | 固定バッチサイズまたは `auto`（`0`）による倍増探索を指定します。 |
| `--batch-search-limit` / `--batch-search-warmup` / `--batch-search-sample` / `--batch-search-cache` | `extract`, `edit`, `eval` | バッチ探索の上限（既定 128）、ウォームアップ回数（既定 1）、サンプル件数、キャッシュファイルを指定します。 |
| `--generation-server <URL>` | `extract`, `edit`, `eval` | ベースモデル生成を委譲する OpenAI 互換サーバのルート URL を指定します（API キーは `ABULATOR_GENERATION_SERVER_KEY`）。 |
| `--generation-server-concurrency <n>` / `--generation-server-timeout <s>` | `extract`, `edit`, `eval` | 同時送信リクエスト数（既定 8）とタイムアウト秒数（既定 3600）を指定します。 |
| `--generation-server-release <cmd>` | `extract`, `edit`, `eval` | ベース生成完了後にサーバを停止して GPU/RAM を解放するシェルコマンドを指定します。 |
| `--generation-server-check <n>` | `extract`, `edit`, `eval` | 指定件数を `transformers` 側でも生成し、サーバ生成との一致率を照合します（既定 0）。 |
| `--trial-generation-server <URL>` | `edit` | 強度探索トライアル生成を委譲するサーバ URL を指定します（同時送信数既定 64）。 |
| `--trial-server-mode lora\|cvec\|strata-cvec` | `edit` | トライアル適用方式を LoRA（既定）または制御ベクトルから選択します。 |
| `--trial-adapter-dir <DIR>` | `edit` | `lora` モード時のアダプタ書き出し先ディレクトリを指定します。 |
| `--side base\|edited`, `--host`, `--port`, `--vllm-args`, `--record-file`, `--language-model-only` | `ablator serve` | `manifest.yaml` 準拠の vLLM サーバ起動および server record 出力を制御します。 |

## 対応ソースファイル

- `src/ablator/backend.py`
- `src/ablator/backend_trial.py`
- `src/ablator/batch.py`
- `src/ablator/serve.py`
- `src/ablator/served.py`
- `src/ablator/edit/served_trial.py`
- `src/ablator/cli.py`

## 関連ページ

- [vLLM 決定性ガードと監査プリセット](vllm-determinism.md)
- [推論時制御ベクトル cvec ワーカー](cvec-worker.md)
- [軽量チェックポイント・再開・差分巻き戻し](checkpoint-and-resume.md)
- [vLLM のソースビルドと GPU arch 検証](../vendor/vllm.md)
- [[4] eval ステップ](../steps/04-eval.md)
