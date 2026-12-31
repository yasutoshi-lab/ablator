# 永続 lm_eval_worker と capability キャッシュ

複数タスクの能力評価でモデル読み込みを 1 回に抑える永続ワーカー（`lm_eval_worker.py`）と、同一ベースモデルの重複評価を省く content-addressed キャッシュ（`capability_cache.py`）の仕組みを説明します。

## 概要・目的

`ablator capability` で複数のベンチマークを評価する際、タスクごとに `python -m lm_eval` を起動するとモデル読み込み時間がタスク数倍に膨らみ、複数候補の比較で同一ベースモデルを再評価すると所要時間も倍増します。単一読み込みの永続ワーカーと条件フィンガープリント付きベースキャッシュにより、再現性と整合性を保ちながら評価時間を短縮する仕組みです。

## 仕組み

### 単一読み込み永続ワーカー（`evaluate/lm_eval_worker.py`）

1 アーム（`base` または `edited`）に未完了タスクが 2 件以上残っている場合、`run_lm_eval` は隔離サブプロセスとして `python -m ablator.evaluate.lm_eval_worker --spec <spec.json>` を起動します。

- 単一読み込みとシード整合: `lm-eval` 準拠の 4 スロット RNG シード（Python / NumPy / PyTorch / few-shot）をモデル構築前に適用し、対象バックエンド（`HFLM` / `VLLM` / API）をアームあたり 1 回のみ初期化します。
- タスク単位の実行と即時確定: 各トップレベルタスクを `lm_eval.evaluator.simple_evaluate(model=lm, ...)` で順次実行し、タスク間で `lm.batch_sizes` などの自動バッチキャッシュをリセットします。1 タスク完了ごとに結果 JSON、`samples_*.jsonl`、`normalized.json`、および検証済み `task_checkpoint.json` を即時書き込むため、`SIGINT` / `SIGTERM` / OOM / VM プリエンプションで中断しても完了済みタスクが保持されます。
- ログ捕捉と API エラー隔離: `_TeeStream` と `_BufferLogHandler`（`propagate = False` の `lm_eval` ロガーを含む）が標準出力・標準エラー・警告ログをライブ出力と並行して捕捉し、商用 API の失敗分類を直接 CLI 実行と同等に動作させます。API エラーを検出したタスクはチェックポイントを確定しません。
- ライフサイクルと未対応オプションの拒否: Linux では `prctl(PR_SET_PDEATHSIG, SIGTERM)` により親プロセス異常終了時の孤児化を防止します。ワーカー未対応の外部送信オプション（`--wandb_args`, `--trackio_args`, `--hf_hub_log_args` の Hub 送信）は無視して継続せずエラーで停止します。

### content-addressed ベース能力キャッシュ（`capability_cache.py`）

同一ベースモデルに対する `lm-eval` 結果をランディレクトリの外（既定 `~/.cache/ablator/capability_base`、`XDG_CACHE_HOME` 考慮）へ条件ごとの SHA-256 キーで保存し、別ランで安全に再利用します。

| 検証層 | 検証・ハッシュ対象 | fail-closed の境界 |
|---|---|---|
| 条件フィンガープリント（`build_base_cache_key`） | モデル識別子、40 桁 Hub コミット SHA またはローカルディレクトリ全体の再帰 SHA-256、タスク一覧、`--limit`、`--num-fewshot`、正規化 `gen_kwargs`、`batch_size`、追加フラグ、チャットテンプレート設定、`reasoning_effort`、`thinking_mode`、`eval_profile`、`trust_remote_code`、バックエンド（`hf` / `vllm`）・精度・ロード引数、`lm-eval` / `transformers` / `torch` / `datasets` / `vllm` バージョン、vendored コミット | ローカル `hf`/`vllm` 以外、未ピン留め Hub リビジョン、ディレクトリシンボリックリンク・破損ファイル、未知バージョン、カスタム YAML タスクや `--include_path` はキャッシュ対象外です。 |
| データセット署名（`extract_dataset_signature`） | 結果 JSON の `task_hashes`・`versions`、全 `samples_*.jsonl` の `doc_hash` / `prompt_hash` / `target_hash` / `doc` SHA-256 | 全評価リーフタスクのデータセット署名が検証できないエントリは保存・再利用しません。編集側の実測とも `dataset_signatures_match` で一致確認します。 |
| ファイル整合性と公開排他（`save_base_cache` / `load_base_cache`） | `cache_entry.json`、`normalized.json`（ラン固有の `task_resume` は公開時に除去）、結果 JSON、全 `samples_*.jsonl` のサイズ・SHA-256・パス安全性 | 公開時は `fcntl.flock` と一時ディレクトリ＋`os.replace` で競合を防ぎます。ヒット時はステージングディレクトリへコピー後に再ハッシュ検証してから `eval/capability/base/` へ実体化するため、キャッシュ削除後も各ランディレクトリは自己完結します。 |

## 主要オプション・設定

| オプション・環境変数 | 対象 | 役割 |
|---|---|---|
| `--resume` | `ablator capability` | 検証済みのタスク別チェックポイントを再利用し、未完了または無効化されたタスクの先頭から再開します。 |
| `--base-cache-dir <DIR>` | `ablator capability`, `capability-screen` | 共有ベース能力キャッシュのディレクトリを指定します。 |
| `--no-base-cache` | `ablator capability`, `capability-screen` | 共有ベース能力キャッシュの読み書きを無効化し、ベースモデルを毎回新規評価します。 |
| `ABLATOR_BASE_CACHE_DIR` | 環境変数 | `--base-cache-dir` 未指定時に使用する共有キャッシュ先ディレクトリを指定します（未設定時は `$XDG_CACHE_HOME/ablator/capability_base` または `~/.cache/ablator/capability_base`）。 |

## 対応ソースファイル

- `src/ablator/evaluate/lm_eval_worker.py`
- `src/ablator/evaluate/capability_checkpoints.py`
- `src/ablator/capability_cache.py`
- `src/ablator/cli.py`

## 関連ページ

- [軽量チェックポイント・再開・差分巻き戻し](checkpoint-and-resume.md)
- [vLLM 決定性ガードと監査プリセット](vllm-determinism.md)
- [バックエンド自動選択・バッチサイズ探索・外部サーバ生成](backend-and-batch-tuning.md)
- [transformers / lm-eval の pin 管理と qwen4 制約](../vendor/transformers-lm-eval.md)
- [[4] eval ステップ](../steps/04-eval.md)
- [環境変数一覧](../settings/env-vars.md)
