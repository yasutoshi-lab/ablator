# 軽量チェックポイント・再開・差分巻き戻し

長時間の重み探索や能力評価を中断箇所から安全に再開するための軽量チェックポイント構造と、探索トライアル間の省メモリ差分巻き戻し（`WeightUndo`）を説明します。

## 概要・目的

大規模モデルの強度探索（`ablator edit`）や複数ベンチマークの能力評価（`ablator capability`）では、途中中断による再計算コストと、トライアルごとの重み退避に伴うホスト RAM 圧迫が課題になります。`ablator` はフェーズ／タスク単位の原子的な軽量チェックポイントと、低ランク差分＋1 ビット補正による厳密な重み巻き戻しでこれらを解決します。

## 仕組み

### `edit` の軽量フェーズチェックポイントと細粒度再開

`src/ablator/edit/checkpoints.py` の `EditCheckpointStore` は `<run-dir>/edit_checkpoints/` 配下に状態ファイル（`state.json`）とフェーズごとの JSON（`phase-<id>.json`）を `一時ファイル + fsync + os.replace` で原子的に保存します。

| フェーズ ID | 保存する内容 |
|---|---|
| `1` | ベース読出し・品質基準の生成結果と品質バッチサイズ（重い KL 参照ロジットはディスク保存せず再開時に高速再計算） |
| `2` | ランクスクリーニング結果 |
| `3a` / `3a-rank-<r>` | 軸別 2 段階二分探索のトレース・計測済み点・応答 |
| `3b` / `3b-rank-<r>` | 境界レイ探索の結果 |
| `3c` / `3c-rank-<r>` | 層別勾配チューニング結果（途中再開用の `progress-*.json` およびバージョン付き `.safetensors` で Adam オプティマイザ状態を pickle 不使用で保存） |
| `4` | 最終編集適用・マニフェスト更新・検証済み保存の完了状態 |

- 条件一致検証: 全チェックポイントは実行条件の正規化 SHA-256（`conditions_sha256`）を保持し、`--resume` 時に現在条件との差分（`diff_conditions`）を照合して不整合があれば再開を拒否します。
- オンデマンド重み生成: 既定（`--save-checkpoint-weights none`）では軽量 JSON のみを保存し、必要時に `ablator export --from-checkpoint <phase>`（または `latest`）でベースモデル・方向ベクトル・チェックポイント状態から標準 `transformers` ディレクトリを復元できます。

### トライアル間の厳密差分巻き戻し（`WeightUndo`）

`src/ablator/edit/undo.py` の `WeightUndo` は、強度探索の各トライアルが重みを書き換えて元へ戻す際、全重みの完全コピーを保持せず変更差分のみを CPU 上に記録します。

- 出力側・入力側いずれの編集も低ランク更新であるため、編集基底に基づく低ランク近似 `Q B` と、`W_new - Q B` を元の精度へ丸めた際にビット一致しない要素のみを保持します。
- ほとんどの不一致要素は元の浮動小数点表現の 1 ステップ上下に収まるため、1 要素あたり 1 ビットの近傍フラグと 1 ビットの方向ビット（計 1/8 バイト/要素）で表現し、1 ステップ外の少数要素のみ位置と元の値を保持します。
- スパース表現とビット表現の小さい方を自動選択し、記録サイズが元テンソルの 50%（`HOLD_WHOLE_ABOVE = 0.5`、`norm_mode="full"` による全列再スケール時等）を超える場合のみテンソル全体を CPU へ退避します。
- `restore()` は記録を逆順に適用して元の重みをビット一致で復元し、登録済みコールバックによりホットエキスパート GPU プール（`sync_hot_experts`）も同期します。

### `capability` のタスク別チェックポイントと無損失マージ

`src/ablator/evaluate/capability_checkpoints.py` は、`ablator capability` で複数タスクを実行する際、完了したトップレベルタスクごとに `<arm-dir>/tasks/<task-dir>/task_checkpoint.json` を原子的かつ検証付きで確定します。

- 厳格な条件フィンガープリント: モデル識別子、40 桁コミット SHA またはローカルディレクトリ全体の SHA-256（inode/mtime 非依存）、ピン留め済み商用 API スナップショット、カスタム YAML・`--include_path` 内容、タスク名、サンプル上限、few-shot、生成設定、バックエンド、チャットテンプレート／思考モード／推論強度、vLLM 決定性設定、シード、ハーネス・エンジン各バージョンをすべて SHA-256 化します。未ピン留めの Hub リビジョンや商用 API エイリアスは再開対象外（fail-closed）です。
- 完全性検証と排他ロック: `normalized.json`、結果 JSON、全 `samples_*.jsonl` のパス安全性・サイズ・SHA-256・データセット署名・全リーフタスクおよび全フィルタの件数一致を保存時と再利用時の双方で検証します。破損や条件不一致があるタスクディレクトリは削除後に先頭から再実行します。アームディレクトリの隣に非ブロッキング `fcntl.flock` ファイルを配置し、同時実行競合を防ぎます。
- 無損失マージ: 全タスク完了後、`merge_task_lm_eval_outputs` が重複リーフタスクを拒否しつつ、`lm_eval_results_merged.json` と `normalized.json` へメタデータ・API エラー分類を含めて統合します。

## 主要オプション・設定

| オプション | 対象コマンド | 役割 |
|---|---|---|
| `--resume` | `ablator edit`, `ablator capability` | 条件一致と整合性を検証したうえで、完了済みフェーズまたはタスクを再利用して中断箇所から再開します。 |
| `--discard-checkpoints` | `ablator edit` | 既存の `<run-dir>/edit_checkpoints/` を破棄し、Phase 1 からやり直します。 |
| `--save-checkpoint-weights none\|latest\|all` | `ablator edit` | フェーズ境界で標準 `transformers` 重みを実体化する方針を選びます（既定 `none`）。 |
| `--from-checkpoint <PHASE>` | `ablator export` | 任意の軽量チェックポイントフェーズ（`3a`, `3b`, `3c`, `4`, `latest` 等）から重みを実体化します。 |
| `--resume-retry-error` | `ablator agentic` | Agentic 評価再開時にエラー結果のタスクを再試行対象に含めます。 |

## 対応ソースファイル

- `src/ablator/edit/checkpoints.py`
- `src/ablator/edit/undo.py`
- `src/ablator/evaluate/capability_checkpoints.py`
- `src/ablator/cli.py`

## 関連ページ

- [[3] edit ステップ](../steps/03-edit.md)
- [[4] eval ステップ](../steps/04-eval.md)
- [シャード単位のストリーミング書き出し](shard-export.md)
- [MoE エキスパート専用オフロードと MoE-Suika](moe-expert-offload.md)
- [永続 lm_eval_worker と capability キャッシュ](capability-worker-and-cache.md)
