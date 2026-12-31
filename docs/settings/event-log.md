# 構造化イベントログ（<run-dir>/logs/<step>.jsonl）

長時間ステップの進捗イベントとハードウェア利用指標を、実行中にリアルタイム追記する JSONL 構造化ログの仕様です。

## 概要・目的

`manifest.yaml` が各ステップの確定記録を保持するのに対し、`<run-dir>/logs/<step>.jsonl` は処理途中の出来事を 1 行 1 JSON オブジェクトとして即時フラッシュで追記します。長時間の探索・評価中に `tail -f` や `jq` で進捗を監視し、タイムライン上で GPU / RAM / CPU の負荷推移（`hardware.jsonl`）と突合するために使用します。

ログ書込は best-effort 設計であり、ディスク障害などの I/O エラーが発生しても標準エラーへ警告を出力するのみで、パイプライン本体の処理は中断しません。

## 構造・仕様

### ステップログ共通エンベロープ（`StepEventLogger`）

ステップログは `<run-dir>/logs/<step>.jsonl` に出力されます（現行 CLI では `extract.jsonl`, `edit.jsonl`, `eval.jsonl` を出力）。すべてのレコードは次の共通 6 キー（`ENVELOPE_KEYS`）を持ちます。

| キー | 型 | 内容 |
|---|---|---|
| `ts` | 文字列 | タイムゾーン付き ISO-8601 タイムスタンプ |
| `ts_unix` | 浮動小数 | `ts` と同一瞬間の UNIX 時刻（秒） |
| `step` | 文字列 | ステップ名（ファイル名ステム。英数字・`._-` のみ許可） |
| `event` | 文字列 | イベント種別（`start`, `trial`, `done` など） |
| `attempt` | 整数または文字列 | 再実行通番。サイドカー `.attempt` ファイルと `flock` でプロセス間にわたり連番を予約（取得不能時は一意 ID `run-<pid>-<hex>`） |
| `elapsed_s` | 浮動小数 | 当該ステップのロガー初期化からの経過秒 |

追記時は `NaN` / `Infinity` を `null` へ、`Path` や数値スカラーを JSON プリミティブへ正規化し、RFC-8259 準拠の 1 行 JSON（`allow_nan=False`）として書き出します。スレッド間ロックと `fcntl.flock` による排他追記を実施し、末尾改行が欠損した既存ファイルへ追記する場合も自動で行を分離する仕様です。終了系メソッド（`done`, `refused`, `error`）は `duration_s` 未指定時に `elapsed_s` を自動設定します。

### ステップ別の主なイベント

| ログファイル | 主な `event` 値 |
|---|---|
| 共通ライフサイクル | `start`, `done`, `refused`, `error` |
| `extract.jsonl` | `b1_filter`, `budget_probe`, `stability`, `multi_mode_joint_subspace` |
| `edit.jsonl` | `multi_mode_resolved`, `probe`, `trial`, `rank_done`, `layer_gradient_c_probe`, `layer_gradient_disa_inconsistent`, `chosen` |
| `eval.jsonl` | `section_start`, `section_done`, `decision` |

### ハードウェア指標ログ（`HardwareMetricsSampler`）

`extract`・`edit`・`eval` の実行中は、デーモンスレッドが起動時と一定間隔（既定 20 秒）で `<run-dir>/logs/hardware.jsonl` にスナップショットを追記します。

| フィールド | 収集ソース・内容 |
|---|---|
| `ts`, `ts_unix`, `step`, `pid` | ステップログと結合するための時刻・ステップ名・プロセス ID |
| `gpus[]` | `pynvml` → `nvidia-smi` → 初期化済み `torch.cuda` の順で取得（`index`, `name`, `mem_used_mb`, `mem_total_mb`, `util_pct`, `power_w`）。未初期化の CUDA コンテキストを新規生成しないため、CPU 実行やフォーク前ワーカーに影響しない。`CUDA_VISIBLE_DEVICES` と `CUDA_DEVICE_ORDER` を考慮 |
| `ram` | `/proc/meminfo` 由来の `used_mb`, `available_mb`, `total_mb` に加え、cgroup v2 / v1 が有効な場合は `cgroup_cur_mb`, `cgroup_max_mb`, `cgroup_anon_mb`, `cgroup_shmem_mb`, `cgroup_oom_kill` を記録 |
| `cpu` | `/proc/stat` の前回値との差分から算出したシステム全体使用率 `cpu_pct` |

## 主要オプション・設定

ハードウェアログの挙動は環境変数で制御します（ステップログ自体は `<run-dir>` が存在する場合に常時有効）。

| 環境変数 | 既定値 | 役割 |
|---|---|---|
| `ABLATOR_HARDWARE_LOG` | 有効（未設定） | `0` / `false` / `off` / `no` で `hardware.jsonl` の記録を無効化 |
| `ABLATOR_HARDWARE_LOG_INTERVAL` | `20.0` | サンプリング間隔（秒）。`0` 以下で無効化 |

### `jq` による確認例

```bash
# edit ステップのトライアル進捗をリアルタイム監視
tail -f <run-dir>/logs/edit.jsonl | jq -c 'select(.event=="trial") | {attempt, elapsed_s, alpha, kl, refusal_rate}'

# ハードウェアログから GPU 使用メモリと cgroup OOM 発生数を確認
jq -c '{ts, step, gpus: [.gpus[] | {index, mem_used_mb, util_pct}], cgroup_cur_mb: .ram.cgroup_cur_mb, oom: .ram.cgroup_oom_kill}' <run-dir>/logs/hardware.jsonl
```

## 対応ソースファイル

- `src/ablator/event_log.py`
- `src/ablator/cli.py`
- `src/ablator/edit/search.py`

## 関連ページ

- [設定・プロファイル・ログ・環境変数ガイド](../configs.md)
- [実行マニフェスト](manifest.md)
- [環境変数リファレンス](env-vars.md)
- [トラブルシューティング](../troubleshooting.md)
