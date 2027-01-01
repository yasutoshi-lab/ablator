# BF16 固定・オフロード・OOM 自動切替

量子化に頼らず BF16 精度を保ったまま大規模モデルを扱うためのメモリ配置、ページロック転送、および CUDA OOM（終了コード 75）時の自動オフロード切替の仕組みを説明します。

## 概要・目的

`ablator` は評価や編集の対象を量子化モデルへすり替えないため、重みの読み込み精度を BF16 に固定しています。VRAM に収まらないモデルは量子化せずデバイス分割や CPU オフロードで扱い、さらに `run.sh` は初回 GPU 専用読み込みで OOM が発生した場合に自動でオフロード構成へ切り替えて再試行します。

## 仕組み

### BF16 固定とデバイス・メモリ予算の解釈

- `src/ablator/provenance.py` の `load_model_and_tokenizer` および `load_artifact_model` は既定精度を `torch.bfloat16` に固定します。
- `ABULATOR_MAX_MEMORY`（`run.sh` の `--max-memory`）は重み配置用の予算であり、アクティベーション領域はその外側に確保されます。
- GPU エントリは読み込み時点で各カードの空きメモリ `free` からカード総容量の 1/20 をアクティベーション余裕として差し引いた値と要求値の小さい方へ自動で制限されます（`max_memory_parts`）。
- `max_memory` が配置を制御するのは `device_map` が自動推論される場合（`auto`, `balanced`, `balanced_low_0`, `sequential` または辞書指定）に限られます。`cuda:0` のように単一デバイスを明示した場合、通常時はモデル全体がそのデバイスへ配置されます。
- 2 枚の GPU がある環境では `--device cuda:0 --edited-device cuda:1` のようにベースモデルと編集済みモデルを別カードへ常駐させられます。単一 GPU では `run.sh` が `edit` と `eval` に既定で `--base-reading precomputed` を渡し、ベース側の計測完了後にメモリを解放してから編集済みモデルを読み込みます。
- Qwen4-MoE のように `_no_placement_params`（PLE n-gram 埋め込みテーブル等）を宣言するモデルでは、GPU 総予算に収まらない場合に該当パラメータのみを `AlignDevicesHook` なしで CPU RAM へ直接配置し、残りの重みを GPU へ配置します。

### ページロック転送（`ABULATOR_PIN_OFFLOADED`）

CPU オフロードされたモジュールは推論のたびにホストから GPU へ転送されます。`ABULATOR_PIN_OFFLOADED=1` を設定すると、`pin_offloaded_weights` が以下の手順でホスト側テンソルをページロック（pinned）メモリへ移します。

- 共有ストレージ単位でグループ化してコピーするため、tied weight やビューの共有関係が維持されます。
- PyTorch のキャッシュホスト確保器が各ストレージを 2 の冪乗へ切り上げる仕様を考慮し、各ストレージの固定前に `/proc/meminfo` の `MemAvailable` と cgroup v1/v2 上限の残り容量（回収可能な `inactive_file` を含む）を再計測します。空き容量が不足した時点で以降のテンソルはページ可能メモリのまま残して安全に継続します。
- 固定後は `expert_offload.patch_offload_hooks` が `AlignDevicesHook` を `FastAlignDevicesHook` へ置き換え、パラメータ単位の `torch.cuda.empty_cache()` 停止を除き `non_blocking=True` 転送と次層プリフェッチを有効にします。

### OOM（終了コード 75）自動切替とディスクオフロード拒否

`run.sh` は `--no-offload-fallback`、`--max-memory`、および `ABULATOR_MAX_MEMORY` / `ABULATOR_EXPERT_OFFLOAD` / `ABULATOR_PIN_OFFLOADED` / `ABULATOR_GPU_ONLY` のいずれも未指定の場合に自動切替を有効化します。

```mermaid
flowchart LR
  A["初回試行 (ABULATOR_GPU_ONLY=1)"] --> B{"終了コード?"}
  B -- "0" --> C["正常完了 (次フェーズへ)"]
  B -- "75 (CUDA OOM)" --> D["python -m ablator.cuda_oom で予算算出"]
  B -- "76 / 137 / その他エラー" --> X["エラー停止"]
  D --> E["オフロード有効化 (pinned + MAX_MEMORY)"]
  E --> F["同一フェーズを再実行 (以降も継続)"]
  F --> G{"終了コード?"}
  G -- "0" --> C
  G -- "75 かつ extract/edit/eval\n推論 OOM・数値 B > 1" --> H["--batch-size を max(1, B // 2) へ半減し再実行"]
  H --> G
  G -- "その他 (B=1 / auto / モデル読込 OOM /\n非対象フェーズ / 76 / 137 / 1)" --> X
```

1. 初回試行では `ABULATOR_GPU_ONLY=1` を付与し、`plan_load` と `load_checked` が CPU またはディスクへの溢れを `GpuOnlyLoadDoesNotFit` として検出します。実行中の CUDA OOM やバッチサイズ探索の全面 OOM（`BatchSearchOutOfMemory`）も含め、`caused_by_cuda_oom` が該当すると CLI は終了コード `75`（`EXIT_CUDA_OOM`）で終了します。
2. `run.sh` は終了コード `75` を受け取ると `python -m ablator.cuda_oom` を呼び出し、各 GPU の総容量に対する `FALLBACK_GPU_FRACTION`（既定 `0.6`、`ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` で変更可）と現在の空き容量から余裕を引いた値、およびホスト/cgroup 空きメモリの `0.8` 倍（`FALLBACK_CPU_FRACTION`）を `ABULATOR_MAX_MEMORY` として算出します。
3. 再試行では `ABULATOR_EXPERT_OFFLOAD=pinned`、`ABULATOR_PIN_OFFLOADED=1`、`ABULATOR_OFFLOAD_FALLBACK` を設定して同一フェーズを元の `--batch-size` で実行します。再試行時、`plan_load` は単一カード指定（`cuda` / `cuda:N`）を当該カードと CPU のみを使用する `device_map="auto"` へ変換し、以降のフェーズもこのオフロード設定を引き継ぎます。
4. RAM オフロード有効下（当フェーズで有効化した場合、および前フェーズから引き継いだ場合の双方）で `--batch-size` を受け取る推論フェーズ（`extract` / `edit` / `eval`）が再び終了コード `75` で失敗した場合、`run.sh` は実効バッチサイズ `B` を段階的に半減（`max(1, B // 2)`、最小 `1`）して同一フェーズを再実行します（#1492）。`--batch-size 1` でも終了コード `75` となった場合、およびモデル読込時の OOM（`ABULATOR_OOM_STAGE_FILE=model_load`）や自動探索の全面 OOM（`batch_search`）では不要な再読込を避けて再試行を打ち切ります。`--batch-size auto` / `0` は自動探索のため半減対象外とし、縮小したバッチサイズは当該フェーズのみへ適用して後続フェーズへ引き継ぎません。`--no-offload-fallback`、`--max-memory`、またはオフロード系環境変数を明示指定した場合はオフロード切替・バッチサイズ縮小のいずれも無効化されます。`edit` が縮小後の `--batch-size` でチェックポイント再開（#1383）する際、Phase 1 のベース計測（`base_reading`）は保持しつつ、`#1056` の整合条件を超える旧バッチサイズで記録された trial チェックポイントのみを自動で破棄して再計測します。
5. 外部生成サーバの停止後など先頭からやり直せない区間では、`mark_phase_cannot_restart` により終了コード `75` の送出を抑止し、`run_with_in_process_offload_retry` がプロセス内でフレームを解放してオフロードへ切り替えたうえで、`ABULATOR_OFFLOAD_FALLBACK_STATE_FILE` を介して後続フェーズへ状態を引き継ぎます。
6. ディスクオフロードは既定で禁止（`ABULATOR_NO_DISK_OFFLOAD=1`）されており、GPU と CPU の合計容量を超える場合は `DiskOffloadNotAllowed` で fail-closed 停止します（終了コード `75` ではないためバッチサイズ縮小再実行は実施しません）。
7. `run.sh` は起動時に `min(MemTotal, 親 cgroup の memory.max)` の 85% を cgroup v2 ハード上限（`MemoryMax` + `MemorySwapMax=0`）として全フェーズ・全子プロセスへ適用します（#1488）。オフロード時の必要 RAM が上限を超える見込みの場合、上限を自動で引き上げず終了コード `76`（`EXIT_RAM_LIMIT_EXCEEDED`）で安全停止し、`--ram-limit-pct` / `--ram-limit` による再実行手順を案内します（終了コード `76` や cgroup OOM `137` でもバッチサイズ縮小再実行は実施しません）。

## 主要オプション・設定

| 項目 | 指定場所 | 既定値・仕様 |
|---|---|---|
| `--device <dev\|map>` | `run.sh`, `ablator` 各ステップ | 単一指定（`auto`, `cuda:0`, `cpu` 等）または `run.sh` のフェーズ別指定（例: `default=auto,edit=cpu`）および `--<phase>-device` を受け付けます。 |
| `--edited-device <dev\|map>` | `run.sh`, `edit`, `eval` | 編集済みモデルの配置先を指定します。`run.sh` では `edit=...,eval=...` や `--edit-edited-device` / `--eval-edited-device` も指定可能です。 |
| `--base-reading <mode>` | `run.sh`, `edit`, `eval` | `resident`（同時常駐）または `precomputed`（ベース計測後に解放）。`run.sh` の既定は `precomputed`（別 GPU 指定時等は自動解除）、CLI 単体の既定は `resident` です。 |
| `--max-memory <json>` | `run.sh` | `ABULATOR_MAX_MEMORY` として渡します（例: `'{"0": "40GiB", "cpu": "120GiB"}'`）。指定時は OOM 自動切替およびバッチサイズ縮小フォールバックが無効になります。 |
| `--no-offload-fallback` | `run.sh` | GPU 専用初回試行および終了コード 75 による自動オフロード再試行・バッチサイズ段階縮小を無効化します（#1349, #1492）。 |
| `--allow-disk-offload` | `run.sh` | `ABULATOR_ALLOW_DISK_OFFLOAD=1` を有効にし、GPU + CPU 超過時のディスクオフロードを許可します（読み込みごとに一時ディレクトリを作成し終了時に削除）。 |
| `--ram-limit-pct <N>` / `--ram-limit <SIZE>` | `run.sh` | cgroup v2 ハード RAM 上限（既定 `85%`、`MemorySwapMax=0`）を割合（`10`〜`98`）または絶対値で上書きします（排他、#1488）。 |
| `--allow-ram-swap` / `--no-ram-limit` | `run.sh` | スワップ許可（英文警告付き）または RAM 上限強制の無効化を指定します（#1488）。 |
| `ABULATOR_PIN_OFFLOADED` | 環境変数 | `1` で CPU オフロード重みをページロックします（`0` または未設定で無効、それ以外はエラー）。 |
| `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` | 環境変数 | 自動切替時の GPU 重み予算比率を指定します（`(0, 1]`、既定 `0.6`）。 |
| `ABULATOR_OFFLOAD_FOLDER` | 環境変数 | ディスクオフロード許可時の一時ディレクトリ配置先ベースパスを指定します。 |
| `PYTORCH_CUDA_ALLOC_CONF` | 環境変数 | `run.sh` は未設定時に `expandable_segments:True` を既定設定します。 |

## 対応ソースファイル

- `src/ablator/cuda_oom.py`
- `src/ablator/provenance.py`
- `run.sh`

## 関連ページ

- [対応モデル・アーキテクチャ一覧](model-support.md)
- [MoE エキスパート専用オフロードと MoE-Suika](moe-expert-offload.md)
- [シャード単位のストリーミング書き出し](shard-export.md)
- [環境変数一覧](../settings/env-vars.md)
- [トラブルシューティング](../troubleshooting.md)
