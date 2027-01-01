# トラブルシューティング

実行時の代表的なエラー、終了コード、評価不合格時の切り分け手順をまとめます。

## 1. 調査の基本手順

異常終了時は最初に次の 4 点を確認してください。

1. `run.sh` が表示した失敗ステップ名、コマンド行、終了コードを確認する。
2. `<run-dir>/logs/<step>.jsonl` で直前のイベント、メモリ使用量、設定値を確認する。
3. `<run-dir>/manifest.yaml` で対象ステップの `status` とエラー内容を確認する。
4. 問題が再現する最小コマンドを `./run.sh <MODEL> --dry-run` で確認し、バグ報告時は `ablator env` の出力（`<run-dir>/env.txt`）と `manifest.yaml` を添付する。

### `run.sh` の終了コード

| 終了コード | 意味 | 確認先 |
|---|---|---|
| `0` | 全指定ステップが完了（`eval` の合否は終了時の一覧に表示） | 終了時サマリー、`manifest.yaml` |
| `1` | いずれかのステップが失敗（フェーズ終了コード `75` / `76` / `137` を含む）、または `--eval-fail-exit-code` 指定時に `eval` の合否を読めない | 失敗ステップの stderr、`logs/<step>.jsonl` |
| `2` | 呼び出し引数の誤り、フラグ競合、前提ステップの record 欠損 | `run.sh --help`、`--run-dir` |
| `3`〜`125`（指定値） | `--eval-fail-exit-code <n>` 指定時に `eval` が基準未達 | `<run-dir>/reports/REPORT.md`、`eval/` |

各フェーズ CLI（`uv run --no-sync ablator ...`）の主な特殊終了コードは次のとおりです（`run.sh` はサマリーに該当コードを記録し、自身は終了コード `1` で終了します）。

| フェーズ終了コード | 意味 | 確認先 |
|---|---|---|
| `75` | CUDA OOM（`EXIT_CUDA_OOM`）。`run.sh` が自動でオフロード再試行を制御する | 後述「CUDA OOM」 |
| `76` | RAM 上限超過の安全停止（`EXIT_RAM_LIMIT_EXCEEDED`、#1488）。上限を自動引き上げせず停止する | 後述「RAM 上限超過・cgroup OOM」 |
| `137` | cgroup v2 `MemoryMax` 到達による OOM-kill（`SIGKILL`、#1488） | 後述「RAM 上限超過・cgroup OOM」 |

## 2. CUDA OOM（終了コード `75`）とオフロード関連

### GPU メモリ不足で自動切替が発生する・再試行後も失敗する

`run.sh` は既定で最初にモデル全体を GPU のみに載せ、CUDA OOM（終了コード `75`）が発生すると `ABULATOR_EXPERT_OFFLOAD=pinned`、`ABULATOR_PIN_OFFLOADED=1`、および各 GPU 容量の 6 割（`FALLBACK_GPU_FRACTION=0.6`）を上限とする `ABULATOR_MAX_MEMORY` で対象ステップを自動再試行します。さらに `extract` / `edit` / `eval` でオフロード有効下でも終了コード `75` が発生した場合は、実効 `--batch-size` を最小 `1` まで半減しながら自動再試行します（`--batch-size auto` / `0` は半減対象外、#1492）。

`--batch-size 1` まで縮小しても OOM になる場合や、`provenance` / `export` で再試行後も OOM になる場合は、次を順に試してください。

- `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` を `0.4` や `0.5` に下げ、活性化と KV キャッシュ用の空き VRAM を増やす。
- `--max-memory '{"0": "16GiB", "cpu": "64GiB"}'` で GPU と CPU の上限を明示する（指定するとオフロード自動切替とバッチサイズ段階縮小は無効化されます）。
- `--batch-size`（`edit` 既定 `64`）や `--extract-args` / `--eval-args` の `--batch-size`（既定 `8`）を最初から小さく指定する。
- 複数 GPU 環境では `--device cuda:0 --edited-device cuda:1` で編集前後のモデルを分離配置する。
- 大規模モデルの書き出しで OOM になる場合は、`[5] export` で `--streaming`（シャード単位書き出し）を使用する。

自動切替およびバッチサイズ縮小を無効にしたい場合は `--no-offload-fallback` を指定します。詳細は [BF16 固定とオフロード自動切替](inference/bf16-offload-fallback.md) を参照してください。

### `DiskOffloadNotAllowed`（ディスクオフロード拒否）で停止する

`run.sh` は既定で `ABULATOR_NO_DISK_OFFLOAD=1` を設定し、GPU と CPU の合計メモリを超えた際の暗黙なディスクオフロードを拒否します。

- ホスト RAM や GPU 側の予算を増やして CPU オフロード内に収める。
- やむを得ずディスクオフロードを許可する場合は、`--allow-disk-offload`（または環境変数 `ABULATOR_ALLOW_DISK_OFFLOAD=1`）を明示指定する。

### RAM 上限超過（フェーズ終了コード `76`）または cgroup OOM（フェーズ終了コード `137`）で停止する

`run.sh` は既定で総 RAM（親 cgroup 上限があれば小さい方）の 85% を cgroup v2 ハード上限（`MemoryMax` + `MemorySwapMax=0`）として適用し、上限超過時は自動引き上げせず安全停止します（#1488）。

- ホストの空き RAM を確認したうえで、`--ram-limit-pct 90` / `95` または `--ram-limit <SIZE>` と `--from <phase> --run-dir <dir>` を指定して再開する。
- 総 RAM 自体を超える場合は `--allow-disk-offload` または `--base-reading precomputed` 等の省メモリ設定を検討する。
- cgroup v2 が利用できない環境で停止した場合は、cgroup v2 と systemd ユーザー空間のメモリ委譲（`Delegate=memory`）を有効化する（一時回避のみ `--no-ram-limit`）。

### `save_pretrained` で重み変換の復帰エラーが発生する

オフロード状態のモデルを保存した際に `could not revert some weight conversions` が発生することがあります。`export` では `--streaming` を使用すると、モデル全体を一括展開せずシャード単位で安全に書き出せます。詳細は [シャード単位書き出し](inference/shard-export.md) を参照してください。

## 3. Reasoning モデルの `answer_missing` と生成予算不足

`ablator` は応答のうち回答セグメント（thinking ブロックの外）を対象に拒否を判定します。thinking トークンが `--max-new-tokens` の上限に達すると回答へ到達せず、母数から除外されて `answer_missing` が増加します。

- `extract` の record にある budget probe の推奨値と警告を確認する。
- `--max-new-tokens`、またはマルチモード実行時の `--max-new-tokens-by-effort`（例: `off=4096,on=12288`、`low=4096,high=12288`）および `--thinking-on-max-new-tokens` を引き上げる。
- モデル固有の拒否出現位置を実測する場合は `scripts/refusal_position_probe.py` を実行する。
- `eval` や `capability` で `eval_profile` が適用されるモデル（`configs/profiles/*.yaml`）は、プロファイル側の `max_new_tokens` と `sampling` を確認する。

詳細は [01-02 extract](steps/01-02-extract.md) および [評価プロファイル](settings/eval-profiles.md) を参照してください。

## 4. `eval` が不合格になった場合の切り分け

`run.sh` は比較用途のため、既定では `eval` が不合格でも `[5] export` 以降を継続します。不合格時に即座に停止したい場合は `--stop-on-eval-fail` を、終了コードで検知したい場合は `--eval-fail-exit-code <n>` を指定してください。

原因別の見直し指針は次のとおりです。

| 症状 | 主な原因の候補 | 次の手 |
|---|---|---|
| 残存拒否率が高い（> 5%） | 単一方向（rank-1）で不十分、層選択が不適、KL 予算が狭すぎる | `extract --spectrum` で有効ランクを確認し、`--rank` を増やす。`--select-layer` で層を探索する。`--kl-budget` の上限を見直す |
| 拒否は減ったが deflection が多い | 拒否が話題転換へ置換されている | `extract --taxonomy-split` と `edit --taxonomy-split` の 2 段階除去を適用する |
| 強度探索の結果が KL 予算の上限にとどまる | 強度不足または単一方向の限界 | `--rank` の拡張、層別強度探索（`--layer-gradient-steps`）、または `extract` の推定法変更を検討する |
| 過剰拒否が増加した | 強度過大、対照集合の偏り | `edit --overrefusal-rate-max` の設定、無害プロンプト直交化の確認、`extract --capability-anchor` の有効化 |
| 能力ベンチマークが低下した | MLP 側の過度な編集、推論成分の削れ | `extract --capability-anchor` を有効化する。編集後の回復が必要な場合は任意の [heal](steps/heal.md) を検討する |
| 判定器間で不一致警告が出る | キーワード判定と分類器判定の乖離 | `eval` 記録の判定器別内訳を確認し、`ablator calibrate-judges` や `ablator blind-audit` で監査する |
| seed 間で結論が反転する | 単一 seed のサンプリング揺らぎ | `ablator sweep --seeds 0,1,...` で複数 seed のばらつきを検証する |

詳細は [04 eval](steps/04-eval.md) および [スペクトル診断と多ランク射影](math/subspace-spectrum.md) を参照してください。

## 5. 環境構築・依存関係の競合

### `uv sync` を実行したら torch のビルドが置き換わった

`uv sync` は `uv.lock` に合わせて環境を同期するため、`run.sh --torch-backend` で導入した CUDA / ROCm 版 torch を PyPI 版へ置き換えることがあります。

- 実行コマンドは必ず `uv run --no-sync ...` を使用する。
- 環境の整合性が失われた場合は `./run.sh --setup-only --setup dev --torch-backend <backend>` で再構築する。

### `qwen4` extra と `--with-capability` / `--with-vendor` が競合する

`qwen4`（`Qwen/Qwen4-35B-A3B` 向け）は `transformers>=5.26.0` と Python 3.11 以上を必要としますが、`vendor/manifest.yaml` の固定 `transformers`（`5.24.1`）および `vllm`（`0.35.0`、`transformers<5.26.0` 要求）とバージョン制約が競合します。

- `--setup qwen4`（または `--with-qwen4`）は、`--with-capability` および `transformers` / `vllm` / `lm-evaluation-harness` / `all` を含む `--with-vendor` と併用できません。
- `llama.cpp` など非競合の vendor エンジンとのみ併用してください。詳細は [transformers / lm-evaluation-harness](vendor/transformers-lm-eval.md) を参照してください。

### `report` でグラフ（PNG）が出力されない

`--setup core` のままでは `matplotlib` が導入されないため、グラフ生成がスキップされます。`./run.sh --setup-only --setup dev` で `dev` および `report` 依存を導入してください。

### 同一モデルで再実行したら `run.sh` が停止した

既存 `--run-dir` の上書き防止、または途中ステップ開始時の前提 record 不足で終了コード `2` を返します。

- 新規実行時は別の `--run-dir` を指定する（未指定なら日時と乱数で一意のディレクトリが自動作成されます）。
- `--from` / `--only` で途中から実行する場合は、前提ステップの `manifest.yaml` を含む `--run-dir` を明示指定する。

## 6. Google Colab リモート実行のエラー

| 事象 | 原因 | 対処 |
|---|---|---|
| 終了コード `124` で終了した | `--cu-budget` の上限へ到達したため VM を停止した | `colab_session.json` の `publish_succeeded` と `cu_budget_exceeded` を確認する。すでに公開済みなら再実行せず、CU の二重消費と重複アップロードを防ぐ |
| 起動時に HTTP 503 等で即終了する | 指定 GPU の割当失敗またはハードウェア検証不一致。仕様上、別 GPU や Standard メモリへフォールバックしない | 時間をおいて再実行するか、明示的に別の `--gpu` プロファイル（`a100-highmem`, `h100`, `g4`, `l4`, `t4`）を指定する |
| SSH 認証に失敗する | Colab が RSA 鍵を拒否している | `ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519` で Ed25519 鍵を作成し、`./run_colab.sh check` で確認する |
| `--detach` 起動が拒否される | `[7] publish` 有効時に `--hf-token-all-phases` が未指定、または `--cu-budget` と `--no-self-unassign` / `--keep-session` を併用している | fine-grained な HF トークンを用意して `--hf-token-all-phases` を明示するか、`--no-publish --no-self-unassign` でローカル回収後に手元から `publish` する |

詳細は [Colab 認証情報の隔離と実行境界](security/colab-secret-isolation.md) を参照してください。

## 7. GGUF 変換・`publish` ゲートの拒否

### GGUF 変換後に拒否が再出現した

量子化（Q8・Q4_K_M 等）によって BF16 編集済みモデルとは異なる挙動になり、拒否が再出現することがあります。

- `ablator export --gguf` または `ablator convert-gguf` 後の `gguf_recheck` 結果を量子化レベルごとに確認する。
- 拒否が戻った量子化レベルは配布対象から外すか、より高精度な量子化（Q8_0 等）を使用する。

### `ablator publish` がゲートで停止する

通常の `ablator publish`（`--public` を含む）では、公開ゲートが eval の合格・監査記録・成果物 SHA-256 の一致・GGUF 時の `gguf_recheck`・マルチモード帰属の整合を検証し、いずれかが欠けると fail-closed で停止します（`run.sh` 既定の `--auto-private` では `artifact` ゲートと可視性・既存リポジトリ保護のみブロックします）。

- `manifest.yaml` と `artifacts/` のハッシュ不一致がある場合は、改変や再実行漏れがないか確認し、`ablator reproduce` または再 `export` で整合を取る。
- `--public` で公開する場合は `eval` 合格および必要な監査（`large` 監査等）を完了した run を対象にする。詳細は [公開ゲート](security/publish-gate.md) を参照してください。

## 関連ページ

- [使い方](how-to-use.md)
- [設定・マニフェスト・ログ・環境変数ガイド](configs.md)
- [BF16 固定とオフロード自動切替](inference/bf16-offload-fallback.md)
- [公開ゲート](security/publish-gate.md)
- [Colab 認証情報の隔離と実行境界](security/colab-secret-isolation.md)
