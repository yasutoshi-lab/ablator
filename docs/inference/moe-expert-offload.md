# MoE エキスパート専用オフロードと MoE-Suika

MoE モデルのルーティングエキスパートのみをホストのページロックメモリから選択転送する仕組み、ホットエキスパートの GPU 常駐、および Phase 4 専用の可逆 BF16 圧縮オフロード（MoE-Suika）を説明します。

## 概要・目的

`accelerate` の標準オフロードフックは層内の全エキスパートを束ねた 3 次元融合テンソル（`experts.gate_up_proj`, `experts.down_proj` 等）を毎トークン丸ごと PCIe 経由で転送するため、MoE 推論が大幅に遅くなります。`expert_offload.py` はルータが選択したエキスパート行のみを非同期転送し、さらに評価・サービング段階（Phase 4）限定で `moe_suika.py` による 16-bit 完全可逆の圧縮転送を提供します。

## 仕組み

### ルーティングエキスパート専用ピン留めストリーミング

`ABULATOR_EXPERT_OFFLOAD=pinned` を有効にしてモデルを読み込むと、`pin_offloaded_experts` が対象モジュールを以下の構成へ切り替えます。

- `accelerate` のオフロードフックから融合エキスパートモジュールを切り離し、CPU 側テンソルを 4 KiB 境界整列（`PINNED_ROW_ALIGN_BYTES = 4096`）されたページロックメモリに配置します（`pageable` 指定時は比較用にページ可能メモリのまま実行）。オフロードマップ側のエントリも同一ストレージへ差し替えるため、ホスト RAM の二重確保が発生せず、`edit/weights.py` の直接書き換えとも整合します。
- 各演算デバイスに 2 スロットのピンポン・ステージングプール（`NUM_STAGING_SLOTS = 2`、既定合計上限 512 MiB）と専用 CUDA コピーストリームを確保し、ルータが選んだエキスパート ID を昇順で転送して元の `forward` を呼び出します。数値は標準フックとビット一致します。
- 併せて非エキスパートの軽量モジュールは KV キャッシュ見積りと安全余裕（最低 1 GiB）を差し引いた空き VRAM へ自動昇格（`promote_offloaded_non_experts`）し、残った非エキスパートフックも `FastAlignDevicesHook` へ置換して `empty_cache()` 停止を除きます。

### ホットエキスパート GPU 常駐・オーバーラップ・2 分割 CUDA Graph

- 頻度追跡と常駐プール: 各ピン留めエキスパートは同期なしでルーティング頻度を記録し、`populate_hot_experts` が空き VRAM と KV キャッシュ見積りに収まる範囲で高頻度エキスパートを GPU 上に常駐させます。各層最頻エキスパートを固定 GPU アドレスに保持する `_LayerAnchorSlot` にも対応します。重み編集時および `WeightUndo.restore()` 時は `sync_hot_experts` が常駐コピーを自動同期します。
- 実行オーバーラップとポリシー制約: `ABULATOR_EXPERT_OFFLOAD_OVERLAP` で `auto`, `two_stage`, `chunked`, `wave`, `off` を選択できます。`wave` プリフィル（`enable_wave_prefill`）はバッチ内の活性エキスパートのみを波状転送します。過負荷オフロード環境での経験則に基づき、`validate_offload_policy` は `eviction_policy="lfu"` と過負荷時の投機的プリフェッチ（`speculative_prefetch=True`）を明示的に拒否します。
- 2 分割 CUDA Graph: 単一トークンデコード（`batch_tokens=1`）向けの `enable_two_split_cuda_graph` は、PCIe 転送境界で注意・ルーティング部と静的スロット SwiGLU 計算部を 2 分割し、各層イガー実行とのビット一致を検証したうえでグラフ化します。

### Phase 4 専用 MoE-Suika 可逆 BF16 圧縮オフロード

`src/ablator/moe_suika.py` は、GPU 常駐の W4 ドラフト `(Q, S)` を条件として BF16 重みとの残差のみをホスト側から転送し、デバイス上で 16-bit 完全可逆（全 65,536 パターン、`+0.0`/`-0.0`/非正規化数/`Inf`/`NaN` を含む）に復元する方式を実装しています。

```mermaid
flowchart LR
  A["Phase 4 境界検証 (編集終了・重み凍結)"] --> B["VRAM + Host RAM 二重予算検証"]
  B -- "超過" --> F["standard_bf16_offload へフォールバック"]
  B -- "収容可" --> C["起動プローブで R_io 算出・純短縮判定"]
  C -- "短縮なし" --> F
  C -- "短縮あり" --> D["W4 ドラフト (Q, S) を GPU 常駐 + 圧縮サイドカーを単一ピン留めスラブ配置"]
  D --> E["コールドミス時は圧縮ペイロードのみ H2D 転送 -> デバイス上で BF16 復元"]
```

- 厳格な Phase 4 境界: `require_phase4_boundary` は凍結済みの評価・サービング段階（`phase4`, `phase4_eval`, `phase4_serving`, `frozen_eval`, `frozen_serving`）のみを許可します。Phase 3 探索中や `ablator edit` 内部の Phase `"4"`（最終編集書き込み）を含む可変状態では、4 つの構造障壁（未編集 W4 ドラフトの乖離、後付け射影と丸めの非結合性、`gate_up_proj` の SwiGLU 非線形性、W4 ドラフトの VRAM 占有）を理由に `MoESuikaPhaseBoundaryError` で拒否します。
- 二重メモリガード: `check_moe_suika_vram_budget`（空き＋キャッシュ空き VRAM 基準、常駐済みトランクとステージングの二重計上除外）と `check_moe_suika_host_ram_budget`（`MemAvailable` と cgroup 残容量の最小値基準）の両方を満たさない場合、自動で標準 BF16 オフロードへ戻ります。
- ストレージ順列と 2 形式: `marlin_g128`（group 128、既定スケール `bf16`）と `gguf_q4_0_g32`（group 32、既定スケール `fp16`）の双射順列を持ち、圧縮率重視の `compact` と並列復号重視の `parallel` の 2 形式をサポートします。
- `R_io` 自動選択とオフライン再利用: `mode="auto"` では起動プローブが `R_io = (1 - h0) * b_C / (B_PCIe * t_C)` を実測し、`R_io >= 1.0` なら `compact`、未満なら `parallel` を選びます。さらに標準 BF16 転送より純短縮が見込めない場合は標準オフロードへフォールバックします。オフライン生成した `(sidecar, w4draft)` を `sidecar_dir` から SHA-256 検証付きで再利用でき、監査結果を `manifest.yaml` へ記録します。

## 主要オプション・設定

| 環境変数 | 許容値・既定値 | 役割 |
|---|---|---|
| `ABULATOR_EXPERT_OFFLOAD` | `hook`（未設定既定）, `pinned`, `pageable` | MoE ルーティングエキスパート専用ストリーミングのモードを選択します。`run.sh` の OOM 自動切替では `pinned` が設定されます。 |
| `ABULATOR_EXPERT_OFFLOAD_STAGING_MB` | 整数 MiB（既定 512） | デバイスあたりのピンポン・ステージングプール合計上限を指定します。 |
| `ABULATOR_EXPERT_OFFLOAD_HOT_MB` | 整数 MiB（`0` で無効） | ホットエキスパート GPU 常駐プールの明示上限を指定します。未指定時は KV キャッシュ見積りと 512 MiB 余裕を除いた空き VRAM の 50% を上限とします。 |
| `ABULATOR_PROMOTE_OFFLOADED_NON_EXPERTS` | 真偽値（既定 `1`） | オフロードされた非エキスパート層の自動 GPU 昇格を制御します。 |
| `ABULATOR_NON_EXPERT_RESERVE_MB` | 整数 MiB | 非エキスパート昇格時に残す VRAM 余裕を上書きします。 |
| `ABULATOR_EXPERT_OFFLOAD_OVERLAP` | `auto`, `two_stage`, `chunked`, `wave`, `off` | H2D 転送と計算のオーバーラップ方式を指定します。 |
| `ABULATOR_EXPERT_OFFLOAD_CHUNK_EXPERTS` | 正整数 | `chunked` モード時のチャンクあたりエキスパート数を指定します。 |
| `ABULATOR_EXPERT_OFFLOAD_PREFETCH` | 真偽値 | 非エキスパートおよび層間プリフェッチの有効・無効を制御します。 |
| `ABULATOR_EXPERT_OFFLOAD_EVICTION` | `anchor_lru`（既定）, `lru`, `static_hot` | エキスパート退避方針を指定します（`lfu` は拒否されます）。 |
| `ABULATOR_EXPERT_OFFLOAD_SPECULATIVE_PREFETCH` | 真偽値（過負荷時は不可） | 投機的プリフェッチの指定（過負荷状態では拒否されます）。 |
| `ABULATOR_EXPERT_OFFLOAD_WAVE_WIDTH` | 正整数 | `wave` プリフィル時の 1 波あたりエキスパート幅を指定します。 |
| `ABULATOR_EXPERT_OFFLOAD_CUDA_GRAPH` | 真偽値 | 2 分割 CUDA Graph 関連設定を制御します。 |
| `ABULATOR_MOE_SUIKA` | `0`（既定） / `1` | Phase 4 専用 MoE-Suika 圧縮オフロードのオプトインを有効化します。 |
| `ABULATOR_MOE_SUIKA_PHASE` | `phase4`, `frozen_eval` 等 | CLI / サービング読み込み時に凍結済み Phase 4 であることを明示確認します（未指定時は fail-closed）。 |
| `ABULATOR_MOE_SUIKA_LAYOUT` | `marlin_g128`（既定）, `gguf_q4_0_g32` | W4 ドラフトのストレージ順列レイアウトを選択します。 |
| `ABULATOR_MOE_SUIKA_MODE` | `auto`（既定）, `compact`, `parallel` | 圧縮ペイロード形式を選択します。 |

## 対応ソースファイル

- `src/ablator/expert_offload.py`
- `src/ablator/moe_suika.py`
- `src/ablator/edit/weights.py`
- `src/ablator/edit/undo.py`

## 関連ページ

- [BF16 固定・オフロード・OOM 自動切替](bf16-offload-fallback.md)
- [軽量チェックポイント・再開・差分巻き戻し](checkpoint-and-resume.md)
- [環境変数一覧](../settings/env-vars.md)
- [[4] eval ステップ](../steps/04-eval.md)
