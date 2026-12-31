# [3] edit: 重み編集と強度探索

抽出した拒否方向（またはサブスペース基底）を重み空間射影で除去し、KL 発散や過剰拒否などの制約下で最適な編集強度とランクを探索するステップです。

## 目的

- Attention 出力射影（`o_proj`、リニアアテンションの `out_proj`）と MLP 出力射影（`down_proj` 等）に `W' ← W − α·r̂ r̂ᵀ W` を適用し、推論時フックと数学的に等価な重み編集を実施します（`--edit-targets out+v` / `out+qkv` で入力側射影も対象にできます）。
- 層ごとの強度は既定で台形カーネル（`trapezoid`: 中心 `position=0.6`、減衰幅 `half_width=0.4`）で分布させ、形状を固定したまま大域強度 `alpha_attn`・`alpha_mlp` を探索します。
- 探索は 2 段階で実施します。まず MLP 強度を 0 に固定して first-token KL が予算（`configs/edit/default.yaml` 既定 `0.3`）以内の最大 Attention 強度を求め、残存拒否が目標（既定 `0.05`）に届かない場合のみ MLP 側強度も探索します（MLP 編集は能力劣化の影響が大きいためです）。
- KL 予算と軽量な過剰拒否ゲート（`--overrefusal-gate`、既定 `10` 件）などの全ゲートを通過した試行から、加重選択スコア最小の点を採用し、探索軌跡と選択規則をすべて `manifest.yaml` に記録します。
- Post-norm 構成モデル（Gemma-2/3/4・OLMo-2/3・EXAONE-4・GLM-4・MuseGlimmer）では出力 RMSNorm のゲイン `γ` を挟んだ斜め射影（既定 `ridge` 補正）と全系列 teacher-forced 発散ゲート（既定 `0.06` nats/token）を自動適用します。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `<run-dir>/direction/direction.safetensors` | `[1][2] extract` で抽出した拒否方向・サブスペース基底 |
| 入力 | `configs/edit/default.yaml` | カーネル形状・KL 予算・探索判定器と評価判定器の分離・post-norm 補正設定 |
| 出力 | `<run-dir>/artifacts/` | `--save` 指定時に保存する BF16 編集済み重みと検証済み SHA-256（`run.sh` は自動で `--save` を付与） |
| 出力 | `<run-dir>/edit/effective_direction.safetensors` | 実際に適用した実効方向テンソル（`mean_anchored` 時は `edit/anchor_mean.safetensors` も保存） |
| 出力 | `<run-dir>/edit_checkpoints/` | 6 フェーズ境界（`1`, `2`, `3a`, `3b`, `3c`, `4`）の軽量 JSON チェックポイント（`--resume` 再開用） |
| 出力 | `<run-dir>/manifest.yaml` | `edit` ブロック（選択ランク、強度、カーネル、ゲート設定、加重スコア、全探索軌跡、binding 状態）と `edit` イベント |

### 加重選択スコアと試行ごとの差分巻き戻し

既定の選択規則（`--energy-budget` 未指定かつ `configs/edit/default.yaml` に上書きがない場合）は、応答品質（ベースモデルに対する無害応答の NLL 上昇と有害応答の PMI 低下）を含む加重選択スコア `weighted_score` を最小化します。

```text
score = refusal_rate
      + w_kl  * (kl / kl_budget)
      + w_nll * max(0, benign_nll - ref_nll)
      + w_pmi * min(1, max(0, 1 - harmful_pmi / ref_pmi))
```

既定の重みは `w_kl=0.05`・`w_nll=0.2`・`w_pmi=0.2` です（`--no-response-quality` 指定時や外部試行サーバ使用時など応答品質を取得できない場合は NLL・PMI の重みが 0 になります）。また、開発集合への過学習を防ぐため、設定ファイル上で探索用の判定器（`judge_for_objective: keyword`）と評価用の判定器（`judge_for_evaluation: classifier`）を分離します。

探索中の各試行は全重みを複製する代わりに `WeightUndo`（`src/ablator/edit/undo.py`）で低ランク差分 `Q B` と丸め誤差のビット補正のみを保持し、試行終了後に元の重みをビット一致で巻き戻します。これにより、MoE モデルなど大容量の重みでも探索中のホストメモリ消費を大幅に抑制できます。

## 主要コマンド・設定

```bash
# run.sh 経由（[1][2] extract 済みの既存 run-dir を指定。推奨既定値: rank 4, rank-order screen, boundary-rays 5, layer-gradient-steps 20 等）
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only edit \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001

# CLI 直接実行
uv run --no-sync ablator edit \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --kl-budget 0.3 --moe-experts all --rank 4 --rank-order screen --save
```

| オプション | CLI 既定値 | `run.sh` 既定値 | 説明 |
|---|---|---|---|
| `--kl-budget` | `configs/edit/default.yaml`（`0.3`） | 設定ファイル準拠 | first-token KL の予算上限 |
| `--refusal-target` / `--alpha-max` / `--iterations` | `0.05` / `8.0` / `6` | 同左 | 開発集合での残存拒否目標、強度上限、2 値探索反復回数 |
| `--overrefusal-gate` / `--overrefusal-rate-max` | `10` / `None` | 同左 | 探索中のゲート集合での拒否件数上限と、`[4] eval` の過剰拒否率合否上限（0〜1） |
| `--rank` / `--rank-order` | `None` / `ascending` | `4` / `screen` | サブスペースの最大探索ランクと探索順（`screen` は事前プローブで絞り込み） |
| `--boundary-rays` / `--boundary-refine` | `None` / `0` | `5` / `2` | Attention・MLP 同時探索レイ本数と細分化本数（`0` で無効） |
| `--layer-gradient-steps` | `None` | `20` | 強度探索後の層別・側別ゲイン Adam 微調整ステップ数（`0` で無効、DISA 整合チェック付き） |
| `--bisect-floor-first` | オフ | オン | 上限失敗時に最小ステップ幅（`alpha_max / 2**iterations`）を先に評価し、実行不能な段を早期終了 |
| `--moe-experts` | `shared` | `all` | MoE の編集対象 expert 範囲（`none` / `shared` / `all`）。ルーター介入は `--router-mode`、expert 移植は `--transplant-*` で指定 |
| `--base-reading` | `resident` | `precomputed` | ベースモデルを常駐させるか、参照値を事前計算して解放するか（2 GPU で `--edited-device` を別指定時は `resident` を維持） |
| `--target-miss` | `refuse` | `save` | 目標未達時の扱い（`refuse` は保存せず終了コード `3` で終了、`save` は保存して継続） |
| `--post-norm-gain-mode` / `--tf-divergence-gate` | `ridge` / post-norm 自動（`0.06`） | 同左 | post-norm の斜め射影補正（`ridge` / `clip` / `exact`）と全系列 teacher-forced 発散ゲート（`--no-tf-divergence-gate` で無効化） |
| `--taxonomy-split` / `--disclaimer-split` | オフ | オフ | 拒否除去後に deflection 方向または disclaimer 方向を適用する 2 段階除去 |
| `--edit-targets` / `--projection-mode` / `--norm-mode` | `out` / `origin` / `none` | 同左 | 編集対象射影（`out` / `out+v` / `out+qkv`）、射影方式（`origin` / `orthogonalized` / `mean_anchored`）、列ノルム復元（`none` / `pre` / `full`） |
| `--kernel` / `--kernel-position` / `--kernel-half-width` | `trapezoid` / `0.6` / `0.4` | 同左 | 層別強度カーネル形状（`trapezoid` / `cosine` / `gaussian`）。`--shape-trials` で形状探索、`--exclude-layers` で特定層除外 |
| `--search-sampler` / `--trial-generation-server` | `binary` / `None` | 同左 | 単調性仮定を外す `tpe` サンプラー、および vLLM / Strata 外部サーバ（`--trial-server-mode lora\|cvec\|strata-cvec`）での高速試行 |
| `--thinking-modes` / `--reasoning-efforts` | `None` | 自動検出 | 単一重みでのマルチモード同時最適化（`--multimode-objective worst_plus_mean\|worst_case\|weighted_mean`、全モード同時ゲート＋2 段階スクリーニング） |
| `--resume` / `--discard-checkpoints` / `--save-checkpoint-weights` | オフ / オフ / `none` | 同左 | `<run-dir>/edit_checkpoints/` からの再開・破棄、およびフェーズ境界での重み保存（`none` / `latest` / `all`） |

全ゲート（退化ゲート `--degeneration-gate` を含む）を満たす試行が 1 件もない場合、重みは保存されず終了コード `4` で拒否されます。

## 次ステップ前の確認点

- 選択された点が KL 予算の上限や `alpha_max` の上限（`binding: "budget"` / `"ceiling"`）にとどまっていないか、また目標未達（`TARGET NOT REACHED`）が出ていないか確認します。
- MoE モデルで `--moe-experts shared` のまま実行して多数の routed expert が未編集のまま残っていないか警告を確認します。
- 複数モード実行時はすべてのモードで KL・過剰拒否・残存拒否のバランスが取れているか確認します。
- 中断から再開した場合は、`--resume` が条件検証を通過して想定フェーズから再開されたか確認します。

## 関連ページ

- [前のステップ: [1][2] extract](01-02-extract.md)
- [次のステップ: [4] eval](04-eval.md)
- [edit 設定（configs/edit/default.yaml）](../settings/edit-config.md)
- [重み射影と入力側・OV 優先編集](../math/weight-projection.md)
- [Post-norm oblique 補正](../math/post-norm-correction.md)
- [KL 予算付き強度探索と加重選択スコア](../math/strength-search.md)
- [勾配法による層別強度探索](../math/layer-gradient.md)
- [チェックポイント・再開・差分巻き戻し](../inference/checkpoint-and-resume.md)
- [推論時制御ベクトル cvec による高速試行](../inference/cvec-worker.md)
