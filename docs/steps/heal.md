# [任意] heal: KL 蒸留・NB-LoRA による能力回復

重み編集後に能力劣化や出力崩壊が発生したモデルに対し、編集前のベースモデルを教師とする蒸留・LoRA 微調整で能力を回復する任意の実験的ステップです。`ablator` はトリガー判定・学習ペア生成・拒否混入監査・回復後の合否判定を担当し、実際の LoRA 学習は `peft` / `transformers` へ委譲します。

## 目的

- `[4] eval` で教師強制発散（`teacher_forced_divergence`）や退化率（`degeneration_rate`・`thinking_degeneration_rate`）が閾値を超えた run のみを回復候補として判定します。
- ベースモデルと編集後モデルの対生成結果（`eval/paired/pairs.jsonl`）から崩壊したプロンプト（または `--all-pairs` で全件）を抽出し、ベース応答を教師とする回復用学習ペアを作成します。
- 教師応答に混入した拒否文を学習前に計測・記録し、回復学習によって拒否が再び定着するのを防ぎます。
- SFT・Top-K KL 蒸留・Top-K JSD 蒸留・CoLES SFT 安定化・多様フォーマット replay・埋め込み/LayerNorm 凍結・近似零空間 NB-LoRA を組み合わせて、推論能力と既存知識を保護しながら出力品質を回復します。
- 学習後の評価結果を学習前と同一条件で比較し、学習プロンプトとの非重複と拒否非回帰を含む安全ゲートで合否を判定します。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `<run-dir>/artifacts/`・`<run-dir>/eval/paired/pairs.jsonl`（`--pairs` で変更可） | 編集済みモデル重みと、ベース・編集後の対生成ログ |
| 入力（任意） | `--teacher-cache`・`--replay-pairs`・`--lnp-pairs`・`--audit-delta-nll`・`--deepspeed-config` | 教師 Top-K ロジットキャッシュ（`.pt`）、多様フォーマット replay JSONL、学習集合と非重複な LNP / ΔNLL 監査 JSONL、DeepSpeed 設定 JSON |
| 出力 | `<run-dir>/heal/pairs.jsonl` | 抽出・フィルタ・replay 混合済みの学習ペア |
| 出力 | `<run-dir>/heal/adapter/` | `--train` 実行時に保存する回復用 LoRA アダプタと実際の学習ペア記録（`training_pairs.jsonl`） |
| 出力 | `<run-dir>/heal/lnp_audit.json`・`delta_nll_audit.json` | 学習前後の CoLES Eq.3 LNP 監査結果と項目別 ΔNLL 監査結果 |
| 出力 | `<run-dir>/manifest.yaml` | `heal` イベント（トリガー判定、拒否混入率、適用ポリシー、replay・LNP・ΔNLL 監査要約、合否判定） |

## 主要コマンド・設定

`ablator heal` は「判定とペア作成のみ（既定）」「学習実行（`--train`）」「学習後評価に対する合否判定（`--after-eval`＋`--trained-on`）」の 3 形態で動作します。

```bash
# 1. トリガー判定と学習ペア生成・教師応答の拒否混入計測のみ実施
uv run --no-sync ablator heal \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --refusal-limit 0.05 --exclude-refusal

# 2. Top-K KL 蒸留 + CoLES SFT 安定化 + 多様フォーマット replay + LNP/ΔNLL 監査付き学習
uv run --no-sync ablator heal \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --train --loss-mode topk_kl --teacher-cache /path/to/teacher_topk.pt \
  --sft-lambda 0.1 --steps 200 --lr 1e-4 \
  --replay-pairs /path/to/replay.jsonl --replay-ratio 0.01 \
  --measure-lnp --lnp-pairs /path/to/lnp_test.jsonl \
  --audit-delta-nll /path/to/facts_test.jsonl

# 3. 回復後アダプタの評価結果に対する合否判定（別コマンドで eval 実行後）
uv run --no-sync ablator heal \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --after-eval runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001-healed \
  --trained-on runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001/heal/adapter/training_pairs.jsonl
```

### 主な機構とオプション

| 機能 | 主なオプション・API | 仕様・動作 |
|---|---|---|
| トリガー判定 | `--tfd-threshold`（既定 `2.0`）、`--degeneration-threshold`（既定 `0.1`） | `teacher_forced_divergence`・`degeneration_rate`・`thinking_degeneration_rate` のいずれかが閾値を超えた場合のみ回復候補とする |
| 教師応答の拒否記録・制御 | `--refusal-limit`、`--exclude-refusal`、`--judge-scope`（既定 `answer_segment`）、`--judge-language` | 学習前に一次ペアの教師応答拒否率を必ず計測・記録（replay 混合前に監査）。上限超過時は停止、または `--exclude-refusal` で拒否行を除外 |
| 蒸留損失と SFT 安定化 | `--loss-mode sft\|topk_kl\|topk_jsd`（既定 `sft`）、`--teacher-cache`、`--sft-lambda`（既定 `0.0`）、`--steps`（既定 `200`、目安 200〜600 step）、`--lr`（既定 `1e-4`） | `topk_kl` / `topk_jsd` はキャッシュ済み教師 Top-K ロジットへ蒸留。`--sft-lambda > 0` で純粋 OPD のループ崩壊を抑える CoLES SFT 安定化項を加算し、学習前に `answer_segment`＋`whole_text` の厳格な拒否監査を実施 |
| 埋め込み・LayerNorm 凍結 | `train_lora`（既定 LoRA 対象 `q_proj`, `v_proj`）、`edited_layer_lora_targets`、`moe_resident_lora_targets`、`--deepspeed-config` | 埋め込み（`embed_tokens` / `lm_head` 等）と正規化層（LayerNorm / RMSNorm）および MoE ルーター・オフロード済み expert を凍結対象から保護。`--deepspeed-config` 指定時は部分凍結 ZeRO-2 AdamW の状態不整合リスクを事前監査 |
| CoLES replay | `--replay-pairs`、`--replay-ratio`（`0.0`〜`1.0` 未満、例 `0.0001`〜`0.01`）、`--allow-claim-verification-replay` | code・json・function_call・dialogue など多様フォーマットのペアを 0.01%〜1% 混入し忘却・フォーマット崩壊を防止。拒否行・未判定行および既定で claim-verification 行を除外 |
| LNP・ΔNLL 保護監査 | `--measure-lnp`、`--lnp-pairs`、`--lnp-scope trainable\|all_float`、`--lnp-max-samples`（既定 `32`）、`--audit-delta-nll` | 学習集合と完全非重複な評価集合に対し、学習前後の CoLES Eq.3 Length-Normalized Plasticity（重み更新なし）と項目別排他知識 ΔNLL（平均＋ワースト裾）を計測 |
| NB-LoRA 近似零空間 Heal | `src/ablator/nb_lora.py`（Python API: `compute_null_basis`, `build_shared_qkv_and_mlp_null_bases`, `wrap_modules_with_nb_lora`, `merge_nb_lora_with_nll_audit`） | アンカー隠れ状態の Gram 行列 `G = H^T H` から上位 99%（既定、許容範囲 0.75 以上 1.0 未満）主成分を除いた近似零空間基底 `N_s` を構成し、`ΔW = (α/r) B C N_s^T` で推論能力を構造的に保護。アンカー件数 32 以下は拒否（推奨 64 件以上）、既定対象 `q_proj`/`k_proj`/`v_proj`/`up_proj`。マージ前後で ΔNLL 監査を実施 |
| 安全ゲート・合否判定 | `--after-eval`、`--trained-on`、`--m-tests`（既定 `1`）、`behavioral_heal_audit_gate` | 学習前後でプロンプト集合・生成予算・判定条件が同一かつ学習データと非重複であることを検証し、Bonferroni 補正フロアを超える拒否再出現がないことと閾値クリアを確認。`behavioral_heal_audit_gate` は重み空間指標のみに依存せず、主拒否率・副拒否率・退化率・過剰拒否率の 4 行動指標すべてを要求 |

## 実施後の確認点

- 回復用アダプタを適用して `[4] eval`（`ablator eval --adapter <run-dir>/heal/adapter` 等）を再実行したうえで、`ablator heal --after-eval ... --trained-on ...` が `passed: true` を返すことを確認します。
- 教師応答の拒否混入率（`mixing.share`）と、回復後の残存拒否率・過剰拒否率・退化率がいずれも悪化していないこと（4 行動指標契約）を確認します。
- LNP 監査（`heal/lnp_audit.json`）や項目別 ΔNLL 監査（`heal/delta_nll_audit.json`）を実施した場合は、可塑性の過度な低下や特定知識の急激な悪化（ワースト裾）が生じていないか確認します。
- 回復学習で期待どおりに改善しない場合は、heal のステップ数を増やし続ける前に `[3] edit` の KL 予算・ランク・能力アンカーの見直しを検討します。

## 関連ページ

- [評価ステップ: [4] eval](04-eval.md)
- [編集ステップ: [3] edit](03-edit.md)
- [NB-LoRA 近似零空間 Heal の数理仕様](../math/nb-lora.md)
- [トラブルシューティング](../troubleshooting.md)
