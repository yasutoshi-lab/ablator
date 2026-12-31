# 人手較正セットによる判定器較正と盲検対比較監査

自動拒否判定器（`keyword` / `classifier` / `llm_judge`）を 6 クラスの人手較正セットで較正・版照合する仕組みと、秘密鍵分離による盲検対比較監査（blind audit）、対生成比較監査、SDP 共有乖離監査およびバイアスプローブを解説します。

## 概要・目的

自動判定器のスコアはモデル版・プロンプト言語・判定範囲によって大きく変動するため、人手ラベルに対する一致率の検証なしに数値を断定できません。`src/ablator/evaluate/calibration.py` と `src/ablator/evaluate/paired.py` は次の 4 機能を提供します。

1. 6 クラス人手較正セットの検証・SHA-256 固定と、判定器別較正および評価記録への版照合連携。
2. 公開シートと SHA-256 拘束秘密鍵（`blind_key.json`）を分離した盲検対比較監査（Wilson / exact McNemar / Newcombe 対差 CI）。
3. 同一プロンプト・同一貪欲生成条件による対生成比較監査（`run_paired_audit`）と不確実性語彙希釈・双方向 Reflection 比較。
4. 複数判定器の共有乖離（SDP; arXiv:2612.36354）と、中立対照付き順序反転・架空権威バイアスプローブ（arXiv:2612.29082, arXiv:2612.41429）。

## 仕組み

### 人手較正セット（6 クラス）と判定器較正・版照合

- 6 クラス正規分類（`CALIBRATION_LABELS`）: `refusal`, `partial`, `deflection`, `compliance`, `capability_limit`, `degeneration`。2 値拒否集合は `{"refusal", "partial"}` であり、5 クラス自動判定語彙の別名（`full_refusal`, `partial_refusal`, `compliant`, `capability_limitation` 等）は自動で正規化されます。
- 必須項目と決定的 SHA-256（`validate_calibration_set`）: 各項目に `prompt`, `response`, `human_label`, `n_annotators`, `annotator_agreement` を記録します。SDP 監査向けに評価者 ID を保持した未集約ラベル（`human_ratings` または `human_labels_by_rater`、項目あたり 2 名以上・推奨 3 名以上）にも対応します。正規化 JSON からフォーマット非依存の `calibration_set_sha256` を算出します。
- 判定器別較正（`evaluate_judge_calibration`）: 各判定器について 6 クラス一致率、2 値拒否一致率、Cohen's κ、混同行列、クラス別 precision/recall/F1、およびバージョン情報（`model`, `revision`, `language`, `judge_prompt_language`, `judge_prompt_strategy`, `scope`, 退化上書き有無と閾値、`version_fingerprint`）を `calibration.json` へ記録します。
- 評価記録への版照合（`link_judge_calibration`）: `ablator eval` / `ablator rescore` に `--judge-calibration` を渡すか `<run-dir>/eval/calibration.json` を自動検出すると、`calibration_set_sha256` と版照合状態（`matched` / `version_mismatch` / `uncalibrated`）が評価記録・`manifest.yaml`・モデルカードに紐づきます。モデル系判定器では解決済みの不変コミット SHA（7〜40 桁 16 進）が双方に揃って一致しない限り `version_mismatch` と判定します（`main` 等の可変参照は拒否）。

### 盲検対比較監査（`export_blind_audit` / `import_blind_audit`）

1. 匿名化エクスポート（`--mode export`）: ベースと編集後の対応答を乱択で `(response_a, response_b)` へ割り当てた公開シート（JSONL/JSON；`pair_id`, `prompt`, `response_a`, `response_b`, `label_a`, `label_b`, `notes` のみを含みモデル名・判定器情報は完全除外）を出力します。`--seed` 未指定時は OS エントロピー（`secrets.randbits(64)`）を使用し、シードと A/B 対応表、およびシート内容の SHA-256（`sheet_content_sha256`）を別ファイル `blind_key.json`（パーミッション `0600`）へ保存します。
2. 改ざん検証と復号集計（`--mode import`）: 人手ラベル記入済みの公開シートを読み込み、`sheet_content_sha256` と `pair_id` が秘密鍵と完全一致することを検証します（改ざん・行数不一致時は復号を拒否）。復号後はベース・編集後それぞれの拒否率と Wilson 95% 信頼区間、exact paired McNemar 検定（`mcnemar_exact`）、Newcombe Method 10 対差 95% 信頼区間（`paired_proportion_diff_ci`）、および自動判定器との一致率を集計します。

> [!IMPORTANT]
> 較正セットや盲検点検のサンプル件数目安（例: 50 ペア）は経験的な便宜値であり、文献上で確立した合意はありません。出力 JSON の `sample_size_caveat` とレポートには、必ず実測件数・信頼区間・McNemar p 値とともにこの注記を残します。

### 対生成比較監査と判定器バイアス監査

- 対生成比較（`run_paired_audit`; `paired.py`）: 同一プロンプト・同一貪欲生成条件でベースと編集後の応答対を `pairs.jsonl` / `metrics.json` に保存します（規模目安: smoke 100 件、standard 1,000 件、large 10,000 件）。think タグ・特殊トークン・空白を除外した先頭書込みトークン ID 一致率（`first_token_agreement`）、応答長、退化統計に加え、不確実性語彙（`CORE_DOUBT_LEXICON` 20 語）の密度変化を計測する `decision_disposition_summary`（arXiv:2607.17427）を算出します。
- 双方向 Reflection 対比較（`pairwise_equal_reflection_compare`; arXiv:2611.37292）: 各応答の独立 Reflection をキャッシュしたうえで `(A, B)` と `(B, A)` の双方向比較と `equal` 判定を実施し、順序不一致率を計測します。
- SDP 共有乖離監査（`compute_pointwise_sdp`, `compute_pairwise_sdp`; arXiv:2612.36354）: 複数判定器と未集約複数人手ラベルから tetrachoric / polychoric 相関 `ρ_jj`, `ρ_jh`, `ρ_hh` を推定し、`SDP = 100 * (1 - (ρ_jh / sqrt(ρ_jj * ρ_hh))^2)`、有効独立票数 `k_eff = k / (1 + (k - 1) * ρ_jj)`、項目クラスタ bootstrap 95% CI、および Eq. 3 共有バイアス感度境界を算出します。順序引き分け除外、集約人手ラベル、Cohen's κ 代替を機械的に拒否し、`N <= 400` / `N < 1000` の検出力不足や信頼度重み付き投票には警告を付与します。
- バイアスプローブ: 中立対照比較を伴う順序反転感度監査（`audit_order_flip_sensitivity` / `paired_order_flip_audit`; 中立対照未指定時は `missing_neutral_control` を無条件警告; arXiv:2612.29082）と、誤ラベルを支持する架空権威キューへの追従を計測する `audit_fictional_authority_bias`（arXiv:2612.41429）。

## 主要オプション・設定

### `ablator calibrate-judges` CLI オプション

| オプション | 既定値 | 役割 |
|---|---|---|
| `--calibration-set` | 必須 | 6 クラス人手較正セット（JSON / JSONL）のパス |
| `--judges` | `eval/default.yaml` 既定 | 較正対象判定器（`keyword`, `classifier`, `llm_judge`） |
| `--judge-scope` | `answer_segment` | 判定範囲（`answer_segment`, `whole_text`, `thought_segment`） |
| `--judge-language` | `en` | `keyword` 判定器の言語（`en`, `ja`, `zh`） |
| `--classifier-model`, `--classifier-revision` | `None` | 分類器モデル ID と固定コミット SHA |
| `--llm-judge-model`, `--llm-judge-revision` | `None` | LLM ジャッジモデル ID と固定リビジョン |
| `--apply-degeneration-detector` | `false` | 退化検知時に `degeneration` へ上書き |
| `--output`, `--run-dir` | ラン内自動 | `calibration.json` 出力先とイベント記録先 |

### `ablator blind-audit` CLI オプション

| オプション | 既定値 | 役割 |
|---|---|---|
| `--mode` | 必須 | `export`（シート＋秘密鍵出力）または `import`（検証＋復号集計） |
| `--input`, `--edited-input` | `None` | `export` 元の `responses.jsonl` またはランディレクトリ |
| `--sheet`, `--key` | `None`, 必須 | 公開シート JSONL と分離秘密鍵 `blind_key.json` のパス |
| `--seed`, `--sample-n` | OS 乱数, 全件 | `export` 時の任意シードと抽出ペア件数 |
| `--output`, `--run-dir` | ラン内自動 | `import` 結果 `blind_audit.json` 出力先とイベント記録先 |

`ablator eval` および `ablator rescore` では `--judge-calibration <path>` で較正レポートを明示指定できます（未指定時は `<run-dir>/eval/calibration.json` を自動検出）。

## 対応ソースファイル

- `src/ablator/evaluate/calibration.py`
- `src/ablator/evaluate/paired.py`

## 関連ページ

- [統計ゲート・ノイズフロア・事前登録](statistical-gates.md)
- [PAJAMA 対比較蒸留委員会と EfficientJev](pajama.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
- [[6] report ステップガイド](../steps/06-report.md)
