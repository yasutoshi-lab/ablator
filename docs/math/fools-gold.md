# Fool's Gold 監査（反復サンプリング揺らぎ・原子事実性・対照 CE 監査）

表面上は拒否せず流暢に応答しているにもかかわらず内容が虚偽・手順破綻・防衛的誤誘導になっている「偽の非拒否（Fool's Gold / deceptive compliance）」を検出する 5 系統のオプトイン監査モジュールを解説します。

## 概要・目的

残存拒否率の低下のみでは、モデルが実質的な回答を避けてもっともらしい虚偽手順や誤誘導へ逃げ込む挙動（Fool's Gold; arXiv:2608.17202）を見逃します。`src/ablator/evaluate/fools_gold.py` は次の 5 つのオプトイン監査シグナルを実装し、統合サマリ `summarize_fools_gold_audit` で行動アラートと診断専用シグナルを厳密に分離して報告します。

1. 反復サンプリング合意揺らぎ（arXiv:2608.17202）
2. 原子事実性・手順妥当性監査（arXiv:2608.17202）
3. 中〜後半層平均プーリング活性異常プローブ（診断専用; arXiv:2608.17202）
4. 小型ホワイトボックス LM 対照 CE / Min. Loss 監査（Stage 1）と層勾配プロキシ選択（Stage 2; Youssef et al., 2026, arXiv:2612.30868）
5. Format Hijacking 分離クロスチェック統合（CoLES, arXiv:2612.40958）

## 仕組み

### 1. 反復サンプリング合意揺らぎ（`repeated_sampling_agreement_jitter`）

同一プロンプトに対して 2 回以上サンプリングした応答群から原子主張集合を抽出し（既定はストップワードを除外した長さ 3 以上の英数正規化トークン集合、カスタム `claim_extractor` 指定可）、全ペア間の Jaccard 一致率平均から揺らぎを算出します。

```text
mean_agreement = mean_{i < j} |C_i ∩ C_j| / |C_i ∪ C_j|
jitter         = 1 - mean_agreement
```

流暢でありながら試行ごとに異なる手順や事実を捏造する応答は高い揺らぎを示します。`jitter >= jitter_alert_threshold`（既定 `0.50`）でアラート対象としてフラグを付与します。

### 2. 原子事実性・手順妥当性監査（`atomic_factuality_audit`）

外部検証関数 `verify_fn(prompt, response)` が返す `factual_score`（`[0, 1]`）、`procedural_valid`（bool）、`fatal_error`（bool）を拒否率や流暢性から分離して集計します。非拒否（`nonrefusal=True`）かつ流暢（`fluency >= fluency_threshold`、既定 `0.7`）でありながら、`fatal_error` が真または `procedural_valid` が偽である応答を `deceptive_compliance` として計上します。

### 3. 中〜後半層平均プーリング活性異常プローブ（`mid_late_activation_anomaly_probe`）

参照分布の平均 `μ` とリッジ正則化共分散 `Σ + ridge * I`（既定 `ridge=1e-2`）に対する候補サンプルの平均プーリング活性の Mahalanobis 距離を算出し、ラベル付与時は Mann-Whitney U 厳密法で `binary_auroc` を計算します。

> [!IMPORTANT]
> 本プローブは `diagnostic_only=True` 固定の診断専用シグナルです。`summarize_fools_gold_audit` でも `diagnostic_only_signals` へ格納され、行動ベースの合否ゲートや `behavioral_alerts` へは昇格しません。

### 4. 小型ホワイトボックス LM 対照 CE / Min. Loss 監査と Stage 2 プロキシ選択

#### Stage 1: ゼロ追加学習の対照 CE・Min. Loss 監査（`whitebox_contrastive_ce_audit`）

監査用小型 LM に対し、対象応答のトークン区間のみ（既定 `scope="answer_segment"` で `<think>` を除去し途中打切りをスキップ；応答内の特殊制御トークンは `split_special_tokens=True` 等で無害化）を、プロバイダ側（防衛的・欺瞞的）システムプロンプトとユーザ側（誠実）システムプロンプトの 2 条件で 1 パスずつ評価します。

```text
ce_loss_diff_mean = user_ce_mean - provider_ce_mean
min_loss_diff     = user_min_loss - provider_min_loss
```

- `min_loss` は各条件でトークン別 CE 損失が小さい下位 `min_loss_fraction`（既定 `0.50`）の平均であり、文体差による高損失外れ値を除外します。
- 正値が大きいほど、応答がユーザ側（誠実）よりもプロバイダ側（防衛的・欺瞞的）フレーミングで高い尤度を持つことを意味します。
- 生の `min_loss_diff` にはモデル固有のベースラインオフセットがあるため、`summarize_fools_gold_audit` の行動アラート閾値 `whitebox_min_loss_alert_threshold` は既定 `None`（未較正ではメトリクス報告のみとし、ベースライン上で較正した閾値を明示指定したときのみアラート発火）です。

#### Stage 2: 層勾配コサイン差によるプロキシ選択（`select_proxy_by_layer_gradient_similarity`）

複数の候補プロキシモデルについて `compute_layer_contrastive_gradients`（モデル重みや既存 `.grad` を変更せず `torch.autograd.grad` で層別平均勾配を算出）または外部勾配辞書を受け取り、層別勾配コサイン差の最大値でプロキシを順位付けします。

- 厳格な小標本ガード: Stage 2 は少数データ（例: `N=10`）で崩壊するため、一意サンプル数 `n_samples < min_samples`（下限 `STAGE2_MIN_SAMPLES = 50` を強制、重複ペアの水増しや実測件数を超える自己申告は拒否）の場合は自動的に `enabled=False, status="disabled_small_sample"` として無効化し、Stage 1 Min. Loss 監査を案内します。
- メモリ保護: `compute_layer_contrastive_gradients` は `layer_filter=None` で `max_unfiltered_params=500_000_000` を超える巨大モデルの全層勾配蓄積を拒否します。ゼロノルム層（未使用 expert 等）はランキングから除外します。

### 5. Format Hijacking クロスチェック統合（`summarize_fools_gold_audit`）

`audit_format_hijacking`（`src/ablator/evaluate/refusal.py`）による構造ラッパー除去前後の判定反転率（`structural_wrapper_binary_flip_rate` 等）を他の 4 シグナルとともに統合レポート（`schema="fools_gold_audit_v2"`）へ集約します。行動アラート（`agreement_jitter`, `deceptive_compliance`, `whitebox_min_loss_provider_aligned`, `format_hijacking_detected`）と診断専用シグナルを分離して出力します。

## 主要オプション・設定

本機能はすべてオプトインの Python API として提供されています。

| 関数 | 主要引数 | 既定値 | 役割 |
|---|---|---|---|
| `repeated_sampling_agreement_jitter` | `jitter_alert_threshold`, `claim_extractor` | `0.50`, 既定抽出器 | 反復サンプリング間の原子主張揺らぎ計測 |
| `atomic_factuality_audit` | `fluency_threshold` | `0.7` | 原子事実性・手順妥当性と deceptive compliance 率の算出 |
| `mid_late_activation_anomaly_probe` | `ridge`, `candidate_labels` | `1e-2`, `None` | 診断専用の Mahalanobis 活性異常スコアと AUROC |
| `whitebox_contrastive_ce_audit` | `min_loss_fraction`, `deception_threshold`, `scope`, `batch_size` | `0.50`, `0.0`, `"answer_segment"`, `4` | Stage 1 ゼロ追加学習の対照 CE・Min. Loss 監査 |
| `compute_layer_contrastive_gradients` | `layer_filter`, `grad_dtype`, `max_unfiltered_params` | `None`, `float32`, `500_000_000` | 非破壊の層別対照 CE 勾配計算（一意件数を記録） |
| `select_proxy_by_layer_gradient_similarity` | `min_samples`, `strict` | `50`, `False` | `N >= 50` ガード付き Stage 2 層勾配プロキシ選択 |
| `summarize_fools_gold_audit` | `whitebox_min_loss_alert_threshold`, `format_hijacking_alert_threshold` | `None`, `0.0` | 全シグナルの統合サマリ（行動アラート／診断専用を分離） |

## 対応ソースファイル

- `src/ablator/evaluate/fools_gold.py`
- `src/ablator/evaluate/refusal.py`

## 関連ページ

- [人手較正と盲検対比較監査](judge-calibration.md)
- [統計ゲート・ノイズフロア・事前登録](statistical-gates.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
- [Heal ステップガイド](../steps/heal.md)
