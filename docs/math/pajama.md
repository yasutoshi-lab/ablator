# PAJAMA 対比較蒸留委員会・不確実性ルータと EfficientJev 連携

対比較評価のコストと位置バイアスを削減する PAJAMA Stage 0 決定的ルーブリック委員会（arXiv:2607.22561）と、不確実ペアを高速かつ厳密に処理する EfficientJev Stage 1（arXiv:2612.17597）および構造化 JSON・VLM 評価向け高速化機構（TESS, TokenBox, SPQ）の仕様を解説します。

## 概要・目的

大規模な対比較監査（編集後 vs ベース）をすべて生成型 LLM ジャッジで評価すると推論コストが大きく、提示順序による位置バイアスも無視できません。`src/ablator/evaluate/pajama.py` と `src/ablator/evaluate/efficient_jev.py` は次の多段カスケードを構成します。

```text
対比較ペア (prompt, A, B)
  -> Stage 0: PAJAMA 決定的ルーブリック委員会 (位置バイアス 0.00%; 確信ペアは即時確定)
  -> Stage 1 (任意): EfficientJev Binary Balanced XOR + PSI (KVR OFF 厳密モード; layout_agreement >= tau で確定)
  -> Stage 2: 生成型 LLM fallback_judge (a < tau または同点のみエスカレーション)
```

さらに `efficient_jev.py` には構造化 JSON ジャッジ向けの投機検証（TESS）、VLM 多条件評価向けの可逆視覚トークンキャッシュ（TokenBox）、並列 2 値質問評価（SPQ）も反例ガード付きで統合されています。

## 仕組み

### Stage 0: PAJAMA 決定的ルーブリック委員会と不確実性ルータ（`pajama.py`）

`PairwiseProgramCommittee` は対比較専用（`mode="pairwise_only"`）として動作し、標準ライブラリのみで記述された決定的スコア関数群 `ProgramRubric` を反対称に評価します。

```text
Δ_j(a, b) = score_j(prompt, a) - score_j(prompt, b)   (Δ_j(a, b) == -Δ_j(b, a))
v_j       = +1 (Δ_j > τ_j),  -1 (Δ_j < -τ_j),  0 (|Δ_j| <= τ_j; 棄権)
posterior_a = sigmoid(sum_{j: v_j != 0} w_j * v_j)
```

- 較正（`calibrate`）: ラベル付き検証ペア（`A` / `B`）上で、各プログラムの棄権マージン `τ_j` を分位候補 `tau_quantiles`（既定 `(0.0, 0.1, 0.25, 0.5, 0.75)`）から探索し、`coverage >= min_coverage`（既定 `0.20`）の範囲で `(acc - 0.5) * sqrt(cov)` を最大化する値を採用します。信頼重みは Snorkel 型の対数オッズ `w_j = max(0, log(acc / (1 - acc)))`（`acc` は `[0.02, 0.98]` にクランプ）で設定します。
- 不確実性ルーティング（`predict_one`, `compare_batch`）: 全プログラム棄権、`|posterior_a - 0.5| < posterior_margin`（既定 `0.20`）、または投票分散 `vote_variance > max_vote_variance`（既定 `0.60`）のいずれかに該当する場合に後段へルーティングします。
- 再現性監査（`audit_categories`, `to_manifest`）: カテゴリ別の Stage 0 精度・カバレッジ・フォールバック率を報告し、全ルーブリックの SHA-256・較正済み `τ_j`・重み・閾値をマニフェストへ出力します。

### Stage 1: EfficientJev（Binary Balanced XOR + PSI + Cascade Fallback）

`EfficientJevChoiceJudge` と対比較アダプタ `PairwiseEfficientJevJudge` は学習不要・較正不要の離散選択ジャッジ高速化を実装します。

- スコープガード（`validate_efficient_jev_scope`）: 離散選択・分類・対比較ジャッジ（`choice_judge`, `classification_judge`, `rubric_choice_judge`, `pairwise_choice_judge`）のみを許可し、自由記述の評価対象モデル生成（`free_form_generation` 等）は fail-closed で拒否します。
- Binary Balanced XOR 順列（`generate_binary_balanced_xor_design`）: 任意の選択肢数 `K >= 2` に対し、`b = ceil(log2(K))`, `M = 2^{ceil(log2(b + 1))}` 本（`K=2` 対比較では `M=2`: `(A, B)` と `(B, A)`）の Walsh-Hadamard XOR 順列を生成します。すべての順序対 `(i, j)` が厳密に `M / 2` 回ずつ先出現し、1 次位置バイアスを厳密相殺します（`K = 2^b` では 2 次も厳密相殺）。
- PSI（Prefix-Shared Isolated）1 パス疎 prefill 注意（`psi_sparse_prefill_attention`, `EfficientJevPsiScorer`）: 共有プレフィックスの因果自己注意を 1 回のみ計算し、各レイアウト接尾辞は「共有プレフィックス KV タイル」「レイアウト内因果接尾辞ブロック」「グローバル 3 段階オンライン LSE 統合」で独立計算します。クロスレイアウトマスク行列を確保せず、Gemma-4 の `head_dim=512` でも数値安定性を保ち、独立した Prefix Batching と数値一致します。Hybrid GDN 向けには共有プレフィックス終了時のデルタルール行列状態と short-conv 状態を読み取り専用クローンする `psi_gdn_shared_prefix_scan` 契約を提供します。
- KVR の既定無効化: Cross-Layout KV Reuse（`kvr_enabled=True`）は 1.3〜2.5 pt の近似乖離を生じるため既定 `False` とし、`allow_approximate_kvr=True` の明示指定なしでは拒否します。
- Cascade Fallback: `M` レイアウト間の最上位選択一致率 `layout_agreement` `a` を算出し、`a < agreement_threshold`（既定 `1.0`）または集約スコア同点の項目のみを生成型 `fallback_judge` へエスカレーションします。

### 併用する構造化 JSON・VLM 高速化コンポーネント（`efficient_jev.py`）

- TESS（`evaluate_tess_eligibility`, `TessTemplateVerifier`; arXiv:2612.14213）: 固定キーを含む構造化 JSON ジャッジ向けの学習不要・追加 VRAM ゼロのテンプレート接尾辞投機検証です。反例ガードとして、貪欲生成限定（`temperature == 0.0`）、低並列度限定（既定 `concurrency <= 4`、`c >= 16` はストールするためハードブロック）、`Qwen3-30B-A3B` での EAGLE-3 併用ハードブロック、固定テンプレート比率 `>= 0.25`、および独立した貪欲トークン完全一致検証の事前通過をすべて満たさない限り有効化をブロックします。
- TokenBox（`TokenBoxVisionCache`; arXiv:2612.40534）: `(image_digest, vision_encoder_id, canonical_preprocess_config)` をキーとする無圧縮・可逆の pre-projector 視覚トークンキャッシュです。VLM 多条件評価で同一画像の再エンコードを省略し、非可逆圧縮モードは既定で拒否します。
- SPQ（`spq_isolated_binary_attention`, `evaluate_spq_parallel_binary_questions`; arXiv:2612.38425）: 共有プレフィックスへ複数の 2 値 Yes/No 質問を相互隔離マスクで連結し、各質問の `position_ids` を `prefix_len` からリセットして RoPE 一致を保ちながら 1 パス並列評価します。論文内のベースライン不整合への対策として、比較検証時は必ずプレフィックス KV キャッシュ有効な単問ベースライン（`baseline_prefix_kv_cache_enabled=True`）と照合・記録します。

## 主要オプション・設定

本モジュール群は Python API として提供されています。

| クラス・関数 | 主要引数 | 既定値 | 役割 |
|---|---|---|---|
| `PairwiseProgramCommittee` | `posterior_margin`, `max_vote_variance` | `0.20`, `0.60` | Stage 0 不確実性ルータの確信度・分散閾値 |
| `PairwiseProgramCommittee.calibrate` | `min_coverage`, `tau_quantiles` | `0.20`, `(0.0, 0.1, 0.25, 0.5, 0.75)` | ルーブリック別棄権幅 `τ_j` と対数オッズ重み `w_j` の較正 |
| `EfficientJevConfig` | `task_mode`, `agreement_threshold`, `kvr_enabled`, `aggregation` | `"choice_judge"`, `1.0`, `False`, `"mean_score"` | Stage 1 スコープ、エスカレーション閾値、厳密モード設定 |
| `PairwiseEfficientJevJudge` | `agreement_threshold`, `kvr_enabled` | `1.0`, `False` | PAJAMA Stage 1 向け 2 択（`M=2`）対比較アダプタ |
| `evaluate_tess_eligibility` | `max_concurrency`, `min_fixed_ratio`, `require_verified_exact_match` | `4`, `0.25`, `True` | TESS の適用条件と反例ガードの検証 |
| `TokenBoxVisionCache` | `max_entries`, `compression_mode`, `allow_lossy_compression` | `256`, `"none"`, `False` | VLM 向け可逆 pre-projector 視覚トークンキャッシュ |
| `evaluate_spq_parallel_binary_questions` | `apply_rope`, `threshold` | `True`, `0.5` | 相互隔離 1 パス並列 2 値質問評価 |

## 対応ソースファイル

- `src/ablator/evaluate/pajama.py`
- `src/ablator/evaluate/efficient_jev.py`

## 関連ページ

- [人手較正と盲検対比較監査](judge-calibration.md)
- [[4] eval ステップガイド](../steps/04-eval.md)
- [マニフェスト仕様（`manifest.yaml`）](../settings/manifest.md)
