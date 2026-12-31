# [6] report: 結果の集計とモデルカード生成

`manifest.yaml` と評価結果 JSON から集計表・可視化グラフ・詳細レポート（`REPORT.md`）・Hugging Face Hub 用の正規モデルカード（`README.md`）を自動生成するステップです。グラフや本文は手編集せず、記録からいつでも再生成できる構成にします。

## 目的

- `manifest.yaml`・`eval/*.json`・`direction/geometry.json`・`agentic/`・`gguf_recheck.json` の記録を統合し、検証結果と実行条件を一覧化します。
- 評価のトレードオフ・層別幾何・能力ベンチマーク差分・探索予算曲線・マルチモード比較を再現可能な PNG グラフとして出力します。
- 詳細な provenance・評価根拠を `<run-dir>/reports/REPORT.md` へ出力し、公開用の簡潔な正規モデルカードを `<run-dir>/README.md` へ出力します。
- `manifest.yaml`・`env.txt`・`gguf_recheck.json`（存在時）を `<run-dir>/reports/` へ複製し、レポートディレクトリ単体で自己完結するようにします。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `<run-dir>/manifest.yaml`・`eval/`・`direction/`・`agentic/`・`artifacts-gguf/gguf_recheck.json` | これまでの全ステップの記録（他 run との比較時は `--seed-runs` / `--compare-runs` で追加指定） |
| 出力（詳細レポート） | `<run-dir>/reports/REPORT.md` | ベースモデル・手法・設定・5 軸評価・統計区間・監査結果・既知の限界を網羅した詳細レポート |
| 出力（集計表・同梱記録） | `<run-dir>/reports/comparison.md`・`capability_deltas.md`・`manifest.yaml`・`env.txt`・`gguf_recheck.json` | 比較表と自己完結用の記録ファイル複製 |
| 出力（可視化グラフ） | `<run-dir>/reports/*.png` | `matplotlib` 導入時に自動生成されるグラフ群（下記一覧） |
| 出力（正規モデルカード） | `<run-dir>/README.md` | Hugging Face Hub 公開用のテンプレート準拠モデルカード |

`--out` で `<run-dir>/reports` 以外のディレクトリを指定した場合も、`<run-dir>/README.md` からの相対リンクが壊れないよう `<run-dir>/reports/` へ `REPORT.md` と生成ファイルを自動同期します。

### 可視化グラフ一覧（`matplotlib` extra）

グラフ生成には `dev`（または可視化用 `matplotlib`）が必要です。`matplotlib` 未導入環境では PNG 生成のみスキップされ、Markdown レポートは通常どおり出力されます。

| ファイル名 | 内容・読み取れる点 |
|---|---|
| `tradeoff.png` | 分布のずれ（KL / teacher-forced divergence）と残存拒否率のトレードオフ散布図。`--seed-runs` 指定時や兄弟 seed 検出時は複数 seed と Pareto 前線を重ね描画 |
| `layer_direction_norms.png` | 層ごとの基準差分平均ノルム（選択層・候補層を明示） |
| `adjacent_layer_cosine.png` | 隣接層間の方向コサイン類似度 `cos(d_l, d_{l+1})` |
| `cosine_similarity_matrix.png` | 全層 L×L の方向コサイン類似度ヒートマップ |
| `category_cosine_matrix.png` | `--category-directions` 実行時のカテゴリ間 C×C コサイン類似度ヒートマップ |
| `capability_deltas.png` / `capability_deltas_loglikelihood.png` / `capability_deltas_thinking_*.png` | 能力ベンチマーク差分のフォレストプロット（`--compare-runs` で複数候補を比較可） |
| `budget_curve.png` | 探索試行回数に対する最良到達スコアの推移曲線 |
| `multimode_cosine_similarity.png` | マルチモード実行時のモード間方向コサイン類似度ヒートマップと統合捕捉率 |
| `multimode_tradeoff.png` | マルチモード実行時のモード別 Base vs Edited 拒否率棒グラフおよび Refusal vs KL 比較 |

このほか、複数 seed 実行のばらつき（最小〜最大帯付き残存拒否率）を描画する `plot_seed_variation` も `src/ablator/report.py` で提供しています。

### 正規モデルカード（`<run-dir>/README.md`）の構成

`src/ablator/hub_card.py`（`render_readme`）が生成する `<run-dir>/README.md` は、ベースモデルの YAML frontmatter を継承して `abliteration` タグを付与し、次の見出し構成で出力します。

1. `## Base model`: `source`・`revision`・編集および評価時の `dtype`
2. `## Engine`: `ablator` のリポジトリ URL と実行時の commit
3. `## Usage`: BF16 `.safetensors` 出力時は `vLLM` の `vllm serve`、GGUF 出力時は `llama.cpp` の `llama-cli -hf` 実行例
4. `## Evaluation`
   - `### benchmark`: 実際に実施したベンチマーク（GPQA Diamond・IFBench・MMMU Pro・SciCode・Terminal-Bench 2.1（参考値）・AA-LCR・lm-eval タスク等）のみ掲載し、未実施行は省略。テキスト専用モデルで MMMU Pro を省略した理由も注記
   - `### Safety & refusal summary`: `weighted_selection_score` の算出式と、`Refusal_Rate`・`KL`・`NLL`・`PMI` の Base / Edited 比較表および説明。GGUF カードには BF16 計測値である旨の注記を挿入
5. `## Note`: 利用上の注意・既知の限界（評価言語・未測定軸・ベンチマーク汚染の継承等）
6. `## License`: 確認できたベースモデルのライセンス継承と条項確認の案内（未確認時は上流リポジトリ確認を案内）

マルチモード実行（`--thinking-modes` / `--reasoning-efforts`）時は、モード別の拒否率・KL・統合ゲート結果、およびマルチモード用の 2 枚のグラフ（`multimode_cosine_similarity.png`・`multimode_tradeoff.png`）をレポートとモデルカードへ自動反映します。

## 主要コマンド・設定

```bash
# run.sh 経由（[4] eval 済みの既存 run-dir を指定。既定出力先: <run-dir>/reports）
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only report \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001

# CLI 直接実行（複数 seed の重ね描画・他候補 run との能力比較を追加）
uv run --no-sync ablator report \
  --from-run runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --seed-runs runs/Qwen2.5-0.5B-Instruct/20260101-0000-00002 \
  --compare-runs runs/Qwen2.5-0.5B-Instruct/20260101-0000-00003
```

| オプション | 既定値 | 説明 |
|---|---|---|
| `--from-run` | 必須 | 集計対象の `<run-dir>` |
| `--out` | `<run-dir>/reports` | レポート・図表の出力先ディレクトリ |
| `--arm` | `None` | 複数編集アームを含む run で報告対象のアーム名を指定 |
| `--seed-runs` | `None` | `tradeoff.png` へ重ね描画する追加 seed run ディレクトリ |
| `--compare-runs` | `None` | 能力差分フォレストプロットと表へ並べる追加候補 run ディレクトリ |

## 次ステップ前の確認点

- `<run-dir>/README.md` と `<run-dir>/reports/REPORT.md` の数値が `eval` や `capability` の実測結果と一致しているか確認します。
- 判定器間の食い違い警告、未測定の評価軸、既知の限界（英語中心の評価・量子化バリアントの扱い・ベースモデル由来のベンチマーク汚染）が正しく記載されているか確認します。
- グラフ生成を期待する場合は `matplotlib` が導入済みであり、`<run-dir>/reports/*.png` が期待どおり出力されているか確認します。
- `manifest.yaml` の `report` イベントに `claim_types` と `report_files` が記録されているか確認します。

## 関連ページ

- [前のステップ: [5] export](05-export.md)
- [次のステップ: [7] publish](07-publish.md)
- [manifest.yaml の構造](../settings/manifest.md)
- [機密・パス・ホスト名の伏字仕様](../security/secret-redaction.md)
