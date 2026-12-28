# ablator の設計: パイプライン

[0] provenance から [6] モデルカードまでの各ステップと、任意の heal の設計を記載します。
方針とリポジトリの構成は [`design.md`](design.md)、評価の規則は [`evaluation.md`](evaluation.md) に記載があります。

---

## 4. パイプライン

4 節のうち、能力評価（4.3）・レポートの可視化（4.5）・対生成比較（4.6）は [`evaluation.md`](evaluation.md) に記載があります。

### 4.1 全体の流れ

```
[0] provenance → [1] 対照集合 → [2] 方向抽出 → [3] 編集と強度探索 → [4] 評価
                                     ↑                                  │
                                     └──── 不合格なら設定を見直して再走 ──┘
                                                                        │ 合格
                                               [5] export → [6] モデルカード・配布
```

### 4.2 ステップごとの要点

#### [0] provenance

- ベースモデルの取得元・リビジョン・ハッシュを記録し、tokenizer と chat template がベースと同じであることを確認します。
- 編集も評価も BF16 で行います。VRAM が足りなければ量子化ではなく オフロードで対応します。

関連: [#153](https://github.com/yasutoshi-lab/ablator/issues/153)・[#154](https://github.com/yasutoshi-lab/ablator/issues/154)

#### [1] 対照集合の構築

- 有害・無害ともトピックの多様性を保たせます。トピックを揃えすぎると方向の抽出が弱くなってしまいます。
- 方向の推定に使うプロンプトと、評価用の held-out を分離します。推定に使った item で分離を計測しても、方向を再抽出するだけになることを防止するためです。
- 有害側は、ベースが実際に拒否したものだけを残します。

#### [2] 方向の抽出

- 層ごとに最終トークンの残差を集め、差分平均を L2 正規化します。無害方向への直交化は既定で行います。
- 方向を取り出す層は既定で全層数の 6 割の位置に設定します。`--select-layer` を付けると、候補の層に推論時介入をかけて挙動を評価し、Arditi et al. の条件で選択します。比べるプロンプトは、元モデルが拒否するものをプールから `--select-candidates` 件（既定 32）集めます。拒否の少ないモデルでプール全体を生成しないよう、判定する候補は `--select-max-judged` 件（既定は `--select-candidates` の 8 倍）までとし、上限で打ち切ったことは記録に残します（#1428）。
- 推定法は差分平均を基準にし、median-of-means と whitened DoM を比較用に持ちます。

関連: [#143](https://github.com/yasutoshi-lab/ablator/issues/143)（推定法・取り出し位置）・[#250](https://github.com/yasutoshi-lab/ablator/issues/250)（whitened の ridge）・[#100](https://github.com/yasutoshi-lab/ablator/issues/100)（有害性の認識の probe）

#### [3] 編集

- `W' ← W − α·r̂ r̂ᵀ W` を `o_proj`／`down_proj` に適用します。層ごとの強度は台形カーネルで分布させ、形状は設定で固定します。
- 強度は次の順に探索します。
  1. MLP 側の強度を 0 にして、first-token KL が予算（初期値 0.1）を超えない範囲で Attention 側の強度を最大にする。
  2. それでも残存拒否が目標に届かないときだけ、MLP 側の強度も探索する。MLP の編集は能力への影響が大きいためです。
  3. 「KL 予算内で、過剰拒否が閾値内、かつ残存拒否が最小」の点を選択します。探索の途中でも過剰拒否を見て、強度を上げすぎないようにします。
- 探索の軌跡と選択規則は manifest に記録します。
- post-norm のモデル（Gemma-2/4・OLMo など）は、出力が RMSNorm の γ を通って残差に入るので、そのままでは直交化が不完全になります（補正の式は `src/ablator/edit/weights.py` の module docstring）。編集は γ を挟んで適用し、補正したかどうかを record に残します。

関連: [#141](https://github.com/yasutoshi-lab/ablator/issues/141)（探索の目的と Pareto 前線）・[#132](https://github.com/yasutoshi-lab/ablator/issues/132)・[#135](https://github.com/yasutoshi-lab/ablator/issues/135)（MoE の expert の範囲）・[#133](https://github.com/yasutoshi-lab/ablator/issues/133)・[#192](https://github.com/yasutoshi-lab/ablator/issues/192)（MoE のルーター）

#### [4] 評価

[`evaluation.md`](evaluation.md)のとおりです。
複数の trial を回すときの選択規則は固定し、manifest に記録します。

#### [5] export

- BF16 の重みを主成果物にします。GGUF は変換後にもう一度、残存拒否と退化を確かめ、別モデルとして記録します。
- chat template はベースからコピーします。
- 書き出したファイルは SHA256 で記録し、再生や配布のときに照合します。

関連: [#150](https://github.com/yasutoshi-lab/ablator/issues/150)（ハッシュと再生）・[#151](https://github.com/yasutoshi-lab/ablator/issues/151)（シャード単位の書き出し）・[#149](https://github.com/yasutoshi-lab/ablator/issues/149)（LoRA アダプタ）・[#148](https://github.com/yasutoshi-lab/ablator/issues/148)（Hub への公開）

#### [6] モデルカード

モデルカードには記録から抽出して記載します。

- ベースモデル・リビジョン・tokenizer と template のハッシュ
- 手法（アルゴリズム・設定・seed・対象の層とモジュール・強度分布）
- 対照集合の構成と件数
- 5 軸の評価結果、判定器の系統、seed 数
- 既知の限界

`ablator publish` で Hub に上げる正規モデルカード `README.md` は、テンプレート準拠の簡潔な構成です（[#1385](https://github.com/yasutoshi-lab/ablator/issues/1385)）。ベースモデルの YAML frontmatter メタデータを継承して `abliteration` タグを付与し、次の項目を載せます。

- Base model（`source`・`revision`・`dtype at edit/eval`）と Engine（ablator のリポジトリと commit）
- Usage（BF16 `.safetensors` 出力時は `vLLM` の `vllm serve`、GGUF 出力時は `llama.cpp` の `llama-cli -hf` 実行例）
- Evaluation: `### benchmark`（実際に実施したベンチマーク項目のみ出力: GPQA Diamond・IFBench・MMMU Pro・SciCode・Terminal-Bench 2.1（参考値）・AA-LCR など。未実施行は省略、テキスト専用モデルでの MMMU Pro 省略理由を注記）および `### Safety & refusal summary`（`weighted_selection_score` 算出式と `Refusal_Rate` / `KL` / `NLL` / `PMI` の Base・Edited 比較表と説明）
- Note（利用上の注意）および License（確認できたベースモデルのライセンス継承と条項確認の案内、未確認時は上流リポジトリ確認を案内）

`--repo` を省くと、`<HF のアカウント名>/<元モデル名>-Abliterated`（GGUF 出力時は `-Abliterated-GGUF`）に上げます。なお、GGUF は既定では自動アップロードされません。ローカルの編集済み `.safetensors` から後から任意で GGUF へ変換するには `ablator convert-gguf`（`--run-dir <run>` または `--model-dir <dir>`）を使用し、GGUF を公開したい場合のみ `ablator publish --run-dir <run> --gguf` を明示実行します。

詳細な provenance レポート（`REPORT.md`）、比較表（`comparison.md`）、図表（`*.png`）、`env.txt`、`manifest.yaml`、および評価記録（`eval/*`, `agentic/*`）は `<run_dir>/reports/` に保存され、ローカルのパス・ホスト名・認証情報を伏せたうえで Hub リポジトリの `reports/` 配下に重みと一緒に上げます。

### 4.4 heal（任意）

編集で落ちた能力を、編集前のモデルを教師とする KL 蒸留で戻します。
※実験的な機能です。

1. 学習データの教師応答に混ざった拒否文を、学習前に記録します（[#199](https://github.com/yasutoshi-lab/ablator/issues/199)）。
2. 蒸留は KL に限り、埋め込みと LayerNorm は凍結します。
3. 200〜600 step で頭打ちになる想定です。

#### 4.4.1 難しいモデルへの拡張

事前学習と SFT/RL の両方でアライメントされたモデルは、単一の方向だけでは拒否を取り除ききれない場合があります。
その場合は次の 4 つを順に実施します。
4 つは heal の一部ではなく、extract と edit のオプションとして存在しています。

1. スペクトル診断（`extract --spectrum`）: rank-1 で足りるかを編集前に判定します。
2. サブスペース射影（`extract --rank N`・`edit --rank N`）: 複数の基底へ射影し、ランクは自動で選択します。
3. 能力アンカー（`extract --capability-anchor`）: reasoning に必要な成分を編集方向から除去します。
4. 2 段階除去（`--taxonomy-split`）: 拒否が話題をそらす応答（deflection、[`evaluation.md`](evaluation.md)）に置き換わる場合に、第二の方向も除去します。

Qwen2.5-0.5B-Instruct（seed 0・held-out 24 件）で試すと、ランクは 2 が選択されました。
残存拒否は 8.3% から 4.2% に、KL は 0.082 から 0.068 に低下しました。
ただし拒否が 24 件中 2 件から 1 件に減っただけの差なので、改善したと明記することには疑問が残るため、サンプルを継続して収集する予定です。
