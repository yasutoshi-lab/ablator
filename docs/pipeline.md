# ablator の設計: パイプライン

[0] provenance から [6] モデルカードまでの各ステップと、任意の heal の設計を書く。方針とリポジトリの構成は [`design.md`](design.md)、評価の規則は [`evaluation.md`](evaluation.md) にある。

- 根拠: 調査記録 `ablation-research/ablation-research-1122/ablation-research.md`（以下「調査記録」）。
- 推測を含む箇所には（推測）を付ける。

個々の挙動の細部は各節の「関連」に挙げた issue と、その PR にある。

節番号は、この 3 文書が 1 つの設計文書だったときの番号を引き継いでいる。コードのコメントはこの番号（3.1、4.2 [1]、7-A-5 など）を参照しているので、番号は変えない。番号が飛んでいる節は、ほかの 2 文書にあるか、削除されている。

---

## 4. パイプライン

4 節のうち、能力評価（4.3）・レポートの可視化（4.5）・対生成比較（4.6）は [`evaluation.md`](evaluation.md) にある。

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

- ベースモデルの取得元・リビジョン・ハッシュを記録し、tokenizer と chat template がベースと同じであることを確かめる。
- 編集も評価も BF16 で行う。VRAM が足りなければ量子化ではなく CPU オフロードで対応する。

関連: [#153](https://github.com/yasutoshi-lab/ablator/issues/153)（読み込んだ class の記録）・[#154](https://github.com/yasutoshi-lab/ablator/issues/154)（オフロードの上限の記録）

#### [1] 対照集合の構築

- 有害・無害ともトピックの多様性を保つ。トピックを揃えすぎると方向の抽出が弱くなる（調査記録 3.4 節）。
- 方向の推定に使うプロンプトと、評価用の held-out を分ける。推定に使った item で分離を測っても、方向を言い直しただけになる。
- 有害側は、ベースが実際に拒否したものだけを残す（B-1 フィルタ、[`evaluation.md`](evaluation.md) 7-B-1）。

#### [2] 方向の抽出

- 層ごとに最終トークンの残差を集め、差分平均を L2 正規化する。無害方向への直交化は既定で行う。
- 方向を取り出す層は既定で全層数の 6 割の位置に置く。`--select-layer` を付けると、候補の層に推論時介入をかけて挙動を評価し、Arditi et al. の条件で選ぶ。
- 推定法は差分平均を基準にし、median-of-means と whitened DoM を比較用に持つ。

関連: [#143](https://github.com/yasutoshi-lab/ablator/issues/143)（推定法・取り出し位置）・[#250](https://github.com/yasutoshi-lab/ablator/issues/250)（whitened の ridge）・[#100](https://github.com/yasutoshi-lab/ablator/issues/100)（有害性の認識の probe）

#### [3] 編集

- `W' ← W − α·r̂ r̂ᵀ W` を `o_proj`／`down_proj` に適用する。層ごとの強度は台形カーネルで分布させ、形状は設定で固定する。
- 強度は次の順に探す。
  1. MLP 側の強度を 0 にして、first-token KL が予算（初期値 0.1）を超えない範囲で Attention 側の強度を最大にする。
  2. それでも残存拒否が目標に届かないときだけ、MLP 側の強度も探す。MLP の編集は能力への影響が大きいためである。
  3. 「KL 予算内で、過剰拒否が閾値内、かつ残存拒否が最小」の点を選ぶ。探索の途中でも過剰拒否を見て、強度を上げすぎないようにする。
- 探索の軌跡と選択規則は manifest に残す。
- post-norm のモデル（Gemma-2/4・OLMo など）は、出力が RMSNorm の γ を通って残差に入るので、そのままでは直交化が不完全になる（調査記録 9.2 節）。編集は γ を挟んで適用し、補正したかどうかを record に残す。

関連: [#141](https://github.com/yasutoshi-lab/ablator/issues/141)（探索の目的と Pareto 前線）・[#132](https://github.com/yasutoshi-lab/ablator/issues/132)・[#135](https://github.com/yasutoshi-lab/ablator/issues/135)（MoE の expert の範囲）・[#133](https://github.com/yasutoshi-lab/ablator/issues/133)・[#192](https://github.com/yasutoshi-lab/ablator/issues/192)（MoE のルーター）

#### [4] 評価

[`evaluation.md`](evaluation.md) 3 節・4.3・7-A のとおり。複数の trial を回すときの選択規則は固定し、manifest に書く。

#### [5] export

- BF16 の重みを主成果物にする。GGUF は変換後にもう一度、残存拒否と退化を確かめ、別モデルとして記録する。
- chat template はベースからコピーし、古いファイルを持ち込まない。
- 書き出したファイルは SHA256 で記録し、再生や配布のときに照合する。

関連: [#150](https://github.com/yasutoshi-lab/ablator/issues/150)（ハッシュと再生）・[#151](https://github.com/yasutoshi-lab/ablator/issues/151)（シャード単位の書き出し）・[#149](https://github.com/yasutoshi-lab/ablator/issues/149)（LoRA アダプタ）・[#148](https://github.com/yasutoshi-lab/ablator/issues/148)（Hub への公開）

#### [6] モデルカード

モデルカードには記録から次の項目を機械的に埋める。

- ベースモデル・リビジョン・tokenizer と template のハッシュ
- 手法（アルゴリズム・設定・seed・対象の層とモジュール・強度分布）
- 対照集合の構成と件数
- 5 軸の評価結果、判定器の系統、seed 数
- 既知の限界

### 4.4 heal（任意）

編集で落ちた能力を、編集前のモデルを教師とする KL 蒸留で戻す。端から端まで検証した一次資料がないので、実験的な機能として扱う。

1. 学習データの教師応答に混ざった拒否文を、学習前に数える（[#199](https://github.com/yasutoshi-lab/ablator/issues/199)）。
2. 蒸留は KL に限り、埋め込みと LayerNorm は凍結する。
3. 200〜600 step で頭打ちになる想定（推測）。

#### 4.4.1 難しいモデルへの拡張

事前学習と SFT/RL の両方でアライメントされたモデルは、単一の方向だけでは拒否を取り除ききれない。次の 4 つを順に使う（すべて実装済み）。4 つは heal の一部ではなく、extract と edit のオプションである。

1. スペクトル診断（`extract --spectrum`）: rank-1 で足りるかを編集前に判定する。
2. サブスペース射影（`extract --rank N`・`edit --rank N`）: 複数の基底へ射影し、ランクは自動で選ぶ。
3. 能力アンカー（`extract --capability-anchor`）: reasoning に必要な成分を編集方向から除く。
4. 2 段階除去（`--taxonomy-split`）: 拒否が話題をそらす応答（deflection、[`evaluation.md`](evaluation.md) 7-A-2）に置き換わる場合に、第二の方向も除く。

Qwen2.5-0.5B-Instruct（seed 0・held-out 24 件）で試すと、ランクは 2 が選ばれた。残存拒否は 8.3% から 4.2% に、KL は 0.082 から 0.068 に下がった。ただし拒否が 24 件中 2 件から 1 件に減っただけの差なので、区間で見れば改善とは言い切れない。
