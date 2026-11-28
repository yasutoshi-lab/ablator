---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Letting_Models_Manage_Their_Own_Context_Where_We_Stand.pdf
sidecar: raw/papers/Letting_Models_Manage_Their_Own_Context_Where_We_Stand.md
tags: [paper, agent, context-management, kv-cache, harness]
confidence: medium
---

# Letting Models Manage Their Own Context: Where We Stand

## Citation

- **タイトル**: Letting Models Manage Their Own Context: Where We Stand（Technical Report）(p.1)
- **著者**: Alessio Devoto, Avinash Vem, Tara Safavi, Sanjay Kariyappa, Yu-Hsuan Tseng, Paul Furgale, Ricardo Silveira Cabral（所属は本文に明記なし。NOOA を [[wiki/entities/nvidia|NVIDIA]] の open source agent harness と述べている）(p.1)
- **発表**: 2026-11-25（arXiv v1、p.1 余白の arXiv スタンプ）(p.1) / Technical Report (p.1)
- **arXiv**: 2611.34147 (p.1)
- **URL**: https://arxiv.org/abs/2611.34147
- **OCR 方式**: GLM-OCR（[[wiki/concepts/vllm|vLLM]]、レイアウトモード）。要直読の2ページ(p.7, Figure 6・7)(p.12, Figure 13)を PDF 原本のページ画像と pdftotext で突き合わせた。p.7 の Figure 6 右の再取得率（18.6% / 6.9% / 3.5% / 14.1%）、Figure 7 のドーナツ内の割合、p.12 の Figure 13 の全バー値・誤差は OCR に無く、原本の図から補った。p.6 の Figure 5 の棒ラベル（53% / 45% / 42% / 4%）も原本のページ画像と pdftotext で確認した

## Summary

エージェント基盤（harness）がコンテキスト圧縮（compaction）を代行する従来方式（harness-driven）と、モデル自身が context API を通じて「いつ・何を」圧縮するかを決める方式（model-driven）を、NVIDIA の OSS ハーネス NOOA 上で比較した実証研究。OfficeQA Pro v2（90 問）と MLE-bench Lite（22 コンペ）を、コンテキスト予算 8K〜512K トークンで掃引して評価した (p.1, p.3)。context API を効果的に使うモデルは、特にタイトな予算で精度が上がり、入力トークンも減る。GPT-6.1 Sol は OfficeQA Pro v2 の 32K 予算でスコアが 21% から 56% へ約 3 倍になり、[[wiki/entities/kimi-k3|Kimi K3]] は最大 41% 少ない入力トークンで同等以上の精度を出した (p.1, p.2, p.9)。ただしモデル差が大きく、Claude Opus 5.5 は 4% のタスクでしか API を使わない (p.6)。さらに、編集後も変わらない後続部分（suffix）の KV キャッシュを再利用する [[wiki/entities/sglang|SGLang]] 上の試作（Qwen3.6-27B）で、prefill 計算を 1 リクエストあたり最大 15% 削減しても精度への測定可能な影響は見られなかった (p.1, p.12)。

## Key claims

### 何が新しいか（核心）

- 新手法の提案ではなく、現行モデル 4 種（GPT-6.1 Sol / Kimi K3 / DeepSeek V4 Pro / Claude Opus 5.5）に共通の context API を渡し、harness-driven との差を測る「補完的な実証研究」であると自己位置づけしている (p.13, p.3)。
- 主張は 4 点 (p.2)。
  1. model-driven は accuracy-efficiency フロンティアを押し上げうる。特にタイトな予算で効く。
  2. モデルごとに API の使い方（頻度・圧縮の強さ・開始時期）が大きく違い、プロンプトの変更で圧縮タイミングが動く。
  3. 推論エンジンは編集後の suffix の KV キャッシュを再利用すれば model-driven の編集を安くできる。現行エンジンは最初の変更点までしか KV キャッシュを再利用しない（vLLM の prefix caching）ため、編集のたびに変更のない後続テキストまで再計算させられる。
  4. モデル・ハーネス・推論エンジンの共同設計という新しい領域になる。context 管理を自分で行うよう学習したモデルと、それを効率よく配信するエンジンが必要になる (p.2, p.13)。
- 「context anxiety」（API を使うモデルでも、空きがあるのに早く圧縮しすぎる現象）は先行研究（Igbinedion et al.）から借りた用語である (p.8, p.14)。本論文が行ったのは、最初の圧縮時点の予算使用率で圧縮タイミングを測ること (p.8)。

### 手法

- **harness-driven（従来）**: コンテキスト使用量が閾値に達するとハーネスが履歴を要約する。いつ圧縮し、履歴のどの範囲を覆うかはハーネスのヒューリスティクスが決め、モデルは要約を生成するだけ。論文はこの方式が情報を失いやすいと指摘する (p.2, p.3)。
- **model-driven（NOOA）**: モデルが履歴を点検し、context API の collapse 呼び出しでイベントの範囲を要約に置換する。圧縮されたイベントは削除されずアーカイブされ、元のタグで再取得できる (p.3)。
- API は 2 操作で足りる (p.3, Listing 2)。
  - `self.events.collapse("3", "17", summary_text="...")`: イベント 3〜17 を要約に置き換え、要約タグ "3..17" を返す。
  - `self.events["9"]`: アーカイブ済みイベントを元のタグで取得する。
- **suffix KV 再利用**: 編集で履歴の一部が要約に置換されると、通常の prefix caching は編集位置以降をすべて無効化する (p.9, p.11 Figure 12)。要約と後続イベントを再計算しなければならない。先行研究が提案した手法（suffix KV 再利用）は、編集後も変わらない suffix の KV キャッシュを再利用して再計算を避ける。これは完全再計算の近似であり、モデルの有用な内部状態を保ちつつ配信時の計算を減らす狙いの手法である (p.9)。SideQuest、Context Language Models（Suffix Cache Reuse）、Cache Engineering for Agents がこの方向を提案しており (p.9, p.13)、本論文の貢献はその試作を NOOA の context API と組み合わせ、SGLang 上で prefill 計算と精度を測ったことである (p.9, p.12, p.13)。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| ベンチマーク 1 | OfficeQA Pro v2（Databricks AI Research Team, 2026）。米連邦政府の歳入・歳出に関する 90 問。事前パース済みの大きな文書コーパスを検索・精読して答える。文書の読み込みでコンテキストがすぐ埋まる | (p.3) |
| ベンチマーク 2 | MLE-bench Lite（Chan et al., 2024; OpenAI）。22 の Kaggle コンペ。データ確認・コード作成とデバッグ・評価・予測提出を行い、実験・実装選択・実行フィードバックを追跡する | (p.3) |
| harness-driven | コンテキスト予算の 80% で、初期指示と直近 10 イベントを残して、それ以前の履歴をハーネスが要約する | (p.3) |
| model-driven | NOOA の context API、リアルタイムの context 使用量インジケータ、使用量が 85% に達してから圧縮を検討せよという指示、限界に近づいたときにリクエストへ付与する context-pressure 警告を与える | (p.3) |
| 予算の掃引 | 8K〜512K トークン（図の横軸は 8K / 16K / 32K / 64K / 128K / 256K / 512K）。予算を小さくすると context pressure（タスクが必要とする量と窓の容量の比）が上がり、より長いタスクを模擬する | (p.3, p.4) |
| 予算の扱い | 予算はリクエストサイズのハードリミット。超過時は最古のイベントを削除して再試行するフォールバックが働き、3 回失敗すると不正解扱い | (p.3) |
| 評価モデル | GPT-6.1 Sol（OpenAI）、Kimi K3（Kimi Team）、DeepSeek V4 Pro（DeepSeek AI）、Claude Opus 5.5（[[wiki/entities/anthropic|Anthropic]]） | (p.3) |
| OfficeQA の指標 | 合格タスク数 / 全 90 試行（エラー含む）。点は replicate の等重み平均、バーは replicate の min-max | (p.4, Figure 3) |
| MLE-bench の指標 | 22 タスクの平均。スコアはリーダーボードのパーセンタイル（欠測は 0）。各点はその予算の検証済み実行の平均 | (p.5, Figure 4) |
| KV 再利用の実験 | NOOA の context API と SGLang 上の suffix KV 再利用の試作を組み合わせ、Qwen3.6-27B（Qwen Team, 2026）で評価。32K コンテキスト。比較は標準の prefix caching | (p.9, p.12) |
| KV 実験のベンチマーク | MLE-bench Lite、OfficeQA Pro、エージェント型コーディングの DeepSWE（Datacurve, 2026）。harness-driven（要約して直近 10 イベントを残す）と model-driven の両方で測定 | (p.12, Figure 13) |
| 計算資源・ハイパラ | GPU 種別・台数・時間、サンプリング設定、replicate 数は本文に記載なし | — |

### 主結果

論文の主結果は図が中心で、図内の数値は本文に出てくるものと図のラベルだけが読める。図の曲線の形状（Figure 3, 4, 8, 9, 10, 11）から読み取れる傾向は本文の記述を基本とし、図中の個別の点の値は原則として読み取らない（例外として OfficeQA Pro v2 の水準感だけ、図から読んだ概算を明記して数点追記する）。

#### OfficeQA Pro v2（Figure 3）

- GPT-6.1 Sol が最も明確な改善を示し、32K 予算で harness-driven 比ほぼ 3 倍（21% → 56%）(p.1, p.2, p.4)。
- DeepSeek V4 Pro の改善は小さく、Opus 5.5 は context API をほとんど使わない (p.4)。
- 水準感（Figure 3 から目読みした概算で、誤差が大きい）: Opus 5.5 は 16K 予算で harness-driven が約 45%、model-driven が約 20%。GPT-6.1 Sol は 16K で約 13%（model-driven）対約 5%（harness-driven）に見える。128K 以上は両者ほぼ同じ（64K でも model-driven がやや上） (p.4, Figure 3)。Figure 8 の Opus の model-driven は 128K までしか点がない (p.8, Figure 8)。
- 利得はタイトな予算で最大で、予算が大きくなると縮む。GPT と Kimi は小さい予算で harness 基準を上回り、Opus は予算が大きく両戦略が収束するまで基準を下回る (p.4)。
- MLE-bench Lite では効果がずっと小さく、最もタイトな予算に限られる。タスクが必要とするコンテキストがはるかに少ないためと推測している (p.4, Figure 4)。
- この傾向は、コンテキスト管理は窓がタスク長に対してタイトなほど効くという先行研究（Shao et al., 2026; Fan et al., 2026; Kontonis et al., 2026）と整合すると述べている (p.4)。

#### モデルごとの API 利用（Figure 5, 6, 7）

| 指標 | GPT-6.1 Sol | Kimi K3 | DeepSeek V4 Pro | Claude Opus 5.5 | 出典 |
|---|---|---|---|---|---|
| 圧縮を 1 回以上行ったタスクの割合 | 42% | 45% | 53% | 4% | (p.6, Figure 5) |
| 1 回の圧縮でのリクエスト縮小の中央値（倍） | 3.7× | 2.1× | 1.8× | 1.5× | (p.6, Figure 6 左) |
| 圧縮後にアーカイブを再取得した割合 | 18.6%（本文 19%） | 6.9%（本文 7%） | 3.5%（本文 3%） | 14.1%（本文 14%） | (p.7, Figure 6 右) |

- Figure 6 右の割合は下限値であり、`self.events[...]` または `.get` による再取得を数えている (p.7)。Opus は圧縮回数が少ないためこの推定はノイズが大きいとしている (p.6)。
- 圧縮倍率の定義は「圧縮を決めたリクエストの入力トークン ÷ 次リクエストの入力トークン」で、次リクエストは実行したセルの出力も含む。2× はコンテキストが半分になったことを示し、1× 未満は逆に増えたことを示す。ボックスは中央 50%、ひげは 5〜95 パーセンタイル、軸は対数。全予算をプールした確定済み圧縮呼び出しが対象 (p.7)。
- 呼ぶ頻度は GPT が 3 モデル中で最も低い（42%）が、1 回あたりの圧縮が大きい (p.6, Figure 5, Figure 6 左)。
- GPT はいつ呼ぶかを知っていて、1 回あたりの圧縮量が最大で、必要なときはアーカイブも取り戻す。論文は GPT を context API に最も慣れたモデルと評している (p.6)。

#### 64K 予算での最初の context-pressure 警告後の行動（Figure 7）

警告から、最終回答の受理または compaction 呼び出しで終わるまでを追跡した (p.6)。図のドーナツに表示されているラベルのみ転記する（無表示のスライスは値を読まない）。

| 行動 | GPT-6.1 Sol | Kimi K3 | DeepSeek V4 Pro | Claude Opus 5.5 | 出典 |
|---|---|---|---|---|---|
| 回答を返す（Return an answer） | 19% | 13% | 表示なし | 88% | (p.7, Figure 7) |
| 即座に圧縮（Compact straight away） | 表示なし | 49% | 19% | 12% | (p.7, Figure 7) |
| API ドキュメントを読んでから圧縮（Read docs, then compact） | 69% | 10% | 17% | 表示なし | (p.7, Figure 7) |
| 履歴を点検してから圧縮（Inspect history, then compact） | 表示なし | 27% | 46% | 表示なし | (p.7, Figure 7) |
| その他（Other） | 表示なし | 表示なし | 10% | 表示なし | (p.7, Figure 7) |

- 本文: Opus は警告を認識して回答をまとめにかかるのが大半。他のモデルは大半が圧縮する。GPT は 69% のエピソードで API ドキュメントを先に読み、DeepSeek は 46% で履歴を先に点検し、Kimi は 49% で即座に圧縮する (p.6)。
- この挙動は、Opus が API をほとんど呼ばない (Figure 5) こととも整合する (p.6)。

#### 圧縮開始タイミング（Figure 8、context anxiety）

85% 使用時に圧縮を検討せよという指示がある場合、ほとんどのモデルはその付近まで待つ。指示を外すと一部のモデルは挙動が大きく変わる (p.8)。

| モデル | 指示あり（最初の圧縮の中央値） | 指示なし（最初の圧縮の中央値） | 予算 | 出典 |
|---|---|---|---|---|
| Kimi K3 | 約 84% | 29% | 128K | (p.8) |
| DeepSeek V4 Pro | 83% | 40% | 256K | (p.8) |
| Claude Opus 5.5 | ほぼ圧縮しない | 16% | 128K | (p.8) |
| GPT-6.1 Sol | 感度が低い（数値は図のみ） | 感度が低い（数値は図のみ） | — | (p.8) |

- 各点は、そのタスクにおける最初の圧縮判断のタスク中央値。点がない予算は、そのモデルが圧縮しなかったことを意味する (p.8, Figure 8)。
- 指標は、モデルが最初に圧縮を呼んだ時点で使用中のコンテキスト予算の割合。

#### トークン使用量と精度（Figure 9, 10, 11）

| 条件 | model-driven | harness-driven | 差 | 出典 |
|---|---|---|---|---|
| Kimi K3, OfficeQA Pro v2, 32K 予算: 累積入力トークン | 36M | 62M | 41% 少ない | (p.8, p.9, Figure 9) |
| Kimi K3, 同上: スコア | 43% | 41% | +2 点 | (p.9) |
| Kimi K3, OfficeQA（Figure 9 の点から推定。本文はベンチマークを明記せず）, 64K 予算: 累積入力トークン | 約 11% 少ない | 基準 | −11% | (p.9) |
| Kimi K3, 同上: スコア | 57% | 52% | +5 点 | (p.9) |

- 32K 予算では両戦略の最大コンテキストサイズが同じだが、model-driven のエージェントはより少ない累積入力トークンで処理し、スコアはわずかに高い。論文は「同じ予算でも使い方は同じではない」と述べている (p.8, p.9)。
- 累積入力は、キャッシュの有無にかかわらず各ターンのすべての入力トークンを数える (p.9, Figure 9)。
- 予算 128K 以上で、指示を外した（早く圧縮する）変種のスコアは Kimi と DeepSeek で harness 基準より約 8 ポイント低い。GPT と Opus には同等の精度変化は見られない (p.9)。
- 64K で Kimi は節約しつつスコアも上がる一方、GPT は同等の節約を示さず、他のモデルはその中間 (p.9, Figure 10, 11)。
- Figure 10 は OfficeQA の累積入力トークン（8K〜64K の点は予算ラベル付き、トレースカバレッジが 95% 未満の実行は除外）(p.10)。Figure 11 は MLE-bench Lite の入力+出力の総トークン（繰り返しプロンプトを含む。Kimi K3 の点は複数予算を等重み平均で合成）(p.11)。

#### suffix KV 再利用（Figure 13）

Qwen3.6-27B・32K コンテキスト・標準の prefix caching に対する比較。左は 1 リクエストあたりの prefill 入力トークンの削減率（高いほど良い）、右は suffix KV 再利用ありから無しを引いた報酬差（± 誤差付き）(p.12, Figure 13)。PDF 原本の図のラベルを読み取り、色（濃い色 = model-driven、薄い色 = harness-driven）で対応づけた。

| ベンチマーク | 戦略 | prefill 削減 (%) | 報酬差 | 報酬の指標 | 出典 |
|---|---|---|---|---|---|
| OfficeQA Pro | model-driven | +15.1 ± 0.8 | +0.000 ± 0.02 | タスクスコア | (p.12, Figure 13) |
| OfficeQA Pro | harness-driven | +12.6 ± 0.7 | +0.000 ± 0.02 | タスクスコア | (p.12, Figure 13) |
| MLE-bench Lite | model-driven | +5.6 ± 1.1 | −0.011 ± 0.03 | 平均リーダーボード・パーセンタイル | (p.12, Figure 13) |
| MLE-bench Lite | harness-driven | +5.3 ± 1.2 | +0.081 ± 0.05 | 平均リーダーボード・パーセンタイル | (p.12, Figure 13) |
| DeepSWE | model-driven | +4.3 ± 0.3 | +0.013 ± 0.02 | fail-to-pass rate | (p.12, Figure 13) |
| DeepSWE | harness-driven | +1.0 ± 0.2 | −0.043 ± 0.04 | fail-to-pass rate | (p.12, Figure 13) |

- 本文は、標準の prefix caching に対し 1 リクエストあたり 4〜15% の prefill 計算を削減し、タスク精度への測定可能な影響はなかったとまとめている (p.1, p.12)。表の最小値 +1.0%（DeepSWE, harness-driven）は本文の「4〜15%」の下限（4%）より小さく、本文の範囲は model-driven 側の値（4.3〜15.1%）に一致する（これは本レポートの推測）。論文はこの差について説明していない。
- 報酬差のうち MLE-bench Lite の harness-driven（+0.081 ± 0.05）は誤差幅に対して最大の値だが、本文は全体として有意な影響なしとまとめている。誤差の取り方は本文に記載なし。
- OfficeQA Pro で削減が最大なのは、編集後に残る suffix テキストが大きく、平均で約 10K トークン、プロンプトの約 60% だから。エージェントのツール呼び出しが長い文書を取得し、それがコンテキストに残り続ける (p.12)。

### Ablation・分析

- **タイミング指示の有無（context anxiety）**: 85% 使用で圧縮を検討せよという指示の有無を比べた。指示を外すと Kimi は 128K で最初の圧縮の中央値が約 84% から 29% へ、DeepSeek は 256K で 83% から 40% へ早まる。Opus は指示があるとほぼ圧縮しないが、無いと 128K で中央値 16% という早さで定期的に圧縮する。GPT は影響を受けにくく、論文はこれを学習の仕方を反映している可能性があるとする (p.8)。
- **早く圧縮するコスト**: 128K 以上の予算で、指示なし変種は Kimi と DeepSeek で harness 基準より約 8 ポイント低い。GPT と Opus は同等の精度変化なし (p.9)。
- **なぜ早く圧縮するか（推測）**: 多くのモデルはコンテキストを短く保つよう学習されている。Kimi K3 は過長な rollout に RL ペナルティが付く（参考文献の注記: 問題ごとのトークン予算を超えた軌跡は報酬 −1 を受ける。"Reasoning Effort RL"）。これが、空きがあってもトークンを節約する癖を教えている可能性がある (p.9, p.14)。
- **GPT が強い理由（推測）**: Mainplane のようなハーネスや Codex の experimental mode（history・notes・new context tool）があることから、GPT 開発で類似機能が注目された可能性を挙げ、「model-driven context management の学習が GPT の強さに寄与しているかもしれない」と推測する。ただし評価モデルがどう学習されたか、そのような学習が NOOA のインターフェースに転移するかは分からないと明記している (p.6)。
- **トークン節約と計算の乖離**: 入力トークン数が減っても、編集で prefix cache が編集位置以降で無効になれば再計算が増えるため、短いコンテキストが自動的に安いとは限らない (p.9)。これが suffix KV 再利用の動機になっている。

### 制約・限界・失敗ケース

論文が明示する限界 (p.12, p.13):

- **小規模ベンチマーク**: OfficeQA Pro v2 は 90 問、MLE-bench Lite は 22 コンペで、戦略間・モデル間の小さな差は有意でないかもしれない。
- **模擬した context pressure**: 長いタスクを模すために予算を絞っている。これは代理であり、真の長期タスクの性質をすべて捉えない。限界時に最古のイベントを削るフォールバックがスコアに影響する可能性もある。
- **4 モデル・学習方法は不明**: 評価モデルの学習方法は分からず、GPT の強さの説明は推測であって検証済みの主張ではない。
- **KV 再利用は単一のオープンモデル**: 試作の評価は 1 つのオープンモデル（Qwen3.6-27B）と 1 つのエンジンのみ。完全再計算の近似であり、測ったのは prefill 計算で、エンドツーエンドの遅延やコストではない。

その他、本文から読み取れる制約・失敗ケース:

- 利得はモデル依存で一貫しない。DeepSeek V4 Pro の改善は小さく、Opus 5.5 は API をほぼ使わず、予算が大きく戦略が収束するまで harness 基準を下回る (p.4)。
- MLE-bench Lite では効果が小さく最もタイトな予算に限られる (p.4)。
- 圧縮を強くするとアーカイブの再取得が必要になることがある。GPT は圧縮呼び出しの約 19% で再取得する (p.6)。
- GPT-6.1 Sol には 64K 予算での累積入力トークンの節約は見られない (p.9)。
- 原本の PDF には Figure 2 と Listing 1 が存在しない（本文は Figure 1 の次が Figure 3、Listing は 2 のみ。pdftotext でも確認）。番号の欠番は論文側の事情で、理由は記載なし (p.2, p.3)。
- 結果は図が中心で、本文が引用する点以外の数値（replicate 数・分散・信頼区間）は本文に記載がない。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| OfficeQA Pro v2 スコア | 21% → 56%（約 3 倍） | GPT-6.1 Sol・32K 予算・harness-driven → model-driven | (p.1, p.2, p.4) |
| 累積入力トークン削減 | 最大 41% 少ない（36M vs. 62M） | Kimi K3・OfficeQA Pro v2・32K 予算 | (p.1, p.8, p.9) |
| スコア（Kimi K3, 32K） | 43% vs. 41% | model-driven vs. harness-driven | (p.9) |
| 累積入力トークン削減 | 約 11% 少ない | Kimi K3・64K 予算 | (p.9) |
| スコア（Kimi K3, 64K） | 57% vs. 52% | model-driven vs. harness-driven | (p.9) |
| API 利用タスク率 | 42% / 45% / 53% / 4% | GPT / Kimi / DeepSeek / Opus・model-driven・全予算 | (p.6, Figure 5) |
| 圧縮倍率の中央値 | 3.7× / 2.1× / 1.8× / 1.5× | GPT / Kimi / DeepSeek / Opus | (p.6, Figure 6 左) |
| アーカイブ再取得率 | 18.6% / 6.9% / 3.5% / 14.1% | GPT / Kimi / DeepSeek / Opus（下限値） | (p.7, Figure 6 右) |
| 警告後の行動（GPT） | 69% が docs を読んでから圧縮 | 64K・最初の警告エピソード | (p.6, p.7, Figure 7) |
| 警告後の行動（DeepSeek） | 46% が履歴点検してから圧縮 | 同上 | (p.6, p.7, Figure 7) |
| 警告後の行動（Kimi） | 49% が即座に圧縮 | 同上 | (p.6, p.7, Figure 7) |
| 警告後の行動（Opus） | 88% が回答を返す | 同上 | (p.7, Figure 7) |
| 最初の圧縮の中央値（Kimi） | 約 84% → 29% | 指示あり → なし・128K | (p.8) |
| 最初の圧縮の中央値（DeepSeek） | 83% → 40% | 指示あり → なし・256K | (p.8) |
| 最初の圧縮の中央値（Opus） | 16%（指示なし） | 128K | (p.8) |
| 早期圧縮のスコア低下 | 約 8 ポイント | Kimi・DeepSeek・128K 以上・指示なし vs. harness 基準 | (p.9) |
| prefill 削減 | +15.1% ± 0.8（model-driven）/ +12.6% ± 0.7（harness-driven） | OfficeQA Pro・Qwen3.6-27B・32K | (p.12, Figure 13) |
| prefill 削減 | 4〜15%（本文） | 3 ベンチマーク・標準 prefix caching 比 | (p.1, p.12) |
| 残存 suffix の大きさ | 約 10K トークン・プロンプトの約 60% | OfficeQA Pro・平均 | (p.12) |

## 未収録数値と理由

- 参考文献の年号・arXiv ID・日付（例: arXiv:2609.20804、2610.28577、2607.20709、2607.21616、2602.22603、2607.24653、2604.09852、2606.23525、2609.37725、2510.11967、2510.24699、2512.24601、2310.08560、2410.07095、2312.07104）: 研究内容ではない書誌情報。arXiv ID は本文での引用が必要な Kimi K3 のペナルティ −1 等を除き収録しない (p.14, p.15)。
- 本文の節番号・図番号・Listing 番号・ページ内参照（Section 4〜10、Figure 1〜13、Listing 2 など）: 構造を示す参照であり実験値ではない。
- 図中のグラフ曲線の各点（Figure 3, 4, 8, 9, 10, 11 の個別の値・誤差バー）: OCR 対象外で、本文が引用していない値は目読みの誤差が大きいため記載しない（Figure 3 の Opus・GPT の水準感のみ概算として主結果に追記）。Figure 5 の棒ラベル（53 / 45 / 42 / 4%）は図に値ラベルがあるため収録した。
- Figure 7 のドーナツのうち数値ラベルのない小スライス（GPT の即時圧縮・その他、DeepSeek の回答を返す、Kimi の「その他」、Opus の docs/履歴/その他）: ラベル無しで読めない。
- Listing 2 中のイベント番号（3, 17, 9）: コード例の引数であり実験値ではない。

## What it changes in the wiki

- [[wiki/concepts/agent-context-management]]: model-driven context management（モデル自身が collapse API で圧縮）対 harness-driven（閾値で自動要約）の実証比較を追記する候補。GPT-6.1 Sol の 21%→56%（32K）、Kimi K3 の 41% 減（36M vs. 62M）、モデル間差（Opus 5.5 の API 利用 4%）を載せる。
- context anxiety（空きがあるのに早く圧縮する現象）の概念: 既存ページの一節、または独立ページの新設候補。Kimi K3 は RL の長さペナルティ（超過で報酬 −1）が一因という推測が、中華系モデルの学習手法の観点で Curator の関心に近い。
- 中華系モデルの観点: Kimi K3 は model-driven で最大の入力トークン節約を示す一方、タイミング指示を外すと 128K で最初の圧縮が約 84%→29% と大きく早まる。DeepSeek V4 Pro は 256K で 83%→40%、利得は小さい。Qwen3.6-27B は suffix KV 再利用の検証基盤として使われた (p.8, p.9, p.12)。各モデルの entity ページへの追記候補。
- suffix KV 再利用 / prefix caching 関連: KV cache 編集の既存ページがあれば追記し、無ければ新設候補（SideQuest・Context Language Models・Cache Engineering for Agents との関係を含む）。
- [[wiki/sources/nvidia-labs-oo-agents-native-python-object-oriented-agents]]: NOOA（Furgale et al.）の一次文献。本論文はその context API 上の比較であり、相互参照を追加する候補。
- [[wiki/entities/claude-opus-5]]: Opus 5.5 の API 利用 4%・警告後 88% が回答に直行・指示なしで 128K 中央値 16% で圧縮、を追記する候補。
- [[wiki/concepts/multi-agent-system]] には直接関係が薄い。エージェントハーネスの共通設計として Connections に挙げる程度に留める。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/investigated-papers-summary-catalog]]
- [[wiki/concepts/agent-context-management]]
- [[wiki/concepts/context-compaction]]
- [[wiki/concepts/kv-cache]]
- [[wiki/concepts/kv-cache-eviction]]
- [[wiki/entities/kimi-k3]]
- [[wiki/entities/claude-opus-5]]
- [[wiki/sources/nvidia-labs-oo-agents-native-python-object-oriented-agents]]
- [[wiki/entities/sglang]]
- [[wiki/sources/llm-radar-digest-2026-11-28]]

> Full text: [[raw/papers/Letting_Models_Manage_Their_Own_Context_Where_We_Stand]]
