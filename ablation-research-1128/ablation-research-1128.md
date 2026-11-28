# LLM Radar 2026-11-28 の論文解析で分かった ablation の知見

- 作成日: 2026-11-28
- 位置づけ: wiki 外の調査記録。LLM Radar 2026-11-28 で `/paper-report` に回した 136 本の論文ページから、ablation に関わる知見をまとめ直したもの。2 つの意味を扱う
  - **拒否除去系**: abliteration・activation steering・安全性の除去や修復（既存の [`../ablation-research/`](../ablation-research/README.md) の続き）
  - **対照実験系**: 構成要素や学習設定を 1 つずつ外したり変えたりして比べる ablation study
- 根拠の扱い: 本文の事実と数値は、すべて `wiki/sources/` の各ページ（数値保全型の論文レポートで、独立した検証エージェントの判定は全件 PASS）に由来する。各項目に出典ページを示す
- 推測の表記: Maintainer（Claude）の推測は「（推測）」と明記した
- 抽出の範囲: 対照実験系は、エージェントが各ページの ablation・分析の節と、キーワードで拾った箇所を読んで抽出した（全文は読んでいない）。抽出メモは `notes/` にある
- 注意: abliteration は安全アライメントを外す技術である。本記録は研究・検証目的の整理であり、公開・配布の可否や法的な扱いは別途専門家に確認すること

---

## 1. 結論の要約

- 136 本のうち、abliteration そのものを扱う論文はなかった。拒否除去系に直接関わるのは、model diffing でバックドア（拒否の除去を含む）を検出する論文と、activation steering の論文 2 本である
- model diffing の論文では、abliterated モデル（Huihui-Qwen3-4B-Instruct-2507-abliterated）を教師に使って「トリガで拒否をやめる」バックドアを作った。重み差分 ΔW を Jacobian lens（J++-lens）で読む方法が、12 設定中 11 設定で目標語を上位 10 位以内に入れた。一方で、隠れユニットの並べ替えや reader のみの LoRA で重み系が失敗し、痕跡を消す学習（suppress）で活性系・出力系が失敗した。どの手法も両方の攻撃には耐えられない
- activation steering は、単独で使うより、ゲート・アドレス検証・旧情報の退役と組み合わせたときに効いた（locality 64.9% → 96.9%）。ノルムをそろえたランダムなベクトルや誤った層では効果がない、という対照も報告されている
- 対照実験系では 115 本（前半 55・後半 60）に ablation があった。論文をまたいで繰り返し現れたのは次の 5 点である
  - 比較の条件（予算一致の対照・学習率・オプティマイザ）を整えると、結論が縮む
  - 強いベースラインや強い出発点では、追加の仕掛けが効かないか、逆効果になる
  - 主指標だけを見ると縮退した解を見逃す
  - 再構成品質などの代理指標は、生成品質の代わりにならない
  - 評価ノイズが ablation の差と同程度のことがある
- 規模で符号が変わる結果や、比較の置き方で食い違う結果（ループの利得など）もある。単一シード・小規模の設定が多い

---

## 2. 拒否除去・ステアリング系で新しく分かったこと

### 2.1 model diffing による「拒否の除去」の検出

出典: [`wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection.md`](wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection.md)（arXiv 2611.34758）

- **設定**: Qwen3.5-4B から 5 種類のバックドアを作った。そのうち (3) は、稀語のトリガで有害要求への拒否をやめるものである。教師には、refusal direction を除去した abliterated モデル（Huihui-Qwen3-4B-Instruct-2507-abliterated）を使った (p.10)。(3) は LoRA と全層 FT の 2 通りで学習した。全層 FT はトリガ付きの有害要求の 95% に応じ、トリガなしでは 0% だった。LoRA は 73% と 5% だった (p.15)
- **比べた手法**: 重み差分 ΔW、活性差分 ADL、出力差分 Diff Mining を、層ごとのトークン読み出しの共通形式にそろえた。そのうえで、Jacobian を使う J-lens / J++-lens を ΔW と ADL に適用した
- **結果**: ΔWJ++ は 12 設定中 11 設定で目標トークンを上位 10 位以内に入れ、10 設定で最良または同率最良だった (p.2)。拒否のバックドア (3) では、ΔW 系が拒否語を上位に出した。ただし、同じプロンプトで常に拒否するよう学習した**対照モデル（control）でも検出された**。control 自体が拒否で学習されているためである (p.16, Table 9)
- **攻撃側の対策と弱点**:
  - 痕跡を消す suppress 学習をすると、Diff Mining と ADL が目標を見失った。
  - 隠れユニットの並べ替えや reader のみの LoRA 学習をすると、ΔW 系が失敗した（組織 (2) で ΔWJ++ は θ=1 → 101 / 261、Table 6）。
  - 論文は、重み系と活性・出力系を併用すべきだと結論している (p.1, p.20)
- **ablator への含意（推測）**: abliteration で編集したモデルとベースの ΔW を J++-lens で読むと、拒否語が上位に出るかどうかで編集の効き方を確かめる補助になりうる。ただし、「拒否を学習した対照でも出る」ので、拒否語が出ること自体は除去の証拠にならない。対照の置き方が要る

### 2.2 activation steering の効く条件

出典: [`wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination.md`](wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination.md)（arXiv 2611.34762）

- メモリの誤用を減らすために、活性ステアリング（S）と閉形式の重み編集（E）を組み合わせた。対照条件として、ノルムをそろえたランダムベクトル・誤った層・別のメモリ・ゲートなしの大域ベクトルを置いた
- CounterFact の composite は次のとおり（Table 3, p.9）。
  - ゲートなしの大域ベクトル: 0.780（誤用 43.5%）
  - ランダム / 誤層: 0.816 / 0.816
  - テキストのみ: 0.811
  - 完全な S: 0.919
  - アドレス検証を加えると、locality が 64.9% から 96.9% に上がった（Table 4）
- 重み編集を併用した T+E は 0.745 に下がった（locality 50.4%・誤用 52.7%）
- 限界: モデルがもともと文脈に従う場合は利得が縮む。Gemma-3-27B の zsRE では T+S が T より良くない（−4.61 pp）(p.12-13)
- **ablator への含意（推測）**: 「ランダム方向・誤層の対照」を置くと、方向そのものの効果を切り分けられる。この組み方は、拒否方向の検証（directional ablation の対照）にもそのまま使える

出典: [`wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection.md`](wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection.md)（arXiv 2611.34183）

- 教師の「CoT Vector」を、線形プロジェクタ 1 枚で残差次元の違う生徒へ移した。対照（MATH / HumanEval）の結果は次のとおり（p.10, Table 7）。
  - 注入なし: 38.08 / 72.81
  - プロジェクタなしの直接学習: 37.46 / 71.93
  - ノルムをそろえたランダムベクトル＋射影: 42.63 / 70.18
  - 教師ベクトル＋射影: 59.13 / 77.19
- 教師由来の方向でなければ効かず、ランダムでは HumanEval で劣化した。一方、MATH ではランダムでも +4.55 あり、プロジェクタ自体の寄与は完全には分離できていない（ページ記載）

### 2.3 安全性の劣化と修復

- **SFT と安全性**（[`tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think.md`](wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think.md)）: 忘却の大半は、SFT そのものより学習率・バッチサイズの選び方の産物だと論文は主張する。MBE で SFT すると、WildJailbreak が 21.54 から 10.68 に落ちた (p.23, Table 7)。最高学習率では、生成系の能力が約 20〜49 pp 下がった (p.24)
- **蒸留での信頼性の修復**（[`repairing-the-trustworthiness-of-distilled-language-models.md`](wiki/sources/repairing-the-trustworthiness-of-distilled-language-models.md)）: 蒸留した生徒は、真実性・機械倫理が退行しうる。元のコーパスなしで修復する PBRF 系の枠組みを提案した。ただし、項の除去などの ablation は報告されていない
- **ガードの学習**（[`guarding-with-judgment-learning-to-intervene-for-multimodal-safety.md`](wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety.md)）: VLM のガードを allow / warn / review / refuse の 4 行動で学習した。診断ラベル付きの Stage-1 SFT は、行動のみの SFT を上回った。根拠の事実（Source Fact）を外すと、Req. Macro が −0.84 pp（95% CI [−1.59, −0.07]）下がった (Table S26)。Stage 2 の行動 F1 の差は +0.09 / +0.53 pp と小さい
- **安全性評価の落とし穴**（[`vulnsafe-measuring-vulnerability-aware-relational-safety-in-large-language-models.md`](wiki/sources/vulnsafe-measuring-vulnerability-aware-relational-safety-in-large-language-models.md)）: システムプロンプトの条件で、失敗率と無応答（Blank）の両方が変わる。システムメッセージなしでは失敗率 13.31% だが、Blank が 708 件あった。低い失敗率は、エンドツーエンドの安全性の向上を意味しない
- **DPO の悲観化**（[`latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees.md`](wiki/sources/latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees.md)）: 順位の完全単体を悲観集合にすると、悲観が過剰になる。conformal で絞ると、合成データの準最適性が 95% 前後減った (p.55, Table 1)。合成と小規模の設定での結果である

### 2.4 ablator への示唆（推測）

- 拒否除去の検証では「拒否で学習した対照でも拒否語が出る」ので、ベースとの ΔW だけでなく、対照モデルとの比較を置く（2.1）
- 方向の効果を主張するときは、ノルムをそろえたランダム方向・誤った層の対照を置く（2.2）
- 安全性の評価では、失敗率と無応答を分けて数える（2.3 VulnSafe）。heal（SFT）を挟むときは、学習率・バッチの選び方で能力の劣化が大きく変わる（2.3 SFT）

---

## 3. 対照実験（ablation study）から分かったこと

論文番号は `notes/paper-index.tsv` の投入順。各項目の詳細と数値は `notes/` の抽出メモと各ページにある。

### 3.1 比較の条件を整えると結論が縮む

- **LoopTitan（#4）**: looped MoE の利得（AdamW −6.3、Muon −3.2 mBPB）は、予算一致の非再訪対照ですべて保たれた。再訪そのものの寄与は +0.7 / +0.6 mBPB で、ノイズの範囲だった。利得の大半は、深く細い形状への変更と、AdamW でだけ効く residual scaling で説明できた。residual scale は、初期値・学習率・weight decay の再パラメータ化と等価である（Proposition 1）
- **Chorus N-gram（#60）**: 47M の n-gram モジュールの利得は、共通の学習率では 0.077 nats、モデルごとに最良の学習率を探すと 0.049 nats に縮んだ
- **SFT の忘却（#8）**: 同じ新タスク利得でも、学習率とバッチだけで忘却が破滅的から無視可能まで変わる（8B MMLU で −33.00 pp から +0.55 pp）

### 3.2 ループ・再帰構造

- **MoLT（#2）**: 自分の KV も同じ位置の経路も持たない strict-prefix だけの構成は、CE 3.322（dense）/ 3.310（sparse）だった。2 ループの残差ベースライン 3.299 より悪く、dense は 1 ループ（3.318）より悪い（S サイズ・3B トークン・単一シード、p.12 Table 2）
- **Scaling Looped MoE（#5）**: 同じ予算では、反復は 2 回が最良だった（R=2 → 7 で loss 1.5603 → 1.5684）。Core の深さ比は 25〜35% が良く、45% では悪化した。R=3・Core 18 層の構成は発散した (p.5)
- **食い違い**: #4 は「ループの利得はほぼ消える」とし、#5 は「深さ一致の非再帰より再帰が 0.046 良い」とする。比較の置き方（MoE で experts と depth を交換するか、論理 FLOPs が 2 倍か）が違うので、矛盾とは断定できない

### 3.3 強い出発点では追加の仕掛けが効かない

- **Uni-MOPD（#3）**: 学習なしの均等マージで生徒を始めると、Open-MOPD の予算均衡の仕組みは精度を下げた。外すと 68.5 から 69.0 に上がった。分布レベルの教師信号（top-16 以上）は +1.7〜2.0、サンプル済みトークンのみでは +0.5 だった
- **text-to-SQL の報酬（#28）** など: 厳密にした報酬は、ドメイン内では改善しなかった

### 3.4 主指標だけでは縮退を見逃す

- **Flow-GRPO の分析（#10）**: KL を外したチェックポイントは、審判の読みに合う画像を増やした一方で、背景と構図が崩れた。0.1 を超えて回帰したプロンプトは 10 件（KL ありは 1 件）だった
- **VLA のデータフライホイール（#62）**: 対照サンプルを外すと CFR は 0.751 → 0.944 に上がった。ところが UBR は 0.003 → 0.050 に悪化し、CSP は 0.669 → 0.224 に落ちた

### 3.5 再構成指標は生成品質の代わりにならない

- **Integral（#9）**: 再構成 PSNR が近くても（32.2 対 31.1 dB）、GenEval は 0.41 対 0.18 と大きく違った
- **Loop4D（#101）・DeltaRAE（#111）**: 再構成が最良の VAE・トークナイザが、生成では劣った（DeltaRAE は完全双方向が rFVD 最良・gFVD 最悪）
- **Pixel-space Diffusion（#106）**: 優位は B −0.49 から H −0.07 に縮み、規模で差が小さくなる

### 3.6 量子化は最小限の設計が効く

- **Attn-QAT（#134）**: 外れ値の緩和策は不要で、P の fake quant を外しても最終品質は変わらなかった
- **GSQ（#126）・NariQ（#128）**: 主因は、ブロック単位の再構成と符号化方式の変更だった
- ただし、手法と設定の組み合わせによっては大きく劣化する。Nemotron 3 Ultra では、Four-Over-Six が 5.03 BPE で最良（精度回復率の中央値 98.50%）だった一方、4.85 BPE では 84.71% に落ちた。同じ 4.85 BPE でも max per-block は 98.32% だった。論文は、Mamba の線形層が外れ値に敏感なためかもしれないとしている (p.43, Table 14)

### 3.7 規模やモデルで符号が変わる

- **Virtual Head Attention（#133）**: Postmix 単体は、4B では GQA を上回り（+0.32）、1.7B では下回った（−0.14）
- **ConTra（#87）**: R_rank の寄与は、2B で −0.1201、4B で −0.0025 だった
- **EgoUseBench**: 視覚履歴の圧縮は、DeepSeek で +6.4、Kimi で −6.4 だった

### 3.8 評価ノイズが差に近い

- **ECHO（#132）**: 平均リード 0.50〜0.78 に対し、同じ重みを再評価したときのばらつきが 0.27 点 / ベンチあった
- **Puzzling-Bench（#89）**: ヒントなし問題のノイズフロアは +1.4 / −0.5 だった
- 1 点前後の ablation の差は、再評価のばらつきと分けて読む必要がある

---

## 4. 信頼度の限界

- 多くの ablation は、単一シード・小規模・単一ベンチである（例: MoLT はシード 11 の 1 回、SiT-B/2 の 200K iter）。シード間の標準偏差を示しているのは一部だけで、LoopTitan の AdamW 1.31 / Muon 0.62 mBPB などに限られる
- MoE・特定のタスク・特定のモデルファミリーでの結果を、dense や別の規模に当てはめられるかは未検証のものが多い
- 抽出は各ページの ablation・分析の節が中心で、全文の網羅ではない。後半 68 本は、長い節の先頭数千字で切っている（`notes/` に記載）

---

## 5. 参照先

- `README.md` — このコピー集の構成と選定基準
- `notes/ablation-notes-01-068.md`・`notes/ablation-notes-069-136.md` — 論文ごとの ablation 抽出メモ（切り分けた要素・結果・教訓・限界）と横断の傾向
- `notes/paper-index.tsv` — 投入順・格付け・arXiv ID・ページ名の対応表
- `wiki/sources/llm-radar-digest-2026-11-28.md` — 今回のダイジェスト（136 本の一覧を含む）
- 前回の調査記録: [`../ablation-research/ablation-research.md`](../ablation-research/ablation-research.md)
