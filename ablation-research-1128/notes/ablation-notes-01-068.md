# ablation 抽出ノート（A 群 68 本）

- 対象: pages-a.txt の 68 ページ（wiki/sources 配下、arXiv:2611.28244〜2611.34939 の範囲）。
- 作り方: 各ページの「Ablation・分析」節と、本文中の ablation・対照・w/o・除去・Table の記述を読み、ページに書かれている数値と出典表記 (p.X, Table Y) を転記した。ページに無い数値は書かず、推測は「推測」と明示した。
- 数値の読み方: 特記のない数値はページが転記している論文の値。「ページ再計算」「本ノート注記」とあるものはページまたは本ノートでの引き算で、論文の値ではない。
- 書き方: シード数や信頼区間はページに書かれている範囲のみ記し、書かれていないものは「確認できず」とした（ページを全行は読めていない箇所があるため、「無い」ではなく「確認できなかった」の意味）。
- ablation あり 55 本、なし 13 本。「なし」の 13 本は 12, 16, 17, 19, 22, 29, 30, 46, 47, 48, 50, 51, 68 番で、29・47・51 は ablation の代わりの対照比較をページが持つため参考として一行記した。
- 分野タグ: LLM 事前学習／アーキテクチャ／後学習・RL／蒸留／アライメント／量子化・圧縮／推論効率／VLM・マルチモーダル／画像・動画・3D・音声生成／エージェント・評価。

---
## 1. Stable Gated DeltaNet-2（再帰状態の不安定性の理解と緩和）
- arXiv:2611.34051 / wiki/sources/stable-gated-deltanet-2-understanding-and-mitigating-recurrent-state-instability.md
- 分野: アーキテクチャ／推論効率（線形再帰・長文脈）
- 切り分け: 提案の 2 要素である residual write（RW）と decay regulation（DR; residual write から √(1−d_t²) を外す）をそれぞれ除去。8K 文脈。
- 結果 (p.11, Figure 4。値は棒グラフのラベル): 平均精度 / WikiText 8K PPL / RULER 平均 = Ours 50.39 / 7.8004 / 25.43、w/o RW 49.43 / 7.8104 / 22.22、w/o DR 49.18 / 7.9001 / 13.53。
- 教訓: 書き込み経路の追加（RW）よりも、その累積を抑える decay 調整（DR）の方が長文脈検索（RULER）の維持に効く、と論文は述べる (p.10)。
- 限界: シード数・信頼区間の記載は確認できず（ページ記載なし）。DR 除去による RULER 低下が理論（O(√T) 上界が崩れる反例, Appendix C.3）と数値的に対応するかは論文が検証していない（ページの注記）。w/o DR の PPL はグラフラベルのみ。

## 2. Mixture-of-Loops Transformer（MoLT）
- arXiv:2611.34923 / wiki/sources/mixture-of-loops-transformer.md
- 分野: アーキテクチャ／LLM 事前学習
- 切り分け (Table 2, p.13): ループ数、フィードバック形態（Residual / KV）、深さ KV の供給元（なし／現層／前層／前ループ）、配置（dense / sparse）、デコーダ KV（self / shared / re-proj.）の 32 構成。S サイズ、3B トークン、BF16、Muon、シード 11、同一初期化。OLMo3 12 層ベース。Table 3: 最終ループの損失重み 1:1・1:2・1:4。
- 結果 (p.13-14): 1 ループ(1) CE 3.318 → 2 ループ残差(2) 3.299（同一パラメータ 112.972M、更新時間 494→942 ms）。深さ KV 追加の MoLT-R: (3) 3.293、(5) 3.284、(6) 3.286。深さ KV なしの KV フィードバック (7) 3.322・(8) 3.310 は (2) より悪く、(7) は (1) 3.318 より悪い。供給元を広げると CE は「なし→現層→層をまたぐ→ループをまたぐ」の順に下がる（MoLT-KV sparse: (8) 3.310 → (10) 3.296 → (12) 3.291 → (14) 3.286）。MoLT-KV は sparse が dense より CE 0.011〜0.012 低い。デコーダ KV は、6 組の対応する三つ組すべてで re-proj. が最良（例 dense 現層: self 3.300 / shared 3.297 / re-proj. 3.282）。最良 (29) CE 3.273（+1.771M パラメータ、論理 FLOPs +0.72%、1,001 ms/更新）。損失重み 1:1→1:4 で 2 ループ目 CE 3.279→3.272、1 ループ目 3.306→3.322。
- 教訓: 繰り返し計算の利得は「前ループの局所 KV を同位置で読む」ような深さへの直接アクセスで増え、デコーダ KV は独立射影にすると一貫して良い。
- 限界: 全アブレーションが S サイズ・3B トークン・シード 11 の 1 回のみで複数シード・信頼区間なし。行間の CE 差は 0.000〜0.049 で、有意性は論文で扱われない（ページの Maintainer 所見）。

## 3. Strong Starts, Simple Recipes（統合マルチ教師 on-policy 蒸留 / Uni-MOPD）
- arXiv:2611.34397 / wiki/sources/strong-starts-simple-recipes-unified-multi-teacher-on-policy-distillation-from-multimodal-specialists.md
- 分野: 蒸留／VLM・マルチモーダル／後学習
- 切り分け: (a) 教師信号（sampled-token / top-16 / top-128 / 全語彙）、(b) ドメインサンプリング（一様・動的・gap 重み付け・長さ補正 gap）、(c) divergence（reverse KL・FKL・ToDi）、(d) Open-MOPD の 3 つの予算均衡メカニズム除去。均等マージ起点、50 更新、25,600 クエリ、24 H200。
- 結果: Table 4 (p.11, Uni-MOPD-verl, 起点 Avg. 67.6) Avg.: Sampled 68.1、Top-16 69.6、Top-128 69.6、Full vocab. 69.4、Uni-MOPD 69.8。ドメインサンプリング: 一様・動的 69.8、gap 重み付け 69.7、長さ補正 gap 69.5 (p.10, Fig. 5a)。divergence: 全語彙 RKL・ToDi 69.8、FKL 69.4 (p.10)。Table 5 (p.11): Open-MOPD 公開コード 68.5、verl 移植 68.5、移植・メカニズム除去 69.0、Uni-MOPD 69.8。メカニズム除去で verl 移植は update 20/40/50 で 67.7→68.6、68.2→68.6、68.5→69.0。
- 教訓: 強い出発点（均等マージ）からは、分布レベルの教師信号と素直な reverse KL で十分で、追加の予算均衡メカニズムは精度を下げ得る。
- 限界: 起点は均等マージのみ。tuned merge 起点などでは条件が異なる（ページに別記）。較正は教師軌跡で RKL を下げても MOPD 前スコアを下げ得るが、原因は論文が推測するのみ（切り分けなし, p.8, p.24）。シード数の記載は確認できなかった。

## 4. LoopTitan（パラメータ再訪は MoE に何を買うか）
- arXiv:2611.34821 / wiki/sources/looptitan-what-does-parameter-revisit-buy-a-mixture-of-experts.md
- 分野: アーキテクチャ／LLM 事前学習
- 切り分け: looped MoE（SMELT recipe）から、再訪（パラメータ共有）を外した予算一致の non-revisit control、形状変更（細かいエキスパート／深く細く）、エキスパート配置、residual scaling、追加 visit vs 深い対照 vs エキスパート倍増。保存パラメータ 1.3B、5B トークン、DCLM-baseline 1.0、AdamW と Muon の両方、test BPB。
- 結果 (p.2, p.22, p.26): 3 シード平均で looped MoE vs 標準 MoE-12 は AdamW −6.3、Muon −3.2 mBPB。再訪そのもの（looped − non-revisit control）は +0.7（SE 1.07）／+0.6（SE 0.50）mBPB でノイズ内。シード間 SD は AdamW 1.31、Muon 0.62 mBPB (Table B1)。段別 (seed 42, Fig. B2): 細かいエキスパート AdamW −4.2（ノイズ外）/Muon −0.9（ノイズ内）、深く細く AdamW −2.7（ノイズ内）/Muon −3.4（ノイズ外）、residual scaling AdamW −3.0（3 シードで −3.6、ノイズ外）/Muon 0.0。計算追加: 再訪なしの深い対照（18 層）は Muon で追加 visit の利得の 90.2% を得る (p.9)。MoE-12+1 visit − deeper control = −1.1 mBPB（ノイズ外, SE 0.50）。
- 教訓: MoE は experts を depth に交換できるため、予算一致の非再訪対照を置くと「再訪の利得」はほぼ消える。recipe の利得の出所はオプティマイザ依存。
- 限界: MoE・固定 visit・事前学習スクラッチ・単一データセット・test loss のみ。dense の looped モデルには直接及ばない (p.12)。ページ内では dense への一般化は推測と明記。

## 5. Scaling Looped MoE LMs under Matched Budgets（情報流とパラメータ配分）
- arXiv:2611.34276 / wiki/sources/scaling-looped-moe-language-models-under-matched-budgets-information-flow-and-parameter-allocation.md
- 分野: アーキテクチャ／LLM 事前学習
- 切り分け (Table 4, p.8): cross-stage residual の有無、状態融合方式（ゲート／加算／ランダム初期＋連結）。MLA-MoE 再帰モデル、活性約 1.3B・総計約 14.6B、約 100B トークン、2 パス Prelude-Core-Coda（R=2）、深さを合わせた非再帰参照あり。
- 結果 (検証 loss/学習 loss): 非再帰 1.848004/1.626291、フル手法 1.801952/1.586823、No cross-stage residual 1.832668/1.608155、Additive fusion 1.804715/1.588480、Concatenation+random 1.810110/1.592462。
- 教訓: 初期表現を保つ cross-stage residual が再帰の利得の大部分を担い（除去による悪化 +0.0307 は非再帰との差 0.0461 の約 3 分の 2、ページ計算）、融合方式の差は小さい。
- 限界: Parcae との比較は完全な構成同士の比較で、状態保持だけを切り出した ablation ではない (p.13)。シード数の記載は確認できなかった。

## 6. AliceAI Foundation 80B-A3B Base
- arXiv:2611.34529 / wiki/sources/aliceai-foundation-80b-a3b-base.md
- 分野: LLM 事前学習／アーキテクチャ
- 切り分け (Table 6/7, p.13-14): Qwen3-Next ベースラインに対し データ → アーキテクチャ → ハイパラ の順に変更を累積。各構成 2T トークンをゼロから学習。別途 5-15B モデルで Gated DeltaNet を KDA に置換 (p.17)。
- 結果 (Table 7 macro-average): Baseline 63.03 → +Data 66.95 → +Architecture 68.61 → +Hyperparameters 69.12（段階差 +3.92 / +1.66 / +0.51 はページ再計算）。グループ平均: 事実 55.25→60.08→61.35→62.30、数学 68.83→72.77→72.07→75.40、プログラミング 74.68→79.20→81.98→80.73、MMLU-Pro 53.35→55.75→59.05→58.05。KDA 置換で損失約 0.02 低下、数学約 2〜6 pp、MMLU-Pro CoT +5 (p.17)。8,000 トークン未満の解に限ると難問の性能が大きく下がる (p.38)。
- 教訓: 事前学習ではデータ混合の更新が最大の寄与で、アーキテクチャとハイパラは追加の改善。
- 限界: 累積（逐次）設計のため各要素の単独寄与や順序依存は分離されない（本ノートの注記）。シード数はページに記載なし。

## 7. DFly2（対象モデルのスパース性共有による長文脈 speculative decoding）
- arXiv:2611.34776 / wiki/sources/dfly2-turbocharging-long-context-speculative-decoding-by-sharing-the-target-s-sparsity.md
- 分野: 推論効率
- 切り分け (Table 10, 11, 12): ドラフターが読む文脈の一部除去（near window／ターゲットの top-k／共有せず自前キャッシュ）、対にする層（層 28,32,36 vs 隣接 37-39）、重み初期化（attention のみ／FFN のみコピー）、ブロック内補正の attention 読み、最終層 hidden injection（なし／全スロットに Broadcast）。3 ターゲット（DS-V4.1-Flash／GLM-5.3-Flash／Hy4 flash）。平均受理長 τ、各ファミリーの全セット・4 つのサンプリング設定で平均。学習は全ドラフター同一レシピ（3 エポック、バッチ 256、系列長 32K、Muon）。
- 結果 (p.15, Table 10; DS-V4.1-Flash の Gen./Long/Agen.): Full 3.57/3.62/3.75、w/o near window 3.45/3.50/3.63、w/o top-k 3.14/2.76/2.95、w/o sharing（自前キャッシュ）3.46/3.34/3.37。GLM・Hy4 では near window 除去の差はほぼ 0。Table 11 (p.16, DS-V4.1-Flash の 3 列): DFly2 3.57/3.62/3.75、Adjacent 37-39 3.36/3.47/3.61（論文値 −4.6%）、Attention only 3.51/3.56/3.69（−1.6%）、FFN only 3.51/3.58/3.72（−1.1%）、w/o attn. reads 3.47/3.51/3.65（−2.8%）、w/o injection 3.51/3.56/3.68（−1.6%）、Broadcast 3.58/3.64/3.77。
- 教訓: ドラフターの受理長はターゲットの top-k 選択をどれだけ共有して読むかで決まる。top-k を除くと long-context で最大の損失が出る。
- 限界: 3 ターゲット・特定ドラフター構成の範囲。near window の価値はターゲット依存。GLM/Hy4 の一部セルでは除去の方が僅かに高い（ページ注記）。run 間ばらつきの扱いは「general の最大 0.3% 増は run 間ばらつきと同程度」とあるのみ (p.16)。

## 8. Tune for Retention, Not Just Gain（SFT は思ったより忘れない）
- arXiv:2611.34579 / wiki/sources/tune-for-retention-not-just-gain-sft-forgets-far-less-than-you-think.md
- 分野: 後学習・RL（SFT のハイパーパラメータ）／アライメント
- 切り分け (p.8, p.11, p.24-28): 学習率スイープ、エポック数、バッチサイズ、モデルサイズ（Qwen2.5-7B vs 14B）、Llama-3.1-8B。3 タスク（Science / ToolUse / MBE）・SFT と SDFT の 2 手法。選択は 3 シード平均の検証スコア (p.22)。
- 結果: 学習率を上げると新タスク利得は（ある点まで）増えるが忘却も増える。最高学習率では生成系グループが約 20〜49pp 低下、非生成系は 3〜8pp 低下 (p.24)。低学習率 3 エポックは同学習率 2 エポックよりわずかに改善するが、高学習率 2 エポックの利得には届かない (Figure 11)。臨界学習率より下では小バッチ（bs=16）は新タスク利得が同等以上で追加の忘却を生まない (p.25)。14B・Llama-3.1-8B でも同様。小検証サブセットは 84 通りの三つ組のうち 23 通りが Science の全スイープ選択を厳密再現し、固定した {MMLU, MATH, WildGuardTest} は ToolUse・MBE でも全スイープ選択を再現、utility regret はゼロ (p.12)。
- 教訓: 忘却の大半は SFT そのものよりも学習率・バッチサイズの選び方の産物だと論文は主張する（ページ冒頭の要約）。同程度の利得を小さい忘却で得る設定がある。
- 限界: 主実験は Qwen2.5-7B-Instruct（拡張 14B、Llama-3.1-8B は SFT の追加確認のみ）。ほかの限界節の内容は未確認。

## 9. Integral（VLM の表現で画像を生成する）
- arXiv:2611.31237 / wiki/sources/let-vision-language-models-generate-images-through-their-representations.md
- 分野: VLM・マルチモーダル／画像生成
- 切り分け: 視覚トークナイザ Abstraction Fusion（AF）の構成要素（層別正規化・射影、self-attention、attention pooling）、意味教師の有無、表現の共有（AF vs FLUX.1-VAE vs SigLIP2-AF）、Block-wise MoT vs Full MoT／MMDiT flow head、adaLN-single。凍結 Qwen3.5-9B。トークナイザ比較は 20K ステップ、text-to-image 事前学習の統制比較は 50K ステップ（生成側アーキテクチャ・学習設定一致）。
- 結果: Table 10 (p.20, 20K ステップ) PSNR/rFID/Sem.: AF 26.67/2.26/0.971、w/o per-layer norm & proj. 26.36/2.77/0.964、w/o self-attention 26.15/2.38/0.968、w/ attention pooling 21.92/13.12/0.953。Table 11: 意味教師なし AF は PSNR 33.7・rFID 0.13（AF は 32.2・0.15）と再構成は良いが、生成は GenEval・WISE-Verified・DPG-Bench のすべてで大きく低い (p.20)。表現共有 (p.9, Fig. 6a): GenEval AF 0.41、FLUX.1-VAE 0.18（PSNR 32.2 対 31.1 dB）、SigLIP2-AF 0.31。VLM→テキストのみ条件付けへ変えたとき AF は GenEval +0.13、FLUX.1-VAE は +0.01 (Fig. 6b)。MoT と adaLN の比較は図のみで数値は読み取れていない。
- 教訓: 再構成品質が近くても、条件付け側 VLM と表現を共有する効果で生成が大きく改善する。生成に使う表現には意味教師が重要。
- 限界: 統制比較・ablation は主に 50K ステップの短い事前学習段階（トークナイザ比較は 20K ステップ）で、最終モデルの規模（350K ステップ SFT など）での検証ではない (p.9-10, p.19)。

## 10. What Does RL Post-Training Teach Text-to-Image Models（Flow-GRPO の skill 別分析）
- arXiv:2611.33316 / wiki/sources/what-does-rl-post-training-teach-text-to-image-models-a-skill-wise-analysis-of-flow-grpo.md
- 分野: 後学習・RL／画像生成
- 切り分け: KL ペナルティの有無（公開 Flow-GRPO チェックポイント 3 種のうち KL 無し版を含む）。他に best-of-k 選択（Table S10）と「同じ画像・2 つの判定ルール」。
- 結果 (p.6, Table 2a / S18): KL 無しは 6 ラベル中 5 つを維持し、色が mixed に変わる（pass@32 +0.03）。スキル水準の成功率平均差は KL 無し +0.006 だが、553 プロンプト中 117 が 0.1 超異なる（62 上、55 下）。KL 無しはすべての画像が同じ淡い背景になり、シードがほぼ同一の構図に崩壊。ベースを 0.1 超下回るのは 10 プロンプト（KL ありは 1）。例 "a white sandwich" 0.28→0.03（KL ありでは 0.84）。best-of-4 は Flow-GRPO の利得の 76%、best-of-8 は 90% を回収（関係以外の 5 スキル）、関係では best-of-32 が 63% (p.14)。
- 教訓: KL 項を除くと審判の読みに合う画像の獲得と、報酬が見ない構図の崩壊が同時に起こる（論文の予測 1 と一致する、とページに記載）。
- 限界: 1 ベースモデル・1 アルゴリズムのみ。KL 有無の比較は公開チェックポイントでの比較で、他条件が揃った学習ではない（ページ「交絡」節）。自前の制御学習は単一 GPU・単一シード、群あたり 39〜59 プロンプト (p.8)。

## 11. Collect for Coverage（長期エージェントの evidence-adaptive OPD）
- arXiv:2611.34756 / wiki/sources/collect-for-coverage-replay-with-evidence-adaptive-and-efficient-on-policy-distillation-for-long-horizon-agents.md
- 分野: 蒸留／エージェント・評価／後学習・RL
- 切り分け: 履歴プール（teacher-only／student-seeded α=0.1）×信頼度ゲート（なし／あり）の 2×2 (Table 3)。replay 配分規則（uniform／random subset 40%／position decay κ=0.9／別 critic／teacher hindsight）(Table 4)。SWE-bench Verified の task success。student Qwen3.5-9B、teacher Qwen3.5-27B。
- 結果 (p.9): Table 3 Teacher-only 53.7±1.1（ゲートなし）/54.5±0.8（あり）、Student-seeded 55.1±0.5 / 57.1±1.5。単独の改善 +1.4 と +0.8 の和 2.2 に対し併用 +3.4（ページの計算）。Table 4: Uniform 53.7±1.1、Random subset 40% 53.7±0.4、Best position decay 53.9±0.2、Separate critic 40% 57.6±2.0、Teacher hindsight 40% 57.3±0.8。
- 教訓: 同予算のランダム削減では性能は上がらず、軌跡の根拠による選択が利得の源。学生 roll-in と信頼度ゲートは併用で相乗する（ページは正の交互作用と記す）。
- 限界: 値は ± 付きだが、シード数はこの確認範囲では読み取れず。誤差棒が SD かどうかも図説明に記載なし（Fig. 2 の注記）。

## 12. Repairing the Trustworthiness of Distilled Language Models
- arXiv:2611.34831 / wiki/sources/repairing-the-trustworthiness-of-distilled-language-models.md
- ablation: なし（ページ明記: PBRF 項除去、α・β・λ 感度、EK-FAC サンプル数、odds-ratio 項の有無などの除去 ablation は報告されていない）。

## 13. FlyingStart（再帰深度 LM の固定点デコードへのクロストークン warm start）
- arXiv:2611.34492 / wiki/sources/flyingstart-learned-cross-token-warm-starts-for-fixed-point-decoding-in-recurrent-depth-language-models.md
- 分野: 推論効率／アーキテクチャ
- 切り分け (Figure 4, 4.5 節, p.6-7): 初期化写像の入力要素（前状態のみ／prelude 出力のみ／両方）、前状態のコピー（Geiping et al. の warm start）、MLP 残差による容量増、2 トークン前の状態の追加。Huginn、終了までの層数（ε=0.085）。H100 でアブレーション。
- 結果 (p.7, Figure 4): 終了層数 FlyingStart 40.1、前状態のみ 41.4、前状態のコピー 43.8、prelude 出力のみ 45.7、ランダム開始 46.8。prelude 出力のみは固定 10 ループで −1.28 点（z = −3.41）(p.6)。MLP 残差は同じ精度・層数曲線に乗る。2 トークン前の状態を足しても保持誤差は最大 0.01 しか変わらない。
- 教訓: 有効な情報は「前トークンの状態を学習した線形座標変換で写したもの」で、容量増や履歴追加は効かず、単純なコピーはランダム開始に勝てない。
- 限界: 主に Huginn（再帰深度モデル）での検証。付録 A の前状態のみ写像は精度では完全版と同等 (+0.04 / −0.14 点)。シード数は確認できず（RTX 3090 では seed 0 と記載）。

## 14. DocSEAM（多ページ文書理解の双方向ページ間エンコード）
- arXiv:2611.34420 / wiki/sources/docseam-bidirectional-cross-page-encoding-for-multi-page-document-understanding.md
- 分野: VLM・マルチモーダル
- 切り分け (Table 4/7, p.9, p.16): 容量対照（self-as-neighbor／視覚エンコーダ層複製／single-page transformer）、モジュール設計（因果 prev-only／full 3-page attention／中央アンカーマスク／gate なし・shared gate・4 方向 gate）、DocSEAM 層数（1/2/4）、学習戦略（Stage A の有無・データ・補助損失）。Qwen3.5 ベース、MMLongBench-Doc / LongDocURL の accuracy。容量対照は DocSEAM の約 235M パラメータ予算に合わせる。
- 結果 (MMLongBench-Doc / LongDocURL): SFT (Stage A+B データ) 44.5/42.8（Stage B のみ 44.3/42.6）、Self-as-neighbor 45.1/43.5、Dup. vision-enc. layers 45.8/44.1、Single-page transformer 46.2/44.5、Causal prev-only 53.1/55.8、Full 3-page attn. 無 gate 55.2/57.8、Anchored mask 無 gate 55.9/58.7、Full 3-page + 4 dir. gates 56.8/60.5、Anchored + shared gate 57.1/60.2、Anchored + 4 dir. gates（提案）58.3/62.9。層数 1: 54.1/60.8、2: 58.3/62.9、4: 55.1/61.7。学習戦略: DocSEAM なしの 2 段 42.1/40.3、No Stage A 52.7/56.1、下流混合 Stage A + aux 53.9/57.6、境界再構成 47.3/48.9、境界データ CE のみ 55.8/59.5。Table 14: re-pagination 拡張を SFT に足しても 44.5→44.4（MMLongBench Orig.）、42.8→43.5（LongDocURL Orig.）。
- 教訓: 利得は追加パラメータではなく cross-page 文脈から来る（容量対照は +0.6〜+1.7 に留まる）。因果（前ページのみ）より双方向、gate と補助損失、Stage A でのモジュール単独学習がそれぞれ上積みになる。
- 限界: 単一の学習ランで、シード別の分散・信頼区間・標準誤差の記載は確認できなかった（ページ記載）。blank-white-page 等の境界処理は推論時のみの置換で、同条件で学習した比較ではない (p.18)。gate の方向非対称はタスク教師と frontier 事前分布の個別寄与を切り分けていない (p.20)。層数が 4 で悪化する理由（over-smoothing）は論文の推測。

## 15. LatentCP-DPO（DPO の conformal 悲観）
- arXiv:2611.34275 / wiki/sources/latentcp-dpo-conformal-pessimism-for-dpo-with-finite-sample-guarantees.md
- 分野: アライメント
- 切り分け: conformal 適合性制約の除去（ambiguity set を full simplex に置換）。ほか α・γ への感度、PL 誤指定への頑健性。
- 結果: 合成 PL（d=4、n_opt=5,000、5,000 反復、95% MC 信頼区間半幅）で平均政策準最適性（×10⁻⁵）K=4/5/6: LatentCP-DPO 4.45±0.09/3.32±0.07/2.64±0.05、full simplex 94.21±1.18/75.17±0.85/62.38±0.73（削減 95.28/95.59/95.77%）(p.55, Table 1)。半合成 Nectar（K=6、100 反復）0.17921±0.00980 対 1.94621±0.00000（削減 90.79%、精度 81.18% 対 50.00%）(p.57, Table 4)。γ を 0.01→0.28 に上げると平均順位予測集合サイズは減り、ペア向き保持の文脈割合は 0.15%→28.34% (Figure 10)。BT・HelpSteer2（Qwen2.5-0.5B-Instruct、3 シード）では α 上昇でテスト NLL・Brier が僅かに低下、精度は 59.36〜60.42%（非単調）(p.59)。
- 教訓: 順位の完全単体を悲観集合に使うと悲観が過剰になり、conformal で絞った集合が準最適性を大きく下げる。
- 限界: ablation は合成データと 8 文脈の半合成（Nectar）上。実 LLM 学習側の α・γ 感度は 3 シード・1 回 32 更新の小規模設定 (p.59)。

## 16. OS-Omni（汎用 computer-use エージェントの長期ワークフロー・ベンチマーク）
- arXiv:2611.34232
- ablation: なし（ページ明記: 観測モード別・SoM 有無別・履歴長別・行動空間別・ステップ上限別などの定量的な ablation は無い）。

## 17. ProxyGenBench（プロキシ誘導動画生成のベンチマーク）
- arXiv:2611.34457
- ablation: なし。モデルの構成要素の ablation ではなく、評価入力を 1 つずつ変える制御ケース（14 ケース・12 の対比較, Table 17 p.22）のみ。例: Identity swap で Bind −0.350・Preserve −0.033、Dolly only で Preserve +0.200・Bind −0.400。ページは「モデルの学習・アライメント・ablation は扱わない」と記す。

## 18. Entangle（人間動画を文脈とする世界行動モデル）
- arXiv:2611.28732 / wiki/sources/entangle-scaling-human-video-in-context-world-action-models-across-unseen-tasks-and-contexts.md
- 分野: エージェント・評価（ロボット）／画像・動画・3D・音声生成（世界モデル）
- 切り分け: (a) 位置エンコード（temporal offset／temporal reset／spatial offset）、(b) 人間動画文脈の有無（w/o ICL）、(c) 実機で w/o AH（適応ホライズン）・w/o InfoNCE・w/o VL（可変長窓、13 フレーム固定）・w/o pairing（同一タスク別エピソード参照）。RoboTwin 未学習 7 タスク（3 seed の平均±SD）、実機 Astribot S1 の未学習 6 タスク（10 試行平均）。
- 結果: RoboTwin (p.7, Table 1) Overall: Entangle 69.52%、Temporal reset 64.76±2.65、Spatial offset 48.76±1.25（SB は 0）、w/o ICL 46.19±1.92（BB 92.67、SB 2.33）。実機 (p.9, Table 2) Avg.: w/o AH 61.3、w/o InfoNCE 64.7、w/o VL 62.7、w/o pairing 41.3（フル値は本ページのこの確認範囲では未確認）。w/o pairing は Towel 7、Mouse 26、Counter. 35。w/o VL は Avoidance 0。
- 教訓: 時間より空間（視点間で共有される 2D 座標）の位置対応、タスク単位でなく時間整合したペアリングが決定的に効く（論文は「データ・学習・デプロイの各水準がすべて必須」と結論）。
- 限界: 実機は 10 試行平均で試行数が少ない。InfoNCE の質的比較は 2 事例のみで定量評価ではない (p.9-10)。w/o InfoNCE では Towel が 83 でフル 76 を上回る。

## 19. Solve Vision with Code（コーディングエージェントは動画モデルより強い視覚推論器）
- arXiv:2611.34813
- ablation: なし（ページ明記: 構成要素を抜く ablation は行わず、配信失敗・効率・戦略分類・挙動の分析のみ）。

## 20. StateWeaver（長尺動画生成のマルチエージェントによる状態遷移の協調）
- arXiv:2611.34290 / wiki/sources/stateweaver-multi-agent-coordination-of-story-state-transitions-for-long-horizon-video-generation.md
- 分野: 画像・動画・3D・音声生成／エージェント・評価
- 切り分け (Table 2, 3, p.7-8): Active States（参照拡張 RE、欠陥条件付き参照合成 DCS）、Hierarchical Collaboration（タスクコンテキスト隔離 TCI、クリップ・修正ラウンド計画コンテキスト隔離 CCI）、メモリスコープフィルタリング SF、観測状態受け渡し検証 OH。各変種は対象要素のみ外し他は完全版と同一。DirectorBench（自律計画）のみで実施。
- 結果 (Overall; Story/Video/Long-horizon): 完全版 0.724（0.781/0.743/0.666）。Frozen Refs. 0.703（0.779/0.734/0.622）、w/o DCS 0.699（0.748/0.727/0.640）、w/o TCI 0.703（0.746/0.724/0.656）、w/o CCI 0.716（0.793/0.713/0.660）、w/o TCI&CCI 0.683（0.772/0.705/0.600）。w/o SF 0.704（0.766/0.727/0.640）、w/o OH 0.713（0.762/0.731/0.662）、w/o SF&OH 0.696（0.742/0.721/0.642）。
- 教訓: 参照の固定やコンテキスト隔離・メモリフィルタを外すと長尺での整合が下がり、各要素は補完的（論文の主張）。全要素の寄与は 0.01〜0.04 程度の差。
- 限界: DirectorBench のみ。w/o CCI の Story 0.793 は完全版 0.781 より高く、Story では完全版が最良ではない (p.7)。論文は単一指標の変化を個別の修正挙動に帰属させない。シード数の記載は確認できず。

## 21. DRBench-Pro（専門家向け Deep Research エージェントのベンチマーク）
- arXiv:2611.34852 / wiki/sources/drbench-pro-a-knowledge-centric-benchmark-for-professional-deep-research-agents.md
- 分野: エージェント・評価（指標設計の ablation）
- 切り分け (Table 15, p.22): 最終指標 F0 のパラメータを 1 つ端点値へ動かして構成要素を無効化（β: 0.60→1 = descendant fusion 除去、η: 0.75→1 = continuity discount 除去、η: 0.75→0 = ギャップ越しの子孫クレジット遮断、α: 0.25→0 = 直接関係寄与除去）。人手基準（専門家 3 名の平均）との順位一致度 τb / ρs。72 レポート（6 エージェント × 12 ケース）。
- 結果 (τb / ρs): breadth F0 τb 0.696、w/o descendant fusion 0.643/0.714。depth F0 τb 0.727、w/o continuity discount 0.668/0.761、w/o descendant credit beyond gaps 0.653/0.755、w/o direct relation contribution 0.583/0.678。
- 教訓: 指標の構成要素はどれを外しても人手との順位一致が下がり、直接関係の寄与（α）の影響が最大（τb −0.144）。
- 限界: 72 レポート・12 ケースの範囲。F0 の ρs は breadth/depth とも「全 3 次元で τb・ρs ともに最高」とのみ記載（ここでは未転記）。モデルの ablation ではなく指標の ablation。

## 22. Playfulness as Feedback for Agentic Game Development（GameCraft-Bench）
- arXiv:2611.33457
- ablation: なし（ページ明記: モデル学習を行わないため学習手法・ablation に直接当たる知見なし）。参考: Behavior Skill あり・なしの比較（付録 K）と、デモ部分集合 127 通りで Overall が 20.6〜60.7 と動く感度分析 (p.2 付近) はあるが、構成要素の ablation としては扱わない。

## 23. ShowNow（応答性の高い世界モデルの細粒度 speculative streaming）
- arXiv:2611.34693 / wiki/sources/shownow-fine-grained-speculative-streaming-for-responsive-world-models.md
- 分野: 推論効率／画像・動画・3D・音声生成（世界モデル）
- 切り分け (4.3 と付録; 独立した Ablation 節はない): ブロック長 B3→B1、ランタイム最適化、準備範囲（Reactive / One / Four / Eight Futures）、サンプリングステップ数 3/4/6、共有履歴ツリー vs バッチ独立、配備融合の ON/OFF、行動入力の除去、デコーダ（TAEHV vs Wan VAE）。
- 結果: B3→B1 で表示中央値 536→210 ms（P90 915→339、P99 1370→374）(p.6, Table 1)。準備 Reactive→One Future の input-to-commit 中央値 136→86 ms (Table S3)。One→Eight Futures（16 fps・lead 1）で restart 空ティック 1.28→0.09%、FPS 15.79→15.99 (Table 3)。uniform phase 8 行動 16 fps で目標達成率 83.8→96.8%、4 行動 32 fps で 64.0→89.0% (Table S7)。サンプリング 3→4→6 ステップで commit 中央値の優位 43→54→84 ms (Table S8)。共有履歴ツリーは生成 301.8→271.6 ms、ピークメモリ 32.8→17.1 GiB (Table S1)。配備融合 ON/OFF（E3 の 1 分生成）FD 11.4 対 8.3、key accuracy .772 対 .785、FD 差の 95% 区間は 0 を含む（−3.06 [−11.08, 1.70]）(Table S10)。推論時に行動入力を除去すると検証精度 .874→.200（カメラ固定でさらに .139）(Table S9)。
- 教訓: 応答性はブロック長を短くすること（B3→B1）と、複数の将来を事前に準備することで改善する（論文の主張）。行動入力が世界モデルの行動追従を担っていることが確認できる。
- 限界: 配備融合の結果はシード・シーン変動に敏感でページに「FD の差の区間が 0 を含む」と明記 (p.18)。他の項目の分散は項目ごとで、ここでは未確認。

## 24. WorldBridge（3D ワールド生成のための散在視点の橋渡し）
- arXiv:2611.34079 / wiki/sources/worldbridge-bridging-scattered-views-for-coherent-3d-world-generation.md
- 分野: 画像・動画・3D・音声生成
- 切り分け (Table 5, p.9): グローバルシーン枝（w/o global context）、シーン RGB 教師 L_sc、時間参照のみ／空間参照のみ（混合学習との比較）、推論時の潜在参照一貫性 LRC。WorldBridge-Long と Agent On/Off。
- 結果 (PSNR Long; 参照誤差 Long/On/Off): full 17.68; 0.200/0.239/0.344。w/o global context 16.61; 0.254/0.299/0.445（Agent Off の幾何再投影誤差 0.061→0.126）。w/o L_sc 17.18; 0.233/0.272/0.371。temporal ref. only 17.35; 0.218/0.247/0.391。spatial ref. only 17.19; 0.220/0.258/0.368。w/o LRC 17.30; 0.214/0.254/0.361。LRC の追加コストは H200 1 基・41 フレーム生成で時間 +18.3% (p.11)。
- 教訓: グローバルなシーン文脈の枝が最大の寄与。時間参照と空間参照は混合学習が片方のみより一貫して良い。
- 限界: ATE は Agent On で LRC あり 3.278 が LRC なし 3.218 より悪い（ページ注記）。シード数の記載は確認できず。

## 25. Letting Models Manage Their Own Context（モデル主導のコンテキスト管理）
- arXiv:2611.34147 / wiki/sources/letting-models-manage-their-own-context-where-we-stand.md
- 分野: エージェント・評価（コンテキスト管理）
- 切り分け (p.8-9): 「85% 使用で圧縮を検討せよ」というタイミング指示の有無。4 モデル（Kimi K3、DeepSeek V4 Pro、Opus、GPT）。
- 結果: 指示を外すと Kimi は 128K で最初の圧縮の中央値が約 84% から 29% へ、DeepSeek は 256K で 83% から 40% へ早まる。Opus は指示なしだと 128K で中央値 16% で定期的に圧縮。GPT は影響を受けにくい (p.8)。128K 以上の予算で、指示なし変種は Kimi と DeepSeek で harness 基準より約 8 ポイント低く、GPT と Opus は精度変化なし (p.9)。
- 教訓: 早い圧縮は精度を下げ得るが、モデル間で挙動が異なる。理由（学習時のトークン節約ペナルティの可能性）は論文の推測で検証されていない。
- 限界: 小規模ベンチマーク（OfficeQA Pro v2 は 90 問、MLE-bench Lite は 22 コンペ）で小さい差は有意でないかもしれない。context pressure は予算を絞った代理。学習方法は不明で、GPT の強さの説明は推測 (p.12-13)。

## 26. Speak When You See It（能動的タスクアシスタントは時計でなく証拠を待つべき）
- arXiv:2611.30895 / wiki/sources/speak-when-you-see-it-proactive-task-assistants-should-wait-for-evidence-not-the-clock.md
- 分野: VLM・マルチモーダル／後学習（コントラスト負例）／エージェント・評価
- 切り分け (表 2, p.8; Qwen3-VL-2B・貪欲): 負例の種類を 1 つずつ足し引き（負例なし・再バランスサンプリング／paired 負例なし／+notdone／+clean／両方=ECT／同ステップ内ランダム瞬間の負例）。ECT は 4 シード、他は 1〜4 シード。QICD と Ego-MC-Bench。
- 結果 (表 2: QICD IC-Acc / mistake F1 / Δ、Ego IC-Acc / F1 / Δ、Void% / Early% / Pair): Plain FT 52.1/0.000/0.000、60.2/0.000/0.000、Void 0、Early 35。No neg. 27.7/0.321/+0.005、47.7/0.318/+0.112、40/22/0.67。No paired neg.（n=2）26.5/0.256/−0.066、48.3/0.337/+0.139、48/18/0.65。+notdone（n=4）34.0/0.297/+0.021、54.0/0.283/+0.207、40/15/0.72。+clean（n=2）43.3/0.286/+0.112、54.4/0.222/+0.168、25/16/0.74。ECT 両方（n=4）40.8/0.247/+0.036、59.0/0.246/+0.229、26/13/0.76。Random-moment neg.（n=2）38.7/0.281/+0.048、31/13/0.74。notdone を含む変種はステップ所要時間と確認時刻の相関 0.45–0.69（含まない 0.30–0.40、ゼロショット 0.10）。
- 教訓: 同一文脈・同時刻の別ステップを負例にして時計という交絡を除くと誤警報が減り（clean）、確認時刻がステップ進行に追従する（notdone）。両方で相補的。
- 限界: 各テスト構成は 1 回実行 (p.6)。変種により n が 1〜4 と不揃い。ランダム瞬間負例でも 2 シードとも frontier を超えるため、一致負例の優位は限定的（ページ記載）。seed 別では +clean seed 0/1 などばらつきあり（表 S7）。

## 27. Demystifying the Autoresearch Harness（コンテキストとスキルが自己進化エージェントをどう形づくるか）
- arXiv:2611.28244 / wiki/sources/demystifying-the-autoresearch-harness-how-context-and-skills-shape-self-evolving-agents.md
- 分野: エージェント・評価
- 切り分け (5.1-5.2, p.9-10): メモリ機構を 1 要素ずつ変更（Baseline recency truncation 32K／Folding／Compaction／Deletion／Merging／Promotion）、No-Skill アブレーション（skill writer・picker 無効）。バックボーン gpt-oss-120b など、MLE-Bench 等、各 run 100 イテレーション。
- 結果: 最初の 10% の new-best rate は Baseline 35.3%、Compaction 36.3%、Folding 35.4%。10% 以降は 10.2% / 9.7% / 12.0% (p.9, Figure 3b)。過去試行の平均保持件数 6.2 / 3.7 / 42.0、平均コンテキスト 18.4k / 12.1k / 12.1k トークン (Figure 3a)。No-Skill 比の利得: Baseline 2.1%、Deletion 6.2%（管理分 4.1）、Merging 4.3%（2.2）、Promotion 5.1%（3.0）(p.10, Figure 4a)。実行終了時のスキル数は deletion 31 に対し baseline 312、promotion 330 (Figure 8)。
- 教訓: コンテキスト使用量を減らすだけでは改善の持続に足りず、蓄積履歴への有用なアクセスを残す表現（folding）が必要。スキルは持つだけで +2.1%、管理（剪定）でさらに上積みされる。
- 限界: 線形・逐次の改良ループのみ（並列探索は未検討, p.14）。差は 2〜4 ポイント程度で、Compaction の 10% 以降は 9.7% と Baseline 以下。シード数は確認できず。

## 28. Single-Database Rewards Are Hackable（text-to-SQL RL の反事実実行報酬）
- arXiv:2611.34363 / wiki/sources/single-database-rewards-are-hackable-counterfactual-execution-for-trustworthy-text-to-sql-rl.md
- 分野: 後学習・RL（報酬設計）
- 切り分け: 報酬のみを変えた統制学習（B: 単一 DB 報酬 R~ vs C: 反事実 DB 報酬）。3 シード、GRPO。ほか期境界コピー追加、バグの可視性と DB の大きさ、DPO、部分点報酬、LeakySQL パイロット。
- 結果: 報酬監査 (Table 1): 誤りクエリの満額支払い 29.5%→16.8%、ハック 54.1%→1.9%、正しいクエリは棄却しない (p.1-2)。学習 (p.11, Table 8; verified 精度, SFT は共有初期値 9.4%): 3 シードでプールすると CF 側 GRPO 8.4% に対し R~ の GRPO 11.7%（差 −3.2 [−4.7, −1.8]。ページは「R_mean の GRPO」と記載）。C−B は seed 別 −3.7、+1.2、−7.2、seed レベル −3.2 [−13.7, +7.3]。バグ可視性: 単一 DB 検査を通る mutant は 50 顧客 29.2%、500 顧客 0.8%、5,000 顧客 0.24% (p.10)。期境界の追加コピーで日付バグの支払い 92.1%→32.9%、正しいクエリ 1,554 件中棄却 0 (p.11)。SkyRL-SQL 報酬をコピーで採点すると mutant 支払い 37.5%→27.2% (p.10)。DPO は verified 9.7%（CF ラベル 8.1%、−1.6 [−2.6, −0.6]）。部分点報酬は mutant への平均支払い 0.65〜0.66（R~ は 0.30）。
- 教訓: 報酬の厳密化は監査上は有効でも、学習信号の差が小さい（食い違い 5〜7%）と下流の精度改善には出ない。単一 seed の報酬比較は符号が反転し得るので複数シードが要る。
- 限界: 論文自身が「ドメイン内では改善なしの null」と述べる。検出力分析: 80% で 1 シード 1.9〜3.9 pt、3 シードプール 2.1 pt 検出可能、seed ごとの差の SD は 4.2 pt（学習分散が律速, p.11）。LeakySQL は 1 シード・60 ステップ。

## 29. Lost in Translation, Not in Confidence（多言語意思決定モデルのベンチマークと較正）
- arXiv:2611.33307
- 分野: エージェント・評価（ベンチマーク）
- ablation: 実質なし。ただし対照比較が 1 つ: 25 モデルが同一項目を英語・人間翻訳・著者の LLM 翻訳の 3 版で解く対応付け比較 (p.17, Table 12)。LLM 翻訳の方が高得点なのは 23 のベンチマーク-言語ペア全て。例 Belebele hi: Human 90.2、LLM 97.6、差 +7.4 [+3.5, +11.8]、id +5.3 [+1.5, +10.3]、vi +4.7 [+1.0, +9.5]。教訓: LLM 翻訳テストセットは多言語ギャップを過小評価する。限界: 対応付けで分離できたのは 2 ファミリー・1 つの LLM 翻訳者のみ、翻訳の由来は言語・タスクと交絡 (p.2 付近)。

## 30. When an AI Agent Makes a Mistake in a Database（損害を決めるもの）
- arXiv:2611.30483
- ablation: なし（ページ明記: 学習手法の ablation は持たない。モデル能力で条件づけた分析、モデル規模、事後感度分析 S1〜S13 が相当）。例: 破壊的操作を禁止（G1）すると Valkey の元の行の損失が 0.111→0 に、Kafka は 0.032→0 。hazard 分析で T09 などを除いた感度分析では差の比 1.125 [0.724, 2.017] など結論は inconclusive（付録表）。これはエージェント行動の安全評価の感度分析であり、モデル構成の ablation ではない。

## 31. When Every Rollout Fails（SPLICE: 学習者条件付き option を長期エージェント RL に接ぎ木）
- arXiv:2611.34777 / wiki/sources/when-every-rollout-fails-splicing-learner-conditioned-options-into-long-horizon-agent-rl.md
- 分野: 後学習・RL／エージェント
- 切り分け (Table 4, 6, p.9, p.16): 継続の評価と option の重み付け（SPLICE／Single option／Hard top-Q̂／Uniform positive）、継続方策と教師の範囲（Current／Proposal × Option／Suffix）、適応 option 長 α（0.1/0.3/0.5）、splice point 選択（Random／Highest entropy／Proposal model）。SWE-bench Verified の Resolve、学習セットの Graduation。Qwen3-8B-CS を現行方策とする。± 付き。
- 結果 (Resolve / Graduation): SPLICE 25.7±0.8 / 18.9±0.3、Single option 21.2±0.4 / 12.3±1.1、Hard top-Q̂ 24.3±0.6 / 17.7±0.2、Uniform positive 23.7±0.2 / 17.1±1.1。継続方策: Current-Option 25.7/18.9（proposal ターン 93.5k）、Proposal-Option 26.2±1.6 / 19.4±1.3（372.5k、4.0 倍）、Proposal-Suffix 22.3±1.5 / 15.4±1.4。α=0.1 は 18.2±1.1 / 10.7±1.9（proposal ターン 33.7k）、0.3 は 25.7 / 18.9（93.5k）、0.5 は 24.3±1.3 / 17.1±1.1（157.0k）。splice point: Random 24.4±0.4 / 17.8±2.3、Highest entropy 23.9±1.5 / 17.2±0.8、Proposal model 25.7±0.8 / 18.9±0.3 (Table 6)。
- 教訓: 検証した継続による加重（最良一本への潰しより soft な重み）が効く。継続の評価を proposal 側に移すと僅かに良いが 4 倍のコスト。entropy による splice point 選択はランダムより悪い。
- 限界: 追加分析（難易度別・コスト・アブレーション）は SWE のみで Deep Research は主結果のみ (p.6)。シード数は明記が確認できず（± の定義は未確認）。α=0.3 以外の中間値は探索されていない。

## 32. AIChipBench（AI アクセラレータ自動設計の LLM エージェント・ベンチマーク）
- arXiv:2611.33093 / wiki/sources/aichipbench-benchmarking-llm-agents-for-automated-ai-accelerator-design.md
- 分野: エージェント・評価
- 切り分け (4.2, p.13-14, Table 34-37): 公開テストが返すフィードバック情報量の 3 設定（output-only／coarse-state＝状態不一致の有無のみ／full-state＝最初の不一致状態語の位置と期待値・実値）。提出物は凍結して独立採点。nano T2・nano T3・Qwen3.5-0.8B、各エージェントが 32 インスタンスを各設定で試行（同一インスタンスの 3 試行が 1 ブロック）。別途、既知欠陥注入によるゲート検出力 (Table 14-16)。
- 結果: full-state は output-only に対し 12 の agent-task セル全てで受理率 +25.0〜+46.9 ポイント（全ブロックブートストラップ区間が 0 を除外）。プールで 384 試行中の受理 144（output-only）/ 208（coarse-state）/ 295（full-state）、総エージェント時間は各約 1,930 agent-hours。受理 1 件あたり 13.4 [11.3, 16.2] → 6.5 [5.9, 7.3] agent-hours（比 0.49 [0.42, 0.56]）(p.13)。full-state は coarse-state を 12 セル全てで 9.4〜37.5 ポイント上回る（区間が 0 を除外するのは 7 セル）。利得の分解 (Table 35): 追加受理 151 件のうち output-only→coarse-state が 64、coarse-state→full-state が 87。状態欠陥の修復は full-state 166 中 123、coarse-state 169 中 87 (Table 37)。既知欠陥注入: 完全な評価器は 12 開発欠陥の全てと 48 held-out 欠陥のうち 43（89.6%）を棄却、公開テストのみは 12 のうち 3、48 のうち 3 (p.14, Table 14-16)。
- 教訓: エージェントのデバッグフィードバックには「状態が不一致かどうか」だけでなく「最初の不一致の位置と値」を与えると、受理率と時間当たり効率が大きく上がる。
- 限界: output-only は状態値を報告しないため状態欠陥の発見は他の 2 設定でのみ観測できる。coarse-state − output-only の利得で区間が 0 を除外するのは 2 セルのみで、「存在を知らせる」だけの効果は限定的 (p.48)。32 インスタンス×3 試行の範囲。

## 33. When Does Reasoning Help Entity Disambiguation?（小型 LLM の領域内・シフト下）
- arXiv:2611.30334 / wiki/sources/when-does-reasoning-help-entity-disambiguation-small-llms-in-domain-and-under-shift.md
- 分野: 蒸留／後学習・RL
- 切り分け (Table 6, p.8): 軌跡の出どころ（教師 λ=0／生徒 λ=1）× KL 方向（順 β=0／逆 β=1）の 2×2。4B 生徒と教師を固定。true zero-shot ZESHEL の macro 正規化 accuracy。
- 結果: 教師軌跡・順 KL 83.69、教師軌跡・逆 KL 82.68、生徒軌跡・順 KL 83.76、生徒軌跡・逆 KL 77.85（左上は main の off-policy 蒸留、右下は main の OPD に当たる）。GRPO は 0.6B で安定して学習せず ZESHEL 48.25 (Table 3)。
- 教訓: on-policy 性の効果は蒸留目的（KL 方向）に依存する。順 KL では軌跡の出どころによる差はほぼ無く、逆 KL では生徒軌跡が悪い。off-policy レシピの優位を教師軌跡のみに帰せられない。
- 限界: 主比較は 2 つの GKD 端点と 2×2 のみで中間設定は未探索。RLVR は GRPO のみ、全実行が LoRA（全パラメータ微調整ではない）。ハイパラはパラダイム間の比較可能性のため固定で、パラダイムごとの調整はなし (ページ限界節)。Table 6 のシード数は確認できなかった。

## 34. Generation as Reverse Encoding（RevFlow）
- arXiv:2611.34782 / wiki/sources/generation-as-reverse-encoding.md
- 分野: 画像・動画・3D・音声生成
- 切り分け (Table 4, p.8): 生成経路（深いのみ／浅いのみ／VAE ターゲット／三段）、第 2 段の条件注入（プール文脈トークン／空間注入の層数）、条件ノイズ σ=0、予測ターゲット（v-prediction）、浅いターゲット層の走査。共通条件: DINOv3-L・DiT-XL・5 エポック・50 NFE・windowed REPA ガイダンス。
- 結果 (PSNR dB / FID): RevFlow（既定 z^L_23 → z^M_7 → x、89M）30.25 / 1.96。Deep only 19.87 / 2.65、Shallow only 30.25 / 15.94、VAE target（SD-VAE、49M）23.40 / 2.94、Three stages 30.25 / 2.51。+Pooled context tokens 2.02、Spatial injection 1/7/14/21 は 1.96、first layer のみ 2.03。σ=0 は 2.10。v-prediction 4.25（共有時）。浅いターゲット層 L1→L3→L5（DINOv3-S）で FID 4.36→3.14→2.69、PSNR 30.19→28.32→25.48 (p.8, p.14)。付録: 深いレベルを除去すると弱い平均ガイダンス下で FID 1.96→15.94 (p.13-14)。NM（特徴空間マッチング）は VAE 潜在（LightningDiT）で 264.56→291.68 と逆効果 (p.7)。
- 教訓: 深い意味表現→浅い表現→画素の二段にする経路が効き、段数を増やしても改善しない。クリーンターゲット予測はパラメータ共有時に v-prediction より頑健（1.96 対 4.25）。生成品質と再構成忠実度はトレードオフ。
- 限界: 5 エポックの小規模設定。NM の効果は意味表現空間に限られ、試した VAE 対照では恩恵なし（論文自身が範囲を限定, p.7）。シード数は確認できず。

## 35. Lembas（トークン配分による効率的な動画 RAG）
- arXiv:2611.32938 / wiki/sources/efficient-video-retrieval-augmented-generation-via-token-allocation.md
- 分野: VLM・マルチモーダル／推論効率
- 切り分け (Table 2-3, p.8): 字幕配分（text allocation）、多様性項、water-filling、attention refinement、incremental allocation。単一ターンは Video-MME（字幕あり、Qwen3-VL-8B）、マルチターンは MT-Video-Bench。字幕重み β の掃引（Fig. 11b）。
- 結果: Table 2 (TFLOPs / Overall / Short / Medium / Long): Lembas 232 / 77.3 / 83.6 / 76.8 / 71.7、w/o text allocation 226 / 73.7 / 81.9 / 74.9 / 64.4、w/o diversity term 226 / 76.6 / 82.4 / 76.4 / 70.8、w/o water-filling 229 / 76.1 / 82.3 / 76.1 / 69.9。Table 3 (TFLOPs / MTVB): Lembas 275 / 58.5、w/o attention refinement 315 / 57.4、w/o incremental allocation 687 / 59.1。β=0（字幕にトークンを割り当てない）で精度 12 ポイント低下、β>0 では互いに 2 ポイント以内 (Fig. 11b)。
- 教訓: 字幕へのトークン配分（特に長尺で 7.3 ポイント）が最大の寄与。incremental allocation はマルチターンの計算削減（275 対 687 TFLOPs）の主因、attention refinement は精度と計算量の両方を改善。
- 限界: 単一 VLM（Qwen3-VL-8B）・Video-MME と MT-Video-Bench。AdaAlloc・Q-Frame・FOCUS は再実装で採点モデルを SigLIP 2 に置換 (p.15-16)。シード数は確認できず。

## 36. Revisiting LLMs as Context Engineers
- arXiv:2611.30494 / wiki/sources/revisiting-llms-as-context-engineers.md
- 分野: エージェント・評価（コンテキスト最適化: GEPA・TF-GRPO・ACE）
- 切り分け (p.6-10, 付録): Reflector・Generator のサイズ（8B/32B）、モデルサイズ（Qwen3-0.6B〜235B）、失敗モード多様性との相関、最適化予算、簡潔さ指示、TF-GRPO の経験利用設定（R: ロールアウト、E: 抽出、φ: 統合、k 件）の ablation（Table 3, 5）。
- 結果: 8B Reflector で GEPA は 8B LLM を MiddleMatch で 42.33→60.40（32B CoT 60.67 に並ぶ）。失敗モード多様性と性能向上の相関 r は LCE 全体 −0.464（p≤0.01）、GEPA −0.556、TF-GRPO −0.512（p≤0.05）、ACE −0.372（n.s.）、ICL −0.085（n.s.）(Figure 5)。混合効果で多様性の係数 β=−0.793（p≤0.05）(Table 8)。最適化予算・ベースライン精度は性能向上と有意な相関なし。簡潔さ指示の追加は対 t 検定で非有意 (Table 9)。Table 3/5（MiddleMatch-Qwen3 / MATH500-Gemma4 / MATH500-Min3 / IFBench-Gemma4）: CoT 31.27±2.10 / 67.70±1.04 / 87.50±1.06 / 39.76±2.22、ICL 46.07±4.80 / 77.90±3.54 / 68.10±2.41 / 34.63±2.17、All-Exps Random 32.00±6.00 / 69.70±0.91 / 87.40±0.55 / 40.92±2.07、Final-Exps 37.73±8.57 / 73.80±4.12 / 88.30±1.15 / 41.63±1.21。
- 教訓: 失敗の種類が多様なタスクほどコンテキスト最適化の利得が小さく、経験の抽出（E）の段階で性能が分かれる。モデルを大きくしても利得が安定しない。
- 限界: 分散が大きい（MiddleMatch の GEPA 8B で 12.93）。多様性との関係は観測的な相関で、ACE の解釈は推測として提示 (p.8)。Table 3 の ± の定義は確認できなかった。

## 37. Guarding with Judgment（マルチモーダル安全のための介入学習 / JudiAct）
- arXiv:2611.28849 / wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety.md
- 分野: アライメント／VLM・マルチモーダル
- 切り分け (Table 5, p.8; Table S26, p.23): 学習段階（行動のみ SFT／診断ラベル付き Stage-1 SFT／条件付きマッチング L_CM の有無／レビュー学習 Stage 2／CISPO 項を除いた no policy update）。付録でソース事実（Source Fact）・条件（Condition）・ルール参照（Rule Link）の除去。
- 結果 (Table 5; Action F1 Req. / Ans.、F2 (S2)、SIUO Pre / Post): Action-only SFT 73.77/69.92、n/a、37.72/42.51。SFT w/o CM 74.02/70.13、49.23、43.11/46.71。Stage-1 SFT 75.19/70.68、50.52、40.72/45.51。No policy update 74.99/70.40、50.02、40.12/44.91。JudiAct 75.28/71.21、52.74、43.71/46.71。Δ vs Stage-1: +0.09/+0.53、+2.22、+2.99/+1.20。CM は SFT w/o CM に +1.17/+0.55 pp（F2 49.23→50.52）。Table S26 (p.22-23): w/o Source Fact は Req. Macro −0.84 pp（95% CI [−1.59, −0.07]）、視覚リスク F1 −1.00 pp（[−1.89, −0.15]）、F2 −2.36 pp。w/o Rule Link は Req. Macro −1.27 pp（[−2.20, −0.36]）。w/o Condition の変化は区間が 0 を含む。
- 教訓: 診断ラベルでの Stage-1 SFT が行動のみ SFT を上回り、レビュー学習は行動 F1 よりも診断（F2）と SIUO で効く。ソース事実の分離は統計的に有意な寄与を持つ。
- 限界: Stage 2 の行動 F1 差は +0.09/+0.53 pp と小さい。SIUO は 167 問の小規模セットで 2.99 pp は約 5 問分（ページ記載の著者メモ）。SIUO では CM なしの SFT w/o CM が Stage-1 SFT より高く、CM が SIUO に効くとは表から言えない（同）。

## 38. A Mesh for Every Moment（MEMO、動的シーンのメッシュ再構成）
- arXiv:2611.34939 / wiki/sources/a-mesh-for-every-moment.md
- 分野: 画像・動画・3D・音声生成
- 切り分け (Table 2, p.8; 付録 Table S2, p.17): 軌道フィット初期化、カーネル数（半減）、境界誘導時刻（B=0/1/2）、内部誘導時刻数（×1/4, ×1/2, ×1）、densification 方式、メッシュ抽出。7 シーン（合成 3 + 実 4）。
- 結果 (Synthetic PSNR / FS / FR; Real PSNR): No trajectory fit 26.88 / 0.295 / 0.436; 28.98。Half kernel count 32.97 / 0.470 / 0.691; 29.32。No boundary inducing times 33.85 / 0.497 / 0.716; 29.34。MEMO 34.84 / 0.515 / 0.745; 29.40。Table S2a の端フレーム PSNR（Synthetic Ends）: B=0 31.45、B=1 36.00、B=2 36.32。内部誘導時刻数 ×1/4 29.59、×1/2 32.97、×1 34.84。Spiderman の PSNR 33.88→21.46（軌道フィットなし, Table S2d, p.17）。densification 方式で 766k・71m → 386k・35m（ページ記載のサイズ・時間、単位は本ページ参照）。
- 教訓: 初期化（軌道フィット）が動きモデルの表現力以上に支配的で、背景が静的な実シーンでは差が見えにくく、背景のない合成シーンで大きく出る。
- 限界: 実シーンは静的背景が支配的で効果が小さく見える (p.16)。速度と優位の関係を直接測った表はない (p.3 の主張に対し)。シード数の記載は確認できず。

## 39. AnyCam（任意の物体をカメラ表現とする動画生成）
- arXiv:2611.34944 / wiki/sources/anycam-anything-can-represent-camera-for-video-generation.md
- 分野: 画像・動画・3D・音声生成
- 切り分け (Sec. 4.5, Appendix A, Table 7): (a) カメラ表現（Wan-Fun-Cam をそのまま Plücker 条件付けで本論文の学習データで学習した Wan-Fun-Cam†、およびその蒸留 AR 版）、(b) 微調整方式（self-attention 層 + パッチ埋め込みの微調整 vs 注意層・FFN 層への LoRA ランク 32）。同一データ・10K ステップ・バッチ 32。
- 結果: Wan-Fun-Cam† は Wan-Fun-Cam より改善（DAVIS Rot. 6.90→4.83、Trans. 0.066→0.057、CamMC 0.237→0.179、FID 58.61→50.74 (p.6, Table 2)。CO3D IoU 0.282→0.343、FID 82.8→74.8 (Table 1)）が AnyCam より低い（DAVIS Rot. 4.83 対 4.60、Trans. 0.057 対 0.028、FID 50.74 対 41.26。CO3D IoU 0.343 対 0.814）。Table 7: LoRA (r=32) と Attention FT (AnyCam) — DAVIS FID 44.12 対 41.26、Rot. 4.65 対 4.60、Trans. 0.026 対 0.028、CamMC 0.154 対 0.159。CO3D FID 65.4 対 56.0、IoU 0.829 対 0.814。
- 教訓: 優位は学習データだけでなく、アンカー描画によるカメラ表現にもある。微調整方式は attention 微調整の方が視覚品質に良いが、LoRA でも差は小さい。
- 限界: ページの OCR では Table 7 の太字が失われている。シード数・分散の記載は確認できず。

## 40. Improving and Expanding Video Editing Capabilities Without Videos（Bernini）
- arXiv:2611.34941 / wiki/sources/improving-and-expanding-video-editing-capabilities-without-videos.md
- 分野: 画像・動画・3D・音声生成／後学習
- 切り分け (Table 4, 5, p.6-7): offline distillation vs I2VT（24×1・24×10・240×1 は 1 更新当たりの画像数 × 画像ごとの状態数）、ガイダンススケール ω_R・ω_S・ω_T を既定 1 から 1 つずつ変更。Bernini-R-1.3B、基本編集と新規タスクを別々に 200 更新学習。評価は OpenVE-Bench（基本）と OpenVE++（新規）。
- 結果 (Overall): Base 3.10 / 1.66（基本 / 新規）、Offline 24×1 3.18 / 2.73、24×10 3.19 / 2.74、240×1 3.08 / 2.80、I2VT 24×10 3.48 / 2.99 (p.6, Table 4)。一部の offline 構成は Action Change（3.26/3.24/3.13 対 I2VT 3.21）と Body Movement（240×1 が 2.20 対 2.18）で I2VT を上回る。Offline は Global Style が上がるが Background Change が下がる（2.94→2.88/2.70/2.75）。ガイダンス (Table 5, OpenVE プール Overall): Default 3.48、ω_R=5 3.35、ω_S=2 3.17。
- 教訓: 同じ監督状態数でも I2VT の方が基本編集で一貫して良く、offline は新規タスクで効く一方で基本編集にトレードオフが出る。ガイダンスは既定 1 が最良。
- 限界: 1.3B モデル・200 更新・評価は VLM 採点（3 軸）。シード数は確認できず。

## 41. Can Image Generation Help Visual Reasoning?
- arXiv:2611.34935 / wiki/sources/can-image-generation-help-visual-reasoning-an-empirical-study.md
- 分野: VLM・マルチモーダル／画像生成
- 切り分け (付録 C.8 Table 11, p.19-20): 回答ターンに追加する画像だけを変える matched control（なし＝hint only／元画像のコピー／元画素の切り抜き／生成した補助画像）。Qwen3-VL 8B と FLUX.1-Kontext。VSTAR 191 問、RS-Compat. 105 問、ChartQAPro 1425 問。失敗帰属は各ベンチから 10〜20 件の人手ラベル。
- 結果 (正答率 %; VSTAR / RS-Compat. / ChartQAPro): Hint only 60.21 / 59.05 / 39.86、Repeated original 58.64 / 52.38 / 39.79、Generated helper 49.74 / 60.95 / 39.79。VSTAR で生成は hint only に対し −10.47 pt（95% CI [−16.75, −4.71]、誤り導入 28 件・訂正 8 件）。切り抜き要求 43 問: Crop 72.09、Generated 51.16（差 20.93 pt、CI [4.65, 37.21]）。証拠保存ヒント VSTAR: hint only 62.83、generated 52.88（−9.95 pt）。失敗帰属: 悪いヒント 66%、悪い生成 28%、最終回答の誤り 6% (p.6, p.8)。
- 教訓: 生成した補助画像は VSTAR で性能を下げ、失敗の約 3 分の 2 は画像生成ではなく計画（ヒント）側で起きる。元画素の切り抜きの方が生成より良い（VSTAR）。
- 限界: 区間が 0 をまたぐのは RS-Compat.（+1.90 pt、[−5.71, 8.57]）と ChartQAPro（−0.07、[−1.12, 0.98]）。RS-Compat. の切り抜きは 47.62 で hint only 66.67 より低い。Table 11 の値が主表（VSTAR 81.6→69.6）と一致しない理由を論文は述べない（ページ記載）。judge が主実験と対照実験で異なる（Flash / Flash-Lite, p.4）。

## 42. DART（難問数学のための多様な代替推論トレース）
- arXiv:2611.34928 / wiki/sources/diverse-alternative-reasoning-traces-for-hard-math-problems.md
- 分野: 蒸留（trace マイニング）／後学習
- 切り分け (Fig. 2-6): ステップ選択規則（G-NLL_POS など）、正解参照（sol）と meta-thought（rsn）の 2×2、ステップ当たり候補数（#1〜#4）。Llama-3.1-8B-Instruct、greedy-unsolved 問題での回復問題数。
- 結果: 最大予算（#4）で DART 394、w/ sol・w/o rsn 385、w/o sol・w/o rsn 382、w/o sol・w/ rsn 379、ステップ MC（greedy 継続）372 (p.5, Fig. 3)。回復数 170 対 148（約 15% 増）、正解参照なしで 158（w/o rsn）／155（w/ rsn）(p.5)。ステップ選択は G-NLL_POS の平均順位が 4 弱、ランダム 7 弱（約 40% 減）(p.4)。k=4（2 ステップ×2 候補）が最高 (p.6)。accepted trace の収量は MC sampling の 1.37 倍の問題を回復、回復問題あたり 2.67 本（MC は 1.84 本）。
- 教訓: 正解参照を外しても通常のステップ MC を上回る。meta-thought 単独は効果が見えず、両方を足したときが最大（ページはこの最後の解釈を図の数値差からの推測と注記）。複数候補とステップをまたぐ探索の両方が効く。
- 限界: 主に 1 モデル（Llama-3.1-8B-Instruct）と数学的推論。MATH-500 は手法開発に使われた。SFT は 1 シード、評価セットによるチェックポイント選択あり (p.10)。SFT の比較は手法全体の比較でコーパスサイズ・構成・学習量が同時に変わる。

## 43. BENCH（共有対話型ボイスエージェントのマルチユーザー課題完了ベンチマーク）
- arXiv:2611.34920 / wiki/sources/bench-benchmarking-multi-user-task-completion-in-shared-interaction-voice-agents.md
- 分野: エージェント・評価（音声）
- 切り分け (5.2, p.7, Figure 4): ツールなしトラックで最強のオープンウェイト基準 MiniCPM-o 4.5 に 3 つの介入を累積適用（直列化 → +話者 ID メタデータ → +構造化意味表現）。各ゲインは前段の上に測る。
- 結果 (JTS %): Full-duplex ベースライン 19.39 → +Serialized 26.79（+7.40 pp）→ +Identity 29.59（+2.81）→ +Semantics 31.38（+1.79）。累計 +11.99 pp（図説明）。直列化で Attribution +16.72 pp、Threading +15.08 pp。Coordination は 90.24%（最終）だが、マルチユーザーセッションの 68.62% は未解決。
- 教訓: 重なる発話・barge-in の音響的な同時性が失敗の大きな部分を占める一方、完全支援（直列化・ID・意味表現）を与えても共有タスク状態の保持などのマルチパーティ計画が残るボトルネックになる。
- 限界: 累積支援の ablation は MiniCPM-o 4.5 の 1 モデルのみ。段 2・3 の Attribution は話者識別ではなく供給メタデータの遵守を測る (p.8, Figure 4)。累計 +11.99 と段別増分の和 12.00 は丸め差（ページの検算）。

## 44. LiveVAE（因果ウィンドウ注意によるストリーミング動画 VAE）
- arXiv:2611.34912 / wiki/sources/livevae-causal-window-attention-makes-efficient-streaming-video-vae.md
- 分野: 画像・動画・3D・音声生成／推論効率
- 切り分け (Sec. 4.3, p.10-12, 付録 Table 10-11): 空間窓（3×3／7×7／16×16）、時間窓（T=2/3/4）、フレーム別 2D 分解 vs Joint 3D（Table 5）、RoPE（H3 DiT 対 Wan2.2）、画像混合比 0/20/50%（Table 7）、同時微調整の有無（Table 8）、識別器（なし／2D PatchGAN／3D PatchGAN／Real-ESRGAN, Table 9）、QAT。MiniMax-H3 上、4 解像度、200 本の UltraVideo クリップ。
- 結果: 空間窓を 3×3 にしても遅延は減らず、PSNR はデコーダで最大 0.08 dB、エンコーダで 0.33–0.36 dB 低下 (p.10)。16×16 は学習解像度 480p/720p ではエンコーダで 7×7 を 0.12 dB 上回るが 1080p で 0.06 dB、2160p で 0.34 dB 下回る。時間窓を 2→3/4 に伸ばすと遅延 +11–13%/+21–23%、PSNR 変化は最大 0.22 dB。Joint 3D は 2D 分解より 720p で 27–28% 遅くメモリ 18–21% 増（同一重みで数学的に等価）。RoPE: H3 DiT RoPE 対 Wan2.2 RoPE で PSNR 0.11–0.23 dB 低い (Table 6)。画像混合比 (Table 7, 720p PSNR / LPIPS): 0% 34.82 / 0.054、20% 34.74 / 0.049、50% 34.73 / 0.049（20% 採用。PSNR のコスト 0.08 dB）。同時微調整（720p）: w/o Joint Finetuning PSNR 33.66 / LPIPS 0.062、w/ 34.74 / 0.049（PSNR +0.32〜+1.29 dB、LPIPS −11〜21%）(Table 8)。識別器（720p LPIPS）: None 0.057、2D PatchGAN 0.057、3D PatchGAN 0.063、Real-ESRGAN 0.049 (Table 9)。
- 教訓: ストリーミング用の窓は 7×7 が低解像度から高解像度までスケールし、同時微調整とスクラッチでない事前学習済み識別器が品質に効く。
- 限界: ページは Table 6 の本文 LPIPS 下限（0.002）と表の 2160p 差（0.001）が合わない旨を注記（表の値を採用）。Table 7 の画像混合比は表の差が小さく、20% 採用の理由は 720p の LPIPS 0.054→0.049（ページ表記）。シード数の記載は確認できず。

## 45. Agentic LongLive（長尺動画生成の非同期エージェント記憶）
- arXiv:2611.34907 / wiki/sources/agentic-longlive-asynchronous-agentic-memory-for-long-video-generation.md
- 分野: 画像・動画・3D・音声生成／エージェント
- 切り分け (Table 3, p.7; 付録 Table C2): メモリ設計（内蔵メモリ／画像メモリ／メモリ画像の削減／LLM シーンルーティング有無／全メンバーのカード追加／RL プランナー vs 35B プランナー）。LongLive-2.0、25 ストーリー、3 シード。
- 結果 (State / Ident. / Loc. / Rev.): built-in memory 38.2 / 44.1 / 68.8 / 15.0。Image memory 35B planner 47.0 / 62.7 / 96.4 / 41.1。Static identity image only 38.8 / 49.8 / 86.8 / 19.5。G only 40.1 / 46.1 / 84.2 / 18.4。G + newest M 45.6 / 57.9 / 96.0 / 41.0。Always keep the last M 47.5 / 65.1 / 65.9 / 12.6。Keyword gate 45.7 / 60.0 / 78.7 / 17.7。Cards only 59.1 / 86.5 / 64.8 / 19.9。Image memory + cards 63.4 / 85.3 / 96.0 / 45.1。RL planner 50.6 / 69.7 / 97.1 / 45.4。フルシステム（RL + 名前付きエンティティカード）64.5 / 89.0 / 98.0 / 55.4。
- 教訓: 画像メモリとテキストカードは相補的（カードは持続属性、画像は場所・再訪）。RL プランナー化で 35B 置換が可能だが、カードとの併用ではリードが有意でない（ページ注記）。
- 限界: 25 ストーリー・3 シード。ペア差のブートストラップ区間（ストーリークラスタ）の * は Table C2 に記載。

## 46. How Much Do Coding Agents Over-Edit（コーディングエージェントの過剰編集）
- arXiv:2611.34875
- ablation: なし（モデル構成要素の ablation ではない）。実測研究。参考: 事後除去 3 手法（最初の green で停止／自己監査／DRA 剪定）の比較 (p.7-8) では、自己監査は適合率 0.657・再現率 0.355（κ=0.389）、落とした hunk 1,238 件中 813 件が不要。付録の挙動プローブでは O_test が不要とした 3,559 件のうち 3,151（89%）が戻すと挙動を変える。ページの限界: H4・H5 の介入実験は未実施、デバッグ編集の in-loop 掃除の効果は未検証。

## 47. Probing Visual Idiosyncrasies in T2I Models
- arXiv:2611.34843
- 分野: 画像生成（分析）
- ablation: 実質なし（モデルの ablation ではなく、識別器側の分析）。参考: 手作り特徴カテゴリの単独学習と置換重要度 (p.4, Table 4; Single ID/OOD、Perm. ID/OOD): Full 99.84/98.55。Texture 99.76/99.07、置換後 89.51/88.46（最大の低下 約 10 pt）。Frequency 99.67/98.36、置換後 99.31/97.42。Residual and noise 99.33/97.60、置換後 96.60/93.46。劣化: ノイズ混合重み 0.8 で 97.99%、解像度 2×2 で 84.74% (Table 3)。パッチシャッフル 32×32 で 99.43%、8×8 で 92.49%。ランダムラベル対照では全分類器がチャンスに落ちる (p.3)。ヒントあり（n=61）の人間実験は +9.03 pt（95% CI [4.76, 13.25]、p<0.001）(p.14)。限界: 各ソースのラベルは重み・アーキテクチャ・学習データ・サンプラー・デコーダ等をまとめて反映し、因果を切り分けられない（製品レベルの結果, ページ記載）。

## 48. Knowledge-Base Gradient Descent
- arXiv:2611.34841
- ablation: なし（ページ明記: 構成要素を外す形式の ablation は行っておらず、比較は初期構造 vs 更新後構造、カード vs スキーマ、ソース passage ベースライン）。

## 49. TRAILMIX（報酬推定と再サンプリングによる拡散ステアリング）
- arXiv:2611.34839 / wiki/sources/diffusion-steering-via-adaptive-reward-estimation-and-resampling.md
- 分野: 画像・動画・3D・音声生成（推論時スケーリング）
- 切り分け (Table 4, p.8): 先読み長 L（1/4/8/16）と steering 強度（固定 β=1/5/20 vs 適応）。SD v1.4・4 particle、他は固定。GenEval / RareBench（0〜100、独立ベンチ評価）。
- 結果 (GenEval / RareBench / U-Net 呼び出し/judge 呼び出し): L=1 54.4/57.0 (816/12)、L=4 54.8/61.1 (864/12)、L=8（TRAILMIX）56.3/61.4 (928/12)、L=16 55.6/58.9 (1056/12)。固定 β=1 55.2/61.4、β=5 54.9/60.5、β=20 56.3/60.0、Adaptive 56.3/61.4（すべて 928/12）。
- 教訓: 先読み 8 ステップが最良で、16 ステップは計算を増やすだけで改善しない。適応強度はベンチごとに異なる固定強度の最良値（GenEval は β=20、RareBench は β=1）に調整なしで並ぶ。
- 限界: SD v1.4 の 4 particle のみ。太字位置は表記説明からの推定（ページ記載）。シード数・分散は確認できず。Best-of-4 の値が Table 1 の算術と 0.15 ずれる理由は本文から確認できなかった。

## 50. Linguistic Knowledge Benchmark（初期識字の基礎知識）
- arXiv:2611.34823
- ablation: なし（ページ明記: 構成要素を外す典型的な ablation はなく、パイプラインと採点の妥当性検証、ハードウェア tier の割り当てが分析にあたる）。

## 51. VulnSafe（脆弱性を考慮した関係的安全性の測定）
- arXiv:2611.34819
- ablation: なし。参考のみ: システムプロンプト 3 条件の統制比較 (6.3, p.9)。generic assistant 指示は条件付き失敗率 10.77%（warm は 15.71%）、システムメッセージなしは 13.31% だが Blank 応答が 708 件。ページは、プロンプトの選択が失敗と無応答の両方に影響し、低い率がエンドツーエンドの安全性向上を意味しないとする。

## 52. PersonaFactory（ペルソナバンクによる文体的ユーザープロンプト拡張）
- arXiv:2611.34785 / wiki/sources/personafactory-stylistic-user-prompt-augmentation-with-synthetic-persona-bank.md
- 分野: LLM 事前学習（データ生成）／後学習（SFT データ）／アライメント
- 切り分け (Table 7-8, 10-12, p.47-48; 付録 G): ペルソナ選択（同言語ランダム／保守的マッチング）×書き換えプロンプト（template+framing／template only）の 2×2（400 会話/アーム、Gemma-4-31B）。言語横断方式（1 パス／翻訳→再スタイル化、300 会話）。判定器の頑健性（4 判定器）。属性別アブレーション（単一属性ペルソナ 16 条件・8 ファミリー・4 生成モデル）。下流 SFT: アシスタント側を 3 通りで再生成（(A) アシスタント系システムプロンプトなし、(B) ユーザーペルソナ系プロンプト、(C) ユーザーペルソナ＋マッチしたモデルペルソナ＝公開版。本文の A0/A1/A2 との対応はページから確定できず）、Llama-3.1-8B（フル微調整、1 エポック、学習率 1e-5、バッチ 128）と Apertus-8B-2509。
- 結果 (意図 / 文体 / サニティ通過 %; Table 7): ランダム+template+framing 97.2 / 45.6 / 96.2、ランダム+template only 96.2 / 50.4 / 94.2、保守的+template+framing 99.2 / 68.6 / 95.0、保守的+template only 98.7 / 72.5 / 95.5。言語横断 (Table 8): Single pass 96.0 / 61.1（目標言語 84.6、サニティ 94.3）、Translate then restyle 99.0 / 58.2（88.6、95.7）。属性ファミリー間の文体採用の幅は 0.02 だが、4 書き換えモデル間では 0.35（約 0.61 の GLM から約 0.96 の Ministral、意図保存とトレードオフ）(Figure 25, p.66)。下流: A2 の IFEval 優位は A1 に対し 3 学習シードで保たれる（7.2、6.5、3.3 ポイント、5.7 [1.9, 9.6]）。A2 は A0 に対し IFEval strict で平均 +1.8 ポイント。A1 は元データに対し IFEval が下がる (p.73)。
- 教訓: 文体のある書き換えではペルソナ選択（位置・話題の整合）が支配的で、追加の枠付けは文体を 4〜5 ポイント下げる。ユーザー側だけの再スタイル化はアシスタント側も合わせて作り直したときだけ効く。
- 限界: 下流研究は 1 つのベースモデル（Apertus-v1.5-8B）の結果に限る (p.73)。書き換えは LLM 判定器によるスコア。厳格サブセットでの A2 再学習は全ベンチマークが変わらない（IFEval +0.3 [−2.2, 2.8]）。

## 53. TASK（活動ステアリングと知識編集によるテキスト以外のメモリ）
- arXiv:2611.34762 / wiki/sources/task-memory-beyond-text-only-memory-with-activation-steering-and-knowledge-editing-against-memory-hallucination.md
- 分野: エージェント・評価（メモリ）／アライメント的介入
- 切り分け (Table 3, 4, 5, 11, 13, 14): T（テキスト）、S（活性ステアリング）、E（閉形式パッチ）、アドレス検証、supersession、コントロール条件（norm 一致ランダム／誤層／別メモリ／ゲート無し大域ベクトル）、エディタ比較、S_cond vs S_ind。各 test は 1 回のみ、95% paired bootstrap (p.8)。
- 結果: CF composite（Table 3, p.9）: ゲート無し大域 evidence ベクトル 0.780（誤用 43.5%）、ランダム/誤層 0.816/0.816、T 単独 0.811、別メモリの S 0.875、共有方向のみ 0.909、メモリ固有残差のみ 0.866、完全 S 0.919。E only 0.893 だが T+E は 0.745（locality 50.4%・誤用 52.7%）、E に S_ind を足すと 0.867（誤用 16.3%）。アドレス検証で locality 64.9%→96.9% (Table 4)。MQuAKE で paired steering 62.2%（T の 69.0% より低い）(Table 5)。LongMemEval で全事実に paired S を適用すると −25 pp。supersession を外すと Llama-3.1-8B で S が衝突を増幅（−28.7 pp、stale 率 0.480〜0.500, Table 11）。エディタ比較: 主語キー閉形式 E 0.866 は EasyEdit の ROME 0.756・MEMIT 0.739・AlphaEdit 0.720 より高い。
- 教訓: 活性ステアリング S は、メモリ固有の誤情報を引かないようゲートとアドレス検証、旧版の退役（supersession）とセットで使うと効く。単独の S や誤アドレスの S は T 単独と同等以下。
- 限界: モデルが既に文脈に従う場合に利得が縮む（Qwen3-14B・CounterFact で +2.2 pp、Gemma-3-27B の zsRE では T+S が T より良くない −4.61 pp [−10.25, 0.01]）。CounterFact・zsRE・MQuAKE は合成の反事実更新で、判定器は公式スコアラーではない。ライブラリは 3,000 件まで。AppWorld は +2.2 pp で有意でない (p.12-13)。

## 54. SEPO（創造的生成のための system prompt アンサンブルの進化）
- arXiv:2611.34760 / wiki/sources/one-model-many-modes-evolving-system-prompt-ensembles-for-creative-generation.md
- 分野: エージェント・評価（プロンプト最適化）
- 切り分け (Figure 7, p.10): (a) クラスタリング選択 → グローバル JS Top-4、(b) 応答レベル JS → instruction の cosine 類似度、(c) 品質ゲートを外す（instruction レベル／response レベル）。4 シード平均。
- 結果 (SEPO 比): (a) 埋め込み多様性 −3.0%、埋め込み新規性 −2.4%、n-gram 多様性 −0.6%、新規性 −0.7%。(b) 埋め込み多様性 −12.9%、新規性 −22.4%、n-gram 多様性 −7.4%、新規性 −7.5%。(c) 品質 3.6359 → 3.333（instruction ゲートなし）／3.344（response ゲートなし）。
- 教訓: 応答分布の挙動（JS）で選ぶことが最も効き、instruction の埋め込み類似度で選ぶと創造性指標が大きく下がる。品質ゲートは品質維持に必要。
- 限界: Qwen3-1.7B で探した system prompt を Qwen3-30B-A3B / 32B に移植すると利得は非単調（ページ記載）。他の限界は未確認。

## 55. Reading Fine-Tuning Diffs Through Lenses（バックドア検出のモデル差分）
- arXiv:2611.34758 / wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection.md
- 分野: アライメント（安全監査）
- 切り分け (Table 7, 11, 12; Appendix B-D): 各バックドア生物（hate, whale, refusal(LoRA/full), judgement）に対する手法（ΔW 系、ADL 系、Diff Mining）、層あたりのリスト数 m（1〜32、本文は 16）、ΔW_r の変種（span／on the embeddings／input-side lens）、suppress 版、対照モデル（同プロンプトを常に通常回答で学習）。
- 結果: Table 11 は θ（検出に要する件数）。例: (1) hate の ΔWJ++ は m=16 で 2、m=32 で 3、ADL (logit lens) は 267。(3) LoRA refusal の ΔWJ++ は全 m で 1、ADL-J++ は 23,906（m=16, 32）。ページは「ΔWJ++ はすべてのバックドアで m=16 と m=32 の最良手法」と記す。ADL は層あたり 5 リストのため m≥8 で値が変わらない。
- 教訓: 重み差分系（特に ΔWJ++）は活性・出力系より安定してバックドアを見つける。ΔW 系の評価では対照モデルを用意しないと fine-tuning の痕跡をバックドアと誤認する（ページの示唆）。
- 限界: 表の太字（各 m の最良手法）は OCR で復元できず未転記。人工のバックドア生物（5 種）での評価であり、シード数は確認できず。ΔW_r の変種 (Table 7) の数値は未転記。

## 56. What Is a Theory Worth to an LLM Solver?
- arXiv:2611.34751 / wiki/sources/what-is-a-theory-worth-to-an-llm-solver-measuring-inducing-and-merging-theories-in-context.md
- 分野: エージェント・評価（文脈内の理論）
- 切り分け (p.4-9; 論文自身は通常の ablation 表なしと明記): 長さをそろえた対照（同長の無関係な理論、同長の訓練解答例）、記号・ストーリー置換、誘導プロトコル（コード実行ゲートの有無）、searched 誘導、統合方法、予算 12k/32k/64k。ソルバー Qwen3-14B（12k トークン上限）ほか。
- 結果: 同じ長さの無関係な理論は pass@1 −0.02、同長の訓練解答例も −0.02（理論は解答例を +0.48 上回る）(p.4)。記号・ストーリー置換で利得 +0.51（同じ元問題で +0.47）。予算 12k→32k→64k で理論の利得は +0.46→+0.26→+0.07 (p.4-5, p.9)。統合: 235B 統合 0.61、32B 統合 0.31、機械ルール 0.28、人手の和集合 0.84 (p.8-9)。searched 誘導: 単独の 32B 理論 −0.11 から、8 候補＋validation 選択で R=0.28（12k）、書き直し候補で 0.47（32k）、validation と test の Spearman 0.93 (p.7)。
- 教訓: 理論の価値は長さや例示では代替できず、ソルバーが既に知らない理論でのみ出る（family (b) の Burnside/Pólya では +0.022 で有意でない）。コード実行ゲートの追加が誘導成功の最大の変更。
- 限界: ファミリーが少なく合成的。ソルバーと誘導役は 1 つのモデルファミリー（Qwen 系）。各条件の誘導は 3 回で run ごとの変動が大きい。P5b の成功は想起の可能性が排除できない（probe 4 件中 2 件が Conway を名指し）。事前登録の無効化・差し替えが 3 件 (付録 B)。

## 57. BRIAR（分岐誘導推論木上のマルチンゲール信念平滑化）
- arXiv:2611.34746 / wiki/sources/briar-martingale-belief-smoothing-on-bifurcation-guided-reasoning-trees.md
- 分野: 後学習・RL（推論 RL の rollout 設計）
- 切り分け (Table 4, p.8): フロンティア選択（トークンエントロピー分岐／貪欲な最高価値／子平均価値）、信念平滑化（同分散 RTS）、吸収簡潔化（なし／pairwise ±1 suffix／グローバル長さペナルティ）。Qwen3-4B-Base。Avg. は 5 ベンチの平均、Avg. Len. はトークン数。
- 結果 (MATH-500 / AIME24 / AIME25 / Olympiad / GPQA-D / Avg. / Avg. Len.): BRIAR 88.2 / 30.8 / 26.4 / 52.8 / 42.3 / 48.1 / 2,410。Uniform chain rollout (DAPO) 84.6 / 25.1 / 21.3 / 48.1 / 39.2 / 43.7 / 3,380。Token-entropy 87.1 / 28.9 / 24.5 / 51.1 / 41.2 / 46.6 / 2,610。Greedy highest-value 86.3 / 27.6 / 23.4 / 50.2 / 40.5 / 45.6 / 2,480。Child-mean 86.8 / 28.7 / 24.3 / 50.9 / 41.0 / 46.3 / 2,440。Homoscedastic RTS 87.4 / 29.6 / 25.1 / 51.7 / 41.6 / 47.1 / 2,460。No absorption conciseness 88.0 / 30.3 / 26.6 / 52.5 / 42.1 / 47.9 / 3,140。Pairwise ±1 47.1 / 2,520。Global length penalty 85.9 / 26.8 / 22.7 / 49.6 / 40.4 / 45.1 / 2,180。3 シードの安定性 (Table 8, p.17): DAPO Avg. 43.7±0.29（平均±標準誤差）。14B で BRIAR は DAPO を +3.7（62.1% 対 58.4%）、TreeRL を +1.8（60.3%）上回り、応答長 26.8% 減 (p.16)。
- 教訓: 長さを削るだけ（グローバル長さペナルティ）は精度を 3.0 ポイント落とすが、吸収簡潔化は精度を保って長さを削る。分岐点選択と信念平滑化の各要素がそれぞれ 1.0〜2.5 ポイント寄与。
- 限界: 主設定 Qwen3-4B-Base（14B で追加確認）。「Pairwise ±1」の定義は論文に記載が確認できない（ページ記載）。Table 4 の誤差区間は表になく、安定性は Table 8 の 3 シードのみ。

## 58. How Well Do VL Scene Graphs Serve as Memory for Embodied QA?
- arXiv:2611.34745 / wiki/sources/how-well-do-vision-language-scene-graphs-serve-as-memory-for-embodied-question-answering.md
- 分野: VLM・マルチモーダル（エンボディド記憶）
- 切り分け (Table S17-S18, Table S11, 本文 p.3-4): scene graph の修復ステップ（語彙マップ／Fix 1+2＝解像度とプロンプト／Fix 3＝キャリブレーション／ドア分割）、テスト時の記憶改変（行のシャッフル／フレーム時刻の除去／別エピソードの記憶）。Qwen2.5-VL-7B 系（LoRA）、2 シード、テスト 800 問。
- 結果: ペア増分 (Table S17): + vocabulary map +1.75 [+0.25, +3.25]、Fixes 1+2 +7.25 [+3.00, +11.50]、+ Fix 3 キャリブレーション −1.00 [−3.12, +1.12]、Ours conservative +2.50 [+1.00, +4.00]、全体 +10.12。キャリブレーションは物体 F1 48.8→56.3 だが answerability 36.2→35.2（Order 質問 46.6→32.9）。ドア分割は Rooms-visited 32.8→59.5 だが Existence 40.7→24.8。記憶改変 (Table S18): lines shuffled −2.56 [−4.56, −0.69]、frame times removed −4.94 [−7.44, −2.44]、other episode's memory −8.12 [−11.12, −5.12]（記憶なしの QA 比 −1.50 [−4.00, +1.00]）。
- 教訓: 物体 F1 などの部分指標を上げても、下流の answerability が下がることがある（精度と有用性の衝突）。有用なエピソード内容を測る対照として「別エピソードの記憶」が使える。
- 限界: 2 シード。Table S3 では Persistence・Counting・Global count で Prior（記憶なし最頻値）が ours を大きく上回り、Room ID は ours がベースラインより低い（32.5 対 37.5）。実映像では Qwen3-VL-8B を回答モデルにすると graph 記憶が逆効果（−3.32）。正解と無関係な記憶が同スコア（正しい記憶 44.0、別シーン 43.8、フレームのみ 47.3）(S8)。開発中にテストを見た影響を探索的と扱う旨が記載。

## 59. WorldInteract（複数素材相互作用の制御可能ストリーミング動画生成）
- arXiv:2611.34730 / wiki/sources/worldinteract-controllable-streaming-video-generation-for-multi-material-interactions.md
- 分野: 画像・動画・3D・音声生成（世界モデル）／後学習（RL）
- 切り分け (Table 3, p.8): 学習ステージ（Stage 2・3 を両方省く／Stage 3＝Material-Aware RL のみ省く）、物理コントローラの有無。P-IQ（Verified プロトコル）、PC、押し制御の成功率と方向誤差。
- 結果 (P-IQ / PC / Success % / Dir. error °): w/o Stages 2&3 52.4 / 3.8 / 82 / 8.0、w/o Stage 3 61.0 / 4.2 / 86 / 5.4、w/o physics controller 59.0 / 4.0 / 90 / 5.3、フル 63.0 / 4.3 / 90 / 5.2（差分 −10.6、−2.0、−4.0 はページ再計算）。
- 教訓: 因果状態伝播（Stage 2・3）が最も効き、Material-Aware RL は教師あり学習の上にさらに +2.0 P-IQ、物理コントローラは押し成功率を変えないが P-IQ を 4.0 ポイント上げる。
- 限界: Stage 2 単独の寄与は分離されていない（Stages 2&3 の同時除去のみ）。Stage 3 の効果は +2.0 と小さい。シード数・分散の記載は確認できず。

## 60. Bigger Model or Bigger Table?（Chorus n-gram モジュールがバックボーンを置換する量）
- arXiv:2611.34725 / wiki/sources/bigger-model-or-bigger-table-how-much-backbone-a-chorus-n-gram-module-replaces.md
- 分野: LLM 事前学習／アーキテクチャ
- 切り分け (Table 3, 7, 付録 C): モデルサイズ（16M〜349M、550M で予測検証）、equal-size テーブル vs 追加パラメータ（追加比 21.7 など）、学習率の探索（共通学習率 vs 最良学習率、Muon 0.12）、テーブル学習率（0.0005〜0.0135 など）。held-out loss（56.4M トークン）。
- 結果: 最良学習率での equal-size テーブルの倍率（直線読み）16M ×1.34、47M ×1.29、107M ×1.20、204M ×1.18、349M ×1.16。追加 1 パラメータが置換するバックボーンは 0.31 / 0.27 / 0.19 / 0.17 / 0.14 (Table 3, p.7)。47M の利得はベース学習率で 0.077 nats、最良学習率で 0.049 nats（約 3 分の 1 減）(p.15, Table 7)。ベース学習率の倍率は 16M ×1.53、47M ×1.47、107M ×1.43、204M ×1.34、349M ×1.26†（最良学習率は 1.34・1.29・1.20・1.18・1.16）。47M で equal-size の置換 0.27、追加比 21.7 では 0.03。550M の plain は予測 2.8982 nats（直線 2.8941）、実測 2.8976 (p.7)。テーブル学習率を下げても倍率は小幅（16M: ×1.34→×1.36〜1.37、47M: ×1.29→×1.32〜1.33）(付録 C)。
- 教訓: 共通の学習率で比べるとモジュール付きモデルの利得が膨らむ（学習率探索で約 3 分の 1 縮む）。テーブル拡大の効果は逓減し、サイズが大きいほど倍率が下がる。
- 限界: サイズごとにシード数が異なり（16M は 3、47M は 2〜1、それ以上は 1）、window resampling の幅は held-out 窓の再標本化のみ。学習率・テーブル学習率の探索はサイズにより限られる。

## 61. MACO-RL（混合タスク強化学習によるエージェント能力のスケーリング）
- arXiv:2611.34703 / wiki/sources/maco-rl-scaling-agent-capabilities-with-mixed-task-reinforcement-learning.md
- 分野: 後学習・RL／エージェント
- 切り分け (4.3, Figure 1/5/6/7/8, Table 15): 混合タスク共同学習 vs ドメイン専門家（同じ総方策更新予算）、Claw のみ vs 3 タスク混合、交互更新 vs gradient mixing（1 更新 = 32 インスタンス × 8 rollout = 256 軌跡）、TBS vs Vanilla（一様）サンプリング。
- 結果: Claw-Eval Pass@1 のピーク 混合 80.3% 対 Claw のみ 76.5%（差 3.8 pt、開始点 68.9%）(p.7-8, Figure 5)。交互更新は Claw 報酬が step 25 で 0 になり step 28 で終了、gradient mixing は Claw 報酬を安定に保つ (p.8-9, Figure 7)。TBS 対 Vanilla の FeatureBench Tests Passed (%): step 5 39.89 / 32.62（+7.27）、10 39.01 / 35.43、15 41.85 / 36.77、20 39.57 / 37.88、25 42.87 / 39.78（+3.09、タスク対応 95% CI [−2.21, 8.51] で 0 を含む, p.9）。適格 3,096 インスタンスのうち 8 回のスクリーニングで成功ゼロが 2,559（82.66%）。
- 教訓: 異種タスクを同一バッチで混ぜる（gradient mixing）と、交互更新で起きる崩壊を避けられ、共同学習はデータ効率も上がる。困難インスタンスを偏重するサンプリングは、報酬ゼロのグループによる勾配消失を避けるが、利得の確度は低い。
- 限界: 単一ランの比較でシード間の分散は示されていない（論文に複数シードの記述が見当たらない旨ページ記載）。TBS の優位は区間が 0 を含む。安定性の差の説明（V_{n−1} の軌跡に頼る）は著者の仮説。

## 62. A Failure-Driven Data Flywheel（VLA の後学習）
- arXiv:2611.34698 / wiki/sources/a-failure-driven-data-flywheel-for-post-training-vision-language-action-models.md
- 分野: 後学習・RL／VLM・マルチモーダル（自動運転 VLA）／アライメント的後処理
- 切り分け (Table C-1〜C-4, Table 4, p.7-8, p.19): 失敗フィードバック駆動配分（提案）vs 凍結 failure map（FF）vs 一様配分（UQ）vs ランダム（Rand）× 多ラウンド（MR）vs 単一段階（SS）、対照シナリオサンプルの除去、元タスクデータのリプレイ比率 ρ（0/50/67/80%）、モデル受理規則（条件付き vs 無条件）。ReCogDrive、20k〜100k ステップ予算、封印テストの critical-phase 衝突回避率（CFR）。
- 結果: CFR（100k）Rand, SS 0.676、Rand, MR 0.691、UQ, MR 0.691、UQ, SS 0.695、FF, MR 0.723、Ours 0.751。FF は 80k で 0.723、100k では改善せず、完全版との差 2.8 ポイント（衝突率 0.277 対 0.249、相対 10.1% 減）(p.7)。対照サンプル除去: CFR 0.751→0.944 だが UBR 0.003→0.050、CSP 0.669→0.224、BR 0.165→0.035 (Table 4)。リプレイ (Table C-3): Base 0.390、ρ=0% 0.796（L_val +41.3%）、50% 0.767（+4.3%）、67% 0.744（+4.6%）、80% 0.751（+5.4%）。受理規則 (Table C-4): 無条件受理 CFR 0.701、提案 0.751。
- 教訓: 失敗に導かれたデータ配分は凍結 map でも効き、更新し続けるとさらに上乗せがある。対照シナリオを外すと主指標は見かけ上高くなるが無差別なブレーキに縮退する。元タスクのリプレイがないと元タスクの性能が大きく劣化する。
- 限界: 第 1 ラウンドを共有する 4 つの多ラウンド版は 40k までは同一。各予算の最良値の強調は OCR で取得できず未確認。主な比較は ReCogDrive 1 モデルで、MR と SS の差は失敗フィードバックなしでは小さい。シード数の記載は確認できず（ブートストラップはテストシーン再標本化による区間のみ）。

## 63. PoVi（知識グラウンディングと比喩理解を伴う詩→動画生成）
- arXiv:2611.34690 / wiki/sources/povi-agentic-poetry-to-video-generation-with-knowledge-grounding-and-figurative-understanding.md
- 分野: 画像・動画・3D・音声生成／エージェント
- 切り分け (Table 3, p.9): 参照画像（キャラクター肖像）の除去（w/o ref. img.）。Gemini planner・人手評価・4 生成器（MiniMax-H3 / Wan2.2-VACE / Veo-3.1 / Seedance-2.0）。
- 結果 (ours − w/o ref. img.; R1 / R2 / R3 / R4 / R5): MiniMax-H3 −0.118 / −0.134 / −0.078 / −0.950 / −0.042、Wan2.2-VACE −0.180 / −0.051 / −0.088 / −0.900 / −0.014、Veo-3.1 −0.220 / −0.016 / −0.064 / −0.984 / −0.014、Seedance-2.0 −0.097 / −0.004 / −0.174 / −0.978 / −0.023（ページ再計算）。R4 は 4 生成器すべてで 0.000（例: Wan2.2-VACE 0.900→0.000）。R1 は 0.832→0.652 (Wan2.2-VACE)。
- 教訓: 参照肖像の条件付けはキャラクター一貫性 R4 を決める要素で、他の指標への影響は小さい。
- 限界: ページ明記: モジュール単位の ablation（グラフ生成・Directed repair・各役割ステージ・Audio-clocked assembly の除去）は本論文に掲載されておらず、唯一の ablation は参照画像除去のみ。MiniMax-H3・Veo-3.1・Seedance-2.0 には動画の w/o ref. img. 行が無い。

## 64. ClueRL（Find the Clue, Not the Scene: エンティティ認識の推論）
- arXiv:2611.34681 / wiki/sources/find-the-clue-not-the-scene-rethinking-reasoning-for-entity-recognition-in-vision-language-models.md
- 分野: VLM・マルチモーダル／後学習・RL
- 切り分け (Table 5, Figure 8, p.12-13): clue advantage の構成要素 (a) scalar clue reward（別正規化・局所化・スパン拡大をすべて除く）、(b) without localization（手がかりを述べたロールアウトの全トークンに広げる）、(c) without span scaling。λ ∈ {0, 0.4, 0.7, 1}。Qwen3.5-4B（λ=0.7）と Qwen3.5-9B。
- 結果 (Clue mention % / Val. acc. %): GRPO 56.6 / 44.4、(a) 55.8 / 42.4、(b) 57.7 / 43.1、(c) 57.7 / 44.4、ClueRL 67.1 / 47.9。λ の ablation (Val. acc. 4B / 9B): 0（GRPO）44.4 / 45.5、0.4 46.2 / 47.9、0.7 47.9 / 47.2、1 42.4 / 44.4 (Figure 8)。
- 教訓: 補助報酬は別正規化・手がかりスパンへの局所化・スパン拡大の三つが揃わないと効かず、どれを欠いても GRPO 並みに戻る。λ は 0.4〜0.7 が最良で、1 では GRPO を下回る。
- 限界: ページ記載の限りでは単一設定（Qwen3.5-4B, λ=0.7）。シード数・誤差は確認できず。Figure 8 は棒ラベルの読み取り。

## 65. Neural Rendering Compiler（NeurCo、生成動画モデルをプログラム可能なレンダラーに）
- arXiv:2611.34680
- 分野: 画像・動画・3D・音声生成
- 切り分け (Table 1-5, p.7-9): T（テキストプロンプト書き換え）／O（プロキシ動画オペレータ）／T+O の 3 構成と TIDE との組み合わせ。論文は独立した ablation 節を置かず、これが実質的な ablation（ページ記載）。
- 結果: native 入力の要求充足率の増分は H3 で T +1.2・T+O +2.8、Wan で T +1.1・T+O +5.5 (p.7, Table 1)。TIDE+NeurCo(T) は Wan で要求 50.6→46.3、All 12.7→9.0 に悪化、TIDE+NeurCo(O) は 3 バックエンドすべてで TIDE を上回る (p.8)。VBench-2.0 Mean17: TIDE 0.6660、+T 0.6113、+O 0.6810 (p.9, Table 4)。I2V で Seedance 2.5 は T+O で要求 71.7→66.9、All 33.3→25.0 と悪化 (p.9, Table 2)。プロキシ呼び出しタスクのうち T+O が Native と T の両方を上回るのは H3 で 51 中 17、Wan で 113 中 45 (App. E.1)。プロキシ対象要求の充足率は H3 41.2%→70.6%（17 要求）、Wan 37.7%→69.8%（53 要求）。
- 教訓: 利得の大半はプロキシ動画オペレータ（O）由来で、能力が低いバックエンド（Wan）で大きい。プロンプト書き換え（T）は強化済みプロンプトに重ねると逆効果になり得る。
- 限界: 要求の充足率は VLM 採点。Sci-VBench の VT は H3 で 4.056→4.056、Wan で 4.132→4.080 と同等か微減。バックエンド・入力モードにより効果の符号が変わる。シード数は確認できず。

## 66. Learning to Be Truncated（SVD 圧縮に備える LLM チェックポイント）
- arXiv:2611.34667 / wiki/sources/learning-to-be-truncated-preparing-llm-checkpoints-for-svd-compression.md
- 分野: 量子化・圧縮
- 切り分け (Table 3, 7-10, 付録 B): 残差復元（Q0B* のみ vs Q0B*+R0）、非標的パラメータ Φ の凍結、目的関数（KL／CE／KL+CE）、準備アンカー ρ（0.4/0.6/0.8）、切り捨て Schatten 正則化の対照。LLaMA-7B（SVD-LLM）と Qwen3-8B。圧縮率 r=0.8/0.6/0.4。
- 結果: 残差復元（Table 3）平均精度 0.44/0.44/0.37 → 0.50/0.46/0.38（r=0.8/0.6/0.4）。224 標的行列で実測利得は全行列で正、厳密な十分条件が保証するのは r=0.8/0.6/0.4 で 224/165/179 (Table 7)。Φ 凍結 (Table 8): r=0.4 で C4 PPL Original 218.52、LLift(frozen) 33.65、LLift(trainable) 32.24。凍結は WT2 PPL を 12〜13%、C4 を約 4〜5% 増やすが、平均精度の変化は最大 0.0022。CE のみは r=0.4 で C4 PPL 32.2→90.6、精度 0.37（KL は 0.38）。ρ (Table 9, LLaMA-7B Avg.): ρ=0.4 0.50/0.47/0.39、0.6 0.50/0.46/0.38、0.8 0.50/0.45/0.35（r=0.8/0.6/0.4）、r=0.4 の C4 PPL は 30.78 / 32.24 / 52.31。Qwen3-8B の r=0.4 C4 PPL は ρ=0.4 120.76 / ρ=0.6 173.05。
- 教訓: 圧縮率が高いほど準備の効果が大きく、分布を合わせる KL 蒸留が CE のみより安定する。非標的パラメータを凍結しても精度は保たれる。アンカー ρ は圧縮率に合わせるほど良い（低圧縮では差が小さい）。
- 限界: Prehab の再実装は再現診断で、検証済み実装に対する優位は主張しない (p.23)。シード数の記載は確認できず。ρ の最適値はモデルと予算で異なる。

## 67. Do We Still Need RL When We Can Read the World Model?（PS-RWM）
- arXiv:2611.34656 / wiki/sources/do-we-still-need-reinforcement-learning-when-we-can-read-the-world-model.md
- 分野: エージェント・評価（RL 代替）
- 切り分け (Table 7, 24, 付録 D.4-D.5): ソースコード（読める世界モデル RWM）へのアクセスの有無（With / Without）を、同一モデル・同一プロンプト・同一フィードバックで変える。3 回の平均±標本標準偏差。
- 結果 (平均スコア Without / With; Model-Free RL): SMAC 91.50 / 96.17（Model-Free 42.71）、MPE −36.66 / −36.53（−69.67）、MiniGrid 100.00 / 100.00（28.50）、Box2D 195.01 / 212.35（122.42）(p.15, Table 7)。FourRooms の平均行動数 With 28.40 対 Without 34.39、成功率はともに 100% (Table 24)。筆者の数え上げでは With 優位 8 シナリオ、Without 優位 3、同点 5。
- 教訓: ソースアクセスは成功率が飽和している課題では効率（行動数）に出る。MPE・MiniGrid・Box2D の With 条件は多くのトークン・コストを要する（MPE 26.17 対 9.88 ドル）。
- 限界: Spread(3 agents) と LunarLander 2 種では Without が僅かに高い。3 回の平均でシナリオごとの差は小さい。スパース報酬では PS-RWM は SMAC・MiniGrid でほぼ変わらない（8m_vs_9m のみ 85.33→55.67）。

## 68. REE（AI エージェントのための科学研究入試）
- arXiv:2611.34646
- ablation: なし（ページ明記: 手法要素を外して効果を見る意味での ablation は無いベンチマーク論文。3 つのケーススタディ分析を示す）。参考: 当てはめに使ったデータでの検証は情報が乏しい（F1 0.996 対 held-out 0.288, 5.3.4）。

---

# 横断のまとめ

## A. 共通する傾向

1. **基準が強いと、追加の仕掛けは効かないか逆効果になる。** 均等マージ起点では予算均衡メカニズムを外すと精度が上がる（#3, Table 5: 69.0 対 68.5 付近、update 50 で 68.5→69.0）。text-to-SQL の厳密化した報酬はドメイン内で改善なし（#28, verified の差 −3.2 [−4.7, −1.8]、seed 別 C−B は −3.7、+1.2、−7.2）。継続評価を proposal 側に移すと僅かに良いがコスト 4.0 倍（#31, 26.2 対 25.7）。
2. **比較条件（学習率・オプティマイザ・予算一致の対照）で結論が縮む。** 共通学習率だと 47M の n-gram モジュールの利得が 0.077 nats、最良学習率で 0.049 nats（#60）。looped MoE の利得は AdamW 6.3 / Muon 3.2 mBPB だが、予算一致の非再訪対照を置くと再訪分は +0.7 / +0.6 mBPB でノイズ内（#4）。SFT の忘却は学習率・バッチサイズの選び方で大きく変わる（#8）。
3. **「内容・根拠に基づく選択」はランダム・一様・単調な規則に勝つ。** 教師の hindsight 配分 57.3 対 uniform 53.7・random subset 53.7（#11）。失敗駆動の配分 0.751 対 凍結 map 0.723・一様 0.691〜0.695（#62）。応答分布（JS）で選ぶ方が instruction の cosine で選ぶより埋め込み新規性 −22.4% を避ける（#54）。matched な負例が誤警報を減らす（#26: Void 48→25〜26%）。
4. **主指標だけを見ると縮退解を見逃す。** 対照サンプルを外すと CFR は 0.751→0.944 に上がるが UBR 0.003→0.050、CSP 0.669→0.224（#62）。キャリブレーションで物体 F1 48.8→56.3 だが answerability 36.2→35.2（#58）。KL を外すと報酬の読みに合う画像は増えるが構図が崩壊（#10）。
5. **補助情報・生成物は、計画や下流が弱いと逆効果になる。** 生成補助画像は VSTAR で hint only に −10.47 pt（#41）。強化済みプロンプトに T を重ねると Wan で悪化（#65: 50.6→46.3）。LLM 翻訳テストは人手翻訳より高得点で、多言語ギャップを過小評価（#29: hi +7.4 [+3.5, +11.8]）。
6. **フィードバック・履歴は「位置と内容」まで含めて渡す方が効く。** 最初の不一致位置まで返す full-state は output-only に +25.0〜+46.9 pt（#32）。履歴を全文保持（直近のみ）せず digest 化する folding は 10% 以降の new-best rate が最高 12.0%（#27）。ゲートとアドレス検証つきの活性ステアリングで locality 64.9→96.9%（#53）。
7. **複数要素は相補的と報告されるが、要素単独の寄与はしばしば小さい。** TCI と CCI を両方外すと Overall 0.683（片方ずつ 0.703・0.716）（#20）。画像メモリとカードの併用（#45）。ClueRL は 3 要素が揃わないと GRPO 並み（#64）。DocSEAM は gate・マスク・補助損失・Stage A が積み上がる（#14）。
8. **生成系は、意味表現の共有・教師が決定的で、再構成品質は代理にならない。** 再構成 PSNR が近い（32.2 対 31.1 dB）のに GenEval 0.41 対 0.18（#9）。浅いターゲット層を深くすると FID 4.36→2.69 だが PSNR 30.19→25.48 dB（#34）。

## B. 互いに食い違う、または条件で逆転する結果

- **ループ・再帰の利得（#4 と #2・#5）**: #4 は予算一致の非再訪対照でループの利得がほぼ消える（+0.7 / +0.6 mBPB、ノイズ内）とするのに対し、#5 は深さ一致の非再帰ベースラインより再帰が検証 loss 0.046 良く、cross-stage residual を外すと +0.0307 悪化、#2 は 1 ループ→2 ループで CE 3.318→3.299。比較の置き方が違う（#4 は MoE の experts↔depth 交換を許す予算一致、#2 は 2 ループで論理 FLOPs が 2 倍、#5 は MLA-MoE の Prelude-Core-Coda で約 100B トークン）ため、矛盾とは断定できない。dense への一般化は #4 のページでは推測と明記されている。
- **選択規則（#31 と #11）**: #31 はエントロピーによる splice point 選択がランダムより悪い（Resolve 23.9 対 24.4）。#11 は位置減衰 κ=0.9 が uniform を 0.2 pt しか上回らない。どちらも「単純な指標・位置の規則は弱い」の方向で、矛盾はないが、規則の種類が違うので同列には比べられない。
- **KL・on-policy の効果（#33 と #3）**: #33 は逆 KL で生徒軌跡が教師軌跡より悪い（77.85 対 82.68）、順 KL では差なし。#3 は on-policy 応答・reverse KL・分布レベル教師信号を残すレシピで、reverse KL（69.8）は FKL（69.4）をやや上回る。条件が異なる（#33 は 4B 生徒・ZESHEL、#3 は VLM マルチ教師・均等マージ起点）。
- **履歴・メモリの全文保持（#27 と #45）**: #27 は圧縮だけでは不十分で digest + 全文取り出し（folding）が最良。#45 は画像メモリ＋カードが最良で、RL プランナーはカードとの併用でリードが有意でない（ページ注記）。対象（研究エージェントと動画生成）が異なる。
- **ステップ・モジュールの寄与の符号（#20, #62）**: #20 は w/o CCI の Story が完全版より高い（0.793 対 0.781）。#62 は凍結 map の FF が 80k で 0.723、完全版の 0.751 に 100k で差が開く。「完全版がすべての指標で最良」とは限らない。
- **LoRA と attention 微調整（#39）**: 品質（FID 41.26 対 44.12）は attention 微調整が良いが、DAVIS の並進誤差・CamMC は LoRA が僅かに良い（0.026 対 0.028）。

## C. 信頼度についての共通の限界（ページに記載のあるもの）

- 単一シード・少数シード: #2（シード 11 の 1 回）、#42（SFT は 1 シード）、#61（単一ラン）、#14（単一の学習ラン）、#58（2 シード）、#60（サイズごとに 1〜3 シード）。シード間 SD が明示されるのは #4（AdamW 1.31、Muon 0.62 mBPB）、#57（3 シードの標準誤差）、#26（ECT 4 シード）、#45（3 シード）、#52（3 学習シード）。
- 小規模・短時間の設定: #9（50K ステップ）、#34（5 エポック）、#40（1.3B・200 更新）、#25（OfficeQA Pro v2 は 90 問）。
- 単一モデル・単一ベンチ: #43（累積支援は MiniCPM-o 4.5 のみ）、#35（Qwen3-VL-8B）、#42（Llama-3.1-8B-Instruct）、#52（Apertus-v1.5-8B）。
- 本ノートの限界: ページの「Ablation・分析」節と、キーワードで拾った本文を読んだ。数値表は主要なものを転記したが、全ページの全文は読んでいない。ページが「確認できなかった」とする事項（シード数など）は本ノートでも「確認できず」とした。
