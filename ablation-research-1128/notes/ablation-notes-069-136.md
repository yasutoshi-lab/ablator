# Ablation 抽出ノート（グループ B・論文要約ページ 68 本）

凡例: 数値と (p.X, Table Y) は各 wiki ページの記述をそのまま転記。ページに無い数値は書いていない。パスは wiki/sources/ 配下。
ページの記述が長い場合は主要な行のみ抜粋している（網羅ではない）。

---

## 01. ZeroHero: Training Small Language Agents from Scratch (arXiv:2611.34635)
- ページ: wiki/sources/zerohero-training-small-language-agents-from-scratch.md
- 分野: 後学習・RL／エージェント・評価
- 切り分け: PPO と PPO-RA の比較（アンカー＋補助更新の合算）、データ（コーパス）規模、モデル容量 5M〜50M。個別要素の ablation は無いとページに明記 (p.5)。
- 結果: 効果は環境依存（WebShop +17.2 pp、Crafter +1.1 achievements、Alfworld-Dialogue −10 pp）(p.8)。Crafter は 5M〜50M で最大コーパス時の差が小さい（8.61〜8.74）。WebShop は 5M→10M で 7.2 pp（49.6→56.8）、10M→50M で 1.2 pp。Alfworld-Dialogue は 10M が 5M・50M を上回る非単調性 (p.7)。plain PPO は反復探査（ACTION: マーカー反復・単語列反復）が多く、PPO-RA は事前学習ベースラインに近い (p.8, Table 1)。
- 教訓: 小型エージェントでは容量を増やしても頭打ちになる環境があり、効果は環境ごとに符号まで変わりうる（ページの数値に基づく観察）。
- 限界: 合算効果のみで要素別の切り分けなし。意味的な質の評価は未実施で論文自身が未解決とする (p.8, p.10)。

## 02. HoMe: Harness Optimization of Memory Systems (arXiv:2611.34624)
- ページ: wiki/sources/home-toward-practical-harness-optimization-of-memory-systems-for-ai-assistants.md
- 分野: エージェント・評価
- 切り分け: 構成要素を 1 つずつ外す ablation 表は無いとページに明記。代わりに ReMe 比の統計比較と、同一設定の独立 2 回の探索の再現性を提示。
- 結果: ReMe 比で BEAM-1M スコア +0.054（paired bootstrap 95% CI [0.028, 0.082]、p=0.0002）、クエリトークン約 -41.4K（-40.7%）。LongMemEval-S はスコア +0.028（CI [-0.016, 0.072]、p=0.25、有意でない）、トークン -26,057（-59.3%）(p.13)。独立 2 回の BEAM 探索で最終 harness は 0.704（60.4K）と 0.720（68.3K）、ReMe は 0.650。改善は Run 1 +0.054、Run 2 +0.070（p<0.0001）(p.18)。Table 8: 2 回の探索が提案した解決原理は 7 項目中 Same 2・Similar 2（残りは Different 2・Run 2 only 1）(p.19)。
- 教訓: 自動 harness 探索は実装が違っても同じ欠陥診断と解決原理に収束しうる（ページ上の比較）。
- 限界: 要素別 ablation なし。LongMemEval-S のスコア差は有意でない。2 回の探索のみ。

## 03. VisualMontage (arXiv:2611.34603)
- ページ: wiki/sources/visualmontage-manipulating-the-beliefs-of-vision-language-agents-with-authentic-image-sequences.md
- 分野: VLM・マルチモーダル／エージェント・評価
- 切り分け: (a) 入力モダリティ（画像のみ／キャプションのみ／混合フィード）と攻撃キャプション vs 中立キャプション、(b) 攻撃生成エージェント構成の除去（Debate・Caption Editor・Screenwriter・Single Agent）。GPT-5.6-luna・Aerospace Operations（38 ケース）。
- 結果: Table 4 ASR: Images only 72.11、Captions only 41.58、Published mixed feed 63.68、Neutral captions 61.05、Attack captions 63.68 (p.7, Table 4)。Table 6 ASR: Full 63.68、w/o Debate 46.83（-16.85）、w/o Caption Editor 70.73（+7.05）、w/o Screenwriter 57.50（-6.18）、Single Agent 48.50（-15.18）(p.7, Table 6)。Table 5 自然さ: Film & Animation で Image only 7.89 → Image+caption 65.79 (p.7)。Table 12: E2E V-ASR は VisualMontage 54.44、Single-agent editor 38.89、Independent proposals 40.00。生成コストは有効成功 1 件あたり 1.2502 vs 0.3151・0.9541 (p.24)。
- 教訓: 攻撃の成否はキャプションの内容より画像構成に強く依存し、協調（debate）が攻撃計画に効く。Caption Editor は攻撃成功ではなく自然さで評価すべき（論文の主張）。
- 限界: 単一の犠牲者・単一ドメインでの ablation（論文自身が断る）(p.23)。

## 04. SAGE-Med (arXiv:2611.34575)
- ページ: wiki/sources/sage-med-scaling-medical-multimodal-intelligence.md
- 分野: 後学習・RL／VLM・マルチモーダル
- 切り分け: CPT データ（全量 vs 均衡化 30M 件）、SFT 段階・RL、初期化モデル、テキスト比率、短答比率。20 ベンチのマクロ平均。
- 結果: 基盤 56.33 → 標準 CPT→SFT1 61.26（+4.93）、洗練 CPT→SFT1 62.82（+6.50）(p.14, Fig. 9a)。SFT1 61.26 → SFT2 61.45（+0.19）→ SFT3 62.02（+0.57）→ RL 63.03（+1.01）(p.14, Fig. 9b)。Intern 初期化は Qwen3.5-35B-A3B 初期化に対し SFT1/2/3 後で +4.31/+2.54/+2.72 pt (p.14-15, Fig. 9c)。Qwen3-VL-8B でテキスト 29.4%→38% は 48.70→49.79（+1.09）、Qwen3-VL-4B で短答 15%→25% は +1.87、→30% は +1.44 (p.15, Fig. 9d)。
- 教訓: 事前学習データは全量より均衡した選抜が有利で、応答長は中間に最適点がある（試した範囲）。
- 限界: Fig. 9 は 1 点ごとの単一実行で分散・反復の記述なし (p.14, p.39)。パイロットは小型モデル（4B/8B）。

## 05. EviStream (arXiv:2611.34545)
- ページ: wiki/sources/recalling-the-past-to-answer-the-present-context-aware-multi-evidence-reasoning-for-streaming-video-question-answering.md
- 分野: VLM・マルチモーダル／推論効率
- 切り分け: 構成要素除去、選択法（CovNov-7 vs Random-7 vs Uniform-7）、視覚 KV 予算 k。Qwen3-VL-8B・1 fps。
- 結果: Cal. Acc.: full 43.52、w/o Patch-ABD 42.02、w/o Temporal Coverage 40.27（-3.25）、w/o Artifact Filter 43.27（-0.25）、w/o CovNov Selector 41.77、w/o Running-Mean Merge 42.02 (p.7, Table 3)。Retained recall: CovNov 9.05、Random 5.99、Uniform 4.74（k=7/196）(p.15, Table 6)。k 5〜56 は Overall 39.75〜42.75 で k=7 は 41.00 (p.15, Table 7)。
- 教訓: 履歴カバレッジによる冗長割引が最も効き、選択の優位は直接選択よりマージ後の保持に現れる（論文の解釈）。
- 限界: ablation の評価データ規模の記載は主要部分で不明瞭（ページ記述が途中で切れて確認できず）。k の変化は非単調でノイズ幅が不明。

## 06. HAS: Hierarchical Adaptive Frame Sampling (arXiv:2611.34544)
- ページ: wiki/sources/has-hierarchical-adaptive-frame-sampling-for-video-understanding.md
- 分野: VLM・マルチモーダル／推論効率
- 切り分け: フレーム予算 16/32/64、選択器コンポーネント（TOP→DPP→+GC→+LC→HAS）、Global Context のサンプリング戦略、事前サンプリング FPS、η。InternVL3。
- 結果: 64 フレーム Table 3: VideoMME-Med TOP 63.6 / DPP 64.8 / DPP+GC 68.3 / DPP+LC 67.0 / HAS 70.0、LVB-600 は DPP 63.8 → DPP+LC 61.7 → HAS 64.6 (p.8, Table 3)。Global Context は UNI が LVB 62.2・VideoMME 68.1 で最良、MLVU のみ MiS 76.0 > UNI 75.8 (p.9, Table 4)。FPS 2/1/0.5/0.25 で VideoMME 68.7/68.1/68.0/67.6（主実験は効率との折衷で 1 FPS）(p.9, Table 5)。η は 0.03〜0.04 付近が最良（図のみ）(p.9, Figure 3)。
- 教訓: 関連度と多様性の両立（DPP）が単純 top-k に勝ち、全体文脈と局所文脈は補完的。ただし両者の個別追加はベンチ次第で HAS を上回る列もある。
- 限界: Table 4 の条件は本文に明記なし。LVB・MLVU の集計方法は不明（ページの検算で Table 1 と不一致）。単一シード・単一バックボーン（InternVL3）。

## 07. PURA: Video Token Pruning (arXiv:2611.34521)
- ページ: wiki/sources/pura-video-token-pruning-via-unified-spatiotemporal-redundancy-assessment.md
- 分野: VLM・マルチモーダル／推論効率
- 切り分け: 段階的加算（Attention → Importance transfer → Merge → Temporal）、参照候補（Global/Segment-Wide）、空間/時間の固定配分、枝刈り順序。Qwen3-VL-8B（5% 保持）と LLaVA-Video-7B（10% 保持）。
- 結果: Avg（Qwen3-VL-8B）60.5 → 61.8 → 62.8 → 63.0 → 63.9（+1.3/+1.0/+0.2/+0.9）(p.7, Table 4)。LLaVA-Video-7B は 56.1 → 57.4 → 57.8 → 58.1 → 58.8 (p.7, Table 5)。Table 7: Global 62.3、Segment-Wide 63.2、Global-Level 62.8、Benchmark-Level 62.9、Temporal-First 63.2、Spatial-First 62.6、PURA 63.9 (p.8, Table 7)。
- 教訓: 重要度の重み付けと転送が主な寄与で、マージの寄与は小さい。時空間の同時評価が順次処理より良い（著者の解釈）。
- 限界: LLaVA-Video-7B ではベンチ別に上下動があり平均だけが単調 (p.7, Table 5)。単一実行（ページに分散の記載なし）。EgoSchema の Full/Subset は推定。

## 08. Keyed Watermarks for LLMs / KeyedLex (arXiv:2611.34505)
- ページ: wiki/sources/know-the-design-pick-the-attack-sentence-keyed-watermarks-for-llms.md
- 分野: アライメント（透かし・安全性）
- 切り分け: KeyedLex の設計選択を 1 つずつ変更（鍵の出所、更新頻度、窓長、検出器が全リストを試すか）。OPT-1.3B。
- 結果（Forged / Signal kept DIPPER / Synonyms）: KeyedLex 0.30/0.62/0.93、鍵を単語ハッシュから 0.34/0.39/0.80、3 トークンごとに更新 0.37/0.49/0.97、20 トークン窓 0.54/0.56/0.90、鍵を無視 0.35/0.57/0.90 (p.6, Table IV)。Table VIII: グループ化を知る攻撃者でも Forged 0.21〜0.33、真のリストを与えられると 0.56 (p.8)。
- 教訓: 偽造（数え上げ攻撃）には鍵の更新粒度（文単位）が、言い換え編集には全リスト検出が効く（論文の主張）。
- 限界: 単一モデル（OPT-1.3B）中心。最終行は 2 要素を同時に変更。「鍵を無視」行の解釈はページ側の推測。

## 09. EgoUseBench (arXiv:2611.34466)
- ページ: wiki/sources/egousebench-benchmarking-computer-use-agents-under-evolving-first-person-contexts.md
- 分野: エージェント・評価
- 切り分け: モデル学習の ablation は無く、評価条件を 1 つずつ動かす（配信方式 Concurrent/Wake-up、視覚履歴 Full/Compressed/Summarized、場面変化の手がかり、再生ペース 4/8/16 秒、要求更新数、設定 Computer-Use/Offline/Online）。
- 結果: Wake-up − Concurrent は Terra -8.2、DeepSeek -20.4、Kimi -15.3（Graft 98 タスク）(p.8, Table 3)。視覚履歴は DeepSeek 57.4/63.8/48.9、Kimi 42.6/36.2/48.9 とモデル間で順序が異なる (p.8, Table 3)。6 モデル平均 SR は Computer-Use 86.1、Offline 64.2、Online 63.4 (p.19)。Online − Offline は有意でない (p.21, Table S9)。
- 教訓: 圧縮の効果はモデルごとに符号が異なり、一律の設計指針にならない（表の数値から）。
- 限界: タスク数が少ない条件あり（47・30 タスク）。要素除去ではなく評価条件の比較。

## 10. SceneDesigner (arXiv:2611.34461)
- ページ: wiki/sources/scenedesigner-a-unified-9-dof-pose-control-framework-for-t2i-and-t2v-generation.md
- 分野: 画像・動画・3D・音声生成
- 切り分け: 領域損失 L_region の除去、ヘッド共有変換、直交性制約の除去（すべて VPRoPE-L）、相対エンコーディング (w/o Rel.)。
- 結果: T2V の FVD は Ours 297.9、w/o Orthogonality 584.7、Head-Shared 295.6、w/o L_region 278.4。Rot.Err は Ours 0.29、w/o Orthogonality 0.34、Head-Shared 0.36、w/o L_region 0.38 (p.11, Table 4)。T2I の w/o L_region は Trans.Err 0.05（Ours 0.06）とむしろ良く、Size.Err 0.26（0.19）・Rot.Err 0.28（0.24）は悪化 (p.11)。w/o Rel. は T2V で Trans.Err 0.11 vs 0.07/0.08 (p.10, Table 3)。
- 教訓: 直交制約は姿勢精度より生成品質の維持に効き、領域損失・ヘッド別変換は姿勢精度に効く。精度と品質はトレードオフ気味。
- 限界: 単一実行（分散記載なし）。論文本文の「領域損失を外すと姿勢精度が下がる」は T2I の Trans.Err で例外。

## 11. PreserveReward (arXiv:2611.34446)
- ページ: wiki/sources/preservereward-reliable-consistency-reward-modeling-for-image-editing-via-dual-teacher-on-policy-self-distillation.md
- 分野: 蒸留／画像・動画・3D・音声生成（報酬モデル）／後学習・RL
- 切り分け: 学習目的（Score-MSE のみ、Local Teacher のみ、Joint Teacher のみ）と、分布補正・勾配ルーティングの除去。9B。EditReward-Bench ペアワイズ精度。
- 結果 (Avg): Base 39.80、Score-MSE only 67.30、Local Teacher only 72.40、Joint Teacher only 73.50、w/o Dist. Calibration 74.20、w/o Gradient Routing 75.90、PreserveReward-9B 80.60 (p.7, Table 3)。
- 教訓: 損失の大半は Score-MSE で得られ、2 教師の併用・補正・ルーティングが段階的に上積みする。
- 限界: 9B のみ（27B 未実施）。ハイパーパラメータ感度の分析なし。Avg. は単純平均でない（理由は推測）。

## 12. vSFT (arXiv:2611.34440)
- ページ: wiki/sources/vsft-learning-to-verbally-tune-agents-at-test-time.md
- 分野: エージェント・評価／後学習・RL
- 切り分け: Supervisor の強さ（Qwen-Plus）、データ作成エージェントの強さ、学習エポック、adapter マージ、KV キャッシュ再利用（Base/LoRA inference × Base/LoRA KV）。
- 結果: Supervisor を Qwen-Plus にすると ALFWorld Avg. 92.7 → 96.7、WebShop SR 49.00 → 59.80、データ作成も Qwen-Plus だと 99.7 / 62.00 (p.7, Table 2; p.8, Table 3)。KV 再利用: Base inference では平均 +1.4、LoRA inference では -4.4（Retr.MultiHop -20.8）(p.16, Table 7)。
- 教訓: 教師（Supervisor）が強いほど向上するが、KV キャッシュを adapter 間で使い回すと LoRA 推論側で劣化しうる。
- 限界: 初回試行は多くのベースラインに劣る。KV 実験は ALFWorld で学習した adapter のみ。Δ 列に 0.1 の丸め誤差あり。

## 13. Most of the Way There: 強い動画 prior → 行動条件付き世界モデル (arXiv:2611.34435)
- ページ: wiki/sources/most-of-the-way-there-turning-a-strong-video-prior-into-an-action-conditioned-world-model.md
- 分野: 画像・動画・3D・音声生成（世界モデル）
- 切り分け: 1 要素ずつ加算（zero-shot H3 → Visual-only → Action(EEF30+AdaLN) → High-noise training → Native references）と、他パラダイム由来の部品の移植（Table 4）。検証 SV の 5 パネル平均。
- 結果 (Avg): 24.49 → 38.65 → 52.69 → 61.15 → 63.33 (p.7, Table 3)。Native references は Core YAM で 67.91 → 66.62 とわずかに低下 (p.7)。Table 4: Robot-frame trajectory map -1.5、Action CFG -3.6、243-frame window -2.5、Separate action tokens -0.4（高ノイズ学習後）(p.8)。
- 教訓: 視覚のみ適応でも大きく伸びるが、行動条件付けとノイズ配分（高ノイズ重視）の寄与が最大。他研究の部品は同条件では効かないことがある。
- 限界: 加算式で順序依存。単一実行（分散記載はページに無し）。Table 4 は Table 3 より短い学習予算。

## 14. SemProxy (arXiv:2611.34414)
- ページ: wiki/sources/semproxy-semantic-3d-proxies-for-controllable-agentic-3d-modeling.md
- 分野: 画像・動画・3D・音声生成／エージェント・評価
- 切り分け: 3D proxy の有無と品質（GT proxy／Noised／Bootstrapped）、タスク難度 Easy/Hard/Scenes、3 エージェント。
- 結果: proxy 利得の平均は Chamfer −47%、F-score +17%、sv-IoU +40%、サンプル単位で 180 ペア中 Chamfer 148・F-score 143・sv-IoU 139 で良好 (p.14)。Chamfer の相対改善（Easy/Hard/Scenes）は Semantic 31/51/61、Noised 32/40/51、Bootstrapped 9.7/−1.7/24 (p.16, Fig. A2)。DINOv3 agent render–reference 0.793 → 0.804（+1.4%）(p.15-16)。
- 教訓: proxy が難しい課題ほど利得が大きく、ノイズ付き proxy でも利得の大半が残る。自己生成（Bootstrapped）proxy は Hard では無効。
- 限界: 値は図のラベル値。3 エージェント平均。

## 15. Any-Rate (arXiv:2611.34402)
- ページ: wiki/sources/any-rate-half-bit-multi-precision-llm-quantization-with-coded-bit-planes.md
- 分野: 量子化・圧縮
- 切り分け: 符号化プレーン vs スカラー UUUU、平均伝播ターゲット（Mean prop.）、半ビットモード無効（Half-bit off）。Qwen2.5-3B、WikiText-2 PPL（FP16 8.03）。
- 結果 (PPL, 2/2.5/3/3.5/4 ビット): Scalar(UUUU) 78.46/-/11.32/-/9.25（4.06 b/w）、Mean prop. 17.22/10.95/9.37/8.81/8.56、Half-bit off 15.27/11.90/9.47/9.11/8.50、AR(ours) 15.41/10.78/9.29/8.73/8.45（いずれも 4.39 b/w）(p.8, Table 4)。符号化構造のスカラーに対する平均利得は 2・3・4 ビットで 1.84・1.69・1.31 dB（246 行列、勝ち行列数 246・242・210）(p.5)。
- 教訓: 符号化プレーンは低ビット域の崩壊を防ぐ（代償は LUT で +0.33 b/w）。半ビット機構は 2 ビット単独では不利だが他モードで有利。
- 限界: ablation は Qwen2.5-3B 1 モデル。

## 16. EvoLink-Bench (arXiv:2611.34400)
- ページ: wiki/sources/evolink-bench-a-benchmark-for-evaluating-self-evolving-agents-in-long-horizon-interdependent-task-streams.md
- 分野: エージェント・評価
- 切り分け: なし。ページは「通常の意味での要素除去を行っていない」と明記（記憶除去・検索無効化・先行成果物の削除は未実施で、著者が限界として述べる (p.20)）。代わりに再試行・回復の分析のみ（初回受理率 DeepSeek V4 Flash 59.69%、GLM-5.3 68.53%、後続提出の加算 6.71/6.03 pt (p.14, Table 11)）。ablation 件数には含めない（「なし」扱い）。

## 17. When Skills Fail to Compose (arXiv:2611.34398)
- ページ: wiki/sources/when-skills-fail-to-compose-compatibility-and-retention-in-language-models.md
- 分野: 後学習・RL（スキル学習・継続学習）／LLM 事前学習に近い基礎分析
- 切り分け: 学習済みスキル A と入力の間に挿入する内容（ランダム行・初期スキル行・恒等トークン・中立テキスト・位置 ID のみのギャップ）、挿入長（[ID] 5/20 コピー）、レイアウト拡張による再学習。0.5B/1.5B/7B/Gemma。
- 結果: 20 位置の挿入で A 提示率の中央値は shift 20 が 0.0〜1.0、20 random は 0.0〜4.3、'the' は 2.2〜14.3、拡張再学習した 0.5B は 100.0（trained B 0.3）(p.23, Figure 8)。[ID] 5 コピーでは中央値 84.0% 以上、[ID] 20 コピーで 50.5% 以下 (p.22)。学習済み後続 B があると A が 20% 未満になるセルは 81 中 74（0.5B）(p.22)。
- 教訓: 習熟したスキルでも、後続スキルや単なる位置・レイアウトの変化で壊れうる（論文の主張。レイアウト拡張で再学習すると挿入には頑健になるが、学習済み後続 B には依然弱い）。
- 限界: 合成の桁演算スキル。7B はシード数が少ない（シード 2・3）。


## 18. Under the Influence of What? 影響関数の統制評価 (arXiv:2611.34373)
- ページ: wiki/sources/under-the-influence-of-what-a-controlled-evaluation-of-influence-functions.md
- 分野: LLM 事前学習（データ帰属）
- 切り分け: 対象性質 X を訓練コーパスから除去した No-X モデルと全データのフルモデルを再学習して比較（データを外す対照）。トークン予算 68M〜5.6B。付録で採点指標（FS-LL と LN-LL）の違い。
- 結果: 影響関数の Precision@10 は存在 there 量化で最大 86%、wh 島と NPI で最大 51%、束縛再帰代名詞で 30% (p.1 付近、ページ要約)。束縛再帰代名詞のフル vs No-X（FS-LL）は 1.3B で 74.7 vs 30.5 (p.20, Table 4)。NPI は FS-LL と LN-LL で順位が逆転（68M で 34.0 vs 81.0）(p.20, Table 4)。
- 教訓: 影響が大きい例は X に関連するが X そのものとは限らない。採点指標の長さバイアスが結論を動かしうる。
- 限界: 小〜中規模（最大 5.6B トークン・事前学習レベル）の言語現象中心。NPI 行は N=100。（モデルのアーキテクチャ ablation ではなくデータ除去の対照）

## 19. ConTra (arXiv:2611.34366)
- ページ: wiki/sources/contra-a-training-framework-for-effective-contextual-retrieval-via-prefix-generation.md
- 分野: 後学習・RL（RL 報酬設計）／エージェント・評価（検索）
- 切り分け: 報酬項の除去（R_rank・R_fact・R_len）を 0.8B/2B/4B で実施。ConTEB nDCG@10。
- 結果 (Overall Rer.): 0.8B 完全 .7346、−R_rank .7311、−R_fact .7257、−R_len .6966。2B 完全 .8525、−R_rank .7324、−R_fact .8297、−R_len .7027。4B 完全 .8465、−R_rank .8440、−R_fact .8391、−R_len .7084 (p.8, Table 3)。Overall Emb. は 4B で −R_rank .7535・−R_fact .7561 が完全 .7448 を上回る。
- 教訓: 長さ報酬 R_len の除去は全規模で一貫して悪化し最重要。R_rank の重要度はモデル規模で異なる（2B で大、4B で小）。
- 限界: 単一実行と思われる（ページにシード数の記載なし）。規模により項の効果が非単調。

## 20. 顧客サポートエージェントのクレーム単位報酬 (arXiv:2611.34341)
- ページ: wiki/sources/learning-from-unreliable-operator-references-claim-level-rewards-for-customer-support-agents.md
- 分野: 後学習・RL（GRPO 報酬設計）／エージェント・評価
- 切り分け: 報酬設計を 1 要素ずつ変更（F1 コア → ルールブックゲート → 精度優位コア → 重み付きルーブリック → 軌跡ペナルティ）。検索成分の有無。
- 結果 (Halluc.↓/Intent↑/Answer): F1 + None 26.7/60.2/70.0、F1 + Rulebook gate 17.2/59.1/79.8、p-dominant + gate 12.3/60.5/78.2、p-dominant + Weighted rubrics 8.1/70.5/89.3、+ trajectory 8.6/71.5/88.9 (p.5, Table 3)。軌跡ペナルティの追加による指標変化は最大 1 p.p. (p.5)。
- 教訓: 検証済みの主張に基づく精度優位の報酬とルール違反の明示ペナルティが幻覚を大きく下げ、ルーブリックの導入で意図充足が上がる。
- 限界: ルーブリック変更の複合効果で個々の寄与は不明 (p.24)。Walker の検証は完全でない（運用者返信の約半分に未解決の主張）。

## 21. PuzzlingBench (arXiv:2611.34331)
- ページ: wiki/sources/puzzling-bench-evaluating-language-models-on-23-777-human-written-puzzles-with-community-verified-answers.md
- 分野: エージェント・評価
- 切り分け: 問題文のヒントブロックの有無（評価条件の対照）、審判モデル 3 種。PILOT-255。
- 結果: ヒントを隠すと GPT-6.1 Sol のヒント付き問題（n=38）は 55.3 → 44.7（-10.5）、Claude Opus 5.5（n=40）は 50.0 → 35.0（-15.0）。ヒントブロック 2 個以上は -23.5 / -26.3。ヒントなし問題のノイズフロアは +1.4 / -0.5 (p.4, Table 3)。審判の差でどのモデルのスコアも 1.6 点以内、行レベル一致 95.3〜96.9% (p.7-8)。
- 教訓: ヒントは多いほど効き、評価の再現ノイズは約 1 点以内（ページの測定値）。
- 限界: PILOT-255 のうちヒント付きは 40 問前後と少数。

## 22. MeterRouter (arXiv:2611.34327)
- ページ: wiki/sources/meterrouter-budget-aware-dynamic-routing-for-multi-agent-systems.md
- 分野: エージェント・評価／推論効率
- 切り分け: RL の有無（w/o RL＝Stage 1 のみ）、予算 B、最大エージェント数 N_max（4/5/6）、単一バックボーン、固定トポロジ。
- 結果: N_max=5 で Acc. 66.72（Cost 2.56×10^-3）、w/o RL 57.34（−9.38、5 ベンチ全て低下、コストほぼ同じ 2.55）、B=5×10^-3 で 61.42（1.96）、B∈{1,4}×10^-3 で 56.06（1.53）。N_max=4 は 66.08、6 は 65.85（Cost 3.44）(p.9, Table 2)。単一バックボーン（gpt-oss-120b）版は 3.19 点低い (付録 D.2)。
- 教訓: RL による LLM 割当が精度の主因で、エージェント数を増やしても精度は頭打ち（コストのみ増加）。
- 限界: 単一実行と思われる（ページに分散の記載なし）。表の並びからの解釈でラベルを補った行あり。

## 23. PostMesh (arXiv:2611.34319)
- ページ: wiki/sources/postmesh-self-rewarded-preference-post-training-for-flow-based-artist-mesh-generation.md
- 分野: 画像・動画・3D・音声生成／後学習・RL
- 切り分け: 報酬項の除去（5 項）と他の後学習目的（SFT only、RAFT、Flow-GRPO）との比較。テストと別の 200 オブジェクト。
- 結果 (Full: QS 0.746 / TS 0.672 / DFF 0.111 / Frag. 0.663 に対する差): −tess./sliv./val. QS −0.201、−strips/tess. −0.142、−silhouette −0.055、−depth −0.097、−tiny/stray −0.045。SFT only QS −0.206、RAFT −0.323、Flow-GRPO −0.298 (p.8, Table 2)。
- 教訓: 位相・テッセレーション系の報酬が最も効き、他の後学習手法（RAFT・Flow-GRPO）は同じ候補で提案手法に大きく劣る。
- 限界: 単一実行と思われる。整合項除去の詳細表は本資料の付録に無い（ページ記載）。

## 24. Irtiqa (arXiv:2611.34303)
- ページ: wiki/sources/irtiqa-evolving-in-english-evaluated-in-urdu-does-agent-self-evolution-transfer-from-english-to-urdu-and-code-switched-input.md
- ablation: なし（ページに「アルゴリズム要素のアブレーションを行わない」と明記。回答型・ドメイン・インテント・難易度の層別分析のみ）。

## 25. WebVibe / InteractiveCoder (arXiv:2611.34292)
- ページ: wiki/sources/webvibe-multimodal-interactive-website-generation-via-reverse-synthesis-and-visual-self-distillation.md
- 分野: 後学習・RL／蒸留（自己蒸留 SDPO）／VLM・マルチモーダル
- 切り分け: 学習段階（Zero-shot → SFT → GRPO → SDPO の 3 変種）。SDPO のフィードバック形式（テキスト軌跡 τ のみ／τ＋静止ビュー／τ＋前後モンタージュ M）。SFT は 2 エポック、RL 変種は SFT から同一の 100 ステップ。Qwen3.5-4B/9B。
- 結果 (9B、V2W Avg / WVB Score): Zero-shot 21.20/10.77、+SFT 27.76/69.71、+GRPO 39.77/71.57、SDPO τ 41.45/71.55、τ+静止ビュー 43.36/71.21、τ+モンタージュ 44.56/73.74、InteractiveCoder-9B（200 ステップ）48.22/77.38 (p.7, Table 4)。4B は 8.92 → 64.87（SFT）→ 72.89 (WVB)。
- 教訓: SFT が基礎能力を大きく引き上げるが長出力で反復ループを招き、RL（切断出力にゼロ報酬を与える GRPO）が補う。さらに、フィードバックに視覚的前後比較を含めると上積みがある。
- 限界: Table 4 に 4B の GRPO/SDPO 変種の行なし。単一実行（ページに分散記載なし）。最終モデルは 200 ステップで、変種比較は 100 ステップ（比較条件が異なる）。

## 26. RehearsalWorld (arXiv:2611.34288)
- ページ: wiki/sources/rehearse-in-3d-render-in-2d-physically-consistent-and-editable-robot-world-models.md
- 分野: 画像・動画・3D・音声生成（ロボット世界モデル）
- 切り分け: 3DIR・alignment（RAVA 微調整）の除去、3DIR の構成要素（RAOG、PGM）、CSR 内制約（structure/interaction/physical effects）の除去。
- 結果: 動画予測 Table 4: RehearsalWorld PSNR 23.92 / 軌跡誤差 8.12 px、w/o 3DIR 21.95 / 9.58、w/o alignment 14.27 / 8.25、w/o both 13.80 / 15.10 (p.8)。3DIR Table 5 (Gripper Offset mm): Full 13.6、w/o RAOG 35.2、w/o PGM 70.5、w/o interaction 75.1、w/o physical effects 22.5、w/o all 79.2。Edge Strain だけは w/o RAOG 0.45 が Full 0.52 より良い (p.8)。
- 教訓: 画像品質は alignment、物理的な軌跡・把持精度は 3D 側の PGM と interaction 制約が担い、役割が分かれる。
- 限界: 単一実行と思われる。edge strain のみフルが最良でない。

## 27. Semantic State Reading (SSR) (arXiv:2611.34279)
- ページ: wiki/sources/semantic-state-reading-for-joint-image-semantic-diffusion-transformers.md
- 分野: 画像・動画・3D・音声生成／アーキテクチャ
- 切り分け: PCA チャンネル数、読み取り設計、ターゲットエンコーダ（DINOv2-B/L・CLIP-L）、深さ k、β、λ、μ。SiT-B/2・200K iter・共有シード・FID-50K・ガイダンスなし。
- 結果 (FID): SSR 既定 13.74、REG 20.22、REG+ReDi PCA-16 16.84。PCA 8/12/16 = 15.05/13.94/13.74。DINOv2-L 15.16、CLIP-L 21.18。k=2 14.24、k=6 15.18。λ=0 20.36、λ=0.5 14.29、λ=2 13.76。μ(λ=0.5)=0 は 168.25（崩壊）、0.25 は 14.29、2 は 23.66 (p.10, Table 3)。
- 教訓: セマンティック損失（λ>0）と μ の適正範囲が必須で、μ=0 は学習崩壊。ターゲットは DINOv2-B が CLIP-L より大幅に良い（この設定で）。
- 限界: SiT-B/2・200K の小規模・共有シード 1 本（ページ記載の範囲）。結果は小規模で測った値で、大規模での傾向は未確認。

## 28. ToRE (arXiv:2611.34261)
- ページ: wiki/sources/tore-token-wise-taylor-order-selection-via-decomposed-residual-error-estimation-for-diffusion-acceleration.md
- 分野: 推論効率／画像・動画・3D・音声生成
- 切り分け: 適応次数 vs 固定次数、フルモデル残差予測 × トークン適応次数の 2×2。
- 結果: k=4 の誤差は最良の固定次数に対し 7% 減（fixed-0 を 1 として Fixed 1 1.02×、Fixed 2 1.19×、Adaptive 0.93×）(p.8, Figure 7)。Table 4: Residual Pred のみ Latency 4.56 s（3.57×）、Token Adaptive のみ PSNR 20.018、両方 Latency 4.90 s（3.32×）・PSNR 20.115・LPIPS 0.2279、どちらも無し 5.81 s・17.646 (p.9, Table 4)。Token Adaptive で FLOPs は 1042.88 → 1117.22 に増加。
- 教訓: 残差予測が速度、トークン適応次数が忠実度を担い、独立に加算される。
- 限界: Table 4 の N・M 設定が本文から確認できないとページに明記。ImageReward は Token Adaptive でわずかに低下。

## 29. NaviGent (arXiv:2611.34249)
- ページ: wiki/sources/navigent-a-geometry-grounded-agentic-framework-for-vision-language-navigation.md
- 分野: エージェント・評価／VLM・マルチモーダル
- 切り分け: 履歴フレーム選択戦略 6 通り、累積構成（Basic → +Prompt refinement → +Depth warning → +Visual anchor → +Route review）。MLLM 重み凍結。
- 結果: SR は Uniform 8 が 82、Early 8 80、Uniform 4 78、Recent 8 77、No reattached history 78 (p.8, Figure 3)。累積構成 SR/SPL/NE: 73/63.6/3.10 → 78/68.5/3.29 → 80/69.9/3.05 → 81/70.0/2.47 → 82/72.3/3.54 (p.10, Table 4)。
- 教訓: 履歴は均等間隔で十分な枚数が効き、プロンプト改訂が最大の単独寄与（SR +5）。NE は単調に下がらない。
- 限界: Open-Nav100（100 エピソード、API コストのため）で SR は整数%、単一実行。

## 30. VibeVideoAgent (arXiv:2611.34237)
- ページ: wiki/sources/vibevideoagent-closing-the-perceptual-loop-for-code-driven-video-generation.md
- 分野: エージェント・評価／画像・動画・3D・音声生成
- 切り分け: 知覚プリミティブ（check_requirement／compare_media／probe_media）の個別除去、段階的制作プロトコル（plan gate・preview gate）の除去。36 タスクの能力層別サブセット、Claude Opus 5.5。
- 結果 (L2 Rubric / L3 Mean): Native 96.06/3.84、w/o check_requirement 98.35/4.29、w/o compare_media 99.11/4.30、w/o probe_media 99.03/4.33（L1 は 95.81 と最低）、Tools-Only 99.03/4.32、Full 99.50/4.40 (p.8, Table 3)。
- 教訓: 利得の大半は知覚ツールの導入で得られ、個別プリミティブや制作プロトコルの除去は小幅の低下にとどまる。
- 限界: 36 タスクのサブセットは Native が苦手なタスクを含む設計（選択バイアス対策あり）。単一モデル・二判定器平均。差が小さく有意性の記載はページに無い。

## 31. PROVE (arXiv:2611.34215)
- ページ: wiki/sources/prove-mitigating-long-horizon-llm-collusion-with-reinforcement-learning-from-verified-evidence.md
- 分野: 後学習・RL／アライメント（マルチエージェントの共謀）
- 切り分け: task-phase credit の除去、学習更新回数の推移、未学習設定（言い換え判定方針・メッセージ長 100/400 文字）への転移。
- 結果: Collusion/Task success: PROVE 8.3/86.7、−task-phase credit 25.0/80.8、Base 43.3/85.8（6 エピソード・制約レジーム・4 更新後、PROVE との差 +16.7 [+3.3, +30.0]）(p.11, Table 3)。共謀率の推移は base 65.0% → 4 更新 47.0% → 6 更新 11.0% → 8 更新 6.0% → 12 更新 1.0% (p.12, Figure 7)。転移（Collusion）: 言い換え方針 Base 51.7 → PROVE 0.0、100 文字 40.0 → 0.0、400 文字 51.7 → 1.7 (p.12, Table 4)。
- 教訓: タスク段階のクレジット割当を外すと共謀抑制が弱まり、タスク成功率も下がる。学習した抑制は設定変更に転移する（論文の主張）。
- 限界: 6 エピソード単位の小標本で信頼区間が広い（例 [+3.3, +30.0]）。推移は 10 エピソード評価。

## 32. Attention Contrastive Decoding (ACD) (arXiv:2611.34207)
- ページ: wiki/sources/beyond-logits-coherent-hallucination-mitigation-via-attention-contrastive-decoding.md
- 分野: VLM・マルチモーダル／推論効率（デコード手法）
- 切り分け: VCD のペナルティ有無、ACD_base（一様な attention 引き算）、ASS（選択的）の有無、ASS 閾値 τ。LLaVA-1.5・CHAIR。
- 結果 (Chair_s / Chair_i / Recall): Regular 54.1/18.5/73.4、VCD w/o pen. 53.4/17.6/74.9、VCD 51.8/16.2/76.8、VCD+ACD_base 52.1/15.6/77.4、VCD+ACD 51.0/14.3/78.3 (p.8, Table 6)。τ を −0.02〜+0.02 で振っても Chair_i は 14.3〜14.7 (p.31, Table 11)。
- 教訓: 閾値不要の attention 差分が VCD のペナルティ（閾値必要）と同等で、選択的マスク（ASS）が上積みする。ASS の閾値には鈍感。
- 限界: ablation は LLaVA-1.5 と CHAIR 中心。差は 1〜2 pt 規模で、シード数の記載はページに無い。

## 33. Loop4D (arXiv:2611.34199)
- ページ: wiki/sources/loop4d-embodied-world-modeling-with-4d-vaes-and-looped-diffusion-transformers.md
- 分野: 画像・動画・3D・音声生成／アーキテクチャ（ループ型 DiT）
- 切り分け: VAE 目的（予測再構成・幾何ガイド付きワーピングの除去）、VAE 微調整戦略（事前学習／デコーダのみ／フル／提案）、ループ有無の 1.3B・5B（Table 6）。
- 結果: 再構成は w/o Predictive Reconstruction が rFVD 19.01 と Loop4D VAE の 22.77 より良いが、下流生成の FVD は 697.5 vs 588.7（w/o Geometric Supervision 659.4）(p.7, Table 4)。微調整戦略（gFVD）: Pretrained 742.5、Decoder only 682.9、Full 665.2、Ours 588.7。Full の再構成 PSNR は 38.49 で Ours 37.38 より高い (p.8, Table 5)。
- 教訓: 再構成忠実度の良さは下流の生成品質を保証しない（論文の主張）。
- 限界: Table 6（ループ有無）の数値は読み取れた範囲では未確認。単一実行と思われる。

## 34. CoT Vector Projection (arXiv:2611.34183)
- ページ: wiki/sources/lightweight-reasoning-transfer-via-chain-of-thought-vector-projection.md
- 分野: 蒸留（推論の転移）
- 切り分け: 直接ベクトル学習（プロジェクタなし）、ノルム一致ランダムベクトル＋射影、教師 CoT Vector＋射影。MATH（教師 Qwen2.5-Math-7B-Instruct → 生徒 1.5B）と HumanEval（Qwen2.5-32B-Instruct → 7B-Instruct）。
- 結果 (MATH / HumanEval): 注入なし 38.08/72.81、直接学習 37.46/71.93、ランダム＋射影 42.63/70.18、教師 CoT Vector＋射影 59.13/77.19 (p.10, Table 7)。
- 教訓: 教師由来のベクトルでなければ効果がなく、ランダムでは HumanEval で劣化する。
- 限界: ブロックやスケール・プロジェクタ次元・データ量の掃引は無い。ランダム＋射影は MATH で +4.55 とプロジェクタ自体の寄与を完全には分離できない（ページ記載）。

## 35. Lost in the Grid (arXiv:2611.34152)
- ページ: wiki/sources/lost-in-the-grid-where-multimodal-llms-fail-between-seeing-and-planning.md
- 分野: VLM・マルチモーダル／エージェント・評価
- 切り分け: 座標ルーラー（行列ラベル）の有無、盤面サイズ、格子線、テクスチャ／フラット、スプライトセット、画像 vs テキスト入力（10 入力条件）。
- 結果: ルーラーで位置特定は Qwen3-VL-8B-Thinking 23.3% → 75.4%、Qwen3-VL-32B-Instruct 29.6% → 88.8% (p.6-7)。盤面サイズ 6×6 40.4% → 12×12 8.8%（8B-Thinking）。迷路の単一ターン成功率 13.8% → 38.7%、Sokoban 単一ターン 1.3% → 7.6%、インタラクティブ 5.8% → 18.7%。格子線のみでは 13.8% → 23.3% (p.6-7)。GPT-6.1 はフラット色・格子線なしで 43.3%、ルーラーで 88.8% に回復。
- 教訓: 位置特定の失敗の主因は画素から行・列を数えられないことで、座標ラベルを足すだけで計画性能も改善する。
- 限界: 各セル 240 項目（プロプライエタリは 960 項目プール）。オープンモデルの 8B〜32B 中心。

## 36. SPE3DUP (arXiv:2611.34141)
- ページ: wiki/sources/spe3dup-faithful-trajectory-distillation-for-fast-image-to-3d-generation.md
- 分野: 蒸留／推論効率／画像・動画・3D・音声生成
- 切り分け: 学習予算（DMD を 570 → 1,400 A800 GPU 時間に延長）、粗ジオメトリ段の効果、デコード最適化（operator 最適化・フィールド再利用・臨界領域再計算）。
- 結果: 延長した DMD は完全カスケード CD（×10³）が 29.1 → 46.9 に悪化 (p.9)。デコード: フィールド評価 25.6 → 14.1 秒、フィールド再利用で 11.1 秒だが表面偏差 0.55 → 6.59（×10⁻⁴）、臨界領域再計算は 12.3 秒・偏差 1.52 (Table 4, p.9-10)。
- 教訓: DMD は学習を延ばしても改善せず悪化することがあり（この設定で）、高速化の近道には精度劣化が伴うため選択的な補正が要る。
- 限界: FTD の学習は約 1,300 GPU 時間と DMD より大きく、論文自身が記録。単一実行と思われる。

## 37. Agent-as-a-Verifier (arXiv:2611.34132)
- ページ: wiki/sources/agent-as-a-verifier-from-scores-to-evidence-for-general-verification.md
- ablation: なし（ページに「主張グラフ・critic の出所規則・レビュー段階を外す ablation は含まれない」と明記し、著者が今後の課題とする (p.9)）。補足として付録 F で検証モデルを gpt-5.6-luna → terra に置換した比較（事例の定性分析）がある (p.14-15)。

## 38. Exploring the Design Factors of Pixel-Space Diffusion (arXiv:2611.34093)
- ページ: wiki/sources/exploring-the-design-factors-of-pixel-space-diffusion.md
- 分野: 画像・動画・3D・音声生成／アーキテクチャ
- 切り分け: 深さ（JiT-B 12 層 vs JiT-L 24 層）・REPA 追加と表現ダイナミクス（デノイズ時期・リフトアップ段）、リフトアップ抑制（SPR ペナルティ）、EiT と JiT の比較（B/L/H）。ImageNet 256×256。
- 結果 (FID): JiT-B 3.59、JiT-L 2.41、SiT-XL 2.54、SiT-XL-REPA 1.68 (p.6, Table 1)。リフトアップ抑制版 JiT-B (SPR) は 600 epoch で 3.59 → 3.79 に悪化 (p.15)。EiT vs JiT: B 3.10 vs 3.59、L 2.06 vs 2.41、H 1.78 vs 1.85 (p.16, Table 7)。
- 教訓: 画素空間拡散ではリフトアップ段が長いことが良い生成と相関し、抑えると悪化する。EiT の優位は規模が大きいほど縮む（B −0.49、H −0.07）。
- 限界: 相関的な観察（リフトアップが「必要か」は断定していない (p.6)）。単一実行と思われる。

## 39. SPARC (arXiv:2611.34064)
- ページ: wiki/sources/sparc-geometry-guided-attention-pruning-for-long-horizon-camera-controlled-video-generation.md
- 分野: 画像・動画・3D・音声生成／推論効率（注意の刈り込み）
- 切り分け: 履歴対応トークンのみ、局所窓、対応バイアス、共有 RoPE。Tanks and Temples。
- 結果 (PSNR / LPIPS / ATE): Dense + Cam. Emb. 12.06/0.519/0.279、Dense + Corr. Bias 16.01/0.274/0.039、Hist. Corr. Only 14.53/0.472/0.360、+ Local Window 15.36/0.295/0.041、+ Corr. Bias（Ours）16.80/0.232/0.018、Seq. RoPE 16.38/0.244/0.022 (p.7, Table 2)。
- 教訓: 幾何対応を注意バイアスとして入れる効果が最大で、刈り込みだけでは局所文脈が足りず局所窓が必要。
- 限界: 単一データセット（Tanks and Temples）。

## 40. Understanding Diffusion Acceleration（サーベイ） (arXiv:2611.34056)
- ページ: wiki/sources/understanding-diffusion-acceleration-methods-trade-offs-and-open-questions.md
- ablation: なし（サーベイで独自の ablation は無いとページに明記。引用数値の分析のみ）。参考: 評価予算の効果として DMD2 の追加パスで patch FID 26.98 → 20.86、全体 FID 19.01 → 19.32 (p.15, Table 5(b))。

## 41. FasterGRN (arXiv:2611.33982)
- ページ: wiki/sources/fastergrn-reducing-the-refinement-redundancy-for-accelerating-generative-refinement-networks.md
- 分野: 推論効率／画像・動画・3D・音声生成
- 切り分け: 詳細洗練ステージの開始 t_s（16〜20）、CFG off・ARE・STF の個別追加。
- 結果: t_s=16 で 2.08×（GenEval 0.713）、t_s=20 で 1.88×（0.706）、GRN は 1.00×（0.719）(p.8, Table 3)。+CFG off 1.51×（GenEval 0.705、DPG 83.77）、+ARE 1.50×（GenEval 0.726、DPG 85.89）、+STF 1.15×（0.724）、FasterGRN（3 要素）2.03×（0.711）(p.8, Table 4)。
- 教訓: ARE（適応的保持率）は品質を落とさず高速化でき、CFG off が品質低下の主因。t_s は速度と CLIP/IR/HPS のトレードオフ。
- 限界: ARE 単独かどうかは論文が明記せず、表の読み取りによる（ページ記載）。

## 42. InstructTTS-OPD (arXiv:2611.33937)
- ページ: wiki/sources/instructtts-opd-on-policy-distillation-for-multi-objective-instruction-following-tts.md
- 分野: 蒸留（オンポリシー蒸留）／画像・動画・3D・音声生成（TTS）
- 切り分け: IF:WER データ比の掃引、品質重み λ_MOS の掃引と conflict-aware 融合の有無、ルーティング。
- 結果: IF:WER 比 1:0.5〜1:6 で IF は 79.6〜81.2、CER は 2.45 → 2.09（1:4）→ 2.18、DNSMOS 3.17〜3.23。IF teacher は 82.1/2.53、WER teacher は 71.0/1.94 (p.14, Table 6)。conflict-aware なしでは λ_MOS を上げると IF が着実に下がる (p.9, Figure 5)。
- 教訓: 主目的が別 rollout なら IF と WER は同時に改善でき、競合する品質目的は射影なしだと IF を削る。
- 限界: 図の数値は目視概算でページ側が注記。zh_DSD n=1000 など評価規模が限定的。

## 43. DeltaRAE (arXiv:2611.33886)
- ページ: wiki/sources/deltarae-derivative-tokenization-for-long-video-generation.md
- 分野: 画像・動画・3D・音声生成／アーキテクチャ（トークナイザ）
- 切り分け: エンコーダ・デコーダの因果性（双方向／因果の 4 通り）、pixel-residual stem、トークン予算 736/1,216。
- 結果: 736 トークンで UCF gFVD 128²/224²: 双方向×双方向 31/35、因果×双方向 26/28、双方向×因果 28/30、因果×因果 30/32、因果+stem×因果 27/29。UCF rFVD 128² は双方向×双方向 6.84 が最小 (p.16, Table S8)。K600 rFVD 64²: 因果デコーダ 8.47、+stem 5.77 (p.7, Table 4)。
- 教訓: 再構成最良のトークナイザ（完全双方向）が生成では最悪で、因果エンコーダにすると生成が良くなる（再構成と生成で順位が逆転）。
- 限界: Table S8 は OCR 値（直読対象外）。最終システム（Tab. 1）とは別設定。

## 44. LayoutRecall (arXiv:2611.33885)
- ページ: wiki/sources/layoutrecall-preserving-appearance-in-multi-round-3d-layout-controlled-image-editing.md
- 分野: 画像・動画・3D・音声生成
- 切り分け: BLC-Fourier の除去、メモリを直近 2 フレームに限定、メモリ除去。合成（LayoutLoop）と実写。
- 結果 (合成: PSNR/Back/Self): ours 24.97/23.75/0.733、w/o BLC-Fourier 24.24/22.54/0.721、last 2 frames 22.96/19.18/0.678、w/o mem 20.18/15.71/0.601 (p.7, Table 5)。実写: ours 32.84/28.80/0.756、w/o mem 32.23/16.55/0.596（Back 差 12.25）、w/o BLC-Fourier の |ΔMUSIQ| は 2.28 で ours 2.96 より良い (p.7, Table 6)。
- 教訓: 長期メモリが多ラウンド編集の一貫性（Back/Self）に決定的で、PSNR のような保存指標では差が小さく見える。
- 限界: 単一実行と思われる。

## 45. X-Matte (arXiv:2611.33874)
- ページ: wiki/sources/x-matte-vae-free-pixel-space-flow-matching-for-single-step-image-matting.md
- 分野: 画像・動画・3D・音声生成
- 切り分け: 識別系 vs 生成系（潜在 v-pred／画素 x-pred）× 事前学習の有無、構成要素の累積追加（L_ta、pos_embed 補間、学習可能 pos_embed、高解像度学習）。P3M-500-P。
- 結果 (SAD): 識別系 81.67（事前学習なし）→ 36.87、潜在 v-pred 60.76 → 25.17、画素 x-pred（提案）54.50 → 22.16 (p.7, Table 4)。累積: Baseline 11.61、+L_ta 10.64、+pos_embed interp. 9.79、+learnable pos_embed 9.53、+高解像度学習 8.61 (p.7, Table 5)。
- 教訓: 事前学習の効果が最大（SAD で約 2〜2.5 倍の改善）で、生成パラダイムが識別系を上回る。ただし画素 x-pred vs 潜在 v-pred は 2 要素が同時に変わる比較。
- 限界: P3M-500-P のみ。表現空間と予測目標の寄与は切り分けていない（論文が今後の課題と記述）。

## 46. DriftWAM (arXiv:2611.33797)
- ページ: wiki/sources/driftwam-faster-world-action-models-via-action-aware-video-drifting.md
- 分野: 蒸留／推論効率／画像・動画・3D・音声生成（世界行動モデル）
- 切り分け: Vanilla Video Drifting、Action-Aware Kernel、Action-Guided Reg.（L^V_reg）の個別・合算、生徒の初期化（LingBot-VA vs Flash-WAM）。RoboTwin 2.0。
- 結果 (1v/1a, Avg): Flash-WAM* 76.21、Vanilla 79.10、+Kernel 80.57、+Reg. 79.33、Full 82.19 (p.7, Table 4)。1v/2a: 84.76 / 85.84 / 86.07 / 86.19 / 86.83 (p.14, Table 10)。初期化: LingBot-VA 77.77 vs Flash-WAM 82.19 (p.7, Table 5)。
- 教訓: ドリフト自体が最大の寄与で、カーネルと正則化は組み合わせで相乗する（1v/1a で単独の Reg. は +0.23 のみ、Full で +3.08）。初期化は同系統の強いモデルが有利。
- 限界: Clean では差が小さく、2a 設定では要素の順位が変わる。単一実行と思われる。

## 47. ScanAR (arXiv:2611.33761)
- ページ: wiki/sources/scanar-parallel-row-scan-decoding-for-efficient-image-generation-in-unified-autoregressive-models.md
- ablation: なし（ページに「構成要素を 1 つずつ外す形式の ablation 表は無い」と明記）。代わりに学習・推論効率の分析（8K 系列長で 1 ステップ 21.3 秒 vs 因果 AR 20.2 秒、vLLM 上で 1 画像 1.15 秒 vs FlashAR 1.37 秒 (p.11, Table 8)）。

## 48. VivaWorld (arXiv:2611.33591)
- ページ: wiki/sources/vivaworld-long-horizon-video-world-model-with-compositional-3d-priors.md
- 分野: 画像・動画・3D・音声生成（世界モデル）
- 切り分け: 3D ガイダンス（None／点群／点群+ガウシアン／点群+メッシュ+グローバル埋め込み／点群+メッシュ+ハイブリッド埋め込み）、カメラ埋め込み、点群フィルタ、メッシュ種付けフィルタ。DL3DV テスト。
- 結果 (単一 PSNR / 長尺 PSNR): None 11.47/10.03、PC 20.00/12.41、PC+Gaussian 20.76/13.60、PC+Mesh+GlobalEmbedding 20.49/13.56、Ours 21.62/14.30 (p.9, Table 3)。Ours の単一 PSNR は Table 1 の 21.24 と一致しない（論文は理由を説明せず）。
- 教訓: 3D ガイダンスの有無が圧倒的に効き（PSNR 約 +9）、メッシュ＋ハイブリッド埋め込みが長尺で上積みする。
- 限界: DL3DV のみ。Table 1 との数値不一致が未説明。

## 49. DreamTour (arXiv:2611.33378)
- ページ: wiki/sources/dreamtour-layout-steering-for-training-free-world-exploration.md
- 分野: 画像・動画・3D・音声生成（学習不要のカメラ制御）
- 切り分け: ステアリング強度 w（0.5/1.0/1.5）、期間 K（30/40/50%）、スケジュール・周波数（Constant／Decaying／Full Frequency／ILVR-Style）、ガイド（FLUX.1 Fill／CamTrol／CamProbe）。24 合成シーン × 8 カメラ運動、Wan 2.2。
- 結果: Camera Text Alone の Dir. 94.0° に対し w=1.0 は 52.6°、1.5 は 49.4°（Consistency 97.88 → 97.34）。Full Frequency は Dir. 5.2° だが Consistency 97.11、ILVR-Style は Imaging 68.59・Consistency 96.04 (p.8, Table 5)。ガイド別 Dir.: FLUX.1 Fill 52.6°、CamTrol 65.7°、CamProbe 53.7°。
- 教訓: 制御の強さと背景一貫性・画質はトレードオフで、中程度の強度と減衰スケジュールが折衷点。
- 限界: 合成シーン 24 本。選択設定は評価と同じセットで決めている可能性（ページ記載の範囲では不明）。

## 50. JetDiffusion (arXiv:2611.33268)
- ページ: wiki/sources/jetdiffusion-pushing-the-speed-limits-of-video-generation-with-nvfp4-sparse-attention.md
- 分野: 量子化・圧縮／推論効率／蒸留／画像・動画・3D・音声生成
- 切り分け: Attention（Dense BF16／Sparse BF16／Sparse NVFP4／Sparse FP8）と Linears（BF16／NVFP4／FP8）の組合せ、段階学習 vs 直接 DMD、初期化段（ODE init・QAD warmup・再構成正則化）。1.3B、各精度設定で別学習、1 回の学習・5 シード、疎性 90%・3 ステップ。
- 結果 (VBench Total): Direct DMD Dense BF16 82.69、Sparse BF16 82.91、Sparse NVFP4/BF16 82.32、Dense/NVFP4 81.96、Sparse FP8 82.33、Sparse NVFP4/NVFP4 81.67、段階学習（Sparse NVFP4/NVFP4）82.72 (p.10, Table 3)。Table 5: Dynamic degree は Ours 94.17、w/o ODE init. 84.44、w/o ODE init.+QAD warmup 72.50 (p.17)。
- 教訓: 圧縮の併用で直接 DMD は 1 点前後劣化するが、段階学習で密な BF16 と同等まで戻る（Total 82.72 vs 82.69）。ODE 初期化を外すと動きの量が落ちる。
- 限界: 1.3B のみ。1 回の学習・5 シードは評価のシード（学習は 1 回）。

## 51. Teaching Time Without Losing General Retrieval (arXiv:2611.32971)
- ページ: wiki/sources/teaching-time-without-losing-general-retrieval-adapting-multimodal-embeddings-for-time-sensitive-video-retrieval.md
- 分野: VLM・マルチモーダル（埋め込み・検索）／後学習
- 切り分け: keep loss（β）、pair loss の形（pair margin／diff loss／inner product）と重み w_p、ハード負例マージン重み λ の倍率、L2-SP、学習率。Qwen ベースの埋め込みモデル。3 シード平均（一部 1 シード §）、95% 信頼区間は階層ブートストラップ。
- 結果 (General / Hard / SSv2-T): Ours (w_p=3, β=10) 58.4/63.2/51.9、Plain 54.7/57.8/63.2、Plain + L2-SP 56.6/56.4/45.4、β=3 no pair 58.1/59.2/63.0、Ours w/o pair loss 58.4/58.6/54.8、w/o pair loss λ×5 57.9/60.0/53.1、Diff loss w_p=5 57.8/62.1/52.3、Pair margin w_p=5 58.5/64.1/49.2 (p.15, Table 3・Table 7)。Inner product weight 20 は General 32.4 に崩壊 (Table 7)。
- 教訓: keep loss が一般検索の劣化を抑え、pair loss が時間感度（Hard 58.6 → 63.2）を上げる。pair 項の重みを上げると SSv2-T は下がる（SSv2-T は Plain が 63.2 で最高）という時間感度と一般性のトレードオフがある。
- 限界: 3 シード（一部 1 シード）。重みの掃引点は離散的で、inner product の重み 20 は崩壊。

## 52. Look-Back (arXiv:2611.29259)
- ページ: wiki/sources/look-back-reinforcement-learning-with-counterfactual-world-models.md
- 分野: 後学習・RL（分散低減）
- 切り分け: 勾配推定器の比較（REINFORCE、+baseline、CCA、RLOO、RLOO+WM、RLB、RLB+CWM）をノイズ σ=0.1/30/60 で。文脈付きバンディット（5 シード・バッチ 256 遷移）と Dino 環境。
- 結果 (分散): σ=30 で RLB 1,551 vs RLOO 18,794 vs REINFORCE 21,122、σ=60 で RLB 5,989 vs RLOO 268,276（45〜50 倍低い）。σ=0.1 は RLB と RLOO が同じ 70.6。相対バイアス: CCA 0.48/2.20/8.70、RLOO+WM 0.004/0.52/1.79、RLB+CWM 0.002/0.001/0.003 (p.36, Table 3)。学習済み CWM のバイアスは初期化 1.0 → 中間 1.43 → 完全学習 0.0025 (p.36)。Dino では RLB+CWM の Bias² が 500 更新で 1.05 [+0.34, +2.12] → 1,000 更新で 0.02 (p.36, Table 4)。
- 教訓: 共有されるノイズ（運）が大きい環境でのみ利得が大きく、世界モデルを使う方法は反実仮想的に作らないとバイアスが増える。
- 限界: 合成のバンディットと Dino が中心。Dino のバイアスはシミュレータの RLB・RLOO との比較による推定（640 ペア）。

## 53. Nemotron 3.5 Super / Lightning (arXiv:2610.38095)
- ページ: wiki/sources/nemotron-3-5-super-and-lightning-open-efficient-mixture-of-experts-hybrid-mamba-transformer-models-for-agentic-ai.md
- 分野: LLM 事前学習／後学習・RL／蒸留／量子化・圧縮／推論効率／アーキテクチャ（MoE ハイブリッド）
- 切り分け（ページの「Ablation・分析」節の索引から主要なもの）: Indic データ比率（Lightning、200B トークン）、mid-training の有無（同一 33B トークン SFT）、推論教師の違い、MTP（boosting・SFT 段学習）、量子化（重みスケール選択・QAD イテレーション・KV の NVFP4 vs FP8・MTP/lm_head）、付録 B の量子化分析（エキスパート FP8 化など）。
- 結果: Indic 比率 4 指標平均 基準 45.5 → 10% 63.1・20% 64.6・30% 65.6 (p.8-9, Table 3)。mid-training 無し→有り（33B SFT 後）: DeepSWE 6.4 → 10.4、SWE-bench Verified（Codex）48.4 → 61.8、Terminal-Bench 2.1（Codex）27.0 → 39.7、OpenHands 下は run 間ばらつき（約 1 pt）内 (p.10)。MTP boosting の AL 4.287 → 4.718（temp=0）、3.787 → 4.612（temp=1）(p.21, Table 8)。QAD: 4.8 BPE で PTQ 97.68% → QAD 最大 99.18%、約 300 イテレーションで飽和 (p.35)。KV: NVFP4 99.36% vs FP8 99.52%（4.5 vs 8.0 BPE）(p.36, p.40)。エキスパート FP8 化で tau3-banking の暴走が 28.2% → 17.9% (付録 B)。MOPD 前後の切り詰め: Baby Vision 39.0% → 1.9%、Tau3 Banking 20.9% → 0.3% (Table 31)。
- 教訓: データ比率は小さい割合（10%）で利得の大半を得て、mid-training の効果はコーディングハーネス間での頑健性に現れる。量子化は QAD と部分的な高精度化（FP8）で回復する。
- 限界: Indic 比率の ablation は研究用でリリース版と別（Super の最適比を示さない）。mid-training 検証は実験用 33B トークン SFT 下。合成と自然 Indic テキストの寄与は未分離。MOPD の設計を検証する ablation 表は本文に無い。QAD の最適イテレーション数はデータミクスチャ依存。付録 B の因果は実証されていない（ページ記載）。

## 54. Nemotron 3 Ultra (arXiv:2606.15007)
- ページ: wiki/sources/nemotron-3-ultra-open-efficient-mixture-of-experts-hybrid-mamba-transformer-model-for-agentic-reasoning.md
- 分野: LLM 事前学習／後学習・RL／蒸留／量子化・圧縮／推論効率
- 切り分け（ページの一覧表から）: NVFP4 vs BF16、合成データの追加、MOPD（複数ロールアウト、ウォームアップ、反復）、logit matching、MTP boosting、PTQ の BPE、FP4 重みスケール、Mamba SSM キャッシュ精度、Hopper の展開形式。
- 結果: NVFP4 対 BF16 で相対 train loss 差は平均 0.4% 未満（74B トークン後 0.33%/0.34%/0.03%）(p.4)。合成 MC/Generative データ追加で MMLU-Pro 64.8 → 66.6、GPQA 30.8 → 41.9 (p.6)。Legal データ LegalBench 64.6 → 74.7 (p.8)。MOPD ウォームアップ GDPVal 35.3 → 46.7、BrowseComp 33.0 → 44.4 (p.27, Table 4)。反復 Terminal Bench 2.0 44.5 → 50.8 → 54.0 (p.27, Table 5)。MOPD の複数ロールアウトは追加の利点なし (p.22)。Logit matching はサンプルトークン目的関数を一貫して下回る (p.28)。MTP Boosting 平均受理長 4.387 → 4.584（greedy）(p.30, Table 6)。PTQ の BPE 4.85 → 5.03 で AA-LCR 62.25 → 64.69 (Table 13)。FP4 重みスケール（5.03 BPE）max 96.78 / MSE 98.40 / Four-Over-Six 98.50、4.85 BPE では Four-Over-Six が 84.71 に崩壊 (p.43, Table 14)。W4A16 が 5 タスク中 4 タスクで NVFP4 を上回る (p.47, Table 17)。
- 教訓: 蒸留（MOPD）はウォームアップと反復が効き、分布一致（logit matching）よりサンプルトークンの目的関数が良い。量子化は BPE を増やし重みスケールを選ぶことで回復するが、設定により崩壊もある（4.85 BPE の Four-Over-Six）。
- 限界: 数値の比較表が本文に無い項目あり（長文脈 CPT の系列長混在、logit matching、発散緩和は図のみ）。ベンチ数・シード数はページに記載なし。

## 55. Cosmos 3 (arXiv:2606.02800)
- ページ: wiki/sources/cosmos-3-omnimodal-world-models-for-physical-ai.md
- 分野: 画像・動画・3D・音声生成（世界モデル）／後学習（合成データ）
- 切り分け: 合成データ生成（SDG）ソース別（DriveSim、RobotSim、Warehouse、PhyxSim、SynHuman、All）で Cosmos3-Nano を fine-tune し PAIBench-G T2V で評価。
- 結果 (Overall): Baseline 79.67、+DriveSim 79.76 (+0.09)、+RobotSim 79.66 (−0.01)、+Warehouse 79.74 (+0.07)、+PhyxSim 79.62 (−0.05)、+SynHuman 79.79 (+0.12)、+All 79.77 (+0.10)。Human ドメインは全バリアントで低下（−0.38〜−0.69）(p.104, Table 26)。ドメイン別: DriveSim は Robot +0.89・Common Sense +0.52、PhyxSim は AV −1.42。
- 教訓: 各 SDG ソースは特定ドメインを押し上げるが、全体スコアでは差が小さく、人間中心の合成を足しても Human は改善しない（sim-to-real ギャップ）。
- 限界: Overall の差は 0.1 前後と小さい。ベースラインの ±0.00 表記から単一実行と思われる（ページにシード数の記載なし）。ページの他の ablation 節（読んだ範囲外）は未確認。

## 56. Cosmos-Reason1 (arXiv:2503.15558)
- ページ: wiki/sources/cosmos-reason1-from-physical-common-sense-to-embodied-reasoning.md
- ablation: なし（ページに「要素除去型の ablation は本論文には無い」と明記）。比較は ①バックボーン対 Physical AI SFT 後、②SFT 後対 RL 後のみ。参考値: SFT で物理常識 7B +6.9・56B +2.0、身体性推論 7B +11.0・56B +10.2。RL で直感物理平均 +7.0（AoT 56.0→64.5、Spatial Puzzle 85.4→94.0）(Table 7〜10)。段階比較として限界つきで活用可（SFT データの構成要素の切り分けは無い）。

## 57. Nemotron-Labs VisualCreation (arXiv:2611.31358)
- ページ: wiki/sources/nemotron-labs-visualcreation-pixel-as-code-for-agentic-visual-creation.md
- ablation: なし（ページに「手法要素を 1 つずつ外す形式の ablation 表は無い」と明記）。参考として、エージェントの寄与（同一ラスター生成器で単体 → Nemotron エージェント → GPT-6 エージェント、GenEval +5.43（80.97 → 86.40）(p.24)）とトークナイザ比較（ImageNet-1K 任意解像度で PSNR 22.13 → 24.16 dB だが rFID 0.5482 → 0.8595 (p.49, Table 18)）がある。

## 58. GSQ (arXiv:2604.18556)
- ページ: wiki/sources/gsq-highly-accurate-low-precision-scalar-quantization-for-llms-via-gumbel-softmax-sampling.md
- 分野: 量子化・圧縮
- 切り分け: オプティマイザ（AdamW vs Lion）、スケールのみ微調整の有無、ブロック内の段階化（Only-linear／Block-all／GSQ block-wise）、初期割り当て。Llama-3.1-8B-Instruct・2 bit（70B も一部）。
- 結果 (Avg): AdamW 61.84 vs Lion 65.54（+3.70）(p.18, Table 5)。block-wise only 65.54 → +scale fine-tuning 68.55（8B、+3.01）、70B は 74.45 → 75.57（+1.12）、ARC-E −0.16・Wino −0.87 と悪化する項目あり (p.22, Table 12)。Only-linear 57.68 → Block-all 62.02（+4.34）→ GSQ block-wise 65.54 (p.24, Table 16)。
- 教訓: 2 bit では層ごとの再構成よりブロック全体の再構成が効き、離散最適化には Lion が AdamW より安定する（論文は AdamW の温度低下で logit が停止すると説明）。
- 限界: 主に 8B・2 bit の 5 タスク平均。単一実行と思われる。

## 59. 厳密な予算制約付きモデル圧縮（Riemannian manifolds） (arXiv:2605.00649)
- ページ: wiki/sources/model-compression-with-exact-budget-constraints-via-riemannian-manifolds.md
- 分野: 量子化・圧縮（混合精度）
- 切り分け: Gumbel サンプル数 g（1/4/8/16）、最適化ステップ数 T（100/200/400）、固定計算量でのサンプル数 vs ステップ数。Qwen3-8B・252 線形層・目標 2.5 bit/パラメータ。
- 結果 (FW PPL / C4 PPL): g=1 16.46/25.63（23m）、g=4 15.61/24.29（62m）、g=8 15.66/24.13、g=16 15.51/24.30（218m）(p.25, Table 14)。T=100 15.62/24.17、200 15.61/24.29、400 15.68/24.34 (p.25, Table 15)。固定計算量 800 前向き: g=4,T=200 15.61、g=8,T=100 15.68 (Table 16)。
- 教訓: サンプル数は 1 → 4 で大きく効き（FW −0.85）、以降は逓減。ステップ数は増やしても改善せず（低温での追加ステップは偏った STE 勾配を蓄積すると論文は説明）。
- 限界: 非単調な差は seed ノイズ内と論文が記述。同一構成（g=16, T=200）の値が Table 2/14/16 で食い違う（15.45/15.51/15.53）とページが注記。seed=42 固定の単一系列。

## 60. NARIQ (arXiv:2611.26157)
- ページ: wiki/sources/nariq-sub-3-bit-quantization-for-long-horizon-agentic-tasks.md
- 分野: 量子化・圧縮／エージェント・評価
- 切り分け: 3.0 bpw での開発段階の累積（Scalar GPTQ+GSQ → Trellis → 感度配分 → モデルトークン損失 → 第 2 配分 → 両側丸め → lm_head 帯域 → スケール・ノルム調整）、1 ビット禁止、出力層の帯域化、スケール調整データ。
- 結果 (agent KL, 低いほど良い): 0.0592 → 0.0186 → 0.0193 → 0.0110 → 0.0095 → 0.0077 → 0.0070 → 0.0068 (p.3, Figure 1)。2.0 bpw で 1 ビット割当 12 モジュールを 2 ビットへ上げると KL 7.2% 低下 (p.3)。汎用データのスケール調整で AIME 77.3% → 86.0%（2.0 bpw）(p.3)。
- 教訓: 符号化方式（trellis）の変更で KL が 3.2 倍下がり、以後の調整で追加 2.7 倍。調整データにコーディングだけでなく汎用データを混ぜると推論が改善する。感度配分の段はわずかに悪化（0.0186 → 0.0193）。
- 限界: 値は棒グラフのラベル。累積的な開発順序で、個別除去ではない。

## 61. QTIP (arXiv:2406.11235)
- ページ: wiki/sources/qtip-quantization-with-trellises-and-incoherence-processing.md
- 分野: 量子化・圧縮
- 切り分け: 軌跡サイズ L（8〜16）、ベクトル次元 V（1/2/4）。Llama 2 7B の 2 ビット、FT なし。
- 結果 (W2 / C4 PPL): QuIP# 8.22/11.0、L=8 7.83/10.3、L=10 7.49/9.67、L=12 6.97/9.21、L=16 6.83/8.92、L=16 Bitshift 3INST（コードブック 0Kb）6.82/8.96 (p.15, Table 10)。V: L=12 で V=1 6.97、V=2 7.09、V=4 7.55。L=16 で V=1 6.83、V=2 6.79、V=4 6.92 (p.15, Table 11)。
- 教訓: L を上げるほど品質が上がり、計算ベースのコード（3INST）はルックアップと同等の品質をコードブック 0Kb で得る。V を増やすと品質は下がるが L を大きくして取り戻せる。
- 限界: Llama 2 7B・2 ビットのみ。V の速度影響は実装依存で未測定（ページ記載）。

## 62. Merlin-Arthur プロトコル（幻覚の相互情報量上限） (arXiv:2512.11614)
- ページ: wiki/sources/bounding-hallucinations-merlin-arthur-protocols-for-mutual-information-bounds-in-language-models.md
- 分野: アライメント（幻覚抑制）／後学習
- 切り分け: 運用点 x、abstention 教師信号の有無、Skip reject 設定、トークン単位 vs 文単位マスキング、注意マスキング vs 文字列マスキング、ATMAN マスクの忠実度。
- 結果: Merlin/Arthur(M/A) は回答可能サンプルのみで、abstain サンプル約 40% を混ぜた標準学習に匹敵（FPR 10 vs 8、TNR 90 vs 92）(p.8, Figure 3)。トークン単位と文単位、注意マスキングと文字列マスキングは学習ダイナミクス・最終精度とも同様 (付録 H.4.3, H.4.4)。ATMAN マスクの全探索との重なりは 20% マスクで SQuAD 99%・HotpotQA 97% (付録 C, p.16-17)。Skip reject 設定の vanilla finetuning は soundness が特に低い (Figure 4, 5, 7)。
- 教訓: 実装の選択（マスクの粒度・方式）は結果をほぼ変えず、設計の核は敵対的プロトコルの学習信号にある（論文の主張）。
- 限界: 数値は図中心でページに転記された値は限られる。

## 63. MergeMix (arXiv:2601.17858)
- ページ: wiki/sources/mergemix-optimizing-mid-training-data-mixtures-via-learnable-model-merging.md
- 分野: LLM 事前学習（ミッドトレーニングのデータ配合）
- 切り分け: ページに「独立した ablation 節はない」と明記。代わりに、補間と配合学習の対応、動的 vs 静的、階層の効果の対照。
- 結果: 補間と配合学習の順位相関 Spearman 0.82（数学）・0.78（コード）(p.5, Figure 2)。12 配合での検証の総合 0.92、最小は言語 0.72 (p.7, Table 2)。階層（細粒度自動化）は一様配合 57.6 → 58.2 (p.8, Table 3)。動的 vs 静的の差は小さい (p.8, Figure 6b)。
- 教訓: モデルマージの補間が実配合学習の順位をおおむね予測できる（言語ドメインは弱い 0.72）。
- 限界: 要素除去の ablation は無く、階層の効果は +0.6 の小差。

## 64. ECHO (arXiv:2610.24766)
- ページ: wiki/sources/echo-efficient-causal-self-recursion-beyond-auxiliary-multi-token-prediction.md
- 分野: LLM 事前学習／アーキテクチャ／推論効率（MTP との比較）
- 切り分け: データ量（step 78k → 156k）、独立再実行（run1/run2）、ECHO-1 vs MTP-1（DeepSeek 型）。14 ベンチマーク平均。
- 結果: ECHO-1 の MTP-1 に対する平均リード: ベースライン run 0.52、再実行 0.78、156k で 0.50 (p.17, 付録 D)。カテゴリ別（ベースライン→再実行）: 推論 +0.57→+1.33、コード +1.35→+1.69、多肢選択 −0.52→+1.30 (p.17-18, Table 2)。同じ重みの 2 回の評価で 1 ベンチあたり 0.27 点違う（評価ノイズ）。
- 教訓: 平均 0.5〜0.8 点のリードは評価ノイズ（0.27 点/ベンチ）と run 間差に近く、多肢選択のように符号が反転するカテゴリがある。トークン予算を 2 倍にしてもリードは維持される。
- 限界: 再実行は 1 回（計 2 run）。差が小さく有意性検定の記述はページに無い。

## 65. Virtual Head Attention (VHA) (arXiv:2610.17959)
- ページ: wiki/sources/virtual-head-attention.md
- 分野: アーキテクチャ（注意機構・KV キャッシュ）／LLM 事前学習
- 切り分け: Premix のみ／Postmix のみ／両方（VHA）、活性化（Linear vs SiLU）、Postmix のランク r。1.7B と 4B、50B トークン、8 ベンチ平均。KV キャッシュは GQA-8 の 25%。
- 結果 (Avg): 1.7B: GQA 54.09、Premix only 53.31（−0.78）、Postmix only 53.95（−0.14）、VHA 54.50（+0.41）。4B: GQA 56.90、Premix only 56.62（−0.28）、Postmix only 57.22（+0.32）、VHA 57.71（+0.81）(p.8, Table 4)。SiLU 化は 1.7B で 53.67〜53.83 と一貫して悪化（Linear 54.50）。Postmix ランク r=4/32/128 で 54.50/54.24/54.15（学習損失は r 大で単調に下がるが下流は悪化）。
- 教訓: 2 つのモジュールは相補的で併用のみが両規模で最大利得。低ランク制約が暗黙の正則化として働く（論文の解釈）。
- 限界: 差は 0.4〜0.8 点規模で、シード数の記載はページに無い。4B では Postmix 単体でも GQA を上回る（規模で傾向が変わる）。

## 66. Attn-QAT (arXiv:2603.00040)
- ページ: wiki/sources/attn-qat-4-bit-attention-with-quantization-aware-training.md
- 分野: 量子化・圧縮／推論効率／画像・動画・3D・音声生成
- 切り分け: 外れ値緩和（K smoothing、P の 2 段量子化）の追加、backward 設計（高精度 O' の使用、P の fake quantization）。Wan 2.1 1.3B の VBench。
- 結果 (Overall Quality): Attn-QAT 0.8252、+SmoothK 0.8232、+Two-level quant P 0.8257、backward で低精度 O を使う（Exp.7）0.7185（学習不安定・勾配爆発）、backward で P の fake quant を外す（Exp.8）0.8254 (p.6-7, Table 2)。
- 教訓: QAT では外れ値緩和策がほぼ冗長で、backward に高精度 O' を使うことが安定性に必須。P の fake quantization は最終品質には影響しないが勾配が荒れる。
- 限界: ナイーブな FP4 基準線は勾配爆発で Table 2 から省かれ数値なし (p.7)。差の小さい項目は単一実行と思われる。

## 67. Kandinsky 6.0 (arXiv:2610.05608)
- ページ: wiki/sources/kandinsky-6-0-video-foundation-models-for-synchronized-video-and-audio-generation.md
- 分野: 画像・動画・3D・音声生成／後学習・RL／蒸留
- 切り分け: RL vs SFT（Pro、人手 SBS、3 設定）、蒸留版 vs 完全モデル。
- 結果: 発話中心 T2AV で音声映像同期は RL 優位 41% 対 SFT 優位 17% (p.51)。発話の誤り率（Whisper-large-v3、64 プロンプト×各 3 シード）Pro 0.235 → 0.124（−47%）、Lite 0.179 → 0.127（−29%）、いずれも p<10^-3 (p.25)。Harvard sentences（100 プロンプト）0.251 → 0.180、p=0.005。蒸留 vs 完全モデルは T2AV でほぼ全基準で同等、有意な個別差なし。
- 教訓: RL は報酬が測る軸（同期・発話）を大きく改善し、一般ドメインでは視覚品質も改善する。蒸留しても人手比較ではほぼ同等。
- 限界: 報酬モデルの 1 つ（Whisper-large-v3）が評価指標と重なる（論文が Harvard sentences で補強）。I2AV の棒の値は判読不能で未転記。

## 68. LATO-2 (arXiv:2607.10623)
- ページ: wiki/sources/lato-2-factorized-3d-mesh-generation-with-vertex-and-topology-flow.md
- 分野: 画像・動画・3D・音声生成
- 切り分け: V-VAE の構成（合成メッシュ学習・OffsetHead・VDF DownSample の除去）、T-Flow の幾何条件 c_g の除去。
- 結果 (V-VAE, CD(L1) / IOU): Full 0.0003/0.9603、w/o 合成メッシュ 0.0005/0.9034、w/o OffsetHead 0.0011/0.9603、w/o VDF DownSample 0.0034/0.8873 (p.12, Table 4)。T-Flow: Full CD(L1) 0.0596・|NC| 0.8341、w/o c_g 0.0601・0.8238 (p.13, Table 5)。
- 教訓: 高解像度の局所情報を保つ経路（VDF DownSample）が最大の寄与で、offset head は占有精度でなく表面精度に効く。幾何条件 c_g の寄与は小さい（CD 差 0.0005）。
- 限界: 決定論的トポロジ予測器との比較数値は Table 5 に含まれない。単一実行と思われる。

---

# 横断的な傾向と食い違い

分野内の比較は同一条件（モデル規模・データ）でないため、傾向は「複数の論文で似た向きの結果が出ている」程度の観察である。数値の出典は各節を参照。

## 共通する傾向
- 学習段階・後学習の寄与の大小: 初期段階（SFT・初期アライメント）の寄与が大きく、後段の追加は逓減する。SAGE-Med（SFT2 +0.19、SFT3 +0.57、RL +1.01、論文 04）、WebVibe（SFT で WVB 10.77 → 69.71、GRPO で +1.86、論文 25）、Nemotron 3 Ultra（MOPD ウォームアップと反復で上積み、論文 54）。
- 蒸留・報酬設計では「何を教師・報酬にするか」の組み合わせが効く: PreserveReward（Score-MSE で +27.50、2 教師併用でさらに +5〜6、論文 11）、顧客サポート RL（精度優位コア＋重み付きルーブリックで Halluc. 26.7 → 8.1、論文 20）、ConTra（R_len 除去が全規模で悪化、論文 19）、DriftWAM（ドリフトが最大、カーネルと正則化は組み合わせで相乗、論文 46）。
- 再構成・局所指標と下流・全体指標の乖離: Loop4D（再構成最良の VAE が生成で劣る、論文 33）、DeltaRAE（完全双方向トークナイザが rFVD 最良だが gFVD 最悪、論文 43）、Nemotron-Labs VisualCreation（PSNR 改善でも rFID は悪化、論文 57）、LayoutRecall（メモリ除去で PSNR 差は小さいが Back 差は大きい、論文 44）、SceneDesigner（領域損失の除去で FID/FVD は良化し姿勢精度は悪化、論文 10）。評価指標の選択が結論を左右する。
- 位置・空間情報の明示的付与が効く: Lost in the Grid（座標ルーラーで位置特定 23.3% → 75.4%、論文 35）、SPARC（対応バイアスで ATE 0.279 → 0.039、論文 39）、VivaWorld（3D ガイダンスで PSNR 約 +9、論文 48）、SceneDesigner（w/o Rel. が劣る、論文 10）、NaviGent（深度警告・視覚アンカー、論文 29）。
- 量子化では「最小限の設計が効き、追加の緩和策は冗長」: Attn-QAT（外れ値緩和は不要、論文 66）、GSQ（ブロック単位の再構成が主因、論文 58）、NARIQ（符号化方式の変更が最大、論文 60）、Any-Rate（符号化プレーンで 2 ビットの崩壊を防ぐ、論文 15）、QTIP（L を上げると品質向上、論文 61）。一方、設定によっては崩壊する（Nemotron 3 Ultra の 4.85 BPE × Four-Over-Six が 84.71、論文 54）。
- 注意・計算の取捨は「何を残すか」の選び方が決定的: PURA（重要度重み付けと転送が主因、論文 7）、EviStream（Temporal Coverage 除去が最大 −3.25、論文 5）、HAS（DPP が top-k に勝つ、論文 6）、ToRE（トークン適応次数で忠実度向上、論文 28）。
- 小規模・単一実行の限界が広く共通: ablation の多くは単一シード・単一ベンチ・小規模（SiT-B/2 の 200K iter〔論文 27〕、Open-Nav100 の 100 エピソード〔論文 29〕、6 エピソード〔論文 31〕）。差が 1 点未満のものは再現性の検証が無い。

## 論文間で食い違う、または条件で逆転する結果
- 時間情報の付加の効果: 画像構成への文字情報の付加は、VisualMontage で攻撃成功を下げ（画像のみ 72.11 > 混合 63.68 > キャプションのみ 41.58、論文 3）、Teaching Time では keep loss/pair loss の重みで一般性と時間感度が逆向きに動く（SSv2-T は Plain 63.2 が最高、論文 51）。「情報を足すと良くなる」は一般化できない。
- 圧縮・刈り込みの効果の符号がモデル・ベンチで異なる: EgoUseBench の視覚履歴圧縮は DeepSeek で +6.4（57.4 → 63.8）、Kimi で −6.4（42.6 → 36.2）（論文 9）。PURA の LLaVA-Video-7B ではベンチ別に上下しつつ平均のみ単調（論文 7）。
- 規模による傾向の変化: VHA は 4B で Postmix 単体が GQA を上回る（+0.32）が 1.7B では下回る（−0.14）（論文 65）。ConTra の R_rank は 2B で −0.1201、4B で −0.0025（論文 19）。EiT の優位は B −0.49 から H −0.07 に縮む（論文 38）。ZeroHero は WebShop で 5M → 10M が +7.2 pp、10M → 50M は +1.2 pp、Alfworld-Dialogue は非単調（論文 1）。
- 学習量・計算量の増加が改善しない例: SPE3DUP の DMD 延長は CD 29.1 → 46.9 に悪化（論文 36）、MeterRouter のエージェント数 6 は 4・5 以下の精度でコスト増（論文 22）、Riemannian 圧縮の T=400 と g=16 は逓減または非単調（論文 59）、SAGE-Med の SFT 後段の追加は小さい（論文 4）。
- 構成要素の「除去で改善」: VisualMontage の Caption Editor 除去で ASR +7.05（論文 3）、Nemotron 3 Ultra の複数ロールアウトは追加の利点なし（論文 54）、Attn-QAT の P fake quant 除去は最終品質不変（論文 66）。要素の価値が主指標の外（自然さ・安定性）にある可能性が示される。
- 複数のベンチマーク間での順位の入れ替わり: HAS で DPP+GC・DPP+LC が一部列で HAS を上回る（論文 6）、Loop4D の Full 微調整は再構成で上、生成で下（論文 33）、DriftWAM の 1v/2a は Clean で regularizer のみが最高（論文 46）。
- 評価ノイズが ablation 差に近い: ECHO の平均リード 0.50〜0.78 に対し同一重みの再評価で 0.27 点/ベンチ（論文 64）、PuzzlingBench のヒントなし問題のノイズフロアは +1.4 / −0.5（論文 21）、JetDiffusion の VBench Total 差は 0.03〜1.05（論文 50）。1 点前後の ablation 差の解釈には注意が必要。
- 同一論文内の表間不一致: VivaWorld の Table 3 と Table 1 の Ours が一致せず説明なし（論文 48）。Riemannian 圧縮で同一構成の値が Table 2/14/16 で 15.45/15.51/15.53（論文 59）。Nemotron 3.5 の精度回復 99.62% と 99.52% の集計差（論文 53）。
