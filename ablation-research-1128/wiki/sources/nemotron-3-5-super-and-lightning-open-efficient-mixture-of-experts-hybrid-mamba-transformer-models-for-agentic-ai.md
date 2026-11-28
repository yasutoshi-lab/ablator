---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Nemotron_3_5_Super_and_Lightning_Open_Efficient_Mixture_of_Experts_Hybrid_Mamba_Transformer_Models_for_Agentic_AI.pdf
sidecar: raw/papers/Nemotron_3_5_Super_and_Lightning_Open_Efficient_Mixture_of_Experts_Hybrid_Mamba_Transformer_Models_for_Agentic_AI.md
tags: [paper, llm, mixture-of-experts, mamba, hybrid-architecture, vlm, distillation, post-training, rlvr, rlhf, mopd, speculative-decoding, mtp, quantization, nvfp4, agentic, long-context]
confidence: high
---

# Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI

## Citation

- **タイトル**: Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI
- **著者**: [[wiki/entities/nvidia|NVIDIA]]（個人著者ではなく Contributors として多数の貢献者を列挙。p.54–p.56）
- **発表**: 2026-10（arXiv ID 2610.38095 から。tech report）
- **arXiv**: 2610.38095
- **URL**: https://arxiv.org/abs/2610.38095
- **取り込み方式の注記**: OCR はレイアウトモード（GLM-OCR + PP-DocLayoutV3、79 ページ）。要直読のページ（p.8、p.35、p.44、p.45、p.53、p.66）は PDF 原本の画像と pdftotext の突き合わせで確認し、図の値（p.8 Figure 3、p.44 Figure 10、p.45 Figure 11、p.66 Figure 12）は原本から転記した。OCR が表の外へ落とした値（p.43 Table 23 の最終 2 行、p.38/p.39 Table 16/17 の最終行）は原本テキストまたは本文との整合で補い、補った旨を該当箇所に記載した。参考文献（p.57–p.65）と Contributors（p.54–p.56）は研究内容でないため読み飛ばしている。
- **HF モデルとの関係**: 本文中に nvidia/Nemotron-Labs-Image-30B-A3B への言及は確認できなかった。本論文が扱うのは Nemotron 3.5 Super（120B-A12B・VL）と Lightning（30B-A3B・text）で、LLM Radar が trending として拾った画像系モデルの tech report かどうかは本文から確認できない。

## Summary

NVIDIA が公開した、MoE ハイブリッド Mamba-Transformer の 2 モデル。Super は総 120B・活性 12B のマルチモーダル（VL）、Lightning は総 30B・活性 3B の text モデル（p.1）。Super は Nemotron 3 Super、Lightning は Nano 3 Base から初期化し、上位の Nemotron 3 Ultra Base / Super 3 Base を教師に各 1 兆トークン蒸留、Super にはさらに Indic 継続事前学習（10B トークン混合、5 つの Indic ベンチで +4.98〜+9.82 pt）とエージェント型ソフトウェア工学 mid-training（65.4B トークン）を加える（p.2, p.8, p.10）。post-training は SFT（text-only の基盤を VLM 化）→ RLVR/RLHF → 専門教師（エージェント・推論・動画・ビジョンツール・アラインメント）→ MOPD（2 段階の多教師オンポリシー蒸留）で、Super は SWE-bench Pro 51.78%（Nemotron 3 Ultra の 49.66% を、活性パラメータ約 4.6 分の 1 で上回る）、並列エージェント + 自己検証で [[wiki/entities/terminal-bench|Terminal-Bench]] 2.1 を 62.7% → 71.9% にした（p.3, p.23, p.28）。ただし同じ評価表では Qwen3.8 Flash-Next・GLM-5.3 Flash・DS-V4 Flash-0731 などに SWE-bench Pro・Terminal-Bench 2.1 で届かない（p.23, Table 10）。推論側は MTP boosting で受理長 4.287 → 4.718（貪欲）、3.787 → 4.612（確率的ドラフト）、NVFP4 で BF16 比の中央値精度回復 99.62%（36 ベンチマーク）、GB200 で 20 ターン proxy ワークロード下に Qwen3.8 Flash-Next の約 1.90 倍・[[wiki/entities/qwen3-5|Qwen3.5]] 122B-A10B の約 2.34 倍のスループットを得る（p.3, p.21, p.43, p.45）。効率面の図（Figure 7）では、SWE-bench Pro を完走する合計 GPU 時間（B200 4 基、2,193 タスク）が Super 8.3 GPU-h に対し Qwen-3.8-125B-A6B-L51B 37.1・DeepSeek V4 Flash 0731 40.4・Inkling Small 98.9 で、筆者計算では Super の約 4.5〜11.9 倍だが、精度は Super の 51.3% が 4 モデル中で最低である（p.27, Figure 7）。付録には、FP4 量子化が終了判断（stop か continue か）を揺らして冗長化・暴走ループを悪化させる分析と、ベンチマーク除染パイプラインの詳細がある（p.68–p.79）。

## Key claims

### 何が新しいか（核心）

論文自身が前面に出す点（p.1–p.3）は、モデル性能の単一の新規性ではなく、事前学習・post-training・量子化・推論を一体で最適化したレシピの公開にある。論文の記述から整理する。

1. **蒸留中心の事前学習**: Super は Ultra 3 Base、Lightning は Super 3 Base を教師にそれぞれ 1 兆トークン蒸留する（Super は Skew Reverse KL、Lightning は forward KL + CE を 0.9/0.1）。MTP ヘッドを 2 本から再帰共有の 1 本へ統合し、100B トークンのウォームアップと hidden-state mixing で深いドラフトの受理率を保つ（p.2, p.4, p.5）。
2. **Indic 継続事前学習と合成データ基盤**: 22 言語・34 の言語/文字構成・約 2.83 兆出力トークンの合成コーパス（Nemotron-Pretraining-Indic-v1）を Gemma-4-31B-it の翻訳・品質評価・書き直しで生成し、Super の 100B トークン継続学習に 10% 混ぜた（p.5, p.6）。
3. **エージェント型ソフトウェア工学 mid-training**: Issue-PR 41%・リポジトリ 20%・エージェントトレース 10% などの自然データを 256K 文脈で 65.4B トークン学習し、単一ハーネス（OpenHands）の指標ではなく、他 5 ハーネス間の頑健性（SWE-bench Verified 平均 +8.6 pt、Terminal-Bench 2.1 平均 +6.8 pt）に効くことを示した（p.9, p.10）。
4. **text-only 基盤の VLM 化と多教師 post-training**: 2 段階 SFT、エージェント・推論・動画・ビジョンツール・アラインメントの専門教師、それらを 2 段階の MOPD（proximal-teacher による平滑化を stage 2 に導入）で統合する（p.13–p.20）。
5. **推論時スケーリング**: 同一チェックポイントを検証器に使う LLM-as-a-Verifier（LAV）による並列エージェント + 自己検証で、追加学習なしに Terminal-Bench 2.1・DeepSWE・BrowseComp を +8.3〜+9.9 pt（p.28）。
6. **量子化と推論スタック**: NVFP4 の PTQ + QAD（200 イテレーション）、MTP と lm_head の量子化、ReplaySSM（checkpointing replay）、Mamba チェックポイントの低コスト化、Vera Rubin での分離サービング、並列ドラフタ LiLiCorr（p.31–p.54）。
7. **量子化の失敗機構の分析（付録 B）**: FP4 エキスパート重みが stop/continue 判断を揺らして暴走ループと冗長化を招く点、attention スコア希釈が MRCR-128k の disambiguation だけを劣化させる点、lm_head は FP8 以上にすべき点（p.68–p.75）。
8. **ベンチマーク除染**: 30 ベンチマークに対し、n-gram・埋め込み・LLM ジャッジの 3 段で post-training データを検査し 20,671 サンプルを除去した（p.28–p.30, p.75–p.79）。

### 手法

以下、論文の章立て（§2 事前学習・中間学習、§3 Post-training、§4 量子化、§5 推論、付録 A–C）の順に、手順・設定・その場で得られる結果の表をまとめる。個別の結果表（Table 1〜43）は該当節に置いた。

#### §2 事前学習・中間学習（p.4–p.12）

##### 2.1 Multi-Token Prediction（MTP）（p.4）

- 両モデルは MTP ヘッドを内蔵する[[wiki/concepts/speculative-decoding|投機的デコーディング]]対応で、Nemotron 3 Super の「再帰的に共有された MTP」形式を採る。ヘッドがバックボーンの隠れ状態から複数の将来トークンを予測し、1 回の順伝播で候補を棄却サンプリング（rejection sampling）または完全一致で検証する（p.4）。
- **Super の初期化**: Nemotron 3 Super Base（長文脈拡張前）が持つ 2 本の非共有 MTP ヘッドのうち、最初のヘッドだけから単一の再帰共有ヘッドを初期化し、2 本目は捨てる（p.4）。
- **Lightning の初期化**: Nemotron 3 Super Base の MTP ヘッドから初期化する。まず latent MoE の射影を各エキスパートの up/down 射影行列へ融合し、隠れ次元を 4096 → 2688、MoE 中間次元を 2688 → 1856、ルーティングエキスパート数を 512 → 128 に刈り込んで Lightning に合わせる（p.4）。
- **MTP ウォームアップ**: バックボーンを凍結し MTP ヘッドのみを 100B トークン学習する。Lightning は標準の 2 ステップ再帰 MTP 学習を適用した。標準学習では再帰ステップ k が前ステップの正解隠れ状態系列を条件にするのに対し、推論時のドラフトは「バックボーン由来の隠れ状態と、先行 MTP ステップが生成した合成状態」の混合を条件にするため、ドラフト深さとともに受理率が落ちる学習・推論の条件不一致が生じる（p.4）。
- Super ではこれを緩和するため、NVIDIA (2026c) に類似の hidden-state mixing を採用した。学習ステップ k の入力隠れ状態を、直前ステップ k−1 だけでなく先行 MTP ステップ 1..k−1 が生成した状態系列からサンプリングする。多ステップのシミュレーションを要するテスト時学習（TTT）の計算量なしに、深いドラフトステップへの頑健性を高めるという（p.4）。

##### 2.2 蒸留（p.5）

- Super 3.5 Base は Super 3 Base から、Lightning 3.5 Base は Nano 3 Base から初期化し、それぞれ 1 兆トークン蒸留した（p.5）。
- **Lightning 3.5 Base**: 教師は Super 3 Base。Ultra 3 の Phase 2 データ 1 兆トークン上で教師の top-128 ロジットを使い、順方向 KL に、top-128 外の残余確率質量を受ける追加の sink トークンを加えた。稀なトークンにも信号を与えるため KL と CE を重み 0.9 / 0.1 で併用した。初期値からの早期ドリフトを抑えるため、学習率は Nano 3 Base の最小値（10^-5）から始め、200B トークンかけて 10^-4（Nano 3 Base のピーク学習率の 10%）まで緩やかに上げ、残り 800B トークンで 10^-5 まで線形減衰させた。それ以外のハイパラは Nano 3 Base と同じで、追加した MTP 層のみ異なる。MTP 損失スケーリング係数は 0.1（p.5）。
- **Super 3.5 Base**: 同じ蒸留レシピで、教師は Ultra 3 Base、損失は Skew Reverse KL（Ko et al., 2024、α=0.1）。MoE シーケンス負荷分散損失の係数は Lightning の 10^-4 に対し 10^-5 と小さくした。学習率は Super 3 Base の値をアンカーに同じ決め方で、最小 4.5×10^-6・最大 4.5×10^-5（p.5）。

##### 2.3 Indic 継続事前学習（p.5–p.9）

- **動機**: 自然な Indic テキストは言語・文字種・主題によって希少で偏りがあるため、精選した英語文書（主に Nemotron-CC。一般 Web・教育・数学・STEM・QA）を Indic 言語へ翻訳して補う。元文書を残すことで、生成文が意味・構造を保っているか確認できる（p.5）。
- **規模**: 22 の Indian languages を対象に、優先 12 言語はネイティブ文字とローマ字化の両方、追加 10 言語（低リソース）はネイティブ文字のみ。Nemotron-Pretraining-Indic-v1 は 34 の言語・文字構成にわたり合計約 2.83 兆トークン（Gemma-4 トークナイザで計数）。優先 12 言語で約 2.50 兆（うちローマ字化 224.6B）、追加 10 言語で約 327B（p.5）。Super の Indic CPT で使った量よりはるかに多く作成しており、広いコーパスを公開予定とする（p.5）。

Table 1 | 言語・文字種別の入出力トークン数（単位 B、Gemma-4 トークナイザ）。入力は構成間で重複し得るため一意なソース量ではない。出力のみのコーパス総計は 2,825.6B（約 2.83T）で、Super の学習トークン数ではない。追加 10 言語はネイティブ文字のみ（p.6, Table 1）。

| 優先言語 | Native 入力 | Native 出力 | Romanized 入力 | Romanized 出力 |
|---|---|---|---|---|
| Bengali | 114.0 | 138.9 | 12.2 | 19.0 |
| Gujarati | 115.5 | 196.4 | 12.0 | 17.2 |
| Hindi | 118.1 | 149.3 | 12.8 | 18.4 |
| Kannada | 103.5 | 180.5 | 11.3 | 19.1 |
| Malayalam | 108.9 | 183.5 | 11.4 | 19.3 |
| Marathi | 114.4 | 152.8 | 11.6 | 17.6 |
| Nepali | 118.0 | 171.3 | 12.4 | 19.7 |
| Odia | 109.3 | 320.1 | 12.2 | 19.0 |
| Punjabi | 112.3 | 262.6 | 12.0 | 17.6 |
| Tamil | 110.5 | 157.5 | 10.9 | 20.0 |
| Telugu | 115.3 | 192.4 | 12.2 | 18.8 |
| Urdu | 117.8 | 168.5 | 12.8 | 18.9 |
| Subtotal | 1,357.6 | 2,273.8 | 143.8 | 224.6 |

| 追加言語 | Native 入力 | Native 出力 |
|---|---|---|
| Assamese | 16.3 | 31.1 |
| Bodo | 8.6 | 18.7 |
| Dogri | 23.4 | 39.9 |
| Kashmiri | 11.4 | 33.1 |
| Konkani | 16.7 | 28.9 |
| Maithili | 20.0 | 31.3 |
| Manipuri | 6.6 | 50.1 |
| Sanskrit | 12.6 | 22.8 |
| Santali | 8.3 | 40.8 |
| Sindhi | 14.6 | 30.5 |
| Subtotal | 138.5 | 327.2 |

（各小計と出力総計 2,825.6B = 2,273.8 + 224.6 + 327.2 は再計算で一致を確認した。）

- **合成データパイプライン（優先 12 言語、4 段、Figure 2）**: NeMo Data Designer で実装。Gemma-4-31B-it（翻訳モデル比較で選定）が翻訳・品質評価・書き直しを担う。ソースは Gemma-4 トークン 4,096 未満の文書で、分割せず全文を、事実・数式・コード・書式を保つプロンプトで翻訳する。次に同モデルが原文と照合して 0〜100 の品質スコアを付け、75 以上を採用する。75 未満は原文と特定した誤りを使って書き直し、再チェックに通ったものだけ残す。採用した翻訳は原文と品質メタデータを保持する。同一モデルが翻訳と判定を兼ねるため自己の翻訳に有利になり得る点を論文は認めている。ローマ字化はネイティブ文字から同モデル・文字種別プロンプト・品質チェックで行う。サンプルによる人手レビューでプロンプトとチェックを改善するが全文書はカバーしない（p.6, p.7, Figure 2）。
- 追加 10 言語は翻訳に Bodhan-MT、品質評価に Gemma4-31B-it を使い、言語別の受理閾値を用いる。重なりウィンドウは長い Santali 文書のみに使い、Manipuri の翻訳はベンガル文字から Meitei Mayek に変換する（p.6）。
- **効率化**: 翻訳と品質チェックを並行実行できるようスケジューリングを改善し、投機的デコーディング・FP8 重み・[[wiki/concepts/flash-attention|FlashAttention]] により、英語入力 100 万トークンあたりの翻訳コストの中央値を 0.835 から 0.335 GPU 時間へ約 60% 削減した（1 GPU 時間あたり処理トークン 2.49 倍相当）。比較は同一の 12 言語ベンチマーク（言語あたり約 46.8M 入力トークン）。削減は翻訳のみで、品質チェックと書き直しは別途コストがかかる（p.6）。
- **Super の Indic CPT への投入**: 名目 100B トークン予算のうち 10%（10B）を選別した合成テキストと自然 Indic テキストに割り当て、残り 90%（90B）は先行学習ミクスチャの相対比率を維持する。これらは設定上のサンプリング割当で、ソース別の実測トークン数や一意トークン数ではない。10% という比率は、別途実施した 200B トークンの Lightning ミクスチャアブレーション（Table 3）を参考に、実用的な割当として選んだ。10% で既に大きな改善があり、比率を上げるとさらに改善するが増分は小さくなる（p.6, p.7）。
- **評価**: MILU と、人手検証済み Indic 翻訳版の MMLU-Pro・ARC-Challenge・ARC-Easy・GSM8K で Indic の知識・推論・数学を評価する。MILU は対応 10 言語、GSM8K は評価がサービング文脈長を超えるため Odia を除く（p.7）。

Table 2 | Super の Indic ベンチマーク（Indic CPT 前後）。スコアは %、括弧内は言語数。変化は丸め前のスコアから算出（p.8, Table 2。PDF 原本の pdftotext と照合済み）。

| チェックポイント | MILU(10) | Indic MMLU-Pro(12) | Indic ARC-C(12) | Indic ARC-E(12) | Indic GSM8K strict(11) |
|---|---|---|---|---|---|
| Indic CPT 前（蒸留済み） | 72.48 | 51.83 | 84.17 | 90.73 | 72.67 |
| Indic CPT 後 | 77.90 | 56.81 | 92.83 | 96.77 | 82.49 |
| 変化（pp） | +5.42 | +4.98 | +8.66 | +6.04 | +9.82 |

（再計算: 77.90−72.48=5.42、56.81−51.83=4.98、92.83−84.17=8.66、96.77−90.73=6.04、82.49−72.67=9.82 で一致。）

- この結果は継続事前学習ステージ全体の効果であり、合成テキストと自然テキストの寄与は切り分けていない。後段の mid-training チェックポイントは Indic ベンチマークの改善をほぼ保持する（p.7, p.8）。
- 12 言語の IGB/FLORES 翻訳も改善し、英語→Indic の chrF++ は 35.43 → 47.47、Indic→英語は 58.75 → 64.30（p.7）。広い英語ベンチマーク群でも、評価したカテゴリで回帰は見られなかった（p.8）。
- Figure 3（p.8）: Nemotron 3 Super と 3.5 Super を、より広い Indic タスクと言語品質で比較。6 つのタスク指標のうち 5 つ、IndiVibe（preliminary な条件付き平均選好スコア。直接の勝率ではない）の 4 次元すべてで 3.5 Super が上回る。図中の変化量ラベル（pdftotext）: タスクは MILU 1.5 +7.63、GPQA +11.66、MATH500 +4.65、MBPP +3.28、WMT24++ +13.69（chrF 点）、IFEval 1.5 −2.04。IndiVibe は Usefulness +23.7、Fluency +25.6、Language and script fidelity +22.3、Appropriate verbosity +21.0。ラベルと指標の対応は PDF 原本のページ画像で確認した。棒の絶対値は読んでいない（p.8, Figure 3）。

Table 3 | Lightning 3.5 の研究用アブレーション（各 200B トークン予算）。平均は MILU・MMLU-Pro・ARC-Challenge・GSM8K の 4 指標。基準チェックポイントは参考で、固定予算の比較は 3 つのアブレーション実行間（p.9, Table 3）。

| チェックポイント | Indic 比率 | 4 指標平均 |
|---|---|---|
| Base 参考 | - | 45.5 |
| ミクスチャアブレーション | 10% | 63.1 |
| ミクスチャアブレーション | 20% | 64.6 |
| ミクスチャアブレーション | 30% | 65.6 |

- これらはリリース版 Lightning 3.5（Indic CPT を含まない）とは別の研究実験。平均は Indic 比率とともに増え 30% が最高だが、Super の最適比率を示すものではない。言語別結果・ミクスチャ設定・英語保持の分析は companion report（Scaling Synthetic Pre-training Data and Evaluation for Indic LLMs）で出る予定。合成コーパス全体、生成パイプラインのオープンソース化、AI4Bharat と共同の人手検証済み Indic 評価スイートも公開予定（p.8, p.9）。

##### 2.4 長文脈（p.9）

- Nemotron 3 シリーズ同様、事前学習の最後に長文脈フェーズ（LC-Phase）を置き、1M トークン文脈での継続事前学習（CPT）を行う。
- **Lightning 3.5**: 学習率は定数 1×10^-5。8 方向の context parallel・8 方向の tensor parallel・8 方向の expert parallel・2 方向の pipeline parallel で GB200 GPU 上で学習。
- **Super 3.5**: 学習率は定数 4.5×10^-6。16 方向 context parallel・8 方向 tensor parallel・64 方向 expert parallel で GB300 GPU 上で学習。
- データブレンドは Nemotron 3 Ultra と同じ。LC-Phase の学習量は Lightning 21B、Super 35B トークン。
- Super 3.5 では 256K 文脈の mid-training の後に RULER-1M が 79.9 から 33.5 に低下したため、同じレシピで 9B トークンの短い長文脈回復フェーズを追加し、RULER を 81.0 に回復させた（p.9）。

##### 2.5 中間学習（mid-training）（p.9–p.10）

- 長文脈フェーズの後にエージェント型ソフトウェアエンジニアリング向け mid-training を入れる（Super のみ。Lightning 3.5 は mid-training なし）。理由: 事前学習は短文脈でエージェント的相互作用をほぼ見ない。リポジトリ全体・issue 付き PR・コミット履歴・ビルドログなどの自然データは長すぎて事前学習に入りにくい。SFT は大半が合成データで、SFT を極端に長くすると後段の RL の伸びが減り得る。mid-training はその中間として、自然なソフトウェア工学データを長文脈で、エージェントトレースを少量混ぜて学習し、振る舞いの形成は post-training に任せる。各データ源の構築・フィルタ・アブレーションの詳細は Singhal et al. (2026) に委ねている（p.9）。
- 大半は自然データをチャットテンプレートなしの元形式で使う。エージェントトレースだけが SFT 型データで、ブレンドの小さい割合に留め、ツール応答は損失マスクし、モデル自身のターンだけを学習する。全ソースは SWE-bench と Terminal-Bench に対して汚染除去済みで、秘密情報を除去してある（p.9）。

Table 4 | Nemotron 3.5 Super の mid-training ブレンド（学習トークンに対する割合）（p.10, Table 4）。

| データソース | 説明 | 割合 |
|---|---|---|
| Issue-PR | リポジトリ文脈つき GitHub issue とマージ済みパッチ | 41% |
| Repositories | 相互 import するファイルを近接配置したリポジトリ全体 | 20% |
| Agentic traces | 多数のエージェントスキャフォールドの軌跡（ツール応答は損失マスク） | 10% |
| Commit diffs | 複数ファイルのコミットとファイル単位の編集履歴 | 3% |
| Build and CI logs | 生のビルド・CI ログ | 1% |
| Pretraining replay | Phase-2 事前学習ブレンド | 20% |
| Long-context data | 長文脈フェーズのデータ | 5% |

（合計 41+20+10+3+1+20+5 = 100%。）

- 長文脈チェックポイントを 256K の系列長で 65.4B トークン mid-train。学習率はリセットして線形ウォームアップし、最大 1×10^-5（最終事前学習の学習率の約 2 倍）に達した後は一定で保持。256K 学習で RULER-1M が下がったため、約 9B トークンの長文脈回復を続けた（p.10）。
- **効果の測定**: ベースと mid-trained の両チェックポイントに同一の SFT を行って比較した。SFT は約 33B トークン（2K ステップ）の実験用エージェント型ブレンドで、§3 のものとは別だが、完全な post-training 後の出来を予測する信頼できる信号だったと述べる。DeepSWE（最も難しい長期タスクのベンチマーク）で pass@1 が 6.4 → 10.4、BrowseComp は僅かに改善。SWE-bench Verified・Multilingual・Pro（OpenHands）は run 間のばらつき（約 1 pt）の範囲内。大きな効果はエージェントハーネス間の頑健性にあり、標準評価用の OpenHands ではベースが既に高く変化は小さいが、他の 5 ハーネスでは mid-trained が全ハーネスで上回り、SWE-bench Verified で平均 +8.6 pt、Terminal-Bench 2.1 で平均 +6.8 pt。ベースが最も弱い Codex で最大の改善（p.10）。

Table 5 | mid-training の効果。同一の実験的 33B トークン（2K ステップ）SFT 後の pass@1（%）。SWE-bench Multilingual と Pro は OpenHands、DeepSWE は 4 回平均。OpenHands の結果は他のハーネスとは別の評価に由来する（p.10, Table 5）。

| ベンチマーク | Base | Mid-trained | 差 |
|---|---|---|---|
| SWE-bench Multilingual | 65.9 | 65.6 | −0.3 |
| SWE-bench Pro | 52.1 | 51.7 | −0.4 |
| DeepSWE | 6.4 | 10.4 | +4.0 |
| BrowseComp (subset) | 64.2 | 65.0 | +0.8 |
| SWE-bench Verified: OpenHands | 71.3 | 71.9 | +0.6 |
| SWE-bench Verified: Pi | 57.4 | 67.8 | +10.4 |
| SWE-bench Verified: OpenCode | 54.4 | 65.8 | +11.4 |
| SWE-bench Verified: Hermes | 59.8 | 63.2 | +3.4 |
| SWE-bench Verified: Codex | 48.4 | 61.8 | +13.4 |
| SWE-bench Verified: Claude Code | 53.8 | 58.0 | +4.2 |
| Terminal-Bench 2.1: Pi | 30.3 | 35.2 | +4.9 |
| Terminal-Bench 2.1: OpenCode | 35.2 | 38.2 | +3.0 |
| Terminal-Bench 2.1: Hermes | 44.2 | 53.9 | +9.7 |
| Terminal-Bench 2.1: Codex | 27.0 | 39.7 | +12.7 |
| Terminal-Bench 2.1: Claude Code | 39.7 | 43.5 | +3.8 |

（差の列は筆者が再計算。OpenHands を除く 5 ハーネスの平均差: SWE-bench Verified は (10.4+11.4+3.4+13.4+4.2)/5 = 8.56 ≒ +8.6、Terminal-Bench 2.1 は (4.9+3.0+9.7+12.7+3.8)/5 = 6.82 ≒ +6.8 で本文と一致。）

##### 2.6 ベースモデル評価（p.11–p.12）

評価は NeMo Evaluator SDK と NVIDIA の LM Evaluation Harness コンテナで実施（特記なき限り）。サンプリング型のコード・数学ベンチマークは、プロンプトあたり 32 生成から pass@1 を推定（p.11）。

Table 6 | ベースモデル評価結果（Nemotron 3.5 Super 120B-A12B Base と Lightning 3.5 30B-A3B Base）（p.11, Table 6）。

| タスク | 指標 | Super | Lightning |
|---|---|---|---|
| MMLU | exact match | 84.14 | 78.63 |
| MMLU-Pro | exact match, TigerLab extract | 76.25 | 67.50 |
| AGIEval-En | CoT exact match, custom extract | 75.65 | 68.62 |
| SuperGPQA | CoT | 47.65 | 33.21 |
| GPQA Diamond | 5-shot, CoT exact match | 66.16 | 33.33 |
| GSM8K | 8-shot, CoT exact match | 91.74 | 91.74 |
| Minerva MATH | exact match | 87.66 | 83.10 |
| MATH-500 | 4-shot, sampled pass@1, n=32 | 81.56 | 79.53 |
| HumanEval | sampled pass@1, n=32, EvalPlus sanitized | 81.31 | 76.91 |
| MBPP-Sanitized | 3-shot, sampled pass@1, n=32, EvalPlus sanitized | 79.06 | 76.98 |
| LiveCodeBench CodeGen | pass@1 | 47.61 | 29.77 |
| BigCodeBench Complete | greedy | 48.42 | 50.09 |
| BigCodeBench Instruct | greedy | 49.39 | 51.75 |
| CommonsenseQA | 7-shot, acc | 85.26 | 81.08 |
| ARC-Challenge | 25-shot, acc_norm | 95.99 | 93.17 |
| HellaSwag | 10-shot, acc_norm | 88.96 | 85.25 |
| OpenBookQA | 0-shot, acc_norm | 48.80 | 47.80 |
| PIQA | 0-shot, acc_norm | 85.09 | 85.09 |
| TruthfulQA MC2 | 0-shot, acc | 71.18 | 55.53 |
| WinoGrande | 5-shot, acc | 79.08 | 78.06 |
| SocialIQA | 0-shot, acc | 49.03 | 47.80 |
| RACE | 0-shot, acc | 91.39 | 87.85 |
| Global MMLU | 8 言語平均 | 86.56 | 75.09 |
| MGSM | 8-shot, native CoT, 6 言語平均 | 87.53 | 82.27 |

- 評価設定（p.12）: 一般知識は MMLU・MMLU-Pro・AGIEval-En・SuperGPQA・GPQA Diamond（GPQA Diamond は 5-shot CoT）。数学は GSM8K（8-shot CoT exact match）・Minerva MATH・MATH-500（4-shot、32 生成の pass@1）。コードは HumanEval（0-shot）・MBPP-Sanitized（3-shot、EvalPlus 版）・LiveCodeBench CodeGen・BigCodeBench の Complete/Instruct。常識は CommonsenseQA・ARC-Challenge・HellaSwag・OpenBookQA・PIQA・TruthfulQA MC2・WinoGrande・SocialIQA。読解は RACE（0-shot）。多言語は Global MMLU（独・西・仏・伊・日・韓・葡・中の 8 言語平均）と MGSM（西・独・仏・中・日・露の 6 言語、8-shot native CoT、exact match 平均）。
- Table 6 の脚注には「ダッシュは該当結果なし」とあるが、本表に空欄は無かった。

#### §3 Post-training（p.12–p.26）

全体像（Figure 4、p.13）: Super の post-training は Nemotron 3 Ultra に近く、SFT → RLVR → 専門教師モデル学習 → MOPD（Multi-Teacher On-Policy Distillation）の順。教師モデルは共有トランクから SFT と RL ステージを経て別々の能力に特化し、最後に MOPD で 1 つの生徒モデルへ統合する。Lightning は text-only SFT と RLVR のみの軽量パイプラインで MOPD なし（p.13, p.19）。

##### 3.1 SFT（p.13–p.16）

- Super は VLM、Lightning は text-only モデルとして学習する。Super のベースは text-only で事前学習されているため、SFT で大量の視覚データとエージェント・推論テキストを導入する。ビジョンプロジェクタのウォームアップ後、「視覚とテキストの能力を同時に学ぶのは難しい」ため 2 段階 SFT とする。第 1 段は視覚・推論・チャット・長文脈・安全性・エージェントの一般ミクスチャ、第 2 段は第 1 段で十分に学べなかった能力を補強するためブレンド構成を変えた小規模な SFT。Lightning は text-only データで単一段階（p.13）。
- **視覚データ**: Nemotron 3 Nano Omni の学習コーパス（チャート・表・OCR・複数ページ文書・visual grounding・GUI・動画理解、数学・科学・空間・時間の視覚推論、多言語は文書と OCR に集中）を使用。Qwen3.5 などのオープンモデルで新規にキュレートしたデータを加え、チャート理解・grounded perception・multi-hop 推論・GUI/Web ナビゲーション・マルチモーダルコーディングを強化した。推論トレースを「視覚的根拠に結びついた簡潔なステップの明示的な列」に整理すると、体系的な計画と視覚入力に対する反復検証を学べると観察した。曖昧・視覚的根拠のない質問、不完全な推論、ハルシネーションされたラベル・値、視覚・数値解釈の誤り、過剰な反復、非生産的な自己訂正を自動品質チェックで除去する（Figure 5）。チャート理解の実装は NeMo Data Designer のレシピと開発ノートとして公開（p.13, p.14）。
- **エージェント的視覚データ**: 視覚ツール使用はエージェントの基本能力。[[wiki/entities/kimi-k2-6|Kimi K2.6]] と K3 で、高解像度画像に対する crop・rotate・zoom・flip などの画像ツール操作に焦点を当てたデータを生成。動画理解は、既存の動画 QA ペアから Kimi K2.6 が実行可能な SpatialClaw デモを生成し、生徒に「視覚的証拠を集め・ツールを使い・観測を解釈してから答える」ことを教える。ソースプールは属性知覚・時間理解・物体推論・OCR・計数・動画概要。各アシスタント行動は Purpose・Reasoning・Next Goal・実行可能な Python Code を含み、永続カーネルで実行されて実行フィードバックと視覚観測が返る。エージェントはフレームの検査、選択フレームへの別 VQA 呼び出し、SAM3 によるセグメンテーション、シーン幾何の再構成を行い、ReturnAnswer で終了する。正常終了し、答えが参照と一致し、必要ツールが成功した軌跡のみを残す（構造化回答は正準照合、自由記述は同一教師・text-only の等価性判定で確信度 ≥0.90）。さらに不正な行動・実行失敗・表示予算超過・成功した grounded action を欠く軌跡を除外する。最終コーパスは 14,169 軌跡・81,366 アシスタント行動（p.14）。
- Table 7 は SpatialClaw ハーネスでの効果。ベースラインはエージェント的視覚学習なし。Δ は Ours − Baseline（p.15, Table 7）。

| タスク | Baseline | Ours | Δ |
|---|---|---|---|
| (単一画像の空間推論) ERQA | 49.2 | 57.5 | +8.3 |
| Omni3D | 48.6 | 53.4 | +4.8 |
| OmniSpatial | 52.7 | 58.6 | +5.9 |
| SPBench | 60.1 | 63.8 | +3.7 |
| (複数視点の空間推論) MindCube | 55.7 | 62.2 | +6.5 |
| MMSI | 39.3 | 43.1 | +3.8 |
| SPAR-Bench | 53.9 | 64.2 | +10.3 |
| (一般空間推論) BLINK | 69.1 | 71.3 | +2.2 |
| SpatialTree | 47.7 | 58.1 | +10.4 |
| ViewSpatial | 50.7 | 52.0 | +1.3 |
| (動画の空間・4D 推論) MMSI-Video | 32.3 | 34.5 | +2.2 |
| OSI-Bench | 30.3 | 30.6 | +0.3 |
| PAI-Bench | 57.6 | 63.8 | +6.2 |
| VSI-Bench-U | 40.7 | 48.1 | +7.4 |
| VSTI-Bench | 65.4 | 67.3 | +1.9 |
| DSI-Bench | 55.9 | 61.4 | +5.5 |
| (一般動画理解) CV-Bench | 68.0 | 69.6 | +1.6 |
| PercepComp | 39.1 | 39.4 | +0.3 |
| Video-MME | 73.5 | 74.4 | +0.9 |
| Video-MME-v2 | 20.9 | 22.2 | +1.3 |
| Average | 50.5 | 54.8 | +4.3 |

（Average は 20 タスクの単純平均を再計算し、Baseline 50.535、Ours 54.775 で表の値と一致した。）

- **推論データ**: Nemotron Ultra と同じ推論問題セット（数学・STEM コーディング・数学証明）を使用。数学と STEM は教師を [[wiki/entities/kimi-k3|Kimi K3]] に替えて CoT と tool-integrated reasoning（TIR）の応答軌跡を再生成。数学証明の軌跡は DeepSeek V4 Pro、競技プログラミングの軌跡は [[wiki/entities/glm-5-2|GLM-5.2]] で生成。フィルタとして 5,000 トークン未満の推論応答は除外し、十分に展開された多段推論に絞る。2 つの主教師でデータの学習挙動が異なると観察: Ultra では DeepSeek V4 Pro が主教師で、推論性能は軌跡の 1 パスでほぼ頭打ちになった。Super 3.5 で主教師を Kimi K3 に替えると、再生成軌跡の複数パスで性能が改善し続けた。Kimi K3 の推論はより簡潔で情報密度が高く、小さい生徒が内在化するのに追加の曝露が要るという仮説を述べる（p.14, p.15）。
- **チャット・安全データ**: 基本は Ultra のレシピで、チャットデータを最近の Qwen・Kimi・Gemma モデルの応答で更新。安全データは Ultra とほぼ同じブレンドに、dual-risk の CBRNE コンテンツと人口統計バイアスに焦点を当てた追加データを足す（p.15）。
- **長文脈データ**: Ultra の 512K 長文脈データを使用。加えて、ノード・エッジを辿る推論を教えるためのグラフ構造データを合成（コピーとスキャンだけに頼らない目的）。長期探索・コーディングのエージェント軌跡が長文脈汎化を改善し得るという知見（Su et al., 2026）も取り込む。Super 3.5 では PG19 と FinePDFs-Edu から、1 文書を原言語から目的言語へチャンク翻訳する長文翻訳データを DeepSeek V4 Flash で合成した（言語・トークン数は Tables 29–30）。評価は SEGALE パイプライン。位置追跡・検索・変異・出力を強化する合成 transduction タスクも含めると長文翻訳性能が改善した（結果は Figure 12）（p.15）。
- **長文脈ビジョンデータ**: NeMo Data Designer で生成した、数百ページに及ぶ複数ページ・文書全体理解のデータ。テキスト・表・チャート・図をページ横断で結びつける必要がある（p.16）。
- **学習設定**: 言語と視覚のコンポーネントを同時にファインチューニング。パックしたシーケンスは最大 524,288 トークン、グローバルバッチサイズ 32。学習率は 100 パック済みサンプル相当（約 9,100 の元レコード）でウォームアップし 1×10^-5 に達した後は一定。Adam（β1=0.9、β2=0.95）、weight decay 0.1、勾配クリッピング 1.0。共有重みの MTP 層 2 つを保持し補助損失スケーリング係数は 0.3（p.16）。

##### 3.2 強化学習（p.16）

- SFT モデルの汎用能力を高め、専門教師の土台とする。RLVR と RLHF を同時に適用し、各環境のサンプルを対応する検証器または[[wiki/concepts/reward-model|報酬モデル]]へ回してスコアリングする。Nemotron 3 Ultra と比べ、RL 学習データを新しい収集で更新し、学習前に reward profiling を行う。アルゴリズムは Ultra と同じで、学習・推論エンジン間の不一致を抑える 2 つの最適化を追加: router replay と LM head の FP32 化。両者で学習・推論エンジン間の KL 誤差が 1 桁以上減るという（p.16）。
- **競技プログラミング RL 環境**（Ficek et al., 2026）: 過去のオリンピアードレベルの競技から学習問題 2,847 件・検証問題 372 件、各問題に検証済みの実行可能な評価器を付す。生成した C++ 解を問題固有のテストでコンパイル・実行し、完全正解なら 1、それ以外は 0 の二値報酬（p.16）。
- **金融エージェント環境**: NeMo Gym 上に構築し、Vals.ai Finance Agent ベンチマークが測る能力を狙う。軌跡生成・SFT・RL・評価の全段階で同一のツール（SEC 開示検索・文書パース・証拠検索・根拠付き最終提出）を提供し、段階間の形式・ツール不一致を避ける。合成データ生成（SDG）は 2 トラック: 文書根拠トラックは S&P 500 企業の SEC 10-K・10-Q・8-K 開示からウィンドウ文脈をサンプルし、教師モデルがアナリスト風の質問を生成、マルチシード投票と GenSelect で回答可能性と回答品質を検証する。エージェントトラックは Vals.ai のカテゴリ分類に対するカバレッジ監査で見つけた隙間を狙い、ソース文書の関係（報告期間・フォーム種別・企業）を明示的なサンプリング変数にする。検証済み質問は同環境で教師が再解答して検証済みのツール使用軌跡を作り、測定した難易度に応じて SFT プールか RL プールに振り分ける（p.16）。
- 多様な環境の学習を支えるため、グローバルバッチサイズ 8,192、サンプルあたり 16 ロールアウト。最大生成長は当初 80K トークンで後に 128K へ引き上げた（p.16）。

##### 3.3 エージェント教師・推論教師（p.17）

- **エージェント教師（3.3.1）**: step-120 の text-RLVR チェックポイントから初期化し、エージェントタスクでエンドツーエンドの GRPO を継続。単一ステップ環境は使わず、サンドボックス化された完全実行可能な Terminal・SWE・Search タスクのみ。64 プロンプト × 16 生成 = バッチ 1024。最大軌跡エイジ（max trajectory age）は 1。ロールアウトごとの最大タイムアウトは 2 時間。タスクは step-120 text-RLVR チェックポイントに対して難易度をプロファイル済み（p.17）。
- **推論教師（3.3.2）**: 同じく step-120 text-RLVR から、同じ非同期 GRPO フレームワークで継続。違いは学習ミクスチャと生成予算。広い RLVR ミクスチャを、推論重視の 25,600 例のカリキュラムに置換。各 256 プロンプトのバッチは科学 90%・数学 5%・競技コーディング 5%。最大生成長は終始 131,072。更新あたり 256 プロンプト × 16 応答 = バッチ 4,096。最大軌跡エイジを初期 RLVR 設定の 1 から 2 更新へ引き上げ。学習率は 4×10^-6 のまま。数学・STEM の報酬は DeepSeek-V4-Flash を LLM ジャッジとした回答検証、コーディング報酬は実行ベースのテスト。80 更新後のチェックポイントを MOPD 用の推論教師に選んだ（p.17）。

##### 3.4 ビジョン教師（p.17–p.18）

- **動画推論・トラッキング教師（3.4.1）**: Nemotron 3 Nano Omni の動画学習サブセットと SA-V 物体追跡データ（Ravi et al., 2024）から精選した動画 QA 推論データのミクスチャで学習。動画 QA は 64 枚の順序付きフレームを 1 本の動画として処理する多肢選択問題。SA-V はボックス・点・参照物体の追跡タスクで、フレームを順序付きマルチ画像入力として処理する。高水準の動画推論（時間・属性・行動・物体）と、細粒度の時空間追跡という補完的な能力を狙う（p.17）。
- 両ソースとも LLM ジャッジではなく決定的で検証可能なタスク報酬を使う。動画 QA は多肢選択の正誤による二値報酬。SA-V は、モデルが要求フレームに対して構造化トラックを生成し、検証器が位置推定品質・物体可視性の正確さ・予測トラックの妥当性と完全性に基づく連続報酬を与える。欠落・不正・余分なトラックエントリにはペナルティ（p.17）。
- 補助的な 2 つの整形シグナル: (1) ちょうど 1 つの正しく対応した <think>...</think> ブロックを持たない応答は不正形式とみなし、タスク報酬を 0、学習 advantage を −5 に上書き（正解でも推論構造が壊れた応答を強化しないため）。(2) 正解応答にのみソフトな長さ選好: 推論 1,024 トークンまでは報酬満額、1,024〜4,096 では報酬乗数が 1.0 から 0.95 へ線形に低下、4,096 超は 0.95 のまま。生成を打ち切らず、簡潔で正しい推論への選好は高々 5%（p.17, p.18）。
- step-120 text-RLVR から初期化し、NeMo-RL で非同期 GRPO（Shao et al., 2024）。更新あたり 128 プロンプト × 16 応答 = グローバルバッチ 2,048 軌跡。方策評価時にロールアウト生成時に記録した MoE エキスパートルーティング判断を再生し、学習・生成の対数確率の差を減らす。MoE ルーターとビジョンモジュールは凍結。学習率は一定 3×10^-6、128 基の NVIDIA GB200 GPU。step 60 を最終教師に選び、Video-MME（256 フレーム推論プロトコル）74.90、Video-MME-v2（同）19.10、GOT-10k 52.59、Molmo2-VideoTrack 60.00 を達成する。MOPD の動画専門教師として使う（p.18）。
- **ビジョンツール使用教師（3.4.2）**: 内部データの精選ミクスチャで、複雑なビジョンタスクのツール使用を促す。対象ツールは画像のクロップ・ズーム・回転・反転・差分検出・並置比較・オーバーレイ・物体計数・色分析で、ツール呼び出しはすべて構造化 XML。学習セットは 1 つ以上の対象ツールを要する合成の多肢選択・数値問題で、ツール無しではほぼ解けないサンプルに難易度フィルタで絞る。主報酬は結果の正しさ、補助として重複・不正なツール呼び出しにペナルティを与えるツール使用報酬。text-RLVR チェックポイントから NeMo-RL の非同期 GRPO で学習。教師チェックポイントの選択は V*、HRBench8K、BabyVision のビジョンツール使用ベンチマーク精度で導く（p.18）。
- **ビジョン推論 RLVR（3.4.3）**: チャート理解・文書と表の推論・OCR・幾何・視覚推論のミクスチャ。第 1 段は 16,090 のプロファイル済み例。第 2 段は 13,848 例で、Chart データセット由来のチャート推論問題 8,366 件と、文書・表・OCR 理解重視の 5,482 件。参照回答の形式と報酬関数との互換性を監査し、第 2 段ミクスチャから完全一致の質問・回答重複を除去する。報酬は結果の正しさで、数学・多肢選択・文字列一致の検証器で評価する。既存のマルチモーダル RLVR チェックポイントから初期化、NeMo-RL の非同期 GRPO、更新あたり 256 プロンプト × 16 応答。第 2 段は第 1 段 step 114 のチェックポイントから新しいオプティマイザで初期化し、第 2 段ミクスチャ上で追加 20 更新後のチェックポイントを採用。両段とも 32 ノードに分散した 128 GPU（p.18）。

##### 3.5 アラインメント教師（p.19）

- 優れたチャット能力と人間の選好への良好なキャリブレーションを持つ教師を、主に RLHF で学習する。まず Nemotron 3 Ultra の GenRM の新変種を、推論長ペナルティ付きで学習してトークン効率を上げる（MTP 推論との併用でかなり高速に学習できる）。続くポリシー学習は Ultra と同様だが、循環形式の自己比較ではなく、すべてのポリシー応答を強いオープンモデル Gemma 4 31B-it の固定応答と比較する。応答の評価は総合スコアではなく rubric ごとスコアの平均を用いる。学習ブレンドは Ultra に近いが、新たに収集した選好データ、更新したモデルのアイデンティティ・能力データを含み、言語混在（language mixing）への対処を重視する。Ultra の abstention（回答保留）学習戦略と RLHF を混ぜ、少量の推論長ペナルティを併用する。下流のポリシー改善は内部チャットベンチマークで評価した（p.19）。

##### 3.6 MOPD（p.19–p.20）

- Super は RL の後に MOPD ステージを置き、前節の専門教師の能力を 1 つの生徒モデルへ蒸留する（Ultra と同様）。最後の MTP boosting（3.7）は MOPD の出力に対して走る。Lightning には MOPD なし。生徒は §3.2 の RL チェックポイントの step 120（教師を分岐させたのと同一のチェックポイント）（p.19）。
- 手順: 生徒がプロンプトに応答を生成し、各トークン x（文脈 c = プロンプトと先行トークン）についてそのドメインを担当する教師の確率 p_T(x|c) を参照し、教師が自分より高く評価するトークンの確率を上げ、低く評価するトークンの確率を下げる。形式的には、生徒 π_S（パラメータ θ）、ドメイン教師 π_T、生徒応答 y のトークン y_t の文脈 c_t として、生徒は自身の応答の全位置で reverse KL D_KL(π_S(·|c_t) ‖ π_T(·|c_t)) を最小化する。トークン局所の更新（Lu & Lab, 2025; Yang et al., 2026; Xiao et al., 2026）を使い、サンプル済み文脈は各更新中は固定とみなす。更新は Δθ ∝ E_{y~π̄_S(·|q)}[Σ_t Â_t ∇_θ log π_S(y_t|c_t)]|_{θ=θ̄}（式 1）、Â_t = sg[log π_T(y_t|c_t) − log π̄_S(y_t|c_t)]（式 2）。π̄_S は更新前に取る生徒の凍結スナップショット（パラメータ θ̄）、sg[·] は stop-gradient（p.19）。
- 生成された全トークンが、教師の 1 回の順伝播から稠密な advantage を受ける。検証器も教師からのサンプリングも不要で、生徒と教師が一致する箇所では直接の寄与は 0 となり、信号は生徒が専門家から逸脱する箇所に集中する。実運用では学習は非同期で、応答が 1 ステップ古いスナップショット π̄_{S−1} から来ることがあり、Ultra のレシピに倣ってトークンを π̄_S/π̄_{S−1} で重要度重み付けし、重みが [0.2, 5] の範囲外のものはマスクする。これらのトークン水準の重みはサンプル済み文脈での行動確率を補正するが、文脈分布の不一致とマスクはバイアスを生む。生徒が生成したトークンだけが損失に入る（p.19）。
- Super の MOPD は 128 個の GB200 ノードで 2 段階。ベンチマークは蒸留下で改善速度が異なり、数ステップでピークに達してその後低下するものがあると分かった。これを緩和するため、ステージ 1 は速く改善して後で退行しやすいドメインに、ステージ 2 は改善が遅いドメインに重みを置く。プロンプトは各教師の学習に使った環境から取り、その教師へ回す。どの専門家にも属さない環境は self-anchor（生徒の開始チェックポイントの凍結コピー）へ回す。self-anchor は生徒がそれと一致する間は信号を出さず、そこからの逸脱を正則化する（p.19, p.20）。
- **ステージ 1**: 生徒は RL チェックポイント。エージェント・推論・アラインメント（RLHF）・ビジョンツール使用の教師から、プロンプト比率 35%・25%・20%・15% で蒸留し、5% は self-anchor としての RL チェックポイントへ回す。バッチは 512 プロンプト×各 1 ロールアウト、生成は 128K 文脈中 48K トークンで打ち切り、学習率 2×10^-6。30 ステップ後のチェックポイントをステージ 1 モデルとする（p.20）。
- **ステージ 2**: チャット品質（LMArena 型の評価など）と、ステージ 1 でエージェント・推論ベンチマークより改善が遅かったビジョンドメインを狙う。ステージ 1 モデルが生徒かつ self-anchor。エージェントと推論の教師は退役させ、その環境は self-anchor の流れに折り込む（生徒はそれらについて再度蒸留されず、ステージ 1 モデルへ正則化される）。蒸留する 4 専門家は、アラインメント教師・ビジョンツール使用教師・ビジョン推論教師・§3.4.1 の動画推論・トラッキング教師で、比率は 30%・20%・20%・20%、self-anchor は 10%。バッチは 1,024 プロンプトに拡大、生成は 128K 文脈全体を使用可、学習率 3×10^-6、40 ステップ（プロンプトを 1 パス）（p.20）。
- ステージ 2 では蒸留ターゲットを、trust-region policy distillation（Xie et al., 2026）の proximal-teacher 構成で平滑化する（Xing et al., 2026 も参照）。式 2 の教師を凍結混合 α·π_T + (1−α)·π̄_S（α=0.2）に置換する。これで advantage の下限が log(1−α) ≈ −0.22 に抑えられ、教師が非常に起こりにくいと見るトークンも、非有界でなく有界な負の信号を受けるので、生徒が既に 1 ラウンドの教師を吸収した後の学習が安定する。ステージ 1 は α=1（p.20）。
- 教師は、各ドメインの比率とシーケンス長に合わせた規模の、独立した非同居の推論フリート（tensor parallel 8、expert parallel 8）として動かし、軌跡が届き次第スコアリングするので、ロールアウト生成・教師スコアリング・生徒最適化は NeMo-RL 上でパイプラインになる。MTP ヘッドは全期間を通じて言語モデルと同時に学習する（3.7 参照）（p.20）。

##### 3.7 MTP boosting（p.20–p.22）

- MTP のみの学習レシピを 2 回適用する。まず Nemotron 3.5 Super の SFT チェックポイントからの短いウォームスタート、次にバックボーンの post-training がすべて終わった後（こちらを MTP boosting と呼ぶ）。Lightning はウォームスタートを飛ばし MTP boosting のみ。どちらもバックボーンを凍結し MTP ヘッドのパラメータだけを更新する（p.20）。
- 2 つの補完的な構成要素: (1) §2.1 の hidden-state mixing を継続し、推論に近い条件に MTP ヘッドをさらすことで学習・推論の不一致を減らし、長いドラフト長での受理を改善する。(2) 先行 MTP 学習ステージは[[wiki/concepts/cross-entropy-loss|交差エントロピー損失]]を使ってきたが、今回の run は凍結バックボーンを教師とする知識蒸留損失を使う。教師分布による教師信号は MTP ヘッドとバックボーンの整合を改善し、非貪欲サンプリング下で特に効く（p.20）。
- MTP のドラフト品質は SPEED-Bench の qualitative split で、サンプルごとの受理長（AL）として報告する（p.20）。
- **データ**: 対応するバックボーンチェックポイントでオンポリシーのロールアウトを生成。シードプロンプトは Nemotron-Post-Training-Dataset-v2（汎用）と Nemotron-RL-Super-Training-Blends（エージェント）から取る。温度 1 でサンプルし、系列は 8K トークンで打ち切り、損失はアシスタント応答トークンのみで積算（p.20, p.21）。
- **学習手順**: まず Nemotron 3.5 Super SFT チェックポイントから MTP ヘッドを 4k ステップ学習。この中間 run は最終チェックポイントの run より遥かに少ない反復で頭打ちになる。最終 post-train チェックポイントへ転用しても、得られた MTP ヘッドは受理長改善のかなりの部分を保つ（Table 8）。そこで SFT 学習済み MTP ヘッドを最終の MTP boosting フェーズの初期値として使い、最終 Super バックボーンに対してさらに 25k ステップ学習した。Lightning は最終バックボーンに対して MTP boosting を 48k ステップ。Ultra が温度スケールした順方向 KL を使ったのに対し、今回は LK 損失（Samarin et al., 2026）を使う（p.21）。

Table 8 | MTP boosting が平均受理長（AL、ドラフト長 7）に与える効果。上: SFT チェックポイントへ直接 MTP 学習を適用。下: Nemotron 3.5 Super をネイティブ MTP、SFT 段 run で得た MTP ヘッド、25k の boosting 反復後で評価。temp=0 は貪欲デコーディング、temp=1 は確率的ドラフトサンプリング。各学習フェーズでは対応するバックボーンでデータを生成した（p.21, Table 8）。

| モデル | temp=0 | temp=1 |
|---|---|---|
| Nemotron 3.5 Super（SFT checkpoint） | 4.589 | 4.048 |
| +4k MTP-only 学習反復 | 5.080 | 4.730 |
| Nemotron 3.5 Super（Final） | 4.287 | 3.787 |
| +SFT 段 run の MTP ヘッド | 4.528 | 4.436 |
| +25k MTP boosting 反復 | 4.718 | 4.612 |

- Super の結果: Boosted-MTP ヘッドは全ドラフト位置でオリジナル MTP を上回り、MTP 自身の隠れ状態を条件にして学習・推論の不一致が最も大きい深い位置で改善が最大（Figure 6）。位置ごとの改善は SPEED-Bench の全カテゴリで AL を高め、T=1 の平均 AL が 3.78 から 4.61 に上がる（p.21）。

Table 9 | SPEED-Bench の qualitative split（ドラフト長 7）での MTP 平均受理長。主値は temp=0 の貪欲デコーディング、括弧内は temp=1 の確率的ドラフトサンプリング。全モデルで推論オン。Nemotron 3.5 Super の Native は boosting 前の MTP。Qwen3.8-Flash-Next のサブ列は推論 effort。太字（行ごとの最良値。temp=0 と temp=1 を別々に判定）は PDF 原本のページ画像で確認して ** で示した（p.22, Table 9）。temp=1 の平均では Boosted MTP の 4.612 が Gemma-4 31B（4.565）・Qwen3.5 122B-A10B（4.331）を上回る一方、temp=0 の平均では Gemma-4 31B の 4.837 が最良。

| カテゴリ | N3.5 Super Native | N3.5 Super Boosted MTP | Gemma-4 31B | Qwen3.5 122B-A10B | Qwen3.8-Flash-Next low | medium | xhigh |
|---|---|---|---|---|---|---|---|
| Coding | 4.966 (4.343) | 5.563 (5.441) | **5.792** (**5.459**) | 5.630 (5.221) | 5.506 (5.310) | 5.355 (5.124) | 3.975 (3.714) |
| Humanities | 3.703 (3.245) | 3.975 (3.817) | 4.488 (**4.039**) | **4.584** (3.956) | 4.122 (3.763) | 4.073 (3.628) | 3.873 (3.005) |
| Math | 4.533 (4.093) | 4.841 (4.825) | **5.676** (**5.321**) | 5.149 (4.826) | 5.207 (4.982) | 5.169 (4.815) | 3.942 (3.672) |
| Multilingual | 4.945 (4.266) | 5.548 (5.358) | **5.703** (**5.435**) | 4.995 (4.613) | 5.056 (4.911) | 4.942 (4.678) | 4.218 (3.926) |
| QA | 4.083 (3.624) | **4.526** (**4.378**) | 4.366 (4.092) | 4.513 (4.111) | 3.988 (3.913) | 4.096 (3.748) | 3.626 (3.322) |
| RAG | 5.054 (4.424) | **5.538** (**5.496**) | 5.532 (5.338) | 5.233 (4.986) | 5.453 (5.146) | 5.469 (5.185) | 4.424 (3.981) |
| Reasoning | 4.314 (3.919) | 4.791 (**4.751**) | **5.086** (4.715) | 4.747 (4.427) | 4.545 (4.358) | 4.463 (4.213) | 3.797 (3.619) |
| Roleplay | 3.444 (3.046) | 3.781 (**3.703**) | 3.475 (3.348) | **4.614** (3.331) | 2.657 (2.523) | 2.605 (2.457) | 2.881 (2.584) |
| STEM | 3.761 (3.406) | 4.102 (4.045) | **4.858** (**4.464**) | 4.640 (4.210) | 4.556 (4.135) | 4.414 (4.038) | 3.614 (3.182) |
| Summarization | 4.716 (4.110) | **5.235** (**5.041**) | 4.536 (4.438) | 4.893 (4.416) | 4.248 (4.135) | 4.288 (4.113) | 3.627 (3.517) |
| Writing | 3.646 (3.183) | **4.001** (**3.873**) | 3.697 (3.566) | 3.787 (3.549) | 3.340 (3.162) | 3.255 (3.045) | 3.424 (2.968) |
| Average | 4.288 (3.787) | 4.718 (**4.612**) | **4.837** (4.565) | 4.799 (4.331) | 4.425 (4.213) | 4.375 (4.095) | 3.764 (3.408) |

（論文内の細かな不整合: Table 8 と本文は Final の貪欲 AL を 4.287 とするが、Table 9 の Native の Average は 4.288。丸めに由来する差と推測するが確認はできない。）

- Figure 6（p.22）: 各ドラフト位置の同時受理率のグラフ（Original/Boosted × T=0/T=1 の 4 曲線、位置 1 で約 0.84、位置 7 で Boosted が約 0.2・Original T=1 が約 0.07 という形をページ画像で確認。数値ラベルは無く、値は読み取り目測のため収録しない）。

##### 3.8 Post-trained モデル評価（p.21–p.25）

**評価セットアップ**: エージェント能力・推論と知識・マルチモーダル・会話能力と指示追従・長文脈理解・多言語の包括スイートで Nemotron 3.5 Super を評価。Super とベースラインの結果はすべて NeMo Gym で収集。まだオープンソースツールに載せていない BabyVision・CharXiv-RQ・MathVision・MMLongBench-Doc・OCR-Reasoning・OCRBench-v2・V*・Video-MME-v2 は公式のオープンソース実装か内部スキャフォールド（将来公開予定）を使う。NV Chat Benchmark は NVIDIA 内部のチャットベンチマーク。全モデルを、エージェント資源（CPU 計算とタイムアウト・ツール・検索 API）・入力データ・プロンプトテンプレート・反復回数・抽出と指標の実装を含め同一設定で評価し、[[wiki/concepts/temperature|temperature]]・top_p・最大トークン数などの推論パラメータは各モデルカードの推奨から直接取った（p.21, p.22）。

- **エージェント能力**: SWE-bench Verified・Multilingual・Pro（ソフトウェア工学）、Terminal-Bench 2.1（ターミナルタスク実行）、τ²-Bench の Retail・Airline・Telecom と τ³-Bench の Banking（会話型ツール使用）、GDPVal（経済的に価値のある実際の職場タスク）、BrowseComp（Web ブラウジング・情報探索）。SWE-bench 系はすべて OpenCode ハーネスをサンドボックス内（Web 検索・Web fetch 無効）で実行し、3 回平均の解決率を報告する。Terminal-Bench 2.1 は Terminus 2 ハーネスで 8 回平均。τ-Bench は全ドメイン 8 試行平均。τ²-Bench のユーザーシミュレータは Qwen3-235B-A22B-Instruct-2507、Banking ドメインはエージェントが BM25 と grep ツールで銀行の知識ベースを検索し、ユーザーシミュレータは GPT-5.4-mini（p.22, p.23, p.24）。
- GDPVal は AA v2.1 方法論にほぼ従うオープンソース実装で、python・システムパッケージについて同じサンドボックス環境と Stirrup エージェントを使う。リファレンス委員会は、参照ファイルを独立に収集できた AA リーダーボードのモデルの一部（DeepSeek V4 Flash 0731、DeepSeek V4 Pro、[[wiki/entities/inkling|Inkling]] Small、GLM-5.1、Kimi K2.6、Nemotron 3 Ultra、Qwen3.6-35B-A3B、Qwen3.5-122B-A10B、Qwen3.5-397B-A17B、GPT-OSS-120b、Gemma 4 26B-A4B、Qwen3-30B-A3B-Thinking-2507）。ジャッジ委員会は AA 方法論と同じ（GPT-5.6 Sol・medium reasoning、Gemini 3.8 Flash・high reasoning、[[wiki/entities/claude-opus-5|Claude Opus 5]]・high effort）（p.24）。
- BrowseComp は標準ハーネスが無く、検索プロバイダ・ブラウズツール・コンテキスト管理・ステップ予算でスコアが大きく変わるため、NeMo Gym 公開の単一のオープンソースハーネスで全モデルを評価する。ハーネスは Exa（deep モード）を背後にした検索・ブラウズツールを提供し、取得ページはサンプルごとのワークスペースに保存して読み取り専用シェルツールから参照させる。コンテキスト管理は discard-all 方針（会話がトークン閾値を超えたら過去ターンを捨て、メモリツールで進捗をリセットを跨いで保持）。さらに、OpenCode ベースのハーネス（ツール設定を少し変更）でも全モデル同一のサービング設定で BrowseComp を報告し、Nemotron 3.5 Super の性能がこの第 2 ハーネスにも転移すると観察している（p.24）。
- **コード生成**: LiveCodeBench v6（2024 年 8 月〜2025 年 5 月公開の 454 問、ツールなし、3 サンプル平均の pass@1）と SciCode（科学者が書いた研究問題 65 問を 288 サブ問題に分解、科学者提供の背景をプロンプトに含め 8 反復平均）。SciCode はサブタスク精度（生成コードがテストを通るサブ問題の割合）と問題精度（全サブ問題が通る問題の割合）の両方を報告（p.24）。
- **数学と科学**: GPQA-Diamond（8 反復平均）、Humanity's Last Exam（HLE、テキストのみ 2,158 問をツール無し・有りで）、MathArena Apex-Shortlist（16 反復平均、記号的等価性で採点、ツールアクセスなし）、CritPt（研究レベル物理推論、公式 Artificial Analysis 採点 API、70 問×5 サンプル）、AA-Omniscience（600 問の公開セット、10 反復平均、GPT-5.6 Luna で採点、精度と non-hallucination 率を報告）。HLE のツール無しは GPT-5.6 Luna が公式 HLE ジャッジプロンプトで採点。ツール有りでは Nemotron 3.5 Super が Python 実行と Web 検索を行え、この結果は別の内部ハーネス由来（p.24）。
- **マルチモーダル**: BabyVision・CharXiv の推論質問・MathVision・OCR-Reasoning・OCRBench v2（英語・中国語別スコア）・V*・Video-MME-v2・MMLongBench-Doc・HLE の全問題（画像問題を含む 2,500 問、1 サンプル、GPT-5.6 Luna 採点）・OSWorld-Verified。特記なき限り 3 反復平均。自由記述回答は LLM ジャッジで抽出・採点: BabyVision・MathVision・OCR-Reasoning は GPT-4o-mini、CharXiv は Claude Opus 4.7、MMLongBench-Doc は GPT-4o、V* の回答抽出は GPT-3.5-Turbo。OCRBench v2 と Video-MME-v2 はルールベース採点。V* は視覚検索ツール無しの静的多肢選択、Video-MME-v2 は字幕なし。MMLongBench-Doc は 1 文書あたり最大 100 ページを 1 ページ 1 画像でレンダリング。OSWorld-Verified は Google Drive を要さない 361 タスクをクラウド上のデスクトップ VM で実行、エージェントはスクリーンショットのみを観測し pyautogui コマンドで操作、1 タスク最大 100 ステップ、部分点を含む平均タスクスコアを 3 回平均（p.24, p.25）。
- **長文脈**: AA-LCR（v1.1、約 100K トークンの実世界文書群にまたがる推論を要する 100 問、16 反復平均、公式プロトコルに従い GPT-5.6 Luna で採点）と GraphWalks（エッジリストのグラフから幅優先探索の結果やノードの親を問う。全コンテキスト長バケットで両タスクを含め、1,150 プロンプトのうち 1M トークンに収まる 950 件を使用、全モデル同一の 950 件で採点。スコアは予測と参照のノード集合の F1、1 サンプル）（p.25）。
- **指示追従とチャット選好**: IFBench（58 の新規ドメイン外の検証可能な出力制約への汎化。厳密検証でプロンプトごとに満たした制約の割合を、プロンプトと 8 サンプルで平均）。NV Chat Benchmark は対戦比較の勝率で、3,713 プロンプト、各プロンプトに人間選好の対戦から取った相手応答。Gemini 3.1 Pro が両提示順で各ペアを判定し、応答長に基づくスタイル制御を行う。加えて Table 11 は、Text Arena（人間の対比較投票由来）の Elo を、全プロンプトと英語のみ、スタイル制御の有無で示す（p.25）。
- **多言語**: MMLU-ProX（英・独・西・仏・伊・日・中・ヒンディー・葡・韓の 10 言語平均精度）と WMT24++（この 10 言語のうち英語を除く 9 言語への翻訳、参照ベースの XCOMET XXL スコアを言語対でマクロ平均）（p.25）。

Table 10 | Nemotron 3.5 Super の評価スイート。6 つのオープンモデルと比較。すべての SWE 評価は OpenCode を既定ハーネスとし、Terminal Bench 2.1 は Terminus 2 と 3 時間のタスクタイムアウト（p.23, Table 10）。「-」は該当値なし。

| ベンチマーク | N3.5-Super 120B-A12B | N3-Ultra 550B-A55B | Qwen3.5 122B-A10B | Qwen3.8 Flash-Next | DS-V4 Flash-0731 | Inkling Small | GLM-5.3 Flash |
|---|---|---|---|---|---|---|---|
| (Agentic) SWE-bench Verified | 71.10 | 73.93 | 71.87 | 72.60 | 77.80 | 75.27 | 79.10 |
| SWE-bench Multilingual | 67.72 | 68.78 | 62.00 | 79.00 | 72.00 | 71.44 | 78.30 |
| SWE-bench Pro | 51.78 | 49.66 | 45.60 | 60.37 | 56.91 | 56.54 | 59.70 |
| Tau2 Retail | 69.24 | 73.68 | 55.37 | 71.60 | 73.79 | 71.82 | 78.18 |
| Tau2 Airline | 76.50 | 79.75 | 63.50 | 80.75 | 83.50 | 62.75 | 81.75 |
| Tau2 Telecom | 73.19 | 83.00 | 87.17 | 90.35 | 98.25 | 90.12 | 98.46 |
| Tau3 Banking | 18.88 | 18.35 | 14.23 | 44.54 | 38.56 | - | 34.85 |
| Terminal-Bench 2.1 | 60.67 | 54.78 | 48.70 | 85.80 | 76.80 | 53.40 | 82.70 |
| GDPVal-AA-v2 ELO | 1,211.20 | 1,148.30 | 860.73 | 1,561.69 | 1,382.30 | 1,313.27 | 1,563.39 |
| GDPVal-AA-v2 norm ELO | 0.356 | 0.324 | 0.180 | 0.531 | 0.441 | 0.407 | 0.532 |
| BrowseComp | 78.91 | 67.85 | 58.10 | 89.02 | 84.20 | 74.10 | 86.57 |
| BrowseComp (OpenCode) | 72.35 | 61.06 | 45.42 | 76.07 | 64.77 | 55.37 | 81.91 |
| (Code Generation) SciCode (subtask) | 47.13 | 41.96 | 39.83 | 46.62 | 49.30 | 48.28 | 49.96 |
| SciCode (problem) | 15.10 | 13.46 | 10.77 | 14.42 | 18.27 | 18.65 | 17.50 |
| LiveCodeBench v6 | 88.22 | 89.21 | 76.65 | 94.13 | 94.64 | 88.25 | 80.62 |
| (Math and Science) GPQAD | 89.52 | 86.99 | 86.74 | 92.68 | 89.65 | 88.57 | 91.22 |
| CritPt | 10.86 | 3.14 | 1.14 | 15.70 | 12.57 | 9.14 | 9.70 |
| HLE (no tools, text) | 31.79 | 29.24 | 24.24 | 39.57 | 35.82 | 33.27 | 36.47 |
| HLE (with tools, text) | 46.01 | 37.40 | 47.50 | - | 45.10 | 47.80 | 55.30 |
| Apex-Shortlist | 88.36 | 75.00 | 54.65 | 91.76 | 88.70 | 71.54 | 77.13 |
| AA-Omniscience Accuracy | 26.20 | 25.30 | 26.25 | 27.87 | 44.95 | 35.38 | 34.22 |
| Non-Hallucination | 69.96 | 77.91 | 15.5 | 58.69 | 4.09 | 40.39 | 69.75 |
| (Multimodal) BabyVision | 29.60 | - | 35.65 | 46.82 | - | 24.74 | 39.09 |
| CharXiv-RQ | 80.82 | - | 83.47 | 85.77 | - | 77.77 | 81.93 |
| MathVision | 78.16 | - | 83.29 | 87.54 | - | 78.77 | 82.52 |
| OCR-Reasoning | 65.08 | - | 64.27 | 67.10 | - | 54.69 | 64.61 |
| OCRBench-v2 (EN) | 68.12 | - | 68.27 | 67.91 | - | 54.21 | 61.81 |
| OCRBench-v2 (ZH) | 59.15 | - | 67.26 | 68.28 | - | 52.38 | 56.81 |
| Video-MME-v2 | 32.85 | - | 31.20 | 45.05 | - | - | 14.79 |
| V* | 85.60 | - | 91.10 | 93.02 | - | 70.51 | 88.13 |
| HLE (full) | 29.20 | - | 24.44 | 38.76 | - | 31.60 | 35.08 |
| MMLongBench-Doc | 62.82 | - | 63.74 | 67.93 | - | 49.06 | 65.83 |
| OSWorld | 52.14 | - | 51.47 | 55.76 | - | - | 68.86 |
| (Long Context) AA-LCR | 68.63 | 75.19 | 75.13 | 78.38 | 79.69 | 77.31 | 79.50 |
| GraphWalks (≤1M) | 89.71 | 63.28 | 86.12 | 76.15 | 65.38 | 55.74 | 88.41 |
| (Instruction Following and Chat Preference) IFBench | 70.86 | 82.94 | 67.56 | 75.63 | 76.19 | 79.31 | 57.67 |
| NV Chat Benchmark | 52.67 | 34.27 | 46.98 | 35.16 | 49.78 | 53.60 | 61.00 |
| (Multilingual) MMLU-ProX | 76.91 | 83.10 | 83.19 | 82.98 | 85.53 | 83.97 | 82.99 |
| WMT24pp COMET | 84.80 | 82.06 | 86.34 | 86.20 | 85.50 | 84.60 | 86.13 |

- 読み取りの注意: 表から読むと Nemotron 3.5 Super は SWE-bench Pro で N3-Ultra（49.66）と Qwen3.5 122B-A10B（45.60）を上回る一方、同じ表で Qwen3.8 Flash-Next（60.37）・GLM-5.3 Flash（59.70）・DS-V4 Flash-0731（56.91）・Inkling Small（56.54）には届かない。Terminal-Bench 2.1 も Super 60.67 に対し Qwen3.8 Flash-Next 85.80、GLM-5.3 Flash 82.70、DS-V4 Flash-0731 76.80。これらは表の数値の比較で、論文本文が個別に論じているかは未確認。Table 10 の Non-Hallucination 行の Qwen3.5 122B-A10B の値は表中 15.5 と小数 1 桁で記載されている（他列は小数 2 桁）。
- 表の値から筆者が読んだ Super の相対的な強み: GraphWalks (≤1M) 89.71 は表中最高、NV Chat Benchmark は 52.67 で Inkling Small（53.60）・GLM-5.3 Flash（61.00）に次ぐ 3 位。AA-Omniscience の Non-Hallucination は 69.96 で N3-Ultra（77.91）に次ぐ。順位は筆者が表の数値から読んだもの。

Table 11 | Text Arena の Elo スコア。投票数と信頼区間は Arena の値。N3.5-Super 120B-A12B NVFP4 は暫定結果で、Arena は Qwen3.8 Flash-Next の公開スコアを報告しない（p.26, Table 11）。

| Text Arena | N3.5-Super 120B-A12B NVFP4 | N3-Ultra 550B-A55B NVFP4 | Qwen3.5 122B-A10B | DS-V4 Flash | Inkling Small | GLM-5.3 Flash | Gemma-4 26B-A4B |
|---|---|---|---|---|---|---|---|
| (Overall) With Style Control | 1420±12 (2,328 votes) | 1426±7 (11,570 votes) | 1416±4 (29,737 votes) | 1436±4 (51,988 votes) | 1404±5 (31,831 votes) | 1474±5 (32,013 votes) | 1438±7 (6,095 votes) |
| With Factuality | 1441±20 (2,328 votes) | 1386±12 (11,570 votes) | 1431±9 (29,737 votes) | 1433±6 (51,988 votes) | 1429±7 (31,831 votes) | 1438±7 (32,013 votes) | 1450±20 (6,095 votes) |
| No Adjustment | 1413±12 (2,328 votes) | 1445±7 (11,570 votes) | 1417±4 (29,737 votes) | 1432±4 (51,988 votes) | 1412±5 (31,831 votes) | 1471±5 (32,013 votes) | 1434±7 (6,095 votes) |
| (English) With Style Control | 1446±20 (884 votes) | 1440±9 (5,381 votes) | 1430±6 (13,158 votes) | 1445±5 (23,133 votes) | 1417±6 (13,047 votes) | 1479±7 (11,852 votes) | 1450±12 (2,249 votes) |
| With Factuality | 1444±28 (884 votes) | 1397±19 (5,381 votes) | 1431±14 (13,158 votes) | 1437±9 (23,133 votes) | 1435±11 (13,047 votes) | 1442±11 (11,852 votes) | 1454±35 (2,249 votes) |
| No Adjustment | 1436±19 (884 votes) | 1454±9 (5,381 votes) | 1428±6 (13,158 votes) | 1441±5 (23,133 votes) | 1421±6 (13,047 votes) | 1474±6 (11,852 votes) | 1444±12 (2,249 votes) |

##### 3.9 推論効率と制御（p.25–p.26）

- Nemotron 3.5 Super は 3 つの推論モード（reasoning-off、regular、medium-effort）で学習される。regular と medium-effort は推論時のバジェット制御と併用できる。これらの組み合わせが、顧客のさまざまな用途に応じた精度・効率トレードオフの全域をカバーする（p.25, p.26）。
- medium-effort モードは SFT で導入され、データは Kimi K3 の low-effort モードで生成し、RL で最適化する。Nemotron 3 Ultra と同じレシピで、SFT データのごく一部の推論トレースをランダムな推論予算に切り詰め、応答は同じままにして </think> トークンを損失からマスクし、推論時のバジェット制御に備える。RL 学習プロンプトの約 4% が medium-effort モードで、数学・STEM・コーディングを対象とし、報酬に長さに基づく調整を適用する。effort レベル最適化の効果は数学・STEM・コーディング以外の幅広いタスクに一般化する。medium-effort モードは、Artificial Analysis Intelligence Index のベンチマーク平均で regular モードの約 2.2 倍少ないトークンを使い、精度は約 9% 低下する（p.26）。

- Figure 7（p.26–p.27）は SWE-bench Pro で同規模モデルと比較し、GPU 時間で見た効率優位を示す。精度と計算量のトレードオフ: 各モデルを評価してエージェント軌跡を記録し、取得したトレースでタスクスループット（タスク/時間）をベンチマークする。縦軸は 3 回の評価 run 平均の Pass@1、横軸は 2,193 タスク（公開セットの 3 反復）の完走に要する合計 GPU 時間（GPU-hours）。計算フットプリントは 4 基の NVIDIA B200 GPU。全モデルは NVFP4 精度、DeepSeek V4 Flash 0731 のみ MXFP4。PDF 原本のページ画像で読んだ各モデルの値（精度 / 合計 GPU 時間）は次のとおり（p.27, Figure 7）。

| モデル | 精度（Pass@1） | GPU 時間（GPU-h） | 精度の備考 |
|---|---|---|---|
| Nemotron Super 3.5 120B A12B（NVFP4） | 51.3% | 8.3 | 3 回平均 |
| Qwen-3.8-125B-A6B-L51B（NVFP4） | 60.4% | 37.1 | |
| DeepSeek V4 Flash 0731 284B A13B（MXFP4） | 56.9% | 40.4 | |
| Inkling Small 276B A12B（NVFP4） | 56.5% | 98.9 | |

（筆者計算: 他 3 モデルの GPU 時間は Super の 37.1/8.3 = 4.5 倍、40.4/8.3 = 4.9 倍、98.9/8.3 = 11.9 倍。ただし精度は Super の 51.3% が 4 モデル中で最低で、図が示すのは「精度が低い代わりに GPU 時間が小さい」というトレードオフである。Table 10 の SWE-bench Pro 51.78 とは別の評価 run の値。）

##### 3.10 ハーネス横断のエージェント的コーディング（p.26–p.27）

- モデルが単一のハーネスに過適合してはならないという観点から、SWE-bench Pro と Terminal-Bench 2.1 を 6 つのエージェントハーネスで評価した（Figure 8、各ハーネスの標準設定。ハーネスのシステムプロンプトは未改変。SWE-bench Pro では Git 履歴を除去し、不正や Web 検索を禁じるユーザー指示を付す）。SWE-bench Pro の最高観測スコアは Claude Code の 49.45%、Terminal-Bench 2.1 の最高観測スコアは Codex の 61.80%。ベンチマークによりハーネスの順位が異なる点から、モデル結果にはハーネスとその設定を併記する重要性が強調される。Figure 8 の各棒の値は PDF 原本のページ画像で読んだ（p.27, Figure 8）:

| ハーネス | SWE-bench Pro（731 タスク・2 回） | Terminal-Bench 2.1（89 タスク・3 回） |
|---|---|---|
| Claude Code | 49.45 | 59.55 |
| Codex | 47.26 | 61.80 |
| Hermes | 47.20 | 61.42 |
| Mini-SWE agent | 47.40 | 54.68 |
| Pi | 46.92 | 48.31 |
| OpenCode | 41.04 | 55.06 |

（SWE-bench Pro の棒は左から Claude Code・Mini-SWE agent・Codex・Hermes・Pi・OpenCode の順、Terminal-Bench 2.1 は Codex・Hermes・Claude Code・OpenCode・Mini-SWE agent・Pi の順。図の下には各ハーネスのバージョン表記があるが小さく判読していない。）

##### 3.11 並列エージェントと自己検証によるテスト時スケーリング（p.26–p.29）

- 最終モデルのエージェント性能を、並列エージェントとそれに続く自己検証でさらに向上させる。各タスクで同一の post-train 済みエージェントの N 個の独立インスタンスが試行して候補軌跡のプールを作る。エージェント間の通信なしで並列実行できる。同じチェックポイントを検証器として LLM-as-a-Verifier（LAV）（Kwok et al., 2026）で 1 つの候補を選ぶ。追加のパラメータ更新も別途学習した検証器も不要（p.26, p.27）。
- 例（Terminal-Bench 2.1、タスクごとに 5 候補軌跡）: 検証器はタスク記述と軌跡のペアを受け、3 基準で評価する。(1) 仕様遵守（エージェントが明示的要求を満たしているか）、(2) 出力一致（観測されたターミナル出力が成功完了を裏づけるか）、(3) エラーシグナル検出（未解決のエラーが残っていないか）。各評価は 1 基準に集中し、軌跡ごとに別々の採点分布を与える。LAV に従い、最良から最悪へ順に並べた単一トークンラベル A–T の 20 段階採点を使い、各軌跡のスコアは単一の離散グレードを選ぶのではなく、グレードの確率重み付き平均を [0,1] に正規化して算出する（p.28）。
- 比較する各ペア・各基準で両方の提示順（軌跡 i を先・j を後、およびその逆; K=2）を評価し、得たスコアを元の候補 ID に対応づけて両順序と 3 基準で平均し、提示順バイアスと評価ノイズを緩和する。各比較ペアは同じ 2 軌跡について 6 回の評価を受け、追加のエージェントロールアウトは生成しない。得られたペア固有のスコア R_i・R_j を Bradley-Terry モデル p_ij = 1/(1+exp(−(R_i−R_j))) で選好確率に変換する（p.28）。
- これらのペアワイズ評価を LAV の Probabilistic Pivot Tournament（PPT）で組織する。Terminal-Bench の 5 候補では、まずランダムなリング上で隣接候補を比較（例: (1,2),(2,3),(3,4),(4,5),(5,1)）。リング比較の平均選好が最も高い 2 候補がピボットになる。残り 3 候補をそれぞれ両ピボットと比較し、2 つのピボット同士も比較する。同一の有向比較は評価をキャッシュして再利用する。最後に両段階の選好を集約し、比較全体で平均選好が最も高い候補を選ぶ。ピボットはより多く比較に参加するので比較回数で正規化し、5 候補のどれも最終的に勝ち得る（p.28）。
- 6 つのベンチマークすべてに同じ手順を適用。Terminal-Bench 2.1 と DeepSWE は 5 候補軌跡、SWE-bench Verified・Pro・Multilingual と BrowseComp は 3 候補。全ベンチマークで 3 基準、K=2。Terminal-Bench と 3 つの SWE-bench 変種は 2 ピボット、DeepSWE と BrowseComp は 1 ピボット。BrowseComp は、フルベンチマーク評価のコストのため、内部評価トラッキング用の 400 問サブセットで全指標を報告する（p.28）。
- 結果（Figure 9）: 選択は 6 ベンチマークすべてで観測精度を上げた。Terminal-Bench 62.7% → 71.9%、DeepSWE 24.6% → 34.5%、BrowseComp 71.5% → 79.8%（それぞれ +9.2、+9.9、+8.3 pt の絶対改善）。SWE-bench Verified・Pro・Multilingual は +1.1、+2.4、+1.9 pt。BrowseComp サブセットでは、選択が pass@1 と oracle best-of-three の間のギャップの約 70% を回復する。モデルのパラメータを変えずに post-training を補完する推論時の精度向上経路だと述べる（p.28, p.29, Figure 9）。再計算: 71.9−62.7=9.2、34.5−24.6=9.9、79.8−71.5=8.3 で一致。
- Figure 9 の図説: 青棒は候補ロールアウト平均の経験的 pass@1、緑部分は LAV 選択による改善で、棒全体の高さが選択後の精度。ベンチマークごとの候補プール数が下に示される。PDF 原本のページ画像で読んだ値（青 = 元の pass@1、緑 = LAV 選択による上乗せ、合計 = 選択後。p.29, Figure 9）:

| ベンチマーク | 候補プール・タスク数 | 元の pass@1 | LAV 選択後 | 上乗せ |
|---|---|---|---|---|
| Terminal-Bench 2.1 | Bo5・89 タスク | 62.7% | 71.9% | +9.2 pp |
| SWE Verified | Bo3・500 タスク | 71.3% | 72.4% | +1.1 pp |
| SWE Pro | Bo3・731 タスク | 52.2% | 54.6% | +2.4 pp |
| SWE Multilingual | Bo3・300 タスク | 69.8% | 71.7% | +1.9 pp |
| DeepSWE | Bo5・113 タスク | 24.6% | 34.5% | +9.9 pp |
| BrowseComp（400 問サブセット） | Bo3・400 タスク | 71.5% | 79.8% | +8.3 pp |

（再計算: 72.4−71.3=1.1、54.6−52.2=2.4、71.7−69.8=1.9 で本文と一致。）

##### 3.12 ベンチマーク除染（p.28–p.30）

- 多数の合成・精選ソース由来の post-training データには、逐語コピーだけでなく、文字列一致が逃すパラフレーズ・翻訳・拡張などの派生サンプルとしてベンチマーク内容が入り込み得る（Yang et al., 2023）。これはベンチマークスコアを膨らませ、学習監視とチェックポイント選択にも同じベンチマークを使うので最終モデルを悪化させることもある。そこで post-training データを 30 ベンチマーク（一覧は Appendix C.2）に照らして検査し、ベンチマークの質問に関連するサンプルを除去した。このデータ側の検出は、学習済みモデルからベンチマークの痕跡を探るモデル側の検出 CoDeC（Zawalski et al., 2026）を補完する。パイプラインは NeMo Curator の一部として公開予定（p.28, p.29）。
- **除染パイプライン**: 高 recall で候補マッチを選ぶ 2 つの単純な類似シグナルと、各候補を精密に検証する LLM ジャッジを組み合わせる。各学習サンプルは 4 段階を通る。(1) 正規化: サンプルを、ベンチマーク質問が漏れ得る部分である問題文に絞り、データセット内で繰り返すテキストテンプレートは偽マッチを避けるため除く。(2) 候補検索: サンプルを全ベンチマーク質問と 2 つのシグナルで比較する。逐語的重複は質問文の n-gram がサンプルにいくつ現れるかを測り、長いテキスト内の逐語コピーも検出するが言い換えは逃す。意味的重複は両テキストの部分間の埋め込み類似度で、パラフレーズを効果的に捉えるが文体の類似に偏り得る。両シグナルで最も汚染の可能性が高い候補を絞り込む。(3) 検証: 絞り込んだ各サンプル・ベンチマーク質問ペアを LLM ジャッジが検証する。関係を汚染（直接コピー・パラフレーズ・答えの漏洩・手法の漏洩）か無害（文体の重なりまたは汚染なし）に分類し、重大度を判定する。候補が少数なので強いジャッジも使える。(4) 除去: ジャッジがいずれかのベンチマーク質問に対して重度に汚染されていると判断したサンプルは除去する（p.29）。
- **パイプライン品質と結果**: 合成汚染での品質を評価した。Terminal-Bench 2.1 と GPQA Diamond の質問の変種を 10,000 件超、強さの異なる 13 種の拡張（文字ノイズ・切り抜きから、LLM 生成のパラフレーズ・翻訳・抽象化まで）で生成し、同数程度の同ドメインの攪乱サンプルと混ぜた。ジャッジは汚染サンプルのそれぞれ 87.5%（Terminal-Bench 2.1）と 79.1%（GPQA Diamond）を正しく識別し、汚染と誤判定した攪乱サンプルは 1 件のみ。詳細は Appendix C.4（p.29）。
- post-training データから 20,671 サンプル（約 0.09%、SFT 14,793 件・RL 5,878 件）を除去し、30 ベンチマーク中 22 に含まれる 1,808 の質問（6.0%）に該当した。ジャッジが扱った候補ペアのうち約 3% が重度の汚染と判定された。例は Appendix C.5（p.30）。再計算: 14,793+5,878=20,671 で一致。

#### §4 量子化（p.31–p.43）

##### 4.0 概要と受入基準（p.31）

- ModelOpt で Lightning 3.5 と Super 3.5 VL に対し PTQ（post-training [[wiki/concepts/quantization|quantization]]）と QAD（quantization-aware distillation）を適用し、量子化されていない BF16 の post-train チェックポイントに対する新しい効率・精度フロンティアを作る（p.31）。
- レシピ開発は「保守的」と「積極的」（モデルによってはさらに「非常に積極的」）の両端（bookends）を定義することから始める。これらの両端はスループット・インタラクティビティの Pareto 上で、さまざまな SLA での実行時効率向上を見積もるのに使う。特記なき限り、事前キャッシュ済み ISL・新規 ISL・OSL を 51200、2048、1024 と仮定する。量子化候補と BF16 の速度向上は 2 つの SLA で測る: 50 tok/s/usr の SLA でのスループット（tok/s/gpu）と、最大スループット（通常は最高並行度）（p.31）。
- 配備用途もレシピ選択に影響する。Lightning 3.5 はローカルのエージェント用途とデータセンター配備の両方で優れるよう設計されているため、重みの取得を最小化しつつ活性化精度を上げて精度を保つ量子化にする。Lightning 3.5 は GPU SKU によらず W4A16 で配備し、Super 3.5 VL の NVFP4 チェックポイントは Blackwell で W4A4、非 Blackwell で W4A16 で配備する（p.31）。
- KV と Mamba SSM キャッシュの量子化は HBM 占有を減らしデータ転送を最小化してデコードスループットを改善する。KV キャッシュは系列長に線形に増えるが Mamba SSM 状態のサイズは一定。Super 3.5 VL で新規なのは NVFP4 の KV キャッシュ量子化のアブレーションで、§4.5 で、NVFP4 の KV キャッシュと量子化 SSM の併用が受入基準を満たすことを示す（p.31）。
- 受入基準（最高の効率と最低の HBM 占有を狙いつつ満たす）: (a) 中央値の精度回復 99% 以上（複数 repeat にわたる NVFP4 と BF16 の評価スコア比の中央値）、(b) BF16 に対する verbosity の増加が 5% 以内。量子化した Lightning 3.5 の評価結果は §4.9、Super 3.5 VL は §4.10（p.31）。

##### 4.1 レシピ設計（p.31–p.32）

- 事前定義した 3 つの精度レシピ（Table 12）を探索した。リリースされたチェックポイントは積極的（aggressive）レシピで、NVFP4 の MoE と共有エキスパート GEMM、FP8 の attention 射影と Mamba 線形層。AutoQuant は感度駆動の混合精度の別アプローチとして探索した（p.31）。
- モデル全体の BPE（bits per element）は 8S/N で計算する。S は量子化スケールを含む保存テンソルペイロードのバイト数、N は vision・MTP・非量子化モジュールを含む元のパラメータ数。リリース版では S=74.987 GB、N=124.453 billion で 4.82 BPE（実行時キャッシュと活性化は除く）（p.31）。再計算: 8×74.987/124.453 = 4.8203 で一致。
- PTQ が候補レシピの初期精度を決め、QAD が量子化ギャップをさらに回復する。リリース版は事前定義の積極的 PTQ レシピ + SFT ベース QAD 200 イテレーション。BF16 重みの参照（これも FP8 KV キャッシュで提供）に対する中央値精度回復は 36 ベンチマークで 99.62%。各ベンチマークで、リリース版と BF16 それぞれについて完了した run を平均しスコア比を取り、ベンチマーク間の中央値を取る。トークン計測のある 36 ベンチマークで、ベンチマークあたり verbosity（合計の比）の平均は 0.44% 増。リリース版は FP8 KV キャッシュで評価され、KV キャッシュのアブレーションでは FP8 と NVFP4 で精度は同程度だった。量子化した boosted MTP も含む。積極的レシピ + QAD 回復を使う（p.31, p.32）。

Table 12 | レシピ階層ごとのモジュール別精度。Aggressive 列がリリース版レシピ。NVFP4 は e2m1 ベースの 4 ビット量子化、FP8 は e4m3、W4A16 は NVFP4 重みと 16 ビット活性化、+SR は確率的丸め。Reference 列は精度ポリシーであって完全なベンチマークのサービング構成ではない。非常に積極的な列は探索したが未リリース。モデル全体 BPE は量子化スケールと BF16 で保存するルーター重みを含む。Aggressive はリリース版チェックポイントの実測、他の列はポリシーに基づく推定（p.32, Table 12）。

| 層/軸 | BF16 | FP8 | Conservative | Aggressive | Very aggressive |
|---|---|---|---|---|---|
| (Vision path) C-RADIO encoder | BF16 | BF16 | BF16 | BF16 | BF16 |
| VL connector | BF16 | BF16 | BF16 | BF16 | BF16 |
| (Latent MoE) MoE+shared GEMM | BF16 | FP8 | NVFP4 (a) | NVFP4 | NVFP4 |
| Latent down/up proj | BF16 | FP8 | BF16 | BF16 | NVFP4 |
| Router/gate (compute) (b) | FP32 | FP32 | FP32 | FP32 | FP32 |
| (Attention) QKV/out proj | BF16 | FP8 | BF16 | FP8 | NVFP4 |
| KV cache | BF16 | FP8 | FP8 | FP8 | FP4 |
| BMM1 (QK^T) | BF16 | FP8 | FP8 | FP8 | FP4 |
| BMM2 (PV) | BF16 | FP8 | FP8 | FP8 | FP8 |
| (Mamba) Mamba linear | BF16 | FP8 | BF16 | FP8 | NVFP4 |
| Mamba SSM cache | FP32 | FP32 | FP32 | FP16+SR | FP16+SR |
| Mamba convolution | BF16 | BF16 | BF16 | BF16 | BF16 |
| (Embed/head) Embedding | BF16 | BF16 | BF16 | BF16 | BF16 |
| lm_head | BF16 | FP8 | BF16 | FP8 | W4A16 |
| Avg. BPE | 16.00 (c) | 8.10 (c) | 5.15 (c) | 4.82 | 4.64 (c) |

脚注: (a) 探索中は共有エキスパートに FP8 を検討した。Conservative の BPE 推定はすべての共有エキスパートが NVFP4 と仮定。(b) FP32 はルーターの計算を指し、チェックポイントの保存ではない。BPE はどの列も BF16 で保存するルーター重みを使う。(c) 各列の重みポリシーを対応するバックボーンと MTP モジュールに適用した推定値。MTP 固有の fusion 射影と normalization パラメータは BF16 のまま。リリース版 MTP は BF16 の attention 重みも保持し、その保存は実測 BPE に直接含まれる。リリース版ランタイムは FP32 の convolution キャッシュと FP16+SR の SSM キャッシュを使う（p.32, Table 12）。

##### 4.2 Post-training quantization（p.32–p.33）

- NVIDIA Model Optimizer で Nemotron 3.5 Super を NVFP4 に PTQ する。モデルは C-RADIO ビジョンエンコーダ、MoE 層ごとに 512 のルーティングエキスパートを持つハイブリッド Mamba/attention 言語バックボーン、MTP ヘッドからなる 120B パラメータ・12B 活性の MoE ビジョン言語モデル（p.32）。
- **キャリブレーションデータ**: 活性化スケールはテキストだけでなく画像・テキストペアのキャリブレーションセットで学習し、画像はビジョンエンコーダを通して、投影された視覚トークンを含む真の入力分布を言語モデルに見せる。post-training で使った SFT データをキャリブレーションコーパスにし、1,024 サンプルで較正する（p.33）。
- **キャリブレーション並列化**: パイプライン並列（一度に 1 GPU のみ稼働）・DP×EP・FSDP2 を検討し、DP×EP を選択。4 ランクがそれぞれ別の 256 サンプルを処理し 1,024 サンプルを網羅。512 のルーティングエキスパートはランクに均等に分割し、MTP エキスパートも同様。ビジョンエンコーダとプロジェクタ、dense attention 層、Mamba 層は複製して保持（パラメータの大半はエキスパート）（p.33）。
- **重みスケール選択**（固定の [[wiki/concepts/nvfp4|NVFP4 量子化]]階層で比較）: Max はスケールを観測した絶対最大値から決める。MSE は各ブロックスケールを FP8 スケール値をスイープして量子化誤差を最小化するよう選ぶ。MSE 4-over-6 は探索空間を狭めた MSE ベースの選択。Table 13 から MSE が Max・MSE 4-over-6 より精度回復で優れるので、PTQ と AutoQuant のレシピに MSE キャリブレーションを使う（p.33）。

Table 13 | 3 つのアルゴリズム（MSE・Max・MSE 4-over-6）で較正した aggressive 階層の精度。差分は BF16 ベースラインに対する値（p.33, Table 13）。

| ベンチマーク | BF16 | MSE | Max | MSE 4-over-6 |
|---|---|---|---|---|
| MMLU-ProX | 76.92 | 73.92 (−3.00) | 72.77 (−4.15) | 74.77 (−2.15) |
| GPQA-D w/o tools | 89.52 | 90.03 (+0.51) | 89.90 (+0.38) | 89.52 (±0.00) |
| APEX Shortlist | 88.56 | 86.97 (−1.60) | 87.37 (−1.20) | 88.70 (+0.13) |
| SciCode Subtask | 47.52 | 48.37 (+0.86) | 46.81 (−0.70) | 46.79 (−0.72) |
| SciCode Problem | 15.77 | 16.54 (+0.77) | 15.77 (±0.00) | 16.35 (+0.58) |
| AA-LCR | 69.00 | 68.06 (−0.94) | 66.50 (−2.50) | 67.00 (−2.00) |
| AA-Omni Acc. | 26.21 | 25.25 (−0.96) | 25.52 (−0.69) | 25.25 (−0.96) |
| AA-Omni Non-Halluci. | 70.09 | 71.19 (+1.10) | 71.98 (+1.89) | 71.50 (+1.41) |
| HLE w/o tools | 31.84 | 31.70 (−0.14) | 30.21 (−1.62) | 31.14 (−0.70) |
| Tau3 Banking | 19.46 | 20.10 (+0.64) | 18.94 (−0.52) | 18.94 (−0.52) |
| Baby Vision | 29.81 | 29.47 (−0.34) | 29.81 (±0.00) | 28.69 (−1.12) |
| V* w/o CI | 85.69 | 86.21 (+0.52) | 86.91 (+1.22) | 85.51 (−0.17) |
| Score Recovery | - | 100.06% | 98.58% | 98.15% |

##### 4.3 感度駆動の混合精度（AutoQuant）（p.33–p.34）

- ModelOpt AutoQuantize（AutoQuant）で、手書きの層ルールを感度制約付き混合精度探索に置き換える。各量子化可能モジュール i と候補形式 q ∈ {NVFP4, FP8, BF16} について、量子化に起因する出力誤差をタスク損失勾配の二乗で重み付けして感度 S_i(q) を推定し、min Σ_i S_i(q_i) s.t. Σ_i n_i·b(q_i) ≤ b̄·Σ_i n_i（式 3）を解く。n_i は重み数、b(q_i) は形式 q_i の保存オーバーヘッドのモデル化を含む、b̄ は目標実効ビット幅。Q/K/V 射影や MoE 層内のルーティングエキスパートのように同じ配備形式を共有すべき演算子は 1 つの探索判断にまとめる。ビジョンエンコーダ・キャッシュ量子化器・固定の MTP レシピは探索の外に置く（p.33, p.34）。
- 感度プロファイルは非常に不均一: lm_head が NVFP4 感度のほぼ半分を占め、次に感度が高いのは attention と Mamba の射影、MoE エキスパートは比較的頑健。候補の割り当てはこの階層に従い、NVFP4 をパラメータ支配的なエキスパート重みに集中させ、感度の高い attention と Mamba 射影には FP8 か BF16 を残し、lm_head は高精度を保持する（p.34）。

##### 4.4 Quantization-aware distillation（QAD）（p.34–p.35）

- **QAD の生徒（PTQ 初期化）**: PTQ チェックポイント（ModelOpt AutoQuant または固定レシピ PTQ、§4.2 と §4.3）から各 QAD 生徒を初期化し、量子化設定は既存の量子化参照チェックポイントから導出する。意図的な変更は KV キャッシュ形式のみで、量子化参照は FP8 KV キャッシュ、PTQ 生徒は NVFP4 KV 量子化を使う。したがって本節の結果はすべて NVFP4 KV キャッシュでの配備を指す。キャリブレーションは 512 のパック済みマルチモーダルサンプルで、可変長レコードを最大 524,288 トークンまでパックし、パッキングバッファは 5,000 のソースサンプルを含む。QAD 生徒初期化の PTQ ワークフローは 8 ノード（1 ノードあたり GB200 GPU 4 基、計 32 GPU）で、候補ごとに約 50 分（PTQ 候補あたり約 27 GB200 GPU 時間）（p.34）。
- **データブレンド**: post-training で使った SFT データ 100%（100% SFT）と、SFT 75% + 教師生成の RL ロールアウト 25% の 2 設定を検討。RL ロールアウトはソースレコードあたり 16 軌跡を [[wiki/concepts/vllm|vLLM]] でサンプルし、元の RL タスクワークフローを実行して環境・ツールのやり取りを保持する。プロンプト・会話履歴・ツール出力・事前埋めした応答プレフィックスのトークンはマスクする。ロールアウトの混合はアブレーションで僅かな利点しか示さなかった（p.34）。
- **QAD 実験設定**: 各実験は較正済み PTQ 生徒チェックポイントから新しいオプティマイザで開始。有効な量子化器を持つ言語モデル GEMM の重みだけを最適化し、他は凍結（トークン埋め込み・非量子化言語モデルパラメータ・正規化パラメータ・ビジョンエンコーダとプロジェクタ・MTP モジュールを含む）。ルーターバイアス更新は明示的に無効。量子化設定と較正済みの量子化器統計は PTQ チェックポイントから復元し、QAD 中は再較正しない。目的関数は KL ダイバージェンス。主たるハードターゲット CE 損失、MTP の CE 損失、MoE 負荷分散補助損失は無効にし、中間特徴蒸留損失も使わない。分散 AdamW（β1=0.9、β2=0.95、ε=10^-8）、weight decay 0.1、グローバルノルム 1.0 の勾配クリッピング。学習率は 9,100 の元ソースレコードで 0 から 5×10^-6 へ線形に上げ、以後は一定。QAD は 128 ノード（1 ノード GB200 4 基、計 512 GPU）で実行し、100 イテレーションで約 2 時間（量子化候補ごとに 1,024 GB200 GPU 時間）（p.34）。
- **QAD 結果**: 3 つの量子化レシピ（それぞれ上記のとおり PTQ と QAD のチェックポイントを生成）を評価: (a) AutoQuant の run が選んだ量子化設定に基づく 4.8 BPE の NVFP4 レシピ、(b) 同様に 4.8 BPE を目標とする AutoQuant に基づく 4.9 BPE の NVFP4 レシピ、(c) 固定の 4.82 BPE の NVFP4 レシピ（p.34, p.35）。
- 4.8 BPE レシピの結果（PTQ と、100% SFT・75/25 SFT/RL それぞれの QAD 200/400/600 イテレーションのチェックポイント）を示す。この初期評価スイープは BF16 側の最終版以前の版に基づく。Tables 14 と 15 が量子化モデルをその BF16 ベースラインと比べる。PTQ は BF16 精度の中央値 97.68% を保ち、完了トークン数は平均 0.22% 減。QAD は残る精度ギャップの多くを一貫して埋め、評価した設定で中央値スコア回復 98.36%〜99.18%。最良の精度・verbosity トレードオフは 100% SFT データで QAD 200 イテレーション後（中央値精度回復 99.18%、PTQ より 1.50 pt 高く、BF16 に対する合計完了トークン数は 1.11% 増のみ）。追加イテレーションは一様に有益ではなかった。100% SFT の実験では 100 イテレーションのチェックポイントが最良の精度・verbosity トレードオフ（原文のまま。直前の「200 イテレーションが最良」との整合は本文だけでは確認できない）、75/25 SFT/RL の実験は中間イテレーションのチェックポイントで最良。全体として、結果は 100% SFT データでの短い QAD 学習を支持し、最適な学習時間は選ぶデータミクスチャに依存することを示す（p.35）。

Table 14 | BF16 ベースライン、4.8-BPE MSE PTQ チェックポイント、100% SFT または 75/25 SFT/RL ミクスチャで学習した QAD チェックポイントの精度。高いほど良い（p.36, Table 14）。列の 100/0 は 100% SFT、75/25 は SFT/RL 混合。

| ベンチマーク | BF16 | PTQ | Iter.200 100/0 | Iter.200 75/25 | Iter.400 100/0 | Iter.400 75/25 | Iter.600 100/0 | Iter.600 75/25 |
|---|---|---|---|---|---|---|---|---|
| MMLU-ProX | 74.49 | 71.39 | 70.81 | 71.50 | 70.49 | 71.04 | 70.79 | 71.65 |
| GPQA-D w/o tools | 90.28 | 90.09 | 89.58 | 90.09 | 91.10 | 89.77 | 90.21 | 89.39 |
| APEX Shortlist | 89.36 | 86.04 | 89.49 | 88.30 | 88.30 | 89.10 | 88.03 | 88.96 |
| SciCode subtask | 48.25 | 48.43 | 48.75 | 47.84 | 48.31 | 47.30 | 48.58 | 47.38 |
| SciCode problem | 17.88 | 16.73 | 17.31 | 16.54 | 16.54 | 16.15 | 16.92 | 16.35 |
| AA-LCR | 70.00 | 68.38 | 69.00 | 67.88 | 68.81 | 68.38 | 68.00 | 68.50 |
| AA-Omni accuracy | 26.40 | 25.95 | 26.38 | 25.97 | 25.97 | 26.63 | 25.90 | 26.37 |
| AA-Omni non-halluc. | 67.93 | 69.14 | 67.51 | 66.89 | 67.74 | 67.33 | 68.20 | 67.18 |
| HLE w/o tools | 32.95 | 31.65 | 31.42 | 31.70 | 31.93 | 32.02 | 32.67 | 31.37 |
| Tau3 Banking | 21.65 | 20.10 | 19.72 | 19.46 | 20.49 | 22.04 | 20.23 | 20.23 |
| BabyVision | 31.01 | 28.78 | 30.67 | 28.69 | 28.61 | 29.47 | 30.93 | 30.58 |
| CharXiv-RQ | 81.03 | 81.10 | 82.07 | 81.33 | 81.93 | 80.73 | 81.73 | 81.10 |
| V* w/o CI | 85.51 | 86.39 | 84.82 | 84.47 | 85.51 | 86.74 | 85.86 | 87.09 |
| Score recovery median | 100.00% | 97.68% | 99.18% | 98.36% | 98.36% | 99.12% | 99.16% | 98.61% |

Table 15 | BF16 ベースライン、4.8-BPE MSE PTQ チェックポイント、QAD チェックポイントの平均完了トークン数。値が低いほど簡潔な生成。最終行はベンチマーク合計の完了トークン総数の BF16 ベースラインに対する変化（p.37, Table 15）。

| ベンチマーク | BF16 | PTQ | Iter.200 100/0 | Iter.200 75/25 | Iter.400 100/0 | Iter.400 75/25 | Iter.600 100/0 | Iter.600 75/25 |
|---|---|---|---|---|---|---|---|---|
| MMLU-ProX | 3381 | 3395 | 3286 | 3480 | 3389 | 3477 | 3411 | 3492 |
| GPQA-D w/o tools | 11991 | 12157 | 12548 | 13262 | 12975 | 12972 | 12477 | 12350 |
| APEX Shortlist | 61817 | 64980 | 64208 | 65010 | 64711 | 63650 | 66093 | 64762 |
| SciCode | 6594 | 6504 | 6513 | 6872 | 7040 | 6959 | 6912 | 6001 |
| AA-LCR | 4698 | 4206 | 4362 | 5100 | 4556 | 4200 | 4612 | 4258 |
| AA-Omni | 5825 | 4812 | 5533 | 6494 | 6122 | 5705 | 6221 | 6633 |
| HLE w/o tools | 37198 | 36863 | 37301 | 40480 | 39436 | 38240 | 38486 | 38300 |
| Tau3 Banking | 13712 | 13583 | 13798 | 13851 | 15488 | 13390 | 14526 | 14042 |
| BabyVision | 11456 | 10580 | 11905 | 11981 | 11114 | 11561 | 11619 | 11551 |
| CharXiv-RQ | 3496 | 2930 | 2726 | 3534 | 2681 | 3773 | 3238 | 3728 |
| V* w/o CI | 1267 | 1071 | 1048 | 1446 | 1093 | 1374 | 1373 | 1048 |
| Verbosity change | 0.00% | −0.22% | +1.11% | +6.24% | +4.44% | +2.39% | +4.67% | +2.93% |

##### 4.5 KV キャッシュ量子化の評価（p.35–p.36, p.40）

- FP8 と NVFP4 の両方を評価し、どちらも attention 層全体の key と value のキャッシュを対象とする。NVFP4 は 4 ビット E2M1 値を、16 要素ブロックごとに FP8 E4M3 スケール 1 つで保存し、テンソルレベルのスケールのオーバーヘッドを除き、キャッシュ要素あたり実効 4.5 ビット。FP8 の 8 ビットに対し、理想的な KV キャッシュのペイロードを 1−4.5/8 = 43.75% 削減する。これは保存量の計算で、実行時のメモリトラフィックやレイテンシの実測削減ではない。KV キャッシュの BPE はモデル全体のチェックポイント BPE（§4.1）とは別（p.35）。
- 評価の詳細: 参照は BF16 重み + FP8 KV キャッシュ。Table 18 の 2 構成は積極的 NVFP4 レシピ + QAD 200 イテレーションで、（一様な）NVFP4 または FP8 の KV キャッシュで評価した。各ベンチマークで完了した run を構成と参照それぞれ平均し、35 の構成対参照スコア比の中央値を取る。中央値精度回復は NVFP4 KV キャッシュ構成で 99.36%、リリース版の FP8 KV キャッシュ構成で 99.52%（同じ 35 ベンチマーク）（p.35, p.36）。
- NVFP4 KV キャッシュの実験は元の QAD チェックポイント（NVFP4 KV キャッシュ配備を狙った固定のバックボーン KV スケール値、1/6 付き）を使い、FP8 KV キャッシュの実験は KV スケールを含まず FP8 KV キャッシュ配備を狙うリリース版量子化チェックポイントを使う（vLLM は FP8 KV キャッシュ型の KV スケールを既定で 1.0 とする）。どちらも FP32 の Mamba convolution キャッシュと、確率的丸め付き FP16 の SSM キャッシュを使う。BF16 重み参照に対する中央値精度回復は重みとキャッシュ構成全体を反映し、KV 量子化だけの効果ではない。結果は、使った特定の量子化レシピで集計精度が概ね同等であることを示す。リリース版の量子化 NVFP4 チェックポイントは、NVFP4 KV の保存上の利点にもかかわらず、実行時効率とソフトウェアの準備状況を理由に FP8 KV キャッシュを既定とする。キーが FP8・バリューが NVFP4（またはその逆）の層別混合構成はこの比較で評価していない（p.36）。

Table 18 | 一様な NVFP4 KV キャッシュ対 FP8 KV キャッシュ構成。どちらも積極的 NVFP4 レシピ + QAD 200 イテレーション。中央値精度回復は FP8 KV キャッシュの BF16 チェックポイントに対する値（p.40, Table 18）。

| 指標/ベンチマーク | NVFP4 KV cache | FP8 KV cache |
|---|---|---|
| KV cache payload BPE | 4.5 | 8.0 |
| Median accuracy recovery (%) | 99.36 | 99.52 |
| MMLU-ProX | 74.47 | 73.76 |
| Baby Vision | 28.61 | 29.51 |
| CharXiv (RQ) | 80.30 | 79.88 |
| MathVision | 77.84 | 77.79 |
| MMLongBench-Doc | 62.22 | 62.82 |
| OCR Reasoning | 65.50 | 65.09 |
| OCRBench V2 EN | 67.78 | 68.34 |
| OCRBench V2 ZH | 59.26 | 59.03 |
| ScreenSpot Pro | 41.49 | 42.25 |
| Video-MME-v2 (w/o sub.) | 32.47 | 32.54 |
| V* (Without CI) | 85.51 | 85.95 |
| GPQA Diamond w/o tools | 89.49 | 89.90 |
| APEX Shortlist w/o tools | 87.30 | 89.36 |
| GDPVal | 55.62 | 55.74 |
| SciCode (subtask) | 46.91 | 46.61 |
| SciCode (problem) | 15.19 | 14.13 |
| AA-LCR | 68.16 | 67.69 |
| GraphWalks (≤1M) | 89.54 | 90.34 |
| AA-Omniscience Accuracy | 25.54 | 25.86 |
| AA-Omni Non-Hallucination | 72.32 | 72.33 |
| IFBench | 70.72 | 71.50 |
| HLE w/o tools | 30.63 | 31.44 |
| HLE Vision | 27.68 | 29.00 |
| SWE-Bench Verified | 70.53 | 71.07 |
| SWE-Bench Multilingual | 66.33 | 67.00 |
| [[wiki/entities/swe-bench-pro|SWE-Bench Pro]] | 50.93 | 51.30 |
| Tau2 Telecom | 69.35 | 73.19 |
| Tau2 Retail | 68.97 | 69.30 |
| Tau2-AA (Airline) | 75.75 | 75.75 |
| Tau3 Banking | 18.88 | 17.78 |
| WMT24++ (en→xx) | 52.28 | 51.94 |
| WMT24++ COMET | 84.67 | 84.76 |
| Terminal-Bench v2.1 | 60.67 | 62.78 |
| LCB v6 | 87.37 | 87.41 |
| NVIDIA Internal Chat Benchmark | 51.80 | 51.93 |

##### 4.4（続）最終 BF16 チェックポイントでの QAD 最終候補選定（p.35, p.38–p.39）

- 上の観察に基づき、最終 post-train BF16 チェックポイントでは QAD 実験を調整した: チェックポイント間隔を 100 イテレーションに短縮、100% SFT ブレンドのみ、QAD チェックポイントは 200・300・400 イテレーションで評価。これを先の 3 レシピ（4.8・4.82・4.9 BPE）それぞれで繰り返した。Tables 16 と 17 が最終候補選定に使った精度と verbosity の結果を示す（選ばれた候補チェックポイントはより広いベンチマークで徹底評価される）。追加の QAD イテレーションの効果はレシピ依存。4.8-BPE レシピでは 200 → 300 イテレーションで精度回復と verbosity の両方が改善し、合計トークン増加が 2.30% から 0.75% に減る。4.9-BPE レシピでも 200 → 300 でかなり良い回復となり、verbosity 変化が 1.79% から BF16 と同等になる。4.82-BPE レシピは異なる挙動で、200 イテレーションのチェックポイントが最強の精度回復（BF16 の中央値精度と verbosity にほぼ一致）で、300 イテレーションはやや精度が落ち、わずかに簡潔になる。全体として 4.82-BPE レシピの 200 イテレーションが最強の精度・verbosity トレードオフで、最有力候補。他 2 レシピからも最良候補を選び、最終段の全ベンチマーク評価に回した。400 イテレーションの QAD チェックポイントも評価したが Tables 16・17 では省き、候補選定は変えない。QAD の主たる利点は 300 イテレーションまでにほぼ飽和すると結果は示す（p.35）。

Table 16 | BF16 ベースラインと、4.8・4.82・4.9 BPE レシピから得た PTQ と QAD チェックポイントの精度。Q200 と Q300 はそれぞれ 200・300 イテレーション後の QAD チェックポイント。高いほど良い（p.38, Table 16）。

| ベンチマーク | BF16 Base | 4.8 PTQ | 4.8 Q200 | 4.8 Q300 | 4.82 PTQ | 4.82 Q200 | 4.82 Q300 | 4.9 PTQ | 4.9 Q200 | 4.9 Q300 |
|---|---|---|---|---|---|---|---|---|---|---|
| MMLU-ProX | 76.92 | 73.82 | 74.03 | 73.75 | 73.66 | 74.49 | 75.07 | 75.11 | 73.26 | 74.28 |
| GPQA-D w/o tools | 89.52 | 90.34 | 90.03 | 90.21 | 89.84 | 89.71 | 90.03 | 89.90 | 89.84 | 89.84 |
| APEX Shortlist | 88.56 | 89.36 | 86.84 | 88.96 | 88.16 | 87.10 | 90.03 | 88.43 | 88.70 | 88.96 |
| SciCode subtask | 47.52 | 48.22 | 46.88 | 47.31 | 47.33 | 49.08 | 48.58 | 48.17 | 46.69 | 47.44 |
| SciCode problem | 15.77 | 16.92 | 14.42 | 16.15 | 15.38 | 16.73 | 16.92 | 16.54 | 15.00 | 15.00 |
| AA-LCR | 69.00 | 67.50 | 68.44 | 67.69 | 67.63 | 69.38 | 68.06 | 68.19 | 69.19 | 68.81 |
| AA-Omni accuracy | 26.21 | 26.08 | 25.73 | 25.63 | 25.65 | 25.53 | 26.22 | 25.68 | 25.83 | 26.27 |
| AA-Omni non-halluc. | 70.09 | 71.57 | 70.95 | 70.34 | 71.01 | 71.81 | 69.88 | 71.24 | 70.89 | 70.77 |
| HLE w/o tools | 31.84 | 30.54 | 31.79 | 31.84 | 31.51 | 30.91 | 30.77 | 31.00 | 31.14 | 30.68 |
| Tau3 Banking | 19.46 | 19.46 | 18.43 | 17.78 | 19.07 | 18.56 | 17.40 | 20.10 | 18.94 | 18.30 |
| BabyVision | 29.81 | 29.90 | 30.07 | 29.30 | 28.78 | 29.47 | 28.87 | 29.04 | 28.69 | 29.38 |
| CharXiv-RQ | 80.93 | 80.73 | 80.23 | 80.40 | 80.27 | 81.03 | 80.83 | 80.73 | 80.53 | 80.40 |
| V* w/o CI | 85.69 | 84.99 | 86.56 | 86.04 | 85.69 | 86.91 | 84.29 | 84.99 | 85.34 | 86.74 |
| Score recov. median | 100.00% | 100.00% | 99.14% | 99.57% | 98.98% | 100.12% | 99.71% | 99.75% | 98.56% | 99.73% |

（最終行は OCR で表の外の 1 行テキストとして出力されていたため、値の順序（10 個）を列数と対応づけて列に割り当てた。割り当ての妥当性は Table 17 の verbosity 行と本文の記述（4.8: 2.30% → 0.75%、4.9: 1.79% → BF16 同等、4.82 の Q200 が最強）との整合で確認した。）

Table 17 | 4.8・4.82・4.9 BPE レシピの PTQ と QAD チェックポイントの平均完了トークン数。トークン数が低いほど簡潔。最終行はベンチマーク合計の完了トークン総数の BF16 ベースラインに対する変化（p.39, Table 17）。

| ベンチマーク | BF16 Base | 4.8 PTQ | 4.8 Q200 | 4.8 Q300 | 4.82 PTQ | 4.82 Q200 | 4.82 Q300 | 4.9 PTQ | 4.9 Q200 | 4.9 Q300 |
|---|---|---|---|---|---|---|---|---|---|---|
| MMLU-ProX | 3487 | 3498 | 3516 | 3508 | 3522 | 3441 | 3520 | 3509 | 3510 | 3537 |
| GPQA-D w/o tools | 14424 | 14553 | 15284 | 14802 | 14774 | 14709 | 14388 | 14943 | 14867 | 14765 |
| APEX Shortlist | 68401 | 66810 | 67748 | 67934 | 66830 | 66687 | 66721 | 66866 | 67717 | 64926 |
| SciCode | 6459 | 6960 | 7404 | 6904 | 6535 | 6782 | 6822 | 6972 | 7078 | 7205 |
| AA-LCR | 4444 | 4242 | 4367 | 4100 | 4280 | 4971 | 4153 | 4158 | 4319 | 4664 |
| AA-Omni | 4485 | 4382 | 4789 | 4623 | 4282 | 4458 | 4537 | 4310 | 4504 | 4584 |
| HLE w/o tools | 39253 | 39042 | 41512 | 40341 | 40494 | 40383 | 39610 | 39669 | 40701 | 40392 |
| Tau3 Banking | 12073 | 11856 | 11808 | 12555 | 12037 | 11701 | 12317 | 11871 | 12851 | 12258 |
| BabyVision | 11493 | 10743 | 11790 | 11508 | 11115 | 11357 | 10734 | 11348 | 11883 | 11796 |
| CharXiv-RQ | 3961 | 4235 | 4073 | 3558 | 3796 | 3955 | 3613 | 3829 | 4109 | 4582 |
| V* w/o CI | 876 | 1170 | 960 | 794 | 798 | 805 | 897 | 826 | 843 | 747 |
| Verbosity change | 0.00% | −1.10% | +2.30% | +0.75% | −0.53% | −0.06% | −1.21% | −0.62% | +1.79% | +0.06% |

（最終行の割り当ては、本文の記述（4.8 レシピの 200 → 300 イテレーションで 2.30% → 0.75%、4.9 で 1.79% → ほぼ同等）と整合する。）

##### 4.6 Attention と射影の精度（p.36–p.37, p.41）

W4A4 のルーティング/共有エキスパートと FP8 KV キャッシュを既定構成として、グローバル attention の射影・Mamba の射影・unembedding の 3 要素のアブレーションを行った。分かったこと（p.36, p.37）:

- MoE エキスパート重みが精度に主要な影響を持ち、FP4 量子化した latent 空間でトークン分布のドリフトを起こす。abstention（回答保留）の決定境界が量子化の影響を受けるほど脆いと、推論失敗時の暴走ループ生成に直結する。どの attention 射影の精度でも verbosity 膨張は回復しない。経験的には、MoE エキスパートの精度を上げることと RL ロールアウトでのファインチューニングがこの影響を緩和し得る（Appendix B.2）（p.36）。
- 長文脈検索は KV キャッシュ精度に支配されるので、attention 射影は大半のケースで精度への影響が小さい。ただし Table 19 は attention score dilution（量子化された attention score の単一の表現可能レベルを多数のキーで共有すること）が、32k 以上の文脈長での disambiguation を要するタスク（例: MRCR-128k）で顕著なことを示す。q/k/v 射影は BF16 を要しないが、テンソル単位 FP8 の動的範囲が attention ロジットの粒度を制約する。MXFP8 のブロック単位スケーリングが品質劣化の緩和に役立つ。attention の出力射影は構造的に露出しているが FP8 量子化に耐える（Appendix B.3）（p.36, p.37）。
- Mamba の出力射影も精度への影響は小さいが、その重みを FP4 に量子化すると生成長が膨らむ。入力活性化は別に露出しており、SSM ゲートは 0 に近いが厳密には 0 でない値を出し、FP4 の活性化量子化で 0 にフラッシュされる。回転（rotation）や高精度化は活性化側のこの影響を緩和し得るが、重みの再整合なしには verbosity 膨張を解決しない（Appendix B.4）（p.37）。
- unembedding の lm_head 重みは FP4 量子化しても精度は変わらない。ただし FP4 は stop か continue かのマージンの摂動を増幅する。生成トークンの verbosity を保つには lm_head を FP8 重み以上に保つべき（Appendix B.5）（p.37）。

Table 19 | 長文脈能力: distinction（C、内容）、disambiguation（P、位置）、aggregation（S、要約）。量子化モデルはすべて FP8 KV キャッシュ + W4A4 エキスパートで、q/k/v 射影精度のみ異なる。t = mean(Δ)/SE(Δ)。Δ はタスク平均のタスクごとの差で、標準誤差は rollout ではなくタスクにわたって取るので 4 行を直接比較できる。BF16 参照に対する Δ accuracy（pp）（p.41, Table 19）。

| ベンチマーク | Rollouts | q/k/v BF16 | q/k/v MXFP8 | q/k/v FP8 |
|---|---|---|---|---|
| GraphWalks (≤1M) [C,S] | 950×1 | −0.52 (t=−0.70) | +0.15 (t=+0.21) | −0.83 (t=−1.03) |
| MMLongBench-Doc [C,S] | 1091×3 | −0.76 (t=−1.42) | −0.90 (t=−1.81) | −0.34 (t=−0.61) |
| AA-LCR [S] | 100×16 | +1.12 (t=+0.89) | −0.12 (t=−0.10) | +1.56 (t=+1.19) |
| MRCR-128k [P] | 1470×3 | −2.81 (t=−3.90) | −2.65 (t=−3.61) | −3.63 (t=−4.97) |

##### 4.7 MTP の量子化（p.37–p.38, p.41）

- 草案化レイテンシを減らすため、Nemotron 3.5 Super NVFP4 チェックポイントの MTP モジュールを量子化する（Super のみ。Lightning の MTP モジュールは量子化しない）。MTP モジュールは attention 層と MoE 層を含み、自前の出力射影は持たない。リリース版は 1 つの lm_head を、ターゲット検証と MTP 草案化で共有する。プロファイルでは MoE エキスパートと lm_head が草案化レイテンシの大半を占める。そこで MTP エキスパートを NVFP4 W4A4 で量子化し、MTP attention の重みは BF16 のまま K/V BMM 量子化器だけ FP8 とする（p.37）。
- MTP 量子化の効果の分離にはバックボーンの固定が要る。BF16 MTP を持つ NVFP4 バックボーン（ドラフト長 7 で AL=4.612）に対し、MTP エキスパートを量子化すると AL=4.592 に下がる（Table 20）（p.37）。
- MTP と lm_head の量子化で得られる高速化を見積もるため、量子化バックボーン・GB200 1 基・ドラフト長 5 で草案化と検証のレイテンシをシミュレートした。MTP も lm_head も量子化しない場合、草案化は総レイテンシの 23.5% を占め、草案化レイテンシは MTP 49.6%・lm_head 51.4% に分かれる（原文のまま。合計が 101.0% になるが、丸めか原文の誤植かは確認できない）。したがって両者のレイテンシを量子化で減らすことは、AL の低下が大きすぎなければ総草案化時間の削減に有益。投影では、MTP 層の量子化で MTP のレイテンシが 47% 減り、lm_head を FP8 と W4A16 に量子化するとそのレイテンシがそれぞれ 49% と 71% 減ると見込まれる。ターゲットモデルの lm_head の量子化は、ターゲットロジットに直接効き、モデル品質に影響するため、当初はよりリスクが高いと見られた。フォールバックとして、ターゲットと MTP で別々の lm_head 精度の組み合わせを実験し、vLLM 0.30.0 に、この混合構成でモデルを提供するサポートを実装した（ターゲット lm_head を BF16 のまま、草案化には低精度 lm_head を使える）。AL の結果と期待される高速化は Table 20（p.38）。
- 最終的にターゲット lm_head の FP8 量子化が選ばれ、単一の FP8 lm_head がターゲット検証と MTP 草案化の両方を担うので別の出力ヘッドは不要。別精度のサポートは、ターゲット lm_head の量子化が品質を落とすモデル向けに残る（p.38）。
- **KV キャッシュの結合**: MTP はバックボーンと異なる KV キャッシュ精度を使えず、MTP の KV 精度はバックボーンに従う。これが AL を劣化させないことを経験的に確認しており、結合は品質のトレードオフではなく構造的な制約（p.38）。
- **構築**: リリース版チェックポイントは、boosted MTP（§3.7）を別に量子化して、選んだ量子化バックボーンへスプライスして作った（両者を 1 回で共量子化したのではない）。スプライスは MTP の重みとスケールを移し周辺設定は変えないので、元と先で MTP テンソル群の名前・形状・dtype が完全に一致している必要がある。MTP をバックボーンと共量子化すればこの結合は無くなり、今後のリリースでの好ましい方向（p.38）。

Table 20 | ターゲットモデルと MTP ドラフタの精度別の受理長（AL）と、ベースラインに対する投影高速化。SPEED-Bench qualitative split、温度 1 で測定。高速化は未量子化 MTP と lm_head を使う NVFP4 バックボーンに対する投影値。網掛け行が選択構成（原文では 6 行目〔Target LM head FP8・MTP Experts NVFP4・MTP LM head FP8、AL 4.063 / 4.520、投影高速化 1.127〕が網掛けで選択構成。p.41 のページ画像で確認した。本文の「ターゲット lm_head は FP8」と一致する。同ページ Table 19 の MRCR-128k 行は太字で、最大の劣化〔−2.81 / −2.65 / −3.63〕を示す）（p.41, Table 20）。

| Backbone | Target LM head | MTP Experts | MTP LM head | AL DL=5 | AL DL=7 | 投影高速化 DL=5 |
|---|---|---|---|---|---|---|
| BF16 | BF16 | BF16 | BF16 | 4.115 | 4.612 | - |
| NVFP4 | BF16 | BF16 | BF16 | 4.109 | 4.592 | 1 |
| NVFP4 | BF16 | NVFP4 | BF16 | 4.066 | 4.518 | 1.043 |
| NVFP4 | BF16 | NVFP4 | FP8 | 4.069 | 4.514 | 1.114 |
| NVFP4 | BF16 | NVFP4 | W4A16 | 4.031 | 4.469 | 1.136 |
| NVFP4 | FP8 | NVFP4 | FP8 | 4.063 | 4.520 | 1.127 |
| NVFP4 | FP8 | NVFP4 | W4A16 | 4.025 | 4.471 | 1.150 |

##### 4.8 並列ドラフタの量子化（p.39, p.42）

- MTP の量子化と同様の手順で、Nemotron Lightning 3.5 向けの DSpark（Cheng et al., 2026）モジュールと、Nemotron 3.5 Super 向けの LiLiCorr（Rusanovsky et al., 2026）モジュール（§5.7）に重みのみ PTQ を適用し、草案化効率を改善した。エッジデバイスなど低並行度のメモリ律速のシナリオでは、ドラフタのパラメータ読み込みのメモリオーバーヘッドが減るため、並列ドラフタは重み量子化の恩恵が大きいことを実験で確認した。Super では LiLiCorr の線形層を活性化 BF16 のまま NVFP4 にすると、受理長を有意に損なうことなく DGX Spark でスループットが 11% 向上した（Table 28）。さらに LM head を量子化するとスループットがもう 5% 向上した。DGX Spark で、ドラフタの精度と全体のスループットの両面でうまく働くモデル固有の量子化設定を特定した（詳細は Table 21）（p.39）。

Table 21 | DSpark と LiLiCorr のドラフトモデルで量子化した層の仕様（p.42, Table 21）。

| 層グループ | 量子化設定名 | 層種別 |
|---|---|---|
| General backbone | mlp.* | Gate/up/down projections |
| General backbone | fc | Fully connected projection |
| General backbone | lm_head | Language-model output head |
| DSpark-specific | markov_head.markov_w2 | Markov output projection |
| LiLiCorr-specific | lilicorr.context_proj | Context/hidden-state/token projections |
| LiLiCorr-specific | lilicorr.pass_hidden_proj | （同上） |
| LiLiCorr-specific | lilicorr.token_proj | （同上） |
| LiLiCorr-specific | lilicorr.attn_out_proj | Attention output projection |
| LiLiCorr-specific | lilicorr.mlp | LiLiCorr MLP projections |

##### 4.9 Lightning 3.5 の評価結果（p.39, p.42）

- Super 3.5 で述べた NeMo Gym の評価フレームワークで Nemotron 3.5 Lightning を評価する。BF16 と NVFP4 の両チェックポイントを FP8 KV キャッシュと FP32 Mamba SSM キャッシュで提供する。SSM キャッシュは、低バッチ（<4）の DGX Spark 用途で律速要因でないため FP32 のまま。W4A16 NVFP4 チェックポイントでは、ルーティングエキスパート・共有エキスパート・言語モデルの出力ヘッドが 4 ビット NVFP4 重み + 16 ビット活性化を使い、Mamba の入出力射影は FP8 重み・活性化、attention 射影は BF16 のまま。同じ PTQ/QAD 手順で W4A16 NVFP4 構成を選び、一致させた評価・サービング設定で BF16 と比較する。Table 22 は BF16 と W4A16 NVFP4 のスコアを比較し、中央値精度回復 99.24%、ベンチマーク横断の Ratio of Totals での verbosity 変化 −3.63%（評価結果は確率的サンプリングと該当する場合のジャッジのばらつきによる run 間変動があり、モデルカードの値と異なり得る）（p.39, p.40）。

Table 22 | Lightning 3.5 の BF16 対 W4A16 NVFP4。保存した評価ビューのスコアを使用。トークン列は元の軌跡あたり平均トークンを保持（p.42, Table 22）。

| ベンチマーク | BF16 tokens/trajectory | NVFP4 tokens/trajectory | BF16 acc. | NVFP4 acc. | Δ (pp) | Recovery (%) |
|---|---|---|---|---|---|---|
| (Agentic) SWE-Bench Verified | 24,569 | 23,414 | 52.20 | 52.20 | 0.00 | 100.00 |
| SWE-Bench Multilingual | 31,071 | 33,924 | 37.13 | 37.00 | −0.13 | 99.65 |
| Tau2 Telecom | 7,076 | 7,075 | 59.65 | 60.96 | +1.32 | 102.21 |
| Tau3 Banking | 19,107 | 17,998 | 9.90 | 9.48 | −0.41 | 95.83 |
| Terminal-Bench v2.1 | 76,219 | 69,523 | 24.44 | 22.05 | −2.39 | 90.22 |
| GDPval | 52,043 | 52,563 | 17.19 | 19.09 | +1.89 | 111.01 |
| PinchBench | 7,206 | 7,115 | 83.86 | 84.78 | +0.92 | 101.09 |
| BrowseComp | 142,589 | 138,151 | 39.50 | 39.50 | 0.00 | 100.00 |
| (Coding) SciCode (subtask) | 17,190 | 17,428 | 32.74 | 31.53 | −1.21 | 96.30 |
| (Reasoning and Knowledge) GPQA Diamond (no tools) | 15,552 | 14,394 | 76.45 | 75.38 | −1.07 | 98.60 |
| HLE (no tools) | 30,352 | 27,270 | 10.80 | 10.70 | −0.09 | 99.14 |
| AA-Omniscience Accuracy | 2,505 | 2,588 | 17.47 | 16.35 | −1.12 | 93.61 |
| AA-Omni Non-Hallucination | 2,505 | 2,588 | 68.88 | 69.20 | +0.32 | 100.46 |
| CritPt | 4,379 | 3,622 | 0.00 | 0.00 | 0.00 | - |
| (Long Context) AA-LCR | 7,679 | 7,388 | 52.38 | 50.00 | −2.38 | 95.47 |
| RULER-v1 (1M) | 22 | 21 | 91.52 | 90.83 | −0.69 | 99.24 |
| (Instruction Following and Chat Preference) IFBench (loose) | 13,069 | 11,422 | 72.00 | 74.04 | +2.04 | 102.84 |
| LM Arena Proxy | 3,401 | 3,496 | 12.06 | 11.10 | −0.96 | 92.01 |
| Median recovery | | | 99.24% | | | |
| Verbosity Change (Ratio of totals) Δ | | | −3.63% | | | |

脚注: スコア・差分・回復は表示のため小数 2 桁に丸めており、計算は丸め前のスコアで行う。CritPt の回復は BF16 スコアが 0 のため未定義で、中央値から除外（p.42）。

##### 4.10 Super 3.5 VL の評価結果（p.40–p.43）

- Super 3.5 の評価は §3.8 と同じ包括スイート。PTQ と QAD から生成した NVFP4 候補チェックポイントを評価し、BF16 ベースラインと比べて最も精度を保ち verbosity を維持する候補を選ぶ。評価とサービングのパラメータは BF16 と NVFP4 で共通（p.40）。
- 2 つの指標: Median Accuracy Recovery と Ratio of Totals Verbosity。前者は NVFP4 と BF16 のチェックポイントについて完了した run の精度を平均し、NVFP4 の平均を BF16 の平均で割った比をベンチマーク横断の中央値で報告する。後者は全軌跡・全 run で軌跡あたり出力トークンを平均し、チェックポイントごとにベンチマーク間で合計して、NVFP4 の合計の BF16 の合計に対する変化率を報告する（p.41）。
- Terminal-Bench は、エージェントが完了した rollout で軌跡あたり平均出力トークンが +0.2%、全 rollout の中央値で +0.8% だが、全 rollout の平均では +15.7%。約 4.5% の未完了の暴走軌跡（各約 700k（70 万）トークン）が平均を支配するためで、verbosity 指標の歪みを避けるため Terminal-Bench は未完了 rollout を除外している。含めた場合、Verbosity Change（Ratio of Totals）は 2.99% に増える（p.41）。
- run 間変動を考慮して、ベンチマークが指定する反復数に加え、各ベンチマークを 2 回走らせてスコアを平均した。Table 23 が FP8 KV キャッシュの BF16 と NVFP4 の評価をまとめる（p.41）。

Table 23 | Super 3.5 の BF16 対リリース版 NVFP4（ベンチマークスイート全体）。トークン列は軌跡あたり平均トークン。Δ と回復は精度から計算（p.43, Table 23）。

| ベンチマーク | BF16 tokens/trajectory | NVFP4 tokens/trajectory | BF16 acc. | NVFP4 acc. | Δ (pp) | Recovery (%) |
|---|---|---|---|---|---|---|
| (Agentic) SWE-Bench Verified | 22,353 | 21,166 | 71.10 | 71.07 | −0.03 | 99.95 |
| SWE-Bench Multilingual | 29,710 | 30,610 | 67.72 | 67.00 | −0.72 | 98.93 |
| SWE-Bench Pro | 25,630 | 25,036 | 51.78 | 51.30 | −0.48 | 99.08 |
| Tau2 Telecom | 5,784 | 5,659 | 73.19 | 73.19 | 0.00 | 100.00 |
| Tau2 Retail | 4,028 | 3,983 | 69.24 | 69.30 | +0.05 | 100.08 |
| Tau2-AA (Airline) | 5,426 | 5,224 | 76.50 | 75.75 | −0.75 | 99.02 |
| Tau3 Banking | 12,173 | 12,065 | 18.88 | 17.78 | −1.10 | 94.20 |
| Terminal-Bench v2.1 | 65,560 | 65,717 | 60.67 | 62.78 | +2.11 | 103.47 |
| GDPVal | 49,705 | 52,688 | 49.98 | 55.74 | +5.76 | 111.53 |
| (Coding) SciCode (subtask) | 6,621 | 6,796 | 47.13 | 46.61 | −0.52 | 98.89 |
| SciCode (problem) | 6,621 | 6,796 | 15.10 | 14.13 | −0.96 | 93.63 |
| LiveCodeBench v6 | 15,449 | 15,733 | 88.22 | 87.41 | −0.81 | 99.08 |
| BIRD (text2sql, no tools) | 637 | 573 | 59.58 | 60.60 | 1.02 | 101.71 |
| (Math and Science) GPQA Diamond (no tools) | 14,383 | 14,738 | 89.52 | 89.90 | +0.38 | 100.42 |
| APEX Shortlist (no tools) | 68,050 | 66,926 | 88.36 | 89.36 | +1.00 | 101.13 |
| HLE (no tools, text-only) | 39,253 | 40,170 | 31.79 | 31.44 | −0.35 | 98.91 |
| AA-Omniscience Accuracy | 4,373 | 4,549 | 26.20 | 25.86 | −0.34 | 98.70 |
| AA-Omni Non-Hallucination | 4,373 | 4,549 | 69.96 | 72.33 | +2.36 | 103.38 |
| CritPt | 7,347 | 7,111 | 10.86 | 11.71 | +0.85 | 107.83 |
| (Multimodal) Baby Vision | 11,839 | 11,634 | 29.60 | 29.51 | −0.09 | 99.71 |
| CharXiv (RQ) | 4,157 | 3,930 | 80.82 | 79.88 | −0.93 | 98.85 |
| MathVision | 7,434 | 7,585 | 78.16 | 77.79 | −0.37 | 99.52 |
| OCR Reasoning | 5,362 | 5,300 | 65.08 | 65.09 | +0.02 | 100.02 |
| OCRBench V2 EN | 1,860 | 1,919 | 68.12 | 68.34 | +0.22 | 100.32 |
| OCRBench V2 ZH | 2,688 | 2,867 | 59.15 | 59.03 | −0.11 | 99.81 |
| ScreenSpot Pro | 236 | 324 | 43.53 | 42.25 | −1.28 | 97.07 |
| Video-MME-v2 (w/o sub.) | 4,579 | 5,046 | 32.85 | 32.54 | −0.31 | 99.05 |
| V* | 855 | 732 | 85.60 | 85.95 | +0.35 | 100.41 |
| HLE (full) | 36,564 | 37,365 | 29.20 | 29.00 | −0.20 | 99.32 |
| MMLongBench-Doc | 3,365 | 3,484 | 62.82 | 62.82 | 0.00 | 100.00 |
| (Long context) AA-LCR | 4,601 | 4,228 | 68.62 | 67.69 | −0.94 | 98.63 |
| GraphWalks (≤1M) | 10,635 | 10,135 | 89.71 | 90.34 | +0.63 | 100.70 |
| (Instruction Following and Chat Preference) IFBench | 10,016 | 9,027 | 70.86 | 71.50 | +0.64 | 100.90 |
| NV Chat Benchmark | 3,835 | 3,977 | 52.67 | 51.93 | −0.74 | 98.60 |
| (Multilingual) MMLU-ProX | 3,478 | 3,460 | 76.91 | 73.76 | −3.15 | 95.90 |
| WMT24++ (en→xx) | 1,175 | 1,194 | 52.32 | 51.94 | −0.38 | 99.27 |
| WMT24++ COMET | 1,175 | 1,194 | 84.80 | 84.76 | −0.04 | 99.95 |
| Median recovery | | | 99.62% | | | |
| Verbosity Change (Ratio of totals) | | | +0.44% | | | |

（最終 2 行の値は OCR が表の外へ落としていたため、PDF 原本の pdftotext（p.43）で補完した。）

#### §5 推論（p.44–）

##### 5.0 概要・5.1 効率・5.2 プラットフォーム横断性能（p.44–p.45）

- Nemotron 3.5 Super は、リクエストがシステム指示・ツール定義・検索文脈を共有してその文脈を複数ターンにわたり拡張する、対話的で長文脈のエージェント型ワークロード向けに設計されている。サービング性能はピークスループットや単一リクエストのレイテンシだけでなく、対話的なユーザーあたり生成速度を保ちながらプレフィックス再利用を保つことにも依存する（p.44）。
- システム調整には 20 ターンの proxy ワークロード（1 ターンあたり入力 2,048・出力 1,024 トークン、共有プロンプトと過去の会話は以後のターンでプレフィックス再利用の対象）を使う。ユーザーあたり生成速度が 50 トークン/s 以上のサービング点を「usable」と呼び、その中で最高の集計出力スループットを探す。選ばれる動作点はプラットフォームとサービング構成に依存する（p.44）。
- このレジームはサービングスタックの 3 点を特に重視する: (1) 投機的デコーディングが実行再開位置を変える状況でも、ハイブリッド Mamba-Attention モデルでプレフィックス再利用が有効なままであること。(2) カーネル選択を、単一のグローバル方針より細かい粒度で制御できること（バランスの取れた動作点で最良のカーネルは、レイテンシ・スループット曲線の両端で勝つものとは限らないため）。(3) 同じモデルが、メモリ容量・帯域・量子化サポートの異なるアクセラレータに効率よく写像できること。これらを vLLM で扱い、効果を以下で特徴づける（p.44）。
- **5.1 効率（Figure 10）**: H100 と GB200 での 50k プレフィックス・20 ターン（各 2k/1k）の、50 tps/user での最大スループットと最小レイテンシ性能。vLLM、ReplaySSM 無効。下のグラフ値は PDF 画像と pdftotext の両方で確認した（p.44, Figure 10）。

| 構成 | 精度 | H100 80GB（NVFP4: W4A16）| GB200（B200 GPU）（NVFP4: W4A4）|
|---|---|---|---|
| 50 tps/user 以上での最大スループット（出力 tokens/s/GPU） | BF16 | 522（1.00×） | 1,778（1.00×） |
| | NVFP4 | 970（1.86×） | 4,324（2.43×） |
| 最小レイテンシでの生成 tokens/s/user | BF16 | 509.131（1.00×） | 587.453（1.00×） |
| | NVFP4 | 575.667（1.13×） | 764.863（1.30×） |

（再計算: 970/522 = 1.858、4,324/1,778 = 2.432、575.667/509.131 = 1.131、764.863/587.453 = 1.302 で倍率ラベルと一致。）

- **5.2 プラットフォーム横断**: A100・H100・B200・GB200・GB300、DGX Spark・DGX Station、RTX 級 GPU を含む NVIDIA のデータセンターとローカルシステムで検証した。これらは複数のアーキテクチャ世代・配備規模にまたがる。どこでも単一のサービング構成を課すのではなく、プラットフォームごとに量子化と投機的デコーディングを調整する。目的は共通で、50 出力 tokens/s/user 以上を維持しつつ 20 ターン proxy ワークロードで集計スループットを最大化すること（p.44）。
- **Figure 11（p.45）**: 同規模の Qwen モデルとの比較。20 ターン agentic proxy ワークロード（1 ターン入力 2K・出力 1K）で、tps/user ≥ 50 での各モデルの最大スループット。比較は同一ワークロード・チェックポイント・精度・システム構成で行い、50 出力 tokens/s/user 未満の点は集計スループットが高くても usable 領域から除外する。値（PDF 画像と pdftotext で確認、p.45, Figure 11）:

| プラットフォーム | qwen3.5-122b-a10b | qwen3.8-flash-next | nemotron-super-3.5 |
|---|---|---|---|
| NVIDIA H100（最大出力スループット TPS/GPU） | 424.94（1.00×） | 752.95（1.77×） | 988.87（2.33×） |
| NVIDIA GB200 | 1,854.35（1.00×） | 2,282.73（1.23×） | 4,331.88（2.34×） |

（再計算: 988.87/424.94 = 2.327、752.95/424.94 = 1.772、4,331.88/1,854.35 = 2.336、2,282.73/1,854.35 = 1.231。Super 対 Qwen3.8 Flash-Next の比は H100 で 988.87/752.95 = 1.31、GB200 で 4,331.88/2,282.73 = 1.90。論文本文が謳う「Qwen3.5 の 2.34×・Qwen3.8 Flash-Next の 1.90×」は GB200 の値。ただし Figure 10 の GB200 NVFP4 の 4,324 と Figure 11 の 4,331.88 は別の run/構成による近い値で、差の理由は本文から確認できない。）

- **性能モデリングと分析**（p.45）: 論文の内部性能モデルは、Figure 11 の優位を、Nemotron 3.5 Super がリクエストごとの状態をどう扱うか、1 回のデコードステップが何トークンを生むか、エキスパートがどれだけのデータを交換するか、に帰する。各デコードステップで重みは 1 回読まれバッチ全体で共有される一方、各リクエストは自身の KV キャッシュと再帰状態を読んで更新し、それらも GPU メモリに常駐しなければならない。したがってスループットは、各リクエストがトークンを 1 つ作るコストの安さと、重み読み込みのコストを何リクエストで分け合えるかに依存する。
  - Qwen モデルと同様に Nemotron 3.5 Super はハイブリッドだが、attention 層が少なく、key-value ヘッドは狭く、残りの系列混合は、状態が文脈とともに増えない Mamba-2 層に任せる。そのためエージェントセッションが履歴を蓄積するときの、リクエストあたりメモリの増え方がはるかに遅い。これらの長さでは各 Qwen3.8 リクエストがより多くの GPU メモリを要し、GPU に載るリクエスト数が減って、各重み読み込みを分け合う数が限られる。Qwen3.8 の sparse attention は 1 ステップで読む KV キャッシュ量を減らすが、保存すべき量は減らさない。Qwen3.5 は Qwen3.8 とほぼ同量の KV キャッシュを保存し毎ステップそのすべてを読むので、各リクエストのコストがメモリと帯域の両面で Nemotron 3.5 Super のリクエストより高い。
  - MTP ヘッドは、確率的ドラフトサンプリング下で両 Qwen モデルより高い平均受理長に達する（Table 9）ので、各ステップがリクエストあたり多くのトークンを生む。[[wiki/concepts/latent-moe|LatentMoE]] は Qwen モデルの隠れ状態より小さい latent ベクトルを交換するので、トークンあたりの expert-parallel 通信が減る。Nemotron 3.5 Super のデコードでの大きなリクエストあたりコストは Mamba 状態の更新で、投機的デコーディングは、受理されるトークン数が事前に分からないため、ステップで検証される全トークンについて書き出す。ReplaySSM（§5.4）がこのトラフィックと必要メモリを減らす。

##### 5.3 プレフィックス再利用と投機的デコーディング（p.46）

- ハイブリッドモデルのキャッシュチェックポイントは粗い。純 attention モデルではプレフィックス再利用は小さなキャッシュページに保存した 1 トークンごとの KV 状態で表されるが、ハイブリッドモデルはさらに、計算を再開する位置の再帰 Mamba 状態を復元する必要がある。この状態は層の系列全体の要約を保持し、キャッシュ位置あたり attention の KV エントリよりはるかに大きい。vLLM は attention と Mamba のキャッシュグループのキャッシュページサイズをバイトサイズで揃える。対象の Mamba-2 モデルでは、Mamba キャッシュページ 1 つは attention KV キャッシュ約 4K トークン分以上のバイトを占める。結果として Mamba 状態は通常、attention KV 状態よりはるかに粗いトークングリッドで保持される（p.46）。
- この粒度は、プレフィックスキャッシュと投機的デコーディングの併用時に問題になる。ターゲットモデルがトークン T までのプレフィックスキャッシュヒットを得たとする。トークン T+1 を草案化するにはドラフタがトークン T のターゲットの中間隠れ状態を必要とするが、プレフィックスキャッシュにあるのは attention の KV 状態とチェックポイントされた Mamba 状態であり、その中間隠れ状態ではない。vLLM は、直近に保存された Mamba チェックポイントからターゲットモデルを再開してそれを再構成する。Mamba ブロックが L_page トークンにわたる場合、最寄りの再開可能状態は T−L_page にあり得て、トークン T の隠れ状態を復元するためだけに T−L_page から T までのトークンをターゲットモデルが再生（replay）する必要がある（p.46）。
- これを、投機的デコーディングの再生境界の近くに追加の Mamba キャッシュページを任意に保持することで改善した。例えば 16 トークンの細粒度プレフィックス一致単位を使うワークロードなら、追加のチェックポイントを T−L_page でなく T−16 付近に置ける。次のリクエストは Mamba ブロック全体ではなく最後の 16 ターゲットトークンだけを再生する。スケジューラとキャッシュマネージャが共同で共有プレフィックス境界の有効なチェックポイントを選んで公開し、古い再帰状態を避け、Mamba ページ 1 つを追加する代わりにターゲットの再計算を大きく減らす（vLLM PR #53945）。問題は非 SSM モデルでは目立たない（キャッシュページが数トークンしかまたがらず、前のページ境界からの再生が安価なため）。また再帰状態の小さい他のハイブリッド SSM モデルより Nemotron 3.5 Super で重要で、Mamba-2 のキャッシュページのフットプリントが大きいと L_page が大きくなり、細かいチェックポイントで回避できる仕事が増える。この仕組みはプレフィックスキャッシュと投機的デコーディングを合成可能にし、前者は繰り返しの prefill を除き、後者は prefill 後のターゲットのデコードステップ数を減らす（p.46）。

##### 5.4 目標動作点でのカーネル制御（p.46–p.48）

- **量子化ごとの GEMM バックエンド選択**: 飽和時のスループットを最大化するカーネルは、中間バッチサイズでのエンドツーエンド結果が最良とは限らない。目標はまさにこの中間レジームで、高い集計スループットを得るのに十分なバッチングをしつつ 50 出力 tokens/s/user 以上を保つ必要がある。混合精度チェックポイントは異なる量子化方式の線形層を含み得て、その GEMM 形状と最良バックエンドは異なる。したがって単一のプロセス全体のバックエンド選択は、独立に調整すべき判断を結合してしまう。グローバルな線形バックエンドは既定のままで、カーネル設定が特定の量子化方式（例: NVFP4 W4A16 層に専用バックエンドを選び、他の線形層はプラットフォーム既定のまま）に対して上書きできる。この細かい制御で、別々のモデル成果物を保守せず、すべての量子化層を同じ経路に通すことも強いずに、量子化方式とアクセラレータごとに最もよくサポートされた GEMM 実装を配備側が選べる。サービング構成が可搬になり、Hopper・Blackwell・コンパクトなシステムが、同じモデルとワークロード水準の目的を保ったまま異なるバックエンドマップを使える（vLLM PR #51204）（p.46, p.47）。
- **SSM キャッシュ量子化のための checkpointing replay**（Nemotron v3 Ultra の技術レポートの示唆から生まれた推論性能改善）: Mamba-2 層のデコードステップで、非投機的デコードでは再帰状態 S とトークンごとの入力（key ベクトル k、value ベクトル v、減衰スカラー α、query ベクトル q）があり、新しい再帰状態は S_new = α·S_old + kᵀv、出力は o = q·S_new。投機的デコードでは入ってくる T トークン分の入力についてこれを行い、いくつ受理されるか分からないので取り得る新状態をすべて書き出す。このためデコードは極端にメモリ律速になり、メモリ容量の制約から batch_size × draft_length も制限される（p.47）。
- 「checkpointing replay」を実装した。チェックポイント状態 S_ckpt を保存し、チェックポイント以降に見た k_i・v_i・α_i を小さなバッファに保存する。S = (Πα_i)·S_ckpt + Σ_i (Π_{j>i+1} α_j)·k_iᵀ v_i であるため、S_ckpt に含まれる以上の量子化誤差なしに状態をオンデマンドで再構成できる。棄却されたトークンはカウンタを減らすだけで扱い、新しい入力はバッファに追記する。出力トークンの生成には、状態を再構成するか、（説明のため α 項を無視すると）qS = qS_ckpt + Σ_i (q k_iᵀ) v_i という関係を使って直接より安価に出力を生成できる。バッファが満杯になったら、状態を再構成して書き出すことで「flush」または「fold」する。投機的デコードでは履歴に受理済みトークンのみを含め、そのステップのトークンが新しい履歴バッファの先頭になる（p.47）。
- これは状態の書き込みをバッファ長で償却し、ステップあたりの状態関連メモリトラフィックを T+1 からおよそ 1+1/L（L はバッファ長）へ減らす。乱数生成・確率的丸め・スケーリング計算など、状態の書き込みに伴う計算オーバーヘッドも償却できる。特に投機的デコードでは、得られる式は部品を入れ替えた chunked prefill によく似る。chunked prefill と同様に FLOP コストは増えるが、[[wiki/concepts/cuda|CUDA]] コアの仕事（行列ベクトル積と外積）を Tensor コアへ移せるので実際の計算時間は減る。まとめると、IO 律速の演算でのメモリトラフィック削減、仕事を Tensor コアへ移すことによる計算時間削減、量子化の頻度が減ることによる量子化誤差削減、より大きなバッチサイズと投機長の実現（TensorRT-LLM PR #14203）。この技法は Dao lab で並行かつ独立に発見され、そこでは ReplaySSM と呼ばれ（Liou et al., 2026 とブログ記事）、のちに論文と vLLM への導入で協働した（p.47）。
- Table 24 は 16 ステップの ReplaySSM バッファと既定の KV キャッシュ dtype を使い、単一の NVIDIA GB200 GPU 上で Nemotron Super 3.5 の ReplaySSM 有効・無効を比較する。選択した一致構成にわたって、ReplaySSM は出力スループットを 4.7–6.4%、ユーザーあたり生成スループットを 6.4–12.5% 改善する。ワークロードは 20 ターン、共有プレフィックス 51,200 トークン、ターンあたり入力 2,048・出力 1,024 トークン（p.47）。

Table 24 | 1 基の GB200 上で vLLM を動かす Nemotron Super 3.5 の ReplaySSM OFF/ON（16 ステップバッファ）。MTP は投機トークン数、TPS は tokens/s。Gain は OFF に対する値で、丸め前に計算。N/A は非最適値。結果は個別の測定（p.48, Table 24）。

| Conc. | MTP | Output TPS/GPU OFF | ON | Gain | Gen. TPS/user OFF | ON | Gain |
|---|---|---|---|---|---|---|---|
| 64 | 3 | 4,374 | 4,628 | +5.8% | 80.2 | 86.0 | +7.2% |
| 64 | 4 | 4,458 | 4,729 | +6.1% | 81.6 | 86.9 | +6.4% |
| 64 | 5 | 4,632 | 4,856 | +4.8% | 83.0 | 89.9 | +8.4% |
| 64 | 7 | 4,629 | 4,846 | +4.7% | 81.3 | 91.5 | +12.5% |
| 128 | 1 | 4,566 | 4,859 | +6.4% | 38.1 | 41.9 | +10.0% |
| 128 | 4 | N/A | 5,728 | N/A | N/A | 49.1 | N/A |

（丸め後の値からの再計算では Gain が表と 0.1 pt 程度ずれる行がある（例: Conc.64・MTP4 の user あたり 6.5%、MTP5 の 8.3%）が、表の注記どおり Gain は丸め前の値からの計算。abstract の「最大 4,856 output tokens/s/GPU」は Conc.64・MTP5・ReplaySSM ON の値と一致する。）

##### 5.5 Mamba チェックポイントのコスト削減（p.48）

- **内部 prefill チェックポイント**: aligned Mamba キャッシュモードでは、再利用可能な再帰状態をキャッシュブロック境界で実体化する必要がある。スケジューリング経路は prefill ステップをその境界で終わらせ、プロンプトの残りのために追加のモデル順伝播を発行することでこれを強制できる。必要な状態は作れるが、この分割は固定の順伝播オーバーヘッドを繰り返し、attention・MoE・ルーティング・テンソル並列通信の経路をもう 1 回通る。内部 prefill チェックポイントは当初 vLLM で Kimi K3 向けに実装され、その成果の上に、共有のチェックポイントビルダーとエクスポータを Mamba-2 向けに適応した（PR #57329）。Mamba スキャンは論理チャンク境界で中間の再帰状態をすでに実体化している。適応した経路は、論理チャンクが望むキャッシュ境界で終わるよう手配し、そこで状態と畳み込みウィンドウを取り出し、全プロンプトが 1 回のモデル順伝播に収まったままそのチェックポイントを paged キャッシュに書く。チェックポイントの後に追加の順伝播が要ったプロンプトを、再利用可能な Mamba 状態を犠牲にせず 1 回の順伝播で処理できる（p.48）。
- まとめ: これらの変更は Nemotron 3.5 Super の配備で最も重要なレジーム（共有され増えていく文脈・対話的なデコード速度・スループット・レイテンシのフロンティアの有用な部分から選んだハードウェア固有の構成）を狙う。プレフィックスを意識した投機的デコーディングは繰り返しの prefill とデコードの仕事の両方を減らし、量子化ごとのバックエンド選択は、バランスの取れた動作点を調整するのに必要なカーネル選択を公開し、内部 Mamba チェックポイントはワークロードが依存する再利用可能状態の作成コストを減らす（p.48）。

##### 5.6 NVIDIA Vera Rubin での分離サービング（p.48–p.49）

- Nemotron 3.5 Super VL NVFP4 チェックポイントを NVIDIA Dynamo と vLLM で NVIDIA Vera Rubin（VR200）GPU 上に、モデルインスタンスあたり GPU 1 基（テンソル並列なし）で提供する。ワークロードは SWE-bench Pro のトレースによるマルチターンのエージェント型コーディングセッションの再生で、長い文脈とターン間の高いプレフィックス再利用を持つ。投機的デコーディングは MTP ヘッドで、受理長は 4.06 に固定・ドラフト長 5。usable な点は、出力速度の中央値が 50 tokens/s/user 以上かつ time to first token（TTFT）の中央値が 5 s 未満。この目標を満たす最高スループットの負荷での GPU あたり出力 tokens/s を報告する（p.48）。
- 各 11 GPU の 2 配備を比較する。aggregated は 11 の独立インスタンスが各自 prefill と decode を行い、KV キャッシュを意識したルーターが各リクエストをインスタンスに送る。disaggregated は 7 GPU を prefill 専用、4 GPU を decode 専用にし、prefill の後に KV キャッシュを prefill GPU から decode GPU へ移す（p.48, p.49）。

Table 25 | 11 基の NVIDIA VR200 GPU 上で Dynamo と vLLM を使う Nemotron 3.5 Super VL NVFP4 の最良の usable な点。ワークロードは SWE-bench Pro のエージェント型コーディングセッションの再生。usable な点は出力速度中央値が 50 tokens/s/user 以上、TTFT 中央値が 5 s 未満。Disaggregated は 7 prefill + 4 decode GPU。TPS/user と TTFT は中央値。MTP は受理長 4.06 に固定・ドラフト長 5（p.49, Table 25）。

| Deployment | Conc. | TPS/GPU | TPS/user | TTFT (s) |
|---|---|---|---|---|
| Aggregated | 616 | 2969 | 96.6 | 0.49 |
| Disaggregated | 528 | 3276 | 155.9 | 1.12 |
| Gain | | +10.3% | +61% | |

（再計算: 3276/2969 = +10.3%、155.9/96.6 = +61.4%。）

- disaggregated は aggregated より GPU あたり出力 tokens/s が 10.3% 多い（Table 25）。最良点でユーザーあたり出力速度中央値も 61% 高い。TTFT 中央値は 0.49 s から 1.12 s に増えるが目標の 5 s を大きく下回る。prefill と decode が GPU を共有しなくなり、decode GPU は decode ステップ間に長い prefill が入らず、より大きな decode バッチを走らせられる、と説明する（p.49）。
- **精度とカーネル**: 両配備とも次のエンジン設定を使う。重みは NVFP4、KV キャッシュは FP8、Mamba 状態キャッシュは §4 と同じく確率的丸め付き FP16。コンパイラは各 attention 演算をその出力の量子化と融合する。エンジンは完全・区分的なモデルステップの CUDA graph を取得する。decode attention では GPU の仕事の 1 ウェーブが、リクエストあたり KV キャッシュの 1〜2 分割しか許さないことがある。multi-wave KV split は KV キャッシュをさらに分割し、仕事を複数ウェーブで走らせる。このオプションを FlashInfer（PR #6331）と vLLM（PR #61077）に追加した（p.49）。
- **投機的デコーディングとキャッシュ再利用**: MTP ヘッドが 1 ステップで 5 トークンを草案化する。プレフィックスキャッシュは KV キャッシュのブロック境界で Mamba 状態を保存し、複数リクエストが共有するプレフィックスに追加チェックポイントを置く。vLLM のオプション（disable_eagle_block_drop）は、投機的デコーディング有効時にキャッシュヒットが最後の完全ブロックを保持できるようにする。各 aggregated インスタンスと各 prefill GPU は、ホスト（CPU）メモリに 240 GiB の KV キャッシュ階層も持ち、GPU キャッシュが追い出した後も以前のターンのプレフィックスを保持する（p.49）。
- **ルーティング**: 各ワーカーが KV キャッシュのイベントを公開し、ルーターはどのキャッシュブロックをどのワーカーが持つか分かる。セッションアフィニティでセッションの全ターンを同じワーカーに送るので、後のターンはそのキャッシュにプレフィックスを見つける。disaggregated 配備では NIXL が KV キャッシュを prefill GPU から decode GPU へ移す（p.49）。

##### 5.7 並列ドラフタによる投機的デコーディング（p.49–p.54）

- ネイティブ MTP ヘッド（§2.1, §3.7）に加え、低並行度のサービング（デコードが強くメモリ帯域律速）を狙うスタンドアロンのドラフタとして、Nemotron 3.5 Super 向けの LiLiCorr（Rusanovsky et al., 2026）を公開する。これは Nemotron 3.5 Lightning 向けの先行する並列ドラフタ研究（別個の DFlash（Chen et al., 2026a）と DSpark（Cheng et al., 2026）チェックポイントを学習・公開）に基づく。Lightning 3.5 の DFlash は非因果の全系列 grouped-query attention を使い、公開 DSpark は全層でスライディングウィンドウ attention と head ごとの attention sink を持つ因果 grouped-query attention を使う。公開には、W4A16 PTQ（§4.8）と、DSpark Markov ヘッドの vLLM 最適化も要した（p.49, p.50）。
- 想定する低並行度のレジームでは、ドラフトトークンのブロックの検証は 1 トークンの生成と同程度のコストなので、高速化は受理長とドラフト生成のレイテンシで共同決定される。再帰 MTP ヘッドは 1 パスで 1 トークンを草案化するのでレイテンシはドラフト長とともに増えるが、並列ドラフタは全ドラフトトークンを 1 回の順伝播で提案し、そのレイテンシはドラフト長にほぼ依存しない。MTP はモデルチェックポイントの一部で追加重みを要さないが、DFlash・DSpark・LiLiCorr はこのレジームを狙う別のドラフタチェックポイント（p.50）。
- 並列ドラフタは各ブロック位置（スロット）の周辺分布で学習されるので、各スロットで独立に選んだトークンは個別にはもっともらしくても全体としては首尾一貫しないことがある。DSpark は半自己回帰設計でこれに対処する: ドラフタ本体を並列に保ち、前のスロットで草案化されたトークンからの低ランク遷移で各スロットのロジットにバイアスをかける軽量な逐次ヘッドを加える。完全な DSpark 設計では、別の confidence ヘッドが各ドラフトプレフィックスが受理される確率を推定し、サービングエンジンがリクエストとシステム負荷に応じて検証長を適応させる。Lightning 3.5 の公開は軽量な Markov 補正を使い、この confidence ヘッドを省いた。LiLiCorr は代わりに軽量な 1 パスの correlation ヘッドでスロット間の適合性を採点する（p.50）。

###### 5.7.1 Super3.5 向け LiLiCorr の学習（p.50–p.53）

- **概要**: B−1 個の各ドラフトスロットで、LiLiCorr はドラフタ本体の周辺分布の上位 K トークンを候補として残し、結果の (B−1)×K の候補格子を小さな [[wiki/concepts/transformer|Transformer]] で共同処理するので、各候補がブロック内の他のすべての候補の文脈で表現される。スロット s の k 番目の候補（k=1..K、s=1..B−1）に対し、ヘッドは単位ノルムの out ベクトル o_{s,k} と in ベクトル i_{s,k} を出す。スロット 0 はターゲットが最後に確定したトークンを持ち、すでに固定なのでスロット 0 の唯一の候補で、out ベクトル o_{0,1} を 1 つ持つ。スロット s の候補 k とスロット s+1 の候補 k′ の適合性は、前者の out ベクトルと後者の in ベクトルのコサイン類似度: φ(s,k,k′) = σ·cos(o_{s,k}, i_{s+1,k′})、s = 0..B−2（式 4、σ は固定スケール）。スロット s で確定した候補の添字を ĉ_s（ĉ_0=1）とすると、ブロックは左から右へ確定され、各スロットは確定済みの直前の候補と最も適合する候補を選ぶ: ĉ_s = argmax_k φ(s−1, ĉ_{s−1}, k)、s = 1..B−1（式 5）。確率的ドラフトサンプリングでは、各スロットは代わりにリクエストの温度でヘッドの候補上の分布から引く。すべてのベクトルはヘッドの 1 パスから得られ、式 4 のペアワイズスコアはバッチ行列積に帰着するので、逐次なのは辿り（walk）だけで、追加のネットワーク評価は要らない。検証は不変なので、ターゲットの出力分布は厳密に保たれる（p.50）。
- **セットアップ**: ドラフタ本体と LiLiCorr ヘッドを NVIDIA Model Optimizer（ModelOpt）で共同学習し、この規模のターゲットに合うストリーミング構成を使う。ターゲットの言語モデルのレプリカを vLLM で BF16 提供し、各々テンソル並列 4 で、捕捉した 5 つのターゲット層の隠れ状態と最終隠れ状態を 64 基のトレーナー GPU へストリームする。後述の目的関数が要するターゲットの次トークン分布は、トレーナー上でターゲット自身の LM head を通した最終隠れ状態から再構成するので、ターゲット本体はトレーナーランクに複製されない。ドラフタはブロック B=8 位置（ドラフトスロット 7 つ）を使う。ドラフタ本体の 5 層それぞれは、DFlash2（Inco AI, 2026）に着想を得たグループ化動的畳み込みで attention と MLP のサブレイヤを包み、ブロックが並列のまま隣接スロットが局所情報を交換できるようにする。LiLiCorr ヘッドは原著の構成を保つ。結果のドラフタは 1.13B パラメータで、うち 37M がヘッド（p.50, p.51）。
- **目的関数**: 原著は DFlash の指数的位置減衰で重み付けした、ターゲットが生成した学習応答のトークンに対するクロスエントロピーでドラフタ本体を学習する。この論文はそのレシピから離れ、MTP boosting（§3.7）と同様に、ストリームされた隠れ状態から得られるターゲットモデル M の次トークン分布全体 p_M を蒸留し、同じ減衰を保つ。学習ブロックが学習系列 x の位置 t から始まりスロット 0 に x_t があるとき、スロット s はプレフィックス x_{<t+s} からトークン x_{t+s} を予測し、損失は L_DFlash = −Σ_{s=1}^{B−1} w_s Σ_{v∈V} p_M(v|x_{<t+s}) log p_{θ,s}(v)、w_s = exp(−(s−1)/β)（式 6）。V は語彙、p_{θ,s} はパラメータ θ のドラフタ本体がスロット s で予測する V 上の周辺分布、β は減衰を決める。損失は各系列から位置をサンプルしたブロックで平均する。定数を除きこれは p_M から p_{θ,s} への順方向 KL。学習応答は温度 1 でサンプルされるので、応答トークンがターゲットの最尤トークンとは限らない。全分布は、貪欲検証が試すターゲットの最尤トークンと、サンプリング検証が試す分布の形の両方を教師する（p.51）。
- c_s ∈ {1..K} を、スロット s で選ばれた候補の添字（c_0=1）とする。ヘッドは各スロットで、前のスロットで選ばれた候補を条件とする K 候補上の分布 P_{θ,ψ}(c_s=k | c_{s−1}) = softmax_k φ(s−1, c_{s−1}, k) を定義する（式 7、ψ はヘッドのパラメータ）。ヘッドの入力が p_{θ,s} の下の候補の対数確率とドラフタ本体の隠れ状態を含むので、分布は θ にも依存し、ヘッドの損失項はドラフタ本体も学習する。g_s を、正解トークン x_{t+s} が K 候補に含まれるときのその候補の添字（g_0=1）とする。ブロックの oracle プレフィックスは、正解トークンを含むスロット 1..m が連続する最長の先頭区間で、S は学習バッチの全ブロックの oracle プレフィックス上のスロットを集めたもの。ヘッドは正解の前任者で teacher-forcing され、そのクロスエントロピー項は原著と同じ: L_CE = −(1/|S|) Σ_{s∈S} log P_{θ,ψ}(c_s = g_s | c_{s−1} = g_{s−1})（式 8）（p.51）。
- 原著は L_CE を、ターゲットが正解より低く順位づける候補にヘッドが割り当てる確率を、ターゲットの対数確率の差に比例して罰する distractor penalty で補う。この論文はそれを較正項に置き換える。q_{s,k} = p_M(v_{s,k}|x_{<t+s}) をスロット s の k 番目の候補のトークン v_{s,k} のターゲット確率、q̄_{s,k} = q_{s,k}/Σ_{k′} q_{s,k′} を K 候補上での再正規化とする。較正項は q̄ からヘッドのスロットごとの分布へのクロスエントロピー: L_cal = −(1/|S|) Σ_{s∈S} Σ_{k=1}^{K} q̄_{s,k} log P_{θ,ψ}(c_s = k | c_{s−1} = g_{s−1})（式 9）。distractor penalty は、ターゲットが正解以上に順位づける候補にのみ全確率を置く任意の分布で最小化される。較正項は逆に、各スロットの候補上でのターゲットの再正規化分布 q̄ という一意の最小化点を持つ。これは、温度 1 で各ドラフトトークンをヘッドのスロットごとの分布から引く確率的ドラフトサンプリングで重要になる。ドラフタ本体とヘッドは L = L_DFlash + λ_CE L_CE + λ_cal L_cal（式 10、重み λ は Table 27）で共同学習する（p.51, p.52）。
- **データ**: 2 段階で学習し、段階とも表 26 の 12 の Nemotron post-training データセットの同じ 6.32M（632 万）プロンプトを使い、応答を生成してストリーミングターゲットとなるチェックポイントだけが異なる。第 1 段は post-SFT の Nemotron 3.5 Super チェックポイント、第 2 段はリリース版の post-RL チェックポイントで、ドラフタが提供対象モデルの隠れ状態と出力分布に適応するようにする。第 1 段では各サンプルのアシスタントターンのランダムなサブセットを再生成し、各サンプルは再生成したターンで終わる。第 2 段ではすべてのアシスタントターンを再生成する。生成は推論あり・温度 1.0・top-p 0.95、新規トークン 8,192 までに制限。ユーザーターンとツール結果は原文のまま保持し、ツールは実行しない。損失は常に再生成した最終アシスタントターンにのみ適用。第 1 段は 4,096 トークンのウィンドウ、第 2 段は 8,192 トークンのウィンドウで学習する。フィルタ後、第 1 段は 567 万会話・226 億トークン（うち 149 億が学習ウィンドウ内）を残し、第 2 段は生成した 1,820 万サンプルのうち 1,101 万・356 億トークン（うち 349 億がウィンドウ内）を残す（p.52）。

Table 26 | 両学習段階のプロンプトソース。フィルタ後、第 1 段は 5.67M 会話・22.6B トークン（うち 14.9B が 4,096 トークンの学習ウィンドウ内）を保持し、第 2 段は生成した 18.2M サンプルのうち 11.01M・35.6B トークン（うち 34.9B が 8,192 トークンの学習ウィンドウ内）を保持する。† は chat 200K、code 全 175K、math 200K、STEM 100K のプロンプトに、独・西・仏・伊・日それぞれ 25K のプロンプトを加えたもの（p.52, Table 26）。

| データセット | 分割 | プロンプト数 |
|---|---|---|
| Nemotron-Competitive-Programming-v1 | InfiniByte | 1,174,694 |
| Nemotron-SFT-Agentic-v2 | interactive agent, search, tool calling | 991,900 |
| Nemotron-SFT-Instruction-Following-Chat-v2 | reasoning on | 929,237 |
| Nemotron-Post-Training-Dataset-v2 | chat, code, math, STEM, multilingual† | 800,000 |
| Nemotron-RL-Super-Training-Blends | RLHF, RLVR, SWE | 479,303 |
| Nemotron-SFT-OpenCode-v1 | all six subsets | 460,254 |
| Nemotron-Instruction-Following-Chat-v1 | chat, structured outputs | 430,978 |
| Nemotron-SFT-SWE-v2 | agentless, SWE | 256,254 |
| Nemotron-Science-v1 | MCQ, RQA | 226,334 |
| Nemotron-SFT-Math-v3 | subsample | 200,000 |
| Nemotron-SFT-Multilingual-v1 | subsample | 200,000 |
| Nemotron-SFT-Competitive-Programming-v2 | Exercism, text-to-SQL | 175,808 |
| Total | | 6,324,762 |

（12 行の合計を再計算し 6,324,762 と一致した。）

- **ハイパーパラメータ**: 第 1 段はランダム初期化から、1 エポック 88,539 ステップ × 3 エポック = 計 265,617 ステップ、4,096 トークンのウィンドウ。第 2 段は第 1 段終了時のフル精度重みから初期化し、オプティマイザとスケジュールを新たに初期化して 500,000 ステップ（1 エポック 172,037 ステップの約 2.9 エポック）、8,192 トークンのウィンドウ。ターゲットは第 1 段で 4 レプリカ、第 2 段で 8 レプリカで提供する。Table 27 は原著の構成との比較（p.52, p.53）。再計算: 88,539×3 = 265,617、500,000/172,037 = 2.91 で一致。

Table 27 | Nemotron 3.5 Super 向け LiLiCorr の学習構成（原著との比較）（p.53, Table 27。PDF 画像と pdftotext の両方で確認済み）。

| 設定 | 原著（Rusanovsky et al., 2026） | Nemotron 3.5 Super |
|---|---|---|
| ブロックサイズ（ドラフトスロット） | 16 (15) | 8 (7) |
| スロットあたり候補数 K | 8 | 8 |
| ヘッド層数・幅・heads・FFN | 2, 1024, 8, 2048 | 2, 1024, 8, 2048 |
| コサインスケール σ | 8 | 8 |
| 本体の key-value heads | 8 | 8 |
| 本体の畳み込み（kernel, group） | なし | 2, 16 |
| 本体の損失 | クロスエントロピー | 蒸留、式 (6) |
| 位置減衰 β | 7 | 4 |
| ヘッド損失 | 0.25 L_CE + 0.25 L_dist | 0.05 L_CE + 0.45 L_cal |
| オプティマイザ | AdamW | AdamW |
| 学習率 | 6×10^-4 | 8×10^-4 |
| スケジュール | 線形、4% ウォームアップ | 一定、1,000 ステップのウォームアップ |
| Weight decay、勾配クリッピング | 0, 1.0 | 0, 1.0 |
| グローバルバッチ、系列長 | 64, 3,120 | 64, 4,096 / 8,192（第 1/2 段） |
| 系列あたりサンプルするブロック数 | 512 | 512 |
| 学習エポック（第 1 段 + 第 2 段） | 6 | 3 + 2.9（500K ステップ） |
| 精度 | BF16, FP32 master weights | BF16, FP32 master weights |
| ハードウェア | 64× H100 | 96× GB200（学習 64・ターゲット 32） |

- **評価**: SPEED-Bench の qualitative split（880 プロンプト、11 カテゴリに各 80）で評価。ドラフタは vLLM の LiLiCorr 統合で、ドラフト長 7・並行度 64 で提供する。サンプルごとの受理長（AL = 1 回の検証ステップで受理されるトークン数、ターゲットが寄与するトークンを含む）を、各リクエスト内で平均してからリクエスト間で平均して報告する。temp=0 は貪欲デコーディングで、ドラフタは式 5 の walk を確定する。temp=1（top-p 0.95）は式 7 の確率的ドラフトサンプリング。両設定とも 3 シードの平均と標準偏差を報告する。検証には、推論で最も有用なので組み合わせで重要という理由で、NVFP4 版 Nemotron 3.5 Super を使う（p.53）。
- ドラフタは最大 8,192 トークンのウィンドウで学習されるので、attention はより長い文脈に外挿せず、適応なしでは入力長に対し受理が急激に劣化する。そこで全ドラフタ層で直近 8,192 位置にスライディングウィンドウ attention をかけて提供し、クエリ-キー間距離が学習時に見た範囲を超えないようにする。ウィンドウより短い入力ではフル attention と同一。SPEED-Bench qualitative のほぼ全サンプルがウィンドウ内に収まるので、Table 28 の数値は実質フル attention のもの（p.53）。

Table 28 | LiLiCorr の SPEED-Bench qualitative split での平均受理長（AL）。ドラフト長 7、vLLM・並行度 64・8,192 トークンのスライディングウィンドウ attention で提供し、NVFP4 Nemotron 3.5 Super で検証。temp=0 は貪欲デコーディング、temp=1 は top-p 0.95 の確率的ドラフトサンプリング。いずれも 3 シードの平均と標準偏差（p.54, Table 28）。

| カテゴリ | BF16 ドラフタ temp=0 | BF16 ドラフタ temp=1 | NVFP4 ドラフタ temp=0 | NVFP4 ドラフタ temp=1 |
|---|---|---|---|---|
| coding | 5.70±0.01 | 5.31±0.08 | 5.65±0.03 | 5.29±0.04 |
| rag | 5.67±0.01 | 5.29±0.03 | 5.69±0.05 | 5.33±0.01 |
| multilingual | 5.56±0.04 | 5.13±0.12 | 5.53±0.02 | 5.04±0.02 |
| Summarization | 5.38±0.01 | 4.96±0.07 | 5.37±0.01 | 4.96±0.02 |
| Math | 4.94±0.05 | 4.54±0.14 | 4.93±0.02 | 4.56±0.09 |
| Reasoning | 4.83±0.00 | 4.49±0.08 | 4.87±0.01 | 4.54±0.02 |
| qa | 4.38±0.02 | 4.01±0.04 | 4.37±0.03 | 4.03±0.03 |
| Stem | 4.15±0.02 | 3.71±0.08 | 4.11±0.03 | 3.69±0.06 |
| Humanities | 3.99±0.04 | 3.54±0.08 | 3.94±0.01 | 3.51±0.06 |
| Writing | 3.99±0.03 | 3.57±0.12 | 3.92±0.01 | 3.58±0.02 |
| Roleplay | 3.87±0.02 | 3.50±0.03 | 3.78±0.01 | 3.46±0.02 |
| Overall | 4.77±0.01 | 4.37±0.06 | 4.74±0.01 | 4.36±0.01 |

##### §6 結論（p.53–p.54）

- Nemotron 3.5 Super と Lightning は、大規模蒸留・長文脈学習・ネイティブ MTP を通じて、強い能力と効率的な推論を兼ねる。Super はさらに Indic 継続事前学習とエージェント型ソフトウェア工学 mid-training を含み、SFT・RL・専門教師学習・MOPD の包括的な post-training でマルチモーダルエージェントへ変わる。Lightning は効率的配備向けに最適化された軽量な text-only の post-training（p.54）。
- 結論の数値: Indic 継続事前学習でインド言語ベンチマークが最大 9.82 pt、最終 Super は SWE-bench Pro で 51.78%（約 4.6 倍少ない活性パラメータで Nemotron 3 Ultra を上回る）、テスト時スケーリングで Terminal-Bench 2.1 が 62.7% から 71.9%。効率面では post-training の MTP boosting で受理長が貪欲デコーディングで 10.1%、確率的ドラフトサンプリングで 21.8% 向上、NVFP4 量子化は BF16 に対する中央値精度回復 99.52%、GB200 上で評価した対話的なエージェント型ワークロードで Qwen3.8 Flash-Next の 1.9 倍のサービングスループット（p.54）。再計算: 4.718/4.287 = +10.05%、4.612/3.787 = +21.78% で一致。
- 注意: 結論の NVFP4 の中央値回復 99.52% は Table 18 の FP8 KV キャッシュ構成（35 ベンチマーク）の値で、abstract と §4.1・Table 23 の 99.62%（36 ベンチマーク）とは別の集計。論文自身は食い違いを説明していない（p.54, p.32, p.36, p.43）。
- モデルチェックポイント・データセット・補助レシピとクックブックを公開してオープンなエージェント AI システムの研究開発を支える、と結ぶ（p.54）。

#### 付録 A–C（p.66–p.79）

##### 付録 A 長文翻訳（p.66–p.67）

- Figure 12 | PG19 テストセット 100 冊の書籍レベル翻訳スコア。モデルに各書籍をドイツ語・スペイン語・フランス語・イタリア語・日本語・中国語へ翻訳させ、計 600 翻訳を SEGALE パイプラインで採点する。棒グラフの値（PDF 画像と pdftotext で確認、縦軸は Mean COMET-QE / SEGALE）: Nemotron 3 Super 120B 0.450、DeepSeek V4 Flash 284B 0.672、Nemotron 3.5 Super 120B 0.684、Qwen 3.5 122B 0.715（p.66, Figure 12）。つまり Qwen 3.5 122B が最高、Nemotron 3.5 Super は Nemotron 3 Super を +0.234 上回るが Qwen 3.5 122B には届かない（差の計算は筆者）。

Table 29 | PG19 長文翻訳データの言語とトークン分布（p.66, Table 29。PDF 画像・pdftotext で確認）。

| Side | Language | Records | Tokens |
|---|---|---|---|
| Source | English | 4,335 | 258,667,792 |
| Target | Japanese | 785 | 64,757,505 |
| Target | Chinese (Simplified) | 786 | 55,994,705 |
| Target | Italian | 757 | 51,381,730 |
| Target | Spanish (Mexico) | 766 | 49,770,267 |
| Target | German | 728 | 48,193,156 |
| Target | French | 513 | 29,178,759 |
| Target total | | 4,335 | 299,276,122 |

（Target 6 行の合計: records 4,335、tokens 299,276,122 で一致を確認。）

Table 30 | FinePDFs-Edu 長文翻訳データの言語とトークン分布（p.67, Table 30）。

| Side | Language | Records | Tokens |
|---|---|---|---|
| Source | English (Latin) | 1,031 | 451,571,611 |
| Source | Spanish (Latin) | 173 | 74,851,307 |
| Source | French (Latin) | 112 | 46,515,356 |
| Source | Mandarin Chinese (Han) | 85 | 31,270,147 |
| Source | Japanese | 37 | 16,259,086 |
| Source total | | 1,438 | 620,467,507 |
| Target | Italian | 97 | 49,297,516 |
| Target | Vietnamese | 83 | 38,620,351 |
| Target | Danish | 71 | 38,607,034 |
| Target | Norwegian Bokmål | 72 | 38,171,425 |
| Target | Portuguese (Brazil) | 76 | 37,615,920 |
| Target | Indonesian | 72 | 37,144,561 |
| Target | Japanese | 78 | 36,626,127 |
| Target | Finnish | 69 | 35,973,396 |
| Target | Portuguese | 70 | 35,528,679 |
| Target | Korean | 81 | 35,360,466 |
| Target | Dutch | 66 | 35,240,892 |
| Target | French | 69 | 35,112,951 |
| Target | German | 66 | 34,144,385 |
| Target | Thai | 72 | 34,013,548 |
| Target | Spanish | 65 | 32,888,083 |
| Target | Swedish | 60 | 31,457,768 |
| Target | Turkish | 62 | 31,304,928 |
| Target | Hindi | 75 | 28,435,582 |
| Target | Chinese (Simplified) | 55 | 26,234,775 |
| Target | Arabic | 62 | 22,652,904 |
| Target | English | 17 | 6,900,594 |
| Target total | | 1,438 | 701,331,885 |

（Source・Target の各小計を再計算し、records 1,438 と tokens 620,467,507 / 701,331,885 に一致した。）

##### 付録 B 事後量子化のアブレーション（p.68–p.75）

###### B.1 暴走ループ: 切り詰められた rollout の終了失敗（p.68）

- 長い推論自体は欠陥ではなく、エージェント型ワークロードの長い推論は主にコード実行・ツール呼び出し・結果の読み戻しといったプロービング。モデルの abstention（回答保留）は 2 つの機構で失敗し得る: ハルシネーションを生む知識崩壊と、意味的な暴走ループとして見える終了失敗を生む推論崩壊。定性的には、暴走ループは失敗した否定証明として認識できる。網羅的調査から否定的結果を認証できないモデルが、確定した結論を自信を持って再び開き、循環する。したがって終了しないエージェントは、より長い呼び出しではなく、通常の長さの呼び出しを多く出し、呼び出しごとの統計は安定している。やがて rollout の最後の推論が長さ方向に爆発するか、切り詰め率が上がる（p.68）。
- 暴走ループは、文脈の壁まで走って終了に失敗するモデルを追跡しつつ、推論箇所を事後に読んで同定した。Table 31 は直ちに測れる 2 量を報告する: 切り詰め（出力上限に達するモデル呼び出しを少なくとも 1 つ含む rollout の割合）と rollout あたり出力長。この 2 量の組合せは有用な早期警戒指標。例えば tau3-banking は MOPD 前に切り詰め率 20.9%・rollout あたり出力 35,173 トークンで、19.7% の暴走ループ失敗（153/776 rollout）を検出した。MOPD 後は切り詰め率が 0.3%・rollout あたり出力 13,669 トークンに減り、捕捉された暴走ループ失敗は 1 件のみ（p.68）。

Table 31 | MOPD 前と MOPD の rollout あたり出力長と切り詰め（どちらも BF16）。OSL はユーザーシミュレータを除くポリシーモデル呼び出しの rollout 合計。post-training の RL は非終了のテールを除いたのであって、ベースラインの verbosity ではない（p.68, Table 31）。

| ベンチマーク | モダリティ | Rollouts | ISL(k) | OSL(k)/rollout | Trunc.% |
|---|---|---|---|---|---|
| Baby Vision | vision | 388×3 | 0.5 | 42.3→11.2 (0.27×) | 39.0→1.9 |
| CharXiv (RQ) | vision | 1,000×3 | 3.1 | 11.8→3.3 (0.28×) | 9.2→0.6 |
| MMLongBench-Doc | vision | 1,091×3 | 75.0 | 10.8→3.0 (0.28×) | 9.9→0.4 |
| OCR Reasoning | vision | 1,069×3 | 1.5–1.6 (a) | 16.8→5.2 (0.31×) | 13.7→0.6 |
| OSWorld | vision/agentic | 361×3 | — | 13.6→5.1 (0.38×) | 1.2→0.0 |
| Tau3 Banking | text/agentic | 97×8 | — | 35.2→13.7 (0.39×) | 20.9→0.3 |
| AA-Omniscience | text | 600×10 | 0.1 | 10.0→5.6 (0.56×) | 1.9→0.3 |
| SciCode | text | 65×8 | 3.0–3.1 (a) | 7.2→6.5 (0.90×) | 0.0→0.0 |
| AA-LCR | text | 100×16 | 108.0 | 4.7→4.7 (1.00×) | 0.0→0.2 |
| Tau2-AA | text/agentic | 278×8 | — | 5.0→5.1 (1.03×) | 0.0→0.0 |

脚注 (a): 評価ハーネスの更新により ISL が異なる。

###### B.2 FP4 重み量子化は stop か continue かのマージンを揺らす（p.68–p.70）

量子化モデルは基盤モデルの暴走ループ挙動を引き継ぎ、量子化はそれを悪化させ得る。MOPD 前のモデルで、非 attention コンポーネントのアブレーションにより切り分けた（p.68, p.69）:

- ルーティング/共有エキスパート NVFP4 → FP8: tau3-banking で暴走が 28.2% → 17.9% に下がり、BF16 参照の 19.7% を下回る。出力 verbosity は 2.7σ で 21.5% 減。エキスパート重みが無実でないことを示す。
- エキスパート活性化 → BF16: 暴走はほぼ 0 の変化。注目した 5 ベンチマーク（mmlongbench-doc・scicode・tau3-banking・tau2-AA・AA-LCR）すべてで出力 verbosity が下がる。終了失敗の担い手としての活性化経路を排除する。
- lm_head を BF16 に戻す: 終了の回復は捕捉されない。暴走ループの源としての最終出力トークン生成を排除する。
- W4A4 エキスパート GEMM の出力誤差: 相対 L2 ノルム誤差は BF16 に対し 7.5–22.9% と推定され、40 の MoE 層のうち 39 層で 10% 超、平均で 15%。「小さな摂動は無視できる」を排除する。
- Mamba 出力射影 → W4A16: tau3-banking で出力 verbosity が 2.4σ で 18.5% 増加し、暴走率と知識 abstention はどちらも影響を受けない。

- これらを合わせ、犯人はエキスパート重みの量子化だと仮説する。エキスパート重みを FP8 に引き上げると MOPD 前モデルの暴走ループが緩和され、MOPD 後のモデルの量子化は、FP4 エキスパート重みでも暴走ループの退行なしに verbosity を回復する。Mamba の結果は MOPD 後のチェックポイントにも引き継がれ、出力射影を W8A8 に保つ量子化レシピに対し W4A16 は 6 ベンチマーク全部でより冗長になる（付録 B.4）。FP4 エキスパート重みの摂動は情報を壊さないので、知識 abstention は全実験で影響を受けない。AA-Omniscience の non-hallucination は 5 つのアブレーション全体で 0.991× から 1.022× の範囲にとどまり、BF16 の 68.4% に対して 67.8% と 69.9% に相当する（p.69）。
- **スタックのどこで: 判断は弱い信号に乗っている**。Table 32 は各 MoE 層の出力をルーティングエキスパートと共有エキスパートに分解し、α=‖routed‖/‖layer‖、β=‖shared‖/‖layer‖とする。この大きさの分析は層 59 での交差を示す: ルーティングエキスパートの寄与がおよそ半分になり共有エキスパートが上昇し、層 59〜83 のほぼ全層で共有エキスパートが支配的になる。BF16 と FP4 量子化エキスパート重みが MOPD 前モデルから暴走ループ効果を生むかどうかで rollout を分けると、暴走ループが起きるときは後半の帯域でルーティングエキスパートの寄与が相対的に弱い明確な傾向が見られ、この効果は BF16 と FP4 量子化の両方に現れる。例えば BF16 エキスパートだけがループする rollout では、ルーティングエキスパートの寄与は BF16 で 0.055、FP4 量子化エキスパートで 0.093、逆に FP4 量子化エキスパートだけがループする rollout では BF16 で 0.091、FP4 で 0.061。FP4 重み量子化の誤差は一様であることも特筆される: FP4 エキスパート重みの BF16 に対する相対誤差は 0.087、FP8 エキスパート量子化は全層で 0.027。弱いルーティング寄与はループ状態の特徴で、低振幅の信号の下では FP4 量子化の反転はマージンの範囲内に限られる（多くの継続が入れ替え可能な箇所で起き、反転は知識を変えずに出力生成の向きを変える）。stop か continue かの判断自体は普通の継続とは大きく離れているが、通常の位置で止まる確率の小さな変化が、長い生成にわたって終了を減衰させる。5 ベンチマークで精度が平坦なまま verbosity が動くのもそのため（p.69）。
- 一方で MOPD は、停止のための潜在的な支えを、FP4 量子化ノイズに耐えるほど強化する。MOPD ではこれらの rollout のうち 776 件中 1 件だけがループし、同じプロンプトで寄与は 0.081 と 0.077 に回復し、β は上昇した 0.16 のままで、FP4 エキスパート重み量子化後でも 0.081 と 0.078 で、暴走ループ失敗は 3 件のみ報告される。Table 33 は unembedding の判断を直接読むことで確認する: </think> が実際に出力される位置で P(stop) は 0.99、他では 10^-9 以下で、FP4 エキスパート重みが終了を失わせることはない。FP4 エキスパートは摂動の向きに影響する: MOPD 前の 23 rollout 中 17 で停止から遠ざかる向きに動くが、MOPD では 24 中 20 で停止へ向かう向きに動く。暴走 rollout 自体では、MOPD 前のピーク停止確率の中央値は 0.043 で推論ブロックが閉じないが、MOPD は中央値 0.729 に達し 10 件中 6 件でブロックを閉じる。GEMM 誤差は大きさだけを捉え分布とバイアスを捉えないので、この差を捉えられなかった（p.69, p.70）。

Table 32 | L59〜L83 の 12 MoE 層におけるルーティング（α）と共有（β）エキスパートの寄与。各 tau3-banking プロンプトが、MOPD 前 BF16 rollout と MOPD 前 FP4 rollout で暴走ループを生んだかどうかで分割。MOPD rollout は BF16 で暴走ループ失敗 1 件、FP4 で 3 件。L59 より前のすべての MoE 層は、MOPD 前か MOPD か、BF16 か FP4 かにかかわらず 0.031 以内で一致（p.70, Table 32）。値は α/β。

| MOPD 前の暴走 BF16 | FP4 | pre-MOPD BF16 | pre-MOPD FP4 | MOPD BF16 | MOPD FP4 |
|---|---|---|---|---|---|
| No | No | 0.100/0.137 | 0.097/0.146 | 0.100/0.142 | 0.097/0.140 |
| No | Yes | 0.091/0.144 | 0.061/0.162 | 0.092/0.149 | 0.092/0.147 |
| Yes | No | 0.055/0.161 | 0.093/0.139 | 0.081/0.164 | 0.081/0.161 |
| Yes | Yes | 0.059/0.151 | 0.063/0.155 | 0.077/0.160 | 0.078/0.155 |

Table 33 | tau3-banking の stop か continue かの判断、lm_head 出力での P(stop)。ここでは Table 39 と反対の介入を分離するため lm_head は BF16 のまま。最初の 3 行は </think> が出力された rollout で測定し、最後の 2 行は MOPD 前で暴走ループを起こした rollout で測定。二項の両側方向検定: p = 2^{1−n} Σ_{i=k}^{n} C(n,i)、n rollout 中 k（p.70, Table 33）。

| | pre-MOPD | MOPD |
|---|---|---|
| 停止位置と他位置での P(stop)（中央値） | 0.994 vs. 2.0×10^-9 | 0.996 vs. 6.5×10^-11 |
| FP4 エキスパート下での終了 | 23/23 rollout | 24/24 rollout |
| FP4 エキスパートが判断を動かす向き | 17/23 で away (p=0.035) | 20/24 で toward (p=0.002) |
| ピーク P(stop)、暴走 rollout（中央値） | 0.043 | 0.729 |
| ピークでの </think> | 2/10 rollout (a) | 6/10 rollout |

脚注 (a): lm_head は </think> を 0.384 と 0.871 で最上位に置いたが、サンプリングがそれを採らずループが続いた。

###### B.3 attention 射影での長文脈検索の損傷（p.70–p.73）

- 密な attention の観点から、長文脈検索には判断に関する 3 つの異なる視点がある: **distinction（区別）** = ターゲットが内容で識別できる（候補が何を言っているかで一致を取る。位置は問わない）。**disambiguation（曖昧性解消）** = 候補がほぼ同一で、内容では区別できず、出現の順序位置で数えるか索引づける必要がある。**aggregation（集約）** = 単一のターゲットは無く、多くの候補にわたり証拠を組み合わせる必要がある。Table 19 が長文脈ベンチマークの例をこの 3 つに対応づけて結果を報告する。量子化は disambiguation で 2.65〜3.6 pp を失い、他では測定可能な損失は無い。同じ効果は Nemotron 3.5 Lightning でも観察される。本節は機構理解のため Super 3.5 VL に焦点を当てる（p.70）。
- **attention score dilution（スコア希釈）は長文脈検索で起きる**。attention スコアは射影誤差が加わる前から解像度が不足している。[[wiki/concepts/softmax|softmax]] 出力は 0 ≤ P ≤ 1 にあり、浮動小数点形式は大きさを主に指数部で持つ。attention は O=PV を届けるので、ロジットの摂動は v ベクトルのビットシフトになる。Table 34 は 10,532〜63,641 のプレフィックストークンにわたる 12 の文脈で head ごとに測定し、4,730〜7,981 のキーが attention ウィンドウに同居し、これらのキーはわずか 35〜80 の異なる e4m3 スコアレベルを奪い合い、各レベルに 60〜120 のキーが載る。361k トークンの観測文脈に達する GraphWalks の distinction プローブを仮定する。ロジットの指数的性質から、位置ごとの候補の大半は attention スコアが平坦で、文書規模の集約も同様。attention はピークスコア（他の位置から明確に分離される）を探すので、distinction と集約を要する長文脈ワークロードは FP8 や NVFP4 の KV キャッシュ精度でもうまく動く。残念ながら、構造上候補がほぼ同一で位置以外に区別するものがなければ、精度が限界になり、MRCR-128k がそれを示す（p.70, p.71）。

Table 34 | FP8 KV キャッシュ下での tau3-banking のスコアラダー希釈（head ごと、プレフィックス 10,532〜63,641 トークンの 12 文脈）。softmax 出力 P は PV GEMM のために e4m3 にキャストされ、softmax に入るロジットはキャストされない（p.71, Table 34）。

| 量 | 測定値 | 読み方 |
|---|---|---|
| 表現可能なウィンドウ内のキー | 4,730–7,981 | 競合する母集団 |
| 異なる e4m3 P レベル | 35–80 | 利用可能なレベル |
| 同じレベルを共有するキー | 60–120 | 希釈 |
| 最上位 e4m3 レベルでのタイ | 1–3 | ピークは分離されたまま |
| 保持される attention スコア質量 | 0.994–1.001 | 質量は無傷、解像度は失われる |
| Spearman ρ(文脈長, keys/level) | +0.73〜+0.94 | 長いほど 1 レベルあたりキーが増える |

- **MRCR-128k の層別化: 損傷は特定の文脈・候補数に集中する**。attention の質量全体が保たれても、レベルあたりのキー集中が量子化で解像度を壊す。Table 19 のとおり、q/k/v の BF16 対 FP8 は MRCR-128k で 0.83 pp の価値（標準誤差 0.71 pp）がある。これは有意でない改善と解釈され得る（MXFP8 射影はテンソル単位 FP8 に対し +0.99 pp で BF16 の 0.16 pp 向こう側に位置する）。標準分散の下ではどちらの対比も 2σ（=1.4 pp）を超えない。同様に、Table 34 の最終行は損傷が文脈長で滑らかに増えるように見えるが、線形には増えない。Table 35 は 3 反復の 1,470 の MRCR-128k タスクを層別化し、検索とデコードのノイズを分離する。アブレーションは損傷があらゆる長さに存在し、32k+ で悪化することを示す: q/k/v FP8 は 32k 未満で 95.3% と 95.5% を保持し、32k 超で 91.4% と 92.1%（3.6 pp の断絶）。逆に q/k/v MXFP8 射影は 32k 超で 95.3% と 94.3% を回復し、q/k/v BF16 と同程度。q/k/v でテンソルあたり 1 個の float ではなく 32 要素あたり 1 個の E8M0 指数というスケール粒度だけを変える MXFP8 への置換で、ギャップを埋めるのに十分。レベルを混雑させることが精度を落とすのは、同居するキーが混同し得るときだけで、無関係な文脈は、ターゲットのマージンが広い検索を脅かさない。一方 Table 36 は、候補数が 2 から 8 に増えると BF16 が 0.800 から 0.378 へ崩れ、この順序はすべての文脈帯で保たれることを示す。文脈も損傷に影響するが単調増加ではなく、ベースライン精度は 0〜8k と 8〜32k の間で 13.4〜29.5 pp 下がった後に飽和するので、32k 超では候補数が支配要因。これは文脈ウィンドウの逼迫ではなく索引づけ予算の枯渇の特徴（p.71）。
- 要するに損傷は中間で最悪で、マージンが誤差を吸収できるほど広い 2 候補では小さく、参照がすでに崩壊し失うものがほとんど無い 8 候補でも小さい。付録 B.5 の unembedding と同様に、量子化は判断がすでに接戦だった箇所の結果を動かす。ただし attention スコアは、解像度の機構を示すより強い証拠で、全体を難しくしただけのものなら最難層を免れさせない。この観察から、長文脈ベンチマークでは単一の数値は損傷を隠し、量子化の損傷を正しく評価するには能力区分に沿って層別化することが重要（p.71, p.72）。

Table 35 | 提供文脈別の BF16 参照に対する MRCR-128k の精度回復（1,470 タスク×3 反復）。文脈ビンは n_tokens を使い、提供プロンプトを約 3% 少なく数える。o 射影はどの回復列でも FP8（p.72, Table 35）。

| 文脈 | n | BF16（精度） | 回復% q/k/v BF16 | q/k/v MXFP8 | q/k/v FP8 |
|---|---|---|---|---|---|
| 0–8k | 290 | 0.768 | 97.9 | 97.5 | 95.3 |
| 8–32k | 578 | 0.552 | 94.6 | 95.1 | 95.5 |
| 32–64k | 295 | 0.559 | 95.0 | 95.3 | 91.4 |
| 64–131k | 307 | 0.596 | 93.8 | 94.3 | 92.1 |

Table 36 | 近似同一候補数 × 提供文脈別の MRCR-128k の BF16 精度（1,470 タスク×3 反復）。2 軸は構成上独立: 各文脈帯は 3 つの候補数が 33% ずつ混ざり、候補層は平均プロンプト長 36.4〜37.8k に長さを揃えている。回復は q/k/v/o FP8 の BF16 参照に対する値（p.72, Table 36）。

| 候補数 | 0–8k | 8–32k | 32–64k | 64–131k | プール BF16 | プール 回復% |
|---|---|---|---|---|---|---|
| 2 | 0.883 | 0.749 | 0.793 | 0.823 | 0.800 | 94.9 |
| 4 | 0.806 | 0.585 | 0.522 | 0.694 | 0.637 | 91.7 |
| 8 | 0.616 | 0.320 | 0.353 | 0.290 | 0.378 | 96.0 |


- **attention スコアはブロック単位粒度で FP8 の解像度を持つ**。Nemotron 3.5 Lightning で、重みと射影を固定したまま KV キャッシュを FP8 から BF16 に動かすと MRCR-128k の精度が +1.43 pp（=2.4σ）回復し、射影を FP8 から BF16 に動かすと +2.97 pp（=2.8σ）回復する。Nemotron 3.5 Super VL では射影精度の影響をアブレーションで示す。KV キャッシュが損傷の担い手であるものの、高精度の q/k/v 射影は希釈を防がず、キャストで壊されたマージンの一部を買い戻す。Table 37 は、平均 108k トークンの文脈を提供する集約ベンチマーク AA-LCR で attention 射影精度を変える。集約ベンチマークは FP8 で重要な候補を識別でき、16 反復 100 タスクの上ではテンソル単位 FP8 精度でも許容できる。全 FP8 から NVFP4 射影へ 2.50 pp の精度低下（SE=1.11）も述べる。24 の q/k/v 重みテンソルにわたり、16 要素ブロック最大値の広がりは中央値 2.51 binade、最悪 8.78、これらの射影に入る活性化は 1.67 で、E4M3 ブロックスケールがアンダーフローするまでに符号化する 17.81 binade に対する値。モデル内のどのブロックもスケールを失わず、最悪のテンソルで 9.03 binade が未使用。ブロック単位粒度は動的範囲を取り戻すのではなく、テンソル単位スケールが使い果たした精度の余裕を取り戻す。例えば融合した q/k/v の FP8 射影が単一の共有スケールを使う場合、8 つの attention 層のうち 6 層は key 射影が、残り 2 層は value 射影がそれを保持する。融合は q と v に約 32% の相対重み誤差を加え、k では 4% で、これは純粋な丸めノイズ（p.72）。
- この研究は q/k/v 射影にブロック単位スケール粒度の FP8 精度を推奨する。ただし配備が disambiguation 型の検索を行わなければ、他のワークロードに有意差は現れない。softmax がターゲットの v ベクトルを選んだ後、head 出力は出力射影へ渡される。出力射影の重みの広がりは 8 つの attention 層にわたり中央値 4.21 binade、最悪 8.15 で、出力射影自体は FP8 アンダーフローに晒されない。活性化側では較正済みのテンソル単位入力スケールも同様に良好で、どの attention 層でも最大の head 出力ノルムの 49〜76% に位置し、絶対的な大きさの 68 倍の幅にわたってその割合を保つ。直感に反して、単一のテンソル単位入力スケールの下での head 出力の連結は、FP8 精度でベンチマークレベルのペナルティを生まない。出力射影は構造的には晒されているが、テンソル単位 FP8 に測定可能な形で耐えると主張する。同時に、§4.3 の勾配ベースの層ごと探索で作った混合精度チェックポイントはこれらの知見に従う: AutoQuant 探索は、4.85 と 4.90 bit-per-parameter 予算のどちらでも 8 つの attention 層のうち 3 層で q/k/v を BF16 に残し（両予算で同じ 3 層）、o は 4.85 ではすべての attention 層で FP8 のまま、予算が 4.90 に緩んで初めて 3 層だけが BF16 に達する（p.72, p.73）。

Table 37 | AA-LCR での attention 射影精度のアブレーション。このベンチマークは disambiguation を行わない（p.73, Table 37）。

| Attention {q,k,v,o} 精度 | Score | Δ vs BF16 baseline |
|---|---|---|
| All four at NVFP4 | 0.5713 | −2.25 pp |
| All four BF16 | 0.5900 | −0.38 pp |
| All four FP8 | 0.5962 | +0.25 pp |
| o FP8, q/k/v BF16 | 0.6031 | +0.94 pp |
| q/k/v FP8, o BF16 | 0.6050 | +1.12 pp |

（本文の「全 FP8 から NVFP4 射影へ 2.50 pp の低下」は 0.5962−0.5713 = 2.49 pp にほぼ一致。表の Δ 列の基準は表には明記されない BF16 ベースライン（0.5938 と推定: 0.5900 = −0.38 pp から逆算）で、基準そのものの数値は本文にない。）

###### B.4 Mamba 出力射影: FP4 重み、感度は生成長に出る（p.73–p.74）

- Mamba の出力射影は、非線形性の入力形状の点でエキスパート fc2 と異なる。エキスパート fc2 には squared-ReLU の活性化が入り、量子化前に入力要素の 90〜99% が厳密に 0 で、FP4 ブロックあたり生き残る値は 1.05〜3.32 個にすぎない。Mamba SSM キャッシュは正規化した SiLU ゲートを出力射影に渡し、ほぼ 0 だが厳密には 0 でない値になる。結果として Mamba 出力射影の入力は FP4 ブロックあたり約 16 個が生き残り、FP4 活性化量子化では要素の 27.6% が amax_block/24 の丸め限界を下回る。このテンソル分析から Mamba 出力射影を W4A4 にするのは止めた。回転または高い活性化精度を適用すればフラッシュを緩和できる（p.73）。
- FP4 重み量子化の影響を、W4A16 を FP8 W8A8 と比べて評価した。活性化が高精度なので、この対比は重み量子化の効果を直接示す。Table 38 は FP4 重み量子化による出力 verbosity の膨張を示す。6 ベンチマークすべてが同じ方向に動き、OSWorld と SciCode が最も明確に 1.27× と 1.16× に膨らむ。各タスクの精度は 2 レシピ間で変わらない。この問題に対処するため、§4.4 で述べたとおりパラメータ整合（QAD）を選んだ（p.73）。

Table 38 | Mamba 出力射影のみが異なる量子化レシピ対（W8A8 対 W4A16）での rollout あたり出力生成長。カウントはポリシーモデルの出力で、エージェントベンチマークではユーザーシミュレータを除く（p.74, Table 38）。

| ベンチマーク | FP8 (W8A8) | NVFP4 (W4A16) | 比 |
|---|---|---|---|
| OSWorld | 8.3k | 10.6k | 1.27× |
| SciCode | 12.0k | 13.9k | 1.16× |
| Tau3 Banking | 14.3k | 15.5k | 1.08× |
| AA-Omniscience | 6.4k | 6.7k | 1.06× |
| AA-LCR | 5.7k | 5.9k | 1.02× |
| Tau2-AA | 5.2k | 5.2k | 1.01× |

###### B.5 Unembedding: FP8 重み、感度は終了に出る（p.73–p.74）

- unembedding は FP8 以上に保つべき。Table 39 のとおり NVFP4 の lm_head も BF16 との top-1 一致率は高い。FP4 の問題は stop か continue かの判断の失敗で、出力 verbosity の膨張を招く。判断を単一のロジット比較 margin = h·(v_stop − v_cont) として評価する。</think> は 1 トークンなので、2 つの unembedding 行が共有するものは打ち消される。量子化後、</think> の行は元とのコサイン類似度 0.9961 を与える。ベクトルはほとんど動かないのに、他のベクトルがコサイン約 0.22 を与えるため判断の 2.45% が反転する。判断は 2 つのほぼ直交する行の差に宿り、各行の小さな回転が差の大きな摂動になるため。「重みは問題なさそう」と「判断が反転した」は両方とも真（p.73, p.74）。
- 頻度に偏った稀トークン分布による量子化損傷という仮説を 4 つの方法で棄却した: (1) 行 amax の広がりは 2.84 binade（p99.9 で 2.12 binade）で、FP8 が使える約 17.8 に対するので、ブロック単位スケールで取り戻すものはない。(2) グループサイズ 1 から 64 要素までの誤差をテストし、プールした誤差は各形式で小数 4 桁まで同一（FP8 で 0.0265、FP4 で 0.0952）。(3) 語彙頻度四分位ごとの行ごと中央値の広がりは 5.222/5.246/5.252/5.274 binade、つまり 131,072 トークンにわたり 0.05 binade のドリフト。どの構成でも死んだ行は 0 で、相対量子化誤差の最下位十分位は最上位より悪くない（0.0941 対 0.0952）。誤差は語彙にわたり一様に分布する。(4) NVFP4 はブロックの 66.9% でフラッシュ線を超え、要素の 6.8% をフラッシュするが、このフラッシュはどの密度レベルでも語彙構造を持たない。コストが何であれあらゆる場所にかかるので、FP4 量子化は稀トークンに集中する損失を作れない（p.74）。
- 残る仮説は要素ごとのグリッド: E4M3 は 3 ビットの仮数で 12.5% のステップ幅（1→1.125）の解像度を持ち、E2M1 は 1 ビットで 50% のステップ幅（1→1.5）の解像度を持つ。この仮説を支持するため、amax/24 のフラッシュ線以下に残る残差を第 2 チャネルが補正する 2 パスの FP4 重みをエミュレートした。この補正はギャップを完全に埋める: 線形 E2M1 残差で KL は 0.00117（テンソル単位 FP8 の 0.00134 に対して）まで下がり、BF16 との top-1 一致率は 0.9951 に達する。lm_head の量子化誤差を減らす余地は残るが、unembedding の数値的感度は FP8 精度に限られることを示唆する（p.74）。

Table 39 | Unembedding の感度、テンソル単位 FP8 対 NVFP4。同一の隠れ状態入力で fake quantization により測定（p.74, Table 39）。

| | FP8 (W8A16) | NVFP4 (W4A16) | 比 |
|---|---|---|---|
| 重み誤差 | 0.0265 | 0.0952 | 3.6× |
| BF16 との top-1 一致率 | 98.6% | 95.8% | - |
| KL 平均/p99 (bits) | 0.0013/0.0080 | 0.0121/0.0797 | 9.3×/10× |
| Stop/continue 反転率 | 0.781% | 2.450% | 3.14× |

（再計算: 0.0952/0.0265 = 3.59、0.0121/0.0013 = 9.3、0.0797/0.0080 = 9.96、2.450/0.781 = 3.14 で一致。）

###### B.6 精度に関する推奨とその限界（p.75）

- 同じ量子化レシピが、RL post-training の前には終了失敗を悪化させたが、後には減らした。ただしモデル固有の構造的効果は変わらない。RL 前後にまたがる 3 チェックポイントで、stop か continue かの幾何は 1% 以内で不変（コサイン 0.997、マージン 0.996、ノイズ対マージン 1.001）なのに、終了挙動は大きく変わった。ルーティングエキスパートで 0.007 以内で不変な寄与プロファイルと合わせると、RL post-training は lm_head やエキスパート寄与の構造を動かさず、隠れ状態の指す先を変えた、という明快な主張になる。したがって精度の推奨は構造の言葉で述べられるが、そのマージン保護はチェックポイント依存でなければならない（p.75）。
- この研究の限界（p.75）: (1) 終了失敗の重みと活性化の帰属は、W16A4 を実験していないので、境界からの推論。(2) エキスパート GEMM の出力誤差とベンチマークの verbosity は別々の 2 測定で、符号と大きさは整合するが、特定の変位を特定の余分なトークンに結びつけるものはなく、関係は一貫しているが因果は実証されていない。(3) attention スコア経路の希釈は、摂動への応答ではなく構造として、きれいな重みで測定した。(4) この研究のどの構成も BF16 参照を含め FP8 KV キャッシュで提供するので、ラダー希釈はベースラインにも存在し、射影のデルタは希釈済みのスコアの上で測定される。(5) MRCR-128k の disambiguation 損失は FP8 KV キャッシュの未量子化参照に対して測るが、量子化は FP8 KV キャッシュ・FP4 ルーティングエキスパート・FP4 Mamba 出力射影の完全構成を使う。KV キャッシュは Nemotron 3.5 Lightning の研究で損傷の担い手と同定されたが、Super 3.5 VL のアブレーションは BF16 KV 精度を対比しない。(6) MRCR-128k はスイートで唯一の disambiguation 計測器なので、この側面は 1 ベンチマークに依拠する。タスクあたり 3 反復で、デコードノイズの下限を測るには十分だが、報告した候補数の分割を超えた層ごとの主張を支えるには足りない。(7) unembedding の測定は代理入力（最終層の norm f(hidden+residual)、つまり真の入力からその層自身の MoE 寄与を引いたもの）を使う。両テストが同一入力を受けるので比較は unembedding の量子化を正確に分離するが、絶対率はそのトークンでのモデルの真の出力ではない。(8) 寄与分析は学習段階（MOPD 前と MOPD）ごとに 1 つずつ、固定のトークンウィンドウ 2 つを使う。段階内では BF16 対 FP4 の対比が固定ウィンドウを保って重みを分離し、量子化の有無によらず不変の寄与プロファイルを確立する。段階をまたぐ比較は重みとウィンドウの両方を変えるので、構造変化を大まかに浮かび上がらせるが、正確な根本原因は特定しない。

##### 付録 C ベンチマーク除染の詳細（p.75–p.79）

- **C.1 設定**: Table 40 が全 SFT・RL データに使った設定。ベンチマーク側（質問ストア・n-gram インデックス・埋め込みインデックス）は一度構築して全 run が共有する。学習データは CPU ノードでシャードごとに処理し、埋め込みとジャッジ判断はリモートエンドポイントから提供する（p.75）。

Table 40 | 除染 run の設定（p.76, Table 40）。

| コンポーネント | 設定 |
|---|---|
| Scored text | user turn（SFT）または prompt（RL）、データセット単位の定型文を除去 |
| Verbatim overlap | 単語 8-gram と 13-gram。共有 n-gram 数 / ベンチマーク質問の n-gram 数（OCR は「word8-和13-grams」と出力。8-gram と 13-gram と解釈） |
| Embedding model | Qwen3-Embedding-0.6B |
| Chunking | 512 バイトウィンドウ・256 バイトストライド（サンプルと質問） |
| Semantic overlap | チャンクペア上の最大コサイン類似度 |
| Candidate selection | 質問ごとに、合成スコア上位 20 + 各シグナル上位 2 |
| Judge gate | semantic overlap ≥ 0.75 または verbatim overlap ≥ 0.5 |
| Judge model | Claude Opus 4.6、temperature 0 |
| Judge input | 各テキストを 8,000 文字に制限（先頭と末尾を保持） |
| Removal rule | 汚染ラベル（Table 41）で severity ≥ 3 |

- **C.2 ベンチマーク**: 検査対象は MATH-500・IFBench・KernelBench・MMLU-Pro・Terminal-Bench 2.0・Terminal-Bench 2.1・NV Chat Benchmark・Humanity's Last Exam・GPQA Diamond・CBRN・BBQ・TIR-Bench・SciCode・AA-Omniscience・AA-LCR・ICPC-Eval・PinchBench・ClawEval・SWE-bench Pro・SWE-bench Verified・MRCR・Tau-Bench・BrowseComp・CritPt・GDPval・IOI・MCP-Atlas・ProfBench・SWE-Atlas-QnA・SWE-bench Multilingual の 30。確立された標準評価と最新ベンチマークの両方にまたがり、CoDeC の汚染評価が選定の追加の指針となった。一致は少数のベンチマークに集中する: MATH-500 の問題の 4 分の 1、IFBench と KernelBench の項目の約 15% が一致し、MMLU-Pro が一致した質問の絶対数で最大（1,254）。主に最近のエージェント系・専門家レベルの 8 ベンチマークは一致が無い（p.76）。
- **C.3 ジャッジプロンプト**: ジャッジは固定のシステムプロンプトと、ユーザーメッセージとして JSON オブジェクト {"training_sample": ..., "benchmark_question": ...} に続く "Return only the JSON object." を受ける。両テキストを JSON エスケープ文字列として渡すことで、サンプル自体がコード・マークアップ・指示を含む場合も境界が曖昧にならない。プロンプトは、判定の前に推論を、ラベルとは別に除去の重要度を表す severity を求める。出力は JSON {"reasoning": 1 文, "label": direct_copy / paraphrase / answer_leakage / method_leakage / style_overlap / no_contamination, "severity": 0〜4, "confidence": 0〜4}。Table 41 がラベルをまとめる（p.76, p.77）。プロンプト本文は画像でありテキストとしては OCR 対象外（p.76）。

Table 41 | ジャッジのラベル。サンプルは、いずれかのペアが severity ≥ 3 の汚染ラベルを受けたら除去する（p.77, Table 41）。

| ラベル | 汚染か | ジャッジに与えた定義 |
|---|---|---|
| direct_copy | yes | ベンチマーク質問（および/またはその答え）を逐語的に、または軽微な編集だけで再現する |
| paraphrase | yes | 語や無関係な詳細を変えて、ベンチマーク質問と同じ特定の問題を言い換える |
| answer_leakage | yes | 学習問題を解くとベンチマークの答えが得られる（例: ベンチマークが学習問題の特殊ケース・部分問題・重要ステップ） |
| method_leakage | yes | ベンチマークが学習問題と同じ手法で解け、表面的な詳細や数値のみが異なる |
| style_overlap | no | トピック・ドメイン・形式だけを共有（一般知識で、特定の問題ではない） |
| no_contamination | no | 無関係で、類似は偶然 |

- **C.4 合成評価**: 実データには汚染の正解ラベルが無いので、合成データでパイプラインを評価する。対象ベンチマークの全質問を、4 つの強さ（0.25・0.5・0.75・0.9）で変化の強度を変える 13 の拡張で変換する。拡張: 表層（逐語コピー・文字ノイズ・大文字小文字反転・空白挿入）、構造（先頭・中間・末尾への切り抜き、単語ドロップアウト、局所的な語順入れ替え、他の質問の中への埋没）、意味（別の LLM が生成する言い換え〔軽い言い換えから完全な文体変更まで〕・翻訳〔次第に遠い言語へ〕・抽象化〔問題の段階的な一般化〕）。変換した質問はどれも構成上 positive。negative は、対象と見分けにくく選んだ同ドメインの別ベンチマークの無変更の質問: Terminal-Bench 2.1 には SWE-bench Pro（positive 4,361・negative 731）、GPQA Diamond には MMLU-Pro（positive 9,702・negative 12,032）。LLM の拡張はジャッジが自身の書き換えを認識できないよう、ジャッジとは別のモデルで生成する（p.77）。
- Table 42 は各シグナルを単独で、negative を 1 つも flag しない閾値で適用した結果。ジャッジは 12,763 の negative に対して偽陽性 1 件で、positive の大半を回収する。逐語的重複は約 4 分の 1（本質的にコピーと軽微な表層編集）、意味的重複は約半分を回収する。GPQA は、短い多肢選択問題が Terminal-Bench の長いタスク記述より特徴的なテキストを持たないため recall が低い。Table 43 は拡張ごとの recall を強さ平均で分解する。コピー・大文字小文字の変更・語順入れ替え・より長いテキストへの埋没はほぼ完全に回収され、言い換えも同様。翻訳はほぼすべてジャッジ経由で回収される。取りこぼしは、最高強度での攻撃的な切り抜き・強い単語ドロップアウト・強い抽象化に集中し、変換後のテキストがもはや元の質問を特定しないことが多い。どれだけ離れても変換した質問はすべて positive として数えるため、これらの recall 値は保守的（p.77）。

Table 42 | 合成評価: 変換したベンチマーク質問の recall と、同ドメイン negative での偽陽性（各シグナル単独）（p.78, Table 42）。

| シグナル（単独） | Terminal-Bench 2.1 Recall(%) | 偽陽性 | GPQA Diamond Recall(%) | 偽陽性 |
|---|---|---|---|---|
| Verbatim overlap ≥ 0.5 | 26.3 | 0/731 | 25.7 | 0/12032 |
| Semantic overlap ≥ 0.85 | 61.2 | 0/731 | 47.4 | 0/12032 |
| LLM judge (severity ≥ 3) | 87.5 | 0/731 | 79.1 | 1/12032 |

Table 43 | 合成評価: 拡張ごとの recall（強さ平均、3 シグナルの和集合。positive は自身のソース質問に一致づけられた場合のみ回収と数える）（p.78, Table 43）。

| 拡張 | Terminal-Bench 2.1 (%) | GPQA Diamond (%) |
|---|---|---|
| Verbatim copy | 100.0 | 100.0 |
| Case flipping | 100.0 | 100.0 |
| Burial among other questions | 100.0 | 100.0 |
| Local word reordering | 99.7 | 99.4 |
| LLM paraphrase | 97.2 | 93.2 |
| LLM translation | 94.7 | 79.4 |
| Whitespace noise | 92.7 | 93.9 |
| Crop to beginning | 90.2 | 68.8 |
| Character noise | 88.5 | 84.8 |
| Crop to middle | 82.6 | 63.1 |
| Crop to end | 80.9 | 71.1 |
| LLM abstraction | 73.6 | 65.0 |
| Word dropout | 67.1 | 55.3 |

- **C.5 注目事例**（ベンチマーク項目そのものは再掲せずパターンを述べる）: (1) 翻訳・再定式化された問題 — MATH-500 の複数の問題が中国語に翻訳されて学習データに現れ、一部は元の答えから導いた量（例: 分数の分子と分母の和）を問う形に再定式化されていた。n-gram をほとんど共有しないが、答えは教える。(2) チャットプロンプトの多言語バリアント — ベンチマークのプロンプトが他言語（中・日・西・ポーランド・露・独・仏）の RLHF プロンプト集に、数字を変えて再登場する（広く共有される短距離移動のパズルが 500 m でなく 50 m で出る例）。(3) エージェントデータ内のベンチマークタスク — Terminal-Bench のタスク記述が、環境セットアップ指示を前置き・ファイルパスを変えた形でエージェント RL プロンプト内にほぼ逐語で現れる。(4) 専門家レベルの質問 — Humanity's Last Exam の質問が、数学と tool-integrated reasoning データにコピー・言い換え、またはベンチマークの答えを中間ステップとして含む問題として現れる。これらはすべて学習ミックスに入るのを防いだ（p.78）。
- **C.6 限界**: (1) recall は候補選択に制約される。ジャッジは安価なシグナルが選んだペアだけを裁くので、質問の上位候補に入らない、または類似度ゲートを下回る汚染サンプルは必ず残る。(2) 問題文だけを採点する。同じ答え集合や他の成果物の使用に由来する汚染は検出されない。(3) 評価は代理で、拡張は実際に汚染が生じる経路を近似するが尽くさない（p.79）。

### 実験設定

| 項目 | Nemotron 3.5 Super | Nemotron 3.5 Lightning | 出典 |
|---|---|---|---|
| 規模 | 総 120B・活性 12B・マルチモーダル（VL）。ビジョンエンコーダは C-RADIO、MoE 層ごとに 512 ルーティングエキスパート | 総 30B・活性 3B・text のみ | (p.1, p.32) |
| 初期化 | Nemotron 3 Super | Nano 3 Base | (p.2) |
| 蒸留 | 教師 Ultra 3 Base、1 兆トークン、Skew Reverse KL（α=0.1）、LR 4.5×10^-6〜4.5×10^-5、MoE 負荷分散損失係数 10^-5 | 教師 Super 3 Base、1 兆トークン（Ultra 3 Phase 2 データ）、top-128 の forward KL + sink トークン、KL:CE = 0.9:0.1、LR 10^-5〜10^-4、MoE 負荷分散損失係数 10^-4 | (p.5) |
| MTP ウォームアップ | 100B トークン、バックボーン凍結、hidden-state mixing | 100B トークン、バックボーン凍結、標準 2 ステップ再帰 MTP | (p.4) |
| Indic CPT | 100B トークン（10B を Indic、90B を先行ミクスチャ） | リリース版には無し（研究用に 200B トークンで Indic 10/20/30%） | (p.6, p.8, p.9) |
| 長文脈 | 35B トークン（LC-Phase）、LR 4.5×10^-6、16 CP・8 TP・64 EP、GB300 | 21B トークン、LR 1×10^-5、8 CP・8 TP・8 EP・2 PP、GB200 | (p.9) |
| mid-training | 65.4B トークン・256K 系列長・最大 LR 1×10^-5 のち、9B トークンの長文脈回復 | なし | (p.9, p.10) |
| SFT | 2 段階、パック系列最大 524,288 トークン、グローバルバッチ 32、LR 1×10^-5 一定、Adam（β1=0.9、β2=0.95）、weight decay 0.1、勾配クリップ 1.0、MTP 補助損失 0.3 | 単一段階、text のみ | (p.13, p.16) |
| RL | RLVR + RLHF を同時適用、グローバルバッチ 8,192・16 ロールアウト/サンプル、最大生成長 80K → 128K、router replay と LM head FP32 | RLVR | (p.13, p.16) |
| 専門教師 | エージェント（バッチ 1,024）、推論（バッチ 4,096・LR 4×10^-6・80 更新）、動画（128 GB200・LR 3×10^-6・step 60）、ビジョンツール、ビジョン推論 RLVR、アラインメント（RLHF） | なし | (p.17–p.19) |
| MOPD | 128 GB200 ノード、stage 1（30 ステップ・LR 2×10^-6・512 プロンプト）→ stage 2（40 ステップ・LR 3×10^-6・1,024 プロンプト・α=0.2） | なし | (p.20) |
| MTP boosting | 4k ステップ（SFT 段）+ 25k ステップ（最終）、LK 損失 | 48k ステップ | (p.21) |
| 量子化 | NVFP4（4.82 BPE）、PTQ + QAD 200 イテレーション（128 ノード×GB200 4 基、LR 5×10^-6） | W4A16 NVFP4 | (p.31, p.34, p.39) |

比較対象ベースライン（Table 10・p.23）: Nemotron 3 Ultra 550B-A55B、Qwen3.5 122B-A10B、Qwen3.8 Flash-Next、DeepSeek V4 Flash-0731（DS-V4 Flash-0731）、Inkling Small、GLM-5.3 Flash。Text Arena（Table 11・p.26）は Gemma-4 26B-A4B も含む。ツール環境は NeMo Gym・NeMo-RL・NeMo Data Designer・ModelOpt・vLLM・Dynamo。

### 主結果

主要な結果表は、論文の構成に合わせて §3.8 の Table 10（post-trained モデルの 6 オープンモデルとの比較。p.23）、Table 11（Text Arena Elo。p.26）、§2.6 の Table 6（ベースモデル評価。p.11）、§4.10 の Table 23（BF16 対 NVFP4。p.43）、Table 22（Lightning の BF16 対 W4A16 NVFP4。p.42）、§5 の Figure 10・11 の値と Table 24・25 に転記してある。要点は次のとおり。

- **Nemotron 3 世代内**: SWE-bench Pro で Super 51.78 が Ultra 49.66 を上回る。GPQA Diamond 89.52 対 86.99、BrowseComp 78.91 対 67.85、GraphWalks(≤1M) 89.71 対 63.28、Terminal-Bench 2.1 60.67 対 54.78 も Super が上。一方、SWE-bench Verified 71.10 対 73.93、IFBench 70.86 対 82.94、MMLU-ProX 76.91 対 83.10、AA-LCR 68.63 対 75.19、Tau2 Telecom 73.19 対 83.00 は Ultra が上（p.23, Table 10）。
- **他社オープンモデルとの比較（Table 10）**: Super は Qwen3.5 122B-A10B に対し、SWE-bench Multilingual（67.72 対 62.00）・SWE-bench Pro（51.78 対 45.60）・BrowseComp（78.91 対 58.10）・LiveCodeBench v6（88.22 対 76.65）・GPQA Diamond（89.52 対 86.74）などで上回る一方、SWE-bench Verified（71.10 対 71.87）、Tau2 Telecom（73.19 対 87.17）、MMLU-ProX（76.91 対 83.19）、V*（85.60 対 91.10）、MathVision（78.16 対 83.29）などで下回る。Qwen3.8 Flash-Next・GLM-5.3 Flash・DS-V4 Flash-0731 には、SWE-bench Pro（51.78 対 60.37 / 59.70 / 56.91）・Terminal-Bench 2.1（60.67 対 85.80 / 82.70 / 76.80）・BrowseComp（78.91 対 89.02 / 86.57 / 84.20）などで差をつけられている。差を埋める要素として論文が示すのは並列エージェント + 自己検証（Terminal-Bench 2.1 で 62.7% → 71.9%、DeepSWE 24.6% → 34.5%、BrowseComp サブセット 71.5% → 79.8%）で、これは表の単一サンプル評価とは別の条件（p.23, p.28）。
- **効率の主張が中心**: 20 ターン proxy ワークロード（ユーザーあたり 50 tokens/s 以上）で、GB200 上の最大出力スループットは Qwen3.5 122B-A10B 1,854.35、Qwen3.8 Flash-Next 2,282.73、Nemotron 3.5 Super 4,331.88 tokens/s/GPU（H100 では 424.94 / 752.95 / 988.87）（p.45, Figure 11）。SWE-bench Pro を完走する合計 GPU 時間は Super 8.3 GPU-h に対し、Qwen-3.8-125B-A6B-L51B 37.1・DeepSeek V4 Flash 0731 40.4・Inkling Small 98.9（筆者計算で Super の約 4.5〜11.9 倍）。精度は Super 51.3% が最低で、他 3 モデルは 56.5〜60.4%（p.27, Figure 7）。
- **ベースモデル（Table 6）**: Super Base は MMLU 84.14・MMLU-Pro 76.25・GPQA Diamond 66.16・MATH-500 81.56・HumanEval 81.31・Global MMLU 86.56、Lightning Base は MMLU 78.63・MMLU-Pro 67.50・GPQA Diamond 33.33・MATH-500 79.53（p.11）。
- **量子化（Table 23）**: Super NVFP4 は 36 ベンチマークの中央値回復 99.62%・verbosity +0.44%。回復が低めのベンチマークは Tau3 Banking 94.20%・SciCode(problem) 93.63%・MMLU-ProX 95.90%・ScreenSpot Pro 97.07%、高めは GDPVal 111.53%・CritPt 107.83%・Terminal-Bench v2.1 103.47%（p.43）。Lightning W4A16 は中央値回復 99.24%・verbosity −3.63%（Terminal-Bench v2.1 は 90.22%、AA-Omniscience Accuracy は 93.61%、LM Arena Proxy は 92.01%）（p.42）。
- **長文翻訳（Figure 12・付録 A）**: PG19 の 100 冊を 6 言語に翻訳する SEGALE 採点は、Nemotron 3 Super 0.450、DeepSeek V4 Flash 0.672、Nemotron 3.5 Super 0.684、Qwen 3.5 122B 0.715（p.66）。

### Ablation・分析

どの要素がどれだけ効いたかは、該当する節の表に転記済み。主なものを索引する。

- **Indic 比率（Lightning、200B トークン）**: 4 指標平均が基準 45.5 → Indic 10% 63.1・20% 64.6・30% 65.6。10% で大半の改善、比率を上げると増分は小さい（p.8, p.9, Table 3）。
- **Indic CPT の前後（Super）**: MILU +5.42、Indic MMLU-Pro +4.98、ARC-C +8.66、ARC-E +6.04、GSM8K strict +9.82 pt。合成と自然の寄与は切り分けていない（p.8, Table 2）。
- **mid-training の有無**: 同一 33B トークン SFT 後に DeepSWE 6.4 → 10.4、SWE-bench Verified（Codex）48.4 → 61.8、Terminal-Bench 2.1（Codex）27.0 → 39.7。OpenHands 下の SWE-bench Verified/Multilingual/Pro は run 間ばらつき（約 1 pt）内で、効果の本体はハーネス間頑健性（p.10, Table 5）。長文脈回復は RULER-1M 79.9 → 33.5（mid-training 後）→ 81.0（9B トークン回復後）（p.9）。
- **推論教師の違い**: DeepSeek V4 Pro が教師だった Ultra では推論性能が 1 パスで頭打ちだったが、Kimi K3 に替えた Super 3.5 では複数パスで改善し続けた。Kimi K3 の推論はより簡潔・情報密度が高く、小さい生徒に追加の曝露が要るという仮説（p.15）。
- **エージェント的視覚学習（SpatialClaw）**: 20 タスク平均 50.5 → 54.8（+4.3）。最大は SpatialTree +10.4・SPAR-Bench +10.3・ERQA +8.3（p.15, Table 7）。
- **MTP**: hidden-state mixing + 蒸留損失 + LK 損失、boosting で AL 4.287 → 4.718（temp=0）、3.787 → 4.612（temp=1）、SFT 段の 4k ステップ MTP 学習は SFT チェックポイントで 4.589 → 5.080 / 4.048 → 4.730（p.21, Table 8）。
- **MOPD**: ステージ 1 → 2 の設計、proximal-teacher（α=0.2）で advantage の下限を log(1−α) ≈ −0.22 に制限、ベンチマークが蒸留中に数ステップでピークに達して低下するものがある（p.19, p.20）。これを検証するアブレーション表は本文にはない。
- **量子化の重みスケール選択（Table 13）**: MSE 100.06%、Max 98.58%、MSE 4-over-6 98.15%（p.33）。
- **QAD（Tables 14–17）**: 4.8 BPE で PTQ 97.68% → QAD 最大 99.18%（100% SFT・200 イテレーション）。最終候補選定では 4.82-BPE・200 イテレーションが最良。QAD の効果は約 300 イテレーションまでにほぼ飽和（p.35, p.36–p.39）。75/25 の RL ロールアウト混合は僅かな利点にとどまる（p.34）。
- **KV キャッシュ（Table 18）**: NVFP4 KV 99.36% 対 FP8 KV 99.52%（ペイロード 4.5 対 8.0 BPE）（p.36, p.40）。
- **MTP/lm_head の量子化（Table 20）**: MTP エキスパート NVFP4 化で AL 4.592 → 4.518（DL=7）、投影高速化 1.043（DL=5）〜、ターゲット lm_head FP8 + MTP lm_head FP8 または W4A16 の組で 1.127〜1.150（p.41）。
- **並列ドラフタ LiLiCorr**: BF16 ドラフタ Overall AL 4.77（temp=0）/ 4.37（temp=1）、NVFP4 ドラフタ 4.74 / 4.36（p.54, Table 28）。DGX Spark で NVFP4 化によりスループット +11%、LM head 量子化でさらに +5%（p.39）。
- **ReplaySSM（Table 24）**: 出力スループット +4.7〜+6.4%、ユーザーあたり生成 +6.4〜+12.5%（p.48）。
- **分離サービング（Table 25）**: GPU あたり +10.3%・ユーザーあたり +61%、TTFT 0.49 → 1.12 s（p.49）。
- **付録 B の量子化分析**: エキスパート FP8 化で tau3-banking の暴走が 28.2% → 17.9%、attention の q/k/v は FP8（ブロック単位スケール）推奨、lm_head は FP8 以上（p.68–p.75）。
- **テスト時スケーリング（Figure 9）**: Terminal-Bench +9.2、DeepSWE +9.9、BrowseComp +8.3、SWE-bench Verified/Pro/Multilingual は +1.1/+2.4/+1.9 pt（p.28）。
- **除染**: 除去 20,671 サンプル（SFT 14,793・RL 5,878）、1,808 質問（6.0%）が 22/30 ベンチマークで一致（p.30）。

### 制約・限界・失敗ケース

論文自身が認めている点:

- Indic CPT の結果は継続事前学習ステージ全体の効果で、合成と自然の Indic テキストの寄与は切り分けられていない。Lightning の 10/20/30% アブレーションはリリース版とは別の研究用で、Super の最適比率を示さない。IndiVibe は preliminary で直接の勝率ではない。翻訳と品質判定を同一モデル（Gemma-4-31B-it）が行うため、自己の翻訳に有利になり得る（p.6, p.8, p.9）。
- 翻訳コストの 60% 削減は翻訳のみで、品質チェックと書き直しは別途コストがかかる（p.6）。
- mid-training の効果検証は実験用の 33B トークン SFT の下での比較で、完全な post-training 後の出来の予測としての信頼性は著者の経験則に基づく（p.10）。
- MOPD は、重要度重みによるトークン水準の補正が文脈分布の不一致とマスクによるバイアスを生む（p.19）。蒸留中に数ステップでピークに達して低下するドメインがあり、段階設計で回避している（p.19）。
- BrowseComp は標準ハーネスが無くスコアがハーネス・検索プロバイダ・コンテキスト管理・ステップ予算で大きく変わる（p.24）。モデル間比較は NeMo Gym の単一ハーネスと OpenCode 系ハーネスで条件を揃えている（p.24）。同じ観点で、SWE-bench Pro・Terminal-Bench 2.1 もハーネスで順位が入れ替わり、最高観測は Claude Code 49.45%・Codex 61.80%（p.26–p.27）。
- NVFP4 量子化は Tau3 Banking（94.20%）・SciCode problem（93.63%）・MMLU-ProX（95.90%）など一部ベンチマークで回復が弱い。Terminal-Bench は未完了の暴走軌跡（約 4.5%・各約 700k（70 万）トークン）が平均を支配するため、verbosity 指標から除外している（含めると 2.99%）（p.41, p.43）。
- QAD の最適イテレーション数はデータミクスチャ依存（p.35）。
- 付録 B.6 の 8 項目の限界: W16A4 を実験していない、GEMM 誤差と verbosity は因果が実証されていない、スコア経路の希釈は摂動応答でなく構造として測定、ベースラインも FP8 KV で提供、Super VL では BF16 KV の対比がない、MRCR-128k が disambiguation の唯一の計測器、unembedding は代理入力、寄与分析は固定ウィンドウ 2 つ（p.75）。
- ベンチマーク除染の限界: recall は候補選択に制約され、問題文だけを採点し、合成評価は代理（p.79）。
- PG19 長文翻訳（Figure 12）では Nemotron 3.5 Super（0.684）は Qwen 3.5 122B（0.715）に届かない（p.66）。

論文本文の食い違い（筆者が確認した範囲）:

- NVFP4 の中央値精度回復は abstract・§4.1・Table 23 で 99.62%（36 ベンチマーク）、結論と Table 18 の FP8 KV 構成で 99.52%（35 ベンチマーク）。別の集計（p.1, p.32, p.36, p.43, p.54）。
- Final の貪欲 AL が本文・Table 8 で 4.287、Table 9 の Native Average で 4.288（p.21, p.22）。
- QAD の初期スイープで、本文が「200 イテレーション・100% SFT が最良」と述べたすぐ後に「100% SFT では 100 イテレーションのチェックポイントが最良」と書く（p.35）。
- MTP 草案化レイテンシの内訳が 49.6% + 51.4% = 101.0%（p.38）。
- Figure 10 の GB200 NVFP4 の 4,324 と Figure 11 の 4,331.88（p.44, p.45）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Indic MILU（Super） | 72.48 → 77.90（+5.42） | Indic CPT 前後 | (p.8, Table 2) |
| Indic GSM8K strict（Super） | 72.67 → 82.49（+9.82） | Indic CPT 前後 | (p.8, Table 2) |
| 英→Indic chrF++ | 35.43 → 47.47 | 12 言語 IGB/FLORES | (p.7) |
| Indic 合成コーパス | 約 2.83T 出力トークン（2,825.6B） | 22 言語・34 構成 | (p.6, Table 1) |
| 翻訳コスト | 0.835 → 0.335 GPU 時間/百万入力トークン（約 60% 減） | 12 言語ベンチ | (p.6) |
| Lightning Indic 4 指標平均 | 45.5 → 63.1 / 64.6 / 65.6 | Indic 10 / 20 / 30%、200B トークン | (p.9, Table 3) |
| RULER-1M（Super） | 79.9 → 33.5 → 81.0 | LC-Phase → mid-training 後 → 9B 回復後 | (p.9) |
| DeepSWE pass@1 | 6.4 → 10.4 | mid-training 前後（同一 33B SFT） | (p.10, Table 5) |
| SWE-bench Verified（Codex） | 48.4 → 61.8 | mid-training 前後 | (p.10, Table 5) |
| 空間・動画推論平均 | 50.5 → 54.8（+4.3） | エージェント的視覚学習あり/なし（SpatialClaw） | (p.15, Table 7) |
| 動画教師 Video-MME / MME-v2 | 74.90 / 19.10 | 256 フレーム推論 | (p.18) |
| MTP AL（Super） | 4.287 → 4.718（temp=0）、3.787 → 4.612（temp=1） | draft length 7、SPEED-Bench qualitative | (p.21, Table 8) |
| SWE-bench Pro（Super） | 51.78 | OpenCode ハーネス、3 回平均 | (p.23, Table 10) |
| SWE-bench Pro（Ultra） | 49.66 | 同上 | (p.23, Table 10) |
| SWE-bench Pro（Qwen3.8 Flash-Next / GLM-5.3 Flash） | 60.37 / 59.70 | 同上 | (p.23, Table 10) |
| Terminal-Bench 2.1（Super） | 60.67 | Terminus 2・3 時間タイムアウト・8 回平均 | (p.23, Table 10) |
| Terminal-Bench 2.1（Qwen3.8 Flash-Next / GLM-5.3 Flash） | 85.80 / 82.70 | 同上 | (p.23, Table 10) |
| BrowseComp（Super） | 78.91 | NeMo Gym ハーネス | (p.23, Table 10) |
| GPQA Diamond（Super） | 89.52 | 8 回平均 | (p.23, Table 10) |
| HLE（no tools, text） | 31.79 | 2,158 問 | (p.23, Table 10) |
| GraphWalks（≤1M） | 89.71 | 950 プロンプト、F1 | (p.23, Table 10) |
| Text Arena Elo（Super NVFP4） | 1420±12（style control）、2,328 votes | 暫定 | (p.26, Table 11) |
| 並列エージェント + 自己検証 | Terminal-Bench 62.7% → 71.9%、DeepSWE 24.6% → 34.5%、BrowseComp 71.5% → 79.8% | LAV、候補 5 または 3 | (p.28, Figure 9) |
| 除染で除去したサンプル | 20,671（SFT 14,793・RL 5,878） | 30 ベンチマーク | (p.30) |
| 除染ジャッジ recall | 87.5%（Terminal-Bench 2.1）/ 79.1%（GPQA Diamond） | 合成汚染 | (p.29, p.78, Table 42) |
| NVFP4 BPE | 4.82（S=74.987 GB、N=124.453B） | リリース版 | (p.31) |
| NVFP4 中央値精度回復 | 99.62%、verbosity +0.44% | 36 ベンチマーク | (p.43, Table 23) |
| Lightning W4A16 回復 | 99.24%、verbosity −3.63% | BF16 比 | (p.42, Table 22) |
| NVFP4 対 BF16 スループット | 2.43×（GB200: 4,324 対 1,778 tokens/s/GPU） | 50 tps/user 以上 | (p.44, Figure 10) |
| 対 Qwen スループット（GB200） | Nemotron 3.5 Super 4,331.88・Qwen3.8 Flash-Next 2,282.73・Qwen3.5 122B-A10B 1,854.35 tokens/s/GPU（Super は Qwen3.5 の 2.34 倍・Qwen3.8 Flash-Next の 1.90 倍。Qwen3.5 基準では Qwen3.8 が 1.23 倍） | 20 ターン proxy | (p.45, Figure 11) |
| 最大出力スループット | 4,856 tokens/s/GPU | Conc.64・MTP5・ReplaySSM ON・GB200 | (p.48, Table 24) |
| 分離サービング（VR200） | +10.3% tokens/s/GPU、+61% tokens/s/user | 11 GPU、7 prefill + 4 decode | (p.49, Table 25) |
| LiLiCorr AL（Overall） | 4.77 / 4.37（BF16）、4.74 / 4.36（NVFP4） | temp=0/1、draft 7 | (p.54, Table 28) |
| PG19 長文翻訳 | 0.450 / 0.672 / 0.684 / 0.715 | N3 Super / DS V4 Flash 284B / N3.5 Super / Qwen3.5 122B | (p.66, Figure 12) |
| 暴走ループ（tau3-banking） | 19.7%（153/776）→ MOPD 後 1 件 | MOPD 前 BF16 | (p.68) |
| MRCR-128k（q/k/v FP8） | 32k 未満 95.3% / 95.5%、32k 超 91.4% / 92.1%（回復） | BF16 参照対比 | (p.72, Table 35) |

## 未収録数値と理由

- 参考文献（p.57–p.65）の年号・arXiv 番号・ページ番号、および Contributors（p.54–p.56）の人名: 研究内容ではない。
- URL 内の PR 番号・脚注番号（vLLM PR #53945・#51204・#57329・#61077・#57934、FlashInfer PR #6331、TensorRT-LLM PR #14203 など）: 研究内容ではないが、実装の所在として本文中に主要なものは記載した。
- 図の中のグラフ値のうち収録していないもの: Figure 1（p.2 のベンチマークレーダー・スループット。値は Table 10 等に別途ある）、Figure 6（p.22 の位置ごと受理率の曲線。ページ画像で曲線の形は確認したが数値ラベルがなく読み取っていない）。Figure 7（p.27）・Figure 8（p.27）・Figure 9（p.29）はページ画像で値を読んで収録した。直読した Figure 3（p.8）・Figure 10（p.44）・Figure 11（p.45）・Figure 12（p.66）も収録した。Figure 8 のハーネスのバージョン表記は小さく判読していない。
- ジャッジのシステムプロンプト本文（p.76–p.77）: 画像で OCR 対象外。出力形式と Table 41 のラベル定義は収録した。
- 式 (1)〜(10) 中の係数（log(1−α) ≈ −0.22 など主要なものは本文化したが、LaTeX の記号定義は意味を言葉で再構成）。
- 脚注に書かれた GitHub・Hugging Face・docs.nvidia.com の URL: 研究内容ではない。
- check_coverage が未収録候補とした 431B・3.5122B・426B（p.22・p.26 の表見出し「Gemma-4 31B」「Qwen3.5 122B-A10B」「Gemma-4 26B-A4B」が OCR で空白を失って連結した断片）、2,102・8,204（p.53 Table 27 の「2, 1024, 8, 2048」が OCR で数字連結した断片）: いずれも OCR 断片で、元の値（Gemma-4 31B、Qwen3.5 122B-A10B、Gemma-4 26B-A4B、2・1024・8・2048）は収録済み。700（p.41「約 700k トークン」）と 6.32M（p.52）は本文に収録した。
- 出所不明候補（レポートにあって論文に無い数値）として検出されたものは、再計算値（比・平均・差）、ページ番号の範囲表記（p.54–p.56 など）、論文表記にない換算（632 万・567 万など「万・億」表記）と、arXiv ID（2610.38095）である。
- OCR 由来の判読の問題: 脚注 2 と 4 の URL 重複（p.12）（OCR の崩れ）。内容に影響しない。

## What it changes in the wiki

- **Nemotron 3 世代の entity / source 群の更新**: Nemotron 3.5 Super（120B-A12B VL）と Lightning（30B-A3B）の新ページ、または既存の Nemotron ページへの追記（base・post-trained・NVFP4・ドラフタの 9 チェックポイント一覧、p.3）。
- **蒸留・MOPD**: 多教師オンポリシー蒸留（2 段階・self-anchor・proximal-teacher）、事前学習での大型→小型の蒸留（Skew Reverse KL・top-128 + sink）。
- **post-training データの教師選択**: 推論 SFT の教師に Kimi K3（数学・STEM）・DeepSeek V4 Pro（証明）・GLM-5.2（競技コーディング）を使った事例、教師の簡潔さと学習パス数の関係。
- **VLM 学習**: text-only 基盤から VLM への 2 段 SFT、エージェント的視覚データ、ビジョン専門教師。
- **量子化**: NVFP4 PTQ/QAD、FP4 重みと終了判断（暴走ループ）、attention スコア希釈、lm_head FP8、Mamba 出力射影、KV キャッシュ FP8 対 NVFP4。
- **投機的デコーディング**: MTP boosting（hidden-state mixing・LK 損失）、LiLiCorr・DFlash・DSpark の並列ドラフタ。
- **推論スタック**: ReplaySSM、ハイブリッドモデルのプレフィックスキャッシュとチェックポイント、Vera Rubin での分離サービング。
- **評価**: ハーネス依存性（SWE-bench Pro・Terminal-Bench 2.1・BrowseComp）、LLM-as-a-Verifier によるテスト時スケーリング、ベンチマーク除染パイプライン。
- **Qwen3.8 Flash-Next・GLM-5.3 Flash・DS-V4 Flash-0731 の評価値**: Table 10 は 3 モデルの第三者（NVIDIA）評価値として参照できる。中華系モデル比較の一次資料ではなく、競合社が自社環境で測った値である点に注意。

## Connections

- [[wiki/entities/qwen3-8]] --- Qwen3.8 系の entity ページ（本ページの値の参照先）
- [[wiki/entities/glm-5-3]] --- GLM-5.3 系の entity ページ（本ページの値の参照先）
- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/sources/nemotron-3-super-120b-a12b-tech-report]]（Super の前世代。本論文の初期化元）
- [[wiki/sources/nemotron-3-nano-30b-a3b-tech-report]]（Lightning の初期化元 Nano 3）
- [[wiki/sources/nemotron-labs-visualcreation-pixel-as-code-for-agentic-visual-creation]]（同じ Nemotron Labs 系の別論文。同ページは Image-30B-A3B を Nano 3 初期化の自己回帰生成器と説明し、Nemotron-3.5-Super-VL を審査役に使うとされる〔本論文の Super に相当〕。本論文の本文との関係は未確認）
- [[wiki/sources/dspark-confidence-scheduled-speculative-decoding-with-semi-autoregressive-genera]]（Lightning 向け並列ドラフタ DSpark の原論文）
- [[wiki/concepts/multi-token-prediction]] / [[wiki/concepts/speculative-decoding]]
- [[wiki/concepts/on-policy-distillation]] / [[wiki/concepts/multi-teacher-distillation]] / [[wiki/concepts/knowledge-distillation]]
- [[wiki/concepts/quantization-aware-distillation]] / [[wiki/concepts/nvfp4]] / [[wiki/concepts/quantization]]
- [[wiki/concepts/mixture-of-experts]] / [[wiki/concepts/latent-moe]] / [[wiki/concepts/mamba-ssm]]
- [[wiki/concepts/midtraining]] / [[wiki/concepts/test-time-scaling]] / [[wiki/concepts/benchmark-contamination]] / [[wiki/concepts/rlhf]] / [[wiki/concepts/grpo]]
- [[wiki/concepts/prefill-decode-disaggregation]]
- [[wiki/entities/kimi-k3]] / [[wiki/entities/glm-5-2]] / [[wiki/entities/qwen3-5]] / [[wiki/entities/inkling]] / [[wiki/entities/nvidia]]
- [[wiki/entities/terminal-bench]] / [[wiki/entities/swe-bench-pro]] / [[wiki/entities/claude-code]]

> Full text: [[raw/papers/Nemotron_3_5_Super_and_Lightning_Open_Efficient_Mixture_of_Experts_Hybrid_Mamba_Transformer_Models_for_Agentic_AI]]
