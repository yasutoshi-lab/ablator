---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Teaching_Time_Without_Losing_General_Retrieval_Adapting_Multimodal_Embeddings_for_Time_Sensitive_Video_Retrieval.pdf
sidecar: raw/papers/Teaching_Time_Without_Losing_General_Retrieval_Adapting_Multimodal_Embeddings_for_Time_Sensitive_Video_Retrieval.md
tags: [paper, embedding, video-retrieval, multimodal, lora, fine-tuning, catastrophic-forgetting, ablation, qwen]
confidence: high
---

# Teaching Time Without Losing General Retrieval: Adapting Multimodal Embeddings for Time-Sensitive Video Retrieval

## Citation

- **タイトル**: Teaching Time Without Losing General Retrieval: Adapting Multimodal Embeddings for Time-Sensitive Video Retrieval
- **著者**: Toya Oyama, Rainer Lienhart, Shin'ichi Satoh（The University of Tokyo / National Institute of Informatics / University of Augsburg）(p.1)
- **発表**: 2026-11（arXiv ID 2611.32971 からの推定。venue の記載は本文に無い）
- **arXiv**: 2611.32971
- **URL**: https://arxiv.org/abs/2611.32971
- **OCR 取得方式と直読補正**: GLM-OCR レイアウトモード（PP-DocLayoutV3 + 領域 OCR）で取得。要直読 13 ページのうち表を含む (p.6, Table 1)・(p.7, Table 2, 3)・(p.14, Table 6)を PDF 画像で目視し、pdftotext の数値と全ページ突き合わせた結果、表の数値に OCR との差は無かった（OCR に無かった数値は図の軸目盛り・図内ラベルのみ）。太字位置は画像から補った（Table 1・2・6）。

## Summary

テキストから動画を探す MLLM 系埋め込みモデル（Qwen3-VL-Embedding-8B）は、場面を説明するクエリ（general retrieval）には強いが、動作とその向きを説明するクエリ（time-sensitive retrieval）には弱い。既存の TARA 手法で時間感度を上げると general R@1（6 ベンチマーク平均）が 58.4 から 44.8 に落ちる (p.1)。本論文は「1 モデル・1 クリップ 1 ベクトル」のまま両立する 3 要素を提案する。(1) 出力埋め込みをベースモデル付近に留める keep loss、(2) クリップとその逆再生コピーの動画埋め込みの差を広げる pair loss、(3) フレームが結合される中間層（Qwen は L12-23）だけに LoRA を載せる設計である (p.2, p.5)。

結果として general R@1 は 58.4 のまま、RTime Hard（逆再生コピーをギャラリーに加えた R@1）は 55.5 から 63.2 に上がり、未学習の CiA-Charades / CiA-EPIC（反対動作の検索）は +10.7 / +12.6 ポイント改善した (p.5, p.6, Table 1, Table 6)。中間層 LoRA（全パラメータの 0.15%）は全重み学習にほぼ並び、general をより良く保つ (p.6, Table 1)。keep loss は TARA レシピにも有効で general R@1 を 44.8 から 57.8 に戻す (p.7, Table 2)。

## Key claims

### 何が新しいか（核心）

論文自身が「各部品は既知（keep loss は LwF・BCT 型の出力アンカー、逆再生クリップの負例利用は先行研究にある）で、貢献は『どの部品がなぜ必要か』の分析」と位置づけている (p.2)。主張は 3 つの仮説（H1-H3）に対応する。

- **H1 出力ドリフト**: general retrieval の劣化は「重みがどれだけ動いたか」ではなく「出力埋め込みがベースモデルからどれだけ離れたか」に従う。28 変種（82 モデル）で general R@1 とベース埋め込みへの近さ（平均 cosine）の相関は r=0.92、近傍 10 件の重なりとは r=0.81 (p.8, Sec. 6)。重みの Frobenius ノルム変化との相関は r=-0.47 (p.18, Sec. D.3)。L2-SP や学習率低減のように重みを近くに留める方法は、keep loss より general を保てない (p.2, p.7)。
- **H2 方向ギャップ**: 動作記述とその逆向き記述のテキスト埋め込みは大きく離れるが、クリップとその逆再生コピーの動画埋め込みは近い。両者の差をテキスト側の差の向きに広げる pair loss が時間感度を上げる (p.2, p.3)。
- **H3 中間層ピーク**: フレームは中間層で結合され、時間情報は中間層内かその直後でピークを取った後に薄れる（外観情報は薄れない）。そこで中間層のみに LoRA を置く (p.2, p.4)。

比較対象の位置づけ（p.1, p.2, p.3）:
- TARA はテキスト 3 つ組（時間的ハード負例付き）だけで fine-tune する先行手法。公開モデルは Qwen3-VL-Embedding とのアンサンブル時のみ general を保てる。
- ViTAL-X は凍結 SigLIP 2 から出発する。
- WiSE-FT（重み補間）は「ポストホックで同じ近さを得る」手法で、keep loss は補間係数を選ばず 1 回の学習で同じ点に達する (p.7)。

### 手法

ベースは事前学習済み埋め込みモデル（Qwen3-VL-Embedding-8B、InternVL2-8B-RA）。動画用 f・テキスト用 g の低ランク出力ヘッド（rank r=256）を付ける。f(x_v)=norm(x_v + x_v U_v V_v)、g(x_t)=norm(x_t + x_t U_t V_t)、U は d×r、V は r×d、V=0 で初期化し、開始時は L2 正規化のみと等価。ヘッドの形は 2dr パラメータ（d=4096 で 2.1M）で、d²（16.8M）より小さく、更新が共有 r 次元部分空間に限られる (p.4)。テキスト側のモデルは凍結で、クリップ・クエリとも最終層から 1 ベクトルを取る (p.4)。

**ベース損失 3 つ（Plain 学習の中身）** (p.4):
- L_nce: テキスト→動画の InfoNCE、温度 τ=0.05。負例に逆方向のクリップとシャッフルしたクリップを含む。
- L_template: SSv2 上の InfoNCE。テンプレート名をクエリ、同テンプレートのクリップを正例とする。
- L_margin: 同じハード負例に対する softplus マージン損失（マージン定数なし）(p.12)。

**Keep loss（H1）** (p.4):

L_keep = [1 − cos(f(x_v), x_v^0)] + [1 − cos(g(x_t), x_t)]

x_v^0 は同じクリップのベースモデル埋め込み。テキスト側は LoRA が無いので元の埋め込み x_t そのもの。RTime では順方向・逆方向の両クリップに適用する。重みではなく出力埋め込みをアンカーする。

**Pair loss（H2）** (p.4, p.5):
- 順方向クリップ x_v、逆再生コピー x̃_v、凍結テキスト埋め込み x_t（順方向クエリ）、x̃_t（逆方向クエリ）、s(x_v, x_t)=cos(f(x_v), g(x_t))。
- マージン m = s(x_v,x_t) − s(x̃_v,x_t) > 0（順方向クエリは順方向クリップを好む）、m̃ = s(x̃_v,x̃_t) − s(x_v,x̃_t) > 0。
- pair-margin loss: L_pm = ½[φ(−m) + φ(−m̃)]、φ(z)=softplus(z/τ)。L_margin のうち「各クリップとその逆再生コピー」の部分に追加の重みを与え、このペアだけで平均したものに相当する。
- 逆再生クリップのキャプションを持つのは RTime のみなので、pair loss は RTime クリップだけに使う。
- 変種 diff loss: d_v=f(x_v)−f(x̃_v)、d_t=g(x_t)−g(x̃_t) として L_diff=1−cos(d_v,d_t)。pair-margin loss はこれを暗黙に、正規化なしで行う（m+m̃=⟨d_v,d_t⟩）。test ペア上の cos(d_v,d_t) を alignment と呼ぶ。

**中間層 LoRA（H3）** (p.5): rank 32 の LoRA を Qwen の L12-23、InternVL の L8-19 に付ける。Qwen では 10.2M パラメータ追加。目的関数は出力にしか掛からないので全重み版（Ours (all weights)）にも適用できる。

**総合目的関数** (p.5): L = L_nce + w_t·L_template + λ·L_margin + β·L_keep + w_p·L_pair。L_pair=L_pm で w_p=3（Qwen）/ 5（InternVL）、w_t=1、λ=1、β=10 が Ours。diff loss 版（Ours (diff loss)）は w_p=1。

**学習** (p.5): AdamW、1 エポック、23,955 クリップ（SSv2 8,550・RTime 6,555・MSR-VTT 8,850）、バッチ 64。学習率は LoRA 10⁻⁴、出力ヘッド 10⁻³、全重み 2×10⁻⁵。

### 実験設定

| 項目 | 値 | 出典 |
|---|---|---|
| ベースモデル | Qwen3-VL-Embedding-8B（36 層）、InternVL2-8B-RA（32 層） | (p.3) |
| 学習データ | 23,955 クリップ = SSv2 8,550（テンプレートあたり 50 の部分集合）+ RTime 6,555（逆キャプション付き学習クリップ）+ MSR-VTT 8,850（9k 学習動画の 8,850 本、20 キャプション中 5 を使用） | (p.5, p.12) |
| 保持クリップ | 各ソースから 150 クリップ（計 450）を学習に使わず監視・選択チェック用に保持。RTime 学習クリップ 60 本はダウンロード不可 | (p.12) |
| LoRA | rank 32、lora_alpha=32（スケール 1）、[[wiki/concepts/dropout|dropout]] なし。A は Kaiming-uniform、B=0。self-attention の q/k/v/o 射影に付け MLP には付けない。InternVL は fused qkv に 3 つの別アダプタ | (p.11) |
| 学習可能パラメータ | Qwen: LoRA 10.2M + 出力ヘッド 4.2M。全重み版は 36 デコーダ層 6.9B（トークン埋め込みと最終 norm は凍結）。TARA レシピはトークン埋め込みも学習し 7.6B | (p.11) |
| 精度 | ベースは bf16 + gradient checkpointing、LoRA とヘッドは fp32 | (p.11) |
| 最適化 | AdamW、1 エポック（374 ステップ）、バッチ 64、cosine decay（ピークの 0.1 まで）× 50 ステップ線形ウォームアップ、weight decay は LoRA・全重みで 0、ヘッドで 0.01、勾配クリップ 1 | (p.11) |
| 損失の重み | w_t=1、λ=1、β=10、w_p=3（Qwen）/ 5（InternVL）、diff loss は w_p=1、τ=0.05 | (p.11) |
| ハード負例 | RTime・SSv2 の各クエリに 2 つ: クリップの逆再生コピー、順方向クリップのフレームシャッフル 1 つ（逆再生 RTime クリップのクエリは順方向クリップとシャッフル）。MSR-VTT は順方向のみでハード負例なし。シャッフルは 16 フレームの非恒等ランダム置換でクリップ・エポックごとに再抽出 | (p.11, p.12) |
| 1 ソース除去ランのステップ数 | 残りデータで 1 エポック = 236〜271 ステップ（通常は 374） | (p.12) |
| バッチ構成 | 64 ソース動画で約 146 クリップ（逆再生・シャッフル含む）・82 クエリ | (p.12) |
| 入力 | 16 フレーム、全モデル共通。Qwen は指示文 "Retrieve videos relevant to the user's query." を使い約 1,300 トークン/クリップ。InternVL は 448×448（256 トークン）で "Summary above video in one word:" / "Summary above sentence in one word:" | (p.11, p.13) |
| 埋め込み | 最終 norm 後の最終トークン状態を L2 正規化 | (p.11) |
| 計算資源 | A100 80GB 1 枚。Ours（Qwen）は 5.5 時間（L12 から checkpoint、ピークメモリ 64GiB）、全ベンチマークの評価 1 回に 1.9-2.3 時間。Ours (all weights) は 14.4 時間（ピーク GPU メモリ 38GiB、fp32 マスター重みと AdamW モーメント 77.6 GiB を CPU に置く）。InternVL の Ours は gradient caching 込みで 25-28 時間 | (p.12) |
| シード | 3 シード平均。95% 信頼区間は 10,000 回の階層ブートストラップ（シード→テスト単位の 2 段、モデル間で対応） | (p.5, p.13) |
| 比較対象 | No tuning、Plain（LoRA / 全重み）、TARA レシピ（再構築）、TARA(LoRA)、CaRe-7B、GVE-7B、LamRA-Ret、Tarsier2+TARA（公開モデル）、WiSE-FT、アンサンブル TARA⊕Qwen / TARA⊕Ours | (p.7) |

**ベンチマークと指標** (p.3, p.13 Table 5):
- General: MSR-VTT・DiDeMo・ActivityNet・VATEX・MSVD・LSMDC の 6 つ。general R@1 はその平均。
- RTime: 990 本の順方向テストクリップと逆再生コピー。RTime Origin（ギャラリーは順方向のみ）と RTime Hard（両方、R@1）、RTime Binary（クエリごとにクリップと逆再生コピーのどちらかを選ぶ精度、チャンス 50）。
- CiA (Chirality in Action): SSv2・Charades・EPIC 上の反対動作ペア。クラス名がクエリ、そのクラスの全クリップが正例で mAP。Chiral ギャラリー（クエリクラスとその反対）が主、Static は「他の各ペアから反対でないクラスを 1 つ」を足したもの、All は全クラス。
- SSv2-Template（SSv2-T）: 174 のテンプレート名（物体は隠す）がクエリ。学習時にもテンプレート名が（別クリップで）使われるため、SSv2-T の向上は未見テキストへの転移を示さない。SSv2-Label は同じクリップに物体入りクエリ。
- 学習に使う: SSv2・RTime・MSR-VTT。未見: CiA-Charades・CiA-EPIC と他 5 つの general。
- Lk は層 k の出力（0 始まり）。

**テストセット一覧（Table 5）** (p.13):

| ベンチマーク | クリップ数 | クエリ数 | 指標 | 学習との関係 |
|---|---|---|---|---|
| RTime | 990 | 1,980 | R@1/acc. | same domain |
| SSv2-T | 2,088 | 174 | R@1 | same domain |
| SSv2-Label | 2,088 | 1,989 | R@1 | same domain |
| CiA-SSv2 | 1,430 | 32 | mAP | same domain |
| CiA-Charades | 5,498 | 56 | mAP | unseen |
| CiA-EPIC | 3,108 | 132 | mAP | unseen |
| MSR-VTT 1k-A | 1,000 | 1,000 | R@1 | same domain |
| DiDeMo | 1,003 | 1,003 | R@1 | unseen |
| ActivityNet | 4,917 | 4,917 | R@1 | unseen |
| VATEX | 1,303 | 13,030 | R@1 | unseen |
| MSVD | 670 | 27,763 | R@1 | unseen |
| LSMDC | 1,000 | 1,000 | R@1 | unseen |

補足 (p.13): RTime は 1,000 本中ダウンロード可能な 990 本。DiDeMo と ActivityNet は動画内の文を 1 段落に連結し、DiDeMo は最初の 31 秒を使う（1,004 本中 1 本は読めず全モデルで除外）。VATEX は HGR テスト分割のうち入手可能な 1,303 本。same domain は「データセットの学習分割は学習に使うがテストクリップは使わない」の意。

**評価プロトコル** (p.12): text-to-video、1 クリップ 1 ベクトル、最終層、16 フレーム（クリップまたは注釈区間から round(linspace(0,n-1,16)) で一様抽出、学習時と同じ規則）。RTime の逆再生クリップは同じ 16 フレームの逆順。CiA は TARA 公式プロトコル（クエリごとの AP を平均）で、変更点は CiA-SSv2 のクエリがテンプレートの物体名詞を埋める点のみ（TARA の生テンプレートは複数クラスが同一クエリ文字列になるため）。Chiral は影響を受けない (p.12)。CiA はゼロショット分類に近いクラス単位の検索で、例として Static は "putting a blanket somewhere" と "putting a broom somewhere" を順位付けする (p.12)。

### 主結果

**Table 1: 主結果**（%、3 シードの平均±標準偏差。太字は列・モデルごとの最良。*は学習に未使用）(p.6, Table 1。PDF 画像で太字位置を確認)

太字（Qwen）: Mean of 6 は No tuning・Ours w/o pair loss・Ours（いずれも 58.4）、MSR-VTT は Ours (all weights) 56.5、Hard は Ours (all weights) 64.2、Binary は Ours (all weights) 73.5、Origin は No tuning 89.5、CiA-SSv2 は Ours (all weights) 88.9、Charades は Ours 72.4、EPIC は Plain(LoRA) 75.6、Template は Plain(all weights) 64.8、Label は Ours (all weights) 59.1。太字（InternVL）: Mean of 6 は Ours w/o pair loss 46.8、MSR-VTT は Ours w/o pair loss 45.0、Hard は Ours 54.0、Binary は Ours 69.8、Origin は Ours w/o pair loss 78.9、CiA-SSv2 は Ours 78.2、Charades は Ours 65.3、EPIC は Ours 68.8、Template は Plain(LoRA) 53.1、Label は Ours w/o pair loss 35.7。

| モデル / 手法 | General Mean of 6 | General MSR-VTT | RTime Hard | RTime Binary | RTime Origin | CiA SSv2 | CiA Charades* | CiA EPIC* | SSv2 Template | SSv2 Label |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-Embedding-8B** | | | | | | | | | | |
| No tuning | 58.4 | 56.1 | 55.5 | 62.8 | 89.5 | 72.2 | 61.7 | 62.7 | 22.4 | 45.3 |
| Plain (LoRA) | 54.7±0.3 | 53.0±0.1 | 57.8±0.8 | 68.7±0.7 | 84.5±0.9 | 87.7±0.7 | 71.4±0.7 | 75.6±1.1 | 63.2±2.0 | 47.2±1.2 |
| Plain (all weights) | 50.1±0.4 | 51.3±0.6 | 59.7±1.6 | 70.7±1.1 | 84.6±0.7 | 88.6±0.4 | 70.3±1.2 | 72.6±1.9 | 64.8±1.2 | 46.3±2.2 |
| Ours w/o pair loss | 58.4±0.2 | 56.1±0.4 | 58.6±0.2 | 66.8±0.2 | 89.0±0.2 | 85.0±0.5 | 67.3±0.1 | 69.4±0.1 | 54.8±2.3 | 54.7±0.4 |
| Ours | 58.4±0.2 | 56.3±0.6 | 63.2±0.6 | 72.0±0.4 | 89.4±0.1 | 86.6±0.8 | 72.4±0.2 | 75.3±0.3 | 51.9±2.3 | 54.2±0.4 |
| Ours (all weights) | 57.5±0.3 | 56.5±0.2 | 64.2±0.6 | 73.5±0.6 | 89.4±0.3 | 88.9±0.5 | 72.3±0.5 | 75.2±1.1 | 64.4±2.5 | 59.1±1.1 |
| **InternVL2-8B-RA** | | | | | | | | | | |
| No tuning | 46.0 | 43.9 | 45.3 | 58.0 | 78.4 | 61.1 | 54.8 | 59.1 | 15.5 | 23.8 |
| Plain (LoRA) | 44.7±0.5 | 44.5±0.4 | 49.1±0.6 | 66.0±0.2 | 73.5±0.5 | 77.9±0.7 | 62.5±0.7 | 65.9±1.5 | 53.1±0.3 | 34.2±0.8 |
| Ours w/o pair loss | 46.8±0.1 | 45.0±0.2 | 49.2±0.9 | 63.2±0.4 | 78.9±0.7 | 74.0±0.5 | 59.6±0.3 | 64.5±0.8 | 46.9±2.2 | 35.7±0.3 |
| Ours | 46.7±0.1 | 44.9±0.1 | 54.0±0.4 | 69.8±0.2 | 78.4±0.2 | 78.2±0.4 | 65.3±0.1 | 68.8±0.4 | 46.2±0.9 | 34.0±0.4 |

脚注 (p.6): Plain (LoRA) は同じ層・データで keep loss も pair loss も無い。w/o pair loss は w_p=0。Ours は base + keep + pair-margin（w_p は Qwen 3、InternVL 5）+ 中間層 LoRA。(all weights) は同じ損失を言語モデル全重みに適用。Ours (diff loss) は Table 8。

読み取り (p.5, p.6):
- Qwen のベースに対し、未見 general R@1（MSR-VTT を除く 5 つ）は −0.02 [−0.52, 0.48]。個別の general ベンチマークで有意な変化は無い。Plain (LoRA) は同 5 つで 3.8 [2.9, 4.6] 失い、Ours は全 general ベンチマークで Plain (LoRA) の上 (p.5)。
- RTime Hard +7.7 [5.6, 9.9]、Binary +9.2 [7.1, 11.2]、CiA-Charades +10.7 [9.4, 12.0]、CiA-EPIC +12.6 [10.7, 14.7] (p.5)。Vinoground（イベント順のみが異なるペアのキャプション）でも group score が +2.4 [0.5, 4.3] 上がるが、チャンス 16.7 を全モデルが下回る (p.5, Sec. H)。
- CiA の改善は Chiral。広いギャラリーでは結果が混在し、CiA-Charades Static は −5.1 [−7.0, −3.3] (p.6, 詳細は Table 11)。
- Ours は CiA-Charades Chiral で Plain (LoRA) をわずかに上回り（+1.0）、CiA-EPIC Chiral では同等（−0.3）。SSv2-T は学習テンプレートがテストクエリなので Plain 学習が上 (p.6)。
- SSv2-Label（クエリが学習テンプレートを言い換え）では Ours と Ours w/o pair loss が Qwen で約 9 ポイント上がり、Plain 学習はベース付近に留まる。keep loss が「テンプレートから学んだことを新しい言い回しへ転移させる」と解釈される。InternVL では全学習モデルが同様に上がる (p.6)。
- Pair loss の寄与（Ours w/o pair loss に上乗せ）: Hard +4.6 [3.0, 6.2]、Binary +5.2 [3.7, 6.8]、CiA-Charades +5.1 [4.4, 6.0]、CiA-EPIC +6.0 [4.9, 7.2]。general R@1 は下がらず、SSv2-T は −2.9 [−8.6, 2.7]。CiA 改善の約半分は pair loss 無しで得られる (p.6)。
- InternVL でも同じ傾向。未見 general R@1 は Ours で +0.7 [0.1, 1.2]、Plain (LoRA) で −1.8 [−2.7, −0.8] (p.6)。
- 全重み: Ours (all weights) は RTime Hard 64.2・general 57.5（Plain (all weights) は 50.1）。中間層 LoRA は全パラメータの 0.15%（出力ヘッドは両者で学習）で学習時間は全重みの半分未満 (Sec. A.1)。全重みに対し、Hard は −1.0 [−2.9, 0.8]、未見 CiA は同等、general は +0.9 [0.3, 1.5]。全重みは同じトレードオフ上でさらに先へ進むもの。SSv2-T も全重みが上 (p.6)。

**Table 2: TARA・公開モデル・WiSE-FT との比較**（Qwen、明記しない限り。General は 6 つの平均 R@1、Hard は RTime Hard、Cha./EPIC は CiA-Charades / CiA-EPIC Chiral。TARA 行は自前の再実行で、keep loss は text または both、LoRA 設定を使用。太字は単体モデルで最良、網掛けは本手法。*は未見）(p.7, Table 2。PDF 画像で太字位置を確認)

太字: General 59.2（+keep loss (text, video)）、Binary 75.1（TARA recipe）、EPIC 80.4（Tarsier2+TARA）、Hard 64.2（Ours (all w.)）、Cha. 72.4（Ours）、SSv2-T 64.4（Ours (all w.)）。網掛けは Ours と Ours (all w.) の 2 行。

| 手法 | General | Hard | Binary | Cha.* | EPIC* | SSv2-T |
|---|---|---|---|---|---|---|
| No tuning | 58.4 | 55.5 | 62.8 | 61.7 | 62.7 | 22.4 |
| TARA recipe | 44.8 | 57.2 | 75.1 | 67.8 | 75.0 | 30.8 |
| + keep loss (text) | 57.8 | 59.8 | 67.3 | 62.5 | 67.2 | 27.6 |
| + keep loss (text, video) | 59.2 | 57.9 | 65.5 | 62.0 | 65.7 | 22.8 |
| TARA (LoRA) | 57.2 | 56.9 | 64.7 | 63.2 | 65.2 | 24.5 |
| CaRe-7B | 46.2 | 48.9 | 59.5 | 53.8 | 61.9 | 23.6 |
| GVE-7B | 39.9 | 42.8 | 56.1 | 52.2 | 56.9 | 9.8 |
| LamRA-Ret | 44.8 | 41.9 | 52.8 | 53.0 | 57.9 | 11.5 |
| Tarsier2 + TARA | 48.4 | 56.5 | 70.8 | 69.0 | 80.4 | 42.5 |
| WiSE-FT, LoRA (α=0.5) | 58.9 | 61.0 | 68.5 | 68.6 | 70.2 | 53.4 |
| Ours | 58.4 | 63.2 | 72.0 | 72.4 | 75.3 | 51.9 |
| WiSE-FT, all w. (α=0.5) | 56.7 | 63.4 | 71.3 | 70.5 | 76.1 | 63.4 |
| Ours (all w.) | 57.5 | 64.2 | 73.5 | 72.3 | 75.2 | 64.4 |
| TARA ⊕ Qwen | 58.2 | 63.5 | 71.3 | 67.7 | 76.2 | 36.2 |
| TARA ⊕ Ours | 58.0 | 66.2 | 75.2 | 72.6 | 80.5 | 54.6 |

⊕ は公開 Tarsier2+TARA を第 2 のモデルとアンサンブルしたもの (p.7)。

読み取り (p.6, p.7):
- TARA レシピ（テキストのみで fine-tune）は学習率 2×10⁻⁵ で general 44.8、単体モデル最良の Binary 75.1。TARA の LoRA 設定では general 57.2 を保つが Hard はほとんど上がらず 56.9。「general と Hard の両方で Ours を上回る TARA 設定は無い」(p.6)。
- TARA 自身の評価でも general の低下を報告している（MSR-VTT NegBench R@5 79.8 → 70.2）(p.6)。
- TARA に text 側 keep loss を足すと general 57.8 に回復し、Ours は Hard +3.4、CiA-Charades +9.9、CiA-EPIC +8.1、SSv2-T +24.3 上回る。text と video の両側に keep loss を付けると general 59.2 と表中最高になるが Hard は 57.9 で動かない。general のみなら TARA レシピの方が良くなり得る (p.6)。
- TARA は Tarsier2 上で最良。Tarsier2 単体の general R@1 は本プロトコルで 12.3。公開 Tarsier2 + TARA が Ours を上回るのは CiA-EPIC のみ（general は 48.4）で、他の公開モデルは全列で下 (p.6)。
- アンサンブル TARA⊕Qwen は Hard を上げるがモデル 2 つと 2 倍長のベクトルが必要。Ours は Qwen より良い相方 (p.6, Sec. I.1)。
- WiSE-FT (LoRA) と比べ、同じ general R@1 で Ours は Hard +2.4 [1.0, 3.9]、Binary +3.2 [1.9, 4.6]、CiA-Charades +3.2 [2.3, 4.0]、CiA-EPIC +3.9 [2.6, 5.3]。Ours (diff loss) は WiSE-FT 曲線上に乗る (p.6)。全重みでは Ours (all weights) と両軸で一致する WiSE-FT 点は無い (p.7)。
- keep loss 無し（β=0）で学習した Ours を WiSE-FT すると Ours とほぼ同じ点に達する（Hard・Binary・CiA で 1 ポイント以内、SSv2-T は −3.3 [−9.3, 2.8]）。keep loss は α を選ばずに 1 回の学習で同じ点に到達する (p.7)。

**Table 6: ベンチマークごとの結果と 95% 階層ブートストラップ区間**（3 シード平均。太字は区間が 0 を除外する場合）(p.14, Table 6。PDF 画像で太字位置を確認。太字は「Ours−No tuning」「Ours−Plain(LoRA)」列の区間が 0 を含まないもの)

Qwen3-VL-Embedding-8B:

| ベンチマーク | Ours | No tuning | Ours − No tuning | Plain (LoRA) | Ours − Plain (LoRA) |
|---|---|---|---|---|---|
| MSR-VTT | 56.3 | 56.1 | +0.2 [−1.2, 1.6] | 53.0 | **+3.3 [1.4, 5.3]** |
| DiDeMo | 58.8 | 59.6 | −0.8 [−2.4, 0.7] | 52.8 | **+6.0 [4.0, 8.1]** |
| ActivityNet | 60.9 | 60.9 | +0.0 [−0.7, 0.7] | 55.3 | **+5.6 [4.3, 6.8]** |
| VATEX | 75.6 | 76.1 | −0.5 [−1.0, 0.1] | 72.1 | **+3.5 [2.7, 4.5]** |
| MSVD | 63.1 | 63.3 | −0.1 [−0.8, 0.5] | 59.8 | **+3.3 [2.2, 4.5]** |
| LSMDC | 35.5 | 34.2 | +1.3 [−0.3, 2.9] | 35.0 | +0.5 [−1.1, 2.1] |
| Mean of 6 | 58.4 | 58.4 | +0.0 [−0.5, 0.5] | 54.7 | **+3.7 [3.0, 4.4]** |
| RTime Hard | 63.2 | 55.5 | **+7.7 [5.6, 9.9]** | 57.8 | **+5.4 [3.7, 7.2]** |
| RTime Binary | 72.0 | 62.8 | **+9.2 [7.1, 11.2]** | 68.7 | **+3.2 [1.6, 4.9]** |
| RTime Origin | 89.4 | 89.5 | −0.1 [−1.4, 1.2] | 84.5 | **+4.9 [3.3, 6.6]** |
| CiA-Charades Chiral | 72.4 | 61.7 | **+10.7 [9.4, 12.0]** | 71.4 | **+1.0 [0.0, 2.0]** |
| CiA-Charades Static | 24.7 | 29.8 | **−5.1 [−7.0, −3.3]** | 22.0 | **+2.7 [1.8, 3.7]** |
| CiA-Charades All | 19.6 | 19.8 | −0.2 [−1.6, 1.2] | 17.5 | **+2.2 [1.4, 3.0]** |
| CiA-EPIC Chiral | 75.3 | 62.7 | **+12.6 [10.7, 14.7]** | 75.6 | −0.3 [−2.1, 1.2] |
| CiA-EPIC Static | 32.1 | 33.3 | −1.1 [−3.4, 1.1] | 25.4 | **+6.7 [4.4, 9.2]** |
| CiA-EPIC All | 26.2 | 23.1 | **+3.1 [1.3, 5.0]** | 20.7 | **+5.5 [3.5, 7.6]** |
| SSv2-T | 51.9 | 22.4 | **+29.5 [21.8, 37.2]** | 63.2 | **−11.3 [−18.4, −4.2]** |
| SSv2-Label | 54.2 | 45.3 | **+8.9 [7.2, 10.7]** | 47.2 | **+7.1 [5.0, 9.1]** |

InternVL2-8B-RA:

| ベンチマーク | Ours | No tuning | Ours − No tuning | Plain (LoRA) | Ours − Plain (LoRA) |
|---|---|---|---|---|---|
| MSR-VTT | 44.9 | 43.9 | +1.0 [−0.5, 2.4] | 44.5 | +0.3 [−1.5, 2.2] |
| DiDeMo | 44.3 | 43.2 | +1.2 [−0.6, 3.0] | 41.2 | **+3.1 [0.9, 5.4]** |
| ActivityNet | 52.4 | 52.2 | +0.2 [−0.6, 1.0] | 48.2 | **+4.2 [2.8, 5.5]** |
| VATEX | 63.0 | 62.7 | +0.3 [−0.5, 1.0] | 59.3 | **+3.6 [2.6, 4.6]** |
| MSVD | 51.6 | 50.9 | +0.7 [−0.3, 1.8] | 50.7 | +1.0 [−0.4, 2.3] |
| LSMDC | 24.3 | 23.4 | +0.9 [−0.7, 2.4] | 24.1 | +0.2 [−1.5, 1.9] |
| Mean of 6 | 46.7 | 46.0 | **+0.7 [0.2, 1.2]** | 44.7 | **+2.1 [1.3, 2.8]** |
| RTime Hard | 54.0 | 45.3 | **+8.7 [6.5, 11.0]** | 49.1 | **+4.8 [3.1, 6.6]** |
| RTime Binary | 69.8 | 58.0 | **+11.8 [9.4, 14.1]** | 66.0 | **+3.8 [2.3, 5.4]** |
| RTime Origin | 78.4 | 78.4 | +0.0 [−1.9, 1.9] | 73.5 | **+4.9 [2.9, 7.0]** |
| CiA-Charades Chiral | 65.3 | 54.8 | **+10.6 [9.0, 12.2]** | 62.5 | **+2.8 [1.7, 3.9]** |
| CiA-Charades Static | 25.6 | 23.0 | **+2.6 [1.2, 4.2]** | 28.2 | **−2.6 [−3.5, −1.7]** |
| CiA-Charades All | 17.8 | 12.7 | **+5.1 [4.0, 6.2]** | 19.0 | **−1.2 [−1.8, −0.6]** |
| CiA-EPIC Chiral | 68.8 | 59.1 | **+9.7 [7.9, 11.7]** | 65.9 | **+2.9 [1.0, 5.0]** |
| CiA-EPIC Static | 18.6 | 19.1 | −0.5 [−2.3, 1.2] | 19.2 | −0.7 [−2.4, 0.9] |
| CiA-EPIC All | 13.5 | 11.9 | **+1.5 [0.4, 2.7]** | 14.0 | −0.6 [−1.8, 0.7] |
| SSv2-T | 46.2 | 15.5 | **+30.7 [23.0, 38.3]** | 53.1 | **−6.9 [−13.0, −0.8]** |
| SSv2-Label | 34.0 | 23.8 | **+10.2 [8.5, 11.9]** | 34.2 | −0.2 [−1.9, 1.6] |

個別ベンチマークの要約 (p.13): Qwen で Ours のベース比変化は DiDeMo の −0.8 [−2.4, 0.7] から LSMDC の +1.3 [−0.3, 2.9] までで有意なものは無い。InternVL では Ours が general R@1・RTime Hard・Binary・両未見 CiA の Chiral でベースと Plain (LoRA) の両方を上回り、RTime Origin はベースと同等、SSv2-T は Plain (LoRA) を下回る。

**Table 8: Ours (diff loss) の行**（Table 1 に無い行。3 シード平均±標準偏差、w_p=1）(p.17, Table 8)

| モデル / 手法 | General Mean of 6 | General MSR-VTT | RTime Hard | RTime Binary | RTime Origin | CiA SSv2 | CiA Charades* | CiA EPIC* | SSv2 Template | SSv2 Label |
|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-Embedding-8B** | | | | | | | | | | |
| Ours (diff loss) | 58.3±0.3 | 56.1±0.4 | 60.7±0.3 | 69.3±0.4 | 89.0±0.1 | 86.1±0.2 | 70.0±0.1 | 72.8±0.3 | 54.0±2.1 | 54.7±0.4 |
| Ours (diff loss, all weights) | 57.9±0.2 | 56.3±0.2 | 63.3±0.6 | 72.1±0.8 | 88.9±0.2 | 88.4±0.3 | 71.2±1.5 | 73.9±0.9 | 65.7±2.9 | 58.5±0.7 |
| **InternVL2-8B-RA** | | | | | | | | | | |
| Ours (diff loss) | 46.8±0.2 | 44.9±0.2 | 52.2±1.0 | 66.6±0.9 | 78.9±0.6 | 76.4±0.7 | 61.7±0.1 | 66.4±0.9 | 46.6±3.0 | 35.2±0.4 |

**Table 11: Qwen の全 CiA ギャラリー（mAP %、3 シード平均±標準偏差）** (p.22, Table 11)。Ours は pair-margin loss。「Diff loss, w_p=5」以下は Ours (diff loss) の変種（λ×5 と λ×10 の 2 行は pair loss 無し）。

| 手法 | Charades* Chiral | Charades* Static | Charades* All | EPIC* Chiral | EPIC* Static | EPIC* All | SSv2 Chiral | SSv2 Static | SSv2 All |
|---|---|---|---|---|---|---|---|---|---|
| No tuning | 61.7 | 29.8 | 19.8 | 62.7 | 33.3 | 23.1 | 72.2 | 55.0 | 41.9 |
| Plain (LoRA) | 71.4±0.7 | 22.0±0.6 | 17.5±0.5 | 75.6±1.1 | 25.4±1.4 | 20.7±0.9 | 87.7±0.7 | 76.1±2.1 | 66.2±2.4 |
| Ours w/o pair loss | 67.3±0.1 | 27.6±0.2 | 20.5±0.1 | 69.4±0.1 | 34.1±0.8 | 26.1±0.4 | 85.0±0.5 | 75.7±0.8 | 64.8±0.8 |
| Ours (diff loss) | 70.0±0.1 | 26.1±0.3 | 20.2±0.2 | 72.8±0.3 | 32.8±1.0 | 26.3±0.6 | 86.1±0.2 | 74.3±1.0 | 64.0±0.8 |
| Ours (all weights) | 72.3±0.5 | 23.7±0.5 | 18.8±0.5 | 75.2±1.1 | 26.7±2.5 | 21.6±2.1 | 88.9±0.5 | 79.5±0.9 | 69.4±0.9 |
| Ours (diff loss, all weights) | 71.2±1.5 | 25.3±0.3 | 19.8±0.6 | 73.9±0.9 | 28.6±0.8 | 22.7±0.7 | 88.4±0.3 | 80.2±0.6 | 69.1±0.4 |
| Plain (all weights) | 70.3±1.2 | 18.7±1.1 | 14.7±1.0 | 72.6±1.9 | 14.9±0.2 | 11.7±0.1 | 88.6±0.4 | 78.3±1.5 | 68.8±2.0 |
| Pair margin, w_p=5 | 73.3±0.2 | 23.9±0.3 | 19.1±0.2 | 76.4±0.5 | 31.5±0.8 | 26.0±0.7 | 86.8±0.8 | 71.5±0.6 | 62.1±0.3 |
| Pair margin + diff loss | 73.1±0.3 | 23.9±0.3 | 19.0±0.2 | 76.4±0.3 | 31.3±1.1 | 26.1±0.9 | 86.9±0.9 | 72.1±0.8 | 62.5±0.5 |
| Diff loss, w_p=5 | 73.4±0.2 | 21.5±0.2 | 17.1±0.1 | 76.7±0.4 | 27.4±0.9 | 23.3±0.7 | 87.3±0.6 | 67.7±0.7 | 58.4±0.2 |
| w/o pair loss, λ×5 | 71.2±0.3 | 25.3±0.1 | 19.8±0.0 | 73.4±0.5 | 32.1±0.7 | 25.6±0.8 | 87.1±0.6 | 73.7±1.0 | 64.0±1.0 |
| w/o pair loss, λ×10 | 72.9±0.4 | 23.7±0.2 | 18.9±0.1 | 75.1±0.7 | 30.7±0.5 | 24.9±0.6 | 87.6±0.7 | 72.0±1.3 | 62.5±1.4 |
| β=3 | 72.9±0.2 | 23.3±0.4 | 18.5±0.3 | 76.8±1.2 | 29.6±1.0 | 24.6±0.8 | 87.5±0.4 | 73.7±1.3 | 63.6±1.4 |
| Generated reversed queries | 71.5±0.2 | 25.3±0.2 | 19.8±0.2 | 75.5±0.3 | 32.8±1.0 | 26.8±0.6 | 87.7±0.4 | 75.2±1.0 | 65.4±1.0 |
| Diff loss, w_p=5, shuffled rev. query | 70.2±0.3 | 24.9±0.2 | 19.3±0.1 | 72.3±0.3 | 31.1±1.1 | 25.3±0.9 | 86.0±0.6 | 72.7±0.9 | 62.4±0.9 |
| Shuffled target | 67.4±0.1 | 27.7±0.2 | 20.5±0.2 | 69.6±0.2 | 34.0±1.0 | 26.2±0.6 | 84.9±0.4 | 75.6±0.7 | 64.8±0.7 |

**Table 12: InternVL の全 CiA ギャラリー**（mAP %、3 シード。Ours は w_p=5 の pair-margin loss）(p.22, Table 12)

| 手法 | Charades* Chiral | Charades* Static | Charades* All | EPIC* Chiral | EPIC* Static | EPIC* All | SSv2 Chiral | SSv2 Static | SSv2 All |
|---|---|---|---|---|---|---|---|---|---|
| No tuning | 54.8 | 23.0 | 12.7 | 59.1 | 19.1 | 11.9 | 61.1 | 40.4 | 26.3 |
| Plain (LoRA) | 62.5±0.7 | 28.2±0.5 | 19.0±0.2 | 65.9±1.5 | 19.2±0.8 | 14.0±0.4 | 77.9±0.7 | 67.1±1.0 | 52.7±0.4 |
| Ours w/o pair loss | 59.6±0.3 | 27.3±0.1 | 17.2±0.0 | 64.5±0.8 | 21.3±0.2 | 14.8±0.2 | 74.0±0.5 | 64.1±0.4 | 49.6±0.1 |
| Ours | 65.3±0.1 | 25.6±0.3 | 17.8±0.2 | 68.8±0.4 | 18.6±0.3 | 13.5±0.2 | 78.2±0.4 | 62.4±1.5 | 50.1±1.0 |
| Ours (diff loss) | 61.7±0.1 | 26.7±0.2 | 17.4±0.1 | 66.4±0.9 | 20.2±0.5 | 14.6±0.3 | 76.4±0.7 | 63.8±0.6 | 50.8±0.3 |
| Diff loss, w_p=5 | 65.1±0.4 | 23.8±0.2 | 16.4±0.2 | 69.6±0.9 | 17.2±0.1 | 13.0±0.2 | 78.3±0.1 | 60.7±0.9 | 49.2±0.5 |
| w/o pair loss, λ×5 | 62.2±0.5 | 26.3±0.2 | 17.3±0.0 | 67.0±1.0 | 20.0±0.3 | 14.3±0.1 | 77.6±0.9 | 63.6±0.8 | 50.9±0.3 |

Static と All の読み取り (p.21): Qwen で Ours のベース比は Static が −5.1 と −1.1、All が −0.2 と +3.1（CiA-Charades と CiA-EPIC）。Ours (diff loss) は Static の損失が小さい（CiA-Charades −3.7、CiA-EPIC −0.4）。Static の低下は主に出力ヘッド由来 (Sec. B.5)。InternVL では Ours は CiA-Charades の Static と All をベース比 +2.6 と +5.1 上げ、CiA-EPIC Static はほぼ保つ（−0.5）(p.21)。物体分割では、Static の低下は「同じ動詞で別の物体」のクラスに集中する。Ours で CiA-Charades −10.4 [−12.9, −8.1]、CiA-EPIC −7.4 [−9.5, −5.2]（ベース比）、Ours (diff loss) は −8.5 と −5.8 (p.21)。

**Table 13: Vinoground（ゼロショット、Qwen、3 シード平均±標準偏差）** (p.22, Table 13)

Vinoground は 500 ペアの短いクリップとキャプション。ペアの 2 キャプションは同じ語でイベント順だけが異なり、2 つのクリップがその 2 通りの順を示す。text score は両クリップが自分のキャプションを好む場合、video score は両キャプションが自分のクリップを好む場合、group score は両方が成り立つ場合に正解。チャンスは 25、25、16.7 (p.21)。カテゴリ別は action 257・object 160・viewpoint 83 ペア (p.22)。右側 3 列は group score のカテゴリ別。

| 手法 | Text | Video | Group | Action | Object | Viewp. |
|---|---|---|---|---|---|---|
| No tuning | 18.8 | 8.2 | 3.8 | 2.7 | 6.3 | 2.4 |
| Plain (LoRA) | 22.8±0.2 | 11.7±0.8 | 6.5±0.6 | 4.3 | 12.3 | 2.4 |
| Ours w/o pair loss | 19.8±1.7 | 9.0±0.2 | 4.5±0.5 | 2.1 | 9.6 | 2.0 |
| Ours (diff loss) | 22.1±0.4 | 9.7±0.2 | 5.3±0.3 | 2.5 | 11.0 | 2.8 |
| w/o pair loss, λ×5 | 22.9±1.3 | 9.5±0.6 | 5.3±1.2 | 2.3 | 11.5 | 2.4 |
| Ours | 23.7±1.0 | 10.9±0.3 | 6.2±0.2 | 2.9 | 12.5 | 4.4 |

Ours はベースに対し 3 スコアすべてで上（text +4.9 [2.1, 7.9]、video +2.7 [0.2, 5.3]、group +2.4 [0.5, 4.3]）、Ours w/o pair loss に対しても上（text +3.9 [1.1, 6.7]、video +1.9 [0.2, 3.7]、group +1.7 [0.4, 3.1]）。したがってベース比の向上の大半は pair loss による。Plain (LoRA) は Ours とほぼ同じスコア（group 6.5）だが general R@1 を 3.7 失う (p.21)。ベース比で最も伸びるのは object カテゴリ (p.21)。全モデルがチャンスを下回るのは原研究 [53] の埋め込みモデルと同様 (p.21)。選択を反転しても上がらない（各クリップが自分のキャプションを好む場合のみ正解にするため）(p.21)。

**追加の Charades テキスト→動画検索**（Qwen、テスト分割 1,863 動画、各動画のスクリプトがクエリ、動画全体から 16 フレーム。どのモデルも Charades では学習しない。CiA-Charades の元動画を全て含むので独立ではない）(p.12): ベース 29.8、Ours 30.8±0.1、Ours w/o pair loss 30.6±0.1、TARA (LoRA) 30.3±0.1、Ours (all weights) 28.9±0.3、Plain (LoRA) 26.1±0.5、TARA レシピ 23.9±1.4、Plain (all weights) 16.3±1.1。Charades は概ね general R@1 に沿う。

### Ablation・分析

**Table 3: Qwen の ablation（Table 7 の部分集合）**（3 シード。Plain は β=w_p=0。lr は学習率、L2-SP は初期重みへの L2 減衰、λ×5 はハード負例マージン重みの 5 倍、(diff loss) は pair loss に diff loss（w_p=1）を使用）(p.7, Table 3)

| 手法 | General | Hard | Binary | Cha.* | EPIC* | SSv2-T |
|---|---|---|---|---|---|---|
| Ours (w_p=3, β=10) | 58.4 | 63.2 | 72.0 | 72.4 | 75.3 | 51.9 |
| **Keeping general retrieval** | | | | | | |
| Plain | 54.7 | 57.8 | 68.7 | 71.4 | 75.6 | 63.2 |
| Plain + L2-SP | 56.6 | 56.4 | 65.6 | 67.3 | 68.0 | 45.4 |
| β=0, lr×1/5 (diff loss) | 56.1 | 57.6 | 67.9 | 69.4 | 72.6 | 53.6 |
| β=3, no pair | 58.1 | 59.2 | 68.0 | 69.9 | 73.4 | 63.0 |
| β=3 (diff loss) | 57.7 | 60.7 | 70.5 | 72.9 | 76.8 | 61.9 |
| **Pair loss** | | | | | | |
| Ours w/o pair loss | 58.4 | 58.6 | 66.8 | 67.3 | 69.4 | 54.8 |
| w/o pair loss, λ×5 | 57.9 | 60.0 | 69.2 | 71.2 | 73.4 | 53.1 |
| Diff loss, w_p=5 | 57.8 | 62.1 | 72.3 | 73.4 | 76.7 | 52.3 |
| Pair margin, w_p=5 | 58.5 | 64.1 | 73.0 | 73.3 | 76.4 | 49.2 |

**Table 7: 完全な ablation（Qwen、3 シード平均。§ は 1 シード）** (p.15, Table 7)

凡例 (p.15): Pair margin は L_pm。Inner product は cosine の代わりに ⟨d_v, d_t⟩ を使う diff loss。λ×k はハード負例マージン損失の重み λ の k 倍。Plain は keep loss も pair loss も無い。行名に断りが無い限り Parts of the loss・Target of the diff loss・Keep weight の行は Ours (diff loss) の変種。† pair loss は RTime を要するので、RTime を除いた行は代わりに SSv2 の反対動作ペアを使う。

| 手法 | General | Hard | Binary | Cha.* | EPIC* | SSv2-T |
|---|---|---|---|---|---|---|
| Ours (pair margin, w_p=3, β=10) | 58.4 | 63.2 | 72.0 | 72.4 | 75.3 | 51.9 |
| Ours (diff loss, w_p=1) | 58.3 | 60.7 | 69.3 | 70.0 | 72.8 | 54.0 |
| **Forms and weights of the pair loss** | | | | | | |
| Ours w/o pair loss (w_p=0) | 58.4 | 58.6 | 66.8 | 67.3 | 69.4 | 54.8 |
| Diff loss, w_p=5 | 57.8 | 62.1 | 72.3 | 73.4 | 76.7 | 52.3 |
| w/o pair loss, λ×5 | 57.9 | 60.0 | 69.2 | 71.2 | 73.4 | 53.1 |
| w/o pair loss, λ×2 | 58.2 | 59.3 | 67.7 | 68.6 | 71.0 | 53.1 |
| w/o pair loss, λ×10 | 57.2 | 60.5 | 70.8 | 72.9 | 75.1 | 51.1 |
| Inner product, weight 1 § | 58.5 | 59.3 | 67.8 | 68.6 | 71.5 | 53.4 |
| Inner product, weight 5 § | 56.5 | 56.0 | 71.3 | 73.6 | 77.4 | 49.4 |
| Inner product, weight 20 | 32.4 | 28.6 | 70.8 | 72.6 | 83.4 | 26.2 |
| Pair margin, w_p=5 | 58.5 | 64.1 | 73.0 | 73.3 | 76.4 | 49.2 |
| Pair margin + diff loss | 58.2 | 63.4 | 72.5 | 73.1 | 76.4 | 51.3 |
| **Parts of the loss** | | | | | | |
| No margin | 58.6 | 60.0 | 68.2 | 68.7 | 71.5 | 54.6 |
| No template loss | 58.1 | 61.9 | 70.9 | 71.0 | 72.6 | 25.7 |
| Reversed neg. only § | 58.7 | 62.0 | 70.1 | 70.7 | 74.1 | 52.9 |
| No hard neg. or template | 58.9 | 63.0 | 71.1 | 68.1 | 69.8 | 28.9 |
| Fixed text head | 58.6 | 58.6 | 66.6 | 67.6 | 70.0 | 49.4 |
| LoRA, no heads | 58.6 | 58.5 | 66.5 | 66.6 | 69.1 | 42.1 |
| Heads, no LoRA | 57.2 | 56.7 | 65.2 | 66.2 | 67.6 | 43.3 |
| **Target of the diff loss** | | | | | | |
| Shuffled target | 58.4 | 58.5 | 66.6 | 67.4 | 69.6 | 52.9 |
| Diff loss, w_p=5, shuffled rev. query | 58.0 | 60.0 | 69.2 | 70.2 | 72.3 | 54.0 |
| Generated rev. queries | 58.3 | 60.7 | 69.4 | 71.5 | 75.5 | 54.6 |
| Generated, shuffled rev. query | 58.2 | 60.7 | 69.4 | 70.6 | 73.9 | 53.6 |
| Generated, diff loss, w_p=5 | 55.9 | 60.6 | 72.0 | 75.3 | 82.0 | 49.8 |
| Generated, pair margin, w_p=5 | 57.7 | 63.8 | 73.0 | 74.7 | 78.7 | 52.3 |
| **Keep weight** | | | | | | |
| β=0 | 53.8 | 58.1 | 70.7 | 73.9 | 78.2 | 62.8 |
| β=0, w_p=0 (Plain) | 54.7 | 57.8 | 68.7 | 71.4 | 75.6 | 63.2 |
| β=3 | 57.7 | 60.7 | 70.5 | 72.9 | 76.8 | 61.9 |
| β=3, w_p=0 | 58.1 | 59.2 | 68.0 | 69.9 | 73.4 | 63.0 |
| β=30 | 58.6 | 58.5 | 66.3 | 66.3 | 68.1 | 50.6 |
| β=0, learning rate ×1/5 | 56.1 | 57.6 | 67.9 | 69.4 | 72.6 | 53.6 |
| Plain + L2-SP | 56.6 | 56.4 | 65.6 | 67.3 | 68.0 | 45.4 |
| Neighbor keep loss | 58.2 | 59.0 | 67.3 | 70.0 | 70.4 | 60.3 |
| **All weights** | | | | | | |
| Ours (all weights) | 57.5 | 64.2 | 73.5 | 72.3 | 75.2 | 64.4 |
| Ours (diff loss, all weights) | 57.9 | 63.3 | 72.1 | 71.2 | 73.9 | 65.7 |
| Plain (all weights) | 50.1 | 59.7 | 70.7 | 70.3 | 72.6 | 64.8 |
| **Training data (one set removed)** | | | | | | |
| Without SSv2 | 58.6 | 63.0 | 71.8 | 72.6 | 76.6 | 25.9 |
| Without MSR-VTT | 57.4 | 63.0 | 71.4 | 72.5 | 75.0 | 53.6 |
| Without SSv2 (diff loss) | 58.6 | 61.3 | 70.2 | 71.0 | 74.4 | 24.1 |
| Without RTime (diff loss) † | 58.5 | 58.7 | 66.6 | 68.0 | 70.3 | 55.0 |
| Without MSR-VTT (diff loss) | 57.0 | 60.0 | 68.5 | 69.9 | 72.1 | 55.4 |
| Without MSR-VTT, w/o pair loss | 57.1 | 58.6 | 66.4 | 67.7 | 69.6 | 54.0 |
| Without MSR-VTT, Plain | 49.7 | 58.1 | 68.8 | 71.6 | 75.6 | 61.7 |

**Keep loss: general を保つ仕組み** (p.7)
- β はフロンティア上を動かす。diff loss 版で β=0 の general 53.8 が β=30 で 58.6 に上がり、SSv2-T は 62.8 から 50.6 に下がる（Table 7 参照）(p.7)。
- 学習率を 1/5 にして重みの動きを減らしても general は 56.1。β=3 の keep loss（フル学習率）は 57.7（いずれも diff loss）(p.7)。
- pair loss 無しで、L2-SP は general 56.6（Plain 54.7、β=3 の keep loss 58.1）で、時間感度の全列で keep loss より低い (p.7)。
- L2-SP と低学習率は LoRA 重みを Plain 学習より 3-6 倍小さくしか動かさず、keep loss は同程度動かす（Frobenius ノルム 2.02 対 2.14）が別の方向（Plain との cosine 0.17、Plain のシード間は 0.29）。この中で general を保つのは keep loss だけ (p.7)。
- 検証用分割を置かず、β・w_p・WiSE-FT の α は test で設定した（Sec. A.1 参照）。懸念への 2 つのチェック: (1) 事前固定のルールを学習から保持した 450 クリップに適用しても Ours の β と w_p が選ばれる（スコアがほぼ分離しないためタイブレークで）、(2) 試したすべての β≥3・w_p で general はベース比 0.7 以内で、RTime Hard と未見 CiA ではベースを上回る (p.7, Table 4)。

**Table 4: 保持 450 クリップでの β・w_p 選択**（Qwen、pair-margin loss、中間層 LoRA、3 シード平均。Held-out は各ソースの R@1、Score は RTime と SSv2 の平均。Test 列は Table 2 と同じ。ルールは Ours を選ぶ（網掛け））(p.13, Table 4)

| 手法 | Held-out MSR-VTT | Held-out RTime | Held-out SSv2 | Score | Test General | Hard | Binary | Cha.* | EPIC* | SSv2-T |
|---|---|---|---|---|---|---|---|---|---|---|
| No tuning | 74.0 | 61.3 | 74.7 | 68.0 | 58.4 | 55.5 | 62.8 | 61.7 | 62.7 | 22.4 |
| Ours (β=10, w_p=3) | 74.9 | 71.6 | 81.3 | 76.4 | 58.4 | 63.2 | 72.0 | 72.4 | 75.3 | 51.9 |
| β=10, w_p=5 | 74.4 | 72.4 | 80.0 | 76.2 | 58.5 | 64.1 | 73.0 | 73.3 | 76.4 | 49.2 |
| β=3, w_p=3 | 75.3 | 72.1 | 81.3 | 76.7 | 57.8 | 63.1 | 72.9 | 74.4 | 78.2 | 58.2 |
| β=3, w_p=5 | 76.0 | 71.1 | 81.1 | 76.1 | 57.8 | 63.3 | 72.9 | 74.8 | 78.9 | 53.8 |

選択ルール (p.11, p.12): pair-margin β=3 の学習開始前に固定。保持 450 クリップ（MSR-VTT・RTime（両方向）・SSv2 各 150、最終埋め込みで保持クリップ全体に対する R@1）で、保持 MSR-VTT R@1 がベース比 1.0 以内の下がりまでを適格とし、適格の中で RTime と SSv2 R@1 の平均が最高のものを選ぶ。上位 2 つの差が 0.5 未満なら β が大きい方（強い keep loss）を選ぶ。ただし「ルール作成時に β=10 の保持数値と、β=3 が先行していた以前の diff loss 比較を既に知っていた」ため盲検ではないと論文自身が断っている。β∈{3,10} と w_p∈{3,5} の 4 設定すべてが適格で、スコアの幅は 0.6 のみ。β=3, w_p=3 が 76.7、Ours が 76.4 でタイブレークにより Ours。test では 4 設定すべてが general をベース比 0.7 以内に保ち、RTime Hard と CiA Chiral でベースを上回るが、CiA Static はベースを下回る（CiA-Charades 21.6-24.7 対 29.8、CiA-EPIC 28.1-32.1 対 33.3、表には無い）(p.12)。

**keep loss の周辺 ablation** (p.7, p.12):
- General データ無し: MSR-VTT を除くと general は 57.4（ベース 58.4）に下がるだけで、Plain (LoRA) は 49.7 まで落ちる。Ours w/o pair loss は 57.1 で、これは keep loss の効果。pair loss は同じ general のまま時間感度を足す（Hard +4.4、CiA +4.8 / +5.5）(p.7)。
- 長く学習: 3 エポック（1 シード、Qwen は Ours、InternVL は Ours (diff loss)）では両モデルで RTime Hard・Binary・CiA-Charades・SSv2-T がさらに上がり、CiA-EPIC は InternVL のみ上がる。RTime Origin はわずかに下がる。general R@1 は同シードの 1 エポックから 0.7 以内（Qwen 57.9 対 58.6、InternVL 47.1 対 46.8）(p.12)。
- 試行錯誤: β=10 は同じベンチマークでの初期の小規模ランから。w_p は Qwen で {3, 5} を試し 3 を採用（Table 3 は両方報告）、InternVL は 5。L2-SP は強度 30 と 300 を試し 300 を報告（1 シードの general が Ours に近かった方。56.9 対 56.5）。WiSE-FT は Table 2 で α=0.5（両曲線で RTime Hard 最高の点）。α=0.75 は他の時間感度の列で高いが general が低い（Table 14）。Qwen の層帯 L12-23 は配置スイープ前に固定。InternVL の L8-19 は L20-31 との半エポック比較（2 シード）から (p.12)。

**Pair loss の分析** (p.7, p.8)
- 5 倍のハード負例マージン重み（λ×5）は同程度の general で改善が小さい。
- 言語方向は同じペアのものでなければならない。別ペアの言語方向を与えると改善が消える（Sec. B.2）。
- 正規化なしの pair-margin loss は diff loss より video direction ‖d_v‖ を長くする（w_p=5 で 0.48、ベース 0.29）。RTime Hard は alignment より長さに従う。w_p=5 で diff loss は alignment が高いが Hard が低い（62.1 対 64.1）(Table 10)。
- 事前に固定した基準では、同じ重みの pair-margin loss は未見 CiA で diff loss に並ぶ（両モデル、Sec. B.3）。

**Table 10: RTime test ペアでの動画方向と alignment**（Qwen、3 シード平均。‖d_v‖ は動画方向の長さ（言語方向の長さはベースで 0.67、Ours で 0.73）、cos(d_v, d_t) は alignment、Pair acc. は順・逆クリップの組が両方向とも区別できる割合（順方向クエリが順方向クリップを、逆方向クエリが逆方向クリップを好む）。埋め込みは L2 正規化し、順方向・逆方向の項目でモダリティ別に中心化して再正規化した。中心化無しではベースの alignment は同じ 0.089、動画方向の長さは 0.29 でなく 0.27）(p.20, Table 10)

| 手法 | ‖d_v‖ | cos(d_v, d_t) | Pair acc. | Hard |
|---|---|---|---|---|
| No tuning | 0.29 | 0.09 | 0.32 | 55.5 |
| Ours w/o pair loss | 0.34 | 0.13 | 0.38 | 58.6 |
| w/o pair loss, λ×5 | 0.40 | 0.18 | 0.43 | 60.0 |
| Ours (diff loss), w_p=1 | 0.37 | 0.18 | 0.44 | 60.7 |
| Diff loss, w_p=5 | 0.44 | 0.27 | 0.51 | 62.1 |
| Ours (pair margin), w_p=3 | 0.45 | 0.21 | 0.50 | 63.2 |
| Pair margin, w_p=5 | 0.48 | 0.22 | 0.52 | 64.1 |

Table 10 の読み取り (p.20, Sec. E.5):
- pair loss は動画方向を長くし、言語方向へ少し向ける。RTime Hard は alignment より長さに従う。pair-margin loss は alignment を暗黙にしか揃えないのに、既定重みで diff loss より長い動画方向と高い alignment を得る（0.21 対 0.18）。同じ w_p=5 では diff loss の方が揃う（0.27 対 0.22）が伸びが小さく Hard の利得も小さい（62.1 対 64.1）。pair accuracy は Ours で 0.32 から 0.50 に上がる。
- λ×5 は長さと Hard の関係の例外で、動画方向は長い（0.40）が Hard は低い（60.0）。diff loss は alignment を直接最適化するので、diff loss では高い alignment は学習目標に test データ上で達したことを示すだけ。Ours (diff loss) の言語方向はベースの言語方向との cosine 0.97 を保つ。InternVL の Ours (diff loss) は Qwen と同様（言語ノルム 0.697 から 0.728、動画ノルム 0.143 から 0.252、alignment 0.067 から 0.160、Ours w/o pair loss は 0.115）(p.20)。
- Fig. 11 の agreement（CiA のクラス平均の動画差とテキスト差の cosine）は alignment と別の量。ベンチマーク内で、クラス平均の動画差がテキスト差とよく一致するペアほど Chiral AP が高く（Spearman 約 0.5-0.7、ベースの CiA-Charades で 0.47）、agreement がより上がったペアほど利得が大きい（約 0.5）。対象ペア数は CiA-Charades 28、CiA-EPIC 66 (Fig. 11)。Ours w/o pair loss、λ×5、w_p=5 の pair-margin loss でも両相関は正。agreement と Chiral AP の関係の一部はスコア計算に内在する（動画差とテキスト差の内積が平均スコア差であるため）(p.20)。

**配置（Placement）** (p.8, p.20)
- 後半の層のみ（フレーム結合後で時間情報が薄れる層）に載せると利得が小さい。diff loss で、late-only LoRA（Qwen L24-L35、InternVL L20-L31）の RTime Hard は Qwen で 58.8（中間層 60.7）、InternVL で 46.8（中間層 52.2）(p.8)。
- pair-margin loss では中間層が general R@1 と未見 CiA でも late-only を上回り、層数 1/3 で全層に並ぶ (p.8)。E.3 の数値: 中間層は late-only に対し general +0.6 [0.2, 1.0]、CiA-Charades +1.3 [0.8, 1.8]、CiA-EPIC +2.4 [1.1, 3.5]、RTime Hard は 63.2 対 62.1。全層 LoRA は中間層とほぼ同じ（Hard 63.8 対 63.2）。diff loss では、中間層を含む他の 12 層範囲も中間層と同程度 (p.20)。
- Ours で cross-frame attention を L12 から遮断すると CiA-Charades・CiA-EPIC の利得の 44% と 32% しか残らず、L24 から遮断すれば残る (p.8)。E.4: L12 遮断で利得は +10.7（CiA-Charades）・+12.6（CiA-EPIC）から +4.8 と +4.0 に、L24 遮断では +10.8 と +12.7 (p.19)。アダプタは遮断無しの入力で学習されたので、遮断時の低下の一部は入力変化に由来し得る (p.20)。
- Ours (all weights) の同じ遮断テスト: L12 遮断で CiA-Charades・CiA-EPIC の利得の 86% と 75%（+10.6 のうち +9.1、+12.5 のうち +9.4。Ours (diff loss, all weights) は 83% と 76%）が残り、L24 遮断では全て残る。全層を学習すると L12 以降の cross-frame attention への依存が小さくなり、フレームがより早く結合され得る。「中間層」の主張は LoRA を L12-23 に置いた Ours についてのもの (p.20)。
- InternVL（Ours、LoRA L8-19、3 シード）では L8 遮断で利得の 55% と 50% が残り（+10.6 のうち +5.8、+9.7 のうち +4.9）、L20 遮断では全て残る（101% と 98%）(p.20)。

**逆再生テスト（Why it works）** (p.8, p.19)
- テストクリップを逆再生にしてテキストクエリとラベルは据え置き、再評価する。順序を使うモデルはスコアが下がり、使わないモデルは同じ。ベース比の利得を Δ_orig=a+b、Δ_rev=a−b（a は順序に依らず、b は逆再生で符号が反転）と書き、order share b/Δ_orig=(Δ_orig−Δ_rev)/(2Δ_orig) は逆再生で利得が不変なら 0、等しい損失に反転なら 1。
- Ours の order share は CiA-Charades 77%、CiA-EPIC 78%（InternVL は約 80%）、SSv2-T は 29%（利得がテンプレート損失由来）(p.8, p.19)。pair loss 有無の変種は 76-85% で同様に順序に依存し、pair loss は別種の利得ではなく大きさを足す (p.8)。
- E.2 の追加数値（原本/逆再生、3 シード）: Ours w/o pair loss は CiA-Charades 67.3/42.7、CiA-EPIC 69.4/48.4。w_p=5 の diff loss は 73.4/39.5 と 76.7/45.8。λ×5 は 71.2/40.8 と 73.4/47.0（order share 76-85%）。Qwen で SSv2-T はベース 22.4 から Ours 51.9（原本）、逆再生ではベース 14.4 から 26.8（order share 29%）。InternVL で CiA-Charades は 54.8→65.3（原本）、50.1→43.2（逆再生）、CiA-EPIC は 59.1→68.8 と 53.3→47.6（order share 83% と 79%、SSv2-T は 28%）。diff loss 版は 84%、78%、27% (p.19)。
- フレームをシャッフルすると Ours は CiA でベースに落ちる (p.8)。E.1: CiA-Charades / CiA-EPIC Chiral は Ours 52.0/57.3 対ベース 52.5/56.7 で、利得は −0.5 と +0.6（無傷クリップでは +10.7 と +12.6）。Ours (diff loss) も同様（52.1/56.7、利得 −0.5 と −0.1、無傷では +8.2 と +10.1）(p.19)。Ours (diff loss) に前半または後半のみ（各フレームを 2 回繰り返し）を入れると、前半で CiA-Charades +5.4 と CiA-EPIC +6.8、後半で +1.2 と +4.8。両方が一部を保ち前半の方が多いため、利得は行為の終状態だけでなくフレーム順に依存 (p.19)。

**general がどこで失われるか** (p.8, p.18)
- 28 変種（keep 重み β、pair loss、学習率、L2-SP、全重み、WiSE-FT、82 モデル）の 5 つの general ベンチマークで、クリップ埋め込みがベース埋め込みにどれだけ近いか（平均 cosine）と近傍 10 件がどれだけ残るかを測る。general R@1 は近さ（r=0.92）に、近傍の重なり（r=0.81）や重み変化より強く従い、重なりまたは重み変化を与えた条件でも、近さだけが正の偏相関を保つ。近さと重なり自体の相関が r=0.93 なので、分離ではなく H1 と整合する傾向 (p.8)。
- 偏相関（28 変種平均）: 重なりを与えた近さ 0.79、近さを与えた重なり −0.32 (p.17, Sec. D.2)。
- 学習から保持した 17 変種 49 モデルでも近さと general R@1 の r=0.92 [0.81, 0.98]。テストクリップで測ることによるアーティファクトではない (p.17)。
- WiSE-FT は出力への損失が無いが同じ関係に従い、残差は 0.0 から +1.6 R@1（近さが予測する値か少し上）(p.17)。
- Ours のクリップはベース埋め込みに近く（平均 cosine 0.984、Plain (LoRA) は 0.811）、近傍 10 件の 0.89 を保つ (p.8)。この近さで、pair loss は主に順方向クリップとその逆再生コピーの動画埋め込みの差を広げる。近さは pair loss の有無で変わらず、動画方向（Fig. 2b）は ベースの 0.29 から pair loss 無しで 0.34、有りで 0.45 に伸びる (p.8, Table 10)。
- keep loss のある変種内では近さと近傍の重なりはほぼ区別できない（general R@1 との r は 0.95 と 0.94）(p.17)。学習率 1/5（diff loss、β=0）は重なりが Plain (LoRA) と約同じ（0.65 対 0.64）だがベース埋め込みにより近く（0.85 対 0.81）、general を多く保つ（56.1 対 54.7）(p.17, p.18)。
- 順方向と逆方向のクリップは近いまま（cosine はベース 0.95、Ours (diff loss) 0.92、keep loss 無しの Plain (LoRA) 0.85）で、動画方向は局所的な動きとして伸びる (p.18)。keep loss 付きの近傍の重なりは MSR-VTT 外でも成立し、他の general ベンチマークと InternVL で Plain (LoRA) 0.58-0.71、Ours (diff loss) 0.86-0.92（1 シード）。ただし LSMDC のように keep loss 無しで個別に上がるベンチマークはある (p.18)。
- Neighbor keep loss（バッチ内クリップの元の近傍関係のみを保つ。diff loss、w_p=1）: 動画 keep loss 無しだと general 55.0、近傍重なり 0.63、近さ 0.79。neighbor keep loss がこれを 58.2、0.92、0.97 に戻す。近傍だけの制約でも general は保てるが、近傍と近さを実験では分離できない（近傍と共に近さも戻るため）。neighbor keep の重みを 1/10 にすると 57.9、0.84、0.91（1 シード）。比較として β=3 は近さが良く（0.96）近傍が少なく（0.82）、general 57.7 (p.18)。
- 限界: Plain (LoRA) と Plain (all weights) は近傍の重なりがほぼ同じ（5 ベンチマークで 0.64 と 0.61、MSR-VTT で 0.65 と 0.62）だが general R@1（54.7 と 50.1）も近さ（0.81 と 0.67）も違う。近傍だけでは説明できない (p.18)。
- 分離した部分空間ではない（E.6）: MSR-VTT テスト埋め込みのベース上位 64 主成分における RTime テストペアの動画方向の占有率は、測定した全ランで 0.105-0.141（ベース 0.132）。general は時間と内容を分けるのではなく出力埋め込みをベース近くに保つことで保たれると解釈 (p.20, p.21)。

**Table 9: 重み変化・近さ・general**（3 シード平均。β 行と学習率行は diff loss、Ours w/o keep loss の 2 行のみ pair-margin loss）(p.18, Table 9)

| 手法 | ‖ΔW‖_F | Closeness | General |
|---|---|---|---|
| Plain (LoRA) | 2.14 | 0.811 | 54.7 |
| Ours | 2.02 | 0.984 | 58.4 |
| Ours (diff loss) | 2.09 | 0.986 | 58.3 |
| Ours w/o pair loss | 2.10 | 0.987 | 58.4 |
| β=0 | 2.17 | 0.813 | 53.8 |
| β=30 | 2.06 | 0.995 | 58.6 |
| Plain + L2-SP | 0.37 | 0.902 | 56.6 |
| 学習率 ×1/5 | 0.75 | 0.850 | 56.1 |
| WiSE-FT, LoRA (α=0.5) | 1.07 | 0.940 | 58.9 |
| Ours w/o keep loss (β=0) | 2.12 | 0.809 | 54.7 |
| Ours w/o keep loss (β=0) + WiSE-FT (α=0.5) | 1.06 | 0.937 | 58.9 |
| Plain (all weights) | 16.5 | 0.673 | 50.1 |
| Ours (all weights) | 15.8 | 0.941 | 57.5 |
| Ours (diff loss, all weights) | 15.5 | 0.949 | 57.9 |
| WiSE-FT, all w. (α=0.5) | 8.3 | 0.817 | 56.7 |

（原本ではセル内で 2 値が併記された行を「Ours w/o keep loss (β=0)」と「+ WiSE-FT (α=0.5)」の 2 行に分けて転記した。）

重み変化の分析 (p.18, Sec. D.3):
- 82 モデルで general R@1 は近さと r=0.92、‖ΔW‖_F と r=−0.47。偏相関は近さ（重み変化を与えた条件）0.91 [0.79, 0.95]、重み変化（近さを与えた条件）−0.22 [−0.50, 0.15]（28 変種のリサンプリングによる区間）。変種平均の同時回帰で近さが general R@1 を説明する（標準化係数 +0.89、log‖ΔW‖_F は −0.08）。6 つの全重み変種だけでは α が近さと重み変化を同時に動かすので両者を分離できない。
- 方向の比較: 2 つの更新 ΔW の cosine（48 の適応行列にわたるフロベニウス内積）と列空間の重なり（上位 8 主角の cos² 平均）。同シードは LoRA の A の初期化を共有するので、シードをまたいで比較。Plain (LoRA) の 2 シード間は cosine 0.29。Ours・Ours (diff loss)・Ours w/o pair loss は Plain 学習の更新との cosine が 0.17・0.18・0.18 で、それぞれの自シード間（0.30-0.33）より小さい。keep loss 無しの diff loss（β=0）は 0.28（Plain 自身の水準）。Ours と Plain 学習の列空間は重なる（0.44、Plain のシード間 0.56、ランダム部分空間 0.02-0.08）。keep loss は同程度の大きさの更新を別方向へ向ける。L2-SP は自身の方向を見つけシード間で再現する（0.90）。
- Weight anchors (Sec. D.4, p.19): diff loss・keep loss 無し（β=0）で LoRA とヘッドの学習率を 1/5 にすると general 56.1・Hard 57.6（フル学習率は 53.8/58.1、β=3 の keep loss は 57.7/60.7）。pair loss 無しで L2-SP（LoRA 行列とヘッドへの decoupled weight decay として実装）は general 56.6・Hard 56.4（Plain (LoRA) 54.7/57.8、β=3 の keep loss 58.1/59.2）。強度 30 と 300 を 1 シードで試し、general R@1 が Ours に最も近い 300 を残り 2 シードに使った（事前固定）。強度 30 は general 56.5・Hard 58.1。どちらの対照も、general R@1 でも時間感度のどの列でも keep loss に届かない。

**keep 重み β のフロンティア（D.1）** (p.17): diff loss で β を 0 から 30 に上げると general R@1 は 53.8 から 58.6 に動き、RTime Hard は β=3 と 10（60.7）で最高。2 つの pair-margin 点（Ours と w_p=5）は general R@1 が同水準の 3 つのスイープすべての上にある。RTime Hard では全スイープ点より上（63.2 と 64.1）。CiA-EPIC Chiral は一部のスイープ点がより高いが、general R@1 がより低い領域（53.8 から 57.7）に限られる (p.17)。

**Pair loss の追加対照（Sec. B.2-B.5, C）** (p.13, p.14, p.16)
- Diff loss と強いハード負例: 一致した general R@1（57.8 と 57.9）で、w_p=5 の diff loss は λ×5 を上回る: Hard +2.1 [0.3, 3.8]、Binary +3.1 [1.3, 4.9]、CiA-Charades +2.2 [1.3, 3.0]、CiA-EPIC +3.3 [1.5, 5.1]。λ×10 は general を 57.2 に下げ、Hard・Binary・CiA-EPIC で w_p=5 の diff loss を下回り、CiA-Charades では w_p=5 の diff loss にほぼ届く（72.9 対 73.4）。w_p=1 では証拠が弱く、Ours (diff loss) は λ×5 と Hard・Binary で同等、CiA では下で、general は 0.5 高い (p.13, p.14)。
- Pair loss の標的: シャッフル標的対照（各クリップに別の RTime ペアの言語方向を与える。diff loss、w_p=1）は RTime Hard 58.5、CiA-Charades / CiA-EPIC Chiral 67.4/69.6 で Ours w/o pair loss の水準（58.6、67.3/69.4）。pair loss は自分のクリップのペアに作用しなければならない。逆クエリのみ別ペアのものにすると、w_p=5 の diff loss は λ×5 並みまで落ちる（3 シード、Table 7 の "shuffled rev. query" 行）(p.14)。
- diff loss の形: cosine の代わりに内積を使うと、重みを上げるほど general R@1 が落ちる（重み 1、5、20 で 58.5、56.5、32.4。重み 1 と 5 は 1 シード、20 は 3 シード）。cosine の正規化が必要 (p.14)。
- Chiral と Static のバランス: w_p=5 の diff loss は広い CiA ギャラリーで他の動作間の検索も失う（CiA-Charades Static 21.5 対 λ×5 の 25.3、CiA-EPIC Static 27.4 対 32.1）。反対動作側へバランスを寄せるもので、全列を上げるものではない。Ours (pair-margin、w_p=3) は Chiral と Static のバランスで Ours (diff loss) と w_p=5 の diff loss の間にあり、RTime Hard（63.2）はどちらより高い (p.14, p.15)。
- InternVL の同重み比較 (p.16): w_p=5 の pair-margin loss と diff loss（各 3 シード）で、事前固定基準（Sec. B.3）の下で pair-margin loss が diff loss に並ぶ。CiA-Charades / CiA-EPIC Chiral は 65.3/68.8 対 diff loss の 65.1/69.6（1.0 以内）、Static 25.6/18.6 対 23.8/17.2、All 17.8/13.5 対 16.4/13.0（下回らない）。pair-margin loss は general R@1（46.7 対 46.2）、RTime Hard（54.0 対 51.5）、SSv2-T（46.2 対 44.4）も上。Table 12 に全ギャラリー。
- 2 形態の比較基準（B.3、p.16）: 「同じ重みで pair-margin loss が diff loss に並ぶ」を、両方の未見 CiA Chiral 列が 1.0 以内で CiA Static と All が下回らない場合と事前に定義。w_p=5 で両モデルが満たし、RTime Hard と general R@1 も上。SSv2-T は Qwen で下、InternVL で上。既定重み（Ours 対 Ours (diff loss)）では同じ general R@1 で pair-margin loss が RTime Hard と未見 CiA Chiral、diff loss が CiA Static と SSv2-T を好む（Fig. 5）。diff loss を pair-margin loss に足しても general と RTime は保たれ、未見 CiA Chiral はわずかに上がるだけ（+0.7 [0.2, 1.1] と +1.1 [0.3, 2.1]）。Table 8 に Ours (diff loss) の行。Ours (diff loss) は Plain (LoRA) の WiSE-FT 曲線上 (Sec. I.3)。
- 逆再生のみを負例（B.4）: InfoNCE の負例に逆再生とシャッフルを含めるが、逆再生のみだと僅かに高い（Ours (diff loss) の RTime Hard 62.0 対 60.6、同シード。時間感度の全列で上。1 シード）。シャッフルは測れる追加効果が無い (p.16)。
- 損失の部品（B.5、p.16）: ハード負例は未見 CiA への転移に効く。SSv2-T の利得はテンプレート損失由来（54.0→25.7 でテンプレート損失を除くと）。CiA Static の低下は主に出力ヘッド由来。出力ヘッド: テキスト出力ヘッド g を恒等に固定すると（3 シード）general は 58.6 のまま、Ours (diff loss) 比で Hard −2.1、Binary −2.6、CiA Chiral −2.4 と −2.8（CiA-Charades、CiA-EPIC）、SSv2-T −4.6 で、CiA-Charades と CiA-EPIC の Static は +2.9 と +3.7。学習されたテキストヘッドは Ours (diff loss) の時間感度の利得の一部と Static の低下の一部を担う。ベース比で、ヘッド無しの LoRA は CiA Chiral を上げ（66.6、69.1）Static は +0.2 と +3.0、LoRA 無しのヘッドは Chiral の利得が小さく（66.2、67.6）Static を 6.3 と 5.2 下げる（CiA-Charades、CiA-EPIC）。
- SSv2・RTime 除去（B.1、p.13）: SSv2 を除くと SSv2-T は 25.9 に下がるが RTime Hard や未見 CiA は下がらない。RTime を除くと RTime Hard は 58.7（この実行は pair-margin loss が RTime を要するので SSv2 のペアに diff loss を使う）。
- 生成した逆クエリ（Sec. C、p.16）: SSv2・MSR-VTT のクリップに、Qwen3-VL-8B-Instruct で学習キャプションのみから（テキストのみ、greedy）逆再生キャプションを生成し、pair loss に言語の役割を与えるかを調べた。プロンプトは各動作の向きを反転・イベント順を入れ替え・人物物体場面は維持・逆再生に言及しない・反転で記述が変わらないなら "NONE"、手書き 7 例（RTime 由来なし）。SSv2 でテンプレートに反対があるクリップの逆クエリは LLM を使わず反対テンプレートにクリップ自身の物体を埋めたもの。キャプションと同じ出力は NONE 扱い。SSv2 キャプションの約 87%、MSR-VTT の約半分が逆クエリを得る。例: "uncovering pencil" → "covering pencil"、"a video of two women hugging" → "two women releasing their hug"。注釈付き逆キャプションのある RTime 学習キャプション 100 件で、生成クエリは回答のある 99 件のうち 98 件で注釈対応物を 100 件中 R@1 で引く（1 件は NONE）。
  - Ours (diff loss, w_p=1) では生成クエリは diff loss にのみ入る。生成クエリ無しの Ours (diff loss) 比で general は 58.3 のまま、RTime Hard・Binary は変わらず、CiA-Charades +1.5 [1.1, 1.9]、CiA-EPIC +2.7 [1.9, 3.6]。生成逆クエリを別クリップのものにすると CiA-Charades・CiA-EPIC の利得は +0.6 と +1.1（3 シード）。
  - w_p=5 で diff loss と pair-margin loss を比較（各 3 シード）: diff loss は生成クエリで CiA Chiral +2.0/+5.3（CiA-Charades / CiA-EPIC）、general −1.8、RTime Hard −1.5、CiA Static −2.3/−2.8。pair-margin loss（生成ペアにも適用）は +1.4/+2.3、−0.8、−0.3、−1.4/−1.4。diff loss は CiA-EPIC Chiral で pair-margin loss より +3.1 多く得るが CiA-Charades では +0.6 と少なく、事前基準（両ベンチマークで 1.0 以上多い）は CiA-EPIC のみ満たす。

**WiSE-FT との比較（Sec. I.3）と Table 14** (p.23, p.24)

WiSE-FT は Plain 学習後の重み θ とベース θ_0 を θ_0+α(θ−θ_0) と補間する。LoRA は LoRA 更新とヘッド更新を α 倍し、これは厳密。全重みは学習した全重みを補間する。各点 3 シード。同一または一致した general R@1 での比較は、それを挟む 2 つの評価 α の間でスコアを線形補間し、補間重みは 3 シード平均から決めてブートストラップ内では固定する。

**Table 14: Qwen の WiSE-FT**（3 シード平均。θ_0+α(θ−θ_0)、ベースと Plain の間）(p.24, Table 14)

| 手法 | General | Hard | Binary | Cha.* | EPIC* | SSv2-T |
|---|---|---|---|---|---|---|
| No tuning | 58.4 | 55.5 | 62.8 | 61.7 | 62.7 | 22.4 |
| **WiSE-FT of Plain (LoRA)** | | | | | | |
| α=0.25 | 59.1 | 59.2 | 66.2 | 65.9 | 66.4 | 38.5 |
| α=0.5 | 58.9 | 61.0 | 68.5 | 68.6 | 70.2 | 53.4 |
| α=0.75 | 57.5 | 60.5 | 69.2 | 70.4 | 73.4 | 60.2 |
| Plain, α=1 | 54.7 | 57.8 | 68.7 | 71.4 | 75.6 | 63.2 |
| Ours | 58.4 | 63.2 | 72.0 | 72.4 | 75.3 | 51.9 |
| Ours (diff loss) | 58.3 | 60.7 | 69.3 | 70.0 | 72.8 | 54.0 |
| **WiSE-FT of Plain (all weights)** | | | | | | |
| α=0.25 | 58.7 | 62.1 | 69.5 | 67.9 | 73.0 | 46.7 |
| α=0.5 | 56.7 | 63.4 | 71.3 | 70.5 | 76.1 | 63.4 |
| α=0.75 | 53.1 | 61.7 | 71.2 | 70.8 | 74.4 | 65.7 |
| Plain, α=1 | 50.1 | 59.7 | 70.7 | 70.3 | 72.6 | 64.8 |
| Ours (all w.) | 57.5 | 64.2 | 73.5 | 72.3 | 75.2 | 64.4 |
| Ours (diff loss, all w.) | 57.9 | 63.3 | 72.1 | 71.2 | 73.9 | 65.7 |

読み取り (p.23, p.24):
- LoRA: Plain の WiSE-FT 曲線は Ours (diff loss) を通り、Ours の下に留まる。
- 全重み: Plain の WiSE-FT 曲線は Ours (all weights) の下。RTime Hard 最高の α=0.5 で general は 0.8 [0.3, 1.5] 低く、Binary は 2.2 [0.5, 4.0]、CiA-Charades は 1.8 [0.8, 2.9] 低い。同じ general R@1 では Ours (all weights) が Binary +3.0 [1.4, 4.6]、CiA-Charades +2.9 [1.9, 3.9]、SSv2-T +7.8 [1.4, 14.1] 高く、Hard と CiA-EPIC では有意差無し。Plain の WiSE-FT 曲線は一致した general R@1 で Ours (diff loss, all weights) の下（CiA-EPIC を除く全列）。
- pair-margin loss を keep loss 無し（β=0、general 54.7）で学習して WiSE-FT（α=0.25, 0.5, 0.75、3 シード）すると、Ours の general R@1 で Ours と約同じ点。Ours の差は RTime Hard +0.4 [−1.0, 1.7]、Binary +0.7 [−0.5, 1.9]、CiA-Charades +0.3 [−0.3, 0.8]、CiA-EPIC +0.9 [0.0, 1.8]、SSv2-T −3.3 [−9.3, 2.8]。どちらも出力埋め込みをベース近くに保つ（近さは Ours 0.984、α=0.5 と 0.75 で 0.94 と 0.88）、general R@1 は両者で近さに従う。keep loss は、keep 無しモデルの事後補間が到達する点に、α を選ばず 1 回の学習で到達する。Ours が Plain の WiSE-FT を上回る分は pair loss に由来する (p.23, p.24)。

**TARA の再構築と比較の詳細（Sec. A.4, I.1, I.2）** (p.12, p.13, p.23)
- TARA の 20K 学習用 3 つ組は非公開なので、論文の配合（20,000 テキスト 3 つ組: core 8,000、negation 1,000、time 1,000、multimodal 10,000）でライセンスフリーのソースから再構築。core は SimCSE NLI セット（TARA と同じ）、negation は否定を足した NLI 3 つ組を LLM でなくルールで選択、time は Ego4D narration の代わりに RTime 学習キャプション、multimodal は WebVidCoVR の動画をキャプションに置換。公開トレーナーをコピー: 温度 0.05 の contrastive loss、256 3 つ組グループ、最適化バッチ 768、AdamW、学習率 2×10⁻⁵、10% ウォームアップと線形減衰、2 エポック（52 ステップ）、言語モデルの全重み。テキスト形式は本プロトコルのもの（TARA が Qwen3-VL-Embedding で使ったプロンプトは非公開）(p.12, p.13)。
- time 3 つ組は RTime 学習キャプション由来なので、再構築は RTime でドメイン内テキストを見る。これは Ours でなく TARA レシピに有利に働く。この影響を測るため time 3 つ組 1,000 を追加 core 3 つ組に置き換えた TARA を 1 回学習（1 シード、ablation でありベースラインではない）。同シードの完全レシピ比で general R@1 は上（47.3 対 44.5）、RTime Origin も上（83.0 対 80.3）、RTime Hard 53.8 対 56.5、Binary 66.3 対 74.7、CiA-Charades 61.8 対 68.1、CiA-EPIC 67.6 対 74.9、SSv2-T 28.2 対 30.5 は低い。各値は完全レシピの 3 シード範囲の外。time 3 つ組が無いと CiA-Charades はベース水準（61.8 対 61.7）、RTime Hard はベース未満（53.8 対 55.5）、general R@1 はベースをはるかに下回る（47.3 対 58.4）。したがって time 3 つ組が RTime と CiA での TARA レシピの利得の大半を担い、general での損失は担わない (p.13)。
- TARA の低学習率は同じトレードオフを辿る（5×10⁻⁶: general 51.1・RTime Hard 60.4、2×10⁻⁶: 53.7・57.4、各 3 シード）。keep 付き TARA は text 側または text と video の両側に β=10 の keep loss を足し、video 項は学習セットの 64 クリップ/ステップを使う。TARA (LoRA) は TARA 論文が rank・対象層・学習率を示さないので、rank 32、全 36 層の attention と MLP 射影、video 側と text 側の両方（87.3M パラメータ）、学習率 2×10⁻⁵（TARA に有利に選択）を使う。2×10⁻⁴ の最初の実行（1 シード）は general R@1 50.4・RTime Hard 58.8 (p.13)。
- アンサンブル（I.1、p.23）: TARA は公開モデルと Qwen3-VL-Embedding の埋め込みを連結し、これは重み 0.5 で 2 つの類似度を足すのと同じ順位付けになる。本論文もこの重みで固定。TARA⊕Qwen（公開 Tarsier2+TARA + ベース）は Ours（単体）と RTime Hard で近く（63.5 対 63.2）CiA-EPIC では高い（76.2 対 75.3）が、general は同程度で、CiA-Charades は低い（67.7 対 72.4）。TARA⊕Qwen はモデル 2 つと 2 倍長のベクトルを要する。TARA⊕Ours は TARA⊕Qwen の general（58.0 対 58.2）を保ち、全時間感度列で上（Hard 66.2、Binary 75.2、CiA-Charades 72.6、CiA-EPIC 80.5、SSv2-T 54.6、3 シード）。TARA⊕Ours (diff loss) も同じ general（58.2）で全時間感度列で TARA⊕Qwen の上（Hard 64.7、Binary 73.7、CiA-Charades 71.2、CiA-EPIC 79.5、SSv2-T 56.3）、SSv2-T 以外の全時間感度列で TARA⊕Ours の下。
- 公開モデルの評価（I.2、p.23）: 各公開モデルを自身のコード・プロンプト・プーリングで、本プロトコルの 16 フレーム・テスト部分集合・クエリ一覧・指標で評価するため、元論文とスコアは異なり得る。各埋め込みは L2 正規化。Tarsier2+TARA と Tarsier2 は TARA モデルクラスと一語要約プロンプト（"Summary above video in one word:" / "Summary above sentence in one word:"）で最終プロンプトトークンの最終層状態を使う。ゼロショット Tarsier2-7B は general R@1 12.3、RTime Hard 19.5、Binary 53.7、CiA-Charades 54.4、CiA-EPIC 63.4、SSv2-T 22.4 で、TARA 学習が general を 12.3 から 48.4 に上げる。ゼロショット Tarsier2-7B では CiA-Charades の 4 クリップと CiA-EPIC の 5 クリップがデコードできず（各ギャラリーの約 0.1% と 0.2%）、ゼロ埋め込みのままギャラリーに残る。CaRe-7B は CaReBench のエンコーダ、各フレームを複製して Qwen2-VL の時間パッチ 1 つが入力フレーム 1 つを覆うようにし最終トークン状態を使う（CaRe 論文は 32 フレーム）。GVE-7B はモデルカードに従い最終トークン状態（GVE 論文は 8 フレーム）。カードがクエリ形式を示さないので GVE 論文 Table 5 の検索指示を system ターンに置き各クエリを end-of-text トークンで終える（このトークン無しだとクエリ埋め込みが崩壊し MSR-VTT R@1 5.6）。LamRA-Ret は公式 LamRA ゼロショットコード（クリップは "Summarize above video in one word:"、クエリは "Find an everyday video match with caption." + 同じ要約プロンプト。公式のクエリプロンプトは MSR-VTT と MSVD のみなので全てに使う。LamRA の埋め込みトークンの前の状態を使う）、公式リーダは 2 fps だが本論文は 16 フレームを与える。公表値との比較: CaRe-7B は MSR-VTT と DiDeMo で 2.3 R@1 以内。GVE-7B は MSR-VTT が 1.9 低く DiDeMo が約 9 低い（34.0 対 43.3）。動画全体や 8 フレームでも DiDeMo の差は埋まらない (p.23)。
- TARA の MSR-VTT 値（p.23）: TARA が Qwen3-VL-Embedding-8B の MSR-VTT として報告する 79.8（その Table 11 の "Std"）は NegBench 版 MSR-VTT（1,000 クエリ）の R@5 で R@1 ではない。本プロトコルで同じベースは MSR-VTT 1k-A の R@5 が 79.3（R@1 56.1 を本論文は全体で報告）、TARA LoRA 設定の再実行は R@5 77.3（3 シード平均）で TARA 論文の 78.8 と一致するのでプロトコルは整合。TARA レシピの完全版再実行は R@5 をより下げる（64.5 対 70.2）が方向は同じ。TARA が Qwen で使ったデータとプロンプトは非公開。同じモデルで TARA が報告する CiA-SSv2 Chiral は fine-tune 前 72.0 で、本プロトコルのベース 72.2 に近い（Table 1）。

**層分析（Sec. 3, F）** (p.3, p.4, p.21)
- Plain 学習は近傍を壊す（Sec. 3, p.3）: MSR-VTT テストクリップごとに出力埋め込みの cosine で近傍 10 件を学習前後で取り、残る割合を neighbor overlap と呼ぶ。言語モデル全重みの学習は overlap 0.62 で general R@1 は 58.4 から 50.1 に低下。中間層（L12-L23）の LoRA は 0.65 と 54.7。クリップ埋め込みもベースから離れる（LoRA で平均 cosine 0.81）。これが H1 の動機。
- 言語と動画で向きが違う（Sec. 3, p.3, p.4）: RTime テストペアで、順方向クエリと逆方向クエリの埋め込みは離れ、順方向クリップと逆方向クリップは近い（Fig. 2b の図内ラベル（pdftotext で取得）: ベースで順方向クリップと逆再生クリップの cosine は 0.951、順方向クエリと逆方向クエリの cosine は 0.754。Fig. 1a の説明では RTime での平均 cosine 0.95）。順方向マイナス逆方向のクエリ埋め込みを言語方向 d_t、クリップ側を動画方向 d_v と呼ぶと、990 テストペアの平均ノルムは言語方向 0.669 に対し動画方向 0.290、両者はほぼ直交（平均 cosine 0.089）。これが H2 の動機。
- フレームは中間層で結合される（Sec. 3, p.4, Fig. 3）。3 つの測定: (a, b) 凍結モデルの各層に小さな検索ヘッドを学習する（ヘッドごとに別の学習セットなので値でなく曲線の形を比較）と、MSR-VTT は出力まで上がり続けるが SSv2-T と RTime Hard は L28 付近でピークを取り下がる。InternVL は似るがより平坦で SSv2-T のピークは早い（L15）。(c) テキスト無しの線形プローブは、ピークが動画埋め込み自体にあることを確かめる。外観の対照は L25 から出力まで 79 に留まり、反対動作は L25 でピーク、順逆の RTime クリップの区別は L15 でピーク。テスト時に cross-frame attention を遮断（L_k から遮断 = 層 k 以降で 1 フレームのトークンが他フレームのトークンへ attend しない）すると、Qwen で L12 から遮断すると CiA-SSv2 Chiral が 10.6、CiA-SSv2 Static が 8.7 下がり、L24 から遮断すると各スコアの変化は最大 0.5。InternVL も L8 と L20 で同様（Sec. F）。結論として、フレームは L24 より前で結合され（外観にも時間にも）、時間情報は中間層内かその直後（Qwen の L15-L28）でピークを取り出力に向けて薄れ、外観は薄れない。
- Per-layer retrieval heads（Sec. F, p.21）: Qwen で層ごとのヘッドは L17 付近から上がり、SSv2-T は L28 で 56.5（出力で 44.6）、RTime Hard は L29 で 42.6。InternVL は層が少なく SSv2-T は L15 で 43.3 とより早くピーク。MSR-VTT ヘッドも同じ層から上がるので L17 付近からの上昇は時間に固有ではない。各ヘッドは rank 256 の残差写像 x ↦ norm(x + xUV)（開始時 V=0）で、凍結モデルの 1 層の最終トークン状態から凍結モデルの最終テキスト埋め込み空間への写像、InfoNCE で学習。RTime ヘッドは RTime 学習クリップ（順逆クリップと順逆キャプション、反対方向クリップとフレームシャッフルクリップを追加負例、1,500 ステップ、3 シード）。SSv2-T ヘッドは SSv2 学習クリップ（テンプレートあたり 50）をラベルキャプションと 174 のテンプレート名に対して（3 シード）。MSR-VTT ヘッドは 9,000 本の学習動画に対しキャプション 1 つ（1 実行）。SSv2-T と MSR-VTT ヘッドのステップ数は学習クリップの 15% 保持で選ぶ。
- 線形プローブ（Sec. F, p.21）: 外観の対照は L25 で 79.3・出力で 79.0。反対動作（CiA-SSv2）は L25 で 84.8 でピーク、出力で 77.6。出力でヘッドは SSv2-T 44.6、RTime Hard 38.6、MSR-VTT 56.1（L35）。プローブは線形で、凍結モデルの中心化・L2 正規化した最終トークン状態を層ごとに学習、全バッチ Adam（300 ステップ）、weight decay は {10⁻⁵, 10⁻⁴, 10⁻³} から 15% 保持で選ぶ。反対動作は CiA-SSv2 クラスの 32 クラス [[wiki/concepts/softmax|softmax]]（3,000 の CiA-SSv2 学習クリップで学習、1,430 テストクリップで評価、クリップのクラスのスコアが反対クラスより高ければ正解、チャンス 50）。外観の対照は同じクリップで、両方向を合併したペアの 16 クラス（チャンス 6.25）。順対逆は順方向 RTime クリップと逆再生コピーの差に対するロジスティックプローブ（2,000 の RTime 学習クリップ、チャンス 50）。全層・全条件で同じ学習・テストクリップ。
- 遮断（Sec. F, p.21）: Qwen で L12 から遮断すると RTime Hard が 9.1、CiA-SSv2 Chiral が 10.6、CiA-SSv2 Static が 8.7 下がり、RTime Origin と MSR-VTT は各 3.9 下がる。L24 から遮断すると各スコアは最大 0.5 の変化。L12 遮断は出力での CiA-SSv2 プローブも 64.9 に下げ、L24 遮断は 77.1 に保つ。InternVL では L8 から遮断すると RTime Hard −2.9、CiA-SSv2 Chiral −3.5、SSv2-T −7.5、CiA-SSv2 Static −3.7、MSR-VTT −3.1、RTime Origin −2.4。L20 から遮断すると各スコアの変化は最大 1.1（RTime Hard −0.8）。
- 順対逆プローブは CiA-SSv2 プローブと違う挙動（Sec. F, p.21）: RTime のこのプローブは最初の層で既に 75.1、L15 で 82.2、出力で 65.6 に下がり、cross-frame attention を要しない（L12 から遮断しても出力で 66.0）。フレーム順は出力の前に薄れ得る（QA での報告 [43] と同様）。テキストの線形プローブは反対動作を最初の層で既に分離する（99.8、反対動作の語が異なるため）。

**Table 5 以外の補足**: 評価プロトコルの信頼区間は 3 シードのため「シード間のばらつきを大まかにしか捉えない」と明記 (p.5)。

### 制約・限界・失敗ケース

論文自身が認めるもの (p.8, p.9):
- トレードオフは弱まるが消えない。Plain (LoRA) と全重み学習は一部の時間感度列で高く、β はフロンティア上を動かすだけ。
- SSv2-T の利得は test のテンプレート名で学習したことに由来し、汎化を示さない。
- 未見 CiA での利得は反対動作（Chiral）に限られ、All はほとんど動かず、Static は下がり得る（主に同じ動詞で別物体のクラス。CiA-Charades と CiA-EPIC でベース比 −10.4 と −7.4、Sec. G）。
- 一部の分析は 1 シード。InternVL では中間層ピークがやや不明瞭。他論文と本プロトコルは異なる。
- 検証分割を置かず β・w_p・WiSE-FT の α を test で設定した（保持クリップでの選択チェックは盲検ではない）(p.7, p.12)。
- 近傍の重なりと近さの区別は実験では不可能（相関 0.93）で、H1 は「傾向」としての主張 (p.8, p.17)。
- ブロッキング実験のアダプタは遮断なし入力で学習されたため、遮断下での低下の一部は入力変化に由来し得る (p.20)。
- 中間層 LoRA の主張は LoRA を L12-23 に置いた Ours に限る。全層学習ではフレームがより早く結合され得る (p.20)。
- Vinoground は全モデルがチャンスを下回る (p.5, p.21)。
- TARA の再構築は time 3 つ組が RTime 由来で RTime に有利、かつ TARA 公式の Qwen 用プロンプト・データが非公開 (p.13, p.23)。
- 生成 AI の使用: コーディング・分析・執筆に Claude Code（[[wiki/entities/anthropic|Anthropic]]）を使用したと著者が記載 (p.9)。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| General R@1（6 平均） | 58.4（ベース）→ 58.4（Ours） | Qwen3-VL-Embedding-8B、3 シード | (p.6, Table 1) |
| General R@1（TARA レシピ） | 44.8 | Qwen、再実行、学習率 2×10⁻⁵ | (p.7, Table 2) |
| General R@1（Plain LoRA / 全重み） | 54.7 / 50.1 | Qwen | (p.6, Table 1) |
| RTime Hard | 55.5 → 63.2 | Qwen、Ours | (p.6, Table 1) |
| RTime Binary | 62.8 → 72.0 | Qwen、Ours | (p.6, Table 1) |
| CiA-Charades Chiral mAP | 61.7 → 72.4 | Qwen、未見 | (p.6, Table 1) |
| CiA-EPIC Chiral mAP | 62.7 → 75.3 | Qwen、未見 | (p.6, Table 1) |
| Ours（all weights）RTime Hard / general | 64.2 / 57.5 | Qwen | (p.6, Table 1) |
| InternVL Ours RTime Hard / general | 45.3 → 54.0 / 46.0 → 46.7 | InternVL2-8B-RA | (p.6, Table 1) |
| TARA + text keep loss の general | 57.8（44.8 から回復） | Qwen、TARA レシピ | (p.7, Table 2) |
| TARA ⊕ Ours の RTime Hard / CiA-EPIC | 66.2 / 80.5 | アンサンブル、Qwen 系 | (p.7, Table 2) |
| 学習可能パラメータ | 10.2M（全 LM 層の 0.15%） | Qwen、LoRA L12-23 | (p.5, p.11) |
| 学習時間 | 5.5 時間（Ours）/ 14.4 時間（all weights） | A100 80GB 1 枚 | (p.12) |
| 近さ（平均 cosine）と general の相関 | r=0.92 | 28 変種・82 モデル | (p.8) |
| 重み変化と general の相関 | r=−0.47 | 82 モデル | (p.18) |
| 動画方向の長さ | 0.29（ベース）→ 0.45（Ours） | RTime 990 テストペア | (p.20, Table 10) |
| Pair acc. | 0.32 → 0.50 | Ours | (p.20, Table 10) |
| Order share | 77%（Charades）/ 78%（EPIC）/ 29%（SSv2-T） | Qwen、Ours | (p.8) |
| MSR-VTT 抜き general R@1 | 57.4（Ours）/ 49.7（Plain LoRA） | Qwen | (p.7) |
| Vinoground group | 3.8 → 6.2 | Qwen、Ours（チャンス 16.7） | (p.21, Table 13) |
| L12 から cross-frame 遮断 | CiA 利得の 44% / 32% が残る | Qwen、Ours | (p.8, p.19) |

## 未収録数値と理由

- 本文中の引用番号（[24, 42]・[43, 45]・[8,14,33,43,52]・[46]・[20, 34]・[5,9,23]・[40]・[41] 等）: 参考文献への添字であり数値ではない。
- 参考文献 [1]-[54] の年号・巻号・arXiv ID・ページ数（p.9, p.10）: 研究内容ではない書誌情報。
- Fig. 1b・Fig. 3・Fig. 5・Fig. 6・Fig. 7・Fig. 8・Fig. 9・Fig. 10・Fig. 11 の図内の点・曲線の値と軸目盛り（p.1, p.4, p.5, p.7, p.8, p.17, p.18, p.19, p.20）: OCR 対象外の図。文章・表に数値で再掲されているものは本文中に収録済み。Fig. 3 の図ページは直読していない（主結果ではなく、数値は Sec. F の文章で再掲されているため）。
- Fig. 8 の各点（β スイープ、λ スイープ）の個別値: 図にのみ存在し、判読は行っていない（β=0 と 30 の端点は文章に収録）。
- Fig. 5 の SSv2-T 注記値（Ours (diff loss) +31.6、Ours +29.5、Plain (LoRA) +40.8、p.5）: 本文に未収録だったためここに記す（図外の外輪を超える値の注記。Ours +29.5 は Table 6 の +29.5 と一致）。
- Fig. 2a の neighbor overlap 模式図の位置: 図中で schematic と注記されている。

## What it changes in the wiki

- **Qwen3-VL-Embedding-8B の位置づけ**: 中華系（Alibaba Qwen）最新世代の MLLM 埋め込みモデルが、動画検索で「場面記述には強いが動作の向きには弱い」ことを定量化した（SSv2-T 22.4 に対し MSR-VTT 56.1、p.1）。Qwen 系埋め込みの弱点と、その修復手段（keep loss + pair loss + 中間層 LoRA）の一次資料になる。Curator の重点（Qwen3.8 系・VLM 学習）に近い。論文で扱うのは Qwen3-VL-Embedding-8B・Qwen3-VL-8B-Instruct（逆クエリ生成用、p.16）で、Qwen3.8・GLM-5.3・DeepSeek-V4.1 そのものは扱わない。
- **継続学習・忘却抑制の知見**: 「忘却は重みの移動量ではなく出力埋め込みのドリフトに従う」（p.8）は、LoRA・全重み [[wiki/concepts/fine-tuning|fine-tuning]]・SFT 後の能力保持の議論（keep loss = 出力アンカー、L2-SP や低学習率は不十分）に直接使える。LLM 側の SFT 後の能力維持・アライメント税の議論と対応づけられるが、論文は埋め込み検索のみで検証しており LLM の生成には未検証。
- **WiSE-FT との関係**: 重み補間と出力アンカーが同じ点に達することを示した（p.7, p.24）。モデルマージ・補間系ページへの補足材料。
- **ablation の設計様式**: 「事前固定した基準」「保持クリップ選択」「test での設定を認める」「3 シード階層ブートストラップ」を明示する報告様式は ablation の信頼度評価の参考。
- **中間層 LoRA**: 「情報が結合される層だけ」に LoRA を置くと全層に並び、パラメータ 0.15%・学習時間半分以下（p.6）。LoRA 配置の指針として concepts 化の候補。
- **更新候補**: 動画-テキスト埋め込み検索（時間感度）、LoRA 層配置、WiSE-FT（重み補間）、出力アンカー型の忘却抑制（keep loss）、TARA、RTime / CiA / Vinoground ベンチマーク。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/catalog/llm-benchmarks-catalog]]（RTime・CiA・SSv2-Template・Vinoground の追記候補）
- [[wiki/concepts/lora]] / [[wiki/concepts/lora-advanced-variants]] / [[wiki/concepts/vlm-lora-fine-tuning]]（中間層 LoRA）
- [[wiki/concepts/catastrophic-forgetting]]（keep loss・出力ドリフト）
- [[wiki/concepts/model-merging]]（WiSE-FT との比較）
- [[wiki/concepts/contrastive-learning]] / [[wiki/concepts/embedding]]（InfoNCE・埋め込みモデル）
- [[wiki/concepts/ablation-study-reporting]]（事前固定基準・保持クリップ選択の報告様式）
- [[wiki/entities/qwen3-vl]]（ベースモデル Qwen3-VL-Embedding-8B・逆クエリ生成の Qwen3-VL-8B-Instruct）

> Full text: [[raw/papers/Teaching_Time_Without_Losing_General_Retrieval_Adapting_Multimodal_Embeddings_for_Time_Sensitive_Video_Retrieval]]
