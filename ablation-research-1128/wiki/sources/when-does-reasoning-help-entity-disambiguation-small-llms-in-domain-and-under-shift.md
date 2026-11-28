---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/When_Does_Reasoning_Help_Entity_Disambiguation_Small_LLMs_In_Domain_and_Under_Shift.pdf
sidecar: raw/papers/When_Does_Reasoning_Help_Entity_Disambiguation_Small_LLMs_In_Domain_and_Under_Shift.md
tags: [paper, entity-disambiguation, distillation, rlvr, small-llm, domain-shift]
confidence: high
---

# When Does Reasoning Help Entity Disambiguation? Small LLMs In-Domain and Under Shift

## Citation

- **タイトル**: When Does Reasoning Help Entity Disambiguation? Small LLMs In-Domain and Under Shift
- **著者**: Samy Haffoudhi, Fabian M. Suchanek, Nils Holzenberger（Télécom Paris, Institut Polytechnique de Paris）
- **発表**: 2026-11 / arXiv プレプリント（venue 記載なし。ACL 系のフォーマット）(p.1)
- **arXiv**: 2611.30334
- **URL**: https://arxiv.org/abs/2611.30334
- コード: https://github.com/samyhaff/ed-study ／ モデル・データ: https://hf.co/collections/samyhaff/ed-study(p.1)
- OCR 方式と直読補正: GLM-OCR レイアウトモード（28 ページ）。(p.6, Table 2) と (p.18, Table 12a/b) は OCR の数式崩れが激しく、PDF 画像と pdftotext の突き合わせで全面再転記した。(p.5; p.9) の図（Figure 3, 4, 5）は画像で形状のみ確認し、軸ラベルの数値以外は読み取っていない。

## Summary

Entity Disambiguation（ED: 曖昧なメンションを知識ベースの実体に結びつける課題）で、0.6〜4B の小型 LLM を候補選択器として使う場合に「推論（reasoning）が計算コストに見合うのはいつか」を調べた研究である。粗→細（retrieve-and-rerank）パイプラインの選択段として、(1) pointwise reranking、(2) direct selection（listwise 多肢選択）、(3) 推論ベースの選択（TTS: CoT を n=10 回サンプルして多数決）を比較し、TTS の学習レシピとして off-policy 蒸留・on-policy 蒸留（OPD）・RLVR（GRPO）を比べる。評価は classical（ZELDA）、true zero-shot（ZESHEL）、few-shot（ZESHEL 各ドメイン 100 件）の 3 設定。

結論は「推論の利得はドメインシフトとともに増える」: classical では 4B で pointwise reranker が最良（81.0 対 TTS 系最高 80.5）(p.6, Table 2)、true zero-shot では off-policy 蒸留（gemma-4-E4B-it）が 83.69 で reranker の 77.64 を 6.05 点上回り、26B 教師 LELA（84.93）まで 1.24 点に迫る(p.7, Table 3)。few-shot（100 件）では RLVR（蒸留済みチェックポイントから）が各サイズ群で最良になる(p.8, Table 4)。さらに、reranker の上位 2 候補のログオッズ差（margin）が小さいほど reranker と推論の判断が分かれ、シフトが「どちらが正しいか」を決める、という 2 軸の説明を与える(p.7, Table 5)。

## Key claims

### 何が新しいか（核心）

- 既存の LELA（Haffoudhi et al., 2026b。大型モデルでの推論ベース選択による true zero-shot ED）が大型モデル前提だった点に対し、0.6〜4B の小型 LLM で pointwise／direct／推論の 3 パラダイムを同じ土俵（同一の上流 reranker 候補・k=10・n=10）で比較した体系的研究である(p.2; p.4〜5)。
- 推論を小型モデルに移す学習レシピ（off-policy 蒸留 / OPD / RLVR）を、classical・few-shot・true zero-shot の 3 設定で比較した。結論として「off-policy 蒸留は shift 下で最良、RLVR は few-shot 適応で最良」であり、一般に言われる「SFT は記憶し、RL は汎化する」という読みが ED の本スケールでは逆向きになる(p.9, Section 4.6)。
- 「reranker の不確実性（top-2 の margin）」と「ドメインシフト」を別々の要因として切り分けた。不確実性は両者が不一致になる位置を示し、シフトは不一致のときにどちらが正しいかを決める(p.1, Abstract; p.7)。
- 設定の分類（Table 1）に加え、ZESHEL の mention category（lexical 曖昧性）が低 margin の語彙面での対応物になることを示した(p.9, Section 4.6; p.17, Appendix H)。

### 手法

**ED の定式化**(p.3, Section 3.1): ドメイン D、関連実体集合 E、文書 T、メンション集合 M の 4 確率変数。E は D のみに依存し、T は D のみに依存し、M は T と E に依存すると仮定する。設定は学習サンプルとテストの関係で定義される（Table 1）。

| 設定 | ドメイン D | 実体 E | 文書 T |
|---|---|---|---|
| Classical | = d_test | = e_test | ~ T given d_test |
| Few-shot | = d_test | = e_test | ~ T given d_test |
| Zero-shot | = d_test | ~ E given d_test | ~ T given d_test |
| True zero-shot | ~ D | ~ E given d_train | ~ T given d_train |

(p.3, Table 1)。= は同一、~ はサンプル。Few-shot は classical と同構造で、観測される学習メンションが k ≪ |E| 件だけという違いがある。plain zero-shot は未知実体が全体に出現しドメインシフトだけが固有の課題になるため本研究では省く: (p.2, 脚注 3)

**パイプライン**(p.3, Section 3.2): 候補生成（retrieval を固定。候補 C(m,E) を n_c 個）→ 候補選択。3 パラダイムはすべて最初に pointwise reranking を通し、上位 k の shortlist C_m^(k) を作る（Haffoudhi et al. 2026b 準拠、Figure 2）。

1. **Pointwise reranking**: 各候補を独立に LLM reranker（Qwen3-Reranker; Zhang et al., 2025）でスコア化する。クエリはメンション強調付きの文脈 T、文書は候補のタイトルと説明。score(T,e)=σ(ℓ_yes − ℓ_no)（Eq.1）。予測は全候補での arg-max。n_c 回の forward を要し、候補同士の比較は行わない。
2. **Direct selection**: top-k shortlist をインデックス付きリスト（名前・説明）として指示チューニング済み LLM に多肢選択で渡し、単一インデックス ĵ を出力させる。候補を 1 回で同時比較する。
3. **Test-time Scaling（TTS）選択**: 同じ多肢選択設定で、回答前に CoT r を生成し y=(r,ĵ) を得る。n 個の独立サンプルのインデックスを多数決（Eq.2。同票はサンプル順で解決: 脚注 4）。n 回の長文生成を要する。

3 パラダイムの特性比較(p.13, Table 7)。n_c = |C(m,E)|、k は shortlist サイズ、n はサンプル数:

| 項目 | Pointwise Reranking | Direct Selection | TTS Selection |
|---|---|---|---|
| Formulation | Binary cand. gen. | Listwise Acc@k | Listwise Acc@k |
| Recall ceiling | ✓ | ✗ | ✗ |
| Sees all cand. | ✓ | ✓ | ✓ |
| Cross-cand. comp. | ✗ | ✓ | ✓ |
| Real-valued score | ✓ | ✗ | ✗ |
| Reasoning trace | ✗ | ✗ | ✓ |
| LLM passes/ment. | n_c | 1 | n |
| Training signal | BCE | CE(SFT) | RL/dist. |

**学習**(p.3〜4, Section 3.3):
- Reranker: 候補ごとに 1 例の二値交差エントロピー（正例は gold のみ）。
- Direct selection: gold インデックス j* の答えトークンに対する SFT（−log p_θ(j* | T,m,C^(k))）。
- TTS-RLVR: GRPO（Shao et al., 2024）。二値の正解報酬 R(y)=1[ĵ=j*]。プロンプトごとに G 個の補完をサンプルし、群内正規化アドバンテージ A^(g)=(R−μ)/σ を使う。目的関数は Appendix B.3（Eq.12。クリップ付き方策勾配、β_KL=0 すなわち参照方策への正則化なし）(p.15)。
- TTS-蒸留: 両変種とも Generalized Knowledge Distillation（GKD; Agarwal et al., 2023）の例。L_GKD(θ,λ,β)=(1−λ) E_{π_T}[D_JSD^β(p_T‖p_θ)] + λ E_{π_θ}[D_JSD^β(p_T‖p_θ)]（Eq.3）。λ は on-policy 度、D_JSD^β は一般化 Jensen-Shannon で β→0 で順 KL、β→1 で逆 KL になる。主比較は 2 つの端点:
  - **Off-policy 蒸留** (λ,β)=(0,0): 教師の軌跡を順 KL で学習。教師のサンプルトークンをハード目標にすると Eq.4 がトークン単位の交差エントロピー、つまり教師補完への SFT に一致する(p.14, Appendix B.2)。
  - **On-policy 蒸留（OPD）** (λ,β)=(1,1): 生徒から軌跡をサンプルし、教師が逆 KL で採点する（Gu et al., 2023）。
  - 軌跡の出どころと KL の向きの影響は 2×2 アブレーションで分離する（Section 4.5、後述 Table 6）。

**Appendix B の補足**(p.13〜15):
- 順 KL D_KL(p_T‖p_θ) は mean-seeking（教師が質量を置く所に生徒が置かないことを罰する）、逆 KL D_KL(p_θ‖p_T) は mode-seeking（教師が置かない所に生徒が置くことを罰する）。一般化 JSD は混合 p_β=β p_T+(1−β) p_θ を使い D_JSD^β=β D_KL(p_T‖p_β)+(1−β) D_KL(p_θ‖p_β)（Eq.6）。(1/β)D_JSD^β は β→0 で順 KL、(1/(1−β))D_JSD^β は β→1 で逆 KL に収束する（Eq.7）。損失の定数倍は学習率に吸収されるため β=0・β=1 をそれぞれ順 KL・逆 KL 設定と呼ぶ。
- Off-policy は L_OFF（教師補完 D_distill 上の期待値、Eq.8）、On-policy は L_ON（生徒補完上の期待値、Eq.9）、L_GKD=(1−λ)L_OFF+λ L_ON。
- **語彙の縮約**: 全語彙での D_JSD は各位置で教師の logit テンソル全体の転送が必要なため、trl の DistillationTrainer の top-k 近似で k=1 を使う。各位置で分布を 1 トークン＋残りの確率質量をまとめた tail バケツに制限し再正規化する。残すトークンは、順 KL では教師の top-1、逆 KL ではサンプルした補完トークン。脚注 12(p.23)によれば、全語彙蒸留での予備再実行では学習安定性が改善した。
- **方策勾配としての見方**: OPD はトークン単位のアドバンテージ A_n=log p_T(ŷ_n|x,ŷ_<n)/p_θ(ŷ_n|x,ŷ_<n)（教師・生徒の対数尤度比、Eq.10）を持つ方策勾配更新と等価で、勾配は REINFORCE 形（Eq.11、A_n は stop-gradient）。OPD と RLVR は、ともに生徒サンプル軌跡上の方策勾配であり、違いは優位信号が密なトークン単位の教師対数比か、単一の二値タスク報酬かだけである。

3 つの学習パラダイムの比較(p.14, Table 8)。(λ,β) は Eq.3 の係数、PG は Appendix B.3 のクリップ付き方策勾配:

| 項目 | Off-policy Distill. | On-policy Distill. | RLVR (GRPO) |
|---|---|---|---|
| GKD(λ,β) | (0,0) | (1,1) | − |
| Trajectories | teacher | student | student |
| Resampled | ✗ | ✓ | ✓ |
| Divergence | fwd.KL | rev.KL | − |
| Objective | CE | KL | PG |
| Signal granul. | token | token | sequence |
| Dense signal | ✓ | ✓ | ✗ |
| Gold label | filter | filter | reward |
| Teacher at train | offline/online | online | ✗ |
| Mention filter | teach. corr. / teach. traces | teach. corr. / teach. policy | pass band / base supp. |

（Table 8 の注: Gold label は、蒸留では e* をメンション選別（Section 3.4）にのみ使い、RLVR は報酬として使う。Resampled は軌跡を毎パスで現方策から再生成するか事前計算かで、メンション集合が小さいとき重要になる。Acc. ceiling は、蒸留では教師、RLVR では基礎モデル自身のサンプリング支持。）

**学習データの作り方**(p.4, Section 3.4): 全セレクタは共通のメンションプール（各メンションに gold 実体 e* と候補集合）から作る。基礎 reranker で候補を採点して上位 k を shortlist とし、位置バイアスを除くためシャッフルする。reranking は shortlist を k 個の二値例（候補が e* のとき正）に展開。direct selection は（文脈, shortlist, gold インデックス）の組。TTS 系は n_out 個の補完をメンションごとに生成し正解でフィルタする。両蒸留は同じメンションフィルタを共有する。Off-policy は教師の軌跡を直接学習し、OPD は同じメンションで生徒をロールアウトして教師で採点する。RLVR は生徒の成功率が帯 [p_min, p_max] にあるメンションだけを残し、自明に易しいもの・解けないものを捨てる。

**Appendix D の計算量式**(p.15): 学習計算量は Kaplan et al.（2020）の慣行に従い、D トークンの forward を 2ND FLOPs、forward-backward を 6ND と見積もる（N は LoRA アダプタ込みの非埋め込みパラメータ数。MoE 教師は活性パラメータ数）。C = 6 N_s D（学習）+ 2 N_t D（教師。蒸留のみ）+ 2 N_s D_gen（生成。OPD と GRPO のロールアウトのみ）（Eq.13）。参照モデル・旧方策パスは β_KL=0 のため計上なし。D は 2 エポック見たトークンを 2 回数え、損失が補完のみでもプロンプトトークンを数える。GRPO はプロンプトごとに G 個の補完を得るため、そのプロンプトトークンは G 回数える。ロールアウト生成中のトークンは D_gen に入り C に寄与するが D には入らない。推論計算量は C = 2 N_r T_r（候補プレフィルタ）+ 2 N_s (T_in + T_out)（曖昧性解消）（Eq.14）。retrieval は全パラダイム共通なので除外。ただしプレフィルタは除外しない（direct selection と全 TTS は top-10 shortlist を使うので生成前に reranker の全パスを払う）。pointwise reranking は T_in=T_out=0。2B 以下は 0.6B reranker、4B は 4B reranker でプレフィルタする。T_r は reranker のメンションあたりプレフィルトークン数で、K 候補は同一クエリ接頭辞を共有するため [[wiki/concepts/vllm|vLLM]] の自動プレフィックスキャッシュによりクエリは 1 回だけプレフィルされ、T_r=T_query+Σ_k T_doc_k となる。T_in と T_out はメンション平均後に ZELDA 9 データセットまたは ZESHEL 4 ドメインでマクロ平均する。T_out は 10 サンプルの平均。

**Pass@k / Maj@k**(p.16, Appendix E): n=10 補完から、gold が top-k shortlist 内にあるメンションだけで算出。Pass@k=1−C(n−c,k)/C(n,k)（Chen et al. 2021 の不偏推定量、Eq.15）。Maj@k は一様に選んだサイズ k 部分集合上の多数決正解率の期待値で、同票は一様ランダム解決の期待正解率（1/|M(S)|）として扱い、全部分集合の列挙で厳密に計算する（Eq.16）。Pass@k − Maj@k は単純な self-consistency が残す余地を測る。Pass@10 は 10 サンプルでの集約の上限に等しい。

### 実験設定

| 項目 | 内容 | 出典 |
|---|---|---|
| 生徒モデル | Qwen3-0.6B / 1.7B / 4B、Qwen3-Reranker-0.6B / 4B（1.7B の reranker は存在しない）、gemma-4-E2B-it / E4B-it。結果表では 0.6B、1.7〜2B、4B の 3 サイズ群に統合 | (p.4, Section 4.1) |
| 教師（蒸留） | gemma-4-26B-A4B-it（追加で Qwen3-30B-A3B、few-shot では gemma-4-31B-it）。Qwen 生徒では off-policy 蒸留は gemma 教師補完への SFT に帰着 | (p.4, 脚注 6; p.14, Table 10) |
| 学習 | trl、推論 vLLM、全モデル LoRA（r=128, α=256, 全 linear 層）、AdamW・線形スケジュール・ウォームアップなし・実効バッチ 16 | (p.4; p.15, Appendix C) |
| 候補・サンプル | reranker のカットオフ k=10、n=10 サンプル（多数決・Pass@k）、最大生成長 2048 トークン、各モデルの推奨生成パラメータ | (p.5, Section 4.1) |
| shortlist の供給元 | 各選択モデルには「自分以下で最大の reranker」の shortlist を渡し、上流モデルの大きさで得をするパラダイムを作らない | (p.5) |
| 比較基準 | LELA（学習不要の LLM 選択器。TTS の元）ほか、FusionED、BLINK、ExtEnD、GENRE、OneNet など | (p.5; p.7; p.18) |
| 検定 | Holm 補正 α=0.05、ペア McNemar（データセット別）、Avg はドキュメント単位ペア並べ替え検定（baseline 除外） | (p.6, Table 2) |

**ベンチマーク**:
- **ZELDA**（Milich and Akbik, 2023。classical）: Wikipedia ベースの既存 ED ベンチ群を同一 Wikidata KB に写像し、共通の学習セットと候補辞書を提供する。評価は accuracy。学習プールは ZELDA Wikipedia 学習分割から 55,000 文書を無作為抽出（文書あたり 1 メンション、3,072 語未満、候補 10 以上のメンションのみ）、検証用 5,000 メンションを分離(p.15, Appendix C)。比較ベースラインは Févry et al. (2020)、Yamada et al. (2022)、De Cao et al. (2021)、Wang et al. (2024)、Milich and Akbik (2023)(p.5)。
- **ZESHEL**（Logeswaran et al., 2019。true zero-shot / few-shot）: Wikia 由来。学習 8・検証 4・テスト 4 ドメイン、テスト合計 10,000 メンション、メンションごとに BM25 で 64 候補、BM25 候補の recall は 68%。実体名はページタイトル、説明はページ冒頭 3 文。指標は正規化 accuracy（gold が候補に含まれるメンションでの accuracy）(p.5)。4 テストドメインは Forgotten Realms・Lego・Star Trek・YuGiOh。
- **GLADIS**（Chen et al., 2023a。生物医学略語曖昧性解消）: 3,149 例、略語 1 つあたり平均 278 の long form が候補（説明なし）。学習なしで ZELDA のチェックポイントを直接評価(p.17, Appendix I)。
- **Few-shot 設定**(p.6, Section 4.4): 4 ドメインそれぞれで 100 メンションを学習（うち 10 を検証）に使い、残りでテスト（Li et al. 2022 に準拠）。ドメインごとに別モデルを、対応する Wikipedia チェックポイントから初期化して微調整する。classical より多エポック（Table 9）。TTS 系の初期化は off-policy 蒸留済みチェックポイント（Guo et al., 2025 の 2 段階レシピ）。listwise 系は未適応の ZELDA reranker の shortlist を使う。

**ハイパーパラメータ**(p.16, Table 9)。他は共通:

| 手法 | Max Epochs（Class.） | Max Epochs（Few-shot） | Max Len. | 学習率 | その他 |
|---|---|---|---|---|---|
| Reranking | 1 | 15 | 4096 | 1×10⁻⁵（全サイズ） | — |
| Direct sel.（SFT） | 3 | 100 | 5120 | 1×10⁻⁴（0.6B）、1×10⁻⁵（≥1.7B） | — |
| RLVR | 3 | 15 | 8192 | 1×10⁻⁵（全サイズ） | G=16、temp.1.0、ε=0.2、β_KL=0 |
| Off-policy dist. | 3 | 200 | 8192 | 1×10⁻⁴（0.6B）、1×10⁻⁵（≥1.7B） | (λ,β)=(0,0) |
| On-policy dist. | 3 | 200 | 8192 | 1×10⁻⁴（0.6B）、1×10⁻⁵（≥1.7B） | (λ,β)=(1,1)、生徒の gen.config. |

**学習計算量**(p.16, Table 10)。選択チェックポイント。FLOPs は凍結教師〔gemma-4-26B-A4B-it または Qwen3-30B-A3B〕と全ロールアウト生成を含む。Tokens は学習パスが全体で見たトークン数:

| モデル | パラダイム | FLOPs (×10¹⁸) | Tokens (M) |
|---|---|---|---|
| Qwen3-0.6B | Direct selection | 0.25 | 81 |
| Qwen3-1.7B | Direct selection | 0.75 | 81 |
| Qwen3-4B | Direct selection | 3.79 | 162 |
| Qwen3-0.6B | Reranking | 0.48 | 153 |
| Qwen3-4B | Reranking | 2.48 | 106 |
| Qwen3-0.6B | Off-policy distill. | 0.67 | 78 |
| Qwen3-1.7B | Off-policy distill. | 0.79 | 53 |
| Qwen3-4B | Off-policy distill. | 1.27 | 44 |
| gemma-4-E2B-it | Off-policy distill. | 1.59 | 72 |
| gemma-4-E4B-it | Off-policy distill. | 2.94 | 83 |
| Qwen3-0.6B | On-policy distill. | 0.79 | 82 |
| Qwen3-1.7B | On-policy distill. | 0.90 | 50 |
| Qwen3-4B | On-policy distill. | 4.60 | 125 |
| gemma-4-E2B-it | On-policy distill. | 0.85 | 31 |
| gemma-4-E4B-it | On-policy distill. | 5.14 | 114 |
| Qwen3-0.6B | GRPO | 0.15 | 42 |
| Qwen3-1.7B | GRPO | 5.53 | 526 |
| Qwen3-4B | GRPO | 4.89 | 183 |
| gemma-4-E2B-it | GRPO | 6.71 | 358 |
| gemma-4-E4B-it | GRPO | 8.00 | 235 |

（計算資源: 使用 GPU の種別・台数・時間は記載なし。謝辞によれば GENCI による IDRIS の Jean Zay スーパーコンピュータ上の計算資源を使用）(p.10)。

### 主結果

**classical（ZELDA）**: 9 データセットの accuracy。表の太字（サイズ群内の最良）と下線（Holm 補正後に有意に劣らない）の位置は、画像解像度のためセル単位では転記しない。数値は PDF 画像と pdftotext の突き合わせ済み（OCR の数式崩れを補正）。

| Model | AIDA | Twki | R-Post | R-Cmnt | W-CWEB | W-Wiki | S-Tail | S-Shdw | S-Top | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| FusionED（baseline） | 80.1 | 81.4 | 93.9 | 92.3 | 73.6 | 89.0 | 98.3 | 41.5 | 57.9 | 78.7 |
| LELA w/ gemma-4-26B-A4B（baseline） | 86.9±1.0 | 80.8±2.6 | 88.5±2.4 | 87.6±2.6 | 71.9±0.8 | 88.2±0.8 | 97.2±1.1 | 50.6±3.3 | 67.8±3.1 | 80.0±0.7 |
| LELA w/ Qwen3-0.6B | 72.6±1.3 | 73.3±3.0 | 74.0±3.3 | 72.1±3.5 | 58.7±0.9 | 76.5±1.0 | 97.1±1.1 | 43.5±3.2 | 60.0±3.2 | 69.7±0.8 |
| LELA w/ Qwen3-1.7B | 82.2±1.1 | 77.3±2.8 | 84.4±2.7 | 83.9±2.9 | 63.8±0.9 | 82.8±0.9 | 97.1±1.1 | 44.8±3.2 | 62.2±3.2 | 75.4±0.8 |
| LELA w/ Qwen3-4B | 84.0±1.1 | 77.3±2.8 | 82.9±2.8 | 82.5±3.0 | 66.3±0.9 | 85.1±0.9 | 97.1±1.1 | 48.2±3.3 | 65.0±3.1 | 76.5±0.5 |
| **Pointwise Reranking** | | | | | | | | | | |
| Qwen3-Rerank-0.6B | 81.6±1.1 | 81.5±2.6 | 95.3±1.6 | 92.6±2.0 | 73.7±0.8 | 87.7±0.8 | 97.3±1.1 | 41.6±3.2 | 56.8±3.2 | 78.7±0.7 |
| Qwen3-Rerank-4B | 86.9±1.0 | 82.3±2.6 | 94.9±1.6 | 94.7±1.8 | 75.0±0.8 | 90.3±0.7 | 97.2±1.1 | 44.1±3.2 | 63.9±3.1 | 81.0±0.7 |
| **Direct Selection** | | | | | | | | | | |
| Qwen3-0.6B | 79.1±1.2 | 78.4±2.8 | 89.8±2.3 | 88.1±2.5 | 69.2±0.9 | 87.0±0.8 | 97.2±1.1 | 41.9±3.2 | 57.2±3.2 | 76.4±0.7 |
| Qwen3-1.7B | 84.2±1.1 | 80.5±2.7 | 91.6±2.1 | 90.1±2.3 | 71.1±0.9 | 88.7±0.8 | 97.2±1.1 | 43.8±3.2 | 61.0±3.2 | 78.7±0.7 |
| Qwen3-4B | 84.7±1.1 | 81.4±2.6 | 90.6±2.2 | 90.3±2.3 | 72.6±0.8 | 88.9±0.8 | 97.2±1.1 | 46.2±3.3 | 63.8±3.1 | 79.5±0.7 |
| **TTS: RLVR** | | | | | | | | | | |
| Qwen3-0.6B | 82.3±1.1 | 80.2±2.7 | 93.5±1.8 | 93.3±2.0 | 72.3±0.8 | 82.5±0.9 | 97.1±1.1 | 40.7±3.2 | 58.0±3.2 | 77.8±0.7 |
| Qwen3-1.7B | 86.4±1.0 | 82.7±2.5 | 93.0±1.9 | 94.7±1.8 | 73.7±0.8 | 87.7±0.8 | 97.1±1.1 | 42.8±3.2 | 59.9±3.2 | 79.8±0.7 |
| Qwen3-4B | 86.7±1.0 | 81.4±2.6 | 91.5±2.1 | 91.5±2.2 | 73.8±0.8 | 88.6±0.8 | 97.3±1.1 | 47.9±3.3 | 65.8±3.1 | 80.5±0.7 |
| **TTS: On-Policy Distillation** | | | | | | | | | | |
| gemma-4-E2B-it | 85.8±1.0 | 83.0±2.5 | 92.0±2.0 | 92.6±2.0 | 73.5±0.8 | 87.0±0.8 | 97.2±1.1 | 44.3±3.2 | 60.7±3.2 | 79.6±0.7 |
| gemma-4-E4B-it | 87.3±1.0 | 81.9±2.6 | 88.8±2.3 | 90.4±2.3 | 73.0±0.8 | 88.4±0.8 | 97.2±1.1 | 48.1±3.3 | 65.3±3.1 | 80.1±0.7 |
| **TTS: Off-Policy Distillation** | | | | | | | | | | |
| Qwen3-0.6B | 86.1±1.0 | 80.5±2.7 | 92.6±1.9 | 91.9±2.1 | 73.7±0.8 | 87.9±0.8 | 97.2±1.1 | 44.3±3.2 | 60.1±3.2 | 79.4±0.7 |
| gemma-4-E2B-it | 86.7±1.0 | 81.2±2.6 | 91.9±2.0 | 91.5±2.2 | 73.0±0.8 | 87.9±0.8 | 97.3±1.1 | 45.2±3.3 | 61.6±3.2 | 79.6±0.7 |
| gemma-4-E4B-it | 87.5±1.0 | 81.7±2.6 | 89.6±2.3 | 90.1±2.3 | 73.6±0.8 | 88.6±0.8 | 97.2±1.1 | 49.6±3.3 | 65.7±3.1 | 80.4±0.7 |

(p.6, Table 2)。S-Tail/Shdw/Top は Shadowlinks の Tail / Shadow / Top 分割。算術確認: 各行の 9 データセット平均を再計算すると表の Avg と一致する〔gemma-4-E4B-it OPD のみ再計算 80.04 に対し表は 80.1〕。

本文の読み(p.5, Section 4.2): 1.7B 以上のすべての学習済み構成は FusionED と同等以上で、最良の 4B 構成は 26B 教師の LELA を上回る。この設定では推論は引き合わない。豊富な in-domain 教師データがある場合、4B では pointwise reranking が最良（81.0）。推論が勝つのは 0.6B スケールと、メンション prior があえて誤誘導になる敵対的な Shadowlinks の Shadow・Top 分割のみで、これらは同じ条件の 2 つの症状（pointwise 段自体が信頼できない場所でのみ推論が効く）と位置づけられる（Section 4.5 参照）。

**true zero-shot（ZESHEL）**: 正規化 accuracy。

| Method | F. Realms | Lego | Star Trek | YuGiOh | Macro Acc. |
|---|---|---|---|---|---|
| BLINK（Wu et al., 2020） | 84.11 | 74.45 | 72.22 | 66.30 | 74.27 |
| LELA w/ gemma-4-26B-A4B-it | 90.29±1.84 | 83.76±2.32 | 80.93±1.46 | 84.75±1.56 | 84.93±0.91 |
| LELA w/ Qwen3-0.6B | 10.01±1.86 | 9.66±1.86 | 17.13±1.40 | 13.88±1.50 | 12.67±0.83 |
| LELA w/ Qwen3-1.7B | 36.64±2.99 | 26.21±2.77 | 35.91±1.78 | 29.57±1.98 | 32.08±1.22 |
| LELA w/ Qwen3-4B | 80.08±2.48 | 67.73±2.94 | 65.03±1.77 | 58.26±2.13 | 67.78±1.18 |
| **Pointwise Reranking** | | | | | |
| Qwen3-Reranker-0.6B | 77.60±2.59 | 61.40±3.06 | 65.03±1.77 | 59.81±2.12 | 65.96±1.22 |
| Qwen3-Reranker-4B | 84.50±2.25 | 78.23±2.60 | 76.55±1.57 | 71.26±1.96 | 77.64±1.06 |
| **Direct Selection** | | | | | |
| Qwen3-0.6B | 69.90±2.85 | 58.42±3.10 | 57.52±1.84 | 57.18±2.14 | 60.76±1.27 |
| Qwen3-1.7B | 80.00±2.48 | 67.45±2.95 | 68.33±1.73 | 62.45±2.10 | 69.56±1.18 |
| Qwen3-4B | 83.50±2.30 | 77.52±2.63 | 73.75±1.64 | 74.53±1.89 | 77.33±1.07 |
| **TTS: RLVR** | | | | | |
| Qwen3-0.6B | 56.80±3.08 | 41.68±3.10 | 49.66±1.86 | 44.86±2.15 | 48.25±1.30 |
| Qwen3-1.7B | 81.80±2.40 | 70.94±2.86 | 70.77±1.69 | 66.15±2.05 | 72.42±1.15 |
| Qwen3-4B | 84.90±2.22 | 73.82±2.77 | 76.88±1.57 | 76.18±1.84 | 77.95±1.07 |
| **TTS: On-Policy Distillation** | | | | | |
| gemma-4-E2B-it | 81.30±2.42 | 66.43±2.97 | 65.64±1.76 | 64.00±2.08 | 69.34±1.18 |
| gemma-4-E4B-it | 85.90±2.16 | 74.64±2.74 | 76.19±1.58 | 74.67±1.88 | 77.85±1.07 |
| **TTS: Off-Policy Distillation** | | | | | |
| Qwen3-0.6B | 82.60±2.35 | 70.33±2.87 | 74.51±1.62 | 70.92±1.97 | 74.59±1.13 |
| gemma-4-E2B-it | 85.30±2.20 | 74.44±2.74 | 77.09±1.56 | 76.04±1.85 | 78.22±1.07 |
| gemma-4-E4B-it | 88.50±1.98 | 81.52±2.44 | 82.76±1.40 | 81.98±1.66 | 83.69±0.95 |

(p.7, Table 3)。注: 各サイズ群で最良の構成は他のすべてに対し有意に優れる。追加結果は Table 12b。算術確認: 各行の 4 ドメイン平均は Macro Acc. と一致。

読み(p.6, Section 4.3): プロンプトのみの小型バックボーンはドメインシフトで崩壊し（LELA w/ Qwen3-0.6B は 12.67、1.7B は 32.08）、学習こそが実用域に引き上げる。classical の順序は逆転し、off-policy 蒸留が全サイズ群で最良、4B では単独で他の変種の群から抜け出し、蒸留元の 26B 教師との差は 1.24 点（84.93−83.69）。RLVR は 0.6B で特に転移が悪く、direct selection（60.76）を下回る（48.25）。生物医学の GLADIS でも同じ順序（Appendix I）。

**few-shot（ZESHEL、各ドメイン 100 件）**: 矢印は classical で使ったチェックポイント→few-shot 学習パラダイム。表中の網掛け（初期チェックポイントに対する相対誤り削減 Δ/(100−base)）は画像上でセル単位では読み取れないため記録しない。

| Method | F. Realms | Lego | Star Trek | YuGiOh | Macro Acc. |
|---|---|---|---|---|---|
| **Pointwise Reranking→Pointwise Reranking** | | | | | |
| Qwen3-Reranker-0.6B | 81.87±2.49 | 72.76±2.93 | 72.28±1.68 | 74.79±1.91 | 75.42±1.15 |
| Qwen3-Reranker-4B | 86.97±2.18 | 83.86±2.42 | 79.66±1.51 | 84.58±1.59 | 83.77±0.98 |
| **Direct Selection→Direct Selection** | | | | | |
| Qwen3-0.6B | 82.74±2.45 | 70.63±2.99 | 69.31±1.73 | 73.88±1.93 | 74.14±1.16 |
| Qwen3-1.7B | 84.15±2.36 | 73.32±2.91 | 74.08±1.65 | 74.59±1.91 | 76.53±1.13 |
| Qwen3-4B | 85.67±2.27 | 82.40±2.50 | 77.57±1.57 | 81.52±1.71 | 81.79±1.02 |
| **TTS: Off-Policy Distillation→RLVR** | | | | | |
| Qwen3-0.6B | 86.21±2.23 | 74.55±2.86 | 74.52±1.64 | 75.24±1.90 | 77.63±1.10 |
| gemma-4-E2B-it | 84.47±2.34 | 79.48±2.66 | 79.77±1.51 | 82.87±1.66 | 81.65±1.05 |
| gemma-4-E4B-it | 88.27±2.08 | 84.19±2.40 | 83.48±1.40 | 87.74±1.44 | 85.92±0.94 |
| **TTS: Off-Policy Distillation→On-Policy Distillation** | | | | | |
| gemma-4-E2B-it | 86.21±2.23 | 74.33±2.87 | 75.29±1.62 | 78.35±1.81 | 78.55±1.09 |
| gemma-4-E4B-it | 88.60±2.06 | 81.95±2.53 | 82.45±1.43 | 83.88±1.62 | 84.22±0.98 |
| **TTS: Off-Policy Distillation→Off-Policy Distillation** | | | | | |
| Qwen3-0.6B | 83.82±2.38 | 72.98±2.92 | 74.89±1.63 | 71.22±1.99 | 75.73±1.14 |
| gemma-4-E2B-it | 86.54±2.21 | 78.14±2.72 | 79.15±1.53 | 81.72±1.70 | 81.39±1.05 |
| gemma-4-E4B-it | 88.82±2.04 | 83.30±2.45 | 82.67±1.42 | 84.83±1.58 | 84.90±0.96 |

(p.8, Table 4)。Qwen3-1.7B・4B の TTS 行は表にない: RLVR→RLVR（Qwen3-4B）は Table 13 に別掲。算術確認: 4 ドメイン平均は Macro Acc. と一致。

読み(p.6, Section 4.4): 少量の in-domain 教師で図式がもう一度反転し、true zero-shot で転移が最悪だった RLVR が全サイズ群で最良になる。理由は「天井」: 蒸留変種は教師に収束するが、RLVR は、それ自体 zero-shot である 26B モデルを超える唯一のレシピである。pointwise 段も回復し、4B では任意の選択パラダイムより適応による利得が大きい。31B 教師を in-domain で蒸留しても生徒は改善しない（Table 13）ので、このスケールでは教師の容量が制約ではないと示唆される(p.6〜7)。

**few-shot の追加組み合わせ**(p.19, Table 13):

| Method | F. Realms | Lego | Star Trek | YuGiOh | Macro Acc. |
|---|---|---|---|---|---|
| LELA w/ gemma-4-31B-it（baseline） | 92.62±1.69 | 87.22±2.20 | 84.95±1.34 | 86.64±1.50 | 87.86±0.86 |
| RLVR→RLVR: Qwen3-4B | 86.86±2.19 | 79.48±2.66 | 79.41±1.52 | 81.42±1.71 | 81.79±1.03 |
| Off-Policy Distillation→On-Policy Distillation（gemma-4-31B-it 教師 in-domain）: gemma-4-E4B-it | 88.38±2.07 | 80.72±2.59 | 79.11±1.53 | 82.52±1.67 | 82.68±1.00 |
| Off-Policy Distillation→Off-Policy Distillation（gemma-4-31B-it 教師 in-domain）: gemma-4-E4B-it | 87.95±2.11 | 82.06±2.52 | 79.55±1.52 | 82.47±1.67 | 83.01±1.00 |

**ZELDA の追加結果**(p.18, Table 12a):

| Model | AIDA | Tweeki | Reddit posts | Reddit comments | WNED CWEB | WNED Wiki | Slinks Tail | Slinks Shadow | Slinks Top | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| Upper bound | 91.1 | 94.0 | 98.4 | 98.3 | 92.4 | 98.8 | 98.8 | 56.7 | 73.1 | 89.1 |
| MFS baseline | 63.5 | 72.3 | 83.4 | 81.0 | 61.2 | 65.1 | 99.4 | 14.9 | 41.3 | 64.7 |
| FEVRY_CL | 79.5 | 76.9 | 89.0 | 86.5 | 70.3 | 84.5 | 87.6 | 31.9 | 47.7 | 72.7 |
| LUKE_FT | 81.2 | 77.9 | 81.5 | 78.5 | 70.3 | 76.5 | 98.0 | 22.5 | 51.8 | 71.0 |
| GENRE_CL | 78.6 | 80.1 | 92.8 | 91.5 | 73.6 | 88.4 | 99.6 | 37.3 | 52.8 | 77.2 |
| LELA w/ Qwen3-30B-A3B | 85.2±1.0 | 78.7±2.7 | 82.8±2.8 | 84.8±2.8 | 70.0±0.9 | 88.1±0.8 | 97.2±1.1 | 50.4±3.3 | 68.1±3.0 | 78.4±0.8 |
| LELA w/ gemma-4-31B-it | 87.0±1.0 | 81.2±2.6 | 88.5±2.4 | 87.0±2.6 | 71.5±0.8 | 89.6±0.7 | 97.2±1.1 | 50.7±3.3 | 67.5±3.1 | 80.0±0.7 |
| LELA w/ gemma-4-E2B-it | 82.2±1.1 | 76.3±2.8 | 84.4±2.7 | 82.8±2.9 | 68.6±0.9 | 83.5±0.9 | 97.1±1.1 | 45.7±3.3 | 64.2±3.1 | 76.1±0.8 |
| LELA w/ gemma-4-E4B-it | 83.3±1.1 | 77.1±2.8 | 81.5±2.9 | 78.7±3.2 | 67.8±0.9 | 86.2±0.8 | 97.1±1.1 | 48.6±3.3 | 64.3±3.1 | 76.1±0.8 |
| **TTS: RLVR** | | | | | | | | | | |
| gemma-4-E2B-it | 86.8±1.0 | 80.7±2.6 | 92.2±2.0 | 92.3±2.1 | 73.7±0.8 | 86.7±0.8 | 97.2±1.1 | 42.5±3.2 | 60.3±3.2 | 79.2±0.7 |
| gemma-4-E4B-it | 87.9±1.0 | 82.1±2.6 | 91.6±2.1 | 91.5±2.2 | 74.0±0.8 | 89.2±0.7 | 97.2±1.1 | 45.6±3.3 | 64.1±3.1 | 80.4±0.7 |
| **TTS: On-Policy Distillation** | | | | | | | | | | |
| Qwen3-0.6B | 82.7±1.1 | 80.5±2.7 | 91.9±2.0 | 90.9±2.2 | 73.0±0.8 | 86.5±0.8 | 97.3±1.1 | 43.5±3.2 | 59.0±3.2 | 78.4±0.7 |
| Qwen3-1.7B | 84.2±1.1 | 80.1±2.7 | 88.3±2.4 | 88.4±2.5 | 72.0±0.8 | 87.1±0.8 | 97.2±1.1 | 44.8±3.3 | 61.6±3.2 | 78.2±0.7 |
| Qwen3-4B | 84.7±1.1 | 79.9±2.7 | 81.8±2.9 | 84.2±2.8 | 70.5±0.9 | 87.8±0.8 | 97.3±1.1 | 48.9±3.3 | 65.6±3.1 | 77.9±1.2 |
| **TTS: Off-Policy Distillation** | | | | | | | | | | |
| Qwen3-0.6B | 84.2±1.1 | 82.1±2.6 | 92.9±1.9 | 92.0±2.1 | 73.0±0.8 | 86.9±0.8 | 97.3±1.1 | 43.6±3.2 | 59.5±3.2 | 79.1±0.7 |
| Qwen3-1.7B | 86.0±1.0 | 80.9±2.6 | 89.8±2.2 | 89.8±2.4 | 72.7±0.8 | 87.4±0.8 | 97.3±1.1 | 45.4±3.3 | 61.5±3.2 | 79.0±0.7 |
| Qwen3-4B | 86.3±1.0 | 80.0±2.7 | 85.1±2.6 | 86.5±2.7 | 71.7±0.8 | 88.4±0.8 | 97.3±1.1 | 49.0±3.3 | 66.3±3.1 | 79.0±0.7 |
| **TTS: Off-Policy Distillation + RLVR** | | | | | | | | | | |
| Qwen3-0.6B | 85.1±1.0 | 81.6±2.6 | 93.6±1.8 | 93.7±1.9 | 73.9±0.8 | 88.6±0.8 | 97.2±1.1 | 42.2±3.2 | 58.0±3.2 | 79.3±0.7 |
| gemma-4-E2B-it | 86.2±1.0 | 82.8±2.5 | 91.5±2.1 | 93.0±2.0 | 73.5±0.8 | 87.7±0.8 | 97.2±1.1 | 42.7±3.2 | 61.2±3.2 | 79.5±0.7 |
| gemma-4-E4B-it | 87.9±1.0 | 82.3±2.6 | 93.3±1.9 | 91.9±2.1 | 74.6±0.8 | 89.1±0.8 | 97.2±1.1 | 45.2±3.3 | 63.6±3.1 | 80.6±0.7 |

(p.18, Table 12a)。Upper bound 行は候補生成の上限。算術: Upper bound の 9 平均を再計算すると 89.1 に一致。

**ZESHEL の追加結果**(p.18, Table 12b):

| Method | F. Realms | Lego | Star Trek | YuGiOh | Macro Acc. |
|---|---|---|---|---|---|
| ExtEnD（Barba et al., 2022） | 79.62 | 65.20 | 73.21 | 60.01 | 69.51 |
| GENRE（De Cao et al., 2021） | 55.20 | 42.71 | 55.76 | 34.68 | 47.09 |
| OneNet（Liu et al., 2024） | 55.80 | 53.80 | 53.90 | 40.80 | 51.08 |
| LELA w/ Qwen3-30B-A3B-Thinking-2507 | 87.90±2.02 | 81.21±2.46 | 76.95±1.57 | 77.45±1.81 | 80.88±0.99 |
| LELA w/ gemma-4-31B-it | 92.60±1.63 | 87.58±2.08 | 84.96±1.33 | 86.70±1.47 | 87.96±0.83 |
| LELA w/ gemma-4-E2B-it | 63.06±3.00 | 50.98±3.15 | 53.11±1.85 | 41.26±2.13 | 52.10±1.30 |
| LELA w/ gemma-4-E4B-it | 80.28±2.47 | 73.59±2.78 | 63.41±1.79 | 55.82±2.15 | 68.28±1.16 |
| **TTS: RLVR** | | | | | |
| gemma-4-E2B-it | 81.30±2.42 | 68.99±2.91 | 67.72±1.74 | 60.59±2.12 | 69.65±1.17 |
| gemma-4-E4B-it | 83.90±2.28 | 79.06±2.56 | 76.73±1.57 | 65.37±2.06 | 76.27±1.07 |
| **TTS: On-Policy Distillation** | | | | | |
| Qwen3-0.6B | 74.50±2.71 | 56.98±3.11 | 62.41±1.80 | 59.91±2.12 | 63.45±1.24 |
| Qwen3-1.7B | 83.30±2.32 | 71.66±2.84 | 73.11±1.65 | 71.85±1.95 | 74.98±1.12 |
| Qwen3-4B | 86.00±2.15 | 76.49±2.67 | 74.98±1.31 | 77.20±1.82 | 78.67±1.02 |
| **TTS: Off-Policy Distillation** | | | | | |
| Qwen3-0.6B | 82.60±2.35 | 68.79±2.92 | 72.68±1.66 | 68.29±2.01 | 73.09±1.14 |
| Qwen3-1.7B | 83.70±2.29 | 72.59±2.81 | 74.69±1.62 | 72.77±1.93 | 75.94±1.10 |
| Qwen3-4B | 86.80±2.10 | 79.77±2.53 | 78.49±1.24 | 78.47±1.78 | 80.88±0.99 |
| **TTS: Off-Policy Distillation + RLVR** | | | | | |
| Qwen3-0.6B | 79.00±2.53 | 64.07±3.02 | 70.20±1.70 | 63.96±2.08 | 69.31±1.19 |
| gemma-4-E2B-it | 81.60±2.41 | 69.30±2.90 | 71.78±1.67 | 69.07±2.00 | 72.94±1.15 |
| gemma-4-E4B-it | 84.60±2.24 | 77.72±2.62 | 75.01±1.61 | 71.54±1.99 | 77.22±1.07 |

(p.18, Table 12b)。LELA w/ Qwen3-30B-A3B-Thinking-2507 は (p.18) の表で網掛けされ、教師候補として並べられている。Table 12a/b の LELA 行 gemma-4-31B-it と Table 13 の同行は値が微小に異なる〔Table 12b: 92.60/87.58/84.96/86.70/87.96、Table 13: 92.62/87.22/84.95/86.64/87.86〕。理由は論文に記載なし。

**GLADIS（生物医学略語曖昧性解消）true zero-shot**(p.20, Table 15):

| Method | Acc. |
|---|---|
| BLINK（Wu et al., 2020） | 14.34 |
| LELA w/ gemma-4-26B-A4B-it | 65.74±1.80 |
| LELA w/ Qwen3-0.6B | 10.67±1.08 |
| LELA w/ Qwen3-1.7B | 20.10±1.40 |
| LELA w/ Qwen3-4B | 53.51±1.74 |
| Pointwise Reranking: Qwen3-Reranker-0.6B | 13.62±1.20 |
| Pointwise Reranking: Qwen3-Reranker-4B | 30.61±1.61 |
| Direct Selection: Qwen3-0.6B | 17.12±1.32 |
| Direct Selection: Qwen3-1.7B | 24.64±1.51 |
| Direct Selection: Qwen3-4B | 41.47±1.72 |
| TTS RLVR: Qwen3-0.6B | 17.62±1.33 |
| TTS RLVR: Qwen3-1.7B | 33.22±1.65 |
| TTS RLVR: Qwen3-4B | 48.17±1.75 |
| TTS OPD: gemma-4-E2B-it | 33.41±1.65 |
| TTS OPD: gemma-4-E4B-it | 48.65±1.75 |
| TTS Off-policy: Qwen3-0.6B | 26.68±1.55 |
| TTS Off-policy: gemma-4-E2B-it | 36.58±1.68 |
| TTS Off-policy: gemma-4-E4B-it | 53.35±1.74 |

(p.20, Table 15)。注: 各サイズ群の最良構成は他に対し有意に優れる〔baseline 除く〕。

読み(p.17, Appendix I): ZESHEL と同じ順序が保たれ、off-policy 蒸留が全サイズ群で最良、direct selection は全スケールで pointwise reranking に勝る。4B で推論の reranker に対する差は ZESHEL の約 6 点から 20 点超に拡大する（53.35−30.61=22.74）。学習は小スケールで効くが（0.6B で 10.7%→26.7%、1.7/2B 群で 20.1%→36.6%）、LELA w/ Qwen3-4B が最良の学習済み 4B（53.35）と同等（53.51）で、教師（65.74）が依然上にいる。説明なし・別タスクの GLADIS は、Wikipedia での ED 学習では得られない高度に専門的な in-domain 知識を要し、ED 固有の推論能力では埋まらない、と論文は解釈する。

**Reranker 上限（Acc@10）**(p.17, Table 11)。ZELDA・GLADIS は Acc@10、ZESHEL は正規化 Acc@10。下流のすべての選択型手法の再現率上限。FT は Wikipedia での微調整:

(a) ZELDA

| Domain | 0.6B Base | 0.6B FT | 0.6B Δ | 4B Base | 4B FT | 4B Δ |
|---|---|---|---|---|---|---|
| AIDA-B | 94.31 | 94.98 | +0.67 | 95.50 | 95.81 | +0.31 |
| Tweeki | 90.58 | 93.26 | +2.68 | 93.26 | 94.19 | +0.93 |
| R.-Posts | 95.73 | 98.29 | +2.56 | 98.29 | 98.72 | +0.43 |
| R.-Comments | 94.51 | 97.65 | +3.14 | 97.49 | 97.81 | +0.32 |
| W.-CWEB | 87.06 | 88.69 | +1.63 | 88.02 | 90.11 | +2.09 |
| W.-Wiki | 96.58 | 98.03 | +1.45 | 97.94 | 98.67 | +0.73 |
| S.-Tail | 97.44 | 97.44 | +0.00 | 97.44 | 97.44 | +0.00 |
| S.-Shadow | 57.19 | 57.41 | +0.22 | 57.52 | 57.74 | +0.22 |
| S.-Top | 73.34 | 73.56 | +0.22 | 73.56 | 73.67 | +0.11 |
| Macro avg. | 87.42 | 88.81 | +1.40 | 88.78 | 89.35 | +0.57 |

(b) ZESHEL

| Domain | 0.6B Base | 0.6B FT | 0.6B Δ | 4B Base | 4B FT | 4B Δ |
|---|---|---|---|---|---|---|
| F. Realms | 77.00 | 97.60 | +20.60 | 97.80 | 98.70 | +0.90 |
| Lego | 71.39 | 93.63 | +22.24 | 95.48 | 98.25 | +2.77 |
| Star Trek | 54.74 | 93.23 | +38.49 | 94.02 | 97.52 | +3.50 |
| YuGiOh | 45.94 | 94.53 | +48.59 | 92.28 | 98.53 | +6.25 |
| Macro avg. | 62.27 | 94.75 | +32.48 | 94.90 | 98.25 | +3.35 |

(c) GLADIS

| Domain | 0.6B Base | 0.6B FT | 0.6B Δ | 4B Base | 4B FT | 4B Δ |
|---|---|---|---|---|---|---|
| Biomedical | 43.57 | 61.99 | +18.42 | 77.77 | 83.65 | +5.88 |

(p.17, Table 11)。表中の「4B」は Qwen3-Rerank-4B。ZESHEL 4B の Base 値は FT 後との差が小さく、表の Macro avg. Base 94.90 は 4 ドメインの平均 〔97.80+95.48+94.02+92.28〕/4=94.895 に一致。

### Ablation・分析

**1. 不確実性が不一致の位置を決める**(p.7, Section 4.5)。Table 5:

| 設定 | Repairs (%) | Breaks (%) | AUC_corr | AUC_route |
|---|---|---|---|---|
| Classical | 2.9 | 3.0 | 0.85 | 0.61 |
| Few-shot | 6.6 | 4.5 | 0.83 | 0.68 |
| True zero-shot | 9.2 | 3.2 | 0.78 | 0.63 |

(p.8, Table 5)。4B・各設定の最良推論変種。Repairs: reranker が誤りで推論が正解、Breaks: reranker が正解で推論が誤り。AUC_corr: margin による reranker 正解の予測。AUC_route: ちょうど一方のみ正解のとき reranker が正解である確率の予測〔Appendix J〕。

- reranker と推論は多くの同じメンションで失敗するが、不一致のとき誰が正しいかは設定で変わる。classical では推論は reranker の正解をわずかに多く壊し（3.0 対 2.9）、true zero-shot では壊す数の 3 倍近く直す（9.2 対 3.2）。本文は「3 倍」と記述する（9.2/3.2=2.9）。
- z1−z2 を reranker の上位 2 候補のログオッズ差とすると、不一致率は margin が大きいほど急減し、低 margin のメンションはシフト下で増える(p.9, Figure 4a,c)。margin ビンは <1, 1–2, 2–4, 4–8, 8–16, ≥16。図は画像で形状のみ確認: 最低 margin ビンの不一致率は約 3 割前後〔読み取りは概数で未転記〕。

**2. ドメインシフトは推論を有利にする**(p.7): 各設定の margin ビンを classical の margin 分布に再重み付け（標準化）すると、true zero-shot の不一致率は 12.40% から 5.40% に下がるが、推論は壊す数の約 2 倍を直す。つまり不確実なメンションの頻度増が不一致の増加の大部分を説明するが、向き（推論が勝つ方向）までは説明しない(p.9, Figure 4b)。margin は reranker の正誤の識別力（AUC_corr 0.78〜0.85）が、どちらのシステムが正しいか（AUC_route 0.61〜0.68）より強い。この弱いルーティング信号と整合して、test 最適化した margin ルーティングでも、より良い単独手法に対する利得は最大 1.1 点、true zero-shot では 0.29 点にとどまる(p.7)。

**補足指標**(p.21, Table 16)。4B、gold が shortlist 内のメンションに限る。Rerank / TTS / Oracle は accuracy %、Oracle は一方でも正しければ正解とする。Shared は両システムが誤る誤りの割合 %:

| 設定 | Rerank | TTS | Oracle | Shared | AUC_corr | AUC_route |
|---|---|---|---|---|---|---|
| Classical | 89.49 | 89.31 | 92.35 | 52.9 | 0.853 | 0.605 |
| Few-shot | 83.77 | 85.92 | 90.41 | 46.3 | 0.828 | 0.676 |
| True zero-shot | 77.64 | 83.69 | 86.88 | 52.6 | 0.778 | 0.627 |

（算術確認: Oracle ≒ Rerank + Repairs〔89.49+2.9=92.39、83.77+6.6=90.37、77.64+9.2=86.84〕で表と 0.04 以内に一致。TTS−Rerank=−0.18、+2.15、+6.05 は Table 5 の Repairs−Breaks〔−0.1、+2.1、+6.0〕と一致。）

**Appendix J の分析設定**(p.20〜21):
- 比較対象は Qwen3-Reranker-4B と各設定の最良 4B 推論変種で、gold が shortlist 内のメンションに限定。margin 条件付き分析は候補 2 つ以上を要求するため ZELDA メンションの 22.7% を除外する。これらに不一致はないため、margin 条件付き結果は Table 5 と分母が異なる。
- g=reranker 誤・推論正の割合、l=reranker 正・推論誤の割合。g+l が正誤の不一致で、両者とも誤る場合は予測が異なっても除外する。オラクルの正解率は reranker の accuracy + g。
- **margin 標準化**: w_b^(s) を設定 s での bin b に入る適格メンションの割合、d_b^(s) を bin 内不一致率とし、観測率 d^(s)=Σ_b w_b^(s) d_b^(s)。classical の重みで置き換えて d̃^(s)=Σ_b w_b^cls d_b^(s)（Eq.17）。bin 内の repair・break 率にも同じ重みを適用し g̃/l̃ の比を報告する（標準化率の比であり、bin 内比の平均ではない）。
- bin レベルの比較でも、true zero-shot の不一致率は最低 bin を除く全 bin で classical より低く、few-shot は 6 bin 中 4 bin で高い。
- **ルーティング掃引**: しきい値未満で推論、それ以外は reranker の予測を使う。評価分割ごとにその分割自体で accuracy を最大化するしきい値を選ぶので、しきい値ルーティング規則の楽観的上限であり、実運用ルーターの性能推定ではない。この規則は、より良い単独手法とオラクルの accuracy 差の 9〜40% を回収する。4 つの true zero-shot ドメインのうち 1 つでは最適しきい値が全メンションを推論へ回し、常に推論する場合に対する推論コスト削減はない。
- **margin 比較可能性**: Eq.17 の解釈には margin bin が設定間で同程度の reranker 不確実性を表す必要があるため、各 bin 内の reranker top-1 accuracy を classical の値と比べる診断を行った。質量重み付き平均の乖離は few-shot で 2.5 点、true zero-shot で 4.0 点。低 margin bin はシフト下で系統的に易しくはなく、margin 分布の変化の説明として reranker logit の単純な圧縮に反する証拠になる。

**3. 利得は語彙的曖昧性に集中する**(p.7; p.17, Appendix H): ZESHEL を token overlap で 4 カテゴリに分ける。High Overlap（HO: 実体名がメンションと同一）、Multiple Categories（MC: 実体名がメンション文字列＋曖昧性解消句。例: 「Batman」→「Batman (Lego)」）、Ambiguous Substrings（AS: メンションが実体名の部分文字列）、Low Overlap（LO: その他）。データセット中の割合はそれぞれ約 5%、28%、8%、59%。

| Method | LO | MC | AS | HO |
|---|---|---|---|---|
| LELA w/ gemma-4-26B-A4B-it（baseline） | 78.83±1.52 | 88.78±1.41 | 89.61±3.06 | 95.44±1.93 |
| Qwen3-Reranker-0.6B | 56.14±1.84 | 69.67±2.14 | 75.59±4.53 | 90.91±2.59 |
| Qwen3-Reranker-4B | 73.91±1.64 | 75.54±1.97 | 86.95±3.50 | 97.52±1.40 |
| Direct Selection Qwen3-0.6B | 49.74±1.73 | 63.26±1.95 | 65.16±4.58 | 83.03±2.57 |
| Direct Selection Qwen3-1.7B | 62.78±1.67 | 66.64±1.91 | 74.22±4.21 | 90.30±2.02 |
| Direct Selection Qwen3-4B | 70.62±1.57 | 76.21±1.73 | 81.86±3.70 | 93.09±1.73 |
| RLVR Qwen3-0.6B | 37.56±1.67 | 51.39±2.03 | 61.58±4.68 | 73.33±3.02 |
| RLVR Qwen3-1.7B | 64.24±1.65 | 69.67±1.86 | 82.10±3.69 | 95.76±1.38 |
| RLVR Qwen3-4B | 69.76±1.59 | 79.50±1.64 | 84.96±3.44 | 97.58±1.05 |
| OPD gemma-4-E2B-it | 61.11±1.68 | 67.88±1.89 | 74.70±4.18 | 88.24±2.20 |
| OPD gemma-4-E4B-it | 71.40±1.56 | 77.45±1.69 | 82.34±3.67 | 94.42±1.57 |
| Off-Policy Qwen3-0.6B | 66.38±1.63 | 75.57±1.74 | 81.62±3.72 | 95.64±1.40 |
| Off-Policy gemma-4-E2B-it | 70.19±1.58 | 80.05±1.62 | 82.82±3.63 | 96.97±1.17 |
| Off-Policy gemma-4-E4B-it | 77.94±1.43 | 84.28±1.48 | 87.11±3.22 | 98.67±0.78 |

(p.19, Table 14)。表の注: 太字はサイズ群ごと・列ごとの最良。算術確認: 4B で off-policy 蒸留−reranker は MC +8.74、LO +4.03、AS +0.16、HO +1.15 で、本文の「MC 8.7、LO 4.0、他は最大 1.2」と一致。

4B の ZESHEL で off-policy 蒸留は pointwise reranking を MC で 8.7 点、LO で 4.0 点、その他で最大 1.2 点上回る(p.7)。MC は全候補がメンションと表層形を共有し曖昧性解消句だけが異なるため語彙的重なりが識別信号にならず、低 reranker margin の語彙面での対応物になる。reranker を 0.6B から 4B に大きくしても MC では得るものが少なく、蒸留済み 4B 生徒が教師から最も離れているカテゴリでもあるが、HO では教師を上回る。推論経路の利得は、logit の軸と並んで語彙の軸にも局在する(p.17)。

**4. 精度は同じでもコストは違う**(p.7〜8, Section 4.5; p.18, Appendix K): 
- RLVR では多数決は単一サンプル以上を回復しない。正解は k とともに Pass@k として現れるが、多数派になることは少なく、self-consistency は何も足さない。
- 蒸留はその逆で、投票が Pass@k に追従し、shift 下では多数決が accuracy に変換される。ただしはるかに長い trace を払い、trace は学習が進むほど伸び（3 設定すべて）、2B の on-policy では accuracy が劣化する（Appendix L）。
- Appendix K(p.21): RLVR では Maj@k は Pass@k が上がってもほぼ平坦で、追加サンプルに正解は含まれるが多数決はほとんど回収しない。蒸留では Pass@k は上がり続け Maj@k が追従するので追加サンプルが仕事をする。これは RLVR のサンプリング先鋭化効果（Yue et al., 2025）を ED で測ったもので、RLVR は Pass@1 を基礎モデルの Pass@10 に引き寄せるが延ばさず、蒸留は天井そのものを動かす。Figure 7 は出力トークン数当たりの accuracy。蒸留モデルは同スケールの RLVR モデルより多くのトークンを出す。
- Figure 5(p.9, Figure 5; ZESHEL・4B)の定性的形状: RLVR の Pass@k は上昇するが Maj@k はほぼ平坦、off-policy 蒸留の Pass@k/Maj@k はともに高く追従する、OPD の Pass@k/Maj@k は k=1 付近が最も低い。数値は図のため未転記。

**5. 適応と忘却**(p.8, Section 4.5; p.23, Appendix M)。Table 17: few-shot 適応後の ZELDA/AIDA accuracy を、同じチェックポイントの適応前（Ø 列）と比べる。

| Method | Ø | F. Realms | Lego | Star Trek | YuGiOh |
|---|---|---|---|---|---|
| Pointwise Reranking→Pointwise Reranking: Qwen3-Reranker-4B | 86.9±1.0 | 85.6±1.03 | 85.8±1.02 | 85.4±1.03 | 85.5±1.03 |
| Direct Selection→Direct Selection: Qwen3-4B | 84.7±1.1 | 82.1±1.12 | 84.0±1.07 | 82.6±1.11 | 82.7±1.11 |
| Off-Policy Distillation→RLVR: gemma-4-E4B-it | 87.5±1.0 | 85.5±1.03 | 83.8±1.08 | 84.2±1.07 | 81.7±1.13 |
| Off-Policy Distillation→On-Policy Distillation: gemma-4-E4B-it | 87.5±1.0 | 87.3±0.98 | 86.1±1.01 | 86.1±1.01 | 86.2±1.01 |
| Off-Policy Distillation→Off-Policy Distillation: gemma-4-E4B-it | 87.5±1.0 | 87.2±0.98 | 86.4±1.01 | 87.5±0.97 | 86.2±1.01 |

(p.25, Table 17)。表の注: 網掛けは適応前に対する相対誤り増加 Δ/(100−Ø)、下線は適応前 baseline と有意差なし。いずれもセル単位では読み取れないため転記しない。

in-domain RLVR による適応は AIDA 精度を 2.0〜5.8 点下げる（上表: 87.5→85.5 / 83.8 / 84.2 / 81.7）一方、両蒸留は損失を最大 1.4 点に抑える（OPD の最大は 87.5→86.1 の 1.4）。蒸留はドメイン数が複数ある場合に安全な適応手段で、ターゲットで RLVR のスコアが高くても同様。付録では、全パラダイムが多少の源ドメイン精度を失い、RLVR は目標ドメインによって 2.0〜5.8 点を失い、両蒸留はどのケースも 1.4 点以内で 4 ドメイン中 3 ドメインで適応前チェックポイントと統計的に区別できず、pointwise reranker と direct selection はその中間にある、とされる。ターゲット教師データを最もよく活用するレシピは、そこへ最も特化するレシピでもある。

**6. オンポリシー性は差を説明するか（2×2 アブレーション）**(p.8, Table 6; p.8, Section 4.5): 軌跡の出どころ（教師 / 生徒）と KL 方向（順 / 逆）を交差させ、4B 生徒と教師を固定。true zero-shot ZESHEL の macro 正規化 accuracy:

| 軌跡の出どころ | 順 KL (β=0) | 逆 KL (β=1) |
|---|---|---|
| 教師 (λ=0) | 83.69 | 82.68 |
| 生徒 (λ=1) | 83.76 | 77.85 |

(p.8, Table 6)。左上は main の off-policy 蒸留、右下は main の OPD に当たる。

順 KL では生徒軌跡と教師軌跡はほぼ同じ accuracy。逆 KL では生徒軌跡は教師軌跡より悪い。したがって順 KL はどちらの軌跡でも accuracy を改善し、生徒軌跡でより大きく改善する。on-policy 性の効果は蒸留目的に依存し、標準の off-policy レシピの優位は教師生成軌跡だけに帰せられない。

**7. 学習ダイナミクス**(p.21〜23, Appendix L)。図 10〜13 は画像で形状のみ確認: ZELDA 検証分割と ZESHEL 各テストドメインからそれぞれ 250 メンションを無作為抽出し、学習中の各チェックポイントを評価する。
- 非推論パラダイム: reranking は即座に収束し以後は平坦（few-shot でも最初の 100 ステップ以内に最終 accuracy に達し 4 ドメインで維持）。direct selection は逆で、他のどのパラダイムよりはるかに低い所から始まり実行中ずっと上昇する（全スケール）。few-shot ドメインでは最弱の曲線のまま。
- 推論パラダイム: RLVR では trace 長が着実に短縮し、Pass@1 は基礎モデルの Pass@10 に近づく（サンプリング先鋭化の読みと整合）。両蒸留は学習が進むほど trace を伸ばす。2B の on-policy は退化し、補完あたり 3,000 トークンに達して Pass@1 が落ちる（脚注 12: 全語彙蒸留での予備再実行では安定性が改善した）。
- 定性（Figure 9: gemma-4-E4B-it の CoT 単語雲）: 学習初期は 3 パラダイムとも課題語彙（candidate, entity, context）で同じ。後期チェックポイントでは on-policy 生徒がためらい・後戻りのトークン（特に wait）に支配され、RLVR 生徒の後期 trace は課題自体の語彙を保つ。on-policy 生徒は自身の軌跡を教師が採点するため、より長い熟考へのドリフトが直接には罰されない。RLVR の二値報酬は長さに無関心だが、方策が集中するにつれて trace が短くなる。
- **GRPO at 0.6B**: 最小スケールでは GRPO が安定して学習せず（Figure 10e,f）、曲線は終始不安定で direct selection を下回り、ZESHEL で 48.25（Table 3）にとどまる。これは RLVR が、基礎モデルが十分な頻度で正解補完に到達し、Section 3.4 の pass-band フィルタが使える信号を出すことを必要とするという点と整合する。
- few-shot 適応: どのパラダイムでも適応は速く収束するが速度は異なる。reranking は最初のチェックポイントから平坦、推論レシピは最終 accuracy に達するまで数百ステップを要する（Figure 11）。

**8. 定性例**(p.23〜24, Appendix N): いずれも true zero-shot・4B で Qwen3-Reranker-4B と、off-policy 蒸留した gemma-4-E4B-it を比較（推論側は reranker の top-10 から選ぶ。gold が top-10 外のメンションは除外）。各例は自動定義したサブグループからの一様無作為抽出。
- **推論が reranker を修復する例**: reranker の top-1 が誤りで gold が rank-2、推論が回復した 531 メンション（7.9%）から。LEGO のメンション [zombies]、gold は Skeleton Drone。reranker は Mind Control Orb（0.0468）を Skeleton Drone（0.0464）より上位にした。推論側は 10 サンプル中、有効な候補に解析できた 7 つすべてで Skeleton Drone を選んだ。2 候補のスコア差は 0.0003 で、推論はスコアで表せない関係（一方は状態を引き起こし、他方がその状態である）で分けた。
- **推論が正しい reranker 予測を壊す例**: reranker が正しく、推論が 8/10 以上の多数で覆す 106 メンション（1.6%）から。STAR TREK のメンション [performers who were considered]、gold と reranker top-1 は Performers considered for Star Trek roles（0.961）、推論は Performers considered for DS9 roles（10/10 サンプル）。推論は、メンションを含む文書のタイトルをメンションの指示対象の証拠として扱い、10 サンプルすべてで確信を持って誤った。
- **両者が同じ誤りをする例**: 両システムが誤り、推論が多数派の答えにコミットし、gold が reranker の top-5 に入っている 413 メンション（6.2%）から。YUGIOH のメンション [the next Rank]、gold は Yu-Gi-Oh! ZEXAL-Rank 041（reranker rank 4、0.514）。両者とも Rank（0.973。推論は有効 9 サンプル中 8）を答え、残る 1 つは Rank 041 と答えた。「Rank」はこのコーパスでは漫画の章を指す語で、推論は gold を明示的に検討したうえでゲーム機構の読みを選んで棄却した。共有誤りの 43.0% で gold が reranker の rank 2 にあり、gold が隠れているのではなく、一般的な実体が特定の実体の妥当な読みになるメンションである。10 サンプルのうち 1 つは Rank 041 と答えており、正しい読みが推論のサンプル分布に入っていながら多数決で捨てられた。これは pass@k と多数決の差と整合する。

### 制約・限界・失敗ケース

論文自身が認める限界(p.9〜10, Limitations):
- **規模とモデル範囲**: 0.6〜4B の 2 ファミリー（[[wiki/concepts/qwen3|Qwen3]] と Gemma-4）、26〜31B の教師からの蒸留。推奨はこの範囲に固有で、8B 以上の生徒、別の LLM ベース reranker、未検証アーキテクチャで順序が保たれるかは言えない。ただし選んだスケールは典型的な reranker のサイズに沿っており、より大きなサイズは主に生成パラダイムに限られる。
- **ベンチマークとシフト**: 英語のみ。ドメインシフトは ZESHEL の Wikia ドメインで具現化されるが、これらは小さな自己完結 KB を持つ架空世界で、シフトの一種類にすぎない。他の性質のシフトに結論が移るかは未解決。ドメインとタスクの両方をずらす生物医学略語の結果は、パラダイムの順序が移ることを示唆する。
- **学習設計空間の被覆**: 主比較は 2 つの GKD 端点と 2×2 アブレーションで、中間設定は未探索。RLVR は GRPO のみで、全実行は全パラメータ微調整ではなく LoRA。ハイパラはパラダイム間の比較可能性のため固定し、パラダイムごとに調整していないので、各パラダイムに等しく有利ではない可能性がある。
- **統計的範囲**: 各構成は単一の学習実行に対応し、シード・データ順序の分散は定量化されていない。ただし主張は 3 つのモデルサイズ、2 つのモデルファミリー、独立ドメインで再現する順序であり、個々の実行間の差ではない、とする。全グリッドの複数シード再現は学習計算量を数倍にする。

観察された失敗・注意点:
- RLVR は 0.6B で不安定（ZESHEL 48.25、direct selection の 60.76 を下回る）。
- 2B の on-policy 蒸留は trace が補完あたり 3,000 トークンに達して退化する（Appendix L）。
- 推論が文書タイトルを過信して正しい reranker 予測を壊す（Appendix N）。
- 候補の recall が上限になる: ZESHEL の BM25 候補 recall は 68%、GLADIS の shortlist は Acc@10 が 4B で 83.7%・0.6B で 62.0%(p.17)。
- GLADIS では LELA w/ Qwen3-4B が最良の学習済み 4B と同等で、教師が上（ED 学習では高度に専門的な in-domain 知識が補えない）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| ZELDA 平均 accuracy | 81.0 | 4B pointwise reranker（TTS 系最高は RLVR 80.5） | (p.6, Table 2) |
| ZELDA 平均 accuracy | 80.0 | LELA w/ gemma-4-26B-A4B（教師） | (p.6, Table 2) |
| ZESHEL Macro Acc.（true zero-shot） | 83.69 | 4B off-policy 蒸留（gemma-4-E4B-it） | (p.7, Table 3) |
| ZESHEL Macro Acc.（true zero-shot） | 84.93 | LELA w/ gemma-4-26B-A4B-it（教師） | (p.7, Table 3) |
| ZESHEL Macro Acc.（true zero-shot） | 77.64 | Qwen3-Reranker-4B | (p.7, Table 3) |
| ZESHEL Macro Acc.（true zero-shot） | 12.67 / 32.08 / 67.78 | LELA w/ Qwen3-0.6B / 1.7B / 4B（プロンプトのみ） | (p.7, Table 3) |
| ZESHEL Macro Acc.（true zero-shot） | 48.25 | Qwen3-0.6B RLVR（direct selection は 60.76） | (p.7, Table 3) |
| ZESHEL Macro Acc.（few-shot） | 85.92 | gemma-4-E4B-it Off-Policy→RLVR | (p.8, Table 4) |
| ZESHEL Macro Acc.（few-shot） | 84.90 / 84.22 | gemma-4-E4B-it Off-Policy→Off-Policy / →OPD | (p.8, Table 4) |
| ZESHEL Macro Acc.（few-shot） | 83.77 | Qwen3-Reranker-4B（適応後） | (p.8, Table 4) |
| ZESHEL Macro Acc.（few-shot） | 87.86 | LELA w/ gemma-4-31B-it | (p.19, Table 13) |
| GLADIS Acc. | 53.35 | gemma-4-E4B-it off-policy 蒸留 | (p.20, Table 15) |
| GLADIS Acc. | 53.51 / 65.74 | LELA w/ Qwen3-4B / gemma-4-26B-A4B-it | (p.20, Table 15) |
| Repairs / Breaks (%) | 9.2 / 3.2 | true zero-shot・4B | (p.8, Table 5) |
| Repairs / Breaks (%) | 2.9 / 3.0 | classical・4B | (p.8, Table 5) |
| 標準化後の不一致率 | 12.40% → 5.40% | true zero-shot を classical の margin 分布に再重み付け | (p.7, Section 4.5) |
| margin ルーティング上限利得 | 最大 1.1 点（true zero-shot で 0.29 点） | test 最適化しきい値 | (p.7, Section 4.5) |
| 4B off-policy 蒸留 − reranker | MC +8.7、LO +4.0、他 最大 +1.2（点） | ZESHEL カテゴリ別 | (p.7, Section 4.5; p.19, Table 14) |
| 順 KL × 生徒軌跡 / 逆 KL × 生徒軌跡 | 83.76 / 77.85 | 4B・true zero-shot | (p.8, Table 6) |
| AIDA 忘却（RLVR） | 2.0〜5.8 点低下 | few-shot 適応後 | (p.8, Section 4.5; p.25, Table 17) |
| AIDA 忘却（蒸留 2 種） | 最大 1.4 点低下 | few-shot 適応後 | (p.8, Section 4.5; p.25, Table 17) |
| 学習計算量 | 1.27×10¹⁸ FLOPs / 44M tokens | Qwen3-4B off-policy 蒸留（教師・生成込み） | (p.16, Table 10) |
| 学習計算量 | 4.89×10¹⁸ FLOPs / 183M tokens | Qwen3-4B GRPO | (p.16, Table 10) |
| 学習計算量 | 8.00×10¹⁸ FLOPs / 235M tokens | gemma-4-E4B-it GRPO | (p.16, Table 10) |
| ZESHEL Acc@10 上限（0.6B） | 62.27 → 94.75（+32.48） | Wikipedia FT による reranker | (p.17, Table 11b) |
| ZESHEL Acc@10 上限（4B） | 94.90 → 98.25（+3.35） | 同上 | (p.17, Table 11b) |
| Appendix N の割合 | 修復 7.9%（531）、破壊 1.6%（106）、共有誤り 6.2%（413） | 4B・true zero-shot | (p.24, Appendix N) |

## 未収録数値と理由

- 参考文献の年号・ページ番号・arXiv 番号・謝辞の助成番号（2026-AD011017960 など）: 研究内容ではない。
- Figure 3（accuracy 対モデルサイズ・推論 FLOPs）、Figure 4（margin 別不一致率・accuracy 差・メンション分布）、Figure 5/8（Pass@k / Maj@k）、Figure 7、Figure 10〜13（学習曲線・trace 長・Pass@1/Pass@10 の推移）のグラフ内の値: 図には数値ラベルがなく、主結果は Table 2〜4・12〜17 と本文に数値があるため、図の個別点は読み取りに依存する値になり転記しない。図の形状と軸ラベル（Figure 3 の推論 TFLOPs/mention 軸は 2〜100 の対数軸、x 軸のサイズは 0.6B / 1.7B/2B / 4B）に限って記述した。
- Table 2・4・17 の太字・下線・網掛け（有意性・相対誤り削減）: セル単位の判別が画像解像度で信頼できないため、位置は転記していない。位置情報が必要なら (p.6; p.8; p.25) の原本を参照。
- Appendix B 数式（Eq.4〜12）の係数や記号: 定義はすべて本文中の文章で記述した。
- Figure 9 の単語雲の個々の単語の頻度: 画像のみ。
- (p.1) の各種 URL に含まれる数字: 研究結果ではない。
- 「0.64B」(p.9 Limitations): OCR が「0.6–4B」の en ダッシュを落とした誤読。原本は 0.6–4B（直読で確認）で、本文には「0.6〜4B」と記載済み。

## What it changes in the wiki

- ED／entity linking の小型モデル向け実装指針（reranker + TTS 蒸留）の新しい根拠。classical は reranker で足り、shift 下では off-policy 蒸留（SFT）が有効で、少量の in-domain データがあれば RLVR を重ねる、という使い分け。
- 「SFT は記憶し、RL は汎化する」という通説への反証事例（ED・0.6〜4B・LoRA の範囲）を concepts（RLVR／蒸留）の Critiques に追加する候補。
- 蒸留レシピの要点: forward KL × teacher 軌跡 ≒ SFT が逆 KL × 生徒軌跡（OPD）に勝った。OPD は trace 長の暴走（2B で 3,000 トークン、wait の増加）が起きうる。
- RLVR の限界: 小型（0.6B）では pass-band が成立せず不安定、few-shot では天井を越えるが catastrophic forgetting が大きい（AIDA −2.0〜−5.8）。
- test-time scaling の多数決は RLVR 後には効かず（サンプリング先鋭化）、蒸留後には効く。
- 「reranker の margin（不確実性）で推論を呼び出す」ルーティングの上限評価（最大 1.1 点）。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/entity-linking]] — ED は Entity Linking の下位課題
- [[wiki/concepts/knowledge-distillation]] / [[wiki/concepts/on-policy-distillation]] / [[wiki/concepts/self-distillation]] — 蒸留レシピ（GKD・順/逆 KL）
- [[wiki/concepts/grpo]] — RLVR の実装（GRPO）
- [[wiki/concepts/test-time-scaling]] — TTS 選択（多数決）
- [[wiki/concepts/lora]] — 全学習が LoRA（r=128）
- [[wiki/concepts/reinforcement-learning-verifiable-rewards]] / [[wiki/concepts/supervised-fine-tuning]] / [[wiki/concepts/kl-divergence]] / [[wiki/concepts/catastrophic-forgetting]]
- [[wiki/sources/think-before-you-link-rarity-reasoning-and-retrieval-in-multilingual-entity-linking]] — 関連する entity linking 論文
- [[wiki/concepts/qwen3]] / [[wiki/concepts/vllm]]

> Full text: [[raw/papers/When_Does_Reasoning_Help_Entity_Disambiguation_Small_LLMs_In_Domain_and_Under_Shift]]
