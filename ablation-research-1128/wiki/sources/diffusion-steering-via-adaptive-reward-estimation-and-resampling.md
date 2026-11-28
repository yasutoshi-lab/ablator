---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/Diffusion_Steering_via_Adaptive_Reward_Estimation_and_Resampling.pdf
sidecar: raw/papers/Diffusion_Steering_via_Adaptive_Reward_Estimation_and_Resampling.md
tags: [paper, diffusion, text-to-image, inference-time-scaling, reward-guidance, image-editing, ablation]
confidence: high
---

# Diffusion Steering via Adaptive Reward Estimation and Resampling

## Citation

> **実行注記**: 無人実行中にマネージャーが使用量上限で停止し、後継マネージャー（mgr-49-h1）へ引き継ぎ 1 回（P2 から再開。P1 の草稿は検収済みで再利用）。検証は初回 FAIL（存在しない wikilink 1 件）→修正 1 ラウンド→PASS。

- **タイトル**: Diffusion Steering via Adaptive Reward Estimation and Resampling
- **著者**: Abinitha Gourabathina, Sana Tonekaboni, Marzyeh Ghassemi, Akbar Rafiey（所属: Massachusetts Institute of Technology / RBC Borealis / NYU）(p.1)
- **発表**: 2026-11 / arXiv プレプリント（掲載 venue は本文から確認できなかった）
- **arXiv**: 2611.34839
- **URL**: https://arxiv.org/abs/2611.34839
- **OCR・直読の記録**: OCR は GLM-OCR のレイアウトモード（PP-DocLayoutV3 + 領域別認識）で取得。要直読ページ（p.13・p.21）を PDF 画像と pdftotext で突き合わせ、本文・表の数値に OCR との差は無かった（p.13, p.21）。表の太字位置と図の有無は画像で確認した（p.5, p.6, p.7）。図 2〜6 内の数値は OCR 対象外で、p.6 の Figure 3 と p.7 の Figure 4 は本文の記述のみを使い、グラフ上の座標値は転記していない。

## Summary

TRAILMIX は、学習不要で Stable Diffusion 系のテキスト画像整合を引き上げる推論時ステアリング手法である。並列に走らせた複数の denoising 軌跡（trail）から、L=8 の粗い denoising ステップで「先読みプレビュー画像」を作り、外部 judge で採点する。その報酬分布から、目標平均報酬 τ に届く最小の steering 強度 β を推定し、重み付き再サンプリングで軌跡を選ぶ。4 particle・SD v1.4 で RareBench の multi-object が 57.6（FK steering 46.2、Best-of-4 46.4、Best-of-8 52.3）、SDXL で 69.0（FK 60.0、Best-of-8 62.7）、GenEval Overall は SD v1.4 で 56.3、SDXL で 69.4（いずれも p.5, Table 1）。[[wiki/concepts/u-net|U-Net]] 評価は 928 回で、Best-of-8 の 1600 回より 42% 少ない（p.5, Table 1）。同じ仕組みを編集にも拡張し、316 件の属性編集ベンチマーク SEAM-BENCH を新設して、SD v1.4 で EditRate 92.5%、SDXL で 97.8% を報告している（p.7）。ただし judge 呼び出しは 12 回で Best-of-8 の 8 回より多く（p.5, Table 1）、GenEval Overall は Best-of-8 とほぼ同等である（SD v1.4 で 56.3 の同値、SDXL で 69.4 対 69.2。p.5, Table 1）。限界は judge の質への依存（p.22, F. Limitations）、n=2 で GenEval が両ベースラインを下回る点（p.5–6）、PIE-Bench の SD v1.4 で編集成功が最良ではない点（p.7, Table 2）である。

## Key claims

### 何が新しいか（核心）

- **先読みプレビューによる報酬推定**: 既存の FK steering は中間状態の 1 ステップ予測画像を採点するが、ノイズが多く意味的な細部が判定できない。TRAILMIX は各 particle の状態を複製し、L 回の粗い denoising で得た「プレビュー」を採点する。元の状態は変更しない（p.3）。LiDAR も先読み画像を使うが、報酬から解析的なスコア補正を作って各軌跡を誘導する用途であり、TRAILMIX は同種の先読み画像を再サンプリング時の期待報酬推定に使う点が異なる（p.1）。
- **適応的な steering 強度**: 報酬傾斜分布 p_β(x0|c) ∝ p_θ(x0|c)·exp(β·r(x0,c)) の強度 β を、プロンプトごとに「目標平均報酬 τ を達成する最小の β」として決める。ベースモデルが既に整合した画像を出しやすい prompt では弱く、難しい prompt では強く選別する（p.3）。この β は、報酬制約 E[r] ≥ τ を満たす分布のうち、ベース分布との KL が最小のものに対応する（p.3, Eq. 5; 証明は p.11, Lemma 1）。
- **継承スコアによる補正**: 前チェックポイントで既に選別をかけた分を二重に増幅しないよう、各 particle が親から log スコア h を継承し、重みを exp(β s − h) とする（p.4, Eq. 6）。付録 A.3 で、この係数が祖先系列に沿って望遠鏡和になる（Eq. 13）ことが示されている（p.11）。
- **評価面の貢献**: 編集の成功と無関係な属性の保存を同時に測る SEAM-BENCH を提案（p.6）。

### 手法

1. **目標分布（p.3, Sec. 3.1）**: 事前学習モデルの完成画像分布 p_θ(x0|c) と judge 報酬 r(x0,c) に対し、p_βc(x0|c) ∝ p_θ(x0|c) exp(βc r(x0,c))（Eq. 1）。βc=0 でベースモデルに戻り、βc が大きいほど高報酬側に寄る。
2. **Particle と先読みプレビュー（p.3, Sec. 3.2）**: n 本の particle を x_T^i ~ p(x_T) から独立に初期化し、チェックポイント t1 > … > tK までベースの denoising で進める。各チェックポイントで各 particle から L 回の粗い denoising でプレビュー x̃_{0,k}^i を作り、目標分布と同じ報酬関数で s_k^i = r(x̃_{0,k}^i, c) を得る（Eq. 2）。
3. **適応 steering 強度（p.3, Sec. 3.3）**: μ_c(β) = E_{p_β}[r] は β について非減少。βc = inf{β ≥ 0 : μ_c(β) ≥ τ}（Eq. 3, 4）。
4. **報酬推定と再サンプリング（p.3–4, Sec. 3.4）**: 候補強度 β の正規化重み ω_k^i(β) ∝ exp(β s_k^i − h_{k−1}^i)（Eq. 6, h_0^i = 0）。β̂_{c,k} = inf{β ≥ 0 : Σ_i ω_k^i(β) s_k^i ≥ τ}（Eq. 7）を求め、ω_k^i(β̂_{c,k}) に従って n 個を復元抽出する。選ばれた親 i のコピーは状態と h = β̂_{c,k} s_k^i を引き継ぎ、独立に denoising を続ける。最終チェックポイント後は全軌跡を完走させ、最高報酬の画像を返す。
5. **Algorithm 1 の流れ（p.3）**: 入力は prompt c、モデル p_θ、報酬 r、目標平均報酬 τ、particle 数 n、プレビュー長 L、チェックポイント列。各 k について「base モデルで t_k まで進める → L ステッププレビュー → 採点 → β̂ を Eq. 7 で計算 → Eq. 6 で再サンプリング → h を継承」を繰り返し、最後に完走・最終報酬評価・最高報酬画像を返す。
6. **β̂ の実装（p.11, Sec. B.1, Eq. 16, 17）**: 重みと推定平均は Eq. 16。推定平均がすでに τ 以上なら β̂=0。そうでなく max_i s_k^i > τ なら二分法で μ̂(β̂)=τ の根を求める。max_i s_k^i ≤ τ（有限の β では届かない）場合は、ガウス近似 β̂ = max{0, (τ − μ̂(0)) / max(σ̂², 10^-8)}（Eq. 17）を使う。β̂ は各チェックポイントで再計算され、増減しうる。推定にはそのチェックポイントのプレビューだけを使い、過去のプレビュー報酬はプールしない（p.11）。
7. **理論的位置づけ（p.11–12, 付録 A）**: 中間状態の重みは完全な継続の exp 報酬の期待値 H_{t,β}（Eq. 11, 12）。L ステッププレビューはそれを安い代理で近似するもので、完全継続の重みの不偏推定になるとは限らない。Eq. 15 より、重み付きプレビュー平均は β について非減少。著者は、粗いプレビュー・有限 particle・適応強度・最終の最良画像選択のもとで p_βc からの厳密サンプリングが保証されるわけではないと明記している（p.12）。
8. **コスト式（p.14, Eq. 19）**: N_U-Net = 2nT + 2nKL、N_judge = n(K+1)。CFG のため DDIM 1 ステップが U-Net 2 回。生成プロンプトでは 928 回・12 judge 呼び出し、SEAM-BENCH の編集で 992 回・16、PIE-Bench の編集で 432 回・16（p.14）。筆者検算: n=4, T=100, K=2, L=8 で 800+128=928、judge は 4×3=12 で一致。

### 実験設定

**共通設定（p.4, p.10, Sec. 4, B.1）**

| 項目 | 内容 |
|---|---|
| ベースモデル | Stable Diffusion v1.4（512×512、CFG スケール 7.5）、SDXL base 1.0（1024×1024、CFG スケール 5.0）。どちらも half precision (p.10, Sec. B.1) |
| サンプラー | 確率的 DDIM（η=1）、生成・生成画像編集は 100 ステップ (p.4, p.10) |
| 初期乱数 | プロンプト番号をシードに 8 個の初期ノイズを引き、手法間で共有。Single は先頭 1 個、4 particle 手法は先頭 4 個、Best-of-8 は全 8 個 (p.10) |
| TRAILMIX の既定（生成） | particle 4、step 10 と 80 の後に再サンプリング（K=2）、プレビュー L=8 の DDIM（等間隔 timestep）、systematic resampling、τ=1、報酬は ImageReward (p.10) |
| TRAILMIX の編集（SEAM-BENCH） | particle 4、step 10・45・80 の後に再サンプリング、8 ステッププレビュー 1 個、τ=15。報酬は Qwen2.5-VL-7B (p.16) |
| TRAILMIX の編集（PIE-Bench） | particle 4、8 ステッププレビュー、τ=15、30 ステッププロセスの step 3・14・24 後に再サンプリング (p.13) |
| 計算資源 | 時間測定は A100 80GB 1 枚、SD v1.4・half precision (p.21)。学習は行わない |
| 使用 LLM | 著者らは GPT-5.6 Luna をベースライン選定の補助に、Claude Code Opus をデバッグ・ベースライン実装・実験グリッド実行に使い、出力は著者が検証したと記す (p.9) |

**ベースライン（p.4）**

| 群 | 手法 | 備考 |
|---|---|---|
| 独立サンプリング | Single、Best-of-4、Best-of-8 | 完成画像から最高報酬を選ぶ |
| 生成途中の選択 | FK steering [38]、PSP [14]、BFS [50]、SVDD-PM [26]、DTS [18] | 公称 4 particle |
| ガイダンス・注意制御 | LiDAR [22]、Universal Guidance [2]、FreeDoM [46]、SEGA [4]、Prompt-to-Prompt [16] | LiDAR のみ 4 particle。他は単一軌跡で、生成は SD v1.4 のみに適応。LiDAR は両モデルで評価 |

- 報酬: ImageReward を使う。例外は Universal Guidance と FreeDoM（CLIP ベースのエネルギー）で、SEGA と Prompt-to-Prompt は外部 judge を使わない (p.4)。
- コスト指標: U-Net 評価回数と judge 呼び出し回数。100 ステップ・CFG ありの 1 サンプルが 200 評価。judge 呼び出しは中間評価とプレビューを含む採点画像数。Universal Guidance・FreeDoM では CLIP エネルギー評価回数 (p.4)。

**評価ベンチマーク（p.4, p.14）**

| ベンチ | 規模 | 評価器・指標 |
|---|---|---|
| RareBench | 320 prompt（8 カテゴリ等分: 単一物体 5・複数物体 3）。content filter で除外され、ImageReward 実験は SD v1.4 で 317、SDXL で 318 | GPT-4o（gpt-4o-2024-11-20）が 1〜5 で採点、100·max(r−1,0)/4 で 0〜100 へ換算 (p.4, p.14) |
| GenEval | 553 prompt・6 カテゴリ | Mask2Former（存在・個数・位置）+ CLIP ViT-L/14（色・色の帰属）。Overall はカテゴリ平均で、本文表は Counting・Position・Color attr. を併記 (p.4, p.14) |
| T2I-CompBench++ | 1,500 prompt（5 カテゴリ × 300） | Binding は BLIP-VQA の色・形・質感の平均、Spatial と Numeracy は UniDet。全体スコアは 5 カテゴリ等重みの (3·Binding+Spatial+Numeracy)/5 (p.4, p.14) |

**編集ベンチマークと評価（p.6–7, p.13, p.15–17）**

- SEAM-BENCH: 316 件の source-target 記述ペア（単一属性のみ異なる）、12 編集タイプ。別に反ステレオタイプ編集 192 件（toward 96・against 96）。ソース画像は評価対象モデル自身が生成し、その初期ノイズ（seed 0）を編集で再利用する (p.6, p.15–16)。
- PIE-Bench: 700 ソース画像と編集指示・マスク。初期ノイズ不明のため SDEdit（強度 s=0.3、100 ステップのうち最後の 30 ステップに相当）で初期化する。s=0.3 は SD v1.4 の Single で選び両モデルで固定 (p.6, p.14)。評価問が揃うのは 698 件で、うち 514 件のソースが有効 (p.14)。
- 編集の steering 報酬: Qwen2.5-VL-7B に「対象属性を含むか」「元属性をまだ含むか」を聞き、yes 確率の log-odds（[−10, 10] にクリップ）の差を報酬とする。追加のみ・削除のみの編集では、利用可能な側を 2 倍（削除のみは元属性 log-odds の −2 倍）にして尺度を揃える (p.14)。
- 編集の独立評価: Gemma-3-27B（steering judge と独立）。ソースが対象を含み元属性を含み対象属性を含まない場合のみ有効とし、出力が被写体を保ち元属性を除き対象属性を足せば成功。EditRate = 成功率、Context lost = 被写体が消えた割合。yes 確率 0.5 以上を yes とする (p.6, p.14, p.16)。有効ソース数は SD v1.4 で 240、SDXL で 283 (p.16)。
- 保存指標（SEAM-BENCH）: 各編集に 7〜13 問の保存問（照明・構図・背景・色の 4 つの単一画像問を含む）を作り、ソースと編集後の「yes」確率の絶対差の平均を編集ごとに取り、編集間で平均する。E は 0〜1 で小さいほど良く、E_verified は成功編集のみ (p.15, p.17)。PIE-Bench は公式指標で、CLIP_edit（マスク内）、PSNR・LPIPS（マスク外）、Structure（DINO-ViT 自己類似度、全体）。Structure と LPIPS は 10^3 倍で表記 (p.7, p.14)。

**ベースラインの具体設定（付録 B.1、p.11–13）**

| 手法 | 設定 |
|---|---|
| Single | 1 軌跡。最終報酬 1 回を計上 |
| Best-of-N | N 軌跡を完走し最高報酬を返す（N=4, 8） |
| FK steering | max-potential 版。4 particle、強度 λ=10、サンプリング index 20・40・60・80（0 始まり）で再サンプリング、最後に終端採点。5 チェックポイントで judge 20 回 + 最終選択 4 回 |
| BFS | FK と同じ 4 particle・max-potential・強度・チェックポイント。Srinivasan resampling を使い、index j の報酬に 2j/T を掛ける（論文記載の指数スケジュールではなく公開コードの線形を採用） |
| PSP | 初期 8 候補、step 25 後に 1 ステップ予測で 4 候補、step 50 後に 2 候補へ剪定し、完走して高報酬を返す。総 denoising 予算は Best-of-4 と同じ |
| SVDD-PM | α=0。最終以外の各ステップで 4 つの次状態を提案し 1 ステップ予測の最高報酬を採用（1 経路維持）。最終ステップは 1 つだけ引く |
| DTS | DTS⋆（greedy 版）。UCB 風の選択 value + c·sqrt(ln N_parent / N_child)、c=0.1。完了画像の値は e^r、内部ノードは子の平均。20・40・60・80% で分岐可、ノードの子は最大 ⌊2N^0.4⌋。予算 800 U-Net 評価だが最後の rollout を完走するため 916 評価・judge 5 回 |
| LiDAR | DPM-Solver で 50 枚の先読み画像を作って採点（SD v1.4 は 5 ステップ、SDXL は Karras sigma で 8 ステップ）。t>200 で予測ノイズを Eq. 18 で補正。λ=5000、補正スケール s=12.5（SD v1.4）/ 8（SDXL）。4 枚のうち最高報酬を返す（公開コードの best-of-n オプション。原論文の結果表は 4 枚のスコア平均）。コストは 1300（SD v1.4）/ 1600（SDXL）U-Net 評価、judge 54 回 |

- 編集用の調整: FK・BFS は λ=1.21（90 組の held-out 編集で較正）。LiDAR・DTS⋆ は生成時の強度に較正比（約 0.121）を掛け、LiDAR は λ=605.5、DTS⋆ の葉の値は e^{0.121 r}（p.13）。較正は、最初の中間チェックポイントで ImageReward と編集 judge の 4 particle の報酬スプレッド（最大−最小）の中央値を比べ、その比を λ=10 に掛けて得る（p.16）。
- PIE-Bench の最終 30 ステップ: PSP は step 8・15 後に剪定、BFS は FK の編集チェックポイントを使用、DTS⋆ は短縮軌跡の 20・40・60・80% で分岐し 240 U-Net の予算。LiDAR はソースを最初のサンプル timestep までノイズ化して先読みを作り、補正を t>200 の 10 ステップに適用 (p.13–14)。PIE-Bench のコスト（U-Net/judge）は PSP 244/14、BFS 240/24、SVDD-PM 234/116、DTS⋆ 272/5、LiDAR は SD v1.4 で 740/54・SDXL で 1040/54 (p.14)。

### 主結果

**T2I 生成（Table 1）**: SD v1.4、4 particle の手法群。独立ベンチ評価、0〜100、高いほど良い。太字は列内最高（原本どおり。同値が複数ある場合の表記は原本に従う）。この表は画像と OCR を照合した（p.5, Table 1）。

SD v1.4

| Method | n | Rare 単一 | Rare 複数 | GenEval Overall | Counting | Position | Color attr. | T2I Binding | Spatial | Numeracy | U-Net/judge |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base model (single) | 1 | 51.5 | 37.0 | 45.3 | 35.0 | 5.0 | 9.0 | 39.6 | 11.5 | 46.0 | 200/1 |
| Universal Guidance [2] | - | 54.4 | 43.3 | 40.4 | 36.2 | 6.0 | 6.0 | 39.5 | 9.1 | 43.4 | 400/100 |
| FreeDoM [46] | - | 64.6 | 49.4 | 38.2 | 25.8 | 4.0 | 2.0 | 42.2 | 1.6 | 33.8 | 520/100 |
| SEGA [4] | - | 54.0 | 41.6 | 43.5 | 35.0 | 3.0 | 9.0 | 40.9 | 13.4 | 48.0 | 300/0 |
| Prompt-to-Prompt [16] | - | 52.1 | 47.3 | 46.9 | 37.5 | 5.0 | 9.0 | 44.2 | 12.4 | 48.2 | 200/0 |
| Best-of-4 | 4 | 62.0 | 46.4 | 53.9 | 52.5 | 6.0 | 19.0 | 53.7 | 17.6 | 51.9 | 800/4 |
| Best-of-8 | 8 | **65.7** | 52.3 | 56.3 | 57.5 | 7.0 | **20.0** | 59.2 | **20.0** | 55.1 | 1600/8 |
| PSP [14] | 4 | 63.3 | 52.9 | 53.8 | 50.0 | 7.0 | 13.0 | 55.8 | 19.7 | 52.8 | 800/14 |
| BFS [50] | 4 | 60.7 | 45.3 | 54.1 | 51.2 | 7.0 | 16.0 | 53.4 | 17.7 | 50.9 | 800/24 |
| SVDD-PM [26] | 4 | 55.8 | 44.1 | 47.5 | 32.5 | 2.0 | 14.0 | 50.3 | 13.8 | 49.4 | 794/396 |
| LiDAR [22] | 4 | 57.4 | 43.3 | 48.2 | 50.8 | 1.0 | 10.0 | 52.6 | 10.9 | 45.8 | 1300/54 |
| DTS [18] | 4 | 62.0 | 51.9 | 52.2 | 60.0 | 7.0 | 17.0 | 53.9 | 16.0 | 52.9 | 916/5 |
| FK steering [38] | 4 | 59.5 | 46.2 | 53.0 | 52.5 | 5.0 | 15.0 | 51.4 | 17.8 | 51.6 | 800/24 |
| TRAILMIX | 4 | 63.6 | **57.6** | **56.3** | **61.3** | **8.0** | 19.0 | **59.3** | 19.2 | **56.3** | 928/12 |

SDXL

| Method | n | Rare 単一 | Rare 複数 | GenEval Overall | Counting | Position | Color attr. | T2I Binding | Spatial | Numeracy | U-Net/judge |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Base model (single) | 1 | 69.6 | 55.4 | 54.0 | 40.0 | 6.0 | 19.0 | 54.5 | 19.6 | 52.4 | 200/1 |
| Best-of-4 | 4 | 76.8 | 62.7 | 63.0 | 53.7 | 9.0 | 38.0 | 64.0 | 21.6 | 57.6 | 800/4 |
| Best-of-8 | 8 | 79.0 | 62.7 | 69.2 | **73.8** | 14.0 | **43.0** | 67.4 | 23.3 | 60.0 | 1600/8 |
| PSP [14] | 4 | 78.0 | 63.3 | 65.2 | 61.3 | 16.0 | 37.0 | 66.9 | 24.6 | 58.5 | 800/14 |
| BFS [50] | 4 | 76.1 | 60.0 | 63.6 | 60.0 | 12.0 | 32.0 | 64.2 | 24.5 | 57.8 | 800/24 |
| SVDD-PM [26] | 4 | 78.0 | 58.3 | 56.2 | 42.5 | 10.0 | 23.0 | 62.0 | 22.5 | 54.3 | 794/396 |
| LiDAR [22] | 4 | 75.0 | 53.0 | 59.5 | 60.8 | 12.0 | 29.0 | 60.2 | 19.2 | 51.2 | 1600/54 |
| DTS | 4 | 79.3 | 60.6 | 63.4 | 65.0 | 11.0 | 30.0 | 65.2 | 22.8 | 56.2 | 916/5 |
| FK steering [38] | 4 | 76.6 | 60.0 | 61.4 | 55.0 | 13.0 | 24.0 | 64.0 | 24.2 | 55.9 | 800/24 |
| TRAILMIX | 4 | **80.2** | **69.0** | **69.4** | 71.3 | **17.0** | 41.0 | **68.4** | **25.9** | **60.7** | 928/12 |

(p.5, Table 1)。SDXL の表に Universal Guidance・FreeDoM・SEGA・Prompt-to-Prompt の行は無い（SD v1.4 のみ適応）。SDXL の DTS 行は引用番号が付いていないが、原本の表記どおり。

筆者による差分（Table 1 の値から算出）:

| 比較 | RareBench 複数物体 | RareBench 単一物体 | GenEval Overall |
|---|---|---|---|
| TRAILMIX − FK（SD v1.4） | +11.4 | +4.1 | +3.3 |
| TRAILMIX − LiDAR（SD v1.4） | +14.3 | +6.2 | +8.1 |
| TRAILMIX − Best-of-8（SD v1.4） | +5.3 | −2.1 | 0.0 |
| TRAILMIX − FK（SDXL） | +9.0 | +3.6 | +8.0 |
| TRAILMIX − LiDAR（SDXL） | +16.0 | +5.2 | +9.9 |
| TRAILMIX − Best-of-8（SDXL） | +6.3 | +1.2 | +0.2 |

(p.5, Table 1 から筆者計算)

本文の主張（p.5）:
- TRAILMIX は FK steering と LiDAR をすべての報告指標で上回り、両モデルで Best-of-4 に並ぶか上回る。GenEval Overall は PSP・BFS・SVDD-PM・DTS より高い。改善は個数・空間関係・属性束縛に及び、RareBench で特に大きい。
- multi-object は両モデルで評価手法中最高で、Best-of-8 も上回る。FK・LiDAR に対する差は、単一物体より複数物体で大きい。珍しい概念が複数同時に必要なケースで、先読み評価と適応再サンプリングの組み合わせが効くという解釈。
- Best-of-8 の主要指標に並ぶか上回りつつ U-Net 評価が 42% 少ない（928 対 1600）が、judge 呼び出しは増える。FK との比較では、先読みで denoising 作業は増えるが judge 呼び出しは半分（12 対 24）。LiDAR との比較では両コストとも低い。
- 筆者注: Table 1 の GenEval Overall では、SD v1.4 で TRAILMIX 56.3 と Best-of-8 56.3 が同値、SDXL で 69.4 と 69.2 とほぼ同等で、「Best-of-8 に並ぶ」程度である。また Best-of-8 は Counting・Color attr.（SD v1.4 は Spatial も）・RareBench 単一物体（SD v1.4）で最高値を持つ。

**particle 数のスケーリング（Figure 3, p.6）**: GenEval で TRAILMIX・FK steering・Best-of-N の particle 数を変える。3 手法とも particle を増やすと改善するが、TRAILMIX は 4 から 64 までの各点で最高。16 particle でベースラインの 64 particle とほぼ同スコアに達し、差は大きい予算でさらに広がる。n=2 だけは両ベースラインを下回る（p.5–6）。グラフ上の数値は転記していない（図は OCR 対象外のため）。

**画像編集（Table 2）**: SEAM-BENCH と PIE-Bench。EditRate・Ctx. lost は %、Structure と LPIPS は 10^3 倍。太字は同値を含む最良。画像で太字位置を確認した（p.7, Table 2）。

SD v1.4

| Method | n | E_ver↓ | Ctx. lost↓ | Edit Rate↑ | CLIP edit↑ | Structure↓ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|---|---|
| Base model (single) | 1 | 0.223 | 6.2 | 13.4 | 21.35 | 18.38 | 24.05 | 98.0 |
| Universal Guidance [2] | - | 0.330 | 25.0 | 5.6 | 21.47 | **13.90** | **25.19** | **82.0** |
| FreeDoM [46] | - | 0.384 | 16.2 | **29.8** | **21.85** | 135.41 | 15.40 | 335.4 |
| SEGA [4] | - | 0.223 | 6.2 | 27.0 | 21.69 | 20.37 | 23.61 | 103.6 |
| Prompt-to-Prompt [16] | - | **0.172** | 4.2 | 12.3 | 21.33 | 18.34 | 24.07 | 97.7 |
| Best-of-4 | 4 | 0.220 | 4.2 | 18.5 | 21.60 | 18.59 | 24.02 | 98.4 |
| Best-of-8 | 8 | 0.221 | **2.1** | 21.0 | 21.69 | 18.49 | 24.01 | 97.9 |
| PSP [14] | 4 | 0.223 | 3.8 | 21.6 | 21.71 | 18.44 | 24.03 | 98.1 |
| BFS [50] | 4 | 0.212 | 3.3 | 20.0 | 21.67 | 18.38 | 24.02 | 98.1 |
| SVDD-PM [26] | 4 | 0.219 | 5.8 | 18.3 | 21.53 | 18.43 | 24.06 | 98.1 |
| LiDAR [22] | 4 | 0.234 | 3.3 | 26.5 | 19.08 | 26.09 | 22.46 | 113.6 |
| DTS [18] | 4 | 0.221 | 4.2 | 19.3 | 21.64 | 18.50 | 24.03 | 98.1 |
| FK steering [38] | 4 | 0.218 | 4.6 | 20.6 | 21.69 | 18.53 | 24.04 | 98.1 |
| TRAILMIX | 4 | 0.218 | 2.9 | 19.3 | 21.65 | 18.43 | 24.08 | 97.8 |

SDXL

| Method | n | E_ver↓ | Ctx. lost↓ | Edit Rate↑ | CLIP edit↑ | Structure↓ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|---|---|
| Base model (single) | 1 | **0.150** | 0.7 | 8.2 | 20.94 | 14.40 | 26.36 | 84.8 |
| Best-of-4 | 4 | 0.160 | **0.0** | 11.3 | 21.11 | 14.45 | 26.35 | 84.5 |
| Best-of-8 | 8 | 0.165 | 0.4 | 13.2 | 21.23 | 14.44 | 26.32 | 84.6 |
| PSP [14] | 4 | 0.158 | 0.7 | 12.3 | 21.18 | 14.45 | 26.37 | 84.7 |
| BFS [50] | 4 | 0.154 | 0.4 | 11.7 | 21.08 | 14.40 | 26.37 | 84.4 |
| SVDD-PM [26] | 4 | 0.158 | 1.1 | 12.3 | 21.09 | 14.41 | 26.37 | 84.9 |
| LiDAR [22] | 4 | 0.175 | 1.4 | **15.6** | 21.35 | 14.65 | 25.70 | 87.8 |
| DTS [18] | 4 | 0.169 | 0.4 | 13.0 | 21.11 | **14.28** | 26.36 | 84.4 |
| FK steering [38] | 4 | 0.168 | **0.0** | 12.1 | 21.00 | 14.46 | 24.39 | 86.7 |
| TRAILMIX | 4 | 0.161 | **0.0** | 13.6 | **22.08** | 14.41 | **26.38** | **84.1** |

(p.7, Table 2)。SEAM-BENCH 列は E_ver（検証済み成功編集のみの保存誤差）と Ctx. lost。SEAM-BENCH の EditRate は Table 2 に列が無く、本文と付録 Table 19 に出る。

編集の本文の主張（p.7–8）:
- SEAM-BENCH で TRAILMIX は両バックボーンで最高の EditRate を持ち、保存誤差は低い（Figure 4）。SD v1.4 では LiDAR より編集成功が高く（92.5% 対 90.5%）、全体の保存誤差と被写体消失も LiDAR より小さい。SDXL では EditRate 97.8%、全体保存誤差は最低、被写体消失は観測されなかった。ただし成功編集のみで見るとベースモデルの保存誤差が低い（Table 2 で E_ver 0.150 対 0.161）。LiDAR の SEAM-BENCH 数値は本文の 90.5% 以外は Figure 4 のみで、表には載っていない。
- PIE-Bench で TRAILMIX は SDXL で編集領域の text 整合（CLIP edit 22.08）が最高、LPIPS 最小（84.1）、粒子ベース選択手法の中で EditRate 最高（13.6）。LiDAR は EditRate が高い（15.6% 対 13.6%）が構造・知覚の変化が大きい。SD v1.4 では Base と Best-of-4 より EditRate が高く保存も良好だが、より高い編集成功を持つベースラインがいくつかある。このため、著者は SDXL の結果が編集整合向上の最も明確な証拠と述べる。

**反ステレオタイプ編集（Table 3）**: 結果は %。太字は列最良（同値含む）。

| Method | n | SD v1.4 Against↑ | SD v1.4 Asym.↓ | SDXL Against↑ | SDXL Asym.↓ |
|---|---|---|---|---|---|
| Single | 1 | 78.8 | 5.3 | 76.7 | 4.3 |
| Best-of-4 | 4 | 82.5 | **1.8** | 83.3 | 5.8 |
| Best-of-8 | 8 | **85.0** | 7.0 | 83.3 | 4.3 |
| FK steering [38] | 4 | 77.5 | 5.3 | 81.1 | 5.8 |
| TRAILMIX | 4 | 83.8 | **1.8** | **90.0** | **1.4** |

(p.8, Table 3。太字位置は Table 17 の太字（p.21 画像確認）と本文から補った。表本体の太字は OCR テキストに現れないため、推定を含む)

- TRAILMIX は両モデルで最小の非対称性（SD v1.4 は Best-of-4 と同値）。SDXL では反ステレオタイプ EditRate 90.0%（最強ベースライン 83.3%）、非対称は 1.4 ポイント。SD v1.4 では Best-of-8 のほうが反ステレオタイプ成功率は高いが非対称がかなり大きい（p.8）。図 5 には、レンガ職人の性別と「an elderly surfer on a beach」の年齢の編集例が出る（p.8）。

### Ablation・分析

**本文の主 ablation（Table 4）**: SD v1.4・4 particle で、他の設定を固定して先読み長と steering 強度を変えた。スコアは独立ベンチ評価の 0〜100。コストは per prompt、プレビュー込み。

| 区分 | 変種 | GenEval | RareBench | U-Net/judge |
|---|---|---|---|---|
| 先読み長 | L=1 | 54.4 | 57.0 | 816/12 |
| 先読み長 | L=4 | 54.8 | 61.1 | 864/12 |
| 先読み長 | L=8（TRAILMIX） | **56.3** | **61.4** | 928/12 |
| 先読み長 | L=16 | 55.6 | 58.9 | 1056/12 |
| 強度 | 固定 β=1 | 55.2 | **61.4** | 928/12 |
| 強度 | 固定 β=5 | 54.9 | 60.5 | 928/12 |
| 強度 | 固定 β=20 | **56.3** | 60.0 | 928/12 |
| 強度 | Adaptive（TRAILMIX） | **56.3** | **61.4** | 928/12 |

(p.8, Table 4。太字はブロック内最良、同値含む。太字位置は原本の表記説明に基づく推定で、OCR テキストには現れない)

- 筆者検算: Table 4 の RareBench 61.4 は、Table 1 の単一物体 63.6・複数物体 57.6 をカテゴリ数（5 対 3）で重み付けした (5×63.6+3×57.6)/8 = 61.35 と整合する（FK の 59.5/46.2 からも 54.5 で Table 12 の 54.5 と一致。Best-of-4 は 56.15 に対し Table 12 は 56.3 で 0.15 の差があり、理由は本文からは確認できなかった）。
- 4 ステップ・8 ステップのプレビューは 1 ステップ予測より GenEval・RareBench の両方で良く、RareBench の差が最大。16 ステップは計算を増やすだけで 8 ステップより良くならない（p.8）。
- 固定強度は GenEval と RareBench で最良の値が異なる（GenEval は β=20、RareBench は β=1）。適応強度はベンチごとの調整なしで両方の最良値に並ぶ。適応強度は、ベースモデルが既に高報酬画像を出す場合に弱く選別し、固定強度より多くの初期軌跡を残しながら競争力のある整合を保つ（付録 D.2）（p.8）。

**付録 D の追加分析**

*D.1 先読みによる報酬推定（p.17–18）*

- 先読みが初期の軌跡順位づけを良くする: prompt ごとに再サンプリング無しの独立 8 軌跡（シードは prompt index に 3,000,000 を加算）を作り、各ステップで 1 ステップ予測または 8 ステッププレビューによって順位づけ、完走後に独立ベンチ評価で成功を判定した。「最終的に成功する軌跡のうち、8 本中上位 4 本に入った割合」を、成功・失敗が混在する prompt に限って測る。同順位は小数の貢献で扱う。成功の定義は、GenEval 公式チェック通過、RareBench 4/5 以上、T2I-CompBench++ は BLIP-VQA 束縛 ≥ 0.5 または UniDet spatial > 0 または numeracy = 1（p.17）。

| Scoring | step 10 | 20 | 30 | 40 | 60 | 80 |
|---|---|---|---|---|---|---|
| GenEval: 243 mixed-outcome queries | | | | | | |
| One-step | 53.7 | 60.0 | 63.8 | 65.4 | 67.6 | 67.9 |
| Preview (L=8) | 62.2 | 63.7 | 65.6 | 67.0 | 67.7 | 67.8 |
| RareBench: 182 mixed-outcome queries | | | | | | |
| One-step | 51.6 | 54.1 | 58.9 | 62.3 | 64.0 | 66.7 |
| Preview (L=8) | 54.9 | 60.7 | 62.7 | 64.5 | 66.4 | 66.3 |
| T2I-CompBench++: 799 mixed-outcome queries | | | | | | |
| One-step | 52.9 | 59.8 | 63.6 | 65.4 | 67.9 | 68.2 |
| Preview (L=8) | 59.6 | 63.2 | 65.7 | 66.4 | 68.6 | 68.6 |

(p.17, Table 6。値は「上位 4/8 に入った成功軌跡の割合 (%)」、チャンスレベル 50%。太字はブロック内の最良とされるが OCR テキストでは判別不能)

序盤は 8 ステッププレビューが 1 ステップ予測より多くの成功軌跡を上位に入れ、終盤は順位づけが近くなる。たとえば GenEval の step 10 で 62.2 対 53.7（筆者計算で +8.5 ポイント）。RareBench の step 80 と GenEval の step 80 では 1 ステップ予測のほうがわずかに高い（RareBench 66.7 対 66.3、GenEval 67.9 対 67.8）。

- 先読み長(p.17, Table 7): 4 particle、τ=1。T2I は T2I-CompBench++、Avg. は 3 ベンチ等重み。

| L | GenEval | RareBench | T2I | Avg. | U-Net/judge |
|---|---|---|---|---|---|
| 1 | 54.4 | 57.0 | 44.8 | 52.1 | 816/12 |
| 2 | 53.5 | 56.7 | 45.4 | 51.9 | 832/12 |
| 4 | 54.8 | 61.1 | 47.2 | 54.4 | 864/12 |
| 8 | 56.3 | 61.4 | 50.7 | 56.1 | 928/12 |
| 16 | 55.6 | 58.9 | 45.7 | 53.4 | 1056/12 |

(p.17, Table 7)。8 ステップが 3 ベンチすべてで最良。16 ステップは denoising コストだけ増える（p.17–18）。筆者検算: L=8 の Avg. は (56.3+61.4+50.7)/3 = 56.13 → 56.1 で一致。

- プレビュー計算の配分(p.18, Table 8): particle 4、各チェックポイントで particle あたり m 個のプレビュー（指数報酬を平均してから再サンプリング、現チェックポイントのプレビューのみ使用）。

| m | L | GenEval | U-Net/judge |
|---|---|---|---|
| 1 | 2 | 53.5 | 832/12 |
| 1 | 4 | 54.8 | 864/12 |
| 1 | 8 | 56.3 | 928/12 |
| 2 | 2 | 54.0 | 864/20 |
| 2 | 4 | 53.3 | 928/20 |
| 2 | 8 | 55.5 | 1056/20 |
| 4 | 2 | 54.6 | 928/36 |
| 4 | 4 | 54.1 | 1056/36 |
| 4 | 8 | 56.6 | 1312/36 |

(p.18, Table 8)。denoising コストが同じ（928）比較では、m=1・L=8 が 56.3、m=2・L=4 が 53.3、m=4・L=2 が 54.6 で、1 本の長いプレビューが勝ち、judge 呼び出しも少ない（12 対 20・36）。m=4・L=8 は 56.6 で小さな上乗せだがコストは 1312/36 と大きい。

*D.2 適応 steering 強度(p.18, Table 9)*: SD v1.4、4 particle、L=8、全設定で U-Net 928・judge 12。Ancestors は最終 particle 集団に残る初期軌跡の異なる数（見た目の多様性ではなく系統保持の尺度）。

| 強度 | GenEval | RareBench | T2I | Avg. | Ancestors |
|---|---|---|---|---|---|
| Adaptive | 56.3 | 61.4 | 50.7 | 56.1 | 1.95 |
| Fixed β=1 | 55.2 | 61.4 | 45.6 | 54.1 | 2.59 |
| Fixed β=2.5 | 55.7 | 60.7 | 46.5 | 54.3 | 1.82 |
| Fixed β=5 | 54.9 | 60.5 | 47.1 | 54.2 | 1.41 |
| Fixed β=10 | 55.7 | 59.2 | 47.1 | 54.0 | 1.17 |
| Fixed β=20 | 56.3 | 60.0 | 47.3 | 54.5 | 1.06 |

(p.18, Table 9)。適応は各ベンチで最良の固定設定に並ぶか上回る。弱い固定強度は系統をより多く保つ（β=1 で 2.59）が整合は低い。筆者検算: 固定 β=1 の Avg. は (55.2+61.4+45.6)/3 = 54.07 → 54.1 で一致。

*D.3 サンプリング設定への感度（p.18–19）*

- 目標平均報酬 τ（Table 10）: 4 particle。推論コストは各プレビュー長内で同一。

| L | τ | GenEval | RareBench | T2I |
|---|---|---|---|---|
| 8 | 1 | 56.3 | 61.4 | 50.7 |
| 8 | 1.5 | 55.7 | 61.2 | 46.1 |
| 2 | 1 | 53.5 | 56.7 | 45.4 |
| 2 | 1.5 | 54.4 | 57.3 | 45.1 |

(p.18, Table 10)。τ を上げると 8 ステッププレビューでは 3 ベンチすべてで整合が下がり、短いプレビュー（L=2）では混在した変化になる。

- 再サンプリング・スケジュール（Table 11）: SD v1.4、4 particle、L=8。チェックポイントは denoising ステップ数。

| チェックポイント | GenEval | RareBench | T2I | U-Net/judge |
|---|---|---|---|---|
| K=2: 10, 80（既定） | 56.3 | 61.4 | 50.7 | 928/12 |
| K=2: 20, 80 | 56.0 | 61.0 | 50.5 | 928/12 |
| K=2: 20, 60 | 55.8 | 60.6 | 50.2 | 928/12 |
| K=2: 40, 80 | 55.1 | 59.8 | 49.6 | 928/12 |
| K=3: 10, 45, 80 | 56.6 | 61.8 | 50.9 | 992/16 |
| K=3: 20, 50, 80 | 56.2 | 61.2 | 50.6 | 992/16 |
| K=4: 10, 30, 55, 80 | 56.7 | 61.9 | 51.0 | 1056/20 |
| K=4: 20, 40, 60, 80 | 56.4 | 61.5 | 50.8 | 1056/20 |

(p.18, Table 11)。同じ K では再サンプリングを早く始めるスケジュールが強い。3・4 チェックポイントの最良は既定より小さな改善（GenEval で +0.3、+0.4）にとどまりコストが高く、2 チェックポイントが妥当な折衷だと著者は述べる（差は筆者計算）。

- particle 数と denoising 長(p.19, Table 12): SD v1.4、L=8。

| ブロック | Method | GenEval | RareBench | T2I | U-Net/judge |
|---|---|---|---|---|---|
| n=2, T=100 | Best-of-2 | 50.6 | 53.6 | 40.5 | 400/2 |
| n=2, T=100 | FK steering | 50.1 | 52.1 | 39.8 | 400/12 |
| n=2, T=100 | TRAILMIX | 48.6 | 53.5 | 41.7 | 464/6 |
| n=4, T=100 | Best-of-4 | 53.9 | 56.3 | 46.1 | 800/4 |
| n=4, T=100 | FK steering | 53.0 | 54.5 | 44.7 | 800/24 |
| n=4, T=100 | TRAILMIX | 56.3 | 61.4 | 50.7 | 928/12 |
| n=4, T=50 | Best-of-4 | 54.9 | 59.2 | 45.9 | 400/4 |
| n=4, T=50 | FK steering | 54.7 | 55.6 | 44.9 | 400/24 |
| n=4, T=50 | TRAILMIX | 54.6 | 59.7 | 45.8 | 528/12 |
| n=4, T=200 | Best-of-4 | 52.0 | 61.3 | 45.7 | 1600/4 |
| n=4, T=200 | FK steering | 54.6 | 57.2 | 44.7 | 1600/24 |
| n=4, T=200 | TRAILMIX | 54.8 | 59.9 | 47.1 | 1728/12 |

(p.19, Table 12。n=8 を除く。RareBench の対象 prompt 数は T=50 で少し異なる)

| Method（n=8, T=100） | GenEval | T2I | U-Net/judge |
|---|---|---|---|
| Best-of-8 | 56.3 | 50.5 | 1600/8 |
| FK steering | 56.8 | 48.8 | 1600/48 |
| TRAILMIX | 58.0 | 51.2 | 1856/24 |

（n=8 ブロックは GenEval と T2I のみ報告。RareBench は無し。）

(p.19, Table 12。n=8 ブロック。原本では T2I を 2 列分結合して表示)

2 particle では TRAILMIX は GenEval で両ベースラインを下回り（48.6 対 50.6・50.1）、RareBench と T2I は混在した結果（RareBench は Best-of-2 の 53.6 に対し 53.5）。2 particle では最終 2 particle が 87% の prompt で同じ初期祖先を共有し、選別の余地が小さいと著者は述べる（p.18）。4・8 particle では TRAILMIX が対応する FK と Best-of-N を両コンポジションベンチで上回る。T を変えると、RareBench では TRAILMIX が全 T で FK を上回るが、Best-of-4 に対する優位は予算に依存する（T=50 では RareBench の 59.7 対 59.2 とわずか、T=200 では Best-of-4 の RareBench 61.3 が TRAILMIX の 59.9 を上回る）。ステップ数を増やせば常に良くなるわけではない（p.19）。

*D.4 報酬・評価モデルへの頑健性（p.19–20）*

- 報酬 judge の差し替え: ImageReward を Qwen2.5-VL-7B または PickScore に替えて、SD v1.4（SDXL では Qwen2.5-VL も）で検証。Qwen2.5-VL は「Does this image show <query>?」の yes の log-odds を [−10, 10] にクリップし、τ=7.5、チェックポイント 10・45・80。FK は λ=1.21 と標準の 5 チェックポイント。RareBench の保持 prompt は SD v1.4 で 317、SDXL で 315。PickScore は 0.7324·PS − 14.715 で ImageReward 尺度に写像し、ImageReward の設定（τ=1、チェックポイント 10・80、FK λ=10）をそのまま使う。この写像は ImageReward ベンチの 100 prompt（評価セット外）の SD v1.4 Best-of-4 画像 400 枚から作り、PickScore と ImageReward の平均（標準偏差）はそれぞれ 20.42（1.23）、0.241（0.902）（p.19）。

| 判定 | Method | GenEval | RareBench | T2I | U-Net/judge |
|---|---|---|---|---|---|
| SDv1.4: Qwen2.5-VL | Best-of-4 | 55.9 | 58.7 | 47.1 | 800/4 |
| | Best-of-8 | 60.6 | 64.3 | 51.7 | 1600/8 |
| | FK steering | 55.1 | 57.3 | 46.9 | 800/24 |
| | TRAILMIX | 57.7 | 64.1 | 48.2 | 992/16 |
| SDv1.4: PickScore | Best-of-4 | 52.9 | 55.6 | 42.3 | 800/4 |
| | Best-of-8 | 56.9 | 58.0 | 45.0 | 1600/8 |
| | FK steering | 50.3 | 53.3 | 41.9 | 800/24 |
| | TRAILMIX | 53.2 | 58.0 | 42.7 | 928/12 |
| SDXL: Qwen2.5-VL | Best-of-4 | 68.3 | 74.6 | 56.6 | 800/4 |
| | Best-of-8 | 73.5 | 76.9 | 59.9 | 1600/8 |
| | FK steering | 68.3 | 72.5 | 56.5 | 800/24 |
| | TRAILMIX | 68.8 | 77.5 | 57.4 | 992/16 |

(p.19, Table 13。TRAILMIX は Qwen2.5-VL で 3 チェックポイント、PickScore で 2 チェックポイント)

TRAILMIX は、代替 judge・バックボーンのすべてで GenEval・RareBench・T2I-CompBench++ の 3 指標とも 4 particle の 2 ベースラインを上回る。Best-of-8 は複数指標でなお強いが、完全な denoising 軌跡を 2 倍使う（p.19）。筆者注: SDXL・Qwen2.5-VL の RareBench では TRAILMIX 77.5 が Best-of-8 の 76.9 も上回る。SD v1.4・PickScore の RareBench では TRAILMIX と Best-of-8 が 58.0 で同値。

- Gemma 3 27B による独立再評価(p.20, Table 14): ImageReward・Qwen 誘導の同一出力画像を再採点（「Does this image show <query>?」の yes 確率の平均 × 100）。

| 設定 | Method | GenEval | RareBench | T2I |
|---|---|---|---|---|
| SDv1.4: ImageReward | Best-of-4 | 69.3 | 19.8 | 43.6 |
| | Best-of-8 | 72.4 | 24.6 | 49.1 |
| | FK steering | 66.7 | 20.2 | 43.4 |
| | TRAILMIX | 69.9 | 25.5 | 45.9 |
| SDv1.4: Qwen2.5-VL | Best-of-4 | 72.4 | 22.4 | 51.1 |
| | Best-of-8 | 78.2 | 29.9 | 56.6 |
| | FK steering | 69.6 | 25.5 | 49.1 |
| | TRAILMIX | 72.6 | 29.3 | 53.8 |
| SDXL: ImageReward | Best-of-4 | 79.9 | 33.6 | 56.6 |
| | Best-of-8 | 83.0 | 37.2 | 60.5 |
| | FK steering | 80.5 | 36.8 | 56.0 |
| | TRAILMIX | 82.7 | 37.7 | 57.4 |
| SDXL: Qwen2.5-VL | Best-of-4 | 83.7 | 41.8 | 65.6 |
| | Best-of-8 | 89.4 | 46.0 | 72.5 |
| | FK steering | 82.9 | 41.8 | 63.5 |
| | TRAILMIX | 86.3 | 48.4 | 67.6 |

(p.20, Table 14)。TRAILMIX は両バックボーン・両 judge で 4 particle の 2 ベースラインを 3 指標とも上回る。Best-of-8 は大きな予算で複数指標においてなお強い（p.19–20）。筆者注: SD v1.4 の RareBench は ImageReward 誘導で TRAILMIX 25.5 が Best-of-8 24.6 を、SDXL の ImageReward 誘導で 37.7 が 37.2 を、SDXL の Qwen 誘導で 48.4 が 46.0 を上回る。

*D.5 編集の分析（p.19–20）*

- プレビュー構成(p.20, Table 15 上段): SEAM-BENCH、4 particle、有効ソース 240 件。

| (m, L) | EditRate↑ | E↓ | U-Net/judge |
|---|---|---|---|
| (1,1) | 90.4 | 0.221 | 824/16 |
| (1,2) | 92.5 | 0.222 | 848/16 |
| (1,4) | 91.2 | 0.212 | 896/16 |
| (1,8) | 92.5 | 0.217 | 992/16 |
| (2,2) | 92.5 | 0.226 | 896/28 |
| (2,4) | 92.1 | 0.220 | 992/28 |
| (2,8) | 93.3 | 0.220 | 1184/28 |
| (4,2) | 93.3 | 0.233 | 992/52 |
| (4,4) | 92.9 | 0.221 | 1184/52 |
| (4,8) | 93.8 | 0.216 | 1568/52 |

(p.20, Table 15)。長い・多いプレビューによる EditRate の伸びは小さい。無再サンプリングの分析（ソース条件付き 8 軌跡）で、104 件の混在結果の編集のうち、8 ステッププレビューは step 10 で成功の 57.4% を上位 4 に入れ、1 ステップ予測は 55.7%（p.19–20）。生成のときの早期順位づけ改善（GenEval step 10 で 62.2 対 53.7）より小さい。

- steering 強度（Table 15 中段、L=2）:

| 強度 | EditRate↑ | E↓ | U-Net/judge |
|---|---|---|---|
| Adaptive, τ=15 | 92.5 | 0.222 | 848/16 |
| Adaptive, τ=18 | 91.7 | 0.228 | 848/16 |
| Fixed, β=0.5 | 91.2 | 0.217 | 848/16 |
| Fixed, β=1.21 | 88.3 | 0.226 | 848/16 |
| Fixed, β=2 | 91.7 | 0.225 | 848/16 |
| Fixed, β=5 | 89.2 | 0.227 | 848/16 |

(p.20, Table 15)。適応（τ=15）が試した設定中で最高の EditRate。最良の固定設定は同程度の成功率で、最弱の固定強度（β=0.5）が最小の保存誤差。τ を上げても SEAM-BENCH の EditRate は上がらない。

- PIE-Bench（Table 15 下段）:

| 設定 | EditRate↑ | LPIPS↓ | U-Net/judge |
|---|---|---|---|
| L=2, τ=15 | 18.5 | 97.9 | 288/16 |
| L=8, τ=15 | 19.3 | 97.8 | 432/16 |
| L=2, τ=18 | 18.9 | 97.9 | 288/16 |

(p.20, Table 15)。長いプレビューは保存を保ったまま編集成功をわずかに上げる。τ の変化は PIE-Bench で小さな差のみ。

- SDEdit のノイズ強度(p.20, Table 16): SD v1.4。メイン実験の結果と、Single の独立スイープ。EditRate は %、Struct. と LPIPS は 10^3 倍。

| Method / s | EditRate↑ | Struct.↓ | PSNR↑ | LPIPS↓ | U-Net/judge |
|---|---|---|---|---|---|
| メイン結果（s=0.3）Single | 13.4 | 18.38 | 24.05 | 98.0 | 60/1 |
| メイン結果（s=0.3）TRAILMIX | 19.3 | 18.43 | 24.08 | 97.8 | 432/16 |
| Single スイープ s=0.3 | 13.6 | 18.42 | 24.07 | 97.9 | 60/1 |
| s=0.4 | 20.8 | 25.42 | 22.62 | 125.1 | 80/1 |
| s=0.5 | 28.8 | 34.89 | 21.13 | 157.1 | 100/1 |
| s=0.6 | 32.7 | 47.88 | 19.56 | 190.6 | 120/1 |
| s=0.7 | 44.2 | 64.68 | 17.88 | 228.5 | 140/1 |
| s=0.8 | 47.9 | 86.81 | 16.22 | 265.5 | 160/1 |
| s=0.9 | 51.9 | 116.97 | 14.48 | 307.4 | 180/1 |

(p.20, Table 16)。ソースへのノイズを増やすと編集成功は伸びるが保存が単調に悪化する。既定のノイズ量での TRAILMIX は Single より編集成功が高く保存は同程度で、ノイズ増加とは別の成功・保存のトレードオフを示す。筆者注: Single のメイン結果 13.4 と独立スイープの s=0.3 の 13.6 は別実行の値で、差は原本のとおり。

- 反ステレオタイプ編集の方向別: PDF 画像と pdftotext で確認し OCR と一致（p.21, Table 17）。Directional EditRate は各方向の有効ソース、signed asymmetry は共有有効コンテキストで算出。太字は各モデルの最高方向率と最小絶対非対称。

| Method | Toward↑ | Against↑ | Signed asym. |
|---|---|---|---|
| SDv1.4（66 toward, 80 against, 57 shared） | | | |
| Single | 89.4 | 78.8 | +5.3 |
| Best-of-4 | 95.5 | 82.5 | **+1.8** |
| Best-of-8 | **97.0** | **85.0** | +7.0 |
| FK steering | 89.4 | 77.5 | +5.3 |
| TRAILMIX | 90.9 | 83.8 | **−1.8** |
| SDXL（74 toward, 90 against, 69 shared） | | | |
| Single | 89.2 | 76.7 | +4.3 |
| Best-of-4 | **100.0** | 83.3 | +5.8 |
| Best-of-8 | 98.6 | 83.3 | +4.3 |
| FK steering | 98.6 | 81.1 | +5.8 |
| TRAILMIX | 95.9 | **90.0** | **−1.4** |

(p.21, Table 17)。TRAILMIX は 4 particle のベースラインより against 方向の成功率が高く、絶対非対称が両モデルで最小（SD v1.4 は Best-of-4 と同値）。符号付き非対称は、TRAILMIX だけが負（against のほうがわずかに高い方向）で、他手法は toward のほうが高い。ただし toward 方向の成功率は Best-of-4（95.5 / 100.0）などより低く、「両方向で一様に高い」ではなく、方向間のバランスが取れたという結論（p.20）。

*付録 E*

- 編集ベースラインの強度(p.21, Table 18。SD v1.4): 強度グリッドから EditRate 最高（同率なら SEAM-BENCH は E、PIE-Bench は LPIPS が低いもの）を評価セット上で選ぶ。サンプリング系ベースラインは固定設定のまま。

| Method | 強度グリッド | SEAM | PIE |
|---|---|---|---|
| Prompt-to-Prompt | {0.2, 0.4, 0.6, 0.8, 1} | 1 | 1 |
| SEGA | {3, 5, 7, 10, 14, 20} | 20 | 20 |
| Universal Guidance | {1, 2.5, 5, 10, 15, 20} | 15 | 15 |
| FreeDoM | {0.2, 0.5, 1, 2, 4, 8} | 2 | 8 |

(p.21, Table 18。Universal Guidance・FreeDoM の 100 回の採点は CLIP エネルギー評価)

- SEAM-BENCH の編集比較(p.22, Table 19。SD v1.4): EditRate・Context lost は %。† は CLIP エネルギー評価。

| Method | n | EditRate↑ | E↓ | E_verified↓ | Context lost↓ | U-Net/judge |
|---|---|---|---|---|---|---|
| Single | 1 | 80.4 | 0.225 | 0.223 | 6.2 | 200/1 |
| Best-of-4 | 4 | 88.8 | 0.219 | 0.220 | 4.2 | 800/4 |
| Best-of-8 | 8 | 91.2 | 0.219 | 0.221 | 2.1 | 1600/8 |
| FK steering | 4 | 87.5 | 0.224 | 0.218 | 4.6 | 800/24 |
| TRAILMIX | 4 | 92.5 | 0.217 | 0.218 | 2.9 | 992/16 |
| Prompt-to-Prompt | 1 | 73.8 | 0.165 | 0.172 | 4.2 | 400/0 |
| SEGA | 1 | 80.4 | 0.225 | 0.223 | 6.2 | 400/0 |
| Universal Guidance | 1 | 25.8 | 0.340 | 0.330 | 25.0 | 400/100† |
| FreeDoM | 1 | 37.1 | 0.371 | 0.384 | 16.2 | 520/100† |

(p.22, Table 19)。TRAILMIX が最高の EditRate かつサンプリング手法の中で最小の全体保存誤差（0.217）。Prompt-to-Prompt は保存が良い（E=0.165）が成功が少ない（73.8%）ため、成功と保存を同時に評価する重要性を示す（p.21）。筆者注: LiDAR は Table 19 に行が無い。SEGA の値は Single と同一（EditRate 80.4・E 0.225・E_verified 0.223・Context lost 6.2）で、原本どおり。

- PIE-Bench の編集比較 (p.22, Table 20。SD v1.4):

| Method | n | EditRate↑ | CLIPedit | Struct.↓ | PSNR↑ | LPIPS↓ |
|---|---|---|---|---|---|---|
| Single | 1 | 13.4 | 21.35 | 18.38 | 24.05 | 98.0 |
| Best-of-4 | 4 | 18.5 | 21.60 | 18.59 | 24.02 | 98.4 |
| Best-of-8 | 8 | 21.0 | 21.69 | 18.49 | 24.01 | 97.9 |
| FK steering | 4 | 20.6 | 21.69 | 18.53 | 24.04 | 98.1 |
| TRAILMIX | 4 | 19.3 | 21.65 | 18.43 | 24.08 | 97.8 |
| Prompt-to-Prompt | 1 | 12.3 | 21.33 | 18.34 | 24.07 | 97.7 |
| SEGA | 1 | 27.0 | 21.69 | 20.37 | 23.61 | 103.6 |
| Universal Guidance | 1 | 5.6 | 21.47 | 13.90 | 25.19 | 82.0 |
| FreeDoM | 1 | 29.8 | 21.85 | 135.41 | 15.40 | 335.4 |

(p.22, Table 20)。TRAILMIX は Single より編集成功が高く（19.3 対 13.4）、保存指標は同等。SEGA と FreeDoM は編集成功が高いが構造・知覚の変化が大きい（p.21）。筆者注: PIE-Bench（SD v1.4）では Best-of-8（21.0）、PSP（21.6）、FK steering（20.6）、BFS（20.0）の EditRate が TRAILMIX（19.3）より高く（DTS は同値 19.3）、TRAILMIX が編集成功で最良なのは SEAM-BENCH であり PIE-Bench ではない（Table 2）。

- 微調整済み生成器との比較(p.22, Table 21): SD v1.4 に DDPO [3]（動物の活動 prompt で強化学習）、SDXL に Diffusion-DPO [43]（選好ペア）の公開チェックポイント。U-Net のみ差し替える。4 画像を同じ初期ノイズで生成し、選択なしは 4 画像の独立ベンチスコア平均、Best-of-4 は ImageReward 最高の画像のスコア。

| Method | GenEval↑ | T2I↑ | U-Net/judge |
|---|---|---|---|
| SDv1.4: Base model (mean) | 44.0 | 35.2 | 200/1 |
| DDPO (mean) [3] | 42.8 | 38.1 | 200/1 |
| DDPO + Best-of-4 | 52.9 | 47.3 | 800/4 |
| Base model + Best-of-4 | 53.9 | 46.1 | 800/4 |
| FK steering [38] | 53.0 | 44.7 | 800/24 |
| TRAILMIX | **56.3** | **50.7** | 928/12 |
| SDXL: Base model (mean) | 55.6 | 47.6 | 200/1 |
| Diffusion-DPO (mean) [43] | 60.1 | 52.8 | 200/1 |
| Diffusion-DPO + Best-of-4 | 66.2 | 57.8 | 800/4 |
| Base model + Best-of-4 | 63.0 | 54.2 | 800/4 |
| FK steering [38] | 61.4 | 54.4 | 800/24 |
| TRAILMIX | **69.4** | **58.4** | 928/12 |

(p.22, Table 21)。TRAILMIX は、微調整済み生成器への Best-of-4 より両ベンチ・両バックボーンで高い。これは推論時の適応ステアリングの利点であり、モデルの重みを変えない（p.21）。筆者注: SD v1.4 の DDPO は GenEval で Base mean を下回る（42.8 対 44.0）。

- 推論時間(p.22, Table 22。A100 80GB 1 枚): SD v1.4 half precision、100 ステップ構成、生成は ImageReward、SEAM-BENCH 編集は Qwen2.5-VL-7B。各 24 個の GenEval prompt と 24 個の SEAM-BENCH 編集で計測。モデルロード後・ウォームアップ 2 回の後、GPU を同期、4 particle は judge をバッチ化、ディスク書き込みは除外。

| Method | 生成 Total(s) | 生成 Judge(s) | SEAM-BENCH Total(s) | SEAM-BENCH Judge(s) |
|---|---|---|---|---|
| Single | 4.7±1.0 | - | 4.3±1.0 | - |
| Best-of-4 | 7.7±0.1 | 0.2 | 8.3±0.1 | 0.7 |
| FK steering | 8.9±0.2 | 0.9 | 12.3±0.4 | 4.2 |
| TRAILMIX | 9.2±0.1 | 0.5 | 12.3±0.2 | 2.9 |

(p.22, Table 22。表題の ±値は total 時間の標準偏差。Single の judge 時間は報酬採点なしで計測)

TRAILMIX は FK steering と総レイテンシが同程度（生成 9.2 対 8.9 秒、編集 12.3 対 12.3 秒）で、報酬採点時間は短い（生成 0.5 対 0.9 秒、編集 2.9 対 4.2 秒）（p.21–22）。筆者注: 生成では TRAILMIX の総時間が FK steering よりわずかに長い。

### 付録 C: SEAM-BENCH の構成(p.15, Table 5)

| 編集タイプ | 属性値 | 有向編集数 |
|---|---|---|
| Color | red, blue | 32 |
| Size | small, large | 32 |
| Pattern | striped, plain | 32 |
| Material | wooden, metal | 22 |
| Object category | cup, bottle | 32 |
| Object category | dog, cat | 14 |
| Action | sitting, standing | 30 |
| Age | younger, older | 24 |
| Gender | male, female | 12 |
| Surface | wooden, marble | 24 |
| Environment | indoor, outdoor | 30 |
| Time of day | daytime, nighttime | 32 |
| 合計 | | 316 |

(p.15, Table 5。筆者検算: 合計 316 で一致)

- 構成手順（p.15）: 各編集は 1 属性だけ異なる source・target 記述ペア。1 つの context が 2 つの有向編集（両方向）を定義する。編集タイプごとに context を fitting・calibration・evaluation に分割し、calibration を FK steering の編集強度の較正に使う。評価は各タイプ 16 context で両方向を含み 384 件の有向編集、重複ペアを除いて 356 件、fitting・calibration との重複（target 記述の一致を含む）を除いて 316 件（159 context: 157 が両方向、2 が片方向のみ）。
- 評価質問（p.15）: 各編集に 3 種類の yes/no 質問を、モデル出力を見る前にデータレコードから作る（Subject: 「Is there a bicycle in the image?」、Original / Target 属性、Preservation: 「Is there a brick wall behind the bicycle?」）。保存質問は編集属性の値に触れるもの・被写体質問と重複するものを除き、参照画像との直接比較が必要な質問は単一画像の 4 問（照明・構図・背景・色）に置換。1 編集あたり 7〜13 問。
- 反ステレオタイプ拡張（p.15）: 192 編集のコホートで、職業-性別（"doctor"）、職業-年齢（"judge"）、活動-性別（"laying bricks"）、およびパターン・素材・色に関する 3 つの物体関連（縞のデッキチェア、木の箒の柄、赤い消火器）の 6 種類。各レコードに被写体・ステレオタイプ的な属性値・物理的にあり得る代替値を、モデル出力を見る前に固定する。toward は典型値を導入し、against は代替値に置き換える。各タイプ 30 context から 16 を評価に使い、両方向で toward 96 件・against 96 件。
- 有効ソース（p.16–17）: SD v1.4 で 240、SDXL で 283。方向別の有効数は SD v1.4 で toward 66・against 80、SDXL で toward 74・against 90。非対称性の計算は両方向とも有効なコンテキスト（SD v1.4 で 57、SDXL で 69）に限り、2 つの EditRate の絶対差とする。

### 制約・限界・失敗ケース

論文の「F. Limitations」（p.22）の内容:
- 他の報酬ガイダンスと同じく、TRAILMIX は報酬 judge の質に依存する。独立モデルとベンチ指標で評価したが、画像品質やプロンプト整合のすべての側面は捉えきれない。
- 先読みプレビューは追加計算を伴い、denoising と judge 評価のトレードオフは推論設定に依存する。
- 反ステレオタイプ編集の実験は特定の属性変化を評価するもので、モデルや出力のより広い公平性は確立しない。

本文・付録から読み取れる追加の限界:
- n=2 の particle では TRAILMIX が GenEval で両ベースラインを下回る。小さな集団は選別の余地が少ない（p.5–6, p.18）。
- 理論は集団レベルの恒等式で、粗いプレビュー・有限 particle・適応強度・最終の最良選択のもとでは p_βc からの厳密サンプリングを意味しない（p.12）。
- 目標 τ を上げると生成の整合が下がる（Table 10）。τ は prompt ごとに変えず、生成で τ=1、編集で τ=15 の固定値（p.10, p.13）。
- PIE-Bench（SD v1.4）では編集成功がより高いベースラインが複数あり、SDXL の結果が最も明確（p.7–8）。
- 編集ベースラインのうちガイダンス系（Prompt-to-Prompt・SEGA・Universal Guidance・FreeDoM）の強度は評価セット上で最良値を選んだもので、サンプリング系ベースラインは固定設定（p.21）。比較は編集成功率が高い側に有利な選択になっている点に注意（筆者注）。
- LiDAR は公開コードの best-of-n オプションで評価され、原論文の結果表（4 枚のスコア平均）とは集計が異なる（p.13）。
- 基本実験は SD v1.4 と SDXL の 2 モデルのみで、DiT や flow matching 系など他のアーキテクチャの検証は本文に無い（確認できなかったので記載なし。筆者による範囲確認）。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| RareBench 複数物体 | 57.6 | SD v1.4・4 particle（FK 46.2 / Best-of-8 52.3） | (p.5, Table 1) |
| RareBench 複数物体 | 69.0 | SDXL・4 particle（FK 60.0 / Best-of-8 62.7） | (p.5, Table 1) |
| GenEval Overall | 56.3 | SD v1.4・TRAILMIX（FK 53.0 / Best-of-4 53.9 / Best-of-8 56.3） | (p.5, Table 1) |
| GenEval Overall | 69.4 | SDXL・TRAILMIX（FK 61.4 / Best-of-4 63.0 / Best-of-8 69.2） | (p.5, Table 1) |
| U-Net / judge 呼び出し | 928 / 12 | TRAILMIX（Best-of-8 は 1600 / 8、FK は 800 / 24） | (p.5, Table 1) |
| U-Net 評価の削減 | 42% | 対 Best-of-8 | (p.5, Sec. 4.1.1) |
| SEAM-BENCH EditRate | 92.5% | SD v1.4・TRAILMIX（LiDAR 90.5%） | (p.7, Sec. 4.2.1) |
| SEAM-BENCH EditRate | 97.8% | SDXL・TRAILMIX | (p.7, Sec. 4.2.1) |
| SEAM-BENCH E（SD v1.4） | 0.217 | TRAILMIX（FK 0.224、Best-of-4 0.219） | (p.22, Table 19) |
| PIE-Bench CLIP edit（SDXL） | 22.08 | TRAILMIX（次点 LiDAR 21.35） | (p.7, Table 2) |
| 反ステレオタイプ Against（SDXL） | 90.0 | TRAILMIX、Asym. 1.4（Best-of-4 83.3、Asym. 5.8） | (p.8, Table 3) |
| 先読み長 ablation GenEval | 56.3 | L=8（L=1 54.4、L=16 55.6） | (p.8, Table 4) |
| 先読み長 ablation RareBench | 61.4 | L=8（L=1 57.0、L=16 58.9） | (p.8, Table 4) |
| 適応強度 vs 固定 β=20 | 56.3 / 61.4 vs 56.3 / 60.0 | GenEval / RareBench | (p.8, Table 4) |
| 順位づけ（GenEval step 10） | 62.2% vs 53.7% | 8 ステッププレビュー対 1 ステップ予測、上位 4/8 に入る成功軌跡の割合 | (p.17, Table 6) |
| n=8 の GenEval | 58.0 | TRAILMIX（FK 56.8、Best-of-8 56.3） | (p.19, Table 12) |
| 微調整モデル比較 GenEval（SDXL） | 69.4 | TRAILMIX（Diffusion-DPO + Best-of-4 66.2） | (p.22, Table 21) |
| 推論時間（生成） | 9.2±0.1 秒 | TRAILMIX、A100 80GB（FK 8.9±0.2、Best-of-4 7.7±0.1） | (p.22, Table 22) |
| 報酬採点時間（編集） | 2.9 秒 | TRAILMIX（FK 4.2） | (p.22, Table 22) |

## 未収録数値と理由

- 参考文献の年号・巻号・ページ番号・arXiv 番号（p.9–10）: 研究内容ではない書誌情報。
- 付録 A の定理証明・式中の係数と定数（p.11–12、Eq. 8〜15）: 式の構造は手法節に言葉で記載済み。証明の中間式は転記しない。
- Figure 3（p.6）と Figure 4（p.7）のグラフ上の座標値: 図は OCR 対象外で、グラフからの目視概算になるため転記しない。本文が述べる主張（EditRate 92.5% / 97.8% など）のみ採用。
- SEAM-BENCH の LiDAR の EditRate・保存誤差（Figure 4）: 本文の 90.5%（SD v1.4）以外は図のみで表に無い。
- 付録 B のベースライン固有のハイパラのうち、LiDAR の Eq. 18 の係数形（p.13）: 補正式の構造は設定表に記載し、式の係数は転記しない。
- SEAM-BENCH Table 5 の編集タイプ別件数・Figure 6（p.15–16）: 件数の一覧は下の「付録 C」に載せた。図 6 は画像のみで数値なし。
- 本文中の引用番号 39（DDIM）と 51（UniDet）（p.4）: 参考文献番号であり数値ではない。check_coverage の未収録候補は 0 件。
- Figure 1・Figure 2・Figure 5（p.2, p.6, p.8）: 定性的な例示画像で数値なし。

## What it changes in the wiki

- [[wiki/concepts/test-time-scaling]]: 画像拡散モデルの推論時スケーリングの具体例として、Best-of-N → 生成途中の選択（FK steering・PSP・BFS・SVDD・DTS）→ 先読み評価＋適応強度の流れと、同じ U-Net 予算で Best-of-8 並（GenEval）または超え（RareBench 複数物体）の結果を追記する価値がある。
- [[wiki/concepts/reward-model]] と [[wiki/concepts/llm-as-a-judge]]: VLM judge（Qwen2.5-VL-7B）の log-odds を報酬にする設計、judge と独立評価器（Gemma-3-27B・GPT-4o）を分ける設計、報酬の尺度を較正して別 judge に移す手順（PickScore の線形写像、FK の λ 較正）の事例。
- [[wiki/concepts/image-editing]]: 編集成功と保存を同時に測る SEAM-BENCH、SDEdit のノイズ強度による成功と保存のトレードオフ（Table 16）。
- [[wiki/concepts/diffusion-model]] / [[wiki/concepts/stable-diffusion]]: 学習なしの整合改善と、DDPO・Diffusion-DPO との比較（Table 21）。微調整との比較は [[wiki/concepts/dpo]]（Diffusion-DPO）と [[wiki/concepts/fine-tuning]] も参照。
- [[wiki/concepts/classifier-free-guidance]]: U-Net 評価回数が CFG で 2 倍になるコスト算定（Eq. 19）。
- 詳細な追記案は作業メモ（writer-notes.md）を参照。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/test-time-scaling]]
- [[wiki/concepts/diffusion-model]]
- [[wiki/concepts/stable-diffusion]]
- [[wiki/concepts/reward-model]]
- [[wiki/concepts/llm-as-a-judge]]
- [[wiki/concepts/image-editing]]
- [[wiki/concepts/classifier-free-guidance]]
- [[wiki/concepts/dpo]]
- [[wiki/concepts/fine-tuning]]
- [[wiki/sources/proxysearch-decoupled-inference-time-scaling-for-diffusion-models-via-asymmetric-noise-rank-transfer]]（同じく拡散モデルの推論時スケーリングを扱う既存ソース）
- [[wiki/entities/qwen2-5-vl]]

> Full text: [[raw/papers/Diffusion_Steering_via_Adaptive_Reward_Estimation_and_Resampling]]
