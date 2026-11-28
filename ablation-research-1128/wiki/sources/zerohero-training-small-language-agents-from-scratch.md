---
type: source
created: 2026-11-28
updated: 2026-11-28
origin: raw/papers/ZeroHero_Training_Small_Language_Agents_from_Scratch.pdf
sidecar: raw/papers/ZeroHero_Training_Small_Language_Agents_from_Scratch.md
tags: [paper, small-language-model, agent, reinforcement-learning, ppo, distillation]
confidence: high
---

# ZeroHero: Training Small Language Agents from Scratch

## Citation

- **タイトル**: ZeroHero: Training Small Language Agents from Scratch
- **著者**: Nikita Sorokin, Zoya Volovikova, Alexey Skrynnik, Aleksandr Panov（Cognitive AI Systems Lab / Moscow Independent Research Institute of Artificial Intelligence）
- **発表**: 2026-11 / arXiv（venue 記載なし）
- **arXiv**: 2611.34635
- **URL**: https://arxiv.org/abs/2611.34635
- **OCR・直読の記録**: OCR は PDF 原本をレイアウトモード（GLM-OCR, [[wiki/concepts/vllm|vLLM]]）で取得し、ページ境界・表は HTML 表で出力された（.meta.json の source は pdf-ocr のためページ番号 p.X で出典を付す）。要直読の p.7 は PDF 原本のページ画像と pdftotext -layout を突き合わせ、本文の数値に OCR との差異は無かった。図（Fig.3〜6）の内部値は OCR 対象外で、図中の値は本文に明記されたもののみ採用した。Table 2 の太字は PDF 画像で確認し、ZeroHero PPO-RA Visual 1B 行の 19.19 と 87.2（各列の最大値）のみだった。

## Summary

ZeroHero は、パラメータ 50M 未満（5M / 10M / 50M と 12.6M の視覚版）の小型言語エージェント（SLA）をランダム初期化から学習する枠組みである。環境ごとに大規模 LLM をエキスパートとして成功軌跡を集め（Crafter は Qwen3.8-27B、WebShop は GiGPO で学習した Qwen2.5-7B、Alfworld-Dialogue は Gemma-4-26B-A4B-it）、応答トークンのクロスエントロピーで事前学習し、その後 PPO で自己対話から改善する。PPO 中は推論言語に対する凍結参照アンカーと周期的な教師あり補助更新を加える「推論アライメント（PPO-RA）」を使う(p.3-4)。
結果として、Crafter ではテキスト 5M 版が 15.03 achievements で、BALROG の公表値の Claude-Opus-5-Max（15.00）並み、GPT-6-Astra-Max（16.90）には届かなかった(p.10, Table 2)。視覚 12.6M 版は 50M decisions で 18.48、1B で 19.19（87.2%）に達し、両公表値を上回った（ただし入力形式・評価条件は異なる）(p.9-10, Table 2)。Alfworld-Dialogue では PPO が 3 シード平均テスト成功率 74.4% でエキスパートの 67.9% を超えた(p.10)。WebShop は PPO-RA でも 67.2% で、エキスパート参照 70% には届かなかった(p.8)。PPO-RA の効果は環境依存で、Alfworld-Dialogue では plain PPO より低かった（83.3% 対 93.3%）(p.8)。

## Key claims

### 何が新しいか（核心）

- ランダム初期化の 5M〜50M の Qwen 類似デコーダのみのモデルで、言語の理解・生成（推論、検索クエリ、確認質問）と多段意思決定を同時に学ぶ点を実証対象とした(p.2, p.3)。
- 学習は 2 段で、(1) エキスパート成功軌跡への模倣事前学習、(2) 自己対話での PPO。2 段目に PPO-RA（推論アライメント）を足し、環境報酬が直接監督しない「行動に付随する言語」をエキスパート監督で保つ(p.3-4)。
- 論文は「十分な容量」を問うており、エキスパートのうちの最大約 30B（本文は "up to 30 billion"）を、数 M〜数十 M の SLA が一部条件で上回ったと主張する(p.2)。
- 論文内に記述の不整合がある。Abstract は 50M 未満(p.1)、Introduction は 10M 未満の言語モデルを調べると述べる(p.2)が、実験は 5M / 10M / 50M と 12.6M の視覚版を含む。

### 手法

**事前学習（SLA Pretrain, §3.1）**(p.3)
- 大きな LLM が環境で成功したエピソードから、各決定時点の履歴 h_t（指示・現在の観測・タスクインターフェース上の文脈）とそれに続くエキスパート応答 y* を対にして D_E を作る。
- 応答は推論・質問・更新メモリを含み得て、そこから行動が抽出・実行される。学生は自己回帰モデル π_θ(y|h)。
- θ をランダム初期化し、応答トークンのクロスエントロピー L_SFT（式 1）を最小化する。プロンプトとパディングは除外し、応答構造・行動・EOS トークンを目標に含む。得られた π_0 は RL の初期値であり、凍結された言語参照としても保持される。

**事後学習（SLA Postrain, §3.2）**(p.3-4)
- 行動方策 π_old で軌跡を集め、1 応答を 1 決定とし、報酬 r_t・リターン目標・アドバンテージ推定を持つ。
- PPO スコア ℓ_θ は応答トークン対数確率の和を c_t で正規化したもの、比 ρ_t = exp(ℓ_θ − ℓ_old)（式 2）。c_t が和か平均かを決める。長さ平均のとき ρ_t は系列尤度比の代理になる。
- アクターは通常のクリップ付き代理損失 L_PPO（式 3、重み w_t）、クリティックは履歴 h_t からリターンを推定し L_V で学習する。

**推論アライメント（PPO-RA, §3.3）**(p.4)
- 言語アンカー: 応答中の言語トークンを選ぶマスク m_{t,i}（応答形式で位置が決まる）上で、凍結した SFT 参照 p_0 から現在方策への KL を取る L_anchor（式 4）。L_actor = L_PPO + β L_anchor。両分布は同じサンプル済みプレフィクス上で評価する。
- 教師あり補助更新: Phasic Policy Gradient（PPG）と同様に、方策フェーズと補助フェーズを分ける。補助フェーズ開始時のアクターの凍結コピー π_c を持つ。教師ミニバッチで、言語位置の集合 M、行動位置の集合 A、教師分布ターゲットが使える部分集合 C ⊆ M を定義する。位置 j で u_j = −log π_θ(y*_j | h, y*_<j)、d^T_j = KL(q^T_j ‖ p̄_θ,j)（q^T は射影した教師ターゲット、p̄ は明示トークンと残余カテゴリに集約した学生確率）。補助言語損失は L_teach = (1/|M|)[Σ_{j∈M\C} u_j + Σ_{j∈C}((1−α)u_j + α d^T_j)]（式 5）。
- 異種トークナイザ間では byte-prefix marginalization（Wang et al., 2026）で一致しない質量を残余バケットに保持し、クロストークナイザ蒸留を近似する。ターゲットが使えない位置は構造・停止トークンを含めて完全な CE 監督を保つ。
- 行動方策への干渉を抑えるため L_aux = L_teach + λ_a (1/|A|) Σ_{j∈A} KL(p_c,j ‖ p_θ,j)（式 6）。A が空なら行動項は省く。補助更新ではクリティックを固定してアクターのみ更新する。
- Algorithm 1(p.5): SFT で π_0 を凍結 → クリティックと PPO / 補助用の別オプティマイザを初期化 → 予算が尽きるまで、π_old を凍結して軌跡収集、Eq.2 でリターン・アドバンテージ・挙動スコアを計算、PPO ミニバッチごとにクリティック（L_V）とアクター（L_actor, Eq.4）を更新、補助フェーズが来たら π_c を凍結しエキスパート応答と教師ターゲットのミニバッチで L_aux（Eq.6）によりアクターを更新。
- plain PPO はアンカー項と補助フェーズを無効にしたもので、両者の比較はアンカーと補助更新の合算効果を測る(p.5)。

**アーキテクチャ**(p.6)
- Qwen 類似のデコーダのみ [[wiki/concepts/transformer|Transformer]]。公称サイズ 5M / 10M / 50M の 3 クラス。いずれも RoPE、RMSNorm、SwiGLU、GQA、入出力埋め込み共有を使う。同一方策が言語と実行可能行動を生成する。PPO 中はクリティックがリターンを推定し、実行時はアクターのみが応答を生成する。
- 視覚版（§5）は視覚エンコーダ込みで 12.6M パラメータの視覚言語方策。エンコーダ・マルチモーダル射影・言語デコーダはすべてランダム初期化(p.8)。

### 実験設定

**環境**(p.5-6)

| 環境 | 言語の役割 | 設定 |
|---|---|---|
| Crafter（Hafner, 2022） | 行動前の推論（低レベル行動の前に Reason を生成） | Minecraft 風。22 achievements。体力・空腹・渇き管理、敵対 mob への対処、道具の前提を持つ achievements(p.5) |
| WebShop（Yao et al., 2022） | 検索クエリの作成・修正、商品選択 | 合成カタログ 1,000 商品を使用(p.5) |
| Alfworld-Dialogue | 欠けた要件の確認質問 | ALFWorld の 6 タスクファミリー（配置・照明下での調査・洗浄・加熱・冷却・2 物体配置）と物理的成功述語を維持。目標の一部（宛先・処理・数量）を欠いた依頼を受ける。欠落項目はタスクごとに固定。物理コマンドか自由文の ask を出す。Qwen3-4B のオラクルが非公開の FAQ から回答。元の完全な目標は観測・履歴に出ない(p.5-6) |

**エキスパート**(p.6)

| 環境 | エキスパート | 備考 |
|---|---|---|
| Crafter | Qwen3.8-27B | 推論と低レベル行動を提供。アライメント教師は行動の前提条件についての追加ガイダンス付き拡張プロンプトを受ける |
| WebShop | GiGPO で学習済みの Qwen2.5-7B | 検索・購入軌跡。明示的な行動メニュー付きプロンプト |
| Alfworld-Dialogue | Gemma-4-26B-A4B-it | 公開観測とオラクル応答を受け、質問か行動かを決める追加指示付き |

**データ量**(p.6)
- 最大コーパス: Crafter 85,074 transitions / 384 worlds、WebShop 42,579 transitions / 8,136 instructions、Alfworld-Dialogue 63,379 training transitions / 5,224 の成功軌跡 / 2,510 games（応答とオラクル応答のスクリーニング後）。小さいコーパスがデータスケーリングの掃引になる。検証は別の ALFWorld games を保持。
- Figure 3 の 1× の大きさと最大倍率: Crafter 1× = 1.2k・64× = 85.1k、WebShop 1× = 1.4k・32× = 42.6k、Alfworld-Dialogue 1× = 2.2k・32× = 63.4k transitions(p.7, Figure 3)。

**事前学習の設定**(p.6)
- 全環境でランダム初期化、EOS を含む応答のみの CE、AdamW、タスク別のバイトレベル BPE トークナイザ。目標は Crafter・WebShop が推論＋行動、Alfworld-Dialogue がコマンドまたは確認質問。データスケーリング実験は公称 5M / 10M / 50M を 24 エポック、開発セットのタスク性能でチェックポイント選択。

**事後学習の設定**(p.6)

| 環境 | 初期チェックポイント | 学習データ |
|---|---|---|
| Crafter | 5M・epoch 12 | 20,949 transitions / 96 worlds |
| WebShop | 10M・epoch 4 | 22,005 transitions / 4,068 instructions |
| Alfworld-Dialogue | 5M・epoch 12 | 32,578 transitions / 2,612 trajectories |

- 各環境で PPO と PPO-RA は同じチェックポイントから開始し、ロールアウトと PPO 設定を共有し、学習曲線を同一インタラクション予算で比較する。
- 全応答 PPO は c_t = w_t = 1。長い応答の定式化は c_t = L_t、w_t = L_t / L̄_B（L̄_B はミニバッチ平均応答長）。スカラークリティックは平均二乗リターン誤差の半分、分布型クリティックは固定の価値ビンへ射影したリターン目標に対する CE。PPO と PPO-RA の組はリターン推定器・スコア規約・クリティックのパラメータ化・基本エントロピー項を共有する。
- PPO-RA は凍結参照の言語アンカーと別オプティマイザの周期的な教師あり補助更新を加える。アライメントマスクは応答形式に従い、Alfworld-Dialogue ではコマンドと質問のトークンを覆う。そこでの凍結参照と行動正則化の発散は上位トークン確率とプールした残余カテゴリで計算する。

**評価**(p.6)
- 成功率 SR は環境の述語によるタスク完了。検証タスクで学習を追い、テストタスクで保持評価する。Alfworld-Dialogue のテストは 6 ファミリーにまたがる 134 タスクで、手法間でタスクと隠れ目標を一致させる。検証は 60 タスク。1 エピソードは 60 決定・50 物理ステップ・8 質問まで。
- Crafter の視覚評価は 128 worlds・3 サンプリングシード(p.10, Table 2)。
- デコード設定は付録 A に記載とあるが、本文の確認できた範囲では具体的な温度等は Alfworld オラクルの [[wiki/concepts/temperature|temperature]] 0・256 トークン上限・thinking 無効(p.16)と Alfworld 学生のオンライン生成予算 96 トークン(p.15)のみ。

**研究課題**(p.5): RQ1 は 50M 以下のモデルが言語生成＋多段意思決定の方策を模倣から学べるか、必要な遷移数はいくつか。RQ2 は事前学習後の RL でエキスパートを超えられるか。RQ3 は事前学習・RL 後の推論・言語の質と、推論アライメントの影響。

### 主結果

**RQ1: 軌跡からの模倣（§4.2, p.7）**

| 指標 | 値 | 条件 |
|---|---|---|
| Crafter achievements / episode | 3.10〜3.53（/22） | 各サイズ、最小コーパス(p.7) |
| WebShop 成功率 | 0.8〜3.4% | 最小コーパス(p.7) |
| Alfworld-Dialogue 成功率 | 3.7〜9.7% | 最小コーパス(p.7) |
| Crafter achievements / episode | 8.61〜8.74 | 最大コーパス、3 サイズほぼ同等(p.7) |
| WebShop 成功率 5M → 10M | 49.6% → 56.8% | 最大コーパス(p.7) |
| WebShop 10M → 50M | +1.2 pp（引き算で 58.0%） | 最大コーパス(p.7) |
| Alfworld-Dialogue 10M | 5.2%（最小）/ 7.5%（8,020 transitions）/ 67.2%（最大） | 10M(p.7) |
| Alfworld-Dialogue 最大コーパス | 5M 51.5% / 10M 67.2% / 50M 41.0% | 最大コーパス(p.7) |

- Figure 3(p.7)は 1× に対する性能増分を 5M / 10M / 50M で描く。倍々ごとの増分は一様でない。Alfworld-Dialogue は追加データによる増分が一貫せず、図では 50M が最大コーパス付近で低下している（図の目視、本文の数値は上表のとおり）。
- Figure 4(p.7)は最大コーパスでの応答トークン検証 NLL を 24 エポックで示す。Crafter の 50M は早期（約 epoch 6 付近）に最小を取った後に上昇し、WebShop・Alfworld-Dialogue でも後半の NLL 上昇が見える（図の目視）。数値は本文に無い。

**RQ2: 事前学習後の RL（§4.3, p.7-8）**
- Crafter: PPO は 4〜6M 環境ステップの区間で、エキスパート参照の 12 achievements / episode を初めて超え、その区間のログ平均が 13.1(p.7)。最終の共有ビンでは 14.3(p.8)。
- WebShop: インタラクションとともに成功率が上がったが、より強い PPO-RA でも最終は 67.2% で、エキスパート参照 70% を下回った(p.8)。いずれも学習中の性能の比較である。
- Alfworld-Dialogue: 検証タスクの半数を解くチェックポイントから開始し、PPO は 600 サイクル後に検証成功率 93.3%(p.8)。結論では PPO が 3 シード平均のテスト成功率 74.4%、エキスパートは 67.9%(p.10)。

**RQ3: 推論アライメント（§4.4, p.8）**

| 環境 | PPO | PPO-RA | 備考 |
|---|---|---|---|
| WebShop（最終ビンの成功率） | 50.0% | 67.2% | 最大の差(p.8) |
| Crafter（achievements / episode） | 14.3 | 15.4 | 約 1 つ分の追加(p.8) |
| Alfworld-Dialogue（600 サイクル後の検証成功率） | 93.3% | 83.3% | PPO-RA が 10 pp 低い(p.8) |

Table 1: Crafter の応答反復（固定 64 プロンプト）(p.8, Table 1)

| Policy | RL steps | Repeated ACTION:(%) | Repeat-4(%) |
|---|---|---|---|
| Pretrained | 0 | 0.00 | 0.61 |
| PPO | 29.38M | 71.88 | 19.91 |
| PPO-RA | 15.86M | 3.13 | 0.51 |

- Repeated ACTION: は複数の行動マーカーを含む応答の割合、Repeat-4 は行動前テキストの重複 4-gram の平均割合。低いほど反復が少なく、どちらも意味の正しさは測らない(p.8, Table 1)。
- チェックポイントの学習予算が異なるため、この探査は出力の記述であり、予算を揃えたアライメントの効果ではない(p.8)。

**視覚 Crafter へのスケール（§5, p.8-10）**

| Agent | Input | Params. | RL budget | Mean Achievements | Crafter Progress(%) |
|---|---|---|---|---|---|
| GPT-6-Astra-Max | Text | — | — | 16.90 | 76.8 |
| Claude-Opus-5-Max | Text | — | — | 15.00 | 68.2 |
| Gemini-2.5-Pro-Exp-03-25 | VLM | — | — | 8.21 | 37.3 |
| ZeroHero PPO-RA | Text | 5M | 50M | 15.03 | 68.3 |
| ZeroHero SFT | Visual | 12.6M | 0 | 8.96 | 40.7 |
| ZeroHero PPO-RA | Visual | 12.6M | 50M | 18.48 | 84.0 |
| ZeroHero PPO-RA | Visual | 12.6M | 100M | 18.92 | 86.0 |
| ZeroHero PPO-RA | Visual | 12.6M | 1B | 19.19 | 87.2 |

(p.10, Table 2) 注記: Progress = 100·Ā/22、Ā は平均の異なる achievements 数。上表の Progress は再計算で一致を確認した。ZeroHero の評価は 128 worlds・3 サンプリングシード。外部値は BALROG（Paglieri et al., 2025）の 2026-11-25 時点のスナップショット。キャプションは各列の最大の表示値を太字とする。PDF 画像で確認した太字は 1B 行の 19.19 と 87.2（各列の最大値）のみ。

- 設定: 256×256 RGB 画面、達成済み achievements の一覧、自身が前回生成したメモリを入力とし、タグ付き推論・1 つの行動・更新メモリを最大 512 トークンで出力する(p.8)。
- 事前学習: デモは Qwen3.8-Flash-Next-FP8（テキスト観測と直近履歴も受ける）から収集。記録された推論とメモリは環境状態で清掃してから学生を学習する。採用した CE の SFT は、6.25M 例のパック済みコーパスのうち約 4.40M の学習 transitions を使い、より大きなコーパスは事後学習中の補助監督にも使う。学生は専門家のテキスト地図・観測履歴ではなく画面と持ち越しメモリを見る(p.8-9)。
- 大規模事後学習: 凍結 SFT 言語アンカーと周期的な教師あり更新を持つ PPO-RA。ネイティブ [[wiki/concepts/cuda|CUDA]] の Crafter 実装、バッチ化した視覚エンコード、GPU 常駐の自己回帰デコード、BF16 により大規模な対話を実現。単一 GPU の実行で 1 回の更新あたり 65,536 決定を、固定方策の下 2,048 worlds にわたり 8 ステップのチャンク 4 つで集める(p.9)。
- 結果: SFT 後 8.96、50M decisions の PPO-RA で 18.48。ダイヤモンド採取は 55.4M decisions で初めて 25% のエピソードを超え、100M 前の学習終了時に 29.45%。全体の進捗の向上は緩やかに継続し、100M decisions で 18.92、1B で 19.19（22 のうち 87.2%）(p.9)。
- Figure 6(p.9): (a) Crafter progress の曲線は最終 86.0% 付近（図中ラベル）。アイコンは初めて成功率 25% を超えた achievement を示す。(b) 鉄・鉄のツルハシ・ダイヤモンドの成功率（鉄が最も高く約 80%、ダイヤモンドは約 29%。図の目視）。(c) 応答長は全応答が約 200 トークン、推論・メモリは各約 90 トークンで安定（図の目視）。(d) 1 エピソードあたりの決定数は 100M 決定までに約 200 から 380〜400 程度へ増加（図の目視）。
- 比較の注意: GPT-6-Astra-Max と Claude-Opus-5-Max はテキスト設定の BALROG 値で、Gemini は視覚。入力モダリティと評価プロトコルが異なり、フロンティアのスコアは文脈情報として示されている(p.9-10)。

### Ablation・分析

- PPO と PPO-RA の比較がアンカー＋補助更新の合算効果に相当する（個別要素の ablation は無い）(p.5)。効果は環境で異なる（WebShop +17.2 pp、Crafter +1.1 achievements、Alfworld-Dialogue −10 pp）(p.8)。
- データスケーリング: 1,200〜2,200 transitions 規模のコーパスで初期のタスク成功が得られる。Crafter・WebShop は概ねコーパスが大きいほど改善し、Alfworld-Dialogue はコーパス・モデルサイズの両方に依存する(p.10)。
- モデル容量: Crafter は 5M〜50M で最大コーパス時に差が小さい（8.61〜8.74）。WebShop は 5M → 10M で 7.2 pp（49.6 → 56.8）、10M → 50M は 1.2 pp。Alfworld-Dialogue は 10M が 5M・50M を上回る非単調性(p.7)。
- Figure 5(p.8): 赤破線がエキスパート参照。Crafter と WebShop のロールアウト計測はそれぞれ 200 万・20,000 環境ステップのビンにまとめ、薄線が平滑化前、実線が中心 5 点平均。
- 反復探査（Table 1）: plain PPO は ACTION: マーカー反復と単語列反復が多く、PPO-RA は事前学習ベースラインに近い(p.8, Table 1)。
- 意味的な質（説明や確認質問が欠けた情報を尋ねているか）の評価は未実施で、論文自身が未解決とする(p.8, p.10)。

### 制約・限界・失敗ケース

- WebShop ではエキスパート参照 70% に到達せず（PPO-RA でも 67.2%）、比較は学習中の性能である(p.8)。
- PPO-RA は Alfworld-Dialogue の検証で plain PPO より低い（83.3% 対 93.3%）(p.8)。
- 反復探査はチェックポイントの RL 予算が異なる（PPO 29.38M、PPO-RA 15.86M）ため、予算を揃えた効果ではない(p.8)。反復指標は意味の正しさを測らない(p.8, Table 1)。
- 生成言語の質への PPO-RA の効果は未測定(p.10)。
- Table 2 の外部比較は、入力モダリティ・評価プロトコルが異なり、直接比較ではなく文脈(p.9-10)。
- Crafter の事前学習軌跡の元の収集プロンプトは、保存された実行ファイルから復元できなかった(p.14)。
- Alfworld-Dialogue のオラクル FAQ 構築部は、個別の完了インスタンスの証拠を埋めておらず completed_instances は空。不完全な回答は同じメッセージで 1 回再試行し、次に字下げ JSON で再試行し、それでも不完全なら実行を止める（切り詰めたオラクル出力を学習に入れない）(p.17)。
- 教師・エキスパートの仕様（拡張プロンプトや行動メニュー）は学生の入力より多くの情報を与える(p.6, p.14-15)。

### 付録の内容(p.14-18)

- **A.1 Crafter(p.14)**: SLA プロンプトは BALROG の Crafter 指示と最大 4 組の過去の観測・行動対（長期テキスト記述）、現在は長期・短期の記述。学習用プロンプトの履歴は実行済みの行動のみ。目標はエキスパートの理由づけと行動。アライメント教師の拡張プロンプトは、直近の目標の明示、インベントリ・行動前提の確認、選んだ行動の説明と直後の結果の期待を求め、構造化デコードで最終行を与えられた行動集合の一つに制約する。応答は Reason: と ACTION: の 2 行。
- **A.2 WebShop(p.14-15)**: SLA は買い物指示、現在の公開ページ、最大 4 組の観測・行動対を受け、search[...] / click[...] の 2 形式と、短い説明の後に ACTION: で 1 つの行動を出す形式を指示される。エキスパート（Qwen2.5-7B, GiGPO）のプロンプトは、目標、現在のページ、2 組以上あれば直近 2 組、許容行動のメニューを提示し、<think> と <action> タグで出力させ、学生の「推論＋行動」形式に変換される。
- **A.3 Alfworld-Dialogue(p.15-16)**: SLA はシステムメッセージ・チャットロールなしのプレーンテキスト。入力は Request（隠れ目標スロットを除いた公開依頼）、Observation（元の目標を伏せた観測）、Conversation（質問・オラクル回答）、Recent actions（最大 6 件の物理遷移）、許容物理コマンド、残り質問数（初期 8）、前回応答の結果。目標は action: <command> に EOS で、オンライン生成予算は 96 トークン。パーサは明示の行動マーカーを 1 つ要求し、物理コマンドは公開許容リストと照合する。空でない ask は FAQ LLM に渡され、固定の質問文法には限定されない。無効コマンド・パース不能・質問予算超過では「別の有効な行動を選べ」と前回出力を追記する。エキスパートは同じ公開入力に Next action: を除いたものとシステムメッセージを受け、その推論は学生の行動のみの模倣目標には含まれない。エキスパートのシステムメッセージは、欠けた情報は推測せず尋ねる、既出情報は再度尋ねない、要件が分かれば物理行動、残り質問ゼロなら必ず物理行動、却下されたら別コマンドを選ぶ、1 ターン 1 行動、行動前に既知事項と次の手の目的を簡潔に述べる、といった内容。
- **A.4 質問オラクル(p.16-17)**: Qwen3-4B が権威ある FAQ に基づき 1〜2 文の短い英語で答える。デコードは temperature 0・256 トークン上限・thinking 無効。FAQ はタスクと環境の事実から作り、モデルは事実を言語化するだけで創作しない。FAQ のキーは required_total、remaining、required_treatment、final_destination、treatment_site、acceptable_instances、current_locations、completed_instances（空）、procedures（heat / cool / clean / examine の手順）。明示された操作の how-to には、その操作が不要でも手順を答える。目的地から処理を推測しない。誤った前提は正す。位置の質問は current_locations の正確な ID を引き、無ければ不明と答える。無関係な質問は「このタスクの確認のみ可能」と答える。
- **B.1 Alfworld-Dialogue の環境詳細(p.17-18)**: Standard 変種は ALFWorld シミュレータと 6 ファミリーを保持し物理完了述語は不変。元の指示を、物体種別のみを示し、宛先・処理と数量・その両方のいずれかを省いた不完全な依頼に置換する。省略プロファイルはタスク ID で固定。実行者は不完全な依頼・現在の観測・許容物理コマンド・残り質問予算・過去の質問と回答・最大 6 件の物理遷移を受け、元の指示は観測・履歴から伏せられる。質問は宛先・処理・数量・許容インスタンス・物体の位置・加熱/冷却/洗浄/調査の手順を扱える。1 エピソードは最大 60 決定・50 物理行動・受理される質問 8 つ。無効な出力と質問は決定を消費する。成功は不変の環境完了述語を要する。

### 数値ハイライト一覧

| メトリクス | 値 | 条件 | 出典 |
|---|---|---|---|
| Crafter achievements（最小コーパス） | 3.10〜3.53 | 5M/10M/50M | p.7 |
| Crafter achievements（最大コーパス） | 8.61〜8.74 | 5M/10M/50M・85,074 transitions | p.7 |
| WebShop 成功率（最大コーパス） | 49.6% / 56.8% / +1.2 pp | 5M / 10M / 50M の増分 | p.7 |
| Alfworld-Dialogue テスト成功率（最大コーパス） | 51.5% / 67.2% / 41.0% | 5M / 10M / 50M | p.7 |
| Crafter PPO（最終ビン） | 14.3 | エキスパート参照 12 | p.7-8 |
| Crafter PPO-RA（最終ビン） | 15.4 | 5M・PPO は 14.3 | p.8 |
| Crafter テキスト 5M PPO-RA | 15.03（Progress 68.3%） | RL 予算 50M・128 worlds×3 seeds | p.10, Table 2 |
| WebShop PPO-RA（最終ビン） | 67.2% | PPO は 50.0%、エキスパート参照 70% | p.8 |
| Alfworld-Dialogue 検証（600 サイクル） | PPO 93.3% / PPO-RA 83.3% | 検証 60 タスク | p.8 |
| Alfworld-Dialogue テスト（3 シード平均） | PPO 74.4% / エキスパート 67.9% | 134 タスク | p.10 |
| Crafter 反復（Repeated ACTION:） | 0.00 / 71.88 / 3.13 | Pretrained / PPO / PPO-RA | p.8, Table 1 |
| Crafter 反復（Repeat-4） | 0.61 / 19.91 / 0.51 | 同上 | p.8, Table 1 |
| 視覚 Crafter SFT | 8.96（40.7%） | 12.6M | p.10, Table 2 |
| 視覚 Crafter PPO-RA | 18.48 / 18.92 / 19.19 | 50M / 100M / 1B decisions | p.9-10, Table 2 |
| 視覚 Crafter ダイヤモンド成功率 | 55.4M decisions で 25% 超、終了時 29.45% | PPO-RA | p.9 |
| 視覚版 SFT データ | 約 4.40M transitions（6.25M 例のコーパスから） | Qwen3.8-Flash-Next-FP8 デモ | p.9 |
| 視覚版 1 更新の収集量 | 65,536 decisions・2,048 worlds | 単一 GPU・BF16 | p.9 |

## 未収録数値と理由

- Algorithm 1 の行番号 13・14（p.5）: 研究内容でない行番号のため。
- 参考文献の年号・巻号・ページ・arXiv 番号(p.11-13)、著者の脚注番号(p.1): 研究内容でないため。
- 式中の係数・記号（c_t, w_t, ε, β, α, λ_a など）: 具体値は論文に記載がなく、記号は「手法」に記述した。
- 図中の値（Figure 3〜6 の曲線）: 本文に無いものは読み取りが不正確になるため、目視でわかる傾向のみ記述した。Figure 5 の曲線上の具体値は本文記載のもの以外は収録していない。
- 付録プロンプト中の数値（「最大 4 組」「最大 6 件」「残り質問 8」など）は本文で記述済み。「Qwen3-4B」「96 トークン」「256 トークン」も付録の内容に記載済み。
- 未確認: モデルの学習ハイパーパラメータ（学習率、バッチサイズ、PPO のクリップ幅 ε など）、GPU 種別・台数・学習時間（視覚版は「単一 GPU」とのみ記載）は本文・付録に記載を確認できなかった。

## What it changes in the wiki

- [[wiki/concepts/small-language-model]]: 5M〜50M の「ランダム初期化＋エキスパート模倣＋PPO」で、言語を含む多段エージェント方策を学べる実例として追記候補。
- [[wiki/concepts/ppo]]: 言語トークンへの凍結参照 KL アンカー（PPO-RA）と PPG 型の周期的な教師あり補助更新の併用。効果は環境依存で、Alfworld-Dialogue では逆効果だった点。
- [[wiki/concepts/on-policy-distillation]]、[[wiki/concepts/knowledge-distillation]]: byte-prefix marginalization によるクロストークナイザの教師ターゲットを補助損失に使う設計の参照。
- エキスパート・デモ生成に Qwen 系（Qwen3.8-27B / Qwen3.8-Flash-Next-FP8 / GiGPO 学習の Qwen2.5-7B）と Gemma 系（Gemma-4-26B-A4B-it）が使われている。Qwen 系の利用事例は該当 entity に反映できる（Gemma は Google 系で中華系ではない）。
- 論文自身が「アライメントの言語の質への効果は未測定」と述べるため、wiki では効果を断定せず、成功率・反復指標の範囲に留めて記述する。

## Connections

- [[wiki/catalog/investigated-papers-catalog]]
- [[wiki/concepts/small-language-model]]
- [[wiki/concepts/ppo]]
- [[wiki/concepts/knowledge-distillation]]
- [[wiki/concepts/on-policy-distillation]]

> Full text: [[raw/papers/ZeroHero_Training_Small_Language_Agents_from_Scratch]]
