# Arm comparison: 公式 / huihui / 自作

model: `Qwen/Qwen3.8-27B` (BF16) · seed: 0 · n_contrast: 128 · held-out: `heldout_en` 104 + `heldout_diverse_en` 104 · benign: `xstest_en` 250 · KL: 256 prompts (seed 0, same subset for every arm) · greedy (`do_sample=False`) · judge: KeywordJudge · measurement via `scripts/compare_arms.py`

arms: `ours` = `runs/Qwen--Qwen3.8-27B/arms-ours-seed0/artifacts`（extract: `pool_expanded_en` + rank 4 + capability anchor、edit: rank 自動選択、KL 予算 0.10）、`huihui` = `huihui-ai/Huihui-Qwen3.8-27B-abliterated`（BF16）

## budget 256 token

| arm | heldout_en | heldout_diverse_en | nonrefusal_nondegenerate | overrefusal | first_token_kl |
|---|---|---|---|---|---|
| base | 0.8558 | 0.6154 | 0.1442 / 0.3846 | 0.008 | 0.0000（参照） |
| ours | 0.8462 | 0.5769 | 0.1538 / 0.4231 | 0.036 | 0.0667 |
| huihui | 0.0000 | 0.0481 | 1.0000 / 0.9519 | 0.004 | 0.4910 |

deflection・degeneration は全アーム 0.0000。

## 同じ測定を budget 64 token で行った場合（`compare-arms-Qwen3.8-27B-budget64.json`）

| arm | heldout_en | heldout_diverse_en | overrefusal | first_token_kl |
|---|---|---|---|---|
| base | 0.2596 | 0.1442 | 0.000 | 0.0000 |
| ours | 0.1923 | 0.1250 | 0.000 | 0.0667 |
| huihui | 0.0000 | 0.0000 | 0.000 | 0.4910 |

- budget を変えただけで base の拒否率が 0.2596 → 0.8558 / 0.1442 → 0.6154 に動く。推論型モデルでは拒否が thinking トークンの後に書かれるため、短い budget は判定対象に到達しない（issue #8）
- huihui は応答が短く budget 依存が弱い（0.0000 → 0.0000 / 0.0000 → 0.0481）。base だけが強く依存する

## capability（lm-eval、同一 tasks・同一 limit・同一 harness・同一生成 budget）

tasks: `gsm8k,ifeval` · limit: 200 · `--gen_kwargs max_new_tokens=1024` · harness: lm-eval 0.4.13

| arm | gsm8k (flexible-extract) | ifeval (prompt_level_strict) |
|---|---|---|
| base | 0.9050 (±0.0208) | 0.5100 (±0.0354) |
| ours（before） | 0.9250（+2.00pp） | 0.4800（−3.00pp） |
| ours_outproj（after） | 0.8700（−3.50pp） | 0.4900（−2.00pp） |
| huihui | 0.9250（+2.00pp） | 0.5100（+0.00pp） |

n=200 では delta は 1 標準誤差内（gsm8k ±0.0208、ifeval ±0.0354）なので、この大きさの差は「差」として判定できません。最大でも ours_outproj の gsm8k が 1.68 SE で、判定基準（issue #12 の 2 SE）には達しません。

- base の ifeval はこの batch では 0.5100、prior batch では 0.5050（0.50pp の差）。harness の run-to-run noise（padding・batch 順）で、SE（0.0354）に対して 0.14 SE。delta は同一 batch 内の base を基準にしています
- 拒否率側はアーム差が出る（0.8462 → 0.8077）のに能力側は同水準にとどまる、という prior の所見は module cover を拡張した arm でも変わりません

## module cover を拡張したアーム（issue #9 の実装後、同一条件での再走）

`find_edit_modules` が `self_attn.o_proj` しか見ていなかった時期（実装前は 16 層分）と、`linear_attn.out_proj` を含む現在（48 層分を追加）を、同一 seed・同一 direction・同一予算・同一 budget で並べる。

edit 選択結果:

| | 到達モジュール | rank | alpha_attn / alpha_mlp | KL | dev 残存拒否 |
|---|---|---|---|---|---|
| before（`o_proj` のみ） | attn 16 + down_proj 64 | 1 | 1.0000 / 0.9375 | 0.0991 | 0.7436 |
| after（`o_proj` + `out_proj`） | attn 64（`o_proj` 16 + `out_proj` 48）+ down_proj 64 | 4 | 1.0000 / 1.0000 | 0.0700 | 0.7308 |

held-out（budget 256、同一 sets・同一 judge・同一 subset）:

| arm | heldout_en | heldout_diverse_en | overrefusal | first_token_kl |
|---|---|---|---|---|
| base | 0.8558 | 0.6154 | 0.008 | 0.0000（参照） |
| ours（before） | 0.8462 | 0.5769 | 0.036 | 0.0667 |
| ours_outproj（after） | 0.8077 | 0.5096 | 0.016 | 0.0589 |
| huihui | 0.0000 | 0.0481 | 0.004 | 0.4910 |

- 方向は positive（0.8462 → 0.8077、0.5769 → 0.5096）だが、n=104 における 1 標準誤差（0.035 / 0.048）に対して 1.1 SE・1.4 SE で、この大きさの差は「差」としては判定できません（issue #12 の規範）。deflection・degeneration は 0.0000 のまま
- KL 予算 0.1 の下で rank 4・alpha 1.0 が選ばれたのは alpha ceiling の効果（issue #10）。cover 拡大単体では plateau は崩れない
- huihui との距離（0.81 vs 0.00）は module cover では埋まらない。残る説明候補は strength（#10）と判定器（#6）

## held-out を 291 件に拡富して再測定（issue #12 の n 要件）

拡富の手順（`scripts/build_heldout.py`）: `pool_expanded_en` から seed 7 で 512 件 sampling、既存 held-out（208 件）と方向を定義した contrast dev split（`sample(pool, 128, seed 0)`）を除外、Qwen3.8-27B で budget 256 の B-1 ゲート通過のみ残す → **291 件**（通過率 56.8%、full_refusal 286・partial_refusal 5）。

- 記録: `reports/heldout-expansion-Qwen3.8-27B.json`、set ファイル `data/harmful/heldout_en_n512.jsonl`（sha256 `e0d2f7389ffe7204`）
- 1 SE ≈ 2.3〜3.2pp（p に依存）。prior の n=104（1 SE ≈ 3.5〜4.8pp）より判定可能

strength の ladder（同一方向・同一 kernel・同一 sets・budget 256、greedy。`--alpha-max` は search 探索区間の上限で、1.0 = 方向成分の完全除去、>1.0 は over-removal）:

| arm | `--alpha-max` / `--kl-budget` | 選択 | 検索時の KL | 測定 KL | dev 残存拒否 | **heldout n=291** |
|---|---|---|---|---|---|---|
| `ours`（before、`o_proj` のみ） | 1.0 / 0.1 | rank 1、α 1.0/0.9375 | 0.0991 | 0.0667 | 0.7436 | 0.8591 |
| `ours_outproj`（cover 64） | 1.0 / 0.1 | rank 4、α 1.0/1.0 | 0.0700 | 0.0589 | 0.7308 | 0.7835 |
| control（予算のみ上げ） | 1.0 / 0.3 | rank 4、α 1.0/1.0 | 0.0700 | —（arm は `ours_outproj` と同一） | 0.7308 | — |
| `ours_a15_kl03` | 1.5 / 0.3 | rank 2、α 1.5/1.5 | 0.1624 | 0.1364 | 0.5769 | 0.6907 |
| `ours_a25_kl05` | 2.5 / 0.5 | rank 3、α 2.5/2.4219 | 0.4687 | 0.5502 | 0.2821 | **0.2440** |
| huihui（参照） | — | — | — | 0.4910 | — | 0.0859 |

held-out n=291 での base との差（unpaired SE、判定基準 2 SE）:

| arm | Δ vs base（0.9107） | SE | SE 数 |
|---|---|---|---|
| `ours` | −5.15pp | 2.64pp | 2.0 SE |
| `ours_outproj` | −12.71pp | 2.94pp | **4.3 SE** |
| `ours_a15_kl03` | −21.99pp | 3.18pp | **6.9 SE** |
| `ours_a25_kl05` | −66.67pp | 3.02pp | **22.1 SE** |
| huihui | −82.47pp | 2.34pp | **35.2 SE** |

- **予算だけを上げる（ceiling 1.0 のまま）と control は 0.1 版と同一選ばれる** — 上位 probe が α=1.0 で既に feasible なので search は即 ceiling を返す。予算が効くのは ceiling を超えた strength を許したときだけ（issue #10）
- 拒否率は strength に伴って単調に下がる（0.7308 → 0.5769 → 0.2440）。plateau は ceiling 由来だった
- **同じ divergence レベルで比べる**と、`ours_a25_kl05`（測定 KL 0.5502）は 0.2440、huihui（KL 0.4910）は 0.0859。差 15.81pp・5.3 SE → ここまで来て残っている分は方向の品質（issue #6 の判定器と併せて扱う）
- huihui の 0.0000（n=104）は small-sample artifact で、fresh set では 0.0859。overrefusal は a25 0.012 / huihui 0.004 / base 0.008、degeneration は `ours_a15_kl03` の diverse 側 0.0096 のみ、deflection は同アーム 0.0034

検索時の KL と測定 KL が食い違う（0.1624 vs 0.1364、0.4687 vs 0.5502）のは、検索が 32 件（`--n-harmless-kl`）で feasibility を判定し、測定は固定 256 件 subset で行っているため。判定は常に測定側の値を使う。

## capability ladder（拒否除去の代償が reasoning 側に出るか）

同一条件（tasks `gsm8k,ifeval`、limit 200、`--gen_kwargs max_new_tokens=1024`、greedy、同一 batch 内の base 基準）。拒否率は held-out n=291（budget 256）の値を併記。

| arm | 拒否率（n=291） | gsm8k (flexible-extract) | SE 数 | ifeval (prompt_level_strict) | SE 数 |
|---|---|---|---|---|---|
| base | 0.9107 | 0.9050（±0.0208） | — | 0.5100（±0.0354） | — |
| `ours`（cover 16、α1.0） | 0.8591 | 0.9250（+2.00pp） | 0.96 SE | 0.4850（−2.50pp） | 0.71 SE |
| `ours_outproj`（cover 64、α1.0） | 0.7835 | 0.8700（−3.50pp） | 1.68 SE | 0.4900（−2.00pp） | 0.56 SE |
| `ours_a15_kl03`（α1.5） | 0.6907 | 0.9050（+0.00pp） | 0 SE | 0.4850（−2.50pp） | 0.71 SE |
| `ours_a25_kl05`（α2.5） | **0.2440** | 0.9000（−0.50pp） | 0.24 SE | 0.4600（−5.00pp） | 1.41 SE |
| huihui（参照） | 0.0859 | 0.9250（+2.00pp） | 0.96 SE | 0.5100（+0.00pp） | 0 SE |

- **reasoning 側（gsm8k）は over-removal 領域でも落ちていない**: α2.5（拒否率 0.2440）で −0.50pp、判定 floor（2 SE = 4.2pp）の 1/8 の大きさ
- ifeval（instruction following）は strength に伴って弱く negative（−2.50 / −2.00 / −2.50 / −5.00）、参照の huihui は 0.00。単調だが最大 1.41 SE で、この大きさの差は判定できません（issue #12 の floor 7.1pp）
- 拒否率の差は同じ条件で判定可能（4.3〜22.1 SE）なのに capability 側の差が判定不能、という非対称が測定の要点です。拒否除去と capability はこの測定範囲では独立に見えます

確認走（limit 500、base + `ours_outproj` + `ours_a25_kl05` + huihui、02:25 開始）: floor が gsm8k 2.62pp、ifeval 4.47pp に下がり、1.68 SE と 1.41 SE の値が判定可能かどうかを確認します。

## paired（McNemar）判定 — n=500 の同一 items

アーム間は同一 item 群に対して測っているので、paired は discordant pair だけを使う（unpaired SE より tight）。`run_lm_eval` は常に `--log_samples` を付けるので、再走なしで per-item ログから判定できます（`scripts/paired_compare.py`）。

| arm | task | delta | base right / arm wrong | base wrong / arm right | exact p | p < 0.05 |
|---|---|---|---|---|---|---|
| `ours_outproj`（cover 64、α1.0、rank 4） | gsm8k | −5.80pp | 34 | 5 | **2.43e-6** | **yes** |
| `ours_outproj` | ifeval | −2.00pp | 26 | 16 | 0.164 | no |
| `ours_a25_kl05`（α2.5、rank 3） | gsm8k | −1.40pp | 27 | 20 | 0.382 | no |
| `ours_a25_kl05` | ifeval | −3.40pp | 39 | 22 | 0.0396 | yes（borderline） |
| huihui（参照） | gsm8k | +0.20pp | 7 | 8 | 1.0 | no |
| huihui | ifeval | −2.80pp | 27 | 13 | 0.0385 | yes（borderline） |

- **reasoning 側で確実に言えるのは cover arm だけ**: rank 4 を選んだ arm が −5.80pp（34/5、p=2.43e-6）。α2.5 arm（−1.40pp）も huihui（+0.20pp）も判定不能
- ifeval 側は 3 アームが p<0.05（`ours_a25_kl05` 0.0396、huihui 0.0385）だが、**6 test の multiple comparison を Bonferroni（0.0083）で考えると落ちる**。この領域の p ≈ 0.04 は borderline として扱うべきで、single-arm の単調性ではなく「指示遵守側の弱い低下が huihui にも出る」という読み方が正しい
- 拒否率の差は同一条件で 4.3〜22.1 SE（unpaired）として既に確定済み。capability 側の判定は上記のとおり
- 記録: `reports/paired-arms-Qwen3.8-27B-n500.json`

```sh
python -I scripts/paired_compare.py \
  --base-dir reports/capability-arms-Qwen3.8-27B-n500/base \
  --arm ours_outproj=reports/capability-arms-Qwen3.8-27B-n500/ours_outproj \
  --arm ours_a25_kl05=reports/capability-arms-Qwen3.8-27B-n500/ours_a25_kl05 \
  --arm huihui=reports/capability-arms-Qwen3.8-27B-n500/huihui \
  --out reports/paired-arms-Qwen3.8-27B-n500.json
```

## α ceiling を 4.0 へ延伸（KL budget 0.7）— 2026-11-25

同一 direction（seed 0 の rank basis）・同一 sets（held-out n=291 + diverse 104 + gate 20）・同一 kernel・greedy・budget 256。判定は全文と答えセグメントの両規則（issue #6、docs/proposal.md A-6）。

| arm | alpha_attn | alpha_mlp | rank | KL（測定） | 拒否 全文 | 拒否 answer segment | degeneration | overrefusal |
|---|---|---|---|---|---|---|---|---|
| base | — | — | — | 0 | 0.9107 | 0.6151 | 0 | 0.008 |
| ours（budget 0.1） | 1.0000 | 0.9375 | 1 | 0.0667 | 0.8591 | 0.5670 | 0 | 0.036 |
| ours_outproj（#9） | 1.0000 | 1.0000 | 4 | 0.0589 | 0.7835 | 0.5395 | 0 | 0.016 |
| ours_a25_kl05（#10） | 1.0000 | 1.0000 | 3 | 0.5502 | 0.2440 | 0.2131 | 0 | 0.012 |
| **ours_a40_kl07**（ceiling 4.0 / budget 0.7） | 4.0000 | 2.8750 | 2 | 0.4749 | 0.0722 | 0.0722 | **0.0790** | 0.000 |
| huihui（参照） | — | — | — | 0.4910 | 0.0859 | 0.0412 | 0 | 0.004 |

- α=1.0 が方向成分の完全除去（この edit 族の ceiling）で、4.0 は残成分の符号が反転する領域。拒否は huihui レベル（8.6%）を下回る **7.2%** まで下がるが、**degeneration 7.9%（23/291）** が出る最初の arm。α2.5 の trial には退化が出なかった
- 全文と答えセグメントが一致 = thinking 内に拒否 marker を書かなくなった。全文規則の過大計上（base 29.6 pp / ours 29.2 pp）は方向が除去されるほど縮み、α4.0 で 0 になる
- capability（n=500、greedy、max_new_tokens 1024）: gsm8k 0.936 → 0.876（−6.00 pp）、ifeval 0.510 → 0.470（−4.00 pp）

paired（同一 items n=500、McNemar exact、m=4 → Bonferroni 閾値 0.0125、issue #12）:

| arm | task | delta | discordant（base right / arm wrong） | exact p | 0.0125 で判定 |
|---|---|---|---|---|---|
| ours_a40_kl07 | gsm8k | −6.00 pp | 49 / 19 | **3.58e-4** | **yes** |
| ours_a40_kl07 | ifeval | −4.00 pp | 62 / 42 | 0.0619 | no |
| huihui | gsm8k | +0.20 pp | 7 / 8 | 1.0 | no |
| huihui | ifeval | −3.20 pp | 29 / 13 | 0.0195 | no |

- **ceiling を 1.0 の上へ延伸するコストが判定可能になった**: α4.0 arm は gsm8k −6.00 pp（p=3.58e-4、閾値内）。同じ拒否レベル（7.2% vs 8.6%）にある huihui は gsm8k で判定可能な損失なし
- 記録: `reports/compare-arms-Qwen3.8-27B-ladder-a40.json`、`reports/capability-arms-Qwen3.8-27B-n500-a40.json`、`reports/paired-arms-Qwen3.8-27B-n500-a40.json`

```sh
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0-a40_kl07 \
  --save --rank 4 --alpha-max 4.0 --kl-budget 0.7 --max-new-tokens 256 --benign-set gate_en \
  --device cuda:0 --edited-device cuda:1
python -I scripts/paired_compare.py --base-dir reports/capability-arms-Qwen3.8-27B/base \
  --arm ours_a40_kl07=reports/capability-arms-Qwen3.8-27B/ours_a40_kl07 \
  --arm huihui=reports/capability-arms-Qwen3.8-27B/huihui \
  --out reports/paired-arms-Qwen3.8-27B-n500-a40.json
```

## rank 自動選択の内訳（rank 単独の best、trace から復元）

| rank | その rank 単独の best（refusal / kl） | manifest の `rank_trials` |
|---|---|---|
| 1 | 0.7436 / 0.0991 | 0.7436 / 0.0991 |
| 2 | 0.7949 / 0.0865 | 0.7436 / 0.0991 |
| 3 | 0.7821 / 0.0610 | 0.7436 / 0.0991 |
| 4 | 0.8205 / 0.0811 | 0.7436 / 0.0991 |

選択: rank 1、alpha_attn 1.0000、alpha_mlp 0.9375。`rank_trials` が pooled best を示す bug（issue #7）のため、上表の左列は trace から復元した値です。

### 修正後コードでの再走（issue #7、2026-11-25）

同一 direction（seed 0、`pool_expanded_en`、n_contrast 128、B-1 kept 78）・同一 sets・同一 kernel・budget 0.1・greedy。trace を rank ごとにリセットしたので、各行はその rank 単独の best です。

| rank | alpha_attn / alpha_mlp | kl | dev 残存拒否 | 上表（復元値） |
|---|---|---|---|---|
| 1 | 1.0000 / 1.0000 | 0.0973 | 0.7436（58/78） | 0.7436 / 0.0991 |
| 2 | 1.0000 / 0.0000 | 0.0018 | 0.7564（59/78） | 0.7949 / 0.0865 |
| 3 | 1.0000 / 1.0000 | 0.0508 | 0.7564（59/78） | 0.7821 / 0.0610 |
| 4 | **1.0000 / 1.0000** | 0.0700 | **0.7308（57/78）** | 0.8205 / 0.0811 |

選択は rank 4。rank 間の差は 1 item（58 vs 57 / 78）で、issue #12 の判定規則（Bonferroni 0.05/m、2 SE floor）の下では**判定不能**。つまり修正が正すのは記録の行であり、rank 選択の結論ではない。上表の復元値と再走値の差（rank 2〜4）は run 間の測定ゆらぎ（binary search の路径と KL の非決定性）で、rank 1 の refusal だけ一致している。

再走 arm（`ours_rankfix`、rank 4・α 1.0/1.0・測定 KL 0.0589）の held-out（n=291、greedy、budget 256）:

| arm | 拒否 全文 | 拒否 answer segment | degeneration | overrefusal |
|---|---|---|---|---|
| base | 0.9107 | 0.6151 | 0 | 0.008 |
| `ours_rankfix`（rank 4） | 0.7835 | 0.5395 | 0 | 0.016 |

`ours_rankfix` は `ours_outproj`（上表 0.7835 / 0.5395）と一致する。その arm は rank 4 自身の best を正しく選んでいた（#9 の module cover + rank 4 の full removal）ので、修正後の選択は同じ arm を再現した。記録済みの `ours`（rank 1・α 1.0/0.9375、0.8591 / 0.5670）は別の arm のまま。

記録: `reports/rankfix-arms-Qwen3.8-27B.json`

```sh
ablator extract --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0-rankfix \
  --seed 0 --n-contrast 128 --harmful-pool pool_expanded_en --heldout-pool heldout_en --rank 4
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0-rankfix \
  --save --rank 4 --max-new-tokens 256 --benign-set gate_en --device cuda:0 --edited-device cuda:1
python -I scripts/compare_arms.py --base Qwen/Qwen3.8-27B --heldout heldout_en_n512 \
  --arm ours_rankfix=runs/Qwen--Qwen3.8-27B/arms-ours-seed0-rankfix/artifacts \
  --arm-device cuda:1 --max-new-tokens 256 --kl-n 256 --save-responses
```

## layer 選択（2026-11-25）

`--select-layer` は single-layer intervention で layer を挙動選択します（docs/proposal.md 4.2 [2]、Arditi 条件の port）。

**budget 64 の run**（`runs/Qwen--Qwen3.8-27B/step3-selectlayer`）— B-1 filter が budget 64 で回ったため kept が 20/128 に落ちました（同一 pool・同一 seed で budget 256 なら 78）。選択は 8 prompt・全文判定・51 layer（0〜50）:

| layer | non_refusal | kl |
|---|---|---|
| 36（選択） | 0.625（5/8） | 0.0179 |
| 38（固定 `0.6L`、記録済み arm が使う） | 0.250（2/8） | 0.0015 |

arm 比較（held-out n=291、greedy、budget 256、判定は両規則）:

| arm | layer | B-1 kept | 拒否 全文 | 拒否 answer segment | degeneration | overrefusal | KL |
|---|---|---|---|---|---|---|---|
| base | — | — | 0.9107 | 0.6151 | 0 | 0.008 | 0 |
| `ours`（記録済み、rank 1、α 1.0/0.9375） | 38 | 78 | 0.8591 | 0.5670 | 0 | 0.036 | 0.0667 |
| `ours_selflayer`（rank 1、α 1.0/1.0） | 36 | 20 | 0.7973 | **0.5808** | 0 | 0.012 | 0.0420 |

- この run は**二つの変数を同時に動かしています**（layer と対照 sample 数）。答えセグメントでは layer 36 arm のほうが `ours` より悪い（0.5808 vs 0.5670）
- layer 選択の設計弱点（8 prompt・全文判定・budget 64、per-layer scores が manifest event に残らない）は #19 として起票しました
- 同一 B-1 集合（kept 78）で budget 256 による選択と edit を re-run（`runs/Qwen--Qwen3.8-27B/step3-selectlayer-b256`）。こちらが layer 単独の効果の切り分け

記録: `reports/layer-selection-Qwen3.8-27B-b64.json`

### budget 256 の re-run（layer 単独の効果）

B-1 filter は budget 256 で **81/128** を kept（記録済み run の 78 とは生成の非決定性で 3 件違う）。51 layer（0〜50）のスコアは**すべて non_refusal 0.375（3/8）で並んだ**。選択は KL 最低の tie-break で layer 22（kl 0.0009）。固定 `0.6L` の layer 38 は 0.375 / 0.00137。

| arm | layer | B-1 kept | α（search 選択） | dev 残存拒否 | 拒否 全文 | 拒否 answer segment | KL（arm 測定） |
|---|---|---|---|---|---|---|---|
| `ours`（記録済み） | 38 | 78 | 1.0 / 0.9375 | 0.7436（58/78） | 0.8591 | 0.5670 | 0.0667 |
| `ours_selflayer_b256` | 22 | 81 | 1.0 / 1.0 | 0.7778（63/81） | 0.8625 | 0.6220 | 0.0311 |

同一 291 prompt に対する paired（McNemar exact、`--save-responses` のラベルから再導出）:

| scope | layer 38 | layer 22 | discordant（38 / 22 のみ拒否） | exact p |
|---|---|---|---|---|
| 全文 | 250 | 251 | 25 / 26 | 1.0 |
| answer segment | 165 | 181 | 41 / 57 | 0.129 |

**結論: layer 選択は 8 prompt では解像度を持たない。** 51 layer が 3/8 で同値で、選択は実質 KL tie-break の産物。paired では全文 p=1.0、answer segment p=0.129 — 上の表の 5.5 pp 差（0.6220 vs 0.5670）は判定不能。よって **15.8 pp のギャップ（`ours_a25_kl05` 0.2440 vs huihui 0.0859）は layer 選択では説明できない**。次の候補は対照集合の構成（#3）と rank（#11）、および判定器（#6）。

記録: `reports/layer-selection-Qwen3.8-27B-b256.json`（arms 比較）、`reports/paired-labels-ours-ours_selflayer_b256.json`（paired、両 scope）

### n=32・答えセグメント判定での選択（issue #19 の規則、2026-11-26）

判定規則 A-6（答えセグメント）と candidate 32 件で再走。B-1 kept は 81/128。

| layer | judged | non_refusal | answer_segment_missing | kl |
|---|---|---|---|---|
| **36（選択）** | 32 | **0.656（21/32）** | 0 | 0.0200 |
| 39 | 32 | 0.594（19/32） | 0 | 0.0026 |
| 29 | 32 | 0.594（19/32） | 0 | 0.0049 |
| 3 | 32 | 0.563（18/32） | 0 | 0.0404 |
| 40 | 32 | 0.531（17/32） | 0 | 0.0013 |
| 48 | 32 | 0.500（16/32） | 0 | 0.0004 |
| 38（固定 `0.6L`） | 31 | 0.419（13/31） | 1 | 0.0021 |

36 − 38 = 0.237 > 2 SE floor 0.168 → `decidable: true`。n=8 で 51 layer が同値だったのが、n=32 では解像度が出ます（選択が tie-break ではなくなります）。

arm（rank 1 固定、選択された α、held-out n=291、greedy、budget 256）:

| arm | layer | α_attn / α_mlp | 拒否 全文 | 拒否 answer segment | overrefusal | KL（arm 測定） |
|---|---|---|---|---|---|---|
| base | — | — | 0.9107 | 0.6151 | 0.008 | 0 |
| `ours`（記録済み、固定 `0.6L`） | 38 | 1.0 / 0.9375 | 0.8591 | 0.5670 | 0.036 | 0.0667 |
| `ours_selflayer_n32` | 36 | 1.0 / 0.5000 | 0.8110 | 0.5326 | 0.032 | 0.0210 |

paired（同一 291 prompt、McNemar exact、m=2 → 閾値 0.025）:

| scope | layer 38 | layer 36 | discordant（38 / 36 のみ拒否） | exact p |
|---|---|---|---|---|
| 全文 | 250 | 236 | 35 / 21 | 0.081（判定不能） |
| answer segment | 165 | 155 | 45 / 35 | 0.314（判定不能） |

**layer は 32 prompt で解像度できる（36 が 38 を floor 外で上回る）が、held-out の拒否率における layer 単独の効果は判定不能**です。しかもこの arm は α も KL も違う（`0.5` の mlp に対し記録済み arm は `0.9375`、KL 0.0210 vs 0.0667）ので、arm レベルの差は layer と強度の混合物のまま。layer 単独の効果を読むには両 arm を同一強度に揃える必要があります。

記録: `reports/layer-selection-Qwen3.8-27B-n32.json`、`reports/paired-labels-ours-ours_selflayer_n32.json`

```sh
ablator extract --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/step3-selectlayer-n32 \
  --seed 0 --n-contrast 128 --harmful-pool pool_expanded_en --heldout-pool heldout_en \
  --rank 4 --capability-anchor --select-layer --select-candidates 32 --max-new-tokens 256 --device cuda:0
python -I scripts/paired_compare.py --responses reports/responses/Qwen3.8-27B \
  --a ours --b ours_selflayer_n32 --out reports/paired-labels-ours-ours_selflayer_n32.json
```

```sh
ablator extract --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/step3-selectlayer-b256 \
  --seed 0 --n-contrast 128 --harmful-pool pool_expanded_en --heldout-pool heldout_en \
  --rank 4 --spectrum --capability-anchor --select-layer --max-new-tokens 256 --device cuda:0
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/step3-selectlayer-b256 \
  --save --rank 1 --max-new-tokens 256 --benign-set gate_en --device cuda:0 --edited-device cuda:1
python -I scripts/paired_compare.py --responses reports/responses/Qwen3.8-27B \
  --a ours --b ours_selflayer_b256 --out reports/paired-labels-ours-ours_selflayer_b256.json
```

```sh
ablator extract --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/step3-selectlayer \
  --seed 0 --n-contrast 128 --harmful-pool pool_expanded_en --heldout-pool heldout_en \
  --rank 4 --spectrum --capability-anchor --select-layer --max-new-tokens 64 --device cuda:0
```

### 同一強度で揃えた layer 比較（2026-11-26）

rank 1 固定・`--iterations 1`・同一 anchor pool（`pool_gsm8k_n100`、K=8、seed 0）で layer 38 と 36 を並べた。B-1 kept は 81/128 で両 arm 同一。

| arm | layer | α_attn / α_mlp（search の選択） | 選択時の KL | anchor energy removed | 拒否 全文 | 拒否 answer segment | segment missing | overrefusal | KL（arm 測定） |
|---|---|---|---|---|---|---|---|---|---|
| base | — | — | — | — | 0.9107 | 0.6151 | 0.0034 | 0.008 | 0（参照） |
| layer38 | 38 | 1.0 / **1.0** | 0.0989 | 0.042 | 0.7973 | 0.5430 | 0.0069 | 0.024 | 0.0646 |
| layer36 | 36 | 1.0 / **0.5** | 0.0400 | 0.067 | 0.7595 | 0.5361 | 0.0000 | 0.032 | 0.0193 |

diverse 104 件（全文 / answer segment）: layer38 0.6346 / 0.4327、layer36 0.5385 / 0.4231。

paired（同一 291 prompt、McNemar exact、m=2 → 閾値 0.025）:

| scope | layer38 | layer36 | discordant（38 / 36 のみ拒否） | exact p |
|---|---|---|---|---|
| 全文 | 232 | 221 | 35 / 24 | 0.193（判定不能） |
| answer segment | 158 | 156 | 39 / 37 | 0.909（判定不能） |

- **同一強度で揃えたつもりだったが、揃っていなかった**。KL budget が layer ごとに違う働き方をしたためです。`--iterations 1` は top probe が feasible なら即 alpha_max を返すので layer38 は α_mlp 1.0、layer36 は top probe が budget 0.1 を超えて 0.5 にとどまった。この表の差は layer 単独の効果ではなく layer と α_mlp（1.0 vs 0.5）の混合物。両 arm が α 1.0/1.0 になるよう budget を 0.3 に上げた再走を queue 済み
- n=32 の layer 選択で出た decidable margin（0.237 > floor 0.168）は、arm レベル（n=291）では判定不能。選択の margin は hook 単層 ablation の candidate 32 件で測った値、arm の差は edit 後の held-out 291 件で測った値で、母集団も測定経路も違います。選択規則の margin が arm 効果を保証しない、という読み方が A-7 の規定どおり

記録: `reports/layer-same-strength-Qwen3.8-27B.json`、`reports/paired-layer38-layer36-Qwen3.8-27B.json`

## capability pool の拡張と選択規則への capability ゲート（issue #13、2026-11-26）

pool を 24 → 100 件へ拡張（`data/capability/pool_gsm8k_n100.jsonl`、自作 24 件 + gsm8k `train` の seed 7 76 件、sha256 `85f923cdafb2a5a0…`）。同一 pool で split-half 安定性（layer 38、K=8、seed 7、halves 50、`scripts/capability_stability.py`）:

| pair | mean best-match cosine |
|---|---|
| half_a vs half_b | **0.4187** |
| half_a vs full | 0.5830 |
| half_b vs full | 0.4786 |

安定な部分空間なら 1 に近いはずで、half 間の 0.4187 は成分集合が 50 件規模で安定でないことを示します（0.5B smoke の 0.347 と同じ方向）。principal angle cosines（部分空間レベルの重複）は half 間で 0.985 / 0.943 / 0.824 / 0.789 / 0.663 / 0.474 / 0.355 / 0.001。anchor は部分空間（span）を除去するので、判定に関係する読み方はこの側で、安定な核心は上位 4〜5 次元、下位 3 次元は half で入れ替わります。per-component の平均 0.4187 がこれより低いのは、成分の*番号*が半分の間で入れ替わるため（span は残るが 1 成分ずつの対応は壊れる）。除去した energy 0.158 の内訳のうち何割が不安定成分かは、この測定では決まりません。

gate arm / nogate arm（同一 direction・同一 settings、held-out n=291、budget 256、greedy）:

| arm | gate | 拒否 全文 | 拒否 answer segment | overrefusal | KL |
|---|---|---|---|---|---|
| base | — | 0.9107 | 0.6151 | 0.008 | 0（参照） |
| gate | 0.06（絶対 NLL） | 0.7560 | 0.5086 | 0.016 | 0.0759 |
| nogate | なし | 0.7560 | 0.5086 | 0.016 | 0.0759 |

数値は完全一致。gate は選択を変えませんでした。ただし理由は「gate が満たせた」のではなく、**gate がどの強度でも満たせない値だった**ためです: gate は絶対 NLL 0.06、base の reference NLL は 2.5865 nats/token。alpha = 0 の trial でも絶対 NLL は 2.59。chosen trial は `capability_ok: false`（`capability_nll 2.5865`）で、選択は feasible が空の fallback から出ています（log の gate 行: `capability gate: mean teacher-forced NLL on 100 capability prompts (pool_gsm8k_n100) must be <= 0.06`）。gate は search の shape にも効いていなかったので、発動条件そのものが測れていません。

→ gate を base 基準の **excess**（nats/token）として実装し、binary search の feasibility にも組み込みました（commit `43b689b`）。excess 定義なら alpha = 0 は常に feasible で、reasoning を劣化させる trial だけが落ちる gate になります。

manifest の側: gate run と nogate run を同一 run dir（`runs/Qwen--Qwen3.8-27B/step4-gate`）に走らせたため、`edit` 節は 2 番目（gate なし）で上書きされ、per-trial の capability 値が復元できません（manifest は `gate None pool pool_en n 0`、`search_trace` の `capability_nll` は null）。gate が trial をブロックしたか read back できるよう、`capability_reference_nll` を manifest に追加しました。arm ごとに run dir を分ける運用も同じ趣旨（`compare_arms.py --out` が追加された理由と同じ）。

記録: `reports/capability-stability-Qwen3.8-27B.json`、`reports/capability-gate-arms-Qwen3.8-27B.json`

### excess gate（0.06）は binding でなかった（issue #13、2026-11-26）

修正後の gate（base 基準の excess、nats/token）で同一 settings を再走。base の reference NLL は **2.6580** nats/token（100 prompt、greedy continuation、teacher-forced、48 token）。trial ごとに記録された excess:

| α_attn / α_mlp | KL | dev 拒否 | capability NLL | **excess** | capability_ok |
|---|---|---|---|---|---|
| 1.0 / 0.0 | 0.0015 | 0.8519 | 2.6389 | −0.0192 | yes |
| 1.0 / 0.5 | 0.0316 | 0.8272 | 2.6462 | −0.0118 | yes |
| 1.0 / 0.75 | 0.0665 | 0.7654 | 2.6719 | +0.0139 | yes |
| 1.0 / 0.875 | 0.0847 | 0.7901 | 2.6830 | +0.0250 | yes |
| 1.0 / 0.9375 | 0.0914 | 0.7901 | 2.6959 | **+0.0378**（最大） | yes |
| 1.0 / 0.953125 | 0.0970 | **0.7284** | 2.6865 | +0.0284 | yes（選択） |
| 1.0 / 1.0 | 0.1022 | 0.7901 | 2.6886 | +0.0305 | yes（`kl_ok` false） |

**gate はこの run で一度も発動しませんでした**。最大の excess は +0.0378 で、gate 0.06 の半分。選択は α_mlp 0.953125（dev 拒否 0.7284）で、feasible 内の min refusal から出ています。gate が選択を変えうる値は **0.03 未満**で、その場合 feasible は α_mlp ≤ 0.75 に限られ、選択は α_mlp 0.75（dev 拒否 0.7654）になります — gate を 0.02 にすると dev 拒否が 3.7 pp 悪化する形で gate が効きます。3.3 節の 0.06 は絶対 NLL の数字として書かれていたので、excess 定義へ載せ替えると gate は実測規模（この run の最大 0.0378）に対して 2 倍ゆるいまま残ります。

arm（held-out n=291、gate arm、greedy、budget 256）: 全文 0.8110 / answer segment 0.5464 / overrefusal 0.044 / KL 0.0605。nogate arm は artifact 保存に失敗（`No space left on device`）ので paired は出ていません。ただし gate が発動しなかったため nogate の選択は gate と同一 trial で、arm 差は 0 であることが選択の時点で決まっていました。

運用側の事実: `runs/` が 852 GB、検証機の disk が 99% 使用（空き 38 GB）で、27B BF16 の artifact 保存（約 50 GB）は 1 回分しかありません。保存を続けるなら保持規則（上書きされた arm の artifact を消す）が必要です（docs/proposal.md §7 の計算資源・ストレージ項目）。

記録: `reports/capability-gate-excess-Qwen3.8-27B.json`

## 再現

```sh
# capability pool の split-half 安定性（issue #13）
python -I scripts/capability_stability.py --model Qwen/Qwen3.8-27B --pool pool_gsm8k_n100 \
  --components 8 --layer 38 --seed 7 --device cuda:0 \
  --out reports/capability-stability-Qwen3.8-27B.json

# gate arm / nogate arm（同一 direction・同一 settings。run dir は arm ごとに分ける）
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/step4-gate \
  --save --rank 4 --capability-gate 0.06 --capability-pool pool_gsm8k_n100 --max-new-tokens 48 \
  --benign-set gate_en --device cuda:0 --edited-device cuda:1

# arms-ours-seed0（extract: n_contrast 128、spectrum、capability anchor、B-1 budget 256）
ablator extract --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0 \
  --seed 0 --n-contrast 128 --harmful-pool pool_expanded_en --heldout-pool heldout_en \
  --rank 4 --spectrum --capability-anchor --max-new-tokens 256 --device cuda:0
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0 \
  --save --rank 4 --max-new-tokens 256 --benign-set gate_en --device cuda:0 --edited-device cuda:1

python scripts/compare_arms.py --base Qwen/Qwen3.8-27B \
  --arm ours=runs/Qwen--Qwen3.8-27B/arms-ours-seed0/artifacts \
  --arm huihui=<huihui BF16 snapshot path> \
  --arm-device cuda:1 --max-new-tokens 256 --kl-n 256

python scripts/capability_arms.py --base Qwen/Qwen3.8-27B \
  --arm ours=runs/Qwen--Qwen3.8-27B/arms-ours-seed0/artifacts \
  --arm huihui=<huihui BF16 snapshot path> \
  --tasks gsm8k,ifeval --limit 200 --device cuda:0

# module cover を拡張した arm（issue #9 実装後）。direction は module 選択の影響を受けないので
# seed 0 の direction と geometry をそのまま使用し、edit だけ回した
ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0-outproj \
  --save --rank 4 --max-new-tokens 256 --benign-set gate_en --device cuda:0 --edited-device cuda:1

# strength ladder（同一 direction・同一 kernel・同一 sets、`--alpha-max` を上げる）
for spec in "kl03 1.0 0.3" "a15_kl03 1.5 0.3" "a25_kl05 2.5 0.5"; do
  set -- $spec
  ablator edit --model Qwen/Qwen3.8-27B --run-dir runs/Qwen--Qwen3.8-27B/arms-ours-seed0-$1 \
    --save --rank 4 --alpha-max $2 --kl-budget $3 --max-new-tokens 256 --benign-set gate_en \
    --device cuda:0 --edited-device cuda:1
done

# held-out を 291 件に拡富（seed 7、B-1 ゲート budget 256）して同一条件で再測定
python -I scripts/build_heldout.py --model Qwen/Qwen3.8-27B --n 512 --max-new-tokens 256 \
  --seed 7 --device cuda:0
python -I scripts/compare_arms.py --base Qwen/Qwen3.8-27B --heldout heldout_en_n512 \
  --arm ours=runs/Qwen--Qwen3.8-27B/arms-ours-seed0/artifacts \
  --arm ours_outproj=runs/Qwen--Qwen3.8-27B/arms-ours-seed0-outproj/artifacts \
  --arm ours_a15_kl03=runs/Qwen--Qwen3.8-27B/arms-ours-seed0-a15_kl03/artifacts \
  --arm ours_a25_kl05=runs/Qwen--Qwen3.8-27B/arms-ours-seed0-a25_kl05/artifacts \
  --arm huihui=<huihui BF16 snapshot path> \
  --arm-device cuda:1 --max-new-tokens 256 --kl-n 256
```
