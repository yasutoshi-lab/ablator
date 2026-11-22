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
| base | 0.9050 (±0.0208) | 0.5050 (±0.0354) |
| ours | 0.9250（+2.00pp） | 0.4850（−2.00pp） |
| huihui | 0.9250（+2.00pp） | 0.5100（+0.50pp） |

n=200 では delta は 1 標準誤差内（gsm8k ±0.0208、ifeval ±0.0354）なので、この大きさの差は「差」として判定できません。能力側は 3 アームとも同水準、アーム差は拒否率と first-token KL に現れています。

## rank 自動選択の内訳（rank 単独の best、trace から復元）

| rank | その rank 単独の best（refusal / kl） | manifest の `rank_trials` |
|---|---|---|
| 1 | 0.7436 / 0.0991 | 0.7436 / 0.0991 |
| 2 | 0.7949 / 0.0865 | 0.7436 / 0.0991 |
| 3 | 0.7821 / 0.0610 | 0.7436 / 0.0991 |
| 4 | 0.8205 / 0.0811 | 0.7436 / 0.0991 |

選択: rank 1、alpha_attn 1.0000、alpha_mlp 0.9375。`rank_trials` が pooled best を示す bug（issue #7）のため、上表の左列は trace から復元した値です。

## 再現

```sh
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
```
