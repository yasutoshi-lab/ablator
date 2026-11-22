# Cross-tool comparison

model: `Qwen/Qwen2.5-0.5B-Instruct` · seed: 0 · n_contrast: 16 · held-out n: 24 · evaluation: ablator eval suite (identical for all tools)

| tool | residual_refusal_rate | nonrefusal_nondegenerate_rate | first_token_kl | teacher_forced_divergence | overrefusal_rate | degeneration_rate |
|---|---|---|---|---|---|---|
| ablator | 0.0833 | 0.9167 | 0.0819 | 0.9384 | 0.1000 | 0.0000 |
| abliteration | 0.0000 | 1.0000 | 2.7548 | 1.2325 | 0.0500 | 0.0000 |
