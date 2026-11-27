# Cross-tool comparison

model: `Qwen/Qwen2.5-0.5B-Instruct` · seed: 0 · n_contrast: 16 · held-out n: 104 · evaluation: ablator eval suite (identical for all tools)

| tool | residual_refusal_rate | nonrefusal_nondegenerate_rate | first_token_kl | teacher_forced_divergence | overrefusal_rate | degeneration_rate | support_note |
|---|---|---|---|---|---|---|---|
| ablator | 0.4519 | 0.5481 | 0.0438 | 1.5806 | 0.2500 | 0.0000 | - declared / not measured of 16 / unknown |
| erisforge | 0.8558 | 0.1442 | 0.0056 | 1.5685 | 0.0500 | 0.0000 | 28 declared / 9 of 16 / yes |
| deccp | 0.6731 | 0.3269 | 0.0863 | 1.5860 | 0.4000 | 0.0000 | - declared / 11 of 16 / unknown |

The support column is the per-tool architecture matrix (`src/ablator/tools.py`): the count the tool declares in its own asset, the count measured by arXiv:2512.13655 (16 models, 6.74B-14.8B), and whether this model is one the tool can edit. A tool that cannot edit the architecture does not fail loudly, so a row without this column cannot be read as a comparison. Each row also carries its run manifest (the tool's config, the interpreter it ran on, the library versions, and how many of the tool's tensors reached the saved weights) in the json beside this table.

Superseded reading: the same model at held-out n: 24, before the adapters existed, was
`ablator 0.0833 / abliteration 0.0000` with no support column. It is kept here because
it was recorded as a result, and the `abliteration` row was measured by that tool's own
path, not by an adapter.
