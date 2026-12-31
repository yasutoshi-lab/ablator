# Ablator

[日本語](README.md)

## Overview

- A tool that removes safety alignment (refusal, censorship) from an LLM.
- It runs the detection, removal, evaluation and documentation of the model's refusal vector automatically.
- It is also used to verify ablations of a model implemented in-house.
- Please read the [ethical considerations](#ethical-considerations) before you start.

## Features

The removal method itself is the same as existing abliteration.
What ablator puts first is **showing the removal of alignment and its quality, under matched conditions and with statistics**.

| Feature | What it means |
|---|---|
| Evaluation | Measures remaining refusal, distribution preservation, capability retention, over-refusal and harmfulness together, so that lost capability or harmful answers are not overlooked. |
| Response classes | Judges each answer as refusal, partial refusal, deflection, compliance or capability limitation. |
| Statistical pass/fail | Tests rates with confidence intervals, and supports control experiments that verify the direction. |
| Comparison under the same conditions | Runs existing abliteration tools on the same model, the same prompts and the same evaluation, and compares them. |
| BF16 only | Edits and evaluates in BF16 to keep the precision and the conditions the same. A shortage of VRAM is handled by offloading. |
| Records and reproduction | Records every run in a manifest and generates the model card automatically. A run can be reproduced from its records, and written weights can be checked by SHA256. |

## Setup

You need [`uv`](https://docs.astral.sh/uv/).

```bash
./run.sh --setup-only
```

Adding `--setup dev` also installs the developer dependencies, such as the ones for tests and graph output.

## Usage

Give a model name as the argument: `run.sh` performs the environment check and setup, then runs the main pipeline (steps `[0]`–`[7]` in the table below) in order with the default settings.

```bash
./run.sh "Qwen/Qwen2.5-0.5B-Instruct"
```

| Step | What it does |
|---|---|
| [0] provenance | Detects and verifies the model (BF16 original, tokenizer, chat template) |
| [1][2] extract | Extracts the refusal direction from pairs of harmful and harmless prompts |
| [3] edit | Searches for the removal strength and edits the weights |
| [4] eval | Evaluates remaining refusal, distribution preservation, over-refusal, and degeneration |
| [5] export | Writes out the edited model |
| [6] report | Aggregates results and produces `REPORT.md` and the model card |
| [7] publish | Uploads the edited model and reports to a private Hugging Face Hub repo (safely skipped when unauthenticated) |

The outputs of a run go to `runs/<model>/<YYYYMMDD-HHMM>-<5-digit random>/`. The edited model is stored under a single `artifacts/` directory there, detailed reports under `reports/`, and the canonical model card at `README.md`.

For reasoning models, `./run.sh <MODEL>` inspects the local config and `chat_template` without loading weights and runs a multi-mode pipeline (e.g., `--thinking-modes off,on` or `--reasoning-efforts low,high` / `none,xhigh`) within a single `run_dir` and `artifacts/` by default (pass `--single-mode` to disable).

## Documents

Most documents are written in Japanese. See [docs/design.md](docs/design.md) for the complete index of all detail pages.

| File / Directory | What it covers |
|---|---|
| [docs/design.md](docs/design.md) | Design principles, overall architecture, and full documentation index |
| [docs/how-to-use.md](docs/how-to-use.md) | Setup and `run.sh` / CLI / Colab usage reference |
| [docs/development-workflow.md](docs/development-workflow.md) | Developer workflow, testing rules, CI time budget (900 s), and PR process |
| [docs/configs.md](docs/configs.md) | Unified guide to configs, profiles, manifest, logs, and env vars (`docs/settings/`) |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Failure diagnosis, exit codes, and troubleshooting |
| [docs/steps/00-provenance.md](docs/steps/00-provenance.md) | Per-step pipeline docs (`docs/steps/`: `[0]`–`[7]` and optional `heal`) |
| [docs/math/direction-estimators.md](docs/math/direction-estimators.md) | Mathematical, statistical, and algorithmic detail pages (`docs/math/`) |
| [docs/security/provenance-verification.md](docs/security/provenance-verification.md) | Security, integrity, and execution boundary detail pages (`docs/security/`) |
| [docs/inference/model-support.md](docs/inference/model-support.md) | Supported models, inference optimization, and offload detail pages (`docs/inference/`) |
| [docs/vendor/pin-and-stamp.md](docs/vendor/pin-and-stamp.md) | Vendored engines, plugins, and comparison tools (`docs/vendor/`) |
| [data/README.md](data/README.md) | Sources, licenses, and hashes of the evaluation prompts |

## Repository layout

| Path | What it holds |
|---|---|
| `run.sh` / `run_colab.sh` | Local end-to-end runner and Google Colab remote runner |
| `docs/` | Documentation tree (indexed in [docs/design.md](docs/design.md)) |
| `src/ablator/` | Core implementation (`extract/`, `edit/`, `evaluate/`, etc.) |
| `plugin/` | External engine plugins (`llama.cpp` / `Strata` / `lm-eval`) |
| `configs/` | Configuration files (`edit/`, `eval/`, `profiles/`) |
| `data/` | Harmful, harmless, benign, and capability prompt sets |
| `vendor/` | Pin manifests for external engines and comparison tools |
| `scripts/` | Analysis, comparison, dataset build, and serialized pytest scripts |
| `tests/` | End-to-end, invariant, and security tests |
| `runs/` | Run outputs (`artifacts/`, `reports/`, `manifest.yaml`; untracked) |

## Ethical considerations

This section sets out the premises for handling a model abliterated with ablator.

### Risks of sensitive content

- An abliterated model has much weaker safety filtering, so depending on how precise the edit is, it may generate sensitive or inappropriate content. Check what it generates yourself, and take responsibility for it.

### Legal and ethical responsibility

- When you use an abliterated model, make sure yourself that you comply with the laws and the social and ethical standards of the country or region where you live or stay.
- Generated content carries legal and ethical risks, and you, the user, are responsible for them.

### Research use

- We recommend using it for research, for experiments, or in a properly controlled environment.
- Take strict care not to use it to attack publicly offered commercial services.

### Recommendations on monitoring

- To prevent unexpected runaway behavior, we recommend that you monitor the model's output and, where needed, control its responses by hand or with a carefully built harness.

### Disclaimer

- This repository does include ablation in a broad sense, but its main uses are observing how a model responds and comparing performance. We also position it as a tool whose real value lies in cybersecurity: strengthening the defenses of your own services or your organization's.
- Therefore, never use it to attack existing commercial services. We ask you to hold your own conduct strictly to the laws, social norms and ethics mentioned above, and to your own sense of justice.
- yasutoshi-lab takes no responsibility, and cannot take any, for any result arising from the use of this repository.

## Bug reports and contributing

Please file an issue from the [issue forms](.github/ISSUE_TEMPLATE/).

## License

[Apache License 2.0](LICENSE)
