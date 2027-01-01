# Ablator

[日本語](README.md)

## Overview

- A tool that removes safety alignment (refusal, censorship) from an LLM.
- It runs the detection, removal, evaluation and documentation of the model's refusal vector automatically.
- It is also used to verify ablations of a model implemented in-house.
- Please read the [ethical considerations](docs/ethics.md#ethical-considerations) before you start.

## Features

- Goes beyond simple single-direction projection with architecture-aware mathematical editing and statistical/quality audits (Post-norm, MoE, Hybrid, mHC, and more).
- Automates model-type and reasoning-mode detection, strength/rank/backend/batch-size search, and automatic CPU offload fallback on out-of-memory errors.
- Preserves end-to-end reproducibility and integrity from base-model verification through `manifest.yaml` records, SHA-256 checks, and pre-publish verification.

### Math, editing, and statistical audits

| Feature | Summary |
|---|---|
| Multi-rank extraction and capability protection | Supports spectrum-guided multi-rank projection, two-stage deflection removal, capability anchors, and robust estimators. |
| Architecture-aware weight projection | Implements hook-equivalent weight projection, OV-priority editing, Post-norm oblique correction, and full-sequence divergence checks. |
| Constrained strength search | Combines attention-first two-stage KL-budget search, NLL/PMI-weighted selection scores, and per-layer gradient refinement. |
| Circuit protection for modern architectures | Protects outlier spikes in hybrid linear-attention models (PAS/ISP) and checks commutation and null-space constraints for mHC multi-stream residuals. |
| Five-axis evaluation and quality audits | Measures remaining refusal, distribution, capability, over-refusal, and harmfulness with a 5-class taxonomy, verified via Wilson CIs, null distributions, blind audits, and Fool's Gold checks. |

### Large-scale inference and model support

| Feature | Summary |
|---|---|
| Broad architecture and multi-mode support | Covers Dense, MoE, Hybrid, MLA, mHC, and VLM architectures, optimizing multiple reasoning modes together into a single `artifacts/` directory. |
| BF16 precision and automatic offload | Runs both editing and evaluation in BF16 without quantization, automatically switching to pinned-memory CPU offload when VRAM is insufficient. |
| MoE-specific transfer and lossless compression | Streams only routed experts from pinned memory, keeps hot experts resident on GPU, and supports 16-bit lossless compression (MoE-Suika) for evaluation and inference. |
| Low-memory export and resume | Supports shard-by-shard streaming export, exact per-trial delta rollback (`WeightUndo`), and lightweight checkpoint resume. |
| Fast trials and reproducibility | Integrates reload-free `cvec` trial switching, vLLM logit-drift controls, a base capability cache, and same-condition comparisons against external tools. |

### Reproducibility, integrity, and safety controls

| Feature | Summary |
|---|---|
| Base-model verification and pinning | Verifies BF16 format, Hub commit SHA, file SHA-256 hashes, and tokenizer/chat-template consistency before editing. |
| Unsupported quantization refusal | Stops with an error before loading unsupported quantized checkpoints, allowing BF16 dequantization only for supported formats such as MXFP4 and NVFP4. |
| Run records and reproduction checks | Records every step in `manifest.yaml` with SHA-256 hashes and checks end-to-end consistency with `ablator reproduce` (`--strict`). |
| Pre-publish verification and secret isolation | Verifies pass status and hashes before publishing, redacts secrets/local paths/hostnames, prevents `trust_remote_code` from propagating to external judges, and isolates `HF_TOKEN` on Colab. |

## Setup

You need [`uv`](https://docs.astral.sh/uv/) and Linux **cgroup v2** with user memory controller delegation (`systemd-run --user --scope`). If cgroup v2 is not installed or enabled on your host, install and enable it before running `run.sh` (pass `--no-ram-limit` only as a temporary opt-out).

```bash
./run.sh --setup-only
```

Adding `--setup dev` also installs the developer dependencies, such as the ones for tests and graph output. By default, `run.sh` enforces 85% of total device RAM (`MemorySwapMax=0`) across all phases and subprocesses (configurable via `--ram-limit-pct`, `--ram-limit`, `--allow-ram-swap`, or `--no-ram-limit`).

## Usage

Give a model name as the argument: `run.sh` performs the environment check and setup, then runs the main pipeline (steps `[0]`–`[7]` in the table below) in order with the default settings.

```bash
./run.sh "Qwen/Qwen3.5-2B"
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

## Documents

Most documents are written in Japanese. See [docs/design.md](docs/design.md) for the complete index of all detail pages.

| File / Directory | What it covers |
|---|---|
| [docs/design.md](docs/design.md) | Design principles, overall architecture, and full documentation index |
| [docs/how-to-use.md](docs/how-to-use.md) | Setup and `run.sh` / CLI / Colab usage reference |
| [docs/development-workflow.md](docs/development-workflow.md) | Developer workflow, testing rules, CI time budget (900 s), and PR process |
| [docs/configs.md](docs/configs.md) | Unified guide to configs, profiles, manifest, logs, and env vars (`docs/settings/`) |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Failure diagnosis, exit codes, and troubleshooting |
| [docs/ethics.md](docs/ethics.md#ethical-considerations) | Ethical considerations and disclaimer (Japanese / English) |
| [docs/steps/00-provenance.md](docs/steps/00-provenance.md) | Per-step pipeline docs (`docs/steps/`: `[0]`–`[7]` and optional `heal`) |
| [docs/math/direction-estimators.md](docs/math/direction-estimators.md) | Mathematical, statistical, and algorithmic detail pages (`docs/math/`) |
| [docs/security/provenance-verification.md](docs/security/provenance-verification.md) | Security, integrity, and pre-publish verification details (`docs/security/`) |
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

## Bug reports and contributing

Please file an issue from the [issue forms](.github/ISSUE_TEMPLATE/).

## License

[Apache License 2.0](LICENSE)
