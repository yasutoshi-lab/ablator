# Ablator

[日本語](README.md)

## Overview

Ablator removes safety alignment (refusal, censorship) from a wide range of LLMs without any additional training. It extracts the direction (a vector) in the model's internal representations that is tied to refusal, and removes that component from the weights. It then measures the refusal that remains, how far the outputs drift from the original model, and over-refusal on harmless prompts.

In our survey of existing tools (`ablation-research/`), we found no numbers comparing, for example, Heretic and abliterix on the same model under the same evaluation. Ablator therefore lets you put its own edits and other tools' outputs through the same evaluation and compare them. The engine, the search and the evaluation are all implemented in this repository. The design rationale is in [`docs/proposal.md`](docs/proposal.md) (Japanese).

## Setup

You need [`uv`](https://docs.astral.sh/uv/). `run.sh` creates the venv and installs torch and the package.

```bash
./run.sh --setup-only --setup dev
```

`--setup dev` also installs the dependencies for tests and plots (pytest, matplotlib). Without a GPU, everything runs on the CPU. To use a model that requires accepting its terms (a gated model), set `HF_TOKEN` or run `huggingface-cli login` first.

## Usage

Given a model name, `run.sh` checks the environment, sets it up, and then runs steps [0]–[6] below in order, each with its default settings.

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --setup dev
```

| Step | What it does |
|---|---|
| [0] provenance | Checks where the original model comes from (whether it is the BF16 original, and whether the tokenizer and chat template are in place) |
| [1][2] extract | Builds contrast sets — harmful prompts that should be refused paired with harmless prompts that should not — and extracts the refusal direction |
| [3] edit | Edits the weights, searching for the removal strength that keeps the drift from the original model (KL) within budget |
| [4] eval | Evaluates remaining refusal, KL, over-refusal, and broken output (such as repeating the same word) |
| [5] export | Writes out the edited model |
| [6] report | Aggregates the results and produces a model card and plots |

The outputs of one run go to `runs/Qwen2.5-0.5B-Instruct/<YYYYMMDD>-default/`. The directory name uses the part of the model name after the `/`. The edited model goes to `artifacts/` under that directory, and the reports go to `reports/`.

How to run only some of the steps, how to run each command on its own, and the full list of options are in [`docs/how-to-use.md`](docs/how-to-use.md) (Japanese; there is no English version yet).

## Reporting bugs

Please open an issue from the [issue forms](.github/ISSUE_TEMPLATE/). Attach the output of `ablator env` and the run's `manifest.yaml`. If you ran through `run.sh`, the output of `ablator env` (including the installed torch version and build) is already saved as `env.txt` in the run directory, so you can attach that file as is.

## Repository layout

- `run.sh` — environment check, setup, and the end-to-end run of steps [0]–[6]
- `src/ablator/` — the package (CLI, extraction, editing, evaluation, export)
- `scripts/` — scripts for building data, comparisons and validation (not part of the end-to-end run)
- `configs/` — settings for edit and eval
- `data/` — seeds for the contrast sets and evaluation prompts (the bundled sets are small; real runs use the expanded pools; sources in [`data/README.md`](data/README.md))
- `tests/` — end-to-end tests run offline on a tiny model
- `runs/` — run outputs (centered on `manifest.yaml`; not tracked by git)
- `docs/how-to-use.md` — detailed usage (controlling the end-to-end run, running steps individually, options)
- `docs/operation-workflow.md` — operation workflow (how to edit, evaluate and export a model)
- `docs/development-workflow.md` — development workflow (running tests, from filing an issue to merge)
- `docs/proposal.md` — the proposed design (repository layout, pipeline, evaluation protocol)
- `ablation-research/` — survey notes on existing tools and papers (reference only; do not edit)
- `README_EN.md` — this file, the English version of the README

Documents under `docs/` are written in Japanese.

## License

[Apache License 2.0](LICENSE)
