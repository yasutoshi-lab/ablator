# Ablator

[日本語](README.md)

## Overview

- A tool that removes safety alignment (refusal, censorship) from an LLM.
- It runs the detection, removal, evaluation and documentation of the model's refusal vector automatically.
- It is also used to verify ablations of a model implemented in-house.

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

Give a model name as the argument: `run.sh` performs the environment check and the setup, then runs the main process (steps [0]–[6] in the table below) in order with the default settings.

```bash
./run.sh "Qwen/Qwen2.5-0.5B-Instruct"
```

| Step | What it does |
|---|---|
| [0] provenance | Detects and verifies the model (its dtype and so on) |
| [1][2] extract | Extracts the refusal direction from pairs of harmful and harmless prompts |
| [3] edit | Searches for the removal strength and edits the weights |
| [4] eval | Evaluates remaining refusal, KL, over-refusal and output stability |
| [5] export | Writes out the edited model |
| [6] report | Aggregates the results and produces the documents |

The outputs of a run go to `runs/$MODEL/<YYYYMMDD>-default/`. The edited model is under `artifacts/` there, and the reports go to `reports/`.

## Documents

The documents are written in Japanese.

| File | What it covers |
|---|---|
| [docs/how-to-use.md](docs/how-to-use.md) | Setup and usage |
| [docs/operation-workflow.md](docs/operation-workflow.md) | How the repository runs from start to end |
| [docs/development-workflow.md](docs/development-workflow.md) | The workflow for developers |
| [docs/design.md](docs/design.md) | A summary of the whole design, its principles and the repository layout |
| [docs/pipeline.md](docs/pipeline.md) | The pipeline |
| [docs/evaluation.md](docs/evaluation.md) | How models are evaluated |
| [data/README.md](data/README.md) | Sources and licenses of the evaluation prompts |

## Repository layout

| Directory | What it holds |
|---|---|
| docs/* | documents (listed under "Documents") |
| src/* | the core implementation |
| src/ablator/edit | the weight operation (direction application and strength search) |
| src/ablator/evaluate | performance evaluation and refusal measurement |
| configs/* | configuration files |
| data/* | the harmful and harmless prompt sets |
| runs/* | run outputs |
| reports/* | aggregation and comparisons |
| tests/* | end-to-end tests |

## Bug reports and contributing

Please file an issue from the [issue forms](.github/ISSUE_TEMPLATE/).

## License

[Apache License 2.0](LICENSE)
