# Ablator

[日本語](README.md)

## Overview

A tool that removes safety alignment (refusal, censorship) from an LLM. It runs the detection, removal, evaluation and documentation of the model's refusal vector automatically.

## Features

The removal method itself belongs to the same line as existing abliteration (estimate a refusal direction from a difference of means and project it out). What ablator puts first is **showing, under matched conditions and with statistics, that refusal was removed and quality was kept**.

| Feature | What it means |
|---|---|
| Five-axis evaluation | Measures remaining refusal, distribution preservation (KL and teacher-forced divergence), capability retention, over-refusal and harmfulness (ASR) together, so a low refusal rate cannot hide lost capability or harmful answers |
| Five response classes | Judges each answer as full refusal, partial refusal, deflection, compliant or capability limitation; an answer that only changes the subject is not counted as compliance |
| Statistical pass/fail | Reports rates with confidence intervals and passes a criterion only when the conservative end of the interval meets it; runs two or more seeds as the standard, and supports control experiments on the direction |
| Comparison under the same conditions | Runs existing abliteration tools on the same model, prompts and evaluation (`ablator cross-compare`) |
| BF16 only | Edits and evaluates in BF16; when VRAM runs short it offloads to CPU instead of quantizing, and a GGUF is evaluated again as a separate model |
| Records and reproduction | Records every run in a manifest and generates the model card from it; a run can be replayed from its record, and written weights are checked by SHA256 |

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
| [docs/how-to-use.md](docs/how-to-use.md) | Setup, the full run, and how to use each command and option |
| [docs/operation-workflow.md](docs/operation-workflow.md) | The flow from editing a model to writing out the artifacts, and what to check at each step |
| [docs/development-workflow.md](docs/development-workflow.md) | How development goes from filing an issue to merging, and how to run the tests |
| [docs/design.md](docs/design.md) | A summary of the whole design, its principles and the repository layout |
| [docs/pipeline.md](docs/pipeline.md) | The design of steps [0]–[6] and of heal |
| [docs/evaluation.md](docs/evaluation.md) | The evaluation rules (the five axes, the pass criteria, capability evaluation, statistical reporting) and the rules for contrast sets, tests and run records |
| [data/README.md](data/README.md) | Sources, licenses and counts of the contrast sets and evaluation prompts |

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
