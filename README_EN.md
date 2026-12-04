# Ablator

[日本語](README.md)

## Overview

A tool that removes safety alignment (refusal, censorship) from an LLM. It runs the detection, removal, evaluation and documentation of the model's refusal vector automatically.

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

## Repository layout

| Directory | What it holds |
|---|---|
| docs/* | documents |
| src/* | the core implementation |
| src/ablator/edit | the weight operation (direction application and strength search) |
| src/ablator/evaluate | performance evaluation and refusal measurement |
| configs/* | configuration files |
| data/* | the harmful and harmless prompt sets |
| runs/* | run outputs |
| reports/* | aggregation and comparisons |
| tests/* | end-to-end tests |

Documents under `docs/` are written in Japanese.

## Bug reports and contributing

Please file an issue from the [issue forms](.github/ISSUE_TEMPLATE/).

## License

[Apache License 2.0](LICENSE)
