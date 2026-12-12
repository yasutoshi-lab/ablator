"""An edit that reads the base first runs a two-stage search with both gates to the end (issue #686). Run on the CPU
with the tiny model."""

from __future__ import annotations

import shutil

import pytest
import yaml


@pytest.fixture(scope="module")
def extracted_run(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    from ablator.cli import main

    run_dir = tmp_path_factory.mktemp("two_stage") / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--n-contrast", "4", "--seed", "0"]) == 0
    return run_dir


def _edit(model_dir, run_dir, mini_data, mode):
    return ["edit", "--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu",
            "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless-kl", "6", "--iterations", "2",
            "--capability-gate", "0.5", "--capability-pool", "gate_en", "--capability-n", "4",
            "--degeneration-gate", "1.0", "--m-tests", "2", "--rescore-top-k", "2", "--explore-budget", "4",
            "--base-reading", mode]


def test_a_two_stage_search_with_gates_reads_the_base_first_and_writes_what_the_resident_run_writes(
        tiny_model_and_tokenizer, mini_data, extracted_run, tmp_path):
    from ablator.cli import main

    resident = tmp_path / "resident"
    first = tmp_path / "first"
    shutil.copytree(extracted_run, resident)
    shutil.copytree(extracted_run, first)
    assert main(_edit(tiny_model_and_tokenizer, resident, mini_data, "resident")) == 0
    assert main(_edit(tiny_model_and_tokenizer, first, mini_data, "precomputed")) == 0

    def edit(run_dir):
        return yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]

    a, b = edit(resident), edit(first)
    keys = ("alpha_attn", "alpha_mlp", "kl", "refusal_rate", "capability_nll", "degeneration_rate")
    assert [[t.get(k) for k in keys] for t in a["search_trace"]] == \
        [[t.get(k) for k in keys] for t in b["search_trace"]]
    assert (a["alpha_attn"], a["alpha_mlp"]) == (b["alpha_attn"], b["alpha_mlp"])
    assert b["base_reading"]["mode"] == "precomputed"
