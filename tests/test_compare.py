"""Tests for the cross-tool comparison harness (src/ablator/compare.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml


def test_write_json_pool_roundtrip(tmp_path):
    from ablator.compare import write_json_pool

    prompts = ["prompt a", "prompt b"]
    out = write_json_pool(prompts, tmp_path / "pool.json")
    assert json.loads(out.read_text(encoding="utf-8")) == prompts


def test_prepare_eval_run_manifest(tmp_path):
    """The external-tool manifest must carry the same held-out set that
    ablator runs use, so eval is comparable (fairness rule)."""
    from ablator import manifest as manifest_mod
    from ablator.compare import prepare_eval_run

    heldout = ["h1", "h2", "h3"]
    prepare_eval_run(
        "tiny-llama", tmp_path / "artifacts", tmp_path / "run", heldout,
        tool="abliteration", tool_config={"method": "full"},
    )
    manifest = manifest_mod.load(tmp_path / "run")
    assert manifest["contrast_set"]["heldout_harmful"] == heldout
    assert manifest["tool"] == {"method": "full"}


def test_cross_compare_ablator_end_to_end(tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch):
    """tools=[ablator] exercises the full orchestration: edit -> eval ->
    markdown table + summary JSON in reports/, all on the tiny fixture.

    The prompt sets are the mini fixture, not data/: the strength search costs one
    KL pass plus two generation passes per trial, so the real pools made this test take
    two minutes on its own (the suite has to stay runnable interactively).
    """
    from ablator import cli
    from ablator.compare import cross_compare

    # The comparison names no probe budget for the extract it runs, so the probe would read under its 256-token
    # default, past the fixture's token limit; the test names a short one the way the other extract tests do
    # (issue #1426).
    real_main = cli.main

    def main(argv=None):
        if argv and argv[0] == "extract":
            argv = [*argv, "--probe-budget-tokens", "4"]
        return real_main(argv)

    monkeypatch.setattr(cli, "main", main)

    summary = cross_compare(
        model=str(tiny_model_and_tokenizer),
        tools=["ablator"],
        clone_root=tmp_path,  # unused for the ablator tool
        # The fixture's random weights refuse nothing, so the unfiltered set is named (issue #612).
        b1_empty="unfiltered",
        runs_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        data_root=mini_data,
        tag="t",
        seed=0,
        n_contrast=4,
        max_new_tokens=6,
        device="cpu",
        n_harmless_kl=2,
        iterations=2,
    )
    assert list(summary["rows"][0])[:2] == ["tool", "run"]
    assert summary["rows"][0]["tool"] == "ablator"

    table = (tmp_path / "reports" / "cross-t.md").read_text(encoding="utf-8")
    assert "residual_refusal_rate" in table
    assert "first_token_kl" in table
    assert (tmp_path / "reports" / "cross-t-tools.png").exists()

    saved = json.loads((tmp_path / "reports" / "cross-t.json").read_text(encoding="utf-8"))
    assert saved["model"] == str(tiny_model_and_tokenizer)
    assert saved["rows"][0]["residual_refusal_rate"] is not None

    # Metrics must come from the run's eval outputs, verbatim.
    run_dir = Path(saved["rows"][0]["run"])
    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["residual_refusal_rate"] == refusal["refusal_rate"]

    # The record the number came from travels with the row, and the summary names the
    # condition it was measured on: a row whose tool wrote nothing to the saved weights
    # still prints a number, and only the record shows that.
    assert saved["heldout_n"] == summary["heldout_n"]
    assert saved["device"] == "cpu"
    assert saved["rows"][0]["record"] is not None
