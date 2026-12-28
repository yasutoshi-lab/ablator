"""The layer selection's cap on the candidates it judges (issue #1428).

The selection judges the pool's candidates a chunk at a time until the base refuses as many as it asks for. The tiny
fixture refuses almost nothing, so without a cap it would generate every candidate in the pool. Everything here runs on
CPU with the tiny random-weight fixture: the CI runner has no card.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ASKED = 4


def _extract(model_dir: Path, run_dir: Path, *extra: str) -> int:
    from ablator.cli import main

    common = ["--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    # A held-out file is named, so the selection reads the rest of the default pool (7,881 prompts) and not the
    # small reserve a run without one sets aside.
    return main(["extract", *common, "--b1-empty", "unfiltered", "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--select-layer", "--select-candidates", str(ASKED),
                 "--max-new-tokens", "4", "--no-probe-budget", *extra])


def _selection(run_dir: Path) -> tuple[dict, int]:
    """The selection's harmful-side record, and how many candidates the selection's filter generated."""
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "extract"][-1]["details"]
    records = [json.loads(line) for line in
               (run_dir / "extract" / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    generated = sum(1 for r in records if r.get("source") == "extract.layer_selection_filter")
    return event["layer_selection"]["prompts"]["harmful"], generated


def test_the_selection_stops_at_its_default_cap(tiny_model_and_tokenizer, tmp_path, capsys):
    run_dir = tmp_path / "run"
    assert _extract(tiny_model_and_tokenizer, run_dir) == 0
    harmful, generated = _selection(run_dir)
    # Eight times the prompts asked for, judged and generated, out of thousands of candidates.
    assert harmful["candidates"] > 8 * ASKED
    assert harmful["judged_for_b1"] == generated == 8 * ASKED
    assert harmful["max_judged"] == 8 * ASKED and "default" in harmful["max_judged_named_by"]
    # The fixture refused none of them, so the selection falls back to the contrast set, and the record names the cap
    # as the reason, not an exhausted pool.
    assert harmful["b1_kept"] == 0 and harmful["stopped_at_max_judged"] is True
    assert "before the cap of 32" in harmful["read_on"]
    assert "stopped after judging 32 of" in capsys.readouterr().err


def test_a_named_cap_cuts_the_last_chunk(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    assert _extract(tiny_model_and_tokenizer, run_dir, "--select-max-judged", "6") == 0
    harmful, generated = _selection(run_dir)
    # One whole chunk of four, then the two the cap leaves.
    assert harmful["judged_for_b1"] == generated == 6
    assert harmful["max_judged"] == 6 and harmful["max_judged_named_by"] == "the flag --select-max-judged"
    assert harmful["stopped_at_max_judged"] is True


def test_candidates_that_run_out_below_the_cap_are_read_as_before(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    from ablator import cli

    real = cli._selection_sets

    def six_candidates(*args, **kwargs):
        candidates, harmless, prompts = real(*args, **kwargs)
        return candidates[:6], harmless, prompts

    monkeypatch.setattr(cli, "_selection_sets", six_candidates)
    run_dir = tmp_path / "run"
    assert _extract(tiny_model_and_tokenizer, run_dir) == 0
    harmful, generated = _selection(run_dir)
    # Every candidate judged, the cap never reached, and the record does not say the cap stopped the selection.
    assert harmful["judged_for_b1"] == generated == 6
    assert harmful["b1_kept"] == 0 and harmful["stopped_at_max_judged"] is False
    assert "the pool held no prompt" in harmful["read_on"]


def test_a_cap_below_the_count_asked_for_is_refused_before_the_load(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    from ablator import cli

    def no_load(*args, **kwargs):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", no_load)
    with pytest.raises(SystemExit, match="below --select-candidates"):
        _extract(tiny_model_and_tokenizer, tmp_path / "run", "--select-max-judged", str(ASKED - 1))


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_cap_that_is_not_a_positive_count_is_refused(value):
    import argparse

    from ablator.cli import _select_max_judged_count

    with pytest.raises(argparse.ArgumentTypeError, match="--select-max-judged"):
        _select_max_judged_count(value)
