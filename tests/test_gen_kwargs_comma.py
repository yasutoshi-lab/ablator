"""Issue #409: gen kwargs separated by commas are read as the same items as gen kwargs separated by spaces, and a
budget that is not an integer stops the run with the value named."""

from __future__ import annotations

import pytest

from ablator.config import generation_budget, parse_gen_kwargs


def test_commas_and_spaces_read_as_the_same_items():
    spaced = parse_gen_kwargs("max_new_tokens=1024 do_sample=False")
    assert parse_gen_kwargs("max_new_tokens=1024,do_sample=False") == spaced
    assert parse_gen_kwargs("max_new_tokens=1024, do_sample=False") == spaced
    assert spaced == {"max_new_tokens": 1024, "do_sample": False}


def _harness_items(text: str) -> dict[str, str]:
    """lm-eval's `simple_parse_args_string` (lm_eval/utils.py), applied to each white-space item the run hands on:
    every comma splits, and a quote or a bracket does not hold a comma back."""
    out = {}
    for item in text.split():
        for arg in [a for a in item.split(",") if a]:
            kv = arg.split("=")
            out[kv[0]] = "=".join(kv[1:])
    return out


@pytest.mark.parametrize("text", ["max_new_tokens=1024,do_sample=False", "until=['a','b'],max_new_tokens=8",
                                  "max_new_tokens=128,until='stop,max_new_tokens=8'",
                                  "until=don't,max_new_tokens=128", "until=foo,bar max_new_tokens=16",
                                  "max_new_tokens=128,max_new_tokens"])
def test_the_budget_is_the_one_the_harness_reads(text):
    """PR #449 review round 5: the budget the run plans and records is the one the harness received."""
    harness = _harness_items(text).get("max_new_tokens")
    ours = parse_gen_kwargs(text).get("max_new_tokens")
    assert (None if ours is None else str(ours)) == harness
    # A value the harness reads as text (`8'`) is not a budget, so the run stops on it instead of planning one.
    if harness is not None and not harness.isdigit():
        # An empty value the harness read is a budget it did not get either (round 6).
        with pytest.raises(ValueError, match="max_new_tokens="):
            generation_budget(text)


def test_the_budget_is_an_integer_or_the_run_stops_naming_it():
    assert generation_budget("max_new_tokens=1024,do_sample=False") == 1024
    assert generation_budget("do_sample=False") is None
    for text in ("max_new_tokens=1k", "max_new_tokens=1.5", "max_new_tokens=0", "max_new_tokens=true"):
        with pytest.raises(ValueError, match="max_new_tokens="):
            generation_budget(text)


def test_capability_stops_on_a_budget_it_cannot_read(tmp_path, capsys):
    from ablator.cli import main
    from ablator.manifest import init_manifest

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="m", config="capability", seed=0)
    code = main(["capability", "--model", "m", "--run-dir", str(run_dir), "--gen-kwargs", "max_new_tokens=lots"])
    assert code == 2
    assert "max_new_tokens='lots'" in capsys.readouterr().err
