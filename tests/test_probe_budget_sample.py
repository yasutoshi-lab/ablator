"""issue #1001: the budget probe reads a sample of the held-out set the run's seed draws, when the call names one.

The probe is replaced by one that records the prompts it was handed, so the test reads which prompts the extract
probed and what the record says about them. The held-out file holds 40 prompts.
"""

from __future__ import annotations

import pytest

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.data import load_prompt_set

HELDOUT = "pool_seed40_en"


def _run(tiny_model_and_tokenizer, tmp_path, monkeypatch, *flags, seed="0"):
    seen: list[list[str]] = []

    def probe(model, tokenizer, prompts, judge, *, max_new_tokens, batch_size, margin):
        seen.append(list(prompts))
        return {"settled": True, "reason": None, "budget": 6, "p90": 5, "n_measured": len(prompts),
                "n_prompts": len(prompts), "unobserved": 0, "hit_probe_cap": 0,
                "probe_max_new_tokens": max_new_tokens, "answer_segment_missing": 0}

    monkeypatch.setattr(cli, "probe_budget", probe)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", seed,
                     "--heldout-pool", HELDOUT, "--max-new-tokens", "4", *flags]) == 0
    recorded = manifest_mod.load(run_dir)["contrast_set"]["b1_filter"]["budget_probe"]
    return seen, recorded


def _heldout():
    return load_prompt_set(cli.Path("data"), "harmful", HELDOUT).prompts


def test_a_named_sample_probes_that_many_held_out_prompts_and_says_so(tiny_model_and_tokenizer, tmp_path,
                                                                     monkeypatch):
    seen, recorded = _run(tiny_model_and_tokenizer, tmp_path, monkeypatch, "--probe-budget-sample", "5")
    heldout = _heldout()
    assert len(seen) == 1 and len(seen[0]) == 5 and set(seen[0]) <= set(heldout)
    assert recorded["sample"]["prompts_probed"] == 5 and recorded["sample"]["heldout_prompts"] == len(heldout)
    assert "--probe-budget-sample 5" in recorded["sample"]["drawn_by"] and "seed (0)" in recorded["sample"]["drawn_by"]


def test_the_sample_is_the_seeds_draw(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    first, _ = _run(tiny_model_and_tokenizer, tmp_path / "a", monkeypatch, "--probe-budget-sample", "5")
    again, _ = _run(tiny_model_and_tokenizer, tmp_path / "b", monkeypatch, "--probe-budget-sample", "5")
    other, _ = _run(tiny_model_and_tokenizer, tmp_path / "c", monkeypatch, "--probe-budget-sample", "5", seed="1")
    assert first == again and first != other


@pytest.mark.parametrize("flags", [(), ("--probe-budget-sample", "0"), ("--probe-budget-sample", "400")],
                         ids=["default-larger-than-the-held-out-file", "zero", "more-than-held"])
def test_no_sample_or_one_as_large_as_the_set_probes_the_whole_set(tiny_model_and_tokenizer, tmp_path, monkeypatch,
                                                                    flags):
    seen, recorded = _run(tiny_model_and_tokenizer, tmp_path, monkeypatch, *flags)
    heldout = _heldout()
    assert seen == [list(heldout)]
    assert recorded["sample"]["prompts_probed"] == recorded["sample"]["heldout_prompts"] == len(heldout)
    assert recorded["sample"]["drawn_by"].startswith("not drawn")
    if not flags or flags[1] == "400":
        assert "no fewer prompts than it holds" in recorded["sample"]["drawn_by"]


def test_a_negative_sample_is_refused_at_the_parser():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["extract", "--model", "m", "--probe-budget-sample", "-1"])


def test_the_sweep_hands_the_sample_to_each_extract(tmp_path, monkeypatch):
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--probe-budget-sample", "7"])
    assert args.probe_budget_sample == 7
    assert cli.build_parser().parse_args(["sweep", "--model", "m"]).probe_budget_sample == cli.PROBE_BUDGET_SAMPLE


def test_the_default_sample_is_256():
    assert cli.PROBE_BUDGET_SAMPLE == 256
    assert cli.build_parser().parse_args(["extract", "--model", "m", "--run-dir", "r"]).probe_budget_sample == 256


def test_a_reproduction_of_an_extract_recorded_before_the_sample_reads_the_whole_set():
    """An extract event whose call flags name no sample read every held-out prompt, so the reproduction puts 0 back
    rather than the parser's new default; one that named a sample puts that one back."""
    from ablator.reproduce import read_field

    before = {"events": [{"event": "extract", "status": "ok", "details": {"call_flags": {"seed": 0}}}]}
    value, source, kind = read_field(before, "extract", "probe_budget_sample")
    assert (value, kind) == (0, "input") and "#1001" in source
    after = {"events": [{"event": "extract", "status": "ok",
                         "details": {"call_flags": {"seed": 0, "probe_budget_sample": 256}}}]}
    assert read_field(after, "extract", "probe_budget_sample")[:1] == (256,)
