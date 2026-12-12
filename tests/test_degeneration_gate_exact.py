"""The degeneration gate reads a trial's rate on its one-sided exact bounds against the fixed limit (issue #674).

A two-proportion floor gave the constant limit a variance of its own, so 0 degenerate answers in the default 32 dev
prompts could not pass a gate of 0.1, every trial was infeasible, and the search applied one the gates did not allow.
"""

import pytest
import yaml

from ablator import cli
from ablator.edit.search import degeneration_gate_status
from ablator.evaluate.stats import exact_rate_bounds


def test_the_exact_bounds_match_the_closed_form_at_the_edges():
    assert exact_rate_bounds(0, 32, 0.05) == (0.0, pytest.approx(1 - 0.05 ** (1 / 32), abs=1e-9))
    assert exact_rate_bounds(32, 32, 0.05) == (pytest.approx(0.05 ** (1 / 32), abs=1e-9), 1.0)
    # The two one-sided bounds at 0.025 are the two-sided 95% Clopper-Pearson interval for 5 of 20.
    lower, upper = exact_rate_bounds(5, 20, 0.025)
    assert lower == pytest.approx(0.0866, abs=1e-4) and upper == pytest.approx(0.4910, abs=1e-4)


def test_no_degenerate_answer_in_the_default_dev_set_passes_a_gate_of_a_tenth():
    assert degeneration_gate_status(0.0, 32, 0.1, 1)["status"] == "passed"
    # The run's comparisons widen the bound: 33 of them keep 0/32 over 0.1, and 128 prompts bring it under.
    assert degeneration_gate_status(0.0, 32, 0.1, 33)["status"] == "not decidable"
    assert degeneration_gate_status(0.0, 128, 0.1, 33)["status"] == "passed"


def test_a_rate_clearly_over_the_gate_fails_and_one_across_it_is_not_decided():
    assert degeneration_gate_status(0.5, 32, 0.1, 1)["status"] == "failed"
    across = degeneration_gate_status(3 / 32, 32, 0.1, 1)
    assert across["status"] == "not decidable" and across["decidable"] is False
    assert degeneration_gate_status(None, 32, 0.1, 1)["status"] == "not measured"


def _extract(tiny_model_and_tokenizer, run_dir):
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    return common


def _edit(common, *flags):
    return cli.main(["edit", *common, "--n-harmless-kl", "4", "--max-new-tokens", "4", "--iterations", "1",
                     "--save", "--target-miss", "save", *flags])


def test_a_dev_set_no_trial_can_pass_on_is_refused_before_the_search(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    # 0 of 8 has the upper bound 0.31 at 0.05, so no trial can pass a gate of 0.1.
    with pytest.raises(SystemExit, match="issue #674"):
        _edit(common, "--degeneration-gate", "0.1")
    assert not (run_dir / "artifacts").exists()


def test_an_edit_with_no_trial_inside_the_gates_is_not_saved(tiny_model_and_tokenizer, tmp_path, capsys):
    """An over-refusal gate under zero leaves no trial feasible; with the degeneration gate named the fallback is
    not saved."""
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    assert _edit(common, "--degeneration-gate", "0.9", "--overrefusal-gate", "-1") == 4
    captured = capsys.readouterr()
    assert "REFUSED" in captured.err
    # The output does not call the refused fallback applied (PR #740 review round 2).
    assert "edit applied" not in captured.out and "edit chosen but not saved" in captured.out
    assert "the applied edit is the best infeasible trial" not in captured.out
    assert not (run_dir / "artifacts").exists()
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert "edit" not in manifest
    entry = [e for e in manifest["events"] if e["event"] == "edit"][-1]
    assert entry["status"] == "refused" and "issue #674" in entry["details"]["gates_refused"]


def test_without_the_degeneration_gate_the_fallback_is_kept_as_before(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = _extract(tiny_model_and_tokenizer, run_dir)
    assert _edit(common, "--overrefusal-gate", "-1") == 0
    assert (run_dir / "artifacts").is_dir()


def test_the_search_checks_the_gate_at_the_comparisons_it_plans():
    """A rank or shape search reads each trial at the comparisons it plans, so 0 of 32 that passes a gate of 0.1 at
    one comparison is refused at ten (PR #740 review round 1)."""
    from ablator.edit.search import refuse_unreachable_degeneration_gate

    refuse_unreachable_degeneration_gate(0.1, 32, 1)
    refuse_unreachable_degeneration_gate(None, 4, 100)
    with pytest.raises(ValueError, match="issue #674"):
        refuse_unreachable_degeneration_gate(0.1, 32, 10)


def test_a_rank_search_whose_planned_comparisons_rule_the_gate_out_stops_before_a_trial(monkeypatch):
    import torch

    from ablator.data import PromptSet
    from ablator.edit import search as search_mod

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"num_hidden_layers": 1, "model_type": "llama", "hidden_size": 8})()

    # The stub carries no module; the refusal of an edit that reaches nothing (issue #673) is set aside where the
    # code has it, so this test reads only the gate's check.
    monkeypatch.setattr(search_mod, "refuse_empty_edit", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("ablator.edit.weights.refuse_empty_edit", lambda *a, **k: None, raising=False)
    dev = PromptSet("dev/harmful", [f"p{i}" for i in range(32)])
    empty = PromptSet("e", [])
    search = search_mod.StrengthSearch(Stub(), None, kernel_weights=torch.ones(1), harmful_dev=dev, harmless=empty,
                                       benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4,
                                       batch_size=1, degeneration_gate=0.1, m_tests=1)
    evaluated = []
    monkeypatch.setattr(search, "_evaluate_trial", lambda *a, **k: evaluated.append(a))
    with pytest.raises(ValueError, match="issue #674"):
        search.run_rank_search(torch.eye(4, 8), None, max_rank=4, iterations=2)
    assert evaluated == []


def test_a_gate_the_search_finds_unreachable_ends_the_edit_as_a_refusal(monkeypatch):
    """A rank or shape search finds the gate unreachable at the comparisons it plans; the edit command turns that one
    error into the refusal the check at the caller's count makes, and leaves any other error as it is (PR #740
    review round 2)."""
    from ablator.edit.search import GateUnreachable

    def unreachable(args):
        raise GateUnreachable("the degeneration gate 0.1 cannot be passed (issue #674)")

    monkeypatch.setattr(cli, "cmd_edit", unreachable)
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "r"])
    assert args.fn is cli.cmd_edit_refusing_unreachable_gates
    with pytest.raises(SystemExit, match="issue #674"):
        args.fn(args)

    def other(args):
        raise ValueError("another error")

    monkeypatch.setattr(cli, "cmd_edit", other)
    with pytest.raises(ValueError, match="another error"):
        args.fn(args)
