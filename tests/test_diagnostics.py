"""The three Centered Ablation diagnostics are recorded as a diagnostic, each named by the side that put it
(issue #201).

The gate detects that a run degenerated; these numbers say what the paper reads before generation: the overlap
against the centered benign mean, the share of behavior states whose argmax token moves at strength 1, and the
collapse index as a ratio the logit spread can decide. A side that put no state answers nothing put, so the
record keeps it unmeasured with the reason, not as a zero.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate import diagnostics as diagnostics_mod

D = 4
DIRECTION = torch.tensor([1.0, 0.0, 0.0, 0.0])


class FakeModel:
    def __init__(self, gain=None, lm_head=True):
        self.lm_head = SimpleNamespace(weight=torch.eye(D, dtype=torch.float64)) if lm_head else None
        self.norm = SimpleNamespace(weight=gain if gain is not None else torch.ones(D, dtype=torch.float64))


def test_omega_is_read_against_the_centered_benign_mean_the_run_put():
    benign = [torch.tensor([3.0, 1.0, 1.0, 1.0]), torch.tensor([1.0, 3.0, 1.0, 1.0])]
    centered = [v.double() / (v.double().norm() / math.sqrt(D)) for v in benign]
    mean = torch.stack(centered).mean(dim=0)
    mu_hat = mean / mean.norm()
    assert diagnostics_mod.overlap(DIRECTION, mu_hat) == pytest.approx(float(mu_hat[0]))

    # A side that put no state answers nothing put.
    mu, named = diagnostics_mod.mean_centered_benign([])
    assert mu is None
    assert "the benign side put no state" in named

    # A mean that is exactly zero has no unit vector, and that is not an overlap of zero.
    mu, named = diagnostics_mod.mean_centered_benign([torch.tensor([1.0, -1.0, 0.0, 0.0]),
                                                      torch.tensor([-1.0, 1.0, 0.0, 0.0])])
    assert mu is None
    assert "put no direction" in named


def test_eta_counts_the_states_whose_argmax_moved_at_strength_one():
    # Two states, one sitting on the direction itself and one orthogonal to it. On the identity unembedding the
    # logits are the normalized state: the first has nothing left after the strength-1 projection, so it names
    # no movement, and the second's argmax survives it. Neither side moved, and the record counts what it read.
    states = [torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0, 0.0])]
    eta, read = diagnostics_mod.efficacy(FakeModel(), DIRECTION, states)
    assert read["states"] == 2 and read["moved"] == 0
    assert eta == pytest.approx(0.0)
    assert "the 2 behavior states the run read" in read["read_on"]

    # A state whose argmax moves under the projection is what η counts: the top entry is the direction's own
    # component, and taking it out leaves the second entry as the argmax.
    moving = [torch.tensor([2.0, 1.0, 0.0, 0.0])]
    eta, read = diagnostics_mod.efficacy(FakeModel(), DIRECTION, moving)
    assert read["moved"] == 1 and eta == pytest.approx(1.0)
    # The record names the side the matrices were read on, which is the side the collector's rows came from.
    assert "on the host the collector's rows came from" in read["read_on"]

    eta, read = diagnostics_mod.efficacy(FakeModel(), DIRECTION, [])
    assert eta is None
    assert read["read_on"] == "no state"


def test_beta_is_the_ratio_the_logit_spread_can_decide():
    model = FakeModel()
    state = torch.tensor([2.0, 0.0, 0.0, 0.0])
    d = D
    # With the identity unembedding and a unit gain, f_u is the direction's own row and the logit spread is the
    # spread of the normalized state, so β is the paper's ratio read on the state.
    sigma_f = float((torch.eye(d, dtype=torch.float64) @ (torch.ones(d, dtype=torch.float64) * DIRECTION)).std())
    normalized = state.double() / diagnostics_mod._rms(state)
    sigma_l = float((torch.eye(d, dtype=torch.float64) @ (torch.ones(d, dtype=torch.float64) * normalized)).std())
    cosine = float(state.double() @ DIRECTION.double() / state.double().norm())
    expected = 1 * math.sqrt(d) * abs(cosine) * sigma_f / sigma_l
    assert diagnostics_mod.collapse_index(model, DIRECTION, [state]) == pytest.approx([expected])

    # A state whose logits put no spread names no β value, so it stays out of the mean.
    flat_state = torch.tensor([1.0, 1.0, 1.0, 1.0])
    assert diagnostics_mod.collapse_index(model, DIRECTION, [flat_state]) == []

    # The mean names the states that answered, and an empty side answers nothing put, not zero.
    out = diagnostics_mod.diagnostics(model, DIRECTION, behavior_states=[], benign_states=[flat_state])
    assert out["beta"]["positive_mean"] is None and out["beta"]["positive_states"] == 0
    assert out["beta"]["negative_mean"] is None and out["beta"]["negative_states"] == 0
    assert out["eta"]["value"] is None


def test_a_model_that_put_no_final_gain_is_read_without_a_gain_and_names_it():
    model = FakeModel()
    model.lm_head = SimpleNamespace(weight=torch.eye(D, dtype=torch.float64))
    model.norm = SimpleNamespace(weight=torch.ones(D, dtype=torch.float64))
    gain, named = diagnostics_mod.final_gain(model)
    assert torch.allclose(gain, torch.ones(D, dtype=torch.float64))
    assert "the model put" in named

    no_gain = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.eye(D, dtype=torch.float64)), norm=None)
    gain, named = diagnostics_mod.final_gain(no_gain)
    assert gain is None
    assert "read without a gain" in named

    out = diagnostics_mod.diagnostics(no_gain, DIRECTION, behavior_states=[torch.tensor([1.0, 0.0, 0.0, 0.0])],
                                      benign_states=[torch.tensor([0.0, 1.0, 0.0, 0.0])])
    assert out["gain_named_by"] == named


def test_the_cli_names_the_diagnostics_command_on_the_parser(capsys):
    from ablator.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["diagnostics", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "diagnostics" in out
    assert "ω" in out


def test_the_record_keeps_the_cause_and_the_rate_it_was_read_against_apart(tmp_path):
    """The diagnostics stand on their own numbers when the run recorded no degeneration rate; a number there
    would read as a cause the record did not measure (issue #201, issue #18)."""
    from ablator.manifest import init_manifest, load, write
    from ablator.report import load_eval_results

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="diagnostics")
    write(run_dir, manifest)
    evals = load_eval_results(run_dir)
    refusal = evals.get("refusal") or {}
    assert (refusal.get("degeneration") or {}).get("rate") is None

    # A run that did record a rate keeps the reading under the block that put it.
    (run_dir / "eval").mkdir()
    (run_dir / "eval" / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.4, "judged_n": 10,
        "degeneration": {"count": 4, "rate": 0.4, "thresholds": {"compression_ratio": 0.30,
                                                                  "top_trigram_share": 0.50}}}), encoding="utf-8")
    evals = load_eval_results(run_dir)
    assert (evals.get("refusal") or {}).get("degeneration", {}).get("rate") == pytest.approx(0.4)
