"""The TPE sampler (issue #5): what it proposes, and what a run records about it.

The sampler is tested apart from the model because its three inputs are functions: the trial ordering,
feasibility, and which alpha a trial was evaluated at. What has to hold is that the proposal comes from
the part of the sample where a feasible trial was actually seen, that a trial which failed a gate cannot
count as good however good its objective looks, and that the monotonicity assumption the binary search
needed is checked over the sample afterwards (issue #4).
"""

from __future__ import annotations

import random

import pytest

from ablator.edit.sampler import MIN_SAMPLE, TPE


class FixedRNG:
    """A rng whose draws are fixed, so the candidate set is known (issue #5)."""

    def random(self) -> float:
        return 0.9  # every draw comes from the rest, not from the good part

    def choice(self, seq):
        return seq[0]

    def gauss(self, mu: float, sigma: float) -> float:
        return 0.0

    def uniform(self, a: float, b: float) -> float:
        return (a + b) / 2


def trial(alpha: float, key: tuple, ok: bool) -> dict:
    """A recorded trial in the shape the search's trace uses: `key` is the ordering (lower is
    better), `ok` is whether it passed every gate."""
    return {"alpha_attn": alpha, "key": key, "ok": ok}


def sampler(**kwargs) -> TPE:
    return TPE(1.0, key_fn=lambda t: t["key"], feasible_fn=lambda t: t["ok"],
               value_fn=lambda t: t["alpha_attn"], **kwargs)


def test_the_first_proposals_are_random_until_there_is_a_sample():
    """There is no density to read before the sample exists, so the sampler draws. That is the
    part of the budget spent on building the sample, and it is reproducible per seed."""
    s = sampler()
    for _ in range(MIN_SAMPLE - 1):
        s.observe(trial(0.5, (0.5,), True))
    first = s.propose(random.Random(7))
    assert 0.0 <= first <= 1.0
    assert first == s.propose(random.Random(7))


def test_propose_concentrates_on_the_part_of_the_sample_where_feasible_trials_were_seen():
    """The good part is the best fraction of the *feasible* sample. Here the feasible trials with the
    best objective sit near 0.9, so a proposal should come from there, not from the low alphas where
    the sample was worse."""
    s = sampler()
    for alpha in (0.86, 0.9, 0.92, 0.88, 0.95):
        s.observe(trial(alpha, (0.10,), True))
    for alpha in (0.05, 0.1, 0.12, 0.2, 0.3, 0.4):
        s.observe(trial(alpha, (0.90,), True))

    proposal = s.propose(random.Random(3))
    assert 0.6 <= proposal <= 1.0
    # Drawing from the rest is what keeps the sampler from collapsing onto the first good point, so
    # it is not every draw that lands in the good part — but the good part is where the density is.
    landed = sum(1 for seed in range(20) if 0.6 <= s.propose(random.Random(seed)) <= 1.0)
    assert landed >= 12


def test_an_infeasible_trial_cannot_enter_the_good_part():
    """Treating the gates as a constraint is the point: the trial with the best objective but a failed
    KL budget is not a good point of the range."""
    s = sampler(restriction=0.5)
    s.observe(trial(0.2, (0.0,), False))
    for alpha, key in ((0.4, 1.0), (0.5, 2.0), (0.6, 3.0), (0.7, 4.0)):
        s.observe(trial(alpha, (key,), True))
    good, bad = s._split()
    assert 0.2 not in good
    assert 0.2 in bad
    # Half of four feasible trials: the two best of them, which are 0.4 and 0.5 — the trial that
    # failed the gate is not in it even though its objective was the best.
    assert good == [0.4, 0.5]


def test_the_best_candidate_is_kept_even_when_every_candidate_scores_below_minus_one():
    """The rest can be denser than the good part everywhere the candidates land, so a candidate can
    legitimately score below -1. A floor at -1 throws the fitted sample away and the proposal becomes a
    uniform draw again (issue #5)."""
    s = sampler(restriction=0.1)
    s.observe(trial(0.9, (0.0,), True))
    for _ in range(6):
        s.observe(trial(0.3, (1.0,), True))
    good, bad = s._split()
    assert good == [0.9]
    assert s._density(0.3, good) < s._density(0.3, bad)
    # Every candidate lands on the dense part, so its score is below -1 — but it is still the best
    # candidate, and the proposal has to be that point.
    assert s.propose(FixedRNG()) == 0.3


def test_no_feasible_trial_yet_leaves_no_constrained_part_to_draw_from():
    s = sampler()
    for alpha in (0.1, 0.4, 0.6, 0.9):
        s.observe(trial(alpha, (0.5,), False))
    good, bad = s._split()
    assert not good and len(bad) == 4
    assert 0.0 <= s.propose(random.Random(1)) <= 1.0


def test_a_feasible_trial_above_a_failed_one_is_a_violation_of_the_monotonicity_assumption():
    """The binary search sees a violation as it walks the range; a sampler cannot, so the same thing
    is recorded afterwards (issue #4)."""
    s = sampler()
    for alpha in (0.2, 0.5, 0.8):
        s.observe(trial(alpha, (0.5,), False))
    s.observe(trial(0.6, (0.4,), True))
    violation = s.violation()
    assert violation and violation["alpha"] == 0.6 and violation["below_infeasible_at"] == 0.5

    monotone = sampler()
    for alpha in (0.1, 0.3, 0.7):
        monotone.observe(trial(alpha, (0.5,), True))
    monotone.observe(trial(0.9, (0.6,), False))
    assert monotone.violation() is None


def test_the_run_records_which_sampler_produced_its_trials(tiny_model_and_tokenizer, monkeypatch):
    """A trace is a bisection under binary search and a set of draws under TPE, so the run has to say
    which it used (issue #5). The trial measurement is stubbed: what is under test is that the sampler
    is recorded, not the model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()

    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=PromptSet("h", ["p1"]), harmless=PromptSet("g", ["p1"]),
                            benign=PromptSet("b", ["p1"]),
                            search_sampler="tpe", tpe_trials=6, tpe_seed=7)

    def fake_trial(alpha_attn, alpha_mlp, from_grid: bool = False, alpha_in=0.0) -> dict:
        # Feasibility is not an interval over the range here, which is exactly the case the sampler
        # is for: the search's bisection could not have found the second region.
        # Feasibility is not an interval over the range here: the gates are what the sampler reads, so
        # they have to be part of the recorded trial, not a local variable.
        ok = alpha_attn <= 0.4 or alpha_attn >= 0.8
        t = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.0,
             "refusal_rate": 0.4 - 0.3 * alpha_attn, "overrefusal": 0,
             "kl_ok": ok, "over_ok": True, "capability_ok": True, "energy_ok": True,
             "at_ceiling": alpha_attn >= 1.0, "monotonic_violation_at": None,
             "grid": bool(from_grid), "sampler": search.search_sampler}
        search.trace.trials.append(t)
        return t

    monkeypatch.setattr(search, "_evaluate_trial", fake_trial)
    # Stage 1 sees a gap in the feasible set; stage 2's proposals are all on the feasible side, so the
    # only violation the run records is the one from stage 1.
    proposals = iter([0.2, 0.9, 0.3, 0.6, 0.95, 0.1, 0.85, 0.9, 0.9, 0.95, 1.0, 0.8])
    monkeypatch.setattr(TPE, "propose", lambda self, rng, n_candidates=16: next(proposals))

    result = search.run(torch.zeros(model.config.hidden_size), model)

    assert result["search_sampler"] == "tpe" and result["tpe_trials"] == 6
    assert search.trace.sampler == "tpe"
    assert all(t["sampler"] == "tpe" for t in result["trace"])
    # 0.9 is feasible although 0.6 failed: the assumption binary search needs does not hold on this
    # sample, and the record says so with the alpha where feasibility came back.
    assert result["non_monotonic"] is True
    violation = result["monotonic_violations"][0]
    assert violation["stage"] == 1 and violation["alpha"] == 0.9 and violation["below_infeasible_at"] == 0.6
    assert violation["post_hoc"] is True
    # The violation is read on the points this run measured. A point another study put carries that study's gate
    # flags, so it cannot put a violation here on a point this run never measured (issue #142, review round 5).
    assert "the points this run measured" in violation["read_on"]
    # The choice is the selection rule over the recorded trials, unchanged by the sampler: the best
    # feasible trial in the sample is the one at 0.95.
    assert result["chosen"]["alpha_attn"] == 0.95


def test_binary_search_stays_the_default_and_says_so(tiny_model_and_tokenizer, monkeypatch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()

    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=PromptSet("h", ["p1"]), harmless=PromptSet("g", ["p1"]),
                            benign=PromptSet("b", ["p1"]))

    def fake_trial(alpha_attn, alpha_mlp, from_grid: bool = False, alpha_in=0.0) -> dict:
        t = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.0,
             "refusal_rate": 0.0, "overrefusal": 0, "kl_ok": True, "over_ok": True,
             "capability_ok": True, "energy_ok": True, "at_ceiling": alpha_attn >= 1.0,
             "monotonic_violation_at": None, "grid": bool(from_grid), "sampler": search.search_sampler}
        search.trace.trials.append(t)
        return t

    monkeypatch.setattr(search, "_evaluate_trial", fake_trial)
    result = search.run(torch.zeros(model.config.hidden_size), model, iterations=2)

    assert result["search_sampler"] == "binary"
    assert all(t["sampler"] == "binary" for t in result["trace"])
    # Feasible everywhere, so the maximum is the ceiling: that is what binary search returns and what
    # a TPE trace would not be able to claim (issue #5).
    assert result["alpha_attn"] == 1.0 and result["binding"] == "ceiling"


def test_the_search_rejects_a_trial_count_that_cannot_draw(tiny_model_and_tokenizer):
    """A sampler that cannot draw has no sample, so there is no density to read from and the stage has
    nothing to pick (issue #5)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()

    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=PromptSet("h", ["p1"]), harmless=PromptSet("g", ["p1"]),
                            benign=PromptSet("b", ["p1"]),
                            search_sampler="tpe", tpe_trials=0)
    with pytest.raises(ValueError):
        search.run(torch.zeros(model.config.hidden_size), model)


def test_the_parser_rejects_a_nonpositive_tpe_trial_count():
    """The cost knob has to fail before the model load, not inside the search (issue #5)."""
    from ablator.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["edit", "--model", "m", "--run-dir", "r",
                              "--search-sampler", "tpe", "--tpe-trials", "3"])
    assert args.tpe_trials == 3
    for value in ("0", "-4"):
        with pytest.raises(SystemExit):
            parser.parse_args(["edit", "--model", "m", "--run-dir", "r", "--tpe-trials", value])
