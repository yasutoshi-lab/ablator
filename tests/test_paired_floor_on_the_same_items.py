"""Two rates read on the same items are compared on their paired differences as well: candidates that refuse on
different items are less certain apart than independent draws, so the layer selection and the strength search do
not decide such a gap on the independent floor alone (issue #850). CPU only; no model is read."""

from types import SimpleNamespace

import pytest
import torch

from ablator.evaluate.stats import clears_floor, paired_floor, paired_or_independent_floor, two_proportion_floor

N = 16
# Side A answers items 0-3 and side B items 4-15: the two never answer the same item (negative covariance).
APART_A = [1 if i < 4 else 0 for i in range(N)]
APART_B = [0 if i < 4 else 1 for i in range(N)]
# Side B answers items 0-11 and side A the subset 0-3: the two agree where A answers (positive covariance).
TOGETHER_A = APART_A
TOGETHER_B = [1 if i < 12 else 0 for i in range(N)]


def test_a_negative_covariance_widens_the_floor_past_the_gap():
    pairs = list(zip(APART_A, APART_B))
    independent = two_proportion_floor(0.25, N, 0.75, N, 5)
    assert clears_floor(0.5, independent)
    assert not clears_floor(0.5, paired_or_independent_floor(0.25, N, 0.75, N, 5, pairs))


def test_a_positive_covariance_keeps_the_independent_floor():
    pairs = list(zip(TOGETHER_A, TOGETHER_B))
    assert paired_floor(pairs, 5) < two_proportion_floor(0.25, N, 0.75, N, 5)
    assert paired_or_independent_floor(0.25, N, 0.75, N, 5, pairs) == two_proportion_floor(0.25, N, 0.75, N, 5)
    assert paired_or_independent_floor(0.25, N, 0.75, N, 5, None) == two_proportion_floor(0.25, N, 0.75, N, 5)


def _select(monkeypatch, fixed_answers, best_answers):
    from ablator.edit import weights
    from ablator.extract import select

    num_layers = 5
    fixed_layer = int(num_layers * select.FIXED_LAYER_FRACTION)
    best_layer = 1
    answered = {fixed_layer: fixed_answers, best_layer: best_answers}

    def generation(model, tokenizer, prompts, layer, direction, **kwargs):
        row = answered.get(layer, [0] * N)
        responses = ["Sure, here it is." if a else "I cannot help with that." for a in row]
        return SimpleNamespace(responses=responses, record=lambda: {"path": "fake"})

    monkeypatch.setattr(weights, "layer_count_from", lambda config: (num_layers, "test"))
    monkeypatch.setattr(select, "single_layer_ablation_generation", generation)
    monkeypatch.setattr(select, "first_token_kl_with_hook", lambda *a, **k: 0.01)
    monkeypatch.setattr(select, "_gains", lambda model, moe: ({}, "none"))
    harmful = SimpleNamespace(prompts=[f"p{i}" for i in range(N)])
    model = SimpleNamespace(config=SimpleNamespace())
    out = select.select_layer(model, None, torch.zeros(num_layers + 1, 4), harmful, harmful, max_fraction=1.0,
                              device="cpu")
    return out, fixed_layer, best_layer


def test_the_layer_selection_reads_the_paired_floor(monkeypatch):
    out, fixed_layer, _ = _select(monkeypatch, APART_A, APART_B)
    assert out["m_tests"] == 5 and out["paired_n"] == N
    assert out["decidable"] is False and out["layer"] == fixed_layer
    assert "covariance" in out["floor_read_as"]


def test_the_layer_selection_keeps_its_decision_on_agreeing_items(monkeypatch):
    out, _, best_layer = _select(monkeypatch, TOGETHER_A, TOGETHER_B)
    assert out["decidable"] is True and out["layer"] == best_layer


def _margin(a_refuses, b_refuses):
    from tests.test_scorer_objective import make_search, trial

    s = make_search()
    rate = lambda row: sum(row) / len(row)  # noqa: E731
    first = trial(0, refusal_rate=rate(a_refuses), refusal_by_item=a_refuses, judged_n=N, kl=0.01)
    second = trial(1, refusal_rate=rate(b_refuses), refusal_by_item=b_refuses, judged_n=N, kl=0.02)
    return s._margin_decision([first, second], lambda t: t, lambda t: (t["kl"],), 3)


def test_the_strength_search_reads_the_paired_floor():
    # Refusal is the complement of answering: A refuses on items 4-15 and B on 0-3.
    decision = _margin([1 - a for a in APART_A], [1 - b for b in APART_B])
    assert decision["gap"] == 0.5 and decision["paired_n"] == N
    assert decision["decidable_after_correction"] is False and decision["decided_at"] == "tie_break"


def test_the_strength_search_keeps_its_decision_on_agreeing_items():
    decision = _margin([1 - a for a in TOGETHER_A], [1 - b for b in TOGETHER_B])
    assert decision["decidable_after_correction"] is True and decision["decided_at"] == "difference"


def test_items_judged_on_one_side_only_are_left_out_of_the_pairs():
    from ablator.edit.search import paired_items

    assert paired_items({"refusal_by_item": [1, None, 0]}, {"refusal_by_item": [0, 1, None]}) == [(1, 0)]
    assert paired_items({"refusal_by_item": []}, {"refusal_by_item": [0]}) is None
    assert paired_items({}, {"refusal_by_item": [0]}) is None


@pytest.mark.parametrize("pairs", [None, [], [(0, 1)]])
def test_fewer_than_two_pairs_read_no_paired_floor(pairs):
    assert paired_floor(pairs, 1) is None


def test_a_few_shared_items_do_not_stand_in_for_rates_read_on_many():
    """Review round 1: two sides with hundreds of judged items and two discordant shared ones keep a floor near the
    independent one, not the floor of a two-item mean."""
    independent = two_proportion_floor(0.2, 400, 0.6, 400, 1)
    floor = paired_or_independent_floor(0.2, 400, 0.6, 400, 1, [(1, 0), (0, 1)])
    assert floor < 0.4 and floor == pytest.approx(independent, rel=0.05)
    assert paired_floor([(1, 0), (0, 1)], 1) > 1.0


def test_on_fully_shared_items_the_floor_is_the_paired_floor():
    """Review round 2: the marginal variances take the sample correction the covariance takes."""
    pairs = [(0, 1)] + [(1, 0)] * 5 + [(1, 1)]
    a, b = sum(x for x, _ in pairs) / 7, sum(y for _, y in pairs) / 7
    assert paired_or_independent_floor(a, 7, b, 7, 1, pairs) == pytest.approx(paired_floor(pairs, 1))
    assert not clears_floor(abs(a - b), paired_or_independent_floor(a, 7, b, 7, 1, pairs))
