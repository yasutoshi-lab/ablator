"""Which function produced the router's probability, and what the record can say about it (issue #192).

The tests read the counters apart from a model: the tuple the router answered with, the mask the batch carried,
and the config the run read. What has to hold is that a row the router already normalized is not normalized
again by the count, that the function is named by the config or named as the count's own reading, and that the
weight the model applies on its selection is kept apart from the probability row the mapping divides. No card is
read: the numbers the tests weigh are the tensors the test put (docs/proposal.md 7-C-1).
"""

import math

import pytest
import torch

from ablator.extract.routing import RouterCounters, expert_scale, scoring_function_from

EXPERTS = 4
LAYER = 0
ONE = torch.ones(1, 1)


def _row(values):
    """The row one token's router answer carried (issue #192)."""
    return torch.tensor([values])


def _single(row):
    """The row one token's router answer carried, not the batch it came in on (issue #192)."""
    return row[0] if row.dim() == 2 else row


def _probability_reading(counters, row):
    values, reading = counters.probability_reading(_single(row))
    return [round(float(v), 6) for v in values.tolist()], reading


def test_a_row_the_router_already_normalized_is_read_as_the_router_put_it():
    """A row that sums to 1 is the normalization the router put. Reading it through softmax again would put the
    mass twice, so the record names the row as the router's own answer and names no function (issue #192)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS, normalization="softmax")
    probs = _row([0.4, 0.3, 0.2, 0.1])
    counters.record(LAYER, (probs, _row([0.666667, 0.333333]), _row([0, 1])), ONE)
    read = _probability_reading(counters, probs)[1]
    assert "read because the row the count read sums to 1" in read
    assert "The config names no function, so the count did not apply one" in read
    block = counters.table()["layers"][LAYER]
    assert block["probability_read_as"] == read
    assert block["probability_sum"] == [0.4, 0.3, 0.2, 0.1]
    # The weight the model multiplies by is the same mass renormalized over the top-k, so it is a different
    # number and is named apart from the row the mapping reads (issue #192).
    assert block["applied_weight_sum"] == [0.666667, 0.333333, 0.0, 0.0]
    assert "renormalizing over the top-k" in block["applied_weight_read_as"]


def test_the_function_the_config_named_is_the_one_the_probability_is_read_with():
    """The config names the function for some families. A row that does not sum to 1 is the logits the router put,
    so the reading is the config's function and the record says so (issue #192)."""
    counters = RouterCounters(top_k=1, position="all_tokens", expert_count=EXPERTS, normalization="sigmoid")
    logits = _row([1.0, 2.0, 0.0, 0.0])
    counters.record(LAYER, logits, ONE)
    values, read = _probability_reading(counters, logits)
    assert read == "sigmoid, the function the config named"
    assert values == [round(float(v), 6) for v in torch.sigmoid(_single(logits).float()).tolist()]
    assert not math.isclose(sum(values), 1.0, abs_tol=1e-4)
    # The row does not sum to 1, so the check could not read it as the router's own normalization and the function
    # named by the config is what produced the number (issue #192).
    assert counters.probability_read_from[LAYER] == read


def test_a_config_that_named_no_function_leaves_the_reading_as_the_count_s_own():
    """The count can still produce a number, but it cannot call it the model's normalization, so the record names
    the function as the count's reading and names the config as naming nothing (issue #192)."""
    counters = RouterCounters(top_k=1, position="all_tokens", expert_count=EXPERTS)
    logits = _row([1.0, 2.0, 0.0, 0.0])
    counters.record(LAYER, logits, ONE)
    read = _probability_reading(counters, logits)[1]
    assert read == ("softmax the count applied on the logits the router put. The config named no scoring "
                    "function, so this is the count's reading, not the normalization the model applies")
    assert counters.normalization is None


def test_the_config_block_that_names_the_function_is_named_by_the_key_it_put():
    """A wrapper config puts the router's keys on its text block, so the record names which side answered. A config
    that names nothing answers `None`, which is not a function the count picked for it (issue #192)."""
    from types import SimpleNamespace

    plain = SimpleNamespace(scoring_func="sigmoid")
    assert scoring_function_from(plain) == ("sigmoid", "scoring_func on the config")
    wrapper = SimpleNamespace(text_config=SimpleNamespace(expert_selection_fn="softmax"))
    assert scoring_function_from(wrapper) == ("softmax", "expert_selection_fn on the text block the config put")
    # A value outside the two functions the count can name is not a function the config put.
    assert scoring_function_from(SimpleNamespace(scoring_func="topk")) == (None, "the config named no scoring function")
    assert scoring_function_from(None) == (None, "no config was read")


def test_a_top_k_weight_element_is_not_read_as_the_probability_row():
    """A router that answers with its selection and the weights on that selection put no mass on the experts it
    did not choose, so the probability row names nothing read and the weights are read on the picked experts
    (issue #192, PR #169 review round 1)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    counters.record(LAYER, (_row([1, 3]), _row([0.6, 0.4])), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["probability_read_as"].startswith("the indices")
    assert block["probability_sum"] == [0.0, 0.0, 0.0, 0.0]
    assert block["applied_weight_sum"] == [0.0, 0.6, 0.0, 0.4]
    assert block["counts"] == [0, 1, 0, 1]
    # The element carries one weight per selection, so the count can put it on the picked experts and the record
    # names it as the number the model multiplies by, not as the row the mapping divides (issue #192).
    assert "renormalizing over the top-k" in block["applied_weight_read_as"]
    assert block["experts_named_by"] == "the expert count the config put"


def test_the_weights_are_put_on_the_picked_experts_in_the_order_the_router_put_them():
    """The selection and the weights come from one top-k call, so the order the tuple put is the correspondence
    the count reads on. A row read through the flattened batch is the same row the router answered with
    (issue #192, issue #133)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    picked = torch.tensor([[3, 0], [1, 2]])
    weights = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
    counters.record(LAYER, (picked, weights), torch.ones(2, 1))
    block = counters.table()["layers"][LAYER]
    # The row the router answered with is the flattened block, so the weights land on the experts the tuple named
    # in the order the tuple put them: row 0 picked 3 and 0 with 0.7 and 0.3, row 1 picked 1 and 2 with 0.6 and
    # 0.4 (issue #192, issue #133).
    assert block["applied_weight_sum"] == [0.3, 0.6, 0.4, 0.7]
    assert block["tokens_read"] == 2 and block["rows_read"] == 2


def test_the_mapping_names_which_side_of_the_reading_the_mean_was_read_on():
    """The mean divides the probability row, not the weight the model applies, so a run that read both has to say
    which of the two the number came from (issue #192)."""
    harmful = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    benign = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    harmful.record(LAYER, (_row([0.4, 0.3, 0.2, 0.1]), _row([0.666667, 0.333333]), _row([0, 1])), ONE)
    benign.record(LAYER, (_row([0.1, 0.2, 0.3, 0.4]), _row([0.4, 0.6]), _row([3, 2])), ONE)
    read = expert_scale({"harmful": harmful, "benign": benign}, mapping="weighted_mean", min_weight=0.1)
    assert read["per_layer"][LAYER]["read_as"].endswith(
        "on the counts they put. The mean is read on the probability row, not on the weight the model applies "
        "on its selection")
    # The mean is read on the row, so the numbers on the picked experts are the router's mass and not the weight
    # the block multiplied by: the two sides put different numbers and the record keeps them apart.
    assert read["per_layer"][LAYER]["scale"][0] == pytest.approx(0.4 - 0.1, abs=1e-6)
    only_counts = expert_scale({"harmful": harmful, "benign": benign}, mapping="difference", min_weight=0.1)
    assert "the weight the model applies" not in only_counts["per_layer"][LAYER]["read_as"]


def test_rows_that_did_not_agree_on_the_check_are_named_as_not_agreeing():
    """The check runs on the rows the count read. A layer whose rows carried different kinds of elements cannot
    be named as one reading, so the record keeps both (issue #192)."""
    counters = RouterCounters(top_k=1, position="all_tokens", expert_count=EXPERTS)
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1], [1.0, 2.0, 0.0, 0.0]])
    counters.record(LAYER, probs, torch.ones(1, 2))
    read = counters.probability_read_from[LAYER]
    assert "did not agree" in read
    assert "read because the row the count read sums to 1" in read and "softmax the count applied" in read


def test_the_normalization_the_run_named_is_checked_before_the_probability_is_read():
    """A function the count cannot name is not a reading it can record, so the check answers before any row is
    accumulated (issue #192)."""
    with pytest.raises(ValueError) as exc:
        RouterCounters(top_k=1, normalization="topk")
    assert "not one of" in str(exc.value) and "which function produced the probability" in str(exc.value)
    # A run that named no function is not a run that picked one: the count keeps the value as None so the record
    # can name the reading as its own (issue #192).
    counters = RouterCounters(top_k=1)
    assert counters.normalization is None
    assert counters.pending_mask is None
