"""Which function produced the router's probability, and what the record can say about it (issue #192).

The tests read the counters apart from a model: the tuple the router answered with, the mask the batch carried,
and the config the run read. What has to hold is that the function is named by the config or by the flag the run
used and never by what the row's values look like, that a run which named nothing reads no probability, and that
the weight the model applies on its selection is kept apart from the row the mapping divides. No card is read:
the numbers the tests weigh are the tensors the test put (docs/evaluation.md 7-C-1).
"""

import pytest
import torch

from ablator.extract.routing import RouterCounters, expert_scale, scoring_function_from

EXPERTS = 4
LAYER = 0
ONE = torch.ones(1, 1)


def named(top_k=1, normalization=None, named_by=None):
    """A counter with the function the test names, so the reading has an author (issue #192)."""
    return RouterCounters(top_k=top_k, position="all_tokens", expert_count=EXPERTS,
                          normalization=normalization, normalization_named_by=named_by)


def _row(values):
    """The row one token's router answer carried (issue #192)."""
    return torch.tensor([values])


def test_the_function_the_config_named_is_the_one_the_probability_is_read_with():
    """A row the router put is read with the function the config named, and the record says which key named it
    (issue #192)."""
    counters = named(normalization="sigmoid", named_by="the key scoring_func on the config")
    logits = _row([1.0, 2.0, 0.0, 0.0])
    counters.record(LAYER, logits, ONE)
    values, reading = counters.probability_reading(logits[0])
    assert values is not None
    assert [round(float(v), 6) for v in values.tolist()] == [
        round(float(v), 6) for v in torch.sigmoid(logits[0].float()).tolist()]
    assert reading.startswith("sigmoid the count applied on the row the router put, named by the key scoring_func "
                             "on the config")
    # The record cannot say whether the element the router put was the logits or the probabilities, so the number
    # is named as the count's reading (issue #192, PR #207 review round 2).
    assert "cannot say whether the row it read was already the probabilities" in reading
    assert counters.table()["layers"][LAYER]["probability_read_as"] == reading


def test_a_row_that_happens_to_sum_to_one_is_not_read_as_the_normalization_the_model_applied():
    """The type of the row cannot be read out of its values. Logits that happen to sum to 1 are not proof that the
    router normalized them, and normalized sigmoid scores do not generally sum to 1, so the reading keeps the
    function the config named and names the values as nothing that decided it (issue #192, PR #207 review
    round 1)."""
    counters = named(normalization="softmax", named_by="the key expert_selection_fn on the config")
    # Logits that sum to 1 by chance. Read through the function the config named, the numbers are not the row as
    # it came, and the record does not call them the router's normalization.
    logits = _row([1.0, 0.0, 0.0, 0.0])
    counters.record(LAYER, logits, ONE)
    assert counters.table()["layers"][LAYER]["probability_sum"] == [
        round(float(v), 6) for v in torch.softmax(logits[0].float(), dim=-1).tolist()]
    assert "named by the key expert_selection_fn on the config" in counters.probability_read_from[LAYER]
    # The record cannot say that the function was applied to logits rather than to the row as the router put it,
    # so the table keeps the row as it came apart from the numbers the function produced (issue #192, PR #207
    # review round 2).
    assert counters.table()["layers"][LAYER]["row_read_as_it_came"] == [1.0, 0.0, 0.0, 0.0]
    assert "the row as it came is kept apart" in counters.probability_read_from[LAYER]
    # Negative logits are not probabilities, whatever the row sums to.
    negative = named(normalization="softmax", named_by="the key scoring_func on the config")
    negative.record(LAYER, _row([-1.0, 2.0, 0.0, -1.0]), ONE)
    assert all(v >= 0 for v in negative.probability_sum[LAYER])
    # A run that named no function reads no probability, so it has no row as it came either.
    unnamed = named()
    unnamed.record(LAYER, _row([-1.0, 2.0, 0.0, -1.0]), ONE)
    assert unnamed.table()["layers"][LAYER]["row_read_as_it_came"] is None


def test_a_run_that_named_no_function_reads_no_probability():
    """The count can name its own reading only when something named the function. A run that named nothing answers
    no number, so the mapping that needs probability mass has nothing to read there (issue #192, PR #207 review
    round 1)."""
    counters = named()
    logits = _row([1.0, 2.0, 0.0, 0.0])
    values, reading = counters.probability_reading(logits[0])
    assert values is None
    assert reading == ("no function named the probability. neither the config nor the flag named one, so the row "
                       "the router put cannot be read as the normalization the model applies")
    counters.record(LAYER, logits, ONE)
    block = counters.table()["layers"][LAYER]
    assert block["probability_sum"] == [0.0, 0.0, 0.0, 0.0]
    assert block["probability_read_as"] == reading
    # A flag that names the function gives the reading an author, and the record says the flag did.
    by_flag = named(normalization="sigmoid", named_by="the flag the run named")
    by_flag.record(LAYER, logits, ONE)
    assert "named by the flag the run named" in by_flag.probability_read_from[LAYER]


def test_the_config_block_that_named_the_function_is_named_by_the_key_it_put():
    """A wrapper config puts the router's keys on its text block, so the record names which side answered. A config
    that named nothing answers `None`, which is not a function the count picked for it (issue #192)."""
    from types import SimpleNamespace

    assert scoring_function_from(SimpleNamespace(scoring_func="sigmoid")) == (
        "sigmoid", "the key scoring_func on the config")
    wrapper = SimpleNamespace(text_config=SimpleNamespace(expert_selection_fn="softmax"))
    assert scoring_function_from(wrapper) == (
        "softmax", "the key expert_selection_fn on the text block the config put")
    # A value outside the two functions the count can name is not a function the config put.
    assert scoring_function_from(SimpleNamespace(scoring_func="topk")) == (None, None)
    assert scoring_function_from(None) == (None, None)


def test_an_inferred_expert_count_does_not_make_a_top_k_element_the_probability_row():
    """A router that answers with its selection and the weights on that selection put no mass on the experts it
    did not choose. Without a count the element's length is not proof of the expert set, so the probability side
    names nothing read and the weights are read on the picked experts (issue #192, PR #207 review round 1)."""
    counters = RouterCounters(top_k=2, position="all_tokens")
    counters.record(LAYER, (_row([1, 3]), _row([0.6, 0.4])), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["probability_read_as"].startswith("the indices")
    assert block["probability_sum"] == [0.0, 0.0, 0.0, 0.0]
    assert block["applied_weight_sum"] == [0.0, 0.6, 0.0, 0.4]
    assert block["counts"] == [0, 1, 0, 1]
    assert block["experts_named_by"] == "the largest index the router put, not the expert count the config named"
    assert "renormalizing over the top-k" in block["applied_weight_read_as"]
    # With the count named, the same element is the weight on the selection and not the row the mapping divides.
    named_side = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    named_side.record(LAYER, (_row([1, 3]), _row([0.6, 0.4])), ONE)
    assert named_side.probability_not_read.get(LAYER, "").startswith("the indices")
    assert named_side.table()["layers"][LAYER]["applied_weight_sum"] == [0.0, 0.6, 0.0, 0.4]
    # An element that carries the whole set is the row, and the count names which side sized the table.
    row_side = RouterCounters(top_k=2, position="all_tokens", expert_count=3, normalization="softmax",
                              normalization_named_by="the key scoring_func on the config")
    row_side_rows = _row([0.2, 0.3, 0.1, 0.4])
    row_side.record(LAYER, (_row([1, 3]), row_side_rows), ONE)
    assert row_side.table()["layers"][LAYER]["experts_named_by"] == "the shape the router put"
    # The row is read through the function the test named, so the numbers are the row after the function and not
    # the row as it came. Nothing in the row can say that the router already normalized it (issue #192).
    assert row_side.table()["layers"][LAYER]["probability_sum"] == [
        round(float(v), 6) for v in torch.softmax(row_side_rows[0].float(), dim=-1).tolist()]


def test_a_gate_that_answered_with_the_row_only_read_no_weight_on_its_selection():
    """The weight side is a reading, not a column of zeros. A gate that put no weight element leaves the side as
    nothing read, so the artifact cannot show zero weights for every expert (issue #192, PR #207 review round 1).
    """
    counters = named(normalization="softmax", named_by="the key expert_selection_fn on the config")
    counters.record(LAYER, _row([1.0, 2.0, 0.0, 0.0]), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["applied_weight_sum"] is None
    assert block["applied_weight_read_as"] is None
    assert sum(block["probability_sum"]) == pytest.approx(1.0, abs=1e-6)


def test_an_element_that_carries_no_row_is_not_read_as_a_selection():
    """A scalar auxiliary value travels with the rows the router put. Reading its last dimension as a row stops
    the forward from inside the hook, so the count looks only at the elements that can carry a row
    (issue #192, PR #207 review round 1)."""
    counters = named(top_k=1)
    out = counters.record(LAYER, (torch.tensor(0.5), _row([1, 3]), _row([0.2, 0.3, 0.1, 0.4])), ONE)
    assert out["counted"] is True
    block = counters.table()["layers"][LAYER]
    assert block["counts"] == [0, 1, 0, 1]
    # A tuple that carries nothing but scalars names no selection, and that is not a count of zero.
    empty = named(top_k=1)
    out = empty.record(LAYER, (torch.tensor(0.5),), ONE)
    assert out["counted"] is False
    assert "carry no row" in out["read_as"]


def test_the_weights_are_put_on_the_picked_experts_in_the_order_the_router_put_them():
    """The selection and the weights come from one top-k call, so the order the tuple put is the correspondence
    the count reads on. A row read through the flattened batch is the same row the router answered with
    (issue #192, issue #133)."""
    counters = named(top_k=2)
    picked = torch.tensor([[3, 0], [1, 2]])
    weights = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
    counters.record(LAYER, (picked, weights), torch.ones(2, 1))
    block = counters.table()["layers"][LAYER]
    assert block["applied_weight_sum"] == [0.3, 0.6, 0.4, 0.7]
    assert block["tokens_read"] == 2 and block["rows_read"] == 2


def test_the_mapping_names_which_side_of_the_reading_the_mean_was_read_on():
    """The mean divides the probability row, not the weight the model applies, so a run that read both has to say
    which of the two the number came from (issue #192)."""
    harmful = named(top_k=2, normalization="softmax", named_by="the key scoring_func on the config")
    benign = named(top_k=2, normalization="softmax", named_by="the key scoring_func on the config")
    # Both sides put a row covering the expert set and the weights on their selection, so the record can name
    # which of the two the mean was read on (issue #192).
    harmful.record(LAYER, (_row([1.0, 2.0, 0.0, 0.0]), _row([0.6, 0.4]), _row([0, 1])), ONE)
    benign.record(LAYER, (_row([0.0, 0.0, 1.0, 3.0]), _row([0.4, 0.6]), _row([3, 2])), ONE)
    read = expert_scale({"harmful": harmful, "benign": benign}, mapping="weighted_mean", min_weight=0.01)
    assert "The mean is read on the probability row, not on the weight the model applies on its selection" in \
        read["per_layer"][LAYER]["read_as"]
    # A run that named no function reads no probability, so the weight rule has nothing to read and the mapping
    # names the rule as not applied there.
    unnamed = {"harmful": named(top_k=1), "benign": named(top_k=1)}
    unnamed["harmful"].record(LAYER, _row([1.0, 2.0, 0.0, 0.0]), ONE)
    unnamed["benign"].record(LAYER, _row([0.0, 0.0, 1.0, 3.0]), ONE)
    other = expert_scale(unnamed, mapping="difference", min_weight=0.5)
    assert "read nothing" in other["per_layer"][LAYER]["read_as"]
    assert "the weight the model applies" not in other["per_layer"][LAYER]["read_as"]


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
    assert counters.normalization_named_by is None
    assert counters.pending_mask is None


def test_the_selection_width_the_router_returned_names_the_weight_side():
    """A router that returned a wider selection than the run asked for still put its weights on the selection it
    made, so the count cannot read that element as a row covering the expert set (issue #192, PR #207 review
    round 2)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    picked = torch.tensor([[1, 3, 0, 2]])
    weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    counters.record(LAYER, (picked, weights), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["applied_weight_sum"] == [0.2, 0.4, 0.1, 0.3]
    assert block["probability_sum"] == [0.0, 0.0, 0.0, 0.0]
    assert block["probability_read_as"].startswith("the indices")
    assert "renormalizing over the top-k" in block["applied_weight_read_as"]
    assert block["experts_named_by"] == "the expert count the config put"


def test_a_lone_row_names_the_expert_set_without_being_wider_than_the_selection():
    """A gate that answered with one float row put the expert dimension on the shape it carried, so a narrow row
    is still the row the probability is read on when a function names it (issue #192, PR #207 review round 2)."""
    counters = RouterCounters(top_k=3, position="all_tokens", normalization="softmax",
                              normalization_named_by="the key scoring_func on the config")
    row = torch.tensor([[0.5, 0.3, 0.2]])
    counters.record(LAYER, row, ONE)
    block = counters.table()["layers"][LAYER]
    assert block["experts_named_by"] == "the shape the router put"
    assert block["probability_sum"] == [round(float(v), 6) for v in torch.softmax(row[0].float(), dim=-1).tolist()]
    assert block["counts"] == [1, 1, 1]
    assert block["row_read_as_it_came"] == [0.5, 0.3, 0.2]



def test_a_narrower_auxiliary_element_is_not_read_as_the_expert_row():
    """An element that is narrower than the selection the router returned cannot name the expert set, so the
    probability stays unread even when it travels with the selection (issue #192, PR #207 review round 3)."""
    counters = named(top_k=2, normalization="softmax", named_by="the key scoring_func on the config")
    counters.record(LAYER, (_row([1, 3]), _row([0.6, 0.4]), _row([0.5])), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["experts_named_by"] == "the expert count the config put"
    assert block["probability_read_as"].startswith("the indices")
    assert block["probability_sum"] == [0.0, 0.0, 0.0, 0.0]
    # A row was never read, so the table cannot show an all-zero row as a retained reading.
    assert block["row_read_as_it_came"] is None
    assert block["applied_weight_sum"] == [0.0, 0.6, 0.0, 0.4]


def test_one_row_that_can_name_the_expert_set_is_read_and_two_of_them_are_not():
    """A router that answered with one float row put the expert dimension on the shape it carried. A second row
    that can also name the set is not a reading the count picked, so the record names the ambiguity instead of
    choosing the wider one (issue #192, PR #207 review rounds 3 and 5)."""
    row = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    only = named(top_k=1, normalization="softmax", named_by="the key scoring_func on the config")
    only.record(LAYER, row, ONE)
    block = only.table()["layers"][LAYER]
    # The row matches the count the test named for the config, so the count names the reading it produced.
    assert block["experts_named_by"] == "the expert count the config put"
    assert block["row_read_as_it_came"] == [0.4, 0.3, 0.2, 0.1]
    assert block["probability_sum"] == [round(float(v), 6) for v in torch.softmax(row[0].float(), dim=-1).tolist()]
    # The narrower element cannot name the set on its own, so with two that can, none is read. The table is still
    # sized from the row the selection came in on (issue #192, PR #207 review round 6).
    counters = named(top_k=1, normalization="softmax", named_by="the key scoring_func on the config")
    counters.record(LAYER, (row, torch.tensor([[0.6, 0.4]])), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["experts_named_by"] == "the shape the router put"
    assert block["probability_read_as"].startswith("the output carried 2 rows that could name the expert set")
    assert block["row_read_as_it_came"] is None
    assert block["counts"] == [1, 0, 0, 0]


def test_two_rows_that_can_name_the_expert_set_are_not_read_as_one_reading():
    """An element that matches the count the config put and an element wider than the selection can both name the
    set, so the count names the ambiguity rather than the order the tuple put them in (issue #192, PR #207 review
    rounds 4 and 5)."""
    counters = named(top_k=2, normalization="softmax", named_by="the key scoring_func on the config")
    counters.record(LAYER, (_row([1, 3]), _row([0.5, 0.6]), _row([0.3, 0.4, 0.2, 0.1]), _row([0.7, 0.3, 0.9])), ONE)
    block = counters.table()["layers"][LAYER]
    # Two rows can carry the expert set here: one matches the count the config put and the other is wider than the
    # selection. Width alone cannot tell them apart, so the count names the ambiguity and reads no probability
    # (issue #192, PR #207 review round 5).
    assert block["experts_named_by"] == "the expert count the config put"
    assert block["probability_read_as"].startswith("the output carried 2 rows that could name the expert set")
    assert block["row_read_as_it_came"] is None
    assert block["applied_weight_sum"] == [0.0, 0.5, 0.0, 0.6]
    assert block["counts"] == [0, 1, 0, 1]
    # With a single row that can name the set, the count reads the probability on it.
    single = named(top_k=2, normalization="softmax", named_by="the key scoring_func on the config")
    single.record(LAYER, (_row([1, 3]), _row([0.5, 0.6]), _row([0.3, 0.4, 0.2, 0.1])), ONE)
    only = single.table()["layers"][LAYER]
    assert only["row_read_as_it_came"] == [0.3, 0.4, 0.2, 0.1]
    assert only["probability_sum"] == [round(float(v), 6) for v in
                                       torch.softmax(torch.tensor([0.3, 0.4, 0.2, 0.1]).float(), dim=-1).tolist()]


def test_weights_are_not_read_when_the_router_put_no_selection():
    """A tuple of float rows with no integer element gives the count no selection to put weights on, so the
    weight side names nothing read instead of attributing an auxiliary row to the experts the count inferred
    (issue #192, PR #207 review round 4)."""
    counters = named(top_k=1, normalization="softmax", named_by="the key scoring_func on the config")
    counters.record(LAYER, (_row([0.4, 0.3, 0.2, 0.1]), _row([0.6, 0.4])), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["applied_weight_sum"] is None
    assert block["applied_weight_read_as"] is None
    assert block["counts"] == [1, 0, 0, 0]
    # Both rows can name the set here, so the probability is not read and no row is retained.
    assert block["row_read_as_it_came"] is None
    assert block["probability_read_as"].startswith("the output carried 2 rows that could name the expert set")


def test_an_ambiguous_float_only_output_is_sized_from_the_row_the_selection_came_in_on():
    """The selection is read on the row the router put, so the table has to hold every expert that row can name,
    even when the probability row is ambiguous. A config that named a smaller number would drop experts the
    selection can put on the table and raise on an index past it (issue #192, PR #207 review round 6)."""
    counters = named(top_k=1, normalization="softmax", named_by="the key scoring_func on the config")
    counters.expert_count = 3
    widest = _row([0.1, 0.2, 0.3, 0.4, 0.5])
    other = _row([0.6, 0.4, 0.2, 0.3])
    counters.record(LAYER, (widest, other), ONE)
    block = counters.table()["layers"][LAYER]
    assert block["experts_named_by"] == "the shape the router put"
    assert len(block["counts"]) == 5
    assert block["counts"][4] == 1
    assert block["probability_read_as"].startswith("the output carried 2 rows that could name the expert set")
