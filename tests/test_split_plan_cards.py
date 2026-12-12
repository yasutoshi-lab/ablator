"""Issue #397: a card with no room is left out of the split, and a model one card holds is planned on it alone."""

from ablator import backend as b

G = b.GIB
# The head counts a tensor split has to divide, named by the test (issue #693).
HEADS = {"num_attention_heads": 32, "num_key_value_heads": 8, "read_from": "named by the test"}


def _snap(*cards):
    return {"gpus": [{"index": i, "free_bytes": int(free * G), "total_bytes": int(total * G),
                      "headroom_bytes": int(total * G) // 20} for i, (free, total) in enumerate(cards)],
            "ram_available_bytes": 100 * G}


def test_a_card_another_process_holds_is_left_out_and_the_model_goes_on_the_card_that_holds_it():
    snap = _snap((46, 48), (0.5, 48))
    plan = b.split_plan(snap, 16 * G)
    assert (plan["tensor_parallel_size"], plan["pipeline_parallel_size"]) == (1, 1)
    assert plan["cards_used"] == [0] and plan["offload_per_card_gb"] == 0.0
    assert [e["index"] for e in plan["cards_left_out"]] == [1]
    utilization, read = b.utilization_for(snap, plan)
    assert utilization > 0.8 and [c["index"] for c in read["cards"]] == [0]


def test_the_cards_left_after_a_full_one_are_the_ones_the_child_sees():
    """Card 0 is full, so the split runs on cards 1 and 2, and the child's mapping is narrowed to them."""
    snap = _snap((0.5, 24), (20, 24), (20, 24))
    plan = b.split_plan(snap, 30 * G, heads=HEADS)
    assert plan["cards_used"] == [1, 2] and plan["tensor_parallel_size"] == 2
    card, note = b.child_mapping(None, plan)
    assert card == "1,2" and "narrowed" in note
    # The leading cards are what the engine takes from the inherited mapping, so it is kept.
    keep = b.split_plan(_snap((20, 24), (20, 24)), 30 * G, heads=HEADS)
    assert b.child_mapping(None, keep)[0] is None


def test_no_card_with_room_builds_no_candidate_and_names_why(monkeypatch):
    monkeypatch.setattr(b, "vllm_available", lambda: True)
    snap = _snap((0.5, 48))
    assert b.vllm_candidates(snap, 8 * G, 256) == []
    decision = b.derive_settings("vllm", "model", 256, snapshot=snap, size=8 * G, native_context=4096)
    assert decision["backend"] == "hf" and "memory fraction of zero" in decision["fallback_reason"]


def test_a_card_whose_fraction_rounds_to_zero_is_left_out():
    """PR #436 review round 1: a card just over the margin gives a fraction under one hundredth."""
    snap = _snap((40, 48), (1.05, 8))
    plan = b.split_plan(snap, 60 * G)
    assert plan["cards_used"] == [0] and [e["index"] for e in plan["cards_left_out"]] == [1]
    assert b.vllm_candidates(snap, 60 * G, 256)


def test_the_parent_reads_the_trials_memory_on_the_childs_device_zero():
    """PR #436 review round 1: a child narrowed to the planned cards is read on the first of them."""
    assert b.trial_view("1,2", None, {"cards_used": [1, 2]}) == 1
    assert b.trial_view(3, 3, {"cards_used": [3]}) == 3
    assert b.trial_view(None, None, {"cards_used": [0, 1]}) == 0
