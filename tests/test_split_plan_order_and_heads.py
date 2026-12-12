"""The tensor split reads the cards with the most room, whatever order the host numbers them in, and only sizes the
model's head counts allow (issue #693). The cards and the head counts are named by the test."""

from ablator import backend as b

G = b.GIB
HEADS_32_8 = {"num_attention_heads": 32, "num_key_value_heads": 8, "read_from": "named by the test"}
HEADS_48_8 = {"num_attention_heads": 48, "num_key_value_heads": 8, "read_from": "named by the test"}
HEADS_24_6 = {"num_attention_heads": 24, "num_key_value_heads": 6, "read_from": "named by the test"}


def _snap(*sizes):
    return {"gpus": [{"index": i, "total_bytes": s * G, "free_bytes": s * G, "headroom_bytes": 0}
                     for i, s in enumerate(sizes)],
            "ram_available_bytes": 64 * G}


def _shape(plan):
    return plan["tensor_parallel_size"], plan["pipeline_parallel_size"], plan["offload_per_card_gb"]


def test_the_split_does_not_change_with_the_order_of_the_cards():
    small_first = b.split_plan(_snap(8, 24, 24), 30 * G, heads=HEADS_32_8)
    small_last = b.split_plan(_snap(24, 24, 8), 30 * G, heads=HEADS_32_8)
    assert _shape(small_first) == _shape(small_last) == (2, 1, 0.0)
    assert small_first["cards_used"] == [1, 2] and small_last["cards_used"] == [0, 1]


def test_a_size_the_heads_do_not_divide_is_not_chosen():
    # 32 heads are not split three ways, so three equal cards take two.
    plan = b.split_plan(_snap(24, 24, 24), 30 * G, heads=HEADS_32_8)
    assert plan["tensor_parallel_size"] == 2
    # 48 heads and 8 KV heads: three divides the heads but neither divides nor is a multiple of the KV heads.
    assert b.split_plan(_snap(24, 24, 24), 30 * G, heads=HEADS_48_8)["tensor_parallel_size"] == 2
    # 24 heads and 6 KV heads split three ways.
    assert b.split_plan(_snap(24, 24, 24), 30 * G, heads=HEADS_24_6)["tensor_parallel_size"] == 3


def test_no_head_count_plans_no_tensor_split_and_says_why():
    plan = b.split_plan(_snap(24, 24), 30 * G)
    assert plan["tensor_parallel_size"] == 1 and "no head count" in plan["tensor_parallel_named_by"]


def test_the_head_counts_are_read_from_the_config(tmp_path):
    import json

    (tmp_path / "config.json").write_text(json.dumps({"num_attention_heads": 40, "num_key_value_heads": 8}))
    heads = b.head_counts(str(tmp_path))
    assert heads["num_attention_heads"] == 40 and heads["num_key_value_heads"] == 8
    (tmp_path / "config.json").write_text(json.dumps({"num_attention_heads": 12}))
    assert b.head_counts(str(tmp_path))["num_key_value_heads"] == 12


def test_the_head_counts_are_read_under_each_family_s_key(tmp_path):
    """PR #762 review round 1."""
    import json

    def read(config):
        (tmp_path / "config.json").write_text(json.dumps(config))
        heads = b.head_counts(str(tmp_path))
        return heads["num_attention_heads"], heads["num_key_value_heads"]

    assert read({"model_type": "gpt2", "n_head": 12}) == (12, 12)
    assert read({"model_type": "falcon", "num_attention_heads": 48, "num_kv_heads": 8,
                 "new_decoder_architecture": True}) == (48, 8)
    assert read({"model_type": "falcon", "num_attention_heads": 71, "multi_query": True}) == (71, 1)
    assert read({"model_type": "mpt", "n_heads": 32}) == (32, 32)
    # The original Falcon decoder is multi-query whatever KV count it also names (PR #762 review round 8).
    assert read({"model_type": "falcon", "num_attention_heads": 48, "num_kv_heads": 8, "multi_query": True,
                 "new_decoder_architecture": False}) == (48, 1)
    assert read({"model_type": "mpt", "n_heads": 24, "attn_config": {"kv_n_heads": 8}}) == (24, 8)
    assert read({"model_type": "chatglm", "num_attention_heads": 32, "multi_query_attention": True,
                 "multi_query_group_num": 2}) == (32, 2)
    assert read({"model_type": "chatglm", "num_attention_heads": 12, "multi_query_attention": False,
                 "multi_query_group_num": 2}) == (12, 12)


def test_the_cards_are_read_at_the_fraction_the_engine_shares_over_them():
    """PR #762 review round 4: a half-held 80 GiB card sets the fraction every card is given, so two free 24 GiB
    cards hold the split and the large card is not taken."""
    snap = {"gpus": [{"index": 0, "total_bytes": 80 * G, "free_bytes": 30 * G, "headroom_bytes": 0},
                     {"index": 1, "total_bytes": 24 * G, "free_bytes": 24 * G, "headroom_bytes": 0},
                     {"index": 2, "total_bytes": 24 * G, "free_bytes": 24 * G, "headroom_bytes": 0}],
            "ram_available_bytes": 64 * G}
    plan = b.split_plan(snap, 30 * G, heads=HEADS_32_8)
    assert plan["tensor_parallel_size"] == 2 and plan["cards_used"] == [1, 2]


def test_a_host_with_many_cards_is_planned_without_reading_every_subset():
    """PR #762 review round 5: 32 cards, one of them small, and a model the 31 large ones cannot split 32 ways."""
    sizes = [8] + [24] * 31
    plan = b.split_plan(_snap(*sizes), 288 * G, heads={"num_attention_heads": 32, "num_key_value_heads": 8,
                                                          "read_from": "named by the test"})
    assert plan["tensor_parallel_size"] == 16 and 0 not in plan["cards_used"]


def test_a_card_is_read_at_what_its_own_fraction_lets_the_engine_use():
    """PR #762 review round 6: two free 8 GiB cards give a fraction under their free memory, so a 14.4 GiB model is
    not split over them without offload."""
    snap = {"gpus": [{"index": i, "total_bytes": 8 * G, "free_bytes": 8 * G, "headroom_bytes": int(0.4 * G)}
                     for i in range(2)],
            "ram_available_bytes": 64 * G}
    plan = b.split_plan(snap, int(14.4 * G), heads=HEADS_32_8)
    assert plan["tensor_parallel_size"] == 1
    # The pipeline split it falls back to offloads what the cards cannot hold at that fraction (PR #762 review
    # round 7).
    fraction = b.card_fraction(snap["gpus"][0])
    room = fraction * 8 * G - 0.4 * G
    assert plan["pipeline_parallel_size"] == 2 and plan["offload_per_card_bytes"] >= 7.2 * G - room - 0.01 * G
