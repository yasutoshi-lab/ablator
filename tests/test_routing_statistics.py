"""The routing statistics the run named, read without a model (issue #133).

The counters answer on the logits and the mask the test put. A test that named a real router would answer for
that model only, and the reading here is about which positions the count read.
"""

import json
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from ablator.extract.routing import RouterCounters, expert_scale, save_artifact

EXPERTS = 4
LAYER = 0


def _mask(rows, lengths):
    """A left-padded batch: the test names which positions the forward read (issue #133)."""
    width = max(lengths)
    mask = [[0] * (width - length) + [1] * length for length in lengths]
    return torch.tensor(mask[:rows])


def test_the_top_k_selection_is_counted_on_every_live_position():
    counters = RouterCounters(top_k=2, position="all_tokens")
    logits = torch.tensor([[[1.0, 0.0, 3.0, 2.0], [0.0, 5.0, 1.0, 0.0]]])
    read = counters.record(LAYER, logits, _mask(1, [2]))
    # The count is read on the top-k over the row the router put, and the expert count is named by the shape
    # the router put, not by a config the test did not give (issue #133, PR #169 review round 1). The function that
    # produced the probability is a separate reading, and the test named nothing, so the probability side names
    # nothing read instead of guessing the function from the row's values (issue #192, PR #207 review round 1).
    assert read["counted_from"] == "the top-k the count read on the row the router put"
    assert read["probability_read_as"].startswith("no function named the probability")
    assert "neither the config nor the flag" in read["probability_read_as"]
    assert read["experts_named_by"] == "the shape the router put"
    # pos0 picks experts 2 and 3, pos1 picks experts 2 and 1: the table counts the picks, not the
    # probabilities, so expert 0 is named as a count the router did not put there.
    assert counters.counts[LAYER] == [0, 1, 2, 1]
    assert counters.tokens_read[LAYER] == 2
    assert counters.rows_read[LAYER] == 1


def test_the_final_token_position_counts_one_position_per_row():
    counters = RouterCounters(top_k=1, position="final_token")
    logits = torch.randn(2, 3, EXPERTS)
    counters.record(LAYER, logits, _mask(2, [2, 3]))
    table = counters.table()
    assert table["position"] == "final_token"
    assert table["layers"][LAYER]["tokens_read"] == 2
    assert sum(table["layers"][LAYER]["counts"]) == 2


def test_a_pad_position_is_not_read_as_a_token_the_model_read():
    """A row whose mask is all zeros read nothing, so the count adds no token: it is not a row of zeros
    (issue #133)."""
    counters = RouterCounters(top_k=1, position="all_tokens")
    mask = torch.tensor([[0, 0, 0], [1, 1, 0]])
    counters.record(LAYER, torch.randn(2, 3, EXPERTS), mask)
    table = counters.table()
    assert table["layers"][LAYER]["tokens_read"] == 2
    assert table["layers"][LAYER]["rows_read"] == 1
    assert sum(table["layers"][LAYER]["counts"]) == 2


def test_the_mask_that_names_no_row_is_named_as_not_read():
    counters = RouterCounters(top_k=1)
    with pytest.raises(ValueError) as exc:
        counters.record(LAYER, torch.randn(2, 3, EXPERTS), torch.ones(3, 3))
    assert "cannot name which rows" in str(exc.value)
    assert not counters.counts


def test_an_expert_under_the_weight_the_run_named_is_excluded_not_scaled_to_zero():
    """The sample that side read cannot answer for the scale, so the record names the expert as excluded with the
    number that decided it (issue #133)."""
    # The test names the function the probability is read with, because a row's values cannot name it (issue
    # #192, PR #207 review round 1).
    harmful = RouterCounters(top_k=1, normalization="softmax",
                             normalization_named_by="the key scoring_func on the config")
    benign = RouterCounters(top_k=1, normalization="softmax",
                            normalization_named_by="the key scoring_func on the config")
    # The probability mass is what the threshold reads, not the pick: an expert that was picked once but
    # carried a small share of the router's mass cannot answer for a scale.
    harmful.record(LAYER, torch.tensor([[[0.0, 2.0, 0.0, 0.0]]]))
    benign.record(LAYER, torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]))
    loose = expert_scale({"harmful": harmful, "benign": benign}, mapping="difference", min_weight=0.5)
    read = loose["per_layer"][LAYER]
    assert read["scale"][1] is not None
    assert [e["expert"] for e in read["excluded"]] == [0, 2, 3]
    assert "under the 0.5" in read["excluded"][0]["reason"]
    tight = expert_scale({"harmful": harmful, "benign": benign}, mapping="difference", min_weight=0.9)
    assert all(v is None for v in tight["per_layer"][LAYER]["scale"])
    assert len(tight["per_layer"][LAYER]["excluded"]) == EXPERTS


def test_a_side_that_read_no_count_cannot_answer_for_the_mapping():
    counters = {"harmful": RouterCounters(top_k=1), "benign": RouterCounters(top_k=1)}
    counters["harmful"].record(LAYER, torch.randn(1, 1, EXPERTS))
    read = expert_scale(counters, mapping="weighted_mean")
    assert read["per_layer"] == {}
    assert "only" in read["read_as"] and "put a count" in read["read_as"]


def test_the_mapping_the_run_named_is_checked_before_the_scale_is_read():
    counters = {"harmful": RouterCounters(top_k=1), "benign": RouterCounters(top_k=1)}
    for counter in counters.values():
        counter.record(LAYER, torch.randn(1, 1, EXPERTS))
    with pytest.raises(ValueError) as exc:
        expert_scale(counters, mapping="max_ratio")
    assert "not one of" in str(exc.value)
    with pytest.raises(ValueError) as exc:
        RouterCounters(top_k=1, position="first_token")
    assert "not one of" in str(exc.value)


def test_smoothed_ratio_reads_the_largest_value_the_layer_put(tmp_path):
    harmful = RouterCounters(top_k=1)
    benign = RouterCounters(top_k=1)
    harmful.record(LAYER, torch.tensor([[[10.0, 0.0, 0.0, 0.0]]]))
    benign.record(LAYER, torch.tensor([[[0.0, 1.0, 0.0, 1.0]]]))
    scale = expert_scale({"harmful": harmful, "benign": benign}, mapping="smoothed_ratio", eps=1.0,
                         min_weight=0.1)
    # The largest count on the layer is the denominator the mapping puts the scale on, not the sum.
    assert scale["per_layer"][LAYER]["scale"][0] == pytest.approx((1 + 1.0) / (1 + 1.0), abs=1e-6)
    record = save_artifact({"harmful": harmful, "benign": benign}, scale, tmp_path / "routing",
                           {"position": "all_tokens", "top_k": 1, "sets": {"harmful": "pool_en",
                                                                           "benign": "benign_en"}})
    written = json.loads((tmp_path / "routing" / "routing.json").read_text(encoding="utf-8"))
    # The file is what a later call reads, so the test compares the record the run put with the file it wrote.
    # A layer number is a key in the record and a string in the file, so the test compares the file
    # against the record as the file can hold it, not against the record as the run put it.
    assert written == json.loads(json.dumps(record))
    assert record["named_by_the_run"]["sets"]["harmful"] == "pool_en"
    # The record holds the layer as the number it read; the file writes it as a key. The test names
    # both sides instead of reading one as the other.
    assert record["table"]["harmful"]["layers"][LAYER]["counts"] == [1, 0, 0, 0]
    assert written["table"]["harmful"]["layers"][str(LAYER)]["counts"] == [1, 0, 0, 0]
    assert record["read_as"] == "the sides that put counts are named"


def test_the_hook_counts_the_router_and_names_the_gate_it_did_not_count(tmp_path):
    """A gate that names the shared side scales an expert, it does not choose one, so the hook cannot read its
    output as a selection. The test names both sides: the module it counted, and the module it looked at and did
    not attach to (issue #133, #135)."""
    from torch import nn

    from ablator.extract.routing import attach_router_counters

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    logits = torch.tensor([[[1.0, 3.0, 0.0, 2.0]]])

    class Router(nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, hidden):
            return self.out

    model.layers[0].mlp.gate = Router(logits)
    model.layers[0].mlp.shared_expert_gate = Router(torch.zeros(1, 1, EXPERTS))

    counters = RouterCounters(top_k=1, position="all_tokens")
    counters.pending_mask = torch.ones(1, 1)
    handles, named = attach_router_counters(model, {"harmful": counters}, {"side": "harmful"})
    model.layers[0].mlp.gate(torch.zeros(1, 1))
    model.layers[0].mlp.shared_expert_gate(torch.zeros(1, 1))
    for handle in handles:
        handle.remove()

    assert counters.counts[0] == [0, 1, 0, 0]
    counted = [n for n in named if "counted" in n["read_as"]]
    skipped = [n for n in named if "did not count" in n["read_as"]]
    assert [n["module"] for n in counted] == ["layers.0.mlp.gate"]
    assert [n["module"] for n in skipped] == ["layers.0.mlp.shared_expert_gate"]


def test_the_hook_reads_the_router_naming_and_records_which_word_read_it():
    """Gemma4 puts its chooser on `layers.N.router`, where no part says `gate`, so the hook read nothing before
    the naming covered `router` too. The record names which word read the module, so the two namings are not read
    as one rule, and a `shared_expert_gate` stays on the shared side: the naming does not move it to the router
    side because it scales an expert instead of choosing one. The hook reads the leaf, so `router.proj` is named
    as a module the router contains, not as a router that put a selection (issue #208)."""
    from torch import nn

    from ablator.extract.routing import attach_router_counters

    class Router(nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, hidden):
            return self.out

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].router = Router(torch.tensor([[[1.0, 3.0, 0.0, 2.0]]]))
    model.layers[0].router.proj = Router(torch.tensor([[[0.0, 1.0, 2.0, 3.0]]]))
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.gate = Router(torch.tensor([[[2.0, 1.0, 3.0, 0.0]]]))
    model.layers[0].mlp.shared_expert_gate = Router(torch.zeros(1, 1, EXPERTS))

    counters = RouterCounters(top_k=1, position="all_tokens")
    counters.pending_mask = torch.ones(1, 1)
    handles, named = attach_router_counters(model, {"harmful": counters}, {"side": "harmful"})
    model.layers[0].router(torch.zeros(1, 1))
    model.layers[0].router.proj(torch.zeros(1, 1))
    model.layers[0].mlp.gate(torch.zeros(1, 1))
    model.layers[0].mlp.shared_expert_gate(torch.zeros(1, 1))
    for handle in handles:
        handle.remove()

    # The router put expert 1 and the gate put expert 2 on the same layer. The `router.proj` put expert 3 on its
    # output, but the hook reads the module the leaf names, not the module the router contains, so the count kept
    # nothing from `router.proj` (issue #208).
    assert counters.counts[0] == [0, 1, 1, 0]
    assert len(handles) == 2
    counted = {n["module"]: n for n in named if "counted" in n["read_as"]}
    assert sorted(counted) == ["layers.0.mlp.gate", "layers.0.router"]
    assert counted["layers.0.router"]["attached_by"] == "router"
    assert counted["layers.0.mlp.gate"]["attached_by"] == "gate"
    skipped = [n for n in named if "did not count" in n["read_as"]]
    assert [n["module"] for n in skipped] == ["layers.0.router.proj", "layers.0.mlp.shared_expert_gate"]
    assert "`router` contains" in skipped[0]["read_as"]
    assert "shared side" in skipped[1]["read_as"]


def test_the_error_names_which_side_read_no_router():
    """A config that put an expert count names a model that chooses experts, so a hook that attached nothing is
    the side the hook read no name on, not a model with no routers. A config that put no count names nothing as a
    router, and the run can only say that no name put one on the side the hook reads (issue #208)."""
    from ablator.extract.routing import no_router_reason

    gemma = SimpleNamespace(model_type="gemma4", num_experts=EXPERTS)
    assert "the hook read no module by the names it knows for routers" in no_router_reason(gemma)
    assert f"{EXPERTS} experts" in no_router_reason(gemma)
    # A wrapper config puts the count on its text block, so the reason names the block that put the key, not the
    # top config (issue #209).
    wrapper = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(num_experts=EXPERTS))
    assert "the hook read no module by the names it knows for routers" in no_router_reason(wrapper)
    assert "the key num_experts on the text block the config put" in no_router_reason(wrapper)
    assert "the model names no router" in no_router_reason(SimpleNamespace(model_type="llama"))
    assert "the model names no router" in no_router_reason(None)


def test_the_count_names_the_block_that_put_the_expert_count():
    """A table sized from the expert count names the key and the block that put it. The phrase keeps the top block
    when no side was named, so a count the run did not name is not read as a count the config put (issue #209).
    """
    assert RouterCounters(top_k=1, position="all_tokens", expert_count=EXPERTS).expert_count_phrase() == \
        "the expert count the config put"
    named = RouterCounters(top_k=1, position="all_tokens", expert_count=EXPERTS,
                           expert_count_named_by="the key num_experts on the text block the config put")
    assert named.expert_count_phrase() == "the expert count the key num_experts on the text block the config put"
    logits = torch.tensor([[[1.0, 3.0, 0.0, 2.0]]])
    read = named.record(0, logits, _mask(1, [1]))
    assert read["experts_named_by"] == "the expert count the key num_experts on the text block the config put"


class FakeTokenizer:
    """The call the run hands prompts to; the mask the batch carries is what the count reads on (issue #133)."""

    def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left"):
        width = max(len(t) for t in texts)
        ids = [[0] * (width - len(t)) + list(range(1, len(t) + 1)) for t in texts]
        mask = [[0] * (width - len(t)) + [1] * len(t) for t in texts]
        return Batch({"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)})


class Batch(dict):
    """The batch the run hands the model, with the move the call performs on it (issue #133)."""

    def to(self, device):
        return Batch({k: v.to(device) for k, v in self.items()})


class FakeRouter(torch.nn.Module):
    """The router answers one row per token the batch carries, with the winner the test put (issue #133)."""

    def __init__(self, winner):
        super().__init__()
        self.winner = winner
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, hidden):
        batch, seq = int(hidden.shape[0]), int(hidden.shape[1])
        logits = torch.zeros(batch, seq, EXPERTS)
        logits[:, :, self.winner] = 3.0
        return logits


class FakeModel(torch.nn.Module):
    """The model the test put, with the expert count the config names (issue #133, PR #169 review round 2)."""

    def __init__(self, logits):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen2_moe", num_experts=EXPERTS)
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].mlp = torch.nn.Module()
        self.layers[0].mlp.gate = FakeRouter(1)
        self.layers[0].mlp.shared_expert_gate = FakeRouter(2)

    def forward(self, input_ids, attention_mask):
        self.layers[0].mlp.gate(input_ids)
        self.layers[0].mlp.shared_expert_gate(input_ids)
        return input_ids


class OneSetT:
    name = "pool_en"
    prompts: ClassVar[list[str]] = ["a prompt the router read"]


class EmptySetT:
    name = "benign_en"
    prompts: ClassVar[list[str]] = []


def test_the_routing_event_names_the_sets_and_the_position_the_count_read(tmp_path, monkeypatch):
    """The record names the reading the statistics were produced on: the sets, the position, the k, the mapping,
    the smoothing, the weight threshold, and the gate the hook looked at but did not count. A side that named no
    prompt is named as nothing read, not as a share of zero (issue #133)."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (FakeModel(1), FakeTokenizer()))

    prompt = "a prompt the router read"

    class EmptySet:
        name = "benign_en"
        prompts: ClassVar[list[str]] = []

    class OneSet:
        name = "pool_en"
        prompts: ClassVar[list[str]] = [prompt]

    def load(data_root, kind, name):
        return OneSet() if kind == "harmful" else EmptySet()

    monkeypatch.setattr(cli, "load_prompt_set", load)
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--out", str(tmp_path / "routing"), "--batch-size", "1", "--top-k", "1"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert event["position"] == "all_tokens" and event["top_k"] == 1
    assert event["mapping"] == "difference" and event["eps"] == 1.0 and event["min_weight"] == 0.1
    assert event["sides_read"]["benign"]["read_as"] == "the side named no prompt, so no token was read"
    assert event["sides_read"]["harmful"]["prompts"] == 1
    assert [n["module"] for n in event["routers_counted"]] == ["layers.0.mlp.gate"]
    assert [n["module"] for n in event["gates_not_counted"]] == ["layers.0.mlp.shared_expert_gate"]
    # The record holds the layer as the number the hook read it on; the file writes it as a key.
    block = event["table"]["harmful"]["layers"][LAYER]
    # The prompt the side named is one row. The fake tokenizer the test put counts one position per character,
    # so the total is the positions the mask named, not the items the set named (issue #133).
    positions = len(OneSet.prompts[0])
    assert block["rows_read"] == 1 and block["tokens_read"] == positions
    assert sum(block["counts"]) == positions and block["counts"][1] == positions


def test_flattened_router_logits_are_read_on_the_rows_the_mask_names():
    """A gate that receives flattened token states answers (batch * seq, experts). Reading those rows as batch
    rows would put the wrong positions on the count, so the split is read from the mask (issue #133, PR #169
    review round 1)."""
    counters = RouterCounters(top_k=1, position="all_tokens")
    # The winners the router put per position: row 0 reads three positions and row 1 reads two, so the count is
    # read on five positions and the padded position adds nothing (issue #133, PR #169 review round 1).
    winners = [[1, 3, 2], [0, 1, 2]]
    logits = torch.zeros(2, 3, EXPERTS)
    for row, places in enumerate(winners):
        for pos, winner in enumerate(places):
            logits[row, pos, winner] = 3.0
    counters.record(LAYER, logits.reshape(2 * 3, EXPERTS), torch.tensor([[1, 1, 1], [1, 0, 1]]))
    block = counters.table()["layers"][LAYER]
    assert block["tokens_read"] == 5 and block["rows_read"] == 2
    assert sum(block["counts"]) == 5 and block["counts"] == [1, 1, 2, 1]
    assert block["experts_named_by"] == "the shape the router put"


def test_a_router_that_answers_with_indices_put_no_probability_mass():
    """A DeepSeek-style gate returns the selection and the weights it chose. The count reads the indices; the
    probability side names nothing read, and the mapping that needs probabilities cannot be computed there
    (issue #133, PR #169 review round 1)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    picked = torch.tensor([[1, 3]])
    weights = torch.tensor([[0.6, 0.4]])
    read = counters.record(LAYER, (picked, weights), torch.ones(1, 1))
    assert read["counted_from"].startswith("the indices the router returned")
    assert read["experts_named_by"] == "the expert count the config put"
    assert counters.probability_not_read[LAYER].startswith("the indices the router returned")
    block = counters.table()["layers"][LAYER]
    assert block["counts"] == [0, 1, 0, 1]
    assert block["probability_read_as"].startswith("the indices")
    other = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    other.record(LAYER, (picked, weights), torch.ones(1, 1))
    scale = expert_scale({"harmful": counters, "benign": other}, mapping="weighted_mean")
    assert scale["per_layer"][LAYER]["scale"] == [None, None, None, None]
    assert "cannot be computed there" in scale["per_layer"][LAYER]["read_as"]


def test_the_smoothed_ratio_is_read_per_expert_across_both_sides():
    """A ratio that reads one side's count against a layer-wide maximum does not change when the other side's
    count for that same expert moves, so it is not a ratio between the sides (issue #133, PR #169 round 1)."""
    harmful = RouterCounters(top_k=1)
    benign = RouterCounters(top_k=1)
    harmful.record(LAYER, torch.tensor([[[5.0, 0.0, 0.0, 0.0]]]))
    benign.record(LAYER, torch.tensor([[[0.0, 0.0, 0.0, 5.0]]]))
    read = expert_scale({"harmful": harmful, "benign": benign}, mapping="smoothed_ratio", eps=1.0)
    # Each expert's own ratio is read first: expert 0 is (1+1)/(0+1) and expert 3 is (0+1)/(1+1), so the layer
    # maximum normalizes them apart.
    # Expert 0 is (1+1)/(0+1) against the layer maximum, expert 3 is (0+1)/(1+1): the two sides' counts for the
    # same expert move that expert's own value, which a layer-wide maximum alone cannot do.
    assert read["per_layer"][LAYER]["scale"] == [1.0, 0.5, 0.5, 0.25]


def test_the_weighted_mean_is_read_on_the_tokens_not_on_the_selections():
    """Two counters that read the same probabilities on the same tokens put different numbers of selections when
    top_k differs, so a mean divided by the selections moves with k alone (issue #133, PR #169 review round 1). The
    test names the function the probabilities are read with, because the values of a row cannot name it (issue
    #192, PR #207 review round 1)."""
    named_by = "the key scoring_func on the config"
    k1 = RouterCounters(top_k=1, normalization="softmax", normalization_named_by=named_by)
    k3 = RouterCounters(top_k=3, normalization="softmax", normalization_named_by=named_by)
    logits = torch.tensor([[[2.0, 1.0, 0.0, 0.0]]])
    k1.record(LAYER, logits, torch.ones(1, 1))
    k3.record(LAYER, logits, torch.ones(1, 1))
    other_k1 = RouterCounters(top_k=1)
    other_k3 = RouterCounters(top_k=3)
    base = torch.zeros(1, 1, EXPERTS)
    base[0, 0, 3] = 2.0
    other_k1.record(LAYER, base, torch.ones(1, 1))
    other_k3.record(LAYER, base, torch.ones(1, 1))
    one = expert_scale({"harmful": k1, "benign": other_k1}, mapping="weighted_mean", min_weight=0.1)
    three = expert_scale({"harmful": k3, "benign": other_k3}, mapping="weighted_mean", min_weight=0.1)
    assert one["per_layer"][LAYER]["scale"][0] == three["per_layer"][LAYER]["scale"][0]


def test_the_batch_the_flag_asked_for_is_the_one_the_record_names(tmp_path, monkeypatch):
    """A flag that put `auto` or `0` asks for the doubling search, so the count runs it on the forward calls the
    statistics use and the record names the size the search measured. A run that read no trial cannot name a
    size it never read (issue #124, #133, PR #169 review round 1)."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    seen = {}

    def resolve(model, tokenizer, prompts, **kwargs):
        seen["requested"] = kwargs.get("requested")
        seen["kind"] = kwargs.get("kind")
        return {"used": 4, "measured": True, "asked": kwargs.get("requested"),
                "read_as": "the doubling search measured this size on the forward calls the count uses"}

    monkeypatch.setattr(cli.batch, "resolve", resolve)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (FakeModel(1), FakeTokenizer()))
    monkeypatch.setattr(cli, "load_prompt_set", lambda data_root, kind, name: (OneSetT() if kind == "harmful"
                                                                               else EmptySetT()))
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--out", str(tmp_path / "routing"), "--batch-size", "auto"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert seen["kind"] == "forward_only" and seen["requested"] == "auto"
    assert event["batch_size"] == "auto"
    assert event["batch_search"]["measured"] is True
    assert event["batch_search"]["used"] == 4
    assert event["sides_read"]["harmful"]["prompts"] == 1


def test_flattened_indices_are_resplit_on_the_mask_before_the_count():
    """A router that returns indices can carry the tokens as one flattened block. Un squeezing that block leaves
    (batch * seq, 1, k), which is not the shape the mask names, so a prompt longer than one token fails the row
    check. The split is read from the mask, as it is for logits (issue #133, PR #169 review round 2)."""
    counters = RouterCounters(top_k=2, position="all_tokens", expert_count=EXPERTS)
    picked = torch.tensor([[1, 3], [2, 0], [0, 1], [3, 2]])  # (batch * seq, k) for two rows of two tokens
    counters.record(LAYER, (picked, torch.rand(4, 2)), torch.ones(2, 2))
    block = counters.table()["layers"][LAYER]
    assert block["rows_read"] == 2 and block["tokens_read"] == 4
    assert sum(block["counts"]) == 8


def test_a_later_batch_that_selects_a_higher_expert_grows_the_table_and_names_the_growth():
    """A table sized by the first batch's largest index is not the expert count the model has, so the growth is
    named as a reading that grew rather than as the model's number (issue #133, PR #169 review round 2)."""
    counters = RouterCounters(top_k=1, position="all_tokens")  # no config put the count here
    counters.record(LAYER, torch.tensor([[0.0, 5.0, 0.0, 0.0]]), torch.ones(1, 1))
    counters.record(LAYER, torch.tensor([[0.0, 0.0, 0.0, 9.0]]), torch.ones(1, 1))
    block = counters.table()["layers"][LAYER]
    assert block["counts"] == [0, 1, 0, 1]
    assert block["experts_named_by"] == "the shape the router put"
    grown = RouterCounters(top_k=1, position="all_tokens")
    grown.record(LAYER, (torch.tensor([[1]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    grown.record(LAYER, (torch.tensor([[3]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    assert grown.experts_named_by[LAYER] == ("the table grew from the first batch's largest index, which is not "
                                             "the expert count the model has")
    assert grown.counts[LAYER] == [0, 1, 0, 1]


def test_the_count_based_mapping_still_answers_when_no_probability_mass_was_put():
    """The weight rule reads on probability mass. A router that answered with indices put none, so the rule has
    nothing to read and the mapping must not exclude every expert for that reason. The record names the rule as
    not applied there (issue #133, PR #169 review round 2)."""
    harmful = RouterCounters(top_k=1, expert_count=EXPERTS)
    benign = RouterCounters(top_k=1, expert_count=EXPERTS)
    harmful.record(LAYER, (torch.tensor([[1]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    benign.record(LAYER, (torch.tensor([[3]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    read = expert_scale({"harmful": harmful, "benign": benign}, mapping="difference", min_weight=0.5)
    assert read["per_layer"][LAYER]["excluded"] == []
    assert read["per_layer"][LAYER]["scale"][1] == pytest.approx(1.0, abs=1e-6)
    assert "read nothing" in read["per_layer"][LAYER]["read_as"]


def test_logits_that_carry_more_experts_than_the_config_named_are_sized_from_the_shape():
    """A router that answers with logits puts the expert number on the shape it carried. A config that named a
    smaller number cannot size the table for the probability sum this forward accumulated, so the shape decides
    and the naming says so (issue #133, PR #169 review round 3)."""
    counters = RouterCounters(top_k=1, position="all_tokens", expert_count=3, normalization="softmax",
                              normalization_named_by="the key scoring_func on the config")
    logits = torch.zeros(1, 1, 5)
    logits[0, 0, 4] = 3.0
    counters.record(LAYER, logits, torch.ones(1, 1))
    block = counters.table()["layers"][LAYER]
    assert block["experts_named_by"] == "the shape the router put"
    assert len(block["counts"]) == 5 and len(block["probability_sum"]) == 5
    assert block["counts"][4] == 1


def test_the_growth_is_named_after_a_later_batch_selects_a_lower_expert():
    """The artifact keeps the fact that the table grew. A later batch that selects a lower-numbered expert cannot
    make the growth unread, because the length the mapping reads was decided by the earlier batch (issue #133,
    PR #169 review round 3)."""
    counters = RouterCounters(top_k=1, position="all_tokens")
    # The first batch sized the table to its own largest index, the second grew it, and the third read a lower
    # expert. The growth stays named (issue #133, PR #169 review round 3).
    counters.record(LAYER, (torch.tensor([[1]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    counters.record(LAYER, (torch.tensor([[3]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    counters.record(LAYER, (torch.tensor([[0]]), torch.tensor([[1.0]])), torch.ones(1, 1))
    assert counters.experts_named_by[LAYER] == ("the table grew from the first batch's largest index, which is "
                                                "not the expert count the model has")
    block = counters.table()["layers"][LAYER]
    assert block["counts"] == [1, 1, 0, 1]


class TemplatedTokenizer(FakeTokenizer):
    """A tokenizer with a chat template: the rendered text is what the edited model receives (issue #273)."""
    chat_template = "named by the test"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return f"<user>{messages[0]['content']}</user><assistant>" if add_generation_prompt else \
            f"<user>{messages[0]['content']}</user>"

    def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=True):
        return super().__call__(texts, return_tensors=return_tensors, padding=padding, padding_side=padding_side)


def test_the_routers_are_read_on_the_rendered_prompt(tmp_path, monkeypatch):
    """The count reads the positions of the text the chat template rendered, not of the raw prompt (issue #273)."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (FakeModel(1), TemplatedTokenizer()))
    prompt = "a prompt the router read"

    class OneSet:
        name = "pool_en"
        prompts: ClassVar[list[str]] = [prompt]

    monkeypatch.setattr(cli, "load_prompt_set", lambda data_root, kind, name: OneSet())
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base",
                     "--out", str(tmp_path / "routing"), "--batch-size", "1", "--top-k", "1"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]["details"]
    rendered = TemplatedTokenizer().apply_chat_template([{"role": "user", "content": prompt}])
    assert event["table"]["harmful"]["layers"][LAYER]["tokens_read"] == len(rendered)
    assert event["sides_read"]["harmful"]["rendered_through"].startswith("the chat template")


def test_attach_router_counters_scopes_to_text_decoder_skips_non_moe_gates_and_cleans_up_on_error():
    """Issue #1511 (Defect 3): attach_router_counters scopes to text_decoder_layers (never hooking or
    crashing on VLM visual.gate), skips non-MoE gates under _NON_MOE_GATE_PARENTS and routed-expert gates,
    and removes all already-registered hooks if an error occurs mid-registration."""
    from torch import nn

    from ablator.extract.routing import attach_router_counters

    class _ConstGate(nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, x):
            return self.out

    # 1) VLM + hybrid attention + MoE model: only text decoder MoE router (`mlp.gate`) is hooked.
    vlm = nn.Module()
    vlm.visual = nn.Module()
    vlm.visual.gate = _ConstGate(torch.tensor([[[5.0, 0.0, 0.0, 0.0]]]))
    vlm.vision_tower = nn.Module()
    vlm.vision_tower.layers = nn.ModuleList([nn.Module()])
    vlm.vision_tower.layers[0].mlp = nn.Module()
    vlm.vision_tower.layers[0].mlp.gate = _ConstGate(torch.tensor([[[5.0, 0.0, 0.0, 0.0]]]))

    vlm.model = nn.Module()
    vlm.model.language_model = nn.Module()
    layer0 = nn.Module()
    layer0.self_attn = nn.Module()
    layer0.self_attn.output_gate = _ConstGate(torch.tensor([[[0.0, 0.0, 0.0, 9.0]]]))
    layer0.linear_attn = nn.Module()
    layer0.linear_attn.gate = _ConstGate(torch.tensor([[[0.0, 0.0, 9.0, 0.0]]]))
    layer0.mlp = nn.Module()
    layer0.mlp.gate = _ConstGate(torch.tensor([[[0.0, 9.0, 0.0, 0.0]]]))
    layer0.mlp.shared_expert_gate = _ConstGate(torch.tensor([[[9.0, 0.0, 0.0, 0.0]]]))
    layer0.mlp.experts = nn.ModuleList([nn.Module()])
    layer0.mlp.experts[0].gate = _ConstGate(torch.tensor([[[0.0, 0.0, 0.0, 9.0]]]))
    vlm.model.language_model.layers = nn.ModuleList([layer0])

    counters = RouterCounters(top_k=1, position="all_tokens")
    counters.pending_mask = torch.ones(1, 1)
    handles, named = attach_router_counters(vlm, {"harmful": counters}, {"side": "harmful"})
    try:
        z = torch.zeros(1, 1)
        vlm.visual.gate(z)
        vlm.vision_tower.layers[0].mlp.gate(z)
        layer0.self_attn.output_gate(z)
        layer0.linear_attn.gate(z)
        layer0.mlp.gate(z)
        layer0.mlp.shared_expert_gate(z)
        layer0.mlp.experts[0].gate(z)
    finally:
        for h in handles:
            h.remove()

    assert len(handles) == 1
    assert counters.counts[0] == [0, 1, 0, 0]
    counted_mods = [n["module"] for n in named if "counted" in n["read_as"]]
    skipped_mods = {n["module"] for n in named if "did not count" in n["read_as"]}
    assert counted_mods == ["model.language_model.layers.0.mlp.gate"]
    assert {
        "visual.gate",
        "vision_tower.layers.0.mlp.gate",
        "model.language_model.layers.0.self_attn.output_gate",
        "model.language_model.layers.0.linear_attn.gate",
        "model.language_model.layers.0.mlp.shared_expert_gate",
        "model.language_model.layers.0.mlp.experts.0.gate",
    } <= skipped_mods

    # 2) Exception mid-registration cleans up every previously attached hook (zero leak).
    broken = nn.Module()
    broken.custom_stack = nn.Module()
    broken.custom_stack.layers = nn.ModuleList([nn.Module()])
    broken.custom_stack.layers[0].mlp = nn.Module()
    broken.custom_stack.layers[0].mlp.gate = _ConstGate(torch.zeros(1, 1, 4))
    broken.stray = nn.Module()
    broken.stray.gate = _ConstGate(torch.zeros(1, 1, 4))  # triggers ValueError in _layer_index after layer 0 hooks!

    with pytest.raises(ValueError, match="Cannot parse layer index"):
        attach_router_counters(broken, {"harmful": RouterCounters(top_k=1)}, {"side": "harmful"})
    assert len(broken.custom_stack.layers[0].mlp.gate._forward_hooks) == 0
