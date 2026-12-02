"""The routing statistics the run named, read without a model (issue #133).

The counters answer on the logits and the mask the test put. A test that named a real router would answer for
that model only, and the reading here is about which positions the count read.
"""

import json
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
    assert read["counted_from"].startswith("the top-k selection")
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
    harmful = RouterCounters(top_k=1)
    benign = RouterCounters(top_k=1)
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
    from ablator.extract.routing import attach_router_counters
    from torch import nn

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
    def __init__(self, logits):
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].mlp = torch.nn.Module()
        self.layers[0].mlp.gate = FakeRouter(1)
        self.layers[0].mlp.shared_expert_gate = FakeRouter(2)

    def forward(self, input_ids, attention_mask):
        self.layers[0].mlp.gate(input_ids)
        self.layers[0].mlp.shared_expert_gate(input_ids)
        return input_ids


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
