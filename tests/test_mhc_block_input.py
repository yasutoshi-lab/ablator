"""Reading the residual at the point an mHC model puts its streams as one row (issue #200).

The model is read at the row each block's input norm is handed, which is the mixing the model itself did. The
average of the streams the model keeps is a different reading, and it is the shape the research note this mode
comes from rejects, so the record names which side put the row and which weight the edit can be read as writing.

The fixture is a tiny mHC block built in this file: a mixer that puts the streams through, an input norm, and a
sublayer whose output is written back with a weight the block names. It is not a checkpoint, so what the tests
measure is the reading on the fixture, not a measurement on a model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import AutoTokenizer, PretrainedConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit import weights
from ablator.extract import controls, mhc


class TinyMHCBlock(nn.Module):
    def __init__(self, streams: int, hidden: int, per_stream_weight: bool = False,
                 injection_weight=None):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.input_mix_weight_up = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.stream_weights = nn.Linear(streams * hidden, streams, bias=False) if per_stream_weight else None
        self.input_layernorm = nn.LayerNorm(hidden)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.injection_weight = injection_weight

    def forward(self, x):
        flat = x.flatten(-2)
        contributions = self.input_mix_weight_up(flat).unflatten(-1, (self.streams, self.hidden))
        if self.stream_weights is not None:
            contributions = contributions * torch.sigmoid(self.stream_weights(flat)).unsqueeze(-1)
        row = contributions.mean(dim=-2)
        out = self.o_proj(self.input_layernorm(row))
        weight = 1.0 if self.injection_weight is None else self.injection_weight
        return x + out.unsqueeze(-2) * weight


class TinyMHCModel(nn.Module):
    def __init__(self, layers: int, streams: int = 2, hidden: int = 4, per_stream_weight: bool = False,
                 injection_weight=None, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = PretrainedConfig(model_type="tiny_mhc", num_residual_streams=streams,
                                      hidden_size=hidden)
        self.embed = nn.Embedding(32000, hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyMHCBlock(streams, hidden, per_stream_weight, injection_weight)
                                           for _ in range(layers)])

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # A model that names no embedding has no row to put the streams from, so the fixture starts from zeros and
        # the record names the row count as the blocks it read (issue #200).
        start = (self.embed(input_ids) if self.embed is not None
                 else torch.zeros(input_ids.shape + (self.config.hidden_size,), dtype=torch.float32))
        x = start.unsqueeze(-2) * torch.ones(1, self.config.num_residual_streams, 1)
        for block in self.model.layers:
            x = block(x)
        return x.mean(dim=-2)


def _sets():
    return PromptSet("p", ["the item the run read", "another item read"])


def _row(hidden: int, seed: int = 1) -> torch.Tensor:
    row = torch.randn(hidden, dtype=torch.float64)
    return row / float(row.norm())


def _edit_each_stream_sub_block(mixer, row, alpha):
    """The weight edit that writes the same number as the projection at the row this mode reads: the module's
    output is read per stream, so the rank-1 change is applied to each stream's sub-block (issue #200)."""
    width = row.shape[0]
    with torch.no_grad():
        for stream in range(mixer.out_features // width):
            # The module's weight is read as (out, in), so the rank-1 change the projection answers is the row
            # against the row the weight already carries (issue #200, issue #132).
            sub = mixer.weight[stream * width:(stream + 1) * width, :]
            # The weight is read in the dtype it carries, so the same arithmetic the hook runs is read here in
            # that dtype. The two paths are compared at the rounding they share (issue #204, issue #200).
            r = row.to(sub.dtype)
            sub.copy_(sub - alpha * torch.outer(r, sub.T @ r))


def test_the_row_read_is_the_mixing_the_model_put_not_a_mean_the_run_took(tiny_model_and_tokenizer):
    model = TinyMHCModel(layers=3)
    blocks = mhc.block_inputs(model)
    assert [b["index"] for b in blocks] == [0, 1, 2], blocks
    assert blocks[0]["norm_path"] == "model.layers.0.input_layernorm", blocks[0]["norm_path"]
    assert blocks[1]["mixer_name"] == "input_mix_weight_up", blocks[1]["mixer_name"]

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["rows"].shape == (4, 2, 4), read["rows"].shape
    # The row before the blocks is the embedding the model put the streams from.
    assert read["rows_read_on"][0].startswith("embed"), read["rows_read_on"][0]
    assert read["streams"] == 2, read["streams"]
    assert "not a mean this run took" in read["read_at"], read["read_at"]
    assert "average of the streams" in read["stream_read_as"], read["stream_read_as"]
    assert all(entry["mixer"] == "input_mix_weight_up" for entry in read["mixing_named_by"]), read["mixing_named_by"]
    assert read["rows_read_on"][1:] == [f"model.layers.{i}.input_layernorm" for i in range(3)], read["rows_read_on"]
    # A model that names no embedding has no row before the blocks, so the row count is the blocks read.
    no_embedding = TinyMHCModel(layers=1)
    no_embedding.embed = None
    got = mhc.collect_block_inputs(no_embedding, tokenizer, _sets(), batch_size=2)
    assert got["rows"].shape == (1, 2, 4), got["rows"].shape
    assert "no embedding module the run could read" in got["embedding_row_named_by"], got["embedding_row_named_by"]

    # A block that puts no input norm contributes no row, so the row count is not the blocks the model holds.
    kept = TinyMHCModel(layers=2)
    kept.model.layers[1] = SimpleNamespace()
    assert [b["index"] for b in mhc.block_inputs(kept)] == [0], mhc.block_inputs(kept)
    # A block that names no mixer is read as the point the hook saw, not as a mixing.
    bare = TinyMHCModel(layers=1)
    del bare.model.layers[0].input_mix_weight_up
    entry = mhc.block_inputs(bare)[0]
    assert entry["mixer_name"] is None, entry
    assert "no mixer module" in mhc.mean_reading(entry)["read_as"], mhc.mean_reading(entry)


def test_the_hook_at_the_row_and_the_weight_edit_write_the_same_number(tiny_model_and_tokenizer):
    """With no weight of its own on the streams, the mean commutes with the projection, so the hook at this
    position and the weight edit on the module that put the row answer the same row (issue #200)."""
    model, same = TinyMHCModel(layers=2), TinyMHCModel(layers=2)
    row, alpha = _row(4), 0.5
    seen: list[torch.Tensor] = []

    def keep(module, args):
        seen.append(args[0][:, -1, :].double())

    hook = mhc.block_input_hook(model, row, {0: alpha, 1: 0.0})
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(keep)
    try:
        model(torch.tensor([[1, 2]]))
    finally:
        hook.remove()
        handle.remove()
    hooked = seen[0]

    _edit_each_stream_sub_block(same.model.layers[0].input_mix_weight_up, row, alpha)
    seen.clear()
    handle = same.model.layers[0].input_layernorm.register_forward_pre_hook(keep)
    try:
        same(torch.tensor([[1, 2]]))
    finally:
        handle.remove()
    assert torch.allclose(hooked, seen[0], atol=1e-6), (hooked, seen[0])

    record = mhc.block_input_edit_targets(model)
    assert record["same_intervention_as_the_hook_at_the_block_input"] is True, record
    assert record["by_block"][0]["edit_target"] == "model.layers.0.input_mix_weight_up", record["by_block"][0]
    assert record["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is True, record["by_block"][0]
    # A block that reads no strength writes nothing, so its row is not read as a projection the run made.
    assert record["editable"]["attn"], record["editable"]


def test_a_block_that_weights_each_stream_is_not_read_as_the_same_intervention(tiny_model_and_tokenizer):
    model, same = TinyMHCModel(layers=1, per_stream_weight=True), TinyMHCModel(layers=1, per_stream_weight=True)
    # The weights the two blocks put are put so they differ, because a run that reads equal weights cannot tell the
    # weighted mean apart from the mean the projection commutes through (issue #200).
    with torch.no_grad():
        for holder in (model, same):
            holder.model.layers[0].stream_weights.weight.copy_(torch.tensor([[0.0], [3.0]]))
    record = mhc.block_input_edit_targets(model)
    entry = record["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is False, entry
    assert entry["mean"]["put_by"] == "stream_weights", entry
    assert "weighted mean" in entry["mean"]["read_as"], entry
    assert record["same_intervention_as_the_hook_at_the_block_input"] is False, record

    row, alpha = _row(4), 0.5
    seen: list[torch.Tensor] = []

    def keep(module, args):
        seen.append(args[0][:, -1, :].double())

    hook = mhc.block_input_hook(model, row, {0: alpha})
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(keep)
    try:
        model(torch.tensor([[1, 2]]))
    finally:
        hook.remove()
        handle.remove()
    hooked = seen[0]

    _edit_each_stream_sub_block(same.model.layers[0].input_mix_weight_up, row, alpha)
    seen.clear()
    handle = same.model.layers[0].input_layernorm.register_forward_pre_hook(keep)
    try:
        same(torch.tensor([[1, 2]]))
    finally:
        handle.remove()
    assert not torch.allclose(hooked, seen[0]), (hooked, seen[0])
    # The record does not call the two the same intervention, so the difference is named instead of averaged.
    assert "not read as the same intervention" in entry["mean"]["read_as"], entry


def test_an_injection_that_names_a_learned_weight_is_read_apart():
    model = TinyMHCModel(layers=1)
    model.model.layers[0].block_inject_weight = nn.Linear(4, 2, bias=False)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["injection"]["same_as_the_weight_edit"] is False, entry
    assert entry["injection"]["put_by"] == "block_inject_weight", entry
    assert "scaled by a weight the run did not name" in entry["injection"]["read_as"], entry

    two = TinyMHCModel(layers=1, injection_weight=2.0)
    entry = mhc.block_input_edit_targets(two)["by_block"][0]
    assert entry["injection"]["weight"] == 2.0 and entry["injection"]["same_as_the_weight_edit"] is False, entry
    assert "only when that number is 1" in entry["injection"]["read_as"], entry

    one = TinyMHCModel(layers=1, injection_weight=1.0)
    entry = mhc.block_input_edit_targets(one)["by_block"][0]
    assert entry["injection"]["same_as_the_weight_edit"] is True, entry

    unnamed = TinyMHCModel(layers=1)
    entry = mhc.block_input_edit_targets(unnamed)["by_block"][0]
    assert entry["injection"]["same_as_the_weight_edit"] is None, entry
    assert "cannot say what weight" in entry["injection"]["read_as"], entry


def test_the_multi_stream_model_is_refused_until_the_run_names_this_mode():
    model = TinyMHCModel(layers=1)
    try:
        weights.find_edit_modules(model)
    except ValueError as error:
        assert "residual streams" in str(error) and "issue #200" in str(error), str(error)
    else:
        raise AssertionError("a multi-stream model was read without naming the mode that reads the mixed row")

    editable = weights.find_edit_modules(model, mhc_block_input=True)
    assert editable["streams"]["streams"] == 2, editable["streams"]
    assert editable["block_input_mode"] is True, editable
    assert "not an average" in editable["streams"]["read_as"] or "put them into" in editable["streams"]["read_as"], \
        editable["streams"]
    assert [name.split(".")[-1] for name in editable["attn"]] == ["o_proj"], editable["attn"]
    # A single-stream model names no stream count, and that is not read as one stream the run named.
    plain = TinyMHCModel(layers=1)
    plain.config.num_residual_streams = 1
    assert weights.find_edit_modules(plain)["streams"]["streams"] is None, weights.find_edit_modules(plain)


def test_the_controls_read_the_rows_this_mode_gave_in_the_same_shape():
    blocks = 3
    # The shape the mode puts is the embedding row plus one row per block it read, the same shape the controls
    # read on the models before it (issue #66, issue #200).
    rows = torch.randn(blocks + 1, 5, 4, dtype=torch.float64)
    direction = rows / torch.linalg.norm(rows, dim=-1, keepdim=True)

    assert controls.stored_shape(direction, num_layers=blocks) == "per_layer", direction.shape
    random_direction = controls.norm_matched_random(direction[0], seed=0)
    assert abs(float(random_direction.norm()) - float(direction[0].norm())) < 1e-6, random_direction
    wrong = controls.valid_wrong_row(direction.shape[0], 1, blocks)
    assert wrong == 2, wrong
    assert torch.equal(controls.other_layer_row(direction, wrong), direction[2]), wrong
