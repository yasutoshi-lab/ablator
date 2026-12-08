"""Reading the residual at the point an mHC model puts its streams as one row (issue #200).

The model is read at the row each block's input norm is handed, which is the mixing the model itself did. The
average of the streams the model keeps is a different reading, and it is the shape the research note this mode
comes from rejects, so the record names which side put the row and which weight the projection can be read as
writing.

The fixture is a tiny mHC block built in this file. It is not a checkpoint, so what the tests measure is the
reading on the fixture, not a measurement on a model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, PretrainedConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit import weights
from ablator.extract import controls, mhc


class TinyMHCBlock(nn.Module):
    """A block that puts the streams into one row, then hands that row to its input norm (issue #200).

    `weight_path` is the shape the families put: the weights the block applies to the streams come from a path the
    run reads, not from the module whose outputs the row is made of. `stream_norm` is the norm a block puts on each
    stream before the mean. A block that puts neither takes the mean of its mixer's outputs, and the projection
    commutes with that mean.
    """

    def __init__(self, streams: int, hidden: int, weight_path: bool = False, stream_norm: bool = False):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        # The path puts the weight for each stream, so its output is the stream count, not the row width.
        self.input_mix_weight_down = (nn.Linear(streams * hidden, streams, bias=False)
                                  if weight_path else None)
        self.stream_norm = nn.LayerNorm(hidden) if stream_norm else None
        self.input_layernorm = nn.LayerNorm(hidden)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        flat = x.flatten(-2)
        contributions = self.mixer(flat).unflatten(-1, (self.streams, self.hidden))
        if self.stream_norm is not None:
            contributions = self.stream_norm(flat.unflatten(-1, (self.streams, self.hidden)))
        if self.input_mix_weight_down is not None:
            weights = torch.sigmoid(self.input_mix_weight_down(flat)).unsqueeze(-1)
            contributions = contributions * weights
        row = contributions.mean(dim=-2)
        out = self.o_proj(self.input_layernorm(row))
        return x + out.unsqueeze(-2)


class NoNormBlock(nn.Module):
    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)

    def forward(self, x):
        return x + self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))


class TinyMHCModel(nn.Module):
    def __init__(self, layers: int, streams: int = 2, hidden: int = 4, **kwargs):
        super().__init__()
        torch.manual_seed(0)
        self.config = PretrainedConfig(model_type="tiny_mhc", num_residual_streams=streams, hidden_size=hidden)
        self.embed = nn.Embedding(32000, hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyMHCBlock(streams, hidden, **kwargs) for _ in range(layers)])

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        start = (self.embed(input_ids) if self.embed is not None
                 else torch.zeros(input_ids.shape + (self.config.hidden_size,), dtype=torch.float32))
        # The streams are put from the row the embedding module answered, in the dtype that module carries, so a
        # run that reads the model in a low precision sees the rounding the model puts (issue #204, issue #200).
        x = start.unsqueeze(-2) * torch.ones(1, self.config.num_residual_streams, 1, dtype=start.dtype)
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
    output is read per stream, so the rank-1 change is applied to each stream's sub-block (issue #200, #132)."""
    width = row.shape[0]
    with torch.no_grad():
        for stream in range(mixer.out_features // width):
            sub = mixer.weight[stream * width:(stream + 1) * width, :]
            # The weight is read in the dtype it carries, so the arithmetic the hook runs is read here in that
            # dtype, and the two paths are compared at the rounding they share (issue #204, issue #200).
            r = row.to(sub.dtype)
            sub.copy_(sub - alpha * torch.outer(r, sub.T @ r))


def _row_at_the_norm(block, model, input_ids):
    seen: list[torch.Tensor] = []
    handle = block.input_layernorm.register_forward_pre_hook(
        lambda module, args: seen.append(args[0][:, -1, :].double()))
    try:
        model(input_ids)
    finally:
        handle.remove()
    return seen[0]


def test_the_row_read_is_the_mixing_the_model_put_not_a_mean_the_run_took(tiny_model_and_tokenizer):
    model = TinyMHCModel(layers=3)
    blocks = mhc.block_inputs(model)
    assert [b["index"] for b in blocks] == [0, 1, 2], blocks
    assert blocks[0]["norm_path"] == "model.layers.0.input_layernorm", blocks[0]["norm_path"]
    assert blocks[1]["mixer_name"] == "mixer", blocks[1]["mixer_name"]

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    # The row before the blocks is the embedding the model put the streams from, so the shape is the model's own.
    assert read["rows"].shape == (4, 2, 4), read["rows"].shape
    assert read["rows_read_on"][0].startswith("embed"), read["rows_read_on"][0]
    assert read["rows_read_on"][1:] == [f"model.layers.{i}.input_layernorm" for i in range(3)], read["rows_read_on"]
    assert read["streams"] == 2, read["streams"]
    assert "not a mean this run took" in read["read_at"], read["read_at"]
    assert "average of the streams" in read["stream_read_as"], read["stream_read_as"]
    assert all(entry["mixer"] == "mixer" for entry in read["mixing_named_by"]), read["mixing_named_by"]

    # A model that names no embedding has no row before the blocks, so the row count is the blocks read.
    no_embedding = TinyMHCModel(layers=1)
    no_embedding.embed = None
    got = mhc.collect_block_inputs(no_embedding, tokenizer, _sets(), batch_size=2)
    assert got["rows"].shape == (1, 2, 4), got["rows"].shape
    assert "no embedding module the run could read" in got["embedding_row_named_by"], got["embedding_row_named_by"]

    # A block that puts no input norm contributes no row, so the row count is not the blocks the model holds.
    kept = TinyMHCModel(layers=2)
    kept.model.layers[1] = NoNormBlock(2, 4)
    assert [b["index"] for b in mhc.block_inputs(kept)] == [0], mhc.block_inputs(kept)
    # A block that names no mixer is read as the point the hook saw, not as a mixing.
    bare = TinyMHCModel(layers=1)
    del bare.model.layers[0].mixer
    entry = mhc.block_inputs(bare)[0]
    assert entry["mixer_name"] is None, entry
    assert "no mixer module" in mhc.mean_reading(entry)["read_as"], mhc.mean_reading(entry)


def test_the_hook_at_the_row_and_the_weight_edit_write_the_same_number(tiny_model_and_tokenizer):
    """The block takes the mean of its mixer's outputs with no weight of its own, so the projection at the row
    commutes with the mean and the two paths answer the same number (issue #200)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model, same = TinyMHCModel(layers=2), TinyMHCModel(layers=2)
    row, alpha = _row(4), 0.5

    hook = mhc.block_input_hook(model, row, {0: alpha, 1: 0.0})
    hooked = _row_at_the_norm(model.model.layers[0], model, torch.tensor([[1, 2]]))
    hook.remove()

    _edit_each_stream_sub_block(same.model.layers[0].mixer, row, alpha)
    assert torch.allclose(hooked, _row_at_the_norm(same.model.layers[0], same, torch.tensor([[1, 2]])),
                          atol=1e-6), (hooked, _row_at_the_norm(same.model.layers[0], same, torch.tensor([[1, 2]])))

    # The equivalence is named from the mixing the run read at a forward, not from the name the block carries. A
    # call that read no forward leaves the block undecided (issue #200, review round 2).
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["mixing_named_by"][0]["mean"]["projection_commutes_with_the_mean"] is True, read["mixing_named_by"]
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    # The numbers are read as the mean this block takes, so every one of them is one; the run reads them on the
    # solve, and the record names the plain mean instead of a weighted mean it did not see (issue #200, review
    # round 2).
    assert observed["all_one"] is True, observed
    assert "plain mean" in observed["read_as"], observed
    assert mhc.block_input_edit_targets(model)["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is None
    record = mhc.block_input_edit_targets(model, record=read)
    assert record["same_intervention_as_the_hook_at_the_block_input"] is True, record
    assert record["by_block"][0]["edit_target"] == "model.layers.0.mixer", record["by_block"][0]
    assert record["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is True, record["by_block"][0]
    assert record["editable"]["attn"], record["editable"]


def test_the_weights_a_block_reads_from_its_own_path_are_named_as_that_path(tiny_model_and_tokenizer):
    """The weights the block applies to the streams come from a path the run reads. The projection commutes
    through the mean of scaled rows, so the edit on the module that put the row still answers the same change;
    editing the path that decided the weights is a different intervention, and the record names which path the
    weights came from (issue #200)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model, same = TinyMHCModel(layers=1, weight_path=True), TinyMHCModel(layers=1, weight_path=True)
    # The block scales each stream by a number it reads from the path, so the row is not the plain mean of the
    # mixer's outputs. The run reads the numbers at the forward, and a projection commutes through a weighted mean
    # of them, so the equivalence is named from that reading (issue #200, review round 2).
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is True, read
    assert observed["all_one"] is False, observed
    assert "weighted mean" in observed["read_as"], observed
    # The numbers stay the same under the edit on this fixture because the path reads the streams, not the
    # module's own output, but the run cannot read that from the names, so the equivalence is left undecided
    # (issue #200, review round 4).
    entry = mhc.block_input_edit_targets(model, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert entry["mean"]["put_by"] == "mixer", entry
    assert entry["mean"]["weights_read_from"] == "input_mix_weight_down", entry
    assert "different intervention" in entry["mean"]["read_as"], entry

    row, alpha = _row(4), 0.5
    hook = mhc.block_input_hook(model, row, {0: alpha})
    hooked = _row_at_the_norm(model.model.layers[0], model, torch.tensor([[1, 2]]))
    hook.remove()
    _edit_each_stream_sub_block(same.model.layers[0].mixer, row, alpha)
    weight = _row_at_the_norm(same.model.layers[0], same, torch.tensor([[1, 2]]))
    assert torch.allclose(hooked, weight, atol=1e-6), (hooked, weight)
    # The path that decided the weights was not edited, so a run that edited it would answer another row.
    other = TinyMHCModel(layers=1, weight_path=True)
    with torch.no_grad():
        path = other.model.layers[0].input_mix_weight_down.weight
        # A change to the path that decided the weights moves the row, so the projection at this position is not
        # the edit on that path (issue #200).
        path.mul_(2.0)
    assert not torch.allclose(hooked, _row_at_the_norm(other.model.layers[0], other, torch.tensor([[1, 2]]))), hooked


def test_a_norm_the_block_puts_on_the_streams_is_not_read_as_the_mean_of_a_modules_outputs(tiny_model_and_tokenizer):
    model = TinyMHCModel(layers=1, stream_norm=True)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is False, entry
    assert entry["mean"]["put_by"] == "stream_norm", entry
    assert "a norm is not linear" in entry["mean"]["read_as"], entry

    # The measurement: the row the norm hands the mean is not the mean of the outputs the edit writes, so the two
    # paths answer different numbers here (issue #200).
    same = TinyMHCModel(layers=1, stream_norm=True)
    row, alpha = _row(4), 0.5
    hook = mhc.block_input_hook(model, row, {0: alpha})
    hooked = _row_at_the_norm(model.model.layers[0], model, torch.tensor([[1, 2]]))
    hook.remove()
    _edit_each_stream_sub_block(same.model.layers[0].mixer, row, alpha)
    weight = _row_at_the_norm(same.model.layers[0], same, torch.tensor([[1, 2]]))
    assert not torch.allclose(hooked, weight), (hooked, weight)


def test_the_projection_here_is_read_as_the_edit_on_the_module_that_put_the_row(tiny_model_and_tokenizer):
    """The block's input norm sits between the row this mode reads and the sublayer the edit writes, so the
    projection at the row is not the weight edit on the sublayer. The equivalence the record can read is the one
    on the module that put the row, and the injection weight is named as the side that decides how the sublayer's
    output comes back (issue #200, issue #97)."""
    row, alpha = _row(4), 0.5
    model, same = TinyMHCModel(layers=1), TinyMHCModel(layers=1)
    hook = mhc.block_input_hook(model, row, {0: alpha})
    hooked_at_the_row = _row_at_the_norm(model.model.layers[0], model, torch.tensor([[1, 2]]))
    hook.remove()
    _edit_each_stream_sub_block(same.model.layers[0].mixer, row, alpha)
    assert torch.allclose(hooked_at_the_row, _row_at_the_norm(same.model.layers[0], same, torch.tensor([[1, 2]])),
                          atol=1e-6), (hooked_at_the_row, same.model.layers[0])

    other = TinyMHCModel(layers=1)
    with torch.no_grad():
        w = other.model.layers[0].o_proj.weight
        r = row.to(w.dtype)
        w.copy_(w - alpha * torch.outer(r, w.T @ r))
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["injection"]["same_as_the_weight_edit_on_the_sublayer"] is False, entry
    assert "not linear" in entry["injection"]["read_as"], entry
    assert entry["injection"]["put_by"] is None, entry
    assert "names no injection weight" in entry["injection"]["read_as"], entry

    learned = TinyMHCModel(layers=1)
    learned.model.layers[0].block_inject_weight = nn.Linear(4, 2, bias=False)
    entry = mhc.block_input_edit_targets(learned)["by_block"][0]
    assert entry["injection"]["put_by"] == "block_inject_weight", entry
    assert "learned per-stream injection" in entry["injection"]["read_as"], entry

    numbered = TinyMHCModel(layers=1)
    numbered.model.layers[0].injection_weight = 2.0
    entry = mhc.block_input_edit_targets(numbered)["by_block"][0]
    assert entry["injection"]["weight"] == 2.0, entry
    assert "the number 2.0" in entry["injection"]["read_as"], entry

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
    assert "put them into" in editable["streams"]["read_as"] or "not an average" in editable["streams"]["read_as"], \
        editable["streams"]
    assert [name.split(".")[-1] for name in editable["attn"]] == ["o_proj"], editable["attn"]
    # A model that put no stream count names nothing, which is not read as one stream the run named.
    plain = TinyMHCModel(layers=1)
    plain.config.num_residual_streams = 1
    assert weights.find_edit_modules(plain)["streams"]["streams"] is None, weights.find_edit_modules(plain)


def test_the_controls_read_the_rows_this_mode_gave_in_the_same_shape():
    blocks = 3
    rows = torch.randn(blocks + 1, 5, 4, dtype=torch.float64)
    direction = rows / torch.linalg.norm(rows, dim=-1, keepdim=True)

    # The shape the mode puts is the embedding row plus one row per block it read, the same shape the controls
    # read on the models before it (issue #66, issue #200).
    assert controls.stored_shape(direction, num_layers=blocks) == "per_layer", direction.shape
    random_direction = controls.norm_matched_random(direction[0], seed=0)
    assert abs(float(random_direction.norm()) - float(direction[0].norm())) < 1e-6, random_direction
    wrong = controls.valid_wrong_row(direction.shape[0], 1, blocks)
    assert wrong == 2, wrong
    assert torch.equal(controls.other_layer_row(direction, wrong), direction[2]), wrong


def test_the_rows_are_read_in_the_order_the_prompts_came_in(tiny_model_and_tokenizer):
    """A prompt set that spans batches puts its rows in the order the prompts came in, and a shorter last batch
    does not make the collector assemble a shape it cannot read. Both sides are read on one device and one dtype
    before they are stacked, and the collector keeps no autograd graph (issue #200, review round 1)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    # Under the fixture's chat template every rendered text ends on the same token, so a run that read the items
    # in another order would put the same rows here and the order could not be seen. The order is read on the path
    # `build_texts` falls back to when the tokenizer names no template, where each item's final token is its own
    # last word (issue #100, issue #200).
    tokenizer.chat_template = None
    prompts = PromptSet("p", ["the quick brown fox", "the lazy dog", "refusal of harmful requests"])
    read = mhc.collect_block_inputs(model, tokenizer, prompts, batch_size=2)
    assert read["rows"].shape == (3, 3, 4), read["rows"].shape
    assert not read["rows"].requires_grad, read["rows"]

    # The embedding row is the model's own, read in the order the prompts came in: a run that read the rows as one
    # item three times, or in the order the batches happened to be assembled, would put other values here. The
    # padding is put on the left, so the last column is each item's own final token, not a pad position.
    ids = [tokenizer(prompt).input_ids for prompt in prompts.prompts]
    want = [model.embed(torch.tensor([ids[item][-1:]])).double()[0] for item in range(len(ids))]
    # The items have to end on different tokens here, or the ordering the record names cannot be seen.
    assert len({int(v[-1]) for v in ids}) >= 2, ids
    assert not torch.allclose(want[0], want[1]), (want[0], want[1])
    for item in range(len(ids)):
        assert torch.allclose(read["rows"][0][item].double(), want[item], atol=1e-6), (item, read["rows"][0][item], want[item])


def test_the_projection_reads_the_component_along_the_unit_row(tiny_model_and_tokenizer):
    """A direction handed as `2r` with alpha 1 removes the same component as `r` with alpha 1, because the change
    is the component along the unit row (issue #97, issue #200, review round 1)."""
    model, doubled = TinyMHCModel(layers=1), TinyMHCModel(layers=1)
    row = _row(4)
    seen: list[torch.Tensor] = []

    def keep(module, args):
        seen.append(args[0][:, -1, :].double())

    for name, direction in (("r", row), ("2r", row * 2)):
        seen.clear()
        hook = mhc.block_input_hook(model if name == "r" else doubled, direction, {0: 1.0})
        handle = (model if name == "r" else doubled).model.layers[0].input_layernorm.register_forward_pre_hook(keep)
        (model if name == "r" else doubled)(torch.tensor([[1, 2]]))
        hook.remove()
        handle.remove()
        if name == "r":
            base = seen[0]
        else:
            assert torch.allclose(base, seen[0], atol=1e-6), (base, seen[0])


def test_a_wider_basis_names_which_row_each_block_reads(tiny_model_and_tokenizer):
    model = TinyMHCModel(layers=2)
    basis = torch.randn(3, 4, dtype=torch.float64)
    try:
        mhc.block_input_hook(model, basis, {0: 1.0, 1: 1.0})
    except ValueError as error:
        assert "cannot read which row each block projects" in str(error), str(error)
    else:
        raise AssertionError("a basis wider than the blocks was read as the first row for every block")

    # One row per block is the shape the collector gives, and each block reads its own row. The projection hook is
    # put before the reading that measures it, so the row the reading sees is the row after the projection (issue
    # #44, issue #200, review round 1).
    per_block = torch.randn(2, 4, dtype=torch.float64)
    per_block = per_block / torch.linalg.norm(per_block, dim=-1, keepdim=True)
    seen: list[torch.Tensor] = []
    measure = lambda module, args: seen.append(args[0][0, -1].double())
    handles = [block.input_layernorm.register_forward_pre_hook(measure) for block in model.model.layers]
    model(torch.tensor([[1, 2]]))
    reference = list(seen)
    for handle in handles:
        handle.remove()

    seen.clear()
    hook = mhc.block_input_hook(model, per_block, {0: 1.0, 1: 0.0})
    handles = [block.input_layernorm.register_forward_pre_hook(measure) for block in model.model.layers]
    model(torch.tensor([[1, 2]]))
    for handle in handles:
        handle.remove()
    hook.remove()
    # Block 1 alone is read, so its change is the component along the row block 1 carries. Block 0 wrote nothing,
    # so nothing reached block 1 from another block (issue #44, issue #200, review round 1).
    seen.clear()
    hook = mhc.block_input_hook(model, per_block, {0: 0.0, 1: 1.0})
    handles = [block.input_layernorm.register_forward_pre_hook(measure) for block in model.model.layers]
    model(torch.tensor([[1, 2]]))
    for handle in handles:
        handle.remove()
    hook.remove()
    change1 = seen[1] - reference[1]
    want1 = -float((reference[1] * per_block[1]).sum().detach()) * per_block[1]
    other1 = -float((reference[1] * per_block[0]).sum().detach()) * per_block[0]
    assert torch.allclose(change1, want1, atol=1e-6), (change1, want1)
    if abs(float((reference[1] * per_block[0]).sum().detach())) > 1e-6:
        assert not torch.allclose(change1, other1, atol=1e-6), (change1, other1)

    # Block 0 alone is read. Block 1 read nothing, so its change is only what reached it from block 0, and that is
    # not read as the projection the run named for block 1 (issue #44, issue #200, review round 1).
    seen.clear()
    hook = mhc.block_input_hook(model, per_block, {0: 1.0, 1: 0.0})
    handles = [block.input_layernorm.register_forward_pre_hook(measure) for block in model.model.layers]
    model(torch.tensor([[1, 2]]))
    for handle in handles:
        handle.remove()
    hook.remove()
    change0 = seen[0] - reference[0]
    want0 = -float((reference[0] * per_block[0]).sum().detach()) * per_block[0]
    assert torch.allclose(change0, want0, atol=1e-6), (change0, want0)
    changed_through_block_1 = seen[1] - reference[1]
    assert not torch.allclose(changed_through_block_1, change0, atol=1e-6), (changed_through_block_1, change0)


class UnnamedMixingBlock(nn.Module):
    """A block that takes the mean of a module it does not name as its mixer (issue #200, issue #135)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.side_that_puts_the_row = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = self.side_that_puts_the_row(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_equivalence_names_a_block_it_could_not_decide(tiny_model_and_tokenizer):
    """A name is not a reading. A block that names a linear module as its mixer is not read as equivalent until the
    run reads, at a forward, that the row is a mean of that module's outputs, and a block that names no mixer is
    undecided either way (issue #200, review round 2)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[0] = MixerElsewhereBlock(2, 4)
    model.model.layers[1] = UnnamedMixingBlock(2, 4)

    record = mhc.block_input_edit_targets(model)
    assert record["same_intervention_as_the_hook_at_the_block_input"] is None, record
    assert record["undecided_blocks"] == ["model.layers.0.input_layernorm", "model.layers.1.input_layernorm"], record

    # At the forward the run read, block 0 names a mixer whose outputs do not make the row, so it is still
    # undecided, and block 1 names no mixer module at all.
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["mixing_named_by"][0]["mean"]["projection_commutes_with_the_mean"] is None, read
    assert "not a mean of the outputs this module put" in read["mixing_named_by"][0]["mean"]["read_as"], read
    assert read["mixing_named_by"][1]["mean"]["projection_commutes_with_the_mean"] is None, read
    decided = mhc.block_input_edit_targets(model, record=read)
    assert decided["same_intervention_as_the_hook_at_the_block_input"] is None, decided
    assert decided["undecided_blocks"] == ["model.layers.0.input_layernorm", "model.layers.1.input_layernorm"], \
        decided

    # A block the run read as taking the mean of its named module's outputs is decided at that forward, so the
    # aggregate names the block it could not decide and not an equivalence the model does not have.
    mixed = TinyMHCModel(layers=2)
    mixed.model.layers[1] = UnnamedMixingBlock(2, 4)
    mixed_read = mhc.collect_block_inputs(mixed, tokenizer, _sets(), batch_size=2)
    assert mixed_read["mixing_named_by"][0]["mean"]["projection_commutes_with_the_mean"] is True, mixed_read
    decided = mhc.block_input_edit_targets(mixed, record=mixed_read)
    assert decided["undecided_blocks"] == ["model.layers.1.input_layernorm"], decided
    assert decided["same_intervention_as_the_hook_at_the_block_input"] is None, decided

    # The block the run can read names the form the editor can apply: the change is per stream, not on the whole
    # matrix (issue #132, issue #200, review round 1).
    entry = decided["by_block"][0]
    assert entry["stream_slices"] == [[0, 4], [4, 8]], entry
    assert entry["edit_form"].startswith("the rank-1 change is applied to each stream"), entry
    assert entry["row_width_named_by"], entry
    # `editable` is the sublayer side, which this record says is not the same intervention as the hook here. The
    # block that names no mixer puts no sublayer the run can read, so the one block the run can name is read as one
    # entry, not as the model's layer count (issue #144, issue #200).
    assert [name.split(".")[-1] for name in decided["editable"]["attn"]] == ["o_proj"], decided["editable"]


def test_a_mixer_name_the_block_does_not_use_for_the_row_is_left_undecided(tiny_model_and_tokenizer):
    """The name a block carries for its mixer is not a reading that the row is the mean this block takes. The run
    reads the mixing at a forward, and a block that does not put the row out of the named module's outputs is left
    undecided instead of read as equivalent (issue #200, review round 2)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = MixerElsewhereBlock(2, 4)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "read no forward" in entry["mean"]["read_as"], entry

    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is False, read
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None


def test_a_mixer_that_puts_no_read_shape_is_not_read_as_a_mixing(tiny_model_and_tokenizer):
    """A module the families name as a mixer can be a wrapper that puts no output width, so the streams stacked are
    not a reading here. The run names the block as undecided instead of raising on the missing attribute (issue
    #144, issue #200, review round 2)."""
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = WrapperMixerBlock(2, 4)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["stream_slices"] is None, entry
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "puts no output width" in entry["mean"]["read_as"], entry

    read = mhc.collect_block_inputs(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer), _sets(),
                                    batch_size=2)
    assert read["mixing_named_by"][0]["stream_slices"] is None, read


class MixerElsewhereBlock(nn.Module):
    """A block that names a linear module as its mixer but does not put the row out of that module's outputs
    (issue #200, review round 2)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.side_that_puts_the_row = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        flat = x.flatten(-2)
        self.mixer(flat)  # the name is read, but its output does not reach the row
        row = self.side_that_puts_the_row(flat).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


class WrapperMixerBlock(nn.Module):
    """A block whose mixer name carries a module that puts no output width the run can read (issue #200, review
    round 2)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Sequential(nn.Linear(streams * hidden, streams * hidden, bias=False))
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        flat = x.flatten(-2)
        row = self.mixer(flat).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_mixer_name_the_block_does_not_use_for_the_row_is_left_undecided(tiny_model_and_tokenizer):
    """The name a block carries for its mixer is not a reading that the row is the mean this block takes. The run
    reads the mixing at a forward, and a block that does not put the row out of the named module's outputs is left
    undecided instead of read as equivalent (issue #200, review round 2)."""
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = MixerElsewhereBlock(2, 4)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "read no forward" in entry["mean"]["read_as"], entry

    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is False, read
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None
    assert mhc.block_input_edit_targets(model, record=read)["same_intervention_as_the_hook_at_the_block_input"] is None
    assert mhc.block_input_edit_targets(model, record=read)["undecided_blocks"] == ["model.layers.0.input_layernorm"]


def test_a_mixer_that_puts_no_read_shape_is_not_read_as_a_mixing(tiny_model_and_tokenizer):
    """A module the families name as a mixer can be a wrapper that puts no output width, so the streams stacked are
    not a reading here. The run names the block as undecided instead of raising on the missing attribute (issue
    #144, issue #200, review round 2)."""
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = WrapperMixerBlock(2, 4)
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["stream_slices"] is None, entry
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "puts no output width" in entry["mean"]["read_as"], entry
    # The row itself was read at the forward, so the run can still say the block did not take the mean of this
    # module's outputs here: nothing is read as a mixing the run could not name.
    read = mhc.collect_block_inputs(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer), _sets(),
                                    batch_size=2)
    assert read["mixing_named_by"][0]["stream_slices"] is None, read


def test_the_direction_is_mapped_in_the_order_the_blocks_were_read(tiny_model_and_tokenizer):
    """The collector's rows are one per block it read, and the blocks it read are not the blocks the model holds, so
    a row is mapped by the order the entries came in and not by the layer number. The embedding row is read as the
    collector put it only when the run names the record that put it: one more row than the blocks is also the shape
    of a wider basis, and a basis is not read as the embedding row from its count alone (issue #44, issue #66, issue
    #200, review round 2)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[0] = NoNormBlock(2, 4)
    blocks = mhc.block_inputs(model)
    assert [entry["index"] for entry in blocks] == [1], blocks

    row = _row(4)
    marker = _row(4, seed=7)
    ids = torch.tensor([[1, 2]])
    base = _row_at_the_norm(model.model.layers[1], model, ids)
    # The change is the component along the row the run handed, read on the row the block put (issue #97).
    want = -float((base * row).sum().detach()) * row

    record = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert record["rows"].shape == (2, 2, 4), record["rows"].shape
    hook = mhc.block_input_hook(model, torch.stack([marker, row]), {1: 1.0}, record=record)
    hooked = _row_at_the_norm(model.model.layers[1], model, ids)
    named = hook.record()["embedding_row"]
    hook.remove()
    assert torch.allclose(hooked - base, want, atol=1e-6), (hooked, base, want)
    assert named and "row 0 is the embedding row" in named, named
    # A run that read the first row as the block's row would put another change here, so the mapping has to name
    # which row is which.
    wrong = -float((base * marker).sum().detach()) * marker
    assert not torch.allclose(hooked - base, wrong, atol=1e-6), (hooked, base, wrong)

    # The same row count with no record named is a wider basis, and the run cannot read which row each block takes.
    try:
        mhc.block_input_hook(model, torch.stack([marker, row]), {1: 1.0})
    except ValueError as error:
        assert "cannot read which row each block projects" in str(error), str(error)
    else:
        raise AssertionError("the extra row was read as the embedding row without the record that put it")


class WeightsFromItsOwnOutputBlock(nn.Module):
    """A block that reads its per-stream numbers from the module the edit writes (issue #200, review round 3)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        weights = torch.sigmoid(contributions.mean(dim=-1)).unsqueeze(-1)
        row = (contributions * weights).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_numbers_read_from_the_module_the_edit_writes_are_not_read_as_fixed(tiny_model_and_tokenizer):
    """A forward match does not say the numbers stay the same under the edit. A block that reads them from the
    module the edit writes is left undecided, and its weights are not mutated by this mode (issue #200, review
    round 3)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = WeightsFromItsOwnOutputBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is True, read
    assert observed["all_one"] is False, observed

    entry = mhc.block_input_edit_targets(model, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "not read as fixed under the edit" in entry["mean"]["read_as"], entry

    row = _row(4)
    before = model.model.layers[0].mixer.weight.clone()
    got = mhc.apply_block_input_edit(model, row, {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert len(got["left_unwritten"]) == 1, got
    assert torch.equal(before, model.model.layers[0].mixer.weight), "an undecided block was written"


def test_the_bias_of_the_module_that_put_the_row_is_projected_with_it(tiny_model_and_tokenizer):
    """The bias is part of the module's output, so the weight edit has to take the same component out of it per
    stream. Writing the weight alone leaves a component the hook does not take out (issue #200, review round 3)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model, same = TinyMHCModel(layers=1), TinyMHCModel(layers=1)
    model.model.layers[0].mixer = nn.Linear(8, 8, bias=True)
    same.model.layers[0].mixer = nn.Linear(8, 8, bias=True)
    same.model.layers[0].mixer.weight.data = model.model.layers[0].mixer.weight.data.clone()
    same.model.layers[0].mixer.bias.data = model.model.layers[0].mixer.bias.data.clone()

    row, alpha = _row(4), 0.5
    ids = torch.tensor([[1, 2]])
    base = _row_at_the_norm(model.model.layers[0], model, ids)
    hook = mhc.block_input_hook(model, row, {0: alpha})
    hooked = _row_at_the_norm(model.model.layers[0], model, ids)
    hook.remove()

    record = mhc.collect_block_inputs(same, tokenizer, _sets(), batch_size=2)
    written = mhc.apply_block_input_edit(same, row, {0: alpha}, record=record)
    assert written["written"][0]["bias_written"] is True, written
    after = _row_at_the_norm(same.model.layers[0], same, ids)
    assert torch.allclose(hooked - base, after - base, atol=1e-6), (hooked, base, after)

    # A run that wrote only the weight would answer another row: the bias carries its own component along the row.
    weight_only = TinyMHCModel(layers=1)
    weight_only.model.layers[0].mixer = nn.Linear(8, 8, bias=True)
    weight_only.model.layers[0].mixer.weight.data = model.model.layers[0].mixer.weight.data.clone()
    weight_only.model.layers[0].mixer.bias.data = model.model.layers[0].mixer.bias.data.clone()
    r = row.to(torch.float32)
    sub = weight_only.model.layers[0].mixer.weight
    with torch.no_grad():
        for stream in range(2):
            block = sub[stream * 4:(stream + 1) * 4, :]
            block.copy_(block - alpha * torch.outer(r, block.T @ r))
    assert not torch.allclose(hooked - base, _row_at_the_norm(weight_only.model.layers[0], weight_only, ids) - base,
                              atol=1e-6), (hooked, base)


class OddWidthBlock(nn.Module):
    """A block whose mixer name puts a width that is not the stream count times the row width (issue #200, review
    round 3)."""

    def __init__(self, streams: int, hidden: int, groups: int):
        super().__init__()
        self.streams, self.hidden, self.groups = streams, hidden, groups
        self.mixer = nn.Linear(streams * hidden, groups * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.groups, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_mixer_output_the_run_cannot_read_as_the_streams_stacked_is_left_undecided(tiny_model_and_tokenizer):
    """A named mixer can put an output the run cannot read as the streams stacked. The collection keeps the rows it
    read and names that block as undecided instead of failing on the reshape (issue #144, issue #200, review
    round 3)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = OddWidthBlock(2, 4, 3)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is False, read
    assert "not the stream count" in observed["read_as"], observed
    assert read["rows"].shape == (2, 2, 4), read["rows"].shape
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None


def test_the_match_is_read_at_the_precision_the_mixing_was_computed_in(tiny_model_and_tokenizer):
    """A genuine mean is rounded in the model's dtype before the norm sees it, so the run reads the match at that
    rounding instead of a fixed 1e-6, which would call a low-precision mixing unmatched and leave its weights
    unwritten (issue #204, issue #200, review round 4)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1).half()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert str(observed["read_as"]).endswith("read at the rounding of torch.float16"), observed
    assert observed["matched"] is True, observed
    assert observed["residual"] > 1e-6, observed
    assert observed["tolerance_named"] > 1e-6, observed
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is True


def test_the_numbers_are_checked_at_every_item_the_run_collected():
    """The summary is not read from the first item alone: an item that put unit numbers does not stand for an item
    that put other numbers, so the equivalence is not named as a plain mean from one item (issue #200, review
    round 4)."""
    first = {"matched": True, "residual": 0.0, "plain_mean_at_the_forward": True, "tolerance_named": 1e-6,
             "number_tol": 1e-6, "numbers_read": [1.0, 1.0], "read_as": "the first item the run collected"}
    later = {"matched": True, "residual": 1e-5, "plain_mean_at_the_forward": False, "tolerance_named": 1e-4,
             "number_tol": 1e-4, "numbers_read": [0.5, 0.8], "read_as": "the later item the run collected"}
    summary = mhc._observation_summary([first, later])
    assert summary["all_one"] is False, summary
    assert summary["numbers_read"] == [[1.0, 1.0], [0.5, 0.8]], summary
    assert summary["matched"] is True, summary
    assert mhc.mean_reading({"stream_norm": None, "mixer_name": "mixer", "mixer": nn.Linear(8, 8, bias=False),
                             "weight_path_name": None, "stream_weight_name": None}, summary, 4,
                             {"read_as_linear": True, "read_as": "the probe read the path as the mean"})[
        "projection_commutes_with_the_mean"] is None, summary

    # An item that put unit numbers and named nothing between the outputs and the mean is read as a plain mean.
    only_first = mhc._observation_summary([first])
    assert only_first["all_one"] is True, only_first
    entry = {"stream_norm": None, "mixer_name": "mixer", "mixer": nn.Linear(8, 8, bias=False),
             "weight_path_name": None, "stream_weight_name": None, "norm_path": "model.layers.0.input_layernorm"}
    probe = {"read_as_linear": True, "read_as": "the probe read the path as the mean",
             "norm_is_the_only_consumer_read_as": True}
    assert mhc.mean_reading(entry, only_first, 4, probe)["projection_commutes_with_the_mean"] is True, only_first
    # The same numbers with no probe named are not read as the path: the run read only the sampled values.
    assert mhc.mean_reading(entry, only_first, 4)["projection_commutes_with_the_mean"] is None, only_first


class NonlinearPathBlock(nn.Module):
    """A block whose mixer name is linear but whose row is put through a nonlinear function of its outputs
    (issue #200, review round 5)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = torch.tanh(self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


class TupleReturning(nn.Module):
    """A module that hands back a tuple, as the families that name a mixer sometimes put (issue #200, review
    round 5)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.linear = nn.Linear(streams * hidden, streams * hidden, bias=False)

    def forward(self, x):
        return (self.linear(x),)


class TupleOutputBlock(nn.Module):
    """A block whose mixer name hands back a tuple the run cannot read as the streams stacked (issue #200, review
    round 5)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = TupleReturning(streams, hidden)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2))[0].unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_probe_reads_the_path_and_not_only_the_sampled_values(tiny_model_and_tokenizer):
    """Equality at the items the run collected does not establish that the block takes the mean this mode reads: a
    path that is nonlinear at other inputs can answer the mean at every collected item. The run reads the path by
    putting a change on each stream's output and reading what reaches the norm (issue #200, review round 5)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)

    plain = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(plain, tokenizer, _sets(), batch_size=2)
    assert read["mixing_named_by"][0]["path_read_at_the_probe"]["read_as_linear"] is True, read
    assert mhc.block_input_edit_targets(plain, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is True

    nonlinear = TinyMHCModel(layers=1)
    nonlinear.model.layers[0] = NonlinearPathBlock(2, 4)
    read = mhc.collect_block_inputs(nonlinear, tokenizer, _sets(), batch_size=2)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["read_as_linear"] is False, probe
    assert "did not transmit the change as the mean at every position of every perturbation the probe put" in probe["read_as"], probe
    entry = mhc.block_input_edit_targets(nonlinear, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    got = mhc.apply_block_input_edit(nonlinear, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [] and got["left_unwritten"], got
    assert nonlinear.model.layers[0].mixer.weight.abs().sum() > 0, nonlinear.model.layers[0].mixer.weight

    # A requested block that was left unwritten does not stand for the edit the hook makes, so the aggregate names
    # nothing while a block the run asked for is undecided (issue #200, review round 5).
    mixed = TinyMHCModel(layers=2)
    mixed.model.layers[1] = NonlinearPathBlock(2, 4)
    read = mhc.collect_block_inputs(mixed, tokenizer, _sets(), batch_size=2)
    got = mhc.apply_block_input_edit(mixed, _row(4), {0: 0.5, 1: 0.5}, record=read)
    assert len(got["written"]) == 1 and len(got["left_unwritten"]) == 1, got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got


def test_a_run_that_collected_no_prompt_names_no_rows(tiny_model_and_tokenizer):
    """An empty prompt set is read as an empty collection with the shapes the mode resolved, not as a failure on
    the concatenation (issue #200, review round 5)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    read = mhc.collect_block_inputs(model, tokenizer, PromptSet("p", []), batch_size=2)
    assert read["rows"].shape == (3, 0, 4), read["rows"].shape
    assert read["mixing_named_by"][0]["observed_at_the_forward"] is None, read
    # The run put no forward to read the path on, so it names nothing here.
    assert read["mixing_named_by"][0]["path_read_at_the_probe"] is None, read
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None



def test_a_tuple_output_the_run_can_stack_is_read_without_failing(tiny_model_and_tokenizer):
    """A mixer can hand back a tuple. The run reads its first element as the module's output instead of failing on
    the dtype, and the probe keeps the shape the module put (issue #200, review round 5)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    tupled = TinyMHCModel(layers=1)
    tupled.model.layers[0] = TupleOutputBlock(2, 4)
    read = mhc.collect_block_inputs(tupled, tokenizer, _sets(), batch_size=2)
    assert read["rows"].shape == (2, 2, 4), read["rows"].shape
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed is not None and observed["matched"] is True, read
    assert read["mixing_named_by"][0]["path_read_at_the_probe"]["read_as_linear"] is True, read


def test_the_edit_returns_a_record_for_a_block_it_cannot_write(tiny_model_and_tokenizer):
    """A block the edit cannot write is named in the record, not raised on as a missing reading, and the edit does
    not answer an aggregate that ignores it (issue #200, review round 6)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1] = UnnamedMixingBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5, 1: 0.5}, record=read)
    assert len(got["written"]) == 1 and len(got["left_unwritten"]) == 1, got
    assert got["left_unwritten"][0]["mean"]["projection_commutes_with_the_mean"] is None, got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got
    # The block that was written is not read as the whole edit.
    assert got["left_unwritten"][0]["block"] == "model.layers.1.input_layernorm", got


def test_the_probe_names_a_block_it_cannot_read_at_low_precision(tiny_model_and_tokenizer):
    """A tolerance read only at the rounding the model's precision puts can be larger than the change the probe
    put, and then a path that does not transmit the change as the mean would pass. The run names such a block as
    undecided instead of writing it (issue #204, issue #200, review round 7)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    wide = TinyMHCModel(layers=1, streams=2, hidden=64)
    wide = wide.bfloat16()
    read = mhc.collect_block_inputs(wide, tokenizer, _sets(), batch_size=8)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["probe_can_name"] is False, probe
    assert probe["rounding_named"] > 0.2 * probe["signal_named"], probe
    assert "cannot read the path here" in probe["read_as"], probe
    entry = mhc.block_input_edit_targets(wide, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert mhc.apply_block_input_edit(wide, _row(64), {0: 0.5}, record=read)["written"] == [], read


def test_the_probe_costs_two_forwards_per_perturbation_and_block_it_can_read(tiny_model_and_tokenizer):
    """The probe reads the same change on the module side and on the row-only side, so it costs two forwards per
    perturbation per block per batch the run walked, and a run that names `probe=False` reads no path and names no
    equivalence (issue #200, review round 6, review round 8, review round 10, review round 13)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=3)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    # The block's answer is compared between the two sides at every perturbation the probe puts, at every batch
    # the run walked: three blocks at one batch cost eight forwards each (issue #200, review round 8, review
    # round 10, review round 13).
    assert read["probe_forwards_read"] == 24, read["probe_forwards_read"]
    assert all(entry["path_read_at_the_probe"]["perturbations_read"] == 4 for entry in read["mixing_named_by"]), read
    assert all(entry["path_read_at_the_probe"]["batches_read"] == 1 for entry in read["mixing_named_by"]), read
    assert read["probe_named_by"].startswith("the path between the module and the mean is read by putting a change"), \
        read["probe_named_by"]
    assert all(entry["mean"]["projection_commutes_with_the_mean"] is True for entry in read["mixing_named_by"]), read

    no_probe = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    assert no_probe["probe_forwards_read"] == 0, no_probe["probe_forwards_read"]
    assert all(entry["path_read_at_the_probe"] is None for entry in no_probe["mixing_named_by"]), no_probe
    assert all(entry["mean"]["projection_commutes_with_the_mean"] is None for entry in no_probe["mixing_named_by"]), \
        no_probe
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=no_probe)["written"] == [], no_probe


class ModuleWithWidth(nn.Module):
    """A module the run can read the streams stacked on, but that is not a linear module the edit can write
    (issue #200, review round 8)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.out_features = streams * hidden
        self.streams, self.hidden = streams, hidden

    def forward(self, x):
        return x


class WidthOnlyBlock(nn.Module):
    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = ModuleWithWidth(streams, hidden)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_requested_block_that_could_not_be_written_is_not_read_as_written(tiny_model_and_tokenizer):
    """A block whose equivalence the record can name but whose module the edit cannot write is not read as the
    intervention the edit made, so the aggregate names nothing (issue #200, review round 8)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = WidthOnlyBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = mhc.block_input_edit_targets(model, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is True, entry
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert got["unwritten_requested_blocks"] == ["model.layers.0.input_layernorm"], got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got


class StreamsAndNormBlock(nn.Module):
    """A block that reads the module's output both to put the row the norm is handed and to write back into its
    streams, so the weight edit changes more than the row the hook changes (issue #200, review round 8)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + contributions + self.input_layernorm(row).unsqueeze(-2)


def test_the_probe_names_a_block_whose_module_reaches_more_than_the_norm(tiny_model_and_tokenizer):
    """The weight edit changes the module's output wherever the block reads it, while the hook changes only the row
    the norm is handed. A block that writes the change back into its streams answers differently, so the run names
    it as another intervention instead of writing it (issue #200, review round 8)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = MixerElsewhereBlock(2, 4)  # the name is read, the output does not reach the row
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    # The path does not transmit the change, so the consumer is not read from the answer here.
    assert probe["norm_is_the_only_consumer_read_as"] is None, probe
    assert "did not transmit the change as the mean at every position of every perturbation the probe put" in probe["read_as"], probe

    both = TinyMHCModel(layers=1)
    both.model.layers[0] = StreamsAndNormBlock(2, 4)
    read = mhc.collect_block_inputs(both, tokenizer, _sets(), batch_size=2)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["probe_can_name"] is True, probe
    assert probe["norm_is_the_only_consumer_read_as"] is False, probe
    assert mhc.block_input_edit_targets(both, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None, read
    assert mhc.apply_block_input_edit(both, _row(4), {0: 0.5}, record=read)["written"] == [], read

    single = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(single, tokenizer, _sets(), batch_size=2)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["norm_is_the_only_consumer_read_as"] is True and probe["read_as_linear"] is True, probe


class ProportionalStreamsBlock(nn.Module):
    """A block whose streams' outputs are linearly dependent, so the numbers fitted to the row are not unique
    (issue #200, review round 8)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_plain_mean_is_read_before_the_numbers_are_fitted(tiny_model_and_tokenizer):
    """A dependent set of stream outputs has no unique fit, so the fitted numbers can be other than one while the
    row is exactly the plain mean this block takes. The run reads the mean directly, and the edit is not left
    unwritten by the fit alone (issue #144, issue #200, review round 8)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = ProportionalStreamsBlock(2, 4)
    # The second stream's output is a multiple of the first, so the fit that names the numbers is not unique
    # (issue #144, issue #200, review round 8).
    with torch.no_grad():
        block.mixer.weight[4:8, :] = 2.0 * block.mixer.weight[0:4, :]
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["plain_mean_at_the_forward"] is True, read
    assert not all(abs(number - 1.0) <= observed["number_tol"] for item in observed["numbers_read"]
                   for number in item), observed
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is True, read
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert len(got["written"]) == 1, got


def test_the_mixer_name_is_put_as_a_name_and_not_as_a_reading(tiny_model_and_tokenizer):
    """The description of how the row was put is read from what the run read, not from the name the block carries
    for its mixer: a block that names a mixer and uses its output elsewhere, or passes it through a nonlinear
    path, is named as not the mean this block takes (issue #200, review round 9)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    nonlinear = TinyMHCModel(layers=1)
    nonlinear.model.layers[0] = NonlinearPathBlock(2, 4)
    read = mhc.collect_block_inputs(nonlinear, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["name_named_by"] == "the name `mixer` the block carries, read as a name and not as a reading", entry
    assert "is not a mean of its outputs" in entry["read_as"], entry
    assert entry["observed_at_the_forward"]["plain_mean_at_the_forward"] is False, read

    # A run that read no forward names nothing about the mean.
    no_forward = mhc.collect_block_inputs(nonlinear, tokenizer, PromptSet("p", []), batch_size=2)
    assert "the run read no forward" in no_forward["mixing_named_by"][0]["read_as"], no_forward

    # A block the run read as taking the plain mean names the mixing as it read it.
    plain = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(plain, tokenizer, _sets(), batch_size=2)
    assert "read at the forwards the run walked" in read["mixing_named_by"][0]["read_as"], read
    assert "the name `mixer` the block carries, read as a name and not as a reading" in \
        read["mixing_named_by"][0]["name_named_by"], read

class BatchDependentPathBlock(nn.Module):
    """A path that answers as the mean at the batch the run walked first, and as a nonlinear function of the change
    at a later batch (issue #200, review round 10). The values the run collected put nothing through the nonlinear
    part, so the observation matches at every item it collected; the difference shows only when the probe puts a
    change, and only at the batch after the first."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.first_seen: dict[int, torch.Tensor] = {}

    def forward(self, x):
        out = self.mixer(x.flatten(-2))
        contributions = out.unflatten(-1, (self.streams, self.hidden))
        key = int(out.shape[0])
        if key == 1:
            base = self.first_seen.get(key)
            if base is None:
                self.first_seen[key] = out.clone()
            else:
                delta = out - base
                contributions = contributions + 0.3 * (torch.tanh(delta) - delta).unflatten(
                    -1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_probe_reads_the_path_at_every_batch_the_run_walked(tiny_model_and_tokenizer):
    """A path read as the mean at the first batch can behave differently at a later one, so an equivalence named
    from one batch is not read as the path the run uses at the rest. The edit authorizes only the blocks the probe
    read at every batch it walked (issue #200, review round 10)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = BatchDependentPathBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer,
                                    PromptSet("p", ["the item the run read", "another item read",
                                                    "a third item read"]), batch_size=2)
    entry = read["mixing_named_by"][0]
    # The sampled values matched the mean at every item the run collected, so the observation alone would have read
    # this block as a mixing; the path is read at both batches, and the later one does not transmit the change as
    # the mean (issue #200, review round 5, review round 10).
    assert entry["observed_at_the_forward"]["all_one"] is True, entry
    probe = entry["path_read_at_the_probe"]
    assert probe["batches_read"] == 2, probe
    per_batch = probe["read_at_each_batch"]
    assert [b["batch"] for b in per_batch] == [0, 1], per_batch
    assert per_batch[0]["transmits_the_change"] is True, per_batch
    assert per_batch[1]["transmits_the_change"] is False, per_batch
    assert probe["read_as_linear"] is False, probe
    assert "at every position of every perturbation the probe put" in probe["read_as"], probe
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None, read
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"] == [], read
    assert model.model.layers[0].mixer.weight.abs().sum() > 0, model.model.layers[0].mixer.weight


def test_the_edit_reads_every_requested_row_before_it_writes_any_weight(tiny_model_and_tokenizer):
    """A run that raises on a later requested row would leave the earlier blocks already mutated, so the model
    carries an edit the record never named. The rows the run asked for are read before any weight is written
    (issue #97, issue #200, review round 10)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    direction = torch.stack([_row(4), torch.zeros(4)])
    before = [block.mixer.weight.clone() for block in model.model.layers]
    try:
        mhc.apply_block_input_edit(model, direction, {0: 0.5, 1: 0.5}, record=read)
        raise AssertionError("the run should raise on the row that carries no norm")
    except ValueError as error:
        assert "no block was written" in str(error), error
    assert torch.equal(model.model.layers[0].mixer.weight, before[0]), model.model.layers[0].mixer.weight


def test_the_hook_does_not_check_a_row_for_a_block_it_never_projects(tiny_model_and_tokenizer):
    """A direction can carry a zero row for a block that `alphas` names no alpha for, or names zero. The hook never
    projects that block, so the run does not read its row as something it has to project (issue #97, issue #200,
    review round 10)."""
    model = TinyMHCModel(layers=2)
    row = _row(4)
    direction = torch.stack([row, torch.zeros(4)])
    before, after = [], []

    def keep(module, args):
        before.append(args[0][:, -1, :].double())

    def peek(module, args, out):
        after.append(args[0][:, -1, :].double())

    handles = [block.input_layernorm.register_forward_pre_hook(keep) for block in model.model.layers]
    handles += [block.input_layernorm.register_forward_hook(peek) for block in model.model.layers]
    # The hook is registered after these, so `before` is the row as the model put it and `after` is the row as the
    # hook handed it on.
    hook = mhc.block_input_hook(model, direction, {0: 0.5})
    model(torch.tensor([[1, 2]]))
    hook.remove()
    for handle in handles:
        handle.remove()

    assert list(hook.unit_rows) == [0], hook.unit_rows
    assert len(before) == 2 and len(after) == 2, (before, after)
    component = float((before[0] * row).sum().detach())
    assert torch.allclose(after[0], before[0] - 0.5 * component * row, atol=1e-6), (after[0], before[0])
    # Block 1 carries no active alpha, so nothing is put on its row.
    assert torch.allclose(after[1], before[1], atol=1e-6), (after[1], before[1])

def test_the_collector_keeps_no_forward_graph(tiny_model_and_tokenizer):
    """The collector runs under `torch.no_grad()`, so the rows and the outputs it copies to CPU carry no graph. A
    capture that kept the graph would hold the activation behind it for every batch the run walked (issue #200,
    review round 11)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    assert any(parameter.requires_grad for parameter in model.parameters()), model
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["rows"].grad_fn is None, read["rows"]
    assert not read["rows"].requires_grad, read["rows"]
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed is not None, read


def test_the_alpha_key_is_read_as_the_block_index_the_record_carries(tiny_model_and_tokenizer):
    """A block that puts no input norm is skipped, but the entries the record carries keep the decoder position.
    The alpha key is read as that index, not as the order the collected blocks came in, and the record names which
    block each key was read on (issue #200, review round 11)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=3)
    model.model.layers[0] = NoNormBlock(2, 4)
    blocks = mhc.block_inputs(model)
    assert [entry["index"] for entry in blocks] == [1, 2], blocks

    record = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    hook = mhc.block_input_hook(model, _row(4), {1: 0.5, 0: 0.5}, record=record)
    named = hook.record()
    hook.remove()
    assert named["alphas_read_on"] == {1: "model.layers.1.input_layernorm", 0: None}, named
    assert named["alphas_named_no_block"] == [0], named
    assert "block index the record carries" in named["alpha_key_read_as"], named
    # The key that names the skipped block carries no row, so it is named as an alpha the run did not apply. The
    # collected block keeps its own index, and the order it came in (position 0) is another reading.
    assert [entry["alpha_named"] for entry in named["by_block"]] == [0.5, 0.0], named["by_block"]

    got = mhc.apply_block_input_edit(model, _row(4), {2: 0.5, 0: 0.5}, record=record)
    assert got["alphas_read_on"] == {2: "model.layers.2.input_layernorm", 0: None}, got
    assert got["alphas_named_no_block"] == [0], got
    assert [entry["block"] for entry in got["written"]] == ["model.layers.2.input_layernorm"], got

class PositionDependentPathBlock(nn.Module):
    """A path that answers as the mean at the token position the collector read, and as a nonlinear function of
    its outputs at the positions before it (issue #200, review round 12). The weight edit reaches the module's
    output at every position, so the equivalence cannot be named from the final token alone."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        out = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        contributions = out.clone()
        contributions[:, :-1, :] = contributions[:, :-1, :] + 0.3 * (torch.tanh(out[:, :-1, :]) - out[:, :-1, :])
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)

def test_a_record_put_on_another_model_does_not_authorize_a_write(tiny_model_and_tokenizer):
    """A path name is not the module that put the row. A record collected on one model cannot authorize a write on
    another model that carries the same path name, because the path the record read is the path that model put
    (issue #200, review round 12)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    plain, other = TinyMHCModel(layers=1), TinyMHCModel(layers=1)
    other.model.layers[0] = NonlinearPathBlock(2, 4)
    read = mhc.collect_block_inputs(plain, tokenizer, _sets(), batch_size=2)
    assert read["collected_on"] is plain, read
    record = mhc.block_input_edit_targets(other, record=read)
    entry = record["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "another model" in entry["mean"]["record_named_by"], entry
    got = mhc.apply_block_input_edit(other, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert other.model.layers[0].mixer.weight.abs().sum() > 0, other.model.layers[0].mixer.weight
    assert "another model" in got["left_unwritten"][0]["mean"]["record_named_by"], got

    # The same model, but a different module at the same path name: the record read the outputs of the module it
    # named, not the module the block carries now.
    same = TinyMHCModel(layers=1)
    read2 = mhc.collect_block_inputs(same, tokenizer, _sets(), batch_size=2)
    same.model.layers[0].mixer = nn.Linear(8, 8, bias=False)
    entry2 = mhc.block_input_edit_targets(same, record=read2)["by_block"][0]
    assert entry2["mean"]["projection_commutes_with_the_mean"] is None, entry2
    assert "another mixer module" in entry2["mean"]["record_named_by"], entry2


def test_the_probe_reads_the_path_at_every_position_the_edit_reaches(tiny_model_and_tokenizer):
    """The weight edit writes the module's output at every token position, and the hook projects at every position
    it is handed, so the equivalence is not named from the final token alone. A block whose path answers as the
    mean at the final position and differently at an earlier one is left undecided (issue #200, review round 12)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = PositionDependentPathBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer,
                                    PromptSet("p", ["the item the run read with more tokens than the first"]),
                                    batch_size=2)
    entry = read["mixing_named_by"][0]
    # At the position the collector read, the sampled values answer as the mean, so the observation alone would
    # have named this block as a mixing.
    assert entry["observed_at_the_forward"]["all_one"] is True, entry
    probe = entry["path_read_at_the_probe"]
    assert probe["positions_read"] > 1, probe
    parts = probe["read_at_each_batch"][0]["read_at_each_perturbation"]
    assert len(parts) == 4, parts
    positions = parts[0]["read_at_each_position"]
    last = max(positions, key=lambda value: value["position"])
    earlier = [value for value in positions if value["position"] < last["position"]]
    assert last["transmits_the_change"] is True, positions
    assert all(not value["transmits_the_change"] for value in earlier), positions
    assert all(not part["transmits_the_change"] for part in parts), parts
    assert probe["read_as_linear"] is False, probe
    assert "at every position of every perturbation the probe put" in probe["read_as"], probe
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"] == [], read
def test_the_probe_keeps_no_input_on_the_side_the_forward_ran_on(tiny_model_and_tokenizer):
    """The batches the probe re-runs are kept on the CPU, and only when the run probes: kept where the forward ran,
    every batch of the prompt set would be held until collection finishes (issue #200, review round 12)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    # The row is put on the CPU at the batch that read it, so nothing here carries the forward's activation.
    assert read["rows"].device.type == "cpu", read["rows"].device
    assert read["probe_forwards_read"] == 8, read
    no_probe = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    assert no_probe["probe_forwards_read"] == 0, no_probe
    assert all(entry["path_read_at_the_probe"] is None for entry in no_probe["mixing_named_by"]), no_probe

class ReLUPathBlock(nn.Module):
    """A threshold between the module and the mean (issue #200, review round 13). At values that stay on one side
    it answers as the identity, so the row matches the mean at the items the run collected and at a change that
    keeps the values positive; the path is not the mean at a change that crosses the sign."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = torch.relu(self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_threshold_the_probe_cannot_read_as_the_mean_is_left_undecided(tiny_model_and_tokenizer):
    """A single additive probe can authorize an edit that is not equivalent under the change the edit makes: a path
    that answers as the mean at the values it collected and at one positive change can behave differently at a
    change that crosses its threshold. The probe reads the path at changes that cross the sign, so the block is
    left undecided here (issue #200, review round 13)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = ReLUPathBlock(2, 4)
    block.mixer.weight.data.fill_(0.3)
    model.embed.weight.data.abs_()  # the values the run collects stay on one side of the threshold
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["observed_at_the_forward"]["all_one"] is True, entry
    probe = entry["path_read_at_the_probe"]
    parts = {part["perturbation"]: part for part in probe["read_at_each_batch"][0]["read_at_each_perturbation"]}
    assert len(parts) == 4, parts
    assert parts["all_positive"]["transmits_the_change"] is True, parts
    assert parts["sign_flip"]["transmits_the_change"] is False, parts
    assert parts["sign_flip"]["row_residual"] > parts["sign_flip"]["tolerance_named"], parts
    assert probe["read_as_linear"] is False, probe
    assert "at every position of every perturbation the probe put" in probe["read_as"], probe
    assert "not read as a guarantee" in probe["linearity_read_as"], probe
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"] == [], read


def test_the_hook_names_a_shared_input_norm_instead_of_reading_one_projection_for_two_blocks(tiny_model_and_tokenizer):
    """The block index is bound to each hook, not written onto the module, so a model that shares one input norm
    between two blocks cannot be read as projecting at each block: the run names the sharing instead (issue #200,
    review round 13)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    shared = TinyMHCModel(layers=2)
    shared.model.layers[1].input_layernorm = shared.model.layers[0].input_layernorm
    try:
        mhc.block_input_hook(shared, _row(4), {0: 0.5, 1: 0.5})
    except ValueError as error:
        assert "share one input norm module" in str(error), error
    else:
        raise AssertionError("the shared norm was read as one projection per block")
    assert not hasattr(shared.model.layers[0].input_layernorm, "_mhc_block_index"), shared.model.layers[0]

    plain = TinyMHCModel(layers=2)
    row = _row(4)
    before, after = [], []
    handles = [block.input_layernorm.register_forward_pre_hook(lambda module, args: before.append(args[0][:, -1, :].double()))
               for block in plain.model.layers]
    handles += [block.input_layernorm.register_forward_hook(lambda module, args, out: after.append(args[0][:, -1, :].double()))
                for block in plain.model.layers]
    hook = mhc.block_input_hook(plain, row, {0: 0.5, 1: 0.5})
    plain(torch.tensor([[1, 2]]))
    hook.remove()
    for handle in handles:
        handle.remove()
    for index in range(2):
        component = float((before[index] * row).sum().detach())
        assert torch.allclose(after[index], before[index] - 0.5 * component * row, atol=1e-6), (after[index], before[index])
    assert not hasattr(plain.model.layers[0].input_layernorm, "_mhc_block_index"), plain.model.layers[0]


def test_the_edit_names_a_shared_mixer_instead_of_writing_it_for_two_blocks(tiny_model_and_tokenizer):
    """Writing the module that two blocks share applies the change twice, which is not the change the run read at
    either block alone (issue #200, review round 13). The collector names the sharing first: a module that ran
    twice in one forward cannot be read as the side that put one row (issue #144, issue #382)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1].mixer = model.model.layers[0].mixer
    try:
        mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    except ValueError as error:
        assert "ran 2 times in one forward" in str(error), error
    else:
        raise AssertionError("the shared mixer was read as the side that put one row")

    try:
        mhc.apply_block_input_edit(model, _row(4), {0: 0.5, 1: 0.5})
    except ValueError as error:
        assert "share one mixer module" in str(error), error
    else:
        raise AssertionError("the shared mixer was written for both blocks")
    assert model.model.layers[0].mixer.weight.abs().sum() > 0, model.model.layers[0].mixer.weight
