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
import threading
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

def test_a_tensor_injection_weight_the_block_carries_is_named_as_the_tensor(tiny_model_and_tokenizer):
    """A block can carry its injection weight as a Parameter or a tensor, not only as a module or a number. The run
    names what the block carries instead of reading it as nothing put, and it does not put several numbers as one
    number (issue #200, review round 18)."""
    model = TinyMHCModel(layers=1)
    model.model.layers[0].injection_weight = nn.Parameter(torch.tensor([1.0, 2.0]))
    entry = mhc.block_input_edit_targets(model)["by_block"][0]
    assert entry["injection"]["put_by"] == "injection_weight", entry
    assert entry["injection"]["weight"] is None, entry
    assert "as (2,) numbers" in entry["injection"]["read_as"], entry["injection"]["read_as"]
    assert entry["injection"]["same_as_the_weight_edit_on_the_sublayer"] is False, entry

    # A tensor that puts one number is read as that number.
    single = TinyMHCModel(layers=1)
    single.model.layers[0].injection_weight = torch.tensor(3.0)
    entry = mhc.block_input_edit_targets(single)["by_block"][0]
    assert entry["injection"]["weight"] == 3.0, entry
    assert "the number 3.0" in entry["injection"]["read_as"], entry["injection"]["read_as"]


def test_the_shape_description_names_the_embedding_row_the_record_puts(tiny_model_and_tokenizer):
    """A model that names an embedding module puts an embedding row before the block rows, so the row count the
    controls read as the rank is that row plus the blocks. The description is built from the rows the record puts,
    not from the block count alone (issue #66, issue #200, review round 18)."""
    model = TinyMHCModel(layers=2)
    read = mhc.collect_block_inputs(model, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer), _sets(),
                                    batch_size=2)
    blocks = len(read["rows_read_on"]) - 1
    assert blocks == 2, read["rows_read_on"]
    assert int(read["rows"].shape[0]) == blocks + 1, read["rows"]
    assert "the embedding row" in read["shape_read_as"], read["shape_read_as"]
    assert f"{blocks + 1} rows: the embedding row and the {blocks} rows the hook reached" in read["shape_read_as"], \
        read["shape_read_as"]

    # A model the run cannot name an embedding for puts no embedding row, and the description says so.
    no_embedding = TinyMHCModel(layers=1)
    no_embedding.embed = None
    read = mhc.collect_block_inputs(no_embedding, AutoTokenizer.from_pretrained(tiny_model_and_tokenizer),
                                    _sets(), batch_size=2)
    assert "no embedding module the run could read" in read["embedding_row_named_by"], read
    assert "not as a layer count plus an embedding row" in read["shape_read_as"], read["shape_read_as"]
    assert int(read["rows"].shape[0]) == 1, read["rows"]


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
    assert "read at the rounding of torch.float16" in str(observed["read_as"]), observed
    # The match is read at every position the block answered, so the record names the positions it read and the
    # one that put the worst (issue #200, review round 12, review round 31).
    assert observed["positions_read"] > 1, observed
    assert all(position is not None for position in observed["decided_by_position"]), observed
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

    # A model the run read no embedding module on, with no prompt walked, is the same empty reading: the record
    # names the part the run read nothing from instead of failing on a name the run only assigns when prompts were
    # walked (issue #200, review round 35, review round 41).
    no_embed = TinyMHCModel(layers=1)
    no_embed.embed = None
    read_empty = mhc.collect_block_inputs(no_embed, tokenizer, PromptSet("p", []), batch_size=2)
    assert read_empty["rows"].shape == (1, 0, 4), read_empty["rows"].shape
    assert read_empty["embedding_row_put"] is False, read_empty
    assert "no embedding module the run could read" in read_empty["embedding_row_named_by"], read_empty


def test_an_attribute_the_probe_created_is_put_back_to_the_state_the_run_read(tiny_model_and_tokenizer):
    """The run reads the state at the names each module carries before the probe. A forward that puts a new public
    attribute there put nothing before the probe, so the run puts back nothing and names the reading instead of
    leaving the probe's put on the model for the batches it walks after (issue #200, review round 40, review round
    41)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = CreatedAttributeBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward left nothing at the name, so the probe's put is named and put back to nothing. The
    # counter the run read before the probe is put back at its value (issue #200, review round 41).
    assert block.counter == 1, block.counter
    assert "created" not in block.__dict__, block.__dict__
    assert read["probe_state_put_back"]["read_as_no_state_before_the_probe"] == ["model.layers.0.created"], read
    assert read["probe_state_put_back"]["bindings_put_back"] == ["model.layers.0.counter"], read


class CreatedAttributeBlock(nn.Module):
    """The forward puts a new public attribute after the first answer, so the name is the state the probe put and
    not the state the collection left (issue #200, review round 40, review round 41)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.counter = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.counter += 1
        if self.counter > 1:
            self.created = True
        return x + self.input_layernorm(row).unsqueeze(-2)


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


def test_the_probe_scales_the_change_at_the_rounding_the_precision_puts(tiny_model_and_tokenizer):
    """A fixed-size change is smaller than the rounding a low precision puts on a wide row, so a path that does
    answer as the mean cannot be read as one and a genuine block is named as undecided. The run scales the change
    at the rounding it measures at that row, so the comparison can name the path (issue #204, issue #200, review
    round 7, review round 16)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    wide = TinyMHCModel(layers=1, streams=2, hidden=64)
    wide = wide.bfloat16()
    read = mhc.collect_block_inputs(wide, tokenizer, _sets(), batch_size=8)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["probe_can_name"] is True, probe
    # At every position the change is larger than five times the rounding measured there, which is what the
    # comparison needs (0.2 x signal >= rounding). At the fixed 0.1 the run put before this fix, this fixture put
    # rounding 0.8856866359710693 at the row against a change of signal 0.5188198089599609, so 0.2 x signal was
    # 0.1037639617919922 and the comparison could not name the path: a genuine mean was left undecided.
    parts = probe["read_at_each_batch"][0]["read_at_each_perturbation"]
    assert all(part["probe_can_name"] is True for part in parts), probe
    # At every change the run put, the comparison can name both sides: the signal is larger than five times the
    # rounding the run read at the row and at the answer.
    assert all(part["signal_named"] >= 5.0 * part["rounding_named"] for part in parts), parts
    assert all(part["signal_named"] >= 5.0 * part["answer_rounding_named"] for part in parts), parts
    assert min(part["signal_named"] for part in parts) > 1.0, probe
    assert probe["read_as_linear"] is True, probe
    entry = mhc.block_input_edit_targets(wide, record=read)["by_block"][0]
    assert entry["mean"]["projection_commutes_with_the_mean"] is True, entry
    assert mhc.apply_block_input_edit(wide, _row(64), {0: 0.5}, record=read)["written"] != [], read


def test_the_probe_costs_two_forwards_per_perturbation_per_batch_not_per_block(tiny_model_and_tokenizer):
    """The probe reads the same change on the module side and on the row-only side, so it costs two forwards per
    perturbation per batch the run walked. The change is put at every block the run can interpret at once, so the
    count does not grow with the block count: an 80-block model would otherwise pay eight forwards per batch per
    block (issue #200, review round 6, review round 8, review round 10, review round 13, review round 16)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    three = TinyMHCModel(layers=3)
    one = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(three, tokenizer, _sets(), batch_size=2)
    # Four perturbations, two sides each, at one batch: eight forwards for the whole batch, not eight per block.
    assert read["probe_forwards_read"] == 8, read["probe_forwards_read"]
    single = mhc.collect_block_inputs(one, tokenizer, _sets(), batch_size=2)
    assert single["probe_forwards_read"] == 8, single["probe_forwards_read"]
    assert all(entry["path_read_at_the_probe"]["perturbations_read"] == 4 for entry in read["mixing_named_by"]), read
    assert all(entry["path_read_at_the_probe"]["batches_read"] == 1 for entry in read["mixing_named_by"]), read
    assert all(entry["path_read_at_the_probe"]["probe_forwards_read"] == 8 for entry in read["mixing_named_by"]), read
    assert "change is put at every block" in read["probe_named_by"], read["probe_named_by"]
    assert all(entry["mean"]["projection_commutes_with_the_mean"] is True for entry in read["mixing_named_by"]), read

    no_probe = mhc.collect_block_inputs(three, tokenizer, _sets(), batch_size=2, probe=False)
    assert no_probe["probe_forwards_read"] == 0, no_probe["probe_forwards_read"]
    assert all(entry["path_read_at_the_probe"] is None for entry in no_probe["mixing_named_by"]), no_probe
    assert all(entry["mean"]["projection_commutes_with_the_mean"] is None for entry in no_probe["mixing_named_by"]), \
        no_probe
    assert mhc.apply_block_input_edit(three, _row(4), {0: 0.5}, record=no_probe)["written"] == [], no_probe


def test_a_block_that_answers_as_the_mean_after_a_block_it_could_not_read_is_left_undecided(
        tiny_model_and_tokenizer):
    """The change is put at every block at once, so a difference at a later block can have come through the path of
    a block the run walked before it. A block is read as its own path only when every block before it answered as
    the mean at the same positions; here the first block does not, so the second is named as undecided even though
    its own numbers cannot be told apart from the mean (issue #200, review round 16)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[0] = NonlinearPathBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    first = read["mixing_named_by"][0]["path_read_at_the_probe"]
    second = read["mixing_named_by"][1]["path_read_at_the_probe"]
    assert first["read_as_linear"] is False and first["decided_by_earlier_block"] is None, first
    assert second["established_for_this_block_only"] is False, second
    assert second["decided_by_earlier_block"] == ["0"], second
    assert "walked before" in second["read_as"], second["read_as"]
    assert all(entry["mean"]["projection_commutes_with_the_mean"] is None for entry in read["mixing_named_by"]), read
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5, 1: 0.5}, record=read)["written"] == [], read
    # The blocks the run read at once are read by one pair per perturbation: eight forwards for the batch, not
    # eight per block.
    assert read["probe_forwards_read"] == 8, read["probe_forwards_read"]
    assert all(entry["path_read_at_the_probe"]["probe_forwards_read"] == 8 for entry in read["mixing_named_by"]), read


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


class QuietPathBlock(nn.Module):
    """A block whose row the run cannot read as the mean, but whose answer the two sides put the same: the row is
    not written back into its streams, so nothing reaches the blocks after it (issue #200, review round 17)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = torch.tanh(self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2) * 0.0


class NoAnswerBlock(nn.Module):
    """A block whose row the run can read, but whose answer puts no token position, so the probe cannot compare the
    block's answer at all (issue #200, review round 17)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        # The answer puts no token position, so the probe has nothing to compare at this block.
        return self.input_layernorm(row)[0]


def test_a_block_the_run_could_not_read_still_decides_the_blocks_after_it(tiny_model_and_tokenizer):
    """A block the probe could not read as the mean puts its answer into the input of the blocks after it, so a
    later reading that passes is not read as that later block's own path. A block whose answer the two sides put
    the same put nothing, so the later reading is read as the later block's own (issue #200, review round 17)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[0] = QuietPathBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    first = read["mixing_named_by"][0]["path_read_at_the_probe"]
    second = read["mixing_named_by"][1]["path_read_at_the_probe"]
    assert first["read_as_linear"] is False, first
    assert first["propagated_nothing"] is True, first
    assert second["established_for_this_block_only"] is True, second
    assert second["decided_by_earlier_block"] == ["0"], second
    assert second["read_by_earlier_blocks_that_put_nothing"] == ["0"], second
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5, 1: 0.5}, record=read)
    assert [entry["block"] for entry in got["written"]] == ["model.layers.1.input_layernorm"], got

    # An answer the probe cannot read puts no comparison at that block, so the record names nothing there instead
    # of failing on the empty comparison, and the block is left undecided.
    other = TinyMHCModel(layers=1)
    other.model.layers[0] = NoAnswerBlock(2, 4)
    read = mhc.collect_block_inputs(other, tokenizer, _sets(), batch_size=2)
    first = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert first["answer_rounding_named"] is None, first
    assert first["propagated_nothing"] is None, first
    assert first["norm_is_the_only_consumer_read_as"] is None, first
    assert "could not be read at some position" in first["read_as"], first
    assert mhc.apply_block_input_edit(other, _row(4), {0: 0.5}, record=read)["written"] == [], read

    # A block the probe put no change on cannot move a later block's row, so a later reading is read as the later
    # block's own: the run names the block it could not interpret as putting nothing (issue #200, review round 17).
    quiet = TinyMHCModel(layers=2)
    quiet.model.layers[1] = NoAnswerBlock(2, 4)
    read = mhc.collect_block_inputs(quiet, tokenizer, _sets(), batch_size=2)
    first = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert first["established_for_this_block_only"] is True, first
    assert first["read_by_earlier_blocks_that_put_nothing"] == [], first


def test_a_requested_block_that_could_not_be_written_is_not_read_as_written(tiny_model_and_tokenizer):
    """A block whose equivalence the record can name but whose module the edit cannot write is not read as the
    intervention the edit made, so the aggregate names nothing (issue #200, review round 8)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = WidthOnlyBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = mhc.block_input_edit_targets(model, record=read)["by_block"][0]
    # The module answers with its own forward, so the run cannot read the projection as writing the output the
    # norm sees: the equality the probe read at the sampled forwards does not say the rank-1 change on the weight
    # produces the output (issue #200, review round 27).
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "answers with ModuleWithWidth's own forward" in entry["mean"]["read_as"], entry
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got

    # The module the edit cannot write is still named as the block the run asked for, and the aggregate names the
    # intervention as not made (issue #200, review round 8).
    assert got["unwritten_requested_blocks"] == ["model.layers.0.input_layernorm"], got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got

    # A block whose equivalence the record can name, and whose module the edit writes, is read as the intervention
    # the edit made: the run names the module it read as `nn.Linear` at the forward.
    named = TinyMHCModel(layers=1)
    read_named = mhc.collect_block_inputs(named, tokenizer, _sets(), batch_size=2)
    assert read_named["mixing_named_by"][0]["mean"]["projection_commutes_with_the_mean"] is True, read_named
    assert mhc.apply_block_input_edit(named, _row(4), {0: 0.5}, record=read_named)["written"], read_named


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


def test_a_row_that_carries_the_wrong_width_is_read_before_any_weight_is_written(tiny_model_and_tokenizer):
    """A row that carries no norm is read before any weight is written. A row that carries a norm but the wrong
    width is read at the same point: the projection cannot be read as writing it, and a call that raises at a
    later block would leave the earlier block already mutated (issue #97, issue #200, review round 10, review round
    19)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    wrong = torch.zeros((2, 8), dtype=torch.float64)
    wrong[0, 0] = 1.0
    before = [block.mixer.weight.clone() for block in model.model.layers]
    try:
        mhc.apply_block_input_edit(model, wrong, {0: 0.5, 1: 0.5}, record=read)
        raise AssertionError("the run should raise on the row that carries no width the projection can read")
    except ValueError as error:
        assert "puts 8 numbers, not the 4" in str(error), error
        assert "no block was written here" in str(error), error
    assert torch.equal(model.model.layers[0].mixer.weight, before[0]), model.model.layers[0].mixer.weight
    assert torch.equal(model.model.layers[1].mixer.weight, before[1]), model.model.layers[1].mixer.weight
    # The record does not name a partial edit: nothing was written, so no block answers as the intervention the
    # hook makes.
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5, 1: 0.5}, record=read)
    assert len(got["written"]) == 2, got


def test_the_probe_reads_the_path_at_every_position_the_edit_reaches(tiny_model_and_tokenizer):
    """The weight edit writes the module's output at every token position, and the hook projects at every position
    it is handed, so the equivalence is not named from the final token alone. A block whose path answers as the
    mean at the final position and differently at an earlier one is left undecided (issue #200, review round 12)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = PositionDependentPathBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer,
                                    PromptSet("p", ["the item the run read with more tokens than the first"]),
                                    batch_size=2, keep_positions=True)
    entry = read["mixing_named_by"][0]
    # The observation reads the row at every position the block answered, not at the final token alone: at the
    # position the collector put in `rows` the sampled values answer as the mean, and at the positions before it
    # the term the projection cannot write puts other numbers, so the block is not read as a mean there (issue
    # #200, review round 12, review round 31).
    observed = entry["observed_at_the_forward"]
    assert observed["matched"] is False and observed["all_one"] is False, observed
    assert observed["positions_read"] > 1, observed
    assert "the row is the mean at the position the collector read, but not at positions" in observed["read_as"], \
        observed
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "the row the norm was handed is not a mean of the outputs this module put" in entry["mean"]["read_as"], entry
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
    # The aggregate names the worst, and the position that put it is named, so which position decided the reading
    # does not disappear into the aggregate (issue #200, review round 12, review round 19).
    for part in parts:
        decided = part["decided_by_position"]
        assert decided is not None and decided["position"] != last["position"], part
        assert all(not value["transmits_the_change"] for value in part["read_at_each_position"]
                   if value["position"] == decided["position"]), part
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"] == [], read

    # Without the caller naming the detail, the record keeps the aggregate and the position that decided it, not a
    # dict per position: a run on a long prompt set does not hold one object per position per item per
    # perturbation per block (issue #200, review round 19).
    kept_small = mhc.collect_block_inputs(model, tokenizer,
                                          PromptSet("p", ["the item the run read with more tokens than the first"]),
                                          batch_size=2)
    parts = kept_small["mixing_named_by"][0]["path_read_at_the_probe"]["read_at_each_batch"][0][
        "read_at_each_perturbation"]
    assert all(part["read_at_each_position"] is None for part in parts), parts
    assert all(part["positions_read"] > 1 for part in parts), parts
def test_the_probe_keeps_no_activation_for_the_batches_it_already_walked(tiny_model_and_tokenizer):
    """The probe reads the path at the batch whose output it is reading, so nothing is held for the batches the
    run walked before it: the record keeps the numbers it read, not the activations behind them (issue #200,
    review round 12, review round 14)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    read = mhc.collect_block_inputs(model, tokenizer,
                                    PromptSet("p", ["the item the run read with more tokens than the first",
                                                    "the second item the run read at another batch"]), batch_size=1,
                                    keep_positions=True)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["batches_read"] == 2, probe
    # Two batches, four changes, two sides each.
    assert read["probe_forwards_read"] == 16, read["probe_forwards_read"]
    # Nothing in the record is a tensor: the probe put numbers, not the activations it ran on.
    kept = [value for batch in probe["read_at_each_batch"] for part in batch["read_at_each_perturbation"]
            for position in part["read_at_each_position"] for value in position.values()]
    assert all(not isinstance(value, torch.Tensor) for value in kept), kept
    assert "at the batch whose output the probe reads" in read["probe_named_by"], read["probe_named_by"]
    no_probe = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    assert no_probe["probe_forwards_read"] == 0, no_probe
    assert all(entry["path_read_at_the_probe"] is None for entry in no_probe["mixing_named_by"]), no_probe
    assert "the mode the caller put" in no_probe["probe_named_by"], no_probe["probe_named_by"]


class StochasticPathBlock(nn.Module):
    """A block that puts a random mask on its input before the mixer, so two forwards answer differently while
    the path from the module to the mean is the mean itself (issue #200, review round 14)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.dropout = nn.Dropout(0.5)
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(self.dropout(x).flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_probe_reads_the_pair_at_the_mode_the_caller_put_with_the_same_draw(tiny_model_and_tokenizer):
    """The two sides of a comparison have to answer the same forward: a model left in training mode can put a
    different mask on each call, and then a path that is the mean is read as not transmitting the change. The probe
    reads the pair at the mode the caller put, with the same random state put before each side, and puts the
    caller's state back after it: an equivalence read at another mode than the run uses the model in cannot
    authorize the edit the model carries (issue #200, review round 14, review round 20)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = StochasticPathBlock(2, 4)
    model.train()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    probe = read["mixing_named_by"][0]["path_read_at_the_probe"]
    assert probe["read_as_linear"] is True, probe
    assert model.training is True, model
    assert read["probe_read_at_mode"] == "training", read
    assert "the mode the caller put on the model when the run collected: training" in read["probe_read_at_mode_named_by"], read
    assert "at the mode the caller put" in probe["linearity_read_as"], probe
    # The probe puts back the state the collection forward left, so the forwards it ran do not shift the run's
    # randomness: the same seed and the same prompts leave the same state after a run that read the pair as after
    # a run that read no path (issue #200, review round 21).
    torch.manual_seed(11)
    mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    after_collection = torch.get_rng_state()
    torch.manual_seed(11)
    mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert torch.equal(torch.get_rng_state(), after_collection), (torch.get_rng_state(), after_collection)
    # Without eval mode, the two sides answer different forwards and the pair is not read as the same change.
    seen: list[torch.Tensor] = []
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(
        lambda module, args: seen.append(args[0][0].double()))
    torch.manual_seed(3)
    for _ in range(4):
        model(torch.tensor([[1, 2]]))
    handle.remove()
    # The same input answered different rows at the forwards, so the pair could not be read as the same change.
    assert len({tuple(map(tuple, row.tolist())) for row in seen}) > 1, seen
    model.eval()
    seen.clear()
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(
        lambda module, args: seen.append(args[0][0].double()))
    model(torch.tensor([[1, 2]]))
    model.eval()
    model(torch.tensor([[1, 2]]))
    handle.remove()
    assert torch.allclose(seen[0], seen[1], atol=1e-9), seen
    model.train()

def test_the_probe_does_not_move_the_modules_the_caller_put_in_another_mode(tiny_model_and_tokenizer):
    """A model can carry mixed modes: a model in training mode with a module the caller set to eval. The probe reads
    the pair at each module's own mode, so it does not change the model for the batches the run collects after it,
    and it answers the same draw on both sides from the state it puts before each side (issue #200, review round
    14, review round 15, review round 20)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[0] = StochasticPathBlock(2, 4)
    model.model.layers[1] = StochasticPathBlock(2, 4)
    model.train()
    model.model.layers[0].dropout.eval()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert model.training is True, model
    assert model.model.layers[0].dropout.training is False, model.model.layers[0]
    assert model.model.layers[1].dropout.training is True, model.model.layers[1]
    # The module the caller left in training mode still answers differently at two forwards, so the probe did not
    # put the whole model into one mode for the run.
    seen: list[torch.Tensor] = []
    handle = model.model.layers[1].input_layernorm.register_forward_pre_hook(
        lambda module, args: seen.append(args[0][0].double()))
    torch.manual_seed(5)
    for _ in range(4):
        model(torch.tensor([[1, 2]]))
    handle.remove()
    assert len({tuple(map(tuple, row.tolist())) for row in seen}) > 1, seen
    # The module the caller set to eval answers the same row at every forward.
    seen.clear()
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(
        lambda module, args: seen.append(args[0][0].double()))
    for _ in range(3):
        model(torch.tensor([[1, 2]]))
    handle.remove()
    assert all(torch.allclose(row, seen[0], atol=1e-9) for row in seen), seen
    # The pair is read at each module's own mode with the same state put before each side, so the training module
    # answers the same draw on both sides and the equivalence is still named.
    for entry in read["mixing_named_by"]:
        assert entry["path_read_at_the_probe"]["read_as_linear"] is True, entry
    assert read["probe_read_at_mode"] == "training", read


class StatefulPathBlock(nn.Module):
    """A block whose path is the mean, but whose forward updates the running statistics a normalization module
    keeps, so a probe forward that is not put back changes the model for the batches the run walks after it
    (issue #200, review round 21)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.norm_with_state = nn.BatchNorm1d(hidden)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        # The module updates its running statistics on the rows it is handed, so the run reads the state the
        # forward put, and the row the norm is handed is the one the hook reads (issue #200, review round 21).
        row = self.norm_with_state(row.reshape(-1, self.hidden)).reshape(row.shape)
        return x + self.input_layernorm(row).unsqueeze(-2)


def buffers_of(holder):
    """The buffers each module in the block carries, read as the state a forward can update (issue #200, review
    round 21)."""
    return [(module, name, value) for module in holder.modules() for name, value in module._buffers.items()
            if isinstance(value, torch.Tensor)]


class FailingProbeBlock(nn.Module):
    """A block whose first forward the run walks answers and whose next forward raises, as a probe forward that
    runs out of memory does (issue #200, review round 22)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.norm_with_state = nn.BatchNorm1d(hidden)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.forwards = 0

    def forward(self, x):
        self.forwards += 1
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        row = self.norm_with_state(row.reshape(-1, self.hidden)).reshape(row.shape)
        if self.forwards == 2:
            raise RuntimeError("the probe forward ran out of memory")
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_failed_probe_forward_put_back_the_state_the_collection_left(tiny_model_and_tokenizer):
    """A forward that raises leaves the hooks removed, but the model can carry the buffer the failed probe moved
    and the caller's RNG can stay at the probe's state. The state the collection left is put back in a finally, so
    a failed collection does not silently change what the model does after it (issue #200, review round 22)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = _sets()

    def build():
        model = TinyMHCModel(layers=1)
        block = FailingProbeBlock(2, 4)
        model.model.layers[0] = block
        model.train()
        return model, block

    model, block = build()
    torch.manual_seed(8)
    try:
        mhc.collect_block_inputs(model, tokenizer, prompts, batch_size=2)
        raise AssertionError("the run should raise on the forward that failed")
    except RuntimeError as error:
        assert "ran out of memory" in str(error), error
    state_after_failure = torch.get_rng_state()
    buffers_after_failure = {(name, tuple(value.shape)): value.clone() for module, name, value in buffers_of(block)}

    # A run that read no path is the same collection forward, so the failing run carries the state it left.
    same, other_block = build()
    torch.manual_seed(8)
    mhc.collect_block_inputs(same, tokenizer, prompts, batch_size=2, probe=False)
    assert torch.equal(state_after_failure, torch.get_rng_state()), (state_after_failure, torch.get_rng_state())
    other_buffers = {(name, tuple(value.shape)): value for module, name, value in buffers_of(other_block)}
    # The record names the put-back as the reading it put, not only as a code path: a run that read the pair names
    # that a failed forward does not leave the model carrying the probe's buffer.
    # A block that answers every forward is read here: the record names the put-back as the reading it put, not
    # only as a code path.
    answered = StatefulPathBlock(2, 4)
    answered_model = TinyMHCModel(layers=1)
    answered_model.model.layers[0] = answered
    answered_model.train()
    read = mhc.collect_block_inputs(answered_model, tokenizer, prompts, batch_size=2)
    assert "also when a forward fails" in read["probe_named_by"], read["probe_named_by"]
    assert "does not leave the model carrying a buffer the failed probe moved" in read["probe_named_by"], \
        read["probe_named_by"]
    # The run read the pair at nine forwards for one batch (the collection forward and eight probe forwards).
    assert read["probe_forwards_read"] == 8, read["probe_forwards_read"]
    assert len(other_buffers) == len(buffers_after_failure) and all(
        torch.allclose(buffers_after_failure[key], other_buffers[key]) for key in buffers_after_failure), \
        (buffers_after_failure, other_buffers)


def test_the_probe_put_the_states_for_each_device_the_host_carries(tiny_model_and_tokenizer):
    """On a CUDA host the probe read the device state from a name the probe did not carry, so a probed mixer
    raised instead of answering the same draw on the side the forward ran on (issue #200, review round 22). This
    machine carries no CUDA device, so the reading is fixed with stubs that record the states the run put."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    puts: list[list[bytes]] = []
    available, get_all, set_all = torch.cuda.is_available, torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all
    torch.cuda.is_available = lambda: True
    torch.cuda.get_rng_state_all = lambda: [torch.get_rng_state()]
    torch.cuda.set_rng_state_all = lambda states: puts.append([bytes(state) for state in states])
    try:
        model = TinyMHCModel(layers=1)
        model.model.layers[0] = StochasticPathBlock(2, 4)
        model.train()
        read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    finally:
        torch.cuda.is_available, torch.cuda.get_rng_state_all, torch.cuda.set_rng_state_all = (available, get_all,
                                                                                               set_all)
    # Each side of a pair is put at the same state, for every device the host names, and the state the collection
    # left is put back after the batch's probe: one put per forward, and one put back.
    assert len(puts) == read["probe_forwards_read"] + 1, (len(puts), read["probe_forwards_read"])
    assert all(put == puts[0] for put in puts), puts
    assert all(len(put) == 1 for put in puts), puts

def test_the_probe_put_back_the_buffers_the_collection_left(tiny_model_and_tokenizer):
    """A forward that updates running statistics changes the model, so a probe that runs extra forwards on the live
    model can leave the state the collection did not read. The probe puts the state the collection left back after
    its own pair, so the model carries the collection's reading, not the probe's (issue #200, review round 21)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    block = StatefulPathBlock(2, 4)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = block
    model.train()
    start = [(module, name, value.clone()) for module, name, value in buffers_of(block)]

    # The forward updates the buffer object in place, so the state is put back as a copy: the reading the test
    # keeps must not be the object the run mutates (issue #200, review round 21).
    torch.manual_seed(4)
    for module, name, value in start:
        module._buffers[name] = value.clone()
    no_probe = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    after_collection = {(id(module), name): value.clone() for module, name, value in buffers_of(block)}
    for module, name, value in start:
        module._buffers[name] = value.clone()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    kept = {(id(module), name): value for module, name, value in buffers_of(block)}
    assert len(kept) == len(after_collection) and all(torch.allclose(kept[key], after_collection[key])
                                                       for key in kept), (kept, after_collection)
    # The collection forward itself moved the running statistics, so the reading is not "the buffers did not
    # change": the probe put back what the collection left.
    assert any(not torch.allclose(value, start_value) for (module, name, value), (_, _, start_value) in
              zip(buffers_of(block), start)), buffers_of(block)
    # The probe read its own draws from the state the collection left, so the record names the state it put back.
    assert "the same buffers the collection left" in read["probe_named_by"], read["probe_named_by"]


def test_the_probe_does_not_shift_the_random_sequence_the_collection_walks(tiny_model_and_tokenizer):
    """The probe puts the same draw at each side of a pair, and the state the collection left is put back after the
    batch's probe, so the next batch continues from where the collection forward left it instead of reusing the
    draw the run started with (issue #200, review round 21)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("p", ["the item the run read at the first batch",
                              "the second item the run read at another batch"])
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = StochasticPathBlock(2, 4)
    model.train()
    torch.manual_seed(6)
    read = mhc.collect_block_inputs(model, tokenizer, prompts, batch_size=1)
    with_probe = read["rows"].clone()
    model2 = TinyMHCModel(layers=1)
    model2.model.layers[0] = StochasticPathBlock(2, 4)
    model2.train()
    torch.manual_seed(6)
    no_probe = mhc.collect_block_inputs(model2, tokenizer, prompts, batch_size=1, probe=False)
    # The first batch answers the same draw, and the second batch continues from the state the first collection
    # forward left, so the rows the run read match.
    no_probe_rows = no_probe["rows"]
    assert torch.allclose(with_probe[0], no_probe_rows[0], atol=1e-9), (with_probe[0], no_probe_rows[0])
    assert torch.allclose(with_probe[1], no_probe_rows[1], atol=1e-9), (with_probe[1], no_probe_rows[1])
    assert "the batches the run walks later continue from where the collection forward left them" in \
        read["probe_named_by"], read["probe_named_by"]


def test_a_record_put_at_a_module_mode_this_call_changes_is_left_undecided(tiny_model_and_tokenizer):
    """A model can carry mixed modes. Changing one module's mode after the run collected leaves `model.training`
    as it was, so the record has to name the mode each module was read at and refuse the equivalence when this
    call runs that module at another mode (issue #200, review round 20, review round 21)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = StochasticPathBlock(2, 4)
    model.train()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["mixer_mode_read_at"] == "training" and entry["norm_mode_read_at"] == "training", entry
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"], read

    model.model.layers[0].mixer.eval()
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the mixer module at training mode and this call runs it at eval mode" in \
        got["left_unwritten"][0]["mean"]["record_named_by"], got

    model2 = TinyMHCModel(layers=1)
    model2.model.layers[0] = StochasticPathBlock(2, 4)
    model2.train()
    read = mhc.collect_block_inputs(model2, tokenizer, _sets(), batch_size=2)
    model2.model.layers[0].input_layernorm.eval()
    got = mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the norm module at training mode and this call runs it at eval mode" in \
        got["left_unwritten"][0]["mean"]["record_named_by"], got


def test_a_record_put_at_one_mode_does_not_authorize_a_write_at_another(tiny_model_and_tokenizer):
    """A path that answers the mean at the mode the run read it at can behave differently at another mode, so a
    record put at eval does not authorize a write made while the model is in training mode, and the other way round
    (issue #200, review round 14, review round 20)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = StochasticPathBlock(2, 4)
    model.eval()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["probe_read_at_mode"] == "eval", read
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"], read
    model.train()
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the path at eval mode" in got["left_unwritten"][0]["mean"]["record_named_by"], got

    other = TinyMHCModel(layers=1)
    other.model.layers[0] = StochasticPathBlock(2, 4)
    other.train()
    read = mhc.collect_block_inputs(other, tokenizer, _sets(), batch_size=2)
    assert read["probe_read_at_mode"] == "training", read
    other.eval()
    got = mhc.apply_block_input_edit(other, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the path at training mode" in got["left_unwritten"][0]["mean"]["record_named_by"], got


class MixingPathGateBlock(nn.Module):
    """A block whose mixing path carries a module the record did not name before: a gate between its mixer and the
    mean, which is neither the mixer nor the input norm (issue #200, review round 21, review round 23)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.stream_gate = nn.Dropout(0.5)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = self.stream_gate(contributions.mean(dim=-2))
        return x + self.input_layernorm(row).unsqueeze(-2)


class AnswerPathGateBlock(nn.Module):
    """The same gate put after the input norm, so the path still answers as the mean at the draw the probe puts,
    and a call at the mode the record read can write (issue #200, review round 23)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.stream_gate = nn.Dropout(0.5)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        out = self.stream_gate(self.o_proj(self.input_layernorm(row)))
        return x + out.unsqueeze(-2)


def test_the_record_names_the_mode_of_every_module_on_the_path_it_read(tiny_model_and_tokenizer):
    """A module between the mixer and the block's answer can behave differently at another mode, so a record that
    names only the model, the mixer and the input norm can authorize a write from a path this call no longer reads
    the same way (issue #200, review round 21, review round 23)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = MixingPathGateBlock(2, 4)
    model.train()
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    modes = {name: mode for name, module, mode in entry["path_modes_read_at"]}
    assert modes.get("stream_gate") == "training", entry

    model.model.layers[0].stream_gate.eval()
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the block's stream_gate at training mode and this call runs it at eval mode" in \
        got["left_unwritten"][0]["mean"]["record_named_by"], got

    # The module the record read is part of the path it read: a different module put at the same name is not that
    # path either (issue #200, review round 12, review round 23).
    model.model.layers[0].stream_gate = nn.Dropout(0.5)
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "read the block's stream_gate as another module" in got["left_unwritten"][0]["mean"]["record_named_by"], got

    # A path that answers as the mean at the mode the record read can write there, so the refusal below is read as
    # the mode the record named and not as the path's own answer.
    model2 = TinyMHCModel(layers=1)
    model2.model.layers[0] = AnswerPathGateBlock(2, 4)
    model2.train()
    read2 = mhc.collect_block_inputs(model2, tokenizer, _sets(), batch_size=2)
    entry2 = read2["mixing_named_by"][0]
    assert {name: mode for name, module, mode in entry2["path_modes_read_at"]}.get("stream_gate") == "training", entry2
    assert entry2["path_read_at_the_probe"]["read_as_linear"] is True, entry2
    # The mode the path was read at is named before the numbers it read, so this refusal is read as the gate's
    # mode and not as a write that moved the path.
    model2.model.layers[0].stream_gate.eval()
    got2 = mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read2)
    assert got2["written"] == [], got2
    assert "read the block's stream_gate at training mode and this call runs it at eval mode" in \
        got2["left_unwritten"][0]["mean"]["record_named_by"], got2

    model2.model.layers[0].stream_gate.train()
    assert mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read2)["written"], read2


class PerTokenStackedBlock(nn.Module):
    """A block whose mixer hands each token the streams stacked as a block, not the streams as one row (issue #200,
    review round 23)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        # The mixer answers each stream's row, so the block it hands is the streams stacked per token (issue #200,
        # review round 23).
        self.mixer = nn.Linear(hidden, hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        contributions = self.mixer(x)
        row = contributions.mean(dim=-2)
        out = self.o_proj(self.input_layernorm(row))
        return x + out.unsqueeze(-2)


class StackedStreamModel(TinyMHCModel):
    """A model that hands each block the streams as a block per token position, so the mixer's output carries the
    token dimension the collector reads (issue #200, review round 23)."""

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        start = self.embed(input_ids)
        x = start.unsqueeze(2) * torch.ones(1, 1, self.config.num_residual_streams, 1, dtype=start.dtype)
        for block in self.model.layers:
            x = block(x)
        return x.mean(dim=-2)


def test_the_probe_shifts_a_mixer_that_hands_each_token_a_block_of_streams(tiny_model_and_tokenizer):
    """The change the probe puts is defined per stream. A mixer that hands each token the streams stacked as a
    block cannot be shifted with a flat vector: the flat add raises on the shape instead of reading the path, so
    the change is read at the shape the module hands each token and kept at every position (issue #200, review
    round 5, review round 23)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = StackedStreamModel(layers=1)
    model.model.layers[0] = PerTokenStackedBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer,
                                    PromptSet("p", ["the item the run read at more than one position"]),
                                    batch_size=2)
    entry = read["mixing_named_by"][0]
    probe = entry["path_read_at_the_probe"]
    assert probe["positions_read"] > 1, probe
    assert probe["read_as_linear"] is True, probe
    parts = probe["read_at_each_batch"][0]["read_at_each_perturbation"]
    assert all(part["transmits_the_change"] is True for part in parts), parts
    # The row the norm was handed is read at the final position, and the block's answer is read at every position
    # the change reaches, so the shape the module put is kept.
    assert read["rows"].shape == (2, 1, 4), read["rows"].shape


def test_the_probe_put_back_the_buffers_at_the_objects_the_model_aliases(tiny_model_and_tokenizer):
    """A model can hold the same buffer under another name, or hold a reference to the buffer object itself.
    Putting the contents back with a new tensor replaces that object, so the model carries a buffer the probe put
    in the place of the one it read (issue #200, review round 21, review round 24)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    block = StatefulPathBlock(2, 4)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = block
    model.train()
    aliased = nn.BatchNorm1d(4)
    aliased._buffers["running_mean"] = block.norm_with_state._buffers["running_mean"]
    held = block.norm_with_state._buffers["running_mean"]
    start = {(module, name): value.clone() for module, name, value in buffers_of(block)}

    # The state is put back in place here so the test reads the object the model carries, not a clone this file
    # assigned before the run (issue #200, review round 24).
    for (module, name), value in start.items():
        module._buffers[name].copy_(value)
    mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    after_collection = block.norm_with_state._buffers["running_mean"].clone()

    for (module, name), value in start.items():
        module._buffers[name].copy_(value)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert block.norm_with_state._buffers["running_mean"] is held, block.norm_with_state._buffers
    assert aliased._buffers["running_mean"] is held, aliased._buffers
    # The contents are the reading the collection left, so the object is kept and the value is put back.
    assert torch.allclose(held, after_collection), (held, after_collection)
    assert "the buffer objects the modules carry" in read["probe_named_by"], read["probe_named_by"]


def test_the_perturbation_count_is_read_from_the_block_the_record_names(tiny_model_and_tokenizer):
    """A block the run could not probe puts no readings, and that is not read as the block it did probe having put
    none: the count names the readings the record carries for that block (issue #200, review round 24)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1] = OddWidthBlock(2, 4, 3)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    probed = read["mixing_named_by"][0]["path_read_at_the_probe"]
    skipped = read["mixing_named_by"][1]["path_read_at_the_probe"]
    assert skipped["read_as_linear"] is False, skipped
    assert "could not be read as the streams stacked at the items the run collected" in skipped["read_as"], skipped
    assert probed["perturbations_read"] == 4, probed
    assert probed["batches_read"] == 1, probed
    assert probed["read_as_linear"] is True, probed
    # The block the run could not probe names no count at all: it is named as undecided, and the probed block's
    # count is read from its own readings, not from the empty list the skipped block left.
    assert "perturbations_read" not in skipped, skipped
    assert any(part["perturbation"] in {"all_positive", "mixed_sign", "doubled", "sign_flip"}
               for batch in probed["read_at_each_batch"] for part in batch["read_at_each_perturbation"]), probed


class OffsetLinear(nn.Linear):
    """A module that puts a buffer into its own answer, so the buffer is one of the numbers the run read at the
    forward. The row the norm is handed is still the mean of the outputs this module put (issue #200, review round
    25)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features)
        self.register_buffer("offset", torch.zeros(out_features))

    def forward(self, x):
        return super().forward(x) + self.offset


class NothingBufferLinear(nn.Module):
    """A mixer that carries a registered buffer put as nothing. A module can hold a `None` buffer as valid state,
    so the record names it as nothing instead of reading a version from it (issue #200, review round 26)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.register_buffer("shift", None)

    def forward(self, x):
        return x @ self.weight + (self.shift if self.shift is not None else 0) + self.bias


class PathTensorBlock(nn.Module):
    """A block whose path carries the tensors the run read: a parameter and a buffer the mixer uses inside its own
    forward, so the same modules at the same modes can put different numbers after the collection (issue #200,
    review round 25)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = OffsetLinear(streams * hidden, streams * hidden)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_path_tensor_moved_in_place_after_collection_does_not_authorize_the_write(tiny_model_and_tokenizer):
    """A path is not only its module names and their modes: the numbers it was read at are the tensors the run
    walked. Moving a parameter or a buffer in place after the collection leaves the same modules at the same modes
    on different numbers, so the record cannot authorize the write from the reading it put (issue #200, review
    round 25)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    block = PathTensorBlock(2, 4)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    versions = {name: (params, buffers) for name, module, params, buffers in entry["path_state_read_at"]}
    assert "bias" in versions["mixer"][0] and "offset" in versions["mixer"][1], entry

    # The buffer the mixer puts into its own answer is one of the numbers the run read.
    with torch.no_grad():
        block.mixer.offset.copy_(torch.arange(8, dtype=torch.float32) * 0.1)
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    offset_read = versions["mixer"][1]["offset"][1]
    assert f"the block's mixer buffer offset at version {offset_read} and this call carries it at version " \
        f"{int(block.mixer.offset._version)}" in got["left_unwritten"][0]["mean"]["record_named_by"], got

    # The parameter the run read is part of the same path.
    with torch.no_grad():
        block.mixer.bias.copy_(torch.arange(8, dtype=torch.float32) * 0.2)
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    bias_read = versions["mixer"][0]["bias"][1]
    assert f"the block's mixer parameter bias at version {bias_read} and this call carries it at version " \
        f"{int(block.mixer.bias._version)}" in got["left_unwritten"][0]["mean"]["record_named_by"], got

    # A tensor put in at the same name is another tensor, even when its counter reads the same as the one the run
    # read: the counter belongs to the tensor, not to the name (issue #200, review round 26).
    same_version = nn.Parameter(torch.zeros(8))
    with torch.no_grad():
        for _ in range(bias_read):
            same_version.copy_(same_version)
    assert int(same_version._version) == bias_read, same_version._version
    block.mixer.bias = same_version
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert ("the run read the block's mixer parameter bias as another parameter, and this call carries a tensor "
            "at that name") in got["left_unwritten"][0]["mean"]["record_named_by"], got

    # A buffer the module put as nothing is named as nothing, and a tensor put in its place is not the reading the
    # record carries (issue #200, review round 26).
    quiet = NothingBufferLinear(8, 8)
    block2 = PathTensorBlock(2, 4)
    block2.mixer = quiet
    model2 = TinyMHCModel(layers=1)
    model2.model.layers[0] = block2
    read2 = mhc.collect_block_inputs(model2, tokenizer, _sets(), batch_size=2)
    entry2 = read2["mixing_named_by"][0]
    versions2 = {name: (params, buffers) for name, module, params, buffers in entry2["path_state_read_at"]}
    assert versions2["mixer"][1]["shift"][1] is None, versions2
    with torch.no_grad():
        quiet.shift = torch.zeros(4)
    got2 = mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read2)
    assert got2["written"] == [], got2
    assert "the run read the block's mixer buffer shift as nothing, and this call carries a tensor at that name" in \
        got2["left_unwritten"][0]["mean"]["record_named_by"], got2


def test_numbers_the_edit_does_not_write_are_not_read_as_the_projection(tiny_model_and_tokenizer):
    """The edit writes the rows of the weight the module answers with, and its bias. A module that puts other
    numbers into its own answer is not read as the same intervention: the projection reaches the output through
    the weight alone, and the numbers the edit does not write stay in the row the norm was handed, so a probe that
    passed at the points it read does not name the edit as writing the whole output the norm sees (issue #200,
    review round 26)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = PathTensorBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["path_read_at_the_probe"]["read_as_linear"] is True, entry
    assert entry["mean"]["numbers_not_written_by_the_edit"] == ["offset"], entry
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert "puts numbers the edit does not write (offset)" in got["left_unwritten"][0]["mean"]["read_as"], got

    # A mixer whose answer is put by the weight and the bias the edit writes is read as the same intervention.
    plain = TinyMHCModel(layers=1)
    read2 = mhc.collect_block_inputs(plain, tokenizer, _sets(), batch_size=2)
    assert read2["mixing_named_by"][0]["mean"]["numbers_not_written_by_the_edit"] == [], read2
    assert read2["mixing_named_by"][0]["mean"]["projection_commutes_with_the_mean"] is True, read2
    assert mhc.apply_block_input_edit(plain, _row(4), {0: 0.5}, record=read2)["written"], read2


class TinyNonzeroTermLinear(nn.Linear):
    """A mixer that answers with the linear operation plus a term the projection cannot be read as writing. The
    term is inside the rounding the run compares at, so the sampled match still passes (issue #200, review round
    27)."""

    def forward(self, x):
        out = super().forward(x)
        return out + 1e-6 * out * out


class NothingBufferOnPathBlock(nn.Module):
    """A block whose path carries a module with a buffer put as nothing, which is valid module state and is not a
    number the run read (issue #200, review round 26, review round 27)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.stream_stat = nn.BatchNorm1d(hidden, track_running_stats=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        # The state module is carried on the block, not run here: the record reads the buffers each module on the
        # path carries, and a buffer put as nothing is named as nothing (issue #200, review round 27).
        return x + self.input_layernorm(row).unsqueeze(-2)


class TiedWeightBlock(nn.Module):
    """A block that answers with a weight the run read through another module: the tensor is not this block's own
    (issue #200, review round 27)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_nonlinear_forward_on_the_weight_is_not_read_as_the_projection(tiny_model_and_tokenizer):
    """The probe reads the path after the module's output, so a match at the forwards it read does not say that the
    rank-1 change on the weight produces the output the norm sees. A mixer that answers with a nonlinear term of
    its own is not read as the same intervention (issue #200, review round 27)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0].mixer = TinyNonzeroTermLinear(8, 8)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["observed_at_the_forward"]["all_one"] is True, entry
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "TinyNonzeroTermLinear" in entry["mean"]["read_as"], entry
    assert "not the linear operation the projection assumes" in entry["mean"]["read_as"], entry
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got

    # A mixer that answers with the linear operation the projection assumes is read as the same intervention.
    plain = TinyMHCModel(layers=1)
    read2 = mhc.collect_block_inputs(plain, tokenizer, _sets(), batch_size=2)
    entry2 = read2["mixing_named_by"][0]
    assert entry2["observed_at_the_forward"]["all_one"] is True, entry2
    assert entry2["mean"]["projection_commutes_with_the_mean"] is True, entry2
    assert mhc.apply_block_input_edit(plain, _row(4), {0: 0.5}, record=read2)["written"], read2


def test_the_record_read_a_none_buffer_as_nothing_and_keeps_it(tiny_model_and_tokenizer):
    """A module can carry a registered buffer put as nothing. The record names it as nothing, and a call that
    carries nothing at that name is not read as a change the record could not see (issue #200, review round 26,
    review round 27)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    block = NothingBufferOnPathBlock(2, 4)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    state = {name: (params, buffers) for name, module, params, buffers in entry["path_state_read_at"]}
    assert all(read[1] is None for read in state["stream_stat"][1].values()), state
    assert state["stream_stat"][1], state
    assert entry["mean"]["projection_commutes_with_the_mean"] is True, entry
    assert mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)["written"], read


def test_two_blocks_that_answer_with_the_same_tensor_are_named_before_any_write(tiny_model_and_tokenizer):
    """Distinct mixer modules can carry the same weight tensor. Writing one block writes the tensor both answer
    with, so a block the call did not ask for is changed by the edit, and the run names the sharing before it
    writes anything (issue #200, review round 13, review round 27)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    first, second = TiedWeightBlock(2, 4), TiedWeightBlock(2, 4)
    second.mixer.weight = first.mixer.weight
    model.model.layers[0], model.model.layers[1] = first, second
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    before = [block.mixer.weight.clone() for block in model.model.layers]
    try:
        mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
        raise AssertionError("the run should name the tensor two blocks answer with before it writes")
    except ValueError as error:
        assert "answer with the same tensor" in str(error), error
        assert "weight shared by blocks 0, 1" in str(error), error
        assert "no block was written here" in str(error), error
    assert torch.equal(model.model.layers[0].mixer.weight, before[0]), model.model.layers[0].mixer.weight
    assert torch.equal(model.model.layers[1].mixer.weight, before[1]), model.model.layers[1].mixer.weight


class TiedOutsideBlock(nn.Module):
    """A block whose mixer answers with a weight another module carries (issue #200, review round 28)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.other = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_tensor_another_module_carries_is_named_before_the_edit_writes_it(tiny_model_and_tokenizer):
    """Writing the block's mixer writes the tensor the model carries at that name. A module outside the blocks this
    mode read can answer with the same tensor, and the hook at the row does not change what that module put, so the
    run names the sharing before it writes (issue #200, review round 13, review round 27, review round 28)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = TiedOutsideBlock(2, 4)
    block.other.weight = block.mixer.weight
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    before = block.mixer.weight.clone()
    try:
        mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
        raise AssertionError("the run should name the tensor another module carries before it writes")
    except ValueError as error:
        assert "is carried by" in str(error), error
        assert "model.layers.0.other.weight" in str(error), error
        assert "no block was written here" in str(error), error
    assert torch.equal(block.mixer.weight, before), block.mixer.weight
    assert torch.equal(block.other.weight, before), block.other.weight


def test_the_hook_reads_a_row_of_one_number_as_no_projection_before_it_is_put(tiny_model_and_tokenizer):
    """A row that carries one number is broadcast over the hidden width, so the hook applies a transformation the
    direction did not name. The width is read before any hook is put on the model, so a call that cannot read a
    row does not leave the model carrying a projection it never named (issue #97, issue #200, review round 10,
    review round 19, review round 29)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    narrow = torch.zeros(1, dtype=torch.float64)
    narrow[0] = 1.0
    try:
        mhc.block_input_hook(model, narrow, {0: 0.5, 1: 0.5}, record=read)
        raise AssertionError("the run should read the width before it puts a hook on the model")
    except ValueError as error:
        assert "puts 1 numbers, not the 4" in str(error), error
        assert "no hook was registered here" in str(error), error
    # A row of another width is not read as a projection here either: the run says so before the first forward.
    wide = torch.zeros(8, dtype=torch.float64)
    wide[0] = 1.0
    try:
        mhc.block_input_hook(model, wide, {0: 0.5}, record=read)
        raise AssertionError("the run should read the width before it puts a hook on the model")
    except ValueError as error:
        assert "puts 8 numbers, not the 4" in str(error), error
    registered = []
    handle = model.model.layers[0].input_layernorm.register_forward_pre_hook(
        lambda module, args: registered.append(len(registered)))
    model(torch.tensor([[1, 2, 3]]))
    handle.remove()
    assert registered == [0], registered
    # A row at the width the model names is read as a projection, and the hook is put for it.
    hook = mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert int(hook.unit_rows[0].shape[0]) == 4, hook.unit_rows[0]
    finally:
        hook.remove()


class MixerNotRunBlock(nn.Module):
    """A block that carries the name `mixer` on a module its forward does not call, so the run reads no output
    from it while the input norm still answers (issue #200, review round 30)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = x.mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_mixer_the_block_never_ran_leaves_the_equivalence_undecided(tiny_model_and_tokenizer):
    """A name the block carries is not a reading. A mixer that ran no times puts no output, so the row is not read
    as a mean of it, and the collection keeps the row the hook reached instead of raising: the projection at the
    row can still be read for this block, and the weight side is named as undecided (issue #200, review round 3,
    review round 30)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = MixerNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["rows"].shape == (2, 2, 4), read["rows"].shape
    observed = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert observed["matched"] is False, observed
    assert "ran no times at this forward" in observed["read_as"], observed
    assert mhc.block_input_edit_targets(model, record=read)["by_block"][0]["mean"][
        "projection_commutes_with_the_mean"] is None, read
    # The hook at the row still reads the block: the row was collected, so the projection is put for it.
    hook = mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
    finally:
        hook.remove()


class EarlierPositionsTermBlock(nn.Module):
    """A block that puts an additive term on the streams at the positions before the one the collector reads, and
    nothing at the position it reads. The term is not a number the rank-1 change on the weight writes, so the mean
    cannot be read from the final token alone (issue #200, review round 12, review round 31)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        out = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        term = torch.tanh(out) - out
        term[:, -1:, :] = 0.0
        row = (out + term).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_an_additive_term_that_is_zero_at_the_position_the_collector_read_is_read_at_the_positions_before_it(
        tiny_model_and_tokenizer):
    """The forward observation read only the final token, so a term that is nothing there and nonzero at the
    positions before it let the record authorize a weight edit that the hook does not put at those positions. The
    run reads the mean at every position the block answered and names the positions that put no match (issue #200,
    review round 12, review round 31)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = EarlierPositionsTermBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    observed = entry["observed_at_the_forward"]
    assert observed["matched"] is False and observed["all_one"] is False, observed
    assert observed["positions_read"] > 1, observed
    assert all(position is not None for position in observed["decided_by_position"]), observed
    # The term is nothing at the position the collector reads, so that position answers as the mean and the
    # positions before it do not (issue #200, review round 12, review round 31).
    assert "the row is the mean at the position the collector read, but not at positions 0" in observed["read_as"], \
        observed
    assert entry["mean"]["projection_commutes_with_the_mean"] is None, entry
    assert "the row the norm was handed is not a mean of the outputs this module put" in entry["mean"]["read_as"], \
        entry
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    assert got["unwritten_requested_blocks"] == ["model.layers.0.input_layernorm"], got


class SeparateStreamEmbedding(nn.Module):
    """The module the model names its embedding by, answering with the streams separate. It puts no single row of
    the model's width, so the run keeps no embedding row (issue #200, review round 18, review round 31)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.base = nn.Embedding(32000, hidden)
        self.proj = nn.Linear(hidden, streams * hidden, bias=False)

    def forward(self, input_ids):
        # The module hands each position the streams separate, so it puts no single row of the model's width.
        return self.proj(self.base(input_ids)).unflatten(-1, (self.streams, self.hidden))


class SeparateStreamEmbeddingModel(TinyMHCModel):
    def __init__(self, layers: int, streams: int = 2, hidden: int = 4):
        super().__init__(layers, streams, hidden)
        self.embed = SeparateStreamEmbedding(streams, hidden)

    def forward(self, input_ids=None, **kwargs):
        x = self.embed(input_ids)
        for block in self.model.layers:
            x = block(x)
        return x.mean(dim=-2)


def test_an_embedding_that_answers_with_separate_streams_puts_no_embedding_row(tiny_model_and_tokenizer):
    """The hook kept the extra dimension this embedding puts, so concatenating it with the block rows failed. The
    run detects the shape, puts no embedding row, and names the count as the blocks the hook reached (issue #200,
    review round 18, review round 31)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = SeparateStreamEmbeddingModel(layers=2)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    blocks = len(read["mixing_named_by"])
    assert blocks == 2, read
    assert read["embedding_row_put"] is False, read
    assert int(read["rows"].shape[0]) == blocks, read["rows"]
    assert "put no single row of the model's width" in read["rows_read_on"][0], read["rows_read_on"]
    assert "answered at the shape" in read["embedding_row_named_by"], read["embedding_row_named_by"]
    assert "not read as a layer count plus an embedding row" in read["shape_read_as"], read["shape_read_as"]

    # One row per block is read at the blocks the record names; the extra row is not read as an embedding row the
    # run never put (issue #200, review round 2, review round 31).
    basis = torch.stack([_row(4) for _ in range(blocks)])
    hook = mhc.block_input_hook(model, basis, {0: 0.5, 1: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0, 1], hook.unit_rows
    finally:
        hook.remove()

    wider = torch.stack([_row(4) for _ in range(blocks + 1)])
    try:
        mhc.block_input_hook(model, wider, {0: 0.5}, record=read)
    except ValueError as error:
        assert "put no row from it, because that module answered with the streams separate" in str(error), error
    else:
        raise AssertionError("the run read row 0 as an embedding row it never put")


class FlattenedStreamEmbedding(nn.Module):
    """The module hands each position the streams flattened into one wider dim, so its last dim is not the row
    width the run named (issue #200, review round 18, review round 32)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.weight = nn.Parameter(torch.randn(32000, hidden))
        self.proj = nn.Linear(hidden, streams * hidden, bias=False)

    def forward(self, input_ids):
        return self.proj(self.weight[input_ids])


class FlattenedStreamBlock(nn.Module):
    """A block that reads the streams stacked per token, so the model hands it the embedding's flattened shape
    (issue #200, review round 32)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        contributions = x.unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        return contributions + self.input_layernorm(row).unsqueeze(-2)


def test_an_embedding_that_answers_with_flattened_streams_is_not_read_as_a_row(tiny_model_and_tokenizer):
    """A three-dimensional embedding output is read as the row at the final position only when its last dim is the
    row width the model names. A wider last dim carries the streams flattened, so the run puts no embedding row
    instead of failing on the concatenation (issue #200, review round 18, review round 32)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = SeparateStreamEmbeddingModel(layers=1)
    model.embed = FlattenedStreamEmbedding(2, 4)
    model.model.layers[0] = FlattenedStreamBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["embedding_row_put"] is False, read
    assert int(read["rows"].shape[0]) == 1, read["rows"]
    assert "which puts a last dim of 8, which is not the row width the model names (4)" in \
        read["embedding_row_named_by"], read["embedding_row_named_by"]
    assert "not read as a layer count plus an embedding row" in read["shape_read_as"], read["shape_read_as"]
    assert list(mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read).unit_rows) == [0]


class NormNotRunBlock(nn.Module):
    """A block that names its input norm but answers without calling it, so the run put no row from it (issue #200,
    review round 3, review round 33)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        out = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        # The block answers with the streams it was handed, and its named input norm is not called (issue #200,
        # review round 33).
        return x + out


def test_a_block_whose_input_norm_ran_no_times_put_no_row_and_is_named_as_not_read(tiny_model_and_tokenizer):
    """A decoder block can answer without calling its named input norm for a batch. The run keeps which parts put
    nothing instead of indexing an empty list, names the block as not read, and maps a basis by the blocks it put
    rows for (issue #200, review round 2, review round 3, review round 33)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1] = NormNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    put_by = read["rows_put_by"]
    assert [path for _, path in put_by] == ["model.layers.0.input_layernorm"], put_by
    assert int(read["rows"].shape[0]) == 2, read["rows"]          # the embedding row plus the block it read
    assert "ran no times at the forwards the run walked, so the run put no row from it here" in \
        read["rows_read_on"][2], read["rows_read_on"]
    observed = read["mixing_named_by"][1]["observed_at_the_forward"]
    assert observed["matched"] is False, observed
    assert "the block's input norm (model.layers.1.input_layernorm) ran no times at this forward" in \
        observed["read_as"], observed
    got = mhc.apply_block_input_edit(model, _row(4), {1: 0.5}, record=read)
    assert got["written"] == [], got
    assert got["unwritten_requested_blocks"] == ["model.layers.1.input_layernorm"], got

    # The collector's rows are the embedding row plus one row per block it read, so a 2-row direction here is read
    # through the record's mapping: row 0 is the embedding row, row 1 is the block the record put a row for. The
    # same count read as one row per block the model holds would leave the skipped block without a row to project,
    # so the record names which row is which instead of rejecting the shape (issue #200, review round 2, review
    # round 33, review round 37).
    hook = mhc.block_input_hook(model, torch.stack([_row(4), _row(4)]), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert "row 0 is the embedding row the collector put" in hook.record()["embedding_row"], hook.record()
        assert hook.record()["requested_blocks_the_record_put_no_row_from"] == [], hook.record()
    finally:
        hook.remove()
    # Without the record's mapping the same count is read as one row per block the model holds, and the run has no
    # reading for the block it put no row from (issue #200, review round 2, review round 33).
    hook = mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
    finally:
        hook.remove()


class EmbeddingNotRunModel(TinyMHCModel):
    """The model exposes an embedding module but answers the start without calling it, so the run read no shape
    from it (issue #200, review round 18, review round 33)."""

    def forward(self, input_ids=None, **kwargs):
        # The parameter is read directly, so the module the model names as its embedding is not called (issue #200,
        # review round 33).
        row = self.embed.weight[input_ids]
        x = row.unsqueeze(-2) * torch.ones(1, int(self.config.num_residual_streams), 1, dtype=row.dtype)
        for block in self.model.layers:
            x = block(x)
        return x.mean(dim=-2)


def test_an_embedding_the_model_names_but_never_ran_is_named_as_no_row_read(tiny_model_and_tokenizer):
    """An embedding module that was not called puts no row, and that is not the same reading as a module that
    answered with an incompatible shape: the run names the forwards it walked and what it read there (issue #200,
    review round 18, review round 32, review round 33)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = EmbeddingNotRunModel(layers=1)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["embedding_row_put"] is False, read
    assert int(read["rows"].shape[0]) == 1, read["rows"]
    assert "ran no times at the forwards the run walked, so the run read nothing from it" in \
        read["embedding_row_named_by"], read["embedding_row_named_by"]
    assert "ran no times at the forwards the run walked" in read["shape_read_as"], read["shape_read_as"]
    assert "ran no times at the forwards the run walked" in read["rows_read_on"][0], read["rows_read_on"]


class NormRunsAtSomeForwardsBlock(nn.Module):
    """A block that calls its named input norm at the first forward the collection walked and not at the next, so
    it put rows for fewer items than the blocks it read at every forward (issue #200, review round 34)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.forwards_read = 0

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        self.forwards_read += 1
        row = (self.input_layernorm(contributions.mean(dim=-2)) if self.forwards_read == 1
               else contributions.mean(dim=-2))
        return x + row.unsqueeze(-2)


def test_a_block_that_ran_its_norm_at_some_forwards_is_named_as_read_incompletely(tiny_model_and_tokenizer):
    """A conditional block can run its input norm at some batches and not at others, so the blocks put rows for
    different item counts. The record puts the item dimension it read at every block it reads as complete and names
    the block that put fewer rows, instead of failing on the stack (issue #200, review round 34)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    conditional = NormRunsAtSomeForwardsBlock(2, 4)
    model.model.layers[1] = conditional
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=1)
    assert int(read["rows"].shape[0]) == 2, read["rows"]            # the embedding row plus the block read at both
    assert read["rows_put_by"] == [(0, "model.layers.0.input_layernorm")], read["rows_put_by"]
    assert read["blocks_read_incompletely"] == [{"block": "model.layers.1.input_layernorm",
                                                 "forwards_read": 1, "items_read": 1, "block_index": 1}], read
    assert "of the 2 forwards the run walked, so it put rows for 1 of the 2 items the run collected" in \
        read["rows_read_on"][2], read["rows_read_on"]
    assert "put rows for fewer items than the 2 the run collected" in read["shape_read_as"], read["shape_read_as"]
    # The block that put rows at every forward is read at its own row; the one that put rows at fewer forwards is
    # not put in the record's rows, so it is named as not read and the edit leaves it unwritten (issue #200,
    # review round 8, review round 34).
    hook = mhc.block_input_hook(model, torch.stack([_row(4)]), {0: 0.5, 1: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert hook.requested_blocks_the_record_put_no_row_from == ["model.layers.1.input_layernorm"], hook
        got = mhc.apply_block_input_edit(model, torch.stack([_row(4)]), {0: 0.5, 1: 0.5}, record=read)
        assert [entry["block"] for entry in got["written"]] == ["model.layers.0.input_layernorm"], got
        assert got["unwritten_requested_blocks"] == ["model.layers.1.input_layernorm"], got
    finally:
        hook.remove()


def test_a_requested_block_the_record_put_no_row_from_is_named_as_unwritten(tiny_model_and_tokenizer):
    """A per-block direction carries one row for the blocks the record read. A requested block that put no row has
    no reading at this position, so the edit names it as unwritten and the hook puts no projection on its norm
    (issue #200, review round 8, review round 34)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1] = NormNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    basis = torch.stack([_row(4)])
    got = mhc.apply_block_input_edit(model, basis, {0: 0.5, 1: 0.5}, record=read)
    assert [entry["block"] for entry in got["written"]] == ["model.layers.0.input_layernorm"], got
    assert got["unwritten_requested_blocks"] == ["model.layers.1.input_layernorm"], got
    assert "the record put no row from this block, because its named input norm ran no times" in \
        got["left_unwritten"][0]["named_by"], got
    assert got["same_intervention_as_the_hook_at_the_block_input"] is None, got

    hook = mhc.block_input_hook(model, basis, {0: 0.5, 1: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert hook.requested_blocks_the_record_put_no_row_from == ["model.layers.1.input_layernorm"], hook
        assert hook.record()["requested_blocks_the_record_put_no_row_from"] == \
            ["model.layers.1.input_layernorm"], hook.record()
        # The block that put no row has no hook on its norm, so a later input that runs it cannot fail on the
        # mapping (issue #200, review round 34).
        model(torch.tensor([[1, 2, 3, 4]]))
    finally:
        hook.remove()


class NormRunsLaterBlock(nn.Module):
    """A block that answers without its named input norm at the forward the collection walked, and runs it on a
    later input (issue #200, review round 34)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.runs_later = False

    def forward(self, x):
        out = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = out.mean(dim=-2)
        if self.runs_later:
            row = self.input_layernorm(row)
        return x + row.unsqueeze(-2)


def test_a_block_that_ran_no_row_at_collection_gets_no_hook_and_is_named(tiny_model_and_tokenizer):
    """A block the record put no row from has no reading at this position, so no projection is put on its norm: a
    later input that runs that norm fails on the mapping pre-fix (KeyError). The run names the block as not read
    and puts the hook only on the blocks the record read (issue #200, review round 34)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    block = NormRunsLaterBlock(2, 4)
    model.model.layers[1] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    # A per-block basis carries one row for the block the record read, so the mapping has no row for the block that
    # put none (issue #200, review round 34).
    hook = mhc.block_input_hook(model, torch.stack([_row(4)]), {0: 0.5, 1: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert hook.requested_blocks_the_record_put_no_row_from == ["model.layers.1.input_layernorm"], hook
        block.runs_later = True
        model(torch.tensor([[1, 2, 3, 4]]))
        assert hook.record()["requested_blocks_the_record_put_no_row_from"] == \
            ["model.layers.1.input_layernorm"], hook.record()
    finally:
        hook.remove()


def test_the_item_dimension_the_record_puts_is_the_one_the_run_read_at_every_block(tiny_model_and_tokenizer):
    """When no block put a row but the embedding did, the zero item dimension the empty fallback puts cannot be
    concatenated with the embedding's items: the record aligns the row on the item count the run read and names the
    blocks it put no row from (issue #200, review round 33, review round 34)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = NormNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert tuple(read["rows"].shape) == (1, 2, 4), read["rows"]
    assert read["rows_put_by"] == [], read["rows_put_by"]
    assert "ran no times at the forwards the run walked, so the run put no row from it here" in read["rows_read_on"][1], \
        read["rows_read_on"]
    assert "the embedding row and the 0 rows the hook reached" in read["shape_read_as"], read["shape_read_as"]


class ConditionalStartModel(TinyMHCModel):
    """The model calls its named embedding module at the first forward it walks and reads its parameter at the
    next, so the embedding and the block both put rows for one item of the two the run collected (issue #200,
    review round 35)."""

    def __init__(self, layers: int, streams: int = 2, hidden: int = 4, block=None):
        super().__init__(layers, streams, hidden)
        self.forwards_read = 0
        if block is not None:
            self.model.layers[0] = block

    def forward(self, input_ids=None, **kwargs):
        self.forwards_read += 1
        start = self.embed(input_ids) if self.forwards_read == 1 else self.embed.weight[input_ids]
        x = start.unsqueeze(-2) * torch.ones(1, int(self.config.num_residual_streams), 1, dtype=start.dtype)
        for block in self.model.layers:
            x = block(x)
        return x.mean(dim=-2)


def test_parts_that_skipped_the_same_forward_are_named_against_the_prompts_collected(tiny_model_and_tokenizer):
    """Equal item counts that are smaller than the prompt set are not read as complete: the record compares each
    part against the prompts the run walked, so a collection that missed a forward is named as incomplete instead of
    silently returning a shorter item dimension (issue #200, review round 34, review round 35)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    conditional = NormRunsAtSomeForwardsBlock(2, 4)
    model = ConditionalStartModel(1, block=conditional)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=1)
    assert int(read["rows"].shape[0]) == 0, read["rows"]
    assert read["rows_put_by"] == [], read["rows_put_by"]
    assert read["blocks_read_incompletely"] == [{"block": "model.layers.0.input_layernorm",
                                                 "forwards_read": 1, "items_read": 1, "block_index": 0}], read
    assert "answered at 1 of the 2 forwards the run walked, so it put rows for 1 of the 2 items the run collected" \
        in read["embedding_row_named_by"], read["embedding_row_named_by"]
    assert "answered at 1 of the 2 forwards the run walked, so it put rows for 1 of the 2 items the run " \
        "collected, and the record keeps no row from it here" in read["shape_read_as"], read["shape_read_as"]
    assert "answered at 1 of the 2 forwards the run walked" in read["rows_read_on"][0], read["rows_read_on"]
    assert "put rows for 1 of the 2 items the run collected" in read["rows_read_on"][1], read["rows_read_on"]

    # An empty mapping is preserved: a shared row is read at the blocks the record put rows for, so the block the
    # run never read stays unhooked (issue #200, review round 35).
    hook = mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [], hook.unit_rows
        assert hook.requested_blocks_the_record_put_no_row_from == ["model.layers.0.input_layernorm"], hook
    finally:
        hook.remove()


def test_an_empty_block_mapping_is_honoured_by_a_shared_direction(tiny_model_and_tokenizer):
    """When no block's input norm ran during collection, the record's mapping is empty, and a direction shared by
    every block is not read as a row for a block the run never observed (issue #200, review round 33, review
    round 35)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    model.model.layers[0] = NormNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["rows_put_by"] == [], read["rows_put_by"]
    hook = mhc.block_input_hook(model, _row(4), {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [], hook.unit_rows
        assert hook.requested_blocks_the_record_put_no_row_from == ["model.layers.0.input_layernorm"], hook
        got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
        assert got["written"] == [], got
        assert got["unwritten_requested_blocks"] == ["model.layers.0.input_layernorm"], got
        assert "the record put no row from this block" in got["left_unwritten"][0]["named_by"], got
    finally:
        hook.remove()


def test_the_batched_observation_reads_the_same_numbers_as_the_per_position_solve():
    """Solving the system once for the positions is a performance reading, not a different one: the numbers, the
    tolerance at each position's own rounding, and the match are the same as the per-token solve, and a width that
    is not the streams stacked is still named per position (issue #200, review round 2, review round 4, review
    round 36)."""
    rows = torch.randn(5, 4).to(torch.float32)
    outs = torch.randn(5, 8).to(torch.float32)
    batched = mhc._mixing_observations_for_positions(rows, outs, 2, 4, torch.float32)
    per_position = [mhc._mixing_observation(rows[position], outs[position], 2, 4, torch.float32)
                    for position in range(5)]
    assert len(batched) == 5, batched
    for read, single in zip(batched, per_position):
        assert read["matched"] == single["matched"] and read["plain_mean_at_the_forward"] == \
            single["plain_mean_at_the_forward"], (read, single)
        assert abs(read["residual"] - single["residual"]) < 1e-9, (read, single)
        assert abs(read["plain_mean_residual"] - single["plain_mean_residual"]) < 1e-9, (read, single)
        assert read["tolerance_named"] == single["tolerance_named"] and read["number_tol"] == single["number_tol"], \
            (read, single)
        assert all(abs(read_number - single_number) < 1e-9 for read_number, single_number in
                   zip(read["numbers_read"], single["numbers_read"])), (read, single)

    # The batch cannot be read when the module's output is not the streams stacked at the row width: the positions
    # are named per position instead of solved against a shape the run cannot interpret (issue #144, issue #200,
    # review round 3, review round 36).
    wide = torch.randn(5, 12).to(torch.float32)
    batched_wide = mhc._mixing_observations_for_positions(rows, wide, 2, 4, torch.float32)
    single_wide = [mhc._mixing_observation(rows[position], wide[position], 2, 4, torch.float32)
                   for position in range(5)]
    assert batched_wide == single_wide, (batched_wide, single_wide)
    assert "not the stream count" in batched_wide[0]["read_as"], batched_wide


def test_an_embedding_row_the_record_named_is_mapped_before_the_count_is_read_as_one_row_per_block(
        tiny_model_and_tokenizer):
    """The collector's rows are the embedding row plus one row per block it read. When a block put no row, that shape
    is also the count of one row per block the model holds: the record names the embedding row it put, so the
    direction taken from the record's own output is read through that mapping instead of being rejected as an
    ambiguous count, and the block the record put no row from is still named as unwritten (issue #44, issue #200,
    review round 2, review round 33, review round 37)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=2)
    model.model.layers[1] = NormNotRunBlock(2, 4)
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    assert read["embedding_row_put"] is True, read
    assert [path for _, path in read["rows_put_by"]] == ["model.layers.0.input_layernorm"], read["rows_put_by"]

    # The per-item rows the record puts are 2: the embedding row and the row of the one block it read. Read as one
    # row per block the model holds, the same count would leave the skipped block without a row to project, so the
    # record's own mapping names which row is which (issue #200, review round 37).
    direction = read["rows"][0]
    assert int(direction.shape[0]) == 2, direction.shape
    got = mhc.apply_block_input_edit(model, direction, {0: 0.5}, record=read)
    assert [entry["block"] for entry in got["written"]] == ["model.layers.0.input_layernorm"], got
    assert got["unwritten_requested_blocks"] == [], got
    assert "row 0 is the embedding row the collector put" in got["embedding_row"], got

    hook = mhc.block_input_hook(model, direction, {0: 0.5}, record=read)
    try:
        assert list(hook.unit_rows) == [0], hook.unit_rows
        assert "row 0 is the embedding row the collector put" in hook.record()["embedding_row"], hook.record()
        assert hook.record()["requested_blocks_the_record_put_no_row_from"] == [], hook.record()
    finally:
        hook.remove()

    # A direction that carries the count of the model's blocks while the record put no embedding row is still the
    # ambiguous reading: the run names the block it put no row from, and names the embedding module it read nothing
    # from as not putting the extra row (issue #200, review round 2, review round 33, review round 37).
    quiet = EmbeddingNotRunModel(layers=2)
    quiet.model.layers[1] = NormNotRunBlock(2, 4)
    quiet_read = mhc.collect_block_inputs(quiet, tokenizer, _sets(), batch_size=2)
    assert quiet_read["embedding_row_put"] is False, quiet_read
    assert [path for _, path in quiet_read["rows_put_by"]] == ["model.layers.0.input_layernorm"], quiet_read
    try:
        mhc.block_input_hook(quiet, torch.stack([_row(4), _row(4)]), {0: 0.5}, record=quiet_read)
    except ValueError as error:
        assert "but the record put rows for 1 blocks and named model.layers.1.input_layernorm as putting no row" \
            in str(error), str(error)
        assert "row 0 is not read as the embedding row here either" in str(error), str(error)
    else:
        raise AssertionError("the run read a row for a block the record put none, through an embedding row it put")


class AttributeStateBlock(nn.Module):
    """A block whose forward moves the Python state it carries outside its registered buffers: a counter the run
    can put back as a binding, and a list the forward mutates in place, which the run can only put back at the
    object the model carries (issue #200, review round 39)."""

    def __init__(self, streams: int, hidden: int, shared: list | None = None):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.counter = 0
        self.lines = shared if shared is not None else []

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        # The forward puts its own state, so a probe that does not put it back changes the model for the batches it
        # walks after (issue #200, review round 39).
        self.counter += 1
        self.lines.append(self.counter)
        return x + self.input_layernorm(row).unsqueeze(-2)


class SideStateBlock(nn.Module):
    """The flag the forward moves decides the path the block puts, so a pair whose two sides answer at different
    values of it is not the same comparison (issue #200, review round 40)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.flag = "even"

    def forward(self, x):
        contributions = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden))
        row = contributions.mean(dim=-2)
        if self.flag == "odd":
            # The path is decided at the state the previous forward left, so the two sides have to answer at the
            # same value of it (issue #200, review round 40).
            row = row * 2.0
        self.flag = "odd" if self.flag == "even" else "even"
        return x + self.input_layernorm(row).unsqueeze(-2)


class MutableCell:
    """An object the run cannot read as contents it can copy back, so a forward that changed it is named as state
    the probe can leave (issue #200, review round 39)."""

    def __init__(self):
        self.value = 0


class SlotCell:
    """An object whose state is not an instance dict, so the run cannot read its contents at the object and cannot
    put them back (issue #200, review round 44)."""

    __slots__ = ("value",)

    def __init__(self, value: int):
        self.value = value


class CyclicStateBlock(nn.Module):
    """The module carries a dict that points at itself, so a comparison that walks the state must read each pair it
    already read once instead of going around the cycle (issue #200, review round 42, review round 49)."""

    def __init__(self, streams: int, hidden: int, state: dict):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.state = state

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        counts = self.state.get("counts")
        if isinstance(counts, list):
            counts.append(len(self.state))
        return x + self.input_layernorm(row).unsqueeze(-2)


class ReplacedBufferBlock(nn.Module):
    """A forward puts another tensor at a registered buffer's name, so the run must put back the tensor object the
    run read at, not only the contents, to keep the sharing the model had (issue #200, review round 21, review
    round 24, review round 49)."""

    def __init__(self, streams: int, hidden: int, stat: torch.Tensor):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.register_buffer("stat", stat)
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1:
            self.stat = self.stat.clone() + 1
        return x + self.input_layernorm(row).unsqueeze(-2)


class TypeStateBlock(nn.Module):
    """The module carries a plain value at a name; a call can put another kind at that name, which the run cannot
    read as the state it read there (issue #200, review round 43, review round 49)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.count = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


class UncopyableCell:
    """An object whose state is an instance dict but carries a lock, so the run has no copy of it and cannot put
    one back (issue #200, review round 45)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.value = 0


class CopyStateBlock(nn.Module):
    def __init__(self, streams: int, hidden: int, cell: UncopyableCell):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.cell = cell

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(row).unsqueeze(-2)


class PrunedListBlock(nn.Module):
    """The forward removes a part the run read at, so the put-back reaches an index the list no longer carries. The
    run puts the part back at the slot the run read it at (issue #200, review round 45, review round 46)."""

    def __init__(self, streams: int, hidden: int, store: dict):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.store = store

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        counts = self.store["counts"]
        if len(counts) > 1:
            counts.pop(0)
        else:
            counts.append(1)
        return x + self.input_layernorm(row).unsqueeze(-2)


class NewBufferBlock(nn.Module):
    """A forward after the collection registers a buffer the run read nothing for, so the run has no state to put
    back at that name (issue #200, review round 21, review round 46)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1:
            self.register_buffer("cache", torch.ones(1))
        return x + self.input_layernorm(row).unsqueeze(-2)


class KeywordForwardNorm(nn.Module):
    """The module's forward exposes no input name, so the run reads the tensor at the name the call put it at and
    puts the change back at that name (issue #200, review round 46, review round 47)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.inner = nn.LayerNorm(hidden)

    def forward(self, *args, **kwargs):
        value = kwargs.get("hidden") if kwargs else args[0]
        return self.inner(value)


class WrappedNormBlock(nn.Module):
    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = KeywordForwardNorm(hidden)

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(hidden=row).unsqueeze(-2)


class KeywordNormBlock(nn.Module):
    """The block hands its norm the input as a keyword, so a hook that reads only the first positional slot applies
    nothing while the record names the block as read and projected (issue #200, review round 46)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        return x + self.input_layernorm(input=row).unsqueeze(-2)


class CellStateBlock(AttributeStateBlock):
    def __init__(self, streams: int, hidden: int, cell: MutableCell):
        super().__init__(streams, hidden)
        self.cell = cell

    def forward(self, x):
        out = super().forward(x)
        self.cell.value += 1
        return out


class GetattrStateBlock(AttributeStateBlock):
    """The module answers an attribute through `__getattr__`, so there is no instance attribute for the run to read
    at the name it puts, and nothing can be put back for it (issue #200, review round 39)."""

    def __getattr__(self, name):
        if name == "flag":
            return True
        # The module still answers its own parts the way nn.Module does, so the run can read the norm the block
        # names (issue #200, review round 39).
        return nn.Module.__getattr__(self, name)

    def forward(self, x):
        out = super().forward(x)
        if self.flag:
            self.counter += 1
        return out


def test_the_probe_put_back_the_python_state_the_forward_moved(tiny_model_and_tokenizer):
    """The probe runs eight forwards per perturbation per batch. Restoring the random state and the registered
    buffers does not restore a counter or a list the forward moved, so later batches and the model after the
    collection follow paths they would not have followed without probing (issue #200, review round 21, review
    round 22, review round 39, review round 40)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = _sets()

    def build():
        model = TinyMHCModel(layers=2)
        blocks = [AttributeStateBlock(2, 4, []) for _ in range(2)]
        for index, block in enumerate(blocks):
            model.model.layers[index] = block
        return model, blocks

    probed_model, probed_blocks = build()
    read = mhc.collect_block_inputs(probed_model, tokenizer, prompts, batch_size=2)
    plain_model, plain_blocks = build()
    mhc.collect_block_inputs(plain_model, tokenizer, prompts, batch_size=2, probe=False)

    # The collection forward is the state the run puts back: the probe's own forwards do not leave their counters
    # moved for the model after the collection (issue #200, review round 39).
    assert [block.counter for block in probed_blocks] == [block.counter for block in plain_blocks], \
        ([block.counter for block in probed_blocks], [block.counter for block in plain_blocks])
    assert [block.counter for block in probed_blocks] == [1, 1], [block.counter for block in probed_blocks]
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["bindings_put_back"]) == ["model.layers.0.counter", "model.layers.1.counter"], put_back
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.lines",
                                                                    "model.layers.1.lines"], put_back
    # The model's own config is an object whose state is its instance dict, so its contents can be put back at the
    # object. The probe moved no contents there, so the run names nothing put back at that name (issue #200,
    # review round 40).
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.lines",
                                                                    "model.layers.1.lines"], put_back
    assert put_back["aliases_read_at_the_same_object"] == [] and \
        put_back["read_as_no_state_before_the_probe"] == [] and put_back["answered_through_getattr"] == [], put_back
    assert put_back["probe_can_be_read_as_put_back"] is True, put_back
    # The state is put before each side of the pair, so the two sides answer against the state the collection left,
    # and the put is read at the eight forwards the run walked (issue #200, review round 21, review round 40).
    assert put_back["state_put_before_each_side"] == 8, put_back
    assert put_back["probe_skipped_at_batches"] == [], put_back


def test_a_container_the_probe_put_is_read_at_the_object_the_model_carries(tiny_model_and_tokenizer):
    """Two blocks hold the same list under two names. The contents are put back at the object, so both modules keep
    the same reference and the run names the alias instead of replacing it with a copy (issue #200, review round
    24, review round 39, review round 40)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    shared: list = []
    model = TinyMHCModel(layers=2)
    first = AttributeStateBlock(2, 4, shared)
    second = AttributeStateBlock(2, 4, shared)
    model.model.layers[0] = first
    model.model.layers[1] = second
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put one line per block, and the probe's forwards put more at the same object: the run
    # put back the contents the collection left, and names the object as read at both names (issue #200, review
    # round 39, review round 40).
    assert len(shared) == 2, shared
    assert first.lines is shared and second.lines is shared, (first.lines, second.lines)
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.lines",
                                                                    "model.layers.1.lines"], put_back
    assert len(put_back["aliases_read_at_the_same_object"]) == 2, put_back
    alias = put_back["aliases_read_at_the_same_object"]
    assert sorted(entry["object"] for entry in alias) == ["model.layers.0.lines", "model.layers.1.lines"], alias
    assert all(len(entry["also_read_at"]) == 1 for entry in alias), alias


def test_a_mutable_object_the_run_cannot_put_back_at_the_object_is_read_at_the_name_only(
        tiny_model_and_tokenizer):
    """A counter inside a custom object is the object's own instance dict, so the run can put it back at the object
    the model carries, and a reference the caller holds outside the model sees the put-back at the same object
    (issue #200, review round 39, review round 40)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    cell = MutableCell()
    block = CellStateBlock(2, 4, cell)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The contents are put back at the object, so the caller's reference and the module's name carry the state the
    # collection left (issue #200, review round 40).
    assert block.cell is cell and cell.value == 1, (cell.value, block.cell)
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.cell",
                                                                    "model.layers.0.lines"], put_back
    assert put_back["read_as_not_put_back"] == [], put_back
    assert put_back["probe_can_be_read_as_put_back"] is True, put_back


def test_the_probe_put_the_state_before_each_side_of_the_pair(tiny_model_and_tokenizer):
    """A forward that moves a flag decides its own path from that state. Without the put before each side, the
    second side answers against the state the first side's forward put, so the comparison can read a valid path as
    other than the mean, or name it undecided (issue #200, review round 40)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = SideStateBlock(2, 4)
    model.model.layers[0] = block
    # The record is read at the values the block's own forwards answered at, kept outside the model so the run's
    # put-back does not move the reading the test reads (issue #200, review round 40).
    answered: list[str] = []
    handle = block.register_forward_hook(lambda module, args, out: answered.append(module.flag))
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    handle.remove()

    assert len(answered) == 9, answered                  # the collection forward plus the probe's eight
    sides = [(answered[position], answered[position + 1]) for position in range(1, len(answered), 2)]
    assert all(left == right for left, right in sides), sides
    # The state the collection left is put before each side, so every probe forward answers at the flag the
    # collection left it at, not at the flag the side before it put (issue #200, review round 40).
    assert all(value == "even" for value in answered[1:]), answered
    summary = read["mixing_named_by"][0]["observed_at_the_forward"]
    assert summary["matched"] is True, summary
    assert read["probe_state_put_back"]["state_put_before_each_side"] == 8, read
    assert block.flag == "odd", block.flag


def test_a_module_that_answers_through_getattr_is_not_probed_and_is_named(tiny_model_and_tokenizer):
    """The run reads the state at the instance dict each module carries. A module that answers an attribute through
    `__getattr__` has no instance dict entry there, so the run cannot put that state back, and the pair is not run
    on such a model: the batch is named as skipped, and the block is named as left undecided (issue #200, review
    round 39, review round 40)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = GetattrStateBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    put_back = read["probe_state_put_back"]
    assert put_back["answered_through_getattr"] == ["model.layers.0"], put_back
    assert put_back["probe_skipped_at_batches"] == [0], put_back
    assert put_back["probe_can_be_read_as_put_back"] is False, put_back
    assert put_back["state_put_before_each_side"] == 0, put_back
    # The probe was not run, so the block is named as undecided at the run that skipped it, and the counter the run
    # read at the instance dict is the state the collection left: two moves at the collection forward, one at the
    # block's own path and one at the flag the module answers through `__getattr__` (issue #200, review round 40).
    assert block.counter == 2, block.counter
    assert "the probe was not run at this batch" in \
        read["mixing_named_by"][0]["path_read_at_the_probe"]["read_as"], read


class NestedStateBlock(nn.Module):
    """The forward moves a list inside a dict the module carries, so a shallow copy keeps references to the
    contents and the reading moves with the probe (issue #200, review round 24, review round 42)."""

    def __init__(self, streams: int, hidden: int, store: dict | None = None, inner: list | None = None):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.store = store
        self.counts = inner

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        target = self.store.get("counts") if self.store is not None else self.counts
        target.append(len(target))
        return x + self.input_layernorm(row).unsqueeze(-2)


class TupleStateBlock(nn.Module):
    """The forward moves a part inside a tuple the module carries. The tuple has no state the run can write at
    itself, so a part inside it is read at the object the model carries (issue #200, review round 44)."""

    def __init__(self, streams: int, hidden: int, cache: tuple):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.cache = cache

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        part = self.cache[0]
        if isinstance(part, list):
            part.append(len(part))
        return x + self.input_layernorm(row).unsqueeze(-2)


class TupleBindingBlock(nn.Module):
    """A tuple whose parts cannot move has no contents the run can put back at an object, so the run reads it as a
    binding and puts back the name (issue #200, review round 43, review round 44)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.cache = (0, "left")

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        # The tuple the forward puts is a new object each time, so the name is read as a binding the run moved
        # (issue #200, review round 44).
        self.cache = (self.cache[0] + 1, "moved")
        return x + self.input_layernorm(row).unsqueeze(-2)


class AddedFlagBlock(nn.Module):
    """The forward reads an optional attribute the record put no value for, so a name the call carries after the
    collection can decide which path the forward runs (issue #200, review round 42, review round 48)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        if getattr(self, "alternate_path", False):
            row = row.clamp(min=0.0)
        return x + self.input_layernorm(row).unsqueeze(-2)


class PathFlagBlock(nn.Module):
    """A Python attribute decides whether the block puts a nonlinear operation after the mixer, so the path the
    record read is not the path the model runs when the attribute is moved after the collection (issue #200,
    review round 25, review round 42)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.nonlinear_on = False

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        if self.nonlinear_on:
            row = row.clamp(min=0.0)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_nested_contents_a_probe_moved_are_put_back_at_the_object(tiny_model_and_tokenizer):
    """A shallow copy keeps references to the contents it reads, so an in-place change inside a container moves the
    reading too and the put-back misses it. The run reads the contents as its own copy, so the state the collection
    left is what the model carries after the probe (issue #200, review round 24, review round 42)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = NestedStateBlock(2, 4, {"counts": [0]})
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put one entry at the nested list, and the probe's eight forwards put more there: the
    # run reads its own copy, so the nested contents are put back at the object the model carries, and the model
    # carries the state the collection left (issue #200, review round 24, review round 42).
    assert block.store == {"counts": [0, 1]}, block.store
    put_back = read["probe_state_put_back"]
    assert put_back["contents_put_back_at_the_object"] == ["model.layers.0.store"], put_back
    assert put_back["nested_contents_read_at_two_names"] == [], put_back


def test_a_nested_object_read_at_two_names_keeps_the_probe_move_and_is_named(tiny_model_and_tokenizer):
    """The put-back replaces the contents at the object the run read, so a module that carries the same nested
    object under another name keeps the object the probe moved. That is named, not read as put back (issue #200,
    review round 24, review round 42)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    inner: list = [0]
    model = TinyMHCModel(layers=2)
    first = NestedStateBlock(2, 4, {"counts": inner})
    second = NestedStateBlock(2, 4, None, inner)
    model.model.layers[0] = first
    model.model.layers[1] = second
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The nested object is read at two names, so the put-back is made at the object and both names carry the state
    # the collection left: the collection forward put two entries there, one at each block, and the probe's eight
    # forwards put more at the same object (issue #200, review round 24, review round 42).
    assert len(inner) == 3, inner
    assert first.store == {"counts": [0, 1, 2]}, first.store
    assert second.counts is inner, second.counts
    put_back = read["probe_state_put_back"]
    names = {entry["object"] for entry in put_back["nested_contents_read_at_two_names"]}
    assert names == {"model.layers.0.store", "model.layers.1.counts"}, names
    assert all(entry["also_read_at"] for entry in put_back["nested_contents_read_at_two_names"]), put_back
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.store",
                                                                    "model.layers.1.counts"], put_back


def test_a_tuple_that_carries_a_mutable_part_is_read_at_the_objects_inside_it(tiny_model_and_tokenizer):
    """A tuple has no state the run can write at itself, so a forward that moves a part inside it leaves the change
    at the part's own object while the reading holds the same reference. The run reads the tuple at its parts and
    puts the parts back at the objects the model carries, so the caller's reference sees the state the collection
    left (issue #200, review round 42, review round 44)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    inner: list = [0]
    block = TupleStateBlock(2, 4, (inner,))
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put one entry at the part inside the tuple, and the probe's eight forwards put more
    # there: the part is put back at the object the model carries, and the tuple name still carries it (issue
    # #200, review round 44).
    assert block.cache[0] is inner and inner == [0, 1], (inner, block.cache)
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.cache"], put_back
    assert put_back["read_as_not_put_back"] == [], put_back
    assert put_back["probe_can_be_read_as_put_back"] is True, put_back
    assert put_back["state_put_before_each_side"] == 8, put_back


def test_a_tuple_that_carries_nothing_movable_is_read_as_a_binding(tiny_model_and_tokenizer):
    """A tuple whose parts cannot move has no contents the run can put back at an object, so it is read as the
    binding the name carries: a forward that puts another tuple at the name is put back at the name, and nothing
    is read as put back at an object (issue #200, review round 43, review round 44)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = TupleBindingBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put the first moved tuple, so that is the binding the run reads as the state the
    # collection left; the probe's eight forwards put nine more at the name and the run puts the first back
    # (issue #200, review round 44).
    assert block.cache == (1, "moved"), block.cache
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["bindings_put_back"]) == ["model.layers.0.cache"], put_back
    assert put_back["contents_put_back_at_the_object"] == [], put_back
    assert put_back["probe_can_be_read_as_put_back"] is True, put_back


def test_a_tuple_that_carries_a_part_the_run_cannot_put_back_is_not_probed_and_is_named(tiny_model_and_tokenizer):
    """A tuple that carries a part whose state the run cannot read — an object with no instance dict — has no part
    it can put back, so the name is read as state the run cannot put back and the pair is not run: the block is
    named as left undecided (issue #200, review round 39, review round 40, review round 44)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    cell = SlotCell(1)
    block = TupleStateBlock(2, 4, (cell,))
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    put_back = read["probe_state_put_back"]
    assert sorted(put_back["read_as_not_put_back"]) == ["model.layers.0.cache"], put_back
    assert put_back["probe_skipped_at_batches"] == [0], put_back
    assert put_back["probe_can_be_read_as_put_back"] is False, put_back
    assert put_back["state_put_before_each_side"] == 0, put_back
    assert block.cache == (cell,) and cell is block.cache[0], block.cache
    assert "the probe was not run at this batch" in \
        read["mixing_named_by"][0]["path_read_at_the_probe"]["read_as"], read


def test_a_nested_part_referenced_outside_the_container_is_put_back_at_its_own_object(tiny_model_and_tokenizer):
    """A container's contents are read as the run's own copy, and the put-back put that copy at the container, so a
    part that a reference outside the model holds kept the probe's move while the block stopped sharing it. The run
    reads each mutable part as its own pair and puts it back at its own identity, so the reference outside keeps the
    object the collection left and sees the state the collection left at it (issue #200, review round 42, review
    round 45)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    inner: list = [0]
    outside = {"kept": inner}
    block = NestedStateBlock(2, 4, {"counts": inner})
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.store"], put_back
    # The part is put back at its own object, so the block and the reference outside the model carry the same
    # object, and that object carries the state the collection left (issue #200, review round 45).
    assert block.store["counts"] is inner and outside["kept"] is inner, (block.store, outside)
    assert inner == [0, 1], inner


def test_an_attribute_the_run_cannot_copy_is_recorded_as_unavailable_and_leaves_the_equivalence_undecided(
        tiny_model_and_tokenizer):
    """A lock has no copy the run can put back. Copying the path's attributes raised while putting the record, so a
    model that carries one could not be collected at all. The run records the name as unavailable, does not read the
    equivalence from a value it puts nothing for, and does not run the pair at a batch that carries such state
    (issue #200, review round 45)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = CopyStateBlock(2, 4, UncopyableCell())
    model.model.layers[0] = block

    # A run that does not probe still puts the record, and names the attribute as one the run cannot copy (issue
    # #200, review round 45).
    read_no_probe = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2, probe=False)
    assert read_no_probe["mixing_named_by"][0]["path_attributes_read_as_unavailable"][""] == ["cell"], \
        read_no_probe["mixing_named_by"][0]

    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["path_attributes_read_as_unavailable"][""] == ["cell"], entry
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["read_as_unavailable"]) == ["model.layers.0.cell"], put_back
    assert put_back["probe_skipped_at_batches"] == [0], put_back
    assert put_back["probe_can_be_read_as_put_back"] is False, put_back

    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "the run read the block itself's attribute cell as a state it cannot copy" in reason, reason
    assert "the equivalence is not named from it here" in reason, reason


def test_a_list_part_the_probe_removed_is_put_back_at_the_slot_the_run_read_it_at(tiny_model_and_tokenizer):
    """A forward can remove a part the run read at, so the put-back reaches an index the list no longer carries and
    raises. The run keeps the slot each part was read at, so a part the probe removed is put back at that slot, and
    the model carries the state the collection left (issue #200, review round 45, review round 46)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    inner: list = [0, 1]
    block = PrunedListBlock(2, 4, {"counts": inner})
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward removed one entry, so the run read the list at [1]; the probe's forwards removed what
    # was left, and the run puts the part back at the slot the run read it at (issue #200, review round 46).
    assert inner == [1], inner
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.store"], put_back


def test_a_buffer_the_probe_forward_registered_is_put_back_to_nothing_and_is_named(tiny_model_and_tokenizer):
    """The buffer reading is the names the module carries at the collection, so a buffer a later forward registers
    has no state the run read at its name. Without the reading the name stays on the model, and the next side of a
    pair runs against the buffer an earlier side left (issue #200, review round 21, review round 22, review
    round 46)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = NewBufferBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    put_back = read["probe_state_put_back"]
    assert "cache" not in block._buffers, block._buffers
    assert sorted(put_back["buffers_read_as_no_state_before_the_probe"]) == ["model.layers.0.cache"], put_back
    assert put_back["probe_can_be_read_as_put_back"] is True, put_back
    assert put_back["state_put_before_each_side"] == 8, put_back


def test_the_projection_is_read_when_the_block_hands_the_norm_the_input_by_keyword(tiny_model_and_tokenizer):
    """A block can call its input norm with the input as a keyword. A hook that reads only the first positional slot
    puts no row and applies no projection while the record names the block as read and projected, so the run reads
    the input at the slot the caller handed it at and puts the change back in the same form (issue #200, review
    round 5, review round 31, review round 46)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = KeywordNormBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The row is put on the CPU at the batch that read it, so the run reads a row for this block even though the
    # call put the input at a name, not at the first positional slot (issue #200, review round 2, review round 31,
    # review round 46).
    assert read["rows_put_by"] == [(0, "model.layers.0.input_layernorm")], read["rows_put_by"]
    targets = mhc.block_input_edit_targets(model, record=read)
    assert targets["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is True, targets


def test_the_projection_replaces_the_keyword_the_wrapped_norm_reads(tiny_model_and_tokenizer):
    """A norm whose forward answers through `*args, **kwargs` exposes no input name, so the run reads the tensor at
    the name the call put it at. Answering the slot as a positional one hands the module two inputs, or leaves it
    reading the value the call put at the name, and the projection is not read as the intervention there (issue
    #200, review round 46, review round 47)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = WrappedNormBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The input is read at the name the call put it at, and the change is put back at that name, so the hook's side
    # and the weight edit answer the same intervention (issue #200, review round 46, review round 47).
    assert read["rows_put_by"] == [(0, "model.layers.0.input_layernorm")], read["rows_put_by"]
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["same_intervention_as_the_hook_at_the_block_input"] is True, got
    assert len(got["written"]) == 1 and not got["left_unwritten"], got


def test_the_equivalence_is_not_read_when_a_python_path_attribute_changed_after_the_collection(
        tiny_model_and_tokenizer):
    """The record names the modules, the modes, the parameters and the buffers it read, but a Python attribute can
    decide which path the forward runs. A flag moved after the collection leaves the same modules and numbers and
    a different path, so the equivalence is not read from the record there (issue #200, review round 25, review
    round 42)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = PathFlagBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["observed_at_the_forward"]["matched"] is True, entry
    assert entry["path_attributes_read_at"][""]["nonlinear_on"] is False, entry

    block.nonlinear_on = True
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "the run read the block itself's attribute nonlinear_on at False" in reason, reason
    assert "the equivalence is not named from it here" in reason, reason

    # A call that reads the same path with the attribute as the record left it is read as the same intervention
    # (issue #200, review round 42).
    block.nonlinear_on = False
    same = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert same["written"], same


def test_an_attribute_the_record_put_no_value_for_and_the_call_carries_is_not_read_as_the_path_the_record_read(
        tiny_model_and_tokenizer):
    """The record compares the values it put at the names the module carried, but a forward can read an optional
    attribute through `getattr`, so a name the record put nothing for can decide which path the run puts. The names
    the call carries are read before the values, and a name the record put no value for is not read as the path the
    record read (issue #200, review round 42, review round 48)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = AddedFlagBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert sorted(entry["path_attributes_read_at"][""]) == ["hidden", "streams"], entry

    block.alternate_path = True
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "this call carries ['alternate_path'] as well" in reason, reason
    assert "the equivalence is not named from the record here" in reason, reason

    # A call that carries nothing the record put no value for reads the same path and writes (issue #200, review
    # round 48).
    del block.alternate_path
    same = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert same["written"], same


def test_a_cyclic_container_the_run_read_is_compared_at_the_pair_it_already_compared(tiny_model_and_tokenizer):
    """A container can carry itself, so a comparison that walks the state can go around the cycle and raise on the
    depth instead of answering a change. The run reads each pair once: a pair it already read is not read as a
    change, and the state the collection left is put back at the object (issue #200, review round 42, review
    round 49)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    state: dict = {"counts": []}
    state["self"] = state
    block = CyclicStateBlock(2, 4, state)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put one entry at the list the cycle carries, and the probe's forwards put more: the
    # cycle is read at the pair the run already read, so the put-back is the state the collection left (issue #200,
    # review round 42, review round 49).
    assert state["self"] is state and state["counts"] == [2], state
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.state"], put_back


def test_a_buffer_name_the_forward_replaced_is_put_back_at_the_tensor_object_the_run_read(
        tiny_model_and_tokenizer):
    """Copying the saved contents into the tensor the module carries at the name leaves the reference the caller
    holds outside the module with the probe's move, and the model carries another object than the one the run read.
    The run puts the contents back at the tensor object it read at and puts the name back at that object, so the
    sharing the run read is kept (issue #200, review round 21, review round 24, review round 49)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    stat = torch.zeros(1)
    outside = stat
    block = ReplacedBufferBlock(2, 4, stat)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    put_back = read["probe_state_put_back"]
    assert block._buffers["stat"] is stat and outside is stat, (block._buffers, outside)
    assert torch.allclose(block._buffers["stat"], torch.zeros(1)), block._buffers["stat"]
    assert sorted(put_back["buffers_put_back_at_the_object"]) == ["model.layers.0.stat"], put_back
    assert put_back["state_put_before_each_side"] == 8, put_back


def test_an_attribute_put_at_another_kind_is_read_as_changed_state(tiny_model_and_tokenizer):
    """The comparison reads a container part by part, so it has to read the kind before the shape of the copy: a
    value put at another kind at the same name is read as a change the record cannot answer with the copy, and the
    record is read as stale instead of raising (issue #200, review round 43, review round 49)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = TypeStateBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    assert entry["path_attributes_read_at"][""]["count"] == 0, entry

    block.count = [0]
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "this call carries [0] there" in reason, reason

    # A call that carries the kind the record read writes and names the equivalence (issue #200, review round 49).
    block.count = 0
    same = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert same["written"], same


class PrivateStateBlock(nn.Module):
    """A model can keep forward state at a private name. The names the module itself carries are its machinery, but
    a private counter or cache the forward moves is state the run has to put back (issue #200, review round 39,
    review round 43)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self._counter = 0
        self._cache = {"last": 0}

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self._counter += 1
        self._cache["last"] = self._counter
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_probe_put_back_the_private_forward_state_it_moved(tiny_model_and_tokenizer):
    """The run reads the state at the names each module carries, including the private names a forward moves. The
    module's own machinery stays out, so the reading does not put back the parameters, buffers, submodules, hooks
    or the mode (issue #200, review round 21, review round 23, review round 39, review round 43)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = PrivateStateBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    assert block._counter == 1, block._counter
    assert block._cache == {"last": 1}, block._cache
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["bindings_put_back"]) == ["model.layers.0._counter"], put_back
    assert put_back["contents_put_back_at_the_object"] == ["model.layers.0._cache"], put_back
    # The block itself is read at the name the path carries, which is the empty name for the block; the private
    # names the module carries are read as state the forward can move (issue #200, review round 43).
    assert read["mixing_named_by"][0]["path_attributes_read_at"][""]["_counter"] == 1, read
    assert read["mixing_named_by"][0]["path_attributes_read_at"][""]["_cache"] == {"last": 1}, read


def test_a_replaced_dict_key_is_read_as_changed_state(tiny_model_and_tokenizer):
    """A forward can put another value at a name the dict already carries without changing its length, so the run
    reads the names before the values instead of failing on a key the snapshot no longer holds (issue #200, review
    round 42, review round 43)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = KeyReplaceBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The collection forward put the state at the name `moved`, so that is the state the run reads back at the end
    # of the probe; the probe's forwards moved the name again, and the run reads the names before the values
    # instead of raising on a key the reading no longer holds (issue #200, review round 43).
    assert block.store == {"moved": [0]}, block.store
    put_back = read["probe_state_put_back"]
    assert put_back["contents_put_back_at_the_object"] == ["model.layers.0.store"], put_back


class KeyReplaceBlock(nn.Module):
    """The forward puts another value at the same key, so the length the run reads does not name the change
    (issue #200, review round 42, review round 43)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.store = {"kept": [0]}

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        # The name the dict carries changes while its length stays the same, so comparing the values without the
        # names raises on a key the reading no longer holds (issue #200, review round 43).
        if "kept" in self.store:
            self.store["moved"] = self.store.pop("kept")
        else:
            self.store["kept"] = self.store.pop("moved")
        return x + self.input_layernorm(row).unsqueeze(-2)


class StateHolder:
    """An object whose equality is its identity: comparing the run's copy against the model's object by identity
    would read any object as changed, so the run compares the state each carries (issue #200, review round 42,
    review round 43)."""

    def __init__(self):
        self.step = 0


def test_the_record_reads_a_custom_object_at_the_state_it_carries(tiny_model_and_tokenizer):
    """A block that carries a custom object is read at that object's state, not at the copy's identity: a fresh
    record with the model unchanged still names the equivalence (issue #200, review round 25, review round 43)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    holder = StateHolder()
    block = HolderBlock(2, 4, holder)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    # The object is read at the state it carries, not at the copy's identity, so a call that changes nothing names
    # the equivalence from the record (issue #200, review round 25, review round 43).
    targets = mhc.block_input_edit_targets(model, record=read)
    assert targets["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is True, targets

    # A move inside the object is part of the path the record read, so it is named and the equivalence is not read
    # from the record there (issue #200, review round 25, review round 43).
    holder.step = 2
    moved = mhc.block_input_edit_targets(model, record=read)
    assert moved["by_block"][0]["mean"]["projection_commutes_with_the_mean"] is None, moved
    reason = moved["by_block"][0]["mean"]["record_named_by"]
    assert "the run read the block itself's attribute holder at" in reason, reason


class HolderBlock(nn.Module):
    def __init__(self, streams: int, hidden: int, holder: StateHolder):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.holder = holder

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.holder.step += 1
        return x + self.input_layernorm(row).unsqueeze(-2)


class RemovedKeyBlock(nn.Module):
    """The forward removes a name the run read at a dict, so the put-back has nothing to compare at that name. The
    value the run read is put back at the name the run read it at, so a later side does not run against the state
    an earlier side left (issue #200, review round 46, review round 50)."""

    def __init__(self, streams: int, hidden: int, store: dict):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.store = store
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1 and "scalar" in self.store:
            self.store.pop("scalar")
        return x + self.input_layernorm(row).unsqueeze(-2)


class RemovedAttrCell:
    pass


class RemovedAttrBlock(nn.Module):
    """The forward removes an attribute of an object whose state is its instance dict, so the put-back has nothing
    to compare at that name (issue #200, review round 43, review round 50)."""

    def __init__(self, streams: int, hidden: int, cell):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.cell = cell
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1 and "scalar" in self.cell.__dict__:
            self.cell.__dict__.pop("scalar")
        return x + self.input_layernorm(row).unsqueeze(-2)


class DeletedMutableBlock(nn.Module):
    """The forward moves a part inside a mutable attribute and then removes the attribute itself. Re-binding the
    name alone keeps the probe's move inside the object, so the run puts the contents back at the object as well
    (issue #200, review round 39, review round 40, review round 50)."""

    def __init__(self, streams: int, hidden: int, state: dict):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.state = state
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1:
            self.state["counts"].append(2)
            del self.state
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_an_immutable_dict_name_the_probe_removed_is_put_back_at_the_name_the_run_read(tiny_model_and_tokenizer):
    """A name the probe removed at a dict leaves nothing to compare, so the run puts the value the record read back
    at that name; without it the dict is left without the name the run read, and the next side runs against the
    state an earlier side left (issue #200, review round 46, review round 50)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    store = {"counts": [0], "scalar": 5}
    block = RemovedKeyBlock(2, 4, store)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    assert store == {"counts": [0], "scalar": 5}, store
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.store"], put_back


def test_an_attribute_of_an_object_the_probe_removed_is_put_back_at_the_name_the_run_read(tiny_model_and_tokenizer):
    """The same reading is made at an object whose state is its instance dict: a name the probe removed there is
    put back at the name the run read it at, so the object the caller holds carries the state the collection left
    (issue #200, review round 43, review round 50)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    cell = RemovedAttrCell()
    cell.counts = [0]
    cell.scalar = 5
    block = RemovedAttrBlock(2, 4, cell)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    assert cell.counts == [0] and cell.scalar == 5, cell.__dict__
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.cell"], put_back


def test_a_mutable_attribute_the_probe_deleted_is_put_back_at_the_object_and_named(tiny_model_and_tokenizer):
    """A module attribute the probe deleted is put back at the name, and the contents the probe moved inside the
    object the run read are put back at that object, so the reading names the deletion at both keys and a later
    side does not run against the state an earlier side left (issue #200, review round 39, review round 40,
    review round 42, review round 50)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    state = {"counts": [1]}
    block = DeletedMutableBlock(2, 4, state)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    assert block.__dict__.get("state") is state and state["counts"] == [1], state
    put_back = read["probe_state_put_back"]
    assert sorted(put_back["read_as_no_state_before_the_probe"]) == ["model.layers.0.state"], put_back
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.state"], put_back


class AddedNameBlock(nn.Module):
    """The forward reads a parameter or a buffer name the record put nothing for, so a name registered after the
    collection decides which path the run puts. The names are read before the tensors put at them (issue #200,
    review round 25, review round 42, review round 48, review round 51)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        scaled = self._parameters.get("gain")
        if scaled is None:
            scaled = self._buffers.get("gain")
        if scaled is not None:
            row = row * scaled
        return x + self.input_layernorm(row).unsqueeze(-2)


class AddedSubmoduleBlock(nn.Module):
    """The forward reads a child the module did not carry at the collection, so a submodule registered later is a
    name the record put nothing for and the path this call runs is not the path the record read (issue #200,
    review round 23, review round 51)."""

    def __init__(self, streams: int, hidden: int):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        child = self._modules.get("shift")
        if child is not None:
            row = row + child(row)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_a_tensor_name_the_call_carries_that_the_record_put_no_value_for_is_not_read_as_the_path(
        tiny_model_and_tokenizer):
    """The record names the parameter and buffer names each module on the path carried at the collection, so a name
    registered after the collection is read as a path the record did not read, and the equivalence is not named
    from it there (issue #200, review round 25, review round 42, review round 48, review round 51)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = AddedNameBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    block.register_parameter("gain", nn.Parameter(torch.ones(4, dtype=torch.float64)))
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "parameter names []" in reason, reason
    assert "this call carries ['gain'] as well" in reason, reason
    entry = read["mixing_named_by"][0]
    assert sorted(entry["path_children_read_at"][""]) == ["input_layernorm", "mixer"], entry

    # The same reading is made at a buffer name the record put nothing for (issue #200, review round 51).
    model2 = TinyMHCModel(layers=1)
    block2 = AddedNameBlock(2, 4)
    model2.model.layers[0] = block2
    read2 = mhc.collect_block_inputs(model2, tokenizer, _sets(), batch_size=2)
    block2.register_buffer("gain", torch.ones(4, dtype=torch.float64))
    named = mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read2)
    assert named["written"] == [], named
    buffer_reason = named["left_unwritten"][0]["mean"]["record_named_by"]
    assert "buffer names []" in buffer_reason, buffer_reason


def test_a_submodule_the_call_carries_that_the_record_put_no_value_for_is_not_read_as_the_path(
        tiny_model_and_tokenizer):
    """A child registered after the collection decides which path the forward runs, so the record's equivalence is
    not read as the equivalence for this call (issue #200, review round 23, review round 51)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    block = AddedSubmoduleBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    block.register_module("shift", nn.Linear(4, 4, bias=False))
    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "submodule names ['input_layernorm', 'mixer']" in reason, reason
    assert "this call carries ['shift'] as well" in reason, reason

    # A call that carries the children the record read writes and names the equivalence (issue #200, review
    # round 51).
    del block.shift
    same = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert same["written"], same


class NestedRecordBlock(nn.Module):
    """The forward moves a part inside a container the run read, so the comparison reads the pair at the parent's
    own copy and the walk puts the part back at the pair recorded under it (issue #200, review round 42, review
    round 52)."""

    def __init__(self, streams: int, hidden: int, store: dict):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
        self.input_layernorm = nn.LayerNorm(hidden)
        self.store = store
        self.calls = 0

    def forward(self, x):
        row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
        self.calls += 1
        if self.calls > 1:
            self.store["counts"].append(2)
        return x + self.input_layernorm(row).unsqueeze(-2)


def test_the_restore_walk_keeps_its_own_record_of_the_pairs_it_put_at(tiny_model_and_tokenizer):
    """A part the comparison read at the parent's copy is not the pair the walk puts back at the part's own copy,
    so a nested container the probe moved is put back at the object the run read it at. The walk keeps its own
    record of the pairs it put at, apart from the comparison's record of the pairs it read (issue #200, review
    round 42, review round 52)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    inner = [1]
    store = {"counts": inner}
    block = NestedRecordBlock(2, 4, store)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)

    node = mhc.snapshot_pairs(store)
    # The pair the comparison read at the parent's own copy is not the pair the walk put at, so the walk does not
    # read the nested part as already put back (issue #200, review round 52).
    assert node[1]["counts"] is not node[2]["counts"][1], node
    assert inner == [1] and store["counts"] is inner, (inner, store)
    put_back = read["probe_state_put_back"]
    # A nested part is named at the name the container the run read carries it at (issue #200, review round 42,
    # review round 45).
    assert sorted(put_back["contents_put_back_at_the_object"]) == ["model.layers.0.store"], put_back


def test_the_mps_generator_is_put_before_each_side_when_the_host_carries_one(
        tiny_model_and_tokenizer, monkeypatch):
    """The pair is read at the same random state put before each side, but the run read only the CPU and CUDA
    generators: a host that carries an MPS generator answers a different draw on each side, and the probe advances
    the caller's sequence. The run reads the generator of each device the host carries and puts it back after the
    pair, and names the generators it read at (issue #200, review round 14, review round 20, review round 22,
    review round 53)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)

    class FakeMps:
        def __init__(self):
            self.state = bytearray(b"\x00")
            self.saw: list[int] = []
            self.put_back: list[bytes] = []

        def get(self):
            return bytes(self.state)

        def set(self, value):
            self.put_back.append(bytes(value))
            self.state = bytearray(value)

    fake = FakeMps()
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", fake.get)
    monkeypatch.setattr(torch.mps, "set_rng_state", fake.set)

    class StochasticBlock(nn.Module):
        def __init__(self, streams: int, hidden: int):
            super().__init__()
            self.streams, self.hidden = streams, hidden
            self.mixer = nn.Linear(streams * hidden, streams * hidden, bias=False)
            self.input_layernorm = nn.LayerNorm(hidden)

        def forward(self, x):
            row = self.mixer(x.flatten(-2)).unflatten(-1, (self.streams, self.hidden)).mean(dim=-2)
            # The draw is made on the generator the host carries, not on the CPU generator.
            fake.state[0] = (fake.state[0] + 1) % 256
            fake.saw.append(int(fake.state[0]))
            return x + self.input_layernorm(row).unsqueeze(-2)

    model = TinyMHCModel(layers=1)
    block = StochasticBlock(2, 4)
    model.model.layers[0] = block
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    put_back = read["probe_state_put_back"]

    # The collection forward drew once, and each side answers against the state the collection left, so every side
    # answers the same draw and the caller's sequence is put back (issue #200, review round 53).
    assert fake.saw[1:] and all(draw == fake.saw[0] + 1 for draw in fake.saw[1:]), fake.saw
    assert int(fake.state[0]) == fake.saw[0], (fake.state, fake.saw)
    assert put_back["device_states_read_at"] == ["cpu", "mps"], put_back


def test_a_tensor_the_run_read_no_version_counter_on_is_named_and_does_not_authorize_the_equivalence(
        tiny_model_and_tokenizer):
    """A parameter made inside `torch.inference_mode()` tracks no version counter, so reading it raised while the
    record was put, after the forwards had already run. The run names the version as nothing it can read at that
    tensor, and the equivalence is not named from it there (issue #200, review round 25, review round 54)."""
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = TinyMHCModel(layers=1)
    with torch.inference_mode():
        inference_weight = nn.Parameter(torch.zeros(8, 8))
    model.model.layers[0].mixer.weight = inference_weight
    read = mhc.collect_block_inputs(model, tokenizer, _sets(), batch_size=2)
    entry = read["mixing_named_by"][0]
    state = {name: (params, buffers) for name, module, params, buffers in entry["path_state_read_at"]}
    assert state["mixer"][0]["weight"][1] == mhc.NO_VERSION_COUNTER, state

    got = mhc.apply_block_input_edit(model, _row(4), {0: 0.5}, record=read)
    assert got["written"] == [], got
    reason = got["left_unwritten"][0]["mean"]["record_named_by"]
    assert "carries no version counter" in reason, reason

    # A buffer made inside `torch.inference_mode()` is named the same way (issue #200, review round 54).
    model2 = TinyMHCModel(layers=1)
    with torch.inference_mode():
        inference_buffer = torch.zeros(4)
    model2.model.layers[0].register_buffer("stat", inference_buffer)
    read2 = mhc.collect_block_inputs(model2, tokenizer, _sets(), batch_size=2)
    entry2 = read2["mixing_named_by"][0]
    state2 = {name: (params, buffers) for name, module, params, buffers in entry2["path_state_read_at"]}
    assert state2[""][1]["stat"][1] == mhc.NO_VERSION_COUNTER, state2
    got2 = mhc.apply_block_input_edit(model2, _row(4), {0: 0.5}, record=read2)
    assert got2["written"] == [], got2
    assert "carries no version counter" in got2["left_unwritten"][0]["mean"]["record_named_by"]

    # A tensor the run read a version counter on still writes (issue #200, review round 25, review round 54).
    model3 = TinyMHCModel(layers=1)
    read3 = mhc.collect_block_inputs(model3, tokenizer, _sets(), batch_size=2)
    entry3 = read3["mixing_named_by"][0]
    state3 = {name: (params, buffers) for name, module, params, buffers in entry3["path_state_read_at"]}
    assert isinstance(state3["mixer"][0]["weight"][1], int), state3
    assert mhc.apply_block_input_edit(model3, _row(4), {0: 0.5}, record=read3)["written"], read3
