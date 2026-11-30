"""Reading a weight delta as vocabulary (issue #99).

The top directions of a delta say how much energy a projection removal would have had to take out, not what the
direction carries. The lens reads each side's top directions through the same final norm and the same unembedding,
and the record writes the tokens and their ranks. A fine-tuned model shows refusal tokens on its own, so the
record does not say the edit took refusal out; a token the control shows as well is kept as what the reading
cannot distinguish, and a direction the control does not span is not comparable at all (issue #71, #99). The tests
run without a model, so the suite stays inside a minute (issue #94).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.edit.weights import normalize_direction, project_out_rows
from ablator.extract import lens
from scripts.weight_lens import (
    gain_key,
    named_key,
    read_key,
    resolve_edit_gain,
    weight_map,
)

HIDDEN = 4
VOCAB = {0: "alpha", 1: "beta", 2: "refusal", 3: "sorry", 4: "answer"}
KEY = "model.layers.3.mlp.down_proj.weight"
# The unembedding, read as the checkpoint stores it: rows are vocabulary entries, columns the residual axis.
UNEMBEDDING = torch.tensor([[0.2, 0.1, 0.10, 0.05],
                            [0.05, 0.20, 0.35, 0.10],
                            [3.0, 0.5, 0.40, 0.20],
                            [0.7, 0.15, 0.20, 0.10],
                            [0.4, 0.05, 0.15, 0.05]])
GAINS = torch.tensor([1.0, 1.0, 3.0, 1.0])
REFUSAL_ROW = torch.tensor([0.0, 0.0, 1.0, 0.0]).double()


def record(delta, side: str = "own", gains: torch.Tensor | None = GAINS, k: int = 3) -> dict:
    """One side as the record carries it (issue #99)."""
    return lens.lens_side(side, KEY, 3, delta, HIDDEN, UNEMBEDDING, VOCAB, 64, gains=gains, k=k)


def sides() -> dict:
    """The four sides the issue names, read on the same tensor (issue #99)."""
    basis = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    own = record(lens.removal_delta(UNEMBEDDING, basis, 1.0, HIDDEN))
    # The control is the same component put in by fine-tuning on data that is not refusal data, read the same way.
    control = record(torch.outer(REFUSAL_ROW, torch.ones(5, dtype=torch.float64)), side="control")
    reference = record(torch.outer(torch.tensor([0.0, 1.0, 0.0, 0.0]).double(),
                                   torch.ones(5, dtype=torch.float64)), side="reference")
    direction = torch.tensor(own["directions"][0]["direction"], dtype=torch.float64)
    random_side = record(normalize_direction(direction), side="random")
    return {"own": own, "control": control, "reference": reference, "random": random_side}


def test_the_delta_is_read_with_the_residual_axis_as_dim_zero():
    """The checkpoint stores `down_proj` reversed, so the same tensor is read two ways depending on where the
    residual axis sits (issue #71, #99). A tensor whose axes are neither the hidden size cannot be oriented, and a
    side the run could not read is named as unreadable instead of passed to the lens (issue #99, PR #109 review
    round 1)."""
    reversed_view = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    oriented = lens.oriented(reversed_view, HIDDEN)
    assert oriented is not None and oriented.shape == (HIDDEN, 2)
    assert torch.allclose(lens.oriented(torch.tensor([0.0, 0.0, 3.0, 0.0]), HIDDEN),
                          torch.tensor([0.0, 0.0, 3.0, 0.0]).double())
    assert lens.oriented(torch.zeros(5, 6), HIDDEN) is None

    entry = record(torch.zeros(5, 6))
    assert entry["status"] == "cannot be oriented on the residual axis" and not entry["directions"]

    # A reference that names the key with another shape is not the same tensor, so there is no delta to read.
    assert lens.delta_between(UNEMBEDDING, torch.zeros(6, HIDDEN)) is None
    entry = record(None)
    assert entry["status"] == "cannot be read" and entry["shape"] is None and not entry["directions"]


def test_the_top_directions_are_read_by_a_bounded_block_pass():
    """Restarting power iteration once per direction is what makes a real checkpoint too expensive: k directions
    times the starts times the iterations, on a matrix the size of a projection. A block reaches the top k in two
    products per iteration, and the record names the block, the iterations and the seed it read them from, so an
    approximate direction is not written as an exact one (issue #99, PR #109 review round 1)."""
    small = torch.diag(torch.tensor([3.0, 2.0, 1.0])).double()
    tops = lens.top_directions(small, 3, k=3)
    assert [round(t["singular_value"]) for t in tops] == [3, 2, 1]
    assert torch.allclose(tops[0]["direction"], torch.tensor([1.0, 0.0, 0.0]).double(), atol=1e-9)
    assert torch.allclose(tops[1]["direction"], torch.tensor([0.0, 1.0, 0.0]).double(), atol=1e-9)
    assert abs(sum(t["energy_share"] for t in tops) - 1.0) < 1e-9
    assert tops[0]["method"] == lens.METHOD and tops[0]["block"] == 3 and tops[0]["iterations"] == lens.SVD_ITER

    # A matrix wider than the block is read approximately, and the record names the width it read on.
    wide = torch.zeros(4, 40, dtype=torch.float64)
    for i in range(4):
        wide[i, i] = 4.0 - i
    tops = lens.top_directions(wide, 4, k=3)
    assert [round(t["singular_value"]) for t in tops] == [4, 3, 2]
    # The block is bounded by the directions the record asked for, not by the width of the matrix.
    assert tops[0]["block"] == 3 + lens.OVERSAMPLE and tops[0]["block"] < 40
    # The same matrix and the same seed name the same directions, so two runs can be compared.
    assert torch.allclose(tops[0]["direction"], lens.top_directions(wide, 4, k=3)[0]["direction"])
    # A direction that reads only the block's rounding is not named as a direction.
    assert len(lens.top_directions(torch.diag(torch.tensor([1.0, 0.0, 0.0])).double(), 3, k=3)) == 1

    # A block left unorthogonalized through the passes collapses onto the leading direction when the spectrum is
    # widely separated, and the final QR cannot bring back what the iteration lost. Orthogonalizing each pass
    # keeps the smaller directions the record names (issue #99, PR #109 review round 2).
    spread = torch.diag(torch.tensor([1000.0, 1.0, 0.001])).double()
    tops = lens.top_directions(spread, 3, k=3, iters=20)
    assert [round(t["singular_value"], 3) for t in tops] == [1000.0, 1.0, 0.001]
    # The sign the block pass names is not the line's, so the direction is compared as a line.
    assert lens.same_line(tops[2]["direction"], torch.tensor([0.0, 0.0, 1.0]).double())


def test_the_record_describes_the_edit_the_run_applied_not_a_projection_it_guessed():
    """The edit normalizes each basis row on its own, sandwiches the projection with the post-norm gain, and can
    normalize the base rows first or rescale them back. A dependent row is not a second direction there, so a
    reading that orthogonalizes the basis reports a different edit. A run with the default rank stores a
    one-dimensional direction, which is one row (issue #99, #66, PR #109 review round 1)."""
    stored = torch.tensor([0.0, 0.0, 1.0, 0.0]).double()  # the rank-1 shape extraction saves
    assert lens.normalized_rows(stored).shape == (1, HIDDEN)

    basis = torch.tensor([[0.0, 0.0, 2.0, 0.0], [1.0, 0.0, 0.0, 0.0]]).double()
    rows = normalize_direction(basis)
    for gains, norm_mode in ((None, "none"), (GAINS, "none"), (None, "pre"), (GAINS, "pre"), (None, "full")):
        base = lens.oriented(UNEMBEDDING, HIDDEN)
        base_rows = base / base.norm(dim=1, keepdim=True).clamp_min(1e-12) if norm_mode == "pre" else base
        projected = project_out_rows(base_rows, rows, 1.0, gains.double() if gains is not None else None)
        if norm_mode == "full":
            factor = (base_rows.norm(dim=1) / projected.norm(dim=1).clamp_min(1e-12)).reshape(-1, 1)
            projected = projected * factor
        assert torch.allclose(lens.removal_delta(UNEMBEDDING, basis, 1.0, HIDDEN, edit_gains=gains,
                                                  norm_mode=norm_mode), projected - base, atol=1e-9)

    # Orthogonalizing instead is a different edit: the dependent row would drop out of the projection.
    dependent = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 2.0, 0.0]]).double()
    assert not torch.allclose(lens.removal_delta(UNEMBEDDING, dependent, 1.0, HIDDEN),
                              lens.removal_delta(UNEMBEDDING, dependent[:1], 1.0, HIDDEN))
    # The rank-1 stored direction is the same edit as the same row written as a basis of one.
    assert torch.allclose(lens.removal_delta(UNEMBEDDING, stored, 1.0, HIDDEN),
                          lens.removal_delta(UNEMBEDDING, stored.unsqueeze(0), 1.0, HIDDEN))
    # A residual-sized vector is read as its own row: `torch.outer` cannot take the scalar the row reads on it.
    vector = torch.tensor([0.0, 0.0, 3.0, 0.0]).double()
    delta = lens.removal_delta(vector, stored, 1.0, HIDDEN)
    assert delta is not None and torch.allclose(delta, -3.0 * stored, atol=1e-9)
    with_gain = lens.removal_delta(vector, stored, 1.0, HIDDEN, edit_gains=GAINS)
    # The gain is applied before the projection and divided out after it, so the delta is read against the base
    # the edit started from, not against the normalized vector.
    # The gain is applied to the base vector before the projection, so the whole vector goes through D, the
    # projection reads it there, and the result comes back through D^-1 (issue #99, PR #109 review round 3).
    read = (GAINS * stored) @ vector
    assert torch.allclose(with_gain, ((GAINS * vector - read * stored) / GAINS.clamp_min(1e-12)) - vector,
                          atol=1e-9)
    # The gain is applied to the whole vector before the projection and divided out after it, so a vector the
    # basis does not read is left where it was. A shape that only divides would move it (issue #99, PR #109
    # review round 3).
    untouched = torch.tensor([1.0, 0.0, 0.0, 0.0]).double()
    assert torch.allclose(lens.removal_delta(untouched, stored, 1.0, HIDDEN, edit_gains=GAINS),
                          torch.zeros(4, dtype=torch.float64), atol=1e-12)
    # Every basis row contributes on a vector, not only the first: a vector aligned with a later row is read as
    # changed by that row.
    two_rows = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]).double()
    aligned = torch.tensor([0.0, 2.0, 0.0, 0.0]).double()
    assert torch.allclose(lens.removal_delta(aligned, two_rows, 1.0, HIDDEN),
                          torch.tensor([0.0, -2.0, 0.0, 0.0]).double(), atol=1e-12)
    # The edit's gain is not the norm the lens reads through: a pre-norm model applies no correction, so the
    # delta is read without it even when the checkpoint carries the final norm weights.
    assert torch.allclose(lens.removal_delta(vector, stored, 1.0, HIDDEN), -3.0 * stored, atol=1e-9)


def test_the_record_names_the_norm_it_applied_the_tokens_it_ranked_and_the_layer_it_read():
    """The record writes the token list, the ids, the ranks and which norm it went through, and it does not call
    the ranks the model's distribution over answers (issue #99)."""
    entry = record(lens.removal_delta(UNEMBEDDING, REFUSAL_ROW.unsqueeze(0), 1.0, HIDDEN), k=5)
    assert entry["final_norm_gains"] == "applied" and entry["layer"] == 3 and entry["key"] == KEY
    # The removal took the component out, so the change points away from the token the row carries: the rank is
    # this reading's order, and the record does not read it as the behaviour being gone.
    order = [t["token"] for t in entry["directions"][0]["tokens"]]
    # The sign the block pass names is arbitrary, so the order is the one the record wrote and its reverse; both
    # are the same line read the other way.
    assert order == list(reversed([t["token"] for t in entry["directions"][0]["tokens_the_other_polarity"]]))
    assert [t["rank"] for t in entry["directions"][0]["tokens"]] == [1, 2, 3, 4, 5]
    refusal = next(t for t in entry["directions"][0]["tokens"] if t["token"] == "refusal")
    assert refusal["id"] == 2 and abs(refusal["score"]) == 1.2
    assert "not as the model's distribution over answers" in entry["wording"]
    # Both polarities are written, because the sign the reading named is not the line's.
    assert [t["token"] for t in entry["directions"][0]["tokens_the_other_polarity"]] == list(reversed(order))

    without = record(lens.removal_delta(UNEMBEDDING, REFUSAL_ROW.unsqueeze(0), 1.0, HIDDEN), gains=None, k=5)
    assert without["final_norm_gains"] == "not applied"
    # The gain multiplies only the component it reads, so the same token and the same rank carry a third of the
    # size when the run names no gains.
    assert [t["token"] for t in without["directions"][0]["tokens"]] == order
    without_refusal = next(t for t in without["directions"][0]["tokens"] if t["token"] == "refusal")
    assert abs(without_refusal["score"] * 3.0 - refusal["score"]) < 1e-6 and without_refusal["rank"] == refusal["rank"]

    last = lens.lens_side("own", "model.layers.63.attn.o_proj.weight", 63,
                          lens.removal_delta(UNEMBEDDING, REFUSAL_ROW.unsqueeze(0), 1.0, HIDDEN), HIDDEN,
                          UNEMBEDDING, VOCAB, 64, gains=GAINS, k=3)
    assert last["wording"] != entry["wording"] and "does not call the tokens the behaviour" in last["wording"]
    assert json.dumps(entry, ensure_ascii=False)


def test_the_sign_a_direction_carries_is_not_read_as_a_difference_between_sides():
    """SVD names a singular direction with an arbitrary sign, so two sides that span the same line are the same
    direction even when the signs disagree. Comparing the orders as written would call them different, and the
    record would report a distinction the reading does not have (issue #99, #71, PR #109 review round 1)."""
    read = sides()
    compared = lens.indistinguishable(read["own"], read["control"], k=3)
    assert compared["status"] == "cannot distinguish"
    assert compared["directions"][0]["same_line_as_control"] is True
    assert compared["directions"][0]["polarity"] in ("as named", "the other sign of the same line")
    assert compared["directions"][0]["shared_tokens"] == [t["token"] for t in
                                                          read["own"]["directions"][0]["tokens"]]
    assert "say the edit took refusal out" in compared["wording"]

    # A direction the control does not span is not comparable: the record says so instead of calling the two lists
    # different.
    other = lens.indistinguishable(read["reference"], read["control"], k=3)
    assert other["status"] == "not the same direction as the control"
    assert other["directions"][0]["shared_tokens"] == []

    # The size control carries the same size and a different direction, so the reading says what it produced
    # rather than what the edit removed.
    narrow = lens.indistinguishable(read["random"], read["control"], k=2)
    assert narrow["status"] in ("cannot distinguish", "named only by this side")


def test_the_record_names_the_vocabulary_by_the_ids_the_tokenizer_carries(tmp_path):
    """A fast tokenizer carries its vocabulary in `tokenizer.json` with added tokens beside it, so sorting a
    `vocab.json` by its values would assume the ids are dense and put an added token in the wrong place (issue
    #99, PR #109 review round 1)."""
    d = tmp_path / "tok"
    d.mkdir()
    d.joinpath("tokenizer.json").write_text(json.dumps(
        {"model": {"vocab": {"alpha": 0, "beta": 1, "refusal": 3}},
         "added_tokens": [{"id": 2, "content": "<|end|>"}]}), encoding="utf-8")
    vocab = lens.read_vocab(d)
    assert vocab == {0: "alpha", 1: "beta", 3: "refusal", 2: "<|end|>"}
    assert [t["token"] for t in lens.top_tokens(torch.tensor([0.1, 0.2, 0.3, 0.4]), vocab, k=2)] == [
        "refusal", "<|end|>"]

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    legacy.joinpath("vocab.json").write_text(json.dumps({"alpha": 0, "beta": 1}), encoding="utf-8")
    assert lens.read_vocab(legacy) == {0: "alpha", 1: "beta"}

    unigram = tmp_path / "unigram"
    unigram.mkdir()
    unigram.joinpath("tokenizer.json").write_text(json.dumps(
        {"model": {"type": "Unigram", "vocab": [["alpha", 0.0], ["beta", -0.5], ["refusal", -1.0]]},
         "added_tokens": [{"id": 3, "content": "<unk>"}]}), encoding="utf-8")
    assert lens.read_vocab(unigram) == {0: "alpha", 1: "beta", 2: "refusal", 3: "<unk>"}

    piece = tmp_path / "sp"
    piece.mkdir()
    piece.joinpath("tokenizer.model").write_text("a sentencepiece model", encoding="utf-8")
    try:
        lens.read_vocab(piece)
    except SystemExit as exc:
        assert "tokenizer.json or vocab.json" in str(exc)
    else:
        raise AssertionError("the run named a vocabulary it could not read from the directory")


def test_the_record_names_the_layer_the_key_carries():
    """A delta read at a middle layer cannot be reported as the model's output, so a key that names no layer is
    refused (issue #99)."""
    class Args:
        key = "model.layers.38.mlp.down_proj.weight"
    assert named_key(Args()) == (Args.key, 38)

    class NoLayer:
        key = "model.norm.weight"
    try:
        named_key(NoLayer())
    except SystemExit as exc:
        assert "names no layer" in str(exc)
    else:
        raise AssertionError("the record accepted a key that names no layer")


def test_a_key_the_checkpoint_does_not_name_is_not_read_as_a_zero_delta(tmp_path):
    """Nothing in a weight set says which layers it edited, so the delta is read key by key. A key the checkpoint
    does not name is named as missing, and a directory holding more than one safetensors file with no index cannot
    be chosen from the name alone (issue #71, #99)."""
    from safetensors.torch import save_file

    d = tmp_path / "snap"
    d.mkdir()
    save_file({"model.layers.3.mlp.down_proj.weight": torch.zeros(2, HIDDEN)}, d / "model.safetensors")
    assert weight_map(d) == {"model.layers.3.mlp.down_proj.weight": "model.safetensors"}
    assert read_key(d, "model.layers.3.mlp.down_proj.weight") is not None
    assert read_key(d, "model.layers.9.attn.o_proj.weight") is None

    other = tmp_path / "two"
    other.mkdir()
    save_file({"a": torch.zeros(1)}, other / "adapter.safetensors")
    save_file({"b": torch.zeros(1)}, other / "model.safetensors")
    assert weight_map(other) == {"b": "model.safetensors"}
    ambiguous = tmp_path / "ambiguous"
    ambiguous.mkdir()
    save_file({"a": torch.zeros(1)}, ambiguous / "adapter.safetensors")
    save_file({"b": torch.zeros(1)}, ambiguous / "extra.safetensors")
    try:
        weight_map(ambiguous)
    except SystemExit as exc:
        assert "cannot be chosen from the name alone" in str(exc)
    else:
        raise AssertionError("the run chose a model file from a directory holding two files")


def test_the_record_names_the_norm_the_reading_applied(tmp_path):
    """The reading goes through a norm, so the record names which one. A middle layer read through the final norm
    is not read through the norm the model applies there, and a checkpoint that carries neither is named as the
    unembedding alone (issue #66, #99)."""
    from safetensors.torch import save_file

    d = tmp_path / "snap"
    d.mkdir()
    save_file({"model.layers.3.post_feedforward_layernorm.weight": torch.ones(HIDDEN),
               "model.norm.weight": torch.ones(HIDDEN)}, d / "model.safetensors")
    class Args:
        layer_gain = True
    assert gain_key(d, Args(), 3) == "model.layers.3.post_feedforward_layernorm.weight"
    Args.layer_gain = False
    assert gain_key(d, Args(), 3) == "model.norm.weight"

    only_norm = tmp_path / "no_norm"
    only_norm.mkdir()
    save_file({"model.layers.3.mlp.down_proj.weight": torch.zeros(2, HIDDEN)}, only_norm / "model.safetensors")
    Args.layer_gain = False
    assert gain_key(only_norm, Args(), 3) is None


def test_an_edit_gain_the_checkpoint_does_not_name_stops_the_run(tmp_path):
    """A gain the run named has to be there. Reading an uncorrected delta while the record claims the named norm
    was applied would report a different edit, so a missing key is not silently read as `none` (issue #99, PR #109
    review round 3)."""
    from safetensors.torch import save_file

    d = tmp_path / "snap"
    d.mkdir()
    save_file({"model.layers.3.post_feedforward_layernorm.weight": torch.ones(HIDDEN)}, d / "model.safetensors")
    assert resolve_edit_gain(d, "none") is None
    assert resolve_edit_gain(d, None) is None
    assert resolve_edit_gain(d, "model.layers.3.post_feedforward_layernorm.weight") == (
        "model.layers.3.post_feedforward_layernorm.weight")
    try:
        resolve_edit_gain(d, "model.layers.9.post_feedforward_layernorm.weight")
    except SystemExit as exc:
        assert "does not name" in str(exc)
    else:
        raise AssertionError("the run read a gain the checkpoint did not name")
