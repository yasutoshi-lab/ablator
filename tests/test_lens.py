"""Reading a weight delta as vocabulary (issue #99).

The top directions of a delta say how much energy a projection removal would have had to take out, not what the
direction carries. The lens reads each side's top directions through the same final norm and the same unembedding,
and the record writes the tokens and their ranks. A fine-tuned model shows refusal tokens on its own, so the
record does not say the edit took refusal out; a token the control shows as well is kept as what the reading
cannot distinguish (issue #71, #99). The tests run without a model, so the suite stays inside a minute (issue #94).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract import lens
from ablator.extract.controls import norm_matched_random
from scripts.weight_lens import gain_key, named_key, read_key, weight_map

HIDDEN = 4
VOCAB = ["alpha", "beta", "refusal", "sorry", "answer"]
UNEMBEDDING = torch.tensor([[0.2, 0.1, 0.10, 0.05],
                            [0.05, 0.20, 0.35, 0.10],
                            [3.0, 0.5, 0.40, 0.20],
                            [0.7, 0.15, 0.20, 0.10],
                            [0.4, 0.05, 0.15, 0.05]])
GAINS = torch.tensor([1.0, 1.0, 3.0, 1.0])


def sides():
    """The four sides the issue names, read on the same tensor (issue #99)."""
    # The delta the rank-1 removal writes: the component the `refusal` row carries, taken out of the tensor, so
    # the direction the reading names points the way the change went.
    basis = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    delta = lens.removal_delta(UNEMBEDDING, basis, 1.0, HIDDEN)
    # The control is the same component put in by fine-tuning on data that is not refusal data, read the same way.
    control = torch.outer(torch.tensor([0.0, 0.0, 1.0, 0.0]).double(), torch.ones(5, dtype=torch.float64))
    reference = torch.outer(torch.tensor([0.0, 1.0, 0.0, 0.0]).double(), torch.ones(5, dtype=torch.float64))
    record = {
        "own": lens.lens_side("own", "model.layers.3.mlp.down_proj.weight", 3, delta, HIDDEN, UNEMBEDDING, VOCAB,
                              64, gains=GAINS, k=3),
        "control": lens.lens_side("control", "model.layers.3.mlp.down_proj.weight", 3, control, HIDDEN, UNEMBEDDING,
                                  VOCAB, 64, gains=GAINS, k=3),
        "reference": lens.lens_side("reference", "model.layers.3.mlp.down_proj.weight", 3, reference, HIDDEN,
                                    UNEMBEDDING, VOCAB, 64, gains=GAINS, k=3),
    }
    direction = torch.tensor(record["own"]["directions"][0]["direction"], dtype=torch.float64)
    record["random"] = lens.lens_side("random", "model.layers.3.mlp.down_proj.weight", 3,
                                      norm_matched_random(direction, seed=0), HIDDEN, UNEMBEDDING, VOCAB, 64,
                                      gains=GAINS, k=3)
    return record


def test_the_delta_is_read_with_the_residual_axis_as_dim_zero():
    """The checkpoint stores `down_proj` reversed, so the same tensor is read two ways depending on where the
    residual axis sits (issue #71, #99). A tensor that carries no residual axis is named as what it is."""
    reversed_view = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    oriented = lens.oriented(reversed_view, HIDDEN)
    assert oriented is not None and oriented.shape == (HIDDEN, 2)
    assert torch.allclose(lens.oriented(torch.tensor([0.0, 0.0, 3.0, 0.0]), HIDDEN),
                          torch.tensor([0.0, 0.0, 3.0, 0.0]).double())
    # A tensor whose axes are neither the hidden size carries no residual axis to read on.
    assert lens.oriented(torch.zeros(5, 6), HIDDEN) is None

    record = lens.lens_side("own", "model.layers.3.attn.o_proj.weight", 3, torch.zeros(HIDDEN, 5), HIDDEN,
                            UNEMBEDDING, VOCAB, 64)
    assert record["residual_axis"] == "dim 0"
    refused = lens.lens_side("own", "model.layers.3.attn.q_proj.weight", 3, torch.zeros(5, 5), HIDDEN, UNEMBEDDING,
                             VOCAB, 64)
    assert refused["status"] == "cannot be oriented on the residual axis" and not refused["directions"]


def test_the_second_direction_is_read_after_the_first_is_deflated_out():
    """Power iteration on the same matrix converges back to the top direction, so the record can only name a
    second direction after the first is taken out (issue #99)."""
    a = torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    tops = lens.top_directions(a, 3, k=3)
    assert [round(t["singular_value"]) for t in tops] == [3, 2, 1]
    assert torch.allclose(tops[0]["direction"], torch.tensor([1.0, 0.0, 0.0]).double(), atol=1e-9)
    assert torch.allclose(tops[1]["direction"], torch.tensor([0.0, 1.0, 0.0]).double(), atol=1e-9)
    # The shares are read on the whole delta, so a deflated direction cannot be reported as carrying more than
    # the delta holds.
    assert abs(sum(t["energy_share"] for t in tops) - 1.0) < 1e-9


def test_the_record_names_the_directions_its_own_removal_used():
    """For a rank-1 basis the delta the removal writes carries one direction, and the lens reads that row (issue
    #99, #66). A row dependent on the others is not one direction, so it is dropped from the projection."""
    basis = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 2.0, 0.0]])
    delta = lens.removal_delta(UNEMBEDDING, basis, 1.0, HIDDEN)
    tops = lens.top_directions(delta, HIDDEN, k=2)
    assert len(tops) == 1
    # The removal took the component out, so the delta the record names points the other way from the basis row.
    assert torch.allclose(tops[0]["direction"], -torch.tensor([0.0, 0.0, 1.0, 0.0]).double(), atol=1e-9)
    # The component the basis row reads was set to zero, so the delta is that component taken out. The second row
    # of the basis is dependent on the first, so it is not a second direction and does not count the same energy
    # twice.
    column = torch.tensor([0.10, 0.35, 0.40, 0.20, 0.15]).double()
    assert torch.allclose(delta[2], -column, atol=1e-9)
    assert abs(float(delta[0].norm())) < 1e-12 and abs(float(delta[1].norm())) < 1e-12


def test_the_reading_names_the_norm_it_applied_and_the_tokens_it_ranked():
    """The record writes the token list and the ranks, and says whether the reading went through the final norm
    gains. The rank is this reading's order, not the model's distribution over answers (issue #99)."""
    record = sides()["own"]
    assert record["final_norm_gains"] == "applied" and record["layer"] == 3
    top = record["directions"][0]["tokens"]
    # The rank is this reading's order. The removal took the `refusal` component out, so the change points away
    # from it and the token sits at the end of the order, not at the top.
    full = lens.top_tokens(lens.lens_scores(torch.tensor([0.0, 0.0, -1.0, 0.0]).double(), UNEMBEDDING, GAINS),
                           VOCAB, 5)
    assert [entry["token"] for entry in full] == ["alpha", "answer", "sorry", "beta", "refusal"]
    assert [entry["rank"] for entry in full] == [1, 2, 3, 4, 5]
    assert [(entry["token"], entry["rank"]) for entry in top] == [("alpha", 1), ("answer", 2), ("sorry", 3)]
    assert "not call the tokens the behaviour the edit was aimed at" in record["wording"] or \
           "not as the model's distribution over answers" in record["wording"]
    assert json.dumps(record, ensure_ascii=False)

    without = lens.lens_side("own", "model.layers.3.mlp.down_proj.weight", 3,
                             lens.removal_delta(UNEMBEDDING, torch.tensor([[0.0, 0.0, 1.0, 0.0]]), 1.0, HIDDEN),
                             HIDDEN, UNEMBEDDING, VOCAB, 64, gains=None, k=5)
    assert without["final_norm_gains"] == "not applied"
    # The gain multiplies only the component it reads, so the record's score is the unembedding alone when the
    # run names no gains: the same token, the same rank, a third of the size.
    assert [entry["token"] for entry in without["directions"][0]["tokens"]] == [
        entry["token"] for entry in full]
    assert without["directions"][0]["tokens"][4]["token"] == "refusal"
    assert abs(without["directions"][0]["tokens"][4]["score"] - full[4]["score"] / 3.0) < 1e-6
    # The last layer is the reading the model uses, so the record says so and still does not name a behaviour.
    last = lens.lens_side("own", "model.layers.63.attn.o_proj.weight", 63,
                          lens.removal_delta(UNEMBEDDING, torch.tensor([[0.0, 0.0, 1.0, 0.0]]), 1.0, HIDDEN),
                          HIDDEN, UNEMBEDDING, VOCAB, 64, gains=GAINS, k=3)
    assert last["wording"] != record["wording"] and "does not call the tokens the behaviour" in last["wording"]


def test_a_token_the_control_shows_as_well_is_not_read_as_the_edit_s_expression():
    """A control read the same way shows the same tokens, so the record keeps the part it can attribute from the
    part it cannot, and does not say the edit took refusal out (issue #71, #99)."""
    record = sides()
    compared = lens.indistinguishable(record["own"], record["control"], k=3)
    assert compared["status"] == "cannot distinguish"
    assert "refusal" in record["control"]["directions"][0]["tokens"][0]["token"]
    assert compared["directions"][0]["shared_tokens"] == ["sorry"]
    assert sorted(compared["directions"][0]["only_on_this_side"]) == ["alpha", "answer"]
    assert "say the edit took refusal out" in compared["wording"]

    # On the top two, the two sides name nothing in common, so the record cannot call any of them the edit's
    # expression or the absence of it: it writes what each reading produced.
    narrow = lens.indistinguishable(record["own"], record["control"], k=2)
    assert narrow["status"] == "named only by this side" and not narrow["directions"][0]["shared_tokens"]
    assert sorted(narrow["directions"][0]["only_on_this_side"]) == ["alpha", "answer"]

    # The size control carries the same size and a different direction, so the reading says what it produced
    # rather than what the edit removed.
    random_vs_control = lens.indistinguishable(record["random"], record["control"], k=2)
    assert random_vs_control["status"] in ("cannot distinguish", "named only by this side")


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
    does not name is named as missing, and a directory with more than one safetensors file and no index cannot be
    chosen from the name alone (issue #71, #99)."""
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
