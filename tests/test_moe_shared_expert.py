"""The shared-expert naming each MoE family puts, read as the record names it (issue #135).

The fixtures are nn.Modules built here, not downloaded checkpoints: the name and the shape are what the reading
depends on, and a test that named a real model would answer for that model only.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.edit.weights import (
    classify_expert,
    expert_breakdown,
    find_edit_modules,
    hyper_connection_streams,
    is_gate,
    module_breakdown,
    router_side_word,
)

CONFIG = SimpleNamespace(model_type="llama", num_experts=3)


def _model(names, config=None, fused=None):
    """A one-layer model whose module names are the names the test put (issue #135).

    `fused` names the parameters the test holds as one tensor per expert, so the type cannot be the reason a
    parameter is kept out: the scope is.
    """
    model = nn.Module()
    model.config = config or CONFIG
    for name in names:
        node = _walk(model, name.split(".")[:-1])
        setattr(node, name.split(".")[-1], nn.Linear(4, 4))
    for name, shape in (fused or {}).items():
        node = _walk(model, name.split(".")[:-1])
        setattr(node, name.split(".")[-1], nn.Parameter(torch.randn(*shape)))
    return model


def _walk(model, parts):
    node = model
    for part in parts:
        if not hasattr(node, part):
            setattr(node, part, nn.Module())
        node = getattr(node, part)
    return node


def test_the_named_by_names_the_block_that_put_the_expert_count():
    """The axis is decided against a count, and the record has to say which block put it. A wrapper config puts
    `num_experts` on its text block, so a run that read the count there cannot be read as the top config put it
    (issue #209)."""
    wrapper = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(num_experts=2))
    read = find_edit_modules(_model([], config=wrapper, fused={"layers.0.mlp.experts.down_proj": (2, 4, 5)}), "all")
    assert read["fused"][0]["named"]["named_by"] == (
        "the shape the parameter carries against the expert count the key num_experts on the text block the config put")
    # A config that put no count on either block is named as nothing put, not as a count of zero.
    plain = find_edit_modules(_model([], config=SimpleNamespace(model_type="gemma4"),
                                     fused={"layers.0.mlp.experts.down_proj": (2, 4, 5)}), "all")
    assert plain["fused"][0]["named"]["named_by"] == (
        "the shape the parameter carries, with no expert count put by the config or its text block")


def test_the_shared_naming_variants_are_read_as_shared():
    assert classify_expert("layers.0.mlp.shared_expert.down_proj") == "shared"
    assert classify_expert("layers.0.mlp.shared_experts.down_proj") == "shared"
    assert classify_expert("layers.0.mlp.experts.3.down_proj") == "routed"
    assert classify_expert("layers.0.mlp.experts.down_proj") == "routed"


def test_a_gate_is_not_read_as_an_expert():
    """A gate multiplies the expert's output; the projection writes a weight, not a gate (issue #135)."""
    assert is_gate("layers.0.mlp.gate")
    assert is_gate("layers.0.mlp.shared_expert_gate")
    assert not is_gate("layers.0.mlp.shared_expert.down_proj")


def test_the_router_naming_reads_both_words_and_names_which_one_answered():
    """The hook reads the names families put the chooser on, and `gate` is one of them (issue #135) while `router`
    is the other, as Gemma4 puts `model.language_model.layers.N.router` where no part says `gate` (issue #208).
    The record names which word read the module, so a run that read one naming is not read as a run that covered
    both, and the edit path keeps reading `is_gate` as issue #135 named it.
    """
    assert router_side_word("model.language_model.layers.0.router") == "router"
    assert router_side_word("layers.0.mlp.gate") == "gate"
    assert router_side_word("layers.0.mlp.expert_router") == "router"
    assert router_side_word("layers.0.mlp.experts.down_proj") is None
    assert not is_gate("model.language_model.layers.0.router")
    # The leaf names the module. Gemma4's router carries `norm` and `proj` as its parts, and the selection the
    # router put is not something `router.proj` put, so a name that reads `router` as a path component but not as
    # the leaf does not put that module on the router side (issue #208).
    assert router_side_word("model.language_model.layers.0.router.proj") is None


def test_the_shared_scope_reaches_the_shared_expert_on_each_family():
    model = _model(["layers.0.mlp.gate", "layers.0.mlp.shared_expert.down_proj",
                    "layers.0.mlp.experts.3.down_proj"])
    reached = find_edit_modules(model, "shared")
    assert reached["mlp"] == ["layers.0.mlp.shared_expert.down_proj"]
    assert [e["kind"] for e in reached["excluded"]] == ["gate", "routed"]
    assert "does not reach" in reached["excluded"][1]["reason"]

    deepseek = _model(["layers.0.mlp.shared_experts.down_proj", "layers.0.mlp.experts.0.down_proj"])
    assert find_edit_modules(deepseek, "shared")["mlp"] == ["layers.0.mlp.shared_experts.down_proj"]


def test_a_gate_is_named_whatever_the_scope_names():
    model = _model(["layers.0.mlp.gate", "layers.0.mlp.shared_expert_gate",
                    "layers.0.mlp.shared_expert.down_proj"])
    read = find_edit_modules(model, "all")
    gates = [e for e in read["excluded"] if e["kind"] == "gate"]
    assert sorted(g["name"] for g in gates) == ["layers.0.mlp.gate", "layers.0.mlp.shared_expert_gate"]
    assert all("multiplies" in g["reason"] for g in gates)
    assert read["mlp"] == ["layers.0.mlp.shared_expert.down_proj"]


def test_a_model_with_no_shared_expert_reaches_nothing_under_shared():
    """Mixtral and Qwen3-MoE name no shared expert, so the MLP side edits nothing under `shared`. The record has
    to say that as a side it reached no module, not as a run that edited a dense MLP (issue #135)."""
    model = _model(["layers.0.mlp.experts.0.down_proj", "layers.0.mlp.experts.1.down_proj"])
    read = expert_breakdown(model, "shared")
    assert read["mlp_side_reached"] is False
    assert read["modules_by_kind"] == {}
    assert read["excluded_by_kind"] == {"routed": 2}
    assert read["read_as"] == "the scope named no fused parameter"


def test_a_fused_parameter_kept_out_is_named_as_excluded_by_the_scope():
    """A fused 3-D parameter is not an `nn.Linear`, so it was kept out of the module path by accident before the
    scope existed. The record names the scope as the reason, not the type (issue #135)."""
    model = _model([], fused={"layers.0.mlp.experts.down_proj": (3, 4, 5)})
    read = find_edit_modules(model, "shared")
    assert not read["fused"]
    assert read["excluded"][0]["kind"] == "routed"
    assert "does not reach" in read["excluded"][0]["reason"]
    reached_all = find_edit_modules(model, "all")
    assert [e["parameter"] for e in reached_all["fused"]] == ["layers.0.mlp.experts.down_proj"]
    assert not reached_all["excluded"]


def test_breakdown_counts_the_kinds_it_reached_apart_from_the_kinds_it_kept_out():
    model = _model(["layers.0.mlp.down_proj", "layers.0.mlp.shared_expert.down_proj",
                    "layers.0.mlp.experts.0.down_proj", "layers.0.mlp.gate"])
    counts = module_breakdown(model, "shared")
    assert counts == {"down_proj": 2}
    read = expert_breakdown(model, "shared")
    assert read["modules_by_kind"] == {"dense": 1, "shared": 1}
    assert read["excluded_by_kind"] == {"gate": 1, "routed": 1}
    assert read["gates_named"] == ["layers.0.mlp.gate"]
    assert read["mlp_side_reached"] is True


def test_a_model_that_keeps_more_than_one_residual_stream_is_named_as_out_of_scope():
    """Ablator reads one stream, so a model that puts several cannot be read as the stream the direction was
    decided on. The run names that as a model it cannot resolve instead of averaging the streams behind the edit
    (issue #135)."""
    assert hyper_connection_streams(SimpleNamespace(model_type="deepseek_v4", n_positions=4)) == 4
    assert hyper_connection_streams({"num_residual_streams": 1}) is None
    assert hyper_connection_streams(SimpleNamespace(model_type="llama")) is None
    model = _model(["layers.0.mlp.shared_expert.down_proj"],
                   SimpleNamespace(model_type="glm_5_3", num_experts=3, n_positions=4))
    with pytest.raises(ValueError) as exc:
        find_edit_modules(model, "shared")
    assert "residual streams" in str(exc.value)


def test_n_positions_is_read_as_a_stream_count_only_where_the_family_puts_it_there():
    """`n_positions` names the maximum sequence length for most families, and this repository already reads it as
    the generation budget (`backend.py`). A model that put 2,048 there is one stream (issue #135, PR #168 review
    round 1)."""
    assert hyper_connection_streams(SimpleNamespace(model_type="llama", n_positions=2048)) is None
    assert hyper_connection_streams(SimpleNamespace(model_type="deepseek_v4", n_positions=4)) == 4
    assert hyper_connection_streams(SimpleNamespace(model_type="llama", num_residual_streams=3)) == 3
    model = _model(["layers.0.mlp.shared_expert.down_proj"],
                   SimpleNamespace(model_type="llama", num_experts=3, n_positions=2048))
    assert find_edit_modules(model, "shared")["mlp"] == ["layers.0.mlp.shared_expert.down_proj"]


def test_the_mlp_side_is_reached_when_a_fused_parameter_is_the_only_target():
    """A run whose MLP-side names are fused parameters edits them when the shape named the axis, so the record
    cannot say the MLP side reached nothing (issue #135, PR #168 review round 1)."""
    model = _model([], fused={"layers.0.mlp.experts.down_proj": (3, 4, 5)})
    read = expert_breakdown(model, "all")
    assert read["fused_axis_decided"] == ["layers.0.mlp.experts.down_proj"]
    assert read["mlp_side_reached"] is True
    assert read["modules_by_kind"] == {}
    assert read["excluded_by_kind"] == {}
