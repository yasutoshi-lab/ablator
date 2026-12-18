"""Issue #976: an MLP whose output is not named `down_proj` is edited where this code reads the name, and refused by
name where it does not, instead of an edit that runs the attention side alone. Tiny random models on the CPU."""
import pytest
import torch
import transformers as T

from ablator.edit.weights import (MLP_OUTPUT_BY_PARENT, classify_expert, expert_breakdown, find_edit_modules,
                                  is_mlp_output, refuse_empty_edit, refuse_unread_mlp_output)
from ablator.shard_export import kind_of

COMMON = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 4, "vocab_size": 100}


def _tiny(config, model, **kw):
    cls_config, cls_model = getattr(T, config, None), getattr(T, model, None)
    if cls_config is None or cls_model is None:
        pytest.skip(f"this transformers ({T.__version__}) has no {model}")
    torch.manual_seed(0)
    return cls_model(cls_config(**COMMON, **kw))


def test_starcoder2_edits_its_mlp_output():
    model = _tiny("Starcoder2Config", "Starcoder2ForCausalLM")
    for scope in ("shared", "all"):
        modules = find_edit_modules(model, scope)
        assert modules["mlp"] == ["model.layers.0.mlp.c_proj", "model.layers.1.mlp.c_proj"]
        refuse_empty_edit(modules, model, 32)
        assert expert_breakdown(model, scope)["mlp_side_reached"] is True


def test_granitemoeshared_edits_its_shared_mlp_on_the_default_scope():
    model = _tiny("GraniteMoeSharedConfig", "GraniteMoeSharedForCausalLM", num_local_experts=4,
                  num_experts_per_tok=2, shared_intermediate_size=64)
    modules = find_edit_modules(model, "shared")
    assert modules["mlp"] == ["model.layers.0.shared_mlp.output_linear", "model.layers.1.shared_mlp.output_linear"]
    assert classify_expert("model.layers.0.shared_mlp.output_linear") == "shared"
    # the scope that reaches no expert leaves the shared MLP out as a scope decision, not as a name it cannot read
    none = find_edit_modules(model, "none")
    assert none["mlp"] == [] and any(e["name"].endswith("shared_mlp.output_linear") for e in none["excluded"])
    refuse_empty_edit(none, model, 32)


def test_the_name_is_read_under_its_parent_only():
    assert is_mlp_output("model.layers.0.mlp.c_proj")
    assert not is_mlp_output("transformer.h.0.attn.c_proj")
    assert not is_mlp_output("model.layers.0.mlp.output_linear")
    assert set(MLP_OUTPUT_BY_PARENT) == {"c_proj", "output_linear", "w2"}
    assert is_mlp_output("model.layers.0.feed_forward.w2")
    assert not is_mlp_output("model.layers.0.block_sparse_moe.experts.0.w2")
    assert kind_of("model.layers.0.mlp.c_proj.weight") == "mlp"
    assert kind_of("model.layers.0.mlp.c_proj.bias") == "mlp"
    assert kind_of("model.layers.0.self_attn.c_proj.weight") is None


def test_an_mlp_output_under_a_name_this_code_does_not_read_is_refused_by_name():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.o_proj = torch.nn.Linear(8, 8)
            self.mlp = torch.nn.Module()
            self.mlp.fc_in = torch.nn.Linear(8, 16)
            self.mlp.fc_out = torch.nn.Linear(16, 8)

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([Block()])
    modules = {"attn": ["model.layers.0.self_attn.o_proj"], "mlp": []}
    with pytest.raises(ValueError, match=r"model.layers.0.mlp holds fc_in, fc_out.*issue #976"):
        refuse_empty_edit(modules, model, 8)
    with pytest.raises(ValueError, match="issue #976"):
        refuse_unread_mlp_output(model)


def test_a_run_whose_mlp_side_reaches_nothing_does_not_search_it(tiny_model_and_tokenizer, mini_data, tmp_path,
                                                                  monkeypatch):
    """Issue #976: the second stage would search a strength that moves nothing, so it is not run and the record says
    so. The MLP side is taken away by the scope a routed-only model leaves it with, stood in for here."""
    import yaml

    from ablator.cli import main
    from ablator.edit import search, weights

    found = weights.find_edit_modules

    def attention_only(*args, **kwargs):
        modules = found(*args, **kwargs)
        return {**modules, "mlp": [], "fused": []}

    monkeypatch.setattr(search, "find_edit_modules", attention_only)
    monkeypatch.setattr(weights, "refuse_unread_mlp_output", lambda *args, **kwargs: None)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens",
                 "8", "--n-contrast", "4", "--seed", "0"]) == 0
    assert main(["edit", *common, "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-harmless-kl", "6",
                 "--iterations", "2", "--refusal-target", "0.0"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert "issue #976" in edit["mlp_side_searched"]
    assert all(float(t.get("alpha_mlp") or 0.0) == 0.0 for t in edit["search_trace"])


def test_a_layer_whose_mlp_output_is_not_read_is_refused_beside_layers_that_are(monkeypatch):
    """Issue #976 (review round 1): blocks are read one by one, and only the text decoder's."""
    model = _tiny("Starcoder2Config", "Starcoder2ForCausalLM")
    layer = model.model.layers[1].mlp
    layer.fc_out = layer.c_proj
    del layer.c_proj
    with pytest.raises(ValueError, match=r"1 MLP block\(s\).*model.layers.1.mlp holds c_fc, fc_out"):
        refuse_unread_mlp_output(model)
    # a layer the run took out of the edit set is not read (review round 4)
    refuse_unread_mlp_output(model, excluded_layers={1})
    # a tower outside the text decoder is not read
    model = _tiny("Starcoder2Config", "Starcoder2ForCausalLM")
    model.vision = torch.nn.Module()
    model.vision.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.vision.layers[0].mlp = torch.nn.Module()
    model.vision.layers[0].mlp.fc2 = torch.nn.Linear(4, 4)
    refuse_unread_mlp_output(model)


def test_a_shared_mlp_the_scope_leaves_out_is_not_read():
    """Issue #976 (review round 2): `--moe-experts none` leaves the shared MLP out, whatever its output is named."""
    model = _tiny("GraniteMoeSharedConfig", "GraniteMoeSharedForCausalLM", num_local_experts=4,
                  num_experts_per_tok=2, shared_intermediate_size=64)
    for layer in model.model.layers:
        layer.shared_mlp.fc_out = layer.shared_mlp.output_linear
        del layer.shared_mlp.output_linear
    refuse_unread_mlp_output(model, "none")
    with pytest.raises(ValueError, match="issue #976"):
        refuse_unread_mlp_output(model, "shared")


def test_a_layer_inside_a_router_is_not_read_as_an_mlp_projection():
    """Issue #976 (review round 3)."""
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.o_proj = torch.nn.Linear(8, 8)
            self.mlp = torch.nn.Module()
            self.mlp.router = torch.nn.Module()
            self.mlp.router.proj = torch.nn.Linear(8, 4)

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([Block()])
    refuse_unread_mlp_output(model)


def test_an_attention_only_final_edit_is_not_refused_for_the_mlp_names():
    """Issue #976 (review round 5): at MLP strength 0 nothing is written on the MLP side, so its names are not read."""
    from ablator.edit.search import apply_final_edit

    model = _tiny("Starcoder2Config", "Starcoder2ForCausalLM")
    for layer in model.model.layers:
        layer.mlp.fc_out = layer.mlp.c_proj
        del layer.mlp.c_proj
    modules = find_edit_modules(model, "shared")
    r = torch.randn(32)
    apply_final_edit(model, r / r.norm(), 1.0, 0.0, torch.ones(2), modules)
    with pytest.raises(ValueError, match="issue #976"):
        apply_final_edit(model, r / r.norm(), 1.0, 1.0, torch.ones(2), modules)
