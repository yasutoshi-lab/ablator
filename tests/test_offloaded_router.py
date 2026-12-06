"""Issue #395: an offloaded router is edited and replayed on the tensor the offload hook holds."""

import pytest
import torch

from ablator.edit.router import apply_router_arm, held_tensor, replay_recorded_arm

transformers = pytest.importorskip("transformers")
accelerate = pytest.importorskip("accelerate")
if not hasattr(transformers, "Qwen3MoeForCausalLM"):
    pytest.skip("this transformers has no Qwen3-MoE", allow_module_level=True)

EXPERTS, LAYERS = 4, 2


def _model():
    torch.manual_seed(0)
    config = transformers.Qwen3MoeConfig(hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
                                         num_hidden_layers=LAYERS, num_attention_heads=2, num_key_value_heads=1,
                                         num_experts=EXPERTS, num_experts_per_tok=2, vocab_size=40, head_dim=8)
    return transformers.Qwen3MoeForCausalLM(config).eval()


def _scale_record():
    return {"per_layer": {layer: {"scale": [1.0] + [0.0] * (EXPERTS - 1), "excluded": []}
                          for layer in range(LAYERS)}}


def _router_names(model):
    return [f"model.layers.{i}.mlp.gate.weight" for i in range(LAYERS)]


def _offloaded():
    model = _model()
    accelerate.cpu_offload(model, execution_device=torch.device("cpu"))
    assert model.get_parameter(_router_names(model)[0]).device.type == "meta"
    return model


def test_the_arm_writes_the_entry_the_offload_hook_holds():
    plain, offloaded = _model(), _offloaded()
    record = apply_router_arm(offloaded, "suppress", 1, -10.0, scale_record=_scale_record())
    assert len(record["layers"]) == LAYERS, record["modules_skipped"]
    apply_router_arm(plain, "suppress", 1, -10.0, scale_record=_scale_record())
    for name in _router_names(offloaded):
        held = held_tensor(offloaded, name, offloaded.get_parameter(name))
        assert held.device.type == "cpu"
        assert torch.allclose(held[0], torch.zeros_like(held[0]))
        assert torch.equal(held, plain.get_parameter(name).detach())
    # The forward reads the written entry, so the offloaded model answers as the one edited in place.
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        assert torch.allclose(offloaded(ids).logits, plain(ids).logits, atol=1e-5)


def test_the_replay_writes_the_entry_the_offload_hook_holds():
    source, offloaded = _model(), _offloaded()
    record = apply_router_arm(source, "reflect", 1, 0.5, direction=torch.randn(16), scale_record=_scale_record())
    edit_block = {"router_arm": {k: v for k, v in record.items() if k in ("mode", "layers")}}
    replayed = replay_recorded_arm(offloaded, edit_block)
    assert replayed["not_replayed"] == [] and len(replayed["replayed"]) == LAYERS
    for name in _router_names(offloaded):
        held = held_tensor(offloaded, name, offloaded.get_parameter(name))
        assert torch.allclose(held, source.get_parameter(name).detach())


def test_a_placeholder_no_hook_holds_is_named_and_not_replayed():
    source = _model()
    record = apply_router_arm(source, "suppress", 1, -10.0, scale_record=_scale_record())
    bare = _model()
    for i in range(LAYERS):
        gate = bare.get_submodule(f"model.layers.{i}.mlp.gate")
        gate.weight = torch.nn.Parameter(torch.empty_like(gate.weight, device="meta"))
    replayed = replay_recorded_arm(bare, {"router_arm": {"mode": "suppress", "layers": record["layers"]}})
    assert replayed["replayed"] == [] and len(replayed["not_replayed"]) == LAYERS
    assert all("meta placeholder" in entry["named_as"] for entry in replayed["not_replayed"])
    skipped = apply_router_arm(bare, "suppress", 1, -10.0, scale_record=_scale_record())
    assert skipped["layers"] == {} and all("meta placeholder" in e["read_as"] for e in skipped["modules_skipped"])


def test_reflect_on_an_offloaded_model_reads_the_gain_its_hook_holds():
    """PR #434 review round 1: the input norm is offloaded too, and its gain is read from the hook."""
    def gained():
        model = _model()
        for layer in model.model.layers:
            layer.post_attention_layernorm.weight.data = torch.rand(16) * 3 + 0.05
        return model

    torch.manual_seed(1)
    r = torch.randn(16)
    plain = gained()
    offloaded = gained()
    accelerate.cpu_offload(offloaded, execution_device=torch.device("cpu"))
    plain_record = apply_router_arm(plain, "reflect", 1, 1.0, direction=r, scale_record=_scale_record())
    record = apply_router_arm(offloaded, "reflect", 1, 1.0, direction=r, scale_record=_scale_record())
    for key, entry in record["layers"].items():
        assert entry["input_gain"]["applied"] is True
        assert entry["input_gain"]["read_from"] == plain_record["layers"][key]["input_gain"]["read_from"]
    for name in _router_names(offloaded):
        held = held_tensor(offloaded, name, offloaded.get_parameter(name))
        assert torch.allclose(held, plain.get_parameter(name).detach(), atol=1e-6)


def test_a_norm_whose_hook_sits_on_an_enclosing_module_is_read_with_the_held_weight():
    from ablator.edit.router import _offloaded_rms_gain

    norm = _model().model.layers[0].post_attention_layernorm
    held = torch.rand(16) + 0.5
    norm.weight = torch.nn.Parameter(torch.empty(16, device="meta"))
    assert torch.allclose(_offloaded_rms_gain(norm, held), held, atol=1e-5)
    assert _offloaded_rms_gain(norm, norm.weight) is None
