"""issue #483: the transplant reads and writes an offloaded expert on the entry its hook holds.

CPU, a tiny random Qwen2-MoE (2 layers, hidden 32, 6 routed experts, 2 per token, seed 0) put on meta placeholders
by `accelerate.cpu_offload`, so every parameter's value sits in the offload hook's weights map.
"""
import pytest
import torch

pytest.importorskip("accelerate")

from accelerate import cpu_offload
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from ablator.edit import transplant as T
from ablator.edit.weights import edit_param

DOWN = "model.layers.0.mlp.experts.down_proj"


def config():
    return Qwen2MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                          shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, num_experts=6, num_experts_per_tok=2)


def scales():
    return {"mapping": "difference",
            "per_layer": {i: {"scale": [0.3, -0.2, 0.1, -0.4, 0.2, -0.1], "excluded": []} for i in (0, 1)}}


def models():
    torch.manual_seed(0)
    plain = Qwen2MoeForCausalLM(config()).eval()
    offloaded = Qwen2MoeForCausalLM(config()).eval()
    offloaded.load_state_dict(plain.state_dict())
    cpu_offload(offloaded, execution_device="cpu")
    return plain, offloaded


def held(model, name):
    return edit_param(model, name, hold=False).detach().clone()


@pytest.mark.parametrize("method", ["static_projection", "routing_statistics"])
def test_an_offloaded_model_is_blended_as_the_same_model_on_the_card(method):
    plain, offloaded = models()
    torch.manual_seed(1)
    direction = torch.randn(32)
    kw = {"direction": direction} if method == "static_projection" else {"scale_record": scales()}
    want = T.apply_transplant(plain, 0.5, method, write_weights=True, **kw)
    got = T.apply_transplant(offloaded, 0.5, method, write_weights=True, **kw)
    assert want["blended"] and got["blended"], got
    assert got["layers"]["0"]["classified_by"]["safety"] == want["layers"]["0"]["classified_by"]["safety"]
    # The forward reads the hook's entry, and the entry now holds what the card-resident model holds.
    assert torch.allclose(held(offloaded, DOWN), plain.get_parameter(DOWN).detach())
    ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        assert torch.allclose(offloaded(ids).logits, plain(ids).logits, atol=1e-5)


def test_the_replay_puts_the_tensor_on_the_entry_the_forward_reads():
    plain, offloaded = models()
    torch.manual_seed(1)
    record = T.apply_transplant(plain, 0.5, "static_projection", direction=torch.randn(32), write_weights=False)
    # The record keeps its tensors in the run's file; here they are put back as lists, as an older record holds them.
    for layer, entry in record["layers"].items():
        for expert, named in (entry.get("tensors_written") or {}).items():
            entry["tensors_written"][expert] = record["held_tensors"][named["key"]].reshape(-1).tolist()
    record.pop("held_tensors")
    before = held(offloaded, DOWN)
    out = T.replay_recorded_transplant(offloaded, {"transplant_arm": record})
    assert out["replayed"] and not out["not_replayed"], out
    after = held(offloaded, DOWN)
    expert = int(next(iter(record["layers"]["0"]["tensors_written"])))
    want = torch.tensor(record["layers"]["0"]["tensors_written"][expert]).reshape(after[expert].shape)
    assert torch.allclose(after[expert], want.to(after.dtype)) and not torch.allclose(before[expert], after[expert])


def test_a_meta_parameter_no_hook_holds_is_named_and_not_written():
    torch.manual_seed(0)
    with torch.device("meta"):
        model = Qwen2MoeForCausalLM(config()).eval()
    out = T.apply_transplant(model, 0.5, "static_projection", direction=torch.randn(32), write_weights=True)
    assert not out["blended"], out
    assert any("issue #483" in entry["read_as"] for entry in out["parameters_not_read"]), out
    record = {"blended": True, "layers": {"0": {"layer": 0, "parameters_named_by_expert": {0: DOWN},
                                                 "axis_by_expert": {0: 0},
                                                 "tensors_written": {0: [0.0] * (16 * 32)}}}}
    replay = T.replay_recorded_transplant(model, {"transplant_arm": record})
    assert not replay["replayed"] and "issue #483" in replay["not_replayed"][0]["named_as"], replay


def test_a_reading_that_writes_nothing_holds_no_entry():
    """`write_weights=False` reads the hook's entries without rekeying the map, so a disk-offloaded model keeps its
    experts on disk (issue #483, review round 1)."""
    _plain, offloaded = models()
    owner = offloaded.model.layers[0].mlp.experts
    hook = owner._hf_hook
    before = hook.weights_map
    torch.manual_seed(1)
    out = T.apply_transplant(offloaded, 0.5, "static_projection", direction=torch.randn(32), write_weights=False)
    assert out["blended"], out
    assert hook.weights_map is before
