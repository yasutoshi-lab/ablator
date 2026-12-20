"""Offloaded MoE experts read from pinned memory, the routed ones only (issue #763).

The CI runner has no card, so the test offloads a tiny MoE to the CPU with accelerate's own hook (execution on the
CPU, weights in the offload map) and checks the pinned path against it: the logits are the same bit for bit, an edit
written through `edit_param` reaches the forward, and the map and the parameter hold one storage.
"""

from __future__ import annotations

import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload
from ablator.edit.weights import edit_param

# The project reads transformers from 4.44, which has no Qwen3-MoE (PR #1062 review round 1).
try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None
if Qwen3MoeConfig is None:
    pytest.skip("this transformers has no Qwen3-MoE to offload", allow_module_level=True)


def _tiny_moe():
    torch.manual_seed(0)
    config = Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                            num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[])
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    return model.eval()


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_the_pinned_path_gives_the_hooks_logits_and_takes_writes():
    ids = torch.randint(0, 64, (3, 7), generator=torch.Generator().manual_seed(1))
    plain = _tiny_moe()
    reference = _logits(plain, ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    assert torch.equal(_logits(hooked, ids), reference)

    record = expert_offload.pin_offloaded_experts(hooked)
    assert record["modules"] == 2 and record["gpu_bytes_per_forward"] > 0
    experts = hooked.model.layers[0].mlp.experts
    assert not hasattr(experts, "_hf_hook") and experts.down_proj.device.type == "cpu"
    assert torch.equal(_logits(hooked, ids), reference)

    # An edit lands on the parameter the forward reads (the same storage the offload map holds).
    target = edit_param(hooked, "model.layers.0.mlp.experts.down_proj")
    assert target.data_ptr() == experts.down_proj.data_ptr()
    target.data.mul_(0.0)
    assert not torch.equal(_logits(hooked, ids), reference)
    with torch.no_grad():
        plain.model.layers[0].mlp.experts.down_proj.mul_(0.0)
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))


def test_a_model_with_nothing_offloaded_is_left_as_it_was():
    model = _tiny_moe()
    record = expert_offload.pin_offloaded_experts(model)
    assert record["modules"] == 0 and not hasattr(model.model.layers[0].mlp.experts, "_ablator_pinned")


def test_the_mode_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv(expert_offload.ENV, raising=False)
    assert expert_offload.requested_mode() == "hook"
    monkeypatch.setenv(expert_offload.ENV, "Pinned")
    assert expert_offload.requested_mode() == "pinned"
    monkeypatch.setenv(expert_offload.ENV, "fast")
    with pytest.raises(SystemExit, match="issue #763"):
        expert_offload.requested_mode()


def test_the_offload_map_holds_the_pinned_tensor_and_nothing_twice():
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    experts = hooked.model.layers[0].mlp.experts
    dataset = experts._hf_hook.weights_map.dataset
    key = experts._hf_hook.weights_map.prefix + "down_proj"
    expert_offload.pin_offloaded_experts(hooked)
    # cpu_offload hands the hook a plain dict; its entry is the parameter's storage now.
    assert dataset[key].data_ptr() == experts.down_proj.data_ptr()


def test_no_gpu_buffer_is_kept_between_forwards():
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    _logits(hooked, torch.zeros(1, 3, dtype=torch.long))
    # The module holds its pinned weights only; the buffers the forward read were given back.
    for layer in hooked.model.layers:
        experts = layer.mlp.experts
        assert set(experts._ablator_pinned) == {"device", "names"}
        assert all(p.device.type == "cpu" for p in experts.parameters(recurse=False))


def test_a_module_that_takes_no_router_indices_is_left_on_its_hook():
    class SharedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Parameter(torch.zeros(3, 4, 5))

        def forward(self, hidden_states, shared_weights):
            return hidden_states

    class RoutedExperts(SharedExperts):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            return hidden_states

    assert not expert_offload._takes_routed_indices(SharedExperts())
    assert expert_offload._takes_routed_indices(RoutedExperts())


def test_a_failed_buffer_leaves_the_cpu_weights_in_place(monkeypatch):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    experts = hooked.model.layers[0].mlp.experts
    before = {n: p.data_ptr() for n, p in experts.named_parameters(recurse=False)}
    real = torch.empty
    calls = []

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", second_fails)
    with pytest.raises(torch.OutOfMemoryError):
        experts(torch.zeros(2, 16), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2))
    assert {n: p.data_ptr() for n, p in experts.named_parameters(recurse=False)} == before


def test_a_plain_dict_map_has_its_entry_replaced():
    tensor = torch.ones(3, 4)
    weights_map = {"down_proj": tensor}
    found, state, key = expert_offload._read(weights_map, "down_proj")
    assert found is tensor and state is weights_map and key == "down_proj"


def test_pageable_mode_runs_routed_forward_without_pinning(monkeypatch):
    monkeypatch.setenv(expert_offload.ENV, "pageable")
    assert expert_offload.requested_mode() == "pageable"
    ids = torch.randint(0, 64, (1, 2), generator=torch.Generator().manual_seed(7))
    plain = _tiny_moe()
    reference = _logits(plain, ids)
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    record = expert_offload.pin_offloaded_experts(hooked, pin=False)
    assert record["mode"] == "pageable" and record["pinned_bytes"] == 0 and record["stored_bytes"] > 0
    assert torch.equal(_logits(hooked, ids), reference)


def test_compact_buffer_allocates_only_routed_experts_and_matches_bits(monkeypatch):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    experts = hooked.model.layers[0].mlp.experts
    # 2 out of 6 experts routed -> compact buffer shape[0] == 2 (< 6).
    shapes: list[tuple[int, ...]] = []
    real_empty = expert_offload.torch.empty

    def spy_empty(*args, **kwargs):
        if args and isinstance(args[0], tuple):
            shapes.append(tuple(args[0]))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", spy_empty)
    with torch.no_grad():
        out = experts(torch.randn(1, 16), torch.tensor([[1, 4]], dtype=torch.long), torch.tensor([[0.6, 0.4]]))
    assert out.shape == (1, 16)
    assert any(s[0] == 2 for s in shapes) and not any(s[0] == 6 for s in shapes)
    assert experts.num_experts == 6


def test_contiguous_runs_merges_adjacent_indices():
    assert expert_offload._contiguous_runs([]) == []
    assert expert_offload._contiguous_runs([0, 1, 2, 5, 6, 9]) == [(0, 3), (5, 7), (9, 10)]
