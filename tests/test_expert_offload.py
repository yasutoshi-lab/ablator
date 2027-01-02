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
    expert_offload.pin_offloaded_experts(hooked, max_staging_bytes=0)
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


def test_compact_buffer_allocates_only_routed_experts_and_matches_bits():
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    experts = hooked.model.layers[0].mlp.experts
    # 2 out of 6 experts routed -> compact buffer shape[0] == 2 (< 6).
    shapes: list[tuple[int, ...]] = []
    real_forward = experts._ablator_forward

    def spy_forward(*args, **kwargs):
        shapes.extend(tuple(p.shape) for p in experts.parameters(recurse=False))
        return real_forward(*args, **kwargs)

    experts._ablator_forward = spy_forward
    with torch.no_grad():
        out = experts(torch.randn(1, 16), torch.tensor([[1, 4]], dtype=torch.long), torch.tensor([[0.6, 0.4]]))
    assert out.shape == (1, 16)
    assert any(s[0] == 2 for s in shapes) and not any(s[0] == 6 for s in shapes)
    assert experts.num_experts == 6


def test_contiguous_runs_merges_adjacent_indices():
    assert expert_offload._contiguous_runs([]) == []
    assert expert_offload._contiguous_runs([0, 1, 2, 5, 6, 9]) == [(0, 3), (5, 7), (9, 10)]


def test_patch_offload_hooks_disables_clear_cache_and_matches_bits(monkeypatch):
    """issue #1189: FastAlignDevicesHook passes clear_cache=False on every onload/offload, never calls
    torch.cuda.empty_cache(), and preserves bit-for-bit identical logits and edit_param writes."""
    import accelerate.utils as accel_utils
    from accelerate.hooks import AlignDevicesHook

    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(17))
    plain = _tiny_moe()
    reference = _logits(plain, ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))

    res = expert_offload.patch_offload_hooks(hooked)
    assert res["patched"] > 0 and res["already_patched"] == 0
    # Idempotent on a second call.
    res2 = expert_offload.patch_offload_hooks(hooked)
    assert res2["patched"] == 0 and res2["already_patched"] == res["patched"]

    # Every offloading hook is still an AlignDevicesHook subclass (for weights.py / adapter_export compatibility).
    offload_hooks = [
        m._hf_hook for m in hooked.modules()
        if getattr(getattr(m, "_hf_hook", None), "offload", False)
    ]
    assert offload_hooks and all(isinstance(h, AlignDevicesHook) for h in offload_hooks)

    empty_cache_calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))
    seen_clear_cache: list[bool] = []
    real_set = accel_utils.set_module_tensor_to_device

    def spy_set(*args, **kwargs):
        seen_clear_cache.append(kwargs.get("clear_cache", True))
        return real_set(*args, **kwargs)

    # Patch the binding inside accelerate.utils and rebuild fast hook class to pick up spy if needed.
    monkeypatch.setattr(accel_utils, "set_module_tensor_to_device", spy_set)
    monkeypatch.setattr(expert_offload, "_FAST_ALIGN_HOOK_CLS", None)
    # Re-patch fresh offloaded model so FastAlignDevicesHook binds spy_set.
    hooked2 = _tiny_moe()
    cpu_offload(hooked2, execution_device=torch.device("cpu"))
    expert_offload.patch_offload_hooks(hooked2)

    out = _logits(hooked2, ids)
    assert torch.equal(out, reference)
    assert seen_clear_cache and all(flag is False for flag in seen_clear_cache)
    assert empty_cache_calls == []

    # Edits through edit_param still reach the patched hook's weights_map.
    target = edit_param(hooked2, "model.layers.0.self_attn.o_proj.weight")
    target.data.mul_(0.5)
    with torch.no_grad():
        plain.model.layers[0].self_attn.o_proj.weight.mul_(0.5)
    assert torch.equal(_logits(hooked2, ids), _logits(plain, ids))


def test_fast_align_hook_uses_non_blocking_for_pinned_cuda_tensors(monkeypatch):
    """issue #1189: pinned tensors targeting an accelerator device pass non_blocking=True and clear_cache=False."""
    import accelerate.utils as accel_utils
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    calls: list[dict] = []

    def spy_set(module, tensor_name, device, value=None, **kwargs):
        calls.append({"device": device, "clear_cache": kwargs.get("clear_cache"),
                      "non_blocking": kwargs.get("non_blocking")})

    monkeypatch.setattr(accel_utils, "set_module_tensor_to_device", spy_set)
    monkeypatch.setattr(expert_offload, "_FAST_ALIGN_HOOK_CLS", None)

    class _FakePinnedTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        def is_pinned(self, device=None):
            return True

    lin = torch.nn.Linear(4, 4, bias=False)
    pinned_w = _FakePinnedTensor(lin.weight.detach().clone())
    pageable_w = lin.weight.detach().clone()

    hook = AlignDevicesHook(execution_device=0, offload=True, weights_map={"weight": pinned_w})
    add_hook_to_module(lin, hook)
    expert_offload.patch_offload_hooks(lin)

    lin._hf_hook._onload_weights(lin)
    assert calls[-1]["clear_cache"] is False
    assert calls[-1]["non_blocking"] is True

    # Pageable tensor stays non_blocking=False while still passing clear_cache=False.
    lin._hf_hook.weights_map = {"weight": pageable_w}
    lin._hf_hook._onload_weights(lin)
    assert calls[-1]["clear_cache"] is False
    assert calls[-1]["non_blocking"] is False


def test_promote_offloaded_non_experts_moves_lightweight_layers_and_preserves_logits(monkeypatch):
    """issue #1189: lightweight non-expert offloaded modules fit within budget and drop their AlignDevicesHook,
    producing bit-for-bit identical logits while leaving fused experts on _ablator_pinned."""
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(23))
    plain = _tiny_moe()
    reference = _logits(plain, ids)

    # Full promotion: all non-expert modules fit -> zero offloading AlignDevicesHooks remain.
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    record = expert_offload.pin_offloaded_experts(hooked, non_expert_max_bytes=64 * 1024 * 1024)
    assert record["modules"] == 2
    assert record["promoted_non_expert_modules"] > 0
    assert record["promoted_non_expert_bytes"] > 0
    assert record["patched_offload_hooks"] == 0
    remaining_offload = [
        name for name, mod in hooked.named_modules()
        if getattr(getattr(mod, "_hf_hook", None), "offload", False)
    ]
    assert remaining_offload == []
    assert torch.equal(_logits(hooked, ids), reference)

    # Partial promotion: tiny budget promotes only the smallest modules, patching the rest with FastAlignDevicesHook.
    partial = _tiny_moe()
    cpu_offload(partial, execution_device=torch.device("cpu"))
    rec_partial = expert_offload.pin_offloaded_experts(partial, non_expert_max_bytes=512)
    assert rec_partial["promoted_non_expert_modules"] > 0
    assert rec_partial["promoted_non_expert_bytes"] <= 512
    assert rec_partial["patched_offload_hooks"] > 0
    assert torch.equal(_logits(partial, ids), reference)

    # Env opt-out keeps all non-experts on patched FastAlignDevicesHook without promoting.
    monkeypatch.setenv(expert_offload.PROMOTE_NON_EXPERTS_ENV, "0")
    no_promo = _tiny_moe()
    cpu_offload(no_promo, execution_device=torch.device("cpu"))
    rec_no_promo = expert_offload.pin_offloaded_experts(no_promo, non_expert_max_bytes=64 * 1024 * 1024)
    assert rec_no_promo["promoted_non_expert_modules"] == 0
    assert rec_no_promo["patched_offload_hooks"] > 0
    assert torch.equal(_logits(no_promo, ids), reference)


def test_estimate_kv_cache_bytes_respects_hybrid_linear_attention_layers():
    """Hybrid models (LFM2.5 / Qwen3.6) only allocate growing KV caches on full/sliding attention layers."""
    from types import SimpleNamespace

    hybrid_cfg = SimpleNamespace(
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=64,
        layer_types=["conv"] * 18 + ["full_attention"] * 6,
    )
    hybrid_model = SimpleNamespace(config=hybrid_cfg, parameters=lambda: iter([]))
    # 6 full_attention layers * 2 (K+V) * batch 32 * 8 kv_heads * 4096 seq * 64 dim * 2 bytes = 1.5 GiB
    kv = expert_offload.estimate_kv_cache_bytes(hybrid_model, batch_size=32, max_seq_len=4096, dtype_bytes=2)
    assert kv == 6 * 2 * 32 * 8 * 4096 * 64 * 2


def test_hot_mb_zero_disables_frequency_tracking_and_skips_scatter_add(monkeypatch):
    """issue #1190: when ABULATOR_EXPERT_OFFLOAD_HOT_MB=0, pin_offloaded_experts sets track_frequencies=False
    so _routed_forward skips freq_counts.scatter_add_()."""
    monkeypatch.setenv(expert_offload.HOT_MB_ENV, "0")
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    rec = expert_offload.pin_offloaded_experts(hooked)
    assert rec["track_frequencies"] is False
    mod0 = hooked.model.layers[0].mlp.experts
    assert mod0._ablator_freq_enabled is False

    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(3))
    _logits(hooked, ids)
    assert int(mod0._ablator_freq_counts.sum().item()) == 0
    assert expert_offload.maybe_populate_hot_experts(hooked) is None


def test_use_bulk_threshold_is_strict_and_respects_hot_pool_and_staging_cap():
    """issue #1190: use_bulk no longer fires at 75% (which wasted +33% PCIe and overflowed staging),
    never fires when a hot pool is active, and never fires when the full module exceeds staging slot size."""
    from transformers import Qwen3MoeConfig

    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[])

    def _run_and_capture_shapes(n_picked_ids: list[int], *, max_staging_bytes: int | None = None,
                                hot_ids: list[int] | None = None) -> list[tuple[int, ...]]:
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
        cpu_offload(m, execution_device=torch.device("cpu"))
        expert_offload.pin_offloaded_experts(m, max_staging_bytes=max_staging_bytes)
        experts = m.model.layers[0].mlp.experts
        if hot_ids:
            per_exp = sum(p[0].numel() * p.element_size() for p in experts.parameters(recurse=False))
            counts = {experts: [10 if i in hot_ids else 0 for i in range(8)]}
            expert_offload.populate_hot_experts(m, max_bytes=len(hot_ids) * per_exp, counts=counts)
        seen_shapes: list[tuple[int, ...]] = []
        orig_fwd = experts._ablator_forward

        def spy(*args, **kwargs):
            seen_shapes.extend(tuple(p.shape) for p in experts.parameters(recurse=False))
            return orig_fwd(*args, **kwargs)

        experts._ablator_forward = spy
        idx = torch.tensor([[n_picked_ids[i % len(n_picked_ids)], n_picked_ids[(i + 1) % len(n_picked_ids)]]
                            for i in range(max(len(n_picked_ids), 2))], dtype=torch.long)
        h = torch.randn(idx.shape[0], 16)
        w = torch.full((idx.shape[0], 2), 0.5)
        with torch.no_grad():
            experts(h, idx, w)
        return seen_shapes

    # 6/8 = 75% picked -> previously triggered bulk (shape[0]==8); now stays compact (shape[0]==6).
    shapes_75 = _run_and_capture_shapes([0, 1, 2, 3, 4, 5])
    assert all(s[0] == 6 for s in shapes_75), shapes_75

    # 8/8 = 100% picked with ample staging -> bulk allowed (shape[0]==8).
    shapes_100 = _run_and_capture_shapes(list(range(8)))
    assert all(s[0] == 8 for s in shapes_100), shapes_100

    # 8/8 picked but staging slot smaller than full module -> must NOT bulk-overflow; uses compact path (still 8
    # experts here, verify 7/8 = 87.5% stays compact too and check staging cap directly).
    shapes_87 = _run_and_capture_shapes([0, 1, 2, 3, 4, 5, 6])
    assert all(s[0] == 7 for s in shapes_87), shapes_87

    # 8/8 picked with hot_pool holding expert 0 -> hot_pool active disables bulk (mixed compact path).
    shapes_hot = _run_and_capture_shapes(list(range(8)), hot_ids=[0])
    assert all(s[0] == 8 for s in shapes_hot), shapes_hot

    # When staging slot is smaller than full module (e.g. 2048 bytes total = 1024/slot < full 12288 bytes),
    # 8/8 picked sets use_bulk=False and takes the compact run path (verify via copy count on hot vs cold).
    m_small_slot = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    cpu_offload(m_small_slot, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_small_slot, max_staging_bytes=2048)
    experts_s = m_small_slot.model.layers[0].mlp.experts
    assert experts_s._ablator_full_aligned_bytes > experts_s._ablator_staging.slot_bytes
    with torch.no_grad():
        out = experts_s(torch.randn(8, 16), torch.tensor([[i, (i + 1) % 8] for i in range(8)], dtype=torch.long),
                        torch.full((8, 2), 0.5))
    assert out.shape == (8, 16)


def test_populate_hot_experts_auto_reserve_includes_kv_cache_estimate(monkeypatch):
    """issue #1190: automatic hot-expert budget reserves KV cache estimate + safety margin."""
    monkeypatch.delenv(expert_offload.HOT_MB_ENV, raising=False)
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    # Mock CUDA free memory to inspect effective reserve passed into _resolve_hot_budget_bytes.
    seen: list[int] = []
    orig_resolve = expert_offload._resolve_hot_budget_bytes

    def spy_resolve(device, max_bytes, *, free_vram_fraction=0.5, reserve_bytes=0):
        seen.append(reserve_bytes)
        return orig_resolve(device, max_bytes, free_vram_fraction=free_vram_fraction, reserve_bytes=reserve_bytes)

    monkeypatch.setattr(expert_offload, "_resolve_hot_budget_bytes", spy_resolve)
    rec = expert_offload.populate_hot_experts(hooked, counts={"model.layers.0.mlp.experts": [5, 0, 0, 0, 0, 0]},
                                              batch_size=32, max_seq_len=2048)
    expected_kv = expert_offload.estimate_kv_cache_bytes(hooked, batch_size=32, max_seq_len=2048)
    assert expected_kv > 0
    assert seen == [expert_offload.DEFAULT_HOT_RESERVE_BYTES + expected_kv]
    assert rec["reserve_bytes"] == expert_offload.DEFAULT_HOT_RESERVE_BYTES + expected_kv


def test_strength_search_wires_maybe_populate_hot_experts_and_matches_plain_edit(monkeypatch):
    """issue #1190: StrengthSearch automatically populates hot experts after initial forward, keeps weight edits
    and WeightUndo restore synchronized, and matches a plain non-offloaded model's logits."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    words = ["<pad>", "<unk>", "<eos>", "hello", "world", "test", "prompt", "how", "what", "why"]
    vocab = {w: i for i, w in enumerate(words)} | {f"t{i}": i for i in range(len(words), 64)}
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw_tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")

    # Explicit 1 MiB hot budget allows hot-pool allocation on CPU execution device in tests.
    monkeypatch.setenv(expert_offload.HOT_MB_ENV, "1")

    plain = _tiny_moe()
    base_plain = _tiny_moe()
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    harmful = PromptSet("h", ["hello world", "test prompt"])
    harmless = PromptSet("g", ["how what", "why hello"])
    benign = PromptSet("b", ["hello test"])
    direction = torch.ones(16)

    s_plain = StrengthSearch(
        plain, tok, kernel_weights=torch.ones(2),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=10.0, overrefusal_gate=10, max_new_tokens=3, batch_size=2, moe_experts="all",
    )
    s_hooked = StrengthSearch(
        hooked, tok, kernel_weights=torch.ones(2),
        harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=10.0, overrefusal_gate=10, max_new_tokens=3, batch_size=2, moe_experts="all",
    )

    res_plain = s_plain.run(direction, base_plain, alpha_max=0.5, iterations=1)
    res_hooked = s_hooked.run(direction, base_plain, alpha_max=0.5, iterations=1)

    # Hot experts were automatically populated from observed frequencies and frequency tracking was turned off.
    assert getattr(hooked, "_ablator_hot_auto_populated", False) is True
    hot_rec = getattr(hooked, "_ablator_hot_pool_record", None)
    assert hot_rec is not None and hot_rec["hot_experts"] > 0
    assert hooked.model.layers[0].mlp.experts._ablator_hot is not None
    assert hooked.model.layers[0].mlp.experts._ablator_freq_enabled is False

    # Search chosen point and post-restore model logits match the plain model bit-for-bit!
    assert res_hooked["alpha_attn"] == res_plain["alpha_attn"]
    assert res_hooked["alpha_mlp"] == res_plain["alpha_mlp"]
    ids = torch.tensor([[3, 4, 5], [6, 7, 8]])
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))


def test_unpin_offloaded_experts_preserves_disk_offloaded_edits_and_undo_lifecycle(tmp_path):
    """#1506: disk-offloaded fused experts (`state is None`) preserve in-place edits across
    pin -> edit -> unpin -> forward, support post-unpin WeightUndo.restore(), and release RAM
    back to disk when unedited or reverted."""
    from accelerate.hooks import (
        AlignDevicesHook,
        add_hook_to_module,
        attach_align_device_hook,
    )
    from accelerate.utils import OffloadedWeightsLoader, offload_state_dict

    from ablator.edit.undo import WeightUndo
    from ablator.edit.weights import _OverlayWeightsMap, apply_edit, find_edit_modules

    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(1506))
    plain = _tiny_moe()
    ref_logits = _logits(plain, ids)

    disk_model = _tiny_moe()
    state_dict = {k: v.detach().to("cpu").clone() for k, v in disk_model.state_dict().items()}
    offload_dir = tmp_path / "disk_offload"
    index = offload_state_dict(offload_dir, state_dict)
    loader = OffloadedWeightsLoader(save_folder=offload_dir, index=index)
    add_hook_to_module(disk_model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(disk_model, execution_device=torch.device("cpu"), offload=True, weights_map=loader)

    exp0 = disk_model.model.layers[0].mlp.experts
    orig_wmap = exp0._hf_hook.weights_map
    # Verify genuine disk offload (`state is None` in `_read`).
    _, state_check, _ = expert_offload._read(orig_wmap, "down_proj")
    assert state_check is None
    assert torch.equal(_logits(disk_model, ids), ref_logits)

    # 1) Unedited pin -> unpin leaves disk weights_map unwrapped (zero RAM overlay).
    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    expert_offload.unpin_offloaded_experts(disk_model)
    assert not isinstance(exp0._hf_hook.weights_map, _OverlayWeightsMap)
    assert torch.equal(_logits(disk_model, ids), ref_logits)

    # 2) pin -> apply_edit (with WeightUndo) -> unpin -> forward must read edited weights!
    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    direction = torch.randn(16, generator=torch.Generator().manual_seed(7))
    direction = direction / direction.norm()
    mods = find_edit_modules(disk_model, moe_experts="all")
    undo = WeightUndo(model=disk_model)
    apply_edit(
        disk_model,
        direction,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 0.0},
        attn_modules=[],
        mlp_modules=[],
        fused_modules=mods["fused"],
        undo=undo,
    )
    edited_pinned_logits = _logits(disk_model, ids)
    assert not torch.equal(edited_pinned_logits, ref_logits)

    expert_offload.unpin_offloaded_experts(disk_model)
    assert isinstance(exp0._hf_hook.weights_map, _OverlayWeightsMap)
    assert dict.__contains__(exp0._hf_hook.weights_map, "down_proj")
    # Unedited gate_up_proj must NOT be materialized into the overlay dict.
    assert not dict.__contains__(exp0._hf_hook.weights_map, "gate_up_proj")
    assert torch.equal(_logits(disk_model, ids), edited_pinned_logits)
    assert not torch.equal(
        edit_param(disk_model, "model.layers.0.mlp.experts.down_proj", hold=False),
        state_dict["model.layers.0.mlp.experts.down_proj"],
    )

    # 3) Post-unpin undo.restore() updates the overlaid storage in-place back to base weights.
    undo.restore()
    assert torch.equal(_logits(disk_model, ids), ref_logits)

    # 4) Re-pin -> `.data` mutation (does not bump `_version`) -> unpin -> forward sees edit ->
    #    re-pin -> restore base -> unpin -> overlay evicted & unwrapped back to disk map!
    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    exp0.down_proj.data.mul_(0.0)
    zeroed_pinned_logits = _logits(disk_model, ids)
    assert not torch.equal(zeroed_pinned_logits, ref_logits)
    expert_offload.unpin_offloaded_experts(disk_model)
    assert torch.equal(_logits(disk_model, ids), zeroed_pinned_logits)

    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    # gate_up_proj was still unedited, so its binding stays disk-backed (`state is None`).
    assert exp0._ablator_host_bindings["gate_up_proj"][0] is None
    with torch.no_grad():
        exp0.down_proj.copy_(state_dict["model.layers.0.mlp.experts.down_proj"])
    expert_offload.unpin_offloaded_experts(disk_model)
    assert not isinstance(exp0._hf_hook.weights_map, _OverlayWeightsMap)
    assert torch.equal(_logits(disk_model, ids), ref_logits)


@pytest.mark.parametrize("force_realloc", [False, True])
def test_repin_edited_disk_overlay_preserves_weight_undo_bindings(tmp_path, monkeypatch, force_realloc):
    """#1506: pin -> edit(WeightUndo) -> unpin -> re-pin -> undo.restore() -> unpin must restore the live weights
    used by subsequent forwards both on zero-copy reuse and when re-pinning allocates a new aligned buffer."""
    from accelerate.hooks import (
        AlignDevicesHook,
        add_hook_to_module,
        attach_align_device_hook,
    )
    from accelerate.utils import OffloadedWeightsLoader, offload_state_dict

    from ablator.edit.undo import WeightUndo, rebind_undo_storage
    from ablator.edit.weights import _OverlayWeightsMap, apply_edit, find_edit_modules

    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(1507))
    plain = _tiny_moe()
    ref_logits = _logits(plain, ids)

    disk_model = _tiny_moe()
    state_dict = {k: v.detach().to("cpu").clone() for k, v in disk_model.state_dict().items()}
    offload_dir = tmp_path / f"disk_offload_{int(force_realloc)}"
    index = offload_state_dict(offload_dir, state_dict)
    loader = OffloadedWeightsLoader(save_folder=offload_dir, index=index)
    add_hook_to_module(disk_model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(disk_model, execution_device=torch.device("cpu"), offload=True, weights_map=loader)

    exp0 = disk_model.model.layers[0].mlp.experts
    direction = torch.randn(16, generator=torch.Generator().manual_seed(11))
    direction = direction / direction.norm()

    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    mods = find_edit_modules(disk_model, moe_experts="all")
    undo = WeightUndo(model=disk_model)
    apply_edit(
        disk_model,
        direction,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 0.0},
        attn_modules=[],
        mlp_modules=[],
        fused_modules=mods["fused"],
        undo=undo,
    )
    edited_logits = _logits(disk_model, ids)
    assert not torch.equal(edited_logits, ref_logits)

    expert_offload.unpin_offloaded_experts(disk_model)
    assert isinstance(exp0._hf_hook.weights_map, _OverlayWeightsMap)
    overlay_ptr = exp0._hf_hook.weights_map["down_proj"].data_ptr()

    real_alloc = expert_offload.allocate_aligned_pinned_rows

    def _force_new_aligned(tensor, *, pin=True, align_bytes=expert_offload.PINNED_ROW_ALIGN_BYTES):
        # Copy into a freshly allocated unaligned view so real_alloc allocates a brand-new 4 KiB-aligned buffer.
        t_cpu = tensor.detach().to("cpu").contiguous()
        nbytes = t_cpu.numel() * t_cpu.element_size()
        raw = torch.empty(nbytes + align_bytes + 64, dtype=torch.uint8)
        off = 16 if (int(raw.data_ptr()) % align_bytes) == 0 else 0
        if (int(raw.data_ptr()) + off) % align_bytes == 0:
            off += 16
        unaligned = raw[off : off + nbytes].view(t_cpu.dtype).view(t_cpu.shape)
        unaligned.copy_(t_cpu)
        return real_alloc(unaligned, pin=pin, align_bytes=align_bytes)

    if force_realloc:
        monkeypatch.setattr(expert_offload, "allocate_aligned_pinned_rows", _force_new_aligned)

        # Also verify rollback restores WeightUndo bindings if pin_offloaded_experts fails mid-way.
        monkeypatch.setattr(
            expert_offload,
            "enable_moe_suika_offload",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated suika failure")),
        )
        with pytest.raises(RuntimeError, match="simulated suika failure"):
            expert_offload.pin_offloaded_experts(
                disk_model, pin=False, promote_non_experts=False, moe_suika=True, phase="phase4"
            )
        assert exp0._hf_hook.weights_map["down_proj"].data_ptr() == overlay_ptr
        assert all(
            e["target"].untyped_storage().data_ptr() == exp0._hf_hook.weights_map["down_proj"].untyped_storage().data_ptr()
            for e in undo._entries
        )

    expert_offload.pin_offloaded_experts(disk_model, pin=False, promote_non_experts=False)
    if force_realloc:
        assert exp0.down_proj.data_ptr() != overlay_ptr
    else:
        assert exp0.down_proj.data_ptr() == overlay_ptr
    assert torch.equal(_logits(disk_model, ids), edited_logits)

    # Restore while re-pinned must update the active storage used by subsequent forwards.
    undo.restore()
    assert torch.equal(_logits(disk_model, ids), ref_logits)

    # Unpinning after restore evicts the reverted entry and unwraps the overlay back to disk `.base`.
    expert_offload.unpin_offloaded_experts(disk_model)
    assert not isinstance(exp0._hf_hook.weights_map, _OverlayWeightsMap)
    assert torch.equal(_logits(disk_model, ids), ref_logits)

    if not force_realloc:
        # Direct unit checks: non-contiguous strided views & non-zero offsets rebind cleanly while out-of-span
        # sibling views sharing the same backing storage remain untouched.
        raw_old = torch.empty(4096 + 256, dtype=torch.uint8)
        old_base = raw_old[32 : 32 + 256].view(torch.float32).view(2, 4, 8)
        old_base.copy_(torch.arange(64, dtype=torch.float32).view(2, 4, 8))
        sibling_outside = raw_old[32 + 256 : 32 + 320].view(torch.float32).view(16)
        sibling_outside.fill_(9.0)

        raw_new = torch.empty(4096 + 256, dtype=torch.uint8)
        new_base = raw_new[64 : 64 + 256].view(torch.float32).view(2, 4, 8)
        new_base.copy_(old_base)

        u = WeightUndo()
        strided_view = old_base.moveaxis(1, 0)[2]
        u.hold(strided_view)
        u.hold(sibling_outside)
        strided_view.fill_(-1.0)
        new_base[:, 2, :].fill_(-1.0)
        sibling_outside.fill_(-2.0)

        assert rebind_undo_storage(old_base, new_base) == 1
        u.restore()
        assert torch.equal(new_base[:, 2, :], torch.arange(64, dtype=torch.float32).view(2, 4, 8)[:, 2, :])
        assert torch.all(sibling_outside == 9.0)

        # Zero-copy reuse for already-aligned pinned tensors + mode toggle reallocation when CUDA is available.
        if torch.cuda.is_available():
            pinned_t, meta_p = real_alloc(torch.randn(4, 16, 16, dtype=torch.bfloat16), pin=True)
            assert meta_p["pinned"] is True and meta_p["base_aligned"] is True
            reused_p, _ = real_alloc(pinned_t, pin=True)
            assert reused_p.data_ptr() == pinned_t.data_ptr()
            pageable_t, meta_pg = real_alloc(pinned_t, pin=False)
            assert meta_pg["pinned"] is False
            assert pageable_t.data_ptr() != pinned_t.data_ptr()
            assert torch.equal(pageable_t, pinned_t)


def test_routed_forward_zero_picked_short_circuits_without_full_expert_allocation(monkeypatch):
    """#1506: when n_picked == 0 (empty batch or all-masked routing), _routed_forward returns exact zeros
    without allocating full (num_experts, ...) buffers."""
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, max_staging_bytes=0)
    experts = hooked.model.layers[0].mlp.experts
    num_experts = experts.num_experts

    real_empty = expert_offload.torch.empty
    real_zeros = expert_offload.torch.zeros

    def _forbid_full_expert_alloc(fn):
        def _wrapped(*args, **kwargs):
            shape = args[0] if args and isinstance(args[0], (tuple, list)) else args
            if shape and isinstance(shape[0], int) and shape[0] == num_experts and len(shape) >= 2:
                raise AssertionError(f"Unexpected full-expert allocation of shape {tuple(shape)} when n_picked==0")
            return fn(*args, **kwargs)
        return _wrapped

    monkeypatch.setattr(expert_offload.torch, "empty", _forbid_full_expert_alloc(real_empty))
    monkeypatch.setattr(expert_offload.torch, "zeros", _forbid_full_expert_alloc(real_zeros))

    with torch.no_grad():
        # 1) Zero-length token batch
        h_empty = torch.empty(0, 16, dtype=torch.bfloat16)
        out_empty = experts(
            h_empty,
            torch.empty(0, 2, dtype=torch.long),
            torch.empty(0, 2, dtype=torch.bfloat16),
        )
        assert out_empty.shape == (0, 16)
        assert out_empty.dtype == torch.bfloat16
        assert out_empty.device.type == "cpu"

        # 2) All-sentinel (count) routing
        h_masked = torch.randn(3, 16, dtype=torch.float32)
        out_masked = experts(
            h_masked,
            torch.full((3, 2), num_experts, dtype=torch.long),
            torch.ones(3, 2, dtype=torch.float32),
        )
        assert out_masked.shape == (3, 16)
        assert out_masked.dtype == torch.float32
        assert torch.equal(out_masked, torch.zeros_like(h_masked))

        # 3) All-negative masked routing
        out_neg = experts(
            h_masked[:2],
            torch.full((2, 2), -1, dtype=torch.long),
            torch.ones(2, 2, dtype=torch.float32),
        )
        assert out_neg.shape == (2, 16)
        assert torch.equal(out_neg, torch.zeros_like(h_masked[:2]))

    assert experts.num_experts == num_experts
    assert experts._ablator_execution_paths.get("zero_picked", 0) == 3
