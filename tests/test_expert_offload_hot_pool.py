"""Routing-frequency hot-expert GPU resident pool and edit-time synchronization tests (issue #1112)."""

from __future__ import annotations

import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import apply_edit, find_edit_modules

try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None
if Qwen3MoeConfig is None:
    pytest.skip("this transformers has no Qwen3-MoE to offload", allow_module_level=True)


def _tiny_moe(*, num_experts: int = 6, num_experts_per_tok: int = 2, num_hidden_layers: int = 2):
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    return model.eval()


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def _one_expert_bytes(experts_module) -> int:
    return sum(p[0].numel() * p.element_size() for p in experts_module.parameters(recurse=False))


def test_frequency_collection_tracks_routed_hits_and_supports_toggle_and_reset():
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts

    # Direct forward with known indices (including sentinel `6` and negative `-1` which must be ignored).
    h = torch.randn(3, 16)
    w = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]])
    with torch.no_grad():
        mod0(h, torch.tensor([[1, 4], [1, 2], [4, 6]], dtype=torch.long), w)
        mod0(h[:1], torch.tensor([[1, -1]], dtype=torch.long), w[:1])

    freqs = expert_offload.get_expert_frequencies(hooked)
    assert freqs["model.layers.0.mlp.experts"] == [0, 3, 1, 0, 2, 0]
    assert freqs["model.layers.1.mlp.experts"] == [0, 0, 0, 0, 0, 0]

    # Disabling frequency tracking freezes counts.
    expert_offload.set_frequency_tracking(hooked, False)
    with torch.no_grad():
        mod0(h[:1], torch.tensor([[0, 5]], dtype=torch.long), w[:1])
    assert expert_offload.get_expert_frequencies(hooked)["model.layers.0.mlp.experts"] == [0, 3, 1, 0, 2, 0]

    # Re-enabling and resetting zeroes all counters.
    expert_offload.set_frequency_tracking(hooked, True)
    expert_offload.reset_expert_frequencies(hooked)
    assert expert_offload.get_expert_frequencies(hooked)["model.layers.0.mlp.experts"] == [0, 0, 0, 0, 0, 0]
    assert expert_offload.get_expert_frequencies(hooked)["model.layers.1.mlp.experts"] == [0, 0, 0, 0, 0, 0]

    # Full model forward populates both layers' counters automatically.
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(2))
    _logits(hooked, ids)
    freqs_after = expert_offload.get_expert_frequencies(hooked)
    # 2 * 5 tokens * 2 experts per token = 20 hits per layer.
    assert sum(freqs_after["model.layers.0.mlp.experts"]) == 20
    assert sum(freqs_after["model.layers.1.mlp.experts"]) == 20
    assert mod1._ablator_freq_counts.sum().item() == 20


def test_populate_hot_experts_respects_budget_global_ranking_and_anchors():
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    per_expert = _one_expert_bytes(mod0)

    # Layer 0 has much higher counts than layer 1; test both module-name and module-object keys.
    explicit_counts = {
        "model.layers.0.mlp.experts": [100, 80, 60, 0, 10, 5],
        mod1: {2: 50, 5: 40, 0: 1},
    }

    # Budget fits exactly 3 experts -> globally hottest are L0:[0(100), 1(80), 2(60)].
    rec = expert_offload.populate_hot_experts(hooked, max_bytes=3 * per_expert, counts=explicit_counts)
    assert rec["hot_experts"] == 3
    assert rec["resident_bytes"] == 3 * per_expert
    assert rec["by_module"] == {"model.layers.0.mlp.experts": [0, 1, 2]}
    assert mod1._ablator_hot is None

    # With anchor_per_module=1 and budget=3 experts -> L0 gets anchor 0(100), L1 gets anchor 2(50),
    # remaining slot goes to next globally hottest L0:1(80).
    rec_anchor = expert_offload.populate_hot_experts(
        hooked, max_bytes=3 * per_expert, counts=explicit_counts, anchor_per_module=1
    )
    assert rec_anchor["hot_experts"] == 3
    assert rec_anchor["resident_bytes"] == 3 * per_expert
    assert rec_anchor["by_module"] == {
        "model.layers.0.mlp.experts": [0, 1],
        "model.layers.1.mlp.experts": [2],
    }

    # Dynamic slot expansion: increasing max_bytes to 5 experts expands pool cleanly.
    rec_expanded = expert_offload.populate_hot_experts(
        hooked, max_bytes=5 * per_expert, counts=explicit_counts, min_hits=10
    )
    assert rec_expanded["hot_experts"] == 5
    assert rec_expanded["resident_bytes"] == 5 * per_expert
    assert rec_expanded["by_module"] == {
        "model.layers.0.mlp.experts": [0, 1, 2],
        "model.layers.1.mlp.experts": [2, 5],
    }

    # min_hits filters out low-hit experts even if budget is unlimited.
    rec_filtered = expert_offload.populate_hot_experts(
        hooked, max_bytes=100 * per_expert, counts=explicit_counts, min_hits=50
    )
    assert rec_filtered["by_module"] == {
        "model.layers.0.mlp.experts": [0, 1, 2],
        "model.layers.1.mlp.experts": [2],
    }


def test_routed_forward_all_hot_mixed_and_all_cold_exact_equivalence_and_copy_counts(monkeypatch):
    # Use top_k=3 to also verify floating-point accumulation order is bit-for-bit identical!
    plain = _tiny_moe(num_experts=6, num_experts_per_tok=3, num_hidden_layers=1)
    hooked = _tiny_moe(num_experts=6, num_experts_per_tok=3, num_hidden_layers=1)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    plain_mod = plain.model.layers[0].mlp.experts
    mod = hooked.model.layers[0].mlp.experts
    per_expert = _one_expert_bytes(mod)

    # Pin experts {1, 2, 5} as hot.
    rec = expert_offload.populate_hot_experts(
        hooked,
        max_bytes=3 * per_expert,
        counts={mod: [0, 30, 20, 0, 0, 10]},
    )
    assert rec["by_module"] == {"model.layers.0.mlp.experts": [1, 2, 5]}

    # Track copies from CPU source storage vs GPU resident storage by comparing storage data_ptr.
    cpu_storage_ptrs = {p.untyped_storage().data_ptr() for p in mod.parameters(recurse=False)}
    hot_storage_ptrs = {t.untyped_storage().data_ptr() for t in mod._ablator_hot.resident.values()}
    assert cpu_storage_ptrs.isdisjoint(hot_storage_ptrs)

    copy_counts = {"h2d": 0, "d2d": 0}
    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        src_ptr = src.untyped_storage().data_ptr()
        if src_ptr in cpu_storage_ptrs:
            copy_counts["h2d"] += 1
        elif src_ptr in hot_storage_ptrs:
            copy_counts["d2d"] += 1
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)

    torch.manual_seed(99)
    h = torch.randn(2, 16)
    w = torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])

    # 1) All-hot fast path: routed experts {1, 2, 5} -> 0 H2D copies AND 0 D2D copies!
    idx_all_hot = torch.tensor([[1, 2, 5], [5, 1, 2]], dtype=torch.long)
    copy_counts["h2d"] = copy_counts["d2d"] = 0
    with torch.no_grad():
        out_hot = mod(h, idx_all_hot, w)
        ref_hot = plain_mod(h, idx_all_hot, w)
    assert torch.equal(out_hot, ref_hot)
    assert copy_counts["h2d"] == 0 and copy_counts["d2d"] == 0

    # 2) Mixed hot+cold path: routed experts {0 (cold), 1 (hot), 2 (hot), 3 (cold), 5 (hot)}
    #    Only cold experts {0} and {3} trigger H2D; hot experts {1, 2} and {5} trigger D2D.
    #    2 params * 2 cold runs = 4 H2D copies (not 5 experts, and NOT bulk!).
    idx_mixed = torch.tensor([[0, 1, 5], [2, 3, 1]], dtype=torch.long)
    copy_counts["h2d"] = copy_counts["d2d"] = 0
    with torch.no_grad():
        out_mixed = mod(h, idx_mixed, w)
        ref_mixed = plain_mod(h, idx_mixed, w)
    assert torch.equal(out_mixed, ref_mixed)
    assert copy_counts["h2d"] == 2 * len(mod._ablator_pinned["names"])
    assert copy_counts["d2d"] == 2 * len(mod._ablator_pinned["names"])

    # 3) All-cold path: routed experts {0, 3, 4} -> H2D only, 0 D2D copies.
    idx_cold = torch.tensor([[0, 3, 4], [4, 0, 3]], dtype=torch.long)
    copy_counts["h2d"] = copy_counts["d2d"] = 0
    with torch.no_grad():
        out_cold = mod(h, idx_cold, w)
        ref_cold = plain_mod(h, idx_cold, w)
    assert torch.equal(out_cold, ref_cold)
    assert copy_counts["h2d"] > 0 and copy_counts["d2d"] == 0


def test_apply_edit_and_weight_undo_restore_sync_hot_experts():
    ids = torch.randint(0, 64, (2, 6), generator=torch.Generator().manual_seed(7))

    # Reference model (plain, no offload/hot pool).
    plain = _tiny_moe()
    ref_orig = _logits(plain, ids)

    # Offloaded + pinned + hot-pooled model.
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    # Run calibration forward to collect real routing frequencies, then pin ALL routed experts as hot!
    _logits(hooked, ids)
    per_expert = _one_expert_bytes(hooked.model.layers[0].mlp.experts)
    rec = expert_offload.populate_hot_experts(hooked, max_bytes=12 * per_expert, min_hits=1)
    assert rec["hot_experts"] > 0
    assert torch.equal(_logits(hooked, ids), ref_orig)

    # Apply a weight edit reaching all routed fused experts, recording into WeightUndo.
    torch.manual_seed(123)
    direction = torch.randn(16)
    plain_mods = find_edit_modules(plain, moe_experts="all", targets="out")
    hooked_mods = find_edit_modules(hooked, moe_experts="all", targets="out")

    undo = WeightUndo()
    apply_edit(
        plain,
        direction,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=plain_mods["attn"],
        mlp_modules=plain_mods["mlp"],
        fused_modules=plain_mods["fused"],
    )
    apply_edit(
        hooked,
        direction,
        attn_alphas={0: 0.0, 1: 0.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=hooked_mods["attn"],
        mlp_modules=hooked_mods["mlp"],
        fused_modules=hooked_mods["fused"],
        undo=undo,
    )

    ref_edited = _logits(plain, ids)
    assert not torch.equal(ref_edited, ref_orig)
    # Hot-expert GPU resident copies MUST reflect the edited weights (exact bit match, never stale!).
    assert torch.equal(_logits(hooked, ids), ref_edited)

    # Undo restores CPU weights AND automatically syncs hot-expert GPU copies back to original weights!
    undo.restore()
    assert torch.equal(_logits(hooked, ids), ref_orig)


def test_standalone_weight_undo_with_model_syncs_hot_experts():
    hooked = _tiny_moe(num_hidden_layers=1)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    mod = hooked.model.layers[0].mlp.experts
    per_expert = _one_expert_bytes(mod)
    expert_offload.populate_hot_experts(hooked, max_bytes=2 * per_expert, counts={mod: [10, 5, 0, 0, 0, 0]})

    ids = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(11))
    orig_logits = _logits(hooked, ids)

    undo = WeightUndo(model=hooked)
    with torch.no_grad():
        undo.hold(mod.down_proj)
        mod.down_proj.zero_()
    expert_offload.sync_hot_experts(hooked)
    assert not torch.equal(_logits(hooked, ids), orig_logits)

    undo.restore()
    assert torch.equal(_logits(hooked, ids), orig_logits)


def test_grad_enabled_forward_is_safe_when_hot_pool_is_synced_before_backward():
    """Autograd forward must not share mutable resident buffers that `sync_hot_experts` overwrites before backward."""
    plain = _tiny_moe(num_hidden_layers=1)
    hooked = _tiny_moe(num_hidden_layers=1)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    mod = hooked.model.layers[0].mlp.experts
    per_expert = _one_expert_bytes(mod)
    expert_offload.populate_hot_experts(hooked, max_bytes=6 * per_expert, counts={mod: [10] * 6})

    torch.manual_seed(42)
    x0 = torch.randn(2, 16)
    x_plain = x0.clone().detach().requires_grad_(True)
    x_hooked = x0.clone().detach().requires_grad_(True)
    idx = torch.tensor([[0, 2], [1, 4]], dtype=torch.long)
    w = torch.tensor([[0.6, 0.4], [0.3, 0.7]])

    y_plain = plain.model.layers[0].mlp.experts(x_plain, idx, w)
    y_hooked = mod(x_hooked, idx, w)

    # Mutate weights and sync hot pool in-place BEFORE backward!
    with torch.no_grad():
        mod.down_proj.zero_()
    expert_offload.sync_hot_experts(hooked)

    y_plain.sum().backward()
    y_hooked.sum().backward()

    assert torch.equal(y_hooked.detach(), y_plain.detach())
    assert torch.equal(x_hooked.grad, x_plain.grad)


def test_clear_invalidate_and_unpin_release_hot_expert_buffers():
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(19))
    reference = _logits(_tiny_moe(), ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    pin_rec = expert_offload.pin_offloaded_experts(hooked)

    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    per_expert = _one_expert_bytes(mod0)

    pop_rec = expert_offload.populate_hot_experts(
        hooked,
        max_bytes=4 * per_expert,
        counts={mod0: [10, 8, 0, 0, 0, 0], mod1: [9, 7, 0, 0, 0, 0]},
    )
    assert pop_rec["hot_experts"] == 4 and pop_rec["resident_bytes"] == 4 * per_expert

    # Single-module invalidation clears only layer 0.
    inv = expert_offload.invalidate_hot_experts(hooked, module="model.layers.0.mlp.experts")
    assert inv == {"modules": 1, "released_bytes": 2 * per_expert}
    assert mod0._ablator_hot is None and mod1._ablator_hot is not None
    assert torch.equal(_logits(hooked, ids), reference)

    # Full clear releases remaining layer 1.
    clr = expert_offload.clear_hot_experts(hooked)
    assert clr == {"modules": 1, "released_bytes": 2 * per_expert}
    assert mod1._ablator_hot is None
    assert expert_offload.clear_hot_experts(hooked) == {"modules": 0, "released_bytes": 0}

    # Re-populate and verify unpin_offloaded_experts releases BOTH hot pool and staging pool + counters.
    pop_rec2 = expert_offload.populate_hot_experts(
        hooked,
        max_bytes=2 * per_expert,
        counts={mod0: [10, 8, 0, 0, 0, 0]},
    )
    cleanup = expert_offload.unpin_offloaded_experts(hooked)
    assert cleanup == {
        "modules": 2,
        "released_bytes": pin_rec["staging_bytes"] + pop_rec2["resident_bytes"],
    }
    for mod in (mod0, mod1):
        assert not hasattr(mod, "_ablator_hot")
        assert not hasattr(mod, "_ablator_freq_counts")
        assert not hasattr(mod, "_ablator_freq_enabled")
        assert not hasattr(mod, "_ablator_module_name")
    assert torch.equal(_logits(hooked, ids), reference)


def test_populate_hot_experts_handles_oom_gracefully_and_validates_env(monkeypatch):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts
    per_expert = _one_expert_bytes(mod0)

    # Validation errors on env var and arguments.
    monkeypatch.setenv(expert_offload.HOT_MB_ENV, "-5")
    with pytest.raises(ValueError, match=expert_offload.HOT_MB_ENV):
        expert_offload.populate_hot_experts(hooked)
    monkeypatch.setenv(expert_offload.HOT_MB_ENV, "not_an_int")
    with pytest.raises(ValueError, match=expert_offload.HOT_MB_ENV):
        expert_offload.populate_hot_experts(hooked)
    monkeypatch.delenv(expert_offload.HOT_MB_ENV, raising=False)

    with pytest.raises(ValueError, match="max_bytes"):
        expert_offload.populate_hot_experts(hooked, max_bytes=-1)
    with pytest.raises(ValueError, match="min_hits"):
        expert_offload.populate_hot_experts(hooked, max_bytes=per_expert, min_hits=-1)

    # OOM on second module's allocation keeps first module cleanly populated.
    real_empty = expert_offload.torch.empty
    num_params = len(mod0._ablator_pinned["names"])
    calls = {"n": 0}

    def oom_on_second_module(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > num_params:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", oom_on_second_module)
    rec = expert_offload.populate_hot_experts(
        hooked,
        max_bytes=4 * per_expert,
        counts={mod0: [10, 0, 0, 0, 0, 0], mod1: [10, 0, 0, 0, 0, 0]},
    )
    assert rec["modules"] == 1
    assert rec["hot_experts"] == 1
    assert mod0._ablator_hot is not None and mod1._ablator_hot is None


def test_dynamic_cuda_budget_includes_reusable_cached_memory_and_sync_orders_streams(monkeypatch):
    # 1) Verify dynamic budget includes PyTorch caching allocator's unallocated reserved bytes.
    monkeypatch.delenv(expert_offload.HOT_MB_ENV, raising=False)
    monkeypatch.setattr(expert_offload.torch.cuda, "is_available", lambda: True)
    # Driver reports 600 MiB free, PyTorch holds 1000 MiB reserved with 200 MiB allocated -> 800 MiB reusable cached.
    mib = 1024 * 1024
    monkeypatch.setattr(expert_offload.torch.cuda, "mem_get_info", lambda dev: (600 * mib, 4096 * mib))
    monkeypatch.setattr(expert_offload.torch.cuda, "memory_reserved", lambda dev: 1000 * mib)
    monkeypatch.setattr(expert_offload.torch.cuda, "memory_allocated", lambda dev: 200 * mib)
    budget = expert_offload._resolve_hot_budget_bytes(
        torch.device("cuda:0"), None, free_vram_fraction=0.5, reserve_bytes=400 * mib
    )
    # (600 + 800 - 400) * 0.5 = 500 MiB
    assert budget == 500 * mib

    # 2) Verify sync_from waits on copy_stream BEFORE copying and makes copy_stream wait AFTER copying.
    events: list[tuple] = []

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append(("wait_stream", self.name, other.name))

    compute_stream = FakeStream("compute")
    copy_stream = FakeStream("copy")
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", lambda dev=None: compute_stream)

    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        events.append(("copy",))
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)

    class DummyMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).view(3, 4), requires_grad=False)

    mod = DummyMod()
    hot = object.__new__(expert_offload._ModuleHotExperts)
    hot.device = torch.device("cuda:0")
    hot.hot_ids = [0, 2]
    hot.n_hot = 2
    hot.hot_slot_map = {0: 0, 2: 1}
    hot.cpu_copy_runs = [(0, 0, 1), (1, 2, 3)]
    hot.resident = {"w": torch.zeros(2, 4, dtype=torch.float32)}

    hot.sync_from(mod, copy_stream=copy_stream)
    assert events == [
        ("wait_stream", "compute", "copy"),
        ("copy",),
        ("copy",),
        ("wait_stream", "copy", "compute"),
    ]
    assert torch.equal(hot.resident["w"][0], mod.w[0])
    assert torch.equal(hot.resident["w"][1], mod.w[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_real_cuda_hot_pool_and_edit_sync_matches_bits():
    ids = torch.randint(0, 64, (2, 6), generator=torch.Generator().manual_seed(23)).to("cuda:0")

    plain = _tiny_moe().to("cuda:0")
    ref_orig = _logits(plain, ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cuda:0"))
    expert_offload.pin_offloaded_experts(hooked)
    _logits(hooked, ids)

    per_expert = _one_expert_bytes(hooked.model.layers[0].mlp.experts)
    rec = expert_offload.populate_hot_experts(hooked, max_bytes=4 * per_expert, min_hits=1)
    assert rec["hot_experts"] == 4
    assert torch.equal(_logits(hooked, ids), ref_orig)

    direction = torch.randn(16, device="cuda:0")
    plain_mods = find_edit_modules(plain, moe_experts="all", targets="out")
    hooked_mods = find_edit_modules(hooked, moe_experts="all", targets="out")
    undo = WeightUndo()
    apply_edit(
        plain, direction, attn_alphas={0: 0.0, 1: 0.0}, mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=plain_mods["attn"], mlp_modules=plain_mods["mlp"], fused_modules=plain_mods["fused"],
    )
    apply_edit(
        hooked, direction, attn_alphas={0: 0.0, 1: 0.0}, mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=hooked_mods["attn"], mlp_modules=hooked_mods["mlp"], fused_modules=hooked_mods["fused"],
        undo=undo,
    )
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))
    undo.restore()
    assert torch.equal(_logits(hooked, ids), ref_orig)
    expert_offload.unpin_offloaded_experts(hooked)
