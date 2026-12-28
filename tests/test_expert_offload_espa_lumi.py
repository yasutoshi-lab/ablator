"""ESPA/LUMI lossless BF16 MoE offload tests (issue #1415, arXiv:2612.29160).

Covers:
1. 4 KiB-aligned contiguous pinned host expert rows with shared weights_map/parameter storage.
2. Fixed-address per-layer GPU anchor slots (invariant GPU data_ptr across rebinds & dirty syncs).
3. Phase 3 weight edit (`apply_edit`) -> `WeightUndo.restore()` dirty invalidation & write-through sync
   across pinned host bindings, fixed-address anchor slots, dynamic hot pools, and 2-split CUDA Graph caches.
4. `wave` prefill (active-expert-only GPU-pool-width waves, CUDA event handoff, skipped unrouted experts,
   transfer reduction & TTFT telemetry, BF16/FP32 bitwise logit equivalence).
5. Per-layer 2-split CUDA Graph (Segment A attn+routing + transfer boundary + Segment B static-shape expert
   graph, BF16/FP32 bitwise equivalence, non-movement timing telemetry, auto-fallback on mismatch).
6. arXiv:2612.29160 Table 6 empirical policy guards (forbidding LFU and oversubscribed speculative prefetch).
7. Real CUDA GPU native BF16 end-to-end verification (skipped cleanly on CPU-only runners).
"""

from __future__ import annotations

import contextlib
import json
import types
import weakref

import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import apply_edit, find_edit_modules
from ablator.generation import deterministic_audit_mode

try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None
if Qwen3MoeConfig is None:
    pytest.skip("this transformers has no Qwen3-MoE to offload", allow_module_level=True)


def _tiny_moe(
    *,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    num_hidden_layers: int = 2,
    hidden_size: int = 16,
    moe_intermediate_size: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    experts_implementation: str | None = "eager",
):
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        moe_intermediate_size=moe_intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=hidden_size // 2,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        decoder_sparse_step=1,
        mlp_only_layers=[],
    )
    if experts_implementation is not None:
        config._experts_implementation = experts_implementation
    model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    return model.eval()


def _logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids).logits


def _one_expert_bytes(experts_module) -> int:
    return sum(p[0].numel() * p.element_size() for p in experts_module.parameters(recurse=False))


def test_4k_aligned_pinned_rows_and_shared_storage():
    # Realistic per-expert row size divisible by 4096 bytes: 64 * 32 * 2 = 4096 bytes per expert in BF16.
    t = torch.randn((4, 64, 32), dtype=torch.bfloat16)
    aligned, meta = expert_offload.allocate_aligned_pinned_rows(t, pin=False, align_bytes=4096)
    assert aligned.is_contiguous()
    assert aligned.data_ptr() % 4096 == 0
    assert torch.equal(aligned, t)
    assert meta["align_bytes"] == 4096
    assert meta["base_aligned"] is True
    assert meta["every_row_aligned"] is True
    assert meta["per_expert_bytes"] == 4096
    for eid in range(t.shape[0]):
        assert aligned[eid].data_ptr() % 4096 == 0

    with pytest.raises(ValueError, match="power of two"):
        expert_offload.allocate_aligned_pinned_rows(t, align_bytes=3000)

    # Full model pinning preserves 4 KiB base alignment AND shared storage with weights_map.
    hooked = _tiny_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    mod0 = hooked.model.layers[0].mlp.experts
    dataset = mod0._hf_hook.weights_map.dataset
    key_dn = mod0._hf_hook.weights_map.prefix + "down_proj"
    key_gu = mod0._hf_hook.weights_map.prefix + "gate_up_proj"

    rec = expert_offload.pin_offloaded_experts(hooked, pin=False)
    assert rec["pinned_row_align_bytes"] == 4096
    assert rec["all_bases_4k_aligned"] is True
    assert mod0.down_proj.data_ptr() % 4096 == 0
    assert mod0.gate_up_proj.data_ptr() % 4096 == 0
    assert dataset[key_dn].data_ptr() == mod0.down_proj.data_ptr()
    assert dataset[key_gu].data_ptr() == mod0.gate_up_proj.data_ptr()
    assert set(mod0._ablator_pinned) == {"device", "names"}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_layer_anchor_slots_fixed_address_invariant_and_bitwise_logits(dtype, monkeypatch):
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(19))
    plain = _tiny_moe(dtype=dtype)
    ref = _logits(plain, ids)

    hooked = _tiny_moe(dtype=dtype)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    mod0 = hooked.model.layers[0].mlp.experts
    mod1 = hooked.model.layers[1].mlp.experts

    # Populate 1 fixed-address anchor slot per layer from explicit frequency counts.
    rec1 = expert_offload.populate_anchor_slots(
        hooked,
        counts={
            mod0: [1, 5, 42, 3, 0, 0, 0, 0],
            mod1: [0, 0, 0, 0, 99, 2, 1, 0],
        },
    )
    assert rec1["modules"] == 2
    assert rec1["by_module"] == {
        "model.layers.0.mlp.experts": 2,
        "model.layers.1.mlp.experts": 4,
    }
    assert rec1["addresses_preserved"] is True
    ptrs_initial = rec1["fixed_data_ptrs"]
    assert torch.equal(_logits(hooked, ids), ref)

    # Rebinding to different expert IDs MUST preserve every fixed GPU/device address!
    rec2 = expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 5, mod1: 1})
    assert rec2["addresses_preserved"] is True
    assert rec2["fixed_data_ptrs"] == ptrs_initial
    assert rec2["by_module"] == {
        "model.layers.0.mlp.experts": 5,
        "model.layers.1.mlp.experts": 1,
    }
    assert torch.equal(_logits(hooked, ids), ref)

    # Verify copy behavior: all-anchor fast path does 0 H2D & 0 D2D copies; mixed path reads anchor via D2D!
    cpu_storage_ptrs = {p.untyped_storage().data_ptr() for p in mod0.parameters(recurse=False)}
    anchor_storage_ptrs = {t.untyped_storage().data_ptr() for t in mod0._ablator_anchor.buffers.values()}
    assert cpu_storage_ptrs.isdisjoint(anchor_storage_ptrs)

    counts = {"h2d": 0, "d2d_anchor": 0}
    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        ptr = src.untyped_storage().data_ptr()
        if ptr in cpu_storage_ptrs:
            counts["h2d"] += 1
        elif ptr in anchor_storage_ptrs:
            counts["d2d_anchor"] += 1
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)

    torch.manual_seed(7)
    h = torch.randn((2, 16), dtype=dtype)
    w = torch.tensor([[0.6, 0.4], [0.3, 0.7]], dtype=dtype)
    plain_mod0 = plain.model.layers[0].mlp.experts

    # 1) All-anchor routing (anchor=5): zero H2D copies AND zero D2D copies!
    idx_anchor = torch.tensor([[5, 5], [5, 5]], dtype=torch.long)
    counts["h2d"] = counts["d2d_anchor"] = 0
    with torch.no_grad():
        out_a = mod0(h, idx_anchor, w)
        ref_a = plain_mod0(h, idx_anchor, w)
    assert torch.equal(out_a, ref_a)
    assert counts["h2d"] == 0 and counts["d2d_anchor"] == 0
    prov = expert_offload.get_expert_execution_provenance(hooked)
    assert "all_anchor_direct" in prov["paths_used"]

    # 2) Mixed anchor (5) + cold (0, 3): 2 cold H2D runs * 2 params = 4 H2D, 1 anchor D2D * 2 params = 2 D2D!
    idx_mixed = torch.tensor([[0, 5], [3, 5]], dtype=torch.long)
    counts["h2d"] = counts["d2d_anchor"] = 0
    with torch.no_grad():
        out_m = mod0(h, idx_mixed, w)
        ref_m = plain_mod0(h, idx_mixed, w)
    assert torch.equal(out_m, ref_m)
    assert counts["h2d"] == 2 * len(mod0._ablator_pinned["names"])
    assert counts["d2d_anchor"] == 1 * len(mod0._ablator_pinned["names"])

    # Clean release via release_runtime_buffers and clear_anchor_slots.
    rel = expert_offload.release_runtime_buffers(hooked)
    assert rel["anchor_bytes"] > 0
    assert mod0._ablator_anchor is None and mod1._ablator_anchor is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_phase3_edit_and_weight_undo_dirty_sync_no_stale_weights(dtype):
    """Acceptance criterion: after Phase 3 weight edit -> WeightUndo.restore(), zero stale weights remain in
    fixed-address anchor slots, GPU hot-expert slots, pinned host weights_map, or 2-split CUDA Graph slots."""
    ids_prefill = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(23))
    ids_decode = torch.randint(0, 64, (1, 1), generator=torch.Generator().manual_seed(29))

    plain = _tiny_moe(num_experts=6, dtype=dtype)
    ref_orig_prefill = _logits(plain, ids_prefill)
    ref_orig_decode = _logits(plain, ids_decode)

    hooked = _tiny_moe(num_experts=6, dtype=dtype)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    # Calibrate routing frequencies, then populate ALL tiers: anchor slots, hot pool, AND 2-split CUDA Graph.
    _logits(hooked, ids_prefill)
    _logits(hooked, ids_decode)
    anchor_rec = expert_offload.populate_anchor_slots(hooked)
    ptrs_before = anchor_rec["fixed_data_ptrs"]
    per_exp = _one_expert_bytes(hooked.model.layers[0].mlp.experts)
    hot_rec = expert_offload.populate_hot_experts(hooked, max_bytes=16 * per_exp, min_hits=1)
    assert hot_rec["hot_experts"] > 0
    graph_rec = expert_offload.enable_two_split_cuda_graph(hooked, batch_tokens=1, top_k=2)
    assert graph_rec["enabled"] and graph_rec["all_bitwise_equal"]

    mod0 = hooked.model.layers[0].mlp.experts
    graph_ptrs_before = dict(mod0._ablator_graph_runner.fixed_slot_ptrs)
    assert torch.equal(_logits(hooked, ids_prefill), ref_orig_prefill)
    assert torch.equal(_logits(hooked, ids_decode), ref_orig_decode)

    # Phase 3 in-place weight edit with WeightUndo targeting ALL routed experts + attention projections.
    torch.manual_seed(314)
    direction = torch.randn(16, dtype=torch.float32)
    plain_mods = find_edit_modules(plain, moe_experts="all", targets="out")
    hooked_mods = find_edit_modules(hooked, moe_experts="all", targets="out")
    assert hooked_mods["fused"] and hooked_mods["fused"][0]["axis"] == 0
    orig_down_proj = mod0.down_proj.data.clone()

    undo = WeightUndo()
    apply_edit(
        plain,
        direction,
        attn_alphas={0: 0.5, 1: 0.5},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=plain_mods["attn"],
        mlp_modules=plain_mods["mlp"],
        fused_modules=plain_mods["fused"],
    )
    apply_edit(
        hooked,
        direction,
        attn_alphas={0: 0.5, 1: 0.5},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=hooked_mods["attn"],
        mlp_modules=hooked_mods["mlp"],
        fused_modules=hooked_mods["fused"],
        undo=undo,
    )

    # Confirm the fused expert parameter itself was edited in-place, and dirty sync ran automatically ONCE per
    # edited layer (no duplicate double-sync) while keeping every fixed address invariant!
    assert not torch.equal(mod0.down_proj.data, orig_down_proj)
    assert mod0._ablator_anchor.sync_count == 1
    assert mod0._ablator_anchor.fixed_data_ptrs == ptrs_before["model.layers.0.mlp.experts"]
    assert mod0._ablator_graph_runner.dirty_sync_count == 1
    assert mod0._ablator_graph_runner.fixed_slot_ptrs == graph_ptrs_before
    # Slot 0 shares `_LayerAnchorSlot` directly -> zero duplicate anchor VRAM!
    assert mod0._ablator_graph_runner._shares_anchor_slot is True
    assert (
        mod0._ablator_graph_runner.static_slot_down[0].data_ptr()
        == mod0._ablator_anchor.buffers["down_proj"][0].data_ptr()
    )

    # Edited outputs MUST match edited plain model bit-for-bit (both prefill & 2-split graph decode)
    # and MUST differ from unedited baseline!
    ref_edit_prefill = _logits(plain, ids_prefill)
    ref_edit_decode = _logits(plain, ids_decode)
    assert not torch.equal(ref_edit_prefill, ref_orig_prefill)
    assert not torch.equal(ref_edit_decode, ref_orig_decode)
    assert torch.equal(_logits(hooked, ids_prefill), ref_edit_prefill)
    assert torch.equal(_logits(hooked, ids_decode), ref_edit_decode)

    # Directly verify anchor GPU slot & graph Slot 0 tensors equal edited host weights bit-for-bit.
    anchor_eid = mod0._ablator_anchor.anchor_expert_id
    assert torch.equal(mod0._ablator_anchor.buffers["down_proj"][0], mod0.down_proj.data[anchor_eid])
    assert torch.equal(mod0._ablator_graph_runner.static_slot_down[0], mod0.down_proj.data[anchor_eid])

    # Out-of-place parameter replacement MUST raise RuntimeError on sync_hot_experts() rather than silently
    # breaking WeightUndo.restore() views!
    orig_param = mod0._parameters["down_proj"]
    mod0._parameters["down_proj"] = torch.nn.Parameter(orig_param.data.clone() * 0.5, requires_grad=False)
    with pytest.raises(RuntimeError, match="replaced out-of-place"):
        expert_offload.sync_hot_experts(hooked)
    # Restore authoritative parameter binding before testing WeightUndo.restore().
    mod0._parameters["down_proj"] = orig_param

    # Restore via WeightUndo -> ZERO stale edited weights may remain in ANY tier!
    undo.restore()
    assert mod0._ablator_anchor.fixed_data_ptrs == ptrs_before["model.layers.0.mlp.experts"]
    assert mod0._ablator_graph_runner.fixed_slot_ptrs == graph_ptrs_before
    assert torch.equal(mod0._ablator_anchor.buffers["down_proj"][0], mod0.down_proj.data[anchor_eid])
    assert torch.equal(mod0._ablator_graph_runner.static_slot_down[0], mod0.down_proj.data[anchor_eid])
    assert torch.equal(_logits(hooked, ids_prefill), ref_orig_prefill)
    assert torch.equal(_logits(hooked, ids_decode), ref_orig_decode)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wave_prefill_active_only_bitwise_and_transfer_reduction(dtype, monkeypatch):
    """Acceptance criterion: `wave` prefill transfers ONLY active experts (skipping unrouted experts and
    serving anchor/hot experts from GPU) and matches baseline BF16/FP32 logits bit-for-bit."""
    plain = _tiny_moe(num_experts=12, num_experts_per_tok=2, num_hidden_layers=2, dtype=dtype)
    hooked = _tiny_moe(num_experts=12, num_experts_per_tok=2, num_hidden_layers=2, dtype=dtype)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)

    mod0 = hooked.model.layers[0].mlp.experts
    plain_mod0 = plain.model.layers[0].mlp.experts

    # Pin anchor expert 2 on layer 0 + enable wave prefill with wave_width=2.
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={mod0: 2})
    wrec = expert_offload.enable_wave_prefill(hooked, wave_width=2)
    assert wrec["enabled"] is True and wrec["wave_width"] == 2

    # Direct chunk routing ONLY 4 of 12 experts {1, 2 (anchor), 7, 10} -> 8 unrouted experts MUST be skipped,
    # and anchor expert 2 MUST be read directly from GPU with 0 H2D bytes!
    cpu_ptrs = {p.untyped_storage().data_ptr() for p in mod0.parameters(recurse=False)}
    copied_rows = 0
    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        nonlocal copied_rows
        if src.untyped_storage().data_ptr() in cpu_ptrs:
            copied_rows += int(src.shape[0])
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)

    torch.manual_seed(42)
    h = torch.randn((3, 16), dtype=dtype)
    idx = torch.tensor([[10, 2], [1, 7], [2, 1]], dtype=torch.long)
    wts = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]], dtype=dtype)

    with torch.no_grad():
        out_wave = mod0(h, idx, wts)
        ref_eager = plain_mod0(h, idx, wts)
    assert torch.equal(out_wave, ref_eager)
    # Only 3 cold active experts {1, 7, 10} x 2 params = 6 expert-row copies (NOT 12x2=24, NOT 4x2=8)!
    assert copied_rows == 3 * 2

    stats = expert_offload.get_wave_prefill_stats(hooked)
    assert stats["wave_prefill_forwards"] == 1
    assert stats["wave_prefill_waves_total"] == 2  # 4 active experts / wave_width=2 -> 2 waves
    assert stats["wave_prefill_active_experts"] == 4
    assert stats["wave_prefill_skipped_experts"] == 8
    assert stats["wave_prefill_anchor_hits"] == 1
    assert stats["wave_prefill_cold_transfers"] == 3
    assert stats["wave_prefill_bytes_transferred"] < stats["wave_prefill_full_layer_bytes"]
    assert stats["transfer_reduction_ratio"] == pytest.approx(4.0, rel=1e-4)  # 12 / 3 = 4.0x
    assert stats["wave_prefill_ttft_ms_total"] >= 0.0

    # Also test end-to-end model logits via env var ABULATOR_EXPERT_OFFLOAD_OVERLAP=wave!
    expert_offload.disable_wave_prefill(hooked)
    monkeypatch.setenv(expert_offload.OVERLAP_MODE_ENV, "wave")
    monkeypatch.setenv(expert_offload.WAVE_WIDTH_ENV, "3")
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(31))
    assert torch.equal(_logits(hooked, ids), _logits(plain, ids))
    prov = expert_offload.get_expert_execution_provenance(hooked)
    assert "swiglu_wave_prefill" in prov["paths_used"]


def test_wave_prefill_cuda_stream_and_event_handoff_mocked(monkeypatch):
    """Verify wave prefill uses initial-tile lead-load, next-wave lookahead across ping-pong slots, and
    CUDA ready/done event synchronization without full-layer speculative prefetch."""
    timeline: list[tuple[str, str]] = []

    class FakeEvent:
        def __init__(self, label: str):
            self.label = label

        def record(self, stream=None):
            timeline.append(("record", f"{self.label}@{getattr(stream, 'name', 'default')}"))

    class FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_event(self, event: FakeEvent):
            timeline.append(("wait_event", f"{self.name}<-{event.label}"))

    copy_stream = FakeStream("copy")
    compute_stream = FakeStream("compute")

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        timeline.append(("enter_stream", stream.name))
        try:
            yield
        finally:
            timeline.append(("exit_stream", stream.name))

    monkeypatch.setattr(expert_offload.torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", lambda dev=None: compute_stream)

    plain = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16)
    hooked = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    expert_offload.enable_wave_prefill(hooked, wave_width=2)

    mod0 = hooked.model.layers[0].mlp.experts
    pool = mod0._ablator_staging
    pool.copy_stream = copy_stream
    pool.ready_events = [FakeEvent("ready0"), FakeEvent("ready1")]
    pool.done_events = [FakeEvent("done0"), FakeEvent("done1")]

    # Run _swiglu_wave_prefill directly with use_cuda_stream=True across 3 waves (6 active cold experts).
    torch.manual_seed(55)
    h = torch.randn((3, 16), dtype=torch.bfloat16)
    idx = torch.tensor([[0, 2], [4, 6], [8, 9]], dtype=torch.long)
    wts = torch.tensor([[0.5, 0.5], [0.6, 0.4], [0.3, 0.7]], dtype=torch.bfloat16)
    with torch.no_grad():
        out = expert_offload._swiglu_wave_prefill(
            mod0,
            h,
            idx,
            wts,
            [0, 2, 4, 6, 8, 9],
            2,
            count=10,
            device=torch.device("cpu"),
            pool=pool,
            hot_pool=None,
            hot_slot_map=None,
            anchor_slot=None,
            use_cuda_stream=True,
            compute_stream=compute_stream,
        )
        ref = plain.model.layers[0].mlp.experts(h, idx, wts)

    assert torch.equal(out, ref)
    # Initial-tile lead-load (slot 0) + lookahead wave 1 (slot 1) must be enqueued BEFORE compute waits ready0!
    idx_ready0_rec = timeline.index(("record", "ready0@copy"))
    idx_ready1_rec = timeline.index(("record", "ready1@copy"))
    idx_ready0_wait = timeline.index(("wait_event", "compute<-ready0"))
    idx_done0_rec = timeline.index(("record", "done0@compute"))
    idx_done0_wait = timeline.index(("wait_event", "copy<-done0"))
    assert idx_ready0_rec < idx_ready1_rec < idx_ready0_wait < idx_done0_rec < idx_done0_wait
    # Directly test that _try_enqueue_next_layer_prefetch refuses to prefetch when next layer has wave enabled.
    expert_offload._try_enqueue_next_layer_prefetch(
        mod0, pool, total_assignments=1000, use_cuda_stream=True, compute_stream=compute_stream
    )
    assert pool.prefetched is None

    # Verify get_wave_prefill_stats is always strictly JSON-serializable (no float("inf")).
    encoded = json.dumps(expert_offload.get_wave_prefill_stats(hooked), allow_nan=False)
    assert "transfer_reduction_ratio" in encoded


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_two_split_cuda_graph_bf16_bitwise_segments_telemetry_and_fallback(dtype, monkeypatch):
    """Acceptance criterion: 2-split CUDA Graph (Segment A attn+routing + transfer boundary + Segment B expert)
    records non-movement timing, TTFT telemetry, bitwise BF16/FP32 equivalence, and auto-fallback on mismatch."""
    plain = _tiny_moe(num_experts=8, num_experts_per_tok=2, num_hidden_layers=2, dtype=dtype)
    hooked = _tiny_moe(num_experts=8, num_experts_per_tok=2, num_hidden_layers=2, dtype=dtype)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    expert_offload.populate_anchor_slots(hooked, anchor_expert_ids={
        hooked.model.layers[0].mlp.experts: 3,
        hooked.model.layers[1].mlp.experts: 5,
    })

    # 1) Expert-segment integration with `_routed_forward` fast dispatch on decode (batch_tokens=1).
    rec = expert_offload.enable_two_split_cuda_graph(hooked, batch_tokens=1, top_k=2, benchmark_iters=2)
    assert rec["enabled"] is True
    assert rec["captured_layers"] == 2
    assert rec["all_bitwise_equal"] is True
    assert rec["max_abs_diff"] == 0.0
    assert rec["eager_non_movement_ms"] >= 0.0
    assert rec["graph_non_movement_ms"] >= 0.0
    assert rec["non_movement_speedup"] > 0.0
    assert "wave_prefill_stats" in rec
    assert expert_offload.get_two_split_cuda_graph_record(hooked)["all_bitwise_equal"] is True

    # Decode (T=1) uses `two_split_cuda_graph`, prefill (T=4) transparently uses standard path; both bit-exact!
    ids_decode = torch.tensor([[17]], dtype=torch.long)
    ids_prefill = torch.randint(0, 64, (1, 4), generator=torch.Generator().manual_seed(61))
    assert torch.equal(_logits(hooked, ids_decode), _logits(plain, ids_decode))
    assert torch.equal(_logits(hooked, ids_prefill), _logits(plain, ids_prefill))
    prov = expert_offload.get_expert_execution_provenance(hooked)
    assert "two_split_cuda_graph" in prov["paths_used"]

    # Repeated decodes hitting anchor Slot 0 and dynamic LRU slots accumulate hit counters without evicting anchor!
    runner0 = hooked.model.layers[0].mlp.experts._ablator_graph_runner
    h1 = torch.randn((1, 16), dtype=dtype)
    w1 = torch.tensor([[0.7, 0.3]], dtype=dtype)
    out_step1 = runner0.forward_layer(h1, torch.tensor([[3, 6]], dtype=torch.long), w1)
    out_step2 = runner0.forward_layer(h1, torch.tensor([[6, 3]], dtype=torch.long), w1)
    # Same experts (reversed order) MUST produce bit-exact identical output due to ascending expert-ID sort!
    with torch.no_grad():
        ref_step1 = plain.model.layers[0].mlp.experts(h1, torch.tensor([[3, 6]], dtype=torch.long), w1)
        ref_step2 = plain.model.layers[0].mlp.experts(h1, torch.tensor([[6, 3]], dtype=torch.long), w1)
    assert torch.equal(out_step1, ref_step1)
    assert torch.equal(out_step2, ref_step2)
    assert runner0.transfer_anchor_hits >= 2
    assert runner0.transfer_slot_hits >= 1
    assert runner0._slot_resident_eid[0] == 3  # Fixed Anchor Slot 0 never evicted!

    # 2) Full 2-segment runner (Segment A attn_routing_fn + Transfer Boundary + Segment B expert) with mocked CUDAGraph.
    replays: list[str] = []

    class FakeCUDAGraph:
        def __init__(self):
            self._fn = None
            self.name = f"graph_{len(replays)}"

        def replay(self):
            replays.append(self.name)

    class FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            pass

    @contextlib.contextmanager
    def fake_graph_ctx(g, stream=None):
        yield

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        yield

    mod0 = hooked.model.layers[0].mlp.experts
    router_proj = torch.randn((16, 8), dtype=dtype) * 0.2

    def fake_attn_routing(h_in: torch.Tensor):
        h_out = h_in * 0.5
        scores = torch.matmul(h_out, router_proj)
        top_w, top_i = torch.topk(scores, k=2, dim=-1)
        top_w = torch.softmax(top_w.float(), dim=-1).to(dtype)
        return h_out, top_i, top_w

    runner_2seg = expert_offload.TwoSplitLayerGraphRunner(
        mod0,
        batch_tokens=1,
        top_k=2,
        num_gpu_slots=3,
        anchor_expert_id=3,
        dtype=dtype,
        attn_routing_fn=fake_attn_routing,
    )
    vrec = runner_2seg.verify_and_benchmark(h1, benchmark_iters=2, require_bitwise_exact=True)
    assert vrec["segments"] == 2
    assert vrec["bitwise_equal"] is True
    assert vrec["max_abs_diff"] == 0.0
    assert vrec["active"] is True

    # Test mocked CUDAGraph capture & replay invocation path when device.type == "cuda".
    monkeypatch.setattr(expert_offload.torch.cuda, "CUDAGraph", FakeCUDAGraph, raising=False)
    monkeypatch.setattr(expert_offload.torch.cuda, "graph", fake_graph_ctx, raising=False)
    monkeypatch.setattr(expert_offload.torch.cuda, "Stream", FakeStream, raising=False)
    monkeypatch.setattr(expert_offload.torch.cuda, "stream", fake_stream_ctx, raising=False)
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", lambda dev=None: FakeStream(), raising=False)

    runner_mock_cuda = expert_offload.TwoSplitLayerGraphRunner(
        mod0,
        batch_tokens=1,
        top_k=2,
        num_gpu_slots=3,
        anchor_expert_id=3,
        dtype=dtype,
        attn_routing_fn=fake_attn_routing,
    )
    # Emulate cuda device type just for capture/replay graph plumbing check (tensors stay on CPU).
    runner_mock_cuda.device = types.SimpleNamespace(type="cuda")
    monkeypatch.setattr(h1, "to", lambda *a, **kw: h1)
    cap_rec = runner_mock_cuda.capture(h1)
    assert cap_rec["uses_cuda_graph"] is True and cap_rec["segments"] == 2
    assert runner_mock_cuda.attn_routing_graph is not None and runner_mock_cuda.expert_graph is not None
    replays.clear()
    runner_mock_cuda.forward_layer(h1)
    assert len(replays) == 2  # Both Segment A and Segment B graphs replayed!

    # 3) Auto-fallback when require_bitwise_exact=True detects a logit mismatch.
    runner_bad = expert_offload.TwoSplitLayerGraphRunner(
        mod0, batch_tokens=1, top_k=2, anchor_expert_id=3, dtype=dtype
    )
    orig_impl = runner_bad._run_expert_segment_impl

    def corrupted_impl():
        orig_impl()
        runner_bad.static_output.add_(1.0)

    runner_bad._run_expert_segment_impl = corrupted_impl
    bad_rec = runner_bad.verify_and_benchmark(
        h1, torch.tensor([[1, 3]], dtype=torch.long), w1, require_bitwise_exact=True
    )
    assert bad_rec["bitwise_equal"] is False
    assert bad_rec["active"] is False
    assert bad_rec["fallback_reason"].startswith("bf16_logit_mismatch")


def test_review_regressions_power_of_two_fp32_weights_audit_oom_nan_and_policies(monkeypatch):
    """Covers critical & major review regressions:
    1) Exact-size pinned allocation avoids 2x power-of-two CachingHostAllocator blowup.
    2) FP32 router weights with BF16 experts preserve precision & fallback when mismatched.
    3) batch_tokens > 1 is rejected cleanly in TwoSplitLayerGraphRunner / enable_two_split_cuda_graph.
    4) verify_and_benchmark never loads the full expert layer to execution device & handles per-layer OOM.
    5) --deterministic-audit disables 2-split CUDA Graph dispatch (issue #1266).
    6) Out-of-range sentinel IDs with inf output remain NaN-free via torch.where.
    7) eviction_policy ('anchor_lru' vs 'lru') has real eviction behavior & release_runtime_buffers preserves record.
    """
    # 1) Exact power-of-two pinned allocation requests exact shape (NOT nbytes + 4096).
    t_pow2 = torch.randn((16, 64, 64), dtype=torch.bfloat16)  # 131,072 bytes = 2^17
    requested_pinned_nbytes: list[int] = []
    real_empty = expert_offload.torch.empty

    def spy_pinned_empty(*args, **kwargs):
        out = real_empty(*args, **{k: v for k, v in kwargs.items() if k != "pin_memory"})
        if kwargs.get("pin_memory"):
            requested_pinned_nbytes.append(int(out.numel() * out.element_size()))
            # Guarantee 4 KiB-aligned base address for the mock direct allocation.
            raw = real_empty(out.numel() * out.element_size() + 4096, dtype=torch.uint8, device="cpu")
            pad = (4096 - (int(raw.data_ptr()) % 4096)) % 4096
            out = raw[pad : pad + out.numel() * out.element_size()].view(out.dtype).view(out.shape)
        return out

    monkeypatch.setattr(expert_offload.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(expert_offload.torch, "empty", spy_pinned_empty)
    aligned_p2, meta_p2 = expert_offload.allocate_aligned_pinned_rows(t_pow2, pin=True, align_bytes=4096)
    assert meta_p2["base_aligned"] is True
    assert requested_pinned_nbytes == [t_pow2.numel() * t_pow2.element_size()]
    assert torch.equal(aligned_p2, t_pow2)
    monkeypatch.setattr(expert_offload.torch, "empty", real_empty)
    monkeypatch.setattr(expert_offload.torch.cuda, "is_available", lambda: False)

    # 2) FP32 router weights with BF16 experts: exact bitwise match when weights_dtype=float32,
    #    and clean fallback to non-graph path when captured with BF16 weights_dtype!
    plain = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16)
    hooked = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    mod0 = hooked.model.layers[0].mlp.experts
    plain_mod0 = plain.model.layers[0].mlp.experts

    # 3) batch_tokens > 1 is explicitly rejected.
    with pytest.raises(ValueError, match="batch_tokens=1"):
        expert_offload.enable_two_split_cuda_graph(hooked, batch_tokens=2)
    with pytest.raises(ValueError, match="batch_tokens=1"):
        expert_offload.TwoSplitLayerGraphRunner(mod0, batch_tokens=2, top_k=2)

    # 4) Verify NO full-layer (num_experts=10) tensor is allocated during enable_two_split_cuda_graph!
    max_first_dim_allocated = 0

    def spy_no_full_layer(*args, **kwargs):
        nonlocal max_first_dim_allocated
        if args and isinstance(args[0], tuple) and len(args[0]) == 3:
            max_first_dim_allocated = max(max_first_dim_allocated, int(args[0][0]))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", spy_no_full_layer)
    rec_fp32w = expert_offload.enable_two_split_cuda_graph(
        hooked, batch_tokens=1, top_k=2, weights_dtype=torch.float32, benchmark_iters=1
    )
    monkeypatch.setattr(expert_offload.torch, "empty", real_empty)
    assert rec_fp32w["enabled"] is True and rec_fp32w["all_bitwise_equal"] is True
    assert max_first_dim_allocated < 10  # Never allocated full 10-expert buffer!

    # Direct FP32 routing weights match plain eager bit-for-bit via graph dispatch!
    h1 = torch.randn((1, 16), dtype=torch.bfloat16)
    idx1 = torch.tensor([[7, 2]], dtype=torch.long)
    w_fp32 = torch.tensor([[0.61234567, 0.38765433]], dtype=torch.float32)
    with torch.no_grad():
        out_g_fp32 = mod0(h1, idx1, w_fp32)
        ref_e_fp32 = plain_mod0(h1, idx1, w_fp32)
    assert torch.equal(out_g_fp32, ref_e_fp32)
    assert "two_split_cuda_graph" in mod0._ablator_execution_paths

    # When captured with BF16 weights_dtype, passing FP32 weights falls back cleanly (bit-exact, NOT graph)!
    expert_offload.enable_two_split_cuda_graph(
        hooked, batch_tokens=1, top_k=2, weights_dtype=torch.bfloat16, benchmark_iters=1
    )
    mod0._ablator_execution_paths.clear()
    with torch.no_grad():
        out_fb = mod0(h1, idx1, w_fp32)
    assert torch.equal(out_fb, ref_e_fp32)
    assert "two_split_cuda_graph" not in mod0._ablator_execution_paths

    # 5) --deterministic-audit disables 2-split CUDA Graph dispatch completely!
    mod0._ablator_execution_paths.clear()
    w_bf16 = w_fp32.to(torch.bfloat16)
    with deterministic_audit_mode(True):
        with torch.no_grad():
            out_audit = mod0(h1, idx1, w_bf16)
            ref_audit = plain_mod0(h1, idx1, w_bf16)
    assert torch.equal(out_audit, ref_audit)
    assert "two_split_cuda_graph" not in mod0._ablator_execution_paths

    # 6) Out-of-range sentinel ID with inf weight on unrouted Anchor Slot 0 produces ZERO NaN (torch.where guard)!
    runner0 = mod0._ablator_graph_runner
    valid_eid = (runner0.anchor_expert_id + 1) % 10
    saved_slot0 = runner0.static_slot_down[0].clone()
    with torch.no_grad():
        runner0.static_slot_down[0].fill_(float("inf"))
        out_oor = runner0.forward_layer(
            h1,
            torch.tensor([[valid_eid, 10]], dtype=torch.long),  # 10 is out-of-range sentinel mapped to Slot 0!
            torch.tensor([[0.7, 0.3]], dtype=torch.bfloat16),
        )
        runner0.static_slot_down[0].copy_(saved_slot0)
    assert torch.isfinite(out_oor).all()
    with torch.no_grad():
        ref_oor = plain_mod0(
            h1,
            torch.tensor([[valid_eid, 10]], dtype=torch.long),
            torch.tensor([[0.7, 0.3]], dtype=torch.bfloat16),
        )
    assert torch.equal(out_oor, ref_oor)

    # 7) Per-layer OOM resilience during enable_two_split_cuda_graph: layer 0 skipped cleanly, layer 1 captured!
    orig_runner_cls = expert_offload.TwoSplitLayerGraphRunner
    calls = {"n": 0}

    def oom_first_layer(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return orig_runner_cls(*args, **kwargs)

    monkeypatch.setattr(expert_offload, "TwoSplitLayerGraphRunner", oom_first_layer)
    rec_oom = expert_offload.enable_two_split_cuda_graph(hooked, batch_tokens=1, top_k=2, benchmark_iters=1)
    monkeypatch.setattr(expert_offload, "TwoSplitLayerGraphRunner", orig_runner_cls)
    assert rec_oom["captured_layers"] == 1
    assert "model.layers.0.mlp.experts" in rec_oom["skipped_layers"]
    assert "OutOfMemoryError" in rec_oom["skipped_layers"]["model.layers.0.mlp.experts"]
    assert hooked._ablator_two_split_graph_record is rec_oom

    # 8) eviction_policy="lru" allows Slot 0 eviction (unlike "anchor_lru"), and release_runtime_buffers
    #    reports graph_bytes separately while keeping hot_bytes clean and preserving the graph record!
    runner_lru = expert_offload.TwoSplitLayerGraphRunner(
        mod0, batch_tokens=1, top_k=2, num_gpu_slots=2, anchor_expert_id=0, eviction_policy="lru"
    )
    runner_lru.capture(h1, torch.tensor([[0, 1]], dtype=torch.long), w_bf16)
    runner_lru.forward_layer(h1, torch.tensor([[2, 3]], dtype=torch.long), w_bf16)
    assert 0 not in runner_lru._slot_resident_eid  # LRU evicted Slot 0!
    assert isinstance(runner_lru._module_ref, weakref.ReferenceType)
    assert runner_lru.release() > 0

    rel = expert_offload.release_runtime_buffers(hooked)
    assert rel["graph_bytes"] > 0
    assert rel["hot_bytes"] == 0
    assert expert_offload.get_two_split_cuda_graph_record(hooked) is not None

    # 9) Clearing and repopulating anchor slots while a shared-slot graph runner is active must NOT leave stale
    #    Slot 0 weights in the runner (Codex P1 / Claude round-2 #2 regression).
    hooked2 = _tiny_moe(num_experts=6, num_experts_per_tok=2, num_hidden_layers=1, dtype=torch.bfloat16)
    plain2 = _tiny_moe(num_experts=6, num_experts_per_tok=2, num_hidden_layers=1, dtype=torch.bfloat16)
    cpu_offload(hooked2, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked2, pin=False)
    m0 = hooked2.model.layers[0].mlp.experts
    pm0 = plain2.model.layers[0].mlp.experts
    expert_offload.populate_anchor_slots(hooked2, anchor_expert_ids={m0: 1})
    rec_shared = expert_offload.enable_two_split_cuda_graph(hooked2, batch_tokens=1, top_k=2, benchmark_iters=1)
    assert rec_shared["enabled"] is True
    assert m0._ablator_graph_runner._shares_anchor_slot is True

    # Clear anchor slots -> runner must drop sharing flag and own Slot 0 independently.
    expert_offload.clear_anchor_slots(hooked2)
    assert m0._ablator_graph_runner._shares_anchor_slot is False

    # Repopulate anchor slots with a DIFFERENT expert ID (4 != 1) -> runner Slot 0 MUST be updated with expert 4!
    expert_offload.populate_anchor_slots(hooked2, anchor_expert_ids={m0: 4})
    assert m0._ablator_graph_runner.anchor_expert_id == 4
    assert torch.equal(m0._ablator_graph_runner.static_slot_down[0], m0.down_proj.data[4])
    idx_e4 = torch.tensor([[4, 2]], dtype=torch.long)
    w_e4 = torch.tensor([[0.65, 0.35]], dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(m0(h1, idx_e4, w_e4), pm0(h1, idx_e4, w_e4))

    # Subsequent in-place edit + sync_hot_experts must ALSO refresh runner Slot 0 (no stale copy!).
    with torch.no_grad():
        m0.down_proj.data[4].mul_(0.25)
        pm0.down_proj.data[4].mul_(0.25)
    expert_offload.sync_hot_experts(hooked2)
    assert torch.equal(m0._ablator_graph_runner.static_slot_down[0], m0.down_proj.data[4])
    with torch.no_grad():
        assert torch.equal(m0(h1, idx_e4, w_e4), pm0(h1, idx_e4, w_e4))


def test_espa_lumi_table6_offload_policy_guards(monkeypatch):
    """Enforce arXiv:2612.29160 Table 6 empirical guards: forbid LFU (+78% slower) and oversubscribed
    speculative prefetch (~20% slower); warn on CPU expert fallback."""
    # Valid default policy.
    ok = expert_offload.validate_offload_policy(oversubscribed=True, eviction_policy="anchor_lru")
    assert ok["eviction_policy"] == "anchor_lru"
    assert ok["speculative_prefetch"] is False
    assert ok["warnings"] == []

    # LFU is strictly forbidden.
    with pytest.raises(ValueError, match="arXiv:2612.29160|Table 6"):
        expert_offload.validate_offload_policy(oversubscribed=True, eviction_policy="lfu")
    with pytest.raises(ValueError, match="lfu"):
        expert_offload.validate_offload_policy(oversubscribed=False, eviction_policy="LFU")

    # Oversubscribed speculative prefetch is strictly forbidden; non-oversubscribed is allowed.
    with pytest.raises(ValueError, match="speculative_prefetch"):
        expert_offload.validate_offload_policy(oversubscribed=True, speculative_prefetch=True)
    ok_non_over = expert_offload.validate_offload_policy(oversubscribed=False, speculative_prefetch=True)
    assert ok_non_over["speculative_prefetch"] is True

    # CPU expert fallback emits an explicit Table 6 warning.
    warn_rec = expert_offload.validate_offload_policy(oversubscribed=True, cpu_expert_fallback=True)
    assert len(warn_rec["warnings"]) == 1 and "Table 6" in warn_rec["warnings"][0]

    # Env-var enforcement during pin_offloaded_experts, populate_anchor_slots, enable_wave_prefill, and forward.
    hooked = _tiny_moe(dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    monkeypatch.setenv(expert_offload.EVICTION_POLICY_ENV, "lfu")
    with pytest.raises(ValueError, match="lfu"):
        expert_offload.pin_offloaded_experts(hooked, pin=False)
    monkeypatch.delenv(expert_offload.EVICTION_POLICY_ENV, raising=False)

    expert_offload.pin_offloaded_experts(hooked, pin=False)
    with pytest.raises(ValueError, match="lfu"):
        expert_offload.populate_anchor_slots(hooked, eviction_policy="lfu")
    with pytest.raises(ValueError, match="speculative_prefetch"):
        expert_offload.enable_wave_prefill(hooked, speculative_prefetch=True)

    # Setting forbidden env var AFTER pinning is still rejected on forward!
    monkeypatch.setenv(expert_offload.SPECULATIVE_PREFETCH_ENV, "1")
    with pytest.raises(ValueError, match="speculative_prefetch"):
        _logits(hooked, torch.tensor([[1, 2]], dtype=torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU for real BF16 + CUDA Graph test")
def test_real_cuda_bf16_anchor_wave_two_split_graph_and_dirty_sync():
    """Real CUDA GPU test (native torch.bfloat16): verifies 4 KiB-aligned page-locked pinned host rows,
    fixed-address GPU anchor slots, CUDA-stream/event wave prefill, real torch.cuda.CUDAGraph 2-split capture
    & replay, BF16 bitwise logit equivalence, and Phase 3 edit -> WeightUndo.restore() dirty sync."""
    dev = torch.device("cuda:0")
    ids_prefill = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(71)).to(dev)
    ids_decode = torch.randint(0, 64, (1, 1), generator=torch.Generator().manual_seed(73)).to(dev)

    # Reference model resident on GPU in native BF16.
    plain = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16).to(dev)
    ref_prefill = _logits(plain, ids_prefill)
    ref_decode = _logits(plain, ids_decode)

    # Offloaded model executing on cuda:0 with pinned 4 KiB-aligned CPU expert rows.
    hooked = _tiny_moe(num_experts=10, num_experts_per_tok=2, num_hidden_layers=2, dtype=torch.bfloat16)
    cpu_offload(hooked, execution_device=dev)
    pin_rec = expert_offload.pin_offloaded_experts(hooked, pin=True)
    assert pin_rec["all_bases_4k_aligned"] is True
    mod0 = hooked.model.layers[0].mlp.experts
    assert mod0.down_proj.is_pinned()
    assert mod0.down_proj.data_ptr() % 4096 == 0
    # Verify exact-size pinned allocation on real CUDA CachingHostAllocator for a >=2 MiB power-of-two tensor
    # (no 2x power-of-two blowup: e.g. Qwen3.6-35B-A3B 512 MiB / 1 GiB expert layers allocate exact size!).
    t_real_p2 = torch.randn((64, 256, 128), dtype=torch.bfloat16)  # 4 MiB = 2^22 bytes
    aligned_real_p2, meta_real_p2 = expert_offload.allocate_aligned_pinned_rows(t_real_p2, pin=True, align_bytes=4096)
    assert meta_real_p2["pinned"] is True
    assert meta_real_p2["base_aligned"] is True
    assert meta_real_p2["every_row_aligned"] is True
    assert meta_real_p2["backing_nbytes"] == t_real_p2.numel() * t_real_p2.element_size()
    assert torch.equal(aligned_real_p2, t_real_p2)

    # 1) Populate fixed-address GPU anchor slots and verify BF16 bitwise match.
    _logits(hooked, ids_prefill)
    anchor_rec = expert_offload.populate_anchor_slots(hooked)
    assert anchor_rec["modules"] == 2
    assert mod0._ablator_anchor.buffers["down_proj"].is_cuda
    ptrs_initial = dict(mod0._ablator_anchor.fixed_data_ptrs)
    assert torch.equal(_logits(hooked, ids_prefill), ref_prefill)

    # 2) Wave prefill on real CUDA streams/events -> BF16 bitwise match & transfer reduction > 1.0!
    expert_offload.enable_wave_prefill(hooked, wave_width=2)
    out_wave = _logits(hooked, ids_prefill)
    assert torch.equal(out_wave, ref_prefill)
    wstats = expert_offload.get_wave_prefill_stats(hooked)
    assert wstats["wave_prefill_forwards"] >= 2
    assert wstats["wave_prefill_bytes_transferred"] < wstats["wave_prefill_full_layer_bytes"]
    assert wstats["transfer_reduction_ratio"] > 1.0

    # 3) Real torch.cuda.CUDAGraph 2-split capture + replay (both expert-only integration AND 2-segment runner).
    graph_rec = expert_offload.enable_two_split_cuda_graph(hooked, batch_tokens=1, top_k=2, benchmark_iters=5)
    assert graph_rec["enabled"] is True
    assert graph_rec["captured_layers"] == 2
    assert graph_rec["all_bitwise_equal"] is True
    assert graph_rec["max_abs_diff"] == 0.0
    assert graph_rec["per_layer"]["model.layers.0.mlp.experts"]["uses_cuda_graph"] is True
    assert torch.equal(_logits(hooked, ids_decode), ref_decode)

    # Full 2-segment CUDA Graph (Segment A attn+routing + transfer boundary + Segment B expert) on cuda:0.
    router_w = torch.randn((16, 10), device=dev, dtype=torch.bfloat16) * 0.2

    def cuda_attn_routing(h_in: torch.Tensor):
        h_out = h_in * 0.5
        scores = torch.matmul(h_out, router_w)
        top_w, top_i = torch.topk(scores, k=2, dim=-1)
        top_w = torch.softmax(top_w.float(), dim=-1).to(torch.bfloat16)
        return h_out, top_i, top_w

    runner_2seg = expert_offload.TwoSplitLayerGraphRunner(
        mod0,
        batch_tokens=1,
        top_k=2,
        num_gpu_slots=4,
        dtype=torch.bfloat16,
        attn_routing_fn=cuda_attn_routing,
    )
    h_sample = torch.randn((1, 16), device=dev, dtype=torch.bfloat16)
    vrec2 = runner_2seg.verify_and_benchmark(h_sample, benchmark_iters=5, require_bitwise_exact=True)
    assert vrec2["uses_cuda_graph"] is True
    assert vrec2["segments"] == 2
    assert vrec2["bitwise_equal"] is True
    assert vrec2["max_abs_diff"] == 0.0

    # Real CUDA BF16 expert weights + FP32 routing weights MUST match eager bit-for-bit (2-D slice type promotion!).
    runner_fp32w = expert_offload.TwoSplitLayerGraphRunner(
        mod0,
        batch_tokens=1,
        top_k=2,
        dtype=torch.bfloat16,
        weights_dtype=torch.float32,
    )
    ids_fp32w = torch.tensor([[7, 2]], dtype=torch.long, device=dev)
    wts_fp32w = torch.tensor([[0.61234567, 0.38765433]], dtype=torch.float32, device=dev)
    vrec_fp32w = runner_fp32w.verify_and_benchmark(
        h_sample, ids_fp32w, wts_fp32w, benchmark_iters=3, require_bitwise_exact=True
    )
    assert vrec_fp32w["uses_cuda_graph"] is True
    assert vrec_fp32w["bitwise_equal"] is True
    assert vrec_fp32w["max_abs_diff"] == 0.0
    runner_fp32w.release()

    # 4) Phase 3 apply_edit -> WeightUndo.restore() dirty sync on real CUDA BF16!
    torch.manual_seed(99)
    direction = torch.randn(16, dtype=torch.float32)
    plain_mods = find_edit_modules(plain, moe_experts="all", targets="out")
    hooked_mods = find_edit_modules(hooked, moe_experts="all", targets="out")
    assert hooked_mods["fused"] and hooked_mods["fused"][0]["axis"] == 0
    orig_cuda_down = mod0.down_proj.data.clone()

    undo = WeightUndo()
    apply_edit(
        plain,
        direction,
        attn_alphas={0: 0.5, 1: 0.5},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=plain_mods["attn"],
        mlp_modules=plain_mods["mlp"],
        fused_modules=plain_mods["fused"],
    )
    apply_edit(
        hooked,
        direction,
        attn_alphas={0: 0.5, 1: 0.5},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=hooked_mods["attn"],
        mlp_modules=hooked_mods["mlp"],
        fused_modules=hooked_mods["fused"],
        undo=undo,
    )
    assert not torch.equal(mod0.down_proj.data, orig_cuda_down)
    assert mod0._ablator_anchor.sync_count == 1
    assert mod0._ablator_graph_runner.dirty_sync_count == 1
    ref_edit_prefill = _logits(plain, ids_prefill)
    ref_edit_decode = _logits(plain, ids_decode)
    assert not torch.equal(ref_edit_decode, ref_decode)
    assert mod0._ablator_anchor.fixed_data_ptrs == ptrs_initial
    assert torch.equal(_logits(hooked, ids_prefill), ref_edit_prefill)
    assert torch.equal(_logits(hooked, ids_decode), ref_edit_decode)

    undo.restore()
    assert mod0._ablator_anchor.fixed_data_ptrs == ptrs_initial
    assert torch.equal(_logits(hooked, ids_prefill), ref_prefill)
    assert torch.equal(_logits(hooked, ids_decode), ref_decode)

    # Clean release of all GPU buffers.
    expert_offload.unpin_offloaded_experts(hooked)
    torch.cuda.synchronize(dev)
