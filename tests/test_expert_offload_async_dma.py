"""Pre-allocated ping-pong staging buffers and async CUDA DMA overlap tests (issue #1111)."""

from __future__ import annotations

import contextlib
import types

import pytest
import torch
from accelerate import cpu_offload
from transformers import AutoModelForCausalLM

from ablator import expert_offload

try:
    from transformers import Qwen3MoeConfig
except ImportError:
    Qwen3MoeConfig = None
if Qwen3MoeConfig is None:
    pytest.skip("this transformers has no Qwen3-MoE to offload", allow_module_level=True)


def _tiny_moe(experts_implementation: str | None = None):
    torch.manual_seed(0)
    config = Qwen3MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                            num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[])
    if experts_implementation is not None:
        config._experts_implementation = experts_implementation
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    return model.eval()


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def _slot_index_for_ptr(pool, ptr: int) -> int | None:
    for idx, slot in enumerate(pool.slots):
        base = slot.data_ptr()
        if base <= ptr < base + slot.numel() * slot.element_size():
            return idx
    return None


def test_ping_pong_staging_buffers_are_reused_without_per_step_empty(monkeypatch):
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    record = expert_offload.pin_offloaded_experts(hooked)
    assert record["staging_slots"] == 2 and record["staging_bytes"] > 0

    pool = hooked._ablator_staging_pools[torch.device("cpu")]
    assert len(pool.slots) == 2

    seen_slots: list[int] = []
    for layer in hooked.model.layers:
        experts = layer.mlp.experts
        orig_forward = experts._ablator_forward

        def _wrap(orig=orig_forward, mod=experts):
            def spy(*args, **kwargs):
                ptrs = [p.data_ptr() for p in mod.parameters(recurse=False)]
                slot_ids = {_slot_index_for_ptr(pool, ptr) for ptr in ptrs}
                assert len(slot_ids) == 1
                sid = next(iter(slot_ids))
                assert sid in (0, 1)
                seen_slots.append(sid)
                return orig(*args, **kwargs)
            return spy

        experts._ablator_forward = _wrap()

    empty_tuple_shapes: list[tuple[int, ...]] = []
    real_empty = expert_offload.torch.empty

    def spy_empty(*args, **kwargs):
        if args and isinstance(args[0], tuple):
            empty_tuple_shapes.append(tuple(args[0]))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", spy_empty)

    ids = torch.randint(0, 64, (1, 3), generator=torch.Generator().manual_seed(3))
    _logits(hooked, ids)
    _logits(hooked, ids)

    # 2 layers x 2 forwards = 4 routed forwards alternating ping-pong slots 0 -> 1 -> 0 -> 1.
    assert seen_slots == [0, 1, 0, 1]
    assert empty_tuple_shapes == []


def test_staging_fallback_when_slice_exceeds_cap_matches_bits(monkeypatch):
    ids = torch.randint(0, 64, (3, 7), generator=torch.Generator().manual_seed(5))
    reference = _logits(_tiny_moe(), ids)

    # Cap staging to 512 bytes total (256 bytes per slot) -> smaller than expert tensors -> forces fallback.
    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    record = expert_offload.pin_offloaded_experts(hooked, max_staging_bytes=512)
    assert record["staging_bytes"] == 512

    fallback_allocs: list[tuple[int, ...]] = []
    real_empty = expert_offload.torch.empty

    def spy_empty(*args, **kwargs):
        if args and isinstance(args[0], tuple):
            fallback_allocs.append(tuple(args[0]))
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", spy_empty)
    out = _logits(hooked, ids)
    assert torch.equal(out, reference)
    assert len(fallback_allocs) > 0


def test_preallocation_oom_falls_back_cleanly_to_dynamic_empty(monkeypatch):
    ids = torch.randint(0, 64, (2, 5), generator=torch.Generator().manual_seed(11))
    reference = _logits(_tiny_moe(), ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))

    real_empty = expert_offload.torch.empty

    def oom_on_uint8(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "empty", oom_on_uint8)
    record = expert_offload.pin_offloaded_experts(hooked)
    assert record["staging_bytes"] == 0 and record["staging_slots"] == 0

    monkeypatch.setattr(expert_offload.torch, "empty", real_empty)
    assert torch.equal(_logits(hooked, ids), reference)


def test_unpin_offloaded_experts_releases_staging_buffers_and_is_idempotent():
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(13))
    reference = _logits(_tiny_moe(), ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    orig_hooks = [layer.mlp.experts._hf_hook for layer in hooked.model.layers]
    record = expert_offload.pin_offloaded_experts(hooked)
    pool = hooked._ablator_staging_pools[torch.device("cpu")]
    assert pool.total_bytes == record["staging_bytes"] and record["staging_bytes"] > 0

    cleanup = expert_offload.unpin_offloaded_experts(hooked)
    assert cleanup == {"modules": 2, "released_bytes": record["staging_bytes"]}
    assert pool.slots == [] and pool.slot_bytes == 0 and pool.total_bytes == 0
    assert pool.copy_stream is None and pool.ready_events == [] and pool.done_events == []
    assert not hasattr(hooked, "_ablator_staging_pools")
    for layer, orig_hook in zip(hooked.model.layers, orig_hooks):
        experts = layer.mlp.experts
        assert not hasattr(experts, "_ablator_pinned")
        assert not hasattr(experts, "_ablator_forward")
        assert not hasattr(experts, "_ablator_staging")
        assert not hasattr(experts, "_ablator_orig_hook")
        assert getattr(experts, "_hf_hook", None) is orig_hook

    # After unpinning, the restored offload hook runs and produces identical logits.
    assert torch.equal(_logits(hooked, ids), reference)

    # Second call is a clean no-op.
    assert expert_offload.unpin_offloaded_experts(hooked) == {"modules": 0, "released_bytes": 0}


def test_exact_bit_equivalence_staged_vs_non_staged_compact_and_bulk():
    # Small batch triggers compact routing; larger batch triggers bulk routing.
    for seed, shape in [(1, (1, 2)), (2, (4, 8))]:
        ids = torch.randint(0, 64, shape, generator=torch.Generator().manual_seed(seed))
        staged = _tiny_moe()
        cpu_offload(staged, execution_device=torch.device("cpu"))
        expert_offload.pin_offloaded_experts(staged)

        unstaged = _tiny_moe()
        cpu_offload(unstaged, execution_device=torch.device("cpu"))
        expert_offload.pin_offloaded_experts(unstaged, max_staging_bytes=0)

        assert torch.equal(_logits(staged, ids), _logits(unstaged, ids))


def test_grad_enabled_forward_preserves_exact_input_gradients_across_multiple_steps():
    """With autograd active on grad-requiring inputs, ping-pong slots must not overwrite saved weights."""
    staged = _tiny_moe()
    cpu_offload(staged, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(staged)

    unstaged = _tiny_moe()
    cpu_offload(unstaged, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(unstaged, max_staging_bytes=0)

    torch.manual_seed(42)
    x0 = torch.randn(2, 16)
    x_staged = x0.clone().detach().requires_grad_(True)
    x_unstaged = x0.clone().detach().requires_grad_(True)
    idx_a = torch.tensor([[0, 3], [1, 4]], dtype=torch.long)
    idx_b = torch.tensor([[2, 5], [0, 2]], dtype=torch.long)
    w = torch.tensor([[0.6, 0.4], [0.3, 0.7]])

    # 4 chained expert forwards (> 2 ping-pong slots) before backward.
    y_staged = staged.model.layers[0].mlp.experts(x_staged, idx_a, w)
    y_staged = staged.model.layers[1].mlp.experts(y_staged, idx_b, w)
    y_staged = staged.model.layers[0].mlp.experts(y_staged, idx_b, w)
    y_staged = staged.model.layers[1].mlp.experts(y_staged, idx_a, w)
    y_staged.sum().backward()

    y_unstaged = unstaged.model.layers[0].mlp.experts(x_unstaged, idx_a, w)
    y_unstaged = unstaged.model.layers[1].mlp.experts(y_unstaged, idx_b, w)
    y_unstaged = unstaged.model.layers[0].mlp.experts(y_unstaged, idx_b, w)
    y_unstaged = unstaged.model.layers[1].mlp.experts(y_unstaged, idx_a, w)
    y_unstaged.sum().backward()

    assert torch.equal(y_staged.detach(), y_unstaged.detach())
    assert x_staged.grad is not None and x_unstaged.grad is not None
    assert torch.equal(x_staged.grad, x_unstaged.grad)


def test_cpu_path_makes_zero_cuda_calls(monkeypatch):
    def forbid_cuda(*args, **kwargs):
        raise AssertionError("CUDA API must not be called on CPU execution path")

    monkeypatch.setattr(expert_offload.torch.cuda, "Stream", forbid_cuda)
    monkeypatch.setattr(expert_offload.torch.cuda, "Event", forbid_cuda)
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", forbid_cuda)
    monkeypatch.setattr(expert_offload.torch.cuda, "stream", forbid_cuda)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, pin=False)
    ids = torch.randint(0, 64, (1, 3), generator=torch.Generator().manual_seed(9))
    out = _logits(hooked, ids)
    assert out.shape == (1, 3, 64)
    expert_offload.unpin_offloaded_experts(hooked)


def test_mocked_cuda_stream_and_event_synchronization_order(monkeypatch):
    """Verify strict copy_stream/compute_stream Event ordering on CPU CI without touching real GPU."""
    timeline: list[tuple] = []
    current_stream_stack: list[str] = ["compute"]

    class FakeEvent:
        _counter = 0

        def __init__(self):
            self.idx = FakeEvent._counter
            FakeEvent._counter += 1
            self.label = f"ev{self.idx}"

        def record(self, stream):
            timeline.append(("record", self.label, stream.name))

    class FakeStream:
        def __init__(self, device=None, *, name="copy"):
            self.device = device
            self.name = name

        def wait_event(self, event):
            timeline.append(("wait_event", self.name, event.label))

        def wait_stream(self, other):
            timeline.append(("wait_stream", self.name, other.name))

    compute_stream = FakeStream(name="compute")

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        timeline.append(("enter_stream", stream.name))
        current_stream_stack.append(stream.name)
        try:
            yield
        finally:
            current_stream_stack.pop()
            timeline.append(("exit_stream", stream.name))

    real_empty = torch.empty

    def cpu_backed_empty(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    real_arange = torch.arange

    def cpu_backed_arange(*args, **kwargs):
        kwargs = dict(kwargs)
        if "device" in kwargs:
            kwargs["device"] = torch.device("cpu")
        return real_arange(*args, **kwargs)

    orig_to = torch.Tensor.to

    def cpu_backed_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            args = (torch.device("cpu"), *args[1:])
        if "device" in kwargs and isinstance(kwargs["device"], torch.device) and kwargs["device"].type == "cuda":
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return orig_to(self, *args, **kwargs)

    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        timeline.append(("copy", current_stream_stack[-1], bool(non_blocking)))
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(expert_offload.torch.cuda, "Stream", lambda device=None: FakeStream(device=device, name="copy"))
    monkeypatch.setattr(expert_offload.torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", lambda device=None: compute_stream)
    monkeypatch.setattr(expert_offload.torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(expert_offload.torch, "empty", cpu_backed_empty)
    monkeypatch.setattr(expert_offload.torch, "arange", cpu_backed_arange)
    monkeypatch.setattr(torch.Tensor, "to", cpu_backed_to)
    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)

    class DummyExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.weight = torch.nn.Parameter(torch.arange(4 * 8, dtype=torch.float32).view(4, 2, 4),
                                             requires_grad=False)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            timeline.append(("compute", current_stream_stack[-1], tuple(self.weight.shape)))
            # Return sum of routed weights to verify data integrity too.
            return self.weight.sum() + hidden_states.sum() * 0.0

    mod = DummyExperts()
    fake_cuda = torch.device("cuda:0")
    pool = expert_offload._DeviceStagingPool(fake_cuda, slot_bytes=1024)
    # Pool initialization must make copy_stream wait on the allocation (compute) stream before first write.
    assert timeline == [("wait_stream", "copy", "compute")]
    timeline.clear()
    # Give readable labels to the pool's events for clear assertions.
    pool.ready_events[0].label = "ready_0"
    pool.ready_events[1].label = "ready_1"
    pool.done_events[0].label = "done_0"
    pool.done_events[1].label = "done_1"

    mod._ablator_pinned = {"device": fake_cuda, "names": ["weight"]}
    mod._ablator_staging = pool
    mod._ablator_forward = mod.forward
    mod.forward = types.MethodType(expert_offload._routed_forward, mod)

    h = torch.zeros(1, 4)
    w = torch.ones(1, 1)

    # Step 0 -> slot 0 (no prior done_0 wait)
    out0 = mod(h, torch.tensor([[1]], dtype=torch.long), w)
    assert out0.item() == torch.arange(8, 16, dtype=torch.float32).sum().item()
    assert timeline == [
        ("enter_stream", "copy"),
        ("copy", "copy", True),
        ("record", "ready_0", "copy"),
        ("exit_stream", "copy"),
        ("wait_event", "compute", "ready_0"),
        ("compute", "compute", (1, 2, 4)),
        ("record", "done_0", "compute"),
    ]

    # Step 1 -> slot 1 (no prior done_1 wait)
    timeline.clear()
    out1 = mod(h, torch.tensor([[2]], dtype=torch.long), w)
    assert out1.item() == torch.arange(16, 24, dtype=torch.float32).sum().item()
    assert timeline == [
        ("enter_stream", "copy"),
        ("copy", "copy", True),
        ("record", "ready_1", "copy"),
        ("exit_stream", "copy"),
        ("wait_event", "compute", "ready_1"),
        ("compute", "compute", (1, 2, 4)),
        ("record", "done_1", "compute"),
    ]

    # Step 2 -> reuses slot 0: copy_stream MUST wait on done_0 before copying!
    timeline.clear()
    out2 = mod(h, torch.tensor([[3]], dtype=torch.long), w)
    assert out2.item() == torch.arange(24, 32, dtype=torch.float32).sum().item()
    assert timeline == [
        ("enter_stream", "copy"),
        ("wait_event", "copy", "done_0"),
        ("copy", "copy", True),
        ("record", "ready_0", "copy"),
        ("exit_stream", "copy"),
        ("wait_event", "compute", "ready_0"),
        ("compute", "compute", (1, 2, 4)),
        ("record", "done_0", "compute"),
    ]

    # Step 3 -> reuses slot 1: copy_stream MUST wait on done_1 before copying!
    timeline.clear()
    out3 = mod(h, torch.tensor([[0]], dtype=torch.long), w)
    assert out3.item() == torch.arange(0, 8, dtype=torch.float32).sum().item()
    assert timeline == [
        ("enter_stream", "copy"),
        ("wait_event", "copy", "done_1"),
        ("copy", "copy", True),
        ("record", "ready_1", "copy"),
        ("exit_stream", "copy"),
        ("wait_event", "compute", "ready_1"),
        ("compute", "compute", (1, 2, 4)),
        ("record", "done_1", "compute"),
    ]

    # Cleanup releases stream, events, and slots.
    released = pool.release()
    assert released == 2 * 1024
    assert pool.copy_stream is None and pool.ready_events == [] and pool.done_events == [] and pool.slots == []


def test_staging_env_var_parsing(monkeypatch):
    monkeypatch.setenv(expert_offload.STAGING_MB_ENV, "0")
    assert expert_offload._resolve_max_staging_bytes(None) == 0

    monkeypatch.setenv(expert_offload.STAGING_MB_ENV, "16")
    assert expert_offload._resolve_max_staging_bytes(None) == 16 * 1024 * 1024

    monkeypatch.setenv(expert_offload.STAGING_MB_ENV, "-1")
    with pytest.raises(ValueError, match=expert_offload.STAGING_MB_ENV):
        expert_offload._resolve_max_staging_bytes(None)

    monkeypatch.setenv(expert_offload.STAGING_MB_ENV, "abc")
    with pytest.raises(ValueError, match=expert_offload.STAGING_MB_ENV):
        expert_offload._resolve_max_staging_bytes(None)

    with pytest.raises(ValueError, match="max_staging_bytes"):
        expert_offload._resolve_max_staging_bytes(-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_real_cuda_staged_async_dma_matches_non_staged_bits():
    ids = torch.randint(0, 64, (2, 6), generator=torch.Generator().manual_seed(17)).to("cuda:0")

    staged = _tiny_moe()
    cpu_offload(staged, execution_device=torch.device("cuda:0"))
    rec = expert_offload.pin_offloaded_experts(staged)
    assert rec["staging_bytes"] > 0 and rec["staging_slots"] == 2
    out_staged = _logits(staged, ids)

    unstaged = _tiny_moe()
    cpu_offload(unstaged, execution_device=torch.device("cuda:0"))
    expert_offload.pin_offloaded_experts(unstaged, max_staging_bytes=0)
    out_unstaged = _logits(unstaged, ids)

    assert torch.equal(out_staged, out_unstaged)

    cleanup = expert_offload.unpin_offloaded_experts(staged)
    assert cleanup["modules"] == 2 and cleanup["released_bytes"] == rec["staging_bytes"]
    expert_offload.unpin_offloaded_experts(unstaged)


def _install_fake_cuda_runtime(monkeypatch):
    """Install a CPU-backed mocked CUDA stream/event harness so overlap timelines run deterministically on CPU CI."""
    timeline: list[tuple] = []
    current_stream_stack: list[str] = ["compute"]

    class FakeEvent:
        _counter = 0

        def __init__(self):
            self.idx = FakeEvent._counter
            FakeEvent._counter += 1
            self.label = f"ev{self.idx}"

        def record(self, stream):
            timeline.append(("record", self.label, stream.name))

    class FakeStream:
        def __init__(self, device=None, *, name="copy"):
            self.device = device
            self.name = name

        def wait_event(self, event):
            timeline.append(("wait_event", self.name, event.label))

        def wait_stream(self, other):
            timeline.append(("wait_stream", self.name, other.name))

    compute_stream = FakeStream(name="compute")

    @contextlib.contextmanager
    def fake_stream_ctx(stream):
        timeline.append(("enter_stream", stream.name))
        current_stream_stack.append(stream.name)
        try:
            yield
        finally:
            current_stream_stack.pop()
            timeline.append(("exit_stream", stream.name))

    real_empty = torch.empty

    def cpu_backed_empty(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    real_arange = torch.arange

    def cpu_backed_arange(*args, **kwargs):
        kwargs = dict(kwargs)
        if "device" in kwargs:
            kwargs["device"] = torch.device("cpu")
        return real_arange(*args, **kwargs)

    orig_to = torch.Tensor.to

    def cpu_backed_to(self, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            args = (torch.device("cpu"), *args[1:])
        if "device" in kwargs and isinstance(kwargs["device"], torch.device) and kwargs["device"].type == "cuda":
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return orig_to(self, *args, **kwargs)

    orig_copy_ = torch.Tensor.copy_

    def spy_copy_(self, src, non_blocking=False):
        timeline.append(("copy", current_stream_stack[-1], tuple(self.shape), bool(non_blocking)))
        return orig_copy_(self, src, non_blocking=non_blocking)

    monkeypatch.setattr(expert_offload.torch.cuda, "Stream", lambda device=None: FakeStream(device=device, name="copy"))
    monkeypatch.setattr(expert_offload.torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(expert_offload.torch.cuda, "current_stream", lambda device=None: compute_stream)
    monkeypatch.setattr(expert_offload.torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(expert_offload.torch, "empty", cpu_backed_empty)
    monkeypatch.setattr(expert_offload.torch, "arange", cpu_backed_arange)
    monkeypatch.setattr(torch.Tensor, "to", cpu_backed_to)
    monkeypatch.setattr(torch.Tensor, "copy_", spy_copy_)
    return timeline, current_stream_stack, FakeStream


def test_two_stage_overlap_matches_bits_and_runs_gate_up_before_down_ready_event(monkeypatch):
    """Issue #1193: intra-layer 2-stage separation preserves exact bit-for-bit outputs and starts gate_up GEMMs
    right after `stage_ready` while `down_proj` transfers in parallel on `copy_stream`."""
    ids = torch.randint(0, 64, (2, 4), generator=torch.Generator().manual_seed(21))
    reference = _logits(_tiny_moe("eager"), ids)

    # 1) CPU output parity under explicit two_stage mode (exact on AVX-512/CUDA; allow 1-ULP float32 MKL
    #    alignment rounding ~7.5e-9 observed on AVX2 small-matrix sgemm when staging per-expert activations).
    monkeypatch.setenv(expert_offload.OVERLAP_MODE_ENV, "two_stage")
    hooked = _tiny_moe("eager")
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)
    out = _logits(hooked, ids)
    torch.testing.assert_close(out, reference, rtol=1e-6, atol=1e-6)
    stats = expert_offload.get_staging_stats(hooked)
    assert stats["two_stage_forwards"] == 2
    assert stats["staging_fallbacks"] == 0

    # 2) Mocked CUDA stream timeline verifying stage1_event / stage2_event ordering on real Qwen3MoeExperts.
    timeline, stream_stack, _ = _install_fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv(expert_offload.PREFETCH_ENV, "0")
    orig_linear = torch.nn.functional.linear

    def spy_linear(inp, weight, bias=None):
        timeline.append(("linear", stream_stack[-1], tuple(weight.shape)))
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", spy_linear)

    ref_model = _tiny_moe("eager")
    experts = ref_model.model.layers[0].mlp.experts
    torch.manual_seed(3)
    h = torch.randn(3, 16)
    idx = torch.tensor([[0, 2], [2, 5], [1, 5]], dtype=torch.long)
    w = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]])
    with torch.no_grad():
        expected = experts(h, idx, w)

    fake_cuda = torch.device("cuda:0")
    pool = expert_offload._DeviceStagingPool(fake_cuda, slot_bytes=64 * 1024)
    timeline.clear()
    pool.ready_events[0].label = "down_ready_0"
    pool.done_events[0].label = "done_0"
    s0 = pool.get_stage_ready_event(0)
    s0.label = "gate_up_ready_0"

    experts._ablator_pinned = {"device": fake_cuda, "names": ["gate_up_proj", "down_proj"]}
    experts._ablator_staging = pool
    experts._ablator_forward = experts.forward
    experts.forward = types.MethodType(expert_offload._routed_forward, experts)

    with torch.no_grad():
        actual = experts(h, idx, w)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    # Verify gate_up_ready_0 is recorded between gate_up_proj copy and down_proj copy,
    # and compute_stream waits on gate_up_ready_0 and runs gate_up linear BEFORE waiting on down_ready_0!
    rec_gu = timeline.index(("record", "gate_up_ready_0", "copy"))
    rec_dn = timeline.index(("record", "down_ready_0", "copy"))
    wait_gu = timeline.index(("wait_event", "compute", "gate_up_ready_0"))
    wait_dn = timeline.index(("wait_event", "compute", "down_ready_0"))
    gu_linears = [i for i, ev in enumerate(timeline) if ev[0] == "linear" and ev[2] == (16, 16)]
    dn_linears = [i for i, ev in enumerate(timeline) if ev[0] == "linear" and ev[2] == (16, 8)]
    assert rec_gu < rec_dn < wait_gu
    assert gu_linears and all(wait_gu < i < wait_dn for i in gu_linears)
    assert dn_linears and all(wait_dn < i for i in dn_linears)
    assert pool.stats["two_stage_forwards"] == 1
    assert pool.stats["staging_fallbacks"] == 0


def test_chunked_ping_pong_eliminates_staging_fallbacks_matches_bits_and_overlaps_chunks(monkeypatch):
    """Issue #1193: chunked ping-pong auto-sizes to fit staging slots (0 fallbacks), matches bits (including
    mixed hot+cold), yields to 2-stage under deterministic audit, and overlaps chunk c+1 H2D with chunk c GEMM."""
    from ablator.generation import deterministic_audit_mode

    ids = torch.randint(0, 64, (3, 6), generator=torch.Generator().manual_seed(29))
    reference = _logits(_tiny_moe("eager"), ids)

    # Compute exact size for 2 experts (out of 6) so a tight staging slot fits 2 experts but NOT all 6.
    probe = _tiny_moe("eager").model.layers[0].mlp.experts
    two_exp_aligned = sum(
        expert_offload._align_up(2 * p[0].numel() * p.element_size())
        for p in (probe.gate_up_proj, probe.down_proj)
    )
    assert two_exp_aligned > 0

    # 1) Auto-chunked mode under tight staging cap -> 100% staging hit rate, 0 fallbacks, exact bit match!
    hooked = _tiny_moe("eager")
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked, max_staging_bytes=2 * two_exp_aligned)

    out = _logits(hooked, ids)
    assert torch.equal(out, reference)
    stats = expert_offload.get_staging_stats(hooked)
    assert stats["chunked_forwards"] == 2
    assert stats["staging_hits"] > 0
    assert stats["staging_fallbacks"] == 0

    # 2) Mixed hot+cold pool under chunked mode still matches bits!
    per_exp = sum(p[0].numel() * p.element_size() for p in (probe.gate_up_proj, probe.down_proj))
    expert_offload.populate_hot_experts(
        hooked,
        max_bytes=4 * per_exp,
        counts={
            "model.layers.0.mlp.experts": [10, 0, 10, 0, 0, 0],
            "model.layers.1.mlp.experts": [0, 10, 0, 10, 0, 0],
        },
    )
    assert torch.equal(_logits(hooked, ids), reference)
    expert_offload.clear_hot_experts(hooked)

    # 3) Under deterministic_audit_mode(True), auto mode must NOT run chunked ping-pong.
    before_chunked = expert_offload.get_staging_stats(hooked)["chunked_forwards"]
    with deterministic_audit_mode(True):
        assert torch.equal(_logits(hooked, ids), reference)
    assert expert_offload.get_staging_stats(hooked)["chunked_forwards"] == before_chunked

    # 4) Mocked CUDA timeline verifying chunk 1 is enqueued on slot 1 BEFORE chunk 0 computes on slot 0.
    timeline, stream_stack, _ = _install_fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv(expert_offload.OVERLAP_MODE_ENV, "chunked")
    monkeypatch.setenv(expert_offload.CHUNK_EXPERTS_ENV, "2")
    orig_linear = torch.nn.functional.linear

    def spy_linear(inp, weight, bias=None):
        timeline.append(("linear", stream_stack[-1], tuple(weight.shape)))
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", spy_linear)

    ref_model = _tiny_moe("eager")
    experts = ref_model.model.layers[0].mlp.experts
    torch.manual_seed(7)
    h = torch.randn(4, 16)
    idx = torch.tensor([[0, 1], [2, 3], [4, 5], [0, 5]], dtype=torch.long)
    w = torch.full((4, 2), 0.5)
    with torch.no_grad():
        expected = experts(h, idx, w)

    fake_cuda = torch.device("cuda:0")
    pool = expert_offload._DeviceStagingPool(fake_cuda, slot_bytes=two_exp_aligned)
    timeline.clear()
    pool.ready_events[0].label = "ready_0"
    pool.ready_events[1].label = "ready_1"
    pool.done_events[0].label = "done_0"
    pool.done_events[1].label = "done_1"

    experts._ablator_pinned = {"device": fake_cuda, "names": ["gate_up_proj", "down_proj"]}
    experts._ablator_staging = pool
    experts._ablator_forward = experts.forward
    experts.forward = types.MethodType(expert_offload._routed_forward, experts)

    with torch.no_grad():
        actual = experts(h, idx, w)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert pool.stats["chunked_forwards"] == 1
    assert pool.stats["staging_fallbacks"] == 0

    # Chunk 0 -> slot 0 (`ready_0`), Chunk 1 -> slot 1 (`ready_1`) enqueued BEFORE Chunk 0 waits & computes,
    # then Chunk 0 records `done_0`, then Chunk 2 reuses slot 0 waiting on `done_0`!
    rec_r0 = timeline.index(("record", "ready_0", "copy"))
    rec_r1 = timeline.index(("record", "ready_1", "copy"))
    wait_r0 = timeline.index(("wait_event", "compute", "ready_0"))
    rec_d0 = timeline.index(("record", "done_0", "compute"))
    wait_d0_copy = timeline.index(("wait_event", "copy", "done_0"))
    assert rec_r0 < rec_r1 < wait_r0 < rec_d0 < wait_d0_copy


def test_inter_layer_prefetch_overlaps_next_expert_layer_and_invalidates_on_sync(monkeypatch):
    """Issue #1193: layer L prefetches layer L+1 into the opposite slot when full-expert routing is certain,
    layer L+1 consumes the prefetched slot with bit-exact output, `sync_hot_experts` invalidates stale prefetch,
    and `FastAlignDevicesHook.prefetch_to_device` stages non-expert weights asynchronously."""
    timeline, _, FakeStream = _install_fake_cuda_runtime(monkeypatch)
    monkeypatch.setenv(expert_offload.PREFETCH_ENV, "1")
    monkeypatch.setenv(expert_offload.OVERLAP_MODE_ENV, "two_stage")

    ref_model = _tiny_moe()
    e0 = ref_model.model.layers[0].mlp.experts
    e1 = ref_model.model.layers[1].mlp.experts
    torch.manual_seed(19)
    # 12 tokens * top-2 = 24 assignments == 4 * 6 experts -> triggers inter-layer prefetch.
    h = torch.randn(12, 16)
    idx = torch.randint(0, 6, (12, 2), generator=torch.Generator().manual_seed(19))
    w = torch.full((12, 2), 0.5)
    with torch.no_grad():
        exp0 = e0(h, idx, w)
        exp1 = e1(exp0, idx, w)

    fake_cuda = torch.device("cuda:0")
    pool = expert_offload._DeviceStagingPool(fake_cuda, slot_bytes=64 * 1024)
    timeline.clear()

    import weakref

    for mod, nxt in ((e0, e1), (e1, None)):
        mod._ablator_pinned = {"device": fake_cuda, "names": ["gate_up_proj", "down_proj"]}
        mod._ablator_staging = pool
        mod._ablator_next_expert = weakref.ref(nxt) if nxt is not None else None
        mod._ablator_forward = mod.forward
        mod.forward = types.MethodType(expert_offload._routed_forward, mod)

    with torch.no_grad():
        act0 = e0(h, idx, w)
        # Immediately after e0 finishes, e1 must already be staged in pool.prefetched!
        assert pool.prefetched is not None and pool.prefetched["module"] is e1
        act1 = e1(act0, idx, w)

    assert torch.equal(act0, exp0)
    assert torch.equal(act1, exp1)
    assert pool.stats["prefetch_hits"] == 1
    assert pool.stats["unique_syncs_skipped"] >= 1
    assert pool.prefetched is None

    # Re-run e0 to queue prefetch for e1, then sync_hot_experts must invalidate it so edited weights can't go stale.
    with torch.no_grad():
        e0(h, idx, w)
    assert pool.prefetched is not None
    expert_offload.sync_hot_experts(ref_model)
    assert pool.prefetched is None

    # Verify FastAlignDevicesHook.prefetch_to_device stages tensors onto execution_device and _onload_weights uses them,
    # and chained non-expert offloaded layers automatically prefetch the next layer.
    seq = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    cpu_offload(seq, execution_device=fake_cuda)
    expert_offload.patch_offload_hooks(seq)
    fast_cls = expert_offload._fast_align_hook_cls()

    def _get_fast_hook(m):
        rh = m._hf_hook
        return rh if isinstance(rh, fast_cls) else next(h for h in rh.hooks if isinstance(h, fast_cls))

    h0 = _get_fast_hook(seq[0])
    h1 = _get_fast_hook(seq[1])
    p_stream = FakeStream(device=fake_cuda, name="prefetch")
    count = h0.prefetch_to_device(seq[0], stream=p_stream)
    assert count == 2
    assert set(h0._prefetched_tensors) == {"weight", "bias"}
    h0._onload_weights(seq[0])
    assert h0._prefetched_tensors is None
    assert ("wait_stream", "compute", "prefetch") in timeline
    # Automatic inter-layer non-expert prefetch should now have staged seq[1]'s tensors!
    assert h1._prefetched_tensors is not None
    assert set(h1._prefetched_tensors) == {"weight", "bias"}


def test_skip_unique_sync_when_full_expert_routing_is_certain(monkeypatch):
    """Issue #1193: when no hot pool is active and batch*top_k >= 4*num_experts, `_routed_forward` skips
    `torch.unique` (eliminating per-layer CPU-GPU sync) while producing bit-identical outputs."""
    # Batch 4 x seq 4 = 16 tokens x top-2 = 32 assignments >= 4 * 6 experts (24).
    big_ids = torch.randint(0, 64, (4, 4), generator=torch.Generator().manual_seed(31))
    small_ids = torch.randint(0, 64, (1, 2), generator=torch.Generator().manual_seed(31))
    ref_big = _logits(_tiny_moe(), big_ids)
    ref_small = _logits(_tiny_moe(), small_ids)

    hooked = _tiny_moe()
    cpu_offload(hooked, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(hooked)

    unique_calls = 0
    real_unique = expert_offload.torch.unique

    def spy_unique(*args, **kwargs):
        nonlocal unique_calls
        unique_calls += 1
        return real_unique(*args, **kwargs)

    monkeypatch.setattr(expert_offload.torch, "unique", spy_unique)

    # Large batch -> 0 torch.unique calls across both layers!
    out_big = _logits(hooked, big_ids)
    assert torch.equal(out_big, ref_big)
    assert unique_calls == 0
    assert expert_offload.get_staging_stats(hooked)["unique_syncs_skipped"] == 2

    # Small batch -> torch.unique IS used for compact routing.
    out_small = _logits(hooked, small_ids)
    assert torch.equal(out_small, ref_small)
    assert unique_calls == 2


def test_grouped_mm_disables_custom_swiglu_and_deterministic_audit_pins_single_path(monkeypatch):
    """Issue #1266:
    1. When `_experts_implementation != 'eager'` (e.g. default `grouped_mm`), custom eager SwiGLU pipeline is not used.
    2. Under `deterministic_audit_mode(True)`, hot-pool population and batch size variations always take the same
       `standard_forward` execution path and record it in provenance.
    """
    from ablator.generation import deterministic_audit_mode

    ids_small = torch.randint(0, 64, (1, 2), generator=torch.Generator().manual_seed(41))
    ids_large = torch.randint(0, 64, (3, 6), generator=torch.Generator().manual_seed(42))

    # 1. Default grouped_mm config must not run custom eager SwiGLU two_stage/chunked even when OVERLAP_MODE=two_stage.
    monkeypatch.setenv(expert_offload.OVERLAP_MODE_ENV, "two_stage")
    m_grouped = _tiny_moe("grouped_mm")
    cpu_offload(m_grouped, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_grouped)
    _logits(m_grouped, ids_large)
    prov_grouped = expert_offload.get_expert_execution_provenance(m_grouped)
    assert prov_grouped["paths_used"] == ["standard_forward"]
    assert expert_offload.get_staging_stats(m_grouped)["two_stage_forwards"] == 0

    # 2. Under deterministic_audit_mode(True), even eager + populated hot pool (all-hot) + OVERLAP_MODE=two_stage
    #    must stay strictly on `standard_forward`.
    m_eager = _tiny_moe("eager")
    cpu_offload(m_eager, execution_device=torch.device("cpu"))
    expert_offload.pin_offloaded_experts(m_eager)
    probe = m_eager.model.layers[0].mlp.experts
    per_exp = sum(p[0].numel() * p.element_size() for p in (probe.gate_up_proj, probe.down_proj))

    with deterministic_audit_mode(True):
        out_before_hot = _logits(m_eager, ids_small)
        # Populate ALL 6 experts into hot pool so non-audit mode would switch to `all_hot_direct`.
        expert_offload.populate_hot_experts(
            m_eager,
            max_bytes=12 * per_exp,
            counts={
                "model.layers.0.mlp.experts": [10, 10, 10, 10, 10, 10],
                "model.layers.1.mlp.experts": [10, 10, 10, 10, 10, 10],
            },
        )
        out_after_hot = _logits(m_eager, ids_small)
        _logits(m_eager, ids_large)
        prov_audit = expert_offload.get_expert_execution_provenance(m_eager)

    assert torch.equal(out_before_hot, out_after_hot)
    assert prov_audit["deterministic_audit"] is True
    assert prov_audit["paths_used"] == ["standard_forward"]
