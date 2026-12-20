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
