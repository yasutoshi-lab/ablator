"""The CPU-offloaded weights put in page-locked memory when the environment asks (issue #957).

The runner has no card, so the pin is a copy the test names: a tensor the fake hands back is the tensor the call
put, and the test reads which entries hold one. The offload is accelerate's, built the two ways a run meets it: the
dict `cpu_offload` hands the hooks, and the loader a `device_map` load puts behind them.
"""

from __future__ import annotations

import pytest
import torch

from ablator import provenance
from ablator.provenance import (
    PIN_OFFLOADED_ENV,
    host_memory_headroom,
    offload_pin_record,
    pin_offloaded_weights,
    pinned_allocation_bytes,
)

ASK = {PIN_OFFLOADED_ENV: "1"}
ROOMY = 1 << 40  # the host room the tests name, so no test reads the runner's memory (issue #980)


@pytest.fixture(autouse=True)
def _named_headroom(monkeypatch):
    monkeypatch.setattr(provenance, "host_memory_headroom",
                        lambda **kw: {"mem_available_bytes": ROOMY, "cgroup_room_bytes": None,
                                      "cgroup_limited_by": None, "headroom_bytes": ROOMY})


def _tiny(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32)
    model.eval()
    return model


def _offloaded(tiny_model_and_tokenizer, *, loader: bool, tie: bool = False):
    """The tiny model with every module's weights held by accelerate's offload hooks, and the dict they read.
    `tie` puts the input embedding and the head on one tensor, as a model with tied weights holds them."""
    from accelerate.hooks import (
        AlignDevicesHook,
        add_hook_to_module,
        attach_align_device_hook,
    )
    from accelerate.utils import OffloadedWeightsLoader

    model = _tiny(tiny_model_and_tokenizer)
    state = {name: p.detach().to("cpu").clone() for name, p in model.state_dict().items()}
    if tie:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    weights_map = OffloadedWeightsLoader(state_dict=state) if loader else state
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(model, execution_device=torch.device("cpu"), offload=True, weights_map=weights_map)
    return model, state


class FakePin:
    """A pin that copies, and remembers the storage of each copy it made, so the test can ask which entries read
    one."""

    def __init__(self, fail_after: int | None = None):
        self.made: list[torch.Tensor] = []
        self.fail_after = fail_after

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        if self.fail_after is not None and len(self.made) >= self.fail_after:
            raise RuntimeError("CUDA error: out of memory (cudaHostAlloc)")
        copy = t.clone()
        self.made.append(copy)
        return copy

    def holds(self, t) -> bool:
        return any(t.untyped_storage().data_ptr() == m.untyped_storage().data_ptr() for m in self.made)


def _logits(model):
    ids = torch.tensor([[2, 5, 7, 11, 13]])
    with torch.no_grad():
        return model(ids).logits


def test_the_record_names_what_the_allocator_takes_beside_what_it_holds(tiny_model_and_tokenizer):
    """Issue #980: each storage is rounded up to a power of two by the caching host allocator."""
    assert [pinned_allocation_bytes(n) for n in (0, 1, 3, 4, 283_115_520)] == [0, 1, 4, 4, 536_870_912]
    model, state = _offloaded(tiny_model_and_tokenizer, loader=False)
    sizes = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in state.values()}
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=FakePin())
    assert record["bytes_pinned"] == sum(sizes.values())
    assert record["bytes_allocated_estimate"] == sum(pinned_allocation_bytes(n) for n in sizes.values())
    assert record["allocation"]["bytes_allocated_estimate"] == record["bytes_allocated_estimate"]
    assert record["allocation"]["allocator_settings_named"] == {}
    named = pin_offloaded_weights(_offloaded(tiny_model_and_tokenizer, loader=False)[0],
                                  environ={**ASK, "PYTORCH_CUDA_ALLOC_CONF": "pinned_max_round_threshold:64"},
                                  cuda_available=True, pin=FakePin())
    settings = named["allocation"]["allocator_settings_named"]
    assert settings == {"PYTORCH_CUDA_ALLOC_CONF:pinned_max_round_threshold": "64"}
    assert "upper bound" in named["allocation"]["estimate_read_as"]


def test_the_pin_stops_at_the_first_storage_the_host_has_no_room_for(tiny_model_and_tokenizer):
    """Issue #980: the room is read before each storage, and the pin stops where one does not fit."""
    model, state = _offloaded(tiny_model_and_tokenizer, loader=False)
    before = _logits(model)
    pin = FakePin()
    rooms = iter([ROOMY, ROOMY, 0])
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin,
                                   headroom=lambda: {"headroom_bytes": next(rooms, 0)})
    assert len(pin.made) == 2 and record["storages_pinned"] == 2
    assert record["stopped_for_room"]["needed_bytes"] > 0 and "issue #980" in record["reason"]
    assert torch.equal(_logits(model), before)
    model, _ = _offloaded(tiny_model_and_tokenizer, loader=False)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin,
                                   headroom=lambda: {"headroom_bytes": None})
    assert record["stopped_for_room"] is None and record["storages_pinned"] == len(pin.made) > 0


def test_the_headroom_reads_the_tightest_cgroup_limit(tmp_path):
    """Issue #980: MemAvailable and every cgroup v2 limit on the way up; the smallest room is the headroom."""
    (tmp_path / "meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 1000000 kB\n", encoding="utf-8")
    root = tmp_path / "cg"
    leaf = root / "user.slice" / "run.scope"
    leaf.mkdir(parents=True)
    (root / "user.slice" / "memory.max").write_text("5000\n", encoding="utf-8")
    (root / "user.slice" / "memory.current").write_text("1000\n", encoding="utf-8")
    (leaf / "memory.stat").write_text("anon 100\nactive_file 300\ninactive_file 50\n", encoding="utf-8")
    (leaf / "memory.max").write_text("2000\n", encoding="utf-8")
    (leaf / "memory.current").write_text("900\n", encoding="utf-8")
    (tmp_path / "self").write_text("0::/user.slice/run.scope\n", encoding="utf-8")
    room = host_memory_headroom(meminfo=tmp_path / "meminfo", cgroup_root=root, self_cgroup=tmp_path / "self",
                                mountinfo=tmp_path / "missing")
    # the leaf's room is 2000 - 900 + its inactive file cache 50; the parent's 4000
    assert room["mem_available_bytes"] == 1_024_000_000 and room["cgroup_room_bytes"] == 1150
    assert room["headroom_bytes"] == 1150 and room["cgroup_limited_by"].endswith("run.scope")
    none = host_memory_headroom(meminfo=tmp_path / "missing", cgroup_root=root, self_cgroup=tmp_path / "missing",
                                mountinfo=tmp_path / "missing")
    assert none["headroom_bytes"] is None


def test_the_headroom_reads_a_cgroup_v1_memory_limit(tmp_path):
    """Issue #980 (review round 1): a v1 host names the memory controller's path, and its limit is read."""
    (tmp_path / "meminfo").write_text("MemAvailable: 1000000 kB\n", encoding="utf-8")
    root = tmp_path / "cg"
    leaf = root / "memory" / "docker" / "abc"
    leaf.mkdir(parents=True)
    (leaf / "memory.limit_in_bytes").write_text("8000\n", encoding="utf-8")
    (leaf / "memory.usage_in_bytes").write_text("3000\n", encoding="utf-8")
    (root / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="utf-8")
    (root / "memory" / "memory.usage_in_bytes").write_text("1\n", encoding="utf-8")
    (tmp_path / "self").write_text("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n", encoding="utf-8")
    room = host_memory_headroom(meminfo=tmp_path / "meminfo", cgroup_root=root, self_cgroup=tmp_path / "self",
                                mountinfo=tmp_path / "missing")
    assert room["cgroup_room_bytes"] == 5000 and room["headroom_bytes"] == 5000


def test_the_headroom_reads_a_hierarchy_mounted_from_below_its_root(tmp_path):
    """Issue #980 (review round 2): the cgroup path is read against the mount's root and point mountinfo names."""
    (tmp_path / "meminfo").write_text("MemAvailable: 1000000 kB\n", encoding="utf-8")
    point = tmp_path / "mnt" / "cg"
    leaf = point / "job"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("7000\n", encoding="utf-8")
    (leaf / "memory.current").write_text("2000\n", encoding="utf-8")
    (tmp_path / "self").write_text("0::/kubepods/pod1/job\n", encoding="utf-8")
    (tmp_path / "mountinfo").write_text(
        f"30 25 0:26 /kubepods/pod1 {point} rw,nosuid - cgroup2 cgroup2 rw\n", encoding="utf-8")
    room = host_memory_headroom(meminfo=tmp_path / "meminfo", cgroup_root=tmp_path / "nowhere",
                                self_cgroup=tmp_path / "self", mountinfo=tmp_path / "mountinfo")
    assert room["cgroup_room_bytes"] == 5000 and room["cgroup_limited_by"] == str(leaf.resolve())
