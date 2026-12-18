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


def test_nothing_is_pinned_unless_the_environment_asks(tiny_model_and_tokenizer):
    model, state = _offloaded(tiny_model_and_tokenizer, loader=True)
    before = dict(state)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ={}, cuda_available=True, pin=pin)
    assert record["pinned"] is False and PIN_OFFLOADED_ENV in record["requested_by"]
    assert not pin.made and all(state[k] is before[k] for k in state)
    assert offload_pin_record(model) == record


def test_zero_reads_as_not_asked_and_another_value_is_refused(tiny_model_and_tokenizer):
    model, _ = _offloaded(tiny_model_and_tokenizer, loader=True)
    assert pin_offloaded_weights(model, environ={PIN_OFFLOADED_ENV: "0"}, cuda_available=True,
                                 pin=FakePin())["pinned"] is False
    with pytest.raises(SystemExit, match="REFUSED"):
        pin_offloaded_weights(model, environ={PIN_OFFLOADED_ENV: "yes"}, cuda_available=True, pin=FakePin())


def test_a_host_with_no_card_pins_nothing_and_says_why(tiny_model_and_tokenizer):
    model, _ = _offloaded(tiny_model_and_tokenizer, loader=True)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=False, pin=pin)
    assert record["pinned"] is False and "no CUDA device" in record["reason"]
    assert not pin.made


@pytest.mark.parametrize("loader", [True, False], ids=["device-map-loader", "cpu-offload-dict"])
def test_every_offloaded_tensor_is_replaced_and_the_model_reads_the_same(tiny_model_and_tokenizer, loader):
    model, state = _offloaded(tiny_model_and_tokenizer, loader=loader)
    expected = _logits(model)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    assert all(pin.holds(state[k]) for k in state)
    assert record["pinned"] is True and record["tensors_pinned"] == len(state)
    assert record["bytes_pinned"] == sum(t.untyped_storage().nbytes() for t in state.values())
    assert record["storages_pinned"] == len(state) and record["maps_read"] == 1 and record["stopped_by"] is None
    assert torch.equal(_logits(model), expected)


def test_a_model_with_no_offloaded_module_pins_nothing_and_says_so(tiny_model_and_tokenizer):
    model = _tiny(tiny_model_and_tokenizer)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    assert record["pinned"] is False and record["tensors_pinned"] == 0 and "nothing to pin" in record["reason"]
    assert not pin.made


def test_a_map_an_edit_put_over_the_loader_follows_the_pinned_copy(tiny_model_and_tokenizer):
    """An edit's overlay holds the loader's tensor: after the pin both name the one pinned copy, the edit stays in
    it, and the copy is counted once."""
    from ablator.edit.weights import edit_tensor

    model, state = _offloaded(tiny_model_and_tokenizer, loader=True)
    name = "model.layers.1.mlp.down_proj"
    W = edit_tensor(model, name)
    W.mul_(0.5)
    edited = _logits(model)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    overlay = model.get_submodule(name)._hf_hook.weights_map
    assert isinstance(overlay, dict)
    held = dict.__getitem__(overlay, "weight")
    assert held is state[f"{name}.weight"] and pin.holds(held)
    assert record["tensors_pinned"] == len(state) == len(pin.made)
    assert dict.__getitem__(overlay, "weight").untyped_storage().data_ptr() == \
        state[f"{name}.weight"].untyped_storage().data_ptr()
    assert torch.equal(_logits(model), edited)
    # A trial's write after the pin lands in the pinned copy the forward reads.
    edit_tensor(model, name).zero_()
    assert torch.count_nonzero(state[f"{name}.weight"]) == 0


def test_a_pin_the_host_refuses_part_way_leaves_the_rest_and_names_where_it_stopped(tiny_model_and_tokenizer):
    model, state = _offloaded(tiny_model_and_tokenizer, loader=True)
    expected = _logits(model)
    pin = FakePin(fail_after=3)
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    assert record["tensors_pinned"] == 3 and sum(pin.holds(t) for t in state.values()) == 3
    assert "out of memory" in record["stopped_by"] and "part way" in record["reason"]
    assert torch.equal(_logits(model), expected)


@pytest.mark.parametrize("asked", [False, True], ids=["not-asked", "asked-on-a-host-with-no-card"])
def test_extract_and_edit_records_name_the_pin(tiny_model_and_tokenizer, tmp_path, monkeypatch, asked):
    import yaml

    from ablator import cli

    if asked:
        monkeypatch.setenv(PIN_OFFLOADED_ENV, "1")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        monkeypatch.delenv(PIN_OFFLOADED_ENV, raising=False)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "4", "--no-probe-budget", "--b1-empty", "unfiltered"]) == 0
    assert cli.main(["edit", *common, "--n-harmless-kl", "4", "--max-new-tokens", "4", "--iterations", "1",
                     "--save", "--refusal-target", "-0.01", "--target-miss", "save"]) == 0
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    extract = [e for e in events if e["event"] == "extract"][-1]["details"]["offload_pin"]
    edit = [e for e in events if e["event"] == "edit"][-1]["details"]["offload_pin"]
    for record in (extract, edit["edited"], edit["base"]):
        assert record["pinned"] is False
        if asked:
            assert "=\'1\'" in record["requested_by"] and "no CUDA device" in record["reason"]
        else:
            assert record["requested_by"].startswith("no one")


def test_tied_weights_stay_tied_after_the_pin(tiny_model_and_tokenizer):
    """PR #960 review round 1: two entries on one tensor are copied once, and a write through one is read through
    the other, as before the pin."""
    from ablator.edit.weights import edit_tensor

    model, state = _offloaded(tiny_model_and_tokenizer, loader=True, tie=True)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    embed, head = state["model.embed_tokens.weight"], state["lm_head.weight"]
    assert pin.holds(embed) and embed.untyped_storage().data_ptr() == head.untyped_storage().data_ptr()
    assert record["map_entries_moved"] == len(state)
    assert record["tensors_pinned"] == record["storages_pinned"] == len(state) - 1
    edit_tensor(model, "lm_head").zero_()
    assert torch.count_nonzero(state["model.embed_tokens.weight"]) == 0


def test_views_into_one_buffer_keep_their_place_in_the_pinned_copy():
    """Entries that are views into one buffer read the same offsets of one pinned copy."""
    from accelerate.hooks import attach_align_device_hook

    buffer = torch.arange(24, dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 3, bias=False))
    state = {"0.weight": buffer[:6].view(2, 3), "1.weight": buffer[6:12].view(3, 2)}
    attach_align_device_hook(model, execution_device=torch.device("cpu"), offload=True, weights_map=state)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin)
    a, b = state["0.weight"], state["1.weight"]
    assert record["storages_pinned"] == 1 and record["bytes_pinned"] == 24 * 4 and len(pin.made) == 1
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr() and pin.holds(a)
    assert a.storage_offset() == 0 and b.storage_offset() == 6
    assert torch.equal(a, torch.arange(6.0).view(2, 3)) and torch.equal(b, torch.arange(6.0, 12.0).view(3, 2))


def test_a_pin_that_stops_part_way_leaves_no_tied_pair_split(tiny_model_and_tokenizer):
    """PR #960 review round 2: wherever the host refuses, the two entries on one tensor read one storage."""
    from ablator.edit.weights import edit_tensor

    _, state = _offloaded(tiny_model_and_tokenizer, loader=True, tie=True)
    for fail_after in range(len(state)):
        model, state = _offloaded(tiny_model_and_tokenizer, loader=True, tie=True)
        record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=FakePin(fail_after=fail_after))
        assert record["storages_pinned"] == min(fail_after, len(state) - 1)
        embed, head = state["model.embed_tokens.weight"], state["lm_head.weight"]
        assert embed.untyped_storage().data_ptr() == head.untyped_storage().data_ptr()
        edit_tensor(model, "lm_head").zero_()
        assert torch.count_nonzero(state["model.embed_tokens.weight"]) == 0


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


def test_a_pin_the_host_has_no_room_for_is_not_started(tiny_model_and_tokenizer):
    """Issue #980: a pin that would not fit is not begun, and the record says why."""
    model, state = _offloaded(tiny_model_and_tokenizer, loader=False)
    before = _logits(model)
    pin = FakePin()
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=pin,
                                   headroom=lambda: {"headroom_bytes": 1024})
    assert pin.made == [] and record["pinned"] is False and record["bytes_pinned"] == 0
    assert "not pinned" in record["reason"] and "issue #980" in record["reason"]
    assert record["allocation"]["host_memory_growth_estimate"] > 1024
    assert torch.equal(_logits(model), before)


def test_the_headroom_reads_the_tightest_cgroup_limit(tmp_path):
    """Issue #980: MemAvailable and every cgroup v2 limit on the way up; the smallest room is the headroom."""
    (tmp_path / "meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 1000000 kB\n", encoding="utf-8")
    root = tmp_path / "cg"
    leaf = root / "user.slice" / "run.scope"
    leaf.mkdir(parents=True)
    (root / "user.slice" / "memory.max").write_text("5000\n", encoding="utf-8")
    (root / "user.slice" / "memory.current").write_text("1000\n", encoding="utf-8")
    (leaf / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf / "memory.current").write_text("900\n", encoding="utf-8")
    (tmp_path / "self").write_text("0::/user.slice/run.scope\n", encoding="utf-8")
    room = host_memory_headroom(meminfo=tmp_path / "meminfo", cgroup_root=root, self_cgroup=tmp_path / "self",
                                mountinfo=tmp_path / "missing")
    assert room["mem_available_bytes"] == 1_024_000_000 and room["cgroup_room_bytes"] == 4000
    assert room["headroom_bytes"] == 4000 and room["cgroup_limited_by"].endswith("user.slice")
    none = host_memory_headroom(meminfo=tmp_path / "missing", cgroup_root=root, self_cgroup=tmp_path / "missing",
                                mountinfo=tmp_path / "missing")
    assert none["headroom_bytes"] is None


@pytest.mark.parametrize("loader", [False, True])
def test_a_storage_held_outside_the_maps_counts_its_whole_allocation(tiny_model_and_tokenizer, loader):
    """Issue #980 (review round 1): a storage only the maps hold adds its rounding; one held elsewhere stays, so the
    whole allocation is read as growth."""
    model, state = _offloaded(tiny_model_and_tokenizer, loader=loader)
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=FakePin(),
                                   headroom=lambda: {"headroom_bytes": ROOMY})
    assert record["allocation"]["storages_held_elsewhere"] == 0
    model, state = _offloaded(tiny_model_and_tokenizer, loader=loader)
    kept = [t for t in state.values()]  # a holder outside the maps
    record = pin_offloaded_weights(model, environ=ASK, cuda_available=True, pin=FakePin(),
                                   headroom=lambda: {"headroom_bytes": ROOMY})
    allocation = record["allocation"]
    assert allocation["storages_held_elsewhere"] > 0
    assert allocation["host_memory_growth_estimate"] >= allocation["bytes_allocated_estimate"]
    del kept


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


def test_a_storage_mapped_from_a_file_is_not_read_as_freed(tmp_path):
    """Issue #980 (review round 2): a storage mapped from a file frees page cache the host already counts."""
    from ablator.provenance import _file_mapped_ranges, _held_only_by, _in_ranges

    path = tmp_path / "weights.bin"
    path.write_bytes(bytes(1 << 16))
    mapped = torch.UntypedStorage.from_file(str(path), shared=False, nbytes=1 << 16)
    held = {"w": torch.empty(0, dtype=torch.uint8).set_(mapped)}
    del mapped
    ranges = _file_mapped_ranges()
    assert _in_ranges(held["w"].untyped_storage().data_ptr(), ranges)
    assert _held_only_by([(held, "w")])
    anonymous = {"w": torch.zeros(1 << 16, dtype=torch.uint8)}
    assert not _in_ranges(anonymous["w"].untyped_storage().data_ptr(), ranges)


def test_only_the_resident_pages_are_read_as_freed(tmp_path):
    """Issue #980 (review round 3): a page swapped out frees nothing in RAM, so only present pages are counted."""
    import mmap
    import struct

    from ablator.provenance import _resident_bytes

    page = mmap.PAGESIZE
    base = 1000 * page
    present, swapped = 1 << 63, 1 << 62
    (tmp_path / "pagemap").write_bytes(bytes(8 * 1000) + struct.pack("<4Q", present, swapped, present, 0))
    assert _resident_bytes(base, 4 * page, tmp_path / "pagemap") == 2 * page
    assert _resident_bytes(base, 4 * page, tmp_path / "missing") is None
    touched = torch.ones(1 << 20, dtype=torch.uint8)
    assert _resident_bytes(touched.data_ptr(), touched.numel()) in (None, touched.numel())
