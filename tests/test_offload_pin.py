"""The CPU-offloaded weights put in page-locked memory when the environment asks (issue #957).

The runner has no card, so the pin is a copy the test names: a tensor the fake hands back is the tensor the call
put, and the test reads which entries hold one. The offload is accelerate's, built the two ways a run meets it: the
dict `cpu_offload` hands the hooks, and the loader a `device_map` load puts behind them.
"""

from __future__ import annotations

import pytest
import torch

from ablator.provenance import (
    PIN_OFFLOADED_ENV,
    offload_pin_record,
    pin_offloaded_weights,
)

ASK = {PIN_OFFLOADED_ENV: "1"}


def _tiny(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, dtype=torch.float32)
    model.eval()
    return model


def _offloaded(tiny_model_and_tokenizer, *, loader: bool):
    """The tiny model with every module's weights held by accelerate's offload hooks, and the dict they read."""
    from accelerate.hooks import (
        AlignDevicesHook,
        add_hook_to_module,
        attach_align_device_hook,
    )
    from accelerate.utils import OffloadedWeightsLoader

    model = _tiny(tiny_model_and_tokenizer)
    state = {name: p.detach().to("cpu").clone() for name, p in model.state_dict().items()}
    weights_map = OffloadedWeightsLoader(state_dict=state) if loader else state
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(model, execution_device=torch.device("cpu"), offload=True, weights_map=weights_map)
    return model, state


class FakePin:
    """A pin that copies, and remembers each copy it made, so the test can ask which entries hold one."""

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
        return any(t is m for m in self.made)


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
    assert record["bytes_pinned"] == sum(t.numel() * t.element_size() for t in state.values())
    assert record["maps_read"] == 1 and record["stopped_by"] is None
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
