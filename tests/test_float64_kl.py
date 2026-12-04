"""First-token KL is read on the float64 computation, not on the rounding of a float32 row (issue #204).

The boundary decision compares the measured KL against a bound the run named. A row that float32 rounds to the
same number on both sides cannot be read as a measurement that landed on the bound, so the computation keeps the
width it read the row on.
"""

from types import SimpleNamespace

import torch

from ablator.evaluate.divergence import _kl, _last_position_logits


class FakeModel:
    """A model that answers the forward with the row the test put (issue #204)."""

    def __init__(self, logits):
        self.logits = logits
        self._p = torch.zeros(1)

    def parameters(self):
        return [self._p]

    def __call__(self, **inputs):
        return SimpleNamespace(logits=self.logits)


def test_the_row_is_read_in_float64_not_in_the_dtype_the_forward_put():
    logits = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
    read = _last_position_logits(FakeModel(logits), {})
    assert read.dtype == torch.float64
    assert read.shape == (1, 4)


def test_the_row_is_read_on_a_device_that_can_hold_float64_when_the_model_runs_on_mps():
    # The MPS backend carries no float64, so a row the forward put there cannot be read on the width the
    # computation needs (issue #204, PR #212 review round 1). This host has no MPS device, so the test reads the
    # device name the helper checks: the row comes off the MPS side before the conversion, and the record's
    # number is still the float64 computation.
    from ablator.evaluate import divergence

    fake_mps = SimpleNamespace(type="mps")
    real = divergence._model_device
    divergence._model_device = lambda model: fake_mps
    try:
        read = divergence._last_position_logits(FakeModel(torch.zeros(1, 2, 4, dtype=torch.bfloat16)), {})
    finally:
        divergence._model_device = real
    assert read.device.type == "cpu"
    assert read.dtype == torch.float64


def test_a_reference_device_that_cannot_hold_float64_does_not_pull_the_row_back():
    # The public KL paths pass the model's own device as the reference device, so a row read off MPS would be
    # asked back to MPS after the conversion (issue #204, PR #212 review round 2). The comparison keeps the side
    # that can hold the width, so the reference name does not move the row back onto a device that cannot.
    from ablator.evaluate import divergence

    read = divergence._last_position_logits(FakeModel(torch.zeros(1, 2, 4, dtype=torch.bfloat16)), {},
                                            ref_device=SimpleNamespace(type="mps"))
    assert read.device.type == "cpu"
    assert read.dtype == torch.float64
    # A reference device that can hold float64 keeps the device the run named.
    read_back = divergence._last_position_logits(FakeModel(torch.zeros(1, 2, 4, dtype=torch.bfloat16)), {},
                                                  ref_device=torch.device("cpu"))
    assert read_back.device.type == "cpu"
    assert read_back.dtype == torch.float64


def test_the_float64_computation_keeps_a_row_that_float32_rounds_to_zero():
    # At 1e8 the spacing a float32 row can keep is 8, so the two rows are one row on float32 storage: a KL read
    # on the rounded storage answers zero. The float64 row keeps the difference, and the sum reads it. A
    # difference the size of the rounding step at 1.0 would be quadratic in the KL and land inside the
    # cancellation noise of the sum, so the test reads the row where the difference is large enough to keep.
    x = torch.tensor([[1e8, 1e8, 1e8]], dtype=torch.float64)
    y = torch.tensor([[1e8 + 3, 1e8, 1e8]], dtype=torch.float64)
    assert float(_kl(x.float(), y.float())[0]) == 0.0
    assert float(_kl(x, y)[0]) > 0.0
