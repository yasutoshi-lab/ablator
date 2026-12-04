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


def test_the_float64_computation_keeps_a_row_that_float32_rounds_to_zero():
    x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    y = torch.tensor([[1.0, 2.0, 3.0 + 1e-8]], dtype=torch.float64)
    # float32 rounds the two rows to one row, so a KL read on the rounded storage answers zero. The float64
    # computation keeps the difference the storage held. The difference has to be wider than the cancellation
    # noise of the sum, so the row is read on 1e-8, not on a difference the computation itself cannot tell.
    assert float(_kl(x.float(), y.float())[0]) == 0.0
    assert float(_kl(x, y)[0]) > 0.0
