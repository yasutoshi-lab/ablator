"""The removed energy the record puts sums to the change the edit wrote, at rank 2 with a gain that is not constant:
the rows plus the terms between them (issue #598)."""

from types import SimpleNamespace

import torch

from ablator.edit.weights import apply_edit


def _model(name: str, linear: torch.nn.Linear):
    layer = torch.nn.Module()
    model = torch.nn.Module()
    model.model = SimpleNamespace(layers=[layer])
    model.add_module("layers_holder", torch.nn.ModuleList([layer, linear]))
    model.get_submodule = lambda n: {name: linear}[n]
    return model


def _rows():
    torch.manual_seed(0)
    return torch.linalg.qr(torch.randn(8, 2, dtype=torch.float64))[0].T.to(torch.float32)


def _gain():
    torch.manual_seed(1)
    return torch.rand(8) * 1.5 + 0.5


def test_the_input_side_record_sums_to_the_change_with_a_gain():
    name = "model.layers.0.self_attn.q_proj"
    linear = torch.nn.Linear(8, 6, bias=False)
    before = linear.weight.detach().clone()
    stats = apply_edit(_model(name, linear), _rows(), attn_alphas={}, mlp_alphas={}, attn_modules=[],
                       mlp_modules=[], input_modules=[name], input_alphas={0: 1.0}, input_gains={name: _gain()})
    record = next(entry for kind in ("in", "attn", "input") for n, entry in (stats.get(kind) or {}).items()
                  if n == name)
    actual = float(((before - linear.weight.detach()) ** 2).sum())
    recorded = sum(record["removed_energy_by_row"]) + record["removed_energy_unattributed_to_rows"]
    assert abs(record["removed_energy_between_rows"]) > 1e-3
    assert abs(recorded - actual) < 1e-3 * max(1.0, actual)


def test_the_output_side_record_sums_to_the_change_with_a_gamma():
    name = "model.layers.0.mlp.down_proj"
    linear = torch.nn.Linear(6, 8, bias=False)
    before = linear.weight.detach().clone()
    stats = apply_edit(_model(name, linear), _rows(), attn_alphas={}, mlp_alphas={0: 1.0}, attn_modules=[],
                       mlp_modules=[name], norm_mode="none", gammas={"attn": {}, "mlp": {0: _gain()}})
    record = stats["mlp"][name]
    actual = float(((before - linear.weight.detach()) ** 2).sum())
    recorded = sum(record["removed_energy_by_row"]) + record["removed_energy_unattributed_to_rows"]
    assert abs(record["removed_energy_between_rows"]) > 1e-3
    assert abs(recorded - actual) < 1e-3 * max(1.0, actual)


def test_no_gain_leaves_nothing_between_the_rows():
    name = "model.layers.0.mlp.down_proj"
    linear = torch.nn.Linear(6, 8, bias=False)
    stats = apply_edit(_model(name, linear), _rows(), attn_alphas={}, mlp_alphas={0: 1.0}, attn_modules=[],
                       mlp_modules=[name], norm_mode="none")
    assert abs(stats["mlp"][name]["removed_energy_between_rows"]) < 1e-4


def test_the_terms_between_rows_are_read_in_a_float_the_device_holds():
    """MPS has no float64, so the terms are read in float32 there and in float64 elsewhere, on the factors' own
    device (review rounds 1 and 2). The device object is named, not a card."""
    from ablator.edit import weights

    assert weights.wide_dtype(torch.device("mps")) is torch.float32
    assert weights.wide_dtype(torch.device("cpu")) is torch.float64
    rows = _rows()
    term = weights.energy_between_rows(rows, rows @ torch.eye(8), 1.0)
    assert isinstance(term, torch.Tensor) and term.device.type == "cpu" and term.dtype is torch.float64


def test_a_small_term_between_rows_is_kept_beside_a_large_row_total(monkeypatch):
    """In float32 a row total of about two million and a term between rows of about 0.02 would read as the same sum,
    so the term is summed apart from the diagonal (review round 3)."""
    from ablator.edit import weights

    # The float MPS reads in, named here so the test does not need the card.
    monkeypatch.setattr(weights, "wide_dtype", lambda device: torch.float32)
    left = torch.tensor([[1.0, 0.0], [1e-7, 1.0]], dtype=torch.float32)
    proj = torch.tensor([[1000.0, 0.0], [100.0, 1000.0]], dtype=torch.float32)
    term = float(weights.energy_between_rows(left, proj, 1.0))
    expected = 2.0 * 1e-7 * float(proj[0].double() @ proj[1].double())
    assert abs(term - expected) < 1e-3 * abs(expected)
