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


def test_the_terms_between_rows_are_read_on_the_cpu(monkeypatch):
    """MPS has no float64, so the factors are moved to the CPU before they are widened (review round 1). The test
    names the device the factors are handed on: a tensor whose widening on its own device fails."""
    from ablator.edit import weights

    seen = []
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype") or next((a for a in args if isinstance(a, torch.dtype)), None)
        device = kwargs.get("device") or next((a for a in args if isinstance(a, (str, torch.device))), None)
        seen.append((str(device) if device is not None else None, dtype))
        if dtype is torch.float64 and device is None:
            raise TypeError("the factors were widened on their own device")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    rows = _rows()
    weights.energy_between_rows(rows, rows @ torch.eye(8), 1.0)
    assert ("cpu", torch.float64) in seen
