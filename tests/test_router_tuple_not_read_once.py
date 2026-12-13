"""A router hook that leaves a tuple answer as the module put it names the module once, not once per forward
(issue #855). CPU only."""

import torch

from ablator.edit.router import router_hook


def test_a_tuple_answer_is_named_once_however_often_the_hook_runs():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    gate = model.layers[0].gate = torch.nn.Linear(4, 3, bias=False)
    handles, not_read = router_hook(model, {"g": {"layer": 0, "hook_rows": torch.randn(3, 4)}}, {"g": gate})
    for _ in range(3):
        gate(torch.randn(2, 4))
    assert not_read == []
    hook = next(iter(gate._forward_hooks.values()))
    x = torch.randn(2, 4)
    for _ in range(3):
        out = (torch.randn(2, 3), torch.zeros(2, 1, dtype=torch.long))
        assert hook(gate, (x,), out) is out
    assert len(not_read) == 1 and not_read[0]["module"] == "g" and not_read[0]["layer"] == 0
    for handle in handles:
        handle.remove()
