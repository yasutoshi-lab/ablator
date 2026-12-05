"""issue #293: the cosine between the top direction and the extracted direction is recorded unsigned.

The top direction's sign is arbitrary, so a top direction that came out pointing the other way is the same line.
The tensors are small and on the CPU; no card is needed."""
import torch

from ablator.extract import delta, lens

HIDDEN = 4
KEY = "model.layers.3.mlp.down_proj.weight"
BASIS = torch.tensor([[0.0, 0.0, 1.0, 0.0]])


def test_a_top_direction_that_came_out_flipped_reads_as_the_same_line(monkeypatch):
    real = lens.top_directions

    def flipped(*a, **k):
        return [{**t, "direction": -t["direction"]} for t in real(*a, **k)]

    inside = torch.zeros(4, 2, dtype=torch.float64)
    inside[2, 0] = 3.0
    rows = {}
    for name, fn in (("as found", real), ("flipped", flipped)):
        monkeypatch.setattr(lens, "top_directions", fn)
        rows[name] = delta.delta_reading(KEY, inside, torch.zeros(4, 2), BASIS, HIDDEN, top_k=2)
    assert rows["as found"]["abs_cosine_with_direction"] == rows["flipped"]["abs_cosine_with_direction"] == 1.0
    assert "unsigned" in rows["flipped"]["abs_cosine_read_as"]
    assert "cosine_with_direction" not in rows["flipped"]
