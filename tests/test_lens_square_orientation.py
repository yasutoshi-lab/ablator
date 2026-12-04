"""A square projection is read on its residual axis, which its name decides (issue #276).

A projection that reads from the residual stream stores the residual axis on dim 1, so a square `q_proj` read by
shape alone is read on its head axis, and the lens ranks the vocabulary with a direction the residual stream never
carries. The tests run on a 4-wide CPU tensor, so they need no card and no model (issue #94).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.extract import lens

HIDDEN = 4
VOCAB = {i: f"t{i}" for i in range(HIDDEN)}
UNEMBEDDING = torch.eye(HIDDEN, dtype=torch.float64)
READER = "model.layers.3.self_attn.q_proj.weight"
WRITER = "model.layers.3.self_attn.o_proj.weight"
UNNAMED = "model.layers.3.mixer.weight"
# A delta stored (out, in) whose residual side is the in axis: every row reads the residual stream along e2, so
# the residual direction is e2, and the head axis carries e0.
STORED = torch.outer(torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 1.0, 0.0])).double()


def _top(entry: dict) -> torch.Tensor:
    return torch.tensor(entry["directions"][0]["direction"], dtype=torch.float64)


def test_a_square_reader_is_read_on_its_residual_axis():
    entry = lens.lens_side("reference", READER, 3, STORED, HIDDEN, UNEMBEDDING, VOCAB, 8, k=2)
    assert lens.same_line(_top(entry), torch.tensor([0.0, 0.0, 1.0, 0.0]).double())
    assert "reads from the residual stream" in entry["orientation_read_as"]
    # A projection that writes to the residual stream keeps it on dim 0.
    writer = lens.lens_side("reference", WRITER, 3, STORED, HIDDEN, UNEMBEDDING, VOCAB, 8, k=2)
    assert lens.same_line(_top(writer), torch.tensor([1.0, 0.0, 0.0, 0.0]).double())


def test_a_square_tensor_whose_name_says_neither_axis_is_not_read():
    entry = lens.lens_side("reference", UNNAMED, 3, STORED, HIDDEN, UNEMBEDDING, VOCAB, 8, k=2)
    assert entry["status"] == "cannot be oriented on the residual axis" and not entry["directions"]
    assert lens.oriented(STORED, HIDDEN) is None
    assert lens.removal_delta(STORED, torch.tensor([0.0, 0.0, 1.0, 0.0]), 1.0, HIDDEN) is None


def test_the_edit_on_a_square_reader_projects_its_residual_axis():
    base = torch.eye(HIDDEN, dtype=torch.float64) + STORED
    direction = torch.tensor([0.0, 0.0, 1.0, 0.0]).double()
    delta = lens.removal_delta(base, direction, 1.0, HIDDEN, name=READER)
    # The delta is returned with the residual axis as dim 0: the edit took out the residual component e2 every
    # row reads, so the change lies on row e2 of the oriented tensor.
    assert torch.allclose(delta, -torch.outer(direction, base.mT[2]), atol=1e-12)
    own = lens.lens_side("own", READER, 3, delta, HIDDEN, UNEMBEDDING, VOCAB, 8, k=2, already_oriented=True)
    assert lens.same_line(_top(own), direction)
