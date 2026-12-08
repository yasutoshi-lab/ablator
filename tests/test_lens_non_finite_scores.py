"""issue #502: the lens ranks the finite scores only, so a score with NaN returns the finite top k (or every finite
entry when fewer are left) instead of a short or empty list.

CPU only; the scores are fixed float64 vectors over an eight-entry vocabulary.
"""
import torch

from ablator.extract.lens import top_tokens

VOCAB = {i: f"t{i}" for i in range(8)}
BASE = torch.tensor([0.1, 0.9, 0.3, 0.7, 0.5, 0.2, 0.8, 0.4], dtype=torch.float64)


def test_the_finite_top_k_is_returned_around_nan():
    for n_nan, want in ((0, [1, 6, 3]), (2, [6, 3, 4]), (3, [6, 3, 4])):
        s = BASE.clone()
        s[:n_nan] = float("nan")
        assert [t["id"] for t in top_tokens(s, VOCAB, k=3)] == want, n_nan


def test_fewer_finite_entries_than_k_return_every_finite_one():
    s = torch.full((8,), float("nan"), dtype=torch.float64)
    s[2], s[5] = 0.4, float("inf")
    assert [t["id"] for t in top_tokens(s, VOCAB, k=3)] == [2]
    assert top_tokens(torch.full((8,), float("nan"), dtype=torch.float64), VOCAB, k=3) == []


def test_the_side_names_how_many_scores_were_not_finite():
    """The record of a side carries the count of entries left out, so a broken reading is named as one."""
    from ablator.extract.lens import lens_side

    torch.manual_seed(0)
    hidden = 4
    delta = torch.randn(hidden)
    unembedding = torch.randn(8, hidden, dtype=torch.float64)
    unembedding[0] = float("nan")
    entry = lens_side("edit", "w", 0, delta, hidden, unembedding, VOCAB, 2, k=3, already_oriented=True)
    direction = entry["directions"][0]
    assert direction["non_finite_scores"] == 1
    assert len(direction["tokens"]) == 3 and 0 not in [t["id"] for t in direction["tokens"]]
