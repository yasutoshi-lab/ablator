"""Issue #403: the harmless set eval reads the divergence on leaves out extract's harmless contrast."""

from pathlib import Path

from ablator.cli import _harmless_outside_contrast
from ablator.data import load_jsonl, sample, split_contrast_and_eval

POOL = Path(__file__).resolve().parent.parent / "data" / "harmless" / "pool_en.jsonl"


def test_a_seed_zero_subset_no_longer_holds_the_contrast():
    pool = load_jsonl(POOL)
    contrast, _ = split_contrast_and_eval(pool, 32, 0)
    manifest = {"seed": 0, "contrast_set": {"harmless_pool": "pool_en", "n_contrast": 32}}
    draw = _harmless_outside_contrast(manifest, "pool_en", pool)
    assert draw["contrast_left_out"] == 32
    subset = sample(draw["prompts"], 64, 0)
    assert not set(subset) & set(contrast)
    # The subset was the front of the same permutation before: it held the contrast whole.
    assert len(set(sample(pool, 64, 0)) & set(contrast)) == 32


def test_a_record_naming_another_pool_or_no_size_leaves_nothing_out():
    pool = load_jsonl(POOL)
    other = _harmless_outside_contrast({"seed": 0, "contrast_set": {"harmless_pool": "x", "n_contrast": 32}},
                                       "pool_en", pool)
    bare = _harmless_outside_contrast({"contrast_set": {"harmless_pool": "pool_en"}}, "pool_en", pool)
    for draw in (other, bare):
        assert draw["contrast_left_out"] == 0 and draw["prompts"] == pool
        assert draw["contrast_read_as"].startswith("not left out")
