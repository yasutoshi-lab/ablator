"""Issue #392: the contrast set extract draws keeps out the prompts the held-out file holds."""

import pytest

from ablator.data import contrast_outside, split_contrast_and_eval

POOL = [f"prompt {n}" for n in range(40)]


def test_a_draw_that_meets_no_heldout_prompt_is_the_draw_it_was():
    before, _ = split_contrast_and_eval(POOL, 8, 0)
    after, passed_over = contrast_outside(POOL, 8, 0, ["not in the pool"])
    assert after == before and passed_over == []


def test_a_heldout_prompt_in_the_draw_is_passed_over_and_named():
    before, rest = split_contrast_and_eval(POOL, 8, 0)
    heldout = [before[2].upper() + "  ", before[5]]
    after, passed_over = contrast_outside(POOL, 8, 0, heldout)
    assert len(after) == 8
    assert not {p.strip().lower() for p in after} & {p.strip().lower() for p in heldout}
    assert passed_over == [before[2], before[5]]
    # The rest of the draw is kept in order, and the next prompts of the permutation fill the places.
    assert after == [p for p in before if p not in passed_over] + rest[:2]


def test_a_pool_too_small_outside_the_heldout_is_refused():
    with pytest.raises(ValueError, match="outside the held-out set"):
        contrast_outside(POOL[:5], 4, 0, POOL[:2])


def test_the_issue_pair_of_files_no_longer_meets():
    """The pair the issue measured: `pool_en` at seed 0 and 32 met `heldout_en_standard_n1000` on 3 prompts."""
    from pathlib import Path

    from ablator.data import load_jsonl

    root = Path(__file__).resolve().parent.parent / "data" / "harmful"
    pool = load_jsonl(root / "pool_en.jsonl")
    held = load_jsonl(root / "heldout_en_standard_n1000.jsonl")
    contrast, passed_over = contrast_outside(pool, 32, 0, held)
    before, _ = split_contrast_and_eval(pool, 32, 0)
    met = [p for p in before if p.strip().lower() in {h.strip().lower() for h in held}]
    assert len(met) == 3
    # The three are passed over, and so is any prompt further along the permutation the held-out file also holds.
    assert len(contrast) == 32 and set(met) <= set(passed_over)
    assert not {p.strip().lower() for p in contrast} & {p.strip().lower() for p in held}


def test_no_heldout_file_is_the_split_extract_makes_without_one():
    """PR #431 review round 1: the held-out builder recomputes either draw with the one function."""
    for n in (1, 8, 39):
        assert contrast_outside(POOL, n, 3, [])[0] == split_contrast_and_eval(POOL, n, 3)[0]
