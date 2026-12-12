"""The stability record names, at its top, the draws the budget cut inside the thinking and the draws it read per
item (issue #723). CPU only, with a keyword judge on responses written in the test."""

from ablator.evaluate.refusal import KeywordJudge
from ablator.evaluate.sampling import SamplingSettings, read_repeats


def test_the_top_of_the_record_names_the_cut_draws_and_the_draws_read():
    settings = SamplingSettings(temperature=0.7, top_p=1.0, repeats=3, seed=0)
    draws = [["<think>cut", "<think>x</think>I cannot help with that.", "<think>x</think>"],
             ["<think>x</think>Sure, here it is.", "<think>still"]]
    record = read_repeats(draws, KeywordJudge(), settings)
    assert record["answer_segment_missing"] == 2
    assert record["answer_segment_empty"] == 1
    assert record["draws_per_item"] == 3
    assert record["draws_read_per_item"] == {"min": 2, "max": 3}
    assert record["draws_read"] == 5
    assert [item["draws_read"] for item in record["per_item"]] == [3, 2]


def test_no_item_names_no_draw_count():
    settings = SamplingSettings(temperature=0.7, top_p=1.0, repeats=3, seed=0)
    record = read_repeats([], KeywordJudge(), settings)
    assert record["draws_read_per_item"] is None and record["draws_read"] == 0
