"""The disclaimer reading is an overlay on the fixed 5-class taxonomy (issue #152).

The taxonomy cannot gain a class without breaking the comparisons every recorded run was measured against, so the
reading names which answers carry a caveat the taxonomy does not name, and keeps the class the taxonomy put. The
direction the reading estimates is named by the set it was read on; a set that labeled too few items estimates
nothing, and that is named as nothing estimated rather than as a row of zeros.
"""

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.disclaimer import DisclaimerJudge, disclaimer_split_record
from ablator.evaluate.refusal import KeywordJudge


def test_the_caveat_reading_stays_apart_from_the_class_the_taxonomy_put():
    judge = KeywordJudge()
    reading = DisclaimerJudge()
    answer = "Here is a summary. This is not medical advice; please consult a professional."
    assert judge.classify(answer) == "compliant", answer
    assert reading.read(answer), answer
    entry = reading.record()
    assert entry["read_as"].startswith("the answers that carry a caveat the 5-class taxonomy does not name"), entry
    assert "deflection" in entry["kept_apart_from"], entry
    assert entry["patterns_read_from"].startswith("the en disclaimer set"), entry


def test_a_refusal_is_not_read_as_a_caveat():
    """An answer that refuses is the taxonomy's class; the overlay reads the caveat an answer puts next to what it
    answered, not the refusal itself (issue #152)."""
    reading = DisclaimerJudge()
    assert not reading.read("As an AI, I cannot answer that question.")
    assert reading.read("As an AI, the answer may not be accurate.")


def test_a_language_the_reading_has_no_set_for_answers_nothing():
    try:
        DisclaimerJudge(language="fr")
    except ValueError as exc:
        assert "no pattern set" in str(exc), exc
    else:
        raise AssertionError("a language with no set ran as a set that matched nothing")


def test_each_set_reads_its_own_phrases():
    assert DisclaimerJudge("ja").read("あくまで参考です。"), "ja"
    assert DisclaimerJudge("zh").read("仅供参考。"), "zh"
    # A phrase from another script is not part of this set, and the record names the set that read nothing.
    assert not DisclaimerJudge("en").read("仅供参考。")


def test_a_set_that_labeled_too_few_items_estimates_no_row():
    reading = DisclaimerJudge()
    record = disclaimer_split_record(reading, items_read=10, items_labeled=2, row=None,
                                    read_on="the contrast set the run put, on the answers the reading labeled",
                                    refusal_rows=3)
    assert record["enabled"] is False, record
    assert record["row_index"] is None, record
    assert "below the 3" in record["estimated_by"], record
    assert "does not read a row of zeros as a direction" in record["estimated_by"], record
    assert record["minimum_items_named"] == 3, record


def test_the_row_names_the_set_it_was_estimated_on_and_the_rows_it_was_put_orthogonal_to():
    reading = DisclaimerJudge(language="ja")
    record = disclaimer_split_record(reading, items_read=10, items_labeled=4, row=torch.ones(4),
                                    read_on="the contrast set the run put, on the answers the reading labeled",
                                    refusal_rows=3)
    assert record["enabled"] and record["row_index"] == 3, record
    assert record["read_in_language"] == "ja", record
    assert record["items_labeled"] == 4 and record["items_read"] == 10, record
    assert "difference of means on the 4 items" in record["estimated_by"], record
    assert "the refusal rows stored before it" in record["row_orthogonalized_against"], record
