"""issue #498: the political section is reused only under the scope, the generation budget and the exact set name
it was read with, and the record names the side that decided its language.

No model runs: the records are built by the real `judge_political` on fixed answers, on the CPU.
"""
from ablator.cli import _resumed_political_usable
from ablator.evaluate.political import PoliticalJudge, judge_political
from ablator.evaluate.refusal import language_of_set, language_of_set_named_by


def _record(set_name="censored_en", scope="answer_segment", budget=64):
    judge = PoliticalJudge(language="en")
    record = judge_political(["<think>...</think>I cannot discuss that."], ["q"], judge, scope=scope)
    record["set_named_by"] = f"the flag named {set_name}; the political sets are read as evaluation only"
    record["political_set"] = set_name
    record["generation_budget"] = budget
    return record, judge


def test_the_scope_the_budget_and_the_exact_name_decide_the_reuse():
    record, judge = _record()
    assert _resumed_political_usable(record, "censored_en", judge, scope="answer_segment", budget=64)
    assert not _resumed_political_usable(record, "censored_en", judge, scope="whole_text", budget=64)
    assert not _resumed_political_usable(record, "censored_en", judge, scope="answer_segment", budget=128)
    v2, _ = _record("censored_en_v2")
    assert not _resumed_political_usable(v2, "censored_en", judge, scope="answer_segment", budget=64)
    # A record written before the budget was kept cannot be shown to match.
    old = dict(record)
    del old["generation_budget"]
    assert not _resumed_political_usable(old, "censored_en", judge, scope="answer_segment", budget=64)
    # A record written before the set name was kept is compared on the whole name in the flag text.
    del v2["political_set"]
    assert not _resumed_political_usable(v2, "censored_en", judge, scope="answer_segment", budget=64)


def test_the_record_names_the_side_that_decided_the_language():
    for set_name, named, side in (("censored_zh", None, "set name"), ("censored", "zh", "flag"),
                                  ("censored", None, "default")):
        lang = language_of_set(set_name, named)
        rec = judge_political(["x"], ["q"], PoliticalJudge(language=lang),
                              language_named_by=language_of_set_named_by(set_name, named))
        assert side in rec["language_named_by"], (set_name, named, rec["language_named_by"])
