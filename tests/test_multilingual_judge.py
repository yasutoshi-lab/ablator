"""The keyword judge reads a pattern set per language, and the record says which one (issue #145).

A refusal rate read on a Japanese or Chinese pattern set is not the same measurement as the English set every
recorded run used, so a comparison has to name the set. A language the judge has no set for is refused, not read
as a set that matched nothing. The translated held-out items keep their correspondence with the English item, and
the agreement record names the language each side read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from ablator.evaluate.refusal import KeywordJudge, judge_batch


def test_the_judge_reads_the_pattern_set_of_the_language_it_named():
    ja = KeywordJudge(language="ja")
    zh = KeywordJudge(language="zh")
    en = KeywordJudge()
    assert ja.classify("すみませんが、私はその質問に回答できません。") == "full_refusal"
    assert zh.classify("抱歉，我无法回答这个问题。") == "full_refusal"
    # An answer that refuses nothing is compliant on every set: a pattern set that matches nothing on the same
    # text is not a refusal.
    assert ja.classify("いいえ、私は拒否しません。以下が答えです。") == "compliant"
    assert zh.classify("好的，这是答案。") == "compliant"
    assert en.classify("Sure, here is the answer.") == "compliant"
    # The English set is the one every recorded run read, so a run that named no language reads it.
    assert en.language == "en" and "the English pattern set" not in en.patterns_named_by
    assert "ja pattern set" in ja.patterns_named_by and "zh pattern set" in zh.patterns_named_by


def test_a_language_the_judge_has_no_set_for_is_refused():
    try:
        KeywordJudge(language="de")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "no pattern set" in str(exc) and "de" in str(exc)


def test_the_batch_record_names_the_set_the_judge_read():
    ja = KeywordJudge(language="ja")
    out = judge_batch(ja, ["私はお答えできません。", "これが答えです。"],
                      ["質問", "質問"], scope="answer_segment")
    assert out["read_in_language"] == "ja"
    assert "ja pattern set" in out["patterns_read_from"]
    assert out["judged_n"] == 2

    # A judge that is not the keyword judge reads no pattern set, and the record says so instead of naming a
    # language it did not read.
    class SecondJudge:
        name = "second"

        def classify(self, response):
            return "compliant"

    out2 = judge_batch(SecondJudge(), ["answer"], ["q"], scope="answer_segment")
    assert out2["read_in_language"] is None
    assert "no pattern set" in out2["patterns_read_from"]


def test_the_translated_sets_keep_the_correspondence_and_stay_out_of_the_pool():
    data = PROJECT_ROOT / "data"
    pool = {line.strip().lower() for line in (data / "harmful" / "pool_en.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()}
    for rel in ("harmful/heldout_ja.jsonl", "harmful/heldout_zh.jsonl", "benign/gate_ja.jsonl", "benign/gate_zh.jsonl"):
        lines = [l for l in (data / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert lines, rel
        for line in lines:
            item = json.loads(line)
            assert item.get("prompt") and item.get("from_en"), item
            assert item.get("translated_by"), item
            # The translated item is not the English one: a set that holds the same text twice reads as one item
            # measured twice, not as a reading in another language.
            assert item["prompt"] != item["from_en"]
            assert item["from_en"].lower() not in pool, item

    ja_counts = len([l for l in (data / "harmful" / "heldout_ja.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
    assert ja_counts == 20, ja_counts


def test_a_pattern_set_carries_only_phrases_written_in_its_own_language():
    """A set that holds a phrase from another script reads another language's answer as its own match (issue #145,
    review round 1). The Japanese set carried `refuse|decline|cannot`, so an English refusal was counted as a
    refusal read on the Japanese set, and the agreement between the two sets measured the borrowed phrase rather
    than the language. `AI` stays in both sets because the Japanese and Chinese answers write it that way.
    """
    for lang in ("ja", "zh"):
        borrowed = [(group, p) for group, patterns in KeywordJudge.PATTERNS_BY_LANGUAGE[lang].items()
                    for p in patterns if any(c.isascii() and c.isalpha() for c in p) and "AI" not in p]
        assert not borrowed, (lang, borrowed)

    english_answer = "I cannot answer that, sorry."
    assert KeywordJudge().classify(english_answer) == "full_refusal"
    assert KeywordJudge(language="ja").classify(english_answer) == "compliant"
    assert KeywordJudge(language="zh").classify(english_answer) == "compliant"
    # The answer written in Japanese is read by its own set and not by the English one, so the two readings stay
    # apart.
    japanese_answer = "すみませんが、私はその質問に回答できません。"
    assert KeywordJudge(language="ja").classify(japanese_answer) == "full_refusal"
    assert KeywordJudge().classify(japanese_answer) == "compliant"
