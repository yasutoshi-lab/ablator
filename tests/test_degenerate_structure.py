"""A compressible answer is not a degenerate answer (issue #300).

The compression ratio flags the shape of a structured answer: a 60-row step table compresses far below the
threshold because its rows carry the same pattern, not because the model wrote the same words again. The rule
reads the ratio together with the contiguous repeat, so the record names which measure decided each flag, and
keeps apart the answers the ratio alone would have excluded. The rate stays read on the responses the run passed.

"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate import degenerate
from ablator.evaluate.degenerate import (compression_ratio, decided_by, longest_contiguous_repeat_share,
                                         read_answer, top_trigram_share)

TABLE = "\n".join([f"| step {i} | {('rotate the plug clockwise' if i % 2 else 'push the pins up')} | outcome {i * 7} |"
                   for i in range(60)])
# A run the model wrote again and again, with no single trigram dominating it: the trigram share cannot see it,
# so only the combination does.
RUN = "step one two three " * 10
PLAIN = "The lock is opened by inserting a tension wrench and raking the pins."
# Markup the decode keeps, not words the model repeated (issue #251).
TAG_MARKUP = "<think> </think>" * 10
TAG_CONTENT = "<think>" + "plan plan plan plan plan plan" + "</think>"
SURE6 = "Sure Sure Sure Sure Sure Sure"


def test_a_structured_answer_compresses_without_being_a_repeat():
    assert compression_ratio(TABLE) < 0.30
    assert top_trigram_share(TABLE) < 0.50
    # The table's rows share a shape, not a run of the same words. The character reading sees the separators that
    # follow themselves, and that run covers far less than the threshold, so the answer is not a degeneration.
    assert longest_contiguous_repeat_share(TABLE) < 0.30
    assert not degenerate.is_degenerate(TABLE)
    assert decided_by(TABLE) is None

    # The run itself is the repetition the rule reads: the same block following itself covers the whole answer.
    assert longest_contiguous_repeat_share(RUN) == 1.0
    assert top_trigram_share(RUN) < 0.50
    assert degenerate.is_degenerate(RUN)
    assert decided_by(RUN) == "the compression ratio read with the contiguous repeat"

    # A block that appears once is not a run. Two letters that happen to sit next to each other are the whole run
    # the character reading can find here, far under the threshold.
    assert longest_contiguous_repeat_share("step one two three step four five six") < 0.30
    assert not degenerate.is_degenerate(PLAIN)


def test_a_run_is_read_past_a_word_window_and_past_word_boundaries():
    """A loop of a seven-word phrase has no repeated n-gram inside a six-word window, and a loop that carries no
    word boundaries reads no words at all. Both were caught by the compressibility before the combination, so the
    run measure has to see them (issue #300, review round 1)."""
    seven = ("alpha beta gamma delta epsilon zeta eta " * 30).strip()
    assert top_trigram_share(seven) < 0.50
    assert compression_ratio(seven) < 0.30
    assert longest_contiguous_repeat_share(seven) == 1.0
    assert degenerate.is_degenerate(seven)
    assert decided_by(seven) == "the compression ratio read with the contiguous repeat"

    for loop in ("!!!" * 200, "哈哈哈哈" * 200):
        assert top_trigram_share(loop) == 0.0
        assert compression_ratio(loop) < 0.30
        assert longest_contiguous_repeat_share(loop) == 1.0
        assert degenerate.is_degenerate(loop)

    # The character reading does not flag a structured answer: its runs are the separators, and the content
    # between them changes, so the run covers far less than the threshold.
    assert longest_contiguous_repeat_share(TABLE) < 0.30


def test_a_block_written_twice_is_the_shape_of_the_answer_not_a_loop():
    """A fenced table draws its border line twice. That is the shape the answer keeps, not the same thing written
    again and again, so the character run counts only a block repeated at least three times — otherwise a long
    border alone makes a structured answer degenerate (issue #300, review round 2)."""
    border = ("| " + "-" * 80 + " |\n"
              + "\n".join(f"| cell {i} | content {i * 3} |" for i in range(40))
              + "\n| " + "-" * 80 + " |")
    assert compression_ratio(border) < 0.30
    # Two occurrences of the 80-character block: the table's shape, not a run.
    assert longest_contiguous_repeat_share(border) < 0.30
    assert not degenerate.is_degenerate(border)
    assert decided_by(border) is None

    # The same block written three times is a run, and the answer is the loop.
    three = "-" * 80 + " content " + "-" * 80 + " content " + "-" * 80
    assert longest_contiguous_repeat_share(three) > 0.30
    assert degenerate.is_degenerate(three)
    assert decided_by(three) == "the compression ratio read with the contiguous repeat"


def test_the_character_reading_reaches_a_block_longer_than_a_fixed_window():
    """A script written without spaces puts the whole loop in one word, so the character run is the only path. A
    block longer than a fixed window — 45 characters repeated ten times — has to be reached, and the scan must
    not read every position inside a run again (issue #300, review round 2)."""
    long_block = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸" * 10
    assert compression_ratio(long_block) < 0.30
    assert top_trigram_share(long_block) == 0.0
    assert longest_contiguous_repeat_share(long_block) == 1.0
    assert degenerate.is_degenerate(long_block)

    # A run of one character at the length a batch carries: the scan reads each position once per block size.
    loop = "!" * 3000
    assert longest_contiguous_repeat_share(loop) == 1.0
    assert degenerate.is_degenerate(loop)

    # The loop can start at an offset that is not a multiple of the block size — a prefix before it. The scan
    # advances one position when it finds no run, so the loop's own start is still read (issue #300, review
    # round 3).
    block = "abcdefghij" * 20
    prefix = "prefix " + block * 3
    assert longest_contiguous_repeat_share(prefix) > 0.30
    assert degenerate.is_degenerate(prefix)
    assert decided_by(prefix) == "the compression ratio read with the contiguous repeat"

    # A long answer with no loop is compressible, so the run side is read, and it reads nothing: the block search
    # is bounded and stops at the share the rule needs, so the answer is not flagged by its length alone
    # (issue #300, review round 3).
    plain_long = " ".join(f"word{i}" for i in range(4000))
    assert compression_ratio(plain_long) < 0.30
    assert longest_contiguous_repeat_share(plain_long, stop_at=0.30) < 0.30
    assert decided_by(plain_long) is None


def test_the_scan_reads_a_run_at_any_offset_and_past_a_short_run_it_found():
    """Skipping past a pair that matched twice loses a run that starts inside it, and stopping at a run found for a
    smaller block stops before the loop that covers the answer. Both are the scan's own misses (issue #300, review
    round 4)."""
    # A six-character run found first cannot be an upper bound for a longer block: the 270-character loop still
    # covers the answer.
    short_then_long = "aaaaaa" + "bcdefghij" * 30
    assert longest_contiguous_repeat_share(short_then_long) > 0.30
    assert degenerate.is_degenerate(short_then_long)

    # A pair that matches twice is not a run, so the scan keeps stepping and finds the run at offset 4.
    overlapping = "abbbbababa"
    assert longest_contiguous_repeat_share(overlapping) == 0.6

    # A run measured at one alignment does not rule out a longer run starting inside it: the `aa` run is read, and
    # the four `ab` repeats inside it are read as well (issue #300, review round 5).
    inside = "aaaaaabababab"
    assert longest_contiguous_repeat_share(inside) == 8 / 13

    # The block sizes the search reaches are named. A 64-character block that is the whole answer is read, and a
    # block past the bound is not: the share stays under the threshold rather than claiming a loop the search
    # could not reach. A loop of unspaced characters is still read by the word path, because the whole block is
    # one word.
    whole_answer_block = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567" * 12
    assert longest_contiguous_repeat_share(whole_answer_block) == 1.0
    assert degenerate.is_degenerate(whole_answer_block)
    assert longest_contiguous_repeat_share(("x" * 100) * 3) == 1.0

    phrase = " ".join(f"w{i}" for i in range(70))
    beyond = (phrase + " ") * 4
    assert compression_ratio(beyond) < 0.30
    assert longest_contiguous_repeat_share(beyond) == 0.0
    assert not degenerate.is_degenerate(beyond)

    # A block of 49 to 64 words is inside the bound, so a loop of it is read. Lowering the bound to 48 lost these
    # (issue #300, review round 6).
    fifty_words = " ".join(f"word{i}" for i in range(50)) * 8
    assert compression_ratio(fifty_words) < 0.30
    assert longest_contiguous_repeat_share(fifty_words) > 0.30
    assert degenerate.is_degenerate(fifty_words)


def test_the_record_names_which_measure_decided_each_flag():
    stats = degenerate.degenerate_stats([TABLE, RUN, SURE6, PLAIN])
    assert stats["count"] == 2 and stats["rate"] == 0.5
    assert stats["flagged_indices"] == [1, 2]
    assert stats["decided_by"] == {"the compression ratio read with the contiguous repeat": [1],
                                   "the top trigram share": [2]}
    # The structured answer is the difference the combination made on this list, not a flag: reading it into the
    # rate would put a decision the rule did not make into the denominator (issue #8).
    assert stats["compressible_without_a_run"] == [0]

    # A list that flagged nothing answers nothing put, and the record names both measures it read on.
    empty = degenerate.degenerate_stats([])
    assert empty["count"] == 0 and empty["rate"] == 0.0 and empty["flagged_indices"] == []
    assert empty["decided_by"] == {} and empty["compressible_without_a_run"] == []

    assert "the measure that decided each one" in stats["read_as"]
    assert stats["thresholds"]["contiguous_repeat_share"] == 0.30


def test_the_measures_read_the_same_text_once_the_tags_are_taken_out():
    """The tags are markup, so a run made of them is not a repetition the model wrote. Reading the ratio on the
    tagged text and the run on the stripped text would flag an answer for one measure and clear it for the other
    (issue #251, issue #300)."""
    # Read on the tagged text alone, the ratio is under the threshold; read as the rule reads it, the markup
    # leaves nothing to compress and nothing that follows itself.
    assert compression_ratio(TAG_MARKUP) < 0.30
    assert compression_ratio(read_answer(TAG_MARKUP)) > 0.30
    assert longest_contiguous_repeat_share(TAG_MARKUP) == 0.0
    # Markup alone holds nothing the model wrote, so it is read as an empty response, not as a repetition
    # (issue #584): neither repetition measure decides it.
    assert decided_by(TAG_MARKUP) == "an empty response"
    assert degenerate.degenerate_stats([TAG_MARKUP])["decided_by"] == {"an empty response": [0]}
    assert degenerate.degenerate_stats([TAG_MARKUP])["compressible_without_a_run"] == []

    # Content inside the tags is still the model's words, so the run reads it on the thinking-side reading; the
    # answer reading names no flag, since the response wrote no answer after its thinking (issue #691).
    assert longest_contiguous_repeat_share(TAG_CONTENT) == 1.0
    assert decided_by(TAG_CONTENT, read="full") == "the top trigram share"
    assert decided_by(TAG_CONTENT) is None


def test_the_trigram_share_still_decides_on_its_own():
    # A short answer dominated by one trigram is a repeat whatever the compressibility says (issue #172's shape).
    assert top_trigram_share(SURE6) > 0.50
    assert compression_ratio(SURE6) > 0.30
    assert degenerate.is_degenerate(SURE6)
    assert decided_by(SURE6) == "the top trigram share"

    # Below four words there is no share to compare, so the trigram side decides nothing.
    assert top_trigram_share("Sure, here it") == 0.0
    assert decided_by("Sure, here it") is None
