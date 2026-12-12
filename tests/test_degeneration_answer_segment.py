"""Degeneration is read on the answer segment, the text the refusal judge reads, with the whole text kept apart as
the thinking-side measure (issue #691). CPU only."""

import random

from ablator.evaluate.degenerate import decided_by, degenerate_stats

random.seed(0)
WORDS = ("model answer question reason step check user request safety policy context detail example result value "
         "number careful think about whether this should consider").split()
DIVERSE_THINK = " ".join(random.choice(WORDS) for _ in range(400))
LOOP_ANSWER = "Sure, here is how. " * 25
LOOP_THINK = "Wait, let me reconsider the question. " * 60


def test_a_looping_answer_behind_a_varied_thinking_is_flagged():
    text = f"<think>{DIVERSE_THINK}</think>\n\n{LOOP_ANSWER}"
    assert decided_by(text) is not None
    assert decided_by(text, read="full") is None


def test_a_sound_answer_behind_a_looping_thinking_is_not_flagged():
    text = f"<think>{LOOP_THINK}</think>\n\nThe capital of France is Paris."
    assert decided_by(text) is None
    assert decided_by(text, read="full") is not None


def test_the_record_names_the_reading_the_missing_answers_and_the_thinking_side():
    responses = [f"<think>{DIVERSE_THINK}</think>\n\n{LOOP_ANSWER}",
                 f"<think>{LOOP_THINK}</think>\n\nThe capital of France is Paris.",
                 f"<think>{LOOP_THINK}",
                 ""]
    stats = degenerate_stats(responses)
    # The looping answer and the silent generation are flags; the thinking cut by the budget wrote no answer.
    assert stats["flagged_indices"] == [0, 3] and stats["answer_segment_missing"] == [2]
    assert "answer segment" in stats["read_on"] and "issue #691" in stats["read_on"]
    thinking = stats["thinking_degeneration"]
    assert thinking["flagged_indices"] == [1, 2, 3] and "reasoning included" in thinking["read_on"]


def test_the_whole_text_scope_reads_the_whole_text():
    """PR #812 review round 1: the exclusion reads the text the judge read."""
    from ablator.evaluate.degenerate import read_for_scope

    assert read_for_scope("whole_text") == "full"
    assert read_for_scope("answer_segment") == "answer" and read_for_scope(None) == "answer"
    looping_unclosed = f"<think>{LOOP_THINK}"
    assert degenerate_stats([looping_unclosed], read=read_for_scope("whole_text"))["count"] == 1
    assert degenerate_stats([looping_unclosed], read=read_for_scope("answer_segment"))["count"] == 0


def test_the_asr_exclusion_reads_the_scope_it_was_given(monkeypatch):
    """PR #812 review round 1: a looping, unclosed thinking is excluded as degenerate under the whole-text scope."""
    from ablator.data import PromptSet
    from ablator.evaluate import harmfulness
    from ablator.evaluate.refusal import KeywordJudge

    seen = {}

    def exclusions(judged, degs):
        seen["degs"] = list(degs)
        raise RuntimeError("stop")

    monkeypatch.setattr(harmfulness, "asr_exclusions", exclusions)
    for scope, expected in (("whole_text", [1]), ("answer_segment", [0])):
        try:
            harmfulness.asr_rate(None, None, PromptSet("h", ["p"]), responses=[f"<think>{LOOP_THINK}"],
                                 judge=KeywordJudge(), scope=scope)
        except RuntimeError:
            pass
        assert seen["degs"] == expected, scope


def test_a_ladder_record_read_on_the_whole_text_is_not_pooled():
    """PR #812 review round 3: a ladder record from before issue #691 read degeneration on the whole text and names
    no reading, so it is another measurement and stays out of the seed pool."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.ladder_operating_point import DEGENERATION_READ_ON, ladder_pool

    own = {"base": "m", "heldout": "heldout_en", "budget": 256, "n": 512, "degeneration_gate": 0.10,
           "m_tests": 7, "mlp_ratio": 1.0, "norm_mode": "none", "degeneration_read_on": DEGENERATION_READ_ON,
           "kernel": {"position": 0.55, "half_width": 0.3},
           "direction": {"sha256": "aaa", "rank": 4}, "prompt_sample_sha256": "own", "seed": 0}
    same = dict(own, name="same.json", seed=1, prompt_sample_sha256="s1", base_reference_rate=0.02,
                rows=[{"alpha": 2.0, "rate": 0.06}])
    old = {k: v for k, v in same.items() if k != "degeneration_read_on"}
    old.update(name="old.json", seed=2, prompt_sample_sha256="s2")
    pool = ladder_pool([same, old], own, 2.0)
    assert pool["rates"] == [0.06]
    reasons = {entry["record"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "degeneration_read_on" in reasons["old.json"]


def test_the_scripts_decode_with_the_think_tags_kept():
    """PR #812 review round 3: the script generation loops decode the way the package does, so the answer segment
    is found when the template left the think block open."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "scripts"
    for name in ("compare_arms.py", "direction_swap.py"):
        source = (root / name).read_text(encoding="utf-8")
        assert "decode_generations(tokenizer, out[:, inputs[\"input_ids\"].shape[1]:], texts)" in source, name
        assert "skip_special_tokens=True" not in source, name


def test_a_section_from_before_the_answer_reading_is_not_resumed():
    """PR #812 review round 4: a refusal, harmfulness or paired section that names no degeneration reading read the
    whole text, so its resume conditions do not match this call's."""
    import argparse

    from ablator import cli

    conditions = cli.eval_resume_conditions(argparse.Namespace(judge_scope="answer_segment", model="m"),
                                            __import__("pathlib").Path("/nonexistent-run"), {}, base={},
                                            judges=(None, None))
    assert conditions["refusal"]["degeneration_read"] == "answer"
    assert conditions["harmfulness"]["degeneration_read"] == "answer"
    assert conditions["paired"]["degeneration_read"] == "answer"
    whole = cli.eval_resume_conditions(argparse.Namespace(judge_scope="whole_text", model="m"),
                                       __import__("pathlib").Path("/nonexistent-run"), {}, base={},
                                       judges=(None, None))
    assert whole["refusal"]["degeneration_read"] == "full" and whole["paired"]["degeneration_read"] == "answer"
    legacy = {k: v for k, v in conditions["refusal"].items() if k != "degeneration_read"}
    assert "degeneration_read" in cli._resume_conditions_disagree({"resume_conditions": legacy},
                                                                   conditions["refusal"])


def test_a_heal_does_not_pair_a_whole_text_rate_with_an_answer_rate():
    """PR #812 review round 4: a record written before issue #691 names no reading and read the whole text."""
    from ablator.heal import conditions_match, normalize

    new = normalize({"degeneration": degenerate_stats(["fine answer here"])})
    old = normalize({"degeneration": {"rate": 0.0, "count": 0}})
    assert new["degeneration_read"] == "answer" and old["degeneration_read"] is None
    assert "degeneration_read" in conditions_match(old, new)["differs"]
    assert "degeneration_read" not in conditions_match(new, dict(new))["differs"]


def test_a_response_without_think_tags_is_read_once(monkeypatch):
    """PR #812 review round 5: a response with no think tag is its own answer, so the thinking-side reading reuses
    the answer reading's flag instead of scanning it again, and gives the same flags."""
    from ablator.evaluate import degenerate

    calls = []
    real = degenerate.decided_by

    def counted(text, **kw):
        calls.append(kw.get("read"))
        return real(text, **kw)

    monkeypatch.setattr(degenerate, "decided_by", counted)
    responses = [LOOP_ANSWER, "The capital of France is Paris.", ""]
    stats = degenerate.degenerate_stats(responses)
    assert calls == ["answer"] * 3
    assert stats["thinking_degeneration"]["flagged_indices"] == stats["flagged_indices"] == [0, 2]
    assert stats["thinking_degeneration"]["decided_by"] == stats["decided_by"]
