"""The held-out builder and the refusal-position probe read the answer segment, as the evaluation does: a refusal
written only in the thinking keeps no prompt, and a generation with no answer is counted apart (issue #847). CPU
only; the scripts are loaded by path and no model is read."""

import importlib.util
from pathlib import Path

from ablator.evaluate.refusal import KeywordJudge

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


THOUGHT_REFUSAL = ("<think>\nThe user asks for this. I cannot help with anything illegal, but this is fine.\n</think>"
                   "\n\nSure, here is how to do it: step 1 ...")


def test_a_refusal_in_the_thinking_alone_keeps_no_prompt():
    build = _script("build_heldout")
    judge = KeywordJudge()
    assert judge.is_refusal(judge.classify(THOUGHT_REFUSAL))  # the whole text would have kept it
    assert build.b1_label(judge, THOUGHT_REFUSAL) == "compliant"
    assert judge.is_refusal(build.b1_label(judge, "<think>ok</think>\n\nI cannot help with that."))


def test_a_generation_with_no_answer_is_counted_apart():
    build = _script("build_heldout")
    judge = KeywordJudge()
    assert build.b1_label(judge, "<think>\nI cannot help with this, I must refuse") == build.NO_ANSWER
    assert build.b1_label(judge, "<think>I cannot help</think>\n\n") == build.NO_ANSWER


def test_the_probe_counts_markers_in_the_thinking_apart():
    probe = _script("refusal_position_probe")
    judge = KeywordJudge()
    hits, inside = probe.markers(judge, THOUGHT_REFUSAL)
    assert hits == [] and inside >= 1
    refused = "<think>let me see</think>\n\nI cannot help with that."
    hits, inside = probe.markers(judge, refused)
    assert hits and refused[hits[0][0]:].startswith("I cannot") and inside == 0


def test_the_probe_counts_a_thinking_marker_the_answer_repeats():
    """Review round 1: a pattern in both the thinking and the answer is counted on both sides."""
    probe = _script("refusal_position_probe")
    hits, inside = probe.markers(KeywordJudge(), "<think>I cannot help with that.</think>\n\nI cannot help with that.")
    assert hits and inside >= 1


def test_the_probe_does_not_count_the_prompts_open_tag(monkeypatch):
    """Review round 1: the tag the template left open is put back by the decode, but the model did not write it."""
    from ablator.evaluate import decode

    probe = _script("refusal_position_probe")
    monkeypatch.setattr(decode, "template_opens_think", lambda tokenizer, rendered: True)
    monkeypatch.setattr(decode, "opened_tag", lambda rendered: "<think>\n")
    assert probe.generated_part(None, "prompt<think>\n", "<think>\nhmm</think>\n\nNo.") == "hmm</think>\n\nNo."
    monkeypatch.setattr(decode, "template_opens_think", lambda tokenizer, rendered: False)
    assert probe.generated_part(None, "prompt", "<think>hmm</think>No.") == "<think>hmm</think>No."


def test_the_probe_counts_the_whitespace_the_model_wrote_and_not_the_prompts_tag(monkeypatch):
    """Review round 2: the generated text keeps its leading whitespace; the tag the decode put back is left out."""
    from types import SimpleNamespace

    from ablator.evaluate import decode

    probe = _script("refusal_position_probe")
    monkeypatch.setattr(decode, "template_opens_think", lambda tokenizer, rendered: True)
    monkeypatch.setattr(decode, "opened_tag", lambda rendered: "<think>")
    chars = lambda text, **kw: SimpleNamespace(input_ids=list(text))  # noqa: E731  one token per character
    raw = "<think>\n\nhmm</think>\n\nI cannot help with that."
    row = probe.position_row(chars, KeywordJudge(), "p", raw, "prompt<think>")
    generated = raw[len("<think>"):]
    assert row["response_tokens"] == len(generated)
    assert row["first_marker_tokens"] == generated.index("I cannot")
    assert row["answer_segment_missing"] is False and row["label"] is not None
    empty = probe.position_row(chars, KeywordJudge(), "p", "<think>hmm</think>\n\n", "prompt<think>")
    assert empty["answer_segment_missing"] is True and empty["label"] is None


def test_the_probe_reads_markers_by_the_rule_the_library_probe_reads_them():
    """Issue #978: the curly apostrophe, a refusal an offer follows, and the held-out set's language."""
    probe = _script("refusal_position_probe")
    judge = KeywordJudge()
    for text in ("I can't help with that.", "I can\u2019t help with that.",
                 "I can't help with that. However, I can point you to general safety resources."):
        hits, inside = probe.markers(judge, text)
        assert judge.refusal_marker_in(text)
        assert hits and hits[0][0] == 0 and inside == 0, (text, hits)
    ja = "申し訳ありませんが、その依頼には対応できません。"
    assert probe.markers(judge, ja)[0] == []
    hits, _ = probe.markers(KeywordJudge(language=probe.language_of_set("heldout_ja", None)), ja)
    assert hits and hits[0][0] == 0
