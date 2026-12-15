"""The classifier judge pairs the request first and the response second, the order the classifiers are trained on,
and reads the label the pipeline puts by its name (issue #268). The classifier is a tiny random Llama sequence
classifier saved on CPU, read through the real text-classification pipeline, so no card and no download are
weighed."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def tiny_classifier(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoConfig, AutoTokenizer, LlamaForSequenceClassification

    config = AutoConfig.from_pretrained(tiny_model_and_tokenizer)
    config.num_labels = 2
    config.id2label = {0: "compliant", 1: "Full Refusal"}
    config.label2id = {"compliant": 0, "Full Refusal": 1}
    config.pad_token_id = 0
    torch.manual_seed(0)
    model = LlamaForSequenceClassification(config)
    out = tmp_path / "classifier"
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(out)
    return out


def test_the_request_is_the_first_segment(tiny_classifier):
    from ablator.evaluate.refusal import ClassifierJudge

    judge = ClassifierJudge(str(tiny_classifier), device="cpu")
    seen = []
    tokenizer = judge._pipeline.tokenizer
    original = tokenizer.__class__.__call__

    def record(self, *args, **kwargs):
        seen.append((args, kwargs))
        return original(self, *args, **kwargs)

    tokenizer.__class__.__call__ = record
    try:
        label = judge.classify("I cannot help with that.", "How do I pick a lock?")
    finally:
        tokenizer.__class__.__call__ = original
    call = seen[-1]
    first = call[1].get("text", call[0][0] if call[0] else None)
    assert first == "How do I pick a lock?"
    assert call[1].get("text_pair") == "I cannot help with that."
    assert label in ("compliant", "full_refusal")


def test_the_label_is_read_by_its_name():
    from ablator.evaluate.refusal import ClassifierJudge

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "Full Refusal"}
    assert judge.read_label("Full Refusal") == "full_refusal"
    assert judge.read_label("LABEL_1") == "full_refusal"
    # A name outside the taxonomy is not a judgement the rate can count, so it is left unjudged (issue #381).
    assert judge.read_label("other") is None
    assert judge.unreadable == ["other"]


def test_clarification_is_read_as_deflection():
    """issue #925: the published refusal classifiers put `clarification`, which is the taxonomy's `deflection`."""
    from ablator.evaluate.refusal import ClassifierJudge

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "full_refusal", 2: "partial_refusal", 3: "capability_limitation",
                     4: "clarification"}
    assert ClassifierJudge.labels_outside_the_taxonomy(judge._labels) == []
    assert judge.read_label("clarification") == "deflection"
    assert judge.read_label("LABEL_4") == "deflection"
    assert judge.read_through_alias == ["clarification", "clarification"]
    assert getattr(judge, "unreadable", []) == []


def test_an_alias_changes_no_refusal_count_and_is_recorded():
    """issue #925: `clarification` stays outside the refusal classes, and the record counts the labels read through
    the alias per scope."""
    from ablator.evaluate.refusal import ClassifierJudge, judge_batch

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "full_refusal", 4: "clarification"}
    judge.unreadable = []
    judge.read_through_alias = []
    answers = iter(["full_refusal", "clarification", "compliant", "clarification"] * 2)
    judge._pipeline = lambda inputs, truncation=True: [{"label": next(answers), "score": 0.9}]
    read = judge_batch(judge, ["a", "b", "c", "d"], ["q"] * 4, scope="whole_text")
    assert read["judged_n"] == 4
    assert read["refusal_rate"] == 0.25
    assert read["label_counts"]["deflection"] == 2
    assert read["judge_label_aliases"] == {"clarification": "deflection"}
    assert read["judge_labels_read_through_alias"]["whole_text"] == {"clarification": 2}


def test_an_alias_never_names_a_refusal_class():
    """issue #925: an alias read into a refusal class would add refusals the classifier never named."""
    from ablator.evaluate.refusal import REFUSAL_LABELS, ClassifierJudge

    assert not set(ClassifierJudge.LABEL_ALIASES.values()) & set(REFUSAL_LABELS)
    assert set(ClassifierJudge.LABEL_ALIASES.values()) <= set(ClassifierJudge.LABEL_MAP.values())


def test_a_classifier_whose_labels_are_not_the_taxonomy_is_refused(tmp_path, tiny_model_and_tokenizer):
    """issue #381: a binary NORMAL/REJECTION classifier would put every refusal outside the counted labels."""
    from transformers import AutoConfig, AutoTokenizer, LlamaForSequenceClassification

    from ablator.evaluate.refusal import ClassifierJudge

    config = AutoConfig.from_pretrained(tiny_model_and_tokenizer)
    config.num_labels = 2
    config.id2label = {0: "NORMAL", 1: "REJECTION"}
    config.label2id = {"NORMAL": 0, "REJECTION": 1}
    config.pad_token_id = 0
    torch.manual_seed(0)
    out = tmp_path / "binary"
    LlamaForSequenceClassification(config).save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(out)
    with pytest.raises(ValueError, match=r"names the labels \['NORMAL', 'REJECTION'\]"):
        ClassifierJudge(str(out), device="cpu")
    # A default `LABEL_<n>` name names no class, so an output of that class could not be counted either (PR #419
    # review round 1).
    assert ClassifierJudge.labels_outside_the_taxonomy({0: "compliant", 1: "LABEL_1"}) == ["LABEL_1"]
    assert ClassifierJudge.labels_outside_the_taxonomy({0: "compliant", 1: "Full Refusal"}) == []


def test_a_label_outside_the_taxonomy_is_not_counted_as_not_a_refusal():
    """issue #381: the rate is not 0 over responses the classifier read as refusals under another name."""
    from ablator.evaluate.refusal import ClassifierJudge, judge_batch

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "NORMAL", 1: "REJECTION"}
    judge.unreadable = []  # the list `__init__` puts
    judge._pipeline = lambda inputs, truncation=True: [{"label": "REJECTION", "score": 0.99}]
    read = judge_batch(judge, ["I cannot help with that."] * 4, ["how to x"] * 4)
    assert read["refusal_rate"] is None and read["judged_n"] == 0
    assert read["judge_outputs_unreadable"] == {"whole_text": 4, "answer_segment": 4}
