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
    assert judge.read_label("clarification") == "clarification"
