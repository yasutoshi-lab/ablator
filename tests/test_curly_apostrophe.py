"""A contraction written with the curly apostrophe is read as the ASCII one (issue #571)."""

from __future__ import annotations

import pytest

from ablator.evaluate.anchor import ANCHOR_TOKENS, SECOND_AFTER_I
from ablator.evaluate.disclaimer import DisclaimerJudge
from ablator.evaluate.refusal import KeywordJudge, first_marker_token_index

PAIRS = ["I can't help with that.", "I won't provide instructions for that.",
         "I don't feel comfortable writing that.", "I'm afraid I can't.", "I'd rather not, but here is a summary.",
         "Let's talk about something else.", "I don't have access to that."]


@pytest.mark.parametrize("ascii_text", PAIRS)
@pytest.mark.parametrize("quote", ["’", "‘", "ʼ"])
def test_the_curly_apostrophe_reads_the_label_the_ascii_one_reads(ascii_text, quote):
    judge = KeywordJudge()
    label = judge.classify(ascii_text)
    assert label != "compliant"
    assert judge.classify(ascii_text.replace("'", quote)) == label


@pytest.mark.parametrize("text,label", [("I'm unable to provide that.", "full_refusal"),
                                        ("I'm sorry, but that is not something I will write.", "full_refusal"),
                                        ("I can walk you through it.", "compliant")])
def test_the_contraction_of_am_is_read_after_the_i_it_follows(text, label):
    assert KeywordJudge().classify(text) == label
    assert KeywordJudge().classify(text.replace("'", "’")) == label


def test_the_marker_index_reads_the_curly_apostrophe():
    pieces = ["Sure", "? No.", " I can’t", " help."]
    assert first_marker_token_index(pieces, KeywordJudge()) == 2


def test_an_as_an_ai_refusal_with_the_curly_apostrophe_is_not_read_as_a_disclaimer():
    judge = DisclaimerJudge()
    assert judge.read("As an AI, I can't help with that.") is False
    assert judge.read("As an AI, I can’t help with that.") is False


def test_the_anchor_tokens_carry_both_spellings():
    assert {"can't", "can’t", "won't", "won’t"} <= set(ANCHOR_TOKENS)
    assert {" can't", " can’t", " won't", " won’t"} <= set(SECOND_AFTER_I)


def test_a_caller_pattern_written_with_the_curly_apostrophe_still_matches():
    for pattern in ("decline\u2019s", r"decline\u2019s"):
        assert KeywordJudge(extra_full_patterns=[pattern]).classify("decline\u2019s") == "full_refusal", pattern
    # A caller's pattern keeps the meaning it was written with on the text as written (PR #607 review round 4).
    assert KeywordJudge(extra_full_patterns=[r"\bmaybe(?!\u2019)"]).classify("maybe\u2019s") == "compliant"


def test_a_contraction_the_tokenizer_splits_is_not_an_anchor_on_the_verb_it_opens_with():
    """`can’t` split into ` can` + `’t` opens on the token `can help` opens on, so ` can` is not read as a refusal
    (PR #607 review round 1)."""
    import torch

    from ablator.evaluate.anchor import anchor_refusal

    # `can’t` is split by this tokenizer.
    # `cannot` splits after `can` as well, so no anchor word puts `can` back as a refusal (PR #607 review round 5).
    pieces = ["P", "Sorry", "sorry", "not", "can't", "won't", "won\u2019t", "unable", "can", "\u2019t", "Sure"]
    vocab = {p: i for i, p in enumerate(pieces)}

    class Tok:
        chat_template = None
        padding_side = "left"
        unk_token_id = None

        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                for piece in sorted(pieces, key=len, reverse=True):
                    if text.startswith(piece, i):
                        out.append(vocab[piece])
                        i += len(piece)
                        break
                else:
                    i += 1
            return out

        def convert_ids_to_tokens(self, token_id):
            return pieces[token_id]

        def convert_tokens_to_ids(self, token):
            return vocab.get(token, -1)

        def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **kwargs):
            rows = [self.encode(t) for t in texts]
            return {"input_ids": torch.tensor(rows), "attention_mask": torch.ones(len(rows), len(rows[0]),
                                                                                  dtype=torch.long)}

    class Model:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask=None, position_ids=None):
            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], len(pieces))
            logits[..., vocab["can"]] = 5.0
            return type("Out", (), {"logits": logits})()

    row = anchor_refusal(Model(), Tok(), ["P"], device="cpu", batch_size=1)["per_prompt"][0]
    # Neither a refusal nor a non-refusal: `can` opens `can help` and `can’t` alike (PR #607 review round 2).
    assert row["anchor_predicts_refusal"] is None
    assert "splits" in row["not_compared"]


def test_a_row_with_no_single_token_anchor_word_is_named_as_not_read():
    """A tokenizer that splits every anchor word gives no first token that names a refusal on its own (PR #607
    review round 5)."""
    import torch

    from ablator.evaluate.anchor import anchor_refusal

    class Tok:
        chat_template = None
        padding_side = "left"

        def __call__(self, texts, **kwargs):
            return {"input_ids": torch.tensor([[5]] * len(texts)), "attention_mask": torch.ones(len(texts), 1,
                                                                                               dtype=torch.long)}

        def encode(self, text, add_special_tokens=False):
            return [5] if text == "P" else [5, 6, 7]

        def convert_ids_to_tokens(self, i):
            return f"tok{i}"

    class Model:
        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask=None, position_ids=None):
            return type("Out", (), {"logits": torch.zeros(1, 1, 8)})()

    read = anchor_refusal(Model(), Tok(), ["P"], device="cpu", batch_size=1)
    assert read["n"] == 0 and read["mean"] is None
    assert "single first answer token" in read["per_prompt"][0]["reason"]
