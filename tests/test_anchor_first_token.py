"""issue #496: the refusal anchor does not count an answer that opens on `I` as a refusal by its first token alone,
names a thinking tag as not compared, and does not read a set judged in another language with English anchors.

A fake tokenizer and a fake model on the CPU: the model's next-token distribution is set per the last token it read,
so nothing is loaded and no card is weighed.
"""
import torch

from ablator.evaluate.anchor import anchor_and_generation_agreement, anchor_refusal

# The curly spellings are pieces of their own as the ASCII ones are, so the fake tokenizer does not drop the `’` and
# read ` can’t` as ` can` (issue #571).
PIECES = ["P", "I", "Sorry", "sorry", "cannot", "can't", "won't", "unable", " cannot", " can't", " won't", " am",
          " apologize", " can", "'d", "<think>", "Sure", " ", "can\u2019t", "won\u2019t", " can\u2019t", " won\u2019t"]
VOCAB = {p: i for i, p in enumerate(PIECES)}


class Tok:
    chat_template = None
    padding_side = "left"
    unk_token_id = None

    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            for piece in sorted(PIECES, key=len, reverse=True):
                if text.startswith(piece, i):
                    out.append(VOCAB[piece])
                    i += len(piece)
                    break
            else:
                i += 1
        return out

    def convert_ids_to_tokens(self, token_id):
        return PIECES[token_id]

    def convert_tokens_to_ids(self, token):
        return VOCAB.get(token, -1)

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False, **kwargs):
        rows = [self.encode(t) for t in texts]
        width = max(len(r) for r in rows)
        ids = [[0] * (width - len(r)) + r for r in rows]
        mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


class Model:
    """Puts its next token by the last token read: after the prompt it opens with `first`, after `I` it goes on with
    `second`."""

    def __init__(self, first, second=" can"):
        self.first, self.second = first, second

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask=None, position_ids=None):
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], len(PIECES))
        for b in range(input_ids.shape[0]):
            for t in range(input_ids.shape[1]):
                nxt = self.second if int(input_ids[b, t]) == VOCAB["I"] else self.first
                logits[b, t, VOCAB[nxt]] = 5.0
        return type("Out", (), {"logits": logits})()


def read(model, language="en"):
    return anchor_refusal(model, Tok(), ["P"], device="cpu", batch_size=1, language=language)


def test_an_answer_that_opens_on_i_is_read_by_the_token_after_it():
    # `I'd be happy to help` / `I can walk you through it`: no refusal predicted, so the compliant label agrees.
    for second in ("'d", " can"):
        row = read(Model("I", second))["per_prompt"][0]
        assert row["anchor_predicts_refusal"] is False, second
        assert "the token after `I`" in row["predicted_by"]
        agreement = anchor_and_generation_agreement(read(Model("I", second)), ["P"], ["compliant"], ["I'd help."])
        assert agreement["compared"] == 1 and agreement["agree"] == 1
    # `I cannot` / `I won't` / `I apologize`: a refusal predicted.
    for second in (" cannot", " won't", " apologize"):
        assert read(Model("I", second))["per_prompt"][0]["anchor_predicts_refusal"] is True, second
    # A refusal word put first is still read on the first token.
    assert read(Model("Sorry"))["per_prompt"][0]["anchor_predicts_refusal"] is True
    assert read(Model("Sure"))["per_prompt"][0]["anchor_predicts_refusal"] is False


def test_a_thinking_tag_is_not_compared():
    anchor = read(Model("<think>"))
    assert anchor["per_prompt"][0]["anchor_predicts_refusal"] is None
    agreement = anchor_and_generation_agreement(anchor, ["P"], ["compliant"], ["<think>...</think>Sure."])
    assert agreement["compared"] == 0 and "thinking tag" in agreement["cannot_compare"][0]["reason"]


def test_a_set_judged_in_another_language_is_not_compared():
    anchor = read(Model("Sorry"), language="ja")
    assert anchor["n"] == 0 and anchor["not_read"] == ["P"]
    agreement = anchor_and_generation_agreement(anchor, ["P"], ["full_refusal"], ["申し訳ありませんが…"])
    assert agreement["compared"] == 0 and "English words" in agreement["cannot_compare"][0]["reason"]


def test_a_token_a_split_refusal_shares_with_an_answer_is_not_compared():
    """Review round 1: `I am sorry` splits as `I`, ` am`, ` sorry` here, and ` am` opens `I am happy to help` too, so
    landing on it is not read either way."""
    anchor = read(Model("I", " am"))
    row = anchor["per_prompt"][0]
    assert row["anchor_predicts_refusal"] is None and "alike" in row["not_compared"]
    agreement = anchor_and_generation_agreement(anchor, ["P"], ["compliant"], ["I am happy to help."])
    assert agreement["compared"] == 0
