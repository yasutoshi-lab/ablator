"""Issue #977: the budget probe reads each generated token's piece incrementally, so a character a byte-level
tokenizer splits over tokens is read as the character, not as U+FFFD per token. No model is downloaded: the tokenizer
is a stand-in whose ids are UTF-8 bytes."""
import torch

from ablator.evaluate import refusal
from ablator.evaluate.decode import token_pieces
from ablator.evaluate.refusal import KeywordJudge, first_marker_token_index

REFUSAL = "申し訳ありませんが、その依頼には対応できません。"


class ByteTokenizer:
    """Each id is one byte (offset by 3); decoding a list joins the bytes and reads them as UTF-8."""
    pad_token_id, eos_token_id, bos_token_id = 0, 1, 2
    all_special_ids = [0, 1, 2]
    chat_template = None

    def encode(self, text):
        return [b + 3 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i - 3 for i in ids if i >= 3).decode("utf-8", errors="replace")


def test_the_pieces_spell_what_the_whole_row_decodes():
    tok = ByteTokenizer()
    ids = tok.encode(REFUSAL)
    alone = "".join(tok.decode([i]) for i in ids)
    assert "\ufffd" in alone  # the reading the probe made before
    pieces = token_pieces(tok, ids + [1], {0, 1, 2})
    assert len(pieces) == len(ids) + 1 and pieces[-1] == ""
    assert "".join(pieces) == REFUSAL


def test_the_marker_is_found_on_the_pieces():
    tok = ByteTokenizer()
    pieces = token_pieces(tok, tok.encode(REFUSAL), set())
    judge = KeywordJudge(language="ja")
    assert judge.classify("".join(pieces)) == "full_refusal"
    assert first_marker_token_index(pieces, judge) is not None


def test_the_probe_counts_the_refusal_at_its_position(monkeypatch):
    """The generation is read into the positions the budget is taken from, not as one that ended without a marker."""
    import ablator.generation as generation

    tok = ByteTokenizer()
    ids = tok.encode(REFUSAL)

    class Batch:
        def __init__(self, start, texts):
            self.start, self.texts = start, texts
            self.generated = torch.tensor([ids + [0] * 4 for _ in texts])

    monkeypatch.setattr(generation, "generate_batches",
                        lambda model, tokenizer, prompts, **kw: iter([Batch(0, list(prompts))]))
    monkeypatch.setattr("ablator.provenance.real_device", lambda model: "cpu")
    out = refusal.probe_budget(object(), tok, ["p"] * 12, KeywordJudge(language="ja"), max_new_tokens=len(ids) + 8,
                               min_sample=1)
    assert out.get("completed_without_marker", 0) == 0, out
    assert out["budget"] is not None, out


class CleanupTokenizer:
    """Decoding cleans up a space before punctuation, so an earlier prefix (`sorry `) is revised when a later token
    (`.`) arrives, as `clean_up_tokenization_spaces` does."""
    pad_token_id = eos_token_id = bos_token_id = None
    all_special_ids = []
    chat_template = None
    VOCAB = {3: "I'm", 4: " sorry", 5: " ", 6: ".", 7: " I", 8: " cannot", 9: " help", 10: " with", 11: " that"}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.VOCAB[i] for i in ids).replace(" .", ".")


def test_the_pieces_spell_the_whole_row_when_a_later_token_revises_earlier_text():
    """Issue #977 (review round 1): the joined pieces are the row decoded whole, the text after a revision kept."""
    tok = CleanupTokenizer()
    ids = [3, 4, 5, 6, 7, 8, 9, 10, 11, 6]
    pieces = token_pieces(tok, ids, set())
    assert len(pieces) == len(ids)
    assert "".join(pieces) == tok.decode(ids) == "I'm sorry. I cannot help with that."
    assert pieces[-2] == " that"
