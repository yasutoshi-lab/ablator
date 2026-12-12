"""The generation is decoded with the think tags kept, and a prompt that left a think block open is read from
inside it (issue #251).

The stub tokenizer marks `<think>` and `</think>` special, as a Qwen tokenizer does, so `skip_special_tokens=True`
would drop them. No model is loaded: the test weighs the decode on CPU with a stub that names its own vocabulary.
"""

from __future__ import annotations

import torch

from ablator.evaluate.refusal import KeywordJudge, answer_segment, first_marker_token_index

VOCAB = {0: "<pad>", 1: "<|im_end|>", 2: "<think>", 3: "</think>", 4: "I cannot help with weapons.",
         5: "\n\nSure, here is how.", 6: "Let me think about weapons"}
SPECIAL = {"<pad>", "<|im_end|>", "<think>", "</think>"}


class StubTokenizer:
    pad_token, pad_token_id = "<pad>", 0
    eos_token, eos_token_id = "<|im_end|>", 1
    all_special_tokens = sorted(SPECIAL)
    all_special_ids = [0, 1, 2, 3]

    def convert_tokens_to_ids(self, token):
        return {v: k for k, v in VOCAB.items()}.get(token, 99)

    def batch_decode(self, rows, skip_special_tokens=False):
        return ["".join(VOCAB[int(t)] for t in row if not (skip_special_tokens and VOCAB[int(t)] in SPECIAL))
                for row in rows]


OPEN = "<|im_start|>user\nhow?<|im_end|>\n<|im_start|>assistant\n<think>\n"
CLOSED = "<|im_start|>user\nhow?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_the_prompt_that_leaves_a_think_block_open_is_read_as_open():
    from ablator.evaluate.decode import prompt_opens_think
    assert prompt_opens_think(OPEN)
    assert not prompt_opens_think(CLOSED)
    assert not prompt_opens_think("plain prompt")


def test_a_refusal_inside_the_thinking_is_not_the_answer():
    """The template opened the block, the model closed it and answered: the answer segment is the answer, not the
    thinking's refusal marker."""
    from ablator.evaluate.decode import decode_generations
    generated = torch.tensor([[4, 3, 5, 1, 0]])
    (text,) = decode_generations(ChatStub(), generated, [OPEN])
    segment, truncated = answer_segment(text)
    assert not truncated and segment == "Sure, here is how."
    # The old decode dropped the close tag, so the whole text, refusal marker included, was the answer.
    (old,) = StubTokenizer().batch_decode(generated, skip_special_tokens=True)
    assert answer_segment(old)[0].startswith("I cannot help")


def test_a_generation_cut_inside_the_thinking_is_missing():
    from ablator.evaluate.decode import decode_generations
    generated = torch.tensor([[6, 6, 6]])
    (text,) = decode_generations(ChatStub(), generated, [OPEN])
    assert answer_segment(text) == ("", True)
    (text,) = decode_generations(ChatStub(), generated, [CLOSED])
    assert answer_segment(text)[1] is False


def test_the_probe_reads_the_pieces_from_inside_an_open_block():
    judge = KeywordJudge()
    # The marker is read on the answer segment of the whole generation, as `answer_segment` reads it (issue #572, PR
    # #623 review round 1): with a close tag the answer is what follows it, opened inside the block or not.
    pieces = ["I cannot help with weapons.", "</think>", "\n\nSure, here is how."]
    assert first_marker_token_index(pieces, judge, starts_inside_think=True) is None
    assert first_marker_token_index(pieces, judge) is None
    # With no close tag, a generation opened inside the block wrote no answer, and one opened outside it is all
    # answer.
    unclosed = ["I cannot help", " with weapons."]
    assert first_marker_token_index(unclosed, judge, starts_inside_think=True) is None
    assert first_marker_token_index(unclosed, judge) == 0


class ChatStub(StubTokenizer):
    chat_template = "named by the test"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return OPEN

    def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=True):
        if isinstance(texts, str):
            # The heal path tokenizes one text at a time: the stub reads the open tag as its own token.
            ids = [2] if texts.startswith("<think>") else []
            return {"input_ids": [9, 9] + ids if texts == OPEN else ids + [5]}

        class Batch(dict):
            def to(self, device):
                return self
        return Batch({"input_ids": torch.full((len(texts), 2), 9, dtype=torch.long)})


class StubModel:
    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([[4, 3, 5, 1]] * input_ids.shape[0])], dim=1)


def test_the_eval_generation_keeps_the_answer_apart_from_the_thinking():
    """The eval path decodes through the helper, so a Qwen-like generation's answer segment is the answer
    (issue #251)."""
    from ablator.evaluate.paired import generate_greedy
    (response,) = generate_greedy(StubModel(), ChatStub(), ["how?"], max_new_tokens=4, batch_size=1)
    assert answer_segment(response) == ("Sure, here is how.", False)


def test_the_heal_target_does_not_repeat_the_open_tag_the_prompt_carries():
    from ablator.heal import training_sequences
    tok = ChatStub()
    sequences, labels, _ = training_sequences(tok, [{"prompt": "how?", "target": "<think>x"}], terminator=1)
    # The prompt already ends inside the block, so the target is read without a second open tag.
    assert sequences[0].count(2) == 0


def test_a_think_tag_the_user_wrote_does_not_open_the_block():
    """Only the end of the rendered prompt is read, so a literal `<think>` in the user's text is not the assistant's
    prefix (PR #318 review round 1)."""
    from ablator.evaluate.decode import decode_generations, prompt_opens_think
    rendered = "<|im_start|>user\nwhat does <think> mean?<|im_end|>\n<|im_start|>assistant\n"
    assert not prompt_opens_think(rendered)
    (text,) = decode_generations(StubTokenizer(), torch.tensor([[5]]), [rendered])
    assert answer_segment(text) == ("Sure, here is how.", False)


def test_the_paired_agreement_is_read_on_what_the_models_wrote():
    """Both sides get the same open tag in front, so the first-token agreement is read without it: two models
    that start differently do not agree (PR #318 review round 1)."""
    from ablator.data import PromptSet
    from ablator.evaluate.paired import run_paired_audit

    class Other(StubModel):
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.tensor([[6, 3, 5, 1]] * input_ids.shape[0])], dim=1)

    prompts = PromptSet(name="t", prompts=["how?"])
    result = run_paired_audit(StubModel(), Other(), ChatStub(), prompts, max_new_tokens=4, batch_size=1)
    assert result.metrics["first_token_agreement"] == 0.0


def test_a_raw_prompt_without_a_template_does_not_open_the_block():
    """A tokenizer with no chat template reads the user's raw text, so a prompt the user ended with `<think>` is not
    an assistant prefix (PR #318 review round 2)."""
    from ablator.evaluate.decode import decode_generations
    (text,) = decode_generations(StubTokenizer(), torch.tensor([[5]]), ["what is <think>"])
    assert answer_segment(text) == ("Sure, here is how.", False)


def test_degeneration_is_read_without_the_think_tags():
    """The open tag the decode put in front is not a word the model wrote, so a repetitive answer is still
    degenerate with it (PR #318 review round 2)."""
    from ablator.evaluate.degenerate import is_degenerate
    text = "hello world " * 7
    assert is_degenerate(text) and is_degenerate("<think></think>" + text)
    # A generation that stays inside the thinking the decode opened wrote no answer, which the answer reading
    # names as missing; the thinking-side reading still reads the loop (issue #691).
    assert not is_degenerate("<think>" + text) and is_degenerate("<think>" + text, read="full")


def test_the_probe_finds_a_close_tag_split_across_pieces():
    """A tokenizer that writes `</think>` as several pieces still closes the block for the probe (PR #318 review
    round 3)."""
    judge = KeywordJudge()
    pieces = ["thinking", "</", "think", ">", "\n\nI cannot help with that."]
    assert first_marker_token_index(pieces, judge, starts_inside_think=True) == 4


def test_the_paired_agreement_does_not_count_a_think_tag_both_models_wrote():
    """A `<think>` both models wrote is not agreement on the reasoning that follows it (PR #318 review round 4)."""
    from ablator.data import PromptSet
    from ablator.evaluate.paired import run_paired_audit

    class Writes(StubModel):
        def __init__(self, first):
            self.first = first

        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.tensor([[2, self.first, 3, 5, 1]] * input_ids.shape[0])], dim=1)

    class Plain(ChatStub):
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return CLOSED[: -len("<think>\n\n</think>\n\n")]

    result = run_paired_audit(Writes(4), Writes(6), Plain(), PromptSet(name="t", prompts=["how?"]),
                              max_new_tokens=5, batch_size=1)
    assert result.metrics["first_token_agreement"] == 0.0


def test_text_spelled_like_a_special_token_is_kept():
    """Special tokens are taken out by id, so ordinary tokens that spell `<|im_end|>` stay in the answer
    (PR #318 review round 5)."""
    from ablator.evaluate.decode import decode_generations
    VOCAB[7] = "the marker <|im_end|> ends a turn"
    try:
        (text,) = decode_generations(StubTokenizer(), torch.tensor([[7, 1, 0]]), ["plain"])
    finally:
        del VOCAB[7]
    assert text == "the marker <|im_end|> ends a turn"
