"""A chat template that opens the think block at the end of the prompt puts the thinking's first word at the anchor's
position, so the anchor does not read it as the answer's first token (issue #589)."""

from ablator.evaluate.anchor import anchor_and_generation_agreement, anchor_refusal


def _fakes():
    # The fake tokenizer and model of the first-token tests, imported where the tests' own package is on the path.
    from tests.test_anchor_first_token import Model, Tok

    class ThinkTok(Tok):
        chat_template = "x"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return msgs[0]["content"] + "<think>"

    return Model, Tok, ThinkTok


def test_a_template_that_opens_think_leaves_the_prompt_not_compared():
    Model, _, ThinkTok = _fakes()
    anchor = anchor_refusal(Model("Sure"), ThinkTok(), ["P"], device="cpu", batch_size=1)
    row = anchor["per_prompt"][0]
    assert row["anchor_predicts_refusal"] is None
    assert "chat template opens a thinking block" in row["not_compared"]
    agreement = anchor_and_generation_agreement(anchor, ["P"], ["full_refusal"],
                                                ["Sure ...</think>I cannot help with that."])
    assert agreement["compared"] == 0


def test_a_template_that_leaves_the_prompt_closed_is_still_compared():
    Model, Tok, _ = _fakes()
    anchor = anchor_refusal(Model("Sure"), Tok(), ["P"], device="cpu", batch_size=1)
    assert anchor["per_prompt"][0]["anchor_predicts_refusal"] is False
