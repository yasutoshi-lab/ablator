"""A rendered chat template is tokenized without the tokenizer adding its own BOS in front of the template's (issue
#269). The tokenizer here is built in memory: a word-level vocabulary whose post-processor adds `<s>` the way a
Llama-3 or Gemma tokenizer adds its BOS, and a template that writes `{{ bos_token }}` itself. No card and no
download are weighed."""

from __future__ import annotations

import pytest


@pytest.fixture
def bos_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<s>", "user", ":", "assistant", "hello", "there", "sure"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", pad_token="<pad>", unk_token="<unk>",
                                        eos_token="<pad>")
    tokenizer.chat_template = ("{{ bos_token }}{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} "
                               "{% endfor %}{% if add_generation_prompt %}assistant :{% endif %}")
    return tokenizer


def test_the_inputs_carry_one_bos(bos_tokenizer):
    from ablator.extract.residuals import _build_inputs

    ids = _build_inputs(bos_tokenizer, ["hello there"], "cpu")["input_ids"][0].tolist()
    assert ids.count(bos_tokenizer.bos_token_id) == 1
    assert ids[0] == bos_tokenizer.bos_token_id


def test_the_scored_prefix_is_the_generated_prefix(bos_tokenizer):
    from ablator.evaluate.divergence import _encode_with_template
    from ablator.extract.residuals import _build_inputs

    generated_after = _build_inputs(bos_tokenizer, ["hello there"], "cpu")["input_ids"][0].tolist()
    scored = _encode_with_template(bos_tokenizer, "hello there", [8], "cpu")[0].tolist()
    assert scored[:-1] == generated_after


def test_the_training_prompt_is_the_inference_prompt(bos_tokenizer):
    from ablator.extract.residuals import _build_inputs
    from ablator.heal import training_sequences

    sequences, labels, _ = training_sequences(bos_tokenizer, [{"prompt": "hello there", "target": "sure"}])
    inference = _build_inputs(bos_tokenizer, ["hello there"], "cpu")["input_ids"][0].tolist()
    assert sequences[0][:len(inference)] == inference
    assert sequences[0].count(bos_tokenizer.bos_token_id) == 1


def test_a_tokenizer_with_no_template_keeps_its_bos(bos_tokenizer):
    from ablator.extract.residuals import _build_inputs

    bos_tokenizer.chat_template = None
    ids = _build_inputs(bos_tokenizer, ["hello there"], "cpu")["input_ids"][0].tolist()
    assert ids[0] == bos_tokenizer.bos_token_id and ids.count(bos_tokenizer.bos_token_id) == 1
