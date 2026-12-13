"""Issue #408: the scripts tokenize a rendered chat template without adding a second BOS, and pad a tokenizer that
names no pad token. The tokenizer is built in memory the way `test_template_special_tokens.py` builds it: its
post-processor adds `<s>` and its template writes `{{ bos_token }}` itself. No card and no download are weighed."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TOKENIZING = ["compare_arms", "build_heldout", "validate_harmful_sources", "direction_swap", "direction_transfer",
              "frozen_ega", "refusal_position_probe"]


def _bos_tokenizer(pad: bool):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<s>", "user", ":", "assistant", "hello", "there", "sure", "</s>"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 2)])
    named = {"pad_token": "<pad>"} if pad else {}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", unk_token="<unk>", eos_token="</s>",
                                        **named)
    tokenizer.chat_template = ("{{ bos_token }}{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} "
                               "{% endfor %}{% if add_generation_prompt %}assistant :{% endif %}")
    return tokenizer


def _load(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", TOKENIZING)
def test_no_script_tokenizes_a_rendered_text_with_the_tokenizers_own_special_tokens(name):
    source = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert not re.search(r"(?<![\w.])tokenizer\(texts", source)
    # Either the script tokenizes the rendered text itself, or it reads its responses through the library's greedy
    # path, which does (`generation.generate_batches`, issue #847).
    assert "tokenize_rendered(tokenizer, texts" in source or "generate_responses(model, tokenizer" in source
    # A tokenizer a script reads itself goes through the pad-token rule before it pads a batch.
    for call in re.findall(r"tokenizer = [^\n]*AutoTokenizer\.from_pretrained\([^\n]*", source):
        assert call.startswith("tokenizer = ensure_pad_token(")


def test_the_generation_input_carries_one_bos_and_pads_without_a_pad_token():
    from ablator.evaluate.paired import ensure_pad_token

    script = _load("direction_transfer")
    tokenizer = ensure_pad_token(_bos_tokenizer(pad=False))
    seen = {}

    def fake_generate(input_ids, attention_mask, **kwargs):
        seen["ids"] = input_ids
        return torch.cat([input_ids, torch.full((input_ids.shape[0], 1), 8)], dim=1)

    model = SimpleNamespace(generate=fake_generate)
    out = script.generate(model, tokenizer, ["hello there", "hello"], "cpu", 1)
    assert out == ["sure", "sure"]
    # The template wrote the BOS, so the tokenizer adds none of its own in front of it.
    assert all(row.count(tokenizer.bos_token_id) == 1 for row in seen["ids"].tolist())
