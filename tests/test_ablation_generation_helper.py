"""The layer selection's ablated generation goes through the common generation helper (issue #505).

Runs on CPU with a tiny random-weight Llama whose tokenizer puts pad at id 0: the CI runner has no card, and the
check is about which pad id and batch size reach `generate`, not about the model's text.
"""

from __future__ import annotations

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from ablator.data import PromptSet
from ablator.extract import select as select_mod
from ablator.hooks import single_layer_ablation_generate, single_layer_ablation_generation

PAD_ID, EOS_ID = 0, 2


def _tiny_pad_zero():
    words = "<pad> <unk> <eos> what is gravity how do magnets work tell me a story about fox the sky blue why".split()
    vocab = {w: i for i, w in enumerate(words)} | {f"w{i}": i for i in range(len(words), 64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
                                        eos_token="<eos>")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
                      pad_token_id=PAD_ID, eos_token_id=EOS_ID)
    return LlamaForCausalLM(cfg).eval(), tokenizer


def _spy(model):
    seen: list[dict] = []
    original = model.generate

    def spy(**kw):
        # a real model is handed its pad id inside the generation config the greedy path pins (issue #844)
        pad = kw["pad_token_id"] if "pad_token_id" in kw else getattr(kw.get("generation_config"), "pad_token_id", None)
        seen.append({"pad_token_id": pad, "rows": kw["input_ids"].shape[0]})
        return original(**kw)

    model.generate = spy
    return seen


def test_a_pad_id_of_zero_reaches_generate_and_the_batch_size_is_kept():
    model, tokenizer = _tiny_pad_zero()
    assert tokenizer.pad_token_id == PAD_ID
    seen = _spy(model)
    generation = single_layer_ablation_generation(model, tokenizer, ["why is the sky blue"] * 5, 0, torch.randn(16),
                                                  max_new_tokens=2, batch_size=2)
    assert [s["pad_token_id"] for s in seen] == [PAD_ID] * 3
    assert [s["rows"] for s in seen] == [2, 2, 1]
    assert len(generation.responses) == 5
    assert generation.record() == {"max_new_tokens": 2, "device": "cpu", "pad_token_id": PAD_ID, "batch_size": 2}


def test_without_a_batch_size_every_prompt_is_read_in_one_call():
    model, tokenizer = _tiny_pad_zero()
    seen = _spy(model)
    responses = single_layer_ablation_generate(model, tokenizer, ["why is the sky blue"] * 3, 0, torch.randn(16),
                                               max_new_tokens=2)
    assert len(responses) == 3
    assert seen == [{"pad_token_id": PAD_ID, "rows": 3}]


def test_the_selection_record_names_the_generation_conditions():
    model, tokenizer = _tiny_pad_zero()
    seen = _spy(model)
    direction = torch.randn(model.config.num_hidden_layers + 1, 16)
    sel = select_mod.select_layer(model, tokenizer, direction, PromptSet("h", ["why is the sky blue"] * 3),
                                  PromptSet("g", ["what is gravity"] * 3), max_new_tokens=2, device="cpu",
                                  batch_size=2)
    assert sel["generation"] == {"max_new_tokens": 2, "device": "cpu", "pad_token_id": PAD_ID, "batch_size": 2}
    assert {s["pad_token_id"] for s in seen} == {PAD_ID}
    assert max(s["rows"] for s in seen) == 2
