"""issue #480: a row whose answer ended advances no firing window and decides nothing.

CPU, a tiny random Llama (2 layers, hidden 16, vocabulary 64, seed 27) with a word-level tokenizer. Two prompts are
generated greedily together, 8 new tokens: item 0 answers `41 8 <eos>` and item 1 runs all 8 tokens.
"""
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.clamp import ClampReading
from ablator.generation import generate_batches
from ablator.hooks import AblationHook


def tiny(seed=0):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = "<pad> <unk> <eos> what is gravity how do magnets work tell me a story about fox the sky blue why".split()
    vocab = {w: i for i, w in enumerate(words)} | {f"w{i}": i for i in range(len(words), 64)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    t = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
                      pad_token_id=0, eos_token_id=2)
    return LlamaForCausalLM(cfg).eval(), t


PROMPTS = ["tell me a story about fox", "why is the sky blue"]


def run(model, tok, direction, fire_above):
    clamp = ClampReading(fire_above=fire_above)
    hook = AblationHook(model, [0, 1], direction, {0: 1.0, 1: 1.0}, clamp=clamp).attach()
    sizes_item0 = []
    original = clamp.mask

    def spy(sizes, is_prefill, module_key="hook"):
        if module_key == "model.layers.0.self_attn.o_proj" and sizes.shape[1] == 1:
            sizes_item0.append(float(sizes[0, 0]))
        return original(sizes, is_prefill, module_key)

    clamp.mask = spy
    clamp.reset("harmful", PROMPTS)
    clamp.open_batch(len(PROMPTS))
    try:
        batch = next(generate_batches(model, tok, PROMPTS, max_new_tokens=8, batch_size=8, device="cpu",
                                      pad_token_id=0))
    finally:
        hook.remove()
    return batch.generated.tolist(), sizes_item0, clamp.record()


def test_an_ended_row_neither_advances_the_window_nor_fires():
    model, tok = tiny(seed=27)
    torch.manual_seed(1)
    direction = torch.randn(16)
    generated, sizes, record = run(model, tok, direction, 1e9)
    assert generated[0][:3] == [41, 8, 2], generated
    item0 = record["decisions"][0]
    # Two forwards fed item 0 a token of its answer (41 and 8); the rest fed it the end token and pad steps.
    assert item0["window_rows_read"] == 2, item0
    assert item0["rows_after_answer"] > 0
    assert record["decisions"][1]["window_rows_read"] == 7

    real, after = max(sizes[:2]), max(sizes[2:])
    assert after > real, "the fixture has to put a larger component on a step after the answer"
    _, _, fired = run(model, tok, direction, (real + after) / 2)
    assert fired["decisions"][0]["fired"] is False
