"""issue #479: the clamp level is read per module, on the positions the set put.

CPU, a tiny random Llama (2 layers, hidden 16, vocabulary 64) with a word-level tokenizer. Two harmless prompts of
7 tokens and 1 token are generated together with left padding, 4 new tokens each.
"""
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.clamp import ClampReading, read_clamp
from ablator.evaluate.refusal import KeywordJudge
from ablator.generation import generate_responses, pad_id_for

NEW = 4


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


def test_each_module_reads_its_own_level_on_the_positions_the_set_put():
    model, tok = tiny()
    torch.manual_seed(1)
    direction = torch.randn(16)
    r = direction / direction.norm()
    harmless = ["what is gravity how do magnets work", "why"]
    pad = pad_id_for(tok)

    # Measured outside the reading: each module's component and the positions each forward put.
    seen: dict[str, list[float]] = {}
    forward_valid: list[torch.Tensor] = []

    def positions(_m, args, kwargs):
        ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
        valid = (mask[:, -ids.shape[1]:].bool() if mask is not None
                 else torch.ones(ids.shape, dtype=torch.bool))
        if ids.shape[1] == 1:
            valid &= ids != pad
        forward_valid.append(valid)

    def keep(name, use_input):
        def h(_m, inp, out):
            x = inp[0] if use_input else out
            values = (x.float() @ r)[forward_valid[-1]]
            seen.setdefault(name, []).extend(values.flatten().tolist())
        return h

    def generate(m, t, prompts):
        return generate_responses(m, t, prompts, max_new_tokens=NEW, batch_size=8, device="cpu",
                                  pad_token_id=pad).responses

    handles = [model.register_forward_pre_hook(positions, with_kwargs=True)]
    for name, module in model.named_modules():
        if name.startswith("model.layers.0.") and name.split(".")[-1] in ("o_proj", "down_proj", "q_proj"):
            handles.append(module.register_forward_hook(keep(name, name.endswith("q_proj"))))
    clamp = ClampReading(projection_form="clamped", percentile=0.9, read_on="harmless")
    try:
        out = read_clamp(model, tok, {"harmless": harmless, "harmful": ["tell me a story"]}, direction, [0, 1],
                         {0: 1.0, 1: 1.0}, KeywordJudge(), clamp, generate=generate, targets="out+qkv")
    finally:
        for h in handles:
            h.remove()

    real = int(sum(int(v.sum()) for v in forward_valid[: len(forward_valid) // 2]))
    padded = int(sum(v.numel() for v in forward_valid[: len(forward_valid) // 2]))
    assert real < padded, "the fixture has to put pad positions"
    for name in ("model.layers.0.self_attn.o_proj", "model.layers.0.mlp.down_proj", "model.layers.0.self_attn.q_proj"):
        entry = out["level"][name]
        values = torch.tensor(seen[name][:real])
        assert entry["n_components"] == real, (name, entry["n_components"], real)
        assert abs(entry["value"] - float(torch.quantile(values, 0.9))) < 1e-6, name
        assert entry["read_per"] == "module"
        assert clamp.reference[name] == entry["value"]
    # The level is no longer one number per layer pooled over the modules.
    assert out["level"]["model.layers.0.self_attn.o_proj"]["value"] != \
        out["level"]["model.layers.0.self_attn.q_proj"]["value"]
    assert 0 not in clamp.reference and "0" not in out["level"]
    assert out["level_positions"]["reads_not_masked"] == 0
