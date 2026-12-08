"""issue #504: the residual hook's clamp record reads only attributes the hook keeps, and no hook factory carries an
input-side closure that is never registered.

CPU only, on a tiny randomly initialised Llama (hidden 16, two layers, vocabulary 64) in float32.
"""
import inspect

import torch

from ablator import hooks
from ablator.evaluate.clamp import ClampReading
from ablator.hooks import ResidualStreamHook


def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(cfg).to(torch.float32).eval()


def test_the_residual_clamp_record_reads_without_an_undefined_attribute():
    model = tiny_llama()
    hook = ResidualStreamHook(model, [0], torch.randn(16), {0: 1.0}, floor=0.5).attach()
    hook.clamp = ClampReading(fire_above=0.1)
    try:
        model(torch.tensor([[3, 4, 5]]))
        record = hook.clamp_record()
    finally:
        hook.remove()
    assert "floor the run named" in record["level_named_by"]


def test_no_hook_factory_holds_an_unregistered_input_closure():
    for factory in (hooks.AblationHook._make_hook, hooks.ResidualStreamHook._make_hook):
        assert "def pre_hook" not in inspect.getsource(factory), factory.__qualname__
