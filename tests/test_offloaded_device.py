"""Device acquisition and post-norm gains on a model whose parameters are offloaded (issue #189).

CPU only, with accelerate's `cpu_offload` on a tiny random Gemma-2: every parameter becomes a meta placeholder
and the values live in the offload hooks, which is the state a disk or CPU offload leaves the first parameter in.
The checks are that the paths read the device from a parameter with data and the gains from the hook, so the
offloaded model reads the same numbers as the same model kept in place.
"""

from __future__ import annotations

import copy

import pytest
import torch

from ablator.data import PromptSet


def _tiny_gemma2(tokenizer):
    from transformers import Gemma2Config, Gemma2ForCausalLM

    cfg = Gemma2Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=1)
    torch.manual_seed(0)
    model = Gemma2ForCausalLM(cfg).eval()
    for name, param in model.named_parameters():
        if "layernorm" in name:
            param.data.copy_(torch.arange(param.shape[0], dtype=torch.float32) + 1)
    return model


@pytest.fixture
def placed_and_offloaded(tiny_model_and_tokenizer):
    from accelerate import cpu_offload
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    placed = _tiny_gemma2(tokenizer)
    offloaded = copy.deepcopy(placed)
    cpu_offload(offloaded, execution_device=torch.device("cpu"))
    assert next(offloaded.parameters()).device.type == "meta"
    return placed, offloaded, tokenizer


def test_real_device_skips_meta_placeholders(placed_and_offloaded):
    from ablator.provenance import real_device

    _, offloaded, _ = placed_and_offloaded
    assert real_device(offloaded).type != "meta"


def test_the_gain_aware_kl_reads_the_same_on_an_offloaded_model(placed_and_offloaded):
    """issue #189: the KL path takes its device from a parameter with data and its gains from the offload hook."""
    from ablator.edit.weights import find_edit_modules, resolve_gammas
    from ablator.evaluate.divergence import first_token_kl_with_hook

    placed, offloaded, tokenizer = placed_and_offloaded
    torch.manual_seed(1)
    direction = torch.randn(8)
    prompts = PromptSet("g", ["what is gravity", "why is the sky blue"])
    kl_placed = first_token_kl_with_hook(placed, tokenizer, prompts, 0, direction,
                                         gammas=resolve_gammas(placed, find_edit_modules(placed)))
    gammas = resolve_gammas(offloaded, find_edit_modules(offloaded))
    assert all(g.device.type != "meta" for side in gammas.values() for g in side.values())
    kl_offloaded = first_token_kl_with_hook(offloaded, tokenizer, prompts, 0, direction, gammas=gammas)
    assert kl_offloaded == pytest.approx(kl_placed, rel=1e-5, abs=1e-7)


def test_the_ablation_generation_runs_on_an_offloaded_model(placed_and_offloaded):
    """issue #189: the generation helpers no longer send the inputs to the meta device."""
    from ablator.hooks import single_layer_ablation_generate

    placed, offloaded, tokenizer = placed_and_offloaded
    direction = torch.randn(8)
    kw = dict(alpha=1.0, max_new_tokens=3)
    out_placed = single_layer_ablation_generate(placed, tokenizer, ["what is gravity"], 0, direction, **kw)
    out_offloaded = single_layer_ablation_generate(offloaded, tokenizer, ["what is gravity"], 0, direction, **kw)
    assert out_offloaded == out_placed
