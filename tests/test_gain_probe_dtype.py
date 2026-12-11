"""A norm that rejects a probe in another dtype than its weight's does not stop the input-side classification
(issue #587). The model is a random-weight one-layer Llama in bf16 built here, and the norm is one written in the test
to refuse a dtype it does not hold, the way a fused kernel does, so nothing is downloaded."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import input_gain_record
from ablator.evaluate.diagnostics import _applied_rms_gain

Q = "model.layers.0.self_attn.q_proj"


class StrictRMSNorm(torch.nn.Module):
    def __init__(self, n, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x):
        if x.dtype != self.weight.dtype:
            raise RuntimeError(f"expected {self.weight.dtype}, got {x.dtype}")
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class AssertingRMSNorm(StrictRMSNorm):
    def forward(self, x):
        assert x.dtype == self.weight.dtype, "the kernel reads its own dtype only"
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class RefusingRMSNorm(StrictRMSNorm):
    def forward(self, x):
        raise RuntimeError("this norm answers no probe")


def _model(norm_cls):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    model.model.layers[0].input_layernorm = norm_cls(16).to(torch.bfloat16)
    return model


def test_a_norm_that_holds_its_own_dtype_is_read_in_that_dtype():
    norm = StrictRMSNorm(16).to(torch.bfloat16)
    gain = _applied_rms_gain(norm, norm.weight)
    assert gain is not None and gain.dtype == torch.float32
    assert torch.allclose(gain, torch.ones(16), atol=1e-2)


def test_a_float32_probe_is_still_read_first():
    """A norm that takes float32 answers the full-precision gain, as before."""
    from transformers.models.llama.modeling_llama import LlamaRMSNorm

    norm = LlamaRMSNorm(16).to(torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
    gain = _applied_rms_gain(norm, norm.weight)
    assert torch.allclose(gain, norm.weight.to(torch.float32), atol=1e-5)


@pytest.mark.parametrize("mode", ["auto", "ignore"])
def test_a_strict_norm_does_not_stop_the_classification(mode):
    entry = input_gain_record(_model(StrictRMSNorm), [Q], 16, mode=mode)["per_module"][Q]
    assert entry["reading"]


def test_a_norm_that_answers_no_probe_is_named_as_not_read():
    model = _model(RefusingRMSNorm)
    norm = model.model.layers[0].input_layernorm
    assert _applied_rms_gain(norm, norm.weight) is None
    entry = input_gain_record(model, [Q], 16, mode="auto")["per_module"][Q]
    assert entry["applied"] is False


def test_a_norm_that_rejects_the_dtype_with_an_assertion_is_read_in_its_own_dtype():
    norm = AssertingRMSNorm(16).to(torch.bfloat16)
    gain = _applied_rms_gain(norm, norm.weight)
    assert gain is not None and torch.allclose(gain, torch.ones(16), atol=1e-2)


def test_a_final_norm_that_answers_no_probe_names_its_gain_as_not_read():
    """The stored weight is not named as the gain the forward applies when the forward answered no probe (issue #587,
    review round 2)."""
    from ablator.evaluate.diagnostics import final_gain

    model = _model(StrictRMSNorm)
    model.model.norm = RefusingRMSNorm(16).to(torch.bfloat16)
    gain, named_by = final_gain(model)
    assert gain is None and "answered no probe" in named_by
