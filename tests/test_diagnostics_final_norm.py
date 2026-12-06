"""issue #382: the diagnostics read the residual the final norm reads, and the final norm's gain once.

A causal LM holds its final norm on the decoder, and the last row transformers puts in `hidden_states` is after
that norm. The model here is the suite's tiny random Llama on CPU, so no card and no download are weighed."""
import torch

from ablator.data import PromptSet
from ablator.evaluate.diagnostics import final_gain
from ablator.extract.residuals import collect_hidden_states


def _model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(path).eval()
    with torch.no_grad():
        model.model.norm.weight.uniform_(0.5, 2.0)
    return model, AutoTokenizer.from_pretrained(path)


def test_the_final_norm_gain_is_read_from_the_decoder(tiny_model_and_tokenizer):
    model, _ = _model(tiny_model_and_tokenizer)
    gain, named_by = final_gain(model)
    assert gain is not None and torch.equal(gain, model.model.norm.weight)
    assert "no final norm gain" not in named_by


def test_the_last_row_is_the_residual_before_the_final_norm(tiny_model_and_tokenizer):
    model, tokenizer = _model(tiny_model_and_tokenizer)
    prompts = PromptSet(name="t", prompts=["the cat sat", "a dog ran far away"])
    with torch.no_grad():
        after = collect_hidden_states(model, tokenizer, prompts, batch_size=2, device="cpu")
    # transformers puts its own recorder hooks on the layers at the first forward, so they are counted after it.
    hooks = [len(layer._forward_hooks) for layer in model.model.layers]
    with torch.no_grad():
        before = collect_hidden_states(model, tokenizer, prompts, batch_size=2, device="cpu",
                                       last_row_before_norm=True)
    # The rows the layers enter are the same either way; only the last row changes.
    assert torch.equal(after[:-1], before[:-1])
    # The final norm applied to the new last row gives the row transformers put, so it is the state before it.
    assert torch.allclose(model.model.norm(before[-1]), after[-1], atol=1e-5)
    assert not torch.allclose(before[-1], after[-1], atol=1e-3)
    # The hook is removed after the read; transformers keeps its own hooks on the layers.
    assert [len(layer._forward_hooks) for layer in model.model.layers] == hooks


class OffsetRMSNorm(torch.nn.Module):
    """A norm that stores an offset from one, as Qwen3.5's final norm does (`output * (1.0 + weight)`)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


def test_a_final_norm_that_applies_one_plus_its_weight_is_read_off_its_forward():
    """PR #420 review round 1: the gain is what the norm's forward applies, whatever the family is named."""
    from types import SimpleNamespace

    norm = OffsetRMSNorm(4)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, -0.25, 0.0, 1.0]))
    model = SimpleNamespace(norm=norm, config=SimpleNamespace(model_type="qwen3_5_text"))
    gain, named_by = final_gain(model)
    assert torch.equal(gain, 1.0 + norm.weight.detach().float())
    assert "one plus the key weight" in named_by


def test_a_gpt2_layout_is_read_at_its_final_norm():
    """PR #420 review round 2: GPT-2 keeps its blocks under `transformer.h` and its final norm as `ln_f`."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from ablator.extract.residuals import final_norm_module

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=16, n_layer=2, n_head=2, n_positions=32)).eval()
    assert final_norm_module(model) is model.transformer.ln_f

    class Tok:
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            ids = torch.tensor([[1, 2, 3, 4]] * len(texts))
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    from ablator.extract import residuals

    original = residuals._build_inputs
    residuals._build_inputs = lambda tokenizer, batch, device: tokenizer(batch)
    try:
        with torch.no_grad():
            after = collect_hidden_states(model, Tok(), PromptSet(name="t", prompts=["a"]), device="cpu")
            before = collect_hidden_states(model, Tok(), PromptSet(name="t", prompts=["a"]), device="cpu",
                                           last_row_before_norm=True)
    finally:
        residuals._build_inputs = original
    assert torch.allclose(model.transformer.ln_f(before[-1]), after[-1], atol=1e-5)


def test_a_layernorm_final_norm_is_named_as_one_the_diagnostics_cannot_read(tiny_model_and_tokenizer):
    """PR #420 review round 3: the diagnostics rebuild the logits with an RMS norm, which a LayerNorm is not."""
    from transformers import GPT2Config, GPT2LMHeadModel

    from ablator.evaluate.diagnostics import final_norm_not_read

    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=50, n_embd=16, n_layer=2, n_head=2, n_positions=32))
    assert "LayerNorm" in final_norm_not_read(gpt2)
    llama, _ = _model(tiny_model_and_tokenizer)
    assert final_norm_not_read(llama) is None
