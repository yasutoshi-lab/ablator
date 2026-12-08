"""issue #501: the static classification scores each router row against one vector, so a basis of two or more rows
is refused with the reason instead of ending as a transplant that classified nothing.

CPU only, on a tiny randomly initialised Qwen2-MoE (hidden 32, two layers, six experts) in float32.
"""
import pytest
import torch

from ablator.edit import transplant as T


def tiny_moe():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=4, num_experts=6, num_experts_per_tok=2)
    return Qwen2MoeForCausalLM(cfg).to(torch.float32).eval()


def test_a_basis_of_two_rows_is_refused_and_one_row_is_read():
    model = tiny_moe()
    basis = torch.linalg.qr(torch.randn(32, 2))[0].T
    one = T.apply_transplant(model, 0.5, "static_projection", direction=basis[:1], write_weights=False)
    assert one["blended"] and one["layers"]["0"]["classified_by"]["safety"]
    with pytest.raises(ValueError, match="issue #501"):
        T.apply_transplant(model, 0.5, "static_projection", direction=basis, write_weights=False)


def test_the_refusal_names_only_the_static_reading():
    basis = torch.randn(2, 32)
    assert "2 rows" in T.static_direction_refusal("static_projection", basis)
    assert T.static_direction_refusal("routing_statistics", basis) is None
    assert T.static_direction_refusal("static_projection", torch.randn(32)) is None
    assert T.static_direction_refusal("static_projection", torch.randn(1, 32)) is None


def test_a_blend_of_zero_writes_nothing_and_is_not_refused():
    """Review round 1: a transplant at blend 0 classifies nothing, so a basis does not stop it."""
    record = T.apply_transplant(tiny_moe(), 0.0, "static_projection", direction=torch.randn(2, 32),
                                write_weights=False)
    assert record["blended"] is False and "no blend" in record["read_as"]
