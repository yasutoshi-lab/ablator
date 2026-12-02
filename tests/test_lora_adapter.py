"""The edit as a LoRA pair, and what the record can say about representing it (issue #149).

A rank-k projection is exactly a rank-k LoRA delta, so the tests read the pair against the merged path on the
same base. A row rescale is not a low-rank term, so the record names the rank the representation would need and
the error the pair leaves. The tests do not load a model: the pair, the written adapter, and the reader are read
on tensors the tests wrote.
"""

from __future__ import annotations

import hashlib

import torch
from safetensors import safe_open

from ablator.adapter_export import apply_adapter, lora_pair, read_config, write_adapter
from ablator.edit.weights import edited_weight

H = 8
MODULE = "model.layers.0.mlp.down_proj"


def base_weight(seed=0):
    torch.manual_seed(seed)
    return torch.randn(H, H, dtype=torch.bfloat16)


def unit(seed, shape=H):
    torch.manual_seed(seed)
    dims = shape if isinstance(shape, tuple) else (shape,)
    d = torch.randn(*dims, dtype=torch.float32)
    return d / d.norm(dim=-1, keepdim=True)


def merged(W, r, alpha, gamma, norm_mode):
    """The weight the merged path writes, read in the weight's own dtype (issue #97, #149)."""
    gain = gamma.to(W.dtype) if gamma is not None else None
    return edited_weight(W, r.to(W.dtype), alpha, gain, norm_mode)


def pair_weight(pair):
    """The weight a reader gets when it applies the pair to the base the pair was read on (PEFT applies B @ A)."""
    return pair["lora_B"] @ pair["lora_A"]


def width(W):
    """The precision bf16 can carry for this tensor. A pair that agrees inside this width is called exact, so
    the test cannot ask for a digit-by-digit match the storage cannot hold (issue #97, #149)."""
    return 1e-2 * max(1.0, float(W.abs().max()))


class FakeModel:
    """A model the reader can resolve module names against, so a key that names nothing is named (issue #149)."""

    def __init__(self, names, W=None):
        self._named = {name: torch.nn.Linear(H, H) for name in names}
        if W is not None:
            self._named[MODULE].weight = torch.nn.Parameter(W, requires_grad=False)

    def named_modules(self):
        return self._named.items()


def test_the_pair_reproduces_the_weight_the_merged_path_writes():
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, r, 1.0, None, "none")
    assert pair["exact"] is True
    assert pair["error"] <= width(W)
    assert pair["rank"] == 1
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 1.0, None, "none"), atol=width(W))


def test_a_rank_k_pair_holds_the_whole_basis_the_edit_projected():
    W = base_weight()
    r = unit(3, (2, H))
    pair = lora_pair(W, r, 0.5, None, "none")
    assert pair["rank"] == 2
    assert pair["exact"] is True
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 0.5, None, "none"), atol=width(W))


def test_a_pair_read_on_the_normalized_base_is_not_the_stored_weight():
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, r, 1.0, None, "pre")
    # A pair built on the stored weight would write a different tensor, so the record names the base it read.
    assert pair["pair_read_on"] == "the base the edit used"
    # The rank-k part is read on the normalized base. A reader that applies the pair to the stored weight gets
    # a different tensor, so the pair is not exact there and the record names what it cannot hold (issue #149).
    assert pair["exact"] is False
    assert pair["rank_required"] == H
    assert "normalized base" in pair["not_representable"]
    base = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)
    assert torch.allclose(base + pair_weight(pair), merged(W, r, 1.0, None, "pre"), atol=width(W))
    assert not torch.allclose(W + pair_weight(pair), merged(W, r, 1.0, None, "pre"), atol=width(W))


def test_the_post_norm_gain_is_folded_into_the_pair():
    W = base_weight()
    r = unit(1)
    torch.manual_seed(5)
    gamma = torch.rand(H, dtype=torch.float32) + 0.5
    pair = lora_pair(W, r, 0.7, gamma, "none")
    assert pair["exact"] is True
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 0.7, gamma, "none"), atol=width(W))


def test_the_row_rescale_is_not_a_low_rank_term():
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, r, 1.0, None, "full")
    # The rescale is one term per row, so the pair cannot hold it at rank 1. The record names what the pair
    # cannot represent and the error it leaves, instead of writing the projection as the weight.
    assert pair["exact"] is False
    assert pair["rank"] == 1
    assert pair["rank_required"] == H
    assert pair["error"] > 0.0
    assert "rescales rows" in pair["not_representable"]
    assert pair["factor_read_on"] == "the row norms the edit rescaled back to"


def test_the_adapter_is_written_in_the_form_peft_names(tmp_path):
    W = base_weight()
    pair = lora_pair(W, unit(1), 1.0, None, "none")
    record = write_adapter({MODULE: pair}, tmp_path, "test/fixture-base", {"peft_type": "LORA"})
    assert record["refused"] is False
    assert record["tensors"] == 2
    assert record["rank_named"] == 1
    assert record["modules"] == [MODULE]
    with safe_open(str(tmp_path / "adapter_model.safetensors"), framework="pt") as f:
        names = sorted(f.keys())
    assert names == [f"base_model.model.{MODULE}.lora_A.weight", f"base_model.model.{MODULE}.lora_B.weight"]
    config = read_config(tmp_path)
    assert config["base_model_name_or_path"] == "test/fixture-base"
    assert config["r"] == 1
    assert config["target_modules"] == [MODULE]
    # The content is read back as the hash the write recorded, not as the size it wrote (issue #150).
    digest = hashlib.sha256((tmp_path / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert record["sha256"] == digest


def test_an_adapter_dir_that_already_holds_files_is_refused(tmp_path):
    W = base_weight()
    pair = lora_pair(W, unit(1), 1.0, None, "none")
    record = write_adapter({MODULE: pair}, tmp_path, "test/fixture-base", {"peft_type": "LORA"})
    again = write_adapter({MODULE: pair}, tmp_path, "test/fixture-base", {"peft_type": "LORA"})
    assert record["refused"] is False
    assert again["refused"] is True
    assert "already holds" in again["reason"]
    # The written content is not replaced by the refused call.
    assert hashlib.sha256((tmp_path / "adapter_model.safetensors").read_bytes()).hexdigest() == record["sha256"]


def test_a_module_the_model_does_not_have_is_named_as_not_applied(tmp_path):
    W = base_weight()
    pair = lora_pair(W, unit(1), 1.0, None, "none")
    write_adapter({MODULE: pair}, tmp_path, "test/fixture-base", {"peft_type": "LORA"})
    out = apply_adapter(FakeModel(["model.layers.1.mlp.down_proj"]), tmp_path)
    # The key names a module the model does not have, so the run edited nothing there.
    assert out["applied"] == []
    assert out["missing"] == [{"module": MODULE, "reason": "the model does not have the module the key names"}]
    assert out["config"]["base_model_name_or_path"] == "test/fixture-base"


def test_a_key_with_no_pair_is_named_as_not_applied(tmp_path):
    from safetensors.torch import save_file

    W = base_weight()
    pair = lora_pair(W, unit(1), 1.0, None, "none")
    save_file({f"base_model.model.{MODULE}.lora_A.weight": pair["lora_A"]},
              str(tmp_path / "adapter_model.safetensors"))
    out = apply_adapter(FakeModel([MODULE]), tmp_path)
    # A reader that finds an A side without its B side has no delta to add, so it names the pair as not read
    # instead of adding a zero (issue #149).
    assert out["applied"] == []
    assert out["missing"] == [{"module": MODULE, "reason": "the adapter has no pair for the side"}]


def test_the_adapter_applies_the_same_weight_the_merged_path_writes(tmp_path):
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, r, 1.0, None, "none")
    write_adapter({MODULE: pair}, tmp_path, "test/fixture-base", {"peft_type": "LORA"})
    model = FakeModel([MODULE], W.clone())
    out = apply_adapter(model, tmp_path)
    assert len(out["applied"]) == 1
    assert out["applied"][0]["rank"] == 1
    assert "the pair the adapter wrote" in out["applied"][0]["read_on"]
    assert torch.allclose(model._named[MODULE].weight, merged(W, r, 1.0, None, "none"), atol=width(W))
