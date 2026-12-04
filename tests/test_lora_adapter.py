"""The edit as a LoRA pair, and what the record can say about representing it (issue #149).

A rank-k projection is exactly a rank-k LoRA delta, so the tests read the pair against the merged path on the
same base. A row rescale is not a low-rank term, so the record names the rank the representation would need and
the error the pair leaves. The tests do not load a model: the pair, the written adapter, and the reader are read
on tensors the tests wrote. The device a reader writes on is named as the device the fake model's weight sits on,
which is CPU on this host; the offloaded case is read through the hook map the forward uses, so no card is needed
for it either.
"""

from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ablator.adapter_export import (
    apply_adapter,
    lora_pair,
    pairs_for_model,
    read_config,
    write_adapter,
)
from ablator.cli import _artifact_producer, _rows_read_from, _unmeasured_reason
from ablator.edit.weights import edited_weight

H = 8
MODULE = "model.layers.0.mlp.down_proj"
BASE = {"model": "test/fixture-base", "requested_revision": "main", "resolved_revision": "abc123"}
STORAGE = 1e-2


def base_weight(seed=0):
    torch.manual_seed(seed)
    return torch.randn(H, H, dtype=torch.bfloat16)


def unit(seed, shape=H):
    torch.manual_seed(seed)
    dims = shape if isinstance(shape, tuple) else (shape,)
    d = torch.randn(*dims, dtype=torch.float32)
    return d / d.norm(dim=-1, keepdim=True)


def seg(rows, alpha, label="rows"):
    """One pass: the set of rows it applies and the strength it runs at (issue #149)."""
    return {"label": label, "rows": rows, "alpha": alpha}


def record_seg(rows, attn, mlp, label="rows"):
    """One pass as the record names it: the alphas the run chose per kind, before the layer's kernel weight is
    read against them (issue #149, PR #165 review round 1)."""
    return {"label": label, "rows": rows, "alpha_attn": attn, "alpha_mlp": mlp}


def merged(W, r, alpha, gamma, norm_mode):
    """The weight the merged path writes, read in the weight's own dtype (issue #97, #149)."""
    gain = gamma.to(W.dtype) if gamma is not None else None
    return edited_weight(W, r.to(W.dtype), alpha, gain, norm_mode)


def merged_passes(W, segments, gamma, norm_mode):
    """The weight the merged path writes when the passes run in order, each on the weight the one before left."""
    out = W
    for s in segments:
        out = merged(out, s["rows"], s["alpha"], gamma, norm_mode)
    return out


def pair_weight(pair):
    """The weight a reader gets when it applies the pair to the base the pair was read on (PEFT applies B @ A)."""
    return pair["lora_B"] @ pair["lora_A"]


def width(W):
    """The precision bf16 can carry for this tensor. A pair that agrees inside this width is called exact, so
    the test cannot ask for a digit-by-digit match the storage cannot hold (issue #97, #149)."""
    return STORAGE * max(1.0, float(W.abs().max()))


class LazyMap:
    """A hook map that is not a dict: the offload path reads its entries through the rekey, and an assignment
    into it is not the write the hook would see (issue #154, PR #165 review round 2)."""

    def __init__(self, entries):
        self.entries = entries

    def __getitem__(self, name):
        return self.entries[name]


class FakeHook:
    """The hook map the forward reads for an offloaded weight, named by the test as the map it weighed on."""

    def __init__(self, weights_map, offload_buffers=False, place_submodules=False):
        self.weights_map = weights_map
        self.offload_buffers = offload_buffers
        self.place_submodules = place_submodules


class FakeModel:
    """A model the reader can resolve module names against, so a key that names nothing is named (issue #149)."""

    def __init__(self, names, W=None, hook=None):
        # The gain lookup reads the architecture name, so the fake names a pre-norm architecture and no gain is
        # folded into the pair here (issue #149).
        self.config = SimpleNamespace(model_type="llama")
        self._named = {name: torch.nn.Linear(H, H) for name in names}
        if W is not None:
            self._named[MODULE].weight = torch.nn.Parameter(W, requires_grad=False)
        if hook is not None:
            self._named[MODULE]._hf_hook = hook

    def named_modules(self):
        return self._named.items()

    def get_submodule(self, path):
        return self._named.get(path, self)


def test_the_pair_reproduces_the_weight_the_merged_path_writes():
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    assert pair["exact"] is True
    assert pair["error"] <= width(W)
    assert pair["rank"] == 1
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 1.0, None, "none"), atol=width(W))


def test_a_rank_k_pair_holds_the_whole_basis_the_edit_projected():
    W = base_weight()
    r = unit(3, (2, H))
    pair = lora_pair(W, [seg(r, 0.5)], None, "none")
    assert pair["rank"] == 2
    assert pair["exact"] is True
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 0.5, None, "none"), atol=width(W))


def test_the_pair_reads_the_passes_in_the_order_the_run_ran_them():
    """A staged run applies its second set of rows to the weight the first pass left, so a pair that summed both
    sets on the stored base holds a different term (issue #149, PR #165 review round 1)."""
    W = base_weight()
    r0, r1 = unit(1), unit(4)
    segments = [seg(r0, 0.3, "stage rows 0-1"), seg(r1, 0.7, "stage rows 1-2")]
    pair = lora_pair(W, segments, None, "none")
    assert [p["label"] for p in pair["strength_per_row"]] == ["stage rows 0-1", "stage rows 1-2"]
    assert torch.allclose(W + pair_weight(pair), merged_passes(W, segments, None, "none"), atol=width(W))
    assert pair["strength_per_row"][0]["read_on"] == "the stored weight"
    assert pair["strength_per_row"][1]["read_on"] == "the weight the previous pass left"
    assert pair["strength_per_row"][1]["strength"] == 0.7
    # Rows that are not orthogonal make the two readings differ, so the order is not a detail of the arithmetic.
    one = lora_pair(W, [seg(torch.stack([r0, r1]), 0.5, "one pass")], None, "none")
    assert not torch.allclose(W + pair_weight(one), merged_passes(W, segments, None, "none"), atol=width(W))


def test_a_pre_pair_is_the_projection_of_the_stored_weight():
    """`pre` normalizes each input column and restores its norm, which commutes with the row-side projection, so
    the pair is read on the stored weight and holds the edit exactly, as `none` does (issue #149, issue #258)."""
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "pre")
    assert pair["pair_read_on"] == "the weight as it is stored"
    assert pair["exact"] is True
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 1.0, None, "pre"), atol=width(W))
    assert torch.equal(merged(W, r, 1.0, None, "pre"), merged(W, r, 1.0, None, "none"))


def test_the_post_norm_gain_is_folded_into_the_pair():
    W = base_weight()
    r = unit(1)
    torch.manual_seed(5)
    gamma = torch.rand(H, dtype=torch.float32) + 0.5
    pair = lora_pair(W, [seg(r, 0.7)], gamma, "none")
    assert pair["exact"] is True
    assert torch.allclose(W + pair_weight(pair), merged(W, r, 0.7, gamma, "none"), atol=width(W))


def test_the_column_rescale_is_not_a_low_rank_term():
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "full")
    # The rescale is one term per input column, so the pair cannot hold it at rank 1. The record names what the
    # pair cannot represent and the error it leaves, instead of writing the projection as the weight (issue #258).
    assert pair["exact"] is False
    assert pair["rank"] == 1
    assert pair["rank_required"] == H
    assert pair["error"] > 0.0
    assert "rescales columns" in pair["not_representable"]
    assert pair["factor_read_on"] == "the column norms the edit rescaled back to"


def test_the_pair_writes_only_the_rows_the_record_names():
    """The stored basis is wider than the rank the search chose, so a pair that wrote the whole basis would be
    read as an edit that used the rows past the cap (issue #149, PR #165 review round 1)."""
    W = base_weight()
    basis = unit(3, (3, H))
    chosen = basis[:1]
    pair = pairs_for_model(FakeModel([MODULE], W), [record_seg(chosen, 0.0, 1.0, "rows 0-1")],
                           {"attn": [], "mlp": [MODULE]}, "none", [1.0])[MODULE]
    assert pair["rank"] == 1
    assert torch.allclose(W + pair_weight(pair), merged(W, chosen, 1.0, None, "none"), atol=width(W))
    whole = pairs_for_model(FakeModel([MODULE], W), [record_seg(basis, 0.0, 1.0, "rows 0-3")],
                            {"attn": [], "mlp": [MODULE]}, "none", [1.0])[MODULE]
    assert whole["rank"] == 3
    assert not torch.allclose(whole["lora_A"], pair["lora_A"])


def test_the_pair_takes_each_stage_s_strength_from_that_stage():
    """Two stages that ran at different alphas cannot be read as one alpha over both sets of rows (issue #149,
    PR #165 review round 1). The strength the pair carries is the recorded alpha times the layer's kernel weight,
    which is the number the merged path applied at that layer."""
    W = base_weight()
    r0, r1 = unit(1), unit(4)
    segments = [record_seg(r0, 0.0, 0.2, "stage rows 0-1"), record_seg(r1, 0.0, 0.6, "stage rows 1-2")]
    pair = pairs_for_model(FakeModel([MODULE], W), segments, {"attn": [], "mlp": [MODULE]}, "none", [0.5])[MODULE]
    assert [p["strength"] for p in pair["strength_per_row"]] == [0.1, 0.3]
    assert torch.allclose(W + pair_weight(pair), merged_passes(W, [seg(r0, 0.1), seg(r1, 0.3)], None, "none"),
                          atol=width(W))


def test_a_layer_the_alphas_do_not_reach_has_no_pair_to_write():
    W = base_weight()
    out = pairs_for_model(FakeModel([MODULE], W), [record_seg(unit(1), 1.0, 0.0)],
                          {"attn": [], "mlp": [MODULE]}, "none", [1.0])
    # alpha 0 means the module was untouched, so nothing is written for it (issue #149).
    assert out == {}
    zero_kernel = pairs_for_model(FakeModel([MODULE], W), [record_seg(unit(1), 1.0, 1.0, "rows 0-1")],
                                  {"attn": [], "mlp": [MODULE]}, "none", [0.0])
    assert zero_kernel == {}


def test_the_adapter_is_written_in_the_form_peft_names(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    record = write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    assert record["refused"] is False
    assert record["tensors"] == 2
    assert record["rank_named"] == 1
    assert record["modules"] == [MODULE]
    with safe_open(str(tmp_path / "adapter_model.safetensors"), framework="pt") as f:
        names = sorted(f.keys())
    assert names == [f"base_model.model.{MODULE}.lora_A.weight", f"base_model.model.{MODULE}.lora_B.weight"]
    config = read_config(tmp_path)
    # The base is written as the model name and the resolved commit apart: a commit is not a repository id, so a
    # reader that put one in the model slot resolves another repository (issue #70, #157, PR #165 review round 1).
    assert config["base_model_name_or_path"] == "test/fixture-base"
    assert config["base_revision"] == "abc123"
    assert config["r"] == 1
    # PEFT scales a pair by lora_alpha / r, and the pair already carries the strength, so the scaling has to come
    # out as one. A config that left the field out would default to 8 and apply a different edit (issue #149,
    # PR #165 review round 1).
    assert config["lora_alpha"] == 1
    assert record["lora_alpha_read_as"] == "the rank, so the scaling is one"
    assert config["target_modules"] == [MODULE]
    # The content is read back as the hash the write recorded, not as the size it wrote (issue #150).
    digest = hashlib.sha256((tmp_path / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert record["sha256"] == digest


def test_the_scaling_a_reader_applies_is_one(tmp_path):
    """A reader that takes PEFT's scaling literally gets the same weight as the pair alone, so the written alpha
    has to be the rank it is read at (issue #149, PR #165 review round 1)."""
    W = base_weight()
    r = unit(3, (2, H))
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    config = read_config(tmp_path)
    assert config["lora_alpha"] / config["r"] == 1.0
    model = FakeModel([MODULE], W.clone())
    out = apply_adapter(model, tmp_path, BASE)
    assert torch.allclose(model._named[MODULE].weight, merged(W, r, 1.0, None, "none"), atol=width(W))
    assert out["config"]["lora_alpha"] == out["config"]["r"]


def test_an_adapter_dir_that_already_holds_files_is_refused(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    record = write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    again = write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    assert record["refused"] is False
    assert again["refused"] is True
    assert "already holds" in again["reason"]
    # The written content is not replaced by the refused call.
    assert hashlib.sha256((tmp_path / "adapter_model.safetensors").read_bytes()).hexdigest() == record["sha256"]


def test_a_module_the_model_does_not_have_is_named_as_not_applied(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    out = apply_adapter(FakeModel(["model.layers.1.mlp.down_proj"]), tmp_path, BASE)
    # The key names a module the model does not have, so the run edited nothing there.
    assert out["applied"] == []
    assert out["missing"] == [{"module": MODULE, "reason": "the model does not have the module the key names"}]
    assert out["config"]["base_model_name_or_path"] == "test/fixture-base"


def test_a_key_with_no_pair_is_named_as_not_applied(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    save_file({f"base_model.model.{MODULE}.lora_A.weight": pair["lora_A"].contiguous()},
              str(tmp_path / "adapter_model.safetensors"))
    with open(tmp_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump({"base_model_name_or_path": BASE["model"], "base_revision": BASE["resolved_revision"]}, f)
    out = apply_adapter(FakeModel([MODULE]), tmp_path, BASE)
    # A reader that finds an A side without its B side has no delta to add, so it names the pair as not read
    # instead of adding a zero (issue #149).
    assert out["applied"] == []
    assert out["missing"] == [{"module": MODULE, "reason": "the adapter has no pair for the side"}]


def test_a_pair_whose_shape_does_not_match_the_module_is_named_as_not_applied(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    save_file({f"base_model.model.{MODULE}.lora_A.weight": torch.nn.Linear(H, H + 1).weight.contiguous(),
               f"base_model.model.{MODULE}.lora_B.weight": pair["lora_B"].contiguous()},
              str(tmp_path / "adapter_model.safetensors"))
    with open(tmp_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump({"base_model_name_or_path": BASE["model"], "base_revision": BASE["resolved_revision"]}, f)
    model = FakeModel([MODULE], W.clone())
    before = model._named[MODULE].weight.clone()
    out = apply_adapter(model, tmp_path, BASE)
    assert out["applied"] == []
    assert "no shape to land on" in out["missing"][0]["reason"]
    # A product that happens to have a shape is not the pair this run wrote, so nothing is added.
    assert torch.equal(model._named[MODULE].weight, before)


def test_an_adapter_written_against_another_base_is_refused_before_any_weight_changes(tmp_path):
    W = base_weight()
    pair = lora_pair(W, [seg(unit(1), 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    model = FakeModel([MODULE], W.clone())
    before = model._named[MODULE].weight.clone()
    other = {"model": "test/other-base", "resolved_revision": "def456"}
    out = apply_adapter(model, tmp_path, other)
    assert out["refused"] is True
    assert out["applied"] == []
    assert out["base_check"]["same_base"] is False
    assert "another base" in out["base_check"]["read_as"]
    assert torch.equal(model._named[MODULE].weight, before)
    # The same base as the run read is read as the same edit, and the weight does change there.
    same = apply_adapter(FakeModel([MODULE], W.clone()), tmp_path, BASE)
    assert same["base_check"]["same_base"] is True
    assert len(same["applied"]) == 1


def test_the_delta_is_written_on_the_device_the_weight_sits_on(tmp_path):
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    model = FakeModel([MODULE], W.clone())
    out = apply_adapter(model, tmp_path, BASE)
    # The file reader returns the pair on CPU, so the record names the device the weight was on: CPU here, and a
    # CUDA load on a host with a card would name that card.
    assert out["applied"][0]["device_read_on"] == "cpu"
    assert torch.allclose(model._named[MODULE].weight, merged(W, r, 1.0, None, "none"), atol=width(W))


def test_an_offloaded_weight_is_written_through_the_hook_map_the_forward_reads(tmp_path):
    """The parameter of an offloaded module is meta, so replacing it would leave the forward reading the map.
    The pair goes into the map the same way the edit path does (issue #154, #125, PR #165 review round 1)."""
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    map_entry = W.clone()
    # The hook looks its weight up by the name the module is addressed by inside the hook, which is `weight`.
    model = FakeModel([MODULE], torch.nn.Parameter(torch.empty_like(W, device="meta")),
                      hook=FakeHook({"weight": map_entry}))
    out = apply_adapter(model, tmp_path, BASE)
    assert len(out["applied"]) == 1
    assert "hook map" in out["applied"][0]["wrote_into"]
    assert "weight" in out["applied"][0]["wrote_into"]
    # The map entry is read back through the hook, not through the variable the test wrote into, so the reading is
    # the one the forward takes.
    assert torch.allclose(model._named[MODULE]._hf_hook.weights_map["weight"],
                          merged(W, r, 1.0, None, "none"), atol=width(W))
    # The meta parameter was not replaced by a tensor the forward would not read.
    assert model._named[MODULE].weight.device.type == "meta"
    no_hook = FakeModel([MODULE], torch.nn.Parameter(torch.empty_like(W, device="meta")))
    refused = apply_adapter(no_hook, tmp_path, BASE)
    assert refused["applied"] == []
    assert "no hook map" in refused["missing"][0]["reason"]


def test_an_adapter_export_is_not_read_as_the_artifact_producer():
    """A run that saved merged artifacts and then exported an adapter still has the save as its producer, because
    the adapter export wrote no artifact (issue #149, PR #165 review round 1)."""
    events = [{"event": "edit", "status": "ok", "details": {}},
              {"event": "save", "status": "ok", "details": {"model": "test/fixture-base"}},
              {"event": "export", "status": "ok", "details": {"format": "adapter", "model": "test/other-base"}}]
    assert _artifact_producer(events) == {"model": "test/fixture-base"}
    # A failed write establishes no producer, and an event that wrote no artifact names none either.
    assert _artifact_producer([{"event": "export", "status": "error", "details": {"format": "adapter"}}]) == {}
    assert _artifact_producer([{"event": "export", "status": "ok",
                                "details": {"format": "merged", "model": "test/fixture-base"}}]) == {
        "format": "merged", "model": "test/fixture-base"}


def test_the_adapter_applies_the_same_weight_the_merged_path_writes(tmp_path):
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    model = FakeModel([MODULE], W.clone())
    out = apply_adapter(model, tmp_path, BASE)
    assert len(out["applied"]) == 1
    assert out["applied"][0]["rank"] == 1
    assert "the pair the adapter wrote" in out["applied"][0]["read_on"]
    assert torch.allclose(model._named[MODULE].weight, merged(W, r, 1.0, None, "none"), atol=width(W))


def test_a_stage_that_ran_at_zero_for_one_kind_keeps_its_rows():
    """A stage can run at zero on the attention side and nonzero on the MLP side, so the pair keeps both stages'
    rows for every module it writes. The config names one rank, and a module that dropped its rows would be read
    at a rank the adapter does not hold (issue #149, PR #165 review round 2)."""
    W = base_weight()
    r0, r1 = unit(1), unit(4)
    pair = pairs_for_model(FakeModel([MODULE], W), [record_seg(r0, 0.0, 0.2, "stage rows 0-1"),
                                                    record_seg(r1, 0.1, 0.0, "stage rows 1-2")],
                           {"attn": [], "mlp": [MODULE]}, "none", [1.0])[MODULE]
    zero = [p for p in pair["strength_per_row"] if not p["applied"]]
    assert len(zero) == 1 and zero[0]["strength"] == 0.0
    assert pair["rank"] == 2
    # The zero pass took nothing from the weight, so the pair's delta is the term the run measured.
    assert torch.allclose(W + pair_weight(pair), merged(W, r0, 0.2, None, "none"), atol=width(W))


def test_every_module_the_adapter_holds_carries_the_same_number_of_rows(tmp_path):
    W = base_weight()
    first = lora_pair(W, [seg(unit(1), 1.0), seg(unit(4), 0.0)], None, "none")
    second = lora_pair(W, [seg(unit(2), 0.5), seg(unit(5), 0.0)], None, "none")
    record = write_adapter({MODULE: first, "model.layers.1.mlp.down_proj": second}, tmp_path, BASE,
                           {"peft_type": "LORA"})
    assert record["rank_named"] == 2
    assert record["rank_uniform"] is True
    assert record["not_uniform_note"] is None
    assert len(record["zero_terms"]) == 2
    with safe_open(str(tmp_path / "adapter_model.safetensors"), framework="pt") as f:
        for n in f.keys():  # noqa: SIM118 — the handle is not a dict; its key list is the reader's interface
            side = n.split(".lora_")[1][:1]
            t = f.get_tensor(n)
            assert (t.shape[0] if side == "A" else t.shape[1]) == 2


def test_an_export_that_reaches_no_module_writes_no_pair(tmp_path):
    """The alphas can reach nothing, so the record names the case as nothing written instead of creating a dir
    the next call would read as an adapter it did not write (issue #149, PR #165 review round 2)."""
    record = write_adapter({}, tmp_path, BASE, {"peft_type": "LORA"})
    assert record["refused"] is False
    assert record["written"] == []
    assert record["created_dir"] is False
    assert list(tmp_path.iterdir()) == []


def test_the_rescale_is_reduced_in_float32_as_the_merged_path_reduces_it():
    """The factor is read on the column norms, and a reduced-precision weight rounds that reduction in its own dtype.
    The pair has to take the factor from the same float32 reduction the merged path uses, or a staged pass would
    build its pair on a weight the run did not write (issue #97, PR #165 review round 2)."""
    from ablator.edit.weights import _col_norms as col_norms
    from ablator.edit.weights import project_out_rows

    torch.manual_seed(7)
    W = (torch.randn(H, H, dtype=torch.float32) * 1e3).to(torch.float16)
    # The row is read at the precision the projection runs in, so the pair holds the normalization the run
    # stored, not the float16 copy of it (issue #299).
    r = unit(1)
    # The dtype's own reading of the same columns is a different number, so the test names which reduction is
    # read.
    assert not torch.equal(W.norm(dim=0).to(torch.float32), col_norms(W))
    pair = lora_pair(W, [seg(r, 1.0)], None, "full")
    # The factor is read on the projection as the edit computed it, before the storage rounding (issue #299),
    # so the pair's factor is compared against the un-rounded projection rather than the number the write holds.
    expected = col_norms(W) / col_norms(project_out_rows(W, r, 1.0, cast=False)).clamp_min(1e-12)
    assert pair["factor_read_at"] == "the column norms reduced in float32, as the merged path reduces them"
    assert pair["factors_per_pass"][0] == [round(float(v), 8) for v in expected]
    assert pair["exact"] is False


def test_a_lazy_hook_map_is_read_through_the_rekey(tmp_path):
    """An offload map is often a lazy reader rather than a dict, so assigning into it is not the write the hook
    would see. The pair goes into the entry the forward reads (issue #154, #125, PR #165 review round 2)."""
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})
    # The rekey asks the map for each tensor the module holds, so the fake map carries the module's own name.
    lazy = LazyMap({"weight": W.clone(), "bias": torch.nn.Linear(H, H).bias.clone()})
    model = FakeModel([MODULE], torch.nn.Parameter(torch.empty_like(W, device="meta")),
                      hook=FakeHook(lazy))
    out = apply_adapter(model, tmp_path, BASE)
    assert len(out["applied"]) == 1
    assert "weight" in out["applied"][0]["wrote_into"]
    assert torch.allclose(lazy.entries["weight"], merged(W, r, 1.0, None, "none"), atol=width(W))


def test_a_default_rank_is_not_read_as_a_choice():
    """A record that ran without a rank search defaults the rank to one row while the edit applied the whole
    stored basis, so slicing to that default writes a different edit (issue #70, PR #165 review round 2)."""
    used, reason = _rows_read_from({"rank": 1, "rank_trials": None}, 3)
    assert used == 3
    assert "default" in reason and "not a choice" in reason
    assert _rows_read_from({"rank": 1, "rank_trials": 5}, 3)[0] == 1
    assert _rows_read_from({}, 3)[0] == 3
    assert _rows_read_from({"rank": 2, "rank_trials": 4}, 3)[0] == 2


def test_the_refused_adapter_is_the_reason_a_section_names():
    refused = {"refused": True, "reason": "the adapter names a base this run did not read"}
    assert _unmeasured_reason(None, refused) == refused["reason"]
    # The load's own failure is named first, because that is the case that stopped the section (issue #153).
    assert _unmeasured_reason("the class has no output head", refused) == "the class has no output head"
    # A call that read no adapter names no reason for it, because a path the run did not take is not a reading.
    assert _unmeasured_reason(None, None) is None


def test_a_lazy_map_is_installed_before_the_pair_is_written(tmp_path):
    """A map that answers each lookup with a fresh tensor cannot be edited through the copy the rekey made. The
    rekey has to be installed on the hook, or the next forward reads the weight the pair did not change while the
    record names the module as applied (issue #154, #125, PR #165 review round 3)."""
    W = base_weight()
    r = unit(1)
    pair = lora_pair(W, [seg(r, 1.0)], None, "none")
    write_adapter({MODULE: pair}, tmp_path, BASE, {"peft_type": "LORA"})

    class FreshMap(LazyMap):
        def __getitem__(self, name):
            return self.entries[name].clone()  # a lazy reader answers with a new tensor, not the stored one

    fresh = FreshMap({"weight": W.clone(), "bias": torch.nn.Linear(H, H).bias.clone()})
    model = FakeModel([MODULE], torch.nn.Parameter(torch.empty_like(W, device="meta")), hook=FakeHook(fresh))
    out = apply_adapter(model, tmp_path, BASE)
    assert len(out["applied"]) == 1
    assert "rekey" in out["applied"][0]["wrote_into"]
    # The hook now reads the installed map, so the entry it answers with is the tensor the pair changed.
    read_by_forward = model._named[MODULE]._hf_hook.weights_map["weight"]
    assert torch.allclose(read_by_forward, merged(W, r, 1.0, None, "none"), atol=width(W))
    assert not torch.allclose(fresh.entries["weight"], merged(W, r, 1.0, None, "none"), atol=width(W))


def test_a_column_the_projection_removes_entirely_keeps_the_guard_on_the_denominator():
    """A weight column the direction removes entirely leaves no norm to divide by. The guard the merged path puts
    on the denominator is what keeps the factor finite, because a non-finite factor corrupts the next pass's base
    and the error the record reads (issue #97, PR #165 review round 3, issue #258)."""
    from ablator.edit.weights import _col_norms as col_norms
    from ablator.edit.weights import project_out_rows

    torch.manual_seed(9)
    W = torch.randn(H, H, dtype=torch.float32)
    # Column 0 lies along the direction and nothing else does, so the projection removes column 0 entirely and
    # leaves every other column as it was.
    W[0, :] = 0.0
    W[:, 0] = 0.0
    W[0, 0] = 3.0
    r = torch.zeros(H, dtype=torch.float32)
    r[0] = 1.0
    pair = lora_pair(W, [seg(r, 1.0)], None, "full")
    assert all(math.isfinite(v) for v in pair["factors_per_pass"][0])
    assert pair["factors_per_pass"][0][0] == round(float(col_norms(W)[0] / 1e-12), 8)
    # Here the factor is one on every column but the removed one, and the removed column is zero on both sides,
    # so the pair is exact. Without the guard the factor on that column is not a number the record can read.
    assert pair["exact"] is True
    assert pair["error"] <= width(W)
    # The guard is read as the merged path reads it, so the two paths cannot name different factors.
    expected = col_norms(W) / col_norms(project_out_rows(W, r, 1.0)).clamp_min(1e-12)
    assert pair["factors_per_pass"][0] == [round(float(v), 8) for v in expected]
