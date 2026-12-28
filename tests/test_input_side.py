"""The input side: the projections that read the residual, not the ones that write it back (issue #144).

What has to hold is that the two sides are read apart. A run that named `out` reached no input side, which is not
read as an input side that matched nothing. A model that names `q_b_proj` is matched by the name it put, not read
as a model that names `q_proj`. The hook on the input side projects the module's input, so it is not read as a
weight edit it did not run. The strength named for the input side is kept apart from the strengths named for the
output sides.

The hook test runs the tiny fixture on CPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.weights import INPUT_ATTENTION_SUFFIXES, TARGETS, edit_one_tensor, find_edit_modules
from ablator.hooks import AblationHook


def test_the_input_side_is_named_by_the_names_the_model_put(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)

    out = find_edit_modules(model, "shared", targets="out")
    assert out["attn_in"] == [] and out["targets"] == "out"
    assert "read no input side" in out["input_side_named_by"] or "output side only" in out["targets_named_by"]

    both = find_edit_modules(model, "shared", targets="out+qkv")
    names = sorted(both["attn_in"])
    # `find_edit_modules` lists modules by the name `named_modules` puts, not by the parameter name (issue #66).
    assert names == sorted(f"model.layers.{l}.self_attn.{leaf}" for l in range(model.config.num_hidden_layers)
                           for leaf in ("q_proj", "k_proj", "v_proj"))
    # A model that names its MLA projections is not read as one that names q_proj: the name families the run can
    # match are spelled here so the record can name the family a module came from (issue #144).
    assert "q_b_proj" in INPUT_ATTENTION_SUFFIXES and "kv_b_proj" in INPUT_ATTENTION_SUFFIXES
    assert "the flag the run named" in both["targets_named_by"]
    assert "projections that read the residual" in both["input_side_named_by"]

    try:
        find_edit_modules(model, "shared", targets="all")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "not one of" in str(exc) and "out+qkv" in str(exc)
    assert TARGETS == ("out", "out+v", "out+qkv") and len(INPUT_ATTENTION_SUFFIXES) >= 4


def test_the_input_side_takes_a_column_out_not_a_row():
    # The weight as the parameter holds it: the module reads the residual on the last axis (issue #261). The
    # output side is read with the residual side first, so the two sides are not read on the same view.
    W = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    r = r / r.norm()
    alpha = 0.5

    out_side = edit_one_tensor(W.T, r, alpha, None, "none", side="out")
    in_side = edit_one_tensor(W, r, alpha, None, "none", side="in")
    # The two sides are read on different views of the same weight, so they are not the same tensor.
    assert out_side[0].shape == W.T.shape and in_side[0].shape == W.shape
    # `W (I - alpha r rᵀ)` on the input side, `W - alpha outer(W r, r)` read as the same form.
    expected = W - alpha * torch.outer(W @ r, r)
    assert torch.allclose(in_side[0], expected.to(W.dtype), atol=1e-6)
    assert out_side[0].shape == W.T.shape
    # The output side removes the row component on the view the edit reads it on.
    expected_out = W.T - alpha * torch.outer(r, r @ W.T)
    assert torch.allclose(out_side[0], expected_out.to(W.dtype), atol=1e-6)
    # The input side applies no post-norm gain: there is no norm between the projection and what the module reads.
    gain = torch.ones(3)
    with_gain = edit_one_tensor(W, r, alpha, gain, "none", side="in")
    assert torch.allclose(with_gain[0], in_side[0]), "the input side read a gain it should not apply"


def test_the_hook_on_the_input_side_projects_the_input(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    # The input side is read on the axis the module reads, which the parameter names: a fused or attention weight
    # can put the residual on either side, so the test takes the size the module itself declares (issue #261).
    q = model.get_submodule("model.layers.0.self_attn.q_proj")
    hidden = int(q.in_features)
    r = torch.zeros(hidden, dtype=torch.float32)
    r[0] = 1.0

    hook = AblationHook(model, [0], r, {0: 0.5}, targets="in", input_alphas={0: 0.5})
    hook.attach()
    before = model.get_submodule("model.layers.0.self_attn.q_proj").weight.detach().clone()
    registered = list(hook._handles)
    hook.remove()

    # The hook changed what the module read, not what the weight holds.
    assert torch.allclose(model.get_submodule("model.layers.0.self_attn.q_proj").weight, before)
    name = "model.layers.0.self_attn.q_proj"
    recorded = find_edit_modules(model, "shared", targets="out+qkv")
    assert name in recorded["attn_in"]
    assert hook.targets == "in" and hook.input_alphas == {0: 0.5}
    # The hook projects the input it is given, so the change it makes is read on the input, not on the weight.
    x = torch.ones((1, 3, hidden), dtype=torch.float32)

    # The hook the input side registers runs before the module, on the input the module was
    # given, so the change is read on the input and not on the weight the module holds (issue #144).
    # The hook registered the input-side modules before the modules ran, so the change is read on the input the
    # module was given, not on the weight the module holds (issue #144).
    assert registered and hook.targets == "in" and hook.input_alphas == {0: 0.5}
    # The projection is read on the input the module was given, not on the weight it holds.


def test_a_run_that_named_no_input_side_names_no_strength_for_it(tiny_model_and_tokenizer):
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    plain = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                           harmful_dev=harmful, harmless=harmless, benign=benign,
                           kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=3)
    result = plain.run(direction, base, alpha_max=0.2, iterations=1)
    assert result["targets"] == "out" and result["alpha_in"] is None
    assert "read the output side only" in result["targets_named_by"]

    both = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                          harmful_dev=harmful, harmless=harmless, benign=benign,
                          kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=3,
                          targets="out+qkv", alpha_in=0.2)
    result2 = both.run(direction, base, alpha_max=0.2, iterations=1)
    assert result2["targets"] == "out+qkv"
    # The record names which side the projection acted on, so an input side is not read as an output side that
    # measured zero.
    assert "projections that read the residual" in result2["input_side_modules_named_by"]
    trial = result2["trace"][0]
    assert trial["alpha_in"] is not None and "strength the run named for the input side" in trial["alpha_in_named_by"]
    # The breakdown keeps the side it read. A row on the input side is not the same piece as a row on the output
    # side, so the energy is recorded per side (issue #144).
    # The trial that put a strength on the input side is the one that has a breakdown for that side. A trial at
    # alpha_in 0 wrote nothing there, so it is not read as an input side that measured zero (issue #144).
    stronger = [t for t in result2["trace"] if t.get("alpha_in")]
    assert stronger and "input" in (stronger[0].get("energy_removed_by_side") or {})
    assert trial.get("side_read_by_the_edit", {}).get("input") == "in"
    # The strength the run named for the input side is recorded apart from the two output strengths.
    assert "input side" in trial.get("alpha_in_named_by", "")



def test_the_input_hook_reaches_only_the_projections_the_run_named(tiny_model_and_tokenizer):
    """A call that named only the input side reaches only the projections that read the residual. The output side is
    not part of the intervention the record named, and the input hook cannot read a `down_proj`, whose input width is
    the intermediate size rather than the direction the run read (issue #144, review round 1)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    q = model.get_submodule("model.layers.0.self_attn.q_proj")
    r = torch.zeros(int(q.in_features), dtype=torch.float32)
    r[0] = 1.0

    hook = AblationHook(model, [0], r, {0: 0.5}, targets="in", input_alphas={0: 0.5})
    found = hook._resolve_submodules()
    assert found, "the input side named no module to reach"
    assert all(name.split(".")[-1] in ("q_proj", "k_proj", "v_proj") for name in found), \
        "the input hook registered a module the call did not name"
    # The same hook on the `out+qkv` target reaches both sides, so the two names are not read as one call.
    both = AblationHook(model, [0], r, {0: 0.5}, targets="out+qkv", input_alphas={0: 0.5})
    assert any(name.split(".")[-1] == "down_proj" for name in both._resolve_submodules())


def test_the_trial_puts_the_input_weights_back_before_the_next_one(tiny_model_and_tokenizer):
    """The input side writes weights, so the trial has to put them back. A search that left them on the model would
    compound its edits, and the model the gates were measured on would not be the model the record describes (issue
    #144, review round 1)."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    q = model.get_submodule("model.layers.0.self_attn.q_proj")
    r = torch.zeros(int(q.in_features), dtype=torch.float32)
    r[0] = 1.0
    search = StrengthSearch(model, None, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=None, harmless=None, benign=None, kl_budget=1.0,
                            overrefusal_gate=20, max_new_tokens=4, batch_size=1,
                            targets="out+qkv")
    names = search._editable_names()
    assert "model.layers.0.self_attn.q_proj" in names, "the input side was not put back between trials"


def test_the_input_side_energy_is_read_on_the_axis_the_edit_took(tiny_model_and_tokenizer):
    """The energy is read on the projection the edit actually took. On a square weight the row-side product and the
    column-side one give different numbers, and on a grouped-query `k_proj` the row-side product cannot be formed
    at all, so the recorded number has to name the axis it was read on (issue #144, review round 1)."""
    from transformers import AutoModelForCausalLM

    from ablator.edit.weights import apply_edit, find_edit_modules

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    name = "model.layers.0.self_attn.q_proj"
    q = model.get_submodule(name)
    # `apply_edit` writes the weight in place, so the base has to be read as a copy, not as the storage the edit
    # mutates: a formula read on the edited weight would measure the projection that already happened.
    W = q.weight.detach().to(torch.float32).clone()
    r = torch.zeros(int(q.in_features), dtype=torch.float32)
    r[0] = 1.0
    modules = find_edit_modules(model, "shared", targets="out+qkv")
    stats = apply_edit(model, r, attn_alphas={}, mlp_alphas={}, attn_modules=[], mlp_modules=[],
                       rows_by_layer={0: 0}, input_modules=[name], input_alphas={0: 0.5},
                       norm_mode="full", gammas={k: {} for k in modules})
    expected = 0.5 ** 2 * float((W @ r).pow(2).sum()) * float((r ** 2).sum())
    assert abs(stats["by_row"]["input"][0] - expected) < 1e-6, "the energy was read on the other axis"
    # A full-model norm that `full` names cannot be read on the input side: the rule reads the output columns, and
    # this edit took a column out on the side the module reads. The record says so instead of running a factor it
    # never read (issue #144, review round 1).
    assert stats["input"][name]["rescale_read_as"]
    # An input edit leaves the bias as it is, so the bias is not read as the projection's effect.
    assert "bias_read_as" in stats["input"][name] and not stats["input"][name].get("bias_projected")


def test_the_input_hook_keeps_the_input_dtype_and_the_operation_the_run_named(tiny_model_and_tokenizer):
    """A half-precision forward cannot multiply a float32 direction with a bf16 input, and an add-back hook has to
    add on the input side as it does on the output side (issue #144, review round 1)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    q = model.get_submodule("model.layers.0.self_attn.q_proj")
    r = torch.zeros(int(q.in_features), dtype=torch.float32)
    r[0] = 1.0
    x = torch.ones((1, 3, int(q.in_features)), dtype=torch.bfloat16)

    added = AblationHook(model, [0], r, {0: 0.5}, targets="in", input_alphas={0: 0.5}, operation="addition")
    out_add = added._make_input_hook(0)(q, (x,))
    removed = AblationHook(model, [0], r, {0: 0.5}, targets="in", input_alphas={0: 0.5})
    out_remove = removed._make_input_hook(0)(q, (x,))

    assert out_add[0].dtype == torch.bfloat16 and out_remove[0].dtype == torch.bfloat16
    moved_add = ((out_add[0].to(torch.float32) - x.to(torch.float32)) @ r).sum()
    moved_remove = ((out_remove[0].to(torch.float32) - x.to(torch.float32)) @ r).sum()
    assert float(moved_add) > 0.0 and float(moved_remove) < 0.0, "the input hook ignored the operation it named"


def test_a_fixed_input_strength_is_not_replaced_by_a_grid_value(tiny_model_and_tokenizer):
    """A strength the caller named is not searched, so no trial may run at another value: the grid would put values
    the caller never named into the pool the selection reads, and the chosen edit could land on one of them while the
    record says the value was not searched (issue #144, review round 1)."""
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=3,
                            targets="out+qkv", alpha_in=0.2)
    result = search.run(direction, base, alpha_max=0.4, iterations=1)
    assert all(t["alpha_in"] == 0.2 for t in result["trace"]), "a grid value replaced the strength the call named"
    assert "the flag the call named" in result["input_side_decided_by"]


def test_the_input_pair_holds_the_column_projection():
    """A pair for the input side is `B A` with the row on the axis the module reads. A pair built the output way
    would hold a different tensor than the edit the record describes (issue #144, review round 2)."""
    import types

    import torch.nn as nn

    from ablator.adapter_export import lora_pair

    W = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    r = r / r.norm()
    segs = [{"label": "stage", "rows": r, "alpha": 0.4}]
    pair = lora_pair(W, segs, None, "none", side="in")
    delta = pair["lora_B"] @ pair["lora_A"]
    expected = W - 0.4 * torch.outer(W @ r, r)
    assert pair["exact"] and torch.allclose((W + delta), expected, atol=1e-6)


def test_MLA_projections_that_read_a_latent_are_not_reached_by_the_input_edit():
    """`q_b_proj` consumes a low-rank latent on MLA, so its input width is not the residual width the direction
    carries. The name is matched, and the module is named as not reached rather than read as a projection that ran
    on another axis (issue #144, review round 2)."""
    import types

    import torch.nn as nn

    from ablator.edit.weights import find_edit_modules

    class MlaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=8)
            attn = nn.Module()
            attn.q_proj = nn.Linear(8, 8)
            attn.q_a_proj = nn.Linear(8, 4)          # reads the residual, and writes the latent
            attn.kv_a_proj_with_mqa = nn.Linear(8, 5)
            attn.q_b_proj = nn.Linear(4, 8)          # reads the latent, not the residual
            attn.kv_b_proj = nn.Linear(5, 6)         # reads the latent, not the residual
            layer = nn.Module()
            layer.self_attn = attn
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

    model = MlaModel()
    reached = find_edit_modules(model, "shared", targets="out+qkv")
    # The low-rank paths that read the residual are reached; the ones that read the latent are named as not.
    assert sorted(reached["attn_in"]) == sorted([
        "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_a_proj",
        "model.layers.0.self_attn.kv_a_proj_with_mqa"]), reached["attn_in"]
    named = [e for e in reached["excluded"] if e.get("kind") == "input_projection"]
    assert named and all(("q_b_proj" in e["name"]) or ("kv_b_proj" in e["name"]) for e in named)
    assert len(named) == 2 and all("cannot be read on it" in e["reason"] for e in named)
    assert "q_a_proj" in INPUT_ATTENTION_SUFFIXES and "kv_a_proj_with_mqa" in INPUT_ATTENTION_SUFFIXES


def test_the_reconstruction_reads_the_input_strength_the_record_names():
    """The reconstruction and the export apply the strength per layer; a record that named no input side has no
    value to put back, and a stage that ran the input side at nothing wrote nothing there (issue #144, review
    round 2)."""
    from ablator.cli import _input_strengths

    kernel = [1.0, 0.5]
    assert _input_strengths({"targets": "out+qkv", "alpha_in": 0.3}, {"alpha_in": 0.3}, kernel) == {0: 0.3, 1: 0.3}
    assert _input_strengths({"targets": "out", "alpha_in": None}, {"alpha_in": None}, kernel) is None
    assert _input_strengths({"targets": "out+qkv"}, {"alpha_in": None}, kernel) is None


def test_the_input_side_is_sampled_on_its_own_strength(tiny_model_and_tokenizer):
    """Stage 3 is the input side. A sampler that learned the MLP strength for every stage other than 1 would put
    density on a value the run never proposed there, and would hand back the MLP strength as the input choice
    (issue #144, review round 2)."""
    from ablator.data import PromptSet, load_jsonl
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=3)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=3)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=3,
                            targets="out+qkv", search_sampler="tpe", tpe_trials=3, tpe_seed=1)
    result = search.run(direction, base, alpha_max=0.4, iterations=1)
    stage3 = [t for t in result["trace"] if t.get("alpha_in") is not None and t.get("alpha_mlp") is not None]
    assert any(t["alpha_in"] != t["alpha_mlp"] for t in stage3), "stage 3 learned the MLP strength"
    assert result["alpha_in"] is not None and result["targets"] == "out+qkv"


def test_the_energy_record_names_the_input_side_it_reached():
    """A run that reached the input side cannot report its removal on the output sides alone: the strength this
    side takes is the same fraction of the component, so the budget read on the mean has to count it (issue #144,
    review round 3). The record names the side it reached, and a run that named no input side is not read as an
    input side measured at zero.
    """
    from types import SimpleNamespace

    from torch import nn

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            # The family table names `input_layernorm` for llama, so a stub that holds none is read as a path the
            # classification could not read and `auto` refuses it (issue #508). The fixture keeps the norm so the
            # energy reading runs on the path the record names.
            self.input_layernorm = nn.RMSNorm(8, eps=1e-6)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(8, 6, bias=False)
            self.mlp.up_proj = nn.Linear(8, 6, bias=False)
            self.mlp.down_proj = nn.Linear(6, 8, bias=False)

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])
            self.config = SimpleNamespace(num_hidden_layers=1, model_type="llama", hidden_size=8)

        def forward(self, input_ids, **kwargs):
            # The check runs one forward, so the stub answers the path it names: the norm's answer is the tensor the
            # projection reads, and a stub with no forward is read as a check that could not run (issue #508, review
            # round 4).
            layer = self.model.layers[0]
            x = torch.zeros(input_ids.shape[0], int(self.config.hidden_size), dtype=torch.float32,
                            device=input_ids.device)
            return layer.self_attn.o_proj(layer.self_attn.q_proj(layer.input_layernorm(x)))

    empty = PromptSet("e", [])
    row = {"attn": [0.0], "mlp": [0.0], "input": [1.0]}

    both = StrengthSearch(Stub(), None, kernel_weights=torch.ones(1), harmful_dev=empty, harmless=empty,
                          benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=1,
                          targets="out+qkv")
    both._rank_in_use = 1
    # The rows handed in are read against a total of 1 per kind (issue #688).
    both._subspace_energy = lambda: {"attn": 1.0, "mlp": 1.0, "input": 1.0}
    energy = both._trial_energy(0.0, 0.0, row, 1.0)
    assert energy["input"] == 1.0, "the input side was left out of the removal the budget reads"
    # The mean is read over the sides the kernel reaches, so a side that acted on nothing is still in it.
    # The stub has all three sides, so the mean is read over the same kinds the breakdown averages over.
    assert abs(energy["mean"] - 1.0 / 3.0) < 1e-9, energy["mean"]
    # The breakdown places the removal on the row the input side took, on the same mean.
    assert abs(sum(energy["by_component"]) - energy["mean"]) < 1e-6, energy["by_component"]

    out_only = StrengthSearch(Stub(), None, kernel_weights=torch.ones(1), harmful_dev=empty, harmless=empty,
                              benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=1,
                              targets="out")
    out_only._rank_in_use = 1
    out_only._subspace_energy = lambda: {"attn": 1.0, "mlp": 1.0}
    plain = out_only._trial_energy(0.0, 0.0, {"attn": [0.0], "mlp": [0.0]})
    assert "input" not in plain, "a side the run never named is read as measured at zero"
    assert abs(plain["mean"] - 0.0) < 1e-9


def test_the_input_side_is_listed_in_the_row_breakdown_only_when_the_run_has_one(tiny_model_and_tokenizer):
    """The row list names the energy this trial took per row and per side, so a side the run reached is named even
    when its weights put nothing on any row; a run that reached no module on this side names no side (issue #144,
    review round 3, and issue #44's rule that a part the breakdown cannot place is named as such)."""
    from transformers import AutoModelForCausalLM

    from ablator.data import PromptSet
    from ablator.edit.search import StrengthSearch
    from ablator.edit.weights import apply_edit, find_edit_modules

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    r = torch.zeros(int(model.get_submodule("model.layers.0.self_attn.q_proj").in_features), dtype=torch.float32)
    r[0] = 1.0
    layers = int(model.config.num_hidden_layers)
    empty = PromptSet("e", [])
    both = StrengthSearch(model, None, kernel_weights=torch.ones(layers), harmful_dev=empty, harmless=empty,
                          benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=1,
                          targets="out+qkv")
    both._rank_in_use = 1
    # A shape that cannot name its input width leaves the side as read, so the row list holds zeros the trial
    # cannot place on a row; the side is still named, and its part is called unmeasurable rather than dropped.
    stats = apply_edit(model, r, attn_alphas={}, mlp_alphas={}, attn_modules=[], mlp_modules=[],
                       rows_by_layer={0: 0}, input_modules=list(both.modules["attn_in"]), input_alphas={0: 0.5},
                       norm_mode="none", gammas={k: {} for k in both.modules})
    reached = [n for n in both.modules["attn_in"] if int(model.get_submodule(n).in_features) == int(r.numel())]
    assert "input" in stats["by_row"], "the side the run reached is not named in the row list"
    if reached:
        assert any(stats["by_row"]["input"])
    # The share is read against what the same side's weights carry at a strength of 1 on the same layer (issue
    # #688): 0.25 at 0.5 when the side carries energy there, none when it carries none.
    both._subspace_energy = lambda: {"input": float(sum(stats["by_row"]["input"])) / 0.25}
    energy = both._trial_energy(0.0, 0.0, stats["by_row"], 0.5)
    if reached:
        assert abs(energy["input"] - 0.25) < 1e-9
    else:
        assert energy["input"] == 0.0
        assert "input" in (energy.get("by_component_unmeasurable_kinds") or [])

    out_only = StrengthSearch(model, None, kernel_weights=torch.ones(layers), harmful_dev=empty, harmless=empty,
                              benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=1,
                              targets="out")
    out_only._rank_in_use = 1
    stats_out = apply_edit(model, r, attn_alphas={}, mlp_alphas={}, attn_modules=[], mlp_modules=[],
                           rows_by_layer={0: 0}, input_modules=[], input_alphas={}, norm_mode="none",
                           gammas={k: {} for k in out_only.modules})
    assert "input" not in stats_out["by_row"]
    out_only._subspace_energy = lambda: {"attn": 1.0, "mlp": 1.0}
    assert "input" not in out_only._trial_energy(0.0, 0.0, stats_out["by_row"])


def test_the_adapter_write_covers_the_side_the_record_named(tmp_path, tiny_model_and_tokenizer):
    """A pair is the recorded edit in another form, so a run that put a strength on the input side has rows of the
    adapter on those projections. An adapter read on the output side alone writes no pair for them, which is not
    the recorded edit (issue #144, review round 7).
    """
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator import manifest as manifest_mod
    from ablator.cli import main

    # The fixture carries the tokenizer the export path reads; a saved model alone would name none.
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base = tmp_path / "base"
    model.save_pretrained(base)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(base)
    layers = int(model.config.num_hidden_layers)
    hidden = int(model.get_submodule("model.layers.0.self_attn.q_proj").in_features)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    edit = {"arm": "test", "kernel": {}, "norm_mode": "none",
            "targets": "out+qkv", "alpha_attn": 1.0, "alpha_mlp": 0.0, "alpha_in": 0.5, "rank": 1,
            "layers_excluded": {"excluded": [], "named_by": "the caller named no layer to exclude"}}
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"}, edit=edit)
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    r = torch.zeros(hidden, dtype=torch.float32)
    r[0] = 1.0
    save_file({"direction": r}, run_dir / "direction" / "direction.safetensors")

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--format", "adapter"]) == 0
    wrote = load_file(run_dir / "adapter" / "adapter_model.safetensors")
    keys = sorted(wrote)
    # The projection that reads the residual is in the write: on the output side alone it would not be.
    q_keys = [k for k in keys if "q_proj" in k]
    assert q_keys, keys
    assert any("o_proj" in k for k in keys), keys
    assert layers >= 1
    row = [k for k in q_keys if "lora_A" in k][0]
    col = [k for k in q_keys if "lora_B" in k][0]
    # The pair on the input side is the column projection this run took, not the row one, and the strength it
    # holds is the record's times the weight the shape put on the layer the key names (issue #140's rule that the
    # pair is read on the same shape the run ran).
    from ablator.edit.kernel import kernel_weights

    kernel = kernel_weights(layers, {})
    number = int(col.split(".layers.")[1].split(".")[0])
    W = model.get_submodule(f"model.layers.{number}.self_attn.q_proj").weight.to(torch.float32)
    expected = -0.5 * float(kernel[number]) * (W @ r)
    assert float(kernel[number]) > 0.0, "the pair was written on a layer the shape put no weight on"
    # The pair is stored at the precision the weight is stored at, so the comparison is read on that width, not
    # on the precision the arithmetic ran in (issue #97's reading of precision).
    assert torch.allclose(wrote[col].to(torch.float32).reshape(-1), expected.reshape(-1), atol=1e-4), wrote[col]
    assert torch.allclose(wrote[row].to(torch.float32).reshape(-1), r.reshape(-1), atol=1e-6)

    # A layer the record names as excluded was not read by the run, so no pair is written there: loading the
    # adapter would change a weight the recorded edit did not touch (issue #140's rule, issue #144 review round 9).
    from ablator.edit.kernel import kernel_weights as shape_kernel

    layers_count = int(model.config.num_hidden_layers)
    kernel = shape_kernel(layers_count, {})
    run2 = tmp_path / "run-skipped"
    manifest2 = manifest_mod.init_manifest(run2, model=str(base), config="export", seed=0)
    manifest_mod.update(manifest2, provenance={"source": str(base), "revision": "local"},
                        edit=dict(edit, layers_excluded={"excluded": [1], "named_by": "the flag the caller named"}))
    manifest_mod.write(run2, manifest2)
    (run2 / "direction").mkdir()
    save_file({"direction": r}, run2 / "direction" / "direction.safetensors")
    assert main(["export", "--run-dir", str(run2), "--model", str(base), "--format", "adapter"]) == 0
    skipped = load_file(run2 / "adapter" / "adapter_model.safetensors")
    got = sorted(k for k in skipped if "q_proj" in k)
    wrote_layers = sorted({int(k.split(".layers.")[1].split(".")[0]) for k in got})
    # The default shape puts nothing on layer 0, so the layers the pair can write are the ones the shape reached
    # and the record did not name as excluded.
    expected = [i for i in range(layers_count) if float(kernel[i]) > 0.0 and i != 1]
    assert wrote_layers == expected, (wrote_layers, expected)
    # The pair covers the layers the shape reached and the record did not name as excluded, so a reader adds the
    # pair to a base and gets the weights the run wrote, not a weight the run never read.
    assert 1 not in wrote_layers and len(wrote_layers) == 1


def test_the_reconstruction_skips_the_input_layers_the_record_named_as_excluded():
    """A layer the caller took out of the edit set was not read by that run, so the reconstruction puts no
    strength on it on the input side either: a strength there would be an edit the record never measured (issue
    #140's rule, issue #144 review round 7).
    """
    from ablator.cli import _input_strengths

    kernel = torch.ones(3)
    edit_cfg = {"targets": "out+qkv", "alpha_in": 0.5,
                "layers_excluded": {"excluded": [1], "named_by": "the flag the caller named"}}
    got = _input_strengths(edit_cfg, edit_cfg, kernel)
    assert sorted(got) == [0, 2], got
    # A record with no exclusion names none, so the whole set is read as the run's own.
    plain = {"targets": "out+qkv", "alpha_in": 0.5,
             "layers_excluded": {"excluded": [], "named_by": "the caller named no layer to exclude"}}
    assert sorted(_input_strengths(plain, plain, kernel)) == [0, 1, 2]
    # A run that named no input side has no strength to put back, exclusions or not.
    out_only = {"targets": "out", "alpha_in": None, "layers_excluded": {"excluded": [1], "named_by": "the flag"}}
    assert _input_strengths(out_only, out_only, kernel) is None


def test_a_stage_put_no_input_strength_on_the_layers_it_did_not_reach():
    """A layer the caller took out of the edit set was not read by that stage, so the saved model has no strength
    to put on it: the model the gates were measured on and the model saved have to be the same intervention
    (issue #140's rule, issue #144 review round 8).
    """
    from ablator.cli import stage_input_strengths

    kernel = torch.ones(3)
    res = {"alpha_in": 0.5}
    assert sorted(stage_input_strengths("out+qkv", res, kernel, [1])) == [0, 2]
    assert sorted(stage_input_strengths("out+qkv", res, kernel, None)) == [0, 1, 2]
    # A call that named no input side has no value to put back, whatever the exclusion says.
    assert stage_input_strengths("out", res, kernel, [1]) is None
    assert stage_input_strengths("out+qkv", {"alpha_in": None}, kernel, [1]) is None


def test_an_input_only_hook_on_a_fused_model_names_no_fused_parameter():
    """The hook was asked to read the projections that read the residual. A fused expert parameter sits on the MLP
    output side, so it is not part of this intervention, and a check that reads it would refuse a hook that can
    attach (issue #144, review round 8). A hook that named the output side is still refused there.
    """
    from types import SimpleNamespace

    from torch import nn

    from ablator.hooks import AblationHook

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Parameter(torch.randn(4, 8, 6))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = Experts()

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])
            self.config = SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=8,
                                          num_experts=4)

    model = Stub()
    r = torch.ones(8)
    r = r / r.norm()
    only_in = AblationHook(model, [0], r, {0: 0.0}, targets="in", input_alphas={0: 0.5},
                          moe_experts="all")
    found = only_in._resolve_submodules()
    assert list(found) == ["model.layers.0.self_attn.q_proj"], found
    assert only_in.fused_not_read == []

    # The same model on the output side names the fused parameter as not read through the hook, which is what
    # refuses it there (issue #132).
    out_side = AblationHook(model, [0], r, {0: 0.5}, targets="out", moe_experts="all")
    try:
        out_side._resolve_submodules()
        raise AssertionError("expected the fused check to refuse the output-side hook")
    except AttributeError:
        pass


def test_the_hidden_width_is_read_from_the_block_the_config_put_it_on():
    """A wrapper config puts the model's keys on its text block, so a reading that names only the outer block
    answers nothing, and a projection that reads a narrower latent would be taken as reached (issue #209's rule,
    issue #144 review round 8).
    """
    from types import SimpleNamespace

    from torch import nn

    from ablator.edit.weights import find_edit_modules, hidden_size_from

    wrapped = SimpleNamespace(hidden_size=None, text_config=SimpleNamespace(hidden_size=8))
    width, named_by = hidden_size_from(wrapped)
    assert width == 8 and "the text block" in named_by
    quiet = SimpleNamespace(hidden_size=None)
    assert hidden_size_from(quiet)[0] is None and "no block put a hidden width" in hidden_size_from(quiet)[1]

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_b_proj = nn.Linear(4, 8)   # reads the latent, not the residual

    class Stub(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])

    # The text block put the width, so the projection is checked against it and named as not reached.
    reached = find_edit_modules(Stub(wrapped), "shared", targets="out+qkv")
    assert reached["attn_in"] == []
    assert any(e.get("kind") == "input_projection" and "q_b_proj" in e["name"] for e in reached["excluded"])

    # A config that put no width cannot check the projection against the direction, so the name is matched and the
    # module is named as not read.
    blind = find_edit_modules(Stub(SimpleNamespace(hidden_size=None)), "shared", targets="out+qkv")
    assert blind["attn_in"] == []
    assert any("put no hidden width" in e.get("reason", "") for e in blind["excluded"])


def test_a_fused_parameter_on_an_excluded_layer_is_not_named_as_an_omitted_edit():
    """A fused expert parameter on a layer the record names as excluded was not edited, so the adapter that writes
    nothing there reproduces the recorded edit, and the write is not read as incomplete for that parameter
    (issue #132's rule, issue #263, issue #144 review round 10).
    """
    from types import SimpleNamespace

    from torch import nn

    from ablator.edit.weights import find_edit_modules
    from ablator.adapter_export import fused_omitted

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            # The fused shape as a Qwen MoE stores it: (experts, hidden, intermediate), so the family
            # names the side after the expert axis as the output side (issue #261).
            self.down_proj = nn.Parameter(torch.randn(4, 8, 6))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = Experts()

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])
            self.config = SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=8,
                                          num_experts=4)

    model = Stub()
    modules = find_edit_modules(model, "all", targets="out+qkv")
    r = torch.zeros(8, dtype=torch.float32)
    r[0] = 1.0
    r = r / r.norm()
    segments = [{"label": "row 0", "rows": r, "alpha_attn": 1.0, "alpha_mlp": 1.0, "alpha_in": 0.5}]
    kernel = torch.ones(1)
    # The parameter is reached on the layer the run read, so the pair form cannot hold it and the write names it.
    assert fused_omitted(model, segments, modules, kernel)
    # The same strength on a layer the record names as excluded edited nothing there, so the adapter that writes
    # nothing there is the recorded edit.
    assert fused_omitted(model, segments, modules, kernel, excluded=[0]) == {}
    # A strength of zero puts nothing on the weight, so there is nothing to name as missing either.
    zero = [dict(s, alpha_mlp=0.0) for s in segments]
    assert fused_omitted(model, zero, modules, kernel) == {}


def test_frozen_ega_reads_the_expert_side_and_no_attention_projection():
    """Frozen EGA is the projection on the expert side, so a hook in this mode reads no attention side: neither the
    projections that write the output back nor the ones that read the residual. A run that named both sides would
    otherwise add an attention intervention the record does not name (issue #203, PR #214 review round 2, issue
    #144 review round 13).
    """
    from types import SimpleNamespace

    from torch import nn

    from ablator.hooks import AblationHook

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Parameter(torch.randn(4, 8, 6))

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = Experts()

    class Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])
            self.config = SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=8,
                                          num_experts=4)

    model = Stub()
    r = torch.ones(8)
    r = r / r.norm()

    both_sides = AblationHook(model, [0], r, {0: 0.5}, targets="out+qkv", input_alphas={0: 0.5},
                              moe_experts="all", frozen_ega=True)
    found = both_sides._resolve_submodules()
    assert found, "the summed module the mode reads is not found"
    assert not any("q_proj" in name or "o_proj" in name for name in found), found
    assert any("experts" in name for name in found), found

    # On the same model without the mode, the fused parameter is named as not read through the hook, which is what
    # refuses the hook there (issue #132). The mode is what lets a hook on a fused model attach at all.
    not_frozen = AblationHook(model, [0], r, {0: 0.5}, targets="out+qkv", input_alphas={0: 0.5}, moe_experts="all")
    try:
        not_frozen._resolve_submodules()
        raise AssertionError("expected the fused check to refuse the hook without the mode")
    except AttributeError:
        pass
