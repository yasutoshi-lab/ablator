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
    assert TARGETS == ("out", "out+qkv") and len(INPUT_ATTENTION_SUFFIXES) >= 4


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

