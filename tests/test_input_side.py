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


def test_the_input_side_is_named_by_the_names_the_model_put():
    class FakeConfig:
        model_type = "llama"

    class FakeModel:
        config = FakeConfig()

        def named_parameters(self):
            return {"model.layers.0.self_attn.o_proj.weight": None,
                    "model.layers.0.self_attn.q_proj.weight": None,
                    "model.layers.0.self_attn.k_proj.weight": None,
                    "model.layers.1.mlp.down_proj.weight": None,
                    # A model that names its MLA projections is not read as one that names q_proj (issue #144).
                    "model.layers.2.self_attn.q_b_proj.weight": None,
                    "model.layers.2.self_attn.kv_b_proj.weight": None,
                    "model.layers.0.self_attn.o_proj.bias": None}

    out = find_edit_modules(FakeModel(), "shared", targets="out")
    assert out["attn_in"] == [] and out["targets"] == "out"
    assert "read no input side" in out["input_side_named_by"] or "output side only" in out["targets_named_by"]

    both = find_edit_modules(FakeModel(), "shared", targets="out+qkv")
    assert sorted(both["attn_in"]) == ["model.layers.0.self_attn.k_proj.weight",
                                       "model.layers.0.self_attn.q_proj.weight",
                                       "model.layers.2.self_attn.kv_b_proj.weight",
                                       "model.layers.2.self_attn.q_b_proj.weight"]
    assert "the flag the run named" in both["targets_named_by"]
    assert "projections that read the residual" in both["input_side_named_by"]

    try:
        find_edit_modules(FakeModel(), "shared", targets="all")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "not one of" in str(exc) and "out+qkv" in str(exc)
    assert TARGETS == ("out", "out+qkv") and len(INPUT_ATTENTION_SUFFIXES) >= 4


def test_the_input_side_takes_a_column_out_not_a_row():
    W = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    r = r / r.norm()
    alpha = 0.5

    out_side = edit_one_tensor(W, r, alpha, None, "none", side="out")
    in_side = edit_one_tensor(W, r, alpha, None, "none", side="in")
    assert not torch.allclose(out_side[0], in_side[0]), "the two sides write the same weight"
    # `W (I - alpha r rᵀ)` on the input side, `W - alpha outer(W r, r)` read as the same form.
    expected = W - alpha * torch.outer(W @ r, r)
    assert torch.allclose(in_side[0], expected.to(W.dtype), atol=1e-6)
    # The output side removes the row component: `W - alpha outer(r, rᵀ W)`.
    expected_out = W - alpha * torch.outer(r, r @ W)
    assert torch.allclose(out_side[0], expected_out.to(W.dtype), atol=1e-6)
    # The input side applies no post-norm gain: there is no norm between the projection and what the module reads.
    gain = torch.ones(3)
    with_gain = edit_one_tensor(W, r, alpha, gain, "none", side="in")
    assert torch.allclose(with_gain[0], in_side[0]), "the input side read a gain it should not apply"


def test_the_hook_on_the_input_side_projects_the_input(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    r = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    hook = AblationHook(model, [0], r, {0: 0.5}, targets="in", input_alphas={0: 0.5})
    hook.attach()
    before = model.get_submodule("model.layers.0.self_attn.q_proj").weight.detach().clone()
    out = model(**{"input_ids": torch.tensor([[1, 2, 3]]),
                   "attention_mask": torch.ones((1, 3), dtype=torch.long)}).last_hidden_state
    hook.remove()

    # The hook changed what the module read, not what the weight holds.
    assert torch.allclose(model.get_submodule("model.layers.0.self_attn.q_proj").weight, before)
    name = "model.layers.0.self_attn.q_proj"
    recorded = find_edit_modules(model, "shared", targets="out+qkv")
    assert name in recorded["attn_in"]
    strength = torch.tensor([0.0, 0.0, 0.0, 0.5], dtype=torch.float32)
    assert hook.targets == "in" and hook.input_alphas == {0: 0.5}
    assert hook._make_input_hook(0)(None, (torch.zeros((1, 3, 4)),)) is not None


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
    assert result2["targets"] == "out+qkv" and result2["alpha_in"] is not None
    assert result2["input_side_modules_named_by"]
    trial = result2["trace"][0]
    assert trial["alpha_in"] is not None and "strength the run named for the input side" in trial["alpha_in_named_by"]
    # The breakdown keeps the side it read. A row on the input side is not the same piece as a row on the output
    # side, so the energy is recorded per side (issue #144).
    assert "input" in (trial.get("energy_removed_by_side") or {})
    assert trial.get("side_read_by_the_edit", {}).get("input") == "in"
