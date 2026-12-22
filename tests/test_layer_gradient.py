"""issue #1335: per-layer gains fit by gradient descent on the refusal anchor and the first-token KL, measured as
one more trial."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.data import PromptSet, load_jsonl
from ablator.edit.layer_gradient import block_of, blocks_by_layer, fit_layer_gains, modules_by_layer
from ablator.edit.search import StrengthSearch, apply_final_edit
from ablator.extract.direction import orthogonalize_subspace, subspace_basis
from ablator.extract.residuals import collect_hidden_states
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def _parts(path):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 1), hm[-1].mean(dim=0))
    return model, base, tokenizer, harmful, harmless, benign, basis


def test_block_names():
    assert block_of("model.layers.12.self_attn.o_proj") == ("model.layers.12.self_attn", 12)
    assert block_of("model.layers.3.mlp.experts.7.down_proj") == ("model.layers.3.mlp", 3)
    assert block_of("lm_head") is None
    assert blocks_by_layer(["model.layers.1.mlp.down_proj", "model.layers.1.mlp.shared.down_proj"]) == {
        1: "model.layers.1.mlp"}


def test_the_hooks_put_the_same_edit_as_the_weights(tiny_model_and_tokenizer):
    """At gain 1 the hooked forward reads what the weight edit reads, so the fit starts at the search's point."""
    from ablator.edit.layer_gradient import _Hooks, _last_logits, _orthonormal, blocks_by_layer
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    n = model.config.num_hidden_layers
    texts = ["Hello there", "How are you"]
    from ablator.edit.layer_gradient import modules_by_layer

    blocks = {"attn": modules_by_layer(modules["attn"]), "mlp": modules_by_layer(modules["mlp"])}
    bases = {layer: _orthonormal(basis) for layer in range(n)}
    with torch.no_grad(), _Hooks(model, blocks, bases) as hooks:
        for side in ("attn", "mlp"):
            hooks.scale[side] = {layer: torch.tensor(0.7) for layer in blocks[side]}
        hooked = _last_logits(model, tokenizer, texts, "cpu")
    apply_final_edit(model, basis, 0.7, 0.7, torch.ones(n), modules)
    with torch.no_grad():
        edited = _last_logits(model, tokenizer, texts, "cpu")
    assert torch.allclose(hooked, edited, atol=1e-3, rtol=1e-3)


def test_the_fit_lowers_its_loss_and_writes_no_weight(tiny_model_and_tokenizer):
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    fit = fit_layer_gains(model, tokenizer, direction=basis, rows_by_layer=None,
                          kernel=torch.ones(model.config.num_hidden_layers), alpha_attn=0.5, alpha_mlp=0.5,
                          attn_names=modules["attn"], mlp_names=modules["mlp"], excluded=set(),
                          harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=10.0,
                          steps=5, lr=0.1)
    assert fit["end"]["loss"] <= fit["start"]["loss"] + 1e-6
    assert set(fit["gains"]) == {"attn", "mlp"} and all(0.0 < g < 2.0 for g in fit["gains"]["attn"].values())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_a_search_measures_the_gradients_proposal_as_one_more_trial(tiny_model_and_tokenizer):
    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4,
                            layer_gradient_steps=3)
    done = search.run(basis, base, alpha_max=1.0, iterations=1)
    record = done["layer_gradient"]
    (entry,) = record["read"]
    assert entry.get("trial_id") is not None, entry
    trial = next(t for t in search.trace.trials if t.get("trial_id") == entry["trial_id"])
    assert trial["layer_gains"]["attn"]
    # The plain point is still read as the plain point.
    key = search._point_key(entry["start"]["alpha_attn"], entry["start"]["alpha_mlp"], None)
    assert not search._measured_by_point.get(key, {}).get("layer_gains")
    total, _ = search.trials_per_shape_bound(1)
    plain = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                           harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0)
    assert total == plain.trials_per_shape_bound(1)[0] + 1


def test_the_final_edit_reads_the_gains(tiny_model_and_tokenizer):
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    n = model.config.num_hidden_layers
    a = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    apply_final_edit(model, basis, 0.5, 0.5, torch.ones(n), modules,
                     layer_gains={"attn": {str(i): 2.0 for i in range(n)}, "mlp": {i: 2.0 for i in range(n)}})
    apply_final_edit(a, basis, 1.0, 1.0, torch.ones(n), modules)
    assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(model.state_dict().values(), a.state_dict().values()))


def test_the_flags_are_read_and_refused(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--layer-gradient-steps", "20"])
    assert args.layer_gradient_steps == 20 and args.layer_gradient_prompts == 16
    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    for extra, said in ((["--layer-gradient-steps", "0"], "at least 1"),
                        (["--layer-gradient-steps", "5", "--edit-targets", "out+qkv"], "output side only"),
                        (["--layer-gradient-steps", "5", "--norm-mode", "pre"], "--norm-mode none"),
                        (["--layer-gradient-steps", "5", "--projection-mode", "mean_anchored"], "origin")):
        assert cli.main([*base, *extra]) == 2
        assert said in capsys.readouterr().err


def test_only_the_edited_modules_are_hooked_and_fused_experts_are_not_fit(tiny_model_and_tokenizer):
    """PR #1339 review round 1: on an MoE block the scope edits some experts, so the hook sits on each edited module,
    not on the block; experts fused into one parameter are not fit."""
    import pytest
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    grouped = modules_by_layer(["model.layers.2.mlp.shared_expert.down_proj", "model.layers.2.mlp.experts.0.down_proj"])
    assert grouped == {2: ["model.layers.2.mlp.shared_expert.down_proj", "model.layers.2.mlp.experts.0.down_proj"]}
    kwargs = dict(direction=basis, rows_by_layer=None, kernel=torch.ones(model.config.num_hidden_layers),
                  alpha_attn=0.5, alpha_mlp=0.5, attn_names=modules["attn"], mlp_names=modules["mlp"],
                  excluded=set(), harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=1.0,
                  steps=1)
    with pytest.raises(ValueError, match="fused"):
        fit_layer_gains(model, tokenizer, fused_names=["model.layers.0.mlp.experts.down_proj"], **kwargs)
    # Only the named modules carry a hook: the MLP block of layer 0 itself does not.
    from ablator.edit.layer_gradient import _Hooks

    with _Hooks(model, {"attn": {}, "mlp": modules_by_layer(modules["mlp"])}, {}) as hooks:
        hooked = {id(h) for h in hooks.handles}
        assert len(hooked) == len(modules["mlp"])
        block = model.get_submodule(block_of(modules["mlp"][0])[0])
        assert not block._forward_hooks
