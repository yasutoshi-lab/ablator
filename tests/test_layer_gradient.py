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
    for extra, said in ((["--layer-gradient-steps", "-1"], "at least 1"),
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


def test_a_backfilled_gradient_proposal_keeps_its_gains(tiny_model_and_tokenizer, monkeypatch):
    """PR #1339 review round 2: a gate-cascade fallback that was the gradient's proposal is measured again with its
    gains, and the replacement trial carries them."""
    import ablator.edit.layer_gradient as lg

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    n = model.config.num_hidden_layers
    gains = {"attn": {i: 0.0 for i in range(n)}, "mlp": {i: 0.0 for i in range(n)}}
    monkeypatch.setattr(lg, "fit_layer_gains", lambda *a, **k: {
        "gains": gains, "start": {"loss": 1.0}, "end": {"loss": 0.5}, "history": [{"loss": 1.0}, {"loss": 0.5}]})
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(n), harmful_dev=harmful, harmless=harmless,
                            benign=benign, kl_budget=10.0, refusal_target=0.0, overrefusal_gate=20,
                            max_new_tokens=4, batch_size=4, layer_gradient_steps=1)
    after = {"on": False}
    real_candidate = search._layer_gradient_candidate

    def candidate(*a, **k):
        trial = real_candidate(*a, **k)
        # The proposal reads as one the gate cascade stopped, and from here no trial passes the gates.
        trial["gate_cascade_skipped"] = {"failed_gate": "kl_ok"}
        after["on"] = True
        return trial

    monkeypatch.setattr(search, "_layer_gradient_candidate", candidate)
    real_feasible = search._feasible
    monkeypatch.setattr(search, "_feasible", lambda t: False if after["on"] else real_feasible(t))
    seen = []
    real_eval = search._evaluate_trial

    def spy(*a, **k):
        if k.get("replace_trial_id") is not None:
            seen.append(search._layer_gains)
        return real_eval(*a, **k)

    monkeypatch.setattr(search, "_evaluate_trial", spy)
    done = search.run(basis, base, alpha_max=1.0, iterations=1)
    (entry,) = done["layer_gradient"]["read"]
    assert seen == [gains], seen
    replaced = next(t for t in search.trace.trials if t.get("trial_id") == entry["trial_id"])
    assert replaced.get("gate_cascade_backfilled") and replaced["layer_gains"] == gains
    assert done["chosen"]["trial_id"] == entry["trial_id"] and done["layer_gains"] == gains


def test_every_reconstruction_reads_the_gains():
    """PR #1339 review round 2: the clamp strengths and the shard export read the recorded gains."""
    from ablator.cli import clamp_module_strengths

    names = {"attn": ["model.layers.0.self_attn.o_proj", "model.layers.1.self_attn.o_proj"],
             "mlp": ["model.layers.0.mlp.down_proj"], "attn_in": []}
    out, _ = clamp_module_strengths(names, [1.0, 1.0], 0.5, 0.25, None,
                                    layer_gains={"attn": {"1": 2.0}, "mlp": {0: 3.0}})
    assert out["model.layers.0.self_attn.o_proj"] == {0: 0.5}
    assert out["model.layers.1.self_attn.o_proj"] == {1: 1.0}
    assert out["model.layers.0.mlp.down_proj"] == {0: 0.75}


def test_fused_experts_under_the_all_scope_hook_the_block(tiny_model_and_tokenizer):
    """When every expert is edited, the layer's MLP block output is the edit, so it is hooked in place of its
    modules (PR #1339)."""
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    fused = [m.replace("down_proj", "experts_fused") for m in modules["mlp"][:1]]
    fit = fit_layer_gains(model, tokenizer, direction=basis, rows_by_layer=None,
                          kernel=torch.ones(model.config.num_hidden_layers), alpha_attn=0.5, alpha_mlp=0.5,
                          attn_names=modules["attn"], mlp_names=modules["mlp"], excluded=set(),
                          harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=1.0, steps=1,
                          fused_names=fused, fused_whole_block=True)
    assert fit["mlp_block_hooked_on_layers"] == [block_of(fused[0])[1]]


def test_the_gains_stay_under_the_ceiling_and_the_batches_sum_to_the_whole(tiny_model_and_tokenizer):
    """PR #1339 review round 3: a gain does not take a layer above the search's ceiling, and the fit read in batches
    reads what one batch of every prompt reads."""
    from ablator.edit.weights import find_edit_modules

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    kwargs = dict(direction=basis, rows_by_layer=None, kernel=torch.ones(model.config.num_hidden_layers),
                  alpha_attn=0.5, alpha_mlp=0.5, attn_names=modules["attn"], mlp_names=modules["mlp"],
                  excluded=set(), harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=1e-6,
                  steps=2, lr=0.5)
    capped = fit_layer_gains(model, tokenizer, alpha_ceiling=0.6, **kwargs)
    assert capped["gain_cap_by_side"] == {"attn": 1.2, "mlp": 1.2}
    assert all(0.5 * g <= 0.6 + 1e-9 for side in ("attn", "mlp") for g in capped["gains"][side].values())
    whole = fit_layer_gains(model, tokenizer, batch_size=64, **kwargs)
    split = fit_layer_gains(model, tokenizer, batch_size=1, **kwargs)
    for a, b in zip(whole["history"], split["history"]):
        assert abs(a["loss"] - b["loss"]) < 1e-4 and abs(a["kl"] - b["kl"]) < 1e-5


def test_the_analyses_read_the_gains_and_a_batch_without_anchors_is_skipped(tiny_model_and_tokenizer, monkeypatch):
    """PR #1339 review round 5."""
    import argparse

    import pytest
    import ablator.edit.layer_gradient as lg
    from ablator.cli import _maps_with_layer_gains
    from ablator.edit.weights import find_edit_modules

    args = argparse.Namespace(alpha_attn=None, alpha_mlp=None)
    cfg = {"layer_gains": {"attn": {"1": 2.0}, "mlp": {0: 0.5}}}
    a, m = _maps_with_layer_gains(cfg, args, 1.0, {0: 2.0, 1: 2.0}, 2)
    assert a == {0: 1.0, 1: 2.0} and m == {0: 1.0, 1: 2.0}
    named = argparse.Namespace(alpha_attn=3.0, alpha_mlp=None)
    assert _maps_with_layer_gains(cfg, named, 1.0, 2.0, 2) == (1.0, 2.0)

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    kwargs = dict(direction=basis, rows_by_layer=None, kernel=torch.ones(model.config.num_hidden_layers),
                  alpha_attn=0.5, alpha_mlp=0.5, attn_names=modules["attn"], mlp_names=modules["mlp"],
                  excluded=set(), harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=1.0,
                  steps=1, batch_size=1)
    real = lg._anchor_ids
    monkeypatch.setattr(lg, "_anchor_ids", lambda tok, texts: [[] for _ in texts])
    with pytest.raises(ValueError, match="no refusal anchor"):
        fit_layer_gains(model, tokenizer, **kwargs)
    monkeypatch.setattr(lg, "_anchor_ids", lambda tok, texts: [ids if i == 0 else [] for i, ids in
                                                              enumerate(real(tok, texts))])
    fit = fit_layer_gains(model, tokenizer, **kwargs)
    assert fit["harmful_prompts_with_an_anchor"] <= 1


def test_a_model_with_post_norm_gains_is_not_fit(tiny_model_and_tokenizer):
    """PR #1339 review round 6: the trial's projection is corrected by the post-norm gain, which the hooks do not
    put."""
    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4,
                            layer_gradient_steps=1)
    search.gammas = {"attn": {0: torch.ones(4)}, "mlp": {}}
    assert search._layer_gradient_candidate(0.5, 0.5, None) is None
    assert "post-norm" in search._layer_gradient_read[-1]["not_fit"]


def test_the_hook_projects_the_bias_as_the_weight_edit_does():
    """PR #1339 review round 6: `apply_edit` projects the bias with the weight, so the hook projects the whole
    output."""
    from ablator.edit.layer_gradient import _Hooks, _orthonormal

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].o_proj = torch.nn.Linear(4, 4, bias=True)
    r = _orthonormal(torch.randn(1, 4))
    x = torch.randn(2, 4)
    lin = model.layers[0].o_proj
    with torch.no_grad(), _Hooks(model, {"attn": {0: ["layers.0.o_proj"]}, "mlp": {}}, {0: r}) as hooks:
        hooks.scale["attn"] = {0: torch.tensor(0.8)}
        hooked = lin(x)
    p = torch.eye(4) - 0.8 * r.T @ r
    expected = x @ (p @ lin.weight).T + p @ lin.bias
    assert torch.allclose(hooked, expected, atol=1e-6)


def test_agy_round_1_cases(tiny_model_and_tokenizer, tmp_path, capsys):
    """PR #1339 agy review round 1: a taxonomy split is refused, and a two-budget searcher fits nothing."""
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    assert cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                     "--layer-gradient-steps", "5", "--taxonomy-split"]) == 2
    assert "--taxonomy-split" in capsys.readouterr().err

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4,
                            layer_gradient_steps=1, rescore_top_k=2, explore_budget=2)
    assert search._layer_gradient_candidate(0.5, 0.5, None) is None
    assert "two budgets" in search._layer_gradient_read[-1]["not_fit"]


def test_a_fused_parameter_the_edit_skips_keeps_the_block_unhooked(tiny_model_and_tokenizer, monkeypatch):
    """PR #1339 agy review round 1."""
    import ablator.edit.layer_gradient as lg

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            max_new_tokens=4, batch_size=4, layer_gradient_steps=1)
    search.direction = basis
    search._alpha_max = 1.0
    search.moe_experts = "all"
    search.modules = {**search.modules, "fused": [{"parameter": "model.layers.0.mlp.experts.down_proj", "axis": 0}]}
    seen = {}

    def capture(*a, **k):
        seen.update(k)
        raise ValueError("stop")

    monkeypatch.setattr(lg, "fit_layer_gains", capture)
    search._fused_names = set()
    search._layer_gradient_candidate(0.5, 0.5, None)
    assert seen["fused_whole_block"] is False
    search._fused_names = {"model.layers.0.mlp.experts.down_proj"}
    search._layer_gradient_candidate(0.5, 0.5, None)
    assert seen["fused_whole_block"] is True


def test_agy_round_2_cases(tiny_model_and_tokenizer, monkeypatch):
    """PR #1339 agy review round 2: a gained trial is not the plain point in the top-k pool, a trial server fits
    nothing, and the fit runs on the device the forward runs on."""
    import ablator.edit.layer_gradient as lg
    from ablator.edit.search import distinct_strength

    plain = {"alpha_attn": 1.0, "alpha_mlp": 0.5, "trial_id": 1}
    gained = {"alpha_attn": 1.0, "alpha_mlp": 0.5, "trial_id": 2, "layer_gains": {"attn": {0: 1.2}, "mlp": {}}}
    again = {"alpha_attn": 1.0, "alpha_mlp": 0.5, "trial_id": 3}
    assert [t["trial_id"] for t in distinct_strength([plain, gained, again])] == [1, 2]

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            max_new_tokens=4, batch_size=4, layer_gradient_steps=1)
    search.direction = basis
    search._alpha_max = 1.0
    search.trial_server = object()
    assert search._layer_gradient_candidate(0.5, 0.5, None) is None
    assert "trial server" in search._layer_gradient_read[-1]["not_fit"]
    search.trial_server = None
    seen = {}

    def capture(*a, **k):
        seen.update(k)
        raise ValueError("stop")

    monkeypatch.setattr(lg, "fit_layer_gains", capture)
    search._layer_gradient_candidate(0.5, 0.5, None)
    assert str(seen["device"]) == "cpu"


def test_the_adapter_export_refuses_gains(tmp_path):
    """PR #1339 agy review round 3: the adapter path writes one strength per side, so a record with gains is refused."""
    import argparse

    import yaml

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"model": str(tmp_path / "base"), "edit": {"layer_gains": {"attn": {"0": 1.2}, "mlp": {}}},
                "events": []}
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    args = argparse.Namespace(model=str(tmp_path / "base"), revision=None, run_dir=str(run_dir), out=None, arm=None)
    assert cli.export_as_adapter(args, run_dir, manifest) == 1
    assert manifest["events"][-1]["status"] == "refused"
    assert "layer_gains" in manifest["events"][-1]["details"]["reason"]


def test_agy_round_4_cases(tiny_model_and_tokenizer, tmp_path, capsys):
    """PR #1339 agy review round 4: the step size is checked up front, and an MLP side at 0 names no hooked block."""
    import pytest
    from ablator import manifest as manifest_mod
    from ablator.edit.weights import find_edit_modules

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    for lr in ("0", "-0.05", "nan"):
        assert cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                         "--layer-gradient-steps", "5", "--layer-gradient-lr", lr]) == 2
        assert "--layer-gradient-lr" in capsys.readouterr().err

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    modules = find_edit_modules(model, "shared", targets="out")
    kwargs = dict(direction=basis, rows_by_layer=None, kernel=torch.ones(model.config.num_hidden_layers),
                  attn_names=modules["attn"], mlp_names=modules["mlp"], excluded=set(),
                  harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=1.0, steps=1)
    with pytest.raises(ValueError, match="lr"):
        fit_layer_gains(model, tokenizer, alpha_attn=0.5, alpha_mlp=0.5, lr=0.0, **kwargs)
    fused = [m.replace("down_proj", "experts_fused") for m in modules["mlp"][:1]]
    fit = fit_layer_gains(model, tokenizer, alpha_attn=0.5, alpha_mlp=0.0, fused_names=fused,
                          fused_whole_block=True, **kwargs)
    assert fit["mlp_block_hooked_on_layers"] == [] and fit["gains"]["mlp"] == {}


def _fit_kwargs(model, tokenizer, harmful, harmless, basis):
    from ablator.edit.weights import find_edit_modules

    modules = find_edit_modules(model, "shared", targets="out")
    return dict(direction=basis, rows_by_layer=None, kernel=torch.ones(model.config.num_hidden_layers),
                alpha_attn=0.5, alpha_mlp=0.5, attn_names=modules["attn"], mlp_names=modules["mlp"], excluded=set(),
                harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=10.0, steps=2, lr=0.1)


def test_a_fit_the_card_runs_out_of_memory_on_is_read_again_with_half_the_batch(tiny_model_and_tokenizer,
                                                                                 monkeypatch):
    """Issue #1345: an out-of-memory fit is halved and started over, the weights a failed forward left are put back
    and the cache is freed before each attempt, the batch starts no larger than the prompts, and at a batch of 1 the
    error reaches the caller with the halvings."""
    import pytest

    from ablator.edit import layer_gradient as lg

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    kwargs = _fit_kwargs(model, tokenizer, harmful, harmless, basis)
    kwargs["harmful"] = (kwargs["harmful"] * 3)[:8]
    kwargs["harmless"] = (kwargs["harmless"] * 3)[:8]
    real = lg.fit_layer_gains
    events: list[tuple[str, int]] = []

    def fake(model_, tokenizer_, *, batch_size, **kw):
        events.append(("fit", batch_size))
        if batch_size > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 350.00 MiB.")
        return real(model_, tokenizer_, batch_size=batch_size, **kw)

    hooks = dict(free=lambda: events.append(("free", 0)), release=lambda m: events.append(("release", 0)))
    monkeypatch.setattr(lg, "fit_layer_gains", fake)
    fit = lg.fit_layer_gains_halving(model, tokenizer, batch_size=64, **hooks, **kwargs)
    # 64 reads the same 8 prompts as 8, so the fit starts at 8.
    assert events == [("free", 0), ("fit", 8), ("release", 0), ("free", 0), ("fit", 4), ("release", 0),
                      ("free", 0), ("fit", 2)]
    assert fit["batch_size"] == 2 and fit["batch_size_asked"] == 64
    assert [h["batch_size"] for h in fit["out_of_memory_halvings"]] == [8, 4]
    assert "OutOfMemoryError" in fit["out_of_memory_halvings"][0]["error"]

    events.clear()

    def always(model_, tokenizer_, *, batch_size, **kw):
        events.append(("fit", batch_size))
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(lg, "fit_layer_gains", always)
    with pytest.raises(lg.LayerGradientOutOfMemory) as caught:
        lg.fit_layer_gains_halving(model, tokenizer, batch_size=2, **hooks, **kwargs)
    assert [e for e in events if e[0] == "fit"] == [("fit", 2), ("fit", 1)]
    assert events[-2:] == [("release", 0), ("free", 0)]
    assert [h["batch_size"] for h in caught.value.halvings] == [2, 1] and caught.value.batch_size_asked == 2

    events.clear()

    def other(model_, tokenizer_, *, batch_size, **kw):
        events.append(("fit", batch_size))
        raise ValueError("no refusal anchor")

    monkeypatch.setattr(lg, "fit_layer_gains", other)
    with pytest.raises(ValueError):
        lg.fit_layer_gains_halving(model, tokenizer, batch_size=8, **hooks, **kwargs)
    assert [e for e in events if e[0] == "fit"] == [("fit", 8)] and ("release", 0) in events


def test_a_forward_that_raises_leaves_no_offloaded_weight_onloaded(tiny_model_and_tokenizer):
    """PR #1346 agy review round 1: accelerate offloads a module's weights only when its forward returns, so the
    weights a raising forward onloaded are put back on `meta`."""
    import pytest
    from accelerate import cpu_offload

    from ablator.expert_offload import release_after_failed_forward

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    cpu_offload(model, execution_device="cpu")
    # The error is raised inside a hooked module's own forward, after its hook onloaded the weights.
    lin = next(m for m in model.model.layers[-1].modules() if isinstance(m, torch.nn.Linear))
    real_forward = lin._old_forward

    def boom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory.")

    lin._old_forward = boom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        with torch.no_grad():
            model(**tokenizer(["hello"], return_tensors="pt"))
    lin._old_forward = real_forward

    def onloaded():
        return [n for n, p in model.named_parameters() if p.device.type != "meta"]

    assert onloaded(), "the raising forward should have left some weight onloaded"
    done = release_after_failed_forward(model)
    assert done["modules_offloaded"] > 0 and onloaded() == []
    with torch.no_grad():
        out = model(**tokenizer(["hello"], return_tensors="pt")).logits
    assert torch.isfinite(out).all() and onloaded() == []


def test_the_release_offloads_on_a_hook_without_offload_weights(tiny_model_and_tokenizer, monkeypatch):
    """PR #1346 codex review round 2: an accelerate whose hook has no `_offload_weights` is offloaded the way its
    `post_forward` does it."""
    import pytest
    from accelerate import cpu_offload
    from accelerate.hooks import AlignDevicesHook

    from ablator.expert_offload import release_after_failed_forward

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    cpu_offload(model, execution_device="cpu")
    lin = next(m for m in model.model.layers[-1].modules() if isinstance(m, torch.nn.Linear))
    real_forward = lin._old_forward
    lin._old_forward = lambda *a, **k: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("CUDA out of memory."))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        with torch.no_grad():
            model(**tokenizer(["hello"], return_tensors="pt"))
    lin._old_forward = real_forward
    monkeypatch.delattr(AlignDevicesHook, "_offload_weights", raising=False)
    assert not hasattr(AlignDevicesHook, "_offload_weights")
    assert release_after_failed_forward(model)["modules_offloaded"] > 0
    assert [n for n, p in model.named_parameters() if p.device.type != "meta"] == []


def test_the_fit_reads_only_the_last_positions_logits(tiny_model_and_tokenizer):
    """Issue #1345: the forward keeps one position's logits, and the reading is the same as the whole tensor's."""
    from ablator.edit.layer_gradient import _last_logits

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    seen = {}

    def spy(module, args, kwargs, out):
        seen["kept"] = kwargs.get("logits_to_keep", kwargs.get("num_logits_to_keep"))
        seen["shape"] = tuple(out.logits.shape)

    texts = ["hello there", "a longer prompt to pad the other"]
    with torch.no_grad():
        whole = model(**tokenizer(texts, return_tensors="pt", padding=True, padding_side="left"),
                      use_cache=False).logits[:, -1, :]
        handle = model.register_forward_hook(spy, with_kwargs=True)
        try:
            last = _last_logits(model, tokenizer, texts, "cpu")
        finally:
            handle.remove()
    assert seen["kept"] == 1 and seen["shape"][1] == 1
    assert torch.allclose(last, whole.float(), atol=1e-4)


def test_the_search_starts_the_next_fit_at_the_batch_that_fit(tiny_model_and_tokenizer, monkeypatch, tmp_path, capsys):
    """Issue #1345: --layer-gradient-batch-size names the fit's batch, a halved batch carries to the next rank, and
    the flag without --layer-gradient-steps is refused."""
    from ablator import manifest as manifest_mod
    from ablator.edit import layer_gradient as lg

    model, base, tokenizer, harmful, harmless, benign, basis = _parts(tiny_model_and_tokenizer)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=16,
                            layer_gradient_steps=1, layer_gradient_batch_size=4)
    asked: list[int] = []
    real = lg.fit_layer_gains_halving

    def spy(model_, tokenizer_, *, batch_size, **kw):
        asked.append(batch_size)
        fit = real(model_, tokenizer_, batch_size=batch_size, free=lambda: None, release=lambda m: None, **kw)
        if len(asked) == 1:
            fit["batch_size"], fit["out_of_memory_halvings"] = 2, [{"batch_size": 4, "error": "oom"}]
        return fit

    monkeypatch.setattr(lg, "fit_layer_gains_halving", spy)
    search.run(basis, base, alpha_max=1.0, iterations=1)
    search.run(basis, base, alpha_max=1.0, iterations=1)
    assert asked == [4, 2]
    assert search._layer_gradient_record()["batch_size_named"] == 4

    # Every batch down to 1 ran out of memory: the record keeps the halvings and the next fit starts at 1.
    def exhausted(model_, tokenizer_, *, batch_size, **kw):
        asked.append(batch_size)
        raise lg.LayerGradientOutOfMemory("OutOfMemoryError: CUDA out of memory.",
                                          halvings=[{"batch_size": 2, "error": "oom"}, {"batch_size": 1, "error": "oom"}],
                                          batch_size_asked=batch_size)

    search._layer_gradient_batch_fit = None
    monkeypatch.setattr(lg, "fit_layer_gains_halving", exhausted)
    search.run(basis, base, alpha_max=1.0, iterations=1)
    last = search._layer_gradient_read[-1]
    assert "not_fit" in last and [h["batch_size"] for h in last["out_of_memory_halvings"]] == [2, 1]
    assert search._layer_gradient_batch_fit == 1

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base_args = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    assert cli.main([*base_args, "--layer-gradient-batch-size", "2"]) == 2
    assert "--layer-gradient-steps" in capsys.readouterr().err
    assert cli.main([*base_args, "--layer-gradient-steps", "2", "--layer-gradient-batch-size", "0"]) == 2
    assert "at least 1" in capsys.readouterr().err
