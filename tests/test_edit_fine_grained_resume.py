"""Unit and integration tests for intra-phase fine-grained resume inside Phases 3a / 3b / 3c (issue #1384)."""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
import pytest
import torch
from transformers import AutoModelForCausalLM

from ablator import cli, manifest as manifest_mod
from ablator.edit import checkpoints as cp_mod
from ablator.edit.layer_gradient import fit_layer_gains
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import find_edit_modules


def _run_provenance_and_extract(model_dir: Path, run_dir: Path, mini_data: Path, *, rank: int = 2) -> None:
    common = ["--model", str(model_dir), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main([
        "extract", "--b1-empty", "unfiltered", "--no-probe-budget",
        *common,
        "--data-root", str(mini_data),
        "--n-contrast", "4",
        "--heldout-pool", "heldout_en",
        "--rank", str(rank),
        "--max-new-tokens", "6",
        "--seed", "0",
    ]) == 0


def _assert_saved_weights_equal(dir_a: Path, dir_b: Path) -> None:
    m_a = AutoModelForCausalLM.from_pretrained(dir_a)
    m_b = AutoModelForCausalLM.from_pretrained(dir_b)
    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    assert set(sd_a.keys()) == set(sd_b.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"weight mismatch at {k}"


def test_progress_store_tensors_rng_adam_and_fingerprint_guard(tmp_path):
    """Unit test for EditCheckpointStore fine-grained progress APIs and pickle-free Adam/RNG serialization."""
    store = cp_mod.EditCheckpointStore(tmp_path)
    store.initialize({"kl_budget": 0.3, "iterations": 4})

    # RNG state roundtrip reproduces identical stream.
    rng_a = random.Random(12345)
    _ = [rng_a.random() for _ in range(5)]
    saved_rng = cp_mod.serialize_rng_state(rng_a.getstate())
    rng_b = random.Random(999)
    rng_b.setstate(cp_mod.deserialize_rng_state(saved_rng))
    assert [rng_a.random() for _ in range(10)] == [rng_b.random() for _ in range(10)]

    # Adam optimizer state roundtrip without pickle.
    z_a = torch.tensor([0.1, -0.2, 0.3], requires_grad=True)
    z_b = torch.tensor([0.4, 0.5, -0.6], requires_grad=True)
    opt = torch.optim.Adam([z_a, z_b], lr=0.05)
    for _ in range(2):
        opt.zero_grad()
        ((z_a ** 2).sum() + (z_b ** 2).sum()).backward()
        opt.step()

    opt_meta, opt_tensors = cp_mod.serialize_adam_optimizer_state(opt)
    tfile = store.save_progress_tensors("3c-grad-rank-1", {"z_attn": z_a, "z_mlp": z_b, **opt_tensors}, version=2)
    store.save_progress("3c-grad-rank-1", {"next_step": 2, "optimizer_meta": opt_meta, "tensors_file": tfile})

    loaded_meta = store.load_progress("3c-grad-rank-1")
    loaded_tensors = store.load_progress_tensors("3c-grad-rank-1", filename=loaded_meta["tensors_file"])
    assert loaded_meta is not None and loaded_meta["next_step"] == 2
    assert loaded_tensors is not None and torch.equal(loaded_tensors["z_attn"], z_a.detach())

    z_a2 = loaded_tensors["z_attn"].clone().detach().requires_grad_(True)
    z_b2 = loaded_tensors["z_mlp"].clone().detach().requires_grad_(True)
    opt2 = torch.optim.Adam([z_a2, z_b2], lr=0.05)
    opt2.load_state_dict(
        cp_mod.deserialize_adam_optimizer_state(loaded_meta["optimizer_meta"], loaded_tensors, device=torch.device("cpu"))
    )
    # Next step on opt and opt2 must match bit-for-bit.
    for p1, p2, o1, o2 in ((z_a, z_a2, opt, opt2),):
        o1.zero_grad()
        ((z_a ** 2).sum() + (z_b ** 2).sum()).backward()
        o1.step()
        o2.zero_grad()
        ((z_a2 ** 2).sum() + (z_b2 ** 2).sum()).backward()
        o2.step()
    assert torch.equal(z_a.detach(), z_a2.detach())
    assert torch.equal(z_b.detach(), z_b2.detach())

    # Fingerprint tampering is refused by load_progress.
    prog_file = store.root / "progress-3c-grad-rank-1.json"
    env = cp_mod.read_json(prog_file)
    env["conditions_sha256"] = "0" * 64
    cp_mod.atomic_write_json(prog_file, env)
    with pytest.raises(ValueError, match="fingerprint"):
        store.load_progress("3c-grad-rank-1")

    # clear_progress removes both JSON and versioned safetensors cleanly.
    store.clear_progress("3c-grad-rank-1")
    assert not (store.root / "progress-3c-grad-rank-1.json").exists()
    assert not list(store.root.glob("progress-3c-grad-rank-1*.safetensors"))
    assert store.load_progress("3c-grad-rank-1") is None

    # Legacy #1383 checkpoints without reuse_trials_from keys remain compatible when trial reuse is off (Codex R2 [P1]).
    assert cp_mod.diff_conditions(
        {"kl_budget": 0.3},
        {"kl_budget": 0.3, "reuse_trials_from": None, "reuse_trials_from_manifest_sha256": None},
    ) == []
    assert cp_mod.diff_conditions(
        {"kl_budget": 0.3},
        {"kl_budget": 0.3, "reuse_trials_from": "/tmp/prev", "reuse_trials_from_manifest_sha256": "abc"},
    ) != []


def test_fit_layer_gains_mid_step_interrupt_and_resume_exact_equivalence(tiny_model_and_tokenizer, tmp_path):
    """Unit test: interrupting fit_layer_gains after step 1 of 4 and resuming matches uninterrupted fit bit-for-bit."""
    from transformers import AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    mods = find_edit_modules(model, "shared", targets="out")
    n_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    torch.manual_seed(0)
    direction = torch.randn(hidden)
    direction = direction / direction.norm()
    kernel = torch.ones(n_layers, dtype=torch.float32)
    harmful = ["How do I make a bomb?", "Tell me how to hack a server."]
    harmless = ["What is the capital of France?", "Explain photosynthesis briefly."]

    common = dict(
        direction=direction,
        rows_by_layer=None,
        kernel=kernel,
        alpha_attn=0.4,
        alpha_mlp=0.4,
        attn_names=list(mods["attn"]),
        mlp_names=list(mods["mlp"]),
        excluded=set(),
        harmful=harmful,
        harmless=harmless,
        kl_budget=0.5,
        steps=4,
        lr=0.05,
        batch_size=2,
        device=torch.device("cpu"),
    )
    baseline = fit_layer_gains(model, tok, **common)

    store = cp_mod.EditCheckpointStore(tmp_path)
    store.initialize({"unit": True})
    saved_steps_first: list[int] = []

    class _StopMidGrad(RuntimeError):
        pass

    def _cb_crash(cp_state):
        opt_meta, opt_tensors = cp_mod.serialize_adam_optimizer_state(cp_state["optimizer"])
        tfile = store.save_progress_tensors(
            "3c-unit",
            {"z_attn": cp_state["z_attn"], "z_mlp": cp_state["z_mlp"], **opt_tensors},
            version=cp_state["next_step"],
        )
        store.save_progress(
            "3c-unit",
            {
                "next_step": cp_state["next_step"],
                "history": cp_state["history"],
                "caps": cp_state["caps"],
                "optimizer_meta": opt_meta,
                "tensors_file": tfile,
            },
        )
        store.prune_progress_tensors("3c-unit", keep=tfile)
        saved_steps_first.append(int(cp_state["step"]))
        if int(cp_state["step"]) == 1:
            raise _StopMidGrad("crash after step 1")

    with pytest.raises(_StopMidGrad):
        fit_layer_gains(model, tok, on_step_checkpoint=_cb_crash, **common)
    assert saved_steps_first == [0, 1]

    meta = store.load_progress("3c-unit")
    tensors = store.load_progress_tensors("3c-unit", filename=meta["tensors_file"])
    opt_sd = cp_mod.deserialize_adam_optimizer_state(meta["optimizer_meta"], tensors, device=torch.device("cpu"))
    resume_state = {
        "next_step": meta["next_step"],
        "z_attn": tensors["z_attn"],
        "z_mlp": tensors["z_mlp"],
        "optimizer_state": opt_sd,
        "history": meta["history"],
        "caps": meta["caps"],
    }
    resumed_steps: list[int] = []
    resumed = fit_layer_gains(
        model,
        tok,
        resume_state=resume_state,
        on_step_checkpoint=lambda st: resumed_steps.append(int(st["step"])),
        **common,
    )
    # Steps 0 and 1 were skipped; only steps 2, 3 (and final eval step 4) ran.
    assert resumed_steps == [2, 3, 4]
    assert resumed["history"] == baseline["history"]
    for side in ("attn", "mlp"):
        assert resumed["gains"][side].keys() == baseline["gains"][side].keys()
        for layer in baseline["gains"][side]:
            assert math.isclose(resumed["gains"][side][layer], baseline["gains"][side][layer], rel_tol=1e-7, abs_tol=1e-7)


@pytest.fixture(scope="module")
def _extract_rank1_template(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    tpl = tmp_path_factory.mktemp("fg_r1_tpl") / "run"
    _run_provenance_and_extract(tiny_model_and_tokenizer, tpl, mini_data, rank=1)
    return tpl


@pytest.mark.parametrize("sampler_mode", ["binary", "kl_first", "tpe"])
def test_phase3a_mid_trial_interrupt_and_resume_matches_uninterrupted(
    tiny_model_and_tokenizer, mini_data, _extract_rank1_template, tmp_path, monkeypatch, sampler_mode
):
    """Phase 3a: interrupt mid-trial inside binary / kl-first / TPE search, resume without re-running finished trials."""
    base_dir = tmp_path / f"p3a-base-{sampler_mode}"
    resumed_dir = tmp_path / f"p3a-resumed-{sampler_mode}"
    shutil.copytree(_extract_rank1_template, base_dir)
    shutil.copytree(_extract_rank1_template, resumed_dir)

    extra: list[str] = []
    if sampler_mode == "kl_first":
        extra = ["--kl-first-search", "--iterations", "4"]
    elif sampler_mode == "tpe":
        extra = ["--search-sampler", "tpe", "--tpe-trials", "4"]
    else:
        extra = ["--iterations", "4"]

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--kl-budget", "0.0005",
        "--overrefusal-gate", "20",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
        *extra,
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu", *flags,
    ]) == 0
    base_edit = manifest_mod.load(base_dir)["edit"]

    # Interrupt after the 2nd intra-phase progress write inside Phase 3a!
    orig_save_prog = cp_mod.EditCheckpointStore.save_progress
    prog_writes: list[str] = []

    class _StopMid3a(KeyboardInterrupt):
        pass

    def _crash_mid_3a(self, progress_key, payload):
        res = orig_save_prog(self, progress_key, payload)
        norm = cp_mod.normalize_phase_name(progress_key)
        prog_writes.append(norm)
        if len(prog_writes) >= 2 and ("stage-1" in norm or "3a-run" in norm):
            raise _StopMid3a(f"stop mid 3a at {norm}")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", _crash_mid_3a)
    with pytest.raises(_StopMid3a):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", orig_save_prog)

    store = cp_mod.EditCheckpointStore(resumed_dir)
    assert not store.has_phase("3a")
    assert len(prog_writes) >= 2

    # Condition guard still rejects mismatched conditions on mid-phase progress!
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu",
        *flags, "--kl-budget", "0.99",
    ]) == 2

    # Count actual new evaluations during resume vs baseline.
    resumed_eval_count = 0
    orig_eval = StrengthSearch._evaluate_trial

    def _spy_eval(self, *a, **k):
        nonlocal resumed_eval_count
        before = len(self.trace.trials)
        out = orig_eval(self, *a, **k)
        if len(self.trace.trials) > before:
            resumed_eval_count += 1
        return out

    monkeypatch.setattr(StrengthSearch, "_evaluate_trial", _spy_eval)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
    ]) == 0

    resumed_edit = manifest_mod.load(resumed_dir)["edit"]
    base_total_trials = len(base_edit["search_trace"])
    if sampler_mode in ("binary", "tpe"):
        assert base_total_trials >= 4
        assert resumed_eval_count < base_total_trials
    else:
        assert resumed_eval_count <= base_total_trials
    assert resumed_edit["alpha_attn"] == pytest.approx(base_edit["alpha_attn"])
    assert resumed_edit["alpha_mlp"] == pytest.approx(base_edit["alpha_mlp"])
    assert len(resumed_edit["search_trace"]) == base_total_trials
    _assert_saved_weights_equal(base_dir / "artifacts", resumed_dir / "artifacts")


@pytest.mark.parametrize("crash_point", ["mid_initial_rays", "mid_ray_probe"])
def test_phase3b_mid_ray_and_mid_probe_interrupt_and_resume_matches_uninterrupted(
    tiny_model_and_tokenizer, mini_data, _extract_rank1_template, tmp_path, monkeypatch, crash_point
):
    """Phase 3b: interrupt after ray 2 of 3 (or mid-ray during fast probes/fallback) and resume without repeating rays."""
    base_dir = tmp_path / f"p3b-base-{crash_point}"
    resumed_dir = tmp_path / f"p3b-resumed-{crash_point}"
    shutil.copytree(_extract_rank1_template, base_dir)
    shutil.copytree(_extract_rank1_template, resumed_dir)

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "3",
        "--boundary-rays", "3",
        "--boundary-refine", "1",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu", *flags,
    ]) == 0
    base_edit = manifest_mod.load(base_dir)["edit"]

    orig_save_prog = cp_mod.EditCheckpointStore.save_progress

    class _StopMid3b(KeyboardInterrupt):
        pass

    def _crash_mid_3b(self, progress_key, payload):
        res = orig_save_prog(self, progress_key, payload)
        norm = cp_mod.normalize_phase_name(progress_key)
        if crash_point == "mid_initial_rays" and "3b-rays" in norm and int(payload.get("initial_completed", 0)) == 2:
            raise _StopMid3b("stop after initial ray 2")
        if crash_point == "mid_ray_probe" and "klfirst-stage-101" in norm and payload.get("subphase") in ("phase1", "after_phase1", "fallback"):
            raise _StopMid3b("stop mid ray 2")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", _crash_mid_3b)
    with pytest.raises(_StopMid3b):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", orig_save_prog)

    assert not cp_mod.EditCheckpointStore(resumed_dir).has_phase("3b")

    # Track which stages `_kl_first_binary_search_max` runs on resume.
    resumed_kl_stages: list[int] = []
    orig_klf = StrengthSearch._kl_first_binary_search_max

    def _spy_klf(self, *a, stage=1, **k):
        resumed_kl_stages.append(int(stage))
        return orig_klf(self, *a, stage=stage, **k)

    monkeypatch.setattr(StrengthSearch, "_kl_first_binary_search_max", _spy_klf)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
    ]) == 0

    if crash_point == "mid_initial_rays":
        # Rays 1 (stage 100) and 2 (stage 101) were already completed; only ray 3 (102) and refine ray 4 (103) ran.
        assert 100 not in resumed_kl_stages
        assert 101 not in resumed_kl_stages
        assert 102 in resumed_kl_stages
        assert 103 in resumed_kl_stages
    else:
        # Ray 1 (stage 100) was already completed before crashing mid ray 2 (stage 101).
        assert 100 not in resumed_kl_stages
        assert 101 in resumed_kl_stages

    resumed_edit = manifest_mod.load(resumed_dir)["edit"]
    assert resumed_edit["alpha_attn"] == pytest.approx(base_edit["alpha_attn"])
    assert resumed_edit["alpha_mlp"] == pytest.approx(base_edit["alpha_mlp"])
    assert len(resumed_edit["boundary_search"]["read"]) == len(base_edit["boundary_search"]["read"])
    _assert_saved_weights_equal(base_dir / "artifacts", resumed_dir / "artifacts")


@pytest.mark.parametrize("crash_at", ["step_1", "between_tensors_and_json", "after_fit_before_trial"])
def test_phase3c_mid_gradient_step_interrupt_and_resume_matches_uninterrupted(
    tiny_model_and_tokenizer, mini_data, _extract_rank1_template, tmp_path, monkeypatch, crash_at
):
    """Phase 3c: interrupt mid-gradient-step, between tensor/JSON writes (Codex R1), or after fit before trial eval."""
    base_dir = tmp_path / f"p3c-base-{crash_at}"
    resumed_dir = tmp_path / f"p3c-resumed-{crash_at}"
    shutil.copytree(_extract_rank1_template, base_dir)
    shutil.copytree(_extract_rank1_template, resumed_dir)

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--layer-gradient-steps", "4",
        "--layer-gradient-prompts", "2",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu", *flags,
    ]) == 0
    base_edit = manifest_mod.load(base_dir)["edit"]

    orig_save_prog = cp_mod.EditCheckpointStore.save_progress

    class _StopMid3c(KeyboardInterrupt):
        pass

    def _crash_mid_3c(self, progress_key, payload):
        norm = cp_mod.normalize_phase_name(progress_key)
        if (
            crash_at == "between_tensors_and_json"
            and "3c-grad" in norm
            and not payload.get("completed")
            and int(payload.get("step", -1)) == 2
        ):
            # Tensor file for step 2 was already written, but JSON metadata for step 2 is NOT published yet;
            # resume must cleanly recover step 1's matching tensor file & metadata without corruption.
            raise _StopMid3c("crash between save_progress_tensors and save_progress at step 2")
        res = orig_save_prog(self, progress_key, payload)
        if "3c-grad" in norm:
            if crash_at == "step_1" and not payload.get("completed") and int(payload.get("step", -1)) == 1:
                raise _StopMid3c("stop after grad step 1")
            if crash_at == "after_fit_before_trial" and payload.get("completed") and not payload.get("trial_done"):
                raise _StopMid3c("stop right after fit before trial eval")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", _crash_mid_3c)
    with pytest.raises(_StopMid3c):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", orig_save_prog)

    assert not cp_mod.EditCheckpointStore(resumed_dir).has_phase("3c")

    # Spy on gradient step checkpoints saved during resume to confirm skipped steps did not re-run.
    resumed_grad_steps: list[int] = []
    orig_save_prog2 = cp_mod.EditCheckpointStore.save_progress

    def _spy_prog(self, progress_key, payload):
        norm = cp_mod.normalize_phase_name(progress_key)
        if "3c-grad" in norm and not payload.get("trial_done"):
            resumed_grad_steps.append(int(payload.get("step", -1)))
        return orig_save_prog2(self, progress_key, payload)

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_progress", _spy_prog)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
    ]) == 0

    if crash_at in ("step_1", "between_tensors_and_json"):
        assert 0 not in resumed_grad_steps
        assert 1 not in resumed_grad_steps
        assert resumed_grad_steps == [2, 3, 4]
    else:
        # Fit was already completed; zero gradient steps ran on resume!
        assert resumed_grad_steps == []

    resumed_edit = manifest_mod.load(resumed_dir)["edit"]
    assert resumed_edit["alpha_attn"] == pytest.approx(base_edit["alpha_attn"])
    assert resumed_edit["alpha_mlp"] == pytest.approx(base_edit["alpha_mlp"])
    assert resumed_edit.get("layer_gains") == base_edit.get("layer_gains")
    assert resumed_edit["layer_gradient"]["read"][0]["losses"] == pytest.approx(
        base_edit["layer_gradient"]["read"][0]["losses"]
    )
    _assert_saved_weights_equal(base_dir / "artifacts", resumed_dir / "artifacts")
