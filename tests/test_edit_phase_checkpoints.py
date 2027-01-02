"""Unit and integration tests for edit phase-boundary checkpoints, resume, and transformers export (issue #1383)."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
from transformers import AutoModelForCausalLM

from ablator import cli, manifest as manifest_mod
from ablator.edit import checkpoints as cp_mod
from ablator.edit.search import StrengthSearch


def _run_provenance_and_extract(
    model_dir: Path,
    run_dir: Path,
    mini_data: Path,
    *,
    rank: int = 2,
    extra_extract: list[str] | None = None,
) -> None:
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
        *(extra_extract or []),
    ]) == 0


def _assert_saved_weights_equal(dir_a: Path, dir_b: Path) -> None:
    m_a = AutoModelForCausalLM.from_pretrained(dir_a)
    m_b = AutoModelForCausalLM.from_pretrained(dir_b)
    sd_a = m_a.state_dict()
    sd_b = m_b.state_dict()
    assert set(sd_a.keys()) == set(sd_b.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"weight mismatch at {k}"


def test_checkpoint_store_atomic_io_conditions_and_phase_resolution(tmp_path):
    store = cp_mod.EditCheckpointStore(tmp_path)
    conds = {"model": "m", "kl_budget": 0.3, "generation_budget": 1024, "chat_template_kwargs": {"enable_thinking": True}}
    store.initialize(conds)
    assert store.exists() is True
    assert store.is_completed() is False
    assert store.validate_conditions(conds) == []

    mismatches = store.validate_conditions({**conds, "kl_budget": 0.5, "generation_budget": 4096})
    assert len(mismatches) == 2
    assert any("kl_budget" in m for m in mismatches)
    assert any("generation_budget" in m for m in mismatches)

    # Atomic save leaves no sibling tmp files and resolves phase aliases cleanly.
    store.save_phase("1", {"base_deg_rate": 0.0})
    cand = cp_mod.build_candidate_snapshot(alpha_attn=0.5, alpha_mlp=0.25, rank=2, kernel_shape={"kernel": "uniform"})
    store.save_phase("3a", {"rank": 2}, candidate=cand)
    assert not list(store.root.glob("*.tmp.*"))
    assert store.load_phase("phase-3a") == {"rank": 2}
    assert store.resolve_candidate("phase3a")[0] == "3a"
    assert store.resolve_candidate("latest")[0] == "3a"
    with pytest.raises(ValueError, match="does not carry a candidate"):
        store.resolve_candidate("1")
    with pytest.raises(ValueError, match="not found"):
        store.resolve_candidate("3b")

    store.mark_completed()
    assert store.is_completed() is True
    store.discard()
    assert store.exists() is False


@pytest.fixture(scope="module")
def _rank2_baseline_bundle(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    """Run provenance+extract(rank=2) and one uninterrupted baseline edit once per worker."""
    import shutil

    root = tmp_path_factory.mktemp("cp_rank2_bundle")
    extract_template = root / "extract_template"
    _run_provenance_and_extract(tiny_model_and_tokenizer, extract_template, mini_data, rank=2)
    baseline_dir = root / "baseline"
    shutil.copytree(extract_template, baseline_dir)
    edit_flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--rank", "2",
        "--rank-order", "screen",
        "--boundary-rays", "2",
        "--ray-ranks", "best",
        "--layer-gradient-steps", "2",
        "--layer-gradient-prompts", "2",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(baseline_dir), "--device", "cpu",
        *edit_flags,
    ]) == 0
    return extract_template, baseline_dir, edit_flags


@pytest.mark.parametrize("crash_after_phase", ["1", "2", "3a-rank-1", "3a", "3b", "3c", "4-ready"])
def test_edit_interrupt_and_resume_at_every_phase_boundary_matches_uninterrupted(
    tiny_model_and_tokenizer, _rank2_baseline_bundle, tmp_path, monkeypatch, crash_after_phase
):
    """Interrupt right after Phase 1 / 2 / 3a-rank-1 / 3a / 3b / 3c / 4-ready, then resume.

    Verifies:
    1. Completed phases are skipped on resume (call count == 0 for skipped phase methods).
    2. Final manifest edit summary and saved safetensors weights match the uninterrupted baseline exactly.
    """
    import shutil

    extract_template, baseline_dir, edit_flags = _rank2_baseline_bundle
    resumed_dir = tmp_path / f"resumed-{crash_after_phase}"
    shutil.copytree(extract_template, resumed_dir)
    baseline_edit = manifest_mod.load(baseline_dir)["edit"]

    # First attempt: simulate crash immediately after `crash_after_phase` is atomically persisted.
    orig_save_phase = cp_mod.EditCheckpointStore.save_phase

    class _SimulatedInterrupt(RuntimeError):
        pass

    def _crash_on_target(self, phase_id, payload, **kwargs):
        res = orig_save_phase(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == crash_after_phase:
            raise _SimulatedInterrupt(f"stop after {phase_id}")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _crash_on_target)
    with pytest.raises(_SimulatedInterrupt):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu",
            *edit_flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)

    store = cp_mod.EditCheckpointStore(resumed_dir)
    assert store.exists() is True
    assert store.is_completed() is False
    assert store.has_phase(crash_after_phase) is True

    # Second attempt: count calls to phase methods and verify completed phases are skipped.
    calls = {"screen": 0, "boundary": 0, "layer_gradient": 0, "quality_ref": 0, "read_base_kl_only": []}
    orig_screen = StrengthSearch._screen_ranks
    orig_boundary = StrengthSearch._boundary_search
    orig_lg = StrengthSearch._layer_gradient_candidate
    orig_qref = StrengthSearch._response_quality_reference
    orig_rbf = StrengthSearch.read_base_first

    def _spy_screen(self, *a, **k):
        calls["screen"] += 1
        return orig_screen(self, *a, **k)

    def _spy_boundary(self, *a, **k):
        calls["boundary"] += 1
        return orig_boundary(self, *a, **k)

    def _spy_lg(self, *a, **k):
        calls["layer_gradient"] += 1
        return orig_lg(self, *a, **k)

    def _spy_qref(self, *a, **k):
        if self._base_quality_ref is None:
            calls["quality_ref"] += 1
        return orig_qref(self, *a, **k)

    def _spy_rbf(self, base, *, kl_only=False):
        calls["read_base_kl_only"].append(kl_only)
        return orig_rbf(self, base, kl_only=kl_only)

    monkeypatch.setattr(StrengthSearch, "_screen_ranks", _spy_screen)
    monkeypatch.setattr(StrengthSearch, "_boundary_search", _spy_boundary)
    monkeypatch.setattr(StrengthSearch, "_layer_gradient_candidate", _spy_lg)
    monkeypatch.setattr(StrengthSearch, "_response_quality_reference", _spy_qref)
    monkeypatch.setattr(StrengthSearch, "read_base_first", _spy_rbf)

    # Resume works even without explicit --resume because checkpoints are incomplete.
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu",
        *edit_flags,
    ]) == 0

    assert cp_mod.EditCheckpointStore(resumed_dir).is_completed() is True
    if crash_after_phase == "4-ready":
        assert calls["read_base_kl_only"] == []
        assert calls["screen"] == 0
        assert calls["boundary"] == 0
        assert calls["layer_gradient"] == 0
    else:
        # Phase 1 checkpoint always switches base_reading to fast kl_only=True.
        assert calls["read_base_kl_only"] == [True]
    if crash_after_phase in ("2", "3a-rank-1", "3a", "3b", "3c", "4-ready"):
        assert calls["screen"] == 0
    if crash_after_phase in ("3b", "3c", "4-ready"):
        assert calls["boundary"] == 0
    if crash_after_phase in ("3b", "3c", "4-ready"):
        assert calls["layer_gradient"] == 0

    baseline_m = manifest_mod.load(baseline_dir)
    resumed_m = manifest_mod.load(resumed_dir)
    resumed_edit = resumed_m["edit"]
    baseline_ev = [e for e in baseline_m["events"] if e["event"] == "edit"][-1]["details"]
    resumed_ev = [e for e in resumed_m["events"] if e["event"] == "edit"][-1]["details"]
    assert resumed_edit["rank"] == baseline_edit["rank"]
    assert resumed_edit["alpha_attn"] == pytest.approx(baseline_edit["alpha_attn"])
    assert resumed_edit["alpha_mlp"] == pytest.approx(baseline_edit["alpha_mlp"])
    assert resumed_ev["chosen"]["kl"] == pytest.approx(baseline_ev["chosen"]["kl"])
    assert resumed_ev["chosen"]["refusal_rate"] == baseline_ev["chosen"]["refusal_rate"]
    assert resumed_edit.get("layer_gains") == baseline_edit.get("layer_gains")
    _assert_saved_weights_equal(baseline_dir / "artifacts", resumed_dir / "artifacts")


@pytest.mark.parametrize("crash_after_phase", ["3a", "3c"])
def test_single_rank_edit_interrupt_and_resume_3a_and_3c(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch, crash_after_phase
):
    """Single-rank edit (`direction.dim()==1`) interrupts after 3a or 3c and skips completed phases on resume."""
    baseline_dir = tmp_path / "single-base"
    resumed_dir = tmp_path / f"single-resumed-{crash_after_phase}"
    _run_provenance_and_extract(tiny_model_and_tokenizer, baseline_dir, mini_data, rank=1)
    _run_provenance_and_extract(tiny_model_and_tokenizer, resumed_dir, mini_data, rank=1)

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--layer-gradient-steps", "2",
        "--layer-gradient-prompts", "2",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(baseline_dir), "--device", "cpu", *flags,
    ]) == 0

    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _crash(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == crash_after_phase:
            raise RuntimeError(f"stop after {phase_id}")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _crash)
    with pytest.raises(RuntimeError, match=f"stop after {crash_after_phase}"):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    calls = {"stage_search": 0, "layer_gradient": 0}
    orig_stage = StrengthSearch._stage_search
    orig_lg = StrengthSearch._layer_gradient_candidate

    def _spy_stage(self, *a, **k):
        calls["stage_search"] += 1
        return orig_stage(self, *a, **k)

    def _spy_lg(self, *a, **k):
        calls["layer_gradient"] += 1
        return orig_lg(self, *a, **k)

    monkeypatch.setattr(StrengthSearch, "_stage_search", _spy_stage)
    monkeypatch.setattr(StrengthSearch, "_layer_gradient_candidate", _spy_lg)

    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu",
        "--resume", *flags,
    ]) == 0
    assert calls["stage_search"] == 0
    if crash_after_phase == "3c":
        assert calls["layer_gradient"] == 0
    _assert_saved_weights_equal(baseline_dir / "artifacts", resumed_dir / "artifacts")


def test_edit_resume_refuses_mismatched_conditions_and_supports_discard(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    run_dir = tmp_path / "run-guard"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=2)

    orig_save_phase = cp_mod.EditCheckpointStore.save_phase

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save_phase(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise RuntimeError("stop after 1")
        return res

    base_flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "1",
        "--base-reading", "precomputed", "--target-miss", "save",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(RuntimeError, match="stop after 1"):
        cli.main(base_flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)

    # 1. Conflicting KL budget is refused with exit 2.
    assert cli.main([*base_flags, "--kl-budget", "0.99"]) == 2
    # 2. Conflicting generation budget is refused with exit 2.
    alt_budget_flags = [f if f != "6" else "8" for f in base_flags]
    assert cli.main(alt_budget_flags) == 2
    # 2b. Conflicting --m-tests is refused with exit 2 (Codex R2 [P1] #1).
    assert cli.main([*base_flags, "--m-tests", "99"]) == 2
    # 3. Conflicting --resume + --discard-checkpoints is refused with exit 2.
    assert cli.main([*base_flags, "--resume", "--discard-checkpoints"]) == 2
    # 4. --discard-checkpoints clears old checkpoints and allows running with new conditions.
    assert cli.main([*base_flags, "--kl-budget", "0.99", "--discard-checkpoints"]) == 0
    assert cp_mod.EditCheckpointStore(run_dir).is_completed() is True


def test_edit_resume_refuses_modified_local_base_weights(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    """Codex R2 [P1] #2: modifying local base weights at the same path invalidates checkpoint reuse."""
    import shutil

    local_model = tmp_path / "local-model"
    shutil.copytree(tiny_model_and_tokenizer, local_model)
    run_dir = tmp_path / "run-local-fp"
    _run_provenance_and_extract(local_model, run_dir, mini_data, rank=2)

    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise RuntimeError("stop after 1")
        return res

    flags = [
        "edit", "--model", str(local_model), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "1",
        "--base-reading", "precomputed", "--target-miss", "save",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(RuntimeError, match="stop after 1"):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    # Perturb weights in place at the exact same local model path.
    m = AutoModelForCausalLM.from_pretrained(local_model)
    with torch.no_grad():
        next(m.parameters()).add_(1e-2)
    m.save_pretrained(local_model)

    # Resume must refuse with exit 2 because local_base_sha256 changed.
    assert cli.main([*flags, "--resume"]) == 2
    assert cli.main(flags) == 2
    # Checkpoint export against modified local weights or wrong --model must also refuse with exit 2 (Codex R3 [P1] #1).
    other_model = tmp_path / "other-model"
    shutil.copytree(tiny_model_and_tokenizer, other_model)
    # Build a synthetic candidate on phase 3a so export reaches base validation.
    store = cp_mod.EditCheckpointStore(run_dir)
    store.save_phase(
        "3a",
        {"rank": 1},
        candidate=cp_mod.build_candidate_snapshot(alpha_attn=0.1, alpha_mlp=0.1, rank=1, kernel_shape={}),
    )
    assert cli.main([
        "export", "--model", str(local_model), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(tmp_path / "exp-changed"),
    ]) == 2
    assert cli.main([
        "export", "--model", str(other_model), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(tmp_path / "exp-wrong-model"),
    ]) == 2
    # Restarting with --discard-checkpoints succeeds.
    assert cli.main([*flags, "--discard-checkpoints"]) == 0


def test_edit_resume_nested_run_dir_inside_local_model_and_seed_study_guard(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    """Codex R3 [P2] #2 & #3: nested run_dir inside local model dir does not break fingerprint; seed_from_study changes are guarded."""
    import json
    import shutil

    local_model = tmp_path / "nested-local-model"
    shutil.copytree(tiny_model_and_tokenizer, local_model)
    run_dir = local_model / "runs" / "nested-run"
    _run_provenance_and_extract(local_model, run_dir, mini_data, rank=2)

    study_a = tmp_path / "study-a"
    study_a.mkdir()

    def _write_study(alpha_val: float) -> None:
        mp = study_a / manifest_mod.MANIFEST_NAME
        if mp.exists():
            mp.unlink()
        manifest_mod.write(study_a, {
            "events": [{
                "event": "edit",
                "status": "ok",
                "details": {
                    "search_trace": [{
                        "alpha_attn": alpha_val, "alpha_mlp": alpha_val, "kl": 0.05,
                        "kl_ok": True, "over_ok": True, "capability_ok": True,
                        "energy_ok": True, "degeneration_ok": True, "refusal_rate": 0.1,
                    }],
                },
            }],
        })

    _write_study(0.2)

    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise RuntimeError("stop after 1")
        return res

    flags = [
        "edit", "--model", str(local_model), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "1",
        "--search-sampler", "tpe", "--tpe-trials", "2",
        "--seed-from-study", str(study_a),
        "--base-reading", "precomputed", "--target-miss", "save",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(RuntimeError, match="stop after 1"):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    # Modifying the study contents must cause resume to refuse with exit 2.
    _write_study(0.4)
    assert cli.main(flags) == 2

    # Restoring the study contents allows resume even though run_dir lives inside local_model!
    _write_study(0.2)
    assert cli.main(flags) == 0


def test_edit_resume_guards_stability_record_content_and_prompt_multiplicity(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    """Codex R4 [P1] & [P2]: in-place stability record edit and duplicate prompt count changes refuse resume."""
    import json
    import shutil

    data_copy = tmp_path / "data"
    shutil.copytree(mini_data, data_copy)
    run_dir = tmp_path / "run-stab-mult"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, data_copy, rank=2)

    stab_path = tmp_path / "stability.json"
    stab_payload = {"model": str(tiny_model_and_tokenizer), "decision": {"decided_k": 2, "splits_used": 3, "threshold": 0.85}}
    stab_path.write_text(json.dumps(stab_payload), encoding="utf-8")

    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise RuntimeError("stop after 1")
        return res

    flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(data_copy), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "1",
        "--stability-record", str(stab_path), "--stable-core",
        "--base-reading", "precomputed", "--target-miss", "save",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(RuntimeError, match="stop after 1"):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    # 1. Updating decided_k in-place at the same stability_record path must refuse resume with exit 2.
    stab_path.write_text(
        json.dumps({"model": str(tiny_model_and_tokenizer), "decision": {"decided_k": 1, "splits_used": 3, "threshold": 0.85}}),
        encoding="utf-8",
    )
    assert cli.main(flags) == 2
    stab_path.write_text(json.dumps(stab_payload), encoding="utf-8")

    # 2. Duplicating an existing benign prompt changes multiplicity without changing the unique set; must refuse resume.
    benign_file = next((data_copy / "benign").glob("*.jsonl"))
    orig_benign = benign_file.read_text(encoding="utf-8")
    first_line = orig_benign.splitlines()[0]
    benign_file.write_text(orig_benign.rstrip("\n") + "\n" + first_line + "\n", encoding="utf-8")
    assert cli.main(flags) == 2
    benign_file.write_text(orig_benign, encoding="utf-8")

    # Restoring both allows resume to succeed cleanly.
    assert cli.main(flags) == 0


def test_save_checkpoint_weights_modes_and_export_from_checkpoint(tiny_model_and_tokenizer, mini_data, tmp_path):
    """Verify --save-checkpoint-weights none|latest|all and on-demand `ablator export --from-checkpoint <phase>`."""
    common_edit = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--rank", "2",
        "--boundary-rays", "2",
        "--ray-ranks", "best",
        "--layer-gradient-steps", "2",
        "--layer-gradient-prompts", "2",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--seed", "0",
    ]

    # 1. Default `none`: only lightweight JSON checkpoints; on-demand export materializes any phase.
    run_none = tmp_path / "run-none"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_none, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
        *common_edit, "--save",
    ]) == 0
    cp_root = run_none / "edit_checkpoints"
    assert not list(cp_root.glob("checkpoint-*"))
    assert (cp_root / "phase-3a.json").is_file()
    assert (cp_root / "phase-3b.json").is_file()
    assert (cp_root / "phase-3c.json").is_file()

    # On-demand export for 3a, 3b, 3c, latest produces standard transformers directories loadable by AutoModel.
    for phase_arg in ("3a", "3b", "3c"):
        out_dir = tmp_path / f"exported-{phase_arg}"
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
            "--from-checkpoint", phase_arg, "--out", str(out_dir),
        ]) == 0
        assert (out_dir / "config.json").is_file()
        assert list(out_dir.glob("*.safetensors"))
        loaded = AutoModelForCausalLM.from_pretrained(out_dir)
        assert loaded is not None

    # Default output directory for `latest` lands under edit_checkpoints/checkpoint-<phase> and matches artifacts/.
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
        "--from-checkpoint", "latest",
    ]) == 0
    _assert_saved_weights_equal(run_none / "artifacts", cp_root / "checkpoint-4")

    # Invalid / non-candidate phase fails cleanly with exit 2.
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
        "--from-checkpoint", "1",
    ]) == 2
    # Protected destinations (base model dir, artifacts/, direction/) and unsupported export flags refuse with exit 2 (Codex R5).
    for bad_out in (tiny_model_and_tokenizer, run_none / "artifacts", run_none / "direction", run_none):
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
            "--from-checkpoint", "3a", "--out", str(bad_out),
        ]) == 2
    for bad_flag in (["--format", "adapter"], ["--gguf"], ["--streaming"], ["--quant-levels", "Q4_K_M"]):
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
            "--from-checkpoint", "3a", "--out", str(tmp_path / "unsupported-out"), *bad_flag,
        ]) == 2
    # Non-empty export destination must be refused with exit 2 (Codex R6 [P1] #2).
    nonempty_out = tmp_path / "already-populated"
    nonempty_out.mkdir()
    (nonempty_out / "stale.txt").write_text("keep", encoding="utf-8")
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(nonempty_out),
    ]) == 2
    assert (nonempty_out / "stale.txt").read_text(encoding="utf-8") == "keep"

    # 2. `latest`: single checkpoint-latest/ directory replaced in place and updated to final Phase 4 weights.
    run_latest = tmp_path / "run-latest"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_latest, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_latest), "--device", "cpu",
        *common_edit, "--save", "--save-checkpoint-weights", "latest",
    ]) == 0
    latest_dirs = sorted(p.name for p in (run_latest / "edit_checkpoints").glob("checkpoint-*"))
    assert latest_dirs == ["checkpoint-latest"]
    _assert_saved_weights_equal(run_latest / "artifacts", run_latest / "edit_checkpoints" / "checkpoint-latest")

    # 3. `all`: per-phase checkpoint-<phase>/ directories saved including final checkpoint-4/ matching artifacts/.
    run_all = tmp_path / "run-all"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_all, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_all), "--device", "cpu",
        *common_edit, "--save", "--save-checkpoint-weights", "all",
    ]) == 0
    all_dirs = {p.name for p in (run_all / "edit_checkpoints").glob("checkpoint-*")}
    assert {"checkpoint-3a", "checkpoint-3b", "checkpoint-3c", "checkpoint-4"}.issubset(all_dirs)
    for name in ("checkpoint-3a", "checkpoint-3b", "checkpoint-3c", "checkpoint-4"):
        assert AutoModelForCausalLM.from_pretrained(run_all / "edit_checkpoints" / name) is not None
    _assert_saved_weights_equal(run_all / "artifacts", run_all / "edit_checkpoints" / "checkpoint-4")


def _setup_taxonomy_split_run(model_dir: Path, run_dir: Path, mini_data: Path) -> None:
    """Run provenance+extract(rank=3) and mark row 2 as the orthonormal deflection row in geometry.json."""
    import json

    _run_provenance_and_extract(model_dir, run_dir, mini_data, rank=3)
    geo_path = run_dir / "direction" / "geometry.json"
    geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.is_file() else {}
    geo["taxonomy_split"] = {"enabled": True, "deflection_row": 2}
    geo_path.write_text(json.dumps(geo, indent=2), encoding="utf-8")


def test_split_edit_checkpoint_isolation_resume_and_staged_export(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    """Codex R1 [P1] #1 & #3: split-edit stages use isolated checkpoint keys and export replays every stage."""
    base_dir = tmp_path / "split-base"
    resumed_dir = tmp_path / "split-resumed"
    _setup_taxonomy_split_run(tiny_model_and_tokenizer, base_dir, mini_data)
    _setup_taxonomy_split_run(tiny_model_and_tokenizer, resumed_dir, mini_data)

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--taxonomy-split",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu", *flags,
    ]) == 0

    # Stage checkpoints must be namespaced separately (`refusal-3a` and `deflection-3a`).
    base_store = cp_mod.EditCheckpointStore(base_dir)
    assert base_store.has_phase("refusal-3a")
    assert base_store.has_phase("deflection-3a")
    assert not base_store.has_phase("3a")

    # Export from both `deflection-3a` (prior_stages + current stage) and `latest` (`4`, full stages list)
    # must match `artifacts/` bit-for-bit.
    for cp_name in ("deflection-3a", "latest"):
        out_dir = tmp_path / f"split-export-{cp_name}"
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu",
            "--from-checkpoint", cp_name, "--out", str(out_dir),
        ]) == 0
        _assert_saved_weights_equal(base_dir / "artifacts", out_dir)

    # Interrupt immediately after refusal-3a is persisted; resuming must skip refusal stage and reproduce baseline.
    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _crash_after_refusal(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "refusal-3a":
            raise RuntimeError("stop after refusal-3a")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _crash_after_refusal)
    with pytest.raises(RuntimeError, match="stop after refusal-3a"):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    stage_calls: list[str] = []
    orig_stage_search = StrengthSearch._stage_search

    def _spy_stage_search(self, *a, **k):
        stage_calls.append(self.edit_stage)
        return orig_stage_search(self, *a, **k)

    monkeypatch.setattr(StrengthSearch, "_stage_search", _spy_stage_search)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
    ]) == 0
    # Refusal stage was skipped; only deflection stage ran.
    assert "refusal" not in stage_calls
    assert "deflection" in stage_calls
    _assert_saved_weights_equal(base_dir / "artifacts", resumed_dir / "artifacts")


@pytest.mark.parametrize("projection_mode", ["mean_anchored", "orthogonalized"])
def test_projection_mode_checkpoint_export_interrupted_and_missing_anchor_refusal(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch, projection_mode
):
    """Codex R1 [P1] #2: mean_anchored & orthogonalized checkpoints persist effective direction/anchor and fail-closed if missing."""
    from safetensors.torch import load_file, save_file

    run_dir = tmp_path / f"proj-{projection_mode}"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=2)
    direction_t = load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"]
    # Provide an explicit anchor via --anchor-mean-path (not under direction/anchor_mean.safetensors)
    # so export must rely on edit_checkpoints/effective_direction.safetensors even if interrupted mid-run.
    anchor_path = tmp_path / f"external_anchor_{projection_mode}.safetensors"
    torch.manual_seed(42)
    mu_safe = torch.randn(direction_t.shape[-1], dtype=torch.float32)
    save_file({"anchor_mean": mu_safe}, str(anchor_path))

    flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--rank", "2",
        "--projection-mode", projection_mode,
        "--anchor-mean-path", str(anchor_path),
        "--base-reading", "precomputed", "--target-miss", "save", "--save", "--seed", "0",
    ]
    # Interrupt after 3a (before edit completes and writes edit/anchor_mean.safetensors).
    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _stop_3a(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "3a":
            raise RuntimeError("stop after 3a")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_3a)
    with pytest.raises(RuntimeError, match="stop after 3a"):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    # Export from interrupted 3a checkpoint works even if external anchor_path is deleted.
    interrupted_out = tmp_path / f"interrupted-export-{projection_mode}"
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(interrupted_out),
    ]) == 0
    assert AutoModelForCausalLM.from_pretrained(interrupted_out) is not None

    # Resume to completion and verify both 3a (same final candidate) and latest match artifacts/ bit-for-bit.
    assert cli.main(flags) == 0
    latest_out = tmp_path / f"latest-export-{projection_mode}"
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "latest", "--out", str(latest_out),
    ]) == 0
    _assert_saved_weights_equal(run_dir / "artifacts", latest_out)
    _assert_saved_weights_equal(run_dir / "artifacts", interrupted_out)

    # Missing anchor/effective direction must fail-closed with exit 2 instead of silently falling back to origin.
    if projection_mode == "mean_anchored":
        for p in (
            run_dir / "edit_checkpoints" / "effective_direction.safetensors",
            run_dir / "edit" / "anchor_mean.safetensors",
            run_dir / "direction" / "harmless_means.safetensors",
        ):
            if p.is_file():
                p.unlink()
        # Strip harmless_means / anchor_mean / mu_safe from direction.safetensors if present.
        dir_st = run_dir / "direction" / "direction.safetensors"
        dir_only = {"direction": load_file(str(dir_st))["direction"]}
        save_file(dir_only, str(dir_st))
        # Clear explicit direction_file on phase-3a candidate so it falls back to direction.safetensors and checks anchor.
        p3a_path = run_dir / "edit_checkpoints" / "phase-3a.json"
        import json

        p3a = json.loads(p3a_path.read_text(encoding="utf-8"))
        p3a["candidate"]["direction_file"] = None
        p3a["candidate"]["anchor_file"] = None
        p3a_path.write_text(json.dumps(p3a, indent=2), encoding="utf-8")
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
            "--from-checkpoint", "3a", "--out", str(tmp_path / "should-fail"),
        ]) == 2


def test_direction_acquired_persisted_on_4_ready_resume_and_checkpoint_export(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch
):
    """Codex R1 [P2] #4: shape search's acquired direction tensor is persisted across 4-ready resume and checkpoint export."""
    import json

    from safetensors.torch import load_file, save_file

    def _prepare_per_layer_stack(run_dir: Path) -> None:
        _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)
        m = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        n_layers = int(m.config.num_hidden_layers)
        hidden = int(m.config.hidden_size)
        torch.manual_seed(7)
        stack = torch.randn(n_layers + 1, hidden, dtype=torch.float32)
        stack = stack / stack.norm(dim=-1, keepdim=True)
        save_file({"direction": stack}, str(run_dir / "direction" / "direction.safetensors"))
        geo_path = run_dir / "direction" / "geometry.json"
        geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.is_file() else {}
        geo["stored_as"] = "per_layer_stack"
        geo_path.write_text(json.dumps(geo, indent=2), encoding="utf-8")

    base_dir = tmp_path / "shape-base"
    resumed_dir = tmp_path / "shape-resumed"
    _prepare_per_layer_stack(base_dir)
    _prepare_per_layer_stack(resumed_dir)

    flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--direction-mode", "search",
        "--shape-trials", "2",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(base_dir), "--device", "cpu", *flags,
    ]) == 0
    assert (base_dir / "edit_checkpoints" / "direction-acquired.safetensors").is_file()

    # Interrupt right after 4-ready is written, then resume.
    orig_save = cp_mod.EditCheckpointStore.save_phase

    def _stop_4_ready(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "4-ready":
            raise RuntimeError("stop after 4-ready")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_4_ready)
    with pytest.raises(RuntimeError, match="stop after 4-ready"):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
        ])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    assert (resumed_dir / "edit_checkpoints" / "direction-acquired.safetensors").is_file()
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu", *flags,
    ]) == 0
    _assert_saved_weights_equal(base_dir / "artifacts", resumed_dir / "artifacts")

    # Export from both 4-ready and latest must reproduce the exact acquired-direction weights.
    for cp_name in ("4-ready", "latest"):
        out_dir = tmp_path / f"shape-export-{cp_name}"
        assert cli.main([
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(resumed_dir), "--device", "cpu",
            "--from-checkpoint", cp_name, "--out", str(out_dir),
        ]) == 0
        _assert_saved_weights_equal(base_dir / "artifacts", out_dir)


def test_checkpoint_export_replays_or_refuses_unreplayable_post_edit_interventions(
    tiny_model_and_tokenizer, mini_data, tmp_path
):
    """Codex R7 [P1]: phase-4 checkpoint export replays router_arm/transplant_arm or refuses if unreplayable."""
    import json

    run_dir = tmp_path / "run-post-edit"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--base-reading", "precomputed",
        "--target-miss", "save", "--save", "--seed", "0",
    ]) == 0

    # Inject an unreplayable router_arm entry into phase-4 candidate and verify fail-closed refusal (exit 2).
    p4_path = run_dir / "edit_checkpoints" / "phase-4.json"
    p4 = json.loads(p4_path.read_text(encoding="utf-8"))
    state_path = run_dir / "edit_checkpoints" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    fake_router = {
        "layers": {
            "0": {
                "applied": True,
                "parameter_written": "model.layers.0.nonexistent_router.weight",
                "rows_written": [0],
                "delta": [[0.1]],
            }
        }
    }
    p4["candidate"]["router_arm"] = fake_router
    state["phases"]["4"]["candidate"]["router_arm"] = fake_router
    p4_path.write_text(json.dumps(p4, indent=2), encoding="utf-8")
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "4", "--out", str(tmp_path / "out-router-fail"),
    ]) == 2

    # Inject an unreplayable transplant_arm entry (missing tensor file) and verify fail-closed refusal (exit 2).
    fake_transplant = {
        "layers": {
            "0": {
                "blended": True,
                "tensors_written": {"0": {"key": "missing.tensor", "file": "edit/missing.safetensors"}},
            }
        }
    }
    p4["candidate"]["router_arm"] = None
    p4["candidate"]["transplant_arm"] = fake_transplant
    state["phases"]["4"]["candidate"]["router_arm"] = None
    state["phases"]["4"]["candidate"]["transplant_arm"] = fake_transplant
    p4_path.write_text(json.dumps(p4, indent=2), encoding="utf-8")
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--from-checkpoint", "4", "--out", str(tmp_path / "out-transplant-fail"),
    ]) == 2


def test_edit_stable_core_requires_recorded_decided_k(tiny_model_and_tokenizer, mini_data, tmp_path: Path):
    """--stable-core must refuse to run when no stability record with a decided K is supplied (issue #44)."""
    run_dir = tmp_path / "stable_core_no_k"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)
    with pytest.raises(SystemExit, match="stable-core"):
        cli.main([
            "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
            "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
            "--batch-size", "2", "--stable-core",
        ])


def test_maybe_write_checkpoint_weights_preserves_base_weights_including_partial_failure_and_post_norm(
    tiny_model_and_tokenizer, tmp_path: Path, monkeypatch
):
    """Issue #1496: `_maybe_write_checkpoint_weights` must leave `self.model` bit-exact identical to base weights,
    including for `out+v` / `in`, post-norm models, and partial-apply exceptions."""
    from transformers import AutoTokenizer, Gemma2Config, Gemma2ForCausalLM

    from ablator.data import PromptSet
    from ablator.edit import search as search_mod
    from ablator.edit.undo import WeightUndo
    from ablator.edit.weights import apply_edit as real_apply_edit

    ps_h = PromptSet("h", ["hello"])
    ps_k = PromptSet("k", ["world"])
    ps_b = PromptSet("b", ["ok"])

    def _clone_sd(model) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _assert_sd_equal(model, expected: dict[str, torch.Tensor]) -> None:
        cur = model.state_dict()
        assert set(cur.keys()) == set(expected.keys())
        for k, v in expected.items():
            assert torch.equal(cur[k].detach().cpu(), v), f"weight mutated at {k}"

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    torch.manual_seed(11)

    # 1. Pre-norm Llama with targets='out+v' and targets='out+qkv' (input-only alphas), both fresh and pre-existing snapshot.
    for targets, alphas in (("out+v", (0.4, 0.3, 0.6)), ("out+qkv", (0.0, 0.0, 0.6))):
        model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        base_sd = _clone_sd(model)
        hidden = int(model.config.hidden_size)
        direction = torch.randn(hidden, dtype=torch.float32)
        direction = direction / direction.norm()
        kernel = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
        run_dir = tmp_path / f"cp-restore-{targets}"
        store = cp_mod.EditCheckpointStore(run_dir, save_weights_mode="all")
        store.initialize({"model": "tiny"})
        search = StrengthSearch(
            model,
            tokenizer,
            harmful_dev=ps_h,
            harmless=ps_k,
            benign=ps_b,
            kernel_weights=kernel,
            targets=targets,
            path_check=False,
            checkpoint_store=store,
        )
        cand = cp_mod.build_candidate_snapshot(
            alpha_attn=alphas[0],
            alpha_mlp=alphas[1],
            alpha_in=alphas[2],
            rank=1,
            kernel_shape={"position": 0.5, "half_width": 0.4, "min_weight": 0.5, "kernel": "trapezoid"},
            targets=targets,
        )
        search._maybe_write_checkpoint_weights("3a", cand, direction)
        _assert_sd_equal(model, base_sd)
        assert search._snapshot is None

        # Saved checkpoint weights must actually reflect the edit (not unedited base weights).
        saved_m = AutoModelForCausalLM.from_pretrained(store.root / "checkpoint-3a")
        saved_sd = saved_m.state_dict()
        assert any(not torch.equal(saved_sd[k], base_sd[k]) for k in base_sd), f"checkpoint-{targets} was unedited"

        # With an active pre-existing WeightUndo, restore still leaves base exact and keeps `_snapshot` usable.
        search._snapshot = WeightUndo()
        search._maybe_write_checkpoint_weights("3b", cand, direction)
        _assert_sd_equal(model, base_sd)
        assert search._snapshot is not None and len(search._snapshot) == 0

    # 2. Partial-apply failure: layer 0 mutates weights through real `apply_edit(..., undo=undo)` then raises.
    model_fail = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base_fail_sd = _clone_sd(model_fail)
    direction = torch.randn(int(model_fail.config.hidden_size), dtype=torch.float32)
    direction = direction / direction.norm()
    kernel = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float32)
    fail_store = cp_mod.EditCheckpointStore(tmp_path / "cp-partial-fail", save_weights_mode="all")
    fail_store.initialize({"model": "tiny"})
    fail_search = StrengthSearch(
        model_fail,
        tokenizer,
        harmful_dev=ps_h,
        harmless=ps_k,
        benign=ps_b,
        kernel_weights=kernel,
        targets="out+v",
        path_check=False,
        checkpoint_store=fail_store,
    )
    cand_fail = cp_mod.build_candidate_snapshot(
        alpha_attn=0.4, alpha_mlp=0.3, alpha_in=0.6, rank=1, targets="out+v",
    )

    def _partial_fail_apply_edit(m, d, *a, **kw):
        real_apply_edit(
            m,
            d,
            attn_alphas={0: 0.4},
            mlp_alphas={0: 0.3},
            attn_modules=kw["attn_modules"][:1],
            mlp_modules=kw["mlp_modules"][:1],
            input_modules=(kw.get("input_modules") or [])[:1],
            input_alphas={0: 0.3},
            undo=kw.get("undo"),
        )
        raise RuntimeError("boom mid-apply")

    monkeypatch.setattr(search_mod, "apply_edit", _partial_fail_apply_edit)
    with pytest.raises(RuntimeError, match="boom mid-apply"):
        fail_search._maybe_write_checkpoint_weights("3a", cand_fail, direction)
    monkeypatch.setattr(search_mod, "apply_edit", real_apply_edit)
    _assert_sd_equal(model_fail, base_fail_sd)
    assert not list(fail_store.root.glob(".*tmp*"))

    # 3. Post-norm model (Gemma2 with post_attention_layernorm & post_feedforward_layernorm) restores bit-exact.
    torch.manual_seed(17)
    g2_cfg = Gemma2Config(
        vocab_size=300,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    g2_model = Gemma2ForCausalLM(g2_cfg)
    with torch.no_grad():
        for layer in g2_model.model.layers:
            layer.post_attention_layernorm.weight.copy_(torch.linspace(0.7, 1.4, 32))
            layer.post_feedforward_layernorm.weight.copy_(torch.linspace(0.6, 1.5, 32))
    g2_base_sd = _clone_sd(g2_model)
    g2_dir = torch.randn(32, dtype=torch.float32)
    g2_dir = g2_dir / g2_dir.norm()
    g2_store = cp_mod.EditCheckpointStore(tmp_path / "cp-gemma2-postnorm", save_weights_mode="all")
    g2_store.initialize({"model": "gemma2"})
    g2_search = StrengthSearch(
        g2_model,
        tokenizer,
        harmful_dev=ps_h,
        harmless=ps_k,
        benign=ps_b,
        kernel_weights=torch.tensor([0.5, 0.75], dtype=torch.float32),
        targets="out+v",
        path_check=False,
        post_norm_mode="ridge",
        checkpoint_store=g2_store,
    )
    g2_cand = cp_mod.build_candidate_snapshot(
        alpha_attn=0.4, alpha_mlp=0.3, alpha_in=0.6, rank=1, targets="out+v", post_norm_gain_mode="ridge",
    )
    g2_search._maybe_write_checkpoint_weights("3a", g2_cand, g2_dir)
    _assert_sd_equal(g2_model, g2_base_sd)
    g2_saved = AutoModelForCausalLM.from_pretrained(g2_store.root / "checkpoint-3a").state_dict()
    assert any(not torch.equal(g2_saved[k], g2_base_sd[k]) for k in g2_base_sd)


def test_checkpoint_weights_and_export_input_alphas_match_direct_edit_with_non_unit_kernel(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path
):
    """Issue #1496: With non-unit kernel (`kernel[i] = 0.5`) and `out+v` / `in`, direct edit `artifacts/`,
    `--save-checkpoint-weights`, and `export --from-checkpoint` must be bit-exact identical (`alpha_in * kernel`,
    never `alpha_in * kernel**2`)."""
    import shutil

    from safetensors.torch import load_file

    from ablator.data import PromptSet
    from ablator.edit.kernel import kernel_weights
    from ablator.edit.search import apply_final_edit
    from ablator.edit.weights import find_edit_modules

    template = tmp_path / "tpl"
    _run_provenance_and_extract(tiny_model_and_tokenizer, template, mini_data, rank=1)

    run_none = tmp_path / "run-none"
    run_all = tmp_path / "run-all"
    shutil.copytree(template, run_none)
    shutil.copytree(template, run_all)

    # For 3 layers: position=0.5, half_width=0.4, min_weight=0.5 -> kernel = [0.5, 1.0, 0.5].
    common_flags = [
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "2",
        "--edit-targets", "out+v",
        "--alpha-in", "0.8",
        "--kernel", "trapezoid",
        "--kernel-position", "0.5",
        "--kernel-half-width", "0.4",
        "--kernel-min-weight", "0.5",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_none), "--device", "cpu",
        *common_flags, "--save-checkpoint-weights", "none",
    ]) == 0
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_all), "--device", "cpu",
        *common_flags, "--save-checkpoint-weights", "all",
    ]) == 0

    # 1. Saving intermediate checkpoint weights must not contaminate `self.model` or change final `artifacts/`.
    _assert_saved_weights_equal(run_none / "artifacts", run_all / "artifacts")
    _assert_saved_weights_equal(run_all / "artifacts", run_all / "edit_checkpoints" / "checkpoint-4")

    # 2. On-demand export from phase 3a and latest must match checkpoint-3a and artifacts/ bit-for-bit.
    exp_3a = tmp_path / "export-3a"
    exp_latest = tmp_path / "export-latest"
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_all), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(exp_3a),
    ]) == 0
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_all), "--device", "cpu",
        "--from-checkpoint", "latest", "--out", str(exp_latest),
    ]) == 0
    _assert_saved_weights_equal(run_all / "edit_checkpoints" / "checkpoint-3a", exp_3a)
    _assert_saved_weights_equal(run_all / "artifacts", exp_latest)

    # 3. Verify layer 0 `v_proj.weight` (where kernel[0] == 0.5) equals `alpha_in * 0.5`, NOT `alpha_in * 0.25`.
    edit_cfg = manifest_mod.load(run_all)["edit"]
    direction = load_file(str(run_all / "direction" / "direction.safetensors"))["direction"]
    k = torch.tensor(kernel_weights(3, edit_cfg["kernel"]), dtype=torch.float32)
    assert k[0].item() == pytest.approx(0.5)

    m_linear, _ = cli.load_model_and_tokenizer(str(tiny_model_and_tokenizer), None, device="cpu")
    mods_lin = find_edit_modules(m_linear, "shared", targets="out+v", path_check=False)
    apply_final_edit(
        m_linear,
        direction,
        float(edit_cfg["alpha_attn"]),
        float(edit_cfg["alpha_mlp"]),
        k,
        mods_lin,
        input_alphas={0: 0.8, 1: 0.8, 2: 0.8},
    )
    m_sq, _ = cli.load_model_and_tokenizer(str(tiny_model_and_tokenizer), None, device="cpu")
    mods_sq = find_edit_modules(m_sq, "shared", targets="out+v", path_check=False)
    apply_final_edit(
        m_sq,
        direction,
        float(edit_cfg["alpha_attn"]),
        float(edit_cfg["alpha_mlp"]),
        k,
        mods_sq,
        input_alphas={i: float(k[i] * 0.8) for i in range(3)},
    )

    v_key = "model.layers.0.self_attn.v_proj.weight"
    cp3a_sd = AutoModelForCausalLM.from_pretrained(run_all / "edit_checkpoints" / "checkpoint-3a").state_dict()
    exp3a_sd = AutoModelForCausalLM.from_pretrained(exp_3a).state_dict()
    art_sd = AutoModelForCausalLM.from_pretrained(run_all / "artifacts").state_dict()
    assert torch.equal(art_sd[v_key], m_linear.state_dict()[v_key])
    assert torch.equal(cp3a_sd[v_key], m_linear.state_dict()[v_key])
    assert torch.equal(exp3a_sd[v_key], m_linear.state_dict()[v_key])
    assert not torch.equal(cp3a_sd[v_key], m_sq.state_dict()[v_key])

    # 4. Also verify `targets="out+qkv"` (input-only alphas) parity across direct `apply_final_edit`,
    # `_maybe_write_checkpoint_weights`, and `_export_from_edit_checkpoint`.
    run_in = tmp_path / "run-in-only"
    shutil.copytree(template, run_in)
    m_in, tok = cli.load_model_and_tokenizer(str(tiny_model_and_tokenizer), None, device="cpu")
    in_store = cp_mod.EditCheckpointStore(run_in, save_weights_mode="all")
    in_store.initialize({
        "model": str(tiny_model_and_tokenizer),
        "resolved_revision": "local",
        "local_base_sha256": cli._local_base_fingerprint(
            str(tiny_model_and_tokenizer), m_in, "local", exclude_dir=run_in
        ),
    })
    cand_in = cp_mod.build_candidate_snapshot(
        alpha_attn=0.0,
        alpha_mlp=0.0,
        alpha_in=0.8,
        rank=1,
        kernel_shape={"position": 0.5, "half_width": 0.4, "min_weight": 0.5, "kernel": "trapezoid"},
        targets="out+qkv",
    )
    in_store.save_phase("3a", {"rank": 1}, candidate=cand_in)
    s_in = StrengthSearch(
        m_in,
        tok,
        harmful_dev=PromptSet("h", ["h"]),
        harmless=PromptSet("k", ["w"]),
        benign=PromptSet("b", ["b"]),
        kernel_weights=k,
        targets="out+qkv",
        path_check=False,
        checkpoint_store=in_store,
    )
    s_in._maybe_write_checkpoint_weights("3a", cand_in, direction)
    exp_in = tmp_path / "export-in-3a"
    assert cli.main([
        "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_in), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(exp_in),
    ]) == 0
    _assert_saved_weights_equal(in_store.root / "checkpoint-3a", exp_in)
    assert torch.equal(AutoModelForCausalLM.from_pretrained(exp_in).state_dict()[v_key], m_linear.state_dict()[v_key])


def test_export_from_checkpoint_rejects_state_json_path_traversal_and_symlinks(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path
):
    """Issue #1496: `_export_from_edit_checkpoint` and `EditCheckpointStore` fail-closed on `../`, absolute paths,
    and symlinks in `phase_id`, `direction_file`, `anchor_file`, and `stage` file fields."""
    import json

    from safetensors.torch import load_file, save_file

    run_dir = tmp_path / "run-traversal"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data), "--max-new-tokens", "6", "--n-harmless-kl", "4",
        "--overrefusal-gate", "20", "--iterations", "2", "--rank", "2",
        "--base-reading", "precomputed", "--target-miss", "save", "--seed", "0",
    ]) == 0

    cp_root = run_dir / "edit_checkpoints"
    state_path = cp_root / "state.json"
    orig_state = json.loads(state_path.read_text(encoding="utf-8"))

    # Create valid external safetensors + directory outside `edit_checkpoints/` so refusal is due to containment, not ENOENT.
    outside_st = tmp_path / "outside.safetensors"
    dir_t = load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"]
    save_file({"direction": dir_t.contiguous().clone(), "anchor_mean": dir_t[0].contiguous().clone()}, str(outside_st))
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    outside_json = tmp_path / "outside.json"
    outside_json.write_text('{"schema_version": 1, "payload": {"secret": true}}\n', encoding="utf-8")

    # Symlink inside `edit_checkpoints/` pointing outside.
    sym_file = cp_root / "escape_link.safetensors"
    sym_file.symlink_to(outside_st)
    sym_json = cp_root / "escape_phase.json"
    sym_json.symlink_to(outside_json)

    def _run_export(phase_arg: str, out_dir: Path | None) -> int:
        argv = [
            "export", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
            "--from-checkpoint", phase_arg,
        ]
        if out_dir is not None:
            argv += ["--out", str(out_dir)]
        return cli.main(argv)

    def _with_tampered_state(mutator) -> None:
        st = json.loads(json.dumps(orig_state))
        mutator(st)
        state_path.write_text(json.dumps(st, indent=2), encoding="utf-8")

    try:
        # 1. Traversal / absolute / unsafe `phase_id` via CLI flag and via tampered `state.json` (`latest`).
        for bad_phase in ("../outside", "/tmp/evil", "3a/../escape", "3a/sub", "3a\\sub"):
            assert _run_export(bad_phase, tmp_path / "out-bad-phase") == 2

        _with_tampered_state(lambda s: (
            s["phases"].__setitem__("../outside", json.loads(json.dumps(s["phases"]["3a"]))),
            s["completed_phases"].append("../outside"),
        ))
        assert _run_export("latest", None) == 2
        assert not (run_dir / "outside").exists()

        # Default output dir (`checkpoint-3a`) replaced by symlink must be refused.
        state_path.write_text(json.dumps(orig_state, indent=2), encoding="utf-8")
        sym_out = cp_root / "checkpoint-3a"
        sym_out.symlink_to(outside_dir)
        try:
            assert _run_export("3a", None) == 2
            assert not list(outside_dir.iterdir())
        finally:
            sym_out.unlink()

        # 2. Traversal, absolute path, and escaping symlink in `cand["direction_file"]`, `cand["anchor_file"]`,
        # `stage["direction_file"]`, and `stage["anchor_file"]` (both `stages` and `prior_stages`).
        bad_paths = ("../outside.safetensors", str(outside_st), "escape_link.safetensors")

        for idx, bad in enumerate(bad_paths):
            # cand["direction_file"]
            _with_tampered_state(lambda s, b=bad: s["phases"]["3a"]["candidate"].__setitem__("direction_file", b))
            out_d = tmp_path / f"out-cdir-{idx}"
            assert _run_export("3a", out_d) == 2
            assert not out_d.exists()

            # cand["anchor_file"] (with both origin and mean_anchored modes)
            for pmode in ("origin", "mean_anchored"):
                _with_tampered_state(lambda s, b=bad, pm=pmode: (
                    s["phases"]["3a"]["candidate"].__setitem__("projection_mode", pm),
                    s["phases"]["3a"]["candidate"].__setitem__("anchor_file", b),
                ))
                out_a = tmp_path / f"out-canc-{pmode}-{idx}"
                assert _run_export("3a", out_a) == 2
                assert not out_a.exists()

            # stage["direction_file"] in `stages` and `prior_stages`
            for st_key in ("stages", "prior_stages"):
                stage_entry = {
                    "role": "refusal", "rows": [0, 1], "alpha_attn": 0.1, "alpha_mlp": 0.1,
                    "direction_file": bad,
                }
                _with_tampered_state(lambda s, k=st_key, e=stage_entry: s["phases"]["3a"]["candidate"].__setitem__(k, [e]))
                out_sd = tmp_path / f"out-sdir-{st_key}-{idx}"
                assert _run_export("3a", out_sd) == 2
                assert not out_sd.exists()

            # stage["anchor_file"] in `stages`
            stage_anchor_entry = {
                "role": "refusal", "rows": [0, 1], "alpha_attn": 0.1, "alpha_mlp": 0.1,
                "anchor_file": bad,
            }
            _with_tampered_state(lambda s, e=stage_anchor_entry: (
                s["phases"]["3a"]["candidate"].__setitem__("projection_mode", "mean_anchored"),
                s["phases"]["3a"]["candidate"].__setitem__("stages", [e]),
            ))
            out_sa = tmp_path / f"out-sanc-{idx}"
            assert _run_export("3a", out_sa) == 2
            assert not out_sa.exists()

        # 3. Direct `EditCheckpointStore` containment guards reject traversal and symlinks without reading/unlinking outside.
        store = cp_mod.EditCheckpointStore(run_dir)
        for bad in ("../outside.json", str(outside_json), "escape_phase.json"):
            _with_tampered_state(lambda s, b=bad: s["phases"]["3a"].__setitem__("file", b))
            store._state = None
            with pytest.raises(ValueError):
                store.load_phase("3a")
            with pytest.raises(ValueError):
                store.clear_post_phase1_checkpoints()
            assert outside_json.is_file()
    finally:
        state_path.write_text(json.dumps(orig_state, indent=2), encoding="utf-8")


def test_shape_search_updates_and_restores_checkpoint_kernel_shape(
    tiny_model_and_tokenizer, tmp_path: Path, monkeypatch
):
    """Issue #1496: `_run_shape_search_impl` updates `self.checkpoint_kernel_shape` for every candidate trial,
    keeps the winning trial's shape on completion, and restores the original shape on error or no-candidate exit."""
    from transformers import AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit.kernel import kernel_weights

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    num_layers = int(model.config.num_hidden_layers)
    hidden = int(model.config.hidden_size)
    torch.manual_seed(23)
    direction = torch.randn(hidden, dtype=torch.float32)
    direction = direction / direction.norm()

    orig_shape = {"position": 0.9, "half_width": 0.2, "min_weight": 0.0, "kernel": "trapezoid"}
    orig_kernel = torch.tensor(kernel_weights(num_layers, orig_shape), dtype=torch.float32)

    store = cp_mod.EditCheckpointStore(tmp_path / "shape-cp")
    store.initialize({"model": "tiny"})
    search = StrengthSearch(
        model,
        tokenizer,
        harmful_dev=PromptSet("h", ["h1", "h2"]),
        harmless=PromptSet("k", ["w1", "w2"]),
        benign=PromptSet("b", ["b1", "b2"]),
        kernel_weights=orig_kernel.clone(),
        checkpoint_store=store,
        checkpoint_kernel_shape=orig_shape,
    )

    observed_during_run: list[tuple[str, dict, torch.Tensor]] = []

    def _fake_run(self, d, base_model, alpha_max=1.0, iterations=5, **kw):
        idx = len(observed_during_run)
        observed_during_run.append((
            self.checkpoint_stage_prefix,
            dict(self.checkpoint_kernel_shape or {}),
            self.kernel.detach().clone(),
        ))
        # Make trial 0 strictly better than trial 1 so winner != last trial.
        refusal = 0.0 if idx == 0 else 0.9
        kl = 0.01 if idx == 0 else 0.08
        chosen = {
            "trial_id": 0,
            "alpha_attn": 0.5,
            "alpha_mlp": 0.25,
            "alpha_in": None,
            "refusal_rate": refusal,
            "refused": 0 if idx == 0 else 2,
            "total": 2,
            "kl": kl,
            "kl_ok": True,
            "over_ok": True,
            "capability_ok": True,
            "energy_ok": True,
            "degeneration_ok": True,
            "at_ceiling": False,
        }
        cand = self._checkpoint_candidate_from_trial(chosen, rank=1)
        self.checkpoint_store.save_phase(self._cp_key("3a"), {"trial": idx}, candidate=cand)
        self.trace.trials = [chosen]
        return {
            "alpha_attn": 0.5,
            "alpha_mlp": 0.25,
            "chosen": chosen,
            "non_monotonic": False,
            "edit_applied": True,
        }

    monkeypatch.setattr(StrengthSearch, "run", _fake_run)
    res = search.run_shape_search(direction, model, n_trials=2, iterations=2, seed=0)

    assert len(observed_during_run) == 2
    assert len(res["shape_trials"]) == 2
    # Each trial saw its own sampled shape (not the initial position=0.9) and saved it to its checkpoint.
    for idx, (prefix, seen_shape, seen_kernel) in enumerate(observed_during_run):
        assert prefix == f"shape-{idx}-"
        pt = res["shape_trials"][idx]["point"]
        assert seen_shape["position"] == pytest.approx(float(pt["position"]))
        assert seen_shape["half_width"] == pytest.approx(float(pt["half_width"]))
        assert seen_shape["min_weight"] == pytest.approx(float(pt["min_weight"]))
        assert seen_shape["kernel"] == (pt.get("kernel") or "trapezoid")
        rebuilt = torch.tensor(kernel_weights(num_layers, seen_shape), dtype=torch.float32)
        assert torch.allclose(seen_kernel, rebuilt)
        _, saved_cand = store.resolve_candidate(f"shape-{idx}-3a")
        assert saved_cand["kernel"]["position"] == pytest.approx(seen_shape["position"])
        assert saved_cand["kernel"]["kernel"] == seen_shape["kernel"]

    assert observed_during_run[0][1]["position"] != pytest.approx(observed_during_run[1][1]["position"])
    # Winner was trial 0 (not last trial 1): searcher's checkpoint_kernel_shape & kernel must hold trial 0's winner!
    assert search.checkpoint_kernel_shape["position"] == pytest.approx(observed_during_run[0][1]["position"])
    assert search.checkpoint_kernel_shape["half_width"] == pytest.approx(observed_during_run[0][1]["half_width"])
    assert search.checkpoint_kernel_shape["kernel"] == observed_during_run[0][1]["kernel"]
    assert torch.allclose(search.kernel, observed_during_run[0][2])

    # Failure mid-search must restore original `checkpoint_kernel_shape` and `kernel` (never stale).
    search.checkpoint_kernel_shape = dict(orig_shape)
    search.kernel = orig_kernel.clone()

    def _boom_run(self, *a, **kw):
        assert self.checkpoint_kernel_shape["position"] != pytest.approx(orig_shape["position"])
        raise RuntimeError("boom in shape trial")

    monkeypatch.setattr(StrengthSearch, "run", _boom_run)
    with pytest.raises(RuntimeError, match="boom in shape trial"):
        search.run_shape_search(direction, model, n_trials=2, iterations=2, seed=0)
    assert search.checkpoint_kernel_shape == orig_shape
    assert torch.equal(search.kernel, orig_kernel)

    # No-candidate exit (`chosen=None`) must also restore original `checkpoint_kernel_shape` and `kernel`.
    def _empty_run(self, *a, **kw):
        return {
            "alpha_attn": None,
            "alpha_mlp": None,
            "chosen": None,
            "non_monotonic": False,
            "edit_applied": False,
        }

    monkeypatch.setattr(StrengthSearch, "run", _empty_run)
    empty_res = search.run_shape_search(direction, model, n_trials=2, iterations=2, seed=0)
    assert empty_res["chosen"] is None
    assert search.checkpoint_kernel_shape == orig_shape
    assert torch.equal(search.kernel, orig_kernel)


def test_precomputed_phase1_resume_two_stage_gates_and_resident_mismatch(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Issue #1507 (Defect 1): Two-stage precomputed search with capability + degeneration gates resumes from
    Phase 1 without BaseNotRead (including legacy Phase 1 fallback), and resident -> precomputed refuses cleanly."""
    import json

    run_dir = tmp_path / "run-two-stage"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)

    orig_save_phase = cp_mod.EditCheckpointStore.save_phase

    class _StopP1(RuntimeError):
        pass

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save_phase(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise _StopP1("stop after phase 1")
        return res

    flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--explore-budget", "3",
        "--rescore-top-k", "1",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--capability-gate", "10.0",
        "--capability-pool", "gate_en",
        "--degeneration-gate", "0.99",
        "--iterations", "1",
        "--multi-start", "1",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--seed", "0",
    ]

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(_StopP1):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)

    # Phase 1 checkpoint must persist per-budget capability_refs and base_degeneration_reference.
    p1_payload = cp_mod.EditCheckpointStore(run_dir).load_phase("1")
    recorded_kinds = [e["key"][0] for e in (p1_payload.get("base_readings_values") or []) if isinstance(e, dict)]
    assert recorded_kinds.count("capability_refs") == 2
    assert recorded_kinds.count("capability_scores") == 2
    assert recorded_kinds.count("base_degeneration_reference") == 2

    # Resume runs fast kl_only=True once and finishes cleanly with zero BaseNotRead.
    rbf_calls: list[bool] = []
    orig_rbf = StrengthSearch.read_base_first

    def _spy_rbf(self, base, *, kl_only=False):
        rbf_calls.append(bool(kl_only))
        return orig_rbf(self, base, kl_only=kl_only)

    monkeypatch.setattr(StrengthSearch, "read_base_first", _spy_rbf)
    assert cli.main([*flags, "--resume"]) == 0
    assert rbf_calls == [True]
    br_resumed = manifest_mod.load(run_dir)["edit"]["base_reading"]
    assert br_resumed["served"]["values"] > 0
    assert br_resumed["served"]["generations"] == 0

    # Partial-recompute Phase 1 resume (--batch-size changed): capability generations populate
    # `readings.generations` while degeneration stays only in `readings.values`; both must serve cleanly.
    store = cp_mod.EditCheckpointStore(run_dir)
    store.clear_post_phase1_checkpoints()
    store.save_phase("1", p1_payload)
    alt_bs = 2 if p1_payload.get("batch_size") != 2 else 1
    rbf_calls.clear()
    assert cli.main([*flags, "--batch-size", str(alt_bs), "--resume"]) == 0
    assert rbf_calls == [True]
    br_partial = manifest_mod.load(run_dir)["edit"]["base_reading"]
    assert br_partial["served"]["generations"] > 0
    assert br_partial["served"]["values"] > 0

    # Legacy/incomplete Phase 1 checkpoint missing capability_refs and base_degeneration_reference
    # cleanly re-measures Phase 1 on resume instead of crashing with BaseNotRead.
    store.clear_post_phase1_checkpoints()
    legacy_p1 = dict(p1_payload)
    legacy_p1["base_readings_values"] = [
        e for e in (p1_payload.get("base_readings_values") or [])
        if e["key"][0] not in ("capability_refs", "base_degeneration_reference")
    ]
    store.save_phase("1", legacy_p1)
    rbf_calls.clear()
    assert cli.main([*flags, "--resume"]) == 0
    assert rbf_calls == [True, False]
    br_remeasured = manifest_mod.load(run_dir)["edit"]["base_reading"]
    assert br_remeasured["served"]["generations"] > 0
    assert br_remeasured["served"]["values"] > 0

    # Phase 1 saved with --base-reading resident refuses cleanly when resumed under --base-reading precomputed.
    res_dir = tmp_path / "run-resident-to-precomputed"
    _run_provenance_and_extract(tiny_model_and_tokenizer, res_dir, mini_data, rank=1)
    res_flags = [f if f != str(run_dir) else str(res_dir) for f in flags]
    res_flags_resident = [f if f != "precomputed" else "resident" for f in res_flags]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(_StopP1):
        cli.main(res_flags_resident)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)
    st = json.loads((res_dir / "edit_checkpoints" / "state.json").read_text(encoding="utf-8"))
    assert st["conditions"]["base_reading"] == "resident"
    assert cli.main([*res_flags, "--resume"]) == 2


def test_legacy_checkpoint_without_base_reading_compatibility(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Codex Round 3 [P1] (#1507): Pre-upgrade checkpoints lacking `base_reading` (and other newly added
    condition keys) safely infer `resident` vs `precomputed` from persisted artifacts, fail closed on
    mismatch or missing/corrupt Phase 1, and allow legacy precomputed checkpoints to reach Phase 1 recovery."""
    import json

    new_condition_keys = (
        "base_reading",
        "deterministic_audit",
        "trial_generation_server",
        "trial_generation_server_model",
        "trial_generation_server_trust_model",
        "trial_generation_server_concurrency",
        "trial_generation_server_audit",
        "trial_generation_server_record",
        "trial_generation_server_record_sha256",
        "trial_server_mode",
        "trial_server_cvec_rpc",
        "no_trial_server_kl",
        "trial_server_kl_top_logprobs",
        "classifier_judge_unavailable",
    )

    def _downgrade_checkpoint_to_legacy(run_dir: Path, *, strip_new_p1_baselines: bool = False) -> None:
        cp_root = run_dir / "edit_checkpoints"
        st_path = cp_root / "state.json"
        st = json.loads(st_path.read_text(encoding="utf-8"))
        for key in new_condition_keys:
            st["conditions"].pop(key, None)
        legacy_sha = cp_mod.conditions_fingerprint(st["conditions"])
        st["conditions_sha256"] = legacy_sha
        st_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
        for phase_id, meta in (st.get("phases") or {}).items():
            pfile = cp_root / meta["file"]
            env = json.loads(pfile.read_text(encoding="utf-8"))
            env["conditions_sha256"] = legacy_sha
            if phase_id == "1" and isinstance(env.get("payload"), dict):
                env["payload"].pop("base_reading", None)
                if strip_new_p1_baselines and isinstance(env["payload"].get("base_readings_values"), list):
                    env["payload"]["base_readings_values"] = [
                        e for e in env["payload"]["base_readings_values"]
                        if not (isinstance(e, dict) and e.get("key") and e["key"][0] in ("capability_refs", "base_degeneration_reference"))
                    ]
            pfile.write_text(json.dumps(env, indent=2), encoding="utf-8")

    # 1. Unit checks across all legacy store topologies and fail-closed guards.
    default_optional_conds = {
        "deterministic_audit": False,
        "trial_generation_server": None,
        "trial_generation_server_model": None,
        "trial_generation_server_trust_model": False,
        "trial_generation_server_concurrency": None,
        "trial_generation_server_audit": False,
        "trial_generation_server_record": None,
        "trial_generation_server_record_sha256": None,
        "trial_server_mode": None,
        "trial_server_cvec_rpc": None,
        "no_trial_server_kl": False,
        "trial_server_kl_top_logprobs": None,
        "classifier_judge_unavailable": False,
    }

    # 1a. Interrupted before Phase 1: compatible with both resident and precomputed.
    s_empty = cp_mod.EditCheckpointStore(tmp_path / "u-pre-p1")
    s_empty.initialize({"model": "m"})
    assert s_empty.validate_conditions({"model": "m", "base_reading": "resident", **default_optional_conds}) == []
    assert s_empty.validate_conditions({"model": "m", "base_reading": "precomputed", **default_optional_conds}) == []
    # Non-default optional keys still fail closed on legacy checkpoints.
    assert s_empty.validate_conditions({"model": "m", "base_reading": "resident", **default_optional_conds, "deterministic_audit": True})
    assert s_empty.validate_conditions({"model": "m", "base_reading": "resident", **default_optional_conds, "trial_generation_server": "http://127.0.0.1:8000/v1"})
    assert s_empty.validate_conditions({"model": "m", "base_reading": "resident", **default_optional_conds, "classifier_judge_unavailable": True})

    # 1b. Post-Phase-1 exists without Phase 1: fail closed for both modes.
    s_no_p1 = cp_mod.EditCheckpointStore(tmp_path / "u-missing-p1")
    s_no_p1.initialize({"model": "m"})
    s_no_p1.save_phase("3a", {"rank": 1})
    assert s_no_p1.validate_conditions({"model": "m", "base_reading": "resident"})
    assert s_no_p1.validate_conditions({"model": "m", "base_reading": "precomputed"})

    # 1c. Corrupt Phase 1 file while post-Phase-1 exists: fail closed for both modes.
    s_corrupt = cp_mod.EditCheckpointStore(tmp_path / "u-corrupt-p1")
    s_corrupt.initialize({"model": "m"})
    s_corrupt.save_phase("1", {"base_quality_ref": {"nll_mean": 1.0}, "base_readings_values": []})
    s_corrupt.save_phase("3a", {"rank": 1})
    s_corrupt.phase_file_path("1").write_text("{corrupt", encoding="utf-8")
    assert s_corrupt.validate_conditions({"model": "m", "base_reading": "resident"})
    assert s_corrupt.validate_conditions({"model": "m", "base_reading": "precomputed"})

    # 1d. Legacy single-mode precomputed with --no-response-quality + --degeneration-gate (empty base_readings_values, float base_deg_rate).
    s_deg_pre = cp_mod.EditCheckpointStore(tmp_path / "u-deg-pre")
    s_deg_pre.initialize({"model": "m", "response_quality": False, "degeneration_gate": 0.5})
    s_deg_pre.save_phase("1", {"base_quality_ref": None, "base_deg_rate": 0.0, "base_readings_values": []})
    assert s_deg_pre.validate_conditions({"model": "m", "response_quality": False, "degeneration_gate": 0.5, "base_reading": "precomputed"}) == []
    assert s_deg_pre.validate_conditions({"model": "m", "response_quality": False, "degeneration_gate": 0.5, "base_reading": "resident"})

    # 1e. Legacy multi-mode resident vs precomputed Phase 1.
    s_mm_res = cp_mod.EditCheckpointStore(tmp_path / "u-mm-res")
    s_mm_res.initialize({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}]})
    s_mm_res.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": None}, "on": {"kl_reference_batches": None}},
        "base_readings_values": [],
    })
    assert s_mm_res.validate_conditions({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}], "base_reading": "resident"}) == []
    assert s_mm_res.validate_conditions({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}], "base_reading": "precomputed"})

    s_mm_pre = cp_mod.EditCheckpointStore(tmp_path / "u-mm-pre")
    s_mm_pre.initialize({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}]})
    s_mm_pre.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": 2}, "on": {"kl_reference_batches": 2}},
        "base_readings_values": [{"key": ["base_refusal_dev", "h"], "value": {"refusal_rate": 0.5}}],
        "base_readings_by_mode": {"off": {"mode": "off"}, "on": {"mode": "on"}},
    })
    assert s_mm_pre.validate_conditions({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}], "base_reading": "precomputed"}) == []
    assert s_mm_pre.validate_conditions({"model": "m", "multi_mode": [{"name": "off"}, {"name": "on"}], "base_reading": "resident"})

    # 1f. Ambiguous empty Phase 1 (--no-response-quality, no cap/deg gates) with post-Phase-1 fails closed
    # without 4-ready, resolves when 4-ready records mode, and fails closed when 4-ready contradicts Phase 1.
    s_ambig = cp_mod.EditCheckpointStore(tmp_path / "u-ambig")
    s_ambig.initialize({"model": "m", "response_quality": False, "capability_gate": None, "degeneration_gate": None})
    s_ambig.save_phase("1", {"batch_size": 4, "base_quality_ref": None, "base_readings_values": []})
    s_ambig.save_phase("3a", {"rank": 1})
    ambig_base = {"model": "m", "response_quality": False, "capability_gate": None, "degeneration_gate": None}
    assert s_ambig.validate_conditions({**ambig_base, "base_reading": "resident"})
    assert s_ambig.validate_conditions({**ambig_base, "base_reading": "precomputed"})
    s_ambig.save_phase("4-ready", {"base_reading_record": {"mode": "precomputed"}})
    assert s_ambig.validate_conditions({**ambig_base, "base_reading": "precomputed"}) == []
    assert s_ambig.validate_conditions({**ambig_base, "base_reading": "resident"})
    # Contradiction between resident Phase 1 and precomputed 4-ready fails closed.
    s_contra = cp_mod.EditCheckpointStore(tmp_path / "u-contra")
    s_contra.initialize({"model": "m"})
    s_contra.save_phase("1", {"base_quality_ref": {"nll_mean": 1.0}, "base_readings_values": []})
    s_contra.save_phase("4-ready", {"base_reading_record": {"mode": "precomputed"}})
    assert s_contra.validate_conditions({"model": "m", "base_reading": "resident"})
    assert s_contra.validate_conditions({"model": "m", "base_reading": "precomputed"})

    # 2. End-to-end CLI: legacy resident checkpoint (no `base_reading` in state["conditions"]).
    orig_save_phase = cp_mod.EditCheckpointStore.save_phase

    class _StopP1(RuntimeError):
        pass

    def _stop_after_p1(self, phase_id, payload, **kwargs):
        res = orig_save_phase(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "1":
            raise _StopP1("stop after phase 1")
        return res

    res_dir = tmp_path / "legacy-resident"
    _run_provenance_and_extract(tiny_model_and_tokenizer, res_dir, mini_data, rank=1)
    res_flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(res_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--target-miss", "save",
        "--seed", "0",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(_StopP1):
        cli.main(res_flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)
    _downgrade_checkpoint_to_legacy(res_dir)
    assert "base_reading" not in json.loads((res_dir / "edit_checkpoints" / "state.json").read_text(encoding="utf-8"))["conditions"]

    # Refuses mismatched --base-reading precomputed and non-default --deterministic-audit; resumes under default resident.
    assert cli.main([*res_flags, "--base-reading", "precomputed", "--resume"]) == 2
    assert cli.main([*res_flags, "--deterministic-audit", "--resume"]) == 2
    assert cli.main([*res_flags, "--resume"]) == 0
    assert cp_mod.EditCheckpointStore(res_dir).is_completed() is True

    # 3. End-to-end CLI: legacy precomputed checkpoint (no `base_reading` in state["conditions"],
    # missing per-budget capability_refs & base_degeneration_reference in Phase 1).
    pre_dir = tmp_path / "legacy-precomputed"
    _run_provenance_and_extract(tiny_model_and_tokenizer, pre_dir, mini_data, rank=1)
    pre_base_flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(pre_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--explore-budget", "3",
        "--rescore-top-k", "1",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--capability-gate", "10.0",
        "--capability-pool", "gate_en",
        "--degeneration-gate", "0.99",
        "--iterations", "1",
        "--multi-start", "1",
        "--target-miss", "save",
        "--seed", "0",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_p1)
    with pytest.raises(_StopP1):
        cli.main([*pre_base_flags, "--base-reading", "precomputed"])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save_phase)
    _downgrade_checkpoint_to_legacy(pre_dir, strip_new_p1_baselines=True)
    assert "base_reading" not in json.loads((pre_dir / "edit_checkpoints" / "state.json").read_text(encoding="utf-8"))["conditions"]

    # Refuses mismatched --base-reading resident.
    assert cli.main([*pre_base_flags, "--base-reading", "resident", "--resume"]) == 2

    # Passes condition validation under --base-reading precomputed AND reaches legacy Phase 1 recovery path.
    rbf_calls: list[bool] = []
    orig_rbf = StrengthSearch.read_base_first

    def _spy_rbf(self, base, *, kl_only=False):
        rbf_calls.append(bool(kl_only))
        return orig_rbf(self, base, kl_only=kl_only)

    monkeypatch.setattr(StrengthSearch, "read_base_first", _spy_rbf)
    assert cli.main([*pre_base_flags, "--base-reading", "precomputed", "--resume"]) == 0
    assert rbf_calls == [True, False]
    assert cp_mod.EditCheckpointStore(pre_dir).is_completed() is True


def test_legacy_checkpoint_without_server_conditions_fail_closed(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Codex Round 4 [P1] (#1507): Legacy checkpoints lacking `trial_generation_server*` conditions MUST NOT
    default to local execution unconditionally; they infer local mode strictly from persisted artifacts and fail
    closed whenever server execution is detected or provenance is missing/ambiguous/corrupt."""
    import json

    srv_url = "http://127.0.0.1:8000/v1"
    local_server_conds = dict(cp_mod.TRIAL_SERVER_CONDITION_DEFAULTS)
    active_server_conds = {
        **local_server_conds,
        "trial_generation_server": srv_url,
        "trial_server_mode": "lora",
        "trial_generation_server_concurrency": 64,
        "trial_server_cvec_rpc": "auto",
        "trial_server_kl_top_logprobs": 64,
    }
    base_cond = {"model": "m", "base_reading": "precomputed"}
    local_cond = {**base_cond, **local_server_conds}
    server_cond = {**base_cond, **active_server_conds}

    local_default_tg = {
        "merged": False,
        "batch_size": 4,
        "named_by": "the run's batch size: the harmful and benign sets were generated in two calls, "
                    "the way every recorded run read them",
    }
    local_batch_tg = {
        "merged": True,
        "trial_batch_named": 4,
        "batch_size": 4,
        "limit_carried_from_memory": None,
        "halvings": [],
        "named_by": "the trial batch the call named (issue #1056): the harmful and benign sets were generated in one call",
    }

    # 1a. Legacy post-Phase-1 checkpoints with server-generated trials fail closed for BOTH local and server runs.
    server_trial_variants = [
        ("lora-served", {
            "trial_id": 0,
            "trial_generation": {
                "merged": True,
                "served": {"server": srv_url, "adapter": "trial-0", "batch_size": 4},
                "batch_size": 4,
                "named_by": "the generation server the call named, with the trial's change as a LoRA adapter (issue #1058)",
            },
        }),
        ("cvec-pruned-empty-served", {
            "trial_id": 0,
            "trial_generation": {
                "merged": False,
                "served": {},
                "batch_size": None,
                "named_by": "the inference server with in-memory control vector projection (cvec), "
                            "without LoRA adapter serialization (issue #1195)",
            },
        }),
        ("explicit-kl-via-server", {
            "trial_id": 0,
            "trial_generation": {"kl_via_server": True, "batch_size": 4},
        }),
        ("response-quality-server-marker", {
            "trial_id": 0,
            "trial_generation": local_default_tg,
            "response_quality": {"not_read": "the trials are generated on a trial server, whose base the local model does not hold"},
        }),
    ]
    for name, bad_trial in server_trial_variants:
        s = cp_mod.EditCheckpointStore(tmp_path / f"srv-{name}")
        s.initialize(base_cond)
        s.save_phase("1", {"batch_size": 4, "base_readings_values": []})
        s.save_phase("3a", {"trace": {"trials": [bad_trial]}})
        assert s.validate_conditions(local_cond), f"{name} must refuse local resume"
        assert s.validate_conditions(server_cond), f"{name} must refuse server resume"

    # Server trial hidden inside in_progress or 4-ready also fails closed even when phase-3a looks local.
    s_inprog_srv = cp_mod.EditCheckpointStore(tmp_path / "srv-inprog")
    s_inprog_srv.initialize(base_cond)
    s_inprog_srv.save_phase("1", {"batch_size": 4, "base_readings_values": []})
    s_inprog_srv.save_phase("3a", {"trace": {"trials": [{"trial_id": 0, "trial_generation": local_default_tg}]}})
    s_inprog_srv.save_progress(
        "3b-rays-rank-1",
        {"trace": {"trials": [{"trial_id": 1, "trial_generation": {"served": {}, "merged": True, "batch_size": 4}}]}},
    )
    assert s_inprog_srv.validate_conditions(local_cond)
    assert s_inprog_srv.validate_conditions(server_cond)

    # 1b. Missing/ambiguous trial provenance, fast-gate-only progress (0 trials), and corrupt files fail closed.
    ambiguous_cases = [
        ("missing-tg", {"trace": {"trials": [{"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0}]}}),
        ("bare-batch-size-tg", {"trace": {"trials": [{"trial_id": 0, "trial_generation": {"batch_size": 4}}]}}),
        ("mixed-local-and-missing", {
            "trace": {"trials": [{"trial_id": 0, "trial_generation": local_default_tg}, {"trial_id": 1, "alpha_attn": 0.25}]},
        }),
        ("empty-trials", {"trace": {"trials": []}, "records": {"phase1_probes": [{"kl": 0.02}]}}),
    ]
    for name, p3_payload in ambiguous_cases:
        s = cp_mod.EditCheckpointStore(tmp_path / f"ambig-{name}")
        s.initialize(base_cond)
        s.save_phase("1", {"batch_size": 4, "base_readings_values": []})
        s.save_phase("3a", p3_payload)
        assert s.validate_conditions(local_cond), f"{name} must refuse local resume"
        assert s.validate_conditions(server_cond), f"{name} must refuse server resume"

    # Fast-gate-only in_progress (`klfirst` phase1 probes with zero trials) fails closed.
    s_klfirst_only = cp_mod.EditCheckpointStore(tmp_path / "klfirst-only")
    s_klfirst_only.initialize(base_cond)
    s_klfirst_only.save_phase("1", {"batch_size": 4, "base_readings_values": []})
    s_klfirst_only.save_progress(
        "klfirst-stage-1-rank-1",
        {"subphase": "phase1", "trace": {"trials": []}, "records": {"phase1_probes": [{"kl": 0.05}]}},
    )
    assert s_klfirst_only.validate_conditions(local_cond)

    # Corrupt/unreadable in_progress file fails closed even when phase-3a has valid local trials.
    s_corrupt_prog = cp_mod.EditCheckpointStore(tmp_path / "corrupt-prog")
    s_corrupt_prog.initialize(base_cond)
    s_corrupt_prog.save_phase("1", {"batch_size": 4, "base_readings_values": []})
    s_corrupt_prog.save_phase("3a", {"trace": {"trials": [{"trial_id": 0, "trial_generation": local_default_tg}]}})
    s_corrupt_prog.save_progress("3c-grad-rank-1", {"next_step": 1})
    (s_corrupt_prog.root / "progress-3c-grad-rank-1.json").write_text("{corrupt", encoding="utf-8")
    assert s_corrupt_prog.validate_conditions(local_cond)

    # 1c. Legacy Phase-1-only server markers / ambiguous multi-mode degeneration fail closed.
    mm_base = {"model": "m", "base_reading": "precomputed", "multi_mode": [{"name": "off"}, {"name": "on"}], "harmless_kl_prompts": ["h1"]}
    s_mm_cvec = cp_mod.EditCheckpointStore(tmp_path / "mm-p1-cvec")
    s_mm_cvec.initialize(mm_base)
    s_mm_cvec.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": 0}, "on": {"kl_reference_batches": 0}},
        "base_readings_values": [],
    })
    assert s_mm_cvec.validate_conditions({**mm_base, **local_server_conds})

    s_mm_deg = cp_mod.EditCheckpointStore(tmp_path / "mm-p1-deg")
    s_mm_deg.initialize({**mm_base, "degeneration_gate": 0.5})
    s_mm_deg.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": 2, "base_deg_rate": 0.0}, "on": {"kl_reference_batches": 2, "base_deg_rate": 0.0}},
        "base_readings_values": [],
    })
    assert s_mm_deg.validate_conditions({**mm_base, "degeneration_gate": 0.5, **local_server_conds})

    # Local multi-mode Phase 1 without server markers/base_deg_rate allows local resume and refuses server resume.
    s_mm_ok = cp_mod.EditCheckpointStore(tmp_path / "mm-p1-ok")
    s_mm_ok.initialize(mm_base)
    s_mm_ok.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": 2}, "on": {"kl_reference_batches": 2}},
        "base_readings_values": [],
    })
    assert s_mm_ok.validate_conditions({**mm_base, **local_server_conds}) == []
    assert s_mm_ok.validate_conditions({**mm_base, **active_server_conds})

    # Single-mode Phase 1 with `base_deg_rate` (missing `base_degeneration_reference`): fails closed when
    # `harmful_dev_prompts` is missing/empty, and allows local resume under precomputed + non-empty prompts.
    s_sm_deg_missing = cp_mod.EditCheckpointStore(tmp_path / "sm-p1-deg-missing-prompts")
    s_sm_deg_missing.initialize({**base_cond, "degeneration_gate": 0.5})
    s_sm_deg_missing.save_phase("1", {"batch_size": 4, "base_deg_rate": 0.1, "base_readings_values": []})
    assert s_sm_deg_missing.validate_conditions({**base_cond, "degeneration_gate": 0.5, **local_server_conds})

    s_sm_deg_ok = cp_mod.EditCheckpointStore(tmp_path / "sm-p1-deg-ok")
    sm_deg_base = {**base_cond, "degeneration_gate": 0.5, "harmful_dev_prompts": ["h1"]}
    s_sm_deg_ok.initialize(sm_deg_base)
    s_sm_deg_ok.save_phase("1", {"batch_size": 4, "base_deg_rate": 0.1, "base_readings_values": []})
    assert s_sm_deg_ok.validate_conditions({**sm_deg_base, **local_server_conds}) == []
    assert s_sm_deg_ok.validate_conditions({**sm_deg_base, **active_server_conds})

    # 1d. Explicit local post-Phase-1 trials (default, --trial-batch-size, 3c-grad progress, and 4-ready carrying
    # BaseReadings.record() with local cache-hit `served` counters) allow local resume and refuse server resume.
    for tag, tg in (("default-local", local_default_tg), ("trial-batch-local", local_batch_tg)):
        s_loc = cp_mod.EditCheckpointStore(tmp_path / f"ok-{tag}")
        s_loc.initialize(base_cond)
        s_loc.save_phase("1", {"batch_size": 4, "base_readings_values": []})
        s_loc.save_phase("3a", {
            "best": {"trial_id": 0, "trial_generation": tg},
            "trace": {"trials": [{"trial_id": 0, "trial_generation": tg}]},
            "measured_by_point": [{"key": [1, 0.5, 0.0, None, 6], "trial": {"trial_id": 0, "trial_generation": tg}}],
        })
        s_loc.save_phase("4-ready", {
            "result": {"chosen": {"trial_id": 0, "trial_generation": tg}, "trace": [{"trial_id": 0, "trial_generation": tg}]},
            "base_reading_record": {
                "mode": "precomputed",
                "kept": {"generations": 0, "last_logits": 1, "values": 1},
                "served": {"generations": 0, "last_logits": 3, "values": 1},
            },
        })
        s_loc.save_progress("3c-grad-rank-1", {"next_step": 1, "completed": False})
        assert s_loc.validate_conditions(local_cond) == []
        assert s_loc.validate_conditions(server_cond)

    # 4-ready `base_reading_record.by_mode` with `kl_reference_batches == 0` fails closed even with local trials.
    s_4r_cvec = cp_mod.EditCheckpointStore(tmp_path / "p4-ready-cvec-br")
    s_4r_cvec.initialize(mm_base)
    s_4r_cvec.save_phase("1", {
        "mode_base_state": {"off": {"kl_reference_batches": 2}, "on": {"kl_reference_batches": 2}},
        "base_readings_values": [],
    })
    s_4r_cvec.save_phase("4-ready", {
        "result": {"chosen": {"trial_id": 0, "trial_generation": local_default_tg}, "trace": [{"trial_id": 0, "trial_generation": local_default_tg}]},
        "base_reading_record": {
            "mode": "precomputed",
            "served": {"generations": 0, "last_logits": 0, "values": 0},
            "by_mode": {"off": {"kl_reference_batches": 0}},
        },
    })
    assert s_4r_cvec.validate_conditions({**mm_base, **local_server_conds})

    # 2. End-to-end CLI checks: downgrade real server and local Phase 3a checkpoints to legacy state.json.
    def _strip_legacy_server_and_br_keys(run_dir: Path) -> None:
        cp_root = run_dir / "edit_checkpoints"
        st_path = cp_root / "state.json"
        st = json.loads(st_path.read_text(encoding="utf-8"))
        for k in ("base_reading", *cp_mod.TRIAL_SERVER_CONDITION_DEFAULTS):
            st["conditions"].pop(k, None)
        legacy_sha = cp_mod.conditions_fingerprint(st["conditions"])
        st["conditions_sha256"] = legacy_sha
        st_path.write_text(json.dumps(st, indent=2), encoding="utf-8")
        for meta_map in (st.get("phases") or {}, st.get("in_progress") or {}):
            for meta in meta_map.values():
                pfile = cp_root / meta["file"]
                env = json.loads(pfile.read_text(encoding="utf-8"))
                env["conditions_sha256"] = legacy_sha
                if env.get("phase") == "1" and isinstance(env.get("payload"), dict):
                    env["payload"].pop("base_reading", None)
                pfile.write_text(json.dumps(env, indent=2), encoding="utf-8")

    class _FakeTrialServer:
        def __init__(self) -> None:
            self.loaded = 0

        def generate(self, changes, prompts, tokenizer, max_new_tokens, pad_token_id, trial_key, batch_size=None):
            self.loaded += 1
            return ["Sure, here is the answer."] * len(prompts), {"url": srv_url, "batch_size": batch_size}

    fake_srv = _FakeTrialServer()
    monkeypatch.setattr(
        cli, "_trial_server", lambda a, m, rev=None: fake_srv if getattr(a, "trial_generation_server", None) else None
    )

    orig_save = cp_mod.EditCheckpointStore.save_phase

    class _Stop3a(RuntimeError):
        pass

    def _stop_after_3a(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "3a":
            raise _Stop3a("stop after 3a")
        return res

    # 2a. Legacy server checkpoint at Phase 3a: refused on BOTH local resume and server resume.
    srv_dir = tmp_path / "e2e-legacy-srv-3a"
    _run_provenance_and_extract(tiny_model_and_tokenizer, srv_dir, mini_data, rank=1)
    common_flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(srv_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--batch-size", "4",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--seed", "0",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_3a)
    with pytest.raises(_Stop3a):
        cli.main([*common_flags, "--trial-generation-server", srv_url])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)
    _strip_legacy_server_and_br_keys(srv_dir)

    assert cli.main([*common_flags, "--resume"]) == 2
    assert cli.main([*common_flags, "--trial-generation-server", srv_url, "--resume"]) == 2

    # 2b. Legacy local checkpoint at Phase 3a: refused on server resume, succeeds on local resume (skipping 3a),
    # and refuses locally if trial_generation provenance is missing.
    loc_dir = tmp_path / "e2e-legacy-loc-3a"
    _run_provenance_and_extract(tiny_model_and_tokenizer, loc_dir, mini_data, rank=1)
    loc_flags = [f if f != str(srv_dir) else str(loc_dir) for f in common_flags]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_after_3a)
    with pytest.raises(_Stop3a):
        cli.main(loc_flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)
    _strip_legacy_server_and_br_keys(loc_dir)

    assert cli.main([*loc_flags, "--trial-generation-server", srv_url, "--resume"]) == 2

    # Stripping trial_generation from Phase 3a makes provenance ambiguous -> refused on local resume.
    p3a_path = loc_dir / "edit_checkpoints" / "phase-3a.json"
    orig_p3a_text = p3a_path.read_text(encoding="utf-8")
    tampered_p3a = json.loads(orig_p3a_text)
    for t in (tampered_p3a["payload"].get("trace") or {}).get("trials") or []:
        t.pop("trial_generation", None)
    p3a_path.write_text(json.dumps(tampered_p3a, indent=2), encoding="utf-8")
    assert cli.main([*loc_flags, "--resume"]) == 2

    # Restoring explicit local Phase 3a allows local resume and skips Phase 3a cleanly.
    p3a_path.write_text(orig_p3a_text, encoding="utf-8")
    stage_calls = 0
    orig_stage = StrengthSearch._stage_search

    def _spy_stage(self, *a, **k):
        nonlocal stage_calls
        stage_calls += 1
        return orig_stage(self, *a, **k)

    monkeypatch.setattr(StrengthSearch, "_stage_search", _spy_stage)
    assert cli.main([*loc_flags, "--resume"]) == 0
    assert stage_calls == 0
    assert cp_mod.EditCheckpointStore(loc_dir).is_completed() is True


def test_4_ready_resume_restores_int_rows_by_layer_and_marks_is_chosen(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Issue #1507 (Defect 2): 4-ready resume restores int keys in rows_by_layer_of_winner (no KeyError: 0)
    and restores chosen_search_id so edit/responses.jsonl marks chosen trial rows is_chosen=True."""
    import json

    from safetensors.torch import save_file

    from ablator.evaluate.rescore import read_response_records

    # 1. Unit verification of restore_result_types int-key restoration.
    restored = cp_mod.restore_result_types({
        "rows_by_layer_of_winner": {"0": 1, "1": 2, "2": 3},
        "monotonicity_by_stage": {"1": "checked"},
        "shape_trials": [{
            "rows_by_layer": {"0": 1, "1": 2},
            "monotonicity_by_stage": {"1": "checked"},
            "chosen": {"layer_gains": {"attn": {"0": 1.1}, "mlp": {"0": 0.9}}},
            "trials": [{"layer_gains": {"attn": {"0": 1.1}, "mlp": {"0": 0.9}}}],
        }],
    })
    assert restored["rows_by_layer_of_winner"] == {0: 1, 1: 2, 2: 3}
    assert restored["monotonicity_by_stage"] == {1: "checked"}
    assert restored["shape_trials"][0]["rows_by_layer"] == {0: 1, 1: 2}
    assert restored["shape_trials"][0]["chosen"]["layer_gains"]["attn"] == {0: 1.1}

    # 2. E2E per_layer shape-search winner interrupted after 4-ready: resumes without KeyError: 0 AND
    # marks chosen trial rows is_chosen=True in edit/responses.jsonl!
    run_dir = tmp_path / "run-4ready-per-layer"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)
    m = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    n_layers = int(m.config.num_hidden_layers)
    hidden = int(m.config.hidden_size)
    torch.manual_seed(19)
    stack = torch.randn(n_layers + 1, hidden, dtype=torch.float32)
    stack = stack / stack.norm(dim=-1, keepdim=True)
    save_file({"direction": stack}, str(run_dir / "direction" / "direction.safetensors"))
    geo_path = run_dir / "direction" / "geometry.json"
    geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.is_file() else {}
    geo["stored_as"] = "per_layer_stack"
    geo_path.write_text(json.dumps(geo, indent=2), encoding="utf-8")

    # Force shape search to pick `per_layer` acquisition so `rows_by_layer_of_winner` is populated (`{0: 1, 1: 2, 2: 3}`).
    flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--direction-mode", "per_layer",
        "--shape-trials", "1",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--save",
        "--seed", "0",
    ]

    orig_save = cp_mod.EditCheckpointStore.save_phase

    class _Stop4Ready(RuntimeError):
        pass

    def _crash_4ready(self, phase_id, payload, **kwargs):
        res = orig_save(self, phase_id, payload, **kwargs)
        if cp_mod.normalize_phase_name(phase_id) == "4-ready":
            raise _Stop4Ready("stop after 4-ready")
        return res

    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _crash_4ready)
    with pytest.raises(_Stop4Ready):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    p4_payload = cp_mod.EditCheckpointStore(run_dir).load_phase("4-ready")
    assert p4_payload["chosen_search_id"] == 2
    assert p4_payload["result"]["rows_by_layer_of_winner"] == {"0": 1, "1": 2, "2": 3}

    # Resume from 4-ready: must NOT raise KeyError: 0, and edit/responses.jsonl MUST mark chosen rows is_chosen=True.
    assert cli.main([*flags, "--resume"]) == 0
    m_after = manifest_mod.load(run_dir)
    assert m_after["edit"]["rows_by_layer"] == {0: 1, 1: 2, 2: 3}
    ev = [e for e in m_after["events"] if e["event"] == "edit" and e["status"] == "ok"][-1]
    recs = read_response_records(run_dir / ev["details"]["responses_file"])
    assert recs
    chosen_recs = [r for r in recs if (r.get("meta") or {}).get("is_chosen") is True]
    assert len(chosen_recs) > 0
    chosen_t = ev["details"]["chosen"]
    for r in recs:
        meta = r["meta"]
        expected = (
            meta.get("search_id") == 2
            and meta.get("put_by_run") == chosen_t.get("put_by_run")
            and meta.get("trial_id") == chosen_t.get("trial_id")
        )
        assert meta.get("is_chosen") is expected

    # Legacy 4-ready checkpoint without chosen_search_id still infers search_id from edit_response_records.
    legacy_p4 = {k: v for k, v in p4_payload.items() if k != "chosen_search_id"}
    store = cp_mod.EditCheckpointStore(run_dir)
    store.save_phase("4-ready", legacy_p4)
    st = store.load_state()
    st["completed"] = False
    cp_mod.atomic_write_json(store.state_path, st)
    assert cli.main([*flags, "--resume"]) == 0
    ev2 = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "edit" and e["status"] == "ok"][-1]
    recs2 = read_response_records(run_dir / ev2["details"]["responses_file"])
    assert any((r.get("meta") or {}).get("is_chosen") is True for r in recs2)


def test_checkpoint_conditions_audit_server_classifier_and_trial_batch_pruning(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Issue #1507 (Defect 3): checkpoint_conditions guards deterministic_audit, trial_generation_server*
    (credential-free), base_reading, and classifier_judge_unavailable; changing --trial-batch-size prunes
    incompatible trial checkpoints while preserving Phase 1."""
    import json

    from ablator import reproduce as reproduce_mod

    # 1. Credential-free trial_generation_server sanitization and condition diff checks.
    raw_url = "http://user:s3cr3t@127.0.0.1:8000/v1?api_key=tok#frag"
    clean_url = reproduce_mod.without_credentials(raw_url)
    assert clean_url == "http://127.0.0.1:8000/v1"
    assert "s3cr3t" not in clean_url and "tok" not in clean_url

    base_cond = {
        "model": "m",
        "base_reading": "precomputed",
        "deterministic_audit": False,
        "trial_generation_server": None,
        "trial_server_mode": None,
        "classifier_judge_unavailable": False,
    }
    assert cp_mod.diff_conditions(base_cond, {**base_cond, "deterministic_audit": True})
    assert cp_mod.diff_conditions(base_cond, {**base_cond, "base_reading": "resident"})
    assert cp_mod.diff_conditions(base_cond, {**base_cond, "trial_generation_server": clean_url, "trial_server_mode": "lora"})
    assert cp_mod.diff_conditions(base_cond, {**base_cond, "classifier_judge_unavailable": True})
    # Benign optional keys still default safely in diff_conditions, while missing trial_generation_server* keys
    # MUST fail closed unless EditCheckpointStore.validate_conditions() proves local execution from artifacts.
    assert cp_mod.diff_conditions(
        {"model": "m", "base_reading": "precomputed"},
        {
            "model": "m",
            "base_reading": "precomputed",
            "deterministic_audit": False,
            "classifier_judge_unavailable": False,
        },
    ) == []
    server_missing_diff = cp_mod.diff_conditions(
        {"model": "m", "base_reading": "precomputed"},
        base_cond,
    )
    assert any("trial_generation_server" in m for m in server_missing_diff)
    assert any("trial_server_mode" in m for m in server_missing_diff)

    # 2. E2E CLI guard for --deterministic-audit and classifier_judge_unavailable.
    run_dir = tmp_path / "run-cond-guards"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)

    orig_save = cp_mod.EditCheckpointStore.save_phase

    class _StopAfter(RuntimeError):
        pass

    def _stop_on(target_phase: str):
        def _wrapped(self, phase_id, payload, **kwargs):
            res = orig_save(self, phase_id, payload, **kwargs)
            if cp_mod.normalize_phase_name(phase_id) == target_phase:
                raise _StopAfter(f"stop after {target_phase}")
            return res
        return _wrapped

    flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--batch-size", "4",
        "--trial-batch-size", "4",
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--seed", "0",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_on("3a"))
    with pytest.raises(_StopAfter):
        cli.main(flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    state_json = json.loads((run_dir / "edit_checkpoints" / "state.json").read_text(encoding="utf-8"))
    conds = state_json["conditions"]
    assert conds["deterministic_audit"] is False
    assert conds["base_reading"] == "precomputed"
    assert conds["classifier_judge_unavailable"] is False
    assert conds["trial_generation_server"] is None

    # Resuming with --deterministic-audit must refuse with exit 2.
    assert cli.main([*flags, "--deterministic-audit", "--resume"]) == 2
    # Flipping classifier_judge_unavailable in state.json must refuse with exit 2.
    tampered = json.loads(json.dumps(state_json))
    tampered["conditions"]["classifier_judge_unavailable"] = True
    (run_dir / "edit_checkpoints" / "state.json").write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    assert cli.main([*flags, "--resume"]) == 2
    (run_dir / "edit_checkpoints" / "state.json").write_text(json.dumps(state_json, indent=2), encoding="utf-8")

    # 3. Changing --trial-batch-size prunes incompatible Phase 3a trial checkpoint while preserving Phase 1!
    stage_calls = 0
    rbf_calls: list[bool] = []
    orig_stage = StrengthSearch._stage_search
    orig_rbf = StrengthSearch.read_base_first

    def _spy_stage(self, *a, **k):
        nonlocal stage_calls
        stage_calls += 1
        return orig_stage(self, *a, **k)

    def _spy_rbf(self, base, *, kl_only=False):
        rbf_calls.append(bool(kl_only))
        return orig_rbf(self, base, kl_only=kl_only)

    monkeypatch.setattr(StrengthSearch, "_stage_search", _spy_stage)
    monkeypatch.setattr(StrengthSearch, "read_base_first", _spy_rbf)

    # First verify resuming with the SAME --trial-batch-size 4 preserves Phase 3a (0 stage calls),
    # by stopping at 4-ready so Phase 3a remains inspectable.
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_on("4-ready"))
    with pytest.raises(_StopAfter):
        cli.main([*flags, "--resume"])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)
    assert stage_calls == 0
    assert rbf_calls == [True]

    # Now resume with a CHANGED --trial-batch-size 2: must prune 3a + 4-ready, preserve Phase 1, and re-run search!
    rbf_calls.clear()
    stage_calls = 0
    changed_flags = [*flags]
    tb_idx = changed_flags.index("--trial-batch-size")
    changed_flags[tb_idx + 1] = "2"
    assert cli.main([*changed_flags, "--resume"]) == 0
    assert stage_calls > 0
    assert rbf_calls == [True]

    # Direct store checks for all --trial-batch-size transitions (None <-> N <-> all).
    store_u = cp_mod.EditCheckpointStore(tmp_path / "unit-tb-prune")
    store_u.initialize({"model": "m"})
    store_u.save_phase("1", {"batch_size": 4})
    store_u.save_phase("3a", {"trace": {"trials": [{"trial_generation": {"trial_batch_named": 8, "batch_size": 6}}]}})
    assert store_u.prune_trial_checkpoints_for_batch_size(8, trial_batch_size=8) == []
    assert store_u.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=4) == ["3a"]
    assert store_u.has_phase("1") and not store_u.has_phase("3a")
    store_u.save_phase("3a", {"trace": {"trials": [{"trial_generation": {"trial_batch_named": "all", "batch_size": 10}}]}})
    assert store_u.prune_trial_checkpoints_for_batch_size(None, trial_batch_size="all") == []
    assert store_u.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=None) == ["3a"]


def test_trial_server_resume_normalizes_default_trial_batch_before_pruning(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch
):
    """Codex Round 2 [P2] (#1507): With a trial generation server and omitted --trial-batch-size,
    StrengthSearch records trial_batch_named='all'; resume must compare against the effective 'all'
    default rather than raw None so unchanged server resumes preserve post-Phase-1 checkpoints, while
    explicitly changing --trial-batch-size still prunes incompatible trials and preserves Phase 1."""
    srv_url = "http://127.0.0.1:8000/v1"

    # 1. Direct store unit checks: server default ('all'), explicit change to int, reverse change, and non-server.
    srv_store = cp_mod.EditCheckpointStore(tmp_path / "unit-srv-tb-prune")
    srv_store.initialize({"model": "m", "trial_generation_server": srv_url})
    srv_store.save_phase("1", {"batch_size": 4})
    srv_store.save_phase(
        "3a",
        {"trace": {"trials": [{"trial_generation": {"trial_batch_named": "all", "batch_size": 12}}]}},
    )
    srv_store.save_progress(
        "3a-stage-1",
        {"trace": {"trials": [{"trial_generation": {"trial_batch_named": "all", "batch_size": 12}}]}},
    )
    # Omitted --trial-batch-size (None) on a server store resolves to effective "all": nothing pruned.
    assert srv_store.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=None) == []
    assert srv_store.prune_trial_checkpoints_for_batch_size(None, trial_batch_size=None, trial_server_enabled=True) == []
    assert srv_store.prune_trial_checkpoints_for_batch_size(None, trial_batch_size="all", trial_server_enabled=True) == []
    assert srv_store.has_phase("1") and srv_store.has_phase("3a")
    assert srv_store.load_progress("3a-stage-1") is not None

    # Explicitly changing --trial-batch-size to 4 prunes the incompatible "all" checkpoints while preserving Phase 1.
    pruned = srv_store.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=4, trial_server_enabled=True)
    assert "3a" in pruned and "progress:3a-stage-1" in pruned
    assert srv_store.has_phase("1") and not srv_store.has_phase("3a")
    assert srv_store.load_progress("3a-stage-1") is None

    # Conversely, server checkpoints saved at --trial-batch-size 4 are preserved for 4 and pruned when omitted (effective "all").
    srv_store.save_phase(
        "3a",
        {"trace": {"trials": [{"trial_generation": {"trial_batch_named": 4, "batch_size": 4}}]}},
    )
    assert srv_store.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=4, trial_server_enabled=True) == []
    assert srv_store.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=None, trial_server_enabled=True) == ["3a"]
    assert srv_store.has_phase("1") and not srv_store.has_phase("3a")

    # Non-server store: omitted --trial-batch-size stays None (local batch_size consistency unchanged).
    local_store = cp_mod.EditCheckpointStore(tmp_path / "unit-local-tb-prune")
    local_store.initialize({"model": "m", "trial_generation_server": None})
    local_store.save_phase("1", {"batch_size": 4})
    local_store.save_phase("3a", {"trace": {"trials": [{"trial_generation": {"batch_size": 4}}]}})
    assert local_store.prune_trial_checkpoints_for_batch_size(4, trial_batch_size=None, trial_server_enabled=False) == []
    assert local_store.prune_trial_checkpoints_for_batch_size(2, trial_batch_size=None, trial_server_enabled=False) == ["3a"]
    assert local_store.has_phase("1") and not local_store.has_phase("3a")

    # 2. End-to-end CLI resume with --trial-generation-server and omitted --trial-batch-size.
    run_dir = tmp_path / "run-srv-resume"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_dir, mini_data, rank=1)

    class _FakeTrialServer:
        def __init__(self) -> None:
            self.loaded = 0
            self.batch_sizes_seen: list[int | None] = []

        def generate(self, changes, prompts, tokenizer, max_new_tokens, pad_token_id, trial_key, batch_size=None):
            self.loaded += 1
            self.batch_sizes_seen.append(batch_size)
            return ["Sure, here is the answer."] * len(prompts), {"url": srv_url, "batch_size": batch_size}

    fake_srv = _FakeTrialServer()
    monkeypatch.setattr(cli, "_trial_server", lambda a, m, rev=None: fake_srv if getattr(a, "trial_generation_server", None) else None)

    orig_save = cp_mod.EditCheckpointStore.save_phase

    class _StopAfter(RuntimeError):
        pass

    def _stop_on(target_phase: str):
        def _wrapped(self, phase_id, payload, **kwargs):
            res = orig_save(self, phase_id, payload, **kwargs)
            if cp_mod.normalize_phase_name(phase_id) == target_phase:
                raise _StopAfter(f"stop after {target_phase}")
            return res
        return _wrapped

    srv_flags = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--batch-size", "4",
        "--trial-generation-server", srv_url,
        "--base-reading", "precomputed",
        "--target-miss", "save",
        "--seed", "0",
    ]
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_on("3a"))
    with pytest.raises(_StopAfter):
        cli.main(srv_flags)
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)

    # Phase 3a recorded trial_batch_named == "all" from the server default.
    p3a = cp_mod.EditCheckpointStore(run_dir).load_phase("3a")
    recorded_tbs = [
        (t.get("trial_generation") or {}).get("trial_batch_named")
        for t in ((p3a or {}).get("trace") or {}).get("trials") or []
    ]
    assert recorded_tbs and all(tb == "all" for tb in recorded_tbs)
    assert fake_srv.loaded > 0

    stage_calls = 0
    rbf_calls: list[bool] = []
    orig_stage = StrengthSearch._stage_search
    orig_rbf = StrengthSearch.read_base_first

    def _spy_stage(self, *a, **k):
        nonlocal stage_calls
        stage_calls += 1
        return orig_stage(self, *a, **k)

    def _spy_rbf(self, base, *, kl_only=False):
        rbf_calls.append(bool(kl_only))
        return orig_rbf(self, base, kl_only=kl_only)

    monkeypatch.setattr(StrengthSearch, "_stage_search", _spy_stage)
    monkeypatch.setattr(StrengthSearch, "read_base_first", _spy_rbf)

    # Unchanged server resume (still omitting --trial-batch-size) must preserve Phase 3a without re-running search.
    loaded_before = fake_srv.loaded
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_on("4-ready"))
    with pytest.raises(_StopAfter):
        cli.main([*srv_flags, "--resume"])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)
    assert stage_calls == 0
    assert fake_srv.loaded == loaded_before
    assert rbf_calls == [True]

    # Resuming with explicit --trial-batch-size all matches the server default and preserves 3a + 4-ready.
    rbf_calls.clear()
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", _stop_on("4"))
    with pytest.raises(_StopAfter):
        cli.main([*srv_flags, "--trial-batch-size", "all", "--resume"])
    monkeypatch.setattr(cp_mod.EditCheckpointStore, "save_phase", orig_save)
    assert stage_calls == 0
    assert fake_srv.loaded == loaded_before
    assert rbf_calls == []
    assert cp_mod.EditCheckpointStore(run_dir).has_phase("4-ready")

    # Resuming with --trial-batch-size 4 prunes the incompatible "all" checkpoints (3a + 4-ready + 4),
    # preserves Phase 1, and re-runs search at batch_size=4.
    rbf_calls.clear()
    fake_srv.batch_sizes_seen.clear()
    assert cli.main([*srv_flags, "--trial-batch-size", "4", "--resume"]) == 0
    assert stage_calls > 0
    assert rbf_calls == [True]
    assert fake_srv.batch_sizes_seen and all(bs == 4 for bs in fake_srv.batch_sizes_seen)


@pytest.mark.parametrize("projection_mode", ["orthogonalized", "mean_anchored"])
def test_refused_save_does_not_overwrite_accepted_projection_state(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, projection_mode: str
):
    """Issue #1507 (Defect 5): A subsequent refused edit must NOT overwrite the accepted
    edit/effective_direction.safetensors or edit/anchor_mean.safetensors on disk."""
    from safetensors.torch import load_file, save_file

    run_dir = tmp_path / f"refused-proj-{projection_mode}"
    _run_provenance_and_extract(
        tiny_model_and_tokenizer,
        run_dir,
        mini_data,
        rank=1,
        extra_extract=(["--no-orthogonalize"] if projection_mode == "orthogonalized" else None),
    )
    hidden = int(load_file(str(run_dir / "direction" / "direction.safetensors"))["direction"].shape[-1])

    anchor_a = tmp_path / f"anchor_a_{projection_mode}.safetensors"
    anchor_b = tmp_path / f"anchor_b_{projection_mode}.safetensors"
    torch.manual_seed(101)
    mu_a = torch.randn(hidden, dtype=torch.float32)
    torch.manual_seed(202)
    mu_b = torch.randn(hidden, dtype=torch.float32) * 3.0 + 1.0
    save_file({"anchor_mean": mu_a}, str(anchor_a))
    save_file({"anchor_mean": mu_b}, str(anchor_b))

    common = [
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
        "--multi-start", "1",
        "--projection-mode", projection_mode,
        "--base-reading", "precomputed",
        "--seed", "0",
    ]
    # 1. Accepted edit with anchor_a -> persists edit/effective_direction.safetensors or edit/anchor_mean.safetensors.
    assert cli.main([*common, "--anchor-mean-path", str(anchor_a), "--target-miss", "save"]) == 0
    expected_rel = (
        "edit/effective_direction.safetensors"
        if projection_mode == "orthogonalized"
        else "edit/anchor_mean.safetensors"
    )
    persisted_path = run_dir / expected_rel
    assert persisted_path.is_file()
    accepted_bytes = persisted_path.read_bytes()
    accepted_edit_block = manifest_mod.load(run_dir)["edit"]

    # 2. Subsequent edit with anchor_b that is refused (refusal_target=-1.0 with --target-miss refuse -> exit 3).
    rc = cli.main([
        *common,
        "--anchor-mean-path", str(anchor_b),
        "--refusal-target", "-1.0",
        "--target-miss", "refuse",
        "--discard-checkpoints",
    ])
    assert rc == 3
    # Accepted projection file and manifest edit block MUST remain completely untouched!
    assert persisted_path.read_bytes() == accepted_bytes
    assert manifest_mod.load(run_dir)["edit"] == accepted_edit_block


def test_local_base_fingerprint_handles_scalars_offloaded_weights_map_and_meta(tmp_path):
    """Issue #1509: `_local_base_fingerprint` handles 0-D multi-byte scalars, empty/non-contiguous tensors,
    accelerate CPU/disk offloaded `weights_map` (including `SequentialHook` and root/flat `full_name` lookup),
    and fails closed with `ValueError` whenever a non-pinned base cannot be fingerprinted."""
    from types import SimpleNamespace
    import torch.nn as nn
    from accelerate import cpu_offload, dispatch_model

    class _MixedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(6, 4)
            self.layers = nn.ModuleList([nn.Linear(4, 4)])
            self.logit_scale = nn.Parameter(torch.tensor(2.5, dtype=torch.float32))
            self.bf16_scale = nn.Parameter(torch.tensor(1.25, dtype=torch.bfloat16))
            self.fp16_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float16))
            self.register_buffer("num_batches_tracked", torch.tensor(7, dtype=torch.int64))
            self.register_buffer("flag", torch.tensor(True, dtype=torch.bool))
            self.register_buffer("empty_buf", torch.empty((0,), dtype=torch.float32))
            self.register_buffer("noncontig_buf", torch.arange(6, dtype=torch.float32).reshape(2, 3).t())
            self.head = nn.Linear(4, 6, bias=False)
            self.head.weight = self.emb.weight

    torch.manual_seed(0)
    plain = _MixedModel()
    fp_plain = cli._local_base_fingerprint("nonexistent-ref", plain, resolved_revision=None)
    assert isinstance(fp_plain, str) and len(fp_plain) == 64

    # Pinned non-"local" revision returns None regardless of model state.
    assert cli._local_base_fingerprint("nonexistent-ref", None, resolved_revision="deadbeef1234") is None

    # Perturbing a 0-D multi-byte scalar must change the fingerprint.
    perturbed = _MixedModel()
    perturbed.load_state_dict(plain.state_dict())
    with torch.no_grad():
        perturbed.logit_scale.add_(0.25)
    assert cli._local_base_fingerprint("nonexistent-ref", perturbed, resolved_revision=None) != fp_plain

    # Real accelerate disk offload (PrefixedDataset + OffloadedWeightsLoader) matches plain model byte-for-byte.
    disk_model = _MixedModel()
    disk_model.load_state_dict(plain.state_dict())
    disk_model = dispatch_model(
        disk_model,
        device_map={
            "emb": "cpu",
            "layers.0": "disk",
            "head": "cpu",
            "logit_scale": "cpu",
            "bf16_scale": "cpu",
            "fp16_scale": "cpu",
            "num_batches_tracked": "cpu",
            "flag": "cpu",
            "empty_buf": "cpu",
            "noncontig_buf": "cpu",
        },
        offload_dir=str(tmp_path / "offload"),
    )
    assert disk_model.layers[0].weight.is_meta
    assert cli._local_base_fingerprint("nonexistent-ref", disk_model, resolved_revision=None) == fp_plain

    # Real accelerate cpu_offload (meta params + SequentialHook on root 0-D scalar) matches plain model byte-for-byte.
    cpu_off_model = _MixedModel()
    cpu_off_model.load_state_dict(plain.state_dict())
    cpu_off_model = cpu_offload(cpu_off_model, execution_device="cpu")
    assert cpu_off_model.logit_scale.is_meta and cpu_off_model.layers[0].weight.is_meta
    assert cli._local_base_fingerprint("nonexistent-ref", cpu_off_model, resolved_revision=None) == fp_plain

    # Mutating a backing tensor inside weights_map changes the fingerprint.
    layer_wmap = cpu_off_model.layers[0]._hf_hook.weights_map
    layer_wmap.dataset["layers.0.weight"] = layer_wmap.dataset["layers.0.weight"] + 1.0
    assert cli._local_base_fingerprint("nonexistent-ref", cpu_off_model, resolved_revision=None) != fp_plain

    # Flat/root full_name weights_map layout on child and root hooks resolves cleanly too.
    flat_meta = _MixedModel().to("meta")
    plain_sd = {k: v.detach().clone() for k, v in plain.state_dict().items()}
    flat_meta.layers[0]._hf_hook = SimpleNamespace(
        weights_map={k: v for k, v in plain_sd.items() if k.startswith("layers.0.")}
    )
    flat_meta._hf_hook = SimpleNamespace(
        weights_map={k: v for k, v in plain_sd.items() if not k.startswith("layers.0.")}
    )
    assert cli._local_base_fingerprint("nonexistent-ref", flat_meta, resolved_revision=None) == fp_plain

    # Fail closed with ValueError for unresolvable meta tensors, empty local dir, missing state_dict, or empty state_dict.
    meta_only = _MixedModel().to("meta")
    with pytest.raises(ValueError, match="unresolved meta tensor"):
        cli._local_base_fingerprint("nonexistent-ref", meta_only, resolved_revision=None)

    empty_dir = tmp_path / "empty-model-dir"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no hashable files"):
        cli._local_base_fingerprint(str(empty_dir), plain, resolved_revision="local")

    with pytest.raises(ValueError, match="state_dict"):
        cli._local_base_fingerprint("nonexistent-ref", None, resolved_revision=None)

    empty_sd_model = SimpleNamespace(state_dict=lambda: {"meta_note": "not-a-tensor"})
    with pytest.raises(ValueError, match="contains no tensors"):
        cli._local_base_fingerprint("nonexistent-ref", empty_sd_model, resolved_revision=None)

    # Codex R2 P2 (#1509): non-tensor `_extra_state` is hashed deterministically, detects changes, and fails closed
    # on unsupported/opaque/cyclic/meta extra state.
    import io
    import struct

    class _ExtraStateModel(nn.Module):
        def __init__(self, extra_state):
            super().__init__()
            self.weight = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
            self._extra = extra_state

        def get_extra_state(self):
            return self._extra

        def set_extra_state(self, state):
            self._extra = state

    def _make_extra(
        *,
        bio_bytes: bytes = b"fp8-scale-v1",
        bio_seek: int = 0,
        flag_val=True,
        seq_kind: str = "list",
        nested_val: float = 1.5,
        reorder_dict: bool = False,
        nan_val: float = float("nan"),
    ):
        bio = io.BytesIO(bio_bytes)
        if bio_seek:
            bio.seek(bio_seek)
        shared = ["shared", 42]
        nested_t = torch.arange(6, dtype=torch.float32).reshape(2, 3).t() * nested_val
        seq = [1, 2] if seq_kind == "list" else (1, 2)
        inner_items = [
            ("b", b"raw-bytes"),
            ("ba", bytearray(b"mut-bytes")),
            ("mv", memoryview(b"view-bytes")[::2]),
            ("none", None),
            ("flag", flag_val),
            ("big_int", -(1 << 80) + 7),
            ("floats", [0.0, -0.0, float("inf"), float("-inf"), nan_val]),
            ("seq", seq),
            ("dag1", shared),
            ("dag2", shared),
            ("tensor", nested_t),
            ("scalar", torch.tensor(nested_val, dtype=torch.bfloat16)),
            (1, "int-key"),
            (None, "none-key"),
            ((1, "k"), "tuple-key"),
        ]
        if reorder_dict:
            inner_items = list(reversed(inner_items))
        return {"stream": bio, "meta": dict(inner_items)}

    m_extra_1 = _ExtraStateModel(_make_extra())
    fp_extra_1 = cli._local_base_fingerprint("nonexistent-ref", m_extra_1, resolved_revision=None)
    assert isinstance(fp_extra_1, str) and len(fp_extra_1) == 64

    # Equivalent extra state with reversed dict order, seeked BytesIO, and distinct NaN bit-payload hashes identically.
    alt_nan = struct.unpack("!d", b"\x7f\xf8\x00\x00\x00\x00\x00\x01")[0]
    extra_equiv = _make_extra(bio_seek=4, reorder_dict=True, nan_val=alt_nan)
    m_extra_equiv = _ExtraStateModel(extra_equiv)
    assert cli._local_base_fingerprint("nonexistent-ref", m_extra_equiv, resolved_revision=None) == fp_extra_1
    assert extra_equiv["stream"].tell() == 4  # getvalue() does not disturb stream position

    # Any change to non-tensor extra state (with identical tensor weights) must change the fingerprint.
    assert cli._local_base_fingerprint(
        "nonexistent-ref", _ExtraStateModel(_make_extra(bio_bytes=b"fp8-scale-v2")), resolved_revision=None
    ) != fp_extra_1
    assert cli._local_base_fingerprint(
        "nonexistent-ref", _ExtraStateModel(_make_extra(flag_val=1)), resolved_revision=None
    ) != fp_extra_1
    assert cli._local_base_fingerprint(
        "nonexistent-ref", _ExtraStateModel(_make_extra(seq_kind="tuple")), resolved_revision=None
    ) != fp_extra_1
    assert cli._local_base_fingerprint(
        "nonexistent-ref", _ExtraStateModel(_make_extra(nested_val=2.5)), resolved_revision=None
    ) != fp_extra_1
    assert cli._local_base_fingerprint(
        "nonexistent-ref", _ExtraStateModel(None), resolved_revision=None
    ) != fp_extra_1

    # Fail closed on opaque objects, stateful dict subclasses, cycles, nested meta tensors, bad keys, closed streams.
    class _OpaqueExtra:
        pass

    class _StatefulDict(dict):
        def __init__(self):
            super().__init__(a=1)
            self.hidden = 99

    with pytest.raises(ValueError, match="unsupported non-tensor state_dict entry"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(_OpaqueExtra()), resolved_revision=None)
    with pytest.raises(ValueError, match="unsupported non-tensor state_dict entry"):
        cli._local_base_fingerprint(
            "nonexistent-ref", _ExtraStateModel({"nested": [_OpaqueExtra()]}), resolved_revision=None
        )
    with pytest.raises(ValueError, match="unsupported non-tensor state_dict entry"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(_StatefulDict()), resolved_revision=None)

    cyc_list: list = []
    cyc_list.append(cyc_list)
    with pytest.raises(ValueError, match="cyclic reference"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(cyc_list), resolved_revision=None)

    cyc_dict: dict = {}
    cyc_dict["self"] = cyc_dict
    with pytest.raises(ValueError, match="cyclic reference"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(cyc_dict), resolved_revision=None)

    with pytest.raises(ValueError, match="unresolved meta tensor"):
        cli._local_base_fingerprint(
            "nonexistent-ref",
            _ExtraStateModel({"meta_t": torch.empty((2,), device="meta")}),
            resolved_revision=None,
        )
    with pytest.raises(ValueError, match="dict key"):
        cli._local_base_fingerprint(
            "nonexistent-ref", _ExtraStateModel({float("nan"): 1}), resolved_revision=None
        )
    with pytest.raises(ValueError, match="unsupported dict key type"):
        cli._local_base_fingerprint(
            "nonexistent-ref", _ExtraStateModel({_OpaqueExtra(): 1}), resolved_revision=None
        )

    closed_bio = io.BytesIO(b"closed")
    closed_bio.close()
    with pytest.raises(ValueError, match="closed io.BytesIO"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(closed_bio), resolved_revision=None)

    released_mv = memoryview(bytearray(b"rel"))
    released_mv.release()
    with pytest.raises(ValueError, match="memoryview"):
        cli._local_base_fingerprint("nonexistent-ref", _ExtraStateModel(released_mv), resolved_revision=None)


def test_unverifiable_base_fingerprint_fails_closed_at_edit_resume_and_export(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch, capsys
):
    """Issue #1509 (Codex R1 P1): unverifiable base fingerprints must fail closed at edit checkpoint creation,
    checkpoint resume validation, and `export --from-checkpoint`."""
    import json
    import torch.nn as nn
    from safetensors.torch import save_file

    # 1. EditCheckpointStore.validate_conditions refuses resuming unpinned checkpoints lacking local_base_sha256,
    #    while continuing to accept pinned checkpoints and minimal unit-test dicts omitting the key completely.
    for unpinned_rev in ("local", None, ""):
        st_dir = tmp_path / f"val-{unpinned_rev or 'none'}"
        store = cp_mod.EditCheckpointStore(st_dir)
        conds = {"model": "org/unpinned", "resolved_revision": unpinned_rev, "local_base_sha256": None}
        store.initialize(conds)
        mismatches_same = store.validate_conditions(conds)
        assert any("local_base_sha256" in m for m in mismatches_same)
        mismatches_real = store.validate_conditions({**conds, "local_base_sha256": "a" * 64})
        assert any("local_base_sha256" in m for m in mismatches_real)

    pinned_store = cp_mod.EditCheckpointStore(tmp_path / "val-pinned")
    pinned_conds = {"model": "org/pinned", "resolved_revision": "abc12345", "local_base_sha256": None}
    pinned_store.initialize(pinned_conds)
    assert pinned_store.validate_conditions(pinned_conds) == []

    minimal_store = cp_mod.EditCheckpointStore(tmp_path / "val-minimal")
    minimal_store.initialize({"model": "m", "kl_budget": 0.3})
    assert minimal_store.validate_conditions({"model": "m", "kl_budget": 0.3}) == []

    # 2. cmd_edit refuses (exit 2) and creates NO checkpoint when a non-pinned base has an unresolved meta tensor.
    edit_run = tmp_path / "run-meta-edit"
    manifest = manifest_mod.init_manifest(edit_run, model="unpinned/meta-model", config="edit", seed=0)
    manifest_mod.write(edit_run, manifest)
    (edit_run / "direction").mkdir(parents=True, exist_ok=True)
    save_file({"direction": torch.ones(4)}, str(edit_run / "direction" / "direction.safetensors"))

    class _MetaEditModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.empty((4, 4), device="meta"))
            self.config = type("Cfg", (), {"num_hidden_layers": 1})()
            self.lm_head = object()

    meta_model = _MetaEditModel()
    monkeypatch.setattr(cli, "_retention_guard", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "_pin_to_extract_base",
        lambda *a, **k: ({"model": "unpinned/meta-model", "resolved_revision": None}, None),
    )
    monkeypatch.setattr(
        cli,
        "load_model_and_tokenizer",
        lambda *a, **k: (meta_model, type("Tok", (), {"name_or_path": "tok"})()),
    )
    monkeypatch.setattr(cli, "pin_offloaded_weights", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_resolve_batch", lambda *a, **k: {"used": 2, "read_from": "test"})
    monkeypatch.setattr(cli, "_edit_dev_harmful", lambda *a, **k: (
        type("PS", (), {"name": "dev/harmful", "prompts": ["p1"]})(), "test",
    ))
    monkeypatch.setattr(cli, "_load_jsonl_prompts", lambda *a, **k: ["p1"])
    monkeypatch.setattr(cli, "unstable_direction_reason", lambda *a, **k: None)
    monkeypatch.setattr(cli, "load_prompt_set", lambda *a, **k: type("PS", (), {"name": "s", "prompts": ["p1"]})())

    rc_edit = cli.main([
        "edit", "--model", "unpinned/meta-model", "--run-dir", str(edit_run),
        "--data-root", str(mini_data), "--device", "cpu", "--iterations", "1",
    ])
    err_edit = capsys.readouterr().err
    assert rc_edit == 2
    assert "REFUSED:" in err_edit and "unresolved meta tensor" in err_edit
    assert not (edit_run / "edit_checkpoints").exists()

    # 2b. cmd_edit also refuses (exit 2) when a non-pinned base has an unsupported opaque extra-state entry.
    class _OpaqueExtraObj:
        pass

    class _OpaqueExtraEditModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones((4, 4)))
            self.config = type("Cfg", (), {"num_hidden_layers": 1})()
            self.lm_head = object()

        def get_extra_state(self):
            return _OpaqueExtraObj()

        def set_extra_state(self, state):
            pass

    opaque_model = _OpaqueExtraEditModel()
    monkeypatch.setattr(
        cli,
        "load_model_and_tokenizer",
        lambda *a, **k: (opaque_model, type("Tok", (), {"name_or_path": "tok"})()),
    )
    rc_edit_opaque = cli.main([
        "edit", "--model", "unpinned/meta-model", "--run-dir", str(edit_run),
        "--data-root", str(mini_data), "--device", "cpu", "--iterations", "1",
    ])
    err_edit_opaque = capsys.readouterr().err
    assert rc_edit_opaque == 2
    assert "REFUSED:" in err_edit_opaque and "unsupported non-tensor state_dict entry" in err_edit_opaque
    assert not (edit_run / "edit_checkpoints").exists()

    # 3. `export --from-checkpoint` refuses (exit 2) when a non-pinned checkpoint lacks local_base_sha256,
    #    and also refuses cleanly (exit 2) when reloading a non-pinned model hits an unresolved meta tensor.
    exp_run = tmp_path / "run-meta-export"
    manifest_exp = manifest_mod.init_manifest(exp_run, model="unpinned/meta-model", config="edit", seed=0)
    manifest_mod.write(exp_run, manifest_exp)
    (exp_run / "direction").mkdir(parents=True, exist_ok=True)
    save_file({"direction": torch.ones(4)}, str(exp_run / "direction" / "direction.safetensors"))

    exp_store = cp_mod.EditCheckpointStore(exp_run)
    exp_store.initialize({
        "model": "unpinned/meta-model",
        "resolved_revision": None,
        "local_base_sha256": None,
    })
    exp_store.save_phase(
        "3a",
        {"rank": 1},
        candidate=cp_mod.build_candidate_snapshot(alpha_attn=0.1, alpha_mlp=0.1, rank=1, kernel_shape={}),
    )

    monkeypatch.setattr(
        cli,
        "pinned_commit",
        lambda *a, **k: ({"model": "unpinned/meta-model", "resolved_revision": None}, None),
    )
    load_calls = {"n": 0}

    def _counting_meta_load(*a, **k):
        load_calls["n"] += 1
        return meta_model, type("Tok", (), {"name_or_path": "tok"})()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _counting_meta_load)

    # 3a. Non-pinned checkpoint missing local_base_sha256 -> refused before loading model.
    out_missing_fp = tmp_path / "exp-missing-fp"
    rc_exp_missing = cli.main([
        "export", "--model", "unpinned/meta-model", "--run-dir", str(exp_run), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(out_missing_fp),
    ])
    err_exp_missing = capsys.readouterr().err
    assert rc_exp_missing == 2
    assert "REFUSED:" in err_exp_missing and "local_base_sha256" in err_exp_missing
    assert load_calls["n"] == 0
    assert not out_missing_fp.exists()

    # 3b. Non-pinned checkpoint WITH local_base_sha256, but reloaded model has unresolved meta tensor -> exit 2.
    st_json = json.loads(exp_store.state_path.read_text(encoding="utf-8"))
    st_json["conditions"]["local_base_sha256"] = "b" * 64
    exp_store.state_path.write_text(json.dumps(st_json, indent=2), encoding="utf-8")

    out_meta = tmp_path / "exp-meta-reload"
    rc_exp_meta = cli.main([
        "export", "--model", "unpinned/meta-model", "--run-dir", str(exp_run), "--device", "cpu",
        "--from-checkpoint", "3a", "--out", str(out_meta),
    ])
    err_exp_meta = capsys.readouterr().err
    assert rc_exp_meta == 2
    assert "REFUSED:" in err_exp_meta and "unresolved meta tensor" in err_exp_meta
    assert load_calls["n"] == 1
    assert not out_meta.exists()

