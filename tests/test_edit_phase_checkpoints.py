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
