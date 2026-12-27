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


@pytest.mark.parametrize("crash_after_phase", ["1", "2", "3a-rank-1", "3a", "3b", "3c", "4-ready"])
def test_edit_interrupt_and_resume_at_every_phase_boundary_matches_uninterrupted(
    tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch, crash_after_phase
):
    """Interrupt right after Phase 1 / 2 / 3a-rank-1 / 3a / 3b / 3c / 4-ready, then resume.

    Verifies:
    1. Completed phases are skipped on resume (call count == 0 for skipped phase methods).
    2. Final manifest edit summary and saved safetensors weights match the uninterrupted baseline exactly.
    """
    baseline_dir = tmp_path / "baseline"
    resumed_dir = tmp_path / f"resumed-{crash_after_phase}"
    _run_provenance_and_extract(tiny_model_and_tokenizer, baseline_dir, mini_data, rank=2)
    _run_provenance_and_extract(tiny_model_and_tokenizer, resumed_dir, mini_data, rank=2)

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
    # 3. Conflicting --resume + --discard-checkpoints is refused with exit 2.
    assert cli.main([*base_flags, "--resume", "--discard-checkpoints"]) == 2
    # 4. --discard-checkpoints clears old checkpoints and allows running with new conditions.
    assert cli.main([*base_flags, "--kl-budget", "0.99", "--discard-checkpoints"]) == 0
    assert cp_mod.EditCheckpointStore(run_dir).is_completed() is True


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

    # 2. `latest`: single checkpoint-latest/ directory replaced in place.
    run_latest = tmp_path / "run-latest"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_latest, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_latest), "--device", "cpu",
        *common_edit, "--save-checkpoint-weights", "latest",
    ]) == 0
    latest_dirs = sorted(p.name for p in (run_latest / "edit_checkpoints").glob("checkpoint-*"))
    assert latest_dirs == ["checkpoint-latest"]
    assert AutoModelForCausalLM.from_pretrained(run_latest / "edit_checkpoints" / "checkpoint-latest") is not None

    # 3. `all`: per-phase checkpoint-<phase>/ directories saved and loadable.
    run_all = tmp_path / "run-all"
    _run_provenance_and_extract(tiny_model_and_tokenizer, run_all, mini_data, rank=2)
    assert cli.main([
        "edit", "--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_all), "--device", "cpu",
        *common_edit, "--save-checkpoint-weights", "all",
    ]) == 0
    all_dirs = {p.name for p in (run_all / "edit_checkpoints").glob("checkpoint-*")}
    assert {"checkpoint-3a", "checkpoint-3b", "checkpoint-3c"}.issubset(all_dirs)
    for name in ("checkpoint-3a", "checkpoint-3b", "checkpoint-3c"):
        assert AutoModelForCausalLM.from_pretrained(run_all / "edit_checkpoints" / name) is not None
