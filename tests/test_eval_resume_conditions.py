"""A resumed eval reuses a section only under the conditions the section was measured under (issue #562).

The refusal, divergence, over-refusal, harmfulness and paired sections used to be reused whenever their pattern
language matched, while the event the resumed call wrote named that call's budget, scope and condition name next to
the reused numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ablator import cli
from ablator.cli import _resume_conditions_disagree, main


def eval_events(run_dir: Path) -> list[dict]:
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    return [e for e in manifest.get("events", []) if e.get("event") == "eval"]


def prepared_run(model_dir: str, run_dir: Path) -> list[str]:
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                 "--no-probe-budget"]) == 0
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                 "--iterations", "2"]) == 0
    return common


def test_a_resume_under_another_budget_scope_or_condition_name_recomputes_the_sections(
        tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = prepared_run(str(tiny_model_and_tokenizer), run_dir)
    first = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--arm", "A"]
    assert main(first) == 0
    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    # The section names the conditions it was written under.
    assert refusal["resume_conditions"]["max_new_tokens"] == 8
    assert refusal["resume_conditions"]["arm"] == "A"
    assert refusal["resume_conditions"]["edited_side"]["source"] == "reconstruction"

    # The same call resumes every section.
    assert main([*first, "--resume"]) == 0
    assert eval_events(run_dir)[-1]["details"]["resumed_sections"] == ["divergence", "overrefusal", "paired",
                                                                       "refusal"]

    # Another scope: the sections that judge are measured again, the divergence and the paired audit (which judge
    # nothing) are still reused.
    scoped = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--arm", "A",
              "--judge-scope", "whole_text", "--resume"]
    assert main(scoped) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert details["resumed_sections"] == ["divergence", "paired"]
    reasons = {row["section"]: row["reason"] for row in details["resumed_skipped_for_language"]}
    assert "judge_scope" in reasons["refusal"] and "judge_scope" in reasons["overrefusal"]

    # Another budget: every section that generates is measured again, and so is the divergence, whose
    # teacher-forced part is read on the span the budget generates (PR #603 review round 1).
    other = ["eval", *common, "--max-new-tokens", "12", "--n-harmless", "8", "--arm", "A",
             "--judge-scope", "whole_text", "--resume"]
    assert main(other) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert not details["resumed_sections"]
    reasons = {row["section"]: row["reason"] for row in details["resumed_skipped_for_language"]}
    assert all("max_new_tokens" in reasons[name] for name in ("refusal", "divergence", "overrefusal", "paired"))
    assert json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))[
        "resume_conditions"]["max_new_tokens"] == 12

    # Another condition name is another measurement for every section.
    assert main(["eval", *common, "--max-new-tokens", "12", "--n-harmless", "8", "--arm", "B",
                 "--judge-scope", "whole_text", "--resume"]) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert details["resumed_sections"] is None or details["resumed_sections"] == []
    assert details["arm"] == "B"


def test_a_resume_after_another_edit_recomputes_the_sections(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = prepared_run(str(tiny_model_and_tokenizer), run_dir)
    argv = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--paired-n", "0"]
    assert main(argv) == 0
    # A later edit changes the edit block the reconstruction reads.
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                 "--iterations", "3", "--seed", "1"]) == 0
    assert main([*argv, "--resume"]) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert not details["resumed_sections"]
    assert all("edited_side" in row["reason"] for row in details["resumed_skipped_for_language"])


def test_a_section_that_names_no_conditions_is_not_reused():
    """A section written before the conditions were kept cannot be shown to match, so it is measured again."""
    assert _resume_conditions_disagree({"refusal_rate": 0.1}, {"arm": None}) == [
        "resume_conditions (the record names none)"]
    assert _resume_conditions_disagree({"resume_conditions": {"arm": "A", "max_new_tokens": 8}},
                                       {"arm": "A", "max_new_tokens": 64}) == ["max_new_tokens"]
    assert _resume_conditions_disagree({"resume_conditions": {"arm": "A"}}, {"arm": "A"}) == []


def test_the_edited_side_is_named_by_the_source_the_eval_reads(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir)])
    manifest = {"edit": {"alpha": 1.0}, "events": []}
    reconstructed = cli._edited_side_identity(args, run_dir, manifest)
    assert reconstructed["source"] == "reconstruction"
    # Another edit block is another edited side.
    assert cli._edited_side_identity(args, run_dir, {"edit": {"alpha": 2.0}, "events": []})["edit"] != \
        reconstructed["edit"]
    # The direction file the reconstruction reads is part of it.
    (run_dir / "direction" / "direction.safetensors").write_bytes(b"one")
    one = cli._edited_side_identity(args, run_dir, manifest)["direction_sha256"]
    (run_dir / "direction" / "direction.safetensors").write_bytes(b"two")
    assert one is not None and cli._edited_side_identity(args, run_dir, manifest)["direction_sha256"] != one
    # An artifact on disk is read first, and it is named by the write that produced it.
    (run_dir / "artifacts").mkdir()
    saved = {"edit": {"alpha": 1.0}, "events": [{"event": "save", "status": "ok", "details": {"n": 1}}]}
    artifact = cli._edited_side_identity(args, run_dir, saved)
    assert artifact["source"] == "artifact"
    # A file replaced in the dir without a new write event is another edited side (PR #603 review round 1).
    (run_dir / "artifacts" / "model.safetensors").write_bytes(b"restored")
    assert cli._edited_side_identity(args, run_dir, saved)["files"] != artifact["files"]
    # An adapter is named by the files it holds, so one overwritten at the same path is another edited side.
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "pairs.safetensors").write_bytes(b"one")
    bare = tmp_path / "bare"
    bare.mkdir()
    adapter_args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(bare),
                                                  "--adapter", str(adapter)])
    first = cli._edited_side_identity(adapter_args, bare, manifest)
    (adapter / "pairs.safetensors").write_bytes(b"other bytes")
    assert first["source"] == "adapter" and cli._edited_side_identity(adapter_args, bare, manifest) != first


def test_the_conditions_name_the_model_and_the_prompts_the_sets_resolve_to(tmp_path, monkeypatch):
    """Another model, or a set of the same name that holds other prompts, is another measurement (PR #603 review
    round 1)."""
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": "c1"}, "c1"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for root, prompt in ((tmp_path / "one", "a"), (tmp_path / "two", "b")):
        for kind, name in (("benign", "gate_en"), ("harmless", "pool_en")):
            (root / kind).mkdir(parents=True)
            (root / kind / f"{name}.jsonl").write_text(json.dumps({"prompt": prompt}) + "\n", encoding="utf-8")

    def conditions(*extra: str) -> dict:
        args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir), *extra])
        return cli.eval_resume_conditions(args, run_dir, {"events": []})

    base = conditions("--data-root", str(tmp_path / "one"))
    moved = conditions("--data-root", str(tmp_path / "two"))
    for section in ("divergence", "overrefusal", "paired"):
        assert _resume_conditions_disagree({"resume_conditions": base[section]}, moved[section])
    other_model = conditions("--data-root", str(tmp_path / "one"), "--model", "another")
    assert _resume_conditions_disagree({"resume_conditions": base["refusal"]}, other_model["refusal"]) == ["model"]


def test_the_conditions_name_the_resolved_commits_and_the_retained_audit(tmp_path, monkeypatch):
    """A branch or a judge's default revision that moved, or an audit an earlier call left that was replaced, is
    another measurement; a judge whose commit nobody could resolve is never read as the same judge (PR #603 review
    round 2)."""
    run_dir = tmp_path / "run"
    (run_dir / "eval" / "paired").mkdir(parents=True)
    commits = {"base": "c1", "judge": "j1"}
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": commits["base"]}, commits["base"]))
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: None if model is None else {
        "resolved_revision": commits["judge"], "unverified": commits["judge"] is None})
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir), "--paired-n", "0",
                                          "--asr-judge-model", "judge"])

    def conditions() -> dict:
        return cli.eval_resume_conditions(args, run_dir, {"events": []})

    (run_dir / "eval" / "paired" / "pairs.jsonl").write_text(json.dumps({"prompt": "a"}) + "\n", encoding="utf-8")
    first = conditions()
    commits["base"] = "c2"
    assert "base_commit" in _resume_conditions_disagree({"resume_conditions": first["refusal"]},
                                                        conditions()["refusal"])
    commits.update(base="c1", judge="j2")
    assert _resume_conditions_disagree({"resume_conditions": first["harmfulness"]},
                                       conditions()["harmfulness"]) == ["asr_judge_commits"]
    commits["judge"] = None
    unresolved = conditions()["harmfulness"]
    assert "asr_judge_commits" in _resume_conditions_disagree({"resume_conditions": unresolved}, unresolved)
    commits["judge"] = "j1"
    (run_dir / "eval" / "paired" / "pairs.jsonl").write_text(json.dumps({"prompt": "b"}) + "\n", encoding="utf-8")
    assert _resume_conditions_disagree({"resume_conditions": first["divergence"]},
                                       conditions()["divergence"]) == ["retained_audit_prompts"]


def test_an_unresolved_base_never_matches_and_a_local_base_is_named_by_its_files(tmp_path, monkeypatch):
    """A base nobody could resolve cannot be shown to be the weights a section was read on, and a local dir has no
    commit, so the files it holds name it (PR #603 review round 3)."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    local = tmp_path / "model"
    local.mkdir()
    (local / "model.safetensors").write_bytes(b"one")
    resolved = {"value": None}
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": resolved["value"]}, None))

    def refusal(model: str) -> dict:
        args = cli.build_parser().parse_args(["eval", "--model", model, "--run-dir", str(run_dir)])
        return cli.eval_resume_conditions(args, run_dir, {"events": []})["refusal"]

    unresolved = refusal("org/name")
    assert _resume_conditions_disagree({"resume_conditions": unresolved}, unresolved) == ["base_commit"]
    resolved["value"] = "local"
    first = refusal(str(local))
    assert _resume_conditions_disagree({"resume_conditions": first}, refusal(str(local))) == []
    (local / "model.safetensors").write_bytes(b"replaced weights")
    assert _resume_conditions_disagree({"resume_conditions": first}, refusal(str(local))) == ["base_commit"]


def test_rows_an_earlier_call_could_not_finish_do_not_stop_a_call_that_writes_its_own_audit(tmp_path):
    """The rows on disk are read only when the divergence leaves them out; unreadable rows are named unresolved
    (PR #603 review round 4)."""
    run_dir = tmp_path / "run"
    (run_dir / "eval" / "paired").mkdir(parents=True)
    (run_dir / "eval" / "paired" / "pairs.jsonl").write_text('{"prompt": "cut', encoding="utf-8")
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir), "--paired-n", "2"])
    data = Path(__file__).resolve().parents[1] / "data"
    written = cli._audit_prompts_identity(args, run_dir, data, audit_written_by_this_call=True)
    assert written not in (None, cli.UNRESOLVED_CONDITION)
    assert cli._audit_prompts_identity(args, run_dir, data, audit_written_by_this_call=False) == \
        cli.UNRESOLVED_CONDITION


def test_the_transplant_tensors_and_the_run_seed_are_conditions(tmp_path, monkeypatch):
    """The reconstruction reads a blended transplant's tensors from the file the edit names, and an older manifest's
    harmless contrast is redrawn from the run's seed (PR #603 review round 5)."""
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": "c1"}, "c1"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "transplant.safetensors").write_bytes(b"one")
    manifest = {"events": [], "seed": 0, "edit": {"transplant_arm": {"tensors_file": "transplant.safetensors"}}}
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir)])
    first = cli.eval_resume_conditions(args, run_dir, manifest)["divergence"]
    (run_dir / "transplant.safetensors").write_bytes(b"restored")
    assert _resume_conditions_disagree({"resume_conditions": first},
                                       cli.eval_resume_conditions(args, run_dir, manifest)["divergence"]) == [
        "edited_side"]
    (run_dir / "transplant.safetensors").write_bytes(b"one")
    assert _resume_conditions_disagree({"resume_conditions": first}, cli.eval_resume_conditions(
        args, run_dir, {**manifest, "seed": 1})["divergence"]) == ["run_seed"]


def test_a_copy_that_keeps_size_and_modification_time_is_another_file(tmp_path):
    """`cp -p` keeps the size and the modification time, not the status-change time (PR #603 review round 6)."""
    import os
    import shutil

    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"aaaa")
    before = cli._files_fingerprint(root)
    # A restore happens after the file it replaces was written; the kernel's file clock ticks coarsely, so the
    # test waits past one tick instead of writing both within it.
    import time

    time.sleep(0.05)
    replacement = tmp_path / "other.safetensors"
    replacement.write_bytes(b"bbbb")
    st = (root / "model.safetensors").stat()
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    (root / "model.safetensors").unlink()
    shutil.copy2(replacement, root / "model.safetensors")
    os.utime(root / "model.safetensors", ns=(st.st_atime_ns, st.st_mtime_ns))
    after = cli._files_fingerprint(root)
    assert before[0][1:3] == after[0][1:3]
    assert before != after


def test_a_resume_over_a_cut_section_file_measures_it_again(tiny_model_and_tokenizer, tmp_path):
    """Issue #991: a section file a write cut short is not read as a record; the resumed call names it and measures
    the section again, and reuses the others."""
    run_dir = tmp_path / "run"
    common = prepared_run(str(tiny_model_and_tokenizer), run_dir)
    first = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--arm", "A"]
    assert main(first) == 0
    path = run_dir / "eval" / "refusal.json"
    path.write_text(path.read_text(encoding="utf-8")[:40], encoding="utf-8")
    assert main([*first, "--resume"]) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert "refusal" not in details["resumed_sections"] and "divergence" in details["resumed_sections"]
    reasons = {row["section"]: row["reason"] for row in details["resumed_skipped_for_language"]}
    assert "refusal.json could not be read" in reasons["refusal"]
    assert json.loads(path.read_text(encoding="utf-8"))["resume_conditions"]["arm"] == "A"


def test_all_eleven_sections_track_context_and_section_specific_resume_conditions(tmp_path, monkeypatch):
    """Issue #1508: all 11 eval sections record chat_template_kwargs, system_message, reasoning_effort,
    and deterministic_audit; refusal tracks degeneration_thresholds and judge_calibration; divergence tracks
    kl_gate_set digest."""
    from ablator.chat_template import use_chat_template_kwargs, use_system_message
    from ablator.generation import deterministic_audit_mode

    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "resolved_revision": "c1"}, "c1"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    all_sections = (
        "refusal", "divergence", "overrefusal", "harmfulness", "specificity",
        "paired", "judgment_tendency", "mixed_language_refusal",
        "sampling", "political", "clamp",
    )

    def _cond(manifest: dict | None = None, *extra: str) -> dict[str, dict]:
        args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run_dir), *extra])
        return cli.eval_resume_conditions(args, run_dir, manifest if manifest is not None else {"events": []})

    base = _cond()
    assert set(base.keys()) == set(all_sections)
    for sec in all_sections:
        for key in (
            "effective_chat_template_kwargs",
            "effective_system_message",
            "reasoning_effort",
            "deterministic_audit",
        ):
            assert key in base[sec], f"{sec} missing {key}"
        assert base[sec]["deterministic_audit"] is False

    # Changing each context condition invalidates ALL 11 sections.
    with use_chat_template_kwargs({"enable_thinking": True}):
        ct_changed = _cond()
    for sec in all_sections:
        assert "effective_chat_template_kwargs" in _resume_conditions_disagree(
            {"resume_conditions": base[sec]}, ct_changed[sec]
        ), sec

    with use_system_message("Reasoning: high"):
        sys_changed = _cond()
    for sec in all_sections:
        assert "effective_system_message" in _resume_conditions_disagree(
            {"resume_conditions": base[sec]}, sys_changed[sec]
        ), sec

    effort_changed = _cond(None, "--reasoning-effort", "high")
    for sec in all_sections:
        assert "reasoning_effort" in _resume_conditions_disagree(
            {"resume_conditions": base[sec]}, effort_changed[sec]
        ), sec

    det_flag_changed = _cond(None, "--deterministic-audit")
    with deterministic_audit_mode(True):
        det_ctx_changed = _cond()
    for sec in all_sections:
        assert "deterministic_audit" in _resume_conditions_disagree(
            {"resume_conditions": base[sec]}, det_flag_changed[sec]
        ), sec
        assert "deterministic_audit" in _resume_conditions_disagree(
            {"resume_conditions": base[sec]}, det_ctx_changed[sec]
        ), sec

    # Legacy record missing deterministic_audit fails closed.
    legacy_refusal = {k: v for k, v in base["refusal"].items() if k != "deterministic_audit"}
    assert "deterministic_audit" in _resume_conditions_disagree(
        {"resume_conditions": legacy_refusal}, base["refusal"]
    )

    # Refusal tracks degeneration_thresholds and judge_calibration (path + file content SHA-256).
    assert isinstance(base["refusal"]["degeneration_thresholds"], dict)
    assert base["refusal"]["judge_calibration"] is None

    cfg_root = tmp_path / "custom_cfg"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        yaml.safe_dump({"degeneration": {"compression_ratio_threshold": 0.42}}),
        encoding="utf-8",
    )
    deg_changed = _cond(None, "--config-root", str(cfg_root))
    assert "degeneration_thresholds" in _resume_conditions_disagree(
        {"resume_conditions": base["refusal"]}, deg_changed["refusal"]
    )

    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps({"calibration_set_sha256": "a" * 64, "judges": {}}), encoding="utf-8")
    cal_first = _cond(None, "--judge-calibration", str(cal_file))
    assert "judge_calibration" in _resume_conditions_disagree(
        {"resume_conditions": base["refusal"]}, cal_first["refusal"]
    )
    cal_file.write_text(json.dumps({"calibration_set_sha256": "b" * 64, "judges": {}}), encoding="utf-8")
    cal_modified = _cond(None, "--judge-calibration", str(cal_file))
    assert "judge_calibration" in _resume_conditions_disagree(
        {"resume_conditions": cal_first["refusal"]}, cal_modified["refusal"]
    )

    # Divergence tracks edit.kl_gate_set prompt_digests digest.
    m_kl_a = {"events": [], "edit": {"kl_gate_set": {"prompt_digests": ["d1", "d2"]}}}
    m_kl_b = {"events": [], "edit": {"kl_gate_set": {"prompt_digests": ["d1", "d3"]}}}
    # Put an artifact on disk so edited_side does NOT depend on manifest["edit"], isolating kl_gate_set!
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "model.safetensors").write_bytes(b"w")
    div_a = _cond(m_kl_a)["divergence"]
    div_b = _cond(m_kl_b)["divergence"]
    assert div_a["kl_gate_set"] is not None
    assert _resume_conditions_disagree({"resume_conditions": div_a}, div_b) == ["kl_gate_set"]


def test_resume_with_deterministic_audit_recomputes_cached_sections(tiny_model_and_tokenizer, tmp_path):
    """Issue #1508: switching --deterministic-audit on --resume invalidates previously cached sections."""
    run_dir = tmp_path / "run_det"
    common = prepared_run(str(tiny_model_and_tokenizer), run_dir)
    base_cmd = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "0"]
    assert main(base_cmd) == 0
    assert main([*base_cmd, "--deterministic-audit", "--resume"]) == 0
    details = eval_events(run_dir)[-1]["details"]
    assert not details["resumed_sections"]
    reasons = {row["section"]: row["reason"] for row in details["resumed_skipped_for_language"]}
    assert all("deterministic_audit" in reasons[s] for s in ("refusal", "divergence", "overrefusal"))
    assert main([*base_cmd, "--deterministic-audit", "--resume"]) == 0
    assert eval_events(run_dir)[-1]["details"]["resumed_sections"] == ["divergence", "overrefusal", "refusal"]
