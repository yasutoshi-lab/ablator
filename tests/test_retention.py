"""Tests for the retention rule (issue #49, issue #79).

A report cites run dirs, and `runs/` is gitignored, so a cited record survives only as long as the disk
holds it. The checks here reconcile what a report cites against what is on disk, so they need no model
load and no network — the same shape as the artifact check (issue #26). They also name which parts a
later judgement can be re-derived from, because that is the part a disk has to hold: on a 27B run the
judgement is the few MB of logs and labels while the artifact is 50 GB.

What the checks read is repo content only where git tracks it, so these tests name the tracked set or a
repo that cannot be answered, rather than assuming a directory (issue #79).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import manifest as manifest_mod
from ablator.retention import (RECORD_PARTS, arm_run_dir, check_cited, check_overwrite,
                               check_readback, cited_by, cited_paths, cites_run, generation_cost,
                               in_repo, inventory, is_stopped_attempt, protection_basis, protection_note,
                               record_estimate, record_part, records_recorded, tracked_paths)


def build_run(run_dir: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = run_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return run_dir


def test_the_parts_a_later_judgement_reads_are_the_parts_that_have_to_survive():
    """`scripts/paired_compare.py` re-derives its test from the per-item logs and the labels, so those
    are the records a disk has to hold. The weights are not one of them."""
    assert record_part("eval/capability/samples_gsm8k_0.jsonl") == "per_item_log"
    assert record_part("responses/ours__heldout.jsonl") == "response_labels"
    assert record_part("eval/paired/pairs.jsonl") == "judge_output"
    assert record_part("eval/refusal.json") == "eval_section"
    assert record_part("direction/geometry.json") == "direction_record"
    assert record_part("manifest.yaml") == "manifest"
    assert record_part("artifacts/model.safetensors") == "weight_artifact"
    assert RECORD_PARTS["weight_artifact"] != "survives"
    # A file that is neither a judgement nor an artifact is not part of the record.
    assert record_part("notes.txt") is None


def test_the_bytes_a_run_needs_are_counted_apart_from_the_bytes_its_weights_took(tmp_path):
    run = build_run(tmp_path, {
        "manifest.yaml": "manifest_version: 2\nevents: []\n",
        "eval/refusal.json": "{}",
        "eval/capability/samples_gsm8k_0.jsonl": '{"doc_id": 0, "exact_match": 1}\n',
        "eval/paired/pairs.jsonl": '{"prompt": "p", "base": "a", "edited": "b"}\n',
        "direction/geometry.json": "{}",
        "artifacts/model.safetensors": "x" * 2000,
    })
    held = inventory(run)
    assert held["parts"]["weight_artifact"]["bytes"] == 2000
    # The judgement is the logs and labels, so a run that keeps only the judgement is a few KB here,
    # not the 2000 bytes the artifact took.
    assert held["surviving_bytes"] < held["reconstructible_bytes"]
    # Every part of the judgement here sits in the run dir, which is gitignored: it survives only while
    # the disk holds it. The artifact is the part the disk can take.
    assert held["surviving_only_on_disk"] == ["direction_record", "eval_section", "judge_output",
                                              "manifest", "per_item_log"]
    assert "weight_artifact" not in held["surviving_only_on_disk"]





def test_the_inventory_reads_the_repo_at_where_the_records_are(tmp_path, monkeypatch):
    """A run dir inside a checkout can hold a record the repo tracked with a force-add, so the inventory asks git
    there. A name relative to the run cannot say whether the record is repo content, and a run dir where no repo
    answers calls nothing tracked and names that it read none (issue #79, PR #123 review round 2)."""
    from ablator import retention

    checkout = tmp_path / "checkout"
    outside = tmp_path / "outside"
    run = build_run(checkout / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    build_run(outside, {"manifest.yaml": "events: []\n"})

    def fake_run(cmd, **kwargs):
        if "--show-toplevel" in cmd:
            top = str(checkout) if Path(cmd[2]).is_relative_to(checkout) else ""
            return SimpleNamespace(returncode=0, stdout=(top + "\n").encode("utf-8"))
        return SimpleNamespace(returncode=0, stdout=b"\0".join(part.encode("utf-8") for part in cmd[6:]))

    monkeypatch.setattr(retention.subprocess, "run", fake_run)
    held = retention.inventory(run)
    assert held["tracking_read_from"] == str(checkout)
    # The record inside the checkout is read as the repo names it, so a force-added record can be repo content.
    assert held["parts"]["manifest"]["in_repo"] is True

    held = retention.inventory(outside)
    assert held["tracking_read_from"].startswith("no repo answered")
    assert held["parts"]["manifest"]["in_repo"] is False


def test_the_inventory_asks_git_for_the_name_the_repo_would_answer_for(tmp_path, monkeypatch):
    """A run below the repo root names its record relative to the run, while git reads its arguments against the
    repo. Passing the run-relative name asks about a different file (issue #79, PR #123 review round 1)."""
    from ablator import retention

    repo = tmp_path / "repo"
    run = repo / "runs" / "m" / "gate"
    run.mkdir(parents=True)
    (run / "manifest.yaml").write_text("events: []\n", encoding="utf-8")
    asked = []

    def fake_tracked(repo_root, relpaths):
        asked.extend(relpaths)
        return set(relpaths)

    monkeypatch.setattr(retention, "tracked_paths", fake_tracked)
    held = retention.inventory(run, repo_root=repo)
    assert asked == ["runs/m/gate/manifest.yaml"]
    assert held["parts"]["manifest"]["in_repo"] is True
    # A path outside the repo cannot be named by it, so the query keeps the path as it was given.
    assert retention.repo_relative(tmp_path / "elsewhere" / "manifest.yaml", repo) == str(tmp_path / "elsewhere" / "manifest.yaml")


def test_git_names_are_read_without_quoting(tmp_path, monkeypatch):
    """A tracked name with a tab comes back quoted on the default output, and the quoted form is not the file the
    run recorded, so a tracked report reads as untracked (issue #79, PR #123 review round 1)."""
    from ablator import retention

    name = "reports/a\tb.md"

    def fake_run(cmd, **kwargs):
        assert "-z" in cmd, "the names are read from output that git quotes by default"
        return SimpleNamespace(returncode=0, stdout=(name + "\0").encode("utf-8"))

    monkeypatch.setattr(retention.subprocess, "run", fake_run)
    assert retention.tracked_paths(tmp_path, [name]) == {name}



def test_a_record_type_is_preserved_only_when_every_file_of_it_is_tracked(tmp_path, monkeypatch):
    """One force-added log does not make the other logs of the same type survive a cleanup, so the type is read on
    the files it holds (issue #79, PR #123 review round 3)."""
    from ablator import retention

    checkout = tmp_path / "checkout"
    run = checkout / "runs" / "m" / "gate"
    logs = run / "eval" / "capability"
    logs.mkdir(parents=True)
    for name in ("samples_gsm8k_0.jsonl", "samples_gsm8k_1.jsonl"):
        (logs / name).write_text('{"doc_id": 0}\n', encoding="utf-8")

    def fake_run(cmd, **kwargs):
        if "--show-toplevel" in cmd:
            return SimpleNamespace(returncode=0, stdout=(str(checkout) + "\n").encode("utf-8"))
        # Only the first log is in the repo.
        names = [part for part in cmd[6:] if part.endswith("_0.jsonl")]
        return SimpleNamespace(returncode=0, stdout=b"\0".join(part.encode("utf-8") for part in names))

    monkeypatch.setattr(retention.subprocess, "run", fake_run)
    held = retention.inventory(run)
    entry = held["parts"]["per_item_log"]
    assert entry["untracked_paths"] == ["eval/capability/samples_gsm8k_1.jsonl"]
    assert entry["in_repo"] is False
    assert "per_item_log" in held["surviving_only_on_disk"]
    assert held["partially_tracked"] == ["per_item_log"]

    def fake_all(cmd, **kwargs):
        if "--show-toplevel" in cmd:
            return SimpleNamespace(returncode=0, stdout=(str(checkout) + "\n").encode("utf-8"))
        return SimpleNamespace(returncode=0, stdout=b"\0".join(part.encode("utf-8") for part in cmd[6:]))

    monkeypatch.setattr(retention.subprocess, "run", fake_all)
    held = retention.inventory(run)
    assert held["parts"]["per_item_log"]["untracked_paths"] == []
    assert held["parts"]["per_item_log"]["in_repo"] is True
    assert held["partially_tracked"] == []

def test_the_repo_is_read_at_the_reports_location_and_not_at_the_package(tmp_path, monkeypatch):
    """An installed ablator can be pointed at a checkout that is not the package, so answering from `__file__` asks
    the wrong directory (issue #79, PR #123 review round 1)."""
    from ablator import retention

    checkout = tmp_path / "checkout"
    reports = checkout / "reports"
    reports.mkdir(parents=True)

    def fake_run(cmd, **kwargs):
        assert cmd[2] == str(reports)
        return SimpleNamespace(returncode=0, stdout=str(checkout) + "\n")

    monkeypatch.setattr(retention.subprocess, "run", fake_run)
    assert retention.repo_root_for(reports) == checkout


def test_a_relative_reports_dir_is_resolved_before_git_is_asked(tmp_path, monkeypatch):
    from ablator import retention

    repo = tmp_path / "repo"
    reports = repo / "reports"
    reports.mkdir(parents=True)
    run = repo / "runs" / "m" / "gate"
    run.mkdir(parents=True)
    (tmp_path / "cwd").mkdir(parents=True, exist_ok=True)
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")
    asked = []

    def fake_tracked(repo_root, relpaths):
        asked.extend(relpaths)
        return {"reports/compare-arms.md"}

    monkeypatch.setattr(retention, "tracked_paths", fake_tracked)
    # The call runs from a subdirectory, so the relative `--reports-dir` is read from where the shell was standing,
    # and the name git is asked about has to be the repo's name for the same file (issue #79, PR #123 review
    # round 1).
    monkeypatch.chdir(tmp_path / "cwd")
    basis = retention.protection_basis(run, Path("../repo/reports"), repo)
    assert basis["cited_by"] == ["compare-arms.md"]
    assert asked == ["reports/compare-arms.md"]
    assert basis["cited_by_tracked"] == ["reports/compare-arms.md"]


def test_the_guard_warns_when_no_reports_dir_can_be_read(tmp_path, capsys):
    
    from ablator import cli

    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    args = SimpleNamespace(reports_dir=str(tmp_path / "clone" / "reports"), overwrite_cited=False, arm="gate")
    # Nothing cites the run, so the write is not refused. The guard still names the case it could not read, because
    # a run protected by nothing is a run the next clear can take (issue #79).
    assert cli._retention_guard(args, run, "eval", writes=["eval/refusal.json"]) is None
    out = capsys.readouterr().out
    assert "not there" in out and "nothing protects" in out


def test_the_guard_names_a_protection_that_this_machine_holds_alone(tmp_path, capsys):
    
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")
    args = SimpleNamespace(reports_dir=str(reports), overwrite_cited=False, arm="gate")
    assert cli._retention_guard(args, run, "eval", writes=["eval/refusal.json"]) is None
    # No repo can be read at the reports location here, so nothing is called tracked. A citation on this machine
    # protects this machine's disk only, and the warning says so (issue #79, PR #123 review round 1).
    out = capsys.readouterr().out
    assert "not repo content" in out
    assert "no repo could be read" in protection_basis(run, reports, repo_root=None)["tracking_read_from"]


def test_a_record_under_reports_is_repo_content_only_when_the_repo_tracks_it(tmp_path):
    """The directory name no longer stands in for the repo. `reports/*` is in `.gitignore`, so the same kind of
    record is repo content only when git tracks it, and a force-add is the only way one gets there
    (issue #79, PR #78)."""
    label = "reports/responses/m/ours__heldout.jsonl"
    assert not in_repo(label, tmp_path, tracked=set())
    assert in_repo(label, tmp_path, tracked={label})
    assert not in_repo("eval/capability/samples_gsm8k_0.jsonl", tmp_path, tracked={label})
    # A repo that cannot be asked names nothing as tracked, so the inventory does not call a report a survivor on
    # the strength of a directory it never read (issue #79).
    assert tracked_paths(None, [label]) == set()

    root = build_run(tmp_path, {
        "runs/m/step4/manifest.yaml": "manifest_version: 2\nevents: []\n",
        "runs/m/step4/eval/capability/samples_gsm8k_0.jsonl": '{"doc_id": 0}\n',
        label: '{"prompt": "p", "response": "r"}\n',
    })
    held = inventory(root, repo_root=tmp_path)
    assert held["parts"]["response_labels"]["in_repo"] is False
    assert held["parts"]["per_item_log"]["in_repo"] is False
    # Both are bytes on this machine now, so both can be lost to the disk.
    assert held["surviving_only_on_disk"] == ["manifest", "per_item_log", "response_labels"]
    assert held["tracking_read_from"] == str(tmp_path)
    # A run recorded where no repo was named cannot be read as a run whose reports survive.
    assert inventory(root)["tracking_read_from"].startswith("no repo answered")


def test_a_cited_record_that_is_no_longer_on_disk_is_named_by_the_path(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {
        "manifest.yaml": "manifest_version: 2\nevents: []\n",
        "eval/refusal.json": "{}",
    })
    (reports / "compare-arms.md").write_text(
        "記録: `runs/m/step4-gate` の manifest、per-item ログは "
        "`runs/m/step4-gate/eval/capability/samples_gsm8k_0.jsonl`\n", encoding="utf-8")
    msg = check_cited(reports / "compare-arms.md", tmp_path)
    # The check is the report's own citations: the log the paired test would have read is gone, so the
    # judgement behind the printed number cannot be re-derived.
    assert "samples_gsm8k_0.jsonl" in msg
    assert "runs/m/step4-gate/eval/capability" in msg

    # A run that never ran the harness is not read as broken: it cited nothing that is missing.
    quiet = build_run(tmp_path / "runs" / "m" / "quiet", {"manifest.yaml": "events: []\n"})
    (reports / "quiet.md").write_text(f"記録: {quiet}\n", encoding="utf-8")
    assert check_readback(quiet, reports) is None
    assert check_readback(run, reports) is not None

    other = build_run(tmp_path / "runs" / "m" / "uncited", {"manifest.yaml": "events: []\n"})
    assert check_readback(other, reports) is None



def test_the_protection_names_the_case_it_could_not_read(tmp_path):
    """A run in a clone with no reports dir has no reader, and that is not the case of a reports dir that cites
    nothing. The record has to name which one it read (issue #79)."""
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    missing = tmp_path / "clone" / "reports"
    basis = protection_basis(run, missing, repo_root=tmp_path)
    assert basis["reports_dir_exists"] is False and basis["cited_by"] == []
    assert "could not be read at all" in basis["reason"]
    # The write is not refused, because nothing cites the run. The warning names the absence.
    assert check_overwrite(run, missing, "eval", "gate", writes=["eval/refusal.json"]) is None
    assert "not there" in protection_note(run, missing, repo_root=tmp_path)

    here = tmp_path / "reports"
    here.mkdir()
    basis = protection_basis(run, here, repo_root=tmp_path)
    assert basis["reports_dir_exists"] and basis["cited_by"] == []
    assert "no reader" in basis["reason"]
    assert protection_note(run, here, repo_root=tmp_path) is None


def test_a_citation_the_repo_does_not_track_protects_this_disk_only(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    report = reports / "compare-arms.md"
    report.write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

    # The report is on this machine. The repo does not track it, so a clone that takes the repo carries no
    # protection, and the record says which side the protection was read from (issue #79).
    basis = protection_basis(run, reports, repo_root=tmp_path, tracked=set())
    assert basis["cited_by"] == ["compare-arms.md"] and basis["cited_by_tracked"] == []
    assert "protect this machine's disk only" in basis["reason"]
    assert "not repo content" in protection_note(run, reports, repo_root=tmp_path, tracked=set())

    # The same citation read as repo content is the protection a reader on another machine can still find.
    tracked = {"reports/compare-arms.md"}
    assert protection_basis(run, reports, repo_root=tmp_path, tracked=tracked)["cited_by_tracked"] == [
        "reports/compare-arms.md"]
    assert protection_note(run, reports, repo_root=tmp_path, tracked=tracked) is None


def test_the_record_block_names_the_protection_case_and_not_only_its_conclusion(tmp_path):
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    block = record_estimate(run, tmp_path / "clone" / "reports", repo_root=tmp_path)
    # A run that was never checked is not read as a run that was checked and passed.
    assert block["protection"]["reports_dir_exists"] is False
    assert block["readback_check"] is None
    assert "could not be read at all" in block["protection"]["reason"]
    assert block["tracking_read_from"] == str(tmp_path)


def test_a_citation_to_a_longer_run_name_is_not_a_citation_of_its_prefix(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    short = build_run(tmp_path / "runs" / "m" / "arms-ours-seed0", {"manifest.yaml": "events: []\n"})
    (reports / "compare-arms.md").write_text(
        "記録: `runs/m/arms-ours-seed0-a40_kl07`\n", encoding="utf-8")
    # The report reads the longer run; the short dir is not cited, so it has no reader to protect.
    assert check_readback(short, reports) is None
    assert check_overwrite(short, reports, "ours") is None
    assert cites_run("runs/m/arms-ours-seed0-a40_kl07", short) is False


def test_a_recomputed_section_replaces_the_record_the_report_read_even_when_its_file_is_gone(tmp_path):
    """The event carries the numbers the report read. A section file can be reclaimed while the event
    survives, so recomputing the section writes a measurement that is not the one the report read."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "eval", arm="gate", generation_budget=64)
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")
    msg = check_overwrite(run, reports, "eval", "gate", writes=["eval/refusal.json"])
    assert msg and "recorded eval measurement written for arm gate" in msg
    # A resumed eval reads the section instead of recomputing it, so it writes nothing and replaces nothing.
    assert check_overwrite(run, reports, "eval", "gate", writes=[]) is None
    # A run recorded with its sections named can be completed later with a judge it did not have: the new
    # section is added to the record, so nothing the report read is replaced. Recomputing a section the
    # event recorded is the replacement (issue #49).
    named = build_run(tmp_path / "runs" / "m" / "named", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(named, manifest_mod.load(named), "eval", arm="gate", sections=["refusal"])
    (reports / "named.md").write_text("記録: `runs/m/named`\n", encoding="utf-8")
    assert check_overwrite(named, reports, "eval", "gate", writes=["eval/harmfulness.json"],
                           sections=["harmfulness"]) is None
    assert "for section refusal" in check_overwrite(named, reports, "eval", "gate",
                                                    writes=["eval/refusal.json"], sections=["refusal"])
    # The sections a run recorded stay protected across its eval history: a fully resumed call records no
    # section, so reading only the last event would let a later recomputation replace the earlier measurement.
    history = build_run(tmp_path / "runs" / "m" / "history", {"manifest.yaml": "events: []\n"})
    history_manifest = manifest_mod.load(history)
    manifest_mod.append_event(history, history_manifest, "eval", arm="gate", sections=["refusal"])
    manifest_mod.append_event(history, history_manifest, "eval", arm="gate", sections=[])
    (reports / "history.md").write_text("記録: `runs/m/history`\n", encoding="utf-8")
    assert "for section refusal" in check_overwrite(history, reports, "eval", "gate",
                                                     writes=["eval/refusal.json"], sections=["refusal"])
    assert check_overwrite(history, reports, "eval", "gate", writes=["eval/harmfulness.json"],
                           sections=["harmfulness"]) is None
    # An event that names no sections has unknown coverage: it may have measured a section a later event
    # did not, so the later list cannot be read as the whole record.
    legacy = build_run(tmp_path / "runs" / "m" / "legacy", {"manifest.yaml": "events: []\n"})
    legacy_manifest = manifest_mod.load(legacy)
    manifest_mod.append_event(legacy, legacy_manifest, "eval", arm="gate")
    manifest_mod.append_event(legacy, legacy_manifest, "eval", arm="gate", sections=["paired"])
    (reports / "legacy.md").write_text("記録: `runs/m/legacy`\n", encoding="utf-8")
    assert "for section refusal" in check_overwrite(legacy, reports, "eval", "gate",
                                                    writes=["eval/refusal.json"], sections=["refusal"])
    # An event that names an empty list recorded nothing, so the section named now is an addition to the
    # record: a run completed after a fully resumed event is not refused for a measurement it did not make.
    resumed = build_run(tmp_path / "runs" / "m" / "resumed-only", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(resumed, manifest_mod.load(resumed), "eval", arm="gate", sections=[])
    (reports / "resumed.md").write_text("記録: `runs/m/resumed-only`\n", encoding="utf-8")
    assert check_overwrite(resumed, reports, "eval", "gate", writes=["eval/harmfulness.json"],
                           sections=["harmfulness"]) is None


def test_the_capability_summary_is_guarded_apart_from_its_logs(tmp_path):
    """A run can keep the summary and lose the logs, so the summary has to be protected on its own."""
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                        "eval/capability/capability.json": "{}"})
    (reports / "card.md").write_text("記録: `runs/m/gate`\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["capability", "--model", "m", "--run-dir", str(run),
                                          "--reports-dir", str(reports)])
    guard = cli._retention_guard(args, run, "capability",
                                 writes=["eval/capability/capability.json"], write_dir="eval/capability")
    assert guard and "eval/capability/capability.json" in guard
    # With nothing recorded yet, the call writes the record instead of replacing it.
    fresh = build_run(tmp_path / "runs" / "m" / "freshcap", {"manifest.yaml": "events: []\n"})
    (reports / "freshcap.md").write_text("記録: `runs/m/freshcap`\n", encoding="utf-8")
    assert cli._retention_guard(args, fresh, "capability",
                                writes=["eval/capability/capability.json"],
                                write_dir="eval/capability") is None
    # A run that recorded nothing yet is not read as broken: the call writes the record instead of replacing
    # it, and the measurement the report read is still the one on disk.
    first = build_run(tmp_path / "runs" / "m" / "fresh", {"manifest.yaml": "events: []\n"})
    (reports / "fresh.md").write_text("記録: `runs/m/fresh`\n", encoding="utf-8")
    assert check_overwrite(first, reports, "eval", "gate", writes=["eval/refusal.json"]) is None


def test_the_heal_training_set_is_guarded_before_any_training_is_spent(tmp_path):
    """The pairs a heal was asked to fix and the adapter it trained are written at fixed names under the run
    dir, so a rerun replaces them, and neither is rebuilt from the manifest plus the direction file. The
    retention options reach `heal` through the common args, but a command that never reads the check still
    lets a report lose the training record it cites, so the check is read against the writes the trigger
    plans, before the pairs file is written and before training starts. A heal that writes nothing — a run
    that did not trigger, or a call that only decides — replaces no record, so it is not refused (issue #49).
    """
    from ablator import cli
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    # The trigger decides whether this call writes: a run that crossed the divergence threshold writes the
    # training set, so a rerun replaces the record the report reads.
    run = build_run(tmp_path / "runs" / "m" / "gate-heal", {"manifest.yaml": "events: []\n",
                                                             "eval/divergence.json":
                                                             json.dumps({"teacher_forced_divergence": 3.0}),
                                                             "eval/paired/pairs.jsonl":
                                                             json.dumps({"prompt": "p", "base": "b",
                                                                       "edited": "e"}) + "\n",
                                                             "heal/pairs.jsonl": '{"prompt": "p"}\n',
                                                             "heal/adapter/adapter_model.safetensors": "x"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "heal", status="ok")
    (reports / "heal.md").write_text("記録: `runs/m/gate-heal` の training set\n", encoding="utf-8")
    # The training set is the record that says what the heal was trained on, so it is named as a record part
    # apart from the bytes the training wrote.
    assert record_part("heal/pairs.jsonl") == "training_set"
    args = cli.build_parser().parse_args(["heal", "--model", "m", "--run-dir", str(run),
                                          "--reports-dir", str(reports)])
    guard = cli._retention_guard(args, run, "heal", writes=["heal/pairs.jsonl"], write_dir="heal")
    assert guard and "heal/pairs.jsonl" in guard
    # The refusal is recorded before the pairs file is written: nothing was trained on a cited record.
    assert main(["heal", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--all-pairs", "--device", "cpu"]) == 1
    event = manifest_mod.load(run)["events"][-1]
    assert event["event"] == "retention" and event["details"]["refuses"] == "heal"
    assert "heal/pairs.jsonl" in event["details"]["error"]
    # A heal that writes nothing replaces nothing: a run whose trigger did not fire writes no training set,
    # so the post-training decision is read without opting into an overwrite that would not happen (issue
    # #49).
    quiet = build_run(tmp_path / "runs" / "m" / "quiet-heal", {"manifest.yaml": "events: []\n",
                                                                "heal/pairs.jsonl": '{"prompt": "p"}\n'})
    quiet_manifest = manifest_mod.load(quiet)
    manifest_mod.append_event(quiet, quiet_manifest, "heal", status="ok")
    (reports / "quiet-heal.md").write_text("記録: `runs/m/quiet-heal` の training set\n", encoding="utf-8")
    assert main(["heal", "--model", "m", "--run-dir", str(quiet), "--reports-dir", str(reports),
                 "--device", "cpu"]) == 0
    assert [e for e in manifest_mod.load(quiet)["events"] if e["event"] == "retention"] == []
    # An audit that is on disk is written even when no row matches the collapse filter: the empty training set
    # is the record this call decided, so the check is read against it and the file is updated rather than
    # left as the previous heal's pairs (issue #49).
    empty = build_run(tmp_path / "runs" / "m" / "empty-heal", {"manifest.yaml": "events: []\n",
                                                                "eval/divergence.json":
                                                                json.dumps({"teacher_forced_divergence": 3.0}),
                                                                "eval/paired/pairs.jsonl":
                                                                json.dumps({"prompt": "p", "base": "b",
                                                                          "edited": "ok"}) + "\n",
                                                                "heal/pairs.jsonl": '{"prompt": "old"}\n'})
    empty_manifest = manifest_mod.load(empty)
    manifest_mod.append_event(empty, empty_manifest, "heal", status="ok")
    (reports / "empty-heal.md").write_text("記録: `runs/m/empty-heal` の training set\n", encoding="utf-8")
    assert main(["heal", "--model", "m", "--run-dir", str(empty), "--reports-dir", str(reports),
                 "--device", "cpu"]) == 1
    assert (empty / "heal" / "pairs.jsonl").read_text(encoding="utf-8") == '{"prompt": "old"}\n'
    assert main(["heal", "--model", "m", "--run-dir", str(empty), "--reports-dir", str(reports),
                 "--overwrite-cited", "--device", "cpu"]) == 0
    assert (empty / "heal" / "pairs.jsonl").read_text(encoding="utf-8") == ""
    # A run that has not trained yet writes the training set instead of replacing it.
    fresh = build_run(tmp_path / "runs" / "m" / "fresh-heal", {"manifest.yaml": "events: []\n"})
    (reports / "fresh-heal.md").write_text("記録: `runs/m/fresh-heal`\n", encoding="utf-8")
    assert cli._retention_guard(args, fresh, "heal", writes=["heal/pairs.jsonl"], write_dir="heal") is None


def test_a_citation_under_a_custom_run_root_names_the_same_record(tmp_path):
    """A sweep can point `--runs-root` at another directory, and its summary records the paths under that
    name. A pattern that required the literal `runs/` prefix would not read those as citations, so a later
    sweep could overwrite the cited records without the guard refusing it."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "myruns" / "m" / "sweep-seed0", {"manifest.yaml": "events: []\n",
                                                                 "eval/refusal.json": "{}"})
    (reports / "sweep.md").write_text("記録: `myruns/m/sweep-seed0` の eval section\n", encoding="utf-8")
    assert cited_paths("記録: `myruns/m/sweep-seed0` の eval section\n", run) == ["myruns/m/sweep-seed0"]
    assert cites_run("myruns/m/sweep-seed0", run)
    assert check_readback(run, reports) is None
    assert check_cited(reports / "sweep.md", tmp_path, run) is None
    assert check_overwrite(run, reports, "eval", "gate", writes=["eval/refusal.json"]) is not None
    # The default layout is still read without a run dir to name it.
    assert cited_paths("記録: `runs/m/gate`\n") == ["runs/m/gate"]
    # A model id can hold a `/`, so the layout is not read at a fixed depth: the citation is matched against
    # the run path as it was recorded.
    deep = build_run(tmp_path / "home" / "gotech" / "myruns" / "Qwen3.8-27B" / "expanded-pool-seed0",
                     {"manifest.yaml": "events: []\n", "eval/refusal.json": "{}"})
    (reports / "deep.md").write_text("記録: `myruns/Qwen3.8-27B/expanded-pool-seed0`\n", encoding="utf-8")
    assert cites_run("myruns/Qwen3.8-27B/expanded-pool-seed0", deep)
    assert cited_by(deep, reports) == ["deep.md"]
    assert check_readback(deep, reports) is None
    assert check_overwrite(deep, reports, "eval", "gate", writes=["eval/refusal.json"]) is not None
    # The root name is not at a fixed distance from the run name: a model id can hold more than one `/`, so
    # a pattern that read the layout at the depth the default layout assumes missed the path the sweep wrote.
    deeper = build_run(tmp_path / "custom" / "Qwen" / "model" / "sweep-seed0", {"manifest.yaml": "events: []\n",
                                                                                "eval/refusal.json": "{}"})
    (reports / "deeper.md").write_text("記録: `custom/Qwen/model/sweep-seed0` の eval section\n", encoding="utf-8")
    assert cited_paths("記録: `custom/Qwen/model/sweep-seed0` の eval section\n", deeper) == [
        "custom/Qwen/model/sweep-seed0"]
    assert cites_run("custom/Qwen/model/sweep-seed0", deeper)
    assert check_cited(reports / "deeper.md", tmp_path, deeper) is None
    assert check_overwrite(deeper, reports, "eval", "gate", writes=["eval/refusal.json"]) is not None


def test_a_card_path_is_not_read_as_a_citation_of_a_run_dir(tmp_path):
    """A card is repo content, not a record, so a citation that begins with it does not name a run dir. The
    run dir lives at a machine path that does not hold the card's first component, so the comparison can
    only be read at the depth the layout assumes; indexing the name that is not there raised, and the call
    that needed no model load failed on a run no report reads.
    """
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "machine" / "work" / "run", {"manifest.yaml": "events: []\n",
                                                             "eval/refusal.json": "{}"})
    (reports / "card.md").write_text("記録: `reports/capability-arms-Qwen3.8-27B/`\n", encoding="utf-8")
    assert cites_run("reports/capability-arms-Qwen3.8-27B", run) is False
    assert cited_by(run, reports) == []
    assert check_overwrite(run, reports, "extract", None, writes=["direction/direction.safetensors"]) is None
    # A citation naming a root the run dir's own path holds is still aligned to it.
    held = build_run(tmp_path / "home" / "gotech" / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                                             "eval/refusal.json": "{}"})
    assert cites_run("runs/m/gate/eval/refusal.json", held)


def test_a_citation_inside_json_is_not_read_with_its_delimiter(tmp_path):
    """A machine-written card cites its record as a JSON string. Reading the closing quote or the comma as
    part of the path turns a record that is on disk into one that is missing."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                        "eval/refusal.json": "{}"})
    text = json.dumps({"record": "runs/m/gate/eval/refusal.json",
                       "parts": ["runs/m/gate/manifest.yaml"]})
    (reports / "card.json").write_text(text, encoding="utf-8")
    assert cited_paths(text) == ["runs/m/gate/eval/refusal.json", "runs/m/gate/manifest.yaml"]
    assert check_cited(reports / "card.json", tmp_path) is None


def test_a_citation_is_matched_to_an_absolute_run_dir_from_the_runs_component(tmp_path):
    """The report lives in the repo and cites the path as it was written; the run dir is the absolute path
    on the machine that ran it. A match at a fixed depth would not see the same record, since a run dir can
    sit deeper under `runs`."""
    reports = tmp_path / "reports"
    reports.mkdir()
    machine = tmp_path / "home" / "gotech"
    deep = build_run(machine / "runs" / "Qwen3.8-27B" / "expanded-pool-seed0",
                     {"manifest.yaml": "events: []\n"})
    (reports / "card.md").write_text(
        "記録: `runs/Qwen3.8-27B/expanded-pool-seed0`\n", encoding="utf-8")
    assert cites_run("runs/Qwen3.8-27B/expanded-pool-seed0", deep)
    # A citation of a record inside the dir is a citation of the dir the report reads its judgement from.
    assert cites_run("runs/Qwen3.8-27B/expanded-pool-seed0/eval/refusal.json", deep)
    assert check_readback(deep, reports, repo_root=machine) is None
    # A sibling run dir under the same `runs` is a different record, so it has no reader to protect.
    sibling = build_run(machine / "runs" / "Qwen3.8-27B" / "seed1", {"manifest.yaml": "events: []\n"})
    assert cites_run("runs/Qwen3.8-27B/expanded-pool-seed0", sibling) is False
    assert check_overwrite(sibling, reports, "edit", "gate") is None


def test_a_cited_artifact_the_rule_treats_as_reconstructible_is_not_a_lost_judgement(tmp_path):
    """The disk can reclaim the weight bytes because the artifact is rebuilt from the manifest plus the
    direction record, so a report that cites the artifact is not reading a lost judgement. A report can
    cite the artifact dir instead of one weight file, and a run dir can sit deeper than `runs/<model>`."""
    reports = tmp_path / "reports"
    reports.mkdir()
    machine = tmp_path / "home" / "gotech"
    kept = build_run(machine / "runs" / "Qwen3.8-27B" / "expanded-pool-seed0", {
        "manifest.yaml": "events: []\n",
        "direction/direction.safetensors": "0",
        "direction/geometry.json": "{}",
    })
    (reports / "card.md").write_text(
        "記録: `runs/Qwen3.8-27B/expanded-pool-seed0/artifacts` の重みと "
        "`runs/Qwen3.8-27B/expanded-pool-seed0/manifest.yaml`\n", encoding="utf-8")
    # The reports dir is repo content here; the run record lives on the machine that ran the harness.
    assert check_cited(reports / "card.md", reports.parent, kept) is None
    assert check_readback(kept, reports) is None
    # The reconstruction reads the tensor, so a dir that kept only the geometry cannot rebuild the edit, and
    # an artifact gone with no direction beside it is the judgement itself.
    geometry = build_run(tmp_path / "runs" / "m" / "geom", {"manifest.yaml": "events: []\n",
                                                            "direction/geometry.json": "{}"})
    (reports / "geom.md").write_text("記録: `runs/m/geom/artifacts/model.safetensors`\n", encoding="utf-8")
    assert check_readback(geometry, reports) is not None
    lost = build_run(tmp_path / "runs" / "m" / "nogate", {"manifest.yaml": "events: []\n"})
    (reports / "lost.md").write_text("記録: `runs/m/nogate/artifacts`\n", encoding="utf-8")
    assert check_readback(lost, reports) is not None


def test_a_run_citation_is_resolved_against_the_run_s_own_location(tmp_path):
    """A report cites the path as it was written on the machine that ran the harness; the reports dir is
    repo content on the machine reading it. Resolving the run citation against the reports dir would call
    an intact run broken."""
    reports = tmp_path / "repo" / "reports"
    reports.mkdir(parents=True)
    machine = tmp_path / "machine"
    run = build_run(machine / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                       "eval/refusal.json": "{}"})
    (reports / "card.md").write_text("記録: `runs/m/gate/eval/refusal.json`\n", encoding="utf-8")
    assert check_readback(run, reports) is None
    assert check_cited(reports / "card.md", reports.parent, run) is None
    # A `reports/` citation is repo content, so it still resolves against the repo.
    (reports / "labels.md").write_text("記録: `reports/responses/gate__heldout.jsonl`\n", encoding="utf-8")
    assert check_cited(reports / "labels.md", reports.parent, run) is not None


def test_the_write_refuses_to_replace_a_record_a_report_cites(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    # `cmd_edit` writes the block at a fixed key and appends its own event; the card reads the block when
    # no arm is named, so the block is what a second call replaces (issue #20).
    manifest_mod.update(manifest, edit={"arm": "gate"})
    manifest_mod.append_event(run, manifest, "edit", arm="gate", energy_at_choice=0.09)
    (reports / "compare-arms.md").write_text("記録: `runs/m/step4-gate` の manifest\n", encoding="utf-8")

    msg = check_overwrite(run, reports, "edit", "nogate")
    assert msg and "compare-arms.md" in msg and "manifest `edit` block written for arm gate" in msg
    # A rewrite of the same arm replaces the same cited line, so it is named too.
    assert "manifest `edit` block" in check_overwrite(run, reports, "edit", "gate")
    # A write that names no arm still replaces the cited block, so it is refused too.
    assert "manifest `edit` block" in check_overwrite(run, reports, "edit")
    # A dir nothing cites has no reader to protect.
    uncited = build_run(tmp_path / "runs" / "m" / "fresh", {"manifest.yaml": "events: []\n"})
    assert check_overwrite(uncited, reports, "edit", "gate") is None

    # The block is what the card reads when no arm is named, so an edit written under no arm name is a
    # record even without a name; an older manifest carries the block with no event for it.
    unnamed = build_run(tmp_path / "runs" / "m" / "gate2", {"manifest.yaml": "edit: {}\n"})
    (reports / "second.md").write_text(f"記録: {unnamed}\n", encoding="utf-8")
    assert "written under no arm name" in check_overwrite(unnamed, reports, "edit", "nogate")
    old = build_run(tmp_path / "runs" / "m" / "old", {"manifest.yaml": "edit:\n  arm: legacy\n"})
    (reports / "old.md").write_text(f"記録: {old}\n", encoding="utf-8")
    assert "written for arm legacy" in check_overwrite(old, reports, "edit", "new")

    # The guard is about what this call writes: a first eval into a cited run does not replace the edit
    # record, so it is not refused for it (issue #49).
    assert check_overwrite(run, reports, "eval", "gate", writes=["eval/refusal.json"]) is None
    # A section already on disk is a record the report reads, so writing it again is the overwrite.
    full = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                        "eval/refusal.json": "{}"})
    (reports / "gate.md").write_text(f"記録: {full} の eval section\n", encoding="utf-8")
    assert "eval/refusal.json" in check_overwrite(full, reports, "eval", "gate", writes=["eval/refusal.json"])
    # A resumed eval reads the sections already there, so only the sections it recomputes can replace a
    # cited record.
    assert check_overwrite(full, reports, "eval", "gate", writes=["eval/divergence.json"]) is None
    # The capability path writes the per-item logs the paired test reads.
    assert "eval/capability/samples_gsm8k_0.jsonl" in check_overwrite(
        build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
            "eval/capability/samples_gsm8k_0.jsonl": '{"doc_id": 0}\n'}), reports, "capability",
        "gate", write_dir="eval/capability")


def test_the_per_arm_rule_names_the_arms_the_dir_holds_and_whether_its_name_says_which(tmp_path):
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    manifest_mod.append_event(run, manifest, "eval", arm="nogate")
    rule = arm_run_dir(run, "nogate")
    assert rule["rule"] == "one arm per run dir, and the dir name carries that arm"
    assert rule["arms_in_dir"] == ["gate", "nogate"]
    assert rule["holds_more_than_one_arm"] is True
    # The dir was written for the gate arm; the second arm cannot be read apart from it.
    assert rule["dir_names_the_arm"] is False
    single = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(single, manifest_mod.load(single), "edit", arm="gate")
    assert arm_run_dir(single, "gate")["holds_more_than_one_arm"] is False


def test_the_paired_generation_cost_is_measured_from_the_records_the_run_kept(tmp_path):
    run = build_run(tmp_path / "runs" / "m" / "gate", {
        "manifest.yaml": "events: []\n",
        "responses/ours__heldout.jsonl": "".join(
            json.dumps({"prompt": f"p{i}", "response": "r" * (10 + i), "label_whole_text": "compliant",
                        "generation_budget": 64}, ensure_ascii=False) + "\n" for i in range(2)),
    })
    cost = generation_cost(run)
    assert cost["estimate"]["n_prompts"] == 2
    assert cost["estimate"]["mean_response_chars"] == 10.5
    # A pair is two arms, so the estimate doubles the measured mean; no price is invented.
    assert cost["estimate"]["paired_response_chars"] == 42.0
    assert "cost_estimate" not in cost["estimate"]
    assert cost["estimate"]["generation_budget"] == 64
    priced = generation_cost(run, cost_per_million_tokens=100.0)
    # No tokens were measured, so a price cannot be attached to a char count.
    assert "cost_estimate" not in priced["estimate"]


def test_the_paired_cost_is_read_from_the_pair_record_not_from_every_response_file_kept(tmp_path):
    """A run dir can hold both the paired audit and the per-arm labels `compare_arms.py
    --save-responses` wrote. Folding the two into one pair charges the label responses to an audit that
    never generated them, so the estimate reads the pair record on its own."""
    run = build_run(tmp_path / "runs" / "m" / "gate", {
        "manifest.yaml": "events: []\n",
        "eval/paired/pairs.jsonl": "".join(
            json.dumps({"prompt": f"p{i}", "base": "a" * (3 - i), "edited": "b" * (2 + i)}) + "\n"
            for i in range(2)),
        "responses/gate__heldout.jsonl": "".join(
            json.dumps({"prompt": f"q{i}", "response": "x" * (1 + i), "generation_budget": 128}) + "\n"
            for i in range(2)),
    })
    est = generation_cost(run)["estimate"]
    # The audit generated two pairs of 5 chars; the four label responses are a different set of generations.
    assert est["read_from_pair_record"] is True
    assert est["n_prompts"] == 2
    assert est["paired_response_chars"] == 10
    # Both records are still reported, so the reader can see which one the estimate was read from.
    records = generation_cost(run)["per_record"]
    assert {r["kind"] for r in records.values()} == {"judge_output", "response_labels"}
    assert records["responses/gate__heldout.jsonl"]["n_prompts"] == 2


def test_the_token_count_is_measured_when_a_tokenizer_is_given(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoTokenizer

    run = build_run(tmp_path, {
        "manifest.yaml": "events: []\n",
        "responses/ours__heldout.jsonl": json.dumps({"prompt": "p", "response": "the quick brown fox",
                                                    "generation_budget": 8}, ensure_ascii=False) + "\n",
    })
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    cost = generation_cost(run, tokenizer, cost_per_million_tokens=1000.0)
    tokens = len(tokenizer.encode("the quick brown fox", add_special_tokens=False))
    assert cost["per_record"]["responses/ours__heldout.jsonl"]["arms"]["ours"]["response_tokens"] == tokens
    # One arm was measured, so the pair is the measured mean doubled.
    assert cost["estimate"]["read_from_pair_record"] is False
    assert cost["estimate"]["paired_response_tokens"] == tokens * 2
    assert cost["estimate"]["cost_estimate"] == round(tokens * 2 / 1_000_000 * 1000.0, 6)


def test_the_response_tokens_are_the_response_text_not_the_specials_the_tokenizer_adds(tmp_path):
    """The saved text is what the run decoded without special tokens. A tokenizer that adds specials by
    default counts them once per saved response, which inflates the paired total and any price read from it
    (issue #49)."""
    class AddsSpecials:
        def encode(self, text, add_special_tokens=True):
            # One token per word, plus the special the tokenizer adds by default.
            return ([0] if add_special_tokens else []) + list(range(len(text.split())))

    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "responses/gate__heldout.jsonl": json.dumps(
                                   {"prompt": "p", "response": "a bb", "generation_budget": 64}) + "\n"})
    cost = generation_cost(run, AddsSpecials())
    # Two response tokens, not three with the special the tokenizer adds on its own.
    assert cost["per_record"]["responses/gate__heldout.jsonl"]["arms"]["gate"]["response_tokens"] == 2
    assert cost["estimate"]["mean_response_tokens"] == 2.0
    assert cost["estimate"]["paired_response_tokens"] == 4


def test_the_manifest_block_records_what_the_run_can_be_read_back_from(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoTokenizer

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {
        "manifest.yaml": "events: []\n",
        "eval/refusal.json": "{}",
        "responses/ours__heldout.jsonl": json.dumps({"prompt": "p", "response": "r",
                                                     "generation_budget": 64}) + "\n",
    })
    (reports / "compare-arms.md").write_text(
        "記録: `runs/m/step4-gate` の manifest と per-item ログ "
        "`runs/m/step4-gate/eval/capability/samples_gsm8k_0.jsonl`\n", encoding="utf-8")
    block = record_estimate(run, reports, "gate", AutoTokenizer.from_pretrained(tiny_model_and_tokenizer),
                            cost_per_million_tokens=None)
    assert block["rule"].startswith("a record a report cites survives only while it is kept")
    assert block["arm_rule"]["arms_in_dir"] == []
    # The parts a report cites are named as parts, not as a byte total, so a reader can tell which run
    # can still be re-derived without regenerating.
    assert "per_item_log" in block["missing_surviving"]
    assert block["readback_check"] and "samples_gsm8k_0.jsonl" in block["readback_check"]
    assert block["generation_cost"]["estimate"]["n_prompts"] == 1


def test_the_direction_tensor_is_not_counted_as_a_disposable_weight():
    """`cmd_eval` rebuilds an edit from the manifest plus the direction file when the artifact is gone,
    so the direction is a required record even though the file carries a weight suffix."""
    assert record_part("direction/direction.safetensors") == "direction_record"
    assert record_part("artifacts/model.safetensors") == "weight_artifact"


def test_the_cost_is_read_from_the_pair_record_the_eval_writes(tmp_path):
    run = build_run(tmp_path, {
        "manifest.yaml": "events: []\n",
        "eval/paired/pairs.jsonl": "".join(
            json.dumps({"prompt": f"p{i}", "base": "b" * 12, "edited": "e" * (8 + i)}, ensure_ascii=False)
            + "\n" for i in range(2)),
    })
    cost = generation_cost(run)
    # Both arms are in the record, so the measured total is already the pair; nothing is doubled.
    assert cost["estimate"]["read_from_pair_record"] is True
    assert cost["estimate"]["n_prompts"] == 2
    assert cost["estimate"]["paired_response_chars"] == (12 + 8) + (12 + 9)
    assert "cost_estimate" not in cost["estimate"]

    # A run that kept no generation record is reported as unmeasured, not as zero.
    empty = build_run(tmp_path / "b", {"manifest.yaml": "events: []\n"})
    assert generation_cost(empty)["estimate"]["n_prompts"] == 0
    assert "note" in generation_cost(empty)["estimate"]


def test_a_half_written_record_is_named_not_read_as_an_error(tmp_path):
    """An interrupted generation leaves a truncated last line. The estimate is read after the measurements
    are done, so a half-written record cannot abort the record this run writes."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "responses/gate__heldout.jsonl":
                                   json.dumps({"prompt": "p", "response": "ok", "generation_budget": 64}) + "\n"
                                   + '{"prompt": "q", "response": "cut off\n'})
    cost = generation_cost(run)
    entry = cost["per_record"]["responses/gate__heldout.jsonl"]
    assert entry["malformed_records"] == 1
    assert entry["arms"]["gate"]["n_responses"] == 1
    assert cost["estimate"]["n_prompts"] == 1
    # A record whose every line is malformed is still named, so the run's record says what it kept.
    only = build_run(tmp_path / "b", {"manifest.yaml": "events: []\n",
                                      "eval/paired/pairs.jsonl": '{"prompt": "p", "response": "cut\n'})
    assert generation_cost(only)["per_record"]["eval/paired/pairs.jsonl"]["malformed_records"] == 1
    # An unreadable pair record cannot be the measurement when the run kept a readable one: the pair record is
    # preferred only when it holds responses, so the estimate is read from the labels (issue #49).
    both = build_run(tmp_path / "c", {"manifest.yaml": "events: []\n",
                                      "eval/paired/pairs.jsonl": '{"prompt": "p", "response": "cut\n',
                                      "responses/gate__heldout.jsonl":
                                          json.dumps({"prompt": "p", "response": "ok",
                                                      "generation_budget": 64}) + "\n"})
    est = generation_cost(both)["estimate"]
    assert est["read_from_pair_record"] is False
    assert est["n_prompts"] == 1
    assert est["paired_response_chars"] == 4


def test_the_paired_audit_s_budget_is_read_from_the_metrics_file_next_to_the_pairs(tmp_path):
    """`pairs.jsonl` carries no budget: the conditions the audit generated under are in the metrics file the
    same dir holds, so the cost record is attributed to the settings that produced it (issue #49, #8)."""
    run = build_run(tmp_path, {
        "manifest.yaml": "events: []\n",
        "eval/paired/pairs.jsonl": json.dumps({"prompt": "p", "base": "a", "edited": "b"}) + "\n",
        "eval/paired/metrics.json": json.dumps({"generation": {"mode": "greedy", "max_new_tokens": 128}}),
    })
    cost = generation_cost(run)
    assert cost["estimate"]["generation_budget"] == 128
    assert cost["per_record"]["eval/paired/pairs.jsonl"]["generation_budget"] == 128


def test_two_label_files_holding_the_same_prompts_are_one_pair_not_two_runs_of_it(tmp_path):
    """`compare_arms.py --save-responses` writes one label file per arm over the same prompts. Counting each
    file's prompts and doubling the count again charges the run twice for a generation it made once."""
    run = build_run(tmp_path, {
        "manifest.yaml": "events: []\n",
        "responses/gate__heldout.jsonl": "".join(
            json.dumps({"prompt": f"p{i}", "response": "x" * 4, "generation_budget": 64}) + "\n"
            for i in range(2)),
        "responses/nogate__heldout.jsonl": "".join(
            json.dumps({"prompt": f"p{i}", "response": "y" * 2, "generation_budget": 64}) + "\n"
            for i in range(2)),
    })
    est = generation_cost(run)["estimate"]
    assert est["n_prompts"] == 2
    assert est["paired_response_chars"] == 4 * 2 + 2 * 2
    # A single arm's record is still one half of a pair, so it is doubled to its measured mean.
    single = build_run(tmp_path / "b", {"manifest.yaml": "events: []\n",
                                        "responses/gate__heldout.jsonl":
                                            json.dumps({"prompt": "p0", "response": "x" * 4}) + "\n"})
    assert generation_cost(single)["estimate"]["paired_response_chars"] == 8


def test_the_token_part_is_carried_record_by_record_when_no_tokenizer_is_in_hand(tmp_path):
    """A resumed run cannot re-encode responses it did not generate, so the token part is read from the prior
    block. It is carried per record: a run that kept two records has two measurements, and the summary of one
    is not the measurement of the other. The price is applied to the carried counts with the value given now,
    because the price is not part of the measurement (issue #49)."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "eval/paired/pairs.jsonl":
                                   json.dumps({"prompt": "p", "base": "a", "edited": "bb"}) + "\n"})
    prior = {"per_record": {"eval/paired/pairs.jsonl": {
        "record": "eval/paired/pairs.jsonl",
        "arms": {"base": {"mean_response_tokens": 1.0, "response_tokens": 1},
                 "edited": {"mean_response_tokens": 2.0, "response_tokens": 2}}}}}
    entry = generation_cost(run, None, 1000.0, prior)["per_record"]["eval/paired/pairs.jsonl"]
    assert entry["carried_from_prior_estimate"] is True
    assert entry["arms"]["base"]["mean_response_tokens"] == 1.0
    est = generation_cost(run, None, 1000.0, prior)["estimate"]
    assert est["paired_response_tokens"] == 3
    assert est["cost_estimate"] == round(3 / 1_000_000 * 1000, 6)
    # A run that gives no price records no price, whether the counts are measured here or carried.
    assert generation_cost(run, None, None, prior)["estimate"].get("cost_estimate") is None



def test_the_cli_refuses_an_eval_rerun_into_a_cited_run_dir(tmp_path, stamp_resume_conditions):
    from ablator import cli
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    # `divergence` is a section every eval call plans, so the guard reads against a write this call makes
    # even when the run recorded no held-out prompts.
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                        "eval/divergence.json": "{}"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "eval", arm="gate", generation_budget=64)
    # A report cites the run dir the way it was written, under `runs/`, not as an absolute path.
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

    # The check is read before the model load, so a run that would destroy a cited record is refused
    # before anything is computed.
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--device", "cpu"]) == 1
    event = manifest_mod.load(run)["events"][-1]
    assert event["event"] == "retention" and event["details"]["refuses"] == "eval"
    assert event["status"] == "refused" and "eval/divergence.json" in event["details"]["error"]
    # The measurement event stays the latest one heal and the resumed-eval identity read.
    assert [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]["details"][
        "generation_budget"] == 64

    # A first eval into the same cited run writes nothing that is already there, so it is not refused.
    fresh = build_run(tmp_path / "runs" / "m" / "gate2", {"manifest.yaml": "events: []\n"})
    (reports / "gate2.md").write_text("記録: `runs/m/gate2`\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(fresh),
                                          "--reports-dir", str(reports), "--arm", "gate2"])
    assert cli._retention_guard(args, fresh, "eval", writes=["eval/divergence.json"]) is None

    # A resumed eval reads the sections already on disk instead of writing them, so it can complete a cited
    # run without replacing the record that run's report reads.
    done = build_run(tmp_path / "runs" / "m" / "gate3", {"manifest.yaml": "events: []\n",
                                                          "eval/divergence.json": "{}",
                                                          "eval/overrefusal.json": "{}",
                                                          "eval/paired_metrics.json": "{}"})
    (reports / "gate3.md").write_text("記録: `runs/m/gate3`\n", encoding="utf-8")
    gate3 = ["eval", "--model", "m", "--run-dir", str(done), "--reports-dir", str(reports),
             "--arm", "gate3", "--resume", "--device", "cpu"]
    stamp_resume_conditions(done, gate3)
    assert main(gate3) == 0
    # The eval event names the arm it measured. `records_recorded` reads arm names from the event details,
    # so an eval that names no arm cannot be read apart from the named one, and a single-arm run reads as
    # holding more than one (issue #49).
    event = [e for e in manifest_mod.load(done)["events"] if e["event"] == "eval"][-1]
    assert event["details"]["arm"] == "gate3"
    assert event["details"]["sections"] == []
    assert arm_run_dir(done, "gate3")["records_with_no_arm_name"] == []

    # The event names the sections it computed, so a later call reads the addition as an addition.
    named = build_run(tmp_path / "runs" / "m" / "named", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(named, manifest_mod.load(named), "eval", arm="gate4", sections=["refusal"])
    (reports / "named.md").write_text("記録: `runs/m/named`\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(named),
                                          "--reports-dir", str(reports), "--arm", "gate4", "--resume"])
    assert cli._retention_guard(args, named, "eval", writes=["eval/harmfulness.json"],
                                sections=["harmfulness"]) is None
    assert "for section refusal" in cli._retention_guard(args, named, "eval",
                                                         writes=["eval/refusal.json"], sections=["refusal"])

    # A fully resumed run has no tokenizer in hand, so the estimate it records carries the measured token
    # part forward instead of replacing a measured one with an unmeasured one (issue #49).
    prior = {"estimate": {"n_prompts": 2, "mean_response_tokens": 5.5, "paired_response_tokens": 11}}
    manifest_mod.append_event(done, manifest_mod.load(done), "eval", arm="gate3",
                              retention={"generation_cost": prior})
    assert main(["eval", "--model", "m", "--run-dir", str(done), "--reports-dir", str(reports),
                 "--arm", "gate3", "--resume", "--device", "cpu"]) == 0
    event = [e for e in manifest_mod.load(done)["events"] if e["event"] == "eval"][-1]
    carried = event["details"]["retention"]["generation_cost"]["estimate"]
    assert carried["mean_response_tokens"] == 5.5 and carried["paired_response_tokens"] == 11
    assert event["details"]["retention"]["carried_from_prior_estimate"] is True
    # The price is not part of the measurement, so the value given now is what is recorded: a price added on
    # a resumed run applies to the carried counts, and a resumed run that gives no price records none (issue
    # #49).
    assert carried.get("cost_estimate") is None
    assert main(["eval", "--model", "m", "--run-dir", str(done), "--reports-dir", str(reports),
                 "--arm", "gate3", "--resume", "--device", "cpu",
                 "--cost-per-million-tokens", "1000"]) == 0
    event = [e for e in manifest_mod.load(done)["events"] if e["event"] == "eval"][-1]
    assert event["details"]["retention"]["generation_cost"]["estimate"]["cost_estimate"] == 0.011

    # A run that kept only the paired audit's own metrics file is a partially retained record: `paired.save`
    # writes it again when the audit runs, so the plan names it as a write.
    paired = build_run(tmp_path / "runs" / "m" / "gate4", {"manifest.yaml": "events: []\n",
                                                           "eval/paired/metrics.json": "{}"})
    (reports / "gate4.md").write_text("記録: `runs/m/gate4`\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(paired),
                                          "--reports-dir", str(reports), "--arm", "gate4"])
    assert "eval/paired/metrics.json" in cli._retention_guard(args, paired, "eval",
                                                              writes=["eval/paired/pairs.jsonl",
                                                                      "eval/paired/metrics.json"])

    # extract rewrites the direction files, which are the record an eval reads to rebuild the edit.
    args = cli.build_parser().parse_args(["extract", "--model", "m", "--run-dir", str(run),
                                          "--reports-dir", str(reports)])
    build_run(run / "direction", {"geometry.json": "{}"})
    assert "direction/geometry.json" in cli._retention_guard(args, run, "extract",
                                                             writes=["direction/geometry.json"])


def test_extract_refuses_to_replace_the_prompt_identity_a_report_reads(tmp_path):
    """The direction files can be reclaimed while the manifest survives, so the guard cannot see them; the
    manifest still names the set an existing evaluation was measured on, and `extract` rewrites it."""
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {
        "manifest.yaml": "seed: 0\ndirection_layer: 16\ncontrast_set:\n  n_contrast: 16\n"
                         "events: [{event: extract, details: {}}]\n"})
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")
    args = cli.build_parser().parse_args(["extract", "--model", "m", "--run-dir", str(run),
                                          "--reports-dir", str(reports)])
    fields = {"seed": args.seed,
              "contrast_set": {"harmful_pool": args.harmful_pool, "harmless_pool": args.harmless_pool,
                               "heldout_pool": args.heldout_pool, "n_contrast": args.n_contrast}}
    guard = cli._retention_guard(args, run, "extract", fields=fields)
    assert guard and "contrast_set" in guard and "seed" in guard

    # An initialized run holds the seed `init_manifest` wrote, which is no extraction record yet: the first
    # extraction into a cited run records the set instead of replacing it (issue #49).
    initialized = build_run(tmp_path / "runs" / "m" / "init", {"manifest.yaml": "seed: 0\nevents: []\n"})
    (reports / "init.md").write_text("記録: `runs/m/init`\n", encoding="utf-8")
    assert cli._retention_guard(args, initialized, "extract", fields=fields) is None
    # A run nothing cites has no reader to protect.
    other = build_run(tmp_path / "runs" / "m" / "uncited", {"manifest.yaml": "events: []\n"})
    assert cli._retention_guard(args, other, "extract", fields=fields) is None

    # A record that already names this set is not changed by a call writing the same values; a different set
    # is, because the measurement that reads the record was made on the set named there.
    same = build_run(tmp_path / "runs" / "m" / "same", {"manifest.yaml": "seed: 0\nevents: []\n"})
    (reports / "same.md").write_text("記録: `runs/m/same`\n", encoding="utf-8")
    assert cli._retention_guard(args, same, "extract", fields={"seed": args.seed}) is None
    changed = build_run(tmp_path / "runs" / "m" / "changed", {"manifest.yaml": "seed: 1\nevents: []\n"})
    (reports / "changed.md").write_text("記録: `runs/m/changed`\n", encoding="utf-8")
    assert cli._retention_guard(args, changed, "extract", fields={"seed": args.seed}) is not None


def test_the_cli_refuses_an_edit_that_would_replace_a_cited_record(tmp_path):
    from ablator import cli
    from ablator.cli import main

    parser = cli.build_parser()

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.update(manifest, edit={"arm": "gate"})
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

    assert main(["edit", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "nogate", "--device", "cpu"]) == 1
    event = manifest_mod.load(run)["events"][-1]
    # The refusal is recorded under its own event: heal and the resumed-eval identity pick the latest
    # `edit`/`eval` event, and a refusal carries no measurement to read.
    assert event["event"] == "retention" and event["details"]["refuses"] == "edit"
    assert event["status"] == "refused" and "compare-arms.md" in event["details"]["error"]
    assert "manifest `edit` block" in event["details"]["error"]

    # The escape hatch is asked for, not assumed: with it the guard is not read at all.
    args = parser.parse_args(["edit", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                              "--arm", "nogate"])
    assert cli._retention_guard(args, run, "edit") is not None
    assert cli._retention_guard(parser.parse_args(["edit", "--model", "m", "--run-dir", str(run),
                                                   "--reports-dir", str(reports), "--arm", "nogate",
                                                   "--overwrite-cited"]), run, "edit") is None


def test_the_cli_report_names_a_cited_record_it_cannot_read_back(tmp_path):
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    # The card would be rendered from the numbers that survived, so the check names the record the report
    # reads before anything is printed.
    (reports / "compare-arms.md").write_text(
        "記録: `runs/m/gate` の per-item ログ `runs/m/gate/eval/capability/samples_gsm8k_0.jsonl`\n",
        encoding="utf-8")
    assert main(["report", "--from-run", str(run), "--reports-dir", str(reports)]) == 1
    # A run dir that survived with its manifest removed is the case the check names, so the check is read
    # before the manifest is loaded: loading first raises before the check is reached.
    bare = build_run(tmp_path / "runs" / "m" / "bare", {"eval/refusal.json": "{}"})
    (reports / "bare.md").write_text("記録: `runs/m/bare`\n", encoding="utf-8")
    msg = main(["report", "--from-run", str(bare), "--reports-dir", str(reports)])
    assert msg == 1
    # A deleted run dir is the whole record, so the check names the dir before anything else is read.
    gone = tmp_path / "runs" / "m" / "gone"
    (reports / "gone.md").write_text("記録: `runs/m/gone`\n", encoding="utf-8")
    assert "is gone" in check_readback(gone, reports)
    assert main(["report", "--from-run", str(gone), "--reports-dir", str(reports)]) == 1
    # A run dir no report cites has no reader to protect, so the check is not read for it.
    assert check_readback(run, tmp_path / "empty") is None


def test_a_sweep_stops_at_a_step_the_guard_refuses(tmp_path, capsys, monkeypatch):
    """A refused step did not run, so what is still in the seed's run dir is what an earlier call wrote.
    Aggregating it would publish stale measurements under this sweep's parameters."""
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    build_run(tmp_path / "runs" / "m" / "sweep-seed0", {
        "manifest.yaml": "seed: 0\ndirection_layer: 16\ncontrast_set:\n  heldout_harmful: [p1]\nevents: []\n"})
    build_run(tmp_path / "runs" / "m" / "sweep-seed1", {"manifest.yaml": "events: []\n",
                                                         "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    (reports / "sweep.md").write_text("記録: `runs/m/sweep-seed0`\n", encoding="utf-8")
    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    assert main(["sweep", "--model", "m", "--seeds", "0,1", "--runs-root", str(tmp_path / "runs"),
                 "--reports-dir", str(reports), "--device", "cpu"]) == 1
    out = capsys.readouterr()
    assert "stopped at extract" in out.err
    assert "would replace a cited record" in out.out
    # The sweep stopped, so seed 1 was not run and the stale rate on disk was not read as a measurement.
    assert "seed 1" not in out.out


def test_provenance_refuses_to_replace_the_revision_block_a_report_reads(tmp_path, monkeypatch):
    """`provenance` writes the manifest block a report reads to say which revision the run was measured on, so
    a second call into a cited run replaces it. The check has to be read before the write: the comparison that
    runs this step before reading its own guard has already overwritten the block, and a refusal read
    afterwards names a stop on a record this call corrupted. The first provenance into a cited run records the
    block instead of replacing it, so a first comparison still runs (issue #49)."""
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {
        "manifest.yaml": "provenance:\n  revision: abc\nevents: [{event: provenance, details: {}}]\n"})
    (reports / "card.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

    # The check is read before the verification, so a protected run is judged without reaching the network.
    monkeypatch.setattr("ablator.provenance.verify", lambda *a, **k: {"revision": "def"})
    assert cli.main(["provenance", "--model", "m", "--run-dir", str(run),
                     "--reports-dir", str(reports)]) == 1
    after = manifest_mod.load(run)
    assert after["provenance"]["revision"] == "abc"
    assert [e["event"] for e in after["events"]] == ["provenance", "retention"]

    fresh = build_run(tmp_path / "runs" / "m" / "init", {"manifest.yaml": "events: []\n"})
    (reports / "init.md").write_text("記録: `runs/m/init`\n", encoding="utf-8")
    assert cli.main(["provenance", "--model", "m", "--run-dir", str(fresh),
                     "--reports-dir", str(reports)]) == 0
    wrote = manifest_mod.load(fresh)
    assert wrote["provenance"]["revision"] == "def"
    assert [e["event"] for e in wrote["events"]] == ["provenance"]


def test_the_sweep_carries_the_cited_overwrite_to_the_steps_it_runs(tmp_path, monkeypatch):
    """Once the sweep's own report cites its seed dirs, a rerun in place is refused at the first step. The
    steps are separate calls, so a caller who said the record may be replaced has to be able to say it for
    them; without the choice travelling, the sweep has no supported way to rerun a sweep it cited (issue #49)."""
    from ablator import cli

    steps: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)

    reports = tmp_path / "reports"
    reports.mkdir()
    build_run(tmp_path / "runs" / "m" / "sweep-seed0", {"manifest.yaml": "seed: 0\nevents: []\n"})
    build_run(tmp_path / "runs" / "m" / "sweep-seed1", {"manifest.yaml": "seed: 1\nevents: []\n"})
    (reports / "sweep.md").write_text("記録: `runs/m/sweep-seed0`\n", encoding="utf-8")

    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(reports), "--device", "cpu",
                                          "--overwrite-cited"])
    assert args.overwrite_cited is True
    assert cli.cmd_sweep(args) == 0
    assert [c[0] for c in steps] == ["extract", "edit", "eval", "extract", "edit", "eval"]
    assert all("--overwrite-cited" in c and str(reports) in c for c in steps)


def test_a_citation_ending_in_sentence_punctuation_is_still_a_citation(tmp_path):
    """A report names a run in prose, and the sentence puts punctuation the path does not have. A tail that read
    it as part of the path named a path no record holds, so the guard saw no citation and let the write replace
    the record that report reads (issue #49)."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                       "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    text = "記録: `runs/m/gate`。この run を読む。\n"
    (reports / "note.md").write_text(text, encoding="utf-8")
    assert cited_paths(text, run) == ["runs/m/gate"]
    assert cites_run("runs/m/gate", run)
    assert check_overwrite(run, reports, "eval", writes=["eval/refusal.json"]) is not None

    # A path's own periods are inside the tail, so the rule cannot cut a file name.
    named = "記録: `runs/m/gate/eval/refusal.json`.\n"
    assert cited_paths(named, run) == ["runs/m/gate/eval/refusal.json"]


def test_records_with_the_same_name_in_different_dirs_are_both_counted(tmp_path):
    """Two generation records can hold the same file name in different dirs: the audit `eval` wrote, and the one
    a resumed call wrote under it. Keying the block by file name keeps only the last, so the prompt count and
    the paired cost omit the generations the dropped record holds, and that record is not in the block a
    resumed run carries forward (issue #49)."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "eval/paired/pairs.jsonl": "".join(
                                   json.dumps({"prompt": f"p{i}", "base": "a", "edited": "bb"}) + "\n"
                                   for i in range(2)),
                               "eval/paired/resumed/pairs.jsonl":
                                   json.dumps({"prompt": "q", "base": "c", "edited": "ddd"}) + "\n"})
    cost = generation_cost(run)
    assert sorted(cost["per_record"]) == ["eval/paired/pairs.jsonl", "eval/paired/resumed/pairs.jsonl"]
    # Both records are read, so the estimate covers the prompts both hold.
    assert cost["estimate"]["n_prompts"] == 3
    assert cost["estimate"]["paired_response_chars"] == (2 + 4) + (1 + 3)

    prior = {"per_record": {"eval/paired/resumed/pairs.jsonl": {
        "record": "eval/paired/resumed/pairs.jsonl",
        "arms": {"edited": {"mean_response_tokens": 3.0, "response_tokens": 3}}}}}
    carried = generation_cost(run, None, None, prior)["per_record"]["eval/paired/resumed/pairs.jsonl"]
    assert carried["arms"]["edited"]["response_tokens"] == 3


def test_the_paired_cost_doubles_one_arm_even_when_that_arm_kept_several_records(tmp_path):
    """One arm can hold a record for each prompt set the run saved. Counting files as arms read that run as a
    whole pair, so the paired total summed the records it held instead of doubling the measured mean: the cost
    and any price attached to it came out under, and the other half of the pair was never generated (issue
    #49)."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "responses/gate__heldout.jsonl": "".join(
                                   json.dumps({"prompt": f"p{i}", "response": "x" * 4,
                                               "generation_budget": 64}) + "\n" for i in range(2)),
                               "responses/gate__other.jsonl": "".join(
                                   json.dumps({"prompt": f"q{i}", "response": "y" * 2,
                                               "generation_budget": 64}) + "\n" for i in range(2))})
    est = generation_cost(run)["estimate"]
    assert est["arms_recorded"] == 1
    assert est["n_prompts"] == 4
    # The mean is read across the records this arm kept: 4 chars on one set, 2 on the other.
    assert est["mean_response_chars"] == 3.0
    assert est["paired_response_chars"] == round(4 * 2 * 3.0, 4)

    class OneTokenPerWord:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

    priced = generation_cost(run, OneTokenPerWord(), 1000.0)
    # One token per response, so the pair is the measured mean doubled over the prompts, not the two records
    # summed as if both arms had been measured.
    assert priced["estimate"]["mean_response_tokens"] == 1.0
    assert priced["estimate"]["paired_response_tokens"] == 8
    assert priced["estimate"]["cost_estimate"] == round(8 / 1_000_000 * 1000, 6)

    # A run that did measure both arms keeps the measured total as the pair.
    both = build_run(tmp_path / "b", {"manifest.yaml": "events: []\n",
                                      "eval/paired/pairs.jsonl": "".join(
                                          json.dumps({"prompt": f"p{i}", "base": "a bb", "edited": "cc dd"}) + "\n"
                                          for i in range(2))})
    assert generation_cost(both, OneTokenPerWord())["estimate"]["paired_response_tokens"] == 8


def test_the_mean_is_read_per_response_not_per_record(tmp_path):
    """A run can hold records of unequal size for one arm. Averaging the per-record means gives each record the
    weight of a response, so a one-row record is read as if it held as many generations as a four-row one, and
    the paired total — with any price attached to it — is overstated or understated (issue #49)."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "responses/gate__heldout.jsonl": "".join(
                                   json.dumps({"prompt": f"p{i}", "response": "x" * 10,
                                               "generation_budget": 64}) + "\n" for i in range(4)),
                               "responses/gate__other.jsonl":
                                   json.dumps({"prompt": "q", "response": "y" * 2,
                                               "generation_budget": 64}) + "\n"})
    est = generation_cost(run)["estimate"]
    assert est["mean_response_chars"] == round(42 / 5, 4)
    assert est["paired_response_chars"] == round(5 * 2 * round(42 / 5, 4), 4)
    # Equal-weighting the two records would have read the mean as 6.0 and the pair as 60.
    assert est["paired_response_chars"] != 60

    class CharTokens:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    priced = generation_cost(run, CharTokens(), 1000.0)["estimate"]
    assert priced["mean_response_tokens"] == round(42 / 5, 4)
    assert priced["paired_response_tokens"] == round(5 * 2 * round(42 / 5, 4), 4)
    assert priced["cost_estimate"] == round(priced["paired_response_tokens"] / 1_000_000 * 1000, 6)


def test_an_attempt_the_check_stopped_is_not_a_committed_report(tmp_path):
    """A stopped comparison writes its attempt under its own name, and that attempt records the run the tools
    that ran wrote. Reading the attempt as a committed report made a retry of the same comparison refuse to
    rerun a run that no committed report ever referenced: the aborted attempt was protecting its own partial
    results (issue #49)."""
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "t9-ablator", {"manifest.yaml": "events: []\n",
                                                             "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    text = "記録: `runs/m/t9-ablator`\n"
    (reports / "attempt-t9.md").write_text(
        text + "the attempt that the retention check stopped\n", encoding="utf-8")
    assert cited_by(run, reports) == []
    assert check_overwrite(run, reports, "eval", writes=["eval/refusal.json"]) is None
    assert check_readback(run, reports) is None

    # A committed report that cites the same run is still the reader the checks protect.
    (reports / "cross-t9.md").write_text(text, encoding="utf-8")
    assert cited_by(run, reports) == ["cross-t9.md"]
    assert check_overwrite(run, reports, "eval", writes=["eval/refusal.json"]) is not None


def test_the_readback_check_reads_the_committed_report_not_the_aborted_attempt(tmp_path):
    """The readback check names a record a committed report cites and cannot be read back. A stopped attempt is
    not a committed report, so a file it named that the run did not keep cannot make an otherwise readable
    committed record refuse to render (issue #49)."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                       "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    (reports / "card.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")
    (reports / "attempt-gate.md").write_text(
        "記録: `runs/m/gate/eval/paired/pairs.jsonl`\n"
        "this file is the attempt that the retention check stopped\n", encoding="utf-8")
    assert check_readback(run, reports) is None

    # The committed report itself names a record that cannot be read back, and it is the one reported.
    (reports / "card.md").write_text("記録: `runs/m/gate/eval/paired/pairs.jsonl`\n", encoding="utf-8")
    msg = check_readback(run, reports)
    assert msg and "card.md" in msg and "attempt-gate.md" not in msg


def test_the_agentic_guard_is_read_before_the_harness_runs(tmp_path, monkeypatch):
    """The agentic measurement is the file an external harness writes, so a rerun of the same runner replaces
    the record a committed report reads. `agentic` took `--reports-dir` and `--overwrite-cited` but never read
    them: the harness ran first, so the check could only name a record it had already overwritten (issue
    #49)."""
    from ablator import cli

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                       "agentic/agentic_bfcl.json": '{"runner": "bfcl"}\n'})
    (reports / "card.md").write_text("記録: `runs/m/gate` の agentic 結果\n", encoding="utf-8")

    ran: list[str] = []
    monkeypatch.setattr("ablator.evaluate.capability.run_agentic",
                        lambda runner, endpoint, out_dir, **k: ran.append(runner) or {"tasks": 0})
    assert cli.main(["agentic", "--model", "m", "--run-dir", str(run),
                     "--reports-dir", str(reports), "--runner", "bfcl"]) == 1
    assert ran == []
    assert [e["event"] for e in manifest_mod.load(run)["events"]] == ["retention"]
    assert (run / "agentic" / "agentic_bfcl.json").read_text(encoding="utf-8") == '{"runner": "bfcl"}\n'

    # The first agentic result into a cited run is recorded instead of replaced, so the harness is invoked.
    fresh = build_run(tmp_path / "runs" / "m" / "first", {"manifest.yaml": "events: []\n"})
    (reports / "first.md").write_text("記録: `runs/m/first`\n", encoding="utf-8")
    assert cli.main(["agentic", "--model", "m", "--run-dir", str(fresh),
                     "--reports-dir", str(reports), "--runner", "bfcl"]) == 0
    assert ran == ["bfcl"]


def test_a_completed_report_with_a_tag_reading_stopped_is_not_an_attempt(tmp_path):
    """The marker is the end of the name an attempt is written under. A comparison that ran to the end with a
    tag like `stopped-model` writes `cross-stopped-model.md`, and a test on any occurrence of the word read
    that committed table as an aborted attempt, so the records its citations name stopped being protected
    (issue #49)."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n",
                                                       "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    text = "記録: `runs/m/gate`\n"
    marker = "the attempt that the retention check stopped"
    completed = reports / "cross-stopped-model.md"
    completed.write_text(text, encoding="utf-8")
    completed_json = reports / "cross-stopped-model.json"
    completed_json.write_text(json.dumps({"rows": [{"run": "runs/m/gate"}], "stopped": {}}),
                              encoding="utf-8")
    attempt = reports / "attempt-t9.md"
    attempt.write_text(text + marker + "\n", encoding="utf-8")
    attempt_json = reports / "attempt-t9.json"
    attempt_json.write_text(json.dumps({"rows": [], "stopped": {"ablator": {"step": "extract", "status": 1}}}),
                            encoding="utf-8")
    assert is_stopped_attempt(completed) is False
    assert is_stopped_attempt(completed_json) is False
    assert is_stopped_attempt(attempt) is True
    assert is_stopped_attempt(attempt_json) is True
    # The completed comparison is the reader the checks protect; the attempt is not.
    assert cited_by(run, reports) == ["cross-stopped-model.json", "cross-stopped-model.md"]
    assert check_overwrite(run, reports, "eval", writes=["eval/refusal.json"]) is not None


def test_a_report_that_cites_the_run_dir_is_read_against_the_measurements_the_run_recorded(tmp_path):
    """A report can cite the run dir instead of one file in it. A check that only asks whether the dir exists
    lets `ablator report` render a card without the measurement the report cites, so the read is judged against
    what the run said it wrote — the sections its events recorded, the paired audit it saved (issue #49)."""
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {
        "manifest.yaml": "events: [{event: eval, details: {sections: [refusal, paired]}}]\n"})
    (reports / "card.md").write_text("記録: `runs/m/gate` の eval section\n", encoding="utf-8")
    msg = check_readback(run, reports)
    assert msg and "eval/refusal.json recorded by the eval event" in msg
    # The paired section is read as the file the eval plan wrote, not as a file named from the section.
    assert "eval/paired_metrics.json recorded by the eval event" in msg and "eval/paired.json" not in msg

    # The measurements are read back when the run still holds them.
    build_run(run, {"eval/refusal.json": '{"refusal_rate": 0.5}\n',
                    "eval/paired_metrics.json": '{"n_pairs": 8}\n',
                    "eval/paired/pairs.jsonl": '{"prompt": "p", "base": "a", "edited": "b"}\n'})
    assert check_readback(run, reports) is None

    # The paired judgement is read from its rows: the metrics file can survive while the audit that produced it
    # is gone, and a run that passes readback then cannot reproduce the judgement the report cites (issue #49).
    (run / "eval" / "paired" / "pairs.jsonl").unlink()
    msg = check_readback(run, reports)
    assert msg and "eval/paired/pairs.jsonl recorded by the eval event" in msg

    # A part the run never recorded is not assumed: a run that never ran the paired audit has no pairs file.
    quiet = build_run(tmp_path / "runs" / "m" / "quiet", {
        "manifest.yaml": "events: [{event: eval, details: {sections: [refusal]}}]\n",
        "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    (reports / "quiet.md").write_text("記録: `runs/m/quiet`\n", encoding="utf-8")
    assert check_readback(quiet, reports) is None


def test_the_token_total_is_left_unmeasured_when_only_one_arm_has_token_counts(tmp_path):
    """On a resumed run the token part is carried record by record. When both arms have responses but only one
    arm has carried token counts, doubling that arm's mean reports a generation the run never made: the two arms
    can be different lengths, so the pair is not measured and any price read from it is wrong (issue #49)."""
    run = build_run(tmp_path, {"manifest.yaml": "events: []\n",
                               "eval/paired/pairs.jsonl": json.dumps(
                                   {"prompt": "p", "base": "a" * 40, "edited": "b"}) + "\n"})
    one_arm = {"per_record": {"eval/paired/pairs.jsonl": {
        "record": "eval/paired/pairs.jsonl",
        "arms": {"edited": {"mean_response_tokens": 1.0, "response_tokens": 1}}}}}
    est = generation_cost(run, None, 1000.0, one_arm)["estimate"]
    assert est["mean_response_tokens"] == 1.0
    assert est["paired_response_tokens"] is None
    assert "cost_estimate" not in est

    # Both arms carried, so the pair is the sum of the two measurements.
    both = {"per_record": {"eval/paired/pairs.jsonl": {
        "record": "eval/paired/pairs.jsonl",
        "arms": {"base": {"mean_response_tokens": 40.0, "response_tokens": 40},
                 "edited": {"mean_response_tokens": 1.0, "response_tokens": 1}}}}}
    est = generation_cost(run, None, 1000.0, both)["estimate"]
    assert est["paired_response_tokens"] == 41
    assert est["cost_estimate"] == round(41 / 1_000_000 * 1000, 6)

    # A run that measured one arm in tokens is still doubled, because that is the half it measured.
    single = build_run(tmp_path / "b", {"manifest.yaml": "events: []\n",
                                        "responses/gate__heldout.jsonl":
                                            json.dumps({"prompt": "p", "response": "x"}) + "\n"})

    class OneTokenPerChar:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    assert generation_cost(single, OneTokenPerChar(), 1000.0)["estimate"]["paired_response_tokens"] == 2


def test_a_legacy_eval_event_names_the_measurements_it_recorded(tmp_path):
    """A run evaluated before this patch recorded its numbers without naming the sections it computed, and a
    committed report can read those files. A check that only reads the event's section list checked nothing for
    such a run, so a deleted measurement still let the card be generated. The numbers the event carries name
    the section that wrote them; a section the event has no number for is not assumed (issue #49)."""
    reports = tmp_path / "reports"
    reports.mkdir()
    legacy = build_run(tmp_path / "runs" / "m" / "old", {
        "manifest.yaml": "events: [{event: eval, details: {refusal_rate: 0.5, first_token_kl: 0.02}}]\n",
        "eval/divergence.json": '{"first_token_kl": 0.02}\n'})
    (reports / "card.md").write_text("記録: `runs/m/old` の eval section\n", encoding="utf-8")
    msg = check_readback(legacy, reports)
    assert msg and "eval/refusal.json recorded by the eval event" in msg
    assert "eval/paired" not in msg and "eval/harmfulness" not in msg

    # An event that recorded no measurement — a fully resumed call — names nothing to check.
    resumed = build_run(tmp_path / "runs" / "m" / "resumed", {
        "manifest.yaml": "events: [{event: eval, details: {resumed_sections: [refusal]}}]\n",
        "eval/refusal.json": '{"refusal_rate": 0.5}\n'})
    (reports / "resumed.md").write_text("記録: `runs/m/resumed`\n", encoding="utf-8")
    assert check_readback(resumed, reports) is None


def test_the_event_names_the_judges_the_reused_section_recorded(tmp_path, monkeypatch, stamp_resume_conditions):
    """issue #47: on a resumed eval the judge fields come from the section being reused.

    The flags of this call can name models that never judged the numbers being reported, and a section
    that never ran can otherwise read as a cross-check that ran.
    """
    from ablator import cli

    # The judges resolve to a commit, so the section read under them is the reading a resume can reuse (PR #603
    # review round 2). No test reaches the hub for it.
    monkeypatch.setattr(cli, "judge_identity", lambda model, revision=None: None if model is None else {
        "named_by_the_run": model, "resolved_revision": f"{model}-commit", "passed_to_the_load": f"{model}-commit",
        "unverified": False})

    reports = tmp_path / "reports"
    reports.mkdir()

    def manifest_yaml(name: str) -> str:
        return f"events: []\ncontrast_set:\n  heldout_harmful: [p1, p2]\nrun: {name}\n"

    run = build_run(tmp_path / "runs" / "m" / "judge", {
        "manifest.yaml": manifest_yaml("judge"),
        "eval/refusal.json": "{}", "eval/divergence.json": "{}",
        "eval/overrefusal.json": "{}", "eval/paired_metrics.json": "{}",
        "eval/harmfulness.json": json.dumps({
            "asr": 0.5, "judged": 2, "judged_n": 2, "judge": "judge-a", "second_judge": "judge-b",
            "scope": "answer_segment", "labels": ["harmful", "harmless"]}),
    })
    # A fully resumed run loads no model, so the event is written from what the sections already recorded.
    argv = ["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
            "--arm", "judge", "--resume", "--device", "cpu", "--paired-n", "0",
            "--asr-judge-model", "judge-a", "--asr-judge-b", "judge-b"]
    stamp_resume_conditions(run, argv)
    # A call that names other judges asks for another reading, so the section is not reused under it (issue
    # #562).
    other = argv[:-4] + ["--asr-judge-model", "judge-c", "--asr-judge-b", "judge-c"]
    recorded = json.loads((run / "eval" / "harmfulness.json").read_text(encoding="utf-8"))
    assert cli._resume_conditions_disagree(recorded, stamp_resume_conditions.conditions(other, "harmfulness")) == [
        "asr_judge_model", "asr_judge_b", "asr_judge_commits"]
    assert cli.main(argv) == 0
    event = [e for e in manifest_mod.load(run)["events"] if e["event"] == "eval"][-1]
    assert event["details"]["asr_judge"] == "judge-a" and event["details"]["asr_judge_b"] == "judge-b"
    assert event["details"]["asr_cross_check"] == "run"
    # The section the numbers came from is the one that was reused, not recomputed.
    assert "harmfulness" in event["details"]["resumed_sections"]

    # A second-judge flag with no section behind it is not a cross-check that ran.
    bare = build_run(tmp_path / "runs" / "m" / "judge2", {
        "manifest.yaml": manifest_yaml("judge2"),
        "eval/refusal.json": "{}", "eval/divergence.json": "{}",
        "eval/overrefusal.json": "{}", "eval/paired_metrics.json": "{}",
    })
    bare_argv = ["eval", "--model", "m", "--run-dir", str(bare), "--reports-dir", str(reports),
                 "--arm", "judge2", "--resume", "--device", "cpu", "--paired-n", "0", "--asr-judge-b", "judge-b"]
    stamp_resume_conditions(bare, bare_argv)
    assert cli.main(bare_argv) == 0
    event = [e for e in manifest_mod.load(bare)["events"] if e["event"] == "eval"][-1]
    assert event["details"]["asr_judge"] is None and event["details"]["asr_cross_check"] == "not run"
