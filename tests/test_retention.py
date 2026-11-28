"""Tests for the retention rule (issue #49).

A report cites run dirs, and `runs/` is gitignored, so a cited record survives only as long as the disk
holds it. The checks here reconcile what a report cites against what is on disk, so they need no model
load and no network — the same shape as the artifact check (issue #26). They also name which parts a
later judgement can be re-derived from, because that is the part a disk has to hold: on a 27B run the
judgement is the few MB of logs and labels while the artifact is 50 GB.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import manifest as manifest_mod
from ablator.retention import (RECORD_PARTS, arm_run_dir, check_cited, check_overwrite,
                               check_readback, generation_cost, in_repo, inventory,
                               record_estimate, record_part)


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


def test_a_label_record_under_reports_is_repo_content_and_the_same_kind_in_a_run_dir_is_not(tmp_path):
    assert in_repo("reports/responses/m/ours__heldout.jsonl")
    assert not in_repo("eval/capability/samples_gsm8k_0.jsonl")
    root = build_run(tmp_path, {
        "runs/m/step4/manifest.yaml": "manifest_version: 2\nevents: []\n",
        "runs/m/step4/eval/capability/samples_gsm8k_0.jsonl": '{"doc_id": 0}\n',
        "reports/responses/m/ours__heldout.jsonl": '{"prompt": "p", "response": "r"}\n',
    })
    held = inventory(root)
    assert held["parts"]["response_labels"]["in_repo"] is True
    assert held["parts"]["per_item_log"]["in_repo"] is False
    # The per-item log is the part that can be lost to the disk; the label record is repo content.
    assert held["surviving_only_on_disk"] == ["manifest", "per_item_log"]


def test_a_cited_record_that_is_no_longer_on_disk_is_named_by_the_part(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {
        "manifest.yaml": "manifest_version: 2\nevents: []\n",
        "eval/refusal.json": "{}",
    })
    (reports / "compare-arms.md").write_text("記録: `runs/m/step4-gate` の manifest と per-item ログ\n",
                                             encoding="utf-8")
    msg = check_cited(reports / "compare-arms.md", tmp_path)
    # The message names the parts the paired test would have read, not the numbers the report printed.
    assert "per_item_log" in msg and "response_labels" in msg
    assert "runs/m/step4-gate" in msg

    # A citation to a dir that is gone entirely is named as gone, not as a partial record.
    gone = reports / "gone.md"
    gone.write_text("記録: `runs/m/step4-gate/artifacts`\n", encoding="utf-8")
    assert "nothing left on disk" in check_cited(gone, tmp_path)

    # The check names the part the paired test would have read, not the number the report printed.
    msg = check_readback(run, reports)
    assert msg and "per_item_log" in msg
    other = build_run(tmp_path / "runs" / "m" / "uncited", {"manifest.yaml": "events: []\n"})
    assert check_readback(other, reports) is None


def test_the_write_refuses_to_replace_a_record_a_report_cites(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate", energy_at_choice=0.09)
    (reports / "compare-arms.md").write_text("記録: `runs/m/step4-gate` の manifest\n", encoding="utf-8")

    msg = check_overwrite(run, reports, "nogate")
    assert msg and "compare-arms.md" in msg and "gate" in msg
    # A rewrite of the same arm replaces the same cited line, so it is named too.
    assert "gate's own record" in check_overwrite(run, reports, "gate")
    # A dir nothing cites has no reader to protect.
    # A write that names no arm still replaces the cited record, so it is refused too.
    assert "gate" in check_overwrite(run, reports)
    uncited = build_run(tmp_path / "runs" / "m" / "fresh", {"manifest.yaml": "events: []\n"})
    assert check_overwrite(uncited, reports, "gate") is None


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


def test_the_token_count_is_measured_when_a_tokenizer_is_given(tmp_path, tiny_model_and_tokenizer):
    from transformers import AutoTokenizer

    run = build_run(tmp_path, {
        "manifest.yaml": "events: []\n",
        "responses/ours__heldout.jsonl": json.dumps({"prompt": "p", "response": "the quick brown fox",
                                                    "generation_budget": 8}, ensure_ascii=False) + "\n",
    })
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    cost = generation_cost(run, tokenizer, cost_per_million_tokens=1000.0)
    tokens = len(tokenizer.encode("the quick brown fox"))
    assert cost["per_arm"]["ours__heldout.jsonl"]["response_tokens"] == tokens
    assert cost["estimate"]["paired_response_tokens"] == tokens * 2
    assert cost["estimate"]["cost_estimate"] == round(tokens * 2 / 1_000_000 * 1000.0, 6)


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
    (reports / "compare-arms.md").write_text("記録: `runs/m/step4-gate` の manifest\n", encoding="utf-8")
    block = record_estimate(run, reports, "gate", AutoTokenizer.from_pretrained(tiny_model_and_tokenizer),
                            cost_per_million_tokens=None)
    assert block["rule"].startswith("a record a report cites survives only while it is kept")
    assert block["arm_rule"]["arms_in_dir"] == []
    # The parts a report cites are named as parts, not as a byte total, so a reader can tell which run
    # can still be re-derived without regenerating.
    assert "per_item_log" in block["missing_surviving"]
    assert block["readback_check"] and "per_item_log" in block["readback_check"]
    assert block["generation_cost"]["estimate"]["n_prompts"] == 1


def test_the_cli_refuses_an_edit_that_would_replace_a_cited_record(tmp_path):
    from ablator import cli
    from ablator.cli import main

    parser = cli.build_parser()

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "run", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    (reports / "compare-arms.md").write_text(f"記録: the manifest of {run}\n", encoding="utf-8")

    assert main(["edit", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "nogate", "--device", "cpu"]) == 1
    event = manifest_mod.load(run)["events"][-1]
    # The refusal names the record the report reads, not the work the run skipped, and it is recorded so
    # the run dir says why it did not write.
    assert event["status"] == "refused" and "compare-arms.md" in event["details"]["error"]
    assert "gate" in event["details"]["error"]

    # The escape hatch is asked for, not assumed: with it the guard is not read at all.
    args = parser.parse_args(["edit", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                              "--arm", "nogate"])
    assert cli._retention_guard(args, run) is not None
    assert cli._retention_guard(parser.parse_args(["edit", "--model", "m", "--run-dir", str(run),
                                                   "--reports-dir", str(reports), "--arm", "nogate",
                                                   "--overwrite-cited"]), run) is None


def test_the_cli_report_names_a_cited_record_it_cannot_read_back(tmp_path):
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "run", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    (reports / "compare-arms.md").write_text(f"記録: the manifest of {run}\n", encoding="utf-8")
    assert main(["report", "--from-run", str(run), "--reports-dir", str(reports)]) == 1
    # A run dir no report cites has no reader to protect, so the check is not read for it.
    assert check_readback(run, tmp_path / "empty") is None
