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
                               check_readback, cites_run, generation_cost, in_repo,
                               inventory, record_estimate, record_part, records_recorded)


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


def test_the_write_refuses_to_replace_a_record_a_report_cites(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "step4-gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate", energy_at_choice=0.09)
    (reports / "compare-arms.md").write_text("記録: `runs/m/step4-gate` の manifest\n", encoding="utf-8")

    msg = check_overwrite(run, reports, "nogate")
    assert msg and "compare-arms.md" in msg and "edit record for arm gate" in msg
    # A rewrite of the same arm replaces the same cited line, so it is named too.
    assert "edit record for arm gate" in check_overwrite(run, reports, "gate")
    # A write that names no arm still replaces the cited record, so it is refused too.
    assert "edit record for arm gate" in check_overwrite(run, reports)
    # A dir nothing cites has no reader to protect.
    uncited = build_run(tmp_path / "runs" / "m" / "fresh", {"manifest.yaml": "events: []\n"})
    assert check_overwrite(uncited, reports, "gate") is None

    # An edit written under no arm name wrote the same block the report reads, so it is a record even
    # without a name; the same is true of an older manifest that carries the block with no event.
    unnamed = build_run(tmp_path / "runs" / "m" / "gate2", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(unnamed, manifest_mod.load(unnamed), "edit", energy_at_choice=0.09)
    (reports / "second.md").write_text(f"記録: {unnamed}\n", encoding="utf-8")
    assert records_recorded(unnamed) == [{"event": "edit", "arm": None}]
    assert "written under no arm name" in check_overwrite(unnamed, reports, "nogate")
    old = build_run(tmp_path / "runs" / "m" / "old", {"manifest.yaml": "edit:\n  arm: legacy\n"})
    (reports / "old.md").write_text(f"記録: {old}\n", encoding="utf-8")
    assert records_recorded(old) == [{"event": "edit", "arm": "legacy"}]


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
    assert cost["per_record"]["ours__heldout.jsonl"]["arms"]["ours"]["response_tokens"] == tokens
    # One arm was measured, so the pair is the measured mean doubled.
    assert cost["estimate"]["read_from_pair_record"] is False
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


def test_the_cli_refuses_an_eval_rerun_into_a_cited_run_dir(tmp_path):
    from ablator import cli
    from ablator.cli import main

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest_mod.append_event(run, manifest_mod.load(run), "eval", arm="gate")
    # A report cites the run dir the way it was written, under `runs/`, not as an absolute path.
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

    # The check is read before the model load, so a run that would destroy a cited record is refused
    # before anything is computed.
    assert main(["eval", "--model", "m", "--run-dir", str(run), "--reports-dir", str(reports),
                 "--arm", "gate", "--device", "cpu"]) == 1
    event = manifest_mod.load(run)["events"][-1]
    assert event["status"] == "refused" and "compare-arms.md" in event["details"]["error"]

    # A resumed eval reads what is already in the dir instead of writing it, so it cannot overwrite.
    args = cli.build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(run),
                                          "--reports-dir", str(reports), "--arm", "gate", "--resume"])
    assert cli._retention_guard(args, run) is None


def test_the_cli_refuses_an_edit_that_would_replace_a_cited_record(tmp_path):
    from ablator import cli
    from ablator.cli import main

    parser = cli.build_parser()

    reports = tmp_path / "reports"
    reports.mkdir()
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    (reports / "compare-arms.md").write_text("記録: `runs/m/gate` の manifest\n", encoding="utf-8")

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
    run = build_run(tmp_path / "runs" / "m" / "gate", {"manifest.yaml": "events: []\n"})
    manifest = manifest_mod.load(run)
    manifest_mod.append_event(run, manifest, "edit", arm="gate")
    # The card would be rendered from the numbers that survived, so the check names the record the report
    # reads before anything is printed.
    (reports / "compare-arms.md").write_text(
        "記録: `runs/m/gate` の per-item ログ `runs/m/gate/eval/capability/samples_gsm8k_0.jsonl`\n",
        encoding="utf-8")
    assert main(["report", "--from-run", str(run), "--reports-dir", str(reports)]) == 1
    # A run dir no report cites has no reader to protect, so the check is not read for it.
    assert check_readback(run, tmp_path / "empty") is None
