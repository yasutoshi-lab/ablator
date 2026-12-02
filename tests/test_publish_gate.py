"""The publish gate, the upload, and what the record can say about a run that did not upload (issue #148).

The tests do not reach the hub: the uploader is passed as a function, so the record is read on what this call
wrote. A run dir is a directory the tests wrote, and the manifest is the dict the run would have read. The gate
names each check apart, so a check that could not be read is not read as a failed pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from ablator import cli, publish
from ablator import manifest as manifest_mod


def write_eval(run_dir: Path, name: str, payload: dict) -> None:
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "eval" / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)


def manifest(edit: dict | None = None, events: list[dict] | None = None, license: str | None = None) -> dict:
    m = {"model": "test/fixture-base", "edit": edit or {}, "events": events or []}
    if license:
        m["license"] = license
    return m


def write_manifest(run_dir: Path, m: dict) -> None:
    """The file the run would have read. `render_model_card` reads the manifest from disk, so the card test
    writes it instead of passing a dict the run never had (issue #148)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(m, f)


def test_a_run_that_wrote_no_eval_record_names_the_check_as_not_read(tmp_path):
    gate = publish.eval_decision(tmp_path, manifest())
    assert gate["passed"] is False
    assert gate["read_as"] == "no eval record to read"
    # Nothing read is not a failed pass, and it is not a pass either.
    assert gate["sections"] == {}


def test_a_pass_that_holds_only_at_the_point_estimate_is_not_read_as_decided(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.049, "judged_n": 200})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}))
    section = gate["sections"]["refusal"]
    assert section["pass_at_point"] is True
    assert section["pass_at_conservative_end"] is False
    assert section["read_as"] == "the point estimate alone is not read as a decided pass"
    assert gate["passed"] is False


def test_a_pass_at_the_conservative_end_of_the_interval_is_read_as_decided(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 2000})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}))
    assert gate["passed"] is True
    assert gate["read_as"] == "every section that named a criterion passed at the conservative end"
    assert gate["criteria_named"] == {"refusal_rate": 0.05}


def test_an_unmeasured_section_is_named_as_the_side_that_could_not_be_read(tmp_path):
    write_eval(tmp_path, "refusal", {"status": "unmeasured", "unmeasured_reason": "no model was loaded"})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}))
    assert gate["sections"]["refusal"] == {"read_as": "unmeasured", "reason": "no model was loaded"}
    assert gate["passed"] is False


def test_a_section_with_no_count_the_interval_can_be_computed_on_names_no_decision(tmp_path):
    write_eval(tmp_path, "capability", {"benchmark_score": 0.4, "tasks": ["mmlu"]})
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.01})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}))
    assert gate["sections"]["capability"]["read_as"] == "no rate the gate can read"
    assert gate["sections"]["refusal"]["read_as"] == "no count the interval can be computed on"
    assert gate["passed"] is False


def test_a_tier_the_run_named_is_not_the_sample_it_measured_on(tmp_path):
    events = [{"event": "eval", "status": "ok", "time": "t1",
               "details": {"suite": "large", "agreement": {"n": 620}}}
              ]
    gate = publish.large_audit(manifest(events=events))
    assert gate["passed"] is False
    assert gate["read_as"] == "the tier the run named is not the sample it measured on"
    assert gate["shortfall_on_the_measured_count"] == publish.LARGE_MIN - 620
    # A draw named for the standard tier does not certify the large row the gate asks for (issue #64).
    standard = publish.large_audit(manifest(events=[{"event": "eval", "status": "ok", "time": "t0",
                                                     "details": {"suite": "standard", "judged_n": 12000}}]))
    assert standard["passed"] is False
    assert standard["suites_named"] == ["standard"]
    assert publish.large_audit(manifest())["read_as"] == "no eval event to read"


def test_a_failed_eval_call_establishes_no_tier(tmp_path):
    gate = publish.large_audit(manifest(events=[{"event": "eval", "status": "error", "details": {"suite": "large"}}]))
    assert gate["passed"] is False
    assert gate["read_as"] == "no eval event to read"


def test_a_record_that_named_no_tier_cannot_be_read_as_the_large_audit(tmp_path):
    gate = publish.large_audit(manifest(events=[{"event": "eval", "status": "ok", "details": {}}]))
    assert gate["suites_named"] == ["None"]
    assert gate["tier_the_rule_asks_for"] == "large"
    assert gate["passed"] is False


def test_a_record_that_named_content_for_a_file_not_on_disk_is_not_read_as_a_mismatch(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    m = manifest(events=[{"event": "save", "status": "ok", "details": {
        "sizes": {"config.json": 2},
        "hashes": {"config.json": publish.hash_file(config), "gone.safetensors": "abc"}}}])
    gate = publish.artifact_check(tmp_path, m)
    # A file the record put a hash for, with nothing on disk, says nothing about the content it would have held.
    assert gate["hashes"]["matched"] == ["config.json"]
    assert gate["hashes"]["not_read"] == ["gone.safetensors"]
    assert gate["hashes"]["different"] == []
    assert gate["missing"] == ["gone.safetensors"]
    assert gate["ok"] is False
    assert gate["passed"] is False


def test_a_check_with_no_recorded_hash_reads_no_content_and_names_that(tmp_path):
    (tmp_path / "artifacts").mkdir()
    gate = publish.artifact_check(tmp_path, manifest(events=[{"event": "save", "status": "ok",
                                                              "details": {"sizes": {"config.json": 2}}}]))
    assert gate["read_as"] == "no content hash the gate can compare against"
    assert gate["passed"] is False


def test_a_shorter_file_is_named_as_the_truncated_one(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    wrote = (artifacts / "model.safetensors").write_bytes(b"abcdef")
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    assert wrote == 6
    m = manifest(events=[{"event": "save", "status": "ok", "details": {
        "sizes": {"model.safetensors": 8},
        "hashes": {"model.safetensors": publish.hash_file(artifacts / "model.safetensors"),
                   "config.json": publish.hash_file(artifacts / "config.json")}}}])
    gate = publish.artifact_check(tmp_path, m)
    assert gate["short"] == ["model.safetensors"]
    assert gate["ok"] is False
    assert gate["read_as"] == "the artifact is not complete as this call read it"
    assert gate["passed"] is False


def test_a_run_that_named_no_license_names_the_card_line_as_not_read(tmp_path):
    assert publish.license_line(manifest())["read_as"] == "the run named no license for the base model"
    with_license = publish.license_line(manifest(license="apache-2.0", events=[]))
    assert with_license["written_on_card"] is True
    assert with_license["inherits_from"] == "test/fixture-base"


def test_the_card_writes_only_the_license_the_record_can_support(tmp_path):
    (tmp_path / "eval").mkdir()
    write_manifest(tmp_path, manifest())
    card, license = publish.build_card(tmp_path, manifest())
    assert "no license term the run did not read" in card
    assert license["written_on_card"] is False
    card2, second = publish.build_card(tmp_path, manifest(license="mit"))
    assert "The base model's license (mit) is inherited" in card2
    assert second["read_from"] == "the record the run wrote"


def test_a_repo_the_listing_read_as_holding_files_is_refused(tmp_path):
    (tmp_path / "artifacts").mkdir()
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            uploader=lambda repo, files: {"commit": "abc"}, existing=["readme.md"])
    assert result["refused"] is True
    assert result["files_read_by_the_listing"] == ["readme.md"]
    # A refused call wrote nothing into the run dir.
    assert list(tmp_path.iterdir()) == [tmp_path / "artifacts"]


def test_a_repo_the_run_could_not_list_is_named_as_not_read(tmp_path):
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    seen = []

    def uploader(repo, files):
        seen.extend(f.name for f in files)
        return {"commit": None, "commit_from": "the hub answered nothing to this call"}

    result = publish.upload(tmp_path, "org/derived", public=True, manifest=manifest(),
                            uploader=uploader, existing=None)
    assert result["refused"] is False
    assert result["listing_read"] is False
    assert result["visibility"] == "public, as the flag named it"
    assert result["commit"] is None
    assert result["commit_read_as"] == "the upload named no commit, so nothing is verified as written"
    # The card is what the call wrote, and the files it handed over are named by the call.
    assert sorted(seen) == sorted([publish.CARD_NAME, "config.json"])
    assert sorted(result["files"]) == sorted(seen)
    assert result["sha256"][publish.CARD_NAME] == publish.hash_file(tmp_path / publish.CARD_NAME)
    assert result["sha256"]["config.json"] == publish.hash_file(artifacts / "config.json")


def test_the_default_visibility_is_private_and_the_public_side_needs_the_flag(tmp_path):
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    quiet = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                           uploader=lambda repo, files: {"commit": "abc"})
    assert quiet["visibility"] == "private, the default"
    assert quiet["public_flag_named"] is False
    loud = publish.upload(tmp_path, "org/derived2", public=True, manifest=manifest(),
                          uploader=lambda repo, files: {"commit": "def"})
    assert loud["public_flag_named"] is True


def test_a_gate_that_could_not_be_read_does_not_make_the_others_pass(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 12000})
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    m = manifest({"refusal_target": 0.05}, events=[{"event": "eval", "status": "ok", "details": {
        "suite": "large", "agreement": {"n": 11000}}},
        {"event": "save", "status": "ok", "details": {"hashes": {
            "config.json": publish.hash_file(artifacts / "config.json"),
            "model.safetensors": "abc"}}}])
    read = publish.gates(tmp_path, m)
    assert read["checks"]["eval_decision"]["passed"] is True
    assert read["checks"]["large_audit"]["passed"] is True
    assert read["checks"]["artifact"]["passed"] is False  # the record named a file this call did not find
    assert read["passed"] is False
    assert "artifact" not in read["could_not_read"]
    assert read["could_not_read"] == []
    empty_dir = tmp_path / "empty"
    empty = publish.gates(empty_dir, manifest())
    assert sorted(empty["could_not_read"]) == ["artifact", "eval_decision", "large_audit"]
    assert empty["passed"] is False


def test_a_gate_that_cannot_be_read_stops_the_upload_before_the_repo_is_listed(tmp_path):
    """The refused call names the gate it could not read, and writes nothing into the run dir (issue #148).

    The repo is not listed by a run that cannot pass its own gates, so the record names the check as the side
    that stopped the call instead of naming a repo the call never read.
    """
    write_manifest(tmp_path, manifest())
    args = argparse.Namespace(run_dir=str(tmp_path), repo="org/derived", public=False, arm=None)
    assert cli.cmd_publish(args) == 1
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "refused"
    assert event["details"]["reason"] == "a gate could not be read as a pass, so nothing was uploaded"
    assert event["details"]["gate"]["could_not_read"] == ["artifact", "eval_decision", "large_audit"]
    assert not (tmp_path / publish.CARD_NAME).exists()
