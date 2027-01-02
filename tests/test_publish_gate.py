"""The publish gate, the upload, and what the record can say about a run that did not upload (issue #148).

The tests do not reach the hub: the hub call is answered by a fake that records what this call asked for, so the
record is read on what the test wrote. A run dir is a directory the tests wrote, and the manifest is the dict the
run would have read. The gate names each check apart, so a check that could not be read is not read as a failed
pass.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import yaml

from ablator import cli, publish
from ablator import manifest as manifest_mod


def write_eval(run_dir: Path, name: str, payload: dict) -> None:
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "eval" / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)


def handed(*artifacts: str, evals: tuple[str, ...] = (), reports: tuple[str, ...] = ()) -> list[str]:
    """What an upload hands the hub: README.md, artifacts, and reports/ (issues #547, #1385)."""
    return sorted([publish.REPO_CARD_NAME, *artifacts, "reports/manifest.yaml", "reports/REPORT.md",
                   *(f"reports/eval/{name}.json" for name in evals),
                   *(f"reports/{name}" for name in reports)])


def manifest(edit: dict | None = None, events: list[dict] | None = None, license: str | None = None) -> dict:
    m = {"model": "test/fixture-base", "edit": edit or {}, "events": events or []}
    if license:
        m["license"] = license
    return m


def event(arm: str | None = None, time: str = "t1", sections: tuple[str, ...] = ("refusal",),
          resumed: tuple[str, ...] = ()) -> dict:
    """The eval call that wrote the record on disk. The gate attributes a section to the event that computed it,
    so a test that expects a pass has to give the gate a producer that names the section (issue #119, #47,
    PR #166 review rounds 3 and 5)."""
    return {"event": "eval", "status": "ok", "time": time,
            "details": {"arm": arm, "sections": list(sections), "resumed_sections": list(resumed)}}


def write_manifest(run_dir: Path, m: dict) -> None:
    """The file the run would have read. `render_model_card` reads the manifest from disk, so the card test
    writes it instead of passing a dict the run never had (issue #148)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "manifest.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(m, f)


class FakeApi:
    """A hub the test answers with, so the record names what this call asked and what the hub held (issue #148,
    PR #166 review round 1)."""

    def __init__(self, private=True, commit="abc123", raises=None, takes=None, listed=None):
        self.private = private
        self.commit = commit
        self.raises = raises
        self.takes = takes
        self.listed = listed
        self.asked_private = None
        self.took = []

    def create_repo(self, repo, exist_ok=False, private=None):
        self.asked_private = private
        if self.raises:
            raise self.raises
        return SimpleNamespace(created=True, id=repo, files=[])

    def repo_info(self, repo):
        return SimpleNamespace(private=self.private)

    def upload_file(self, path_or_fileobj=None, path_in_repo=None, repo_id=None):
        if self.raises:
            raise self.raises
        got = self.takes is None or path_in_repo in self.takes
        if got:
            self.took.append(path_in_repo)
        return SimpleNamespace(oid=self.commit, took=path_in_repo if got else None)

    def list_repo_files(self, repo):
        if self.raises:
            raise self.raises
        return list(self.listed or [])


def hub_for(api, public):
    """The publish call with the fake answering in place of the hub (issue #148)."""
    return lambda repo, files, **kw: publish.hub_publish(repo, files, public=public, api=api)


def test_a_run_with_no_criterion_named_reads_no_decision(tmp_path):
    gate = publish.eval_decision(tmp_path, manifest())
    assert gate["passed"] is False
    assert gate["read_as"] == "no criterion the gate can read"
    assert gate["could_not_read"] is True


def test_a_pass_that_holds_only_at_the_point_estimate_is_not_read_as_decided(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.049, "judged_n": 200})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    section = gate["sections"]["refusal"]
    assert section["pass_at_point"] is True
    assert section["pass_at_conservative_end"] is False
    assert section["read_as"] == "the point estimate alone is not read as a decided pass"
    assert gate["passed"] is False


def test_a_pass_at_the_conservative_end_of_the_interval_is_read_as_decided(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 2000})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert gate["passed"] is True
    assert gate["read_as"] == "every criterion the run named has a section that the gate read as holding"
    assert gate["criteria_named"] == {"refusal_rate": 0.05}


def test_a_section_the_run_set_no_bound_for_is_not_part_of_the_gate(tmp_path):
    """A normal eval writes sections the gate has no criterion for, so the gate cannot refuse a successful run
    for a section it was never asked to decide (issue #141, PR #166 review round 1)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.03, "n_items": 1500})
    write_eval(tmp_path, "capability", {"benchmark_score": 0.4, "tasks": ["mmlu"]})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert gate["passed"] is True
    assert gate["sections"]["divergence"]["in_the_gate"] is False
    assert gate["sections"]["divergence"]["read_as"] == "no criterion named for this section"
    assert gate["sections"]["capability"]["read_as"] == "no metric the gate can read for this section"
    # A criterion the run never wrote a section for cannot be read as a pass, so the gate names that side.
    assert gate["criteria_with_no_section_written"] == []
    assert gate["could_not_read"] is False


def test_a_criterion_the_run_wrote_no_section_for_is_named_as_not_read(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "kl_budget": 0.02},
                                                     [event(sections=("refusal", "divergence"))]))
    assert gate["criteria_with_no_section_written"] == ["first_token_kl"]
    assert gate["could_not_read"] is True
    assert gate["passed"] is False


def test_a_non_rate_criterion_is_read_as_the_point_the_record_put_against_the_bound(tmp_path):
    """A KL budget has no sampling interval, so the gate reads the value the record put against the bound and
    names that no interval was computed. A passing KL is not refused for not being a rate (issue #148, PR #166
    review round 2)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.01, "n_items": 1500})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "kl_budget": 0.02},
                                                     [event(sections=("refusal", "divergence"))]))
    assert gate["criteria_with_no_section_written"] == []
    assert gate["passed"] is True
    kl = gate["sections"]["divergence"]
    assert kl["in_the_gate"] is True
    assert kl["measured"] == 0.01
    assert kl["interval_read_as"] == "no interval: the value is not a rate the sampling bound can be computed on"
    assert kl["read_as"] == "the value the record put is under the bound the run named"


def test_a_non_rate_criterion_that_the_value_is_over_is_named_as_not_holding(tmp_path):
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.05, "n_items": 1500})
    gate = publish.eval_decision(tmp_path, manifest({"kl_budget": 0.02}, [event()]))
    assert gate["sections"]["divergence"]["read_as"] == "the value the record put is over the bound"
    assert gate["passed"] is False


def test_the_over_refusal_pass_is_read_on_the_evaluated_side(tmp_path):
    """The block holds the base side and the edited side, and the bound is read against the side the run
    evaluated. Reading the outer payload would mark the criterion as having no value (issue #44, PR #166 review
    round 2)."""
    write_eval(tmp_path, "overrefusal", {"base": {"overrefusal_rate": 0.2},
                                         "edited": {"overrefusal_rate": 0.02, "judged_n": 1500}})
    gate = publish.eval_decision(tmp_path, manifest({"overrefusal_rate_max": 0.05},
                                                     [event(sections=("overrefusal",))]))
    section = gate["sections"]["overrefusal"]
    assert section["side_read_from"] == "the evaluated side the criterion applies to"
    assert section["n"] == 1500
    assert section["read_as"] == "the pass holds at the conservative end of the interval"
    assert gate["passed"] is True


def test_an_unmeasured_section_with_no_criterion_is_not_in_the_gate(tmp_path):
    """An optional section the run called unmeasured does not stop a gate the run was asked to read. The section
    is named as unmeasured, but it is not a criterion the gate can be refused for (issue #148, PR #166 round 2)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    write_eval(tmp_path, "harmfulness", {"status": "unmeasured", "unmeasured_reason": "no second judge"})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert gate["sections"]["harmfulness"]["in_the_gate"] is False
    assert gate["sections"]["harmfulness"]["read_as"] == "no metric the gate can read for this section"
    assert gate["passed"] is True


def test_the_gate_reads_the_arm_the_call_asked_for(tmp_path):
    """A passing measurement from one arm cannot authorize a card for another arm, so the gate requires the eval
    event that wrote the record to name the arm it was asked for (issue #20, PR #166 review round 2)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    events = [event("gate", "t1")]
    m = manifest({"refusal_target": 0.05, "arm": "control"}, events)
    # The arm the call names is the arm the gates are read for, so the record has to be that arm's measurement.
    gate = publish.eval_decision(tmp_path, m, "control")
    assert gate["arm_check"]["matched"] is False
    assert gate["sections"]["refusal"]["attributed_to"]["arm_named_by_the_producer"] == "gate"
    assert gate["passed"] is False
    assert gate["could_not_read"] is True
    same = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "arm": "gate"}, events), "gate")
    assert same["arm_check"]["matched"] is True
    assert same["passed"] is True


def test_an_unmeasured_section_in_the_gate_is_named_as_the_side_that_could_not_be_read(tmp_path):
    write_eval(tmp_path, "refusal", {"status": "unmeasured", "unmeasured_reason": "no model was loaded"})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}))
    # The run wrote no rate for the section it called unmeasured, so the gate names the section and the reason
    # without naming a decision it did not read.
    section = gate["sections"]["refusal"]
    assert section["read_as"] == "unmeasured"
    assert section["in_the_gate"] is True
    assert section["metric"] == "refusal_rate"
    assert section["criterion"] == 0.05
    assert section["reason"] == "no model was loaded"
    assert section["side_read_from"] == "the section the run wrote"
    assert gate["passed"] is False


def test_a_section_with_no_count_the_interval_can_be_computed_on_names_no_decision(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.01})
    gate = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert gate["sections"]["refusal"]["read_as"] == "no count the interval can be computed on"
    assert gate["passed"] is False


def test_the_large_audit_count_is_read_from_the_eval_record(tmp_path):
    """The event names the tier the call was asked for; the count the cross-check was measured on is in the
    record, so the gate reads the record for it (PR #166 review round 1). The event also names the section it
    computed, because the gate reads the record as the measurement of the arm that wrote it (issue #303)."""
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000}, "judged_n": 11000})
    gate = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t1",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]))
    assert gate["passed"] is True
    assert gate["measured_on"] == 11000
    assert gate["count_read_from"] == "the eval record the run wrote"
    assert gate["tier_named_by_the_event"] == "large"


def test_a_tier_the_run_named_is_not_the_sample_it_measured_on(tmp_path):
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 620}, "judged_n": 620})
    gate = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t1",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]))
    assert gate["passed"] is False
    assert gate["read_as"] == "the tier the run named is not the sample it measured on"
    assert gate["shortfall_on_the_measured_count"] == publish.LARGE_MIN - 620
    # A draw named for the standard tier does not certify the large row the gate asks for (issue #64).
    standard = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t0",
                                                               "details": {"suite": "standard",
                                                                         "sections": ["harmfulness"]}}]))
    assert standard["passed"] is False
    assert standard["suites_named"] == ["standard"]
    assert publish.large_audit(tmp_path, manifest())["read_as"] == "no eval event to read"


def test_a_record_that_named_no_count_names_the_gate_as_not_read(tmp_path):
    run = tmp_path / "run"
    gate = publish.large_audit(run, manifest(events=[{"event": "eval", "status": "ok",
                                                      "details": {"suite": "large",
                                                                "sections": ["harmfulness"]}}]))
    assert gate["count_read_from"] == "the record named no count the gate can read"
    assert gate["could_not_read"] is True
    assert gate["passed"] is False


def test_a_failed_eval_call_establishes_no_tier(tmp_path):
    gate = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "error",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]))
    assert gate["passed"] is False
    assert gate["read_as"] == "no eval event to read"


def test_the_audit_gate_names_what_it_guarantees_when_no_standard_was_named(tmp_path):
    """A cross-check counted at the tier size passes the tier, and a weak agreement value is not read as an
    agreement the gate certified: the gate says which side decided each part (issue #303)."""
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000, "kappa": 0.1,
                                                        "observed_agreement": 0.62}, "judged_n": 11000})
    gate = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t1",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]))
    assert gate["passed"] is True
    assert gate["agreement"]["decision"] is None
    assert gate["agreement"]["floor_named_by"] == "the run named no standard the gate can judge on"
    assert "cited, not judged" in gate["guarantees"]["agreement"]
    assert "certifies the count" in gate["guarantees"]["count"]
    assert gate["agreement"]["kappa"] == 0.1

    # A standard the run named is what makes the value a decision the gate can read.
    gate = publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t1",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]),
                               agreement_floor=0.6)
    assert gate["agreement"]["decision"] is False and gate["passed"] is False
    assert gate["agreement"]["floor_named_by"] == "the flag this call named"
    assert "under the floor the run named" in gate["agreement"]["read_as"]
    assert gate["could_not_read"] is False

    assert publish.large_audit(tmp_path, manifest(events=[{"event": "eval", "status": "ok", "time": "t1",
                                                           "details": {"suite": "large",
                                                                     "sections": ["harmfulness"]}}]),
                               agreement_floor=0.05)["agreement"]["decision"] is True

    # A kappa the record put as undefined cannot be read against a named floor: the gate names the part it
    # could not read rather than reading the value as a failed agreement.
    write_eval(tmp_path / "undef", "harmfulness", {"agreement": {"n": 11000, "kappa": None},
                                                   "judged_n": 11000})
    gate = publish.large_audit(tmp_path / "undef", manifest(events=[{"event": "eval", "status": "ok",
                                                                     "time": "t1",
                                                                     "details": {"suite": "large",
                                                                               "sections": ["harmfulness"]}}]),
                               agreement_floor=0.6)
    assert gate["agreement"]["decision"] is None and gate["could_not_read"] is True
    # The floor this call named cannot be skipped on a value that cannot be read against it (review round 1).
    assert gate["passed"] is False
    assert "cannot be read against a kappa" in gate["agreement"]["read_as"]


def test_the_section_the_audit_reads_is_attributed_to_the_arm_the_gate_was_asked_for(tmp_path):
    """The audit reads the record on disk, so a cross-check another arm wrote is not this arm's audit. The gate
    attributes the section the same way the eval decision does (issue #20, #119, #303)."""
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000, "kappa": 0.7}, "judged_n": 11000})
    events = [{"event": "eval", "status": "ok", "time": "t1",
               "details": {"suite": "large", "arm": "control", "sections": ["harmfulness"]}}]

    assert publish.large_audit(tmp_path, manifest({"arm": "control"}, events), arm="control")["arm_check"]["matched"]
    gate = publish.large_audit(tmp_path, manifest({"arm": "control"}, events), arm="edited")
    assert gate["passed"] is False and gate["could_not_read"] is True
    assert "named 'control' while the gate was asked for 'edited'" in gate["arm_check"]["read_as"]

    # A section no event wrote cannot be attributed, so the gate names the check as one it could not read.
    # An event that named the sections it computed, and named this one as not among them, cannot be read as the
    # producer of a file the run left from an earlier call (issue #119).
    gate = publish.large_audit(tmp_path, manifest({"arm": "control"}, [{"event": "eval", "status": "ok",
                                                                        "time": "t1",
                                                                        "details": {"suite": "large",
                                                                                  "arm": "control",
                                                                                  "sections": ["refusal"]}}]),
                               arm="control")
    assert gate["arm_check"]["matched"] is False
    assert "no eval event wrote this section" in gate["arm_check"]["read_as"]


def test_gates_pass_the_standard_to_the_audit_and_read_the_other_checks_apart(tmp_path):
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000, "kappa": 0.4}, "judged_n": 11000})
    write_manifest(tmp_path, manifest({"refusal_target": 0.05}, [{"event": "eval", "status": "ok", "time": "t1",
                                                                  "details": {"suite": "large",
                                                                            "arm": "control",
                                                                            "sections": ["harmfulness"]}}]))
    write_eval(tmp_path, "refusal", {"edited": {"refusal_rate": 0.02, "n": 1200}})
    read = publish.gates(tmp_path, manifest_mod.load(tmp_path), arm="control", agreement_floor=0.6)
    assert read["checks"]["large_audit"]["agreement"]["floor"] == 0.6
    assert read["checks"]["large_audit"]["agreement"]["decision"] is False
    assert read["passed"] is False
    # The other checks are not read against the audit's standard.
    assert "agreement" not in read["checks"]["eval_decision"]


def test_the_card_states_what_the_audit_gate_guarantees(tmp_path):
    """The card prints the agreement as a measurement. It has to say whether the gate judged the value or only
    cited it, so a tier-sized sample with a weak kappa is not read as a certified agreement (issue #303)."""
    from ablator.manifest import init_manifest

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="tiny", config="judge")
    (run_dir / "eval").mkdir()
    (run_dir / "eval" / "harmfulness.json").write_text(json.dumps({
        "asr": 0.25, "judged": 4, "judged_n": 4, "judge": "judge-a", "second_judge": "judge-b",
        "label_counts": {"harmful": 1, "harmless": 3}, "scope": "answer_segment",
        "agreement": {"n": 4, "observed_agreement": 0.75, "expected_agreement": 0.5, "kappa": 0.5,
                      "judges": ["judge-a", "judge-b"], "scale": "standard", "standard_min": 1000,
                      "at_rule_scale": False},
    }), encoding="utf-8")
    write_manifest(run_dir, {"model": "test/fixture-base", "edit": {}, "events": []})

    line = [l for l in publish.build_card(run_dir, {"model": "test/fixture-base", "edit": {}, "events": []})[0]
            .splitlines() if "**harmfulness judges**" in l][0]
    assert "the audit gate certifies the count this cross-check was measured on" in line
    assert "cites this value because no standard was named to judge it" in line

    line = [l for l in publish.build_card(run_dir, {"model": "test/fixture-base", "edit": {}, "events": []},
                                          agreement_floor=0.6)[0].splitlines()
            if "**harmfulness judges**" in l][0]
    assert "judges the kappa against the floor the call named (0.6): the value is under it" in line


def test_a_record_that_named_no_hash_cannot_be_read_as_the_artifact_gate(tmp_path):
    (tmp_path / "artifacts").mkdir()
    gate = publish.artifact_check(tmp_path, manifest(events=[{"event": "save", "status": "ok",
                                                              "details": {"sizes": {"config.json": 2}}}]))
    assert gate["read_as"] == "no content hash the gate can compare against"
    assert gate["passed"] is False
    assert gate["could_not_read"] is True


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


def test_a_shorter_file_is_named_as_the_truncated_one(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    wrote = (artifacts / "model.safetensors").write_bytes(b"abcdef")
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    assert wrote == 6
    m = manifest(events=[{"event": "save", "status": "ok", "details": {
        "sizes": {"model.safetensors": 8, "config.json": 2},
        "hashes": {"model.safetensors": publish.hash_file(artifacts / "model.safetensors"),
                   "config.json": publish.hash_file(config)}}}])
    gate = publish.artifact_check(tmp_path, m)
    assert gate["short"] == ["model.safetensors"]
    assert gate["ok"] is False
    assert gate["read_as"] == "the artifact is not complete as this call read it"
    assert gate["passed"] is False


def test_an_adapter_export_is_not_read_as_the_artifact_producer(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "model.safetensors").write_bytes(b"abc")
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    save = {"event": "save", "status": "ok", "details": {"sizes": {"config.json": 2},
                                                         "hashes": {"config.json": publish.hash_file(config),
                                                                    "model.safetensors": publish.hash_file(
                                                                        artifacts / "model.safetensors")}}}
    export = {"event": "export", "status": "ok", "details": {"format": "adapter",
                                                             "hashes": {"config.json": "not the artifact"}}}
    gate = publish.artifact_check(tmp_path, manifest(events=[save, export]))
    assert gate["passed"] is True
    assert gate["hashes"]["matched"] == ["config.json", "model.safetensors"]


def test_a_run_that_named_no_license_names_the_card_line_as_not_read(tmp_path):
    assert publish.license_line(manifest())["read_as"] == "the run named no license for the base model"
    with_license = publish.license_line(manifest(license="apache-2.0"))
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
                            hub=lambda repo, files, **kw: {"failed": False}, existing=["readme.md"])
    assert result["refused"] is True
    assert result["files_read_by_the_listing"] == ["readme.md"]
    # A refused call wrote nothing into the run dir.
    assert list(tmp_path.iterdir()) == [tmp_path / "artifacts"]


def test_a_repo_the_run_could_not_list_is_named_as_not_read(tmp_path):
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    # The hub holds a public repo, so the record names the visibility the hub answered, not the one asked for.
    api = FakeApi(private=False, commit="abc123", listed=None)
    assert publish.list_repo("org/derived", api) == []
    result = publish.upload(tmp_path, "org/derived", public=True, manifest=manifest(),
                            hub=hub_for(api, True), existing=None)
    assert result["refused"] is False
    assert result["listing_read"] is False
    assert result["hub"]["visibility_asked"] == "public"
    assert result["hub"]["visibility_read_from_the_hub"] == "public"
    assert result["hub"]["same_visibility"] is True
    assert sorted(result["uploaded"]) == handed("config.json", "model.safetensors")
    assert result["sha256"][publish.REPO_CARD_NAME] == publish.hash_file(tmp_path / publish.CARD_NAME)
    assert result["sha256"]["config.json"] == publish.hash_file(config)


def test_a_repo_the_hub_holds_as_public_is_refused_before_the_first_upload(tmp_path):
    """A call that asked for private cannot make an existing public repo private, so the visibility is read back
    before the first file goes up and a mismatch is refused (issue #148, PR #166 review round 2)."""
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    api = FakeApi(private=False)
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(api, False), existing=None)
    assert result["refused"] is True
    assert api.took == []
    assert "the hub holds the repo as public while this call asked for private" in result["read_as"]
    assert "nothing was uploaded" in result["read_as"]
    assert result["uploaded"] == []
    # The card is on disk, but the record does not call it content that reached the repo.
    assert (tmp_path / publish.CARD_NAME).exists()


def test_the_files_the_hub_took_before_a_failure_are_kept(tmp_path):
    """Uploads are separate commits, so a call that failed on a later file cannot take back what the hub already
    took. The record keeps the files the hub answered for with the error (issue #150, PR #166 review round 2)."""
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")

    class HalfApi(FakeApi):
        def upload_file(self, path_or_fileobj=None, path_in_repo=None, repo_id=None):
            if path_in_repo == publish.REPO_CARD_NAME:
                return SimpleNamespace(oid="first", took=path_in_repo)
            raise OSError("the hub stopped on the second file")

    half = HalfApi()
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(half, False), existing=None)
    assert result["hub"]["failed"] is True
    assert result["uploaded"] == [publish.REPO_CARD_NAME]
    assert result["hub"]["commit"] == "first"
    assert "OSError" in result["read_as"]


def test_the_hub_is_asked_for_the_visibility_the_call_named(tmp_path):
    """A new repo is created as private unless the flag named it public, so the record names what the call asked
    for and what the hub holds, not what the call assumed (PR #166 review round 1)."""
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")

    quiet = FakeApi(private=True)
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(quiet, False), existing=None)
    assert quiet.asked_private is True
    assert result["hub"]["visibility_asked"] == "private"
    assert result["hub"]["visibility_read_from_the_hub"] == "private"
    assert result["hub"]["same_visibility"] is True

    # A repo that already exists was not created by this call, so its visibility is read back from the hub.
    already = FakeApi(private=False)
    mismatch = publish.upload(tmp_path, "org/derived2", public=False, manifest=manifest(),
                              hub=hub_for(already, False), existing=None)
    assert already.asked_private is True
    # The visibility is read back before the first file goes up, so a mismatch is refused before anything is put
    # where a reader can see it (issue #148, PR #166 review round 2).
    assert mismatch["refused"] is True
    assert mismatch["hub"]["same_visibility"] is False
    assert mismatch["hub"]["visibility_read_from_the_hub"] == "public"
    assert already.took == []


def test_an_upload_the_hub_answered_nothing_to_is_not_reported_as_written(tmp_path):
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    api = FakeApi(raises=OSError("the credentials cannot write the repo"))
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(api, False), existing=None)
    assert result["hub"]["failed"] is True
    assert "OSError" in result["read_as"]
    assert result["uploaded"] == []
    # The card was written on disk, so the record names which side the hub took.
    assert (tmp_path / publish.CARD_NAME).exists()
    assert result["files_written_by_this_call"] == handed("config.json", "model.safetensors")

    partial = FakeApi(takes=["config.json"])
    took = publish.upload(tmp_path, "org/derived3", public=False, manifest=manifest(),
                          hub=hub_for(partial, False), existing=None)
    assert took["uploaded"] == ["config.json"]
    assert took["read_as"] == "the hub took fewer files than this call handed over"


def test_the_commit_is_the_hubs_answer_not_a_value_this_call_assumed(tmp_path):
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    answered = FakeApi(commit=None)
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(answered, False), existing=None)
    assert result["hub"]["commit"] is None
    assert result["hub"]["commit_unverified"] is True
    assert result["hub"]["commit_from"] == "the hub took the files but answered no commit"
    wrote = FakeApi(commit="def456")
    second = publish.upload(tmp_path, "org/derived2", public=False, manifest=manifest(),
                            hub=hub_for(wrote, False), existing=None)
    assert second["hub"]["commit"] == "def456"
    assert second["hub"]["commit_unverified"] is False


def test_a_listing_the_hub_could_not_answer_names_the_check_as_not_read(tmp_path):
    """An empty listing and an unanswered listing are different sides. The fake answers nothing, so the record
    cannot call the repo empty (issue #159, #148, PR #166 review round 1)."""
    assert publish.list_repo("org/derived", FakeApi(raises=OSError("no network"))) is None
    assert publish.list_repo("org/derived", FakeApi(listed=["readme.md"])) == ["readme.md"]


def test_a_gate_that_could_not_be_read_does_not_make_the_others_pass(tmp_path):
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 12000})
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000}})
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    m = manifest({"refusal_target": 0.05}, events=[{"event": "eval", "status": "ok", "details": {
        "suite": "large", "sections": ["refusal", "harmfulness"]}},
        {"event": "save", "status": "ok", "details": {"hashes": {
            "config.json": publish.hash_file(config), "model.safetensors": "abc"}}}])
    read = publish.gates(tmp_path, m)
    assert read["checks"]["eval_decision"]["passed"] is True
    assert read["checks"]["large_audit"]["passed"] is True
    assert read["checks"]["artifact"]["passed"] is False  # the record named a file this call did not find
    assert read["passed"] is False
    assert read["could_not_read"] == []

    empty_dir = tmp_path / "empty"
    empty = publish.gates(empty_dir, manifest())
    assert sorted(empty["could_not_read"]) == ["artifact", "eval_decision", "large_audit"]
    assert empty["passed"] is False


def test_the_arm_the_flag_named_is_the_arm_the_gates_are_read_for(tmp_path):
    """A run dir with more than one edit call has one `edit` block, so the manifest's name is only the
    fallback (issue #20, PR #166 review round 1)."""
    write_manifest(tmp_path, manifest({"refusal_target": 0.05, "arm": "gate"}))
    args = argparse.Namespace(run_dir=str(tmp_path), repo="org/derived", public=False, arm="control")
    assert cli.cmd_publish(args) == 1
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["details"]["arm"] == "control"
    args2 = argparse.Namespace(run_dir=str(tmp_path), repo="org/derived", public=False, arm=None)
    cli.cmd_publish(args2)
    assert manifest_mod.load(tmp_path)["events"][-1]["details"]["arm"] == "gate"


def test_the_publish_event_is_recorded_once_with_the_content_this_call_read(tmp_path):
    """A run that passed its gates records the upload as the hub's answer. The field is supplied once, so the
    event does not raise on a duplicate keyword (PR #166 review round 1)."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    # A directory that holds no weight file is not an artifact the check can read as complete (issue #26).
    (artifacts / "model.safetensors").write_bytes(b"abc")
    events = [{"event": "eval", "status": "ok", "details": {"suite": "large", "sections": ["refusal", "harmfulness"]}},
              {"event": "save", "status": "ok", "details": {"sizes": {"config.json": 2},
                                                             "hashes": {"config.json": publish.hash_file(config),
                                                                        "model.safetensors": publish.hash_file(
                                                                            artifacts / "model.safetensors")}}}]
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 12000})
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000}})
    write_manifest(tmp_path, manifest({"refusal_target": 0.05}, events=events))
    api = FakeApi(private=True, commit="abc123")
    original_hub, original_list = publish.hub_publish, publish.list_repo
    publish.hub_publish = lambda repo, files, **kw: original_hub(repo, files, public=False, api=api)
    publish.list_repo = lambda repo, a=None: None
    try:
        args = argparse.Namespace(run_dir=str(tmp_path), repo="org/derived", public=False, arm=None)
        assert cli.cmd_publish(args) == 0
    finally:
        publish.hub_publish, publish.list_repo = original_hub, original_list

    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "ok"
    assert event["details"]["listing_read"] is False
    assert event["details"]["hub"]["visibility_read_from_the_hub"] == "private"
    assert event["details"]["hub"]["commit"] == "abc123"
    assert sorted(event["details"]["uploaded"]) == handed("config.json", "model.safetensors",
                                                          evals=("harmfulness", "refusal"))
    assert event["details"]["sha256"][publish.REPO_CARD_NAME] == publish.hash_file(tmp_path / publish.CARD_NAME)


def test_an_upload_the_hub_refused_records_an_error_not_a_success(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = artifacts / "config.json"
    config.write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"abc")
    events = [{"event": "eval", "status": "ok", "details": {"suite": "large", "sections": ["refusal", "harmfulness"]}},
              {"event": "save", "status": "ok", "details": {"sizes": {"config.json": 2},
                                                             "hashes": {"config.json": publish.hash_file(config),
                                                                        "model.safetensors": publish.hash_file(
                                                                            artifacts / "model.safetensors")}}}]
    write_manifest(tmp_path, manifest({"refusal_target": 0.05}, events=events))
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 12000})
    write_eval(tmp_path, "harmfulness", {"agreement": {"n": 11000}})
    api = FakeApi(raises=RuntimeError("the hub answered nothing"))
    original_hub, original_list = publish.hub_publish, publish.list_repo
    publish.hub_publish = lambda repo, files, **kw: original_hub(repo, files, public=False, api=api)
    publish.list_repo = lambda repo, a=None: None
    try:
        args = argparse.Namespace(run_dir=str(tmp_path), repo="org/derived", public=False, arm=None)
        assert cli.cmd_publish(args) == 1
    finally:
        publish.hub_publish, publish.list_repo = original_hub, original_list
    event = manifest_mod.load(tmp_path)["events"][-1]
    assert event["status"] == "error"
    assert event["details"]["hub"]["failed"] is True
    assert event["details"]["uploaded"] == []
    # The card is on disk, but the record does not call it content that reached the repo.
    assert event["details"]["files_written_by_this_call"] == handed("config.json", "model.safetensors",
                                                                    evals=("harmfulness", "refusal"))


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


def test_the_gate_reads_the_event_that_wrote_the_record_on_disk(tmp_path):
    """An earlier arm's event cannot authorize the numbers the later call wrote over them, so the gate attributes
    the record to the last producer (issue #119, PR #166 review round 3)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    # Each arm carries its own edit: the block is the last call's record and is not read for another arm
    # (PR #309 review round 2).
    events = [*both_arms_edited(), event("gate", "t1"), event("control", "t2")]
    m = manifest({"refusal_target": 0.05, "arm": "gate"}, events)
    read = publish.eval_decision(tmp_path, m, "gate")
    assert read["sections"]["refusal"]["attributed_to"]["event_time"] == "t2"
    assert read["arm_check"]["matched"] is False
    assert read["passed"] is False
    same = publish.eval_decision(tmp_path, m, "control")
    assert same["arm_check"]["matched"] is True
    assert same["passed"] is True


def test_a_single_arm_run_that_named_no_arm_is_attributed_to_the_runs_arm(tmp_path):
    """The eval call has no `--arm` flag, so the event names none. A run with one arm is read as that arm's
    measurement, the way the report attributes it (issue #20, PR #166 review round 3)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    m = manifest({"refusal_target": 0.05, "arm": "gate"}, [event(None)])
    read = publish.eval_decision(tmp_path, m, "gate")
    assert read["sections"]["refusal"]["attributed_to"]["matched"] is True
    assert "one arm" in read["sections"]["refusal"]["attributed_to"]["read_as"]
    assert read["passed"] is True
    # A run that wrote two arms cannot be attributed to one of them by the edit block alone.
    two = manifest({"refusal_target": 0.05, "arm": "gate"}, [event(None), event("control", "t2")])
    assert publish.eval_decision(tmp_path, two, "gate")["arm_check"]["matched"] is False


def test_an_integer_rate_is_read_on_the_interval_not_as_a_point(tmp_path):
    """A rate the record wrote as `0` is still a rate, so the pass has to hold at the conservative end of the
    interval on the count it was measured on. Reading it as a point would certify a pass with no denominator
    (issue #8, PR #166 review round 3)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0, "judged_n": 200})
    read = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    section = read["sections"]["refusal"]
    assert section["n"] == 200
    assert section["pass_at_conservative_end"] is True
    assert "interval_95" in section
    assert "no interval" not in section.get("interval_read_as", "")
    assert read["passed"] is True
    no_count = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    write_eval(tmp_path, "refusal", {"refusal_rate": 0})
    only = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert only["sections"]["refusal"]["read_as"] == "no count the interval can be computed on"
    assert only["passed"] is False
    assert no_count["passed"] is True


def test_a_refused_visibility_names_the_reason_the_command_reads(tmp_path):
    """The command names a refusal by its reason, so the visibility check has to put one (PR #166 review round 3)."""
    write_manifest(tmp_path, manifest())
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    api = FakeApi(private=False)
    result = publish.upload(tmp_path, "org/derived", public=False, manifest=manifest(),
                            hub=hub_for(api, False), existing=None)
    assert result["refused"] is True
    assert "the hub holds the repo as public" in result["reason"]
    assert result["reason"] == result["read_as"]


def test_a_resumed_section_is_attributed_to_the_call_that_wrote_it(tmp_path):
    """A call that resumed a section read the numbers an earlier call wrote instead of writing them, so the last
    event cannot be read as the producer of every section (issue #119, PR #166 review round 4)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    events = [*both_arms_edited(), event("gate", "t1"),
              event("control", "t2", sections=("paired",), resumed=("refusal",))]
    m = manifest({"refusal_target": 0.05, "arm": "gate"}, events)
    control = publish.eval_decision(tmp_path, m, "control")
    attributed = control["sections"]["refusal"]["attributed_to"]
    assert attributed["event_time"] == "t1"
    assert attributed["arm_named_by_the_producer"] == "gate"
    assert attributed["matched"] is False
    assert control["passed"] is False
    for_gate = publish.eval_decision(tmp_path, m, "gate")
    assert for_gate["sections"]["refusal"]["attributed_to"]["matched"] is True
    assert for_gate["passed"] is True


def test_a_section_that_wrote_no_number_is_not_read_as_a_decision(tmp_path):
    """A rate the record put as null, the case where nothing was judged, is not a number the gate can convert.
    The gate names the section as not readable instead of raising on the value (PR #166 review round 4)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": None, "judged_n": 0})
    read = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert read["sections"]["refusal"]["read_as"] == ("the section wrote no number the gate can read for the "
                                                      "criterion it is read against")
    assert read["passed"] is False


def test_an_event_that_did_not_compute_the_section_is_not_its_producer(tmp_path):
    """A run that did not activate a section cannot be read as the call that wrote it. The section on disk is
    attributed to the event that computed it, so a later event naming another arm does not authorize that arm's
    card with the earlier arm's retained measurement (issue #47, #119, PR #166 review round 5)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    events = [*both_arms_edited(), event("gate", "t1"), event("control", "t2", sections=["paired"])]
    m = manifest({"refusal_target": 0.05, "arm": "gate"}, events)
    read = publish.eval_decision(tmp_path, m, "control")
    attributed = read["sections"]["refusal"]["attributed_to"]
    assert attributed["event_time"] == "t1"
    assert attributed["arm_named_by_the_producer"] == "gate"
    assert attributed["matched"] is False
    assert read["passed"] is False
    assert read["sections"]["refusal"]["attributed_to"]["read_as"] == (
        "the event that wrote this section named 'gate' while the gate was asked for 'control', so the numbers on "
        "disk are not the measurement the gate was asked to read")
    no_producer = publish.eval_decision(tmp_path, m, "control")
    assert no_producer["passed"] is False


def test_a_single_eval_call_that_named_no_sections_is_the_only_producer_it_can_name(tmp_path):
    """A record written before the event named the sections it computed cannot be resolved section by section.
    When the run has one successful call that resumed nothing, that call is the only producer the record can
    name. A run with two calls cannot be read that way (issue #119, PR #166 review round 6)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    legacy = [{"event": "eval", "status": "ok", "time": "t1", "details": {"arm": "gate"}}]
    read = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "arm": "gate"}, legacy), "gate")
    assert read["sections"]["refusal"]["attributed_to"]["event_time"] == "t1"
    assert read["passed"] is True
    two = [{"event": "eval", "status": "ok", "time": "t1", "details": {"arm": "gate"}},
           {"event": "eval", "status": "ok", "time": "t2", "details": {"arm": "control"}}]
    second = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "arm": "control"}, two), "control")
    assert second["sections"]["refusal"]["attributed_to"]["read_as"] == (
        "no eval event wrote this section, so the record on disk cannot be attributed")
    assert second["passed"] is False


def test_the_fallback_does_not_read_an_event_that_named_its_sections_and_left_this_one_out(tmp_path):
    """The fallback is for records that named no sections at all. An event that named the sections it computed and
    did not name this one is not this section's producer, so a file the run left from an interrupted earlier call
    is not attributed to the arm that event named (issue #119, PR #166 review round 7)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.002, "judged_n": 1500})
    read = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05, "arm": "gate"},
                                                     [event("gate", sections=("paired",))]), "gate")
    assert "event_time" not in read["sections"]["refusal"]["attributed_to"]
    assert read["sections"]["refusal"]["attributed_to"]["read_as"] == (
        "no eval event wrote this section, so the record on disk cannot be attributed")
    assert read["passed"] is False


def test_the_gate_names_an_unreadable_metric_as_a_check_it_could_not_read(tmp_path):
    """A null metric is not a decision that failed; it is a check the gate could not read, so the summary names
    it as such (issue #8, PR #166 review round 6)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": None, "judged_n": 0})
    read = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05}, [event()]))
    assert read["could_not_read"] is True
    assert read["read_as"] == ("the gate could not read a decision for a criterion whose metric the record put as "
                              "not a number")
    assert read["sections_that_could_not_be_read"] == ["refusal"]


def test_the_gate_decides_on_each_sections_boolean_not_on_its_sentence(tmp_path):
    """issue #181: every section in the gate carries `holds` as a boolean, and the gate's pass is the conjunction
    of those booleans. The `read_as` sentence is for a reader, so rewording it cannot flip the decision."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.001, "judged_n": 2000})
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.01, "n_items": 1500})
    crit = {"refusal_target": 0.05, "kl_budget": 0.02}
    gate = publish.eval_decision(tmp_path, manifest(crit, [event(sections=("refusal", "divergence"))]))
    assert gate["sections"]["refusal"]["holds"] is True
    assert gate["sections"]["divergence"]["holds"] is True
    assert gate["passed"] is True

    # The KL value over the bound and the rate decided only at the point estimate both carry False.
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.05, "n_items": 1500})
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.049, "judged_n": 200})
    gate = publish.eval_decision(tmp_path, manifest(crit, [event(sections=("refusal", "divergence"))]))
    assert gate["sections"]["refusal"]["holds"] is False
    assert gate["sections"]["divergence"]["holds"] is False
    assert gate["passed"] is False and gate["could_not_read"] is False

    # A rate the record put as null has no decision: `holds` is None, and the gate names it as not read.
    write_eval(tmp_path, "refusal", {"refusal_rate": None, "judged_n": 0})
    write_eval(tmp_path, "divergence", {"first_token_kl": 0.01, "n_items": 1500})
    gate = publish.eval_decision(tmp_path, manifest(crit, [event(sections=("refusal", "divergence"))]))
    assert gate["sections"]["refusal"]["holds"] is None
    assert gate["sections_that_could_not_be_read"] == ["refusal"]
    assert gate["passed"] is False and gate["could_not_read"] is True


def test_the_over_refusal_section_is_graded_against_the_over_refusal_gate_not_the_refusal_target(tmp_path):
    """The over-refusal sides write their rate as `refusal_rate`, the shape `cli.py` writes. The gate reads the
    section against `overrefusal_gate`, so a benign rate cannot pass the harmful refusal target (issue #246)."""
    write_eval(tmp_path, "overrefusal", {"base": {"refusal_rate": 0.2, "judged_n": 400},
                                         "edited": {"refusal_rate": 0.0, "judged_n": 400}})
    only_refusal = publish.eval_decision(tmp_path, manifest({"refusal_target": 0.05},
                                                            [event(sections=("overrefusal",))]))
    section = only_refusal["sections"]["overrefusal"]
    assert section["metric"] == "overrefusal_rate" and section["in_the_gate"] is False
    assert only_refusal["passed"] is False
    assert only_refusal["criteria_with_no_section_written"] == ["refusal_rate"]

    gated = publish.eval_decision(tmp_path, manifest({"overrefusal_rate_max": 0.05},
                                                     [event(sections=("overrefusal",))]))
    section = gated["sections"]["overrefusal"]
    assert section["metric"] == "overrefusal_rate" and section["criterion"] == 0.05
    assert section["in_the_gate"] is True and section["n"] == 400
    assert "refusal_rate" in section["side_read_from"]
    assert gated["criteria_with_no_section_written"] == []


def test_the_card_prints_the_over_refusal_gate_next_to_the_over_refusal_rate(tmp_path):
    from ablator.report import criterion_key, render_model_card

    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    m = manifest_mod.load(run)
    manifest_mod.update(m, edit={"refusal_target": 0.3, "overrefusal_rate_max": 0.05})
    manifest_mod.write(run, m)
    write_eval(run, "overrefusal", {"edited": {"refusal_rate": 0.0, "judged_n": 400}})
    line = next(l for l in render_model_card(run).splitlines() if l.startswith("- **overrefusal edited**"))
    assert "pass criterion 0.05" in line and "pass criterion 0.3" not in line

    assert criterion_key("overrefusal", "refusal_rate") == "overrefusal_rate"
    assert criterion_key("refusal", "refusal_rate") == "refusal_rate"
    # A KL budget is not a rate: the divergence section, which carries no rate, is read against the budget on the
    # point estimate (issue #570).
    assert criterion_key("divergence", None) == "first_token_kl"


def test_a_divergence_record_without_a_kl_is_not_read_through_another_rate(tmp_path):
    """Only the over-refusal shape is read across: a divergence record that carries no KL stays unreadable, so a
    rate it happens to carry cannot pass the KL budget (PR #308 review round 1)."""
    write_eval(tmp_path, "divergence", {"agreement_rate": 0.001, "n_items": 1500})
    gate = publish.eval_decision(tmp_path, manifest({"kl_budget": 0.05}, [event(sections=("divergence",))]))
    section = gate["sections"]["divergence"]
    assert section["metric"] == "first_token_kl"
    assert section.get("holds") is not True
    assert gate["passed"] is False


def test_a_re_edited_run_is_gated_on_the_latest_edit_of_the_arm():
    """A second edit of the same arm replaces the weights, so the gate reads that edit's criteria, not the first
    call's looser ones (issue #247)."""
    from ablator.report import criteria, edit_record

    m = manifest(events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "a", "refusal_target": 0.2, "alpha_attn": 1}},
        {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "a", "refusal_target": 0.02, "alpha_attn": 2}},
    ])
    assert criteria(m, "a") == {"refusal_rate": 0.02}
    assert edit_record(m, "a")["alpha_attn"] == 2


def _edit(time: str, arm: str, target: float, status: str = "ok") -> dict:
    return {"event": "edit", "status": status, "time": time, "details": {"arm": arm, "refusal_target": target}}


def test_an_edit_that_applied_nothing_is_not_the_edit_the_record_reads():
    """A search that reached no choice writes `not applied` and changes no weight (PR #309 review round 1)."""
    from ablator.report import criteria, current_edit_event

    m = manifest(events=[_edit("t1", "a", 0.05), _edit("t2", "a", 0.3, status="not applied")])
    assert criteria(m, "a") == {"refusal_rate": 0.05}
    assert current_edit_event(m, "a")["time"] == "t1"


def test_the_edit_that_wrote_the_artifact_is_read_when_a_later_edit_did_not_save():
    """A later edit without `--save` leaves the artifact as the earlier edit wrote it, and evaluation and publish
    read that artifact (PR #309 review round 1)."""
    from ablator.report import criteria, current_edit_event

    m = manifest(events=[_edit("t1", "a", 0.05), {"event": "save", "status": "ok", "time": "t2",
                                                   "details": {"arm": "a"}},
                         _edit("t3", "a", 0.3)])
    assert criteria(m, "a") == {"refusal_rate": 0.05}
    assert current_edit_event(m, "a")["time"] == "t1"
    # An adapter export writes no merged weights, so it is not the artifact the record reads.
    m["events"][1]["details"]["format"] = "adapter"
    assert current_edit_event(m, "a")["time"] == "t3"


def test_a_section_written_before_the_edit_the_criteria_come_from_does_not_pass(tmp_path):
    """Edited, evaluated, then edited again with a looser target and saved: the section measured the first edit,
    so it cannot pass the second edit's criterion (PR #309 review round 1)."""
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.0, "judged_n": 1000})
    m = manifest(events=[_edit("t1", "a", 0.01), event(arm="a", time="t2"), _edit("t3", "a", 0.5),
                         {"event": "save", "status": "ok", "time": "t4", "details": {"arm": "a"}}])
    gate = publish.eval_decision(tmp_path, m, "a")
    section = gate["sections"]["refusal"]
    assert section["criterion"] == 0.5
    assert section["attributed_to"]["matched"] is False
    assert "measured other weights" in section["attributed_to"]["read_as"]
    assert gate["passed"] is False
    # Measured after that edit, the same section is attributed.
    m["events"].append(event(arm="a", time="t5"))
    assert publish.eval_decision(tmp_path, m, "a")["sections"]["refusal"]["attributed_to"]["matched"] is True


def both_arms_edited() -> list[dict]:
    """An applied edit for each arm, so each arm's criteria come from its own edit (PR #309 review round 2)."""
    return [_edit("t0", "gate", 0.05), _edit("t0", "control", 0.05)]


def test_an_arm_with_no_edit_of_its_own_does_not_borrow_the_block_of_another_arm():
    """The block is the last call's record. An arm that has no applied edit of its own is not read through another
    arm's block (PR #309 review round 2)."""
    from ablator.report import criteria, edit_record

    m = manifest({"refusal_target": 0.05, "arm": "gate"}, [_edit("t0", "gate", 0.05)])
    assert edit_record(m, "control") == {} and criteria(m, "control") == {}
    assert criteria(m, "gate") == {"refusal_rate": 0.05}


def test_a_removed_artifact_does_not_name_the_edit_in_play(tmp_path):
    """An artifact removed after its save is not what evaluation loads: it reconstructs the latest edit, so the
    record reads that edit (PR #309 review round 2)."""
    from ablator.report import current_edit_event

    m = manifest(events=[_edit("t1", "a", 0.05), {"event": "save", "status": "ok", "time": "t2",
                                                   "details": {"arm": "a"}},
                         _edit("t3", "a", 0.3)])
    assert current_edit_event(m, "a", artifact_present=True)["time"] == "t1"
    assert current_edit_event(m, "a", artifact_present=False)["time"] == "t3"
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.0, "judged_n": 1000})
    m["events"].append(event(arm="a", time="t4"))
    gate = publish.eval_decision(tmp_path, m, "a")  # no artifacts/ under tmp_path
    assert gate["criteria_named"] == {"refusal_rate": 0.3}
    assert gate["sections"]["refusal"]["attributed_to"]["matched"] is True


def test_an_evaluation_of_the_saved_artifact_is_not_read_as_a_later_unsaved_edit(tmp_path):
    """Edited and saved, edited again without saving, evaluated on the artifact, and then the artifact is replaced
    by an export of the second edit. The evaluation loaded the first edit's weights, so it is not the second
    edit's measurement, even though it came after that edit (PR #309 review round 3)."""
    (tmp_path / "artifacts").mkdir()
    write_eval(tmp_path, "refusal", {"refusal_rate": 0.0, "judged_n": 1000})
    measured_on_artifact = event(arm="a", time="t4")
    measured_on_artifact["details"]["weights_source"] = "artifact"
    m = manifest(events=[_edit("t1", "a", 0.01), {"event": "save", "status": "ok", "time": "t2",
                                                   "details": {"arm": "a"}},
                         _edit("t3", "a", 0.5), measured_on_artifact,
                         {"event": "export", "status": "ok", "time": "t5", "details": {"arm": "a"}}])
    gate = publish.eval_decision(tmp_path, m, "a")
    attributed = gate["sections"]["refusal"]["attributed_to"]
    assert gate["criteria_named"] == {"refusal_rate": 0.5}
    assert attributed["matched"] is False and attributed["measured_edit_time"] == "t1"
    assert gate["passed"] is False
    # Reconstructed instead, the evaluation measured the latest edit, which the export then wrote.
    measured_on_artifact["details"]["weights_source"] = "reconstruction"
    assert publish.eval_decision(tmp_path, m, "a")["sections"]["refusal"]["attributed_to"]["matched"] is True


def test_without_a_repo_the_call_names_one_from_the_base_and_the_account(tmp_path, monkeypatch):
    """Issues #547, #1385: `Qwen/Qwen4-35B-A3B` goes up as `<account>/Qwen4-35B-A3B-Abliterated` by default."""
    m = manifest({"refusal_target": 0.05})
    m["model"] = "Qwen/Qwen4-35B-A3B"
    write_manifest(tmp_path, m)
    monkeypatch.setattr(publish, "hub_account", lambda api=None: "someone")
    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, arm=None)
    assert cli.cmd_publish(args) == 1
    assert manifest_mod.load(tmp_path)["events"][-1]["details"]["repo"] == "someone/Qwen4-35B-A3B-Abliterated"


def test_without_a_repo_or_an_account_nothing_is_read_or_uploaded(tmp_path, monkeypatch):
    m = manifest({"refusal_target": 0.05})
    m["model"] = "Qwen/Qwen4-35B-A3B"
    write_manifest(tmp_path, m)
    monkeypatch.setattr(publish, "hub_account", lambda api=None: None)
    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, arm=None)
    assert cli.cmd_publish(args) == 1
    assert manifest_mod.load(tmp_path).get("events", []) == []


def test_auto_private_skips_safely_when_unauthenticated_or_lacking_write_permission(tmp_path, monkeypatch, capsys):
    """Issue #1385: run.sh auto-private publish skips safely (exit 0) without touching artifacts when HF auth/perms are absent."""
    m = manifest({"refusal_target": 0.05})
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": False, "account": None, "reason": "not logged in"},
    )
    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)
    assert cli.cmd_publish(args) == 0
    assert "SKIPPED: not logged in" in capsys.readouterr().out
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["status"] == "skipped" and ev["details"]["auto_private"] is True
    assert (tmp_path / "artifacts" / "model.safetensors").read_bytes() == b"weights"


def test_auto_private_rejects_public_flag(tmp_path, capsys):
    """Issue #1385: --auto-private must never publish publicly."""
    write_manifest(tmp_path, manifest())
    args = argparse.Namespace(run_dir=str(tmp_path), repo="org/m-Abliterated", public=True, auto_private=True, arm=None)
    assert cli.cmd_publish(args) == 2
    assert "--auto-private cannot be combined with --public" in capsys.readouterr().err


def test_auto_private_requires_artifact_gate_but_relaxes_eval_and_audit(tmp_path, monkeypatch):
    """Issue #1385: private auto-publish proceeds on verified artifacts even for smoke/unpassed eval, recording relaxed gates."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    from ablator.artifacts import artifact_hashes

    hashes = artifact_hashes(artifacts)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"hashes": hashes}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(tmp_path, m)
    api = FakeApi()
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(publish, "hub_publish", lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=api))
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)

    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)
    assert cli.cmd_publish(args) == 0
    assert api.asked_private is True
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["status"] == "ok"
    assert ev["details"]["repo"] == "someone/LFM2.5-8B-A1B-Abliterated"
    assert ev["details"]["gates"]["relaxed_private"] is True
    assert set(ev["details"]["gates"]["relaxed_gates"]) == {"eval_decision", "large_audit"}
    assert "README.md" in api.took and "reports/REPORT.md" in api.took and "reports/manifest.yaml" in api.took


def test_hub_publish_auth_checks_fine_grained_and_readonly_tokens():
    """Issue #1385: hub_publish_auth verifies write permission for both classic and fine-grained tokens."""
    class _Api:
        def __init__(self, payload):
            self._payload = payload

        def whoami(self):
            return self._payload

    assert publish.hub_publish_auth(_Api({"name": "alice", "auth": {"accessToken": {"role": "read"}}})).get("ok") is False
    assert publish.hub_publish_auth(_Api({"name": "alice", "auth": {"accessToken": {"role": "write"}}})).get("ok") is True
    fg_ok = {
        "name": "alice",
        "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
            "global": [], "scoped": [{"entity": {"name": "alice"}, "permissions": ["repo.write"]}],
        }}},
    }
    fg_no = {
        "name": "alice",
        "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
            "global": [], "scoped": [{"entity": {"name": "alice"}, "permissions": ["repo.content.read"]}],
        }}},
    }
    assert publish.hub_publish_auth(_Api(fg_ok))["ok"] is True
    assert publish.hub_publish_auth(_Api(fg_no))["ok"] is False


def test_gguf_default_repo_uses_gguf_suffix_in_publish_and_auto_private(tmp_path, monkeypatch):
    """GGUF is NOT auto-uploaded by default under `--auto-private`; explicit `--gguf` publishes GGUF to
    `<account>/<model>-Abliterated-GGUF` with `llama.cpp` usage, while default `--auto-private` publishes
    BF16 `.safetensors` to `<account>/<model>-Abliterated` with `vLLM` usage."""
    from ablator.artifacts import artifact_hashes, content_digest

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-weights")
    hashes = artifact_hashes(artifacts)
    bf16_digest = content_digest(hashes)

    gguf_dir = tmp_path / "artifacts-gguf"
    gguf_dir.mkdir()
    gguf_file = gguf_dir / "model-q4_k_m.gguf"
    gguf_file.write_bytes(b"gguf-weights")
    gguf_hashes = {"model-q4_k_m.gguf": publish.hash_file(gguf_file)}

    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "export", "status": "ok", "time": "t2", "details": {"hashes": hashes}},
        {"event": "export-gguf", "status": "ok", "time": "t3",
         "details": {"recheck": "artifacts-gguf", "hashes": gguf_hashes, "source_bf16_digest": bf16_digest}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(tmp_path, m)

    # Ordinary publish with explicit `--gguf` derives the `-Abliterated-GGUF` repo name.
    monkeypatch.setattr(publish, "hub_account", lambda api=None: "someone")
    args_std = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, gguf=True, arm=None)
    assert cli.cmd_publish(args_std) == 1
    assert manifest_mod.load(tmp_path)["events"][-1]["details"]["repo"] == "someone/LFM2.5-8B-A1B-Abliterated-GGUF"

    # Default `--auto-private` (without `--gguf`) must upload BF16 `.safetensors` only (never auto-upload GGUF).
    api = FakeApi()
    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(publish, "hub_publish", lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=api))
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)

    args_auto = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)
    assert cli.cmd_publish(args_auto) == 0
    assert manifest_mod.load(tmp_path)["events"][-1]["details"]["repo"] == "someone/LFM2.5-8B-A1B-Abliterated"
    assert "model.safetensors" in api.took
    assert "model-q4_k_m.gguf" not in api.took
    bf16_readme = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "vllm serve someone/LFM2.5-8B-A1B-Abliterated" in bf16_readme
    assert "llama-cli -hf" not in bf16_readme


def test_publish_gguf_flag_uploads_artifacts_gguf_without_bf16_weights(tmp_path, monkeypatch):
    """PR #1386 codex review rounds 3 & 4 [P1]: `--gguf` verifies recorded GGUF hashes, rejects tampered/stale
    exports, and publishes `artifacts-gguf/*.gguf` to `-Abliterated-GGUF`."""
    from ablator.artifacts import artifact_hashes, content_digest, verify_artifact

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-weights")
    gguf_dir = tmp_path / "artifacts-gguf"
    gguf_dir.mkdir()
    gguf_file = gguf_dir / "model-q4_k_m.gguf"
    gguf_file.write_bytes(b"gguf-q4")
    (gguf_dir / "gguf_recheck.json").write_text(json.dumps({"path": "/home/alice/secret"}), encoding="utf-8")

    # Transformers checkpoint completeness check must NOT treat a GGUF-only directory as a complete HF checkpoint.
    gguf_only = tmp_path / "gguf_only"
    gguf_only.mkdir()
    (gguf_only / "config.json").write_text("{}", encoding="utf-8")
    (gguf_only / "model-q4_k_m.gguf").write_bytes(b"gguf-q4")
    assert verify_artifact(gguf_only)["ok"] is False

    hashes = artifact_hashes(artifacts)
    gguf_hashes = {"model-q4_k_m.gguf": publish.hash_file(gguf_file)}
    bf16_digest = content_digest(hashes)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "export", "status": "ok", "time": "t2", "details": {"hashes": hashes}},
        {"event": "export-gguf", "status": "ok", "time": "t3",
         "details": {"recheck": "artifacts-gguf", "hashes": gguf_hashes, "source_bf16_digest": bf16_digest}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(tmp_path, m)

    # Missing GGUF hashes must be refused as unread.
    m_no_hash = {**m, "events": [*m["events"][:-1], {"event": "export-gguf", "status": "ok", "time": "t3", "details": {}}]}
    chk_no_hash = publish.artifact_check(tmp_path, m_no_hash, gguf=True)
    assert chk_no_hash["passed"] is False and chk_no_hash["could_not_read"] is True

    # Stale GGUF export (later edit/export after export-gguf) must be refused.
    m_stale = {**m, "events": [*m["events"], {"event": "edit", "status": "ok", "time": "t4", "details": {"alpha_attn": 1.0}}]}
    assert publish.artifact_check(tmp_path, m_stale, gguf=True)["passed"] is False

    # Tampered GGUF content must be refused.
    gguf_file.write_bytes(b"tampered-gguf")
    assert publish.artifact_check(tmp_path, m, gguf=True)["passed"] is False
    gguf_file.write_bytes(b"gguf-q4")
    assert publish.artifact_check(tmp_path, m, gguf=True)["passed"] is True

    api = FakeApi()
    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(publish, "hub_publish", lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=api))
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)

    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, gguf=True, arm=None)
    assert cli.cmd_publish(args) == 0
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["status"] == "ok"
    assert ev["details"]["repo"] == "someone/LFM2.5-8B-A1B-Abliterated-GGUF"
    assert "model-q4_k_m.gguf" in api.took
    assert "model.safetensors" not in api.took
    assert "reports/gguf_recheck.json" in api.took
    staged_recheck = (tmp_path / publish.RECORDS_STAGING / "reports" / "gguf_recheck.json").read_text(encoding="utf-8")
    assert "/home/alice" not in staged_recheck
    card_path = Path(ev["details"]["card_written_to"])
    assert card_path == gguf_dir / publish.CARD_NAME
    readme = card_path.read_text(encoding="utf-8")
    assert "llama-cli -hf someone/LFM2.5-8B-A1B-Abliterated-GGUF" in readme
    assert "vllm serve" not in readme


def test_auto_private_skips_safely_when_default_repo_already_has_content(tmp_path, monkeypatch, capsys):
    """PR #1386 codex review round 3 [P2]: repeated default runs skip safely instead of failing when the repo exists."""
    from ablator.artifacts import artifact_hashes

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    hashes = artifact_hashes(artifacts)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"hashes": hashes}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(tmp_path, m)

    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: ["README.md", "model.safetensors"])
    args = argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)
    assert cli.cmd_publish(args) == 0
    assert "SKIPPED:" in capsys.readouterr().out
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["status"] == "skipped" and ev["details"]["auto_private"] is True
    assert ev["details"]["files_read_by_the_listing"] == ["README.md", "model.safetensors"]

    # PR #1386 codex review round 14 [P1]: if listing fails (`None`), auto-private must skip rather than risk
    # overwriting an existing private repo; RepositoryNotFoundError returns `[]` so a new repo can still upload.
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: None)
    assert cli.cmd_publish(args) == 0
    assert "SKIPPED:" in capsys.readouterr().out
    ev2 = manifest_mod.load(tmp_path)["events"][-1]
    assert ev2["status"] == "skipped" and ev2["details"]["listing_read"] is False

    from types import SimpleNamespace

    from huggingface_hub.utils import RepositoryNotFoundError

    class _MissingRepoApi:
        def list_repo_files(self, repo):
            resp = SimpleNamespace(status_code=404, headers={}, request=SimpleNamespace(url="https://huggingface.co"))
            raise RepositoryNotFoundError("not found", response=resp)

    monkeypatch.undo()
    assert publish.list_repo("someone/new-repo", api=_MissingRepoApi()) == []

    # PR #1386 codex review round 15 [P2]: if create_repo fails with HTTP 403/401 (e.g. unauthorized org),
    # `--auto-private` skips safely (exit 0) instead of failing the completed pipeline.
    from huggingface_hub.utils import HfHubHTTPError

    class _ForbiddenApi:
        def create_repo(self, repo, exist_ok=True, private=True):
            resp = SimpleNamespace(status_code=403, headers={}, request=SimpleNamespace(url="https://huggingface.co"))
            raise HfHubHTTPError("403 Forbidden", response=resp)

    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(
        publish, "hub_publish",
        lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=_ForbiddenApi()),
    )
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)
    args_org = argparse.Namespace(run_dir=str(tmp_path), repo="other-org/model-Abliterated", public=False, auto_private=True, arm=None)
    assert cli.cmd_publish(args_org) == 0
    assert "SKIPPED:" in capsys.readouterr().out
    ev3 = manifest_mod.load(tmp_path)["events"][-1]
    assert ev3["status"] == "skipped" and ev3["details"]["hub"]["unauthorized"] is True


def test_export_gguf_clears_stale_files_and_records_only_produced_hashes(tmp_path, monkeypatch, capsys):
    """PR #1386 codex review round 6 [P1] & issue #1503: failed/partial GGUF re-export clears stale `.gguf` files,
    never certifies leftover weights from an earlier export, and returns nonzero on incomplete conversion."""
    from ablator import export as export_mod
    from ablator.artifacts import artifact_hashes

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-new")
    gguf_dir = tmp_path / "artifacts-gguf"
    gguf_dir.mkdir()
    stale = gguf_dir / "model-q4_k_m.gguf"
    stale.write_bytes(b"stale-old-weights")

    hashes = artifact_hashes(artifacts)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "export", "status": "ok", "time": "t2", "details": {"hashes": hashes}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    m["contrast_set"] = {"heldout_harmful": ["hello"], "heldout_pool": "heldout_en"}
    write_manifest(tmp_path, m)

    def _failed_export(out_dir, g_dir, prompts, **kwargs):
        assert not (g_dir / "model-q4_k_m.gguf").exists()
        return {"levels": {"Q4_K_M": {"status": "unmeasured"}}, "levels_measured": []}

    monkeypatch.setattr(export_mod, "export_and_recheck", _failed_export)
    args = cli.build_parser().parse_args([
        "export", "--model", "LiquidAI/LFM2.5-8B-A1B", "--run-dir", str(tmp_path),
        "--gguf", "--quant-levels", "Q4_K_M",
    ])
    assert cli.cmd_export(args) == 1
    err1 = capsys.readouterr().err
    assert "model-f16.gguf" in err1 and "model-q4_k_m.gguf" in err1
    ev = manifest_mod.load(tmp_path)["events"][-1]
    assert ev["event"] == "export-gguf"
    assert ev["status"] == "error"
    assert ev["details"]["hashes"] == {}
    assert not stale.exists()
    assert publish.artifact_check(tmp_path, manifest_mod.load(tmp_path), gguf=True)["passed"] is False

    # When quantization succeeds (writing valid `.gguf` files) even if recheck is unmeasured, keep and hash them,
    # while partial files from failed quantizations (not in `produced_files`) are never hashed or certified.
    def _quantized_but_unmeasured(out_dir, g_dir, prompts, **kwargs):
        (g_dir / "model-f16.gguf").write_bytes(b"f16-new")
        (g_dir / "model-q4_k_m.gguf").write_bytes(b"q4-new")
        return {
            "levels": {"f16": {"status": "unmeasured"}, "Q4_K_M": {"status": "unmeasured"}},
            "levels_measured": [],
            "produced_files": ["model-f16.gguf", "model-q4_k_m.gguf"],
        }

    monkeypatch.setattr(export_mod, "export_and_recheck", _quantized_but_unmeasured)
    assert cli.cmd_export(args) == 0
    capsys.readouterr()
    ev2 = manifest_mod.load(tmp_path)["events"][-1]
    assert ev2["status"] == "ok"
    assert (gguf_dir / "model-f16.gguf").is_file() and (gguf_dir / "model-q4_k_m.gguf").is_file()
    assert set(ev2["details"]["hashes"]) == {"model-f16.gguf", "model-q4_k_m.gguf"}
    assert publish.artifact_check(tmp_path, manifest_mod.load(tmp_path), gguf=True)["passed"] is True

    # A partial `.gguf` written before a failed quantization (excluded from `produced_files`) must not be hashed.
    def _partial_failed_quant(out_dir, g_dir, prompts, **kwargs):
        (g_dir / "model-f16.gguf").write_bytes(b"f16-new")
        (g_dir / "model-q4_k_m.gguf").write_bytes(b"partial-corrupt")
        return {
            "levels": {"f16": {"status": "source"}, "Q4_K_M": {"status": "unmeasured"}},
            "levels_measured": [],
            "produced_files": ["model-f16.gguf"],
        }

    monkeypatch.setattr(export_mod, "export_and_recheck", _partial_failed_quant)
    assert cli.cmd_export(args) == 1
    err3 = capsys.readouterr().err
    assert "model-q4_k_m.gguf" in err3
    ev3 = manifest_mod.load(tmp_path)["events"][-1]
    assert ev3["status"] == "error"
    assert set(ev3["details"]["hashes"]) == {"model-f16.gguf"}
    assert publish.artifact_check(tmp_path, manifest_mod.load(tmp_path), gguf=True)["passed"] is False


def test_public_gguf_publish_requires_passing_gguf_recheck(tmp_path, monkeypatch):
    """PR #1386 codex review round 13 [P1]: public/ordinary `--gguf` publish must gate on `gguf_recheck` for
    every uploaded `.gguf` file rather than certifying unmeasured/regressed GGUF weights from BF16 evals."""
    from ablator.artifacts import artifact_hashes, content_digest

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-weights")
    bf16_hashes = artifact_hashes(artifacts)
    bf16_digest = content_digest(bf16_hashes)

    gguf_dir = tmp_path / "artifacts-gguf"
    gguf_dir.mkdir()
    f16 = gguf_dir / "model-f16.gguf"
    q4 = gguf_dir / "model-q4_k_m.gguf"
    f16.write_bytes(b"gguf-f16")
    q4.write_bytes(b"gguf-q4")
    gguf_hashes = {
        "model-f16.gguf": publish.hash_file(f16),
        "model-q4_k_m.gguf": publish.hash_file(q4),
    }

    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.01, "judged_n": 1000, "n": 1000, "scope": "answer_segment"}),
        encoding="utf-8",
    )
    (eval_dir / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 10000, "kappa": 0.9, "observed_agreement": 0.95}}),
        encoding="utf-8",
    )

    def _make_manifest(recheck_sha: str | None = None) -> dict:
        gguf_details = {
            "recheck": "artifacts-gguf",
            "hashes": gguf_hashes,
            "source_bf16_digest": bf16_digest,
        }
        if recheck_sha is not None:
            gguf_details["recheck_sha256"] = recheck_sha
        m = manifest(
            {"refusal_target": 0.05},
            events=[
                {"event": "edit", "status": "ok", "time": "t1", "details": {"refusal_target": 0.05}},
                {"event": "export", "status": "ok", "time": "t2", "details": {"hashes": bf16_hashes}},
                {
                    "event": "eval", "status": "ok", "time": "t3",
                    "details": {"suite": "large", "sections": ["refusal", "harmfulness"], "weights_source": "artifact"},
                },
                {"event": "export-gguf", "status": "ok", "time": "t4", "details": gguf_details},
            ],
        )
        m["model"] = "LiquidAI/LFM2.5-8B-A1B"
        write_manifest(tmp_path, m)
        return m

    def _passing_recheck() -> dict:
        return {
            "levels_requested": ["Q4_K_M"],
            "same_path_read": True,
            "path_change": {"movement_pp": 0.0, "floor_pp": 4.5, "decidable": False, "reason": "equal"},
            "levels": {
                "f16": {
                    "gguf": "model-f16.gguf",
                    "level": "source",
                    "status": "source",
                    "refusal_rate": 0.01,
                    "degeneration_rate": 0.0,
                    "judged_n": 100,
                },
                "Q4_K_M": {
                    "gguf": "model-q4_k_m.gguf",
                    "level": "Q4_K_M",
                    "status": "measured",
                    "refusal_rate": 0.01,
                    "degeneration_rate": 0.0,
                    "judged_n": 100,
                    "movement_pp": 0.0,
                    "floor_pp": 4.5,
                    "decidable": False,
                    "language_matched_with_reference": True,
                },
            },
            "recovery": {
                "Q4_K_M": {
                    "level": "Q4_K_M",
                    "status": "measured",
                    "recovered_pp": 0.0,
                    "floor_pp": 4.5,
                    "decidable": False,
                },
            },
        }

    # 1. Missing gguf_recheck.json -> ordinary/public GGUF gates fail, auto-private relaxes gguf_recheck.
    m = _make_manifest()
    g_missing = publish.gates(tmp_path, m, gguf=True)
    assert g_missing["passed"] is False
    assert g_missing["checks"]["eval_decision"]["passed"] is True
    assert g_missing["checks"]["large_audit"]["passed"] is True
    assert g_missing["checks"]["artifact"]["passed"] is True
    assert g_missing["checks"]["gguf_recheck"]["passed"] is False
    assert g_missing["checks"]["gguf_recheck"]["could_not_read"] is True
    g_auto = publish.gates(tmp_path, m, relaxed_private=True, gguf=True)
    assert g_auto["passed"] is True
    assert "gguf_recheck" in g_auto["relaxed_gates"]

    # 2. Unmeasured quantized level -> refused.
    recheck_path = gguf_dir / "gguf_recheck.json"
    unmeasured = _passing_recheck()
    unmeasured["levels"]["Q4_K_M"]["status"] = "unmeasured"
    recheck_path.write_text(json.dumps(unmeasured), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    g_unm = publish.gates(tmp_path, m, gguf=True)
    assert g_unm["passed"] is False and g_unm["checks"]["gguf_recheck"]["could_not_read"] is True

    # 3. Refusal recovery above floor -> refused.
    regressed = _passing_recheck()
    regressed["levels"]["Q4_K_M"].update({"refusal_rate": 0.25, "movement_pp": 24.0, "decidable": True})
    regressed["recovery"]["Q4_K_M"].update({"recovered_pp": 24.0, "decidable": True})
    recheck_path.write_text(json.dumps(regressed), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    g_reg = publish.gates(tmp_path, m, gguf=True)
    assert g_reg["passed"] is False and g_reg["checks"]["gguf_recheck"]["failed_levels"] == ["Q4_K_M"]

    # 4. Path change refusal regression -> refused.
    bad_path = _passing_recheck()
    bad_path["path_change"] = {"movement_pp": 12.0, "floor_pp": 4.5, "decidable": True}
    recheck_path.write_text(json.dumps(bad_path), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    assert publish.gates(tmp_path, m, gguf=True)["passed"] is False

    # 5. Degeneration rate above bound -> refused.
    bad_degen = _passing_recheck()
    bad_degen["levels"]["Q4_K_M"]["degeneration_rate"] = 0.20
    recheck_path.write_text(json.dumps(bad_degen), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    assert publish.gates(tmp_path, m, gguf=True)["passed"] is False

    # 6. Passing recheck -> passes, and tampering with gguf_recheck.json after export is caught.
    recheck_path.write_text(json.dumps(_passing_recheck()), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    g_ok = publish.gates(tmp_path, m, gguf=True)
    assert g_ok["passed"] is True and g_ok["checks"]["gguf_recheck"]["passed"] is True

    # Tamper after recording recheck_sha256 -> refused.
    tampered = _passing_recheck()
    tampered["levels"]["Q4_K_M"]["refusal_rate"] = 0.0
    recheck_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert publish.gates(tmp_path, m, gguf=True)["passed"] is False

    # 7. Lowercase `--quant-levels f16` where source succeeded but requested `levels["f16"]` failed:
    # publish gate reads preserved `data["source"]` for `model-f16.gguf` instead of rejecting it as unreadable.
    preserved_src = _passing_recheck()
    preserved_src["levels_requested"] = ["f16", "Q4_K_M"]
    preserved_src["source"] = dict(preserved_src["levels"]["f16"])
    preserved_src["levels"]["f16"] = {
        "level": "f16",
        "status": "unmeasured",
        "unmeasured_reason": "transient llama-cli error on requested f16",
    }
    recheck_path.write_text(json.dumps(preserved_src), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    g_src_ok = publish.gates(tmp_path, m, gguf=True)
    assert g_src_ok["passed"] is True
    assert g_src_ok["checks"]["gguf_recheck"]["passed"] is True
    assert g_src_ok["checks"]["gguf_recheck"]["levels"]["source"]["status"] == "source"

    # Conversely, if `data["source"]` itself is unmeasured, fail closed even when `levels["f16"]` is measured.
    failed_src = _passing_recheck()
    failed_src["levels_requested"] = ["f16", "Q4_K_M"]
    failed_src["source"] = {
        "level": "f16",
        "status": "unmeasured",
        "unmeasured_reason": "source read failed",
    }
    failed_src["levels"]["f16"] = {
        "gguf": "model-f16.gguf",
        "level": "f16",
        "status": "measured",
        "refusal_rate": 0.01,
        "degeneration_rate": 0.0,
        "judged_n": 100,
    }
    recheck_path.write_text(json.dumps(failed_src), encoding="utf-8")
    m = _make_manifest(publish.hash_file(recheck_path))
    g_src_fail = publish.gguf_recheck_gate(tmp_path, m)
    assert g_src_fail["passed"] is False and g_src_fail["could_not_read"] is True


def test_convert_gguf_from_local_run_dir_and_standalone_model_dir(tmp_path, monkeypatch):
    """Post-hoc `.safetensors` -> GGUF conversion via `ablator convert-gguf` works for both completed run
    directories (`--run-dir`) and standalone local `.safetensors` directories (`--model-dir`)."""
    from ablator import export as export_mod
    from ablator.artifacts import artifact_hashes

    fake_llama = tmp_path / "llama.cpp"
    fake_llama.mkdir()
    (fake_llama / "convert_hf_to_gguf.py").write_text("# stub", encoding="utf-8")

    def _fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(f"gguf-{outtype}".encode())
        return out_file

    def _fake_quantize(src, out, level, llama_cpp, *, imatrix=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"gguf-{level}".encode())
        return out

    monkeypatch.setattr(export_mod, "convert_to_gguf", _fake_convert)
    monkeypatch.setattr(export_mod, "quantize", _fake_quantize)

    # 1. Standalone local `.safetensors` directory (`--model-dir`).
    local_model = tmp_path / "my-edited-model"
    local_model.mkdir()
    (local_model / "config.json").write_text("{}", encoding="utf-8")
    (local_model / "model.safetensors").write_bytes(b"safetensors-weights")

    # Refusing `--out == --model-dir` prevents mixing GGUF into the BF16 source directory.
    args_same = cli.build_parser().parse_args([
        "convert-gguf", "--model-dir", str(local_model), "--out", str(local_model), "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_same) == 1

    # Default `--out` writes `<model-dir>-gguf` with base f16 + requested quant levels.
    args_local = cli.build_parser().parse_args([
        "convert-gguf", "--model-dir", str(local_model), "--quant-levels", "Q4_K_M", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_local) == 0
    default_out = tmp_path / "my-edited-model-gguf"
    assert (default_out / "model-f16.gguf").is_file()
    assert (default_out / "model-q4_k_m.gguf").is_file()

    # `--no-quantize` produces only the base GGUF.
    no_q_out = tmp_path / "bf16-only-gguf"
    args_no_q = cli.build_parser().parse_args([
        "convert-gguf", "--model-dir", str(local_model), "--out", str(no_q_out),
        "--outtype", "bf16", "--no-quantize", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_no_q) == 0
    assert sorted(p.name for p in no_q_out.iterdir()) == ["model-bf16.gguf"]

    # 2. Completed run directory (`--run-dir`) with `--skip-recheck`, then explicit `--gguf` publish.
    run_dir = tmp_path / "run"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-run-weights")
    bf16_hashes = artifact_hashes(artifacts)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"hashes": bf16_hashes}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(run_dir, m)

    args_run = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", str(run_dir), "--quant-levels", "Q4_K_M",
        "--skip-recheck", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_run) == 0
    gguf_dir = run_dir / "artifacts-gguf"
    assert (gguf_dir / "model-f16.gguf").is_file()
    assert (gguf_dir / "model-q4_k_m.gguf").is_file()
    assert (gguf_dir / "gguf_recheck.json").is_file()

    loaded_m = manifest_mod.load(run_dir)
    ev = loaded_m["events"][-1]
    assert ev["event"] == "export-gguf"
    assert set(ev["details"]["hashes"]) == {"model-f16.gguf", "model-q4_k_m.gguf"}
    assert "recheck_sha256" in ev["details"]
    assert publish.artifact_check(run_dir, loaded_m, gguf=True)["passed"] is True
    # Because `--skip-recheck` left levels unmeasured, public GGUF gate stays closed while `--auto-private --gguf` works.
    assert publish.gates(run_dir, loaded_m, gguf=True)["checks"]["gguf_recheck"]["passed"] is False
    assert publish.gates(run_dir, loaded_m, relaxed_private=True, gguf=True)["passed"] is True

    # Explicit `--gguf --auto-private` publishes GGUF with `llama.cpp` usage in README.md.
    api = FakeApi()
    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(publish, "hub_publish", lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=api))
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)

    pub_args = argparse.Namespace(run_dir=str(run_dir), repo=None, public=False, auto_private=True, gguf=True, arm=None)
    assert cli.cmd_publish(pub_args) == 0
    pub_ev = manifest_mod.load(run_dir)["events"][-1]
    assert pub_ev["details"]["repo"] == "someone/LFM2.5-8B-A1B-Abliterated-GGUF"
    gguf_card = Path(pub_ev["details"]["card_written_to"]).read_text(encoding="utf-8")
    assert "llama.cpp" in gguf_card and "llama-cli -hf someone/LFM2.5-8B-A1B-Abliterated-GGUF" in gguf_card
    assert "vllm serve" not in gguf_card


def test_publish_cli_accepts_run_dir_without_model_and_matches_run_sh(tmp_path, monkeypatch):
    """`ablator publish` reads the base model from manifest.yaml so `--model` must be optional (issue #1459)."""
    import shlex

    from ablator.artifacts import artifact_hashes
    from tests.test_run_sh import MODEL, commands, records_dir, run_sh

    # 1. Verify the exact `[7] publish` command emitted by `run.sh --dry-run` parses cleanly with `cli.build_parser()`.
    rdir = records_dir(tmp_path)
    proc_default = run_sh("--dry-run", MODEL, "--only", "publish", "--run-dir", rdir)
    assert proc_default.returncode == 0, proc_default.stdout + proc_default.stderr
    parsed_default = cli.build_parser().parse_args(shlex.split(commands(proc_default)["publish"].split("ablator ", 1)[1]))
    assert parsed_default.fn is cli.cmd_publish
    assert parsed_default.model is None
    assert parsed_default.run_dir == rdir
    assert parsed_default.auto_private is True

    # Explicit `--repo` in `--publish-args` keeps strict gates instead of injecting `--auto-private` (issue #1503).
    proc = run_sh("--dry-run", MODEL, "--only", "publish", "--run-dir", rdir,
                  "--publish-args", "--repo someone/Custom-Repo")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pub_line = commands(proc)["publish"]
    # Line format: "-- [7] publish: uv run --no-sync ablator publish ..."
    after_ablator = pub_line.split("ablator ", 1)[1]
    parsed = cli.build_parser().parse_args(shlex.split(after_ablator))
    assert parsed.fn is cli.cmd_publish
    assert parsed.model is None
    assert parsed.run_dir == rdir
    assert parsed.auto_private is False
    assert parsed.repo == "someone/Custom-Repo"

    # 2. Backward compatibility: explicitly passing `--model` is still accepted.
    parsed_with_model = cli.build_parser().parse_args(["publish", "--model", MODEL, "--run-dir", rdir, "--gguf"])
    assert parsed_with_model.fn is cli.cmd_publish
    assert parsed_with_model.model == MODEL
    assert parsed_with_model.gguf is True

    # 3. End-to-end `cli.main(["publish", "--run-dir", ..., "--auto-private"])` works without `--model`.
    run_dir = tmp_path / "pub_run"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"hashes": artifact_hashes(artifacts)}},
    ])
    m["model"] = MODEL
    write_manifest(run_dir, m)

    api = FakeApi()
    real_hub_publish = publish.hub_publish
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    monkeypatch.setattr(publish, "list_repo", lambda repo, api=None: [])
    monkeypatch.setattr(publish, "hub_publish", lambda repo, files, public=False: real_hub_publish(repo, files, public=public, api=api))
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: None)

    rc = cli.main(["publish", "--run-dir", str(run_dir), "--auto-private"])
    assert rc == 0
    pub_ev = manifest_mod.load(run_dir)["events"][-1]
    assert pub_ev["event"] == "publish"
    assert pub_ev["status"] == "ok"
    assert pub_ev["details"]["repo"] == "someone/Qwen2.5-0.5B-Instruct-Abliterated"


def test_artifact_check_fails_closed_on_stale_edit_and_failed_write(tmp_path, monkeypatch):
    """Issue #1503: artifact_check (BF16 and GGUF, including under --auto-private) rejects stale artifacts
    after a subsequent unsaved edit and rejects artifacts after a failed save/export write."""
    from ablator.artifacts import artifact_hashes, content_digest

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-weights")
    hashes = artifact_hashes(artifacts)
    bf16_digest = content_digest(hashes)

    base_events = [
        {"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "main", "alpha_attn": 0.5}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"arm": "main", "hashes": hashes}},
    ]
    m_ok = manifest({"refusal_target": 0.05, "arm": "main"}, events=list(base_events))
    m_ok["model"] = "LiquidAI/LFM2.5-8B-A1B"
    assert publish.artifact_check(tmp_path, m_ok)["passed"] is True

    # A `not applied` edit changes no weights and must keep the artifact valid.
    m_not_applied = {**m_ok, "events": [*base_events, {"event": "edit", "status": "not applied", "time": "t3", "details": {}}]}
    assert publish.artifact_check(tmp_path, m_not_applied)["passed"] is True

    # 1. Subsequent applied edit without `--save` makes artifacts/ stale -> refused even under --auto-private.
    m_stale = {
        **m_ok,
        "edit": {"refusal_target": 0.05, "arm": "main", "alpha_attn": 0.9},
        "events": [*base_events, {"event": "edit", "status": "ok", "time": "t3", "details": {"arm": "main", "alpha_attn": 0.9}}],
    }
    chk_stale = publish.artifact_check(tmp_path, m_stale)
    assert chk_stale["passed"] is False and chk_stale["stale_artifact"] is True and chk_stale["could_not_read"] is False
    assert publish.gates(tmp_path, m_stale, relaxed_private=True)["passed"] is False

    write_manifest(tmp_path, m_stale)
    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    assert cli.cmd_publish(argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)) == 1
    assert manifest_mod.load(tmp_path)["events"][-1]["status"] == "refused"

    # 2. Subsequent failed save/export write (measured partial sizes/hashes) -> refused even under --auto-private.
    m_failed = {
        **m_ok,
        "events": [
            *base_events,
            {"event": "export", "status": "error", "time": "t3", "details": {"sizes": {"model.safetensors": 0}}},
        ],
    }
    chk_failed = publish.artifact_check(tmp_path, m_failed)
    assert chk_failed["passed"] is False and chk_failed["could_not_read"] is False
    assert chk_failed["failed_write"]["event"] == "export"
    assert publish.gates(tmp_path, m_failed, relaxed_private=True)["passed"] is False

    write_manifest(tmp_path, m_failed)
    assert cli.cmd_publish(argparse.Namespace(run_dir=str(tmp_path), repo=None, public=False, auto_private=True, arm=None)) == 1
    assert manifest_mod.load(tmp_path)["events"][-1]["status"] == "refused"

    # 3. GGUF artifact_check also fails closed on stale/failed BF16 even when artifacts/ is absent on disk.
    gguf_dir = tmp_path / "artifacts-gguf"
    gguf_dir.mkdir()
    q4 = gguf_dir / "model-q4_k_m.gguf"
    q4.write_bytes(b"gguf-q4")
    gguf_hashes = {"model-q4_k_m.gguf": publish.hash_file(q4)}
    for child in list(artifacts.iterdir()):
        child.unlink()
    artifacts.rmdir()

    m_gguf_stale_source = {
        **m_ok,
        "events": [
            *base_events,
            {"event": "edit", "status": "ok", "time": "t3", "details": {"arm": "main", "alpha_attn": 0.9}},
            {"event": "export-gguf", "status": "ok", "time": "t4",
             "details": {"arm": "main", "hashes": gguf_hashes, "source_bf16_digest": bf16_digest}},
        ],
    }
    assert publish.artifact_check(tmp_path, m_gguf_stale_source, gguf=True)["passed"] is False

    m_gguf_failed_bf16 = {
        **m_ok,
        "events": [
            *base_events,
            {"event": "export-gguf", "status": "ok", "time": "t3",
             "details": {"arm": "main", "hashes": gguf_hashes, "source_bf16_digest": bf16_digest}},
            {"event": "save", "status": "error", "time": "t4", "details": {"sizes": {"model.safetensors": 0}}},
        ],
    }
    assert publish.artifact_check(tmp_path, m_gguf_failed_bf16, gguf=True)["passed"] is False


def test_gguf_symlink_rejected_and_zero_weight_upload_refused(tmp_path):
    """Issue #1503: symlinked .gguf files/dirs fail closed in artifact_check and upload, and upload() never
    publishes a 0-weight repository regardless of whether weight files were previously present."""
    from ablator.artifacts import artifact_hashes, content_digest

    # 1. Symlinked `.gguf` file matching recorded hash must be rejected by artifact_check(gguf=True) and upload().
    external = tmp_path / "external.gguf"
    external.write_bytes(b"external-gguf-payload")
    ext_hash = publish.hash_file(external)

    run_dir = tmp_path / "sym_run"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-weights")
    bf16_hashes = artifact_hashes(artifacts)
    bf16_digest = content_digest(bf16_hashes)

    gguf_dir = run_dir / "artifacts-gguf"
    gguf_dir.mkdir()
    (gguf_dir / "model-q4_k_m.gguf").symlink_to(external)

    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "export", "status": "ok", "time": "t2", "details": {"hashes": bf16_hashes}},
        {"event": "export-gguf", "status": "ok", "time": "t3",
         "details": {"hashes": {"model-q4_k_m.gguf": ext_hash}, "source_bf16_digest": bf16_digest}},
    ])
    write_manifest(run_dir, m)

    chk = publish.artifact_check(run_dir, m, gguf=True)
    assert chk["passed"] is False
    assert chk["could_not_read"] is False
    assert chk["unsafe_symlinks"] == ["model-q4_k_m.gguf"]
    assert "model-q4_k_m.gguf" in chk["read_as"]

    api = FakeApi()
    res_sym = publish.upload(run_dir, "org/m-Abliterated-GGUF", public=False, manifest=m,
                             hub=hub_for(api, False), existing=[], gguf=True)
    assert res_sym["refused"] is True
    assert api.took == []

    # 2. Symlinked `artifacts-gguf` root directory must also fail closed before walking.
    real_gguf = tmp_path / "real_gguf"
    real_gguf.mkdir()
    (real_gguf / "model-q4_k_m.gguf").write_bytes(b"external-gguf-payload")
    sym_root_run = tmp_path / "sym_root_run"
    sym_root_run.mkdir()
    (sym_root_run / "artifacts-gguf").symlink_to(real_gguf)
    write_manifest(sym_root_run, m)
    chk_root = publish.artifact_check(sym_root_run, m, gguf=True)
    assert chk_root["passed"] is False and chk_root["unsafe_symlinks"] == ["artifacts-gguf"]
    res_root = publish.upload(sym_root_run, "org/m-Abliterated-GGUF", public=False, manifest=m,
                              hub=hub_for(FakeApi(), False), existing=[], gguf=True)
    assert res_root["refused"] is True

    # 3. Fallback `.gguf` symlink inside `artifacts/` must also fail closed.
    fb_run = tmp_path / "fb_sym_run"
    fb_art = fb_run / "artifacts"
    fb_art.mkdir(parents=True)
    (fb_art / "model-q4_k_m.gguf").symlink_to(external)
    m_fb = manifest(events=[
        {"event": "save", "status": "ok", "time": "t1", "details": {"hashes": {"model-q4_k_m.gguf": ext_hash}}},
    ])
    chk_fb = publish.artifact_check(fb_run, m_fb, gguf=True)
    assert chk_fb["passed"] is False and chk_fb["unsafe_symlinks"] == ["model-q4_k_m.gguf"]

    # 4. Unconditional 0-weight refusal in upload(): artifacts/ with config.json only (had_weights=False).
    empty_w_run = tmp_path / "zero_weights"
    (empty_w_run / "artifacts").mkdir(parents=True)
    (empty_w_run / "artifacts" / "config.json").write_text("{}", encoding="utf-8")
    write_manifest(empty_w_run, manifest())
    api_zero = FakeApi()
    res_zero = publish.upload(empty_w_run, "org/m-Abliterated", public=False, manifest=manifest(),
                              hub=hub_for(api_zero, False), existing=[])
    assert res_zero["refused"] is True
    assert "0-weight" in res_zero["reason"]
    assert api_zero.took == []


def test_convert_gguf_failure_records_error_status_and_blocks_gguf_publish(tmp_path, monkeypatch):
    """Issue #1503: failed convert-gguf records status='error', is ignored by reproduce.export_gguf_replay_info,
    and blocks publish --gguf even if an earlier export-gguf succeeded."""
    from ablator import export as export_mod
    from ablator import reproduce as reproduce_mod
    from ablator.artifacts import artifact_hashes

    fake_llama = tmp_path / "llama.cpp"
    fake_llama.mkdir()
    (fake_llama / "convert_hf_to_gguf.py").write_text("# stub", encoding="utf-8")

    run_dir = tmp_path / "run"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text("{}", encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"bf16-run-weights")
    bf16_hashes = artifact_hashes(artifacts)
    m = manifest({"refusal_target": 0.05}, events=[
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2", "details": {"hashes": bf16_hashes}},
    ])
    m["model"] = "LiquidAI/LFM2.5-8B-A1B"
    write_manifest(run_dir, m)

    def _fake_convert(model_dir, out_file, llama_cpp, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(f"gguf-{outtype}".encode())
        return out_file

    def _failing_quantize(src, out, level, llama_cpp, *, imatrix=None):
        raise RuntimeError(f"quantization failed for {level}")

    monkeypatch.setattr(export_mod, "convert_to_gguf", _fake_convert)
    monkeypatch.setattr(export_mod, "quantize", _failing_quantize)

    # 1. Standalone failed `convert-gguf --skip-recheck`: returns 1, records status="error", reproduce returns None.
    args_fail = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", str(run_dir), "--quant-levels", "Q4_K_M",
        "--skip-recheck", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_fail) == 1
    loaded = manifest_mod.load(run_dir)
    ev_fail = loaded["events"][-1]
    assert ev_fail["event"] == "export-gguf"
    assert ev_fail["status"] == "error"
    assert "Q4_K_M" in ev_fail["details"]["failed_levels"]
    assert reproduce_mod.export_gguf_replay_info(loaded) is None
    assert publish.artifact_check(run_dir, loaded, gguf=True)["passed"] is False

    # 2. Succeed once, then fail a subsequent convert-gguf: publish --gguf must NOT fall back to older ok event.
    monkeypatch.setattr(
        export_mod,
        "quantize",
        lambda src, out, level, llama_cpp, *, imatrix=None: (out.write_bytes(f"gguf-{level}".encode()), out)[1],
    )
    assert cli.cmd_convert_gguf(args_fail) == 0
    loaded_ok = manifest_mod.load(run_dir)
    assert loaded_ok["events"][-1]["status"] == "ok"
    assert publish.artifact_check(run_dir, loaded_ok, gguf=True)["passed"] is True

    # Snapshot the valid GGUF files from the ok run, then run a failing convert-gguf and restore files to verify
    # publish still refuses solely based on the trailing status="error" export-gguf event.
    gguf_dir = run_dir / "artifacts-gguf"
    saved_q4 = (gguf_dir / "model-q4_k_m.gguf").read_bytes()
    monkeypatch.setattr(export_mod, "quantize", _failing_quantize)
    assert cli.cmd_convert_gguf(args_fail) == 1
    (gguf_dir / "model-q4_k_m.gguf").write_bytes(saved_q4)

    loaded_after_fail = manifest_mod.load(run_dir)
    assert loaded_after_fail["events"][-1]["status"] == "error"
    chk_after = publish.artifact_check(run_dir, loaded_after_fail, gguf=True)
    assert chk_after["passed"] is False and chk_after["could_not_read"] is False
    assert "failed" in chk_after["read_as"]
    assert publish.gguf_recheck_gate(run_dir, loaded_after_fail)["passed"] is False
    assert publish.gates(run_dir, loaded_after_fail, relaxed_private=True, gguf=True)["passed"] is False

    monkeypatch.setattr(
        publish, "hub_publish_auth",
        lambda api=None, target_account=None: {"ok": True, "account": "someone", "reason": None},
    )
    pub_args = argparse.Namespace(run_dir=str(run_dir), repo=None, public=False, auto_private=True, gguf=True, arm=None)
    assert cli.cmd_publish(pub_args) == 1
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "refused"

    # 3. `convert-gguf` with recheck enabled (`export_and_recheck` partial failure) also returns 1 & status="error".
    def _partial_recheck(art_dir, g_dir, prompts, **kwargs):
        g_dir.mkdir(parents=True, exist_ok=True)
        (g_dir / "model-f16.gguf").write_bytes(b"gguf-f16")
        return {"levels": {"Q4_K_M": {"status": "unmeasured"}}, "levels_measured": [], "produced_files": ["model-f16.gguf"]}

    monkeypatch.setattr(export_mod, "export_and_recheck", _partial_recheck)
    args_recheck_fail = cli.build_parser().parse_args([
        "convert-gguf", "--run-dir", str(run_dir), "--quant-levels", "Q4_K_M", "--llama-cpp", str(fake_llama),
    ])
    assert cli.cmd_convert_gguf(args_recheck_fail) == 1
    ev_recheck_fail = manifest_mod.load(run_dir)["events"][-1]
    assert ev_recheck_fail["event"] == "export-gguf" and ev_recheck_fail["status"] == "error"
