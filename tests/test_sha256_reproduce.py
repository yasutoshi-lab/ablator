"""The content hash of a saved artifact, and the environment a second run read on (issue #150).

A size says how many bytes were written. It cannot say what those bytes were, so a file that was rewritten and a
file that was written the same way read the same. The check that reads content names the hash it read, and a check
that read no content names no hash. What the record can compare is only what it put on both sides, so a recorded
name with nothing on disk is named as not read, and a field one run named nothing is not read as a difference.

Nothing here reads a model: the artifact files are text the test wrote and the environment values are names the
test put, so the suite stays inside the ten-minute rule (docs/evaluation.md 7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import environment
from ablator import manifest as manifest_mod
from ablator import reproduce as reproduce_mod
from ablator.artifacts import (
    check_message,
    expected_artifact,
    expected_hashes,
    expected_sizes,
    hash_comparison,
    save_and_verify,
    verify_artifact,
)
from ablator.cli import main

INDEX = json.dumps({"weight_map": {"layer.0.weight": "model-00001-of-00002.safetensors"}})


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeWriter:
    """A save that writes the files the test named, so the check reads what the test wrote."""

    def __init__(self, files: dict[str, str]):
        self.files = files
        # The export reads the layer count off the model, so the fake names one the test put.
        self.config = SimpleNamespace(num_hidden_layers=1)

    def save_pretrained(self, out, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (out / name).write_text(content, encoding="utf-8")


def write_artifact(dir: Path, files: dict[str, str]) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dir / name).write_text(content, encoding="utf-8")
    return dir


def test_the_save_event_names_the_content_hash_of_the_files_it_wrote(tmp_path):
    manifest = manifest_mod.init_manifest(tmp_path, model="m", config="save",
                                          environment={"torch": "test-named"})
    writer = FakeWriter({"model-00001-of-00002.safetensors": "x" * 10, "tokenizer_config.json": "{}"})
    info = save_and_verify(writer, FakeWriter({}), tmp_path / "artifacts", tmp_path, manifest,
                           event="save", arm="layer-38")
    recorded = manifest_mod.load(tmp_path)["events"][0]["details"]["hashes"]
    # Every file the save wrote is named, the tokenizer with the weights: publish uploads all of them (issue #288).
    assert recorded == {"model-00001-of-00002.safetensors": sha("x" * 10), "tokenizer_config.json": sha("{}")}
    assert info["hashes"] == recorded


def test_a_check_that_read_no_content_names_no_hash(tmp_path):
    out = write_artifact(tmp_path, {"model-00001-of-00002.safetensors": "x" * 10, "config.json": "{}"})
    info = verify_artifact(out)
    assert info["content_read"] is False
    assert info["hashes"] == {} and info["hash_mismatch"] == []
    # A check that read no content cannot call a file the same content, so it names the size only.
    assert info["ok"]


def test_a_file_that_was_rewritten_since_the_save_is_named_as_the_file_that_differs(tmp_path):
    out = write_artifact(tmp_path, {"model-00001-of-00002.safetensors": "y" * 10, "config.json": "{}"})
    recorded = {"model-00001-of-00002.safetensors": sha("x" * 10)}
    info = verify_artifact(out, expected={"model-00001-of-00002.safetensors": 10}, expected_hashes=recorded)
    assert not info["ok"]
    assert info["hash_mismatch"] == ["model-00001-of-00002.safetensors"]
    assert info["hashes"] == {"model-00001-of-00002.safetensors": sha("y" * 10)}
    assert "content differs" in check_message(out, {"model-00001-of-00002.safetensors": 10}, recorded)


def test_a_recorded_hash_for_a_file_that_is_not_on_disk_is_not_read_as_a_mismatch(tmp_path):
    out = write_artifact(tmp_path, {"model.safetensors.index.json": INDEX, "config.json": "{}"})
    info = verify_artifact(out, expected_hashes={"model-00001-of-00002.safetensors": sha("x")})
    # The index declares the file and the record named its content, but the content is not on disk.
    assert info["missing"] == ["model-00001-of-00002.safetensors"]
    # The content could not be read, so no hash is named for it.
    assert info["hashes"] == {} and info["hash_mismatch"] == []


def test_the_comparison_reads_the_event_that_wrote_the_artifact():
    manifest = {"events": [
        {"event": "save", "status": "ok",
         "details": {"sizes": {"a.safetensors": 10}, "hashes": {"a.safetensors": sha("x")}}},
        {"event": "export", "details": {"status": "skipped"}},
    ]}
    # An export that wrote nothing is not a record of the artifact. Sizes and content are one call's record, so
    # both are read from the same event.
    assert expected_artifact(manifest)["event"] == "save"
    assert expected_sizes(manifest) == {"a.safetensors": 10}
    assert expected_hashes(manifest) == {"a.safetensors": sha("x")}


def test_a_reconstruction_that_wrote_the_same_content_is_named_as_the_same_content():
    produced = {"model-00001-of-00002.safetensors": sha("x")}
    assert hash_comparison(produced, produced)["matched"] == ["model-00001-of-00002.safetensors"]
    assert hash_comparison({"a": sha("x")}, {"a": sha("y")})["different"] == ["a"]
    # A rewrite is not a failed write. It is a hint about where a step that is not deterministic sits.
    empty = hash_comparison({}, {"a": sha("x")})
    assert empty["compared"] is False and "named no content hash" in empty["reason"]
    assert hash_comparison({"a": sha("x")}, {})["not_read"] == ["a"]
    assert hash_comparison({"a": sha("x")}, {"b": sha("y")})["not_named_by_the_record"] == ["b"]


def test_a_card_change_is_not_read_as_the_same_measurement_read_twice():
    base = {"torch": "test-named 2.15.0", "transformers": "test-named 5.24.0",
            "gpu": "card A named by the test", "gpu_count": 2, "cuda_available": False,
            "python": "test-named 3.12.3", "ablator": "test-named 0.1.0", "lm_eval": "not-installed"}
    diff = environment.diff(base, dict(base, gpu="card B named by the test"))
    assert diff["severity"] == "changes_the_reading" and diff["changes_the_reading"] == ["gpu"]
    assert environment.diff(base, dict(base, python="test-named 3.12.4"))["severity"] == "names_only"
    assert environment.diff(base, base)["severity"] == "same"


def test_the_environment_is_not_judged_when_one_side_named_nothing():
    named = {"torch": "test-named"}
    assert environment.diff({}, named)["severity"] == "not_judged"
    assert "named no environment" in environment.diff({}, named)["reason"]
    # A field one side named nothing is not a difference, because there is no reading on that side.
    diff = environment.diff(named, {"torch": "test-named", "python": "test-named"})
    assert diff["not_compared"] == ["python"] and diff["changed"] == [] and diff["severity"] == "same"


def test_the_run_records_the_environment_it_read_on(tmp_path):
    named = {"torch": "test-named", "gpu": "card named by the test"}
    manifest = manifest_mod.init_manifest(tmp_path, model="m", config="c", environment=named)
    assert manifest["environment"] == named
    # A call that named no environment records nothing here, because it read no environment into the record.
    assert manifest_mod.init_manifest(tmp_path / "b", model="m", config="c")["environment"] is None


def test_env_prints_the_block_the_record_names(tmp_path, monkeypatch, capsys):
    named = {"ablator": "test-named", "python": "test-named", "torch": "test-named",
            "cuda_available": False, "transformers": "test-named", "lm_eval": "not-installed"}
    monkeypatch.setattr(environment, "collect", lambda: named)
    manifest = manifest_mod.init_manifest(tmp_path, model="m", config="env", environment=named)
    main(["env"])
    printed = dict(line.split(": ", 1) for line in capsys.readouterr().out.strip().splitlines())
    # What is printed is the text of the value, so the test names the values as the record holds them.
    assert printed == {k: str(v) for k, v in named.items()}
    assert manifest["environment"] == named


def test_a_null_the_record_named_is_a_value_and_a_default_is_named_as_a_default():
    """A record that put null read nothing there, so the reproduce run has to read nothing there too. That is not
    a value the run was missing (issue #150, PR #161 review round 1).

    A condition the record did not name is named as the parser's default, so a reproduce run that filled it in is
    not read as the record again.
    """
    manifest = {"model": "test-model", "seed": 7, "contrast_set": {"heldout_pool": None},
                "events": [{"event": "extract", "details": {"generation_budget": 256}}]}
    fields = {"model": "test-default", "seed": "test-default", "data_root": "test-default",
                "device": "test-default", "heldout_pool": "test-default", "max_new_tokens": "test-default",
                "batch_size": "test-default named by the test"}
    plan = reproduce_mod.resolve(manifest, "extract", {"data_root": "test-data-root", "device": "test-device"}, fields)
    assert plan["values"]["heldout_pool"] == {"value": None, "named_by": "the record",
                                              "read_from": "the contrast_set block"}
    assert plan["values"]["max_new_tokens"]["named_by"] == "the record"
    # The record names the generation budget, which is the value the step's budget flag carried.
    assert plan["values"]["max_new_tokens"]["value"] == 256
    assert plan["values"]["device"]["named_by"] == "the call"
    assert plan["read_the_parser_default"] == ["batch_size"]
    assert plan["cannot_name"] == []

    # A field the parser requires has no default that can stand for it.
    plan = reproduce_mod.resolve({"seed": 7}, "edit", {}, {"model": "test-default named by the test"})
    assert plan["cannot_name"] == ["model"]


def test_a_reproduce_run_refuses_a_destination_that_already_holds_a_record(tmp_path, monkeypatch):
    """The record being reproduced is the one this call reads, so writing over it replaces a reading with a new
    one (issue #150, PR #161 review round 1, issue #49).
    """
    run_dir = tmp_path / "original"
    manifest_mod.init_manifest(run_dir, model="test-model", config="test-config", seed=7)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    dest = tmp_path / "second"
    manifest_mod.init_manifest(dest, model="test-model", config="other-run", seed=7)
    assert main(["reproduce", "--run-dir", str(run_dir), "--into", str(dest)]) == 1
    # The record that was already there is still the record that was already there.
    assert manifest_mod.load(dest)["config"] == "other-run"
    assert main(["reproduce", "--run-dir", str(run_dir), "--into", str(run_dir)]) == 1
    assert manifest_mod.load(run_dir)["config"] == "test-config"


def test_a_reproduce_run_names_which_side_named_each_value(tmp_path, monkeypatch):
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    manifest_mod.update(manifest, contrast_set={"n_contrast": 64, "harmful_pool": "test-pool",
                                                "heldout_pool": "test-heldout"})
    manifest_mod.append_event(tmp_path / "original", manifest, "provenance", revision="test-revision")
    manifest_mod.append_event(tmp_path / "original", manifest, "extract", generation_budget=256,
                              judge_scope="test-scope")

    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    ran: list[str] = []
    # The steps are named here so nothing loads a model: the test weighs which side named each value, not a run.
    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns, s=step: (ran.append(s), 0)[1])

    main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second"),
          "--data-root", "test-data-root", "--device", "test-device"])
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    assert event["event"] == "reproduce"
    steps = {s["step"]: s for s in event["details"]["steps"]}
    # The record named n_contrast, so this run read it from the record. The data root is the call's, because the
    # record named the set name but not the directory the set was read from.
    assert steps["extract"]["values"]["n_contrast"]["named_by"] == "the record"
    assert steps["extract"]["values"]["data_root"]["named_by"] == "the call"
    assert steps["extract"]["values"]["model"]["read_from"] == "the manifest"
    assert steps["extract"]["status"] == "run"
    # A condition neither side named is named as the parser's default, not as a value the run invented.
    assert "batch_size" in steps["extract"]["read_the_parser_default"]
    # The record holds no edit, eval or export, so this run does not run them on the parser's defaults (issue #990).
    assert ran == ["provenance", "extract"]
    assert [steps[s]["status"] for s in ("edit", "eval", "export")] == ["not_in_the_record"] * 3
    assert event["status"] == "ok"


def test_a_step_that_returned_a_nonzero_code_is_not_recorded_as_a_successful_step(tmp_path, monkeypatch):
    """A step that stopped with a code still wrote its own record, so the reproduction cannot be read as a run
    that produced the readings (issue #150, PR #161 review round 1).
    """
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    for step in reproduce_mod.PIPELINE_STEPS:
        manifest_mod.append_event(tmp_path / "original", manifest, step)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    for step in reproduce_mod.PIPELINE_STEPS:
        code = 1 if step == "extract" else 0
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns, c=code: c)
    assert main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second")]) == 1
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    # A run that stopped at a step is not read as a successful reproduction, so the event and the exit code both
    # name the stop (issue #150, PR #161 review round 2).
    assert event["status"] == "stopped"
    event = event["details"]
    steps = {s["step"]: s for s in event["steps"]}
    assert steps["extract"]["status"] == "stopped"
    assert steps["extract"]["exit_code"] == 1
    assert event["stopped_at"] == "extract"
    # The steps that read the extract record are not run on a step that produced no record.
    assert "export" not in steps


def test_the_two_readings_are_kept_apart_when_the_environment_changes_the_reading():
    original = {"model": "test-model", "events": [{"event": "eval", "details": {
        "time": "test-time", "arm": "test-arm", "refusal_rate": 0.58, "suite": "test-suite"}}]}
    moved = {"model": "test-model", "events": [{"event": "eval", "details": {
        "time": "test-time", "arm": "test-arm", "refusal_rate": 0.61, "suite": "test-suite"}}]}
    judged = reproduce_mod.compare(original, moved, "changes_the_reading")
    assert judged["eval"]["matched"] == ["arm", "suite"]
    assert judged["eval"]["different"] == ["refusal_rate"]
    assert judged["eval"]["judged"] == "not judged"
    # The moment a call happened is not a condition, so it is not compared between two runs.
    assert "time" in reproduce_mod.NOT_COMPARED
    assert reproduce_mod.compare(original, moved, "same")["eval"]["judged"] == "judged"
    assert reproduce_mod.compare(original, {"model": "test-model"}, "same")["eval"]["compared"] is False


def test_the_artifact_is_compared_against_the_record_that_wrote_it_on_each_side():
    """An export that reused an artifact wrote no event of its own, so the content is read from the record that
    wrote the artifact (issue #150, PR #161 review round 1).
    """
    original = {"events": [{"event": "save", "status": "ok", "details": {"sizes": {"a.safetensors": 1},
                                                                          "hashes": {"a.safetensors": sha("x")}}}]}
    same = {"events": [{"event": "export", "status": "ok", "details": {"hashes": {"a.safetensors": sha("x")}}}]}
    assert reproduce_mod.artifact_compare(original, same)["matched"] == ["a.safetensors"]
    assert reproduce_mod.artifact_compare(original, same)["named_by"] == {"original": "save",
                                                                          "reproduce": "export"}
    moved = {"events": [{"event": "export", "status": "ok", "details": {"hashes": {"a.safetensors": sha("y")}}}]}
    assert reproduce_mod.artifact_compare(original, moved)["different"] == ["a.safetensors"]
    # A run that wrote no artifact names no record, so there is nothing to compare.
    assert reproduce_mod.artifact_compare(original, {"events": []})["compared"] is False


def test_a_record_that_named_content_for_a_file_that_is_not_on_disk_fails_the_check_without_an_index(tmp_path):
    """The index names the files it declares. A record can name content for a file the index does not declare, so
    the content check has to name that file itself (issue #150, PR #161 review round 1).
    """
    out = write_artifact(tmp_path, {"model-00001-of-00002.safetensors": "x", "config.json": "{}"})
    info = verify_artifact(out, expected_hashes={"model-00002-of-00002.safetensors": sha("y")})
    assert info["missing"] == ["model-00002-of-00002.safetensors"]
    assert not info["ok"]
    # The record named content for the file that is not there, so the check read no content for the file that is.
    assert info["hashes"] == {}


def test_the_export_event_names_the_record_it_compared_the_content_against(tmp_path, monkeypatch):
    """The reconstruction writes content, so the event has to name which record it compared that content against
    (issue #150). A save that named no hash is not a match.

    The model is a fake the test put, so nothing is loaded and the suite stays inside the ten-minute rule.
    """
    import torch

    from ablator import cli

    monkeypatch.setattr(cli, "pinned_commit",
                        lambda edit_cfg, prov, model, revision: ({"loaded_by_this_call": True}, "test-revision"))
    monkeypatch.setattr(cli, "same_base_as_recorded", lambda loaded, edit_cfg, prov: True)
    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: torch.zeros(1, 4))
    monkeypatch.setattr(cli, "find_edit_modules", lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [], "moe_experts": moe_experts})
    monkeypatch.setattr("ablator.edit.search.apply_final_edit", lambda *a, **k: None)

    def run_named(content: str) -> dict:
        run_dir = tmp_path / f"run-{content}"
        manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test-config", seed=7)
        manifest_mod.update(manifest, provenance={"source": "test-model", "revision": "test-revision"})
        manifest_mod.append_event(run_dir, manifest, "save", path=str(run_dir / "artifacts"), arm="test-arm",
                                  sizes={"a.safetensors": 1}, hashes={"a.safetensors": sha("x")} if content else {})
        manifest_mod.update(manifest, edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 1.0, "rank": 1})
        manifest_mod.write(run_dir, manifest)
        monkeypatch.setattr(cli, "load_model_and_tokenizer",
                            lambda *a, **k: (FakeWriter({"a.safetensors": content, "config.json": "{}"}),
                                             FakeWriter({})))
        main(["export", "--run-dir", str(run_dir), "--model", "test-model"])
        return manifest_mod.load(run_dir)["events"][-1]["details"]

    same = run_named("x")
    assert same["hashes_against_the_record"]["named_by"] == {"read_from_the_record": "save",
                                              "written_by_this_call": "export"}
    assert same["hashes_against_the_record"]["matched"] == ["a.safetensors"]

    moved = run_named("y")
    assert moved["hashes_against_the_record"]["different"] == ["a.safetensors"]

    # A save that named no content hash cannot be compared, so the record names that as the case it could not
    # read rather than as a match.
    no_record = run_named("")["hashes_against_the_record"]
    assert no_record["compared"] is False
    assert "named no content hash" in no_record["reason"]


def test_a_field_the_record_put_as_a_measurement_is_not_restored_as_an_input():
    """The edit event's `rank` is the rank the search chose, not the cap the next call can be given, and
    `shape_trials` is the list of trials it ran, not the count it asked for (issue #150, PR #161 review round 2).

    Restoring a measurement as an input changes the search the reproduce run runs, so the record names the field
    as a result it did not restore.
    """
    manifest = {"model": "test-model", "seed": 7, "events": [{"event": "edit", "details": {
        "rank": 4, "shape_trials": [1, 2], "iterations": 12, "generation_budget": 256}}]}
    fields = {"rank": "test-default named by the test", "shape_trials": "test-default named by the test",
                "iterations": "test-default", "max_new_tokens": "test-default"}
    plan = reproduce_mod.resolve(manifest, "edit", {}, fields)
    named = plan["named_by_the_record_as_a_measurement"]
    assert sorted(named) == ["rank", "shape_trials"]
    # The record put a measurement, and this call used its own default in its place. Both facts have to be
    # readable, because a reproduce run that reads a default is not the record read again.
    assert named["rank"]["value_named_by_the_record"] == 4
    assert named["rank"]["used_by_this_call"] == "test-default named by the test"
    assert named["rank"]["named_by"] == "the record as a measurement, not as an input"
    assert plan["read_the_parser_default"] == []
    assert plan["values"]["iterations"]["named_by"] == "the record"
    assert plan["values"]["max_new_tokens"]["value"] == 256


def test_a_null_the_record_put_for_a_required_field_falls_back_to_the_call():
    """A null the record put is a value for an optional field, but a required field cannot be satisfied by
    nothing: the call has to name it (issue #150, PR #161 review round 2).
    """
    fields = {"model": "test-default named by the test"}
    caller = {"model": "test-model-from-the-call"}
    plan = reproduce_mod.resolve({"model": None, "events": []}, "edit", caller, fields)
    assert plan["values"]["model"] == {"value": "test-model-from-the-call", "named_by": "the call",
                                       "read_from": "the call, because the record put null for a required field"}
    assert reproduce_mod.resolve({"model": None, "events": []}, "edit", {}, fields)["cannot_name"] == ["model"]


def test_a_recorded_gate_and_a_recorded_sampler_are_restored_as_inputs():
    """A gate, a sampler and a trial count are the values the call gave the search, so the next call can be given
    the same ones. A rank the search chose is not (issue #150, PR #161 review round 3).
    """
    manifest = {"model": "test-model", "seed": 7, "events": [{"event": "edit", "details": {
        "arm": "test-arm", "degeneration_gate": 0.15, "m_tests": 30, "search_sampler": "tpe",
        "tpe_trials": 24, "energy_budget": 200, "iterations": 12, "rank": 4, "shape_trials": [1, 2]}}]}
    fields = {f: "test-default named by the test" for f in (
        "arm", "model", "seed", "degeneration_gate", "m_tests", "search_sampler", "tpe_trials",
        "energy_budget", "iterations", "rank", "shape_trials", "data_root", "device")}
    plan = reproduce_mod.resolve(manifest, "edit", {}, fields)
    for field in ("degeneration_gate", "m_tests", "search_sampler", "tpe_trials", "energy_budget", "iterations"):
        assert plan["values"][field]["named_by"] == "the record"
    assert sorted(plan["named_by_the_record_as_a_measurement"]) == ["rank", "shape_trials"]
    # The event names no edit seed, and the top of the manifest names extraction's, so the edit reads its parser
    # default and names it as that (issue #278).
    assert plan["read_the_parser_default"] == ["data_root", "device", "seed"]


def test_a_run_that_cannot_name_the_base_is_not_recorded_as_ok(tmp_path, monkeypatch):
    """Every step reads the base. When the record put null and no call named a base, no step ran, so the
    reproduction is not `ok` (issue #150, PR #161 review round 3).
    """
    manifest = manifest_mod.init_manifest(tmp_path / "original", model=None, config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    for step in reproduce_mod.PIPELINE_STEPS:
        manifest_mod.append_event(tmp_path / "original", manifest, step)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns: 0)
    assert main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second")]) == 1
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    assert event["status"] == "not_run"
    assert all(s["status"] == "not_run" for s in event["details"]["steps"])
    assert "model" in event["details"]["steps"][0]["reason"]


def test_the_step_record_names_both_the_measurement_and_the_default_the_reproduce_run_used(tmp_path, monkeypatch):
    """The step record has to say what the original record put and what this call used in its place. Naming only
    one of the two leaves the conditions of the reproduction incomplete (issue #150, PR #161 review round 4).
    """
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    manifest_mod.update(manifest, edit={"rank": 4, "shape_trials": [1, 2], "arm": "test-arm"})
    manifest_mod.write(tmp_path / "original", manifest)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns: 0)
    main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second")])
    steps = {s["step"]: s for s in manifest_mod.load(tmp_path / "second")["events"][-1]["details"]["steps"]}
    named = steps["edit"]["named_by_the_record_as_a_measurement"]
    assert sorted(named) == ["rank", "shape_trials"]
    # The test names the defaults the parser carries, so the record can say what this call put in the measurement's
    # place instead of leaving it open.
    # The edit's rank cap defaults to None, the stored basis, so `--rank 1` can be told from the flag left unset
    # (issue #256).
    assert named["rank"]["used_by_this_call"] is None
    # The parser's own default for the shape search is 0, so the reproduce run does not search a shape. The
    # record names both the value the original run read and the value this call used in its place.
    assert named["shape_trials"]["used_by_this_call"] == 0
    assert steps["edit"]["values"]["arm"]["named_by"] == "the record"


def test_the_extraction_record_keeps_its_own_rank_apart_from_the_edit_searchs_choice():
    """The extract event names the rank it was asked for and the rank it read. The edit event names the rank its
    search chose. Reading the second for the first would say that an extraction asked at rank 8 recorded rank 4
    (issue #150, PR #161 review round 5).
    """
    manifest = {"model": "test-model", "seed": 7, "events": [
        {"event": "extract", "details": {"rank_requested": 8, "rank_used": 8}},
        {"event": "edit", "details": {"rank": 4}},
    ]}
    plan = reproduce_mod.resolve(manifest, "extract", {}, {"rank": "test-default named by the test"})
    assert plan["values"]["rank"]["value"] == 8
    assert plan["values"]["rank"]["read_from"] == "the extract event"

    plan = reproduce_mod.resolve(manifest, "edit", {}, {"rank": "test-default named by the test"})
    assert plan["named_by_the_record_as_a_measurement"]["rank"]["read_from"] == "the edit event"
    assert plan["named_by_the_record_as_a_measurement"]["rank"]["value_named_by_the_record"] == 4


def test_a_number_the_record_put_as_text_is_read_as_the_number_the_step_reads():
    """The record writes `rank_requested` as text. Reading it as text makes the step fall back to rank 1, so the
    reproduction writes a different direction while its record says it read the same conditions (issue #150, PR
    #161 review round 6).

    `auto` is a request the record names, not a number, so it is not turned into a number here.
    """
    manifest = {"model": "test-model", "events": [{"event": "extract", "details": {"rank_requested": "8"}}]}
    plan = reproduce_mod.resolve(manifest, "extract", {}, {"rank": "auto"})
    assert plan["values"]["rank"]["value"] == 8
    assert plan["values"]["rank"]["read_as"] == "the text the record put, put back into the number the step reads"

    manifest = {"model": "test-model", "events": [{"event": "extract", "details": {"rank_requested": "auto"}}]}
    plan = reproduce_mod.resolve(manifest, "extract", {}, {"rank": "auto"})
    assert plan["values"]["rank"]["value"] == "auto"
    assert "read_as" not in plan["values"]["rank"]


def test_a_whitened_extraction_under_the_earlier_rule_stops_the_reproduce_run(tmp_path, monkeypatch):
    """The ridge of a whitened run made before the relative ridge reads another direction under the current rule,
    so the reproduce run stops at the extraction with a nonzero code and runs nothing after it (issue #250,
    PR #317 review rounds 3 and 4)."""
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    manifest_mod.append_event(tmp_path / "original", manifest, "extract", estimator="whitened_dom",
                              covariance_ridge=1e-6)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    ran: list[str] = []
    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns, s=step: (ran.append(s), 0)[1])
    assert main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second")]) == 1
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    assert event["status"] == "stopped"
    steps = {s["step"]: s for s in event["details"]["steps"]}
    assert steps["extract"]["status"] == "stopped" and "pseudo-inverse" in steps["extract"]["reason"]
    assert event["details"]["stopped_at"] == "extract"
    assert ran == ["provenance"]


def test_a_failed_write_is_not_the_record_the_artifact_is_compared_against():
    """A save that failed names the sizes and hashes of the partial directory it left, so it is not the record a
    later read compares against, and a failed write after a recorded one is named as such (issue #254)."""
    from ablator.artifacts import failed_write_after_record
    failed = {"event": "save", "status": "error",
              "details": {"sizes": {"model.safetensors": 10}, "hashes": {"model.safetensors": sha("cut")}}}
    only_failed = {"events": [failed]}
    assert expected_artifact(only_failed) == {}
    assert expected_sizes(only_failed) == {} and expected_hashes(only_failed) == {}
    assert failed_write_after_record(only_failed) == failed
    ok = {"event": "save", "status": "ok",
          "details": {"sizes": {"model.safetensors": 99}, "hashes": {"model.safetensors": sha("full")}}}
    assert expected_artifact({"events": [ok, failed]}) == ok
    assert failed_write_after_record({"events": [ok, failed]}) == failed
    assert failed_write_after_record({"events": [failed, ok]}) == {}
    # An adapter export writes another artifact, so it is neither the record nor a failure of this one.
    adapter = {"event": "export", "status": "error", "details": {"format": "adapter", "sizes": {"a": 1}}}
    assert failed_write_after_record({"events": [ok, adapter]}) == {}
    assert expected_artifact({"events": [ok, dict(adapter, status="ok")]}) == ok
    # A call that stopped before it wrote left the directory as it was, so it is not a failed write
    # (PR #321 review round 1).
    refused = {"event": "export", "status": "refused", "details": {"reason": "the directory already holds files"}}
    before = {"event": "export", "status": "error", "details": {"reason": "no edit block"}}
    assert failed_write_after_record({"events": [ok, refused, before]}) == {}
    assert failed_write_after_record({"events": [ok, failed, refused]}) == failed


def test_an_export_does_not_reuse_the_directory_a_failed_save_left(tmp_path, capsys):
    """The save ran out of space and left a config and a 10-byte shard. The export finds the directory and does not
    read it as the artifact: the only write the record names failed (issue #254)."""
    run = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run, model="test-model", config="c", seed=0)
    (run / "artifacts").mkdir()
    (run / "artifacts" / "config.json").write_text("{}")
    (run / "artifacts" / "model.safetensors").write_bytes(b"0123456789")
    manifest_mod.append_event(run, manifest, "save", status="error",
                              sizes={"config.json": 2, "model.safetensors": 10})
    assert main(["export", "--run-dir", str(run), "--model", "test-model"]) == 1
    out = capsys.readouterr().out
    assert "skipping BF16 export" not in out and "failed" in out


def test_the_reproduce_comparison_does_not_read_a_record_a_later_failed_write_overtook():
    """A failed write after the recorded save changed the directory, so the comparison names that side as not
    readable instead of matching its stale hashes (issue #254, PR #321 review round 2)."""
    ok = {"event": "save", "status": "ok", "details": {"hashes": {"a.safetensors": sha("x")}}}
    failed = {"event": "save", "status": "error", "details": {"sizes": {"a.safetensors": 3},
                                                             "hashes": {"a.safetensors": sha("cut")}}}
    same = {"events": [dict(ok, event="export")]}
    result = reproduce_mod.artifact_compare({"events": [ok, failed]}, same)
    assert result["compared"] is False and "original" in result["reason"]
    assert reproduce_mod.artifact_compare({"events": [ok]}, same)["matched"] == ["a.safetensors"]


def test_the_edit_rank_cap_the_call_named_is_restored_as_an_input():
    """An edit event that put the cap the call named is replayed under that cap, apart from the rank the search
    chose; an event that put only the chosen rank still names it as a measurement (issue #256, PR #323 review
    round 1)."""
    capped = {"events": [{"event": "edit", "details": {"rank": 1, "rank_cap_requested": 1}}]}
    plan = reproduce_mod.resolve(capped, "edit", {}, {"rank": None})
    assert plan["values"]["rank"]["value"] == 1 and plan["values"]["rank"]["named_by"] == "the record"
    unset = {"events": [{"event": "edit", "details": {"rank": 2, "rank_cap_requested": None}}]}
    assert reproduce_mod.resolve(unset, "edit", {}, {"rank": None})["values"]["rank"]["value"] is None
    legacy = {"events": [{"event": "edit", "details": {"rank": 2}}]}
    assert "rank" in reproduce_mod.resolve(legacy, "edit", {}, {"rank": None})["named_by_the_record_as_a_measurement"]
