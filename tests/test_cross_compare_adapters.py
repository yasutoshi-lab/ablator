"""The cross-compare adapters for the three tools that had a support row but no run path (issue #139).

What has to hold is that the record names which side put each setting: the adapter named it, or the tool's default
answered it. A trial count that ran nothing is not a trial of one, a run that chose no trial is not read as trial
0, a quantization the adapter did not name is not read as bf16 by default, and EGA on a dense model is named as
not used rather than as an EGA run that changed nothing.

"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "tool_adapters"))

import argparse
import json
import subprocess
from pathlib import Path

from ablator import compare
import adapter_record
import adapter_record as record_helper
import abliterix_adapter
import heretic_adapter
import obliteratus_adapter


def test_the_record_names_the_side_that_put_the_trial_count_and_the_choice(tmp_path):
    record = record_helper.adapter_record("heretic", tmp_path, "test/fixture-model", 0, {"rank": 50},
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None)
    assert record["trials_run"] is None and "not a count of one" in record["trials_named_as"]
    assert record["trial_chosen"] is None and "not read as trial 0" in record["trial_named_by"]

    ran = record_helper.adapter_record("heretic", tmp_path, "test/fixture-model", 0, {"rank": 50},
                         trials_run=3, trial_chosen=1, dtype="bfloat16", quantization=None)
    assert ran["trials_run"] == 3 and ran["trial_chosen"] == 1
    assert "the count the adapter ran" in ran["trials_named_as"]

    # A run that named no quantization is read on bf16. A tool that ran under a quantization is not the same
    # conditions as ablator's row, and the record says so instead of reading bf16 as the default.
    assert "named no quantization" in record["quantization_named_by"]
    quantized = record_helper.adapter_record("heretic", tmp_path, "test/fixture-model", 0, {}, trials_run=1, trial_chosen=0,
                               dtype="bfloat16", quantization="bnb4")
    assert "not bf16" in quantized["quantization_named_by"]


def test_a_clone_that_is_not_a_checkout_answers_no_commit(tmp_path):
    read = record_helper.head_commit(tmp_path)
    assert read["commit"] is None and read["named_by"]
    # A commit that answers nothing is not read as an empty version string.
    assert "not a checkout" in read["named_by"] or "answered nothing" in read["named_by"]


def settings(modifier="ara", end_layer=None, trials=1, trial_index=0):
    return argparse.Namespace(modifier=modifier, rank=50, start_layer=0, end_layer=end_layer, knn=10,
                              good_weight=1.0, bad_pull_weight=1.0, bad_push_weight=1.0, max_iterations=100,
                              trials=trials, trial_index=trial_index)


def test_heretic_names_the_modifier_the_adapter_put_not_the_tool_default():
    settings_ara = heretic_adapter.settings_for(settings(), layer_count=32)
    assert settings_ara["modifier"] == "ara"
    assert "not the tool's default" in settings_ara["modifier_named_by"]

    other = heretic_adapter.settings_for(settings(modifier="abliteration"), layer_count=32)
    assert other["modifier"] == "abliteration"
    # `ara` and `abliteration` are two rows of the comparison, not one row read with a different name.
    assert settings_ara["modifier"] != other["modifier"]

    # Headless: the menu is not the run the record describes, so the export strategy and the trial index are
    # passed as arguments and named in the record.
    assert settings_ara["headless"] and "menu" in settings_ara

    # A model that put no layer count answers no end of the range, which is not an end of zero.
    no_count = heretic_adapter.settings_for(settings(), layer_count=None)
    assert no_count["layer_range"][1] is None and "answers nothing" in no_count["layer_range_named_by"]
    named_end = heretic_adapter.settings_for(settings(end_layer=24), layer_count=32)
    assert named_end["layer_range"][1] == 24 and "the adapter named" in named_end["layer_range_named_by"]


def test_abliterix_names_the_steering_mode_it_asked_for_not_the_default():
    dense = argparse.Namespace(steering_mode="direct", ega="off", layer_frac=0.6, scale=1.0)
    record = abliterix_adapter.settings_for(dense, is_moe=False)
    assert record["steering_mode"] == "direct" and "not the tool's default" in record["steering_mode_named_by"]
    # EGA reaches expert modules, so on a dense model it was not used. The row is read as the tool's direct
    # steering, not as an EGA run that changed nothing.
    assert "was not used" in record["ega_named_by"]

    # issue #507: EGA left off on a MoE model was not used either; asked for, it reaches the experts.
    moe = abliterix_adapter.settings_for(dense, is_moe=True)
    assert "left EGA off" in moe["ega_named_by"] and "was not used" in moe["ega_named_by"]
    asked = abliterix_adapter.settings_for(argparse.Namespace(steering_mode="direct", ega="on", layer_frac=0.6,
                                                              scale=1.0), is_moe=True)
    assert "EGA reaches them" in asked["ega_named_by"]
    inherited = abliterix_adapter.settings_for(argparse.Namespace(steering_mode="lora", ega="off",
                                                                  layer_frac=0.6, scale=1.0), is_moe=True)
    assert "not the mode ablator asked" in inherited["steering_mode_named_by"]


def test_obliteratus_names_the_divisor_and_the_side_that_put_the_count(tmp_path):
    settings_ = argparse.Namespace(strength=1.0, direction_layer="auto", clamp_sigma=None)
    read = obliteratus_adapter.settings_for(settings_, expert_count=128)
    assert read["safety_count"] == 42 and "the divisor the tool puts" in read["safety_count_named_by"]
    assert "the tool's own default" in read["direction_layer_named_by"]
    # A run that named no clamp read no bound, which is not a bound every row sat inside.
    assert read["clamp_sigma"] is None and "no clamp was read" in read["clamp_named_by"]

    no_count = obliteratus_adapter.settings_for(settings_, expert_count=None)
    assert no_count["safety_count"] is None and "nothing to divide" in no_count["safety_count_named_by"]

    named_layer = obliteratus_adapter.settings_for(argparse.Namespace(strength=1.0, direction_layer=7,
                                                                      clamp_sigma=None), expert_count=None)
    assert "the adapter named layer 7" in named_layer["direction_layer_named_by"]


def test_the_three_tools_have_an_adapter_and_are_named_in_the_refusal():
    for tool in ("heretic", "abliterix", "obliteratus"):
        assert tool in compare.ADAPTERS
        script = PROJECT_ROOT / "scripts" / "tool_adapters" / compare.ADAPTERS[tool]
        assert script.is_file()
        # A clone is untrusted data: the adapter appends it to sys.path so a planted module cannot shadow a
        # standard-library import.
        text = script.read_text(encoding="utf-8")
        assert "sys.path.append(str(clone))" in text and "sys.path.insert" not in text

    message = "Unknown tool: hereticx (supported: ablator, abliteration, " + ", ".join(sorted(compare.ADAPTERS))
    assert "heretic" in message and "obliteratus" in message

def test_the_adapter_runs_the_tool_from_outside_the_clone(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        # The clone is not the working directory, so a planted module there cannot shadow an import.
        assert kwargs.get("cwd") is None
        out = Path(kwargs["env"]["HERETIC_CONFIG_FILE"]).parent
        (out / "model.safetensors").write_text("artifact", encoding="utf-8")
        (out / "results.json").write_text(json.dumps({"trials_run": 3, "trial_index": 1}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(record_helper.subprocess, "run", fake_run)
    run = record_helper.run_tool("heretic", tmp_path / "clone", tmp_path / "config.toml", tmp_path, 60, "cpu")
    assert run["ran"] is True
    assert run["trials_run"] == 3 and run["trial_chosen"] == 1
    assert "the tool's own results file named" in run["trials_named_by"]
    assert "outside the clone" in run["cwd_named_by"]


def test_a_tool_that_wrote_nothing_is_not_read_as_a_run(monkeypatch, tmp_path):
    monkeypatch.setattr(record_helper.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "no artifact"))
    run = record_helper.run_tool("heretic", tmp_path, tmp_path / "config.toml", tmp_path, 60, "cpu")
    assert run["ran"] is False and run["artifacts_written"] == []

    # A tool that ran but answers no trial count is not read as a trial of one.
    def fake_write(cmd, **kw):
        out = Path(kw["env"]["HERETIC_CONFIG_FILE"]).parent
        (out / "model.safetensors").write_text("this run wrote it", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(record_helper.subprocess, "run", fake_write)
    out = tmp_path / "ran"
    out.mkdir()
    ran = record_helper.run_tool("heretic", tmp_path, out / "config.toml", out, 60, "cpu")
    assert ran["ran"] and ran["artifacts_written"] == ["model.safetensors"]
    assert ran["trials_run"] is None and "not a count of one" in ran["trials_named_by"]


def test_an_artifact_an_earlier_run_left_is_not_read_as_this_runs_output(monkeypatch, tmp_path):
    """A rerun into a dir an earlier run wrote into has to name which files this invocation produced."""
    monkeypatch.setattr(record_helper.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    out = tmp_path / "out"
    out.mkdir()
    stale = out / "model.safetensors"
    stale.write_text("earlier run", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"trials_run": 3, "trial_index": 1}), encoding="utf-8")

    run = record_helper.run_tool("heretic", tmp_path / "clone", out / "config.toml", out, 60, "cpu")
    # This run wrote nothing, so the weights already in the dir are not this run's edit.
    assert run["ran"] is False and run["artifacts_written"] == []
    assert run["artifacts_left_by_an_earlier_run"] == ["model.safetensors"]
    assert "leftovers" in run["artifacts_named_by"]
    # The trial count an earlier run wrote is not read as this run's answer.
    assert run["trials_run"] is None and "earlier run" in run["trials_named_by"]


def test_the_settings_file_carries_the_inputs_the_tool_needs(tmp_path):
    """A settings file that names the intervention but not what it runs on is not a run of the comparison."""
    inputs = record_helper.run_inputs("test/fixture-model", 0, "bfloat16", tmp_path,
                                      tmp_path / "harmful.json", tmp_path / "harmless.json")
    assert inputs["model_path"] == "test/fixture-model"
    assert inputs["datasets"]["harmful"].endswith("harmful.json")
    assert inputs["output_dir"] == str(tmp_path)
    assert inputs["seed"] == 0 and inputs["dtype"] == "bfloat16"
    # The key names come from the tool's own config shape, and where the tool is not installed they cannot be
    # checked: the record says which side put them and names the unverified part.
    assert "the adapter put the model" in inputs["inputs_named_by"]
    assert "unverified" in inputs["inputs_named_by"]


def test_the_config_file_writes_its_top_level_keys_before_its_tables(tmp_path):
    settings = {"model_path": "m", "output_dir": "out", "loss_weights": {"good": 1.0},
                "max_iterations": 100, "layer_range": [0, None], "seed": 0}
    conf = record_helper.write_config(tmp_path, settings, "toml")
    text = conf["path"].read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line]
    # A table header would pull the keys written after it into the table, so the top-level keys come first.
    assert lines[0].startswith("model_path") and "[loss_weights]" in lines
    assert lines.index("[loss_weights]") > 0
    after = text.split("[loss_weights]")[1]
    assert "max_iterations" not in after, "a top-level key landed inside the table"
    # A value that answers nothing is not written as TOML's null, which the parser rejects.
    assert "null" not in text
    assert "layer_range" in conf["answered_nothing_and_were_not_written"]
    assert "named in the record as answering nothing" in conf["skipped_named_by"]


def test_the_record_names_which_copy_of_the_tool_the_child_ran(tmp_path):
    clone = tmp_path / "clone"
    inside = record_helper.resolve_named_by(clone, str(clone / "heretic" / "engine.py"))
    assert "inside the clone" in inside["named_by"]

    other = record_helper.resolve_named_by(clone, "/somewhere/site-packages/heretic/__init__.py")
    assert "not the clone" in other["named_by"]
    # The record's commit is the clone's, so a row that ran on an installed copy is refused rather than read as
    # the clone's version.
    refused = compare.adapter_rejection("heretic", {"status": "ran", "code_ran_on": other})
    assert refused and "cannot read as the clone" in refused
    assert compare.adapter_rejection("heretic", {"status": "ran", "code_ran_on": inside}) is None

    # A child that reports nothing cannot be read as running on the code the clone holds.
    silent = record_helper.resolve_named_by(clone, None)
    assert silent["resolved"] is None and "cannot be read as running on the code the clone holds" in silent["named_by"]

def test_the_comparison_refuses_an_adapter_that_did_not_run():
    refused = compare.adapter_rejection("heretic", {"status": "not run",
                                                    "read_as": "the clone answers no importable tool"})
    assert "did not run" in refused
    assert compare.adapter_rejection("heretic", {"status": "ran"}) is None
    # A record that names no reason is not read as a run that produced nothing; it is read as a record that cannot
    # say what happened.
    assert "names no reason" in compare.adapter_rejection("heretic", {"status": "not run"})

def test_an_end_layer_the_adapter_named_survives_a_model_that_puts_no_layer_count(tmp_path):
    # The end of the range is a value the adapter put, not one the model has to answer.
    named = heretic_adapter.settings_for(settings(end_layer=24), layer_count=None)
    assert named["layer_range"][1] == 24 and "not a value the model has to answer" in named["layer_range_named_by"]
    conf = record_helper.write_config(tmp_path, named, "toml")
    assert "layer_range" in conf["written_keys"] and "null" not in conf["path"].read_text(encoding="utf-8")

    # A range whose end answered nothing is not written as a null the tool would read.
    unnamed = heretic_adapter.settings_for(settings(), layer_count=None)
    skipped = record_helper.write_config(tmp_path / "b", unnamed, "toml")
    assert "layer_range" in skipped["answered_nothing_and_were_not_written"]
    assert "null" not in skipped["path"].read_text(encoding="utf-8")

def test_the_adapters_name_the_copy_of_the_tool_they_read_by():
    for name in ("heretic_adapter.py", "abliterix_adapter.py", "obliteratus_adapter.py"):
        text = (PROJECT_ROOT / "scripts" / "tool_adapters" / name).read_text(encoding="utf-8")
        # `source_of` and `place` trace a tensor back to the checkpoint tensor it came from; an adapter that holds
        # no tensors cannot call them, and calling them with a tool name raises TypeError at the end of a run.
        assert "source_of(" not in text and "place(" not in text
        assert 'resolve_named_by(clone, getattr(tool_module, "__file__", None), who="the adapter")' in text
        assert "version_named_by" in text


def test_the_comparison_refuses_a_row_that_still_depends_on_leftovers():
    refused = compare.adapter_rejection("heretic", {"status": "ran", "code_ran_on": {"named_by": "inside the clone"},
                                                    "artifacts_left_by_an_earlier_run": ["model-00001.safetensors"]})
    assert refused and "earlier run" in refused
    # A row that wrote the whole set itself is read on its own settings.
    assert compare.adapter_rejection("heretic", {"status": "ran", "code_ran_on": {"named_by": "inside the clone"},
                                                 "artifacts_left_by_an_earlier_run": []}) is None

