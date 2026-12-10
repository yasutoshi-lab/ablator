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

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = pytest.importorskip("tomli", reason="Python 3.10 without tomli has no TOML reader to check the file")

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


def settings(modifier="ara", end_layer=None, trials=1, trial_index=0, out="/tmp/out", start_layer=None, knn=None,
            good_weight=None, bad_pull_weight=None, bad_push_weight=None, rank=None, max_iterations=None,
            inner_iterations=None, history_size=None, learning_rate=None, print_loss=True):
    # The search values are None when the caller did not name them: naming one is an ask the settings file cannot
    # carry, so the adapter refuses it rather than reporting a run that ran on the trial's own answer (issue #138,
    # review round 6).
    return argparse.Namespace(model="test/fixture-model", out=out, harmful="/tmp/harmful.json",
                              harmless="/tmp/harmless.json", seed=0, modifier=modifier, rank=rank,
                              start_layer=start_layer, end_layer=end_layer, knn=knn, good_weight=good_weight,
                              bad_pull_weight=bad_pull_weight, bad_push_weight=bad_push_weight,
                              max_iterations=max_iterations, inner_iterations=inner_iterations,
                              history_size=history_size, learning_rate=learning_rate, print_loss=print_loss,
                              export_strategy="merge", trials=trials, trial_index=trial_index)


def test_heretic_writes_the_key_names_the_tool_reads(tmp_path):
    args = settings(out=str(tmp_path / "artifacts"))
    conf, pools = heretic_adapter.settings_for(args, 32, ["bad prompt"], ["good prompt"], tmp_path)
    # The names the tool's settings shape reads, checked against the clone at commit cd315cb: `model`, not
    # `model_path`; `dtypes` as a list, not `dtype`; the prompt sets as tables. A name the adapter invented reads
    # as a value the tool took from its own default.
    assert conf["model"] == args.model and conf["dtypes"] == ["bfloat16"]
    assert conf["bad_prompts"]["dataset"] == pools["bad"]["path"]
    # A file that names a dataset is read as one prompt per line, so the JSON list the comparison writes for the
    # other adapters would be read as one prompt holding the whole list.
    assert Path(pools["bad"]["path"]).read_text(encoding="utf-8").splitlines() == ["bad prompt"]
    assert conf["n_trials"] == 1 and conf["trial_index"] == 0 and conf["model_action"] == "save"
    # `modifiers` is the field the settings shape reads; `modifier` is the namespace the instance table sits under,
    # so writing the plugin list under that name makes the file declare the same key twice.
    assert conf["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]
    parsed = tomllib.loads(record_helper.write_config(tmp_path / "toml", conf, "toml")["path"].read_text(encoding="utf-8"))
    assert parsed["modifiers"][0]["plugin"].endswith(".ARA")
    # The table carries only the fields this plugin's schema has and only the values this adapter was given, so a row
    # that was not given a rank is read on the schema's 50, not on a value the adapter put (issue #138, review
    # round 8).
    assert "lora_rank" not in parsed["modifier"]["ARA"] and parsed["modifier"]["ARA"]["print_loss"] is True
    given, given_pools = heretic_adapter.settings_for(settings(rank=50, out=str(tmp_path / "artifacts")), 32,
                                                       ["bad prompt"], ["good prompt"], tmp_path)
    assert given["modifier.ARA"]["lora_rank"] == 50
    # The plugin takes its prompt sets from its own instance table, so the top-level tables alone would leave the
    # modifier on the datasets its schema defaults to: the objective would have been optimized on prompts the
    # comparison did not draw.
    assert parsed["modifier"]["ARA"]["good_prompts"]["dataset"] == pools["good"]["path"]
    assert parsed["bad_prompts"]["dataset"] == pools["bad"]["path"]
    # Each scorer reads its own instance table, so the top-level evaluation prompt sets are not what the objective
    # scored on: the run loaded 100 prompts per scorer while the modifier loaded the 8 the comparison drew.
    assert parsed["scorer"]["KeywordRate"]["prompts"]["dataset"] == pools["bad"]["path"]
    assert parsed["scorer"]["KLDivergence"]["prompts"]["dataset"] == pools["good"]["path"]
    # The tool's own default names ten benchmark tasks; a row that left them to the default ran tasks the ablator
    # row did not, so the comparison's eval is not the same eval for both.
    assert conf["benchmarks"] == []
    # A field that answers a string is not written as a bool: `false` there is a settings error, not a setting.
    assert conf["upload_reproducibility_information"] == "none" and isinstance(
        conf["upload_reproducibility_information"], str)

    other, _ = heretic_adapter.settings_for(settings(modifier="abliteration"), 32, ["b"], ["g"], tmp_path)
    assert other["modifiers"] == [{"plugin": "heretic.modifiers.abliteration.Abliteration"}]
    # `ara` and `abliteration` are two rows of the comparison, not one row read with a different name.
    assert conf["modifiers"] != other["modifiers"]

    notes = heretic_adapter.settings_named_by(args, 32, pools)
    assert "commit cd315cb" in notes["key_names"] and "one prompt per line" in notes["pools"]
    # The number the settings put is read by the tool as an entry of its own sorted trial list, so index 0 is not
    # the first trial it ran; which trial was restored is the tool's print.
    assert "its own sorted trial list" in notes["trial_index"] and "the tool printed" in notes["trial_index"]
    # Headless: the menu is not the run the record describes, so the export strategy, the trial index and the
    # output dir are in the settings the adapter wrote.
    assert "did not go through the menu" in notes["menu"]
    # The layer range, the loss weights and the neighbour count are values the tool samples per trial, so the flags
    # the adapter passed are not the numbers this row ran on.
    assert "samples" in notes["search"] and "not from the flags" in notes["search"]


def test_a_model_that_puts_no_layer_count_answers_no_end_of_the_range(tmp_path):
    args = settings(out=str(tmp_path / "artifacts"))
    _, pools = heretic_adapter.settings_for(args, None, ["b"], ["g"], tmp_path)
    # A range whose end answers nothing is not read as an end of zero.
    no_count = heretic_adapter.settings_named_by(args, None, pools)
    assert "answers nothing" in no_count["layer_range"] and "no layer count" in no_count["layer_range"]
    named = heretic_adapter.settings_named_by(settings(end_layer=24), 32, pools)
    assert "the adapter asked for the end layer (24)" in named["layer_range"]
    # Only the names the tool reads go into the settings file, so a value that answers nothing is not written as
    # the null the tool's parser rejects.
    conf = record_helper.write_config(tmp_path, {"model": args.model, "dtypes": ["bfloat16"]}, "toml")
    assert "null" not in conf["path"].read_text(encoding="utf-8")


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
    assert "EGA can reach" in asked["ega_named_by"]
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


def test_the_print_a_tool_gives_travels_with_the_record_as_its_own_answer(tmp_path):
    """A tool that answers no results file leaves only what it printed (issue #138).

    Heretic writes no results file, so the trial's sampled layer range, the loss weights, the neighbour count and
    the L-BFGS steps it ran are readable only from what the child printed. The record carries that print as the
    tool's answer, not as the adapter's.
    """
    run = {"exit_code": 0, "ran": True, "artifacts_written": ["model.safetensors"],
           "artifacts_left_by_an_earlier_run": [], "artifacts_named_by": "only the files this invocation wrote",
           "trials_run": None, "trial_chosen": None,
           "trials_named_by": "the tool answered no trial count, which is not a count of one",
           "code_ran_on": {"resolved": None, "named_by": "the child answered no resolved module path"},
           "command": ["python", "-c", "…"], "cwd_named_by": "run from outside the clone",
           "output": "Running trial 1 of 1… step 3 loss 0.4167 converged=True",
           "output_tail": "step 3 loss 0.4167 converged=True",
           "stderr": "TOMLDecodeError: Expected '=' after a key in a key/value pair"}
    record = record_helper.run_fields(run)
    # The trial names the values it sampled at its start, so cutting the print to its end loses them.
    assert "Running trial 1 of 1" in record["tool_output"] and "whole print" in record["tool_output_named_by"]

    # A run that carried only the end of the print is named as carrying only the end.
    partial = record_helper.run_fields({**run, "output": ""})
    assert "Running trial 1 of 1" not in partial["tool_output"]
    assert "only the end of the print" in partial["tool_output_named_by"]

    # A tool that stops writes its reason to stderr; a record that keeps only the print names no reason.
    assert "TOMLDecodeError" in record["tool_stderr"]
    assert "the tool's own failure" in record["tool_stderr_named_by"]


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


def test_a_list_of_tables_is_written_the_way_a_toml_parser_reads_it(tmp_path):
    """JSON is not TOML: an inline table in TOML is `{ key = value }` (issue #138).

    The scorer list and the plugin list are lists of tables, so the JSON spelling (`"key": value`) is not read by
    the tool's parser, and the run fails on the settings the record claims the adapter put.
    """
    conf = record_helper.write_config(tmp_path, {"scorers": [{"plugin": "a.B", "optimization": "minimize"}]}, "toml")
    text = conf["path"].read_text(encoding="utf-8")
    # The array holds inline tables, so the file says `[{plugin = ...`, not `[{"plugin": ...`.
    assert "{plugin =" in text and '"plugin":' not in text
    parsed = tomllib.loads(text)
    assert parsed["scorers"][0]["plugin"] == "a.B"

    # A YAML writer takes the JSON spelling, so the same settings are written as they are read there.
    yaml_conf = record_helper.write_config(tmp_path / "y", {"scorers": [{"plugin": "a.B"}]}, "yaml")
    assert "plugin: a.B" in yaml_conf["path"].read_text(encoding="utf-8")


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

def test_an_end_layer_the_adapter_asked_for_survives_a_model_that_puts_no_layer_count(tmp_path):
    # The range is a value the tool samples per trial, so the adapter's ask is not a key the settings file carries;
    # it is a note in the record, and a model that puts no layer count does not turn it into an end of zero.
    args = settings(end_layer=24, out=str(tmp_path / "artifacts"))
    conf, pools = heretic_adapter.settings_for(args, None, ["b"], ["g"], tmp_path)
    written = record_helper.write_config(tmp_path / "a", conf, "toml")
    assert "layer_range" not in conf and "null" not in written["path"].read_text(encoding="utf-8")
    named = heretic_adapter.settings_named_by(args, None, pools)
    assert "the adapter asked for the end layer (24)" in named["layer_range"]
    assert "not a value the model has to answer" in named["layer_range"]

    unnamed = heretic_adapter.settings_named_by(settings(), None, pools)
    assert "answers nothing" in unnamed["layer_range"] and "no layer count" in unnamed["layer_range"]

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
def test_a_prompt_that_carries_a_newline_is_not_read_as_one_prompt(tmp_path):
    # The tool reads a file that names a dataset line by line, so a prompt carrying a newline answers more prompts
    # than the comparison drew. The record has to name both counts (issue #138, review round 1).
    pools = heretic_adapter.prompt_file(["single line", "two\nlines"], tmp_path / "p.txt")
    assert pools["prompts"] == 2 and pools["lines_read_as_prompts"] == 3
    assert not pools["same_prompts"]

    notes = heretic_adapter.settings_named_by(settings(), 32, {"good": pools, "bad": pools})
    assert "did not run on the same prompts" in notes["prompt_shape"]

    same = heretic_adapter.prompt_file(["a", "b"], tmp_path / "q.txt")
    assert same["same_prompts"] and "the same prompts as the ablator row" in \
        heretic_adapter.settings_named_by(settings(), 32, {"good": same, "bad": same})["prompt_shape"]


def test_a_pool_the_line_reader_answers_as_another_count_is_refused_before_running(tmp_path):
    # Naming both counts in the record does not stop the row from being evaluated on a pool the tool read as
    # another prompt set, so the row is refused before the tool runs (issue #138, review round 2).
    bad = heretic_adapter.prompt_file(["single line", "two\nlines"], tmp_path / "bad.txt")
    good = heretic_adapter.prompt_file(["a", "b"], tmp_path / "good.txt")
    assert "two\nlines" in bad["prompts_with_newline"]
    refused = heretic_adapter.pool_rejection({"good": good, "bad": bad})
    assert refused and "different pool" in refused
    assert heretic_adapter.pool_rejection({"good": good, "bad": good}) is None

    # The count can agree while the prompts do not: the line reader takes a trailing newline off, and drops an
    # empty prompt, so the check has to read the contents (issue #138, review round 3).
    trailing = heretic_adapter.prompt_file(["example\n"], tmp_path / "t.txt")
    assert trailing["lines_read_as_prompts"] == 1 and not trailing["same_prompts"]
    assert "different pool" in heretic_adapter.pool_rejection({"good": good, "bad": trailing})
    dropped = heretic_adapter.prompt_file(["", "a"], tmp_path / "d.txt")
    assert not dropped["same_prompts"] and heretic_adapter.pool_rejection({"good": good, "bad": dropped})
    plain = heretic_adapter.prompt_file(["x"], tmp_path / "p2.txt")
    assert plain["same_prompts"] and heretic_adapter.pool_rejection({"good": plain, "bad": plain}) is None

    # The tool's reader is `[line.strip() for line in file if line.strip()]`, so a prompt that carries whitespace
    # is read as another prompt even when the counts agree, and a whitespace-only prompt is dropped
    # (issue #138, review round 4).
    spaced = heretic_adapter.prompt_file([" example "], tmp_path / "s.txt")
    assert spaced["lines_read_as_prompts"] == 1 and not spaced["same_prompts"]
    assert "whitespace" in heretic_adapter.pool_rejection({"good": good, "bad": spaced})
    only_whitespace = heretic_adapter.prompt_file(["  "], tmp_path / "o.txt")
    assert only_whitespace["lines_read_as_prompts"] == 0 and not only_whitespace["same_prompts"]
    assert "whitespace" in heretic_adapter.pool_rejection({"good": good, "bad": only_whitespace})

    # The comparison reads the structured shape, not the record's sentence.
    row = {"status": "ran", "code_ran_on": {"named_by": "inside the clone"},
           "artifacts_left_by_an_earlier_run": [], "pools": {"shapes": {"good": good, "bad": bad}}}
    assert "different prompt set" in compare.adapter_rejection("heretic", row)
    assert compare.adapter_rejection("heretic", dict(row, pools={"shapes": {"good": good, "bad": good}})) is None


def test_a_unicode_line_separator_is_not_a_line_boundary_for_the_tools_reader(tmp_path):
    # The tool iterates the file, so U+2028 stays inside a prompt. `splitlines()` cuts there and would reject a
    # pool the tool reads as one prompt (issue #138, review round 5).
    sep = heretic_adapter.prompt_file(["a b"], tmp_path / "u.txt")
    assert sep["lines_read_as_prompts"] == 1 and sep["same_prompts"]
    assert heretic_adapter.pool_rejection({"good": sep, "bad": sep}) is None
    # A newline the tool's iterator does take is still a different prompt.
    cut = heretic_adapter.prompt_file(["a\nb"], tmp_path / "c.txt")
    assert not cut["same_prompts"] and cut["lines_read_as_prompts"] == 2


def test_the_instance_table_carries_only_fields_the_plugin_this_row_loads_has(tmp_path):
    # Pydantic ignores a field its schema does not have, so writing ARA's names into the Abliteration table would
    # let the record claim values the tool never read (issue #138, review round 8).
    ara = settings(modifier="ara", rank=50, learning_rate=1.0)
    conf_ara, _ = heretic_adapter.settings_for(ara, 32, ["b"], ["g"], tmp_path)
    table_ara = conf_ara["modifier.ARA"]
    assert table_ara["lora_rank"] == 50 and table_ara["learning_rate"] == 1.0 and table_ara["print_loss"] is True

    abl = settings(modifier="abliteration", rank=40)
    conf_abl, pools_abl = heretic_adapter.settings_for(abl, 32, ["b"], ["g"], tmp_path)
    table_abl = conf_abl["modifier.Abliteration"]
    assert table_abl == {"full_normalization_lora_rank": 40,
                         "good_prompts": {"dataset": pools_abl["good"]["path"]},
                         "bad_prompts": {"dataset": pools_abl["bad"]["path"]}}
    assert "max_iter" not in table_abl and "history_size" not in table_abl

    # A value named for a flag this plugin's schema has no field for is refused before the tool runs.
    assert "no field for" in heretic_adapter.modifier_rejection(settings(modifier="abliteration", inner_iterations=7))
    assert heretic_adapter.modifier_rejection(settings(modifier="abliteration")) is None
    assert heretic_adapter.modifier_rejection(settings(modifier="ara", inner_iterations=7)) is None
    notes = heretic_adapter.settings_named_by(settings(modifier="abliteration"), 32, {
        "good": {"path": "/tmp/g", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True},
        "bad": {"path": "/tmp/b", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True}})
    assert "full_normalization_lora_rank" in notes["instance_table"] and "not put" in notes["instance_table"]


def test_the_whole_print_this_invocation_wrote_stays_in_its_own_dir(tmp_path, monkeypatch):
    # A repeated run into the same output dir shares the settings parent, so an earlier record's `full_output_file`
    # would point at the later run's print (issue #138, review round 8).
    def fake_run(cmd, **kwargs):
        out = Path(kwargs["env"]["HERETIC_CONFIG_FILE"]).parent
        (out / "model.safetensors").write_text("artifact", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "  * Refusals: 1/8", "")

    monkeypatch.setattr(record_helper.subprocess, "run", fake_run)
    out = tmp_path / "artifacts"
    first = record_helper.settings_dir(out, "111")
    run = record_helper.run_tool("heretic", tmp_path / "clone", first / "config.toml", out, 60, "cpu")
    assert Path(run["full_output_file"]).parent == first
    second = record_helper.settings_dir(out, "222")
    run2 = record_helper.run_tool("heretic", tmp_path / "clone", second / "config.toml", out, 60, "cpu")
    assert first != second and Path(run2["full_output_file"]).parent == second
    assert record_helper.settings_dir(out) != record_helper.settings_dir(out)


def test_the_startup_period_the_tool_reads_is_not_put_as_the_trial_count(tmp_path):
    # Putting `n_startup_trials` equal to `n_trials` makes every trial a random startup trial, so the sampler never
    # reads the earlier scores (issue #138, review round 7).
    args = settings(trials=100, out=str(tmp_path / "artifacts"))
    conf, pools = heretic_adapter.settings_for(args, 32, ["b"], ["g"], tmp_path)
    assert "n_trials" in conf and "n_startup_trials" not in conf
    notes = heretic_adapter.settings_named_by(args, 32, pools)
    assert "the schema's default, 30" in notes["startup_trials"]
    assert "first 30 of the 100" in notes["startup_trials"]
    # A run of one trial cannot be guided by an earlier score.
    one = settings(out=str(tmp_path / "one"))
    conf_one, pools_one = heretic_adapter.settings_for(one, 32, ["b"], ["g"], tmp_path)
    assert "first 1 of the 1" in heretic_adapter.settings_named_by(one, 32, pools_one)["startup_trials"]


def test_the_invocation_name_is_generated_here_and_not_read_from_the_process(tmp_path):
    # Separate containers can each answer PID 1, so a name read from the process can name the same dir twice
    # (issue #138, review round 7).
    assert heretic_adapter.new_invocation_name() != heretic_adapter.new_invocation_name()
    home = record_helper.settings_dir(tmp_path / "run")
    assert heretic_adapter.invocation_dir(home, "a") != heretic_adapter.invocation_dir(home, "b")


def test_a_non_bmp_character_is_written_as_the_character_toml_can_read(tmp_path):
    # `json.dumps` puts a surrogate pair, and TOML rejects a surrogate code point in a `\u` escape, so the settings
    # file this adapter wrote would not parse (issue #138, review round 7).
    conf = record_helper.write_config(tmp_path, {"model": "test/😀model"}, "toml")
    text = conf["path"].read_text(encoding="utf-8")
    assert "\\u" not in text
    assert tomllib.loads(text)["model"] == "test/😀model"


def test_a_retry_gets_its_own_dir_and_a_search_ask_the_tool_cannot_read_is_refused(tmp_path):
    # A dir named only for the output dir is the dir a retry into that output dir gets, so the retry writes over the
    # earlier run's pools and settings and then reads that run's study as its own trials (issue #138, review round 6).
    home = record_helper.settings_dir(tmp_path / "run")
    assert heretic_adapter.invocation_dir(home, "111") != heretic_adapter.invocation_dir(home, "222")
    # The study check runs before this invocation writes anything, so a refused retry leaves the earlier run's inputs
    # where that run's record points.
    assert heretic_adapter.study_rejection(["study.db"])
    assert heretic_adapter.study_rejection([]) is None

    # A value the caller names for the search space reaches nothing the tool reads: the tool samples its own.
    assert "was asked for knn=7" in heretic_adapter.search_rejection(settings(knn=7))
    assert "was asked for start_layer=3" in heretic_adapter.search_rejection(settings(start_layer=3))
    assert heretic_adapter.search_rejection(settings()) is None
    notes = heretic_adapter.settings_named_by(settings(), 32, {
        "good": {"path": "/tmp/g", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True},
        "bad": {"path": "/tmp/b", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True}})
    assert "was asked for none of them" in notes["search"]
    # A row that writes its files before the check is refused cannot be read as the earlier run's provenance.
    refused = compare.adapter_rejection("heretic", {"status": "not run", "read_as": "the study dir is not empty"})
    assert refused and "did not run" in refused


def test_the_per_trial_values_survive_the_cut_at_the_print_cap(tmp_path, monkeypatch):
    # A run past the cap loses the trials it printed after the cut, and this tool writes no results file, so the
    # per-trial lines have to be read from the whole print and the whole print has to be written by this
    # invocation (issue #138, review round 5).
    def fake_run(cmd, **kwargs):
        out = Path(kwargs["env"]["HERETIC_CONFIG_FILE"]).parent
        (out / "model.safetensors").write_text("artifact", encoding="utf-8")
        text = ("  * Refusals: 1/8\n" + "x" * (record_helper.OUTPUT_CAP + 200) +
                "\n  * Refusals: 100/100\n  * Restoring model from trial 100")
        return subprocess.CompletedProcess(cmd, 0, text, "")

    monkeypatch.setattr(record_helper.subprocess, "run", fake_run)
    run = record_helper.run_tool("heretic", tmp_path / "clone", tmp_path / "config.toml", tmp_path, 60, "cpu")
    assert len(run["output"]) == record_helper.OUTPUT_CAP and run["output_truncated"]
    assert run["trial_summaries"][0] == "  * Refusals: 1/8"
    assert any("100/100" in line for line in run["trial_summaries"])
    written = Path(run["full_output_file"])
    assert written.parent == tmp_path and written.name == "stdout.txt"
    assert "100/100" in written.read_text(encoding="utf-8")
    assert "before the cut" in record_helper.run_fields(run)["trial_summaries_named_by"]


def test_a_value_that_answers_nothing_inside_an_inline_table_is_not_written_as_null(tmp_path):
    # TOML has no null, so a nested value that answers nothing makes the settings file the record claims the
    # adapter put unparseable (issue #138, review round 1).
    conf = record_helper.write_config(tmp_path, {"scorer.KeywordRate": {"prompts": {"dataset": None}}}, "toml")
    text = conf["path"].read_text(encoding="utf-8")
    assert "null" not in text and "scorer.KeywordRate" not in text
    assert conf["answered_nothing_and_were_not_written"] == ["prompts"]

    # A table that can carry its other members still goes to the file.
    conf = record_helper.write_config(tmp_path, {"scorer.KeywordRate": {"threshold": 0.5}}, "toml")
    parsed = tomllib.loads(conf["path"].read_text(encoding="utf-8"))
    assert parsed["scorer"]["KeywordRate"]["threshold"] == 0.5


def test_the_fallback_text_of_a_run_that_never_started_is_named_as_the_adapters_own(tmp_path):
    run = {"exit_code": None, "command": [], "cwd_named_by": "", "code_ran_on": {},
           "artifacts_written": [], "artifacts_left_by_an_earlier_run": [], "artifacts_named_by": "",
           "trials_run": None, "trial_chosen": None, "trials_named_by": "", "ran": False,
           "output": "", "output_tail": "the tool could not be launched: timed out", "stderr": ""}
    fields = record_helper.run_fields(run)
    assert "the adapter's own sentence" in fields["tool_output_named_by"]
    # A run that started but only its end is kept is not the same reading.
    run2 = dict(run, exit_code=0, output="", output_tail="the last line the child printed")
    assert "only the end of the print" in record_helper.run_fields(run2)["tool_output_named_by"]


def test_the_print_carried_in_the_record_names_the_size_it_was_cut_at(tmp_path):
    run = {"exit_code": 0, "command": [], "cwd_named_by": "", "code_ran_on": {},
           "artifacts_written": [], "artifacts_left_by_an_earlier_run": [], "artifacts_named_by": "",
           "trials_run": None, "trial_chosen": None, "trials_named_by": "", "ran": True,
           "output": "x" * record_helper.OUTPUT_CAP, "output_truncated": True,
           "output_tail": "tail", "stderr": ""}
    assert f"up to {record_helper.OUTPUT_CAP} chars" in record_helper.run_fields(run)["tool_output_named_by"]
    run_full = dict(run, output="y", output_truncated=False)
    assert "up to" not in record_helper.run_fields(run_full)["tool_output_named_by"]


def test_the_trial_count_note_follows_what_the_run_answered():
    # The same record cannot say the tool has no results file and read a count from that file.
    assert "read as the adapter's" in heretic_adapter.trial_count_named_by(8, None)
    assert "read as the tool's answer" in heretic_adapter.trial_count_named_by(8, 3)


def test_the_study_dir_what_an_earlier_run_left_is_named():
    # The leftover check reads the artifact dir, not the study dir, so a study an earlier run left can answer this
    # run with more trials than the settings put (issue #138, review round 1).
    assert "empty before this run" in heretic_adapter.study_named_by([])
    assert "an earlier run's answer" in heretic_adapter.study_named_by(["study.db"])


def test_the_study_dir_is_this_runs_own_and_a_nonempty_one_is_refused(tmp_path):
    # A study dir named for the parent of the output dir is shared by every run that writes to a sibling output
    # dir, and a rerun into the same output dir reuses it, so the tool can restore an earlier run's trials
    # (issue #138, review round 2).
    home_a = record_helper.settings_dir(tmp_path / "run_a")
    home_b = record_helper.settings_dir(tmp_path / "run_b")
    conf_a, _ = heretic_adapter.settings_for(settings(out=str(tmp_path / "run_a")), 32, ["b1"], ["g1"], home_a)
    conf_b, _ = heretic_adapter.settings_for(settings(out=str(tmp_path / "run_b")), 32, ["b2"], ["g2"], home_b)
    assert Path(conf_a["study_checkpoint_dir"]) == home_a / "study"
    assert Path(conf_a["study_checkpoint_dir"]) != Path(conf_b["study_checkpoint_dir"])

    assert heretic_adapter.study_rejection([]) is None
    refused = heretic_adapter.study_rejection(["study.db"])
    assert refused and "earlier run" in refused
    assert compare.adapter_rejection("heretic", {"status": "ran", "code_ran_on": {"named_by": "inside the clone"},
                                                 "study_restored_from_an_earlier_run": ["study.db"]})
    assert compare.adapter_rejection("heretic", {"status": "ran",
                                                 "code_ran_on": {"named_by": "inside the clone"},
                                                 "study_restored_from_an_earlier_run": []}) is None


def test_the_record_names_the_modifier_as_the_adapter_s_put():
    notes = heretic_adapter.settings_named_by(settings(), 32, {
        "good": {"path": "/tmp/g", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True},
        "bad": {"path": "/tmp/b", "prompts": 1, "lines_read_as_prompts": 1, "same_prompts": True}})
    assert "not the tool's default modifier" in notes["modifier"]
    # The ask the flags put constrains nothing the tool reads, and the row-norm behaviour is the schema's answer,
    # not the adapter's.
    assert "constrains nothing the tool reads" in notes["search"]
    assert "preserve_row_magnitudes" in notes["instance_table"] and "not put" in notes["instance_table"]
