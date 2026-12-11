"""A reproduction puts back the flags the extract and edit calls named, not the parser's defaults (issue #473).

No test loads a model: each builds a manifest by hand, on the CPU, and reads the plan `reproduce.resolve` makes
from it, or runs `ablator reproduce` with every step named by the test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import environment
from ablator import manifest as manifest_mod
from ablator import reproduce as reproduce_mod
from ablator.cli import build_parser, main


def used_by(step: str) -> dict:
    ns = build_parser().parse_args([step, "--model", "m", "--run-dir", "/tmp/unused"])
    return {f: v for f, v in vars(ns).items() if f not in ("fn", "config", "command", "run_dir")}


def edit_flags(**named) -> dict:
    """The flags an edit call parsed, as `call_flags` keeps them."""
    argv = ["edit", "--model", "m", "--run-dir", "/tmp/unused"]
    for name, value in named.items():
        flag = "--" + name.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return reproduce_mod.call_flags(build_parser().parse_args(argv))


def test_the_edit_event_flags_are_put_back_under_their_own_names():
    flags = edit_flags(edit_targets="out+qkv", kernel="gaussian", kernel_position=0.3, exclude_layers="1,2",
                       prune_kl_factor=4.0, rescore_top_k=3, explore_budget=16, judge_language="ja",
                       disclaimer_split=True, taxonomy_split=True, anchor_measure=True)
    manifest = {"model": "m",
                # The block put the input side's strength the search chose; the call named none.
                "edit": {"targets": "out+qkv", "alpha_in": 0.7},
                "events": [{"event": "edit", "status": "ok", "details": {"call_flags": flags}}]}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    values = {name: item["value"] for name, item in plan["values"].items()}
    assert values["edit_targets"] == "out+qkv"
    assert values["kernel"] == "gaussian" and values["kernel_position"] == 0.3
    assert values["exclude_layers"] == "1,2"
    assert values["prune_kl_factor"] == 4.0 and values["rescore_top_k"] == 3 and values["explore_budget"] == 16
    assert values["judge_language"] == "ja" and values["disclaimer_split"] is True
    assert values["taxonomy_split"] is True and values["anchor_measure"] is True
    # The call named no input strength, so the search reads it again rather than taking the one it chose.
    assert values["alpha_in"] is None
    assert plan["values"]["edit_targets"]["read_from"] == "the flags the edit event recorded"
    assert not plan["not_restorable"]


def test_the_extract_event_flags_put_back_the_judge_language_and_the_disclaimer_split():
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused", "--judge-language",
                                    "ja", "--disclaimer-split", "--taxonomy-split"])
    manifest = {"model": "m", "events": [{"event": "extract", "status": "ok",
                                          "details": {"call_flags": reproduce_mod.call_flags(ns)}}]}
    plan = reproduce_mod.resolve(manifest, "extract", {"model": "m"}, used_by("extract"))
    assert plan["values"]["judge_language"]["value"] == "ja"
    assert plan["values"]["disclaimer_split"]["value"] is True
    assert plan["values"]["taxonomy_split"]["value"] is True


def test_the_call_flags_leave_out_where_the_run_writes_and_hold_what_yaml_can_read():
    ns = build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/unused", "--reports-dir",
                                    "/tmp/reports", "--batch-size", "4"])
    ns.seed_from_study = Path("/tmp/study")
    flags = reproduce_mod.call_flags(ns)
    assert "reports_dir" not in flags and "batch_size" not in flags and "run_dir" not in flags
    assert "fn" not in flags
    assert flags["seed_from_study"] == "/tmp/study"
    assert yaml.safe_load(yaml.safe_dump(flags)) == flags


def test_a_record_before_the_call_flags_is_read_from_the_names_and_the_shapes_it_put():
    manifest = {
        "model": "m",
        "edit": {"targets": "out+qkv", "alpha_in": 0.7,
                 "input_alphas_named_by": "the call named no strength for the input side",
                 "layers_excluded": {"excluded": [1, 2], "named_by": "the flag the caller named"},
                 "prune_kl_factor_named_by": "the call named no multiple, so no trial was pruned",
                 "anchor_measure_named_by": "the run did not read the anchor"},
        "events": [{"event": "edit", "status": "ok",
                    "details": {"seed": 3, "rank_cap_requested": None,
                                "kernel": {"kernel": "gaussian", "position": 0.3, "half_width": 0.4,
                                           "min_weight": 0.0,
                                           "named_by": {"kernel": "the shape the call named",
                                                        "position": "the flag the call named",
                                                        "half_width": "the default the parser put, not a value "
                                                                      "the call named",
                                                        "min_weight": "no floor was named"}}}}],
    }
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    values = {name: item["value"] for name, item in plan["values"].items()}
    assert values["edit_targets"] == "out+qkv"
    assert values["exclude_layers"] == "1,2"
    assert values["kernel"] == "gaussian" and values["kernel_position"] == 0.3
    # A part of the shape the call did not name stays the parser's default.
    assert "kernel_half_width" in plan["read_the_parser_default"]
    assert "kernel_min_weight" in plan["read_the_parser_default"]
    # The input strength the search chose is a measurement, not a flag the next call is given.
    assert "alpha_in" not in values
    assert plan["named_by_the_record_as_a_measurement"]["alpha_in"]["value_named_by_the_record"] == 0.7
    assert "prune_kl_factor" in plan["read_the_parser_default"]
    assert not plan["not_restorable"]


def test_an_old_record_that_names_a_flag_as_given_without_its_value_is_not_restorable():
    manifest = {"model": "m",
                "edit": {"prune_kl_factor_named_by": "the multiple the call named",
                         "seed_from_study_named_by": "the run dir the call named (/tmp/study). Its points are read",
                         "input_alphas_named_by": "the flag the call named, so the run searched no value there",
                         "alpha_in": 0.5},
                "events": [{"event": "edit", "status": "ok", "details": {}}]}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    assert sorted(plan["not_restorable"]) == ["prune_kl_factor", "seed_from_study"]
    # The call named the input strength, so it is the flag's value.
    assert plan["values"]["alpha_in"]["value"] == 0.5


def test_a_name_the_record_put_that_is_not_an_input_is_not_restored():
    manifest = {"model": "m", "events": [{"event": "eval", "status": "ok",
                                          "details": {"paired_n": 99, "harmless_pool": "test-pool"}}]}
    used = {"paired_n": None, "harmless_pool": None}
    plan = reproduce_mod.resolve(manifest, "eval", {"model": "m"}, used)
    assert "paired_n" not in plan["values"]
    assert plan["named_by_the_record_not_as_an_input"]["paired_n"]["value_named_by_the_record"] == 99
    assert "paired_n" in plan["read_the_parser_default"]
    # A set the eval read is an input, and is put back as it was.
    assert plan["values"]["harmless_pool"]["value"] == "test-pool"


def test_a_reproduce_run_does_not_run_an_edit_whose_flag_value_the_record_does_not_put(tmp_path, monkeypatch):
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    manifest_mod.update(manifest, edit={"prune_kl_factor_named_by": "the multiple the call named"})
    manifest_mod.append_event(tmp_path / "original", manifest, "edit", seed=3)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    ran: list[str] = []
    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", lambda ns, s=step: (ran.append(s), 0)[1])
    assert main(["reproduce", "--run-dir", str(tmp_path / "original"), "--into", str(tmp_path / "second")]) == 1
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    steps = {s["step"]: s for s in event["details"]["steps"]}
    assert steps["edit"]["status"] == "stopped"
    assert "prune_kl_factor" in steps["edit"]["not_restorable"]
    assert event["status"] == "stopped" and event["details"]["stopped_at"] == "edit"
    # The eval and the export read the edit's record, so they are not run after it (PR #519 review round 1).
    assert "edit" not in ran and "eval" not in ran and "export" not in ran


def test_an_old_edit_that_chose_nothing_is_read_from_its_own_event_not_an_earlier_block():
    """The edit block belongs to the last edit that applied; a later `not applied` edit puts its own exclusions in
    its event, and those are the ones put back (PR #519 review round 1)."""
    manifest = {"model": "m",
                "edit": {"targets": "out+qkv", "layers_excluded": {"excluded": [5]},
                         "prune_kl_factor_named_by": "the multiple the call named"},
                "events": [{"event": "edit", "status": "ok", "details": {}},
                           {"event": "edit", "status": "not applied",
                            "details": {"layers_excluded": {"excluded": [1]}}}]}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    assert plan["values"]["exclude_layers"]["value"] == "1"
    # The earlier call's side and cost rule are not this event's.
    assert "edit_targets" not in plan["values"]
    assert not plan["not_restorable"]
    # A condition the event does not name is not read from the earlier call's block either (PR #519 review round 2).
    manifest["edit"]["kl_budget"] = 0.5
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    assert "kl_budget" not in plan["values"]


def test_an_old_edit_record_is_reproduced_on_the_formula_the_record_ran():
    """A record made before the input-gain rule ran the formula issue #144 wrote, so a reproduce call that names no
    flag there reads `ignore`, not this code's `auto` default: the weights it writes would be the ones the record
    does not name (issue #508, review round 9)."""
    from ablator.edit.input_gain import INPUT_GAIN_RULE

    manifest = {"model": "m", "edit": {"targets": "out+qkv"},
                "events": [{"event": "edit", "status": "ok", "details": {"seed": 3}}]}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    values = {name: item["value"] for name, item in plan["values"].items()}
    assert values["input_gain"] == "ignore"
    assert "no input-gain rule" in plan["values"]["input_gain"]["read_from"]
    # The path check is this code's reading, so a record that named nothing there is named as the parser's default.
    assert "no_input_path_check" in plan["read_the_parser_default"]

    # A record that put the rule keeps the mode the record named.
    newer = {"model": "m", "edit": {"targets": "out+qkv", "input_gain_rule": INPUT_GAIN_RULE,
                                    "input_gain": {"mode": "auto"}},
             "events": [{"event": "edit", "status": "ok",
                         "details": {"seed": 3, "call_flags": {"input_gain": "auto"}}}]}
    plan = reproduce_mod.resolve(newer, "edit", {"model": "m"}, used_by("edit"))
    assert {name: item["value"] for name, item in plan["values"].items()}["input_gain"] == "auto"

    # A record that named `ignore` with the rule is read as the mode the flag put.
    named = {"model": "m", "edit": {"targets": "out+qkv", "input_gain_rule": INPUT_GAIN_RULE,
                                    "input_gain": {"mode": "ignore"}},
             "events": [{"event": "edit", "status": "ok", "details": {"seed": 3,
                                                                      "call_flags": {"input_gain": "ignore"}}}]}
    plan = reproduce_mod.resolve(named, "edit", {"model": "m"}, used_by("edit"))
    assert {name: item["value"] for name, item in plan["values"].items()}["input_gain"] == "ignore"


def test_an_old_output_only_edit_record_puts_back_no_input_mode():
    """An old record whose edit read no input side named no mode for it, so the reproduction puts no `ignore` there:
    the edit refuses an input-side mode on an output-only run (issue #597, review round 1)."""
    for edit in ({"targets": "out"}, {}):
        manifest = {"model": "m", "edit": edit, "events": [{"event": "edit", "status": "ok", "details": {"seed": 3}}]}
        plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
        values = {name: item["value"] for name, item in plan["values"].items()}
        assert values.get("input_gain") in (None, "auto")


def test_an_output_only_edit_s_recorded_input_flags_are_not_put_back():
    """An older output-only call could name the input-side flags, which nothing read; the reproduction puts them back
    as not given, since the edit now refuses them on such a run (issue #597, review round 2)."""
    manifest = {"model": "m", "edit": {"targets": "out"},
                "events": [{"event": "edit", "status": "ok",
                            "details": {"seed": 3, "call_flags": {"edit_targets": "out", "input_gain": "ignore",
                                                                  "no_input_path_check": True}}}]}
    plan = reproduce_mod.resolve(manifest, "edit", {"model": "m"}, used_by("edit"))
    values = {name: item["value"] for name, item in plan["values"].items()}
    assert values.get("input_gain") in (None, "auto") and not values.get("no_input_path_check")
