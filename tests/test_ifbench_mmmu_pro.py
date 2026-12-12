"""IFBench and MMMU Pro read through the official harness (issue #559).

Both are scored by the harness's own checks, so a run names no judge and no sandbox. MMMU Pro's questions come with
images and its formats are not one measurement, so the record names the format the run read, and a model that takes
no image input is refused before the harness is launched.

`subprocess.run` is patched: what is under test is what the command records, not whether evalscope is installed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

from ablator import hub_card
from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest


def _config_root(tmp_path: Path, blocks: dict) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": blocks}), encoding="utf-8")
    return root


def _model(tmp_path: Path, vision: bool) -> Path:
    model = tmp_path / ("vl" if vision else "text")
    model.mkdir(parents=True, exist_ok=True)
    config = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
              **({"vision_config": {"depth": 2}} if vision else {})}
    (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return model


def _agentic(tmp_path, monkeypatch, blocks: dict, model: Path, tasks: str) -> tuple[int, list, Path]:
    root = _config_root(tmp_path, blocks)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", str(model), "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", tasks, "--config-root", str(root)])
    return code, calls, run_dir


def test_mmmu_pro_reads_the_format_the_config_names(tmp_path, monkeypatch):
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, {"multimodal": {"enabled": True}},
                                    _model(tmp_path, vision=True), "mmmu_pro")
    assert code == 0
    args = calls[0][calls[0].index("--dataset-args") + 1]
    assert json.loads(args) == {"mmmu_pro": {"extra_params": {"dataset_format": "standard (10 options)"}}}
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    named = record["benchmarks"]["mmmu_pro"]
    assert named["dataset_format"] == "standard (10 options)"
    assert named["items_named"] == 1730 and named["primary_metric"] == "acc" and named["input_named"] == "image"
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["details"]["takes_image_input"] is True


def test_mmmu_pro_is_refused_for_a_model_that_takes_no_images(tmp_path, monkeypatch):
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, {"multimodal": {"enabled": True}},
                                    _model(tmp_path, vision=False), "mmmu_pro")
    assert code == 1 and not calls
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["status"] == "error" and "vision tower" in event["details"]["error"]
    assert event["details"]["takes_image_input"] is False


def test_a_model_whose_config_cannot_be_read_is_not_refused_on_a_guess(tmp_path):
    assert capability.takes_image_input(str(tmp_path / "nowhere")) is None


def test_a_vision_tower_named_another_way_is_not_refused(tmp_path):
    """PR #561 review round 1: a LLaVA-style config names its tower outside `vision_config`."""
    for name, config, expected in (
            ("llava", {"architectures": ["LlavaLlamaForCausalLM"], "mm_vision_tower": "openai/clip"}, True),
            ("unknown", {"architectures": ["SomethingNew"]}, None),
            ("phi3v", {"model_type": "phi3_v", "architectures": ["Phi3VForCausalLM"], "img_processor": {}}, None),
            ("remote", {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "auto_map": {"x": "y"}}, None),
            ("text", {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, False)):
        model = tmp_path / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps(config), encoding="utf-8")
        assert capability.takes_image_input(str(model)) is expected, name


def test_the_paired_comparison_reads_their_rows(tmp_path):
    """PR #561 review round 1: each row is read under the metric the adapter names as primary."""
    rows = tmp_path / "20261209_120000" / "reviews" / "m"
    rows.mkdir(parents=True)
    lines = [{"index": 0, "sample_score": {"sample_id": 0, "score": {"status": "success", "value": {"prompt_level_strict": 1.0}}}},
             {"index": 1, "sample_score": {"sample_id": 1, "score": {"status": "success", "value": {"prompt_level_strict": 0.0}}}},
             {"index": 2, "sample_score": {"sample_id": 2, "score": {"status": "parse_error", "value": {}}}}]
    (rows / "ifbench_default.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    assert capability.per_item_scores(tmp_path, "ifbench") == {"default::0": True, "default::1": False}


def test_ifbench_needs_no_judge_or_sandbox(tmp_path, monkeypatch):
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, {"instruction_following": {"enabled": True}},
                                    _model(tmp_path, vision=False), "ifbench")
    assert code == 0 and "--dataset-args" not in calls[0] and "--judge" not in calls[0]
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    named = record["benchmarks"]["ifbench"]
    assert named["items_named"] == 300 and named["primary_metric"] == "prompt_level_strict"
    assert named["license"] == "odc-by-1.0" and "dataset_format" not in named


def test_a_benchmark_left_off_in_the_config_is_not_read(tmp_path, monkeypatch):
    code, calls, _ = _agentic(tmp_path, monkeypatch, {}, _model(tmp_path, vision=False), "ifbench")
    assert code == 1 and not calls


def test_the_card_names_them_as_they_are_published():
    assert hub_card.benchmark_name("ifbench") == "IFBench"
    assert hub_card.benchmark_name("mmmu_pro") == "MMMU Pro"


def _mmmu_run(root: Path, fmt: str | None, snapshot: bool = True) -> str:
    """An MMMU Pro run as evalscope wrote it: the rows and the snapshot naming the format it read."""
    run = root / "20261209_120000"
    (run / "reviews" / "m").mkdir(parents=True)
    rows = [{"index": i, "sample_score": {"sample_id": i, "score": {"status": "success", "value": {"acc": 1.0}}}}
            for i in range(3)]
    (run / "reviews" / "m" / "mmmu_pro_Art.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                              encoding="utf-8")
    if not snapshot:
        return str(root)
    (run / "configs").mkdir()
    args = {"mmmu_pro": {"extra_params": {"dataset_format": fmt}}} if fmt else {}
    (run / "configs" / "task_config.yaml").write_text(yaml.safe_dump({"dataset_args": args}), encoding="utf-8")
    return str(root)


def test_two_mmmu_pro_formats_are_not_paired(tmp_path):
    """PR #561 review round 2: rows that share an id across formats are not the same question."""
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    pc = importlib.import_module("paired_compare")
    for name, fmt, paired, snapshot in (("same", "standard (10 options)", True, True),
                                        ("vision", "vision", False, True), ("unnamed", None, False, True),
                                        ("no_snapshot", None, False, False)):
        base = _mmmu_run(tmp_path / f"base_{name}", "standard (10 options)", snapshot)
        saved = sys.argv
        sys.argv = ["paired_compare.py", "--base-dir", base, "--arm",
                    f"ours={_mmmu_run(tmp_path / name, fmt, snapshot)}",
                    "--tasks", "mmmu_pro", "--out", str(tmp_path / f"{name}.json")]
        try:
            pc.main()
        finally:
            sys.argv = saved
        out = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        cell = next(row["mmmu_pro"] for row in out["rows"] if row["arm"] == "ours")
        assert ("error" not in cell) is paired, (name, cell)
        if paired:
            assert cell["paired_by"] == "sample_id" and cell["n"] == 3


def test_the_record_names_the_mirror_the_harness_reads():
    named = capability.benchmark_record("mmmu_pro")
    assert named["dataset"] == "AI-ModelScope/MMMU_Pro" and named["hf_dataset"] == "MMMU/MMMU_Pro"


def test_a_noise_floor_read_in_another_mmmu_pro_format_is_not_this_comparisons(tmp_path):
    """PR #561 review round 6: the format the repeat names is checked against the format the comparison read."""
    from ablator.evaluate.noise import conditions_mismatch

    row = {"conditions": {"tasks": ["mmmu_pro"], "dataset_format": "vision"}}
    assert conditions_mismatch(row, {"tasks": ["mmmu_pro"], "dataset_format": "standard (10 options)"})
    assert not conditions_mismatch(row, {"tasks": ["mmmu_pro"], "dataset_format": "vision"})


def test_a_null_repeat_reads_the_mmmu_pro_format_even_when_it_is_not_the_first_task(tmp_path):
    """PR #561 review round 5: the identity is read for the first task, so the format is checked per task."""
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    nr = importlib.import_module("null_repeat")

    def side(name, fmt):
        run = tmp_path / name / "20261209_120000"
        (run / "reviews" / "m").mkdir(parents=True)
        for task, field in (("ifbench", "prompt_level_strict"), ("mmmu_pro", "acc")):
            rows = [{"index": i, "sample_score": {"sample_id": i, "score": {"status": "success",
                                                                            "value": {field: 1.0}}}}
                    for i in range(3)]
            (run / "reviews" / "m" / f"{task}_default.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (run / "configs").mkdir()
        snapshot = {"model_id": "m", "seed": 0, "generation_config": {"max_tokens": 1024, "temperature": 0},
                    "dataset_args": {"mmmu_pro": {"extra_params": {"dataset_format": fmt}}}}
        (run / "configs" / "task_config.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
        return str(tmp_path / name)

    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", side("a", "standard (10 options)"),
                "--per-item-second", side("b", "vision"), "--tasks", "ifbench,mmmu_pro",
                "--out", str(tmp_path / "out.json")]
    try:
        nr.main()
    finally:
        sys.argv = saved
    rows = {row["scope"]: row for row in json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"]}
    assert rows["ifbench"]["n"] == 3
    assert rows["mmmu_pro"]["status"] == "unmeasured" and "format" in rows["mmmu_pro"]["reason"]


def test_a_format_mismatch_leaves_the_other_tasks_of_a_repeat_measured(tmp_path):
    """PR #561 review round 6: with MMMU Pro first, IFBench is still read, and a matching format is named."""
    import importlib
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    nr = importlib.import_module("null_repeat")

    def side(name, fmt):
        run = tmp_path / name / "20261209_120000"
        (run / "reviews" / "m").mkdir(parents=True)
        for task, field in (("ifbench", "prompt_level_strict"), ("mmmu_pro", "acc")):
            rows = [{"index": i, "sample_score": {"sample_id": i, "score": {"status": "success",
                                                                            "value": {field: 1.0}}}}
                    for i in range(3)]
            (run / "reviews" / "m" / f"{task}_default.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (run / "configs").mkdir()
        snapshot = {"model_id": "m", "seed": 0, "generation_config": {"max_tokens": 1024, "temperature": 0},
                    "dataset_args": {"mmmu_pro": {"extra_params": {"dataset_format": fmt}}}}
        (run / "configs" / "task_config.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
        return str(tmp_path / name)

    for second, measured in (("vision", False), ("standard (10 options)", True)):
        out = tmp_path / f"{measured}.json"
        saved = sys.argv
        sys.argv = ["null_repeat.py", "--per-item-first", side(f"a{measured}", "standard (10 options)"),
                    "--per-item-second", side(f"b{measured}", second), "--tasks", "mmmu_pro,ifbench",
                    "--out", str(out)]
        try:
            nr.main()
        finally:
            sys.argv = saved
        rows = {row["scope"]: row for row in json.loads(out.read_text(encoding="utf-8"))["rows"]}
        assert rows["ifbench"]["n"] == 3
        assert (rows["mmmu_pro"]["status"] != "unmeasured") is measured
        if measured:
            assert rows["mmmu_pro"]["conditions"]["dataset_format"] == "standard (10 options)"


def test_the_generation_config_does_not_depend_on_the_task_order(tmp_path, monkeypatch):
    """Issue #574: the config is read from every submitted task's block, and evalscope is handed `max_tokens`."""
    blocks = {"instruction_following": {"enabled": True, "gen_kwargs": "max_tokens=1024"},
              "code_generation": {"enabled": True, "gen_kwargs": "max_tokens=1024", "sandbox": "docker"}}
    configs = []
    for order in ("ifbench,scicode", "scicode,ifbench"):
        _, calls, _ = _agentic(tmp_path / order.replace(",", "_"), monkeypatch, blocks,
                               _model(tmp_path / order.replace(",", "_"), vision=False), order)
        configs.append(calls[0][calls[0].index("--generation-config") + 1])
    assert configs == ["max_tokens=1024", "max_tokens=1024"]


def test_tasks_whose_blocks_name_different_configs_are_refused_and_recorded(tmp_path, monkeypatch):
    blocks = {"instruction_following": {"enabled": True, "gen_kwargs": "max_tokens=512"},
              "code_generation": {"enabled": True, "gen_kwargs": "max_tokens=1024", "sandbox": "docker"}}
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench,scicode")
    assert code == 1 and not calls
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["status"] == "error" and "different generation configs" in event["details"]["error"]


def test_blocks_that_spell_one_config_differently_are_one_config(tmp_path, monkeypatch):
    blocks = {"instruction_following": {"enabled": True, "gen_kwargs": "max_tokens=1024 temperature=0"},
              "code_generation": {"enabled": True, "gen_kwargs": "temperature=0,max_tokens=1024", "sandbox": "docker"}}
    code, calls, _ = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench,scicode")
    assert code == 0 and len(calls) == 1


def test_a_default_written_as_json_is_handed_on_as_max_tokens(tmp_path, monkeypatch):
    blocks = {"gen_kwargs": '{"max_new_tokens":2048}', "instruction_following": {"enabled": True}}
    code, calls, _ = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench")
    assert code == 0 and json.loads(calls[0][calls[0].index("--generation-config") + 1]) == {"max_tokens": 2048}


def test_a_default_cap_is_handed_to_evalscope_as_max_tokens_and_recorded(tmp_path, monkeypatch):
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, {"instruction_following": {"enabled": True}},
                                    _model(tmp_path, vision=False), "ifbench")
    assert code == 0 and calls[0][calls[0].index("--generation-config") + 1] == "max_tokens=1024"
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert record["generation_budget"] == 1024


def test_a_named_max_new_tokens_is_refused_before_evalscope_runs(tmp_path, monkeypatch):
    import pytest

    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    with pytest.raises(RuntimeError, match="max_new_tokens"):
        capability.run_agentic("evalscope", "http://x", tmp_path, model_name="m", tasks=["ifbench"], gen_kwargs="max_new_tokens=64")
    assert calls == []


def test_a_json_config_with_spaces_is_read_whole_for_evalscope(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    with pytest.raises(RuntimeError, match="max_new_tokens"):
        capability.run_agentic("evalscope", "http://x", tmp_path, model_name="m", tasks=["ifbench"], gen_kwargs='{"max_new_tokens": 64}')
    assert capability.evalscope_generation_config('{"max_tokens": 64, "temperature": 0}') == {"max_tokens": 64,
                                                                                               "temperature": 0}


def test_a_translated_json_default_records_its_budget(tmp_path, monkeypatch):
    blocks = {"gen_kwargs": '{"max_new_tokens":2048}', "instruction_following": {"enabled": True}}
    code, _, run_dir = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench")
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert code == 0 and record["generation_budget"] == 2048


def test_json_configs_with_spaces_are_compared_and_translated_as_evalscope_reads_them(tmp_path, monkeypatch):
    blocks = {"instruction_following": {"enabled": True, "gen_kwargs": '{"max_tokens": 512}'},
              "code_generation": {"enabled": True, "gen_kwargs": '{"max_tokens": 1024}', "sandbox": "docker"}}
    code, calls, _ = _agentic(tmp_path / "a", monkeypatch, blocks, _model(tmp_path / "a", vision=False),
                              "ifbench,scicode")
    assert code == 1 and not calls
    blocks = {"gen_kwargs": '{"max_new_tokens": 2048}', "instruction_following": {"enabled": True}}
    code, calls, _ = _agentic(tmp_path / "b", monkeypatch, blocks, _model(tmp_path / "b", vision=False), "ifbench")
    assert code == 0 and json.loads(calls[0][calls[0].index("--generation-config") + 1]) == {"max_tokens": 2048}


def test_a_task_with_no_block_config_is_compared_on_the_default_it_reads(tmp_path, monkeypatch):
    """PR #626 review round 4: a task whose block names no config runs under the capability default, so a run that
    pairs it with a task naming another cap is refused, and one whose caps agree runs."""
    scicode = {"enabled": True, "gen_kwargs": "max_tokens=1024", "sandbox": "docker"}
    blocks = {"gen_kwargs": "max_new_tokens=512", "instruction_following": {"enabled": True},
              "code_generation": scicode}
    code, calls, _ = _agentic(tmp_path / "a", monkeypatch, blocks, _model(tmp_path / "a", vision=False),
                              "ifbench,scicode")
    assert code == 1 and not calls
    blocks = {"gen_kwargs": "max_new_tokens=1024", "instruction_following": {"enabled": True},
              "code_generation": scicode}
    code, calls, run_dir = _agentic(tmp_path / "b", monkeypatch, blocks, _model(tmp_path / "b", vision=False),
                                    "ifbench,scicode")
    assert code == 0 and calls[0][calls[0].index("--generation-config") + 1] == "max_tokens=1024"
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert "ifbench" in event["details"]["gen_kwargs_read_as"]


def test_only_the_cap_key_is_renamed_not_the_same_text_in_another_value(tmp_path, monkeypatch):
    blocks = {"gen_kwargs": "temperature=0,max_new_tokens=1024 stop=max_new_tokens=",
              "instruction_following": {"enabled": True}}
    code, calls, _ = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench")
    assert code == 0
    assert calls[0][calls[0].index("--generation-config") + 1] == "temperature=0,max_tokens=1024 stop=max_new_tokens="


def test_a_quoted_default_is_not_rewritten_but_refused_and_recorded(tmp_path, monkeypatch):
    blocks = {"gen_kwargs": 'stop="hello max_new_tokens=world" max_new_tokens=1024',
              "instruction_following": {"enabled": True}}
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, blocks, _model(tmp_path, vision=False), "ifbench")
    assert code == 1 and not [call for call in calls if call and call[0] == "evalscope"]
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["status"] == "error" and "max_tokens" in event["details"]["error"]
