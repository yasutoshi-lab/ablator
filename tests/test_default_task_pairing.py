"""Every default capability task is read on paired items when the per-item logs are there (issue #576)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from ablator.evaluate.capability import (
    DEFAULT_TASKS,
    HARNESS_FIELDS,
    HARNESS_ITEM_KEY,
    compare,
    per_item_scores,
)

STAMP = "2026-12-11T00-00-00.000000"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _arm(root: Path, results: dict, group_subtasks: dict, logs: dict[str, list[dict]]) -> Path:
    """An arm dir laid out as `run_lm_eval` leaves it: the record and the per-item logs in the model dir."""
    model = root / "m"
    model.mkdir(parents=True)
    # The run names its backend and the cap its tasks ran under, as an lm-eval record does.
    record = {"results": results, "group_subtasks": group_subtasks,
              "config": {"model": "hf", "model_args": "pretrained=m", "gen_kwargs": {"max_gen_toks": 256}},
              "configs": {task: {"generation_kwargs": {"max_gen_toks": 256}} for task in logs}}
    (model / f"lm_eval_results_{STAMP}.json").write_text(json.dumps(record), encoding="utf-8")
    for task, rows in logs.items():
        (model / f"samples_{task}_{STAMP}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return root


def test_every_default_task_names_a_per_item_field_and_an_item_key():
    assert [task for task in DEFAULT_TASKS if task not in HARNESS_FIELDS] == []
    assert [task for task in DEFAULT_TASKS if task not in HARNESS_ITEM_KEY] == []


MMLU_TREE = {"mmlu": ["mmlu_stem", "mmlu_other"], "mmlu_stem": ["mmlu_anatomy"], "mmlu_other": ["mmlu_virology"],
             "mmlu_anatomy": [], "mmlu_virology": []}


def _mmlu_arm(root: Path, right: dict[str, list[int]], skip: str | None = None) -> Path:
    logs = {leaf: [{"doc_id": i, "filter": "none", "acc": float(i in right[leaf])} for i in range(4)]
            for leaf in ("mmlu_anatomy", "mmlu_virology") if leaf != skip}
    share = sum(len(v) for v in right.values()) / 8
    return _arm(root, {"mmlu": {"acc,none": share, "acc_stderr,none": 0.1}}, MMLU_TREE, logs)


def test_a_group_is_paired_over_all_its_subtasks_items(tmp_path):
    base = _mmlu_arm(tmp_path / "base", {"mmlu_anatomy": [0, 1, 2, 3], "mmlu_virology": [0, 1, 2, 3]})
    edited = _mmlu_arm(tmp_path / "edited", {"mmlu_anatomy": [0, 1], "mmlu_virology": [0, 1, 2, 3]})

    items = per_item_scores(base, "mmlu")
    # `doc_id` restarts in each subtask, so the items are named by their subtask too.
    assert sorted(items) == sorted(f"{leaf}/{i}" for leaf in ("mmlu_anatomy", "mmlu_virology") for i in range(4))

    def scores(arm: Path) -> dict:
        record = json.loads(next((arm / "m").glob("lm_eval_results_*")).read_text(encoding="utf-8"))
        return {"scores": record["results"]}

    before, after = scores(base), scores(edited)
    entry = compare(before, after, base_dir=base, edited_dir=edited)["deltas"]["mmlu"]
    assert entry["method"] == "bootstrap_ci"
    assert entry["n_pairs"] == 8
    assert entry["paired_delta_pp"] == -25.0
    assert entry["paired_by"] == "subtask/doc_id"


def test_a_group_with_a_subtask_log_missing_is_not_read_on_part_of_its_items(tmp_path):
    arm = _mmlu_arm(tmp_path / "base", {"mmlu_anatomy": [0], "mmlu_virology": [0]}, skip="mmlu_virology")
    assert per_item_scores(arm, "mmlu") == {}


def test_gsm8k_cot_is_read_on_the_filter_its_score_is_read_on(tmp_path):
    # The strict row comes last, so a reader that took every filter would end on it.
    rows = [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0},
            {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0}]
    arm = _arm(tmp_path / "base", {"gsm8k_cot": {"exact_match,flexible-extract": 1.0}}, {"gsm8k_cot": []},
               {"gsm8k_cot": rows})
    assert per_item_scores(arm, "gsm8k_cot") == {0: True}


def test_gpqa_is_read_on_acc_norm_as_its_score_is(tmp_path):
    rows = [{"doc_id": 0, "filter": "none", "acc": 0.0, "acc_norm": 1.0}]
    arm = _arm(tmp_path / "base", {"gpqa_diamond_zeroshot": {"acc_norm,none": 1.0, "acc,none": 0.0}},
               {"gpqa_diamond_zeroshot": []}, {"gpqa_diamond_zeroshot": rows})
    assert per_item_scores(arm, "gpqa_diamond_zeroshot") == {0: True}


def test_the_repeat_names_the_tasks_it_cannot_read(tmp_path, monkeypatch, capsys):
    nr = importlib.import_module("null_repeat")
    first = _arm(tmp_path / "first", {"ifeval": {"prompt_level_strict_acc,none": 1.0}}, {"ifeval": []},
                 {"ifeval": [{"doc_id": 0, "filter": "none", "prompt_level_strict_acc": True}]})
    second = _arm(tmp_path / "second", {"ifeval": {"prompt_level_strict_acc,none": 1.0}}, {"ifeval": []},
                  {"ifeval": [{"doc_id": 0, "filter": "none", "prompt_level_strict_acc": True}]})
    monkeypatch.setattr(sys, "argv", ["null_repeat.py", "--tasks", "ifeval,unknown_task",
                                      "--per-item-first", str(first), "--per-item-second", str(second),
                                      "--out", str(tmp_path / "noise.json")])
    nr.main()
    assert "not read: unknown_task" in capsys.readouterr().err


def test_a_group_whose_subtask_log_holds_no_row_on_the_filter_is_not_read(tmp_path):
    tree = {"mmlu_pro": ["mmlu_pro_law", "mmlu_pro_math"], "mmlu_pro_law": [], "mmlu_pro_math": []}
    logs = {"mmlu_pro_law": [{"doc_id": 0, "filter": "custom-extract", "exact_match": 1.0}],
            "mmlu_pro_math": [{"doc_id": 0, "filter": "none", "exact_match": 1.0}]}
    arm = _arm(tmp_path / "base", {"mmlu_pro": {"exact_match,custom-extract": 1.0}}, tree, logs)
    assert per_item_scores(arm, "mmlu_pro") == {}


def test_the_paired_table_reads_a_group_from_its_subtasks_logs(tmp_path, monkeypatch):
    pc = importlib.import_module("paired_compare")
    base = _mmlu_arm(tmp_path / "base", {"mmlu_anatomy": [0, 1, 2, 3], "mmlu_virology": [0, 1, 2, 3]})
    edited = _mmlu_arm(tmp_path / "edited", {"mmlu_anatomy": [0, 1], "mmlu_virology": [0, 1, 2, 3]})
    monkeypatch.setattr(sys, "argv", ["paired_compare.py", "--base-dir", str(base), "--arm", f"edited={edited}",
                                      "--tasks", "mmlu", "--out", str(tmp_path / "paired.json")])
    pc.main()
    rows = {row["arm"]: row for row in json.loads((tmp_path / "paired.json").read_text(encoding="utf-8"))["rows"]}
    assert "error" not in rows["edited"]["mmlu"]


def test_a_filter_the_caller_names_is_kept(tmp_path):
    rows = [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0},
            {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0}]
    arm = _arm(tmp_path / "base", {"gsm8k_cot": {"exact_match,flexible-extract": 1.0}}, {"gsm8k_cot": []},
               {"gsm8k_cot": rows})
    assert per_item_scores(arm, "gsm8k_cot", filter_name="strict-match") == {0: False}


def test_a_group_whose_subtask_rows_name_no_value_on_the_metric_is_not_read(tmp_path):
    arm = _mmlu_arm(tmp_path / "base", {"mmlu_anatomy": [0], "mmlu_virology": [0]})
    log = next((arm / "m").glob("samples_mmlu_virology_*"))
    log.write_text(json.dumps({"doc_id": 0, "filter": "none"}) + "\n", encoding="utf-8")
    assert per_item_scores(arm, "mmlu") == {}


def test_a_group_noise_record_is_read_by_the_decision(tmp_path, monkeypatch):
    from ablator.evaluate.noise import null_repeat_record

    nr = importlib.import_module("null_repeat")
    first = _mmlu_arm(tmp_path / "first", {"mmlu_anatomy": [0, 1], "mmlu_virology": [0, 1]})
    second = _mmlu_arm(tmp_path / "second", {"mmlu_anatomy": [0, 1], "mmlu_virology": [0, 1]})
    out = tmp_path / "noise.json"
    monkeypatch.setattr(sys, "argv", ["null_repeat.py", "--tasks", "mmlu", "--per-item-first", str(first),
                                      "--per-item-second", str(second), "--out", str(out)])
    nr.main()
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["pairing"]["paired_by"] == "subtask/doc_id"
    assert row["status"] == "measured"
    # The decision that names the same conditions and items takes the record; on main it refused the pairing name.
    run = dict(row["conditions"], names=row["pairing"]["names"])
    assert null_repeat_record(str(out), "mmlu", run)["status"] == "measured"


def test_a_task_log_whose_rows_name_no_value_on_the_metric_is_not_read_as_wrong_answers(tmp_path):
    rows = [{"doc_id": 0, "filter": "none", "acc": 1.0}, {"doc_id": 1, "filter": "none"}]
    arm = _arm(tmp_path / "base", {"gpqa_diamond_zeroshot": {"acc_norm,none": 0.5}}, {"gpqa_diamond_zeroshot": []},
               {"gpqa_diamond_zeroshot": rows})
    assert per_item_scores(arm, "gpqa_diamond_zeroshot") == {}


def test_the_task_metric_named_by_the_caller_is_read_on_the_task_filter(tmp_path):
    rows = [{"doc_id": 0, "filter": "flexible-extract", "exact_match": 1.0},
            {"doc_id": 0, "filter": "strict-match", "exact_match": 0.0}]
    arm = _arm(tmp_path / "base", {"gsm8k_cot": {"exact_match,flexible-extract": 1.0}}, {"gsm8k_cot": []},
               {"gsm8k_cot": rows})
    assert per_item_scores(arm, "gsm8k_cot", "exact_match") == {0: True}
