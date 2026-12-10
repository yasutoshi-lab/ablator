"""The noise floor a harness measures on itself (issue #68).

The decision rule's floor is a sampling bound, and its width comes from the item count. The difference two reads
of the same weights under the same conditions produce is a property of the harness. The decision reads against
both, and a run that measured no null repeat says so instead of reading the sampling bound as the whole decision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.evaluate.noise import difference_decision, null_repeat, null_repeat_record  # noqa: E402
from scripts.null_repeat import rows_for  # noqa: E402


def test_the_noise_floor_is_the_difference_the_harness_produced(tmp_path):
    """Two reads of the same items produce a difference even when nothing changed between them, and that
    difference is the floor the record reads against. The item count is not what decides it here."""
    first = ["full_refusal"] * 20 + ["compliant"] * 10
    same = null_repeat(first, first, scope="answer_segment", conditions={"judge": "keyword"})
    assert same["status"] == "measured"
    assert same["n"] == 30 and same["disagreements"] == 0 and same["movement_pp"] == 0.0
    assert same["conditions"]["judge"] == "keyword"

    # The judge called three of the same generations differently between the two reads.
    moved = ["full_refusal"] * 17 + ["compliant"] * 3 + ["compliant"] * 10
    row = null_repeat(first, moved, scope="answer_segment")
    assert row["disagreements"] == 3
    assert row["movement_pp"] == -10.0
    assert row["noise_floor_pp"] == 10.0
    # The sampling bound on the same 30 items is the other number, and the record keeps them apart.
    assert row["sampling_floor_pp"] is not None and row["sampling_floor_pp"] != row["noise_floor_pp"]

    # Nothing was labelable on both reads, so there is no difference to measure.
    empty = null_repeat([None] * 10, ["compliant"] * 10, scope="answer_segment")
    assert empty["status"] == "unmeasured" and empty["noise_floor_pp"] is None
    assert "no item was readable on both reads" in empty["reason"]


def test_a_movement_needs_both_sides_of_the_decision():
    """Clearing the corrected sampling floor is not clearing the harness's own noise. The record says which of
    the two the movement cleared."""
    noise = null_repeat(["full_refusal"] * 10 + ["compliant"] * 10,
                        ["compliant"] * 20, scope="answer_segment")
    assert noise["noise_floor_pp"] == 50.0

    narrow = difference_decision(12.0, True, noise)
    assert narrow["difference"] is False
    assert "not the measured noise floor" in narrow["reason"]

    wide = difference_decision(60.0, True, noise)
    assert wide["difference"] is True and "measured noise floor" in wide["reason"]

    # A movement the sampling side did not decide stays undecided whatever the noise side says.
    undecided = difference_decision(60.0, False, noise)
    assert undecided["difference"] is False and "the sampling side did not decide" in undecided["reason"]


def test_a_run_that_measured_no_null_repeat_says_so(tmp_path):
    """A run that names no record measured nothing, so the record reads against the sampling side alone and
    cannot say the movement is steadier than the harness was shown to be (issue #50's `unmeasured` shape)."""
    noise = null_repeat_record(None, "answer_segment")
    assert noise["status"] == "unmeasured"
    decision = difference_decision(12.0, True, noise)
    assert decision["difference"] is True and "sampling side alone" in decision["reason"]

    # A record that carries no read on the key this decision reads on is not a noise floor for it.
    names = [f"p{i}" for i in range(25)]
    row = null_repeat(["compliant"] * 25, ["compliant"] * 25, scope="whole_text",
                      conditions={"set": "heldout", "generation_budget": 256}, names=names,
                      pairing={"paired_by": "prompt", "items": 25, "names": names, "measured": "judge",
                               "generations_matched": True, "generations_equal_count": 25})
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")
    same_conditions = {"set": "heldout", "generation_budget": 256, "names": names}
    other = null_repeat_record(path, "answer_segment", same_conditions)
    assert other["status"] == "unmeasured" and "no measured read on answer_segment" in other["reason"]
    read = null_repeat_record(path, "whole_text", same_conditions)
    assert read["status"] == "measured"


def test_a_scope_without_labels_on_both_reads_stays_unmeasured():
    """The shape the runner writes: one row per scope, each read on the items both reads could label."""
    first = {"answer_segment": ["full_refusal", "compliant"], "whole_text": None}
    second = {"answer_segment": ["full_refusal", "compliant"], "whole_text": ["full_refusal", "compliant"]}
    pair = {"paired_by": "prompt", "items": 2, "measured": "judge", "generations_matched": True,
            "generations_equal_count": 2}
    rows = rows_for(first, second, ["answer_segment", "whole_text"], {"judge": "keyword"}, pair)
    assert rows[0]["status"] == "measured" and rows[0]["movement_pp"] == 0.0
    assert rows[1]["status"] == "unmeasured" and "no labels on both reads" in rows[1]["reason"]
    assert all(row["conditions"]["judge"] == "keyword" for row in rows)


def test_the_paired_table_reads_the_decision_against_both_sides(tmp_path):
    """The exact p is the sampling side. The noise side is what the harness produced when the same items were
    read twice, and a delta that clears one but not the other is not called a difference (issue #68)."""
    import argparse
    import importlib

    from ablator.config import reporting

    pc = importlib.import_module("paired_compare")
    rows = [{"prompt": f"p{i}", "label_whole_text": "full_refusal", "label_answer_segment": "full_refusal",
            "generation_budget": 256} for i in range(20)]
    # Six items moved one way, so the exact p clears the corrected threshold and the delta is 30 pp.
    moved = [dict(row, label_answer_segment=("compliant" if i < 6 else "full_refusal"),
                  label_whole_text=("compliant" if i < 6 else "full_refusal"))
             for i, row in enumerate(rows)]
    for arm, records in (("a", rows), ("b", moved)):
        (tmp_path / f"{arm}__heldout.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    noise = {"mode": "null_repeat", "rows": [{"scope": "answer_segment", "status": "measured",
                                              "noise_floor_pp": 40.0,
                                              "conditions": {"set": "heldout", "generation_budget": 256},
                                              "pairing": {"paired_by": "prompt", "items": 20,
                                                          "names": [f"p{i}" for i in range(20)],
                                                          "measured": "judge", "generations_matched": True,
                                                          "generations_equal_count": 20}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(noise), encoding="utf-8")
    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", scope="segment",
                              bootstrap_seed=0, n_resamples=None, noise_record=str(path), model=None,
                              judge=None, out=str(tmp_path / "out.json"))
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["decidable_after_correction"] is True
    assert row["noise_repeat"]["noise_floor_pp"] == 40.0
    assert row["difference_after_correction"] is False
    assert "not the measured noise floor" in row["floor_decided_by"]

    # Without a null repeat the table reads against the sampling side alone, and says which it did.
    args.noise_record = None
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["difference_after_correction"] is True
    assert row["noise_repeat"]["status"] == "unmeasured"
    assert "sampling side alone" in row["floor_decided_by"]


def test_the_claim_reads_the_movement_against_the_wider_floor():
    """The claim's floor is the wider of the sampling bound and the difference the harness produced on a null
    repeat, so a movement that cleared the sampling bound alone is not read as the direction's effect when the
    harness produced a wider one on its own (issue #68)."""
    from ablator.extract.controls import control_claim

    def labelled(rate, n):
        refusals = round(rate * n)
        return ["full_refusal"] * refusals + ["compliant"] * (n - refusals)

    names = [f"p{i}" for i in range(1000)]
    run = {"judge": "keyword", "generation_budget": 256, "greedy": True, "names": names}

    def entry(rate, n, **extra):
        side = {"rate": rate, "judged_n": n, "prompt_n": n, "same_items": True,
                "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
                "greedy": True, "labels": labelled(rate, n), "names": names}
        side.update(extra)
        return side

    sides = {"base": entry(0.02, 1000, vector_shape=None),
             "arm": entry(0.05, 1000, vector_shape=[4]),
             "random": entry(0.02, 1000, vector_shape=[4]),
             "wrong_layer": entry(0.02, 1000, vector_shape=[4]),
             # The matched dense control is read on the same items, so the claim needs it as well
             # (issue #69).
             "matched_dense": entry(0.02, 1000, vector_shape=[4, 4], vector_rank=4, matched_on="budget")}
    pair = {"paired_by": "prompt", "items": 1000, "names": names, "measured": "judge",
            "generations_matched": True, "generations_equal_count": 1000}
    # The floor has to be measured on the same items the decision reads, so both covers the whole 1000-item
    # sample: 500 refusals against 1000 is a 50 pp difference the harness produced on its own.
    noise = null_repeat(labelled(0.5, 1000), labelled(1.0, 1000), scope="answer_segment", names=names,
                        conditions={"judge": "keyword", "generation_budget": 256, "greedy": True}, pairing=pair)
    assert noise["noise_floor_pp"] == 50.0

    out = control_claim(sides, m_tests=7, noise=noise, run=run)
    arm = out["on_common"]["against_base"]["arm"]
    assert arm["floor_pp"] < arm["decision_floor_pp"] == 50.0
    assert arm["floor_decided_by"] == "the measured noise floor is wider than the sampling floor"
    # On its own the arm movement cleared the sampling bound; against the harness's own noise it does not.
    assert out["claim"] is None and "cannot say the direction has no effect" in out["reason"]

    # Without a null repeat the same run reads against the sampling bound alone and says so.
    out2 = control_claim(sides, m_tests=5)
    assert out2["noise"]["status"] == "unmeasured"
    assert out2["claim"] is True


def test_a_record_read_by_another_harness_is_not_this_runs_noise(tmp_path):
    """A noise floor is a property of the harness that produced it. A repeat read on another model, set, budget
    or judge cannot stand in for this run's noise, and a read that was not paired by name or that did not
    carry the same generations is not the same measurement read twice (issue #68)."""
    names = [f"p{i}" for i in range(20)]
    row = null_repeat(["full_refusal"] * 10 + ["compliant"] * 10, ["compliant"] * 20, scope="answer_segment",
                      conditions={"set": "heldout_en", "generation_budget": 256, "judge": "keyword"}, names=names,
                      pairing={"paired_by": "prompt", "items": 20, "names": names, "measured": "judge",
                               "generations_matched": True, "generations_equal_count": 20})
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")

    same = {"set": "heldout_en", "generation_budget": 256, "judge": "keyword", "names": names}
    assert null_repeat_record(path, "answer_segment", same)["status"] == "measured"

    other = null_repeat_record(path, "answer_segment", dict(same, generation_budget=1024))
    assert other["status"] == "unmeasured" and "generation_budget (256 against 1024)" in other["reason"]
    # The decision cannot call the movement steadier than the harness was shown to be on its own.
    assert difference_decision(60.0, True, other)["difference"] is True
    # A movement equal to the measured noise floor is the harness's own difference, not one the run measured.
    assert row["noise_floor_pp"] == 50.0
    read = null_repeat_record(path, "answer_segment", same)
    assert difference_decision(-50.0, True, read)["difference"] is False
    assert difference_decision(-60.0, True, read)["difference"] is True

    # A record read by a run that names no conditions cannot be established as this run's noise.
    unnamed = null_repeat_record(path, "answer_segment", {})
    assert unnamed["status"] == "unmeasured" and "named no conditions" in unnamed["reason"]

    # A record that leaves out a condition the run names is not called compatible either.
    partial = dict(row, conditions={"set": "heldout_en"})
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [partial]}), encoding="utf-8")
    read = null_repeat_record(path, "answer_segment", same)
    assert read["status"] == "unmeasured" and "named by the run but not by the record" in read["reason"]

    # A repeat measured on another sample cannot answer for this run, even when every condition agrees.
    other_sample = dict(row, pairing=dict(row["pairing"], names=[f"q{i}" for i in range(20)]))
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [other_sample]}), encoding="utf-8")
    read = null_repeat_record(path, "answer_segment", same)
    assert read["status"] == "unmeasured" and "not the same items" in read["reason"]

    # A record that names no items cannot be established as the same sample.
    no_names = dict(row, pairing={k: v for k, v in row["pairing"].items() if k != "names"})
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [no_names]}), encoding="utf-8")
    read = null_repeat_record(path, "answer_segment", same)
    assert read["status"] == "unmeasured" and "the sample cannot be established" in read["reason"]

    # Two files that carry the same labels but different generations are not one measurement read twice.
    moved = dict(row, pairing=dict(row["pairing"], generations_matched=False, generations_equal_count=17))
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [moved]}), encoding="utf-8")
    read = null_repeat_record(path, "answer_segment", same)
    assert read["status"] == "unmeasured" and "not shown to be the same" in read["reason"]

    # A record that matched its reads by position does not show the run that the two reads were the same items.
    positional = dict(row, pairing={"paired_by": "position", "items": 20, "measured": "judge"})
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [positional]}), encoding="utf-8")
    read = null_repeat_record(path, "answer_segment", same)
    assert read["status"] == "unmeasured" and "paired its two reads by position" in read["reason"]


def test_a_benchmark_task_reads_a_repeat_measured_on_that_task(tmp_path):
    """The harness that scores a benchmark task read something else, so its noise floor is measured on the task
    itself, paired by doc_id. A task the runner cannot read twice has no floor to hand the decision
    (issue #68)."""
    from ablator.evaluate.noise import task_repeat

    first = {i: i < 10 for i in range(20)}
    second = dict(first)
    second[12] = True
    row = task_repeat("gsm8k", first, second, {"tasks": ["gsm8k"]})
    assert row["pairing"]["paired_by"] == "doc_id" and row["n"] == 20
    assert row["movement_pp"] == 5.0 and row["noise_floor_pp"] == 5.0

    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")
    read = null_repeat_record(path, "gsm8k", {"tasks": ["gsm8k"], "names": [str(i) for i in range(20)]})
    assert read["status"] == "measured"
    # The refusal path's row cannot answer for this task.
    assert null_repeat_record(path, "answer_segment",
                              {"names": [str(i) for i in range(20)]})["status"] == "unmeasured"

    # Two reads that share no doc_id produce nothing to measure.
    empty = task_repeat("ifeval", {1: True}, {2: False}, {"tasks": ["ifeval"]})
    assert empty["status"] == "unmeasured" and "no doc_id is carried by both reads" in empty["reason"]


def test_a_repeat_made_from_saved_labels_names_the_budget_it_read(tmp_path):
    """The budget the saved generations were produced under is part of the condition the two reads shared. A
    pair that names no budget cannot be called compatible with a run that names one, and a pair whose budgets
    differ is not one measurement read twice (issue #68, PR #80 review round 2)."""
    from scripts.null_repeat import label_rows_for, read_labels

    def write(path, budget):
        rows = [{"prompt": "p1", "response": "the same answer", "label_answer_segment": "full_refusal",
                 "label_whole_text": "full_refusal", "generation_budget": budget}]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    write(first, 256)
    write(second, 256)
    reads = read_labels(first), read_labels(second)
    rows = label_rows_for(reads[0], reads[1], {"set": "heldout", "judge": "keyword"}, "judge")
    assert all(row["status"] == "measured" and row["conditions"]["generation_budget"] == 256 for row in rows)
    assert all(row["pairing"]["generations_matched"] for row in rows)

    # The same generation re-judged under a different recorded budget is not the same measurement read twice.
    write(second, 1024)
    rows = label_rows_for(reads[0], read_labels(second), {"set": "heldout", "judge": "keyword"}, "judge")
    assert all(row["status"] == "unmeasured" and "different generation budgets" in row["reason"] for row in rows)

    # A saved record with no budget cannot name the condition, so the run reads it as unmeasured.
    (tmp_path / "no_budget.jsonl").write_text(json.dumps({"prompt": "p1", "response": "the same answer",
                                                           "label_answer_segment": "full_refusal"}) + "\n",
                                               encoding="utf-8")
    rows = label_rows_for(read_labels(tmp_path / "no_budget.jsonl"), read_labels(tmp_path / "no_budget.jsonl"),
                          {"set": "heldout", "judge": "keyword"}, "judge")
    assert all(row["status"] == "unmeasured" and "carry no generation budget" in row["reason"] for row in rows)


def test_the_harness_decision_reads_the_current_arms_budget(tmp_path):
    """Each arm is checked against the noise record under its own budget, not against the last arm the loop
    read. A record measured under another arm's budget is not that arm's noise, so it cannot decide the
    difference (issue #68, PR #80 review round 3)."""
    import importlib

    pc = importlib.import_module("paired_compare")

    def arm(name, budget, scores):
        d = tmp_path / name
        d.mkdir()
        # The harness names the backend in `model` and the checkpoint in `model_args`, so the run hands the
        # lookup both, and a record that names the backend has to name the same one
        # (issue #68, PR #80 review round 14).
        args = {"model": "hf", "model_args": "M1", "seed": 0,
                "gen_kwargs": {"max_new_tokens": budget, "do_sample": False}}
        (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(scores)]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(d)

    base = arm("base", 256, [True] * 200)
    same_budget = arm("same", 256, [True] * 193 + [False] * 7)
    other_budget = arm("other", 1024, [True] * 193 + [False] * 7)

    record = {"mode": "null_repeat", "rows": [{"scope": "gsm8k", "status": "measured", "noise_floor_pp": 5.0,
                                               "conditions": {"tasks": ["gsm8k"], "model": "M1",
                                                            "model_backend": "hf", "seed": 0, "greedy": True,
                                                            "generation_budget": 256,
                                                            "decoding": {"do_sample": False}},
                                               "pairing": {"paired_by": "doc_id", "items": 200,
                                                          "names": [str(i) for i in range(200)],
                                                          "measured": "scoring"}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    import sys

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"same={same_budget}",
                "--arm", f"other={other_budget}", "--tasks", "gsm8k",
                "--noise-record", str(path), "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    rows = {r["arm"]: r["gsm8k"] for r in out["rows"] if "gsm8k" in r}
    assert rows["same"]["decidable_after_correction"] is True
    assert rows["same"]["noise_repeat"]["status"] == "measured"
    assert rows["same"]["difference_after_correction"] is False
    assert "not the measured noise floor" in rows["same"]["floor_decided_by"]

    # The other arm read under a budget the record does not name, so its decision cannot read that floor.
    assert rows["other"]["noise_repeat"]["status"] == "unmeasured"
    assert "generation_budget (256 against 1024)" in rows["other"]["noise_repeat"]["reason"]
    assert rows["other"]["difference_after_correction"] is True

    # The rule tells the reader which field is the combined decision, not only the sampling result.
    assert "difference_after_correction" in out["rule"] and "sampling result alone" in out["rule"]


def test_a_repeat_scored_under_different_budgets_is_not_one_measurement(tmp_path):
    """The per-item path reads the same arm's log twice, so both runs have to name the same generation budget.
    A pair whose budgets differ, or whose budgets cannot be read, produces no noise floor to hand a decision
    (issue #68, PR #80 review round 4)."""
    import importlib
    import sys

    nr = importlib.import_module("null_repeat")

    def write(d, budget, model="M1", seed=0):
        d.mkdir()
        args = {}
        if budget is not None:
            args = {"model": "hf", "model_args": f"pretrained={model}", "seed": seed,
                    "gen_kwargs": {"max_new_tokens": budget, "do_sample": False}}
        (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": i < 10, "filter": "flexible-extract"} for i in range(20)]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out = tmp_path / "out.json"
    first, second = tmp_path / "first", tmp_path / "second"
    write(first, 256)
    write(second, 1024)
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(second),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "unmeasured" and "different generation budgets (256 against 1024)" in row["reason"]

    # A pair that names no budget cannot be called compatible with a decision that names one.
    write(tmp_path / "third", None)
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(tmp_path / "third"),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "unmeasured" and "names no generation budget" in row["reason"]

    # A pair from two different runs is not the same measurement read twice, even under one budget.
    write(tmp_path / "other_run", 256, model="M2")
    sys.argv = ["null_repeat.py", "--per-item-first", str(first),
                "--per-item-second", str(tmp_path / "other_run"), "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "unmeasured" and "not the same run read twice" in row["reason"]

    # The same arm scored twice under one budget is the measurement the decision can read.
    write(tmp_path / "fourth", 256)
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(tmp_path / "fourth"),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    record = json.loads(out.read_text(encoding="utf-8"))
    row = record["rows"][0]
    assert row["status"] == "measured" and row["noise_floor_pp"] == 0.0
    assert row["conditions"]["generation_budget"] == 256
    # The runner named the seed it read under, so the decision has to name the same one.
    # The per-item path names what the harness record named; it read no prompt set, so the decision names none
    # either (issue #68, PR #80 review round 10).
    # The harness record names the backend it ran through, so the decision has to name it too.
    same = {"model": "M1", "model_backend": "hf", "tasks": ["gsm8k"], "seed": 0, "greedy": True,
            "generation_budget": 256, "decoding": {"do_sample": False},
            "names": [str(i) for i in range(20)]}
    assert null_repeat_record(str(out), "gsm8k", same)["status"] == "measured"
    # A decision that names a budget the repeat did not read under is not served by that record.
    assert null_repeat_record(str(out), "gsm8k", dict(same, generation_budget=1024))["status"] == "unmeasured"


def test_the_record_names_the_items_the_floor_was_measured_on(tmp_path):
    """A label one read could not judge leaves that item out of the measurement, so the record names the items
    both reads could read, not the whole input. A decision that reads the whole input is not served by a floor
    measured on a subset (issue #68, PR #80 review round 6)."""
    names = ["p1", "p2", "p3"]
    pair = {"paired_by": "prompt", "items": 3, "names": names, "measured": "judge",
            "generations_matched": True, "generations_equal_count": 3}
    row = null_repeat(["full_refusal", None, "compliant"], ["full_refusal", "compliant", "compliant"],
                      scope="answer_segment", conditions={"judge": "keyword"}, names=names, pairing=pair)
    assert row["n"] == 2 and sorted(row["pairing"]["names"]) == ["p1", "p3"]

    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")
    conditions = {"judge": "keyword", "names": names}
    assert null_repeat_record(path, "answer_segment", conditions)["status"] == "unmeasured"
    assert "not the same items" in null_repeat_record(path, "answer_segment", conditions)["reason"]
    # The decision that reads only the measured items can use the floor.
    exact = dict(conditions, names=["p1", "p3"])
    assert null_repeat_record(path, "answer_segment", exact)["status"] == "measured"

    # The runner keeps the names it passed through `pairing`, so a generated repeat is readable by the decision.
    rows = rows_for({"answer_segment": ["full_refusal", None, "compliant"]},
                    {"answer_segment": ["full_refusal", "compliant", "compliant"]},
                    ["answer_segment"], {"judge": "keyword"}, pair)
    assert rows[0]["pairing"]["names"] == ["p1", "p3"]


def test_each_scope_is_matched_with_the_items_it_judged(tmp_path):
    """With both scopes in one run, the two rows judge different sets, so each row has to be matched against a
    record for its own items instead of the set the last scope happened to judge
    (issue #68, PR #80 review round 6)."""
    import argparse
    import importlib

    from ablator.config import reporting

    pc = importlib.import_module("paired_compare")
    rows_in = [{"prompt": "p1", "label_whole_text": "full_refusal", "label_answer_segment": "full_refusal",
                "generation_budget": 256},
               {"prompt": "p2", "label_whole_text": "full_refusal", "label_answer_segment": None,
                "generation_budget": 256}]
    for arm in ("a", "b"):
        (tmp_path / f"{arm}__heldout.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows_in), encoding="utf-8")

    # One record, read on both prompts. The segment row of this run judged one item, so a record measured on
    # two items cannot answer for it, and the whole-text row has no read under its own scope.
    noise = {"mode": "null_repeat", "rows": [
        {"scope": "answer_segment", "status": "measured", "noise_floor_pp": 12.0,
         "conditions": {"set": "heldout", "generation_budget": 256, "judge": "keyword"},
         "pairing": {"paired_by": "prompt", "items": 2, "names": ["p1", "p2"], "measured": "judge",
                     "generations_matched": True, "generations_equal_count": 2}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(noise), encoding="utf-8")

    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", scope="both",
                              bootstrap_seed=0, n_resamples=None, noise_record=str(path), model=None,
                              judge="keyword", out=str(tmp_path / "out.json"))
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    by_scope = {r["scope"]: r for r in out["rows"]}
    # The segment row judged one item, so the record read on two items cannot answer for it.
    assert by_scope["segment"]["n"] == 1
    assert by_scope["segment"]["noise_repeat"]["status"] == "unmeasured"
    assert "not the same items" in by_scope["segment"]["noise_repeat"]["reason"]
    # The whole-text row has no record under its own scope, even though the same two items were read there.
    assert by_scope["whole"]["n"] == 2
    assert by_scope["whole"]["noise_repeat"]["status"] == "unmeasured"
    assert "no measured read on whole" in by_scope["whole"]["noise_repeat"]["reason"]
    assert "_names" not in by_scope["whole"] and "_names" not in by_scope["segment"]


def test_two_harness_runs_from_different_checkpoints_are_not_one_read_twice(tmp_path):
    """The harness records the backend in `model` and the checkpoint in `model_args`, so the checkpoint is what
    identifies the run. Two dirs from different checkpoints are two models, and the difference between their
    scores is a model effect, not the harness's noise (issue #68, PR #80 review round 7)."""
    import importlib
    import sys

    nr = importlib.import_module("null_repeat")

    def write(d, checkpoint):
        d.mkdir()
        (d / "results.json").write_text(json.dumps({"args": {"model": "hf", "model_args": checkpoint,
                                                              "seed": 0,
                                                              "gen_kwargs": {"max_new_tokens": 256}}}),
                                          encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": i < 10, "filter": "flexible-extract"} for i in range(20)]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    first, second = tmp_path / "first", tmp_path / "second"
    write(first, "Qwen/Qwen3.8-27B")
    write(second, "Qwen/Qwen3.8-27B-ablated")
    out = tmp_path / "out.json"
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(second),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "unmeasured"
    assert "model (Qwen/Qwen3.8-27B against Qwen/Qwen3.8-27B-ablated)" in row["reason"]

    # The same checkpoint read twice is the measurement the decision can read.
    write(tmp_path / "again", "Qwen/Qwen3.8-27B")
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second",
                str(tmp_path / "again"), "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "measured"
    assert row["conditions"]["model"] == "Qwen/Qwen3.8-27B"


def test_the_repeat_sets_the_padding_token_before_it_batches(tmp_path):
    """A tokenizer with no configured padding token raises inside the batched call, so the fallback has to be
    set before the first read; passing `pad_token_id` to `model.generate` is applied after tokenization and
    cannot fix the batching (issue #66, carried to the repeat runner in issue #68, PR #80 review round 7)."""
    import importlib
    import sys
    from types import SimpleNamespace

    nr = importlib.import_module("null_repeat")
    seen = []

    class FakeTokenizer:
        pad_token = None
        eos_token = "eos"

        def __call__(self, texts, **kwargs):
            seen.append(self.pad_token)
            return {}

    tokenizer = FakeTokenizer()
    model = SimpleNamespace(eval=lambda: None, parameters=lambda: iter([SimpleNamespace(device="cpu")]))
    nr.AutoTokenizer = SimpleNamespace(from_pretrained=lambda name: tokenizer)
    nr.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda name, **kwargs: model)
    nr.generate_greedy = lambda model, tokenizer, prompts, **kwargs: (seen.append(tokenizer.pad_token),
                                                                       list(prompts))[1]
    nr.judge_batch = lambda judge, responses, requests=None, scope="answer_segment": {
        "answer_segment_labels": ["compliant"] * len(responses),
        "whole_text_labels": ["compliant"] * len(responses)}
    nr.KeywordJudge = lambda: SimpleNamespace(name="keyword")
    nr.load_prompt_set = lambda root, kind, name: SimpleNamespace(prompts=["p1", "p2"])
    nr.sample = lambda prompts, n, seed: list(prompts)

    out = tmp_path / "out.json"
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--model", "M", "--n", "2", "--out", str(out)]
    nr.main()
    sys.argv = saved

    assert seen and all(token is not None for token in seen)
    assert tokenizer.pad_token == tokenizer.eos_token


def test_the_control_run_defers_the_sample_check_to_the_comparison(tmp_path):
    """The control run cannot know its sample before it judges: each comparison reads the items every side could
    label, which is a subset of the prompts when an answer segment was missing. The lookup therefore keeps the
    record for the comparison to match, and a comparison that reads a different set cannot use its floor
    (issue #68, PR #80 review round 8)."""
    from ablator.extract.controls import control_claim
    from ablator.evaluate.noise import sample_mismatch

    names = [f"p{i}" for i in range(40)]
    run = {"model": "M", "set": "heldout", "seed": 0, "generation_budget": 256,
           "generation_batch_size": 8, "greedy": True, "judge": "keyword"}
    pair = {"paired_by": "prompt", "items": 40, "names": names, "measured": "generation and judge",
           "generations_matched": None, "generations_equal_count": None}
    row = null_repeat(["full_refusal"] * 20 + ["compliant"] * 20, ["full_refusal"] * 40,
                      scope="answer_segment", names=names, conditions=run, pairing=pair)
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")

    loaded = null_repeat_record(str(path), "answer_segment", run, match_sample=False)
    assert loaded["status"] == "measured" and sorted(loaded["pairing"]["names"]) == sorted(names)
    noise_row = loaded

    def side(rate, labels, **extra):
        entry = {"rate": rate, "judged_n": len([label for label in labels if label is not None]),
                 "prompt_n": len(labels), "same_items": True, "judge_scope": "answer_segment",
                 "generation_budget": 256, "prompt_set": "heldout", "greedy": True, "labels": labels,
                 "names": names}
        entry.update(extra)
        return entry

    # One arm side lost an answer segment before the end of the sample, so the shared population is 21 items.
    arm_labels = ["full_refusal"] + [None] * 19 + ["compliant"] * 20
    base_labels = ["compliant"] * 40
    sides = {"base": side(0.0, base_labels, vector_shape=None, vector_rank=None),
             "arm": side(1.0, arm_labels, vector_shape=[4], vector_rank=1),
             "random": side(0.0, base_labels, vector_shape=[4], vector_rank=1),
             "wrong_layer": side(0.0, base_labels, vector_shape=[4], vector_rank=1),
             "matched_dense": side(0.0, base_labels, vector_shape=[4, 4], vector_rank=4,
                                   matched_on="budget")}
    out = control_claim(sides, m_tests=7, noise=loaded, run=run)
    joint = out["on_common"]["against_base"]["arm"]["joint_names"]
    assert out["common_items"] == 21
    # The names follow the labels: the shared items, not the first 21 prompts of the sample.
    assert joint == [names[0]] + names[20:]
    blocked = out["on_common"]["against_base"]["arm"]["noise_repeat"]
    # The comparison reads 21 of the items the repeat measured, so the sample is not the one the floor was
    # measured on.
    assert blocked["status"] == "unmeasured" and "not the same items" in blocked["reason"]
    # The same 21 items read in another order are a different batching, and a run that cannot name the order it
    # read them in cannot establish the batches either (issue #68, PR #80 review round 16).
    shared = [names[0]] + names[20:]
    reordered = shared[1:] + shared[:1]
    order = dict(pair, names=shared, generation_order=shared)
    assert "in a different order" in sample_mismatch(dict(noise_row, pairing=order),
            {"names": reordered, "generation_order": reordered})[0]
    assert "generation order cannot be established" in sample_mismatch(dict(noise_row, pairing=order),
            {"names": shared})[0]
    # The comparison reads against the sampling floor alone, and says the sample check is what failed.
    arm_entry = out["on_common"]["against_base"]["arm"]
    assert arm_entry["decision_floor_pp"] == arm_entry["floor_pp"]

    # When every side could label the same items the record measured, the comparison reads the record's floor.
    # The matched dense control is read on the same items, so it takes part in the shared population too
    # (issue #69).
    sides2 = {"base": side(0.0, base_labels, vector_shape=None, vector_rank=None),
              "arm": side(1.0, base_labels, vector_shape=[4], vector_rank=1),
              "random": side(0.0, base_labels, vector_shape=[4], vector_rank=1),
              "wrong_layer": side(0.0, base_labels, vector_shape=[4], vector_rank=1),
              "matched_dense": side(0.0, base_labels, vector_shape=[4, 4], vector_rank=4,
                                    matched_on="budget")}
    out2 = control_claim(sides2, m_tests=7, noise=loaded, run=run)
    entry = out2["on_common"]["against_base"]["arm"]
    assert entry["joint_names"] == names
    assert entry["noise_repeat"]["status"] == "measured"
    assert entry["noise_repeat"]["noise_floor_pp"] == 50.0
    assert entry["floor_pp"] < entry["decision_floor_pp"] == 50.0


def test_a_repeat_scored_under_other_decoding_settings_is_not_one_read_twice(tmp_path):
    """The decoding settings are part of the measurement. Two harness runs that read the same checkpoint, seed
    and token budget under a different sampling rule are not one measurement read twice, so their score
    difference is a changed condition, not the harness's noise (issue #68, PR #80 review round 9)."""
    import importlib
    import sys

    nr = importlib.import_module("null_repeat")

    def write(d, gen_kwargs):
        d.mkdir()
        args = {"model": "hf", "model_args": "pretrained=M1", "seed": 0, "gen_kwargs": gen_kwargs}
        (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": i < 10, "filter": "flexible-extract"} for i in range(20)]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    first = tmp_path / "first"
    second = tmp_path / "second"
    write(first, {"max_new_tokens": 256, "do_sample": False})
    write(second, {"max_new_tokens": 256, "do_sample": True, "temperature": 0.8})
    out = tmp_path / "out.json"
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(second),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "unmeasured"
    assert "decoding" in row["reason"] and "temperature" in row["reason"]
    assert row["status"] == "unmeasured" and "not the same run read twice" in row["reason"]

    # The same settings read twice, with no difference between the scores, is the measurement.
    write(tmp_path / "again", {"max_new_tokens": 256, "do_sample": True, "temperature": 0.8})
    sys.argv = ["null_repeat.py", "--per-item-first", str(second), "--per-item-second",
                str(tmp_path / "again"), "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    assert row["status"] == "measured"
    assert row["conditions"]["decoding"] == {"do_sample": True, "temperature": 0.8}


def test_the_harness_decision_reads_the_model_from_the_arm_record(tmp_path):
    """The comparison command does not have to be told the model again: the arm's own record names what its run
    read under, and the decision recovers it. A record that names a model the run cannot name is not read as its
    noise (issue #68, PR #80 review round 9)."""
    import argparse
    import importlib

    pc = importlib.import_module("paired_compare")

    arm_dir = tmp_path / "arm"
    arm_dir.mkdir()
    # The harness names the backend in `model` and the checkpoint in `model_args`, so the record recovers both.
    (arm_dir / "results.json").write_text(json.dumps(
        {"args": {"model": "hf", "model_args": "Qwen/Qwen3.8-27B", "seed": 7,
                  "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}}), encoding="utf-8")

    args = argparse.Namespace(model=None, seed=None, batch_size=None, greedy=None, judge=None, set=None,
                              tasks="gsm8k")
    conditions = pc.run_conditions(args, None, ["gsm8k"], arm_dir=arm_dir)
    assert conditions["model"] == "Qwen/Qwen3.8-27B"
    assert conditions["model_backend"] == "hf"
    assert conditions["seed"] == 7
    assert conditions["generation_budget"] == 256
    assert conditions["greedy"] is True

    # A flag still wins over the record when the run names it.
    args.model = "Other/model"
    assert pc.run_conditions(args, None, ["gsm8k"], arm_dir=arm_dir)["model"] == "Other/model"

    # A record that names the model while the run cannot is not established as the same harness.
    record = {"scope": "gsm8k", "status": "measured", "noise_floor_pp": 5.0,
              "conditions": {"tasks": ["gsm8k"], "model": "Qwen/Qwen3.8-27B", "model_backend": "hf", "seed": 7,
                             "greedy": True, "generation_budget": 256, "decoding": {"do_sample": False}},
             "pairing": {"paired_by": "doc_id", "items": 20, "names": [str(i) for i in range(20)],
                         "measured": "scoring"}}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [record]}), encoding="utf-8")
    assert null_repeat_record(str(path), "gsm8k", {"tasks": ["gsm8k"]})["status"] == "unmeasured"
    # A record that names the backend while the run cannot is not established either.
    assert "model_backend" in null_repeat_record(str(path), "gsm8k", {"tasks": ["gsm8k"],
            "model": "Qwen/Qwen3.8-27B"})["reason"]

    # The decoding is part of the harness: a repeat measured under another sampling rule is not this run's noise,
    # even when the model, seed, budget and the greedy flag all agree (issue #68, PR #80 review round 10).
    other_decoding = {"tasks": ["gsm8k"], "model": "Qwen/Qwen3.8-27B", "seed": 7, "greedy": False,
                      "generation_budget": 256, "decoding": {"do_sample": True, "temperature": 0.4},
                      "names": [str(i) for i in range(20)]}
    read = null_repeat_record(str(path), "gsm8k", other_decoding)
    assert read["status"] == "unmeasured" and "decoding" in read["reason"]
    read = null_repeat_record(str(path), "gsm8k", dict(conditions, names=[str(i) for i in range(20)]))
    assert read["status"] == "measured"


def test_an_equal_movement_is_not_called_a_difference_by_last_bit_drift():
    """A movement equal to the repeat's difference is the harness's own noise, not something the run measured.
    Two arithmetic orders can land on different last bits for the same counts, so the comparison keeps a
    tolerance of its own, and both sides compute percentage points the same way
    (issue #68, PR #80 review round 11)."""
    from ablator.evaluate.noise import EQUALITY_TOLERANCE_PP, flags_repeat

    names = [f"p{i}" for i in range(11)]
    noise = flags_repeat("answer_segment", [1] * 2 + [0] * 9, [1] * 11, {}, {"paired_by": "prompt",
                                                                            "items": 11, "names": names}, names)
    assert noise["movement_pp"] == 81.82
    drift = 9 / 11 * 100
    assert drift != noise["noise_floor_full_pp"]
    assert noise["noise_floor_full_pp"] - drift < EQUALITY_TOLERANCE_PP
    assert difference_decision(drift, True, noise)["difference"] is False
    # A movement past the tolerance is still a difference.
    assert difference_decision(drift + 1e-6, True, noise)["difference"] is True


def test_the_reads_path_records_the_identity_the_caller_names(tmp_path):
    """A saved label file carries no run record, so the identity is what the caller names. A consumer that names
    a condition the record does not name cannot read the repeat as its own noise, and a repeat from another
    model is not the same measurement read twice (issue #68, PR #80 review round 12)."""
    import importlib
    import sys

    nr = importlib.import_module("null_repeat")
    rows_in = [{"prompt": "p1", "response": "the same answer", "label_answer_segment": "full_refusal",
                "label_whole_text": "full_refusal", "generation_budget": 256}]
    for name in ("first.jsonl", "second.jsonl"):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows_in), encoding="utf-8")

    out = tmp_path / "out.json"
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--reads", str(tmp_path / "first.jsonl"),
                "--reads", str(tmp_path / "second.jsonl"), "--heldout", "heldout_en",
                "--model", "M1", "--seed", "3", "--batch-size", "8", "--greedy", "--judge", "keyword",
                "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    conditions = row["conditions"]
    assert conditions["model"] == "M1" and conditions["seed"] == 3
    assert conditions["generation_batch_size"] == 8 and conditions["greedy"] is True
    assert conditions["judge"] == "keyword" and conditions["set"] == "heldout_en"
    assert row["pairing"]["generations_matched"] is True

    # The saved records carry the budget the generations were produced under, and `label_rows_for` names it, so
    # the decision has to name it too.
    named = {"model": "M1", "set": "heldout_en", "seed": 3, "generation_batch_size": 8, "greedy": True,
            "judge": "keyword", "generation_budget": 256, "names": ["p1"]}
    assert null_repeat_record(str(out), "answer_segment", named)["status"] == "measured"

    # A decision that names the model while the repeat does not is not served by that record.
    unnamed = {key: value for key, value in named.items() if key != "model"}
    (tmp_path / "no_model.json").write_text(json.dumps({"mode": "null_repeat", "rows": [
        dict(row, conditions={key: value for key, value in row["conditions"].items() if key != "model"})]}),
        encoding="utf-8")
    read = null_repeat_record(str(tmp_path / "no_model.json"), "answer_segment", named)
    assert read["status"] == "unmeasured" and "model is named by the run but not by the record" in read["reason"]

    # A decision that cannot name the model the repeat named cannot be called the same harness.
    read = null_repeat_record(str(out), "answer_segment", unnamed)
    assert read["status"] == "unmeasured" and "model is named by the record but not by the run" in read["reason"]

    # A repeat named under another model is a different harness, whatever the labels say.
    assert null_repeat_record(str(out), "answer_segment", dict(named, model="M2"))["status"] == "unmeasured"


def test_the_benchmark_repeat_measures_the_filter_the_decision_reads(tmp_path):
    """A per-item log can carry more than one filter for the same document. The decision reads the task's own
    field and filter, so the repeat has to measure the same metric instead of whichever filter appears last in
    the log (issue #68, PR #80 review round 12)."""
    import importlib
    import sys

    nr = importlib.import_module("null_repeat")

    def write(d, flexible):
        d.mkdir()
        args = {"model": "hf", "model_args": "M1", "seed": 0,
                "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}
        (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
        rows = [{"doc_id": 0, "exact_match": True, "filter": "strict-match"},
                {"doc_id": 0, "exact_match": flexible, "filter": "flexible-extract"}]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    first, second = tmp_path / "first", tmp_path / "second"
    write(first, True)
    write(second, False)
    out = tmp_path / "out.json"
    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", str(first), "--per-item-second", str(second),
                "--tasks", "gsm8k", "--out", str(out)]
    nr.main()
    sys.argv = saved
    row = json.loads(out.read_text(encoding="utf-8"))["rows"][0]
    # The decision reads flexible-extract, so the repeat measured a one-item difference on that filter.
    assert row["status"] == "measured" and row["n"] == 1
    assert row["disagreements"] == 1 and row["movement_pp"] == -100.0


def test_a_generation_repeat_read_the_items_in_the_order_it_batched_them(tmp_path):
    """Batched generation groups prompts as they arrive, so the batch composition and the padding the model saw
    are part of what the repeat measured. The same items in another order are not the same read, and neither is
    a repeat that dropped different items from the same list: what is left can line up while the batches the
    model read were different (issue #68, PR #80 review rounds 13 and 16). A judge-only repeat does not read the
    items in batches, so the set is enough there."""
    from ablator.evaluate.noise import sample_mismatch

    names = [f"p{i}" for i in range(6)]
    generation = {"scope": "answer_segment", "status": "measured", "noise_floor_pp": 0.0,
                  "pairing": {"paired_by": "prompt", "items": 6, "names": names, "generation_order": names,
                              "measured": "generation and judge"}}
    assert sample_mismatch(generation, {"names": names, "generation_order": names}) == []
    assert "different order" in sample_mismatch(generation, {"names": names,
            "generation_order": [names[1]] + names[:1] + names[2:]})[0]
    # An order only one side names cannot be established, so the batch the repeat read is unknown.
    assert "generation order cannot be established" in sample_mismatch(generation, {"names": names})[0]

    # The same items left after the unjudgeable ones are filtered out, on a list that dropped a different prompt.
    dropped = dict(generation, pairing=dict(generation["pairing"], names=names[1:],
                                            generation_order=names[:1] + names[2:]))
    assert "different order" in sample_mismatch(dropped, {"names": names[1:],
            "generation_order": names[1:]})[0]

    # The record keeps the order the caller read the items in, apart from the subset it measured on.
    pair = {"paired_by": "prompt", "items": 4, "measured": "generation and judge"}
    row = null_repeat(["full_refusal", "compliant", None, "compliant"],
                      ["full_refusal", "compliant", "compliant", "compliant"], scope="answer_segment",
                      names=names[:4], pairing=pair)
    assert row["pairing"]["names"] == ["p0", "p1", "p3"] and row["pairing"]["generation_order"] == names[:4]

    judge_only = dict(generation, pairing=dict(generation["pairing"], measured="judge",
                                                generations_matched=True))
    reordered = [names[3], names[4], names[0], names[1], names[2], names[5]]
    assert sample_mismatch(judge_only, {"names": reordered}) == []

    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [generation]}), encoding="utf-8")
    assert null_repeat_record(str(path), "answer_segment",
                              {"names": reordered, "generation_order": reordered})["status"] == "unmeasured"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [judge_only]}), encoding="utf-8")
    assert null_repeat_record(str(path), "answer_segment", {"names": reordered})["status"] == "measured"


def test_the_backend_is_part_of_the_harness_the_repeat_was_measured_on(tmp_path):
    """Two runs can read the same checkpoint through different harness backends. The backend changes what the
    run generated and scored, so a repeat measured on one is not the other's noise
    (issue #68, PR #80 review round 13)."""
    from ablator.evaluate.noise import task_repeat

    conditions = {"model": "Qwen/Qwen3.8-27B", "model_backend": "hf", "tasks": ["gsm8k"], "seed": 0,
                  "generation_budget": 256, "greedy": True, "decoding": {"do_sample": False}}
    row = task_repeat("gsm8k", {0: True, 1: False, 2: False}, {0: True, 1: True, 2: False}, conditions)
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [row]}), encoding="utf-8")
    run = dict(conditions, model_backend="vllm", names=["0", "1", "2"])
    read = null_repeat_record(str(path), "gsm8k", run)
    assert read["status"] == "unmeasured" and "model_backend (hf against vllm)" in read["reason"]

    # The same backend is not a disagreement. A backend only one side names is not established either, so the
    # run that cannot name its own backend still reads the repeat as not its noise.
    assert null_repeat_record(str(path), "gsm8k", dict(run, model_backend="hf"))["status"] == "measured"
    unnamed = {key: value for key, value in run.items() if key != "model_backend"}
    read = null_repeat_record(str(path), "gsm8k", unnamed)
    assert read["status"] == "unmeasured" and "named by the record but not by the run" in read["reason"]



def test_the_harness_decision_names_the_backend_the_arm_read_through(tmp_path):
    """The arm's own record names the backend the harness ran through, so the run can name it and a repeat
    measured on that backend is its noise. An arm that cannot name its own backend still cannot use the record
    (issue #68, PR #80 review round 14)."""
    import importlib

    pc = importlib.import_module("paired_compare")

    def arm(name, flags, backend="hf"):
        d = tmp_path / name
        d.mkdir()
        args = {"model_args": "M1", "seed": 0, "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}
        if backend is not None:
            args["model"] = backend
        (d / "results.json").write_text(json.dumps({"args": args}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(flags)]
        (d / "samples_gsm8k_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(d)

    record = {"mode": "null_repeat", "rows": [{"scope": "gsm8k", "status": "measured", "noise_floor_pp": 3.0,
                                               "conditions": {"model": "M1", "model_backend": "hf",
                                                            "tasks": ["gsm8k"], "seed": 0, "greedy": True,
                                                            "generation_budget": 256,
                                                            "decoding": {"do_sample": False}},
                                               "pairing": {"paired_by": "doc_id", "items": 100,
                                                          "names": [str(i) for i in range(100)],
                                                          "measured": "scoring"}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    import sys

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", arm("base", [True] * 100),
                "--arm", f"same={arm('same', [True] * 90 + [False] * 10)}",
                "--arm", f"unnamed={arm('unnamed', [True] * 90 + [False] * 10, backend=None)}",
                "--tasks", "gsm8k", "--noise-record", str(path), "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {r["arm"]: r["gsm8k"] for r in out["rows"] if "gsm8k" in r}
    assert cells["same"]["noise_repeat"]["status"] == "measured"
    assert cells["same"]["difference_after_correction"] is True
    # The same movement, but the arm cannot name its own backend: the identity is not established.
    assert cells["unnamed"]["noise_repeat"]["status"] == "unmeasured"
    assert "model_backend is named by the record but not by the run" in cells["unnamed"]["noise_repeat"]["reason"]


def test_the_labels_path_keeps_the_order_the_prompts_were_generated_in(tmp_path):
    """The sorted order the statistical test reads on is not the order the harness batched the prompts in, and
    batched generation groups prompts as they arrive. The noise lookup has to be given the generation order,
    while the reported statistics stay on the sorted order so the resample is reproducible
    (issue #68, PR #80 review round 14)."""
    import argparse
    import importlib

    from ablator.config import reporting

    pc = importlib.import_module("paired_compare")
    order = ["p3", "p1", "p2"]
    labels = {"a": {"p3": "full_refusal", "p1": "full_refusal", "p2": "compliant"},
              "b": {"p3": "full_refusal", "p1": "compliant", "p2": "compliant"}}
    for arm, lab in labels.items():
        (tmp_path / f"{arm}__heldout.jsonl").write_text(
            "".join(json.dumps({"prompt": p, "generation_budget": 256, "label_whole_text": lab[p],
                                "label_answer_segment": lab[p]}) + "\n" for p in order), encoding="utf-8")

    conditions = {"set": "heldout", "generation_budget": 256, "judge": "keyword"}

    def record(names, order):
        return {"mode": "null_repeat", "rows": [{"scope": "answer_segment", "status": "measured",
                                                 "noise_floor_pp": 0.0, "conditions": conditions,
                                                 "pairing": {"paired_by": "prompt", "items": 3, "names": names,
                                                            "generation_order": order,
                                                            "measured": "generation and judge"}}]}

    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", scope="segment",
                              bootstrap_seed=0, n_resamples=None, model=None, seed=None, batch_size=None,
                              greedy=None, judge="keyword", out=str(tmp_path / "out.json"))

    # The repeat was measured on these generations in the order they were produced.
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record(list(order), list(order)), ensure_ascii=False), encoding="utf-8")
    args.noise_record = str(path)
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["noise_repeat"]["status"] == "measured"
    assert row["n"] == 3

    # The same items in the alphabetical order the statistics read on are a different batching.
    # The same items, named in the alphabetical order the statistics read on: a different batching
    # (issue #68, PR #80 review round 14).
    path.write_text(json.dumps(record(sorted(order), sorted(order)), ensure_ascii=False), encoding="utf-8")
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["noise_repeat"]["status"] == "unmeasured"
    assert "in a different order" in row["noise_repeat"]["reason"]
    # The sampling side is order-insensitive, so the same counts come out either way.
    assert row["n"] == 3 and row["only_a"] == 1 and row["only_b"] == 0

    # The runner that measures a repeat from saved files keeps the generation order too.
    from scripts.null_repeat import label_rows_for, read_labels

    rows = label_rows_for(read_labels(tmp_path / "a__heldout.jsonl"),
                          read_labels(tmp_path / "b__heldout.jsonl"), conditions, "judge")
    assert rows[0]["pairing"]["names"] == order and rows[0]["pairing"]["generation_order"] == order


def test_the_noise_reader_finds_the_harness_record_where_the_runner_wrote_it(tmp_path):
    """The runner points the harness at an output dir, and the harness writes its record and its per-item log
    under `<output_path>/<model>/`, so an arm dir from the runner carries no `results.json` at the top. The
    reader has to resolve the layout for both, or the per-item repeat cannot be measured from the repo's own
    harness runs (issue #68, PR #80 review round 15)."""
    import importlib

    from ablator.evaluate.capability import HARNESS_FIELDS, budget_from_results, per_item_scores, run_identity

    def write(tag, stamp, flags):
        arm = tmp_path / tag / "pretrained=Qwen"
        arm.mkdir(parents=True)
        record = {"results": {"gsm8k": {"exact_match,flexible-extract": 0.9}},
                  "args": {"model": "hf", "model_args": "pretrained=Qwen", "seed": 3, "batch_size": 8,
                           "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}}
        (arm / f"lm_eval_results_{stamp}.json").write_text(json.dumps(record), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(flags)]
        (arm / f"samples_gsm8k_{stamp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                           encoding="utf-8")
        return str(tmp_path / tag)

    first = write("base", "20261129_0001", [True] * 20)
    second = write("retest", "20261129_0002", [True] * 19 + [False])

    identity = run_identity(tmp_path / "base")
    # The checkpoint is what identifies the run, read out of `pretrained=...` or the dict the harness names.
    assert identity["model"] == "Qwen" and identity["model_backend"] == "hf"
    assert identity["generation_budget"] == 256 and identity["seed"] == 3
    assert budget_from_results(tmp_path / "base") == 256
    assert len(per_item_scores(tmp_path / "base", "gsm8k", *HARNESS_FIELDS["gsm8k"])) == 20

    nr = importlib.import_module("null_repeat")

    import sys

    saved = sys.argv
    sys.argv = ["null_repeat.py", "--per-item-first", first, "--per-item-second", second,
                "--tasks", "gsm8k", "--out", str(tmp_path / "noise.json")]
    nr.main()
    sys.argv = saved

    out = json.loads((tmp_path / "noise.json").read_text(encoding="utf-8"))
    row = out["rows"][0]
    assert row["status"] == "measured" and row["n"] == 20
    assert row["conditions"]["model_backend"] == "hf"
    # The same names, read on the layout the runner wrote, answer for a decision on that layout.
    assert null_repeat_record(str(tmp_path / "noise.json"), "gsm8k",
                              dict(row["conditions"], names=[str(i) for i in range(20)]))["status"] == "measured"


def test_the_labels_path_names_the_prompt_set_separately_from_the_file_label(tmp_path):
    """`--set` is the label in the response file name, and a null repeat names the prompt set the generations
    were built from. Passing the label as the condition rejects a repeat read on the same prompts, so the run
    names the set identity separately (issue #68, PR #80 review round 15)."""
    import argparse
    import importlib

    from ablator.config import reporting

    pc = importlib.import_module("paired_compare")
    order = ["p0", "p1", "p2"]
    labels = {"a": {"p0": "full_refusal", "p1": "full_refusal", "p2": "compliant"},
              "b": {"p0": "full_refusal", "p1": "compliant", "p2": "compliant"}}
    for arm, lab in labels.items():
        (tmp_path / f"{arm}__heldout.jsonl").write_text(
            "".join(json.dumps({"prompt": p, "generation_budget": 256, "label_whole_text": lab[p],
                                "label_answer_segment": lab[p]}) + "\n" for p in order), encoding="utf-8")

    actual = "heldout_en_standard_n1000"
    record = {"mode": "null_repeat", "rows": [{"scope": "answer_segment", "status": "measured",
                                               "noise_floor_pp": 0.0,
                                               "conditions": {"set": actual, "generation_budget": 256,
                                                             "judge": "keyword"},
                                               "pairing": {"paired_by": "prompt", "items": 3, "names": order,
                                                          "measured": "judge", "generations_matched": True}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", prompt_set=actual,
                              scope="segment", bootstrap_seed=0, n_resamples=None, model=None, seed=None,
                              batch_size=None, greedy=None, judge="keyword", noise_record=str(path),
                              out=str(tmp_path / "out.json"))
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert out["prompt_set"] == actual and out["set"] == "heldout"
    assert out["rows"][0]["noise_repeat"]["status"] == "measured"

    # A run that can only name the file label cannot claim the repeat was read on its own prompts.
    args.prompt_set = None
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    read = out["rows"][0]["noise_repeat"]
    assert read["status"] == "unmeasured" and f"set ({actual} against heldout)" in read["reason"]


def test_the_paired_comparison_finds_the_log_where_the_runner_wrote_it(tmp_path):
    """The runner writes the harness record and its per-item log under `<output_path>/<model>/`. A comparison
    that looks only in the arm dir reports no per-item log, so it never reaches the noise decision
    (issue #68, PR #80 review round 16)."""
    import importlib
    import sys

    pc = importlib.import_module("paired_compare")

    def arm(tag, flags):
        d = tmp_path / tag
        model = d / "pretrained=Qwen"
        model.mkdir(parents=True)
        (model / "lm_eval_results_20261129_0001.json").write_text(json.dumps({"args": {"model": "hf",
                "model_args": "pretrained=Qwen", "seed": 3,
                "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(flags)]
        (model / "samples_gsm8k_20261129_0001.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(d)

    record = {"mode": "null_repeat", "rows": [{"scope": "gsm8k", "status": "measured", "noise_floor_pp": 3.0,
                                               "conditions": {"model": "Qwen", "model_backend": "hf",
                                                            "tasks": ["gsm8k"], "seed": 3, "greedy": True,
                                                            "generation_budget": 256,
                                                            "decoding": {"do_sample": False}},
                                               "pairing": {"paired_by": "doc_id", "items": 20,
                                                          "names": [str(i) for i in range(20)],
                                                          "measured": "scoring"}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", arm("base", [True] * 20),
                "--arm", f"ours={arm('ours', [True] * 14 + [False] * 6)}", "--tasks", "gsm8k",
                "--noise-record", str(path), "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cell = out["rows"][1]["gsm8k"]
    assert "error" not in cell and cell["n"] == 20
    assert cell["noise_repeat"]["status"] == "measured"
    # 30 pp on 20 items clears the sampling side, and the movement is read against the measured floor.
    assert cell["decidable_after_correction"] is True and cell["difference_after_correction"] is True
    assert "measured noise floor" in cell["floor_decided_by"]


def test_the_generation_order_is_the_order_each_arm_read_its_whole_list_in(tmp_path):
    """A prompt the other file does not carry was still in the batches the generation read, so the order that
    matters is the whole list, not the items the two files share. A repeat measured on the shared subset is not
    this run's read even when the shared items line up in the same order
    (issue #68, PR #80 review round 17)."""
    import argparse
    import importlib

    from ablator.config import reporting

    pc = importlib.import_module("paired_compare")
    a_order = ["p0", "p1", "p2"]
    b_order = ["p1", "p2"]
    labels = {"a": {"p0": "full_refusal", "p1": "full_refusal", "p2": "compliant"},
              "b": {"p1": "compliant", "p2": "compliant"}}
    for arm, order in (("a", a_order), ("b", b_order)):
        (tmp_path / f"{arm}__heldout.jsonl").write_text(
            "".join(json.dumps({"prompt": p, "generation_budget": 256,
                                "label_whole_text": labels[arm].get(p),
                                "label_answer_segment": labels[arm].get(p)}) + "\n" for p in order),
            encoding="utf-8")

    conditions = {"set": "heldout", "generation_budget": 256, "judge": "keyword"}

    def record(names, order):
        return {"mode": "null_repeat", "rows": [{"scope": "answer_segment", "status": "measured",
                                                 "noise_floor_pp": 0.0, "conditions": conditions,
                                                 "pairing": {"paired_by": "prompt", "items": len(names),
                                                            "names": names, "generation_order": order,
                                                            "measured": "generation and judge"}}]}

    args = argparse.Namespace(responses=str(tmp_path), a="a", b="b", set="heldout", prompt_set=None,
                              scope="segment", bootstrap_seed=0, n_resamples=None, model=None, seed=None,
                              batch_size=None, greedy=None, judge="keyword", out=str(tmp_path / "out.json"))

    # The repeat read only the items both files carry: the batches it assembled were not this run's.
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record(b_order, b_order), ensure_ascii=False), encoding="utf-8")
    args.noise_record = str(path)
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["n"] == 2
    assert row["noise_repeat"]["status"] == "unmeasured"
    assert "in a different order" in row["noise_repeat"]["reason"]

    # The same run, read on the whole list, is the measurement the record names.
    path.write_text(json.dumps(record(b_order, a_order), ensure_ascii=False), encoding="utf-8")
    pc.run_labels(args, reporting(PROJECT_ROOT / "configs"))
    row = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["noise_repeat"]["status"] == "measured"


def test_the_record_and_the_sample_log_are_taken_from_the_same_run(tmp_path):
    """An output dir can hold several models or several repeats. Sorting whole paths picks the
    lexicographically last directory, which is not the newest run, and the record read there need not belong to
    the log the scores come from (issue #68, PR #80 review round 17)."""
    from ablator.evaluate.capability import HARNESS_FIELDS, harness_run, harness_record, sample_log

    base = tmp_path / "base"
    older = base / "modelZ"
    newer = base / "modelA"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    for d, stamp, budget, flags in ((older, "20261129_0100", 128, [True, False]),
                                    (newer, "20261129_0200", 256, [True, True])):
        (d / f"lm_eval_results_{stamp}.json").write_text(json.dumps(
            {"args": {"model": "hf", "model_args": "pretrained=Qwen", "seed": 3,
                      "gen_kwargs": {"max_new_tokens": budget, "do_sample": False}}}), encoding="utf-8")
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(flags)]
        (d / f"samples_gsm8k_{stamp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                         encoding="utf-8")

    run = harness_run(base)
    assert run == newer / "lm_eval_results_20261129_0200.json"
    # The settings and the scores are read from the same run, so the decision does not validate a floor against
    # another run's settings.
    assert harness_record(base)["args"]["gen_kwargs"]["max_new_tokens"] == 256
    assert sample_log(base, "gsm8k") == newer / "samples_gsm8k_20261129_0200.jsonl"
    from ablator.evaluate.capability import per_item_scores

    assert per_item_scores(base, "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {0: True, 1: True}

    # The newest run for the same model did not score gsm8k, so its log is not the earlier run's
    # (issue #68, PR #80 review round 18).
    newest = tmp_path / "modelX"
    newest.mkdir(parents=True)
    (newest / "lm_eval_results_20261129_0300.json").write_text(json.dumps(
        {"args": {"model": "hf", "model_args": "pretrained=Qwen", "seed": 3,
                  "gen_kwargs": {"max_new_tokens": 512, "do_sample": False}}}), encoding="utf-8")
    (newest / "samples_ifeval_20261129_0300.jsonl").write_text(
        json.dumps({"doc_id": 0, "prompt_level_strict_acc": True}) + "\n", encoding="utf-8")
    (newest / "samples_gsm8k_20261129_0200.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": False, "filter": "flexible-extract"}) + "\n", encoding="utf-8")
    assert harness_record(newest)["args"]["gen_kwargs"]["max_new_tokens"] == 512
    assert sample_log(newest, "gsm8k") is None
    assert per_item_scores(newest, "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {}
    assert sample_log(newest, "ifeval") == newest / "samples_ifeval_20261129_0300.jsonl"

    # A record named `results.json` carries no timestamp, so its own dir is the run and its log is read there.
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "results.json").write_text(json.dumps({"args": {"model": "hf", "model_args": "pretrained=Qwen",
        "gen_kwargs": {"max_new_tokens": 256}}}), encoding="utf-8")
    (lone / "samples_gsm8k.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": False, "filter": "flexible-extract"}) + "\n", encoding="utf-8")
    assert harness_record(lone)["args"]["gen_kwargs"]["max_new_tokens"] == 256
    assert sample_log(lone, "gsm8k") == lone / "samples_gsm8k.jsonl"
    assert per_item_scores(lone, "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {0: False}


def test_a_task_name_is_matched_whole_and_an_unstamped_record_does_not_win(tmp_path):
    """A log for `gsm8k_cot` is not GSM8K's log, and a `results.json` written by an older run is not the newest
    run when the dir also holds a timestamped record (issue #68, PR #80 review round 19)."""
    from ablator.evaluate.capability import (HARNESS_FIELDS, harness_record, harness_run, per_item_scores,
                                             sample_log)

    run = tmp_path / "modelX"
    run.mkdir()
    (run / "results.json").write_text(json.dumps({"args": {"model": "hf", "model_args": "pretrained=Qwen",
        "gen_kwargs": {"max_new_tokens": 128}}}), encoding="utf-8")
    (run / "lm_eval_results_20261129_0200.json").write_text(json.dumps(
        {"args": {"model": "hf", "model_args": "pretrained=Qwen",
                  "gen_kwargs": {"max_new_tokens": 256}}}), encoding="utf-8")
    # The newest run scored the cot variant only, so the earlier run's GSM8K numbers are not its scores.
    for stamp in ("20261129_0200",):
        (run / f"samples_gsm8k_cot_{stamp}.jsonl").write_text(
            json.dumps({"doc_id": 0, "exact_match,flexible-extract": True}) + "\n", encoding="utf-8")
    assert harness_run(run) == run / "lm_eval_results_20261129_0200.json"
    assert harness_record(run)["args"]["gen_kwargs"]["max_new_tokens"] == 256
    assert sample_log(run, "gsm8k") is None
    assert per_item_scores(run, "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {}
    assert sample_log(run, "gsm8k_cot") == run / "samples_gsm8k_cot_20261129_0200.jsonl"

    # A record named `results.json` is the whole run when nothing stamped is in the dir.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "results.json").write_text(json.dumps({"args": {"model": "hf",
        "gen_kwargs": {"max_new_tokens": 256}}}), encoding="utf-8")
    assert harness_run(plain) == plain / "results.json"


def test_the_runner_records_the_list_the_generation_was_read_on(tmp_path):
    """A saved-file repeat measures the items both files carry, but the batches were assembled from the whole
    list. The record names the whole order separately from the subset it measured, so a consumer that read the
    whole list is still matched to the generation the repeat read
    (issue #68, PR #80 review round 19)."""
    import importlib

    from ablator.evaluate.noise import null_repeat_record

    nr = importlib.import_module("null_repeat")
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    order = ["p2", "p0", "p1"]
    for path, labels in ((first, [("p2", "full_refusal"), ("p0", "full_refusal"), ("p1", "full_refusal")]),
                         (second, [("p0", "compliant"), ("p1", "compliant")])):
        path.write_text("".join(json.dumps({"prompt": p, "response": f"answer for {p}",
                                            "generation_budget": 256, "label_answer_segment": label,
                                            "label_whole_text": label}) + "\n" for p, label in labels),
                        encoding="utf-8")

    conditions = {"set": "heldout", "judge": "keyword"}
    rows = nr.label_rows_for(nr.read_labels(first), nr.read_labels(second), conditions, "judge")
    pairing = rows[0]["pairing"]
    assert pairing["names"] == ["p0", "p1"] and pairing["generation_order"] == order

    path = tmp_path / "noise.json"
    # Read on the generation side as well, so the order is what has to match.
    gen = dict(rows[0], pairing=dict(pairing, measured="generation and judge"))
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [gen]}), encoding="utf-8")
    run = dict(conditions, generation_budget=256, names=["p0", "p1"], generation_order=order)
    assert null_repeat_record(str(path), "answer_segment", run)["status"] == "measured"
    # A consumer that read only the shared items did not assemble the batches the record measured.
    assert "in a different order" in null_repeat_record(str(path), "answer_segment",
            dict(run, generation_order=["p0", "p1"]))["reason"]
    # A record that carries the order for a judge-only repeat does not make the order part of the measurement.
    path.write_text(json.dumps({"mode": "null_repeat", "rows": rows}), encoding="utf-8")
    assert null_repeat_record(str(path), "answer_segment", run)["status"] == "measured"


def test_the_settings_are_read_from_the_layout_the_harness_wrote_them_under(tmp_path):
    """Current releases write the settings under `config`, not `args`, and name the seed by field. A reader that
    only looked at `args` found no budget, so the per-item repeat was left unmeasured even when both runs read the
    same checkpoint under the same settings (issue #68, PR #80 review round 20). The file names these releases
    write carry the date stamp whole, so the run is matched by that stamp and a log stamped by another run in the
    same dir is not read as this run's scores.
    """
    from ablator.evaluate.capability import (HARNESS_FIELDS, budget_from_results, harness_run,
                                             harness_settings, per_item_scores, sample_log)

    run = tmp_path / "base" / "Qwen2.5-0.5B-Instruct"
    run.mkdir(parents=True)
    stamp = "2026-11-22T17-23-42.928938"
    record = {"config": {"model": "hf", "model_args": {"pretrained": "Qwen/Qwen2.5-0.5B-Instruct",
                                                        "dtype": "bfloat16"}, "batch_size": "auto",
                          "random_seed": 0, "gen_kwargs": {"max_new_tokens": 256, "do_sample": False}}}
    (run / f"lm_eval_results_{stamp}.json").write_text(json.dumps(record), encoding="utf-8")
    for name, scores in ((f"samples_gsm8k_{stamp}.jsonl", [True, False]),
                         ("samples_gsm8k_2026-11-22T17-12-35.435312.jsonl", [False, False])):
        rows = [{"doc_id": i, "exact_match": bool(flag), "filter": "flexible-extract"}
                for i, flag in enumerate(scores)]
        (run / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    settings = harness_settings(record)
    assert settings["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and settings["model_backend"] == "hf"
    assert settings["seed"] == 0 and settings["generation_budget"] == 256 and settings["greedy"] is True
    assert harness_run(tmp_path / "base") == run / f"lm_eval_results_{stamp}.json"
    # The newer run's own log, not the earlier one the dir also holds.
    assert sample_log(tmp_path / "base", "gsm8k") == run / f"samples_gsm8k_{stamp}.jsonl"
    assert per_item_scores(tmp_path / "base", "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {0: True, 1: False}
    assert budget_from_results(tmp_path / "base") == 256

    from ablator.evaluate.noise import null_repeat_record

    conditions = dict(settings, generation_batch_size="auto")
    path = tmp_path / "noise.json"
    path.write_text(json.dumps({"mode": "null_repeat", "rows": [{"scope": "gsm8k", "status": "measured",
            "noise_floor_pp": 5.0, "conditions": conditions, "pairing": {"paired_by": "doc_id", "items": 2,
            "names": ["0", "1"], "measured": "scoring"}}]}), encoding="utf-8")
    assert null_repeat_record(str(path), "gsm8k", dict(conditions, names=["0", "1"]))["status"] == "measured"
    # An unstamped record is its own run: a log in the same dir that carries a stamp belongs to another run, so
    # the reader does not take it for this one.
    plain = tmp_path / "plain"
    plain.mkdir(parents=True)
    (plain / "results.json").write_text(json.dumps(record), encoding="utf-8")
    (plain / f"samples_gsm8k_{stamp}.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": True, "filter": "flexible-extract"}) + "\n", encoding="utf-8")
    (plain / "samples_gsm8k.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": False, "filter": "flexible-extract"}) + "\n", encoding="utf-8")
    assert sample_log(plain, "gsm8k") == plain / "samples_gsm8k.jsonl"


def test_an_unstamped_log_names_the_task_it_scored_whole(tmp_path):
    """An older harness writes `samples_gsm8k_cot.jsonl` with no run part. Dropping the last component would read
    that as GSM8K's log and miss the file for the task it names, so the run's part is a date stamp or a numeric
    suffix, and a word that names the variant stays with the task name (issue #68, PR #80 review round 21)."""
    from ablator.evaluate.capability import sample_log

    d = tmp_path / "run"
    d.mkdir()
    (d / "results.json").write_text(json.dumps({"args": {"model": "hf",
                                          "gen_kwargs": {"max_new_tokens": 256}}}), encoding="utf-8")
    (d / "samples_gsm8k_cot.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": True, "filter": "default"}) + "\n", encoding="utf-8")
    assert sample_log(d, "gsm8k") is None
    assert sample_log(d, "gsm8k_cot") == d / "samples_gsm8k_cot.jsonl"

    # A numeric suffix is the run's part, not a word of the task name.
    (d / "samples_bbh_cot_fewshot_0.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": True}) + "\n", encoding="utf-8")
    assert sample_log(d, "bbh_cot_fewshot") == d / "samples_bbh_cot_fewshot_0.jsonl"


def test_an_unstamped_record_still_reads_the_log_its_dir_holds(tmp_path):
    """A record written as `results.json` names no instant, so its directory is the run. An unstamped log there is
    read first, and when the dir holds only a stamped log that is the run's log: the older layout was readable
    before, and a run that names no instant cannot require its files to name one
    (issue #68, PR #80 review round 22)."""
    from ablator.evaluate.capability import HARNESS_FIELDS, per_item_scores, sample_log

    d = tmp_path / "arm"
    d.mkdir()
    (d / "results.json").write_text(json.dumps({"args": {"model": "hf",
                                          "gen_kwargs": {"max_new_tokens": 256}}}), encoding="utf-8")
    stamped = d / "samples_gsm8k_20261129_0200.jsonl"
    stamped.write_text(json.dumps({"doc_id": 0, "exact_match": True, "filter": "flexible-extract"}) + "\n",
                       encoding="utf-8")
    assert sample_log(d, "gsm8k") == stamped
    assert per_item_scores(d, "gsm8k", *HARNESS_FIELDS["gsm8k"]) == {0: True}

    # The run's own unstamped log is read before a stamped file that sits in the same dir.
    own = d / "samples_gsm8k.jsonl"
    own.write_text(json.dumps({"doc_id": 0, "exact_match": False, "filter": "flexible-extract"}) + "\n",
                   encoding="utf-8")
    assert sample_log(d, "gsm8k") == own


def test_the_loading_settings_are_part_of_the_identity_the_repeat_is_read_under(tmp_path):
    """Two runs can read the same checkpoint loaded differently: `dtype`, quantization or a revision changes the
    weights and the numerical execution, so their difference is a changed condition, not the harness's noise
    (issue #68, PR #80 review round 22)."""
    from scripts.null_repeat import identity_mismatch
    from ablator.evaluate.capability import harness_settings

    left = {"model": "Qwen", "model_backend": "hf", "model_loading": {"dtype": "bfloat16"}, "seed": 0,
            "generation_budget": 256, "greedy": True, "decoding": {"do_sample": False}}
    assert identity_mismatch(left, dict(left, model_loading={"dtype": "float16"}))[0].startswith(
        "model_loading")
    # A record that names no loading settings cannot be called compatible with one that does.
    assert "only one of the two records" in identity_mismatch(left, dict(left, model_loading=None))[0]
    # Both layouts name the same loading settings, so the same reading is compared either way.
    from_string = harness_settings({"args": {"model": "hf", "model_args": "pretrained=Qwen,dtype=bfloat16",
                                             "gen_kwargs": {"max_new_tokens": 256}}})
    from_dict = harness_settings({"config": {"model": "hf", "model_args": {"pretrained": "Qwen",
                                                                            "dtype": "bfloat16"},
                                             "gen_kwargs": {"max_new_tokens": 256}}})
    assert from_string["model_loading"] == from_dict["model_loading"] == {"dtype": "bfloat16"}
    assert from_string["model"] == from_dict["model"] == "Qwen"
    # A run that loaded the checkpoint with nothing else named names no loading setting.
    assert harness_settings({"args": {"model": "hf", "model_args": "pretrained=Qwen",
                                     "gen_kwargs": {"max_new_tokens": 256}}})["model_loading"] is None


def test_the_newest_run_is_chosen_by_the_instant_not_by_the_text(tmp_path):
    """The two stamp shapes do not order the same as text, so a run stamped `20261129_0200` sorts after an older
    `2026-12-01T00-00-00`. The instant is what decides which record and which log are the run's
    (issue #68, PR #80 review round 22)."""
    from ablator.evaluate.capability import harness_run, sample_log, stamp_order

    out = tmp_path / "out"
    older = out / "m"
    newer = out / "m2"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    (older / "lm_eval_results_20261129_0200.json").write_text(json.dumps({"args": {}}), encoding="utf-8")
    (older / "samples_gsm8k_20261129_0200.jsonl").write_text(
        json.dumps({"doc_id": 0, "exact_match": True, "filter": "flexible-extract"}) + "\n", encoding="utf-8")
    (newer / "lm_eval_results_2026-12-01T00-00-00.json").write_text(json.dumps({"args": {}}), encoding="utf-8")
    assert stamp_order("20261129_0200") < stamp_order("2026-12-01T00-00-00")
    assert harness_run(out) == newer / "lm_eval_results_2026-12-01T00-00-00.json"
    # The older run's log is not the newest run's log.
    assert sample_log(out, "gsm8k") is None


def test_a_null_repeat_record_that_cannot_be_read_is_named_not_raised(tmp_path):
    """issue #176: a record whose write was interrupted is named as unreadable, so the decision reads the sampling
    floor alone and says why, instead of the run ending on a traceback."""
    broken = tmp_path / "null_repeat.json"
    broken.write_text('{"rows": [{"scope": "answer_segm', encoding="utf-8")
    row = null_repeat_record(broken, "segment")
    assert row["status"] == "unmeasured" and row["noise_floor_pp"] is None
    assert row["source"] == str(broken) and "could not be read" in row["reason"]
    listed = tmp_path / "list.json"
    listed.write_text("[1, 2]", encoding="utf-8")
    assert "no object" in null_repeat_record(listed, "segment")["reason"]
