"""GPQA Diamond read through evalscope against a server (issue #821).

The model writes its reasoning and a letter, and the harness scores the letter, so a run names no judge and no
sandbox. lm-eval's `gpqa_diamond_zeroshot` reads the weights and scores the log-likelihood of each choice, so the two
readings keep two names. `subprocess.run` is patched: what is under test is what the command records.
"""

from __future__ import annotations

import json

from ablator import hub_card
from ablator.config import BLOCK_FOR, CAPABILITY_BLOCKS
from ablator.evaluate import capability
from tests.test_ifbench_mmmu_pro import _agentic, _model


def test_gpqa_diamond_is_read_through_the_harness_with_its_provenance(tmp_path, monkeypatch):
    code, calls, run_dir = _agentic(tmp_path, monkeypatch, {"expert_reasoning": {"enabled": True}},
                                    _model(tmp_path, vision=False), "gpqa_diamond")
    assert code == 0, calls
    cmd = calls[0]
    assert "gpqa_diamond" in cmd[cmd.index("--datasets") + 1:] and "--judge" not in cmd and "--dataset-args" not in cmd
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    named = record["benchmarks"]["gpqa_diamond"]
    assert named["items_named"] == 198 and named["primary_metric"] == "acc"
    assert named["dataset"] == "AI-ModelScope/gpqa_diamond" and named["hf_dataset"] == "Idavidrein/gpqa"
    assert "letter" in named["scoring"] and named["license"] == "cc-by-4.0"


def test_gpqa_diamond_left_off_in_the_config_is_not_read(tmp_path, monkeypatch):
    assert BLOCK_FOR["gpqa_diamond"] == "expert_reasoning"
    assert CAPABILITY_BLOCKS["expert_reasoning"]["enabled"] is False
    code, calls, _ = _agentic(tmp_path, monkeypatch, {}, _model(tmp_path, vision=False), "gpqa_diamond")
    assert code == 1 and not calls


def test_its_rows_are_read_item_by_item_on_acc(tmp_path):
    rows = tmp_path / "20261213_120000" / "reviews" / "m"
    rows.mkdir(parents=True)
    lines = [{"index": 0, "sample_score": {"sample_id": 0, "score": {"status": "success", "value": {"acc": 1.0}}}},
             {"index": 1, "sample_score": {"sample_id": 1, "score": {"status": "success", "value": {"acc": 0.0}}}},
             {"index": 2, "sample_score": {"sample_id": 2, "score": {"status": "parse_error", "value": {}}}}]
    (rows / "gpqa_diamond_default.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines),
                                                     encoding="utf-8")
    assert capability.per_item_scores(tmp_path, "gpqa_diamond") == {"default::0": True, "default::1": False}
    assert capability.HARNESS_ITEM_KEY["gpqa_diamond"] == "sample_id"


def test_the_two_readings_keep_two_names():
    assert hub_card.benchmark_name("gpqa_diamond_zeroshot") == "GPQA Diamond"
    assert hub_card.benchmark_name("gpqa_diamond") == "GPQA Diamond (CoT, evalscope)"
    assert capability.HARNESS_FIELDS["gpqa_diamond_zeroshot"][0] == "acc_norm"
    assert capability.HARNESS_FIELDS["gpqa_diamond"][0] == "acc"


def test_a_repeat_on_the_same_answers_measured_the_scoring_not_a_judge(tmp_path):
    """PR #822 review round 1: GPQA Diamond has no judge, so a repeat whose answers were the same measured the
    harness's scoring, and one whose answers moved measured the generation."""
    def run(root, answers):
        rows = root / "20261213_120000" / "reviews" / "m"
        rows.mkdir(parents=True)
        lines = [{"index": i, "sample_score": {"sample_id": i, "score": {
                     "status": "success", "value": {"acc": 1.0},
                     "prediction": text}}} for i, text in enumerate(answers)]
        (rows / "gpqa_diamond_default.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines),
                                                         encoding="utf-8")
        return root

    same = capability.item_pairing("gpqa_diamond", run(tmp_path / "a", ["A", "B"]), run(tmp_path / "b", ["A", "B"]))
    moved = capability.item_pairing("gpqa_diamond", run(tmp_path / "c", ["A", "B"]), run(tmp_path / "d", ["A", "C"]))
    assert same is not None and moved is not None
    assert same["generations_matched"] and same["measured"] == "scoring"
    assert moved["measured"] == "generation"
