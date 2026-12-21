"""Regression tests for #842: mid-thought degeneration loops in heal target selection, trigger, and pass gate."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from ablator import heal
from ablator.evaluate.degenerate import degenerate_stats


def test_training_pairs_and_pairs_from_file_select_mid_thought_loops(tmp_path: Path):
    """#842: unclosed <think> repetition loops that never reach an answer must be selected as collapsed."""
    loop = "<think>" + ("I must reconsider this carefully. " * 60)
    clean_thinking = "<think>Let me think briefly.</think>The capital of France is Paris."
    clean_plain = "Water boils at 100 degrees Celsius at sea level."

    paired = SimpleNamespace(
        prompts=["p_loop", "p_think_ok", "p_plain_ok"],
        base_responses=["Base answer 1", "Base answer 2", "Base answer 3"],
        edited_responses=[loop, clean_thinking, clean_plain],
    )
    selected = heal.training_pairs(paired, only_collapsed=True)
    assert [p["prompt"] for p in selected] == ["p_loop"]
    assert selected[0]["collapsed"] is True

    # Same behavior when loaded from pairs.jsonl
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        "\n".join(
            json.dumps({"prompt": p, "base": b, "edited": e})
            for p, b, e in zip(paired.prompts, paired.base_responses, paired.edited_responses)
        )
        + "\n",
        encoding="utf-8",
    )
    from_file = heal.pairs_from_file(pairs_path, only_collapsed=True)
    assert [p["prompt"] for p in from_file] == ["p_loop"]
    assert from_file[0]["collapsed"] is True


def test_trigger_and_heal_pass_account_for_thinking_degeneration():
    """#842: thinking_degeneration_rate above threshold triggers heal and blocks heal_pass."""
    loop = "<think>" + ("I must " * 200)
    deg = degenerate_stats([loop, "The capital of France is Paris.", "Blue is a primary color.", "2 + 2 = 4."])
    assert deg["rate"] == 0.0
    assert deg["thinking_degeneration"]["rate"] == 0.25

    flat = heal.normalize(
        {
            "n": 40,
            "refusal_rate": 0.40,
            "teacher_forced_divergence": 0.5,
            "degeneration": deg,
            "suite": "smoke",
            "judge_scope": "answer_segment",
            "max_new_tokens": 256,
            "heldout_pool": "heldout_en",
            "prompt_set_id": "abc123",
        }
    )
    assert flat["degeneration_rate"] == 0.0
    assert flat["thinking_degeneration_rate"] == 0.25

    trig = heal.trigger(flat, degeneration_threshold=0.10)
    assert trig["candidate"] is True
    assert any(f["metric"] == "thinking_degeneration_rate" for f in trig["fired"])

    before = dict(flat)
    after_still_looping = dict(flat)
    res_fail = heal.heal_pass(before, after_still_looping, degeneration_threshold=0.10)
    assert res_fail["passed"] is False
    assert any("thinking degeneration" in r for r in res_fail["reasons"])

    after_healed = dict(flat, thinking_degeneration_rate=0.0)
    res_ok = heal.heal_pass(before, after_healed, degeneration_threshold=0.10)
    assert res_ok["passed"] is True
