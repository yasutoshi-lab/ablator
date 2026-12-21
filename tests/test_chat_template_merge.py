"""Regression tests for merge_lm_eval_model_args with JSON chat_template_args (issue #1278)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.chat_template import merge_lm_eval_model_args


def test_merge_lm_eval_model_args_preserves_single_and_multi_key_json_chat_template_args():
    # Single-key JSON object inside comma-separated model_args string.
    eff1, flags1, _ = merge_lm_eval_model_args(
        'pretrained=org/m,chat_template_args={"enable_thinking":false}',
        {"reasoning_effort": "low"},
    )
    parsed1 = json.loads(eff1)
    assert flags1 == ["--apply_chat_template"]
    assert parsed1["pretrained"] == "org/m"
    assert parsed1["chat_template_args"] == {"enable_thinking": False, "reasoning_effort": "low"}

    # Multi-key JSON object containing commas must not split mid-JSON or drop existing keys.
    eff2, _, _ = merge_lm_eval_model_args(
        'pretrained=org/m,chat_template_args={"a":1,"b":2},dtype=bfloat16',
        {"c": 3},
    )
    parsed2 = json.loads(eff2)
    assert parsed2["pretrained"] == "org/m"
    assert parsed2["dtype"] == "bfloat16"
    assert parsed2["chat_template_args"] == {"a": 1, "b": 2, "c": 3}
