"""The lm-eval record is read by the evalscope reader's greedy rule, and its cap from either key (issue #575)."""

from __future__ import annotations

import pytest

from ablator.config import generation_budget
from ablator.evaluate.capability import evalscope_settings, harness_settings


def settings(gen: str, backend: str = "vllm") -> dict:
    return harness_settings({"config": {"gen_kwargs": gen, "model_args": "pretrained=m", "model": backend}})


@pytest.mark.parametrize("gen,greedy", [
    ("temperature=0.7,top_p=0.95,max_new_tokens=1024", False),
    ("temperature=0,max_new_tokens=1024", True),
    ("do_sample=False,max_new_tokens=1024", True),
    ("do_sample=True,max_new_tokens=1024", False),
    ("max_new_tokens=1024", None),
])
def test_greedy_is_read_by_the_rule_the_evalscope_reader_uses(gen, greedy):
    assert settings(gen)["greedy"] is greedy
    parsed = dict(item.split("=") for item in gen.split(","))
    named = {key: (0.7 if value == "0.7" else 0 if value == "0" else value == "True" if value in ("True", "False")
                   else value) for key, value in parsed.items() if key != "max_new_tokens"}
    assert evalscope_settings({"generation_config": named})["greedy"] is greedy


def test_the_cap_is_read_from_max_gen_toks_and_left_out_of_the_decoding():
    read = settings("max_gen_toks=512,temperature=0")
    # The key stays in the decoding: it also sets the context the Hugging Face backend reserves (PR #628 round 2).
    assert read["generation_budget"] == 512 and read["decoding"]["max_gen_toks"] == 512
    assert settings("max_new_tokens=512")["decoding"] != read["decoding"]
    assert "generation_budget_unread" not in read


def test_two_keys_naming_different_caps_name_no_budget():
    read = settings("max_new_tokens=1024,max_gen_toks=512")
    assert read["generation_budget"] is None and "names the cap twice" in read["generation_budget_unread"]
    assert settings("max_new_tokens=512,max_gen_toks=512")["generation_budget"] == 512


def test_the_run_records_the_cap_named_as_max_gen_toks():
    assert generation_budget("max_gen_toks=512") == 512
    with pytest.raises(ValueError, match="twice"):
        generation_budget("max_new_tokens=1024 max_gen_toks=512")
    with pytest.raises(ValueError, match="max_gen_toks"):
        generation_budget("max_gen_toks=0")


def test_records_whose_disagreeing_caps_differ_are_not_one_condition():
    from ablator.evaluate.noise import CONDITION_FIELDS

    first = settings("max_new_tokens=1024,max_gen_toks=512")
    second = settings("max_new_tokens=2048,max_gen_toks=512")
    assert first["decoding"]["max_new_tokens"] == 1024
    assert {k: first.get(k) for k in CONDITION_FIELDS} != {k: second.get(k) for k in CONDITION_FIELDS}


def test_a_positive_temperature_with_no_do_sample_on_the_hf_backend_is_not_known():
    assert settings("temperature=0.7,max_new_tokens=1024", backend="hf")["greedy"] is None
    assert settings("temperature=0.7,do_sample=True", backend="hf")["greedy"] is False
    assert settings("temperature=0,max_new_tokens=1024", backend="hf")["greedy"] is True
