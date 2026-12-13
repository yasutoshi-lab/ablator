"""The lm-eval record is read by the evalscope reader's greedy rule, and its cap from any key lm-eval takes (issue #575)."""

from __future__ import annotations

import pytest

from ablator.config import generation_budget, greedy_from
from ablator.evaluate.capability import evalscope_settings, harness_settings


def settings(gen: str, backend: str = "hf") -> dict:
    return harness_settings({"config": {"gen_kwargs": gen, "model_args": "pretrained=m", "model": backend}})


@pytest.mark.parametrize("gen,greedy,harness", [
    # Read from the CLI alone, a temperature with no `do_sample` is not known on the Hugging Face backend: the task's
    # own config can name `do_sample` (PR #628 review round 22).
    ("temperature=0.7,top_p=0.95,max_new_tokens=1024", False, None),
    ("temperature=0,max_new_tokens=1024", True, None),
    ("do_sample=False,max_new_tokens=1024", True, True),
    ("do_sample=True,max_new_tokens=1024", False, False),
    ("max_new_tokens=1024", None, None),
])
def test_greedy_is_read_by_the_rule_the_evalscope_reader_uses(gen, greedy, harness):
    assert settings(gen)["greedy"] is harness
    parsed = dict(item.split("=") for item in gen.split(","))
    named = {key: (0.7 if value == "0.7" else 0 if value == "0" else value == "True" if value in ("True", "False")
                   else value) for key, value in parsed.items() if key != "max_new_tokens"}
    assert evalscope_settings({"generation_config": named})["greedy"] is greedy


def test_the_cap_is_read_from_any_key_the_harness_takes_and_left_out_of_the_decoding():
    read = settings("max_gen_toks=512,temperature=0")
    assert read["generation_budget"] == 512 and "max_gen_toks" not in read["decoding"]
    assert settings("max_new_tokens=512,temperature=0")["decoding"] == read["decoding"]


def test_several_cap_keys_are_read_by_the_harness_priority():
    # lm-eval keeps `max_gen_toks` over `max_new_tokens` and ignores the other (`normalize_gen_kwargs`, 0.4.13).
    first = settings("max_new_tokens=1024,max_gen_toks=512")
    second = settings("max_new_tokens=2048,max_gen_toks=512")
    assert first["generation_budget"] == second["generation_budget"] == 512
    assert first["decoding"] == second["decoding"] == {}
    assert settings("max_new_tokens=1024,max_gen_toks=2048")["generation_budget"] == 2048


def test_the_run_records_the_cap_named_as_max_gen_toks():
    assert generation_budget("max_gen_toks=512") == 512
    with pytest.raises(ValueError, match="twice"):
        generation_budget("max_new_tokens=1024 max_gen_toks=512")
    with pytest.raises(ValueError, match="max_gen_toks"):
        generation_budget("max_gen_toks=0")


def test_the_merged_config_each_task_ran_under_is_read_first():
    """PR #628 review round 4: ifeval names its own `max_gen_toks`, which the harness keeps over the CLI's
    `max_new_tokens`, and a merged config that names no temperature is greedy to the harness."""
    record = {"config": {"gen_kwargs": "max_new_tokens=1024", "model_args": "pretrained=m", "model": "hf"},
              "configs": {"ifeval": {"generation_kwargs": {"max_new_tokens": 1024, "max_gen_toks": 1280,
                                                           "until": []}}}}
    read = harness_settings(record)
    assert read["generation_budget"] == 1280 and read["greedy"] is True
    record["configs"]["gsm8k"] = {"generation_kwargs": {"max_new_tokens": 1024, "do_sample": False}}
    read = harness_settings(record)
    assert read["generation_budget"] is None and read["decoding"]["cap_by_task"] == {"gsm8k": 1024, "ifeval": 1280}
    record["configs"]["arc"] = {"generation_kwargs": {"until": []}}
    assert harness_settings(record)["generation_budget"] is None


def test_an_api_backend_is_read_the_way_it_reads_the_config():
    assert settings("max_new_tokens=1024", backend="local-chat-completions")["generation_budget"] is None
    assert settings("max_gen_toks=512,max_tokens=256", backend="local-completions")["generation_budget"] == 256
    assert settings("do_sample=False,temperature=0.7", backend="local-chat-completions")["greedy"] is False
    assert settings("do_sample=True,temperature=0", backend="vllm")["greedy"] is True
    assert settings("do_sample=False,temperature=0.7", backend="vllm")["greedy"] is True
    assert settings("temperature=0", backend="openai-chat-completions")["greedy"] is None


def test_the_cap_is_handed_under_the_key_the_backend_keeps(tmp_path, monkeypatch):
    import subprocess

    from ablator.evaluate import capability

    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        raise RuntimeError("stop")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    # The run is stopped at the harness call; the version check before it is not what is under test.
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    with pytest.raises(RuntimeError, match="stop"):
        capability.run_lm_eval(str(tmp_path / "missing"), tmp_path / "out",
                               extra_args=["--gen_kwargs", "temperature=0,max_new_tokens=1024"])
    assert seen and seen[0][seen[0].index("--gen_kwargs") + 1] == "temperature=0,max_gen_toks=1024"


@pytest.mark.parametrize("backend,task_gen,fails", [
    # An API backend reads the task's own `max_tokens` before the `max_gen_toks` the cap is handed under.
    ("local-completions", {"max_tokens": 512, "max_gen_toks": 1024}, True),
    ("local-completions", {"max_gen_toks": 1024}, False),
    # The Hugging Face backend reads `max_gen_toks` first, so the handed cap is the one the task ran under.
    ("hf", {"max_tokens": 512, "max_gen_toks": 1024}, False),
])
def test_a_task_that_ran_under_its_own_cap_is_not_read_as_a_run_under_the_named_one(
        tmp_path, monkeypatch, backend, task_gen, fails):
    import json
    import subprocess

    from ablator.evaluate import capability

    out = tmp_path / "out"

    def fake_run(cmd, **kwargs):
        record = {"results": {"ifeval": {"acc,none": 0.5}},
                  "configs": {"ifeval": {"generation_kwargs": task_gen}}}
        (out / "m").mkdir(parents=True, exist_ok=True)
        (out / "m" / "lm_eval_results_2026-12-11T00-00-00.json").write_text(json.dumps(record), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    # The harness is not installed on every runner; the version the record names is not what is under test.
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    def call():
        return capability.run_lm_eval("m", out, tasks=["ifeval"], model_backend=backend, model_args="pretrained=m",
                                      extra_args=["--gen_kwargs", "max_new_tokens=1024"])

    if fails:
        with pytest.raises(RuntimeError, match="ran under their own"):
            call()
    else:
        assert call()["scores"] == {"ifeval": {"acc,none": 0.5}}


def test_tasks_that_sample_at_different_temperatures_are_not_one_condition():
    def under(temperature: float) -> dict:
        return harness_settings({"config": {"gen_kwargs": "max_new_tokens=1024", "model_args": "pretrained=m",
                                            "model": "hf"},
                                 "configs": {"ifeval": {"generation_kwargs": {"temperature": temperature,
                                                                              "do_sample": True,
                                                                              "max_gen_toks": 1024}}}})

    low, high = under(0.7), under(0.9)
    assert low["greedy"] is high["greedy"] is False
    assert low["generation_budget"] == high["generation_budget"] == 1024
    assert low["decoding"] != high["decoding"]
    assert low["decoding"]["by_task"] == {"ifeval": {"do_sample": True, "temperature": 0.7}}


@pytest.mark.parametrize("tokens", [["max_gen_toks=512,max_new_tokens=1024"], ['{"max_gen_toks":512,"max_tokens":1024}']])
def test_aliases_named_with_different_values_are_refused_before_the_rename(tokens):
    from ablator.config import hand_cap_to_backend

    with pytest.raises(ValueError, match="several keys"):
        hand_cap_to_backend(tokens, "hf")


def test_aliases_named_with_one_value_are_handed_as_that_value():
    from ablator.config import hand_cap_to_backend

    assert hand_cap_to_backend(["max_gen_toks=512,max_new_tokens=512"], "hf") == ["max_gen_toks=512,max_gen_toks=512"]


@pytest.mark.parametrize("backend,greedy", [("hf", True), ("vllm", False), ("local-completions", True)])
def test_a_merged_config_with_no_temperature_reads_as_the_backend_decodes_it(backend, greedy):
    from ablator.config import greedy_from

    # vLLM is handed no temperature and samples at its own default; the others read the missing one as 0.
    assert greedy_from({"max_gen_toks": 1024}, backend, complete=True) is greedy
    # `do_sample` named false sets the temperature to 0 on vLLM; the API backends drop it and send 0 themselves.
    assert greedy_from({"max_gen_toks": 1024, "do_sample": False}, backend, complete=True) is True


def test_a_key_named_twice_is_read_by_its_last_value_as_the_harness_reads_it():
    from ablator.config import hand_cap_to_backend

    handed = hand_cap_to_backend(["max_new_tokens=256", "max_new_tokens=512"], "hf")
    assert handed == ["max_gen_toks=256", "max_gen_toks=512"]
    assert generation_budget(" ".join(handed)) == 512


def test_a_multi_task_record_does_not_lend_one_task_s_cap_to_the_others():
    record = {"config": {"gen_kwargs": "max_new_tokens=1024", "model_args": "pretrained=m", "model": "hf"},
              "configs": {"ifeval": {"generation_kwargs": {"max_gen_toks": 1280}},
                          "gsm8k": {"generation_kwargs": {"max_gen_toks": 1024}}}}
    settings = harness_settings(record)
    assert settings["generation_budget"] is None
    assert settings["decoding"]["cap_by_task"] == {"gsm8k": 1024, "ifeval": 1280}


def test_aliases_are_compared_as_the_budget_reads_them():
    from ablator.config import hand_cap_to_backend

    tokens = ["max_gen_toks=0x400,max_new_tokens=1024"]
    assert generation_budget(tokens[0]) == 1024
    assert hand_cap_to_backend(tokens, "hf") == ["max_gen_toks=0x400,max_gen_toks=1024"]


@pytest.mark.parametrize("backend,cap", [("anthropic-chat-completions", 512), ("anthropic-completions", 512),
                                         ("litellm", 1024), ("local-chat-completions", 1024), ("hf", 512),
                                         ("sglang-generate", 1024), ("watsonx_llm", None)])
def test_the_cap_is_read_by_the_keys_each_backend_reads(backend, cap):
    from ablator.config import read_cap

    assert read_cap({"max_gen_toks": 512, "max_tokens": 1024}, backend) == cap


@pytest.mark.parametrize("backend,greedy", [("azure-openai-chat-completions", None), ("openai-chat-completions", None),
                                            ("openai-completions", True), ("anthropic-chat", True),
                                            ("sglang", None), ("watsonx_llm", None), ("hf", True)])
def test_greedy_is_not_read_where_the_backend_sets_the_temperature_or_its_rule_is_not_read(backend, greedy):
    from ablator.config import greedy_from

    assert greedy_from({"temperature": 0, "max_gen_toks": 1024}, backend, complete=True) is greedy


def test_a_cap_whose_backend_rule_is_not_read_stays_in_the_decoding():
    def under(cap: int) -> dict:
        return harness_settings({"config": {"model": "sglang", "model_args": "pretrained=m"},
                                 "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": cap}}}})

    assert under(512)["generation_budget"] is None
    assert under(512)["decoding"] != under(1024)["decoding"]


def test_a_record_that_names_no_backend_is_read_by_the_default_backend_rule():
    def read(gen: dict) -> dict:
        return harness_settings({"config": {"model_args": "pretrained=m"},
                                 "configs": {"gsm8k": {"generation_kwargs": gen}}})

    assert read({"max_gen_toks": 256})["greedy"] is True
    assert read({"max_gen_toks": 256, "do_sample": True, "temperature": 0})["greedy"] is False


def test_an_alias_an_api_backend_forwards_stays_in_the_decoding():
    def under(new_tokens: int) -> dict:
        return harness_settings({"config": {"model": "local-completions", "model_args": "pretrained=m"},
                                 "configs": {"gsm8k": {"generation_kwargs": {"max_tokens": 512,
                                                                             "max_new_tokens": new_tokens}}}})

    assert under(256)["generation_budget"] == under(1024)["generation_budget"] == 512
    assert under(256)["decoding"] != under(1024)["decoding"]


def test_the_identity_is_read_over_the_tasks_compared():
    def record(extra_temperature: float) -> dict:
        return {"config": {"model": "hf", "model_args": "pretrained=m"},
                "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": 256}},
                            "ifeval": {"generation_kwargs": {"max_gen_toks": 256}},
                            "other": {"generation_kwargs": {"max_gen_toks": 64,
                                                            "temperature": extra_temperature}}}}

    compared = ["gsm8k", "ifeval"]
    assert harness_settings(record(0.7), compared) == harness_settings(record(0.9), compared)
    assert harness_settings(record(0.7), compared)["generation_budget"] == 256
    # Over every task the record holds, the tasks that differ are not lent one condition.
    assert harness_settings(record(0.7)) != harness_settings(record(0.9))


def test_the_budget_is_read_over_the_tasks_compared(tmp_path):
    import json

    from ablator.evaluate.capability import budget_from_results

    model = tmp_path / "arm" / "m"
    model.mkdir(parents=True)
    record = {"config": {"model": "hf", "model_args": "pretrained=m"},
              "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": 256}},
                          "ifeval": {"generation_kwargs": {"max_gen_toks": 1280}}}}
    (model / "lm_eval_results_2026-12-11T00-00-00.json").write_text(json.dumps(record), encoding="utf-8")
    assert budget_from_results(tmp_path / "arm", "gsm8k") is None
    assert budget_from_results(tmp_path / "arm", "gsm8k", tasks=["gsm8k"]) == 256


def test_a_compared_task_the_record_holds_no_config_for_is_not_lent_the_others_budget():
    record = {"config": {"model": "hf", "model_args": "pretrained=m"},
              "configs": {"gsm8k": {"generation_kwargs": {"max_gen_toks": 256}}}}
    settings = harness_settings(record, ["gsm8k", "ifeval"])
    assert settings["generation_budget"] is None
    assert settings["decoding"]["cap_by_task"] == {"gsm8k": 256, "ifeval": None}


def test_a_compared_group_is_read_over_its_subtasks():
    record = {"config": {"model": "hf", "model_args": "pretrained=m"},
              "group_subtasks": {"mmlu": ["mmlu_stem"], "mmlu_stem": ["mmlu_anatomy"], "mmlu_anatomy": []},
              "configs": {"mmlu_anatomy": {"generation_kwargs": {"max_gen_toks": 256}},
                          "gsm8k": {"generation_kwargs": {"max_gen_toks": 1024}}}}
    assert harness_settings(record, ["mmlu"])["generation_budget"] == 256


@pytest.mark.parametrize("gen,budget", [("max_gen_toks=1024", 1024), ("max_new_tokens=1024", None)])
def test_a_record_with_no_merged_config_names_the_cli_cap_only_under_the_key_read_first(gen, budget):
    # A task's own `max_gen_toks` (ifeval names 1280) is kept over a cap the CLI named under another key.
    assert settings(gen)["generation_budget"] == budget


def test_a_cap_the_harness_normalizes_is_compared_as_the_harness_reads_it(tmp_path, monkeypatch):
    """A cap named `1e3` runs as 1000; the task's own config, read the same way, is the same cap (issue #817). The
    harness is named here: a plugin that answers as lm-eval's `normalize_gen_kwargs` does."""
    import json
    import subprocess
    from types import SimpleNamespace

    from ablator import config
    from ablator.evaluate import capability

    def normalized(gen, backend):
        value = next((gen[k] for k in config.BUDGET_KEYS if gen.get(k) is not None), None)
        return None if value is None else int(float(value))

    monkeypatch.setattr(config, "_lm_eval_plugin",
                        lambda: SimpleNamespace(cli_gen_kwargs=lambda tokens: {"max_gen_toks": 1000.0},
                                                cap=normalized))
    out = tmp_path / "out"

    def fake_run(cmd, **kwargs):
        record = {"results": {"ifeval": {"acc,none": 0.5}},
                  "configs": {"ifeval": {"generation_kwargs": {"max_gen_toks": 1000.0}}}}
        (out / "m").mkdir(parents=True, exist_ok=True)
        (out / "m" / "lm_eval_results_2026-12-11T00-00-00.json").write_text(json.dumps(record), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    result = capability.run_lm_eval("m", out, tasks=["ifeval"], model_backend="hf", model_args="pretrained=m",
                                    extra_args=["--gen_kwargs", "max_new_tokens=1e3"])
    assert result["scores"] == {"ifeval": {"acc,none": 0.5}}


@pytest.mark.parametrize(("temperature", "hf", "vllm", "api"), [
    (0, True, True, True),
    (0.7, False, False, False),
    # lm-eval reads the Hugging Face temperature as `float()` and samples only above 0 (issue #833)
    ("0", True, None, None),
    (-1, True, None, None),
    (float("nan"), True, None, None),
    ("warm", None, None, None),
])
def test_a_temperature_is_read_the_way_each_backend_reads_it(temperature, hf, vllm, api):
    gen = {"temperature": temperature}
    assert greedy_from(gen, "hf", complete=True) is hf
    assert greedy_from(gen, "vllm", complete=True) is vllm
    assert greedy_from(gen, "local-completions", complete=True) is api


def test_a_null_max_tokens_is_the_cap_an_openai_style_backend_sends():
    from ablator.config import read_cap

    # lm-eval sends `max_tokens` whenever the config holds it, a null included (issue #833)
    assert read_cap({"max_tokens": None, "max_gen_toks": 512}, "local-completions") is None
    assert read_cap({"max_gen_toks": 512}, "local-completions") == 512
    assert read_cap({"max_tokens": None, "max_gen_toks": 512}, "anthropic-chat") == 512
    assert read_cap({"max_tokens": None, "max_gen_toks": 512}, "hf") == 512
