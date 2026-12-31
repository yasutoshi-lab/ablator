"""The CI gate for the suite's time rule (issue #94; 1 分 until #128, 5 分 until #630, 600 s until #1429, 720 s until #1487).

The suite runs in shards on separate runners, and the rule is read on the sum of the shards' suite times, so what CI
decides is still the time the documented entry point takes over the whole suite under the parallel default read
from pytest's config. A job that runs only the fast tests, or that carries its own worker count, decides the rule on
a different run than the one a developer follows (docs/evaluation.md C-1).

The workflow is read as text and as YAML: what is checked is that CI follows the documented entry point, not that
GitHub ran it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "tests.yml"
DURATIONS = PROJECT_ROOT / ".test_durations"
RULE_SECONDS = 900


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _workflow() -> dict:
    return yaml.safe_load(_text())


def _triggers(workflow: dict) -> dict:
    # YAML 1.1 reads a bare `on` key as the boolean true.
    return workflow.get("on", workflow.get(True))


def _addopts(text: str) -> str:
    """The pytest default as the gate reads it: the value of the addopts line, not the whole line (issue #94).

    The value can carry options beside the worker count, so deciding on the line as a whole rejects a config that
    still names the count the gate measures on (issue #94, PR #122 review round 2).
    """
    match = re.search(r'^addopts = "(?P<addopts>[^"]*)"', text, re.MULTILINE)
    return match["addopts"] if match else ""


def test_ci_runs_the_documented_entry_point_without_its_own_worker_count():
    text = _text()
    # The shard calls the documented command through subprocess, so the entry point is what the run step
    # hands to it, not a line the job writes for a shell (issue #94, PR #122 review round 1).
    # The plugin package's tests are part of the suite (issue #778), so the documented command names both paths.
    assert "\"pytest\", \"tests\", \"plugin/tests\", \"-q\"" in text
    # A count written into the job makes CI the place that decides the default, and a run that follows the docs then
    # measures under a different count than the job that enforces the rule (issue #94).
    assert not re.search(r"pytest[^\n]*-n[ ]+\d", text), "the job carries a worker count of its own"


def test_a_commit_is_checked_once():
    # A pull request's commits are checked by the pull_request event and main by its pushes; a push trigger on every
    # branch ran each pull request commit twice (issue #1429).
    triggers = _triggers(_workflow())
    assert triggers["push"] == {"branches": ["main"]}
    assert "pull_request" in triggers and "workflow_dispatch" in triggers


def test_the_suite_runs_in_balanced_shards_on_separate_runners():
    workflow = _workflow()
    splits = int(workflow["env"]["SPLITS"])
    shard = workflow["jobs"]["shard"]
    strategy = shard["strategy"]
    # One group per shard, every shard reports even when another fails, and no more shards hold runners at once
    # than the run has (issue #1429).
    assert strategy["matrix"]["group"] == list(range(1, splits + 1))
    assert strategy["fail-fast"] is False
    assert 1 <= strategy["max-parallel"] <= splits
    # Each shard's time and exit code reach the gate under keys of its own.
    for group in range(1, splits + 1):
        assert f"steps.suite.outputs.elapsed_{group}" in shard["outputs"][f"elapsed_{group}"]
        assert f"steps.suite.outputs.status_{group}" in shard["outputs"][f"status_{group}"]
    # The groups are balanced on recorded times, not on the count of tests (issue #1429).
    text = _text()
    assert '"--splits", splits, "--group", group, "--splitting-algorithm", "least_duration"' in text


def test_a_newer_commit_cancels_the_run_of_the_one_it_replaces():
    concurrency = _workflow()["concurrency"]
    # One group per pull request, and one per run otherwise: GitHub cancels a group's pending runs beyond one even
    # without cancel-in-progress, so a group shared by main pushes would leave merges unchecked, and one shared by
    # pull requests would drop other pull requests' runs (issue #1429, PR #1430 review round 1).
    assert "github.event.pull_request.number" in concurrency["group"]
    assert "github.run_id" in concurrency["group"]
    assert "github.ref" not in concurrency["group"]
    assert "pull_request" in str(concurrency["cancel-in-progress"])


def test_the_gate_reads_the_rule_on_all_shards_and_keeps_the_two_decisions_apart():
    workflow = _workflow()
    gate = workflow["jobs"]["test"]
    # The check a pull request reads keeps its name and waits for every shard, also when one of them failed. It sets
    # up its own interpreter, because a shard's does not carry over (PR #1430 review round 1).
    assert gate["name"] == "test" and gate["needs"] == "shard"
    assert "!cancelled()" in gate["if"]
    assert any(str(step.get("uses", "")).startswith("actions/setup-python") for step in gate["steps"])
    text = _text()
    # The gate decides on the same number this file names, not merely carries it somewhere in its text: a gate left
    # at the old limit fails runs the rule now accepts (issue #128). It reads the sum of the shards' times, so
    # splitting the suite does not loosen the rule (issue #1429).
    assert re.search(r"^\s*RULE_SECONDS = (\d+)$", text, re.MULTILINE)[1] == str(RULE_SECONDS)
    assert 'total = sum(float(outputs[f"elapsed_{g}"]) for g in groups)' in text
    # A shard that reported nothing leaves the suite unread, and the gate says so rather than summing the rest.
    assert text.index("if missing:") < text.index("total = sum(")
    # The suite's own result and the timing are separate decisions: a run that failed for a real reason is not read
    # as a rule breach, and a run that passed past the rule is (issue #94, issue #50). The status check comes first.
    assert re.search(r"status = subprocess\.call\(", text), "the pytest exit code is not kept"
    assert text.index("if failed:") < text.index("if total > RULE_SECONDS:")


def test_each_shard_outlasts_the_rule_the_gate_reads():
    # A shard cut off by its own limit reports no time, so a suite that went past the rule is read as cancelled and
    # not as a rule breach. A shard's limit has to leave the setup steps room on top of the whole rule, and a sync on
    # an empty uv cache has taken nine minutes (issue #372, issue #630, PR #631 review round 1).
    minutes = int(_workflow()["jobs"]["shard"]["timeout-minutes"])
    assert minutes * 60 >= RULE_SECONDS + 9 * 60


def test_the_gate_measures_the_time_it_decides_on_at_subsecond_precision():
    # A clock that reads whole seconds truncates both ends, so 600.5 s can show as 600 s and pass the rule it
    # broke (issue #94, PR #122 review round 1).
    text = _text()
    assert "time.monotonic()" in text
    assert "elapsed = time.monotonic() - start" in text
    assert "{elapsed:.2f}" in text
    assert not re.search(r"\$\(date \+%", text), "the gate reads a whole-second clock"
    # The shard hands the gate its time unrounded; two decimals are for the log only (PR #1430 review round 1).
    assert 'out.write(f"elapsed_{group}={elapsed!r}\\n")' in text


def test_ci_names_what_decided_the_run_it_measured():
    text = _text()
    # The shard reads the count from pyproject rather than assuming it, and names the cores the workers ran on, so a
    # run that went past the rule shows whether the count or the load time decided it (issue #94).
    assert "worker count read from pyproject addopts" in text
    assert "cores on this runner" in text
    # tomllib is 3.11 and up while the package names 3.10, so the shard reads the config as text (issue #94,
    # PR #122 review round 1).
    assert "import tomllib" not in text


def test_ci_installs_the_extras_the_suite_needs():
    text = _text()
    assert "--extra dev" in text and "--extra report" in text
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"-n[ ]+\d", _addopts(pyproject)), "the config names no worker count"
    # The same reading has to accept a default that carries another option, because the gate measures on the count
    # and not on the shape of the line (issue #94, PR #122 review round 2).
    assert re.search(r"-n[ ]+\d", _addopts('addopts = "-n 8 -ra"'))
    # The shards are split by pytest-split, which the dev extra installs (issue #1429).
    assert re.search(r'^dev = \[[^\]]*"pytest-split', pyproject, re.MULTILINE)


def test_the_recorded_durations_name_the_suite_tests():
    # The shards are balanced on these times; a test missing from them is given the average, so the record has to
    # exist and name the suite's own tests (issue #1429).
    durations = json.loads(DURATIONS.read_text(encoding="utf-8"))
    assert isinstance(durations, dict) and durations
    assert all(key.startswith(("tests/", "plugin/tests/")) for key in durations)
    assert all(isinstance(value, (int, float)) and value >= 0 for value in durations.values())


def test_the_fixture_names_the_rule_the_workers_run_under():
    # The fixture is where the suite's time is spent, so the doc has to say what decides it: each worker builds its
    # own model, and a session-scoped fixture is not shared across processes (issue #94).
    conftest = (PROJECT_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "time rule" in conftest and "worker" in conftest


def test_a_generation_past_the_token_limit_fails_the_test(tiny_model_and_tokenizer, _tiny_generation_token_limit):
    # The suite's time goes into generations the fixture models answer with random tokens, so a test asks for at most
    # the limit, and the conftest guard records a call that asks for more on either local decode path (issue #1426).
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    from ablator import generation
    from tests.conftest import TINY_GENERATION_TOKEN_LIMIT

    model = AutoModelForCausalLM.from_pretrained(str(tiny_model_and_tokenizer)).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(tiny_model_and_tokenizer))
    inputs = tokenizer(["hello there"], return_tensors="pt")
    over = TINY_GENERATION_TOKEN_LIMIT + 1

    model.generate(**inputs, max_new_tokens=TINY_GENERATION_TOKEN_LIMIT, do_sample=False)
    assert _tiny_generation_token_limit == []

    # `max_length` counts the prompt, so a call at the limit plus the prompt is inside it and one more token is not
    # (PR #1427 review round 1).
    prompt_len = int(inputs["input_ids"].shape[1])
    model.generate(**inputs, max_length=prompt_len + TINY_GENERATION_TOKEN_LIMIT, do_sample=False)
    # A call with no prompt starts from one BOS token, which `max_length` counts too (PR #1427 review round 2).
    model.generate(max_length=1 + TINY_GENERATION_TOKEN_LIMIT, do_sample=False)
    assert _tiny_generation_token_limit == []

    model.generate(**inputs, max_new_tokens=over, do_sample=False)
    model.generate(**inputs, generation_config=GenerationConfig(max_new_tokens=over, do_sample=False))
    model.generate(**inputs, max_length=prompt_len + over, do_sample=False)
    model.generate(inputs["input_ids"], generation_config=GenerationConfig(max_length=prompt_len + over,
                                                                           do_sample=False))
    model.generate(max_length=1 + over, do_sample=False)
    generation._greedy_generate_compacted(model, dict(inputs), max_new_tokens=over, eos_ids=set(), pad_token_id=0)
    assert _tiny_generation_token_limit == [
        ("generate", over), ("generate", over), ("generate", over), ("generate", over), ("generate", over),
        ("compacted greedy decode", over),
    ]
    # The calls past the limit are the ones this test makes on purpose, so they are cleared before the guard reads
    # them at teardown.
    _tiny_generation_token_limit.clear()
