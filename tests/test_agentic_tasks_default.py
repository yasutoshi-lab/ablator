"""A call that names no task reads the runner's default benchmark, as the empty list does (issue #592)."""

import subprocess

import pytest

from ablator.evaluate import capability


class Launched(Exception):
    """Raised by the fake launcher so the call stops once the command is built."""


@pytest.fixture
def launched(monkeypatch):
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        raise Launched

    monkeypatch.setattr(subprocess, "run", fake_run)
    return seen


@pytest.mark.parametrize("tasks", [None, []])
def test_evalscope_with_no_task_reads_aa_lcr(tmp_path, launched, tasks):
    with pytest.raises(Launched):
        capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path, model_name="m", tasks=tasks,
                               judge={"model": "judge"})
    cmd = launched[0]
    assert cmd[cmd.index("--datasets") + 1:cmd.index("--datasets") + 2] == [capability.AA_LCR["benchmark"]]


@pytest.mark.parametrize("tasks", [None, []])
def test_harbor_with_no_task_reads_terminal_bench(tmp_path, launched, tasks):
    with pytest.raises(Launched):
        capability.run_agentic("harbor", "http://127.0.0.1:8000/v1", tmp_path, tasks=tasks,
                               agent={"name": "terminus-2"}, environment={"type": "docker"})
    assert capability.TERMINAL_BENCH["dataset"] in " ".join(launched[0])


def test_bfcl_with_no_task_still_names_no_category(tmp_path, launched):
    with pytest.raises(Launched):
        capability.run_agentic("bfcl", "http://127.0.0.1:8000/v1", tmp_path)
    assert "--test-category" not in launched[0]
