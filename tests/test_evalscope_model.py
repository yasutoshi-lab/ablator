"""issue #667: evalscope is handed the served model's name with `--model` and the backend as the OpenAI-compatible
server, so it does not fall back to its mock. A run whose snapshot names another backend records nothing.
`subprocess.run` is patched: what is under test is the command and what the run records, not evalscope itself."""

import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.evaluate import capability


def _helpers():
    """The run writer the run-dir tests use, loaded by path: `tests` is not a package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("evalscope_run_dir", Path(__file__).with_name(
        "test_evalscope_run_dir.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_h = _helpers()
BENCHMARK, REPORT_CURRENT, SNAPSHOT, _row, _write_run = (_h.BENCHMARK, _h.REPORT_CURRENT, _h.SNAPSHOT, _h._row,
                                                         _h._write_run)


def test_evalscope_is_called_with_the_served_model_and_the_server_backend(tmp_path, monkeypatch):
    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 1.0)], REPORT_CURRENT,
                   dict(SNAPSHOT, eval_type="openai_api"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out", model_name="served",
                                    tasks=[BENCHMARK], judge=SNAPSHOT["judge"], no_timestamp=True)
    cmd = seen[0]
    assert cmd[cmd.index("--model") + 1] == "served" and cmd[cmd.index("--model-id") + 1] == "served"
    assert cmd[cmd.index("--eval-type") + 1] == "openai_api"
    assert result["answered_through"] == "openai_api"


def test_a_run_with_no_served_model_name_is_refused_before_evalscope_runs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    with pytest.raises(RuntimeError, match="--server-model"):
        capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path, tasks=[BENCHMARK],
                               judge=SNAPSHOT["judge"])
    assert calls == []


def test_a_run_evalscope_answered_through_its_mock_records_nothing(tmp_path, monkeypatch):
    """The run ws2-arc made before the fix: the snapshot names the mock backend, and every answer is its string."""

    def fake_run(cmd, **kwargs):
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 0.0)], REPORT_CURRENT,
                   dict(SNAPSHOT, eval_type="mock_llm"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="mock_llm"):
        capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out", model_name="served",
                               tasks=[BENCHMARK], judge=SNAPSHOT["judge"], no_timestamp=True)
    assert capability.evalscope_eval_type(tmp_path / "out") == "mock_llm"
    assert yaml.safe_load((tmp_path / "out" / "configs" / "task_config.yaml").read_text())["eval_type"] == "mock_llm"


@pytest.mark.parametrize("args", [["--model", "other"], ["--eval-type=mock_llm"], ["--limit", "1", "--api-url", "x"]])
def test_harness_arguments_cannot_name_the_model_again(tmp_path, monkeypatch, args):
    """The flags that decide the model are the run's own (issue #667 review round 1)."""
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    with pytest.raises(RuntimeError, match="--harness-args"):
        capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path, model_name="served",
                               tasks=[BENCHMARK], judge=SNAPSHOT["judge"], extra_args=args)
    assert calls == []


def test_an_api_key_is_still_handed_on(tmp_path, monkeypatch):
    """The key is the endpoint's credential, not a choice of model (issue #667 review round 2)."""
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 1.0)], REPORT_CURRENT,
                   dict(SNAPSHOT, eval_type="openai_api"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out", model_name="served",
                           tasks=[BENCHMARK], judge=SNAPSHOT["judge"], no_timestamp=True,
                           extra_args=["--api-key", "secret"])
    assert seen[0][-2:] == ["--api-key", "secret"]
