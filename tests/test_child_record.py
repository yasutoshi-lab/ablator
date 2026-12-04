"""A child's record is read wherever the engine's log put it (issue #282).

vLLM writes its log to stdout by default, so a line printed after the record was read as the child's answer and a
measured trial was recorded as one that answered nothing. The child here is a stand-in that prints the record and
then a log line, so the test runs no engine and weighs no card.
"""

from __future__ import annotations

import json

from ablator import backend

MEASURED = {"status": "measured", "tokens": 4, "seconds": 1.0, "tokens_per_s": 4.0, "settings": {}}


def _child(stdout: str, write_file: bool):
    def fake_run(cmd, **kwargs):
        if write_file:
            path = cmd[cmd.index("--record-file") + 1]
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(MEASURED, handle)

        class Proc:
            returncode = 0
            stderr = ""

        Proc.stdout = stdout
        return Proc()

    return fake_run


def test_a_log_line_after_the_record_does_not_hide_it(monkeypatch):
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    trailing = json.dumps(MEASURED) + "\nINFO 12-05 shutting down worker\n"
    monkeypatch.setattr(backend, "run_child_command", _child(trailing, write_file=False))
    assert backend.run_trial_child("m", {}, ["p"], 8)["status"] == "measured"
    assert backend.run_labels_child("m", {}, ["p"])["status"] == "measured"


def test_the_file_the_parent_named_is_read_first(monkeypatch):
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    monkeypatch.setattr(backend, "run_child_command", _child("INFO only log lines\n", write_file=True))
    record = backend.run_trial_child("m", {}, ["p"], 8)
    assert record["status"] == "measured" and record["tokens"] == 4
    path = record["command"][record["command"].index("--record-file") + 1]
    from pathlib import Path
    assert not Path(path).exists()


def test_the_marked_line_is_read_among_log_lines():
    marked = backend.CHILD_RECORD_MARKER + json.dumps(MEASURED)
    stdout = "\n".join(["INFO start", marked, '{"not": "the record", "but": "a json log"}', "INFO exit"])
    assert backend.read_child_record(stdout, None) == MEASURED
    assert backend.read_child_record("INFO nothing\n", None) is None


def test_the_child_writes_the_record_file(tmp_path, monkeypatch):
    import contextlib
    import io
    from types import SimpleNamespace

    from ablator import backend_trial

    monkeypatch.setattr(backend, "build_vllm_engine", lambda settings, model, **kw: SimpleNamespace())
    monkeypatch.setattr(backend, "generate_and_measure",
                        lambda eng, prompts, budget, capture=False: (2, 1.0, ["x"] * len(prompts)))
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(["p"]), encoding="utf-8")
    record_file = tmp_path / "record.json"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        backend_trial.main(["--model", "m", "--settings-json", "{}", "--prompts-file", str(prompts),
                            "--budget", "8", "--record-file", str(record_file)])
    assert json.loads(record_file.read_text(encoding="utf-8"))["status"] == "measured"
    assert out.getvalue().startswith(backend.CHILD_RECORD_MARKER)


def test_a_json_log_line_is_not_read_as_a_record():
    """A child that crashed before its record can still have printed JSON logs (PR #349 review round 1)."""
    stdout = '{"level": "info", "msg": "loading weights"}\nTraceback (most recent call last):\n'
    assert backend.read_child_record(stdout, None) is None


def test_a_record_file_that_cannot_be_written_still_leaves_the_marked_line(tmp_path, monkeypatch):
    """The marked line is printed before the file is written, so a full disk does not lose a measured trial (PR
    #349 review round 2)."""
    import contextlib
    import io
    from types import SimpleNamespace

    from ablator import backend_trial

    monkeypatch.setattr(backend, "build_vllm_engine", lambda settings, model, **kw: SimpleNamespace())
    monkeypatch.setattr(backend, "generate_and_measure",
                        lambda eng, prompts, budget, capture=False: (2, 1.0, ["x"] * len(prompts)))
    monkeypatch.setattr(backend, "card_free", lambda idx: 0)
    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps(["p"]), encoding="utf-8")
    unwritable = tmp_path / "missing-dir" / "record.json"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert backend_trial.main(["--model", "m", "--settings-json", "{}", "--prompts-file", str(prompts),
                                   "--budget", "8", "--record-file", str(unwritable)]) == 0
    assert backend.read_child_record(out.getvalue(), unwritable)["status"] == "measured"


def test_a_record_file_cut_inside_a_character_falls_back_to_the_marked_line(tmp_path):
    """A disk that filled while the child wrote non-ASCII text leaves a partial character (PR #349 review round 3)."""
    cut = tmp_path / "record.json"
    cut.write_bytes('{"status": "measured", "outputs": ["拒'.encode("utf-8")[:-1])
    marked = backend.CHILD_RECORD_MARKER + json.dumps(MEASURED)
    assert backend.read_child_record(marked + "\n", cut) == MEASURED


def test_a_response_that_carries_a_line_separator_is_read_whole():
    """`splitlines()` cuts at U+2028, which the child writes as is (PR #349 review round 4)."""
    record = {**MEASURED, "outputs": ["first\u2028second"]}
    marked = backend.CHILD_RECORD_MARKER + json.dumps(record, ensure_ascii=False)
    assert backend.read_child_record("INFO\n" + marked + "\nINFO exit\n", None) == record
