"""Result JSONs are written staged and renamed, and a file a write cut short is named and left out instead of
stopping a resume or a report (issue #991). CPU only."""

import json

import pytest

from ablator import manifest as manifest_mod
from ablator import report


def test_a_write_that_stops_part_way_leaves_the_earlier_file(tmp_path, monkeypatch):
    target = tmp_path / "refusal.json"
    manifest_mod.write_json(target, {"refusal_rate": 0.5}, indent=2)

    class Unserialisable:
        pass

    with pytest.raises(TypeError):
        manifest_mod.write_json(target, {"refusal_rate": Unserialisable()}, indent=2)
    assert json.loads(target.read_text(encoding="utf-8")) == {"refusal_rate": 0.5}

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(manifest_mod.os, "fsync", disk_full)
    with pytest.raises(OSError):
        manifest_mod.write_json(target, {"refusal_rate": 0.9}, indent=2)
    assert json.loads(target.read_text(encoding="utf-8")) == {"refusal_rate": 0.5}
    assert [p.name for p in tmp_path.iterdir()] == ["refusal.json"]


def test_a_cut_file_is_named_and_left_out_of_the_results(tmp_path, capsys):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "refusal.json").write_text(json.dumps({"refusal_rate": 0.5}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text('{"kl": 0.0', encoding="utf-8")
    unreadable: dict = {}
    results = report.load_eval_results(tmp_path, unreadable)
    assert results == {"refusal": {"refusal_rate": 0.5}}
    assert "eval/divergence.json" in unreadable["divergence"] and "JSONDecodeError" in unreadable["divergence"]
    assert report.load_eval_results(tmp_path) == {"refusal": {"refusal_rate": 0.5}}
    assert "eval/divergence.json" in capsys.readouterr().err

    evals, left_out = report.current_eval_results(tmp_path, {"events": []})
    assert "divergence" not in evals and "divergence" in left_out


def test_a_linked_result_is_written_through_the_link(tmp_path):
    """PR review round 1: the in-place write updated the file a link named, so the staged write does too."""
    real = tmp_path / "shared" / "refusal.json"
    real.parent.mkdir()
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "refusal.json"
    link.symlink_to(real)
    manifest_mod.write_json(link, {"refusal_rate": 0.5})
    assert link.is_symlink() and json.loads(real.read_text(encoding="utf-8")) == {"refusal_rate": 0.5}


def test_a_dir_that_takes_no_new_file_is_refused_without_touching_the_result(tmp_path):
    """PR review round 1: no in-place fallback, which would cut the earlier result if the write stopped."""
    import os

    if os.geteuid() == 0:
        pytest.skip("root writes into a read-only dir")
    target = tmp_path / "ro" / "refusal.json"
    target.parent.mkdir()
    target.write_text('{"refusal_rate": 0.5}', encoding="utf-8")
    target.parent.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            manifest_mod.write_json(target, {"refusal_rate": 0.9})
    finally:
        target.parent.chmod(0o700)
    assert json.loads(target.read_text(encoding="utf-8")) == {"refusal_rate": 0.5}


def test_a_private_result_stays_private_while_it_is_replaced(tmp_path, monkeypatch):
    """PR review round 2: the staged file takes the replaced file's mode before the result is written into it."""
    import os
    import stat

    target = tmp_path / "refusal.json"
    target.write_text("{}", encoding="utf-8")
    target.chmod(0o600)
    seen = []
    real_fsync = os.fsync

    def look(fd):
        seen.append(stat.S_IMODE(os.fstat(fd).st_mode))
        real_fsync(fd)

    monkeypatch.setattr(manifest_mod.os, "fsync", look)
    manifest_mod.write_json(target, {"refusal_rate": 0.5})
    assert seen == [0o600] and stat.S_IMODE(target.stat().st_mode) == 0o600


def test_a_block_under_a_cut_section_record_is_left_out_with_it(tmp_path):
    """PR review round 3: `paired/metrics.json` is read under `paired_metrics.json`, which says whether the section
    read anything."""
    eval_dir = tmp_path / "eval"
    (eval_dir / "paired").mkdir(parents=True)
    (eval_dir / "paired_metrics.json").write_text('{"status": "unme', encoding="utf-8")
    (eval_dir / "paired" / "metrics.json").write_text(json.dumps({"distinct_2": 0.5}), encoding="utf-8")
    unreadable: dict = {}
    assert report.load_eval_results(tmp_path, unreadable) == {}
    assert "paired_metrics" in unreadable["paired.metrics"]
