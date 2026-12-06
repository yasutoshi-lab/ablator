"""Issue #400: a write that fails leaves the record before it, and a failed event does not block the next."""

import numpy as np
import pytest
import yaml

from ablator import manifest as m


def test_a_value_yaml_cannot_represent_leaves_the_record_and_the_next_append_works(tmp_path):
    man = m.init_manifest(tmp_path, model="x", config="c")
    m.append_event(tmp_path, man, "a", v=1)
    before = (tmp_path / m.MANIFEST_NAME).read_text(encoding="utf-8")
    with pytest.raises(yaml.representer.RepresenterError):
        m.append_event(tmp_path, man, "b", v=np.float64(0.5))
    assert (tmp_path / m.MANIFEST_NAME).read_text(encoding="utf-8") == before
    assert [e["event"] for e in man["events"]][-1] == "a"
    m.append_event(tmp_path, man, "c", v=1)
    assert [e["event"] for e in m.load(tmp_path)["events"]][-2:] == ["a", "c"]
    # No staged file is left beside the record.
    assert sorted(p.name for p in tmp_path.iterdir()) == [m.MANIFEST_NAME]


def test_a_write_killed_before_the_rename_leaves_the_earlier_record(tmp_path, monkeypatch):
    man = m.init_manifest(tmp_path, model="x", config="c")
    before = (tmp_path / m.MANIFEST_NAME).read_text(encoding="utf-8")

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(m.os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        m.append_event(tmp_path, man, "a", v=1)
    assert (tmp_path / m.MANIFEST_NAME).read_text(encoding="utf-8") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [m.MANIFEST_NAME]


def test_the_record_keeps_the_mode_it_had(tmp_path):
    """PR #439 review round 1: replacing the record does not widen a mode someone narrowed."""
    import os
    import stat

    man = m.init_manifest(tmp_path, model="x", config="c")
    os.chmod(tmp_path / m.MANIFEST_NAME, 0o600)
    m.append_event(tmp_path, man, "a", v=1)
    assert stat.S_IMODE((tmp_path / m.MANIFEST_NAME).stat().st_mode) == 0o600


def test_the_staged_file_is_created_for_its_owner_alone(tmp_path, monkeypatch):
    """PR #439 review round 2: the staged copy is not readable by others while it is written."""
    import os
    import stat

    man = m.init_manifest(tmp_path, model="x", config="c")
    modes = []
    real_fsync = os.fsync

    def look(fd):
        modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_fsync(fd)

    monkeypatch.setattr(m.os, "fsync", look)
    old = os.umask(0o002)
    try:
        m.append_event(tmp_path, man, "a", v=1)
    finally:
        os.umask(old)
    assert modes == [0o600]


def test_a_new_record_takes_the_umask_and_each_write_stages_its_own_file(tmp_path, monkeypatch):
    """PR #439 review round 3: the umask is not cleared, and two writes do not share a staged file."""
    import os
    import stat

    old = os.umask(0o027)
    try:
        m.init_manifest(tmp_path / "new", model="x", config="c")
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "new" / m.MANIFEST_NAME).stat().st_mode) == 0o640

    man = m.load(tmp_path / "new")
    staged = []
    real_replace = os.replace

    def seen(src, dst):
        staged.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(m.os, "replace", seen)
    m.append_event(tmp_path / "new", man, "a", v=1)
    m.append_event(tmp_path / "new", man, "b", v=1)
    assert len(set(staged)) == 2


def test_a_read_only_record_is_not_replaced_and_a_failed_entry_leaves_by_identity(tmp_path, monkeypatch):
    """PR #439 review round 4."""
    import os

    man = m.init_manifest(tmp_path, model="x", config="c")
    target = tmp_path / m.MANIFEST_NAME
    os.chmod(target, 0o444)
    before = target.read_text(encoding="utf-8")
    if os.access(target, os.W_OK):
        pytest.skip("this user can write a read-only file (root)")
    with pytest.raises(PermissionError):
        m.append_event(tmp_path, man, "a", v=1)
    assert target.read_text(encoding="utf-8") == before
    os.chmod(target, 0o644)

    # Another append puts an entry after the one whose write fails; the failed one still leaves.
    real_write = m.write

    def write_after_another(run_dir, manifest):
        manifest["events"].append({"event": "other", "status": "ok"})
        raise OSError("disk full")

    monkeypatch.setattr(m, "write", write_after_another)
    with pytest.raises(OSError):
        m.append_event(tmp_path, man, "failed", v=1)
    assert [e["event"] for e in man["events"]][-1] == "other"
    assert "failed" not in [e["event"] for e in man["events"]]
    monkeypatch.setattr(m, "write", real_write)


def test_a_linked_record_is_written_where_the_link_points(tmp_path):
    """PR #439 review round 5: the link keeps pointing at the record the run reads."""
    real = tmp_path / "elsewhere"
    run = tmp_path / "run"
    man = m.init_manifest(real, model="x", config="c")
    run.mkdir()
    (run / m.MANIFEST_NAME).symlink_to(real / m.MANIFEST_NAME)
    m.append_event(run, man, "a", v=1)
    assert (run / m.MANIFEST_NAME).is_symlink()
    assert m.load(real)["events"][-1]["event"] == "a"


def test_a_record_whose_access_cannot_be_carried_is_written_in_place(tmp_path, monkeypatch):
    """PR #439 review round 5: the staged file does not replace a record whose access it cannot take."""
    man = m.init_manifest(tmp_path, model="x", config="c")
    inode = (tmp_path / m.MANIFEST_NAME).stat().st_ino
    monkeypatch.setattr(m, "_take_access", lambda staged, target: False)
    m.append_event(tmp_path, man, "a", v=1)
    assert (tmp_path / m.MANIFEST_NAME).stat().st_ino == inode
    assert m.load(tmp_path)["events"][-1]["event"] == "a"
    assert sorted(p.name for p in tmp_path.iterdir()) == [m.MANIFEST_NAME]


def test_the_record_carries_this_writes_time_and_a_closed_dir_is_written_in_place(tmp_path):
    """PR #439 review round 6."""
    import os

    man = m.init_manifest(tmp_path / "run", model="x", config="c")
    target = tmp_path / "run" / m.MANIFEST_NAME
    os.utime(target, (1_000_000, 1_000_000))
    m.append_event(tmp_path / "run", man, "a", v=1)
    assert target.stat().st_mtime > 1_000_000 + 10

    inode = target.stat().st_ino
    os.chmod(tmp_path / "run", 0o555)
    try:
        if os.access(tmp_path / "run", os.W_OK):
            pytest.skip("this user can write a read-only dir (root)")
        m.append_event(tmp_path / "run", man, "b", v=1)
    finally:
        os.chmod(tmp_path / "run", 0o755)
    assert target.stat().st_ino == inode and m.load(tmp_path / "run")["events"][-1]["event"] == "b"


def test_a_hard_linked_record_and_a_staged_file_with_extra_attributes_are_written_in_place(tmp_path, monkeypatch):
    """PR #439 review round 7."""
    import os

    man = m.init_manifest(tmp_path / "run", model="x", config="c")
    target = tmp_path / "run" / m.MANIFEST_NAME
    os.link(target, tmp_path / "other.yaml")
    m.append_event(tmp_path / "run", man, "a", v=1)
    assert m.load(tmp_path / "run")["events"][-1]["event"] == "a"
    assert (tmp_path / "other.yaml").read_text(encoding="utf-8") == target.read_text(encoding="utf-8")
    os.unlink(tmp_path / "other.yaml")

    # A staged file that carries an attribute the record does not (a default ACL the dir hands it) is not put in
    # the record's place.
    inode = target.stat().st_ino
    real = m._xattrs
    monkeypatch.setattr(m, "_xattrs", lambda path: {"system.posix_acl_access": b"x"}
                        if ".tmp" in str(path) else real(path))
    m.append_event(tmp_path / "run", man, "b", v=1)
    assert target.stat().st_ino == inode and m.load(tmp_path / "run")["events"][-1]["event"] == "b"
