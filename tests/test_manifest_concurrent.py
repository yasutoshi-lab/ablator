"""Two commands on one run dir keep both records (issue #682).

Each command reads the record when it starts and writes it when it ends. The write reads the record back under the
run dir's lock and folds in what the other wrote, so the one that ends last does not put the record back as it read
it. Run on the CPU, no model.
"""

import multiprocessing

from ablator import manifest as m


def test_two_readers_that_append_keep_both_events(tmp_path):
    m.init_manifest(tmp_path, model="x", config="c")
    a = m.load(tmp_path)
    b = m.load(tmp_path)
    m.append_event(tmp_path, b, "capability", status="ok")
    m.append_event(tmp_path, a, "eval", status="ok")
    assert [e["event"] for e in m.load(tmp_path)["events"]] == ["capability", "eval"]
    # The manifest in memory is the record written, so a later append of the same process keeps both too.
    assert [e["event"] for e in a["events"]] == ["capability", "eval"]
    m.append_event(tmp_path, b, "export", status="ok")
    assert [e["event"] for e in m.load(tmp_path)["events"]] == ["capability", "eval", "export"]


def test_the_same_event_twice_from_one_process_is_two_events(tmp_path, monkeypatch):
    """Two appends with the same content in the same second are two events, not one already written."""
    m.init_manifest(tmp_path, model="x", config="c")
    monkeypatch.setattr(m, "_now", lambda: "fixed")
    a = m.load(tmp_path)
    m.append_event(tmp_path, a, "eval", status="ok", n=1)
    m.append_event(tmp_path, a, "eval", status="ok", n=1)
    assert len(m.load(tmp_path)["events"]) == 2


def test_a_section_only_the_other_process_changed_is_kept(tmp_path, capsys):
    m.init_manifest(tmp_path, model="x", config="c")
    a = m.load(tmp_path)
    b = m.load(tmp_path)
    m.update(b, edit={"arm": "b"})
    m.append_event(tmp_path, b, "edit")
    # `a` did not change `edit`, so its write keeps the block `b` put.
    m.update(a, eval_block={"n": 1})
    m.append_event(tmp_path, a, "eval")
    disk = m.load(tmp_path)
    assert disk["edit"] == {"arm": "b"} and disk["eval_block"] == {"n": 1}
    assert capsys.readouterr().err == ""


def test_a_section_both_changed_is_written_as_this_process_put_it_with_a_warning(tmp_path, capsys):
    m.init_manifest(tmp_path, model="x", config="c")
    a = m.load(tmp_path)
    b = m.load(tmp_path)
    m.update(b, edit={"arm": "b"})
    m.write(tmp_path, b)
    m.update(a, edit={"arm": "a"})
    m.write(tmp_path, a)
    assert m.load(tmp_path)["edit"] == {"arm": "a"}
    assert "`edit`" in capsys.readouterr().err


def test_a_section_this_process_removed_stays_removed(tmp_path):
    m.init_manifest(tmp_path, model="x", config="c")
    a = m.load(tmp_path)
    m.update(a, edit={"arm": "a"})
    m.write(tmp_path, a)
    a.pop("edit")
    m.write(tmp_path, a)
    assert "edit" not in m.load(tmp_path)


def test_init_manifest_starts_the_record_over(tmp_path):
    m.init_manifest(tmp_path, model="x", config="c")
    a = m.load(tmp_path)
    m.append_event(tmp_path, a, "eval")
    m.init_manifest(tmp_path, model="x", config="c")
    assert m.load(tmp_path)["events"] == []


def _append_many(run_dir, name, count):
    manifest = m.load(run_dir)
    for i in range(count):
        m.append_event(run_dir, manifest, name, i=i)


def test_two_processes_writing_at_once_lose_no_event(tmp_path):
    m.init_manifest(tmp_path, model="x", config="c")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_append_many, args=(tmp_path, name, 20)) for name in ("a", "b")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    events = m.load(tmp_path)["events"]
    assert sorted((e["event"], e["details"]["i"]) for e in events) == sorted(
        (name, i) for name in ("a", "b") for i in range(20))
    assert not [p.name for p in tmp_path.iterdir() if p.name != m.MANIFEST_NAME]


def test_the_same_event_from_two_readers_in_the_same_second_is_kept_twice(tmp_path, monkeypatch):
    """Each writer's events are read against its own reading, so another command's event with the same content is not
    taken for this one (PR #748 review round 1)."""
    m.init_manifest(tmp_path, model="x", config="c")
    monkeypatch.setattr(m, "_now", lambda: "fixed")
    a = m.load(tmp_path)
    b = m.load(tmp_path)
    m.append_event(tmp_path, a, "eval", status="ok")
    m.append_event(tmp_path, b, "eval", status="ok")
    assert len(m.load(tmp_path)["events"]) == 2


def test_two_run_dirs_that_link_one_record_share_its_lock_and_its_events(tmp_path):
    shared = tmp_path / "shared"
    m.init_manifest(shared, model="x", config="c")
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / m.MANIFEST_NAME).symlink_to(shared / m.MANIFEST_NAME)
    a = m.load(tmp_path / "one")
    b = m.load(tmp_path / "two")
    m.append_event(tmp_path / "one", a, "eval")
    m.append_event(tmp_path / "two", b, "capability")
    assert [e["event"] for e in m.load(shared)["events"]] == ["eval", "capability"]


def test_a_record_this_user_may_write_but_not_read_is_still_written(tmp_path):
    import os
    import stat

    m.init_manifest(tmp_path, model="x", config="c")
    manifest = m.load(tmp_path)
    target = tmp_path / m.MANIFEST_NAME
    os.chmod(target, stat.S_IWUSR)
    try:
        if os.access(target, os.R_OK):
            import pytest

            pytest.skip("this user reads the file whatever its mode (root)")
        m.append_event(tmp_path, manifest, "eval")
    finally:
        os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    assert [e["event"] for e in m.load(tmp_path)["events"]] == ["eval"]


def test_a_loaded_manifest_dumps_as_a_mapping():
    import yaml

    loaded = m.RunManifest({"a": 1, "events": []})
    assert yaml.safe_load(yaml.safe_dump(loaded)) == {"a": 1, "events": []}


def test_two_run_dirs_that_hard_link_one_record_keep_both_events(tmp_path):
    import os

    shared = tmp_path / "shared"
    m.init_manifest(shared, model="x", config="c")
    (tmp_path / "other").mkdir()
    os.link(shared / m.MANIFEST_NAME, tmp_path / "other" / m.MANIFEST_NAME)
    a = m.load(shared)
    b = m.load(tmp_path / "other")
    m.append_event(shared, a, "eval")
    m.append_event(tmp_path / "other", b, "capability")
    assert [e["event"] for e in m.load(shared)["events"]] == ["eval", "capability"]
    assert [e["event"] for e in m.load(tmp_path / "other")["events"]] == ["eval", "capability"]


def _append_many_through(run_dir, name, count):
    _append_many(run_dir, name, count)


def test_processes_writing_through_a_hard_link_and_the_record_lose_no_event(tmp_path):
    import os

    shared = tmp_path / "shared"
    m.init_manifest(shared, model="x", config="c")
    (tmp_path / "other").mkdir()
    os.link(shared / m.MANIFEST_NAME, tmp_path / "other" / m.MANIFEST_NAME)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_append_many_through, args=(d, name, 15))
             for d, name in ((shared, "a"), (tmp_path / "other", "b"))]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    events = m.load(shared)["events"]
    assert sorted((e["event"], e["details"]["i"]) for e in events) == sorted(
        (name, i) for name in ("a", "b") for i in range(15))


def test_an_event_this_process_removed_or_edited_is_written_as_it_put_it(tmp_path):
    """A change to events this process read is its own, written with what another process added after it (PR #748
    review round 3)."""
    m.init_manifest(tmp_path, model="x", config="c")
    seed = m.load(tmp_path)
    m.append_event(tmp_path, seed, "one")
    m.append_event(tmp_path, seed, "two")
    a = m.load(tmp_path)
    b = m.load(tmp_path)
    m.append_event(tmp_path, b, "other")
    del a["events"][0]
    a["events"][0]["status"] = "edited"
    m.write(tmp_path, a)
    events = m.load(tmp_path)["events"]
    assert [(e["event"], e["status"]) for e in events] == [("two", "edited"), ("other", "ok")]


def _first_write(run_dir, name):
    manifest = m.RunManifest({"events": []})
    m.append_event(run_dir, manifest, name)


def test_two_first_writes_to_a_dir_with_no_record_keep_both(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_first_write, args=(tmp_path, name)) for name in ("a", "b")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert sorted(e["event"] for e in m.load(tmp_path)["events"]) == ["a", "b"]


def test_a_first_write_that_cannot_be_rendered_leaves_no_record(tmp_path):
    import pytest

    with pytest.raises(Exception):
        m.write(tmp_path, {"events": [], "bad": object()})
    # The lock of a first write is the dir's, so no record is put at the path before the text is written.
    assert not list(tmp_path.iterdir())


def _first_write_same(run_dir):
    manifest = m.RunManifest({"events": []})
    m._now = lambda: "fixed"
    m.append_event(run_dir, manifest, "eval")


def test_two_first_writes_of_the_same_event_keep_both(tmp_path):
    """A manifest made in this process has read nothing, so its events are its own even when another first write
    put the same content (PR #748 review round 4)."""
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_first_write_same, args=(tmp_path,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert len(m.load(tmp_path)["events"]) == 2


def test_threads_appending_to_one_manifest_lose_no_event(tmp_path):
    import threading

    m.init_manifest(tmp_path, model="x", config="c")
    shared = m.load(tmp_path)

    def append(name):
        for i in range(25):
            m.append_event(tmp_path, shared, name, i=i)

    threads = [threading.Thread(target=append, args=(name,)) for name in ("a", "b", "c")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(m.load(tmp_path)["events"]) == 75
    assert len(shared["events"]) == 75


def test_a_plain_dict_appending_an_event_the_record_already_holds_keeps_its_own(tmp_path, monkeypatch):
    """The event a call appends is its own, even from a manifest that was not read from the record (PR #748 review
    round 6)."""
    m.init_manifest(tmp_path, model="x", config="c")
    monkeypatch.setattr(m, "_now", lambda: "fixed")
    m.append_event(tmp_path, {"events": []}, "eval")
    m.append_event(tmp_path, {"events": []}, "eval")
    assert len(m.load(tmp_path)["events"]) == 2


def test_a_read_waits_for_a_write_in_place_to_finish(tmp_path):
    """A read takes the record's lock shared, so a record held by a writer is not read half written (PR #748 review
    round 8)."""
    import fcntl
    import os
    import threading

    m.init_manifest(tmp_path, model="x", config="c")
    target = tmp_path / m.MANIFEST_NAME
    fd = os.open(target, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    target.write_text("", encoding="utf-8")
    read = []
    reader = threading.Thread(target=lambda: read.append(m.load(tmp_path)))
    reader.start()
    reader.join(0.5)
    assert read == []
    m_text = "model: x\nevents: []\n"
    target.write_text(m_text, encoding="utf-8")
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    reader.join(10)
    assert read and read[0]["model"] == "x"


def test_a_second_start_on_a_dir_with_a_record_reads_it_instead_of_replacing_it(tmp_path):
    """`if_absent` decides under the lock, so a command that started after another wrote the record keeps it (PR
    #748 review round 9)."""
    first = m.init_manifest(tmp_path, model="x", config="c", if_absent=True)
    m.append_event(tmp_path, first, "provenance")
    second = m.init_manifest(tmp_path, model="x", config="other", if_absent=True)
    assert second["config"] == "c" and [e["event"] for e in second["events"]] == ["provenance"]
    assert [e["event"] for e in m.load(tmp_path)["events"]] == ["provenance"]
    # Without it the record is started over, for a caller that replaces it.
    m.init_manifest(tmp_path, model="x", config="other")
    assert m.load(tmp_path)["events"] == []


def test_a_read_that_waited_on_a_replaced_record_reads_the_one_in_place(tmp_path):
    """A writer that renamed a new record into place while a read waited leaves the read on the old file, so the
    read opens the record again (PR #748 review round 11)."""
    import fcntl
    import os
    import threading

    m.init_manifest(tmp_path, model="old", config="c")
    target = tmp_path / m.MANIFEST_NAME
    fd = os.open(target, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX)
    read = []
    reader = threading.Thread(target=lambda: read.append(m.load(tmp_path)))
    reader.start()
    reader.join(0.5)
    staged = tmp_path / "staged.yaml"
    staged.write_text("model: new\nevents: []\n", encoding="utf-8")
    os.replace(staged, target)
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
    reader.join(10)
    assert read and read[0]["model"] == "new"
