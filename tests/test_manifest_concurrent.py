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
