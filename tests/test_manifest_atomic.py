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
