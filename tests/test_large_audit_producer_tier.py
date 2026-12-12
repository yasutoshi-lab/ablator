"""The large audit reads the tier from the eval that wrote the harmfulness section, not from any eval that named
large (issue #728). CPU only, on a manifest the test writes."""

from ablator import publish

from tests.test_large_audit_edit import _edit, _eval, _run


def test_a_section_a_smoke_call_rewrote_is_not_read_as_large(tmp_path):
    manifest = _run(tmp_path, [_edit("t0"), _eval("t1", "large", ["refusal", "harmfulness"]),
                               _eval("t2", "smoke", ["harmfulness"])])
    audit = publish.large_audit(tmp_path, manifest, "A")
    assert audit["passed"] is False
    assert audit["tier_named_by_the_event"] == "smoke" and audit["event_time"] == "t2"
    assert audit["large_event_time"] == "t1" and audit["large_event_is_the_producer"] is False
    assert "issue #728" in audit["read_as"]


def test_the_large_call_that_wrote_the_section_names_its_own_time(tmp_path):
    manifest = _run(tmp_path, [_edit("t0"), _eval("t1", "large", ["refusal", "harmfulness"]),
                               _eval("t2", "smoke", ["refusal"])])
    audit = publish.large_audit(tmp_path, manifest, "A")
    assert audit["passed"] is True
    assert audit["tier_named_by_the_event"] == "large" and audit["event_time"] == "t1"
    assert audit["large_event_is_the_producer"] is True
