"""`export --format adapter` refuses the flags its path does not read, and the record names the levels the call
asked for (issue #705). Run on the CPU on a manifest the test writes; nothing is loaded."""

import pytest

from ablator import cli
from ablator import manifest as manifest_mod


@pytest.mark.parametrize("flags, named", [
    (["--gguf"], ["--gguf"]),
    (["--quant-levels", "Q4_K_M"], ["--quant-levels"]),
    (["--streaming"], ["--streaming"]),
    (["--gguf", "--quant-levels", "Q4_K_M", "--quant-levels", "Q8_0"], ["--gguf", "--quant-levels"]),
])
def test_a_flag_the_adapter_path_does_not_read_is_refused(tmp_path, monkeypatch, flags, named):
    run_dir = tmp_path / "run"
    manifest_mod.write(run_dir, manifest_mod.init_manifest(run_dir, model="org/B", config="export", seed=0))
    monkeypatch.setattr(cli, "export_as_adapter", lambda *a, **k: pytest.fail("the adapter was written"))
    assert cli.main(["export", "--model", "org/B", "--run-dir", str(run_dir), "--device", "cpu",
                     "--format", "adapter", *flags]) == 2
    event = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "export"][-1]
    assert event["status"] == "refused" and event["details"]["flags_not_read"] == named
    if "--quant-levels" in named:
        assert "Q4_K_M" in event["details"]["quant_levels_named"]


def _reading(extra):
    from ablator.report import _behavioural_reading

    events = [{"event": "edit", "status": "ok", "details": {"arm": "a"}},
              {"event": "export", "status": "ok", "details": {"arm": "a"}}, *extra]
    payload = {"refusal_rate": 0.1, "judged_n": 10, "base": {"refusal_rate": 0.9, "judged_n": 10},
               "measured_by": {"events_before": len(events), "arm": "a", "weights_source": "artifact"}}
    return _behavioural_reading({"events": events}, {"refusal": payload}, "a", True, artifact_present=True)


def test_the_refusal_leaves_the_earlier_artifacts_provenance_as_it_was():
    """PR #777 review round 1: the refused adapter export wrote nothing, so it is not a failed write."""
    refused = {"event": "export", "status": "refused", "details": {"format": "adapter", "artifact_touched": False}}
    failed_write = "a write failed after the last successful write"
    assert failed_write not in _reading([refused])[1]
    # A failed write is one that measured what it left behind (issue #857, the rule `failed_write_after_record` reads).
    failed = {"event": "export", "status": "error", "details": {"sizes": {"model.safetensors": 10}}}
    assert failed_write in _reading([failed])[1]
