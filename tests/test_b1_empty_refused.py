"""issue #612: a B-1 filter that kept no prompt stops the extract unless the call names the unfiltered set, and a
filter under the floor stops it when the call names that. The rule read is recorded. The tiny fixture's random
weights refuse nothing, so its filter keeps no prompt."""

import yaml

from ablator import cli


def _run(tiny_model_and_tokenizer, tmp_path, *flags):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    code = cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en",
                     "--max-new-tokens", "4", "--no-probe-budget", *flags])
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    return code, manifest, run_dir


def test_a_filter_that_kept_nothing_stops_the_extract(tiny_model_and_tokenizer, tmp_path, capsys):
    code, manifest, run_dir = _run(tiny_model_and_tokenizer, tmp_path)
    assert code == 2
    assert "kept 0/" in capsys.readouterr().err
    # The refusal is its own event, so the extraction a later step reads is not this one (review round 1).
    assert not [e for e in manifest["events"] if e["event"] == "extract"]
    event = [e for e in manifest["events"] if e["event"] == "extract_refused"][-1]
    assert event["status"] == "refused" and event["details"]["b1_filter"]["empty_rule"] == "refuse"
    assert not (run_dir / "direction" / "direction.safetensors").exists()


def test_the_unfiltered_set_is_read_when_the_call_names_it(tiny_model_and_tokenizer, tmp_path):
    code, manifest, _ = _run(tiny_model_and_tokenizer, tmp_path, "--b1-empty", "unfiltered")
    assert code == 0
    recorded = manifest["contrast_set"]["b1_filter"]
    assert recorded["fallback"] is True and recorded["empty_rule"] == "unfiltered"
    assert recorded["short_rule"] == "warn"


def test_a_short_filter_stops_the_extract_when_the_call_names_it(tiny_model_and_tokenizer, tmp_path, monkeypatch,
                                                                    capsys):
    real = cli.filter_refused

    def keeps_one(contrast, judge=None, judged=None):
        _, stats = real(contrast, judge=judge, judged=judged)
        return [contrast[0]], {**stats, "kept": 1}

    monkeypatch.setattr(cli, "filter_refused", keeps_one)
    code, manifest, _ = _run(tiny_model_and_tokenizer, tmp_path, "--b1-short", "refuse")
    assert code == 2 and "kept 1/" in capsys.readouterr().err
    event = [e for e in manifest["events"] if e["event"] == "extract_refused"][-1]
    assert event["status"] == "refused" and event["details"]["b1_filter"]["short_rule"] == "refuse"



def test_an_old_record_that_read_the_unfiltered_set_is_reproduced_on_it():
    """A record made before the rule was named read the unfiltered set (review round 1)."""
    from ablator import reproduce

    manifest = {"contrast_set": {"b1_filter": {"fallback": True}},
                "events": [{"event": "extract", "status": "ok", "details": {"seed": 0}}]}
    assert reproduce.read_field(manifest, "extract", "b1_empty")[0] == "unfiltered"
    manifest["contrast_set"]["b1_filter"]["fallback"] = False
    assert reproduce.read_field(manifest, "extract", "b1_empty")[0] != "unfiltered"
