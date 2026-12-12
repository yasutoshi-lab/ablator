"""issue #478: the eval clamp does not hook the layers the edit left out.

The real CLI runs on the tiny CPU model the suite builds (3 layers, hidden 32): provenance, extract (8 contrast
items), an edit that covers every layer with its kernel and excludes layer 0, and an eval with the clamp named.
`read_clamp` is replaced by a call that keeps what it was handed and stops the eval, so no clamp generation runs.
"""
import pytest
import yaml

from ablator import cli
from ablator.evaluate import clamp as clamp_mod


class Stop(Exception):
    pass


def test_the_clamp_leaves_out_the_layers_the_edit_excluded(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--no-probe-budget",
                     "--layer", "1"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1", "--kernel-position", "0.5",
                     "--kernel-half-width", "1.0", "--exclude-layers", "0"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["edit"]
    assert edit["layers_excluded"]["excluded"] == [0]

    handed = {}

    def keep(model, tokenizer, sets, direction, layers, alphas, judge, clamp, **kwargs):
        handed.update(layers=list(layers), alphas=dict(alphas), **kwargs)
        raise Stop

    monkeypatch.setattr(clamp_mod, "read_clamp", keep)
    with pytest.raises(Stop):
        cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8", "--clamp-percentile", "0.9"])
    assert 0 not in handed["layers"] and handed["layers"], handed["layers"]
    for name, by_layer in (handed.get("module_strengths") or {}).items():
        for layer, value in by_layer.items():
            if int(layer) == 0:
                assert value == 0.0, (name, value)


def test_an_exclusion_that_leaves_no_kernel_layer_stops_the_clamp(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """A kernel on layer 2 alone with layer 2 excluded leaves nothing the edit wrote; the direction was read at layer
    1, which is not excluded, and the clamp is not moved there (PR #524 review round 1). Same tiny CPU model."""
    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--no-probe-budget",
                     "--layer", "1"]) == 0
    cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
              "--overrefusal-gate", "20", "--iterations", "1", "--kernel-position", "1.0",
              "--kernel-half-width", "0.1", "--exclude-layers", "2"])
    monkeypatch.setattr(clamp_mod, "read_clamp", lambda *a, **k: pytest.fail("no layer is left to read"))
    # The refusal comes before any model is loaded and any section is written, and it is an eval event (issue #706).
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: pytest.fail("the model was loaded"))
    assert cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8", "--clamp-percentile", "0.9"]) == 2
    assert not (run_dir / "eval").exists() or not any((run_dir / "eval").iterdir())
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    refused = [e for e in events if e.get("event") == "eval"][-1]
    assert refused["status"] == "refused" and "issue #478" in refused["details"]["reason"]

