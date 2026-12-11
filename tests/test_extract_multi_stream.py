"""The extract refuses a model that keeps several residual streams, as the edit does (issue #565, issue #135)."""

from __future__ import annotations

import json
import shutil

import pytest

from ablator import cli


@pytest.fixture
def multi_stream_model(tiny_model_and_tokenizer, tmp_path):
    # A llama with only the stream-count key added: not a real mHC model, but the key the families put.
    out = tmp_path / "multi-stream"
    shutil.copytree(tiny_model_and_tokenizer, out)
    config = json.loads((out / "config.json").read_text())
    config["num_residual_streams"] = 4
    (out / "config.json").write_text(json.dumps(config))
    return out


def test_the_extract_refuses_a_multi_stream_model_before_it_runs_a_prompt(multi_stream_model, tmp_path,
                                                                          monkeypatch):
    run_dir = tmp_path / "run"
    common = ["--model", str(multi_stream_model), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0

    def no_prompt(*_a, **_k):
        raise AssertionError("the extract ran a prompt on a model it refuses")

    monkeypatch.setattr(cli, "_collect_at", no_prompt)
    with pytest.raises(ValueError, match=r"4 residual streams.*not offered by the CLI"):
        cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1"])
    assert not (run_dir / "direction" / "direction.safetensors").exists()


def test_a_single_stream_model_is_extracted_as_before(tiny_model_and_tokenizer, tmp_path):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--no-probe-budget"]) == 0
    assert (run_dir / "direction" / "direction.safetensors").exists()
