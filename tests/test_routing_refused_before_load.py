"""A routing intervention the flags cannot run is refused before the model is loaded, and the refusal is a routing
event (issue #703). Run on the CPU; the load is a stub that fails the test if it is reached."""

from typing import ClassVar

import pytest
import torch
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod


def _run(tmp_path):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="org/B", config="routing", seed=0)
    manifest_mod.update(manifest, provenance={"source": "org/B", "revision": "sha-b"},
                        extract_base={"model": "org/B", "requested_revision": None, "resolved_revision": "sha-b"})
    manifest_mod.write(run_dir, manifest)
    return run_dir


@pytest.mark.parametrize("flags, said", [
    (["--router-mode", "reflect"], "NO DIRECTION"),
    (["--transplant-classification", "static_projection", "--transplant-blend", "0.5"], "NO DIRECTION"),
    (["--transplant-classification", "routing_statistics"], "NO BLEND"),
    (["--transplant-classification", "static_projection", "--transplant-blend", "0.5",
      "--transplant-direction", "{zero}"], "REFUSED"),
])
def test_a_missing_flag_is_refused_before_the_load(tmp_path, monkeypatch, flags, said):
    run_dir = _run(tmp_path)
    zero = tmp_path / "zero.safetensors"
    save_file({"direction": torch.zeros(2, 8)}, str(zero))  # a basis of two rows (issue #501)
    flags = [str(zero) if f == "{zero}" else f for f in flags]
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: pytest.fail("the model was loaded"))

    class OneSet:
        name = "pool_en"
        prompts: ClassVar[list[str]] = ["a prompt"]

    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: OneSet())
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "org/B", "--out", str(tmp_path / "out"),
                     "--batch-size", "1", "--top-k", "1", *flags]) == 1
    event = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "routing"][-1]
    assert event["status"] == "refused" and event["details"]["reason"].startswith(said)
