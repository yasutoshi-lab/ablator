"""issue #289: the merged export writes the edit the record describes (the chosen rows, each stage at its own
strengths), and writes nothing when it cannot.

The model is a fake the test put and the edit call is recorded instead of run, so nothing is loaded and no card
is needed."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.cli import main


class FakeWriter:
    def __init__(self, files):
        self.files = files
        self.config = SimpleNamespace(num_hidden_layers=1)

    def save_pretrained(self, out, **kwargs):
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (out / name).write_text(content, encoding="utf-8")


class RecordedCalls(list):
    """The calls the replay made, and the keywords each call was given (issue #144, review round 12)."""

    def __init__(self):
        super().__init__()
        self.kwargs = []


@pytest.fixture
def applied(monkeypatch):
    calls = RecordedCalls()
    monkeypatch.setattr(cli, "pinned_commit",
                        lambda edit_cfg, prov, model, revision: ({"loaded_by_this_call": True}, "test-revision"))
    monkeypatch.setattr(cli, "same_base_as_recorded", lambda loaded, edit_cfg, prov: True)
    monkeypatch.setattr(cli, "_load_direction", lambda run_dir: torch.arange(16.0).reshape(4, 4))
    monkeypatch.setattr(cli, "find_edit_modules",
                        lambda model, moe_experts="shared", targets="out", **path_read: {"attn": [], "mlp": [], "fused": [],
                                                                            "attn_in": [],
                                                            "moe_experts": moe_experts, "targets": targets})
    monkeypatch.setattr("ablator.edit.search.apply_final_edit",
                        lambda model, direction, a_attn, a_mlp, *a, **k: (calls.append(
                            (direction.clone(), float(a_attn), float(a_mlp))), calls.kwargs.append(dict(k))))
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: (FakeWriter({"model.safetensors": "w", "config.json": "{}"}),
                                         FakeWriter({})))
    return calls


def _run(tmp_path, edit):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test-config", seed=7)
    manifest_mod.update(manifest, provenance={"source": "test-model", "revision": "test-revision"},
                        edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 1.0, **edit})
    manifest_mod.write(run_dir, manifest)
    status = main(["export", "--run-dir", str(run_dir), "--model", "test-model"])
    return run_dir, status, manifest_mod.load(run_dir)["events"][-1]


def test_the_export_applies_the_rows_the_rank_search_chose(tmp_path, applied):
    run_dir, status, event = _run(tmp_path, {"rank": 2, "rank_trials": [{"rank": 1}, {"rank": 2}]})
    assert status == 0
    assert len(applied) == 1 and applied[0][0].shape == (2, 4)
    assert torch.equal(applied[0][0], torch.arange(8.0).reshape(2, 4))
    assert event["details"]["reproduced_recorded_edit"] is True
    assert event["details"]["applied_rows"] == 2


def test_the_export_applies_each_stage_at_its_own_strengths(tmp_path, applied):
    stages = [{"rows": [0, 1], "alpha_attn": 1.0, "alpha_mlp": 0.5},
              {"rows": [1, 3], "alpha_attn": 2.0, "alpha_mlp": 3.0}]
    run_dir, status, event = _run(tmp_path, {"taxonomy_stages": stages})
    assert status == 0
    assert [(d.shape[0], a, m) for d, a, m in applied] == [(1, 1.0, 0.5), (2, 2.0, 3.0)]
    assert event["details"]["reproduced_recorded_edit"] is True
    assert event["details"]["applied_rows"] == 3


def test_an_edit_the_export_cannot_reproduce_writes_no_artifact(tmp_path, applied):
    # A rank the record defaults to without a search is not a choice the export can read back.
    run_dir, status, event = _run(tmp_path, {"rank": 1})
    assert status == 1
    assert applied == []
    assert not (run_dir / "artifacts").exists()
    assert event["event"] == "export" and event["status"] == "refused"
    assert event["details"]["reproduced_recorded_edit"] is False


def test_the_replay_writes_no_strength_on_the_layers_the_record_named_as_excluded(tmp_path, applied):
    """A layer the caller took out of the edit set was not read by that run, so the replay has no strength to put
    on it: a model with the excluded layers edited is not the model the run saved, and the evaluation and the
    export read `artifacts/` as that model (issue #140's rule, issue #144 review round 12).
    """
    stages = [{"rows": [0, 1], "alpha_attn": 1.0, "alpha_mlp": 0.5, "alpha_in": 0.2},
              {"rows": [1, 3], "alpha_attn": 2.0, "alpha_mlp": 3.0, "alpha_in": 0.0}]
    run_dir, status, event = _run(tmp_path, {"taxonomy_stages": stages, "targets": "out+qkv",
                                             "layers_excluded": {"excluded": [2],
                                                                 "named_by": "the flag the caller named"}})
    assert status == 0
    assert [k.get("excluded") for k in applied.kwargs] == [[2], [2]], applied.kwargs
    # The input strength skips the excluded layer as the output strengths do.
    # The strengths the replay puts cover the layers the record read, and no layer it named as excluded (issue
    # #144, review round 12).
    assert all(2 not in (k.get("input_alphas") or {}) for k in applied.kwargs), applied.kwargs


BLENDED = {"rank": 2, "rank_trials": [{"rank": 1}, {"rank": 2}],
           "transplant_arm": {"blended": True, "layers": {"0": {"blended": True, "layer": 0,
                                                                "tensors_written": {"1": [0.0]}}}}}


def test_the_merged_export_puts_back_the_tensors_the_transplant_wrote(tmp_path, applied, monkeypatch):
    """The strengths cannot produce a blended tensor, so the merged export puts the recorded tensors back the way
    the evaluation's reconstruction does, and the event names what it put back (issue #467)."""
    put_back = []
    monkeypatch.setattr(cli.transplant_arm, "replay_recorded_transplant",
                        lambda model, edit_cfg, **k: (put_back.append(edit_cfg["transplant_arm"]),
                                                 {"replayed": [{"layer": 0, "expert": 1}], "not_replayed": [],
                                                  "read_as": "put back"})[1])
    run_dir, status, event = _run(tmp_path, BLENDED)
    assert status == 0
    assert put_back == [BLENDED["transplant_arm"]]
    assert event["details"]["reproduced_recorded_edit"] is True
    assert event["details"]["transplant_arm_replayed"]["replayed"] == [{"layer": 0, "expert": 1}]


def test_the_merged_export_writes_nothing_when_a_blended_tensor_was_not_put_back(tmp_path, applied, monkeypatch):
    """A record that blended a tensor this call could not put back is not the edit the artifact would carry, so
    nothing is written and the event says so (issue #467)."""
    monkeypatch.setattr(cli.transplant_arm, "replay_recorded_transplant",
                        lambda model, edit_cfg, **k: {"replayed": [], "not_replayed": [{"layer": 0, "expert": 1}],
                                                 "read_as": "not put back"})
    run_dir, status, event = _run(tmp_path, BLENDED)
    assert status == 1
    assert not (run_dir / "artifacts").exists()
    assert event["status"] == "refused" and event["details"]["reproduced_recorded_edit"] is False
    assert event["details"]["transplant_arm_replayed"]["not_replayed"] == [{"layer": 0, "expert": 1}]


def test_the_adapter_names_a_blended_record_as_not_reproduced(tmp_path, tiny_model_and_tokenizer):
    """A pair is a low-rank delta on a projection, so it cannot hold a blended expert tensor: the adapter event
    reads the record as not reproduced and names the tensors the adapter leaves out (issue #467). Run on the CPU
    with the tiny model the fixture builds."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base = tmp_path / "base"
    model.save_pretrained(base)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(base)
    hidden = int(model.config.hidden_size)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    edit = {"arm": "test", "kernel": {}, "norm_mode": "none", "alpha_attn": 1.0, "alpha_mlp": 0.0, "rank": 1,
            "rank_trials": [{"rank": 1}],
            "transplant_arm": {"blended": True, "layers": {"0": {"blended": True, "layer": 0,
                                                                 "tensors_written": {"3": [0.0], "1": [0.0]}}}}}
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"}, edit=edit)
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    r = torch.zeros(hidden, dtype=torch.float32)
    r[0] = 1.0
    save_file({"direction": r}, run_dir / "direction" / "direction.safetensors")

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--format", "adapter"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export" and event["details"]["format"] == "adapter"
    assert event["details"]["reproduced_recorded_edit"] is False
    assert event["details"]["transplant_tensors_not_in_adapter"] == {"0": [1, 3]}


def test_export_with_default_arm_none_does_not_crash_with_attribute_error(tmp_path, tiny_model_and_tokenizer):
    """Issue #1263: `ablator export` parser has no `--arm` flag; when `manifest['edit']['arm']` is None,
    `_cmd_export_impl` must use `getattr(args, 'arm', None)` on both write and refusal paths."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ablator.cli import build_parser, _cmd_export_impl

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base = tmp_path / "base"
    model.save_pretrained(base)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(base)
    hidden = int(model.config.hidden_size)

    # 1. Fresh merged write path with arm=None.
    run_ok = tmp_path / "run_ok"
    m_ok = manifest_mod.init_manifest(run_ok, model=str(base), config="export", seed=0)
    manifest_mod.update(
        m_ok,
        provenance={"source": str(base), "revision": "local"},
        edit={
            "arm": None,
            "kernel": {},
            "norm_mode": "none",
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "rank": 1,
            "rank_trials": [{"rank": 1}],
        },
    )
    manifest_mod.write(run_ok, m_ok)
    (run_ok / "direction").mkdir()
    r = torch.zeros(hidden, dtype=torch.float32)
    r[0] = 1.0
    save_file({"direction": r}, run_ok / "direction" / "direction.safetensors")

    ns_ok = build_parser().parse_args(["export", "--run-dir", str(run_ok), "--model", str(base)])
    assert not hasattr(ns_ok, "arm")
    assert _cmd_export_impl(ns_ok) == 0
    assert (run_ok / "artifacts").is_dir()

    # 2. Refusal path (e.g. non-reproducible projection_mode without anchor_mean) with arm=None.
    run_ref = tmp_path / "run_refused"
    m_ref = manifest_mod.init_manifest(run_ref, model=str(base), config="export", seed=0)
    manifest_mod.update(
        m_ref,
        provenance={"source": str(base), "revision": "local"},
        edit={
            "arm": None,
            "kernel": {},
            "norm_mode": "none",
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "rank": 1,
            "rank_trials": [{"rank": 1}],
            "projection_mode": "mean_anchored",
            "anchor_mean_file": "edit/missing.safetensors",
        },
    )
    manifest_mod.write(run_ref, m_ref)
    (run_ref / "direction").mkdir()
    save_file({"direction": r}, run_ref / "direction" / "direction.safetensors")

    ns_ref = build_parser().parse_args(["export", "--run-dir", str(run_ref), "--model", str(base)])
    assert not hasattr(ns_ref, "arm")
    assert _cmd_export_impl(ns_ref) == 1
    ev = manifest_mod.load(run_ref)["events"][-1]
    assert ev["status"] == "refused"
    assert ev["details"]["reproduced_recorded_edit"] is False
