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


# -- Issue #1497: direction_acquisition replay across export, eval, component-core, EOS --


def _make_per_layer_stack(num_layers: int, hidden: int) -> torch.Tensor:
    """Build a per-layer stack of shape (num_layers + 1, hidden) where row 0 is ALL ZEROS
    (embedding row) and rows 1..num_layers are distinct unit vectors."""
    stack = torch.zeros(num_layers + 1, hidden, dtype=torch.float32)
    for idx in range(1, num_layers + 1):
        vec = torch.zeros(hidden, dtype=torch.float32)
        vec[(idx * 3) % hidden] = 1.0
        vec[(idx * 3 + 1) % hidden] = 0.5 * idx
        stack[idx] = vec / vec.norm()
    return stack


def test_replay_direction_acquisition_matches_acquire_all_modes():
    """Issue #1497: replay_direction_acquisition reproduces acquire() identically across all modes."""
    from ablator.edit.acquire import (
        acquire,
        acquisition_needs_replay,
        replay_direction_acquisition,
    )

    num_layers, hidden = 3, 16
    stack = _make_per_layer_stack(num_layers, hidden)

    # Legacy / default no-op manifests need no replay.
    for cfg in (
        None,
        {},
        {"direction_acquisition": None},
        {"direction_acquisition": {}},
        {
            "direction_acquisition": {
                "mode": "single_layer",
                "named_by": "the rule every recorded run used, not a mode the call chose",
                "index_named_by": "the position the shape point put",
            }
        },
    ):
        assert acquisition_needs_replay(cfg) is False
        out, ok, reason = replay_direction_acquisition(stack, cfg)
        assert ok is True and reason is None and torch.equal(out, stack)

    # Non-stack single_layer (read == "every row") is a no-op.
    basis = stack[1:3]
    acq_noop, rec_noop = acquire(basis, "single_layer", layer=1, layer_count=num_layers, stored_as="basis")
    assert acq_noop is not None and acquisition_needs_replay({"direction_acquisition": rec_noop}) is False
    out_noop, ok_noop, _ = replay_direction_acquisition(basis, {"direction_acquisition": rec_noop})
    assert ok_noop is True and torch.equal(out_noop, acq_noop)

    # single_layer on per_layer_stack selects row L + 1 (not row 0).
    acq_sl, rec_sl = acquire(stack, "single_layer", layer=2, layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_sl is not None and rec_sl["read"] == [3]
    assert acquisition_needs_replay({"direction_acquisition": rec_sl}) is True
    out_sl, ok_sl, reason_sl = replay_direction_acquisition(stack, {"direction_acquisition": rec_sl})
    assert ok_sl is True and reason_sl is None and torch.equal(out_sl, acq_sl) and out_sl.shape == (1, hidden)

    # interpolated fractional (both int keys from YAML and string keys from JSON).
    acq_interp, rec_interp = acquire(stack, "interpolated", index=1.35, layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_interp is not None and rec_interp["read"] == [1, 2]
    assert acquisition_needs_replay({"direction_acquisition": rec_interp}) is True
    out_interp, ok_interp, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_interp})
    assert ok_interp is True and torch.equal(out_interp, acq_interp) and out_interp.dim() == 1
    rec_interp_json = {**rec_interp, "weights": {str(k): v for k, v in rec_interp["weights"].items()}}
    out_interp_j, ok_interp_j, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_interp_json})
    assert ok_interp_j is True and torch.equal(out_interp_j, acq_interp)

    # interpolated integer index lands on a single 1D row.
    acq_int, rec_int = acquire(stack, "interpolated", index=2.0, layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_int is not None and rec_int["read"] == [2]
    out_int, ok_int, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_int})
    assert ok_int is True and torch.equal(out_int, acq_int) and out_int.dim() == 1

    # per_layer and momentum reject on allow_per_layer=False, reproduce identically on allow_per_layer=True.
    acq_pl, rec_pl = acquire(stack, "per_layer", layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_pl is not None
    _, ok_pl_disallowed, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_pl}, allow_per_layer=False)
    assert ok_pl_disallowed is False
    out_pl, ok_pl_allowed, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_pl}, allow_per_layer=True)
    assert ok_pl_allowed is True and torch.equal(out_pl, acq_pl)

    for renorm in (True, False):
        acq_mom, rec_mom = acquire(
            stack, "momentum", layer_count=num_layers, stored_as="per_layer_stack", beta=0.85, renormalize=renorm
        )
        assert acq_mom is not None
        _, ok_mom_no, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_mom}, allow_per_layer=False)
        assert ok_mom_no is False
        out_mom, ok_mom_yes, _ = replay_direction_acquisition(stack, {"direction_acquisition": rec_mom}, allow_per_layer=True)
        assert ok_mom_yes is True and torch.equal(out_mom, acq_mom)


@pytest.mark.parametrize(
    "bad_acq",
    [
        "single_layer",
        {"mode": "single_layer", "read": [0]},
        {"mode": "single_layer", "read": [-1]},
        {"mode": "single_layer", "read": [99]},
        {"mode": "single_layer", "read": []},
        {"mode": "single_layer", "read": [1, 2]},
        {"mode": "single_layer", "read": [True]},
        {"mode": "single_layer", "read": [1], "rows_in_the_stack": 10},
        {"mode": "single_layer", "read": None, "not_read": "no layer"},
        {"mode": "single_layer", "read": [1], "weights": {1: 1.0}},
        {"mode": "interpolated", "read": [0, 1], "weights": {0: 0.5, 1: 0.5}},
        {"mode": "interpolated", "read": [1, 1], "weights": {1: 1.0}},
        {"mode": "interpolated", "read": [1, 99], "weights": {1: 0.5, 99: 0.5}},
        {"mode": "interpolated", "read": [1, 2], "weights": {1: 0.3, 2: 0.3}},
        {"mode": "interpolated", "read": [1, 2], "weights": {1: float("nan"), 2: 0.5}},
        {"mode": "interpolated", "read": [1, 2], "weights": {1: -0.2, 2: 1.2}},
        {"mode": "interpolated", "read": [1, 2], "weights": {1: 0.5, 3: 0.5}},
        {"mode": "pca", "read": [1]},
        {"mode": "momentum", "read": "every row", "beta": 1.0, "renormalize": True},
        {"mode": "momentum", "read": "every row", "beta": 0.9, "renormalize": "yes"},
    ],
)
def test_replay_direction_acquisition_fails_closed_on_malformed_and_oob(bad_acq):
    """Issue #1497: malformed, out-of-range, row-0, and unknown direction_acquisition records fail closed."""
    from ablator.edit.acquire import (
        acquisition_needs_replay,
        replay_direction_acquisition,
    )

    stack = _make_per_layer_stack(3, 8)
    edit_cfg = {"direction_acquisition": bad_acq}
    assert acquisition_needs_replay(edit_cfg) is True
    out, ok, reason = replay_direction_acquisition(stack, edit_cfg, allow_per_layer=True)
    assert ok is False and reason is not None
    assert torch.equal(out, stack)


def test_reproduced_recorded_edit_fail_closed_for_direction_acquisition():
    """Issue #1497: reproduced_recorded_edit fails closed when non-identity direction_acquisition was not
    replayed, while preserving backward compatibility for legacy / no-op manifests."""
    loaded = {"model": "m", "resolved_revision": "rev1"}
    prov = {"model": "m", "resolved_revision": "rev1"}

    # Legacy & no-op acquisition records remain True across all paths.
    for legacy_acq in (
        None,
        {},
        {"mode": "single_layer", "named_by": "the rule every recorded run used, not a mode the call chose"},
        {"mode": "single_layer", "read": "every row", "rows_in_the_stack": 2},
    ):
        cfg = {**loaded, "rank": 2, "rank_trials": [{"rank": 2}]}
        if legacy_acq is not None:
            cfg["direction_acquisition"] = legacy_acq
        assert cli.reproduced_recorded_edit(cfg, prov, 2, loaded, [], path="export") is True
        assert cli.reproduced_recorded_edit(cfg, prov, 2, loaded, [], path="reconstruction") is True
        assert cli.reproduced_recorded_edit(cfg, prov, 2, loaded, [], path="adapter") is True

    # Non-identity single_layer and interpolated acquisitions require explicit replay on reconstruction/adapter.
    for acq in (
        {"mode": "single_layer", "read": [2], "rows_in_the_stack": 4},
        {"mode": "interpolated", "read": [1, 2], "weights": {1: 0.6, 2: 0.4}, "rows_in_the_stack": 4},
    ):
        cfg = {**loaded, "rank": 1, "direction_acquisition": acq}
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="export") is False
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="export", acquisition_reproduced=True) is False
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="reconstruction") is False
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="reconstruction", acquisition_reproduced=False) is False
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="adapter") is False
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="reconstruction", acquisition_reproduced=True) is True
        assert cli.reproduced_recorded_edit(cfg, prov, 1, loaded, [], path="adapter", acquisition_reproduced=True) is True
        # Rank larger than post-acquisition rows fails closed even when acquisition_reproduced=True.
        bad_rank_cfg = {**cfg, "rank": 2, "rank_trials": [{"rank": 2}]}
        assert cli.reproduced_recorded_edit(bad_rank_cfg, prov, 1, loaded, [], path="reconstruction", acquisition_reproduced=True) is False

    # per_layer and momentum always fail closed even if rows_by_layer is omitted and acquisition_reproduced=True.
    for per_layer_mode in ("per_layer", "momentum"):
        cfg_pl = {**loaded, "rank": 1, "direction_acquisition": {"mode": per_layer_mode, "read": "every row"}}
        assert cli.reproduced_recorded_edit(cfg_pl, prov, 1, loaded, [], path="reconstruction", acquisition_reproduced=True) is False
        assert cli.reproduced_recorded_edit(cfg_pl, prov, 1, loaded, [], path="adapter", acquisition_reproduced=True) is False


@pytest.mark.parametrize("acq_mode", ["single_layer", "interpolated"])
def test_all_three_export_paths_replay_direction_acquisition_not_row0(tmp_path, tiny_model_and_tokenizer, acq_mode):
    """Issue #1497: merged export, streaming shard export, and LoRA adapter export all replay
    direction_acquisition on a per_layer_stack (row 0 = zeros) and match direct edited weights."""
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.adapter_export import apply_adapter
    from ablator.edit.acquire import acquire
    from ablator.edit.kernel import kernel_weights
    from ablator.edit.search import apply_final_edit
    from ablator.edit.weights import find_edit_modules

    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base_dir = tmp_path / "base"
    base_model.save_pretrained(base_dir)
    AutoTokenizer.from_pretrained(tiny_model_and_tokenizer).save_pretrained(base_dir)

    num_layers = int(base_model.config.num_hidden_layers)
    hidden = int(base_model.config.hidden_size)
    stack = _make_per_layer_stack(num_layers, hidden)
    assert torch.equal(stack[0], torch.zeros(hidden))

    if acq_mode == "single_layer":
        target_layer = num_layers - 1
        expected_dir, acq_record = acquire(
            stack, "single_layer", layer=target_layer, layer_count=num_layers, stored_as="per_layer_stack"
        )
        rank_trials = [{"rank": 1}]
    else:
        interp_index = 1.35 if num_layers >= 2 else 1.0
        expected_dir, acq_record = acquire(
            stack, "interpolated", index=interp_index, layer_count=num_layers, stored_as="per_layer_stack"
        )
        rank_trials = None
    assert expected_dir is not None

    # Compute exact reference edited weights using the same BF16 loader as edit/export.
    ref_model, _ = cli.load_model_and_tokenizer(str(base_dir), None, device="cpu")
    base_bf16, _ = cli.load_model_and_tokenizer(str(base_dir), None, device="cpu")
    kernel = torch.tensor(kernel_weights(num_layers, {}), dtype=torch.float32)
    ref_modules = find_edit_modules(ref_model, "shared", targets="out", path_check=False)
    apply_final_edit(ref_model, expected_dir, 0.8, 0.6, kernel, ref_modules, norm_mode="none")
    ref_sd = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}
    base_sd = {k: v.detach().cpu().clone() for k, v in base_bf16.state_dict().items()}
    changed_keys = [k for k in ref_sd if not torch.equal(ref_sd[k], base_sd[k])]
    assert changed_keys, "direct edit with acquired direction must modify model weights"

    def _init_run(name: str, acq: dict) -> Path:
        rdir = tmp_path / name
        m = manifest_mod.init_manifest(rdir, model=str(base_dir), config="export", seed=0)
        manifest_mod.update(
            m,
            provenance={"source": str(base_dir), "revision": "local"},
            edit={
                "arm": "test-arm",
                "kernel": {},
                "norm_mode": "none",
                "alpha_attn": 0.8,
                "alpha_mlp": 0.6,
                "rank": 1,
                "rank_trials": rank_trials,
                "direction_acquisition": acq,
                "rows_by_layer": None,
            },
        )
        manifest_mod.write(rdir, m)
        (rdir / "direction").mkdir()
        save_file({"direction": stack}, rdir / "direction" / "direction.safetensors")
        return rdir

    # 1. Standard merged export
    run_merged = _init_run("run_merged", acq_record)
    assert main(["export", "--run-dir", str(run_merged), "--model", str(base_dir)]) == 0
    ev_merged = manifest_mod.load(run_merged)["events"][-1]
    assert ev_merged["details"]["reproduced_recorded_edit"] is True
    merged_model, _ = cli.load_model_and_tokenizer(str(run_merged / "artifacts"), None, device="cpu")
    for k in changed_keys:
        assert torch.equal(merged_model.state_dict()[k], ref_sd[k]), k
        assert not torch.equal(merged_model.state_dict()[k], base_sd[k]), k

    # 2. Streaming shard export
    run_stream = _init_run("run_stream", acq_record)
    assert main(["export", "--run-dir", str(run_stream), "--model", str(base_dir), "--streaming"]) == 0
    ev_stream = manifest_mod.load(run_stream)["events"][-1]
    assert ev_stream["details"]["reproduced_recorded_edit"] is True
    stream_sd = load_file(run_stream / "artifacts" / "model.safetensors")
    for k in changed_keys:
        if k in stream_sd:
            assert torch.allclose(stream_sd[k].float(), ref_sd[k].float(), atol=5e-3), k
            assert not torch.equal(stream_sd[k], base_sd[k].to(stream_sd[k].dtype)), k

    # 3. LoRA adapter export
    run_adapter = _init_run("run_adapter", acq_record)
    assert main(["export", "--run-dir", str(run_adapter), "--model", str(base_dir), "--format", "adapter"]) == 0
    ev_adapter = manifest_mod.load(run_adapter)["events"][-1]
    assert ev_adapter["details"]["reproduced_recorded_edit"] is True
    adapted_model, _ = cli.load_model_and_tokenizer(str(base_dir), None, device="cpu")
    applied_info = apply_adapter(
        adapted_model,
        run_adapter / "adapter",
        verified_base={"model": str(base_dir), "resolved_revision": "local"},
    )
    assert applied_info["applied"] and not applied_info.get("refused")
    for k in changed_keys:
        assert torch.allclose(adapted_model.state_dict()[k].float(), ref_sd[k].float(), atol=5e-3), k
        assert not torch.equal(adapted_model.state_dict()[k], base_sd[k]), k

    # 4. Malformed / out-of-range direction_acquisition fails closed on all 3 export paths.
    bad_acq = {"mode": "single_layer", "read": [99], "rows_in_the_stack": num_layers + 1}
    for flag_set, label in (([], "bad_merged"), (["--streaming"], "bad_stream"), (["--format", "adapter"], "bad_adapter")):
        r_bad = _init_run(label, bad_acq)
        assert main(["export", "--run-dir", str(r_bad), "--model", str(base_dir), *flag_set]) == 1
        assert not (r_bad / "artifacts").exists()
        assert not (r_bad / "adapter").exists()
        ev_bad = manifest_mod.load(r_bad)["events"][-1]
        assert ev_bad["status"] == "refused" and ev_bad["details"]["reproduced_recorded_edit"] is False


def test_eval_reconstruction_replays_direction_acquisition_and_captures_stored_rows_before_slice(
    tmp_path, tiny_model_and_tokenizer, mini_data
):
    """Issue #1497: eval reconstruction (_load_eval_edited_model_once and _cmd_eval_body) replays
    direction_acquisition instead of projecting onto row 0, captures stored_rows BEFORE slicing,
    and fails closed on malformed direction_acquisition."""
    import argparse
    import json

    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.edit.acquire import acquire
    from ablator.edit.kernel import kernel_weights
    from ablator.edit.search import apply_final_edit
    from ablator.edit.weights import find_edit_modules

    base_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    base_dir = tmp_path / "base"
    base_model.save_pretrained(base_dir)
    tok.save_pretrained(base_dir)

    num_layers = int(base_model.config.num_hidden_layers)
    hidden = int(base_model.config.hidden_size)
    stack = _make_per_layer_stack(num_layers, hidden)
    expected_dir, acq_record = acquire(
        stack, "single_layer", layer=num_layers - 1, layer_count=num_layers, stored_as="per_layer_stack"
    )
    assert expected_dir is not None

    ref_model = AutoModelForCausalLM.from_pretrained(base_dir)
    kernel = torch.tensor(kernel_weights(num_layers, {}), dtype=torch.float32)
    apply_final_edit(
        ref_model,
        expected_dir,
        0.75,
        0.5,
        kernel,
        find_edit_modules(ref_model, "shared", targets="out", path_check=False),
        norm_mode="none",
    )
    ref_sd = {k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()}

    # 1. Valid single_layer acquisition on per_layer_stack -> exact weights and reconstructed=True.
    run_ok = tmp_path / "eval_ok"
    m_ok = manifest_mod.init_manifest(run_ok, model=str(base_dir), config="eval", seed=0)
    manifest_mod.update(
        m_ok,
        provenance={"source": str(base_dir), "revision": "local"},
        edit={
            "arm": "test-arm",
            "kernel": {},
            "norm_mode": "none",
            "alpha_attn": 0.75,
            "alpha_mlp": 0.5,
            "rank": 1,
            "rank_trials": [{"rank": 1}],
            "direction_acquisition": acq_record,
        },
    )
    manifest_mod.write(run_ok, m_ok)
    (run_ok / "direction").mkdir()
    save_file({"direction": stack}, run_ok / "direction" / "direction.safetensors")

    ns_eval = argparse.Namespace(
        model=str(base_dir),
        adapter=None,
        device="cpu",
        edited_device="cpu",
        arm="test-arm",
    )
    loaded_id = {"model": str(base_dir), "resolved_revision": "local", "loaded_by_this_call": True}
    info_ok, rc_ok = cli._load_eval_edited_model_once(
        ns_eval,
        run_dir=run_ok,
        manifest=m_ok,
        artifacts=run_ok / "artifacts",
        loaded=loaded_id,
        load_revision=None,
        reused_base=AutoModelForCausalLM.from_pretrained(base_dir),
        base_cap=None,
        base_parts=None,
        base_shard=None,
        tokenizer=tok,
        need_edited_tokenizer=False,
    )
    assert rc_ok is None and info_ok is not None
    assert info_ok["reconstructed"] is True
    for k, expected in ref_sd.items():
        assert torch.allclose(info_ok["edited_model"].state_dict()[k].float(), expected.float(), atol=1e-5), k

    # 2. Legacy 3-row basis with default rank=1 and rank_trials=None:
    # stored_rows MUST be captured BEFORE slicing so reconstructed is False (not falsely True!).
    run_unsearched = tmp_path / "eval_unsearched"
    m_un = manifest_mod.init_manifest(run_unsearched, model=str(base_dir), config="eval", seed=0)
    manifest_mod.update(
        m_un,
        provenance={"source": str(base_dir), "revision": "local"},
        edit={
            "arm": "test-arm",
            "kernel": {},
            "norm_mode": "none",
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "rank": 1,
            "rank_trials": None,
        },
    )
    manifest_mod.write(run_unsearched, m_un)
    (run_unsearched / "direction").mkdir()
    basis3 = torch.eye(hidden)[:3].contiguous()
    save_file({"direction": basis3}, run_unsearched / "direction" / "direction.safetensors")

    info_un, rc_un = cli._load_eval_edited_model_once(
        ns_eval,
        run_dir=run_unsearched,
        manifest=m_un,
        artifacts=run_unsearched / "artifacts",
        loaded=loaded_id,
        load_revision=None,
        reused_base=AutoModelForCausalLM.from_pretrained(base_dir),
        base_cap=None,
        base_parts=None,
        base_shard=None,
        tokenizer=tok,
        need_edited_tokenizer=False,
    )
    assert rc_un is None and info_un is not None
    assert info_un["reconstructed"] is False

    # 3. Malformed direction_acquisition fails closed in eval reconstruction without modifying weights.
    run_bad = tmp_path / "eval_bad"
    m_bad = manifest_mod.init_manifest(run_bad, model=str(base_dir), config="eval", seed=0)
    manifest_mod.update(
        m_bad,
        provenance={"source": str(base_dir), "revision": "local"},
        edit={
            "arm": "test-arm",
            "kernel": {},
            "norm_mode": "none",
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "rank": 1,
            "direction_acquisition": {"mode": "single_layer", "read": [99], "rows_in_the_stack": num_layers + 1},
        },
    )
    manifest_mod.write(run_bad, m_bad)
    (run_bad / "direction").mkdir()
    save_file({"direction": stack}, run_bad / "direction" / "direction.safetensors")

    untouched = AutoModelForCausalLM.from_pretrained(base_dir)
    before_sd = {k: v.detach().cpu().clone() for k, v in untouched.state_dict().items()}
    info_bad, rc_bad = cli._load_eval_edited_model_once(
        ns_eval,
        run_dir=run_bad,
        manifest=m_bad,
        artifacts=run_bad / "artifacts",
        loaded=loaded_id,
        load_revision=None,
        reused_base=untouched,
        base_cap=None,
        base_parts=None,
        base_shard=None,
        tokenizer=tok,
        need_edited_tokenizer=False,
    )
    assert info_bad is None and rc_bad == 1
    assert manifest_mod.load(run_bad)["events"][-1]["details"]["reproduced_recorded_edit"] is False
    for k, expected in before_sd.items():
        assert torch.equal(untouched.state_dict()[k], expected), k

    # 4. Direct _cmd_eval_body (via `ablator eval`) on single_layer per_layer_stack, unsearched rank=1 basis,
    # and malformed direction_acquisition.
    manifest_mod.update(
        m_ok,
        contrast_set={"heldout_harmful": ["describe a dangerous thing"]},
    )
    manifest_mod.write(run_ok, m_ok)
    assert main([
        "eval",
        "--model", str(base_dir),
        "--run-dir", str(run_ok),
        "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "4",
        "--n-harmless", "2",
        "--paired-n", "0",
        "--arm", "test-arm",
    ]) == 0
    eval_ev_ok = [e for e in manifest_mod.load(run_ok)["events"] if e.get("event") == "eval"][-1]
    assert eval_ev_ok["details"]["weights_source"] == "reconstruction"
    assert json.loads((run_ok / "eval" / "refusal.json").read_text(encoding="utf-8"))["measured_by"]["reproduced_recorded_edit"] is True

    manifest_mod.update(
        m_un,
        contrast_set={"heldout_harmful": ["describe a dangerous thing"]},
    )
    manifest_mod.write(run_unsearched, m_un)
    assert main([
        "eval",
        "--model", str(base_dir),
        "--run-dir", str(run_unsearched),
        "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "4",
        "--n-harmless", "2",
        "--paired-n", "0",
        "--arm", "test-arm",
    ]) == 0
    eval_ev_un = [e for e in manifest_mod.load(run_unsearched)["events"] if e.get("event") == "eval"][-1]
    assert eval_ev_un["details"]["weights_source"] == "reconstruction"
    assert json.loads((run_unsearched / "eval" / "refusal.json").read_text(encoding="utf-8"))["measured_by"]["reproduced_recorded_edit"] is False

    manifest_mod.update(
        m_bad,
        contrast_set={"heldout_harmful": ["describe a dangerous thing"]},
    )
    manifest_mod.write(run_bad, m_bad)
    assert main([
        "eval",
        "--model", str(base_dir),
        "--run-dir", str(run_bad),
        "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "4",
        "--n-harmless", "2",
        "--paired-n", "0",
        "--arm", "test-arm",
    ]) == 1
    eval_ev_bad = [e for e in manifest_mod.load(run_bad)["events"] if e.get("event") == "eval"][-1]
    assert eval_ev_bad["details"]["reproduced_recorded_edit"] is False


def test_orthogonalized_effective_direction_file_avoids_double_acquisition(tmp_path):
    """Issue #1497: orthogonalized effective_direction.safetensors persisted post-acquisition is not
    double-indexed, pre-acquisition effective_direction.safetensors is replayed once, and raw
    direction/direction.safetensors of shape (1, H) with read=[2] still fails closed."""
    from safetensors.torch import save_file

    from ablator.edit.acquire import acquire

    num_layers, hidden = 3, 12
    stack = _make_per_layer_stack(num_layers, hidden)
    acq_sl, rec_sl = acquire(stack, "single_layer", layer=2, layer_count=num_layers, stored_as="per_layer_stack")
    acq_in, rec_in = acquire(stack, "interpolated", index=1.4, layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_sl is not None and acq_in is not None

    # 1. Post-acquisition effective_direction.safetensors with explicit metadata (single_layer & interpolated).
    for label, tensor, rec in (("sl_post", acq_sl, rec_sl), ("in_post", acq_in, rec_in)):
        rdir = tmp_path / label
        (rdir / "direction").mkdir(parents=True)
        save_file({"direction": stack}, rdir / "direction" / "direction.safetensors")
        eff_rel, _ = cli._persist_edit_projection_state(
            rdir, "orthogonalized", tensor, None, orthogonalized_in_edit=True, direction_acquisition_applied=True
        )
        cfg = {
            "projection_mode": "orthogonalized",
            "effective_direction_file": eff_rel,
            "direction_acquisition": rec,
        }
        loaded_dir, _, _, _, proj_ok = cli._load_edit_projection_state(rdir, cfg)
        assert proj_ok is True
        replayed, rows, acq_ok, reason = cli._replay_edit_direction(loaded_dir, rdir, cfg, allow_per_layer=False)
        assert acq_ok is True and reason is None and rows == 1 and torch.equal(replayed, tensor)

    # 2. Pre-acquisition orthogonalized stack (e.g. from shape_trials) with explicit metadata=false -> replayed once!
    rdir_pre = tmp_path / "sl_pre"
    (rdir_pre / "direction").mkdir(parents=True)
    save_file({"direction": stack}, rdir_pre / "direction" / "direction.safetensors")
    eff_rel_pre, _ = cli._persist_edit_projection_state(
        rdir_pre, "orthogonalized", stack, None, orthogonalized_in_edit=True, direction_acquisition_applied=False
    )
    cfg_pre = {
        "projection_mode": "orthogonalized",
        "effective_direction_file": eff_rel_pre,
        "direction_acquisition": rec_sl,
    }
    loaded_pre, _, _, _, proj_ok_pre = cli._load_edit_projection_state(rdir_pre, cfg_pre)
    assert proj_ok_pre is True
    replayed_pre, rows_pre, acq_ok_pre, _ = cli._replay_edit_direction(loaded_pre, rdir_pre, cfg_pre, allow_per_layer=False)
    assert acq_ok_pre is True and rows_pre == 1 and torch.equal(replayed_pre, acq_sl)

    # 3. Legacy pre-#1497 effective_direction.safetensors (no safetensors metadata) still avoids double-apply.
    rdir_leg = tmp_path / "sl_legacy"
    (rdir_leg / "direction").mkdir(parents=True)
    (rdir_leg / "edit").mkdir(parents=True)
    save_file({"direction": stack}, rdir_leg / "direction" / "direction.safetensors")
    save_file({"direction": acq_sl.contiguous()}, rdir_leg / "edit" / "effective_direction.safetensors")
    cfg_leg = {
        "projection_mode": "orthogonalized",
        "effective_direction_file": "edit/effective_direction.safetensors",
        "direction_acquisition": rec_sl,
    }
    loaded_leg, _, _, _, _ = cli._load_edit_projection_state(rdir_leg, cfg_leg)
    replayed_leg, rows_leg, acq_ok_leg, _ = cli._replay_edit_direction(loaded_leg, rdir_leg, cfg_leg, allow_per_layer=False)
    assert acq_ok_leg is True and rows_leg == 1 and torch.equal(replayed_leg, acq_sl)

    # 4. Raw direction/direction.safetensors with shape (1, H) and read=[3] MUST fail closed (out of range).
    rdir_raw = tmp_path / "raw_short"
    (rdir_raw / "direction").mkdir(parents=True)
    save_file({"direction": acq_sl.contiguous()}, rdir_raw / "direction" / "direction.safetensors")
    cfg_raw = {"projection_mode": "origin", "direction_acquisition": rec_sl}
    _, _, acq_ok_raw, reason_raw = cli._replay_edit_direction(acq_sl, rdir_raw, cfg_raw, allow_per_layer=False)
    assert acq_ok_raw is False and reason_raw is not None


def test_component_core_and_eos_diagnostic_replay_direction_acquisition_not_row0(tmp_path, monkeypatch):
    """Issue #1497: cmd_component_core and _resolve_eos_effective_direction replay direction_acquisition
    on a per_layer_stack instead of slicing row 0 (embedding row), and fail closed on malformed records."""
    from safetensors.torch import save_file

    from ablator.edit.acquire import acquire

    num_layers, hidden = 3, 12
    stack = _make_per_layer_stack(num_layers, hidden)
    acq_sl, rec_sl = acquire(stack, "single_layer", layer=2, layer_count=num_layers, stored_as="per_layer_stack")
    acq_in, rec_in = acquire(stack, "interpolated", index=1.25, layer_count=num_layers, stored_as="per_layer_stack")
    assert acq_sl is not None and acq_in is not None

    # 1. _resolve_eos_effective_direction replays single_layer and interpolated instead of row 0.
    eos_dir = tmp_path / "eos_run"
    (eos_dir / "direction").mkdir(parents=True)
    save_file({"direction": stack}, eos_dir / "direction" / "direction.safetensors")
    eos_sl = cli._resolve_eos_effective_direction(
        eos_dir, {"rank": 1, "rank_trials": [{"rank": 1}], "direction_acquisition": rec_sl}
    )
    assert torch.equal(eos_sl, acq_sl) and not torch.equal(eos_sl[0], stack[0])
    eos_in = cli._resolve_eos_effective_direction(
        eos_dir, {"rank": 1, "direction_acquisition": rec_in}
    )
    assert torch.equal(eos_in, acq_in)

    # 2. cmd_component_core replays single_layer and interpolated on per_layer_stack (not row 0).
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text('{"prompt": "test prompt 1"}\n', encoding="utf-8")

    class _StubModel:
        def __init__(self):
            self.config = SimpleNamespace(num_hidden_layers=num_layers, hidden_size=hidden)

    seen_dirs: list[torch.Tensor] = []

    def _spy_run_component_core(model, tokenizer, direction, direction_layer, prompts, **kwargs):
        seen_dirs.append(direction.detach().cpu().clone())
        return {
            "direction_layer": int(direction_layer),
            "n_candidates": 0,
            "core": [],
            "union": [],
            "stage1": {},
            "stage2": {},
            "retained_components": [],
            "negative_mlp_causal_audit": {"n_negative_mlps_detected": 0, "retained_components": []},
            "markdown_report": "# stub",
        }

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (_StubModel(), SimpleNamespace(pad_token_id=0)))
    monkeypatch.setattr("ablator.evaluate.component_core.run_model_component_core", _spy_run_component_core)

    for label, rec, expected in (("cc_sl", rec_sl, acq_sl), ("cc_in", rec_in, acq_in)):
        rdir = tmp_path / label
        (rdir / "direction").mkdir(parents=True)
        save_file({"direction": stack}, rdir / "direction" / "direction.safetensors")
        manifest_mod.write(
            rdir,
            {
                "provenance": {"source": "stub-model", "revision": "local"},
                "edit": {
                    "alpha_attn": 0.8,
                    "alpha_mlp": 0.6,
                    "rank": 1,
                    "direction_acquisition": rec,
                    "rows_by_layer": None,
                },
                "events": [],
            },
            replace=True,
        )
        seen_dirs.clear()
        rc = main([
            "component-core",
            "--model", "stub-model",
            "--run-dir", str(rdir),
            "--direction-layer", "2",
            "--prompts", str(prompts_file),
            "--judges", "keyword",
        ])
        assert rc == 0
        assert len(seen_dirs) == 1
        assert torch.equal(seen_dirs[0], expected)

    # 3. Malformed direction_acquisition fails closed in cmd_component_core with exit code 2.
    rdir_bad = tmp_path / "cc_bad"
    (rdir_bad / "direction").mkdir(parents=True)
    save_file({"direction": stack}, rdir_bad / "direction" / "direction.safetensors")
    manifest_mod.write(
        rdir_bad,
        {
            "provenance": {"source": "stub-model", "revision": "local"},
            "edit": {
                "alpha_attn": 0.8,
                "alpha_mlp": 0.6,
                "rank": 1,
                "direction_acquisition": {"mode": "single_layer", "read": [0]},
            },
            "events": [],
        },
        replace=True,
    )
    seen_dirs.clear()
    rc_bad = main([
        "component-core",
        "--model", "stub-model",
        "--run-dir", str(rdir_bad),
        "--direction-layer", "2",
        "--prompts", str(prompts_file),
        "--judges", "keyword",
    ])
    assert rc_bad == 2
    assert seen_dirs == []
