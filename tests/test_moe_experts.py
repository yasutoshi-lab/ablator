"""Which experts the edit reaches, and how a fused parameter is read as one tensor per expert (issue #132).

The fixtures are nn.Modules built here, not a downloaded model: the shape and the name are what the reading
depends on, and a test that named a real checkpoint would answer for that checkpoint only.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.adapter_export import fused_omitted, pairs_for_model
from ablator.edit.weights import (
    classify_expert,
    edit_one_tensor,
    expert_axis,
    expert_breakdown,
    expert_count_from,
    find_edit_modules,
    layer_count_from,
    module_breakdown,
    normalize_direction,
    reaches,
)
from ablator.hooks import AblationHook

EXPERTS = 3
HIDDEN = 4
OUT = 4
INTER = 5


def _moe_fixture(fused_shape: tuple[int, int, int] | None = None, expert_count: int = EXPERTS):
    """A layer with a dense MLP, a shared expert, a fused expert block, and per-expert Linear modules."""
    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_moe", num_experts=expert_count, hidden_size=HIDDEN,
                                   num_hidden_layers=1)
    model.layers = nn.ModuleList()
    layer = nn.Module()
    attn = nn.Module()
    attn.o_proj = nn.Linear(HIDDEN, OUT)
    layer.self_attn = attn
    mlp = nn.Module()
    # A dense MLP in a non-MoE block has no expert part in its name, so the fixture keeps one alongside the
    # MoE block: the reading that names a kind has to tell the two apart on the name alone.
    mlp.down_proj = nn.Linear(HIDDEN, OUT)
    experts = nn.Module()
    experts.down_proj = nn.Parameter(torch.randn(*(fused_shape or (expert_count, HIDDEN, INTER))))
    mlp.experts = experts
    shared = nn.Module()
    shared.down_proj = nn.Linear(HIDDEN, OUT)
    mlp.shared_expert = shared
    for i in range(expert_count):
        # A model that keeps one module per expert names the expert in the module path.
        one = nn.Module()
        one.down_proj = nn.Linear(HIDDEN, OUT)
        setattr(experts, str(i), one)
    layer.mlp = mlp
    model.layers.append(layer)
    return model


def test_the_kind_is_read_from_the_name_only():
    assert classify_expert("layers.0.mlp.down_proj") == "dense"
    assert classify_expert("layers.0.mlp.experts.0.down_proj") == "routed"
    assert classify_expert("layers.0.mlp.experts.down_proj") == "routed"
    assert classify_expert("layers.0.mlp.shared_expert.down_proj") == "shared"


def test_the_scope_names_what_it_reaches():
    assert reaches("dense", "none")
    assert not reaches("shared", "none")
    assert reaches("shared", "shared") and not reaches("routed", "shared")
    assert all(reaches(kind, "all") for kind in ("dense", "shared", "routed"))


def test_find_edit_modules_lists_the_fused_parameter_and_the_scope():
    model = _moe_fixture()
    editable = find_edit_modules(model, "all")
    assert editable["moe_experts"] == "all"
    assert len(editable["mlp"]) == 1 + EXPERTS + 1  # dense + per-expert modules + shared
    assert [e["parameter"] for e in editable["fused"]] == ["layers.0.mlp.experts.down_proj"]
    assert editable["fused"][0]["axis"] == 0
    assert find_edit_modules(model, "none")["mlp"] == ["layers.0.mlp.down_proj"]
    assert not find_edit_modules(model, "none")["fused"]
    shared_only = find_edit_modules(model, "shared")
    assert shared_only["mlp"] == ["layers.0.mlp.down_proj", "layers.0.mlp.shared_expert.down_proj"]
    assert not shared_only["fused"]


def test_the_shape_names_the_axis_the_experts_sit_on():
    param = torch.zeros(EXPERTS, OUT, HIDDEN)
    axis, note = expert_axis(param, EXPERTS, "the shape the fixture carries")
    assert axis == 0
    assert note["named_by"] == "the shape the fixture carries"


def test_a_shape_that_matches_the_count_on_more_than_one_dim_is_not_decided():
    param = torch.zeros(2, 2, 3)
    axis, note = expert_axis(param, 2, "the shape the fixture carries")
    assert axis is None
    assert "more than one dim" in note["read_as"]
    assert note["shape"] == [2, 2, 3]


def test_a_shape_that_matches_the_count_on_no_dim_is_not_decided():
    axis, note = expert_axis(torch.zeros(5, HIDDEN, INTER), EXPERTS, "the shape the fixture carries")
    assert axis is None
    assert "no dim matches" in note["read_as"]
    assert note["expert_count_named_by_the_record"] == EXPERTS


def test_the_fused_parameter_is_edited_one_slice_per_expert():
    model = _moe_fixture()
    fused = find_edit_modules(model, "all")
    direction = torch.randn(HIDDEN)
    r = normalize_direction(direction)
    before = model.get_parameter("layers.0.mlp.experts.down_proj").detach().clone()
    from ablator.edit.weights import apply_edit

    stats = apply_edit(model, direction, attn_alphas={0: 0.0}, mlp_alphas={0: 0.6},
                       attn_modules=[], mlp_modules=[], fused_modules=fused["fused"], norm_mode="none")
    after = model.get_parameter("layers.0.mlp.experts.down_proj")
    record = stats["fused"]["layers.0.mlp.experts.down_proj"]
    assert record["applied"] is True
    assert record["axis"] == 0
    assert record["experts"] == EXPERTS
    assert record["wrote_into"] == "the tensor the module's parameter holds"
    assert record["gain_read_on"] == "no gain: the architecture is pre-norm"
    for i in range(EXPERTS):
        expected = edit_one_tensor(before[i], r, 0.6, None, "none")[0]
        assert torch.allclose(after[i], expected.to(after.dtype), atol=1e-6)


def test_a_parameter_whose_axis_the_shape_cannot_name_is_not_edited():
    model = _moe_fixture(fused_shape=(5, HIDDEN, INTER))
    fused = find_edit_modules(model, "all")
    before = model.get_parameter("layers.0.mlp.experts.down_proj").detach().clone()
    from ablator.edit.weights import apply_edit

    stats = apply_edit(model, torch.randn(HIDDEN), attn_alphas={}, mlp_alphas={0: 0.6},
                       attn_modules=[], mlp_modules=[], fused_modules=fused["fused"], norm_mode="none")
    record = stats["fused"]["layers.0.mlp.experts.down_proj"]
    assert record["applied"] is False
    assert "no dim matches" in record["reason"]
    assert torch.equal(model.get_parameter("layers.0.mlp.experts.down_proj"), before)


def test_the_energy_is_read_on_the_mlp_kind_the_row_list_reports():
    """A fused parameter has no module of its own, so the energy its slices take is read on the mlp kind the row
    list reports, not on a kind the record named for a module the run did not reach (issue #132)."""
    from ablator.edit.weights import apply_edit

    torch.manual_seed(0)
    model = _moe_fixture()
    fused = find_edit_modules(model, "all")
    direction = torch.randn(HIDDEN)
    before = model.get_parameter("layers.0.mlp.experts.down_proj").detach().clone()
    stats = apply_edit(model, direction, attn_alphas={}, mlp_alphas={0: 0.6},
                       attn_modules=[], mlp_modules=[], fused_modules=fused["fused"], norm_mode="none")
    r = normalize_direction(direction)
    # The same reading the module path uses: the product of two squared vector norms per row, not the square of
    # an elementwise product. `none` leaves the base as the tensor the parameter held before the slice was
    # projected, so the energy is read on that side and not on the tensor the edit wrote.
    expected = 0.0
    for i in range(EXPERTS):
        proj = r @ before[i]
        expected += (0.6 ** 2) * float((r ** 2).sum()) * float((proj ** 2).sum())
    assert stats["by_row"]["mlp"][0] == pytest.approx(expected, rel=1e-6)
    assert stats["by_row"]["attn"] == [0.0]
    record = stats["fused"]["layers.0.mlp.experts.down_proj"]
    assert record["removed_energy_by_row"] == [pytest.approx(round(expected, 6), abs=2e-6)]
    assert record["energy_read_on"].startswith("the mlp kind the row list reports")


def test_the_hook_names_a_fused_parameter_as_not_read_through_the_hook():
    model = _moe_fixture()
    hook = AblationHook(model, [0], torch.randn(HIDDEN), {0: 0.6}, moe_experts="all")
    with pytest.raises(AttributeError) as exc:
        hook.attach()
    assert "layers.0.mlp.experts.down_proj" in str(exc.value)
    assert "sums the experts" in hook.fused_not_read[0]["read_as"]


def test_the_hook_selects_the_shared_expert_under_the_shared_scope():
    model = _moe_fixture()
    hook = AblationHook(model, [0], torch.randn(HIDDEN), {0: 0.6}, moe_experts="shared")
    found = hook._resolve_submodules()
    assert "layers.0.mlp.shared_expert.down_proj" in found
    assert not hook.fused_not_read


def test_the_adapter_path_does_not_write_a_pair_for_a_fused_parameter():
    model = _moe_fixture()
    segments = [{"label": "refusal", "rows": torch.zeros(1, HIDDEN), "alpha_attn": 0.0, "alpha_mlp": 0.6}]
    kernel = [1.0]
    pairs = pairs_for_model(model, segments, find_edit_modules(model, "all"), "none", kernel)
    assert "layers.0.mlp.experts.down_proj" not in pairs
    assert "layers.0.mlp.experts.0.down_proj" in pairs


def test_breakdown_names_the_kind_and_the_axis_apart_from_the_module_counts():
    model = _moe_fixture()
    counts = module_breakdown(model, "all")
    assert counts == {"o_proj": 1, "down_proj": 1 + EXPERTS + 1}
    read = expert_breakdown(model, "all")
    assert read["scope"] == "all"
    assert read["modules_by_kind"] == {"routed": EXPERTS, "shared": 1, "dense": 1}
    assert read["fused_axis_decided"] == ["layers.0.mlp.experts.down_proj"]
    assert read["read_as"] == "the parameters the shape decided"


def test_a_routed_block_named_routed_expert_is_still_read_as_routed():
    """A family that names its routed block `routed_expert`, not an `experts` path component, was excluded by the
    path before the scope existed. The scope `none` and `shared` still leave it untouched (issue #66,
    PR #167 review round 1)."""
    assert classify_expert("layers.0.mlp.routed_expert.down_proj") == "routed"
    assert classify_expert("layers.0.mlp.experts.shared_expert.down_proj") == "shared"
    assert not reaches(classify_expert("layers.0.mlp.routed_expert.down_proj"), "shared")
    assert reaches(classify_expert("layers.0.mlp.routed_expert.down_proj"), "all")


def test_the_expert_count_is_read_from_the_aliases_the_model_put():
    """The same read has to answer on both sides. A path that read only one key would decide the axis in memory
    and leave the shard unchanged, so a shard export could report a scope it did not apply (issue #132,
    PR #167 review round 1). The record has to name which key and which block put the count (issue #209)."""
    assert expert_count_from({"n_experts": 3}) == (3, "the key n_experts on the config")
    assert expert_count_from(SimpleNamespace(num_experts=4)) == (4, "the key num_experts on the config")
    assert expert_count_from({}) == (None, None)
    assert expert_count_from(None) == (None, None)


def test_a_wrapper_config_puts_the_counts_on_the_block_that_named_them():
    """Gemma4 answers `num_hidden_layers` and `num_experts` on its text block, not on the top block, so the
    reading has to name which block put the key, and the side that put nothing is named as nothing put, not as
    a count of zero (issue #209)."""
    wrapper = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(num_experts=128, num_hidden_layers=30))
    assert expert_count_from(wrapper) == (128, "the key num_experts on the text block the config put")
    assert layer_count_from(wrapper) == (30, "the key num_hidden_layers on the text block the config put")
    assert expert_count_from(SimpleNamespace(model_type="gemma4")) == (None, None)
    assert layer_count_from(SimpleNamespace(model_type="gemma4")) == (None, None)
    # When a key sits on both blocks, the top block is what the reading takes.
    assert expert_count_from(SimpleNamespace(num_experts=2, text_config=SimpleNamespace(num_experts=128))) == (
        2, "the key num_experts on the config")
    assert layer_count_from({"num_hidden_layers": 3}) == (3, "the key num_hidden_layers on the config")


def test_the_rekey_is_installed_before_a_fused_slice_is_written():
    """A lazy offload map answers each lookup with a fresh tensor, so writing into the copy the rekey made is not
    the write the hook would see. `edit_param` installs the rekey on the hook before handing the tensor back, so
    the record cannot name an applied edit while the next forward reads the weight the slice did not change
    (issue #132, PR #167 review round 1, following the rule issue #149 set for the adapter path)."""
    from ablator.edit.weights import apply_edit

    class FreshMap:
        def __init__(self, entries):
            self.entries = entries

        def __getitem__(self, name):
            return self.entries[name].clone()

    class FakeHook:
        def __init__(self, weights_map):
            self.weights_map = weights_map
            self.offload_buffers = False
            self.place_submodules = False

    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_moe", num_experts=2)
    layer = nn.Module()
    mlp = nn.Module()
    experts = nn.Module()
    stored = torch.randn(2, HIDDEN, INTER)
    experts.down_proj = nn.Parameter(torch.empty_like(stored, device="meta"))
    mlp.experts = experts
    layer.mlp = mlp
    model.layers = nn.ModuleList([layer])
    name = "layers.0.mlp.experts.down_proj"
    experts._hf_hook = FakeHook(FreshMap({"down_proj": stored}))

    editable = find_edit_modules(model, "all")
    stats = apply_edit(model, torch.randn(HIDDEN), attn_alphas={}, mlp_alphas={0: 0.6},
                       attn_modules=[], mlp_modules=[], fused_modules=editable["fused"], norm_mode="none")
    record = stats["fused"][name]
    assert record["applied"] is True
    assert "rekey installed" in record["wrote_into"]
    assert isinstance(experts._hf_hook.weights_map, dict)
    assert not torch.equal(experts._hf_hook.weights_map["down_proj"], stored)


def test_the_adapter_names_the_fused_parameters_it_cannot_write():
    """A pair is one tensor per target, so a fused parameter has no pair. Naming them is not writing them, and a
    parameter the alphas did not reach is not an omission (issue #132, PR #167 review round 1)."""
    model = _moe_fixture()
    segments = [{"label": "refusal", "rows": torch.zeros(1, HIDDEN), "alpha_attn": 0.0, "alpha_mlp": 0.6}]
    modules = find_edit_modules(model, "all")
    omitted = fused_omitted(model, segments, modules, [1.0])
    assert list(omitted) == ["layers.0.mlp.experts.down_proj"]
    assert "no pair" in omitted["layers.0.mlp.experts.down_proj"]
    assert fused_omitted(model, [{"label": "refusal", "rows": torch.zeros(1, HIDDEN),
                                  "alpha_attn": 0.0, "alpha_mlp": 0.0}], modules, [1.0]) == {}


def test_an_adapter_that_omitted_an_active_fused_parameter_is_not_read_as_the_recorded_edit():
    """The write cannot be read as a reproduction of an edit that acted on the experts the pair form cannot hold
    (issue #132, PR #167 review round 1)."""
    from ablator import cli

    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    base = {"model": "test/fixture-base", "resolved_revision": "abc"}
    assert cli.reproduced_recorded_edit(base, {}, 1, loaded, [], path="adapter") is True
    assert cli.reproduced_recorded_edit(base, {}, 1, loaded, [], path="adapter",
                                        fused_not_written={"layers.0.mlp.experts.down_proj": "no pair"}) is False


def test_a_fused_parameter_the_edit_left_unchanged_is_not_an_omission():
    """The edit itself leaves a parameter whose shape did not name the expert axis, so an adapter that writes
    nothing there reproduces what the run did. Naming it as a missing pair would call the adapter incomplete for
    an edit that never happened (issue #132, PR #167 review round 2)."""
    model = _moe_fixture(fused_shape=(5, HIDDEN, INTER))
    modules = find_edit_modules(model, "all")
    segments = [{"label": "refusal", "rows": torch.zeros(1, HIDDEN), "alpha_attn": 0.0, "alpha_mlp": 0.6}]
    assert fused_omitted(model, segments, modules, [1.0]) == {}


def test_the_pool_compares_runs_on_the_scope_the_record_named():
    """The scope is a condition the pool compares, so it has to be populated from the edit record. A field the
    record names on neither side is skipped, and two runs that reached different expert sets would be pooled as
    the same intervention (issue #132, PR #167 review round 2)."""
    from ablator import report

    conditions = report.seed_conditions({"edit": {"moe_experts": "all"}}, {})
    assert conditions["moe_experts"] == "all"
    other = report.seed_conditions({"edit": {"moe_experts": "shared"}}, {})
    assert report._pool_differs(conditions, other) == ["moe_experts"]


def test_the_fused_path_writes_the_numbers_the_module_path_writes():
    """Two paths read the same tensor, so they cannot write different numbers for it (issue #151, #132). The
    module path takes each expert as a module; the fused path takes the same weight as one slice of a tensor.
    The energy is read on the same side for both, so a run that reports one cannot be read as a different
    intervention from the run that reports the other."""
    from ablator.edit.weights import apply_edit, normalize_direction

    torch.manual_seed(0)
    model = _moe_fixture()
    fused_name = "layers.0.mlp.experts.down_proj"
    rows = normalize_direction(torch.randn(HIDDEN))
    # The per-expert modules hold the same weights the fused tensor holds, so the two paths start from the same
    # numbers on the same tensors.
    fused = find_edit_modules(model, "all")
    before = model.get_parameter(fused_name).detach().clone()
    module_names = [f"layers.0.mlp.experts.{i}.down_proj" for i in range(EXPERTS)]
    for i, name in enumerate(module_names):
        module = model.get_submodule(name)
        module.weight.data = before[i].clone()

    fused_stats = apply_edit(model, rows, attn_alphas={}, mlp_alphas={0: 0.6}, attn_modules=[],
                             mlp_modules=[], fused_modules=fused["fused"], norm_mode="none")
    after_fused = model.get_parameter(fused_name).detach().clone()

    model2 = _moe_fixture()
    for i, name in enumerate(module_names):
        model2.get_submodule(name).weight.data = before[i].clone()
    module_stats = apply_edit(model2, rows, attn_alphas={}, mlp_alphas={0: 0.6}, attn_modules=[],
                              mlp_modules=module_names, norm_mode="none")
    for i in range(EXPERTS):
        expected = model2.get_submodule(f"{module_names[i]}").weight.detach()
        assert torch.allclose(after_fused[i], expected.to(after_fused.dtype), atol=1e-6)
    assert fused_stats["by_row"]["mlp"][0] == pytest.approx(module_stats["by_row"]["mlp"][0], rel=1e-6)
    assert fused_stats["fused"][fused_name]["energy_read_on"].startswith("the mlp kind")
    # The row list sums the same energy across the tensors the run reached, so the per-module breakdown adds
    # back up to the fused total. Reading the fused total as one module's share would name a different number.
    # The per-module numbers are rounded at the record, so the comparison is read with the rounding width.
    per_row = [sum(module_stats["mlp"][n]["removed_energy_by_row"][j] for n in module_names)
               for j in range(len(fused_stats["by_row"]["mlp"]))]
    assert fused_stats["by_row"]["mlp"] == [pytest.approx(v, abs=1e-5) for v in per_row]


def test_a_write_that_could_not_read_the_expert_axis_is_not_read_as_the_recorded_edit():
    """The edit left a parameter whose shape named no expert axis, so an artifact written without it is not the
    edit the record describes for that parameter. A write that read the axis is read as the edit (issue #132,
    PR #167 review round 5)."""
    from ablator import cli

    base = {"model": "test/fixture-base", "resolved_revision": "abc"}
    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    undecidable = {"layers.0.mlp.experts.down_proj": "no dim matches the expert count the record put"}
    assert cli.reproduced_recorded_edit(base, {}, 1, loaded, [], path="export",
                                        fused_not_written=undecidable) is False
    assert cli.reproduced_recorded_edit(base, {}, 1, loaded, [], path="reconstruction",
                                        fused_not_written=undecidable) is False
    assert cli.reproduced_recorded_edit(base, {}, 1, loaded, [], path="export",
                                        fused_not_written={}) is True


def test_a_parameter_the_strengths_do_not_reach_is_not_named_as_not_read():
    """A fused parameter on a layer every strength ran at zero was not supposed to change, so naming it as a
    target the write could not read would reject a reproduction that did what the run asked for (issue #132,
    PR #167 review round 5)."""
    from ablator.edit.weights import fused_not_read

    entry = {"parameter": "layers.0.mlp.experts.down_proj", "axis": None,
             "named": {"read_as": "no dim matches the expert count the model put"}}
    modules = {"attn": [], "mlp": [], "fused": [entry], "moe_experts": "all"}
    reason = entry["named"]["read_as"]
    assert fused_not_read(modules, {0: 0.6}) == {entry["parameter"]: reason}
    assert fused_not_read(modules, {0: 0.0}) == {}
    assert fused_not_read(modules, {}) == {}


def test_the_export_event_names_the_parameter_that_decided_the_failed_reproduction(tmp_path):
    """A record that reads a reproduction as failed has to name the parameter that decided it, and on what. The
    mapping is put in the event, not only in the check (issue #132, PR #167 review round 5)."""
    from safetensors.torch import save_file

    from ablator import artifacts
    from ablator import manifest as manifest_mod

    class FakeWriter:
        def save_pretrained(self, path, safe_serialization=True):
            save_file({"a": torch.zeros(1)}, str(path / "a.safetensors"))

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="export", seed=0)
    artifacts.save_and_verify(FakeWriter(), FakeWriter(), run_dir / "artifact", run_dir, manifest, event="export",
                              arm="gate", fused_not_read={"layers.0.mlp.experts.down_proj": "no dim matches"})
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["details"]["fused_not_read"] == {"layers.0.mlp.experts.down_proj": "no dim matches"}
