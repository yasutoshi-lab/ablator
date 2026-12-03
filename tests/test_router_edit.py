"""The router rows the run named, and the distribution the edit moved (issue #134).

The tests read the edit apart from a model: the module the test put, the rows the statistics named, and the
threshold the run named. What has to hold is that a mode the run did not name wrote nothing, that a clamp the run
did not name is not read as a clamp that found nothing, and that a side that read no token answers no
distribution. No card is read: the tensors and the counters are the test's own (docs/proposal.md 7-C-1).
"""

import pytest
import torch

from ablator.edit import router
from ablator.extract.routing import RouterCounters
from ablator.hooks import RouterHook

HIDDEN = 4
ONE = torch.ones(1, 1)


class FakeLinearRouter(torch.nn.Linear):
    """A router whose answer is the projection it computed, so the hook and the weight read the same rows.

    `nn.Linear` is the shape the hook can reproduce: the answer is the projection plus the bias, and the hook puts
    the bias back after the rows the run named (issue #134).
    """

    def __init__(self, weight, bias=None):
        super().__init__(int(weight.shape[1]), int(weight.shape[0]), bias=bias is not None)
        self.weight.data = weight.clone()
        if bias is not None:
            self.bias.data = bias.clone()


def _model(rows, weight=None, bias=None):
    """A model with one router at layer 0, the path the edit reads by name (issue #134)."""
    if weight is None:
        weight = torch.arange(1.0, rows * HIDDEN + 1.0, dtype=torch.float32).reshape(rows, HIDDEN)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.gate = FakeLinearRouter(weight.clone(), bias)
    return model


def test_a_run_that_named_no_mode_wrote_no_router_row():
    record = router.apply_router_edit(torch.nn.Module(), "none", {}, {})
    assert record["mode"] == "none"
    assert record["read_as"] == "the run named no router edit, so no router row was written"
    assert record["clamp"]["applied"] is False
    assert "named no clamp" in record["clamp"]["read_as"]
    assert "the edit wrote no bias" in record["bias"]["read_as"]
    with pytest.raises(ValueError) as exc:
        router.apply_router_edit(torch.nn.Module(), "topk", {}, {})
    assert "not one of" in str(exc.value)


def test_the_name_says_which_module_is_the_router_and_which_scales_an_expert():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.gate = FakeLinearRouter(torch.ones(3, HIDDEN))
    model.layers[0].mlp.shared_expert_gate = FakeLinearRouter(torch.ones(1, HIDDEN))
    model.layers[1].mlp = torch.nn.Module()
    model.layers[1].router = FakeLinearRouter(torch.ones(3, HIDDEN))
    named = router.router_modules(model)
    assert [n["module"] for n in named] == ["layers.0.mlp.gate", "layers.1.router"]
    # The shared side scales an expert instead of choosing one, so it is not read as a router here (issue #135).
    assert "shared_expert_gate" not in " ".join(n["module"] for n in named)
    assert named[0]["bias_read_as"] == "the module carries no bias, so nothing was read there"
    assert [n["layer"] for n in named] == [0, 1]


def test_the_rows_the_statistics_named_are_the_rows_the_edit_wrote():
    model = _model(3)
    module = model.layers[0].mlp.gate
    before = module.weight.clone()
    record = router.apply_router_edit(model, "suppress_rows", {0: [1, 2]}, {1: 0.5, 2: 0.25})
    assert record["experts_written"] == {0: [1, 2]}
    assert torch.allclose(module.weight[1], before[1] * 0.5)
    assert torch.allclose(module.weight[2], before[2] * 0.25)
    # The row the mapping did not answer for was not written, so it is not read as a row scaled by zero.
    assert torch.equal(module.weight[0], before[0])
    assert "row * scale" in record["modules"][0]["formula_read_on"]
    assert record["read_as"] == "the edit wrote 2 router rows through suppress_rows"


def test_an_expert_past_the_weight_the_module_carries_is_named_as_not_written():
    model = _model(3)
    module = model.layers[0].mlp.gate
    before = module.weight.clone()
    record = router.apply_router_edit(model, "suppress_rows", {0: [4]}, {4: 0.5})
    assert record["experts_written"] == {}
    assert record["modules"][0]["experts_not_written"][0]["expert"] == 4
    assert "past the weight" in record["modules"][0]["experts_not_written"][0]["reason"]
    assert torch.equal(module.weight[0], before[0])
    assert record["read_as"] == "the edit wrote no router row"


def test_a_clamp_the_run_named_is_kept_apart_from_a_clamp_it_did_not_name():
    model = _model(2)
    module = model.layers[0].mlp.gate
    record = router.apply_router_edit(model, "suppress_rows", {0: [1]}, {1: 20.0}, clamp_sigma=3.0)
    assert record["clamp"]["applied"] is True
    assert record["clamp"]["threshold_sigmas"] == 3.0
    # The threshold was read on the weight before the row moved, so a row that went past it is recorded as moved.
    assert "read on the weight as the module carried it before the edit moved a row" in \
        record["clamp"]["threshold_read_on"] or "before the edit moved a row" in record["clamp"]["threshold_read_on"]
    assert record["clamp"]["rows_inside_the_threshold"] == {"layers.0.mlp.gate": [1]}
    center, spread = float(torch.arange(1.0, 9.0).mean()), float(torch.arange(1.0, 9.0).std())
    assert torch.allclose(module.weight[1], torch.full((HIDDEN,), center + 3.0 * spread))
    # A clamp that ran and found nothing to move is a different reading from a clamp that was not applied.
    quiet = _model(2)
    still = router.apply_router_edit(quiet, "suppress_rows", {0: [1]}, {1: 1.0}, clamp_sigma=2.0)
    assert still["clamp"]["applied"] is True and still["clamp"]["rows_inside_the_threshold"] == {}
    nothing = router.apply_router_edit(_model(2), "suppress_rows", {0: [1]}, {1: 1.0})
    assert nothing["clamp"]["applied"] is False and nothing["clamp"]["threshold_sigmas"] is None


def test_the_bias_the_module_put_is_named_apart_from_the_rows_the_edit_wrote():
    weight = torch.arange(1.0, 2 * HIDDEN + 1.0, dtype=torch.float32).reshape(2, HIDDEN)
    bias = torch.tensor([10.0, 20.0])
    model = _model(2, weight, bias)
    module = model.layers[0].mlp.gate
    record = router.apply_router_edit(model, "suppress_rows", {0: [1]}, {1: 0.5})
    assert torch.equal(module.bias, bias)
    assert "the edit wrote no bias" in record["bias"]["read_as"]
    assert router.router_modules(model)[0]["bias_read_as"] == "the module put a bias"


def test_the_hook_reproduces_the_weight_edit_on_the_rows_the_run_named():
    weight = torch.arange(1.0, 4 * HIDDEN + 1.0, dtype=torch.float32).reshape(4, HIDDEN)
    edited = _model(4, weight)
    router.apply_router_edit(edited, "suppress_rows", {0: [1, 2]}, {1: 0.5, 2: 0.25})
    hooked = _model(4, weight)
    hook = RouterHook(hooked, {0: {1: 0.5, 2: 0.25}}).attach()
    x = torch.randn(1, HIDDEN)
    with torch.no_grad():
        assert torch.allclose(edited.layers[0].mlp.gate(x), hooked.layers[0].mlp.gate(x),
                          atol=1e-6)
    hook.remove()
    assert hook.named()[0]["read_as"].startswith("the hook moved the rows the run named")


def test_the_reflect_hook_and_the_reflect_weight_edit_read_the_same_row():
    weight = torch.arange(1.0, 3 * HIDDEN + 1.0, dtype=torch.float32).reshape(3, HIDDEN)
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    edited = _model(3, weight)
    record = router.apply_router_edit(edited, "reflect", {0: [1]}, {1: 0.7}, direction=direction)
    assert "row - strength * (row . direction) * direction" in record["modules"][0]["formula_read_on"]
    hooked = _model(3, weight)
    hook = RouterHook(hooked, {0: {1: 0.7}}, mode="reflect", direction=direction).attach()
    x = torch.randn(1, HIDDEN)
    with torch.no_grad():
        assert torch.allclose(edited.layers[0].mlp.gate(x), hooked.layers[0].mlp.gate(x),
                          atol=1e-6)
    hook.remove()
    # The hook writes no bias, so a module that put one is named apart on both sides: the bias enters the answer
    # after the rows the hook moved.
    with_bias = _model(2, torch.ones(2, HIDDEN), torch.tensor([5.0, 7.0]))
    hook2 = RouterHook(with_bias, {0: {1: 0.5}}).attach()
    y = torch.randn(1, HIDDEN)
    scaled_weight = torch.ones(2, HIDDEN)
    scaled_weight[1] = 0.5
    with torch.no_grad():
        expected = torch.nn.functional.linear(y, scaled_weight, torch.tensor([5.0, 7.0]))
        assert torch.allclose(with_bias.layers[0].mlp.gate(y), expected, atol=1e-6)
    hook2.remove()


def test_a_router_that_answers_with_probabilities_is_not_the_same_intervention():
    class ProbRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3, HIDDEN))

        def forward(self, x):
            return torch.softmax(torch.nn.functional.linear(x, self.weight), dim=-1)

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.gate = ProbRouter()
    hook = RouterHook(model, {0: {1: 0.5}}).attach()
    assert hook.named()[0]["read_as"].startswith("the module answers with something the hook cannot read")
    x = torch.randn(1, HIDDEN)
    with torch.no_grad():
        out = model.layers[0].mlp.gate(x)
    assert torch.allclose(out, torch.softmax(torch.ones(1, 3), dim=-1), atol=1e-6)
    hook.remove()


def test_a_side_that_read_no_token_answers_no_distribution():
    before = RouterCounters(top_k=1, position="all_tokens", expert_count=4, keep_selections=True)
    after = RouterCounters(top_k=1, position="all_tokens", expert_count=4, keep_selections=True)
    out = router.distribution_change(before, after)
    assert out["read_as"] == "no side put a count, so no distribution was read"
    before.record(0, torch.tensor([[[10.0, 0.0, 0.0, 0.0]]]), ONE)
    out = router.distribution_change(before, after)
    assert out["per_layer"][0]["distance"] is None
    assert "no selection was read on this side" in out["per_layer"][0]["read_as"]
    after.record(0, torch.tensor([[[1.0, 10.0, 1.0, 1.0]]]), ONE)
    block = router.distribution_change(before, after)["per_layer"][0]
    assert block["distance"] == 1.0
    assert block["distance_read_as"] == "the total variation between the two share distributions"
    assert block["counts_read_on"] == [4, 4]
    assert block["tokens_read_on"] == [1, 1]
    assert block["experts_that_stayed"] == 2
    assert block["topk_agreement"] == 0.0
    assert "the tokens in the order each side read them" in block["agreement_read_on"]
    # A count that did not keep the selections cannot answer the agreement on tokens.
    plain_before = RouterCounters(top_k=1, position="all_tokens", expert_count=4)
    plain_before.record(0, torch.tensor([[[10.0, 0.0, 0.0, 0.0]]]), ONE)
    plain = router.distribution_change(plain_before, after)["per_layer"][0]
    assert plain["topk_agreement"] is None
    assert "did not keep the selections" in plain["agreement_read_on"]
    with pytest.raises(ValueError) as exc:
        router.distribution_change(RouterCounters(top_k=1, position="final_token"), after)
    assert "cannot be read on both" in str(exc.value)


def test_the_rows_are_named_from_the_routing_record_the_run_dir_holds():
    from ablator import cli

    # A run dir that holds no routing event named nothing, so no row was written. That is not a table read as
    # every row scaled by zero.
    experts, scales, named_by = cli._router_rows_from_record({"events": []}, 2)
    assert experts == {} and scales == {}
    assert "no routing event was read" in named_by

    manifest = {"events": [{"event": "routing", "details": {"top_k": 8, "scale": {
        "mapping": "difference",
        "per_layer": {"0": {"scale": [0.2, -0.4, None], "excluded": [{"expert": 2, "reason": "under the floor"}]}},
    }}}]}
    experts, scales, named_by = cli._router_rows_from_record(manifest, 2)
    # The order is the size of the value the mapping answered with, and an expert it answered nothing on is not
    # read as an expert whose value was zero.
    assert experts == {0: [1, 0]}
    assert scales == {1: 0.6, 0: 1.2}
    assert "read as 1 + the value on the difference mapping" in named_by
    assert "answered no value" in named_by

    # The mapping decides how a value becomes a multiplier, so the ratio mapping is read as the value itself.
    ratio = {"events": [{"event": "routing", "details": {"top_k": 4, "scale": {
        "mapping": "smoothed_ratio",
        "per_layer": {"3": {"scale": [0.25, 1.0], "excluded": []}},
    }}}]}
    experts, scales, named_by = cli._router_rows_from_record(ratio, 3)
    assert experts == {3: [1, 0]}
    assert scales == {1: 1.0, 0: 0.25}
    assert "the value itself" in named_by


def test_the_capture_hook_records_the_input_the_forward_put_on_the_router():
    model = _model(3)
    handles, captured = router.capture_inputs(model)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with torch.no_grad():
        model.layers[0].mlp.gate(x)
    for handle in handles:
        handle.remove()
    assert list(captured) == ["layers.0.mlp.gate"]
    assert torch.allclose(captured["layers.0.mlp.gate"], x)
    # A router the forward never ran cannot be compared, so the capture names it as not read.
    idle = torch.nn.Module()
    idle.layers = torch.nn.ModuleList([torch.nn.Module()])
    idle.layers[0].mlp = torch.nn.Module()
    idle.layers[0].mlp.gate = FakeLinearRouter(torch.ones(3, HIDDEN))
    idle_handles, idle_captured = router.capture_inputs(idle)
    assert idle_captured == {}
    for handle in idle_handles:
        handle.remove()


def test_the_parity_is_read_on_the_input_the_forward_put_on_the_module():
    weight = torch.arange(1.0, 3 * HIDDEN + 1.0, dtype=torch.float32).reshape(3, HIDDEN)
    model = _model(3, weight)
    record = router.apply_router_edit(model, "suppress_rows", {0: [1]}, {1: 0.5})
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = router.hook_parity(model, record, {"layers.0.mlp.gate": x})
    compared = out["compared"][0]
    assert compared["agree"] is True
    assert "the hook multiplied the row as the module held it before the edit" in compared["read_as"]

    # A module the forward put no input on is named as not compared, so a run that compared nothing is not read
    # as a run that agreed.
    quiet = router.hook_parity(model, record, {})
    assert quiet["compared"][0]["agree"] is None
    assert "put no input" in quiet["compared"][0]["read_as"]
    assert "named as not compared" in quiet["read_as"]

    # The threshold moves a row on the weight side only, so a disagreement there is named as the clamp.
    clamped_model = _model(2)
    clamped = router.apply_router_edit(clamped_model, "suppress_rows", {0: [1]}, {1: 20.0}, clamp_sigma=3.0)
    check = router.hook_parity(clamped_model, clamped, {"layers.0.mlp.gate": x})
    assert check["compared"][0]["agree"] is False
    assert "threshold moved rows" in check["compared"][0]["read_as"]

    # A run that named no mode wrote no row, so there is no output to compare on either path.
    nothing = router.hook_parity(torch.nn.Module(), router.apply_router_edit(torch.nn.Module(), "none", {}, {}),
                                 {})
    assert nothing["compared"] == []
    assert "named no mode" in nothing["read_as"]


def test_the_distribution_hook_counts_a_router_the_routing_call_names_by_leaf():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.gate = FakeLinearRouter(torch.ones(4, HIDDEN))
    counters = {side: RouterCounters(top_k=1, position="all_tokens", expert_count=4, keep_selections=True)
                for side in ("before", "after")}
    current = {"side": "before"}
    handles, named = router.attach_distribution_counters(model, counters, current)
    assert [n["module"] for n in named] == ["layers.0.mlp.gate"]
    assert named[0]["read_as"].startswith("the hook put the selection")
    x = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    mask = torch.ones(1, 1)
    with torch.no_grad():
        counters["before"].pending_mask = mask
        model.layers[0].mlp.gate(x)
        current["side"] = "after"
        counters["after"].pending_mask = mask
        model.layers[0].mlp.gate(x)
    for handle in handles:
        handle.remove()
    block = router.distribution_change(counters["before"], counters["after"])["per_layer"][0]
    assert block["distance"] == 0.0
    assert block["topk_agreement"] == 1.0
    assert block["tokens_read_on"] == [1, 1]


def test_the_gate_is_not_read_as_passed_on_a_trial_that_read_no_distance():
    """No model is read here: the search instance is the test's own, and the trial is a record."""
    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search.degeneration_gate = None
    search.energy_budget = None
    search.capability_gate = None
    search.router_distribution_gate = 0.05
    trial = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
             "router_distribution_ok": None}
    assert search._feasible(trial) is False
    trial["router_distribution_ok"] = True
    assert search._feasible(trial) is True
    # A run that named no gate has nothing to read a trial against, so a trial that read no distance still
    # passes. The gate is the caller's choice, not a measurement the run made.
    search.router_distribution_gate = None
    trial["router_distribution_ok"] = None
    assert search._feasible(trial) is True


def test_the_trial_scales_are_the_number_the_strength_puts():
    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search.router = {"mode": "suppress_rows", "experts_by_layer": {0: [1]}, "scales_by_expert": {1: 1.2}}
    assert search._router_scales_for_trial(0.5) == {1: 1.1}
    assert search._router_scales_for_trial(1.0) == {1: 1.2}
    assert search._router_scales_for_trial(0.0) == {1: 1.0}

    search.router = {"mode": "reflect", "experts_by_layer": {0: [1]}, "scales_by_expert": {1: 0.7}}
    assert search._router_scales_for_trial(0.3) == {1: 0.3}

    # An expert the mapping answered nothing on does not enter the trial's table, so it is not read as an
    # expert whose value was zero.
    search.router = {"mode": "difference", "experts_by_layer": {0: [2]}, "scales_by_expert": {}}
    assert search._router_scales_for_trial(1.0) == {}


def test_a_stage_that_named_no_mode_searched_no_router():
    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search.router = {"mode": "none"}
    out = search.run_router_search(None, {"alpha_attn": 0.0, "alpha_mlp": 0.0}, 1)
    assert out["chosen"] is None
    assert "named no router mode" in out["read_as"]
    # A count that was never attached cannot answer a distance, so a stage that read nothing names the side that
    # put no count instead of reading the absence as a distance of zero.
    # The instance is the test's own: no model is read, and the counters it names are the empty ones.
    search._router_counters = {}
    search._router_read_on = {}
    search._router_set = None
    search.router = {"mode": "suppress_rows", "set": None}
    read = search.read_router_distribution(None)
    assert read["read_as"].startswith("no counters were attached")
