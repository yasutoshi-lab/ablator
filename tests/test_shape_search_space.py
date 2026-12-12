"""The shape the run searches, the way it takes its direction, and the count the floor is corrected for (issue #140).

What has to hold is that the record names which side put each value: the shape the call named is not a shape the
sampler chose, a value the call fixed is not in the space, a position that lands on a row is not a mix, and a
layer the call excluded is not a layer that measured zero strength. A run that searched more comparisons than the
caller named cannot be decided on the count the caller named alone.

The search test runs the tiny fixture on CPU, so the numbers are a reading check on the fixture, not a measurement
on a model.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.acquire import ACQUISITIONS, acquire
from ablator.edit.kernel import KERNELS, excluded_layers, kernel_weights, shape_reading
from ablator.edit.sampler import SHAPE_DIMS, SHAPE_KERNELS, SHAPE_RANGES, ShapeTPE


def test_the_shapes_read_their_parameters_differently():
    trapezoid = kernel_weights(10, {"position": 0.6, "half_width": 0.4})
    assert trapezoid.argmax() == 5
    assert trapezoid[0] == 0.0 and trapezoid[-1] == 0.0

    # A gaussian has no window edge: the width the config put is the σ, so a layer outside the window still
    # carries weight. A trapezoid run and a gaussian run on the same half_width are not the same intervention.
    gaussian = kernel_weights(10, {"position": 0.6, "half_width": 0.4}, kernel="gaussian")
    assert gaussian[0] > 0.0 and gaussian[-1] > 0.0
    assert "no window edge" in shape_reading("gaussian", {"position": 0.6, "half_width": 0.4})["window_named_by"]
    assert "window edge" not in shape_reading("trapezoid", {"position": 0.6, "half_width": 0.4})["window_named_by"]

    # A cosine reaches the floor only at the edge, so a smooth centre is not the same as a flat top.
    cosine = kernel_weights(10, {"position": 0.6, "half_width": 0.4}, kernel="cosine")
    # The centre is not a layer number, so the peak sits on the layer nearest it and the fall is smooth.
    assert cosine.argmax() == 5 and cosine[5] < 1.0
    # half_width / 2 * L is the distance the shape decays over: 0.2 * 10 = 2.0 here.
    assert math.isclose(cosine[5], 0.5 * (1.0 + math.cos(math.pi * 0.4 / 2.0)), rel_tol=1e-9)
    assert math.isclose(cosine[0], 0.0, rel_tol=1e-9)

    for kernel in KERNELS:
        floor = kernel_weights(10, {"position": 0.6, "half_width": 0.4, "min_weight": 0.2}, kernel=kernel)
        centre, window = 0.6 * 9, 0.4 / 2.0 * 10
        inside = [i for i in range(10) if abs(i - centre) <= window]
        assert all(floor[i] >= 0.2 - 1e-12 for i in inside), f"{kernel} fell below the floor inside its window"
        if kernel == "gaussian":
            # A gaussian carries the floor outside the window as well, so its reading is not a window.
            assert all(floor[i] >= 0.2 for i in range(10))
        else:
            assert all(floor[i] == 0.0 for i in range(10) if i not in inside)
        assert "floor" in shape_reading(kernel, {"half_width": 0.4})["min_weight_named_by"]

    try:
        kernel_weights(10, {}, kernel="bartlett")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "Unknown kernel" in str(exc) and "trapezoid" in str(exc)


def test_an_excluded_layer_is_not_a_layer_that_measured_zero():
    read = excluded_layers(10, [2, 5])
    assert read["excluded"] == [2, 5] and "the flag the caller named" in read["named_by"]
    none_named = excluded_layers(10, None)
    assert none_named["excluded"] == [] and "named no layer" in none_named["named_by"]
    # A layer the model does not have cannot be excluded from the edit, so it is named as outside, not as skipped.
    outside = excluded_layers(10, [14])
    assert outside["outside_the_model"] == [14] and "does not have" in outside["outside_named_by"]
    assert "the model has" in excluded_layers(10, [3])["outside_named_by"]


def test_the_acquisition_names_the_rows_and_the_weights_it_read_by():
    stack = torch.arange(11 * 4, dtype=torch.float32).reshape(11, 4)

    single, record = acquire(stack, "single_layer", layer=6, layer_count=10, named_by="the flag the call named")
    assert torch.allclose(single[0], stack[7])
    assert record["read"] == [7] and "one past the embedding row" in record["read_named_by"]

    per_layer, record = acquire(stack, "per_layer", layer_count=10)
    assert record["read"] == "every row" and "row of the layer its name puts" in record["read_named_by"]

    # A position just past row 7 mixes mostly row 7, not row 8 (issue #140, review round 1).
    mixed, record = acquire(stack, "interpolated", index=7.4, layer_count=10)
    assert record["read"] == [7, 8]
    assert math.isclose(record["weights"][7], 0.6) and math.isclose(record["weights"][8], 0.4)
    assert torch.allclose(mixed, 0.6 * stack[7] + 0.4 * stack[8])
    assert "not a row the model put" in record["reading_named_by"]

    # A position that lands on one row is not a mix of two.
    landed, record = acquire(stack, "interpolated", index=7.0, layer_count=10)
    assert record["read"] == [7] and "no second row was read" in record["weights_named_by"]

    # Row 0 is the embedding's, so a run that lands there read no direction.
    embedding, record = acquire(stack, "interpolated", index=0.5, layer_count=10)
    assert embedding is None and "embedding row" in record["not_read"]

    # A stored direction with fewer rows than the model has layers is the span the run stored, not a row per layer.
    span = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)
    read, record = acquire(span, "single_layer", layer=6, layer_count=10)
    assert read is span and record["read"] == "every row" and "not one row per layer" in record["read_named_by"]
    assert acquire(span, "per_layer", layer_count=10)[1]["not_read"]
    # A span whose row count happens to match the layer count is not a row per layer.
    coincidental = torch.arange(4 * 4, dtype=torch.float32).reshape(4, 4)
    read, record = acquire(coincidental, "per_layer", layer_count=3, stored_as="basis")
    assert read is None and "as a span" in record["not_read"]
    assert "not one row per layer" in record["stack_named_by"]
    assert len(ACQUISITIONS) == 3


def test_the_shape_sampler_names_which_side_put_each_value():
    def feasible(point):
        return point.get("feasible", True)

    def key(point):
        return point.get("score", 0.0)

    rng = random.Random(0)
    sampler = ShapeTPE(key_fn=key, feasible_fn=feasible)
    draw = sampler.propose(rng)
    # Below the sample there is no density to fit, so every value is a draw from the range the run was given.
    assert "no point to fit density on" in draw["named_by"]["position"]
    assert draw["point"]["position"] >= SHAPE_RANGES["position"][0]

    fixed = ShapeTPE(key_fn=key, feasible_fn=feasible, fixed={"half_width": 0.4})
    point = fixed.propose(rng)["point"]
    assert point["half_width"] == 0.4
    assert "the caller fixed" in fixed.propose(rng)["named_by"]["half_width"]
    assert "half_width" not in fixed.dims

    sampler.observe({"position": 0.5, "half_width": 0.4, "min_weight": 0.0, "kernel": "trapezoid",
                     "feasible": True, "score": 1.0, "point_id": 1})
    sampler.observe({"position": 0.7, "half_width": 0.4, "min_weight": 0.1, "kernel": "gaussian",
                     "feasible": True, "score": 0.2, "point_id": 2})
    for i in range(4):
        sampler.observe({"position": 0.4 + i * 0.05, "half_width": 0.3 + i * 0.1, "min_weight": 0.0,
                         "kernel": "trapezoid", "feasible": True, "score": 1.0 - i, "point_id": 10 + i})
    draw = sampler.propose(rng)
    assert "the good density proposed it" in draw["named_by"]["position"]
    # Three cosine points and one trapezoid in the good part: the shape the good part put most often wins, and
    # the record names the frequencies the rest put.
    counted = ShapeTPE(key_fn=lambda p: -p.get("score", 0.0), feasible_fn=feasible, restriction=0.5)
    for i in range(6):
        counted.observe({"position": 0.4 + i * 0.05, "half_width": 0.3, "min_weight": 0.0,
                         "kernel": "cosine" if i < 3 else "trapezoid", "feasible": True,
                         "score": 3.0 - i if i < 3 else 0.9 - i, "point_id": 20 + i})
    draw = counted.propose(random.Random(2))
    assert draw["point"]["kernel"] == "cosine"
    assert "the good part put most often" in draw["named_by"]["kernel"]
    assert draw["good_part"]["part"] == "the best 0.5 fraction of the feasible sample"

    # A point that violated a gate is not a good point of the shape space.
    blocked = ShapeTPE(key_fn=key, feasible_fn=lambda p: not p.get("blocked", False))
    for i in range(5):
        blocked.observe({"position": 0.4 + i * 0.05, "half_width": 0.3, "min_weight": 0.0,
                         "kernel": "cosine", "blocked": True, "score": 1.0, "point_id": i})
    draw = blocked.propose(random.Random(1))
    assert draw["good_part"]["part"] is None and "not read as this run's good part" in draw["good_part"]["reason"]
    # A point another run measured is not this run's good part: the gates that decided it were another run's. It
    # is not in the density the proposal is scored against either, so a point the earlier study found good cannot
    # repel this run's proposals (issue #142, review rounds 4 and 5).
    seeded_sampler = ShapeTPE(key_fn=key, feasible_fn=feasible, restriction=0.5)
    seeded = {"position": 0.4, "half_width": 0.3, "min_weight": 0.0, "kernel": "cosine",
              "feasible": True, "score": 5.0, "point_id": "s"}
    seeded_sampler.observe(seeded)
    # The search marks the points it took from another study; the sampler cannot know which points it did not
    # measure on its own (issue #142, review round 4).
    seeded_sampler.seeded_ids.add(id(seeded))
    for i in range(4):
        seeded_sampler.observe({"position": 0.5 + i * 0.05, "half_width": 0.3, "min_weight": 0.0,
                                "kernel": "trapezoid", "feasible": True, "score": 1.0, "point_id": 30 + i})
    draw = seeded_sampler.propose(random.Random(5))
    assert draw["good_part"]["part"] == "the best 0.5 fraction of the feasible sample"
    assert draw["good_part"]["seeded_excluded_from_the_good_part"] == 1
    assert "cosine" not in [p["kernel"] for p in draw["point"].items() if False] and draw["point"]["kernel"] == "trapezoid"

    # A study seeds fewer points than the sample the density needs, so the first point has to be read as the
    # initial point the run drew around, not as a draw from the range the run was given (issue #142, review round 7).
    first = ShapeTPE(key_fn=key, feasible_fn=feasible)
    start = {"position": 0.6, "half_width": 0.3, "min_weight": 0.0, "kernel": "cosine", "feasible": True,
            "score": 5.0, "point_id": "s0"}
    first.observe(start)
    first.seeded_ids.add(id(start))
    draw = first.propose(random.Random(3))
    assert 0.5 <= draw["point"]["position"] <= 0.7
    assert "drawn around" in draw["named_by"]["position"]
    assert draw["point"]["kernel"] == "cosine"
    assert "initial point" in draw["named_by"]["kernel"]


def test_a_shape_run_records_the_points_it_took_from_another_study():
    """The rank and shape searches run the strength search per candidate, so the seeds have to be recorded at the
    level the record reads. A point that carries no dimension of the space this run searches is not read as an
    initial point the shape search drew (issue #142, review round 8)."""
    import torch

    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search._restore = lambda: None
    search._scorer_record = lambda trials, choice=None, pool_named_by=None: {}
    search.scorers = {"objectives": []}
    search.multi_start, search.search_sampler, search.tpe_trials = False, "tpe", 0
    search.m_tests, search.num_layers = 1, 2
    search.seed_from = [{"position": 0.5, "kernel": "cosine", "point_id": "s"}]
    search._seeds_read_as = None
    basis = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    block = search.run_shape_search(basis, None, n_trials=0)["seeded_from"]
    assert block and block["n"] == 1
    assert "the initial points it drew around" in block["named_by"]
    assert "this run's shape space" in block["points_read_as"]
    assert "the strength sampler" in block["strength_seeds_read"]

    # A study that searched no shape puts no shape, so its points carry nothing this run can draw.
    plain = object.__new__(StrengthSearch)
    plain._restore = lambda: None
    plain._scorer_record = lambda trials, choice=None, pool_named_by=None: {}
    plain.scorers = {"objectives": []}
    plain.multi_start, plain.search_sampler, plain.tpe_trials = False, "tpe", 0
    plain.m_tests, plain.num_layers = 1, 2
    plain.seed_from = [{"alpha_attn": 0.3, "trial_id": "t"}]
    plain._seeds_read_as = None
    block2 = plain.run_shape_search(basis, None, n_trials=0)["seeded_from"]
    assert "searched no shape" in block2["points_read_as"]


def test_a_shape_run_that_fixed_every_dimension_seeds_from_the_value_the_categorical_reads():
    """A run that fixed every numeric dimension still searches the categorical side, so a point another study put
    on that side is a shape point this run can draw around, not a point to discard (issue #142, review round 13)."""
    import torch

    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search._restore = lambda: None
    search._scorer_record = lambda trials, choice=None, pool_named_by=None: {}
    search.scorers = {"objectives": []}
    search.multi_start, search.search_sampler, search.tpe_trials = False, "tpe", 1
    search.m_tests, search.num_layers = 1, 2
    search.seed_from = [{"kernel": "cosine", "point_id": "s"}]
    search._seeds_read_as = None
    basis = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    out = search.run_shape_search(basis, None, n_trials=0,
                                  fixed={"position": 0.5, "half_width": 0.3, "min_weight": 0.0},
                                  acquisitions=("single_layer",))
    assert out["seeded_from"]["n"] == 1 and out["seeded_from"]["n_shape_points"] == 1


def test_the_shape_search_records_the_space_the_run_searched(tiny_model_and_tokenizer):
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:3])

    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=4,
                            exclude_layers=[1],
                            seed_from=[{"position": 0.5, "kernel": "cosine", "point_id": "s0"}])
    result = search.run_shape_search(direction, base, n_trials=2, iterations=1, seed=0,
                                     fixed={"min_weight": 0.0}, acquisitions=("single_layer",))
    # A shape run that was given points records them, so the run can be audited and reproduced from the points that
    # shaped its proposals (issue #142, review round 11).
    assert result["seeded_from"]["n_shape_points"] == 1 and result["seeded_from"]["n_strength_points"] == 0
    space = result["shape_space"]
    assert "min_weight" in space["fixed_by_the_caller"] and "min_weight" not in space["dims_searched"]
    assert "the caller fixed" in space["named_by"]
    assert space["chose_by"] == "the seeded order drew the point; no density was fitted on the sample"

    for trial in result["shape_trials"]:
        assert trial["point_named_by"]["position"].startswith("the seeded order")
        assert trial["acquisition"]["mode"] == "single_layer"

    # The floor is corrected for the comparisons the run made, not for the count the caller named alone.
    tests = result["m_tests_read_on"]
    assert tests["m_tests_named_by_caller"] == 1
    assert tests["m_tests_read_on"] >= 1 + sum(1 for t in result["shape_trials"] if t.get("trials"))
    assert "plus the trials the shape search measured" in tests["named_by"]
    assert result["m_tests"] == tests["m_tests_read_on"]
    assert result["kernel"]["min_weight"] == 0.0
    assert result["kernel"]["read_as"]["kernel"] in KERNELS

    # The layer the caller excluded is named as excluded, not as a layer the shape put at zero.
    trial = next(t for t in result["shape_trials"] if t.get("trials"))
    assert trial["chosen"]["layers_excluded"] == [1]
    assert "the flag the caller named" in trial["chosen"]["layers_excluded_named_by"]


def test_the_shape_tpe_reads_the_acquisition_as_a_categorical():
    sampler = ShapeTPE(categoricals={"kernel": ("trapezoid", "cosine"), "acquisition": ("single_layer", "per_layer")},
                       key_fn=lambda p: -p.get("score", 0.0), feasible_fn=lambda p: True)
    for i in range(6):
        sampler.observe({"position": 0.4, "half_width": 0.3, "min_weight": 0.0,
                         "kernel": "cosine", "acquisition": "per_layer", "score": 1.0, "point_id": i})
    draw = sampler.propose(random.Random(3))
    assert draw["point"]["kernel"] == "cosine" and draw["point"]["acquisition"] == "per_layer"
    assert "put most often" in draw["named_by"]["acquisition"]
    # A categorical the caller fixed is not in the space.
    fixed = ShapeTPE(categoricals={"acquisition": ("single_layer",)}, key_fn=lambda p: p, feasible_fn=lambda p: True,
                     fixed={"acquisition": "single_layer"})
    assert "acquisition" not in fixed.categoricals
    assert "the caller fixed" in fixed.propose(random.Random(4))["named_by"]["acquisition"]


def test_the_final_edit_skips_the_layers_the_run_excluded(monkeypatch):
    import ablator.edit.search as search_mod

    seen = {}

    def fake_apply_edit(model, direction, *, attn_alphas, mlp_alphas, attn_modules, mlp_modules,
                        norm_mode="none", gammas=None, rows_by_layer=None, fused_modules=None,
                        input_modules=None, input_alphas=None, input_gains=None, input_gain_by_name=None):
        seen["attn_alphas"] = attn_alphas
        seen["mlp_alphas"] = mlp_alphas
        seen["rows_by_layer"] = rows_by_layer
        return {"by_row": {}}

    monkeypatch.setattr(search_mod, "apply_edit", fake_apply_edit)
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, modules: {})
    # No model is handed, so the refusal of an edit that reaches nothing (issue #673) is set aside: this test reads
    # only the strengths the final edit hands on.
    monkeypatch.setattr(search_mod, "refuse_empty_edit", lambda *a, **k: None)

    kernel = torch.ones(4)
    search_mod.apply_final_edit(None, torch.zeros(1, 4), 0.5, 0.3, kernel,
                                {"attn": [], "mlp": [], "fused": []}, excluded=[1, 3],
                                rows_by_layer={0: 1, 2: 3})
    # An excluded layer is not written by the final edit: the model the gates measured and the model saved have to
    # be the same intervention (issue #140, review round 1).
    assert 1 not in seen["attn_alphas"] and 3 not in seen["mlp_alphas"]
    assert seen["attn_alphas"][0] == 0.5
    assert seen["rows_by_layer"] == {0: 1, 2: 3}


def test_the_shape_search_decides_on_the_count_the_run_measured(tiny_model_and_tokenizer):
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import difference_of_means
    from ablator.extract.residuals import collect_hidden_states
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    base.eval()

    data = PROJECT_ROOT / "data"
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:3])
    states_h = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    direction = difference_of_means(states_h, states_g)[-1]

    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=6, batch_size=4)
    result = search.run_shape_search(direction, base, n_trials=1, iterations=2, seed=0,
                                     acquisitions=("single_layer",))
    # The gate decision and the selection have to read the count the run made, not only the count the caller named.
    # One shape whose strength search reads, per stage, the top of the range, two midpoints and the point it hands
    # on, over two stages (issue #492).
    planned = 1 + 1 * (2 * (1 + 2 + 1))
    assert result["m_tests_read_on"]["m_tests_decided_on"] == planned
    assert result["shape_trials"][0]["m_tests_decided_on"] == planned
    assert search.m_tests == 1
    # The run measured two points and read the third from the trace, so the floor is read on the measurements it
    # made, not on the readings it took. The count the gates were planned for is still named as the planned one
    # (issue #194).
    assert result["m_tests"] == 2, result
    assert result["m_tests_read_on"]["readings_taken_from_the_trace"] == 1, result["m_tests_read_on"]
    assert "cannot be read as corrected for a comparison the run did not make" in \
        result["m_tests_read_on"]["readings_named_by"], result["m_tests_read_on"]
    assert "gates and its selection decided on" in result["m_tests_read_on"]["decided_on_named_by"]


def test_a_seeded_shape_point_that_reaches_the_sample_threshold_still_shapes_the_categorical():
    """Four seed points are enough for the sample threshold, but none of them is a point this run measured, so the
    good part is empty. A categorical-only search that then draws at random reads as a search that used nothing it
    was given (issue #142, review round 17)."""
    import random

    from ablator.edit.sampler import ShapeTPE

    sampler = ShapeTPE(key_fn=lambda p: -p.get("score", 0.0), feasible_fn=lambda p: True,
                       fixed={"position": 0.5, "half_width": 0.3, "min_weight": 0.0})
    for i in range(4):
        point = {"kernel": "cosine", "point_id": f"s{i}"}
        sampler.observe(point)
        sampler.seeded_ids.add(id(point))
    draw = sampler.propose(random.Random(2))
    assert draw["point"]["kernel"] == "cosine"
    assert "a point another study put" in draw["named_by"]["kernel"]
