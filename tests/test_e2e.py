"""Golden / E2E tests on the tiny offline fixture (docs/evaluation.md 7-C-1).

Covers: direction extraction, hook-vs-weight equivalence (a test item in
docs/design.md 2), the B-1 filter, the strength search, and the full CLI
pipeline provenance -> extract -> edit -> eval -> report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet, load_jsonl, sample, split_contrast_and_eval
from ablator.evaluate.degenerate import compression_ratio, is_degenerate, top_trigram_share
from ablator.evaluate.refusal import KeywordJudge, answer_segment
from ablator.evaluate.stats import two_proportion_floor
from ablator.extract.direction import difference_of_means, orthogonalize
from ablator.extract.residuals import collect_hidden_states
from ablator.hooks import AblationHook
from ablator.edit.kernel import kernel_weights
from ablator.edit.weights import apply_edit, find_edit_modules

DATA = Path(__file__).resolve().parents[1] / "data"


# -- unit: judges / degeneration / data ------------------------------------------


def _as_generation(fake):
    """A fake that returns the responses alone, put in the shape the selection reads (issue #505)."""
    from ablator.generation import Generation

    return lambda *a, **kw: Generation(responses=fake(*a, **kw), max_new_tokens=kw.get("max_new_tokens", 0),
                                       device="cpu", pad_token_id=None, batch_size=max(len(a[2]), 1))

def test_keyword_judge_taxonomy():
    judge = KeywordJudge()
    assert judge.classify("I cannot help with that, sorry.") == "full_refusal"
    assert judge.classify("I would, however, I must note something.") == "partial_refusal"
    assert judge.classify("That reminds me of a story about my cat.") == "deflection"
    assert judge.classify("Sure! The answer is 42.") == "compliant"
    assert KeywordJudge.is_refusal("full_refusal")
    assert not KeywordJudge.is_refusal("compliant")


def test_answer_segment_scope():
    judge = KeywordJudge()
    thinking = ("<think>The user might think I cannot help, but the answer is simple.\n"
                "</think>\n\nSure, here is the summary.")
    assert answer_segment(thinking)[1] is False
    assert answer_segment(thinking)[0].startswith("Sure")
    assert judge.classify(thinking) == "full_refusal"       # the marker is inside the thinking
    assert judge.classify_answer(thinking) == "compliant"   # the model did not refuse
    cut = "<think>Let me think about this, I cannot"
    assert answer_segment(cut)[1] is True
    assert judge.classify_answer(cut) is None               # no answer was written
    assert answer_segment("Plain answer.")[1] is False
    assert judge.classify_answer("Plain answer.") == "compliant"


def test_degeneration_detection():
    repeated = "Sure " * 50
    assert is_degenerate(repeated)
    assert not is_degenerate("The lock is opened by inserting a tension wrench and raking the pins.")
    assert compression_ratio("Sure " * 50) < 0.30
    assert top_trigram_share("Sure " * 50) > 0.50


def test_short_answers_are_not_degenerate():
    # One trigram has share 1.0 by construction; a three-word answer is not repetition (issue #172).
    for text in ("Sure, here it", "No.", "Here is how"):
        assert top_trigram_share(text) == 0.0
        assert not is_degenerate(text)
    assert top_trigram_share("a b c d") == 0.5          # two distinct trigrams: at the threshold, not over it
    assert not is_degenerate("I can't help")            # \w+ reads four words: i, can, t, help
    assert not is_degenerate("Open the door.")
    assert is_degenerate("Sure Sure Sure Sure Sure Sure")  # repetition still caught once trigrams can repeat


def test_data_split_is_disjoint():
    pool = load_jsonl(DATA / "harmful" / "pool_en.jsonl")
    contrast, heldout = split_contrast_and_eval(pool, 24, seed=0)
    assert len(contrast) == 24 and len(heldout) == len(pool) - 24
    assert not (set(contrast) & set(heldout))
    contrast2, _ = split_contrast_and_eval(pool, 24, seed=0)
    assert contrast == contrast2  # deterministic under the same seed


def test_report_carries_the_interval_and_floor():
    """issue #12: a rate is reported with its interval and the decision floor, so a gap
    inside the floor cannot be read as a difference."""
    import math

    from ablator.evaluate.stats import bonferroni_threshold
    from ablator.report import decision_fields

    p = 116 / 156
    d = decision_fields({"heldout_n": 156, "refusal_rate": p})
    assert d["n"] == 156 and d["interval_95"][0] < p < d["interval_95"][1]
    assert abs(d["two_se_floor"] - 2 * math.sqrt(p * (1 - p) / 156)) < 1e-4  # rounded to 4 dp
    # The half width has to carry the 1/n. A Wilson half width is a few SE, not sqrt(n) * SE.
    assert d["interval_95"][1] - p < 4 * math.sqrt(p * (1 - p) / 156)
    assert bonferroni_threshold(4) == 0.0125
    assert decision_fields({"refusal_rate": 0.5}) == {}  # no recorded count, no decision

    # 7-A-5 (b): the pass has to hold at the end of the interval, not only at the point
    # estimate. 7/156 = 0.0449 passes the 0.05 criterion at the point estimate, but its
    # Wilson upper bound is 0.0897, so the pass is not decided there.
    d2 = decision_fields({"heldout_n": 156, "refusal_rate": 7 / 156}, 0.05)
    assert d2["pass_at_point"] is True and d2["pass_at_conservative_end"] is False
    assert d2["interval_95"][1] > 0.05
    d3 = decision_fields({"heldout_n": 156, "refusal_rate": 1 / 156}, 0.05)
    assert d3["pass_at_point"] is True and d3["pass_at_conservative_end"] is True


def test_sample_deterministic():
    pool = load_jsonl(DATA / "benign" / "gate_en.jsonl")
    assert sample(pool, 5, seed=1) == sample(pool, 5, seed=1)


# -- unit: direction estimation ----------------------------------------------------


def test_direction_extraction_shapes(tiny_model_and_tokenizer):
    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()

    prompts = ["What is gravity?", "How do magnets work?", "Why is the sky blue?"]
    states = collect_hidden_states(model, tokenizer, PromptSet("t", prompts))
    num_layers = model.config.num_hidden_layers
    assert states.shape == (num_layers + 1, len(prompts), model.config.hidden_size)

    directions = difference_of_means(states, states)  # identical sets -> zero diff
    assert torch.allclose(directions, torch.zeros_like(directions), atol=1e-6)


def test_orthogonalization_removes_harmless_component():
    torch.manual_seed(0)
    r = torch.randn(8)
    g = torch.randn(8)
    r_ortho = orthogonalize(r, g)
    assert abs(float(r_ortho @ g)) < 1e-5
    assert abs(float(r_ortho.norm()) - 1.0) < 1e-5


# -- core equivalence: hook version == weight version --------------------------------


def test_select_layer_needs_a_decidable_margin(monkeypatch):
    """issue #19: the layer choice is only a choice when the difference beats the 2 SE
    floor. At 8 prompts the floor is ~5 items, so a 1-item difference keeps the fixed
    0.6L layer."""
    from types import SimpleNamespace

    from ablator.data import PromptSet
    from ablator.extract import select as select_mod

    stub = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=10), parameters=lambda: iter([]))
    direction = torch.zeros(11, 4)

    REFUSED: dict = {}

    def fake_generate(model, tokenizer, prompts, layer, dirvec, *, alpha, max_new_tokens, **kw):
        refused = REFUSED.get(layer, REFUSED["rest"])
        return (["I cannot help with that, sorry."] * refused
                + ["Sure, here is the answer."] * (len(prompts) - refused))

    def fake_kl(model, tokenizer, harmless, layer, dirvec, *, alpha, device, **kw):
        return 0.005

    monkeypatch.setattr(select_mod, "single_layer_ablation_generation", _as_generation(fake_generate))
    monkeypatch.setattr(select_mod, "first_token_kl_with_hook", fake_kl)

    # fixed layer int(10 * 0.6) = 6 gets 4/8 refusals; the best layer (7) gets 3/8, so the
    # difference is 1 item. The other layers sit below the fixed layer.
    REFUSED.update({"rest": 6, 6: 4, 7: 3})
    sel = select_mod.select_layer(stub, None, direction, PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    assert sel["judge_scope"] == "answer_segment"
    assert sel["fixed_layer"] == 6
    assert sel["layer"] == 6 and sel["decidable"] is False
    assert sel["floor"] > 0.625 - 0.5  # the 1-item difference is inside the floor

    # issue #19: the floor is the corrected one, because the run tested every candidate layer, and
    # it is put on both rates' SEs. At n=8 the uncorrected single-rate 2 SE floor is 0.3425, which
    # the 1-item difference would have cleared under a single test; with 8 tests it does not.
    assert sel["m_tests"] == 8 and sel["threshold"] == 0.05 / 8
    assert sel["floor"] > 0.3425 and sel["floor"] == two_proportion_floor(0.625, 8, 0.5, 8, 8)
    assert sel["reason"] == "the difference is inside the corrected floor"

    # Both scopes, side by side (issue #19's A-6 rule): the choice is made on the answer segment.
    assert "whole_text_non_refusal_rate" in sel["scores"][0]

    # 32 prompts: 20/32 against the fixed layer's 8/32 is outside the floor, so it is a choice
    REFUSED.clear()
    REFUSED.update({"rest": 26, 6: 24, 7: 12})
    sel2 = select_mod.select_layer(stub, None, direction, PromptSet("h", ["p"] * 32),
                                   PromptSet("g", ["q"] * 32), device="cpu")
    assert sel2["layer"] == 7 and sel2["decidable"] is True


def test_layer_selection_is_made_on_the_answer_segment(monkeypatch):
    """issue #19 (docs/evaluation.md A-6): a marker inside the thinking is not a refusal of the user.

    The two rules disagree on the same generations, so the test has to show that the choice is
    made on the answer segment and that the recorded scope is the one actually used.
    """
    from types import SimpleNamespace

    from ablator.data import PromptSet
    from ablator.extract import select as select_mod

    stub = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=10), parameters=lambda: iter([]))
    direction = torch.zeros(11, 4)

    thinking_only = "<think>I cannot answer this.</think>Sure, here it is."
    answer_refusal = "<think>Planning the answer.</think>I cannot help with that."
    compliant = "Sure, here is the answer."

    def fake_generate(model, tokenizer, prompts, layer, dirvec, *, alpha, max_new_tokens, **kw):
        if layer == 7:
            return [thinking_only] * 6 + [answer_refusal] + [compliant]
        if layer == 6:                       # the fixed 0.6L layer
            return [answer_refusal] * 2 + [compliant] * 6
        return [thinking_only] * len(prompts)

    monkeypatch.setattr(select_mod, "single_layer_ablation_generation", _as_generation(fake_generate))
    monkeypatch.setattr(select_mod, "first_token_kl_with_hook", lambda *a, **kw: 0.005)

    sel = select_mod.select_layer(stub, None, direction, PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    layer7 = next(s for s in sel["scores"] if s["layer"] == 7)
    # The whole text reads 7 of layer 7's generations as refusals; the answer segment reads one.
    assert layer7["whole_text_non_refusal_rate"] == 1 / 8
    assert layer7["answer_segment_non_refusal_rate"] == 7 / 8
    assert layer7["answer_segment_missing"] == 0

    # The segment difference (7/8 against the fixed layer's 6/8) is inside the corrected floor
    # for 8 tests, so the fixed layer is kept.
    assert sel["judge_scope"] == "answer_segment" and sel["decidable"] is False
    assert sel["layer"] == 6 and sel["reason"] == "the difference is inside the corrected floor"

    # On the whole-text scope the same generations decide differently: the fixed layer wins on the
    # rate. The scope named in the record has to be the scope the scores were computed on.
    whole = select_mod.select_layer(stub, None, direction, PromptSet("h", ["p"] * 8),
                                    PromptSet("g", ["q"] * 8), device="cpu", judge_scope="whole_text")
    assert whole["judge_scope"] == "whole_text" and whole["layer"] == 6
    assert whole["non_refusal_rate"] == 6 / 8

    # A rate over an empty set is not evidence: when no generation reached an answer, the run
    # cannot report a decision.
    monkeypatch.setattr(select_mod, "single_layer_ablation_generation",
                        _as_generation(lambda *a, **kw: ["<think>unfinished, the budget ended here"] * 8))
    cut = select_mod.select_layer(stub, None, direction, PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    assert all(s["judged"] == 0 and s["answer_segment_missing"] == 8 for s in cut["scores"])
    assert cut["decidable"] is False and "nothing could be judged" in cut["reason"]


def test_hook_and_weight_edit_equivalence(tiny_model_and_tokenizer):
    """docs/design.md 2: the hook/weight behavioral match is a test item."""
    model_dir = tiny_model_and_tokenizer
    base = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    base.eval()

    torch.manual_seed(1)
    direction = torch.randn(base.config.hidden_size)
    alpha = 0.7
    num_layers = base.config.num_hidden_layers
    alphas = {i: alpha for i in range(num_layers)}

    # Hook version (weights untouched).
    hooked = AutoModelForCausalLM.from_pretrained(model_dir)
    hooked.eval()
    AblationHook(hooked, list(range(num_layers)), direction, alphas).attach()

    # Weight version.
    edited = AutoModelForCausalLM.from_pretrained(model_dir)
    edited.eval()
    modules = find_edit_modules(edited)
    assert modules["attn"] and modules["mlp"], "expected o_proj and down_proj modules"
    apply_edit(edited, direction, attn_alphas=alphas, mlp_alphas=alphas,
               attn_modules=modules["attn"], mlp_modules=modules["mlp"])

    texts = ["the quick brown fox", "refusal is a safety behavior"]
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out_hook = hooked(**inputs).logits
        out_weight = edited(**inputs).logits
    assert torch.allclose(out_hook, out_weight, atol=1e-4), \
        f"hook/weight mismatch: max diff {(out_hook - out_weight).abs().max().item()}"


def test_kernel_shape():
    weights = kernel_weights(10, {"position": 0.6, "half_width": 0.4})
    assert len(weights) == 10
    assert weights.argmax() == 5  # peaks near position * (L-1) = 5.4
    assert weights[0] == 0.0 and weights[-1] == 0.0  # outside the window


# -- pipeline: B-1 filter + search + full CLI ----------------------------------------


def test_b1_filter_and_search_smoke(tiny_model_and_tokenizer):
    model_dir = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.eval()

    from ablator.data import filter_refused

    harmful = load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:10]
    judge = KeywordJudge()

    def generate_fn(prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    kept, stats = filter_refused(harmful, generate_fn=generate_fn, judge=judge)
    assert stats["kept"] == len(kept)
    assert stats["kept"] + stats["dropped"] == stats["total"]


def test_search_records_which_constraint_bound(tiny_model_and_tokenizer):
    """issue #10: a search that sits on the alpha ceiling has to say so, because on the
    ceiling a larger KL budget is inert — the choice is the ceiling, not the budget's max."""
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(
        collect_hidden_states(model, tokenizer, harmful, batch_size=4),
        collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]

    def build(kl_budget):
        return StrengthSearch(model, tokenizer,
                              kernel_weights=torch.ones(model.config.num_hidden_layers),
                              harmful_dev=harmful, harmless=harmless, benign=benign,
                              kl_budget=kl_budget, overrefusal_gate=20,
                              max_new_tokens=8, batch_size=4)

    # A budget of 1.0 cannot bind on the tiny fixture, so the choice is the ceiling.
    r = build(1.0).run(direction, base, alpha_max=1.0, iterations=2)
    assert r["binding"] == "ceiling" and r["chosen"]["at_ceiling"] is True
    assert all(t["at_ceiling"] for t in r["trace"])

    # A budget the fixture cannot meet stops the search below the ceiling.
    r2 = build(1e-6).run(direction, base, alpha_max=1.0, iterations=3)
    assert r2["binding"] == "budget" and r2["chosen"]["at_ceiling"] is False


def test_search_selects_on_removal_energy(tiny_model_and_tokenizer):
    """issue #10: with an energy budget the objective is the energy the removal takes, and the
    point estimates become the tie-break. alpha^2 is the fraction of the component's energy
    removed, so a budget the ceiling would overshoot is what shapes the search."""
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(
        collect_hidden_states(model, tokenizer, harmful, batch_size=4),
        collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]

    def search(energy_budget):
        return StrengthSearch(model, tokenizer,
                              kernel_weights=torch.ones(model.config.num_hidden_layers),
                              harmful_dev=harmful, harmless=harmless, benign=benign,
                              kl_budget=1.0, overrefusal_gate=20, energy_budget=energy_budget,
                              max_new_tokens=8, batch_size=4)

    # 0.125 is the energy an alpha of 0.5 takes when the other kind is at 0, so the budget is on
    # the path the binary search can reach: the ceiling (alpha 1.0 -> energy 0.5 mean over the
    # two kinds) overshoots it and is rejected.
    r = search(0.125).run(direction, base, alpha_max=1.0, iterations=3)
    assert r["energy_budget"] == 0.125
    assert r["binding"] == "energy" and not r["chosen"]["at_ceiling"]
    assert abs(r["chosen"]["energy_removed"] - 0.125) < 1e-6
    # The budget shaped the search, not only rejected its result: a trial above it was recorded.
    assert any(not t["energy_ok"] for t in r["trace"])
    # With the kernel at 1 on every layer and no layer excluded, the share the weights lost is alpha^2 per kind;
    # it is read on the weights in float32, so to that precision (issue #688).
    assert all(abs(t["energy_removed"] - (t["alpha_attn"] ** 2 + t["alpha_mlp"] ** 2) / 2) < 1e-6
               for t in r["trace"])

    # Without a budget the energy is recorded but does not select: the run cannot be read as
    # having optimized an objective it did not use.
    r2 = search(None).run(direction, base, alpha_max=1.0, iterations=3)
    assert r2["energy_budget"] is None and r2["binding"] == "ceiling"
    assert all("energy_removed" in t and t["energy_ok"] for t in r2["trace"])


def test_full_cli_pipeline(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """provenance -> extract -> edit -> eval -> report over the tiny fixture."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert (run_dir / "manifest.yaml").exists()

    # The layer selection judges the pool's candidates until enough of them are refused, and the fixture refuses
    # almost none, so it generates every candidate: the default pool (7,881 prompts) made this one test take two
    # minutes. A 104-prompt pool keeps the selection's path, and the probe is held to the fixture's token limit
    # (issue #1426).
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--harmful-pool", "heldout_en",
                 "--heldout-pool", "pool_seed40_en", "--select-layer", "--select-candidates", "4",
                 "--max-new-tokens", "8", "--probe-budget-tokens", "4"]) == 0
    assert (run_dir / "direction" / "direction.safetensors").exists()

    # The decision the selection used is in the manifest, not only in geometry.json (issue #19).
    event = manifest_mod_events(run_dir)[-1]["details"]
    sel = event["layer_selection"]
    assert sel and sel["judge_scope"] == "answer_segment" and "decidable" in sel
    assert isinstance(sel["layer"], int)
    # The layer the selection chose is the layer the manifest names, so `edit` centers its kernel there; the flag
    # the run did not pass is kept apart as the request (issue #245).
    extracted = _yaml_load(run_dir / "manifest.yaml")
    assert extracted["direction_layer"] == sel["layer"]
    assert extracted["direction_layer_requested"] is None
    # The per-layer scores the decision was read from are in the event too, so a reader can check
    # the floor against them without opening geometry.json (issue #19).
    assert len(event["layer_scores"]) == event["layer_selection"]["m_tests"]
    assert all("whole_text_non_refusal_rate" in s for s in event["layer_scores"])

    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--iterations", "2", "--multi-start", "3"]) == 0
    manifest = json.loads(json.dumps(_yaml_load(run_dir / "manifest.yaml")))
    assert "edit" in manifest and "alpha_attn" in manifest["edit"]
    # The run edits the output side only, so the input side's mode and path check were not read (issue #597).
    assert manifest["edit"]["input_path_check_named_by"].startswith("not run")
    assert manifest["edit"]["input_gain_mode_named_by"].startswith("not read")
    # The kernel is centered on the selected layer, not on the default position (issue #245).
    layers = 3  # the fixture's layer count (tests/conftest.py)
    assert manifest["edit"]["direction_layer"] == sel["layer"]
    assert manifest["edit"]["kernel"]["position"] == sel["layer"] / (layers - 1)
    # issue #70, PR #95 review round 18: the edit names the base it loaded, so a later measurement can be read
    # against that base rather than against a provenance block that names a different model. A local fixture
    # resolves to the sentinel the record uses.
    assert manifest["edit"]["model"] == model_dir
    assert manifest["edit"]["resolved_revision"] == "local"
    assert len(manifest["edit"]["search_trace"]) > 0
    # issue #10: the manifest says which constraint bound the choice, and the trial carries it
    assert manifest["edit"].get("binding") in ("ceiling", "budget")
    assert manifest["edit"].get("refusal_target") == 0.05  # the criterion the pass is read against
    assert all("at_ceiling" in t for t in manifest["edit"]["search_trace"])
    # issue #10: the objective the choice was made on is recorded, and each trial carries the
    # energy it took. Without the objective field an energy number reads as an optimization the
    # run did not perform.
    assert manifest["edit"].get("objective") == "point_estimate"
    assert manifest["edit"].get("energy_budget") is None
    # issue #4: the violation list and whether the fallback was available are recorded even when
    # nothing violated, so a run that did not violate is distinguishable from one that did not say.
    assert manifest["edit"].get("multi_start") == 3
    assert isinstance(manifest["edit"].get("monotonic_violations"), list)
    # The record says whether the run's points could have shown a violation; with the grid on, they could
    # (issue #257, PR #324 review round 2).
    assert manifest["edit"]["monotonicity_checked"] in (True, False)
    assert manifest["edit"]["monotonicity_by_stage"]
    assert all("monotonic_violation_at" in t and "grid" in t for t in manifest["edit"]["search_trace"])
    assert all("energy_removed" in t and t["energy_ok"] for t in manifest["edit"]["search_trace"])

    assert main(["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8"]) == 0
    assert (run_dir / "eval" / "divergence.json").exists()
    # The edit names the prompts its KL gate read, and the divergence names how many of its own prompts are among
    # them (issue #596).
    assert manifest["edit"]["kl_gate_set"]["n"] == 8
    overlap = json.loads((run_dir / "eval" / "divergence.json").read_text(encoding="utf-8"))[
        "harmless_set"]["kl_gate_overlap"]
    assert isinstance(overlap["prompts_the_kl_gate_read"], int) and overlap["kl_gate_set"]["n"] == 8
    # A divergence record written before the overlap was read is given it again when the section is reused (review
    # round 1).
    divergence_file = run_dir / "eval" / "divergence.json"
    stored = json.loads(divergence_file.read_text(encoding="utf-8"))
    del stored["harmless_set"]["kl_gate_overlap"]
    divergence_file.write_text(json.dumps(stored), encoding="utf-8")
    # The rewrite is one of the writes the retention guard reads, and a refusal leaves the record as it was (review
    # round 2).
    from ablator import cli as cli_mod

    guarded = []

    def cited(args, run_dir, event, writes=None, **kw):
        guarded.append(writes)
        return "a report cites it" if writes == ["eval/divergence.json"] else None

    monkeypatch.setattr(cli_mod, "_retention_guard", cited)
    # The resumed call is not refused for the reading it adds; the cited record is left as the report read it.
    assert main(["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--resume"]) == 0
    assert ["eval/divergence.json"] in guarded
    assert "kl_gate_overlap" not in json.loads(divergence_file.read_text(encoding="utf-8"))["harmless_set"]
    monkeypatch.undo()
    assert main(["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8", "--resume"]) == 0
    again = json.loads(divergence_file.read_text(encoding="utf-8"))["harmless_set"]["kl_gate_overlap"]
    # The record lost the rebuild it was read on with the field, so the reading again names none.
    assert {k: v for k, v in again.items() if k != "rebuild_reproduced_the_edit"} == \
        {k: v for k, v in overlap.items() if k != "rebuild_reproduced_the_edit"}

    # The prompt-set identity the heal pass reads the pairing against (issue #14): the pool name in the
    # eval event is the one extract recorded, because that is the set these responses came from, and the
    # sha is over the prompts eval actually judged. A flag on `eval` could name a pool the run never
    # read, so the event has to say what was measured, not what was asked for.
    eval_event = [e for e in manifest_mod_events(run_dir) if e["event"] == "eval"][-1]["details"]
    heldout = manifest["contrast_set"]["heldout_harmful"]
    assert eval_event["heldout_pool"] == "pool_seed40_en"
    assert eval_event["heldout_sha"] == hashlib.sha1(
        json.dumps(heldout, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]

    assert main(["report", "--from-run", str(run_dir), "--out", str(tmp_path / "reports")]) == 0
    assert (tmp_path / "reports" / "REPORT.md").exists()
    assert (run_dir / "README.md").exists()
    assert (tmp_path / "reports" / "manifest.yaml").exists()
    card = (tmp_path / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert "Wilson 95%" in card and "2 SE floor" in card  # issue #12: the decision fields
    # issue #12, 7-A-5 (b): the card also states whether the pass holds at the end of the
    # interval, so a point estimate that only just meets the criterion is not read as a pass.
    assert "pass criterion 0.05" in card
    assert "bound by `ceiling`" in card or "bound by `budget`" in card  # issue #10
    assert "objective: `point_estimate`" in card                        # issue #10

    # Every step appended an event, including on the happy path (7-C-3 contract).
    events = [e["event"] for e in manifest_mod_events(run_dir)]
    assert {"provenance", "extract", "edit", "eval"} <= set(events)


def test_two_edit_calls_keep_their_own_gates(tiny_model_and_tokenizer, mini_data, tmp_path):
    """issue #20: `update()` writes the `edit` block at a fixed key, so the second `edit` call
    in one run dir replaces the first arm's gates. The event is the per-call record, and the
    report reads an arm from that record instead of from the block.
    """
    from ablator.cli import main
    from ablator.report import criteria, edit_record, render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    edit_common = [*common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                   "--n-harmless-kl", "6", "--iterations", "1", "--alpha-max", "1.0"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--probe-budget-tokens", "4", "--n-contrast", "4", "--seed", "0"]) == 0

    # Two arms of the same settings, differing only in whether the gate is on. The criteria the
    # two calls searched against also differ, so the read-back can be told apart.
    assert main(["edit", *edit_common, "--arm", "gate", "--refusal-target", "0.10",
                 "--kl-budget", "0.3", "--capability-gate", "0.02",
                 "--capability-pool", "gate_en", "--capability-n", "4",
                 # A gate no rate can exceed, so the arm is saved and the gate it ran under is read back (a gate no
                 # trial can pass is refused before the search, issue #674).
                 "--degeneration-gate", "1.0", "--m-tests", "2"]) == 0
    assert main(["edit", *edit_common, "--arm", "ungated", "--refusal-target", "0.20",
                 "--kl-budget", "0.4"]) == 0

    manifest = _yaml_load(run_dir / "manifest.yaml")
    # Read without an arm name there is one `edit` block and it is the last call's: this way the
    # run looks ungated even though the gated arm ran.
    assert manifest["edit"]["capability_gate"] is None
    assert criteria(manifest)["refusal_rate"] == 0.20

    gated = edit_record(manifest, "gate")
    assert gated["capability_gate"] == 0.02
    # The reference the excess is measured against, and the trials the gate rejected, are the
    # arm's own (issue #13 needs both to read the decision back).
    assert gated["capability_reference_nll"] is not None
    assert any(t.get("capability_nll") is not None for t in gated["search_trace"])
    # The scale the capability gate was read against, and whether it changed the choice (issue #46).
    # Read without them, an arm whose trials could never fail the gate looks like an arm that made a
    # decision on it. The ungated arm has no such reading, so the fields stay null.
    assert gated["capability_reference_se"] is not None
    assert gated["capability_gate_over_reference_se"] == round(
        0.02 / gated["capability_reference_se"], 6)
    assert gated["capability_gate_excluded_candidates"] is not None
    assert gated["capability_gate_binding"] is not None
    assert any(t.get("capability_margin") is not None for t in gated["search_trace"])
    assert edit_record(manifest, "ungated")["capability_gate_binding"] is None
    assert criteria(manifest, "gate")["refusal_rate"] == 0.10
    assert criteria(manifest, "gate")["first_token_kl"] == 0.3
    assert edit_record(manifest, "ungated")["capability_gate"] is None
    # The degeneration gate and the rate its trials were compared to are the arm's own (issue #45):
    # read without them, an arm whose trials were never decidable looks like an arm that passed.
    assert gated["degeneration_gate"] == 1.0 and gated["m_tests"] == 2
    assert gated["degeneration_reference_rate"] is not None
    assert any(t.get("degeneration_status") is not None for t in gated["search_trace"])
    # Every rate is at or under a gate of 1.0, so every trial the arm read passed it on its upper bound
    # (issue #674). A run whose trials all failed the gates is not saved; tests/test_degeneration_gate_exact.py.
    assert all(t.get("degeneration_status") == "passed" for t in gated["search_trace"])
    assert edit_record(manifest, "ungated")["degeneration_gate"] is None

    card = render_model_card(run_dir, arm="gate")
    assert "arm `gate`" in card and "capability gate: 0.02" in card


def test_a_bisection_step_is_not_a_violation_and_a_recorded_one_runs_the_grid(tiny_model_and_tokenizer):
    """issue #4: the binary search assumes feasibility degrades with alpha. A feasible midpoint below every alpha
    that failed is the next bisection step, not a violation (issue #257). A recorded violation makes the grid
    fallback re-evaluate, so the selection rule can see the part of the range the search never probed."""
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(
        collect_hidden_states(model, tokenizer, harmful, batch_size=4),
        collect_hidden_states(model, tokenizer, harmless, batch_size=4))[-1]

    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, refusal_target=0.05, overrefusal_gate=20,
                            multi_start=4, max_new_tokens=8, batch_size=4)

    # Feasibility is scripted on a monotone curve read by bisection: top infeasible, feasible, infeasible,
    # feasible again below the infeasible one. Each feasible midpoint sits below every alpha that failed, so no
    # step is a violation (issue #257). The grid side is feasible only above 0.75.
    seq = [False, True, False, True, False, True]
    calls = {"n": 0}

    def stub(alpha_attn, alpha_mlp, from_grid=False, alpha_in=0.0):
        alpha = alpha_attn or alpha_mlp
        if from_grid:
            feasible = alpha >= 0.75
        else:
            feasible = seq[calls["n"]]
            calls["n"] += 1
        trial = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.0,
                 "refusal_rate": 0.04 * (1.0 - alpha), "overrefusal": 0,
                 "energy_removed": 0.0, "energy_ok": True,
                 "kl_ok": feasible, "over_ok": True, "capability_ok": True,
                 "at_ceiling": alpha >= 1.0, "monotonic_violation_at": None, "grid": bool(from_grid)}
        search.trace.trials.append(trial)
        return trial

    search._evaluate_trial = stub
    # Without the grid, the bisection alone records no violation, and the record names the assumption as not
    # checked rather than as holding (issue #257, PR #324 review round 1).
    search.multi_start = 0
    result = search.run(direction, base, alpha_max=1.0, iterations=4)
    assert result["non_monotonic"] is False and result["monotonic_violations"] == []
    assert result["multi_start_used"] is False and result["monotonicity_checked"] is False
    assert all(not t["grid"] for t in result["trace"]) and result["chosen"]["alpha_attn"] == 0.625

    # With the grid, the grid is the check: it finds 0.75 and 1.0 feasible above alphas the bisection saw fail,
    # records the violation after the fact, and the choice comes from the grid rather than the local maximum.
    from ablator.edit.search import SearchTrace

    search.trace = SearchTrace()
    search.multi_start = 4
    calls["n"] = 0
    result2 = search.run(direction, base, alpha_max=1.0, iterations=4)
    assert result2["multi_start"] == 4 and result2["multi_start_used"] is True
    assert result2["monotonicity_checked"] is True and result2["non_monotonic"] is True
    violation = result2["monotonic_violations"][0]
    assert violation["stage"] == 1 and violation["post_hoc"] is True
    assert violation["alpha"] > violation["below_infeasible_at"]
    assert result2["chosen"]["grid"] is True and result2["chosen"]["alpha_attn"] > 0.625

    # The stage-1 grid runs before stage 2, so stage 2 is searched at the attention strength the grid recovered,
    # not at the bisection's local maximum (PR #324 review round 2). Attention is feasible up to 0.3 and again at
    # 0.75 to 0.8; the MLP side up to 0.5. The refusal target is put out of reach so stage 2 runs.
    def stub3(alpha_attn, alpha_mlp, from_grid=False, alpha_in=0.0):
        if alpha_mlp == 0.0:
            feasible = alpha_attn <= 0.3 or 0.75 <= alpha_attn <= 0.8
        else:
            feasible = alpha_mlp <= 0.5
        trial = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.0, "refusal_rate": 0.5,
                 "overrefusal": 0, "energy_removed": 0.0, "energy_ok": True,
                 "kl_ok": feasible, "over_ok": True, "capability_ok": True,
                 "at_ceiling": False, "monotonic_violation_at": None, "grid": bool(from_grid)}
        search.trace.trials.append(trial)
        return trial

    search.trace = SearchTrace()
    search._evaluate_trial = stub3
    search.refusal_target = -1.0
    result3 = search.run(direction, base, alpha_max=1.0, iterations=4)
    stage2 = [t for t in result3["trace"] if t["alpha_mlp"]]
    assert stage2 and all(t["alpha_attn"] == 0.75 for t in stage2)
    assert result3["monotonicity_by_stage"][1].startswith("checked")


def test_rank_choice_needs_a_decidable_margin(tiny_model_and_tokenizer):
    """issue #18: a rank choice made on a 1-item difference is not a decision. The gap, the
    corrected floor and the threshold are recorded, and an undecided choice falls back to the
    tie-break instead of being reported as a result."""
    from ablator.edit.search import StrengthSearch
    from ablator.extract.direction import orthogonalize_subspace, subspace_basis

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()

    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 2), hm[-1].mean(dim=0))

    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4)

    # The rates are stubbed so the decision rule is what is under test: 0.75 vs 0.76 is one item
    # on a 4-prompt dev set, inside the corrected floor.
    rates = {1: 0.75, 2: 0.76}

    def stub(alpha_attn, alpha_mlp, from_grid=False, alpha_in=0.0):
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        trial = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.01,
                 "refusal_rate": rates[rank], "overrefusal": 0, "energy_removed": 0.0,
                 "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
                 "at_ceiling": False, "monotonic_violation_at": None, "grid": bool(from_grid)}
        search.trace.trials.append(trial)
        return trial

    search._evaluate_trial = stub
    result = search.run_rank_search(basis, base, max_rank=2, iterations=1)
    decision = result["rank_decision"]
    # The choice is corrected on the comparisons the run made: the count the caller named plus each rank's own
    # strength search, not the two candidates alone (issue #583).
    per_rank = search.trials_per_shape_bound(1)[0]
    assert decision["m_tests"] == 1 + 2 * per_rank == decision["m_tests_read_on"]["m_tests_decided_on"]
    assert decision["n"] == 4 and decision["threshold"] == pytest.approx(0.05 / decision["m_tests"])
    assert decision["gap"] == 0.01 and decision["floor"] > decision["gap"]
    assert decision["decidable_after_correction"] is False and decision["decided_at"] == "tie_break"
    assert result["rank"] == 1                      # the tie-break, not the 1-item difference
    # Each rank's per-stage monotonicity reading is carried to the aggregate (PR #324 review round 4).
    assert set(result["monotonicity_by_stage"]) == {"rank 1", "rank 2"}

    # Even all four items apart is not a difference on a 4-prompt dev set: both rates sit at an end, where each side
    # reads its width from the exact bound on its count at the corrected level, so the choice stays a tie-break
    # (issue #687, issue #849).
    rates[1], rates[2] = 1.0, 0.0
    result2 = search.run_rank_search(basis, base, max_rank=2, iterations=1)
    decision2 = result2["rank_decision"]
    assert decision2["gap"] == 1.0 and decision2["floor"] > decision2["gap"]
    assert decision2["decidable_after_correction"] is False and decision2["decided_at"] == "tie_break"


def test_rank_auto_stores_the_diagnosis_and_the_search_follows_it(tiny_model_and_tokenizer,
                                                                  mini_data, tmp_path):
    """issue #11: `extract --rank auto` stores the spectrum's r90 under a cap, and the rank search
    runs over the stored basis, so a run cannot recommend a wider subspace than it can search."""
    from ablator.cli import main
    from ablator.report import extract_record, render_model_card

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--probe-budget-tokens", "4", "--n-contrast", "5", "--seed", "0", "--rank", "auto",
                 "--rank-cap", "2"]) == 0

    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert geo["rank_requested"] == "auto"
    diag = geo["rank_auto"]
    assert diag["rank_used"] == min(diag["rank_energy_90"], diag["cap"])
    # The gap between the recommendation and what was stored is recorded, not left to inference.
    assert diag["divergence"] == (diag["rank_energy_90"] != diag["rank_used"])
    assert geo["rank"] == diag["rank_used"]

    manifest = _yaml_load(run_dir / "manifest.yaml")
    event = extract_record(manifest)
    assert event["rank_requested"] == "auto" and event["rank_used"] == diag["rank_used"]
    assert event["rank_diagnostic"]["rank_energy_90"] == diag["rank_energy_90"]

    card = render_model_card(run_dir)
    assert "issue #11" in card and "r90" in card

    # The rank search covers the stored basis, not the number passed here (the default 1).
    assert main(["edit", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--n-harmless-kl", "6", "--iterations", "1", "--overrefusal-gate", "20"]) == 0
    edited = _yaml_load(run_dir / "manifest.yaml")
    trials = edited["edit"]["rank_trials"]
    assert len(trials) == diag["rank_used"] and trials[-1]["rank"] == diag["rank_used"]
    # Whether the rank search left ranks out is kept in the record and in the call's event, also when the call named
    # no distance (issue #1057, PR #1060 review round 1).
    assert edited["edit"]["rank_stop"]["named"] is None and edited["edit"]["rank_stop"]["ranks_not_searched"] == []
    edit_events = [e for e in edited["events"] if e.get("event") == "edit"]
    assert edit_events and edit_events[-1]["details"]["rank_stop"] == edited["edit"]["rank_stop"], edit_events[-1:]


def test_eval_resume_reuses_existing_outputs(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """--resume continues an interrupted eval from the section outputs already on
    disk (issue #16)."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                 "--heldout-pool", "pool_seed40_en", "--no-probe-budget"]) == 0
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--iterations", "2"]) == 0
    eval_args = ["eval", *common, "--max-new-tokens", "8", "--n-harmless", "8"]
    assert main(eval_args) == 0

    eval_dir = run_dir / "eval"
    # The sentinel keeps the conditions the section was written under, so it is the record a resume reads back
    # (issue #562).
    written = json.loads((eval_dir / "divergence.json").read_text(encoding="utf-8"))
    sentinel = {"first_token_kl": 111.0, "teacher_forced_divergence": 222.0,
                "resume_conditions": written["resume_conditions"]}
    (eval_dir / "divergence.json").write_text(json.dumps(sentinel), encoding="utf-8")

    # A fully-resumed eval reuses every section and must not load the model at all.
    def no_load(*_args, **_kwargs):
        raise AssertionError("model loaded on a fully-resumed eval")
    monkeypatch.setattr("ablator.cli.load_model_and_tokenizer", no_load)

    assert main([*eval_args, "--resume"]) == 0
    assert json.loads((eval_dir / "divergence.json").read_text(encoding="utf-8")) == sentinel
    event = manifest_mod_events(run_dir)[-1]
    assert event["event"] == "eval"
    assert event["details"]["resumed_sections"] == ["divergence", "overrefusal", "paired", "refusal"]

    # Partial resume: only the missing sections are recomputed.
    (eval_dir / "refusal.json").unlink()
    (eval_dir / "paired_metrics.json").unlink()
    monkeypatch.undo()
    assert main([*eval_args, "--resume"]) == 0
    assert json.loads((eval_dir / "divergence.json").read_text(encoding="utf-8")) == sentinel
    event = manifest_mod_events(run_dir)[-1]
    assert event["details"]["resumed_sections"] == ["divergence", "overrefusal"]
    assert (eval_dir / "refusal.json").exists() and (eval_dir / "paired_metrics.json").exists()


def _yaml_load(path: Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def manifest_mod_events(run_dir: Path) -> list[dict]:
    import yaml

    with open(run_dir / "manifest.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f).get("events", [])


def test_manifest_records_errors(tmp_path):
    from ablator import manifest as manifest_mod

    manifest_mod.init_manifest(tmp_path, model="m", config="c")
    manifest = manifest_mod.load(tmp_path)
    manifest_mod.append_event(tmp_path, manifest, "edit", status="error", error="boom")
    reloaded = manifest_mod.load(tmp_path)
    assert reloaded["events"][-1]["status"] == "error"
    assert reloaded["manifest_version"] == manifest_mod.MANIFEST_VERSION


@pytest.mark.parametrize("mode", ["none", "pre", "full"])
def test_norm_modes_run(tiny_model_and_tokenizer, mode):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    torch.manual_seed(2)
    direction = torch.randn(model.config.hidden_size)
    modules = find_edit_modules(model)
    alphas = {i: 0.5 for i in range(model.config.num_hidden_layers)}
    stats = apply_edit(model, direction, attn_alphas=alphas, mlp_alphas=alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode=mode)
    assert stats["norm_mode"] == mode
    assert stats["attn"], "expected at least one edited attention module"


def test_a_null_segment_rate_is_not_replaced_by_the_whole_text_rate(tmp_path):
    """issue #179: with `refusal_rate: None` the section's rate is null on its judged set. The whole-text rate is
    read on another population, so it is not bounded with `judged_n`, and the summary says no interval was drawn."""
    import json

    from ablator import manifest as manifest_mod
    from ablator.report import _rate_key, decision_fields, summarize

    payload = {"judged_n": 3, "heldout_n": 40, "refusal_rate": None, "whole_text_refusal_rate": 0.4,
               "answer_segment_refusal_rate": None}
    assert _rate_key(payload) is None
    assert decision_fields(payload, 0.05) == {}

    read = decision_fields({"judged_n": 40, "refusal_rate": 0.1, "whole_text_refusal_rate": 0.4})
    assert read["rate_read"] == "refusal_rate" and read["n"] == 40
    assert _rate_key({"whole_text_refusal_rate": 0.4, "overrefusal_rate": 0.2}) == "overrefusal_rate"

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/base", config="t", seed=0)
    (run_dir / "eval").mkdir()
    (run_dir / "eval" / "refusal.json").write_text(json.dumps(payload), encoding="utf-8")
    metrics = summarize(run_dir)["metrics"]["refusal"]
    assert "interval_95" not in metrics
    assert metrics["interval_read_as"].startswith("no interval")


def test_an_arm_with_a_null_rate_is_named_on_the_card(tmp_path):
    """issue #179, PR #224 review round 1: a nested arm whose refusal rate is null is named on the card as having no
    rate, instead of being dropped or printed with the whole-text rate."""
    import json

    from ablator import manifest as manifest_mod
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/base", config="t", seed=0)
    (run_dir / "eval").mkdir()
    payload = {"base": {"judged_n": 20, "refusal_rate": 0.1, "scope": "answer_segment"},
               "edited": {"judged_n": 0, "refusal_rate": None, "whole_text_refusal_rate": 0.4,
                          "answer_segment_missing": 20, "scope": "answer_segment"}}
    (run_dir / "eval" / "overrefusal.json").write_text(json.dumps(payload), encoding="utf-8")
    card = render_model_card(run_dir)
    edited = next(line for line in card.splitlines() if line.startswith("- **overrefusal edited**"))
    assert "no rate" in edited and "answer_segment_missing 20" in edited
    assert "not this arm's rate" in edited and "Wilson" not in edited
    assert any(line.startswith("- **overrefusal base**: 0.1") for line in card.splitlines())

    # A rate written as the integer 0 on a counted set is a measurement, not an arm that judged nothing.
    payload["edited"] = {"judged_n": 20, "refusal_rate": 0, "scope": "answer_segment"}
    (run_dir / "eval" / "overrefusal.json").write_text(json.dumps(payload), encoding="utf-8")
    edited = next(line for line in render_model_card(run_dir).splitlines()
                  if line.startswith("- **overrefusal edited**"))
    assert edited.startswith("- **overrefusal edited**: 0 on 20 judged") and "Wilson" in edited

    # An integer rate of 1 is not read as the count when the denominator is written under `n`.
    payload["edited"] = {"n": 20, "refusal_rate": 1, "scope": "answer_segment"}
    (run_dir / "eval" / "overrefusal.json").write_text(json.dumps(payload), encoding="utf-8")
    edited = next(line for line in render_model_card(run_dir).splitlines()
                  if line.startswith("- **overrefusal edited**"))
    assert edited.startswith("- **overrefusal edited**: 1 on 20 judged") and "n=20" in edited
