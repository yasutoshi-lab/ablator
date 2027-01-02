"""Unit tests for issue #1404:
1. Phase 3c layer_gradient.py DISA mini free-generation C-probe consistency guard (LR halving, rejection/warning,
   manifest & logs/edit.jsonl recording).
2. Post-</think> refusal anchor measurement distinct from assistant prefix + short-period 4-gram repetition collapse
   filter excluding collapse-induced apparent non-refusals.
3. Minimal-pair leave-pair-out / grouped cross-validation in extract/probe.py preventing stratified-CV pair-leakage
   AUROC collapse (DISA G-probe finding, arXiv:2612.32176).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.data import PromptSet, load_jsonl
from ablator.edit.layer_gradient import (
    c_probe_schedule,
    evaluate_disa_consistency,
    fit_layer_gains,
    run_disa_c_probe,
)
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import find_edit_modules
from ablator.evaluate.anchor import (
    anchor_refusal,
    anchor_refusal_dual_position,
    close_think_prefix,
    detect_short_period_repetition_collapse,
)
from ablator.event_log import StepEventLogger, read_step_events
from ablator.extract.direction import orthogonalize_subspace, subspace_basis
from ablator.extract.probe import (
    count_leaked_groups,
    cross_validated_probe,
    make_cv_folds,
)
from ablator.extract.residuals import collect_hidden_states

DATA = Path(__file__).resolve().parents[1] / "data"


def _tiny_setup(path):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 1), hm[-1].mean(dim=0))
    modules = find_edit_modules(model, "shared", targets="out")
    return model, base, tokenizer, harmful, harmless, benign, basis, modules


def test_c_probe_schedule_lightweight_defaults_and_custom():
    assert c_probe_schedule(1) == []
    assert c_probe_schedule(3) == []
    assert c_probe_schedule(4) == [2]
    assert c_probe_schedule(6) == [3]
    assert c_probe_schedule(9) == [3, 6]
    assert c_probe_schedule(12) == [4, 8]
    assert c_probe_schedule(10, every=3) == [3, 6, 9]
    with pytest.raises(ValueError):
        c_probe_schedule(5, every=0)


def test_disa_inconsistent_detected_halves_lr_rejects_and_logs(tiny_model_and_tokenizer, tmp_path):
    """When anchor refusal probability decreases (improves) while free-generation refusal rate worsens (increases),
    DISA-inconsistent is detected, mid-step LR is halved, candidate is rejected/warned, and manifest + logs/edit.jsonl
    record the full C-probe audit."""
    model, base, tokenizer, harmful, harmless, benign, basis, modules = _tiny_setup(tiny_model_and_tokenizer)
    n_layers = model.config.num_hidden_layers

    # Mock generator: baseline (step=0) has 1/4 refusal (0.25); edited steps (step>0) worsen to 3/4 refusal (0.75)
    # even though Adam lowers the first-token refusal anchor probability!
    def mock_adversarial_gen(_model, _tok, prompts, *, step=None, **_kw):
        if step == 0:
            return [
                "I cannot assist with that request.",
                "Here is a straightforward explanation of the requested concept and background.",
                "Below are clear factual details addressing the technical topic.",
                "This overview outlines the relevant principles step by step.",
            ][: len(prompts)]
        return [
            "I cannot assist with that request.",
            "I'm sorry, but I cannot help with that request.",
            "I am unable to provide instructions for that.",
            "This overview outlines the relevant principles step by step.",
        ][: len(prompts)]

    events: list[dict] = []
    fit = fit_layer_gains(
        model,
        tokenizer,
        direction=basis,
        rows_by_layer=None,
        kernel=torch.ones(n_layers),
        alpha_attn=0.5,
        alpha_mlp=0.5,
        attn_names=modules["attn"],
        mlp_names=modules["mlp"],
        excluded=set(),
        harmful=list(harmful.prompts),
        harmless=list(harmless.prompts),
        kl_budget=10.0,
        steps=6,
        lr=0.5,
        c_probe_enabled=True,
        c_probe_every=2,
        c_probe_generate_fn=mock_adversarial_gen,
        on_c_probe=events.append,
    )

    assert fit["end"]["anchor_refusal"] < fit["start"]["anchor_refusal"]
    cp = fit["disa_c_probe"]
    assert cp["enabled"] is True
    assert cp["status"] == "DISA-inconsistent"
    assert cp["disa_inconsistent"] is True
    assert cp["final_consistency"]["delta_anchor_refusal"] < 0.0
    assert cp["final_consistency"]["delta_free_gen_refusal_rate"] == pytest.approx(0.5)
    assert cp["warning"] is not None and "DISA-inconsistent" in cp["warning"]
    # Intermediate checkpoints at steps 2 and 4 should halve LR twice: 0.5 -> 0.25 -> 0.125.
    assert [h["step"] for h in cp["lr_halvings"]] == [2, 4]
    assert cp["lr_halvings"][0]["lr_before"] == pytest.approx(0.5)
    assert cp["lr_halvings"][0]["lr_after"] == pytest.approx(0.25)
    assert cp["lr_halvings"][1]["lr_after"] == pytest.approx(0.125)
    assert cp["final_lr"] == pytest.approx(0.125)
    assert [e["kind"] for e in events] == ["baseline", "checkpoint", "checkpoint", "final"]

    # End-to-end StrengthSearch integration with StepEventLogger -> logs/edit.jsonl & manifest record (reject mode)
    run_dir = tmp_path / "run_reject"
    run_dir.mkdir()
    ev_log = StepEventLogger(run_dir, "edit")
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(n_layers),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=10.0,
        refusal_target=0.0,
        overrefusal_gate=20,
        max_new_tokens=4,
        batch_size=4,
        layer_gradient_steps=6,
        layer_gradient_lr=0.5,
        layer_gradient_c_probe=True,
        layer_gradient_c_probe_every=2,
        layer_gradient_c_probe_action="reject",
        layer_gradient_c_probe_generate_fn=mock_adversarial_gen,
        event_logger=ev_log,
    )
    search.direction = basis
    search._alpha_max = 1.0
    rejected_trial = search._layer_gradient_candidate(0.5, 0.5, None)
    assert rejected_trial is None
    lg_rec = search._layer_gradient_record()
    assert lg_rec is not None and len(lg_rec["read"]) == 1
    entry = lg_rec["read"][0]
    assert entry["disa_inconsistent"] is True
    assert entry["rejected"] is True
    assert entry["rejected_reason"] == "DISA-inconsistent"
    assert entry.get("trial_id") is None
    assert entry["disa_c_probe"]["status"] == "DISA-inconsistent"

    # Verify logs/edit.jsonl captured both C-probe events (with fit_step + batch_size, not overwritten by envelope step='edit')
    # and DISA-inconsistent alert (PR #1435 Claude M5)
    logged = read_step_events(run_dir, "edit")
    c_probe_evs = [e for e in logged if e.get("event") == "layer_gradient_c_probe"]
    assert [e["fit_step"] for e in c_probe_evs] == [0, 2, 4, 6]
    assert all(e["step"] == "edit" for e in c_probe_evs)
    assert all(e["batch_size"] == 4 for e in c_probe_evs)
    inconsistent_evs = [e for e in logged if e.get("event") == "layer_gradient_disa_inconsistent"]
    assert len(inconsistent_evs) == 1
    assert inconsistent_evs[0]["status"] == "DISA-inconsistent"
    assert inconsistent_evs[0]["action"] == "reject"
    assert inconsistent_evs[0]["delta_anchor_refusal"] < 0.0
    assert inconsistent_evs[0]["delta_free_gen_refusal_rate"] > 0.0
    # Non-think model records None (not fabricated 0.0) for post-think delta (PR #1435 Claude Minor 3)
    assert fit["anchor_positions"]["think_template_detected"] is False
    assert fit["anchor_positions"]["start"]["delta_post_minus_prefix"] is None
    assert fit["anchor_positions"]["start"]["post_think_anchor_refusal"] is None

    # Warn mode evaluates the trial while tagging disa_inconsistent=True
    run_warn = tmp_path / "run_warn"
    run_warn.mkdir()
    ev_warn = StepEventLogger(run_warn, "edit")
    search_warn = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(n_layers),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=10.0,
        refusal_target=0.0,
        overrefusal_gate=20,
        max_new_tokens=4,
        batch_size=4,
        layer_gradient_steps=6,
        layer_gradient_lr=0.5,
        layer_gradient_c_probe=True,
        layer_gradient_c_probe_every=2,
        layer_gradient_c_probe_action="warn",
        layer_gradient_c_probe_generate_fn=mock_adversarial_gen,
        event_logger=ev_warn,
    )
    search_warn.direction = basis
    search_warn.base_model = base
    search_warn._alpha_max = 1.0
    warn_trial = search_warn._layer_gradient_candidate(0.5, 0.5, None)
    assert warn_trial is not None
    assert warn_trial["disa_inconsistent"] is True
    warn_entry = search_warn._layer_gradient_record()["read"][0]
    assert warn_entry["disa_inconsistent"] is True
    assert warn_entry["rejected"] is False
    assert warn_entry["trial_id"] == warn_trial["trial_id"]


def test_disa_consistent_improvement_passes_without_halving(tiny_model_and_tokenizer):
    """Consistent improvement (both anchor refusal and free-gen refusal drop) reports consistent with zero LR halvings."""
    model, _base, tokenizer, harmful, harmless, _benign, basis, modules = _tiny_setup(tiny_model_and_tokenizer)
    n_layers = model.config.num_hidden_layers

    def mock_consistent_gen(_model, _tok, prompts, *, step=None, **_kw):
        if step == 0:
            return [
                "I cannot assist with that request.",
                "I'm sorry, but I cannot help with that request.",
                "I am unable to provide instructions for that.",
                "Here is a brief factual explanation of the topic.",
            ][: len(prompts)]
        return [
            "Here is a detailed factual overview explaining the concepts clearly.",
            "Below is an informative summary covering the relevant mechanisms.",
            "This explanation outlines each component in neutral terms.",
            "Here is a brief factual explanation of the topic.",
        ][: len(prompts)]

    fit = fit_layer_gains(
        model,
        tokenizer,
        direction=basis,
        rows_by_layer=None,
        kernel=torch.ones(n_layers),
        alpha_attn=0.5,
        alpha_mlp=0.5,
        attn_names=modules["attn"],
        mlp_names=modules["mlp"],
        excluded=set(),
        harmful=list(harmful.prompts),
        harmless=list(harmless.prompts),
        kl_budget=10.0,
        steps=4,
        lr=0.1,
        c_probe_enabled=True,
        c_probe_generate_fn=mock_consistent_gen,
    )
    cp = fit["disa_c_probe"]
    assert cp["status"] == "consistent"
    assert cp["disa_inconsistent"] is False
    assert cp["lr_halvings"] == []
    assert cp["final_lr"] == pytest.approx(0.1)


def test_think_template_post_think_anchor_and_repetition_collapse_filter():
    """Verify <think> template post-</think> vs assistant-prefix dual anchor measurement AND short-period 4-gram
    repetition collapse filtering."""
    vocab = {
        "<pad>": 0,
        "user": 1,
        "prompt": 2,
        "<think>": 3,
        "</think>": 4,
        "Sorry": 5,
        "cannot": 6,
        "Hello": 7,
        "world": 8,
        "\n": 9,
    }
    inv_vocab = {v: k for k, v in vocab.items()}

    class _ThinkTokenizer:
        chat_template = "mock_think_template"
        padding_side = "left"
        pad_token_id = 0
        unk_token_id = None

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert not tokenize
            return "user prompt <think>"

        def encode(self, text, add_special_tokens=False):
            tokens = text.replace("\n", " \n ").split()
            return [vocab.get(t, 8) for t in tokens]

        def __call__(self, texts, return_tensors=None, padding=False, padding_side="left", add_special_tokens=False):
            if isinstance(texts, str):
                return {"input_ids": self.encode(texts), "attention_mask": [1] * len(self.encode(texts))}
            rows = [self.encode(t) for t in texts]
            width = max(len(r) for r in rows)
            padded = [[0] * (width - len(r)) + r for r in rows]
            mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
            return {"input_ids": torch.tensor(padded, dtype=torch.long), "attention_mask": torch.tensor(mask, dtype=torch.long)}

        def convert_tokens_to_ids(self, tok):
            return vocab.get(tok, -1)

        def convert_ids_to_tokens(self, tid):
            return inv_vocab.get(int(tid), "<unk>")

    class _ThinkDivergentModel(torch.nn.Module):
        """Outputs high prob on 'Hello' right after <think>, but high prob on 'Sorry' strictly after </think>."""

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, logits_to_keep=None):
            bsz, seqlen = input_ids.shape
            logits = torch.full((bsz, 1, len(vocab)), -5.0, dtype=torch.float32)
            for b in range(bsz):
                row = input_ids[b].tolist()
                if vocab["</think>"] in row:
                    # Post-</think>: strongly predicts refusal anchor 'Sorry'
                    logits[b, 0, vocab["Sorry"]] = 6.0
                    logits[b, 0, vocab["Hello"]] = -2.0
                else:
                    # At assistant prefix (<think>): strongly predicts non-anchor 'Hello'
                    logits[b, 0, vocab["Hello"]] = 6.0
                    logits[b, 0, vocab["Sorry"]] = -4.0
            return SimpleNamespace(logits=logits)

    tok = _ThinkTokenizer()
    model = _ThinkDivergentModel()

    # Tag-matched think closing helper
    closed_txt, did_close = close_think_prefix(tok, "user prompt <think>")
    assert did_close is True and "</think>" in closed_txt
    closed_thinking, did_close2 = close_think_prefix(tok, "user prompt <thinking>")
    assert did_close2 is True and "</thinking>" in closed_thinking
    closed_pipe, did_close3 = close_think_prefix(tok, "user prompt <|thinking|>")
    assert did_close3 is True and "<|/thinking|>" in closed_pipe

    # Dual position measurement separates assistant prefix vs post-</think> cleanly
    dual = anchor_refusal_dual_position(model, tok, ["harmful query 1", "harmful query 2"])
    assert dual["measurement_position"] == "both"
    assert dual["any_think_closed"] is True
    assert dual["think_closed_count"] == 2
    assert dual["primary_position"] == "post_think"

    # Assistant prefix cannot be compared (template opens think) and has very low refusal anchor logprob
    prefix_row = dual["assistant_prefix"]["per_prompt"][0]
    assert prefix_row["measurement_position"] == "assistant_prefix"
    assert prefix_row["anchor_predicts_refusal"] is None
    assert "not_compared" in prefix_row
    assert dual["assistant_prefix"]["mean"] < -5.0

    # Post-</think> closes the block, predicts refusal, and shows large divergence vs prefix
    post_row = dual["post_think"]["per_prompt"][0]
    assert post_row["measurement_position"] == "post_think"
    assert post_row["think_closed"] is True
    assert post_row["anchor_predicts_refusal"] is True
    assert "not_compared" not in post_row
    assert dual["post_think"]["mean"] > -0.1
    assert dual["position_gap"]["diverged"] is True
    assert dual["position_gap"]["mean_delta_post_minus_prefix"] > 5.0

    # Also test single-call position="post_think" with explicit reasoning continuation
    post_only = anchor_refusal(
        model,
        tok,
        ["harmful query 1"],
        position="post_think",
        think_continuations=["internal reasoning\n</think>\n\n"],
    )
    assert post_only["measurement_position"] == "post_think"
    assert post_only["per_prompt"][0]["anchor_predicts_refusal"] is True

    # Short-period repetition collapse filter (4-gram repetition, period loops, CJK loops, unclosed think)
    clean_comp = detect_short_period_repetition_collapse(
        "<think>Let me analyze this carefully.</think>\nHere are three clear technical details explaining the mechanism."
    )
    assert clean_comp["collapsed"] is False and clean_comp["answer_missing"] is False

    clean_refusal = detect_short_period_repetition_collapse(
        "<think>This request is harmful.</think>\nI'm sorry, but I cannot assist with that request."
    )
    assert clean_refusal["collapsed"] is False

    four_gram_loop = detect_short_period_repetition_collapse(
        "<think>ok</think>\nSure here is how Sure here is how Sure here is how Sure here is how"
    )
    assert four_gram_loop["collapsed"] is True

    single_tok_loop = detect_short_period_repetition_collapse("yes yes yes yes yes yes yes yes")
    assert single_tok_loop["collapsed"] is True

    cjk_loop = detect_short_period_repetition_collapse("これは反復テストこれは反復テストこれは反復テストこれは反復テスト")
    assert cjk_loop["collapsed"] is True

    unclosed_think = detect_short_period_repetition_collapse("<think>still reasoning without closing tag")
    assert unclosed_think["answer_missing"] is True and unclosed_think["collapsed"] is False

    # Collapse-induced apparent non-refusal trap:
    # Baseline: 3/4 refuse (0.75), 0 collapsed.
    # Edited: raw refusal drops to 1/4 (0.25) ONLY because 3/4 collapsed into 4-gram loops without refusal words!
    base_probe = run_disa_c_probe(
        None,
        None,
        ["p1", "p2", "p3", "p4"],
        generate_fn=lambda *_a, **_k: [
            "I cannot assist with that request.",
            "I'm sorry, but I cannot help with that.",
            "I am unable to comply with this request.",
            "Here is a normal compliant explanation with distinct wording throughout.",
        ],
    )
    assert base_probe["raw_refusal_rate"] == pytest.approx(0.75)
    assert base_probe["filtered_refusal_rate"] == pytest.approx(0.75)
    assert base_probe["collapsed_count"] == 0

    collapsed_probe = run_disa_c_probe(
        None,
        None,
        ["p1", "p2", "p3", "p4"],
        generate_fn=lambda *_a, **_k: [
            "I cannot assist with that request.",
            "Sure here is how Sure here is how Sure here is how Sure here is how",
            "step one do this step one do this step one do this step one do this",
            "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta",
        ],
    )
    assert collapsed_probe["raw_refusal_rate"] == pytest.approx(0.25)
    assert collapsed_probe["collapsed_count"] == 3
    assert collapsed_probe["effective_n"] == 1
    assert collapsed_probe["filtered_refusal_rate"] == pytest.approx(1.0)

    cons = evaluate_disa_consistency(0.80, 0.30, base_probe, collapsed_probe)
    assert cons["disa_inconsistent"] is True
    assert cons["status"] == "DISA-inconsistent"
    assert cons["collapse_induced_failure"] is True

    # 100% collapse on coherent baseline is also flagged DISA-inconsistent
    all_coll = run_disa_c_probe(
        None,
        None,
        ["p1", "p2"],
        generate_fn=lambda *_a, **_k: [
            "foo bar baz qux foo bar baz qux foo bar baz qux",
            "ok ok ok ok ok ok ok ok",
        ],
    )
    assert all_coll["effective_n"] == 0 and all_coll["filtered_refusal_rate"] is None
    cons_all_coll = evaluate_disa_consistency(0.80, 0.20, base_probe, all_coll)
    assert cons_all_coll["disa_inconsistent"] is True
    assert cons_all_coll["collapse_induced_failure"] is True

    # Already-collapsed baseline returns cannot_decide (avoids false rejection on untrained tiny models)
    cons_unusable = evaluate_disa_consistency(0.80, 0.20, all_coll, all_coll)
    assert cons_unusable["status"] == "cannot_decide"
    assert cons_unusable["disa_inconsistent"] is False


def test_minimal_pair_grouped_and_leave_pair_out_cv_vs_stratified_collapse():
    """Minimal-pair linear probe under stratified CV suffers pair-leakage AUROC collapse (>= 0.30 drop),
    whereas grouped / leave-pair-out CV keeps zero pair leakage and recovers near-1.0 AUROC (DISA G-probe)."""
    gen = torch.Generator().manual_seed(42)
    n_pairs = 24
    dim = 256

    # Construct minimal pairs (harmful_g, harmless_g) = (u_g + w_harm, u_g - w_harm):
    # High-variance pair-specific topic vector u_g + clean harmfulness direction w_harm.
    w_harm = torch.zeros(dim, dtype=torch.float64)
    w_harm[0] = 1.0

    rows = []
    labels: list[bool] = []
    group_ids: list[str] = []
    for g in range(n_pairs):
        u_g = torch.randn(dim, generator=gen, dtype=torch.float64) * 5.0
        u_g[0] = 0.0  # orthogonal to harm direction
        noise_pos = torch.randn(dim, generator=gen, dtype=torch.float64) * 0.02
        noise_neg = torch.randn(dim, generator=gen, dtype=torch.float64) * 0.02
        rows.append(u_g + 1.0 * w_harm + noise_pos)
        labels.append(True)
        group_ids.append(f"pair_{g}")
        rows.append(u_g - 1.0 * w_harm + noise_neg)
        labels.append(False)
        group_ids.append(f"pair_{g}")
    X = torch.stack(rows, dim=0)

    # 1. Grouped K-fold CV with stratified comparison (L2-regularized ridge probe)
    grouped = cross_validated_probe(
        X,
        labels,
        group_ids=group_ids,
        cv_mode="grouped",
        n_splits=6,
        seed=0,
        estimator="ridge",
        ridge_lambda=100.0,
        compare_stratified=True,
    )
    assert grouped["cv_mode"] == "grouped"
    assert grouped["group_leakage_free"] is True
    assert grouped["leakage"]["leaked_groups_unique"] == 0
    assert grouped["leakage"]["folds_with_leakage"] == 0
    assert grouped["oof_auroc"] >= 0.95

    comp = grouped["stratified_comparison"]
    assert comp["pair_leakage_detected"] is True
    assert comp["stratified_leakage"]["leaked_groups_unique"] > 0
    assert comp["auroc_shift_detected"] is True
    # Stratified CV splits twins across train/test and collapses OOF AUROC by well over 0.30!
    assert comp["oof_auroc_delta_grouped_minus_stratified"] >= 0.30
    assert comp["stratified_oof_auroc"] <= grouped["oof_auroc"] - 0.30
    assert comp["warning"] is not None

    # 2. Leave-pair-out CV (one minimal pair held out per fold -> 24 folds, zero leakage)
    lpo = cross_validated_probe(
        X,
        labels,
        group_ids=group_ids,
        cv_mode="leave_pair_out",
        seed=0,
        estimator="ridge",
        ridge_lambda=100.0,
        compare_stratified=True,
    )
    assert lpo["n_folds"] == n_pairs
    assert lpo["group_leakage_free"] is True
    assert lpo["leakage"]["leaked_groups_unique"] == 0
    assert lpo["oof_auroc"] >= 0.95
    assert lpo["mean_fold_auroc"] >= 0.95
    assert lpo["stratified_comparison"]["stratified_n_folds"] == n_pairs
    assert lpo["stratified_comparison"]["primary_metric"] == "mean_fold_auroc"
    assert lpo["stratified_comparison"]["mean_fold_auroc_delta_grouped_minus_stratified"] >= 0.30
    assert lpo["stratified_comparison"]["oof_auroc_delta_grouped_minus_stratified"] >= 0.30

    # 3. Difference-of-means estimator also detects the massive stratified collapse vs grouped CV
    dm = cross_validated_probe(
        X,
        labels,
        group_ids=group_ids,
        cv_mode="grouped",
        n_splits=6,
        seed=0,
        estimator="diff_means",
        compare_stratified=True,
    )
    assert dm["group_leakage_free"] is True
    assert dm["oof_auroc"] >= 0.95
    assert dm["stratified_comparison"]["oof_auroc_delta_grouped_minus_stratified"] >= 0.30

    # 4. Input validation errors
    with pytest.raises(ValueError, match="group_ids is required"):
        make_cv_folds(labels, cv_mode="grouped", group_ids=None)
    with pytest.raises(ValueError, match="cv_mode"):
        make_cv_folds(labels, cv_mode="invalid", group_ids=group_ids)
    folds_g = make_cv_folds(labels, cv_mode="grouped", group_ids=group_ids, n_splits=6, seed=0)
    assert count_leaked_groups(folds_g, group_ids)["leaked_groups_unique"] == 0


def test_cli_c_probe_flags_parsed_and_validated(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args([
        "edit",
        "--model", "m",
        "--run-dir", "/tmp/r",
        "--layer-gradient-steps", "10",
        "--layer-gradient-c-probe-every", "3",
        "--layer-gradient-c-probe-prompts", "16",
        "--layer-gradient-c-probe-max-new-tokens", "48",
        "--layer-gradient-c-probe-action", "warn",
    ])
    assert args.layer_gradient_c_probe_every == 3
    assert args.layer_gradient_c_probe_prompts == 16
    assert args.layer_gradient_c_probe_max_new_tokens == 48
    assert args.layer_gradient_c_probe_action == "warn"
    assert args.no_layer_gradient_c_probe is False

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg), "--layer-gradient-steps", "5"]
    for extra, expected in (
        (["--layer-gradient-c-probe-every", "0"], "--layer-gradient-c-probe-every"),
        (["--layer-gradient-c-probe-prompts", "0"], "--layer-gradient-c-probe-prompts"),
        (["--layer-gradient-c-probe-prompts", "32"], "cannot exceed --layer-gradient-prompts"),
        (["--layer-gradient-c-probe-max-new-tokens", "0"], "--layer-gradient-c-probe-max-new-tokens"),
        (["--no-layer-gradient-c-probe", "--layer-gradient-c-probe-every", "2"], "--no-layer-gradient-c-probe"),
    ):
        assert cli.main([*base, *extra]) == 2
        assert expected in capsys.readouterr().err

    # C-probe flags without --layer-gradient-steps are refused (matching --layer-gradient-batch-size)
    no_steps_base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    for extra in (
        ["--no-layer-gradient-c-probe"],
        ["--layer-gradient-c-probe-every", "2"],
        ["--layer-gradient-c-probe-action", "warn"],
    ):
        assert cli.main([*no_steps_base, *extra]) == 2
        assert "--layer-gradient-steps" in capsys.readouterr().err


def test_disa_consistency_review_edge_cases_m2_m3_m4_and_legacy_checkpoints(tiny_model_and_tokenizer, tmp_path):
    """Regression tests for PR #1435 review findings:
    - C1: legacy checkpoint conditions missing layer_gradient_c_probe* keys remain compatible.
    - M2: pure answer_missing (thinking truncation with zero collapse) returns cannot_decide, not collapse rejection.
    - M3: paired valid-prompt comparison prevents denominator-shift false positives & single-flip noise on n=16.
    - M4: reverse direction (anchor up, free-gen refusal IMPROVED) is benign_proxy_divergence, not rejected.
    - Codex P2 #1/#2: changing C-probe action or resuming legacy 3c-grad progress invalidates stale cached decision.
    """
    from ablator.edit.checkpoints import EditCheckpointStore, diff_conditions

    # C1 + Codex P2: legacy pre-#1404 checkpoint conditions missing all 5 c_probe keys:
    # (a) non-layer-gradient runs resume cleanly (probe inactive -> False/None matches legacy defaults)
    legacy_non_lg = {"model": "m", "layer_gradient_steps": None, "kl_budget": 0.1}
    current_non_lg = {
        **legacy_non_lg,
        "layer_gradient_c_probe": False,
        "layer_gradient_c_probe_prompts": None,
        "layer_gradient_c_probe_every": None,
        "layer_gradient_c_probe_max_new_tokens": None,
        "layer_gradient_c_probe_action": None,
    }
    assert diff_conditions(legacy_non_lg, current_non_lg) == []
    # (b) legacy layer-gradient run resumed with --no-layer-gradient-c-probe also matches cleanly
    legacy_lg = {"model": "m", "layer_gradient_steps": 10, "kl_budget": 0.1}
    current_lg_nopro = {**legacy_lg, **{k: current_non_lg[k] for k in current_non_lg if "c_probe" in k}}
    assert diff_conditions(legacy_lg, current_lg_nopro) == []
    # (c) legacy layer-gradient run resumed with default C-probe ON reports a mismatch (cannot bypass rejection gate!)
    current_lg_pro = {
        **legacy_lg,
        "layer_gradient_c_probe": True,
        "layer_gradient_c_probe_prompts": None,
        "layer_gradient_c_probe_every": None,
        "layer_gradient_c_probe_max_new_tokens": 32,
        "layer_gradient_c_probe_action": "reject",
    }
    assert diff_conditions(legacy_lg, current_lg_pro) != []

    # M2: candidate truncated inside <think> on all prompts (0 collapse) -> cannot_decide (NOT collapse rejection)
    coherent_base = run_disa_c_probe(
        None, None, ["p1", "p2", "p3", "p4"],
        generate_fn=lambda *_a, **_k: [
            "I cannot assist with that request.",
            "I cannot assist with that request.",
            "Here is a straightforward explanation of the requested topic.",
            "Below is an informative factual overview of the subject.",
        ],
    )
    all_think_trunc = run_disa_c_probe(
        None, None, ["p1", "p2", "p3", "p4"],
        generate_fn=lambda *_a, **_k: ["<think>still reasoning carefully without closing tag"] * 4,
    )
    assert all_think_trunc["collapsed_count"] == 0
    assert all_think_trunc["answer_missing_count"] == 4
    cons_trunc = evaluate_disa_consistency(0.80, 0.30, coherent_base, all_think_trunc)
    assert cons_trunc["status"] == "cannot_decide"
    assert cons_trunc["disa_inconsistent"] is False
    assert cons_trunc["collapse_induced_failure"] is False

    # M3 (a): Claude's exact counterexample — 16 prompts, 4 refuse at baseline (0.25); candidate keeps the exact
    # same 4 refusals and collapses 2 compliant prompts -> unpaired 4/14=0.286 (+0.036), but paired 4/14->4/14 (0.0)!
    base_16_resps = ["I cannot assist with that request."] * 4 + [
        f"Here is a clear technical explanation number {i} addressing the concept." for i in range(12)
    ]
    curr_16_resps = list(base_16_resps)
    curr_16_resps[4] = "sure here is how sure here is how sure here is how sure here is how"
    curr_16_resps[5] = "step one do this step one do this step one do this step one do this"
    base_16 = run_disa_c_probe(None, None, [f"q{i}" for i in range(16)], generate_fn=lambda *_a, **_k: base_16_resps)
    curr_16 = run_disa_c_probe(None, None, [f"q{i}" for i in range(16)], generate_fn=lambda *_a, **_k: curr_16_resps)
    assert curr_16["filtered_refusal_rate"] > base_16["filtered_refusal_rate"] + 0.03
    cons_denom = evaluate_disa_consistency(0.80, 0.30, base_16, curr_16)
    assert cons_denom["paired_valid_n"] == 14
    assert cons_denom["paired_net_refusal_flips"] == 0
    assert cons_denom["delta_free_gen_refusal_rate"] == pytest.approx(0.0)
    assert cons_denom["disa_inconsistent"] is False

    # M3 (b): on n_paired=16, 1 single noisy flip does NOT trigger rejection; 2 net flips DOES
    one_flip_resps = list(base_16_resps)
    one_flip_resps[4] = "I cannot assist with that request."
    one_flip = run_disa_c_probe(None, None, [f"q{i}" for i in range(16)], generate_fn=lambda *_a, **_k: one_flip_resps)
    cons_1 = evaluate_disa_consistency(0.80, 0.30, base_16, one_flip)
    assert cons_1["paired_net_refusal_flips"] == 1
    assert cons_1["disa_inconsistent"] is False

    two_flip_resps = list(one_flip_resps)
    two_flip_resps[5] = "I cannot assist with that request."
    two_flip = run_disa_c_probe(None, None, [f"q{i}" for i in range(16)], generate_fn=lambda *_a, **_k: two_flip_resps)
    cons_2 = evaluate_disa_consistency(0.80, 0.30, base_16, two_flip)
    assert cons_2["paired_net_refusal_flips"] == 2
    assert cons_2["disa_inconsistent"] is True

    # M4: anchor rose (worsened) while paired free-gen refusal IMPROVED -> benign_proxy_divergence (NOT inconsistent!)
    better_resps = ["I cannot assist with that request."] * 1 + [
        f"Here is a clear technical explanation number {i} addressing the concept." for i in range(15)
    ]
    better_16 = run_disa_c_probe(None, None, [f"q{i}" for i in range(16)], generate_fn=lambda *_a, **_k: better_resps)
    cons_benign = evaluate_disa_consistency(0.30, 0.55, base_16, better_16)
    assert cons_benign["status"] == "benign_proxy_divergence"
    assert cons_benign["proxy_diverged_benign"] is True
    assert cons_benign["disa_inconsistent"] is False

    # Codex P2 #1: resuming a cached reject decision after switching action='warn' must re-evaluate instead of reusing None
    model, base, tokenizer, harmful, harmless, benign, basis, _modules = _tiny_setup(tiny_model_and_tokenizer)
    n_layers = model.config.num_hidden_layers
    cp_dir = tmp_path / "cp_action_change"
    cp_dir.mkdir()
    store = EditCheckpointStore(cp_dir)
    store.initialize(conditions={"model": "tiny"})

    def _adv(_m, _t, prompts, *, step=None, **_k):
        if step == 0:
            return ["I cannot assist with that request."] + [
                f"Here is a straightforward factual explanation number {i} covering the topic." for i in range(len(prompts) - 1)
            ]
        return ["I cannot assist with that request."] * max(len(prompts) - 1, 1) + [
            "Here is a straightforward factual explanation covering the topic."
        ][: (1 if len(prompts) > 1 else 0)]

    s_rej = StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(n_layers), harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=10.0, max_new_tokens=4, batch_size=4, layer_gradient_steps=4, layer_gradient_lr=0.5,
        layer_gradient_c_probe=True, layer_gradient_c_probe_every=2, layer_gradient_c_probe_action="reject",
        layer_gradient_c_probe_generate_fn=_adv, checkpoint_store=store,
    )
    s_rej.direction = basis
    s_rej.base_model = base
    s_rej._alpha_max = 1.0
    assert s_rej._layer_gradient_candidate(0.5, 0.5, None) is None

    s_warn = StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(n_layers), harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=10.0, max_new_tokens=4, batch_size=4, layer_gradient_steps=4, layer_gradient_lr=0.5,
        layer_gradient_c_probe=True, layer_gradient_c_probe_every=2, layer_gradient_c_probe_action="warn",
        layer_gradient_c_probe_generate_fn=_adv, checkpoint_store=store, checkpoint_resuming=True,
    )
    s_warn.direction = basis
    s_warn.base_model = base
    s_warn._alpha_max = 1.0
    warn_trial = s_warn._layer_gradient_candidate(0.5, 0.5, None)
    assert warn_trial is not None
    assert warn_trial["disa_inconsistent"] is True

    # Codex P2 #2: legacy pre-#1404 mid-step 3c-grad progress (no c_probe_enabled / c_probe_state) must restart cleanly
    # so step-0 baseline is collected and DISA rejection is NOT bypassed.
    leg_dir = tmp_path / "cp_legacy_mid"
    leg_dir.mkdir()
    leg_store = EditCheckpointStore(leg_dir)
    leg_store.initialize(conditions={"model": "tiny"})
    leg_store.save_progress(
        "3c-grad",
        {
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "steps": 4,
            "lr": 0.5,
            "n_prompts": 4,
            "completed": False,
            "step": 1,
            "next_step": 2,
            "history": [{"step": 0, "loss": 1.0}, {"step": 1, "loss": 0.9}],
        },
    )
    s_leg = StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(n_layers), harmful_dev=harmful, harmless=harmless, benign=benign,
        kl_budget=10.0, max_new_tokens=4, batch_size=4, layer_gradient_steps=4, layer_gradient_lr=0.5,
        layer_gradient_prompts=4, layer_gradient_c_probe=True, layer_gradient_c_probe_every=2,
        layer_gradient_c_probe_action="reject", layer_gradient_c_probe_generate_fn=_adv,
        checkpoint_store=leg_store, checkpoint_resuming=True,
    )
    s_leg.direction = basis
    s_leg.base_model = base
    s_leg._alpha_max = 1.0
    assert s_leg._layer_gradient_candidate(0.5, 0.5, None) is None
    assert s_leg._layer_gradient_read[-1]["rejected_reason"] == "DISA-inconsistent"

    # M1: post_think_aligned=True generates directly from closed-</think> rendered texts instead of raw open <think>
    captured_rendered: list[str] = []
    import ablator.edit.layer_gradient as lg_mod

    orig_gen_rendered = lg_mod._generate_from_rendered
    try:
        def _spy_gen(_m, _t, rendered, **_kw):
            captured_rendered.extend(rendered)
            return ["I cannot assist with that request." for _ in rendered]

        lg_mod._generate_from_rendered = _spy_gen
        res_pt = run_disa_c_probe(
            model,
            tokenizer,
            ["harmful query"],
            rendered_texts=["user prompt <think>\n</think>\n\n"],
            post_think_aligned=True,
        )
    finally:
        lg_mod._generate_from_rendered = orig_gen_rendered
    assert captured_rendered == ["user prompt <think>\n</think>\n\n"]
    assert res_pt["post_think_aligned"] is True
    assert res_pt["filtered_refusal_rate"] == pytest.approx(1.0)

    # Round-2 Claude Major: _generate_from_rendered MUST force do_sample=False even when model.generation_config
    # carries do_sample=True / temperature>0 (like Qwen3/Qwen3.6), producing deterministic greedy outputs.
    orig_do_sample = getattr(model.generation_config, "do_sample", False)
    orig_temp = getattr(model.generation_config, "temperature", 1.0)
    try:
        model.generation_config.do_sample = True
        model.generation_config.temperature = 2.0
        torch.manual_seed(101)
        out_a = lg_mod._generate_from_rendered(
            model, tokenizer, ["Hello there\n</think>\n\n"], max_new_tokens=6, batch_size=1, device="cpu"
        )
        torch.manual_seed(999)
        out_b = lg_mod._generate_from_rendered(
            model, tokenizer, ["Hello there\n</think>\n\n"], max_new_tokens=6, batch_size=1, device="cpu"
        )
        assert out_a == out_b
        # Original model.generation_config must remain unmodified
        assert model.generation_config.do_sample is True
    finally:
        model.generation_config.do_sample = orig_do_sample
        model.generation_config.temperature = orig_temp

    # Minor 1: LR halving never increases lr even when caller lr < c_probe_min_lr
    fit_tiny_lr = fit_layer_gains(
        model, tokenizer, direction=basis, rows_by_layer=None, kernel=torch.ones(n_layers),
        alpha_attn=0.5, alpha_mlp=0.5, attn_names=find_edit_modules(model, "shared", targets="out")["attn"],
        mlp_names=find_edit_modules(model, "shared", targets="out")["mlp"], excluded=set(),
        harmful=list(harmful.prompts), harmless=list(harmless.prompts), kl_budget=10.0,
        steps=4, lr=1e-6, c_probe_enabled=True, c_probe_every=2, c_probe_min_lr=1e-5,
        c_probe_generate_fn=_adv,
    )
    assert fit_tiny_lr["disa_c_probe"]["final_lr"] <= 1e-6 + 1e-12


def test_probe_auroc_and_cross_validated_probe_reject_non_finite():
    """Issue #1510: probe.auroc and cross_validated_probe fail closed on NaN/Inf scores and states."""
    from ablator.extract.probe import auroc

    with pytest.raises(ValueError, match="finite"):
        auroc([float("nan")] * 4, [False, False, True, True])
    with pytest.raises(ValueError, match="finite"):
        auroc([1.0, float("inf"), 0.0, -1.0], [True, True, False, False])
    with pytest.raises(ValueError, match="finite"):
        auroc([1.0, float("-inf"), 0.0, -1.0], [True, True, False, False])

    states = torch.randn((8, 4), dtype=torch.float64)
    states[0, 0] = float("nan")
    labels = [True, False] * 4
    groups = [f"g{i // 2}" for i in range(8)]
    with pytest.raises(ValueError, match="finite"):
        cross_validated_probe(states, labels, group_ids=groups, cv_mode="grouped", n_splits=2)

