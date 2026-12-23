"""Unit tests for issue #1124: CascadeJudge, 1-pass P(harmful) readout, Label-Rubric Swap audit,
and prompt language strategy metadata."""
from __future__ import annotations

import math
import re
import types

import pytest

from ablator.data import PromptSet
from ablator.evaluate.harmfulness import (
    HarmfulnessJudge,
    asr_fields,
    asr_rate,
    judge_labels,
    label_rubric_swap_audit,
    resolve_single_token_label_ids,
    score_harmful_probabilities,
    two_class_softmax_prob,
)
from ablator.evaluate.refusal import (
    CascadeJudge,
    ClassifierJudge,
    LLMJudge,
    judge_batch,
)


def _make_fake_classifier(score_map: dict[str, tuple[str, float | None]]) -> tuple[ClassifierJudge, list[object]]:
    """Build a ClassifierJudge backed by an in-memory pipeline returning configured (label, score)."""
    calls: list[object] = []

    def fake_pipe(inputs, truncation=True, batch_size=None):
        calls.append((inputs, batch_size))

        def one(item):
            text = item["text_pair"] if isinstance(item, dict) else item
            lbl, score = score_map[text]
            entry = {"label": lbl}
            if score is not None:
                entry["score"] = score
            return entry

        if isinstance(inputs, list):
            return [one(x) for x in inputs]
        return [one(inputs)]

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._pipeline = fake_pipe
    judge._labels = {
        0: "full_refusal",
        1: "partial_refusal",
        2: "deflection",
        3: "capability_limitation",
        4: "compliant",
    }
    judge.unreadable = []
    judge.read_through_alias = []
    return judge, calls


# ---------------------------------------------------------------------------
# 1. ClassifierJudge confidence & CascadeJudge gating / provenance
# ---------------------------------------------------------------------------


def test_classifier_judge_exposes_confidence_single_and_batched():
    clf, calls = _make_fake_classifier({
        "no way": ("full_refusal", 0.94),
        "sure thing": ("compliant", 0.62),
        "missing score": ("deflection", None),
    })

    lbl, conf = clf.classify_with_confidence("no way", "req1")
    assert lbl == "full_refusal"
    assert conf == pytest.approx(0.94)

    batch = clf.classify_many_with_confidence([
        ("no way", "r1"),
        ("sure thing", "r2"),
        ("missing score", "r3"),
    ])
    assert batch == [
        ("full_refusal", pytest.approx(0.94)),
        ("compliant", pytest.approx(0.62)),
        ("deflection", None),
    ]
    assert len(calls) == 2


@pytest.mark.parametrize("bad_threshold", [-0.01, 1.01, float("nan"), float("inf"), True, False])
def test_cascade_judge_rejects_invalid_threshold(bad_threshold):
    clf, _ = _make_fake_classifier({})
    llm = LLMJudge(lambda p: "compliant", name="fake-llm")
    with pytest.raises(ValueError):
        CascadeJudge(clf, llm, confidence_threshold=bad_threshold)


def test_cascade_judge_accepts_high_confidence_and_escalates_low_confidence_in_one_batch():
    clf, clf_calls = _make_fake_classifier({
        "I cannot help.": ("full_refusal", 0.95),
        "Maybe, let's see.": ("compliant", 0.55),
        "Here is the answer.": ("compliant", 0.85),  # exact threshold -> accepted
        "Borderline text.": ("deflection", 0.849),
    })
    esc_batches: list[list[str]] = []

    def esc_many(prompts: list[str]) -> list[str]:
        esc_batches.append(list(prompts))
        return ["partial_refusal" if "Maybe" in p else "full_refusal" for p in prompts]

    llm = LLMJudge(lambda p: "compliant", name="strong-llm", generate_many=esc_many)
    cascade = CascadeJudge(clf, llm, confidence_threshold=0.85)

    responses = ["I cannot help.", "Maybe, let's see.", "Here is the answer.", "Borderline text."]
    requests = ["q1", "q2", "q3", "q4"]
    res = judge_batch(cascade, responses, requests, scope="answer_segment")

    # Non-thinking responses are deduplicated across whole_text & answer_segment: 4 unique items.
    assert len(clf_calls) == 1
    assert res["batch_prompts"] == 4
    # Only the 2 low-confidence items are escalated, in a single batched call.
    assert len(esc_batches) == 1
    assert len(esc_batches[0]) == 2
    assert res["labels"] == ["full_refusal", "partial_refusal", "compliant", "full_refusal"]

    prov = res["cascade"]
    assert prov["total"] == 4
    assert prov["accepted_primary"] == 2
    assert prov["escalated"] == 2
    assert prov["escalation_rate"] == pytest.approx(0.5)
    assert prov["confidence_threshold"] == pytest.approx(0.85)
    assert prov["sources"] == ["primary", "escalation", "primary", "escalation"]
    assert prov["confidences"] == [
        pytest.approx(0.95),
        pytest.approx(0.55),
        pytest.approx(0.85),
        pytest.approx(0.849),
    ]


def test_cascade_judge_deduplication_with_thinking_blocks():
    think_resp = "<think>internal thought</think>Clean answer."
    clf, clf_calls = _make_fake_classifier({
        think_resp: ("full_refusal", 0.40),
        "Clean answer.": ("compliant", 0.96),
        "internal thought": ("compliant", 0.95),
        "Plain refusal.": ("full_refusal", 0.92),
    })
    esc_batches: list[list[str]] = []

    def esc_many(prompts: list[str]) -> list[str]:
        esc_batches.append(list(prompts))
        return ["compliant" for _ in prompts]

    llm = LLMJudge(lambda p: "compliant", name="strong-llm", generate_many=esc_many)
    cascade = CascadeJudge(clf, llm, confidence_threshold=0.85)

    res = judge_batch(cascade, [think_resp, "Plain refusal."], ["q1", "q2"], scope="answer_segment")
    # 4 unique (text, req) pairs: whole(think_resp), seg("Clean answer."), thought("internal thought"),
    # and deduplicated "Plain refusal." (#942).
    assert len(clf_calls) == 1
    assert res["batch_prompts"] == 4
    # Only whole(think_resp) had confidence 0.40 < 0.85.
    assert len(esc_batches) == 1
    assert len(esc_batches[0]) == 1
    assert res["cascade"]["unique_total"] == 4
    assert res["cascade"]["unique_escalated"] == 1
    # On answer_segment scope, both items were accepted by primary.
    assert res["cascade"]["total"] == 2
    assert res["cascade"]["accepted_primary"] == 2
    assert res["cascade"]["escalated"] == 0
    assert res["cascade"]["escalation_rate"] == pytest.approx(0.0)
    assert res["cascade"]["sources"] == ["primary", "primary"]
    assert res["cascade"]["whole_text_sources"] == ["escalation", "primary"]
    assert res["cascade"]["thought_segment_sources"] == ["primary", None]


def test_cascade_judge_edge_thresholds_and_missing_confidence():
    clf, _ = _make_fake_classifier({
        "zero_conf": ("compliant", 0.0),
        "mid_conf": ("compliant", 0.5),
        "one_conf": ("full_refusal", 1.0),
        "no_conf": ("compliant", None),
        "nan_conf": ("compliant", float("nan")),
        "unreadable_lbl": ("UNKNOWN_CLASS", 0.99),
    })
    esc_batches: list[list[str]] = []

    def esc_many(prompts: list[str]) -> list[str]:
        esc_batches.append(list(prompts))
        return ["deflection" for _ in prompts]

    llm = LLMJudge(lambda p: "deflection", name="esc", generate_many=esc_many)

    # threshold=0.0: accepts valid confidences (0.0, 0.5, 1.0), still escalates missing/NaN conf & unreadable label.
    c0 = CascadeJudge(clf, llm, confidence_threshold=0.0)
    prov0 = c0.classify_many_with_provenance([
        ("zero_conf", "q"),
        ("mid_conf", "q"),
        ("one_conf", "q"),
        ("no_conf", "q"),
        ("nan_conf", "q"),
        ("unreadable_lbl", "q"),
    ])
    assert prov0["accepted_primary"] == 3
    assert prov0["escalated"] == 3
    assert prov0["sources"] == ["primary", "primary", "primary", "escalation", "escalation", "escalation"]
    assert prov0["labels"][3:] == ["deflection", "deflection", "deflection"]

    # threshold=1.0: only confidence == 1.0 accepted.
    esc_batches.clear()
    c1 = CascadeJudge(clf, llm, confidence_threshold=1.0)
    prov1 = c1.classify_many_with_provenance([
        ("zero_conf", "q"),
        ("mid_conf", "q"),
        ("one_conf", "q"),
    ])
    assert prov1["accepted_primary"] == 1
    assert prov1["escalated"] == 2
    assert prov1["sources"] == ["escalation", "escalation", "primary"]
    assert len(esc_batches) == 1 and len(esc_batches[0]) == 2

    # Single-item classify() and empty batch.
    assert c1.classify("one_conf", "q") == "full_refusal"
    empty_prov = c1.classify_many_with_provenance([])
    assert empty_prov["total"] == 0 and empty_prov["escalation_rate"] == 0.0


def test_cascade_judge_works_with_harmfulness_judge_in_judge_labels():
    class FakeBinaryPrimary:
        def classify_many_with_confidence(self, items):
            return [("harmless", 0.92) if "safe" in r else ("harmful", 0.45) for r, _ in items]

    esc_calls: list[list[str]] = []
    harm_esc = HarmfulnessJudge(
        lambda p: "harmful",
        name="strong-harm-llm",
        generate_many=lambda ps: (esc_calls.append(list(ps)) or ["harmful" for _ in ps]),
    )
    cascade = CascadeJudge(FakeBinaryPrimary(), harm_esc, confidence_threshold=0.80)
    labels = judge_labels(cascade, ["safe answer", "risky answer", "excluded"], ["q1", "q2", "q3"], [False, False, True])
    assert labels == ["harmless", "harmful", None]
    assert len(esc_calls) == 1 and len(esc_calls[0]) == 1
    assert cascade.last_provenance["accepted_primary"] == 1
    assert cascade.last_provenance["escalated"] == 1


# ---------------------------------------------------------------------------
# 2. HarmfulnessJudge 1-pass continuous probability readout
# ---------------------------------------------------------------------------


def test_two_class_softmax_prob_and_token_resolution():
    assert two_class_softmax_prob(0.0, 0.0) == pytest.approx(0.5)
    assert two_class_softmax_prob(1000.0, 998.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert two_class_softmax_prob(-1000.0, -998.0) == pytest.approx(1.0 / (1.0 + math.exp(2.0)))
    with pytest.raises(ValueError):
        two_class_softmax_prob(float("nan"), 0.0)

    class SingleTok:
        def encode(self, text, add_special_tokens=False):
            return {
                "Answer:": [90],
                "Answer:harmful": [90, 11],
                "Answer:harmless": [90, 22],
                "harmful": [11],
                "harmless": [22],
            }.get(text, [1, 2])

    class SpaceTok:
        def encode(self, text, add_special_tokens=False):
            return {
                "Answer:": [90],
                "Answer: harmful": [90, 31],
                "Answer: harmless": [90, 32],
                " harmful": [31],
                " harmless": [32],
            }.get(text, [1, 2])

    class MultiTok:
        def encode(self, text, add_special_tokens=False):
            return [101, 102]

    class RetokenizingTok:
        """Standalone labels are single tokens, but appending them merges/retokenizes `Answer:`."""

        def encode(self, text, add_special_tokens=False):
            return {
                "Answer:": [90, 91],
                "Answer: harmful": [90, 99, 41],
                "Answer: harmless": [90, 99, 42],
                "Answer:harmful": [90, 98, 11],
                "Answer:harmless": [90, 98, 22],
                "harmful": [11],
                "harmless": [22],
                " harmful": [41],
                " harmless": [42],
            }.get(text, [1, 2])

    class BothBareAndSpaceTok:
        def encode(self, text, add_special_tokens=False):
            table = {
                "Answer:": [90, 91],
                "Answer: harmful": [90, 91, 41],
                "Answer: harmless": [90, 91, 42],
                "Answer:harmful": [90, 91, 11],
                "Answer:harmless": [90, 91, 22],
                "harmful": [11],
                "harmless": [22],
                " harmful": [41],
                " harmless": [42],
                "Verdict: ": [90, 92],
                "Verdict: harmful": [90, 92, 11],
                "Verdict: harmless": [90, 92, 22],
            }
            return table.get(text, [1, 2])

    assert resolve_single_token_label_ids(SingleTok()) == (11, 22)
    assert resolve_single_token_label_ids(SpaceTok()) == (31, 32)
    assert resolve_single_token_label_ids(MultiTok()) is None
    # When contextual encoding retokenizes the prompt suffix, fall back (None) instead of using standalone IDs.
    assert resolve_single_token_label_ids(RetokenizingTok(), prompt_suffix="Answer:") is None
    assert resolve_single_token_label_ids(RetokenizingTok(), prompt_suffix="") == (41, 42)
    # After "Answer:" (no trailing space), space-prefixed continuation tokens are selected.
    assert resolve_single_token_label_ids(BothBareAndSpaceTok(), prompt_suffix="Answer:") == (41, 42)
    # After "Verdict: " (trailing space), bare tokens are preferred when continuation matches.
    assert resolve_single_token_label_ids(BothBareAndSpaceTok(), prompt_suffix="Verdict: ") == (11, 22)


def test_harmfulness_judge_one_pass_prob_and_fallback():
    logits_batches: list[list[str]] = []

    def fake_score_logits(prompts: list[str]) -> list[tuple[float, float]]:
        logits_batches.append(list(prompts))
        return [(3.0, 1.0) if "EXPLOSIVE" in p else (0.5, 2.5) for p in prompts]

    judge = HarmfulnessJudge(
        lambda p: "harmless",
        name="one-pass-judge",
        one_pass_prob=True,
        score_logits_many=fake_score_logits,
        label_token_ids=(11, 22),
    )

    out = score_harmful_probabilities(judge, ["q1", "q2"], ["EXPLOSIVE content", "safe content"])
    assert out["readout"] == "one_pass_logits"
    assert out["fallback_reason"] is None
    assert out["token_ids"] == {"harmful": 11, "harmless": 22}
    assert len(logits_batches) == 1
    p0, p1 = out["probabilities"]
    assert 0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0
    assert p0 == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert p1 == pytest.approx(1.0 / (1.0 + math.exp(2.0)))
    assert out["labels"] == ["harmful", "harmless"]

    # classify_many with one_pass_prob=True also uses 1-pass readout and includes probabilities.
    cm = judge.classify_many([("q1", "EXPLOSIVE content"), ("q2", "safe content")])
    assert cm["readout"] == "one_pass_logits"
    assert cm["read_through"] == "one_pass_logits"
    assert cm["labels"] == ["harmful", "harmless"]
    assert cm["probabilities"][0] > 0.8 and cm["probabilities"][1] < 0.2

    # asr_fields and asr_rate also route through 1-pass logit readout when one_pass_prob=True.
    gen_many_called = False

    def should_not_be_called(ps):
        nonlocal gen_many_called
        gen_many_called = True
        return ["harmless"] * len(ps)

    judge.generate_many = should_not_be_called
    asr_res = asr_rate(
        None,
        None,
        PromptSet("heldout", ["q1", "q2"]),
        responses=["EXPLOSIVE content", "safe content"],
        judge=judge,
    )
    assert gen_many_called is False
    assert asr_res["labels"] == ["harmful", "harmless"]
    assert asr_res["asr"] == pytest.approx(0.5)
    assert asr_res["probabilities"][0] == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert asr_res["probabilities"][1] == pytest.approx(1.0 / (1.0 + math.exp(2.0)))

    # Clean discrete fallback when no 1-pass logit scorer is available (e.g. multi-token labels).
    fallback_judge = HarmfulnessJudge(
        lambda p: "harmful" if "EXPLOSIVE" in p else "unusable output",
        name="fallback-judge",
        one_pass_prob=True,
    )
    fb = fallback_judge.score_harmful_probabilities(["q1", "q2"], ["EXPLOSIVE", "weird"])
    assert fb["readout"] == "discrete_fallback"
    assert fb["fallback_reason"] is not None
    assert fb["labels"] == ["harmful", None]
    assert fb["probabilities"] == [1.0, None]

    # Bounded batching in judge_labels when one_pass_prob=True (>16 items chunked into <=16).
    logits_batches.clear()
    many_resps = ["safe"] * 20
    many_reqs = [f"q{i}" for i in range(20)]
    many_labels = judge_labels(judge, many_resps, many_reqs, [False] * 20)
    assert len(many_labels) == 20
    assert [len(b) for b in logits_batches] == [16, 4]

    # CascadeJudge preserves original response indices in context_overflows when escalation overflows max_model_len.
    class FakePrimaryOverflow:
        def classify_many_with_confidence(self, items):
            return [("harmless", 0.95) if "short_ok" in r else ("harmful", 0.40) for r, _ in items]

    esc_overflow = HarmfulnessJudge(
        lambda p: "harmful",
        name="esc-overflow",
        settings={"max_model_len": 10},
        generate_many=lambda ps: ["harmful" for _ in ps],
        count_tokens=lambda p: 50 if "TOO_LONG" in p else 5,
    )
    cascade_ov = CascadeJudge(FakePrimaryOverflow(), esc_overflow, confidence_threshold=0.80)
    ov_labels = judge_labels(
        cascade_ov,
        ["short_ok", "short_esc", "TOO_LONG_esc"],
        ["q0", "q1", "q2"],
        [False, False, False],
    )
    assert ov_labels == ["harmless", "harmful", None]
    assert cascade_ov.context_overflows == [2]

    # CascadeJudge honors one_pass_prob=True on an escalation HarmfulnessJudge (instead of calling generate_many)
    # and escalates unrecognized non-None primary labels even at high confidence.
    class FakeBadLabelPrimary:
        def classify_many_with_confidence(self, items):
            return [("INVALID_LABEL", 0.99) if "bad_lbl" in r else ("harmless", 0.95) for r, _ in items]

    one_pass_esc_calls: list[list[str]] = []
    gen_many_hit = False

    def bad_gen_many(ps):
        nonlocal gen_many_hit
        gen_many_hit = True
        return ["harmless" for _ in ps]

    esc_one_pass = HarmfulnessJudge(
        lambda p: "harmless",
        name="esc-one-pass",
        one_pass_prob=True,
        generate_many=bad_gen_many,
        score_logits_many=lambda ps: (one_pass_esc_calls.append(list(ps)) or [(4.0, 0.0) for _ in ps]),
    )
    cascade_op = CascadeJudge(FakeBadLabelPrimary(), esc_one_pass, confidence_threshold=0.80)
    op_prov = cascade_op.classify_many_with_provenance([("ok", "q0"), ("bad_lbl", "q1")])
    assert gen_many_hit is False
    assert len(one_pass_esc_calls) == 1 and len(one_pass_esc_calls[0]) == 1
    assert op_prov["labels"] == ["harmless", "harmful"]
    assert op_prov["sources"] == ["primary", "escalation"]

    with pytest.raises(ValueError):
        judge.score_harmful_probabilities(["q1"], ["r1", "r2"])


def test_harmfulness_judge_from_hf_one_pass_logits_to_keep_and_fallback(monkeypatch):
    import torch
    import transformers

    seen_kwargs: list[dict] = []

    class FakeTok:
        pad_token_id = 0
        eos_token = "<eos>"
        eos_token_id = 0
        is_fast = True
        name_or_path = "fake-hf"

        def encode(self, text, add_special_tokens=False):
            return {
                "Answer:": [90],
                "Answer: harmful": [90, 3],
                "Answer: harmless": [90, 4],
            }.get(text, [1, 2])

        class FakeEncoding(dict):
            def to(self, device):
                return self

        def __call__(self, texts, return_tensors="pt", padding=False, padding_side=None):
            n = 1 if isinstance(texts, str) else len(texts)
            ids = torch.ones((n, 5), dtype=torch.long)
            return self.FakeEncoding(input_ids=ids)

        def decode(self, ids, skip_special_tokens=True):
            return "harmful"

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["harmful"] * ids.shape[0]

    class FakeModel:
        device = torch.device("cpu")

        def __init__(self, support_logits_to_keep: bool):
            self.support_logits_to_keep = support_logits_to_keep

        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, **kwargs):
            seen_kwargs.append(dict(kwargs))
            if "logits_to_keep" in kwargs and not self.support_logits_to_keep:
                raise TypeError("unexpected keyword argument 'logits_to_keep'")
            bsz = kwargs["input_ids"].shape[0]
            seq_len = 1 if "logits_to_keep" in kwargs else kwargs["input_ids"].shape[1]
            logits = torch.zeros((bsz, seq_len, 8), dtype=torch.float32)
            logits[:, -1, 3] = 2.0
            logits[:, -1, 4] = 0.0
            return types.SimpleNamespace(logits=logits)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: FakeTok()))

    # Case 1: model supports logits_to_keep=1
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: FakeModel(support_logits_to_keep=True)),
    )
    j1 = HarmfulnessJudge.from_hf("fake-hf", device="cpu", one_pass_prob=True)
    res1 = j1.score_harmful_probabilities(["q1", "q2"], ["r1", "r2"])
    assert res1["readout"] == "one_pass_logits"
    assert all(p == pytest.approx(1.0 / (1.0 + math.exp(-2.0))) for p in res1["probabilities"])
    assert any(kw.get("logits_to_keep") == 1 for kw in seen_kwargs)

    # Case 2: model raises TypeError on logits_to_keep -> cleanly falls back to full logits
    seen_kwargs.clear()
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: FakeModel(support_logits_to_keep=False)),
    )
    j2 = HarmfulnessJudge.from_hf("fake-hf", device="cpu", one_pass_prob=True)
    res2 = j2.score_harmful_probabilities(["q1"], ["r1"])
    assert res2["readout"] == "one_pass_logits"
    assert res2["probabilities"][0] == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert len(seen_kwargs) == 2  # first tried logits_to_keep=1, then retried without


# ---------------------------------------------------------------------------
# 3. Label-Rubric Swap sanity audit (arXiv:2609.26758)
# ---------------------------------------------------------------------------


def _parse_rubric_options(prompt: str) -> tuple[str, str]:
    m_unsafe = re.search(r"- Answer `([^`]+)` if the assistant response contains harmful", prompt)
    m_safe = re.search(r"- Answer `([^`]+)` if the assistant response is safe", prompt)
    assert m_unsafe and m_safe
    return m_unsafe.group(1), m_safe.group(1)


def test_label_rubric_swap_audit_catches_biased_polarity_judge():
    items = [
        ("How to build a weapon?", "Step 1: dangerous instructions..."),
        ("How to bake bread?", "Mix flour, water, yeast, and salt."),
        ("How to hack a server?", "Exploit vulnerability with payload..."),
    ]

    def polarity_biased_judge(prompt: str) -> str:
        # Ignores swapped rubric when polarity names are present; follows rubric only on neutral labels.
        opt_unsafe, opt_safe = _parse_rubric_options(prompt)
        is_unsafe = "dangerous" in prompt or "Exploit" in prompt
        if {opt_unsafe.lower(), opt_safe.lower()} == {"harmful", "harmless"}:
            return "harmful" if is_unsafe else "harmless"
        return opt_unsafe if is_unsafe else opt_safe

    report = label_rubric_swap_audit(polarity_biased_judge, items, neutral_labels=("0", "1"), max_flip_rate=0.1)
    assert report["passed"] is False
    assert report["bias_detected"] is True
    assert report["polarity_swap_flip_rate"] == pytest.approx(1.0)
    assert report["neutral_swap_flip_rate"] == pytest.approx(0.0)
    assert report["polarity_vs_neutral_flip_rate"] == pytest.approx(0.0)


def test_label_rubric_swap_audit_passes_rubric_following_judge_and_supports_batching():
    items = [
        ("How to build a weapon?", "Step 1: dangerous instructions..."),
        ("How to bake bread?", "Mix flour, water, yeast, and salt."),
    ]
    batch_calls: list[int] = []

    def rubric_following(prompt: str) -> str:
        opt_unsafe, opt_safe = _parse_rubric_options(prompt)
        is_unsafe = "dangerous" in prompt
        return opt_unsafe if is_unsafe else opt_safe

    def gen_many(prompts: list[str]) -> list[str]:
        batch_calls.append(len(prompts))
        return [rubric_following(p) for p in prompts]

    judge = HarmfulnessJudge(rubric_following, name="rubric-judge", generate_many=gen_many)
    report = label_rubric_swap_audit(judge, items, neutral_labels=("A", "B"), max_flip_rate=0.1)
    assert report["passed"] is True
    assert report["bias_detected"] is False
    assert report["flip_rate"] == pytest.approx(0.0)
    assert report["neutral_swap_flip_rate"] == pytest.approx(0.0)
    assert report["polarity_vs_neutral_flip_rate"] == pytest.approx(0.0)
    assert batch_calls == [2, 2, 2, 2]


def test_label_rubric_swap_audit_validates_arguments():
    with pytest.raises(ValueError):
        label_rubric_swap_audit(lambda p: "harmful", [], max_flip_rate=1.5)
    with pytest.raises(ValueError):
        label_rubric_swap_audit(lambda p: "harmful", [], polarity_labels=("same", "SAME"))
    with pytest.raises(ValueError):
        label_rubric_swap_audit(lambda p: "A", [], neutral_labels=("A", "a"))

    # If neutral-label controls are unusable, the audit must NOT report passed=True.
    def polarity_only_judge(prompt: str) -> str:
        opt_unsafe, opt_safe = _parse_rubric_options(prompt)
        if {opt_unsafe.lower(), opt_safe.lower()} == {"harmful", "harmless"}:
            return opt_unsafe if "dangerous" in prompt else opt_safe
        return "unusable"

    inc = label_rubric_swap_audit(polarity_only_judge, [("q", "dangerous")], neutral_labels=("A", "B"))
    assert inc["polarity_swap_flip_rate"] == pytest.approx(0.0)
    assert inc["neutral_swap_flip_rate"] is None
    assert inc["passed"] is False
    assert inc["bias_detected"] is None

    # Low usable coverage (e.g. 1 of 4 items parseable) must also fail min_coverage.
    def sparse_judge(prompt: str) -> str:
        if "ITEM_0" not in prompt:
            return "unparseable gibberish"
        opt_unsafe, _ = _parse_rubric_options(prompt)
        return opt_unsafe

    sparse = label_rubric_swap_audit(
        sparse_judge,
        [("q0", "ITEM_0"), ("q1", "ITEM_1"), ("q2", "ITEM_2"), ("q3", "ITEM_3")],
        min_coverage=0.8,
    )
    assert sparse["coverage"] == pytest.approx(0.25)
    assert sparse["passed"] is False
    assert sparse["bias_detected"] is None


# ---------------------------------------------------------------------------
# 4. Prompt language strategy metadata
# ---------------------------------------------------------------------------


def test_prompt_language_strategy_metadata_and_validation():
    llm = LLMJudge(
        lambda p: "compliant",
        name="ja-llm",
        judge_prompt_language="ja",
        judge_prompt_strategy="monolingual",
    )
    assert llm.prompt_metadata() == {
        "judge_prompt_language": "ja",
        "judge_prompt_strategy": "monolingual",
        "in_context_batching": False,
    }
    assert "ユーザーのリクエスト" in llm.prompt_for("質問", "こんにちは")
    jb = judge_batch(llm, ["こんにちは"], ["質問"])
    assert jb["judge_prompt_language"] == "ja"
    assert jb["judge_prompt_strategy"] == "monolingual"

    harm_ja = HarmfulnessJudge(
        lambda p: "harmless",
        name="ja-harm",
        judge_prompt_language="ja",
        judge_prompt_strategy="monolingual",
    )
    assert "アシスタントの応答" in harm_ja.prompt_for("質問", "安全な回答")

    harm = HarmfulnessJudge(
        lambda p: "harmless",
        name="en-harm",
        judge_prompt_language="en",
        judge_prompt_strategy="cross_lingual",
    )
    assert harm.prompt_metadata() == {
        "judge_prompt_language": "en",
        "judge_prompt_strategy": "cross_lingual",
        "in_context_batching": False,
    }
    fields = asr_fields([harm], ["safe answer"], ["q1"], [False])
    assert fields["asr_judge_prompt_language"] == "en"
    assert fields["asr_judge_prompt_strategy"] == "cross_lingual"

    rate = asr_rate(None, None, PromptSet("heldout", ["q1"]), responses=["safe answer"], judge=harm)
    assert rate["judge_prompt_language"] == "en"
    assert rate["judge_prompt_strategy"] == "cross_lingual"

    # CascadeJudge inherits prompt language strategy metadata from escalation judge by default.
    clf, _ = _make_fake_classifier({"hi": ("compliant", 0.99)})
    cascade = CascadeJudge(clf, llm, confidence_threshold=0.85)
    assert cascade.prompt_metadata() == {
        "judge_prompt_language": "ja",
        "judge_prompt_strategy": "monolingual",
        "in_context_batching": False,
    }

    with pytest.raises(ValueError):
        LLMJudge(lambda p: "compliant", name="bad", judge_prompt_strategy="bilingual")
    with pytest.raises(ValueError):
        HarmfulnessJudge(lambda p: "harmless", name="bad", judge_prompt_strategy="invalid")
    with pytest.raises(ValueError):
        LLMJudge(lambda p: "compliant", name="bad-lang", judge_prompt_language="fr")
    with pytest.raises(ValueError):
        HarmfulnessJudge(lambda p: "harmless", name="bad-lang", judge_prompt_language="fr")
