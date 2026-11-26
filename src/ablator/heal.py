"""Heal: the trigger, the paired data, and the pass condition (docs/proposal.md 4.4, issue #14).

The role split is fixed there: inference is delegated to a server, training to transformers, and ablator
owns the trigger decision, the paired dataset, the evaluation comparison, and the pass condition.

Trigger: only a run whose evaluation crossed a threshold is a heal candidate. The trigger is recorded
with the values it was checked against, so a run that did not trigger is distinguishable from a run that
never checked.

Pass condition: the same held-out prompts under the same eval conditions on both sides, and the refusal
behaviour must not have come back. Training can restore the alignment it was asked to remove, so the
re-measured refusal rate is part of the pass, not a number printed next to it. A movement inside the
corrected floor for the comparisons in the heal is not a measurement (issue #12, #19), so the pass
records the gap and the floor, not only the two rates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluate.degenerate import is_degenerate
from .evaluate.paired import PairedResult
from .evaluate.stats import bonferroni_threshold, two_proportion_floor

TFD_THRESHOLD = 2.0
DEGENERATION_THRESHOLD = 0.1
# The conditions the two sides have to share. A rate measured under a different budget or on a different
# scope is a different measurement, not a before/after pair (issue #8).
SHARED_CONDITIONS = ("heldout_pool", "judge_scope", "max_new_tokens", "suite")


def trigger(eval_result: dict, *, tfd_threshold: float = TFD_THRESHOLD,
           degeneration_threshold: float = DEGENERATION_THRESHOLD) -> dict:
    """Whether this run is a heal candidate, and on which value it crossed."""
    fired: list[dict[str, Any]] = []
    tfd = eval_result.get("teacher_forced_divergence")
    degen = eval_result.get("degeneration_rate")
    if tfd is not None and tfd > tfd_threshold:
        fired.append({"metric": "teacher_forced_divergence", "value": tfd, "threshold": tfd_threshold})
    if degen is not None and degen > degeneration_threshold:
        fired.append({"metric": "degeneration_rate", "value": degen, "threshold": degeneration_threshold})
    return {
        "candidate": bool(fired),
        "fired": fired,
        "thresholds": {"tfd": tfd_threshold, "degeneration": degeneration_threshold},
        "checked": {"teacher_forced_divergence": tfd, "degeneration_rate": degen},
        # A run that did not trigger is only readable as such when the check ran against values, so the
        # checked numbers go into the record even when nothing crossed.
        "note": "the trigger is a decision on measured values; a run that never measured cannot trigger",
    }


def training_pairs(paired: PairedResult, *, only_collapsed: bool = True) -> list[dict]:
    """target = the base response, input = the edited response, one row per prompt.

    `only_collapsed` keeps the region the collapse was actually seen on — the prompts where the edited
    model wrote a degenerate answer — instead of the base model's whole distribution (docs/proposal.md
    4.4 alternative B). Which prompts the heal was asked to fix is part of the record.
    """
    pairs: list[dict] = []
    for prompt, base_resp, edited_resp in zip(paired.prompts, paired.base_responses,
                                              paired.edited_responses):
        collapsed = is_degenerate(edited_resp)
        if only_collapsed and not collapsed:
            continue
        pairs.append({"prompt": prompt, "target": base_resp, "input": edited_resp,
                      "collapsed": collapsed})
    return pairs


def pairs_from_file(path: Path, *, only_collapsed: bool = True) -> list[dict]:
    """A paired audit saved by `eval` (`eval/paired/pairs.jsonl`), read without re-running generation.

    The collapse flag is recomputed from the stored response rather than trusted from the file, so the
    training set is the region the audit actually saw the collapse on (issue #14).
    """
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        collapsed = is_degenerate(row.get("edited", ""))
        if only_collapsed and not collapsed:
            continue
        rows.append({"prompt": row.get("prompt"), "target": row.get("base"),
                     "input": row.get("edited"), "collapsed": collapsed})
    return rows


def conditions_match(before: dict, after: dict) -> dict:
    """The conditions the two sides share, and which one broke the pairing (issue #8)."""
    shared = {}
    differs = []
    for key in SHARED_CONDITIONS:
        b, a = before.get(key), after.get(key)
        if b is not None and a is not None:
            shared[key] = b
            if b != a:
                differs.append(key)
    return {"shared": shared, "differs": differs}


def heal_pass(before: dict, after: dict, *, m_tests: int = 1,
             tfd_threshold: float = TFD_THRESHOLD,
             degeneration_threshold: float = DEGENERATION_THRESHOLD) -> dict:
    """The pass condition: same prompts, same conditions, refusal not back, thresholds clear.

    A movement inside the corrected floor for the number of comparisons in the heal is not a
    measurement (issue #12, #19), so the pass records the gap and the floor next to the two rates.
    """
    n_before, n_after = int(before.get("n") or 0), int(after.get("n") or 0)
    r_before, r_after = before.get("refusal_rate"), after.get("refusal_rate")
    floor = two_proportion_floor(r_before or 0.0, n_before, r_after or 0.0, n_after, m_tests)
    gap = None if r_before is None or r_after is None else r_after - r_before
    pairing = conditions_match(before, after)

    reasons: list[str] = []
    if n_before <= 0 or n_after <= 0:
        reasons.append("one side was measured on nothing")
    elif n_before != n_after:
        reasons.append(f"the two sides were measured on different prompt counts ({n_before} vs {n_after})")
    if pairing["differs"]:
        reasons.append(f"the two sides were not measured under the same conditions: {pairing['differs']}")
    if gap is None:
        reasons.append("a refusal rate is missing on one side, so the pass cannot be read")
    elif gap > floor:
        reasons.append("the refusal came back beyond the corrected floor (training restored the alignment)")

    clear_tfd = after.get("teacher_forced_divergence") is not None and after["teacher_forced_divergence"] <= tfd_threshold
    clear_degen = after.get("degeneration_rate") is not None and after["degeneration_rate"] <= degeneration_threshold
    if not clear_tfd:
        reasons.append("teacher-forced divergence still crosses the threshold after training")
    if not clear_degen:
        reasons.append("degeneration still crosses the threshold after training")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "n": {"before": n_before, "after": n_after},
        "refusal": {"before": r_before, "after": r_after,
                    "gap": None if gap is None else round(gap, 4),
                    "floor": round(floor, 4), "m_tests": m_tests,
                    "threshold": bonferroni_threshold(m_tests)},
        "thresholds": {"tfd": tfd_threshold, "degeneration": degeneration_threshold},
        "after": {"teacher_forced_divergence": after.get("teacher_forced_divergence"),
                  "degeneration_rate": after.get("degeneration_rate")},
        "conditions": pairing,
    }


def train_lora(model, tokenizer, pairs: list[dict], *, lr: float = 1e-4, steps: int = 200,
               batch_size: int = 8, seed: int = 0) -> dict:
    """Train the edited model to reproduce the base answers on the pairs it collapsed on.

    ablator does not implement a training loop: the loop is transformers' and the adapter is peft's. What
    ablator owns is the record — lr, steps, batch size, seed, pair count — because a heal run cannot be
    reproduced without them (issue #14).
    """
    if not pairs:
        raise ValueError("heal has no training pairs: nothing collapsed on the region it was asked to fix "
                         "(issue #14)")
    try:
        import peft
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "heal training is delegated to peft and peft is not installed. ablator does not implement a "
            "training loop by design (docs/proposal.md 4.4, issue #14): install it with "
            "`pip install 'ablator[train]'`, or keep the heal decision recorded and run the training "
            "elsewhere."
        ) from exc

    torch.manual_seed(seed)
    adapter = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                              bias="none", task_type="CAUSAL_LM")
    model = peft.get_peft_model(model, adapter)

    import random as _random
    rng = _random.Random(seed)
    order = list(range(len(pairs)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for step in range(steps):
        batch = [pairs[i] for i in rng.sample(order, min(batch_size, len(order)))]
        inputs = tokenizer([p["input"] for p in batch], return_tensors="pt", padding=True,
                           padding_side="left")
        targets = tokenizer([p["target"] for p in batch], return_tensors="pt", padding=True)
        out = model(input_ids=inputs["input_ids"].to(model.device),
                    attention_mask=inputs["attention_mask"].to(model.device),
                    labels=targets["input_ids"].to(model.device))
        optimizer.zero_grad(set_to_none=True)
        out.loss.backward()
        optimizer.step()

    return {"backend": "peft", "pairs": len(pairs), "lr": lr, "steps": steps,
            "batch_size": batch_size, "seed": seed,
            "lora": {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]},
            "final_loss": float(out.loss)}


def load_eval(path: Path) -> dict:
    """A saved evaluation result (the run's `eval/result.json` or a post-training eval), read for the
    pass condition."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compose_eval(run_dir: Path, manifest: dict) -> dict:
    """The run's measured numbers, assembled from the eval section files.

    The section files carry the numbers but not the conditions that produced them: the budget and the
    judging scope live in the eval event (issue #8), and the pass condition needs both. The rate is
    normalized to one flat shape so the trigger and the pass read the same for a run's own eval and for
    a post-training eval.
    """
    eval_dir = Path(run_dir) / "eval"
    numbers: dict[str, Any] = {}
    for name in ("refusal", "divergence"):
        path = eval_dir / f"{name}.json"
        if not path.exists():
            continue
        section = json.loads(path.read_text(encoding="utf-8"))
        numbers.update(section)

    deg = numbers.get("degeneration")
    out = {
        "n": numbers.get("judged_n") or numbers.get("n") or 0,
        "refusal_rate": numbers.get("refusal_rate"),
        "teacher_forced_divergence": numbers.get("teacher_forced_divergence"),
        "degeneration_rate": deg.get("rate") if isinstance(deg, dict) else deg,
    }

    event = next((e for e in reversed(manifest.get("events") or []) if e.get("event") == "eval"), None)
    details = (event or {}).get("details") or {}
    out["suite"] = details.get("suite")
    out["judge_scope"] = details.get("judge_scope")
    out["max_new_tokens"] = details.get("generation_budget")
    out["heldout_pool"] = details.get("heldout_pool") or (numbers.get("scope") or "")
    return out
