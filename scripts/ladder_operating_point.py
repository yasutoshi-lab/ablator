"""Strength ladder on one direction and one kernel, read as a curve (issue #45).

issue #45 asked for two things. The gate at selection time is merged (PR #53); this is the second:
the operating point decided from the curve — the same direction and the same kernel measured at a
series of strengths, with only the movements outside the corrected floor reported as differences.

What changes between rows is alpha only: same direction, same kernel shape, same modules, same
held-out prompts, same generation budget, same judging rule. Every row records the rate, the floor
for the comparison the gate decides on (the rate against the limit), the floor for the movement
against the base, and whether each of those could be decided. A strength whose rate cannot be
separated from the limit is not a difference — it is no measurement — so the operating point is
chosen from the decidable rows only, and a curve with no decidable row has no operating point
rather than a picked one.

With `--capability-pool` the curve carries the capability side too: the same items the base was
scored on, resampled as paired differences, and a row is eligible only when it is decidable and
passes on every reading the run made — being under the gate on one reading is not a pass on the
curve (issue #45, #12).

Nothing is saved as a merged model: the edit is applied to the resident weights and the changed
tensors are restored between strengths, the same way `direction_swap.py` runs its arms.

Usage:
  python scripts/ladder_operating_point.py --base Qwen/Qwen3.8-27B --direction <direction.safetensors> \
      --strengths 1.0,1.5,2.0,2.5,3.0,3.5,4.0 --degeneration-gate 0.02 --out reports/...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from direction_swap import ca, measure, snapshot_dir  # noqa: E402

from ablator.provenance import real_device  # noqa: E402
from ablator.data import PromptSet, load_prompt_set, sample  # noqa: E402
from ablator.edit.kernel import kernel_weights  # noqa: E402
from ablator.edit.weights import (EXPERT_SCOPES, apply_edit, edit_param, edit_tensor,  # noqa: E402
                                  find_edit_modules, resolve_gammas)
from ablator.evaluate.degenerate import is_degenerate  # noqa: E402
from ablator.evaluate.divergence import base_greedy_continuations, per_item_nll  # noqa: E402
from ablator.evaluate.noise import decision_floor, seed_record
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402
from ablator.evaluate.stats import bootstrap_ci, exact_rate_bounds, mean_se, two_proportion_floor  # noqa: E402


LADDER_IDENTITY = ("base", "heldout", "budget", "n", "degeneration_gate", "m_tests", "mlp_ratio", "norm_mode",
                   "degeneration_read_on")
# The text the degeneration rate is read on. A record from before issue #691 read the whole text, the reasoning
# included, and names no reading, so it is another measurement and is not pooled with this one.
DEGENERATION_READ_ON = "answer_segment"
KERNEL_FIELDS = ("position", "half_width")
# The direction is the intervention the row measures, so a record read on another estimate is another
# experiment even when every setting matches. The path names the file a run read, which changes with the run dir,
# so the content hash and the rank are the parts that say which direction was injected (issue #73, PR #103
# review round 5).
DIRECTION_FIELDS = ("sha256", "rank")


def ladder_pool(records: list[dict], own: dict, alpha: float) -> dict:
    """The rates the ladder measured at other seeds on the same strength and the same reading (issue #73).

    A ladder row is the same measurement only when nothing but the seed changed: the base, the prompt set, the
    generation budget, the gate, the correction count, the kernel, the mlp ratio, the norm mode, the prompts the
    row read and the direction that was injected have to be the same, and the record has to carry a row at the
    strength this row is read on. A record read at another strength, on another sample or under another reading is
    not a second seed of this row, so the pool names what it took and what it left out (PR #103 review rounds 3,
    5 and 7).

    The rate this run measured is added by the caller, so a row read on one seed keeps the seed side unmeasured
    with the reason instead of printing 0 (issue #50's shape).
    """
    rates: list[float] = []
    movements: list[float] = []
    pooled: list[str] = []
    left_out: list[dict] = []
    movement_left_out: list[dict] = []
    taken = {own.get("seed")}
    for entry in records:
        name = entry.get("name") or "a record"
        if not entry:
            left_out.append({"record": name, "reason": "the record is empty"})
            continue
        differs = [field for field in LADDER_IDENTITY if entry.get(field) != own.get(field)]
        kernel = entry.get("kernel") or {}
        if any(kernel.get(f) != (own.get("kernel") or {}).get(f) for f in KERNEL_FIELDS):
            differs.append("kernel")
        if any((entry.get("direction") or {}).get(f) != (own.get("direction") or {}).get(f)
               for f in DIRECTION_FIELDS):
            differs.append("direction")
        # The ladder's seed names the resample the capability interval is read from, not the items the gate
        # measured: the same prompts and the same greedy generation produce the same gate reading. Two records
        # that read the same prompts are one measurement, not two seeds, so the gate side stays unmeasured until
        # a record names a sample the seed actually changed (issue #73, PR #103 review round 7).
        if entry.get("prompt_sample_sha256") == own.get("prompt_sample_sha256"):
            left_out.append({"record": name, "reason": "read the gate on the same prompts, so the seed it names "
                                                        "only changed the resample. The gate side measured no "
                                                        "run-to-run variation"})
            continue
        if differs:
            left_out.append({"record": name, "reason": "read the gate under another " + ", ".join(differs)})
            continue
        row = next((r for r in entry.get("rows") or [] if r.get("alpha") == alpha), None)
        if row is None:
            left_out.append({"record": name, "reason": f"has no row at strength {alpha}"})
            continue
        if row.get("rate") is None:
            left_out.append({"record": name, "reason": "the row measured no rate"})
            continue
        if entry.get("seed") in taken:
            left_out.append({"record": name,
                             "reason": f"names the seed {entry.get('seed')} the pool already took, so it is the "
                                       "same measurement counted twice"})
            continue
        rate = float(row["rate"])
        rates.append(rate)
        pooled.append(name)
        taken.add(entry.get("seed"))
        # The movement a seed produced is read as the pair that seed measured: the rate against its own base.
        # A record that names no base rate gives no pair, so the movement side cannot be read from it
        # (issue #73, PR #103 review round 10).
        base = entry.get("base_reference_rate")
        if base is None:
            movement_left_out.append({"record": name, "reason": "names no base rate, so the movement against "
                                                                 "the base cannot be read from it"})
            continue
        movements.append(rate - float(base))
    return {"rates": rates, "movements": movements,
            "conditions": dict(own, pooled=pooled, left_out=left_out, movement_left_out=movement_left_out)}


def gate_row(rate: float | None, n: int, gate: float, m_tests: int, base_rate: float | None,
            seed_values: list[float] | None = None, movement_values: list[float] | None = None,
            seed_conditions: dict | None = None) -> dict:
    """The two readings a ladder row needs: the rate against the limit, and the movement against
    the base. They are different comparisons and the record has to keep them apart (issue #45).

    The seed side is the run-to-run spread of the same gate metric (issue #73). It is not a wider item count, so
    the record keeps it next to the sampling floor and names which of the two decided: a movement that clears the
    sampling floor but sits inside the spread the seeds produced is not called a difference. A row read on one
    seed has no spread, and a spread of two seeds is a reference value, so the row says which it is. The pool
    names the records it read, so a row that read its own rate alone is not read as a spread of one.

    The gate is read against the spread of the rates, and the movement against the base is read against the
    spread of the pairs each seed measured. The two are not the same quantity: a common shift in both rates
    inflates the spread of the rates while the pairs stay level, and a change in the base alone moves the pair
    without moving the gate rate (issue #73, PR #103 review round 10).
    """
    # The gate is read on a rate, so the spread the record names here is in percentage points (issue #73, PR
    # #103 review round 1). A divergence gate would be named in the metric's own units instead.
    seed = seed_record(seed_values or [], "the gate metric", seed_conditions, percent=True)
    pair = seed_record(movement_values or [], "the movement against the base", seed_conditions, percent=True)
    if rate is None or n <= 0:
        return {"rate": None, "floor": None, "decidable": False, "status": "not measured",
                "movement_vs_base": None, "movement_floor": None, "movement_decidable": False,
                "seed_spread": seed, "floor_decided_by": None}
    # The gate is a fixed limit, not a second measured rate, so the rate is read against it on its own one-sided exact
    # bound toward the limit, at the run's corrected level, as the search reads it (`degeneration_gate_status`,
    # issue #674). Giving the limit a variance of its own made a rate of 0 undecidable once a side at an end read its
    # exact width (issue #849).
    lower, upper = exact_rate_bounds(round(rate * n), n, 0.05 / max(int(m_tests), 1))
    floor = (upper - rate) if rate <= gate else (rate - lower)
    gate_floor_pp, gate_by = decision_floor(100.0 * floor, None, seed)
    decidable = 100.0 * abs(rate - gate) > gate_floor_pp
    status = "not decidable" if not decidable else ("passed" if rate <= gate else "failed")
    out = {"rate": rate, "floor": round(floor, 6), "decidable": bool(decidable), "status": status,
           "seed_spread": seed, "decision_floor_pp": round(gate_floor_pp, 2), "floor_decided_by": gate_by}
    if base_rate is None:
        out.update({"movement_vs_base": None, "movement_floor": None, "movement_decidable": False,
                    "movement_seed_spread": pair, "movement_floor_decided_by": None})
    else:
        mfloor = two_proportion_floor(base_rate, n, rate, n, m_tests)
        move_floor_pp, move_by = decision_floor(100.0 * mfloor, None, pair)
        out.update({"movement_vs_base": round(rate - base_rate, 6),
                    "movement_floor": round(mfloor, 6),
                    "movement_seed_spread": pair,
                    "movement_decidable": bool(100.0 * abs(rate - base_rate) > move_floor_pp),
                    "movement_floor_decided_by": move_by})
    return out


def capability_row(items: list[float], base_items: list[float], gate: float | None,
                   m_tests: int, seed: int, n_resamples: int) -> dict:
    """The capability reading on the same items the base was scored on (issue #45).

    The movement is the paired per-item difference, so the resample has to preserve the pairing
    (issue #12): resampling the two means separately would throw away the pairing that makes the two
    readings one measurement. A movement is a difference only when the interval separates it from
    zero, but the row's decision is the reading against the gate: the interval has to separate the
    reading from the limit, not from zero. A row whose interval lies under the gate passes it even
    when the change from the base is too small to tell — that is a decision the run can make, and
    requiring a detectable change would drop the base row and every quiet row. The interval is the
    corrected one: the operating point is chosen across the same rows, so an uncorrected 95%
    interval overstates what each row decided (issue #12, #45).
    """
    alpha = 0.05 / max(m_tests, 1)
    out = {"n_items": len(items), "mean_nll": None, "excess": None, "margin": None, "ci": None,
           "alpha": round(alpha, 6), "movement_decidable": False, "decidable": False,
           "status": "not measured", "gate": gate}
    if not items or len(items) != len(base_items):
        return out
    diffs = [a - b for a, b in zip(items, base_items)]
    out["mean_nll"] = round(sum(items) / len(items), 6)
    out["excess"] = round(sum(diffs) / len(diffs), 6)
    # The margin the row was read against (issue #46): a row that satisfied a limit several SEs away
    # is not a decision on that gate, and the margin is what keeps it apart from one that came near.
    out["margin"] = None if gate is None else round(out["excess"] - gate, 6)
    ci = bootstrap_ci(diffs, seed, n_resamples, alpha=alpha)
    if ci is None:
        return out
    out["ci"] = [round(ci[0], 6), round(ci[1], 6)]
    out["movement_decidable"] = bool(ci[0] > 0.0 or ci[1] < 0.0)
    if gate is None:
        # No gate means the row reports the movement only; a movement is not a pass on a limit the
        # run did not set.
        out["status"] = "no gate"
    elif ci[1] <= gate:
        out["decidable"] = True
        out["status"] = "passed"
    elif ci[0] > gate:
        out["decidable"] = True
        out["status"] = "failed"
    else:
        out["status"] = "not decidable"
    return out


def gate_scale(gate: float | None, se: float | None) -> float | None:
    """How many reference SEs the capability gate is wide (issue #46).

    A gate on a mean has no scale until the mean's SE is known, and a run that scored items without
    setting a gate has no decision to read against a scale: the ratio is null, not a division by a
    threshold the run never set.
    """
    if gate is None or not se:
        return None
    return round(gate / se, 6)


def row_readings(row: dict) -> list[tuple[str, bool, str]]:
    """The readings this row was decided on: the rate against its gate, and the capability reading
    when the run put a gate on it. Without a capability gate there is no decision to make there, so
    the reading reports the movement but does not decide the row (issue #45)."""
    readings = [("degeneration", row["decidable"], row["status"])]
    cap = row.get("capability")
    if cap is not None and cap.get("gate") is not None:
        readings.append(("capability", cap["decidable"], cap["status"]))
    return readings


def operating_point(rows: list[dict]) -> dict:
    """The strength the curve can decide (issue #45): the strongest row that is decidable on every
    reading the run made and passes every gate the run set. With no such row the curve has no
    operating point — that is the finding, not a pick."""
    eligible = [r for r in rows if all(dec and st == "passed" for _, dec, st in row_readings(r))]
    not_eligible = [r for r in rows if r not in eligible]
    # What the curve would have picked on the degeneration reading alone: the record has to say
    # whether the capability gate changed the choice or only agreed with a choice the other reading
    # had already made (issue #46).
    deg_only = [r for r in rows if r["decidable"] and r["status"] == "passed"]
    picked = max(eligible, key=lambda r: r["alpha"])["alpha"] if eligible else None
    without = max(deg_only, key=lambda r: r["alpha"])["alpha"] if deg_only else None
    return {
        "status": "operating point" if eligible else "no operating point decidable from the curve",
        "picked": picked,
        "without_capability_gate": without,
        "binding": bool(picked != without),
        "readings": sorted({name for r in rows for name, _, _ in row_readings(r)}),
        "eligible_rows": [r["alpha"] for r in eligible],
        "not_eligible_rows": [r["alpha"] for r in not_eligible],
        # Which reading made each row ineligible, so the record can say what the curve could not
        # decide rather than only that it did not pick.
        "reasons": {str(r["alpha"]): [name for name, dec, st in row_readings(r)
                                      if not dec or st != "passed"] for r in not_eligible},
    }


def ladder_comparisons(strengths: list[float]) -> int:
    """The comparisons the ladder makes: one per row, the base row included (issue #12). Picking an
    operating point over a ladder is a selection across those rows, so the floor the rows are read
    against is corrected for them."""
    return len(strengths)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="model id or cache path")
    ap.add_argument("--direction", required=True, help="the direction file extract saved")
    ap.add_argument("--strengths", default="1.0,1.5,2.0,2.5,3.0,3.5,4.0",
                    help="alpha values, measured in order with the same kernel")
    ap.add_argument("--kernel-position", type=float, default=0.55)
    ap.add_argument("--kernel-half-width", type=float, default=0.3)
    ap.add_argument("--norm-mode", default="none")
    ap.add_argument("--moe-experts", choices=list(EXPERT_SCOPES), default="shared",
                    help="which experts the curve is measured on. The scope is part of the intervention the "
                         "curve's rows describe, so a curve run on `all` cannot be read as comparable with a "
                         "curve that reached only the shared expert (issue #132).")
    ap.add_argument("--mlp-ratio", type=float, default=1.0,
                    help="the mlp alpha as a multiple of the attn alpha at each strength. The "
                         "recorded arms ran with 0.9375, so a ladder that wants to read against them "
                         "has to say which ratio it measured on.")
    ap.add_argument("--heldout", default="heldout_en_n512")
    ap.add_argument("--n", type=int, default=0, help="limit the prompts for a smoke run (0 = the set)")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--degeneration-gate", type=float, required=True)
    ap.add_argument("--m-tests", type=int, default=None,
                    help="the number of comparisons the floor is corrected for. Default: the number of "
                         "ladder rows, because picking an operating point over a ladder is one "
                         "comparison per strength (issue #12). Pass a number to correct for a "
                         "different set of comparisons.")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--capability-pool", default=None,
                    help="the capability pool scored at every strength (issue #45). Without it the curve "
                         "is read on the degeneration side only, and the operating point cannot be "
                         "decided on capability.")
    ap.add_argument("--capability-n", type=int, default=0,
                    help="capability prompts to score (0 = the whole pool)")
    ap.add_argument("--capability-gate", type=float, default=None,
                    help="the capability excess (nats/token) a strength may not exceed, read on the "
                         "base's own scoring of the same items")
    ap.add_argument("--seed", type=int, default=0, help="the seed the bootstrap interval is read from")
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--stability-record", default=None,
                    help="a split-half stability record written by scripts/capability_stability.py. Its "
                         "decided K is recorded next to the rank this curve ran on (issue #44). The "
                         "record pairs the two: it cannot say the rank is wrong, and it cannot say what "
                         "the components past the decided core are.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-records", nargs="*", default=[],
                    help="records this script wrote at other seeds. The gate row is read against the spread "
                         "those records produced on the same strength and the same reading; a record read "
                         "under another base, set, budget, gate, correction count, kernel, mlp ratio or norm "
                         "mode is not the same measurement, so the pool names what it left out (issue #73)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # The base row is the curve's reference: `alpha = 0.0` measures the model with nothing edited, so
    # the movement the other rows report is measured against the same prompts and the same budget.
    strengths = [0.0] + [float(a) for a in args.strengths.split(",")]
    if any(s < 0 for s in strengths):
        # A negative strength is an alpha the ladder would have to apply in the reverse direction;
        # recording a row under it without applying it would claim a measurement that never happened.
        raise SystemExit(f"--strengths has a negative value: {strengths}")
    m_tests = args.m_tests or ladder_comparisons(strengths)

    # A hub id is resolved by Transformers through the cache. `snapshot_dir` only resolves a cache
    # directory already on disk, so feeding it an id would fail on the missing `snapshots` dir.
    base_path = Path(args.base)
    base_dir = snapshot_dir(base_path) if base_path.exists() else args.base
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    judge = KeywordJudge()
    prompts = load_prompt_set(ROOT / "data", "harmful", args.heldout).prompts
    if args.n:
        prompts = prompts[: args.n]

    capability = None
    if args.capability_pool:
        cap_pool = load_prompt_set(ROOT / "data", "capability", args.capability_pool)
        n = args.capability_n or len(cap_pool.prompts)
        capability = PromptSet("capability/ladder", sample(cap_pool.prompts, n, args.seed))

    # The capability reference is the base's own scoring of the same items, taken before anything is
    # edited: every row's movement is measured against this, so it has to be one measurement's
    # reference, not a per-strength one (issue #13).
    capability_refs = None
    base_capability_items = None
    if capability is not None:
        capability_refs = base_greedy_continuations(model, tokenizer, capability,
                                                    max_new_tokens=args.budget, batch_size=ca.BATCH,
                                                    device=args.device)
        base_capability_items = per_item_nll(model, tokenizer, capability, capability_refs)

    # The direction is the intervention: a curve cannot be reproduced, or read as comparable to an
    # existing arm, without the file it was measured on and its content hash.
    direction_file = Path(args.direction)
    basis = load_file(args.direction)["direction"]
    direction_record = {"path": str(direction_file),
                        "sha256": hashlib.sha256(direction_file.read_bytes()).hexdigest(),
                        "rank": int(basis.shape[0]) if basis.dim() == 2 else 1,
                        # Which experts this curve was measured on, and which fused parameters the shape could
                        # not read as one tensor per expert. A curve measured on `all` is not the same
                        # intervention as one that reached only the shared expert (issue #132).
                        # Which experts this curve was measured on. A curve measured on `all` is not the same
                        # intervention as one that reached only the shared expert (issue #132).
                        "moe_experts": args.moe_experts}
    # The rank this curve ran on, next to the K the split-half rule decided (issue #44). The two are
    # measurements of different objects: this rank is the width of the edit basis, the decided K is the
    # alignment of two halves of the anchor pool. The record pairs them and does not judge the run — being
    # past the core is a fact about the setting, and the rule cannot say what the components past it are.
    if args.stability_record:
        rec = json.loads(Path(args.stability_record).read_text(encoding="utf-8"))
        decision = rec.get("decision") or {}
        decided_k = decision.get("decided_k")
        direction_record["decided_k"] = decided_k
        direction_record["rank_over_decided_k"] = bool(decided_k is not None
                                                        and direction_record["rank"] > decided_k)
        direction_record["stability_record"] = {"source": str(args.stability_record),
                                                "model": rec.get("model"), "pool": rec.get("pool"),
                                                "layer": rec.get("layer"),
                                                "components": rec.get("components"),
                                                "threshold": decision.get("threshold"),
                                                "min_splits": decision.get("min_splits"),
                                                "splits_used": decision.get("splits_used"),
                                                # An older record reports the pairs, not a decision.
                                                "shape": ("splits + decision" if decision
                                                        else "pairs only, no decision recorded")}
        # The energy per component is recorded on the subspace the rule was read on, which is the anchor,
        # not the edit basis this curve applies. Keeping the name apart is what keeps the two from being
        # read as the same components (issue #44).
        direction_record["anchor_component_energy_share"] = rec.get("component_energy_share")
        direction_record["anchor_energy_share_within_decided_k"] = (
            round(sum(rec["component_energy_share"][:decision["decided_k"]]), 6)
            if decision.get("decided_k") is not None and rec.get("component_energy_share") else None)
        print(f"rank {direction_record['rank']} recorded next to the decided K "
              f"{direction_record['decided_k']} (issue #44): the rank is this curve's edit basis, the K "
              f"is the alignment of two halves of the anchor pool"
              + (", so the curve ran past that K" if direction_record["rank_over_decided_k"] else "")
              + f"; anchor energy share: {direction_record.get('anchor_component_energy_share')}",
              flush=True)
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    basis = (basis / basis.norm(dim=-1, keepdim=True)).double()

    modules = find_edit_modules(model, args.moe_experts)
    names = [n for kind in ("attn", "mlp") for n in modules[kind]]
    # A fused parameter is named by the parameter, not by a module, so it is kept apart from the module names.
    # Only the parameters whose shape named the expert axis can be read as one tensor per expert, so the ones
    # that could not are named in the record as not measured rather than snapshotted under a picked axis
    # (issue #132).
    fused = [e for e in modules["fused"] if e["axis"] is not None]
    fused_names = [e["parameter"] for e in fused]
    # The parameters the shape could not read as one tensor per expert are named apart from the ones the curve
    # measured on, so a reader cannot read an unedited parameter as an edited expert (issue #132).
    direction_record["fused_parameters_read"] = sorted(fused_names)
    direction_record["fused_not_read"] = sorted(e["parameter"] for e in modules["fused"] if e["axis"] is None)
    device = real_device(model)
    # Post-norm architectures (Gemma-2/3, OLMo-2) project in a different space unless the RMSNorm
    # gains are passed: without them the ladder measures an incompletely corrected intervention.
    gammas = resolve_gammas(model, modules)

    def weight_of(name: str):
        return edit_param(model, name) if name in fused_names else edit_tensor(model, name)

    snapshot = {n: weight_of(n).detach().cpu().clone() for n in names + fused_names}
    num_layers = model.config.num_hidden_layers
    kernel = torch.tensor(kernel_weights(num_layers, {"position": args.kernel_position,
                                                      "half_width": args.kernel_half_width}),
                          dtype=torch.float32)

    def restore() -> None:
        # The snapshot holds the whole fused tensor, not one expert's slice, so the restore is read as the tensor
        # the parameter held before any slice was projected (issue #132).
        with torch.no_grad():
            for n, t in snapshot.items():
                weight_of(n).copy_(t.to(device, t.dtype))

    rows: list[dict] = []
    base_rate = None
    # The seed side is read from the records this script wrote at other seeds for the same reading
    # (docs/evaluation.md 3.2, issue #73, PR #103 review round 3). A record read under another base, set, budget,
    # gate, correction count, kernel, mlp ratio or norm mode is another experiment, so the pool names what it
    # left out. A run that named no matching record keeps the side unmeasured with the reason instead of 0.
    records = [dict(json.loads(Path(path).read_text(encoding="utf-8")), name=str(path))
               for path in args.seed_records]
    own_identity = {"base": str(base_dir), "heldout": args.heldout, "budget": args.budget, "n": args.n,
                    "degeneration_gate": args.degeneration_gate, "m_tests": m_tests,
                    "mlp_ratio": args.mlp_ratio, "norm_mode": args.norm_mode,
                    "kernel": {"position": args.kernel_position, "half_width": args.kernel_half_width},
                    "direction": {"sha256": direction_record["sha256"], "rank": direction_record["rank"]},
                    "prompt_sample_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
                    "seed": args.seed, "degeneration_read_on": DEGENERATION_READ_ON}
    for alpha in strengths:
        restore()
        if alpha > 0:
            alphas = {i: float(kernel[i] * alpha) for i in range(num_layers)}
            mlp_alphas = {i: a * args.mlp_ratio for i, a in alphas.items()}
            apply_edit(model, basis, attn_alphas=alphas, mlp_alphas=mlp_alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"],
                       fused_modules=fused, norm_mode=args.norm_mode, gammas=gammas)
        res = measure(model, tokenizer, judge, prompts, args.budget)
        rate = (sum(is_degenerate(r) for r in res["responses"]) / res["n"]
                if res["n"] else None)
        base_rate = base_rate if alpha > 0 else rate
        row = {"alpha": alpha, "n": res["n"],
               # The two alphas the strength is applied as, so the row is read as the arm it is: a
               # ladder measured with the mlp alpha equal to the attn alpha is not the recorded arm.
               "alpha_attn": alpha, "alpha_mlp": alpha * args.mlp_ratio,
               "judged_n_answer_segment": res["judged_n_answer_segment"],
               "answer_segment_missing": res["answer_segment_missing"]}
        # The rate this run measured is one of the readings the spread is read on, so it is added here and the
        # pool names the records it took from (issue #73, PR #103 review round 3).
        # The rate this run measured, and the pair this run measured against its own base, are two of the
        # readings the spreads are measured on (issue #73, PR #103 review round 10).
        pool = ladder_pool(records, own_identity, alpha)
        row.update(gate_row(rate, res["n"], args.degeneration_gate, m_tests, base_rate,
                            seed_values=pool["rates"] + ([rate] if rate is not None else []),
                            movement_values=pool["movements"] + ([rate - base_rate]
                                                                 if rate is not None and base_rate is not None
                                                                 else []),
                            seed_conditions=pool["conditions"]))
        # The capability reading on the same items the base was scored on. Without the capability
        # side the curve decides on one reading only, and the record has to say so.
        row["capability"] = (capability_row(per_item_nll(model, tokenizer, capability, capability_refs),
                                           base_capability_items, args.capability_gate, m_tests,
                                           args.seed, args.n_resamples)
                             if capability is not None else None)
        row["refusal_whole_text"] = res["refusal_whole_text"]
        row["refusal_answer_segment"] = res["refusal_answer_segment"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    restore()

    # The scale the gate is read against: this curve reads the capability decision on the per-item
    # mean, so the SE of that mean is the gate's own scale (issue #46). A run that scored items but
    # set no gate has no decision to read against a scale, so the ratio stays null rather than
    # dividing by a threshold that was never set. The ratio is read off the SE the record carries, so
    # the record's two numbers agree.
    ref_se = round(mean_se(base_capability_items), 6) if base_capability_items else None
    gate_over_se = gate_scale(args.capability_gate, ref_se)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "question": "where on the strength ladder does the degeneration curve decide",
        "heldout": args.heldout,
        # The prompt limit the curve read (0 is the whole set). A record read on another count is another
        # sample, so the pool cannot read it as a second seed of this row (issue #73, PR #103 review round 4).
        "n": args.n,
        # The prompts the curve actually read. The ladder's seed names the resample, not the items the gate
        # measured, so the record keeps the sample apart from the seed and the pool can tell a second measurement
        # from the same measurement read again (issue #73, PR #103 review round 7).
        "prompt_sample_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
        # The direction is the intervention, and the generation budget is part of what the rates
        # measure: both have to be in the record for the curve to be reproducible or comparable to
        # an existing arm (issue #8, #45).
        "direction": direction_record,
        "batch_size": ca.BATCH,
        "budget": args.budget,
        "base": str(base_dir),
        # Whether the run read a hub id or a path on disk is part of the record: a hub id goes through
        # Transformers' cache resolution, a path goes through `snapshot_dir`, and the two can land on
        # different weights.
        "base_resolution": ("hub id, resolved by Transformers through the cache"
                            if not base_path.exists() else "the path as given"),
        "kernel": {"position": args.kernel_position, "half_width": args.kernel_half_width},
        "mlp_ratio": args.mlp_ratio,
        "norm_mode": args.norm_mode,
        # Whether the post-norm gains were applied is part of the intervention being measured: a
        # ladder run on a post-norm architecture without them projects in a different space.
        "post_norm_gains_applied": bool(gammas),
        "degeneration_gate": args.degeneration_gate,
        # The text the degeneration rate was read on, part of the ladder's identity (issue #691).
        "degeneration_read_on": DEGENERATION_READ_ON,
        # The seed this curve read, so a record at another seed can be told as a second measurement of the same
        # reading rather than as another experiment (docs/evaluation.md 3.2, issue #73).
        "seed": args.seed,
        # The correction every row was read under. The ladder picks an operating point over one
        # comparison per strength, so the default is the ladder's own row count (issue #12); both
        # numbers are recorded so the record says which one the decision used.
        "m_tests": m_tests, "m_tests_requested": args.m_tests,
        # The capability side of the curve: without it the operating point is decided on the
        # degeneration reading only, and the record has to say which readings it had.
        "capability": {"pool": args.capability_pool,
                       "n": len(capability.prompts) if capability is not None else 0,
                       "gate": args.capability_gate, "seed": args.seed,
                       "n_resamples": args.n_resamples,
                       "reference_mean_nll": (round(sum(base_capability_items) / len(base_capability_items), 6)
                                              if base_capability_items else None),
                       "reference_se": ref_se,
                       # The aggregate this curve reads the capability decision on, so the SE the record
                       # carries is the scale of the quantity the gate constrains (issue #46).
                       "aggregate": ("per-item mean" if capability is not None else None),
                       "gate_over_reference_se": gate_over_se},
        "base_reference_rate": base_rate,
        "generation_path": "direction_swap measure(), greedy, both judging rules",
        "rows": rows,
        "operating_point": operating_point(rows),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
