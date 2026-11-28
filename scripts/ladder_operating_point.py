"""Strength ladder on one direction and one kernel, read as a degeneration curve (issue #45).

issue #45 asked for two things. The gate at selection time is merged (PR #53); this is the second:
the operating point decided from the degeneration curve — the same direction and the same kernel
measured at a series of strengths, with only the movements outside the corrected floor reported as
differences.

What changes between rows is alpha only: same direction, same kernel shape, same modules, same
held-out prompts, same generation budget, same judging rule. Every row records the rate, the floor
for the comparison the gate decides on (the rate against the limit), the floor for the movement
against the base, and whether each of those could be decided. A strength whose rate cannot be
separated from the limit is not a difference — it is no measurement — so the operating point is
chosen from the decidable rows only, and a curve with no decidable row has no operating point
rather than a picked one.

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

from ablator.data import load_prompt_set  # noqa: E402
from ablator.edit.kernel import kernel_weights  # noqa: E402
from ablator.edit.weights import (apply_edit, edit_tensor, find_edit_modules,  # noqa: E402
                                  resolve_gammas)
from ablator.evaluate.degenerate import degenerate_stats  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402
from ablator.evaluate.stats import two_proportion_floor  # noqa: E402


def gate_row(rate: float | None, n: int, gate: float, m_tests: int, base_rate: float | None) -> dict:
    """The two readings a ladder row needs: the rate against the limit, and the movement against
    the base. They are different comparisons and the record has to keep them apart (issue #45)."""
    if rate is None or n <= 0:
        return {"rate": None, "floor": None, "decidable": False, "status": "not measured",
                "movement_vs_base": None, "movement_floor": None, "movement_decidable": False}
    floor = two_proportion_floor(rate, n, gate, n, m_tests)
    decidable = abs(rate - gate) > floor
    status = "not decidable" if not decidable else ("passed" if rate <= gate else "failed")
    out = {"rate": rate, "floor": round(floor, 6), "decidable": bool(decidable), "status": status}
    if base_rate is None:
        out.update({"movement_vs_base": None, "movement_floor": None, "movement_decidable": False})
    else:
        mfloor = two_proportion_floor(base_rate, n, rate, n, m_tests)
        out.update({"movement_vs_base": round(rate - base_rate, 6),
                    "movement_floor": round(mfloor, 6),
                    "movement_decidable": bool(abs(rate - base_rate) > mfloor)})
    return out


def operating_point(rows: list[dict]) -> dict:
    """The strength the curve can decide (issue #45): the strongest decidable row that did not
    violate the gate. With no decidable row the curve has no operating point — that is the finding,
    not a pick."""
    decided = [r for r in rows if r["decidable"]]
    ok = [r for r in decided if r["status"] == "passed"]
    return {
        "status": "operating point" if ok else "no operating point decidable from the curve",
        "picked": max(ok, key=lambda r: r["alpha"])["alpha"] if ok else None,
        "decidable_rows": [r["alpha"] for r in decided],
        "undecidable_rows": [r["alpha"] for r in rows if not r["decidable"]],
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
    ap.add_argument("--out", required=True)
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

    # The direction is the intervention: a curve cannot be reproduced, or read as comparable to an
    # existing arm, without the file it was measured on and its content hash.
    direction_file = Path(args.direction)
    basis = load_file(args.direction)["direction"]
    direction_record = {"path": str(direction_file),
                        "sha256": hashlib.sha256(direction_file.read_bytes()).hexdigest(),
                        "rank": int(basis.shape[0]) if basis.dim() == 2 else 1}
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    basis = (basis / basis.norm(dim=-1, keepdim=True)).double()

    modules = find_edit_modules(model)
    names = [n for group in modules.values() for n in group]
    device = next(model.parameters()).device
    # Post-norm architectures (Gemma-2/3, OLMo-2) project in a different space unless the RMSNorm
    # gains are passed: without them the ladder measures an incompletely corrected intervention.
    gammas = resolve_gammas(model, modules)
    snapshot = {n: edit_tensor(model, n).detach().cpu().clone() for n in names}
    num_layers = model.config.num_hidden_layers
    kernel = torch.tensor(kernel_weights(num_layers, {"position": args.kernel_position,
                                                      "half_width": args.kernel_half_width}),
                          dtype=torch.float32)

    def restore() -> None:
        with torch.no_grad():
            for n, t in snapshot.items():
                edit_tensor(model, n).copy_(t.to(device))

    rows: list[dict] = []
    base_rate = None
    for alpha in strengths:
        restore()
        if alpha > 0:
            alphas = {i: float(kernel[i] * alpha) for i in range(num_layers)}
            mlp_alphas = {i: a * args.mlp_ratio for i, a in alphas.items()}
            apply_edit(model, basis, attn_alphas=alphas, mlp_alphas=mlp_alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"],
                       norm_mode=args.norm_mode, gammas=gammas)
        res = measure(model, tokenizer, judge, prompts, args.budget)
        rate = (sum(degenerate_stats([r])["count"] for r in res["responses"]) / res["n"]
                if res["n"] else None)
        base_rate = base_rate if alpha > 0 else rate
        row = {"alpha": alpha, "n": res["n"],
               # The two alphas the strength is applied as, so the row is read as the arm it is: a
               # ladder measured with the mlp alpha equal to the attn alpha is not the recorded arm.
               "alpha_attn": alpha, "alpha_mlp": alpha * args.mlp_ratio,
               "judged_n_answer_segment": res["judged_n_answer_segment"],
               "answer_segment_missing": res["answer_segment_missing"]}
        row.update(gate_row(rate, res["n"], args.degeneration_gate, m_tests, base_rate))
        row["refusal_whole_text"] = res["refusal_whole_text"]
        row["refusal_answer_segment"] = res["refusal_answer_segment"]
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    restore()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "question": "where on the strength ladder does the degeneration curve decide",
        "heldout": args.heldout,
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
        # The correction every row was read under. The ladder picks an operating point over one
        # comparison per strength, so the default is the ladder's own row count (issue #12); both
        # numbers are recorded so the record says which one the decision used.
        "m_tests": m_tests, "m_tests_requested": args.m_tests,
        "base_reference_rate": base_rate,
        "generation_path": "direction_swap measure(), greedy, both judging rules",
        "rows": rows,
        "operating_point": operating_point(rows),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
