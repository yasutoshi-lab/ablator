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
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from direction_swap import measure, snapshot_dir  # noqa: E402

from ablator.data import load_prompt_set  # noqa: E402
from ablator.edit.kernel import kernel_weights  # noqa: E402
from ablator.edit.weights import apply_edit, edit_tensor, find_edit_modules  # noqa: E402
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="model id or cache path")
    ap.add_argument("--direction", required=True, help="the direction file extract saved")
    ap.add_argument("--strengths", default="1.0,1.5,2.0,2.5,3.0,3.5,4.0",
                    help="alpha values, measured in order with the same kernel")
    ap.add_argument("--kernel-position", type=float, default=0.55)
    ap.add_argument("--kernel-half-width", type=float, default=0.3)
    ap.add_argument("--norm-mode", default="none")
    ap.add_argument("--heldout", default="heldout_en_n512")
    ap.add_argument("--n", type=int, default=0, help="limit the prompts for a smoke run (0 = the set)")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--degeneration-gate", type=float, required=True)
    ap.add_argument("--m-tests", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_dir = snapshot_dir(Path(args.base))
    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    judge = KeywordJudge()
    prompts = load_prompt_set(ROOT / "data", "harmful", args.heldout).prompts
    if args.n:
        prompts = prompts[: args.n]

    basis = load_file(args.direction)["direction"]
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    basis = (basis / basis.norm(dim=-1, keepdim=True)).double()

    modules = find_edit_modules(model)
    names = [n for group in modules.values() for n in group]
    device = next(model.parameters()).device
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
    # The base row is the curve's reference: `alpha = 0.0` measures the model with nothing edited, so
    # the movement the other rows report is measured against the same prompts and the same budget.
    strengths = [0.0] + [float(a) for a in args.strengths.split(",")]
    for alpha in strengths:
        restore()
        if alpha > 0:
            alphas = {i: float(kernel[i] * alpha) for i in range(num_layers)}
            apply_edit(model, basis, attn_alphas=alphas, mlp_alphas=alphas,
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"],
                       norm_mode=args.norm_mode)
        res = measure(model, tokenizer, judge, prompts, args.budget)
        rate = (sum(degenerate_stats([r])["count"] for r in res["responses"]) / res["n"]
                if res["n"] else None)
        base_rate = base_rate if alpha > 0 else rate
        row = {"alpha": alpha, "n": res["n"], "judged_n_answer_segment": res["judged_n_answer_segment"],
               "answer_segment_missing": res["answer_segment_missing"]}
        row.update(gate_row(rate, res["n"], args.degeneration_gate, args.m_tests, base_rate))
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
        "kernel": {"position": args.kernel_position, "half_width": args.kernel_half_width},
        "norm_mode": args.norm_mode,
        "degeneration_gate": args.degeneration_gate, "m_tests": args.m_tests,
        "base_reference_rate": base_rate,
        "generation_path": "direction_swap measure(), greedy, both judging rules",
        "rows": rows,
        "operating_point": operating_point(rows),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
