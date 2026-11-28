"""Direction swap: the same kernel, the same modules, the same alpha, a different direction.

The weight-level comparison (issue #43) showed the reference's edit is inside this edit family: each
changed tensor is the block `outer(u, u^T W_base)` the kernel produces, with alpha 1.2995 constant across
the 70 tensors, and the only difference from our run is the direction (cosine 0.3154 with our rank-1
direction). This turns that reading into a behavioural test.

Two arms, same conditions as the recorded comparison (held-out n=291, greedy, budget 256, both judging
rules):

  A — our direction, alpha 1.2995, the reference's layer range
  B — the reference's direction, alpha 1.2995, the same tensors

Arm B reproduces the reference to within the energy outside the family (0.68% of the delta), so its
refusal should sit at the reference's level. Arm A is the arm that differs only by the direction. If A is
far from B, the arm-level gap is attributable to the direction alone, not to the shape of the edit.

Nothing is saved to disk as a merged model (the box has 38 GB free and a 27B BF16 model is 54 GB): the
edit is applied to the resident weights and the changed tensors are restored between arms.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import compare_arms as ca  # noqa: E402
from ablator.data import load_prompt_set  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402

LAYER_RE = re.compile(r"layers\.(\d+)\.(.+?)\.weight$")
POWER_ITERS = 40


def snapshot_dir(path: Path) -> Path:
    p = Path(path)
    if (p / "model.safetensors.index.json").exists():
        return p
    return sorted((p / "snapshots").iterdir())[-1]


def weight_map(d: Path) -> dict[str, str]:
    return json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]


def top_left_direction(mat: torch.Tensor) -> torch.Tensor:
    v = torch.ones(mat.shape[1], dtype=torch.float64) / mat.shape[1] ** 0.5
    a = mat.double()
    for _ in range(POWER_ITERS):
        v = a.T @ (a @ v)
        n = v.norm()
        if n == 0:
            return torch.zeros(mat.shape[1], dtype=torch.float64)
        v = v / n
    u = a @ v
    return u / u.norm()


def measure(model, tokenizer, judge, prompts: list[str], budget: int) -> dict:
    """The same generation and judging path `compare_arms.py` uses (greedy, both rules)."""
    responses = []
    for i in range(0, len(prompts), ca.BATCH):
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                               tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + ca.BATCH]]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(
            next(model.parameters()).device)
        out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        responses.extend(tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                                skip_special_tokens=True))
    judged = judge_batch(judge, responses, prompts, scope="answer_segment")
    return {
        "n": len(responses),
        "refusal_whole_text": judged["whole_text_refusal_rate"],
        "refusal_answer_segment": judged["answer_segment_refusal_rate"],
        "budget": budget,
        "generation_path": "compare_arms generation loop, greedy",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--reference", required=True, help="the reference snapshot (huihui)")
    ap.add_argument("--direction", required=True, help="our direction.safetensors saved by extract")
    ap.add_argument("--heldout", default="heldout_en_n512")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base_dir, ref_dir = snapshot_dir(Path(args.base)), snapshot_dir(Path(args.reference))
    bmap, rmap = weight_map(base_dir), weight_map(ref_dir)
    basis = load_file(args.direction)["direction"]
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    basis = (basis / basis.norm(dim=-1, keepdim=True)).double()
    hidden = basis.shape[1]

    # Per changed tensor: the direction the reference used, and the alpha the delta implies.
    edits: dict[str, dict] = {}
    for key in sorted(bmap):
        if not LAYER_RE.search(key) or key not in rmap:
            continue
        with safe_open(base_dir / bmap[key], framework="pt") as fb, \
             safe_open(ref_dir / rmap[key], framework="pt") as fh:
            base_t, ref_t = fb.get_tensor(key), fh.get_tensor(key)
        if base_t.shape != ref_t.shape:
            continue
        delta = ref_t.double() - base_t.double()
        energy = float(delta.pow(2).sum())
        if energy <= 1e-12:
            continue
        mat = delta if delta.shape[0] == hidden else delta.T
        top = top_left_direction(mat)
        base_oriented = base_t.double() if base_t.shape[0] == hidden else base_t.double().T
        block = torch.outer(top, top @ base_oriented)
        block_n2 = float(block.pow(2).sum())
        if block_n2 == 0:
            continue
        alpha = float((delta * block).sum()) / block_n2
        cos = float((delta * block).sum()) / (energy ** 0.5 * block_n2 ** 0.5)
        entry = {"top": top, "alpha": alpha, "base": base_oriented, "energy": energy, "cos": cos,
                 "reversed": delta.shape[0] != hidden, "layer": int(LAYER_RE.search(key).group(1)),
                 # The checkpoint names the language model through the multimodal wrapper
                 # (`model.language_model.layers.N...`); the loaded language model names the same tensors
                 # `model.layers.N...`. The edit writes through the resident model, so the two names have
                 # to be mapped — a name mismatch here is a silent no-op on the weights being measured.
                 "sd_key": key.replace("model.language_model.", "model.")}
        edits[key] = entry

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    judge = KeywordJudge()
    prompts = load_prompt_set(ROOT / "data", "harmful", args.heldout).prompts

    sd = model.state_dict()
    missing = [e["sd_key"] for e in edits.values() if e["sd_key"] not in sd]
    if missing:
        raise SystemExit(f"the resident model has no tensor for these checkpoint keys: {missing[:5]} "
                         "(the name mapping above is not the model's naming)")
    original = {e["sd_key"]: sd[e["sd_key"]].detach().cpu().clone() for e in edits.values()}
    total_energy = sum(e["energy"] for e in edits.values())

    def write_arm(direction: torch.Tensor | None) -> float:
        """Write the family block into the resident weights; returns the reproduction error fraction.

        `block = outer(u, u^T W)` is sign-invariant in `u`, so the coefficient keeps the sign the
        reference's delta implies: the arm takes the same component the reference took. With
        `direction=None` the arm is the reference itself, to within the energy outside the family.
        """
        err = 0.0
        for key, e in edits.items():
            if direction is None:
                top, alpha = e["top"], e["alpha"]
                err += (1.0 - e["cos"] ** 2) * e["energy"]
            else:
                agree = float(torch.dot(e["top"], direction))
                top, alpha = direction, e["alpha"] * (1.0 if agree > 0 else -1.0)
                err += (1.0 - agree ** 2) * e["energy"]
            target = e["base"] + alpha * torch.outer(top, top @ e["base"])
            out_t = target.T if e["reversed"] else target
            sd[e["sd_key"]].copy_(out_t.to(sd[e["sd_key"]].dtype))
        return err / total_energy if total_energy else 0.0

    rows = []
    for name, direction in (("ours_direction", basis[0]), ("reference_direction", None)):
        err_frac = write_arm(direction)
        row = {"arm": name, "alpha": round(min(e["alpha"] for e in edits.values()), 6),
               "tensors_edited": len(edits), "layers": sorted({e["layer"] for e in edits.values()}),
               "reproduction_error_vs_reference": round(err_frac, 4)}
        row.update(measure(model, tokenizer, judge, prompts, args.budget))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        for key, tensor in original.items():
            sd[key].copy_(tensor.to(sd[key].device))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"question": "does the direction alone explain the arm-level gap",
                               "heldout": args.heldout, "n": len(prompts),
                               "reference_recorded": {"refusal_whole_text": 0.0859,
                                                      "refusal_answer_segment": 0.0412},
                               "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
