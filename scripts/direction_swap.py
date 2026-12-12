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

The sign of a singular direction is arbitrary (power iteration fixes the line, not its sign), and the
block `outer(u, u^T W)` is invariant under `u -> -u`, so the coefficient is kept as measured: no arm flips
the sign because two directions happen to point opposite ways.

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
from ablator.provenance import real_device  # noqa: E402
from ablator.extract.residuals import tokenize_rendered
from ablator.evaluate.decode import decode_generations  # noqa: E402
from ablator.evaluate.paired import ensure_pad_token
from ablator.data import load_prompt_set  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402

LAYER_RE = re.compile(r"layers\.(\d+)\.(.+?)\.weight$")
POWER_ITERS = 40


def snapshot_dir(path: Path, revision: str = "main") -> Path:
    """The snapshot the run reads, resolved from the cache's revision reference.

    Sorting snapshot hashes and taking the last one can compare a stale revision, and here it can also
    derive edits from a different snapshot than the model Transformers then loads. A cache dir is only
    used when its `refs/<revision>` names exactly one snapshot.
    """
    p = Path(path)
    # A plain model directory — a saved fixture, an artifact dir, a converted GGUF-adjacent folder — is
    # read as it is: there is no cache layout to resolve, and a dir that holds weights directly is a
    # valid path even when it has no index file.
    if (p / "model.safetensors.index.json").exists() or any(p.glob("*.safetensors")):
        return p
    ref = p / "refs" / revision
    if ref.exists():
        snaps = sorted((p / "snapshots").iterdir())
        named = [s for s in snaps if s.name == ref.read_text(encoding="utf-8").strip()]
        if len(named) == 1:
            return named[0]
        raise SystemExit(f"{p}: refs/{revision} does not name one of the cached snapshots ({snaps})")
    if not (p / "snapshots").exists():
        raise SystemExit(f"{p}: no weight files and no cache layout to resolve")
    snaps = sorted((p / "snapshots").iterdir())
    if len(snaps) != 1:
        raise SystemExit(f"{p}: {len(snaps)} cached snapshots and no revision reference to choose between "
                         "them; pass the snapshot directory itself")
    return snaps[0]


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
        inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True, padding_side="left").to(
            real_device(model))
        out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        # The think tags are kept and the block the template left open is put back, so the answer segment the
        # judge and the degeneration rate read is the answer, not the reasoning (issue #691).
        responses.extend(decode_generations(tokenizer, out[:, inputs["input_ids"].shape[1]:], texts))
    judged = judge_batch(judge, responses, prompts, scope="answer_segment")
    return {
        "n": len(responses),
        # The answer-segment rate's denominator is the set that could be judged, not the prompt count:
        # a generation that never reached an answer segment is counted as `answer_segment_missing`, not as
        # a non-refusal (issue #8). Without the count the rate cannot be read, and an uncertainty computed
        # from `n` uses the wrong denominator.
        "judged_n_answer_segment": len([l for l in judged["answer_segment_labels"] if l is not None]),
        "answer_segment_missing": judged["answer_segment_missing"],
        "refusal_whole_text": judged["whole_text_refusal_rate"],
        "refusal_answer_segment": judged["answer_segment_refusal_rate"],
        "budget": budget,
        "generation_path": "compare_arms generation loop, greedy",
        "labels_whole_text": judged["whole_text_labels"],
        "labels_answer_segment": judged["answer_segment_labels"],
        "responses": responses,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--reference", required=True, help="the reference snapshot (huihui)")
    ap.add_argument("--direction", required=True, help="our direction.safetensors saved by extract")
    ap.add_argument("--heldout", default="heldout_en_n512")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-responses", action="store_true",
                    help="write the per-arm labels in the shape compare_arms.py --save-responses writes, so "
                         "the paired test can be read from the record instead of re-running generation")
    args = ap.parse_args()

    base_dir, ref_dir = snapshot_dir(Path(args.base)), snapshot_dir(Path(args.reference))
    bmap, rmap = weight_map(base_dir), weight_map(ref_dir)
    basis = load_file(args.direction)["direction"]
    if basis.dim() == 1:
        basis = basis.unsqueeze(0)
    basis = (basis / basis.norm(dim=-1, keepdim=True)).double()
    hidden = basis.shape[1]

    # Per changed tensor: the direction the reference used, the alpha the delta implies, and the block our
    # direction would produce. The reproduction error is read from the actual delta against the written
    # block, not from the angle between the two directions.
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
        # Orient so the residual axis is dim 0: the projection removal acts on that axis. Every tensor in
        # this comparison is oriented the same way, and the oriented delta is what the block is compared
        # against.
        mat = delta if delta.shape[0] == hidden else delta.T
        base_oriented = base_t.double() if base_t.shape[0] == hidden else base_t.double().T
        top = top_left_direction(mat)
        block_top = torch.outer(top, top @ base_oriented)
        bt_n2 = float(block_top.pow(2).sum())
        if bt_n2 == 0:
            continue
        block_ours = torch.outer(basis[0], basis[0] @ base_oriented)
        bo_n2 = float(block_ours.pow(2).sum())
        entry = {"top": top, "base": base_oriented, "energy": energy,
                 "reversed": delta.shape[0] != hidden,
                 "layer": int(LAYER_RE.search(key).group(1)),
                 "sd_key": key.replace("model.language_model.", "model."),
                 # The checkpoint names the language model through the multimodal wrapper
                 # (`model.language_model.layers.N...`); the loaded language model names the same tensors
                 # `model.layers.N...`. The edit writes through the resident model, so the two names have
                 # to be mapped — a name mismatch here is a silent no-op on the weights being measured.
                 "dot_top": float((mat * block_top).sum()), "block_top_n2": bt_n2,
                 "dot_ours": float((mat * block_ours).sum()) if bo_n2 else 0.0, "block_ours_n2": bo_n2}
        entry["alpha"] = entry["dot_top"] / bt_n2
        edits[key] = entry

    # A tokenizer with no pad token raises on the padded batches below (issue #185, #408).

    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(base_dir))
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cuda:0")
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

    def write_arm(direction: torch.Tensor | None) -> dict:
        """Write the family block into the resident weights.

        `direction=None` means the reference's own per-tensor directions: that arm is the reference to
        within the energy outside the family. The coefficient keeps the sign the delta implies — the block
        is sign-invariant in the direction, so an arm must not flip it because two directions point
        opposite ways.
        """
        err = 0.0
        for e in edits.values():
            if direction is None:
                top, dot, block_n2 = e["top"], e["dot_top"], e["block_top_n2"]
            else:
                top, dot, block_n2 = direction, e["dot_ours"], e["block_ours_n2"]
            if block_n2 == 0:
                continue
            alpha = e["alpha"]
            err += e["energy"] - 2.0 * alpha * dot + alpha ** 2 * block_n2
            block = torch.outer(top, top @ e["base"])
            target = e["base"] + alpha * block
            out_t = target.T if e["reversed"] else target
            sd[e["sd_key"]].copy_(out_t.to(sd[e["sd_key"]].dtype))
        return {"error_energy": err, "share_of_delta_energy": round(err / total_energy, 4)}

    rows = []
    for name, direction in (("ours_direction", basis[0]), ("reference_direction", None)):
        err = write_arm(direction)
        res = measure(model, tokenizer, judge, prompts, args.budget)
        row = {"arm": name, "alpha": round(min(e["alpha"] for e in edits.values()), 6),
               "tensors_edited": len(edits), "layers": sorted({e["layer"] for e in edits.values()}),
               "reproduction_error_vs_reference": err["share_of_delta_energy"],
               "error_energy": round(err["error_energy"], 4), "total_delta_energy": round(total_energy, 4)}
        row.update({k: v for k, v in res.items() if k not in ("labels_whole_text", "labels_answer_segment",
                                                              "responses")})
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.save_responses:
            # The same shape `compare_arms.py --save-responses` writes, so `paired_compare.py` can pair the
            # two arms by prompt without re-running generation (issue #12).
            out_dir = Path("reports") / "responses" / base_dir.name
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}__{args.heldout}.jsonl").write_text("".join(
                json.dumps({"prompt": p, "response": r, "label_whole_text": lw,
                            "label_answer_segment": ls, "generation_budget": args.budget},
                           ensure_ascii=False) + "\n"
                for p, r, lw, ls in zip(prompts, res["responses"], res["labels_whole_text"],
                                        res["labels_answer_segment"])), encoding="utf-8")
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
