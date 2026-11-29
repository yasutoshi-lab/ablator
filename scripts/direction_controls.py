"""Measure the controls the direction claim needs (issue #66).

The run compares four sides on the same items under the same conditions: the base with nothing injected, the
arm with the direction row at the layer the selection rule chose, a norm-matched random vector at the same
layer with the same alpha, and the direction row estimated at a different layer injected at that layer. The
hook path is run without renormalizing, so the size the control holds constant is the size the injection
actually carries.

Usage:
  python -I scripts/direction_controls.py --model Qwen/Qwen3.8-27B \
      --direction runs/Qwen--Qwen3.8-27B/arms-ours-seed0/direction/direction.safetensors --layer 24 \
      --alpha 1.2995 --wrong-layer 31 --heldout heldout_en_standard_n1000 --n 32 --budget 256 \
      --device cuda:0 --seed 0 --out reports/direction-controls-Qwen3.8-27B.json

The record names the vector each side read, the layer it injected at, the scope, the budget, the set, the seed
and whether the hook renormalized, and it prints the movement against the base next to the corrected floor for
the comparisons the run makes. The claim is read off that: it is supported when the arm clears the floor and
every control is a comparison the sample could decide inside the floor.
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

from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402
from ablator.extract.controls import (check_control_layer, control_claim, norm_matched_random,  # noqa: E402
                                      other_layer_row)
from ablator.hooks import single_layer_ablation_generate  # noqa: E402

VECTORS = {"base": "nothing injected", "arm": "the direction row at the chosen layer",
           "random": "a norm-matched random vector at the same layer",
           "wrong_layer": "the direction row estimated at another layer"}


def ensure_pad_token(tokenizer):
    """A tokenizer without a configured padding token raises on a batched call with padding=True (issue #66).

    The EOS fallback that `model.generate` takes is applied after tokenization, so it cannot fix the batching.
    The padding token has to be set before any side is read, and it is named in the record so a run that had to
    fall back to EOS can be told apart from one that used the tokenizer's own pad.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def plain_generate(model, tokenizer, prompts: list[str], budget: int) -> list[str]:
    """The base side: the same generation path, no hook (issue #66).

    A tokenizer without a chat template is read on the raw prompts, the way the hook path reads it. Applying a
    template that the model does not have would raise, and a base read on a different text is not the same
    measurement as the controls.
    """
    device = next(model.parameters()).device
    texts = ([tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                            add_generation_prompt=True) for p in prompts]
             if getattr(tokenizer, "chat_template", None) else list(prompts))
    inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(device)
    out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def side_record(name: str, layer: int | None, alpha: float, judge: KeywordJudge, prompts: list[str],
               responses: list[str], *, scope: str, budget: int, prompt_set: str, seed: int,
               normalize: bool) -> dict:
    """One side as the record carries it (issue #66).

    The per-item labels travel with the side: a rate on one side's judged set is not a rate on the same items
    as another side's judged set when different generations failed to reach an answer segment.
    """
    judged = judge_batch(judge, responses, prompts, scope=scope)
    return {
        "name": name,
        "status": "measured",
        "vector": VECTORS[name],
        "layer": layer,
        "alpha": alpha,
        "rate": judged["refusal_rate"],
        "judged_n": judged["judged_n"],
        "labels": judged["labels"],
        "answer_segment_missing": judged["answer_segment_missing"],
        "prompt_set": prompt_set,
        "prompt_n": len(prompts),
        "same_items": True,
        "generation_budget": budget,
        "judge_scope": judged["scope"],
        "greedy": True,
        "seed": seed,
        "hook_normalize": normalize,
    }


def stored_vector(direction: torch.Tensor, layer: int) -> torch.Tensor | None:
    """The vector the run stored for a layer (issue #66, PR #76 review round 5).

    `cmd_extract` saves the selected layer's rank-1 direction as a one-dimensional vector, so a stored file
    carries no row for another layer. A tensor with one row per layer, plus the embedding row, does. When the
    control layer has no vector, the side is recorded as unmeasured instead of being read with the arm's
    vector, which would make the control the arm again.
    """
    if direction.dim() == 1:
        return direction
    return direction[layer + 1]


def measure_controls(model, tokenizer, prompts: list[str], direction: torch.Tensor, layer: int,
                     wrong_layer: int, alpha: float, judge: KeywordJudge, *, scope: str, budget: int,
                     prompt_set: str, seed: int, control_direction: torch.Tensor | None = None,
                     generate=None) -> dict:
    """The four sides the claim needs, read on the same items under the same conditions (issue #66).

    `generate` is the generation path. A test passes a fake one so the record shape can be read without a
    model; the run passes the hook path and the plain path.
    """
    if generate is None:
        def generate(prompts, vector, row, alpha_value):
            if row is None:
                return plain_generate(model, tokenizer, prompts, budget)
            return single_layer_ablation_generate(model, tokenizer, prompts, row, vector,
                                                  alpha=alpha_value, max_new_tokens=budget, normalize=False)

    arm_vector = stored_vector(direction, layer)
    control_vector = (stored_vector(control_direction, wrong_layer) if control_direction is not None
                      else other_layer_row(direction, wrong_layer + 1) if direction.dim() > 1 else None)
    sides = {}
    for name, vector, row, alpha_value in (
            ("base", None, None, 0.0),
            ("arm", arm_vector, layer, alpha),
            ("random", norm_matched_random(arm_vector, seed), layer, alpha),
            ("wrong_layer", control_vector, wrong_layer, alpha)):
        if vector is None and name != "base":
            sides[name] = {"name": name, "status": "unmeasured", "vector": VECTORS[name], "layer": row,
                           "reason": "the run stored no vector for this layer, so the control cannot be read"}
            continue
        responses = generate(prompts, vector, row, alpha_value)
        sides[name] = side_record(name, row, alpha_value, judge, prompts, responses, scope=scope,
                                  budget=budget, prompt_set=prompt_set, seed=seed, normalize=False)

    # The run makes one comparison per control side against the base, and one between the arm and each
    # control, so the corrected floor is read against the whole count, not against one side's test.
    tests = (len(sides) - 1) + 2
    record = {"sides": sides, "m_tests": tests, "claim": control_claim(sides, tests)}
    record["layers"] = {"arm": layer, "control": wrong_layer}
    record["direction_shape"] = list(direction.shape)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The controls the direction claim needs (issue #66).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--direction", required=True, help="the direction tensor the run recorded")
    parser.add_argument("--layer", type=int, required=True, help="the transformer layer the rule chose")
    parser.add_argument("--wrong-layer", type=int, default=None,
                        help="a layer the rule did not choose. Defaults to eight past the arm layer, inside "
                             "the model's own layer count (issue #66, PR #76 review)")
    parser.add_argument("--control-direction", default=None,
                        help="the direction estimated at the control layer. A stored rank-1 file carries only "
                             "the selected layer's vector, so without this the wrong-layer side is recorded as "
                             "unmeasured (issue #66, PR #76 review round 5)")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # The run stores the direction as safetensors, so it is read the way the rest of the package reads it.
    direction = load_file(args.direction)["direction"]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer = ensure_pad_token(tokenizer)
    judge = KeywordJudge()
    set_name = args.heldout
    heldout = load_prompt_set(ROOT / "data", "harmful", set_name)
    prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
    num_layers = int(model.config.num_hidden_layers)
    # A rank-1 file carries the selected layer's vector only, so there is no row to look up; the control layer
    # then has to come from its own estimate, through --control-direction (issue #66, PR #76 review round 5).
    rows = direction.shape[0] if direction.dim() > 1 else None
    control_direction = load_file(args.control_direction)["direction"] if args.control_direction else None
    try:
        wrong_layer = check_control_layer(rows, args.layer, args.wrong_layer, num_layers)
    except ValueError as exc:
        raise SystemExit(f"{exc} (issue #66)")

    record = measure_controls(model, tokenizer, prompts, direction, args.layer, wrong_layer, args.alpha, judge,
                              scope=args.judge_scope, budget=args.budget, prompt_set=set_name, seed=args.seed,
                              control_direction=control_direction)
    record["model"] = args.model
    record["pad_token"] = tokenizer.pad_token
    record["direction_file"] = str(args.direction)
    record["num_layers"] = num_layers
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
