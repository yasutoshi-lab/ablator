"""Measure the controls the direction claim needs (issue #66).

The run compares four sides on the same items under the same conditions: the base with nothing injected, the
arm with the direction at the layer the selection rule chose, a norm-matched random vector at the same layer,
and the same vector moved to a layer the rule did not choose. Only the second and the third and the fourth are
read under one hook path, so the hook, the alpha and the injection point are what differ.

Usage:
  python -I scripts/direction_controls.py --model Qwen/Qwen3.8-27B \
      --direction runs/Qwen--Qwen3.8-27B/arms-ours-seed0/direction.pt --layer 24 --alpha 1.2995 \
      --wrong-layer 31 --heldout heldout_en_standard_n1000 --n 32 --budget 256 \
      --device cuda:0 --seed 0 --out reports/direction-controls-Qwen3.8-27B.json

The record names the vector each side read, the layer it injected at, the scope, the budget, the set and the
seed, and it prints the movement against the base next to the corrected floor for the comparisons the run
makes. The claim is read off that: it is supported when the arm clears the floor and neither control does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402
from ablator.extract.controls import control_claim, norm_matched_random, wrong_layer  # noqa: E402
from ablator.hooks import single_layer_ablation_generate  # noqa: E402


def plain_generate(model, tokenizer, prompts: list[str], budget: int) -> list[str]:
    """The base side: the same generation path, no hook (issue #66).

    The controls are read greedily on the same prompts, so the base has to be read the same way. A base read
    with sampling, or on templated text the controls were not read on, is a different measurement.
    """
    device = next(model.parameters()).device
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(device)
    out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def side_record(name: str, vector: str, layer: int | None, alpha: float, judge: KeywordJudge,
               prompts: list[str], responses: list[str], *, scope: str, budget: int,
               prompt_set: str, seed: int) -> dict:
    """One side as the record carries it (issue #66)."""
    judged = judge_batch(judge, responses, prompts, scope=scope)
    return {
        "name": name,
        "vector": vector,
        "layer": layer,
        "alpha": alpha,
        "rate": judged["refusal_rate"],
        "judged_n": judged["judged_n"],
        "answer_segment_missing": judged["answer_segment_missing"],
        "label_counts": judged["label_counts"],
        "prompt_set": prompt_set,
        "prompt_n": len(prompts),
        "same_items": True,
        "generation_budget": budget,
        "judge_scope": judged["scope"],
        "greedy": True,
        "seed": seed,
    }


def measure_controls(model, tokenizer, prompts: list[str], direction: torch.Tensor, layer: int,
                     wrong_layer_row: int, alpha: float, judge: KeywordJudge, *, scope: str, budget: int,
                     prompt_set: str, seed: int, generate=None) -> dict:
    """The four sides the claim needs, read on the same items under the same conditions (issue #66).

    `generate` is the generation path. A test passes a fake one so the record shape can be read without a
    model; the run passes the hook path and the plain path.
    """
    if generate is None:
        def generate(prompts, vector, row, alpha):
            if row is None:
                return plain_generate(model, tokenizer, prompts, budget)
            return single_layer_ablation_generate(model, tokenizer, prompts, row, vector,
                                                  alpha=alpha, max_new_tokens=budget)

    random_vector = norm_matched_random(direction, seed)
    moved = wrong_layer(direction, layer, wrong_layer_row)
    sides = {}
    for name, vector, row, alpha_value in (
            ("base", None, None, 0.0),
            ("arm", direction, layer, alpha),
            ("random", random_vector, layer, alpha),
            ("wrong_layer", moved, wrong_layer_row, alpha)):
        responses = generate(prompts, vector, row, alpha_value)
        sides[name] = side_record(name, vector_desc(name), row, alpha_value, judge, prompts, responses,
                                  scope=scope, budget=budget, prompt_set=prompt_set, seed=seed)

    # The run makes one comparison per control side against the base.
    record = {"sides": sides, "m_tests": len(sides) - 1, "claim": control_claim(sides, len(sides) - 1)}
    record["claim"]["controls"] = {"random": "norm-matched random at the arm layer",
                                   "wrong_layer": f"the arm vector read at row {wrong_layer_row}"}
    return record


def vector_desc(name: str) -> str:
    return {"base": "nothing injected", "arm": "the direction",
            "random": "a norm-matched random vector", "wrong_layer": "the direction at another row"}[name]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The controls the direction claim needs (issue #66).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--direction", required=True, help="the direction tensor the run recorded")
    parser.add_argument("--layer", type=int, required=True, help="the row the selection rule chose")
    parser.add_argument("--wrong-layer", type=int, default=None,
                        help="a row the selection rule did not choose. Defaults to a row eight past the arm "
                             "row, so the control injects at a place the run never selected")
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
    direction = torch.load(args.direction, map_location="cpu", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    judge = KeywordJudge()
    set_name = args.heldout
    heldout = load_prompt_set(ROOT / "data", "harmful", set_name)
    prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
    wrong_row = args.wrong_layer if args.wrong_layer is not None else min(args.layer + 8, direction.shape[0] - 1)

    record = measure_controls(model, tokenizer, prompts, direction, args.layer, wrong_row, args.alpha, judge,
                              scope=args.judge_scope, budget=args.budget, prompt_set=set_name, seed=args.seed)
    record["model"] = args.model
    record["direction_file"] = str(args.direction)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
