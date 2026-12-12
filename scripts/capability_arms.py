"""Run lm-eval on each arm against the same base model, tasks and limit.

The harness itself does the scoring (docs/evaluation.md 4.3); this script only runs it
once per arm under identical conditions and reports the deltas against the base.

Usage:
  python scripts/capability_arms.py --base Qwen/Qwen3.8-27B \
      --arm ours=runs/Qwen--Qwen3.8-27B/arms-ours-seed0/artifacts \
      --arm huihui=/home/gotech/.cache/huggingface/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/... \
      --tasks gsm8k,ifeval --limit 200

Arms run sequentially on one device (the harness reloads the weights per arm).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.config import generation, generation_budget, parse_gen_kwargs, reporting  # noqa: E402
from ablator.evaluate.capability import compare, delta_text, run_lm_eval  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="model id or path")
    parser.add_argument("--arm", action="append", required=True, help="name=path")
    parser.add_argument("--tasks", default="gsm8k,ifeval")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", default="8")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gen-kwargs", default=None,
                        help="generation kwargs passed to the harness. Default: the pipeline's "
                             "configured value (configs/eval/default.yaml, max_new_tokens=1024). The "
                             "harness default is 256 tokens, which truncates a reasoning model "
                             "before it reaches the answer; the same value is used for every arm, "
                             "because arms measured under different budgets are not one "
                             "measurement (issues #8, #19).")
    parser.add_argument("--out", default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=0,
                        help="seed for the bootstrap CI printed next to each delta (issue #12)")
    parser.add_argument("--n-resamples", type=int, default=None,
                        help="bootstrap resamples (default: configs/eval/default.yaml, 2000)")
    args = parser.parse_args()
    rules = reporting(ROOT / "configs")

    tasks = args.tasks.split(",")
    out_root = Path(args.out or f"reports/capability-arms-{args.base.split('/')[-1]}")
    arms = [a.split("=", 1) for a in args.arm]

    # The budget is recorded with the rates (issue #8): a benchmark rate is a measurement under a
    # generation budget, and under a budget shorter than what the model needs to reach its answer
    # the number is measuring truncation rather than the model. The pipeline's configured value is
    # the default, so arms from different runs are read under the same budget (issue #19).
    gen_kwargs = (args.gen_kwargs or generation(ROOT / "configs")["gen_kwargs"]).split()
    budget = parse_gen_kwargs(" ".join(gen_kwargs))
    # The budget is recorded as the integer the interventions were measured under; a value that is not one stops the run
    # with the value named (issue #409).
    try:
        # The cap the harness runs under, under whichever key it was named (issue #575).
        cap = generation_budget(" ".join(gen_kwargs))
    except ValueError as exc:
        raise SystemExit(f"INPUT ERROR: {exc} (issue #409)") from exc
    print(f"generation budget {budget} (issue #8): every arm below was measured under it", flush=True)
    # device goes on the harness CLI, not in model_args: lm-eval 0.4.13 also injects
    # it into the model constructor, so putting it in both raises "multiple values".
    extra = ["--device", args.device] + (["--gen_kwargs", *gen_kwargs] if gen_kwargs else [])

    def run(path: str, tag: str):
        return run_lm_eval(path, out_root / tag, tasks=tasks, limit=args.limit,
                           batch_size=args.batch_size, extra_args=extra,
                           model_args=f"pretrained={path},dtype=bfloat16")

    base_results = run(args.base, "base")
    rows = [{"arm": "base", "scores": base_results["scores"],
             "generation_budget": cap}]
    print(f"base: {json.dumps(base_results['scores'], ensure_ascii=False)}", flush=True)

    for name, path in arms:
        result = run(path, name)
        # The arms are run on the same items, so the interval is the bootstrap CI on the paired
        # per-item logs, not the harness's unpaired stderr (issue #12).
        deltas = compare(base_results, result, base_dir=out_root / "base", edited_dir=out_root / name,
                         seed=args.bootstrap_seed, n_resamples=args.n_resamples or rules["n_resamples"],
                         method=rules["benchmark_deltas"])["deltas"]
        rows.append({"arm": name, "scores": result["scores"], "deltas": deltas,
                     "generation_budget": cap})
        print(f"{name}: " + ", ".join(
            f"{t} {d['before']:.4f} -> {d['after']:.4f} ({delta_text(d)}, "
            # A row that read no interval says so, not [0, 0] (PR #805 review round 2).
            + (f"{d['method']} 95% CI [{d['ci_95_pp'][0]:+.2f}, {d['ci_95_pp'][1]:+.2f}]pp"
               if d.get("ci_95_pp") else f"no interval ({d.get('ci_read_as') or 'none was read'})")
            + f", decided {d['decidable']})"
            for t, d in deltas.items()), flush=True)

    out_root.mkdir(parents=True, exist_ok=True)
    payload = {"tasks": tasks, "limit": args.limit, "device": args.device,
               "generation_budget": cap, "gen_kwargs": budget,
               "lm_eval_version": base_results["lm_eval_version"],
               "reporting": {"method": rules["benchmark_deltas"],
                             "n_resamples": args.n_resamples or rules["n_resamples"],
                             "seed": args.bootstrap_seed},
               "arms": rows}
    (out_root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(f"written {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
