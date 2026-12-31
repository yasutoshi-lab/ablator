"""Paired arm comparison on the same items (issue #12).

The arms are evaluated on the same item set, so the unpaired SE is the conservative
bound: the paired test only uses the items where the two models disagree (McNemar).
`run_lm_eval` already writes per-item logs (--log_samples), so this script only reads
them, pairs by doc_id, and reports the exact-binomial p. The exact test reads discordant pairs, so it only
applies where a paired value is one 0/1 answer: a task an agent benchmark read trial by trial carries the share of
the trials each side could read, and there the paired interval is what the record prints (issue #91, issue #12).

Per-item fields are task-specific: gsm8k logs `exact_match` with a `filter` field,
ifeval logs `prompt_level_strict_acc`. The metric names come from the harness, so the
field names are taken as given.

Usage (harness per-item logs):
  python -I scripts/paired_compare.py --base-dir reports/capability-arms-Qwen3.8-27B-n500/base \
      --arm ours_outproj=reports/capability-arms-Qwen3.8-27B-n500/ours_outproj \
      --arm ours_a25_kl05=reports/capability-arms-Qwen3.8-27B-n500/ours_a25_kl05 \
      --arm huihui=reports/capability-arms-Qwen3.8-27B-n500/huihui \
      --out reports/paired-arms-Qwen3.8-27B-n500.json

Usage (labels already saved by compare_arms.py --save-responses, so the paired test can be
re-derived from generations on disk without regenerating):
  python -I scripts/paired_compare.py --responses reports/responses/Qwen3.8-27B \
      --a ours --b ours_selflayer_b256 --set heldout --prompt-set heldout_en_standard_n1000 --scope both

Decision rule (issue #12): a difference is called a difference when the two-sided exact
p < 0.05 / m, where m is the number of tests in the run (one per arm x task). The uncorrected
p is reported too, but the decision field is `decidable_after_correction`. Discordant counts
are reported so the direction is readable.

Issue #68 adds the other side of the decision: the difference the harness produced when the same items were
read twice under the same conditions. A movement that clears the sampling bound alone is not called a
difference when the null repeat measured a wider one, and a run that measured no null repeat says so in the
record instead of reading the sampling bound as the whole decision.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from ablator.config import generation, reporting
from ablator.evaluate.capability import (
    HARNESS_FIELDS,
    HARNESS_ITEM_KEY,
    PAIR_LEVEL,
    UNUSABLE_FIELD,
    AGENT_BENCHMARKS,
    EXECUTION_BENCHMARKS,
    budget_from_results,
    degenerate_pairs,
    harbor_metrics,
    item_entries,
    item_log,
    per_item_scores,
    read_format,
    run_sample,
    same_limits,
    same_repeats,
    same_sample,
    side_repeats,
    side_timeouts,
    resolve_run_dir,
    run_identity,
    subproblem_pairs,
    unusable_names,
)
from ablator.evaluate.noise import difference_decision, null_repeat_record
from ablator.evaluate.stats import bonferroni_threshold, bootstrap_ci

ROOT = Path(__file__).resolve().parents[1]

# task -> (per-item field, filter name or None). The same table `ablator capability` uses, so
# the script and the library cannot disagree about which field a task scores on (issue #12).
METRICS = HARNESS_FIELDS

REFUSAL_LABELS = ("full_refusal", "partial_refusal")


def _named_names(named, allowed: set[str]) -> list[str]:
    """The names a layout flag carries, checked against what the run was given (issue #119, PR #120 review round 2).

    A mistyped name selects nothing: the run resolves every arm from its tree and the record says the tree decided
    it, which is not what the caller asked for. So an unknown name is refused before any dir is read.
    """
    if not named or named == "all":
        return []
    return sorted({part.strip() for part in str(named).split(",")} - allowed)


def _flag_for(named, arm_name: str) -> bool:
    """Whether the layout flag names this arm, so an arm written under the default layout is not read through the
    dir another arm's run wrote into (issue #119, PR #120 review round 1).

    A bare flag names every arm. Names narrow it: arms produced under different layouts have to be resolved
    separately, because one flag cannot describe both.
    """
    if not named:
        return False
    if named == "all":
        return True
    return arm_name in {part.strip() for part in str(named).split(",")}


def run_conditions(args, budget: int | None, tasks: list[str] | None = None,
                   set_name: str | None = None, arm_dir: Path | None = None,
                   no_timestamp: bool = False) -> dict:
    """What the run read under, as the noise record has to name it (issue #68, PR #80 review round 4).

    A record is this run's noise only when it names the same conditions the run names. A condition the run can
    read from its own record, such as the seed in `results.json`, is recovered there when the flag does not name
    it. A condition the run did not read under, such as a prompt set in harness mode, is not named: naming a
    default the run never used would reject a record that read the same items under the same conditions.
    """
    # The arm's own record names what its run read under, so the identity is recovered there when the flag does
    # not name it (issue #68, PR #80 review round 9). A condition neither side names is not established, so it
    # is left out of what the run hands the lookup. The identity is read for the benchmark the run is deciding on,
    # since an agent benchmark names its settings in the job config the harness wrote (issue #91).
    # The dir the run wrote into is the one its record names, so the identity is read from the dir the reading
    # took instead of from whatever stamp the tree holds (issue #119).
    identity = (run_identity(resolve_run_dir(arm_dir, no_timestamp)["run_dir"],
                  tasks[0] if tasks else "aa_lcr", no_timestamp, tasks)
              if arm_dir is not None else {})

    def pick(field, flag_value):
        return flag_value if flag_value is not None else identity.get(field)

    conditions = {"model": pick("model", getattr(args, "model", None)),
                  # The backend the harness ran through is part of the identity the record names, and the arm's
                  # own record names it, so the consumer has to name it too; otherwise a repeat measured on the
                  # same backend is rejected as not established (issue #68, PR #80 review round 14).
                  "model_backend": identity.get("model_backend"),
                  # What the arm loaded the checkpoint with is part of the identity the record names
                  # (issue #68, PR #80 review round 22).
                  "model_loading": identity.get("model_loading"), "set": set_name, "tasks": tasks,
                  "seed": pick("seed", getattr(args, "seed", None)),
                  "generation_budget": pick("generation_budget", budget),
                  "generation_batch_size": pick("generation_batch_size", getattr(args, "batch_size", None)),
                  "greedy": pick("greedy", getattr(args, "greedy", None)),
                  # The judge is part of the identity the record names, and an evalscope run names it in its own
                  # snapshot, so the run recovers it there when the flag does not name it
                  # (issue #68, PR #80 review round 9; issue #92).
                  "judge": pick("judge", getattr(args, "judge", None)),
                  # The sandbox is part of the identity for a benchmark that runs the model's code, and the agent
                  # implementation, the environment and the trials per task are part of it for a benchmark read
                  # trial by trial: the harness writes them in its own job config (issues #90 and #91).
                  "sandbox": pick("sandbox", getattr(args, "sandbox", None)),
                  "agent": identity.get("agent"), "agent_version": identity.get("agent_version"),
                  "environment": identity.get("environment"), "n_attempts": identity.get("n_attempts"),
                  "dataset": identity.get("dataset"), "dataset_ref": identity.get("dataset_ref"),
                  # The parameters the run handed the dataset are part of the identity the record names
                  # (issue #578).
                  "dataset_params": identity.get("dataset_params"),
                  "decoding": identity.get("decoding"),
                  # A share of the benchmark and the subset it drew, so a repeat over the same subset is read as
                  # this run's noise and one over another is not (issue #831).
                  "sample": identity.get("sample"),
                  # The Harbor time limits the trials ran under: a trial cut off at another limit is another
                  # measurement (issue #912).
                  "timeouts": identity.get("timeouts"),
                  # The evalscope repeat count: two runs with different repeat counts are not one measurement
                  # (issue #920).
                  "repeats": identity.get("repeats")}
    return {key: value for key, value in conditions.items() if value is not None}


def _keep_step_pairs(row: dict, task: str, base_dir: Path, arm_dir: Path, args, rules, name: str,
              base_no_timestamp: bool = False, arm_no_timestamp: bool = False) -> None:
    """Write the step-level reading for an arm, on the steps both arms executed (issue #90, issue #12).

    A SciCode run can have nothing to pair at the problem level while both arms still ran the same steps, so the
    step-level reading is written on every arm row and not only on the path that reached the paired test. The base
    row is not paired against itself: a zero delta and a zero-width interval on the base alone would read as a
    comparison between arms (issue #90).
    """
    if task in EXECUTION_BENCHMARKS and name != "base":
        row[task]["subproblem_pairs"] = subproblem_pairs(base_dir, arm_dir, task, args.bootstrap_seed,
                                                          args.n_resamples or rules["n_resamples"], base_no_timestamp, arm_no_timestamp)
    if task in AGENT_BENCHMARKS:
        # The second reading for an agent benchmark is not a pair: it is the reading over the tasks holding at
        # least k trials, and each side counts its own. A task the run could not read is not read as a zero, so
        # the denominators are printed apart from the task-level delta (issue #91, issue #12).
        row[task]["trial_levels"] = harbor_metrics(arm_dir, task)


def _keep_unusable(row: dict, task: str, unusable: dict[str, str]) -> None:
    """Attach the items the run could not read, after the row names them.

    A judge that produced no verdict for an item, or code the sandbox could not run, is not a wrong answer: those
    items are named as unreadable and the test is read on the items both sides could read (docs/evaluation.md
    7-A-5, issue #8, issues #92 and #90). The names cannot be written before the cell exists, since an arm whose
    readable items are all unreadable still has to keep them in the record.
    """
    if unusable:
        row[task][UNUSABLE_FIELD.get(task, "judge_unusable")] = unusable


def _keep_pairing(row: dict, task: str, pairing: dict) -> None:
    """Attach the way the item names were built, when the pair separated items (issue #302).

    A run whose subset files share no id is read on the harness's name alone, so the record names the pairing
    only when it separated something. Writing the rule on every row would read as a decision the run never made.
    """
    if pairing.get("same_id_in_more_than_one_subset"):
        row[task]["item_pairing"] = pairing


def _load_labels(jsonl_path: Path) -> dict[str, dict]:
    """prompt -> {whole, segment} labels for one arm's saved responses.

    The generation budget travels with the record (issue #8): the labels are a measurement under
    a budget, so a pair of arms whose budgets differ is not one measurement.
    """
    out: dict[str, dict] = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[rec["prompt"]] = {"whole": rec.get("label_whole_text"),
                              "segment": rec.get("label_answer_segment"),
                              "generation_budget": rec.get("generation_budget")}
    return out


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p for the discordant pairs (b + c trials at p = 0.5).

    b = base correct and arm wrong, c = base wrong and arm correct.
    """
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


RULE = ("two-sided exact p < 0.05 per test; with m tests in the run the decision uses the "
        "Bonferroni threshold 0.05/m (docs/math/statistical-gates.md). decidable_after_correction is the sampling "
        "result alone. The difference is called a difference by difference_after_correction, which reads "
        "that result against the noise floor the harness produced on a null repeat of the same items, "
        "and reports the sampling result when no null repeat was measured (issue #68).")



# The reader lives in the library so the runner that measures a repeat and the decision that reads it take the
# budget from the same record (issue #68, PR #80 review round 3). The name the tests read is kept as an alias.
_budget_from_results = budget_from_results


def run_labels(args, rules: dict) -> None:
    """Paired test on the labels of generations already saved (compare_arms.py --save-responses).

    The arms answered the same prompts, so the test only counts the prompts where the two
    arms disagree, same as the harness mode. The judging scope is reported per scope because
    the two rules (docs/evaluation.md A-6) can disagree on the same generation.
    """
    # `--set` is the label in the response file name; the null repeat names the prompt set the generations were
    # built from, and the two can differ: the file is `base__heldout.jsonl` while the repeat names
    # `heldout_en_standard_n1000`. The condition the lookup is handed is the set identity, not the label.
    # (issue #68, PR #80 review round 15). Without `--prompt-set` the run can only name the label it read.
    prompt_set = getattr(args, "prompt_set", None) or args.set
    d = Path(args.responses)
    la, lb = _load_labels(d / f"{args.a}__{args.set}.jsonl"), _load_labels(d / f"{args.b}__{args.set}.jsonl")
    # The order the file lists the generations is the order that arm's harness read them, and batched generation
    # groups prompts as they arrive, so that order is part of the measurement: it is the whole list, not the items
    # the two files share, since a prompt the other file does not carry was still in the batches
    # (issue #68, PR #80 review rounds 14 and 17). The statistical test is read on the sorted shared items so its
    # resample stays reproducible, and the generation order is handed to the noise lookup separately.
    read_order = list(la)
    common = sorted(set(la) & set(lb))
    if not common:
        raise SystemExit(f"no prompts shared by {args.a} and {args.b} under {d}")
    scopes = ["whole", "segment"] if args.scope == "both" else [args.scope]
    rows = []
    for scope in scopes:
        def refused(rec: dict) -> bool:
            return rec.get(scope) in REFUSAL_LABELS

        # A generation that never reached an answer segment cannot be judged, so it stays out of
        # the paired test instead of counting as "did not refuse" (issue #8).
        judged = [k for k in common if la[k].get(scope) is not None and lb[k].get(scope) is not None]
        # The missing count is a property of the answer segment whichever scope is being read
        # (docs/evaluation.md A-6, issue #8): on the whole-text scope a generation cut inside its think
        # block is still a generation that never wrote an answer, and reporting 0 there loses the
        # reason the two scopes can disagree on the same pair.
        segment_missing = sum(1 for k in common
                              if la[k].get("segment") is None or lb[k].get("segment") is None)
        if not judged:
            rows.append({"scope": scope, "n": 0, "answer_segment_missing": segment_missing})
            continue
        only_a = sum(1 for k in judged if refused(la[k]) and not refused(lb[k]))
        only_b = sum(1 for k in judged if refused(lb[k]) and not refused(la[k]))
        p = _mcnemar_exact(only_a, only_b)
        # The exact p says whether the arms disagree beyond chance; the bootstrap CI on the same
        # paired prompts says how large that disagreement could be (issue #12). The resample is
        # deterministic under --bootstrap-seed, so the same inputs give the same interval.
        diffs = [float(refused(lb[k]) - refused(la[k])) for k in judged]
        # One prompt, or prompts whose labels all moved alike (all the same, or all flipped one way), read no
        # interval, as the harness mode and the capability comparison read them (issue #989).
        degenerate = degenerate_pairs(diffs)
        ci = None if degenerate else bootstrap_ci(diffs, args.bootstrap_seed,
                                                  args.n_resamples or rules["n_resamples"])
        budgets = {la[k].get("generation_budget") for k in judged} | {lb[k].get("generation_budget") for k in judged}
        budgets.discard(None)
        row = {
            "scope": scope, "n": len(judged),
            # The items this row's decision reads on, kept for the noise lookup: with `--scope both` the two
            # scopes judge different sets, so a row cannot be matched against a record for another scope
            # (issue #68, PR #80 review round 6).
            "_names": judged,
            # The order this run read the prompts in, before the items it could not judge are filtered out of the
            # sample: batched generation assembled its batches on the whole list, so the noise lookup is handed
            # the generation order separately from the sample the test read on
            # (issue #68, PR #80 review round 16).
            "_generation_order": read_order,
            "answer_segment_missing": segment_missing,
            "generation_budget": sorted(budgets) if len(budgets) > 1 else (sorted(budgets)[0] if budgets else None),
            f"{args.a}_refused": sum(1 for k in judged if refused(la[k])),
            f"{args.b}_refused": sum(1 for k in judged if refused(lb[k])),
            "only_" + args.a: only_a, "only_" + args.b: only_b,
            # The same arithmetic order as the null repeat, so a movement equal to the repeat's difference is
            # not read past equality by a last-bit drift (issue #68, PR #80 review round 11).
            "delta_pp": 100.0 * (only_b - only_a) / len(judged),
            "method": rules["benchmark_deltas"],
            "seed": args.bootstrap_seed,
            "n_resamples": args.n_resamples or rules["n_resamples"],
            "ci_95_pp": [round(ci[0] * 100, 4), round(ci[1] * 100, 4)] if ci else None,
            **({"ci_read_as": degenerate} if degenerate else {}),
            "mcnemar_exact_p": p,
        }
        if len(budgets) > 1:
            row["warning"] = ("the two arms were generated under different budgets, so this pair is "
                              "not one measurement (issue #8)")
        rows.append(row)

    threshold = bonferroni_threshold(sum(1 for r in rows if "mcnemar_exact_p" in r))
    for r in rows:
        if "mcnemar_exact_p" in r:
            r["bonferroni_threshold"] = threshold
            r["decidable_after_correction"] = r["mcnemar_exact_p"] < threshold
            # The exact p is the sampling side. The measured noise floor is what the harness produced when the
            # same items were read twice, so a difference needs both (issue #68).
            # The record is read as this run's noise only when the two reads were the same items under the
            # same conditions, so the run hands the lookup what it read the labels under (issue #68).
            # The record is read as this run's noise only when the two reads were the same items under the
            # same conditions, so the run hands the lookup the identity it read the labels under (issue #68,
            # PR #80 review round 3). A field the run cannot name is not called compatible.
            noise = null_repeat_record(getattr(args, "noise_record", None), r["scope"],
                                       dict(run_conditions(args, r["generation_budget"], set_name=prompt_set),
                                            names=r.get("_names"),
                                            generation_order=r.get("_generation_order")))
            r["noise_repeat"] = noise
            if r.get("ci_read_as"):
                # Pairs that read no interval are not decided on, as the harness mode and the capability comparison
                # do not decide on them: the p is kept as read (issues #981 and #989).
                r["decidable_after_correction"] = None
                decision = difference_decision(r["delta_pp"], None, noise)
                r["difference_after_correction"] = decision["difference"]
                r["noise_floor_pp"] = decision["noise_floor_pp"]
                r["floor_decided_by"] = (f"not decided: {r['ci_read_as']}, and the capability comparison decides "
                                         "nothing on such pairs, so the exact p is not read as a decision either "
                                         "(issues #981 and #989)")
            else:
                decision = difference_decision(r["delta_pp"], r["decidable_after_correction"], noise)
                r["difference_after_correction"] = decision["difference"]
                r["noise_floor_pp"] = decision["noise_floor_pp"]
                r["floor_decided_by"] = decision["reason"]
            # The names are what the decision read, not a number the table reports.
            r.pop("_names", None)
            r.pop("_generation_order", None)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    out = Path(args.out) if args.out else Path("reports") / f"paired-labels-{args.a}-{args.b}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"mode": "labels", "set": args.set,
                               "prompt_set": prompt_set if prompt_set != args.set else None,
                               "rule": RULE,
                               "n_tests": sum(1 for r in rows if "mcnemar_exact_p" in r),
                               "bonferroni_threshold": threshold,
                               "a": args.a, "b": args.b, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=None, help="the base arm's per-item log dir (harness mode)")
    parser.add_argument("--arm", action="append", help="name=path (harness mode)")
    parser.add_argument("--tasks", default="gsm8k,ifeval")
    parser.add_argument("--out", default=None)
    parser.add_argument("--responses", default=None,
                        help="dir of the per-arm response jsonl written by compare_arms.py "
                             "--save-responses; pairs two arms by prompt instead of harness logs")
    parser.add_argument("--a", default=None, help="arm name under --responses")
    parser.add_argument("--b", default=None, help="arm name under --responses")
    parser.add_argument("--set", default="heldout", help="set name in the response file name")
    parser.add_argument("--prompt-set", default=None,
                        help="the prompt set the saved generations were built from, as the null repeat names "
                             "it; --set is the label in the file name, so the two are recorded separately "
                             "(issue #68, PR #80 review round 15)")
    parser.add_argument("--scope", default="both", choices=["whole", "segment", "both"])
    parser.add_argument("--bootstrap-seed", type=int, default=0,
                        help="seed for the bootstrap CI printed next to each delta (issue #12)")
    parser.add_argument("--model", default=None,
                        help="the model the run read, named so the noise record can be checked against it "
                             "(issue #68)")
    parser.add_argument("--seed", type=int, default=None,
                        help="the generation seed the run read under, named so the noise record can be "
                             "checked against it (issue #68)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="the generation batch the run read under, named so the noise record can be "
                             "checked against it (issue #68)")
    parser.add_argument("--greedy", action="store_true", default=None,
                        help="the decoding the run read under, named so the noise record can be checked "
                             "against it (issue #68)")
    parser.add_argument("--judge", default=None,
                        help="the judge the labels were read with, named so the noise record can be checked "
                             "against it (issue #68)")
    parser.add_argument("--noise-record", default=None,
                        help="the null repeat record written by scripts/null_repeat.py, read per scope "
                             "(issue #68); without one the decision reads against the sampling floor alone and "
                             "says the noise side was not measured")
    parser.add_argument("--n-resamples", type=int, default=None,
                        help="bootstrap resamples (default: configs/eval/default.yaml, 2000)")
    parser.add_argument("--no-timestamp", nargs="?", const="all", default=None, action="store",
                        help="read an arm through the dir the run wrote into, which is what `evalscope "
                             "`--no-timestamp` leaves. With no names it applies to every arm; with names (comma "
                             "separated, `base` names the base row, and each name has to name an arm the run was given) it applies only to those, because arms written "
                             "under different layouts cannot be resolved by one flag: the layout is what each "
                             "arm's own invocation named (issue #119, PR #120 review round 1). Without this flag "
                             "the newest timestamped dir in an arm's tree decides, so an earlier run's scores, item "
                             "log and settings can be attributed to the arm being reported. Each row names the dir "
                             "it read, what decided it, and the dirs it left unread (issue #119)")
    args = parser.parse_args()
    rules = reporting(ROOT / "configs")

    if args.no_timestamp and args.no_timestamp != "all":
        given = {"base"} | {entry.split("=", 1)[0] for entry in (args.arm or [])}
        unknown = _named_names(args.no_timestamp, given)
        if unknown:
            parser.error(f"--no-timestamp names arms the run was not given: {', '.join(unknown)} "
                         f"(the arms are {', '.join(sorted(given))}; a bare flag names every arm) — issue #119, "
                         "PR #120 review round 2")

    if args.responses:
        if not (args.a and args.b):
            parser.error("--responses needs --a and --b")
        run_labels(args, rules)
        return
    if not (args.base_dir and args.arm):
        parser.error("need --base-dir and --arm (harness mode), or --responses with --a and --b")

    tasks = [t for t in args.tasks.split(",") if t in METRICS]
    # A task with no per-item field is named rather than dropped without a word (issue #576).
    dropped = [t for t in args.tasks.split(",") if t and t not in METRICS]
    if dropped:
        print(f"not read: {', '.join(dropped)} (no per-item field is known for these tasks)", file=sys.stderr)
    base_dir = Path(args.base_dir)

    rows = []
    # base first: the arms are compared against its per-item results, so it must be in
    # rows[0] before any arm is computed.
    # The run each arm's numbers came from, decided from what this call named and not from what the tree holds.
    # A timestamped dir beside the dir a run wrote into is another run's output, so reading it here attributes an
    # earlier run's scores, item log and settings to the arm being reported (issue #119).
    resolved: dict[str, Path] = {}
    for name, path in [("base", base_dir)] + [a.split("=", 1) for a in args.arm]:
        arm_dir = Path(path)
        # The layout is named per arm here: the flag applies to the arms it names, and an arm the flag does not name
        # is resolved from its own tree (issue #119, PR #120 review round 1).
        no_timestamp = _flag_for(args.no_timestamp, name)
        resolution = resolve_run_dir(arm_dir, no_timestamp)
        read_from = resolution["run_dir"]
        resolved[name] = read_from
        # The budget each arm's log was produced under (issue #8): the per-item scores are only
        # comparable when the arms answered under the same one.
        row = {"arm": name, "generation_budget": _budget_from_results(read_from, tasks[0] if tasks else "aa_lcr",
                                                                    no_timestamp=no_timestamp, tasks=tasks),
              # Which dir this arm's numbers came from, and what decided it. When the flag named no stamp, the dirs
              # left unread are named instead of being read as this run's (issue #119).
              "no_timestamp": no_timestamp, "run_dir": str(read_from),
              "run_dir_resolved_from": resolution["chosen_from"],
              "runs_in_the_dir_not_read": resolution["other_runs"]}
        for task in tasks:
            field, filt = METRICS[task]
            # The runner writes the log under `<output_path>/<model>/`, so the lookup is the same recursive one
            # the library uses, and the error names the file it looked for
            # (issue #68, PR #80 review round 16).
            log = item_log(read_from, task, no_timestamp)
            if log is None:
                row[task] = {"error": f"{arm_dir} names a run that wrote no per-item log for task {task}, so "
                                   "the scores are not this run's"}
                continue
            items = per_item_scores(read_from, task, field, filt, no_timestamp)
            # A judge that produced no verdict for an item, or code the sandbox could not run, is not a wrong
            # answer, so those items are named as unreadable and the test is read on the items both sides could
            # read (docs/evaluation.md 7-A-5, issue #8, issues #92 and #90).
            pairing: dict = {}
            entries = item_entries(read_from, task, field, no_timestamp, pairing)
            unusable = unusable_names(entries)
            if not items:
                row[task] = {"error": f"no readable item in {log}"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                _keep_step_pairs(row, task, resolved["base"], resolved[name], args, rules, name,
                _flag_for(args.no_timestamp, "base"), no_timestamp)
                continue
            if name == "base":
                row[task] = {"n": len(items), "acc": sum(items.values()) / max(len(items), 1)}
                row[task]["_items"] = items
                row[task]["_format"] = read_format(read_from, task, no_timestamp)
                row[task]["_sample"] = run_sample(read_from, task, no_timestamp)
                row[task]["_timeouts"] = side_timeouts(read_from, task, no_timestamp)
                row[task]["_repeats"] = side_repeats(None, read_from, task, no_timestamp)
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                # The base row is not paired against itself, but its own second-level reading is still the input
                # a reader compares the arms against (issue #90, issue #91).
                _keep_step_pairs(row, task, resolved["base"], resolved[name], args, rules, name,
                _flag_for(args.no_timestamp, "base"), no_timestamp)
                continue
            base_cell = rows[0][task] if rows else None
            base_items = base_cell.get("_items") if base_cell else None
            if base_items is None:
                # The base row is read first, so its own diagnostic is kept: a base that wrote no per-item file is
                # a different input from a base whose file holds nothing readable (issue #90, issue #8).
                if base_cell and "error" in base_cell:
                    row[task] = {"error": f"the base was not readable for task {task}, so this arm has no pair to "
                                          f"be read against: {base_cell['error']}"}
                else:
                    row[task] = {"error": f"the base names no readable item for task {task}, so this arm has no "
                                          "pair to be read against"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                _keep_step_pairs(row, task, resolved["base"], resolved[name], args, rules, name,
                _flag_for(args.no_timestamp, "base"), no_timestamp)
                continue
            # MMMU Pro's formats ask the same questions in different shapes, so rows that share an id across two
            # formats are not one item read twice (PR #561 review round 2).
            # A side whose snapshot names no format could have read any of them, so it is not paired either
            # (PR #561 review round 3).
            # A share of a benchmark is a reading of the items it drew, so the two sides are paired only when they
            # read the same share of the same items: a subset against all of the benchmark, or against another
            # subset, is a changed condition and not the edit (issue #831).
            arm_sample = run_sample(read_from, task, no_timestamp)
            if not same_sample(base_cell.get("_sample"), arm_sample):
                row[task] = {"error": f"the base read {task} as {base_cell.get('_sample') or 'all of it'} and this "
                                      f"arm as {arm_sample or 'all of it'}, so the two did not read the same items "
                                      "(issue #831)"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                continue
            # A Harbor trial cut off at another time limit is another measurement, so the two sides are paired only
            # under the same limits: a difference the limits made is not the edit's (PR #913 review round 6).
            arm_timeouts = side_timeouts(read_from, task, no_timestamp)
            if not same_limits(task, base_cell.get("_timeouts"), arm_timeouts):
                row[task] = {"error": f"the base ran {task} under the time limits {base_cell.get('_timeouts')} and this "
                                      f"arm under {arm_timeouts}, so the two are not one measurement (issue #912)"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                continue
            arm_repeats = side_repeats(None, read_from, task, no_timestamp)
            if not same_repeats(base_cell.get("_repeats"), arm_repeats):
                row[task] = {"error": f"the base measured {task} with repeat count {base_cell.get('_repeats')} and this "
                                      f"arm with {arm_repeats}, so the two are not one measurement (issue #920)"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                continue
            arm_format = read_format(read_from, task, no_timestamp)
            if task == "mmmu_pro" and (arm_format is None or base_cell.get("_format") is None):
                row[task] = {"error": f"a side wrote no snapshot naming the {task} format it read (base "
                                      f"{base_cell.get('_format')!r}, this arm {arm_format!r}), so the two cannot be "
                                      "told to be the same questions"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                continue
            if arm_format != base_cell.get("_format"):
                row[task] = {"error": f"the base read {task} in the format {base_cell.get('_format')!r} and this arm "
                                      f"in {arm_format!r}, so their items are not the same questions"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                continue
            common = sorted(set(items) & set(base_items))
            if not common:
                # Two sides that share no item compared nothing: a row of zeros would read as "no change" to anything
                # that reads the delta or the decision alone (issue #848).
                row[task] = {"error": f"the base read {len(base_items)} items of {task} and this arm {len(items)}, "
                                      "and no item is in both, so there is no pair to compare (issue #848)"}
                _keep_unusable(row, task, unusable)
                _keep_pairing(row, task, pairing)
                # the step and trial readings stand on their own denominators, as on the other paths (round 1)
                _keep_step_pairs(row, task, resolved["base"], resolved[name], args, rules, name,
                                 _flag_for(args.no_timestamp, "base"), no_timestamp)
                continue
            diffs = [float(items[k]) - float(base_items[k]) for k in common]
            # One pair, or pairs that all differ by the same value, read no interval, as the capability comparison
            # reads them (issues #730 and #848).
            degenerate = degenerate_pairs(diffs)
            ci = None if degenerate else bootstrap_ci(diffs, args.bootstrap_seed,
                                                      args.n_resamples or rules["n_resamples"])
            cell_names = [str(doc_id) for doc_id in common]
            row[task] = {
                "n": len(common),
                "base_acc": sum(base_items[k] for k in common) / max(len(common), 1),
                "arm_acc": sum(items[k] for k in common) / max(len(common), 1),
                "delta_pp": 100.0 * sum(diffs) / max(len(common), 1),
                "method": rules["benchmark_deltas"],
                "seed": args.bootstrap_seed,
                "n_resamples": args.n_resamples or rules["n_resamples"],
                "ci_95_pp": [round(ci[0] * 100, 4), round(ci[1] * 100, 4)] if ci else None,
                **({"ci_read_as": degenerate} if degenerate else {}),
                # The name the pairing was read on, as the harness puts it on an item, and the level the pair is
                # read at: a benchmark scored a subproblem at a time pairs on the step, not on the problem
                # (issue #68, PR #80 review round 5; issues #92, #90 and #91).
                "paired_by": HARNESS_ITEM_KEY.get(task, "doc_id"),
                "paired_level": PAIR_LEVEL.get(task, "item"),
            }
            # The exact test reads discordant pairs, so it applies only where the path produced one 0/1 answer per
            # item. A task an agent benchmark read trial by trial carries the share of the trials each side could
            # read, and that share can happen to be 0 or 1 by agreement among its trials without being one answer
            # (issue #91, issue #12). Applicability is decided by the path, not by what the two arms showed.
            if task not in AGENT_BENCHMARKS and not (isinstance(arm_repeats, int) and arm_repeats > 1):
                b = sum(1 for k in common if base_items[k] and not items[k])
                c = sum(1 for k in common if not base_items[k] and items[k])
                p = _mcnemar_exact(b, c)
                # The exact p answers "is there a difference"; the bootstrap CI on the same paired
                # items says how big it could be (issue #12). Both are printed, not one in place of
                # the other.
                row[task].update({"base_right_arm_wrong": b, "base_wrong_arm_right": c,
                                  "mcnemar_exact_p": p, "decidable_at_p05": p < 0.05})
            elif task in AGENT_BENCHMARKS:
                row[task]["exact_test"] = ("not applicable; the path read this item trial by trial, so the paired "
                                           "value is the share of the trials each side could read, not a single "
                                           "0/1 answer")
            else:
                row[task]["repeats"] = arm_repeats
                row[task]["exact_test"] = (
                    f"not applicable; the path measured each item across {arm_repeats} repeats, so the paired "
                    "value is the accuracy fraction across repeats, not a single 0/1 answer (issue #920)"
                )
            _keep_step_pairs(row, task, resolved["base"], resolved[name], args, rules, name,
                _flag_for(args.no_timestamp, "base"), no_timestamp)
            _keep_unusable(row, task, unusable)
            _keep_pairing(row, task, pairing)
            # The items this arm answered are the sample the noise record has to match, and the arm's own
            # directory is where its run record lives (issue #68, PR #80 review round 5).
            row[task]["_names"] = cell_names
            row["_dir"] = str(read_from)
        rows.append(row)

    # Multiple comparisons (issue #12, docs/evaluation.md A-5): this run makes one test per
    # (arm, task) pair, so the decision threshold is 0.05 / m. Reporting the uncorrected p
    # alone makes a borderline result look decided when it is not.
    n_tests = sum(1 for r in rows[1:] for task in tasks if "mcnemar_exact_p" in r[task])
    threshold = bonferroni_threshold(n_tests)
    for r in rows[1:]:
        for task in tasks:
            cell = r[task]
            if "mcnemar_exact_p" not in cell and "exact_test" not in cell:
                continue
            # The noise side is measured per task, so a delta is called a difference only when it clears the
            # corrected p and the difference the same harness produced on a null repeat (issue #68). The harness
            # that scored this task is a different measurement from the judging path, so the record is read as this
            # run's noise only when it names the same task set and budget (issue #68, PR #80 review round 2). The
            # current arm's own budget is the one the record is checked against, not the last arm the loop read
            # (issue #68, PR #80 review round 3), and the arm's own record names its seed and its budget, so the
            # decision reads the sample the current arm answered, not the last one the loop saw (issue #68, PR #80
            # review rounds 4 and 5; issue #91).
            # MMMU Pro's format is named for its own task, so a repeat read in another format is not this
            # comparison's noise (PR #561 review round 6).
            arm_dir = r.get("_dir")
            arm_flag = _flag_for(args.no_timestamp, r["arm"])
            fmt = (read_format(Path(arm_dir), task, arm_flag)
                   if arm_dir is not None else None)
            conditions = run_conditions(args, r["generation_budget"], tasks, arm_dir=arm_dir, no_timestamp=arm_flag)
            # The dataset parameters are named for this task, as the repeat names them on its row (issue #578).
            if conditions.get("dataset_params") is not None:
                conditions["dataset_params"] = {task: conditions["dataset_params"].get(task)}
            noise = null_repeat_record(getattr(args, "noise_record", None), task,
                                       dict(conditions, names=cell.get("_names"),
                                            **({"dataset_format": fmt} if fmt else {})))
            cell["noise_repeat"] = noise
            if "mcnemar_exact_p" in cell and cell.get("ci_read_as"):
                # Pairs that all differ by one value read no interval, and the capability comparison decides nothing
                # on them, so neither does this one: the p is kept as read, and the record says why nothing was
                # decided (issue #981).
                cell["bonferroni_threshold"] = threshold
                cell["decidable_after_correction"] = None
                cell["decidable_at_p05"] = None  # the uncorrected reading is not a decision either (review round 1)
                decision = difference_decision(cell["delta_pp"], None, noise)
                cell["difference_after_correction"] = decision["difference"]
                cell["noise_floor_pp"] = decision["noise_floor_pp"]
                cell["floor_decided_by"] = (f"not decided: {cell['ci_read_as']}, and the capability comparison "
                                            "decides nothing on such pairs, so the exact p is not read as a "
                                            "decision either (issue #981)")
            elif "mcnemar_exact_p" in cell:
                cell["bonferroni_threshold"] = threshold
                cell["decidable_after_correction"] = cell["mcnemar_exact_p"] < threshold
                decision = difference_decision(cell["delta_pp"], cell["decidable_after_correction"], noise)
                cell["difference_after_correction"] = decision["difference"]
                cell["noise_floor_pp"] = decision["noise_floor_pp"]
                cell["floor_decided_by"] = decision["reason"]
            else:
                # A task the path read trial by trial has no discordant pairs, so the p side of the decision is not
                # established here. The interval and the difference the repeat measured are still what the record
                # prints, and the record says which of the two decided (issue #91, issue #12).
                cell["decidable_after_correction"] = None
                cell["noise_floor_pp"] = noise.get("noise_floor_pp")
                cell["floor_decided_by"] = ("the exact test does not apply to a task the path read trial by trial, "
                                            "so the record names the interval and the floor the repeat measured, "
                                            "not a p")

    # Strip the per-item maps and the item names only after every decision has read them.
    for r in rows:
        for task in tasks:
            cell = r.get(task)
            if isinstance(cell, dict):
                cell.pop("_items", None)
                cell.pop("_format", None)
                cell.pop("_sample", None)
                cell.pop("_timeouts", None)
                cell.pop("_repeats", None)
                cell.pop("_names", None)
        r.pop("_dir", None)
        r.pop("_names", None)

    # The base row is first so the arms can be read in the order they were measured.
    rows = [r for r in rows if r["arm"] == "base"] + [r for r in rows if r["arm"] != "base"]
    for r in rows:
        print(json.dumps(r, ensure_ascii=False), flush=True)

    out = Path(args.out or f"reports/paired-arms-{base_dir.parent.name.split('-')[-1]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    budgets = {r.get("generation_budget") for r in rows if r.get("generation_budget")}
    payload = {"tasks": tasks, "rule": RULE,
               "n_tests": n_tests, "bonferroni_threshold": threshold,
               "generation_budget": (sorted(budgets)[0] if len(budgets) == 1 else sorted(budgets)) if budgets else None,
               "rows": rows}
    if len(budgets) > 1:
        payload["warning"] = ("the arms were generated under different budgets, so the deltas in "
                              "this table are not one measurement (issue #8)")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
