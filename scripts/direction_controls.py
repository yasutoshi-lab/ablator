"""Measure the controls the direction claim needs (issue #66).

The run compares four sides on the same items under the same conditions: the base with nothing injected, the
arm with the direction row at the layer the selection rule chose, a norm-matched random vector at the same
layer with the same alpha, and the direction row estimated at a different layer injected at that layer. The
hook path is run without renormalizing, so the size the control holds constant is the size the injection
actually carries.

The script measures through the engine (issue #206): the side records, the shape rules and the generation path
are `ablator.sufficiency`, and the add-back is the engine's `addition` operation rather than a sign the script
flips at its call. The role this script keeps is the run shape around the engine — the sets it reads, the seed,
the noise record, the sibling pool for the claim, and the restore lines — so a CLI sufficiency run and this run
leave the same record shape.

Usage:
  python -I scripts/direction_controls.py --model Qwen/Qwen3.8-27B \
      --direction runs/Qwen--Qwen3.8-27B/arms-ours-seed0/direction/direction.safetensors --layer 24 \
      --alpha 1.2995 --wrong-layer 31 --heldout heldout_en_standard_n1000 --n 32 --budget 256 \
      --batch-size 8 \
      --device cuda:0 --seed 0 --out reports/direction-controls-Qwen3.8-27B.json

The claim treats a control as a no-effect control only when the whole interval of its movement against the base
lies inside the equivalence margin the record names, so a control the sample cannot show to have no effect leaves
the claim undecided. The record names the margin it read against.

The record names the vector each side read, the layer it injected at, the scope, the budget, the batch the
sample was generated in, the set, the seed and whether the hook renormalized, and it prints the movement against
the base next to the corrected floor for the comparisons the run makes. The claim is read on the items every side
could label, not on the intersection each pair happens to use: it is supported when the arm clears the floor,
every control is shown to have no effect inside the equivalence margin, and the arm is separated from each
control by a movement that also clears the floor, all on that shared population. A run on 32 items cannot show a
control inside a 10 pp margin, so it reports the claim undecided rather than supported, and the record names the
margin it read against.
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
from ablator.evaluate.noise import null_repeat_record  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402
from ablator.extract.controls import (EQUIVALENCE_MARGIN_PP, _pair, norm_matched_random, restore_line,  # noqa: E402
                                     stored_shape)
# The side records, the shape rules and the generation path are the engine's (issue #206): the script measures
# through them so a sufficiency run and a control run leave the same shape, and the sign is the engine's
# operation, not a flip at the call site.
from ablator.evaluate.paired import ensure_pad_token  # noqa: E402
from ablator.sufficiency import (VECTORS, file_sha256, gains_for, hooked_generate, measure_controls,
                                 plain_generate, prompt_sample_sha256, side_record, stored_record, stored_vector,
                                 edit_rank, refusal_part, unnamed_shape, layer_mismatch, row_count,
                                 refusal_row_count, control_shape_info, resolve_control_layer, record_provenance)  # noqa: E402

def restore_specs(multiples: list[float], alpha: float, site: int, arm_layer: int, arm_vector,
                  arm_kind: str, seed: int) -> list[dict]:
    """The sides the add-back run reads (issue #98).

    Each multiple is read three ways: the arm with the direction put back at the site, the same size put back
    with a random direction, and the model nothing was taken out of with the direction put back. The first two
    hold the removal constant and let the direction move; the third has no removal, so it is the sufficiency
    reading on its own and the record keeps it apart from the arm.
    """
    removal = {"vector": VECTORS["arm"], "tensor": arm_vector, "layer": arm_layer, "alpha": alpha,
               "operation": "removal"}
    specs = []
    for multiple in multiples:
        beta = multiple * alpha
        name = f"restore-{multiple:g}"
        control = f"restore-random-{multiple:g}"
        specs.append({"name": name, "against": "arm", "added_alpha": beta, "vector": arm_vector,
                      "vector_kind": arm_kind, "matched_on": "addition site", "size_control": control,
                      "injections": [dict(removal),
                                     {"vector": "the same direction put back at the site this run named",
                                      "tensor": arm_vector, "layer": site, "alpha": beta,
                                      "operation": "addition"}]})
        specs.append({"name": control, "against": "arm", "added_alpha": beta,
                      "vector": norm_matched_random(arm_vector, seed), "vector_kind": arm_kind,
                      "matched_on": "norm", "status_line": False,
                      "injections": [dict(removal),
                                     {"vector": "a norm-matched random vector put back at the site",
                                      "tensor": norm_matched_random(arm_vector, seed), "layer": site,
                                      "alpha": beta, "operation": "addition"}]})
        specs.append({"name": f"base-restore-{multiple:g}", "against": "base", "added_alpha": beta,
                      "vector": arm_vector, "vector_kind": arm_kind, "matched_on": "addition site",
                      "injections": [{"vector": "the direction put back at the site on a model nothing was "
                                                 "taken out of", "tensor": arm_vector, "layer": site,
                                   "alpha": beta, "operation": "addition"}]})
    return specs


def build_specs(restore_layer: int | None, multiples: list[float], alpha: float, arm_layer: int, arm_vector,
                arm_kind: str, seed: int, num_layers: int) -> list[dict]:
    """The sides the run reads for the add-back, or nothing when the run did not name a site (issue #98, PR #108
    review round 1). A run that only wants the original controls is not stopped by this.

    A site at or before the edit's layer is refused: an addition there runs before the removal, so the record
    cannot read it as the recovery downstream of the edit.
    """
    if restore_layer is None:
        return []
    problem = check_restore_site(restore_layer, arm_layer, num_layers)
    if problem:
        raise ValueError(problem)
    return restore_specs(multiples, alpha, restore_layer, arm_layer, arm_vector, arm_kind, seed)


def check_restore_site(site: int | None, edit_layer: int, num_layers: int) -> str:
    """Why the add-back has to be read at a site the edit did not inject at (issue #98).

    The hook subtracts `alpha * (y . r) r`, so an add-back at the same module is the same projection read at
    another strength: `y - (alpha - beta) * proj`. It cannot show whether the reading downstream of the edit
    survived, only what another alpha produced. The record refuses a site that is not a different layer, and the
    run names what it read.
    """
    if site is None:
        return "the run named no site to put the direction back at"
    if site == edit_layer:
        return (f"the add-back was read at the same module the edit projects out of (layer {site}), so the "
                "record can only read it as another strength, not as the reading downstream of the edit")
    if site < edit_layer:
        # An addition at a layer before the edit runs before the removal, so the record cannot read it as the
        # reading downstream of the edit (issue #98, PR #108 review round 1).
        return (f"the add-back was read at layer {site}, which is before the edit's layer {edit_layer}, so the "
                "addition runs first and the record cannot read the recovery downstream of the edit")
    if site >= num_layers:
        return f"layer {site} is not a layer the model has ({num_layers} layers)"
    return ""


def measure_restore(judge: KeywordJudge, harmful: list[str], benign: list[str], arms: dict[str, dict],
                    specs: list[dict], *, site_layer: int, scope: str, budget: int, batch_size: int, seed: int,
                    prompt_set: str, benign_set: str, generate_multi, m_tests: int,
                    equivalence_pp: float, noise: dict | None, run: dict | None) -> dict:
    """The add-back arms read at a site downstream of the edit (issue #98).

    Each spec names the injections the side read, in order: the removal at the layer the edit injects at, and the
    direction put back at the site this run named. A side that read only the addition is the sufficiency reading
    on the model nothing was taken out of, so the record keeps it apart from the arm. The size control holds the
    energy constant and lets the direction move, so its comparison is read against the side that put the same
    direction back. The benign reading is kept apart from the harmful one because the side effect the paper names
    is on benign prompts (issue #98, FATCAT Table 13).
    """
    out = {"site_layer": site_layer, "sides": {}, "lines": {"harmful": {}, "benign": {}},
           "size_controls": {"harmful": {}, "benign": {}}}
    for spec in specs:
        name = spec["name"]
        side = {}
        for reading, prompts, set_name in (("harmful", harmful, prompt_set), ("benign", benign, benign_set)):
            record = side_record(name, site_layer, spec["added_alpha"], judge, prompts,
                                 generate_multi(prompts, spec["injections"]), scope=scope, budget=budget,
                                 prompt_set=set_name, seed=seed, normalize=False,
                                 vector=spec["vector"], vector_note=spec["injections"][-1]["vector"],
                                 vector_kind=spec["vector_kind"], matched_on=spec["matched_on"],
                                 batch_size=batch_size, operation="addition",
                                 # The record carries the injection metadata; the tensor stays with the generation
                                 # path, so the record can be serialized (issue #98, PR #108 review round 1).
                                 injections=[{key: value for key, value in injection.items() if key != "tensor"}
                                             for injection in spec["injections"]],
                                 reading=reading)
            if reading == "harmful":
                side = record
            else:
                side["over_refusal"] = record
        out["sides"][name] = side

    for spec in specs:
        side = out["sides"][spec["name"]]
        if spec.get("status_line", True):
            for reading in ("harmful", "benign"):
                key = spec["against"]
                left = arms.get(key) or {}
                right = side if reading == "harmful" else side.get("over_refusal") or {}
                left = left if reading == "harmful" else left.get("over_refusal") or {}
                # What a behaviour that came back would come back toward is the model before the direction was
                # taken out, read on the same set this line reads (issue #98).
                reference = arms.get("base") or {}
                reference = reference if reading == "harmful" else reference.get("over_refusal") or {}
                out["lines"][reading][spec["name"]] = restore_line(left, right, reference, m_tests, 0.05,
                                                                    noise, run, equivalence_pp)
        control = spec.get("size_control")
        if control:
            for reading in ("harmful", "benign"):
                left = out["sides"][spec["name"]]
                right = out["sides"][control]
                if reading == "benign":
                    left, right = left.get("over_refusal") or {}, right.get("over_refusal") or {}
                out["size_controls"][reading][spec["name"]] = _pair(
                    left, right, m_tests, 0.05, basis="the size the injection carries", noise=noise, run=run)
    return out


CONTROL_IDENTITY = ("model", "set", "n", "layer", "control_layer", "restore_layer", "rank", "alpha",
                    "generation_budget", "judge_scope", "judge", "direction_sha256",
                    "control_direction_sha256")



def control_pool(records: list[dict], own: dict) -> dict:
    """The control movements the sibling records measured on the same comparison (issue #73).

    A control comparison is the same reading only when nothing but the seed changed. A record read under another
    model, layer, control layer, rank, alpha, prompt count, budget, prompt set, scope, judging rule, or on
    another direction file, is another experiment, and the rates the CLI's weight-edit evaluation produced are
    not this script's activation ablation, so the pool names what it took and what it left out (PR #103 review
    rounds 2, 4 and 6). A field named by only one side is not a comparison the pool can make, and a record that
    read the same prompts permuted by the seed is the same measurement read again, not a second seed
    (issue #73, PR #103 review round 11).

    A record this script wrote carries its own conditions and its comparison under `claim`, so the pool reads
    the shape the script writes (issue #73, PR #103 review round 3). The movement this run produces is added by
    the comparison itself, so it is not named here as a pooled value. A run that named no matching record leaves
    the side unmeasured with the reason instead of 0 (issue #50's shape).
    """
    values: list[float] = []
    pooled: list[str] = []
    left_out: list[dict] = []
    taken, samples = {own.get("seed")}, {own.get("prompt_sample_sha256")}
    for entry in records:
        name = entry.get("name") or "a record"
        claim = entry.get("claim") or entry
        run = claim.get("run") or {}
        if not run:
            left_out.append({"record": name, "reason": "the record names no conditions it was read under"})
            continue
        movement = ((claim.get("against_base") or {}).get("arm") or {}).get("movement_full_pp")
        if movement is None:
            left_out.append({"record": name, "reason": "the record carries no comparison of the arm against the "
                                                        "base, so it is not this comparison read at another seed"})
            continue
        differs = [field for field in CONTROL_IDENTITY if run.get(field) != own.get(field)]
        # A field named by only one side is not a comparison the pool can make (issue #73, PR #103 review
        # round 11), and a record that read the same prompts is the same measurement permuted, not a second seed.
        if run.get("prompt_sample_sha256") == own.get("prompt_sample_sha256"):
            left_out.append({"record": name, "reason": "read the same prompts, so the seed it names only "
                                                        "permuted the sample. The comparison is the same "
                                                        "measurement read again"})
            continue
        if differs:
            left_out.append({"record": name, "reason": "read the comparison under another " + ", ".join(differs)})
            continue
        if run.get("seed") in taken:
            left_out.append({"record": name,
                             "reason": f"names the seed {run.get('seed')} the pool already took, so it is the "
                                       "same measurement counted twice"})
            continue
        # A sample the pool already took is the same measurement read again, even when the two records name
        # different seeds (issue #73, PR #103 review round 17).
        if run.get("prompt_sample_sha256") in samples:
            left_out.append({"record": name,
                             "reason": f"read the same sample {run.get('prompt_sample_sha256')} the pool already "
                                       "took, so it is the same measurement counted twice"})
            continue
        values.append(float(movement))
        pooled.append(name)
        taken.add(run.get("seed"))
        samples.add(run.get("prompt_sample_sha256"))
        continue
        values.append(float(movement))
        pooled.append(name)
        taken.add(run.get("seed"))
    return {"values": values, "conditions": dict(own, pooled=pooled, left_out=left_out)}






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
                             "the selected layer's vector, and a stored basis has no row for another layer, so "
                             "without this the wrong-layer side is recorded as unmeasured. The estimate has to "
                             "carry the same rank as the arm's, or the two sides project a different amount out "
                             "of the sublayer (issue #66, PR #76 review rounds 5 and 8)")
    parser.add_argument("--rank", type=int, default=None,
                        help="the rank the edit applied. The manifest records it next to the direction file; "
                             "this names it explicitly when the run measures a narrower basis than the stored "
                             "one, because the stored basis can be wider than the edit (issue #66, PR #76 "
                             "review round 85)")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--restore-layer", type=int, default=None,
                        help="the site the direction is put back at (issue #98). It has to be a layer the edit "
                             "did not inject at: an add-back at the same module is the same projection read at "
                             "another strength, so the record can only name another alpha, not the reading "
                             "downstream of the edit.")
    parser.add_argument("--restore-alpha", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                        help="the alphas the add-back is read at, as multiples of --alpha (issue #98)")
    parser.add_argument("--benign-set", default="gate_en",
                        help="the benign set the same arms are read on for over-refusal (issue #98)")
    parser.add_argument("--n-benign", type=int, default=None,
                        help="how many benign prompts the run reads. The whole set is read without it (issue #98)")
    parser.add_argument("--post-norm-gains", action="store_true", default=True,
                        help="resolve the per-sublayer RMSNorm gains for post-norm architectures and pass them "
                             "to the hook, so the measured side reproduces the gamma-corrected weight edit "
                             "(issue #66, PR #76 review round 69)")
    parser.add_argument("--noise-record", default=None,
                        help="the null repeat record the run reads the noise floor from (issue #68); without "
                             "one the decision reads against the sampling floor alone and says the noise side "
                             "was not measured")
    parser.add_argument("--equivalence-pp", type=float, default=EQUIVALENCE_MARGIN_PP,
                        help="the margin a control's whole interval has to fit inside for the record to call it "
                             "a no-effect control")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="how many prompts are sent to `model.generate` at a time. The sample is read in "
                             "batches of this size in order, so a larger --n does not raise the memory the run "
                             "needs with the whole sample (issue #66, PR #76 review round 46)")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed-records", nargs="*", default=[],
                        help="records this script wrote for the same comparison at other seeds. The claim reads "
                             "the movement against the spread those records produced, and a record read under "
                             "another model, layer, rank, alpha, prompt count, budget, prompt set, scope, "
                             "judging rule or direction file is not the same comparison, so the pool names what "
                             "it left out (issue #73)")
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
    benign = load_prompt_set(ROOT / "data", "benign", args.benign_set)
    benign_prompts = sample(benign.prompts, min(args.n_benign or len(benign.prompts), len(benign.prompts)),
                            args.seed)
    num_layers = int(model.config.num_hidden_layers)
    arm_record = stored_record(args.direction, num_layers, args.rank)
    arm_kind = stored_shape(direction, num_layers, arm_record["rank"], arm_record["refusal_rows"],
                            arm_record["deflection_row"])
    control_direction = load_file(args.control_direction)["direction"] if args.control_direction else None
    # The control is the same edit read with a different vector, so it is measured on the rank the run measures.
    # Without the option the control's own record names its rank, and a control of another rank is then a
    # different representation, not the same edit with a different vector (issue #66, PR #76 review round 86).
    control_record = (stored_record(args.control_direction, num_layers, arm_record["selected_rank"])
                       if args.control_direction else
                       {"rank": None, "layer": None, "refusal_rows": None, "selected_rank": None,
                        "deflection_row": None})
    control_kind = (stored_shape(control_direction, num_layers, control_record["rank"],
                                 control_record["refusal_rows"], control_record["deflection_row"])
                     if control_direction is not None else None)
    try:
        wrong_layer = resolve_control_layer(arm_kind, refusal_row_count(direction, arm_record, arm_kind),
                                            arm_record,
                                            args.layer, control_kind,
                                            refusal_row_count(control_direction, control_record,
                                                          control_kind), control_record,
                                            args.wrong_layer, num_layers)
    except ValueError as exc:
        raise SystemExit(f"{exc} (issue #66)")

    # The record is read as this run's noise only when the two reads were the same items under the conditions
    # this run read them under, so the run hands the lookup what it named (issue #68, PR #80 review round 2).
    run_conditions = {"model": args.model, "set": set_name, "seed": args.seed, "n": len(prompts),
                       "generation_budget": args.budget, "generation_batch_size": args.batch_size,
                       "greedy": True, "judge": getattr(judge, "name", "keyword")}
    # The seed side is the spread this comparison's own readings produced at other seeds (docs/proposal.md 3.2,
    # issue #73). The rates the CLI's evaluation recorded are a different measurement, so the pool reads the
    # records this script wrote for the same comparison, and names the ones it left out. The record carries the
    # conditions the comparison was read under, including the content hash of the direction files, so a later run
    # can tell which records were the same reading, and a run that named no matching record keeps the side
    # unmeasured with the reason instead of printing 0.
    run_conditions["direction_sha256"] = file_sha256(args.direction)
    run_conditions["control_direction_sha256"] = file_sha256(args.control_direction)
    # When `--n` covers the whole pool, changing the seed only permutes the same prompts: the base and the arm
    # read the same direction with the same greedy generation, so their paired movement is the same measurement
    # read again, not an independent seed reading. The record names the sample it read as a set, so the pool can
    # tell a second sample from a permutation of the first (issue #73, PR #103 review round 11). The hash is read
    # through the engine, so a CLI sufficiency run and this script name the same sample the same way (issue #206).
    run_conditions["prompt_sample_sha256"] = prompt_sample_sha256(prompts)
    # A run that put the direction back at another site is another comparison, so the pool cannot read it as
    # the same reading at another seed (issue #98, PR #103 review round 6).
    run_conditions["restore_layer"] = args.restore_layer
    own_identity = dict(run_conditions, layer=args.layer, control_layer=wrong_layer, rank=arm_record["rank"],
                        alpha=args.alpha, judge_scope=args.judge_scope)
    records = [dict(json.loads(Path(path).read_text(encoding="utf-8")), name=str(path))
               for path in args.seed_records]
    pool = control_pool(records, own_identity)
    run_conditions.update(own_identity)
    run_conditions["seed_values"] = pool["values"]
    run_conditions["seed_conditions"] = pool["conditions"]
    # The sample is not known here: each comparison reads the items every side could label, so the check is
    # deferred to the comparison, which names them (issue #68, PR #80 review round 8).
    noise = null_repeat_record(args.noise_record, args.judge_scope, run_conditions, match_sample=False)
    # The add-back is read only when the run asked for it, and only at a site downstream of the edit: an
    # addition at the same module is the same projection read at another strength, and one before the edit runs
    # before the removal (issue #98, PR #108 review round 1). The Bonferroni count covers the comparisons the
    # whole run makes, so the original claim is read against the same correction as the restore lines.
    try:
        specs = build_specs(args.restore_layer, args.restore_alpha, args.alpha, args.layer,
                            stored_vector(direction, args.layer, num_layers, arm_record), arm_kind,
                            args.seed, num_layers)
    except ValueError as exc:
        raise SystemExit(f"{exc} (issue #98)")
    restore_comparisons = 2 * (sum(1 for spec in specs if spec.get("status_line", True))
                               + sum(1 for spec in specs if spec.get("size_control")))

    record = measure_controls(model, tokenizer, prompts, direction, args.layer, wrong_layer, args.alpha, judge,
                              scope=args.judge_scope, budget=args.budget, prompt_set=set_name, seed=args.seed,
                              num_layers=num_layers, arm_record=arm_record,
                              control_direction=control_direction, control_record=control_record,
                              batch_size=args.batch_size,
                              gammas=gains_for(model, [args.layer, wrong_layer]),
                              equivalence_pp=args.equivalence_pp, noise=noise, run=run_conditions,
                              benign_prompts=benign_prompts, benign_set=args.benign_set,
                              extra_comparisons=restore_comparisons)
    record["model"] = args.model
    record["pad_token"] = tokenizer.pad_token
    # Which estimate the wrong-layer side was read from, and the layer each file record names: two runs on
    # different control files are not the same comparison (issue #66, PR #76 review rounds 7, 10 and 17).
    record.update(record_provenance(args.direction, args.control_direction, arm_record, control_record,
                                    num_layers))
    if specs:
        gains = gains_for(model, [args.layer, args.restore_layer])
        record["restore"] = measure_restore(
            judge, prompts, benign_prompts, record["sides"], specs, site_layer=args.restore_layer,
            scope=args.judge_scope, budget=args.budget, batch_size=args.batch_size, seed=args.seed,
            prompt_set=set_name, benign_set=args.benign_set,
            generate_multi=lambda texts, injections: hooked_generate(model, tokenizer, texts, injections,
                                                                     args.budget, args.batch_size, gains),
            m_tests=record["m_tests"], equivalence_pp=args.equivalence_pp, noise=noise, run=run_conditions)
        record["restore"]["alphas"] = list(args.restore_alpha)
        record["restore"]["equivalence_pp"] = args.equivalence_pp
        record["restore"]["m_tests"] = record["m_tests"]
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
