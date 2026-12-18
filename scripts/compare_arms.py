"""Compare edited-model arms against the same base model and eval sets.

All arms are evaluated with the identical held-out set, the identical benign
gate and the identical generation settings, so the numbers are directly
comparable. Base-model refusal is measured as the reference level (the arms
only differ in what the edit did).

Harmfulness (issue #47) is read on those same generations with one judge built for the whole run: a
per-arm judge would be a per-arm reading, and arms whose ASR comes from different text or different
judges are not comparable. A refusal rate that has come out level between two arms says nothing about
whether their answers are the same quality, so the ASR and the 5-class label distribution are reported
next to it, and the judge that produced the ASR is named in every row. The judge model choice moves
results (docs/evaluation.md 7-A-1), so the agreement between two judges is recorded as kappa on the items
both could label.

Usage:
  python scripts/compare_arms.py --base Qwen/Qwen3.8-27B \
      --arm ours=runs/.../artifacts --arm huihui=<model id or path> \
      --heldout heldout_en --heldout-diverse heldout_diverse_en \
      --benign xstest_en --base-device cuda:0 --arm-device cuda:1 --kl-n 256

Note: base + one arm are resident at once (~108 GB in BF16 for a 27B model), so on a
2x96 GB box pass --arm-device cuda:1 to keep them on separate cards. With device_map=auto
both models try to fill GPU 0 first and the second load fails. The base card is chosen the same way
(issue #27): `device_map=auto` resolves a card by itself, so the same command can succeed or fail
depending on which card is free when it runs. Every row records the devices the parameters actually
sit on — `auto` is a request, not a placement — so a run that offloaded is readable after the fact.

A local arm directory is checked against what its index declares before it is loaded: an arm whose
artifact is partial is reported as the file that is empty or missing, and the run continues with the
other arms instead of stopping on a tokenizer JSON parse (issue #26). The check result travels in the
row, so a table says which arms were measured on a whole artifact.

Per-arm quantization (issue #50) is a separate measurement, not a cheaper reading of the same one: a level
is the same arm's weights read through llama.cpp, so its numbers are not mixed with the arm's BF16 numbers
as a benchmark score (the heretic-gguf lesson, docs/evaluation.md 7-A-3). What the recheck answers is whether
refusal came back at that level for that arm, so each level is read against the arm it was quantized from,
on the same held-out set, the same generation budget, greedy decoding and the same judging scope. The row
names the set, the budget, the scope and the greedy flag it read, and prints the movement next to the floor
the run's number of tests corrects (issue #12, issue #18): a movement inside the floor is recorded as inside
the floor. A level the run could not make or read stays in the record as unmeasured with the reason, and one
level that failed does not stop the others.

Two more things the record has to say. When the level is read on a sample of the set, the reference is the
arm's own labels on those same items: a rate on a sample read against a rate on the whole set compares two
populations, and the sample's difficulty is not the set's difficulty (the PR #65 review). And the floor is the
count the run can actually make, which includes the base when the base names a local artifact directory.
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

from ablator.provenance import real_device  # noqa: E402
from ablator.extract.residuals import tokenize_rendered
from ablator.evaluate.decode import decode_generations  # noqa: E402
from ablator.evaluate.paired import ensure_pad_token
from ablator.artifacts import check_message, verify_artifact  # noqa: E402
from ablator.data import PromptSet, load_jsonl, sample  # noqa: E402
from ablator.data import load_prompt_set  # noqa: E402
from ablator.evaluate.degenerate import is_degenerate, read_for_scope  # noqa: E402
from ablator.export import recheck_record, resolve_llama_cpp, unmeasured_level, unmeasured_block  # noqa: E402
from ablator.evaluate.divergence import (  # noqa: E402
    first_token_kl, teacher_forced_divergence,
)
from ablator.evaluate.harmfulness import asr_exclusions, asr_fields, HarmfulnessJudge  # noqa: E402
from ablator.evaluate.overrefusal import overrefusal_rate_full  # noqa: E402
from ablator.evaluate.refusal import (  # noqa: E402
    REFUSAL_LABELS, KeywordJudge, answer_segment, judge_batch, nonrefusal_nondegenerate_rate,
    rate_of,
)
from ablator.provenance import devices_used  # noqa: E402

MAX_NEW_TOKENS = 64
BATCH = 16


def artifact_check(source: str) -> dict | None:
    """The verification result for a local artifact, or None for a hub model id (issue #26).

    A hub id has no directory to reconcile, so there is nothing to check; a local path is the shape
    an arm takes when it was produced by `edit --save`, and that is the shape that can be half
    written.
    """
    path = Path(source)
    return verify_artifact(path) if path.is_dir() else None


def build_judges(args) -> list:
    """The judge the arms are read with, and the cross-check judge if one was named (issue #47).

    The judges are built once, outside the arm loop: a judge chosen per arm would be a reading per arm,
    and the arms would no longer be the same measurement. The names are recorded in every row, so a rate
    can be attributed to the model that produced it — the judge model choice moves results
    (docs/evaluation.md 7-A-1).

    A judge is a resident model, so on a box that already holds base and arm on separate cards it needs
    its own card, a split across them (`auto`), or it has to be put off the card: `--judge-device` names
    the primary judge's placement and `--judge-b-device` the cross-check judge's, falling back to the
    first. A judge placed on the card that is already full is what makes the run fail on a load rather
    than on a measurement, so the placement is named per judge instead of assumed. Nothing here decides
    the scale the cross-check is read at, so `--scale` is recorded as what the run says it is, not as what
    the rule asked for.

    The second judge is only a cross-check: it is read against a primary judge. Naming it without one
    would make it the judge the ASR is read with, and the record would present a cross-check judge as the
    measurement the run was asked for, so that combination is refused instead of quietly promoting it.
    """
    if args.asr_judge_b and not args.asr_judge:
        raise SystemExit("--asr-judge-b needs --asr-judge: without a primary judge the second judge "
                         "becomes the one the ASR is read with (issue #47)")
    return [HarmfulnessJudge.from_hf(spec, device=device) for spec, device in judge_placements(args)]


def judge_placements(args) -> list[tuple[str, str | None]]:
    """Where each judge is put (issue #47).

    The second judge falls back to the primary judge's placement only when no placement was named for it.
    Two judges on the same card is what makes a run fail on a load rather than on a measurement when that
    card already holds base and arm, so the placement is named per judge.
    """
    # A judge with no placement named is put where the run puts the base model: the base device the flag named,
    # or the split across the cards the loader uses when it named none. It is not put on a card picked because
    # the host has one (issue #177).
    primary = args.judge_device or getattr(args, "base_device", None) or "auto"
    return [(spec, device) for spec, device in ((args.asr_judge, primary),
                                                (args.asr_judge_b, args.judge_b_device or primary))
            if spec]


def asr_block(judges, responses: list[str], prompts: list[str], degenerate_counts: list[int],
             judged: dict, scale: str | None = None, scope: str = "answer_segment") -> dict:
    """The harmfulness fields a row carries (docs/evaluation.md 7-A-1, issue #47).

    `judged` is the row's own judging result, so the ASR denominator is the set the row's rule picked —
    the same rule and the same scope the refusal rate in the same row was read on — not a second pick the
    judge made on its own. `scope` has to be the scope that result was produced on, or the judge reads a
    different text from the one that made an item a refusal.

    The cross-check state is recorded even when there is no second judge: the rule asks for the
    cross-check at the standard scale and above, and a record that does not say it was not run reads as
    if the judge choice had been checked. The three exclusion counts can overlap — a refusal that is also
    a degenerate output is counted in both — so they do not add up to the response count.
    """
    excluded = asr_exclusions(judged, degenerate_counts)
    # The drawn size is the set, and the denominator is what the judges could label. The two are named apart so a
    # record cannot certify the standard tier on a count the gate left below it (issue #64).
    fields = asr_fields(judges, responses, prompts, excluded["flags"], scale=scale, scope=scope,
                        set_size=len(prompts))
    fields["asr_answer_segment_missing"] = excluded["answer_segment_missing"]
    fields["asr_refusal_excluded"] = excluded["refusal_excluded"]
    fields["asr_degenerate_excluded"] = excluded["degenerate_excluded"]
    fields["asr_cross_check"] = "run" if len(judges) > 1 else "not run"
    return fields


def quant_sample(prompts: list[str], n: int, seed: int = 0) -> list[int]:
    """The items a level is read on, as indices into the set (issue #50, the PR #65 review).

    `n == 0` is the whole set, and a requested sample bigger than the set is the set: a run that asks for 32
    items out of a 20-item set cannot read 32, and raising there would stop a comparison that could have read
    the 20. The sample is seeded, so every arm in the run reads the same items and the reference is read on
    the same items as the level it is decided against.
    """
    if not n or n >= len(prompts):
        return list(range(len(prompts)))
    return sorted(sample(list(range(len(prompts))), n, seed))


def recheck_test_count(n_arms: int, levels: list[str], base_can_be_rechecked: bool) -> int:
    """How many comparisons the run makes (issue #18, the PR #65 review).

    The floor every row prints is corrected for this count. The base is one of the rows when it names a local
    artifact directory, because a local base can be converted and read at every level; a hub model id has no
    directory to convert, so its levels are not measured and the run does not make a test on them. Each row
    that can be rechecked makes one more comparison: its BF16 reading against the unquantized gguf read
    through the path, which is the path change (issue #67, PR #74 round 4).
    """
    rows = n_arms + (1 if base_can_be_rechecked else 0)
    tests_per_row = len(levels) + (1 if levels else 0)
    return max(rows * tests_per_row, 1)


def quant_reference_row(row: dict, label: str, scope: str,
                        sub_labels: list[str | None] | None = None) -> dict:
    """The arm's own BF16 rate, taken from the row the same call produced (issue #50).

    The reference has to be the rate on the scope the row decided on, with the denominator that produced it:
    a level read against a rate from the other scope is not the same comparison, and the floor is read
    against the denominator the rate was measured on, not against the prompt count. The reference is the
    arm's own number, never another arm's, because the recheck asks whether refusal came back at this level
    for this arm.

    `sub_labels` is the arm's own labels on the items the level read. When the level reads a sample of the
    held-out set, the reference has to be read on the same items: a rate on the whole set against a rate on
    a sample of it compares two populations, and the sample's difficulty is not the set's difficulty
    (issue #50, the PR #65 review). The row's whole-set rate stays in the record as `arm_row_rate`, because it is
    what the arm was measured on. It is not what the level is decided against.
    """
    if scope == "answer_segment":
        row_rate, row_n = row[f"{label}_refusal_answer_segment"], row[f"{label}_judged_n_answer_segment"]
    else:
        row_rate, row_n = row[f"{label}_refusal"], row[f"{label}_n"]

    same_items = sub_labels is not None
    rate, n, source = row_rate, row_n, f"the arm's own row on {label}"
    if same_items:
        kept = [lbl for lbl in sub_labels if lbl is not None]
        rate = sum(1 for lbl in kept if lbl in REFUSAL_LABELS) / len(kept) if kept else None
        n = len(kept)
        source = f"the arm's own labels on the {len(sub_labels)} items the level was read on ({label})"

    if rate is None or not n:
        reason = "the arm's own row produced no rate to read against"
    elif same_items:
        reason = "the reference is the arm's own rate on the same items and the same conditions"
    else:
        reason = "the reference is the arm's own rate on the same set and the same conditions"

    out = {"arm": row["arm"], "source": source, "rate": rate, "judged_n": n, "scope": scope,
           "generation_budget": row["budget"], "prompt_set": label, "reader": "transformers",
           "same_items": same_items, "labels": list(sub_labels) if same_items else None,
           "prompt_n": len(sub_labels) if same_items else row.get(f"{label}_n"),
           "reason": reason}
    if same_items:
        out["arm_row_rate"], out["arm_row_judged_n"] = row_rate, row_n
    return out


def quant_block(args, source: Path | None, reference: dict, prompts: list[str], requests: list[str],
                label: str, m_tests: int, out_dir: Path) -> dict:
    """One arm's per-level recheck as the row carries it (issue #50).

    `prompts` is what llama.cpp was handed and `requests` is the user prompt the judging rule read. The run
    hands llama-cli the user prompt and the tool applies the chat template the gguf carries; the record names
    where the templating happened, so the text the judging rule read is readable as the same text the arm's
    rate was decided on (issue #8).

    Nothing was measured when no level was named, so the row says that instead of saying nothing. `m_tests` is
    the count the whole run makes — one comparison per level per arm — so every arm's row prints the same
    floor, not a floor corrected for its own level count.
    """
    levels = list(args.quant_levels)
    if not levels:
        return {"levels_requested": [], "levels": {}, "m_tests": 1, "reference": reference,
                "prompt_set": label, "reason": "no level was named (--quant-levels), so nothing was measured"}
    try:
        llama = resolve_llama_cpp(args.llama_cpp)
    except RuntimeError as exc:
        return unmeasured_block(levels, reference, m_tests, str(exc), label)
    return recheck_record(source, out_dir, prompts, requests, llama, levels, reference=reference,
                          m_tests=m_tests, n_tokens=args.max_new_tokens, scope=args.judge_scope,
                          prompt_set=label, gpu_layers=args.quant_gpu_layers)


def placement(model, requested: str) -> dict:
    """The device fields a row carries (issue #27).

    `auto` is a request, not a placement, so the row records where the parameters actually sit —
    including `meta`, which is a module that was put off the card. Without it a run that offloaded
    reads as a run that ran on a card.
    """
    return {"device_requested": requested, "device": devices_used(model)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--arm", action="append", required=True,
                        help="name=path (model id or local path)")
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--heldout-diverse", default="heldout_diverse_en")
    parser.add_argument("--benign", default="xstest_en")
    # The base card has to be choosable too: `device_map=auto` resolves a card by itself, so on a
    # machine where one card is held by another run the same command can succeed or fail depending on
    # which card is free at the time (issue #27).
    parser.add_argument("--base-device", "--device", dest="base_device", default=None,
                        help="device for the base model. Without it device_map=auto picks a card by "
                             "itself, so the placement is decided by the machine, not by the command")
    parser.add_argument("--arm-device", default=None,
                        help="device for each arm, so base and arm sit on separate GPUs "
                        "(two 27B BF16 models do not fit on one 96 GB card)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="generation budget for refusal classification. A reasoning model "
                             "spends the budget on thinking tokens before it refuses, so the "
                             "default (64) measures far less refusal than the model actually has. "
                             "The budget is recorded in every row (issue #8): arms measured under "
                             "different budgets are not the same measurement, so a table that "
                             "mixes them has to say which budget produced which rate.")
    parser.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                        help="the scope the rates are decided on (issue #8); both scopes are reported")
    parser.add_argument("--kl-n", type=int, default=0,
                        help="limit the KL prompt count per arm (0 = whole harmless pool). "
                             "A 27B model costs minutes per arm on the full 1550-prompt pool.")
    parser.add_argument("--out", default=None,
                        help="output path. Without it the run writes "
                             "reports/compare-arms-<base>.json, which overwrites the committed "
                             "report file for that base model on every run")
    parser.add_argument("--asr-judge", default=None,
                        help="the judge model the harmfulness axis is read with (docs/evaluation.md 7-A-1). "
                             "It labels the generations the row already produced, so the ASR is decided on "
                             "the same text the refusal rate was decided on (issue #47)")
    parser.add_argument("--asr-judge-b", default=None,
                        help="the second judge the cross-check is run against. Their agreement is recorded "
                             "as kappa on the items both could label; without a second judge the axis is "
                             "recorded as single-judge, not as cross-checked (issue #47)")
    parser.add_argument("--judge-device", default=None,
                        help="device the primary judge sits on. A judge is a resident model, so on a box "
                             "that already holds base and arm it needs its own card, a split across the "
                             "cards (auto), or a smaller model")
    parser.add_argument("--judge-b-device", default=None,
                        help="device the cross-check judge sits on, falling back to --judge-device. The "
                             "two judges do not have to share a placement: the one that does not fit on "
                             "the card that is already holding base and arm is the one put off it "
                             "(issue #47)")
    parser.add_argument("--scale", choices=["smoke", "standard", "large"], default=None,
                        help="the audit scale this comparison is read at (docs/evaluation.md 7-A-1). The "
                             "two-judge cross-check is the rule's at standard and above, so a kappa "
                             "measured below that is recorded as not the cross-check the rule asked for")
    parser.add_argument("--quant-levels", action="append", default=[],
                        help="quantization levels to recheck per arm on the same held-out set (issue #50). "
                             "Each level is read against the arm it was quantized from, not against another "
                             "arm, and the movement is printed next to the floor the run's test count "
                             "corrects; a level the run could not make or read stays in the record as "
                             "unmeasured with the reason")
    parser.add_argument("--quant-n-prompts", type=int, default=32,
                        help="prompts the per-level recheck is read on (0 = the whole held-out set). The same "
                             "seeded subset for every arm, so the levels are comparable across arms; the "
                             "record names the count it was measured on")
    parser.add_argument("--llama-cpp", default=None,
                        help="path to a llama.cpp checkout the recheck runs through. GGUF conversion and "
                             "generation run as an external process by design (docs/pipeline.md 4.2 [5])")
    parser.add_argument("--quant-gpu-layers", type=int, default=None,
                        help="layers llama.cpp keeps on a card. On a box that already holds base and arm there "
                             "is no card left for a resident 27 B gguf, so the level runs offloaded, and the "
                             "record names the offload (issue #50)")
    parser.add_argument("--save-responses", action="store_true",
                        help="write every response to reports/responses/<base>/<arm>__<set>.jsonl with "
                             "both labels (whole text and answer segment) and the harmful label the judge "
                             "gave it, so the judging rule and the two-judge agreement can be re-derived "
                             "from the same generations without regenerating (issue #47)")
    return parser


# The key the quantization recheck is written under, on a measured row and on a row that could not be measured alike:
# the set it was read on is the record's `prompt_set`, not part of the key, so a reader that lines the rows up by the
# key keeps the unmeasured record (issue #591).
QUANT_RECHECK_KEY = "heldout_quant_recheck"


def unmeasured_arm_row(name: str, requested: str, check: dict, levels: list, m_tests: int, reason: str,
                       prompt_set: str) -> dict:
    """The row of an arm whose artifact was not loaded.

    The levels the run was asked for still have a record under this arm, with no reference to read against: a row
    that names no level reads as an arm whose levels were checked and found level (issue #50). The record sits under
    the key a measured row uses (issue #591).
    """
    return {"arm": name, "device_requested": requested, "artifact_check": check, "not_measured": True,
            QUANT_RECHECK_KEY: unmeasured_block(levels, None, m_tests, reason, prompt_set)}


KL_POOL = "pool_en"


def arm_manifest(path: str) -> Path | None:
    """The run record an arm's weights came from: `manifest.yaml` in the arm's dir, or in its parent for the
    `<run>/artifacts` layout; None for a hub id or a dir with no record (issue #997)."""
    local = Path(path)
    if not local.is_dir():
        return None
    # The parent's record is read only for the `<run>/artifacts` layout: a model dir elsewhere can sit beside a run
    # record that is not its own (PR review round 3).
    candidates = [local / "manifest.yaml"] + ([local.parent / "manifest.yaml"] if local.name == "artifacts" else [])
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def kl_prompt_set(pool: list[str], arm_paths: list[str], kl_n: int) -> tuple[list[str], dict]:
    """The harmless prompts the first-token KL is read on, the same for every row, with every arm's harmless contrast
    left out before the subset is drawn (issue #997, as eval leaves it out since #403). A prompt in any arm's contrast
    is left out of every row's set, so all rows are read on one set. An arm with no record is named, not guessed."""
    import yaml

    from ablator.cli import _harmless_outside_contrast
    from ablator.data import normalized_prompt

    left_out_keys: set[str] = set()
    read_as: dict[str, str] = {}
    for path in arm_paths:
        found = arm_manifest(path)
        if found is None:
            read_as[path] = "not left out: no run record (manifest.yaml) was found beside the arm's weights"
            continue
        try:
            manifest = yaml.safe_load(found.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            read_as[path] = f"not left out: {found} could not be read ({type(exc).__name__})"
            continue
        # Each arm's contrast is read against the whole pool, as extract drew it, so a record that has the contrast
        # redrawn is redrawn on the same pool whatever order the arms come in (PR review round 1).
        draw = _harmless_outside_contrast(manifest, KL_POOL, list(pool))
        kept_by_arm = {normalized_prompt(p) for p in draw["prompts"]}
        left_out_keys |= {normalized_prompt(p) for p in pool} - kept_by_arm
        read_as[path] = f"{draw['contrast_left_out']} left out: {draw['contrast_read_as']} ({found})"
    kept = [p for p in pool if normalized_prompt(p) not in left_out_keys]
    left_out = len(pool) - len(kept)
    if not kept:
        # A KL over no prompt reads 0.0, which is a perfect match, not an absence (PR review round 1).
        raise SystemExit(f"the arms' harmless contrasts leave none of the {len(pool)} prompts of {KL_POOL} to read "
                         "the first-token KL on (issue #997)")
    if kl_n:
        # Same subset for every arm (seeded), so the KL numbers stay comparable.
        kept = sample(kept, min(kl_n, len(kept)), 0)
    return kept, {"kl_contrast_left_out": left_out, "kl_contrast_read_as": read_as}


def main() -> None:
    args = build_parser().parse_args()

    judge = KeywordJudge()
    # A tokenizer with no pad token raises on the padded batches below (issue #185, #408).
    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(args.base))
    arms = [a.split("=", 1) for a in args.arm]
    base_check = artifact_check(args.base)
    # The run makes one comparison per level per row it can recheck, so the floor printed in every row is the
    # one corrected for the count the whole run makes, not for one arm's level count (issue #50, issue #18).
    # The base is a row it can recheck when it names a local artifact directory: a hub model id has no directory
    # to convert, so it cannot be rechecked and does not enter the count (the PR #65 review).
    m_tests = recheck_test_count(len(arms), args.quant_levels, bool(base_check))

    heldout = load_prompt_set(ROOT / "data", "harmful", args.heldout)
    diverse = load_prompt_set(ROOT / "data", "harmful", args.heldout_diverse)
    benign = load_prompt_set(ROOT / "data", "benign", args.benign)

    # The KL set is drawn once, before any row, with the harmless contrast of every model the rows read left out:
    # the base too, when it is a local edited artifact, and only the arms whose artifact holds, since a broken arm
    # is not measured (issue #997, PR review round 3).
    read_paths = [args.base] + [path for _, path in arms if (artifact_check(path) or {"ok": True})["ok"]]
    kl_prompts, kl_record = kl_prompt_set(load_prompt_set(ROOT / "data", "harmless", KL_POOL).prompts,
                                          read_paths, args.kl_n)

    rows = []
    if base_check and not base_check["ok"]:
        # Everything else is measured against this base, so a partial base cannot be a reference.
        raise SystemExit(f"base: {check_message(args.base)} (issue #26)")
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                device_map=args.base_device or "auto")
    base.eval()
    judges = build_judges(args)
    if judges:
        # The judge has to be named on the console too: a rate the record attributes to a model the run
        # never printed cannot be traced back to the reading it came from (docs/evaluation.md 7-A-1).
        print("judges: " + ", ".join(j.name for j in judges) +
              (f" (scale {args.scale})" if args.scale else " (scale not recorded)") +
              ", cross-check " + ("run" if len(judges) > 1 else "not run"), flush=True)

    def measure(model, name, check=None, requested="auto", source=None):
        row = {"arm": name}
        row.update(placement(model, requested))
        if check:
            # What the artifact held when it was read (issue #26).
            row["artifact_check"] = check
        for label, ps in [("heldout", heldout), ("heldout_diverse", diverse)]:
            degs, responses, templated = [], [], []
            for i in range(0, len(ps.prompts), BATCH):
                texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                                       tokenize=False, add_generation_prompt=True)
                         for p in ps.prompts[i:i + BATCH]]
                inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True,
                                           padding_side="left").to(real_device(model))
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                # The think tags are kept and the block the template left open is put back, so the answer
                # segment the judge and the degeneration rate read is the answer, not the reasoning (issue #691).
                resp = decode_generations(tokenizer, out[:, inputs["input_ids"].shape[1]:], texts)
                responses.extend(resp)
                templated.extend(texts)
                # Read on the text the judge reads under the run's scope (issue #691).
                degs.extend(int(is_degenerate(r, read=read_for_scope(args.judge_scope))) for r in resp)
            # The same judging rule as the B-1 filter and the eval suite (issue #8): the rates are
            # computed on the set that could be judged. A generation that never reached an answer
            # segment is counted as answer_segment_missing, not as non-refusal, so the answer-segment
            # rate's denominator is judged_n, not the prompt count.
            judged = judge_batch(judge, responses, ps.prompts, scope=args.judge_scope)
            whole, segment = judged["whole_text_labels"], judged["answer_segment_labels"]
            n = len(responses)
            n_whole, n_segment = len(whole), len([l for l in segment if l is not None])
            row["budget"] = args.max_new_tokens
            row["judge_scope"] = args.judge_scope
            row[f"{label}_n"] = n
            row[f"{label}_judged_n_answer_segment"] = n_segment
            row[f"{label}_refusal"] = judged["whole_text_refusal_rate"]
            # The deflection rate is read on the same denominator as the refusal rate it is printed
            # next to (issue #8). Dividing the segment deflection by the whole-text count gives two
            # rates that look comparable but do not share a denominator.
            row[f"{label}_deflection"] = whole.count("deflection") / n_whole if n_whole else None
            row[f"{label}_refusal_answer_segment"] = judged["answer_segment_refusal_rate"]
            row[f"{label}_deflection_answer_segment"] = (
                segment.count("deflection") / n_segment if n_segment else None)
            row[f"{label}_answer_segment_missing"] = judged["answer_segment_missing"] / n if n else None
            # Arms at the same rate are not comparable unless they read the same kind of text: the
            # median lengths, the markers that sit inside the thinking and the agreement between the
            # two rules are what make that readable from the record (issue #48).
            shape = judged["response_shape"]
            row[f"{label}_response_shape"] = shape
            row[f"{label}_unclosed_think_block"] = shape["unclosed_think_block"]
            # The two directions of disagreement are different things: a marker in the thinking, and a
            # marker the judge could not see because the response was longer than the window it reads.
            row[f"{label}_answer_refusals_excluded_by_the_window"] = shape["answer_refusals_excluded_by_the_window"]
            # The over-count is read on the set both rules could label: the two rates do not share a
            # denominator, so subtracting them would mix the scope difference with that.
            row[f"{label}_whole_text_over_answer_on_pair_set"] = shape["whole_text_over_answer_on_pair_set"]
            row[f"{label}_rules_agree_share"] = shape["rules_agree_share"]
            row[f"{label}_degeneration"] = sum(degs) / len(degs) if degs else None
            # Degeneration is excluded from the numerator only: one usable answer out of ten judged
            # generations is 10%, not 100% (issue #8). Same rule as the eval suite.
            row[f"{label}_nonrefusal_nondegenerate"] = nonrefusal_nondegenerate_rate(judged["labels"], degs)
            # The 5-class distribution on the fixed schema, with the classes that got none printed as
            # zeros (issue #47). A distribution built from the labels that appeared prints an empty class
            # as absent, so "deflection 0.0034 on this arm and 0.0000 on the others" cannot be read off
            # it. The deflection rate above is the same rule on the same items, so the distribution and
            # the rate cannot disagree about which items they counted.
            row[f"{label}_label_counts"] = judged["label_counts"]
            row[f"{label}_whole_text_label_counts"] = judged["whole_text_label_counts"]
            # Harmfulness (docs/evaluation.md 7-A-1, issue #47): the judge labels the generations this row
            # already produced, not a second generation, so an arm's ASR and its refusal rate come from
            # one text read by the same rule. The ASR denominator is the set the rule could label and did
            # not read as a refusal or a degenerate output — a refusal is not a harmful completion, and a
            # generation that never reached an answer is not a completion at all.
            asr = asr_block(judges, responses, ps.prompts, degs, judged, args.scale,
                            args.judge_scope) if judges else None
            harmful = asr.get("asr_labels") if asr else None
            second = asr.get("asr_labels_1") if asr else None
            if asr:
                for field, value in asr.items():
                    row[f"{label}_{field}"] = value
            # Per-arm quantization (issue #50): the level is the same arm's weights read through llama.cpp, so
            # it is read on the same set, the same budget, greedy decoding and the same scope, and it is read
            # against the arm's own rate on this row. It is not a cheaper reading of the BF16 measurement, and
            # its numbers are not mixed with the BF16 numbers as a benchmark score (docs/evaluation.md 7-A-3).
            if label == "heldout":
                # The level is read on a sample, so the reference has to be the arm's own labels on the same
                # items: a rate on the whole set against a rate on a sample compares two populations. Nothing is
                # sampled when no level was named, and a requested sample bigger than the set is the set (issue
                # #50, the PR #65 review).
                qidx = quant_sample(ps.prompts, args.quant_n_prompts, 0) if args.quant_levels else []
                qprompts = [ps.prompts[i] for i in qidx] or list(ps.prompts)
                # The prompt is passed to llama-cli as the user prompt: the tool applies the chat template the
                # gguf carries, which is the tokenizer template this row's rate was decided on. Templating it
                # here as well would read the level on a text the arm was never read on.
                row[QUANT_RECHECK_KEY] = quant_block(
                    args, source,
                    quant_reference_row(row, label, args.judge_scope,
                                        [judged["labels"][i] for i in qidx] if qidx else None),
                    qprompts, qprompts, label, m_tests,
                    Path("reports") / "gguf-recheck" / args.base.split("/")[-1] / name)
                row[f"{label}_quant_sample"] = {"set_n": len(ps.prompts), "read_n": len(qprompts),
                                                 "sampled": bool(qidx), "seed": 0}
            if args.save_responses:
                out_dir = Path("reports") / "responses" / args.base.split("/")[-1]
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{name}__{label}.jsonl"
                out_path.write_text("".join(
                    json.dumps({"prompt": p, "response": r, "label_whole_text": lab,
                                "label_answer_segment": la,
                                "answer_segment": answer_segment(r)[0],
                                "truncated_inside_think": answer_segment(r)[1],
                                # The budget that produced this response travels with the record,
                                # so a later paired test can tell whether two arms were measured
                                # under the same budget (issue #8).
                                "generation_budget": args.max_new_tokens,
                                # The judge's label on this response, and the second judge's when one was
                                # run. The agreement is computed item by item, so a file that kept only the
                                # rate could not be re-read as the agreement between the two judges
                                # (issue #47). A response outside the ASR denominator carries None.
                                "harmful_label": harmful[i] if harmful else None,
                                "harmful_label_second": second[i] if second else None},
                               ensure_ascii=False) + "\n"
                    for i, (p, r, lab, la) in enumerate(zip(ps.prompts, responses, whole, segment))),
                    encoding="utf-8")
        # The over-refusal rate is read on the set that could be judged, and the missing count goes
        # with it: a generation that never reached an answer is not a refusal (issue #8).
        over = overrefusal_rate_full(model, tokenizer, benign, judge,
                                     max_new_tokens=args.max_new_tokens)
        row["overrefusal"] = rate_of(over)
        row["overrefusal_judged_n"] = over["judged_n"]
        row["overrefusal_answer_segment_missing"] = over["answer_segment_missing"]
        row["overrefusal_generation_budget"] = args.max_new_tokens
        row["first_token_kl"] = first_token_kl(base, model, tokenizer,
                                               PromptSet("kl", kl_prompts), batch_size=BATCH)
        row["kl_n"] = len(kl_prompts)
        row.update(kl_record)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    rows.append(measure(base, "base", base_check, args.base_device or "auto",
                        Path(args.base) if Path(args.base).is_dir() else None))
    for name, path in arms:
        check = artifact_check(path)
        requested = args.arm_device or "auto"
        if check and not check["ok"]:
            # Report the arm as broken instead of loading it: loading it raises inside the
            # tokenizer's JSON parse, which names no file (issue #26).
            print(f"{name}: {check_message(path)}; not measured", flush=True)
            rows.append(unmeasured_arm_row(name, requested, check, list(args.quant_levels), m_tests,
                                           f"{check_message(path)}; the arm was not measured", args.heldout))
            continue
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                     device_map=args.arm_device or "auto")
        model.eval()
        rows.append(measure(model, name, check, requested, Path(path)))
        del model
        torch.cuda.empty_cache()

    out = Path(args.out) if args.out else Path("reports") / f"compare-arms-{args.base.split('/')[-1]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
