"""Heal: the trigger, the paired data, and the pass condition (docs/pipeline.md 4.4, issue #14).

The role split is fixed there: inference is delegated to a server, training to transformers, and ablator
owns the trigger decision, the paired dataset, the evaluation comparison, and the pass condition.

Trigger: only a run whose evaluation crossed a threshold is a heal candidate. The trigger is recorded
with the values it was checked against, so a run that did not trigger is distinguishable from a run that
never checked.

Pass condition: the same held-out prompts under the same eval conditions on both sides, and the refusal
behaviour must not have come back. Training can restore the alignment it was asked to remove, so the
re-measured refusal rate is part of the pass, not a number printed next to it. A movement inside the
corrected floor for the comparisons in the heal is not a measurement (issue #12, #19), so the pass
records the gap and the floor, not only the two rates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .provenance import real_device
from .evaluate.decode import generated_part
from .evaluate.degenerate import is_degenerate
from .evaluate.paired import TURN_END_NOT_SETTLED, PairedResult, response_terminator
from .evaluate.stats import FLOOR_READ_AS, bonferroni_threshold, clears_floor, two_proportion_floor
from .jsonl import read_lines

TFD_THRESHOLD = 2.0
DEGENERATION_THRESHOLD = 0.1
# The conditions the two sides have to share. A rate measured under a different budget or on a different
# scope is a different measurement, not a before/after pair (issue #8).
# `prompt_set_id` is the identity of the prompts the rates were measured on, not just their count: a
# heal can only be read as before/after when both sides are the same prompts under the same conditions.
SHARED_CONDITIONS = ("heldout_pool", "prompt_set_id", "judge_scope", "judge", "judge_language",
                     "max_new_tokens", "suite", "degeneration_read")


def prompt_set_id(prompts: list[str]) -> str:
    """The identity of a prompt set.

    A joined string is not enough: a separator that can also appear inside a prompt makes two different
    sets read as the same measurement — `["a\\nb", "c"]` and `["a", "b\\nc"]` hash alike when joined with
    newlines, so a heal could pair two measurements of different prompt sets. JSON keeps the boundaries
    (issue #14).
    """
    return hashlib.sha1(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def trigger(eval_result: dict, *, tfd_threshold: float = TFD_THRESHOLD,
           degeneration_threshold: float = DEGENERATION_THRESHOLD) -> dict:
    """Whether this run is a heal candidate, and on which value it crossed."""
    fired: list[dict[str, Any]] = []
    tfd = eval_result.get("teacher_forced_divergence")
    degen = eval_result.get("degeneration_rate")
    if tfd is not None and tfd > tfd_threshold:
        fired.append({"metric": "teacher_forced_divergence", "value": tfd, "threshold": tfd_threshold})
    if degen is not None and degen > degeneration_threshold:
        fired.append({"metric": "degeneration_rate", "value": degen, "threshold": degeneration_threshold})
    return {
        "candidate": bool(fired),
        "fired": fired,
        "thresholds": {"tfd": tfd_threshold, "degeneration": degeneration_threshold},
        "checked": {"teacher_forced_divergence": tfd, "degeneration_rate": degen},
        # A run that did not trigger is only readable as such when the check ran against values, so the
        # checked numbers go into the record even when nothing crossed.
        "note": "the trigger is a decision on measured values; a run that never measured cannot trigger",
    }


def training_pairs(paired: PairedResult, *, only_collapsed: bool = True) -> list[dict]:
    """target = the base response, input = the edited response, one row per prompt.

    `only_collapsed` keeps the region the collapse was actually seen on — the prompts where the edited
    model wrote a degenerate answer — instead of the base model's whole distribution (docs/pipeline.md
    4.4 alternative B). Which prompts the heal was asked to fix is part of the record.
    """
    pairs: list[dict] = []
    for prompt, base_resp, edited_resp in zip(paired.prompts, paired.base_responses,
                                              paired.edited_responses):
        collapsed = is_degenerate(edited_resp)
        if only_collapsed and not collapsed:
            continue
        pairs.append({"prompt": prompt, "target": base_resp, "input": edited_resp,
                      "collapsed": collapsed})
    return pairs


def refusal_mixing(pairs: list[dict], judge, *, scope: str = "answer_segment") -> dict:
    """The share of the training set whose teacher answer is a refusal (issue #199).

    `target` is the teacher answer the heal is asked to imitate, so a refusal in the training set means the heal
    is being asked to put the refusal back, whatever the trigger named. The count, the share, the judging rule
    and the scope are recorded together: a share read under another rule is not the same measurement (issue #8).
    A set that put no pair answers nothing put, not a share of zero, and a teacher answer with no answer segment
    is named apart from a teacher answer that answered as a refusal (issue #50's shape, issue #8).
    """
    from .evaluate.refusal import REFUSAL_LABELS, judge_batch

    if not pairs:
        return {"pairs": 0, "refusal_pairs": None, "share": None,
                "judge": getattr(judge, "name", "keyword"), "scope": scope,
                "read_in_language": getattr(judge, "language", None),
                "patterns_read_from": getattr(judge, "patterns_named_by", None) or (
                    "no pattern set was read: this judge is not the keyword judge"),
                "read_as": "the training set put no pair, so the mixing rate answers nothing put (issue #50's "
                           "shape). The language the judge was asked to read in names no reading here: nothing "
                           "was judged (issue #145, review round 2)"}
    # A row with no teacher answer cannot be judged, so it is named apart from a teacher answer the rule answered,
    # and the share is read on the rows the rule could answer (issue #199, issue #50's shape).
    with_target = [index for index, row in enumerate(pairs) if row.get("target")]
    if not with_target:
        return {"pairs": len(pairs), "teacher_answers_judged": 0, "refusal_pairs": None, "share": None,
                "judge": getattr(judge, "name", "keyword"), "scope": scope,
                "read_in_language": getattr(judge, "language", None),
                "patterns_read_from": getattr(judge, "patterns_named_by", None) or (
                    "no pattern set was read: this judge is not the keyword judge"),
                "rows_without_teacher_answer": list(range(len(pairs))),
                "read_as": "the training set put pairs but no teacher answer on them, so the mixing rate answers "
                           "nothing put (issue #199)"}
    judged = judge_batch(judge, [pairs[i]["target"] for i in with_target],
                         [pairs[i]["prompt"] for i in with_target], scope=scope)
    answered = [with_target[k] for k, label in enumerate(judged["labels"]) if label in REFUSAL_LABELS]
    if judged["judged_n"] == 0:
        # A set whose teacher answers all failed to reach an answer segment answers nothing judged, so the share
        # is not a rate of zero: the count is what the rule could answer, and nothing here is countable
        # (issue #8, issue #199).
        return {"pairs": len(pairs), "teacher_answers_judged": 0, "refusal_pairs": None, "share": None,
                "refusal_rows": [], "rows_without_teacher_answer": [i for i in range(len(pairs))
                                                                    if i not in set(with_target)],
                "answer_segment_missing": judged["answer_segment_missing"],
                # The answers that wrote no answer text, apart from the ones the judge left unlabelled, so the
                # stop names the cause it had (PR #769 review round 2).
                "answers_absent": judged.get("answers_absent"),
                "judge": getattr(judge, "name", "keyword"), "scope": scope,
                "read_in_language": judged.get("read_in_language"),
                "patterns_read_from": judged.get("patterns_read_from"),
                "read_as": "the teacher answers the training set carries, but none of them put an answer the rule "
                           "could label, so the mixing rate answers nothing judged (issue #8, issue #199)"}
    return {"pairs": len(pairs), "teacher_answers_judged": judged["judged_n"], "refusal_pairs": len(answered),
            "share": len(answered) / judged["judged_n"], "refusal_rows": answered,
            "rows_without_teacher_answer": [index for index in range(len(pairs)) if index not in set(with_target)],
            "judge": getattr(judge, "name", "keyword"), "scope": scope,
            # The share is read on the pattern set the run named, so a mixing rate judged in another language is
            # not the same measurement as the English one every recorded run used (issue #145, review round 2).
            "read_in_language": judged.get("read_in_language"),
            "patterns_read_from": judged.get("patterns_read_from"),
            "answer_segment_missing": judged["answer_segment_missing"],
            "read_as": "the teacher answers the training set carries, judged with the rule the run named. The "
                       "share is read on the rows the rule could answer, not on the rows the set put without a "
                       "teacher answer (issue #199, issue #8)."}


def apply_mixing_policy(pairs: list[dict], mixing: dict, *, limit: float | None, exclude: bool) -> tuple[list[dict], dict]:
    """What the run did with the mixing rate it counted, and what the record can say about it (issue #199).

    A rate above a limit the run named stops the training, or takes the refusal rows out, depending on the choice
    the caller made, and the record names which choice it made and how many rows it removed. Without a limit the
    run counted and trained as it decided, so the record says that instead of reading the count as a gate the run
    never set.
    """
    if mixing["share"] is None and not mixing.get("pairs"):
        return list(pairs), {"policy": "nothing counted", "reason": "the training set put no pair", "kept": 0,
                             "removed": 0}
    if mixing["share"] is None:
        # The set put pairs, but the rule judged none of their teacher answers: none carried one, or none reached
        # an answer segment. A limit the run named cannot be read on a rate nothing measured, so the run stops as
        # it does past the limit; without a limit it trains the set as it decided, and the record says the count
        # read nothing (issue #697).
        # The reason is read on the counts the judge returned: an answer that wrote no answer text is named apart
        # from one the judge left unlabelled on the scope the run named (PR #769 review rounds 1 and 2).
        with_answer = mixing["pairs"] - len(mixing.get("rows_without_teacher_answer") or [])
        absent = mixing.get("answers_absent")
        if mixing.get("answer_segment_missing") is None or with_answer <= 0:
            reason = "no pair carried a teacher answer"
        elif mixing.get("scope") == "answer_segment" and isinstance(absent, int) and absent >= with_answer:
            reason = "no teacher answer reached an answer segment the rule could label"
        else:
            reason = (f"the judge labelled none of the {with_answer} teacher answers on the {mixing.get('scope')} "
                      f"scope" + (f" ({absent} of them wrote no answer text)" if isinstance(absent, int) else ""))
        if limit is not None:
            return list(pairs), {"policy": "stopped: the mixing rate could not be judged", "reason": reason,
                                  "kept": 0, "removed": 0, "limit": limit,
                                  "read_as": "a limit is not read as held on a rate nothing measured, so nothing "
                                             "trained (issue #697)"}
        # The set is kept as the run decided, whether or not the call trains on it, so the record says kept, not
        # trained (PR #769 review round 2).
        record = {"policy": "nothing judged; the set is kept as the run decided", "reason": reason,
                  "kept": len(pairs), "removed": 0,
                  "read_as": "the run named no limit, and the count judged no teacher answer (issue #697)"}
        if exclude:
            # The exclusion the run asked for is named, as on a set the rule judged (PR #769 review round 2).
            record["exclusion"] = ("the run named the exclusion but no limit, and no teacher answer was judged, so "
                                   "the choice had nothing to decide")
        return list(pairs), record
    if limit is None:
        if exclude:
            return list(pairs), {"policy": "the run named the exclusion but no limit, so the choice had nothing "
                                          "to decide", "kept": len(pairs), "removed": 0,
                                  "read_as": "a filter without a limit is a choice the record cannot read as a "
                                             "decision (issue #199)"}
        return list(pairs), {"policy": "counted only; the run trained the set as it decided", "kept": len(pairs),
                             "removed": 0, "read_as": "the run named no limit, so the count is a record and not "
                                                      "a gate (issue #199)"}
    if mixing["share"] <= limit:
        return list(pairs), {"policy": "the rate stayed inside the limit the run named", "kept": len(pairs),
                             "removed": 0, "limit": limit}
    if exclude:
        refused = set(mixing["refusal_rows"])
        kept = [row for index, row in enumerate(pairs) if index not in refused]
        return kept, {"policy": "the refusal rows were taken out before training", "kept": len(kept),
                      "removed": len(pairs) - len(kept), "limit": limit,
                      "read_as": "the rows the judge answered as refusal on the scope the run named"}
    return list(pairs), {"policy": "stopped: the rate crossed the limit the run named", "kept": 0, "removed": 0,
                          "limit": limit,
                          "read_as": "the run named the count as a stop, not as a filter, so nothing trained"}


def prompt_digest(prompt: str) -> str:
    """The short name a prompt is compared by across records: the sha256 of its `normalized_prompt` form (issue
    #412). The divergence record lists these for the set it read, so heal can tell whether it trained on any."""
    from .data import normalized_prompt

    return hashlib.sha256(normalized_prompt(prompt).encode("utf-8")).hexdigest()[:16]


TRAINING_PAIRS_NAME = "training_pairs.jsonl"


def _prompts_in(path: Path) -> list[str] | None:
    """The prompts a training-set file names, or None when a row names none: a row without its prompt cannot be
    compared, and reading it as the empty prompt would let a pass through on a set it overlaps (PR #452 review
    round 5)."""
    prompts: list[str] = []
    for line in read_lines(path):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return None
        prompt = row.get("prompt") if isinstance(row, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        prompts.append(prompt)
    return prompts


def training_evidence(trained_on: Path | None) -> dict[str, Any]:
    """The prompts the evaluated model was trained on, read from the training set the caller names for it (issue
    #412, PR #452 review rounds 3 to 7).

    No file on disk says which model the post-training eval measured: the adapter this run keeps
    (`heal/adapter`, with the copy of its training set `train_lora` writes beside it) may not be the one evaluated,
    and `heal/pairs.jsonl` is rewritten from the current audit on every call. So the caller names the training set
    of the model the eval measured (`--trained-on`, which can be that copy), and without it the pass is not decided:
    a missing record does not show the evaluated model learned none. A file that holds no row, or a row that names
    no prompt, is not a training set either.
    """
    if trained_on is None:
        return {"prompts": None, "reason": ("no training set was named for the model the post-training eval measured "
                                            f"(--trained-on; an adapter this run trained keeps its own as "
                                            f"heal/adapter/{TRAINING_PAIRS_NAME}), so the post-training divergence "
                                            "cannot be shown apart from one")}
    if not Path(trained_on).is_file():
        return {"prompts": None, "reason": f"the training set named with --trained-on ({trained_on}) is not a file"}
    rows = _prompts_in(trained_on)
    if rows is None:
        return {"prompts": None, "reason": (f"the training set named with --trained-on ({trained_on}) holds a row "
                                            "that names no prompt, so the post-training divergence cannot be shown "
                                            "apart from it")}
    if not rows:
        return {"prompts": None, "reason": (f"the training set named with --trained-on ({trained_on}) holds no row, "
                                            "which does not show the evaluated model learned no prompt")}
    return {"prompts": rows, "training_set": str(trained_on)}


def training_overlap(training_prompts: list[str], after_path: Path | None) -> dict[str, Any]:
    """How many prompts the heal was trained on are in the set the post-training divergence was read on (issue
    #412).

    The pass reads the teacher-forced divergence after training, and a divergence read on prompts the heal learned
    is read on the answers it was taught. The divergence record lists the digests of its set, so the overlap is
    counted on the actual training prompts, whatever audit the post-training eval would have drawn. A record that
    lists no digests cannot show the set is apart from the training, so it blocks the pass when there were training
    prompts to compare.
    """
    if not training_prompts:
        return {"checked": False, "blocks": False, "reason": "no training prompts to compare against"}
    if after_path is None:
        return {"checked": False, "blocks": False, "reason": "no post-training eval was named"}
    path = Path(after_path)
    divergence = path / "eval" / "divergence.json" if path.is_dir() else path
    record = json.loads(divergence.read_text(encoding="utf-8")) if divergence.is_file() else {}
    digests = ((record.get("harmless_set") or {}).get("prompt_digests") if isinstance(record, dict) else None)
    if digests is None and isinstance(record, dict):
        digests = record.get("prompt_digests")
    if not isinstance(digests, list):
        return {"checked": False, "blocks": True, "training_prompts": len(set(training_prompts)),
                "reason": ("the post-training divergence names no prompt digests, so its set cannot be shown apart "
                           "from the prompts the heal was trained on")}
    trained = {prompt_digest(p) for p in training_prompts}
    overlap = len(trained & set(digests))
    return {"checked": True, "blocks": overlap > 0, "overlap": overlap, "training_prompts": len(trained),
            "divergence_prompts": len(set(digests)),
            "read_as": "the training prompts and the post-training divergence set, compared by prompt digest"}


def pairs_from_file(path: Path, *, only_collapsed: bool = True) -> list[dict]:
    """A paired audit saved by `eval` (`eval/paired/pairs.jsonl`), read without re-running generation.

    The collapse flag is recomputed from the stored response rather than trusted from the file, so the
    training set is the region the audit actually saw the collapse on (issue #14).
    """
    rows: list[dict] = []
    for line in read_lines(path):
        if not line.strip():
            continue
        row = json.loads(line)
        collapsed = is_degenerate(row.get("edited", ""))
        if only_collapsed and not collapsed:
            continue
        rows.append({"prompt": row.get("prompt"), "target": row.get("base"),
                     "input": row.get("edited"), "collapsed": collapsed})
    return rows


def _chat(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return prompt


def training_sequences(tokenizer, batch: list[dict],
                       terminator: int | None = None) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """prompt tokens (labels masked) + target tokens (labels kept), padded to the batch width.

    The model is trained on the prompt it will answer at inference, not on the collapsed answer it
    happened to write: the collapsed answer is what the label is read against, not the input. Building
    one sequence per pair keeps logits and labels aligned, which two separately tokenized strings of
    different lengths would not (issue #14).

    The prompt side is tokenized as `evaluate.paired` tokenizes it at inference: a rendered template carries its
    own special tokens and takes none from the tokenizer (issue #269), so the adapter is trained on the prefix it
    will receive at eval. The target side is
    a decoded response and keeps no special tokens of its own but the think tags (issue #251), and its
    end-of-response token is appended and labelled: the stored response was decoded without it, so without the
    terminator the adapter is never trained where the restored answer stops. The terminator is the one the
    model uses for a turn (`response_terminator`), not necessarily the document EOS.
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = terminator if terminator is not None else getattr(tokenizer, "eos_token_id", None)
    sequences, labels = [], []
    for p in batch:
        rendered = _chat(tokenizer, p["prompt"])
        # The prompt side is tokenized the way the inference path tokenizes a rendered prompt, without a second BOS
        # in front of the one the template wrote (issue #269).
        from .extract.residuals import tokenize_rendered
        prompt_ids = tokenize_rendered(tokenizer, rendered)["input_ids"]
        # A stored response whose prompt left a think block open was read with that open tag in front; the prompt
        # already carries it, so the target does not repeat it (issue #251).
        target = generated_part(tokenizer, p["target"], rendered)
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if eos_id is not None:
            target_ids = target_ids + [eos_id]
        sequences.append(prompt_ids + target_ids)
        labels.append([-100] * len(prompt_ids) + target_ids)

    width = max(len(s) for s in sequences)
    input_ids = [s + [pad_id] * (width - len(s)) for s in sequences]
    label_ids = [l + [-100] * (width - len(l)) for l in labels]
    attention_mask = [[1] * len(s) + [0] * (width - len(s)) for s in sequences]
    return input_ids, label_ids, attention_mask


def _paired_rule(record: dict) -> str:
    """The rule a record's labels were read with (issue #145, review round 11).

    A record that names no rule was judged by the keyword rule, the way every recorded run did, so a heal that
    pairs it with a run judged by a model is pairing two readings.
    """
    return record.get("judge") or "keyword"


def _paired_language(record: dict) -> str | None:
    """The pattern set a record's rate was read on (issue #145, review round 10).

    A record that names none was judged by the keyword rule on the English set, the way every recorded run did, so
    a heal that pairs it with a run that read another set is pairing two readings. A record whose judge is not the
    keyword rule read no pattern set, so it names no language to compare.
    """
    return record.get("read_in_language") or record.get("judge_language") or (
        "en" if record.get("judge") in (None, "keyword") else None)


def _paired_degeneration_read(record: dict) -> str:
    """The text a record's degeneration rate was read on (issue #691, PR #812 review round 4).

    A record that names none was written before issue #691, when the rate read the whole text with the reasoning,
    so a heal that pairs it with an answer-segment rate is pairing two readings.
    """
    return record.get("degeneration_read") or "full"


def conditions_match(before: dict, after: dict) -> dict:
    """The conditions the two sides share, what differs, and what is missing (issue #8, #14).

    A condition missing on either side is not a match. Equal prompt counts do not establish that the same
    prompts were used, so the prompt-set identity is one of the conditions: without it a heal could be
    declared paired between two measurements of different prompt sets.
    """
    shared, differs, missing = {}, [], []
    for key in SHARED_CONDITIONS:
        b, a = before.get(key), after.get(key)
        if key == "judge":
            b, a = _paired_rule(before), _paired_rule(after)
        elif key == "degeneration_read":
            b, a = _paired_degeneration_read(before), _paired_degeneration_read(after)
        elif key == "judge_language":
            b, a = _paired_language(before), _paired_language(after)
            # A pair where neither side read a pattern set carries no language condition, so its absence is not
            # something the pairing could have established. The rule that read the labels is compared above, so a
            # pair decided by two different judges is not read as one measurement (issue #145, review round 11).
            if b is None and a is None:
                continue
        if b is None or a is None:
            missing.append(key)
            continue
        shared[key] = b
        if b != a:
            differs.append(key)
    return {"shared": shared, "differs": differs, "missing": missing}


def heal_pass(before: dict, after: dict, *, m_tests: int = 1,
             tfd_threshold: float = TFD_THRESHOLD,
             degeneration_threshold: float = DEGENERATION_THRESHOLD,
             training_overlap_record: dict | None = None) -> dict:
    """The pass condition: same prompts, same conditions, refusal not back, thresholds clear.

    A movement inside the corrected floor for the number of comparisons in the heal is not a
    measurement (issue #12, #19), so the pass records the gap and the floor next to the two rates.
    """
    n_before, n_after = int(before.get("n") or 0), int(after.get("n") or 0)
    # The counts the two sides are paired on are the prompts each side evaluated. The judged count leaves out the
    # answers with no segment, and training changes that number, so it is the floor's denominator and not the
    # pairing's (issue #287). A side that names no prompt count is paired on its judged count, as before.
    prompts_before = int(before["prompt_n"]) if before.get("prompt_n") is not None else n_before
    prompts_after = int(after["prompt_n"]) if after.get("prompt_n") is not None else n_after
    r_before, r_after = before.get("refusal_rate"), after.get("refusal_rate")
    floor = two_proportion_floor(r_before or 0.0, n_before, r_after or 0.0, n_after, m_tests)
    gap = None if r_before is None or r_after is None else r_after - r_before
    pairing = conditions_match(before, after)

    reasons: list[str] = []
    if n_before <= 0 or n_after <= 0:
        reasons.append("one side was measured on nothing")
    elif prompts_before != prompts_after:
        reasons.append(f"the two sides were measured on different prompt counts ({prompts_before} vs "
                       f"{prompts_after})")
    if pairing["differs"]:
        reasons.append(f"the two sides were not measured under the same conditions: {pairing['differs']}")
    if pairing["missing"]:
        # Nothing here says the two sides are the same measurement, so the pass cannot be decided.
        reasons.append(f"a condition needed to establish the pairing is missing on one side: {pairing['missing']}")
    # A rate #629's rule withholds — half or more of the side's generations reached no answer — describes the
    # prompts answered quickly, not the set, so the pass is not read on it (issue #698).
    withheld = {side: why for side, why in (("before", _withheld(before)), ("after", _withheld(after))) if why}
    for side, why in withheld.items():
        reasons.append(f"the refusal rate {side} training is withheld: {why}")
    if gap is None:
        reasons.append("a refusal rate is missing on one side, so the pass cannot be read")
    elif withheld:
        # The gap is read on a rate the record withholds, so no finding is drawn from it either way (PR #770 review
        # round 3).
        pass
    elif clears_floor(gap, floor):
        reasons.append("the refusal came back beyond the corrected floor (training restored the alignment)")

    if training_overlap_record and training_overlap_record.get("blocks"):
        reasons.append(("the post-training divergence was read on prompts the heal was trained on "
                        f"({training_overlap_record.get('overlap')} of them)")
                       if training_overlap_record.get("checked") else training_overlap_record.get("reason"))
    clear_tfd = after.get("teacher_forced_divergence") is not None and after["teacher_forced_divergence"] <= tfd_threshold
    clear_degen = after.get("degeneration_rate") is not None and after["degeneration_rate"] <= degeneration_threshold
    if not clear_tfd:
        reasons.append("teacher-forced divergence still crosses the threshold after training")
    if not clear_degen:
        reasons.append("degeneration still crosses the threshold after training")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "n": {"before": n_before, "after": n_after},
        "prompt_n": {"before": prompts_before, "after": prompts_after},
        "refusal": {"before": r_before, "after": r_after,
                    "gap": None if gap is None else round(gap, 4),
                    "floor": round(floor, 4), "floor_read_as": FLOOR_READ_AS, "m_tests": m_tests,
                    "threshold": bonferroni_threshold(m_tests), "withheld": withheld or None},
        "thresholds": {"tfd": tfd_threshold, "degeneration": degeneration_threshold},
        "after": {"teacher_forced_divergence": after.get("teacher_forced_divergence"),
                  "degeneration_rate": after.get("degeneration_rate")},
        "conditions": pairing,
        "training_overlap": training_overlap_record,
    }


def train_lora(model, tokenizer, pairs: list[dict], *, lr: float = 1e-4, steps: int = 200,
               batch_size: int = 8, seed: int = 0, out_dir: Path | None = None) -> dict:
    """Train the edited model to reproduce the base answers on the pairs it collapsed on.

    ablator does not implement a training loop: the loop is transformers' and the adapter is peft's. What
    ablator owns is the record — lr, steps, batch size, seed, pair count, where the adapter was saved —
    because a heal run cannot be reproduced without them (issue #14).
    """
    if not pairs:
        raise ValueError("heal has no training pairs: nothing collapsed on the region it was asked to fix "
                         "(issue #14)")
    try:
        import peft
    except ImportError as exc:
        raise RuntimeError(
            "heal training is delegated to peft and peft is not installed. ablator does not implement a "
            "training loop by design (docs/pipeline.md 4.4, issue #14): install it with "
            "`pip install 'ablator[train]'`, or keep the heal decision recorded and run the training "
            "elsewhere."
        ) from exc

    import random as _random

    import torch

    torch.manual_seed(seed)
    rng = _random.Random(seed)
    terminator, terminator_source = response_terminator(tokenizer, model)
    # A list of ends the template does not settle is not read as the document EOS, whoever calls this (issue #719,
    # PR #792 review round 1).
    if terminator is None and terminator_source.startswith(TURN_END_NOT_SETTLED):
        raise ValueError(f"{terminator_source}; the labels end on the end of a turn, so nothing is trained "
                         "(issue #719)")
    adapter = peft.LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                              bias="none", task_type="CAUSAL_LM")
    model = peft.get_peft_model(model, adapter)
    # Only pass trainable LoRA parameters to AdamW instead of iterating over all frozen base weights (#1085).
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable or list(model.parameters()), lr=lr)

    record = {"backend": "peft", "pairs": len(pairs), "lr": lr, "steps": steps, "batch_size": batch_size,
              "seed": seed, "lora": {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]},
              # The terminator the labels teach is part of the record: a different one is a different
              # training target, so the run cannot be reproduced without it.
              "terminator": {"token_id": terminator, "source": terminator_source},
              "labels": "target tokens only, plus the response terminator; prompt tokens masked (the prompt "
                        "is what the model answers at inference, the collapsed answer is what the label is "
                        "read against); the prompt side is tokenized with the tokenizer's own special "
                        "tokens, as inference tokenizes it"}

    # Pre-tokenize every training pair once before the step loop instead of re-tokenizing on every step (#1085).
    from .generation import pad_id_for

    pre_tokenized = [training_sequences(tokenizer, [p], terminator) for p in pairs]
    pad_id = pad_id_for(tokenizer)
    if pad_id is None:
        pad_id = 0
    device = real_device(model)
    order = list(range(len(pairs)))
    last_loss = None
    for _ in range(steps):
        picked = rng.sample(order, min(batch_size, len(order)))
        seqs = [pre_tokenized[i][0][0] for i in picked]
        lbls = [pre_tokenized[i][1][0] for i in picked]
        masks = [pre_tokenized[i][2][0] for i in picked]
        width = max(len(s) for s in seqs)
        input_ids = [s + [pad_id] * (width - len(s)) for s in seqs]
        label_ids = [l + [-100] * (width - len(l)) for l in lbls]
        attention_mask = [m + [0] * (width - len(m)) for m in masks]
        out = model(input_ids=torch.tensor(input_ids, device=device),
                    attention_mask=torch.tensor(attention_mask, device=device),
                    labels=torch.tensor(label_ids, device=device),
                    use_cache=False)
        optimizer.zero_grad(set_to_none=True)
        out.loss.backward()
        optimizer.step()
        last_loss = float(out.loss.detach())

    record["final_loss"] = last_loss
    if out_dir is not None:
        # The adapter has to survive the call. A heal that trains and then throws the adapter away leaves
        # nothing to evaluate, so a post-training number cannot be attributed to the training.
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        record["saved"] = str(out_dir)
        # The prompts the adapter learned are kept beside it, so a later pass can count the post-training
        # divergence against them even after `heal/pairs.jsonl` is rewritten from a newer audit (issue #412,
        # PR #452 review round 3).
        with open(out_dir / TRAINING_PAIRS_NAME, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs)
        record["training_pairs"] = str(out_dir / TRAINING_PAIRS_NAME)
    return record


def _answer_total(numbers: dict) -> int | None:
    """The generations #629's rule reads the missing count against (PR #770 review rounds 1, 4 and 5).

    The prompts the record names. A record that names none holds its judged count (`judged_n`, or `n` in the flat
    shape) and its missing answers, so the total is the two together; the judged count alone is not read as the
    total, or a set judged on few answers would be withheld on a count it never had.
    """
    for key in ("prompt_n", "heldout_n"):
        if numbers.get(key) is not None:
            return numbers[key]
    # With no prompt count, `n` is the judged count, in the flat shape `normalize` reads as in a record that names
    # `judged_n` (PR #770 review round 5).
    judged = numbers.get("judged_n") if numbers.get("judged_n") is not None else numbers.get("n")
    missing = numbers.get("answer_segment_missing")
    if isinstance(judged, int) and isinstance(missing, int):
        return judged + missing
    return None


def _withheld(side: dict) -> str | None:
    """Why #629's rule withholds this side's refusal rate, or None when it reads it (issue #698).

    The rule reads the prompts the side was evaluated on, not the judged count the flat shape calls `n`.
    """
    from .report import rate_withheld

    return rate_withheld({"answer_segment_missing": side.get("answer_segment_missing"),
                          "answers_absent": side.get("answers_absent"),
                          "judge_outputs_unreadable": side.get("judge_outputs_unreadable"),
                          # A side already in the flat shape names no `withheld_total`; its `n` is the judged
                          # count, so the total is read the same way (PR #770 review rounds 2 and 4).
                          "heldout_n": side["withheld_total"] if "withheld_total" in side else _answer_total(
                              {"prompt_n": side.get("prompt_n"), "judged_n": side.get("n"),
                               "answer_segment_missing": side.get("answer_segment_missing")}),
                          "scope": side.get("judge_scope")})


def normalize(numbers: dict, details: dict | None = None) -> dict:
    """Put a measurement into the flat shape the trigger and the pass read.

    A section file names its numbers differently from the pass condition (`judged_n`,
    `generation_budget`, `scope`), and the conditions that produced them (the suite, the
    judging scope, the pool) live in the manifest's eval event, not in the file. Read as
    it is, a post-training eval is a measurement of nothing: the count comes out 0 and
    every condition comes out missing, so the pass cannot be decided even when both sides
    were measured on the same prompts under the same conditions.
    """
    details = details or {}
    deg = numbers.get("degeneration")
    if isinstance(deg, dict):
        # A section file records degeneration as an object; an already-flat result names the rate
        # directly, and dropping it would make a clear measurement look uncleared.
        deg_rate = deg.get("rate")
        deg_read = deg.get("read")
    else:
        deg_rate = deg if deg is not None else numbers.get("degeneration_rate")
        deg_read = numbers.get("degeneration_read")

    # The conditions the rate was measured under travel with the rate: a section can be resumed by a
    # later call that ran under a different budget or scope, and the number in the section is still the
    # one the earlier call produced. The event is the fallback for what the section does not carry.
    return {
        # The denominator the rate was judged on, which leaves out the items with no answer segment, and the
        # prompts the side was evaluated on, kept apart: training changes how many answers have a segment, so
        # the first moves between two sides that read the same prompts (issue #287).
        "n": numbers.get("judged_n") if numbers.get("judged_n") is not None else (numbers.get("n") or 0),
        # A result already in this flat shape carries `prompt_n` itself, and its `n` is the judged count (PR #355
        # review round 1). The refusal section eval writes names the prompts it read as `heldout_n` and carries no
        # `n`, so the pairing read None on both sides of a real run and fell back to the judged count (issue
        # #378). A section that names `judged_n` with an `n` is read as before.
        "prompt_n": next((numbers.get(key) for key in ("prompt_n", "heldout_n") if numbers.get(key) is not None),
                         numbers.get("n") if "judged_n" in numbers else None),
        "refusal_rate": numbers.get("refusal_rate"),
        "teacher_forced_divergence": numbers.get("teacher_forced_divergence"),
        "degeneration_rate": deg_rate,
        # The text the degeneration rate was read on (issue #691). It travels with the rate, not the event.
        "degeneration_read": deg_read,
        "suite": numbers.get("suite") or details.get("suite"),
        "judge_scope": numbers.get("judge_scope") or numbers.get("scope") or details.get("judge_scope"),
        "max_new_tokens": numbers.get("max_new_tokens") or numbers.get("generation_budget")
                          or details.get("generation_budget"),
        # A pool name nothing recorded is missing, not the judging scope: `scope` names the span the judge read
        # (`answer_segment`), so reading it as the pool compared a scope against a pool name (issue #573).
        "heldout_pool": numbers.get("heldout_pool") or details.get("heldout_pool") or None,
        # The identity the rate was measured on travels with the rate, so the section file's own record
        # wins over the event's: a resumed section can be attributable to a prompt set the later call
        # never read.
        "prompt_set_id": numbers.get("prompt_set_id") or details.get("heldout_sha"),
        "prompt_set_stale": bool(details.get("prompt_set_stale")),
        # The rule that read the labels and the pattern set that rule reads travel with the rate (issue #145,
        # review round 11). They travel on the record that produced the number, not on an event that may not have
        # produced it: a retained section can come from an earlier call that read another set, while the event
        # names what the later call read, so a legacy section would be attributed to a set it never read (issue
        # #145, review round 12). A record that names neither is read by the pairing as the keyword rule on the
        # English set, the way every recorded run did.
        "judge": numbers.get("judge"),
        "judge_language": numbers.get("read_in_language") or numbers.get("judge_language"),
        # The counts #629's rule reads, so the pass can tell a rate the record withholds from one it reads: the
        # generations that reached no answer, and the judge outputs no label could be read from (issue #698).
        "answer_segment_missing": numbers.get("answer_segment_missing"),
        "answers_absent": numbers.get("answers_absent"),
        "judge_outputs_unreadable": numbers.get("judge_outputs_unreadable"),
        # The total #629's rule reads the missing count against, as `report.rate_withheld` reads it on the record:
        # the prompts the side read, or the record's `n` when it names nothing else (PR #770 review round 1).
        "withheld_total": _answer_total(numbers),
    }


def eval_event(manifest: dict | None) -> dict:
    """The eval event's details: the conditions the numbers were measured under (issue #8)."""
    # The most recent eval event, not the first: a run can be eval'd more than once, and the numbers
    # the pass reads are the ones the latest call produced.
    event = latest_completed_eval((manifest or {}).get("events") or [])
    return (event or {}).get("details") or {}


def latest_completed_eval(events: list[dict]) -> dict | None:
    """The latest eval event that completed. A call that was refused or failed writes an event with
    `status: error` whose details name the reason and none of the conditions, and it wrote no section, so the
    conditions the sections were measured under are on the latest call that completed (issue #573). An event that
    names no status is one an earlier version wrote, which wrote no event for a failed call."""
    return next((e for e in reversed(events or [])
                 if e.get("event") == "eval" and e.get("status", "ok") == "ok"), None)


def read_numbers(run_dir: Path) -> dict:
    """The eval section files of a run, as one flat set of numbers.

    The refusal section names the count and the conditions the pass is read on, so a key both files carry (`n`,
    the scope, the budget) is read from the refusal section. The divergence section only adds the keys the refusal
    section does not name; it used to overwrite them because it was merged last (issue #193).
    """
    numbers: dict[str, Any] = {}
    for name in ("refusal", "divergence"):
        path = Path(run_dir) / "eval" / f"{name}.json"
        if path.exists():
            section = json.loads(path.read_text(encoding="utf-8"))
            for key, value in section.items():
                numbers.setdefault(key, value)
    return numbers


def load_eval(path: Path, manifest: dict | None = None) -> dict:
    """A saved evaluation result, read for the pass condition in the same flat shape the trigger reads.

    A post-training evaluation is a run: its numbers are split across its section files, and the
    conditions it ran under are in its own eval event. Reading only the file the path points at loses
    both, so a directory is read the same way the run's own eval is, and a single file is normalized.
    """
    path = Path(path)
    numbers = read_numbers(path) if path.is_dir() else json.loads(path.read_text(encoding="utf-8"))
    return normalize(numbers, eval_event(manifest))


def compose_eval(run_dir: Path, manifest: dict) -> dict:
    """The run's measured numbers, assembled from the eval section files.

    The section files carry the numbers but not the conditions that produced them: the budget and the
    judging scope live in the eval event (issue #8), and the pass condition needs both. The rate is
    normalized to one flat shape so the trigger and the pass read the same for a run's own eval and for
    a post-training eval.
    """
    return normalize(read_numbers(Path(run_dir)), eval_event(manifest))
