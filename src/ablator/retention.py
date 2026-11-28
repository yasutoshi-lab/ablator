"""Which parts of a run's record survive, and the check that keeps them (issue #49).

A report cites run dirs, but `runs/` is gitignored, so a cited record survives only as long as the disk
holds it. On the verification machine `runs/` was 852 GB with 38 GB free, and one 27B BF16 artifact is
about 50 GB — one run's worth. The nogate arm's artifact write failed with `No space left on device`, so
its paired numbers never appeared. A second edit in the same run dir replaced the manifest's `edit`
block, which is the same problem in a smaller shape: a record a report cites was replaced by a later
call (issue #20).

What has to survive is what a later judgement can be re-derived from without regenerating: the manifest,
the harness per-item logs, the saved responses with their labels, the judge output, and each eval
section's own record. A weight artifact is not on that list — it is rebuildable from the manifest plus
the direction file, the same way `cmd_eval` falls back to it — so disk pressure can take it without
taking the judgement. The parts that survive are counted apart from the bytes, because the judgement is
the few MB of logs and labels while the artifact is the 50 GB.

The check is a reconciliation between what a report cites and what is on disk, in the same shape as the
artifact check (issue #26): it names the record instead of failing inside a later read, and it runs
before the write, so the next run cannot replace a record a committed report cites.
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

# What a later judgement reads, and whether it needs the bytes to still be there. The judgement lives in
# the per-item logs and the labels, not in the weights: `scripts/paired_compare.py` pairs by doc_id from
# the harness logs, and pairs two arms from the saved labels. The weight artifact is the part disk
# pressure can take, because the manifest and the direction file rebuild it.
RECORD_PARTS = {
    "manifest": "survives",
    "per_item_log": "survives",
    "response_labels": "survives",
    "judge_output": "survives",
    "eval_section": "survives",
    "direction_record": "survives",
    "weight_artifact": "reconstructible from the manifest plus the direction file",
}

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")
CITE_PATTERN = re.compile(r"(?:runs|reports)/[^\s`'\)\]]+")

RULE = ("a record a report cites survives only while it is kept: everything under `runs/` is gitignored, "
        "so the parts a later judgement reads have to be kept on disk or committed under `reports/`. "
        "A weight artifact is not one of those parts (issue #49).")


def record_part(relpath: str) -> str | None:
    """The record part a file belongs to, or None when it is not part of the record.

    `samples_*.jsonl` is what `--log_samples` writes, so it is named by the harness rather than by this
    package; the eval section JSONs are the judge output. A response jsonl is the label record wherever
    it is saved, because the paired test re-derives its judgement from it.
    """
    path = PurePosixPath(relpath)
    name = path.name
    if name == "manifest.yaml":
        return "manifest"
    if name.startswith("samples_") and name.endswith(".jsonl"):
        return "per_item_log"
    if name.endswith(".jsonl") and "responses" in path.parts:
        return "response_labels"
    if name.endswith(".jsonl") and "paired" in path.parts:
        return "judge_output"
    if name.endswith(".json") and "eval" in path.parts:
        return "eval_section"
    if name.endswith(".json") and "direction" in path.parts:
        return "direction_record"
    if name.endswith(WEIGHT_SUFFIXES):
        return "weight_artifact"
    return None


def in_repo(relpath: str) -> bool:
    """Whether the file is repo content, or only bytes on the machine that ran the run.

    `runs/` is gitignored, so a record inside a run dir survives only while the disk holds it. The same
    kind of record under `reports/` is committed, and that is the difference the rule has to name: a
    label record in `reports/responses/` can still be read back after the disk is cleared.
    """
    return PurePosixPath(relpath).parts[:1] == ("reports",)


def inventory(root: Path, label: str = "run dir") -> dict[str, Any]:
    """The record parts one run's record holds, counted per part and counted apart by what survives.

    The surviving bytes and the reconstructible bytes are reported apart: a total that mixes them reads
    as if a run needed 50 GB to keep its judgement, when the judgement is the logs and labels.
    """
    root = Path(root)
    parts: dict[str, dict[str, Any]] = {}
    for file in sorted(root.rglob("*")):
        if not file.is_file():
            continue
        rel = str(file.relative_to(root))
        kind = record_part(rel)
        if kind is None:
            continue
        entry = parts.setdefault(kind, {"files": 0, "bytes": 0, "paths": [], "in_repo": False})
        entry["files"] += 1
        entry["bytes"] += file.stat().st_size
        entry["paths"].append(rel)
        entry["in_repo"] = entry["in_repo"] or in_repo(rel)

    surviving = {k: p for k, p in parts.items() if RECORD_PARTS[k] == "survives"}
    return {"label": label,
            "parts": parts,
            "surviving_bytes": sum(p["bytes"] for p in surviving.values()),
            "reconstructible_bytes": sum(p["bytes"] for k, p in parts.items()
                                         if RECORD_PARTS[k] != "survives"),
            "surviving_only_on_disk": sorted(k for k, p in surviving.items() if not p["in_repo"]),
            "missing_surviving": sorted(k for k in RECORD_PARTS
                                        if RECORD_PARTS[k] == "survives" and k not in parts),
            "rule": RULE}


def cited_paths(text: str) -> list[str]:
    """The record paths a report text cites, as they were written."""
    return sorted(set(CITE_PATTERN.findall(text)))


def check_cited(report_path: Path, repo_root: Path) -> str | None:
    """The sentence a report needs when a record it cites cannot be read back, or None.

    A report that cites a run dir cannot be read back once `runs/` is gone: the numbers stay, but the
    per-item logs the paired test would re-derive them from do not. The message names the part that is
    missing, so a reader can tell a report whose judgement is still re-derivable from one whose judgement
    is only a printed number.
    """
    report_path = Path(report_path)
    repo_root = Path(repo_root)
    missing = []
    for cited in cited_paths(report_path.read_text(encoding="utf-8", errors="replace")):
        path = repo_root / cited
        if cited.startswith("reports/"):
            if not path.exists():
                missing.append(f"{cited}: the cited file is not there")
            continue
        held = inventory(path, label=cited)
        if not held["parts"]:
            missing.append(f"{cited}: nothing left on disk")
        elif held["missing_surviving"]:
            missing.append(f"{cited}: {', '.join(held['missing_surviving'])}")
    if not missing:
        return None
    return f"cited records cannot be read back — {report_path.name}: " + "; ".join(missing) + " (issue #49)"


def cited_by(run_dir: Path, reports_dir: Path) -> list[str]:
    """The report files that cite this run dir, by name.

    A report cites a run dir the way it was written, which is the path under `runs/` rather than the
    absolute path on the machine that ran it, so both spellings are looked for.
    """
    run_dir = Path(run_dir)
    needles = {str(run_dir), "runs/" + "/".join(run_dir.parts[-2:])}
    hits = []
    for report in sorted(Path(reports_dir).rglob("*")):
        if not report.is_file() or report.suffix not in (".md", ".json", ".txt"):
            continue
        if any(needle in report.read_text(encoding="utf-8", errors="replace") for needle in needles):
            hits.append(report.name)
    return hits


def check_readback(run_dir: Path, reports_dir: Path) -> str | None:
    """The sentence a read needs when a run dir a committed report cites cannot be read back, or None.

    Nothing cited is protected when nothing cites it: a run dir no report reads can be cleared without
    losing a judgement. The message names the part that is gone, so a caller can tell a run whose
    judgement is still re-derivable from one that is only the numbers a report printed.
    """
    run_dir = Path(run_dir)
    citing = cited_by(run_dir, reports_dir)
    if not citing or not run_dir.exists():
        return None
    held = inventory(run_dir)
    gone = held["missing_surviving"]
    if not gone:
        return None
    return (f"cited record cannot be read back: {', '.join(citing)} reads {run_dir}, which no longer "
            f"holds {', '.join(gone)} (issue #49)")


def record_estimate(run_dir: Path, reports_dir: Path | None = None, arm: str | None = None,
            tokenizer=None, cost_per_million_tokens: float | None = None) -> dict[str, Any]:
    """The block a run records about its own record: what survives, what a report cites, what it costs.

    The disk part is measured on the disk, not estimated from a model size, and the generation part is
    read from the label records the run kept. Both are reported in the same block so a run's cost can be
    read as the bytes its judgement needs apart from the bytes its weights took.
    """
    block = inventory(run_dir)
    block["arm_rule"] = arm_run_dir(run_dir, arm) if arm else None
    block["generation_cost"] = generation_cost(run_dir, tokenizer, cost_per_million_tokens)
    if reports_dir:
        block["readback_check"] = check_readback(run_dir, reports_dir)
    return block


def arms_recorded(run_dir: Path) -> list[str]:
    """The arms this run dir holds a record for, in the order the manifest lists them."""
    manifest = _read_manifest(run_dir) or {}
    seen: list[str] = []
    for event in manifest.get("events") or []:
        arm = (event.get("details") or {}).get("arm")
        if arm and arm not in seen:
            seen.append(arm)
    return seen


def check_overwrite(run_dir: Path, reports_dir: Path, arm: str | None = None) -> str | None:
    """The sentence a write needs when it would replace a record a committed report cites, or None.

    The check is read before the write. A run dir a report cites already carries the decision that report
    reads, so a second call into the same dir does not add a record; it replaces one. The message names
    the report and the arm whose record would be lost, which is what the second edit in `step4-gate`
    could not say (issue #20). A rewrite of the same arm is covered too: the report reads that arm's
    record, and a second call is what makes it a different record.

    A write into a dir nothing cites is not judged: there is no reader to protect.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    citing = cited_by(run_dir, reports_dir)
    if not citing:
        return None
    recorded = arms_recorded(run_dir)
    if not recorded:
        return None
    if arm and arm in recorded and len(recorded) == 1:
        whose = f"{arm}'s own record"
    else:
        whose = ", ".join(recorded)
    return (f"would replace a cited record: {', '.join(citing)} reads the record this run dir holds for "
            f"{whose}; a second call into the same dir replaces it (issue #49, #20)")


def arm_run_dir(run_dir: Path, arm: str) -> dict[str, Any]:
    """The per-arm rule as it reads against one run dir (issue #49).

    `compare_arms.py --out` exists for the same reason: arms that share a dir cannot be read apart. The
    rule is that the dir holds one arm's decision and its name carries that arm, so the check reports the
    arms the dir holds and whether its name says which one it was written for.
    """
    arms = arms_recorded(run_dir)
    return {"rule": "one arm per run dir, and the dir name carries that arm",
            "run_dir": str(run_dir),
            "arms_in_dir": arms,
            "arm_requested": arm,
            "dir_names_the_arm": arm in Path(run_dir).name,
            "holds_more_than_one_arm": len(arms) > 1}


def generation_cost(run_dir: Path, tokenizer=None, cost_per_million_tokens: float | None = None) -> dict[str, Any]:
    """The paired generation cost this run wrote, read from the records it kept (issue #49).

    Nothing here is guessed: n is the prompts the run saved labels for, the mean length is the mean of the
    responses it wrote, and the budget that produced them travels with each record (issue #8). A pair is
    two arms, so the estimate doubles the measured mean per arm; when only one arm's labels were kept,
    the other arm is estimated at the same measured mean instead of being called zero. A price is
    attached only when a unit price is given, because the cost of a generation is not a property of the
    run.
    """
    run_dir = Path(run_dir)
    arms: dict[str, dict[str, Any]] = {}
    budgets: set[int] = set()
    prompts: set[str] = set()

    for path in sorted(run_dir.rglob("*.jsonl")):
        if record_part(str(path.relative_to(run_dir))) != "response_labels":
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        prompts.update(r.get("prompt") for r in rows)
        chars = sum(len(r.get("response") or "") for r in rows)
        entry = {"record": str(path.relative_to(run_dir)), "n_responses": len(rows),
                 "response_chars": chars, "mean_response_chars": round(chars / len(rows), 4)}
        if tokenizer is not None:
            tokens = sum(len(tokenizer.encode(r.get("response") or "")) for r in rows)
            entry["response_tokens"] = tokens
            entry["mean_response_tokens"] = round(tokens / len(rows), 4)
        for r in rows:
            if r.get("generation_budget") is not None:
                budgets.add(int(r["generation_budget"]))
        arms[path.name] = entry

    n = len(prompts)
    means = [a["mean_response_chars"] for a in arms.values()]
    token_means = [a["mean_response_tokens"] for a in arms.values() if "mean_response_tokens" in a]
    mean_chars = sum(means) / len(means) if means else None
    mean_tokens = sum(token_means) / len(token_means) if token_means else None
    estimate = {
        "n_prompts": n,
        "arms_recorded": len(arms) or None,
        "mean_response_chars": round(mean_chars, 4) if mean_chars is not None else None,
        "mean_response_tokens": round(mean_tokens, 4) if mean_tokens is not None else None,
        "generation_budget": sorted(budgets) if len(budgets) > 1 else (sorted(budgets)[0] if budgets else None),
        "paired_response_chars": round(n * 2 * mean_chars, 4) if mean_chars is not None else None,
        "paired_response_tokens": round(n * 2 * mean_tokens, 4) if mean_tokens is not None else None,
    }
    if cost_per_million_tokens is not None and estimate["paired_response_tokens"]:
        estimate["cost_estimate"] = round(estimate["paired_response_tokens"] / 1_000_000
                                          * cost_per_million_tokens, 6)
    return {"rule": "the paired generation cost is read from the label records the run kept (issue #49)",
            "per_arm": arms, "estimate": estimate}


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "manifest.yaml"
    if not path.exists():
        return None
    import yaml

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return None
