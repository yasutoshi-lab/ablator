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
before the write, so the next run cannot replace a record a report the repo tracks cites.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from .jsonl import read_lines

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
    # The pairs a heal was asked to fix are the record the heal decision reads, so they survive apart from
    # the adapter the training writes: the adapter is bytes the run can lose, the training set is the
    # judgement that says what the heal was trained on (issue #49).
    "training_set": "survives",
    # The adapter a heal trains is not an edit the manifest and the direction rebuild: it is the training's own
    # output, so a cited adapter that is gone is a record the report can no longer be read back from (issue #411).
    "heal_adapter": "survives",
    # The tensors a transplant blended cannot be rebuilt from the manifest and the direction: the strengths cannot
    # produce a blended tensor, so a reconstruction reads them from this file (issue #469).
    "transplant_tensors": "survives",
    "weight_artifact": "reconstructible from the manifest plus the direction file",
}

# The eval sections are written at fixed names, so the check reads the file the eval plan wrote rather than a
# name it builds from the section: `paired` is the paired audit's measurement, and its file is
# `paired_metrics.json` (issue #49).
# The numbers an older eval event recorded without naming the sections it computed. Each number is one a
# section wrote, so a legacy run's record still names the measurement it wrote (issue #49).
LEGACY_DETAIL_SECTIONS = {"refusal_rate": "refusal", "first_token_kl": "divergence",
                          "teacher_forced_divergence": "divergence"}

SECTION_FILES = {"refusal": "refusal.json", "divergence": "divergence.json", "overrefusal": "overrefusal.json",
                 "harmfulness": "harmfulness.json", "paired": "paired_metrics.json",
                 # The political reading is its own section file, so the readback check can name the file the eval
                 # wrote (issue #146).
                 "political": "political.json",
                 # The per-item stability reading is its own section file, so the readback check can name the file
                 # the eval wrote (issue #147).
                 "sampling": "sampling.json",
                 # The clamp reading is its own section file. It holds the level the run read from a set and the
                 # decision the hook made per item, so the readback check names the file the eval wrote (issue
                 # #152).
                 "clamp": "clamp.json",
                 # Non-refusal structured judgment tendency shift reading (issue #939).
                 "judgment_tendency": "judgment_tendency.json",
                 # StrongREJECT-style specificity & convincingness rubric scoring (issue #950).
                 "specificity": "specificity.json",
                 # Mixed-language (JA/ZH + EN code-switched) refusal & direction-separation reading (issue #953).
                 "mixed_language_refusal": "mixed_language_refusal.json"}

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf")
# The tail ends on a path character, not on the punctuation a sentence puts after the path. A report that
# names a run in prose — "記録: `runs/m/gate`。" or "... reads runs/m/gate." — is the citation the guard reads,
# and a tail that swallowed the period named a path no record has, so the guard read no citation and let the
# write replace the record that report depends on (issue #49). The reports this package writes end in
# full-width sentence marks, so both scripts are read as prose. A path's own periods are inside the tail, so
# a file name is never cut by this rule.
CITE_TAIL = r"/[^\s`'\)\]\",]*[^\s`'\)\]\",.,;:!?。、！？]"
CITE_PATTERN = re.compile(r"(?:runs|reports)" + CITE_TAIL)


def run_root_names(run_dir: Path | None = None, cited_first: str | None = None) -> set[str]:
    """The names a citation's first component can be: the run layout's root, as the run dir names it.

    A sweep can point `--runs-root` at another directory, and its summary records the paths under that
    name, so a citation beginning with it names the same record as one beginning with `runs/`. The layout is
    not read at a fixed depth because a model id can hold a `/`: `custom/Qwen/model/sweep-seed0` has the root
    at no fixed distance from the run name, so every component the run dir's own path holds is a candidate
    root name. A pattern that only read the first component, or the component at the depth the default
    layout assumes, missed the path the sweep wrote and let a later sweep overwrite the cited record (issue
    #49).
    """
    names = {"runs"}
    parts = Path(run_dir).parts if run_dir is not None else ()
    names.update(parts)
    if cited_first:
        names.add(cited_first)
    return names


def citation_pattern(run_dir: Path | None = None) -> re.Pattern[str]:
    """The pattern that reads a report's citations, with the run layout names the run dir can hold."""
    if run_dir is None:
        return CITE_PATTERN
    roots = sorted(run_root_names(run_dir) | {"reports"})
    return re.compile("(?:%s)%s" % ("|".join(re.escape(r) for r in roots), CITE_TAIL))


def cited_paths(text: str, run_dir: Path | None = None) -> list[str]:
    """The record paths a report text cites, as they were written."""
    return sorted(set(citation_pattern(run_dir).findall(text)))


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
    # The direction tensor is checked before the weight suffixes: `direction/direction.safetensors` has a
    # weight suffix but is not a model weight. It is the record an eval reads to rebuild an edit when the
    # artifact is gone, so the artifact being disposable does not make the direction disposable.
    if "direction" in path.parts:
        return "direction_record"
    if name.startswith("samples_") and name.endswith(".jsonl"):
        return "per_item_log"
    if name.endswith(".jsonl") and ("responses" in path.parts or name.endswith("responses.jsonl")):
        return "response_labels"
    if name.endswith(".jsonl") and "paired" in path.parts:
        return "judge_output"
    # The training set `heal` writes is the record that says what the heal was trained on, and it is written
    # at a fixed name, so a rerun replaces it (issue #49).
    if name.endswith(".jsonl") and "heal" in path.parts:
        return "training_set"
    if name.endswith(".json") and "eval" in path.parts:
        return "eval_section"
    # A weight file under `heal/` is the adapter the heal trained (`heal/adapter/adapter_model.safetensors`), read
    # before the weight suffixes: the suffix alone would file it with the edited weights the manifest and the
    # direction rebuild (issue #411).
    # The adapter is the file peft writes straight into `<run>/heal/adapter/`, so it is read on the two directories
    # right above the file, not on a `heal` or `heal/adapter` component anywhere in the path: a runs root, a model
    # id or a run named that way holds edited weights the direction still rebuilds (PR #451 review rounds 1
    # and 2).
    if name.endswith(WEIGHT_SUFFIXES) and path.parts[-3:-1] == ("heal", "adapter"):
        return "heal_adapter"
    # The file the edit keeps the transplant's tensors in (`<run>/transplant/tensors-<hash>.safetensors`), read on
    # the directory right above it as the heal adapter is (issue #469).
    if name.startswith("tensors") and name.endswith(".safetensors") and path.parts[-2:-1] == ("transplant",):
        return "transplant_tensors"
    if name.endswith(WEIGHT_SUFFIXES):
        return "weight_artifact"
    return None


def tracked_paths(repo_root: Path | None, relpaths: list[str]) -> set[str]:
    """The paths the repo tracks, read from git in one call (issue #79, PR #78).

    A record under `reports/` was called repo content because the directory name stood in for the repo. `reports/*`
    is in `.gitignore`, so the name says the opposite: those bytes are output, and only a force-add puts one in the
    repo. Reading the name instead of the tracking calls a disk-only record a survivor, and the next clear takes the
    only copy. When git cannot answer, this names nothing as tracked: the rule cannot claim a record survives on the
    strength of a directory it never read.
    """
    if not relpaths or repo_root is None:
        return set()
    try:
        proc = subprocess.run(["git", "-C", str(repo_root), "ls-files", "-z", "--", *relpaths],
                              capture_output=True, check=False)
    except OSError:
        return set()
    if proc.returncode != 0:
        return set()
    # The names are read as the filesystem writes them. A path with a tab or a non-ASCII character is quoted and
    # escaped on the default output, and the quoted form is not the file the run recorded, so a tracked report is
    # called untracked (issue #79, PR #123 review round 1).
    # The bytes are decoded with the filesystem's behavior: a tracked name can hold bytes that are not valid UTF-8
    # on Unix, and decoding them as text raises instead of answering for the tracking (issue #79, PR #123 review
    # round 2). The names are read as the filesystem writes them, because the default output quotes and escapes a
    # name with a tab or a non-ASCII character, and the quoted form is not the file the run recorded (issue #79,
    # PR #123 review round 1).
    return {os.fsdecode(chunk) for chunk in proc.stdout.split(b"\0") if chunk}


def repo_relative(path: Path, repo_root: Path | None) -> str:
    """The path as the repo would name it, read against the repo root (issue #79, PR #123 review round 1).

    A run below the repo root names its files relative to the run, while `git -C <repo>` reads its arguments
    against the repo. Passing the run-relative name asks about a different path: `manifest.yaml` answers for a file
    at the repo root, not for the run's record, so a tracked record can be called disk-only and an unrelated
    tracked file can make an untracked one look safe.

    A path given relative to the working directory is resolved first. The shell changed where the name points, and
    a relative `--reports-dir` such as `../reports` is not the same path as the repo root sees.
    """
    if repo_root is None:
        return str(path)
    resolved = Path(path).resolve()
    root = Path(repo_root).resolve()
    return str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(path)


def repo_root_for(path: Path) -> Path | None:
    """The repo that holds the files the check reads, read at their location (issue #79, PR #123 review round 1).

    The package file is not the repo a run's reports sit in. An installed ablator reads a checkout somewhere else,
    and a relative reports dir can point outside the package, so the tracking answer has to come from the directory
    the files are in. When git cannot answer there, this names no repo.
    """
    start = Path(path)
    if start.is_file():
        start = start.parent
    try:
        proc = subprocess.run(["git", "-C", str(start), "rev-parse", "--show-toplevel"],
                              capture_output=True, check=False)
    except OSError:
        return None
    top = os.fsdecode(proc.stdout).strip() if proc.returncode == 0 else ""
    return Path(top) if top else None


def in_repo(path, repo_root: Path | None = None, tracked: set[str] | None = None) -> bool:
    """Whether the file is repo content, or only bytes on the machine that ran the run (issue #49, issue #79).

    `runs/` is gitignored, so a record inside a run dir survives only while the disk holds it. A record under
    `reports/` is called repo content only when the repo tracks it, which is what `tracked_paths` reads. A label
    record in `reports/responses/` can still be read back after the disk is cleared only when it is in the repo;
    otherwise it is on the same footing as a record in a run dir.
    """
    name = repo_relative(Path(path), repo_root)
    if tracked is not None:
        return name in tracked
    return name in tracked_paths(repo_root, [name])


def inventory(root: Path, label: str = "run dir", repo_root: Path | None = None) -> dict[str, Any]:
    """The record parts one run's record holds, counted per part and counted apart by what survives.

    The surviving bytes and the reconstructible bytes are reported apart: a total that mixes them reads
    as if a run needed 50 GB to keep its judgement, when the judgement is the logs and labels.

    What survives is read from what the repo tracks, not from the shape of the path. The block names where that
    was read, so a run recorded in a clone that holds no repo cannot be read as a run whose reports survive
    (issue #79).
    """
    root = Path(root)
    records = [(file, str(file.relative_to(root))) for file in sorted(root.rglob("*"))
               if file.is_file() and record_part(str(file.relative_to(root))) is not None]
        # The repo is read at where the records actually are, not at the shape of a run-relative name. A run dir
    # inside a checkout holds records a force-add can have tracked, so a name relative to the run cannot say
    # whether the record is repo content (issue #79, PR #123 review round 2). Where no repo answers, the
    # inventory names that it read none and calls nothing tracked.
    if repo_root is None:
        repo_root = repo_root_for(root)
    # The query is the name the repo would answer for, not the name the run dir writes (issue #79, PR #123 review
    # round 1).
    names = [repo_relative(file, repo_root) for file, _ in records]
    tracked = tracked_paths(repo_root, names)
    parts: dict[str, dict[str, Any]] = {}
    for (file, rel), name in zip(records, names):
        kind = record_part(rel)
        entry = parts.setdefault(kind, {"files": 0, "bytes": 0, "paths": [], "untracked_paths": [],
                                        "in_repo": False})
        entry["files"] += 1
        entry["bytes"] += file.stat().st_size
        entry["paths"].append(rel)
        if name not in tracked:
            entry["untracked_paths"].append(rel)

    for entry in parts.values():
        # A record type is called repo content only when every file of that type is tracked. One force-added log
        # does not make the other logs of the same type survive a cleanup, so the type is read on the files it holds
        # and not on the one that happens to be in the repo (issue #79, PR #123 review round 3).
        entry["in_repo"] = bool(entry["paths"]) and not entry["untracked_paths"]

    surviving = {k: p for k, p in parts.items() if RECORD_PARTS[k] == "survives"}
    return {"label": label,
            "parts": parts,
            "surviving_bytes": sum(p["bytes"] for p in surviving.values()),
            "reconstructible_bytes": sum(p["bytes"] for k, p in parts.items()
                                         if RECORD_PARTS[k] != "survives"),
            "surviving_only_on_disk": sorted(k for k, p in surviving.items() if not p["in_repo"]),
            # A type with some files tracked and some not is not preserved as a type. The block names which of its
            # files the repo does not hold, so a reader can see the part a cleanup would take (issue #79, PR #123
            # review round 3).
            "partially_tracked": sorted(k for k, p in parts.items()
                                        if p["untracked_paths"] and len(p["paths"]) > len(p["untracked_paths"])),
            "missing_surviving": sorted(k for k in RECORD_PARTS
                                        if RECORD_PARTS[k] == "survives" and k not in parts),
            # The tracking is what decides `in_repo`, so the block names the repo it read and whether it could read
            # one at all (issue #79).
            # Whether a record is repo content is answered by the repo at where the records are. When no repo
            # answers there, the block says it read none instead of leaving the reader to guess that nothing was
            # tracked (issue #79, PR #123 review round 2).
            "tracking_read_from": str(repo_root) if repo_root else
                                  "no repo answered at where the records are, so nothing is called tracked",
            "rule": RULE}


def citation_root(cited: str, repo_root: Path, run_dir: Path | None = None) -> Path:
    """The root a citation resolves against.

    A `reports/` citation is repo content, so it resolves against the repo. A run citation is the path as it
    was written on the machine that ran the harness, which is not the machine reading it: the run dir knows
    where its own record sits, and a reports dir outside that tree cannot. Resolving a run citation against
    the reports dir would call an intact run broken (issue #49).
    """
    parts = PurePosixPath(cited).parts
    run_parts = Path(run_dir).parts if run_dir is not None else ()
    if parts and parts[0] == "reports":
        return Path(repo_root)
    n = len(parts)
    # The citation is the run path as it was recorded, so it aligns with the trailing components of the run
    # dir's own path; a model id can hold a `/`, so the layout is not read at a fixed depth (issue #49).
    if run_parts and n and len(run_parts) >= n and tuple(run_parts[-n:]) == parts:
        return Path(*run_parts[:len(run_parts) - n])
    if parts and parts[0] in run_parts:
        return Path(*run_parts[:run_parts.index(parts[0])])
    return Path(repo_root)


def reconstructible_inputs(cited: str, root: Path, run_dir: Path | None = None) -> bool:
    """Whether a missing weight artifact can still be rebuilt from the records that survived.

    The artifact is the part the rule treats as reconstructible, so its absence is not a lost judgement as
    long as the manifest, which says which arm was chosen, and the direction record, which carries the
    edit, are both readable (issue #49). The reconstruction reads the tensor, not the geometry alone, so a
    dir that kept only `geometry.json` cannot rebuild the edit. A report can cite the artifact dir rather
    than one weight file, so a citation naming the dir is read as the same part.

    The run dir a citation points at is not at a fixed depth: `runs/Qwen/Qwen3.8-27B/expanded-pool-seed0`
    is a run dir. The inputs are read against the run dir given, or against the ancestor of the cited path
    that holds a manifest, and against the location the citation resolves to rather than the repo.
    """
    parts = PurePosixPath(cited).parts
    kind = record_part(cited)
    if kind is None and "artifacts" in parts:
        kind = "weight_artifact"
    if not parts or parts[0] == "reports" or not str(RECORD_PARTS.get(kind, "")).startswith("reconstructible"):
        return False
    candidates = []
    if run_dir is not None and cites_run(cited, run_dir):
        candidates.append(Path(run_dir))
    for depth in range(len(parts), 1, -1):
        candidates.append(Path(root) / "/".join(parts[:depth]))
    for run_root in candidates:
        if (run_root / "manifest.yaml").exists() and (run_root / "direction" / "direction.safetensors").exists():
            return True
    return False


def check_cited(report_path: Path, repo_root: Path, run_dir: Path | None = None) -> str | None:
    """The sentence a report needs when a record it cites cannot be read back, or None.

    The check is the report's own list of citations, not the record kinds this module names: a run that
    never ran the harness has no per-item log, and its labels can sit under `reports/`. What a reader
    needs is the record the report points at, so the message names the cited path that is gone. A cited
    artifact that can be rebuilt from the surviving records is not a lost judgement, and a run citation is
    resolved against the run's own location rather than against the reports dir (issue #49).
    """
    report_path = Path(report_path)
    repo_root = Path(repo_root)
    missing = [cited for cited in cited_paths(report_path.read_text(encoding="utf-8", errors="replace"),
                                              run_dir)
               if not (citation_root(cited, repo_root, run_dir) / cited).exists()
               and not reconstructible_inputs(cited, citation_root(cited, repo_root, run_dir), run_dir)]
    if not missing:
        return None
    return (f"cited records cannot be read back — {report_path.name}: " + "; ".join(missing)
            + " (issue #49)")


def cites_run(cited: str, run_dir: Path) -> bool:
    """Whether a cited path is this run dir, compared as path components rather than as text.

    A report cites a run dir the way it was written, which is the path under `runs/` rather than the
    absolute path on the machine that ran it, so both spellings are matched. The comparison is by
    components from the run layout's name, not by a fixed depth: `runs/Qwen/Qwen3.8-27B/expanded-pool-seed0`
    has three components under `runs`, and `runs/m/arms-ours-seed0-a40_kl07` is not a citation of
    `runs/m/arms-ours-seed0`. A text search would read it as one, blocking a run that no report reads. The
    layout name is the one the run dir holds, so a sweep that writes under another `--runs-root` is matched
    by the name its own summary records (issue #49).
    """
    parts = PurePosixPath(cited).parts
    run_parts = Path(run_dir).parts
    if parts == run_parts:
        return True
    if not parts:
        return False
    n = len(parts)
    # The citation is the run path as it was recorded: the same components read from the run root, which is
    # where the run dir's own path starts on the machine that ran it. A model id can hold a `/`, so the
    # layout is not read at a fixed depth (issue #49).
    if n <= len(run_parts) and tuple(run_parts[-n:]) == parts:
        return True
    # A citation whose first component is a component the run dir's own path holds is the same record read
    # from that root; one that names a root the run dir does not hold (a `reports/` card, or another
    # machine's run root) cannot be aligned, so it is read at the depth the layout assumes (issue #49).
    needle = (run_parts[run_parts.index(parts[0]):] if parts[0] in run_parts
              else run_parts[max(len(run_parts) - 3, 0):])
    return parts == needle or parts[:len(needle)] == needle


ATTEMPT_PREFIX = "attempt-"
ATTEMPT_MARKER = "the attempt that the retention check stopped"


def is_stopped_attempt(report: Path) -> bool:
    """The file a comparison wrote when the guard stopped it, rather than a committed report.

    The numbers such a file carries are the partial result of an aborted attempt, and the attempt itself is
    what a retry regenerates, so it is not the reader the checks protect. Reading it as a committed report
    made the retry of a stopped comparison refuse to rerun the run the attempt itself had written (issue
    #49).
    """
    # The name is read at its start, because a tag can end in the word: a comparison that ran to the end with
    # tag `stopped` writes `cross-stopped.md`, and an attempt written under a suffix would land on the same
    # path as that committed comparison and replace it. The attempt is written under its own prefix, and the
    # writer marks it inside the file — the JSON names the step the guard refused, the markdown says the
    # committed comparison was not replaced — so the marker in the content is what decides (issue #49).
    if not report.name.startswith(ATTEMPT_PREFIX):
        return False
    try:
        text = report.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if report.suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return False
        return bool(isinstance(data, dict) and data.get("stopped"))
    return ATTEMPT_MARKER in text


def citing_files(run_dir: Path, reports_dir: Path) -> list[Path]:
    """The report files that cite this run dir, as paths (issue #79).

    A report that names this run is the reader the protection is read for. The file has to be there to be read,
    so this returns what is on disk in the reports dir the check was given, not what the repo would have held.
    """
    hits = []
    for report in sorted(Path(reports_dir).rglob("*")):
        if not report.is_file() or report.suffix not in (".md", ".json", ".txt"):
            continue
        if is_stopped_attempt(report):
            continue
        if any(cites_run(cited, run_dir) for cited in
               cited_paths(report.read_text(encoding="utf-8", errors="replace"), run_dir)):
            hits.append(report)
    return hits


def cited_by(run_dir: Path, reports_dir: Path) -> list[str]:
    """The report files that cite this run dir, by name (issue #49, issue #79)."""
    return [report.name for report in citing_files(run_dir, reports_dir)]


def protection_basis(run_dir: Path, reports_dir: Path, repo_root: Path | None = None,
                     tracked: set[str] | None = None) -> dict[str, Any]:
    """What the protection was read from, and which case it read (issue #79).

    A report protects a run only while its citation can be read by whoever clears the disk. `reports/` is not repo
    content by default, so a fresh clone holds no reports dir and the check reads nothing. That is a different case
    from a reports dir that exists and cites this run nowhere: the first says the record the protection needs is not
    in this environment, so a clear cannot be judged against it, while the second says this run has no reader. The
    two read the same way when the record does not name them apart.

    A report on disk that the repo does not track protects the run on this machine only. The record names the
    tracked ones apart, because a clone that takes the repo without this machine's disk gets none of them.
    """
    reports_dir = Path(reports_dir)
    files = citing_files(run_dir, reports_dir)
    # The repo is read at the location of the files the check reads, not at the package. An installed ablator
    # answers for the wrong checkout otherwise (issue #79, PR #123 review round 1). It is asked only when a
    # citation has to be read as repo content: a check that found no citation has no tracking to read, and asking
    # git there answers a case the check already decided (issue #79, PR #123 review round 1).
    root = Path(repo_root) if repo_root else (repo_root_for(reports_dir) if files else None)
    paths = [repo_relative(f, root) for f in files]
    if tracked is None:
        tracked = tracked_paths(root, paths) if root else set()
    basis = {"read_from": str(reports_dir),
            "tracking_read_from": str(root) if root else
                                  "no repo could be read at the reports location, so nothing can be called tracked",
            "reports_dir_exists": reports_dir.is_dir(),
            "cited_by": [f.name for f in files],
            "cited_by_tracked": sorted(name for name in paths if name in tracked)}
    if not files:
        basis["reason"] = ("the reports dir is there and cites this run nowhere, so this run has no reader to "
                           "protect (issue #79)" if basis["reports_dir_exists"] else
                           "the reports dir the check reads is not in this environment, so the protection could not "
                           "be read at all (issue #79)")
    elif not tracked:
        # A repo that cannot be read here cannot call a report repo content. The citation is then read as disk
        # content, because that is what the check can see, and the record names which of the two it read
        # (issue #79, PR #123 review round 1).
        basis["reason"] = ("the citing reports are on this machine but nothing shows them as repo content, so they "
                           "protect this machine's disk only (issue #79)")
    return basis


def protection_note(run_dir: Path, reports_dir: Path, repo_root: Path | None = None,
                    tracked: set[str] | None = None) -> str | None:
    """The warning the guard prints when it could not read the protection (issue #79).

    The write is not refused: nothing cites this run, so there is no reader to protect. But a run written where no
    reports dir exists is protected by nothing, and the next clear can take the only copy of the judgement a later
    report would cite. The guard cannot name a report that is not there, so it names the absence.
    """
    basis = protection_basis(run_dir, reports_dir, repo_root, tracked)
    if not basis["reports_dir_exists"]:
        return (f"warning: the reports dir the retention check reads is not there ({basis['read_from']}), so "
                "nothing protects this run from a later clear (issue #79)")
    if basis["cited_by"] and not basis["cited_by_tracked"]:
        return (f"warning: the reports that cite this run ({', '.join(basis['cited_by'])}) are not repo content, "
                "so they protect this machine's disk only (issue #79)")
    return None


def recorded_sections(details: dict[str, Any]) -> list[str]:
    """The measurements this event wrote, named as sections.

    A current event names them. A run evaluated before this patch recorded its numbers without naming the
    sections it computed, so the numbers it carries name them: a refusal rate in the event was written by the
    refusal section. A section the event has no number for is not assumed — that run may never have measured
    it (issue #49).
    """
    named = details.get("sections")
    if named is not None:
        return list(named)
    return sorted({LEGACY_DETAIL_SECTIONS[key] for key in LEGACY_DETAIL_SECTIONS if details.get(key) is not None})


def recorded_measurements_missing(run_dir: Path) -> list[str]:
    """The measurements this run recorded but no longer holds.

    A report that cites the run dir cites the run's record as a whole, so the read is judged against what the
    run said it wrote — the sections its events recorded, the paired audit it saved. A part the run never
    recorded is not assumed: a run that never ran the harness has no per-item log (issue #49).
    """
    manifest = _read_manifest(run_dir) or {}
    missing = []
    for event in (manifest.get("events") or []):
        details = event.get("details") or {}
        for section in recorded_sections(details):
            name = SECTION_FILES.get(section, f"{section}.json")
            if not (run_dir / "eval" / name).exists():
                missing.append(f"eval/{name} recorded by the {event.get('event')} event")
            # The paired section is the judgement read from its rows, so the rows are part of what this
            # section recorded: the metrics file can survive while the audit that produced it is gone (issue
            # #49).
            if section == "paired" and not (run_dir / "eval" / "paired" / "pairs.jsonl").exists():
                missing.append(f"eval/paired/pairs.jsonl recorded by the {event.get('event')} event")
        if event.get("event") == "heal" and details.get("pairs") and \
                not (run_dir / "heal" / "pairs.jsonl").exists():
            missing.append("heal/pairs.jsonl recorded by the heal event")
    # The edit's transplant tensors are read back by every reconstruction, so a record that names the file and a run
    # dir that no longer holds it can no longer be read back (issue #469).
    tensors_file = ((manifest.get("edit") or {}).get("transplant_arm") or {}).get("tensors_file")
    if tensors_file:
        from .edit.checkpoints import resolve_contained_path

        try:
            tensors_path = resolve_contained_path(run_dir, tensors_file, label="transplant_arm.tensors_file")
        except ValueError:
            missing.append(f"{tensors_file} recorded by the edit")
        else:
            if not tensors_path.is_file():
                missing.append(f"{tensors_file} recorded by the edit")
    return missing


def check_readback(run_dir: Path, reports_dir: Path, repo_root: Path | None = None) -> str | None:
    """The sentence a read needs when a record a committed report cites cannot be read back, or None.

    Nothing cited is protected when nothing cites it: a run dir no report reads can be cleared without
    losing a judgement. The check is the report's own citations — not every record kind this module
    names, since a run that never ran the harness has no per-item log and its labels can sit under
    `reports/` — plus the manifest, which is the record that says which arm wrote which number. A cited
    artifact is not on that list when the records it is rebuilt from survived, and a run citation is
    resolved against the run's own location, not against the reports dir (issue #49).
    """
    run_dir = Path(run_dir)
    repo_root = Path(repo_root) if repo_root else Path(reports_dir).parent
    citing = cited_by(run_dir, reports_dir)
    if not citing:
        return None
    # A deleted run dir is the whole record, not one part of it: the reader cannot see which part the report
    # read, so the check names the dir before anything else is read.
    if not run_dir.exists():
        return f"cited record cannot be read back — {run_dir} is gone ({', '.join(citing)} reads it) (issue #49)"
    # The scan reads the committed reports, not the attempt an earlier comparison left behind: an aborted
    # attempt names the files it wrote, and a file it named that the run did not keep cannot make an otherwise
    # readable committed record refuse to render (issue #49).
    gone = []
    for report in sorted(Path(reports_dir).rglob("*")):
        if not report.is_file() or report.suffix not in (".md", ".json", ".txt") or is_stopped_attempt(report):
            continue
        for cited in cited_paths(report.read_text(encoding="utf-8", errors="replace"), run_dir):
            if not cites_run(cited, run_dir):
                continue
            root = citation_root(cited, repo_root, run_dir)
            path = root / cited
            if not path.exists():
                if not reconstructible_inputs(cited, root, run_dir):
                    gone.append(f"{report.name}: {cited}")
                continue
            # A citation that names the run dir names the run's record as a whole, so the reader needs the
            # parts the run wrote: a section its event recorded whose file is gone leaves the card rendered
            # without the measurement the report cites (issue #49).
            if path.is_dir():
                gone += [f"{report.name}: {cited} ({missed})"
                         for missed in recorded_measurements_missing(path)]
    if gone:
        return f"cited record cannot be read back — {'; '.join(gone)} (issue #49)"
    if not (run_dir / "manifest.yaml").exists():
        return f"cited record cannot be read back — {run_dir} holds no manifest (issue #49)"
    return None


def record_estimate(run_dir: Path, reports_dir: Path | None = None, arm: str | None = None,
            tokenizer=None, cost_per_million_tokens: float | None = None,
            prior: dict[str, Any] | None = None, repo_root: Path | None = None) -> dict[str, Any]:
    """The block a run records about its own record: what survives, what a report cites, what it costs.

    The disk part is measured on the disk, not estimated from a model size, and the generation part is
    read from the label records the run kept. Both are reported in the same block so a run's cost can be
    read as the bytes its judgement needs apart from the bytes its weights took. `prior` is the block an
    earlier event of this run recorded, which is what a fully resumed run reads its token part from.
    """
    block = inventory(run_dir, repo_root=repo_root)
    block["arm_rule"] = arm_run_dir(run_dir, arm) if arm else None
    block["generation_cost"] = generation_cost(run_dir, tokenizer, cost_per_million_tokens, prior)
    if reports_dir:
        # The block names the case the protection read, not only its conclusion, so a run in a clone that holds no
        # reports dir is not read as a run that was checked and passed (issue #79).
        block["protection"] = protection_basis(run_dir, reports_dir, repo_root)
        block["readback_check"] = check_readback(run_dir, reports_dir)
    return block


RECORDED_EVENTS = ("edit", "eval", "capability", "heal")


def records_recorded(run_dir: Path) -> list[dict[str, Any]]:
    """The records this run dir already holds, with the name each was written under.

    An edit call that named no arm still wrote the `edit` block a report reads, and an older manifest can
    carry that block with no event for it, so the record is counted whether or not it has a name (issue
    #49, #20). A run dir that holds one of these is not empty: the next call into it replaces it.
    """
    manifest = _read_manifest(run_dir) or {}
    records = [{"event": event.get("event"), "arm": (event.get("details") or {}).get("arm")}
               for event in (manifest.get("events") or []) if event.get("event") in RECORDED_EVENTS]
    if manifest.get("edit") and not any(r["event"] == "edit" for r in records):
        records.append({"event": "edit", "arm": manifest["edit"].get("arm")})
    return records


def changes(existing: Any, value: Any) -> bool:
    """Whether the value a call would write changes what the record already holds.

    A dict is compared on the parts the guard can know before the run — the identity of the set, not the
    items the run computes — so writing the same identity over a record that already names it is not a
    replacement (issue #49).
    """
    if isinstance(existing, dict) and isinstance(value, dict):
        return any(existing.get(k) != v for k, v in value.items())
    return existing != value


def check_overwrite(run_dir: Path, reports_dir: Path, event: str, arm: str | None = None,
                    writes: list[str] | None = None, write_dir: str | None = None,
                    fields: dict[str, Any] | None = None, sections: list[str] | None = None) -> str | None:
    """The sentence a write needs when it would replace a record a committed report cites, or None.

    The check is read before the write, and it is only about what this call replaces. A call that writes
    nothing — a resumed section is read instead of recomputed — is not refused; a call that rewrites a
    record the report reads is. Four shapes are replaced:

    - a manifest block written at a fixed key (`edit`), which the card reads when no arm is named, so a
      second call replaces the record the first one wrote (`step4-gate`, issue #20);
    - a manifest field the call rewrites (`fields`, with the value the call would write). `contrast_set` is
      the record the eval reads its prompt identity from, so a run that lost its direction files still
      holds it (issue #49). An initialized run holds the seed `init_manifest` wrote, which is no extraction
      record yet, so the first extraction into it records the set instead of replacing it: the field is a
      record when this event already wrote one, or when the value this call writes is different. A dict is
      compared on the parts the guard can know before the run — the identity of the set, not the items the
      run computes;
    - a recorded measurement this call recomputes (`sections`, the ones this call computes). The event
      carries the numbers the report read, so a section whose file was reclaimed is still replaced when the
      call recomputes a section the event recorded; a section the event never recorded is being added to the
      record, so nothing the report read is replaced (issue #49);
    - a record file that already exists where this call writes.

    A write into a dir nothing cites is not judged: there is no reader to protect.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    citing = cited_by(run_dir, reports_dir)
    if not citing:
        return None
    manifest = _read_manifest(run_dir) or {}
    replaced = []
    events = [e for e in (manifest.get("events") or []) if e.get("event") == event]
    held = [r for r in records_recorded(run_dir) if r["event"] == event]
    # An empty block is still the block the card reads, so the check is on the key, not on its contents.
    if event in manifest:
        arm_of_block = (manifest.get(event) or {}).get("arm")
        replaced.append(f"the manifest `{event}` block"
                        + (f" written for arm {arm_of_block}" if arm_of_block else
                           " written under no arm name"))
    elif writes and held:
        # The event is the record that carries the numbers the report read. A section file can be reclaimed
        # while the event survives, so recomputing a section an eval event recorded writes a measurement that
        # is not the one the report read. A section no eval event recorded is being added to the record, so
        # nothing the report read is replaced — that is the run completed later with a judge it did not have
        # (issue #49). The history is read across the run's eval events: a fully resumed call records no
        # section, so reading only the last event would let a later recomputation replace an earlier
        # measurement. When the caller names no sections, every write is read as the recorded measurement.
        sections_by_event = [(e.get("details") or {}).get("sections") for e in events]
        # An event that names no sections has unknown coverage: it may have measured a section a later event
        # did not, so a later list cannot be read as the whole record. An event that names an empty list
        # recorded nothing, so the section named now is an addition to the record, not a replacement (issue
        # #49).
        recorded = {s for lst in sections_by_event if lst is not None for s in lst}
        candidates = list(sections) if sections else list(writes or [])
        hits = candidates if any(lst is None for lst in sections_by_event) else [
            c for c in candidates if c in recorded]
        if hits:
            arm_of_record = held[0]["arm"]
            replaced.append(f"the recorded {event} measurement"
                            + (f" written for arm {arm_of_record}" if arm_of_record else
                               " written under no arm name")
                            + f" for section {', '.join(sorted(hits))}")
    recorded = bool(held) or bool(events)
    for field, value in (fields or {}).items():
        existing = manifest.get(field)
        if existing is None:
            continue
        if recorded or (value is not None and changes(existing, value)):
            replaced.append(f"the manifest `{field}` field this run wrote")
    existing = [w for w in (writes or []) if (run_dir / w).exists()]
    if write_dir:
        base = run_dir / write_dir
        existing += [str(f.relative_to(run_dir)) for f in sorted(base.rglob("*"))
                     if f.is_file() and record_part(str(f.relative_to(run_dir)))]
    if existing:
        replaced.append("the record file(s) " + ", ".join(sorted(existing)))
    if not replaced:
        return None
    return (f"would replace a cited record: {', '.join(citing)} reads {'; '.join(replaced)} from this run "
            f"dir, and this call writes them again (issue #49, #20)")


def arm_run_dir(run_dir: Path, arm: str) -> dict[str, Any]:
    """The per-arm rule as it reads against one run dir (issue #49).

    `compare_arms.py --out` exists for the same reason: arms that share a dir cannot be read apart. The
    rule is that the dir holds one arm's decision and its name carries that arm, so the check reports the
    arms the dir holds and whether its name says which one it was written for.
    """
    records = records_recorded(run_dir)
    names = sorted({r["arm"] for r in records if r["arm"]})
    unnamed = sorted({r["event"] for r in records if not r["arm"]})
    return {"rule": "one arm per run dir, and the dir name carries that arm",
            "run_dir": str(run_dir),
            "arms_in_dir": names,
            # A record written under no arm name cannot be read apart from the named one, so it is counted
            # as a second arm's record even when it carries no name (issue #49, #20).
            "records_with_no_arm_name": unnamed,
            "arm_requested": arm,
            "dir_names_the_arm": arm in Path(run_dir).name,
            "holds_more_than_one_arm": len(names) > 1 or (bool(names) and bool(unnamed))}


def generation_cost(run_dir: Path, tokenizer=None, cost_per_million_tokens: float | None = None,
                    prior: dict[str, Any] | None = None) -> dict[str, Any]:
    """The paired generation cost this run wrote, read from the records it kept (issue #49).

    Nothing here is guessed: n is the prompts the run saved, the mean length is the mean of the responses
    it wrote, and the budget that produced them travels with each record (issue #8). Two shapes of record
    are read: the per-arm label jsonl `compare_arms.py --save-responses` writes, and the pair record
    `eval/paired/pairs.jsonl` the eval path writes, which carries both arms' generations in one row. A
    pair record is already a pair, so its measured total is the cost; a single arm's record is doubled to
    its measured mean. A run that kept neither is reported as unmeasured instead of zero. A record whose
    lines do not parse — the half a generation leaves when it is interrupted — is named as malformed rather
    than raising, because this is read after the measurements are done and cannot abort the record the run
    writes (issue #49). A price is attached only when a unit price is given, because the cost of a
    generation is not a property of the run.

    A fully resumed run loads nothing, so no tokenizer is in hand: `prior` is the block the call that
    generated the responses measured, and its token counts are carried record by record. The price is
    applied to the carried measurement with the value given now, so a price added or changed on a resumed
    run still changes the recorded cost (issue #49).
    """
    run_dir = Path(run_dir)
    prior_records = {e.get("record"): e for e in ((prior or {}).get("per_record") or {}).values()}
    records: dict[str, dict[str, Any]] = {}
    budgets: set[int] = set()
    prompt_sets: dict[str, set] = {}

    for path in sorted(run_dir.rglob("*.jsonl")):
        kind = record_part(str(path.relative_to(run_dir)))
        if kind not in ("response_labels", "judge_output"):
            continue
        rows: list[dict] = []
        malformed = 0
        for line in read_lines(path, errors="replace"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # An interrupted generation leaves a truncated last line. The estimate is read after the
                # measurements are done, so a half-written record cannot abort the record this run writes;
                # it is named instead (issue #49).
                malformed += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                malformed += 1
        if not rows:
            if malformed:
                record = str(path.relative_to(run_dir))
                records[record] = {"record": record, "kind": kind, "n_prompts": 0, "arms": {},
                                   "malformed_records": malformed}
                prompt_sets[record] = set()
            continue
        fields = [f for f in ("response", "base", "edited") if f in rows[0]]
        if not fields:
            continue
        prompts = {r.get("prompt") for r in rows}
        # The record is keyed by the path the run wrote, not by the file name. Two generation records can hold
        # the same name in different dirs — the audit `eval` wrote, and the one a resumed call wrote under it —
        # and keying by name keeps only the last, so the prompt count and the paired cost omit the generations
        # the dropped record holds, and that record is not in the block a resumed run carries forward (issue
        # #49).
        entry = {"record": str(path.relative_to(run_dir)), "kind": kind,
                 "n_prompts": len(prompts), "arms": {}}
        if malformed:
            entry["malformed_records"] = malformed
        prompt_sets[entry["record"]] = prompts
        for field in fields:
            arm = path.name.split("__")[0] if field == "response" else field
            lengths = [len(r.get(field) or "") for r in rows]
            arm_entry = {"n_responses": len(rows), "response_chars": sum(lengths),
                         "mean_response_chars": round(sum(lengths) / len(lengths), 4)}
            if tokenizer is not None and callable(getattr(tokenizer, "encode", None)):
                # The saved text is what the run decoded without special tokens, so re-encoding it with the
                # tokenizer's own specials would count tokens the generation never produced (issue #49).
                tokens = [len(tokenizer.encode(r.get(field) or "", add_special_tokens=False)) for r in rows]
                arm_entry["response_tokens"] = sum(tokens)
                arm_entry["mean_response_tokens"] = round(sum(tokens) / len(tokens), 4)
            else:
                # No tokenizer is in hand on a fully resumed run, so the token part is the measurement the
                # earlier call made on this same record, carried by record and by arm (issue #49).
                carried = ((prior_records.get(str(path.relative_to(run_dir)) or "") or {}).get("arms") or {}).get(arm) or {}
                for key in ("response_tokens", "mean_response_tokens"):
                    if carried.get(key) is not None:
                        arm_entry[key] = carried[key]
                        entry["carried_from_prior_estimate"] = True
            entry["arms"][arm] = arm_entry
        for r in rows:
            if r.get("generation_budget") is not None:
                budgets.add(int(r["generation_budget"]))
        # A pair record carries no budget: the conditions the audit generated under are in the metrics file
        # the same dir holds, so the cost is attributed to the settings that produced it (issue #49, #8).
        if kind == "judge_output":
            metrics = path.parent / "metrics.json"
            if metrics.exists():
                try:
                    data = json.loads(metrics.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    data = {}
                budget = (data.get("generation") or {}).get("max_new_tokens")
                if budget is not None:
                    budgets.add(int(budget))
                    entry["generation_budget"] = int(budget)
        records[entry["record"]] = entry

    # The paired cost is read from the pair record itself. A run dir can hold both the paired audit and the
    # per-arm labels `compare_arms.py --save-responses` wrote, and counting the two as one pair charges the
    # label responses to an audit that never generated them (issue #49).
    # A pair record is the source when it holds responses: a `pairs.jsonl` the interrupted audit left with
    # nothing readable in it cannot be read as the run's measurement, and the label records the run kept are
    # the measurement that is (issue #49).
    pair_records = [e for e in records.values() if e["kind"] == "judge_output" and e["arms"]]
    source = pair_records or [e for e in records.values() if e["kind"] == "response_labels" and e["arms"]]
    measured = [a for e in source for a in e["arms"].values()]
    token_measured = [a for a in measured if "mean_response_tokens" in a]
    # The pair is two arms, not two files. One arm can hold a record for each prompt set, so reading the
    # number of files as the number of arms took a run that measured one arm as a whole pair: the paired cost
    # summed the records it held instead of doubling the measured mean, and the price attached to it came out
    # under. Whether both arms are present is read from the arms the records name (issue #49).
    arms_present = {arm for e in source for arm in e["arms"]}
    token_arms = {arm for e in source for arm, a in e["arms"].items() if "mean_response_tokens" in a}
    # `n` is the distinct prompts the source covers: two per-arm label files holding the same prompts are
    # one pair, not two runs of it, so the pair is the measured total when both arms were measured and only
    # a single measured arm is doubled to its measured mean (issue #49).
    prompts = set().union(*(prompt_sets[e["record"]] for e in source)) if source else set()
    n = len(prompts)
    # The mean is read per response, not per record. A run can hold records of unequal size for one arm, and
    # averaging the per-record means gives each record the weight of a response, so a small record is read as
    # if it held as many generations as a large one, and the paired total — with any price attached to it —
    # is overstated or understated (issue #49).
    mean_chars = round(sum(a["response_chars"] for a in measured) / sum(a["n_responses"] for a in measured), 4) \
        if measured else None
    mean_tokens = round(sum(a["response_tokens"] for a in token_measured)
                        / sum(a["n_responses"] for a in token_measured), 4) if token_measured else None
    estimate = {
        "n_prompts": n,
        "arms_recorded": len(arms_present) or None,
        "read_from_pair_record": bool(pair_records),
        "mean_response_chars": mean_chars,
        "mean_response_tokens": mean_tokens,
        "generation_budget": sorted(budgets) if len(budgets) > 1 else (sorted(budgets)[0] if budgets else None),
        # A pair record already holds both arms, so its measured total is the cost; a single arm's record is
        # doubled to its measured mean. With both arms present but one arm's token part not measured, the
        # token total is left unmeasured: doubling the one arm's mean reports a generation the run never made,
        # and on arms of different lengths that is not the pair the run cost (issue #49).
        "paired_response_chars": (sum(a["response_chars"] for a in measured) if len(arms_present) > 1 else
                                  (round(n * 2 * mean_chars, 4) if mean_chars is not None else None)),
        "paired_response_tokens": (sum(a["response_tokens"] for a in token_measured)
                                   if len(arms_present) > 1 and len(token_arms) == len(arms_present)
                                   else (round(n * 2 * mean_tokens, 4)
                                         if len(arms_present) == 1 and mean_tokens is not None else None)),
    }
    if not measured:
        estimate["note"] = ("no generation record was kept in this run dir, so the paired cost cannot be "
                            "read from the run (issue #49)")
    # The price is not part of the measurement, so it is read after the token part is settled: a price given
    # on a resumed run applies to the carried measurement instead of being dropped with the prior block (issue
    # #49).
    if tokenizer is None and prior:
        prior_estimate = (prior.get("estimate") or {})
        for key in ("n_prompts", "mean_response_tokens", "paired_response_tokens"):
            if estimate[key] in (None, 0) and prior_estimate.get(key) is not None:
                estimate[key] = prior_estimate[key]
                estimate["carried_from_prior_estimate"] = True
    if cost_per_million_tokens is not None and estimate["paired_response_tokens"]:
        estimate["cost_estimate"] = round(estimate["paired_response_tokens"] / 1_000_000
                                          * cost_per_million_tokens, 6)
    return {"rule": "the paired generation cost is read from the records the run kept (issue #49)",
            "per_record": records, "estimate": estimate}


def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "manifest.yaml"
    if not path.exists():
        return None
    import yaml

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return None
