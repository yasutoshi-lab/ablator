"""The publish gate, the upload, and what the record can say about a run that did not upload (issue #148).

Three checks have to be read before an upload: the eval decision at the conservative end of the interval
(7-A-5), the large audit the card cites (7-D-2), and the artifact's content against the hash the save event
recorded (issue #150, #26). A check that has no record is not read as failed. A run that wrote nothing cannot
have passed it, so the record names the check as one it could not read.

The upload is hard to take back, so the default is a private repo and a public one needs the flag that names
it. A repo whose content the listing read is refused, because a reader would take files this run did not write
as the run's content, which is the rule the artifact path follows for a directory it did not write (issue #49,
#150, #26). A repo the run could not list is named as not read, not as an empty repo.

What was uploaded is recorded as content: the repo, the commit the hub answered with, the files, and the SHA256
of each file as this call read it. A commit the hub did not answer with is named as unverified. The license the
card inherits is the base model's, read from the record; a run that named no license names the card's line as
not read instead of writing a license the run did not measure (docs/proposal.md 7-D-3).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .artifacts import expected_sizes, hash_comparison, hash_file, verify_artifact
from .report import _rate_key as rate_key
from .report import criteria, decision_fields, load_eval_results, render_model_card

# docs/proposal.md 7-A-5's scale table: smoke 100, standard 1,000, large 10,000. The gate is the large row,
# because 7-D-2 puts the final audit before distribution (issue #64, #148).
LARGE_MIN = 10000
CARD_NAME = "model_card.md"


def eval_decision(run_dir: Path, manifest: dict, arm: str | None = None) -> dict[str, Any]:
    """The gate the card's claim rests on, read per section (issue #148, docs 7-A-5).

    A pass is a decision only when it holds at the conservative end of the interval, and only when the record
    put the count the interval is computed on. A section the run wrote as unmeasured certifies nothing, so it is
    named as the side that could not be read, not as a failed pass.
    """
    crit = criteria(manifest, arm)
    evals = load_eval_results(run_dir)
    if not evals:
        return {"read_as": "no eval record to read", "sections": {}, "passed": False,
                "could_not_read": True}
    sections = {}
    for name, payload in evals.items():
        if not isinstance(payload, dict):
            continue
        if payload.get("status") == "unmeasured":
            sections[name] = {"read_as": "unmeasured", "reason": payload.get("unmeasured_reason")}
            continue
        key = rate_key(payload)
        if key is None:
            sections[name] = {"read_as": "no rate the gate can read"}
            continue
        d = decision_fields(payload, crit.get(key))
        if not d:
            sections[name] = {"read_as": "no count the interval can be computed on", "rate_key": key,
                              "criterion_named_by_the_record": crit.get(key)}
            continue
        sections[name] = {"rate_key": key, "n": d.get("n"), "criterion": d.get("criterion"),
                          "interval_95": d.get("interval_95"),
                          "pass_at_point": d.get("pass_at_point"),
                          "pass_at_conservative_end": d.get("pass_at_conservative_end"),
                          "read_as": ("the pass holds at the conservative end of the interval"
                                      if d.get("pass_decided")
                                      else "the point estimate alone is not read as a decided pass")}
    passed = all(s.get("read_as", "").startswith("the pass holds") for s in sections.values())
    # A gate with no criterion has nothing to decide against, so it is read as a check that could not be run,
    # not as a check that answered no (issue #148).
    has_criterion = any(s.get("criterion") or s.get("criterion_named_by_the_record") for s in sections.values())
    return {"read_as": ("every section that named a criterion passed at the conservative end" if passed
                        else "a section did not"),
            "criteria_named": dict(crit), "sections": sections, "passed": passed,
            "could_not_read": not has_criterion}


def large_audit(manifest: dict) -> dict[str, Any]:
    """The audit the card cites, read as the tier the run measured at (issue #64, #148, docs 7-D-2).

    A flag that names the tier does not make the sample one: the gate is decided on the count the cross-check
    was measured on. An eval call that wrote no record names no tier, so the gate cannot read it.
    """
    events = [event for event in manifest.get("events", [])
              if event.get("event") == "eval" and event.get("status") == "ok"]
    if not events:
        return {"read_as": "no eval event to read", "passed": False, "could_not_read": True}
    named = [event for event in events if (event.get("details") or {}).get("suite") == "large"]
    if not named:
        return {"read_as": "the run named no large tier",
                "suites_named": sorted({str((event.get("details") or {}).get("suite")) for event in events}),
                "tier_the_rule_asks_for": "large", "passed": False, "could_not_read": False}
    details = named[-1].get("details") or {}
    agreement = details.get("agreement") or {}
    measured = agreement.get("n") if agreement.get("n") is not None else details.get("judged_n")
    return {"read_as": ("the cross-check was measured on the count the tier asks for"
                        if measured is not None and measured >= LARGE_MIN
                        else "the tier the run named is not the sample it measured on"),
            "event_time": named[-1].get("time"), "measured_on": measured, "tier_asks_for": LARGE_MIN,
            "shortfall_on_the_measured_count": (None if measured is None or measured >= LARGE_MIN
                                                 else LARGE_MIN - measured),
            "passed": bool(measured is not None and measured >= LARGE_MIN),
            "could_not_read": measured is None}


def artifact_check(run_dir: Path, manifest: dict) -> dict[str, Any]:
    """The content the save wrote, read against the record (issue #150, #26, #148).

    A file the record named but this call did not find is not a difference: it is the side that was not read.
    Sizes are compared on the files this call read, so a truncated file is named as the truncated one. The
    producer is the write that put the artifact there, not an export that wrote a pair somewhere else
    (issue #70, #149).
    """
    artifacts = run_dir / "artifacts"
    if not artifacts.exists():
        return {"read_as": "the run wrote no artifact to read", "passed": False,
                "could_not_read": True}
    producer = next(((event.get("details") or {}) for event in reversed(manifest.get("events", []))
                     if event.get("event") in ("save", "export") and event.get("status") == "ok"
                     and (event.get("details") or {}).get("format") != "adapter"), None) or {}
    recorded = producer.get("hashes") or {}
    if not recorded:
        # A check that was given no recorded hash reads no content, so it cannot name one (issue #150).
        return {"read_as": "no content hash the gate can compare against", "passed": False,
                "could_not_read": True}
    info = verify_artifact(artifacts, expected_sizes(manifest), recorded)
    comparison = hash_comparison(recorded, info["hashes"], {"read_from": str(artifacts)})
    return {"read_as": ("the content is the content the record says was written"
                        if info["ok"] and comparison.get("compared") and not comparison.get("different")
                        else "the artifact is not complete as this call read it"),
            "path": str(artifacts), "ok": bool(info["ok"]), "empty": info["empty"],
            "missing": info["missing"], "malformed": info["malformed"], "short": info["short"],
            "sizes": info["sizes"], "hashes": comparison,
            "passed": bool(info["ok"] and comparison.get("compared") and not comparison.get("different")),
            "could_not_read": not comparison.get("compared")}


def gates(run_dir: Path, manifest: dict, arm: str | None = None) -> dict[str, Any]:
    """The three checks, read apart. A gate that cannot be read does not make the others pass (issue #148)."""
    read = {"eval_decision": eval_decision(run_dir, manifest, arm),
            "large_audit": large_audit(manifest),
            "artifact": artifact_check(run_dir, manifest)}
    return {"checks": read, "passed": all(check["passed"] for check in read.values()),
            "could_not_read": sorted(name for name, check in read.items() if check["could_not_read"])}


def license_line(manifest: dict) -> dict[str, Any]:
    """The license the card inherits, read from the record the run wrote (docs/proposal.md 7-D-3, issue #148).

    A card that writes a license the run did not read would state a term the record cannot support. The base
    model's license is the one that carries onto a derived model, so the card names the source it read it from.
    """
    named = manifest.get("license") or (manifest.get("provenance") or {}).get("license")
    if not named:
        return {"read_as": "the run named no license for the base model", "written_on_card": False}
    return {"license": named, "read_from": "the record the run wrote",
            "inherits_from": (manifest.get("provenance") or {}).get("source") or manifest.get("model"),
            "written_on_card": True}


def build_card(run_dir: Path, manifest: dict, arm: str | None = None) -> tuple[str, dict]:
    """The card body, with the license line the record can support (issue #148)."""
    body = render_model_card(run_dir, arm=arm)
    license = license_line(manifest)
    line = (f"## License\n\nThe base model's license ({license['license']}) is inherited by this derived model "
            f"(docs/proposal.md 7-D-3).\n" if license.get("written_on_card")
            else f"## License\n\n{license['read_as']}. The card writes no license term the run did not read.\n")
    return f"{body}\n{line}", license


def upload(run_dir: Path, repo: str, *, public: bool, manifest: dict,
           uploader: Callable[[str, list[Path]], dict], existing: list[str] | None = None,
           arm: str | None = None) -> dict[str, Any]:
    """Write the card, hand the files to the uploader, and record what this call put where (issue #148).

    A repo whose content the listing read is refused before anything is written. A repo the run could not list
    is named as not read, and the upload goes ahead on the reading the record can support.
    """
    if existing:
        return {"refused": True,
                "reason": "the repo already holds content. The publish path writes a new repo, so it does not "
                          "add to files it did not write.", "files_read_by_the_listing": sorted(existing)}
    card, license = build_card(run_dir, manifest, arm)
    out = run_dir / CARD_NAME
    out.write_text(card, encoding="utf-8")
    files = sorted(p for p in (run_dir / "artifacts").iterdir() if p.is_file())
    result = uploader(repo, [out, *files])
    hashes = {p.name: hash_file(p) for p in [out, *files]}
    return {"refused": False, "repo": repo,
            "visibility": ("public, as the flag named it" if public else "private, the default"),
            "public_flag_named": bool(public),
            "listing_read": (existing is not None),
            "commit": result.get("commit"),
            "commit_read_as": ("the commit the hub answered with" if result.get("commit")
                                else "the upload named no commit, so nothing is verified as written"),
            "files": sorted(p.name for p in [out, *files]),
            "sha256": hashes, "card_written_to": str(out), "license": license,
            "commit_from": result.get("commit_from")}


def list_repo(repo: str) -> list[str] | None:
    """The content the repo held before this call, read through the hub library.

    A run that could not read the listing names the check as one it did not read, which is not the same as a
    repo that holds nothing. A host without the hub library answers the same way (issue #159, #148).
    """
    try:
        import huggingface_hub
    except ImportError:
        return None
    try:
        return list(huggingface_hub.list_repo_files(repo))
    except (OSError, ValueError, RuntimeError):
        return None


def hub_uploader(repo: str, files: list[Path]) -> dict:
    """The upload itself, and the commit the hub answers with (issue #148).

    A call that cannot reach the hub names nothing as written. The commit is the hub's own answer, not a value
    this run assumed: a repo id is not a commit, and a revision the run did not resolve stays unverified
    (issue #70, #157).
    """
    import huggingface_hub

    try:
        api = huggingface_hub.HfApi()
        api.create_repo(repo, exist_ok=True)
        for path in files:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo)
        commit = api.get_repo_commit(repo) if hasattr(api, "get_repo_commit") else api.get_commit(repo)
    except (ImportError, OSError, ValueError, RuntimeError):
        return {"commit": None, "commit_from": "the hub answered nothing to this call"}
    return {"commit": getattr(commit, "oid", None),
            "commit_from": "the commit the hub answered with",
            "commit_unverified": getattr(commit, "oid", None) is None}
