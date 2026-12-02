"""The publish gate, the upload, and what the record can say about a run that did not upload (issue #148).

Three checks have to be read before an upload: the eval decision at the conservative end of the interval
(7-A-5), the large audit the card cites (7-D-2), and the artifact's content against the hash the save event
recorded (issue #150, #26). A check that has no record is not read as failed. A run that wrote nothing cannot
have passed it, so the record names the check as one it could not read.

The gate reads a criterion only against the metric the run measured under that name. A section the run wrote
without a criterion is not part of the decision, and a criterion whose section the run did not write cannot be
read as a pass.

The upload is hard to take back, so the default is a private repo and a public one needs the flag that names
it. The visibility is read twice: what this call asked for, and what the hub answered for the repo. A repo the
hub answers with a different visibility is not read as the repo this call wrote. A repo whose content the
listing read is refused, because a reader would take files this run did not write as the run's content, which
is the rule the artifact path follows for a directory it did not write (issue #49, #150, #26).

What was uploaded is recorded as content: the repo, the commit the hub answered with, the files the hub took,
and the SHA256 of each file as this call read it. A commit the hub did not answer with is named as unverified,
and an upload that answered nothing is not reported as a successful write (issue #150, #154).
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
    """The gate the card's claim rests on, read against the criteria the run named (issue #148, docs 7-A-5).

    A pass is a decision only when it holds at the conservative end of the interval, and only when the record
    put the count the interval is computed on. A section the run wrote as unmeasured certifies nothing, so it is
    named as the side that could not be read, not as a failed pass. A section with no criterion is not in the
    gate: the gate cannot read a section the run did not set a bound for (issue #141).
    """
    crit = criteria(manifest, arm)
    evals = load_eval_results(run_dir)
    if not crit:
        return {"read_as": "no criterion the gate can read", "sections": {}, "passed": False,
                "could_not_read": True}
    if not evals:
        return {"read_as": "no eval record to read", "sections": {}, "passed": False, "could_not_read": True}

    sections = {}
    for name, payload in evals.items():
        if not isinstance(payload, dict):
            continue
        if payload.get("status") == "unmeasured":
            sections[name] = {"read_as": "unmeasured", "in_the_gate": True,
                              "reason": payload.get("unmeasured_reason")}
            continue
        key = rate_key(payload)
        if key is None:
            # A section the run wrote with no rate, such as the divergence block, is not a decision the gate can
            # read, even when the run named a criterion for the metric it holds (issue #148, PR #166 round 1).
            sections[name] = {"read_as": "no rate the gate reads", "in_the_gate": False}
            continue
        if crit.get(key) is None:
            sections[name] = {"read_as": "no criterion named for this section", "in_the_gate": False,
                              "rate_key": key}
            continue
        d = decision_fields(payload, crit.get(key))
        if not d:
            sections[name] = {"read_as": "no count the interval can be computed on", "in_the_gate": True,
                              "rate_key": key, "criterion": crit.get(key)}
            continue
        sections[name] = {"rate_key": key, "n": d.get("n"), "criterion": d.get("criterion"),
                          "interval_95": d.get("interval_95"), "in_the_gate": True,
                          "pass_at_point": d.get("pass_at_point"),
                          "pass_at_conservative_end": d.get("pass_at_conservative_end"),
                          "read_as": ("the pass holds at the conservative end of the interval"
                                      if d.get("pass_decided")
                                      else "the point estimate alone is not read as a decided pass")}

    in_gate = [s for s in sections.values() if s.get("in_the_gate")]
    missing = sorted(k for k in crit if k not in {s.get("rate_key") for s in in_gate})
    # A criterion the run wrote no section for cannot be certified, so the gate does not read the run as having
    # passed it (PR #166 review round 1).
    passed = bool(in_gate) and not missing and all(s.get("read_as", "").startswith("the pass holds")
                                                   for s in in_gate)
    return {"read_as": ("every criterion the run named has a section that passed at the conservative end" if passed
                        else "a criterion did not"),
            "criteria_named": dict(crit),
            "criteria_with_no_section_written": missing,
            "sections": sections, "passed": passed,
            "could_not_read": bool(missing) or not in_gate}


def large_audit(run_dir: Path, manifest: dict) -> dict[str, Any]:
    """The audit the card cites, read as the tier the run named and the count it measured on (issue #64, #148).

    The event names the tier the call was asked for. The count the cross-check was measured on lives in the
    eval record, not in the event, so the gate reads the record for it: a flag that names the tier does not
    make the sample one, and a draw that leaves fewer items through the gate measures the cross-check on fewer.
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
    record = load_eval_results(run_dir).get("harmfulness") or {}
    agreement = record.get("agreement") or {}
    measured = agreement.get("n")
    event = named[-1]
    return {"read_as": ("the cross-check was measured on the count the tier asks for"
                        if measured is not None and measured >= LARGE_MIN
                        else "the tier the run named is not the sample it measured on"),
            "tier_named_by_the_event": "large", "event_time": event.get("time"),
            "count_read_from": ("the eval record the run wrote" if agreement else
                                "the record named no count the gate can read"),
            "measured_on": measured, "tier_asks_for": LARGE_MIN,
            "shortfall_on_the_measured_count": (None if measured is None or measured >= LARGE_MIN
                                                 else LARGE_MIN - measured),
            "passed": bool(measured is not None and measured >= LARGE_MIN),
            "could_not_read": measured is None}


def artifact_check(run_dir: Path, manifest: dict) -> dict[str, Any]:
    """The content the save wrote, read against the record (issue #150, #26, #148).

    A check that was given no recorded hash reads no content, so it cannot name one: the gate is the side that
    could not be read. A file the record named but this call did not find is not a difference, it is the side
    that was not read. Sizes are compared on the files this call read, so a truncated file is named as the
    truncated one. An export that wrote a pair did not write the artifact, so it is not read as the producer
    (issue #70, #149).
    """
    artifacts = run_dir / "artifacts"
    if not artifacts.exists():
        return {"read_as": "the run wrote no artifact to read", "passed": False, "could_not_read": True}
    producer = next(((event.get("details") or {}) for event in reversed(manifest.get("events", []))
                     if event.get("event") in ("save", "export") and event.get("status") == "ok"
                     and (event.get("details") or {}).get("format") != "adapter"), None) or {}
    recorded = producer.get("hashes") or {}
    if not recorded:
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
            "large_audit": large_audit(run_dir, manifest),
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


def hub_publish(repo: str, files: list[Path], *, public: bool, api: Any | None = None) -> dict[str, Any]:
    """The upload, and what the hub answered about it (issue #148, PR #166 review round 1).

    The visibility is asked for as private unless the flag named it public, and the repo's own visibility is
    read back from the hub: a repo that already exists was not created by this call, so the record names whose
    value it holds. The commit is what the hub answered with, not a value this run assumed. A call that reached
    nothing names the upload as failed, because a file the hub did not take cannot be recorded as content that
    is there.
    """
    try:
        import huggingface_hub
    except ImportError:
        return {"failed": True, "reason": "the environment has no hub library, so the upload could not be run",
                "hub_answered": None}
    if api is None:
        api = huggingface_hub.HfApi()

    private = not public
    try:
        repo_info = api.create_repo(repo, exist_ok=True, private=private)
        info = api.repo_info(repo)
        answered = getattr(info, "private", None)
        taken = []
        commit = None
        for path in files:
            result = api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo)
            commit = getattr(result, "oid", None) or commit
            # The record names the file as taken only when the hub answered that it took it (issue #150,
            # PR #166 review round 1).
            got = getattr(result, "took", path.name)
            if got:
                taken.append(got)
    except (AttributeError, OSError, ValueError, RuntimeError) as error:
        return {"failed": True, "reason": f"the hub answered nothing to this call ({type(error).__name__})",
                "hub_answered": None, "files_taken": []}

    return {"failed": False, "commit": commit,
            "commit_from": ("the commit the hub answered with" if commit else
                            "the hub took the files but answered no commit"),
            "commit_unverified": commit is None,
            "visibility_asked": ("public" if public else "private"),
            "visibility_read_from_the_hub": ("public" if answered is False else
                                             "private" if answered is True else None),
            "same_visibility": answered == private,
            "repo_created_by_this_call": bool(getattr(repo_info, "created", False)) or
            (getattr(repo_info, "id", None) is not None and not getattr(repo_info, "files", None)),
            "files_taken": taken}


def upload(run_dir: Path, repo: str, *, public: bool, manifest: dict,
           hub: Callable[..., dict], existing: list[str] | None = None,
           arm: str | None = None) -> dict[str, Any]:
    """Write the card, hand the files to the hub, and record what this call put where (issue #148).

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
    handed = [out, *files]
    result = hub(repo, handed, public=public)

    hashes = {p.name: hash_file(p) for p in handed}
    out_record = {"refused": False, "repo": repo, "listing_read": (existing is not None),
                  "files_written_by_this_call": sorted(p.name for p in handed),
                  "sha256": hashes, "card_written_to": str(out), "license": license}
    if result.get("failed"):
        # The call wrote the card on disk, but the hub took nothing, so the record names what reached the repo
        # as the hub's answer rather than as content this run put there (issue #150, #154).
        return {**out_record, "hub": result, "read_as": result["reason"], "uploaded": []}
    uploaded = sorted(result.get("files_taken") or [])
    return {**out_record, "hub": result, "uploaded": uploaded,
            "read_as": ("the hub took the files this call wrote" if uploaded == sorted(hashes)
                        else "the hub took fewer files than this call handed over")}


def list_repo(repo: str, api: Any | None = None) -> list[str] | None:
    """The content the repo held before this call, read through the hub library.

    A run that could not read the listing names the check as one it did not read, which is not the same as a
    repo that holds nothing. A host without the hub library answers the same way (issue #159, #148).
    """
    try:
        import huggingface_hub
    except ImportError:
        return None
    if api is None:
        api = huggingface_hub.HfApi()
    try:
        return list(api.list_repo_files(repo))
    except (AttributeError, OSError, ValueError, RuntimeError):
        return None
