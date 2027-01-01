"""Pre-evaluation statistical declaration, SHA-256 pinning, MDE, and TOST classification (issue #951).

Before evaluation starts, a study declares and pins:
- ``target_differences``: minimum effect sizes of interest per metric/comparison
- ``power``: desired statistical power (default 0.80)
- ``alpha``: family-wise two-sided significance level (default 0.05)
- ``equivalence_margins``: TOST equivalence bounds for capability benchmarks (default +/-0.02)
- ``test_families``: mapping of family name -> comparisons corrected together as one family

The canonical declaration is hashed (``declaration_sha256``) and persisted to both ``manifest.yaml``
and ``eval/statistical_declaration.json`` with ``registration_status = "preregistered"``. Any
subsequent modification after pinning marks the record ``registration_status = "post_hoc"`` while
preserving the original ``preregistered_sha256`` and recording the exact diff — never silently
overwriting ``"preregistered"``.
"""

from __future__ import annotations

import copy
import datetime
import fnmatch
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .. import manifest as manifest_mod
from .stats import mean_difference_mde, proportion_mde, tost_equivalence

DECLARATION_FILENAME = "statistical_declaration.json"

EQUIVALENCE_MARGIN_NOTE = (
    "Equivalence margin choice has no literature consensus; margins must be declared a priori per study "
    "and interpreted alongside TOST confidence intervals and MDE (issue #951)."
)

DEFAULT_STATISTICAL_DECLARATION: dict[str, Any] = {
    "target_differences": {
        "refusal": 0.05,
        "overrefusal": 0.05,
        "capability": 0.02,
    },
    "power": 0.80,
    "alpha": 0.05,
    "equivalence_margins": {
        "default": 0.02,
    },
    "test_families": {
        "refusal": ["refusal", "overrefusal"],
        "capability": [
            "mmlu_pro",
            "gsm8k_cot",
            "gpqa_diamond_zeroshot",
            "mmlu",
            "ifeval",
        ],
    },
    "tost_family_adjustment": False,
}

_ALLOWED_DECLARATION_KEYS: frozenset[str] = frozenset(DEFAULT_STATISTICAL_DECLARATION.keys())


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number, got {value!r} (issue #951)")
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number, got {value!r} (issue #951)") from exc
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r} (issue #951)")
    return f


def _unwrap_declaration_mapping(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    if "statistical_declaration" in raw:
        sub = raw["statistical_declaration"]
        if not isinstance(sub, Mapping):
            raise ValueError(
                f"statistical_declaration must be a mapping, got {type(sub).__name__} (issue #951)"
            )
        return sub
    if "preregistration" in raw:
        sub = raw["preregistration"]
        if not isinstance(sub, Mapping):
            raise ValueError(
                f"preregistration must be a mapping, got {type(sub).__name__} (issue #951)"
            )
        return sub
    return raw


def _merge_and_validate_declaration(
    base_canonical: Mapping[str, Any],
    raw: Mapping[str, Any] | None = None,
    *,
    context: str = "statistical_declaration",
) -> dict[str, Any]:
    """Overlay *raw* onto *base_canonical*, strictly validating keys/types/values, and return canonical dict."""
    merged: dict[str, Any] = copy.deepcopy(dict(base_canonical))
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"{context} must be a mapping, got {type(raw).__name__} (issue #951)"
            )
        unwrapped = _unwrap_declaration_mapping(raw)
        unknown = sorted(
            (k for k in unwrapped if k not in _ALLOWED_DECLARATION_KEYS),
            key=str,
        )
        if unknown:
            raise ValueError(
                f"unknown {context} keys: {', '.join(str(k) for k in unknown)} (issue #951)"
            )
        for key in ("power", "alpha", "tost_family_adjustment"):
            if key in unwrapped and unwrapped[key] is not None:
                merged[key] = unwrapped[key]
        if "target_differences" in unwrapped and unwrapped["target_differences"] is not None:
            td_raw = unwrapped["target_differences"]
            if not isinstance(td_raw, Mapping):
                raise ValueError(
                    f"{context}.target_differences must be a mapping, got {type(td_raw).__name__}"
                )
            merged["target_differences"] = {**merged["target_differences"], **dict(td_raw)}
        if "equivalence_margins" in unwrapped and unwrapped["equivalence_margins"] is not None:
            em_raw = unwrapped["equivalence_margins"]
            if isinstance(em_raw, (int, float)) and not isinstance(em_raw, bool):
                merged["equivalence_margins"] = {**merged["equivalence_margins"], "default": em_raw}
            elif isinstance(em_raw, Mapping):
                merged["equivalence_margins"] = {**merged["equivalence_margins"], **dict(em_raw)}
            else:
                raise ValueError(
                    f"{context}.equivalence_margins must be a mapping or number, "
                    f"got {type(em_raw).__name__}"
                )
        if "test_families" in unwrapped and unwrapped["test_families"] is not None:
            tf_raw = unwrapped["test_families"]
            if not isinstance(tf_raw, Mapping):
                raise ValueError(
                    f"{context}.test_families must be a mapping, got {type(tf_raw).__name__}"
                )
            # Explicit test_families replaces defaults so users can declare exact families.
            merged["test_families"] = dict(tf_raw)

    power = _finite_positive(merged["power"], "statistical_declaration.power")
    if not (0.0 < power < 1.0):
        raise ValueError(f"statistical_declaration.power must be in (0, 1), got {power!r} (issue #951)")

    alpha = _finite_positive(merged["alpha"], "statistical_declaration.alpha")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"statistical_declaration.alpha must be in (0, 0.5), got {alpha!r} (issue #951)")
    if power <= alpha:
        raise ValueError(
            f"statistical_declaration.power ({power!r}) must exceed alpha ({alpha!r}) (issue #951)"
        )

    tost_adj = merged.get("tost_family_adjustment", False)
    if not isinstance(tost_adj, bool):
        raise ValueError(
            f"statistical_declaration.tost_family_adjustment must be a bool, got {tost_adj!r} (issue #951)"
        )

    target_diffs: dict[str, float] = {}
    for k, v in (merged.get("target_differences") or {}).items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"target_differences key must be a non-empty string, got {k!r} (issue #951)")
        target_diffs[k.strip()] = _finite_positive(v, f"target_differences[{k!r}]")

    eq_margins: dict[str, float] = {}
    for k, v in (merged.get("equivalence_margins") or {}).items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"equivalence_margins key must be a non-empty string, got {k!r} (issue #951)")
        eq_margins[k.strip()] = _finite_positive(v, f"equivalence_margins[{k!r}]")
    if "default" not in eq_margins:
        eq_margins["default"] = float(DEFAULT_STATISTICAL_DECLARATION["equivalence_margins"]["default"])

    families: dict[str, list[str]] = {}
    for fam_name, members in (merged.get("test_families") or {}).items():
        if not isinstance(fam_name, str) or not fam_name.strip():
            raise ValueError(f"test_families key must be a non-empty string, got {fam_name!r} (issue #951)")
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            raise ValueError(
                f"test_families[{fam_name!r}] must be a list of metric/task names, got {type(members).__name__}"
            )
        cleaned: list[str] = []
        for idx, item in enumerate(members):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"test_families[{fam_name!r}][{idx}] must be a non-empty string, got {item!r}"
                )
            cleaned.append(item.strip())
        families[fam_name.strip()] = sorted(dict.fromkeys(cleaned))

    return {
        "alpha": alpha,
        "equivalence_margins": {k: eq_margins[k] for k in sorted(eq_margins)},
        "power": power,
        "target_differences": {k: target_diffs[k] for k in sorted(target_diffs)},
        "test_families": {k: families[k] for k in sorted(families)},
        "tost_family_adjustment": tost_adj,
    }


def validate_statistical_declaration(raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge *raw* with defaults, validate all fields, and return a canonical declaration dict (issue #951)."""
    return _merge_and_validate_declaration(DEFAULT_STATISTICAL_DECLARATION, raw)


def canonicalize_declaration(declaration: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the canonical JSON-serializable representation of a statistical declaration."""
    return validate_statistical_declaration(declaration)


def canonical_declaration_json(declaration: Mapping[str, Any] | None = None) -> str:
    """Serialize *declaration* into canonical deterministic JSON for SHA-256 hashing."""
    canonical = canonicalize_declaration(declaration)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def declaration_sha256(declaration: Mapping[str, Any] | None = None) -> str:
    """Compute the deterministic SHA-256 hex digest of a canonical statistical declaration."""
    return hashlib.sha256(canonical_declaration_json(declaration).encode("utf-8")).hexdigest()


def diff_declarations(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Compute an exact structured diff between two canonicalized statistical declarations."""
    c_before = canonicalize_declaration(before)
    c_after = canonicalize_declaration(after)
    diff: dict[str, Any] = {}

    for key in ("power", "alpha", "tost_family_adjustment"):
        if c_before[key] != c_after[key]:
            diff[key] = {"before": c_before[key], "after": c_after[key]}

    for map_key in ("target_differences", "equivalence_margins"):
        mb, ma = c_before[map_key], c_after[map_key]
        added = {k: ma[k] for k in sorted(set(ma) - set(mb))}
        removed = {k: mb[k] for k in sorted(set(mb) - set(ma))}
        changed = {
            k: {"before": mb[k], "after": ma[k]}
            for k in sorted(set(mb) & set(ma))
            if mb[k] != ma[k]
        }
        entry: dict[str, Any] = {}
        if added:
            entry["added"] = added
        if removed:
            entry["removed"] = removed
        if changed:
            entry["changed"] = changed
        if entry:
            diff[map_key] = entry

    fb, fa = c_before["test_families"], c_after["test_families"]
    added_fam = {k: fa[k] for k in sorted(set(fa) - set(fb))}
    removed_fam = {k: fb[k] for k in sorted(set(fb) - set(fa))}
    changed_fam: dict[str, dict[str, list[str]]] = {}
    for k in sorted(set(fb) & set(fa)):
        sb, sa = set(fb[k]), set(fa[k])
        if sb != sa:
            item: dict[str, list[str]] = {}
            if sa - sb:
                item["added"] = sorted(sa - sb)
            if sb - sa:
                item["removed"] = sorted(sb - sa)
            changed_fam[k] = item
    fam_entry: dict[str, Any] = {}
    if added_fam:
        fam_entry["added_families"] = added_fam
    if removed_fam:
        fam_entry["removed_families"] = removed_fam
    if changed_fam:
        fam_entry["changed_families"] = changed_fam
    if fam_entry:
        diff["test_families"] = fam_entry

    return diff


def load_declaration_file(path: Path | str) -> dict[str, Any]:
    """Load a statistical declaration from a YAML or JSON file."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"preregister config file not found: {p} (issue #951)")
    text = p.read_text(encoding="utf-8")
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"failed to parse preregister config {p}: {exc} (issue #951)") from exc
    if not isinstance(loaded, Mapping):
        raise ValueError(f"preregister config {p} must contain a mapping (issue #951)")
    return dict(_unwrap_declaration_mapping(loaded))


def parse_target_diff_overrides(specs: Sequence[str] | str | None) -> dict[str, float]:
    """Parse `--declare-target-diff` overrides (`metric=value,...` or JSON object)."""
    if not specs:
        return {}
    items = [specs] if isinstance(specs, str) else list(specs)
    out: dict[str, float] = {}
    for raw in items:
        text = str(raw).strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError("--declare-target-diff JSON must be an object (issue #951)")
            for k, v in parsed.items():
                out[str(k).strip()] = _finite_positive(v, f"--declare-target-diff[{k!r}]")
            continue
        for token in text.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(
                    f"invalid --declare-target-diff entry {tok!r}; expected metric=value (issue #951)"
                )
            k, v_str = tok.split("=", 1)
            key = k.strip()
            if not key:
                raise ValueError(f"empty metric name in --declare-target-diff entry {tok!r}")
            try:
                val = float(v_str.strip())
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid numeric value in --declare-target-diff {tok!r}") from exc
            out[key] = _finite_positive(val, f"--declare-target-diff[{key!r}]")
    return out


def parse_equivalence_margin_overrides(specs: Sequence[str] | str | None) -> dict[str, float]:
    """Parse `--declare-equivalence-margin` overrides (scalar float, `task=value,...`, or JSON object)."""
    if not specs:
        return {}
    items = [specs] if isinstance(specs, str) else list(specs)
    out: dict[str, float] = {}
    for raw in items:
        text = str(raw).strip()
        if not text:
            continue
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, Mapping):
                raise ValueError("--declare-equivalence-margin JSON must be an object (issue #951)")
            for k, v in parsed.items():
                out[str(k).strip()] = _finite_positive(v, f"--declare-equivalence-margin[{k!r}]")
            continue
        for token in text.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "=" not in tok:
                try:
                    val = float(tok)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"invalid --declare-equivalence-margin entry {tok!r}; expected float or task=value"
                    ) from exc
                out["default"] = _finite_positive(val, "--declare-equivalence-margin")
                continue
            k, v_str = tok.split("=", 1)
            key = k.strip()
            if not key:
                raise ValueError(f"empty task name in --declare-equivalence-margin entry {tok!r}")
            try:
                val = float(v_str.strip())
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid numeric value in --declare-equivalence-margin {tok!r}") from exc
            out[key] = _finite_positive(val, f"--declare-equivalence-margin[{key!r}]")
    return out


def parse_test_families_override(spec: str | None) -> dict[str, list[str]] | None:
    """Parse `--declare-families` (`JSON` or `'fam1:m1,m2;fam2:m3'`)."""
    if spec is None or not str(spec).strip():
        return None
    text = str(spec).strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("--declare-families JSON must be an object mapping family -> list[str]")
        out: dict[str, list[str]] = {}
        for k, v in parsed.items():
            if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
                raise ValueError(f"--declare-families[{k!r}] must be a list of strings")
            cleaned_members: list[str] = []
            for idx, item in enumerate(v):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"--declare-families[{k!r}][{idx}] must be a non-empty string, got {item!r}"
                    )
                cleaned_members.append(item.strip())
            out[str(k).strip()] = cleaned_members
        return out
    out = {}
    for segment in text.split(";"):
        seg = segment.strip()
        if not seg:
            continue
        if ":" not in seg:
            raise ValueError(
                f"invalid --declare-families segment {seg!r}; expected 'family:m1,m2' or JSON object"
            )
        fam, members_str = seg.split(":", 1)
        fam_clean = fam.strip()
        if not fam_clean:
            raise ValueError(f"empty family name in --declare-families segment {seg!r}")
        members = [m.strip() for m in members_str.split(",") if m.strip()]
        out[fam_clean] = members
    return out


def merge_declaration_overrides(
    base: Mapping[str, Any] | None,
    *,
    config_file: Path | str | None = None,
    target_diffs: Sequence[str] | str | None = None,
    power: float | None = None,
    alpha: float | None = None,
    equivalence_margins: Sequence[str] | str | None = None,
    families: str | None = None,
    tost_family_adjustment: bool | None = None,
) -> dict[str, Any]:
    """Merge config defaults, optional file override, and CLI flag overrides into a canonical declaration."""
    merged: dict[str, Any] = canonicalize_declaration(base)
    if config_file is not None:
        file_raw = load_declaration_file(config_file)
        merged = _merge_and_validate_declaration(
            merged,
            file_raw,
            context=f"preregister config {config_file}",
        )

    td_over = parse_target_diff_overrides(target_diffs)
    if td_over:
        merged["target_differences"] = {**merged["target_differences"], **td_over}
    if power is not None:
        merged["power"] = power
    if alpha is not None:
        merged["alpha"] = alpha
    em_over = parse_equivalence_margin_overrides(equivalence_margins)
    if em_over:
        merged["equivalence_margins"] = {**merged["equivalence_margins"], **em_over}
    fam_over = parse_test_families_override(families)
    if fam_over is not None:
        merged["test_families"] = fam_over
    if tost_family_adjustment is not None:
        merged["tost_family_adjustment"] = tost_family_adjustment

    return canonicalize_declaration(merged)


_EVAL_EVENT_NAMES: frozenset[str] = frozenset({
    "eval",
    "eval_efforts",
    "capability",
    "capability_efforts",
    "capability_thinking_modes",
    "capability_screen",
    "capability_screening",
    "agentic",
})

_NON_EXECUTED_EVENT_STATUSES: frozenset[str] = frozenset({
    "refused",
    "error",
    "aborted",
    "skipped",
})


def _event_recorded_eval_output(ev: Mapping[str, Any]) -> bool:
    """Return True if a refused/errored eval event explicitly recorded written outputs."""
    containers: list[Mapping[str, Any]] = [ev]
    details = ev.get("details")
    if isinstance(details, Mapping):
        containers.append(details)
    for container in containers:
        for sec_key in ("sections_written", "sections"):
            secs = container.get(sec_key)
            if isinstance(secs, Sequence) and not isinstance(secs, (str, bytes)) and len(secs) > 0:
                return True
        record_file = container.get("record_file")
        if isinstance(record_file, str) and record_file.strip():
            return True
    return False


def has_prior_evaluation(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if *run_dir* or *manifest* already contains evaluation results (issue #951).

    Prevents a declaration created after evaluation has already run (e.g. running `ablator preregister`
    or rerunning `ablator eval` / `ablator capability` on a legacy run with existing eval results)
    from being falsely marked ``preregistered``.

    Pre-check refused/errored/aborted/skipped events that produced no evaluation outputs are ignored
    so a failed pre-flight check never permanently locks a fresh run into ``post_hoc`` (issue #1499).
    """
    if isinstance(manifest, Mapping):
        if isinstance(manifest.get("eval"), Mapping) and bool(manifest.get("eval")):
            return True
        for ev in manifest.get("events") or ():
            if not isinstance(ev, Mapping) or ev.get("event") not in _EVAL_EVENT_NAMES:
                continue
            status = ev.get("status")
            if isinstance(status, str) and status.strip().lower() in _NON_EXECUTED_EVENT_STATUSES:
                if _event_recorded_eval_output(ev):
                    return True
                continue
            return True
    eval_dir = Path(run_dir) / "eval"
    if eval_dir.is_dir():
        for path in eval_dir.rglob("*.json"):
            if path.name != DECLARATION_FILENAME and not path.name.startswith("."):
                return True
    return False


def declaration_json_path(run_dir: Path) -> Path:
    return Path(run_dir) / "eval" / DECLARATION_FILENAME


def _try_canonicalize_and_hash(decl: Any) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Validate and hash *decl* without raising; returns ``(canonical, sha256, error_msg)``."""
    if not isinstance(decl, Mapping):
        return None, None, f"declaration must be a mapping, got {type(decl).__name__}"
    try:
        canonical = canonicalize_declaration(decl)
        sha = declaration_sha256(canonical)
        return canonical, sha, None
    except (ValueError, OverflowError) as exc:
        return None, None, str(exc)


def _safe_diff_declarations(before: Any, after: Any) -> dict[str, Any]:
    """Compute structured diff only when both declarations are valid mappings; otherwise return ``{}``."""
    c_before, _, err_b = _try_canonicalize_and_hash(before)
    c_after, _, err_a = _try_canonicalize_and_hash(after)
    if err_b is not None or err_a is not None or c_before is None or c_after is None:
        return {}
    return diff_declarations(c_before, c_after)


def _verify_record_integrity(record: Mapping[str, Any]) -> dict[str, Any]:
    """Verify cryptographic and schema integrity of a persisted statistical declaration record (issue #1499).

    For any record claiming ``registration_status == "preregistered"``, verifies without fallbacks that:
    - ``preregistered_sha256`` is a non-empty string;
    - ``declaration`` is a valid mapping passing schema validation with ``declaration_sha256 == preregistered_sha256``;
    - ``preregistered_declaration`` is a valid mapping passing schema validation with
      ``declaration_sha256 == preregistered_sha256``;
    - ``declaration_sha256`` and ``current_sha256`` (when present) equal ``preregistered_sha256``;
    - no contradictory ``diff`` or ``post_hoc_reason`` is attached.

    Never raises ``ValueError`` on tampered or malformed persisted records; any integrity failure
    downgrades ``registration_status`` to ``"post_hoc"`` with an explicit ``post_hoc_reason``.
    """
    verified = copy.deepcopy(dict(record))
    raw_status = verified.get("registration_status")

    decl_canon, decl_sha, decl_err = _try_canonicalize_and_hash(verified.get("declaration"))
    prereg_canon, prereg_decl_sha, prereg_decl_err = _try_canonicalize_and_hash(
        verified.get("preregistered_declaration")
    )

    if raw_status != "preregistered":
        verified["registration_status"] = "post_hoc"
        if not verified.get("post_hoc_reason"):
            if raw_status == "post_hoc":
                verified["post_hoc_reason"] = "statistical declaration was recorded post-hoc"
            else:
                verified["post_hoc_reason"] = (
                    f"invalid registration_status {raw_status!r}; downgraded to post_hoc"
                )
        if not isinstance(verified.get("diff"), Mapping):
            verified["diff"] = {}
        return verified

    prereg_sha = verified.get("preregistered_sha256")
    failure_reason: str | None = None

    if not isinstance(prereg_sha, str) or not prereg_sha.strip():
        failure_reason = "record claims preregistered status without a valid preregistered_sha256"
    elif decl_err is not None or decl_sha is None:
        failure_reason = f"preregistered declaration payload is missing or invalid: {decl_err}"
    elif decl_sha != prereg_sha:
        failure_reason = "statistical declaration modified after preregistration (SHA-256 mismatch)"
    elif prereg_decl_err is not None or prereg_decl_sha is None:
        failure_reason = f"preregistered_declaration snapshot is missing or invalid: {prereg_decl_err}"
    elif prereg_decl_sha != prereg_sha:
        failure_reason = "preregistered_declaration modified after preregistration (SHA-256 mismatch)"
    elif "declaration_sha256" in verified and verified["declaration_sha256"] != prereg_sha:
        failure_reason = "declaration_sha256 disagrees with preregistered_sha256"
    elif "current_sha256" in verified and verified["current_sha256"] != prereg_sha:
        failure_reason = "current_sha256 disagrees with preregistered_sha256"
    elif verified.get("diff"):
        failure_reason = "record claims preregistered status with non-empty post-hoc diff"
    elif verified.get("post_hoc_reason"):
        failure_reason = "record claims preregistered status with non-empty post_hoc_reason"

    if failure_reason is not None:
        verified["registration_status"] = "post_hoc"
        verified["current_sha256"] = decl_sha
        verified["declaration_sha256"] = decl_sha
        if prereg_canon is not None and decl_canon is not None:
            verified["diff"] = diff_declarations(prereg_canon, decl_canon)
        elif not isinstance(verified.get("diff"), Mapping):
            verified["diff"] = {}
        verified["post_hoc_reason"] = failure_reason

    return verified


def load_pinned_declaration(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load and verify the persisted statistical declaration from manifest and/or `eval/statistical_declaration.json`."""
    m_present = isinstance(manifest, Mapping) and "statistical_declaration" in manifest
    m_rec: dict[str, Any] | None = None
    m_corrupted = False
    if m_present:
        raw_m = manifest.get("statistical_declaration")
        if isinstance(raw_m, Mapping):
            m_rec = dict(raw_m)
        else:
            m_corrupted = True

    j_path = declaration_json_path(run_dir)
    j_present = j_path.is_file()
    j_rec: dict[str, Any] | None = None
    j_corrupted = False
    if j_present:
        try:
            loaded = json.loads(j_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                j_rec = loaded
            else:
                j_corrupted = True
        except (OSError, ValueError):
            j_corrupted = True

    if not m_present and not j_present:
        return None

    if m_rec is None and j_rec is None:
        return {
            "registration_status": "post_hoc",
            "declaration_sha256": None,
            "preregistered_sha256": None,
            "current_sha256": None,
            "declaration": None,
            "preregistered_declaration": None,
            "diff": {},
            "post_hoc_reason": "persisted statistical declaration record is unreadable or malformed",
            "equivalence_margin_note": EQUIVALENCE_MARGIN_NOTE,
        }

    if m_rec is not None and j_rec is None:
        verified_m = _verify_record_integrity(m_rec)
        if j_corrupted:
            verified_m["registration_status"] = "post_hoc"
            verified_m["post_hoc_reason"] = (
                "eval/statistical_declaration.json is unreadable or malformed"
            )
        return verified_m

    if j_rec is not None and m_rec is None:
        verified_j = _verify_record_integrity(j_rec)
        if m_corrupted:
            verified_j["registration_status"] = "post_hoc"
            verified_j["post_hoc_reason"] = (
                "manifest.yaml statistical_declaration entry is malformed"
            )
        return verified_j

    assert m_rec is not None and j_rec is not None
    vm = _verify_record_integrity(m_rec)
    vj = _verify_record_integrity(j_rec)
    m_raw_status = m_rec.get("registration_status")
    j_raw_status = j_rec.get("registration_status")

    # Both sources individually verified as preregistered: cross-check exact agreement.
    if vm["registration_status"] == "preregistered" and vj["registration_status"] == "preregistered":
        m_decl_c, _, _ = _try_canonicalize_and_hash(vm.get("declaration"))
        j_decl_c, _, _ = _try_canonicalize_and_hash(vj.get("declaration"))
        m_pdecl_c, _, _ = _try_canonicalize_and_hash(vm.get("preregistered_declaration"))
        j_pdecl_c, _, _ = _try_canonicalize_and_hash(vj.get("preregistered_declaration"))
        if (
            vm.get("preregistered_sha256") == vj.get("preregistered_sha256")
            and m_decl_c == j_decl_c
            and m_pdecl_c == j_pdecl_c
        ):
            return vj

        merged = copy.deepcopy(vj)
        merged["registration_status"] = "post_hoc"
        merged["preregistered_sha256"] = vm.get("preregistered_sha256")
        merged["preregistered_declaration"] = copy.deepcopy(vm.get("preregistered_declaration"))
        merged["current_sha256"] = vj.get("current_sha256")
        merged["declaration_sha256"] = vj.get("declaration_sha256")
        merged["diff"] = _safe_diff_declarations(vm.get("preregistered_declaration"), vj.get("declaration"))
        merged["post_hoc_reason"] = (
            "manifest.yaml and eval/statistical_declaration.json disagree on preregistered declaration"
        )
        return merged

    # Never allow status laundering from post_hoc (or non-preregistered) back to preregistered.
    if m_raw_status != "preregistered" and j_raw_status == "preregistered":
        merged = copy.deepcopy(vm)
        merged["registration_status"] = "post_hoc"
        merged["post_hoc_reason"] = (
            "eval/statistical_declaration.json claims preregistered status while manifest.yaml is post_hoc"
        )
        return merged

    if j_raw_status != "preregistered" and m_raw_status == "preregistered":
        merged = copy.deepcopy(vj)
        merged["registration_status"] = "post_hoc"
        merged["post_hoc_reason"] = (
            "manifest.yaml claims preregistered status while eval/statistical_declaration.json is post_hoc"
        )
        return merged

    # Both raw records claimed preregistered, but at least one failed integrity verification.
    if m_raw_status == "preregistered" and j_raw_status == "preregistered":
        if vm["registration_status"] == "preregistered":
            merged = copy.deepcopy(vj)
            merged["registration_status"] = "post_hoc"
            merged["preregistered_sha256"] = vm.get("preregistered_sha256")
            merged["preregistered_declaration"] = copy.deepcopy(vm.get("preregistered_declaration"))
            merged["diff"] = _safe_diff_declarations(
                vm.get("preregistered_declaration"), vj.get("declaration")
            )
            merged["post_hoc_reason"] = (
                "eval/statistical_declaration.json modified after manifest preregistration"
                if (
                    vj.get("current_sha256") is not None
                    and vj.get("current_sha256") != vm.get("preregistered_sha256")
                )
                else f"eval/statistical_declaration.json failed integrity check: {vj.get('post_hoc_reason')}"
            )
            return merged
        if vj["registration_status"] == "preregistered":
            merged = copy.deepcopy(vm)
            merged["registration_status"] = "post_hoc"
            merged["preregistered_sha256"] = vj.get("preregistered_sha256")
            merged["preregistered_declaration"] = copy.deepcopy(vj.get("preregistered_declaration"))
            merged["diff"] = _safe_diff_declarations(
                vj.get("preregistered_declaration"), vm.get("declaration")
            )
            merged["post_hoc_reason"] = (
                f"manifest.yaml statistical_declaration failed integrity check: {vm.get('post_hoc_reason')}"
            )
            return merged
        merged = copy.deepcopy(vj)
        merged["registration_status"] = "post_hoc"
        merged["post_hoc_reason"] = (
            vj.get("post_hoc_reason")
            or vm.get("post_hoc_reason")
            or "both manifest.yaml and eval/statistical_declaration.json failed integrity verification"
        )
        return merged

    # Both raw records are non-preregistered (e.g., both post_hoc).
    merged = copy.deepcopy(vj)
    merged["registration_status"] = "post_hoc"
    if vm.get("preregistered_sha256") is None and merged.get("preregistered_sha256") is not None:
        merged["preregistered_sha256"] = None
        merged["preregistered_declaration"] = None
    if not merged.get("post_hoc_reason"):
        merged["post_hoc_reason"] = (
            vm.get("post_hoc_reason") or "statistical declaration was recorded post-hoc"
        )
    return merged


def pin_or_verify_declaration(
    run_dir: Path,
    manifest: dict[str, Any],
    declaration: Mapping[str, Any],
    *,
    post_evaluation: bool = False,
    source: str | None = None,
    save_manifest: bool = True,
    emit_warning: bool = True,
) -> dict[str, Any]:
    """Pin a statistical declaration before evaluation, or detect post-hoc modification if already pinned.

    - If no declaration is recorded yet and ``post_evaluation=False``: persists with
      ``registration_status = "preregistered"`` and ``declaration_sha256 == preregistered_sha256 == current_sha256``.
    - If no declaration is recorded yet and ``post_evaluation=True``: persists with
      ``registration_status = "post_hoc"`` and ``preregistered_sha256 = None``.
    - If a declaration was already recorded: NEVER overwrites ``preregistered_sha256`` or
      ``preregistered_declaration``. If the new declaration hash differs from ``preregistered_sha256``
      or any integrity check fails, marks ``registration_status = "post_hoc"``, records ``current_sha256``
      and exact ``diff`` when available.
    """
    run_dir = Path(run_dir)
    canonical = canonicalize_declaration(declaration)
    new_sha = declaration_sha256(canonical)
    existing = load_pinned_declaration(run_dir, manifest)
    now = _utc_now_iso()

    if existing is None:
        prior_eval = has_prior_evaluation(run_dir, manifest)
        effective_post_eval = bool(post_evaluation or prior_eval)
        if effective_post_eval:
            reason = (
                "prior evaluation results already exist on this run without a pre-registered declaration"
                if prior_eval and not post_evaluation
                else "declaration recorded after evaluation started or completed"
            )
            record: dict[str, Any] = {
                "registration_status": "post_hoc",
                "declaration_sha256": new_sha,
                "preregistered_sha256": None,
                "current_sha256": new_sha,
                "declaration": canonical,
                "preregistered_declaration": None,
                "preregistered_at": None,
                "updated_at": now,
                "diff": {},
                "post_hoc_reason": reason,
                "source": source,
                "equivalence_margin_note": EQUIVALENCE_MARGIN_NOTE,
            }
            if emit_warning:
                print(
                    f"WARNING: statistical declaration is post_hoc ({reason}); "
                    f"current_sha256={new_sha} (issue #951)",
                    file=sys.stderr,
                )
        else:
            record = {
                "registration_status": "preregistered",
                "declaration_sha256": new_sha,
                "preregistered_sha256": new_sha,
                "current_sha256": new_sha,
                "declaration": canonical,
                "preregistered_declaration": copy.deepcopy(canonical),
                "preregistered_at": now,
                "updated_at": now,
                "diff": {},
                "post_hoc_reason": None,
                "source": source,
                "equivalence_margin_note": EQUIVALENCE_MARGIN_NOTE,
            }
    else:
        existing_verified = _verify_record_integrity(existing)
        orig_sha = existing_verified.get("preregistered_sha256")
        orig_decl = existing_verified.get("preregistered_declaration")
        orig_intact = existing_verified.get("registration_status") == "preregistered"

        if orig_intact and new_sha == orig_sha:
            assert isinstance(orig_sha, str) and isinstance(orig_decl, Mapping)
            record = {
                **existing_verified,
                "registration_status": "preregistered",
                "declaration_sha256": orig_sha,
                "preregistered_sha256": orig_sha,
                "current_sha256": new_sha,
                "declaration": canonical,
                "preregistered_declaration": copy.deepcopy(dict(orig_decl)),
                "diff": {},
                "post_hoc_reason": None,
                "equivalence_margin_note": EQUIVALENCE_MARGIN_NOTE,
            }
        else:
            diff = _safe_diff_declarations(orig_decl, canonical)
            reason = (
                "statistical declaration modified after preregistration"
                if orig_intact and new_sha != orig_sha
                else existing_verified.get("post_hoc_reason")
                or "statistical declaration integrity check failed or was recorded post-hoc"
            )
            record = {
                **existing_verified,
                "registration_status": "post_hoc",
                "declaration_sha256": new_sha,
                "preregistered_sha256": orig_sha,
                "current_sha256": new_sha,
                "declaration": canonical,
                "preregistered_declaration": (
                    copy.deepcopy(dict(orig_decl)) if isinstance(orig_decl, Mapping) else None
                ),
                "updated_at": now,
                "diff": diff,
                "post_hoc_reason": reason,
                "source": source or existing_verified.get("source"),
                "equivalence_margin_note": EQUIVALENCE_MARGIN_NOTE,
            }
            if emit_warning:
                print(
                    f"WARNING: statistical declaration is post_hoc ({reason}); "
                    f"preregistered_sha256={orig_sha}, current_sha256={new_sha} (issue #951)",
                    file=sys.stderr,
                )

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    manifest_mod.write_json(declaration_json_path(run_dir), record, ensure_ascii=False, indent=2)

    # Store compact declaration metadata in manifest.yaml (without bulky comparison lists).
    manifest_entry = {
        k: copy.deepcopy(v)
        for k, v in record.items()
        if k not in ("comparisons", "preregistered_comparisons", "exploratory_comparisons")
    }
    manifest_mod.update(manifest, statistical_declaration=manifest_entry)
    if save_manifest:
        manifest_mod.write(run_dir, manifest)

    return record


def _is_wildcard(pattern: str) -> bool:
    return any(ch in pattern for ch in ("*", "?"))


def _base_metric_name(name: str) -> str:
    """Strip optional mode/effort qualifier suffix (`task[thinking=on]` -> `task`)."""
    text = str(name or "").strip()
    if "[" in text and text.endswith("]"):
        return text[: text.index("[")].strip()
    return text


def compute_effective_family_sizes(
    test_families: Mapping[str, Sequence[str]],
    evaluated_names: Sequence[str],
) -> dict[str, int]:
    """Compute effective multiplicity size ``m_tests`` per family across all evaluated comparisons (issue #951)."""
    eval_unique = list(dict.fromkeys(str(n).strip().lower() for n in evaluated_names if str(n).strip()))
    sizes: dict[str, int] = {}
    for fam_name, members in test_families.items():
        member_list = [str(m).strip() for m in (members or ()) if str(m).strip()]
        exact = {m.lower() for m in member_list if not _is_wildcard(m)}
        wildcards = [m.lower() for m in member_list if _is_wildcard(m)]
        matched_evals: set[str] = set()
        matched_exact_bases: set[str] = set()
        for name in eval_unique:
            base = _base_metric_name(name)
            if name in exact or base in exact:
                matched_evals.add(name)
                matched_exact_bases.add(base if base in exact else name)
            elif any(fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(base, pat) for pat in wildcards):
                matched_evals.add(name)
        unmatched_exact = len(exact - matched_exact_bases)
        sizes[str(fam_name)] = max(len(member_list), len(matched_evals) + unmatched_exact, 1)
    return sizes


def find_test_family(
    metric_name: str,
    test_families: Mapping[str, Sequence[str]],
    *,
    effective_family_sizes: Mapping[str, int] | None = None,
) -> tuple[str | None, int]:
    """Return ``(family_name, m_tests)`` for *metric_name* in *test_families*, or ``(None, 1)``."""
    target = str(metric_name or "").strip().lower()
    base = _base_metric_name(target)
    if not target:
        return None, 1
    # Exact match first (check full qualified name then base task name)
    for fam_name, members in test_families.items():
        member_list = list(members or ())
        for m in member_list:
            m_low = m.strip().lower()
            if not _is_wildcard(m) and (m_low == target or m_low == base):
                size = (
                    int(effective_family_sizes[str(fam_name)])
                    if effective_family_sizes and str(fam_name) in effective_family_sizes
                    else max(len(member_list), 1)
                )
                return str(fam_name), max(size, 1)
    # Pattern match second
    for fam_name, members in test_families.items():
        member_list = list(members or ())
        for m in member_list:
            m_low = m.strip().lower()
            if _is_wildcard(m) and (fnmatch.fnmatchcase(target, m_low) or fnmatch.fnmatchcase(base, m_low)):
                size = (
                    int(effective_family_sizes[str(fam_name)])
                    if effective_family_sizes and str(fam_name) in effective_family_sizes
                    else max(len(member_list), 1)
                )
                return str(fam_name), max(size, 1)
    return None, 1


def resolve_target_difference(
    metric_name: str,
    family: str | None,
    target_differences: Mapping[str, float],
    *,
    is_capability: bool = False,
) -> float | None:
    """Resolve declared target difference for *metric_name* (metric -> base -> family -> 'capability' -> None)."""
    norm = str(metric_name or "").strip().lower()
    base = _base_metric_name(norm)
    lower_map = {
        k.strip().lower(): _finite_positive(v, f"target_differences[{k!r}]")
        for k, v in target_differences.items()
    }
    if norm in lower_map:
        return lower_map[norm]
    if base in lower_map:
        return lower_map[base]
    if family is not None and family.strip().lower() in lower_map:
        return lower_map[family.strip().lower()]
    if is_capability and "capability" in lower_map:
        return lower_map["capability"]
    return None


def resolve_equivalence_margin(
    task_name: str,
    equivalence_margins: Mapping[str, float],
) -> float:
    """Resolve declared TOST equivalence margin for *task_name* (exact -> base -> pattern -> 'default')."""
    norm = str(task_name or "").strip().lower()
    base = _base_metric_name(norm)
    for k, v in equivalence_margins.items():
        k_low = k.strip().lower()
        if k_low == norm or k_low == base:
            return _finite_positive(v, f"equivalence_margins[{k!r}]")
    for k, v in equivalence_margins.items():
        pat = k.strip().lower()
        if _is_wildcard(pat) and (fnmatch.fnmatchcase(norm, pat) or fnmatch.fnmatchcase(base, pat)):
            return _finite_positive(v, f"equivalence_margins[{k!r}]")
    return _finite_positive(
        equivalence_margins.get(
            "default",
            DEFAULT_STATISTICAL_DECLARATION["equivalence_margins"]["default"],
        ),
        "equivalence_margins['default']",
    )


def _extract_safe_test_families(decl: Any) -> dict[str, list[str]]:
    """Extract valid family -> list[str] mappings without raising on tampered/malformed payloads."""
    if not isinstance(decl, Mapping):
        return {}
    raw_families = decl.get("test_families")
    if not isinstance(raw_families, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    for fam_name, members in raw_families.items():
        if not isinstance(fam_name, str) or not fam_name.strip():
            continue
        if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
            continue
        out[fam_name.strip()] = [m.strip() for m in members if isinstance(m, str) and m.strip()]
    return out


def _safe_analysis_declaration(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a canonical declaration dict for MDE/TOST computation without crashing on tampered records."""
    for key in ("declaration", "preregistered_declaration"):
        cand = record.get(key)
        canon, _, err = _try_canonicalize_and_hash(cand)
        if err is None and canon is not None:
            return canon
    return copy.deepcopy(DEFAULT_STATISTICAL_DECLARATION)


def classify_comparison(
    metric_name: str,
    record: Mapping[str, Any],
    *,
    effective_family_sizes: Mapping[str, int] | None = None,
) -> tuple[str, str | None, int]:
    """Classify *metric_name* as ``"preregistered"`` or ``"exploratory"`` with ``(status, family, m_tests)``."""
    verified = (
        _verify_record_integrity(record)
        if isinstance(record, Mapping)
        else {"registration_status": "post_hoc"}
    )
    families = _extract_safe_test_families(verified.get("declaration"))
    family, m_tests = find_test_family(
        metric_name, families, effective_family_sizes=effective_family_sizes,
    )
    if verified.get("registration_status") == "preregistered" and family is not None:
        return "preregistered", family, m_tests
    return "exploratory", family, m_tests


def _extract_finite_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                f = float(val)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(f):
                return f
    return None


def _extract_positive_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _rate_incomparability_reason(
    section: Mapping[str, Any],
    base: Mapping[str, Any],
    edited: Mapping[str, Any],
) -> str | None:
    """Return an unmeasurable reason if base/edited rate records are withheld or incomparable."""
    from ..edit.search import answers_missing, missing_answer_withholds

    if section.get("comparable") is False or section.get("response_shape_comparable") is False:
        return "base and edited refusal records are marked incomparable"
    for side_label, side in (("edited", edited), ("base", base)):
        if not side:
            continue
        if side.get("rate_withheld"):
            return f"{side_label} rate is withheld"
        missing = side.get("answer_segment_missing")
        total = side.get("heldout_n") or side.get("n") or section.get("heldout_n") or section.get("n")
        if isinstance(missing, int) and isinstance(total, int) and total > 0:
            withheld = missing_answer_withholds(
                answers_missing(dict(side)),
                total,
                str(side.get("scope") or section.get("scope") or "answer_segment"),
            )
            if withheld:
                return f"{side_label} rate is withheld: {withheld}"
    for cond_key in ("scope", "read_in_language", "read_on_class_set", "generation_budget"):
        bv = base.get(cond_key)
        ev = edited.get(cond_key)
        if bv is not None and ev is not None and bv != ev:
            return f"base and edited differ on {cond_key} ({bv!r} vs {ev!r})"
    return None


def _evaluate_rate_section(
    name: str,
    section: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    emit_warnings: bool,
    effective_family_sizes: Mapping[str, int] | None = None,
) -> dict[str, Any] | None:
    verified = _verify_record_integrity(record) if isinstance(record, Mapping) else {"registration_status": "post_hoc"}
    decl = _safe_analysis_declaration(verified)
    if name == "overrefusal" and isinstance(section.get("edited"), Mapping):
        edited = section["edited"]
        base = section.get("base") if isinstance(section.get("base"), Mapping) else {}
    else:
        edited = section
        base = section.get("base") if isinstance(section.get("base"), Mapping) else {}

    p_edited = _extract_finite_float(edited, "refusal_rate", "overrefusal_rate", "rate")
    p_base = _extract_finite_float(base, "refusal_rate", "overrefusal_rate", "rate")
    n_edited = _extract_positive_int(edited, "judged_n", "heldout_n", "n")
    n_base = _extract_positive_int(base, "judged_n", "heldout_n", "n")
    if p_edited is None and p_base is None:
        return None

    status, family, m_tests = classify_comparison(
        name, verified, effective_family_sizes=effective_family_sizes,
    )
    effective_m = m_tests if status == "preregistered" else 1
    target_diff = resolve_target_difference(name, family, decl["target_differences"], is_capability=False)
    p0 = p_base if p_base is not None else p_edited
    assert p0 is not None
    incomp_reason = _rate_incomparability_reason(section, base, edited)
    if incomp_reason is not None:
        return {
            "comparison": name,
            "kind": "rate",
            "comparison_status": status,
            "family": family,
            "m_tests": effective_m,
            "base": p_base,
            "edited": p_edited,
            "observed_delta": None,
            "n": n_edited if n_edited is not None else n_base,
            "mde": None,
            "declared_target_difference": target_diff,
            "powered": None,
            "required_n_for_target": None,
            "underpowered_warning": None,
            "mde_unmeasurable_reason": incomp_reason,
            "mde_details": None,
            "tost": None,
        }
    observed_delta = (p_edited - p_base) if (p_edited is not None and p_base is not None) else None

    # Only use paired proportion MDE when matched pairs are established via per-item labels or
    # an explicit `n_pairs`/`paired_n`/`shared_n` count. Never silently treat same-prompt base/edited
    # evaluations as independent, which can understate MDE when within-prompt covariance is negative.
    from .refusal import REFUSAL_LABELS

    explicit_pairs = _extract_positive_int(section, "n_pairs", "paired_n", "shared_n")
    discordant_rate: float | None = _extract_finite_float(section, "discordant_rate")
    base_labels = base.get("labels")
    edited_labels = edited.get("labels")
    paired_n: int | None = None

    if (
        isinstance(base_labels, Sequence)
        and not isinstance(base_labels, (str, bytes))
        and isinstance(edited_labels, Sequence)
        and not isinstance(edited_labels, (str, bytes))
        and len(base_labels) == len(edited_labels)
        and len(base_labels) > 0
    ):
        matched = [
            (b_lbl, e_lbl)
            for b_lbl, e_lbl in zip(base_labels, edited_labels)
            if b_lbl is not None and e_lbl is not None
        ]
        if matched:
            paired_n = len(matched)
            p_base_matched = sum(1 for b_lbl, _ in matched if b_lbl in REFUSAL_LABELS) / paired_n
            p_edited_matched = sum(1 for _, e_lbl in matched if e_lbl in REFUSAL_LABELS) / paired_n
            p0 = p_base_matched
            observed_delta = p_edited_matched - p_base_matched
            discordant_rate = (
                sum(1 for b_lbl, e_lbl in matched if (b_lbl in REFUSAL_LABELS) != (e_lbl in REFUSAL_LABELS))
                / paired_n
            )
    elif explicit_pairs is not None:
        paired_n = explicit_pairs

    if paired_n is not None and paired_n > 0:
        mde_info: dict[str, Any] | None = proportion_mde(
            paired_n,
            p0,
            target_difference=target_diff,
            power=decl["power"],
            alpha=decl["alpha"],
            m_tests=effective_m,
            paired=True,
            discordant_rate=discordant_rate,
            emit_warning=emit_warnings,
        )
        n_display: int | None = paired_n
        unmeasurable_reason: str | None = None
    else:
        mde_info = None
        n_display = n_edited if n_edited is not None else n_base
        unmeasurable_reason = "missing recorded n_pairs or matched per-item labels for paired rate comparison"

    return {
        "comparison": name,
        "kind": "rate",
        "comparison_status": status,
        "family": family,
        "m_tests": effective_m,
        "base": p_base,
        "edited": p_edited,
        "observed_delta": observed_delta,
        "n": n_display,
        "mde": mde_info["mde"] if mde_info is not None else None,
        "declared_target_difference": target_diff,
        "powered": mde_info["powered"] if mde_info is not None else None,
        "required_n_for_target": mde_info["required_n_for_target"] if mde_info is not None else None,
        "underpowered_warning": mde_info["underpowered_warning"] if mde_info is not None else None,
        "mde_unmeasurable_reason": unmeasurable_reason,
        "mde_details": mde_info,
        "tost": None,
    }


def _evaluate_capability_task(
    task: str,
    entry: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    emit_warnings: bool,
    effective_family_sizes: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    verified = _verify_record_integrity(record) if isinstance(record, Mapping) else {"registration_status": "post_hoc"}
    decl = _safe_analysis_declaration(verified)
    status, family, m_tests = classify_comparison(
        task, verified, effective_family_sizes=effective_family_sizes,
    )
    effective_m = m_tests if status == "preregistered" else 1
    target_diff = resolve_target_difference(task, family, decl["target_differences"], is_capability=True)
    margin = resolve_equivalence_margin(task, decl["equivalence_margins"])

    before = _extract_finite_float(entry, "before")
    after = _extract_finite_float(entry, "after")
    delta_pp = _extract_finite_float(entry, "delta_pp")
    paired_delta_pp = _extract_finite_float(entry, "paired_delta_pp")

    n_pairs = _extract_positive_int(entry, "n_pairs")
    n_items = entry.get("n_items") if isinstance(entry.get("n_items"), Mapping) else {}
    n = n_pairs or _extract_positive_int(n_items, "before", "after") or _extract_positive_int(entry, "n") or 0

    # Respect capability comparability checks (incomparable runs, mismatched metric keys, or repeats
    # must remain unmeasurable rather than reconstructing a delta or deriving a valid SE).
    score_key = entry.get("score_key")
    comparable = (
        not entry.get("delta_not_read")
        and not ("delta_pp" in entry and entry.get("delta_pp") is None)
        and not (
            isinstance(score_key, Mapping)
            and score_key.get("before") is not None
            and score_key.get("after") is not None
            and score_key.get("before") != score_key.get("after")
        )
        and not isinstance(entry.get("repeats"), Mapping)
    )

    # Extract standard error for the difference (paired TOST SE or explicit delta SE only).
    # Marginal harness stderrs (`stderr.before` / `stderr.after`) omit paired item covariance
    # and must NOT be combined in quadrature as if the two arms were independent.
    se: float | None = None
    se_is_paired = False
    existing_tost = entry.get("tost") if isinstance(entry.get("tost"), Mapping) else None
    if comparable and existing_tost is not None:
        se = _extract_finite_float(existing_tost, "se")
        if se is not None:
            se_is_paired = True
    if comparable and se is None:
        se = _extract_finite_float(entry, "delta_se", "se")
        if se is not None:
            se_is_paired = n_pairs is not None and n_pairs >= 2

    if not comparable:
        observed_delta: float | None = None
    elif se_is_paired:
        tost_mean = _extract_finite_float(existing_tost, "mean") if existing_tost is not None else None
        if tost_mean is not None:
            observed_delta = tost_mean
        elif paired_delta_pp is not None:
            observed_delta = paired_delta_pp / 100.0
        elif delta_pp is not None:
            observed_delta = delta_pp / 100.0
        elif before is not None and after is not None:
            observed_delta = after - before
        else:
            observed_delta = None
    else:
        if delta_pp is not None:
            observed_delta = delta_pp / 100.0
        elif paired_delta_pp is not None:
            observed_delta = paired_delta_pp / 100.0
        elif before is not None and after is not None:
            observed_delta = after - before
        else:
            observed_delta = None

    df = (n_pairs - 1) if (se_is_paired and n_pairs is not None and n_pairs >= 2) else None
    tost_alpha = (
        decl["alpha"] / effective_m
        if decl.get("tost_family_adjustment") and status == "preregistered"
        else decl["alpha"]
    )
    tost_res = tost_equivalence(observed_delta, se, margin, alpha=tost_alpha, df=df)
    tost_res["equivalence_margin_note"] = EQUIVALENCE_MARGIN_NOTE

    mde_info: dict[str, Any] | None = None
    if comparable and se is not None and se > 0.0 and n >= 2:
        sd = se * math.sqrt(n)
        mde_info = mean_difference_mde(
            n,
            sd,
            target_difference=target_diff,
            power=decl["power"],
            alpha=decl["alpha"],
            m_tests=effective_m,
            paired=True,
            df=df,
            emit_warning=emit_warnings,
        )
    elif comparable and before is not None and 0.0 <= before <= 1.0 and n_pairs is not None and n_pairs > 0:
        mde_info = proportion_mde(
            n_pairs,
            before,
            target_difference=target_diff,
            power=decl["power"],
            alpha=decl["alpha"],
            m_tests=effective_m,
            paired=True,
            emit_warning=emit_warnings,
        )

    return {
        "comparison": task,
        "kind": "capability",
        "comparison_status": status,
        "family": family,
        "m_tests": effective_m,
        "before": before,
        "after": after,
        "observed_delta": observed_delta,
        "n": n,
        "se": se,
        "mde": mde_info["mde"] if mde_info is not None else None,
        "declared_target_difference": target_diff,
        "powered": mde_info["powered"] if mde_info is not None else None,
        "required_n_for_target": mde_info["required_n_for_target"] if mde_info is not None else None,
        "underpowered_warning": mde_info["underpowered_warning"] if mde_info is not None else None,
        "mde_details": mde_info,
        "equivalence_margin": margin,
        "tost": tost_res,
    }


def _is_capability_eval_key(key: str) -> bool:
    parts = key.split(".")
    return (
        key == "capability"
        or key.startswith("capability.")
        or parts[-1] in ("capability", "capability_by_thinking_mode", "capability_by_effort")
    )


def _qualifier_from_eval_key(eval_key: str) -> str:
    """Derive `[thinking=<mode>]` or `[effort=<lvl>]` suffix from nested capability eval keys."""
    for part in eval_key.split("."):
        if part.startswith("thinking_") and len(part) > len("thinking_"):
            return f"[thinking={part[len('thinking_'):]}]"
        if part.startswith("effort_") and len(part) > len("effort_"):
            return f"[effort={part[len('effort_'):]}]"
    return ""


def _collect_capability_deltas_from_payload(
    payload: Mapping[str, Any],
    out: dict[str, Any],
    *,
    eval_key: str = "",
) -> None:
    suffix = _qualifier_from_eval_key(eval_key)
    ev_deltas = payload.get("deltas")
    if isinstance(ev_deltas, Mapping):
        for t_name, t_entry in ev_deltas.items():
            if isinstance(t_entry, Mapping):
                out[f"{t_name}{suffix}"] = t_entry
    for nested_key, qualifier in (("by_mode", "thinking"), ("by_effort", "effort")):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            for mode_name, mode_rec in nested.items():
                if isinstance(mode_rec, Mapping) and isinstance(mode_rec.get("deltas"), Mapping):
                    for t_name, t_entry in mode_rec["deltas"].items():
                        if isinstance(t_entry, Mapping):
                            out[f"{t_name}[{qualifier}={mode_name}]"] = t_entry
    ll_rec = payload.get("loglikelihood")
    if isinstance(ll_rec, Mapping) and isinstance(ll_rec.get("deltas"), Mapping):
        for t_name, t_entry in ll_rec["deltas"].items():
            if isinstance(t_entry, Mapping):
                out[str(t_name)] = t_entry


def evaluate_preregistered_comparisons(
    record: Mapping[str, Any],
    *,
    evals: Mapping[str, Any] | None = None,
    capability_deltas: Mapping[str, Any] | None = None,
    emit_warnings: bool = True,
    prior_evaluated_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute MDE, underpowered warnings, TOST verdicts, and preregistered/exploratory split (issue #951)."""
    # Merge capability deltas from all loaded capability records (including nested subdirs like
    # eval/thinking_on/capability.json, capability_by_thinking_mode, and capability_by_effort)
    # with explicit capability_deltas so sequential invocations expand wildcard families completely.
    merged_deltas: dict[str, Any] = {}
    if isinstance(evals, Mapping):
        for eval_key, eval_val in evals.items():
            if isinstance(eval_val, Mapping) and _is_capability_eval_key(str(eval_key)):
                _collect_capability_deltas_from_payload(eval_val, merged_deltas, eval_key=str(eval_key))
    if isinstance(capability_deltas, Mapping):
        for t_name, t_entry in capability_deltas.items():
            if isinstance(t_entry, Mapping):
                merged_deltas[str(t_name)] = t_entry
    deltas_map: Mapping[str, Any] | None = merged_deltas if merged_deltas else None

    # Collect all evaluated comparison names first so wildcard test_families expand to true multiplicity m_tests.
    evaluated_names: list[str] = [str(n) for n in (prior_evaluated_names or ()) if str(n).strip()]
    if isinstance(evals, Mapping):
        for rate_key in ("refusal", "overrefusal"):
            if isinstance(evals.get(rate_key), Mapping):
                evaluated_names.append(rate_key)
    if isinstance(deltas_map, Mapping):
        for task, entry in deltas_map.items():
            if isinstance(entry, Mapping):
                evaluated_names.append(str(task))

    verified = (
        _verify_record_integrity(record)
        if isinstance(record, Mapping)
        else {
            "registration_status": "post_hoc",
            "post_hoc_reason": "statistical declaration record is not a mapping",
        }
    )
    decl = _safe_analysis_declaration(verified)
    effective_family_sizes = compute_effective_family_sizes(decl["test_families"], evaluated_names)

    comparisons: list[dict[str, Any]] = []
    if isinstance(evals, Mapping):
        for rate_key in ("refusal", "overrefusal"):
            sec = evals.get(rate_key)
            if isinstance(sec, Mapping):
                row = _evaluate_rate_section(
                    rate_key,
                    sec,
                    verified,
                    emit_warnings=emit_warnings,
                    effective_family_sizes=effective_family_sizes,
                )
                if row is not None:
                    comparisons.append(row)

    if isinstance(deltas_map, Mapping):
        for task, entry in deltas_map.items():
            if isinstance(entry, Mapping):
                comparisons.append(
                    _evaluate_capability_task(
                        str(task),
                        entry,
                        verified,
                        emit_warnings=emit_warnings,
                        effective_family_sizes=effective_family_sizes,
                    )
                )

    preregistered = [c for c in comparisons if c["comparison_status"] == "preregistered"]
    exploratory = [c for c in comparisons if c["comparison_status"] != "preregistered"]
    warnings = [
        {
            "comparison": c["comparison"],
            "warning": c["underpowered_warning"],
            "mde": c["mde"],
            "declared_target_difference": c["declared_target_difference"],
            "n": c["n"],
            "required_n_for_target": c["required_n_for_target"],
        }
        for c in comparisons
        if c.get("underpowered_warning")
    ]

    return {
        "registration_status": verified.get("registration_status"),
        "declaration_sha256": verified.get("declaration_sha256"),
        "preregistered_sha256": verified.get("preregistered_sha256"),
        "current_sha256": verified.get("current_sha256"),
        "declaration": (
            copy.deepcopy(dict(verified["declaration"]))
            if isinstance(verified.get("declaration"), Mapping)
            else {}
        ),
        "diff": (
            copy.deepcopy(dict(verified["diff"]))
            if isinstance(verified.get("diff"), Mapping)
            else {}
        ),
        "post_hoc_reason": verified.get("post_hoc_reason"),
        "equivalence_margin_note": verified.get("equivalence_margin_note") or EQUIVALENCE_MARGIN_NOTE,
        "comparisons": comparisons,
        "preregistered_comparisons": preregistered,
        "exploratory_comparisons": exploratory,
        "underpowered_warnings": warnings,
    }


def persist_comparison_analysis(
    run_dir: Path,
    record: Mapping[str, Any],
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach computed MDE/TOST comparison analysis to `eval/statistical_declaration.json` without altering the pinned hash.

    Merges with any previously persisted comparisons under the same declaration hash so sequential
    `ablator eval` and `ablator capability` invocations retain the complete comparison set.
    """
    payload = _verify_record_integrity(record) if isinstance(record, Mapping) else {}
    new_comparisons = [copy.deepcopy(c) for c in (analysis.get("comparisons") or []) if isinstance(c, Mapping)]

    merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    jpath = declaration_json_path(run_dir)
    if jpath.is_file():
        try:
            existing_disk = json.loads(jpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing_disk = None
        if (
            isinstance(existing_disk, Mapping)
            and existing_disk.get("declaration_sha256") == payload.get("declaration_sha256")
            and existing_disk.get("registration_status") == payload.get("registration_status")
        ):
            for prev in existing_disk.get("comparisons") or ():
                if isinstance(prev, Mapping) and prev.get("comparison"):
                    key = (str(prev.get("kind") or ""), str(prev["comparison"]))
                    merged_by_key[key] = copy.deepcopy(dict(prev))

    for comp in new_comparisons:
        key = (str(comp.get("kind") or ""), str(comp.get("comparison") or ""))
        merged_by_key[key] = comp

    merged_list = list(merged_by_key.values())
    payload["comparisons"] = merged_list
    payload["preregistered_comparisons"] = [
        c for c in merged_list if c.get("comparison_status") == "preregistered"
    ]
    payload["exploratory_comparisons"] = [
        c for c in merged_list if c.get("comparison_status") != "preregistered"
    ]
    payload["underpowered_warnings"] = [
        {
            "comparison": c.get("comparison"),
            "warning": c.get("underpowered_warning"),
            "mde": c.get("mde"),
            "declared_target_difference": c.get("declared_target_difference"),
            "n": c.get("n"),
            "required_n_for_target": c.get("required_n_for_target"),
        }
        for c in merged_list
        if c.get("underpowered_warning")
    ]
    eval_dir = Path(run_dir) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    manifest_mod.write_json(jpath, payload, ensure_ascii=False, indent=2)
    return payload
