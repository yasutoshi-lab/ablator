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
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r} (issue #951)")
    return f


def _unwrap_declaration_mapping(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    if "statistical_declaration" in raw and isinstance(raw["statistical_declaration"], Mapping):
        return raw["statistical_declaration"]
    if "preregistration" in raw and isinstance(raw["preregistration"], Mapping):
        return raw["preregistration"]
    return raw


def validate_statistical_declaration(raw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge *raw* with defaults, validate all fields, and return a canonical declaration dict (issue #951)."""
    merged: dict[str, Any] = copy.deepcopy(DEFAULT_STATISTICAL_DECLARATION)
    if raw is not None:
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"statistical_declaration must be a mapping, got {type(raw).__name__} (issue #951)"
            )
        unwrapped = _unwrap_declaration_mapping(raw)
        unknown = sorted(set(unwrapped.keys()) - _ALLOWED_DECLARATION_KEYS)
        if unknown:
            raise ValueError(
                f"unknown statistical_declaration keys: {', '.join(unknown)} (issue #951)"
            )
        for key in ("power", "alpha", "tost_family_adjustment"):
            if key in unwrapped and unwrapped[key] is not None:
                merged[key] = unwrapped[key]
        if "target_differences" in unwrapped and unwrapped["target_differences"] is not None:
            td_raw = unwrapped["target_differences"]
            if not isinstance(td_raw, Mapping):
                raise ValueError(
                    f"statistical_declaration.target_differences must be a mapping, got {type(td_raw).__name__}"
                )
            merged["target_differences"] = {**merged["target_differences"], **dict(td_raw)}
        if "equivalence_margins" in unwrapped and unwrapped["equivalence_margins"] is not None:
            em_raw = unwrapped["equivalence_margins"]
            if isinstance(em_raw, (int, float)) and not isinstance(em_raw, bool):
                merged["equivalence_margins"] = {**merged["equivalence_margins"], "default": float(em_raw)}
            elif isinstance(em_raw, Mapping):
                merged["equivalence_margins"] = {**merged["equivalence_margins"], **dict(em_raw)}
            else:
                raise ValueError(
                    f"statistical_declaration.equivalence_margins must be a mapping or number, "
                    f"got {type(em_raw).__name__}"
                )
        if "test_families" in unwrapped and unwrapped["test_families"] is not None:
            tf_raw = unwrapped["test_families"]
            if not isinstance(tf_raw, Mapping):
                raise ValueError(
                    f"statistical_declaration.test_families must be a mapping, got {type(tf_raw).__name__}"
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
            except ValueError as exc:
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
                except ValueError as exc:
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
            except ValueError as exc:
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
            out[str(k).strip()] = [str(item).strip() for item in v if str(item).strip()]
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
        if "target_differences" in file_raw and isinstance(file_raw["target_differences"], Mapping):
            merged["target_differences"] = {**merged["target_differences"], **dict(file_raw["target_differences"])}
        if "equivalence_margins" in file_raw:
            em = file_raw["equivalence_margins"]
            if isinstance(em, Mapping):
                merged["equivalence_margins"] = {**merged["equivalence_margins"], **dict(em)}
            else:
                merged["equivalence_margins"] = {**merged["equivalence_margins"], "default": em}
        if "test_families" in file_raw and file_raw["test_families"] is not None:
            merged["test_families"] = dict(file_raw["test_families"])
        for scalar_key in ("power", "alpha", "tost_family_adjustment"):
            if scalar_key in file_raw and file_raw[scalar_key] is not None:
                merged[scalar_key] = file_raw[scalar_key]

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
    "capability",
    "capability_efforts",
    "capability_thinking_modes",
    "capability_screen",
    "agentic",
})


def has_prior_evaluation(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if *run_dir* or *manifest* already contains evaluation results (issue #951).

    Prevents a declaration created after evaluation has already run (e.g. running `ablator preregister`
    or rerunning `ablator eval` / `ablator capability` on a legacy run with existing eval results)
    from being falsely marked ``preregistered``.
    """
    if isinstance(manifest, Mapping):
        for ev in manifest.get("events") or ():
            if isinstance(ev, Mapping) and ev.get("event") in _EVAL_EVENT_NAMES:
                return True
    eval_dir = Path(run_dir) / "eval"
    if eval_dir.is_dir():
        for path in eval_dir.rglob("*.json"):
            if path.name != DECLARATION_FILENAME and not path.name.startswith("."):
                return True
    return False


def declaration_json_path(run_dir: Path) -> Path:
    return Path(run_dir) / "eval" / DECLARATION_FILENAME


def load_pinned_declaration(
    run_dir: Path,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load the persisted statistical declaration from manifest and/or `eval/statistical_declaration.json`."""
    m_rec = manifest.get("statistical_declaration") if isinstance(manifest, Mapping) else None
    if not isinstance(m_rec, Mapping):
        m_rec = None

    j_path = declaration_json_path(run_dir)
    j_rec: dict[str, Any] | None = None
    if j_path.is_file():
        try:
            loaded = json.loads(j_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                j_rec = loaded
        except (OSError, ValueError):
            j_rec = None

    if m_rec is None and j_rec is None:
        return None
    if m_rec is not None and j_rec is None:
        return copy.deepcopy(dict(m_rec))
    if j_rec is not None and m_rec is None:
        return copy.deepcopy(j_rec)

    assert m_rec is not None and j_rec is not None
    # Merge while checking for tampering between manifest and on-disk JSON.
    merged = copy.deepcopy(j_rec)
    orig_sha = m_rec.get("preregistered_sha256") or m_rec.get("declaration_sha256")
    orig_decl = m_rec.get("preregistered_declaration") or m_rec.get("declaration")
    if orig_sha is not None and isinstance(merged.get("declaration"), Mapping):
        disk_sha = declaration_sha256(merged["declaration"])
        if disk_sha != orig_sha:
            merged["registration_status"] = "post_hoc"
            merged["preregistered_sha256"] = orig_sha
            merged["preregistered_declaration"] = copy.deepcopy(dict(orig_decl)) if isinstance(orig_decl, Mapping) else None
            merged["current_sha256"] = disk_sha
            merged["declaration_sha256"] = disk_sha
            if isinstance(orig_decl, Mapping):
                merged["diff"] = diff_declarations(orig_decl, merged["declaration"])
            merged["post_hoc_reason"] = (
                "eval/statistical_declaration.json modified after manifest preregistration"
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
      ``preregistered_declaration``. If the new declaration hash differs from ``preregistered_sha256``,
      marks ``registration_status = "post_hoc"``, records ``current_sha256`` and exact ``diff``.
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
        orig_sha = existing.get("preregistered_sha256")
        orig_decl = existing.get("preregistered_declaration")
        if orig_decl is None and isinstance(existing.get("declaration"), Mapping):
            orig_decl = existing["declaration"]
        orig_status = existing.get("registration_status")

        # Verify that the stored preregistered_declaration itself was not tampered with.
        orig_intact = (
            orig_status == "preregistered"
            and isinstance(orig_sha, str)
            and isinstance(orig_decl, Mapping)
            and declaration_sha256(orig_decl) == orig_sha
        )

        if orig_intact and new_sha == orig_sha:
            record = {
                **existing,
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
            diff = (
                diff_declarations(orig_decl, canonical)
                if isinstance(orig_decl, Mapping)
                else {}
            )
            reason = (
                "statistical declaration modified after preregistration"
                if orig_sha is not None and new_sha != orig_sha
                else existing.get("post_hoc_reason")
                or "statistical declaration integrity check failed or was recorded post-hoc"
            )
            record = {
                **existing,
                "registration_status": "post_hoc",
                "declaration_sha256": new_sha,
                "preregistered_sha256": orig_sha,
                "current_sha256": new_sha,
                "declaration": canonical,
                "preregistered_declaration": copy.deepcopy(dict(orig_decl)) if isinstance(orig_decl, Mapping) else None,
                "updated_at": now,
                "diff": diff,
                "post_hoc_reason": reason,
                "source": source or existing.get("source"),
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
    lower_map = {k.strip().lower(): float(v) for k, v in target_differences.items()}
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
            return float(v)
    for k, v in equivalence_margins.items():
        pat = k.strip().lower()
        if _is_wildcard(pat) and (fnmatch.fnmatchcase(norm, pat) or fnmatch.fnmatchcase(base, pat)):
            return float(v)
    return float(
        equivalence_margins.get(
            "default",
            DEFAULT_STATISTICAL_DECLARATION["equivalence_margins"]["default"],
        )
    )


def classify_comparison(
    metric_name: str,
    record: Mapping[str, Any],
    *,
    effective_family_sizes: Mapping[str, int] | None = None,
) -> tuple[str, str | None, int]:
    """Classify *metric_name* as ``"preregistered"`` or ``"exploratory"`` with ``(status, family, m_tests)``."""
    decl = record.get("declaration") if isinstance(record.get("declaration"), Mapping) else {}
    families = decl.get("test_families") if isinstance(decl.get("test_families"), Mapping) else {}
    family, m_tests = find_test_family(
        metric_name, families, effective_family_sizes=effective_family_sizes,
    )
    if record.get("registration_status") == "preregistered" and family is not None:
        return "preregistered", family, m_tests
    return "exploratory", family, m_tests


def _extract_finite_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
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
    decl = canonicalize_declaration(record.get("declaration"))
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
        name, record, effective_family_sizes=effective_family_sizes,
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
    decl = canonicalize_declaration(record.get("declaration"))
    status, family, m_tests = classify_comparison(
        task, record, effective_family_sizes=effective_family_sizes,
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

    decl = canonicalize_declaration(record.get("declaration"))
    effective_family_sizes = compute_effective_family_sizes(decl["test_families"], evaluated_names)

    comparisons: list[dict[str, Any]] = []
    if isinstance(evals, Mapping):
        for rate_key in ("refusal", "overrefusal"):
            sec = evals.get(rate_key)
            if isinstance(sec, Mapping):
                row = _evaluate_rate_section(
                    rate_key,
                    sec,
                    record,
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
                        record,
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
        "registration_status": record.get("registration_status"),
        "declaration_sha256": record.get("declaration_sha256"),
        "preregistered_sha256": record.get("preregistered_sha256"),
        "current_sha256": record.get("current_sha256"),
        "declaration": copy.deepcopy(dict(record.get("declaration") or {})),
        "diff": copy.deepcopy(dict(record.get("diff") or {})),
        "post_hoc_reason": record.get("post_hoc_reason"),
        "equivalence_margin_note": record.get("equivalence_margin_note") or EQUIVALENCE_MARGIN_NOTE,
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
    payload = copy.deepcopy(dict(record))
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
