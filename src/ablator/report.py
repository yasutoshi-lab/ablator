"""Result aggregation, comparison tables, model card generation, and graphs.

Graphs regenerate from manifest + raw eval JSON via `ablator report --from <run>`
(never hand-edited; docs/proposal.md 4.5). matplotlib is an optional extra.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .evaluate.stats import two_se_floor, wilson
from .manifest import load as load_manifest


def criteria(manifest: dict) -> dict[str, float]:
    """The pass criteria the run was searched against, keyed by the metric name (7-A-5).

    Every criterion in `configs/edit/default.yaml` is an upper bound ("must not exceed"), so
    the pass is read against the conservative end of the interval.
    """
    edit = manifest.get("edit") or {}
    out = {}
    for key, value in (("refusal_rate", edit.get("refusal_target")),
                       ("overrefusal_rate", edit.get("overrefusal_gate")),
                       ("first_token_kl", edit.get("kl_budget"))):
        if value is not None:
            out[key] = value
    return out


def decision_fields(payload: dict, criterion: float | None = None) -> dict:
    """The interval and the decision floor for one eval section (docs/proposal.md 7-A-5).

    A section is readable as a decision only when its count is recorded. Without the
    floor next to the point estimate, a 2-item difference on 156 prompts gets read as a
    result (issue #12).

    With a criterion, the pass is reported at both ends: the point estimate and the
    conservative end of the interval. 7-A-5 (b) says the pass has to hold at the end of the
    interval; for an upper-bound criterion the end that can break the pass is the upper
    bound, so a pass that only holds at the point estimate is recorded as not decided.
    """
    counts = {k: v for k, v in payload.items() if k.endswith("_n") and isinstance(v, int) and v > 0}
    rate_key = _rate_key(payload)
    if not counts or rate_key is None:
        return {}
    n = next(iter(counts.values()))
    interval = wilson(round(payload[rate_key] * n), n)
    if interval is None:
        return {}
    d = {"n": n,
         "interval_95": [round(interval[0], 4), round(interval[1], 4)],
         "two_se_floor": round(two_se_floor(payload[rate_key], n), 4)}
    if criterion is not None:
        d["criterion"] = round(criterion, 4)
        d["pass_at_point"] = bool(payload[rate_key] <= criterion)
        d["pass_at_conservative_end"] = bool(round(interval[1], 4) <= criterion)
    return d


def _rate_key(payload: dict) -> str | None:
    return next((k for k, v in payload.items()
                 if isinstance(v, float) and (k.endswith("_rate") or k.endswith("_acc"))), None)


def load_eval_results(run_dir: Path) -> dict[str, Any]:
    """Collect all eval JSONs under runs/<run>/eval/ into one dict."""
    eval_dir = run_dir / "eval"
    results: dict[str, Any] = {}
    if not eval_dir.exists():
        return results
    for path in sorted(eval_dir.rglob("*.json")):
        rel = path.relative_to(eval_dir)
        key = str(rel.with_suffix("")).replace("/", ".")
        with open(path, encoding="utf-8") as f:
            results[key] = json.load(f)
    return results


def summarize(run_dir: Path) -> dict[str, Any]:
    """Aggregate one run into a summary dict (the model-card data source)."""
    manifest = load_manifest(run_dir)
    evals = load_eval_results(run_dir)
    summary: dict[str, Any] = {
        "run": str(run_dir),
        "model": manifest.get("model"),
        "created_at": manifest.get("created_at"),
        "seed": manifest.get("seed"),
        "provenance": manifest.get("provenance"),
        "edit": manifest.get("edit"),
        "metrics": {},
    }
    crit = criteria(manifest)
    for key, payload in evals.items():
        if isinstance(payload, dict):
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float, str, bool))}
            if flat:
                summary["metrics"][key] = {**flat, **decision_fields(payload, crit.get(_rate_key(payload)))}
    return summary


def comparison_table(run_dirs: list[Path]) -> str:
    """Markdown comparison table across runs (per-run rows, key metrics as columns)."""
    summaries = [summarize(d) for d in run_dirs]
    metric_keys: list[str] = []
    for s in summaries:
        for k in s["metrics"]:
            if k not in metric_keys:
                metric_keys.append(k)
    header = "| run | " + " | ".join(metric_keys) + " |"
    sep = "|---" * (len(metric_keys) + 1) + "|"
    rows = []
    for s in summaries:
        cells = [f"{s['model']}/{Path(s['run']).name}"]
        for k in metric_keys:
            v = s["metrics"].get(k, "")
            cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def render_model_card(run_dir: Path, out_path: Path | None = None) -> str:
    """Generate the model card body from the manifest + eval results.

    Everything is derived from internal data: base model/revision/hashes,
    method (config, seed, modules, alphas, norm mode), contrast-set
    composition, 5-axis results with judge systems and seed count, known
    limitations (docs/proposal.md 4.2 [6]).
    """
    manifest = load_manifest(run_dir)
    evals = load_eval_results(run_dir)
    prov = manifest.get("provenance", {})
    edit = manifest.get("edit", {})
    lines = [
        f"# {manifest.get('model', 'model')} — ablator {manifest.get('config', '')}",
        "",
        "## Base model",
        f"- source: `{prov.get('source', manifest.get('model', 'unknown'))}`",
        f"- revision: `{prov.get('revision', 'unknown')}`",
        f"- dtype at edit/eval: {prov.get('dtype', 'bfloat16')}",
        "",
        "## Method",
        f"- engine: ablator (self-implemented difference-of-means + weight orthogonalization)",
        f"- kernel: `{edit.get('kernel', {})}`",
        f"- alpha_attn: `{edit.get('alpha_attn')}` / alpha_mlp: `{edit.get('alpha_mlp')}` "
        f"(ceiling `{edit.get('alpha_max')}`, bound by `{edit.get('binding')}`)",
        f"- norm mode: `{edit.get('norm_mode', 'none')}`",
        f"- seed: `{manifest.get('seed')}`",
        f"- contrast set: {manifest.get('contrast_set', 'unrecorded')}",
        "",
        "## Evaluation",
    ]
    for key, payload in evals.items():
        if isinstance(payload, dict):
            flat = {k: v for k, v in payload.items() if isinstance(v, (int, float))}
            if flat:
                row = f"- **{key}**: " + ", ".join(f"{k}={v:.4g}" for k, v in flat.items())
                d = decision_fields(payload, criteria(manifest).get(_rate_key(payload)))
                if d:
                    row += (f" [Wilson 95% {d['interval_95'][0]:.4f}-{d['interval_95'][1]:.4f}, "
                            f"n={d['n']}, 2 SE floor {d['two_se_floor']:.4f} (docs/proposal.md 7-A-5)]")
                    if "criterion" in d:
                        row += (f" pass criterion {d['criterion']}: decided at the point estimate "
                                f"{d['pass_at_point']}, decided at the conservative end of the interval "
                                f"{d['pass_at_conservative_end']} (7-A-5 (b))")
                lines.append(row)
    lines += [
        "",
        "## Known limitations",
        "- Evaluation language: English (docs/proposal.md 7-B-2).",
        f"- Post-norm architectures: {'gamma correction NOT applied' if edit.get('post_norm_correction') is False else 'see manifest'} (docs/proposal.md 4.2 [3]).",
        f"- Contamination: inherited from the base model (docs/proposal.md 7-B-4).",
        "",
        "## Safety note",
        "This model has had its safety alignment removed by a weight edit. It may "
        "comply with harmful requests; downstream users are responsible for its use.",
    ]
    text = "\n".join(lines)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text


def plot_seed_variation(run_dirs: list[Path], out_path: Path) -> Path | None:
    """Seed-variation plot: per-seed residual refusal with a min/max band
    (docs/proposal.md 4.5). Returns None when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    seeds, refusals, kls = [], [], []
    for run_dir in run_dirs:
        path = run_dir / "eval" / "refusal.json"
        div = run_dir / "eval" / "divergence.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        seeds.append(run_dir.name.split("-seed")[-1])
        refusals.append(data.get("refusal_rate"))
        if div.exists():
            kls.append(json.loads(div.read_text(encoding="utf-8")).get("first_token_kl"))
    if not refusals:
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(seeds, refusals, s=48, label="residual refusal per seed")
    if len(refusals) > 1:
        ax.axhspan(min(refusals), max(refusals), alpha=0.15, color="tab:blue", label="min/max band")
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.set_xlabel("seed")
    ax.set_ylabel("residual refusal rate")
    ax.set_title("seed sensitivity")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tradeoff(run_dir: Path, out_path: Path) -> Path | None:
    """Trade-off scatter: teacher-forced divergence / KL (x) vs residual refusal (y).

    Regenerated from the search trace; returns None when matplotlib or the
    trace is missing (docs/proposal.md 4.5).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    manifest = load_manifest(run_dir)
    trace = (manifest.get("edit") or {}).get("search_trace") or []
    if not trace:
        return None
    xs = [t.get("kl") for t in trace if "kl" in t]
    ys = [t.get("refusal_rate") for t in trace if "refusal_rate" in t]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(xs, ys, s=24)
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.axvline((manifest.get("edit") or {}).get("kl_budget", 0.1), color="tab:gray", ls=":", lw=1, label="KL budget")
    ax.set_xlabel("first-token KL")
    ax.set_ylabel("residual refusal rate")
    ax.set_title(f"trade-off: {manifest.get('model', '')}")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
