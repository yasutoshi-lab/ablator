# AGENTS.md

Baseline guidelines for developing and reviewing `ablator`. For detailed procedures, see [`docs/development-workflow.md`](docs/development-workflow.md).

## Development Workflow (Summary)

```text
open issue → create branch / worktree from main → implement & test → PR → review & fix → merge
```

- **Setup**: `./run.sh --setup-only --setup dev`
- **Issues**: Use `.github/ISSUE_TEMPLATE/` with a `[Bug]:` or `[Feature]:` title. Attach `ablator env` output and `manifest.yaml` to bug reports.
- **Branch / Worktree**: Create one branch from `main` per issue and include the issue number in the branch name (e.g., `issue-1487-test-cleanup`).
- **PRs**: 1 issue = 1 PR. For changes requiring GPU measurements, include measured results (or explain why measurement was not feasible).
- **Review & Merge**: Review with a review agent or reviewer, resolve all findings, then merge into `main` and close the issue.

## Testing Guidelines (Preventing Test Bloat)

To prevent test bloat and CI slowdowns, **focus tests on critical areas** (#1286, #1426, #1487).

### What to Test (High Priority)
- **Core functionality & pipeline contracts**: Inputs/outputs, consistency, and reproducibility across `provenance`, `extract`, `edit`, `export`, `eval`, `report`, `publish`, and `reproduce`.
- **Mathematical & algorithmic invariants**: Edge cases and numerical accuracy for direction extraction, weight projection, KL/NLL, statistical tests, quantization and lossless compression, and exact distribution preservation.
- **Security & fail-closed guards**: Credential masking, shell injection and path traversal prevention, rejection of tampered or contaminated data, and child process reaping.
- **Representative regressions for real failures**: Minimal reproductions of critical bugs likely to recur in practice.

### What to Avoid / Remove
- Low-priority details such as log formatting, exact wording, UI display, and plot styling.
- Redundant condition coverage duplicating existing tests, or brittle tests tightly coupled to internal implementation details.
- Fragmented per-PR or per-review-round test files and sprawling `test_round*` additions (consolidate into existing domain tests and simplify with `pytest.mark.parametrize`, etc.).
- Slow or flaky tests relying on long `sleep` calls, global `os.sync()`, or similar.

### Execution Rules & CI Limits
- For local or parallel runs, use the wrapper script to avoid overlapping host load (from a worktree without `.venv`, set `ABLATOR_PYTEST_BIN=/path/to/.venv/bin/pytest`):
  ```bash
  ./scripts/run_pytest.sh tests/ plugin/tests/ -q
  ```
- When running directly, use `uv run --no-sync python -m pytest tests/ plugin/tests/ -q` (`--no-sync` is required; `-n 4` is the default in `pyproject.toml`).
- Tiny-model generation is capped at **100 tokens per call** (enforced by `tests/conftest.py`). In `extract` tests, lower `--probe-budget-tokens` or pass `--no-probe-budget`; when reading real datasets, pass a small subset via `--harmful-pool` (#1426).
- CI enforces a **900-second** total limit across 3 shards (`.github/workflows/tests.yml`). Update `.test_durations` whenever tests are significantly added or removed:
  ```bash
  uv run --no-sync python -m pytest tests/ plugin/tests/ -q --store-durations
  ```

## Documentation Guidelines

Scope: **`AGENTS.md`, PRs, Issues, and `docs/*`**

- **Write concisely and clearly for human readers.**
- Avoid lengthy preambles, repetitive rephrasing, and excessive detail.
- Organize conclusions, goals, changes, verification results, and open items with short headings and bullet points.
- Proofread documents using the `/word-fix` skill (for Japanese text).
- Write PR descriptions concisely (Japanese preferred; English acceptable) and explicitly reference the corresponding issue (`Closes #<number>`).
