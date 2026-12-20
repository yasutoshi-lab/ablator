#!/usr/bin/env bash
set -euo pipefail

# Serialized, resource-capped pytest wrapper for parallel worktree and agent runs.
#
# Environment variables:
#   ABLATOR_PYTEST_LOCK        Path to flock file (default: /tmp/ablator-pytest.lock)
#   ABLATOR_PYTEST_BIN         Override pytest executable (e.g., path to pytest or fake wrapper)
#   ABLATOR_PYTEST_SYSTEMD     "auto" (default), "1", or "0" to control systemd-run --user --scope
#   ABLATOR_PYTEST_MEMORY_MAX  systemd MemoryMax limit (default: 8G)
#   ABLATOR_PYTEST_CPU_QUOTA   systemd CPUQuota limit (default: 400%)
#   ABLATOR_PYTEST_TASKS_MAX   systemd TasksMax limit (default: 1024)
#   ABLATOR_PYTEST_TIMEOUT     Timeout in seconds; 0 disables timeout (default: 1200)
#   OMP_NUM_THREADS            Default: 4
#   OPENBLAS_NUM_THREADS       Default: 4
#   MKL_NUM_THREADS            Default: 4
#   NUMEXPR_NUM_THREADS        Default: 4

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${ABLATOR_PYTEST_BIN:-}" ]]; then
  pytest_cmd=("$ABLATOR_PYTEST_BIN")
elif [[ -x "$repo_root/.venv/bin/python" ]]; then
  pytest_cmd=("$repo_root/.venv/bin/python" -m pytest)
else
  common_venv_python=""
  if command -v git >/dev/null 2>&1; then
    git_common_dir="$(git -C "$repo_root" rev-parse --git-common-dir 2>/dev/null || true)"
    if [[ -n "$git_common_dir" ]]; then
      if [[ "$git_common_dir" != /* ]]; then
        git_common_dir="$repo_root/$git_common_dir"
      fi
      common_root="$(cd "$git_common_dir/.." 2>/dev/null && pwd || true)"
      if [[ -n "$common_root" && -x "$common_root/.venv/bin/python" ]]; then
        common_venv_python="$common_root/.venv/bin/python"
      fi
    fi
  fi

  if [[ -n "$common_venv_python" ]]; then
    pytest_cmd=("$common_venv_python" -m pytest)
  elif command -v python3 >/dev/null 2>&1; then
    pytest_cmd=(python3 -m pytest)
  else
    echo "run_pytest.sh: unable to locate pytest or python3" >&2
    exit 127
  fi
fi

if [[ $# -gt 0 ]]; then
  run_cmd=("${pytest_cmd[@]}" "$@")
else
  run_cmd=("${pytest_cmd[@]}")
fi

if command -v nice >/dev/null 2>&1; then
  run_cmd=(nice -n 10 "${run_cmd[@]}")
fi

timeout_sec="${ABLATOR_PYTEST_TIMEOUT:-1200}"
if [[ -n "$timeout_sec" && "$timeout_sec" != "0" ]] && command -v timeout >/dev/null 2>&1; then
  run_cmd=(timeout "$timeout_sec" "${run_cmd[@]}")
fi

use_systemd=0
systemd_mode="${ABLATOR_PYTEST_SYSTEMD:-auto}"
case "$systemd_mode" in
  0|false|FALSE|no|NO)
    use_systemd=0
    ;;
  1|true|TRUE|yes|YES)
    if [[ "$(uname -s)" == "Linux" ]] && command -v systemd-run >/dev/null 2>&1; then
      use_systemd=1
    fi
    ;;
  auto|AUTO)
    if [[ "$(uname -s)" == "Linux" ]] \
      && command -v systemd-run >/dev/null 2>&1 \
      && command -v systemctl >/dev/null 2>&1 \
      && systemctl --user show-environment >/dev/null 2>&1; then
      use_systemd=1
    fi
    ;;
  *)
    echo "run_pytest.sh: invalid ABLATOR_PYTEST_SYSTEMD value: $systemd_mode (expected auto, 1, or 0)" >&2
    exit 2
    ;;
esac

if [[ "$use_systemd" -eq 1 ]]; then
  run_cmd=(
    systemd-run --user --scope --quiet --collect
    -p "MemoryMax=${ABLATOR_PYTEST_MEMORY_MAX:-8G}"
    -p "CPUQuota=${ABLATOR_PYTEST_CPU_QUOTA:-400%}"
    -p "TasksMax=${ABLATOR_PYTEST_TASKS_MAX:-1024}"
    --
    "${run_cmd[@]}"
  )
fi

lock_file="${ABLATOR_PYTEST_LOCK:-/tmp/ablator-pytest.lock}"
if command -v flock >/dev/null 2>&1; then
  mkdir -p "$(dirname "$lock_file")"
  exec flock "$lock_file" "${run_cmd[@]}"
else
  exec "${run_cmd[@]}"
fi
