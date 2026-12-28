#!/usr/bin/env bash
# Thin wrapper for running ablator remotely on a Google Colab GPU via google-colab-cli.
#
# Default GPU is A100 High-Mem (`--gpu a100-highmem`). H100 (`--gpu h100`) and G4 (`--gpu g4`)
# are opt-in only. No fallback to another GPU or machine shape is ever performed.
#
# Examples:
#   ./run_colab.sh check
#   ./run_colab.sh profiles
#   ./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --reasoning-effort low --capability-tasks leaderboard_mmlu_pro --capability-limit 500 --cu-budget 1000
#   ./run_colab.sh meta-models/Muse-Glimmer-1.5-30B --gpu g4 --dry-run
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PY="${REPO_DIR}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "error: python3 not found on PATH" >&2
  exit 1
fi

if [ "$#" -eq 0 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  exec "$PY" -m ablator.colab -h
fi

case "$1" in
  run | check | profiles | status | attach | pull | stop)
    exec "$PY" -m ablator.colab "$@"
    ;;
  *)
    exec "$PY" -m ablator.colab run "$@"
    ;;
esac
