"""The documented entry point for one backend trial (issue #125, PR #127 review round 7).

The trial itself lives in `ablator.backend_trial`, so a run installed from a wheel can launch it. This file is the
path the how-to names. It adds the checkout's `src` to the import path so the documented `-I` form works from an
uninstalled checkout, where isolated mode would otherwise exclude the checkout.

Usage:
  python -I scripts/backend_trial.py --model <model id> --settings-json '{"max_num_seqs": 8}' \
      --prompts-file prompts.json --budget 256 --warmup 1
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.backend_trial import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
