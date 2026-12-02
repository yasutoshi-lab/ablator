"""The documented entry point for one backend trial (issue #125).

The trial itself lives in `ablator.backend_trial`, so a run installed from a wheel can launch it. This file is the
path the how-to names; it does no work of its own.

Usage:
  python -I scripts/backend_trial.py --model <model id> --settings-json '{"max_num_seqs": 8}' \
      --prompts-file prompts.json --budget 256 --warmup 1
"""

import sys

from ablator.backend_trial import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
