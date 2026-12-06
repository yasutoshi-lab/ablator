"""issue #383: the default capability tasks are names lm-eval registers, and the three places that name the full
set agree. The registry check runs only where lm-eval is installed; the CI runners do not install it."""
import importlib.util
from pathlib import Path

import pytest
import yaml

from ablator.evaluate.capability import DEFAULT_TASKS

ROOT = Path(__file__).resolve().parents[1]


def test_the_full_set_is_named_the_same_in_the_code_the_config_and_the_help():
    config = yaml.safe_load((ROOT / "configs" / "eval" / "default.yaml").read_text(encoding="utf-8"))
    assert config["capability"]["tasks"] == DEFAULT_TASKS
    assert f"full set: {','.join(DEFAULT_TASKS)}" in (ROOT / "src" / "ablator" / "cli.py").read_text(encoding="utf-8")
    # The dataset config name is not a task lm-eval can match.
    assert "gpqa_diamond" not in DEFAULT_TASKS


@pytest.mark.skipif(importlib.util.find_spec("lm_eval") is None, reason="lm-eval is not installed here")
def test_every_default_task_is_one_lm_eval_registers():
    from lm_eval.tasks import TaskManager

    known = set(TaskManager().all_tasks)
    assert [task for task in DEFAULT_TASKS if task not in known] == []
