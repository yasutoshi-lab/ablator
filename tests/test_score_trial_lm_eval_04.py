"""`score_trial` reads lm-eval 0.4.x the way its API is (issue #265).

The harness is not installed on CI, so the modules are stand-ins written to the 0.4.13 signatures, read from its
source: `evaluator.evaluate(lm, task_dict, limit, samples, cache_requests, ...)` takes no `batch_size`, and
`get_task_dict` keys a group by a `ConfigurableGroup` whose equality against a string is not defined. No card and
no harness run are weighed.
"""

from __future__ import annotations

import sys
import types

from ablator.evaluate import capability


class ConfigurableGroup:
    def __init__(self, name):
        self._name = name

    @property
    def group_name(self):
        return self._name

    def __eq__(self, other):
        if isinstance(other, ConfigurableGroup):
            return self.group_name == other.group_name
        return NotImplemented

    def __hash__(self):
        return hash(self._name)


def _install(monkeypatch, calls):
    lm_eval = types.ModuleType("lm_eval")
    evaluator = types.ModuleType("lm_eval.evaluator")
    tasks = types.ModuleType("lm_eval.tasks")
    models = types.ModuleType("lm_eval.models")
    huggingface = types.ModuleType("lm_eval.models.huggingface")

    def evaluate(lm, task_dict, limit=None, samples=None, cache_requests=False, rewrite_requests_cache=False,
                 bootstrap_iters=100000, write_out=False, log_samples=True, system_instruction=None,
                 apply_chat_template=False, fewshot_as_multiturn=False, verbosity="INFO",
                 confirm_run_unsafe_code=False):
        calls.append({"limit": limit})
        return {"results": {"mmlu": {"acc,none": 0.5, "acc_stderr,none": 0.05, "alias": "mmlu"},
                            "gsm8k": {"exact_match,flexible-extract": 0.25}}}

    def get_task_dict(names, task_manager=None):
        return {ConfigurableGroup("mmlu"): {"mmlu_abstract_algebra": object()}, "gsm8k": object()}

    class HFLM:
        def __init__(self, pretrained=None, tokenizer=None, batch_size=None):
            self.batch_size = batch_size

    evaluator.evaluate = evaluate
    tasks.get_task_dict = get_task_dict
    huggingface.HFLM = HFLM
    lm_eval.evaluator, lm_eval.tasks, lm_eval.models = evaluator, tasks, models
    models.huggingface = huggingface
    for name, module in (("lm_eval", lm_eval), ("lm_eval.evaluator", evaluator), ("lm_eval.tasks", tasks),
                         ("lm_eval.models", models), ("lm_eval.models.huggingface", huggingface)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")


def test_the_trial_scores_on_0_4_and_reads_the_group_as_resolved(monkeypatch):
    calls = []
    _install(monkeypatch, calls)
    record = capability.score_trial(object(), types.SimpleNamespace(name_or_path="tok"), ["mmlu", "gsm8k"], 8)
    assert calls == [{"limit": 8}]
    assert record["tasks_resolved"] == ["mmlu", "gsm8k"]
    assert record["tasks_not_resolved"] == []
    assert record["score"] == round((0.5 + 0.25) / 2, 6)
