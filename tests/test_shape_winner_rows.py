"""issue #503: after a shape search, the final edit reads the winner's rows, not the rows the last shape trial put.

CPU only with no model: the outer shape search is the real one over 8 layers and a stored per-layer stack of 9
rows, and each shape's strength search is a stub that returns one trial. A trial that read one row per layer
refuses more, so a one-row winner can follow a `per_layer` trial that ran last.
"""
import random

import torch

from ablator import cli
from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit import search as S


class Shape(S.StrengthSearch):
    def __init__(self, seed):
        self.num_layers, self.m_tests, self.search_sampler, self.seed_from = 8, 1, "binary", []
        self._rng = random.Random(seed)
        self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
        self.degeneration_gate, self.energy_budget, self.max_new_tokens = None, None, 8
        self.capability_gate, self.capability = None, PromptSet("c", ["x"])
        self._base_capability_nll, self._scored_stop = 1.0, {}
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)
        self.selection_rule = scorers.resolve_rule(None, self.scorers["objectives"], energy_budget=None,
                                                   measures_read_as_the_default=True)
        self.modes = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None

    def _read_fused_names(self):
        pass

    def _restore(self):
        pass

    def _new_trace(self):
        return S.SearchTrace()

    def run(self, direction, base_model, alpha_max=1.0, iterations=5):
        per_layer = self.rows_by_layer is not None
        self.modes.append("per_layer" if per_layer else "one row")
        self.trace = S.SearchTrace()
        t = {"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.1,
             "refusal_rate": 0.9 if per_layer else 0.1, "judged_n": 10, "kl_ok": True, "over_ok": True,
             "capability_ok": True, "energy_ok": True, "degeneration_ok": True, "at_ceiling": False,
             "energy_removed": 0.0, "capability_excess": 0.0}
        self.trace.trials.append(t)
        return {"alpha_attn": 0.5, "alpha_mlp": 0.0, "chosen": t, "non_monotonic": False}


def test_a_one_row_winner_after_a_per_layer_trial_reads_no_rows_per_layer():
    for seed in range(200):
        search = Shape(seed)
        result = search.run_shape_search(torch.randn(9, 16), None, n_trials=4, seed=seed,
                                         acquisitions=("single_layer", "per_layer"), stored_as="per_layer_stack")
        if search.modes[-1] == "per_layer" and "one row" in search.modes:
            break
    else:
        raise AssertionError("no seed put a per_layer trial last behind a one-row trial")
    assert result["acquisition"]["mode"] != "per_layer", result["acquisition"]
    assert search.rows_by_layer is None
    assert cli.final_rows_by_layer(result, search.rows_by_layer) is None


def test_a_run_with_no_shape_search_reads_the_searcher_rows():
    rows = {0: 1, 1: 2}
    assert cli.final_rows_by_layer({"alpha_attn": 0.5}, rows) == rows
    assert cli.final_rows_by_layer({"rows_by_layer_of_winner": rows}, None) == rows
