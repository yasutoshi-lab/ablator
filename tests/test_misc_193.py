"""Small cleanups from issue #193: shape-search normalization, generation kwargs, the mapping names. CPU only."""

from __future__ import annotations

import torch


def test_the_shape_search_normalizes_a_basis_row_by_row():
    from ablator.edit.search import StrengthSearch

    search = object.__new__(StrengthSearch)
    search._restore = lambda: None
    search._scorer_record = lambda trials: {}
    search._scored_stop = {}
    search.multi_start, search.search_sampler, search.tpe_trials = False, "binary", 0
    # The shape search names the count the caller gave it, so a run built without `__init__` has to carry one.
    search.m_tests = 1
    search.num_layers = 2  # the basis is a span, not a stack, so the count is named as the shape
    basis = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
    search.run_shape_search(basis, None, n_trials=0)
    assert torch.allclose(search.direction.norm(dim=-1), torch.ones(2))


def test_generation_kwargs_read_numbers_as_numbers():
    from ablator.config import parse_gen_kwargs

    parsed = parse_gen_kwargs("max_new_tokens=1024 temperature=0.7 top_k=-1 do_sample=False name=greedy x=nan")
    assert parsed == {"max_new_tokens": 1024, "temperature": 0.7, "top_k": -1, "do_sample": False,
                      "name": "greedy", "x": "nan"}
    assert isinstance(parsed["max_new_tokens"], int) and isinstance(parsed["temperature"], float)


def test_the_mapping_names_are_spelled_and_offered_by_the_cli():
    from ablator import cli
    from ablator.extract import routing

    assert routing.MAPPINGS == ("difference", "smoothed_ratio", "weighted_mean")
    assert not hasattr(routing, "MAPINGS")
    parser = cli.build_parser()
    actions = [a for sub in parser._subparsers._group_actions for p in sub.choices.values()
               for a in p._actions if "--mapping" in a.option_strings]
    assert actions and all(tuple(a.choices) == routing.MAPPINGS for a in actions)
