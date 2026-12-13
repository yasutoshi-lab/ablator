"""ablator's reading of a generation config held against the pinned lm-eval's own (issue #817).

The harness's reading is the one a run goes by; ablator keeps its own for a venv with no lm-eval. Each row names an
input, what lm-eval 0.4.13 reads, and what ablator's reading answers, so a pin that moves the harness, or a change
to ablator's reading, shows up here as a row that no longer holds. The rows that differ are the ones ablator reads
more strictly: its budget check refuses them before the harness runs.
"""
from __future__ import annotations

import pytest

from ablator import config

lm_eval = pytest.importorskip("lm_eval", reason="the venv holds no lm-eval (run.sh --with-capability installs it)")

from ablator_plugin import lm_eval as plugin

SAME = object()

# (tokens, what the harness reads, what ablator reads where it differs)
ROWS = [
    (["max_new_tokens=64", "temperature=0"], {"max_new_tokens": 64, "temperature": 0}, SAME),
    (["max_new_tokens=64,temperature=0"], {"max_new_tokens": 64, "temperature": 0}, SAME),
    (["do_sample=False", "temperature=0"], {"do_sample": False, "temperature": 0}, SAME),
    (["temperature=1e-3"], {"temperature": 0.001}, SAME),
    (['{"max_new_tokens":512}'], {"max_new_tokens": 512}, SAME),
    (["max_new_tokens=None"], {"max_new_tokens": None}, {"max_new_tokens": "None"}),
    (['max_new_tokens="123"'], {"max_new_tokens": "123"}, {"max_new_tokens": '"123"'}),
    (["max_new_tokens=1e3"], {"max_new_tokens": 1000.0}, SAME),
    (['stop=["\\n\\n"],max_new_tokens=64'], {"stop": ["\n\n"], "max_new_tokens": 64},
     {"stop": '["\\n\\n"]', "max_new_tokens": 64}),
    (["top_k=-1", "max_new_tokens=-5"], {"top_k": -1.0, "max_new_tokens": -5.0}, {"top_k": -1, "max_new_tokens": -5}),
]


@pytest.mark.parametrize(("tokens", "harness", "ablator"), ROWS)
def test_the_harness_and_ablator_read_a_config_as_the_table_names(tokens, harness, ablator):
    assert plugin.cli_gen_kwargs(tokens) == harness
    assert config.parse_gen_kwargs(" ".join(tokens)) == (harness if ablator is SAME else ablator)


@pytest.mark.parametrize(("tokens", "cap"), [
    (["max_new_tokens=64"], 64),
    (["max_gen_toks=32", "max_new_tokens=64"], 32),
    (['max_new_tokens="123"'], 123),
    (["max_new_tokens=1e3"], 1000),
    (["temperature=0"], None),
])
def test_the_cap_is_the_one_the_harness_runs_under(tokens, cap):
    gen = plugin.cli_gen_kwargs(tokens)
    assert plugin.cap(gen, "hf") == cap
    assert plugin.cap(gen, "vllm") == cap


def test_a_backend_that_reads_the_cap_in_its_own_request_code_is_not_answered_here():
    assert plugin.cap({"max_tokens": 64}, "local-completions") is None
    # ablator's own rule answers for it
    assert config.harness_cap({"max_tokens": 64}, "local-completions") == 64


def test_the_run_reads_the_config_through_the_harness_when_it_can():
    assert config.harness_gen_kwargs(['max_new_tokens="123"']) == {"max_new_tokens": "123"}
    assert config.harness_cap(config.harness_gen_kwargs(['max_new_tokens="123"']), "hf") == 123


@pytest.mark.parametrize("tokens", [["temperature=0"], ["temperature=0.7"], ['temperature="0"'], ["temperature=-1"],
                                    ["temperature=nan"], ["do_sample=True", "temperature=0.5"],
                                    ["do_sample=False", "temperature=0.7"]])
def test_the_hugging_face_decoding_is_read_as_the_harness_normalizes_it(tokens):
    from lm_eval.models.utils import normalize_gen_kwargs

    gen = plugin.cli_gen_kwargs(tokens)
    assert config.greedy_from(gen, "hf", complete=True) is (not normalize_gen_kwargs(dict(gen))["do_sample"])
