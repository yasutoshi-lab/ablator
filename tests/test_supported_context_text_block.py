"""The model's window is read from every block its config can put it on, the text block of a wrapper included, and
the tokenizer's length only when no block names one (issue #854). CPU only, on a directory the test writes."""

import json

from ablator import backend


def _model(tmp_path, config, tokenizer=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if tokenizer is not None:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return tmp_path


def test_a_wrapper_names_its_window_on_the_text_block(tmp_path):
    path = _model(tmp_path, {"architectures": ["SomeForConditionalGeneration"],
                             "text_config": {"max_position_embeddings": 131072}}, {"model_max_length": 655380})
    window, read_from = backend.supported_context(path)
    assert window == 131072
    assert "the text block" in read_from and "655380, which is not the window" in read_from


def test_the_top_level_is_read_first(tmp_path):
    path = _model(tmp_path, {"max_position_embeddings": 40960, "text_config": {"max_position_embeddings": 8192}},
                  {"model_max_length": 40960})
    window, read_from = backend.supported_context(path)
    assert window == 40960 and "on the config," in read_from and "not the window" not in read_from


def test_the_tokenizer_length_is_read_only_when_no_block_names_a_window(tmp_path):
    path = _model(tmp_path, {"text_config": {"hidden_size": 8}}, {"model_max_length": 2048})
    assert backend.supported_context(path) == (2048, backend.supported_context(path)[1])
    assert backend.supported_context(path)[1].startswith("tokenizer_config model_max_length")
