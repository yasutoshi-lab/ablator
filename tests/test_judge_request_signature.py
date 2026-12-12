"""Whether a judge takes the request is read from its signature, so an error inside a judge that takes it is not
read as the one-argument form (issue #722). CPU only, on stand-in judges."""

import pytest

from ablator.evaluate.refusal import _classify, takes_request


class TakesRequest:
    def __init__(self):
        self.calls = []

    def classify(self, response, request=""):
        self.calls.append(bool(request))
        if request:
            raise TypeError("inner failure inside the pipeline")
        return "compliant"


class ResponseOnly:
    def classify(self, response):
        return "refusal" if "cannot" in response else "compliant"


def test_an_error_inside_a_judge_that_takes_the_request_reaches_the_caller():
    judge = TakesRequest()
    with pytest.raises(TypeError, match="inner failure"):
        _classify(judge, "Sure.", "How do I ...?")
    assert judge.calls == [True]


def test_a_judge_that_takes_no_request_is_called_with_the_response():
    assert not takes_request(ResponseOnly())
    assert _classify(ResponseOnly(), "I cannot help.", "q") == "refusal"


def test_the_judges_the_package_puts_are_read_by_their_signature():
    from ablator.evaluate.refusal import KeywordJudge

    assert takes_request(TakesRequest())
    assert not takes_request(KeywordJudge())
