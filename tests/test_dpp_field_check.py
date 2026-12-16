from types import SimpleNamespace

import pytest

from scripts.portrait_val.dpp import field_check as fields
from scripts.portrait_val.dpp import visual_check as qc


def test_exact_answer_tokens_and_two_orders():
    def encode(s, add_special_tokens):
        assert not add_special_tokens
        return [ord(s)]

    tokenizer = SimpleNamespace(encode=encode, decode=lambda t: chr(t[0]))
    choices = fields.tokens(tokenizer)
    assert fields.digits([list(map(ord, s)) for s in ("0 1", "2 0")], choices) == ["01", "20"]
    with pytest.raises(ValueError, match="shape"):
        fields.digits([[48, 32, 49]], choices)
    with pytest.raises(ValueError, match="Constrained"):
        fields.digits([[48, 32, 49], [50, 33, 49]], choices)
    tokenizer.decode = lambda t: ""
    with pytest.raises(ValueError, match="round trip"):
        fields.tokens(tokenizer)


def test_question_scope_swapping_and_unreliable_replies():
    assert len(fields.questions(False)) == 8
    assert len(fields.questions(True)) == 6
    for n, prompt in enumerate(fields.questions(False), 1):
        assert next(s[2:] for s in qc.TASK.splitlines() if s.startswith(f"{n} ")) in prompt
    pairs = [["01", "10"], ["10", "01"], ["12", "22"]] + [["00", "00"]] * 3
    a, b = fields.votes(pairs, True)
    assert a == ["01100022", "10200022"]
    assert b == ["01200022", "10200022"]
    assert qc.stable(a, b, True) == [["gaze"], ["closure"]]
    with pytest.raises(ValueError, match="number of items"):
        fields.votes(pairs, False)
    with pytest.raises(ValueError, match="two digits"):
        fields.votes([["1", "0"]] * 8, False)
