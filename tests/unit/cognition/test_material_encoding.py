"""Wire compatibility of Sophia's material encoder with the installed text codec."""

import pytest
import torch
from cliste.codecs.text import read_utf8, utf8_vectors

from sophia.cognition.experience import WIDTH, _encode_material, vector_bytes

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a" * 31,
        "b" * 32,
        "x" * 62,
        "a" * 30 + "é" + "b" * 29 + "水" + "c" * 28 + "🌧",
        "🙂" * 23 + "\x00" + "e\u0301" * 12 + "\n",
        "".join(chr(i) for i in range(128)),
        "αβγ\u2028☘\U0010ffff" * 29,
        "Longer material with repeated rows. " * 64,
    ],
)
def test_material_matches_cliste_bytes_and_decodes(text):
    actual = _encode_material(text)
    assert vector_bytes(actual) == vector_bytes(utf8_vectors(text, dim=WIDTH))
    assert read_utf8(actual) == text


def test_all_final_row_lengths_and_independent_results():
    for tail in range(1, 32):
        text = "x" * 31 + "y" * tail
        actual = _encode_material(text)
        expected = vector_bytes(utf8_vectors(text, dim=WIDTH))
        assert vector_bytes(actual) == expected
        actual.zero_()
        assert vector_bytes(_encode_material(text)) == expected


def test_bad_input_after_a_full_row_still_fails():
    with pytest.raises(UnicodeEncodeError):
        _encode_material("z" * 31 + "\ud800")


def test_only_position_keys_are_reused():
    one = _encode_material("a" * 31 + "b" * 31)
    two = _encode_material("b" * 31 + "a" * 31)
    assert not torch.equal(one, two)
    assert torch.equal(one.flip(0), two)
