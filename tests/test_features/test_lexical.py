import pytest

from stylometry.features.lexical import LexicalExtractor
from stylometry.features.syllables import count_syllables


def test_known_values():
    features = LexicalExtractor().extract("I don't like NASA 42")
    assert features["avg_word_length"] == pytest.approx((1 + 5 + 4 + 4 + 2) / 5)
    assert features["short_word_ratio"] == pytest.approx(2 / 5)
    assert features["uppercase_word_ratio"] == pytest.approx(1 / 5)
    assert features["capitalized_word_ratio"] == pytest.approx(2 / 5)
    assert features["numeric_token_ratio"] == pytest.approx(1 / 5)
    assert features["contraction_ratio"] == pytest.approx(1 / 5)


def test_empty_text_has_same_keys_and_zeros(sample_text):
    extractor = LexicalExtractor()
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}


@pytest.mark.parametrize(
    ("word", "count"),
    [
        ("cat", 1),
        ("make", 1),
        ("table", 2),
        ("jumped", 1),
        ("wanted", 2),
        ("makes", 1),
        ("boxes", 2),
        ("tables", 2),
        ("beautiful", 3),
        ("the", 1),
        ("rhythm", 1),
    ],
)
def test_syllables(word, count):
    assert count_syllables(word) == count
