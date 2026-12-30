from collections import Counter
from math import log

import pytest

from stylometry.features.vocabulary import (
    VocabularyExtractor,
    brunets_w,
    honores_r,
    mattr,
    simpsons_diversity,
    yules_k,
)

COUNTS = Counter("aaabbcd")  # N=7, V=4, V1=2, V2=1, V3=1


def test_indices_by_hand():
    assert yules_k(COUNTS) == pytest.approx(1e4 * ((1 * 2 + 4 * 1 + 9 * 1) - 7) / 49)
    assert simpsons_diversity(COUNTS) == pytest.approx(1 - (3 * 2 + 2 * 1) / (7 * 6))
    assert honores_r(COUNTS) == pytest.approx(100 * log(7) / (1 - 2 / 4))
    assert brunets_w(COUNTS) == pytest.approx(7 ** (4**-0.165))


def test_undefined_indices_are_zero():
    assert honores_r(Counter("abc")) == 0.0
    assert simpsons_diversity(Counter("a")) == 0.0


def test_mattr_matches_its_definition():
    words = "a b a c d d a b e a c".split()
    windows = [words[i : i + 4] for i in range(len(words) - 3)]
    expected = sum(len(set(window)) / 4 for window in windows) / len(windows)
    assert mattr(words, 4) == pytest.approx(expected)
    assert mattr(["a", "a"], 4) == 0.5


def test_mattr_resists_length_where_ttr_does_not():
    words = [f"w{i * i % 97}" for i in range(4000)]
    assert mattr(words) == pytest.approx(mattr(words[:400]), rel=0.02)
    assert len(set(words)) / 4000 < 0.2 * len(set(words[:400])) / 400


def test_ratios():
    features = VocabularyExtractor().extract("The dog saw the zyzzyva. It's 42 Zanzibar")
    assert features["type_token_ratio"] == pytest.approx(7 / 8)
    assert features["function_word_ratio"] == pytest.approx(3 / 8)
    assert features["content_word_ratio"] == pytest.approx(4 / 8)
    # Lowercase words: dog, saw, the, zyzzyva.
    assert features["rare_word_ratio"] == pytest.approx(1 / 4)
    assert features["top_10_word_coverage"] == 1.0


def test_empty_text_has_same_keys_and_zeros(sample_text):
    extractor = VocabularyExtractor()
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}
