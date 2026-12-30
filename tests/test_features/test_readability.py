from math import sqrt

import pytest

from stylometry.features.readability import ReadabilityExtractor, is_familiar

# 2 sentences, 10 words, 13 syllables, 41 letters, one word of 3+ syllables (beautiful).
TEXT = "The cat sat on the mat. It was very beautiful."


def test_formulas_by_hand():
    features = ReadabilityExtractor().extract(TEXT)
    letters, syllables = 35, 13
    assert features["flesch_reading_ease"] == pytest.approx(
        206.835 - 1.015 * 5 - 84.6 * syllables / 10
    )
    assert features["flesch_kincaid_grade"] == pytest.approx(
        0.39 * 5 + 11.8 * syllables / 10 - 15.59
    )
    assert features["gunning_fog"] == pytest.approx(0.4 * (5 + 10))
    assert features["coleman_liau"] == pytest.approx(5.88 * letters / 10 - 29.6 * 2 / 10 - 15.8)
    assert features["automated_readability_index"] == pytest.approx(
        4.71 * letters / 10 + 0.5 * 5 - 21.43
    )
    assert features["linsear_write"] == pytest.approx(((9 + 3) / 2 - 2) / 2)
    assert features["smog"] == pytest.approx(1.0430 * sqrt(30 / 2) + 3.1291)


def test_harder_text_scores_harder():
    hard = (
        "Notwithstanding considerable methodological heterogeneity, contemporary "
        "investigations consistently demonstrate substantial intergenerational persistence."
    )
    easy, difficult = (ReadabilityExtractor().extract(text) for text in (TEXT, hard))
    for key in easy:
        if key == "flesch_reading_ease":
            assert difficult[key] < easy[key]
        else:
            assert difficult[key] > easy[key]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("house", True),
        ("houses", True),
        ("making", True),
        ("it's", True),
        ("Zanzibar", True),
        ("42", True),
        ("perspicacious", False),
    ],
)
def test_familiar_words(word, expected):
    assert is_familiar(word) is expected


def test_empty_text_has_same_keys_and_zeros(sample_text):
    extractor = ReadabilityExtractor()
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}
