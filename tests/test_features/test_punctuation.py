import pytest

from stylometry.document import Document
from stylometry.features.punctuation import PunctuationExtractor


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a, b; c: d.", {"comma": 1, "semicolon": 1, "colon": 1, "period": 1}),
        ("a! b? c", {"exclamation": 1, "question": 1}),
        ("paid 1,000 at 7:30 for 3.14", {}),
        ("in 1990, then 2000.", {"comma": 1, "period": 1}),
        ("well-known fact", {}),
        ("a — b c–d", {"dash": 2}),
        ("aa -- bb", {"dash": 1}),
        ("wait... what… no", {"ellipsis": 2}),
        ("a (b) [c]", {"parenthesis": 2}),
        ('“a” "b" don’t', {"quote": 4}),
    ],
)
def test_marks(text, expected):
    extractor = PunctuationExtractor()
    document = Document(text)
    found = {
        key.removesuffix("_rate"): round(value * len(document.words))
        for key, value in extractor.extract_document(document).items()
        if key.endswith("_rate") and value
    }
    assert found == expected


def test_diversity_and_ratio():
    features = PunctuationExtractor().extract("a, b. c, d.")
    assert features["punctuation_diversity"] == pytest.approx(1.0)
    assert features["comma_to_period_ratio"] == pytest.approx(1.0)


def test_empty_text_has_same_keys_and_zeros(sample_text):
    extractor = PunctuationExtractor()
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}
