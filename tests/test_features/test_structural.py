import pytest

from stylometry.features.structural import StructuralExtractor


def extract(text):
    return StructuralExtractor().extract(text)


def test_known_values():
    features = extract('"Come in," he said.\n\nOne two (three four). Five six.')
    assert features["paragraph_count"] == 2.0
    assert features["avg_paragraph_length"] == pytest.approx(5.0)
    assert features["paragraph_length_std"] == pytest.approx(1.0)
    assert features["avg_sentences_per_paragraph"] == pytest.approx(1.5)
    assert features["dialog_ratio"] == pytest.approx(1 / 2)
    assert features["quote_ratio"] == pytest.approx(2 / 10)
    assert features["parenthetical_ratio"] == pytest.approx(2 / 10)


def test_typographic_quotes_and_unclosed_speech():
    assert extract("“One two” three four")["quote_ratio"] == pytest.approx(0.5)
    assert extract("“One two\n\nthree four")["quote_ratio"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("text", "key", "expected"),
    [
        ("- one\n- two", "has_bullet_points", 1.0),
        ("• one\r\n• two", "has_bullet_points", 1.0),
        ("- Hello, he said.", "has_bullet_points", 0.0),
        ("1. one\n2. two", "has_numbered_lists", 1.0),
        ("a) one\nb) two", "has_numbered_lists", 1.0),
        ("J. Smith said so.", "has_numbered_lists", 0.0),
        ("## Title\ntext", "has_headers", 1.0),
        ("**Title:**\ntext", "has_headers", 1.0),
        ("#hashtag", "has_headers", 0.0),
    ],
)
def test_layout_flags(text, key, expected):
    assert extract(text)[key] == expected


def test_empty_text_has_same_keys_and_zeros(sample_text):
    assert list(extract("")) == list(extract(sample_text))
    assert set(extract("").values()) == {0.0}
