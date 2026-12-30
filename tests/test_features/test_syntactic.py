import pytest

from stylometry.features.syntactic import SyntacticExtractor, is_passive


def test_known_values():
    text = 'He left because it rained. Did he? "Go!" She stayed, and she slept.'
    features = SyntacticExtractor().extract(text)
    assert features["avg_sentence_length"] == pytest.approx((5 + 2 + 1 + 5) / 4)
    assert features["short_sentence_ratio"] == 1.0
    assert features["long_sentence_ratio"] == 0.0
    assert features["question_ratio"] == pytest.approx(1 / 4)
    assert features["exclamation_ratio"] == pytest.approx(1 / 4)
    assert features["subordination_ratio"] == pytest.approx(1 / 4)
    assert features["avg_clause_count"] == pytest.approx((2 + 1 + 1 + 2) / 4)
    assert features["sentence_opening_diversity"] == 1.0


def test_repeated_openings_lower_diversity():
    features = SyntacticExtractor().extract("I ran. I fell. I slept. You laughed.")
    assert features["sentence_opening_diversity"] == pytest.approx(1 - 6 / 12)


def test_interrogative_word_is_not_a_subordinator():
    extractor = SyntacticExtractor()
    assert extractor.extract("Who came yesterday?")["subordination_ratio"] == 0.0
    assert extractor.extract("I know who came.")["subordination_ratio"] == 1.0


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("the letter was written by anna", True),
        ("the doors were not completely closed", True),
        ("it isn't known", True),
        ("he has been seen", True),
        ("she was happy", False),
        ("they are in need", False),
        ("he walked home", False),
        ("we were in the house he painted", False),
    ],
)
def test_passive(sentence, expected):
    assert is_passive(tuple(sentence.split())) is expected


def test_empty_text_has_same_keys_and_zeros(sample_text):
    extractor = SyntacticExtractor()
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}
