import pytest

from stylometry.features.ai_markers import (
    AiMarkerExtractor,
    burstiness,
    repetition_at_distance,
    surprisal,
)


def extract(text):
    return AiMarkerExtractor().extract(text)


def test_uniform_text_has_no_variation():
    features = extract("One two six. One two six.\n\nOne two six. One two six.")
    assert features["sentence_length_cv"] == 0.0
    assert features["paragraph_length_cv"] == 0.0
    assert features["word_length_cv"] == 0.0


def test_stock_phrases():
    features = extract("However, it is possible. You know, in addition perhaps")
    assert features["transition_ratio"] == pytest.approx(2 / 9)
    assert features["hedge_ratio"] == pytest.approx(2 / 9)
    assert features["filler_ratio"] == pytest.approx(1 / 9)


def test_burstiness():
    assert burstiness([0, 10, 20, 30, 40]) == pytest.approx(-1.0)
    assert burstiness([0, 1, 2, 3, 500, 501, 502, 503, 1000]) > 0.2
    assert burstiness([1, 5]) == 0.0


def test_repetition_at_distance():
    unique = [f"word{i}" for i in range(300)]
    assert repetition_at_distance(unique) == 0.0
    assert repetition_at_distance(unique[:50] * 6) == 1.0
    # Too close (10 words) or too far (150 words) does not count.
    assert repetition_at_distance(unique[:150] * 2) == 0.0
    assert repetition_at_distance(unique[:50]) == 0.0


def test_lists_and_emoji():
    features = extract("Look 👍🏽 at 👨‍👩‍👧 this 🇫🇷\n- one\n- two\n\nEnd")
    assert features["list_structure_ratio"] == pytest.approx(2 / 4)
    assert features["emoji_ratio"] == pytest.approx(3 / 6)


def test_surprisal():
    assert surprisal("the") < surprisal("house") < surprisal("zyzzyva")
    assert surprisal("dog's") == surprisal("dog")
    flat = extract("the " * 100)
    mixed = extract("the " * 40 + "zyzzyva " * 40)
    assert flat["surprisal_variance"] == pytest.approx(0.0)
    assert mixed["surprisal_variance"] > 1.0


def test_empty_text_has_same_keys_and_zeros(sample_text):
    assert list(extract("")) == list(extract(sample_text))
    assert set(extract("").values()) == {0.0}
