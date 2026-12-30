import sys

import pytest
from sklearn.exceptions import NotFittedError

from stylometry.document import Document
from stylometry.features import pos_patterns
from stylometry.features.pos_patterns import UNIVERSAL_TAGS, PosPatternExtractor


def fake_tagger(text):
    """Tag words by length, one sentence per line."""
    tags = {1: "DET", 2: "VERB", 3: "NOUN"}
    return [[tags.get(len(word), "X") for word in line.split()] for line in text.splitlines()]


def test_patterns_by_hand():
    extractor = PosPatternExtractor(top_k=5, tagger=fake_tagger)
    extractor.fit([Document("a cat is\na dog")])
    features = extractor.extract("a cat is\na dog")
    assert features["DET_ratio"] == pytest.approx(2 / 5)
    assert features["DET-NOUN"] == pytest.approx(2 / 3)
    assert features["NOUN-VERB"] == pytest.approx(1 / 3)
    assert features["DET-NOUN-VERB"] == 1.0
    # No pattern across the line break.
    assert "VERB-DET" not in features


def test_contract_with_a_fake_tagger():
    extractor = PosPatternExtractor(tagger=fake_tagger)
    with pytest.raises(NotFittedError):
        extractor.extract("a cat")
    extractor.fit([Document("a cat is")])
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract("a cat is"))
    assert set(empty.values()) == {0.0}


def test_missing_spacy_names_the_extra(monkeypatch):
    pos_patterns._load_model.cache_clear()
    monkeypatch.setitem(sys.modules, "spacy", None)
    with pytest.raises(ImportError, match=r"stylometry-engine\[pos\].*spacy download"):
        PosPatternExtractor().fit([Document("a cat")])


def test_real_spacy():
    try:
        import spacy
    except ImportError as error:  # includes compiled files blocked by the system
        pytest.skip(f"spaCy cannot be imported: {error}")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("the spaCy model en_core_web_sm is not installed")
    pos_patterns._load_model.cache_clear()
    extractor = PosPatternExtractor().fit([Document("The old man saw a small boat. He smiled.")])
    features = extractor.extract("The old man saw a small boat.")
    assert features["DET_ratio"] > 0
    assert features["DET-ADJ"] > 0
    assert set(UNIVERSAL_TAGS) >= {key.split("-")[0] for key in extractor.bigrams_}
