"""Synthetic authors: each draws words with their own frequencies."""

import numpy as np
import pytest

from stylometry.features.base import FeatureExtractor
from stylometry.features.lexical import LexicalExtractor
from stylometry.features.pipeline import FeaturePipeline

WORDS = ["the", "of", "and", "however", "sea", "moonlight", "it", "extraordinary", "I", "we"]


class WordRates(FeatureExtractor):
    """Relative frequency of ten fixed words."""

    name = "words"

    def extract_document(self, document):
        words = document.words
        return {word: words.count(word) / max(len(words), 1) for word in WORDS}


def write(author_seed, text_seed, length=150):
    """Return a text by the author numbered ``author_seed``."""
    taste = np.random.default_rng(author_seed).dirichlet(np.full(len(WORDS), 2.0))
    return " ".join(np.random.default_rng([author_seed, text_seed]).choice(WORDS, length, p=taste))


@pytest.fixture
def features():
    return FeaturePipeline([WordRates(), LexicalExtractor()])


@pytest.fixture
def author_text():
    return write


@pytest.fixture(scope="session")
def corpus():
    """Eight authors, eight texts each."""
    rows = [(write(a, t), f"author{a}") for a in range(8) for t in range(8)]
    return [text for text, _ in rows], [author for _, author in rows]
