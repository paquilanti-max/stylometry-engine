"""Word-shape features: length, syllables, casing, contractions."""

import re
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._stats import mean, ratio, std
from stylometry.features.base import FeatureExtractor
from stylometry.features.syllables import count_syllables

_CONTRACTION = re.compile(r"(?:n't|'(?:s|re|ve|ll|d|m))$", re.IGNORECASE)


class LexicalExtractor(FeatureExtractor):
    """Describes the words themselves, regardless of their meaning.

    ``contraction_ratio`` also counts possessives (``Anna's``): telling them
    apart needs a syntactic analysis.
    """

    name: ClassVar[str] = "lexical"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the lexical features of ``document``."""
        words = document.words
        total = len(words)
        lengths = [len(word) for word in words]
        alphabetic = [word for word in words if word[0].isalpha()]
        syllables = [count_syllables(word) for word in alphabetic]

        def share(count: int) -> float:
            return ratio(count, total)

        return {
            "avg_word_length": mean(lengths),
            "word_length_std": std(lengths),
            "short_word_ratio": share(sum(length <= 3 for length in lengths)),
            "long_word_ratio": share(sum(length >= 10 for length in lengths)),
            "avg_syllables_per_word": mean(syllables),
            "monosyllabic_ratio": ratio(sum(n == 1 for n in syllables), len(syllables)),
            "polysyllabic_ratio": ratio(sum(n >= 3 for n in syllables), len(syllables)),
            "uppercase_word_ratio": share(sum(len(w) > 1 and w.isupper() for w in words)),
            "capitalized_word_ratio": share(sum(w[0].isupper() for w in words)),
            "numeric_token_ratio": share(sum(w[0].isdigit() for w in words)),
            "contraction_ratio": share(sum(bool(_CONTRACTION.search(w)) for w in words)),
        }
