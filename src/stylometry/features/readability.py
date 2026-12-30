"""Classic readability formulas, used as style features and not as judgements.

Formulas and references are in ``docs/features.md``. All of them were
calibrated on passages of about 100 words or more: below that, expect noise.
"""

from math import sqrt
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._resources import familiar_words, load_word_set
from stylometry.features.base import FeatureExtractor
from stylometry.features.syllables import count_syllables

_KEYS = (
    "flesch_reading_ease",
    "flesch_kincaid_grade",
    "gunning_fog",
    "coleman_liau",
    "automated_readability_index",
    "dale_chall_approx",
    "linsear_write",
    "smog",
)
_SUFFIXES = ("'s", "s", "es", "d", "ed", "ing", "ly", "er", "est")


class ReadabilityExtractor(FeatureExtractor):
    """Computes eight readability scores.

    ``dale_chall_approx`` uses this project's own list of 3,000 widespread
    words, not the published Dale-Chall list: do not read it as a grade.
    """

    name: ClassVar[str] = "readability"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the readability scores of ``document``."""
        words = document.words
        if not words:
            return dict.fromkeys(_KEYS, 0.0)
        total = len(words)
        sentences = len(document.sentences)
        syllables = [count_syllables(word) for word in words]
        letters = sum(map(len, words))
        hard = sum(n >= 3 for n in syllables)
        # Gunning leaves out proper names and hyphenated compounds.
        complex_words = sum(
            n >= 3 and word[0].islower() and "-" not in word
            for word, n in zip(words, syllables, strict=True)
        )
        sentence_length = total / sentences
        syllables_per_word = sum(syllables) / total
        difficult = 100 * sum(not is_familiar(word) for word in words) / total
        linsear = (total + 2 * hard) / sentences
        scores = (
            206.835 - 1.015 * sentence_length - 84.6 * syllables_per_word,
            0.39 * sentence_length + 11.8 * syllables_per_word - 15.59,
            0.4 * (sentence_length + 100 * complex_words / total),
            5.88 * letters / total - 29.6 * sentences / total - 15.8,
            4.71 * letters / total + 0.5 * sentence_length - 21.43,
            0.1579 * difficult + 0.0496 * sentence_length + (3.6365 if difficult > 5 else 0.0),
            linsear / 2 if linsear > 20 else (linsear - 2) / 2,
            1.0430 * sqrt(30 * hard / sentences) + 3.1291,
        )
        return dict(zip(_KEYS, scores, strict=True))


def is_familiar(word: str) -> bool:
    """Tell whether a word, or its stem, is among the 3,000 most widespread.

    Capitalised words and numbers count as familiar, since names are not a
    matter of vocabulary; so does the first word of every sentence.
    """
    if not word.islower():
        return True
    known = familiar_words()
    if word in known or word in load_word_set("function_words"):
        return True
    for suffix in _SUFFIXES:
        if word.endswith(suffix):
            stem = word.removesuffix(suffix)
            if len(stem) > 2 and (stem in known or f"{stem}e" in known):
                return True
    return all(part in known for part in word.split("-")) if "-" in word else False
