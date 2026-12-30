"""Sentence-level features: length, mood, clauses, openings, passive voice.

Everything here is a heuristic on words, not a parse. The counts are wrong on
individual sentences; compared between texts, they are consistently wrong.
"""

from collections import Counter
from itertools import pairwise
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._resources import load_word_set
from stylometry.features._stats import mean, ratio, std
from stylometry.features.base import FeatureExtractor

SHORT_SENTENCE = 8
LONG_SENTENCE = 30

# "that" and "as" are left out: most of their uses do not open a clause.
_SUBORDINATORS = frozenset(
    """
    although because if lest since though unless until when whenever where whereas wherever
    whether which while whilst who whom whose why after before once
    """.split()
)
_COORDINATORS = frozenset("and but or so yet nor".split())
_SUBJECTS = frozenset("i you he she it we they there this".split())
_BE = frozenset("am is are was were be been being".split())
_BETWEEN = frozenset("not never always often also just only even still already then soon".split())
_NOT_PARTICIPLES = frozenset(
    "need indeed speed seed feed deed bed red hundred sacred naked".split()
)


class SyntacticExtractor(FeatureExtractor):
    """Describes how sentences are built."""

    name: ClassVar[str] = "syntactic"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the syntactic features of ``document``."""
        sentences = [
            tuple(word.lower() for word in words) for words in document.sentence_words if words
        ]
        endings = [sentence.rstrip("\"'”’)]") for sentence in document.sentences]
        lengths = [len(words) for words in sentences]
        questions = [ending.endswith(("?", "?!")) for ending in endings]
        subordinators = [
            _count_subordinators(words, question)
            for words, question in zip(sentences, questions, strict=True)
        ]
        clauses = [
            1 + marks + _count_coordinated_clauses(words) + sentence.count(";")
            for words, marks, sentence in zip(
                sentences, subordinators, document.sentences, strict=True
            )
        ]

        def share(count: int) -> float:
            return ratio(count, len(sentences))

        return {
            "avg_sentence_length": mean(lengths),
            "sentence_length_std": std(lengths),
            "short_sentence_ratio": share(sum(n <= SHORT_SENTENCE for n in lengths)),
            "long_sentence_ratio": share(sum(n >= LONG_SENTENCE for n in lengths)),
            "question_ratio": share(sum(questions)),
            "exclamation_ratio": share(sum(ending.endswith("!") for ending in endings)),
            "avg_clause_count": mean(clauses),
            "subordination_ratio": share(sum(marks > 0 for marks in subordinators)),
            "sentence_opening_diversity": _distinct_pair_probability(
                [words[0] for words in sentences]
            ),
            "passive_voice_ratio": share(sum(is_passive(words) for words in sentences)),
        }


def is_passive(lower_words: tuple[str, ...]) -> bool:
    """Tell whether a form of *be* precedes a past participle.

    Up to two adverbs may stand in between. Adjectives that look like
    participles ("was tired") are wrongly counted; "got fired" is missed.
    """
    irregular = load_word_set("irregular_participles")
    for index, word in enumerate(lower_words):
        if word not in _BE and not _is_contracted_be(word):
            continue
        skipped = 0
        for candidate in lower_words[index + 1 : index + 4]:
            if candidate in irregular or (
                candidate.endswith("ed")
                and len(candidate) > 3
                and candidate not in _NOT_PARTICIPLES
            ):
                return True
            if candidate in _BETWEEN or candidate in _BE or candidate.endswith("ly"):
                skipped += 1
                if skipped <= 2:
                    continue
            break
    return False


def _is_contracted_be(word: str) -> bool:
    return word in {"isn't", "aren't", "wasn't", "weren't", "i'm"} or word.endswith("'re")


def _count_subordinators(words: tuple[str, ...], question: bool) -> int:
    # The first word of a question ("Who came?") is interrogative.
    start = 1 if question else 0
    return sum(word in _SUBORDINATORS for word in words[start:])


def _count_coordinated_clauses(words: tuple[str, ...]) -> int:
    return sum(
        first in _COORDINATORS and second in _SUBJECTS for first, second in pairwise(words[1:])
    )


def _distinct_pair_probability(items: list[str]) -> float:
    """Probability that two different positions hold different items."""
    total = len(items)
    same = sum(count * (count - 1) for count in Counter(items).values())
    return 1.0 - same / (total * (total - 1)) if total > 1 else 0.0
