"""Surface regularities often reported in machine-generated text.

None of these is evidence on its own: careful human prose, translations and
texts by non-native writers show them too. They only mean something inside a
model evaluated on texts of the same genre.
"""

import re
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from math import log2
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._layout import bullet_lines, numbered_lines
from stylometry.features._resources import (
    common_words,
    count_phrases,
    frequency_per_million,
    is_rare,
    load_word_set,
)
from stylometry.features._stats import coefficient_of_variation, mean, ratio, std
from stylometry.features.base import FeatureExtractor
from stylometry.utils.text_utils import tokenize_words

SURPRISAL_WINDOW = 20
REPETITION_NEAR = 25
REPETITION_FAR = 100

# One match per visible emoji: skin tones, joiners and flags do not add up.
_PICTOGRAM = "[\U0001f300-\U0001f3fa\U0001f400-\U0001faff\u2600-\u27bf]"
_MODIFIER = "[\U0001f3fb-\U0001f3ff\ufe0f]"
_EMOJI = re.compile(
    f"[\U0001f1e6-\U0001f1ff]{{2}}|{_PICTOGRAM}{_MODIFIER}*(?:\u200d{_PICTOGRAM}{_MODIFIER}*)*"
)


class AiMarkerExtractor(FeatureExtractor):
    """Measures uniformity, stock phrases, repetition and predictability.

    ``surprisal_*`` come from the word frequencies shipped with the package,
    without any context. They are not the perplexity of a language model.
    """

    name: ClassVar[str] = "ai_markers"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the markers of ``document``."""
        words = document.lower_words
        total = len(words)
        lines = sum(bool(line.strip()) for line in document.text.splitlines())
        listed = bullet_lines(document.text) + numbered_lines(document.text)
        surprisals = [mean(chunk) for chunk in _windows([surprisal(word) for word in words])]
        return {
            "sentence_length_cv": coefficient_of_variation(
                [len(sentence) for sentence in document.sentence_words]
            ),
            "paragraph_length_cv": coefficient_of_variation(
                [len(tokenize_words(paragraph)) for paragraph in document.paragraphs]
            ),
            "word_length_cv": coefficient_of_variation([len(word) for word in words]),
            "rare_word_burstiness": burstiness(
                [i for i, word in enumerate(document.words) if is_rare(word)]
            ),
            "hedge_ratio": ratio(count_phrases(words, "hedges"), total),
            "filler_ratio": ratio(count_phrases(words, "fillers"), total),
            "transition_ratio": ratio(count_phrases(words, "transitions"), total),
            "list_structure_ratio": ratio(listed, lines),
            "repetition_at_distance": repetition_at_distance(words),
            "emoji_ratio": ratio(len(_EMOJI.findall(document.text)), total),
            "surprisal_mean": mean(surprisals),
            "surprisal_variance": std(surprisals) ** 2,
        }


def burstiness(positions: Sequence[int]) -> float:
    """Burstiness (σ − μ) / (σ + μ) of the gaps (Goh & Barabási, 2008).

    -1 for perfectly regular spacing, 0 for random, towards 1 for clusters.
    Fewer than three gaps say nothing: 0.0.
    """
    gaps = [after - before for before, after in pairwise(positions)]
    if len(gaps) < 3:
        return 0.0
    return ratio(std(gaps) - mean(gaps), std(gaps) + mean(gaps))


def repetition_at_distance(
    lower_words: Sequence[str], near: int = REPETITION_NEAR, far: int = REPETITION_FAR
) -> float:
    """Share of content words already used between ``near`` and ``far`` words before.

    The window is bounded and only words with a full window behind them count,
    so the value does not grow with length. Texts under ``far`` words get 0.0.
    """
    function_words = load_word_set("function_words")
    last_seen: dict[str, list[int]] = {}
    repeated = examined = 0
    for index, word in enumerate(lower_words):
        if word in function_words:
            continue
        seen = last_seen.setdefault(word, [])
        if index >= far:
            examined += 1
            repeated += any(near <= index - position <= far for position in seen)
        seen.append(index)
    return ratio(repeated, examined)


def surprisal(lower_word: str) -> float:
    """Bits of information of a word, given its general frequency.

    Words out of the list get the frequency of its rarest entry.
    """
    return -log2((frequency_per_million(lower_word) or _floor_frequency()) / 1e6)


@lru_cache
def _floor_frequency() -> float:
    return min(common_words().values())


def _windows(values: Sequence[float]) -> list[Sequence[float]]:
    # A shorter last window would be noisier than the others: it is dropped.
    last = len(values) - SURPRISAL_WINDOW + 1
    return [values[i : i + SURPRISAL_WINDOW] for i in range(0, last, SURPRISAL_WINDOW)]
