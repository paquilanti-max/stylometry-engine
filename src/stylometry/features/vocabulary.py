"""Vocabulary richness.

Notation: N words, V distinct words, V_i words occurring exactly i times.
Most of these indices still drift with N; Tweedie & Baayen (1998), "How
Variable May a Constant Be?", Computers and the Humanities 32, measure it.
"""

from collections import Counter
from collections.abc import Sequence
from math import log
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._resources import is_rare, load_word_set
from stylometry.features._stats import mean, ratio
from stylometry.features.base import FeatureExtractor

MATTR_WINDOW = 50
_BRUNET_EXPONENT = 0.165


class VocabularyExtractor(FeatureExtractor):
    """Measures the variety and rarity of the vocabulary."""

    name: ClassVar[str] = "vocabulary"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the vocabulary features of ``document``."""
        words = document.lower_words
        total = len(words)
        counts = Counter(words)
        distinct = len(counts)
        spectrum = Counter(counts.values())
        function_words = load_word_set("function_words")
        functional = sum(counts[word] for word in counts.keys() & function_words)
        numeric = sum(count for word, count in counts.items() if word[0].isdigit())
        # Capitalised words are skipped: names would pass for rare vocabulary.
        lowercase = [word for word in document.words if word.islower()]
        return {
            "type_token_ratio": ratio(distinct, total),
            "mattr": mattr(words),
            "hapax_legomena_ratio": ratio(spectrum[1], distinct),
            "hapax_dislegomena_ratio": ratio(spectrum[2], distinct),
            "yules_k": yules_k(counts),
            "simpsons_diversity": simpsons_diversity(counts),
            "honores_r": honores_r(counts),
            "brunets_w": brunets_w(counts),
            "function_word_ratio": ratio(functional, total),
            "content_word_ratio": ratio(total - functional - numeric, total),
            "rare_word_ratio": ratio(sum(is_rare(word) for word in lowercase), len(lowercase)),
            "top_10_word_coverage": ratio(sum(n for _, n in counts.most_common(10)), total),
        }


def mattr(words: Sequence[str], window: int = MATTR_WINDOW) -> float:
    """Moving-average type-token ratio (Covington & McFall, 2010).

    The mean type-token ratio of every run of ``window`` words. Texts shorter
    than the window get their plain type-token ratio.
    """
    if len(words) <= window:
        return ratio(len(set(words)), len(words))
    inside = Counter(words[:window])
    distinct = [len(inside)]
    for entering, leaving in zip(words[window:], words, strict=False):
        inside[entering] += 1
        inside[leaving] -= 1
        if not inside[leaving]:
            del inside[leaving]
        distinct.append(len(inside))
    return mean(distinct) / window


def yules_k(counts: Counter[str]) -> float:
    """Yule's characteristic K = 10⁴ (Σ i² V_i − N) / N². Higher is poorer."""
    total = counts.total()
    return ratio(1e4 * (sum(n * n for n in counts.values()) - total), total * total)


def simpsons_diversity(counts: Counter[str]) -> float:
    """Probability that two words drawn without replacement differ."""
    total = counts.total()
    if total < 2:
        return 0.0
    return 1.0 - sum(n * (n - 1) for n in counts.values()) / (total * (total - 1))


def honores_r(counts: Counter[str]) -> float:
    """Honoré's R = 100 ln N / (1 − V₁/V); 0.0 when every word is a hapax."""
    if not counts:
        return 0.0
    hapax_share = sum(n == 1 for n in counts.values()) / len(counts)
    return ratio(100 * log(counts.total()), 1 - hapax_share)


def brunets_w(counts: Counter[str]) -> float:
    """Brunet's W = N^(V^−0.165). Lower is richer."""
    if not counts:
        return 0.0
    return float(counts.total() ** (len(counts) ** -_BRUNET_EXPONENT))
