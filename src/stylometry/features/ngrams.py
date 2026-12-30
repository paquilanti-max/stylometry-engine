"""Relative frequencies of character n-grams, frequent words, function words."""

from collections import Counter
from collections.abc import Sequence
from typing import ClassVar, Self

from sklearn.exceptions import NotFittedError

from stylometry.document import Document
from stylometry.features._ranking import checked_top_k, most_frequent
from stylometry.features._resources import load_words
from stylometry.features._stats import entropy, ratio
from stylometry.features.base import FeatureExtractor


class CharNgramExtractor(FeatureExtractor):
    r"""Character n-grams, spaces and punctuation included.

    The vocabulary holds, for each size, the ``top_k`` n-grams with the
    highest mean relative frequency in the training documents. Runs of white
    space become one space. In feature names a space is written ``_``, a
    literal underscore ``\_`` and a backslash ``\\``.

    Args:
        sizes: Lengths of the n-grams.
        top_k: Vocabulary size for each length.
        lowercase: Whether to ignore case.
    """

    name: ClassVar[str] = "char_ngrams"

    def __init__(
        self, sizes: Sequence[int] = (2, 3, 4), top_k: int = 200, lowercase: bool = True
    ) -> None:
        if not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes):
            raise ValueError(f"sizes must be distinct positive integers, got {sizes}")
        self.sizes = tuple(sizes)
        self.top_k = checked_top_k(top_k)
        self.lowercase = lowercase
        self.vocabulary_: dict[int, tuple[str, ...]] | None = None

    def fit(self, documents: Sequence[Document]) -> Self:
        """Learn the most frequent n-grams of each size."""
        texts = [self._normalise(document.text) for document in documents]
        self.vocabulary_ = {
            size: most_frequent((_ngrams(text, size) for text in texts), self.top_k)
            for size in self.sizes
        }
        return self

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the n-gram frequencies of ``document`` and their entropies."""
        if self.vocabulary_ is None:
            raise NotFittedError("CharNgramExtractor must be fitted before extracting")
        text = self._normalise(document.text)
        features: dict[str, float] = {}
        for size, vocabulary in self.vocabulary_.items():
            counts = _ngrams(text, size)
            total = counts.total()
            features[f"entropy_{size}"] = entropy(counts.values())
            features.update(
                (f"{size}gram_{_escape(ngram)}", ratio(counts[ngram], total))
                for ngram in vocabulary
            )
        return features

    def _normalise(self, text: str) -> str:
        collapsed = " ".join(text.split())
        return collapsed.lower() if self.lowercase else collapsed


class MostFrequentWordExtractor(FeatureExtractor):
    """Relative frequencies of the ``top_k`` words of the training documents.

    The input Burrows' Delta expects. Beyond the first hundred or so, frequent
    words start to carry the topic along with the style.

    Args:
        top_k: Vocabulary size.
    """

    name: ClassVar[str] = "mfw"

    def __init__(self, top_k: int = 150) -> None:
        self.top_k = checked_top_k(top_k)
        self.vocabulary_: tuple[str, ...] | None = None

    def fit(self, documents: Sequence[Document]) -> Self:
        """Learn the most frequent words."""
        self.vocabulary_ = most_frequent(
            (Counter(document.lower_words) for document in documents), self.top_k
        )
        return self

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the frequency of each learned word in ``document``."""
        if self.vocabulary_ is None:
            raise NotFittedError("MostFrequentWordExtractor must be fitted before extracting")
        return _word_frequencies(document, self.vocabulary_)


class FunctionWordExtractor(FeatureExtractor):
    """Relative frequencies of a fixed list of English function words.

    Nothing is learned: columns are the same for every corpus, and depend far
    less on the topic than the most frequent words.
    """

    name: ClassVar[str] = "function_words"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the frequency of each function word in ``document``."""
        return _word_frequencies(document, load_words("function_words"))


def _ngrams(text: str, size: int) -> Counter[str]:
    return Counter([text[start : start + size] for start in range(len(text) - size + 1)])


def _word_frequencies(document: Document, vocabulary: Sequence[str]) -> dict[str, float]:
    counts = Counter(document.lower_words)
    total = counts.total()
    return {word: ratio(counts[word], total) for word in vocabulary}


def _escape(ngram: str) -> str:
    return ngram.replace("\\", "\\\\").replace("_", "\\_").replace(" ", "_")
