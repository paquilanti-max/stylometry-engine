"""Part-of-speech patterns. The only extractor that needs spaCy."""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from typing import Any, ClassVar, Self

from sklearn.exceptions import NotFittedError

from stylometry.document import Document
from stylometry.features._ranking import checked_top_k, most_frequent
from stylometry.features._stats import entropy, ratio
from stylometry.features.base import FeatureExtractor

DEFAULT_MODEL = "en_core_web_sm"
UNIVERSAL_TAGS = (
    "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split()
)

Tagger = Callable[[str], Sequence[Sequence[str]]]


class PosPatternExtractor(FeatureExtractor):
    """Frequencies of universal part-of-speech tags and of their sequences.

    Patterns never cross a sentence boundary. The ``top_k`` bigrams and
    trigrams are learned from the training documents.

    Args:
        top_k: Vocabulary size, for bigrams and trigrams each.
        model: Name of the spaCy model, loaded on first use.
        tagger: Replaces spaCy: maps a text to the tags of each sentence.
    """

    name: ClassVar[str] = "pos"

    def __init__(
        self, top_k: int = 50, model: str = DEFAULT_MODEL, tagger: Tagger | None = None
    ) -> None:
        self.top_k = checked_top_k(top_k)
        self.model = model
        self.tagger = tagger
        self.bigrams_: tuple[str, ...] | None = None
        self.trigrams_: tuple[str, ...] | None = None

    def fit(self, documents: Sequence[Document]) -> Self:
        """Learn the most frequent tag bigrams and trigrams."""
        tagged = [self._tag(document) for document in documents]
        self.bigrams_ = most_frequent((_patterns(tags, 2) for tags in tagged), self.top_k)
        self.trigrams_ = most_frequent((_patterns(tags, 3) for tags in tagged), self.top_k)
        return self

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the tag and tag-pattern frequencies of ``document``."""
        if self.bigrams_ is None or self.trigrams_ is None:
            raise NotFittedError("PosPatternExtractor must be fitted before extracting")
        sentences = self._tag(document)
        tags = Counter(tag for sentence in sentences for tag in sentence)
        bigrams, trigrams = _patterns(sentences, 2), _patterns(sentences, 3)
        return {
            **{f"{tag}_ratio": ratio(tags[tag], tags.total()) for tag in UNIVERSAL_TAGS},
            **{key: ratio(bigrams[key], bigrams.total()) for key in self.bigrams_},
            **{key: ratio(trigrams[key], trigrams.total()) for key in self.trigrams_},
            "tag_entropy": entropy(tags.values()),
            "bigram_entropy": entropy(bigrams.values()),
            "trigram_entropy": entropy(trigrams.values()),
        }

    def _tag(self, document: Document) -> Sequence[Sequence[str]]:
        if self.tagger is not None:
            return self.tagger(document.text)
        # The model lives outside the instance: scikit-learn copies extractors
        # for every fold, and a copy of the model would cost seconds.
        parsed = _load_model(self.model)(document.text)
        return [[token.pos_ for token in s if token.pos_ != "SPACE"] for s in parsed.sents]


@lru_cache(maxsize=2)
def _load_model(name: str) -> Any:
    try:
        import spacy
    except ImportError as error:
        raise ImportError(
            "part-of-speech features need spaCy: pip install 'stylometry-engine[pos]' "
            f"then python -m spacy download {name} (original error: {error})"
        ) from error
    try:
        return spacy.load(name, exclude=["ner", "lemmatizer"])
    except OSError as error:
        raise ImportError(
            f"the spaCy model {name!r} is missing: python -m spacy download {name}"
        ) from error


def _patterns(sentences: Iterable[Sequence[str]], size: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    for tags in sentences:
        counts.update("-".join(tags[i : i + size]) for i in range(len(tags) - size + 1))
    return counts
