"""The contract every feature extractor honours."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Self

from stylometry.document import Document


class FeatureExtractor(ABC):
    """Turns a text into a flat dictionary of named numbers.

    Contract:
        * the same keys, in the same order, for every text (once fitted);
        * every value is a finite float; undefined quantities are ``0.0``,
          so an empty text never raises;
        * rates and ratios rather than counts, so length does not leak in.

    Attributes:
        name: Short unique group name, used as a prefix by the pipeline.
    """

    name: ClassVar[str]

    def fit(self, documents: Sequence[Document]) -> Self:
        """Learn from training documents. Stateless extractors do nothing."""
        return self

    def extract(self, text: str) -> dict[str, float]:
        """Return the features of a raw text."""
        return self.extract_document(Document(text))

    @abstractmethod
    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the features of an already wrapped document."""
