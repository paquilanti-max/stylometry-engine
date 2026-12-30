"""A text and its segmentation, computed once and shared by all extractors."""

from dataclasses import dataclass
from functools import cached_property

from stylometry.utils.text_utils import split_paragraphs, split_sentences, tokenize_words


@dataclass(frozen=True)
class Document:
    """An immutable text with lazily computed words, sentences and paragraphs.

    Attributes:
        text: The raw text, exactly as given.
    """

    text: str

    @cached_property
    def words(self) -> tuple[str, ...]:
        """Words and numbers with their original case."""
        return tuple(tokenize_words(self.text))

    @cached_property
    def lower_words(self) -> tuple[str, ...]:
        """Lowercased :attr:`words`."""
        return tuple(word.lower() for word in self.words)

    @cached_property
    def sentences(self) -> tuple[str, ...]:
        """Sentences, terminal punctuation included."""
        return tuple(split_sentences(self.text))

    @cached_property
    def sentence_words(self) -> tuple[tuple[str, ...], ...]:
        """The words of each sentence."""
        return tuple(tuple(tokenize_words(sentence)) for sentence in self.sentences)

    @cached_property
    def paragraphs(self) -> tuple[str, ...]:
        """Blocks of text separated by blank lines."""
        return tuple(split_paragraphs(self.text))
