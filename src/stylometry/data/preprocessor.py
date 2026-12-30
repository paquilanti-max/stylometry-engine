"""Clean raw texts and cut them into comparable chunks."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from stylometry.data.loaders import Corpus
from stylometry.utils.text_utils import split_sentences, tokenize_words, word_spans

_QUOTES = str.maketrans(
    {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"', "‟": '"'}
)
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_SPACE_AROUND_BREAK = re.compile(r" ?\n ?")
_BLANK_LINES = re.compile(r"\n{3,}")
_SINGLE_BREAK = re.compile(r"(?<!\n)\n(?!\n)")
_GUTENBERG_START = re.compile(
    r"^\*{3} ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}[^\n]*$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_GUTENBERG_END = re.compile(
    r"^\*{3} ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE | re.MULTILINE
)


@dataclass(frozen=True)
class Preprocessor:
    """Configurable, idempotent text normalisation.

    Normalising removes evidence as well as noise: curly quotes or double
    spaces can identify an author, or merely the software they used. Hence
    every step is a switch, and quotes are left alone by default.

    Attributes:
        unicode_form: Unicode normalisation form, or ``None`` to skip it. NFC
            is lossless in practice; NFKC also rewrites ligatures and ``…``.
        normalize_quotes: Replace curly quotes and apostrophes by straight ones.
        normalize_whitespace: Unify line ends, collapse runs of spaces, keep at
            most one blank line.
        unwrap_lines: Join the lines of a paragraph, for hard-wrapped files.
    """

    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] | None = "NFC"
    normalize_quotes: bool = False
    normalize_whitespace: bool = True
    unwrap_lines: bool = False

    def __call__(self, text: str) -> str:
        """Return the normalised text."""
        if self.unicode_form:
            text = unicodedata.normalize(self.unicode_form, text)
        if self.normalize_quotes:
            text = text.translate(_QUOTES)
        if self.normalize_whitespace or self.unwrap_lines:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        if self.normalize_whitespace:
            text = _SPACE_AROUND_BREAK.sub("\n", _HORIZONTAL_SPACE.sub(" ", text))
            text = _BLANK_LINES.sub("\n\n", text).strip()
        if self.unwrap_lines:
            text = _SINGLE_BREAK.sub(" ", text)
        return text


def strip_gutenberg_boilerplate(text: str) -> str:
    """Return what lies between the Project Gutenberg START and END markers.

    Front matter that belongs to the book itself (title page, preface by
    somebody else, table of contents) is still there.

    Raises:
        ValueError: A marker is missing. Returning the text unchanged would
            let the licence pass for the author's prose.
    """
    start = _GUTENBERG_START.search(text)
    end = _GUTENBERG_END.search(text, start.end()) if start else None
    if start is None or end is None:
        raise ValueError("Project Gutenberg START/END markers not found")
    return text[start.end() : end.start()].strip()


def chunk_text(text: str, size: int, align: Literal["word", "sentence"] = "word") -> list[str]:
    """Cut a text into consecutive chunks, punctuation and layout preserved.

    Args:
        text: The text to cut.
        size: Number of words per chunk.
        align: ``word`` gives exactly ``size`` words and may cut a sentence;
            ``sentence`` ends each chunk at the first sentence end reached
            after ``size`` words.

    Returns:
        Full chunks only: a shorter remainder is dropped, because many
        features are unstable on short texts.
    """
    if size < 1:
        raise ValueError(f"size must be positive, got {size}")
    if align == "word":
        starts = [start for start, _ in word_spans(text)]
        # Cut where the next chunk's first word begins, so that each chunk
        # keeps the punctuation following its last word.
        cuts = [*starts, len(text)]
        return [
            text[cuts[i] : cuts[i + size]].strip() for i in range(0, len(starts) - size + 1, size)
        ]
    if align != "sentence":
        raise ValueError(f"align must be 'word' or 'sentence', got {align!r}")

    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks: list[str] = []
    position, chunk_start, words = 0, 0, 0
    for sentence in split_sentences(unified):
        position = unified.index(sentence, position) + len(sentence)
        words += len(tokenize_words(sentence))
        if words >= size:
            chunks.append(unified[chunk_start:position].strip())
            chunk_start, words = position, 0
    return chunks


def chunk_corpus(corpus: Corpus, size: int, align: Literal["word", "sentence"] = "word") -> Corpus:
    """Cut every text of a corpus; a chunk never spans two texts.

    Chunks inherit the author and source of their text. Texts shorter than
    ``size`` words disappear.
    """
    texts, authors, sources = [], [], []
    for text, author, source in zip(corpus.texts, corpus.authors, corpus.sources, strict=True):
        for chunk in chunk_text(text, size, align):
            texts.append(chunk)
            authors.append(author)
            sources.append(source)
    return Corpus(texts, authors, sources)
