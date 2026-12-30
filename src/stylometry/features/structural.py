"""Layout features: paragraphs, lists, headers, dialogue, asides."""

import re
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._layout import HEADER, bullet_lines, numbered_lines
from stylometry.features._stats import mean, ratio, std
from stylometry.features.base import FeatureExtractor
from stylometry.utils.text_utils import split_sentences, tokenize_words

# A quotation left open runs to the end of its paragraph, as in long speeches.
_QUOTED = re.compile(r"“[^”]*(?:”|$)|\"[^\"]*(?:\"|$)|«[^»]*(?:»|$)")
_PARENTHETICAL = re.compile(r"\([^()]*\)")
_DIALOGUE_OPENING = re.compile(r"[“\"«]|[—–]\s*\w|‘\w")


class StructuralExtractor(FeatureExtractor):
    """Describes how the text is laid out.

    ``paragraph_count`` is a count, not a rate: it leaks the length of the
    text. Compare texts of similar size, or drop the column.
    """

    name: ClassVar[str] = "structural"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the structural features of ``document``."""
        text = document.text.replace("\r\n", "\n")
        paragraphs = document.paragraphs
        words_per_paragraph = [len(tokenize_words(paragraph)) for paragraph in paragraphs]
        total_words = len(document.words)
        quoted = sum(_words_inside(_QUOTED, paragraph) for paragraph in paragraphs)
        aside = sum(_words_inside(_PARENTHETICAL, paragraph) for paragraph in paragraphs)
        dialogue = sum(bool(_DIALOGUE_OPENING.match(paragraph)) for paragraph in paragraphs)
        return {
            "paragraph_count": float(len(paragraphs)),
            "avg_paragraph_length": mean(words_per_paragraph),
            "paragraph_length_std": std(words_per_paragraph),
            "avg_sentences_per_paragraph": mean([len(split_sentences(p)) for p in paragraphs]),
            "has_bullet_points": float(bullet_lines(text) > 0),
            "has_numbered_lists": float(numbered_lines(text) > 0),
            "has_headers": float(bool(HEADER.search(text))),
            "dialog_ratio": ratio(dialogue, len(paragraphs)),
            "parenthetical_ratio": ratio(aside, total_words),
            "quote_ratio": ratio(quoted, total_words),
        }


def _words_inside(pattern: re.Pattern[str], paragraph: str) -> int:
    return sum(len(tokenize_words(match)) for match in pattern.findall(paragraph))
