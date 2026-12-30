"""Punctuation habits, per word. Typographic and ASCII variants count alike."""

import re
from typing import ClassVar

from stylometry.document import Document
from stylometry.features._stats import entropy, ratio
from stylometry.features.base import FeatureExtractor

_ELLIPSIS = re.compile(r"…|\.{3,}|\.(?:[ \u00a0]\.){2,}")
# Separators inside numbers and times (1,000 / 3.14 / 7:30) are not punctuation.
# A hyphen counts only when spaced: "well-known" and "1990-95" do not.
_MARKS: dict[str, re.Pattern[str]] = {
    "comma": re.compile(r"(?<!\d),|,(?!\d)"),
    "semicolon": re.compile(r";"),
    "colon": re.compile(r"(?<!\d):|:(?!\d)"),
    "period": re.compile(r"(?<!\d)\.|\.(?!\d)"),
    "exclamation": re.compile(r"!"),
    "question": re.compile(r"\?"),
    "dash": re.compile(r"—|(?<!\d)–|–(?!\d)|-{2,}|(?<=\s)-(?=\s)"),
    "parenthesis": re.compile(r"[(\[]"),
    # Single quotes are left out: they cannot be told from apostrophes.
    "quote": re.compile(r"[\"“”„«»]"),
}


class PunctuationExtractor(FeatureExtractor):
    """Counts punctuation marks per word.

    Periods of abbreviations are counted. Quotation marks are counted one by
    one, brackets once per pair.
    """

    name: ClassVar[str] = "punctuation"

    def extract_document(self, document: Document) -> dict[str, float]:
        """Return the punctuation features of ``document``."""
        text, ellipses = _ELLIPSIS.subn(" ", document.text)
        counts = {name: len(pattern.findall(text)) for name, pattern in _MARKS.items()}
        counts["ellipsis"] = ellipses
        total = len(document.words)
        return {
            **{f"{name}_rate": ratio(count, total) for name, count in counts.items()},
            "punctuation_diversity": entropy(counts.values()),
            "comma_to_period_ratio": ratio(counts["comma"], counts["period"]),
        }
