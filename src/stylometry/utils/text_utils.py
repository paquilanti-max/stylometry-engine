"""Rule-based tokenisation, sentence splitting and paragraph splitting.

These rules are deliberately simple, deterministic and dependency-free: a
stylometric feature is only comparable between two texts if both were cut up
in exactly the same way.
"""

import re

_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['’\-][^\W\d_]+)*|[^\W_]+")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")
_SENTENCE_END = re.compile(r"(?:\.{3}|…|[.!?]+)[\"'”’)\]]*(?=\s+|$)")
_LAST_TOKEN = re.compile(r"(\S+)$")
_ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof sr jr st vs etc e.g i.e fig no vol pp ed eds al inc ltd co corp gen
    col capt lt sgt rev hon gov sen rep jan feb mar apr jun jul aug sep sept oct nov dec
    """.split()
)


def tokenize_words(text: str) -> list[str]:
    """Return the words and numbers of ``text``, in order, without punctuation.

    Contractions and hyphenated compounds are single tokens. Typographic
    apostrophes become straight ones, so ``don’t`` and ``don't`` are equal.
    """
    return [match.replace("’", "'") for match in _WORD.findall(text)]


def split_paragraphs(text: str) -> list[str]:
    """Split ``text`` on blank lines, dropping empty paragraphs."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return [part.strip() for part in _PARAGRAPH_BREAK.split(unified) if part.strip()]


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences; a paragraph break always ends one.

    Common abbreviations, single initials and terminators followed by a
    lowercase letter do not end a sentence.
    """
    sentences: list[str] = []
    for paragraph in split_paragraphs(text):
        start = 0
        for match in _SENTENCE_END.finditer(paragraph):
            if not _ends_sentence(paragraph, start, match):
                continue
            sentences.append(paragraph[start : match.end()].strip())
            start = match.end()
        tail = paragraph[start:].strip()
        if tail:
            sentences.append(tail)
    return [sentence for sentence in sentences if tokenize_words(sentence)]


def _ends_sentence(paragraph: str, start: int, match: re.Match[str]) -> bool:
    following = paragraph[match.end() :].lstrip()
    if following[:1].islower():
        return False
    if match.group() != ".":
        return True
    previous = _LAST_TOKEN.search(paragraph[start : match.start()])
    if previous is None:
        return True
    token = previous.group(1).lstrip("\"'“‘([")
    is_initial = len(token) == 1 and token.isupper() and token != "I"
    return not is_initial and token.lower() not in _ABBREVIATIONS


def word_spans(text: str) -> list[tuple[int, int]]:
    """Return the ``(start, end)`` offsets of the words of :func:`tokenize_words`."""
    return [match.span() for match in _WORD.finditer(text)]
