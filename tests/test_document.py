import pytest

from stylometry.document import Document
from stylometry.utils.text_utils import split_paragraphs, split_sentences, tokenize_words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("don’t stop", ["don't", "stop"]),
        ("a well-known fact", ["a", "well-known", "fact"]),
        ("3.14 and 1,000", ["3.14", "and", "1,000"]),
        ("Où est l'été ?", ["Où", "est", "l'été"]),
        ("...", []),
        ("", []),
    ],
)
def test_tokenize_words(text, expected):
    assert tokenize_words(text) == expected


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("Dr. Smith left. He ran.", 2),
        ("J. R. Tolkien wrote. We read.", 2),
        ("It was I. She agreed.", 2),
        ("Wait... what? Yes!", 2),
        ('"Stop!" he said. "Now."', 2),
        ("No terminal mark", 1),
        ("One\n\nTwo", 2),
        ("", 0),
    ],
)
def test_split_sentences(text, count):
    assert len(split_sentences(text)) == count


def test_split_paragraphs_handles_windows_newlines():
    assert split_paragraphs("a\r\n\r\nb\n \n\nc") == ["a", "b", "c"]


def test_document_segments_consistently(sample_text):
    document = Document(sample_text)
    assert len(document.sentences) == 4
    assert len(document.paragraphs) == 2
    assert sum(document.sentence_words, ()) == document.words
