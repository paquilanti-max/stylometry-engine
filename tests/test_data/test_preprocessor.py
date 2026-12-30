import pytest

from stylometry.data.loaders import Corpus
from stylometry.data.preprocessor import (
    Preprocessor,
    chunk_corpus,
    chunk_text,
    strip_gutenberg_boilerplate,
)
from stylometry.utils.text_utils import tokenize_words


def test_defaults_keep_quotes_and_paragraphs():
    text = "“Yes,”  she\tsaid. \r\n\r\n\r\n\r\nCafe\u0301 "
    assert Preprocessor()(text) == "“Yes,” she said.\n\nCafé"


def test_options():
    assert Preprocessor(normalize_quotes=True)("“don’t”") == '"don\'t"'
    assert Preprocessor(unwrap_lines=True)("a\nb\n\nc\r\nd") == "a b\n\nc d"
    untouched = Preprocessor(unicode_form=None, normalize_whitespace=False)
    assert untouched("a  b\r\n") == "a  b\r\n"


def test_idempotent():
    clean = Preprocessor(normalize_quotes=True, unwrap_lines=True)
    once = clean("  a \n b\n \n\n “c”\u00a0 d ")
    assert clean(once) == once


def test_gutenberg_markers():
    text = (
        "licence\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\nBody.\n\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence"
    )
    assert strip_gutenberg_boilerplate(text) == "Body."
    with pytest.raises(ValueError, match="markers"):
        strip_gutenberg_boilerplate("Body.")


def test_word_chunks_are_exact_and_lossless():
    text = "One, two! Three don't... (five) six seven"
    chunks = chunk_text(text, 3)
    assert chunks == ["One, two! Three", "don't... (five) six"]
    assert chunk_text("a b c d", 2) == ["a b", "c d"]
    assert chunk_text("a", 2) == []


def test_sentence_chunks_never_cut_a_sentence():
    text = "One two. Three four five.\n\nSix. Seven eight. Nine."
    chunks = chunk_text(text, 4, align="sentence")
    assert chunks == ["One two. Three four five.", "Six. Seven eight. Nine."]


def test_chunk_arguments_are_checked():
    with pytest.raises(ValueError, match="positive"):
        chunk_text("a", 0)
    with pytest.raises(ValueError, match="align"):
        chunk_text("a", 1, align="line")


def test_chunks_do_not_cross_works():
    corpus = Corpus(["a a a", "b b b"], ["x", "x"], ["one", "two"])
    chunks = chunk_corpus(corpus, 2)
    assert chunks.sources == ["one", "two"]
    assert all(len(set(tokenize_words(text))) == 1 for text in chunks.texts)
