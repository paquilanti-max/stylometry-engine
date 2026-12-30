import pytest

from stylometry.data.generators import make_synthetic_corpus
from stylometry.utils.text_utils import split_sentences, tokenize_words


def test_shape_and_reproducibility():
    corpus = make_synthetic_corpus(4, 3, 120, seed=1)
    assert corpus.author_counts() == {f"author_{i:02d}": 3 for i in range(4)}
    assert len(set(corpus.sources)) == len(corpus)
    assert all(len(tokenize_words(text)) >= 120 for text in corpus.texts)
    assert corpus == make_synthetic_corpus(4, 3, 120, seed=1)
    assert corpus != make_synthetic_corpus(4, 3, 120, seed=2)


def test_authors_differ_in_sentence_length():
    corpus = make_synthetic_corpus(3, 5, 400)

    def average(author):
        texts = [t for t, a in zip(corpus.texts, corpus.authors, strict=True) if a == author]
        return sum(len(tokenize_words(t)) for t in texts) / sum(
            len(split_sentences(t)) for t in texts
        )

    first, second, third = (average(f"author_{i:02d}") for i in range(3))
    assert first + 2 < second < third - 2


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="positive"):
        make_synthetic_corpus(n_authors=0)
