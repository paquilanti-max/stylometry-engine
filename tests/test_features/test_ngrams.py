import pytest
from sklearn.exceptions import NotFittedError

from stylometry.document import Document
from stylometry.features.ngrams import (
    CharNgramExtractor,
    FunctionWordExtractor,
    MostFrequentWordExtractor,
)


def documents(*texts):
    return [Document(text) for text in texts]


def test_char_ngrams_by_hand():
    extractor = CharNgramExtractor(sizes=(2,), top_k=10).fit(documents("Ab\n ab"))
    # "ab ab" holds: ab, b_, _a, ab.
    features = extractor.extract("ab ab")
    assert features["2gram_ab"] == pytest.approx(0.5)
    assert features["2gram_b_"] == pytest.approx(0.25)
    assert features["entropy_2"] == pytest.approx(1.5)


def test_char_ngram_names_are_unambiguous():
    texts = documents("a b", "a_b", "a\\b", "a\\_b")
    extractor = CharNgramExtractor(sizes=(1, 2, 3, 4), top_k=100).fit(texts)
    names = list(extractor.extract("x"))
    grams = sum(len(vocabulary) for vocabulary in extractor.vocabulary_.values())
    assert len(names) == grams + 4
    assert {"3gram_a_b", "3gram_a\\_b", "3gram_a\\\\b"} <= set(names)


def test_vocabulary_ignores_the_order_and_length_of_documents():
    texts = ["the cat sat on the mat", "a dog " * 50, "one two three"]
    first = CharNgramExtractor(top_k=20).fit(documents(*texts)).vocabulary_
    second = CharNgramExtractor(top_k=20).fit(documents(*reversed(texts))).vocabulary_
    assert first == second


def test_most_frequent_words():
    extractor = MostFrequentWordExtractor(top_k=2).fit(documents("The cat. The dog", "the cat"))
    assert extractor.name == "mfw"
    assert extractor.extract("the bird saw the cat") == {
        "the": pytest.approx(0.4),
        "cat": pytest.approx(0.2),
    }


def test_function_words():
    features = FunctionWordExtractor().extract("The cat and the dog don’t")
    assert features["the"] == pytest.approx(2 / 6)
    assert features["don't"] == pytest.approx(1 / 6)
    assert "cat" not in features


@pytest.mark.parametrize("extractor", [CharNgramExtractor(), MostFrequentWordExtractor()])
def test_learning_extractors(extractor, sample_text):
    with pytest.raises(NotFittedError):
        extractor.extract(sample_text)
    extractor.fit(documents(sample_text))
    empty = extractor.extract("")
    assert list(empty) == list(extractor.extract(sample_text))
    assert set(empty.values()) == {0.0}


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="sizes"):
        CharNgramExtractor(sizes=())
    with pytest.raises(ValueError, match="top_k"):
        MostFrequentWordExtractor(top_k=0)
