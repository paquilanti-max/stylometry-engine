import pytest

from stylometry.data.loaders import Corpus
from stylometry.data.splitter import group_split, stratified_split


def make(rows):
    return Corpus([str(i) for i in range(len(rows))], [a for a, _ in rows], [s for _, s in rows])


def test_stratified_keeps_proportions_and_loses_nothing():
    corpus = make([("a", f"a{i}") for i in range(20)] + [("b", f"b{i}") for i in range(8)])
    train, test = stratified_split(corpus, 0.25, seed=3)
    assert test.author_counts() == {"a": 5, "b": 2}
    assert sorted(train.texts + test.texts) == sorted(corpus.texts)
    assert stratified_split(corpus, 0.25, seed=3) == (train, test)
    assert stratified_split(corpus, 0.25, seed=4) != (train, test)


def test_stratified_needs_two_texts():
    with pytest.raises(ValueError, match="at least 2"):
        stratified_split(make([("a", "x")]))


@pytest.mark.parametrize("seed", range(20))
def test_group_split_never_shares_a_source(seed):
    corpus = make([(a, f"{a}{w}") for a in "abc" for w in range(4) for _ in range(5)])
    train, test = group_split(corpus, 0.25, seed)
    assert not set(train.sources) & set(test.sources)
    assert test.author_counts() == {"a": 5, "b": 5, "c": 5}
    assert len(train) + len(test) == len(corpus)


@pytest.mark.parametrize("seed", range(20))
def test_group_split_with_sources_shared_between_authors(seed):
    # HC3: the human and the model answer the same question.
    corpus = make([(a, f"q{q}") for q in range(40) for a in ("human", "model")])
    train, test = group_split(corpus, 0.25, seed)
    assert not set(train.sources) & set(test.sources)
    assert test.author_counts() == {"human": 10, "model": 10}


def test_group_split_refuses_single_work_authors():
    with pytest.raises(ValueError, match=r"single source.*\['b'\]"):
        group_split(make([("a", "x"), ("a", "y"), ("b", "z"), ("b", "z")]))


@pytest.mark.parametrize("size", [0, 1, -1, 2])
def test_test_size_is_checked(size):
    with pytest.raises(ValueError, match="test_size"):
        stratified_split(make([("a", "x"), ("a", "y")]), size)
