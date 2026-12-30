import pytest

from stylometry.features._resources import (
    common_words,
    count_phrases,
    familiar_words,
    is_rare,
    load_lines,
    load_word_set,
    load_words,
)


@pytest.mark.parametrize(
    "name",
    ["function_words", "hedges", "fillers", "transitions", "irregular_participles"],
)
def test_lists_are_lowercase_and_without_duplicates(name):
    entries = load_words(name) if name == "function_words" else load_lines(name)
    assert entries
    assert len(set(entries)) == len(entries)
    assert all(entry == entry.lower() for entry in entries)


def test_common_words():
    words = common_words()
    assert len(words) == 10_000
    assert len(familiar_words()) == 3_000
    assert words["the"] > words["house"] > 0
    assert all(frequency > 0 for frequency in words.values())
    # Characters of the evaluated novels would be a leak.
    assert not {"huck", "pip", "darcy", "knightley", "defarge"} & set(words)


def test_rare_words():
    assert is_rare("zyzzyva")
    assert not is_rare("house")
    assert not is_rare("house's")
    assert not is_rare("Zanzibar")
    assert not any(is_rare(word) for word in load_word_set("function_words"))


def test_count_phrases_prefers_the_longest_and_does_not_overlap():
    words = "in general it is possible in short that it may".split()
    assert count_phrases(words, "hedges") == 3
    assert count_phrases(words, "transitions") == 1
    assert count_phrases([], "hedges") == 0
