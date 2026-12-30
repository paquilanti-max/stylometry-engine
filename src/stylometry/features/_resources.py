"""Word lists shipped with the package. Their origin is in ``docs/features.md``."""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType

FAMILIAR_WORDS = 3_000


@lru_cache
def load_lines(name: str) -> tuple[str, ...]:
    """Return the lines of ``resources/<name>.txt``, comments and blanks removed."""
    content = (files("stylometry.features") / "resources" / f"{name}.txt").read_text("utf-8")
    lines = (line.strip() for line in content.splitlines())
    return tuple(line for line in lines if line and not line.startswith("#"))


@lru_cache
def load_words(name: str) -> tuple[str, ...]:
    """Return the whitespace-separated words of a list, in file order."""
    return tuple(word for line in load_lines(name) for word in line.split())


@lru_cache
def load_word_set(name: str) -> frozenset[str]:
    """Return the words of a list as a set."""
    return frozenset(load_words(name))


@lru_cache
def common_words() -> Mapping[str, float]:
    """Map the 10,000 most widespread words to their frequency per million."""
    pairs = (line.split("\t") for line in load_lines("common_words"))
    return MappingProxyType({word: float(frequency) for word, frequency in pairs})


def frequency_per_million(lower_word: str) -> float | None:
    """Return the general frequency of a word, or ``None`` for a rare one.

    The list has no form in ``'s``, so ``dog's`` and ``it's`` are looked up as
    ``dog`` and ``it``.
    """
    return common_words().get(lower_word.removesuffix("'s"))


def is_rare(word: str) -> bool:
    """Tell whether a word is out of the 10,000 most widespread ones.

    Capitalised words are never rare here: most of them are names. Neither are
    function words, some of whose contractions are too colloquial for the list.
    """
    if not word.islower() or word in load_word_set("function_words"):
        return False
    return frequency_per_million(word) is None


@lru_cache
def familiar_words() -> frozenset[str]:
    """Return the most widespread words only."""
    return frozenset(list(common_words())[:FAMILIAR_WORDS])


@lru_cache
def _phrases(name: str) -> Mapping[str, tuple[tuple[str, ...], ...]]:
    """Index the phrases of a list by first word, longest first."""
    index: dict[str, list[tuple[str, ...]]] = {}
    for line in load_lines(name):
        phrase = tuple(line.split())
        index.setdefault(phrase[0], []).append(phrase)
    return MappingProxyType(
        {first: tuple(sorted(found, key=len, reverse=True)) for first, found in index.items()}
    )


def count_phrases(lower_words: Sequence[str], name: str) -> int:
    """Count the non-overlapping entries of a list, preferring the longest match."""
    index = _phrases(name)
    count = position = 0
    while position < len(lower_words):
        for phrase in index.get(lower_words[position], ()):
            if tuple(lower_words[position : position + len(phrase)]) == phrase:
                count += 1
                position += len(phrase)
                break
        else:
            position += 1
    return count
