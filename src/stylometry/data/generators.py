"""Synthetic authors with exaggerated habits, for tests and demos only.

Any method separates these authors. A score obtained on them says that the
code runs, never that the method works.
"""

from dataclasses import dataclass

import numpy as np

from stylometry.data.loaders import Corpus

_NOUNS = "river garden letter window engine village teacher market winter ship".split()
_VERBS = "watched carried opened followed remembered crossed painted left found kept".split()
_ADJECTIVES = "old quiet narrow bright heavy distant careful broken green early".split()
_OPENERS = "However|In fact|Perhaps|Then|Of course|Meanwhile|Indeed|Still".split("|")
_LINKS = "and but because while so although".split()
_ENDS = ".!?"


@dataclass(frozen=True)
class _Style:
    clauses: float
    opener_rate: float
    adjective_rate: float
    comma_rate: float
    openers: tuple[float, ...]
    links: tuple[float, ...]
    ends: tuple[float, ...]
    nouns: tuple[float, ...]


def make_synthetic_corpus(
    n_authors: int = 3, texts_per_author: int = 10, words_per_text: int = 300, seed: int = 0
) -> Corpus:
    """Generate a corpus in which each author has a stable, distinct style.

    Args:
        n_authors: Number of authors, named ``author_00``, ``author_01``...
        texts_per_author: Texts per author, each one its own source.
        words_per_text: Minimum length; texts end at a sentence boundary.
        seed: The same arguments always give the same corpus.
    """
    if min(n_authors, texts_per_author, words_per_text) < 1:
        raise ValueError("n_authors, texts_per_author and words_per_text must be positive")
    rng = np.random.default_rng(seed)
    texts, authors, sources = [], [], []
    for number in range(n_authors):
        name = f"author_{number:02d}"
        style = _draw_style(rng, number, n_authors)
        for index in range(texts_per_author):
            texts.append(_write(rng, style, words_per_text))
            authors.append(name)
            sources.append(f"{name}/text_{index:02d}")
    return Corpus(texts, authors, sources)


def _draw_style(rng: np.random.Generator, number: int, n_authors: int) -> _Style:
    def weights(size: int) -> tuple[float, ...]:
        return tuple(float(w) for w in rng.dirichlet(np.full(size, 0.5)))

    return _Style(
        # Spread evenly rather than drawn, so that no two authors coincide.
        clauses=1.0 + 3.0 * number / max(n_authors - 1, 1),
        opener_rate=float(rng.uniform(0.05, 0.6)),
        adjective_rate=float(rng.uniform(0.05, 0.8)),
        comma_rate=float(rng.uniform(0.05, 0.95)),
        openers=weights(len(_OPENERS)),
        links=weights(len(_LINKS)),
        ends=(0.8, *(0.2 * w for w in weights(2))),
        nouns=weights(len(_NOUNS)),
    )


def _write(rng: np.random.Generator, style: _Style, words: int) -> str:
    paragraphs: list[list[str]] = [[]]
    written = 0
    while written < words:
        sentence = _sentence(rng, style)
        written += len(sentence.split())
        paragraphs[-1].append(sentence)
        if len(paragraphs[-1]) == 5:
            paragraphs.append([])
    return "\n\n".join(" ".join(block) for block in paragraphs if block)


def _sentence(rng: np.random.Generator, style: _Style) -> str:
    text = _clause(rng, style)
    for _ in range(int(rng.poisson(style.clauses - 1.0))):
        comma = "," if rng.random() < style.comma_rate else ""
        text += f"{comma} {rng.choice(_LINKS, p=style.links)} {_clause(rng, style)}"
    if rng.random() < style.opener_rate:
        text = f"{rng.choice(_OPENERS, p=style.openers)}, {text}"
    return text[0].upper() + text[1:] + str(rng.choice(list(_ENDS), p=style.ends))


def _clause(rng: np.random.Generator, style: _Style) -> str:
    def noun_phrase() -> str:
        adjective = f"{rng.choice(_ADJECTIVES)} " if rng.random() < style.adjective_rate else ""
        return f"the {adjective}{rng.choice(_NOUNS, p=style.nouns)}"

    return f"{noun_phrase()} {rng.choice(_VERBS)} {noun_phrase()}"
