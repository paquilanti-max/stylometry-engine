"""Train/test splits that do not flatter the model."""

from collections import Counter, defaultdict

import numpy as np

from stylometry.data.loaders import Corpus


def stratified_split(
    corpus: Corpus, test_size: float = 0.25, seed: int = 0
) -> tuple[Corpus, Corpus]:
    """Split at random, keeping each author's share.

    Chunks of one work may land on both sides: the model can then win by
    recognising the plot. Use :func:`group_split` when works were chunked.

    Returns:
        The training and test corpora, rows in their original order.

    Raises:
        ValueError: An author has fewer than two texts.
    """
    _check_test_size(test_size)
    rng = np.random.default_rng(seed)
    rows: dict[str, list[int]] = defaultdict(list)
    for index, author in enumerate(corpus.authors):
        rows[author].append(index)
    test: set[int] = set()
    for author, indices in sorted(rows.items()):
        if len(indices) < 2:
            raise ValueError(f"author {author!r} needs at least 2 texts to be split")
        count = min(max(round(test_size * len(indices)), 1), len(indices) - 1)
        test.update(int(i) for i in rng.permutation(indices)[:count])
    return _partition(corpus, test)


def group_split(corpus: Corpus, test_size: float = 0.25, seed: int = 0) -> tuple[Corpus, Corpus]:
    """Split so that no source has texts on both sides.

    Whole works move together, so the actual test share can differ from
    ``test_size`` (with two novels per author it is one novel). Every author
    is present on both sides.

    Returns:
        The training and test corpora, rows in their original order.

    Raises:
        ValueError: No such split exists for some author, for instance
            because all their texts come from a single work.
    """
    _check_test_size(test_size)
    authors_of: dict[str, Counter[str]] = defaultdict(Counter)
    for author, source in zip(corpus.authors, corpus.sources, strict=True):
        authors_of[source][author] += 1
    works_left = Counter(author for authors in authors_of.values() for author in authors)
    single = sorted(author for author, count in works_left.items() if count < 2)
    if single:
        raise ValueError(f"authors with a single source cannot be split by group: {single}")

    missing = {a: max(test_size * n, 1.0) for a, n in corpus.author_counts().items()}
    test_sources: set[str] = set()
    sources = sorted(authors_of)
    for index in np.random.default_rng(seed).permutation(len(sources)):
        source = sources[index]
        authors = authors_of[source]
        # Taking a work must bring an author closer to the target, not past it
        # by more than the work was short of it.
        wanted = any(
            missing[a] >= n / 2 or not _has_test(a, test_sources, authors_of)
            for a, n in authors.items()
        )
        if wanted and all(works_left[a] > 1 for a in authors):
            test_sources.add(source)
            for author, count in authors.items():
                missing[author] -= count
                works_left[author] -= 1
    absent = [a for a in missing if not _has_test(a, test_sources, authors_of)]
    if absent:
        raise ValueError(f"no group split puts these authors on both sides: {absent}")
    return _partition(corpus, {i for i, s in enumerate(corpus.sources) if s in test_sources})


def _has_test(author: str, test_sources: set[str], authors_of: dict[str, Counter[str]]) -> bool:
    return any(author in authors_of[source] for source in test_sources)


def _check_test_size(test_size: float) -> None:
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")


def _partition(corpus: Corpus, test: set[int]) -> tuple[Corpus, Corpus]:
    return (
        corpus.subset(i for i in range(len(corpus)) if i not in test),
        corpus.subset(sorted(test)),
    )
