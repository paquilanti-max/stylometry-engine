"""Vocabulary selection shared by the extractors that learn one."""

from collections import Counter
from collections.abc import Iterable


def most_frequent(tables: Iterable[Counter[str]], top_k: int) -> tuple[str, ...]:
    """Return the items with the highest mean relative frequency.

    Averaging over documents keeps long texts from dominating. Ties are broken
    alphabetically, so the result does not depend on the order of documents.
    """
    weights: dict[str, float] = {}
    for counts in tables:
        total = counts.total()
        for item, count in counts.items():
            weights[item] = weights.get(item, 0.0) + count / total
    # Rounding: sums in another order differ in their last bits.
    return tuple(sorted(weights, key=lambda item: (-round(weights[item], 12), item))[:top_k])


def checked_top_k(top_k: int) -> int:
    """Return ``top_k``, or raise a ``ValueError`` if it is not positive."""
    if top_k < 1:
        raise ValueError(f"top_k must be positive, got {top_k}")
    return top_k
