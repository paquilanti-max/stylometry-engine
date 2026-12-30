"""Helpers to read the feature importances of tree models."""

from collections.abc import Sequence
from typing import Any


def rank_importances(
    importances: Any, feature_names: Sequence[str], top: int | None = None
) -> list[tuple[str, float]]:
    """Pair importances with their names, most important first.

    Raises:
        ValueError: If the two sequences differ in length.
    """
    if len(importances) != len(feature_names):
        raise ValueError(f"{len(importances)} importances for {len(feature_names)} feature names")
    pairs = [
        (str(name), float(value)) for name, value in zip(feature_names, importances, strict=True)
    ]
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[:top]
