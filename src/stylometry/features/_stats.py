"""Safe statistics: every function returns 0.0 where the value is undefined."""

from collections.abc import Iterable, Sequence
from math import log2, sqrt


def ratio(numerator: float, denominator: float) -> float:
    """Divide, returning 0.0 for a zero denominator."""
    return float(numerator / denominator) if denominator else 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean."""
    return ratio(sum(values), len(values))


def std(values: Sequence[float]) -> float:
    """Population standard deviation."""
    if len(values) < 2:
        return 0.0
    centre = mean(values)
    return sqrt(sum((value - centre) ** 2 for value in values) / len(values))


def coefficient_of_variation(values: Sequence[float]) -> float:
    """Standard deviation divided by the mean."""
    return ratio(std(values), mean(values))


def entropy(counts: Iterable[int]) -> float:
    """Shannon entropy, in bits, of a frequency table."""
    positive = [count for count in counts if count > 0]
    total = sum(positive)
    return abs(sum(-(c / total) * log2(c / total) for c in positive)) if total else 0.0
