"""Colours and axes shared by every figure.

The three series colours stay distinguishable under the common forms of colour
blindness, in every pairing. A fourth would not, so figures with more authors
use one panel per author instead of more colours, and authors sharing a panel
also differ by marker and line style, for greyscale printing.
"""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

from stylometry._types import FloatArray, LabelArray

INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
MUTED = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")
LINES = ("-", "--", ":")
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "stylometry", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"]
)


def tidy(axes: Axes, grid: Literal["x", "y"] | None = None) -> None:
    """Keep only the axes and grid lines that help reading."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(MUTED)
    axes.tick_params(colors=SECONDARY, labelsize=9)
    axes.xaxis.label.set_color(SECONDARY)
    axes.yaxis.label.set_color(SECONDARY)
    if grid is not None:
        axes.grid(axis=grid, color=GRID, linewidth=0.8)
        axes.set_axisbelow(True)


def check_table(matrix: Any, authors: Sequence[Any]) -> tuple[FloatArray, LabelArray]:
    """Return a finite matrix and one string label per row."""
    values = np.asarray(matrix, dtype=float)
    labels = np.asarray([str(author) for author in authors])
    if values.ndim != 2 or len(values) != len(labels):
        raise ValueError("expected one row of features per author label")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    return values, labels


def z_scores(values: FloatArray) -> FloatArray:
    """Standardise columns; constant columns become zero."""
    spread = values.std(axis=0)
    scores: FloatArray = (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    return scores


def feature_columns(names: Sequence[str], chosen: Sequence[str]) -> list[int]:
    """Return the column of each chosen feature."""
    positions = {str(name): index for index, name in enumerate(names)}
    unknown = [name for name in chosen if name not in positions]
    if unknown:
        raise ValueError(f"unknown features: {', '.join(unknown)}")
    if not chosen:
        raise ValueError("choose at least one feature")
    return [positions[name] for name in chosen]
