"""Figures about texts: distributions, projections, fingerprints."""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from stylometry._types import FloatArray, LabelArray
from stylometry.visualization._style import (
    GRID,
    INK,
    LINES,
    MARKERS,
    MUTED,
    SECONDARY,
    SERIES,
    check_table,
    feature_columns,
    tidy,
    z_scores,
)

MAX_PANELS = 12


def plot_feature_distributions(
    matrix: Any, feature_names: Sequence[str], authors: Sequence[Any], features: Sequence[str]
) -> Figure:
    """Draw one panel per feature: every text is a dot.

    For each author, the grey bar spans the middle half of the texts and the
    black tick marks the median.
    """
    values, labels = check_table(matrix, authors)
    columns = feature_columns(feature_names, features)
    names = np.unique(labels)
    figure = Figure(
        figsize=(7, len(columns) * (0.35 * len(names) + 1.0) + 0.3), layout="constrained"
    )
    panels = figure.subplots(len(columns), 1, squeeze=False)[:, 0]
    jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(labels))
    for axes, column, feature in zip(panels, columns, features, strict=True):
        for row, name in enumerate(names):
            low, middle, high = np.percentile(values[labels == name, column], [25, 50, 75])
            axes.plot([low, high], [row, row], color=MUTED, linewidth=10, solid_capstyle="butt")
            axes.plot([middle, middle], [row - 0.3, row + 0.3], color=INK, linewidth=2)
        rows = np.searchsorted(names, labels) + jitter
        axes.scatter(values[:, column], rows, s=16, color=SERIES[0], linewidths=0, zorder=3)
        axes.set_yticks(range(len(names)), names)
        axes.invert_yaxis()
        axes.set_title(feature, color=INK, loc="left", fontsize=10)
        tidy(axes, grid="x")
    return figure


def plot_projection(
    matrix: Any,
    authors: Sequence[Any],
    method: Literal["pca", "tsne"] = "pca",
    random_state: int = 0,
) -> Figure:
    """Draw texts on a plane, features standardised.

    Up to 3 authors share one panel; with more, each author gets a panel where
    the other texts are grey. The projection sees every text at once: it is
    for exploring, never evidence that a model works. With t-SNE, distances
    between clusters and cluster sizes mean nothing.
    """
    values, labels = check_table(matrix, authors)
    names = np.unique(labels)
    if len(names) > MAX_PANELS:
        raise ValueError(f"at most {MAX_PANELS} authors fit in one figure, got {len(names)}")
    points, x_label, y_label = _project(z_scores(values), method, random_state)

    if len(names) <= len(SERIES):
        figure = Figure(figsize=(6.5, 5), layout="constrained")
        axes = figure.subplots()
        for name, colour, marker in zip(names, SERIES, MARKERS, strict=False):
            chosen = points[labels == name]
            axes.scatter(
                chosen[:, 0],
                chosen[:, 1],
                s=50,
                color=colour,
                marker=marker,
                edgecolors="white",
                label=name,
            )
        axes.set_xlabel(x_label)
        axes.set_ylabel(y_label)
        tidy(axes)
        if len(names) > 1:
            figure.legend(loc="outside upper left", ncols=3, frameon=False, labelcolor=INK)
        return figure

    n_columns = min(4, len(names))
    n_rows = -(-len(names) // n_columns)
    figure = Figure(figsize=(2.6 * n_columns, 2.6 * n_rows + 0.4), layout="constrained")
    grid = figure.subplots(n_rows, n_columns, sharex=True, sharey=True, squeeze=False).ravel()
    for axes, name in zip(grid, names, strict=False):
        mine = labels == name
        axes.scatter(points[~mine, 0], points[~mine, 1], s=14, color=MUTED, linewidths=0)
        axes.scatter(
            points[mine, 0],
            points[mine, 1],
            s=36,
            color=SERIES[0],
            edgecolors="white",
            linewidths=0.8,
        )
        axes.set_title(name, color=INK, loc="left", fontsize=10)
        tidy(axes)
    for axes in grid[len(names) :]:
        axes.set_visible(False)
    figure.supxlabel(x_label, color=SECONDARY, fontsize=10)
    figure.supylabel(y_label, color=SECONDARY, fontsize=10)
    return figure


def _project(z: FloatArray, method: str, seed: int) -> tuple[FloatArray, str, str]:
    if len(z) < 4 or z.shape[1] < 2:
        raise ValueError("a projection needs at least 4 texts and 2 features")
    if method == "pca":
        pca = PCA(2, random_state=seed)
        points: FloatArray = pca.fit_transform(z)
        first, second = np.nan_to_num(pca.explained_variance_ratio_)
        return (
            points,
            f"Component 1 ({first:.0%} of variance)",
            f"Component 2 ({second:.0%} of variance)",
        )
    if method == "tsne":
        # Perplexity must stay below the number of texts.
        perplexity = min(30.0, (len(z) - 1) / 3)
        points = TSNE(2, perplexity=perplexity, random_state=seed).fit_transform(z)
        return points, "t-SNE 1", "t-SNE 2"
    raise ValueError(f"unknown projection {method!r}, choose pca or tsne")


def plot_fingerprint(
    matrix: Any,
    feature_names: Sequence[str],
    authors: Sequence[Any],
    features: Sequence[str],
    show: Sequence[str],
) -> Figure:
    """Draw up to 3 authors' mean z-scores on a radar.

    Z-scores are taken over every text given, so the middle ring is the
    average of the corpus. Areas are left unfilled on purpose: they depend on
    the order of the axes and mean nothing.

    Args:
        matrix: One row of features per text.
        feature_names: Name of each column.
        authors: Author of each text.
        features: At least 3 features, one per axis.
        show: Authors to draw.
    """
    values, labels = check_table(matrix, authors)
    if len(features) < 3:
        raise ValueError("a radar needs at least 3 features")
    if not 1 <= len(show) <= len(SERIES):
        raise ValueError(f"a radar shows 1 to {len(SERIES)} authors, got {len(show)}")
    scores = z_scores(values)[:, feature_columns(feature_names, features)]
    means = [_mean_of(scores, labels, author) for author in show]
    limit = max(1.0, float(np.ceil(np.abs(means).max())))

    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False)
    closed = np.append(angles, angles[0])
    figure = Figure(figsize=(8, 6), layout="constrained")
    axes: Any = figure.add_subplot(projection="polar")
    axes.plot(np.linspace(0, 2 * np.pi, 100), np.zeros(100), color=SECONDARY, linewidth=1)
    for author, mean, colour, line, marker in zip(
        show, means, SERIES, LINES, MARKERS, strict=False
    ):
        axes.plot(
            closed,
            np.append(mean, mean[0]),
            color=colour,
            linestyle=line,
            linewidth=2,
            marker=marker,
            markersize=7,
            label=author,
        )
    axes.set_ylim(-limit, limit)
    rings = np.linspace(-limit, limit, 5)
    axes.set_yticks(rings, [f"{ring:+.1f}" if ring else "mean" for ring in rings])
    axes.set_xticks(angles, features)
    # Side labels grow away from the circle; centred ones would cover the points.
    for angle, label in zip(angles, axes.get_xticklabels(), strict=True):
        side = np.cos(angle)
        label.set_horizontalalignment(
            "center" if abs(side) < 0.1 else "left" if side > 0 else "right"
        )
    axes.set_rlabel_position(180 / len(features))
    axes.tick_params(colors=SECONDARY, labelsize=9)
    axes.grid(color=GRID)
    axes.spines["polar"].set_color(GRID)
    figure.suptitle("Mean z-score per feature", color=INK, fontsize=12)
    figure.legend(loc="outside lower center", ncols=3, frameon=False, labelcolor=INK)
    return figure


def _mean_of(scores: FloatArray, labels: LabelArray, author: str) -> FloatArray:
    chosen = labels == str(author)
    if not chosen.any():
        raise ValueError(f"no text by {author!r}")
    mean: FloatArray = scores[chosen].mean(axis=0)
    return mean
