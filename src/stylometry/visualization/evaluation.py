"""Figures about a model: its errors, its features, its ablation."""

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from stylometry.evaluation.ablation import AblationRow
from stylometry.visualization._style import INK, MUTED, SECONDARY, SEQUENTIAL, SERIES, tidy


def plot_confusion_matrix(confusion: Sequence[Sequence[int]], authors: Sequence[str]) -> Figure:
    """Draw counts, shaded by the share of each true author's texts.

    Args:
        confusion: Rows are true authors, columns predicted ones, as in
            ``ClassificationScores.confusion``.
        authors: Author of each row and column.
    """
    counts = np.asarray(confusion)
    n = len(authors)
    if counts.shape != (n, n):
        raise ValueError(f"expected a {n} x {n} matrix, got shape {counts.shape}")
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)

    side = max(4.0, 0.5 * n + 2.0)
    figure = Figure(figsize=(side + 1, side), layout="constrained")
    axes = figure.subplots()
    image = axes.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=1)
    if n <= 25:  # Beyond this, numbers no longer fit their cell.
        for row, column in np.argwhere(counts > 0).tolist():
            colour = "white" if shares[row, column] > 0.6 else INK
            axes.text(column, row, str(counts[row, column]), ha="center", va="center", color=colour)
    rotation = 45 if max(len(str(author)) for author in authors) > 3 else 0
    axes.set_xticks(
        range(n), list(authors), rotation=rotation, ha="right" if rotation else "center"
    )
    axes.set_yticks(range(n), list(authors))
    axes.set_xlabel("Predicted author")
    axes.set_ylabel("True author")
    axes.set_title("Confusion matrix", color=INK, loc="left")
    tidy(axes)
    axes.spines[["left", "bottom"]].set_visible(False)
    bar = figure.colorbar(image, ax=axes, shrink=0.8)
    bar.set_label("Share of the true author's texts", color=SECONDARY)
    bar.ax.spines[:].set_visible(False)
    return figure


def plot_feature_importance(
    importances: Sequence[tuple[str, float]], title: str = "Feature importance"
) -> Figure:
    """Draw bars for ``(feature, importance)`` pairs, in the order given."""
    if not importances:
        raise ValueError("no importance to draw")
    names = [name for name, _ in importances]
    values = [value for _, value in importances]
    figure = Figure(figsize=(7, 0.3 * len(names) + 1.3), layout="constrained")
    axes = figure.subplots()
    axes.barh(range(len(names)), values, height=0.7, color=SERIES[0])
    axes.axvline(0, color=MUTED, linewidth=1)
    axes.set_yticks(range(len(names)), names)
    axes.invert_yaxis()
    axes.set_xlabel("Importance")
    axes.set_title(title, color=INK, loc="left")
    tidy(axes, grid="x")
    return figure


def plot_ablation(rows: Sequence[AblationRow]) -> Figure:
    """Draw macro F1 and its interval for each feature configuration."""
    if not rows:
        raise ValueError("no ablation row to draw")
    names = ["all features" if r.kind == "all" else f"{r.kind} {r.group}" for r in rows]
    figure = Figure(figsize=(7, 0.35 * len(rows) + 1.3), layout="constrained")
    axes = figure.subplots()
    for position, row in enumerate(rows):
        score = row.macro_f1
        axes.plot([score.low, score.high], [position] * 2, color=SERIES[0], linewidth=2)
        filled = row.kind != "only"
        axes.plot(
            score.estimate,
            position,
            marker="o",
            markersize=8,
            color=SERIES[0],
            markerfacecolor=SERIES[0] if filled else "white",
        )
        if row.kind == "all":
            axes.axvline(score.estimate, color=MUTED, linewidth=1, linestyle="--")
    axes.set_yticks(range(len(rows)), names)
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.set_xlabel(f"Macro F1 with its {rows[0].macro_f1.confidence:.0%} interval")
    axes.set_title("Ablation by feature group", color=INK, loc="left")
    tidy(axes, grid="x")
    return figure
