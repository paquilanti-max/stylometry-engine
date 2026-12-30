"""Plots of features, embeddings, fingerprints and errors.

Every function returns a Matplotlib ``Figure`` and never touches pyplot: save
it with ``figure.savefig(path)``, or display it as the last line of a notebook
cell.
"""

from stylometry.visualization.evaluation import (
    plot_ablation,
    plot_confusion_matrix,
    plot_feature_importance,
)
from stylometry.visualization.style_space import (
    plot_feature_distributions,
    plot_fingerprint,
    plot_projection,
)

__all__ = [
    "plot_ablation",
    "plot_confusion_matrix",
    "plot_feature_distributions",
    "plot_feature_importance",
    "plot_fingerprint",
    "plot_projection",
]
