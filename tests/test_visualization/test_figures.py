import subprocess
import sys

import numpy as np
import pytest

from stylometry.evaluation.ablation import AblationRow
from stylometry.evaluation.cross_validator import Interval
from stylometry.visualization import (
    plot_ablation,
    plot_confusion_matrix,
    plot_feature_distributions,
    plot_feature_importance,
    plot_fingerprint,
    plot_projection,
)

RNG = np.random.default_rng(0)
NAMES = ["lexical__ttr", "mfw__the", "mfw__of", "syntax__depth"]


def table(n_authors, per_author=6):
    authors = [f"Zoé {i}" for i in range(n_authors) for _ in range(per_author)]
    centres = RNG.normal(size=(n_authors, 4)).repeat(per_author, axis=0)
    return centres + RNG.normal(0, 0.3, (len(authors), 4)), authors


def save(figure, path):
    figure.savefig(path / "figure.png")
    assert (path / "figure.png").stat().st_size > 5000


def test_confusion_matrix(tmp_path):
    figure = plot_confusion_matrix([[5, 0], [2, 1]], ["Ann", "Bernadette"])
    assert sorted(text.get_text() for text in figure.axes[0].texts) == ["1", "2", "5"]
    save(figure, tmp_path)
    with pytest.raises(ValueError, match="2 x 2"):
        plot_confusion_matrix([[1]], ["a", "b"])


def test_an_author_without_texts_does_not_divide_by_zero():
    figure = plot_confusion_matrix([[3, 0], [0, 0]], ["a", "b"])
    assert np.isfinite(figure.axes[0].images[0].get_array()).all()


def test_importance_keeps_the_given_order(tmp_path):
    figure = plot_feature_importance([("a", 0.5), ("b", -0.2)])
    assert [bar.get_width() for bar in figure.axes[0].patches] == [0.5, -0.2]
    save(figure, tmp_path)


def test_ablation(tmp_path):
    score = Interval(0.7, 0.6, 0.8, 0.95)
    rows = [
        AblationRow("all", "all", score, score, 0.0),
        AblationRow("without", "mfw", score, score, 0.0),
        AblationRow("only", "mfw", score, score, 0.0),
    ]
    figure = plot_ablation(rows)
    labels = [label.get_text() for label in figure.axes[0].get_yticklabels()]
    assert labels == ["all features", "without mfw", "only mfw"]
    save(figure, tmp_path)


def test_distributions(tmp_path):
    matrix, authors = table(3)
    figure = plot_feature_distributions(matrix, NAMES, authors, NAMES[:2])
    assert len(figure.axes) == 2
    save(figure, tmp_path)
    with pytest.raises(ValueError, match="unknown features: nope"):
        plot_feature_distributions(matrix, NAMES, authors, ["nope"])


@pytest.mark.parametrize("method", ["pca", "tsne"])
@pytest.mark.parametrize(("n_authors", "panels"), [(3, 1), (5, 8)])
def test_projection(tmp_path, method, n_authors, panels):
    figure = plot_projection(*table(n_authors), method=method)
    assert len(figure.axes) == panels
    save(figure, tmp_path)


def test_projection_limits():
    with pytest.raises(ValueError, match="at most 12"):
        plot_projection(*table(13))
    with pytest.raises(ValueError, match="at least 4 texts"):
        plot_projection(np.ones((2, 2)), ["a", "b"])
    with pytest.raises(ValueError, match="one row"):
        plot_projection(np.ones((2, 2)), ["a"])


def test_fingerprint_draws_mean_z_scores(tmp_path):
    matrix, authors = table(4)
    figure = plot_fingerprint(matrix, NAMES, authors, NAMES, ["Zoé 0", "Zoé 2"])
    line = figure.axes[0].lines[1]
    z = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    np.testing.assert_allclose(line.get_ydata()[:4], z[:6].mean(axis=0))
    save(figure, tmp_path)


def test_fingerprint_limits():
    matrix, authors = table(4)
    with pytest.raises(ValueError, match="1 to 3 authors"):
        plot_fingerprint(matrix, NAMES, authors, NAMES, sorted(set(authors)))
    with pytest.raises(ValueError, match="no text by 'x'"):
        plot_fingerprint(matrix, NAMES, authors, NAMES, ["x"])
    with pytest.raises(ValueError, match="3 features"):
        plot_fingerprint(matrix, NAMES, authors, NAMES[:2], ["Zoé 0"])


def test_pyplot_is_never_imported():
    code = "import sys, stylometry.visualization; sys.exit('matplotlib.pyplot' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env=_environment()).returncode == 0


def _environment():
    import os
    from pathlib import Path

    import stylometry

    return os.environ | {"PYTHONPATH": str(Path(stylometry.__file__).parents[1])}
