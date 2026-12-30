"""Input checks shared by the feature-based models."""

from typing import Any

import numpy as np
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import check_is_fitted

from stylometry._types import FloatArray, LabelArray


def check_training_data(X: Any, y: Any) -> tuple[FloatArray, LabelArray]:
    """Return ``X`` as a finite float matrix and ``y`` as labels of 2+ classes."""
    matrix, labels = check_X_y(X, y, dtype=np.float64)
    if len(np.unique(labels)) < 2:
        raise ValueError("training needs at least 2 classes")
    return matrix, labels


def check_features(model: Any, X: Any) -> FloatArray:
    """Return ``X`` as a finite float matrix with the width seen by ``fit``."""
    check_is_fitted(model, "classes_")
    matrix: FloatArray = check_array(X, dtype=np.float64)
    if matrix.shape[1] != model.n_features_in_:
        raise ValueError(f"expected {model.n_features_in_} features, got {matrix.shape[1]}")
    return matrix


def usable_folds(y: LabelArray, requested: int) -> int:
    """Return the largest stratified fold count up to ``requested``.

    Raises:
        ValueError: If a class has a single example, which cannot be both
            trained on and held out.
    """
    labels, counts = np.unique(y, return_counts=True)
    smallest = int(counts.min())
    if smallest < 2:
        raise ValueError(f"class '{labels[counts.argmin()]}' needs at least 2 training texts")
    return min(requested, smallest)


def softmax(scores: FloatArray) -> FloatArray:
    """Row-wise softmax, stable for large scores."""
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    result: FloatArray = shifted / shifted.sum(axis=1, keepdims=True)
    return result
