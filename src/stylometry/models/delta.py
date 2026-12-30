"""Burrows' Delta and two of its descendants."""

import warnings
from typing import Any, Literal, Self

import numpy as np

from stylometry._types import FloatArray, LabelArray
from stylometry.models._validation import check_features, check_training_data, softmax
from stylometry.models.base import StyleModel

DeltaVariant = Literal["burrows", "cosine", "eder"]


class BurrowsDelta(StyleModel):
    """Nearest author profile in the space of z-scored word frequencies.

    With ``z`` the z-scores of ``n`` most frequent words:

    * ``burrows``: mean of ``|z_text - z_author|`` (Burrows, 2002);
    * ``cosine``: one minus the cosine of the two vectors, the "Würzburg"
      Delta (Smith & Aldridge, 2011; Evert et al., 2017);
    * ``eder``: Burrows' Delta where the word of frequency rank ``i`` weighs
      ``(n - i + 1) / n`` (Eder's Delta). The R package *stylo* computes
      ``(n - i + 2) / n`` and does not divide by ``n``, so distances differ.

    Expects relative word frequencies, typically ``MostFrequentWordExtractor``.

    Args:
        variant: The distance to use.
        temperature: Softmax temperature turning distances into scores. The
            resulting "probabilities" order the authors but are **not**
            calibrated.
    """

    def __init__(self, variant: DeltaVariant = "burrows", temperature: float = 0.1) -> None:
        self.variant = variant
        self.temperature = temperature

    def fit(self, X: Any, y: Any) -> Self:
        """Learn the reference mean, deviation and one profile per author."""
        if self.variant not in ("burrows", "cosine", "eder"):
            raise ValueError(f"unknown Delta variant {self.variant!r}")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        matrix, labels = check_training_data(X, y)
        self.n_features_in_ = matrix.shape[1]
        self.classes_: LabelArray = np.unique(labels)
        self.mean_: FloatArray = matrix.mean(axis=0)
        self.scale_: FloatArray = matrix.std(axis=0, ddof=1)
        # A word whose frequency never varies carries no information: drop it.
        self.active_ = self.scale_ > 1e-12
        if not self.active_.any():
            # Reachable in an ablation, where a group may be constant on its own.
            warnings.warn(
                "every feature is constant over the training texts: all authors are equally likely",
                stacklevel=2,
            )
        self.weights_ = self._feature_weights()
        z = self._z_scores(matrix)
        self.centroids_: FloatArray = np.stack([z[labels == c].mean(axis=0) for c in self.classes_])
        return self

    def distances(self, X: Any) -> FloatArray:
        """Return the distance of each text to each author, in ``classes_`` order."""
        z = self._z_scores(check_features(self, X))
        if self.variant == "cosine":
            norms = np.linalg.norm(z, axis=1)[:, None] * np.linalg.norm(self.centroids_, axis=1)
            similarity = z @ self.centroids_.T
            cosine: FloatArray = 1.0 - np.divide(
                similarity, norms, out=np.zeros_like(similarity), where=norms > 0
            )
            return cosine
        gaps = np.abs(z[:, None, :] - self.centroids_[None, :, :])
        result: FloatArray = (gaps * self.weights_).sum(axis=2) / max(self.active_.sum(), 1)
        return result

    def predict_proba(self, X: Any) -> FloatArray:
        """Return a softmax over negative distances (uncalibrated)."""
        return softmax(-self.distances(X) / self.temperature)

    def contributions(self, X: Any) -> FloatArray:
        """Return how much each feature favours each author.

        Shape ``(n_texts, n_classes, n_features)``. Positive values bring the
        text closer to that author than to the average candidate.
        """
        z = self._z_scores(check_features(self, X))
        if self.variant == "cosine":
            norms = np.linalg.norm(z, axis=1)[:, None] * np.linalg.norm(self.centroids_, axis=1)
            products = z[:, None, :] * self.centroids_[None, :, :]
            closeness = products / np.where(norms > 0, norms, 1.0)[:, :, None]
        else:
            gaps = np.abs(z[:, None, :] - self.centroids_[None, :, :])
            closeness = -gaps * self.weights_ / max(self.active_.sum(), 1)
        result: FloatArray = closeness - closeness.mean(axis=1, keepdims=True)
        return result

    def _z_scores(self, matrix: FloatArray) -> FloatArray:
        z = np.zeros_like(matrix)
        np.divide(matrix - self.mean_, self.scale_, out=z, where=self.active_)
        return z

    def _feature_weights(self) -> FloatArray:
        weights: FloatArray = self.active_.astype(np.float64)
        if self.variant == "eder":
            order = np.argsort(-np.where(self.active_, self.mean_, -np.inf), kind="stable")
            n = int(self.active_.sum())
            weights[order[:n]] = (n - np.arange(n)) / max(n, 1)
        return weights
