"""Random forest over stylistic features."""

from collections.abc import Sequence
from typing import Any, Self

from sklearn.ensemble import RandomForestClassifier

from stylometry._types import FloatArray, LabelArray
from stylometry.models._validation import check_features, check_training_data
from stylometry.models.base import StyleModel
from stylometry.models.importance import rank_importances


class RandomForestModel(StyleModel):
    """Bagged decision trees with impurity-based feature importances.

    Args:
        n_estimators: Number of trees.
        max_depth: Depth limit, ``None`` for fully grown trees.
        min_samples_leaf: Minimum number of texts in a leaf.
        class_weight: ``"balanced"`` or ``None``.
        random_state: Seed.
        n_jobs: Parallel workers.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        class_weight: str | None = "balanced",
        random_state: int = 0,
        n_jobs: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> Self:
        """Grow the forest."""
        matrix, labels = check_training_data(X, y)
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(matrix, labels)
        self.classes_: LabelArray = self.forest_.classes_
        self.n_features_in_ = matrix.shape[1]
        self.feature_importances_: FloatArray = self.forest_.feature_importances_
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return the mean class frequency of the reached leaves."""
        probabilities: FloatArray = self.forest_.predict_proba(check_features(self, X))
        return probabilities

    def ranked_importances(
        self, feature_names: Sequence[str], top: int | None = None
    ) -> list[tuple[str, float]]:
        """Return ``(feature, importance)`` pairs, most important first."""
        return rank_importances(self.feature_importances_, feature_names, top)
