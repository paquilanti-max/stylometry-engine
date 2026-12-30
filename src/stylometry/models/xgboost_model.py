"""Gradient boosted trees (optional extra ``boost``)."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from sklearn.utils.class_weight import compute_sample_weight

from stylometry._types import FloatArray, LabelArray
from stylometry.models._validation import check_features, check_training_data
from stylometry.models.base import StyleModel
from stylometry.models.importance import rank_importances


class XGBoostModel(StyleModel):
    """XGBoost with string labels and class-balanced sample weights.

    Args:
        n_estimators: Boosting rounds.
        max_depth: Depth of each tree.
        learning_rate: Shrinkage of each round.
        subsample: Share of texts drawn for each tree.
        colsample_bytree: Share of features drawn for each tree.
        reg_lambda: L2 penalty on leaf values.
        random_state: Seed.
        n_jobs: Threads.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.5,
        reg_lambda: float = 1.0,
        random_state: int = 0,
        n_jobs: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> Self:
        """Boost the trees.

        Raises:
            ImportError: If XGBoost is not installed.
        """
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ImportError(
                "XGBoostModel needs XGBoost: pip install 'stylometry-engine[boost]'"
            ) from error
        matrix, labels = check_training_data(X, y)
        self.classes_: LabelArray
        self.classes_, encoded = np.unique(labels, return_inverse=True)
        self.n_features_in_ = matrix.shape[1]
        self.booster_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            tree_method="hist",
        ).fit(matrix, encoded, sample_weight=compute_sample_weight("balanced", encoded))
        self.feature_importances_: FloatArray = self.booster_.feature_importances_
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return the boosted class probabilities."""
        raw = self.booster_.predict_proba(check_features(self, X)).astype(np.float64)
        probabilities: FloatArray = raw / raw.sum(axis=1, keepdims=True)
        return probabilities

    def ranked_importances(
        self, feature_names: Sequence[str], top: int | None = None
    ) -> list[tuple[str, float]]:
        """Return ``(feature, gain)`` pairs, most important first."""
        return rank_importances(self.feature_importances_, feature_names, top)
