"""Combine several models by voting or stacking."""

from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from stylometry._types import FloatArray, LabelArray
from stylometry.models._validation import check_features, check_training_data, usable_folds
from stylometry.models.base import StyleModel

NamedModels = Sequence[tuple[str, StyleModel]]


def _check_members(models: NamedModels) -> None:
    names = [name for name, _ in models]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("an ensemble needs at least 2 models with distinct names")
    if any(model.input_kind != "features" for _, model in models):
        raise ValueError("ensembles combine feature-based models only")


class VotingModel(StyleModel):
    """Weighted soft or majority vote.

    Args:
        models: ``(name, model)`` pairs; clones are fitted, not the originals.
        voting: ``"soft"`` averages probabilities. ``"majority"`` returns vote
            shares, ties being settled by the averaged probabilities.
        weights: One positive weight per model, equal by default.
    """

    def __init__(
        self,
        models: NamedModels,
        voting: Literal["soft", "majority"] = "soft",
        weights: Sequence[float] | None = None,
    ) -> None:
        self.models = models
        self.voting = voting
        self.weights = weights

    def fit(self, X: Any, y: Any) -> Self:
        """Fit a clone of every member."""
        _check_members(self.models)
        if self.voting not in ("soft", "majority"):
            raise ValueError(f"unknown voting {self.voting!r}")
        weights = np.ones(len(self.models)) if self.weights is None else np.asarray(self.weights)
        if len(weights) != len(self.models) or (weights <= 0).any():
            raise ValueError("weights must be positive, one per model")
        matrix, labels = check_training_data(X, y)
        self.weights_: FloatArray = weights / weights.sum()
        self.members_ = [clone(model).fit(matrix, labels) for _, model in self.models]
        self.classes_: LabelArray = np.unique(labels)
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return averaged probabilities or vote shares."""
        matrix = check_features(self, X)
        stacked = np.stack([member.predict_proba(matrix) for member in self.members_])
        soft: FloatArray = np.tensordot(self.weights_, stacked, axes=1)
        if self.voting == "soft":
            return soft
        votes = np.eye(len(self.classes_))[stacked.argmax(axis=2)]
        # The small soft term only matters between equally voted classes.
        shares: FloatArray = np.tensordot(self.weights_, votes, axes=1) + 1e-6 * soft
        result: FloatArray = shares / shares.sum(axis=1, keepdims=True)
        return result


class StackingModel(StyleModel):
    """A logistic regression over the members' out-of-fold probabilities.

    The meta-model never sees a probability produced by a member that was
    trained on the same text; otherwise it would trust whichever overfits most.

    Args:
        models: ``(name, model)`` pairs; clones are fitted, not the originals.
        folds: Upper bound on the number of folds.
        C: Inverse regularisation of the meta-model.
        random_state: Seed of the folds.
    """

    def __init__(
        self, models: NamedModels, folds: int = 5, C: float = 1.0, random_state: int = 0
    ) -> None:
        self.models = models
        self.folds = folds
        self.C = C
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> Self:
        """Fit the meta-model out of fold, then every member on all the data."""
        _check_members(self.models)
        matrix, labels = check_training_data(X, y)
        splitter = StratifiedKFold(
            usable_folds(labels, self.folds), shuffle=True, random_state=self.random_state
        )
        meta_features = np.hstack(
            [
                cross_val_predict(clone(model), matrix, labels, cv=splitter, method="predict_proba")
                for _, model in self.models
            ]
        )
        self.meta_ = LogisticRegression(C=self.C, max_iter=2_000).fit(meta_features, labels)
        self.members_ = [clone(model).fit(matrix, labels) for _, model in self.models]
        self.classes_: LabelArray = self.meta_.classes_
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return the meta-model's probabilities."""
        matrix = check_features(self, X)
        meta_features = np.hstack([member.predict_proba(matrix) for member in self.members_])
        probabilities: FloatArray = self.meta_.predict_proba(meta_features)
        return probabilities
