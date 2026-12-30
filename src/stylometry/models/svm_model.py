"""Support vector machines with calibrated probabilities."""

from typing import Any, Literal, Self

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from stylometry._types import FloatArray, LabelArray
from stylometry.models._validation import check_features, check_training_data, usable_folds
from stylometry.models.base import StyleModel


class SVMModel(StyleModel):
    """Standardised features followed by a linear or RBF support vector machine.

    Probabilities come from Platt scaling on out-of-fold decision values, with
    the scaler refitted in each fold. :meth:`predict` returns the most probable
    class, so labels and probabilities never disagree.

    Args:
        kernel: ``"linear"`` (many features) or ``"rbf"``.
        C: Inverse regularisation strength.
        gamma: RBF width; ignored by the linear kernel.
        class_weight: ``"balanced"`` or ``None``.
        calibration_folds: Upper bound; reduced for authors with few texts.
        random_state: Seed of the solver and of the calibration folds.
    """

    def __init__(
        self,
        kernel: Literal["linear", "rbf"] = "linear",
        C: float = 1.0,
        gamma: float | str = "scale",
        class_weight: str | None = "balanced",
        calibration_folds: int = 5,
        random_state: int = 0,
    ) -> None:
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.calibration_folds = calibration_folds
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> Self:
        """Fit the scaler, the machine and the calibrator."""
        matrix, labels = check_training_data(X, y)
        folds = StratifiedKFold(
            usable_folds(labels, self.calibration_folds),
            shuffle=True,
            random_state=self.random_state,
        )
        # ensemble=False keeps a single machine, hence a single set of weights.
        self.calibrated_ = CalibratedClassifierCV(
            make_pipeline(StandardScaler(), self._machine()),
            method="sigmoid",
            cv=folds,
            ensemble=False,
        ).fit(matrix, labels)
        self.classes_: LabelArray = self.calibrated_.classes_
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return calibrated probabilities."""
        probabilities: FloatArray = self.calibrated_.predict_proba(check_features(self, X))
        return probabilities

    def contributions(self, X: Any) -> FloatArray:
        """Return weight times standardised value, per text, class and feature.

        Raises:
            ValueError: For the RBF kernel, which has no per-feature weights.
        """
        if self.kernel != "linear":
            raise ValueError("feature contributions need the linear kernel")
        matrix = check_features(self, X)
        scaler, machine = self.calibrated_.calibrated_classifiers_[0].estimator
        weights = machine.coef_
        if len(self.classes_) == 2:
            weights = np.vstack([-weights[0], weights[0]])
        result: FloatArray = scaler.transform(matrix)[:, None, :] * weights[None, :, :]
        return result

    def _machine(self) -> Any:
        if self.kernel == "linear":
            return LinearSVC(
                C=self.C,
                class_weight=self.class_weight,
                # "auto" picks the primal solver as soon as texts outnumber
                # features. It was about 20 times slower on Reuters C50.
                dual=True,
                max_iter=20_000,
                random_state=self.random_state,
            )
        if self.kernel == "rbf":
            return SVC(C=self.C, gamma=self.gamma, class_weight=self.class_weight)
        raise ValueError(f"unknown kernel {self.kernel!r}")


def tune_svm(
    X: Any,
    y: Any,
    *,
    param_grid: dict[str, list[Any]] | list[dict[str, list[Any]]] | None = None,
    folds: int = 3,
    random_state: int = 0,
    n_jobs: int | None = None,
) -> SVMModel:
    """Return the :class:`SVMModel` with the best cross-validated macro F1.

    Pass training data only: the selected score is optimistic, so the final
    estimate needs texts that took no part in the search.
    """
    _, labels = check_training_data(X, y)
    grid = param_grid or [
        {"kernel": ["linear"], "C": [0.001, 0.01, 0.1, 1.0]},
        {"kernel": ["rbf"], "C": [1.0, 10.0], "gamma": ["scale", 0.001]},
    ]
    splitter = StratifiedKFold(usable_folds(labels, folds), shuffle=True, random_state=random_state)
    search = GridSearchCV(
        SVMModel(random_state=random_state), grid, scoring="f1_macro", cv=splitter, n_jobs=n_jobs
    ).fit(X, y)
    best: SVMModel = search.best_estimator_
    return best
