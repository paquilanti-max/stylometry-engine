"""Leak-free cross-validation of a whole text-to-label pipeline."""

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from stylometry._types import FloatArray, LabelArray
from stylometry.evaluation.metrics import ClassificationScores, classification_scores


@dataclass(frozen=True)
class Interval:
    """A point estimate with its bootstrap confidence bounds."""

    estimate: float
    low: float
    high: float
    confidence: float


@dataclass(frozen=True, eq=False)
class CrossValidationResult:
    """Out-of-fold predictions of a pipeline and their scores.

    ``proba[i]`` comes from the only fold whose training part excluded text
    ``i``; ``fold[i]`` is that fold.
    """

    classes: LabelArray
    y_true: LabelArray
    proba: FloatArray
    fold: LabelArray
    scores: ClassificationScores
    accuracy: Interval
    macro_f1: Interval
    fold_accuracies: tuple[float, ...]


def build_pipeline(features: Any, model: Any) -> Pipeline:
    """Chain feature extraction and a model; text models skip the features."""
    if getattr(model, "input_kind", "features") == "text":
        return Pipeline([("model", model)])
    return Pipeline([("features", features), ("model", model)])


def bootstrap_interval(
    metric: Callable[[LabelArray], float],
    n: int,
    *,
    groups: Any = None,
    confidence: float = 0.95,
    samples: int = 1000,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap of ``metric``, a function of the selected indices.

    With ``groups``, whole groups are resampled: texts from one source are not
    independent, and resampling them one by one gives intervals that are too
    narrow. The model is not refitted, so the interval covers the choice of
    test texts, not of training texts.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    units = [np.array([i]) for i in range(n)]
    if groups is not None:
        labels = np.asarray(groups)
        units = [np.flatnonzero(labels == group) for group in np.unique(labels)]
    rng = np.random.default_rng(seed)
    values = [
        metric(np.concatenate([units[i] for i in rng.integers(len(units), size=len(units))]))
        for _ in range(samples)
    ]
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return Interval(float(metric(np.arange(n))), float(low), float(high), confidence)


def _macro_f1(true: LabelArray, predicted: LabelArray, n_classes: int) -> float:
    """Macro F1 on integer codes; plain numpy, as the bootstrap calls it often."""
    hits = np.bincount(true[true == predicted], minlength=n_classes)
    total = np.bincount(true, minlength=n_classes) + np.bincount(predicted, minlength=n_classes)
    present = total > 0
    return float((2 * hits[present] / total[present]).mean())


class CrossValidator:
    """Stratified, optionally group-aware K-fold evaluation.

    The estimator is cloned and refitted from raw texts in each fold, so its
    vocabulary, scaler and calibration never see the held-out texts.

    Args:
        n_splits: Number of folds.
        seed: Seed of the folds and of the bootstrap.
        confidence: Level of the confidence intervals.
        bootstrap_samples: Number of bootstrap resamples.
    """

    def __init__(
        self,
        n_splits: int = 5,
        seed: int = 0,
        confidence: float = 0.95,
        bootstrap_samples: int = 1000,
    ) -> None:
        self.n_splits = n_splits
        self.seed = seed
        self.confidence = confidence
        self.bootstrap_samples = bootstrap_samples

    def split(self, y: Any, groups: Any = None) -> list[tuple[LabelArray, LabelArray]]:
        """Return ``(train, test)`` indices; a group never sits on both sides.

        Raises:
            ValueError: If an author has too few texts or groups to be both
                trained on and tested in every fold.
        """
        labels = np.asarray(y)
        for author in np.unique(labels):
            mine = labels == author
            units = int(mine.sum()) if groups is None else len(np.unique(np.asarray(groups)[mine]))
            if units < self.n_splits:
                kind = "texts" if groups is None else "groups"
                raise ValueError(
                    f"author '{author}' has {units} {kind}, fewer than the {self.n_splits} folds"
                )
        kind_of_split = StratifiedKFold if groups is None else StratifiedGroupKFold
        splitter = kind_of_split(self.n_splits, shuffle=True, random_state=self.seed)
        folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
        everyone = set(np.unique(labels))
        if any(set(np.unique(labels[train])) != everyone for train, _ in folds):
            raise ValueError("a fold leaves an author out of training; use fewer folds")
        return folds

    def evaluate(
        self, estimator: Any, texts: Sequence[str], y: Any, groups: Any = None
    ) -> CrossValidationResult:
        """Cross-validate ``estimator``, which maps raw texts to labels.

        Args:
            estimator: Unfitted estimator, e.g. from :func:`build_pipeline`.
            texts: Raw texts.
            y: Author of each text.
            groups: Source of each text (book, thread, prompt...), kept whole.
        """
        proba, fold = self.predict_out_of_fold(estimator, texts, y, groups)
        return self.summarise(y, proba, fold, groups)

    def predict_out_of_fold(
        self, estimator: Any, texts: Sequence[str], y: Any, groups: Any = None
    ) -> tuple[FloatArray, LabelArray]:
        """Return each text's probabilities from a model that never saw it, and its fold."""
        labels = np.asarray(y)
        if len(texts) != len(labels) or (groups is not None and len(groups) != len(labels)):
            raise ValueError("texts, labels and groups must have the same length")
        proba = np.zeros((len(labels), len(np.unique(labels))))
        fold = np.zeros(len(labels), dtype=np.int64)
        for number, (train, test) in enumerate(self.split(labels, groups)):
            fitted = clone(estimator).fit([texts[i] for i in train], labels[train])
            proba[test] = fitted.predict_proba([texts[i] for i in test])
            fold[test] = number
        return proba, fold

    def summarise(
        self, y: Any, proba: FloatArray, fold: LabelArray, groups: Any = None
    ) -> CrossValidationResult:
        """Score out-of-fold probabilities, columns in sorted author order."""
        labels = np.asarray(y)
        classes = np.unique(labels)
        if groups is not None and len(np.unique(np.asarray(groups))) < 10:
            warnings.warn("fewer than 10 groups: confidence intervals are rough", stacklevel=2)

        true = np.searchsorted(classes, labels)
        predicted = proba.argmax(axis=1)
        hits = true == predicted

        def interval(metric: Callable[[LabelArray], float]) -> Interval:
            return bootstrap_interval(
                metric,
                len(labels),
                groups=groups,
                confidence=self.confidence,
                samples=self.bootstrap_samples,
                seed=self.seed,
            )

        return CrossValidationResult(
            classes=classes,
            y_true=labels,
            proba=proba,
            fold=fold,
            scores=classification_scores(labels, proba, classes),
            accuracy=interval(lambda index: float(hits[index].mean())),
            macro_f1=interval(lambda index: _macro_f1(true[index], predicted[index], len(classes))),
            fold_accuracies=tuple(float(hits[fold == k].mean()) for k in np.unique(fold)),
        )
