"""Classification, detection and verification metrics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from stylometry._types import FloatArray, LabelArray


@dataclass(frozen=True)
class AuthorScore:
    """Precision, recall and F1 of one author over ``support`` texts."""

    author: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class ClassificationScores:
    """Closed-set attribution scores.

    ``confusion`` has true authors in rows and predicted ones in columns, both
    in the order of ``authors``.
    """

    accuracy: float
    macro_f1: float
    micro_f1: float
    top_k_accuracy: dict[int, float]
    authors: tuple[str, ...]
    per_author: tuple[AuthorScore, ...]
    confusion: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class BinaryScores:
    """Scores of a probabilistic binary detector."""

    roc_auc: float
    tpr_at_1pct_fpr: float
    brier: float
    ece: float


def _binary_input(y_true: Any, scores: Any) -> tuple[FloatArray, FloatArray]:
    truth = np.asarray(y_true)
    values = np.asarray(scores, dtype=np.float64)
    if truth.shape != values.shape or truth.ndim != 1:
        raise ValueError("labels and scores must be 1-d and equally long")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("binary labels must be 0 or 1")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return truth.astype(np.float64), values


def _both_classes(truth: FloatArray) -> None:
    if truth.min(initial=1) == truth.max(initial=0):
        raise ValueError("this metric needs both positive and negative examples")


def top_k_accuracy(y_true: Any, proba: FloatArray, classes: Any, k: int) -> float:
    """Share of texts whose author is among the ``k`` most probable ones.

    An author absent from ``classes`` always counts as a miss.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    best = np.argsort(-np.asarray(proba), axis=1, kind="stable")[:, :k]
    return float((np.asarray(classes)[best] == np.asarray(y_true)[:, None]).any(axis=1).mean())


def classification_scores(
    y_true: Any, proba: FloatArray, classes: Any, top_k: tuple[int, ...] = (1, 3)
) -> ClassificationScores:
    """Score class probabilities against the true authors."""
    truth = np.asarray(y_true)
    known = np.asarray(classes)
    predicted = known[np.asarray(proba).argmax(axis=1)]
    authors: LabelArray = np.union1d(truth, known)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=authors, zero_division=0
    )
    return ClassificationScores(
        accuracy=float(accuracy_score(truth, predicted)),
        macro_f1=float(f1_score(truth, predicted, average="macro", zero_division=0)),
        micro_f1=float(f1_score(truth, predicted, average="micro", zero_division=0)),
        top_k_accuracy={
            k: top_k_accuracy(truth, proba, known, k) for k in top_k if k < len(known) or k == 1
        },
        authors=tuple(str(author) for author in authors),
        per_author=tuple(
            AuthorScore(str(a), float(p), float(r), float(f), int(s))
            for a, p, r, f, s in zip(authors, precision, recall, f1, support, strict=True)
        ),
        confusion=tuple(
            tuple(int(n) for n in row) for row in confusion_matrix(truth, predicted, labels=authors)
        ),
    )


def tpr_at_fpr(y_true: Any, scores: Any, max_fpr: float = 0.01) -> float:
    """Best true-positive rate among thresholds with at most ``max_fpr`` false positives.

    With fewer than ``1 / max_fpr`` negatives this means "no false positive at
    all", a noisy estimate.
    """
    truth, values = _binary_input(y_true, scores)
    _both_classes(truth)
    fpr, tpr, _ = roc_curve(truth, values, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def expected_calibration_error(y_true: Any, proba: Any, bins: int = 10) -> float:
    """Mean gap between the predicted probability and the observed frequency.

    Uses equal-width bins over the probability of the positive class, each bin
    weighing its share of the texts.
    """
    truth, values = _binary_input(y_true, proba)
    if values.min() < 0 or values.max() > 1:
        raise ValueError("probabilities must lie in [0, 1]")
    index = np.minimum((values * bins).astype(int), bins - 1)
    gaps = np.bincount(index, weights=values - truth, minlength=bins)
    return float(np.abs(gaps).sum() / len(values))


def binary_scores(y_true: Any, proba: Any) -> BinaryScores:
    """Score the probability of the positive class."""
    truth, values = _binary_input(y_true, proba)
    _both_classes(truth)
    return BinaryScores(
        roc_auc=float(roc_auc_score(truth, values)),
        tpr_at_1pct_fpr=tpr_at_fpr(truth, values, 0.01),
        brier=float(brier_score_loss(truth, values)),
        ece=expected_calibration_error(truth, values),
    )


def c_at_1(y_true: Any, scores: Any) -> float:
    """Accuracy that rewards leaving hard problems unanswered.

    A score of exactly 0.5 means "undecided"; above is a yes, below a no.
    ``c@1 = (n_correct + n_undecided * n_correct / n) / n`` (Peñas & Rodrigo,
    2011), the measure of the PAN verification tasks.
    """
    truth, values = _binary_input(y_true, scores)
    n = len(values)
    undecided = values == 0.5
    correct = ((values > 0.5) == (truth == 1)) & ~undecided
    return float((correct.sum() + undecided.sum() * correct.sum() / n) / n)


def equal_error_rate(y_true: Any, scores: Any) -> float:
    """Error rate where false acceptances equal false rejections.

    Interpolated linearly between the two thresholds around the crossing.
    """
    truth, values = _binary_input(y_true, scores)
    _both_classes(truth)
    fpr, tpr, _ = roc_curve(truth, values, drop_intermediate=False)
    gap = fpr - (1 - tpr)
    after = int(np.argmax(gap >= 0))
    before = after - 1  # The curve starts at (0, 0), where the gap is -1.
    share = -gap[before] / (gap[after] - gap[before])
    return float(fpr[before] + share * (fpr[after] - fpr[before]))
