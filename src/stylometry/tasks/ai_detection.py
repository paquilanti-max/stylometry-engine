"""AI-text detection with a controlled false-positive rate."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from stylometry._types import FloatArray
from stylometry.document import Document
from stylometry.evaluation.cross_validator import CrossValidator, build_pipeline
from stylometry.evaluation.metrics import BinaryScores, binary_scores
from stylometry.features.pipeline import FeaturePipeline
from stylometry.models.base import StyleModel
from stylometry.models.svm_model import SVMModel
from stylometry.tasks._common import PersistentTask, check_labels, check_texts, default_features


@dataclass(frozen=True)
class Detection:
    """Result for one text.

    ``verdict`` is ``"ai"`` only above the threshold chosen for the target
    false-positive rate, and ``"undecided"`` for texts that are too short or
    fall between the two answers.
    """

    verdict: Literal["ai", "human", "undecided"]
    score: float
    threshold: float
    n_words: int
    reason: str


def false_positive_threshold(human_scores: FloatArray, target: float) -> float:
    """Return the score that a new human text exceeds with probability <= ``target``.

    This is the split-conformal quantile. It holds on average for human texts
    exchangeable with ``human_scores``: same genre, length and population.

    Raises:
        ValueError: If there are too few human texts to support ``target``.
    """
    if not 0 < target < 1:
        raise ValueError("the target false-positive rate must lie strictly between 0 and 1")
    n = len(human_scores)
    # The epsilon absorbs rounding such as 0.01 * 100 -> 1.0000000000000002.
    allowed = math.floor(target * (n + 1) + 1e-9)
    if allowed < 1:
        needed = math.ceil(1 / target - 1e-9) - 1
        raise ValueError(
            f"a false-positive rate of {target:g} needs at least {needed} human texts, got {n}"
        )
    return float(np.sort(human_scores)[n - allowed])


class AIDetector(PersistentTask):
    """Scores how much a text resembles the AI-written training texts.

    Warning:
        Never use the result as the only evidence against a person. The
        false-positive rate only holds for texts like the training ones; it
        is unknown for other genres, for non-native writers, for edited or
        translated texts, and for generators absent from the training data.

    Args:
        features: Feature pipeline, the standard extractors by default.
        model: Any ``StyleModel``, a calibrated linear SVM by default.
        target_fpr: Accepted share of human texts flagged as AI. The default
            needs at least 99 human training texts.
        min_words: Shorter texts are always "undecided".
        folds: Folds used to score the training texts out of sample.
        random_state: Seed of the folds.
    """

    def __init__(
        self,
        features: FeaturePipeline | None = None,
        model: StyleModel | None = None,
        target_fpr: float = 0.01,
        min_words: int = 100,
        folds: int = 5,
        random_state: int = 0,
    ) -> None:
        self.features = features
        self.model = model
        self.target_fpr = target_fpr
        self.min_words = min_words
        self.folds = folds
        self.random_state = random_state

    def fit(
        self, texts: Sequence[str], labels: Sequence[str], groups: Sequence[Any] | None = None
    ) -> Self:
        """Fit the detector and choose its threshold out of sample.

        Args:
            texts: Training texts.
            labels: ``"ai"`` or ``"human"`` for each text.
            groups: Prompt or source of each text, kept whole across folds.
        """
        documents = check_texts(texts)
        names = check_labels(documents, labels)
        if set(names) != {"ai", "human"}:
            raise ValueError(f"labels must be 'ai' and 'human', got {sorted(set(names))}")
        truth = np.array([name == "ai" for name in names], dtype=np.int64)
        # Fail before the expensive part if the target is out of reach.
        false_positive_threshold(np.zeros(int((truth == 0).sum())), self.target_fpr)
        validator = CrossValidator(self.folds, seed=self.random_state)
        proba, _ = validator.predict_out_of_fold(self.build(), documents, truth, groups)
        self.threshold_ = false_positive_threshold(proba[truth == 0, 1], self.target_fpr)
        self.held_out_scores_: BinaryScores = binary_scores(truth, proba[:, 1])
        self.pipeline_: Pipeline = self.build().fit(documents, truth)
        return self

    def build(self) -> Pipeline:
        """Return the unfitted text-to-label pipeline."""
        model = clone(self.model) if self.model is not None else SVMModel()
        if model.input_kind == "text":
            return build_pipeline(None, model)
        features = clone(self.features) if self.features is not None else default_features()
        return build_pipeline(features, model)

    def predict(self, texts: Sequence[str]) -> list[Detection]:
        """Give a verdict on each text."""
        self._check_fitted()
        documents = check_texts(texts)
        scores = self.pipeline_.predict_proba(documents)[:, 1]
        return [
            self._detection(float(score), len(Document(text).words))
            for score, text in zip(scores, documents, strict=True)
        ]

    def _detection(self, score: float, n_words: int) -> Detection:
        verdict: Literal["ai", "human", "undecided"]
        if n_words < self.min_words:
            verdict, reason = "undecided", f"fewer than {self.min_words} words"
        elif score > self.threshold_:
            verdict, reason = "ai", f"above the threshold for a {self.target_fpr:.1%} target"
        elif score < 0.5:
            verdict, reason = "human", "closer to the human training texts"
        else:
            verdict, reason = "undecided", "resembles AI texts, but so do some human ones"
        return Detection(verdict, score, self.threshold_, n_words, reason)

    def _check_fitted(self) -> None:
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("call fit first")
