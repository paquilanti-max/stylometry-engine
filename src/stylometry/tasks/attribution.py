"""Closed-set authorship attribution: which of these authors wrote this?"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from stylometry._types import FloatArray
from stylometry.evaluation.cross_validator import build_pipeline
from stylometry.features.pipeline import FeaturePipeline
from stylometry.models.base import StyleModel
from stylometry.models.svm_model import SVMModel
from stylometry.tasks._common import PersistentTask, check_labels, check_texts, default_features


@dataclass(frozen=True)
class Candidate:
    """One author and the probability the model gives them."""

    author: str
    probability: float


@dataclass(frozen=True)
class Evidence:
    """A feature and how much it favours the chosen author.

    The unit depends on the model; only signs and ranks within one prediction
    are meaningful.
    """

    feature: str
    weight: float


@dataclass(frozen=True)
class Attribution:
    """Result for one text.

    ``candidates`` holds every known author, most probable first. ``evidence``
    is empty when the model cannot explain single predictions.
    """

    author: str
    probability: float
    candidates: tuple[Candidate, ...]
    evidence: tuple[Evidence, ...]


class AuthorAttributor(PersistentTask):
    """Ranks a closed set of authors for each text.

    The true author is assumed to be among the training authors: a stranger's
    text is still attributed to somebody. Use ``AuthorVerifier`` otherwise.

    Args:
        features: Feature pipeline, the standard extractors by default.
        model: Any ``StyleModel``, a calibrated linear SVM by default.
        evidence_size: Number of features reported per prediction.
    """

    def __init__(
        self,
        features: FeaturePipeline | None = None,
        model: StyleModel | None = None,
        evidence_size: int = 10,
    ) -> None:
        self.features = features
        self.model = model
        self.evidence_size = evidence_size

    def fit(self, texts: Sequence[str], authors: Sequence[str]) -> Self:
        """Learn the style of each author."""
        documents = check_texts(texts)
        labels = np.asarray(check_labels(documents, authors))
        self.pipeline_: Pipeline = self.build().fit(documents, labels)
        self.authors_: tuple[str, ...] = tuple(self.pipeline_.classes_.tolist())
        return self

    def build(self) -> Pipeline:
        """Return the unfitted text-to-author pipeline, e.g. to cross-validate it."""
        model = clone(self.model) if self.model is not None else SVMModel()
        if model.input_kind == "text":
            return build_pipeline(None, model)
        features = clone(self.features) if self.features is not None else default_features()
        return build_pipeline(features, model)

    def predict(self, texts: Sequence[str]) -> list[Attribution]:
        """Attribute each text."""
        self._check_fitted()
        documents = check_texts(texts)
        model = self.pipeline_.named_steps["model"]
        if model.input_kind == "text":
            proba, contributions = model.predict_proba(documents), None
        else:
            matrix = self.pipeline_.named_steps["features"].transform(documents)
            proba, contributions = model.predict_proba(matrix), _contributions(model, matrix)
        results = []
        for row, probabilities in enumerate(proba):
            order = np.argsort(-probabilities, kind="stable")
            candidates = tuple(Candidate(self.authors_[i], float(probabilities[i])) for i in order)
            evidence = () if contributions is None else self._evidence(contributions[row, order[0]])
            best = candidates[0]
            results.append(Attribution(best.author, best.probability, candidates, evidence))
        return results

    def _evidence(self, weights: FloatArray) -> tuple[Evidence, ...]:
        names = self.pipeline_.named_steps["features"].get_feature_names_out()
        order = np.argsort(-np.abs(weights), kind="stable")[: self.evidence_size]
        return tuple(Evidence(str(names[i]), float(weights[i])) for i in order if weights[i] != 0)

    def _check_fitted(self) -> None:
        if not hasattr(self, "pipeline_"):
            raise RuntimeError("call fit first")


def _contributions(model: Any, matrix: FloatArray) -> FloatArray | None:
    if not hasattr(model, "contributions") or getattr(model, "kernel", "linear") != "linear":
        return None
    result: FloatArray = model.contributions(matrix)
    return result
