"""Open-set authorship verification: did the same person write these texts?"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Self

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from stylometry._types import FloatArray, LabelArray
from stylometry.evaluation.metrics import (
    BinaryScores,
    binary_scores,
    c_at_1,
    equal_error_rate,
)
from stylometry.features.pipeline import FeaturePipeline
from stylometry.tasks._common import PersistentTask, check_labels, check_texts, default_features


@dataclass(frozen=True)
class Verification:
    """Result for one question.

    ``same_author`` is ``None`` when the probability is too close to one half
    to answer. ``probability`` assumes that both answers were equally likely
    beforehand.
    """

    same_author: bool | None
    probability: float
    similarity: float


@dataclass(frozen=True)
class VerificationCalibration:
    """Quality on pairs of authors unseen by the features and the scaler.

    The two calibration parameters were fitted on these very pairs, so the
    probabilities (not the ranking measures) look slightly better than they
    are.
    """

    n_pairs: int
    scores: BinaryScores
    equal_error_rate: float
    c_at_1: float


class AuthorVerifier(PersistentTask):
    """Compares styles by the cosine of standardised features.

    Neither author needs to belong to the training corpus, which only teaches
    how similar two texts by one person, or by two people, usually are. That
    is learned on held-out authors: the reference authors are split into
    folds, features and scaler are fitted on the other folds, and a logistic
    regression turns the pooled pair similarities into probabilities.

    Args:
        features: Feature pipeline, the standard extractors by default.
        min_confidence: Answer only if the probability of either side reaches
            this value; ``0.5`` always answers.
        max_pairs: Upper bound on the calibration pairs of each kind.
        folds: Upper bound on the number of author folds.
        random_state: Seed of the folds and of the pairs.
    """

    def __init__(
        self,
        features: FeaturePipeline | None = None,
        min_confidence: float = 0.6,
        max_pairs: int = 2000,
        folds: int = 5,
        random_state: int = 0,
    ) -> None:
        self.features = features
        self.min_confidence = min_confidence
        self.max_pairs = max_pairs
        self.folds = folds
        self.random_state = random_state

    def fit(
        self, texts: Sequence[str], authors: Sequence[str], sources: Sequence[Any] | None = None
    ) -> Self:
        """Learn the representation and calibrate it on held-out authors.

        Args:
            texts: Reference texts, ideally close in genre to the real case.
            authors: Author of each text; at least 4, with several texts each.
            sources: Origin of each text (book, thread...). Two texts of one
                source are never used as a same-author pair: they would share
                a topic, not only a style.
        """
        if not 0.5 <= self.min_confidence < 1:
            raise ValueError("min_confidence must lie in [0.5, 1)")
        documents = check_texts(texts)
        labels = np.asarray(check_labels(documents, authors))
        origins = None if sources is None else np.asarray(check_labels(documents, sources))
        similarity, same = self._held_out_similarities(documents, labels, origins)

        self.calibrator_ = LogisticRegression().fit(similarity[:, None], same)
        if self.calibrator_.coef_[0, 0] <= 0:
            warnings.warn(
                "same-author pairs are not more similar than the others: "
                "these features cannot verify authorship on this corpus",
                stacklevel=2,
            )
        proba = self.calibrator_.predict_proba(similarity[:, None])[:, 1]
        self.calibration_ = VerificationCalibration(
            n_pairs=len(same),
            scores=binary_scores(same, proba),
            equal_error_rate=equal_error_rate(same, proba),
            c_at_1=c_at_1(same, np.where(self._undecided(proba), 0.5, proba)),
        )
        self.representation_: Pipeline = self._representation().fit(documents)
        return self

    def verify(self, questioned: str, known: Sequence[str]) -> Verification:
        """Compare one text with one or more texts of a known author.

        Similarities to the known texts are averaged. Calibration used single
        pairs, so probabilities are conservative with several known texts.
        """
        self._check_fitted()
        vectors = self._vectors(
            self.representation_, [*check_texts([questioned]), *check_texts(known)]
        )
        similarity = float((vectors[1:] @ vectors[0]).mean())
        probability = float(self.calibrator_.predict_proba([[similarity]])[0, 1])
        undecided = bool(self._undecided(np.array([probability]))[0])
        return Verification(None if undecided else probability > 0.5, probability, similarity)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[Verification]:
        """Answer "same author?" for each pair of texts."""
        return [self.verify(first, [second]) for first, second in pairs]

    def _held_out_similarities(
        self, texts: list[str], labels: LabelArray, sources: LabelArray | None
    ) -> tuple[FloatArray, LabelArray]:
        rng = np.random.default_rng(self.random_state)
        names = rng.permutation(np.unique(labels))
        if len(names) < 4:
            raise ValueError("verification needs at least 4 reference authors")
        # Two held-out authors per fold is the minimum for different-author pairs.
        n_folds = max(2, min(self.folds, len(names) // 2))
        similarities: list[FloatArray] = []
        answers: list[LabelArray] = []
        for held_out in np.array_split(names, n_folds):
            inside = np.isin(labels, held_out)
            index = np.flatnonzero(inside)
            same, different = self._pairs(index, labels, sources)
            size = min(len(same), len(different), -(-self.max_pairs // n_folds))
            if size == 0:
                continue
            fitted = self._representation().fit([texts[i] for i in np.flatnonzero(~inside)])
            held = self._vectors(fitted, [texts[i] for i in index])
            vectors = np.zeros((len(texts), held.shape[1]))
            vectors[index] = held
            for pairs, answer in ((same, 1), (different, 0)):
                chosen = pairs[rng.choice(len(pairs), size, replace=False)]
                similarities.append((vectors[chosen[:, 0]] * vectors[chosen[:, 1]]).sum(axis=1))
                answers.append(np.full(size, answer))
        if not similarities:
            raise ValueError("no same-author pair to calibrate on: give several texts per author")
        return np.concatenate(similarities), np.concatenate(answers)

    @staticmethod
    def _pairs(
        index: LabelArray, labels: LabelArray, sources: LabelArray | None
    ) -> tuple[LabelArray, LabelArray]:
        pairs = np.array(list(combinations(index.tolist(), 2)), dtype=np.int64).reshape(-1, 2)
        same = labels[pairs[:, 0]] == labels[pairs[:, 1]]
        usable = same if sources is None else same & (sources[pairs[:, 0]] != sources[pairs[:, 1]])
        return pairs[usable], pairs[~same]

    def _representation(self) -> Pipeline:
        features = clone(self.features) if self.features is not None else default_features()
        return make_pipeline(features, StandardScaler())

    @staticmethod
    def _vectors(representation: Pipeline, texts: list[str]) -> FloatArray:
        z = representation.transform(texts)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        unit: FloatArray = np.divide(z, norms, out=np.zeros_like(z), where=norms > 0)
        return unit

    def _undecided(self, proba: FloatArray) -> LabelArray:
        undecided: LabelArray = np.maximum(proba, 1 - proba) < self.min_confidence
        return undecided

    def _check_fitted(self) -> None:
        if not hasattr(self, "representation_"):
            raise RuntimeError("call fit first")
