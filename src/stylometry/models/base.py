"""The contract every classifier honours."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal, Self

from sklearn.base import BaseEstimator, ClassifierMixin

from stylometry._types import FloatArray, LabelArray


class StyleModel(ClassifierMixin, BaseEstimator, ABC):  # type: ignore[misc]
    """A scikit-learn compatible classifier over authors.

    Subclasses store constructor arguments unchanged (so ``sklearn.clone``
    works), set ``classes_`` in :meth:`fit`, and return probability columns in
    the order of ``classes_``.

    Attributes:
        input_kind: ``"features"`` if ``X`` is a numeric matrix, ``"text"`` if
            it is a sequence of raw strings (transformers).
        classes_: Sorted unique labels, available after :meth:`fit`.
    """

    input_kind: ClassVar[Literal["features", "text"]] = "features"
    classes_: LabelArray

    @abstractmethod
    def fit(self, X: Any, y: Any) -> Self:
        """Train on ``X`` with one label per row."""

    @abstractmethod
    def predict_proba(self, X: Any) -> FloatArray:
        """Return one probability per class; each row sums to 1."""

    def predict(self, X: Any) -> LabelArray:
        """Return the most probable label of each row."""
        labels: LabelArray = self.classes_[self.predict_proba(X).argmax(axis=1)]
        return labels
