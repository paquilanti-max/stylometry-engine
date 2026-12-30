"""Combine extractors into a scikit-learn compatible transformer."""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from stylometry._types import FloatArray, LabelArray
from stylometry.document import Document
from stylometry.features.base import FeatureExtractor

SEPARATOR = "__"


class FeaturePipeline(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Turns raw texts into a matrix, one named column per feature.

    Columns are called ``<group>__<feature>``. Each text is segmented once,
    whatever the number of extractors. Inside a scikit-learn pipeline the
    extractors are refitted on every training fold, so nothing leaks from the
    held-out texts.

    Args:
        extractors: Extractors with distinct ``name`` values.
    """

    def __init__(self, extractors: Sequence[FeatureExtractor]) -> None:
        self.extractors = extractors

    def fit(self, texts: Sequence[str], y: LabelArray | None = None) -> Self:
        """Fit every extractor and freeze the column order."""
        names = [extractor.name for extractor in self.extractors]
        if not names:
            raise ValueError("FeaturePipeline needs at least one extractor")
        if len(set(names)) != len(names):
            raise ValueError(f"extractor names must be unique, got {names}")
        if isinstance(texts, str) or len(texts) == 0:
            raise ValueError("fit expects a non-empty sequence of texts")
        documents = [Document(text) for text in texts]
        for extractor in self.extractors:
            extractor.fit(documents)
        self.feature_names_ = list(self._extract(documents[0]))
        return self

    def transform(self, texts: Sequence[str]) -> FloatArray:
        """Return a finite matrix of shape ``(len(texts), n_features)``."""
        check_is_fitted(self, "feature_names_")
        if isinstance(texts, str):
            raise ValueError("transform expects a sequence of texts, not a single string")
        matrix = np.empty((len(texts), len(self.feature_names_)), dtype=np.float64)
        for row, text in enumerate(texts):
            features = self._extract(Document(text))
            if list(features) != self.feature_names_:
                raise ValueError("an extractor changed its feature names between texts")
            matrix[row] = list(features.values())
        if not np.isfinite(matrix).all():
            bad = np.flatnonzero(~np.isfinite(matrix).all(axis=0))
            raise ValueError(f"non-finite features: {[self.feature_names_[i] for i in bad]}")
        return matrix

    def get_feature_names_out(self, input_features: Any = None) -> LabelArray:
        """Return the column names, in matrix order."""
        check_is_fitted(self, "feature_names_")
        return np.asarray(self.feature_names_, dtype=object)

    def feature_groups(self) -> dict[str, list[int]]:
        """Map each extractor name to its column indices (used for ablation)."""
        check_is_fitted(self, "feature_names_")
        groups: dict[str, list[int]] = {extractor.name: [] for extractor in self.extractors}
        for index, name in enumerate(self.feature_names_):
            groups[name.split(SEPARATOR, 1)[0]].append(index)
        return groups

    def _extract(self, document: Document) -> dict[str, float]:
        return {
            f"{extractor.name}{SEPARATOR}{key}": value
            for extractor in self.extractors
            for key, value in extractor.extract_document(document).items()
        }
