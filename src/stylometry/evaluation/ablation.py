"""Which feature groups carry the signal?"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.base import clone

from stylometry.evaluation.cross_validator import CrossValidator, Interval
from stylometry.features.pipeline import FeaturePipeline

Kind = Literal["all", "without", "only"]


@dataclass(frozen=True)
class AblationRow:
    """Scores with one group removed (``without``) or kept alone (``only``).

    ``macro_f1_change`` is relative to the full pipeline: strongly negative
    after a removal means the other groups cannot replace this one.
    """

    kind: Kind
    group: str
    accuracy: Interval
    macro_f1: Interval
    macro_f1_change: float


def run_ablation(
    features: FeaturePipeline,
    model: Any,
    texts: Sequence[str],
    y: Any,
    *,
    groups: Any = None,
    validator: CrossValidator | None = None,
) -> list[AblationRow]:
    """Cross-validate the full pipeline, then each group removed and alone.

    Every configuration uses the same folds, so rows are comparable. Features
    are extracted once per fold: extractors are independent of each other, so
    dropping a group's columns equals never having had the group. The model is
    refitted for every configuration.

    Raises:
        ValueError: If there are fewer than 2 feature groups or the model
            reads raw texts.
    """
    if getattr(model, "input_kind", "features") == "text":
        raise ValueError("ablation needs a model that reads features")
    names = [extractor.name for extractor in features.extractors]
    if len(names) < 2:
        raise ValueError("ablation needs at least 2 feature groups")
    configurations: list[tuple[Kind, str, list[str]]] = [("all", "all", names)]
    configurations += [("without", name, [n for n in names if n != name]) for name in names]
    if len(names) > 2:  # With two groups, "without A" already is "only B".
        configurations += [("only", name, [name]) for name in names]

    checker = validator or CrossValidator()
    labels = np.asarray(y)
    n_classes = len(np.unique(labels))
    probabilities = np.zeros((len(configurations), len(labels), n_classes))
    fold = np.zeros(len(labels), dtype=np.int64)
    for number, (train, test) in enumerate(checker.split(labels, groups)):
        fitted = clone(features).fit([texts[i] for i in train])
        train_matrix = fitted.transform([texts[i] for i in train])
        test_matrix = fitted.transform([texts[i] for i in test])
        columns = fitted.feature_groups()
        fold[test] = number
        for index, (_, _, kept) in enumerate(configurations):
            chosen = sorted(column for name in kept for column in columns[name])
            trained = clone(model).fit(train_matrix[:, chosen], labels[train])
            probabilities[index, test] = trained.predict_proba(test_matrix[:, chosen])

    results = [checker.summarise(labels, proba, fold, groups) for proba in probabilities]
    reference = results[0].macro_f1.estimate
    return [
        AblationRow(
            kind, name, result.accuracy, result.macro_f1, result.macro_f1.estimate - reference
        )
        for (kind, name, _), result in zip(configurations, results, strict=True)
    ]
