"""Shared by the benchmark scripts: running configurations and storing results."""

import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from stylometry.evaluation.cross_validator import Interval, bootstrap_interval
from stylometry.evaluation.metrics import classification_scores
from stylometry.evaluation.report import environment
from stylometry.features import FeaturePipeline, MostFrequentWordExtractor, default_extractors

SEED = 0
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
DATA = ROOT / "data" / "external"
# Processes for the independent fits inside scikit-learn. Seeds are fixed, so
# the number changes the duration and nothing else.
WORKERS = 3

FEATURE_SETS: Mapping[str, Callable[[], FeaturePipeline]] = {
    "mfw-150": lambda: FeaturePipeline([MostFrequentWordExtractor(150)]),
    "mfw-500": lambda: FeaturePipeline([MostFrequentWordExtractor(500)]),
    "standard": lambda: FeaturePipeline(default_extractors()),
}


def save(name: str, payload: Mapping[str, Any], started: float) -> None:
    """Write ``results/<name>.json`` with the seed, versions and duration."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    record = {
        "benchmark": name,
        "seed": SEED,
        "versions": environment(),
        "seconds": round(time.perf_counter() - started, 1),
        **payload,
    }
    path = RESULTS / f"{name}.json"
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(ROOT)} in {record['seconds']} s", file=sys.stderr)


def summary(truth: Sequence[str], proba: Any, classes: Any) -> dict[str, Any]:
    """Return accuracy with its interval, macro F1 and top-k accuracies."""
    labels = np.asarray(truth)
    names = np.asarray(classes)
    scores = classification_scores(labels, proba, names)
    hits = names[np.asarray(proba).argmax(axis=1)] == labels
    accuracy: Interval = bootstrap_interval(
        lambda index: float(hits[index].mean()), len(hits), seed=SEED
    )
    top = scores.top_k_accuracy
    return {
        "accuracy": asdict(accuracy),
        "macro_f1": scores.macro_f1,
        "top_k_accuracy": {str(k): float(v) for k, v in top.items()},
    }
