"""Novels: the cost of a naive split, and the effect of text length."""

import time
import warnings
from dataclasses import asdict
from typing import Any

import numpy as np
from _common import DATA, FEATURE_SETS, SEED, WORKERS, save
from joblib import parallel_config

from stylometry.data.datasets import load_gutenberg
from stylometry.data.loaders import Corpus
from stylometry.data.preprocessor import chunk_corpus
from stylometry.evaluation.cross_validator import CrossValidator, build_pipeline
from stylometry.models import create_model

LENGTHS = (100, 250, 500, 1000)
CHUNKS_PER_NOVEL = 40
CONFIGURATIONS = (("mfw-150", "cosine-delta"), ("standard", "svm"))


def sample(corpus: Corpus, per_source: int) -> Corpus:
    """Keep the same number of chunks per novel, evenly spread along it."""
    sources = np.asarray(corpus.sources)
    kept: list[int] = []
    for source in dict.fromkeys(corpus.sources):
        rows = np.flatnonzero(sources == source)
        places = np.linspace(0, len(rows) - 1, min(per_source, len(rows))).round().astype(int)
        kept += rows[np.unique(places)].tolist()
    return corpus.subset(kept)


def main() -> None:
    """Score each length and model with novels kept whole, then mixed."""
    started = time.perf_counter()
    novels = load_gutenberg(data_dir=DATA)
    # Three novels per author: at most three folds can keep novels whole.
    validator = CrossValidator(n_splits=3, seed=SEED)
    rows: list[dict[str, Any]] = []
    for length in LENGTHS:
        chunks = sample(chunk_corpus(novels, length), CHUNKS_PER_NOVEL)
        for features, model in CONFIGURATIONS:
            for whole in (True, False):
                with warnings.catch_warnings():
                    # Nine novels: said in the documentation of the results.
                    warnings.filterwarnings("ignore", message="fewer than 10 groups")
                    result = validator.evaluate(
                        build_pipeline(FEATURE_SETS[features](), create_model(model, SEED)),
                        chunks.texts,
                        chunks.authors,
                        chunks.sources if whole else None,
                    )
                rows.append(
                    {
                        "words": length,
                        "texts": len(chunks),
                        "features": features,
                        "model": model,
                        "novels_kept_whole": whole,
                        "accuracy": asdict(result.accuracy),
                        "macro_f1": result.scores.macro_f1,
                        "fold_accuracies": list(result.fold_accuracies),
                    }
                )
                print(length, features, model, whole, f"{result.accuracy.estimate:.3f}", flush=True)
    corpus = {"name": "Project Gutenberg novels", "authors": 3, "novels": len(novels)}
    save("gutenberg", {"corpus": corpus, "rows": rows}, started)


if __name__ == "__main__":
    with parallel_config(n_jobs=WORKERS):
        main()
