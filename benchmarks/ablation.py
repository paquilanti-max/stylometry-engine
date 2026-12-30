"""Contribution of each feature group, on news stories and on novels."""

import time
import warnings
from dataclasses import asdict

from _common import DATA, FEATURE_SETS, SEED, WORKERS, save
from gutenberg import CHUNKS_PER_NOVEL, sample
from joblib import parallel_config

from stylometry.data.datasets import load_gutenberg, load_reuters_c50
from stylometry.data.preprocessor import chunk_corpus
from stylometry.evaluation.ablation import run_ablation
from stylometry.evaluation.cross_validator import CrossValidator
from stylometry.models import create_model

NEWS_AUTHORS = 20


def main() -> None:
    """Remove each group, then keep it alone, with the default linear SVM."""
    started = time.perf_counter()
    news = load_reuters_c50("train", DATA)
    names = set(sorted(set(news.authors))[:NEWS_AUTHORS])
    news = news.subset(i for i, author in enumerate(news.authors) if author in names)
    novels = sample(chunk_corpus(load_gutenberg(data_dir=DATA), 500), CHUNKS_PER_NOVEL)
    studies = {
        f"Reuters C50, training half, first {NEWS_AUTHORS} authors": (news, 5, None),
        "Novels, 500-word chunks, novels kept whole": (novels, 3, novels.sources),
    }
    result = {}
    for title, (corpus, folds, groups) in studies.items():
        with warnings.catch_warnings():
            # Nine novels: said in the documentation of the results.
            warnings.filterwarnings("ignore", message="fewer than 10 groups")
            rows = run_ablation(
                FEATURE_SETS["standard"](),
                create_model("svm", SEED),
                corpus.texts,
                corpus.authors,
                groups=groups,
                validator=CrossValidator(folds, seed=SEED),
            )
        result[title] = {
            "texts": len(corpus),
            "folds": folds,
            "rows": [asdict(row) for row in rows],
        }
        for row in rows:
            print(f"{row.kind:8}{row.group:16}{row.macro_f1.estimate:.3f}", flush=True)
    save("ablation", {"studies": result}, started)


if __name__ == "__main__":
    with parallel_config(n_jobs=WORKERS):
        main()
