"""Verification on authors absent from training (Reuters C50)."""

import time
from dataclasses import asdict
from itertools import combinations

import numpy as np
from _common import DATA, FEATURE_SETS, SEED, save

from stylometry.data.datasets import load_reuters_c50
from stylometry.evaluation.metrics import binary_scores, c_at_1, equal_error_rate
from stylometry.tasks import AuthorVerifier

PAIRS_OF_EACH_KIND = 1000


def main() -> None:
    """Calibrate on 25 authors, then question pairs written by the 25 others."""
    started = time.perf_counter()
    corpus = load_reuters_c50("train", DATA)
    rng = np.random.default_rng(SEED)
    names = rng.permutation(sorted(set(corpus.authors)))
    reference = set(names[:25].tolist())
    known = corpus.subset(i for i, author in enumerate(corpus.authors) if author in reference)
    unseen = corpus.subset(i for i, author in enumerate(corpus.authors) if author not in reference)

    pairs = np.array(list(combinations(range(len(unseen)), 2)))
    authors = np.asarray(unseen.authors)
    same = authors[pairs[:, 0]] == authors[pairs[:, 1]]
    chosen = np.concatenate(
        [
            rng.choice(np.flatnonzero(same), PAIRS_OF_EACH_KIND, replace=False),
            rng.choice(np.flatnonzero(~same), PAIRS_OF_EACH_KIND, replace=False),
        ]
    )
    truth = same[chosen].astype(int)
    questions = [(unseen.texts[a], unseen.texts[b]) for a, b in pairs[chosen].tolist()]

    rows = []
    for features in ("mfw-150", "mfw-500", "standard"):
        verifier = AuthorVerifier(FEATURE_SETS[features](), random_state=SEED)
        verifier.fit(known.texts, known.authors, known.sources)
        answers = verifier.predict(questions)
        proba = np.array([answer.probability for answer in answers])
        answered = np.array([answer.same_author is not None for answer in answers])
        correct = (proba > 0.5) == truth
        row = {
            "features": features,
            **asdict(binary_scores(truth, proba)),
            "equal_error_rate": equal_error_rate(truth, proba),
            "c_at_1": c_at_1(truth, np.where(answered, proba, 0.5)),
            "share_answered": float(answered.mean()),
            "accuracy_when_answered": float(correct[answered].mean()),
        }
        rows.append(row)
        print(features, {k: round(v, 3) for k, v in row.items() if k != "features"}, flush=True)
    description = {
        "name": "Reuters C50, training half",
        "reference_authors": 25,
        "questioned_authors": 25,
        "pairs": len(chosen),
        "same_author_share": 0.5,
    }
    save("verification", {"corpus": description, "rows": rows}, started)


if __name__ == "__main__":
    main()
