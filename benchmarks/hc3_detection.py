"""AI-text detection on HC3, inside and outside the training domain.

In HC3 many human answers were tokenised (``word , word``) while ChatGPT's
were not, and ChatGPT's are longer. A detector can win on both artefacts, so
texts are also scored after repairing the spacing and cutting to one length.
"""

import re
import time
from collections import defaultdict
from typing import Any

import numpy as np
from _common import DATA, FEATURE_SETS, SEED, save

from stylometry.data.datasets import load_hc3
from stylometry.data.loaders import Corpus
from stylometry.data.splitter import group_split
from stylometry.evaluation.metrics import binary_scores
from stylometry.tasks import AIDetector

# open_qa is left out: only 10 of its human answers reach MIN_WORDS.
DOMAINS = ("finance", "medicine", "wiki_csai")
MIN_WORDS = 100
QUESTIONS = 700  # Per domain.
TARGET_FPR = 0.01

_BEFORE = re.compile(r"\s+([.,;:!?%)\]}])")
_AFTER = re.compile(r"([(\[{])\s+")
_CLITIC = re.compile(r"\s+(n['’]t|['’](?:s|m|re|ve|ll|d))\b", re.IGNORECASE)


def repair_and_cut(text: str) -> str:
    """Undo tokenisation, flatten white space, keep the first ``MIN_WORDS`` words."""
    text = " ".join(text.split())
    text = _CLITIC.sub(r"\1", _AFTER.sub(r"\1", _BEFORE.sub(r"\1", text)))
    return " ".join(text.split()[:MIN_WORDS])


def select(corpus: Corpus, domain: str) -> Corpus:
    """Keep one long answer of each kind for a sample of questions."""
    answers: dict[str, dict[str, int]] = defaultdict(dict)
    for i, (text, author, source) in enumerate(
        zip(corpus.texts, corpus.authors, corpus.sources, strict=True)
    ):
        if source.startswith(f"{domain}/") and len(repair_and_cut(text).split()) >= MIN_WORDS:
            answers[source].setdefault(author, i)
    complete = sorted(source for source, kinds in answers.items() if len(kinds) == 2)
    order = np.random.default_rng(SEED).permutation(len(complete))[:QUESTIONS]
    return corpus.subset(i for q in sorted(order) for i in sorted(answers[complete[q]].values()))


def score(detector: AIDetector, corpus: Corpus) -> dict[str, Any]:
    """Return the ranking quality and the rates at the detector's threshold."""
    truth = np.array([author == "chatgpt" for author in corpus.authors])
    found = detector.predict(corpus.texts)
    flagged = np.array([detection.verdict == "ai" for detection in found])
    scores = binary_scores(truth.astype(int), np.array([detection.score for detection in found]))
    return {
        "human_texts": int((~truth).sum()),
        "ai_texts": int(truth.sum()),
        "roc_auc": scores.roc_auc,
        "human_texts_flagged": float(flagged[~truth].mean()),
        "ai_texts_flagged": float(flagged[truth].mean()),
    }


def main() -> None:
    """Leave each domain out in turn; test on it and on held-out questions."""
    started = time.perf_counter()
    everything = load_hc3(DOMAINS, DATA)
    selected = {domain: select(everything, domain) for domain in DOMAINS}
    rows = []
    for treatment in ("raw", "repaired and cut"):
        prepared = {
            name: corpus
            if treatment == "raw"
            else Corpus([repair_and_cut(t) for t in corpus.texts], corpus.authors, corpus.sources)
            for name, corpus in selected.items()
        }
        for left_out in DOMAINS:
            parts = [prepared[domain] for domain in DOMAINS if domain != left_out]
            pooled = Corpus(
                [t for p in parts for t in p.texts],
                [a for p in parts for a in p.authors],
                [s for p in parts for s in p.sources],
            )
            train, held_out = group_split(pooled, 0.3, SEED)
            # Cut texts may segment into slightly fewer words than MIN_WORDS.
            detector = AIDetector(
                FEATURE_SETS["standard"](),
                target_fpr=TARGET_FPR,
                min_words=MIN_WORDS // 2,
                random_state=SEED,
            )
            labels = ["ai" if author == "chatgpt" else "human" for author in train.authors]
            detector.fit(train.texts, labels, train.sources)
            for same_domains, corpus in ((True, held_out), (False, prepared[left_out])):
                row = {
                    "texts": treatment,
                    "left_out": left_out,
                    "same_domains": same_domains,
                    "train_texts": len(train),
                    **score(detector, corpus),
                }
                rows.append(row)
                print(row, flush=True)
    payload = {
        "corpus": {
            "name": "HC3 (English)",
            "generator": "ChatGPT",
            "domains": list(DOMAINS),
            "min_words": MIN_WORDS,
        },
        "target_false_positive_rate": TARGET_FPR,
        "rows": rows,
    }
    save("hc3_detection", payload, started)


if __name__ == "__main__":
    main()
