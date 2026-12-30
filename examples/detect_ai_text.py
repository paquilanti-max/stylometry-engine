"""Train an AI-text detector on part of HC3 and read its three possible answers.

Downloads HC3 on first run. Read "Limits" in docs/models.md before using a detector on people.

python examples/detect_ai_text.py
"""

from collections import Counter

from stylometry.data.datasets import load_hc3
from stylometry.data.splitter import group_split
from stylometry.tasks import AIDetector


def main() -> None:
    """Fit on some questions of one domain, test on the others."""
    corpus = load_hc3(("medicine",))
    long_enough = [i for i, text in enumerate(corpus.texts) if len(text.split()) >= 100]
    train, test = group_split(corpus.subset(long_enough[:1000]), test_size=0.3, seed=0)
    detector = AIDetector(target_fpr=0.01)
    detector.fit(
        train.texts,
        ["ai" if author == "chatgpt" else "human" for author in train.authors],
        train.sources,
    )
    found = detector.predict(test.texts)
    for author in ("human", "chatgpt"):
        verdicts = Counter(
            d.verdict for d, truth in zip(found, test.authors, strict=True) if truth == author
        )
        print(f"{author:8} {dict(verdicts)}")


if __name__ == "__main__":
    main()
