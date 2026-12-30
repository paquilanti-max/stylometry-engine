"""Attribute an excerpt to one of three novelists, and see why. Offline, a few seconds.

python examples/quick_start.py
"""

from pathlib import Path

from stylometry.data.loaders import load_directory
from stylometry.data.splitter import group_split
from stylometry.tasks import AuthorAttributor

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "three_authors"


def main() -> None:
    """Train on some novels, question excerpts from novels never seen."""
    corpus = load_directory(SAMPLE)
    train, test = group_split(corpus, test_size=0.34, seed=0)
    attributor = AuthorAttributor(evidence_size=5).fit(train.texts, train.authors)

    answers = attributor.predict(test.texts)
    right = sum(a.author == truth for a, truth in zip(answers, test.authors, strict=True))
    print(f"{right} excerpts out of {len(test)} attributed correctly (far too few to conclude)\n")

    first = answers[0]
    print(f"First excerpt: {first.author} ({first.probability:.0%}), truth: {test.authors[0]}")
    print("Features that weighed most:")
    for item in first.evidence:
        print(f"  {item.weight:+.2f}  {item.feature}")


if __name__ == "__main__":
    main()
