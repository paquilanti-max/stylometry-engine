"""Rebuild ``data/sample/three_authors`` from Project Gutenberg texts.

Usage: ``python data/build_sample.py`` (downloads nine novels on first use).
"""

import re
from pathlib import Path

from stylometry.data.datasets import load_gutenberg
from stylometry.data.preprocessor import chunk_text

EXCERPTS_PER_AUTHOR = 10
WORDS = 500
TARGET = Path(__file__).parent / "sample" / "three_authors"
# Headings and transcribers' notes are not the author's prose.
NOT_PROSE = re.compile(
    r"\b(?:CHAPTER|VOLUME|BOOK|FINIS|THE END)\b|^Chapter [IVXLC]+|\[", re.MULTILINE
)


def main() -> None:
    """Write ten evenly spaced excerpts per author."""
    corpus = load_gutenberg()
    done: dict[str, int] = {}
    for text, author, source in zip(corpus.texts, corpus.authors, corpus.sources, strict=True):
        works_left = corpus.authors.count(author) - done.get(f"{author}/works", 0)
        needed = EXCERPTS_PER_AUTHOR - done.get(author, 0)
        count = -(-needed // works_left)
        done[author] = done.get(author, 0) + count
        done[f"{author}/works"] = done.get(f"{author}/works", 0) + 1
        chunks = [c for c in chunk_text(text, WORDS, align="sentence") if not NOT_PROSE.search(c)]
        folder = TARGET / author
        folder.mkdir(parents=True, exist_ok=True)
        for number in range(count):
            chunk = chunks[(2 * number + 1) * len(chunks) // (2 * count)]
            file = folder / f"{source.split('/')[1]}__{number + 1:02d}.txt"
            file.write_text(chunk + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
