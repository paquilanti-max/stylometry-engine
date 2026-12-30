"""Read labelled corpora from disk."""

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

_CHUNK_SUFFIX = re.compile(r"__\d+$")


@dataclass(frozen=True)
class Corpus:
    """Texts with their authors and the work each text comes from.

    Attributes:
        texts: Raw texts.
        authors: One label per text.
        sources: One identifier of the original work per text. Two chunks of
            the same novel share their source, which is what lets
            :func:`stylometry.data.splitter.group_split` keep them together.
    """

    texts: list[str]
    authors: list[str]
    sources: list[str]

    def __post_init__(self) -> None:
        if not len(self.texts) == len(self.authors) == len(self.sources):
            raise ValueError(
                "texts, authors and sources must have the same length, got "
                f"{len(self.texts)}, {len(self.authors)} and {len(self.sources)}"
            )

    def __len__(self) -> int:
        return len(self.texts)

    def subset(self, indices: Iterable[int]) -> "Corpus":
        """Return a new corpus with the given rows, in the given order."""
        rows = [int(index) for index in indices]
        return Corpus(
            [self.texts[i] for i in rows],
            [self.authors[i] for i in rows],
            [self.sources[i] for i in rows],
        )

    def author_counts(self) -> dict[str, int]:
        """Return the number of texts per author, sorted by author."""
        return dict(sorted(Counter(self.authors).items()))


def load_directory(path: str | Path) -> Corpus:
    """Load ``<path>/<author>/<text>.txt``.

    The source is ``<author>/<file stem>``. A stem ending in ``__<number>``
    marks a chunk: ``emma__03.txt`` and ``emma__04.txt`` share the source
    ``<author>/emma``.

    Raises:
        FileNotFoundError: The directory is missing or holds no text.
        ValueError: A file is not valid UTF-8.
    """
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {root}")
    texts, authors, sources = [], [], []
    for folder in sorted(entry for entry in root.iterdir() if entry.is_dir()):
        for file in sorted(folder.glob("*.txt")):
            try:
                texts.append(file.read_text(encoding="utf-8-sig"))
            except UnicodeDecodeError as error:
                raise ValueError(f"{file} is not valid UTF-8") from error
            authors.append(folder.name)
            sources.append(f"{folder.name}/{_CHUNK_SUFFIX.sub('', file.stem)}")
    if not texts:
        raise FileNotFoundError(f"no <author>/<text>.txt file in {root}")
    return Corpus(texts, authors, sources)


def load_csv(
    path: str | Path,
    text_column: str = "text",
    author_column: str = "author",
    source_column: str = "source",
) -> Corpus:
    """Load a UTF-8 CSV file with a header.

    Without a ``source_column``, every row counts as a work of its own.
    """
    # Everything stays a string: an author called "NA" or "007" must survive.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    records: list[dict[str, Any]] = frame.to_dict(orient="records")
    return _from_records(records, Path(path), text_column, author_column, source_column)


def load_json(
    path: str | Path,
    text_field: str = "text",
    author_field: str = "author",
    source_field: str = "source",
) -> Corpus:
    """Load a JSON array of objects, or one object per line for ``.jsonl``.

    Without a ``source_field``, every record counts as a work of its own.
    """
    file = Path(path)
    content = file.read_text(encoding="utf-8-sig")
    if file.suffix.lower() in {".jsonl", ".ndjson"}:
        # Not splitlines(): it also cuts at U+2028, which JSON strings may contain.
        records = [json.loads(line) for line in content.split("\n") if line.strip()]
    else:
        records = json.loads(content)
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{file} must contain a list of objects")
    return _from_records(records, file, text_field, author_field, source_field)


def _from_records(
    records: Sequence[Mapping[str, Any]], path: Path, text: str, author: str, source: str
) -> Corpus:
    if not records:
        raise ValueError(f"{path} contains no record")
    for number, record in enumerate(records, start=1):
        for field in (text, author):
            if not isinstance(record.get(field), str):
                raise ValueError(f"{path}, record {number}: missing or non-text field {field!r}")
    return Corpus(
        [record[text] for record in records],
        [record[author] for record in records],
        [
            str(record.get(source) or f"{path.stem}#{number}")
            for number, record in enumerate(records, start=1)
        ],
    )
