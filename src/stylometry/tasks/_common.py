"""What the three tasks share: input checks, default features, persistence."""

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import joblib
import sklearn

from stylometry import __version__
from stylometry.features.pipeline import FeaturePipeline

_FORMAT = "stylometry-engine-task/1"


def default_features() -> FeaturePipeline:
    """Return an unfitted pipeline of the standard extractors."""
    from stylometry.features import default_extractors

    return FeaturePipeline(default_extractors())


def check_texts(texts: Any) -> list[str]:
    """Return ``texts`` as a list, refusing bare strings and blank texts."""
    if isinstance(texts, str):
        raise TypeError("expected a sequence of texts, got a single string")
    result = list(texts)
    if not result:
        raise ValueError("expected at least one text")
    for index, text in enumerate(result):
        if not isinstance(text, str):
            raise TypeError(f"text {index} is a {type(text).__name__}, not a string")
        if not text.strip():
            raise ValueError(f"text {index} is empty")
    return result


def check_labels(texts: Sequence[str], labels: Sequence[Any]) -> list[str]:
    """Return ``labels`` as strings, one per text."""
    result = [str(label) for label in labels]
    if len(result) != len(texts):
        raise ValueError(f"{len(texts)} texts but {len(result)} labels")
    return result


class PersistentTask:
    """Save and load through joblib, behind a readable JSON header.

    The header is checked before anything is unpickled, so an incompatible
    file gives a clear error instead of a half-loaded object.
    """

    def save(self, path: str | Path) -> Path:
        """Write the fitted task to ``path``."""
        self._check_fitted()
        header = {
            "format": _FORMAT,
            "task": type(self).__name__,
            "stylometry": __version__,
            "scikit-learn": sklearn.__version__,
        }
        payload = io.BytesIO()
        joblib.dump(self, payload, compress=3)
        target = Path(path)
        target.write_bytes(json.dumps(header).encode() + b"\n" + payload.getvalue())
        return target

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a task written by :meth:`save`.

        Warning:
            This unpickles the file, and **unpickling can run any code the
            file's author put in it**. Only load files you created or whose
            origin you trust. The header check catches mistakes, not attacks.

        Raises:
            ValueError: If the file is not a saved task, holds another task,
                or was written by another version of this package or of
                scikit-learn, whose pickles are not portable.
        """
        head, _, payload = Path(path).read_bytes().partition(b"\n")
        try:
            header = json.loads(head)
        except ValueError:
            header = None
        if not isinstance(header, dict) or header.get("format") != _FORMAT:
            raise ValueError(f"{path} is not a saved Stylometry Engine task")
        expected = {
            "task": cls.__name__,
            "stylometry": __version__,
            "scikit-learn": sklearn.__version__,
        }
        for key, value in expected.items():
            if header.get(key) != value:
                raise ValueError(
                    f"{path} was saved with {key} {header.get(key)}, this is {value}: "
                    "train it again"
                )
        task = joblib.load(io.BytesIO(payload))
        if not isinstance(task, cls):
            raise ValueError(f"{path} does not contain a {cls.__name__}")
        return task

    def _check_fitted(self) -> None:
        raise NotImplementedError
