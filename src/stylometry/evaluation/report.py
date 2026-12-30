"""Evaluation reports that say how their numbers were obtained."""

import json
import platform
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from stylometry.evaluation.ablation import AblationRow
from stylometry.evaluation.cross_validator import CrossValidationResult

_PACKAGES = ("stylometry-engine", "numpy", "scikit-learn", "xgboost", "torch", "transformers")


def environment() -> dict[str, str]:
    """Return the versions that influence results; absent packages are omitted."""
    versions = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def describe_dataset(
    texts: Sequence[str], authors: Sequence[Any], sources: Sequence[Any] | None = None
) -> dict[str, Any]:
    """Return the size and balance of a corpus, without quoting any text."""
    counts = Counter(str(author) for author in authors)
    return {
        "texts": len(texts),
        "authors": len(counts),
        "texts_per_author": dict(sorted(counts.items())),
        "median_characters": float(np.median([len(text) for text in texts])),
        "sources": None if sources is None else len({str(source) for source in sources}),
    }


@dataclass(frozen=True)
class EvaluationReport:
    """Everything needed to read, and rerun, one evaluation."""

    title: str
    model: str
    seed: int
    dataset: Mapping[str, Any]
    scores: Mapping[str, Any]
    protocol: Mapping[str, Any]
    ablation: Sequence[Mapping[str, Any]] = ()
    versions: Mapping[str, str] = field(default_factory=environment)

    @classmethod
    def from_cross_validation(
        cls,
        result: CrossValidationResult,
        *,
        title: str,
        model: str,
        seed: int,
        dataset: Mapping[str, Any],
        grouped: bool,
        ablation: Sequence[AblationRow] = (),
    ) -> "EvaluationReport":
        """Build a report from out-of-fold results."""
        scores = asdict(result.scores)
        scores["accuracy_interval"] = asdict(result.accuracy)
        scores["macro_f1_interval"] = asdict(result.macro_f1)
        return cls(
            title=title,
            model=model,
            seed=seed,
            dataset=dataset,
            scores=scores,
            protocol={
                "method": "stratified cross-validation, pipeline refitted in each fold",
                "folds": len(result.fold_accuracies),
                "fold_accuracies": list(result.fold_accuracies),
                "sources_kept_whole": grouped,
            },
            ablation=[asdict(row) for row in ablation],
        )

    def to_json(self) -> str:
        """Return the report as JSON."""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False, allow_nan=False)

    def to_markdown(self) -> str:
        """Return the report as Markdown."""
        data, scores, protocol = self.dataset, self.scores, self.protocol
        lines = [
            f"# {self.title}",
            "",
            f"- Model: `{self.model}`",
            f"- Seed: {self.seed}",
            f"- Data: {data['texts']} texts, {data['authors']} authors, "
            f"median length {data['median_characters']:.0f} characters",
            f"- Protocol: {protocol['method']} ({protocol['folds']} folds)",
        ]
        if not protocol["sources_kept_whole"]:
            lines.append(
                "- Caution: texts from one source may sit in both training and test folds, "
                "which inflates scores"
            )
        lines += [
            "",
            "## Scores",
            "",
            "| Metric | Value | Interval |",
            "|---|---|---|",
            _metric_row("Accuracy", scores["accuracy_interval"]),
            _metric_row("Macro F1", scores["macro_f1_interval"]),
        ]
        lines += [
            f"| Top-{k} accuracy | {value:.3f} | |"
            for k, value in scores["top_k_accuracy"].items()
            if k != 1
        ]
        lines += [
            "",
            "## Per author",
            "",
            "| Author | Precision | Recall | F1 | Texts |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {_cell(row['author'])} | {row['precision']:.3f} | {row['recall']:.3f} "
            f"| {row['f1']:.3f} | {row['support']} |"
            for row in scores["per_author"]
        ]
        if self.ablation:
            lines += [
                "",
                "## Ablation",
                "",
                "| Features | Macro F1 | Change |",
                "|---|---|---|",
            ]
            lines += [
                f"| {row['kind']} {_cell(row['group'])} | {row['macro_f1']['estimate']:.3f} "
                f"| {row['macro_f1_change']:+.3f} |"
                if row["kind"] != "all"
                else f"| all | {row['macro_f1']['estimate']:.3f} | |"
                for row in self.ablation
            ]
        lines += ["", "## Environment", ""]
        lines += [f"- {name} {version}" for name, version in self.versions.items()]
        return "\n".join(lines) + "\n"

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        """Write ``report.json`` and ``report.md`` and return their paths."""
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        json_path, markdown_path = folder / "report.json", folder / "report.md"
        json_path.write_text(self.to_json() + "\n", encoding="utf-8")
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, markdown_path


def _metric_row(name: str, values: Mapping[str, Any]) -> str:
    return (
        f"| {name} | {values['estimate']:.3f} "
        f"| {values['confidence']:.0%}: {values['low']:.3f} to {values['high']:.3f} |"
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
