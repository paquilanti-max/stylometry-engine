"""Command line: extract features, train, attribute, verify, detect, evaluate.

Exit codes: 0 when the command answered (including "undecided"), 1 when the
data or a file made it impossible, 2 when the command was misused.
"""

import io
import json
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from rich.console import Console
from rich.table import Table
from rich.text import Text

from stylometry import __version__
from stylometry.models.factory import MODEL_NAMES, create_model

if TYPE_CHECKING:
    from stylometry.data.loaders import Corpus

_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
_NEW_FILE = click.Path(dir_okay=False, writable=True, path_type=Path)


class _Group(click.Group):
    """Turns expected failures into one-line messages with exit code 1."""

    def invoke(self, ctx: click.Context) -> Any:
        """Run the subcommand."""
        try:
            return super().invoke(ctx)
        except BrokenPipeError:
            raise
        except (ValueError, OSError, ImportError) as error:
            if ctx.params.get("debug"):
                raise
            raise click.ClickException(str(error)) from error


@click.group(cls=_Group, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="stylometry")
@click.option("--debug", is_flag=True, help="Show the full traceback on failure.")
@click.pass_context
def main(ctx: click.Context, debug: bool) -> None:
    """Who wrote this, and was it a person?"""
    # Redirected output on Windows uses a legacy code page that cannot hold
    # every author name. Terminals are already Unicode.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    ctx.with_resource(warnings.catch_warnings())
    warnings.showwarning = lambda message, *_, **__: click.echo(f"Warning: {message}", err=True)


def _corpus_option(command: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--corpus",
        required=True,
        type=click.Path(exists=True, path_type=Path),
        help="A folder with one subfolder per author, a .csv, .json or .jsonl file.",
    )(command)


def _output_options(command: Callable[..., Any]) -> Callable[..., Any]:
    command = click.option("--json", "as_json", is_flag=True, help="Print JSON.")(command)
    return click.option("--output", type=_NEW_FILE, help="Also write the JSON to this file.")(
        command
    )


def _model_option(command: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--model",
        type=click.Choice(MODEL_NAMES),
        default="svm",
        show_default=True,
        help="Classifier to train.",
    )(command)


def _saved_model_option(command: Callable[..., Any]) -> Callable[..., Any]:
    return click.option(
        "--model",
        required=True,
        type=_FILE,
        help="File written by 'train'. Loading runs code from it: only use files you trust.",
    )(command)


def _seed_option(command: Callable[..., Any]) -> Callable[..., Any]:
    return click.option("--seed", type=int, default=0, show_default=True, help="Random seed.")(
        command
    )


def _evaluation_options(command: Callable[..., Any]) -> Callable[..., Any]:
    command = click.option(
        "--folds", type=click.IntRange(min=2), default=5, show_default=True, help="Number of folds."
    )(command)
    return click.option(
        "--ignore-sources",
        is_flag=True,
        help="Let texts of one source fall in both training and test folds (inflates scores).",
    )(command)


@main.command()
@click.argument("file", type=_FILE)
@click.option("--group", "groups", multiple=True, help="Only these feature groups; repeatable.")
@_output_options
def features(file: Path, groups: tuple[str, ...], output: Path | None, as_json: bool) -> None:
    """Extract the features of FILE.

    Vocabulary-based groups use the vocabulary of FILE itself, so their
    columns differ from one file to the next.
    """
    from stylometry.tasks._common import default_features

    pipeline = default_features()
    text = _read(file)
    row = pipeline.fit([text]).transform([text])[0]
    columns = pipeline.feature_groups()
    unknown = sorted(set(groups) - set(columns))
    if unknown:
        raise click.BadParameter(
            f"{', '.join(unknown)}; choose from {', '.join(columns)}", param_hint="--group"
        )
    names = pipeline.get_feature_names_out()
    chosen = [index for group in (groups or columns) for index in columns[group]]
    values = {str(names[index]): float(row[index]) for index in chosen}

    def show(console: Console) -> None:
        _table(console, ["Feature", "Value"], [(name, f"{v:.4g}") for name, v in values.items()])

    _emit({"file": str(file), "features": values}, show, output, as_json)


@main.command()
@click.option(
    "--task",
    type=click.Choice(["attribution", "verification", "detection"]),
    default="attribution",
    show_default=True,
    help="Detection needs a corpus whose two authors are 'ai' and 'human'.",
)
@_corpus_option
@click.option(
    "--model",
    type=click.Choice(MODEL_NAMES),
    help="Classifier, svm by default. Not for verification.",
)
@click.option(
    "--target-fpr", type=float, help="Detection: accepted share of human texts flagged. [0.01]"
)
@click.option("--output", required=True, type=_NEW_FILE, help="File to write the trained model to.")
@click.option("--json", "as_json", is_flag=True, help="Print JSON.")
@_seed_option
def train(
    task: str,
    corpus: Path,
    model: str | None,
    target_fpr: float | None,
    output: Path,
    as_json: bool,
    seed: int,
) -> None:
    """Train a model on a corpus and save it."""
    from stylometry.tasks import AIDetector, AuthorAttributor, AuthorVerifier

    if task == "verification" and model is not None:
        raise click.UsageError("--model does not apply to verification")
    if task != "detection" and target_fpr is not None:
        raise click.UsageError("--target-fpr only applies to detection")
    data = _load_corpus(corpus)
    classifier = create_model(model or "svm", seed)
    summary: dict[str, Any] = {"task": task, "texts": len(data), "output": str(output)}
    fitted: AuthorAttributor | AuthorVerifier | AIDetector
    if task == "attribution":
        fitted = AuthorAttributor(model=classifier).fit(data.texts, data.authors)
        summary["authors"] = len(fitted.authors_)
    elif task == "verification":
        fitted = AuthorVerifier(random_state=seed).fit(
            data.texts, data.authors, _groups(data.sources)
        )
        summary["calibration"] = asdict(fitted.calibration_)
    else:
        target = 0.01 if target_fpr is None else target_fpr
        fitted = AIDetector(model=classifier, target_fpr=target, random_state=seed).fit(
            data.texts, data.authors, _groups(data.sources)
        )
        summary["target_fpr"] = target
        summary["threshold"] = fitted.threshold_
        summary["held_out"] = asdict(fitted.held_out_scores_)
    fitted.save(output)

    def show(console: Console) -> None:
        _table(console, ["Trained", ""], list(_flatten(summary)))

    _emit(summary, show, None, as_json)


@main.command()
@click.argument("files", type=_FILE, nargs=-1, required=True)
@_saved_model_option
@click.option("--top", type=click.IntRange(min=1), default=3, show_default=True, help="Candidates.")
@_output_options
def attribute(
    files: tuple[Path, ...], model: Path, top: int, output: Path | None, as_json: bool
) -> None:
    """Name the most likely author of each of FILES, among the known ones."""
    from stylometry.tasks import AuthorAttributor

    results = AuthorAttributor.load(model).predict([_read(file) for file in files])
    data = [{"file": str(f), **asdict(r)} for f, r in zip(files, results, strict=True)]

    def show(console: Console) -> None:
        rows = [
            (str(file) if rank == 0 else "", candidate.author, f"{candidate.probability:.1%}")
            for file, result in zip(files, results, strict=True)
            for rank, candidate in enumerate(result.candidates[:top])
        ]
        _table(console, ["File", "Author", "Probability"], rows)
        console.print("The true author is assumed to be one of those the model knows.")

    _emit(data, show, output, as_json)


@main.command()
@click.argument("questioned", type=_FILE)
@click.argument("known", type=_FILE, nargs=-1, required=True)
@_saved_model_option
@_output_options
def verify(
    questioned: Path, known: tuple[Path, ...], model: Path, output: Path | None, as_json: bool
) -> None:
    """Tell whether QUESTIONED has the same author as the KNOWN files."""
    from stylometry.tasks import AuthorVerifier

    result = AuthorVerifier.load(model).verify(_read(questioned), [_read(file) for file in known])
    answers = {True: "same author", False: "different authors", None: "undecided"}

    def show(console: Console) -> None:
        console.print(
            f"{answers[result.same_author]} (probability of same author: {result.probability:.1%})"
        )

    _emit({"questioned": str(questioned), **asdict(result)}, show, output, as_json)


@main.command()
@click.argument("files", type=_FILE, nargs=-1, required=True)
@_saved_model_option
@_output_options
def detect(files: tuple[Path, ...], model: Path, output: Path | None, as_json: bool) -> None:
    """Tell whether FILES resemble AI-written texts.

    Never use the answer as the only evidence against a person.
    """
    from stylometry.tasks import AIDetector

    results = AIDetector.load(model).predict([_read(file) for file in files])
    data = [{"file": str(f), **asdict(r)} for f, r in zip(files, results, strict=True)]

    def show(console: Console) -> None:
        rows = [
            (str(file), r.verdict, f"{r.score:.3f}", f"{r.threshold:.3f}", r.reason)
            for file, r in zip(files, results, strict=True)
        ]
        _table(console, ["File", "Verdict", "Score", "Threshold", "Reason"], rows)
        console.print("Never use this as the only evidence against a person.")

    _emit(data, show, output, as_json)


@main.command()
@_corpus_option
@_model_option
@_evaluation_options
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    help="Folder for report.json, report.md and confusion.png.",
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON.")
@_seed_option
def evaluate(
    corpus: Path,
    model: str,
    folds: int,
    ignore_sources: bool,
    output: Path | None,
    as_json: bool,
    seed: int,
) -> None:
    """Cross-validate a classifier on a corpus."""
    from stylometry.evaluation import CrossValidator, EvaluationReport, describe_dataset
    from stylometry.tasks import AuthorAttributor

    data = _load_corpus(corpus)
    groups = None if ignore_sources else _groups(data.sources)
    pipeline = AuthorAttributor(model=create_model(model, seed)).build()
    result = CrossValidator(folds, seed=seed).evaluate(pipeline, data.texts, data.authors, groups)
    report = EvaluationReport.from_cross_validation(
        result,
        title=f"Evaluation of {corpus.name}",
        model=model,
        seed=seed,
        dataset=describe_dataset(data.texts, data.authors, _known(data.sources)),
        grouped=groups is not None,
    )
    if output is not None:
        from stylometry.visualization import plot_confusion_matrix

        report.save(output)
        figure = plot_confusion_matrix(result.scores.confusion, result.classes.tolist())
        figure.savefig(output / "confusion.png", dpi=150)

    def show(console: Console) -> None:
        rows = [
            (name, f"{score.estimate:.3f}", f"{score.low:.3f} to {score.high:.3f}")
            for name, score in (("Accuracy", result.accuracy), ("Macro F1", result.macro_f1))
        ]
        _table(console, ["Metric", "Value", "95% interval"], rows)
        if groups is None:
            console.print("Sources were not kept whole across folds: scores may be inflated.")

    _emit(json.loads(report.to_json()), show, None, as_json)


@main.command()
@_corpus_option
@_model_option
@_evaluation_options
@_output_options
@click.option("--plot", type=_NEW_FILE, help="Draw the result to this image file.")
@_seed_option
def ablation(
    corpus: Path,
    model: str,
    folds: int,
    ignore_sources: bool,
    output: Path | None,
    as_json: bool,
    plot: Path | None,
    seed: int,
) -> None:
    """Measure what each feature group contributes."""
    from stylometry.evaluation import CrossValidator, run_ablation
    from stylometry.tasks._common import default_features

    data = _load_corpus(corpus)
    groups = None if ignore_sources else _groups(data.sources)
    rows = run_ablation(
        default_features(),
        create_model(model, seed),
        data.texts,
        data.authors,
        groups=groups,
        validator=CrossValidator(folds, seed=seed),
    )
    if plot is not None:
        from stylometry.visualization import plot_ablation

        plot_ablation(rows).savefig(plot, dpi=150)

    def show(console: Console) -> None:
        cells = [
            (
                "all" if row.kind == "all" else f"{row.kind} {row.group}",
                f"{row.macro_f1.estimate:.3f}",
                f"{row.macro_f1.low:.3f} to {row.macro_f1.high:.3f}",
                "" if row.kind == "all" else f"{row.macro_f1_change:+.3f}",
            )
            for row in rows
        ]
        _table(console, ["Features", "Macro F1", "95% interval", "Change"], cells)

    _emit(
        {
            "model": model,
            "seed": seed,
            "folds": folds,
            "sources_kept_whole": groups is not None,
            "rows": [asdict(row) for row in rows],
        },
        show,
        output,
        as_json,
    )


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not UTF-8 text") from error


def _load_corpus(path: Path) -> "Corpus":
    from stylometry.data import loaders

    if path.is_dir():
        return loaders.load_directory(path)
    if path.suffix.lower() == ".csv":
        return loaders.load_csv(path)
    if path.suffix.lower() in {".json", ".jsonl", ".ndjson"}:
        return loaders.load_json(path)
    raise ValueError(f"{path} is neither a folder, a .csv file nor a .json or .jsonl file")


def _known(sources: Sequence[Any] | None) -> Sequence[Any] | None:
    """Return the sources if every text has one."""
    if not sources or any(source is None for source in sources):
        return None
    return sources


def _groups(sources: Sequence[Any] | None) -> Sequence[Any] | None:
    """Return the sources if any of them holds several texts."""
    known = _known(sources)
    if known is None or max(Counter(known).values()) == 1:
        return None
    return known


def _emit(data: Any, show: Callable[[Console], None], output: Path | None, as_json: bool) -> None:
    rendered = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    if as_json:
        click.echo(rendered)
    else:
        show(Console(file=sys.stdout, highlight=False))


def _table(console: Console, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    table = Table(box=None, pad_edge=False, header_style="bold")
    for header in headers:
        table.add_column(header, overflow="fold")
    for row in rows:
        # Text, not str: names such as "[red]" must not be read as markup.
        table.add_row(*(Text(cell) for cell in row))
    console.print(table)


def _flatten(data: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key, value in data.items():
        name = f"{prefix}{key}".replace("_", " ")
        if isinstance(value, dict):
            rows += _flatten(value, f"{name} / ")
        else:
            rows.append((name, f"{value:.3f}" if isinstance(value, float) else str(value)))
    return rows
