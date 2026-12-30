"""Compare models on your own corpus, then write a report, figures and a saved model.

The corpus is a folder with one sub-folder per author.

python examples/full_pipeline.py [corpus_folder] [output_folder]
"""

import sys
from pathlib import Path

from stylometry.data.loaders import load_directory
from stylometry.evaluation import CrossValidator, EvaluationReport, build_pipeline
from stylometry.evaluation.report import describe_dataset
from stylometry.features import FeaturePipeline, default_extractors
from stylometry.models import create_model
from stylometry.tasks import AuthorAttributor
from stylometry.visualization import plot_confusion_matrix, plot_projection

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample" / "three_authors"
SEED = 0


def main(corpus_folder: Path, output: Path) -> None:
    """Cross-validate three models with sources kept whole, keep the best."""
    corpus = load_directory(corpus_folder)
    validator = CrossValidator(n_splits=3, seed=SEED)
    results = {}
    for name in ("cosine-delta", "svm", "random-forest"):
        pipeline = build_pipeline(FeaturePipeline(default_extractors()), create_model(name, SEED))
        results[name] = validator.evaluate(pipeline, corpus.texts, corpus.authors, corpus.sources)
        print(f"{name:14} accuracy {results[name].accuracy.estimate:.2f}")

    # Choosing the best of three on the same folds is slightly optimistic: confirm on new texts.
    best = max(results, key=lambda name: results[name].scores.macro_f1)
    report = EvaluationReport.from_cross_validation(
        results[best],
        title="Model comparison",
        model=best,
        seed=SEED,
        dataset=describe_dataset(corpus.texts, corpus.authors, corpus.sources),
        grouped=True,
    )
    report.save(output)

    authors = sorted(set(corpus.authors))
    plot_confusion_matrix(results[best].scores.confusion, authors).savefig(output / "confusion.png")
    matrix = FeaturePipeline(default_extractors()).fit(corpus.texts).transform(corpus.texts)
    plot_projection(matrix, corpus.authors).savefig(output / "projection.png")

    final = AuthorAttributor(model=create_model(best, SEED)).fit(corpus.texts, corpus.authors)
    print(f"kept {best}: {final.save(output / 'model.stylometry')}")


if __name__ == "__main__":
    arguments = [Path(argument) for argument in sys.argv[1:]]
    main(*(arguments + [SAMPLE, Path("output")][len(arguments) :]))
