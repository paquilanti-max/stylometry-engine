"""Metrics, leak-free cross-validation, ablation and reports."""

from stylometry.evaluation.ablation import AblationRow, run_ablation
from stylometry.evaluation.cross_validator import (
    CrossValidationResult,
    CrossValidator,
    Interval,
    bootstrap_interval,
    build_pipeline,
)
from stylometry.evaluation.metrics import (
    AuthorScore,
    BinaryScores,
    ClassificationScores,
    binary_scores,
    c_at_1,
    classification_scores,
    equal_error_rate,
    expected_calibration_error,
    top_k_accuracy,
    tpr_at_fpr,
)
from stylometry.evaluation.report import EvaluationReport, describe_dataset, environment

__all__ = [
    "AblationRow",
    "AuthorScore",
    "BinaryScores",
    "ClassificationScores",
    "CrossValidationResult",
    "CrossValidator",
    "EvaluationReport",
    "Interval",
    "binary_scores",
    "bootstrap_interval",
    "build_pipeline",
    "c_at_1",
    "classification_scores",
    "describe_dataset",
    "environment",
    "equal_error_rate",
    "expected_calibration_error",
    "run_ablation",
    "top_k_accuracy",
    "tpr_at_fpr",
]
