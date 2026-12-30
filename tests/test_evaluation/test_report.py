import json

import numpy as np
import pytest

from stylometry.evaluation.ablation import AblationRow
from stylometry.evaluation.cross_validator import CrossValidator, Interval
from stylometry.evaluation.report import EvaluationReport, describe_dataset


@pytest.fixture
def report():
    y = np.array(["Zoé", "a|b"] * 4)
    proba = np.tile([0.3, 0.7], (8, 1))
    result = CrossValidator(2, bootstrap_samples=20).summarise(y, proba, np.arange(8) % 2)
    interval = Interval(0.5, 0.4, 0.6, 0.95)
    return EvaluationReport.from_cross_validation(
        result,
        title="Trial",
        model="delta",
        seed=7,
        dataset=describe_dataset(["secret text"] * 8, y),
        grouped=False,
        ablation=[
            AblationRow("all", "all", interval, interval, 0.0),
            AblationRow("without", "mfw", interval, interval, -0.1),
        ],
    )


def test_dataset_description_counts_without_quoting():
    description = describe_dataset(["ab", "abcd"], ["x", "x"], ["s", "s"])
    assert description == {
        "texts": 2,
        "authors": 1,
        "texts_per_author": {"x": 2},
        "median_characters": 3.0,
        "sources": 1,
    }


def test_json_round_trip_records_the_conditions(report):
    data = json.loads(report.to_json())
    assert data["seed"] == 7
    assert data["protocol"]["folds"] == 2
    assert {"python", "numpy", "scikit-learn"} <= set(data["versions"])
    assert "secret" not in report.to_json()


def test_markdown_is_honest_and_escaped(report):
    text = report.to_markdown()
    assert "Caution: texts from one source" in text
    assert "a\\|b" in text
    assert "| without mfw | 0.500 | -0.100 |" in text


def test_save_writes_utf8(report, tmp_path):
    json_path, markdown_path = report.save(tmp_path / "new")
    assert "Zoé" in json_path.read_text(encoding="utf-8")
    assert "Zoé" in markdown_path.read_text(encoding="utf-8")
