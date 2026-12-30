import numpy as np
import pytest

from stylometry.evaluation.metrics import (
    binary_scores,
    c_at_1,
    classification_scores,
    equal_error_rate,
    expected_calibration_error,
    top_k_accuracy,
    tpr_at_fpr,
)

CLASSES = np.array(["a", "b", "c"])
PROBA = np.array([[0.6, 0.3, 0.1], [0.5, 0.4, 0.1], [0.1, 0.2, 0.7], [0.2, 0.5, 0.3]])
TRUE = np.array(["a", "b", "c", "c"])


def test_classification_scores_by_hand():
    scores = classification_scores(TRUE, PROBA, CLASSES, top_k=(1, 2))
    assert scores.accuracy == 0.5
    assert scores.micro_f1 == 0.5
    # a: P=1/2 R=1, b: nothing right, c: P=1 R=1/2.
    assert scores.macro_f1 == pytest.approx((2 / 3 + 0 + 2 / 3) / 3)
    assert scores.top_k_accuracy == {1: 0.5, 2: 1.0}
    assert scores.confusion == ((1, 0, 0), (1, 0, 0), (0, 1, 1))
    assert [row.support for row in scores.per_author] == [1, 1, 2]


def test_an_unknown_author_is_a_miss():
    assert top_k_accuracy(["zed"], PROBA[:1], CLASSES, 3) == 0.0


def test_tpr_at_fpr_by_hand():
    truth = [0] * 100 + [1] * 4
    scores = [*np.linspace(0, 0.5, 99), 0.9, 0.95, 0.8, 0.6, 0.1]
    assert tpr_at_fpr(truth, scores, 0.0) == 0.25
    assert tpr_at_fpr(truth, scores, 0.01) == 0.75


def test_ece_by_hand():
    assert expected_calibration_error([1, 1, 0, 0], [0.9, 0.9, 0.9, 0.1]) == pytest.approx(
        (3 * (0.9 - 2 / 3) + 0.1) / 4
    )
    assert expected_calibration_error([1, 0], [1.0, 0.0]) == 0.0


def test_binary_scores_of_a_perfect_detector():
    scores = binary_scores([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0])
    assert (scores.roc_auc, scores.tpr_at_1pct_fpr, scores.brier, scores.ece) == (1, 1, 0, 0)


def test_c_at_1_rewards_abstention_over_a_mistake():
    truth = [1, 1, 0, 0]
    assert c_at_1(truth, [0.9, 0.9, 0.1, 0.9]) == 0.75
    assert c_at_1(truth, [0.9, 0.9, 0.1, 0.5]) == pytest.approx((3 + 3 / 4) / 4)
    assert c_at_1(truth, [0.5] * 4) == 0.0


def test_equal_error_rate():
    assert equal_error_rate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert equal_error_rate([0, 0, 1, 1], [0.1, 0.8, 0.2, 0.9]) == pytest.approx(0.5)
    assert equal_error_rate([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


@pytest.mark.parametrize("metric", [binary_scores, equal_error_rate, tpr_at_fpr])
def test_one_class_is_an_error(metric):
    with pytest.raises(ValueError, match="both positive and negative"):
        metric([1, 1], [0.2, 0.3])


def test_invalid_binary_input():
    with pytest.raises(ValueError, match="0 or 1"):
        c_at_1([1, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        c_at_1([1, 0], [0.1, np.nan])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error([1, 0], [0.1, 1.2])
