import numpy as np
import pytest

from stylometry.tasks import AIDetector
from stylometry.tasks.ai_detection import false_positive_threshold


@pytest.fixture
def data(author_text):
    texts = [author_text(1, t) for t in range(40)] + [author_text(2, t) for t in range(40)]
    return texts, ["human"] * 40 + ["ai"] * 40


@pytest.fixture
def detector(features, data):
    return AIDetector(features, target_fpr=0.05).fit(*data)


def test_threshold_is_the_conformal_quantile():
    scores = np.arange(1, 100) / 100
    assert false_positive_threshold(scores, 0.01) == 0.99
    assert false_positive_threshold(scores, 0.05) == 0.95


def test_threshold_keeps_its_promise_on_new_texts():
    rng = np.random.default_rng(0)
    rates = [
        (rng.random(500) > false_positive_threshold(rng.random(99), 0.05)).mean()
        for _ in range(400)
    ]
    assert np.mean(rates) == pytest.approx(0.05, abs=0.005)


def test_too_few_human_texts_for_the_target(features, data):
    with pytest.raises(ValueError, match="at least 99 human texts, got 40"):
        AIDetector(features).fit(*data)


def test_verdicts(detector, author_text):
    assert detector.predict([author_text(2, 99)])[0].verdict == "ai"
    assert detector.predict([author_text(1, 99)])[0].verdict == "human"
    assert detector.held_out_scores_.roc_auc > 0.95


def test_short_texts_are_undecided(detector, author_text):
    result = detector.predict([author_text(2, 99, length=99)])[0]
    assert result.verdict == "undecided"
    assert result.n_words == 99
    assert "100 words" in result.reason


def test_between_half_and_the_threshold_is_undecided(detector):
    detector.threshold_ = 0.9
    verdicts = [detector._detection(score, 500).verdict for score in (0.4, 0.7, 0.95)]
    assert verdicts == ["human", "undecided", "ai"]


def test_threshold_comes_from_out_of_fold_scores(features, data):
    # A model that memorises gives its own training texts perfect scores; an
    # in-sample threshold would then be near zero on random labels.
    from stylometry.models import RandomForestModel

    texts, labels = data
    shuffled = np.random.default_rng(0).permutation(labels)
    model = RandomForestModel(n_estimators=50)
    detector = AIDetector(features, model, target_fpr=0.05).fit(texts, shuffled)
    in_sample = detector.pipeline_.predict_proba(texts)[shuffled == "human", 1]
    assert detector.threshold_ > in_sample.max()


def test_labels_are_checked(features, data):
    with pytest.raises(ValueError, match="'ai' and 'human'"):
        AIDetector(features).fit(data[0], ["ai"] * 80)
