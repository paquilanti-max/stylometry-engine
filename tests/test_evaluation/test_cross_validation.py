import numpy as np
import pytest
from sklearn.metrics import f1_score

from stylometry.evaluation.ablation import run_ablation
from stylometry.evaluation.cross_validator import (
    CrossValidator,
    _macro_f1,
    bootstrap_interval,
    build_pipeline,
)
from stylometry.features.base import FeatureExtractor
from stylometry.features.pipeline import FeaturePipeline
from stylometry.models import BurrowsDelta, TransformerModel
from stylometry.models.base import StyleModel

RNG = np.random.default_rng(0)
Y = np.array(["ann", "bob"] * 12)
GROUPS = np.array([f"book{i // 4}-{author}" for i, author in enumerate(Y)])
TEXTS = [
    " ".join(
        RNG.choice(["the", "sea", "of"], 40, p=[0.6, 0.2, 0.2] if a == "ann" else [0.2, 0.4, 0.4])
    )
    + f" text{i}"
    for i, a in enumerate(Y)
]


class The(FeatureExtractor):
    """Frequency of "the": separates the two authors."""

    name = "the"

    def extract_document(self, document):
        return {"rate": document.lower_words.count("the") / max(len(document.words), 1)}


class Noise(FeatureExtractor):
    """Unrelated to the author."""

    name = "noise"

    def extract_document(self, document):
        return {"hash": sum(map(ord, document.text)) % 7 / 7}


class Vocabulary(FeatureExtractor):
    """Records which texts it was fitted on and flags them later."""

    name = "vocabulary"

    def fit(self, documents):
        self.seen = {document.text for document in documents}
        return self

    def extract_document(self, document):
        return {"seen": float(document.text in self.seen)}


class LeakAlarm(StyleModel):
    """Fails if a predicted text was used to fit the features."""

    def fit(self, X, y):
        assert (X[:, 0] == 1).all()
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        assert (X[:, 0] == 0).all(), "held-out texts leaked into the feature extractors"
        return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))


def test_features_are_refitted_without_the_held_out_texts():
    pipeline = build_pipeline(FeaturePipeline([Vocabulary()]), LeakAlarm())
    CrossValidator(3, bootstrap_samples=10).evaluate(pipeline, TEXTS, Y)
    run_ablation(
        FeaturePipeline([Vocabulary(), Vocabulary2()]),
        LeakAlarm(),
        TEXTS,
        Y,
        validator=CrossValidator(3, bootstrap_samples=10),
    )


class Vocabulary2(Vocabulary):
    name = "vocabulary2"


def test_groups_never_straddle_a_fold():
    for train, test in CrossValidator(3).split(Y, GROUPS):
        assert not set(GROUPS[train]) & set(GROUPS[test])


def test_random_labels_score_at_chance():
    labels = RNG.permutation(np.repeat(["ann", "bob"], 100))
    texts = [f"{'the ' * RNG.integers(1, 9)}sea {i}" for i in range(200)]
    result = CrossValidator(5, bootstrap_samples=200).evaluate(
        build_pipeline(FeaturePipeline([The(), Noise()]), BurrowsDelta()), texts, labels
    )
    assert result.accuracy.estimate == pytest.approx(0.5, abs=0.12)


def test_evaluation_result():
    pipeline = build_pipeline(FeaturePipeline([The()]), BurrowsDelta())
    validator = CrossValidator(3, seed=1, bootstrap_samples=100)
    with pytest.warns(UserWarning, match="fewer than 10 groups"):
        validator.evaluate(pipeline, TEXTS[:16], Y[:16], GROUPS[:16])
    result = validator.evaluate(pipeline, TEXTS, Y)
    assert result.scores.accuracy > 0.8
    assert result.accuracy.low <= result.accuracy.estimate <= result.accuracy.high
    assert result.accuracy.estimate == result.scores.accuracy
    assert result.macro_f1.estimate == pytest.approx(result.scores.macro_f1)
    assert np.bincount(result.fold).tolist() == [8, 8, 8]
    assert not hasattr(pipeline.named_steps["model"], "classes_")
    again = validator.evaluate(pipeline, TEXTS, Y)
    np.testing.assert_array_equal(result.proba, again.proba)
    assert result.accuracy == again.accuracy


def test_impossible_splits_are_explained():
    with pytest.raises(ValueError, match="author 'bob' has 2 texts"):
        CrossValidator(3).split(["ann"] * 5 + ["bob"] * 2)
    with pytest.raises(ValueError, match="1 groups"):
        CrossValidator(2).split(["ann", "ann", "bob", "bob"], [1, 2, 3, 3])
    with pytest.raises(ValueError, match="same length"):
        CrossValidator(2).evaluate(None, TEXTS, Y[:-1])


def test_text_models_skip_the_features():
    assert list(build_pipeline(None, TransformerModel()).named_steps) == ["model"]


def test_fast_macro_f1_agrees_with_scikit_learn():
    true, predicted = RNG.integers(0, 4, 50), RNG.integers(0, 5, 50)
    expected = f1_score(true, predicted, average="macro")
    assert _macro_f1(true, predicted, 6) == pytest.approx(expected)


def test_group_bootstrap_is_wider_when_texts_repeat():
    hits = np.repeat(RNG.integers(0, 2, 20), 10)
    groups = np.repeat(np.arange(20), 10)
    alone = bootstrap_interval(lambda i: hits[i].mean(), 200)
    grouped = bootstrap_interval(lambda i: hits[i].mean(), 200, groups=groups)
    assert grouped.high - grouped.low > 2 * (alone.high - alone.low)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_interval(lambda i: 0.0, 5, confidence=95)


def test_ablation_finds_the_useful_group():
    rows = run_ablation(
        FeaturePipeline([The(), Noise()]),
        BurrowsDelta(),
        TEXTS,
        Y,
        validator=CrossValidator(3, bootstrap_samples=50),
    )
    changes = {(row.kind, row.group): row.macro_f1_change for row in rows}
    assert set(changes) == {("all", "all"), ("without", "the"), ("without", "noise")}
    assert changes["all", "all"] == 0.0
    assert changes["without", "the"] < changes["without", "noise"]


@pytest.mark.filterwarnings("ignore:every feature is constant")
def test_ablation_matches_a_pipeline_built_without_the_group():
    validator = CrossValidator(3, bootstrap_samples=10)
    rows = run_ablation(
        FeaturePipeline([The(), Noise(), Vocabulary()]),
        BurrowsDelta(),
        TEXTS,
        Y,
        validator=validator,
    )
    alone = validator.evaluate(build_pipeline(FeaturePipeline([The()]), BurrowsDelta()), TEXTS, Y)
    only = next(row for row in rows if (row.kind, row.group) == ("only", "the"))
    assert only.macro_f1 == alone.macro_f1


def test_ablation_needs_groups_and_features():
    with pytest.raises(ValueError, match="2 feature groups"):
        run_ablation(FeaturePipeline([The()]), BurrowsDelta(), TEXTS, Y)
    with pytest.raises(ValueError, match="reads features"):
        run_ablation(FeaturePipeline([The(), Noise()]), TransformerModel(), TEXTS, Y)
