import numpy as np
import pytest

from stylometry.models.base import StyleModel
from stylometry.models.delta import BurrowsDelta
from stylometry.models.ensemble import StackingModel, VotingModel
from stylometry.models.random_forest import RandomForestModel
from stylometry.models.transformer import TransformerModel

X = np.arange(12.0).reshape(-1, 1)
Y = np.array(["a", "b"] * 6)


class Constant(StyleModel):
    """Always answers the same probabilities."""

    def __init__(self, p=0.5):
        self.p = p

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.tile([self.p, 1 - self.p], (len(X), 1))


class Memoriser(StyleModel):
    """Perfect on texts it has seen, clueless on the others."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.seen_ = dict(zip(np.ravel(X).tolist(), y, strict=True))
        return self

    def predict_proba(self, X):
        rows = [self.classes_ == self.seen_.get(value) for value in np.ravel(X).tolist()]
        return np.array([row.astype(float) if row.any() else [0.5, 0.5] for row in rows])


MEMBERS = [("x", Constant(0.9)), ("y", Constant(0.4)), ("z", Constant(0.4))]


def test_soft_vote_averages():
    proba = VotingModel(MEMBERS).fit(X, Y).predict_proba(X)
    np.testing.assert_allclose(proba[0], [1.7 / 3, 1.3 / 3])


def test_majority_vote_counts_heads():
    model = VotingModel(MEMBERS, voting="majority").fit(X, Y)
    assert set(model.predict(X)) == {"b"}
    np.testing.assert_allclose(model.predict_proba(X)[0], [1 / 3, 2 / 3], atol=1e-5)


def test_majority_ties_go_to_the_more_confident_side():
    model = VotingModel(MEMBERS[:2], voting="majority").fit(X, Y)
    assert set(model.predict(X)) == {"a"}


def test_weights_change_the_vote():
    model = VotingModel(MEMBERS, voting="majority", weights=[5, 1, 1]).fit(X, Y)
    assert set(model.predict(X)) == {"a"}


def test_stacking_meta_model_only_sees_out_of_fold_probabilities():
    # In-fold probabilities would make the memoriser look perfect.
    model = StackingModel([("m", Memoriser()), ("c", Constant())]).fit(X, Y)
    np.testing.assert_allclose(model.meta_.coef_, 0.0, atol=1e-6)


def test_members_are_cloned():
    member = Constant()
    VotingModel([("a", member), ("b", Constant())]).fit(X, Y)
    assert not hasattr(member, "classes_")


def test_nested_parameters_are_reachable():
    model = VotingModel([("d", BurrowsDelta()), ("f", RandomForestModel())])
    assert "models" in model.get_params()


@pytest.mark.parametrize(
    ("models", "match"),
    [
        ([("a", Constant())], "at least 2"),
        ([("a", Constant()), ("a", Constant())], "distinct"),
        ([("a", Constant()), ("t", TransformerModel())], "feature-based"),
    ],
)
def test_invalid_members(models, match):
    with pytest.raises(ValueError, match=match):
        VotingModel(models).fit(X, Y)


def test_invalid_votes():
    with pytest.raises(ValueError, match="voting"):
        VotingModel(MEMBERS, voting="loud").fit(X, Y)
    with pytest.raises(ValueError, match="weights"):
        VotingModel(MEMBERS, weights=[1, 2]).fit(X, Y)
