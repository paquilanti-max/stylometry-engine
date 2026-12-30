import sys

import numpy as np
import pytest

from stylometry.models.random_forest import RandomForestModel
from stylometry.models.xgboost_model import XGBoostModel

RNG = np.random.default_rng(0)
Y = np.array(["zoe", "ann"] * 30)
X = RNG.normal(size=(60, 4))
X[:, 2] += np.where(Y == "zoe", 4.0, 0.0)
NAMES = ["a", "b", "signal", "d"]


@pytest.fixture(params=["forest", "xgboost"])
def model(request):
    if request.param == "forest":
        return RandomForestModel(n_estimators=30)
    pytest.importorskip("xgboost")
    return XGBoostModel(n_estimators=20)


def test_importances_point_at_the_informative_feature(model):
    ranked = model.fit(X, Y).ranked_importances(NAMES, top=2)
    assert len(ranked) == 2
    assert ranked[0][0] == "signal"


def test_importances_need_one_name_per_feature(model):
    with pytest.raises(ValueError, match="4 importances for 1"):
        model.fit(X, Y).ranked_importances(["a"])


def test_same_seed_same_probabilities(model):
    first = model.fit(X, Y).predict_proba(X)
    np.testing.assert_array_equal(first, model.fit(X, Y).predict_proba(X))


def test_missing_xgboost_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    with pytest.raises(ImportError, match=r"\[boost\]"):
        XGBoostModel().fit(X, Y)
