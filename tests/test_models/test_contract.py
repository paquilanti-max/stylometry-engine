"""Every feature-based model honours the StyleModel contract."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV

from stylometry.models import MODEL_NAMES, SVMModel, create_model

X, y = make_classification(
    n_samples=60, n_features=8, n_informative=6, n_classes=3, class_sep=2.0, random_state=1
)
Y = np.array(["zoe", "ann", "bob"])[y]
GRIDS = {
    "delta": {"temperature": [0.1, 1.0]},
    "cosine-delta": {"temperature": [0.1, 1.0]},
    "eder-delta": {"temperature": [0.1, 1.0]},
    "svm": {"C": [0.1, 1.0]},
    "svm-rbf": {"C": [0.1, 1.0]},
    "random-forest": {"max_depth": [2, 4]},
    "xgboost": {"max_depth": [2, 3]},
    "voting": {"voting": ["soft", "majority"]},
    "stacking": {"C": [0.1, 1.0]},
}


def small(name):
    if name == "xgboost":
        pytest.importorskip("xgboost")
    model = create_model(name, seed=3)
    if "n_estimators" in model.get_params():
        model.set_params(n_estimators=15)
    if "models" in model.get_params():
        model.set_params(models=[("svm", SVMModel()), ("delta", create_model("delta"))])
    return model


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_contract(name):
    model = small(name)
    assert repr(clone(model).get_params()) == repr(model.get_params())
    assert model.fit(X, Y) is model
    assert model.classes_.tolist() == ["ann", "bob", "zoe"]
    proba = model.predict_proba(X)
    assert proba.shape == (60, 3)
    assert (proba >= 0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_array_equal(model.predict(X), model.classes_[proba.argmax(axis=1)])
    assert model.score(X, Y) > 0.6


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_grid_search(name):
    search = GridSearchCV(small(name), GRIDS[name], cv=2, error_score="raise").fit(X, Y)
    assert search.best_estimator_.predict(X[:2]).shape == (2,)


def test_every_name_is_covered_here_or_needs_torch():
    assert set(MODEL_NAMES) == {*GRIDS, "transformer"}


def test_unknown_name():
    with pytest.raises(ValueError, match="unknown model"):
        create_model("oracle")
