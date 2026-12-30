import numpy as np
import pytest
from sklearn.datasets import make_blobs

from stylometry.models.svm_model import SVMModel, tune_svm

X, y = make_blobs(n_samples=60, centers=3, cluster_std=1.0, random_state=0)
Y = np.array(["ann", "bob", "cid"])[y]


def test_scale_of_the_features_does_not_matter():
    scaled = X * np.array([1e4, 1e-4])
    np.testing.assert_allclose(
        SVMModel().fit(X, Y).predict_proba(X),
        SVMModel().fit(scaled, Y).predict_proba(scaled),
        atol=1e-3,
    )


def test_calibration_folds_shrink_for_rare_authors():
    keep = np.r_[np.flatnonzero(Y != "cid"), np.flatnonzero(Y == "cid")[:2]]
    model = SVMModel(calibration_folds=5).fit(X[keep], Y[keep])
    assert model.calibrated_.cv.n_splits == 2


def test_an_author_with_one_text_is_an_error():
    keep = np.r_[np.flatnonzero(Y != "cid"), np.flatnonzero(Y == "cid")[:1]]
    with pytest.raises(ValueError, match="'cid' needs at least 2"):
        SVMModel().fit(X[keep], Y[keep])


@pytest.mark.parametrize("authors", [["ann", "bob"], ["ann", "bob", "cid"]])
def test_linear_contributions_have_one_row_per_class(authors):
    keep = np.isin(Y, authors)
    model = SVMModel().fit(X[keep], Y[keep])
    assert model.contributions(X[:4]).shape == (4, len(authors), 2)


def test_binary_contributions_favour_the_predicted_author():
    keep = Y != "cid"
    model = SVMModel().fit(X[keep], Y[keep])
    totals = model.contributions(X[keep]).sum(axis=2)
    assert (model.classes_[totals.argmax(axis=1)] == model.predict(X[keep])).mean() > 0.9


def test_rbf_has_no_contributions_and_unknown_kernels_fail():
    with pytest.raises(ValueError, match="linear"):
        SVMModel("rbf").fit(X, Y).contributions(X)
    with pytest.raises(ValueError, match="kernel"):
        SVMModel("poly").fit(X, Y)


def test_tuning_returns_a_fitted_model_from_the_grid():
    model = tune_svm(X, Y, param_grid={"C": [0.1, 1.0]})
    assert model.C in (0.1, 1.0)
    assert model.score(X, Y) > 0.8
