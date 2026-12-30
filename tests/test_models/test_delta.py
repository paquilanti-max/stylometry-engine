import numpy as np
import pytest

from stylometry.models.delta import BurrowsDelta

X = np.array([[0.10, 0.02], [0.12, 0.03], [0.04, 0.08], [0.05, 0.10]])
Y = np.array(["ann", "ann", "bob", "bob"])


def test_burrows_distance_matches_the_definition():
    text = np.array([[0.09, 0.04]])
    model = BurrowsDelta().fit(X, Y)
    z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    z_text = (text - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    expected = [
        np.abs(z_text - z[:2].mean(axis=0)).mean(),
        np.abs(z_text - z[2:].mean(axis=0)).mean(),
    ]
    np.testing.assert_allclose(model.distances(text)[0], expected)


def test_cosine_distance_is_zero_for_the_profile_itself():
    model = BurrowsDelta("cosine").fit(X, Y)
    text = model.centroids_[:1] * model.scale_ + model.mean_
    np.testing.assert_allclose(model.distances(text)[0], [0.0, 2.0], atol=1e-12)


def test_eder_weights_follow_the_frequency_rank():
    frequencies = np.array([[0.01, 0.3, 0.1], [0.02, 0.2, 0.2], [0.03, 0.3, 0.1]])
    model = BurrowsDelta("eder").fit(frequencies, ["a", "b", "a"])
    np.testing.assert_allclose(model.weights_, [1 / 3, 1.0, 2 / 3])


@pytest.mark.parametrize("variant", ["burrows", "cosine", "eder"])
def test_contributions_explain_the_distance_gap(variant):
    model = BurrowsDelta(variant).fit(X, Y)
    text = np.array([[0.09, 0.04]])
    distances = model.distances(text)[0]
    totals = model.contributions(text)[0].sum(axis=1)
    np.testing.assert_allclose(totals, distances.mean() - distances)


def test_constant_features_are_ignored():
    padded = np.column_stack([X, np.full(4, 0.5)])
    text = np.array([[0.09, 0.04]])
    np.testing.assert_allclose(
        BurrowsDelta().fit(padded, Y).distances([[0.09, 0.04, 9.0]]),
        BurrowsDelta().fit(X, Y).distances(text),
    )


def test_reference_statistics_ignore_the_predicted_texts():
    model = BurrowsDelta().fit(X, Y)
    alone = model.distances([[0.09, 0.04]])
    crowd = model.distances([[0.09, 0.04], [50.0, 50.0]])
    np.testing.assert_array_equal(alone[0], crowd[0])


def test_rejects_bad_settings_and_data():
    with pytest.raises(ValueError, match="variant"):
        BurrowsDelta("nope").fit(X, Y)
    with pytest.raises(ValueError, match="temperature"):
        BurrowsDelta(temperature=0).fit(X, Y)
    with pytest.raises(ValueError, match="2 classes"):
        BurrowsDelta().fit(X, ["ann"] * 4)
    with pytest.raises(ValueError, match="expected 2 features"):
        BurrowsDelta().fit(X, Y).distances([[1.0]])


@pytest.mark.parametrize("variant", ["burrows", "cosine", "eder"])
def test_constant_training_texts_warn_and_favour_nobody(variant):
    with pytest.warns(UserWarning, match="constant"):
        model = BurrowsDelta(variant).fit(np.ones((4, 2)), Y)
    np.testing.assert_allclose(model.predict_proba([[0.0, 3.0]]), [[0.5, 0.5]])
