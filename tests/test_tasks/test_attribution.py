import json

import pytest

from stylometry.models import RandomForestModel, SVMModel
from stylometry.tasks import AIDetector, AuthorAttributor


@pytest.fixture
def attributor(features, corpus):
    return AuthorAttributor(features).fit(*corpus)


def test_new_texts_are_attributed(attributor, author_text):
    results = attributor.predict([author_text(a, 99) for a in range(8)])
    assert sum(r.author == f"author{a}" for a, r in enumerate(results)) >= 7


def test_candidates_are_ranked_and_complete(attributor, author_text):
    result = attributor.predict([author_text(3, 99)])[0]
    probabilities = [candidate.probability for candidate in result.candidates]
    assert probabilities == sorted(probabilities, reverse=True)
    assert sum(probabilities) == pytest.approx(1)
    assert {c.author for c in result.candidates} == set(attributor.authors_)
    assert result.author == result.candidates[0].author


def test_evidence_names_features(attributor, author_text):
    evidence = attributor.predict([author_text(3, 99)])[0].evidence
    assert len(evidence) == 10
    assert all(item.feature.startswith(("words__", "lexical__")) for item in evidence)
    weights = [abs(item.weight) for item in evidence]
    assert weights == sorted(weights, reverse=True)


@pytest.mark.parametrize("model", [RandomForestModel(n_estimators=10), SVMModel("rbf")])
def test_models_without_contributions_give_no_evidence(features, corpus, model):
    result = AuthorAttributor(features, model).fit(*corpus).predict(corpus[0][:1])[0]
    assert result.evidence == ()


def test_fit_leaves_the_given_parts_unfitted(features, corpus):
    model = SVMModel()
    AuthorAttributor(features, model).fit(*corpus)
    assert not hasattr(model, "classes_")
    assert not hasattr(features, "feature_names_")


def test_save_and_load(attributor, author_text, tmp_path):
    path = attributor.save(tmp_path / "model.bin")
    texts = [author_text(2, 50)]
    assert AuthorAttributor.load(path).predict(texts) == attributor.predict(texts)


@pytest.mark.parametrize("key", ["stylometry", "scikit-learn"])
def test_other_versions_are_refused_before_unpickling(attributor, tmp_path, monkeypatch, key):
    path = attributor.save(tmp_path / "model.bin")
    head, _, payload = path.read_bytes().partition(b"\n")
    header = json.loads(head) | {key: "0.0.0"}
    path.write_bytes(json.dumps(header).encode() + b"\n" + payload)
    monkeypatch.setattr("joblib.load", lambda _: pytest.fail("unpickled"))
    with pytest.raises(ValueError, match=f"{key} 0.0.0"):
        AuthorAttributor.load(path)


def test_foreign_files_and_other_tasks_are_refused(attributor, tmp_path):
    path = attributor.save(tmp_path / "model.bin")
    with pytest.raises(ValueError, match="task AuthorAttributor, this is AIDetector"):
        AIDetector.load(path)
    path.write_bytes(b"\x80\x04 not ours")
    with pytest.raises(ValueError, match="not a saved"):
        AuthorAttributor.load(path)


def test_input_errors(features, attributor, tmp_path):
    with pytest.raises(TypeError, match="single string"):
        attributor.predict("text")
    with pytest.raises(ValueError, match="text 1 is empty"):
        attributor.predict(["fine", "  "])
    with pytest.raises(ValueError, match="2 texts but 1"):
        AuthorAttributor(features).fit(["a", "b"], ["x"])
    with pytest.raises(RuntimeError, match="fit first"):
        AuthorAttributor(features).predict(["text"])
    with pytest.raises(RuntimeError, match="fit first"):
        AuthorAttributor(features).save(tmp_path / "x")


def test_default_features_need_the_standard_extractors(corpus):
    pytest.importorskip("stylometry.features.ngrams", reason="waits for the features branch")
    assert AuthorAttributor().fit(*corpus).predict(corpus[0][:1])[0].author == "author0"
