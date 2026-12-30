import numpy as np
import pytest

from stylometry.features.base import FeatureExtractor
from stylometry.features.pipeline import FeaturePipeline
from stylometry.tasks import AuthorVerifier


@pytest.fixture
def verifier(features, corpus):
    return AuthorVerifier(features).fit(*corpus)


def test_unknown_authors_are_verified(verifier, author_text):
    # Authors 20 to 29 are absent from the reference corpus.
    same = verifier.predict([(author_text(a, 0), author_text(a, 1)) for a in range(20, 30)])
    other = verifier.predict([(author_text(a, 0), author_text(a + 1, 1)) for a in range(20, 30)])
    assert sum(r.same_author is True for r in same) >= 8
    assert sum(r.same_author is True for r in other) <= 2


def test_calibration_report(verifier):
    calibration = verifier.calibration_
    assert calibration.n_pairs > 100
    assert calibration.scores.roc_auc > 0.9
    assert calibration.equal_error_rate < 0.2


def test_undecided_zone(features, corpus, author_text):
    cautious = AuthorVerifier(features, min_confidence=0.999999).fit(*corpus)
    assert cautious.verify(author_text(20, 0), [author_text(20, 1)]).same_author is None
    bold = AuthorVerifier(features, min_confidence=0.5).fit(*corpus)
    assert bold.verify(author_text(20, 0), [author_text(20, 1)]).same_author is not None


def test_several_known_texts_are_averaged(verifier, author_text):
    question, first, second = author_text(20, 0), author_text(20, 1), author_text(21, 2)
    both = verifier.verify(question, [first, second]).similarity
    alone = [verifier.verify(question, [text]).similarity for text in (first, second)]
    assert both == pytest.approx(np.mean(alone))


class AuthorAlarm(FeatureExtractor):
    """Counts texts of authors that were part of the fit."""

    name = "alarm"
    leaks: list = []  # noqa: RUF012 - shared by the clones on purpose

    def fit(self, documents):
        self.authors = {document.words[0] for document in documents}
        self.n_fitted = len(documents)
        return self

    def extract_document(self, document):
        self.leaks.append((self.n_fitted, document.words[0] in self.authors))
        return {"length": float(len(document.words))}


def test_calibration_authors_never_fit_the_representation():
    names = ["ann", "bob", "cid", "dan", "eve", "fay"]
    texts = [f"{n} {'word ' * (a * 3 + t + 1)}" for a, n in enumerate(names) for t in range(4)]
    authors = [text.split()[0] for text in texts]
    AuthorAlarm.leaks.clear()
    AuthorVerifier(FeaturePipeline([AuthorAlarm()]), folds=3).fit(texts, authors)
    held_out = [leaked for n, leaked in AuthorAlarm.leaks if n < len(texts)]
    assert held_out.count(False) == len(texts)


def test_same_source_pairs_are_not_evidence(features, corpus):
    texts, authors = corpus
    with pytest.raises(ValueError, match="no same-author pair"):
        AuthorVerifier(features).fit(texts, authors, sources=authors)


@pytest.mark.filterwarnings("ignore:same-author pairs")
def test_useless_features_are_reported(corpus):
    class Order(FeatureExtractor):
        name = "order"

        def extract_document(self, document):
            return {"a": float(sum(map(ord, document.text)) % 13), "b": 0.0}

    texts, authors = corpus
    pairs = AuthorVerifier._pairs(np.arange(4), np.array(["a", "a", "b", "b"]), None)
    assert [len(kind) for kind in pairs] == [2, 4]
    calibration = AuthorVerifier(FeaturePipeline([Order()])).fit(texts, authors).calibration_
    assert calibration.scores.roc_auc < 0.65


def test_input_errors(features, corpus):
    texts, authors = corpus
    with pytest.raises(ValueError, match="4 reference authors"):
        AuthorVerifier(features).fit(texts[:24], authors[:24])
    with pytest.raises(ValueError, match="min_confidence"):
        AuthorVerifier(features, min_confidence=0.2).fit(texts, authors)
    with pytest.raises(RuntimeError, match="fit first"):
        AuthorVerifier(features).verify("a", ["b"])
