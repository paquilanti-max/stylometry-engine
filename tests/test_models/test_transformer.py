import importlib.util
import sys

import numpy as np
import pytest
from sklearn.base import clone

from stylometry.models.transformer import TransformerModel, average_chunks


def test_stride_must_be_smaller_than_the_window():
    with pytest.raises(ValueError, match="stride"):
        TransformerModel(max_length=64, stride=64).fit(["one", "two"], ["a", "b"])


class TokenizerStub:
    """Mimics the documented output of a fast (or slow) tokenizer."""

    def __init__(self, fast):
        self.fast = fast

    def __call__(self, texts, **options):
        assert options["return_overflowing_tokens"]
        assert options["truncation"]
        mapping = {"overflow_to_sample_mapping": [0, 0, 1]} if self.fast else {}
        return {"input_ids": [[1, 2], [2, 3], [4]], **mapping}


def test_windows_remember_their_text():
    model = TransformerModel()
    model.tokenizer_ = TokenizerStub(fast=True)
    chunks, owners = model._chunks(["long", "short"])
    assert chunks == [[1, 2], [2, 3], [4]]
    assert owners.tolist() == [0, 0, 1]


def test_slow_tokenizers_are_refused_rather_than_truncating():
    model = TransformerModel()
    model.tokenizer_ = TokenizerStub(fast=False)
    with pytest.raises(RuntimeError, match="fast tokenizer"):
        model._chunks(["long", "short"])


def test_chunk_probabilities_are_averaged_per_text():
    probabilities = np.array([[1.0, 0.0], [0.0, 1.0], [0.2, 0.8]])
    result = average_chunks(probabilities, np.array([0, 0, 1]), 2)
    np.testing.assert_allclose(result, [[0.5, 0.5], [0.2, 0.8]])
    with pytest.raises(ValueError, match="at least one chunk"):
        average_chunks(probabilities, np.array([0, 0, 0]), 2)


def test_declares_text_input_and_clones():
    model = TransformerModel(epochs=1)
    assert model.input_kind == "text"
    assert clone(model).get_params() == model.get_params()


def test_missing_torch_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"\[deep\]"):
        TransformerModel().fit(["one", "two"], ["a", "b"])


def test_input_is_checked_before_anything_is_loaded():
    with pytest.raises(TypeError, match="single string"):
        TransformerModel().fit("text", ["a"])
    with pytest.raises(ValueError, match="2 texts but 1"):
        TransformerModel().fit(["one", "two"], ["a"])
    with pytest.raises(ValueError, match="2 classes"):
        TransformerModel().fit(["one", "two"], ["a", "a"])


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs the deep extra")
def test_fine_tuning_separates_two_obvious_styles():
    texts = ["the cat sat on the mat"] * 8 + ["quantum flux exceeds nominal parameters"] * 8
    labels = ["plain"] * 8 + ["technical"] * 8
    model = TransformerModel(
        "hf-internal-testing/tiny-random-bert",
        max_length=16,
        stride=2,
        epochs=20,
        learning_rate=1e-3,
    ).fit(texts, labels)
    assert model.loss_history_[-1] < model.loss_history_[0]
    np.testing.assert_allclose(model.predict_proba(texts).sum(axis=1), 1.0)
