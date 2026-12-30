import pickle
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.base import clone

from stylometry.models.transformer import (
    TransformerModel,
    _import_deep_stack,
    average_chunks,
)


@pytest.fixture(scope="module")
def deep_stack():
    """PyTorch and Transformers, or a skip that says why they cannot be loaded."""
    try:
        return _import_deep_stack()
    except ImportError as error:  # includes compiled files blocked by the system
        pytest.skip(str(error))


def test_stride_must_be_smaller_than_the_window():
    with pytest.raises(ValueError, match="stride"):
        TransformerModel(max_length=64, stride=64).fit(["one", "two"], ["a", "b"])


class TokenizerStub:
    """Mimics the documented output of a fast (or slow) tokenizer."""

    def __init__(self, fast):
        self.fast = fast

    def num_special_tokens_to_add(self):
        return 2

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


def test_stride_must_leave_room_beside_the_special_tokens():
    model = TransformerModel(max_length=16, stride=14)
    model.tokenizer_ = TokenizerStub(fast=True)
    with pytest.raises(ValueError, match="no room"):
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


def fake_torch(*available, xpu=True):
    def backend(name):
        return SimpleNamespace(is_available=lambda: name in available)

    torch = SimpleNamespace(cuda=backend("cuda"), backends=SimpleNamespace(mps=backend("mps")))
    if xpu:
        torch.xpu = backend("xpu")
    return torch


def test_every_kind_of_gpu_is_found():
    best = TransformerModel._best_device
    assert best(fake_torch("cuda", "xpu")) == "cuda"
    assert best(fake_torch("xpu")) == "xpu"
    assert best(fake_torch("mps")) == "mps"
    assert best(fake_torch()) == "cpu"
    assert best(fake_torch(xpu=False)) == "cpu"


class NetworkStub:
    def __init__(self):
        self.device = "cuda"

    def to(self, device):
        self.device = device
        return self


def test_saved_weights_do_not_need_the_training_device():
    model = TransformerModel()
    model.network_, model.device_ = NetworkStub(), "cuda"
    restored = pickle.loads(pickle.dumps(model))
    assert restored.network_.device == "cpu"
    assert not hasattr(restored, "device_")
    assert model.network_.device == "cuda"
    assert model.device_ == "cuda"


class GpuLogits:
    def __init__(self, on_gpu=True):
        self.on_gpu = on_gpu

    def cpu(self):
        return GpuLogits(on_gpu=False)

    def double(self):
        assert not self.on_gpu, "this GPU has no float64"
        return self


def test_prediction_needs_no_float64_on_the_gpu(monkeypatch):
    torch = fake_torch("mps")
    torch.no_grad = nullcontext
    torch.softmax = lambda logits, dim: SimpleNamespace(numpy=lambda: np.full((3, 2), 0.5))
    monkeypatch.setattr("stylometry.models.transformer._import_deep_stack", lambda: (torch, None))
    model = TransformerModel()
    model.tokenizer_ = TokenizerStub(fast=True)
    model.network_ = MagicMock(return_value=SimpleNamespace(logits=GpuLogits()))
    model._collate = lambda chunks: {}
    np.testing.assert_allclose(model.predict_proba(["long", "short"]), 0.5)
    model.network_.to.assert_called_once_with("mps")


def test_missing_torch_names_the_extra_and_the_cause(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"\[deep\].*original error: .*torch"):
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
def test_fine_tuning_separates_two_obvious_styles(deep_stack):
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


WORDS = ["cat", "dog", "sat", "ran", "flux", "beam", "ion", "spin"]


@pytest.fixture(scope="module")
def tiny_checkpoint(deep_stack, tmp_path_factory):
    """A random two-layer DeBERTa and a word tokenizer, made here: no download."""
    _, transformers = deep_stack
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocabulary = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *WORDS])}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    folder = tmp_path_factory.mktemp("tiny")
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    ).save_pretrained(folder)
    config = transformers.DebertaV2Config(
        vocab_size=len(vocabulary),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        relative_attention=True,
        position_biased_input=False,
        type_vocab_size=0,
        pad_token_id=0,
    )
    transformers.DebertaV2ForSequenceClassification(config).save_pretrained(folder)
    return str(folder)


def tiny_corpus():
    rng = np.random.default_rng(0)
    texts, labels = [], []
    for i in range(24):
        # The class sorted last comes first, and lengths vary: 1 to 6 windows.
        words = WORDS[:4] if i % 2 else WORDS[4:]
        texts.append(" ".join(rng.choice(words, size=5 + 3 * (i % 12))))
        labels.append("animals" if i % 2 else "physics")
    return texts, labels


def tiny_model(checkpoint, **options):
    settings = {"max_length": 12, "stride": 3, "epochs": 6, "learning_rate": 3e-3, "device": "cpu"}
    return TransformerModel(checkpoint, **{**settings, **options})


def test_windows_cover_the_whole_text(deep_stack, tiny_checkpoint):
    _, transformers = deep_stack
    model = tiny_model(tiny_checkpoint)
    model.tokenizer_ = transformers.AutoTokenizer.from_pretrained(tiny_checkpoint)
    words = [WORDS[i % 7] for i in range(30)]
    chunks, owners = model._chunks([" ".join(words), "cat"])
    ids = model.tokenizer_.convert_tokens_to_ids(words)
    long = [chunk[1:-1] for chunk, owner in zip(chunks, owners, strict=True) if owner == 0]
    assert long[0] + [i for chunk in long[1:] for i in chunk[3:]] == ids
    assert max(map(len, chunks)) == 12


def test_contract_seed_and_saving(deep_stack, tiny_checkpoint, tmp_path):
    torch, _ = deep_stack
    joblib = pytest.importorskip("joblib")
    texts, labels = tiny_corpus()
    torch.manual_seed(123)
    expected_draw = torch.rand(1).item()
    torch.manual_seed(123)
    model = tiny_model(tiny_checkpoint).fit(texts, labels)
    assert torch.rand(1).item() == expected_draw, "the caller's generator moved"

    assert model.classes_.tolist() == ["animals", "physics"]
    assert model.loss_history_[-1] < model.loss_history_[0]
    proba = model.predict_proba(texts)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert model.score(texts, labels) == 1.0

    again = tiny_model(tiny_checkpoint).fit(texts, labels)
    np.testing.assert_array_equal(again.predict_proba(texts), proba)
    other = tiny_model(tiny_checkpoint, random_state=1).fit(texts, labels)
    assert not np.array_equal(other.predict_proba(texts), proba)

    joblib.dump(model, tmp_path / "model.joblib")
    np.testing.assert_array_equal(
        joblib.load(tmp_path / "model.joblib").predict_proba(texts), proba
    )
