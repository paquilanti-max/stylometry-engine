"""Fine-tuned transformer classifier over raw text (optional extra ``deep``)."""

from typing import Any, ClassVar, Literal, Self

import numpy as np

from stylometry._types import FloatArray, LabelArray
from stylometry.models.base import StyleModel


def average_chunks(probabilities: FloatArray, owners: LabelArray, n_texts: int) -> FloatArray:
    """Average chunk probabilities per text; ``owners[i]`` is the text of chunk ``i``."""
    totals = np.zeros((n_texts, probabilities.shape[1]))
    np.add.at(totals, owners, probabilities)
    counts = np.bincount(owners, minlength=n_texts)
    if (counts == 0).any():
        raise ValueError("every text needs at least one chunk")
    result: FloatArray = totals / counts[:, None]
    return result


def _check_texts(X: Any) -> list[str]:
    if isinstance(X, str):
        raise TypeError("expected a sequence of texts, got a single string")
    texts = list(X)
    if not texts or not all(isinstance(text, str) for text in texts):
        raise ValueError("expected a non-empty sequence of strings")
    return texts


def _import_deep_stack() -> tuple[Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as error:
        raise ImportError(
            "TransformerModel needs PyTorch and Transformers: pip install 'stylometry-engine[deep]'"
        ) from error
    return torch, transformers


class TransformerModel(StyleModel):
    """Sequence classifier fine-tuned end to end.

    Long texts are cut into overlapping windows of ``max_length`` tokens. Each
    window is a training example carrying its text's label, weighted so that
    every text counts the same whatever its length; at prediction time the
    window probabilities are averaged.

    Fitting downloads ``model_name`` from the Hugging Face hub unless it is a
    local folder or already cached.

    Args:
        model_name: Hub name or local folder of the pretrained encoder.
        max_length: Window size in tokens, special tokens included.
        stride: Tokens shared by two consecutive windows.
        epochs: Passes over the training windows.
        batch_size: Windows per step.
        learning_rate: Peak AdamW learning rate.
        weight_decay: AdamW weight decay.
        warmup_ratio: Share of the steps used to ramp the learning rate up.
        max_grad_norm: Gradient clipping threshold.
        device: PyTorch device; ``None`` picks CUDA, then MPS, then the CPU.
        random_state: Seed of the new classification head and of the batches.
    """

    input_kind: ClassVar[Literal["features", "text"]] = "text"

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        max_length: int = 512,
        stride: int = 64,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.1,
        max_grad_norm: float = 1.0,
        device: str | None = None,
        random_state: int = 0,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.stride = stride
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> Self:
        """Fine-tune the encoder on raw texts.

        Raises:
            ImportError: If PyTorch or Transformers is missing.
        """
        texts = _check_texts(X)
        labels = np.asarray(y)
        if len(labels) != len(texts):
            raise ValueError(f"{len(texts)} texts but {len(labels)} labels")
        classes, encoded = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("training needs at least 2 classes")
        if not 0 <= self.stride < self.max_length:
            raise ValueError("need 0 <= stride < max_length")
        torch, transformers = _import_deep_stack()

        self.classes_: LabelArray = classes
        self.device_ = self.device or self._best_device(torch)
        torch.manual_seed(self.random_state)
        self.tokenizer_ = transformers.AutoTokenizer.from_pretrained(self.model_name)
        # .float(): recent releases load the checkpoint's own dtype, and half
        # precision weights make plain AdamW unstable.
        self.network_ = (
            transformers.AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=len(classes)
            )
            .float()
            .to(self.device_)
        )
        chunks, owners = self._chunks(texts)
        self._train(torch, transformers, chunks, owners, encoded)
        return self

    def predict_proba(self, X: Any) -> FloatArray:
        """Return window probabilities averaged per text."""
        texts = _check_texts(X)
        if not hasattr(self, "network_"):
            raise RuntimeError("fit the model before predicting")
        torch, _ = _import_deep_stack()
        chunks, owners = self._chunks(texts)
        self.network_.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(chunks), self.batch_size):
                batch = self._collate(chunks[start : start + self.batch_size])
                logits = self.network_(**batch).logits
                outputs.append(torch.softmax(logits.double().cpu(), dim=-1).numpy())
        return average_chunks(np.concatenate(outputs), owners, len(texts))

    def _train(
        self, torch: Any, transformers: Any, chunks: list[list[int]], owners: Any, encoded: Any
    ) -> None:
        targets = torch.as_tensor(encoded[owners], dtype=torch.long, device=self.device_)
        per_text = 1.0 / np.bincount(owners)[owners]
        weights = torch.as_tensor(
            per_text / per_text.mean(), dtype=torch.float32, device=self.device_
        )
        optimizer = torch.optim.AdamW(
            self.network_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        steps = self.epochs * -(-len(chunks) // self.batch_size)
        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer, int(self.warmup_ratio * steps), steps
        )
        order = np.random.default_rng(self.random_state)
        self.loss_history_: list[float] = []
        self.network_.train()
        for _ in range(self.epochs):
            shuffled = order.permutation(len(chunks))
            total = 0.0
            for start in range(0, len(chunks), self.batch_size):
                picked = shuffled[start : start + self.batch_size].tolist()
                logits = self.network_(**self._collate([chunks[i] for i in picked])).logits
                losses = torch.nn.functional.cross_entropy(
                    logits, targets[picked], reduction="none"
                )
                loss = (losses * weights[picked]).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network_.parameters(), self.max_grad_norm)
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(picked)
            self.loss_history_.append(total / len(chunks))

    def _chunks(self, texts: list[str]) -> tuple[list[list[int]], LabelArray]:
        encoded = self.tokenizer_(
            texts,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
        )
        # Only the Rust tokenizers return every window; the others would
        # silently drop the end of long texts.
        if "overflow_to_sample_mapping" not in encoded:
            raise RuntimeError(f"{self.model_name} has no fast tokenizer, which chunking needs")
        return list(encoded["input_ids"]), np.asarray(encoded["overflow_to_sample_mapping"])

    def _collate(self, chunks: list[list[int]]) -> Any:
        batch = self.tokenizer_.pad({"input_ids": chunks}, padding=True, return_tensors="pt")
        return batch.to(self.device_)

    @staticmethod
    def _best_device(torch: Any) -> str:
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"
