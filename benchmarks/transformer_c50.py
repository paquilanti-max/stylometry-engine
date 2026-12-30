"""Fine-tuned transformer on Reuters C50, official split.

``--smoke`` checks the whole path on a few texts and one epoch. Its scores mean
nothing, so it writes no result file.
"""

import argparse
import logging
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
from _common import DATA, SEED, save, summary

from stylometry.data.datasets import load_reuters_c50
from stylometry.models import TransformerModel

SMOKE_AUTHORS = 3
SMOKE_TEXTS = 8


def _peak_memory_gb(device: str) -> float | None:
    """Return the most memory tensors held on the GPU since the last call."""
    import torch

    backend = getattr(torch, device.split(":")[0], None)
    if not hasattr(backend, "max_memory_allocated"):
        return None
    peak = float(backend.max_memory_allocated()) / 1e9
    backend.reset_peak_memory_stats()
    return round(peak, 2)


def _device_name(device: str) -> str:
    import torch

    backend = getattr(torch, device.split(":")[0], None)
    if hasattr(backend, "get_device_name"):
        return str(backend.get_device_name())
    return platform.processor()


def _first_texts(authors: list[str]) -> list[int]:
    """Return the first texts of the first authors."""
    kept = sorted(set(authors))[:SMOKE_AUTHORS]
    return [i for name in kept for i in np.flatnonzero(np.array(authors) == name)[:SMOKE_TEXTS]]


def main() -> None:
    """Train once per seed on the training half and score the test half."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="one epoch on a few texts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    parser.add_argument("--data", type=Path, default=DATA, help="folder of the corpora")
    parser.add_argument("--model", help="another hub name or a local folder")
    parser.add_argument("--device", help="cuda, xpu, mps or cpu; found by default")
    options = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("stylometry").setLevel(logging.INFO)

    started = time.perf_counter()
    train = load_reuters_c50("train", options.data)
    test = load_reuters_c50("test", options.data)
    x_train, y_train = list(train.texts), list(train.authors)
    x_test, y_test = list(test.texts), list(test.authors)
    settings: dict[str, Any] = {"device": options.device}
    if options.model:
        settings["model_name"] = options.model
    if options.smoke:
        picked = _first_texts(y_train)
        x_train, y_train = [x_train[i] for i in picked], [y_train[i] for i in picked]
        picked = _first_texts(y_test)
        x_test, y_test = [x_test[i] for i in picked], [y_test[i] for i in picked]
        settings["epochs"] = 1
    # The archive repeats some stories; a test story seen in training is not a test.
    seen = {" ".join(text.split()) for text in x_train}
    clean = np.array([" ".join(text.split()) not in seen for text in x_test])

    rows = []
    for seed in options.seeds:
        begin = time.perf_counter()
        model = TransformerModel(random_state=seed, **settings).fit(x_train, y_train)
        fitted = time.perf_counter()
        proba = model.predict_proba(x_test)
        finished = time.perf_counter()
        row = {
            "features": "raw text",
            "n_features": None,
            "model": "transformer",
            **summary(y_test, proba, model.classes_),
            "accuracy_without_duplicates": summary(
                np.array(y_test)[clean].tolist(), proba[clean], model.classes_
            )["accuracy"]["estimate"],
            "seconds": round(finished - begin, 1),
            "seconds_training": round(fitted - begin, 1),
            "seconds_prediction": round(finished - fitted, 1),
            "seed": seed,
            "settings": {
                key: value
                for key, value in model.get_params().items()
                if key not in ("device", "random_state")
            },
            "device": _device_name(model.device_),
            "peak_memory_gb": _peak_memory_gb(model.device_),
            "loss_per_epoch": model.loss_history_,
        }
        rows.append(row)
        print(row, flush=True)
        if options.smoke:
            continue
        payload = {
            "corpus": {
                "name": "Reuters C50, official split",
                "authors": len(set(y_train)),
                "train_texts": len(x_train),
                "test_texts": len(x_test),
                "test_texts_also_in_training": int((~clean).sum()),
            },
            "rows": rows,
        }
        # After every seed: a run is long, and an interruption must not
        # lose the seeds already done.
        save("transformer_c50", payload, started)


if __name__ == "__main__":
    main()
