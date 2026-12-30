"""Closed-set attribution on Reuters C50 with its official split."""

import time

from _common import DATA, FEATURE_SETS, SEED, WORKERS, save, summary
from joblib import parallel_config

from stylometry.data.datasets import load_reuters_c50
from stylometry.models import create_model

CONFIGURATIONS = (
    ("mfw-150", "delta"),
    ("mfw-500", "delta"),
    ("mfw-500", "eder-delta"),
    ("mfw-500", "cosine-delta"),
    ("mfw-500", "svm"),
    ("standard", "cosine-delta"),
    ("standard", "svm"),
    ("standard", "svm-rbf"),
    ("standard", "random-forest"),
    ("standard", "xgboost"),
    ("standard", "voting"),
)


def main() -> None:
    """Fit each configuration on the training half and score the test half."""
    started = time.perf_counter()
    train = load_reuters_c50("train", DATA)
    test = load_reuters_c50("test", DATA)
    # The archive repeats some stories; a test story seen in training is not a test.
    seen = {" ".join(text.split()) for text in train.texts}
    kept = [i for i, text in enumerate(test.texts) if " ".join(text.split()) not in seen]
    clean = [i in set(kept) for i in range(len(test))]

    matrices = {}
    for name in dict.fromkeys(features for features, _ in CONFIGURATIONS):
        pipeline = FEATURE_SETS[name]().fit(train.texts)
        matrices[name] = (pipeline.transform(train.texts), pipeline.transform(test.texts))
        print(f"{name}: {matrices[name][0].shape[1]} features", flush=True)

    rows = []
    for features, model_name in CONFIGURATIONS:
        begin = time.perf_counter()
        x_train, x_test = matrices[features]
        model = create_model(model_name, SEED).fit(x_train, train.authors)
        proba = model.predict_proba(x_test)
        row = {
            "features": features,
            "n_features": x_train.shape[1],
            "model": model_name,
            **summary(test.authors, proba, model.classes_),
            "accuracy_without_duplicates": summary(
                [test.authors[i] for i in kept], proba[clean], model.classes_
            )["accuracy"]["estimate"],
            "seconds": round(time.perf_counter() - begin, 1),
        }
        rows.append(row)
        print(
            features, model_name, f"{row['accuracy']['estimate']:.3f}", row["seconds"], flush=True
        )
    payload = {
        "corpus": {
            "name": "Reuters C50, official split",
            "authors": 50,
            "train_texts": len(train),
            "test_texts": len(test),
            "test_texts_also_in_training": len(test) - len(kept),
        },
        "rows": rows,
    }
    save("reuters_c50", payload, started)


if __name__ == "__main__":
    with parallel_config(n_jobs=WORKERS):
        main()
