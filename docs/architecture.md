# Architecture

How a text becomes an answer, where each piece lives, and how to add one.

```mermaid
flowchart LR
    T[Raw text] --> D[Document<br/>words, sentences, paragraphs]
    D --> F[FeaturePipeline<br/>one column per feature]
    F --> M[StyleModel<br/>probability per author]
    M --> A[Task<br/>answer, confidence, reasons]
    C[Corpus<br/>texts, authors, sources] --> T
    C --> V[CrossValidator]
    F --> V
    M --> V
    V --> R[Report and figures]
```

## Packages

| Package | Responsibility | Knows about |
|---|---|---|
| `document`, `utils` | cut a text into words, sentences, paragraphs | nothing else |
| `features` | turn a document into named numbers | `document` |
| `models` | learn from a matrix, return probabilities | arrays only |
| `data` | load, clean, cut and split corpora | `utils` |
| `evaluation` | cross-validation, metrics, intervals, ablation, reports | `features`; any scikit-learn classifier |
| `tasks` | attribution, verification, detection: what a user calls | everything above |
| `visualization` | figures, from arrays and results | `evaluation` results |
| `cli` | the same tasks from a terminal | everything |

Models never see a text, and features never see a label. That boundary is what lets either be replaced
alone. The transformer is the exception: it declares `input_kind = "text"` and skips the features.

## The two contracts

**`FeatureExtractor`** ([base.py](../src/stylometry/features/base.py)): the same keys in the same order for
every text, finite values only, `0.0` when a quantity is undefined, rates rather than counts. `fit` learns from training
documents; most extractors have nothing to learn.

**`StyleModel`** ([base.py](../src/stylometry/models/base.py)): a scikit-learn classifier whose probabilities
sum to 1, in the order of `classes_`.

Changing either affects every module. Do it in a commit of its own.

## Where leakage is stopped

A stylometry score is easy to inflate by accident. Four mechanisms are built in:

1. **Everything learned is refitted per fold.** Vocabularies, scalers and models live in one scikit-learn
   pipeline, so a held-out text cannot influence them.
2. **Sources stay together.** `Corpus.sources` names the book, thread or question of each text, and grouped splits keep
   them on one side. [Results](results.md) show how much the score rises without this.
3. **Verification holds out authors**, not only texts, when it calibrates its probabilities.
4. **The detector sets its threshold on unseen human texts.**

One hole is known: the inner folds that calibrate the SVM and train the stacking ensemble ignore sources.
See the [roadmap](../ROADMAP.md).

## Adding a feature group

1. Create `src/stylometry/features/<group>.py` with a subclass of `FeatureExtractor` and a unique `name`.
2. Test it alone in `tests/test_features/test_<group>.py`: a value computed by hand, an empty text, a
   one-word text, stable keys.
3. Export it, and add it to `default_extractors()` only if it needs no extra dependency.
4. Describe each feature and its known errors in [features.md](features.md).
5. Run `python benchmarks/ablation.py`. Report what it adds, even if that is nothing.

## Adding a model

1. Subclass `StyleModel`, store constructor arguments unchanged, set `classes_` in `fit`.
2. Register its name in `models/factory.py`: the command line offers it at once, and
   `test_contract.py` fails until you add it there too.
3. Import heavy dependencies inside the methods that need them, and name the extra in the `ImportError`.
4. Compare it with `cosine-delta` in `benchmarks/reuters_c50.py`.

## Decisions worth knowing

The reasons, and the dead ends, are in the [journal](journal/README.md). In short: tokenisation is rule-based so
that results do not depend on a downloaded model; optional dependencies are imported late; nothing falls back
silently, because a detector that quietly drops half its features is worse than one that stops.
