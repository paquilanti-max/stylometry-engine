# Models and tasks

What each model does, where it comes from, what it assumes, and when not to trust it.
No accuracy is quoted here: measured results come from the scripts in `benchmarks/`.

## Choosing a model

| Name (`--model`) | Input | Explains its answer | Start here when |
|---|---|---|---|
| `delta`, `cosine-delta`, `eder-delta` | features | yes, per feature | texts are long and authors have few texts |
| `svm` (default) | features | yes, per feature | general use |
| `svm-rbf` | features | no | you suspect non-linear boundaries and have data to spare |
| `random-forest`, `xgboost` | features | overall importances only | few, dense features and many texts |
| `voting`, `stacking` | features | no | single models make different errors |
| `transformer` | raw text | no | many texts per author, and a GPU |

Always compare against `cosine-delta`. A complex model that does not beat it is not worth its cost.

All models follow `StyleModel` (`fit`, `predict`, `predict_proba`, `classes_`). They only choose
among the authors they were trained on.

## Burrows' Delta

**Method.** Standardise each feature over the training texts, average the texts of each author into
a profile, and pick the profile nearest to the questioned text. `burrows` uses the mean absolute
difference of z-scores, `cosine` the cosine distance, and `eder` weights frequent words more.

**Reference.** Burrows (2002), *'Delta': a measure of stylistic difference and a guide to likely
authorship*. Evert et al. (2017), *Understanding and explaining Delta measures for authorship
attribution*, on why the cosine variant tends to do better. Smith and Aldridge (2011),
*Improving authorship attribution: optimizing Burrows' Delta method*, introduced the cosine variant.
Eder's variant comes from the `stylo` package (Eder, Rybicki and Kestemont, 2016, *Stylometry with
R*). Its code weights rank `i` by `(n - i + 2) / n` and ours by `(n - i + 1) / n`: rankings are close,
distances are not interchangeable.

**Assumes** that features are relative frequencies of common words (`mfw`). `eder` ranks them by
their mean over the training texts, which makes no sense for other kinds of features.

**Limits.** Weak on short texts. Its probabilities are a softmax over distances: they rank the
authors and are *not* calibrated. If every feature is constant, it warns and gives all authors the
same probability.

## Support vector machine

**Method.** Scale features, separate authors with the widest margin (each against the rest for the
linear kernel, pair by pair for RBF), then turn margins into probabilities with a sigmoid fitted
out of fold.

**Reference.** Cortes and Vapnik (1995), *Support-vector networks*. Platt (1999), *Probabilistic
outputs for support vector machines*.

**Assumes** features on comparable scales, which the built-in scaler provides, fitted on training data only.

**Limits.** Needs at least 2 texts per author. Calibration folds ignore sources: when several
excerpts come from one book, probabilities are too confident. `tune_svm` picks `C` and `gamma` by
cross-validation on the data it receives, so give it training data only.

## Random forest and XGBoost

**Method.** Many decision trees, averaged (forest) or added one after the other to correct the
previous ones (boosting).

**Reference.** Breiman (2001), *Random forests*. Chen and Guestrin (2016), *XGBoost: a scalable tree
boosting system*.

**Assumes** little: scaling does not matter.

**Limits.** Stylometry often has more features than texts, which suits linear models better.
Importances are computed on training data and shared between correlated features: they describe the
model, not the author.

## Ensembles

**Method.** `voting` averages the probabilities of its members, or counts their votes. `stacking`
trains a logistic regression on predictions its members made out of fold. The named presets combine
the SVM, the random forest and cosine Delta.

**Reference.** Wolpert (1992), *Stacked generalization*.

**Assumes** members that err differently.

**Limits.** Stacking fits every member several times, and needs at least 3 texts per author when an SVM
is a member. Its folds ignore sources, like those of the SVM.

## Fine-tuned transformer

**Method.** Cut texts into overlapping windows, fine-tune a pretrained encoder (DeBERTa-v3 by
default) on them, and average the window probabilities of each text.

**Reference.** He, Gao and Chen (2021), *DeBERTaV3*.

**Assumes** the `deep` extra, network access on first use, and in practice a GPU.

**Limits.** It learns topics as readily as style: only trust it on texts whose topics differ from the training
ones. **Training has never been run in this project yet**: Smart App Control blocks PyTorch on the
development machine. Windowing, averaging, device choice and saving are tested with stand-ins; the tests on a real
small network are written but have not run.

## Tasks

### Attribution: which of these authors?

`AuthorAttributor` returns ranked candidates and, for Delta and the linear SVM, the features that
weighed most. The true author is assumed to be among the candidates. If they may not be, use verification.

### Verification: same author or not?

`AuthorVerifier` compares standardised features by cosine similarity and calibrates the similarity
on pairs whose authors were held out. It answers "undecided" when its confidence is under
`min_confidence`.

- It needs at least 4 authors, and pairs from one source are left out.
- The reported calibration quality is measured on the pairs that fitted the two calibration
  parameters, so it is slightly optimistic.
- Several known texts are averaged, while calibration uses single pairs. The probability is then approximate.

### AI-text detection

> **Never use a detection as the only evidence against a person.** Detectors fail on paraphrased
> text, on models they have not seen, and on people whose style differs from the training texts.
> Liang et al. (2023), *GPT detectors are biased against non-native English writers*, found
> detectors flagging many essays by non-native speakers.

`AIDetector` flags a text only above a threshold set so that about `target_fpr` of human texts
exceed it, from scores of human texts the model had not seen. It answers "undecided" under
`min_words` words.

- The default rate of 1% needs at least 99 human texts. With fewer, it refuses instead of guessing.
- The rate holds for human texts like those of the training corpus, and for no others.
- The threshold comes from models trained on part of the data, and applies to one trained on all of
  it. The guarantee is therefore approximate.

## Evaluation

`CrossValidator` refits features, scaler and model in each fold. Pass `groups` (book, thread,
source) whenever several texts share one: otherwise the model can recognise the book instead of the
author. The command line does this when the corpus names its sources.

Intervals come from a bootstrap over texts, or over groups when given. They cover the choice of test
texts, not the variation caused by another training set. With fewer than 10 groups they are
unreliable, and a warning says so.

`run_ablation` measures each feature group alone and removed. Two groups carrying the same
information both look useless when removed one at a time: read the "only" rows too.

## Saved models

Task objects have `save(path)` and `load(path)`.

> **Loading a saved model can run any code it contains.** Only load files you made or trust. The
> version check catches mistakes, not attacks.

Files are tied to the exact versions of this package and scikit-learn that wrote them. Keep the
corpus and the command, and retrain after an upgrade.
