# Roadmap

Written so that a person or a coding agent can take the first unchecked task and finish it without
asking. The working rules are in [AGENTS.md](AGENTS.md); the design is in
[docs/architecture.md](docs/architecture.md).

A task is done when its acceptance criteria hold, the checks pass, its box is ticked and the
[journal](docs/journal/README.md) has an entry. Bad results count: write them down.

## Done

- [x] Foundations: document model, feature and model contracts, CI
- [x] Eleven feature groups, corpus loading, Reuters C50, Gutenberg and HC3
- [x] Delta, SVM, random forest, XGBoost, voting and stacking
- [x] Attribution, verification, AI detection, reports, figures, command line
- [x] Benchmarks on public corpora, documentation, five notebooks

## 1. Repair what we know is wrong

- [ ] **1.1 Inner folds that respect sources.** `SVMModel`, `StackingModel` and `tune_svm` split
  training texts without looking at their source, so their probabilities are too confident when
  several excerpts come from one book.
  - `fit` accepts optional `groups`, passed down by `CrossValidator` and the tasks.
  - A test with one signature word per book fails before the change and passes after it.
  - `benchmarks/gutenberg.py` reports the calibration error before and after.
- [ ] **1.2 British dialogue.** Single-quoted speech is not detected, so dialogue ratios are wrong
  for many British novels.
  - `‘Come in,’ she said` counts as dialogue; `the dogs’ bowls` and `don't` do not.
  - The error rate on 50 hand-labelled paragraphs is in `docs/features.md`.
- [ ] **1.3 A common-word list that owes nothing to a test corpus.** The present one was partly
  built from the training half of Reuters C50.
  - A script rebuilds the list from a source with a documented licence.
  - Reuters results are rerun, and the difference is reported.
- [ ] **1.4 Calibrated Delta probabilities.** They are a softmax over distances today.
  - Out-of-fold calibration as an option; calibration error on Reuters before and after.

## 2. Train the transformer (needs a GPU)

The code exists and its windowing is tested, but **it has never been trained**. Smart App Control
blocks PyTorch on the Windows development machine: use another one, or a hosted GPU.

- [ ] **2.1 First run.** `pip install -e ".[deep]"`, then `python benchmarks/transformer_c50.py --smoke`
  and a run on 5 Reuters authors.
  - The tests in `tests/test_models/test_transformer.py` that need PyTorch pass; they never ran.
  - Training loss falls and accuracy beats chance.
  - The journal gives the hardware and the duration.
- [ ] **2.2 Reuters C50, official split.** Three seeds, with `benchmarks/transformer_c50.py`.
  - `docs/results.md` has its row, with the spread between seeds, time and memory.
- [ ] **2.3 Does it learn topics?** Compare it with the SVM under task 3.1.
- [ ] **2.4 Add it to the ensemble** only if 2.2 shows that it errs on different texts.

## 3. Harder questions

- [ ] **3.1 Topic against style.** Journalists have a beat, and accuracy on Reuters partly rewards
  finding it.
  - A benchmark whose test topics are absent from training.
  - Both accuracies for `cosine-delta`, `svm` and each feature set.
- [ ] **3.2 "I have never seen this kind of text."** A detector's false-positive promise holds only
  for texts like its training ones.
  - `AIDetector` can answer "undecided" out of its domain, from training data alone.
  - `benchmarks/hc3_detection.py` shows human texts flagged and the share abstained.
- [ ] **3.3 Open-set attribution.** Let `AuthorAttributor` answer "none of these authors".
  - Evaluated with 10 Reuters authors hidden from training; the trade-off is a curve.
- [ ] **3.4 Few texts per author.** Reuters accuracy with 1, 2, 5, 10, 25 and 50 texts each.

## 4. More corpora

For each: one loader, one test on a small invented archive, one `network` test, and an entry in
[docs/datasets.md](docs/datasets.md) with licence and known artefacts. Read the terms of the site
first, and never script a download it forbids.

- [ ] **4.1 RAID**: many generators, domains and attacks. Report results for each of them.
- [ ] **4.2 M4**: several languages and generators.
- [ ] **4.3 PAN authorship verification**: check our metrics against the official evaluator.
- [ ] **4.4 Blog Authorship Corpus**: how accuracy falls from 10 to 1,000 authors.

## 5. Recent models and attacks

- [ ] **5.1 Does an old detector age?** Train on HC3 (early 2023), test on newer models.
- [ ] **5.2 Robustness.** Light edits, paraphrase, homoglyphs, texts written by both. Report the
  losses, then the defences.
- [ ] **5.3 Fairness.** False positives on texts by non-native writers, with a corpus whose licence
  allows it. Publish the result whatever it is.

## 6. Reach

- [ ] **6.1 Other languages.** French first: function words, syllables, abbreviations and
  readability formulas move to one module per language. Others are refused, not guessed.
- [ ] **6.2 HTTP service** with FastAPI, in an optional extra: `attribute`, `verify`, `detect`,
  size limits, no text kept, and the warning about accusations in the answer itself.
- [ ] **6.3 PyPI release** through trusted publishing, from a tag. *Needs the owner's account.*
- [ ] **6.4 Documentation site** on GitHub Pages. *Needs the owner's agreement.*
- [ ] **6.5 Speed.** Profile extraction on 10,000 texts, then remove the first bottleneck. Results
  stay identical.
