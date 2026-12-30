# 0003 — Models, evaluation, tasks and command line

*30 December 2026*

**Goal.** Go from a table of features to an answer someone can question: models, honest evaluation,
the three tasks, figures and a command line. The feature extractors were being written at the same
time on another branch.

**Decisions**

- Delta was built first. It is the baseline every other model has to beat.
- Probabilities of the SVM come from out-of-fold calibration. The `probability=True` switch of
  scikit-learn is deprecated.
- The detector's threshold is set by a false-positive rate, not by accuracy: wrongly accusing a
  person is the costly error. It refuses to promise 1% from fewer than 99 human texts.
- Verification may answer "undecided", and is calibrated on authors its features never saw.
- Texts from one source stay in one fold as soon as the corpus names its sources.
- Figures use at most 3 colours. With more authors, each one gets a panel: no larger set we tried
  stayed safe for colour-blind readers in every pairing.
- The command line answers in JSON on request and exits with 1 for bad data, 2 for misuse.

**What went wrong**

- The ablation crashed at once: a feature group can be constant on its own, and Delta treated that
  as an error. It now warns and declares every author equally likely.
- The leakage test of the verifier failed for a silly reason. Authors were named `author0`,
  `author1`..., and the tokenizer drops digits, so their signature words were identical. The test was wrong,
  not the code.
- The first transformer draft cut token sequences by hand. The tokenizer already does it, special
  tokens included, so that code was thrown away.
- The first distribution figure used an option that only exists in Matplotlib 3.10, while the project
  accepts 3.8. It now draws its own quartile bars.

**Not verified**

- The transformer has never been trained: there is no PyTorch on the development machine.
- mypy is blocked there too, so types are only checked once CI runs on this code.
- Tests use synthetic authors. They show that the code does what it says, not that it recognises
  real writers. That is the job of the benchmarks.
