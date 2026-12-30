# 0004 — Measuring on real texts

*30 December 2026*

**Goal.** Until now the tests only showed that the code does what it says. This leg asks whether it recognises real
writers, on Reuters C50, nine novels and HC3.

**Built.** Five benchmarks, a script that turns their results into tables and figures, five notebooks, and the
[results](../results.md) page.

**Decisions**

- Every number in the documentation is written by a script. `make_tables.py --check` tells when a table is out of date.
- Results that hurt are published: a detector that wrongly accuses people outside its domain, and a verifier that is right four times out
  of five when it dares to answer.
- The default settings were not touched after seeing test scores.

**What went wrong**

- **The first HC3 benchmark was worthless.** One of its domains had ten human answers long enough to score. It was redesigned to leave
  each of three domains out in turn.
- **HC3 gives the answer away.** Many human answers have a space before each comma, ChatGPT's do not. Scores are therefore also given after
  repairing the spacing and cutting all texts to one length. They fall a lot.
- **The SVM took about 20 seconds per journalist.** With more texts than features, scikit-learn chose the primal solver on its own. The dual
  one took about a second. On a sample of HC3 the primal was the faster of the two, by a second. The dual is now always used, and all
  results with a linear SVM were computed again.
- **The radar chart hid its own labels** behind the points, which nobody saw until a notebook drew it.
- **A map was nearly put at the top of the README** with a caption saying it separates three novelists. It
  does not: Austen and Dickens overlap. It stayed in the notebook that discusses it.

**What surprised us.** On news, 603 character n-grams do as well alone as all 953 columns together. Most of the carefully written feature groups explain
answers; they do not improve them.

**Checked at last.** CI ran what the development machine blocks: mypy on the whole package, and the spaCy tests on Linux.

**Left open.** The transformer has still never been trained. The rest is in the [roadmap](../../ROADMAP.md).
