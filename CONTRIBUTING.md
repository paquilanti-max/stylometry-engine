# Contributing

Thanks for taking a look. Bug reports, corrections, new corpora and disappointing results are all welcome.

## Getting started

```
git clone https://github.com/paquilanti-max/stylometry-engine
cd stylometry-engine
pip install -e ".[dev,boost]"
python -m pytest -m "not slow and not network"
```

[docs/architecture.md](docs/architecture.md) explains how the pieces fit, and how to add a feature or a model.

## Finding something to do

The [roadmap](ROADMAP.md) lists what is missing, and what counts as done for each task. Section 1 is a good
place to start: its tasks are small and need no GPU. For something larger, or an idea that is not listed,
open an issue first so that we can talk it through.

## Making a change

1. Work on a branch, one subject at a time.
2. Write a test that fails, then the code that makes it pass.
3. Run the checks:

   ```
   python -m pytest -m "not slow and not network"
   python -m ruff check . && python -m ruff format --check .
   ```

4. If it closes a roadmap task, tick it. If you learned something on the way, add an entry to the
   [journal](docs/journal/README.md).
5. Open a pull request that says what changed and why.

Commits are small, with imperative messages in English: `Add Burrows' Delta`.

## Rules we care about

- **Never invent a number.** Every result in the docs comes from a script in `benchmarks/` and is stored in
  `benchmarks/results/`. Bad results are published too.
- **No leakage.** Anything learned from data is fitted on training folds only.
- **Honour the contracts** in `features/base.py` and `models/base.py`. Changing them deserves its own pull
  request.
- **One module, one responsibility.**
- **Optional dependencies stay optional.** Import spaCy, XGBoost or PyTorch inside the function that needs
  them, and raise an `ImportError` naming the extra to install.
- **No global state, no network at import time, no silent fallback.**
- Type hints everywhere, Google-style docstrings, comments only for the *why*.

## On Windows

Smart App Control may block the compiled parts of spaCy, mypy and PyTorch. Please leave the protection on:
the tests that need spaCy or PyTorch skip themselves, and CI runs spaCy and mypy on Linux.
