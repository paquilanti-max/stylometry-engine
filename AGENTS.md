# Working on this repository

For humans and coding agents alike.

## Rules

1. **One module, one responsibility.** Work on one file and its test at a time.
2. **Honour the contracts** in `features/base.py` and `models/base.py`. Do not change them in passing.
3. **Never invent a number.** Every result in the docs is produced by a script in `benchmarks/` and
   stored in `benchmarks/results/`. Report bad results too.
4. **No leakage.** Anything learned from data is fitted on training folds only.
5. **Optional dependencies stay optional**: import spaCy, XGBoost, PyTorch inside the function that
   needs them, and raise an `ImportError` naming the extra to install.
6. **No global state, no network at import time, no silent fallback.**
7. Type hints everywhere, Google-style docstrings, comments only for the *why*.
8. Atomic commits, imperative English messages: `Add Burrows' Delta`.

## Loop

1. Take the first unchecked item of `ROADMAP.md`; read its acceptance criteria.
2. Write the failing test, then the code.
3. Run the checks:

   ```
   python -m pytest -m "not slow and not network"
   python -m ruff check . && python -m ruff format --check .
   ```

4. Commit, tick the item, add an entry to `docs/journal/`.

## Known environment limits

On Windows with Smart App Control, the compiled parts of spaCy and mypy may be blocked. Do not
weaken the protection: spaCy tests skip themselves, and CI runs both on Linux.
