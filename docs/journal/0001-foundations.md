# 0001 — Foundations

*30 December 2026*

**Goal.** Fix the interfaces first, so that features and models can be built in parallel.

**Decisions**

- `Document` segments a text once; extractors share it. Ten extractors would otherwise tokenise ten times.
- `FeaturePipeline` and `StyleModel` follow scikit-learn conventions. Cross-validation then refits
  everything per fold, which rules out a whole class of leakage bugs.
- Tokenisation is rule-based instead of relying on spaCy: deterministic, fast, and no model download.
  spaCy is only needed for part-of-speech patterns and lives in an optional extra.
- Undefined values are `0.0`, and the pipeline refuses NaN rather than hiding it.

**What went wrong.** On the development machine, Windows application control blocks compiled files of
spaCy and mypy. The protection stays on; both run in CI on Linux instead.
