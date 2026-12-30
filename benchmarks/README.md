# Benchmarks

Every number quoted in this repository comes from a script here. Each script downloads its corpus
once, runs with a fixed seed and writes `results/<name>.json`, with the versions used.

| Script | Question | Corpus |
|---|---|---|
| `reuters_c50.py` | Which model names the right author among 50? | Reuters C50, official split |
| `gutenberg.py` | How much does splitting novels at random flatter a model? What does length change? | 9 novels, 3 authors |
| `verification.py` | Same author or not, for authors never seen? | Reuters C50, disjoint authors |
| `hc3_detection.py` | Does AI detection survive a change of domain? | HC3 |
| `transformer_c50.py` | Does a fine-tuned DeBERTa do better? **Not run yet**, needs a GPU | Reuters C50, official split |
| `ablation.py` | Which feature groups carry the signal? | Reuters C50 (training half), novels |

```
pip install -e ".[boost]"
python benchmarks/reuters_c50.py
python benchmarks/make_tables.py    # results/*.json -> docs/results.md and figures
```

## Rules

- Settings are the defaults of the package. Nothing is tuned on test data.
- A poor result is kept, and explained in `docs/results.md`.
- Changing a script means rerunning it: a result file and its script are committed together.
