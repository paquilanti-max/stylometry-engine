# Stylometry Engine

[![CI](https://github.com/paquilanti-max/stylometry-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/paquilanti-max/stylometry-engine/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Who wrote this, and was it a person?** A Python library and command line that name the likely
author of a text, compare two texts, and spot AI writing. Answers come with their reasons, and
every score below can be reproduced with one script.

- **Attribution**: which of these known authors wrote it?
- **Verification**: did the same person write both? "Undecided" is a possible answer.
- **AI-text detection**: with a false-positive rate you choose, measured on human texts.

## Try it

```
git clone https://github.com/paquilanti-max/stylometry-engine
cd stylometry-engine
pip install -e .
python examples/quick_start.py
```

It runs offline in a few seconds, on a small sample of public-domain novels shipped with the repository.

From a terminal:

```
stylometry evaluate --corpus data/sample/three_authors --folds 3
stylometry train --corpus data/sample/three_authors --output authors.model
stylometry attribute --model authors.model my_text.txt
```

A corpus is a folder with one subfolder per author, or a CSV or JSON file.

From Python:

```python
from stylometry.data.loaders import load_directory
from stylometry.tasks import AuthorAttributor

corpus = load_directory("data/sample/three_authors")
attributor = AuthorAttributor(evidence_size=5).fit(corpus.texts, corpus.authors)

answer = attributor.predict([open("my_text.txt", encoding="utf-8").read()])[0]
print(answer.author, answer.probability)
for item in answer.evidence:
    print(item.feature, item.weight)
```

## What it scores

- **Who wrote it, out of 50 journalists?** The first answer is right 64% of the time with the best model (voting), where guessing gives 2%.
  Cosine Delta, a classic formula trained in under two seconds, reaches 58%.
- **Same author or not?** On journalists it has never seen, it declines to answer 30% of the time, and is right 79% of the time when it answers.
- **ChatGPT or a person?** On familiar subjects, 52% to 72% of ChatGPT answers are caught from 100 words, with 0.8% to 1.4% of people wrongly
  flagged. (On the raw corpus it is 89% to 98%, but there odd spacing gives the human answers away.) On an unfamiliar subject,
  **up to 6.6% of people were wrongly flagged** (11.6% raw).

![Accuracy of each model on Reuters C50](docs/figures/reuters.png)

All tables, with their intervals, their protocol and what they do not show: **[docs/results.md](docs/results.md)**.

## What is inside

| | |
|---|---|
| **Features** | 11 groups, about 950 columns by default: words, syntax, structure, vocabulary, punctuation, readability, function words, character n-grams, AI markers; most frequent words and parts of speech on request |
| **Models** | Burrows' Delta and two variants, SVM, random forest, XGBoost, voting, stacking. A DeBERTa classifier is written but **not trained yet** |
| **Evaluation** | cross-validation that keeps each book on one side, bootstrap intervals, calibration, ablation, Markdown and JSON reports |
| **Corpora** | Reuters C50, Project Gutenberg, HC3, or your own files |

Optional extras: `boost` (XGBoost), `pos` (spaCy), `deep` (PyTorch and Transformers), `notebooks`.

## Read before you trust an answer

- **Never use a detection as the only evidence against a person.** The false-positive rate holds for human
  texts like the training ones, and our own measurements show it breaking on another kind of text.
- Attribution always names someone. If the true author may be missing from the candidates, use verification.
- Style is mixed with topic. Part of any score on news stories comes from what each journalist covers.
- English only for now. Short texts are unreliable.

## Learn more

| | |
|---|---|
| [Architecture](docs/architecture.md) | how the pieces fit, and how to add a feature or a model |
| [Features](docs/features.md), [models and tasks](docs/models.md), [datasets](docs/datasets.md) | what each one measures, assumes and gets wrong |
| [Results](docs/results.md), [research notes](docs/research.md) | measurements, and the papers behind them |
| [Journal](docs/journal/README.md) | how it was built, dead ends included |
| [Notebooks](notebooks) | five guided tours, with their outputs |
| [Roadmap](ROADMAP.md) | what is missing, as tasks with acceptance criteria |

## Contribute

Help is welcome. The [roadmap](ROADMAP.md) lists what is left to do, and [CONTRIBUTING.md](CONTRIBUTING.md)
explains how to get started.

```
pip install -e ".[dev,boost]"
python -m pytest -m "not slow and not network"
python -m ruff check . && python -m ruff format --check .
```

MIT licence. The corpora keep their own: see [docs/datasets.md](docs/datasets.md).
