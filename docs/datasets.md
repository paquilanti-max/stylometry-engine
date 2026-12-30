# Datasets

Only the small sample is in the repository. The rest is downloaded on first use to `data/external/`,
which git ignores, and checked against a SHA-256 recorded in the code. Nothing is downloaded on import.
If the connection drops, call the loader again: finished files are kept.

| Loader | Content | Licence |
|---|---|---|
| `load_directory("data/sample/three_authors")` | 30 excerpts, 3 authors | public domain |
| `load_gutenberg()` | 9 whole novels, the same 3 authors | public domain |
| `load_reuters_c50(split)` | 50 journalists, 50 stories each per half | CC BY 4.0 |
| `load_hc3(subsets)` | answers by people and by ChatGPT | CC BY-SA 4.0, stricter for some subsets |

All return a `Corpus`: `texts`, `authors` and `sources`, plus `load_csv` and `load_json` for your own data.
`sources` says which texts belong together (chunks of one novel, answers to one question). Split with
`group_split` to keep them on one side; `stratified_split` ignores them.

## Sample: three authors

See [its README](../data/sample/three_authors/README.md). For trying the tools and for tests, not for
measuring anything.

## Project Gutenberg

- **Source.** The mirror `gutenberg.pglaf.org`. The main site forbids automated downloads; do not point
  the loader at it. The mirror is slow: allow a few minutes the first time.
- **Cleaning.** Boilerplate and front matter are removed. Transcribers disagree on `--` or `—`, straight
  or curly quotes, `_italics_`; all books are brought to one convention, otherwise a model learns the
  transcriber. Chapter headings remain.
- **Known defect.** Number 1342 (*Pride and Prejudice*) is an illustrated edition, with a printer's note
  at the very end.
- **Changing files.** Project Gutenberg corrects its texts, which breaks the checksum. The error is
  deliberate; `allow_changed=True` accepts the new version, and results may differ slightly.

`GutenbergBook(number, author, title, opening, sha256)` describes any other book.

## Reuters C50

- **Source.** [UCI repository](https://archive.ics.uci.edu/dataset/217/reuter+50+50), Zhi Liu, CC BY 4.0.
- **Content.** 5,000 stories: 50 authors, 50 for training and 50 for testing each. The split is the
  official one.
- **Limits.** All stories are about business and industry, but journalists tend to have a beat: part of
  what identifies them may be topic, not style. Newsroom editing may also blur individual habits.

## HC3

- **Source.** [Hello-SimpleAI/HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3), English part, at
  a pinned revision. Guo et al., 2023, [arXiv:2301.07597](https://arxiv.org/abs/2301.07597).
- **Licence.** The card says CC BY-SA 4.0 and lets stricter source licences prevail:

  | Subset | Licence given for the source |
  |---|---|
  | `reddit_eli5` | BSD |
  | `open_qa` | "PWC Custom" (WikiQA) |
  | `wiki_csai` | CC BY-SA |
  | `medicine` | unknown |
  | `finance` | unknown (FiQA) |

  Check them yourself before any use beyond research. No HC3 text is shipped here.
- **Limits, and they are serious.**
  - One model, ChatGPT as of early 2023. A detector that works here may fail on any other.
  - Human answers of `reddit_eli5` are pre-tokenised, with spaces before punctuation. ChatGPT's are not.
    Telling them apart is trivial and proves nothing, so this subset must be asked for by name.
  - Human answers come from existing forums and reference texts, ChatGPT's from a chat session.
    Length, tone and layout differ for reasons unrelated to who, or what, wrote them.

## Synthetic authors

`make_synthetic_corpus` generates artificial authors with controlled habits. It checks that the code
works. A score obtained on it is not a result.

## Adding a dataset

1. Read the licence at the source, not on a third-party page, and write down what it says.
2. Pin a version and record its SHA-256.
3. Fill in `sources` so that related texts cannot be separated.
4. Look at raw texts from each class. If something other than style separates them, say it here.
5. Test the download once for real, under the `network` marker.
