# 0002 — Features and data

*30 December 2026*

**Goal.** Turn a text into numbers worth learning from, and get corpora to learn on, with their
licences and their traps written down.

**Built.** Eleven extractors ([features.md](../features.md)); loaders, cleaning, chunking and splits;
downloads of Project Gutenberg, Reuters C50 and HC3 ([datasets.md](../datasets.md)); a sample corpus of
thirty excerpts; word lists of our own.

**Decisions**

- A text carries its *source* (the novel, the question) along with its author. Chunks of one novel on
  both sides of a split let a model win by recognising character names; `group_split` prevents it.
- Heuristics instead of a parser for clauses and passives, with their known errors documented. Only
  part-of-speech patterns need spaCy, and `default_extractors()` never includes them silently.
- The most frequent words are not in the default set: they follow the topic. Fixed function words are.
- Our own list of common words, since the published Dale-Chall list is not ours to ship. The score based
  on it is called `dale_chall_approx`. The evaluated novels, the test half of C50 and HC3 were kept out
  of it.
- No typo ratio. We could not find an honest one: it would flag names, dialect and non-native writers.
- `surprisal_variance` comes from word frequencies, and says so. It is not perplexity.

**What went wrong**

- *Project Gutenberg's rules.* We fetched 21 books from the main site with curl: nine before reading its
  policy, and twelve more in the very command that displayed it. The policy forbids automated access.
  We stopped, and the loader uses an official mirror. Read the terms first.
- *Transcribers have a style too.* Some novels came with `--` and straight quotes, others with em dashes
  and curly quotes. The punctuation features would have told editions apart and called it authorship.
  All novels are now brought to one convention. We noticed only by looking at raw texts.
- *HC3 has a giveaway.* Human answers in `reddit_eli5` have spaces before punctuation; ChatGPT's do not.
  Any detector shines on it. The subset is not loaded unless asked for.
- *Connections reset, and still do.* The HC3 download fails at random with error 10054 on the
  development machine. curl fails as well, over IPv6 only (8 successes out of 12, against 12 out of 12
  over IPv4), so the fault is in the network and not in our code. Six retries per file help without
  curing it: after three clean runs we thought it was solved, then three of the next seven runs of the
  network test failed. Files already downloaded are kept, so calling the loader again resumes.
- *"It's" was a rare word.* The common-word list leaves out forms in `'s`, so the first version of
  `rare_word_ratio` counted "it's" and "she's" as rare vocabulary. A test about function words showed it.
  That test first had an arbitrary threshold (95 % of them among the 3,000 most common words; we got
  93 %). Rather than lowering the number, we replaced it with what we actually need: no function word is
  ever rare.
- *spaCy could not run here*, blocked by Windows application control, which stays on. Part-of-speech
  patterns were tested with a fake tagger; the test with the real one skips itself, and has yet to run
  in CI. Neither has mypy.

**Left open**

- No measure yet of which groups help. That takes an ablation study on whole novels and on C50.
- Several columns are nearly redundant (the readability scores, Yule's K with Simpson's index). Harmless
  for trees, less so for unregularised linear models.
- British single-quoted dialogue is not detected.
- The common-word list leans towards old books and business news. Modern informal writing will look
  richer in rare words than it is.
