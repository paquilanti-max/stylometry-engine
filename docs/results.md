# Results

Every table and figure here is written by `python benchmarks/make_tables.py` from the files in
[`benchmarks/results/`](../benchmarks/results). Settings are the package defaults: nothing was tuned on test texts.
Intervals are 95% bootstrap intervals over test texts, or over novels when novels are kept whole. They do not cover
what another training set would have changed.

## 1. Who wrote this news story?

50 journalists, 50 training and 50 test stories each, the official split of Reuters C50. Guessing gives 2%.

<!-- table:reuters -->
| Model | Features | Accuracy (95% interval) | Top 3 | Without repeats | Seconds |
|---|---:|---:|---:|---:|---:|
| `voting` | standard (953) | 64.2% (62.3–65.9) | 82.5% | 64.2% | 894 |
| `svm` | standard (953) | 60.0% (58.0–61.8) | 74.9% | 59.9% | 1073 |
| `svm-rbf` | standard (953) | 59.9% (57.8–61.8) | 82.7% | 59.9% | 30 |
| `xgboost` | standard (953) | 58.2% (56.2–60.0) | 80.1% | 58.2% | 178 |
| `random-forest` | standard (953) | 57.9% (55.9–59.7) | 78.9% | 57.9% | 58 |
| `cosine-delta` | mfw-500 (500) | 57.8% (55.8–59.8) | 82.1% | 57.8% | 2 |
| `cosine-delta` | standard (953) | 56.2% (54.2–58.0) | 78.4% | 56.1% | 2 |
| `svm` | mfw-500 (500) | 53.2% (51.2–55.0) | 71.0% | 53.2% | 264 |
| `eder-delta` | mfw-500 (500) | 43.8% (41.8–45.8) | 69.1% | 43.8% | 2 |
| `delta` | mfw-500 (500) | 41.4% (39.5–43.4) | 68.2% | 41.4% | 2 |
| `delta` | mfw-150 (150) | 37.2% (35.2–39.0) | 60.8% | 37.2% | 2 |
<!-- end -->

![Accuracy per configuration](figures/reuters.png)

"mfw" is the relative frequency of the most frequent words. "standard" is the default pipeline. "Without repeats" leaves out
test stories that also appear in the training half.

**Reading.**

- Voting comes first, at 64%. It is the only model clearly apart from the others on the same features, and takes 15 minutes to train.
- **A formula from the 2000s holds its ground.** Cosine Delta on 500 word frequencies reaches 58% in under two seconds, level with a random forest
  and with XGBoost on twice as many features, and above the SVM on its own 500.
- Our 953 columns do not help Cosine Delta (56%); they do help the SVM (53% to 60%).
- The plain 2002 Delta stays at 37–41%.

**Not shown.** These journalists cover different subjects, so part of every score is topic. Published systems do better on this corpus with
thousands of character n-grams, features that also capture topic; we did not reproduce any of them. Durations were measured with three
processes while other benchmarks ran: treat them as orders of magnitude.

## 2. How much does a careless split flatter a model?

Excerpts of nine novels by three authors, three-fold cross-validation, with default features. Either a novel is kept whole on one side,
or its excerpts are spread at random.

<!-- table:gutenberg -->
| Words per excerpt | Model | Novels kept whole | Novels mixed | Gap (points) |
|---|---:|---:|---:|---:|
| 100 | `cosine-delta` | 66.9% (55.0–80.0) | 73.3% (68.3–77.8) | +6.4 |
| 100 | `svm` | 67.2% (58.0–77.5) | 73.6% (69.2–78.1) | +6.4 |
| 250 | `cosine-delta` | 76.7% (63.6–90.0) | 81.4% (77.2–85.3) | +4.7 |
| 250 | `svm` | 83.3% (74.7–92.2) | 93.1% (90.0–95.6) | +9.7 |
| 500 | `cosine-delta` | 76.4% (60.8–91.7) | 89.2% (85.8–92.5) | +12.8 |
| 500 | `svm` | 84.4% (75.3–93.9) | 96.7% (94.7–98.3) | +12.2 |
| 1000 | `cosine-delta` | 87.2% (78.3–96.4) | 95.0% (92.8–97.2) | +7.8 |
| 1000 | `svm` | 93.6% (88.0–98.6) | 100.0% (100.0–100.0) | +6.4 |
<!-- end -->

![Accuracy against length](figures/gutenberg.png)

**Reading.**

- **Mixing novels adds 5 to 13 points in every row.** With 1,000-word excerpts the SVM looks perfect when novels are mixed. On novels it has
  never seen, it is wrong about once in sixteen. A split at random partly tests whether the model recognises the *book*: its characters, its setting, its
  narrator.
- Length matters as much as the model. At 100 words both models are near 67%; at 1,000 the SVM reaches 94%.

**Not shown.** Three authors and nine novels are very few. Intervals with novels kept whole are wide and, with so few novels, unreliable themselves:
the direction of the gap is consistent, its exact size is not established. The number of excerpts is the same at every length, so longer excerpts
also mean more training text.

## 3. Same author or not?

The verifier learns from 25 Reuters journalists and is questioned on 2,000 pairs by 25 others, half of them by one author.
"Right" counts only the pairs it answered.

<!-- table:verification -->
| Features | ROC AUC | Equal error rate | Calibration error | Answered | Right |
|---|---:|---:|---:|---:|---:|
| mfw-150 | 0.745 | 32.8% | 0.022 | 65.1% | 74.0% |
| mfw-500 | 0.785 | 29.0% | 0.052 | 69.5% | 77.1% |
| standard | 0.802 | 27.6% | 0.045 | 70.2% | 79.4% |
<!-- end -->

**Reading.** This is the hard task, and it shows. With default features the verifier leaves 30% of pairs undecided and is right
on 79% of the others: useful as a hint, not as proof. If it may accuse only 1% of the pairs wrongly, it finds 22% of the true matches.
Its probabilities are honest on average (calibration error under 0.06), because they were calibrated on authors left out.

**Not shown.** Two stories by one journalist often share a beat, so part of this is topic. These are newswire texts of a few hundred
words; nothing here says how it does on messages or essays.

## 4. Was it written by ChatGPT?

HC3, answers of at least 100 words, threshold set for 1% of human texts flagged. Each domain is left out in turn: the detector trains
on the two others, then judges new questions from those two and all the texts of the third. "Repaired and cut" undoes the odd spacing of
human answers in HC3 (`word , word`) and cuts every text to 100 words, because both would give the answer away.

<!-- table:hc3 -->
| Texts | Tested on | ROC AUC | Human texts flagged | ChatGPT texts flagged |
|---|---:|---:|---:|---:|
| raw | same domains (without finance) | 0.996 | 1.8% of 281 | 94.7% of 281 |
| raw | **finance**, never seen | 0.952 | 2.1% of 700 | 58.9% of 700 |
| raw | same domains (without medicine) | 0.995 | 0.3% of 391 | 89.0% of 391 |
| raw | **medicine**, never seen | 0.996 | 1.2% of 333 | 92.5% of 333 |
| raw | same domains (without wiki_csai) | 0.998 | 1.0% of 310 | 98.1% of 310 |
| raw | **wiki_csai**, never seen | 0.930 | 11.6% of 603 | 84.2% of 603 |
| repaired and cut | same domains (without finance) | 0.950 | 1.4% of 281 | 52.0% of 281 |
| repaired and cut | **finance**, never seen | 0.909 | 1.3% of 700 | 34.0% of 700 |
| repaired and cut | same domains (without medicine) | 0.958 | 0.8% of 391 | 56.8% of 391 |
| repaired and cut | **medicine**, never seen | 0.933 | 2.7% of 333 | 30.3% of 333 |
| repaired and cut | same domains (without wiki_csai) | 0.988 | 1.0% of 310 | 71.9% of 310 |
| repaired and cut | **wiki_csai**, never seen | 0.803 | 6.6% of 603 | 37.6% of 603 |
<!-- end -->

![Texts flagged, on known and unknown domains](figures/hc3.png)

The figure shows the repaired and cut texts.

**Reading.**

- On the domains it knows, the false-positive promise holds: 0.3% to 1.8% of human texts flagged, for a target of 1%.
- **On a domain it has never seen, the promise can break.** On computer-science answers, 11.6% of human texts are
  flagged raw, and 6.6% after repair: people wrongly accused seven to twelve times more often than announced. On finance and medicine it stays
  between 1.2% and 2.7%. Nothing in the detector's answer warns the user.
- Repairing and cutting costs a lot. On known domains, detection falls from 89–98% to 52–72%; on unknown ones, to 30–38%. We changed
  spacing and length together, so we cannot say which counts more. Scores on raw HC3 should not be quoted
  as the ability to recognise AI style.

**Not shown.** One generator, ChatGPT in early 2023, unedited, in English. Recent models, paraphrase and texts written by both are
untested here: see the [roadmap](../ROADMAP.md), sections 3 and 5.

## 5. Which features matter?

Linear SVM, macro F1. "Alone" keeps one group. "Removed" is the change, in points, when it goes.

<!-- table:ablation -->
| Group | News: alone | News: removed | Novels: alone | Novels: removed |
|---|---:|---:|---:|---:|
| *all groups* | 84.6% |  | 84.3% |  |
| `lexical` | 26.7% | +0.1 | 56.4% | +0.0 |
| `syntactic` | 11.8% | +0.3 | 44.5% | +0.3 |
| `structural` | 17.2% | +0.3 | 63.4% | -0.9 |
| `vocabulary` | 22.8% | +0.0 | 55.0% | -0.0 |
| `punctuation` | 25.4% | -0.3 | 51.1% | -2.0 |
| `readability` | 18.5% | +0.2 | 63.3% | +0.0 |
| `function_words` | 58.4% | +1.1 | 80.9% | -1.6 |
| `char_ngrams` | 84.2% | -16.3 | 79.8% | +2.4 |
| `ai_markers` | 19.7% | +0.2 | 54.7% | -0.8 |
<!-- end -->

![Ablation on news](figures/ablation_news.png)
![Ablation on novels](figures/ablation_novels.png)

News: the first 20 authors of the training half of Reuters C50, 1,000 stories, five folds. Novels: 360 excerpts of 500 words, three folds,
novels kept whole.

**Reading.**

- **On news, character n-grams do nearly all the work.** Alone they score 84.2%, against 84.6% for everything together. Without them
  the score loses 16 points. They also capture names and subjects, so this is not proof of style.
- **On novels they are not needed.** Function words alone reach 80.9%, and removing the n-grams costs nothing. What works
  depends on the kind of text.
- The seven small groups carry some signal alone (12% to 27% on 20 journalists, where guessing gives 5%), but removing any one of them
  changes the news score by 0.3 points at most. Their use is to explain an answer more than to improve it.

**Not shown.** On novels, every interval is so wide that no difference between "removed" rows means anything. Groups were removed one at a time:
two that carry the same information hide each other. Scores here are higher than in section 1 because there are fewer authors and the folds
mix stories from the same period.

## Reproduce

```
pip install -e ".[boost]"
python benchmarks/reuters_c50.py        # and the four others
python benchmarks/make_tables.py
```

Corpora are downloaded once into `data/external/`. Seeds are fixed, and each result file names the library versions it used.
