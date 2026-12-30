# Research notes

The papers this project builds on, what we took from each, and where we depart from them. Only references whose
details we checked are listed with an identifier.

## Attribution

| Work | What we use |
|---|---|
| Burrows (2002), *'Delta': a measure of stylistic difference and a guide to likely authorship*, Literary and Linguistic Computing | z-scored frequencies of common words, nearest author profile |
| Smith and Aldridge (2011), *Improving authorship attribution: optimizing Burrows' Delta method* | the cosine variant, our reference baseline |
| Eder, Rybicki and Kestemont (2016), *Stylometry with R*, [10.32614/RJ-2016-007](https://doi.org/10.32614/RJ-2016-007) | the rank-weighted variant; our weights differ by a constant, see [models.md](models.md) |
| Evert et al. (2017), *Understanding and explaining Delta measures for authorship attribution*, [10.1093/llc/fqx023](https://doi.org/10.1093/llc/fqx023) | why normalising profiles, as the cosine does, helps |
| Houvardas and Stamatatos (2006), *N-gram feature selection for authorship identification*, [10.1007/11861461_10](https://doi.org/10.1007/11861461_10) | the Reuters C50 task, and character n-grams as features |

## Learning methods

Cortes and Vapnik (1995), *Support-vector networks*, [10.1007/BF00994018](https://doi.org/10.1007/BF00994018).
Breiman (2001), *Random forests*, Machine Learning 45(1). Chen and Guestrin (2016), *XGBoost*, KDD.
He, Gao and Chen (2021), *DeBERTaV3*, [arXiv:2111.09543](https://arxiv.org/abs/2111.09543).

## AI-text detection

| Work | What we use |
|---|---|
| Guo et al. (2023), *How close is ChatGPT to human experts?*, [arXiv:2301.07597](https://arxiv.org/abs/2301.07597) | the HC3 corpus |
| Liang et al. (2023), *GPT detectors are biased against non-native English writers*, [arXiv:2304.02819](https://arxiv.org/abs/2304.02819) | the reason for our warnings: seven detectors wrongly flagged about 61% of 91 TOEFL essays on average |

Our own measurements point the same way: a false-positive rate promised on one kind of text does not carry over
to another ([results.md](results.md)).

## Open questions this code can help with

1. **Topic or style?** Reuters journalists have a beat. How much accuracy survives when the test topics are new?
2. **How short is too short?** Our curve stops at 100 words and three novelists.
3. **Do hand-made features age better than a transformer** when the generating model changes?
4. **Can a detector say "I have never seen this kind of text"** instead of applying a threshold that no longer holds?

Each is a task in the [roadmap](../ROADMAP.md).
