# Features

What each extractor measures, how, and where it goes wrong. Columns are named `<group>__<feature>`.

```python
from stylometry.features import FeaturePipeline, default_extractors

pipeline = FeaturePipeline(default_extractors())
matrix = pipeline.fit_transform(texts)
names = pipeline.get_feature_names_out()
```

| Group | Class | Columns | Learns from data | In the defaults |
|---|---|---|---|---|
| `lexical` | `LexicalExtractor` | 11 | no | yes |
| `syntactic` | `SyntacticExtractor` | 10 | no | yes |
| `structural` | `StructuralExtractor` | 10 | no | yes |
| `vocabulary` | `VocabularyExtractor` | 12 | no | yes |
| `punctuation` | `PunctuationExtractor` | 12 | no | yes |
| `readability` | `ReadabilityExtractor` | 8 | no | yes |
| `function_words` | `FunctionWordExtractor` | 275 | no | yes |
| `char_ngrams` | `CharNgramExtractor` | up to 603 | yes | yes |
| `ai_markers` | `AiMarkerExtractor` | 12 | no | yes |
| `mfw` | `MostFrequentWordExtractor` | up to 150 | yes | no: follows the topic |
| `pos` | `PosPatternExtractor` | up to 120 | yes | `with_pos=True`, needs spaCy |

`default_extractors()` depends on its arguments only. It never adds or drops a group according to what
is installed, so two machines produce the same columns.

## Rules that hold everywhere

- **Rates, not counts.** The one exception is `structural__paragraph_count`.
- **Undefined is `0.0`**: an empty text gives zeros everywhere. Zero can therefore mean "none" or "not
  measurable".
- **Standard deviations** are population ones (divided by n). CV is the standard deviation over the mean.
- **English only.** Word lists, syllables, contractions and clauses assume English.
- **Short texts are noisy.** Below a few hundred words most of these values say more about the passage
  than about the author.
- Everything is a **heuristic on tokens**, except `pos`. Errors are tolerable when they affect all texts
  alike, and harmful when they depend on the genre or the transcription.

N is the number of words, V the number of distinct words (ignoring case), S the number of sentences.

## `lexical`

| Feature | Definition | Limits |
|---|---|---|
| `avg_word_length`, `word_length_std` | characters per word | driven by genre as much as by author |
| `short_word_ratio`, `long_word_ratio` | share of words of ≤ 3, ≥ 10 characters | |
| `avg_syllables_per_word` | rule-based syllable count | wrong on some irregular words |
| `monosyllabic_ratio`, `polysyllabic_ratio` | share with 1, ≥ 3 syllables | same |
| `uppercase_word_ratio` | share of all-capital words of 2+ letters | acronyms and shouting are the same |
| `capitalized_word_ratio` | share starting with a capital | rises with names and short sentences |
| `numeric_token_ratio` | share starting with a digit | topic |
| `contraction_ratio` | share ending in `n't`, `'s`, `'re`, `'ve`, `'ll`, `'d`, `'m` | counts possessives |

## `syntactic`

| Feature | Definition | Limits |
|---|---|---|
| `avg_sentence_length`, `sentence_length_std` | words per sentence | depends on sentence splitting; dialogue shortens |
| `short_sentence_ratio`, `long_sentence_ratio` | share with ≤ 8, ≥ 30 words | |
| `question_ratio`, `exclamation_ratio` | share ending in `?`, `!`, closing quotes ignored | |
| `avg_clause_count` | 1 + subordinators + semicolons + coordinators directly followed by a subject pronoun | misses "and Anna left"; counts "after" and "before" used as prepositions |
| `subordination_ratio` | share of sentences with a subordinator | "that" and "as" left out as too ambiguous, so it is an underestimate |
| `sentence_opening_diversity` | probability that two sentences open with different words, 1 − Σnᵢ(nᵢ−1) / S(S−1) | noisy under about ten sentences |
| `passive_voice_ratio` | share of sentences with a form of *be*, at most two adverbs, then a word in *-ed* or an irregular participle | counts adjectives ("was tired"), misses "got fired" |

## `structural`

| Feature | Definition | Limits |
|---|---|---|
| `paragraph_count` | number of paragraphs | **leaks text length**; compare texts of similar size or drop it |
| `avg_paragraph_length`, `paragraph_length_std` | words per paragraph | needs blank lines to survive in the source |
| `avg_sentences_per_paragraph` | | |
| `has_bullet_points`, `has_numbered_lists` | 1 if at least two such lines | a lone line is taken for dialogue or an initial |
| `has_headers` | 1 for a Markdown header or a line entirely in bold | plain-text headings are missed |
| `dialog_ratio` | share of paragraphs opening with a double quote or a dash | |
| `quote_ratio` | share of words inside double quotes; an unclosed quote runs to the end of its paragraph | British single quotes are missed |
| `parenthetical_ratio` | share of words inside parentheses | nested ones count once |

Layout is the first thing an editor, a web page or a file conversion destroys. A model relying on this
group may be recognising the source of the file.

## `vocabulary`

Vᵢ is the number of words occurring exactly i times, nₖ the count of word k.

| Feature | Formula | Reading |
|---|---|---|
| `type_token_ratio` | V / N | falls mechanically as texts get longer |
| `mattr` | mean V/50 over all runs of 50 words | variety, robust to length |
| `hapax_legomena_ratio` | V₁ / V | words used once |
| `hapax_dislegomena_ratio` | V₂ / V | words used twice |
| `yules_k` | 10⁴ (Σ i²Vᵢ − N) / N² | repetition; higher is poorer |
| `simpsons_diversity` | 1 − Σ nₖ(nₖ−1) / N(N−1) | probability that two words differ |
| `honores_r` | 100 ln N / (1 − V₁/V) | higher is richer; 0 if every word is a hapax |
| `brunets_w` | N^(V^−0.165) | lower is richer; some authors use 0.172 |
| `function_word_ratio` | share of words in our list of function words | |
| `content_word_ratio` | share of the others, numbers excluded | almost 1 minus the previous one: redundant in linear models |
| `rare_word_ratio` | share of lowercase words outside the 10,000 most widespread | names skipped; topic-dependent |
| `top_10_word_coverage` | share covered by the ten most frequent words | |

Except for MATTR, Yule's K and Simpson's index, these move with N. Compare texts cut to the same size.
Yule's K and Simpson's index are nearly the same quantity on different scales.

## `punctuation`

`comma_rate`, `semicolon_rate`, `colon_rate`, `period_rate`, `exclamation_rate`, `question_rate`,
`dash_rate`, `parenthesis_rate`, `quote_rate`, `ellipsis_rate`: marks per word.

- Ellipses (`…`, `...`, `. . .`) are removed before periods are counted.
- Separators inside numbers (`1,000`, `7:30`) are not punctuation.
- Dashes are `—`, `–`, `--` and a hyphen between spaces. "Well-known" and "1990–95" do not count.
- Brackets count once per pair, double quotes one by one. Single quotes are not counted: they cannot be
  told from apostrophes.
- Periods of abbreviations are counted.

`punctuation_diversity` is the Shannon entropy, in bits, of the ten kinds. `comma_to_period_ratio` is 0
without a period.

Punctuation is a strong signal and a fragile one: publishers and transcribers change it.

## `readability`

W = N/S words per sentence, Y syllables per word, L letters per word, P words of three syllables or more.

| Feature | Formula |
|---|---|
| `flesch_reading_ease` | 206.835 − 1.015 W − 84.6 Y (higher is easier) |
| `flesch_kincaid_grade` | 0.39 W + 11.8 Y − 15.59 |
| `gunning_fog` | 0.4 (W + 100 P′/N), where P′ leaves out capitalised and hyphenated words |
| `coleman_liau` | 5.88 L − 29.6 S/N − 15.8 |
| `automated_readability_index` | 4.71 L + 0.5 W − 21.43 |
| `dale_chall_approx` | 0.1579 D + 0.0496 W, plus 3.6365 if D > 5; D is the percentage of unfamiliar words |
| `linsear_write` | r = (N + 2P)/S; r/2 if r > 20, else (r − 2)/2 |
| `smog` | 1.0430 √(30 P/S) + 3.1291 |

- `dale_chall_approx` is **not** the Dale-Chall score. The original relies on a published list of about
  3,000 words; ours holds the 3,000 most widespread words of our own sources. Not to be read as a grade.
- Linsear Write and SMOG are defined on samples (100 words, 30 sentences). Here they are computed on the
  whole text.
- All eight combine the same few quantities, so they are strongly correlated.

## `function_words`

Relative frequency of each entry of a fixed list of pronouns, articles, prepositions, conjunctions,
auxiliaries and their contractions. These words are frequent, chosen without much thought, and mostly
independent of the topic: the classic material of authorship attribution since Mosteller and Wallace
(1964). Pronouns are the exception, since they follow the narration (first or third person).

## `char_ngrams`

Relative frequencies of sequences of 2, 3 and 4 characters, spaces and punctuation included, ignoring
case. `fit` keeps, for each length, the 200 with the highest mean relative frequency in the training
documents; averaging per document prevents long texts from choosing the vocabulary. `entropy_2`,
`entropy_3` and `entropy_4` are computed on all n-grams, not only the learned ones.

In column names a space is written `_`, an underscore `\_` and a backslash `\\`: `3gram_the` is inside
or at the edge of any word, `3gram_he_` ends one.

They capture endings, short words and punctuation at once, and are hard to beat. They also pick up names
and topic words, and their entropy grows with length.

## `mfw`

Relative frequencies of the 150 most frequent words of the training documents: the input of Burrows'
Delta (2002). Left out of the defaults because it overlaps with the function words and, past the first
hundred words or so, follows the topic.

## `pos`

Frequencies of the 17 universal part-of-speech tags, of the 50 most frequent tag bigrams and trigrams
(learned in `fit`, never crossing a sentence), and three entropies.

```
pip install 'stylometry-engine[pos]'
python -m spacy download en_core_web_sm
```

Without them, using the extractor raises an `ImportError` that says so. `PosPatternExtractor(tagger=...)`
accepts any other tagger. Tags are about grammar and little about topic, but the tagger was trained on
modern web text and errs more on old or informal prose.

## `ai_markers`

Regularities often reported in machine-generated text. **None is evidence on its own.** Careful prose,
translations and texts by non-native writers show them too, and a model told to vary its sentences does
not. Never use one of them to accuse someone.

| Feature | Definition |
|---|---|
| `sentence_length_cv`, `paragraph_length_cv`, `word_length_cv` | coefficient of variation; low means uniform |
| `rare_word_burstiness` | (σ − μ)/(σ + μ) of the gaps between rare words (Goh and Barabási, 2008); −1 regular, 0 random, towards 1 clustered; 0 with fewer than three gaps |
| `hedge_ratio`, `filler_ratio`, `transition_ratio` | phrases from our lists ("perhaps", "you know", "in addition") per word |
| `list_structure_ratio` | share of non-empty lines that are list items |
| `repetition_at_distance` | share of content words already used 25 to 100 words earlier; 0 for texts under 100 words |
| `emoji_ratio` | emoji per word; a family or a flag is one |
| `surprisal_mean`, `surprisal_variance` | over windows of 20 words, mean and variance of the average −log₂ of each word's general frequency |

`surprisal_*` use the word frequencies shipped with the package, without context. This is **not** the
perplexity of a language model, and says nothing about whether a word was expected where it stands.

There is no typo ratio. Without a full dictionary, names, dialect and technical terms would all count as
typos, and the feature would penalise exactly the writers it should not.

## Word lists

All in `src/stylometry/features/resources/`.

| File | Origin |
|---|---|
| `common_words.txt` | built by `data/build_common_words.py` from twelve public-domain books and the training half of Reuters C50 |
| `function_words.txt`, `hedges.txt`, `fillers.txt`, `transitions.txt`, `irregular_participles.txt` | written for this project |

The novels of the sample corpus, the test half of C50 and HC3 were kept out of `common_words.txt`,
because results are reported on them. The training half of C50 was not, and the two halves share their
authors: `rare_word_ratio`, `dale_chall_approx` and `surprisal_*` have therefore seen the general
vocabulary of C50's journalists, though no author label. The list leans towards older books and business
news; modern informal words are under-represented.

## References

- J. Burrows, "'Delta': a Measure of Stylistic Difference and a Guide to Likely Authorship", *Literary
  and Linguistic Computing* 17(3), 2002.
- M. Covington and J. McFall, "Cutting the Gordian Knot: The Moving-Average Type–Token Ratio (MATTR)",
  *Journal of Quantitative Linguistics* 17(2), 2010.
- K.-I. Goh and A.-L. Barabási, "Burstiness and memory in complex systems", *EPL* 81, 2008.
- F. Mosteller and D. Wallace, *Inference and Disputed Authorship: The Federalist*, 1964.
- F. Tweedie and R. H. Baayen, "How Variable May a Constant Be? Measures of Lexical Richness in
  Perspective", *Computers and the Humanities* 32, 1998.
