# nb11: is nb05's result about Masri, or about the method? Design

**Date:** 2026-12-22
**Status:** approved by the project author, 2026-12-22, with the Lebanese example shown
**Artefact:** `notebooks/11-dialect-pairs.ipynb` (new), reusing `notebooks/dialect_probe.py`
**Builds on:** [nb05](2026-12-22-nb05-dialect-probe-design.md), merged to `main` on 2026-12-22. This branch starts from it

Items marked **(my call)** were settled while writing this document and need a look.

## Question

nb05 found that mGPT's MSA vs Masri signal is no stronger than what the context words give away. Is
the same true between two everyday dialects, Egyptian and Lebanese?

**Hypothesis:** yes. mGPT adds less than 0.05 AUC over the words for both pairs.

**What each outcome would mean**

| MSA vs Masri | Egyptian vs Lebanese | Reading |
|---|---|---|
| No | No | The result isn't special to formal vs everyday Arabic. It may be the model, the method, or both |
| No | Yes | mGPT holds knowledge about regional dialects that it doesn't show for MSA vs Masri |
| Yes | either | Two words of context change nb05's answer, and the notebook leads with that |

**Failure, even if the code works:** reading a difference between the pairs as "about dialect" when the
pairs also differ in platform, labels and topic.

## Approaches

| Approach | For | Against |
|---|---|---|
| **1. Two Arabic pairs, two words of context (chosen)** | Data already on disk, same model and rules, room to beat the words in both | The Egyptian/Lebanese labels are only by country |
| 2. Add Standard vs Swiss German | Latin script, formal vs everyday | Words alone reach 0.97 to 0.99 with three words, and 0.94 to 0.97 with two. mGPT doesn't list Swiss German |
| 3. Add Brazilian vs European Portuguese | Latin script, regional | No dataset with checked labels yet |

The author asked for this follow-up on 2026-12-22, after seeing the words-only scores for approaches 1 and 2.

## Data

| Pair | Source | Label |
|---|---|---|
| MSA vs Masri | nb05's Youm7 comments | Every annotator agreed |
| Egyptian vs Lebanese | `amgadhasan/arabic_tweets_dialects` (listed as MIT) at `423e3b7`, 24,000 tweets per country | The country given by the dataset |

The same steps apply to both pairs:

- **Cleaning** as in nb05. Tweets first lose links, mentions and hashtags.
- **ى and ي become one letter,** in the text the model reads and in the words baseline. Writing ى for a
  final ي is an Egyptian spelling habit, not a dialect word.
- **Place names out:** a pair is dropped if either window contains Egypt, Lebanon, their people or their
  main cities, with or without prefixes. The list goes in the code.
- **Equal size:** 18,000 matched pairs from each **(my call)**, because the words baseline improves with
  more data.

## Method

As in nb05: a word both sides share, matched on number of pieces, every mGPT layer, the same probe, nested
choice of layer and regularisation, and the same baselines (words, 3 random-weight models, word vectors).
Two things change:

1. **Two words of context, not three,** for both pairs. With three, words alone reach 0.890 on 10,000
   tweets per side, too close to the 0.90 limit.
2. **Folds:** comments are still split by article. The tweets have no author or topic IDs, so they are
   split by tweet, after removing exact duplicates. One person's tweets can therefore be in both training and
   testing, which could raise every score. It also makes the interval for this pair too narrow.

## Rules fixed before the run

| # | Verdict | Compared with |
|---|---|---|
| 1 | mGPT carries MSA vs Masri beyond the words | The better of *words* and *random weights* |
| 2 | mGPT carries Egyptian vs Lebanese beyond the words | The same |
| 3 | The two gains differ | Gain 2 minus gain 1, redrawing each dataset separately |

Verdicts 1 and 2 use nb05's rules, limit (0.05) and checks unchanged. Verdict 3:

| Result | Rule | Words allowed |
|---|---|---|
| **Can't tell** | A check fails for either pair | "This test can't answer the question" |
| **They differ** | Whole interval on one side of 0, reaching 0.05 or more | "mGPT adds about X more for …" |
| **They differ, but too little to matter** | Whole interval on one side of 0, inside ±0.05 | "The difference is about X, too small to matter here" |
| **No meaningful difference** | Whole interval inside ±0.05, including 0 | "Any difference is smaller than 0.05" |
| **Can't tell** | Anything else | "We can't tell" |

**Repeats, planned this time:** two more random splits. If any changes a verdict, that verdict is reported as
"can't tell", and all three splits are shown.

**Also planned:** nb05's lead, that adding mGPT's score to the words score gains about 0.02. It is
reported for both pairs with an interval and no verdict. Only the Egyptian vs Lebanese data is new, so only
there is it a fresh test.

**Limits on the claim**

- The pairs differ in platform (newspaper comments, tweets), labels and topic. Verdict 3 describes these two
  datasets; it can't say dialect is the cause of a difference.
- Tweets labelled by country may be in MSA or another dialect. That lowers every score for the pair.
- There is no same-meaning check for Egyptian vs Lebanese, so topic can't be ruled out. MADAR has parallel Beirut
  and Cairo sentences, but it needs a form and is for research use only.
- One model, two words of context, linear probes. A probe shows the information is there, not that it is used.

## The notebook

Bilingual, right-to-left, outputs saved. No tweets or comments are shown, only scores and our own examples.

| Step | What the reader sees |
|---|---|
| 1. Where nb05 left us | Its result in one line, and why one pair can't explain itself |
| 2. A second pair | Egyptian and Lebanese, with a hand-written example |
| 3. Making it fair | Two words, equal size, one spelling, no place names |
| 4. What the words give away | The words baseline for each pair |
| 5. Every layer | Two plots side by side, same scale |
| 6. Verdicts | The three verdicts, then the repeats |
| 7. Words plus model | nb05's lead, tested again |
| 8. Recap | What we can and can't say |

The Lebanese example is shown (the author's decision) and marked as not checked by a Lebanese speaker.

## What was already seen

Words only, on 2026-12-22, unless stated.

| Check | Result |
|---|---|
| Egyptian vs Lebanese, 2,000 tweets per side: 1, 2, 3 words | 0.711, 0.784, 0.844 |
| Egyptian vs Lebanese, 10,000 per side: 3, 5 words | 0.890, 0.940 |
| **This design's setup, 15,000 pairs: Egyptian vs Lebanese** | 0.825 (0.820 to 0.830) |
| **This design's setup, 15,000 pairs: MSA vs Masri** | 0.734 (0.725 to 0.743) |
| The same without merging ى and ي | 0.835 and 0.733 |
| Pairs available after dropping place names | 41,901 and 20,323 |
| mGPT's loss per word when ى becomes ي, on texts containing ى | 7.74 to 7.74 (comments), 9.17 to 9.20 (tweets) |

nb05's full results are also known, including the MSA vs Masri gain at three words (−0.001). So verdict 1
is close to a repeat, and verdict 2 is the new test.

## Code and limits

- Added to `dialect_probe.py`, test-first: loading the tweets, merging the letters, dropping place names,
  drawing equal sizes, and the difference between two gains with its verdict. nb05's cached scores must stay valid.
- Same memory limits as nb05: one model at a time, GPU capped at 8 GiB, a clear message if memory is short.
- **Time:** from nb05's timings, about 45 minutes for the first run (four models and two repeats for each
  pair) and a few minutes from cache.
- No new dependencies and no new downloads.

## Not included

German, Portuguese, other models, longer contexts, and causal tests.

## Results (2026-12-22)

The rules above were applied as written. All three verdicts are the same in every split, and the checks
came out at 0.50.

| # | Verdict | mGPT | Words alone | Gain (95%) | Result |
|---|---|---|---|---|---|
| 1 | MSA vs Masri, beyond the words | 0.727 | 0.735 | −0.008 (−0.013 to −0.002) | No |
| 2 | Egyptian vs Lebanese, beyond the words | 0.660 | 0.830 | −0.171 (−0.177 to −0.165) | Can't tell |
| 3 | The second gain minus the first | | | −0.163 (−0.172 to −0.155) | They differ |

Verdict 2's label is misleading. The rules give "no" only when the whole interval sits inside ±0.05, and they
have no row for a gain far below zero. The words did much better than mGPT. Random weights reached 0.623 and
0.677, and the word vectors 0.706 and 0.760. Adding mGPT's score to the words gained about 0.02 on MSA vs Masri
and lost about 0.04 on Egyptian vs Lebanese.

**Added after the results, with no verdict: one word earlier.** mGPT was read at the last context word, against
random weights read at the same place. On Egyptian vs Lebanese it scores 0.730 there and 0.660 at the shared
word, a drop of 0.071 (0.065 to 0.076). Random weights drop from 0.710 to 0.677. So mGPT is above them one word
earlier, by 0.021 (0.016 to 0.025), and below them at the shared word, by 0.017 (0.011 to 0.023). But even
one word earlier it stays well below the words alone (0.830). On MSA vs Masri the drop is 0.005 (0.001 to
0.009). Results are in `notebooks/results/nb11/`.
