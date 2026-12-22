# nb05: does the model encode that it's reading Masri? Design

**Date:** 2026-12-22
**Status:** approved by the project author, 2026-12-22
**Artefact:** `notebooks/05-dialect-probe-masri.ipynb` (new), with its measuring code in a tested module
**Builds on:** [probe_b's controls](2026-12-22-probe-b-controls-design.md)

Items marked **(my call)** were settled while writing this document and need a look.

## Question

When a pretrained model reads Egyptian Arabic, does its residual stream carry "this is Masri, not
MSA", and from which layer?

**Hypothesis:** after three words of context, the model's state at the next word separates Masri from
MSA better than those three words do by themselves, and layers above the embeddings add to it.

**Success:** a per-layer plot against its baselines, and verdicts from rules written before the run.
A clear "no" counts. **Failure, even if the code works:** calling something "dialect" when the words
alone, the source or the topic explain it.

## Why the README's version had to change

It would probe whole sentences, Wikipedia against Egyptian tweets. Words alone already separate those
at 0.997 AUC, so every layer would score near 1.0. Two changes fix this: MSA and Masri from the same
place, and a readout where the word being read gives nothing away.

## Approaches

| Approach | For | Against |
|---|---|---|
| A. Egyptian vs other dialect tweets | Same platform, already on disk | Not MSA vs Masri |
| B. Wikipedia vs Egyptian tweets | Already on disk | Source and dialect can't be separated |
| **C. MSA and Masri comments from one newspaper (chosen)** | The original question, natural writing, three labels per comment | New download, no stated licence |

The author asked for the search on 2026-12-22 and answered "proceed" to downloading both datasets below.

## Data

| Role | Data | Used for |
|---|---|---|
| Main | AOC-ALDi (`AMR-KELEG/ALDi` at `d783d0c`), reader comments from the Egyptian newspaper Youm7, where every annotator gave the same label, `msa` or `egyptian` | Training and testing the probes |
| Second check | Dial2MSA-Verified (`khered20/Dial2MSA-Verified` at `40adc47`), Egyptian tweets and their MSA translations, best-scored version of each | Testing only: the meaning is the same on both sides, so topic can't explain a gap |
| Final look | The project's 30 hand-written pairs | Shown, no verdict: too few |

- After cleaning, removing duplicates and dropping comments under 5 words, the main data has 7,161 MSA
  and 4,700 Masri comments from 963 articles.
- **Cleaning:** decode HTML, remove diacritics and tatweel, keep Arabic letters and spaces only.
- **Licence and privacy:** neither dataset may enter git. AOC-ALDi states no licence, and
  Dial2MSA-Verified says "for research purposes only". The notebook shows scores only, and its examples
  come from the project's own pairs. AOC-ALDi's annotator location and ID columns are never read.

## Method

1. **Same word, different context.** Find a word used in both an MSA and a Masri comment, such as الناس.
   Give the model only the three words before it, then the word. Read the residual stream at the word's
   last piece. The word is identical on both sides, so it can't give the answer away.
2. **Matching.** Pairs share the word, and are matched inside a fold. Each word gives at most 10 pairs
   per fold, so common words such as من don't dominate.
3. **Folds.** Five, split by article, so no article is in both training and test. This limits topic leaks.
4. **Probe.** `StandardScaler` and logistic regression, as in `probe_a` and `probe_b`, with scores ranked
   within each fold. Regularisation strength is chosen inside the training folds, for the probe and
   every baseline alike.
5. **Model.** mGPT 1.3B (`ai-forever/mGPT` at `40897bd`, 24 layers) **(my call)**: it is trained on
   Arabic, while nb04 showed Pythia barely knows it.

### Baselines

| Baseline | What it rules out |
|---|---|
| **Words:** a classifier on the three context words and their letter sequences | "The probe just learned a word list" |
| **Random weights:** the same architecture, untrained, 3 seeds | "Any network of this shape would do it" |
| **Word vectors:** the model's own embeddings of the three words, averaged | "It's all in the vocabulary; the layers add nothing" |
| **Shuffled labels**, swapped by article | A leak in the method |

The layer-0 state at the word itself should score 0.5, a built-in check that the matching works.

## Rules fixed before the run

**The gain** is the model's AUC minus the baseline's, on the same test items. The model's layer is chosen
inside the training folds, so picking the best of 24 can't inflate it. **Interval:** 95%, from 2,000
redraws of whole articles (whole tweets for Dial2MSA). It leaves out the variation from refitting
the probes, and the notebook says so.

| # | Verdict | Compared with |
|---|---|---|
| 1 | The model carries dialect beyond the words | The better of *words* and *random weights* |
| 2 | The layers add to the model's vocabulary | *Word vectors* |
| 3 | Verdict 1 holds when the meaning is matched | As 1, trained on AOC and tested on Dial2MSA |

| Result | Rule | Words allowed |
|---|---|---|
| **Can't tell** | A check below fails | "This test can't answer the question" |
| **Yes** | Whole interval above 0, reaching 0.05 or more | "Adds about X", always with the size |
| **Yes, but too small to matter** | Whole interval above 0 and below 0.05 | "Adds about X, too little to matter here" |
| **No** | Whole interval between −0.05 and +0.05 | "Any gain is smaller than 0.05" |
| **Can't tell** | Anything else | "We can't tell" |

The 0.05 limit is carried over from `probe_b` **(my call)**. If the whole interval is below 0, the text
says plainly that the baseline did better.

**Checks:** shuffled labels and the layer-0 state both score 0.45 to 0.55, and the baseline scores at
most 0.90, so there is room for a gain. The layer-0 check applies to each test set.

**Limits on the claim**

- A "yes" means the information is there and easy to read. It doesn't mean the model uses it.
- The label is how Egyptian readers of one newspaper write, as judged by annotators. Formality and
  spelling habits come with it.
- Only comments with unanimous labels are used, so mixed MSA and Masri writing isn't tested.
- The Dial2MSA MSA side is translated, and translations can read differently from natural MSA.

## Changed while building, before any score on the true labels

| Change | Why |
|---|---|
| Both contexts in a pair must split into the same number of pieces | mGPT cuts Masri into more pieces, so the shared word's position would reveal the label, even at layer 0. Lining positions up instead was tried and dropped: it raised the model's loss on 2,000 windows from 4.8 to 9.7 |
| 37,904 windows instead of 64,002 (13,820 on Dial2MSA) | A result of that matching. The words baseline becomes 0.777, and 0.840 on Dial2MSA |
| mGPT is loaded from revision `ce7f26d` | Hugging Face's safetensors conversion of `40897bd`. The original is a pickle file, which transformers refuses to open on torch 2.5.1 for security reasons |
| The three context words start with a space | So they split as they do mid-sentence |
| The layer and regularisation are chosen on one held-out training fold, then the probe is refitted | The spec said "inside the training folds" without saying how |

In 8.5% of Dial2MSA pairs both contexts are identical, so no method can tell those apart. This lowers the
model and the baselines alike.

## Results

Run on 2026-12-22 from commit `8e580cd`, which held the complete notebook before any score on the true labels.

| Verdict | mGPT | Baseline | Gain (95% interval) | Result |
|---|---|---|---|---|
| 1. Beyond the words | 0.776 | 0.777 (words) | −0.001 (−0.007 to +0.004) | No |
| 2. Beyond its word vectors | 0.776 | 0.739 | +0.037 (+0.031 to +0.042) | Yes, but too small to matter |
| 3. Same meaning | 0.806 | 0.840 (words) | −0.034 (−0.040 to −0.028) | No; the words did better |

Checks: layer 0 at 0.500, shuffled labels at 0.500. Random weights score 0.642 (0.687 on Dial2MSA).

**Added after the results** (labelled in the notebook; no verdict or rule changed)

| Change | Finding | Approved by the author |
|---|---|---|
| Everything repeated with two more random splits | All three verdicts are the same | 2026-12-22 |
| mGPT's score added to the words score | +0.022 over the words alone in all three splits: a lead for new data, not a finding | 2026-12-22 |

## The notebook

Bilingual and right-to-left, with outputs saved, like the other numbered notebooks.

| Step | What the reader sees |
|---|---|
| 1. The tempting version | Wikipedia vs tweets at 0.997 with no model at all |
| 2. A fairer comparison | One newspaper, two ways of writing, and the counts |
| 3. Same word, different context | A pair from our own sentences, with its pieces and transliteration |
| 4. What do the words give away? | The words baseline |
| 5. Read every layer | The main plot: AUC by layer, with every baseline |
| 6. The verdicts | Verdicts 1 and 2 |
| 7. Same meaning, different dialect | Verdict 3, then the 30 pairs |
| 8. Recap | What we can and can't say, leading to a causal test |

## What was already seen

All without running a model, on 2026-12-22. These shaped the design.

| Check | AUC |
|---|---|
| Wikipedia vs Egyptian tweets, words | 0.997 |
| Youm7 whole comments, words | 0.984 |
| Youm7 comment length alone | 0.578 |
| Words before a shared word, all of them (up to 40) | 0.937 |

| Context length | Main rows | Words baseline, main (95% interval) | Words baseline on Dial2MSA |
|---|---|---|---|
| 2 words | 66,532 | 0.749 (0.740 to 0.756) | 0.815 |
| **3 words (chosen)** | 64,002 | 0.793 (0.783 to 0.802) | 0.865 |
| 4 words | 61,526 | 0.820 (0.810 to 0.827) | 0.895 |
| 6 words | 56,788 | 0.853 (0.844 to 0.862) | 0.928 |

Three words leaves room on both test sets. These numbers used one fixed regularisation strength, so the
final baselines may be slightly higher.

## Code and limits

- New, tested functions for loading, cleaning, matching, baselines, scoring and verdicts. Tests run on the
  CPU with made-up sentences and a tiny random model, with no network and none of the downloaded text.
- **Dataset files** are fetched at the pinned commits, checked by SHA-256 and cached in `data/raw/nb05/`.
- **Memory:** one model at a time, GPU use capped at 8 GiB. Stop with a clear message asking the reader
  to free memory if less than 16 GiB of system memory or 8 GiB of GPU memory is available.
- **Time:** under 10 minutes from cache. Speed is measured on a small batch first. If it is too slow, rows
  are sampled once, with a fixed seed, before any score is seen.
- No new dependencies.

## Not included

Other models, steering or causal tests, Egyptian vs other dialects, and mixed-dialect comments.
`probe_c` (probing layer by layer) can later become a short lesson based on this notebook.

## Sources

- Keleg, Goldwater & Magdy (2023), [ALDi](https://arxiv.org/abs/2310.13747)
- Zaidan & Callison-Burch, [Arabic Dialect Identification](https://www.cis.upenn.edu/~ccb/publications/arabic-dialect-id.pdf)
- Khered, Benkhedda & Batista-Navarro (2025), [Dial2MSA-Verified](https://aclanthology.org/2025.wacl-1.6/)
