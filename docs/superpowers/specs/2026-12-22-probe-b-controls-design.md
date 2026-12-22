# probe_b: can you trust a probe? Design

**Date:** 2026-12-22
**Status:** approved by the project author, 2026-12-22, including the 0.05 limit and the three checks
added after the results
**Artefact:** `notebooks/education/probe_b_controls_reference.ipynb` (new), plus additions to
`notebooks/education/probes.py`
**Parent design:** [probing-methods ladder](2026-07-13-probing-methods-ladder-design.md)

Items marked **(my call)** were settled while writing this document and need a look.

## Why

`probe_a` ended on a warning: a probe separated MSA from Masri with AUC 0.981 on a trained model
and 0.984 on an untrained one. `probe_b` teaches the reader how to catch that kind of false result,
and gives nb05 (does a pretrained model encode that it is reading Masri?) controls it can rely on.

**Hypothesis:** part of a probe's score comes from remembering words, part from spelling and part
from word frequency. Once those are removed, what training itself added may be small or nothing.

**Success:** a reader can say which control catches which mistake, and every "learned" in the
notebook follows a rule written down before the run.

**Failure, even if the code works:** calling something "dialect" when it is only frequency or
source, or resting a verdict on one trained model.

## Approaches

| Approach | For | Against |
|---|---|---|
| **1. Words first, dialect last (chosen)** | Each control catches a mistake the reader has just seen; no new dependencies | ال is a simple spelling rule; the ending may be "can't tell" |
| 2. Whole-sentence dialect throughout | Continues directly from `probe_a` | Sentences rarely repeat, so there is little to memorise and the random-label control shows almost nothing |
| 3. Singular vs plural with camel-tools labels | A more serious language feature; matches the Phase A report | Heavy dependency, harder on Colab, weaker labels for Masri |

Approach 1 was recommended on 2026-12-22 and the author answered "proceed".

## The notebook

Same data and model as `probe_a`: 8,000 Arabic Wikipedia sentences, 4,000 Egyptian tweets, the mGPT
tokenizer reduced to 9,125 pieces, and a zero-layer model with 256 dimensions trained for 2,000 steps.

| Step | What the reader sees | What they take away |
|---|---|---|
| 1. Pick up from `probe_a` | Five words with their pieces, and the trained/untrained result again | The question: what is the score made of? |
| 2. Fool the probe | Every distinct word gets a coin-flip label. Splitting word *occurrences* at random still scores well above 0.5 | The probe remembers words. This is the control task of Hewitt & Liang (2019) |
| 3. Selectivity | "Starts with ال" minus the coin-flip score, both on the random split, as one number | Selectivity is real-task score minus control-task score |
| 4. Hold words out | No word is in both training and test, and each word counts once. The coin-flip score falls to about 0.5 | Why the split matters, and why repeated words make the score jump around |
| 5. Compare with untrained | ال on held-out words, trained vs untrained, with a verdict | A high score on new words can still be spelling |
| 6. The tempting result | Word pieces commoner in the tweets than in Wikipedia, held out, trained vs untrained | If the trained score is higher, it looks as if training taught the model something. If not, the text says so, and step 7 still shows the check |
| 7. Check frequency | Frequency alone predicts the same label. Balance frequency, then give the verdict | A gain can come from something nobody meant to measure |
| 8. Recap | A checklist table: control, mistake it catches, number seen here | The checklist nb05 will use |

Each step opens with what the paper did and why it matters here. Short Arabic summaries follow
`probe_a`'s style. Example words are shown right-to-left, with Buckwalter transliteration.

### Wording limit on steps 6 and 7

The label means "commoner in these tweets than in this Wikipedia sample". Topic, genre and
platform differ along with dialect, so the notebook says **tweet-leaning**, never "Masri", for
this label. Only pieces made entirely of Arabic letters are used, which removes emoji, Latin text,
digits and punctuation.

## Rules fixed before the run

### Measuring

- **Models:** 10 trained models, seeds 0–9. Each is compared with its own starting weights, saved
  before the first training step, so a pair differs only by training.
- **Scoring:** 5-fold cross-validation over distinct words or pieces, with `StandardScaler` and
  logistic regression as in `probe_a`. Scores are turned into ranks within each fold, then pooled
  into one AUC. Both models in a pair use the same items and folds.
- **Words (steps 2–5):** 20,000 word occurrences drawn once with seed 0, words of two or more
  characters. Coin-flip labels are drawn 10 times.
- **Pieces (steps 6–7):** Arabic letters only, seen at least 20 times. The label is 1 when the rate
  in tweets, with 0.5 added to each count, is higher than the rate in Wikipedia.
- **Balancing frequency:** 20 equal-sized groups by log count. In each group, keep equal numbers of
  tweet-leaning and other pieces, drawn again for each seed.
- **Interval:** 95%, from 2,000 redraws of both the items and the 10 model pairs.

### Verdicts

There are two verdicts: ال (step 5) and tweet-leaning after balancing (step 7). The gain is trained
AUC minus untrained AUC, averaged over the 10 pairs. The first matching row applies:

| Verdict | Rule | Words allowed |
|---|---|---|
| **Can't tell** | A check below fails | "This test can't answer the question" |
| **Learned, but too small to matter** | The whole interval is above 0 and below 0.05 | "Training added about X, which is too little to matter here" |
| **Learned** | The whole interval is above 0, reaching 0.05 or more | "Training added about X", always with the size |
| **Not learned** | The whole interval is between −0.05 and +0.05 | "Any gain is smaller than 0.05", never "training adds nothing" |
| **Can't tell** | Anything else | "We can't tell" |

A clearly negative gain is reported as "training made this harder to read" in the text, next to its
rule-based verdict.

**Checks:** coin-flip labels on held-out words average between 0.45 and 0.55; for step 7,
frequency alone and the untrained models also average between 0.45 and 0.55 after balancing.

The 0.05 limit is **(my call)**. For the piece task the interval is about ±0.025, so the test can
detect a gain of 0.05, and a smaller one would not change how nb05 reads its results. The noise for ال has
not been measured. One model gained 0.017 on ال in an earlier check, so "too small to matter" or
"can't tell" is quite possible there.

## What was already seen

These came from throwaway checks on 2026-12-22, using `probe_a`'s one cached model. They shaped the
design, so the verdicts are not blind to them.

| Check | Trained | Untrained |
|---|---|---|
| Coin-flip labels, random split (10 draws) | 0.69–0.72 | 0.69–0.71 |
| Coin-flip labels, held-out words, every occurrence counted | 0.41–0.63 | 0.41–0.67 |
| Coin-flip labels, held-out words, each counted once | 0.48–0.52 | 0.48–0.51 |
| ال, random split | 0.978 | 0.974 |
| ال, held-out words, every occurrence counted | 0.958 | 0.941 |
| Tweet-leaning pieces, unbalanced, before the Arabic-letters filter (3 count limits × 3 splits) | 0.51–0.59 | 0.44–0.51 |

Frequency alone scored 0.51–0.63 on that last label.

**Not seen:** any trained score after balancing frequency, or ال with each held-out word counted
once. Only the noise was measured, by comparing untrained models with other untrained models under
the rules above, in 10 repeats per count limit (torch 2.12.1 on CPU, transformers 5.7.0,
scikit-learn 1.9.0):

| Count limit | Pieces | Kept after balancing | Half-width of interval | Frequency alone | False "learned" |
|---|---|---|---|---|---|
| 20 (chosen) | 3,167 | 1,510 | 0.020–0.028 | 0.47 | 0 of 10 |
| 50 | 2,452 | 1,160 | 0.025–0.035 | 0.47 | 0 of 10 |

All ten repeats at the chosen limit came out as "not learned", which is correct for models that
learned nothing. Real training may vary more between seeds than random starts do, so the real
interval could be wider.

## Code

Additions to `probes.py`, using the libraries it already has:

- distinct-word folds, and coin-flip labels per word
- counts per source and the tweet-leaning label
- frequency balancing
- paired cross-validated scoring with the interval
- the verdict rule as one function, so the text cannot drift from it
- `train_zero_layer` also saves the starting weights, and its cache must match on seed and steps as
  well as vocabulary size and dimensions, with one file per seed. Today's version would load the
  same file for all ten seeds. Old `probe_a` files have no starting weights and must still load
- a larger synthetic corpus: a few hundred made-up words with uneven frequencies, some starting
  with ال, shared unevenly between the two sources. The current one has 20 words, too few for
  held-out words or frequency groups

`probe_a` must give the same results after these changes.

**Tests** (`tests/education/test_probes.py`, CPU, no network): no word crosses folds; balancing
equalises every group; every verdict row is reachable, including failed checks; a planted signal is
"learned"; two untrained models are not. `verify_notebooks.py` gets a `probe_b` entry that uses the
synthetic corpus.

**Running time:** the models are trained once and cached, about 9 MB each plus the starting weights.
A re-run from cache should take well under 10 minutes. Measured on 2026-12-22 on the iGPU (torch 2.5.1+rocm6.2): 35 s per model, so about 6 minutes for
ten, with a peak of 598 MiB in use and 880 MiB reserved. On the CPU, ten take about 50 minutes.

**Memory limits (requested by the author):** train one model at a time, keep only its two tables, in
ordinary memory, and release the GPU before the next. Cap GPU use at 2 GiB. Before each model, stop
with a clear message if less than 8 GiB of system memory or 2 GiB of GPU memory is free, asking the
reader to close something and run again. Finished models stay cached, so nothing is lost.

## Results and changes after them

Run on 2026-12-22 from commit `d123b6e`, which held the complete notebook before any real run.

| Task | Trained | Untrained | Gain (95% interval) | Verdict |
|---|---|---|---|---|
| ال, held-out words | 0.962 | 0.964 | −0.002 (−0.004 to −0.001) | Not learned |
| Tweet-leaning, frequency balanced | 0.511 | 0.494 | +0.017 (+0.013 to +0.021) | Learned, but too small to matter |

Both verdicts are the same with 10 other redraw seeds. With labels shuffled 40 times per task (within
frequency groups for the pieces), none came out as "learned". The intervals are much narrower than
the ±0.025 measured beforehand, because that test compared unrelated tables, while each trained table
still correlates about 0.98 with its own start.

**Three limits of this design, found after the run**

- The untrained ال score left room for a gain of at most 0.036, so that test could never reach 0.05.
- Each probe is fitted once, so the intervals leave out variation from refitting. The final review
  estimated about +0.010 to +0.024 for the balanced gain with refitting: the same verdict.
- The model was lightly trained: its tables moved by 21%, and its final loss (7.19) is about what
  piece frequencies alone give (7.22).

**Added after the results** (labelled in the notebook; no verdict or rule changed)

| Change | Why | Approved by the author |
|---|---|---|
| Step 7c: matched partners kept in one fold | With ordinary folds, balanced frequency scores 0.472 instead of 0.50, which could hide a small leak. Matched folds give 0.499 and a gain of +0.019 (+0.014 to +0.023). **nb05 should use matched folds** | 2026-12-22 |
| Step 7d: a sample as small as the balanced one, without balancing | Balancing also halves the pieces. That explains about half of the drop from +0.040 to +0.017 | 2026-12-22 |
| Step 7f: how far training moved the tables, loss against plain frequency, and a common-or-rare probe | A small gain could simply mean little training | 2026-12-22 |

## Before building (both done 2026-12-22)

1. **Bring over two `probe_a` commits that never reached `main`.** PR #2 was merged on 2026-07-13
   before they were pushed. `442211c` adds the caching this design relies on, and `d5a9cf5` records
   the rule that new rungs ship one worked notebook with no exercise twin. A trial cherry-pick onto
   this branch applied cleanly. **Side effect:** `442211c` also removes the saved outputs that
   `9b7685c` had put in `probe_a`, and writes the main numbers into the text instead.
2. **Restore the ROCm environment.** Since 2026-12-16, `.venv` has had PyTorch 2.12.1 for CUDA (with
   transformers 5.7.0), so training falls back to the CPU. The design still works on the CPU, but the first run is slower.

## Not included

- An exercise twin of the notebook
- Layers, attention or MLPs (`probe_c`), and steering (`probe_d`)
- camel-tools labels, or any new dependency
- Any claim about dialect, or about pretrained models
- Whether a more powerful probe memorises more, beyond one sentence citing the paper

## Left to the builder

Chart types, function names, cell boundaries and exact wording, within the limits above. Measured
numbers go in the text with their seeds, the tokenizer name and example tokenisations. Notebook
outputs are cleared before committing **(my call, following the project rule; the author may prefer to keep
them, as in `probe_a`)**.

## Source

Hewitt & Liang (2019), [Designing and Interpreting Probes with Control
Tasks](https://aclanthology.org/D19-1275/). Checked on 2026-12-22: control tasks "associate word
types with random outputs", and selectivity is "the difference between linguistic task accuracy and
control task accuracy". The paper uses accuracy; this notebook uses AUC, and says so.
