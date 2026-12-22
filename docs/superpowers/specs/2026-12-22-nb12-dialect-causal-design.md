# nb12: does mGPT use the dialect when it picks the next word? Design

**Date:** 2026-12-22
**Status:** draft, waiting for the project author's approval. Nothing is built
**Artefact:** `notebooks/12-dialect-causal.ipynb` (new), with `notebooks/dialect_causal.py` and tests
**Builds on:** [nb05](2026-12-22-nb05-dialect-probe-design.md) and [nb11](2026-12-22-nb11-dialect-pairs-design.md)

Items marked **(my call)** were settled while writing this document and need a look.

## Question

nb05 and nb11 showed that MSA vs Masri can be read from mGPT's state, but no better than from the words
themselves. A probe can't show whether the model *uses* that information. So we ask three things:

1. Does a Masri opening push mGPT towards Masri words?
2. Is that push towards *Masri*, or towards everyday Arabic in general?
3. Is there one "dialect direction" inside mGPT that causes it, whatever the sentence?

**Hypothesis:** yes to 1 and 3. For 2, Egyptian words gain more than Lebanese ones.

**Failure, even if the code works:** calling an effect "dialect" when it is copying, sentence length,
topic, or damage from the intervention.

## Approaches

| Approach | For | Against |
|---|---|---|
| **1. Swap and shift internal states (chosen)** | Tests use directly, at each layer. Same model and data as nb05 | A swapped state carries more than dialect, so it needs strong controls |
| 2. Switch off attention heads one at a time | Leads towards a circuit | 384 heads and no idea yet where to look. Better as the step after this one |
| 3. The same probe on an Arabic-focused model | Separates "mGPT" from "the method" | Still only a probe. Worth doing later, with this test too |

## Materials

**Openings.** Egyptian tweets and their MSA translations (Dial2MSA-Verified), so the two sides mean the
same. The dataset is deduplicated on cleaned text (`clean`), and the 60 pilot pairs are excluded by ID
before splitting. An opening is dropped if either side contains any of the 30 test words (12 MSA, 12 Masri,
6 Lebanese) after normalising hamza (`أ/إ/آ → ا`), `ى/ي`, and `ة/ه`, and after stripping single-letter
Arabic proclitics (`و`, `ف`, `ب`, `ل`), so forms like `وهذا`, `واللي`, `وكمان`, `إيه`, and `إزاي` are
caught too. Up to two leading words are trimmed per side so that both have the same number of pieces:
nb05 found that position alone can give the dialect away. That leaves roughly **580 pairs** (exact count
fixed before any model score is computed): **200** for choosing settings and the rest (**~380**) for the
verdicts, split deterministically by tweet ID with a fixed seed **(my call)**. Because mGPT cuts Masri into
more pieces than MSA, trimming hits Masri more often than MSA; trim counts are logged per side, and a
sensitivity check repeats Step 1 on pairs with equal or zero trims.

**The current word.** Every opening is followed by an Arabic comma attached with no space (`opening + "،"`,
mGPT token `820`, followed by `" " + word` as in natural Arabic). At that point the model reads the same
piece at the same position on both sides, so any difference comes from the opening. Code and tests assert
that every encoded prompt ends in that exact single comma token ID (no BPE merge with the last word).

**Test words.** Twelve pairs with the same meaning:

| MSA | Masri | Lebanese | English |
|---|---|---|---|
| أريد | عايز | بدي | want |
| ماذا | ايه | شو | what |
| الآن | دلوقتي | هلق | now |
| هذا | ده | هيدا | this |
| جدا | اوي | | very |
| أين | فين | وين | where |
| هكذا | كده | هيك | like this |
| لماذا | ليه | | why |
| كيف | ازاي | | how |
| ليس | مش | | not |
| أيضا | كمان | | also |
| الذي | اللي | | which |

The Lebanese column still needs a Lebanese speaker's check. `كتير` is left out because it is also common in
Egyptian Arabic, and `ليش` is left out because mGPT gives it the same first piece as `ليه`; the other gaps
are words that Lebanese shares with Egyptian or MSA, or that we were unsure of.

**The score** is how much more likely mGPT finds the Masri word than the MSA word, in log-odds, averaged over
the word pairs. The *shift* is that score after the Masri opening minus the score after the MSA one. All
three steps use **whole-word log-odds**, so Verdict 3's percentage of the full shift compares matching
metrics. First-piece scoring was dropped because in mGPT (`ce7f26d`) only 3 of the 12 pairs (`هذا`/`ده`,
`ليس`/`مش`, `الذي`/`اللي`) are single-piece on both sides; the rest start with single letters (`أ`, `ا`,
`ك`, `م`, `ع`, `ل`, `ه`) or the MSA preposition `في` (`فين`), which would conflate dialect choice with
hamza-dropping (`أ` vs `ا`) and letter frequency. Whole-word scoring stays fast in Steps 2 and 3 by
caching `past_key_values` up through the patched or steered comma and scoring the 1–3 continuation pieces
of each test word from that cache. Two descriptive sensitivity checks run alongside Step 1: (a) scoring
the three hamza-dropped Masri words with hamza as well (`إيه`, `أوي`, `إزاي`) and checking the pairs with
no hamza mismatch, to separate hamza spelling from vocabulary; (b) checking with a trailing space, since
`' مش'` is a prefix of `' مشكلة'` and `' ده'` of `' دهب'`.

## Steps

1. **The push.** Measure the shift across all 12 word pairs. Then compare it with the shift for the **6**
   Lebanese words (`shift_egy − shift_leb`), reporting `shift_leb` itself too. Alongside this, run a
   descriptive check on ~200 Lebanese tweets already cached on disk from nb11
   (`amgadhasan/arabic_tweets_dialects`, no new downloads) to verify that mGPT actually boosts those 6
   Lebanese words after Lebanese openings relative to MSA openings.
2. **The map.** At each single layer, copy the state from the Masri run into the MSA run, and the other way
   round, and see how much of the shift moves with it. Hook points match nb05: `layer 0` is the output of
   embedding dropout (`wte + wpe`), and `layer k` (`1..24`) is the output of block `k`. Done separately for:
   - the comma only: what the model has already gathered at the current word (must move 0% at layer 0 and
     100% at layer 24);
   - the opening only: what it still looks back for (must move 100% at layer 0 and 0% at layer 24);
   - a **cross-sentence opposite-dialect** comma swap (`Masri B → MSA A` and `MSA B → Masri A`, matched
     length), to separate transferable dialect signal from matched-meaning content.

   Because the endpoints of the comma-only and opening-only curves are fixed, they are not findings. What we
   learn is *where* the curves cross one half and how much the cross-sentence swap moves. This step is a
   description, with no verdict.
3. **One direction.** Choose the layer using **2-fold cross-validation inside the 200 setting pairs**:
   average the difference between the Masri and MSA states at the comma on 100 pairs and evaluate on the
   other 100 (both ways), picking the internal layer in `1..23` **(my call)** that maximises
   `min(add_effect, sub_effect)`. Layer 24 is excluded from selection because right before `ln_f` and
   `lm_head`, adding `mean(h_24(Masri) − h_24(MSA))` acts like a constant output-logit bias with no
   downstream transformer layers left to use it. Plot the full per-layer steering curve across all layers
   `1..24` (including layer 24 for reference) alongside Step 2's map.

   At the chosen layer, refit the mean-difference direction `v_L` on all 200 setting pairs (unscaled — its
   own average-difference norm, not tuned). Add `v_L` to MSA runs and subtract it from Masri runs on the
   held-out **~380** verdict pairs. Report the two legs (`Δ log P(Masri)` and `Δ log P(MSA)`) separately
   and log post-comma next-token KL divergence vs the unsteered run (compared with same-norm random
   directions), so off-manifold fluency damage cannot pass as a dialect shift.

**Controls**

| Control | Rules out |
|---|---|
| Copy from a *different sentence in the same dialect*, both `MSA B → MSA A` and `Masri B → Masri A`, same length (plotted on Step 2's map) | Damage from swapping, or sentence content |
| 20 random directions rescaled to `‖v_L‖₂` (report mean and 95th percentile; mean enters Verdict 3's control subtraction) | "Any push would do it" |
| 20 random 50/50 splits of the 200 MSA setting sentences, each difference rescaled to `‖v_L‖₂` (mean enters Verdict 3's control subtraction) | The way the direction is made |
| mGPT with random weights, step 1 only | An effect of the architecture or tokenizer |

## Rules fixed before the run

All intervals are 95%, from 2,000 redraws of whole opening pairs.

| # | Verdict | "Yes" | "Yes, but too small to matter" | "No" |
|---|---|---|---|---|
| 1 | A Masri opening pushes towards Masri words | Interval above 0, reaching 0.5 | Above 0, below 0.5 | Clearly negative (high < 0), or tightly near zero (`−0.5 < low ≤ 0` and `high < 0.5`) |
| 2 | The push is stronger for Egyptian than Lebanese words | The same, on `shift_egy − shift_leb` | The same | The same |
| 3 | One direction moves the choice | Interval above 0, reaching 20% of the full shift, after subtracting `max(0, ctrl_random_mean, ctrl_msa_split_mean)` | Above 0, below 20% | Clearly negative (high < 0), or tightly near zero (`−20% < low ≤ 0` and `high < 20%`) |

Anything else is "can't tell" (including wide, noisy intervals that span both below `−limit` and below
`+limit`, or a failed check). Where a "no" has `high < 0`, the prose states plainly that the effect went
the other way. The control floor at `0` prevents negative controls from inflating Verdict 3, and both
numerator and denominator use whole-word log-odds on the verdict pairs. The limits of 0.5 log-odds (about
1.6 times the odds) and 20% are **(my call)**.

- **If verdict 1 is not "yes", steps 2 and 3 are not run.**
- Verdict 3 needs both ways, adding and subtracting, to agree. Otherwise it is "can't tell".
- When verdict 1 or 2 is "yes", it must remain "yes" with any single word pair left out; otherwise it is
  downgraded to "can't tell", because one word could be doing the work. The worst-case dropped pair is
  reported either way.

**Checks that must pass:**
- copying a run's own state changes nothing;
- copying every position at a layer gives exactly the other run's answer;
- the comma's state at layer 0 is identical on both sides;
- random-weight mGPT's shift in Step 1 has its 95% interval inside `±0.2` log-odds **(my call)**;
- in Step 3, steering moves the target dialect's average log-probability upward (`Δ log P(target) > 0`) in
  both directions rather than solely collapsing the source dialect's probability; if negative in either
  direction, Verdict 3 fails to "can't tell". Post-comma KL divergence vs the unsteered run is reported
  alongside same-norm random directions so fluency damage is visible.

## Limits on the claim

- The MSA side is translated. Translated and natural MSA can differ.
- Dialect comes with informality and spelling habits. Verdict 2 separates Egyptian from Lebanese words, not
  from everything informal. mGPT may also simply know the Lebanese words less well.
- A "yes" to 3 means the direction is *enough* to move the choice, not that it is the only route.
- One model, twelve word pairs, one place in the sentence.

## What was already seen

A pilot on 60 opening pairs, on 2026-12-22. All 60 are excluded from the ~580.

| Check | Shift towards Masri words (log-odds) |
|---|---|
| Nothing added, 60 pairs | 3.01 ± 0.49 |
| Nothing added, 30 of them | 3.46 ± 0.63 |
| Arabic comma, the same 30 | 3.31 ± 0.57 |
| و, the same 30 | 3.12 ± 0.55 |

All twelve word pairs moved the right way in the last three rows. The pilot openings were not matched on length, and
only the 24 MSA and Masri words were kept out of them. So verdict 1 is close to a repeat. Verdicts 2 and 3 and the
map are new: nothing has been swapped, shifted, or tried with Lebanese words.

## Code and limits

- Test-first, on a tiny random model on the CPU. The three checks above are tests too, along with scoring against a
  plain forward pass.
- One model at a time, GPU capped at 8 GiB. The run time will be measured on a small batch before the full run.
- Bilingual, right-to-left notebook with outputs saved. Tweets stay out of git and out of the notebook, because the
  dataset is for research use only; examples are our own sentences, with Buckwalter.
- No new dependencies and no new downloads.

## Not included

Single attention heads, other models, generated text, and Egyptian vs Lebanese openings.
