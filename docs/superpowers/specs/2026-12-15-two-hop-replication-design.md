# Two-hop replication: do the notebook 07–09 patterns hold across many facts?

**Date:** 2026-12-15
**Status:** approved by the project author, 2026-12-15, including the two changes made before the
results. The two changes made after the results were approved on 2026-12-22: see
[Changes after approval](#changes-after-approval).
**Artefact:** `notebooks/10-two-hop-replication.ipynb` (new notebook)
**Input:** `eval/prompts/two-hop-facts-v1.json` (60 facts, Masri wording reviewed 2026-12-15)
**Predecessors:** notebooks 07, 08 and 09, as corrected on 2026-12-15

Items marked **(my call)** were settled while writing this document and approved with it.
Everything else was agreed beforehand or follows from the project's conventions.

## Motivation

Notebooks 07–09 tell one story: Gemma-2-2B answers Masri less confidently than MSA, passes
through English on the way to an Arabic answer, and loses most on Masri when its weights are
squeezed to 4 bits, while Tiny Aya does better. All of it rests on **one fact** (Suez Canal →
Egypt → Cairo). The notebooks now say so. This one finds out which parts survive on many facts.

Comparing the two models also needs a fair setup. Notebook 08 ran Gemma and notebook 09 ran
Tiny Aya with different prompts, different quantizers and different number formats. Here
all three models get the same of each.

**What success looks like:** a reader who doubts the earlier notebooks can open this one, see
the rules that were fixed before the results, and find for each earlier claim one of three
answers: *holds*, *doesn't hold* or *can't tell*. All three are acceptable outcomes.

**What failure looks like, even if the code works:** rules adjusted after seeing results, a
"can't tell" written up as a "no", or a difference between languages that is really a
difference in how many pieces the tokenizer cuts the answer into.

## Prior work to cite

- [Wendler et al. 2024](https://arxiv.org/abs/2402.10588): Llama-2 reads out English words in
  its middle layers on non-English prompts. They interpret this as a concept space that sits
  closer to English, not as literal translation. The notebook keeps that distinction.
- [Biran et al. 2024](https://arxiv.org/abs/2406.12775): in two-hop questions the middle entity
  (here, the country) is resolved in early layers and the second step comes later.
- [Yang et al. 2024](https://arxiv.org/abs/2402.16837) and their
  [follow-up on shortcuts](https://arxiv.org/abs/2411.16679): a right two-hop answer does not
  prove that two hops happened.
- [Tiny Aya report](https://arxiv.org/abs/2603.11510): the source for what Base and Earth are.

## Approaches considered

| | What it is | Trade-off |
| :--- | :--- | :--- |
| **A. One notebook (chosen)** | Accuracy, English-or-Arabic, and quantization in one place, ending in one verdict table | Long, but a reader gets every answer from one link, and the same scores feed every act |
| B. Two notebooks | Behaviour and layers in one, quantization in the other | Shorter reads, but the measuring method is explained twice and the verdicts are split |
| C. A plus a causal test | Also swap the country inside the model and watch the answer change | The strongest evidence, but it needs its own controls, and is only worth doing for patterns that replicate |

A was picked by the project author. C is the natural follow-up.

## The claims under test

Each claim comes from an earlier notebook. Each one gets one number per fact, and the number
is written so that **positive means "as claimed"**.

| # | Claim | From | Number per fact | Too small to matter |
| :--- | :--- | :--- | :--- | :--- |
| C1 | Gemma: English and MSA are level | 07 | right in English − right in MSA | 10 points |
| C2 | Gemma: Masri is below MSA | 07 | right in MSA − right in Masri | 5 points |
| C3 | Gemma: on MSA prompts, the English name leads before the Arabic one | 07 | English-lead score, MSA | 1 layer |
| C4 | Gemma: that English lead is smaller on Masri than on MSA | 07 | English-lead score, MSA − Masri | 1 layer |
| C5 | Gemma: a question mark is on top in L20–L22 on Masri, more than on MSA | 07 | count of those 3 layers, Masri − MSA | 0.5 layers |
| C6 | Tiny Aya: no English lead on MSA prompts | 09, first version | English-lead score, MSA | 1 layer |
| C7 | Gemma: Int4 costs Masri more than English | 08 | Int4 loss, Masri − English | 0.25 |
| C8 | Gemma: Int4 costs Masri more than MSA | 08 | Int4 loss, Masri − MSA | 0.25 |
| C9 | Int4 costs Masri less in Tiny Aya than in Gemma | 09, first version | Int4 loss on Masri, Gemma − Tiny Aya | 0.25 |
| C10 | NF4 costs less than Int4 | 09 | Int4 loss − NF4 loss, averaged over the three languages | 0.25 |

C6 and C9 get one verdict for Tiny Aya Base and one for Earth. C10 gets one for each of the
three models. That makes 14 verdicts in all.

The "too small to matter" sizes are **(my call)**. A loss of 0.25 in log-odds means the odds
of the right answer fall by about a fifth.

## Verdict rules, fixed in advance

Resample the facts 10,000 times (seed 0) and take the middle 95% of the averages as the
interval. Both sides of a comparison always use the same resampled facts. For C7–C10, the four
positions of the 4-bit groups are resampled as well (see "How quantization is measured").

- **Holds:** the interval is entirely above zero, and the average is at least the "too small
  to matter" size.
- **Doesn't hold:** the interval's upper end is below the "too small to matter" size. This
  covers both "no real effect" and "the effect goes the other way".
- **Can't tell:** anything else.

C1 and C6 claim that something is *absent*, so their rule is turned round:

- **C1** holds if the whole interval is inside ±10 points. It doesn't hold if the interval
  excludes zero and the average is at least 10 points in either direction.
- **C6** holds if the upper end of the English-lead interval is below 1 layer. It doesn't hold
  if the interval is above zero and the average is at least 1 layer.

Three further rules:

1. **The Suez fact (h01) is left out of every verdict (my call).** The claims came from that
   fact, so it cannot also test them. It stays in the notebook as the worked example, and Cairo
   stays in the list of possible answers. Verdicts therefore use 39 capital facts.
2. **Language facts are reported separately and never decide a verdict.** Their answers often
   echo the country's name (Thailand → Thai), which makes the second step easier.
3. **Fourteen verdicts will produce some flukes.** Beside each one, the table says whether it
   would still stand with a stricter interval (99.64%, which is 5% shared across 14)
   **(my call)**.

**What 39 facts can show.** If a quarter of the facts are answered differently in two
languages, the accuracy interval is about ±15 points. Smaller gaps will usually come out as
"can't tell". C1 can only hold if no more than two facts differ. The notebook says this
before showing any accuracy result.

## How an answer is scored

**The problem.** In Gemma's tokenizer, all 60 English answers are a single token, but only 6
of the 60 Arabic ones are. In Tiny Aya it is 48 and 8. The probability of the first
token therefore means different things in different languages and cannot be compared.

**The method.** Score whole answers, as a multiple-choice question:

1. For each prompt, take every candidate answer of that kind: 40 capitals or 20 languages.
   English prompts use the English names and Arabic prompts the Arabic ones.
2. Compute the probability of the whole answer, one token after another, following the prompt
   and a space.
3. Add up the probabilities of every accepted spelling of that answer (next section). Everyday
   language names (الفرنساوي) are accepted on MSA prompts as well as Masri ones.
4. The **share** is the right answer's probability divided by the total over all candidates.
   The model is **right** if the right answer ranks first.

Open-ended generation was tried and dropped: these are base models, and they drift into blank
lines or repeat the prompt.

**Reported beside it, with no verdict attached:**

- The raw whole-answer probability, to connect with notebooks 07–09. It is shown for the main
  spelling alone and for all spellings together.
- **A popularity check.** Score the candidates after a prompt with no clue in it
  («عاصمة الدولة هي», «عاصمة البلد هي», "The capital of the country is", and the same for
  languages), subtract that in log terms, and recompute accuracy. This shows how much of a
  score is just the model liking famous capitals.

**The single steps.** `hop1` (clue → country) is scored over the 44 countries and `hop2`
(country → answer) over the same candidates as the two-hop question. They separate "didn't
know the facts" from "knew both and failed to combine them".

### Arabic spelling: accept every ordinary way to write a name

**Why it matters.** The same Arabic name is written in several ways, above all with or without
its hamza. Counting only one spelling loses probability in Arabic that English never loses,
and it can hit Masri and MSA differently. A test on Indonesia, which is not in the facts list,
shows how much. For Tiny Aya Base, the standard spelling إندونيسيا holds 61% of the name's
probability on an MSA prompt and only 20% on a Masri one. Most of the rest goes to اندونيسيا.
Scored on one spelling, that would look like a Masri weakness.

**The rule.** Spellings are generated by code, the same way for every name, and their
probabilities are added:

| Where | Counted as the same letter | Example |
| :--- | :--- | :--- |
| Alef at the start of a word, also after `ال` | أ إ آ ا | أوسلو، اوسلو |
| Hamza on an alef inside a word | أ إ ا | — |
| End of a word | ة ه | القاهرة، القاهره |
| End of a word | ا ة ه | سوريا، سورية، سوريه |
| End of a word | ي ى | أبوظبي، أبوظبى |

Names that differ by more than this (المجر and هنغاريا) are listed by hand, in the facts file
or in the table below. Two different answers may never share a spelling. If one spelling of a
name is the start of another spelling of the same name, only the shorter is counted.

**Does the rule catch enough?** It was compared with a search through the model's own most
likely next tokens, which keeps anything that matches the name once hamzas, final letters and
capitals are ignored. The test used Suez and facts outside the list: 17 Arabic prompts and 14
English ones.

| Share of the name's probability that is counted | Gemma, lowest / middle | Tiny Aya Base, lowest / middle |
| :--- | :--- | :--- |
| English, one spelling | 99% / 100% | 98% / 100% |
| Arabic, one spelling | 21% / 88% | 20% / 89% |
| Arabic, all spellings by the rule | 89% / 100% | 95% / 100% |

English needs no such rule. What the rule still misses in Arabic is mostly the same spelling
cut into different tokens. The `آ` form was added to the rule after a first pass of this test
showed it was missing. The search itself is too slow to run on all candidates, so the notebook
uses the rule, then repeats the search on the right answers only and reports what was missed.

### Accepted country names

Some countries have several ordinary names. These are in the facts file under
`country_aliases`, added before any model run, and used only for scoring `hop1`.

| Country | Also accepted, English | Also accepted, Arabic |
| :--- | :--- | :--- |
| the United Kingdom | the UK, Britain, Great Britain, England | المملكة المتحدة، إنجلترا |
| the United States | the US, the USA, America | الولايات المتحدة |
| the Netherlands | Holland | — |
| Saudi Arabia | — | المملكة العربية السعودية |
| Uruguay | — | أوروغواي |
| Hungary | — | هنغاريا |
| Thailand | — | تايلند |

The spelling rule is applied to these too. It already covers سورية and إيرلندا, so they need no
row. المجر is the main name for Hungary in both MSA and Masri; هنغاريا is the extra one.

No name may be the start of a different country's name, or probability would be counted twice.
The notebook checks this in both tokenizers.

## How "English or Arabic first" is measured

The **logit lens** reads a middle layer as if it were the last one. Here it answers one
question at each layer of an Arabic prompt: is the right capital identifiable by its English
name, its Arabic name, both or neither?

1. **Which capitals can be used.** The lens sees one token at a time, so a capital counts only
   if the first piece of its name is not shared with any other of the 40, in both scripts. In
   Arabic this covers every hamza form of the main spelling (أوتاوا، اوتاوا), and their
   probabilities are added. That leaves 27 for Gemma and 26 for Tiny Aya, with 24 in common.
   Without Suez it is 26, 25 and 23.
2. **Correcting for common pieces.** Many Arabic first pieces are one or two letters. In Gemma,
   الخرطوم starts with a bare `ال`, which is likely after almost any prompt. So at each
   layer, each piece's average score over the *other* capital prompts in the same language is
   subtracted.
3. **Reading a layer.** Rank the right capital among the usable ones, once by English names and
   once by Arabic first pieces. A tie does not count as first. "English leads" means first in
   English and not in Arabic. "Arabic leads" is the reverse.
4. **English-lead score for a fact:** layers where English leads minus layers where Arabic
   leads, over the second half of the model without the output layer. That is L13–L24 of 26
   for Gemma and L18–L34 of 36 for Tiny Aya.
5. **Guard.** If the Arabic pieces cannot pick out the right capital at the *output* layer for
   at least half the usable facts (without Suez), the measure is too weak to judge. The claims
   that rely on it (C3, C4, C6) then become "can't tell" for that model. C4 needs this on both MSA and Masri
   **(my call)**.

The verdict uses every usable fact, right or wrong. The same score for only the correctly
answered facts is shown beside it. English prompts are run as a sanity check, since English
should lead there.

## How quantization is measured

Four versions of each model, with the same code for all three:

| Version | Rounding |
| :--- | :--- |
| Baseline | float32 |
| Int8 | symmetric, one scale per channel |
| Int4 | symmetric round-to-nearest, groups of 64 weights, four group positions |
| NF4 | 4-bit levels spaced for bell-shaped weights, groups of 64, four group positions |

- Embeddings and the output layer are never quantized.
- Int4 and NF4 share a group size, so C10 compares the rounding and not the grouping. In
  notebook 09 the sizes were 128 and 64, and notebook 08 used 128 for Int4.
- Only the 40 capital questions are run on quantized weights. Language facts never decide a
  verdict, and this keeps the run near an hour.
- This is simulated: weights are rounded and stored back as float32. It measures damage to
  answers, not memory or speed.

**Four group positions.** 4-bit rounding picks one scale per group of 64 neighbouring weights.
Where the groups start is arbitrary, yet it changes the answer a lot. This is the Suez fact in
Gemma, as the change in P(Cairo) from baseline:

| Int4 grouping | English | MSA | Masri |
| :--- | ---: | ---: | ---: |
| Notebook 08: groups of 128, its weight layout | −40% | −56% | −66% |
| Groups of 128, this notebook's layout | −10% | −31% | −24% |
| Groups of 32 | +47% | −55% | −23% |
| Groups of 256 | +37% | −9% | −51% |
| Groups of 64, starting at weight 0 | −34% | −76% | −57% |
| Groups of 64, starting at weight 16 | −33% | −62% | −51% |
| Groups of 64, starting at weight 32 | +2% | −68% | −22% |
| Groups of 64, starting at weight 48 | −18% | −40% | +14% |

The first row reproduces notebook 08 exactly. Masri loses more than MSA in only two of the
eight rows. This rounding luck is shared by every fact, so more facts alone cannot average it
away. Int4 and NF4 are therefore each run with groups starting at weight 0, 16, 32 and 48. A
fact's loss is the average over the four, and the interval resamples the four positions along
with the facts. Four is a small number, so the intervals are still somewhat too narrow.

**The number: loss in log-odds.** Take the log-odds of the right answer against all other
candidates, at baseline minus after quantization. Percentage drops, used in notebooks 08 and
09, look dramatic when the starting probability is tiny. Accuracy barely moves when the model
was already wrong. Log-odds avoid both problems.

Shown beside it: accuracy at each precision, and how many answers flip from right to wrong
*and* from wrong to right. C9 is also shown for only the facts that both models get right at
baseline, because a model that knows less has less to lose.

## Act structure

Each act opens with what the earlier notebook claimed and why one fact could not settle it.

- **Act 0 — Setup and a look at the facts.** Versions, seed, commit and the facts file's
  checksum. Show five facts in all three phrasings, right to left, with how each tokenizer
  splits them. Show the claims table and verdict rules here, before any result.
- **Act 1 — The measuring stick, by hand.** One fact, Suez, on Gemma. Show the first-token
  problem, then the spelling problem (القاهرة and القاهره). Score Cairo against three other
  capitals step by step, then against all 40. Two checks against notebook 07 must pass (see
  Safeguards).
- **Act 2 — Who gets it right?** Accuracy for three models in three languages, then the single
  steps, then the popularity check. Places are also shown apart from people and companies.
  *Feeds C1 and C2.*
- **Act 3 — English or Arabic first?** One fact's layers by hand, then the share of facts led
  by each script at every layer, then the question-mark count. *Feeds C3–C6.*
- **Act 4 — Squeeze the weights.** Round one small row of weights by hand, show the grouping
  table on Suez, then run all versions. *Feeds C7–C10.*
- **Act 5 — The verdicts.** The claims table again, now with average, interval, verdict and
  strict-interval column. Then what the notebook cannot say, and what comes next.

## Build settings

**Models**, all through Hugging Face `transformers` so that one code path serves all three.
Pass the revision explicitly, because the local default for Tiny Aya Base points to an older
snapshot without weights.

| Model | Revision | Role |
| :--- | :--- | :--- |
| `google/gemma-2-2b` | `c5ebcd40d208330abc697524c919956e692655cf` | The model behind notebooks 07 and 08 |
| `CohereLabs/tiny-aya-base` | `d62ac17e241c871fc52e9a95d7b0e2615189d7d5` | The fair match: both are base models |
| `CohereLabs/tiny-aya-earth` | `0624fafbe200f930b89566fc4ec4da314ba48d89` | The model behind notebook 09, fine-tuned from Base |

- **Prompts** are the plain text in the facts file, for all models. Notebook 09 used a chat
  template, so its numbers will not match these.
- **Reading layer `k`.** Use `hidden_states[k + 1]`, apply the final norm, then the output
  layer. The last entry is already normed, so it must not be normed again. Multiply by
  `logit_scale` for Tiny Aya (1.0), and apply `30·tanh(z/30)` for Gemma.
- **Gemma runs with `attn_implementation="eager"`.** This reproduces notebook 07's layer table
  exactly. The faster mode differs slightly, by up to 0.004.
- **One model in memory at a time.** Each takes 14–27 GB in float32.
- **The prompt is computed once**, then all candidate answers are scored from it in one padded
  batch. Tested against scoring each full sentence: the largest difference is 0.00007 in log
  probability, and it is about two to four times faster.
- **No new dependencies.** Charts use `matplotlib`, so they show on GitHub. Chart labels stay
  in Latin script, and Arabic appears in right-to-left HTML tables **(my call)**.

**Time.** About 149,000 short answers per model, counting every spelling and group position. At
the measured speed that is about 14 minutes for Gemma and 20 for each Tiny Aya. The spelling
search on the right answers adds about 8 minutes, so the first run takes a little over an hour.
Later runs read saved scores.

**Saved files (my call).** Scores per fact go to `notebooks/results/nb10/*.csv` and are
committed, so every verdict can be recomputed without a GPU. Larger intermediate files go to
`notebooks/results/nb10/cache/`, which needs a new `.gitignore` line. Cache names include the
model revision, precision, facts checksum and a scoring version, so a changed input never
reuses old scores.

## Safeguards

- **Rules first, results second.** This document and the facts file are committed before any
  model sees the other 59 facts. Development uses only Suez and made-up facts outside the
  list.
- **Checks that must pass before the full run:**
  - Suez gives 0.243 / 0.241 / 0.134 in English / MSA / Masri, with the main spelling alone as
    in notebook 07.
  - Layers 19–25 match notebook 07's table. For example, MSA at L22 reads `' Cairo'` at 0.764.
  - The lens at the last layer equals the model's real output, for all three models.
  - A batched, padded score equals the same score computed alone.
  - No spelling belongs to two different answers.
  - Restoring the original weights after quantizing gives the baseline scores again.
  - The verdict function gives the right answer on three invented datasets: a clear effect, no
    effect and a noisy one.
- **A failed check stops the notebook. A surprising result does not.** Results are saved and
  reported whatever they are.
- **Any later change to a rule** is written into this document with its date and reason, and
  mentioned in the notebook beside the verdict it affects.

## Limits the notebook must state

- Thirty-nine capitals is a small sample, and the facts were hand-picked to be well known.
- A right answer does not prove two steps. The model may link "Suez Canal" and "Cairo"
  directly.
- Masri prompts about places have no verb where MSA has `تقع`, so they are a word shorter.
  Prompts about people and companies match in length, which is why they are shown separately.
- English names are mostly one token and Arabic ones are pieces, so the lens may simply read
  English more easily. The correction and the guard reduce this but do not remove it.
- The lens shows what can be read from a layer, not what the model uses. "English leads" does
  not mean "the model translates".
- Earth is tuned for chat and gets plain prompts here, which may hold it back.
- Four group positions give only a rough idea of rounding luck, and real 4-bit formats choose
  their groups in their own way.
- Some Arabic probability is still missed (up to 11% of a name's total in the spelling test), and
  almost none in English.

## Out of scope

- Swapping the country inside the model, or any other causal test (approach C).
- Looking for the country at the clue's position in the prompt.
- Real 4-bit formats such as GPTQ or AWQ, and any measure of speed or memory.
- Other models, other dialects and new facts.

## Deliverables, in order

1. The facts file with `country_aliases` added, its `.md` mirror updated, and this document.
   Committed before step 3.
2. `notebooks/10-two-hop-replication.ipynb`, with the checks passing on Suez.
3. The full run: notebook saved with its outputs, plus the CSV files.
4. `README.md`: an entry for notebook 10 and the roadmap item ticked, stating the verdicts as
   they came out.
5. One line at the top of notebooks 07, 08 and 09 that links to the verdict on each one's
   claims **(my call)**.

## Changes after approval

| Date | Change | Reason | Approved |
| :--- | :--- | :--- | :--- |
| 2026-12-15 | Int4 and NF4 run with four group positions, and the C7–C10 intervals resample them | A trial on Suez showed that moving the groups alone changes Gemma's Masri result from −57% to +14% | 2026-12-15 |
| 2026-12-15 | Quantized runs use the 40 capital questions only | Keeps the longer run near an hour | 2026-12-15 |
| 2026-12-15 | **After the results were in:** four extra checks in the notebook, each labelled there as added later. They show which capitals each model likes when there is no clue, how Tiny Aya Earth writes Stockholm, whether English names are easier to read everywhere, and every verdict again with one question left out or with other random draws | Two numbers looked wrong (32 → 8 right after subtracting the liking, and 3% of Stockholm counted). C5 and C7 end very close to the line. The review asked for a second look at the English lead | 2026-12-22 |
| 2026-12-15 | **After the results were in:** a missing layer score now stops the notebook instead of being read as "first" | Found in review. No score is missing in the saved tables, and no verdict changed | 2026-12-22 |

The first two were made before any model saw the other 59 facts. None of the four changed a
claim, a "too small to matter" size, a score or a verdict.

## Left to the builder

Cell boundaries, chart design, variable names and how the cache is laid out. Helper functions
stay in the notebook, so it can be read on its own.
