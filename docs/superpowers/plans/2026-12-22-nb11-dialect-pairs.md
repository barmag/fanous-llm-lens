# nb11 dialect pairs: implementation plan

**Goal:** build `notebooks/11-dialect-pairs.ipynb` and get its three verdicts.
**Spec:** [design](../specs/2026-12-22-nb11-dialect-pairs-design.md), approved 2026-12-22, with a Lebanese example shown
and marked as unchecked by a Lebanese speaker.

1. **Code,** test-first, in `notebooks/dialect_probe.py`: `merge_ya`, `load_tweets`, `without_places`, `draw_pairs`,
   `gain_difference`, `difference_verdict`; `score_layers` and `cached_words` work without a second dataset. nb05's
   cached scores and saved results must not change.
2. **Notebook,** committed before any model is scored on Egyptian vs Lebanese.
3. **Run,** then write up, re-run from cache, check for leaked text, run all tests, update the README.

No push or merge without the author's word.
