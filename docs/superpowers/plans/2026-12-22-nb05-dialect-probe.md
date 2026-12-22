# nb05 dialect probe: implementation plan

**Goal:** build `notebooks/05-dialect-probe-masri.ipynb` and get its three verdicts.
**Spec:** [design](../specs/2026-12-22-nb05-dialect-probe-design.md), approved 2026-12-22.
**Files:** `notebooks/dialect_probe.py` (all measuring code), `tests/dialect_probe/test_dialect_probe.py`,
the notebook, `notebooks/results/nb05/` (scores only), README, spec results section.

## Constraints

- No dataset text in git, in outputs or in test files. Annotator columns are never read.
- Complete code and notebook are committed before the first real score is computed.
- Speed and position checks may run the model, but must not compute any AUC on the true labels.
- One model at a time, GPU capped at 8 GiB; stop if under 16 GiB RAM or 8 GiB GPU is free.
- No push or merge without the author's word.

## Decisions the spec left open

- **Positions:** right-aligning was planned, then dropped after the check in task 5 (see the spec). Pairs match on piece count instead.

- **Windows start with a space,** so every word is split as it is mid-sentence. Pairs with a window over 32 pieces are dropped.
- **Choosing layer and regularisation:** in each outer fold, the next fold is held out from training to choose them, then
  the probe is refitted on all four training folds.
- **Shuffled labels:** a coin per article decides whether all its labels flip.
- **The probe is fitted on the GPU** (same objective as scikit-learn's), and a test compares the two.

## Tasks

1. **Data:** `clean`, `load_youm7`, `load_dial2msa`, `fetch`, `article_folds`, `matched_windows`.
   Tests: HTML and diacritics; unanimous labels only; no article in two folds; pairs share word and fold; the cap; repeatable.
2. **Probes:** `fit_probe`, `fold_scores`, `words_scores`, `transfer_scores`, `flip_by_article`.
   Tests: agrees with scikit-learn; planted signal found; noise gives 0.5; the test fold never affects a choice.
3. **States:** `encode_windows`, `read_states`, `word_vectors`, `random_twin`.
   Tests on a tiny random GPT-2: layer 0 identical inside a pair; padding changes nothing; matches Hugging Face hidden states.
4. **Verdicts:** `gain`, `verdict`. Tests: every row reachable; interval redraws whole groups.
5. **Speed and position check** on the real model, no true-label scores. Fix the row count.
6. **Notebook**, committed before the real run. Then run, write up, verify in a second run, independent look, README.
