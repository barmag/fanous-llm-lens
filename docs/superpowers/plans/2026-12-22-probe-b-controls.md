# probe_b Controls Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the notebook that teaches which controls make a probe's score believable, ending in two verdicts under rules fixed in advance.

**Architecture:** All measuring code goes in `notebooks/education/probes.py`, so tests cover it and nb05 can reuse it. The notebook only calls it, shows results and explains them. Ten small models are trained one at a time and cached.

**Tech Stack:** numpy, torch 2.5.1+rocm6.2, scikit-learn, plotly, pytest

**Spec:** `docs/superpowers/specs/2026-12-22-probe-b-controls-design.md`

## Global Constraints

- No new dependencies. `probes.py` stays one self-contained file that Colab can download.
- Run with `.venv/bin/python` or `uv run --no-sync`. GPU runs need `HSA_OVERRIDE_GFX_VERSION=11.0.0`.
- Seeds 0–9; 5 folds; 2,000 redraws; 95% interval; limit 0.05; checks pass from 0.45 to 0.55.
- 20,000 word occurrences drawn with seed 0; pieces seen at least 20 times; 20 frequency groups.
- GPU cap 2 GiB. Stop below 8 GiB free system memory or 2 GiB free GPU memory.
- Say "tweet-leaning", never "Masri", for the piece label.
- **Do not compute any trained score on frequency-balanced pieces before Task 5.**
- No project-process talk in notebook text. One reference notebook, no exercise twin.
- `probe_a` keeps its results: 9,125 pieces, dialect AUC 0.981 trained.

## Review Focus

1. A run is killed while saving a model: the next run must not load half a file. (Task 1)
2. Memory runs short at model 7: models 0–6 stay cached and the message says what to do. (Task 1)
3. Many pieces share one count, so frequency groups come out uneven or empty: balancing still works. (Task 2)
4. A label has too few examples for 5 folds: a clear error, not a misleading score. (Task 2)
5. An interval edge falls exactly on 0 or 0.05: exactly one verdict applies. (Task 2)

## Files

| File | Change |
|---|---|
| `notebooks/education/probes.py` | Training cache, memory limits, controls, scoring, verdicts, larger synthetic corpus |
| `tests/education/test_probes.py` | New; CPU only, no network |
| `notebooks/education/probe_b_controls_reference.ipynb` | New |
| `notebooks/education/verify_notebooks.py` | `probe_b` entry |
| `README.md` | Probing-ladder row and roadmap line |

---

### Task 1: Train ten models within the memory limits

**Files:** modify `probes.py`; create `tests/education/test_probes.py`

**Interfaces — produces:**
- `check_memory(min_ram_gb=8.0, min_gpu_gb=2.0) -> None`, raises `RuntimeError`
- `available_ram_gb() -> float | None` (`MemAvailable` from `/proc/meminfo`; `None` where that file is missing, which skips the check)
- `train_zero_layer(...)`: same signature; result also has `"w_e_init"` (CPU tensor, or `None` from an old cache)
- `TablePair(seed: int, trained: np.ndarray, untrained: np.ndarray, losses: list[float])`
- `train_table_pairs(cfg, token_ids, seeds, cache_dir=None, gpu_cap_gb=2.0) -> list[TablePair]`

- [ ] **Step 1: Write failing tests** (vocabulary 30, 8 dimensions, 5 steps, CPU)
  - `test_initial_table_is_the_real_start`: `w_e_init` equals the table of a fresh model built after `torch.manual_seed(seed)`, and differs from the trained table
  - `test_cache_matches_seed_and_steps`: with one `cache_path`, changing `seed` or `max_steps` retrains; repeating the same settings returns identical weights and `w_e_init`
  - `test_old_cache_loads`: a file with only today's five keys loads when seed is 0 and `max_steps == len(losses)`, with `w_e_init is None`
  - `test_old_cache_is_retrained_for_pairs`: `train_table_pairs` never returns a pair without its starting table
  - `test_failed_save_leaves_no_cache`: with `torch.save` patched to write bytes and then raise, `cache_path` does not exist
  - `test_low_memory_stops_and_keeps_finished_models`: `available_ram_gb` patched to return 50, 50, 3 gives a `RuntimeError` containing "3.0 GB", "8" and "free"; two cache files remain
  - `test_unknown_memory_is_allowed`: `available_ram_gb` returning `None` does not raise
- [ ] **Step 2:** Run `.venv/bin/python -m pytest tests/education/test_probes.py -q`. Expected: failures for missing names.
- [ ] **Step 3: Implement.**
  - Save to a temporary file in the same folder, then `os.replace`.
  - Store `seed`, `max_steps` and `w_e_init` in the cache. A missing seed means 0; missing steps means `len(losses)`.
  - Pair files are `cache_dir/seed{seed}.pt`. Call `check_memory` before each model that needs training.
  - Cap with `torch.cuda.set_per_process_memory_fraction(gpu_cap_gb * 2**30 / total)`. After each model, copy both tables to numpy, drop the model and call `torch.cuda.empty_cache()`.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(probes): train cached model pairs within memory limits`

### Task 2: Controls, scoring and verdicts

**Files:** modify `probes.py`, `tests/education/test_probes.py`

**Interfaces — consumes:** `TablePair`. **Produces:**
- `sample_words(sentences, n=20_000, seed=0) -> tuple[list[str], np.ndarray]`: distinct words, and the word index of each occurrence
- `coin_flip_labels(n, seed) -> np.ndarray`
- `split_auc(x, y, occ, seed, by: Literal["occurrence", "word"]) -> float`: 30% test; every occurrence counts
- `heldout_auc(x, y, seed, n_folds=5) -> float`: each item counts once
- `source_counts(id_lists, register, vocab_size) -> np.ndarray` with shape `[2, vocab]`, row 1 = tweets
- `tweet_leaning(counts) -> np.ndarray`: 0.5 added to counts, divided by each source's raw total; a tie is 0
- `arabic_only(id_to_str, vocab_size) -> np.ndarray` of bool: whole string matches `[\u0621-\u064A]+`
- `balance_by_frequency(y, totals, seed, n_groups=20) -> np.ndarray` of indices
- `Gain(trained, untrained, gain, low, high, per_seed)`
- `paired_gain(pairs, y, chosen=None, n_boot=2_000, seed=0) -> Gain`; `pairs` is a list of `(x_trained, x_untrained)`, `chosen` one index array per pair
- `verdict(gain, checks: dict[str, float], limit=0.05) -> str`, one of `"learned"`, `"learned, but too small to matter"`, `"not learned"`, `"can't tell"`

- [ ] **Step 1: Write failing tests**
  - `test_heldout_folds_share_no_word`: labels random per word, features one-hot per word: `heldout_auc` is within 0.1 of 0.5, while `split_auc(by="occurrence")` is above 0.8
  - `test_word_split_holds_words_out`: on the same data, `split_auc(by="word")` is within 0.1 of 0.5
  - `test_balance_equalises_every_group`: equal class counts in each group, including when 80% of pieces share one count
  - `test_balance_removes_frequency`: a label made from frequency scores above 0.8 from log count before balancing and 0.40–0.60 after
  - `test_tweet_leaning_uses_rates_not_counts`: totals of 1,000 and 100, piece counts of 20 and 10, gives 1
  - `test_arabic_only`: كتاب true; `[UNK]`, `abc`, `١٢`, `كتاب!` false
  - `test_planted_signal_is_learned`: 600 items, 5 pairs, label added to one trained dimension: `"learned"`
  - `test_two_untrained_tables_are_not_learned`: 1,500 items, 10 pairs, fixed seed: not `"learned"`
  - `test_too_few_examples_raises`: 3 positives with 5 folds raises `ValueError` naming the count
  - `test_verdict_rules`, by `(low, high)`: (0.01, 0.06) learned; (0.01, 0.05) learned; (0.01, 0.04) too small; (0.0, 0.04) not learned; (−0.04, 0.04) not learned; (−0.05, 0.04) can't tell; (−0.01, 0.05) can't tell; (0.01, 0.06) with a check at 0.56 can't tell; checks at exactly 0.45 and 0.55 pass
- [ ] **Step 2:** Run the test file. Expected: failures for missing names.
- [ ] **Step 3: Implement.** Within each fold, replace decision scores by rank divided by fold size, then pool. `paired_gain` runs each classifier once and redraws only the scored items: draw one set of item counts per redraw across *all* items, apply it to every pair through a weighted AUC, then redraw which pairs are averaged. Group edges are quantiles of log count; empty groups are skipped.
- [ ] **Step 4:** Run the test file. Expected: all pass, in under a minute.
- [ ] **Step 5:** Commit: `feat(probes): word and frequency controls, paired gains, fixed verdict rules`

### Task 3: Larger synthetic corpus

**Files:** modify `probes.py`, `tests/education/test_probes.py`

**Interfaces — produces:** `synthetic_control_corpus(n_per_source=400, n_words=400, seed=0) -> dict`, same shape as `load_dialect_corpus`

- [ ] **Step 1: Write the failing test** `test_synthetic_corpus_supports_every_step`: at least 300 distinct words, all Arabic letters; 15–60% start with ال; the most common word appears at least 20 times as often as the median; with pieces seen 3 or more times and 5 groups, balancing keeps at least 40 pieces; the same seed gives the same corpus. The existing `synthetic_dialect_corpus` output is unchanged.
- [ ] **Step 2:** Run it. Expected: missing name.
- [ ] **Step 3: Implement:** random 3–6 letter words, 1/rank frequencies, and a different per-word preference for each source.
- [ ] **Step 4:** Run the test file. Expected: all pass.
- [ ] **Step 5:** Commit: `test(probes): synthetic corpus large enough for held-out words`

### Task 4: The complete notebook, before any real run

**Files:** create `probe_b_controls_reference.ipynb`; modify `verify_notebooks.py`

**Interfaces — consumes:** everything above. Settings read through `globals().get`, as in `probe_a`: `FORCE_SYNTHETIC`, `MAX_MSA=8000`, `MAX_MASRI=4000`, `MAX_STEPS=2000`, `D_MODEL=256`, `N_MODELS=10`, `N_WORDS=20000`, `MIN_COUNT=20`, `N_GROUPS=20`, `N_BOOT=2000`

- [ ] **Step 1:** Add `mock_probe_b` with `FORCE_SYNTHETIC=True`, `MAX_STEPS=30`, `D_MODEL=32`, `N_MODELS=2`, `N_WORDS=2000`, `MIN_COUNT=3`, `N_GROUPS=5`, `N_BOOT=100`, and a `probe_b` stage that fails if the notebook is missing. Run `.venv/bin/python notebooks/education/verify_notebooks.py probe_b`. Expected: FAIL, notebook missing.
- [ ] **Step 2:** Write the notebook with the spec's eight steps, one idea per cell. Load the corpus from `checkpoints/probe_a/corpus.json` and cache models in `checkpoints/probe_b/`; use no cache for synthetic data. Read the dataviz skill before writing charts. Print the tokenizer name, five words with pieces and Buckwalter, each verdict with its interval, and peak GPU memory. State the verdict rules above the cells that apply them. Leave results out of the text.
- [ ] **Step 3:** Run the `probe_b` check, then `probe_a`. Expected: SUCCESS for both.
- [ ] **Step 4:** Time steps 1–4 on real data with the untrained tables only. If scoring all ten pairs would push a cached re-run past 10 minutes, cache the scores; do not change the rules.
- [ ] **Step 5:** Commit: `feat(probe_b): complete notebook, before any real run`

### Task 5: Run it and write up the result

**Files:** modify the notebook, `README.md`, and the spec's "What was already seen" only if a correction is needed

- [ ] **Step 1:** Check free memory. If less than 8 GiB is available, stop and ask the author to free some.
- [ ] **Step 2:** Run with `jupyter nbconvert --execute` into a copy outside the repository, on the GPU. Expected: exit 0, ten models cached, peak GPU memory below 2 GiB.
- [ ] **Step 3:** Run again from the cache. Expected: the same numbers, in under 10 minutes.
- [ ] **Step 4:** Test each verdict's stability with 10 other redraw seeds, and report how many agree. The fixed seed's verdict stands.
- [ ] **Step 5:** Write the results into the text using only the wording each verdict allows. Recompute every quoted number from the run and compare. Clear the outputs.
- [ ] **Step 6:** Add the README row `p_b` and roadmap line, giving the result rather than the topic.
- [ ] **Step 7:** Run all four test folders in parallel, `ruff format --check` and `ruff check` on the changed Python files (no new errors; `probes.py` and `verify_notebooks.py` have 22 today), and the `probe_a` and `probe_b` checks. Expected: all pass.
- [ ] **Step 8:** Commit with the result in the message, for example `feat(probe_b): <verdict for ال>; <verdict for tweet-leaning pieces>`. Do not push or merge without the author's approval.
