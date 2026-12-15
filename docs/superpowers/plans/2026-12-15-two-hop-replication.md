# Two-Hop Replication (Notebook 10) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `notebooks/10-two-hop-replication.ipynb`, which tests ten claims from notebooks 07–09 on 60 two-hop facts and gives each one a verdict under rules fixed in advance.

**Architecture:** One self-contained notebook, built act by act. Reusable functions live in code cells whose first line starts with `# lib:`, and pytest runs those cells without a GPU. Each act scores the three models one at a time, caches every finished piece, and saves a small CSV that the verdicts are computed from. Until Task 9, models only ever see a small development facts file.

**Tech Stack:** torch 2.5.1+rocm6.2, transformers <5, numpy, pandas, matplotlib, nbformat/nbconvert, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-two-hop-replication-design.md`

## Global Constraints

- **Branch:** `nb10/two-hop-facts`. Never commit to `main`. Do not push or merge without the project author's word.
- **Rules first:** no model may see facts h02–h60 before Task 9. Development runs use `tests/two_hop/dev-facts.json`.
- **No new dependencies.** Run Python as `.venv/bin/python` (a bare `uv run` would remove the ROCm build of torch).
- **Environment for GPU runs:** `HSA_OVERRIDE_GFX_VERSION=11.0.0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false`.
- **Models and revisions**, always passed explicitly: `google/gemma-2-2b` at `c5ebcd40d208330abc697524c919956e692655cf` with `attn_implementation="eager"`; `CohereLabs/tiny-aya-base` at `d62ac17e241c871fc52e9a95d7b0e2615189d7d5`; `CohereLabs/tiny-aya-earth` at `0624fafbe200f930b89566fc4ec4da314ba48d89`. All in float32, one in memory at a time.
- **Seed 0; 10,000 resamples; strict level `1 - 0.05 / 14`.**
- **Verdict words, exactly:** `holds`, `doesn't hold`, `can't tell`.
- **Suez (`h01`) and language facts never enter a verdict.**
- **A failed mechanical check stops the notebook. A surprising result never does.**
- **Notebook text:** plain words, one idea per cell, each act opening with what the earlier notebook claimed. No mention of project conventions, this plan or tasks. Arabic in right-to-left HTML. Chart labels in Latin script.
- **Charts:** matplotlib only. Invoke the `dataviz` skill before the first one.
- **Never edit the notebook while it is being executed.** Add cells with `nbformat`.
- **Commits** name the result and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **The kernel dies mid-run.** Running again resumes: finished pieces are not rescored, and a half-written file is never read. (Task 5)
2. **Someone edits the facts file.** Scores from the old file are not reused. (Task 5)
3. **A model is almost certain of an answer.** Log-odds stay finite when the share rounds to 1. (Task 4)
4. **A new name collides with another answer's spelling**, or is the start of it. The notebook stops and names both, rather than counting probability twice. (Tasks 2 and 4)
5. **A score is missing or infinite.** The verdict function refuses to average it. (Task 3)

## Files

| File | Responsibility |
| :--- | :--- |
| `notebooks/10-two-hop-replication.ipynb` | The artefact |
| `notebooks/results/nb10/*.csv`, `run_info.json` | Committed scores and verdicts |
| `notebooks/results/nb10/cache/` | Per-model pieces, git-ignored |
| `tests/two_hop/dev-facts.json` | Suez plus eight facts outside the list, for development |
| `tests/two_hop/conftest.py` | `lib` fixture: runs every `# lib:` cell into one namespace |
| `tests/two_hop/test_*.py` | One file per group of lib cells |

## Expected values, measured on Suez on 2026-12-15

Report whatever the notebook prints. If a *mechanical* value differs, find out why before going on.

| Check | Value |
| :--- | :--- |
| Gemma, P(main spelling), en / msa / masri | 0.2428 / 0.2409 / 0.1343 |
| Gemma, MSA, top token at L22 | `' Cairo'`, 0.764 |
| Gemma, Masri, top token at L20, L21, L22 | `'?'`, 0.647, 0.836, 0.408 |
| Gemma, P(all spellings), msa / masri | 0.2450 / 0.1370 |
| Tiny Aya Base, P(main spelling), msa / masri | 0.1796 / 0.1407 |
| Tiny Aya Earth, P(main spelling), msa / masri | 0.0672 / 0.2446 |
| Gemma Int4, position 0, en / msa / masri | 0.1610 / 0.0580 / 0.0574 |
| Gemma NF4, position 0, en / msa / masri | 0.1743 / 0.1546 / 0.1423 |
| `Linear` modules that get rounded (all except `lm_head`) | 182 Gemma, 252 each Tiny Aya |

## Shared commands

```bash
# Tests (CPU only)
.venv/bin/python -m pytest tests/two_hop -q

# Development run: writes nothing inside the repository. DEV is any temporary folder.
NB10_FACTS=tests/two_hop/dev-facts.json NB10_OUT=$DEV/out \
HSA_OVERRIDE_GFX_VERSION=11.0.0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
.venv/bin/python -m jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=7200 --output-dir $DEV --output nb10-dev.ipynb \
  notebooks/10-two-hop-replication.ipynb
```

---

### Task 1: Freeze the facts and the rules

**Files:**
- Commit: `eval/prompts/two-hop-facts-v1.json`, `eval/prompts/two-hop-facts-v1.md`, the spec, this plan
- Create: `tests/two_hop/dev-facts.json`, `tests/two_hop/test_facts.py`
- Modify: `.gitignore` (append `notebooks/results/nb10/cache/`)

**Interfaces:**
- Produces: `dev-facts.json`, same structure as the real file, with ids `h01`, `d02`–`d09` and an empty `country_aliases`.

- [ ] **Step 1: Write `tests/two_hop/test_facts.py`**

```python
@pytest.mark.parametrize("path,n_capital,n_language", [(REAL, 40, 20), (DEV, 7, 2)])
def test_counts_and_unique_answers(path, n_capital, n_language):
    facts = json.loads(path.read_text(encoding="utf-8"))["facts"]
    kinds = [f["second_hop"] for f in facts]
    assert (kinds.count("capital"), kinds.count("language")) == (n_capital, n_language)
    assert len({f["answers"]["en"][0] for f in facts}) == len(facts)
    assert all(not f[q][lang].endswith(" ") for f in facts
               for q in ("two_hop", "hop1", "hop2") for lang in ("en", "msa", "masri"))

def test_aliases_belong_to_listed_countries():
    d = json.loads(REAL.read_text(encoding="utf-8"))
    assert set(d["country_aliases"]) <= {f["country"]["en"] for f in d["facts"]}

def test_dev_facts_do_not_overlap_the_real_list():
    real, dev = (json.loads(p.read_text(encoding="utf-8"))["facts"] for p in (REAL, DEV))
    assert dev[0] == real[0]  # Suez, already known from notebook 07
    assert not {f["country"]["en"] for f in dev[1:]} & {f["country"]["en"] for f in real}
```

- [ ] **Step 2: Run it.** Expected: the `DEV` cases fail because the file does not exist.

- [ ] **Step 3: Create `dev-facts.json`.** Copy `h01` unchanged, then add these, using the sentence patterns at the top of `two-hop-facts-v1.md`:

| id | Clue, English | Clue, Arabic | Verb, MSA / Masri | Country | Answer, English | Answer, Arabic |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| d02 | the Taj Mahal (place) | تاج محل | يقع / — | India, الهند | New Delhi | نيودلهي |
| d03 | the island of Bali (place) | جزيرة بالي | تقع / — | Indonesia, إندونيسيا | Jakarta | جاكرتا |
| d04 | the temple of Angkor Wat (place) | معبد أنكور وات | يقع / — | Cambodia, كمبوديا | Phnom Penh | بنوم بنه |
| d05 | Lionel Messi (person) | ليونيل ميسي | ولد / اتولد | Argentina, الأرجنتين | Buenos Aires | بوينس آيرس |
| d06 | Henrik Ibsen (person) | هنريك إبسن | ولد / اتولد | Norway, النرويج | Oslo | أوسلو |
| d07 | LEGO (company) | ليجو | تأسست / اتأسست | Denmark, الدنمارك | Copenhagen | كوبنهاجن |
| d08 | the island of Bali (place, language) | جزيرة بالي | تقع / — | Indonesia, إندونيسيا | Indonesian | الإندونيسية, everyday الإندونيسي |
| d09 | LEGO (company, language) | ليجو | تأسست / اتأسست | Denmark, الدنمارك | Danish | الدنماركية, everyday الدنماركي |

- [ ] **Step 4: Run the tests.** Expected: 4 passed.

- [ ] **Step 5: Commit** everything above as `docs(nb10): fix the facts, claims and verdict rules before any model run`.

---

### Task 2: Act 0, facts and spellings

**Files:**
- Create: `notebooks/10-two-hop-replication.ipynb`, `tests/two_hop/conftest.py`, `tests/two_hop/test_spelling.py`

**Interfaces:**
- Produces, in lib cells:
  - `# lib: setup` — `ROOT` (nearest parent folder with `pyproject.toml`, because nbconvert runs in `notebooks/`), `SEED`, `N_BOOT`, `DEVICE`, `LANGS = ("en", "msa", "masri")`, `SCORING_VERSION = 1`, `FACTS_PATH` (from `NB10_FACTS`, else the real file) and `OUT_DIR` (from `NB10_OUT`, else `notebooks/results/nb10`), both relative to `ROOT` unless absolute, and `MODELS: dict[str, dict]` with keys `gemma`, `base`, `earth`, each holding `name`, `revision`, `label`, `kwargs`. Sets `HSA_OVERRIDE_GFX_VERSION` before importing torch, and silences transformers' warnings and progress bars.
  - `# lib: facts` — `load_facts(path: Path) -> dict`, `facts_checksum(path: Path) -> str` (first 12 hex digits of SHA-256)
  - `# lib: spelling` — `norm_name(s: str) -> str`, `spellings(name: str) -> list[str]`, `alef_forms(name: str) -> list[str]`
  - `# lib: candidates` — `candidate_names(data: dict, kind: str, script: str) -> dict[str, list[str]]` with `kind` in `capital | language | country` and `script` in `en | ar`, keyed by the first English name; `check_no_shared(cands: dict) -> None`; `right_answer(fact: dict, question: str) -> tuple[str, str]` giving `(kind, key)`

- [ ] **Step 1: Write `conftest.py`** with a session fixture `lib` that runs every `# lib:` cell in order into one namespace, as `tests/superposition/test_geometry.py:20` does, and a fixture `facts` that loads the real file.

- [ ] **Step 2: Write `test_spelling.py`**

```python
def test_spellings_cover_each_rule(lib):
    s = lib["spellings"]
    assert set(s("القاهرة")) == {"القاهرة", "القاهره"}
    assert set(s("سوريا")) == {"سوريا", "سورية", "سوريه"}
    assert set(s("أوسلو")) == {"أوسلو", "إوسلو", "آوسلو", "اوسلو"}
    assert s("المجر") == ["المجر"]
    assert len(s("أبوظبي")) == 8 and len(s("إسلام آباد")) == 16

def test_listed_spelling_comes_first(lib, facts):
    for f in facts["facts"]:
        assert lib["spellings"](f["answers"]["ar"][0])[0] == f["answers"]["ar"][0]

def test_alef_forms_leave_the_ending_alone(lib):
    assert set(lib["alef_forms"]("أنقرة")) == {"أنقرة", "إنقرة", "آنقرة", "انقرة"}

def test_norm_name_joins_variants(lib):
    n = lib["norm_name"]
    assert n("إندونيسيا") == n("اندونيسيا") and n("سورية") == n("سوريا") and n("القاهرة") == n("القاهره")
    assert n("سوريا") != n("السودان")

@pytest.mark.parametrize("kind,script,answers,total", [
    ("capital", "en", 40, 41), ("capital", "ar", 40, 104), ("language", "en", 20, 22),
    ("language", "ar", 20, 132), ("country", "en", 44, 52), ("country", "ar", 44, 208)])
def test_candidate_counts(lib, facts, kind, script, answers, total):
    c = lib["candidate_names"](facts, kind, script)
    lib["check_no_shared"](c)
    assert (len(c), sum(map(len, c.values()))) == (answers, total)

def test_shared_spelling_names_both(lib):
    with pytest.raises(ValueError, match="Cairo.*Giza|Giza.*Cairo"):
        lib["check_no_shared"]({"Cairo": ["x"], "Giza": ["x"]})
```

- [ ] **Step 3: Run.** Expected: FAIL, notebook not found.

- [ ] **Step 4: Create the notebook with the four lib cells.** The spelling rule works on one word at a time, with the `ال` of words longer than four letters set aside. The choices for each letter are:

```python
last = i == len(body) - 1 and len(body) > 2
if c in "أإآ" or (c == "ا" and i == 0): options = "أإآا" if i == 0 else "أإا"
elif last and c == "ة": options = "ةه" if article else "ةها"
elif last and c == "ه": options = "هة"
elif last and c == "ا": options = "اةه"
elif last and c in "يى": options = "يى"
else: options = c
```

Keep the original letter first, take every combination, and drop repeats. `norm_name` removes diacritics, maps every alef to `ا`, `ى` to `ي`, `ة` to `ه`, `ؤ` to `و`, `ئ` to `ي`, and a final `ا` to `ه` in words longer than three letters.

- [ ] **Step 5: Run the tests.** Expected: all pass.

- [ ] **Step 6: Add the Act 0 reading cells:** title and question; what notebooks 07–09 claimed and that it rests on one fact; a cell printing versions, seed, commit and facts checksum; five facts (`h01`, then the first person, company and two language facts) in all three phrasings as a right-to-left table; how each tokenizer splits three of their answers.

- [ ] **Step 7: Do a development run** (Shared commands). Expected: exits 0.

- [ ] **Step 8: Commit** as `feat(nb10): load 60 facts and generate Arabic spellings by rule`.

---

### Task 3: Act 0, the claims and the verdict rules

**Files:**
- Modify: the notebook (append to Act 0)
- Create: `tests/two_hop/test_verdict.py`

**Interfaces:**
- Produces, in lib cells:
  - `# lib: verdict` — `bootstrap_interval(terms: list[np.ndarray], level=0.95) -> tuple[float, float, float]` (mean, low, high); `decide(mean, lo, hi, delta, kind) -> str`; `verdict(terms, delta, kind) -> dict` with `n, mean, lo, hi, verdict, lo_strict, hi_strict, survives`
  - `# lib: claims` — `CLAIMS: list[dict]` with `id, text, source, models, delta, kind`. `kind` is `present`, except `level` for C1 and `absent` for C6. Deltas: C1 0.10, C2 0.05, C3 1, C4 1, C5 0.5, C6 1, C7–C10 0.25. Models: C1–C5, C7, C8 `gemma`; C6, C9 `base` and `earth`; C10 all three.

- [ ] **Step 1: Write the failing tests**

```python
Z, O, R = np.zeros, np.ones, np.r_

@pytest.mark.parametrize("x,delta,kind,want,survives", [
    (R[O(20), Z(19)], 0.05, "present", "holds", True),           # a clear effect
    (Z(39), 0.05, "present", "doesn't hold", True),              # no effect
    (R[O(11), -O(8), Z(20)], 0.05, "present", "can't tell", None),  # a noisy one
    (R[-O(20), Z(19)], 0.05, "present", "doesn't hold", True),   # the other way
    (R[O(5), Z(34)], 0.05, "present", "holds", False),           # fails the strict interval
    (R[1, -1, Z(37)], 0.10, "level", "holds", False),
    (R[O(10), Z(29)], 0.10, "level", "doesn't hold", True),
    (R[O(10), -O(8), Z(21)], 0.10, "level", "can't tell", None),
    (Z(39), 1, "absent", "holds", True),
    (3 * O(39), 1, "absent", "doesn't hold", True),
    (R[6 * O(5), Z(34)], 1, "absent", "can't tell", None)])
def test_verdicts_on_invented_data(lib, x, delta, kind, want, survives):
    v = lib["verdict"]([x], delta, kind)
    assert (v["verdict"], v["survives"], v["n"]) == (want, survives, 39)

def test_rounding_luck_widens_the_interval(lib):
    facts = np.random.default_rng(1).normal(0.5, 0.2, (39, 1))
    positions = facts + np.array([[-1.5, 1.5, -1.0, 1.0]])
    assert lib["verdict"]([np.repeat(facts, 4, 1)], 0.25, "present")["verdict"] == "holds"
    assert lib["verdict"]([positions], 0.25, "present")["verdict"] == "can't tell"

@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_refuses_missing_scores(lib, bad):
    with pytest.raises(ValueError, match="missing or infinite"):
        lib["verdict"]([np.array([1.0, bad, 0.0])], 0.05, "present")

def test_fourteen_verdicts(lib):
    assert sum(len(c["models"]) for c in lib["CLAIMS"]) == 14
```

- [ ] **Step 2: Run.** Expected: FAIL, `KeyError: 'verdict'`.

- [ ] **Step 3: Implement.** Each term is `[facts]` or `[facts, group positions]`, and the value of a claim is the sum of its terms' averages. One resample draws the facts once, shared by all terms, and draws positions separately for each term:

```python
rng = np.random.default_rng(SEED)
pick = rng.integers(n, size=(N_BOOT, n))
total = np.zeros(N_BOOT)
for t in terms:                                   # each t is [n, k]
    draws = rng.integers(t.shape[1], size=(N_BOOT, t.shape[1]))
    weight = np.stack([(draws == j).mean(1) for j in range(t.shape[1])], 1)
    total += np.einsum("bk,bk->b", t[pick].mean(1), weight)
lo, hi = np.quantile(total, [(1 - level) / 2, (1 + level) / 2])
```

`decide` follows "Verdict rules, fixed in advance" in the spec. `survives` is `None` for `can't tell`, and otherwise says whether the strict interval gives the same verdict.

- [ ] **Step 4: Run the tests.** Expected: all pass.

- [ ] **Step 5: Add the reading cells:** the claims as a table built from `CLAIMS`; the rules in plain words; the three invented datasets (clear, none, noisy) drawn as intervals with their verdicts; what 39 facts can and cannot show.

- [ ] **Step 6: Development run, then commit** as `feat(nb10): turn the verdict rules into tested code`.

---

### Task 4: Act 1, the measuring stick

**Files:**
- Modify: the notebook
- Create: `tests/two_hop/test_scoring.py`

**Interfaces:**
- Consumes: `candidate_names`, `norm_name`, `right_answer`, `MODELS`
- Produces, in lib cells:
  - `# lib: model` — `load_model(key: str) -> tuple[tokenizer, model]`, `free_model(model) -> None`
  - `# lib: scoring` — `pieces(tok, name: str) -> tuple[int, ...]` (a leading space, no special tokens); `candidate_pieces(tok, cands: dict) -> dict[str, list[tuple[int, ...]]]`; `score_pieces(model, tok, prompt: str, seqs: list[tuple]) -> np.ndarray` (log probabilities); `answer_scores(model, tok, prompt, cand_pieces) -> dict[str, float]` (log of the summed probability per answer); `summarise(logp: dict[str, float], right: str) -> dict` with `right, rank, share, log_odds, top_answer`

- [ ] **Step 1: Write the failing tests.** Add a `stub_tok` fixture to `conftest.py`: `encode(text, add_special_tokens=False)` returns one number for the leading space joined to the first letter, then one per letter, as the real tokenizers do.

```python
def test_summarise(lib):
    r = lib["summarise"]({"Cairo": np.log(0.2), "Paris": np.log(0.1), "Rome": np.log(0.1)}, "Cairo")
    assert r["right"] and r["rank"] == 1 and r["top_answer"] == "Cairo"
    assert r["share"] == pytest.approx(0.5) and r["log_odds"] == pytest.approx(0.0)

def test_log_odds_stay_finite_when_certain(lib):
    r = lib["summarise"]({"Cairo": 0.0, "Paris": -80.0}, "Cairo")
    assert r["share"] == pytest.approx(1.0) and r["log_odds"] == pytest.approx(80.0)

def test_shorter_spelling_absorbs_longer_one_of_the_same_answer(lib, stub_tok):
    assert lib["candidate_pieces"](stub_tok, {"A": ["ab", "abc"]})["A"] == [lib["pieces"](stub_tok, "ab")]

def test_one_answer_cannot_start_another(lib, stub_tok):
    with pytest.raises(ValueError, match="A.*B|B.*A"):
        lib["candidate_pieces"](stub_tok, {"A": ["ab"], "B": ["abc"]})
```

- [ ] **Step 2: Run.** Expected: FAIL. Then implement everything except `score_pieces`, using log-sum-exp over the *other* candidates for `log_odds`. Run again. Expected: pass.

- [ ] **Step 3: Implement `score_pieces`.** Run the prompt once, then every answer from its cache:

```python
ids = tok(prompt).input_ids                       # starts with the model's start token
out = model(torch.tensor([ids]), past_key_values=DynamicCache(), use_cache=True)
first = out.logits[0, -1].float().log_softmax(-1)
score = first[answers[:, 0]]                      # answers: padded [n, longest]
if longest > 1:
    out.past_key_values.batch_repeat_interleave(n)
    mask = torch.cat([torch.ones(n, len(ids)), real_positions], 1)   # real: position < length - 1
    logits = model(answers[:, :-1], attention_mask=mask.long(),
                   past_key_values=out.past_key_values, use_cache=True).logits.float()
    step = logits.gather(-1, answers[:, 1:, None])[..., 0] - logits.logsumexp(-1)
    score = score + (step * real_positions).sum(1)
```

- [ ] **Step 4: Add the Act 1 cells,** on Gemma and `h01`, one idea each:
  1. English says Cairo in one token. How many of the Arabic answers do?
  2. القاهرة and القاهره: two spellings, one answer, add them.
  3. Cairo against three capitals in the loaded facts file, with every multiplication shown.
  4. Cairo against every capital in the file: share, rank, log-odds.

- [ ] **Step 5: Add a `# check:` cell** that asserts:
  - main-spelling probabilities are within 0.001 of 0.2428 / 0.2409 / 0.1343
  - `score_pieces` is within 1e-3 of scoring each full sentence without a cache, for all candidates on `h01`
  - the first prompt token is the start token

- [ ] **Step 6: Development run, then commit** as `feat(nb10): score whole answers; Suez matches notebook 07`.

---

### Task 5: Act 2, who gets it right

**Files:**
- Modify: the notebook
- Create: `tests/two_hop/test_cache.py`

**Interfaces:**
- Consumes: `answer_scores`, `summarise`, `load_model`, `free_model`
- Produces, in lib cells:
  - `# lib: cache` — `cache_path(stage, model_key, piece, *, out_dir=None, checksum=None) -> Path` and `cached(stage: str, model_key: str, piece: str, make: Callable[[], pd.DataFrame], *, out_dir=None, checksum=None) -> pd.DataFrame`. File: `cache/{stage}-{model_key}-{revision[:8]}-{piece}-{checksum}-v{SCORING_VERSION}.csv`, written to a `.tmp` name and then renamed.
  - `# lib: answers` — `run_answers(data) -> pd.DataFrame`, saved as `answers.csv`: `model, question, lang, id, first_hop, second_hop, right, rank, share, log_odds, logp_main, logp_all, top_answer, right_no_fame`
  - `# lib: spelling search` — `spelling_search(model, tok, prompt, name, beam=16, top=40) -> float` and `run_coverage(data) -> pd.DataFrame`, saved as `spelling_coverage.csv`: `model, lang, id, counted, found`

- [ ] **Step 1: Write the failing tests**

```python
def test_second_call_does_not_rescore(lib, tmp_path):
    calls = []
    make = lambda: calls.append(1) or pd.DataFrame({"x": [0.1 + 0.2]})
    a = lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum="aaa")
    b = lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum="aaa")
    assert len(calls) == 1 and a.equals(b)

def test_changed_facts_are_rescored(lib, tmp_path):
    calls = []
    make = lambda: calls.append(1) or pd.DataFrame({"x": [1]})
    for checksum in ("aaa", "bbb"):
        lib["cached"]("answers", "gemma", "all", make, out_dir=tmp_path, checksum=checksum)
    assert len(calls) == 2

def test_interrupted_write_is_ignored(lib, tmp_path):
    path = lib["cache_path"]("answers", "gemma", "all", out_dir=tmp_path, checksum="aaa")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text("x\n1")     # a half-written leftover
    got = lib["cached"]("answers", "gemma", "all", lambda: pd.DataFrame({"x": [2]}),
                        out_dir=tmp_path, checksum="aaa")
    assert got["x"].tolist() == [2]
```

- [ ] **Step 2: Run, see them fail, implement `cache_path` and `cached`, run again.** Expected: pass. Read files back with `float_precision="round_trip"`, or scores change in the last digit. Load a model only when one of its pieces is missing.

- [ ] **Step 3: Implement `run_answers`** for the three models, all facts, all three questions and languages. `right_no_fame` is filled for `two_hop` only: subtract each candidate's log score on the clue-free prompt, then rank again. Those prompts are "The capital of the country is", «عاصمة الدولة هي», «عاصمة البلد هي», and "The language of the country is", «لغة الدولة هي», «لغة البلد هي».

- [ ] **Step 4: Implement `spelling_search`.** Grow the 16 best token sequences from the prompt's cache, taking the 40 likeliest next tokens each time. When `norm_name` of the text equals that of the name, add its probability and stop growing it. Otherwise keep it only if it could still become the name. Stop after two tokens more than the longest generated spelling. `run_coverage` covers the right answer to every Arabic two-hop prompt. `counted` is the rule's probability.

- [ ] **Step 5: Add the Act 2 cells:**
  1. Accuracy, models by languages, with intervals: 39 capitals, and the 20 languages apart.
  2. The single steps, and two-hop accuracy on only the facts where both steps are right.
  3. The popularity check.
  4. Places apart from people and companies.
  5. How much Arabic probability the spelling rule counted: lowest and middle per model.

- [ ] **Step 6: Development run.** Expected: `answers.csv` has 243 rows (3 models × 9 facts × 3 questions × 3 languages). A second run loads no model in Act 2.

- [ ] **Step 7: Commit** as `feat(nb10): measure two-hop accuracy and single steps per language`.

---

### Task 6: Act 3, English or Arabic first

**Files:**
- Modify: the notebook
- Create: `tests/two_hop/test_layers.py`

**Interfaces:**
- Consumes: `cached`, `alef_forms`, `pieces`
- Produces, in lib cells:
  - `# lib: layers` — `layer_logprobs(model, tok, prompt) -> Tensor` `[layers, vocabulary]`; `usable_capitals(tok, data) -> dict[str, dict]` giving `{"en": int, "ar": list[int]}`; `correct_common(scores, own) -> np.ndarray` on `[prompts, layers, names]`, where `own[j]` is the prompt whose answer is name `j`; `ranks_first(scores, own) -> np.ndarray` of bool `[names, layers]`; `english_lead(first_en, first_ar) -> np.ndarray` `[names]`
  - `# lib: run layers` — `run_layers(data) -> tuple[pd.DataFrame, pd.DataFrame]`, saved as `leads.csv` (`model, lang, id, layer, first_en, first_ar`) and `layer_tops.csv` (`model, lang, id, layer, top_token, top_prob, question_mark`)

- [ ] **Step 1: Write the failing tests**

```python
def test_common_piece_is_corrected(lib):
    s = np.zeros((3, 2, 3))
    s[:, :, 2] = 5                     # name 2's piece is likely after any prompt
    s[0, :, 0] = s[1, :, 1] = 2
    s[2, :, 2] = 7
    own = [0, 1, 2]
    assert lib["ranks_first"](s, own).tolist() == [[False] * 2, [False] * 2, [True] * 2]
    assert lib["ranks_first"](lib["correct_common"](s, own), own).all()

def test_a_tie_is_not_first(lib):
    assert not lib["ranks_first"](np.zeros((2, 1, 2)), [0, 1]).any()

def test_english_lead_uses_second_half_without_output(lib):
    en, ar = np.zeros((1, 8), bool), np.zeros((1, 8), bool)
    en[0, [1, 4, 5, 6, 7]] = True      # layer 1 is too early, layer 7 is the output
    ar[0, [6, 7]] = True               # at layer 6 both are first, so nobody leads
    assert lib["english_lead"](en, ar).tolist() == [2]

def test_usable_capitals_need_unshared_pieces(lib, stub_tok):
    names = [("Alpha", "سيول"), ("Beta", "سيدني"), ("Gamma", "روما")]   # the first two share س
    data = {"facts": [{"id": f"t{i}", "second_hop": "capital", "answers": {"en": [en], "ar": [ar]}}
                      for i, (en, ar) in enumerate(names)]}
    assert list(lib["usable_capitals"](stub_tok, data)) == ["Gamma"]
```

- [ ] **Step 2: Run, see them fail, implement, run again.** Expected: pass. For `layer_logprobs`, read layer `k` from `hidden_states[k + 1]`; apply `model.model.norm` to all but the last; then `lm_head`, `logit_scale` where the model has one, and `30·tanh(z/30)` where `final_logit_softcapping` is set. A name's Arabic score is the log of the summed probability of its pieces.

- [ ] **Step 3: Implement `run_layers`.** Every two-hop prompt feeds `layer_tops.csv`. The capital prompts feed `leads.csv`, corrected within one model and language. `question_mark` is true when the top token, without spaces, is `?` or `؟`. Save `top_token` as `repr(text)`, because a token such as `NA` or a line break would not survive a CSV file.

- [ ] **Step 4: Add the Act 3 cells:** what reading a layer means; Suez in Gemma, layer by layer, in three languages; why common pieces need correcting, with `ال` as the example; the share of facts led by each script at each layer, one small panel per model and Arabic phrasing; the same for English prompts as a sanity check; the question-mark count.

- [ ] **Step 5: Add a `# check:` cell** that asserts, on `h01`: the last layer equals the model's real output within 1e-3 for all three models; Gemma's top tokens at L19–L25 equal notebook 07's table in all three languages, with probabilities within 0.002. On the real facts file only, it also asserts 27 usable capitals for Gemma and 26 for Tiny Aya.

- [ ] **Step 6: Development run, then commit** as `feat(nb10): read English and Arabic names at every layer`.

---

### Task 7: Act 4, squeeze the weights

**Files:**
- Modify: the notebook
- Create: `tests/two_hop/test_rounding.py`

**Interfaces:**
- Consumes: `cached`, `answer_scores`, `summarise`
- Produces, in lib cells:
  - `# lib: rounding` — `POSITIONS = (0, 16, 32, 48)`; `round_weights(w: Tensor, how: str, shift: int = 0, group: int = 64) -> Tensor` with `how` in `int8 | int4 | nf4`; `rounded(model, how, shift)`, a context manager that rounds every `Linear` weight except `lm_head` and always restores the originals
  - `# lib: run rounding` — `run_rounding(data) -> pd.DataFrame`, saved as `rounded.csv`: `model, how, shift, lang, id, right, share, log_odds`. Capital two-hop prompts only, one cached piece per method and position.

- [ ] **Step 1: Write the failing tests**

```python
def test_levels_and_error_order(lib):
    w = torch.randn(8, 256, generator=torch.Generator().manual_seed(0))
    err = {h: (lib["round_weights"](w, h) - w).pow(2).mean().item() for h in ("int8", "int4", "nf4")}
    assert err["int8"] < err["nf4"] < err["int4"]
    for h in ("int4", "nf4"):
        assert len(lib["round_weights"](w, h)[0, :64].unique()) <= 16

def test_shift_moves_the_groups(lib):
    w = torch.randn(4, 128, generator=torch.Generator().manual_seed(0))
    r = lib["round_weights"]
    assert not torch.equal(r(w, "int4"), r(w, "int4", shift=16))
    assert torch.equal(r(w, "int4", shift=16), r(w.roll(-16, -1), "int4").roll(16, -1))

def test_weights_come_back_even_after_an_error(lib):
    model = torch.nn.ModuleDict({"a": torch.nn.Linear(64, 4), "lm_head": torch.nn.Linear(64, 4)})
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(RuntimeError):
        with lib["rounded"](model, "int4", 0):
            assert not torch.equal(model["a"].weight, before["a.weight"])
            assert torch.equal(model["lm_head"].weight, before["lm_head.weight"])
            raise RuntimeError
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
```

- [ ] **Step 2: Run, see them fail, implement, run again.** Expected: pass.
  - Int8: scale is the row's largest size / 127, clamped to ±127.
  - Int4: scale is the group's largest size / 7, clamped to −8…7.
  - NF4: divide by the group's largest size and take the nearest of the 16 levels in notebook 09's `NF4_QUANT_TABLE`, in float32.
  - A shift rolls the last axis before grouping and rolls it back afterwards.

- [ ] **Step 3: Implement `run_rounding`.** After each model, assert that `h01` scores match the baseline again within 1e-4.

- [ ] **Step 4: Add the Act 4 cells:** eight weights rounded by hand; the Suez grouping table from the spec, recomputed for the four positions of groups of 64, with the other rows quoted and labelled as measured beforehand; why percentages mislead and log-odds do not; the loss per model, method and language, with the four positions visible as separate dots; flips from right to wrong and from wrong to right; C9 on only the facts both models get right at baseline.

- [ ] **Step 5: Development run.** Expected: `rounded.csv` has 567 rows (3 models × 9 versions × 3 languages × 7 capitals). Suez in Gemma at Int4 position 0 gives 0.1610 / 0.0580 / 0.0574.

- [ ] **Step 6: Commit** as `feat(nb10): round weights three ways with four group positions`.

---

### Task 8: Act 5, the verdicts, and a full rehearsal

**Files:**
- Modify: the notebook
- Create: `tests/two_hop/test_claims.py`

**Interfaces:**
- Consumes: every table above, `CLAIMS`, `verdict`, `english_lead`
- Produces, in `# lib: claim values`: `Tables` (a dataclass with `answers, leads, tops, rounded`), `load_tables(out_dir: Path) -> Tables`, `claim_terms(claim_id: str, model: str, t: Tables) -> list[np.ndarray]`, `arabic_readable(model, lang, t) -> bool`, `all_verdicts(t: Tables) -> pd.DataFrame`, saved as `verdicts.csv`

What `claim_terms` returns, always over capital facts without `h01`, sorted by id. `loss` is baseline log-odds minus rounded log-odds, `[facts, positions]`:

| Claim | Terms |
| :--- | :--- |
| C1 / C2 | `[right(en) − right(msa)]` / `[right(msa) − right(masri)]` |
| C3, C6 | `[lead(msa)]` |
| C4 | `[lead(msa) − lead(masri)]` |
| C5 | `[marks(masri) − marks(msa)]`, counting layers 20, 21 and 22 |
| C7 / C8 | `[loss(masri) − loss(en)]` / `[loss(masri) − loss(msa)]`, Int4 |
| C9 | `[loss(gemma, masri), −loss(model, masri)]`, Int4 |
| C10 | `[loss(int4), −loss(nf4)]`, each averaged over the three languages |

- [ ] **Step 1: Write the failing tests.** A helper `fake_tables(**effects)` builds 40 capital facts, `h01`–`h40`, with no difference between languages, models or methods. Each test adds one effect and checks the sign.

```python
@pytest.mark.parametrize("claim,model,effect", [
    ("C2", "gemma", {"masri_wrong": 20}), ("C3", "gemma", {"msa_english_layers": 4}),
    ("C4", "gemma", {"msa_english_layers": 4}), ("C5", "gemma", {"masri_marks": 3}),
    ("C7", "gemma", {"gemma_int4_masri_loss": 1.0}), ("C8", "gemma", {"gemma_int4_masri_loss": 1.0}),
    ("C9", "base", {"gemma_int4_masri_loss": 1.0}), ("C10", "gemma", {"gemma_int4_masri_loss": 1.0})])
def test_claim_holds_when_the_effect_is_there(lib, claim, model, effect):
    assert verdict_of(lib, claim, model, fake_tables()) == "doesn't hold"
    assert verdict_of(lib, claim, model, fake_tables(**effect)) == "holds"

def test_level_and_absent_claims(lib):
    assert verdict_of(lib, "C1", "gemma", fake_tables()) == "holds"
    assert verdict_of(lib, "C6", "earth", fake_tables()) == "holds"

def test_suez_never_counts(lib):
    t = fake_tables(masri_wrong=20)
    n = {len(x) for c in lib["CLAIMS"] for m in c["models"] for x in lib["claim_terms"](c["id"], m, t)}
    assert max(n) == 39

def test_unreadable_arabic_means_cant_tell(lib):
    t = fake_tables(msa_english_layers=4, arabic_unreadable=True)
    assert verdict_of(lib, "C3", "gemma", t) == "can't tell"
```

- [ ] **Step 2: Run, see them fail, implement, run again.** Expected: pass. `arabic_readable` is true when Arabic ranks first at the output layer for at least half the usable facts, without `h01`. It applies to C3 and C6 (MSA) and C4 (MSA and Masri).

- [ ] **Step 3: Add the Act 5 cells:** the claims table with average, interval, verdict and strict-interval column, built from `all_verdicts`; one interval chart per unit (points, layers, log-odds); every item in the spec's "Limits the notebook must state"; the prior work from the spec with links; what comes next. Write `run_info.json` with the facts checksum, scoring version, revisions, library versions, seed and commit.

- [ ] **Step 4: Full rehearsal.** Clear `$DEV/out`, then do a development run. Expected: exits 0, all `# check:` cells pass, all seven output files exist, and every chart is readable when opened as an image.

- [ ] **Step 5: Run** `.venv/bin/ruff check notebooks/10-two-hop-replication.ipynb tests/two_hop` and the tests. Expected: clean, all pass.

- [ ] **Step 6: Commit** as `feat(nb10): complete the notebook, before any real run`. The saved notebook must have no outputs.

---

### Task 9: The real run

**Files:**
- Modify: the notebook (outputs, then reading text)
- Create: `notebooks/results/nb10/*.csv`, `run_info.json`, `tests/two_hop/test_saved_results.py`

- [ ] **Step 1: Confirm** that `git status` is clean, so the commit in `run_info.json` is the code that ran.

- [ ] **Step 2: Run in the background** with `--inplace` and without `NB10_FACTS` or `NB10_OUT`. It takes a little over an hour. Do not open the notebook for editing until it exits. If it stops, run the same command again and it resumes.

- [ ] **Step 3: Check the row counts:** `answers.csv` 1,620, `spelling_coverage.csv` 360, `leads.csv` 7,722, `layer_tops.csv` 17,640, `rounded.csv` 3,240, `verdicts.csv` 14.

- [ ] **Step 4: Write `test_saved_results.py`:** `all_verdicts(load_tables(saved))` equals the saved `verdicts.csv` within 1e-9, and the checksum in `run_info.json` equals that of the facts file. Expected: pass, with no GPU.

- [ ] **Step 5: Commit the raw result** before writing about it, as `feat(nb10): first full run, N claims hold, N don't, N can't tell`.

- [ ] **Step 6: Write the reading text** after each result, and a short summary under the title. State each verdict in the rule's words. Never turn a "can't tell" into a "no". Say where a verdict fails the strict interval. Re-run from cache and check that `verdicts.csv` did not change.

- [ ] **Step 7: Commit** as `docs(nb10): explain the verdicts`.

---

### Task 10: Tell readers of the earlier notebooks

**Files:**
- Modify: `README.md` (notebook table after row 09; roadmap item nb10), `notebooks/07-…ipynb`, `08-…ipynb`, `09-…ipynb` (first cell only)

- [ ] **Step 1: README.** Add the row for notebook 10 and tick the roadmap item, with the verdicts as they came out and today's date.

- [ ] **Step 2: Notebooks 07–09.** Add one line at the end of each correction note linking to notebook 10 with the verdicts on that notebook's claims. In notebook 08, also say that its order of losses on Suez depends on how the weights are grouped, with Masri losing more than MSA in two of eight groupings tried. Change the text of the first cell only and leave every output as it is.

- [ ] **Step 3: Check** that `git diff --stat` shows only these files, that the three notebooks still open with `nbformat.validate`, and that all tests pass.

- [ ] **Step 4: Commit** as `docs: link notebooks 07–09 to the many-fact verdicts`. Then stop and report to the project author. Pushing and merging are theirs to decide.
