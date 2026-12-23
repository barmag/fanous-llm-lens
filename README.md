# fanous-llm-lens

**A lantern (فانوس) for looking inside small language models — mechanistic interpretability tooling with a focus on Egyptian Arabic (Masri).**

> *Status: pre-alpha. Phases 0 (foundation) and 1 (on-ramp) are complete; Phase 2 (probes, circuits, features) is in progress — see [`notebooks/`](notebooks/).*

## Why this exists

Mechanistic interpretability — the project of reverse-engineering what circuits, features, and computations live inside trained neural networks — has produced rich tooling for English-language models. Coverage of Arabic is thin. Coverage of **dialectal** Arabic, including Egyptian Arabic (*Masri*, مصري), is thinner still.

`fanous-llm-lens` is a small, deliberate attempt to close that gap, on a substrate that fits the work:

- **Small models** (Pythia-70m through ~1.5B params, GPT-2 family, TinyStories-class) — the regime where mech interp is tractable
- **A consumer iGPU** (AMD Strix Halo, ROCm) — proves the work doesn't require a datacentre
- **Egyptian Arabic eval inputs** — distinct from Modern Standard Arabic (Fusha, الفصحى); the dialect distinction is the experimental moat

## Project layout

```
fanous-llm-lens/
├── src/fanous_lens/      # Importable package (`import fanous_lens as fl`)
├── notebooks/            # Exploratory + reproducible analysis notebooks
├── experiments/          # Standalone experiment scripts (one hypothesis per file)
├── eval/                 # Eval harnesses + prompt sets (MSA + Masri)
├── data/                 # Datasets (gitignored)
├── docs/                 # Long-form notes, glossary, paper summaries
├── .cursorrules          # Cursor agent rules
├── AGENTS.md             # Operating context for AI assistants (Claude Code / Cursor)
└── pyproject.toml        # Package metadata + ruff + basedpyright config
```

## Setup

### Prerequisites

- Linux, Python 3.11+
- AMD ROCm 6.4 (or compatible) — Strix Halo iGPU users have a working setup script at `~/code/strix-halo-ml-setup.sh`
- [`uv`](https://github.com/astral-sh/uv) for fast Python package management

### Install

The PyTorch backend is selected with a uv **extra** (they're mutually exclusive),
so torch never silently resolves to a stray PyPI CUDA wheel:

```bash
git clone https://github.com/barmag/fanous-llm-lens.git
cd fanous-llm-lens

# CPU / CI / non-AMD contributors (works everywhere):
uv sync --extra cpu --extra dev

# AMD Strix Halo (Radeon 8060S, gfx1151) — stable ROCm 6.2 wheels:
uv sync --extra rocm --extra dev
export HSA_OVERRIDE_GFX_VERSION=11.0.0   # also in ~/.bashrc; required at run time
```

> **gfx1151 GPU notes (Radeon 8060S):** the working stack is **torch 2.5.1+rocm6.2**
> with `HSA_OVERRIDE_GFX_VERSION=11.0.0`, which presents the chip as gfx1100 — an
> ISA the rocm6.2 wheels have kernels for. The newer rocm6.4 *nightly* wheels and
> the scottt/rocm-TheRock gfx1151 build do **not** execute on this chip (they fail
> with `no kernel image` / `invalid device function`), so we pin the stable 6.2
> index. Bump it once a newer ROCm build is verified here. CPU works everywhere via
> `--extra cpu`; the notebook helpers fall back to CPU if the GPU can't run a kernel.
>
> Note: the `rocm` extra resolves `transformer-lens` to 2.15.4 (TL 3.1.0's metadata
> requires `torch>=2.6`, but 2.5.1 is what runs on this GPU). TL 3.1.0 runs fine on
> torch 2.5.1 in practice — to use it, bump it on top without touching torch:
> ```bash
> uv sync --extra rocm --extra dev
> uv pip install --no-deps transformer-lens==3.1.0
> ```
> (A uv `override-dependencies` can't do this — it's global and collapses the
> per-extra index split, so the `--no-deps` bump is the clean way.)

### Verify

Open `notebooks/00-rocm-sanity-check.ipynb` and run all cells. The matmul and a
70M-param model should run on `cuda` (with `HSA_OVERRIDE_GFX_VERSION=11.0.0` set).

## Quickstart

The package itself is still a skeleton — there's no API surface to import yet.
The work to date lives in `notebooks/` (see below); start there.

## Headline finding so far

> **`gpt2`'s tokenizer charges a Masri or MSA speaker 2.59× more tokens than an English speaker for the same meaning. `pythia-160m`'s charges 1.99×. `mGPT` — the same BPE algorithm trained on multilingual data — closes the gap to ~1.0×.**

The "tokenizer tax" is an inference-cost, latency, and context-window tax on
every minority-language user, every request. It is not a property of Arabic;
it is a property of which corpora the tokenizer's vocabulary was carved out
of. Within Arabic, the same prestige-vs-colloquial dynamic recurses one level
deeper: mGPT spends ~7.4% more tokens on Masri than on MSA. Full numbers, plot,
and method in [`notebooks/01-tokenizer-comparison-msa-masri.ipynb`](notebooks/01-tokenizer-comparison-msa-masri.ipynb);
beginner-friendly bilingual walk-through of the algorithm in [`notebooks/02-tokenization-101-masri.ipynb`](notebooks/02-tokenization-101-masri.ipynb).

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 00 | [`00-rocm-sanity-check`](notebooks/00-rocm-sanity-check.ipynb) | Environment contract — torch + ROCm + Transformers + TransformerLens all green on Strix Halo. |
| 01 | [`01-tokenizer-comparison-msa-masri`](notebooks/01-tokenizer-comparison-msa-masri.ipynb) | The tokenizer-tax measurement (English / MSA / Masri × `pythia-160m` / `gpt2` / `mGPT`). Tax table, normalised bar chart, per-triple zoom. |
| 02 | [`02-tokenization-101-masri`](notebooks/02-tokenization-101-masri.ipynb) | Bilingual (Arabic + English, RTL) walk-through of how subword tokenizers work, for a Masri-reading audience with Python but no ML background. BPE-by-hand on 6 Masri words; live BPE training on the v1 pair set; head-to-head vs `gpt2`. |
| 03 | [`03-whats-inside-the-box-masri`](notebooks/03-whats-inside-the-box-masri.ipynb) | Bilingual visual tour of a small transformer (`pythia-160m`). A Masri prompt is followed end-to-end: token IDs → embedding → residual stream → 12 layers of attention + MLP → unembedding → next-token probability. Names the parts; runs no experiments. The on-ramp from nb02 to anything interpretability-shaped. |
| 04 | [`04-logit-lens-masri`](notebooks/04-logit-lens-masri.ipynb) | Bilingual introduction to the logit lens: read the residual stream at every layer as if it were the last, and watch the model's guess change with depth. |
| 05 | [`05-dialect-probe-masri`](notebooks/05-dialect-probe-masri.ipynb) | Does mGPT encode that it's reading Masri? Probes every layer at a word MSA and Masri share, against words-only and random-weight baselines. The signal is there, but no stronger than the words alone. |
| 06 | [`06-attention-probe-pythia`](notebooks/06-attention-probe-pythia.ipynb) | Layer-wise attention-pattern divergence (MSA vs Masri) on `pythia-160m`. Generates per-layer divergence heatmaps. |
| 07 | [`07-multihop-crosslingual-reasoning`](notebooks/07-multihop-crosslingual-reasoning.ipynb) | Logit-lens trace of `gemma-2-2b` on one two-hop fact (Suez Canal → Egypt → Cairo). On the MSA prompt, the English `' Cairo'` is the top token at layer 22, before the Arabic answer appears at the final layer. On the Masri prompt, `'?'` is the top token at layers 20–22. English and MSA end equally confident (0.243 and 0.241); Masri ends at 0.134. |
| 08 | [`08-quantized-multihop-crosslingual`](notebooks/08-quantized-multihop-crosslingual.ipynb) | The same fact under simulated Int8 and Int4 rounding. Under Int4, P(Cairo) fell 39.7% in English, 55.5% in MSA and 66.4% in Masri, and only English kept the right top token. One fact, so not yet a claim about dialects. |
| 09 | [`09-tiny-aya-quantized-multihop`](notebooks/09-tiny-aya-quantized-multihop.ipynb) | The same fact on **Tiny Aya Earth (3.35B)** at FP16, Int8, Int4 and NF4. Under Int4, P(Cairo) fell 46.1% in English, 57.3% in MSA and 47.5% in Masri: less than Gemma-2 on Masri, more on the other two. Whether Tiny Aya avoids the English pivot was not tested, and the two models were not run under matching conditions. |
| 10 | [`10-two-hop-replication`](notebooks/10-two-hop-replication.ipynb) | Do the patterns in 07–09 hold on more facts? 60 facts (39 decide the verdicts) in English, MSA and Masri, on `gemma-2-2b`, Tiny Aya Base and Tiny Aya Earth, with the rules fixed before the results. **None of the ten claims holds**: of 14 verdicts, 8 are "doesn't hold" (one of them nearly a coin toss) and 6 "can't tell". Gemma gets 38 of 39 right in English, 17 in MSA and 14 in Masri. On MSA questions, the right English name stands out in more of Tiny Aya's layers than the Arabic one: 4.9 more in Base and 2.7 in Earth. Part of that may be because English names are easier to read. There is no sign that Int4 costs Gemma noticeably more in Masri than in MSA. |
| 11 | [`11-dialect-pairs`](notebooks/11-dialect-pairs.ipynb) | Is nb05's result about Masri, or about the method? The same test on MSA vs Masri comments and on Egyptian vs Lebanese tweets. For MSA vs Masri, mGPT again adds nothing over the words (−0.008 AUC). For Egyptian vs Lebanese, it falls far below them (0.660 against 0.830), and below its own random-weight copies (0.677). So nb05's result is not special to Masri. |
| 12 | [`12-dialect-causal`](notebooks/12-dialect-causal.ipynb) | Reproduces distributed MSA ↔ Masri CAA steering on **`gemma-3-4b-pt`** (with 2-layer `gemma-2-2b` / Gemma Scope 1 contrast) and dissects it four ways. At CV-selected `L19` (`KL ≈ 0.15` nats), `v_CAA` clears the 95th percentile of matched-norm MSA-split controls by 3.4–3.8× on `Dial2MSA` (`+6.53 / +6.39` nats) and OOD `Youm7` (`+5.27 / +5.20`), and flips free `Sentence-ALDi` continuations past baseline in both directions. DLA bypass shows **93.3% (ID) / 91.4% (OOD)** routes through downstream circuits (`0.004%` at `L33`). Dense `v_CAA` beats `v_SAE-all` (`+6.09` vs. `+5.18`), and while multilingual Scope 2 cuts `FVU` 3.4× vs. Scope 1 (`0.047` vs. `0.158`), the SAE error residual ("dark matter") holds the purest Egyptian signal (`+5.82` vs. `+4.85` at `L17`; `+2.76` `EG − LB` and 5–8× less formal-English leakage than `v_SAE-all` at `L19`), whereas the SAE absorbs universal colloquialism and a UK/Egypt cluster. Under necessity tests, uncentered rank-1 orthogonalisation collapses fluency (`KL = 13.1–37.6`), while closed-form `LEACE` (`KL = 0.009–0.060`) collapses the micro MSA/Masri word-bank gap by up to 97.8% (Masri drops `1.96`, MSA drifts `+3.73` across `L4–L32`) yet leaves free Masri continuations strongly dialectal (`ALDi` `0.588 → 0.510` ID, `0.612 → 0.657` OOD). |

### Education ladder — [`notebooks/education/`](notebooks/education/)

A bilingual (RTL Arabic + English), Colab-runnable curriculum that **builds a
transformer one piece at a time on Arabic (MSA + Masri) data, from scratch**.
Each rung ships as a `*_reference` notebook (fully worked) and a `*_experiment`
notebook (key cells hollowed to `# TODO` for self-study); a shared
[`tiny.py`](notebooks/education/tiny.py) helper is `wget`-fetched on Colab, and
[`verify_notebooks.py`](notebooks/education/verify_notebooks.py) runs every
reference end-to-end as a smoke test.

| Rung | Notebook | What it adds |
|---|---|---|
| 1a | [`stage1_a_char`](notebooks/education/stage1_a_char_reference.ipynb) | Zero-layer (bigram) model, character-level — transition matrices learned from scratch. |
| 1b | [`stage1_b_word`](notebooks/education/stage1_b_word_reference.ipynb) | Zero-layer, word-level — dialect next-word bets as bigram transition trees. |
| 1c | [`stage1_c_subword`](notebooks/education/stage1_c_subword_reference.ipynb) | Zero-layer, subword/BPE — is "dialect" a direction you can find in learned embeddings? |
| 2a | [`stage2_a_single_block`](notebooks/education/stage2_a_single_block_reference.ipynb) | **+ one attention block** — a token can look at earlier tokens; context changes the prediction. QK proven by hand against the cache; RTL attention heatmaps. |
| 2b | [`stage2_b_multi_head`](notebooks/education/stage2_b_multi_head_reference.ipynb) | **+ multiple heads** — several relations in parallel; per-head heatmap grid. |
| 2c | [`stage2_c_depth_induction`](notebooks/education/stage2_c_depth_induction_reference.ipynb) | **+ a second layer** — composition forms a real **induction head** (reproduced from scratch via variable-gap data, the framework's capstone). |
| 2dash² | [`stage2_dash2_composition_induction`](notebooks/education/stage2_dash2_composition_induction_reference.ipynb) | **+ a faithful-scale second layer** — the full composition algebra (Q/K/V-composition, virtual heads, term importance, eigenvalue copying) culminating in an **induction head proven to be the K-composition path**, on real Arabic. The two-layer counterpart to 2dash. |
| 2d | [`stage2_d_mlp`](notebooks/education/stage2_d_mlp_reference.ipynb) | **+ the MLP** — completes the block; proven per-position (no token-mixing), bridging to features / SAEs. |

**Probing ladder.** A sibling track that teaches probing one method at a time.

| Rung | Notebook | What it adds |
|---|---|---|
| p_a | [`probe_a_linear`](notebooks/education/probe_a_linear_reference.ipynb) | What a linear probe is, and its main trap: it separates MSA from Masri with AUC 0.981 on a trained zero-layer model and 0.984 on an untrained one, so it is reading the tokenization, not the model. |
| p_b | [`probe_b_controls`](notebooks/education/probe_b_controls_reference.ipynb) | Three ways a probe can fool you, and the control for each: remembering (meaningless labels score 0.70, and 0.50 once words are held out), spelling ("starts with ال" scores 0.964 before any training) and frequency. What training added after the controls: for ال, not learned (−0.002, though at most +0.036 was possible); for word pieces that lean towards tweets, a gain too small to matter (+0.017). The model was only lightly trained, so this says nothing about larger ones. |

### From-scratch reproductions — [`notebooks/in_context_learning/`](notebooks/in_context_learning/)

Alongside the bilingual ladder, a track of research notebooks that **rebuild a published result
from zero, one concept at a time**. The method *is* the point: each idea gets a runnable,
inspectable cell and a paper-hooked markdown note before the next is added; datasets are
smoke-tested (look at 5 rows) before they're pulled in full; runs are calibrated (measure
tokens/sec on ~30 steps) before they're launched; long cells split into numbered,
individually re-runnable steps; every heavy step is checkpoint-cached so re-runs stay fast; and
config numbers come from the primary source, not memory. Honest negative results are reported,
not gated away — a weak test names *why* it's weak, and that gap designs the next notebook.

| Notebook | What it rebuilds |
|---|---|
| [`icl_from_scratch`](notebooks/in_context_learning/icl_from_scratch.ipynb) | Olsson et al. 2022 (*In-Context Learning and Induction Heads*) from zero — a 2-layer attention-only transformer trained on a Pile-like corpus (`monology/pile-uncopyrighted`), instrumented with the paper's own diagnostics. Reproduces the loss ↔ ICL-score phase change, the `Loss(n_train, i_ctx)` heatmaps, and a depth/MLP architecture sweep. Grew out of the honest negative in `stage2c_induction_tinystories.ipynb`, closing the two gaps that notebook named (proxy metric, code-free corpus). |
| [`induction_heads_in_the_wild`](notebooks/in_context_learning/induction_heads_in_the_wild.ipynb) | Takes a hand-built induction circuit and looks for it in trained GPT-2 small and Pythia-160m. The strongest induction heads are L5H5 (GPT-2) and L4H6 (Pythia), each fed most strongly by the model's previous-token head. |
| [`induction_ablation`](notebooks/in_context_learning/induction_ablation.ipynb) | Knocks those heads out. Removing the top induction head costs only 0.7% of induction in GPT-2 and 4.8% in Pythia, because 18 and 22 heads share the job. Ablation measures how redundant a head is, not how important. |

### Superposition — [`notebooks/superposition/`](notebooks/superposition/)

Elhage et al. 2022 (*Toy Models of Superposition*) rebuilt in two parts, on synthetic data.

| Notebook | What it rebuilds |
|---|---|
| [`toy_models_of_superposition`](notebooks/superposition/toy_models_of_superposition.ipynb) | Sparse inputs let a small ReLU model store more features than it has dimensions: five features settle into a pentagon in two dimensions. |
| [`superposition_geometry`](notebooks/superposition/superposition_geometry.ipynb) | Why those shapes. Digons, triangles and pentagons match their predicted geometry exactly; 17% of learned features sit on a named plateau (seed 0). Tetrahedra are rare, forming in 4 of 20 seeds. |

## Roadmap

**Phase 0 — Foundation** *(complete 2026-04-30)*
- [x] Repo skeleton, config, sanity-check notebook
- [x] Smoke-test transformer-lens loading a small model on ROCm *(covered by Cell 5 of [`notebooks/00-rocm-sanity-check.ipynb`](notebooks/00-rocm-sanity-check.ipynb), green 2026-04-30)*
- [x] Glossary in [`docs/glossary.md`](docs/glossary.md) (circuits, features, heads, residual stream — defined once, linked from everywhere)

The roadmap is organised as a **curriculum** for a Masri-reading Python user with no
prior ML background. Each phase ends where the next one needs to begin — no notebook
assumes vocabulary the reader has not already met. The interpretability findings are
real; the *path to them* is the point.

**Phase 1 — On-ramp: from text to a transformer, in Masri** *(complete 2026-05-06)*

*By the end of this phase, the reader knows what a tokenizer is, what a small
transformer is made of, and what its layers actually do — using Masri prompts at
every step. No interpretability experiments yet; this phase builds the vocabulary
the next phase needs.*

- [x] **Tokenizer comparison.** How do Pythia / GPT-2 / mGPT tokenise English / MSA / Masri? *([`notebooks/01-tokenizer-comparison-msa-masri.ipynb`](notebooks/01-tokenizer-comparison-msa-masri.ipynb), 2026-05-02 — gpt2 charges Arabic 2.59× the English rate, pythia 1.99×, mGPT ~1.0×; within Arabic, mGPT spends ~7.4% more on Masri than MSA.)*
- [x] **Tokenization-101, bilingual.** What is a subword tokenizer, by hand, for a Masri-reading audience. *([`notebooks/02-tokenization-101-masri.ipynb`](notebooks/02-tokenization-101-masri.ipynb).)*
- [x] **Reproducible prompt set.** English + MSA + Masri triples in `eval/`. *([`eval/prompts/msa-masri-pairs-v1.json`](eval/prompts/msa-masri-pairs-v1.json) — 30 hand-crafted minimal triples across 8 categories; schema v1.1 added an English baseline so tokenizer comparisons can disentangle "Arabic is hard" from "Masri is hard for an MSA-trained vocab".)*
- [x] **nb03 — "What's inside the box?"** Bilingual visual tour of a small transformer: a Masri prompt enters as token IDs, becomes embedding vectors, flows through attention + MLP layers as a residual stream, exits as a probability distribution over the next token. Names the parts; runs no experiments. *([`notebooks/03-whats-inside-the-box-masri.ipynb`](notebooks/03-whats-inside-the-box-masri.ipynb).)*
- [x] **nb04 — "What does the model see at each layer?"** Logit lens on a Masri prompt: at every layer, project the residual stream to vocab space and watch the model's running best-guess evolve. Reader gets a felt sense that layers *do* something, before any formal interpretability vocabulary lands. *([`notebooks/04-logit-lens-masri.ipynb`](notebooks/04-logit-lens-masri.ipynb).)*

**Phase 2 — Looking inside: probes, circuits, features** *(current)*

*With Phase 1's vocabulary in hand, the reader is ready for actual interpretability
methods. Each method gets a Masri-grounded application after an English / MSA
baseline the reader can sanity-check against the literature.*

- [x] **Architecture ladder, from scratch.** Build a transformer one component at a time on Arabic — embeddings → attention block → multi-head → depth → MLP — culminating in an **induction head reproduced from scratch** (the 2021 framework's capstone circuit). *(See the [education ladder](notebooks/education/) above: Stage 1a–1c + Stage 2a–2d.)*
- [x] **Two-layer composition & induction, faithful scale.** The framework paper's two-layer attention-only result reproduced rigorously on real Arabic — composition algebra + an induction head verified to emerge (induction-score gate). *(See [`stage2_dash2_composition_induction`](notebooks/education/stage2_dash2_composition_induction_reference.ipynb); offline trainer `train_stage2dash2.py`.)*
- [x] **In-context learning, from scratch.** Olsson et al. 2022 rebuilt from zero — a 2-layer attention-only transformer trained on a Pile-like corpus, instrumented with the paper's own loss/ICL-score diagnostics. Reproduces the loss ↔ ICL-score phase change and the `Loss(n_train, i_ctx)` heatmaps, plus a depth/MLP architecture sweep. *(See [`icl_from_scratch`](notebooks/in_context_learning/icl_from_scratch.ipynb); merged 2026-07-13.)*
- [x] **Induction heads in real models.** Found in GPT-2 small and Pythia-160m, then ablated: the job is spread across 18 heads in GPT-2 and 22 in Pythia, so losing the top induction head barely matters. *(See [`induction_heads_in_the_wild`](notebooks/in_context_learning/induction_heads_in_the_wild.ipynb) and [`induction_ablation`](notebooks/in_context_learning/induction_ablation.ipynb); 2026-07-17.)*
- [x] **Superposition, in two parts.** Toy models and their geometry. *(See [`notebooks/superposition/`](notebooks/superposition/); 2026-07-24.)*
- [x] **Probing ladder, first rung.** Linear probes and the trained-vs-untrained control. *(See [`probe_a_linear`](notebooks/education/probe_a_linear_reference.ipynb); 2026-07-13.)*
- [x] **Probing ladder, second rung.** Controls for memory, spelling and frequency, with the verdict rules written before the run. On a lightly trained zero-layer model, ال was not learned (spelling alone already scores 0.964), and the gain for tweet-leaning pieces was too small to matter (+0.017 AUC). *(See [`probe_b_controls`](notebooks/education/probe_b_controls_reference.ipynb); 2026-12-22.)*
- [x] **nb06 — Does the model attend to Masri differently?** Layer-wise attention-pattern divergence (MSA vs Masri) on Pythia-160m, using TransformerLens. Output: a per-layer divergence heatmap + summary — the first dialect-aware interpretability finding. *([`notebooks/06-attention-probe-pythia.ipynb`](notebooks/06-attention-probe-pythia.ipynb), 2026-05-24.)*
- [x] **nb07 — Multi-hop cross-lingual reasoning.** Logit lens on `gemma-2-2b`, one two-hop fact: on the MSA prompt the English `' Cairo'` is the top token at layer 22, before the Arabic answer appears; on the Masri prompt `'?'` is on top at layers 20–22. *([`notebooks/07-multihop-crosslingual-reasoning.ipynb`](notebooks/07-multihop-crosslingual-reasoning.ipynb), 2026-09-15; corrected 2026-12-15.)*
- [x] **nb08 — Does quantization disproportionately punish dialects?** On this one fact, simulated Int4 cut `gemma-2-2b`'s P(Cairo) by 39.7% in English, 55.5% in MSA and 66.4% in Masri. The cause was not tested. *([`notebooks/08-quantized-multihop-crosslingual.ipynb`](notebooks/08-quantized-multihop-crosslingual.ipynb), 2026-09-15; corrected 2026-12-15.)*
- [x] **nb09 — The same fact on Tiny Aya Earth (3.35B).** Under Int4, P(Cairo) fell 46.1% in English, 57.3% in MSA and 47.5% in Masri; under NF4, 15.4%, 29.2% and 41.2%. The comparison with Gemma-2 is not yet like for like, and the English pivot was not measured. *([`notebooks/09-tiny-aya-quantized-multihop.ipynb`](notebooks/09-tiny-aya-quantized-multihop.ipynb), 2026-09-30; corrected 2026-12-15.)*
- [x] **nb10 — Do the nb07–nb09 patterns hold across many facts?** None of the ten claims tested does: 8 verdicts are "doesn't hold" and 6 "can't tell". nb09 first claimed that English does not lead inside Tiny Aya. That fails clearly: on MSA questions, the right English name stands out in more layers than the Arabic one. *([`notebooks/10-two-hop-replication.ipynb`](notebooks/10-two-hop-replication.ipynb), 2026-12-15.)*
- [x] **nb05 — Does the model *encode* that it's reading Masri?** Yes, but no better than the words themselves. At a word both varieties share, after three words of context, mGPT's state separates MSA from Masri comments in one newspaper at 0.776 AUC; random weights reach 0.642, and a classifier on the same three words 0.777. *([`notebooks/05-dialect-probe-masri.ipynb`](notebooks/05-dialect-probe-masri.ipynb), 2026-12-22.)*
- [x] **nb11 — Is nb05's result about Masri, or the method?** Not about Masri: on a second pair, Egyptian vs Lebanese tweets, mGPT again adds nothing over the words. It scores 0.660 there, against 0.830 for the words and 0.677 for random weights. One word earlier it reaches 0.730, above random weights but still well below the words. *([`notebooks/11-dialect-pairs.ipynb`](notebooks/11-dialect-pairs.ipynb), 2026-12-22.)*
- [ ] **Circuit reproduction.** Reproduce one published circuit (e.g., IOI-style on Pythia-160m) on English first, as a baseline.
- [ ] **Apply the same circuit lens to Masri inputs.** Does the circuit fire? Misfire? Degrade gracefully? This is the dialect-aware contribution.

**Phase 3 — User-facing surface**
- [ ] Streamlit/Gradio mini-UI for non-researcher exploration of one experiment
- [ ] CLI (`fanous`) for headless use

## Substrate notes

Throughput baseline on Strix Halo iGPU (ROCm):

| Model size | Precision | Approx. tok/s |
|---|---|---|
| 70M-410M | fp16 | very fast (interactive) |
| 1.5B | fp16 | ~30 tok/s |
| 7B | fp16 | interactive ceiling |
| 24B | fp16 | ~30 tok/s (per memory) |
| 70B | Q5 | ~5-10 tok/s |

Mech interp work lives mostly in the top two rows. This is the *natural* fit for the substrate, not a compromise.

## Naming

*Fanous* (فانوس) is the Ramadan lantern, a Cairo / Egyptian tradition. Lanterns light dark places — which is the mech-interp project description, near-literally. The cultural rooting is deliberate: a project targeting Egyptian Arabic users named in colloquial Egyptian Arabic, not Latinised academic English.

## Licence

MIT. See [`LICENSE`](LICENSE).

## Acknowledgements

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) — the canonical mech interp library
- [Anthropic Interpretability research](https://transformer-circuits.pub/) — the tradition this work participates in
- Strix Halo ROCm tooling — proves consumer hardware can host this work
