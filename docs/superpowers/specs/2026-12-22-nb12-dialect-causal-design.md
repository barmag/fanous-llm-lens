# nb12: how does a language model steer Masri — sparse features, dense directions, or informal register? Design

**Date:** 2026-12-23 (updated from the 2026-12-22 mGPT comma-patching draft)
**Status:** approved pivot to Gemma + SAE/residual design (2026-12-23); Step-0 smoke test first, nothing built yet
**Artefacts:** `notebooks/12-dialect-causal.ipynb` (new), `notebooks/dialect_causal.py`, `tests/dialect_causal/test_dialect_causal.py`, `notebooks/results/nb12/`
**Builds on:** [nb05](2026-12-22-nb05-dialect-probe-design.md), nb07 (`gemma-2-2b` setup), and [nb11](2026-12-22-nb11-dialect-pairs-design.md)

Items marked **(my call)** were settled while writing this document and need a look.

## Why the mGPT comma-patching draft was replaced

`nb05` and `nb11` showed that mGPT adds nothing over context words alone on MSA vs. Masri and sits below
random weights at every layer on Egyptian vs. Lebanese. mGPT's tiny Arabic vocabulary (~2,295 single-piece
words) also forced the earlier draft into comma-only patching on 6 prefix-colliding single-piece tokens
and ~392 truncated pairs. Meanwhile, the 2025–2026 literature changed what is worth running:
**Elozeiri et al. (Jul 2026)** already published basic distributed CAA steering vs. sparse MLP neurons
on Arabic dialects, and **AxBench (2025)**, **SAEBench (2025)**, and **Al Ghussin et al. (2026)** showed
that naive single-layer SAE clamping underperforms dense baselines and English-trained SAEs degrade
cross-lingual steering. Rather than polishing a brittle mGPT test, `nb12` starts by **reproducing**
distributed MSA ↔ Masri steering cleanly on Gemma (**Part I**), then runs **four interventions beyond the
2026 literature** (**Part II**).

## Questions & Hypotheses

### Part I — Grounding & Reproduction

1. **CAA sufficiency (reproduction):** Does distributed residual-stream steering (`DiffMean` / CAA) shift
   MSA ↔ Masri across natural multi-token continuations and free generations (scored by `Sentence-ALDi`),
   beating matched-norm random and MSA-split controls at fixed neutral-text KL — and does it transfer OOD
   from translated tweets (`Dial2MSA`) to natural newspaper comments (`AOC-ALDi` Youm7)?

### Part II — Beyond the 2026 Literature

2. **Circuit routing vs. unembedding bias (DLA bypass):** Does mid-layer steering engage downstream
   transformer blocks ($\Delta_{\text{indirect}}$), or merely add a constant unembedding bias
   ($\Delta_{\text{direct}}$)?
3. **SAE latents vs. "dark matter":** When decomposing $v_{\text{CAA}} = v_{\text{SAE-all}} + v_{\text{SAE-err}}$
   with JumpReLU SAEs (Gemma Scope 1 English-heavy vs. Gemma Scope 2 multilingual), how much causal shift
   lives in sparse interpretable features vs. the SAE reconstruction residual?
4. **Masri dialect vs. cross-lingual informality/register:** Do top "Masri" SAE features also fire on
   English tweets vs. English Wikipedia and on Lebanese tweets? Does purifying them
   ($v_{\text{SAE-Masri-pure}}$ vs. $v_{\text{SAE-register}}$) isolate Egyptian dialect from universal
   informality?
5. **Causal necessity under Hydra self-repair:** Does erasing the dialect direction (`LEACE` / rank-1
   orthogonalisation) on Masri openings suppress Masri continuations at a single layer, or only across a
   multi-layer window?

**Hypotheses:** Part I reproduces distributed MSA ↔ Masri steering cleanly above controls. In Part II,
we expect a non-trivial indirect downstream component at mid-depth, substantial SAE error residual ("dark
matter") in English-heavy Gemma Scope 1 compared with multilingual Gemma Scope 2, partial overlap with
cross-lingual informal register, and stronger erasure from multi-layer windows than single layers.

**Failure, even if the code works:** claiming "dialect steering" when the shift comes from KL/fluency
collapse, direct unembedding bias, translationese, or generic cross-lingual informality.

## Models & Step-0 Smoke Test

Both base models are already in the local Hugging Face cache; both SAE repositories are ungated. Zero new
Python packages are required (`torch==2.5.1+rocm6.2`, `transformers==4.57.6`, `safetensors==0.7.0`,
`huggingface_hub==0.36.2`).

| Role | Base model (cached snapshot) | Size / Shape (`bf16`) | JumpReLU SAE repo (`width_16k`) | Soft GPU cap |
|---|---|---|---|---|
| **Primary** (promoted after Step 0) | `google/gemma-3-4b-pt` (`cc012e0a6d0787b4adcc0fa2c4da74402494554d`) | ~7.8 GB text-only, 34 layers, `d=2560`, 262k vocab | `google/gemma-scope-2-4b-pt` (`resid_post/layer_{L}_width_16k_l0_medium/params.safetensors` at anchors `L ∈ {9, 17, 22, 29}`; `resid_post_all` has `l0_small`/`l0_big` across all 34 layers) | 16 GiB |
| Contrast (2-layer Scope 1 vs. 2) | `google/gemma-2-2b` (`c5ebcd40d208330abc697524c919956e692655cf`) | ~5.2 GB, 26 layers, `d=2304`, 256k vocab, `final_logit_softcapping=30.0` | `google/gemma-scope-2b-pt-res` (`layer_{L}/width_16k/average_l0_*/params.npz`, ~75 MB/layer bf16, English-heavy) | 8 GiB |

- **Pure PyTorch loading:** load JumpReLU SAEs in ~25 lines via `hf_hub_download` + `np.load` /
  `safetensors.torch.load_file` (`relu(x @ W_enc + b_enc) * (pre > threshold)`). Use native PyTorch
  `register_forward_hook` on `model.model.layers[l]` rather than `TransformerLens` or `sae-lens` to avoid
  memory duplication and CUDA-only dependencies, and to share one code path across Gemma 2 and Gemma 3.
- **Step-0 smoke test & outcome (2026-12-23):** run on 100 held-out `Dial2MSA` pairs + 100 English
  tweet/Wikipedia pairs (per-token JumpReLU encoding before sentence pooling; `Dial2MSA` total = 3,328 →
  `100 smoke / 200 setting / 3,028 verdict`).

  | Model (SAE mid-depth) | Fertility (MSA / Masri) | `Δ_full` (95% CI) | Per-token `L0` | AR `\|d\| > 0.5` | EN `\|d\| > 0.5` | AR∩EN overlap | Time |
  |---|---|---|---|---|---|---|---|
  | `gemma-2-2b` (Scope 1, `L12`) | `1.873` / `1.960` | `+3.753` nats (`[3.40, 4.09]`) | `88.0–88.4` | `149` (`96` / `53`) | `998` | `44` (`29.5%`) | `52.0s` |
  | **`gemma-3-4b-pt` (Scope 2, `L17`)** | **`1.795` / `1.798`** | **`+6.064` nats (`[5.56, 6.54]`)** | `63.0–64.3` | **`73`** (`44` / `29`) | `710` | **`25`** (`34.2%`; **`22/25` sign-aligned**) | `82.4s` |

  Both models cleared `Δ_full >= 1.0` nats cleanly. Based on the stronger behavioral shift (`+6.06` vs.
  `+3.75`, including `أين`/`فين`: `+4.25` vs. `+0.49`), balanced fertility (`0.003` gap), and sharper
  multilingual SAE latents (`L10384`, `d = +2.32`), **`gemma-3-4b-pt` + Gemma Scope 2** is promoted to
  primary, with `gemma-2-2b` + Gemma Scope 1 kept for the 2-layer cross-SAE contrast in Step 4.

## Data & Splits

| Role | Source | Status | Split / Filtering |
|---|---|---|---|
| In-distribution parallel | `Dial2MSA-Verified` (`data/raw/nb05/dial2msa/egy_train.csv`) | Cached | Deduplicated on cleaned text; split deterministically by tweet ID into **Setting** (200 pairs) and **Verdict** (~300+ pairs; exact count recorded before scoring). No comma truncation or 6-token restriction |
| OOD natural Arabic | `AOC-ALDi` Youm7 comments (`data/raw/nb05/`) | Cached | Unanimous `msa` vs. `egyptian` comments, split by article ID; rules out translationese |
| Regional dialect specificity | `amgadhasan/arabic_tweets_dialects` (`EG` vs. `LB`) | Cached from `nb11` | `nb11`'s place-name filter and `ى → ي` merge applied |
| Cross-lingual register control | English tweets (`cardiffnlp/tweet_eval`, ungated) vs. English Wikipedia (`wikimedia/wikipedia`) | Wikipedia cached; ~300 English tweets new download | ~300 token-length-matched pairs |
| Neutral KL / fluency reference | Held-out Arabic Wikipedia + English Wikipedia continuations (`wikimedia/wikipedia`) | Cached | Ensures genuine dialect lexical shift is not penalised as fluency collapse |

- **New downloads approved:** ungated Gemma Scope `16k` SAE files (selected layers only),
  `AMR-KELEG/Sentence-ALDi` (~650 MB), and ~300 rows of `cardiffnlp/tweet_eval`.
- **Licence and privacy:** tweets and Youm7 comments never enter git or notebook outputs. Only aggregate
  metrics, plots, Buckwalter-transliterated project-authored pairs (from `eval/prompts/msa-masri-pairs-v1.json`),
  and model-generated synthetic continuations are shown.
- **Test-word sets for micro scoring:** 12 MSA/Masri pairs (`أريد`/`عايز`, `ماذا`/`ايه`, `الآن`/`دلوقتي`,
  `هذا`/`ده`, `جدا`/`اوي`, `أين`/`فين`, `هكذا`/`كده`, `لماذا`/`ليه`, `كيف`/`ازاي`, `ليس`/`مش`,
  `أيضا`/`كمان`, `الذي`/`اللي`) and the 7 shared meanings with Lebanese (`بدي`, `شو`, `هلق`, `هيدا`,
  `وين`, `هيك`, `ليش`; `كتير` excluded because it is also common in Egyptian Arabic; Lebanese column still
  needs a Lebanese speaker's check).

## Experimental Protocol

### Part I — Grounding & Reproduction

- **Step 0 — Smoke test & model selection.** Run the smoke test above and save its JSON summary before
  any steering or SAE sweep.
- **Step 1 — Unsteered behavioral baseline.**
  - *Micro:* full multi-token whole-word log-odds across the 12 MSA/Masri pairs and 7 Egyptian/Lebanese
    meanings, plus held-out `Dial2MSA` parallel-clause log-likelihood shift
    (`log P(Masri_clause) − log P(MSA_clause)`). Also report the regional diagnostic
    `log P(leb) − log P(msa)` on `LB` minus `EG` tweets (`nb11` filters applied; diagnostic only, not a
    gate — fixing the broken `LB − EG` contrast of the earlier draft).
  - *Macro:* free continuations (32–48 tokens, fixed seed, greedy + `T=0.7`) on 100 held-out MSA openings
    and 100 Masri openings. Unload Gemma (`del model; gc.collect(); torch.cuda.empty_cache()`), then score
    continuations with **`AMR-KELEG/Sentence-ALDi`** (continuous `[0, 1]` dialectness) and neutral-text NLL.
- **Step 2 — Reproducing dense MSA ↔ Masri CAA steering (Elozeiri et al. 2026 / AxBench baseline).**
  - Compute $v_\ell = \mu_{\text{Masri},\ell} - \mu_{\text{MSA},\ell}$ at each layer on the 200 Setting
    pairs, **explicitly excluding `<bos>` position 0** (high-norm outlier not reconstructed by Gemma Scope
    SAEs).
  - Select primary steering layer $\ell^*$ via **5-fold CV** inside the 200 Setting pairs (no test leakage).
  - Apply $h \leftarrow h + \alpha \hat{v}_\ell$ across **all continuation tokens** (both $+\alpha$ on
    MSA → Masri and $-\alpha$ on Masri → MSA), sweeping
    $\alpha \in \{0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6\} \times \|v_\ell\|_2$ **(empirically calibrated on Gemma 3 L17, where $\|v_{17}\|/\|h_{17}\| = 0.022$ brackets `KL = 0.05/0.15/0.30` nats cleanly while $0.25 \times \|h\|$ collapses to `KL = 8.27` nats; both `alpha_v` and `alpha_h` are logged)** to
    trace the **Shift-vs-Neutral-KL Pareto frontier** (reporting shifts at fixed neutral-text KL budgets
    `0.05`, `0.15`, and `0.30` nats with 2,000 paired-bootstrap 95% CIs).
  - **Mandatory controls:** 10 antithetic random-direction pairs ($\pm u$, matched norm = 20 runs) and
    10 antithetic 50/50 MSA-split pairs ($\pm u$, matched norm = 20 runs). Report their **95th
    percentile**, not just their ~0 mean.
  - Validate OOD transfer by applying the `Dial2MSA`-derived vector to natural Youm7 (`AOC-ALDi`) openings,
    and evaluate macro generation shift with `Sentence-ALDi`.

### Part II — Interventions Beyond the 2026 Literature

- **Step 3 — DLA bypass decomposition (circuit routing vs. unembedding bias).** Across all layers $\ell$,
  inject $\Delta h_\ell$ directly into the exact final norm + unembedding (`model.model.norm` + `lm_head`,
  plus Gemma-2 `final_logit_softcapping=30.0` where applicable) to decompose:
  $$\Delta_{\text{direct}}(\ell) = \text{score}(\text{FinalNorm}(h_L + \Delta h_\ell) W_U) - \text{score}(\text{FinalNorm}(h_L) W_U), \qquad \Delta_{\text{indirect}}(\ell) = \Delta_{\text{total}}(\ell) - \Delta_{\text{direct}}(\ell).$$
  Plot both curves across depth so late-layer residual-skip bias (including layer $L-1$) cannot pass as
  downstream circuit computation.
- **Step 4 — SAE clamping vs. CAA & "dark matter" decomposition.** At $\ell^*$ and Gemma Scope 2's
  deeper anchor layers (`L17`, `L22`, `L29`, plus `resid_post_all` if $\ell^*$ falls outside those anchors)
  on the exact same Shift-vs-Neutral-KL Pareto frontier, compare:
  - raw Gemma Scope `16k` top-$k$ clamping ($k \in \{1, 4, 16, 64\}$, reconstruction error preserved:
    $h \leftarrow h + \alpha \sum_{i \in S_k} \Delta f_i w_{\text{dec},i}$);
  - $v_{\text{SAE-all}} = \sum_i \Delta f_i w_{\text{dec},i}$ (full sparse projection of the mean
    difference);
  - $v_{\text{SAE-err}} = v_{\text{CAA}} - v_{\text{SAE-all}}$ (**SAE reconstruction error residual / "dark matter"**).
  Include a 2-layer **Gemma Scope 1 (`gemma-2-2b`, English-heavy) vs. Gemma Scope 2 (`gemma-3-4b-pt`,
  multilingual)** contrast of the $v_{\text{SAE-all}}$ / $v_{\text{SAE-err}}$ split.
- **Step 5 — Three-way disentanglement: EN register vs. pan-colloquial vs. Egyptian-tilted.** The Step-0
  Layer-17 microscope revealed three distinct populations among Masri-positive latents: cross-lingual
  EN+AR slang (e.g., `L10384`, `L3772`, `L1067`, `L1564`), non-English / pan-Arabic colloquial firing
  equally or higher on Lebanese (e.g., `L9522`, `L5816`, `L356`), and rare Egyptian-tilted candidates
  (e.g., `L3461`). Profile Masri-positive SAE latents at $\ell^*$ and deeper anchors (`L17`, `L22`, `L29`)
  on English tweets vs. English Wikipedia and Lebanese vs. Egyptian tweets, and partition $v_{\text{SAE-all}}$
  into three disjoint buckets:
  - $v_{\text{SAE-EN-register}}$: latents with $|d_{\text{EN}}| > 0.5$ and matching sign ($d_{\text{AR}} \cdot d_{\text{EN}} > 0$);
  - $v_{\text{SAE-pan-colloq}}$: $|d_{\text{EN}}| \le 0.5$ and $d_{\text{EG vs. LB}} \le 0.3$ (pan-Arabic / non-English colloquial);
  - $v_{\text{SAE-EG-specific}}$: $|d_{\text{EN}}| \le 0.5$ and $d_{\text{EG vs. LB}} > 0.3$ (**token-audited** to catch topic leaks before labeling as dialect).
  Sweep all three on the Pareto frontier, and apply the Masri CAA and SAE vectors to formal English
  prompts to measure cross-lingual register leakage directly.
- **Step 6 — Causal necessity under Hydra self-repair.** On Masri openings, apply closed-form **LEACE**
  (Belrose et al. 2023) and **rank-1 directional orthogonalisation**
  ($h \leftarrow h - (\hat{v}_\ell^\top h)\hat{v}_\ell$, Arditi et al. 2024) at:
  - (a) single layer $\ell^*$,
  - (b) sliding window $\ell^* \pm 2$, and
  - (c) multi-layer scrubbing ($\ell \in [4, L-2]$).
  Measure the drop in Masri continuation log-odds, `Sentence-ALDi` on generated completions, and
  neutral-text KL.

## Pre-Registered Evaluation Rules & Honest-Negative Discipline

**No cascading kill-switches:** every step runs, caches its results under `notebooks/results/nb12/`, and
reports point estimates with 95% paired-bootstrap CIs (2,000 redraws of tweets/articles) so negatives are
always observable (`AGENTS.md`).

For questions with a binary threshold, `"yes"` requires **`point >= limit and low > 0`** (preventing
noisy wide CIs from passing on tiny point estimates), evaluated at a fixed neutral-text KL budget of
`0.15` nats **(my call)**.

| # | Question | Evaluation at `KL = 0.15` nats | Reading |
|---|---|---|---|
| 1 | **CAA sufficiency (reproduction)** | Shift on `Dial2MSA`, OOD Youm7 log-odds, and `Sentence-ALDi` vs. **95th percentile** of antithetic MSA-split controls (MSA → Masri and Masri → MSA reported separately, plus worst-case leave-one-word-pair-out) | Reproduces distributed dialect steering if it clears the 95th percentile on both ID and OOD |
| 2 | **Downstream circuit use (DLA bypass)** | Indirect fraction $\Delta_{\text{indirect}} / \Delta_{\text{total}}$ at $\ell^*$ (limit: `>= 0.25` **(my call)**) | Separates downstream computation from direct unembedding projection |
| 3 | **SAE latents vs. dark matter & 3-way register split** | Side-by-side Pareto shifts for $v_{\text{CAA}}$, raw SAE top-$k$, $v_{\text{SAE-all}}$, $v_{\text{SAE-err}}$, $v_{\text{SAE-EN-register}}$, $v_{\text{SAE-pan-colloq}}$, and $v_{\text{SAE-EG-specific}}$ | Every outcome is informative: sparse wins, dark matter dominates, EN register dominates, or pan-colloquial dominates |
| 4 | **Causal necessity (Hydra audit)** | Drop in Masri log-odds and `Sentence-ALDi` under single-layer vs. window vs. multi-layer LEACE / orthogonalisation (neutral-text `KL <= 0.15` nats) | Exposes whether the linear subspace is necessary or repaired downstream |

### Unit-Tested Invariants (CPU, tiny random Gemma config, before any real score)

- $\alpha = 0$ steering reproduces the unsteered forward pass identically;
- $\Delta_{\text{direct}} + \Delta_{\text{indirect}} = \Delta_{\text{total}}$ including Gemma-2
  `RMSNorm` and `final_logit_softcapping=30.0`;
- pure-PyTorch JumpReLU encode/decode matches reference math (`relu(x @ W_enc + b_enc) * (pre > threshold)`);
- `<bos>` position 0 is excluded from all mean, covariance, and SAE statistics;
- JumpReLU SAE encoding runs **per non-`<bos>` token before sentence pooling** (encoding sentence-averaged
  residuals in Step 0 initially collapsed `L0` from `88` to `14.7` and hid all 44 AR∩EN overlapping
  latents);
- LEACE reduces linear-probe correlation on the training covariance to 0 (closed-form check);
- antithetic control pairs have exact zero first-order mean drift.

## Limits on the Claim

- The `Dial2MSA` MSA side is translated (mitigated by OOD transfer evaluation on natural Youm7 comments).
- English-trained Gemma Scope 1 SAEs may under-represent Arabic features (explicitly quantified via
  $v_{\text{SAE-err}}$ and the Gemma Scope 2 multilingual contrast).
- `Sentence-ALDi` measures general dialectness rather than Egyptian-only dialectness; it is paired with
  regional EG/LB word-pair and tweet diagnostics.
- Unmatched `EG` vs. `LB` tweets still carry world/diaspora topic leaks even after `nb11`'s place-name
  filter (in Step 0, `L4760` = `Britain`, `L11277` = `Jamaica`, `L12364` = `Massachusetts`, `L14881` =
  `Bronx/NYPD`). Causal claims therefore rest strictly on meaning-matched `Dial2MSA` and single-newspaper
  `Youm7`, and any `EG`-tilted latent is token-audited before labeling it dialect.
- Linear/SAE subspace necessity does not rule out nonlinear multi-feature circuits (left for `nb13`).
- One model family (Gemma 2 / 3), up to 4B parameters, parallel-tweet extraction.

## Code & Substrate Constraints

- Sequential model residency: unload Gemma before loading `Sentence-ALDi` (~650 MB).
- `bfloat16` weights, pure PyTorch hooks, batched sweeps with cached per-layer `float16` activations and
  Pareto tables under `notebooks/results/nb12/`.
- Target runtime on Strix Halo: **<10 min cold / <30s cached** (smoke-test batch throughput first per
  `AGENTS.md`).
- Bilingual, right-to-left notebook with outputs saved; zero new Python packages.

## Not Included

- Transcoder / CLT attribution graphs (`nb13` follow-up once `nb12` localises the active layers/features).
- Supervised `ReFT-r1` or `YaPO` training.
- Models larger than 4B.

## Sources

- Wu et al. (2025, ICML), *AxBench* — [arXiv:2501.17148](https://arxiv.org/abs/2501.17148)
- Kantamneni et al. (2025, ICML), *Are Sparse Autoencoders Useful?* — [arXiv:2502.16681](https://arxiv.org/abs/2502.16681)
- Karvonen et al. (2025, ICML), *SAEBench* — [arXiv:2503.09532](https://arxiv.org/abs/2503.09532)
- Chanin et al. (2024, NeurIPS), *A is for Absorption* — [arXiv:2409.14507](https://arxiv.org/abs/2409.14507)
- Lieberum et al. (2024), *Gemma Scope* — [arXiv:2408.05147](https://arxiv.org/abs/2408.05147)
- Gemma Team (2025), *Gemma 3* — [arXiv:2503.19786](https://arxiv.org/abs/2503.19786) (with Gemma Scope 2, `google/gemma-scope-2-4b-pt`)
- Elozeiri et al. (2026, EMNLP Findings), *Can Dialects Be Steered Like Languages?* — [arXiv:2607.03936](https://arxiv.org/abs/2607.03936)
- Al Ghussin et al. (2026, ACL TrustNLP), *English-Trained SAEs Degrade Cross-Lingual Steering* — [arXiv:2605.23036](https://arxiv.org/abs/2605.23036)
- Belrose et al. (2023), *LEACE* — [arXiv:2306.03819](https://arxiv.org/abs/2306.03819)
- Panickssery / Rimsky et al. (2024, ACL), *CAA* — [arXiv:2312.06681](https://arxiv.org/abs/2312.06681)
- Arditi et al. (2024, NeurIPS), *Refusal in Language Models Is Mediated by a Single Direction* — [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
- Rushing & Nanda (2024, ICML), *Self-Repair* — [arXiv:2402.15390](https://arxiv.org/abs/2402.15390)
- Wendler et al. (2024, ACL), *Do Llamas Work in English?* — [arXiv:2402.10588](https://arxiv.org/abs/2402.10588)
- Dumas et al. (2025, ACL), *Disentangling Language and Concept* — [arXiv:2411.08745](https://arxiv.org/abs/2411.08745)
- Keleg, Goldwater & Magdy (2023, EMNLP), *ALDi* — [arXiv:2310.13747](https://arxiv.org/abs/2310.13747)
