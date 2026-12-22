"""probes.py — shared helper for the probing-methods ladder (rung probe_a onward).

Self-contained companion to tiny.py: where tiny.py builds tiny *models*, this
builds tiny *probes* — the logistic-regression readouts and their controls that
tell you whether a feature is linearly recoverable from a representation.

Depends only on numpy, torch, and scikit-learn (plus `datasets` for the corpus
loader, matching corpus.py). Delivered to Colab by wget of this single file;
imported locally as a sibling module.

The zero-layer model here is the same one Phase A used
(experiments/embedding-probes/train_embedding_model.py): embeddings + positional
+ LayerNorm + tied head, *no attention, no MLP*. All learnable structure lives in
W_E, so a probe on its pooled embeddings measures what the **tokenization** makes
available — which is exactly rung probe_a's lesson.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import re
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_SEED = 0


# --------------------------------------------------------------------------- #
# 1. Corpus: register-labelled sentences (MSA vs Masri).
#    Dialect is a *sentence-level* label — no morphological gold needed — so it
#    is the cleanest feature to teach "what is a probe" on.
# --------------------------------------------------------------------------- #
def load_dialect_corpus(
    max_msa: int = 20_000, max_masri: int = 10_000, cache_path: str | None = None
) -> dict:
    """Stream MSA (Arabic Wikipedia) + Masri (EG tweets); return labelled sentences.

    Mirrors src/fanous_lens/tokenizers/corpora.load_corpora but self-contained so
    the ladder notebooks stay wget-portable. Returns::

        {"sentences": [str, ...], "register": np.ndarray[int]  # 1 = Masri, 0 = MSA}

    Masri is label 1 (the register the project cares about). Registers are
    interleaved by the caller if a shuffle is wanted (do it with a fixed seed).

    If ``cache_path`` is given, the (streamed, slow) corpus is written there as JSON
    on the first pass and reloaded instantly on every re-run — the notebook's
    idempotent <10-min bar.
    """
    import json

    if cache_path and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            blob = json.load(f)
        labels = np.array(blob["register"], dtype=int)
        # Each source is streamed in a fixed order, so a bigger cache starts with a smaller one.
        msa_rows, masri_rows = (np.where(labels == source)[0] for source in (0, 1))
        # Files from before sizes were stored are judged by how many sentences they hold.
        held = blob.get("asked_for", [len(msa_rows), len(masri_rows)])
        if held[0] >= max_msa and held[1] >= max_masri:
            rows = np.concatenate([msa_rows[:max_msa], masri_rows[:max_masri]])
            print(f"[corpus] cache hit: {len(rows):,} sentences from {cache_path}")
            return {"sentences": [blob["sentences"][i] for i in rows], "register": labels[rows]}
        print(f"[corpus] cache holds only {held} of {[max_msa, max_masri]} — downloading more")

    from datasets import load_dataset

    msa: list[str] = []
    wiki = load_dataset("wikimedia/wikipedia", "20231101.ar", split="train", streaming=True)
    for article in wiki:
        for line in article["text"].split("\n"):
            s = line.strip()
            if len(s) > 20:
                msa.append(s)
                if len(msa) >= max_msa:
                    break
        if len(msa) >= max_msa:
            break

    masri: list[str] = []
    tweets = load_dataset("amgadhasan/arabic_tweets_dialects", split="train", streaming=True)
    for row in tweets:
        if row["dialect"] == "EG":
            s = row["text"].strip()
            if len(s) > 10:
                masri.append(s)
                if len(masri) >= max_masri:
                    break

    sentences = msa + masri
    register = np.array([0] * len(msa) + [1] * len(masri), dtype=int)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        blob = {
            "sentences": sentences,
            "register": register.tolist(),
            "asked_for": [max_msa, max_masri],
        }
        with open(f"{cache_path}.partial", "w", encoding="utf-8") as f:
            json.dump(blob, f, ensure_ascii=False)
        os.replace(f"{cache_path}.partial", cache_path)
        print(f"[corpus] cached {len(sentences):,} sentences -> {cache_path}")
    return {"sentences": sentences, "register": register}


# --------------------------------------------------------------------------- #
# 2. The zero-layer model — embeddings only (no attention, no MLP).
# --------------------------------------------------------------------------- #
class ZeroLayerModel(nn.Module):
    """embed + positional + LayerNorm + tied LM head. All structure lives in W_E."""

    def __init__(self, vocab_size: int, d_model: int = 256, max_len: int = 256):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.embed(input_ids) + self.pos(positions)[None, :, :]
        return self.lm_head(self.ln(x))

    @property
    def w_e(self) -> torch.Tensor:
        """The embedding table [vocab, d_model], detached on CPU — the probe's input."""
        return self.embed.weight.detach().cpu()


@dataclass
class ZeroLayerConfig:
    vocab_size: int
    d_model: int = 256
    seq_len: int = 128
    batch_size: int = 64
    max_steps: int = 3_000
    lr: float = 1e-3
    seed: int = DEFAULT_SEED
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def available_ram_gb() -> float | None:
    """System memory free for new work, in GB. None where Linux's /proc is missing."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def check_memory(min_ram_gb: float = 8.0, min_gpu_gb: float = 2.0) -> None:
    """Stop with a clear message *before* memory runs out, rather than during a run."""
    readings = [("system memory", available_ram_gb(), min_ram_gb)]
    if min_gpu_gb > 0 and torch.cuda.is_available():
        readings.append(("GPU memory", torch.cuda.mem_get_info()[0] / 2**30, min_gpu_gb))
    for name, have, need in readings:
        if have is not None and have < need:
            raise RuntimeError(
                f"Only {have:.1f} GB of {name} is available and this step needs {need:g} GB. "
                "Please free some memory (close a browser or another model), then run this cell "
                "again. Models that already finished are kept if a cache folder was given."
            )


def _model_settings(cfg: ZeroLayerConfig, token_ids: list[int]) -> dict:
    """Everything that decides what training produces, for matching a cache to a request."""
    corpus = hashlib.sha256(np.asarray(token_ids, dtype=np.int64).tobytes()).hexdigest()
    names = ("vocab_size", "d_model", "seq_len", "batch_size", "max_steps", "lr", "seed")
    return {name: getattr(cfg, name) for name in names} | {"corpus": corpus}


def _load_cached_model(
    cfg: ZeroLayerConfig, token_ids: list[int], path: str | None, device: str
) -> dict | None:
    """The cached result for exactly these settings, or None if there isn't one.

    Older files don't record every setting. A missing seed means 0, and other missing
    settings are taken to match. They may also lack the starting table (``w_e_init``).
    """
    if not path or not os.path.exists(path):
        return None
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        ckpt.setdefault("seed", 0)
        ckpt.setdefault("max_steps", len(ckpt["losses"]))
        ckpt.setdefault("seq_len", ckpt["state_dict"]["pos.weight"].shape[0])
    except (RuntimeError, EOFError, KeyError, AttributeError, pickle.UnpicklingError):
        print(f"[model] can't read {path} — retraining")
        return None
    wanted = _model_settings(cfg, token_ids)
    changed = [name for name, value in wanted.items() if ckpt.get(name, value) != value]
    if changed:
        print(f"[model] cache was made with another {', '.join(changed)} — retraining {path}")
        return None
    model = ZeroLayerModel(cfg.vocab_size, cfg.d_model, max_len=cfg.seq_len).to(device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"[model] cache hit: final_loss={ckpt['final_loss']:.3f} from {path}")
    w_e_init = ckpt.get("w_e_init")
    return {
        "model": model,
        "losses": ckpt["losses"],
        "final_loss": ckpt["final_loss"],
        "w_e_init": None if w_e_init is None else w_e_init.cpu(),
    }


def _save_model(cfg: ZeroLayerConfig, token_ids: list[int], result: dict, path: str) -> None:
    """Write to a temporary file, then rename, so a killed run never leaves half a cache."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    partial = f"{path}.partial"
    torch.save(
        {
            "state_dict": result["model"].state_dict(),
            "w_e_init": result["w_e_init"],
            "losses": result["losses"],
            "final_loss": result["final_loss"],
        }
        | _model_settings(cfg, token_ids),
        partial,
    )
    os.replace(partial, path)
    print(f"[model] cached -> {path}")


def train_zero_layer(
    cfg: ZeroLayerConfig, token_ids: list[int], log_every: int = 0, cache_path: str | None = None
) -> dict:
    """Train a ZeroLayerModel on a flat id stream; return {model, losses, final_loss, w_e_init}.

    Sampled-batch SGD over next-token prediction. `token_ids` is one long list of
    compact ids (see make_compact_encoder in tiny.py). Fast on the iGPU; the point
    is only to *reshape W_E*, not to reach a strong LM.

    ``w_e_init`` is the embedding table before the first step: the fair "untrained"
    partner for this exact model.

    If ``cache_path`` is given, a checkpoint made with the same settings and
    corpus is loaded instead of retraining; otherwise the result is saved there.
    """
    cached = _load_cached_model(cfg, token_ids, cache_path, cfg.device)
    if cached:
        return cached

    torch.manual_seed(cfg.seed)
    ids = torch.as_tensor(token_ids, dtype=torch.long)
    n_windows = ids.shape[0] // cfg.seq_len
    if n_windows < 2:
        raise ValueError(f"corpus too small: {ids.shape[0]} ids < {2 * cfg.seq_len}")
    windows = ids[: n_windows * cfg.seq_len].reshape(n_windows, cfg.seq_len)

    model = ZeroLayerModel(cfg.vocab_size, cfg.d_model, max_len=cfg.seq_len)
    w_e_init = model.w_e.clone()
    model = model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    g = torch.Generator().manual_seed(cfg.seed)
    losses: list[float] = []
    model.train()
    for step in range(cfg.max_steps):
        idx = torch.randint(0, n_windows, (cfg.batch_size,), generator=g)
        batch = windows[idx].to(cfg.device)
        logits = model(batch)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and ((step + 1) % log_every == 0 or (step + 1) == cfg.max_steps):
            print(f"  step {step + 1:>5}/{cfg.max_steps}  loss={losses[-1]:.3f}")
    result = {
        "model": model,
        "losses": losses,
        "final_loss": losses[-1],
        "w_e_init": w_e_init,
    }
    if cache_path:
        _save_model(cfg, token_ids, result, cache_path)
    return result


@dataclass
class TablePair:
    """One model's embedding table after training, and the same table before it."""

    seed: int
    trained: np.ndarray
    untrained: np.ndarray
    losses: list[float]


def train_table_pairs(
    cfg: ZeroLayerConfig,
    token_ids: list[int],
    seeds,
    cache_dir: str | None = None,
    gpu_cap_gb: float = 2.0,
) -> list[TablePair]:
    """Train one model per seed, one at a time, keeping only its two tables.

    Memory stays flat however many seeds there are: each model leaves the GPU before
    the next starts, and memory is checked before each training run.
    """
    on_gpu = cfg.device.startswith("cuda")
    if on_gpu:
        total = torch.cuda.mem_get_info()[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_cap_gb * 2**30 / total))
    pairs, seeds = [], list(seeds)
    for number, seed in enumerate(seeds, start=1):
        seed_cfg = replace(cfg, seed=seed)
        path = os.path.join(cache_dir, f"seed{seed}.pt") if cache_dir else None
        result = _load_cached_model(seed_cfg, token_ids, path, "cpu")
        if result is None or result["w_e_init"] is None:
            check_memory(min_gpu_gb=gpu_cap_gb if on_gpu else 0.0)
            print(
                f"[model] training model {number} of {len(seeds)} on {cfg.device} ...", flush=True
            )
            result = train_zero_layer(seed_cfg, token_ids)
            if path:
                _save_model(seed_cfg, token_ids, result, path)
        pairs.append(
            TablePair(
                seed=seed,
                trained=result["model"].w_e.numpy().copy(),
                untrained=result["w_e_init"].numpy().copy(),
                losses=result["losses"],
            )
        )
        del result
        if on_gpu:
            torch.cuda.empty_cache()
    return pairs


# --------------------------------------------------------------------------- #
# 3. Pooling: turn a text into one vector by averaging its token embeddings.
#    A (near-random at init) linear projection of the text's bag of tokens —
#    which is exactly why the zero-layer probe scores the *tokenization*.
# --------------------------------------------------------------------------- #
def pooled_embeddings(w_e: torch.Tensor, encode, texts: list[str]) -> np.ndarray:
    """Mean token embedding per text -> [n_texts, d_model] float32 (zeros if empty)."""
    d = w_e.shape[1]
    rows = np.zeros((len(texts), d), dtype=np.float32)
    for i, t in enumerate(texts):
        ids = encode(t)
        ids = [j for j in ids if 0 <= j < w_e.shape[0]]
        if ids:
            rows[i] = w_e[ids].mean(dim=0).numpy()
    return rows


# --------------------------------------------------------------------------- #
# 4. The probe itself + its controls.
# --------------------------------------------------------------------------- #
def probe_auc(
    x: np.ndarray, y: np.ndarray, seed: int = DEFAULT_SEED, min_per_class: int = 30
) -> float | None:
    """Held-out logistic-probe ROC-AUC with StandardScaler. None if a class too small.

    StandardScaler is load-bearing once features differ in scale (Phase-A-depth
    §1); logistic regression + a 30% stratified holdout is the standard probe.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    mask = y >= 0
    x, y = x[mask], y[mask]
    pos = int(y.sum())
    if pos < min_per_class or (len(y) - pos) < min_per_class:
        return None
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(scaler.transform(x_tr), y_tr)
    proba = clf.predict_proba(scaler.transform(x_te))[:, 1]
    return round(float(roc_auc_score(y_te, proba)), 3)


def make_controls(texts: list[str], seed: int = DEFAULT_SEED) -> dict[str, np.ndarray]:
    """Two control labels every probe run needs:

    - ``random``: coin-flip labels — a valid probe must sit at AUC ~= 0.50 (no leakage).
    - ``length``: is the text longer than the median? — must be *decodable* (AUC well
      above 0.50), proving the probe + representation actually work.
    """
    rng = np.random.default_rng(seed)
    length = np.array([len(t) for t in texts])
    return {
        "random": rng.integers(0, 2, size=len(texts)),
        "length": (length > np.median(length)).astype(int),
    }


# --------------------------------------------------------------------------- #
# 5. Controls that catch a probe out (rung probe_b).
#    Words: does the probe remember items it has seen?  Frequency: does the label
#    just track how common an item is?  Training: what does the model itself add?
# --------------------------------------------------------------------------- #
def sample_words(
    sentences: list[str], n: int = 20_000, seed: int = DEFAULT_SEED
) -> tuple[list[str], np.ndarray]:
    """Draw word occurrences; return the distinct words and each occurrence's word index."""
    found = [w for s in sentences for w in s.split() if len(w) >= 2]
    rng = np.random.default_rng(seed)
    drawn = [found[i] for i in rng.choice(len(found), min(n, len(found)), replace=False)]
    words = sorted(set(drawn))
    index = {w: i for i, w in enumerate(words)}
    return words, np.array([index[w] for w in drawn])


def coin_flip_labels(n: int, seed: int) -> np.ndarray:
    """A control task (Hewitt & Liang 2019): one meaningless label per distinct item.

    Nothing links the label to the item, so scoring above 0.5 takes memory.
    """
    return np.random.default_rng(seed).integers(0, 2, size=n)


def _fit_and_score(x_train, y_train, x_test) -> np.ndarray:
    """The same probe as probe_auc: StandardScaler, then logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(scaler.transform(x_train), y_train)
    return clf.decision_function(scaler.transform(x_test))


def split_auc(
    x: np.ndarray,
    y: np.ndarray,
    occ: np.ndarray,
    seed: int,
    by: Literal["occurrence", "word"],
) -> float:
    """Test AUC over word *occurrences*, with 30% held out.

    ``x`` and ``y`` have one row per distinct word; ``occ`` says which word each
    occurrence is. ``by="occurrence"`` lets a word sit in both training and test.
    ``by="word"`` keeps every word on one side.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    if by == "occurrence":
        test = rng.random(len(occ)) < 0.3
    elif by == "word":
        test = (rng.random(len(y)) < 0.3)[occ]
    else:
        raise ValueError(f"by must be 'occurrence' or 'word', not {by!r}")
    train_items, test_items = occ[~test], occ[test]
    scores = _fit_and_score(x[train_items], y[train_items], x[test_items])
    return float(roc_auc_score(y[test_items], scores))


def _heldout_scores(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_folds: int = 5,
    pair_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Score each item with a probe that never saw it, as a rank within its fold.

    Each fold has its own probe with its own scale, so ranks make folds comparable.
    ``pair_ids`` (see frequency_pairs) keeps matched items in the same fold.
    """
    from scipy.stats import rankdata
    from sklearn.model_selection import StratifiedKFold

    smallest = int(np.bincount(y, minlength=2).min())
    if smallest < n_folds:
        raise ValueError(f"only {smallest} examples of one label, but {n_folds} folds need more")
    scores = np.zeros(len(y))
    if pair_ids is None:
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, y)
    else:
        ids, position = np.unique(pair_ids, return_inverse=True)
        fold = (np.random.default_rng(seed).permutation(len(ids)) % n_folds)[position]
        folds = [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_folds)]
    for train, test in folds:
        scores[test] = rankdata(_fit_and_score(x[train], y[train], x[test])) / len(test)
    return scores


def heldout_auc(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_folds: int = 5,
    pair_ids: np.ndarray | None = None,
) -> float:
    """Cross-validated AUC with one row per distinct item, each counted once."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, _heldout_scores(x, y, seed, n_folds, pair_ids)))


def source_counts(id_lists, register: np.ndarray, vocab_size: int) -> np.ndarray:
    """How often each piece occurs per source: row 0 = Wikipedia, row 1 = tweets."""
    counts = np.zeros((2, vocab_size), dtype=int)
    for ids, source in zip(id_lists, register, strict=True):
        np.add.at(counts[source], ids, 1)
    return counts


def tweet_leaning(counts: np.ndarray) -> np.ndarray:
    """1 where a piece takes a larger share of the tweets than of Wikipedia.

    This is about the *source*. Topic and genre differ between the two as well as
    dialect, so the label must not be read as "Masri".
    """
    rates = (counts + 0.5) / counts.sum(axis=1, keepdims=True)
    return (rates[1] > rates[0]).astype(int)


def arabic_only(id_to_str: dict[int, str], vocab_size: int) -> np.ndarray:
    """True for pieces made entirely of Arabic letters (no digits, Latin, emoji or marks)."""
    letters = re.compile(r"[\u0621-\u064A]+")
    return np.array([bool(letters.fullmatch(id_to_str.get(i, ""))) for i in range(vocab_size)])


def frequency_groups(totals: np.ndarray, n_groups: int = 20) -> np.ndarray:
    """Group number per piece, from rare to common, in roughly equal-sized groups."""
    log_count = np.log(totals)
    edges = np.quantile(log_count, np.linspace(0, 1, n_groups + 1)[1:-1])
    return np.digitize(log_count, edges)


def balance_by_frequency(
    y: np.ndarray, totals: np.ndarray, seed: int, n_groups: int = 20
) -> np.ndarray:
    """Pick pieces so both labels are equally common at every frequency level.

    Within each frequency group, keep as many of each label as the rarer one has.
    """
    rng = np.random.default_rng(seed)
    groups = frequency_groups(totals, n_groups)
    keep = []
    for g in np.unique(groups):
        ones, zeros = (rng.permutation(np.where((groups == g) & (y == c))[0]) for c in (1, 0))
        n = min(len(ones), len(zeros))
        keep += [ones[:n], zeros[:n]]
    return np.sort(np.concatenate(keep))


def frequency_pairs(
    y: np.ndarray, totals: np.ndarray, keep: np.ndarray, n_groups: int = 20
) -> np.ndarray:
    """Pair each kept piece of one label with one of the other from its frequency group.

    Pass the result as ``pair_ids`` so partners share a fold. Otherwise, holding out
    one piece tips its group towards the other label in training, and a probe that
    reads frequency scores *below* 0.5 on balanced data.
    """
    groups = frequency_groups(totals, n_groups)[keep]
    pair_ids = np.empty(len(keep), dtype=int)
    start = 0
    for g in np.unique(groups):
        for label in (0, 1):
            members = np.where((groups == g) & (y[keep] == label))[0]
            pair_ids[members] = start + np.arange(len(members))
        start += len(members)
    return pair_ids


def _weighted_aucs(scores: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """One AUC per row of ``weights`` [redraws, items]; tied scores count half."""
    order = np.argsort(scores, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) > 0])
    ones = np.add.reduceat(weights[:, order] * (y[order] == 1), starts, axis=1)
    zeros = np.add.reduceat(weights[:, order] * (y[order] == 0), starts, axis=1)
    below = np.cumsum(zeros, axis=1) - zeros
    return (ones * (below + zeros / 2)).sum(axis=1) / (ones.sum(axis=1) * zeros.sum(axis=1))


@dataclass
class Gain:
    """What training added: average trained AUC minus untrained AUC, with its interval."""

    trained: float
    untrained: float
    gain: float
    low: float
    high: float
    per_seed: list[float]


def paired_gain(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    chosen: list[np.ndarray] | None = None,
    pair_ids: list[np.ndarray] | None = None,
    n_boot: int = 2_000,
    seed: int = DEFAULT_SEED,
) -> Gain:
    """Compare trained and untrained tables pair by pair, with a 95% interval.

    ``pairs`` holds (trained, untrained) features with one row per item. ``chosen``
    optionally gives the items to use for each pair, and ``pair_ids`` their matched
    partners. Both members of a pair share
    items and folds. The interval redraws the items (the same redraw for every pair)
    and which pairs are averaged. Probes are fitted once, not once per redraw.
    """
    n_items, n_pairs = len(y), len(pairs)
    chosen = chosen if chosen is not None else [np.arange(n_items)] * n_pairs
    scored = []
    for k, ((x_trained, x_untrained), items) in enumerate(zip(pairs, chosen, strict=True)):
        labels = y[items]
        matched = pair_ids[k] if pair_ids is not None else None
        scored.append(
            (
                items,
                labels,
                _heldout_scores(x_trained[items], labels, seed=k, pair_ids=matched),
                _heldout_scores(x_untrained[items], labels, seed=k, pair_ids=matched),
            )
        )

    def aucs(weights):  # -> [2, pairs, redraws]; row 0 = trained
        per_pair = [
            [_weighted_aucs(s, labels, weights[:, items]) for s in (trained, untrained)]
            for items, labels, trained, untrained in scored
        ]
        return np.array(per_pair).transpose(1, 0, 2)

    point = aucs(np.ones((1, n_items)))[:, :, 0]
    rng = np.random.default_rng(seed)
    redrawn = []
    for start in range(0, n_boot, 100):  # small batches keep memory flat
        n = min(100, n_boot - start)
        weights = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=n).astype(float)
        trained, untrained = aucs(weights)
        which = rng.integers(0, n_pairs, size=(n_pairs, n))
        redrawn.append(np.take_along_axis(trained - untrained, which, axis=0).mean(axis=0))
    low, high = np.quantile(np.concatenate(redrawn), [0.025, 0.975])
    per_seed = point[0] - point[1]
    return Gain(
        trained=float(point[0].mean()),
        untrained=float(point[1].mean()),
        gain=float(per_seed.mean()),
        low=float(low),
        high=float(high),
        per_seed=per_seed.tolist(),
    )


def verdict(gain: Gain, checks: dict[str, float], limit: float = 0.05) -> str:
    """Turn a gain into words, by rules fixed before the run. The first match applies.

    ``checks`` are scores that should sit at chance; any outside 0.45-0.55 means the
    test itself can't be trusted, so the answer is "can't tell".
    """
    if not all(0.45 <= score <= 0.55 for score in checks.values()):
        return "can't tell"
    if gain.low > 0:
        return "learned" if gain.high >= limit else "learned, but too small to matter"
    if -limit < gain.low and gain.high < limit:
        return "not learned"
    return "can't tell"


# --------------------------------------------------------------------------- #
# 6. Network-free fixtures — used by verify_notebooks.py so the reference runs
#    in seconds in CI without streaming HuggingFace datasets or loading mGPT.
# --------------------------------------------------------------------------- #
_SYNTH_MSA = [
    "الكتاب",
    "المدرسة",
    "الجامعة",
    "العلم",
    "المعرفة",
    "البحث",
    "الدراسة",
    "القراءة",
    "الفكرة",
    "النظرية",
]
_SYNTH_MASRI = ["عايز", "ازيك", "يلا", "خالص", "كده", "اهو", "معلش", "يعني", "بجد", "قوي"]


def synthetic_dialect_corpus(n_per_reg: int = 200, seed: int = DEFAULT_SEED) -> dict:
    """A tiny two-register corpus with **disjoint** vocab (no network).

    Same shape as load_dialect_corpus. The vocab gap makes dialect trivially
    recoverable — which is the point: it reproduces the real MSA/Masri lesson
    (high AUC from tokenization alone) fast enough for CI.
    """
    rng = np.random.default_rng(seed)
    sentences, register = [], []
    for reg, vocab in ((0, _SYNTH_MSA), (1, _SYNTH_MASRI)):
        for _ in range(n_per_reg):
            k = int(rng.integers(4, 10))
            sentences.append(" ".join(rng.choice(vocab, size=k)))
            register.append(reg)
    return {"sentences": sentences, "register": np.array(register, dtype=int)}


def synthetic_control_corpus(
    n_per_source: int = 400, n_words: int = 400, seed: int = DEFAULT_SEED
) -> dict:
    """Made-up words with the traits probe_b's controls need (no network).

    A few words are very common and most are rare; about a third start with ال; and
    each source prefers some words over others. Same shape as load_dialect_corpus.
    """
    rng = np.random.default_rng(seed)
    letters = np.array(list("بتثجحخدذرزسشصضطظعغفقكلمنهوي"))
    words: list[str] = []
    while len(words) < n_words:
        word = "".join(rng.choice(letters, size=rng.integers(3, 7)))
        word = f"ال{word}" if rng.random() < 0.35 else word
        if word not in words:
            words.append(word)
    base = 1 / np.arange(1, n_words + 1)
    sentences, register = [], []
    for source in (0, 1):
        share = base * np.exp(rng.normal(0, 0.8, n_words))
        share /= share.sum()
        for _ in range(n_per_source):
            sentences.append(" ".join(rng.choice(words, size=rng.integers(6, 14), p=share)))
            register.append(source)
    return {"sentences": sentences, "register": np.array(register, dtype=int)}


def whitespace_encoder(texts: list[str]):
    """Build a whitespace tokenizer over `texts` -> (encode, vocab_size). id 0 = [UNK].

    A dependency-free stand-in for tiny.make_compact_encoder (mGPT) on the
    synthetic corpus, so CI needs neither a HuggingFace download nor `transformers`.
    """
    vocab: dict[str, int] = {}
    for t in texts:
        for w in t.split():
            if w not in vocab:
                vocab[w] = len(vocab) + 1  # 0 reserved for [UNK]

    def encode(text: str) -> list[int]:
        return [vocab.get(w, 0) for w in text.split()]

    return encode, len(vocab) + 1


_BUCKWALTER = str.maketrans(
    "ءآأؤإئابةتثجحخدذرزسشصضطظعغـفقكلمنهوىيًٌٍَُِّْ",
    "'|>&<}AbptvjHxd*rzs$SDTZEg_fqklmnhwYyFNKaui~o",
)


def buckwalter(text: str) -> str:
    """Buckwalter transliteration, so readers without Arabic script can follow along."""
    return text.translate(_BUCKWALTER)


def definite_labels(words: list[str]) -> np.ndarray:
    """Cheap, gold-free definiteness proxy: does the word start with the article ``ال``?

    A teaching stand-in for camel-tools' morphological gold (Phase A used the gold).
    Good enough to demonstrate a *word-level* probe alongside the sentence-level
    dialect probe; not a research-grade label.
    """
    return np.array([1 if w.startswith("ال") else 0 for w in words], dtype=int)
