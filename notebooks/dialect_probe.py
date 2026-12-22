"""dialect_probe.py — the measuring code behind nb05: does the model encode that it's reading Masri?

The idea: take a word that appears in both an MSA and a Masri text, give the model three
words of context and then that word, and ask at every layer whether its state shows which
context it came from. The word itself is the same on both sides, so it gives nothing away.
"""

from __future__ import annotations

import ast
import collections
import functools
import hashlib
import html
import re
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "education"))
from probes import _weighted_aucs, check_memory

N_FOLDS = 5
MGPT, MGPT_REVISION = "ai-forever/mGPT", "ce7f26d7690b06c36ef85393ccbcdc87d4bab0e0"
TWEETS = "amgadhasan/arabic_tweets_dialects"
TWEETS_REVISION = "423e3b7f3809c91de94332da20cd2226a82b21d5"
PROBE_CS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
WORD_CS = (0.1, 0.3, 1.0, 3.0, 10.0)

# --------------------------------------------------------------------------- #
# 1. Data. Fetched at fixed commits, checked, and kept out of git.
# --------------------------------------------------------------------------- #
_GITHUB = "https://raw.githubusercontent.com"
SOURCES = {
    "aldi/AOC-ALDi.tar.gz": (
        f"{_GITHUB}/AMR-KELEG/ALDi/d783d0c1cff22aad8edb5f6009fd80b96b19d1c2/data/AOC-ALDi.tar.gz",
        "c57efb5d6449002b35b9cab102c126de6151500cb1e7617609a7242937e5518e",
    ),
    "dial2msa/egy_train.csv": (
        f"{_GITHUB}/khered20/Dial2MSA-Verified/40adc47dc0edec56ce9143baf83c9e96ab938df7"
        "/train/egy_train.csv",
        "7e0a9e230a28d1616ee6ebdc8356827cfd3bbe4699718e14e115ac1791d424ea",
    ),
}
_AOC_COLUMNS = ["sentence", "dialect", "document", "source"]  # never the annotator columns


def fetch(root: Path) -> None:
    """Download any missing file, and refuse one whose contents are not the expected ones."""
    for name, (url, sha) in SOURCES.items():
        path = Path(root) / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            urllib.request.urlretrieve(url, partial)
            partial.replace(path)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != sha:
            raise ValueError(f"{path} is not the expected file (SHA-256 {found[:12]}…)")


def clean(text: str) -> str:
    """Arabic letters and single spaces only; no HTML, diacritics or tatweel."""
    text = html.unescape(html.unescape(str(text)))  # some comments were escaped twice
    text = re.sub("[\u064b-\u065f\u0670\u0640]", "", text)
    text = re.sub("[^\u0621-\u063a\u0641-\u064a ]", " ", text)
    return " ".join(text.split())


def select_youm7(raw: pd.DataFrame, min_words: int = 5) -> pd.DataFrame:
    """Youm7 reader comments that every annotator called MSA (0) or Egyptian (1)."""
    raw = raw[raw.source == "youm7_c"]
    labels = raw.dialect.map(ast.literal_eval).map(set)
    y = labels.map(lambda s: {"msa": 0, "egyptian": 1}.get(next(iter(s))) if len(s) == 1 else None)
    df = pd.DataFrame({"text": raw.sentence.map(clean), "y": y, "group": raw.document})
    df = df.drop_duplicates("text")
    df = df[df.y.notna() & (df.text.str.split().str.len() >= min_words)]
    return df.astype({"y": int}).reset_index(drop=True)


def load_youm7(root: Path) -> pd.DataFrame:
    parts = []
    with tarfile.open(Path(root) / "aldi/AOC-ALDi.tar.gz") as tar:
        for split in ("train", "dev", "test"):
            member = tar.extractfile(f"AOC-ALDi/{split}.tsv")
            parts.append(pd.read_csv(member, sep="\t", usecols=_AOC_COLUMNS))
    return select_youm7(pd.concat(parts, ignore_index=True))


def select_dial2msa(raw: pd.DataFrame) -> pd.DataFrame:
    """Each Egyptian tweet (1) with its best-scored MSA translation (0)."""
    best = raw.sort_values("egytomsa:confidence", ascending=False, kind="stable")
    best = best.drop_duplicates("id")
    sides = [
        pd.DataFrame({"text": best[column].map(clean), "y": y, "group": best.id})
        for y, column in ((0, "msa"), (1, "tweet"))
    ]
    return pd.concat(sides, ignore_index=True)


def load_dial2msa(root: Path) -> pd.DataFrame:
    return select_dial2msa(pd.read_csv(Path(root) / "dial2msa/egy_train.csv"))


def merge_ya(text: str) -> str:
    """Write final ى as ي: many Egyptians use them interchangeably, so it isn't a dialect word."""
    return text.replace("ى", "ي")


def select_tweets(
    raw: pd.DataFrame, countries: tuple[str, str], per_side: int, seed: int = 0, min_words: int = 5
) -> pd.DataFrame:
    """Equal numbers of tweets from two countries, labelled 0 and 1 in the order given."""
    raw = raw[raw.dialect.isin(countries)]
    bare = raw.text.map(lambda t: re.sub(r"https?:\S*|@\w+|#\S+", " ", t))
    y = raw.dialect.map({country: label for label, country in enumerate(countries)})
    df = pd.DataFrame({"text": bare.map(clean).map(merge_ya), "y": y}).drop_duplicates("text")
    df = df[df.text.str.split().str.len() >= min_words]
    df = df.groupby("y").sample(per_side, random_state=seed).reset_index(drop=True)
    return df.assign(group=np.arange(len(df)))  # no author IDs, so each tweet stands alone


def load_tweets(countries: tuple[str, str], per_side: int, seed: int = 0) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        TWEETS, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=TWEETS_REVISION
    )
    return select_tweets(pd.read_parquet(path), countries, per_side, seed)


_PLACES = re.compile(
    "(?:[وف]?(?:ال|بال|لل|كال|[بلك])?)"
    "(?:مصر|مصري|مصريه|مصرية|مصريين|مصريات|قاهره|قاهرة|اسكندريه|اسكندرية|إسكندرية"
    "|لبنان|لبناني|لبنانيه|لبنانية|لبنانيين|لبنانيات|بيروت|طرابلس|صيدا)"
)


def is_place(word: str) -> bool:
    """Egypt, Lebanon, their people or main cities, with or without prefixes."""
    word = merge_ya(word)
    return bool(_PLACES.fullmatch(word)) or word == "للبنان"


def without_places(windows: pd.DataFrame) -> pd.DataFrame:
    """Drop a pair if either side names one of the two countries."""
    named = (windows.context + " " + windows.word).map(lambda t: any(map(is_place, t.split())))
    return windows[~windows.pair.isin(set(windows.pair[named]))].reset_index(drop=True)


def draw_pairs(windows: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """A random ``n`` pairs, so two datasets can be compared at the same size."""
    pairs = windows.pair.unique()
    if len(pairs) < n:
        raise ValueError(f"only {len(pairs)} pairs, but {n} were asked for")
    chosen = np.random.default_rng(seed).permutation(pairs)[:n]
    return windows[windows.pair.isin(chosen)].reset_index(drop=True)


def article_folds(groups: np.ndarray, seed: int = 0) -> np.ndarray:
    """A fold per row, with every row of an article in the same one."""
    names, where = np.unique(groups, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(names)) % N_FOLDS)[where]


def matched_windows(
    df: pd.DataFrame,
    fold: np.ndarray,
    pieces,
    context: int = 3,
    cap: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """Pairs of windows that end in the same word: one from MSA, one from Masri.

    Both halves of a pair sit in the same fold. A word gives at most ``cap`` pairs per
    fold, and a text gives each of its words once.

    ``pieces`` counts a word's pieces. Both contexts in a pair have the same number of
    pieces, because Masri words split into more of them than MSA words do. Without this,
    the shared word would sit at a later position in Masri windows, and its position alone
    would reveal the label.
    """
    rng = np.random.default_rng(seed)
    count = functools.cache(pieces)
    places = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
    texts = [t.split() for t in df.text]
    for i, (words, y, f) in enumerate(zip(texts, df.y, fold, strict=True)):
        seen = set()
        for at in range(context, len(words)):
            if words[at] not in seen:
                seen.add(words[at])
                size = sum(count(w) for w in words[at - context : at])
                places[int(f), words[at]][size][y].append((i, at))
    rows, pair = [], 0
    groups = df.group.to_numpy()
    for f, word in sorted(places):
        couples = []
        for _size, sides in sorted(places[f, word].items()):
            n = min(len(sides[0]), len(sides[1]))
            drawn = [[side[j] for j in rng.permutation(len(side))[:n]] for side in sides]
            couples += zip(*drawn, strict=True)
        for k in rng.permutation(len(couples))[:cap]:
            for y, (i, at) in enumerate(couples[k]):
                before = " ".join(texts[i][at - context : at])
                rows.append((before, word, y, f, groups[i], pair))
            pair += 1
    return pd.DataFrame(rows, columns=["context", "word", "y", "fold", "group", "pair"])


# --------------------------------------------------------------------------- #
# 2. The model's states.
# --------------------------------------------------------------------------- #
@dataclass
class Encoded:
    ids: torch.Tensor  # [windows, max_len], padded on the left
    mask: torch.Tensor  # True where there is a real piece
    n_word: np.ndarray  # pieces in the shared word
    fits: np.ndarray  # False where the window is too long


def encode_windows(tokenizer, windows: pd.DataFrame, max_len: int = 32) -> Encoded:
    """Pieces of each window, padded on the left so the shared word's last piece comes last."""
    n = len(windows)
    ids = torch.zeros(n, max_len, dtype=torch.long)
    mask = torch.zeros(n, max_len, dtype=torch.bool)
    n_word, fits = np.zeros(n, int), np.zeros(n, bool)
    for i, (before, word) in enumerate(zip(windows.context, windows.word, strict=True)):
        # The leading spaces make every word split as it does mid-sentence.
        word_ids = tokenizer.encode(" " + word, add_special_tokens=False)
        all_ids = tokenizer.encode(" " + before, add_special_tokens=False) + word_ids
        n_word[i], fits[i] = len(word_ids), len(all_ids) <= max_len
        if fits[i]:
            ids[i, -len(all_ids) :] = torch.tensor(all_ids)
            mask[i, -len(all_ids) :] = True
    return Encoded(ids, mask, n_word, fits)


@torch.no_grad()
def read_states(model, enc: Encoded, batch: int = 512) -> torch.Tensor:
    """The residual stream at the shared word's last piece: [layers + 1, windows, width].

    Layer 0 is the embeddings, layer k the output of block k, before the final LayerNorm.
    """
    body, device = model.transformer, next(model.parameters()).device
    n = len(enc.ids)
    states = torch.zeros(len(body.h) + 1, n, model.config.n_embd, dtype=torch.float16)
    caught: dict[int, torch.Tensor] = {}

    def keep(layer):
        def hook(_module, _inputs, output):
            caught[layer] = (output[0] if isinstance(output, tuple) else output)[:, -1]

        return hook

    hooks = [body.drop.register_forward_hook(keep(0))]
    hooks += [block.register_forward_hook(keep(k + 1)) for k, block in enumerate(body.h)]
    order = torch.argsort(enc.mask.sum(1), stable=True)  # similar lengths together
    try:
        for start in range(0, n, batch):
            rows = order[start : start + batch]
            longest = int(enc.mask[rows].sum(1).max())
            mask = enc.mask[rows][:, -longest:].to(device)
            positions = (mask.long().cumsum(1) - 1).clamp(min=0)  # real pieces count from 0
            body(
                enc.ids[rows][:, -longest:].to(device),
                attention_mask=mask.long(),
                position_ids=positions,
                use_cache=False,
            )
            for layer, value in caught.items():
                states[layer, rows] = value.to("cpu", torch.float16)
    finally:
        for hook in hooks:
            hook.remove()
    if not torch.isfinite(states).all():
        raise ValueError("some states do not fit in 16 bits")
    return states


def piece_counter(tokenizer):
    return lambda word: len(tokenizer.encode(" " + word, add_special_tokens=False))


@torch.no_grad()
def word_vectors(model, enc: Encoded) -> torch.Tensor:
    """The average embedding of the context's pieces, leaving out the shared word."""
    table = model.transformer.wte.weight.float().cpu()
    out = torch.zeros(len(enc.ids), table.shape[1], dtype=torch.float16)
    for i, n_word in enumerate(enc.n_word):
        if enc.fits[i]:
            out[i] = table[enc.ids[i][enc.mask[i]][:-n_word]].mean(0)
    return out


def load_mgpt(device: str, dtype=torch.float16):
    """mGPT 1.3B and its tokenizer, at a fixed revision.

    The revision is Hugging Face's own safetensors conversion of the published weights
    (40897bd). The original file is a pickle, which transformers won't open on torch < 2.6.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MGPT, revision=MGPT_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MGPT, revision=MGPT_REVISION, use_safetensors=True, dtype=dtype
    )
    return model.to(device).eval(), tokenizer


def random_twin(config, seed: int, device: str, dtype=torch.float16):
    """The same architecture with fresh random weights."""
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(config).to(device, dtype).eval()


# --------------------------------------------------------------------------- #
# 3. Probes.
# --------------------------------------------------------------------------- #
def auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(_weighted_aucs(np.asarray(scores), np.asarray(y), np.ones((1, len(y))))[0])


def fit_probe(x: torch.Tensor, y: torch.Tensor, cs) -> list:
    """StandardScaler + logistic regression, one probe per C, on whatever device x is on.

    The objective is scikit-learn's: C * total log loss + half the squared weights.
    """
    x = x.float()
    mean, std = x.mean(0), x.std(0, correction=0)
    std = torch.where(std > 1e-6, std, torch.ones_like(std))
    z, target = (x - mean) / std, y.to(x)
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)

    def solve(c):  # each C starts from the previous answer
        optimiser = torch.optim.LBFGS(
            [w, b],
            max_iter=300,
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def loss():
            optimiser.zero_grad()
            fit = F.binary_cross_entropy_with_logits(z @ w + b, target)
            total = fit + w.square().sum() / (2 * c * len(z))
            total.backward()
            return total

        optimiser.step(loss)
        weights, bias = w.detach().clone(), b.detach().clone()
        return lambda new: (((new.to(mean).float() - mean) / std) @ weights + bias).cpu()

    return [solve(c) for c in cs]


@dataclass
class Probed:
    scores: np.ndarray  # one held-out score per row, as a rank within its fold
    valid: np.ndarray  # per outer fold, the AUC on the fold used for choosing
    transfer: np.ndarray | None = None  # scores on another dataset
    transfer_valid: float = float("nan")


def _ranks(scores) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(scores) / len(scores)


def _nested(fit, score, y, fold, cs, other=None) -> Probed:
    """Outer folds test. The next fold picks C, then the probe is refitted without the test fold."""

    def pick(train, valid):
        aucs = [auc(y[valid], score(p, valid)) for p in fit(train, cs)]
        return cs[int(np.argmax(aucs))], max(aucs)

    scores, valids = np.zeros(len(y)), np.zeros(N_FOLDS)
    for test in range(N_FOLDS):
        choosing = (test + 1) % N_FOLDS
        c, valids[test] = pick((fold != test) & (fold != choosing), fold == choosing)
        scores[fold == test] = _ranks(score(fit(fold != test, [c])[0], fold == test))
    if other is None:
        return Probed(scores, valids)
    c, valid = pick(fold != 0, fold == 0)
    return Probed(scores, valids, score(fit(np.ones(len(y), bool), [c])[0], other), valid)


def probe_layer(x: torch.Tensor, y, fold, other: torch.Tensor | None = None, cs=PROBE_CS) -> Probed:
    """Probe one layer's states. ``other`` holds the same layer's states on another dataset."""
    labels = torch.tensor(y, device=x.device)

    def rows(which):
        return other if isinstance(which, torch.Tensor) else x[torch.as_tensor(which)]

    def fit(train, some_cs):
        train = torch.as_tensor(train, device=x.device)
        return fit_probe(x[train], labels[train], some_cs)

    return _nested(fit, lambda p, which: p(rows(which)).numpy(), y, fold, list(cs), other)


class _WordProbe:
    """Words and letter sequences (1 to 4 letters) of the context, TF-IDF weighted."""

    def __init__(self, texts, y, cs):
        from joblib import Parallel, delayed
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.views = [
            TfidfVectorizer(sublinear_tf=True, analyzer=str.split),
            TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(1, 4), min_df=3),
        ]
        x = self._join([v.fit_transform(texts) for v in self.views])
        self.models = Parallel(n_jobs=len(cs), prefer="threads")(
            delayed(LogisticRegression(max_iter=2000, C=c).fit)(x, y) for c in cs
        )

    @staticmethod
    def _join(parts):
        from scipy.sparse import hstack

        return hstack(parts).tocsr()

    def score(self, k, texts):
        return self.models[k].decision_function(
            self._join([v.transform(texts) for v in self.views])
        )


def probe_words(contexts, y, fold, other=None, cs=WORD_CS) -> Probed:
    """The no-model baseline: what do the three context words give away by themselves?"""
    texts = np.asarray(contexts, dtype=object)
    other = None if other is None else np.asarray(other, dtype=object)

    def fit(train, some_cs):
        probe = _WordProbe(texts[train], y[train], some_cs)
        return [(probe, k) for k in range(len(some_cs))]

    def score(fitted, which):
        probe, k = fitted
        return probe.score(k, which if which is other else texts[which])

    return _nested(fit, score, y, fold, list(cs), other)


def cached_words(name: str, contexts, y, fold, other, cache_dir: Path) -> Probed:
    """probe_words, kept on disk and reused only if the inputs and settings are the same."""
    contexts, other = list(contexts), None if other is None else list(other)
    key = _fingerprint(name, WORD_CS, contexts, other, y, fold)
    path = Path(cache_dir) / f"{name}.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["key"]) == key:
                return Probed(
                    saved["scores"], saved["valid"], None if other is None else saved["transfer"]
                )
    found = probe_words(contexts, y, fold, other)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{name}.partial.npz")
    np.savez_compressed(
        partial,
        key=key,
        scores=found.scores,
        valid=found.valid,
        transfer=np.zeros(0) if other is None else found.transfer,
    )
    partial.replace(path)
    return found


def choose_layer(scores: np.ndarray, valid: np.ndarray, fold: np.ndarray):
    """For each fold, the layer that did best on that fold's *validation* rows."""
    layers = valid.argmax(0)
    return scores[layers[fold], np.arange(len(fold))], layers


def flip_by_article(y: np.ndarray, group: np.ndarray, seed: int) -> np.ndarray:
    """Labels with nothing left to learn: a coin per article decides if all of its labels flip."""
    names, where = np.unique(group, return_inverse=True)
    return y ^ np.random.default_rng(seed).integers(0, 2, len(names))[where]


# --------------------------------------------------------------------------- #
# 4. Verdicts.
# --------------------------------------------------------------------------- #
@dataclass
class Gain:
    model: float
    baseline: float
    gain: float
    low: float
    high: float


def _redraw(models, baselines, y, group, n_boot: int, seed: int):
    """Both sides' AUCs, and the gain in each redraw of whole groups."""
    names, where = np.unique(group, return_inverse=True)

    def both(weights):
        return [
            np.mean([_weighted_aucs(s, y, weights) for s in side], 0)
            for side in (models, baselines)
        ]

    model, baseline = (float(v[0]) for v in both(np.ones((1, len(y)))))
    rng = np.random.default_rng(seed)
    drawn = []
    for start in range(0, n_boot, 50):  # small batches keep memory flat
        n = min(50, n_boot - start)
        w = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
        a, b = both(w[:, where].astype(float))
        drawn.append(a - b)
    return model, baseline, np.concatenate(drawn)


def gain(models, baselines, y, group, n_boot: int = 2_000, seed: int = 0) -> Gain:
    """Model AUC minus baseline AUC, with a 95% interval from redrawing whole groups.

    Each side is a list of score arrays whose AUCs are averaged (three random models, say).
    Probes are fitted once, not once per redraw.
    """
    model, baseline, drawn = _redraw(models, baselines, y, group, n_boot, seed)
    low, high = np.quantile(drawn, [0.025, 0.975])
    return Gain(model, baseline, model - baseline, float(low), float(high))


def gain_difference(first, second, n_boot: int = 2_000, seed: int = 0) -> Gain:
    """How much bigger the first gain is than the second, redrawing each dataset separately.

    Each argument is (models, baselines, y, group), as for ``gain``. In the result, ``model``
    is the first gain and ``baseline`` the second.
    """
    a_model, a_base, a = _redraw(*first, n_boot, seed)
    b_model, b_base, b = _redraw(*second, n_boot, seed + 1)
    low, high = np.quantile(a - b, [0.025, 0.975])
    ga, gb = a_model - a_base, b_model - b_base
    return Gain(ga, gb, ga - gb, float(low), float(high))


def difference_verdict(d: Gain, checks_pass: bool, limit: float = 0.05) -> str:
    """Rules fixed before the run; the first match applies."""
    if not checks_pass:
        return "can't tell"
    if d.low > 0 or d.high < 0:
        reaches = max(abs(d.low), abs(d.high)) >= limit
        return "they differ" if reaches else "they differ, but too little to matter"
    if -limit < d.low and d.high < limit:
        return "no meaningful difference"
    return "can't tell"


def verdict(g: Gain, checks: dict[str, float], limit: float = 0.05, most: float = 0.90) -> str:
    """Rules fixed before the run; the first match applies."""
    if g.baseline > most or not all(0.45 <= v <= 0.55 for v in checks.values()):
        return "can't tell"
    if g.low > 0:
        return "yes" if g.high >= limit else "yes, but too small to matter"
    if -limit < g.low and g.high < limit:
        return "no"
    return "can't tell"


# --------------------------------------------------------------------------- #
# 5. One model, every layer. Cached, because this is the slow part.
# --------------------------------------------------------------------------- #
@dataclass
class LayerScores:
    scores: np.ndarray  # [layers + 1, rows] held-out scores on the main data
    valid: np.ndarray  # [layers + 1, folds]
    transfer: np.ndarray  # [layers + 1, other rows]
    transfer_valid: np.ndarray  # [layers + 1]
    vectors: np.ndarray  # held-out scores from the word vectors
    vectors_transfer: np.ndarray
    shuffled: np.ndarray  # AUC with shuffled labels, one per shuffle

    def held_out(self, fold: np.ndarray):
        return choose_layer(self.scores, self.valid, fold)

    def on_other(self) -> np.ndarray:
        return self.transfer[int(self.transfer_valid.argmax())]


def _fingerprint(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.tobytes() if isinstance(part, np.ndarray) else repr(part).encode())
    return digest.hexdigest()


def score_layers(
    name: str,
    load,
    main: Encoded,
    y: np.ndarray,
    fold: np.ndarray,
    group: np.ndarray,
    other: Encoded | None,
    cache_dir: Path,
    shuffles: int = 0,
    device: str = "cuda",
) -> LayerScores:
    """Read every layer of one model, then probe each. ``load`` returns the model.

    The model leaves the GPU before any probe is fitted. Finished models are kept in
    ``cache_dir`` and reused only if the inputs and settings are the same.
    """
    only_main = other is None
    if only_main:
        other = Encoded(main.ids[:0], main.mask[:0], main.n_word[:0], main.fits[:0])
    key = _fingerprint(
        name, shuffles, PROBE_CS, main.ids.numpy(), main.mask.numpy(), other.ids.numpy(),
        other.mask.numpy(), y, fold, group,
    )  # fmt: skip
    path = Path(cache_dir) / f"{name}.npz"
    if path.exists():
        with np.load(path) as saved:
            if str(saved["key"]) == key:
                return LayerScores(**{k: saved[k] for k in saved.files if k != "key"})
    both = Encoded(
        torch.cat([main.ids, other.ids]),
        torch.cat([main.mask, other.mask]),
        np.concatenate([main.n_word, other.n_word]),
        np.concatenate([main.fits, other.fits]),
    )
    if not both.fits.all():
        raise ValueError("drop windows that are too long before scoring")
    model, n = load(), len(y)
    states, vectors = read_states(model, both), word_vectors(model, both)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    def probe(x, labels=y, transfer=not only_main):
        x = x.to(device)
        return probe_layer(x[:n], labels, fold, x[n:] if transfer else None)

    layers = []
    for x in states:
        layers.append(probe(x))
    valid = np.array([p.valid for p in layers])
    words = probe(vectors)
    shuffled = []
    for seed in range(shuffles):  # at the layer that looks best, where a leak would matter
        flipped = flip_by_article(y, group, seed)
        x = states[int(valid.mean(1).argmax())]
        shuffled.append(auc(flipped, probe(x, flipped, transfer=False).scores))
    result = LayerScores(
        scores=np.array([p.scores for p in layers]),
        valid=valid,
        transfer=np.array([] if only_main else [p.transfer for p in layers]),
        transfer_valid=np.array([p.transfer_valid for p in layers]),
        vectors=words.scores,
        vectors_transfer=np.array([]) if only_main else words.transfer,
        shuffled=np.array(shuffled),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{name}.partial.npz")
    np.savez_compressed(partial, key=key, **vars(result))
    partial.replace(path)
    return result


def cap_gpu(limit_gb: float) -> None:
    if torch.cuda.is_available():
        total = torch.cuda.mem_get_info()[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb * 2**30 / total))


def whole_text_auc(texts, y: np.ndarray, fold: np.ndarray) -> float:
    """How far the words of a whole text get, with no model: average AUC over the folds."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    texts, found = np.asarray(texts, dtype=object), []
    for test in range(N_FOLDS):
        probe = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, analyzer=str.split),
            LogisticRegression(max_iter=1000, C=3.0),
        ).fit(texts[fold != test], y[fold != test])
        found.append(auc(y[fold == test], probe.decision_function(texts[fold == test])))
    return float(np.mean(found))
