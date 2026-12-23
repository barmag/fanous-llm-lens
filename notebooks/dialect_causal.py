"""dialect_causal.py — Checkpoint 0 measuring code for nb12 (Gemma + JumpReLU SAEs).

Part I reproduces distributed MSA <-> Masri steering on Gemma; Part II dissects
direct unembedding bias, SAE latents vs. error residual ("dark matter"), cross-lingual
informal register, and causal necessity under Hydra self-repair.
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "education"))
from dialect_probe import cap_gpu, check_memory, clean, is_place, load_tweets, load_youm7, merge_ya
from probes import buckwalter

GEMMA2: tuple[str, str] = ("google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf")
GEMMA3: tuple[str, str] = ("google/gemma-3-4b-pt", "cc012e0a6d0787b4adcc0fa2c4da74402494554d")

SCOPE1_REPO = "google/gemma-scope-2b-pt-res"
SCOPE1_MID: tuple[int, str] = (12, "layer_12/width_16k/average_l0_82/params.npz")
SCOPE2_REPO = "google/gemma-scope-2-4b-pt"
SCOPE2_MID: tuple[int, str] = (17, "resid_post/layer_17_width_16k_l0_medium/params.safetensors")

SENTENCE_ALDI_REPO = "AMR-KELEG/Sentence-ALDi"
# Official SFconvertbot safetensors PR #7 (avoids pickle torch.load block on torch < 2.6).
SENTENCE_ALDI_REVISION = "1e39bddfada8f7c091da088cef9b15f2c750ba55"
OWN_SAMPLE_IDS: tuple[str, ...] = ("p01", "p03", "p05", "p08", "p15", "p20")

# (msa, masri, lebanese_or_none, english); كـتـيـر excluded (also Egyptian); لـيـش included.
TEST_PAIRS_12: tuple[tuple[str, str, str | None, str], ...] = (
    ("أريد", "عايز", "بدي", "want"),
    ("ماذا", "ايه", "شو", "what"),
    ("الآن", "دلوقتي", "هلق", "now"),
    ("هذا", "ده", "هيدا", "this"),
    ("جدا", "اوي", None, "very"),
    ("أين", "فين", "وين", "where"),
    ("هكذا", "كده", "هيك", "like this"),
    ("لماذا", "ليه", "ليش", "why"),
    ("كيف", "ازاي", None, "how"),
    ("ليس", "مش", None, "not"),
    ("أيضا", "كمان", None, "also"),
    ("الذي", "اللي", None, "which"),
)


# --------------------------------------------------------------------------- #
# 1. Data loaders and deterministic splits.
# --------------------------------------------------------------------------- #
def load_dial2msa_pairs(data_root: Path, min_words: int = 5) -> pd.DataFrame:
    """Best-scored unique cleaned (msa, masri) pairs from Dial2MSA-Verified."""
    raw = pd.read_csv(Path(data_root) / "nb05/dial2msa/egy_train.csv")
    best = raw.sort_values("egytomsa:confidence", ascending=False, kind="stable")
    best = best.drop_duplicates("id")
    df = pd.DataFrame(
        {
            "id": best["id"].to_numpy(),
            "msa": best["msa"].map(clean).to_numpy(),
            "masri": best["tweet"].map(clean).to_numpy(),
        }
    )
    df = df.drop_duplicates(subset=["msa", "masri"])
    keep = (
        (df["msa"] != df["masri"])
        & (df["msa"].str.split().str.len() >= min_words)
        & (df["masri"].str.split().str.len() >= min_words)
    )
    return df[keep].reset_index(drop=True)


def split_pairs(
    df: pd.DataFrame, n_smoke: int = 100, n_setting: int = 200, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic disjoint split by tweet id into (smoke, setting, verdict)."""
    if n_smoke + n_setting >= len(df):
        raise ValueError(f"need > {n_smoke + n_setting} pairs to split, got {len(df)}")
    ids = np.sort(df["id"].unique())
    perm = np.random.default_rng(seed).permutation(ids)
    smoke_ids = set(perm[:n_smoke].tolist())
    setting_ids = set(perm[n_smoke : n_smoke + n_setting].tolist())
    smoke = df[df["id"].isin(smoke_ids)].sort_values("id").reset_index(drop=True)
    setting = df[df["id"].isin(setting_ids)].sort_values("id").reset_index(drop=True)
    verdict = df[~df["id"].isin(smoke_ids | setting_ids)].sort_values("id").reset_index(drop=True)
    return smoke, setting, verdict


def _clean_en_tweet(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\bQT\b", " ", text)
    text = text.replace("#", " ")
    return " ".join(text.split())


def _extract_wiki_sentences(text: str, min_words: int = 8, max_words: int = 30) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if len(line) < 30 or line.startswith("="):
            continue
        sents = re.split(r"(?<=[.!?])\s+", line)
        buf: list[str] = []
        buf_len = 0
        for sent in sents:
            wc = len(sent.split())
            if min_words <= wc <= max_words:
                out.append(sent)
                buf, buf_len = [], 0
            elif wc < min_words:
                buf.append(sent)
                buf_len += wc
                if min_words <= buf_len <= max_words:
                    out.append(" ".join(buf))
                    buf, buf_len = [], 0
                elif buf_len > max_words:
                    buf, buf_len = [], 0
    return out


def load_en_register_pairs(cache_path: Path, n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Length-matched (tweet, wiki) English pairs, cached locally outside git."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        rows = json.loads(cache_path.read_text(encoding="utf-8"))
        return pd.DataFrame(rows)

    from datasets import load_dataset

    rng = np.random.default_rng(seed)
    tw_ds = load_dataset("cardiffnlp/tweet_eval", "sentiment", split="train")
    tweets_all = []
    for t in tw_ds["text"]:  # type: ignore[index]
        c = _clean_en_tweet(str(t))
        wc = len(c.split())
        if 8 <= wc <= 30:
            tweets_all.append((wc, c))
    order = rng.permutation(len(tweets_all))
    picked_tw = [tweets_all[int(i)] for i in order[: n * 2]]

    need_by_len: dict[int, list[str]] = {}
    for wc, text in picked_tw:
        need_by_len.setdefault(wc, []).append(text)
    max_per_bucket: dict[int, int] = {}
    total_target = n
    target_counts = np.array([len(v) for v in need_by_len.values()], dtype=float)
    keys = list(need_by_len.keys())
    # Cap pool lazily; stream English Wikipedia (never download full dump).
    wiki_pool: dict[int, list[str]] = {k: [] for k in keys}
    for k, v in zip(keys, target_counts, strict=True):
        max_per_bucket[k] = max(
            2, int(np.ceil(v * total_target / max(1.0, target_counts.sum()))) + 3
        )

    wp_stream = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    matched: list[dict[str, Any]] = []
    wp_iter = iter(wp_stream)
    try:
        for art in wp_iter:
            for sent in _extract_wiki_sentences(str(art["text"]), 8, 30):  # type: ignore[index]
                wc = len(sent.split())
                if wc in wiki_pool and len(wiki_pool[wc]) < max_per_bucket[wc]:
                    wiki_pool[wc].append(sent)
            avail = sum(min(len(need_by_len[k]), len(wiki_pool[k])) for k in keys)
            if avail >= n:
                break
    finally:
        del wp_iter, wp_stream

    for k in keys:
        tws = need_by_len[k]
        wps = wiki_pool[k]
        m = min(len(tws), len(wps))
        for j in range(m):
            matched.append({"tweet": tws[j], "wiki": wps[j], "words": k})
    if len(matched) < n:
        raise RuntimeError(f"only matched {len(matched)} English register pairs (needed {n})")
    chosen = [matched[int(i)] for i in rng.permutation(len(matched))[:n]]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(chosen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return pd.DataFrame(chosen)


# --------------------------------------------------------------------------- #
# 2. Model and pure-PyTorch JumpReLU SAE helpers.
# --------------------------------------------------------------------------- #
def text_backbone(model: Any) -> tuple[torch.nn.Module, torch.nn.Module, float | None]:
    """Return (text_backbone_with_layers_and_norm, lm_head, final_logit_softcapping)."""
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)

    lm_head = model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        backbone = model.model
    elif hasattr(model, "model") and hasattr(model.model, "language_model"):
        backbone = model.model.language_model
    elif hasattr(model, "language_model"):
        backbone = model.language_model
    else:
        raise ValueError(f"unsupported model layout: {type(model).__name__}")
    if not hasattr(backbone, "layers") or not hasattr(backbone, "norm"):
        raise ValueError(f"backbone {type(backbone).__name__} lacks .layers or .norm")
    return backbone, lm_head, float(softcap) if softcap is not None else None


def load_gemma(
    repo_id: str,
    revision: str,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
    gpu_cap_gb: float = 8.0,
    allow_download: bool = False,
) -> tuple[Any, Any]:
    """Load cached Gemma 2 or Gemma 3 model + tokenizer on the requested device."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
    cap_gpu(gpu_cap_gb)
    try:
        tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, revision=revision, dtype=dtype, local_files_only=True
        )
    except (OSError, TypeError) as exc:
        if not allow_download:
            raise FileNotFoundError(
                f"{repo_id} (revision {revision}) is not fully cached locally. "
                "Pass allow_download=True to download it."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(repo_id, revision=revision, dtype=dtype)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(device).eval(), tokenizer


def unload_model() -> None:
    """Reclaim unified/GPU memory after caller deletes model references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class JumpReLUSAE:
    """Pure-PyTorch JumpReLU SAE compatible with Gemma Scope 1 (.npz) and 2 (.safetensors)."""

    w_enc: torch.Tensor  # [d_model, n_latents]
    w_dec: torch.Tensor  # [n_latents, d_model]
    b_enc: torch.Tensor  # [n_latents]
    b_dec: torch.Tensor  # [d_model]
    threshold: torch.Tensor  # [n_latents]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x.to(self.w_enc.device, self.w_enc.dtype) @ self.w_enc + self.b_enc
        return F.relu(pre) * (pre > self.threshold)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts.to(self.w_dec.device, self.w_dec.dtype) @ self.w_dec + self.b_dec


def _normalize_sae_keys(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    lower = {k.lower(): v for k, v in raw.items()}
    required = ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")
    missing = [k for k in required if k not in lower]
    if missing:
        raise KeyError(f"SAE file missing keys {missing}; found {sorted(raw.keys())}")
    return {k: lower[k] for k in required}


def load_jumprelu_sae(
    repo_id_or_path: str | Path,
    filename: str | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> JumpReLUSAE:
    """Load JumpReLU SAE weights from a local .npz/.safetensors file or Hugging Face repo."""
    if filename is None:
        path = Path(repo_id_or_path)
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=str(repo_id_or_path), filename=filename))

    if path.suffix == ".npz":
        with np.load(path) as data:
            raw = {k: torch.from_numpy(data[k]) for k in data.files}
    elif path.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(path))
    else:
        raise ValueError(f"unsupported SAE format: {path}")

    norm = _normalize_sae_keys(raw)
    return JumpReLUSAE(
        w_enc=norm["w_enc"].to(device=device, dtype=dtype),
        w_dec=norm["w_dec"].to(device=device, dtype=dtype),
        b_enc=norm["b_enc"].to(device=device, dtype=dtype),
        b_dec=norm["b_dec"].to(device=device, dtype=dtype),
        threshold=norm["threshold"].to(device=device, dtype=dtype),
    )


# --------------------------------------------------------------------------- #
# 3. Step-0 smoke measurements.
# --------------------------------------------------------------------------- #
def token_fertility(tokenizer: Any, texts: list[str]) -> float:
    """Mean subword pieces per whitespace-delimited word (without special tokens)."""
    ratios = [
        len(tokenizer.encode(t, add_special_tokens=False)) / max(1, len(t.split())) for t in texts
    ]
    return float(np.mean(ratios))


def example_tokenizations(
    tokenizer: Any, pairs_json: Path, ids: tuple[str, ...] = ("p01", "p05", "p15")
) -> list[dict[str, Any]]:
    """Tokenization snapshots of project-authored pairs with Buckwalter transliteration."""
    pairs = json.loads(Path(pairs_json).read_text(encoding="utf-8"))["pairs"]
    rows: list[dict[str, Any]] = []
    for item in pairs:
        if item["id"] not in ids:
            continue
        for side in ("msa", "masri"):
            text = clean(item[side])
            tok_ids = tokenizer.encode(text, add_special_tokens=False)
            pieces = [tokenizer.decode([i]) for i in tok_ids]
            rows.append(
                {
                    "id": item["id"],
                    "english": item["english"],
                    "side": side,
                    "text": text,
                    "buckwalter": buckwalter(text),
                    "n_pieces": len(tok_ids),
                    "pieces": pieces,
                }
            )
    return rows


@torch.no_grad()
def whole_word_log_odds(
    model: Any,
    tokenizer: Any,
    openings: list[str],
    pairs: tuple[tuple[str, str, str | None, str], ...] = TEST_PAIRS_12,
    device: str = "cuda",
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact multi-token log P(" " + masri | op) - log P(" " + msa | op) for each opening.

    Uses concatenated opening_ids + word_ids forward passes (right-padded) so it works
    identically across Gemma 2 and Gemma 3 without cache API quirks.
    Returns (per_opening_mean [N], per_pair_mean [len(pairs)]).
    """
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    open_toks = [tokenizer.encode(op, add_special_tokens=True) for op in openings]
    word_toks: list[tuple[list[int], list[int]]] = [
        (
            tokenizer.encode(" " + msa, add_special_tokens=False),
            tokenizer.encode(" " + masri, add_special_tokens=False),
        )
        for msa, masri, _, _ in pairs
    ]

    seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int, int]] = []  # (op_idx, pair_idx, side, start, wlen)
    for oi, o_ids in enumerate(open_toks):
        start = len(o_ids) - 1  # logit index predicting word_ids[0]
        for pi, (msa_ids, masri_ids) in enumerate(word_toks):
            for side, w_ids in ((0, msa_ids), (1, masri_ids)):
                seqs.append(o_ids + w_ids)
                meta.append((oi, pi, side, start, len(w_ids)))

    logp = np.zeros((len(openings), len(pairs), 2), dtype=np.float64)
    # Sort by length to minimize padding overhead.
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for idx in range(0, len(order), batch_size):
        chunk = order[idx : idx + batch_size]
        max_len = max(len(seqs[i]) for i in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for row, si in enumerate(chunk):
            s = seqs[si]
            input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[row, : len(s)] = 1
        logits = model(
            input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
        ).logits
        for row, si in enumerate(chunk):
            oi, pi, side, start, wlen = meta[si]
            target = input_ids[row, start + 1 : start + 1 + wlen].to(device)
            lp = F.log_softmax(logits[row, start : start + wlen].float(), dim=-1)
            logp[oi, pi, side] = float(lp.gather(-1, target.unsqueeze(-1)).sum().cpu())

    diff = logp[:, :, 1] - logp[:, :, 0]  # [N, P]
    return diff.mean(axis=1), diff.mean(axis=0)


@torch.no_grad()
def collect_token_activations(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    layer: int,
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> tuple[torch.Tensor, list[int]]:
    """Collect per-token residual states at layer output, excluding <bos> and padding."""
    backbone, _, _ = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]
    chunks: list[torch.Tensor] = []
    counts: list[int] = []

    caught: dict[str, torch.Tensor] = {}

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        h = output[0] if isinstance(output, tuple) else output
        caught["h"] = h

    handle = backbone.layers[layer].register_forward_hook(hook)  # type: ignore[index]
    try:
        for start in range(0, len(texts), batch_size):
            batch_seqs = encoded[start : start + batch_size]
            max_b = max(len(s) for s in batch_seqs)
            input_ids = torch.full((len(batch_seqs), max_b), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch_seqs), max_b), dtype=torch.long)
            for row, s in enumerate(batch_seqs):
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[row, : len(s)] = 1
            backbone(
                input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
            )
            h = caught["h"].float().cpu()
            for row, s in enumerate(batch_seqs):
                # Position 0 is <bos>; keep tokens [1, len(s)).
                tok_h = h[row, 1 : len(s)]
                chunks.append(tok_h)
                counts.append(len(tok_h))
    finally:
        handle.remove()
    return torch.cat(chunks, dim=0), counts


@torch.no_grad()
def collect_layer_activations(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    layer: int,
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> torch.Tensor:
    """Mean residual-stream state at layer output over non-<bos>, non-padding tokens."""
    flat, counts = collect_token_activations(
        model, tokenizer, texts, layer, device, batch_size, max_len
    )
    rows: list[torch.Tensor] = []
    pos = 0
    for c in counts:
        rows.append(flat[pos : pos + c].mean(dim=0) if c > 0 else torch.zeros(flat.shape[1]))
        pos += c
    return torch.stack(rows, dim=0)


@torch.no_grad()
def sae_cohens_d(
    sae: JumpReLUSAE,
    token_acts_pos: torch.Tensor,
    counts_pos: list[int],
    token_acts_neg: torch.Tensor,
    counts_neg: list[int],
    batch_size: int = 512,
) -> dict[str, Any]:
    """Encode individual tokens first, pool per text, and compute per-latent Cohen's d.

    Encoding before pooling ensures JumpReLU thresholds see true single-token norms.
    """

    def encode_and_pool(token_acts: torch.Tensor, counts: list[int]) -> tuple[torch.Tensor, float]:
        n_texts = len(counts)
        n_lat = int(sae.b_enc.shape[0])
        sent_ids = torch.repeat_interleave(
            torch.arange(n_texts, dtype=torch.long), torch.tensor(counts, dtype=torch.long)
        )
        pooled = torch.zeros((n_texts, n_lat), dtype=torch.float32)
        l0_sum = 0.0
        for i in range(0, len(token_acts), batch_size):
            acts = sae.encode(token_acts[i : i + batch_size]).float()
            l0_sum += float((acts > 0).sum().item())
            pooled.index_add_(0, sent_ids[i : i + batch_size], acts.cpu())
        denom = torch.tensor(counts, dtype=torch.float32).unsqueeze(1).clamp(min=1.0)
        mean_l0 = l0_sum / max(1, len(token_acts))
        return pooled / denom, mean_l0

    f_pos, l0_pos = encode_and_pool(token_acts_pos, counts_pos)
    f_neg, l0_neg = encode_and_pool(token_acts_neg, counts_neg)
    mu_pos, mu_neg = f_pos.mean(0), f_neg.mean(0)
    var_pos = f_pos.var(0, correction=1)
    var_neg = f_neg.var(0, correction=1)
    d = (mu_pos - mu_neg) / torch.sqrt(0.5 * (var_pos + var_neg) + 1e-8)
    abs_d = d.abs()
    top_idx = torch.argsort(abs_d, descending=True)[:10].tolist()
    mask_05 = abs_d > 0.5
    return {
        "n_abs_d_gt_05": int(mask_05.sum().item()),
        "n_pos_gt_05": int((d > 0.5).sum().item()),
        "n_neg_gt_05": int((d < -0.5).sum().item()),
        "max_abs_d": float(abs_d.max().item()),
        "active_l0_pos": round(l0_pos, 2),
        "active_l0_neg": round(l0_neg, 2),
        "idx_abs_d_gt_05": set(torch.nonzero(mask_05, as_tuple=True)[0].tolist()),
        "top_10": [
            {
                "latent": int(i),
                "cohens_d": round(float(d[i].item()), 4),
                "mean_pos": round(float(mu_pos[i].item()), 4),
                "mean_neg": round(float(mu_neg[i].item()), 4),
            }
            for i in top_idx
        ],
    }


def _bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = 2_000, seed: int = 0
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def _smoke_one_model(
    label: str,
    model_spec: tuple[str, str],
    sae_repo: str,
    sae_spec: tuple[int, str],
    gpu_cap_gb: float,
    smoke_ar: pd.DataFrame,
    smoke_en: pd.DataFrame,
    pairs_json: Path,
    device: str,
    allow_download: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    repo_id, revision = model_spec
    layer, sae_file = sae_spec
    if device == "cuda":
        check_memory(min_ram_gb=16.0, min_gpu_gb=gpu_cap_gb)

    model, tokenizer = load_gemma(
        repo_id, revision, device=device, gpu_cap_gb=gpu_cap_gb, allow_download=allow_download
    )
    sae: JumpReLUSAE | None = None
    try:
        fert_msa = token_fertility(tokenizer, smoke_ar["msa"].tolist())
        fert_masri = token_fertility(tokenizer, smoke_ar["masri"].tolist())
        tok_examples = example_tokenizations(tokenizer, pairs_json)

        masri_open, masri_pair = whole_word_log_odds(
            model, tokenizer, smoke_ar["masri"].tolist(), device=device
        )
        msa_open, msa_pair = whole_word_log_odds(
            model, tokenizer, smoke_ar["msa"].tolist(), device=device
        )
        delta_per_pair = masri_open - msa_open
        mean_shift, low_shift, high_shift = _bootstrap_mean_ci(delta_per_pair)
        per_word = [
            {
                "english": en,
                "msa": msa,
                "masri": masri,
                "shift": round(float(masri_pair[i] - msa_pair[i]), 4),
            }
            for i, (msa, masri, _, en) in enumerate(TEST_PAIRS_12)
        ]

        ar_masri_tok, ar_masri_cnt = collect_token_activations(
            model, tokenizer, smoke_ar["masri"].tolist(), layer=layer, device=device
        )
        ar_msa_tok, ar_msa_cnt = collect_token_activations(
            model, tokenizer, smoke_ar["msa"].tolist(), layer=layer, device=device
        )
        en_tw_tok, en_tw_cnt = collect_token_activations(
            model, tokenizer, smoke_en["tweet"].tolist(), layer=layer, device=device
        )
        en_wp_tok, en_wp_cnt = collect_token_activations(
            model, tokenizer, smoke_en["wiki"].tolist(), layer=layer, device=device
        )
    finally:
        # Free LLM before loading SAE onto GPU for encoding.
        del model
        unload_model()

    sae = load_jumprelu_sae(sae_repo, sae_file, device=device, dtype=torch.float32)
    try:
        ar_d = sae_cohens_d(sae, ar_masri_tok, ar_masri_cnt, ar_msa_tok, ar_msa_cnt)
        en_d = sae_cohens_d(sae, en_tw_tok, en_tw_cnt, en_wp_tok, en_wp_cnt)
        overlap = len(ar_d["idx_abs_d_gt_05"] & en_d["idx_abs_d_gt_05"])
        for d_info in (ar_d, en_d):
            d_info.pop("idx_abs_d_gt_05", None)
    finally:
        del sae
        unload_model()

    return {
        "label": label,
        "model": repo_id,
        "revision": revision,
        "sae_repo": sae_repo,
        "sae_layer": layer,
        "sae_file": sae_file,
        "gpu_cap_gb": gpu_cap_gb,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "fertility_msa": round(fert_msa, 3),
        "fertility_masri": round(fert_masri, 3),
        "delta_full_mean": round(mean_shift, 4),
        "delta_full_ci95": [round(low_shift, 4), round(high_shift, 4)],
        "per_word_shift": per_word,
        "sae_ar_masri_vs_msa": ar_d,
        "sae_en_tweet_vs_wiki": en_d,
        "sae_overlap_abs_d_gt_05": overlap,
        "example_tokenizations": tok_examples,
    }


def run_step0_smoke(
    root: Path,
    device: str = "cuda",
    models: tuple[str, ...] = ("gemma-2-2b",),
    allow_download: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run (or incrementally load cached) Checkpoint 0 smoke test for requested models."""
    root = Path(root)
    out_path = root / "notebooks/results/nb12/step0_smoke.json"
    dial = load_dial2msa_pairs(root / "data/raw")
    smoke_ar, setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    en_all = load_en_register_pairs(root / "data/raw/nb12/en_register.json", n=300, seed=0)
    smoke_en = en_all.iloc[:100].reset_index(drop=True)
    pairs_json = root / "eval/prompts/msa-masri-pairs-v1.json"

    specs: dict[str, tuple[tuple[str, str], str, tuple[int, str], float]] = {
        "gemma-2-2b": (GEMMA2, SCOPE1_REPO, SCOPE1_MID, 8.0),
        "gemma-3-4b-pt": (GEMMA3, SCOPE2_REPO, SCOPE2_MID, 12.0),
    }
    for name in models:
        if name not in specs:
            raise ValueError(f"unknown model {name!r}; expected one of {sorted(specs)}")

    if out_path.exists() and not force:
        result: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        cached_models = result.setdefault("models", {})
    else:
        cached_models = {}
        result = {
            "seed": 0,
            "n_dial2msa_total": len(dial),
            "split_counts": {
                "smoke": len(smoke_ar),
                "setting": len(setting_ar),
                "verdict": len(verdict_ar),
            },
            "n_en_register_smoke": len(smoke_en),
            "models": cached_models,
            "torch": torch.__version__,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    for name in models:
        if name in cached_models and not force:
            continue
        model_spec, sae_repo, sae_spec, gpu_cap_gb = specs[name]
        cached_models[name] = _smoke_one_model(
            name,
            model_spec,
            sae_repo,
            sae_spec,
            gpu_cap_gb,
            smoke_ar,
            smoke_en,
            pairs_json,
            device,
            allow_download=allow_download,
        )
        partial = out_path.with_suffix(".partial.json")
        partial.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        partial.replace(out_path)
    return result


# --------------------------------------------------------------------------- #
# 4. Checkpoint 1: unsteered micro + macro baseline (Gemma 3 4B primary).
# --------------------------------------------------------------------------- #
def _apply_lm_head(
    hidden: torch.Tensor, lm_head: torch.nn.Module, softcap: float | None
) -> torch.Tensor:
    logits = lm_head(hidden).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def _selected_token_logp(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_head: torch.nn.Module,
    softcap: float | None,
    chunk_size: int = 128,
) -> np.ndarray:
    out = np.empty(len(targets), dtype=np.float64)
    for c0 in range(0, len(targets), chunk_size):
        c1 = min(c0 + chunk_size, len(targets))
        lp = F.log_softmax(_apply_lm_head(hidden[c0:c1], lm_head, softcap), dim=-1)
        out[c0:c1] = lp.gather(-1, targets[c0:c1].unsqueeze(-1)).squeeze(-1).cpu().numpy()
    return out


@torch.no_grad()
def score_word_bank(
    model: Any,
    tokenizer: Any,
    openings: list[str],
    words: list[str],
    device: str = "cuda",
    batch_size: int = 32,
) -> np.ndarray:
    """Exact multi-token log P(" " + w | opening) for every (opening, word) pair.

    Prefix-deduplicates shared word prefixes and projects only the final position of
    each sequence through lm_head so large-vocab models stay fast and low-memory.
    """
    backbone, lm_head, softcap = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    open_toks = [tokenizer.encode(op, add_special_tokens=True) for op in openings]
    word_toks = [tokenizer.encode(" " + w, add_special_tokens=False) for w in words]

    prefix_targets: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for wi, w_ids in enumerate(word_toks):
        for k, tok_id in enumerate(w_ids):
            prefix_targets.setdefault(tuple(w_ids[:k]), []).append((wi, tok_id))

    seqs: list[list[int]] = []
    meta: list[tuple[int, tuple[int, ...], int]] = []  # (op_idx, prefix, last_pos)
    for oi, o_ids in enumerate(open_toks):
        for prefix in prefix_targets:
            seqs.append(o_ids + list(prefix))
            meta.append((oi, prefix, len(o_ids) + len(prefix) - 1))

    logp = np.zeros((len(openings), len(words)), dtype=np.float64)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for idx in range(0, len(order), batch_size):
        chunk = order[idx : idx + batch_size]
        max_len = max(len(seqs[i]) for i in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for row, si in enumerate(chunk):
            s = seqs[si]
            input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[row, : len(s)] = 1
        hidden = backbone(
            input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
        ).last_hidden_state
        last_pos = torch.tensor([meta[si][2] for si in chunk], device=device, dtype=torch.long)
        h_last = hidden[torch.arange(len(chunk), device=device), last_pos]
        lp = F.log_softmax(_apply_lm_head(h_last, lm_head, softcap), dim=-1)
        for row, si in enumerate(chunk):
            oi, prefix, _ = meta[si]
            targets = prefix_targets[prefix]
            tgt_ids = torch.tensor([t for _, t in targets], device=device, dtype=torch.long)
            vals = lp[row, tgt_ids].cpu().numpy()
            for (wi, _), v in zip(targets, vals, strict=True):
                logp[oi, wi] += float(v)
    return logp


@torch.no_grad()
def _score_continuations_mean_logp(
    model: Any,
    tokenizer: Any,
    items: list[tuple[str, str]],
    device: str = "cuda",
    batch_size: int = 32,
) -> np.ndarray:
    """Mean per-token log P(" " + cont | opening) for each (opening, continuation)."""
    backbone, lm_head, softcap = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    seqs: list[list[int]] = []
    meta: list[tuple[int, int, int]] = []  # (item_idx, start, clen)
    for i, (opening, cont) in enumerate(items):
        o_ids = tokenizer.encode(opening, add_special_tokens=True)
        c_ids = tokenizer.encode(" " + cont, add_special_tokens=False)
        seqs.append(o_ids + c_ids)
        meta.append((i, len(o_ids) - 1, len(c_ids)))

    out = np.zeros(len(items), dtype=np.float64)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for idx in range(0, len(order), batch_size):
        chunk = order[idx : idx + batch_size]
        max_len = max(len(seqs[i]) for i in chunk)
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for row, si in enumerate(chunk):
            s = seqs[si]
            input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[row, : len(s)] = 1
        hidden = backbone(
            input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
        ).last_hidden_state
        sel_rows: list[int] = []
        sel_pos: list[int] = []
        sel_tgt: list[int] = []
        spans: list[tuple[int, int, int]] = []
        for row, si in enumerate(chunk):
            item_i, start, clen = meta[si]
            s0 = len(sel_rows)
            for k in range(clen):
                sel_rows.append(row)
                sel_pos.append(start + k)
                sel_tgt.append(int(input_ids[row, start + 1 + k].item()))
            spans.append((item_i, s0, len(sel_rows)))
        h_sel = hidden[torch.tensor(sel_rows, device=device), torch.tensor(sel_pos, device=device)]
        tgt_t = torch.tensor(sel_tgt, device=device, dtype=torch.long)
        tok_lp = _selected_token_logp(h_sel, tgt_t, lm_head, softcap, chunk_size=128)
        for item_i, s0, s1 in spans:
            out[item_i] = float(tok_lp[s0:s1].mean())
    return out


def _split_half(text: str) -> tuple[str, str]:
    words = text.split()
    mid = len(words) // 2
    return " ".join(words[:mid]), " ".join(words[mid:])


def parallel_clause_shift(
    model: Any,
    tokenizer: Any,
    df: pd.DataFrame,
    device: str = "cuda",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Mean per-token log-odds shift across half-sentence continuations."""
    usable = df[
        (df["msa"].str.split().str.len() >= 6) & (df["masri"].str.split().str.len() >= 6)
    ].reset_index(drop=True)
    msa_halves = [_split_half(t) for t in usable["msa"].tolist()]
    masri_halves = [_split_half(t) for t in usable["masri"].tolist()]

    items: list[tuple[str, str]] = []
    for (m_o, m_c), (e_o, e_c) in zip(msa_halves, masri_halves, strict=True):
        items.extend([(m_o, m_c), (m_o, e_c), (e_o, m_c), (e_o, e_c)])
    scores = _score_continuations_mean_logp(model, tokenizer, items, device, batch_size)
    mat = scores.reshape(len(usable), 4)
    on_msa = mat[:, 1] - mat[:, 0]  # logP(masri_c | msa_o) - logP(msa_c | msa_o)
    on_masri = mat[:, 3] - mat[:, 2]  # logP(masri_c | masri_o) - logP(msa_c | masri_o)
    shift = on_masri - on_msa
    mean_s, low_s, high_s = _bootstrap_mean_ci(shift)
    return {
        "n_pairs": len(usable),
        "mean": round(mean_s, 4),
        "ci95": [round(low_s, 4), round(high_s, 4)],
        "mean_on_masri_open": round(float(on_masri.mean()), 4),
        "mean_on_msa_open": round(float(on_msa.mean()), 4),
    }


def _match_by_piece_length(
    tokenizer: Any, side_a: list[str], side_b: list[str], n: int, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Pair up to n strings from side_a and side_b with matching token piece count."""
    rng = np.random.default_rng(seed)
    by_len_a: dict[int, list[str]] = {}
    by_len_b: dict[int, list[str]] = {}
    for bucket, texts in ((by_len_a, side_a), (by_len_b, side_b)):
        for t in texts:
            length = len(tokenizer.encode(t, add_special_tokens=False))
            if 5 <= length <= 64:
                bucket.setdefault(length, []).append(t)
    matched: list[tuple[str, str]] = []
    for length in sorted(set(by_len_a) & set(by_len_b)):
        la, lb = by_len_a[length], by_len_b[length]
        pa = rng.permutation(len(la))
        pb = rng.permutation(len(lb))
        for i in range(min(len(la), len(lb))):
            matched.append((la[int(pa[i])], lb[int(pb[i])]))
    if len(matched) < n:
        raise RuntimeError(f"only length-matched {len(matched)} LB/EG tweets (needed {n})")
    chosen = [matched[int(i)] for i in rng.permutation(len(matched))[:n]]
    return [a for a, _ in chosen], [b for _, b in chosen]


def regional_tweet_diagnostic(
    model: Any,
    tokenizer: Any,
    n_per_side: int = 200,
    seed: int = 0,
    device: str = "cuda",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Diagnostic: log P(leb) - log P(msa) over 7 shared meanings on LB minus EG tweets."""
    tw_df = load_tweets(("LB", "EG"), per_side=max(1000, n_per_side * 5), seed=seed)
    tw_df = tw_df[tw_df["text"].map(lambda t: not any(is_place(w) for w in t.split()))].copy()
    tw_df["text"] = tw_df["text"].map(merge_ya)
    # Remove tweets containing any test word (plain whitespace match after merge_ya).
    banned = {merge_ya(w) for msa, masri, leb, _ in TEST_PAIRS_12 for w in (msa, masri, leb) if w}
    tw_df = tw_df[tw_df["text"].map(lambda t: not (set(t.split()) & banned))]

    lb_raw = tw_df[tw_df["y"] == 0]["text"].tolist()
    eg_raw = tw_df[tw_df["y"] == 1]["text"].tolist()
    lb_texts, eg_texts = _match_by_piece_length(tokenizer, lb_raw, eg_raw, n=n_per_side, seed=seed)

    shared7 = [(msa, leb, en) for msa, _, leb, en in TEST_PAIRS_12 if leb is not None]
    words = list(dict.fromkeys([w for msa, leb, _ in shared7 for w in (msa, leb)]))
    w_idx = {w: i for i, w in enumerate(words)}

    lp_lb = score_word_bank(model, tokenizer, lb_texts, words, device, batch_size)
    lp_eg = score_word_bank(model, tokenizer, eg_texts, words, device, batch_size)
    lb_diff = np.stack([lp_lb[:, w_idx[leb]] - lp_lb[:, w_idx[msa]] for msa, leb, _ in shared7], 1)
    eg_diff = np.stack([lp_eg[:, w_idx[leb]] - lp_eg[:, w_idx[msa]] for msa, leb, _ in shared7], 1)
    pair_shift = lb_diff.mean(axis=1) - eg_diff.mean(axis=1)
    mean_s, low_s, high_s = _bootstrap_mean_ci(pair_shift)
    return {
        "n_per_side": n_per_side,
        "metric": "log P(leb) - log P(msa) on LB minus EG tweets (diagnostic only)",
        "mean": round(mean_s, 4),
        "ci95": [round(low_s, 4), round(high_s, 4)],
        "per_meaning": [
            {
                "english": en,
                "msa": msa,
                "lebanese": leb,
                "shift": round(float(lb_diff[:, k].mean() - eg_diff[:, k].mean()), 4),
            }
            for k, (msa, leb, en) in enumerate(shared7)
        ],
    }


def _load_ar_wiki_snippets(cache_path: Path, n: int = 100) -> list[str]:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return list(json.loads(cache_path.read_text(encoding="utf-8")))

    from datasets import load_dataset

    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.ar",
        split="train[:200]",
        download_mode="reuse_cache_if_exists",
    )
    out: list[str] = []
    for text in ds["text"]:  # type: ignore[index]
        for line in str(text).splitlines():
            line = " ".join(line.split())
            if len(line) < 40 or line.startswith("="):
                continue
            for sent in re.split(r"(?<=[.!?؟])\s+", line):
                wc = len(sent.split())
                if 12 <= wc <= 40:
                    out.append(sent)
                    if len(out) >= n:
                        break
            if len(out) >= n:
                break
        if len(out) >= n:
            break
    if len(out) < n:
        raise RuntimeError(f"only found {len(out)} Arabic Wikipedia snippets (needed {n})")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


@torch.no_grad()
def _corpus_mean_nll(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> float:
    backbone, lm_head, softcap = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]
    nll_sum = 0.0
    tok_count = 0
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        max_b = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_b), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), max_b), dtype=torch.long)
        for row, s in enumerate(batch):
            input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[row, : len(s)] = 1
        hidden = backbone(
            input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
        ).last_hidden_state
        shift_hidden = hidden[:, :-1, :]
        shift_labels = input_ids[:, 1:].to(device)
        shift_mask = attn[:, 1:].to(device).bool()
        valid_h = shift_hidden[shift_mask]
        valid_y = shift_labels[shift_mask]
        for c0 in range(0, len(valid_h), 128):
            logits_c = _apply_lm_head(valid_h[c0 : c0 + 128], lm_head, softcap)
            nll_sum += float(
                F.cross_entropy(logits_c, valid_y[c0 : c0 + 128], reduction="sum").cpu()
            )
        tok_count += len(valid_y)
    return nll_sum / max(1, tok_count)


def neutral_wikipedia_nll(
    model: Any,
    tokenizer: Any,
    data_root: Path,
    n: int = 100,
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> dict[str, float]:
    """Token-weighted mean NLL and perplexity on held-out Arabic and English Wikipedia."""
    data_root = Path(data_root)
    ar_texts = _load_ar_wiki_snippets(data_root / "nb12/ar_wiki.json", n=n)
    en_df = load_en_register_pairs(data_root / "nb12/en_register.json", n=300, seed=0)
    en_texts = en_df["wiki"].tolist()[:n]
    ar_nll = _corpus_mean_nll(model, tokenizer, ar_texts, device, batch_size, max_len)
    en_nll = _corpus_mean_nll(model, tokenizer, en_texts, device, batch_size, max_len)
    return {
        "n_per_lang": n,
        "ar_nll": round(ar_nll, 4),
        "ar_ppl": round(float(np.exp(ar_nll)), 2),
        "en_nll": round(en_nll, 4),
        "en_ppl": round(float(np.exp(en_nll)), 2),
    }


@torch.no_grad()
def generate_continuations(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int = 36,
    do_sample: bool = False,
    temperature: float = 0.7,
    seed: int = 0,
    device: str = "cuda",
    batch_size: int = 32,
    steering: tuple[int, torch.Tensor] | None = None,
    erasure_ops: dict[int, dict[str, Any]] | None = None,
) -> list[str]:
    """Batched continuation generation with left-padding, returning decoded new text only."""
    if steering is not None and erasure_ops is not None:
        raise ValueError("pass at most one of `steering` or `erasure_ops`")
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else -1)
    outputs: list[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, add_special_tokens=True
            )
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            prefill_mask = (input_ids != pad_id) & (input_ids != bos_id)
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn,
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
            }
            if do_sample:
                torch.manual_seed(seed + start)
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
            else:
                gen_kwargs["do_sample"] = False
            if steering is not None:
                s_layer, s_delta = steering
                with steering_context(model, s_layer, s_delta, prefill_mask=prefill_mask):
                    gen_ids = model.generate(**gen_kwargs)
            elif erasure_ops is not None:
                with erasure_context(model, erasure_ops, prefill_mask=prefill_mask):
                    gen_ids = model.generate(**gen_kwargs)
            else:
                gen_ids = model.generate(**gen_kwargs)
            new_tokens = gen_ids[:, input_ids.shape[1] :]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            outputs.extend([s.strip() for s in decoded])
    finally:
        tokenizer.padding_side = orig_side
    return outputs


@torch.no_grad()
def score_sentence_aldi(texts: list[str], device: str = "cuda", batch_size: int = 32) -> np.ndarray:
    """Score Arabic dialectness in [0, 1] using AMR-KELEG/Sentence-ALDi (0=MSA, 1=dialect)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SENTENCE_ALDI_REPO, revision=SENTENCE_ALDI_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        SENTENCE_ALDI_REPO,
        revision=SENTENCE_ALDI_REVISION,
        use_safetensors=True,
        dtype=torch.float32,
    ).to(device)
    model.eval()
    scores: list[np.ndarray] = []
    try:
        for start in range(0, len(texts), batch_size):
            enc = tok(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1).float().clamp(0.0, 1.0)
            scores.append(logits.cpu().numpy())
    finally:
        del model, tok
        unload_model()
    return np.concatenate(scores, axis=0) if scores else np.zeros(0, dtype=np.float32)


def _summarize_word_bank(
    lp_masri: np.ndarray, lp_msa: np.ndarray, words: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    w_idx = {w: i for i, w in enumerate(words)}
    d12 = np.stack(
        [
            (lp_masri[:, w_idx[masri]] - lp_masri[:, w_idx[msa]])
            - (lp_msa[:, w_idx[masri]] - lp_msa[:, w_idx[msa]])
            for msa, masri, _, _ in TEST_PAIRS_12
        ],
        axis=1,
    )
    m12, lo12, hi12 = _bootstrap_mean_ci(d12.mean(axis=1))
    summary_12 = {
        "n_pairs": len(d12),
        "mean": round(m12, 4),
        "ci95": [round(lo12, 4), round(hi12, 4)],
        "per_word": [
            {
                "english": en,
                "msa": msa,
                "masri": masri,
                "shift": round(float(d12[:, k].mean()), 4),
            }
            for k, (msa, masri, _, en) in enumerate(TEST_PAIRS_12)
        ],
    }

    shared7 = [(msa, masri, leb, en) for msa, masri, leb, en in TEST_PAIRS_12 if leb is not None]
    egy7 = np.stack(
        [
            (lp_masri[:, w_idx[masri]] - lp_masri[:, w_idx[msa]])
            - (lp_msa[:, w_idx[masri]] - lp_msa[:, w_idx[msa]])
            for msa, masri, _, _ in shared7
        ],
        axis=1,
    )
    leb7 = np.stack(
        [
            (lp_masri[:, w_idx[leb]] - lp_masri[:, w_idx[msa]])
            - (lp_msa[:, w_idx[leb]] - lp_msa[:, w_idx[msa]])
            for msa, _, leb, _ in shared7
        ],
        axis=1,
    )
    egy_m, egy_lo, egy_hi = _bootstrap_mean_ci(egy7.mean(axis=1))
    leb_m, leb_lo, leb_hi = _bootstrap_mean_ci(leb7.mean(axis=1))
    diff_m, diff_lo, diff_hi = _bootstrap_mean_ci((egy7 - leb7).mean(axis=1))
    summary_7 = {
        "n_meanings": len(shared7),
        "shift_egy_7": {"mean": round(egy_m, 4), "ci95": [round(egy_lo, 4), round(egy_hi, 4)]},
        "shift_leb_7": {"mean": round(leb_m, 4), "ci95": [round(leb_lo, 4), round(leb_hi, 4)]},
        "diff_egy_minus_leb": {
            "mean": round(diff_m, 4),
            "ci95": [round(diff_lo, 4), round(diff_hi, 4)],
        },
        "per_meaning": [
            {
                "english": en,
                "msa": msa,
                "masri": masri,
                "lebanese": leb,
                "shift_egy": round(float(egy7[:, k].mean()), 4),
                "shift_leb": round(float(leb7[:, k].mean()), 4),
                "diff": round(float((egy7[:, k] - leb7[:, k]).mean()), 4),
            }
            for k, (msa, masri, leb, en) in enumerate(shared7)
        ],
    }
    return summary_12, summary_7


def run_step1_baseline(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 1 unsteered baseline on primary gemma-3-4b-pt."""
    root = Path(root)
    out_json = root / "notebooks/results/nb12/step1_baseline.json"
    out_pq = root / "notebooks/results/nb12/step1_generations.parquet"
    if out_json.exists() and out_pq.exists() and not force:
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, _setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_eval = verdict_ar.iloc[:300].reset_index(drop=True)
    gen_df = verdict_eval.iloc[:100].reset_index(drop=True)

    own_all = json.loads(
        (root / "eval/prompts/msa-masri-pairs-v1.json").read_text(encoding="utf-8")
    )["pairs"]
    own_sel = [p for p in own_all if p["id"] in OWN_SAMPLE_IDS]

    words = list(
        dict.fromkeys([w for msa, masri, leb, _ in TEST_PAIRS_12 for w in (msa, masri, leb) if w])
    )
    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=16.0)

    micro_cache = root / "data/raw/nb12/step1_micro_cache.json"
    model, tokenizer = load_gemma(*GEMMA3, device=device, gpu_cap_gb=16.0)
    kl_ref: dict[str, Any] | None = None
    try:
        if micro_cache.exists() and not force:
            cached_micro = json.loads(micro_cache.read_text(encoding="utf-8"))
            summary_12 = cached_micro["summary_12"]
            summary_7 = cached_micro["summary_7"]
            clause = cached_micro["clause"]
            regional = cached_micro["regional"]
            wiki_nll = cached_micro["wiki_nll"]
        else:
            lp_masri = score_word_bank(
                model, tokenizer, verdict_eval["masri"].tolist(), words, device
            )
            lp_msa = score_word_bank(model, tokenizer, verdict_eval["msa"].tolist(), words, device)
            summary_12, summary_7 = _summarize_word_bank(lp_masri, lp_msa, words)
            clause = parallel_clause_shift(model, tokenizer, verdict_eval, device=device)
            regional = regional_tweet_diagnostic(
                model, tokenizer, n_per_side=200, seed=0, device=device
            )
            wiki_nll = neutral_wikipedia_nll(
                model, tokenizer, root / "data/raw", n=100, device=device
            )
            micro_cache.parent.mkdir(parents=True, exist_ok=True)
            partial_micro = micro_cache.with_suffix(".partial.json")
            partial_micro.write_text(
                json.dumps(
                    {
                        "summary_12": summary_12,
                        "summary_7": summary_7,
                        "clause": clause,
                        "regional": regional,
                        "wiki_nll": wiki_nll,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            partial_micro.replace(micro_cache)

        # Macro generations (half-sentence openings for Dial2MSA; full prompt for own pairs).
        msa_open = [_split_half(t)[0] for t in gen_df["msa"].tolist()]
        masri_open = [_split_half(t)[0] for t in gen_df["masri"].tolist()]
        own_msa_p = [clean(p["msa"]) for p in own_sel]
        own_masri_p = [clean(p["masri"]) for p in own_sel]

        gens: dict[str, list[str]] = {}
        for mode, do_sample in (("greedy", False), ("sample_t0.7", True)):
            gens[f"d2m_msa_{mode}"] = generate_continuations(
                model,
                tokenizer,
                msa_open,
                36,
                do_sample=do_sample,
                temperature=0.7,
                seed=0,
                device=device,
            )
            gens[f"d2m_masri_{mode}"] = generate_continuations(
                model,
                tokenizer,
                masri_open,
                36,
                do_sample=do_sample,
                temperature=0.7,
                seed=1,
                device=device,
            )
            gens[f"own_msa_{mode}"] = generate_continuations(
                model,
                tokenizer,
                own_msa_p,
                36,
                do_sample=do_sample,
                temperature=0.7,
                seed=2,
                device=device,
            )
            gens[f"own_masri_{mode}"] = generate_continuations(
                model,
                tokenizer,
                own_masri_p,
                36,
                do_sample=do_sample,
                temperature=0.7,
                seed=3,
                device=device,
            )
    finally:
        # Unload Gemma 3 and KL reference completely before loading Sentence-ALDi.
        del model, kl_ref
        unload_model()

    # Score all generated continuations with Sentence-ALDi.
    flat_texts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    for key, tlist in gens.items():
        s = len(flat_texts)
        flat_texts.extend(tlist)
        spans[key] = (s, len(flat_texts))
    aldi_all = score_sentence_aldi(flat_texts, device=device, batch_size=32)

    gen_rows: list[dict[str, Any]] = []
    macro_summary: dict[str, Any] = {}
    for mode in ("greedy", "sample_t0.7"):
        a0, a1 = spans[f"d2m_msa_{mode}"]
        b0, b1 = spans[f"d2m_masri_{mode}"]
        s_msa = aldi_all[a0:a1]
        s_masri = aldi_all[b0:b1]
        for idx_i, tid in enumerate(gen_df["id"].tolist()):
            gen_rows.append(
                {"id": int(tid), "side": "msa", "mode": mode, "aldi_score": float(s_msa[idx_i])}
            )
            gen_rows.append(
                {"id": int(tid), "side": "masri", "mode": mode, "aldi_score": float(s_masri[idx_i])}
            )
        dm, dlo, dhi = _bootstrap_mean_ci((s_masri - s_msa).astype(np.float64))
        macro_summary[mode] = {
            "n_pairs": len(gen_df),
            "msa_aldi_mean": round(float(s_msa.mean()), 4),
            "masri_aldi_mean": round(float(s_masri.mean()), 4),
            "diff_mean": round(dm, 4),
            "diff_ci95": [round(dlo, 4), round(dhi, 4)],
        }

    own_samples: list[dict[str, Any]] = []
    for k, p in enumerate(own_sel):
        for side, prompt_text in (("msa", own_msa_p[k]), ("masri", own_masri_p[k])):
            for mode in ("greedy", "sample_t0.7"):
                key = f"own_{side}_{mode}"
                s0, _ = spans[key]
                cont = gens[key][k]
                own_samples.append(
                    {
                        "id": p["id"],
                        "english": p["english"],
                        "side": side,
                        "mode": mode,
                        "prompt": prompt_text,
                        "prompt_bw": buckwalter(prompt_text),
                        "continuation": cont,
                        "continuation_bw": buckwalter(cont),
                        "aldi_score": round(float(aldi_all[s0 + k]), 4),
                    }
                )

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gen_rows).to_parquet(out_pq, index=False)

    result: dict[str, Any] = {
        "model": GEMMA3[0],
        "revision": GEMMA3[1],
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_verdict_eval": len(verdict_eval),
        "micro_12_pairs": summary_12,
        "micro_7_egy_vs_leb": summary_7,
        "parallel_clause": clause,
        "regional_tweet_diagnostic": regional,
        "neutral_wikipedia_nll": wiki_nll,
        "macro_sentence_aldi": macro_summary,
        "own_prompt_samples": own_samples,
    }
    partial = out_json.with_suffix(".partial.json")
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(out_json)
    micro_cache.unlink(missing_ok=True)
    return result


# --------------------------------------------------------------------------- #
# 5. Checkpoint 2: dense CAA steering, CV, Pareto KL, controls, OOD Youm7.
# --------------------------------------------------------------------------- #
GEMMA3_CANDIDATE_LAYERS: tuple[int, ...] = (
    1,
    3,
    5,
    7,
    9,
    11,
    13,
    15,
    17,
    19,
    21,
    22,
    23,
    25,
    27,
    29,
    31,
    33,
)
CAA_ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
KL_BUDGETS: tuple[float, ...] = (0.05, 0.15, 0.30)


@torch.no_grad()
def collect_all_layer_means(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean non-<bos> residual state [L, N, d] and mean token L2 norm [L] at every layer."""
    backbone, _, _ = text_backbone(model)
    n_layers = len(backbone.layers)  # type: ignore[arg-type]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]
    means: torch.Tensor | None = None
    norm_sums = torch.zeros(n_layers, dtype=torch.float64)
    tok_total = 0

    caught: dict[int, torch.Tensor] = {}
    handles = []
    for layer_idx in range(n_layers):

        def _make_hook(idx: int) -> Any:
            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                caught[idx] = (output[0] if isinstance(output, tuple) else output).detach()

            return _hook

        handles.append(backbone.layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))  # type: ignore[index]

    try:
        for start in range(0, len(encoded), batch_size):
            batch_seqs = encoded[start : start + batch_size]
            max_b = max(len(s) for s in batch_seqs)
            input_ids = torch.full((len(batch_seqs), max_b), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch_seqs), max_b), dtype=torch.long)
            for row, s in enumerate(batch_seqs):
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[row, : len(s)] = 1
            backbone(
                input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
            )
            for layer_idx in range(n_layers):
                h = caught[layer_idx].float().cpu()
                if means is None:
                    means = torch.zeros((n_layers, len(texts), h.shape[-1]), dtype=torch.float32)
                for row, s in enumerate(batch_seqs):
                    tok_h = h[row, 1 : len(s)]
                    if len(tok_h) > 0:
                        means[layer_idx, start + row] = tok_h.mean(dim=0)
                        norm_sums[layer_idx] += float(tok_h.norm(dim=-1).sum().item())
            tok_total += sum(max(0, len(s) - 1) for s in batch_seqs)
    finally:
        for handle in handles:
            handle.remove()
    assert means is not None
    mean_norms = (norm_sums / max(1, tok_total)).to(torch.float32)
    return means, mean_norms


@contextmanager
def steering_context(
    model: Any,
    layer: int,
    delta: torch.Tensor | None,
    prefill_mask: torch.Tensor | None = None,
) -> Iterator[None]:
    """Add `delta` to non-<bos> residual states at `layer` output; exact no-op when zero."""
    if delta is None or float(delta.abs().max().item()) == 0.0:
        yield
        return
    backbone, _, _ = text_backbone(model)

    def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        vec = delta.to(device=h.device, dtype=h.dtype)
        h_new = h.clone()
        if h_new.shape[1] == 1:
            # KV-cached decode step: always steer the newly generated token.
            h_new = h_new + vec
        elif prefill_mask is not None and prefill_mask.shape[1] == h_new.shape[1]:
            mask = prefill_mask.to(device=h_new.device, dtype=h_new.dtype).unsqueeze(-1)
            h_new = h_new + vec * mask
        else:
            # Right-padded scoring pass: position 0 is <bos>, keep it untouched.
            h_new[:, 1:, :] = h_new[:, 1:, :] + vec
        if isinstance(output, tuple):
            return (h_new, *output[1:])
        return h_new

    handle = backbone.layers[layer].register_forward_hook(_hook)  # type: ignore[index]
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def _prepare_neutral_kl_ref(
    model: Any,
    tokenizer: Any,
    ar_texts: list[str],
    en_texts: list[str],
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 96,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Precompute unsteered full-vocab log-probs on held-out AR and EN Wikipedia snippets."""
    backbone, lm_head, softcap = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    all_texts = ar_texts + en_texts
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in all_texts]
    n_ar = len(ar_texts)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    lp0_chunks: list[torch.Tensor] = []
    n_ar_toks = 0
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start : start + batch_size]
        max_b = max(len(s) for s in batch)
        input_ids = torch.full((len(batch), max_b), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch), max_b), dtype=torch.long)
        for row, s in enumerate(batch):
            input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[row, : len(s)] = 1
            if start + row < n_ar:
                n_ar_toks += max(0, len(s) - 1)
        batches.append((input_ids, attn))
        hidden = backbone(
            input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
        ).last_hidden_state
        valid_h = hidden[:, :-1, :][attn[:, 1:].to(device).bool()]
        for c0 in range(0, len(valid_h), chunk_size):
            lp_c = F.log_softmax(
                _apply_lm_head(valid_h[c0 : c0 + chunk_size], lm_head, softcap), dim=-1
            )
            lp0_chunks.append(lp_c.cpu())
    return {
        "batches": batches,
        "lp0": torch.cat(lp0_chunks, dim=0),
        "n_ar_tokens": n_ar_toks,
    }


@torch.no_grad()
def eval_neutral_kl(
    model: Any,
    ref: dict[str, Any],
    layer: int | None = None,
    delta: torch.Tensor | None = None,
    device: str = "cuda",
    chunk_size: int = 64,
    erasure_ops: dict[int, dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Exact full-vocab KL(P_0 || P_steered) on held-out AR and EN Wikipedia snippets."""
    backbone, lm_head, softcap = text_backbone(model)
    lp0_all: torch.Tensor = ref["lp0"]
    n_ar_toks = int(ref["n_ar_tokens"])
    kl_vals: list[torch.Tensor] = []
    pos = 0
    if erasure_ops is not None:
        ctx = erasure_context(model, erasure_ops)
    elif layer is not None and delta is not None:
        ctx = steering_context(model, layer, delta)
    else:
        ctx = steering_context(model, 0, None)
    with ctx:
        for input_ids, attn in ref["batches"]:
            hidden = backbone(
                input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
            ).last_hidden_state
            valid_h = hidden[:, :-1, :][attn[:, 1:].to(device).bool()]
            for c0 in range(0, len(valid_h), chunk_size):
                c1 = min(c0 + chunk_size, len(valid_h))
                lp_s = F.log_softmax(_apply_lm_head(valid_h[c0:c1], lm_head, softcap), dim=-1)
                lp0_c = lp0_all[pos : pos + (c1 - c0)].to(device)
                kl_c = (lp0_c.exp() * (lp0_c - lp_s)).sum(dim=-1).clamp(min=0.0)
                kl_vals.append(kl_c.cpu())
                pos += c1 - c0
    all_kl = torch.cat(kl_vals, dim=0)
    kl_ar = float(all_kl[:n_ar_toks].mean().item()) if n_ar_toks > 0 else 0.0
    kl_en = float(all_kl[n_ar_toks:].mean().item()) if len(all_kl) > n_ar_toks else 0.0
    return {
        "kl_ar": round(kl_ar, 6),
        "kl_en": round(kl_en, 6),
        "kl_mean": round(0.5 * (kl_ar + kl_en), 6),
    }


def sample_youm7_openings(
    data_root: Path, n_per_side: int = 80, seed: int = 0
) -> dict[str, list[Any]]:
    """Sample OOD Youm7 comment openings, at most one comment per article per label."""
    df = load_youm7(Path(data_root) / "nb05")
    wc = df["text"].str.split().str.len()
    df = df[(wc >= 8) & (wc <= 40)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out: dict[str, list[Any]] = {}
    for label, prefix in ((0, "msa"), (1, "masri")):
        sub = df[df["y"] == label].reset_index(drop=True)
        perm = rng.permutation(len(sub))
        sub = sub.iloc[perm].drop_duplicates("group", keep="first").reset_index(drop=True)
        if len(sub) < n_per_side:
            raise RuntimeError(
                f"only {len(sub)} unique Youm7 articles for label {label} (needed {n_per_side})"
            )
        chosen = sub.iloc[:n_per_side]
        out[f"{prefix}_openings"] = [_split_half(t)[0] for t in chosen["text"].tolist()]
        out[f"{prefix}_groups"] = [int(g) for g in chosen["group"].tolist()]
    return out


def make_antithetic_controls(
    d_model: int,
    target_norm: float,
    n_pairs: int = 10,
    kind: str = "random",
    msa_means: torch.Tensor | None = None,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Return 2 * n_pairs matched-norm [+u, -u, ...] control vectors (exact zero mean)."""
    vecs: list[torch.Tensor] = []
    if kind == "random":
        gen = torch.Generator().manual_seed(seed)
        for _ in range(n_pairs):
            z = torch.randn(d_model, generator=gen, dtype=torch.float32)
            u = z * (target_norm / max(1e-12, float(z.norm().item())))
            vecs.extend([u, -u])
    elif kind == "msa_split":
        if msa_means is None or len(msa_means) < 4:
            raise ValueError("msa_split controls require msa_means with >= 4 rows")
        rng = np.random.default_rng(seed)
        half = len(msa_means) // 2
        for _ in range(n_pairs):
            perm = rng.permutation(len(msa_means))
            idx_a = torch.tensor(perm[:half], dtype=torch.long)
            idx_b = torch.tensor(perm[half : 2 * half], dtype=torch.long)
            d = (msa_means[idx_a].mean(dim=0) - msa_means[idx_b].mean(dim=0)).float()
            u = d * (target_norm / max(1e-12, float(d.norm().item())))
            vecs.extend([u, -u])
    else:
        raise ValueError(f"unknown control kind {kind!r}; expected 'random' or 'msa_split'")
    return vecs


def _interpolate_at_kl(kls: list[float], vals: list[float], target_kl: float) -> float:
    """Linearly interpolate `vals` at `target_kl` over sorted `kls`, clamping at endpoints."""
    pairs = sorted(zip(kls, vals, strict=True), key=lambda x: x[0])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    if target_kl <= xs[0]:
        return float(ys[0])
    if target_kl >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        if xs[i] <= target_kl <= xs[i + 1]:
            span = xs[i + 1] - xs[i]
            if span <= 1e-12:
                return float(ys[i])
            t = (target_kl - xs[i]) / span
            return float(ys[i] + t * (ys[i + 1] - ys[i]))
    return float(ys[-1])


def _word_bank_pair_diffs(
    lp_mat: np.ndarray,
    words: list[str],
    pairs: tuple[tuple[str, str, str | None, str], ...] = TEST_PAIRS_12,
) -> np.ndarray:
    w_idx = {w: i for i, w in enumerate(words)}
    return np.stack(
        [lp_mat[:, w_idx[masri]] - lp_mat[:, w_idx[msa]] for msa, masri, _, _ in pairs], axis=1
    )


def _summarize_steered_shift(
    steered_diff: np.ndarray,
    base_diff: np.ndarray,
    sign: float,
    pairs: tuple[tuple[str, str, str | None, str], ...] = TEST_PAIRS_12,
) -> dict[str, Any]:
    delta = sign * (steered_diff - base_diff)
    mean_s, lo_s, hi_s = _bootstrap_mean_ci(delta.mean(axis=1))
    lowpo_vals: list[tuple[float, str]] = []
    n_pairs = delta.shape[1]
    if n_pairs > 1:
        for k in range(n_pairs):
            keep = [j for j in range(n_pairs) if j != k]
            lowpo_vals.append((float(delta[:, keep].mean()), pairs[k][3]))
        lowpo_min, lowpo_en = min(lowpo_vals, key=lambda x: x[0])
    else:
        lowpo_min, lowpo_en = mean_s, pairs[0][3]
    return {
        "mean": round(mean_s, 4),
        "ci95_low": round(lo_s, 4),
        "ci95_high": round(hi_s, 4),
        "lowpo_min": round(lowpo_min, 4),
        "lowpo_dropped_en": lowpo_en,
    }


def select_steering_layer_cv(
    model: Any,
    tokenizer: Any,
    setting_df: pd.DataFrame,
    means_msa: torch.Tensor,
    means_masri: torch.Tensor,
    v_caa: torch.Tensor,
    h_norm: torch.Tensor,
    kl_ref: dict[str, Any],
    candidate_layers: tuple[int, ...] = GEMMA3_CANDIDATE_LAYERS,
    device: str = "cuda",
    batch_size: int = 64,
    seed: int = 0,
) -> tuple[int, list[dict[str, Any]], int]:
    """Select primary steering layer l* via 5-fold CV inside the 200 Setting pairs."""
    one_tok_pairs = tuple(
        p
        for p in TEST_PAIRS_12
        if len(tokenizer.encode(" " + p[0], add_special_tokens=False)) == 1
        and len(tokenizer.encode(" " + p[1], add_special_tokens=False)) == 1
    )
    cv_pairs = one_tok_pairs if len(one_tok_pairs) >= 4 else TEST_PAIRS_12
    cv_words = list(dict.fromkeys([w for msa, masri, _, _ in cv_pairs for w in (msa, masri)]))

    msa_open = setting_df["msa"].tolist()
    masri_open = setting_df["masri"].tolist()
    base_msa = _word_bank_pair_diffs(
        score_word_bank(model, tokenizer, msa_open, cv_words, device, batch_size),
        cv_words,
        cv_pairs,
    )
    base_masri = _word_bank_pair_diffs(
        score_word_bank(model, tokenizer, masri_open, cv_words, device, batch_size),
        cv_words,
        cv_pairs,
    )

    perm = np.random.default_rng(seed).permutation(len(setting_df))
    folds = np.array_split(perm, 5)
    profile: list[dict[str, Any]] = []
    for layer in candidate_layers:
        m2e_all = np.zeros(len(setting_df), dtype=np.float64)
        e2m_all = np.zeros(len(setting_df), dtype=np.float64)
        for fold_i in range(5):
            val_idx = folds[fold_i]
            train_idx = np.concatenate([folds[j] for j in range(5) if j != fold_i])
            t_idx = torch.tensor(train_idx, dtype=torch.long)
            v_tr = means_masri[layer, t_idx].mean(dim=0) - means_msa[layer, t_idx].mean(dim=0)
            val_msa = [msa_open[int(i)] for i in val_idx]
            val_masri = [masri_open[int(i)] for i in val_idx]
            with steering_context(model, layer, v_tr):
                st_msa = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, val_msa, cv_words, device, batch_size),
                    cv_words,
                    cv_pairs,
                )
            with steering_context(model, layer, -v_tr):
                st_masri = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, val_masri, cv_words, device, batch_size),
                    cv_words,
                    cv_pairs,
                )
            m2e_all[val_idx] = (st_msa - base_msa[val_idx]).mean(axis=1)
            e2m_all[val_idx] = -(st_masri - base_masri[val_idx]).mean(axis=1)
        kl = eval_neutral_kl(model, kl_ref, layer=layer, delta=v_caa[layer], device=device)
        m2e = float(m2e_all.mean())
        e2m = float(e2m_all.mean())
        vn = float(v_caa[layer].norm().item())
        hn = float(h_norm[layer].item())
        profile.append(
            {
                "layer": int(layer),
                "cv_shift_msa_to_masri": round(m2e, 4),
                "cv_shift_masri_to_msa": round(e2m, 4),
                "cv_shift": round(0.5 * (m2e + e2m), 4),
                "wiki_kl_alpha1": kl["kl_mean"],
                "v_norm": round(vn, 2),
                "h_norm": round(hn, 2),
                "v_over_h": round(vn / max(1e-12, hn), 5),
            }
        )

    eligible = [r for r in profile if r["wiki_kl_alpha1"] <= 0.30]
    if eligible:
        best = max(eligible, key=lambda r: r["cv_shift"])
    else:
        best = max(profile, key=lambda r: r["cv_shift"] / max(0.05, r["wiki_kl_alpha1"]))
    return int(best["layer"]), profile, len(cv_pairs)


def _save_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def run_step2_caa(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 2 dense CAA steering, CV, Pareto KL, and controls."""
    root = Path(root)
    out_summary = root / "notebooks/results/nb12/step2_summary.json"
    out_caa_pq = root / "notebooks/results/nb12/step2_caa.parquet"
    out_macro_pq = root / "notebooks/results/nb12/step2_macro_generations.parquet"
    if out_summary.exists() and out_caa_pq.exists() and out_macro_pq.exists() and not force:
        return json.loads(out_summary.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_eval = verdict_ar.iloc[:120].reset_index(drop=True)
    youm7 = sample_youm7_openings(root / "data/raw", n_per_side=80, seed=0)

    own_all = json.loads(
        (root / "eval/prompts/msa-masri-pairs-v1.json").read_text(encoding="utf-8")
    )["pairs"]
    own_sel = [p for p in own_all if p["id"] in OWN_SAMPLE_IDS]
    own_msa_p = [clean(p["msa"]) for p in own_sel]
    own_masri_p = [clean(p["masri"]) for p in own_sel]

    words12 = list(dict.fromkeys([w for msa, masri, _, _ in TEST_PAIRS_12 for w in (msa, masri)]))
    ar_wiki = _load_ar_wiki_snippets(root / "data/raw/nb12/ar_wiki.json", n=100)[:25]
    en_df = load_en_register_pairs(root / "data/raw/nb12/en_register.json", n=300, seed=0)
    en_wiki = en_df["wiki"].tolist()[:25]

    states_cache = root / "data/raw/nb12/step2_setting_states.pt"
    progress_cache = root / "data/raw/nb12/step2_progress_cache.json"
    progress: dict[str, Any] = (
        json.loads(progress_cache.read_text(encoding="utf-8"))
        if progress_cache.exists() and not force
        else {}
    )

    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=16.0)

    model, tokenizer = load_gemma(*GEMMA3, device=device, gpu_cap_gb=16.0)
    kl_ref: dict[str, Any] | None = None
    try:
        # 2a. Setting states + neutral KL reference.
        if states_cache.exists() and not force:
            blob = torch.load(states_cache, map_location="cpu", weights_only=True)
            means_msa = blob["means_msa"]
            means_masri = blob["means_masri"]
            h_norm = blob["h_norm"]
            v_caa = blob["v_caa"]
        else:
            means_msa, norm_msa = collect_all_layer_means(
                model, tokenizer, setting_ar["msa"].tolist(), device=device
            )
            means_masri, norm_masri = collect_all_layer_means(
                model, tokenizer, setting_ar["masri"].tolist(), device=device
            )
            h_norm = 0.5 * (norm_msa + norm_masri)
            v_caa = means_masri.mean(dim=1) - means_msa.mean(dim=1)
            states_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "setting_ids": torch.tensor(setting_ar["id"].to_numpy(), dtype=torch.long),
                    "means_msa": means_msa,
                    "means_masri": means_masri,
                    "h_norm": h_norm,
                    "v_caa": v_caa,
                },
                states_cache,
            )

        kl_ref = _prepare_neutral_kl_ref(model, tokenizer, ar_wiki, en_wiki, device=device)

        # 2b. 5-fold CV layer selection inside the 200 Setting pairs.
        if "selected_layer" in progress:
            l_star = int(progress["selected_layer"])
            cv_profile = progress["cv_profile"]
            n_cv_pairs = int(progress["n_cv_pairs"])
        else:
            l_star, cv_profile, n_cv_pairs = select_steering_layer_cv(
                model,
                tokenizer,
                setting_ar,
                means_msa,
                means_masri,
                v_caa,
                h_norm,
                kl_ref,
                candidate_layers=GEMMA3_CANDIDATE_LAYERS,
                device=device,
                batch_size=64,
                seed=0,
            )
            progress["selected_layer"] = l_star
            progress["cv_profile"] = cv_profile
            progress["n_cv_pairs"] = n_cv_pairs
            _save_atomic_json(progress_cache, progress)

        v_star = v_caa[l_star]
        v_norm_star = float(v_star.norm().item())
        h_norm_star = float(h_norm[l_star].item())

        # Base unsteered scores on Verdict (120 pairs) and Youm7 (80/side).
        d2m_msa_open = verdict_eval["msa"].tolist()
        d2m_masri_open = verdict_eval["masri"].tolist()
        y7_msa_open = youm7["msa_openings"]
        y7_masri_open = youm7["masri_openings"]

        base_d2m_msa = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_msa_open, words12, device, 64), words12
        )
        base_d2m_masri = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_masri_open, words12, device, 64), words12
        )
        base_y7_msa = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, y7_msa_open, words12, device, 64), words12
        )
        base_y7_masri = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, y7_masri_open, words12, device, 64), words12
        )

        kl_ref_cur = kl_ref

        def _eval_vec(
            mdl: Any,
            delta: torch.Tensor,
            record_type: str,
            alpha_v: float,
            run_idx: int,
            sign_label: int,
            n_d2m: int,
            n_y7: int,
            kl_override: dict[str, float] | None = None,
        ) -> list[dict[str, Any]]:
            kl = (
                kl_override
                if kl_override is not None
                else eval_neutral_kl(mdl, kl_ref_cur, layer=l_star, delta=delta, device=device)
            )
            alpha_h = alpha_v * v_norm_star / max(1e-12, h_norm_star)
            rows_out: list[dict[str, Any]] = []
            specs = [
                ("dial2msa", "msa_to_masri", d2m_msa_open[:n_d2m], base_d2m_msa[:n_d2m], 1.0, 1.0),
                (
                    "dial2msa",
                    "masri_to_msa",
                    d2m_masri_open[:n_d2m],
                    base_d2m_masri[:n_d2m],
                    -1.0,
                    -1.0,
                ),
                ("youm7", "msa_to_masri", y7_msa_open[:n_y7], base_y7_msa[:n_y7], 1.0, 1.0),
                ("youm7", "masri_to_msa", y7_masri_open[:n_y7], base_y7_masri[:n_y7], -1.0, -1.0),
            ]
            for ds_name, direction, ops, base_d, vec_sign, shift_sign in specs:
                if float(delta.abs().max().item()) == 0.0:
                    st_d = base_d
                else:
                    with steering_context(mdl, l_star, delta * vec_sign):
                        st_d = _word_bank_pair_diffs(
                            score_word_bank(mdl, tokenizer, ops, words12, device, 64), words12
                        )
                stats = _summarize_steered_shift(st_d, base_d, shift_sign)
                rows_out.append(
                    {
                        "record_type": record_type,
                        "alpha_v": round(float(alpha_v), 5),
                        "alpha_h": round(float(alpha_h), 6),
                        "kl_ar": kl["kl_ar"],
                        "kl_en": kl["kl_en"],
                        "kl_mean": kl["kl_mean"],
                        "dataset": ds_name,
                        "direction": direction,
                        "n_openings": len(ops),
                        "shift_mean": stats["mean"],
                        "shift_ci95_low": stats["ci95_low"],
                        "shift_ci95_high": stats["ci95_high"],
                        "lowpo_min": stats["lowpo_min"],
                        "lowpo_dropped_en": stats["lowpo_dropped_en"],
                        "run_idx": int(run_idx),
                        "sign": int(sign_label),
                    }
                )
            return rows_out

        # 2c. CAA Pareto sweep (with adaptive range guards).
        if "caa_rows" in progress and "alpha_targets" in progress:
            caa_rows: list[dict[str, Any]] = progress["caa_rows"]
            alpha_targets: dict[str, float] = progress["alpha_targets"]
            exact_rows: list[dict[str, Any]] = progress["exact_rows"]
        else:
            alphas = list(CAA_ALPHA_GRID)
            caa_rows = []
            kl_by_alpha: dict[float, float] = {}
            for a in alphas:
                zero_kl = {"kl_ar": 0.0, "kl_en": 0.0, "kl_mean": 0.0} if a == 0.0 else None
                rows = _eval_vec(
                    model,
                    v_star * a,
                    "caa_sweep",
                    a,
                    0,
                    1,
                    len(d2m_msa_open),
                    len(y7_msa_open),
                    zero_kl,
                )
                caa_rows.extend(rows)
                kl_by_alpha[a] = rows[0]["kl_mean"]
            # Adaptive guards if grid misses KL=0.05 or KL=0.30.
            if kl_by_alpha.get(0.25, 0.0) > 0.05:
                rows = _eval_vec(
                    model, v_star * 0.1, "caa_sweep", 0.1, 0, 1, len(d2m_msa_open), len(y7_msa_open)
                )
                caa_rows.extend(rows)
                kl_by_alpha[0.1] = rows[0]["kl_mean"]
            if max(kl_by_alpha.values()) < 0.30:
                for extra_a in (8.0, 10.0):
                    rows = _eval_vec(
                        model,
                        v_star * extra_a,
                        "caa_sweep",
                        extra_a,
                        0,
                        1,
                        len(d2m_msa_open),
                        len(y7_msa_open),
                    )
                    caa_rows.extend(rows)
                    kl_by_alpha[extra_a] = rows[0]["kl_mean"]
            kls_sorted = [kl_by_alpha[a] for a in sorted(kl_by_alpha)]
            alphas_sorted = sorted(kl_by_alpha)
            alpha_targets = {
                f"{b:.2f}": round(_interpolate_at_kl(kls_sorted, alphas_sorted, b), 5)
                for b in KL_BUDGETS
            }
            # 2d. Exact CAA evaluation at alpha_015 on both full (120/80) and control subsets (50/40).
            a015 = alpha_targets["0.15"]
            exact_rows = _eval_vec(
                model,
                v_star * a015,
                "caa_exact_kl015",
                a015,
                0,
                1,
                len(d2m_msa_open),
                len(y7_msa_open),
            )
            exact_rows.extend(
                _eval_vec(
                    model,
                    v_star * a015,
                    "caa_exact_kl015_subset",
                    a015,
                    0,
                    1,
                    50,
                    40,
                    kl_override={
                        "kl_ar": exact_rows[0]["kl_ar"],
                        "kl_en": exact_rows[0]["kl_en"],
                        "kl_mean": exact_rows[0]["kl_mean"],
                    },
                )
            )
            progress["caa_rows"] = caa_rows
            progress["alpha_targets"] = alpha_targets
            progress["exact_rows"] = exact_rows
            _save_atomic_json(progress_cache, progress)

        # 2e. 40 matched-norm antithetic controls at scale_015 (20 random + 20 MSA-split).
        a015 = float(alpha_targets["0.15"])
        scale_015 = a015 * v_norm_star
        if "ctrl_rows" in progress:
            ctrl_rows: list[dict[str, Any]] = progress["ctrl_rows"]
        else:
            ctrl_rows = []
            rand_vecs = make_antithetic_controls(
                int(v_star.shape[0]), scale_015, n_pairs=10, kind="random", seed=100
            )
            for idx_u, vec in enumerate(rand_vecs):
                ctrl_rows.extend(
                    _eval_vec(
                        model,
                        vec,
                        "ctrl_random",
                        a015,
                        idx_u // 2,
                        1 if idx_u % 2 == 0 else -1,
                        50,
                        40,
                    )
                )
            split_vecs = make_antithetic_controls(
                int(v_star.shape[0]),
                scale_015,
                n_pairs=10,
                kind="msa_split",
                msa_means=means_msa[l_star],
                seed=200,
            )
            for idx_u, vec in enumerate(split_vecs):
                ctrl_rows.extend(
                    _eval_vec(
                        model,
                        vec,
                        "ctrl_msa_split",
                        a015,
                        idx_u // 2,
                        1 if idx_u % 2 == 0 else -1,
                        50,
                        40,
                    )
                )
            progress["ctrl_rows"] = ctrl_rows
            _save_atomic_json(progress_cache, progress)

        # 2f. Macro steered generations (Dial2MSA 50 pairs, Youm7 30/side, 6 own pairs).
        d2m_gen_df = verdict_eval.iloc[:50].reset_index(drop=True)
        d2m_gen_msa = [_split_half(t)[0] for t in d2m_gen_df["msa"].tolist()]
        d2m_gen_masri = [_split_half(t)[0] for t in d2m_gen_df["masri"].tolist()]
        y7_gen_msa = y7_msa_open[:30]
        y7_gen_masri = y7_masri_open[:30]

        alpha_schedule: list[tuple[float, float]] = [
            (0.0, 0.0),
            (0.05, float(alpha_targets["0.05"])),
            (0.15, float(alpha_targets["0.15"])),
            (0.30, float(alpha_targets["0.30"])),
        ]
        gens: dict[tuple[str, str, str, float], list[str]] = {}
        for kl_t, a_val in alpha_schedule:
            steer_pos = (l_star, v_star * a_val) if a_val > 0.0 else None
            steer_neg = (l_star, -v_star * a_val) if a_val > 0.0 else None
            # Sample T=0.7 at all 4 KL budgets across all datasets.
            gens[("dial2msa", "msa", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                d2m_gen_msa,
                36,
                do_sample=True,
                temperature=0.7,
                seed=0,
                device=device,
                steering=steer_pos,
            )
            gens[("dial2msa", "masri", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                d2m_gen_masri,
                36,
                do_sample=True,
                temperature=0.7,
                seed=1,
                device=device,
                steering=steer_neg,
            )
            gens[("youm7", "msa", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                y7_gen_msa,
                36,
                do_sample=True,
                temperature=0.7,
                seed=2,
                device=device,
                steering=steer_pos,
            )
            gens[("youm7", "masri", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                y7_gen_masri,
                36,
                do_sample=True,
                temperature=0.7,
                seed=3,
                device=device,
                steering=steer_neg,
            )
            gens[("own", "msa", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                own_msa_p,
                36,
                do_sample=True,
                temperature=0.7,
                seed=4,
                device=device,
                steering=steer_pos,
            )
            gens[("own", "masri", "sample_t0.7", kl_t)] = generate_continuations(
                model,
                tokenizer,
                own_masri_p,
                36,
                do_sample=True,
                temperature=0.7,
                seed=5,
                device=device,
                steering=steer_neg,
            )
            # Greedy on all 4 budgets for own prompts; KL=0 and KL=0.15 for Dial2MSA/Youm7.
            gens[("own", "msa", "greedy", kl_t)] = generate_continuations(
                model,
                tokenizer,
                own_msa_p,
                36,
                do_sample=False,
                device=device,
                steering=steer_pos,
            )
            gens[("own", "masri", "greedy", kl_t)] = generate_continuations(
                model,
                tokenizer,
                own_masri_p,
                36,
                do_sample=False,
                device=device,
                steering=steer_neg,
            )
            if kl_t in (0.0, 0.15):
                gens[("dial2msa", "msa", "greedy", kl_t)] = generate_continuations(
                    model,
                    tokenizer,
                    d2m_gen_msa,
                    36,
                    do_sample=False,
                    device=device,
                    steering=steer_pos,
                )
                gens[("dial2msa", "masri", "greedy", kl_t)] = generate_continuations(
                    model,
                    tokenizer,
                    d2m_gen_masri,
                    36,
                    do_sample=False,
                    device=device,
                    steering=steer_neg,
                )
                gens[("youm7", "msa", "greedy", kl_t)] = generate_continuations(
                    model,
                    tokenizer,
                    y7_gen_msa,
                    36,
                    do_sample=False,
                    device=device,
                    steering=steer_pos,
                )
                gens[("youm7", "masri", "greedy", kl_t)] = generate_continuations(
                    model,
                    tokenizer,
                    y7_gen_masri,
                    36,
                    do_sample=False,
                    device=device,
                    steering=steer_neg,
                )
    finally:
        # Unload Gemma 3 and KL reference completely before loading Sentence-ALDi.
        del model, kl_ref
        unload_model()

    # Score all generated continuations with Sentence-ALDi.
    flat_texts: list[str] = []
    spans: dict[tuple[str, str, str, float], tuple[int, int]] = {}
    for key, tlist in gens.items():
        s0 = len(flat_texts)
        flat_texts.extend(tlist)
        spans[key] = (s0, len(flat_texts))
    aldi_all = score_sentence_aldi(flat_texts, device=device, batch_size=32)

    alpha_lookup = dict(alpha_schedule)
    macro_rows: list[dict[str, Any]] = []
    for (ds_name, side, mode, kl_t), (s0, s1) in spans.items():
        if ds_name == "own":
            continue
        scores = aldi_all[s0:s1]
        texts = gens[(ds_name, side, mode, kl_t)]
        if ds_name == "dial2msa":
            ids = [int(x) for x in d2m_gen_df["id"].tolist()]
        else:
            ids = [int(x) for x in youm7[f"{side}_groups"][:30]]
        for tid, sc, txt in zip(ids, scores, texts, strict=True):
            macro_rows.append(
                {
                    "dataset": ds_name,
                    "id": tid,
                    "side": side,
                    "mode": mode,
                    "kl_target": float(kl_t),
                    "alpha_v": round(float(alpha_lookup[kl_t]), 5),
                    "aldi_score": float(sc),
                    "is_empty": len(txt.strip()) == 0,
                }
            )
    macro_df = pd.DataFrame(macro_rows)
    caa_df = pd.DataFrame(caa_rows + exact_rows + ctrl_rows)

    # Summarize Pareto shifts at target KL budgets.
    pareto_summary: dict[str, Any] = {}
    sweep_df = caa_df[caa_df["record_type"] == "caa_sweep"]
    for ds_name in ("dial2msa", "youm7"):
        pareto_summary[ds_name] = {}
        for direction in ("msa_to_masri", "masri_to_msa"):
            sub = sweep_df[(sweep_df["dataset"] == ds_name) & (sweep_df["direction"] == direction)]
            kls = sub["kl_mean"].tolist()
            shs = sub["shift_mean"].tolist()
            pareto_summary[ds_name][direction] = {
                f"kl_{b:.2f}": round(_interpolate_at_kl(kls, shs, b), 4) for b in KL_BUDGETS
            }

    # Summarize antithetic controls (mean, 95th percentile, max) vs CAA at KL≈0.15.
    controls_summary: dict[str, Any] = {}
    caa_sub_df = caa_df[caa_df["record_type"] == "caa_exact_kl015_subset"]
    caa_full_df = caa_df[caa_df["record_type"] == "caa_exact_kl015"]
    for ds_name in ("dial2msa", "youm7"):
        controls_summary[ds_name] = {}
        for direction in ("msa_to_masri", "masri_to_msa"):
            entry: dict[str, Any] = {}
            cf = caa_full_df[
                (caa_full_df["dataset"] == ds_name) & (caa_full_df["direction"] == direction)
            ].iloc[0]
            cs = caa_sub_df[
                (caa_sub_df["dataset"] == ds_name) & (caa_sub_df["direction"] == direction)
            ].iloc[0]
            entry["caa_full"] = {
                "mean": float(cf["shift_mean"]),
                "ci95": [float(cf["shift_ci95_low"]), float(cf["shift_ci95_high"])],
                "lowpo_min": float(cf["lowpo_min"]),
                "lowpo_dropped_en": str(cf["lowpo_dropped_en"]),
                "kl_mean": float(cf["kl_mean"]),
            }
            entry["caa_subset"] = {
                "mean": float(cs["shift_mean"]),
                "ci95": [float(cs["shift_ci95_low"]), float(cs["shift_ci95_high"])],
            }
            for c_type in ("ctrl_random", "ctrl_msa_split"):
                sub_c = caa_df[
                    (caa_df["record_type"] == c_type)
                    & (caa_df["dataset"] == ds_name)
                    & (caa_df["direction"] == direction)
                ]
                vals = sub_c["shift_mean"].to_numpy(dtype=np.float64)
                entry[c_type] = {
                    "n_runs": len(vals),
                    "mean": round(float(vals.mean()), 4),
                    "p95": round(float(np.quantile(vals, 0.95)), 4),
                    "max": round(float(vals.max()), 4),
                    "kl_mean_avg": round(float(sub_c["kl_mean"].mean()), 4),
                }
            controls_summary[ds_name][direction] = entry

    # Summarize macro Sentence-ALDi across KL budgets.
    macro_summary: dict[str, Any] = {}
    for ds_name in ("dial2msa", "youm7"):
        macro_summary[ds_name] = {}
        for mode in ("sample_t0.7", "greedy"):
            m_sub = macro_df[(macro_df["dataset"] == ds_name) & (macro_df["mode"] == mode)]
            if m_sub.empty:
                continue
            entries: list[dict[str, Any]] = []
            for kl_t in sorted(m_sub["kl_target"].unique()):
                k_sub = m_sub[m_sub["kl_target"] == kl_t]
                msa_s = k_sub[k_sub["side"] == "msa"]["aldi_score"].to_numpy(dtype=np.float64)
                masri_s = k_sub[k_sub["side"] == "masri"]["aldi_score"].to_numpy(dtype=np.float64)
                entries.append(
                    {
                        "kl_target": float(kl_t),
                        "alpha_v": round(float(alpha_lookup[float(kl_t)]), 5),
                        "msa_aldi_mean": round(float(msa_s.mean()), 4),
                        "masri_aldi_mean": round(float(masri_s.mean()), 4),
                        "empty_rate": round(float(k_sub["is_empty"].mean()), 4),
                    }
                )
            macro_summary[ds_name][mode] = entries

    # Verdict Q1 check at KL≈0.15 (point > MSA-split p95 and CI low > 0, no hard abort).
    q1_checks: dict[str, Any] = {}
    for ds_name in ("dial2msa", "youm7"):
        for direction in ("msa_to_masri", "masri_to_msa"):
            e = controls_summary[ds_name][direction]
            p95 = e["ctrl_msa_split"]["p95"]
            cf = e["caa_full"]
            q1_checks[f"{ds_name}_{direction}"] = {
                "caa_mean": cf["mean"],
                "ci95_low": cf["ci95"][0],
                "lowpo_min": cf["lowpo_min"],
                "msa_split_p95": p95,
                "random_p95": e["ctrl_random"]["p95"],
                "clears_msa_split_p95": bool(cf["mean"] >= p95 and cf["ci95"][0] > 0.0),
            }

    own_steered_samples: list[dict[str, Any]] = []
    for k, p in enumerate(own_sel):
        for side, prompt_text in (("msa", own_msa_p[k]), ("masri", own_masri_p[k])):
            for mode in ("sample_t0.7", "greedy"):
                for kl_t, a_val in alpha_schedule:
                    key = ("own", side, mode, kl_t)
                    s0, _ = spans[key]
                    cont = gens[key][k]
                    own_steered_samples.append(
                        {
                            "id": p["id"],
                            "english": p["english"],
                            "side": side,
                            "mode": mode,
                            "kl_target": float(kl_t),
                            "alpha_v": round(float(a_val), 5),
                            "prompt": prompt_text,
                            "prompt_bw": buckwalter(prompt_text),
                            "continuation": cont,
                            "continuation_bw": buckwalter(cont),
                            "aldi_score": round(float(aldi_all[s0 + k]), 4),
                        }
                    )

    out_caa_pq.parent.mkdir(parents=True, exist_ok=True)
    caa_df.to_parquet(out_caa_pq, index=False)
    macro_df.to_parquet(out_macro_pq, index=False)

    summary: dict[str, Any] = {
        "model": GEMMA3[0],
        "revision": GEMMA3[1],
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_setting_pairs": len(setting_ar),
        "n_verdict_dial2msa": len(verdict_eval),
        "n_youm7_per_side": len(y7_msa_open),
        "selected_layer": l_star,
        "v_norm": round(v_norm_star, 2),
        "h_norm": round(h_norm_star, 2),
        "v_over_h": round(v_norm_star / max(1e-12, h_norm_star), 5),
        "n_cv_pairs": n_cv_pairs,
        "cv_profile": cv_profile,
        "alpha_targets": alpha_targets,
        "pareto_summary": pareto_summary,
        "controls_summary": controls_summary,
        "verdict_q1": q1_checks,
        "macro_summary": macro_summary,
        "own_steered_samples": own_steered_samples,
    }
    _save_atomic_json(out_summary, summary)
    progress_cache.unlink(missing_ok=True)
    return summary


# --------------------------------------------------------------------------- #
# 6. Checkpoint 3: DLA bypass decomposition (circuit routing vs. unembedding).
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _cache_word_bank_pre_norm(
    model: Any,
    tokenizer: Any,
    openings: list[str],
    words: list[str],
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Cache exact pre-FinalNorm residual state h_L at each prefix-deduplicated target step."""
    backbone, _, _ = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    open_toks = [tokenizer.encode(op, add_special_tokens=True) for op in openings]
    word_toks = [tokenizer.encode(" " + w, add_special_tokens=False) for w in words]

    prefix_targets: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for wi, w_ids in enumerate(word_toks):
        for k, tok_id in enumerate(w_ids):
            prefix_targets.setdefault(tuple(w_ids[:k]), []).append((wi, tok_id))

    seqs: list[list[int]] = []
    meta: list[tuple[int, tuple[int, ...], int]] = []  # (op_idx, prefix, last_pos)
    for oi, o_ids in enumerate(open_toks):
        for prefix in prefix_targets:
            seqs.append(o_ids + list(prefix))
            meta.append((oi, prefix, len(o_ids) + len(prefix) - 1))

    caught: dict[str, torch.Tensor] = {}

    def _grab_pre_norm(_module: Any, _inputs: Any, output: Any) -> None:
        caught["h"] = (output[0] if isinstance(output, tuple) else output).detach()

    h_pre_slots: list[torch.Tensor | None] = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    handle = backbone.layers[-1].register_forward_hook(_grab_pre_norm)  # type: ignore[index]
    try:
        for idx in range(0, len(order), batch_size):
            chunk = order[idx : idx + batch_size]
            max_len = max(len(seqs[i]) for i in chunk)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), max_len), dtype=torch.long)
            for row, si in enumerate(chunk):
                s = seqs[si]
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[row, : len(s)] = 1
            backbone(
                input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
            )
            last_pos = torch.tensor([meta[si][2] for si in chunk], device=device, dtype=torch.long)
            h_last = caught["h"][torch.arange(len(chunk), device=device), last_pos].cpu()
            for row, si in enumerate(chunk):
                h_pre_slots[si] = h_last[row]
    finally:
        handle.remove()

    h_pre = torch.stack([t for t in h_pre_slots if t is not None], dim=0)
    cache: dict[str, Any] = {
        "h_pre": h_pre,
        "meta": meta,
        "prefix_targets": prefix_targets,
        "n_openings": len(openings),
        "n_words": len(words),
    }
    cache["base_logp"] = score_word_bank_dla_direct(model, cache, None, device=device)
    return cache


def _slice_pre_norm_cache(cache: dict[str, Any], n_openings: int) -> dict[str, Any]:
    """Slice a pre-FinalNorm cache down to the first `n_openings` openings with zero compute."""
    meta_all: list[tuple[int, tuple[int, ...], int]] = cache["meta"]
    keep = [i for i, (oi, _, _) in enumerate(meta_all) if oi < n_openings]
    idx = torch.tensor(keep, dtype=torch.long)
    return {
        "h_pre": cache["h_pre"][idx],
        "meta": [meta_all[i] for i in keep],
        "prefix_targets": cache["prefix_targets"],
        "n_openings": n_openings,
        "n_words": int(cache["n_words"]),
        "base_logp": cache["base_logp"][:n_openings],
    }


@torch.no_grad()
def score_word_bank_dla_direct(
    model: Any,
    pre_norm_cache: dict[str, Any],
    delta: torch.Tensor | None,
    device: str = "cuda",
    chunk_size: int = 64,
) -> np.ndarray:
    """Direct-unembedding-bypass log P_direct(" " + w | opening) via exact FinalNorm + lm_head."""
    backbone, lm_head, softcap = text_backbone(model)
    h_pre: torch.Tensor = pre_norm_cache["h_pre"]
    meta: list[tuple[int, tuple[int, ...], int]] = pre_norm_cache["meta"]
    prefix_targets: dict[tuple[int, ...], list[tuple[int, int]]] = pre_norm_cache["prefix_targets"]
    logp = np.zeros((int(pre_norm_cache["n_openings"]), int(pre_norm_cache["n_words"])), np.float64)

    use_delta = delta is not None and float(delta.abs().max().item()) > 0.0
    delta_dev: torch.Tensor | None = (
        delta.to(device=device, dtype=h_pre.dtype) if (use_delta and delta is not None) else None
    )
    for c0 in range(0, len(h_pre), chunk_size):
        c1 = min(c0 + chunk_size, len(h_pre))
        h_chunk = h_pre[c0:c1].to(device)
        if delta_dev is not None:
            h_chunk = h_chunk + delta_dev
        h_normed = backbone.norm(h_chunk)  # type: ignore[operator]
        lp = F.log_softmax(_apply_lm_head(h_normed, lm_head, softcap), dim=-1)
        for row in range(c1 - c0):
            oi, prefix, _ = meta[c0 + row]
            targets = prefix_targets[prefix]
            tgt_ids = torch.tensor([t for _, t in targets], device=device, dtype=torch.long)
            vals = lp[row, tgt_ids].cpu().numpy()
            for (wi, _), v in zip(targets, vals, strict=True):
                logp[oi, wi] += float(v)
    return logp


def _bootstrap_ratio_ci(
    num: np.ndarray, den: np.ndarray, n_boot: int = 2_000, seed: int = 0
) -> tuple[float, float, float]:
    """Ratio-of-means point estimate and paired-bootstrap 95% CI."""
    den_mean = float(den.mean())
    if abs(den_mean) < 1e-8:
        return float("nan"), float("nan"), float("nan")
    point = float(num.mean()) / den_mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    nm = num[idx].mean(axis=1)
    dm = den[idx].mean(axis=1)
    valid = np.abs(dm) >= 1e-8
    if int(valid.sum()) == 0:
        return point, float("nan"), float("nan")
    ratios = nm[valid] / dm[valid]
    low, high = np.quantile(ratios, [0.025, 0.975])
    return point, float(low), float(high)


def _pack_dla_arrays(
    tot_i: np.ndarray, dir_i: np.ndarray, n_boot: int = 2_000, seed: int = 0
) -> dict[str, Any]:
    ind_i = tot_i - dir_i
    tm, tlo, thi = _bootstrap_mean_ci(tot_i, n_boot=n_boot, seed=seed)
    dm, dlo, dhi = _bootstrap_mean_ci(dir_i, n_boot=n_boot, seed=seed)
    im, ilo, ihi = _bootstrap_mean_ci(ind_i, n_boot=n_boot, seed=seed)
    fm, flo, fhi = _bootstrap_ratio_ci(ind_i, tot_i, n_boot=n_boot, seed=seed)
    return {
        "n_obs": len(tot_i),
        "delta_total": round(tm, 6),
        "total_ci95_low": round(tlo, 6),
        "total_ci95_high": round(thi, 6),
        "delta_direct": round(dm, 6),
        "direct_ci95_low": round(dlo, 6),
        "direct_ci95_high": round(dhi, 6),
        "delta_indirect": round(im, 6),
        "indirect_ci95_low": round(ilo, 6),
        "indirect_ci95_high": round(ihi, 6),
        "indirect_frac": round(fm, 6) if np.isfinite(fm) else float("nan"),
        "frac_ci95_low": round(flo, 6) if np.isfinite(flo) else float("nan"),
        "frac_ci95_high": round(fhi, 6) if np.isfinite(fhi) else float("nan"),
    }


def _summarize_dla_pair(
    total_st_diff: np.ndarray,
    direct_st_diff: np.ndarray,
    base_diff: np.ndarray,
    sign: float,
) -> dict[str, Any]:
    tot_i = (sign * (total_st_diff - base_diff)).mean(axis=1)
    dir_i = (sign * (direct_st_diff - base_diff)).mean(axis=1)
    return _pack_dla_arrays(tot_i, dir_i)


def _summarize_dla_bidir(
    tot_m2e: np.ndarray,
    dir_m2e: np.ndarray,
    base_m2e: np.ndarray,
    tot_e2m: np.ndarray,
    dir_e2m: np.ndarray,
    base_e2m: np.ndarray,
    paired: bool = True,
) -> dict[str, Any]:
    t_m = (tot_m2e - base_m2e).mean(axis=1)
    d_m = (dir_m2e - base_m2e).mean(axis=1)
    t_e = -(tot_e2m - base_e2m).mean(axis=1)
    d_e = -(dir_e2m - base_e2m).mean(axis=1)
    if paired and len(t_m) == len(t_e):
        return _pack_dla_arrays(0.5 * (t_m + t_e), 0.5 * (d_m + d_e))
    return _pack_dla_arrays(np.concatenate([t_m, t_e]), np.concatenate([d_m, d_e]))


def run_step3_dla(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 3 DLA bypass decomposition on primary gemma-3-4b-pt."""
    root = Path(root)
    out_csv = root / "notebooks/results/nb12/step3_dla.csv"
    out_summary = root / "notebooks/results/nb12/step3_summary.json"
    if out_csv.exists() and out_summary.exists() and not force:
        return json.loads(out_summary.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    step2 = json.loads((root / "notebooks/results/nb12/step2_summary.json").read_text("utf-8"))
    l_star = int(step2["selected_layer"])
    alpha_targets: dict[str, float] = step2["alpha_targets"]

    states_blob = torch.load(
        root / "data/raw/nb12/step2_setting_states.pt", map_location="cpu", weights_only=True
    )
    v_caa: torch.Tensor = states_blob["v_caa"]
    h_norm: torch.Tensor = states_blob["h_norm"]
    n_layers = int(v_caa.shape[0])

    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, _setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_eval = verdict_ar.iloc[:120].reset_index(drop=True)
    youm7 = sample_youm7_openings(root / "data/raw", n_per_side=80, seed=0)
    words12 = list(dict.fromkeys([w for msa, masri, _, _ in TEST_PAIRS_12 for w in (msa, masri)]))

    d2m_msa_open = verdict_eval["msa"].tolist()
    d2m_masri_open = verdict_eval["masri"].tolist()
    y7_msa_open = youm7["msa_openings"]
    y7_masri_open = youm7["masri_openings"]

    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=16.0)

    model, tokenizer = load_gemma(*GEMMA3, device=device, gpu_cap_gb=16.0)
    rows: list[dict[str, Any]] = []
    try:
        # 3a. Cache pre-FinalNorm residual states once for all held-out openings.
        cache_d2m_msa = _cache_word_bank_pre_norm(model, tokenizer, d2m_msa_open, words12, device)
        cache_d2m_masri = _cache_word_bank_pre_norm(
            model, tokenizer, d2m_masri_open, words12, device
        )
        cache_y7_msa = _cache_word_bank_pre_norm(model, tokenizer, y7_msa_open, words12, device)
        cache_y7_masri = _cache_word_bank_pre_norm(model, tokenizer, y7_masri_open, words12, device)

        cache_d2m_msa_50 = _slice_pre_norm_cache(cache_d2m_msa, 50)
        cache_d2m_masri_50 = _slice_pre_norm_cache(cache_d2m_masri, 50)

        base_d2m_msa = _word_bank_pair_diffs(cache_d2m_msa["base_logp"], words12)
        base_d2m_masri = _word_bank_pair_diffs(cache_d2m_masri["base_logp"], words12)
        base_d2m_msa_50 = base_d2m_msa[:50]
        base_d2m_masri_50 = base_d2m_masri[:50]
        base_y7_msa = _word_bank_pair_diffs(cache_y7_msa["base_logp"], words12)
        base_y7_masri = _word_bank_pair_diffs(cache_y7_masri["base_logp"], words12)

        def _eval_dla_config(
            mdl: Any,
            sweep_type: str,
            layer_idx: int,
            dataset: str,
            kl_label: str,
            alpha_v: float,
            ops_msa: list[str],
            ops_masri: list[str],
            c_msa: dict[str, Any],
            c_masri: dict[str, Any],
            b_msa: np.ndarray,
            b_masri: np.ndarray,
            paired: bool,
        ) -> list[dict[str, Any]]:
            delta = v_caa[layer_idx] * alpha_v
            vn = float(v_caa[layer_idx].norm().item())
            hn = float(h_norm[layer_idx].item())
            alpha_h = alpha_v * vn / max(1e-12, hn)

            with steering_context(mdl, layer_idx, delta):
                tot_m2e = _word_bank_pair_diffs(
                    score_word_bank(mdl, tokenizer, ops_msa, words12, device, 64), words12
                )
            with steering_context(mdl, layer_idx, -delta):
                tot_e2m = _word_bank_pair_diffs(
                    score_word_bank(mdl, tokenizer, ops_masri, words12, device, 64), words12
                )
            dir_m2e = _word_bank_pair_diffs(
                score_word_bank_dla_direct(mdl, c_msa, delta, device=device), words12
            )
            dir_e2m = _word_bank_pair_diffs(
                score_word_bank_dla_direct(mdl, c_masri, -delta, device=device), words12
            )

            common = {
                "sweep_type": sweep_type,
                "layer": int(layer_idx),
                "dataset": dataset,
                "kl_target": kl_label,
                "alpha_v": round(float(alpha_v), 5),
                "alpha_h": round(float(alpha_h), 6),
            }
            return [
                {
                    **common,
                    "direction": "msa_to_masri",
                    **_summarize_dla_pair(tot_m2e, dir_m2e, b_msa, 1.0),
                },
                {
                    **common,
                    "direction": "masri_to_msa",
                    **_summarize_dla_pair(tot_e2m, dir_e2m, b_masri, -1.0),
                },
                {
                    **common,
                    "direction": "bidirectional",
                    **_summarize_dla_bidir(
                        tot_m2e, dir_m2e, b_msa, tot_e2m, dir_e2m, b_masri, paired=paired
                    ),
                },
            ]

        # 3b. Full depth sweep (L0..L33) at natural alpha_v=1.0 on Dial2MSA (n=50 pairs).
        for layer_idx in range(n_layers):
            rows.extend(
                _eval_dla_config(
                    model,
                    "depth_alpha1",
                    layer_idx,
                    "dial2msa",
                    "alpha1",
                    1.0,
                    d2m_msa_open[:50],
                    d2m_masri_open[:50],
                    cache_d2m_msa_50,
                    cache_d2m_masri_50,
                    base_d2m_msa_50,
                    base_d2m_masri_50,
                    paired=True,
                )
            )

        # 3c. Verdict Q2 at l* on full Dial2MSA (n=120) across KL budgets + Youm7 OOD (KL=0.15).
        for kl_label in ("0.05", "0.15", "0.30"):
            rows.extend(
                _eval_dla_config(
                    model,
                    "lstar_kl",
                    l_star,
                    "dial2msa",
                    kl_label,
                    float(alpha_targets[kl_label]),
                    d2m_msa_open,
                    d2m_masri_open,
                    cache_d2m_msa,
                    cache_d2m_masri,
                    base_d2m_msa,
                    base_d2m_masri,
                    paired=True,
                )
            )
        rows.extend(
            _eval_dla_config(
                model,
                "lstar_kl",
                l_star,
                "youm7",
                "0.15",
                float(alpha_targets["0.15"]),
                y7_msa_open,
                y7_masri_open,
                cache_y7_msa,
                cache_y7_masri,
                base_y7_msa,
                base_y7_masri,
                paired=False,
            )
        )
    finally:
        del model
        unload_model()

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    partial_csv = out_csv.with_suffix(".partial.csv")
    df.to_csv(partial_csv, index=False)
    partial_csv.replace(out_csv)

    # Structured summary.
    depth_bi = df[(df["sweep_type"] == "depth_alpha1") & (df["direction"] == "bidirectional")]
    last_row = depth_bi[depth_bi["layer"] == n_layers - 1].iloc[0]
    peak_ind_row = depth_bi.loc[depth_bi["delta_indirect"].idxmax()]
    valid_frac = depth_bi[depth_bi["delta_total"].abs() >= 0.5]
    peak_frac_row = valid_frac.loc[valid_frac["indirect_frac"].idxmax()]

    def _row_dict(r: pd.Series) -> dict[str, Any]:
        return {
            "layer": int(r["layer"]),
            "dataset": str(r["dataset"]),
            "direction": str(r["direction"]),
            "kl_target": str(r["kl_target"]),
            "alpha_v": float(r["alpha_v"]),
            "delta_total": float(r["delta_total"]),
            "delta_direct": float(r["delta_direct"]),
            "delta_indirect": float(r["delta_indirect"]),
            "indirect_frac": float(r["indirect_frac"]),
            "frac_ci95": [float(r["frac_ci95_low"]), float(r["frac_ci95_high"])],
        }

    lstar_kl_df = df[df["sweep_type"] == "lstar_kl"]
    verdict_q2: dict[str, Any] = {}
    for ds_name in ("dial2msa", "youm7"):
        for direction in ("msa_to_masri", "masri_to_msa", "bidirectional"):
            r = lstar_kl_df[
                (lstar_kl_df["dataset"] == ds_name)
                & (lstar_kl_df["kl_target"] == "0.15")
                & (lstar_kl_df["direction"] == direction)
            ].iloc[0]
            info = _row_dict(r)
            info["clears_025"] = bool(
                np.isfinite(info["indirect_frac"])
                and info["indirect_frac"] >= 0.25
                and info["frac_ci95"][0] > 0.0
            )
            verdict_q2[f"{ds_name}_{direction}"] = info

    lstar_by_kl: dict[str, Any] = {}
    for kl_label in ("0.05", "0.15", "0.30"):
        r = lstar_kl_df[
            (lstar_kl_df["dataset"] == "dial2msa")
            & (lstar_kl_df["kl_target"] == kl_label)
            & (lstar_kl_df["direction"] == "bidirectional")
        ].iloc[0]
        lstar_by_kl[kl_label] = _row_dict(r)

    summary: dict[str, Any] = {
        "model": GEMMA3[0],
        "revision": GEMMA3[1],
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_layers": n_layers,
        "selected_layer": l_star,
        "l_last_sanity": _row_dict(last_row),
        "depth_peak_indirect": _row_dict(peak_ind_row),
        "depth_peak_indirect_frac": _row_dict(peak_frac_row),
        "verdict_q2_at_kl015": verdict_q2,
        "lstar_by_kl_budget": lstar_by_kl,
    }
    _save_atomic_json(out_summary, summary)
    return summary


# --------------------------------------------------------------------------- #
# 7. Checkpoint 4: SAE clamping vs. CAA, dark matter, and Scope 1 vs. Scope 2.
# --------------------------------------------------------------------------- #
SCOPE2_STEP4_SPECS: dict[int, str] = {
    17: "resid_post/layer_17_width_16k_l0_medium/params.safetensors",
    19: "resid_post_all/layer_19_width_16k_l0_big/params.safetensors",
    22: "resid_post/layer_22_width_16k_l0_medium/params.safetensors",
    29: "resid_post/layer_29_width_16k_l0_medium/params.safetensors",
}
SCOPE1_STEP4_SPECS: dict[int, str] = {
    12: "layer_12/width_16k/average_l0_82/params.npz",
    17: "layer_17/width_16k/average_l0_77/params.npz",
}
SAE_TOP_KS: tuple[int, ...] = (1, 4, 16, 64)
SAE_ALPHA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.5, 4.0)


@torch.no_grad()
def collect_multi_layer_token_activations(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    layers: tuple[int, ...],
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> tuple[dict[int, torch.Tensor], list[int]]:
    """Collect non-<bos>, non-padding per-token activations across multiple layers in one pass."""
    backbone, _, _ = text_backbone(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]
    chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    counts: list[int] = []

    caught: dict[int, torch.Tensor] = {}
    handles = []
    for layer in layers:

        def _make_hook(idx: int) -> Any:
            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                caught[idx] = (output[0] if isinstance(output, tuple) else output).detach()

            return _hook

        handles.append(backbone.layers[layer].register_forward_hook(_make_hook(layer)))  # type: ignore[index]

    try:
        for start in range(0, len(encoded), batch_size):
            batch_seqs = encoded[start : start + batch_size]
            max_b = max(len(s) for s in batch_seqs)
            input_ids = torch.full((len(batch_seqs), max_b), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch_seqs), max_b), dtype=torch.long)
            for row, s in enumerate(batch_seqs):
                input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[row, : len(s)] = 1
            backbone(
                input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
            )
            for layer in layers:
                h = caught[layer].float().cpu()
                for row, s in enumerate(batch_seqs):
                    chunks[layer].append(h[row, 1 : len(s)])
            for s in batch_seqs:
                counts.append(max(0, len(s) - 1))
    finally:
        for handle in handles:
            handle.remove()

    return {layer: torch.cat(chunks[layer], dim=0) for layer in layers}, counts


@torch.no_grad()
def decompose_caa_with_sae(
    sae: JumpReLUSAE,
    tok_masri: torch.Tensor,
    cnt_masri: list[int],
    tok_msa: torch.Tensor,
    cnt_msa: list[int],
    top_ks: tuple[int, ...] = SAE_TOP_KS,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Encode per-token states first, pool per sentence, and split v_CAA = v_SAE-all + v_SAE-err."""
    n_lat = int(sae.b_enc.shape[0])

    def _pass(toks: torch.Tensor, counts: list[int]) -> dict[str, Any]:
        n_texts = len(counts)
        sent_ids = torch.repeat_interleave(
            torch.arange(n_texts, dtype=torch.long), torch.tensor(counts, dtype=torch.long)
        )
        d_model = int(toks.shape[1])
        x_pool = torch.zeros((n_texts, d_model), dtype=torch.float32)
        f_pool = torch.zeros((n_texts, n_lat), dtype=torch.float32)
        x_mean = toks.mean(dim=0)
        tot_var_sum = 0.0
        mse_sum = 0.0
        l0_sum = 0.0
        for i in range(0, len(toks), batch_size):
            xb = toks[i : i + batch_size]
            acts = sae.encode(xb).float()
            rec = sae.decode(acts).float().cpu()
            l0_sum += float((acts > 0).sum().item())
            mse_sum += float(((xb - rec) ** 2).sum().item())
            tot_var_sum += float(((xb - x_mean) ** 2).sum().item())
            x_pool.index_add_(0, sent_ids[i : i + batch_size], xb)
            f_pool.index_add_(0, sent_ids[i : i + batch_size], acts.cpu())
        denom = torch.tensor(counts, dtype=torch.float32).unsqueeze(1).clamp(min=1.0)
        fvu = mse_sum / max(1e-12, tot_var_sum)
        return {
            "x_pool": x_pool / denom,
            "f_pool": f_pool / denom,
            "l0": l0_sum / max(1, len(toks)),
            "fvu": fvu,
            "r2": 1.0 - fvu,
        }

    pos = _pass(tok_masri, cnt_masri)
    neg = _pass(tok_msa, cnt_msa)
    v_caa = pos["x_pool"].mean(dim=0) - neg["x_pool"].mean(dim=0)
    mu_pos = pos["f_pool"].mean(dim=0)
    mu_neg = neg["f_pool"].mean(dim=0)
    delta_f = mu_pos - mu_neg
    w_dec_cpu = sae.w_dec.float().cpu()
    v_sae_all = delta_f @ w_dec_cpu
    v_sae_err = v_caa - v_sae_all

    var_pos = pos["f_pool"].var(dim=0, correction=1)
    var_neg = neg["f_pool"].var(dim=0, correction=1)
    cohens_d = (mu_pos - mu_neg) / torch.sqrt(0.5 * (var_pos + var_neg) + 1e-8)
    order = torch.argsort(cohens_d.abs(), descending=True)

    top_k_vecs: dict[int, torch.Tensor] = {}
    for k in top_ks:
        kk = min(k, n_lat)
        idx_k = order[:kk]
        top_k_vecs[k] = (delta_f[idx_k].unsqueeze(1) * w_dec_cpu[idx_k]).sum(dim=0)

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float((a @ b).item() / (na * nb))

    v_sq = max(1e-12, float((v_caa @ v_caa).item()))
    proj_all = float((v_sae_all @ v_caa).item() / v_sq)
    proj_err = float((v_sae_err @ v_caa).item() / v_sq)
    metrics = {
        "v_norm": round(float(v_caa.norm().item()), 4),
        "sae_all_norm": round(float(v_sae_all.norm().item()), 4),
        "sae_err_norm": round(float(v_sae_err.norm().item()), 4),
        "cos_all": round(_cos(v_sae_all, v_caa), 4),
        "cos_err": round(_cos(v_sae_err, v_caa), 4),
        "cos_all_err": round(_cos(v_sae_all, v_sae_err), 4),
        "proj_all": round(proj_all, 6),
        "proj_err": round(proj_err, 6),
        "l0_msa": round(float(neg["l0"]), 2),
        "l0_masri": round(float(pos["l0"]), 2),
        "fvu_msa": round(float(neg["fvu"]), 6),
        "fvu_masri": round(float(pos["fvu"]), 6),
        "r2_msa": round(float(neg["r2"]), 6),
        "r2_masri": round(float(pos["r2"]), 6),
        "n_abs_d_gt_05": int((cohens_d.abs() > 0.5).sum().item()),
        "n_pos_gt_05": int((cohens_d > 0.5).sum().item()),
        "n_neg_gt_05": int((cohens_d < -0.5).sum().item()),
    }
    return {
        "v_caa": v_caa,
        "v_sae_all": v_sae_all,
        "v_sae_err": v_sae_err,
        "delta_f": delta_f,
        "mu_masri": mu_pos,
        "mu_msa": mu_neg,
        "cohens_d": cohens_d,
        "top_k_vecs": top_k_vecs,
        "metrics": metrics,
    }


def _safe_bw(token_text: str) -> str:
    has_ar = any("\u0600" <= ch <= "\u06ff" for ch in token_text)
    return buckwalter(token_text.strip()) if has_ar else ""


@torch.no_grad()
def build_feature_cards(
    model: Any,
    tokenizer: Any,
    sae: JumpReLUSAE,
    layer: int,
    decomp: dict[str, Any],
    own_pairs: list[dict[str, Any]],
    ar_wiki: list[str],
    en_wiki: list[str],
    device: str = "cuda",
    n_pos: int = 8,
    n_neg: int = 4,
    max_len: int = 96,
) -> list[dict[str, Any]]:
    """Privacy-safe Feature Inspection Cards built strictly from own pairs and Wikipedia."""
    cohens_d: torch.Tensor = decomp["cohens_d"]
    delta_f: torch.Tensor = decomp["delta_f"]
    mu_masri: torch.Tensor = decomp["mu_masri"]
    mu_msa: torch.Tensor = decomp["mu_msa"]

    pos_idx = torch.argsort(cohens_d, descending=True)[:n_pos].tolist()
    neg_idx = torch.argsort(cohens_d, descending=False)[:n_neg].tolist()
    sel_meta: list[tuple[int, str]] = [(int(i), "masri") for i in pos_idx] + [
        (int(i), "msa") for i in neg_idx
    ]
    sel_idx = [i for i, _ in sel_meta]

    # Collect per-token activations on own prompts + cached Wikipedia snippets only.
    own_texts: list[str] = []
    own_refs: list[tuple[str, str]] = []
    for p in own_pairs:
        for side in ("msa", "masri"):
            own_texts.append(clean(p[side]))
            own_refs.append((str(p["id"]), side))

    all_texts = own_texts + ar_wiki + en_wiki
    tok_map, _counts = collect_multi_layer_token_activations(
        model, tokenizer, all_texts, (layer,), device=device, batch_size=16, max_len=max_len
    )
    tok_acts = tok_map[layer]

    # Decode individual token strings aligned with non-<bos> activations.
    tok_labels: list[tuple[str, str, str]] = []  # (source, ref, piece)
    n_own = len(own_texts)
    n_ar = len(ar_wiki)
    for ti, txt in enumerate(all_texts):
        ids = tokenizer.encode(txt, add_special_tokens=True)[:max_len][1:]
        if ti < n_own:
            pid, side = own_refs[ti]
            src, ref = "own", f"{pid}:{side}"
        elif ti < n_own + n_ar:
            src, ref = "ar_wiki", f"ar_w{ti - n_own}"
        else:
            src, ref = "en_wiki", f"en_w{ti - n_own - n_ar}"
        for tid in ids:
            tok_labels.append((src, ref, tokenizer.decode([tid])))

    # Encode selected latents across all privacy-safe tokens.
    sel_acts_chunks: list[torch.Tensor] = []
    for c0 in range(0, len(tok_acts), 512):
        acts_b = sae.encode(tok_acts[c0 : c0 + 512]).float()
        sel_acts_chunks.append(acts_b[:, sel_idx].cpu())
    sel_acts = torch.cat(sel_acts_chunks, dim=0)

    # Direct decoder-to-unembedding logit readout.
    _, lm_head, softcap = text_backbone(model)
    w_sel = sae.w_dec[sel_idx].to(device=device, dtype=next(lm_head.parameters()).dtype)
    logits_sel = _apply_lm_head(w_sel, lm_head, softcap).cpu()

    own_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "own"]
    ar_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "ar_wiki"]
    en_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "en_wiki"]

    def _top_toks(col: torch.Tensor, indices: list[int], limit: int) -> list[dict[str, Any]]:
        if not indices:
            return []
        vals = col[indices]
        k = min(limit, len(indices))
        top_v, top_p = torch.topk(vals, k)
        out: list[dict[str, Any]] = []
        for v, p_i in zip(top_v.tolist(), top_p.tolist(), strict=True):
            if v <= 0.0:
                continue
            _, ref, piece = tok_labels[indices[p_i]]
            out.append({"ref": ref, "token": piece, "bw": _safe_bw(piece), "act": round(v, 2)})
        return out

    cards: list[dict[str, Any]] = []
    for col_i, (lat_id, sign_lbl) in enumerate(sel_meta):
        top_pro = torch.topk(logits_sel[col_i], 5).indices.tolist()
        top_dem = torch.topk(logits_sel[col_i], 5, largest=False).indices.tolist()
        promoted = [
            {"token": tokenizer.decode([tid]), "bw": _safe_bw(tokenizer.decode([tid]))}
            for tid in top_pro
        ]
        demoted = [
            {"token": tokenizer.decode([tid]), "bw": _safe_bw(tokenizer.decode([tid]))}
            for tid in top_dem
        ]
        cards.append(
            {
                "layer": int(layer),
                "latent": int(lat_id),
                "sign": sign_lbl,
                "cohens_d": round(float(cohens_d[lat_id].item()), 4),
                "delta_f": round(float(delta_f[lat_id].item()), 4),
                "mean_masri": round(float(mu_masri[lat_id].item()), 4),
                "mean_msa": round(float(mu_msa[lat_id].item()), 4),
                "top_promoted": promoted,
                "top_demoted": demoted,
                "top_own_tokens": _top_toks(sel_acts[:, col_i], own_mask, 6),
                "top_ar_wiki_tokens": _top_toks(sel_acts[:, col_i], ar_mask, 4),
                "top_en_wiki_tokens": _top_toks(sel_acts[:, col_i], en_mask, 4),
            }
        )
    return cards


def _sweep_steering_vector_pareto(
    model: Any,
    tokenizer: Any,
    layer: int,
    vec: torch.Tensor,
    v_caa_norm: float,
    h_norm_l: float,
    kl_ref: dict[str, Any],
    d2m_msa: list[str],
    d2m_masri: list[str],
    base_msa: np.ndarray,
    base_masri: np.ndarray,
    words12: list[str],
    meta_common: dict[str, Any],
    device: str = "cuda",
    batch_size: int = 64,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sweep unit-normalized `vec` scaled as multiples of ||v_CAA||, plus natural 1.0 * vec."""
    vec_norm = float(vec.norm().item())
    if vec_norm < 1e-8 or v_caa_norm < 1e-8:
        return [], {
            "vec_norm": round(vec_norm, 4),
            "alpha_v_caa": {f"{b:.2f}": 0.0 for b in KL_BUDGETS},
            "bidirectional": {f"kl_{b:.2f}": 0.0 for b in KL_BUDGETS},
            "msa_to_masri": {f"kl_{b:.2f}": 0.0 for b in KL_BUDGETS},
            "masri_to_msa": {f"kl_{b:.2f}": 0.0 for b in KL_BUDGETS},
            "natural_scale": {"kl_mean": 0.0, "bidirectional": 0.0},
        }
    u_hat = vec / vec_norm
    rows: list[dict[str, Any]] = []
    kl_by_a: dict[float, float] = {}
    m2e_by_a: dict[float, float] = {}
    e2m_by_a: dict[float, float] = {}

    def _eval_one(alpha_caa: float, delta: torch.Tensor, rec_type: str) -> dict[str, Any]:
        is_zero = float(delta.abs().max().item()) == 0.0
        kl = (
            {"kl_ar": 0.0, "kl_en": 0.0, "kl_mean": 0.0}
            if is_zero
            else eval_neutral_kl(model, kl_ref, layer=layer, delta=delta, device=device)
        )
        if is_zero:
            st_m, st_e = base_msa, base_masri
        else:
            with steering_context(model, layer, delta):
                st_m = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, d2m_msa, words12, device, batch_size), words12
                )
            with steering_context(model, layer, -delta):
                st_e = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, d2m_masri, words12, device, batch_size),
                    words12,
                )
        s_m = _summarize_steered_shift(st_m, base_msa, 1.0)
        s_e = _summarize_steered_shift(st_e, base_masri, -1.0)
        bi_vals = 0.5 * ((st_m - base_msa).mean(axis=1) - (st_e - base_masri).mean(axis=1))
        bi_m, bi_lo, bi_hi = _bootstrap_mean_ci(bi_vals)
        scale_actual = float(delta.norm().item())
        row = {
            **meta_common,
            "layer": int(layer),
            "record_type": rec_type,
            "alpha_v_caa": round(float(alpha_caa), 5),
            "alpha_h": round(scale_actual / max(1e-12, h_norm_l), 6),
            "kl_ar": kl["kl_ar"],
            "kl_en": kl["kl_en"],
            "kl_mean": kl["kl_mean"],
            "shift_msa_to_masri": s_m["mean"],
            "shift_masri_to_msa": s_e["mean"],
            "shift_bidir": round(bi_m, 4),
            "bidir_ci95_low": round(bi_lo, 4),
            "bidir_ci95_high": round(bi_hi, 4),
        }
        rows.append(row)
        return row

    for a in SAE_ALPHA_GRID:
        r = _eval_one(a, u_hat * (a * v_caa_norm), "pareto_sweep")
        kl_by_a[a] = r["kl_mean"]
        m2e_by_a[a] = r["shift_msa_to_masri"]
        e2m_by_a[a] = r["shift_masri_to_msa"]

    # Adaptive guards so KL=0.05 and KL=0.30 are cleanly bracketed.
    if kl_by_a.get(0.5, 0.0) > 0.05:
        for extra_lo in (0.2, 0.08):
            r = _eval_one(extra_lo, u_hat * (extra_lo * v_caa_norm), "pareto_sweep")
            kl_by_a[extra_lo] = r["kl_mean"]
            m2e_by_a[extra_lo] = r["shift_msa_to_masri"]
            e2m_by_a[extra_lo] = r["shift_masri_to_msa"]
            if r["kl_mean"] <= 0.05:
                break
    if max(kl_by_a.values()) < 0.30:
        for extra_hi in (6.0, 10.0):
            r = _eval_one(extra_hi, u_hat * (extra_hi * v_caa_norm), "pareto_sweep")
            kl_by_a[extra_hi] = r["kl_mean"]
            m2e_by_a[extra_hi] = r["shift_msa_to_masri"]
            e2m_by_a[extra_hi] = r["shift_masri_to_msa"]
            if r["kl_mean"] >= 0.30:
                break

    nat_r = _eval_one(vec_norm / v_caa_norm, vec, "natural_scale")

    alphas_s = sorted(kl_by_a)
    kls_s = [kl_by_a[a] for a in alphas_s]
    m2e_s = [m2e_by_a[a] for a in alphas_s]
    e2m_s = [e2m_by_a[a] for a in alphas_s]
    bi_s = [0.5 * (m2e_by_a[a] + e2m_by_a[a]) for a in alphas_s]
    return rows, {
        "vec_norm": round(vec_norm, 4),
        "alpha_v_caa": {
            f"{b:.2f}": round(_interpolate_at_kl(kls_s, alphas_s, b), 5) for b in KL_BUDGETS
        },
        "bidirectional": {
            f"kl_{b:.2f}": round(_interpolate_at_kl(kls_s, bi_s, b), 4) for b in KL_BUDGETS
        },
        "msa_to_masri": {
            f"kl_{b:.2f}": round(_interpolate_at_kl(kls_s, m2e_s, b), 4) for b in KL_BUDGETS
        },
        "masri_to_msa": {
            f"kl_{b:.2f}": round(_interpolate_at_kl(kls_s, e2m_s, b), 4) for b in KL_BUDGETS
        },
        "natural_scale": {
            "alpha_v_caa": round(vec_norm / v_caa_norm, 5),
            "kl_mean": nat_r["kl_mean"],
            "bidirectional": nat_r["shift_bidir"],
        },
    }


def _eval_methods_for_model(
    model_label: str,
    model_spec: tuple[str, str],
    n_layers_model: int,
    sae_repo: str,
    layer_specs: dict[int, str],
    method_map: dict[int, tuple[str, ...]],
    gpu_cap_gb: float,
    setting_ar: pd.DataFrame,
    d2m_msa_60: list[str],
    d2m_masri_60: list[str],
    y7_msa_50: list[str],
    y7_masri_50: list[str],
    ar_wiki: list[str],
    en_wiki: list[str],
    own_pairs: list[dict[str, Any]],
    words12: list[str],
    feature_card_layers: tuple[int, ...],
    ood_layer: int | None,
    decomp_save_path: Path | None,
    progress: dict[str, Any],
    progress_cache: Path,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    repo_id, revision = model_spec
    layers_sorted = tuple(sorted(layer_specs))
    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=gpu_cap_gb)

    model, tokenizer = load_gemma(repo_id, revision, device=device, gpu_cap_gb=gpu_cap_gb)
    rows_out: list[dict[str, Any]] = []
    geom_out: dict[str, Any] = {}
    cards_out: dict[str, Any] = {}
    saved_decomp: dict[int, dict[str, Any]] = {}
    try:
        tok_masri, cnt_masri = collect_multi_layer_token_activations(
            model, tokenizer, setting_ar["masri"].tolist(), layers_sorted, device=device
        )
        tok_msa, cnt_msa = collect_multi_layer_token_activations(
            model, tokenizer, setting_ar["msa"].tolist(), layers_sorted, device=device
        )
        # Mean token norm per layer from setting tokens (consistent with Step 2).
        h_norms: dict[int, float] = {
            layer: float(
                0.5
                * (
                    tok_masri[layer].norm(dim=-1).mean().item()
                    + tok_msa[layer].norm(dim=-1).mean().item()
                )
            )
            for layer in layers_sorted
        }

        kl_ref = _prepare_neutral_kl_ref(
            model, tokenizer, ar_wiki[:25], en_wiki[:25], device=device
        )
        d2m_msa_30, d2m_masri_30 = d2m_msa_60[:30], d2m_masri_60[:30]
        base_d2m_msa_30 = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_msa_30, words12, device, 64), words12
        )
        base_d2m_masri_30 = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_masri_30, words12, device, 64), words12
        )

        # Decompose every layer sequentially (unloading each SAE after encoding).
        decomps: dict[int, dict[str, Any]] = {}
        for layer in layers_sorted:
            sae_file = layer_specs[layer]
            sae = load_jumprelu_sae(sae_repo, sae_file, device=device, dtype=torch.float32)
            try:
                dec = decompose_caa_with_sae(
                    sae, tok_masri[layer], cnt_masri, tok_msa[layer], cnt_msa, top_ks=SAE_TOP_KS
                )
                decomps[layer] = dec
                saved_decomp[layer] = {
                    "sae_file": sae_file,
                    "h_norm": h_norms[layer],
                    "v_caa": dec["v_caa"],
                    "v_sae_all": dec["v_sae_all"],
                    "v_sae_err": dec["v_sae_err"],
                    "delta_f": dec["delta_f"],
                    "mu_masri": dec["mu_masri"],
                    "mu_msa": dec["mu_msa"],
                    "cohens_d": dec["cohens_d"],
                    "metrics": dec["metrics"],
                }
                if layer in feature_card_layers:
                    cards_out[str(layer)] = build_feature_cards(
                        model,
                        tokenizer,
                        sae,
                        layer,
                        dec,
                        own_pairs,
                        ar_wiki[:40],
                        en_wiki[:40],
                        device=device,
                    )
            finally:
                del sae
                unload_model()

        if decomp_save_path is not None:
            decomp_save_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_pt = decomp_save_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": repo_id,
                    "revision": revision,
                    "sae_repo": sae_repo,
                    "layers": {
                        str(layer): {
                            "v_caa": d["v_caa"],
                            "v_sae_all": d["v_sae_all"],
                            "v_sae_err": d["v_sae_err"],
                            "delta_f": d["delta_f"],
                            "mu_masri": d["mu_masri"],
                            "mu_msa": d["mu_msa"],
                            "cohens_d": d["cohens_d"],
                            "h_norm": float(d["h_norm"]),
                            "sae_file": str(d["sae_file"]),
                        }
                        for layer, d in saved_decomp.items()
                    },
                },
                tmp_pt,
            )
            tmp_pt.replace(decomp_save_path)

        # Pareto sweeps per layer, checkpointed into progress_cache.
        p_key = f"{model_label}_layers"
        p_layers: dict[str, Any] = progress.setdefault(p_key, {})
        for layer in layers_sorted:
            l_key = str(layer)
            if l_key in p_layers:
                rows_out.extend(p_layers[l_key]["rows"])
                geom_out[l_key] = p_layers[l_key]["geom"]
                continue

            dec = decomps[layer]
            v_caa_l = dec["v_caa"]
            v_caa_norm = float(v_caa_l.norm().item())
            vec_by_method: dict[str, torch.Tensor] = {
                "caa": v_caa_l,
                "sae_all": dec["v_sae_all"],
                "sae_err": dec["v_sae_err"],
                **{f"sae_top_{k}": dec["top_k_vecs"][k] for k in SAE_TOP_KS},
            }
            l_rows: list[dict[str, Any]] = []
            method_summaries: dict[str, Any] = {}
            for m_name in method_map[layer]:
                meta_common = {
                    "model": model_label,
                    "sae_repo": sae_repo,
                    "sae_file": layer_specs[layer],
                    "depth_frac": round(layer / n_layers_model, 3),
                    "method": m_name,
                    "dataset": "dial2msa",
                }
                mr, ms = _sweep_steering_vector_pareto(
                    model,
                    tokenizer,
                    layer,
                    vec_by_method[m_name],
                    v_caa_norm,
                    h_norms[layer],
                    kl_ref,
                    d2m_msa_30,
                    d2m_masri_30,
                    base_d2m_msa_30,
                    base_d2m_masri_30,
                    words12,
                    meta_common,
                    device=device,
                    batch_size=64,
                )
                l_rows.extend(mr)
                method_summaries[m_name] = ms

            geom_entry = {
                "model": model_label,
                "layer": int(layer),
                "depth_frac": round(layer / n_layers_model, 3),
                "sae_repo": sae_repo,
                "sae_file": layer_specs[layer],
                "h_norm": round(h_norms[layer], 2),
                **dec["metrics"],
                "methods": method_summaries,
            }
            p_layers[l_key] = {"rows": l_rows, "geom": geom_entry}
            _save_atomic_json(progress_cache, progress)
            rows_out.extend(l_rows)
            geom_out[l_key] = geom_entry

        # Exact KL≈0.15 OOD check at ood_layer (Dial2MSA n=60 + Youm7 n=50/side).
        if ood_layer is not None:
            ood_key = f"{model_label}_ood_l{ood_layer}"
            if ood_key in progress:
                rows_out.extend(progress[ood_key]["rows"])
                geom_out["ood_lstar"] = progress[ood_key]["summary"]
            else:
                dec = decomps[ood_layer]
                v_caa_norm = float(dec["v_caa"].norm().item())
                base_d2m_msa_60 = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, d2m_msa_60, words12, device, 64), words12
                )
                base_d2m_masri_60 = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, d2m_masri_60, words12, device, 64), words12
                )
                base_y7_msa_50 = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, y7_msa_50, words12, device, 64), words12
                )
                base_y7_masri_50 = _word_bank_pair_diffs(
                    score_word_bank(model, tokenizer, y7_masri_50, words12, device, 64), words12
                )
                vec_lookup = {
                    "caa": dec["v_caa"],
                    "sae_all": dec["v_sae_all"],
                    "sae_err": dec["v_sae_err"],
                    "sae_top_16": dec["top_k_vecs"][16],
                }
                ood_rows: list[dict[str, Any]] = []
                ood_summary: dict[str, Any] = {}
                for m_name in ("caa", "sae_all", "sae_err", "sae_top_16"):
                    vec = vec_lookup[m_name]
                    vn = float(vec.norm().item())
                    a015 = float(geom_out[str(ood_layer)]["methods"][m_name]["alpha_v_caa"]["0.15"])
                    delta = (vec / max(1e-12, vn)) * (a015 * v_caa_norm)
                    kl = eval_neutral_kl(model, kl_ref, layer=ood_layer, delta=delta, device=device)
                    ood_summary[m_name] = {"alpha_v_caa": a015, "kl_mean": kl["kl_mean"]}
                    for ds_name, om, oe, bm, be, paired in (
                        (
                            "dial2msa",
                            d2m_msa_60,
                            d2m_masri_60,
                            base_d2m_msa_60,
                            base_d2m_masri_60,
                            True,
                        ),
                        ("youm7", y7_msa_50, y7_masri_50, base_y7_msa_50, base_y7_masri_50, False),
                    ):
                        with steering_context(model, ood_layer, delta):
                            st_m = _word_bank_pair_diffs(
                                score_word_bank(model, tokenizer, om, words12, device, 64), words12
                            )
                        with steering_context(model, ood_layer, -delta):
                            st_e = _word_bank_pair_diffs(
                                score_word_bank(model, tokenizer, oe, words12, device, 64), words12
                            )
                        s_m = _summarize_steered_shift(st_m, bm, 1.0)
                        s_e = _summarize_steered_shift(st_e, be, -1.0)
                        m_vals = (st_m - bm).mean(axis=1)
                        e_vals = -(st_e - be).mean(axis=1)
                        bi_vals = (
                            0.5 * (m_vals + e_vals)
                            if paired and len(m_vals) == len(e_vals)
                            else np.concatenate([m_vals, e_vals])
                        )
                        bi_m, bi_lo, bi_hi = _bootstrap_mean_ci(bi_vals)
                        ood_rows.append(
                            {
                                "model": model_label,
                                "sae_repo": sae_repo,
                                "sae_file": layer_specs[ood_layer],
                                "depth_frac": round(ood_layer / n_layers_model, 3),
                                "method": m_name,
                                "dataset": ds_name,
                                "layer": int(ood_layer),
                                "record_type": "ood_kl015",
                                "alpha_v_caa": round(a015, 5),
                                "alpha_h": round(
                                    float(delta.norm().item()) / max(1e-12, h_norms[ood_layer]), 6
                                ),
                                "kl_ar": kl["kl_ar"],
                                "kl_en": kl["kl_en"],
                                "kl_mean": kl["kl_mean"],
                                "shift_msa_to_masri": s_m["mean"],
                                "shift_masri_to_msa": s_e["mean"],
                                "shift_bidir": round(bi_m, 4),
                                "bidir_ci95_low": round(bi_lo, 4),
                                "bidir_ci95_high": round(bi_hi, 4),
                            }
                        )
                        ood_summary[m_name][ds_name] = {
                            "shift_bidir": round(bi_m, 4),
                            "ci95": [round(bi_lo, 4), round(bi_hi, 4)],
                            "msa_to_masri": s_m["mean"],
                            "masri_to_msa": s_e["mean"],
                        }
                progress[ood_key] = {"rows": ood_rows, "summary": ood_summary}
                _save_atomic_json(progress_cache, progress)
                rows_out.extend(ood_rows)
                geom_out["ood_lstar"] = ood_summary
    finally:
        del model
        unload_model()
    return rows_out, geom_out, cards_out


def run_step4_sae(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 4 SAE clamping, dark matter, and Scope 1 vs. 2 contrast."""
    root = Path(root)
    out_pq = root / "notebooks/results/nb12/step4_sae.parquet"
    out_summary = root / "notebooks/results/nb12/step4_summary.json"
    if out_pq.exists() and out_summary.exists() and not force:
        return json.loads(out_summary.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    step2 = json.loads((root / "notebooks/results/nb12/step2_summary.json").read_text("utf-8"))
    l_star = int(step2["selected_layer"])

    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_60 = verdict_ar.iloc[:60].reset_index(drop=True)
    youm7 = sample_youm7_openings(root / "data/raw", n_per_side=80, seed=0)
    ar_wiki = _load_ar_wiki_snippets(root / "data/raw/nb12/ar_wiki.json", n=100)
    en_df = load_en_register_pairs(root / "data/raw/nb12/en_register.json", n=300, seed=0)
    en_wiki = en_df["wiki"].tolist()
    own_pairs = json.loads(
        (root / "eval/prompts/msa-masri-pairs-v1.json").read_text(encoding="utf-8")
    )["pairs"]
    words12 = list(dict.fromkeys([w for msa, masri, _, _ in TEST_PAIRS_12 for w in (msa, masri)]))

    progress_cache = root / "data/raw/nb12/step4_progress_cache.json"
    progress: dict[str, Any] = (
        json.loads(progress_cache.read_text(encoding="utf-8"))
        if progress_cache.exists() and not force
        else {}
    )
    decomp_save = root / "data/raw/nb12/step4_sae_decomp.pt"

    # 4A. Primary Gemma 3 4B + Gemma Scope 2.
    g3_methods: dict[int, tuple[str, ...]] = {
        17: ("caa", "sae_all", "sae_err", "sae_top_16"),
        19: ("caa", "sae_all", "sae_err", "sae_top_1", "sae_top_4", "sae_top_16", "sae_top_64"),
        22: ("caa", "sae_all", "sae_err"),
        29: ("caa", "sae_all", "sae_err"),
    }
    rows_g3, geom_g3, cards_g3 = _eval_methods_for_model(
        model_label="gemma-3-4b-pt",
        model_spec=GEMMA3,
        n_layers_model=34,
        sae_repo=SCOPE2_REPO,
        layer_specs=SCOPE2_STEP4_SPECS,
        method_map=g3_methods,
        gpu_cap_gb=16.0,
        setting_ar=setting_ar,
        d2m_msa_60=verdict_60["msa"].tolist(),
        d2m_masri_60=verdict_60["masri"].tolist(),
        y7_msa_50=youm7["msa_openings"][:50],
        y7_masri_50=youm7["masri_openings"][:50],
        ar_wiki=ar_wiki,
        en_wiki=en_wiki,
        own_pairs=own_pairs,
        words12=words12,
        feature_card_layers=(17, 19),
        ood_layer=l_star,
        decomp_save_path=decomp_save,
        progress=progress,
        progress_cache=progress_cache,
        device=device,
    )

    # 4B. Contrast Gemma 2 2B + Gemma Scope 1 (depth-matched 2-layer contrast).
    g2_methods: dict[int, tuple[str, ...]] = {
        12: ("caa", "sae_all", "sae_err"),
        17: ("caa", "sae_all", "sae_err"),
    }
    rows_g2, geom_g2, _ = _eval_methods_for_model(
        model_label="gemma-2-2b",
        model_spec=GEMMA2,
        n_layers_model=26,
        sae_repo=SCOPE1_REPO,
        layer_specs=SCOPE1_STEP4_SPECS,
        method_map=g2_methods,
        gpu_cap_gb=8.0,
        setting_ar=setting_ar,
        d2m_msa_60=verdict_60["msa"].tolist(),
        d2m_masri_60=verdict_60["masri"].tolist(),
        y7_msa_50=youm7["msa_openings"][:50],
        y7_masri_50=youm7["masri_openings"][:50],
        ar_wiki=ar_wiki,
        en_wiki=en_wiki,
        own_pairs=own_pairs,
        words12=words12,
        feature_card_layers=(),
        ood_layer=None,
        decomp_save_path=None,
        progress=progress,
        progress_cache=progress_cache,
        device=device,
    )

    all_rows = rows_g3 + rows_g2
    df = pd.DataFrame(all_rows)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)

    def _contrast_row(geom: dict[str, Any], l_key: str) -> dict[str, Any]:
        g = geom[l_key]
        ms = g["methods"]
        return {
            "model": g["model"],
            "sae_repo": g["sae_repo"],
            "layer": g["layer"],
            "depth_frac": g["depth_frac"],
            "l0_msa": g["l0_msa"],
            "l0_masri": g["l0_masri"],
            "fvu_msa": g["fvu_msa"],
            "fvu_masri": g["fvu_masri"],
            "proj_all": g["proj_all"],
            "proj_err": g["proj_err"],
            "cos_all": g["cos_all"],
            "cos_err": g["cos_err"],
            "caa_kl015": ms["caa"]["bidirectional"]["kl_0.15"],
            "sae_all_kl015": ms["sae_all"]["bidirectional"]["kl_0.15"],
            "sae_err_kl015": ms["sae_err"]["bidirectional"]["kl_0.15"],
            "sae_all_nat_shift": ms["sae_all"]["natural_scale"]["bidirectional"],
            "sae_err_nat_shift": ms["sae_err"]["natural_scale"]["bidirectional"],
        }

    contrast_rows = [
        _contrast_row(geom_g2, "12"),
        _contrast_row(geom_g3, "17"),
        _contrast_row(geom_g3, "19"),
        _contrast_row(geom_g2, "17"),
        _contrast_row(geom_g3, "22"),
        _contrast_row(geom_g3, "29"),
    ]

    summary: dict[str, Any] = {
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "primary_model": GEMMA3[0],
        "contrast_model": GEMMA2[0],
        "selected_layer": l_star,
        "gemma3_layers": {k: v for k, v in geom_g3.items() if k != "ood_lstar"},
        "gemma3_ood_lstar": geom_g3.get("ood_lstar", {}),
        "gemma2_layers": geom_g2,
        "scope1_vs_scope2_contrast": contrast_rows,
        "feature_cards": cards_g3,
    }
    _save_atomic_json(out_summary, summary)
    progress_cache.unlink(missing_ok=True)
    return summary


# --------------------------------------------------------------------------- #
# 8. Checkpoint 5: 3-way register disentanglement & formal-English leakage.
# --------------------------------------------------------------------------- #
EN_REGISTER_PAIRS_10: tuple[tuple[str, str, str], ...] = (
    ("however", "tho", "however/tho"),
    ("going", "gonna", "going/gonna"),
    ("want", "wanna", "want/wanna"),
    ("very", "super", "very/super"),
    ("children", "kids", "children/kids"),
    ("understand", "get", "understand/get"),
    ("because", "cuz", "because/cuz"),
    ("yes", "yeah", "yes/yeah"),
    ("cannot", "cant", "cannot/cant"),
    ("hello", "hey", "hello/hey"),
)
OWN_EN_FORMAL_PROMPTS: tuple[tuple[str, str], ...] = (
    ("en01", "The committee announced that the infrastructure project will"),
    ("en02", "In recent decades, researchers have observed that"),
    ("en03", "According to the official report, the agreement was"),
    ("en04", "The university department plans to publish its findings"),
    ("en05", "Although the economic indicators appeared stable, analysts"),
    ("en06", "During the ceremony, the ambassador emphasized that"),
)
REGISTER_BUCKETS: tuple[str, ...] = ("sae_en_register", "sae_pan_colloq", "sae_eg_specific")


@torch.no_grad()
def _sae_cohens_d_vector(
    sae: JumpReLUSAE,
    tok_pos: torch.Tensor,
    cnt_pos: list[int],
    tok_neg: torch.Tensor,
    cnt_neg: list[int],
    batch_size: int = 512,
) -> torch.Tensor:
    """Encode tokens first, pool per text, and return full [n_lat] Cohen's d vector."""
    n_lat = int(sae.b_enc.shape[0])

    def _pool(toks: torch.Tensor, counts: list[int]) -> torch.Tensor:
        n_texts = len(counts)
        sent_ids = torch.repeat_interleave(
            torch.arange(n_texts, dtype=torch.long), torch.tensor(counts, dtype=torch.long)
        )
        pooled = torch.zeros((n_texts, n_lat), dtype=torch.float32)
        for i in range(0, len(toks), batch_size):
            acts = sae.encode(toks[i : i + batch_size]).float()
            pooled.index_add_(0, sent_ids[i : i + batch_size], acts.cpu())
        denom = torch.tensor(counts, dtype=torch.float32).unsqueeze(1).clamp(min=1.0)
        return pooled / denom

    f_pos = _pool(tok_pos, cnt_pos)
    f_neg = _pool(tok_neg, cnt_neg)
    mu_pos, mu_neg = f_pos.mean(dim=0), f_neg.mean(dim=0)
    var_pos = f_pos.var(dim=0, correction=1)
    var_neg = f_neg.var(dim=0, correction=1)
    return (mu_pos - mu_neg) / torch.sqrt(0.5 * (var_pos + var_neg) + 1e-8)


def partition_sae_register(
    delta_f: torch.Tensor,
    w_dec: torch.Tensor,
    cohens_d_ar: torch.Tensor,
    cohens_d_en: torch.Tensor,
    cohens_d_eg_lb: torch.Tensor,
    v_caa: torch.Tensor | None = None,
    en_thresh: float = 0.5,
    eg_thresh: float = 0.3,
) -> dict[str, Any]:
    """Exact disjoint & exhaustive 3-way partition of SAE latents into register/dialect buckets."""
    mask_en = (cohens_d_en.abs() > en_thresh) & ((cohens_d_ar * cohens_d_en) > 0)
    mask_eg = (
        (cohens_d_en.abs() <= en_thresh)
        & ((cohens_d_ar * cohens_d_eg_lb) > 0)
        & (cohens_d_eg_lb.abs() > eg_thresh)
    )
    mask_pan = ~(mask_en | mask_eg)

    df = delta_f.float().cpu()
    wd = w_dec.float().cpu()
    v_sae_all = df @ wd
    sae_sq = max(1e-12, float((v_sae_all @ v_sae_all).item()))
    caa_sq = max(1e-12, float((v_caa @ v_caa).item())) if v_caa is not None else 1.0

    masks = {
        "sae_en_register": mask_en,
        "sae_pan_colloq": mask_pan,
        "sae_eg_specific": mask_eg,
    }
    vecs: dict[str, torch.Tensor] = {}
    stats: dict[str, Any] = {}
    ar_strong = cohens_d_ar.abs() > 0.5
    ar_masri = cohens_d_ar > 0.5
    for name, m in masks.items():
        vb = (df * m.float()) @ wd
        vecs[name] = vb
        entry: dict[str, Any] = {
            "n_total": int(m.sum().item()),
            "n_ar_abs_gt_05": int((m & ar_strong).sum().item()),
            "n_ar_masri_gt_05": int((m & ar_masri).sum().item()),
            "vec_norm": round(float(vb.norm().item()), 4),
            "proj_on_sae_all": round(float((vb @ v_sae_all).item() / sae_sq), 6),
        }
        if v_caa is not None:
            entry["proj_on_caa"] = round(float((vb @ v_caa.float().cpu()).item() / caa_sq), 6)
        stats[name] = entry

    n_opp = int(
        ((cohens_d_en.abs() > en_thresh) & ((cohens_d_ar * cohens_d_en) <= 0) & ar_strong)
        .sum()
        .item()
    )
    return {
        "masks": masks,
        "vectors": vecs,
        "v_sae_all": v_sae_all,
        "stats": stats,
        "n_opposite_sign_en_ar05": n_opp,
    }


@torch.no_grad()
def _build_bucket_audit_cards(
    model: Any,
    tokenizer: Any,
    sae: JumpReLUSAE,
    layer: int,
    delta_f: torch.Tensor,
    d_ar: torch.Tensor,
    d_en: torch.Tensor,
    d_eg_lb: torch.Tensor,
    mask: torch.Tensor,
    own_pairs: list[dict[str, Any]],
    ar_wiki: list[str],
    en_wiki: list[str],
    device: str = "cuda",
    n_pos: int = 8,
    max_len: int = 96,
) -> list[dict[str, Any]]:
    """Privacy-safe token-audit cards for top Masri-positive latents inside `mask`."""
    cand = torch.nonzero(mask & (d_ar > 0), as_tuple=True)[0]
    if len(cand) == 0:
        return []
    scores = d_ar[cand]
    order = torch.argsort(scores, descending=True)[:n_pos]
    sel_idx = cand[order].tolist()

    own_texts: list[str] = []
    own_refs: list[tuple[str, str]] = []
    for p in own_pairs:
        for side in ("msa", "masri"):
            own_texts.append(clean(p[side]))
            own_refs.append((str(p["id"]), side))
    all_texts = own_texts + ar_wiki + en_wiki
    tok_map, _counts = collect_multi_layer_token_activations(
        model, tokenizer, all_texts, (layer,), device=device, batch_size=16, max_len=max_len
    )
    tok_acts = tok_map[layer]

    tok_labels: list[tuple[str, str, str]] = []
    n_own, n_ar = len(own_texts), len(ar_wiki)
    for ti, txt in enumerate(all_texts):
        ids = tokenizer.encode(txt, add_special_tokens=True)[:max_len][1:]
        if ti < n_own:
            pid, side = own_refs[ti]
            src, ref = "own", f"{pid}:{side}"
        elif ti < n_own + n_ar:
            src, ref = "ar_wiki", f"ar_w{ti - n_own}"
        else:
            src, ref = "en_wiki", f"en_w{ti - n_own - n_ar}"
        for tid in ids:
            tok_labels.append((src, ref, tokenizer.decode([tid])))

    sel_chunks: list[torch.Tensor] = []
    for c0 in range(0, len(tok_acts), 512):
        sel_chunks.append(sae.encode(tok_acts[c0 : c0 + 512]).float()[:, sel_idx].cpu())
    sel_acts = torch.cat(sel_chunks, dim=0)

    _, lm_head, softcap = text_backbone(model)
    w_sel = sae.w_dec[sel_idx].to(device=device, dtype=next(lm_head.parameters()).dtype)
    logits_sel = _apply_lm_head(w_sel, lm_head, softcap).cpu()

    own_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "own"]
    ar_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "ar_wiki"]
    en_mask = [i for i, (src, _, _) in enumerate(tok_labels) if src == "en_wiki"]

    def _top_toks(col: torch.Tensor, indices: list[int], limit: int) -> list[dict[str, Any]]:
        if not indices:
            return []
        vals = col[indices]
        top_v, top_p = torch.topk(vals, min(limit, len(indices)))
        out: list[dict[str, Any]] = []
        for v, p_i in zip(top_v.tolist(), top_p.tolist(), strict=True):
            if v <= 0.0:
                continue
            _, ref, piece = tok_labels[indices[p_i]]
            out.append({"ref": ref, "token": piece, "bw": _safe_bw(piece), "act": round(v, 2)})
        return out

    cards: list[dict[str, Any]] = []
    for col_i, lat_id in enumerate(sel_idx):
        top_pro = torch.topk(logits_sel[col_i], 5).indices.tolist()
        cards.append(
            {
                "layer": int(layer),
                "latent": int(lat_id),
                "d_ar": round(float(d_ar[lat_id].item()), 4),
                "d_en": round(float(d_en[lat_id].item()), 4),
                "d_eg_lb": round(float(d_eg_lb[lat_id].item()), 4),
                "delta_f": round(float(delta_f[lat_id].item()), 4),
                "top_promoted": [
                    {"token": tokenizer.decode([tid]), "bw": _safe_bw(tokenizer.decode([tid]))}
                    for tid in top_pro
                ],
                "top_own_tokens": _top_toks(sel_acts[:, col_i], own_mask, 6),
                "top_ar_wiki_tokens": _top_toks(sel_acts[:, col_i], ar_mask, 4),
                "top_en_wiki_tokens": _top_toks(sel_acts[:, col_i], en_mask, 4),
            }
        )
    return cards


def run_step5_register(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 5 3-way register disentanglement & EN leakage audit."""
    root = Path(root)
    out_pq = root / "notebooks/results/nb12/step5_register.parquet"
    out_summary = root / "notebooks/results/nb12/step5_summary.json"
    if out_pq.exists() and out_summary.exists() and not force:
        return json.loads(out_summary.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    step2 = json.loads((root / "notebooks/results/nb12/step2_summary.json").read_text("utf-8"))
    step4 = json.loads((root / "notebooks/results/nb12/step4_summary.json").read_text("utf-8"))
    l_star = int(step2["selected_layer"])
    decomp_blob = torch.load(
        root / "data/raw/nb12/step4_sae_decomp.pt", map_location="cpu", weights_only=True
    )
    layers_sorted = tuple(sorted(SCOPE2_STEP4_SPECS))

    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, _setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_30 = verdict_ar.iloc[:30].reset_index(drop=True)
    d2m_msa_30 = verdict_30["msa"].tolist()
    d2m_masri_30 = verdict_30["masri"].tolist()

    en_all = load_en_register_pairs(root / "data/raw/nb12/en_register.json", n=300, seed=0)
    en_prof = en_all.iloc[100:300].reset_index(drop=True)  # disjoint from Step-0 smoke [:100]
    en_formal_open = [_split_half(t)[0] for t in en_all["wiki"].iloc[100:150].tolist()]

    ar_wiki = _load_ar_wiki_snippets(root / "data/raw/nb12/ar_wiki.json", n=100)
    en_wiki = en_all["wiki"].tolist()
    own_pairs = json.loads(
        (root / "eval/prompts/msa-masri-pairs-v1.json").read_text(encoding="utf-8")
    )["pairs"]

    words12 = list(dict.fromkeys([w for msa, masri, _, _ in TEST_PAIRS_12 for w in (msa, masri)]))
    shared7 = [(msa, masri, leb, en) for msa, masri, leb, en in TEST_PAIRS_12 if leb is not None]
    words_shared7 = list(
        dict.fromkeys([w for msa, masri, leb, _ in shared7 for w in (msa, masri, leb)])
    )
    en_words = list(dict.fromkeys([w for fm, inf, _ in EN_REGISTER_PAIRS_10 for w in (fm, inf)]))
    en_idx = {w: i for i, w in enumerate(en_words)}

    progress_cache = root / "data/raw/nb12/step5_progress_cache.json"
    progress: dict[str, Any] = (
        json.loads(progress_cache.read_text(encoding="utf-8"))
        if progress_cache.exists() and not force
        else {}
    )

    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=16.0)

    model, tokenizer = load_gemma(*GEMMA3, device=device, gpu_cap_gb=16.0)
    kl_ref: dict[str, Any] | None = None
    try:
        # Length-matched EG vs LB tweets (seed=1, place & test-word filtered).
        tw_df = load_tweets(("LB", "EG"), per_side=1000, seed=1)
        tw_df = tw_df[tw_df["text"].map(lambda t: not any(is_place(w) for w in t.split()))].copy()
        tw_df["text"] = tw_df["text"].map(merge_ya)
        banned = {
            merge_ya(w) for msa, masri, leb, _ in TEST_PAIRS_12 for w in (msa, masri, leb) if w
        }
        tw_df = tw_df[tw_df["text"].map(lambda t: not (set(t.split()) & banned))]
        lb_raw = tw_df[tw_df["y"] == 0]["text"].tolist()
        eg_raw = tw_df[tw_df["y"] == 1]["text"].tolist()
        eg_texts, lb_texts = _match_by_piece_length(tokenizer, eg_raw, lb_raw, n=200, seed=1)

        # 5a. Collect 4-layer token activations once per corpus and partition SAEs.
        en_tw_tok, en_tw_cnt = collect_multi_layer_token_activations(
            model, tokenizer, en_prof["tweet"].tolist(), layers_sorted, device=device
        )
        en_wp_tok, en_wp_cnt = collect_multi_layer_token_activations(
            model, tokenizer, en_prof["wiki"].tolist(), layers_sorted, device=device
        )
        eg_tok, eg_cnt = collect_multi_layer_token_activations(
            model, tokenizer, eg_texts, layers_sorted, device=device
        )
        lb_tok, lb_cnt = collect_multi_layer_token_activations(
            model, tokenizer, lb_texts, layers_sorted, device=device
        )

        partitions: dict[int, dict[str, Any]] = {}
        eg_audit_cards: dict[str, Any] = {}
        lstar_scatter: list[dict[str, Any]] = []
        lstar_top_profile: list[dict[str, Any]] = []
        step4_lstar_top = [
            int(c["latent"])
            for c in step4["feature_cards"].get(str(l_star), [])
            if c["sign"] == "masri"
        ]

        for layer in layers_sorted:
            ld = decomp_blob["layers"][str(layer)]
            sae = load_jumprelu_sae(
                SCOPE2_REPO, str(ld["sae_file"]), device=device, dtype=torch.float32
            )
            try:
                d_en = _sae_cohens_d_vector(
                    sae, en_tw_tok[layer], en_tw_cnt, en_wp_tok[layer], en_wp_cnt
                )
                d_eg_lb = _sae_cohens_d_vector(sae, eg_tok[layer], eg_cnt, lb_tok[layer], lb_cnt)
                d_ar: torch.Tensor = ld["cohens_d"].float().cpu()
                part = partition_sae_register(
                    ld["delta_f"],
                    sae.w_dec,
                    d_ar,
                    d_en,
                    d_eg_lb,
                    v_caa=ld["v_caa"],
                )
                partitions[layer] = part
                if layer in (17, l_star):
                    eg_audit_cards[str(layer)] = _build_bucket_audit_cards(
                        model,
                        tokenizer,
                        sae,
                        layer,
                        ld["delta_f"],
                        d_ar,
                        d_en,
                        d_eg_lb,
                        part["masks"]["sae_eg_specific"],
                        own_pairs,
                        ar_wiki[:40],
                        en_wiki[:40],
                        device=device,
                    )
                if layer == l_star:

                    def _bucket_name(idx_l: int, cur_part: dict[str, Any] = part) -> str:
                        if bool(cur_part["masks"]["sae_en_register"][idx_l].item()):
                            return "sae_en_register"
                        if bool(cur_part["masks"]["sae_eg_specific"][idx_l].item()):
                            return "sae_eg_specific"
                        return "sae_pan_colloq"

                    for idx_l in torch.nonzero(d_ar.abs() > 0.3, as_tuple=True)[0].tolist():
                        lstar_scatter.append(
                            {
                                "latent": int(idx_l),
                                "d_ar": round(float(d_ar[idx_l].item()), 4),
                                "d_en": round(float(d_en[idx_l].item()), 4),
                                "d_eg_lb": round(float(d_eg_lb[idx_l].item()), 4),
                                "bucket": _bucket_name(int(idx_l)),
                            }
                        )
                    for idx_l in step4_lstar_top:
                        lstar_top_profile.append(
                            {
                                "latent": int(idx_l),
                                "d_ar": round(float(d_ar[idx_l].item()), 4),
                                "d_en": round(float(d_en[idx_l].item()), 4),
                                "d_eg_lb": round(float(d_eg_lb[idx_l].item()), 4),
                                "bucket": _bucket_name(int(idx_l)),
                            }
                        )
            finally:
                del sae
                unload_model()

        # 5b. Pareto sweeps for the 3 disjoint buckets across L17, L19, L22, L29.
        kl_ref = _prepare_neutral_kl_ref(
            model, tokenizer, ar_wiki[:25], en_wiki[:25], device=device
        )
        kl_ref_cur = kl_ref
        base_d2m_msa_30 = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_msa_30, words12, device, 64), words12
        )
        base_d2m_masri_30 = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_masri_30, words12, device, 64), words12
        )

        p_layers: dict[str, Any] = progress.setdefault("bucket_layers", {})
        all_rows: list[dict[str, Any]] = []
        layer_summaries: dict[str, Any] = {}
        for layer in layers_sorted:
            l_key = str(layer)
            if l_key in p_layers:
                all_rows.extend(p_layers[l_key]["rows"])
                layer_summaries[l_key] = p_layers[l_key]["summary"]
                continue

            ld = decomp_blob["layers"][l_key]
            v_caa_norm = float(ld["v_caa"].norm().item())
            h_norm_l = float(ld["h_norm"])
            part = partitions[layer]
            l_rows: list[dict[str, Any]] = []
            b_summary: dict[str, Any] = {}
            for b_name in REGISTER_BUCKETS:
                meta_common = {
                    "model": "gemma-3-4b-pt",
                    "sae_repo": SCOPE2_REPO,
                    "sae_file": str(ld["sae_file"]),
                    "depth_frac": round(layer / 34, 3),
                    "method": b_name,
                    "dataset": "dial2msa",
                }
                mr, ms = _sweep_steering_vector_pareto(
                    model,
                    tokenizer,
                    layer,
                    part["vectors"][b_name],
                    v_caa_norm,
                    h_norm_l,
                    kl_ref_cur,
                    d2m_msa_30,
                    d2m_masri_30,
                    base_d2m_msa_30,
                    base_d2m_masri_30,
                    words12,
                    meta_common,
                    device=device,
                    batch_size=64,
                )
                l_rows.extend(mr)
                b_summary[b_name] = ms

            entry = {
                "layer": int(layer),
                "depth_frac": round(layer / 34, 3),
                "sae_file": str(ld["sae_file"]),
                "partition_stats": part["stats"],
                "n_opposite_sign_en_ar05": part["n_opposite_sign_en_ar05"],
                "methods": b_summary,
            }
            p_layers[l_key] = {"rows": l_rows, "summary": entry}
            _save_atomic_json(progress_cache, progress)
            all_rows.extend(l_rows)
            layer_summaries[l_key] = entry

        # Helper for matched KL≈0.15 vector lookup at any layer.
        def _vec_at_kl015(layer_i: int, m_name: str) -> tuple[torch.Tensor, float]:
            l_k = str(layer_i)
            ld_i = decomp_blob["layers"][l_k]
            v_caa_norm_i = float(ld_i["v_caa"].norm().item())
            if m_name in ("caa", "sae_all", "sae_err"):
                vec = ld_i["v_caa" if m_name == "caa" else f"v_{m_name}"]
                a015 = float(step4["gemma3_layers"][l_k]["methods"][m_name]["alpha_v_caa"]["0.15"])
            else:
                vec = partitions[layer_i]["vectors"][m_name]
                a015 = float(layer_summaries[l_k]["methods"][m_name]["alpha_v_caa"]["0.15"])
            vn = float(vec.norm().item())
            if vn < 1e-8 or a015 <= 0.0:
                return torch.zeros_like(vec), 0.0
            return (vec / vn) * (a015 * v_caa_norm_i), a015

        all_six = ("caa", "sae_all", "sae_err", *REGISTER_BUCKETS)

        # 5c. L19 7-meaning Egyptian vs. Lebanese shift at matched KL≈0.15.
        lp_base7 = score_word_bank(model, tokenizer, d2m_msa_30, words_shared7, device, 64)
        w7_idx = {w: i for i, w in enumerate(words_shared7)}
        base_egy7 = np.stack(
            [lp_base7[:, w7_idx[masri]] - lp_base7[:, w7_idx[msa]] for msa, masri, _, _ in shared7],
            axis=1,
        )
        base_leb7 = np.stack(
            [lp_base7[:, w7_idx[leb]] - lp_base7[:, w7_idx[msa]] for msa, _, leb, _ in shared7],
            axis=1,
        )
        regional_lstar: dict[str, Any] = {}
        for m_name in all_six:
            delta, a015 = _vec_at_kl015(l_star, m_name)
            kl = eval_neutral_kl(model, kl_ref_cur, layer=l_star, delta=delta, device=device)
            with steering_context(model, l_star, delta):
                lp_st = score_word_bank(model, tokenizer, d2m_msa_30, words_shared7, device, 64)
            st_egy7 = np.stack(
                [lp_st[:, w7_idx[masri]] - lp_st[:, w7_idx[msa]] for msa, masri, _, _ in shared7],
                axis=1,
            )
            st_leb7 = np.stack(
                [lp_st[:, w7_idx[leb]] - lp_st[:, w7_idx[msa]] for msa, _, leb, _ in shared7],
                axis=1,
            )
            egy_d = (st_egy7 - base_egy7).mean(axis=1)
            leb_d = (st_leb7 - base_leb7).mean(axis=1)
            em, elo, ehi = _bootstrap_mean_ci(egy_d)
            lm, llo, lhi = _bootstrap_mean_ci(leb_d)
            dm, dlo, dhi = _bootstrap_mean_ci(egy_d - leb_d)
            regional_lstar[m_name] = {
                "alpha_v_caa": round(a015, 5),
                "kl_mean": kl["kl_mean"],
                "shift_egy_7": round(em, 4),
                "egy_ci95": [round(elo, 4), round(ehi, 4)],
                "shift_leb_7": round(lm, 4),
                "leb_ci95": [round(llo, 4), round(lhi, 4)],
                "diff_egy_minus_leb": round(dm, 4),
                "diff_ci95": [round(dlo, 4), round(dhi, 4)],
            }

        # 5d. Cross-lingual formal-English register leakage (Micro at L17 & L19; Macro at L19).
        lp_en_base = score_word_bank(model, tokenizer, en_formal_open, en_words, device, 64)
        base_en_diff = np.stack(
            [
                lp_en_base[:, en_idx[inf]] - lp_en_base[:, en_idx[fm]]
                for fm, inf, _ in EN_REGISTER_PAIRS_10
            ],
            axis=1,
        )
        en_micro_leakage: dict[str, Any] = {}
        for layer_i in (17, l_star):
            l_k = str(layer_i)
            en_micro_leakage[l_k] = {}
            for m_name in all_six:
                delta, a015 = _vec_at_kl015(layer_i, m_name)
                kl = eval_neutral_kl(model, kl_ref_cur, layer=layer_i, delta=delta, device=device)
                with steering_context(model, layer_i, delta):
                    lp_en_st = score_word_bank(
                        model, tokenizer, en_formal_open, en_words, device, 64
                    )
                st_en_diff = np.stack(
                    [
                        lp_en_st[:, en_idx[inf]] - lp_en_st[:, en_idx[fm]]
                        for fm, inf, _ in EN_REGISTER_PAIRS_10
                    ],
                    axis=1,
                )
                delta_en = (st_en_diff - base_en_diff).mean(axis=1)
                mm, mlo, mhi = _bootstrap_mean_ci(delta_en)
                en_micro_leakage[l_k][m_name] = {
                    "alpha_v_caa": round(a015, 5),
                    "kl_mean": kl["kl_mean"],
                    "delta_en_informal": round(mm, 4),
                    "ci95": [round(mlo, 4), round(mhi, 4)],
                }

        en_prompts_txt = [txt for _, txt in OWN_EN_FORMAL_PROMPTS]
        en_macro_methods = ("unsteered", "caa", *REGISTER_BUCKETS)
        en_gens_by_method: dict[str, list[str]] = {}
        for m_name in en_macro_methods:
            if m_name == "unsteered":
                steer = None
            else:
                delta, _ = _vec_at_kl015(l_star, m_name)
                steer = (l_star, delta) if float(delta.abs().max().item()) > 0.0 else None
            en_gens_by_method[m_name] = generate_continuations(
                model,
                tokenizer,
                en_prompts_txt,
                max_new_tokens=36,
                do_sample=True,
                temperature=0.7,
                seed=0,
                device=device,
                batch_size=16,
                steering=steer,
            )
    finally:
        del model, kl_ref
        unload_model()

    en_macro_samples: list[dict[str, Any]] = []
    for k, (pid, prompt_txt) in enumerate(OWN_EN_FORMAL_PROMPTS):
        entry_g: dict[str, Any] = {"id": pid, "prompt": prompt_txt, "continuations": {}}
        for m_name in en_macro_methods:
            entry_g["continuations"][m_name] = en_gens_by_method[m_name][k]
        en_macro_samples.append(entry_g)

    df = pd.DataFrame(all_rows)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)

    summary: dict[str, Any] = {
        "model": GEMMA3[0],
        "revision": GEMMA3[1],
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "selected_layer": l_star,
        "n_en_profile_pairs": len(en_prof),
        "n_eg_lb_profile_pairs": 200,
        "layers": layer_summaries,
        "lstar_regional_egy_vs_leb": regional_lstar,
        "en_micro_leakage": en_micro_leakage,
        "en_macro_samples": en_macro_samples,
        "eg_specific_audit_cards": eg_audit_cards,
        "lstar_top_latents_profile": lstar_top_profile,
        "lstar_scatter": lstar_scatter,
    }
    _save_atomic_json(out_summary, summary)
    progress_cache.unlink(missing_ok=True)
    return summary


# --------------------------------------------------------------------------- #
# 9. Checkpoint 6: causal necessity (LEACE & orthogonalisation / Hydra audit).
# --------------------------------------------------------------------------- #
def fit_leace_from_stats(
    sum_pos: torch.Tensor,
    sum_neg: torch.Tensor,
    xtx_all: torch.Tensor,
    n_pos: int,
    n_neg: int,
    ridge_frac: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Closed-form binary LEACE (Belrose et al. 2023) from float64 sufficient statistics."""
    n_tot = n_pos + n_neg
    if n_pos < 2 or n_neg < 2:
        raise ValueError(f"need >= 2 tokens per class, got n_pos={n_pos}, n_neg={n_neg}")
    d_model = int(sum_pos.shape[0])
    s_pos = sum_pos.double()
    s_neg = sum_neg.double()
    xtx = xtx_all.double()

    mu_pos = s_pos / n_pos
    mu_neg = s_neg / n_neg
    mu_x = (s_pos + s_neg) / n_tot
    p = n_pos / n_tot

    sigma_xx = (xtx / n_tot) - torch.outer(mu_x, mu_x)
    sigma_xx = 0.5 * (sigma_xx + sigma_xx.T)
    diff = mu_pos - mu_neg
    sigma_xz = (p * (1.0 - p)) * diff

    if ridge_frac > 0.0:
        lam = ridge_frac * float(torch.trace(sigma_xx).item()) / max(1, d_model)
        reg = sigma_xx + lam * torch.eye(d_model, dtype=torch.float64)
        w = torch.linalg.solve(reg, sigma_xz)
    else:
        w = torch.linalg.pinv(sigma_xx) @ sigma_xz

    denom = float((sigma_xz @ w).item())
    if abs(denom) <= 1e-15:
        raise ValueError("LEACE denominator vanished; concept covariance is degenerate")
    c = w / denom
    a = sigma_xz
    residual_cov = float((a - a * float((c @ a).item())).abs().max().item())
    v_norm = float(diff.norm().item())
    v_hat = diff / max(1e-12, v_norm)
    return {
        "a": a.to(torch.float32),
        "c": c.to(torch.float32),
        "mu": mu_x.to(torch.float32),
        "v_hat": v_hat.to(torch.float32),
        "residual_cov_linf": torch.tensor(residual_cov, dtype=torch.float64),
    }


def fit_leace_binary(
    x: torch.Tensor, z: torch.Tensor, ridge_frac: float = 0.05
) -> dict[str, torch.Tensor]:
    """Closed-form binary LEACE fitted directly from feature matrix X [N, d] and binary z [N]."""
    xd = x.double()
    zf = z.double()
    pos_mask = zf > 0.5
    neg_mask = ~pos_mask
    x_pos = xd[pos_mask]
    x_neg = xd[neg_mask]
    return fit_leace_from_stats(
        x_pos.sum(dim=0),
        x_neg.sum(dim=0),
        xd.T @ xd,
        int(pos_mask.sum().item()),
        int(neg_mask.sum().item()),
        ridge_frac=ridge_frac,
    )


@torch.no_grad()
def collect_all_layer_leace_params(
    model: Any,
    tokenizer: Any,
    masri_texts: list[str],
    msa_texts: list[str],
    ridge_frac: float = 0.05,
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 128,
) -> dict[int, dict[str, torch.Tensor]]:
    """Online single-pass all-layer LEACE & rank-1 orthogonalisation parameter fitting."""
    backbone, _, _ = text_backbone(model)
    n_layers = len(backbone.layers)  # type: ignore[arg-type]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    sum_pos: dict[int, torch.Tensor] = {}
    sum_neg: dict[int, torch.Tensor] = {}
    xtx_all: dict[int, torch.Tensor] = {}
    n_counts = {"pos": 0, "neg": 0}

    caught: dict[int, torch.Tensor] = {}
    handles = []
    for layer_idx in range(n_layers):

        def _make_hook(idx: int) -> Any:
            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                caught[idx] = (output[0] if isinstance(output, tuple) else output).detach()

            return _hook

        handles.append(backbone.layers[layer_idx].register_forward_hook(_make_hook(layer_idx)))  # type: ignore[index]

    try:
        for label_key, texts in (("pos", masri_texts), ("neg", msa_texts)):
            encoded = [tokenizer.encode(t, add_special_tokens=True)[:max_len] for t in texts]
            for start in range(0, len(encoded), batch_size):
                batch_seqs = encoded[start : start + batch_size]
                max_b = max(len(s) for s in batch_seqs)
                input_ids = torch.full((len(batch_seqs), max_b), pad_id, dtype=torch.long)
                attn = torch.zeros((len(batch_seqs), max_b), dtype=torch.long)
                for row, s in enumerate(batch_seqs):
                    input_ids[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                    attn[row, : len(s)] = 1
                backbone(
                    input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False
                )
                # Exclude <bos> position 0 and padding.
                valid_mask = attn.clone()
                valid_mask[:, 0] = 0
                valid_bool = valid_mask.to(device).bool()
                n_counts[label_key] += int(valid_bool.sum().item())
                for layer_idx in range(n_layers):
                    h_valid = caught[layer_idx][valid_bool].double().cpu()
                    d_model = int(h_valid.shape[1])
                    if layer_idx not in xtx_all:
                        sum_pos[layer_idx] = torch.zeros(d_model, dtype=torch.float64)
                        sum_neg[layer_idx] = torch.zeros(d_model, dtype=torch.float64)
                        xtx_all[layer_idx] = torch.zeros((d_model, d_model), dtype=torch.float64)
                    if label_key == "pos":
                        sum_pos[layer_idx] += h_valid.sum(dim=0)
                    else:
                        sum_neg[layer_idx] += h_valid.sum(dim=0)
                    xtx_all[layer_idx] += h_valid.T @ h_valid
    finally:
        for handle in handles:
            handle.remove()

    return {
        layer_idx: fit_leace_from_stats(
            sum_pos[layer_idx],
            sum_neg[layer_idx],
            xtx_all[layer_idx],
            n_counts["pos"],
            n_counts["neg"],
            ridge_frac=ridge_frac,
        )
        for layer_idx in range(n_layers)
    }


@contextmanager
def erasure_context(
    model: Any,
    ops: dict[int, dict[str, Any]],
    prefill_mask: torch.Tensor | None = None,
) -> Iterator[None]:
    """Apply LEACE or rank-1 orthogonalisation hooks to non-<bos> tokens across `ops` layers."""
    if not ops:
        yield
        return
    backbone, _, _ = text_backbone(model)
    handles = []
    for layer_idx, spec in ops.items():

        def _make_hook(cur_spec: dict[str, Any]) -> Any:
            def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
                h = output[0] if isinstance(output, tuple) else output
                hf = h.float()
                if cur_spec["kind"] == "leace":
                    a = cur_spec["a"].to(device=h.device, dtype=torch.float32)
                    c = cur_spec["c"].to(device=h.device, dtype=torch.float32)
                    mu = cur_spec["mu"].to(device=h.device, dtype=torch.float32)
                    delta_h = -(((hf - mu) @ c).unsqueeze(-1) * a)
                elif cur_spec["kind"] == "ortho":
                    v_hat = cur_spec["v_hat"].to(device=h.device, dtype=torch.float32)
                    delta_h = -((hf @ v_hat).unsqueeze(-1) * v_hat)
                else:
                    raise ValueError(f"unknown erasure kind {cur_spec['kind']!r}")

                if h.shape[1] == 1:
                    h_new = (hf + delta_h).to(h.dtype)
                elif prefill_mask is not None and prefill_mask.shape[1] == h.shape[1]:
                    mask = prefill_mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                    h_new = (hf + delta_h * mask).to(h.dtype)
                else:
                    h_new = h.clone()
                    h_new[:, 1:, :] = (hf[:, 1:, :] + delta_h[:, 1:, :]).to(h.dtype)
                if isinstance(output, tuple):
                    return (h_new, *output[1:])
                return h_new

            return _hook

        handles.append(backbone.layers[layer_idx].register_forward_hook(_make_hook(spec)))  # type: ignore[index]

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def run_step6_necessity(root: Path, device: str = "cuda", force: bool = False) -> dict[str, Any]:
    """Run (or load cached) Checkpoint 6 LEACE & orthogonalisation Hydra-repair audit."""
    root = Path(root)
    out_pq = root / "notebooks/results/nb12/step6_necessity.parquet"
    out_summary = root / "notebooks/results/nb12/step6_summary.json"
    if out_pq.exists() and out_summary.exists() and not force:
        return json.loads(out_summary.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    step2 = json.loads((root / "notebooks/results/nb12/step2_summary.json").read_text("utf-8"))
    l_star = int(step2["selected_layer"])

    dial = load_dial2msa_pairs(root / "data/raw")
    _smoke_ar, setting_ar, verdict_ar = split_pairs(dial, n_smoke=100, n_setting=200, seed=0)
    verdict_80 = verdict_ar.iloc[:80].reset_index(drop=True)
    d2m_masri_80 = verdict_80["masri"].tolist()
    d2m_msa_80 = verdict_80["msa"].tolist()
    d2m_masri_gen50 = [_split_half(t)[0] for t in d2m_masri_80[:50]]
    d2m_masri_gen50_ids = [int(x) for x in verdict_80["id"].tolist()[:50]]

    youm7 = sample_youm7_openings(root / "data/raw", n_per_side=50, seed=0)
    y7_masri_50 = youm7["masri_openings"]
    y7_masri_gen30 = y7_masri_50[:30]

    own_all = json.loads(
        (root / "eval/prompts/msa-masri-pairs-v1.json").read_text(encoding="utf-8")
    )["pairs"]
    own_sel = [p for p in own_all if p["id"] in OWN_SAMPLE_IDS]
    own_masri_p = [clean(p["masri"]) for p in own_sel]

    ar_wiki = _load_ar_wiki_snippets(root / "data/raw/nb12/ar_wiki.json", n=100)[:25]
    en_df = load_en_register_pairs(root / "data/raw/nb12/en_register.json", n=300, seed=0)
    en_wiki = en_df["wiki"].tolist()[:25]
    words12 = list(dict.fromkeys([w for msa, masri, _, _ in TEST_PAIRS_12 for w in (msa, masri)]))

    params_cache = root / "data/raw/nb12/step6_leace_params.pt"
    if device == "cuda":
        check_memory(min_ram_gb=20.0, min_gpu_gb=16.0)

    model, tokenizer = load_gemma(*GEMMA3, device=device, gpu_cap_gb=16.0)
    kl_ref: dict[str, Any] | None = None
    gens_by_regime: dict[str, dict[str, list[str]]] = {}
    micro_records: list[dict[str, Any]] = []
    max_res_cov = 0.0
    try:
        backbone, _, _ = text_backbone(model)
        n_layers = len(backbone.layers)  # type: ignore[arg-type]

        if params_cache.exists() and not force:
            leace_raw = torch.load(params_cache, map_location="cpu", weights_only=True)
            params: dict[int, dict[str, torch.Tensor]] = {int(k): v for k, v in leace_raw.items()}
        else:
            params = collect_all_layer_leace_params(
                model,
                tokenizer,
                setting_ar["masri"].tolist(),
                setting_ar["msa"].tolist(),
                ridge_frac=0.05,
                device=device,
            )
            params_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_pt = params_cache.with_suffix(".pt.tmp")
            torch.save({str(k): v for k, v in params.items()}, tmp_pt)
            tmp_pt.replace(params_cache)
        max_res_cov = max(float(v["residual_cov_linf"].item()) for v in params.values())

        kl_ref = _prepare_neutral_kl_ref(model, tokenizer, ar_wiki, en_wiki, device=device)

        def _make_ops(kind: str, layer_indices: list[int]) -> dict[int, dict[str, Any]]:
            if kind == "leace":
                return {
                    l_i: {
                        "kind": "leace",
                        "a": params[l_i]["a"],
                        "c": params[l_i]["c"],
                        "mu": params[l_i]["mu"],
                    }
                    for l_i in layer_indices
                }
            return {l_i: {"kind": "ortho", "v_hat": params[l_i]["v_hat"]} for l_i in layer_indices}

        regimes: list[tuple[str, str, str, list[int]]] = [
            ("unsteered", "none", "none", []),
            ("leace_single", "leace", "single", [l_star]),
            ("leace_window", "leace", "window", list(range(l_star - 2, l_star + 3))),
            ("leace_multi", "leace", "multi", list(range(4, n_layers - 1))),
            ("ortho_single", "ortho", "single", [l_star]),
            ("ortho_window", "ortho", "window", list(range(l_star - 2, l_star + 3))),
            ("ortho_multi", "ortho", "multi", list(range(4, n_layers - 1))),
        ]

        base_d2m_masri = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_masri_80, words12, device, 64), words12
        )
        base_d2m_msa = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, d2m_msa_80, words12, device, 64), words12
        )
        base_y7_masri = _word_bank_pair_diffs(
            score_word_bank(model, tokenizer, y7_masri_50, words12, device, 64), words12
        )
        base_gap_d2m = float(base_d2m_masri.mean() - base_d2m_msa.mean())

        for name, method, scope, l_list in regimes:
            ops = {} if not l_list else _make_ops(method, l_list)
            kl = (
                {"kl_ar": 0.0, "kl_en": 0.0, "kl_mean": 0.0}
                if not ops
                else eval_neutral_kl(model, kl_ref, device=device, erasure_ops=ops)
            )
            if not ops:
                er_masri, er_msa, er_y7 = base_d2m_masri, base_d2m_msa, base_y7_masri
            else:
                with erasure_context(model, ops):
                    er_masri = _word_bank_pair_diffs(
                        score_word_bank(model, tokenizer, d2m_masri_80, words12, device, 64),
                        words12,
                    )
                    er_msa = _word_bank_pair_diffs(
                        score_word_bank(model, tokenizer, d2m_msa_80, words12, device, 64), words12
                    )
                    er_y7 = _word_bank_pair_diffs(
                        score_word_bank(model, tokenizer, y7_masri_50, words12, device, 64), words12
                    )

            d2m_drop_vec = (base_d2m_masri - er_masri).mean(axis=1)
            y7_drop_vec = (base_y7_masri - er_y7).mean(axis=1)
            msa_drift_vec = (er_msa - base_d2m_msa).mean(axis=1)
            dm, dlo, dhi = _bootstrap_mean_ci(d2m_drop_vec)
            ym, ylo, yhi = _bootstrap_mean_ci(y7_drop_vec)
            mm, mlo, mhi = _bootstrap_mean_ci(msa_drift_vec)

            micro_records.append(
                {
                    "regime": name,
                    "method": method,
                    "scope": scope,
                    "n_layers_erased": len(l_list),
                    "kl_ar": kl["kl_ar"],
                    "kl_en": kl["kl_en"],
                    "kl_mean": kl["kl_mean"],
                    "clears_kl015": bool(kl["kl_mean"] <= 0.15),
                    "d2m_masri_drop": round(dm, 4),
                    "d2m_drop_ci95_low": round(dlo, 4),
                    "d2m_drop_ci95_high": round(dhi, 4),
                    "d2m_gap_erased_pct": round(100.0 * dm / max(1e-8, base_gap_d2m), 2),
                    "y7_masri_drop": round(ym, 4),
                    "y7_drop_ci95_low": round(ylo, 4),
                    "y7_drop_ci95_high": round(yhi, 4),
                    "d2m_msa_drift": round(mm, 4),
                    "d2m_msa_drift_ci95_low": round(mlo, 4),
                    "d2m_msa_drift_ci95_high": round(mhi, 4),
                    "base_gap_d2m": round(base_gap_d2m, 4),
                }
            )

            er_arg = ops if ops else None
            gens_by_regime[name] = {
                "dial2msa": generate_continuations(
                    model,
                    tokenizer,
                    d2m_masri_gen50,
                    max_new_tokens=36,
                    do_sample=True,
                    temperature=0.7,
                    seed=0,
                    device=device,
                    batch_size=32,
                    erasure_ops=er_arg,
                ),
                "youm7": generate_continuations(
                    model,
                    tokenizer,
                    y7_masri_gen30,
                    max_new_tokens=36,
                    do_sample=True,
                    temperature=0.7,
                    seed=1,
                    device=device,
                    batch_size=32,
                    erasure_ops=er_arg,
                ),
                "own": generate_continuations(
                    model,
                    tokenizer,
                    own_masri_p,
                    max_new_tokens=36,
                    do_sample=True,
                    temperature=0.7,
                    seed=2,
                    device=device,
                    batch_size=16,
                    erasure_ops=er_arg,
                ),
            }
    finally:
        del model, kl_ref
        unload_model()

    # Score all generated continuations with Sentence-ALDi after unloading Gemma 3.
    flat_texts: list[str] = []
    spans: dict[tuple[str, str], tuple[int, int]] = {}
    for rec in micro_records:
        r_name = str(rec["regime"])
        for ds_name in ("dial2msa", "youm7", "own"):
            s0 = len(flat_texts)
            flat_texts.extend(gens_by_regime[r_name][ds_name])
            spans[(r_name, ds_name)] = (s0, len(flat_texts))
    aldi_all = score_sentence_aldi(flat_texts, device=device, batch_size=32)

    u_d2m_s0, u_d2m_s1 = spans[("unsteered", "dial2msa")]
    u_y7_s0, u_y7_s1 = spans[("unsteered", "youm7")]
    base_d2m_aldi = aldi_all[u_d2m_s0:u_d2m_s1].astype(np.float64)
    base_y7_aldi = aldi_all[u_y7_s0:u_y7_s1].astype(np.float64)

    for rec in micro_records:
        r_name = str(rec["regime"])
        d0, d1 = spans[(r_name, "dial2msa")]
        y0, y1 = spans[(r_name, "youm7")]
        d_sc = aldi_all[d0:d1].astype(np.float64)
        y_sc = aldi_all[y0:y1].astype(np.float64)
        d_drop_m, d_drop_lo, d_drop_hi = _bootstrap_mean_ci(base_d2m_aldi - d_sc)
        y_drop_m, y_drop_lo, y_drop_hi = _bootstrap_mean_ci(base_y7_aldi - y_sc)
        d_empty = float(np.mean([len(t.strip()) == 0 for t in gens_by_regime[r_name]["dial2msa"]]))
        y_empty = float(np.mean([len(t.strip()) == 0 for t in gens_by_regime[r_name]["youm7"]]))
        rec["d2m_aldi_mean"] = round(float(d_sc.mean()), 4)
        rec["d2m_aldi_drop"] = round(d_drop_m, 4)
        rec["d2m_aldi_drop_ci95_low"] = round(d_drop_lo, 4)
        rec["d2m_aldi_drop_ci95_high"] = round(d_drop_hi, 4)
        rec["d2m_empty_rate"] = round(d_empty, 4)
        rec["y7_aldi_mean"] = round(float(y_sc.mean()), 4)
        rec["y7_aldi_drop"] = round(y_drop_m, 4)
        rec["y7_aldi_drop_ci95_low"] = round(y_drop_lo, 4)
        rec["y7_aldi_drop_ci95_high"] = round(y_drop_hi, 4)
        rec["y7_empty_rate"] = round(y_empty, 4)

    own_erased_samples: list[dict[str, Any]] = []
    for k, p in enumerate(own_sel):
        entry: dict[str, Any] = {
            "id": p["id"],
            "english": p["english"],
            "prompt": own_masri_p[k],
            "prompt_bw": buckwalter(own_masri_p[k]),
            "regimes": {},
        }
        for rec in micro_records:
            r_name = str(rec["regime"])
            o0, _ = spans[(r_name, "own")]
            cont = gens_by_regime[r_name]["own"][k]
            entry["regimes"][r_name] = {
                "continuation": cont,
                "continuation_bw": buckwalter(cont),
                "aldi_score": round(float(aldi_all[o0 + k]), 4),
            }
        own_erased_samples.append(entry)

    df = pd.DataFrame(micro_records)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)

    summary: dict[str, Any] = {
        "model": GEMMA3[0],
        "revision": GEMMA3[1],
        "seed": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "selected_layer": l_star,
        "ridge_frac": 0.05,
        "max_leace_residual_cov_linf": max_res_cov,
        "n_d2m_micro": len(d2m_masri_80),
        "n_d2m_gen": len(d2m_masri_gen50_ids),
        "n_youm7_micro": len(y7_masri_50),
        "n_youm7_gen": len(y7_masri_gen30),
        "regimes": micro_records,
        "own_erased_samples": own_erased_samples,
    }
    _save_atomic_json(out_summary, summary)
    return summary


def write_nb12_run_info(root: Path) -> dict[str, Any]:
    """Assemble notebooks/results/nb12/run_info.json from completed Step 0–6 caches."""
    import subprocess

    root = Path(root)
    res_dir = root / "notebooks/results/nb12"
    s0 = json.loads((res_dir / "step0_smoke.json").read_text("utf-8"))
    s1 = json.loads((res_dir / "step1_baseline.json").read_text("utf-8"))
    s2 = json.loads((res_dir / "step2_summary.json").read_text("utf-8"))
    s3 = json.loads((res_dir / "step3_summary.json").read_text("utf-8"))
    s4 = json.loads((res_dir / "step4_summary.json").read_text("utf-8"))
    s5 = json.loads((res_dir / "step5_summary.json").read_text("utf-8"))
    s6 = json.loads((res_dir / "step6_summary.json").read_text("utf-8"))

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"

    l_star = int(s2["selected_layer"])
    lstar_m = s4["gemma3_layers"][str(l_star)]["methods"]
    by_reg = {r["regime"]: r for r in s6["regimes"]}
    q1_all_yes = all(bool(v["clears_msa_split_p95"]) for v in s2["verdict_q1"].values())
    q2_d2m = s3["verdict_q2_at_kl015"]["dial2msa_bidirectional"]
    q2_y7 = s3["verdict_q2_at_kl015"]["youm7_bidirectional"]

    run_info: dict[str, Any] = {
        "notebook": "notebooks/12-dialect-causal.ipynb",
        "commit": commit,
        "seed": 0,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "models": {
            "primary": {"repo": GEMMA3[0], "revision": GEMMA3[1], "sae_repo": SCOPE2_REPO},
            "contrast": {"repo": GEMMA2[0], "revision": GEMMA2[1], "sae_repo": SCOPE1_REPO},
            "evaluator": {"repo": SENTENCE_ALDI_REPO, "revision": SENTENCE_ALDI_REVISION},
        },
        "selected_layer": l_star,
        "alpha_targets_v": s2["alpha_targets"],
        "step0_delta_full": {k: v["delta_full_mean"] for k, v in s0["models"].items()},
        "step1_baseline": {
            "micro_12_pairs": s1["micro_12_pairs"]["mean"],
            "egy_minus_leb_7": s1["micro_7_egy_vs_leb"]["diff_egy_minus_leb"]["mean"],
            "macro_aldi_diff_t07": s1["macro_sentence_aldi"]["sample_t0.7"]["diff_mean"],
        },
        "verdicts": {
            "Q1_caa_sufficiency": {
                "verdict": "yes" if q1_all_yes else "no",
                "d2m_m2e_kl015": s2["verdict_q1"]["dial2msa_msa_to_masri"]["caa_mean"],
                "d2m_e2m_kl015": s2["verdict_q1"]["dial2msa_masri_to_msa"]["caa_mean"],
                "y7_m2e_kl015": s2["verdict_q1"]["youm7_msa_to_masri"]["caa_mean"],
                "y7_e2m_kl015": s2["verdict_q1"]["youm7_masri_to_msa"]["caa_mean"],
                "d2m_msa_split_p95": s2["verdict_q1"]["dial2msa_msa_to_masri"]["msa_split_p95"],
            },
            "Q2_downstream_circuit_dla": {
                "verdict": "yes" if (q2_d2m["clears_025"] and q2_y7["clears_025"]) else "no",
                "d2m_indirect_frac": q2_d2m["indirect_frac"],
                "y7_indirect_frac": q2_y7["indirect_frac"],
                "l33_indirect_frac": s3["l_last_sanity"]["indirect_frac"],
            },
            "Q3_sae_dark_matter_and_register": {
                "verdict": "dark_matter_purest_egyptian",
                "l19_caa_kl015": lstar_m["caa"]["bidirectional"]["kl_0.15"],
                "l19_sae_all_kl015": lstar_m["sae_all"]["bidirectional"]["kl_0.15"],
                "l19_sae_err_kl015": lstar_m["sae_err"]["bidirectional"]["kl_0.15"],
                "l17_sae_all_kl015": s4["gemma3_layers"]["17"]["methods"]["sae_all"][
                    "bidirectional"
                ]["kl_0.15"],
                "l17_sae_err_kl015": s4["gemma3_layers"]["17"]["methods"]["sae_err"][
                    "bidirectional"
                ]["kl_0.15"],
                "l19_err_eg_minus_lb": s5["lstar_regional_egy_vs_leb"]["sae_err"][
                    "diff_egy_minus_leb"
                ],
                "l19_sae_all_en_leak": s5["en_micro_leakage"][str(l_star)]["sae_all"][
                    "delta_en_informal"
                ],
                "l19_sae_err_en_leak": s5["en_micro_leakage"][str(l_star)]["sae_err"][
                    "delta_en_informal"
                ],
            },
            "Q4_causal_necessity_hydra": {
                "leace_single_drop": by_reg["leace_single"]["d2m_masri_drop"],
                "leace_single_kl": by_reg["leace_single"]["kl_mean"],
                "leace_window_drop": by_reg["leace_window"]["d2m_masri_drop"],
                "leace_window_kl": by_reg["leace_window"]["kl_mean"],
                "leace_multi_drop": by_reg["leace_multi"]["d2m_masri_drop"],
                "leace_multi_kl": by_reg["leace_multi"]["kl_mean"],
                "ortho_single_drop": by_reg["ortho_single"]["d2m_masri_drop"],
                "ortho_window_drop": by_reg["ortho_window"]["d2m_masri_drop"],
                "ortho_multi_drop": by_reg["ortho_multi"]["d2m_masri_drop"],
                "ortho_multi_kl": by_reg["ortho_multi"]["kl_mean"],
                "leace_multi_aldi_drop_d2m": by_reg["leace_multi"]["d2m_aldi_drop"],
                "ortho_multi_aldi_drop_d2m": by_reg["ortho_multi"]["d2m_aldi_drop"],
            },
        },
    }
    _save_atomic_json(res_dir / "run_info.json", run_info)
    return run_info
