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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "education"))
from dialect_probe import cap_gpu, check_memory, clean, is_place, load_tweets, merge_ya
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
) -> list[str]:
    """Batched continuation generation with left-padding, returning decoded new text only."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    outputs: list[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, add_special_tokens=True
            )
            input_ids = enc["input_ids"].to(device)
            attn = enc["attention_mask"].to(device)
            if do_sample:
                torch.manual_seed(seed + start)
                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=pad_id,
                )
            else:
                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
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
        # Unload Gemma 3 completely before loading Sentence-ALDi.
        del model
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
