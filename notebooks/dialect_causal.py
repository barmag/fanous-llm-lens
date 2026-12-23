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
from dialect_probe import cap_gpu, check_memory, clean
from probes import buckwalter

GEMMA2: tuple[str, str] = ("google/gemma-2-2b", "c5ebcd40d208330abc697524c919956e692655cf")
GEMMA3: tuple[str, str] = ("google/gemma-3-4b-pt", "cc012e0a6d0787b4adcc0fa2c4da74402494554d")

SCOPE1_REPO = "google/gemma-scope-2b-pt-res"
SCOPE1_MID: tuple[int, str] = (12, "layer_12/width_16k/average_l0_82/params.npz")
SCOPE2_REPO = "google/gemma-scope-2-4b-pt"
SCOPE2_MID: tuple[int, str] = (17, "resid_post/layer_17_width_16k_l0_medium/params.safetensors")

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
            model(input_ids=input_ids.to(device), attention_mask=attn.to(device), use_cache=False)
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
