"""CPU unit tests for nb12 Checkpoint 0 measuring code (no network, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notebooks"))
import dialect_causal as dc


def test_split_pairs_disjoint_and_repeatable() -> None:
    df = pd.DataFrame(
        {
            "id": np.arange(450),
            "msa": [f"هذا نص رسمي رقم {i} للمقارنة" for i in range(450)],
            "masri": [f"ده كلام مصري رقم {i} للمقارنة" for i in range(450)],
        }
    )
    a = dc.split_pairs(df, n_smoke=100, n_setting=200, seed=0)
    b = dc.split_pairs(df, n_smoke=100, n_setting=200, seed=0)
    assert [len(x) for x in a] == [100, 200, 150]
    sets = [set(x["id"].tolist()) for x in a]
    assert sets[0].isdisjoint(sets[1])
    assert sets[0].isdisjoint(sets[2])
    assert sets[1].isdisjoint(sets[2])
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x, y)


def test_jumprelu_sae_math_npz_and_safetensors(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    d_model, n_lat = 8, 12
    w_enc = rng.normal(size=(d_model, n_lat)).astype(np.float32)
    w_dec = rng.normal(size=(n_lat, d_model)).astype(np.float32)
    b_enc = rng.normal(size=(n_lat,)).astype(np.float32)
    b_dec = rng.normal(size=(d_model,)).astype(np.float32)
    threshold = np.full((n_lat,), 0.3, dtype=np.float32)

    npz_path = tmp_path / "scope1.npz"
    np.savez(npz_path, W_enc=w_enc, W_dec=w_dec, b_enc=b_enc, b_dec=b_dec, threshold=threshold)
    st_path = tmp_path / "scope2.safetensors"
    save_file(
        {
            "w_enc": torch.from_numpy(w_enc),
            "w_dec": torch.from_numpy(w_dec),
            "b_enc": torch.from_numpy(b_enc),
            "b_dec": torch.from_numpy(b_dec),
            "threshold": torch.from_numpy(threshold),
        },
        str(st_path),
    )

    s1 = dc.load_jumprelu_sae(npz_path)
    s2 = dc.load_jumprelu_sae(st_path)
    x = torch.randn(5, d_model)
    pre = x @ torch.from_numpy(w_enc) + torch.from_numpy(b_enc)
    want_acts = F.relu(pre) * (pre > torch.from_numpy(threshold))
    want_rec = want_acts @ torch.from_numpy(w_dec) + torch.from_numpy(b_dec)

    for sae in (s1, s2):
        acts = sae.encode(x)
        torch.testing.assert_close(acts, want_acts)
        torch.testing.assert_close(sae.decode(acts), want_rec)


class CharTokenizer:
    """Minimal tokenizer with <bos>=1, <pad>=0, deterministic ids in [2, 120]."""

    pad_token_id = 0
    bos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [ord(c) % 100 + 2 for c in text]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, ids: list[int]) -> str:
        return "".join(str(i) for i in ids)


@pytest.fixture(scope="module")
def tiny_gemma2() -> Any:
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
    )
    return Gemma2ForCausalLM(cfg).eval()


def test_collect_token_and_layer_activations_exclude_bos_and_padding(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    texts = ["abc", "abcdef"]
    flat, counts = dc.collect_token_activations(
        tiny_gemma2, tok, texts, layer=1, device="cpu", batch_size=2
    )
    pooled = dc.collect_layer_activations(
        tiny_gemma2, tok, texts, layer=1, device="cpu", batch_size=2
    )
    assert counts == [3, 6]
    assert flat.shape[0] == 9

    pos = 0
    for i, t in enumerate(texts):
        ids = torch.tensor([tok.encode(t, add_special_tokens=True)], dtype=torch.long)
        caught: dict[str, torch.Tensor] = {}

        def grab(_m: Any, _inp: Any, out: Any, buf: dict[str, torch.Tensor] = caught) -> None:
            buf["h"] = out[0] if isinstance(out, tuple) else out

        handle = tiny_gemma2.model.layers[1].register_forward_hook(grab)
        with torch.no_grad():
            tiny_gemma2(input_ids=ids, use_cache=False)
        handle.remove()
        want_tokens = caught["h"][0, 1:].float()
        torch.testing.assert_close(flat[pos : pos + counts[i]], want_tokens, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pooled[i], want_tokens.mean(dim=0), atol=1e-5, rtol=1e-5)
        pos += counts[i]


def test_whole_word_log_odds_matches_manual_chain_rule(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    openings = ["ab", "cdef"]
    pairs = (("xy", "zwv", None, "p1"), ("m", "no", None, "p2"))
    per_open, per_pair = dc.whole_word_log_odds(
        tiny_gemma2, tok, openings, pairs=pairs, device="cpu", batch_size=3
    )

    def seq_logp(opening: str, word: str) -> float:
        o_ids = tok.encode(opening, add_special_tokens=True)
        w_ids = tok.encode(" " + word, add_special_tokens=False)
        ids = torch.tensor([o_ids + w_ids], dtype=torch.long)
        with torch.no_grad():
            logits = tiny_gemma2(input_ids=ids, use_cache=False).logits[0].float()
        total = 0.0
        for k, wid in enumerate(w_ids):
            lp = F.log_softmax(logits[len(o_ids) - 1 + k], dim=-1)
            total += float(lp[wid].item())
        return total

    want = np.array(
        [[seq_logp(op, masri) - seq_logp(op, msa) for msa, masri, _, _ in pairs] for op in openings]
    )
    np.testing.assert_allclose(per_open, want.mean(axis=1), atol=1e-4)
    np.testing.assert_allclose(per_pair, want.mean(axis=0), atol=1e-4)


def test_sae_cohens_d_detects_planted_feature_and_per_token_l0() -> None:
    torch.manual_seed(0)
    d_model, n_lat = 10, 10
    sae = dc.JumpReLUSAE(
        w_enc=torch.eye(d_model, n_lat),
        w_dec=torch.eye(n_lat, d_model),
        b_enc=torch.zeros(n_lat),
        b_dec=torch.zeros(d_model),
        threshold=torch.zeros(n_lat),
    )
    # 40 texts x 2 tokens each = 80 token vectors per side; only 2 active dims per token on neg.
    counts_neg = [2] * 40
    counts_pos = [2] * 40
    acts_neg = torch.zeros(80, d_model)
    acts_neg[:, :2] = torch.rand(80, 2) * 0.5 + 0.1
    acts_pos = acts_neg.clone()
    acts_pos[:, 4] += 2.0
    stats = dc.sae_cohens_d(sae, acts_pos, counts_pos, acts_neg, counts_neg, batch_size=32)
    assert stats["active_l0_neg"] == pytest.approx(2.0)
    assert stats["active_l0_pos"] == pytest.approx(3.0)
    assert stats["n_abs_d_gt_05"] >= 1
    assert stats["top_10"][0]["latent"] == 4
    assert stats["top_10"][0]["cohens_d"] > 3.0
