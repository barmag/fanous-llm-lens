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


def test_score_word_bank_matches_whole_word_log_odds(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    openings = ["ab", "cdef"]
    pairs = (("xy", "zwv", None, "p1"), ("m", "no", None, "p2"))
    words = ["xy", "zwv", "m", "no"]
    bank = dc.score_word_bank(tiny_gemma2, tok, openings, words, device="cpu", batch_size=3)
    per_open, per_pair = dc.whole_word_log_odds(
        tiny_gemma2, tok, openings, pairs=pairs, device="cpu", batch_size=3
    )
    diff = np.stack([bank[:, 1] - bank[:, 0], bank[:, 3] - bank[:, 2]], axis=1)
    np.testing.assert_allclose(diff.mean(axis=1), per_open, atol=1e-4)
    np.testing.assert_allclose(diff.mean(axis=0), per_pair, atol=1e-4)


def test_parallel_clause_shift_matches_manual_per_token_nll(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "msa": ["aa bb cc dd ee ff", "gg hh ii jj kk ll"],
            "masri": ["mm nn oo pp qq rr", "ss tt uu vv ww xx"],
        }
    )
    res = dc.parallel_clause_shift(tiny_gemma2, tok, df, device="cpu", batch_size=4)
    assert res["n_pairs"] == 2

    def mean_logp(opening: str, cont: str) -> float:
        o_ids = tok.encode(opening, add_special_tokens=True)
        c_ids = tok.encode(" " + cont, add_special_tokens=False)
        ids = torch.tensor([o_ids + c_ids], dtype=torch.long)
        with torch.no_grad():
            logits = tiny_gemma2(input_ids=ids, use_cache=False).logits[0].float()
        vals = [
            float(F.log_softmax(logits[len(o_ids) - 1 + k], dim=-1)[wid].item())
            for k, wid in enumerate(c_ids)
        ]
        return float(np.mean(vals))

    shifts = []
    for r in df.itertuples():
        mo, mc = dc._split_half(str(r.msa))
        eo, ec = dc._split_half(str(r.masri))
        shifts.append(
            (mean_logp(eo, ec) - mean_logp(eo, mc)) - (mean_logp(mo, ec) - mean_logp(mo, mc))
        )
    assert res["mean"] == pytest.approx(float(np.mean(shifts)), abs=1e-3)


def test_score_sentence_aldi_clamps_to_unit_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import transformers

    class DummyTok:
        @classmethod
        def from_pretrained(cls, _name: str, **_kw: Any) -> DummyTok:
            return cls()

        def __call__(self, texts: list[str], **_kw: Any) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.zeros((len(texts), 4), dtype=torch.long)}

    class DummyModel(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, _name: str, **_kw: Any) -> DummyModel:
            return cls()

        def forward(self, input_ids: torch.Tensor) -> Any:
            vals = torch.tensor([[-0.3], [0.5], [1.4]], dtype=torch.float32)[: len(input_ids)]
            return types.SimpleNamespace(logits=vals)

    monkeypatch.setattr(transformers, "AutoTokenizer", DummyTok)
    monkeypatch.setattr(transformers, "AutoModelForSequenceClassification", DummyModel)
    got = dc.score_sentence_aldi(["a", "b", "c"], device="cpu", batch_size=3)
    np.testing.assert_allclose(got, np.array([0.0, 0.5, 1.0], dtype=np.float32))


def test_score_word_bank_mixed_single_and_multi_token_words(tiny_gemma2: Any) -> None:
    class MixedWordTokenizer:
        pad_token_id = 0
        bos_token_id = 1

        def __init__(self) -> None:
            self._vocab = {
                " a": [10],
                " b": [11],
                " pa": [20, 21],
                " pb": [20, 22],
                " xyz": [30, 31, 32],
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text in self._vocab:
                return list(self._vocab[text])
            ids = [ord(c) % 80 + 40 for c in text]
            return [self.bos_token_id, *ids] if add_special_tokens else ids

    tok = MixedWordTokenizer()
    openings = ["hi", "hello"]
    words = ["a", "b", "pa", "pb", "xyz", "pa"]
    got = dc.score_word_bank(tiny_gemma2, tok, openings, words, device="cpu", batch_size=4)

    want = np.zeros((len(openings), len(words)), dtype=np.float64)
    for oi, op in enumerate(openings):
        o_ids = tok.encode(op, add_special_tokens=True)
        for wi, w in enumerate(words):
            w_ids = tok.encode(" " + w, add_special_tokens=False)
            ids = torch.tensor([o_ids + w_ids], dtype=torch.long)
            with torch.no_grad():
                logits = tiny_gemma2(input_ids=ids, use_cache=False).logits[0].float()
            want[oi, wi] = sum(
                float(F.log_softmax(logits[len(o_ids) - 1 + k], dim=-1)[wid].item())
                for k, wid in enumerate(w_ids)
            )
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_corpus_mean_nll_matches_full_logits_with_softcap(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    texts = ["ab", "abcdef", "abcdefghijklm"]
    max_len = 8
    got = dc._corpus_mean_nll(tiny_gemma2, tok, texts, device="cpu", batch_size=2, max_len=max_len)

    nll_sum = 0.0
    tok_count = 0
    for t in texts:
        ids_list = tok.encode(t, add_special_tokens=True)[:max_len]
        ids = torch.tensor([ids_list], dtype=torch.long)
        with torch.no_grad():
            logits = tiny_gemma2(input_ids=ids, use_cache=False).logits.float()
        nll_sum += float(F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction="sum").item())
        tok_count += len(ids_list) - 1
    assert got == pytest.approx(nll_sum / tok_count, abs=1e-4)


def test_collect_all_layer_means_excludes_bos_and_matches_single_layer(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    texts = ["abc", "abcdef"]
    means, norms = dc.collect_all_layer_means(
        tiny_gemma2, tok, texts, device="cpu", batch_size=2, max_len=16
    )
    assert means.shape == (2, 2, 16)
    assert norms.shape == (2,)
    for layer in (0, 1):
        single = dc.collect_layer_activations(
            tiny_gemma2, tok, texts, layer=layer, device="cpu", batch_size=2, max_len=16
        )
        torch.testing.assert_close(means[layer], single, atol=1e-5, rtol=1e-5)
    assert torch.all(norms > 0)


def test_steering_alpha_zero_equals_unsteered_and_skips_bos(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    openings = ["abc", "defg"]
    words = ["xy", "zw"]
    base = dc.score_word_bank(tiny_gemma2, tok, openings, words, device="cpu", batch_size=4)
    with dc.steering_context(tiny_gemma2, layer=0, delta=torch.zeros(16)):
        zero_st = dc.score_word_bank(tiny_gemma2, tok, openings, words, device="cpu", batch_size=4)
    np.testing.assert_array_equal(zero_st, base)

    # Non-zero delta modifies positions 1+ while leaving <bos> position 0 exact.
    ids = torch.tensor([[1, 5, 6, 7], [0, 1, 8, 9]], dtype=torch.long)
    prefill_mask = (ids != 0) & (ids != 1)
    delta = torch.ones(16) * 0.5
    caught: dict[str, torch.Tensor] = {}

    def probe_after(_m: Any, _inp: Any, out: Any) -> None:
        caught["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad():
        h_ref = tiny_gemma2.model(input_ids=ids, use_cache=False).last_hidden_state
        with dc.steering_context(tiny_gemma2, layer=1, delta=delta, prefill_mask=prefill_mask):
            handle = tiny_gemma2.model.layers[1].register_forward_hook(probe_after)
            try:
                h_st = tiny_gemma2.model(input_ids=ids, use_cache=False).last_hidden_state
            finally:
                handle.remove()
    assert not torch.allclose(h_st, h_ref)
    # Direct comparison against unsteered layer 1 output confirms masked positions stay exact.
    caught_ref: dict[str, torch.Tensor] = {}

    def probe_ref(_m: Any, _inp: Any, out: Any) -> None:
        caught_ref["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad():
        h1 = tiny_gemma2.model.layers[1].register_forward_hook(probe_ref)
        tiny_gemma2.model(input_ids=ids, use_cache=False)
        h1.remove()
    torch.testing.assert_close(caught["h"][0, 0], caught_ref["h"][0, 0])
    torch.testing.assert_close(caught["h"][1, :2], caught_ref["h"][1, :2])
    torch.testing.assert_close(
        caught["h"][0, 1:], caught_ref["h"][0, 1:] + 0.5, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        caught["h"][1, 2:], caught_ref["h"][1, 2:] + 0.5, atol=1e-5, rtol=1e-5
    )

    # KV-cache decode step (seq_len == 1) steers the lone generated token.
    one_tok = torch.tensor([[7]], dtype=torch.long)
    caught_dec: dict[str, torch.Tensor] = {}

    def probe_dec(_m: Any, _inp: Any, out: Any) -> None:
        caught_dec["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad():
        hr = tiny_gemma2.model.layers[1].register_forward_hook(probe_ref)
        tiny_gemma2.model(input_ids=one_tok, use_cache=False)
        hr.remove()
        with dc.steering_context(tiny_gemma2, layer=1, delta=delta, prefill_mask=prefill_mask):
            hd = tiny_gemma2.model.layers[1].register_forward_hook(probe_dec)
            try:
                tiny_gemma2.model(input_ids=one_tok, use_cache=False)
            finally:
                hd.remove()
    torch.testing.assert_close(caught_dec["h"], caught_ref["h"] + 0.5, atol=1e-5, rtol=1e-5)


def test_antithetic_controls_zero_mean_and_matched_norm() -> None:
    target = 3.7
    r_vecs = dc.make_antithetic_controls(16, target, n_pairs=10, kind="random", seed=1)
    assert len(r_vecs) == 20
    assert float(torch.stack(r_vecs).mean(dim=0).abs().max()) == pytest.approx(0.0, abs=1e-6)
    for v in r_vecs:
        assert float(v.norm()) == pytest.approx(target, abs=1e-5)

    msa_means = torch.randn(40, 16)
    s_vecs = dc.make_antithetic_controls(
        16, target, n_pairs=10, kind="msa_split", msa_means=msa_means, seed=2
    )
    assert len(s_vecs) == 20
    assert float(torch.stack(s_vecs).mean(dim=0).abs().max()) == pytest.approx(0.0, abs=1e-6)
    for v in s_vecs:
        assert float(v.norm()) == pytest.approx(target, abs=1e-5)


def test_neutral_kl_zero_unsteered_and_positive_steered(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    ref = dc._prepare_neutral_kl_ref(
        tiny_gemma2, tok, ["abcdef", "ghijk"], ["lmnopq", "rstuv"], device="cpu", batch_size=2
    )
    kl0 = dc.eval_neutral_kl(tiny_gemma2, ref, layer=0, delta=torch.zeros(16), device="cpu")
    assert kl0["kl_ar"] == pytest.approx(0.0, abs=1e-6)
    assert kl0["kl_en"] == pytest.approx(0.0, abs=1e-6)
    kl1 = dc.eval_neutral_kl(tiny_gemma2, ref, layer=0, delta=torch.ones(16) * 2.0, device="cpu")
    assert kl1["kl_ar"] > 0.0
    assert kl1["kl_en"] > 0.0


def test_interpolate_at_kl_brackets_and_clamps() -> None:
    kls = [0.0, 0.1, 0.3]
    vals = [0.0, 1.0, 2.0]
    assert dc._interpolate_at_kl(kls, vals, -0.05) == pytest.approx(0.0)
    assert dc._interpolate_at_kl(kls, vals, 0.05) == pytest.approx(0.5)
    assert dc._interpolate_at_kl(kls, vals, 0.20) == pytest.approx(1.5)
    assert dc._interpolate_at_kl(kls, vals, 0.50) == pytest.approx(2.0)


def test_dla_bypass_identity_and_last_layer_zero_indirect(tiny_gemma2: Any) -> None:
    tok = CharTokenizer()
    openings = ["ab", "cdef"]
    words = ["xy", "zwv", "m", "no"]
    pairs = (("xy", "zwv", None, "p1"), ("m", "no", None, "p2"))
    cache = dc._cache_word_bank_pre_norm(
        tiny_gemma2, tok, openings, words, device="cpu", batch_size=3
    )
    ref = dc.score_word_bank(tiny_gemma2, tok, openings, words, device="cpu", batch_size=3)
    np.testing.assert_allclose(cache["base_logp"], ref, atol=1e-4)

    zero_dir = dc.score_word_bank_dla_direct(
        tiny_gemma2, cache, torch.zeros(16), device="cpu", chunk_size=3
    )
    np.testing.assert_allclose(zero_dir, cache["base_logp"], atol=1e-5)

    delta = torch.linspace(-0.4, 0.4, 16)
    base_d = dc._word_bank_pair_diffs(cache["base_logp"], words, pairs)
    dir_lp = dc.score_word_bank_dla_direct(tiny_gemma2, cache, delta, device="cpu", chunk_size=3)
    dir_d = dc._word_bank_pair_diffs(dir_lp, words, pairs)

    # Last layer (L - 1 = 1): direct bypass equals full steered forward pass identically.
    with dc.steering_context(tiny_gemma2, layer=1, delta=delta):
        tot_l1_lp = dc.score_word_bank(
            tiny_gemma2, tok, openings, words, device="cpu", batch_size=3
        )
    tot_l1_d = dc._word_bank_pair_diffs(tot_l1_lp, words, pairs)
    np.testing.assert_allclose(dir_lp, tot_l1_lp, atol=1e-4)
    s1 = dc._summarize_dla_pair(tot_l1_d, dir_d, base_d, 1.0)
    assert abs(s1["delta_indirect"]) < 1e-4
    assert s1["delta_direct"] + s1["delta_indirect"] == pytest.approx(s1["delta_total"], abs=1e-5)

    # Earlier layer (l = 0): exact additivity holds AND downstream block produces nonzero indirect.
    with dc.steering_context(tiny_gemma2, layer=0, delta=delta):
        tot_l0_lp = dc.score_word_bank(
            tiny_gemma2, tok, openings, words, device="cpu", batch_size=3
        )
    tot_l0_d = dc._word_bank_pair_diffs(tot_l0_lp, words, pairs)
    s0 = dc._summarize_dla_pair(tot_l0_d, dir_d, base_d, 1.0)
    assert s0["delta_direct"] + s0["delta_indirect"] == pytest.approx(s0["delta_total"], abs=1e-5)
    assert abs(s0["delta_indirect"]) > 1e-3


def test_sae_decompose_caa_exact_additivity() -> None:
    torch.manual_seed(42)
    d_model, n_lat = 12, 24
    sae = dc.JumpReLUSAE(
        w_enc=torch.randn(d_model, n_lat) * 0.3,
        w_dec=torch.randn(n_lat, d_model) * 0.3,
        b_enc=torch.zeros(n_lat),
        b_dec=torch.randn(d_model) * 0.1,
        threshold=torch.full((n_lat,), 0.1),
    )
    cnt_masri = [3, 4, 2, 5, 3, 4]
    cnt_msa = [4, 3, 3, 2, 5, 4]
    tok_masri = torch.randn(sum(cnt_masri), d_model) + 0.5
    tok_msa = torch.randn(sum(cnt_msa), d_model) - 0.2
    dec = dc.decompose_caa_with_sae(
        sae, tok_masri, cnt_masri, tok_msa, cnt_msa, top_ks=(1, 4, 16, n_lat), batch_size=8
    )
    torch.testing.assert_close(
        dec["v_sae_all"] + dec["v_sae_err"], dec["v_caa"], atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(dec["top_k_vecs"][n_lat], dec["v_sae_all"], atol=1e-5, rtol=1e-5)
    m = dec["metrics"]
    assert m["proj_all"] + m["proj_err"] == pytest.approx(1.0, abs=1e-5)
    assert m["fvu_masri"] + m["r2_masri"] == pytest.approx(1.0, abs=1e-5)
    assert m["fvu_msa"] + m["r2_msa"] == pytest.approx(1.0, abs=1e-5)


def test_partition_sae_three_way_disjoint_and_exhaustive() -> None:
    torch.manual_seed(9)
    n_lat, d_model = 8, 6
    delta_f = torch.randn(n_lat)
    w_dec = torch.randn(n_lat, d_model)
    v_caa = torch.randn(d_model)
    # 0: EN+ (same sign), 1: EN- (same sign), 2: EN opposite sign -> pan,
    # 3: EG+ (same sign, |EN|<=0.5), 4: EG- (same sign, |EN|<=0.5),
    # 5: pan (small EN & EG), 6: pan (EG opposite sign), 7: zero d_ar -> pan
    d_ar = torch.tensor([1.2, -1.0, 1.0, 1.1, -0.9, 0.8, 1.0, 0.0])
    d_en = torch.tensor([0.9, -0.8, -0.7, 0.2, -0.1, 0.3, 0.1, 0.0])
    d_eg = torch.tensor([0.5, -0.4, 0.1, 0.6, -0.5, 0.2, -0.6, 0.4])
    part = dc.partition_sae_register(delta_f, w_dec, d_ar, d_en, d_eg, v_caa=v_caa)

    m_en = part["masks"]["sae_en_register"]
    m_pan = part["masks"]["sae_pan_colloq"]
    m_eg = part["masks"]["sae_eg_specific"]
    assert m_en.tolist() == [True, True, False, False, False, False, False, False]
    assert m_eg.tolist() == [False, False, False, True, True, False, False, False]
    assert m_pan.tolist() == [False, False, True, False, False, True, True, True]
    assert torch.equal(
        m_en.long() + m_pan.long() + m_eg.long(), torch.ones(n_lat, dtype=torch.long)
    )
    assert part["n_opposite_sign_en_ar05"] == 1

    v_sum = (
        part["vectors"]["sae_en_register"]
        + part["vectors"]["sae_pan_colloq"]
        + part["vectors"]["sae_eg_specific"]
    )
    torch.testing.assert_close(v_sum, part["v_sae_all"], atol=1e-5, rtol=1e-5)
    proj_sum = sum(part["stats"][b]["proj_on_sae_all"] for b in dc.REGISTER_BUCKETS)
    assert proj_sum == pytest.approx(1.0, abs=1e-5)


def test_leace_closed_form_zeroes_linear_probe_correlation() -> None:
    torch.manual_seed(123)
    n_pos, n_neg, d = 100, 100, 12
    x_pos = torch.randn(n_pos, d) + 0.9
    x_neg = torch.randn(n_neg, d) - 0.6
    x = torch.cat([x_pos, x_neg], dim=0).double()
    z = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)], dim=0).double()

    for ridge in (0.0, 0.05):
        params = dc.fit_leace_binary(x, z, ridge_frac=ridge)
        a = params["a"].double()
        c = params["c"].double()
        mu = params["mu"].double()
        assert float((c @ a).item()) == pytest.approx(1.0, abs=1e-6)

        x_er = x - ((x - mu) @ c).unsqueeze(-1) * a
        # Mean preserved and cross-covariance zeroed identically for both ridge values.
        torch.testing.assert_close(x_er.mean(dim=0), x.mean(dim=0), atol=1e-5, rtol=1e-5)
        xc_er = x_er - x_er.mean(dim=0)
        zc = z - z.mean()
        cov_after = (xc_er.T @ zc) / len(x)
        assert float(cov_after.abs().max().item()) < 1e-5

        # Check both original OLS probe covariance and rank-aware post-erasure OLS probe norm.
        xc_orig = x - x.mean(dim=0)
        beta_orig = torch.linalg.pinv(xc_orig) @ zc
        pred_orig_er = xc_er @ beta_orig
        assert abs(float((pred_orig_er @ zc).item()) / len(x)) < 1e-6
        if ridge == 0.0:
            assert float(pred_orig_er.norm().item()) < 1e-5

        beta_after = torch.linalg.pinv(xc_er, rcond=1e-5) @ zc
        pred_after = xc_er @ beta_after
        assert float(pred_after.norm().item()) < 1e-5

    # Sufficient-statistics path matches direct fit identically.
    p_direct = dc.fit_leace_binary(x, z, ridge_frac=0.05)
    p_stats = dc.fit_leace_from_stats(
        x_pos.double().sum(0),
        x_neg.double().sum(0),
        x.T @ x,
        n_pos,
        n_neg,
        ridge_frac=0.05,
    )
    for key in ("a", "c", "mu", "v_hat"):
        torch.testing.assert_close(p_stats[key], p_direct[key], atol=1e-6, rtol=1e-6)


def test_erasure_context_multi_layer_skips_bos_and_modifies_tokens(tiny_gemma2: Any) -> None:
    torch.manual_seed(0)
    v_hat = F.normalize(torch.randn(16), dim=0)
    a = torch.randn(16)
    c = a / (a @ a)
    mu = torch.randn(16) * 0.2
    ops: dict[int, dict[str, Any]] = {
        0: {"kind": "ortho", "v_hat": v_hat},
        1: {"kind": "leace", "a": a, "c": c, "mu": mu},
    }
    ids = torch.tensor([[1, 5, 6, 7], [0, 1, 8, 9]], dtype=torch.long)
    prefill_mask = (ids != 0) & (ids != 1)

    ref_l0: dict[str, torch.Tensor] = {}
    er_l0: dict[str, torch.Tensor] = {}

    def grab_ref(_m: Any, _inp: Any, out: Any) -> None:
        ref_l0["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    def grab_er(_m: Any, _inp: Any, out: Any) -> None:
        er_l0["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad():
        h_ref = tiny_gemma2.model(input_ids=ids, use_cache=False).last_hidden_state
        hr = tiny_gemma2.model.layers[0].register_forward_hook(grab_ref)
        tiny_gemma2.model(input_ids=ids, use_cache=False)
        hr.remove()

        with dc.erasure_context(tiny_gemma2, ops, prefill_mask=prefill_mask):
            he = tiny_gemma2.model.layers[0].register_forward_hook(grab_er)
            try:
                h_er = tiny_gemma2.model(input_ids=ids, use_cache=False).last_hidden_state
            finally:
                he.remove()

    assert not torch.allclose(h_er, h_ref)
    torch.testing.assert_close(er_l0["h"][0, 0], ref_l0["h"][0, 0])
    torch.testing.assert_close(er_l0["h"][1, :2], ref_l0["h"][1, :2])
    # Projection onto v_hat at active tokens of layer 0 is zeroed out.
    proj_after = er_l0["h"][0, 1:] @ v_hat
    assert float(proj_after.abs().max().item()) < 1e-5

    # KV-cache decode step (seq_len == 1) erases the lone generated token.
    one_tok = torch.tensor([[7]], dtype=torch.long)
    dec_er: dict[str, torch.Tensor] = {}

    def grab_dec(_m: Any, _inp: Any, out: Any) -> None:
        dec_er["h"] = (out[0] if isinstance(out, tuple) else out).detach().clone()

    with torch.no_grad(), dc.erasure_context(tiny_gemma2, ops, prefill_mask=prefill_mask):
        hd = tiny_gemma2.model.layers[0].register_forward_hook(grab_dec)
        try:
            tiny_gemma2.model(input_ids=one_tok, use_cache=False)
        finally:
            hd.remove()
    assert float((dec_er["h"] @ v_hat).abs().max().item()) < 1e-5
