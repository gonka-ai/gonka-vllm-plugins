"""Decode-scheme seeds.

A 32-bit decode base (the scheme's former derivation) let two (key, nonce)
pairs whose bases collide share the decode chain, and the routes ignored the
public key. These tests pin that the 63-bit base, the key-bound routes and the
decode prompt separate such pairs.
"""
from __future__ import annotations

import hashlib

import pytest
import torch

from gonka_poc.poc import decode_random as dr
from gonka_poc.poc.gpu_random import (
    _normal,
    _seed_from_string,
    generate_inputs_concat_murmur,
)

BH = "ab" * 32
PK = "02" + "11" * 32


def _legacy_collision(limit=400_000):
    seen = {}
    for n in range(limit):
        s = _seed_from_string(f"{BH}_{PK}_nonce{n}")
        if s in seen:
            return seen[s], n
        seen[s] = n
    pytest.skip("no legacy base collision in range")


def test_base_separates_legacy_collision():
    n1, n2 = _legacy_collision()
    base = dr.decode_base_seeds(BH, PK, [n1, n2], "cpu")
    assert base[0] != base[1] and bool(((base >> 32) != 0).all())
    prev = torch.arange(16, dtype=torch.int64).repeat_interleave(8)
    step = torch.arange(8, dtype=torch.int64).repeat(16)

    def seeds(b):
        return dr._step_seeds(b.expand(prev.numel()).contiguous(), step, prev,
                              dr._SALT_DECODE_EMBED)

    assert not bool((seeds(base[:1]) == seeds(base[1:])).any())


def test_route_seed_binds_public_key():
    assert dr.route_base_seed(BH, 7, 3) == f"{BH}_n7_route_layer_3"
    a = dr.route_base_seed(BH, 7, 3, "02aa")
    b = dr.route_base_seed(BH, 7, 3, "02bb")
    assert _seed_from_string(a) != _seed_from_string(b)


def test_decode_prompt_shares_no_prefix_on_legacy_collision():
    n1, n2 = _legacy_collision()
    # concat-murmur's first segment comes from the legacy seed itself.
    concat = generate_inputs_concat_murmur(BH, PK, [n1, n2], dim=64, seq_len=16,
                                           device="cpu")
    assert torch.equal(concat[0, :2], concat[1, :2])
    p1 = dr.generate_decode_prompt(BH, PK, n1, dim=64, seq_len=16, device="cpu")
    p2 = dr.generate_decode_prompt(BH, PK, n2, dim=64, seq_len=16, device="cpu")
    assert p1.shape == (16, 64)
    assert not torch.equal(p1[:2], p2[:2])


@pytest.mark.parametrize("seq_len,dim", [(16, 64), (3, 7), (1, 17)])
def test_decode_prompt_batched_draw_matches_per_segment_draws(seq_len, dim):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = seq_len * dim
    seg_len = (n + 7) // 8
    h = hashlib.sha256(f"{BH}_{PK}_nonce5_decode_prompt".encode()).digest()
    subs = [int.from_bytes(h[j:j + 4], "big") for j in range(0, 32, 4)]
    want = torch.cat([_normal(s, min(seg_len, n - k * seg_len), dev)
                      for k, s in enumerate(subs) if k * seg_len < n])
    got = dr.generate_decode_prompt(BH, PK, 5, dim=dim, seq_len=seq_len,
                                    device=dev, dtype=torch.float32)
    assert torch.equal(got.view(-1), want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_embed_matches_step_seeds():
    from gonka_poc.poc import fused
    if not fused.enabled():
        pytest.skip("needs triton")
    dev, hidden = "cuda", 256
    base = dr.decode_base_seeds(BH, PK, list(range(6)), dev)
    step = torch.arange(1, 7, dtype=torch.int64, device=dev)
    prev = torch.arange(6, dtype=torch.int64, device=dev) % 16
    out = torch.zeros(6, hidden, dtype=torch.bfloat16, device=dev)
    mask = torch.ones(6, dtype=torch.bool, device=dev)
    got = fused.embed_synth(out, base, step, prev, torch.zeros_like(out), mask,
                            hidden, dr._SALT_DECODE_EMBED, dr._MIX_A, dr._MIX_B)
    seeds = dr._step_seeds(base, step, prev, dr._SALT_DECODE_EMBED)
    want = dr._batched_normal_t(seeds, hidden, dev).to(out.dtype)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-2)
