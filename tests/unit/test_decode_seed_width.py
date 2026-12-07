"""Decode-scheme seeds under ``poc_stronger_rng``.

The legacy decode base is 32 bits of SHA256 and the routes ignore the public
key, so two (key, nonce) pairs whose bases collide share the decode chain.
These tests pin that the wide base, the key-bound routes and the decode prompt
separate such pairs, and that the legacy path stays bit-identical.
"""
from __future__ import annotations

import asyncio
import dataclasses

import pytest
import torch

from gonka_poc.poc import decode_random as dr
from gonka_poc.poc.gpu_random import (
    _batched_murmur3_32,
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


def test_legacy_step_seeds_bit_identical():
    g = torch.Generator().manual_seed(0)
    base = torch.randint(0, 2**32, (64,), generator=g, dtype=torch.int64)
    prev = torch.randint(0, 16, (64,), generator=g, dtype=torch.int64)
    step = torch.randint(0, 300, (64,), generator=g, dtype=torch.int64)
    key = (prev * dr._MIX_A + step * dr._MIX_B + dr._SALT_DECODE_EMBED) & 0xFFFFFFFF
    want = _batched_murmur3_32(key.view(-1, 1), base.view(-1, 1)).view(-1)
    assert torch.equal(dr._step_seeds(base, step, prev, dr._SALT_DECODE_EMBED), want)


def test_wide_base_separates_legacy_collision():
    n1, n2 = _legacy_collision()
    legacy = dr.decode_base_seeds(BH, PK, [n1, n2], "cpu")
    wide = dr.decode_base_seeds(BH, PK, [n1, n2], "cpu", wide=True)
    assert legacy[0] == legacy[1]
    assert wide[0] != wide[1] and bool(((wide >> 32) != 0).all())
    prev = torch.arange(16, dtype=torch.int64).repeat_interleave(8)
    step = torch.arange(8, dtype=torch.int64).repeat(16)

    def seeds(b):
        return dr._step_seeds(b.expand(prev.numel()).contiguous(), step, prev,
                              dr._SALT_DECODE_EMBED)

    assert torch.equal(seeds(legacy[:1]), seeds(legacy[1:]))
    assert not bool((seeds(wide[:1]) == seeds(wide[1:])).any())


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
    p1 = dr.generate_decode_prompt_wide(BH, PK, n1, dim=64, seq_len=16, device="cpu")
    p2 = dr.generate_decode_prompt_wide(BH, PK, n2, dim=64, seq_len=16, device="cpu")
    assert p1.shape == (16, 64)
    assert not torch.equal(p1[:2], p2[:2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_embed_matches_step_seeds_for_wide_and_legacy_bases():
    from gonka_poc.poc import fused
    if not fused.enabled():
        pytest.skip("needs triton")
    dev, hidden = "cuda", 256
    base = torch.tensor(
        [dr.wide_base_seed(BH, PK, n) for n in range(3)]
        + [_seed_from_string(f"{BH}_{PK}_nonce{n}") for n in range(3)],
        dtype=torch.int64, device=dev)
    step = torch.arange(1, 7, dtype=torch.int64, device=dev)
    prev = torch.arange(6, dtype=torch.int64, device=dev) % 16
    out = torch.zeros(6, hidden, dtype=torch.bfloat16, device=dev)
    mask = torch.ones(6, dtype=torch.bool, device=dev)
    got = fused.embed_synth(out, base, step, prev, torch.zeros_like(out), mask,
                            hidden, dr._SALT_DECODE_EMBED, dr._MIX_A, dr._MIX_B)
    seeds = dr._step_seeds(base, step, prev, dr._SALT_DECODE_EMBED)
    want = dr._batched_normal_t(seeds, hidden, dev).to(out.dtype)
    torch.testing.assert_close(got.float(), want.float(), rtol=0, atol=2e-2)


def test_stronger_rng_refused_when_engine_cannot_carry_it(monkeypatch):
    gq = pytest.importorskip("gonka_poc.poc.generate_queue")

    @dataclasses.dataclass
    class PoCParamsWithoutField:
        block_hash: str
        public_key: str
        block_height: int
        nonce: int

    monkeypatch.setattr(gq, "PoCParams", PoCParamsWithoutField)
    with pytest.raises(RuntimeError, match="poc_stronger_rng"):
        asyncio.run(gq.compute_nonce_artifacts(
            None, [0], BH, PK, 0, 256, 12, poc_decode=True, max_tokens=4,
            poc_stronger_rng=True))
