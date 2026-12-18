"""Comparison of the executor's velocity with the validator's, and the decision thresholds.

Both velocities are reduced to sign bits of seeded random sums after two components are removed
that need no model: the part along the input latent and the per-channel mean. The statistic is the
number of bits that differ."""
import hashlib
import json
import struct
from dataclasses import asdict, dataclass

import numpy as np
import torch


def _signs(seed: bytes, step: int, shape, device):
    n = int(np.prod(shape))
    raw = hashlib.shake_256(seed + b"P" + struct.pack(">I", step)).digest(n)
    s = torch.from_numpy(np.frombuffer(raw, np.int8).copy()).reshape(shape).to(device)
    return s.ge(0).float().mul_(2).sub_(1)


def _clean(v, x):
    """v, x: [C, ...]. Remove the component of v along x and the per-channel mean."""
    v, x = v.float(), x.float()
    v = v - x * ((v * x).sum() / x.square().sum())
    return v - v.mean(dim=tuple(range(1, v.dim())), keepdim=True)


def compare(v_claimed, v_own, x, seed: bytes, step: int, bits: int = 4096) -> dict:
    """flips: differing sign bits out of `bits`; eps: relative L2 difference of the cleaned velocities."""
    a, b = _clean(v_claimed, x), _clean(v_own, x)
    signs = _signs(seed, step, tuple(a.shape), a.device)
    n = a.numel() // bits * bits

    def sums(y):
        return (y * signs).reshape(-1)[:n].reshape(-1, bits).sum(0)
    flips = int(((sums(a) > 0) != (sums(b) > 0)).sum())
    eps = float((a.double() - b.double()).norm() / b.double().norm())
    return dict(flips=flips, eps=eps)


@dataclass
class Thresholds:
    """Honest level of `flips` per part of the schedule and the limit for one check.

    score = flips / (median of the part + 1); a check passes when score <= limit."""
    bits: int
    parts: int
    median: list
    limit: float
    samples: int

    def score(self, k: int, steps: int, flips: int) -> float:
        part = min(self.parts - 1, k * self.parts // steps)
        return flips / (self.median[part] + 1.0)

    def passes(self, k: int, steps: int, flips: int) -> bool:
        return self.score(k, steps, flips) <= self.limit

    @classmethod
    def calibrate(cls, rows, bits: int = 4096, parts: int = 5, margin: float = 1.25):
        """rows: honest checks as dicts with k, steps, flips. The limit is the largest honest score
        times `margin`."""
        median = []
        for p in range(parts):
            xs = sorted(r["flips"] for r in rows if min(parts - 1, r["k"] * parts // r["steps"]) == p)
            median.append(float(xs[len(xs) // 2]) if xs else 0.0)
        t = cls(bits, parts, median, 0.0, len(rows))
        t.limit = margin * max(t.score(r["k"], r["steps"], r["flips"]) for r in rows)
        return t

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str):
        return cls(**json.loads(text))
