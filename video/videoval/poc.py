"""Proof of compute on a video diffusion transformer.

One nonce is a short chain of transformer calls on synthetic inputs made from the nonce seed. Each
call's output is reduced to sign bits; the next input is made from the seed and those bits, so the
calls cannot run in parallel or be skipped. The artifact is the bits of every call. A validator
replays the chain with the claimed bits enforced and counts the bits that differ per call.
"""
import base64
import hashlib
import math
import struct

import numpy as np
import torch

LATENT = (16, 12, 32, 32)
CONTEXT = (512, 4096)
STEPS = 4
BITS = 1024
BATCH = 8


def nonce_seed(block_hash: str, public_key: str, nonce: int) -> bytes:
    return hashlib.sha256(f"videoval/poc/{block_hash}/{public_key}/{nonce}".encode()).digest()


def _shake(seed: bytes, tag: bytes, index: int, shape, extra: bytes = b"") -> torch.Tensor:
    n = int(np.prod(shape))
    raw = hashlib.shake_256(seed + tag + struct.pack(">I", index) + extra).digest(n)
    return torch.from_numpy(np.frombuffer(raw, np.int8).copy()).reshape(shape)


def _stacked(seeds, tag, index, shape, device, extras=None):
    return torch.stack([_shake(s, tag, index, shape, extras[i] if extras else b"")
                        for i, s in enumerate(seeds)]).to(device)


def _scores(y, x, seeds, index, bits):
    """[B, bits] seeded sums of the output after the part along the input and the per-channel
    mean are removed."""
    y, x = y.float(), x.float()
    dims = tuple(range(1, y.dim()))
    y = y - x * ((y * x).sum(dims, keepdim=True) / x.square().sum(dims, keepdim=True))
    y = y - y.mean(dim=tuple(range(2, y.dim())), keepdim=True)
    signs = _stacked(seeds, b"P", index, tuple(y.shape[1:]), y.device).ge(0).float().mul_(2).sub_(1)
    v = (y * signs).reshape(y.shape[0], -1)
    n = v.shape[1] // bits * bits
    return v[:, :n].reshape(y.shape[0], -1, bits).sum(1)


def _pack(row: torch.Tensor) -> bytes:
    return np.packbits(row.cpu().numpy().astype(np.uint8)).tobytes()


@torch.inference_mode()
def chain(model, seeds, forced=None, latent=LATENT, context=CONTEXT, steps=STEPS, bits=BITS, reflect=True):
    """Run the chain for a batch of nonce seeds. Returns the bits [B, steps, bits] and, with
    `forced` (the claimed bits, same shape), the number of differing bits per call [B, steps].

    With `reflect` every block output of call j is reflected by a vector made from the nonce seed
    and j (model.reflect), so each nonce runs its own function of the model."""
    device = model.device
    c = _stacked(seeds, b"C", 0, context, device).float() / 64
    x = _stacked(seeds, b"X", 0, latent, device).float() / 64
    out, flips = [], []
    try:
        for j in range(steps):
            t = torch.full((len(seeds),), 1000.0 - 1000 * j // steps, device=device)
            if reflect:
                model.reflect(seeds, j)
            own = _scores(model.forward(x, t, c), x, seeds, j, bits) > 0
            out.append(own)
            prior = own
            if forced is not None:
                prior = forced[:, j].to(device)
                flips.append((own != prior).sum(1))
            x = _stacked(seeds, b"X", j + 1, latent, device,
                         [_pack(prior[i]) for i in range(len(seeds))]).float() / 64
    finally:
        if reflect:
            model.reflect(None, 0)
    return torch.stack(out, 1).cpu(), (torch.stack(flips, 1).cpu() if flips else None)


def encode(bits_row: torch.Tensor) -> str:
    return base64.b64encode(_pack(bits_row.reshape(-1))).decode("ascii")


def decode(text: str, steps=STEPS, bits=BITS) -> torch.Tensor:
    raw = np.frombuffer(base64.b64decode(text), np.uint8)
    if raw.size * 8 != steps * bits:
        raise ValueError(f"artifact has {raw.size * 8} bits, {steps * bits} expected")
    return torch.from_numpy(np.unpackbits(raw).astype(bool)).reshape(steps, bits)


ENCODING = dict(dtype="bits", calls=STEPS, bits=BITS, reflect=True)


def generate(model, block_hash: str, public_key: str, nonces, batch: int = BATCH, **shape):
    """Artifacts for the nonces: [{"nonce", "vector_b64"}]."""
    out = []
    for i in range(0, len(nonces), batch):
        part = nonces[i:i + batch]
        got, _ = chain(model, [nonce_seed(block_hash, public_key, n) for n in part], **shape)
        out += [dict(nonce=n, vector_b64=encode(got[r])) for r, n in enumerate(part)]
    return out


def binomial_tail(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k, n + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(v - top) for v in logs))


def validate(model, block_hash: str, public_key: str, artifacts, batch: int = BATCH,
             dist_threshold: float = 0.04, p_mismatch: float = 0.001, fraud_threshold: float = 0.01, **shape):
    """Replay the artifacts. A nonce mismatches when some call differs in more than
    dist_threshold of its bits; the verdict is a binomial test over the nonces."""
    steps, bits = shape.get("steps", STEPS), shape.get("bits", BITS)
    per_nonce, excluded = [], []
    good = []
    for a in artifacts:
        try:
            good.append((a["nonce"], decode(a["vector_b64"], steps, bits)))
        except Exception:  # noqa: BLE001
            excluded.append(a["nonce"])
    for i in range(0, len(good), batch):
        part = good[i:i + batch]
        forced = torch.stack([b for _, b in part])
        _, flips = chain(model, [nonce_seed(block_hash, public_key, n) for n, _ in part], forced=forced, **shape)
        for r, (n, _) in enumerate(part):
            worst = int(flips[r].max())
            per_nonce.append(dict(nonce=n, flips=flips[r].tolist(), mismatch=worst > dist_threshold * bits))
    mismatch = [p["nonce"] for p in per_nonce if p["mismatch"]] + excluded
    n_total = len(artifacts)
    p_value = binomial_tail(len(mismatch), n_total, p_mismatch) if n_total else 1.0
    return dict(n_total=n_total, n_mismatch=len(mismatch), mismatch_nonces=mismatch, per_nonce=per_nonce,
                p_value=p_value, fraud_detected=p_value < fraud_threshold,
                n_excluded=len(excluded), excluded_nonces=excluded)
