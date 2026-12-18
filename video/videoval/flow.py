"""Executor and validator sides of the check.

Executor: generate() samples with Euler steps, writes every latent to the store and returns the
commitment (Merkle root over the latents, hash of the video).
Validator: pick_step() chooses a step from its secret; check_step() takes the two latents around
that step, recovers the velocity the executor used, runs the model once and compares;
check_end() ties the delivered video to the final latent.
"""
import hashlib
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .check import compare
from .commit import leaf_hash, merkle_verify
from .media import decode_mp4, encode_mp4, psnr
from .sampling import euler_step, initial_noise, request_seed, sigmas, velocity_between

NOISE_TOLERANCE = 1e-5


@dataclass(frozen=True)
class Request:
    request_id: str
    prompt: str
    negative_prompt: str = ""
    seed: int = 0
    steps: int = 50
    guidance: float = 5.0
    shift: float = 3.0
    frames: int = 81
    height: int = 480
    width: int = 832
    fps: int = 16


def _sync(model):
    if str(model.device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def generate(model, store, reqs, velocity=None, video_quality: float = 5.0, timings: dict = None):
    """Generate the videos of `reqs` as one batch (same size and schedule). Returns the commitments.

    velocity(k, x) replaces the model call of step k; tests use it to play a dishonest executor."""
    reqs = list(reqs)
    first = reqs[0]
    shape = model.latent_shape(first)
    if any((r.steps, r.shift, model.latent_shape(r)) != (first.steps, first.shift, shape) for r in reqs):
        raise ValueError("requests of one batch must share steps, shift and size")
    sg = sigmas(first.steps, first.shift)
    t = dict(model=0.0, store=0.0, decode=0.0, encode=0.0) if timings is None else timings
    writers = [store.writer(r.request_id, shape, r.steps + 1) for r in reqs]
    x = torch.from_numpy(np.stack([initial_noise(request_seed(r.request_id, r.seed), shape)
                                   for r in reqs])).to(model.device)
    if velocity is None:
        embeds = [model.embed(r.prompt, r.negative_prompt) for r in reqs]
        pos, neg = torch.cat([e[0] for e in embeds]), torch.cat([e[1] for e in embeds])
        guidance = [r.guidance for r in reqs]

        def velocity(k, x):
            return model.velocity(x, sg[k], pos, neg, guidance)

    def save(x):
        t0 = _sync(model)
        data = x.cpu().numpy()
        for i, w in enumerate(writers):
            w.append(data[i])
        t["store"] = t.get("store", 0.0) + time.perf_counter() - t0

    for k in range(first.steps):
        save(x)
        t0 = _sync(model)
        x = euler_step(x, velocity(k, x), sg[k], sg[k + 1])
        t["model"] = t.get("model", 0.0) + _sync(model) - t0
    save(x)
    out = []
    for i, (r, w) in enumerate(zip(reqs, writers)):
        t0 = _sync(model)
        frames = model.decode(x[i:i + 1])
        t1 = _sync(model)
        video = encode_mp4(frames, r.fps, video_quality)
        t["decode"] = t.get("decode", 0.0) + t1 - t0
        t["encode"] = t.get("encode", 0.0) + time.perf_counter() - t1
        out.append(w.finish(video, meta=dict(request=asdict(r))))
    return out


def pick_step(secret: bytes, request_id: str, steps: int) -> int:
    h = hashlib.sha256(b"videoval/step" + secret + request_id.encode()).digest()
    return int.from_bytes(h[:8], "big") % steps


def _opened(commitment, shape, opening) -> bool:
    latent = opening.latent
    return (tuple(latent.shape) == tuple(shape) and bool(np.isfinite(latent).all())
            and merkle_verify(bytes.fromhex(commitment["root"]), leaf_hash(opening.index, latent),
                              opening.index, commitment["leaves"], opening.proof))


def check_step(model, req, commitment, before, after, secret: bytes, thresholds=None, bits: int = 4096):
    """One check of step k = before.index. Returns valid, reason, k, flips, eps, score.

    Without thresholds the result carries the raw statistic and valid is None."""
    k = before.index
    shape = model.latent_shape(req)
    res = dict(valid=False, reason="", k=k, flips=None, eps=None, score=None)
    if (commitment["leaves"] != req.steps + 1 or tuple(commitment["shape"]) != tuple(shape)
            or not 0 <= k < req.steps or after.index != k + 1):
        return dict(res, reason="commitment does not match the request")
    if not (_opened(commitment, shape, before) and _opened(commitment, shape, after)):
        return dict(res, reason="latents do not open the commitment")
    if k == 0:
        noise = initial_noise(request_seed(req.request_id, req.seed), shape)
        if float(np.abs(before.latent - noise).max()) > NOISE_TOLERANCE:
            return dict(res, reason="first latent is not the noise of the request")
    sg = sigmas(req.steps, req.shift)
    x = torch.from_numpy(np.ascontiguousarray(before.latent)).to(model.device)
    x_next = torch.from_numpy(np.ascontiguousarray(after.latent)).to(model.device)
    claimed = velocity_between(x, x_next, sg[k], sg[k + 1])
    pos, neg = model.embed(req.prompt, req.negative_prompt)
    own = model.velocity(x[None], sg[k], pos, neg, [req.guidance])[0]
    seed = hashlib.sha256(b"videoval/bits" + secret + req.request_id.encode()).digest()
    res.update(compare(claimed, own, x, seed, k, bits))
    if thresholds is None:
        return dict(res, valid=None)
    res["score"] = thresholds.score(k, req.steps, res["flips"])
    res["valid"] = thresholds.passes(k, req.steps, res["flips"])
    if not res["valid"]:
        res["reason"] = "velocity differs from the model"
    return res


def check_end(model, req, commitment, last, video: bytes, min_psnr: float = None):
    """The delivered video against the final latent: hash, then frames within the codec tolerance."""
    shape = model.latent_shape(req)
    res = dict(valid=False, reason="", psnr_min=None, psnr_mean=None)
    if last.index != req.steps or not _opened(commitment, shape, last):
        return dict(res, reason="final latent does not open the commitment")
    if hashlib.sha256(video).hexdigest() != commitment["video_sha256"]:
        return dict(res, reason="video does not match the commitment")
    own = model.decode(torch.from_numpy(np.ascontiguousarray(last.latent)).to(model.device)[None])
    frames = decode_mp4(video)
    if frames.shape != own.shape:
        return dict(res, reason="video size does not match the request")
    p = psnr(own, frames)
    res.update(psnr_min=min(p), psnr_mean=sum(p) / len(p))
    if min_psnr is None:
        return dict(res, valid=None)
    res["valid"] = res["psnr_min"] >= min_psnr
    if not res["valid"]:
        res["reason"] = "video is not the decode of the final latent"
    return res
