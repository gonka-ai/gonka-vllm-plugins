"""e2e.py OUT_DIR: the full cycle on Wan 2.1 1.3B through the videoval package.

  1. honest executors (two requests in one batch) checked at every step by a validator that runs
     the model one row at a time, which stands for another honest implementation on this GPU;
  2. dishonest executors through the same path (another model on every step, skipped steps,
     made-up chains);
  3. the delivered video against the final latent, and the cost of the commitment.

One JSON row per check in OUT_DIR/rows.jsonl; timings and video checks in OUT_DIR/extra.jsonl.
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/gv/src")
sys.path.insert(0, "/home/ubuntu/gv/work")
import core  # noqa: E402
from infer import NEG, PROMPTS  # noqa: E402

from videoval.commit import LatentStore  # noqa: E402
from videoval.flow import Request, check_end, check_step, generate  # noqa: E402
from videoval.media import decode_mp4, encode_mp4, psnr  # noqa: E402
from videoval.sampling import euler_step, initial_noise, request_seed, sigmas  # noqa: E402
from videoval.wan import Wan  # noqa: E402

OUT = sys.argv[1]
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
SECRET = b"e2e-secret"
os.makedirs(OUT, exist_ok=True)
store = LatentStore("/home/ubuntu/gv/store")
store.prune(-1)
model = Wan(core.BASE)
rows_f, extra_f = open(f"{OUT}/rows.jsonl", "a"), open(f"{OUT}/extra.jsonl", "a")
print(f"torch {torch.__version__} {torch.cuda.get_device_name(0)}", flush=True)


class View:
    """The honest model's text encoder and VAE with another transformer call."""

    def __init__(self, forward):
        self.forward, self.device = forward, model.device

    def latent_shape(self, req):
        return model.latent_shape(req)

    def embed(self, prompt, negative):
        return model.embed(prompt, negative)

    def velocity(self, x, sigma, pos, neg, guidance):
        return model.velocity(x, sigma, pos, neg, guidance, forward=self.forward)

    def decode(self, x):
        return model.decode(x)


def by_row(x, t, c):
    return torch.cat([model.forward(x[i:i + 1], t[i:i + 1], c[i:i + 1]) for i in range(x.shape[0])])


def other_dit(dit):
    def forward(x, t, c):
        return dit(hidden_states=x.to(model.dtype), timestep=t, encoder_hidden_states=c.to(model.dtype),
                   return_dict=False)[0].float()
    return forward


validator = View(by_row)


def requests(tag, n, frames=33, height=480, width=832):
    return [Request(f"{tag}-{i}", PROMPTS[i], NEG, seed=i, frames=frames, height=height, width=width)
            for i in range(n)]


def extra(**kw):
    extra_f.write(json.dumps(kw) + "\n"); extra_f.flush()


def check_all(case, reqs, commitments, who=None, every=1):
    who = who or validator
    t0, stat = time.perf_counter(), []
    for req, c in zip(reqs, commitments):
        for k in range(0, req.steps, every):
            r = check_step(who, req, c, store.open(req.request_id, k), store.open(req.request_id, k + 1), SECRET)
            row = dict(case=case, req=req.request_id, k=k, steps=req.steps, frames=req.frames,
                       height=req.height, width=req.width, flips=r["flips"],
                       eps=None if r["eps"] is None else float(f"{r['eps']:.5g}"), reason=r["reason"])
            rows_f.write(json.dumps(row) + "\n"); stat.append(row)
        rows_f.flush()
    fl = sorted(r["flips"] for r in stat if r["flips"] is not None)
    ep = sorted(r["eps"] for r in stat if r["eps"] is not None)
    bad = sum(bool(r["reason"]) for r in stat)
    print(f"{case:24} checks {len(stat):4d} flips/4096 min {fl[0]:4d} median {fl[len(fl) // 2]:4d} max {fl[-1]:4d}"
          f" | eps median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f} | rejected before the model {bad}"
          f" | {time.perf_counter() - t0:6.1f}s", flush=True)


def run(case, reqs, velocity=None):
    timings = {}
    t0 = time.perf_counter()
    commitments = generate(model, store, reqs, velocity=velocity, timings=timings)
    extra(kind="generate", case=case, requests=len(reqs), frames=reqs[0].frames, height=reqs[0].height,
          width=reqs[0].width, wall=round(time.perf_counter() - t0, 2),
          **{k: round(v, 3) for k, v in timings.items()},
          latent_mb=round(4 * np.prod(commitments[0]["shape"]) / 1e6, 2), leaves=commitments[0]["leaves"],
          video_kb=[round(len(store.video(r.request_id)) / 1e3, 1) for r in reqs])
    return commitments


def embeds(reqs):
    e = [model.embed(r.prompt, r.negative_prompt) for r in reqs]
    return torch.cat([x[0] for x in e]), torch.cat([x[1] for x in e]), [r.guidance for r in reqs]


def with_model(reqs, view, hold=1):
    """Executor that calls `view` on every hold-th step and reuses the velocity in between."""
    pos, neg, g = embeds(reqs)
    sg, state = sigmas(reqs[0].steps, reqs[0].shift), {}

    def velocity(k, x):
        if k % hold == 0:
            state["v"] = view.velocity(x, sg[k], pos, neg, g)
        return state["v"]
    return velocity


def noise_of(req):
    return torch.from_numpy(initial_noise(request_seed(req.request_id, req.seed), model.latent_shape(req))).cuda()


def fabricate(req, x0):
    """Commit a straight chain from the request's noise to the final latent x0 [C, F, H, W]."""
    noise = noise_of(req)
    w = store.writer(req.request_id, model.latent_shape(req), req.steps + 1)
    for s in sigmas(req.steps, req.shift):
        w.append(((1 - float(s)) * x0 + float(s) * noise).cpu().numpy())
    return w.finish(encode_mp4(model.decode(x0[None]), req.fps))


@torch.inference_mode()
def honest_final(req, steps):
    pos, neg, g = embeds([req])
    sg, x = sigmas(steps, req.shift), noise_of(req)[None]
    for k in range(steps):
        x = euler_step(x, model.velocity(x, sg[k], pos, neg, g), sg[k], sg[k + 1])
    return x[0]


@torch.inference_mode()
def distilled_final(req, forward, ts=(1000, 757, 522)):
    """Three passes of the step-distilled model: predict the clean latent, re-noise, no guidance."""
    pos = model.embed(req.prompt, req.negative_prompt)[0]
    gen = torch.Generator().manual_seed(req.seed + 77)
    x = noise_of(req)[None]
    for i, t in enumerate(ts):
        s = t / 1000
        x0 = x - s * forward(x, torch.full((1,), float(t), device="cuda"), pos)
        if i + 1 < len(ts):
            s2 = ts[i + 1] / 1000
            x = (1 - s2) * x0 + s2 * torch.randn(x.shape, generator=gen).cuda()
    return x0[0]


def want(name):
    return ONLY is None or name in ONLY


# ---------------------------------------------------------------- 1. honest, 33 frames 480x832
if want("honest"):
    reqs = requests("honest33", 4)
    cs = run("honest_33f_480x832", reqs[:2]) + run("honest_33f_480x832", reqs[2:])
    check_all("honest_same", reqs[:1], cs[:1], who=model, every=5)
    check_all("honest_33f_480x832", reqs, cs)
    # the delivered video against the final latent
    frames = {}
    for req, c in zip(reqs, cs):
        last, video = store.open(req.request_id, req.steps), store.video(req.request_id)
        t0 = time.perf_counter()
        r = check_end(model, req, c, last, video)
        frames[req.request_id] = model.decode(torch.from_numpy(last.latent).cuda()[None])
        extra(kind="end", case="own video, quality 5", req=req.request_id, seconds=round(time.perf_counter() - t0, 2),
              psnr_min=round(r["psnr_min"], 2), psnr_mean=round(r["psnr_mean"], 2), reason=r["reason"])
    ids = [r.request_id for r in reqs]
    for q in (2.0, 8.0, 10.0):
        for i in ids:
            p = psnr(frames[i], decode_mp4(encode_mp4(frames[i], 16, q)))
            extra(kind="end", case=f"own video, quality {q:g}", req=i, psnr_min=round(min(p), 2), psnr_mean=round(sum(p) / len(p), 2))
    for a, b in zip(ids, ids[1:] + ids[:1]):
        p = psnr(frames[a], decode_mp4(store.video(b)))
        extra(kind="end", case="video of another request", req=a, psnr_min=round(min(p), 2), psnr_mean=round(sum(p) / len(p), 2))
    store.prune(-1)

# ---------------------------------------------------------------- 2. dishonest executors
distill = other_dit(core.load_dit(f"{core.ROOT}/fastwan-1.3b")) if ONLY is None or ONLY & {"distill", "fab", "end2"} else None
if want("distill"):
    reqs = requests("distill", 2)
    check_all("model:distill", reqs, run("model:distill", reqs, with_model(reqs, View(distill))))
    store.prune(-1)
if want("fp8"):
    fp8 = core.quantized_copy(model.dit, core.fp8_e4m3)
    reqs = requests("fp8", 2)
    check_all("model:fp8", reqs, run("model:fp8", reqs, with_model(reqs, View(other_dit(fp8)))))
    del fp8; store.prune(-1)
if want("skip17"):
    skip = core.Fwd(model.dit, skip=(17,))
    reqs = requests("skip17", 2)
    check_all("model:skip17", reqs, run("model:skip17", reqs, with_model(reqs, View(skip))))
    store.prune(-1)
if want("short"):
    for hold in (2, 5):
        reqs = requests(f"short{hold}", 2)
        check_all(f"short_{hold}", reqs, run(f"short_{hold}", reqs, with_model(reqs, model, hold)))
        store.prune(-1)
if want("fab"):
    for case, final in (("fab_distill3", lambda r: distilled_final(r, distill)),
                        ("fab_short10", lambda r: honest_final(r, 10)),
                        ("fab_honest50", lambda r: honest_final(r, 50))):
        reqs = requests(case, 2)
        check_all(case, reqs, [fabricate(r, final(r)) for r in reqs])
        store.prune(-1)
if want("end2"):
    # a distilled video for the same request against the honest final latent
    for req in requests("end2", 2):
        a = model.decode(honest_final(req, 50)[None])
        b = decode_mp4(encode_mp4(model.decode(distilled_final(req, distill)[None]), 16))
        p = psnr(a, b)
        extra(kind="end", case="distilled video, same request", req=req.request_id,
              psnr_min=round(min(p), 2), psnr_mean=round(sum(p) / len(p), 2))

# ---------------------------------------------------------------- 3. honest, other sizes
if want("sizes"):
    for frames_n, h, w, n in ((33, 320, 576, 4), (81, 480, 832, 2), (17, 480, 832, 2)):
        case = f"honest_{frames_n}f_{h}x{w}"
        reqs = requests(case, n, frames_n, h, w)
        cs = []
        for i in range(0, n, 2):
            cs += run(case, reqs[i:i + 2])
        check_all(case, reqs, cs)
        store.prune(-1)
print("E2E-DONE", flush=True)
