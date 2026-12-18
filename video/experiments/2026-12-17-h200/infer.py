"""Inference validation for flow-matching video diffusion (Wan 2.1 1.3B), one step at a time.

The executor samples a video (Euler steps, classifier-free guidance, noise from the seed) and
commits, for every step k, a sign fingerprint of the velocity it used at the state x_k. The
validator takes x_k for a step, runs the model once (conditional + unconditional pass) and compares
its own velocity to the committed fingerprint. Here every step of every video is checked, so each
row is one possible spot check.

  python infer.py --out results/infer.jsonl [--videos 8] [--steps 50] [--frames 33] [--cases a,b]

Executor variants: honest; another model on every step (distilled, quantized, a skipped block);
fewer real steps with the rest filled in (short_r); a fabricated straight chain from the seed noise
to a final latent that was obtained some cheaper way (fab_*).
"""
import argparse
import json
import time

import torch

from core import BASE, DT, compare, load_vae, rel_err, scores, sdpa, variants

PROMPTS = [
    "A red fox running through deep snow in a pine forest, golden hour, cinematic",
    "Aerial shot of waves breaking on a black sand beach, slow motion",
    "A barista pouring latte art in a busy cafe, shallow depth of field",
    "Time-lapse of clouds moving over a mountain ridge at sunrise",
    "A robot arm assembling a watch on a workbench, macro shot",
    "Two children flying a kite on a windy hill, handheld camera",
    "A sailboat crossing a calm bay at dusk, wide shot",
    "Close-up of rain drops falling on a window with city lights behind",
    "A chef tossing vegetables in a flaming wok, kitchen interior",
    "A herd of horses galloping across a dusty plain, tracking shot",
    "An astronaut walking on a rocky red planet, dust in the air",
    "A street musician playing violin in an old European square",
    "A koi pond with falling cherry blossoms, top-down view",
    "A train passing through a snowy valley, drone following",
    "A potter shaping a clay vase on a spinning wheel, warm light",
    "Fireworks over a river at night with reflections on the water",
]
NEG = "blurry, low quality, static, distorted, watermark, text"
G = 5.0


def sigmas(n, shift=3.0):
    s = torch.linspace(1, 0, n + 1, dtype=torch.float64)
    return shift * s / (1 + (shift - 1) * s)


@torch.inference_mode()
def embed(prompts):
    from diffusers import WanPipeline
    pipe = WanPipeline.from_pretrained(BASE, transformer=None, vae=None, torch_dtype=DT)
    pipe.text_encoder.cuda()
    pos, neg = [], None
    for p in prompts:
        pe, ne = pipe.encode_prompt(prompt=p, negative_prompt=NEG, do_classifier_free_guidance=True,
                                    num_videos_per_prompt=1, max_sequence_length=512, device="cuda")
        pos.append(pe); neg = ne
    del pipe
    torch.cuda.empty_cache()
    return pos, neg


@torch.inference_mode()
def velocity(fwd, x, s, cp, cn, batched):
    """Guided velocity at state x [B, C, F, H, W] and noise level s."""
    b = x.shape[0]
    t = torch.full((b,), float(s) * 1000, device="cuda")
    if batched:
        out = fwd(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cp.expand(b, -1, -1), cn.expand(b, -1, -1)]))
        vc, vu = out[:b], out[b:]
    else:
        vc = fwd(x, t, cp.expand(b, -1, -1)); vu = fwd(x, t, cn.expand(b, -1, -1))
    return vu + G * (vc - vu)


@torch.inference_mode()
def sample(fwd, noise, cp, cn, sg, batched=True, hold=1):
    """Euler chain on the grid sg. With hold=r the model runs on every r-th step only and its
    velocity is reused in between. Returns states x_0..x_N and the velocity claimed per step."""
    xs, vs, x, v = [noise], [], noise, None
    for k in range(len(sg) - 1):
        if k % hold == 0:
            v = velocity(fwd, x, sg[k], cp, cn, batched)
        x = x + float(sg[k + 1] - sg[k]) * v
        xs.append(x); vs.append(v)
    return xs, vs


@torch.inference_mode()
def few_step(fwd, noise, cp, ts=(1000, 757, 522), seed=0):
    """Few-step generation of a step-distilled model: predict the clean latent, re-noise to the
    next level, no guidance."""
    gen = torch.Generator().manual_seed(seed + 77)
    x = noise
    for i, t in enumerate(ts):
        s = t / 1000
        v = fwd(x, torch.full((x.shape[0],), float(t), device="cuda"), cp)
        x0 = x - s * v
        if i + 1 < len(ts):
            s2 = ts[i + 1] / 1000
            x = (1 - s2) * x0 + s2 * torch.randn(x.shape, generator=gen).cuda()
    return x0


def line(noise, x0, sg):
    """Straight chain between the seed noise and a final latent, and its constant velocity."""
    xs = [(1 - float(s)) * x0 + float(s) * noise for s in sg]
    return xs, [noise - x0] * (len(sg) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--videos", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--height", type=int, default=480); ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--cases", default="all"); ap.add_argument("--save-latents", default="")
    a = ap.parse_args()
    shape = (1, 16, (a.frames - 1) // 4 + 1, a.height // 8, a.width // 8)
    sg = sigmas(a.steps)
    pos, neg = embed(PROMPTS[:a.videos])
    fwds = variants(["distill", "fp8", "int8", "int4", "gguf:Q8_0", "gguf:Q4_K_M", "skip17"])
    honest = fwds["honest"]
    print(f"latent {shape} steps {a.steps} torch {torch.__version__} {torch.cuda.get_device_name(0)}", flush=True)

    def executor(case, i, noise):
        cp = pos[i]
        if case == "honest":            # CFG as one batch of two
            return sample(honest, noise, cp, neg, sg, batched=True)
        if case == "honest_same":       # exactly what the validator runs
            return sample(honest, noise, cp, neg, sg, batched=False)
        if case == "honest_math_attn":
            with sdpa("math"):
                return sample(honest, noise, cp, neg, sg, batched=True)
        if case == "honest_b4":         # two videos in one batch, CFG batched: batch of four
            j = (i + 1) % a.videos
            n2 = torch.randn(shape, generator=torch.Generator().manual_seed(5000 + j)).cuda()
            xs, vs = sample(honest, torch.cat([noise, n2]), torch.cat([cp, pos[j]]), neg, sg, batched=True)
            return [x[:1] for x in xs], [v[:1] for v in vs]
        if case.startswith("model:"):
            return sample(fwds[case[6:]], noise, cp, neg, sg, batched=True)
        if case.startswith("short_"):
            return sample(honest, noise, cp, neg, sg, batched=True, hold=int(case[6:]))
        if case == "fab_distill3":      # 3 distilled passes, then a made-up chain
            return line(noise, few_step(fwds["distill"], noise, cp, seed=i), sg)
        if case == "fab_short10":       # 10 honest steps, then a made-up chain
            xs, _ = sample(honest, noise, cp, neg, sigmas(10), batched=True)
            return line(noise, xs[-1], sg)
        if case == "fab_honest50":      # the right final latent, but a made-up chain
            xs, _ = sample(honest, noise, cp, neg, sg, batched=True)
            return line(noise, xs[-1], sg)
        raise ValueError(case)

    cases = ["honest_same", "honest", "honest_b4", "honest_math_attn",
             "model:distill", "model:fp8", "model:int8", "model:int4", "model:gguf:Q8_0",
             "model:gguf:Q4_K_M", "model:skip17", "short_2", "short_5",
             "fab_distill3", "fab_short10", "fab_honest50"]
    if a.cases != "all":
        cases = [c for c in cases if c in a.cases.split(",")]
    cases = [c for c in cases if not c.startswith("model:") or c[6:] in fwds]
    cases = [c for c in cases if c != "fab_distill3" or "distill" in fwds]
    with open(a.out, "a") as out:
        for case in cases:
            t0 = time.perf_counter(); stat = []
            for i in range(a.videos):
                seed = bytes([i]) * 32
                noise = torch.randn(shape, generator=torch.Generator().manual_seed(1000 + i)).cuda()
                xs, vs = executor(case, i, noise)
                if a.save_latents and case in ("honest", "fab_distill3", "model:distill") and i < 2:
                    torch.save(xs[-1].cpu(), f"{a.save_latents}/{case.replace(':', '_')}_{i}.pt")
                for k in range(a.steps):
                    claimed = {kk: scores(vs[k], xs[k], [seed], k, kk) > 0 for kk in (1024, 4096)}
                    v = velocity(honest, xs[k], sg[k], pos[i], neg, batched=False)
                    row = dict(case=case, vid=i, k=k, sigma=round(float(sg[k]), 4),
                               eps=float(f"{rel_err(vs[k], v, xs[k])[0]:.5g}"))
                    for kk in (1024, 4096):
                        fl, mg = compare(claimed[kk], scores(v, xs[k], [seed], k, kk))
                        row[f"flips{kk}"] = fl[0]; row[f"margin{kk}"] = round(mg[0], 4)
                    out.write(json.dumps(row) + "\n"); stat.append(row)
                out.flush()
            fl = sorted(r["flips4096"] for r in stat); ep = sorted(r["eps"] for r in stat)
            print(f"{case:20} checks {len(stat):4d} flips/4096 min {fl[0]:4d} median {fl[len(fl) // 2]:4d} max {fl[-1]:4d}"
                  f" | eps median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f} | {time.perf_counter() - t0:6.1f}s", flush=True)
    print("INFER-DONE", flush=True)


if __name__ == "__main__":
    main()
