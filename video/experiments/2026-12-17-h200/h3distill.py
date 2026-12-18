"""h3distill.py OUT.jsonl TRAJ.pt...: a step-distilled MiniMax H3 (FastH3 Dense, 4 forwards) against
the honest BF16 model.

  distill_step  the distilled weights used for a denoising step of an honest trajectory;
  distill_poc   the distilled weights used for PoC symbols on synthetic inputs;
  fab_distill   four distilled passes produce a final latent, the executor commits a straight chain
                from the seed noise to it, the honest model checks single steps of that chain;
  rerun         the honest model again on the same inputs (must be zero).
"""
import hashlib
import json
import sys

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f

from diffusers import MiniMaxH3Transformer3DModel  # noqa: E402

from core import compare, rel_err, scores, shake  # noqa: E402

DT = torch.bfloat16
BASE, DIST = "/mnt/local/gv/models/minimax-h3", "/mnt/local/gv/models/fasth3-dense"
out_path, files = sys.argv[1], sys.argv[2:]
base = MiniMaxH3Transformer3DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=DT).cuda().eval()
dist = MiniMaxH3Transformer3DModel.from_pretrained(DIST, subfolder="transformer", torch_dtype=DT).cuda().eval()
print("loaded both transformers", flush=True)


@torch.inference_mode()
def call(tr, step, hs=None, ahs=None, ehs=None, t=None):
    kw = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in step.items()
          if k not in ("noise_pred", "audio_noise_pred")}
    if hs is not None:
        kw["hidden_states"] = hs.to(kw["hidden_states"].dtype).cuda()
    if ahs is not None:
        kw["audio_hidden_states"] = ahs.to(kw["audio_hidden_states"].dtype).cuda()
    if ehs is not None:
        kw["encoder_hidden_states"] = ehs.cuda()
    if t is not None:
        kw["timestep"] = torch.full_like(kw["timestep"], t)
    out = tr(**kw, return_dict=False)
    return out[0].float(), out[1].float()


def as5(t):
    return t.float().permute(0, 2, 1)[..., None, None]


def record(out, case, tag, k, claimed, x, v, seed, rows):
    row = dict(case=case, vid=tag, k=k, eps=float(f"{rel_err(as5(claimed), as5(v), as5(x))[0]:.5g}"))
    for kk in (1024, 4096):
        bits = scores(as5(claimed), as5(x), [seed], k, kk) > 0
        fl, mg = compare(bits, scores(as5(v), as5(x), [seed], k, kk))
        row[f"flips{kk}"] = fl[0]; row[f"margin{kk}"] = round(mg[0], 4)
    out.write(json.dumps(row) + "\n"); out.flush()
    rows.setdefault(case, []).append(row)


def summary(name, rows):
    for kk in (1024, 4096):
        fl = sorted(r[f"flips{kk}"] for r in rows)
        ep = sorted(r["eps"] for r in rows)
        print(f"{name:13} checks {len(rows):3d} flips/{kk} min {fl[0]:4d} median {fl[len(fl) // 2]:4d} max {fl[-1]:4d}"
              f" | eps min {ep[0]:.4f} median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f}", flush=True)


trajs = [torch.load(f, weights_only=False) for f in files]
rows = {}
with open(out_path, "a") as out:
    # 1. the distilled weights on steps of an honest trajectory
    for vid, tj in enumerate(trajs):
        seed = bytes([vid + 1]) * 32
        for k in range(0, len(tj["steps"]), 4):
            st = tj["steps"][k]
            x = st["hidden_states"].cuda()
            v, _ = call(base, st)
            record(out, "rerun", vid, k, call(base, st)[0], x, v, seed, rows)
            record(out, "distill_step", vid, k, call(dist, st)[0], x, v, seed, rows)
    summary("rerun", rows["rerun"]); summary("distill_step", rows["distill_step"])

    # 2. PoC symbols on synthetic inputs (as in h3poc.py)
    steps = trajs[0]["steps"]
    scale = float(steps[0]["encoder_hidden_states"].float().std()) / 1.155
    chain = (0, 12, 24, 36)
    for i in range(12):
        seed = hashlib.sha256(f"h3poc/{i}".encode()).digest()
        for j, k in enumerate(chain):
            st = steps[k]
            hs = shake(seed, b"X", j, tuple(st["hidden_states"].shape)).float() / 64
            ahs = shake(seed, b"A", j, tuple(st["audio_hidden_states"].shape)).float() / 64
            ehs = (shake(seed, b"C", 0, tuple(st["encoder_hidden_states"].shape)).float() / 64 * scale).to(DT)
            v, _ = call(base, st, hs, ahs, ehs)
            vd, _ = call(dist, st, hs, ahs, ehs)
            record(out, "distill_poc", i, j, vd, hs.cuda(), v, seed, rows)
    summary("distill_poc", rows["distill_poc"])

    # 3. four distilled passes, then a made-up straight chain checked by the honest model
    for vid, tj in enumerate(trajs):
        st0 = tj["steps"][0]
        seed = bytes([vid + 1]) * 32
        noise, anoise = st0["hidden_states"].float().cuda(), st0["audio_hidden_states"].float().cuda()
        x, a = noise, anoise
        gen = torch.Generator().manual_seed(99 + vid)
        ts = (999, 749, 500, 250)
        for i, t in enumerate(ts):
            s = t / 1000
            v, va = call(dist, st0, x, a, t=1 - s)
            x0, a0 = x + s * v, a + s * va           # H3 predicts a data-ward velocity
            if i + 1 < len(ts):
                s2 = ts[i + 1] / 1000
                x = (1 - s2) * x0 + s2 * torch.randn(x.shape, generator=gen).cuda()
                a = (1 - s2) * a0 + s2 * torch.randn(a.shape, generator=gen).cuda()
        print(f"video {vid}: distilled final latent std {float(x0.std()):.3f}, honest final latent std "
              f"{float((tj['steps'][-1]['hidden_states'].float() + float(tj['sigmas'][-2]) * tj['steps'][-1]['noise_pred']).std()):.3f}", flush=True)
        sg, asg = tj["sigmas"], tj["audio_sigmas"]
        for k in range(0, len(tj["steps"]), 4):
            s, sa = float(sg[k]), float(asg[k])
            xk, ak = (1 - s) * x0 + s * noise, (1 - sa) * a0 + sa * anoise
            v, _ = call(base, tj["steps"][k], xk, ak)
            record(out, "fab_distill", vid, k, x0 - noise, xk, v, seed, rows)
    summary("fab_distill", rows["fab_distill"])
print("H3DISTILL-DONE", flush=True)
