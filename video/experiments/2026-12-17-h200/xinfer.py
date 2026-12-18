"""xinfer.py produce OUT.pt [VIDEOS] | validate IN.pt OUT.jsonl

Honest sampling on one machine (Euler, guidance as one batch of two), every second step saved with
its state, velocity and fingerprint bits; the other machine recomputes the velocity for each saved
state with its own text embeddings and the same batching."""
import json
import sys

import torch

from core import compare, rel_err, scores, variants
from infer import PROMPTS, embed, sample, sigmas, velocity

STEPS, SHAPE = 50, (1, 16, 9, 60, 104)


def produce(out, videos=2):
    pos, neg = embed(PROMPTS[:videos])
    honest = variants([])["honest"]
    sg = sigmas(STEPS)
    items = []
    for i in range(videos):
        seed = bytes([i]) * 32
        noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(1000 + i)).cuda()
        xs, vs = sample(honest, noise, pos[i], neg, sg, batched=True)
        for k in range(0, STEPS, 2):
            bits = {kk: (scores(vs[k], xs[k], [seed], k, kk) > 0).cpu() for kk in (1024, 4096)}
            items.append(dict(vid=i, k=k, x=xs[k].cpu(), v=vs[k].half().cpu(), bits=bits))
    torch.save(dict(items=items, gpu=torch.cuda.get_device_name(0), torch=torch.__version__), out)
    print(f"produced {len(items)} step records on {torch.cuda.get_device_name(0)}", flush=True)


def validate(inp, out):
    d = torch.load(inp, weights_only=False)
    videos = max(it["vid"] for it in d["items"]) + 1
    pos, neg = embed(PROMPTS[:videos])
    honest = variants([])["honest"]
    sg = sigmas(STEPS)
    case = f"{d['gpu'].replace('NVIDIA ', '')}->{torch.cuda.get_device_name(0).replace('NVIDIA ', '')}"
    rows = []
    with open(out, "a") as f:
        for it in d["items"]:
            i, k = it["vid"], it["k"]
            seed = bytes([i]) * 32
            x = it["x"].cuda()
            v = velocity(honest, x, sg[k], pos[i], neg, batched=True)
            row = dict(case=case, vid=i, k=k, sigma=round(float(sg[k]), 4),
                       eps=float(f"{rel_err(it['v'].float().cuda(), v, x)[0]:.5g}"))
            for kk in (1024, 4096):
                fl, mg = compare(it["bits"][kk].cuda(), scores(v, x, [seed], k, kk))
                row[f"flips{kk}"] = fl[0]; row[f"margin{kk}"] = round(mg[0], 4)
            f.write(json.dumps(row) + "\n"); rows.append(row)
    fl = sorted(r["flips4096"] for r in rows); ep = sorted(r["eps"] for r in rows)
    print(f"{case}: {len(rows)} step checks, flips/4096 median {fl[len(fl) // 2]} p90 {fl[int(.9 * len(fl))]} max {fl[-1]}; "
          f"eps median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f}", flush=True)


if sys.argv[1] == "produce":
    produce(sys.argv[2], *(map(int, sys.argv[3:4])))
else:
    validate(sys.argv[2], sys.argv[3])
