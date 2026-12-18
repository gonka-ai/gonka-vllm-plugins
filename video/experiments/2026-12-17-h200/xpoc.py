"""xpoc.py produce OUT.pt [CFG] [N] | validate IN.pt OUT.jsonl

Honest PoC traces made on one machine and replayed on another, same batch size on both sides, so
that what differs is the hardware and its libraries. Rows: flips, margin and output error per symbol."""
import json
import sys

import torch

from core import compare, load_vae, rel_err, variants
from poc import CFGS, Chain, seed_of

B = 8


def produce(out, cfg="ours-noreflect", n=64):
    fwd = variants([])["honest"]
    chain = Chain(load_vae(), 4, **CFGS[cfg])
    seeds = [seed_of(i) for i in range(n)]
    bits_all, y_all = [], []
    for i in range(0, n, B):
        _, bits, io = chain.run(fwd, seeds[i:i + B])
        bits_all.append(torch.stack(bits, 1).cpu())
        y_all.append(torch.stack([y for _, y in io[:chain.steps]], 1).half().cpu())
    torch.save(dict(cfg=cfg, n=n, bits=torch.cat(bits_all), y=torch.cat(y_all),
                    gpu=torch.cuda.get_device_name(0), torch=torch.__version__), out)
    print(f"produced {n} nonces, cfg {cfg}, on {torch.cuda.get_device_name(0)} torch {torch.__version__}", flush=True)


def validate(inp, out):
    d = torch.load(inp, weights_only=False)
    fwd = variants([])["honest"]
    chain = Chain(load_vae(), 4, **CFGS[d["cfg"]])
    n = d["n"]
    seeds = [seed_of(i) for i in range(n)]
    case = f"{d['gpu'].replace('NVIDIA ', '')}->{torch.cuda.get_device_name(0).replace('NVIDIA ', '')}"
    allf, alle = [], []
    with open(out, "a") as f:
        for i in range(0, n, B):
            ids = list(range(i, min(i + B, n)))
            forced = [d["bits"][ids, j].cuda() for j in range(chain.steps + 1)]
            rows, _, io = chain.run(fwd, [seeds[q] for q in ids], forced=forced)
            res = {q: dict(flips=[], margin=[], eps=[]) for q in ids}
            for j in range(chain.steps + 1):
                flips, margin = compare(forced[j], rows[j])
                eps = (rel_err(d["y"][ids, j].float().cuda(), io[j][1], io[j][0], center=chain.center)
                       if j < chain.steps else [0.0] * len(ids))
                for r, q in enumerate(ids):
                    res[q]["flips"].append(flips[r]); res[q]["margin"].append(round(margin[r], 4))
                    res[q]["eps"].append(float(f"{eps[r]:.5g}"))
            for q in ids:
                f.write(json.dumps(dict(case=case, cfg=d["cfg"], nonce=q, **res[q])) + "\n")
                allf += res[q]["flips"][:chain.steps]; alle += res[q]["eps"][:chain.steps]
    allf.sort(); alle.sort()
    print(f"{case} cfg {d['cfg']}: {len(allf)} DiT symbols, flips of {chain.k}: median {allf[len(allf) // 2]} "
          f"p90 {allf[int(.9 * len(allf))]} max {allf[-1]}; eps median {alle[len(alle) // 2]:.4f} max {alle[-1]:.4f}", flush=True)


if sys.argv[1] == "produce":
    produce(sys.argv[2], *(sys.argv[3:4] or ["ours-noreflect"]), *(map(int, sys.argv[4:5])))
else:
    validate(sys.argv[2], sys.argv[3])
