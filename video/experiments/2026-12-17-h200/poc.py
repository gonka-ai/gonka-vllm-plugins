"""Video PoC on Wan 2.1 1.3B: the C1 chain (DiT calls chained through sign fingerprints, one VAE
decode) run by a producer variant and replayed by the honest BF16 validator with enforced symbols.

  python poc.py --cfg c1|ours|ours-noreflect --n 128 --out results/poc_<cfg>.jsonl [--cases a,b,...]

One JSON row per nonce and case: bits that disagree, the margin and the relative output error for
every symbol (DiT steps, then the VAE symbol).
"""
import argparse
import hashlib
import json
import time

import torch

from core import DT, compare, load_vae, pack, rel_err, scores, sdpa, stacked, variants

SHAPE = (16, 12, 32, 32)
CTX = (512, 4096)
CFGS = {
    "c1": dict(k=128, center=False, reflect=False),
    "ours": dict(k=1024, center=True, reflect=True),
    "ours-noreflect": dict(k=1024, center=True, reflect=False),
}
# Producer variants. pb/vb: producer/validator batch sizes; reuse: chain steps the producer does not
# compute (it reuses its previous output); blind: no model at all, bits from the average output.
CASES = [
    dict(name="honest_same", pb=8, vb=8),
    dict(name="honest_b1_vs_b8", pb=1, vb=8),
    dict(name="honest_b8_vs_b1", pb=8, vb=1),
    dict(name="honest_b3_vs_b8", pb=3, vb=8),
    dict(name="honest_math_attn", pb=8, vb=8, p_sdpa="math"),
    dict(name="distill", model="distill"),
    dict(name="fp8", model="fp8"),
    dict(name="int8", model="int8"),
    dict(name="int4", model="int4"),
    dict(name="gguf_q8", model="gguf:Q8_0"),
    dict(name="gguf_q4", model="gguf:Q4_K_M"),
    dict(name="skip_block17", model="skip17"),
    dict(name="half_depth", model="half"),
    dict(name="skip_odd_steps", reuse=(1, 3)),
    dict(name="skip_last_step", reuse=(3,)),
    dict(name="blind", blind=True),
]


def seed_of(nonce):
    return hashlib.sha256(f"gv-poc-dec17/{nonce}".encode()).digest()


class Chain:
    def __init__(self, vae, steps, k, center, reflect):
        self.vae, self.steps, self.k, self.center, self.reflect = vae, steps, k, center, reflect
        self.mean, self.std = [torch.tensor(v, device="cuda").view(1, 16, 1, 1, 1)
                               for v in (vae.config.latents_mean, vae.config.latents_std)]

    @torch.inference_mode()
    def run(self, fwd, seeds, forced=None, reuse=(), blind=None):
        """Returns per symbol: scores [B, k], bits [B, k], (input, output) of the producer."""
        b = len(seeds)
        c = stacked(seeds, b"C", 0, CTX).to(DT) / 64
        x = stacked(seeds, b"X", 0, SHAPE).to(DT) / 64
        rows, bits, io = [], [], []
        prev = None
        for j in range(self.steps):
            t = torch.full((b,), 1000 - 1000 * j // self.steps, device="cuda")
            fwd.set_reflections(seeds if self.reflect else None, j)
            if blind is not None:
                y = blind[j].expand(b, *SHAPE)
            elif j in reuse and prev is not None:
                y = prev
            else:
                y = fwd(x, t, c)
            prev = y
            s = scores(y, x, seeds, j, self.k, center=self.center)
            rows.append(s); bits.append(s > 0); io.append((x, y))
            prior = forced[j] if forced is not None else bits[-1]
            x = stacked(seeds, b"X", j + 1, SHAPE, [pack(prior[i]) for i in range(b)]).to(DT) / 64
        fwd.set_reflections(None, 0)
        video = self.vae.decode((x.float() * self.std + self.mean).to(DT), return_dict=False)[0].float()
        s = scores(video, None, seeds, self.steps, self.k, center=True, remove_input=False)
        rows.append(s); bits.append(s > 0); io.append((None, video))
        return rows, bits, io


def run_case(chain, fwds, case, n, out):
    fwd = fwds[case.get("model", "honest")]
    honest = fwds["honest"]
    seeds = [seed_of(i) for i in range(n)]
    pb, vb = case.get("pb", 8), case.get("vb", 8)
    claimed, outputs = {}, {}
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with sdpa(case.get("p_sdpa", "default")):
        for i in range(0, n, pb):
            ss = seeds[i:i + pb]
            _, bits, io = chain.run(fwd, ss, reuse=case.get("reuse", ()), blind=case.get("blind_means"))
            for r in range(len(ss)):
                claimed[i + r] = [bt[r] for bt in bits]
                outputs[i + r] = [y[r] for _, y in io]
    torch.cuda.synchronize(); t_prod = time.perf_counter() - t0
    res = {}
    for i in range(0, n, vb):
        ids = list(range(i, min(i + vb, n)))
        ss = [seeds[q] for q in ids]
        forced = [torch.stack([claimed[q][j] for q in ids]) for j in range(chain.steps + 1)]
        rows, _, io = chain.run(honest, ss, forced=forced)
        for j in range(chain.steps + 1):
            flips, margin = compare(forced[j], rows[j])
            x, y = io[j]
            eps = rel_err(torch.stack([outputs[q][j] for q in ids]), y, x,
                          center=chain.center or j == chain.steps)
            for r, q in enumerate(ids):
                res.setdefault(q, dict(flips=[], margin=[], eps=[]))
                res[q]["flips"].append(flips[r]); res[q]["margin"].append(round(margin[r], 4))
                res[q]["eps"].append(float(f"{eps[r]:.5g}"))
    for q in range(n):
        out.write(json.dumps(dict(case=case["name"], nonce=q, **res[q])) + "\n")
    out.flush()
    mx = [max(res[q]["flips"][:chain.steps]) for q in range(n)]
    me = sorted(max(res[q]["eps"][:chain.steps]) for q in range(n))
    print(f"{case['name']:18} n={n} producer {n * 60 / t_prod:7.1f} nonces/min | DiT symbols: max flips "
          f"median {sorted(mx)[n // 2]:4d} min {min(mx):4d} max {max(mx):4d} of {chain.k} | "
          f"max eps median {me[n // 2]:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="ours"); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4); ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="all")
    a = ap.parse_args()
    cfg = CFGS[a.cfg]
    cases = [c for c in CASES if a.cases == "all" or c["name"] in a.cases.split(",")]
    need = sorted({c["model"] for c in cases if "model" in c})
    fwds = variants(need)
    chain = Chain(load_vae(), a.steps, **cfg)
    print(f"cfg {a.cfg} {cfg} steps {a.steps} torch {torch.__version__} {torch.cuda.get_device_name(0)}", flush=True)
    with open(a.out, "a") as out:
        for case in cases:
            if "model" in case and case["model"] not in fwds:
                print(f"{case['name']:18} skipped: model not available", flush=True)
                continue
            if case.get("blind"):
                # What a producer can know without the model: the average honest output per step.
                cal = [hashlib.sha256(f"gv-poc-calib/{i}".encode()).digest() for i in range(16)]
                acc = None
                for i in range(0, 16, 8):
                    _, _, io = chain.run(fwds["honest"], cal[i:i + 8])
                    ys = [y.mean(0, keepdim=True) for _, y in io[:chain.steps]]
                    acc = ys if acc is None else [p + q for p, q in zip(acc, ys)]
                case = dict(case, blind_means=[y / 2 for y in acc])
            run_case(chain, fwds, case, a.n, out)
    print("POC-DONE", flush=True)


if __name__ == "__main__":
    main()
