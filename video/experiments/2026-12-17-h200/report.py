"""report.py poc FILE | infer FILE: detection tables from the experiment rows.

Thresholds are set from the honest cases only: a symbol (PoC) or a step check (inference) is flagged
when its flips or its margin exceed the largest honest value. The tables then give the share of
flagged nonces / checks per case.
"""
import collections
import json
import math
import sys


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def poc(path):
    rows = [json.loads(l) for l in open(path)]
    cases = list(dict.fromkeys(r["case"] for r in rows))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["case"]].append(r)
    nsym = len(rows[0]["flips"])
    hon = [r for c in cases if c.startswith("honest") for r in by[c]]
    thr_f = max(max(r["flips"]) for r in hon)
    thr_m = max(max(r["margin"]) for r in hon)
    print(f"{len(rows)} rows, {nsym - 1} DiT symbols + 1 VAE symbol per nonce")
    print(f"honest maxima over {len(hon)} nonces: flips {thr_f}, margin {thr_m:.3f} -> a symbol is flagged above either")
    print(f"{'case':18} {'n':>4} | {'flips per DiT symbol: p50 p90 max':>34} | {'eps p50':>8} {'eps max':>8} | "
          f"{'nonce flagged %':>15} | {'symbols flagged %':>17}")
    for c in cases:
        rs = by[c]
        fl = [f for r in rs for f in r["flips"][:nsym - 1]]
        ep = [e for r in rs for e in r["eps"][:nsym - 1]]
        sym = [(f > thr_f or m > thr_m) for r in rs for f, m in zip(r["flips"], r["margin"])]
        non = [any(f > thr_f or m > thr_m for f, m in zip(r["flips"], r["margin"])) for r in rs]
        print(f"{c:18} {len(rs):4d} | {q(fl, .5):12d} {q(fl, .9):6d} {max(fl):6d}         | {q(ep, .5):8.4f} {max(ep):8.4f} | "
              f"{100 * sum(non) / len(non):15.1f} | {100 * sum(sym) / len(sym):17.1f}")


def infer(path):
    rows = [json.loads(l) for l in open(path)]
    cases = list(dict.fromkeys(r["case"] for r in rows))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["case"]].append(r)
    hon = [r for c in cases if c.startswith(("honest", "ulp")) for r in by[c]]
    print(f"{len(rows)} step checks; honest: {len(hon)}")
    for kk in (1024, 4096):
        thr_f = max(r[f"flips{kk}"] for r in hon)
        thr_m = max(r[f"margin{kk}"] for r in hon)
        rate = sum(r[f"flips{kk}"] for r in hon) / (kk * len(hon))
        bound = rate * kk + 2.576 * math.sqrt(kk * rate * (1 - rate)) + 0.5
        print(f"\nfingerprint of {kk} bits: honest flip rate {rate:.5f}, honest max flips {thr_f}, max margin {thr_m:.3f};"
              f" binomial 99.5% bound {bound:.1f}")
        print(f"{'case':20} {'checks':>6} | {'flips p10 p50 p90 max':>26} | {'eps p50':>8} {'p10':>8} | "
              f"{'flagged % (> honest max)':>24} | {'flagged % (binomial)':>20}")
        for c in cases:
            rs = by[c]
            fl = [r[f"flips{kk}"] for r in rs]
            ep = [r["eps"] for r in rs]
            a = [r[f"flips{kk}"] > thr_f or r[f"margin{kk}"] > thr_m for r in rs]
            b = [r[f"flips{kk}"] > bound for r in rs]
            print(f"{c:20} {len(rs):6d} | {q(fl, .1):6d} {q(fl, .5):6d} {q(fl, .9):6d} {max(fl):6d} | {q(ep, .5):8.4f} {q(ep, .1):8.4f} | "
                  f"{100 * sum(a) / len(a):24.1f} | {100 * sum(b) / len(b):20.1f}")
    kk = 4096
    thr_f = max(r[f"flips{kk}"] for r in hon); thr_m = max(r[f"margin{kk}"] for r in hon)
    print("\nflagged % by position of the checked step (4096 bits, threshold = honest max)")
    steps = max(r["k"] for r in rows) + 1
    edges = [0, steps // 5, 2 * steps // 5, 3 * steps // 5, 4 * steps // 5, steps]
    print(f"{'case':20} " + " ".join(f"{f'k {a}-{b - 1}':>9}" for a, b in zip(edges, edges[1:])))
    for c in cases:
        cells = []
        for a, b in zip(edges, edges[1:]):
            rs = [r for r in by[c] if a <= r["k"] < b]
            cells.append(f"{100 * sum(r[f'flips{kk}'] > thr_f or r[f'margin{kk}'] > thr_m for r in rs) / max(1, len(rs)):9.1f}")
        print(f"{c:20} " + " ".join(cells))


{"poc": poc, "infer": infer}[sys.argv[1]](sys.argv[2])


def pooled(path, key="flips4096", honest_prefix=("honest", "ulp", "rerun"), draws=4000):
    """Detection when m random checks of one executor are pooled: the sum of flips is compared with
    the 99.9th percentile of the same sum over honest checks (drawn with replacement)."""
    import random
    rows = [json.loads(l) for l in open(path)]
    if key not in rows[0]:
        key = "flips"
    cases = list(dict.fromkeys(r["case"] for r in rows))

    def vals(c):
        out = []
        for r in rows:
            if r["case"] == c:
                v = r[key]
                out += v[:-1] if isinstance(v, list) else [v]      # PoC rows: DiT symbols only
        return out
    # The honest reference is the noisiest honest configuration: executor and validator that differ
    # (batch size, kernels). Identical reruns give zero and would only lower the threshold.
    hc = {c: vals(c) for c in cases if c.startswith(honest_prefix)}
    top = max(sum(v) / len(v) for v in hc.values())
    hon = [x for v in hc.values() if sum(v) / len(v) >= 0.8 * top for x in v]
    random.seed(1)
    print(f"\npooled detection, statistic = sum of {key} over m checks; honest pool: {len(hon)} checks, "
          f"mean {sum(hon) / len(hon):.1f}")
    ms = (1, 2, 4, 8, 16, 32)
    thr = {}
    for m in ms:
        sums = sorted(sum(random.choices(hon, k=m)) for _ in range(draws))
        thr[m] = sums[int(0.999 * (draws - 1))]
    print(f"{'case':20} " + " ".join(f"{f'm={m}':>7}" for m in ms) + "   (% of draws above the honest 99.9% level)")
    print(f"{'threshold':20} " + " ".join(f"{thr[m]:7d}" for m in ms))
    for c in cases:
        v = vals(c)
        cells = []
        for m in ms:
            hits = sum(sum(random.choices(v, k=m)) > thr[m] for _ in range(1000))
            cells.append(f"{hits / 10:7.1f}")
        print(f"{c:20} " + " ".join(cells))


if len(sys.argv) > 3 and sys.argv[3] == "pooled":
    pooled(sys.argv[2])


def pooled_by_position(path, key="flips4096", bins=5, draws=4000):
    """As `pooled`, but each check's flips are divided by the honest median for that part of the
    schedule, since the honest noise depends on the noise level of the checked step."""
    import random
    rows = [json.loads(l) for l in open(path)]
    if "k" not in rows[0]:
        return
    cases = list(dict.fromkeys(r["case"] for r in rows))
    steps = max(r["k"] for r in rows) + 1
    hc = {c: [r for r in rows if r["case"] == c] for c in cases if c.startswith(("honest", "ulp"))}
    top = max(sum(r[key] for r in v) / len(v) for v in hc.values())
    hon = [r for v in hc.values() if sum(r[key] for r in v) / len(v) >= 0.8 * top for r in v]

    def b(r):
        return min(bins - 1, r["k"] * bins // steps)
    med = {}
    for i in range(bins):
        xs = sorted(r[key] for r in hon if b(r) == i)
        med[i] = xs[len(xs) // 2] if xs else 1
    norm = lambda r: r[key] / (med[b(r)] + 1.0)  # noqa: E731
    random.seed(2)
    hv = [norm(r) for r in hon]
    ms = (1, 2, 4, 8, 16, 32)
    thr = {m: sorted(sum(random.choices(hv, k=m)) for _ in range(draws))[int(0.999 * (draws - 1))] for m in ms}
    print(f"\npooled detection with flips divided by the honest median of the schedule part (medians {list(med.values())})")
    print(f"{'case':20} " + " ".join(f"{f'm={m}':>7}" for m in ms) + "   (% of draws above the honest 99.9% level)")
    for c in cases:
        v = [norm(r) for r in rows if r["case"] == c]
        print(f"{c:20} " + " ".join(f"{sum(sum(random.choices(v, k=m)) > thr[m] for _ in range(1000)) / 10:7.1f}" for m in ms))


if len(sys.argv) > 3 and sys.argv[3] == "pooled":
    pooled_by_position(sys.argv[2])
