"""summarize.py ROWS.jsonl XHW_INFER.jsonl [OUT_THRESHOLDS.json]

Thresholds from the honest checks (H200 records replayed here, and this GPU against itself with a
different batching), then per case: how often one check fails, and how often m pooled checks do.
"""
import json
import random
import sys

sys.path.insert(0, "/home/ubuntu/gv/work")
from videoval.check import Thresholds  # noqa: E402

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["flips"] is not None]
xhw = [dict(case="honest_H200_to_A100", k=r["k"], steps=50, flips=r["flips4096"], eps=r["eps"])
       for r in map(json.loads, open(sys.argv[2]))]
rows = xhw + rows
cases = list(dict.fromkeys(r["case"] for r in rows))
pool = [r for r in rows if r["case"] in ("honest_H200_to_A100", "honest_33f_480x832")]
t = Thresholds.calibrate(pool, margin=1.25)
if len(sys.argv) > 3:
    open(sys.argv[3], "w").write(t.to_json())
print(f"thresholds from {t.samples} honest checks: median flips per schedule part {t.median}, "
      f"limit {t.limit:.2f} (largest honest score {t.limit / 1.25:.2f} x 1.25)")
score = lambda r: t.score(r["k"], r["steps"], r["flips"])  # noqa: E731
random.seed(3)
hs = [score(r) for r in pool]
ms = (4, 16)
thr = {m: sorted(sum(random.choices(hs, k=m)) for _ in range(4000))[int(0.999 * 3999)] for m in ms}
print(f"{'case':24} {'n':>4} {'flips p50':>9} {'max':>5} {'eps p50':>8} {'score max':>9} | "
      f"{'1 check fails %':>15} {'at limit/1.25 %':>15} | " + " ".join(f"{f'm={m} %':>7}" for m in ms))
for c in cases:
    rs = [r for r in rows if r["case"] == c]
    fl = sorted(r["flips"] for r in rs); ep = sorted(r["eps"] for r in rs); sc = [score(r) for r in rs]
    one = 100 * sum(s > t.limit for s in sc) / len(sc)
    tight = 100 * sum(s > t.limit / 1.25 for s in sc) / len(sc)
    pooled = [sum(sum(random.choices(sc, k=m)) > thr[m] for _ in range(2000)) / 20 for m in ms]
    print(f"{c:24} {len(rs):4d} {fl[len(fl) // 2]:9d} {fl[-1]:5d} {ep[len(ep) // 2]:8.4f} {max(sc):9.2f} | "
          f"{one:15.1f} {tight:15.1f} | " + " ".join(f"{p:7.1f}" for p in pooled))
