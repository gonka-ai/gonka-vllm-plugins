"""test-two-nodes.py EXECUTOR_URL VALIDATOR_URL OUT.jsonl TAG

Node A generates with a commitment; node B checks every step, the video, and replays PoC artifacts
that A made. Everything goes over HTTP, B fetches the latents from A."""
import json
import sys
import time

import httpx

sys.path.insert(0, "/home/ubuntu/gv/src")
from infer import NEG, PROMPTS  # noqa: E402

A, B, OUT, TAG = sys.argv[1:5]
c = httpx.Client(timeout=3600)


def stat(xs):
    xs = sorted(xs)
    return dict(n=len(xs), median=xs[len(xs) // 2], p90=xs[int(0.9 * (len(xs) - 1))], max=xs[-1])


rows = []
for i in range(2):
    gen = c.post(f"{A}/v1/videos/committed", json=dict(prompt=PROMPTS[i], negative_prompt=NEG, seed=i, frames=33,
                                                        request_id=f"{TAG}-{int(time.time())}-{i}")).json()
    request, commitment = gen["request"], gen["commitment"]
    for k in range(request["steps"]):
        r = c.post(f"{B}/v1/videos/validation/step",
                   json=dict(request=request, commitment=commitment, executor_url=A, step=k)).json()
        rows.append(dict(case=TAG, req=gen["id"], k=k, steps=request["steps"], flips=r["flips"], eps=r["eps"],
                         score=r["score"], valid=r["valid"]))
    end = c.post(f"{B}/v1/videos/validation/end", json=dict(request=request, commitment=commitment, executor_url=A)).json()
    print(f"{TAG} video {i}: end check valid {end['valid']} psnr_min {end['psnr_min']:.1f}", flush=True)
with open(OUT, "a") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{TAG} steps: flips {stat([r['flips'] for r in rows])} eps {stat([round(r['eps'], 4) for r in rows])} "
      f"score max {max(r['score'] for r in rows):.2f} invalid {sum(not r['valid'] for r in rows)}/{len(rows)}", flush=True)
worst = sorted(rows, key=lambda r: -r["score"])[:5]
print(f"{TAG} worst steps: " + ", ".join(f"k={r['k']} flips={r['flips']} eps={r['eps']:.3f}" for r in worst), flush=True)

head = dict(block_hash="0xfeed", block_height=7, public_key="node-a", node_id=0, node_count=1)
nonces = list(range(64))
arts = c.post(f"{A}/api/v1/pow/generate", json=dict(head, nonces=nonces, wait=True)).json()["artifacts"]
r = c.post(f"{B}/api/v1/pow/generate", json=dict(head, nonces=nonces, wait=True, validation=dict(artifacts=arts),
                                                 stat_test=dict(dist_threshold=0.04, p_mismatch=0.001, fraud_threshold=0.01))).json()
print(f"{TAG} poc: {r['n_total']} nonces, mismatch {r['n_mismatch']}, fraud {r['fraud_detected']}, "
      f"worst call flips of 1024 {stat([max(p['flips']) for p in r['per_nonce']])}", flush=True)
print("TWO-NODES-DONE", flush=True)
