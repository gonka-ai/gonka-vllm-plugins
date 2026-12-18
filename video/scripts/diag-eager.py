"""diag-eager.py: is node B (eager) wrong, or the way the plugin calls it?
  1. the engine's own /v1/videos/sync on A (compiled) and B (eager), same request: frame PSNR;
  2. PoC artifacts of the same nonces from A, B and Diffusers: bits that differ;
  3. B checks a step of its own committed generation."""
import json
import sys

import httpx
import torch

sys.path.insert(0, "/home/ubuntu/gv/work")
sys.path.insert(0, "/home/ubuntu/gv/src")
from infer import NEG, PROMPTS  # noqa: E402

from videoval import poc  # noqa: E402
from videoval.media import decode_mp4, psnr  # noqa: E402

A, B = "http://127.0.0.1:5001", "http://127.0.0.1:5002"
c = httpx.Client(timeout=3600)


def sync(base):
    r = c.post(f"{base}/v1/videos/sync", data=dict(prompt=PROMPTS[0], negative_prompt=NEG, size="832x480", num_frames="17",
                                                    fps="16", num_inference_steps="20", guidance_scale="5.0",
                                                    flow_shift="3.0", seed="3"))
    return decode_mp4(r.content)


va, vb = sync(A), sync(B)
p = psnr(va, vb)
print(f"engine's own path, compiled vs eager: frames {va.shape} psnr min {min(p):.1f} mean {sum(p) / len(p):.1f}", flush=True)

head = dict(block_hash="0xd1a9", block_height=1, public_key="diag", node_id=0, node_count=1)
nonces = list(range(8))
arts = {n: c.post(f"{u}/api/v1/pow/generate", json=dict(head, nonces=nonces, wait=True)).json()["artifacts"]
        for n, u in (("A", A), ("B", B))}


def diff(x, y):
    return [int((poc.decode(a["vector_b64"]) != poc.decode(b["vector_b64"]))[0].sum()) for a, b in zip(x, y)]


print("poc first-call bits that differ of 1024, A vs B:", diff(arts["A"], arts["B"]), flush=True)
for name, u in (("A", A), ("B", B)):
    again = c.post(f"{u}/api/v1/pow/generate", json=dict(head, nonces=nonces, wait=True)).json()["artifacts"]
    print(f"poc first-call bits that differ, {name} vs {name} again:", diff(arts[name], again), flush=True)

gen = c.post(f"{B}/v1/videos/committed", json=dict(prompt=PROMPTS[0], negative_prompt=NEG, seed=0, frames=17, steps=20,
                                                    request_id="diag-b")).json()
for k in (0, 10, 19):
    r = c.post(f"{B}/v1/videos/validation/step", json=dict(request=gen["request"], commitment=gen["commitment"], executor_url=B, step=k)).json()
    print(f"B checks its own step {k}: flips {r['flips']} eps {r['eps']:.4f}", flush=True)
    r = c.post(f"{A}/v1/videos/validation/step", json=dict(request=gen["request"], commitment=gen["commitment"], executor_url=B, step=k)).json()
    print(f"A checks B's step {k}:     flips {r['flips']} eps {r['eps']:.4f}", flush=True)
print("DIAG-DONE", flush=True)
