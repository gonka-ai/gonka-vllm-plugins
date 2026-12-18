"""test-mlnode.py MLNODE_URL OUT.json: the released MLNode (container) driving the video node.

Everything goes through MLNode's own API: it starts the model process, proxies /v1/* to it, and
fans its PoC routes out to it."""
import http.server
import json
import os
import sys
import threading
import time

import httpx
import numpy as np

sys.path.insert(0, "/home/ubuntu/gv/work")
sys.path.insert(0, "/home/ubuntu/gv/src")
from infer import NEG, PROMPTS  # noqa: E402

from videoval.check import Thresholds  # noqa: E402
from videoval.commit import Opening  # noqa: E402
from videoval.flow import Request, check_step  # noqa: E402
from videoval.wan import Wan  # noqa: E402

M, OUT = sys.argv[1], sys.argv[2]
MODEL = os.environ.get("GV_MODEL", "/home/ubuntu/gv/models/wan21-1.3b")
c = httpx.Client(timeout=3600)
report = {}


def show(name, value):
    report[name] = value
    print(f"{name}: {json.dumps(value)[:420]}", flush=True)


def stat(xs):
    xs = sorted(xs)
    return dict(n=len(xs), median=xs[len(xs) // 2], max=xs[-1])


show("state_before", c.get(f"{M}/api/v1/state").json())
t0 = time.time()
r = c.post(f"{M}/api/v1/inference/up", json=dict(
    model=MODEL, dtype="auto", additional_args=["--diffusion-attention-backend", "TORCH_SDPA", "--max-num-seqs", "1"]))
show("inference_up", dict(http=r.status_code, body=r.json(), seconds=round(time.time() - t0, 1)))
for _ in range(60):                      # MLNode marks the backend healthy on its own probe cycle
    state = c.get(f"{M}/api/v1/state").json()
    if state.get("inference_healthy"):
        break
    time.sleep(2)
show("state_after_up", state)
show("versions", c.get(f"{M}/api/v1/versions").json())

# ---- inference through MLNode's proxy
t0 = time.time()
gen = c.post(f"{M}/v1/videos/committed", json=dict(prompt=PROMPTS[0], negative_prompt=NEG, seed=0, frames=33,
                                                    request_id=f"mlnode-{int(t0)}")).json()
request, commitment, rid = gen["request"], gen["commitment"], gen["id"]
video = c.get(f"{M}/v1/videos/committed/{rid}/content").content
show("inference", dict(seconds=round(time.time() - t0, 1), parts=gen["seconds"], video_bytes=len(video), leaves=commitment["leaves"]))
plain = c.post(f"{M}/v1/videos/sync", data=dict(prompt=PROMPTS[1], size="832x480", num_frames="17", fps="16",
                                                 num_inference_steps="20", guidance_scale="5.0", flow_shift="3.0", seed="1"))
show("engine_native_route", dict(http=plain.status_code, video_bytes=len(plain.content)))

# ---- validation through MLNode: the validator fetches the latents from the executor's MLNode
own = [c.post(f"{M}/v1/videos/validation/step", json=dict(request=request, commitment=commitment, executor_url=M, step=k)).json()
       for k in (0, 13, 27, 49)]
show("validate_steps", [dict(k=r["k"], valid=r["valid"], flips=r["flips"]) for r in own])
show("validate_end", c.post(f"{M}/v1/videos/validation/end", json=dict(request=request, commitment=commitment, executor_url=M)).json())
r = c.post(f"{M}/v1/videos/validation/step", json=dict(request=dict(request, prompt=PROMPTS[2]), commitment=commitment, executor_url=M, step=20)).json()
show("validate_wrong_prompt", dict(valid=r["valid"], flips=r["flips"], reason=r["reason"]))

model, thr = Wan(MODEL), Thresholds.from_json(open("/home/ubuntu/gv/results/e2e/thresholds_xhw.json").read())


def fetch(k):
    r = c.get(f"{M}/v1/videos/committed/{rid}/latents/{k}")
    return Opening(k, np.frombuffer(r.content, "<f4").reshape(json.loads(r.headers["X-Latent-Shape"])),
                   [bytes.fromhex(p) for p in r.headers["X-Merkle-Proof"].split(",") if p])


rows = [check_step(model, Request(**request), commitment, fetch(k), fetch(k + 1), b"independent", thr) for k in (3, 17, 29, 41)]
show("independent_validator", [dict(k=r["k"], valid=r["valid"], flips=r["flips"], eps=round(r["eps"], 4)) for r in rows])
del model

# ---- PoC through MLNode's routes
got = {"generated": [], "validated": []}


class Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        got[self.path.strip("/")].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 9011), Hook)
threading.Thread(target=srv.serve_forever, daemon=True).start()
head = dict(block_hash="0xc0ffee", block_height=42, public_key="node-key", node_id=0, node_count=1,
            params=dict(model=MODEL, seq_len=0))
show("poc_init", c.post(f"{M}/api/v1/inference/pow/init/generate", json=dict(head, url="http://127.0.0.1:9011")).json())
time.sleep(75)
st = c.get(f"{M}/api/v1/inference/pow/status").json()
show("poc_status", dict(status=st["status"], backends=[dict(port=b["port"], status=b["status"], stats=b.get("stats")) for b in st["backends"]]))
show("state_while_mining", c.get(f"{M}/api/v1/state").json())
show("poc_stop", c.post(f"{M}/api/v1/inference/pow/stop").json())
arts = [a for p in got["generated"] for a in p["artifacts"]]
show("poc_callbacks", dict(batches=len(got["generated"]), artifacts=len(arts), first=got["generated"][0]["encoding"]))
sample = arts[:32]
body = dict(head, nonces=[a["nonce"] for a in sample], wait=True, validation=dict(artifacts=sample),
            stat_test=dict(dist_threshold=0.04, p_mismatch=0.001, fraud_threshold=0.01))
r = c.post(f"{M}/api/v1/inference/pow/generate", json=body).json()
show("poc_validate", dict(n_total=r["n_total"], n_mismatch=r["n_mismatch"], fraud=r["fraud_detected"],
                          flips=stat([max(p["flips"]) for p in r["per_nonce"]])))
r = c.post(f"{M}/api/v1/inference/pow/generate", json=dict(body, block_hash="0xdecaf")).json()
show("poc_validate_other_block", dict(n_mismatch=r["n_mismatch"], fraud=r["fraud_detected"]))
q = c.post(f"{M}/api/v1/inference/pow/generate", json=dict(body, wait=False, url="http://127.0.0.1:9011")).json()
for _ in range(120):
    if got["validated"]:
        break
    time.sleep(1)
polled = c.get(f"{M}/api/v1/inference/pow/generate/{q['request_id']}").json()
show("poc_queued", dict(request_id=q["request_id"], callback=bool(got["validated"]), polled=polled.get("status"),
                        n_mismatch=polled.get("n_mismatch")))

show("inference_down", c.post(f"{M}/api/v1/inference/down").json())
time.sleep(5)
show("state_after_down", c.get(f"{M}/api/v1/state").json())
json.dump(report, open(OUT, "w"), indent=1)
print("MLNODE-TEST-DONE", flush=True)
