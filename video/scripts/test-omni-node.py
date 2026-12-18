"""test-omni-node.py BASE_URL OUT.json: drive a running video node (vLLM-Omni + gonka_video) over HTTP.

  1. inference with a commitment;
  2. the node validates its own generation over HTTP (single steps, the delivered video, a wrong
     commitment);
  3. an independent validator (Diffusers, eager) checks every step of that generation, taking the
     latents over HTTP as another node would;
  4. PoC through the node's routes with a callback receiver; replay on the node and on Diffusers.
"""
import http.server
import json
import sys
import threading
import time

import httpx
import numpy as np

sys.path.insert(0, "/home/ubuntu/gv/work")
sys.path.insert(0, "/home/ubuntu/gv/src")
from infer import NEG, PROMPTS  # noqa: E402

from videoval import poc  # noqa: E402
from videoval.check import Thresholds  # noqa: E402
from videoval.commit import Opening  # noqa: E402
from videoval.flow import Request, check_end, check_step  # noqa: E402
from videoval.wan import Wan  # noqa: E402

BASE, OUT = sys.argv[1], sys.argv[2]
THR = "/home/ubuntu/gv/results/e2e/thresholds_xhw.json"
report = {}
http_ = httpx.Client(timeout=3600)


def show(name, value):
    report[name] = value
    print(f"{name}: {json.dumps(value)[:400]}", flush=True)


def stat(xs):
    xs = sorted(xs)
    return dict(n=len(xs), median=xs[len(xs) // 2], max=xs[-1])


# ---- 1. inference with a commitment
t0 = time.time()
gen = http_.post(f"{BASE}/v1/videos/committed", json=dict(
    prompt=PROMPTS[0], negative_prompt=NEG, seed=0, frames=33, request_id=f"omni-{int(t0)}")).json()
request, commitment, rid = gen["request"], gen["commitment"], gen["id"]
video = http_.get(f"{BASE}/v1/videos/committed/{rid}/content").content
show("inference", dict(seconds=round(time.time() - t0, 1), parts=gen["seconds"], video_bytes=len(video),
                       leaves=commitment["leaves"], shape=commitment["shape"]))

# ---- 2. the node validates its own generation over HTTP
own = [http_.post(f"{BASE}/v1/videos/validation/step",
                  json=dict(request=request, commitment=commitment, executor_url=BASE, step=k)).json()
       for k in (0, 7, 19, 31, 49)]
show("self_step", [dict(k=r["k"], valid=r["valid"], flips=r["flips"], score=round(r["score"], 2) if r["score"] is not None else None, reason=r["reason"]) for r in own])
show("self_secret_step", http_.post(f"{BASE}/v1/videos/validation/step",
                                    json=dict(request=request, commitment=commitment, executor_url=BASE)).json())
show("self_end", http_.post(f"{BASE}/v1/videos/validation/end",
                            json=dict(request=request, commitment=commitment, executor_url=BASE)).json())
bad = dict(commitment, root="00" * 32)
show("wrong_commitment", http_.post(f"{BASE}/v1/videos/validation/step",
                                    json=dict(request=request, commitment=bad, executor_url=BASE, step=5)).json())
other = dict(request, prompt=PROMPTS[1])
r = http_.post(f"{BASE}/v1/videos/validation/step",
               json=dict(request=other, commitment=commitment, executor_url=BASE, step=20)).json()
show("wrong_prompt", dict(valid=r["valid"], flips=r["flips"], reason=r["reason"]))

# ---- 3. an independent validator on Diffusers checks every step
model, thr = Wan("/home/ubuntu/gv/models/wan21-1.3b"), Thresholds.from_json(open(THR).read())


def fetch(k):
    r = http_.get(f"{BASE}/v1/videos/committed/{rid}/latents/{k}")
    return Opening(k, np.frombuffer(r.content, "<f4").reshape(json.loads(r.headers["X-Latent-Shape"])),
                   [bytes.fromhex(p) for p in r.headers["X-Merkle-Proof"].split(",") if p])


req = Request(**request)
rows = [check_step(model, req, commitment, fetch(k), fetch(k + 1), b"validator-secret", thr)
        for k in range(req.steps)]
show("cross_engine_steps", dict(flips=stat([r["flips"] for r in rows]), eps=stat([round(r["eps"], 4) for r in rows]),
                                score_max=round(max(r["score"] for r in rows), 2), limit=round(thr.limit, 2),
                                invalid=sum(not r["valid"] for r in rows)))
show("cross_engine_end", check_end(model, req, commitment, fetch(req.steps), video, 20.0))

# ---- 4. PoC through the node's routes
got = {"generated": [], "validated": []}


class Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        got[self.path.strip("/")].append(body)
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 9009), Hook)
threading.Thread(target=srv.serve_forever, daemon=True).start()
head = dict(block_hash="0xabc123", block_height=100, public_key="node-key", node_id=0, node_count=1)
show("poc_init", http_.post(f"{BASE}/api/v1/pow/init/generate",
                            json=dict(head, batch_size=8, params=dict(model="wan2.1"), url="http://127.0.0.1:9009")).json())
time.sleep(90)
status = http_.get(f"{BASE}/api/v1/pow/status").json()
show("poc_status", dict(status=status["status"], stats=status["stats"]))
show("poc_stop", http_.post(f"{BASE}/api/v1/pow/stop").json())
arts = [a for p in got["generated"] for a in p["artifacts"]]
show("poc_callbacks", dict(batches=len(got["generated"]), artifacts=len(arts),
                           nonces=[a["nonce"] for a in arts[:10]], artifact_chars=len(arts[0]["vector_b64"]),
                           per_minute=round(60 * status["stats"]["nonces_per_second"], 1)))
sample = arts[:32]
body = dict(head, nonces=[a["nonce"] for a in sample], wait=True, validation=dict(artifacts=sample),
            stat_test=dict(dist_threshold=0.04, p_mismatch=0.001, fraud_threshold=0.01))
r = http_.post(f"{BASE}/api/v1/pow/generate", json=body).json()
show("poc_replay_same_node", dict(n_total=r["n_total"], n_mismatch=r["n_mismatch"], fraud=r["fraud_detected"],
                                  flips=stat([max(p["flips"]) for p in r["per_nonce"]])))
r = http_.post(f"{BASE}/api/v1/pow/generate", json=dict(body, block_hash="0xother")).json()
show("poc_replay_other_block", dict(n_mismatch=r["n_mismatch"], fraud=r["fraud_detected"]))
q = http_.post(f"{BASE}/api/v1/pow/generate", json=dict(body, wait=False, url="http://127.0.0.1:9009")).json()
for _ in range(120):
    if got["validated"]:
        break
    time.sleep(1)
show("poc_queued", dict(queued=q["status"], callback=bool(got["validated"]),
                        polled=http_.get(f"{BASE}/api/v1/pow/generate/{q['request_id']}").json()["status"]))
r = poc.validate(model, "0xabc123", "node-key", sample)
show("poc_replay_diffusers", dict(n_total=r["n_total"], n_mismatch=r["n_mismatch"], fraud=r["fraud_detected"],
                                  flips=stat([max(p["flips"]) for p in r["per_nonce"]])))
json.dump(report, open(OUT, "w"), indent=1)
print("NODE-TEST-DONE", flush=True)
