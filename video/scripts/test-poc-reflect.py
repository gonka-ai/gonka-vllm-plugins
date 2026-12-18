"""test-poc-reflect.py BASE: PoC with per-nonce block reflections on a running vLLM-Omni video node.
Mining rate, replay on the node, replay on Diffusers (both with reflections), wrong block hash, and
the same artifacts replayed without reflections."""
import http.server
import json
import sys
import threading
import time

import httpx

sys.path.insert(0, "/home/ubuntu/gv/work")
from videoval import poc  # noqa: E402
from videoval.wan import Wan  # noqa: E402

BASE = sys.argv[1]
c = httpx.Client(timeout=3600)
got = []


class Hook(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")

    def log_message(self, *a):
        pass


def stat(xs):
    xs = sorted(xs)
    return dict(n=len(xs), median=xs[len(xs) // 2], p90=xs[int(0.9 * (len(xs) - 1))], max=xs[-1])


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 9010), Hook)
threading.Thread(target=srv.serve_forever, daemon=True).start()
head = dict(block_hash="0xbeef", block_height=9, public_key="node-key", node_id=0, node_count=1)
c.post(f"{BASE}/api/v1/pow/init/generate", json=dict(head, batch_size=8, params={}, url="http://127.0.0.1:9010"))
time.sleep(60)
t0 = time.time(); n0 = c.get(f"{BASE}/api/v1/pow/status").json()["stats"]["total_processed"]
time.sleep(60)
n1 = c.get(f"{BASE}/api/v1/pow/status").json()["stats"]["total_processed"]
c.post(f"{BASE}/api/v1/pow/stop")
print(f"mining with reflections: {60 * (n1 - n0) / (time.time() - t0):.0f} nonces/min after warm-up, "
      f"{len(got)} callbacks, encoding {got[0]['encoding']}", flush=True)
arts = [a for p in got for a in p["artifacts"]][:64]
body = dict(head, nonces=[a["nonce"] for a in arts], wait=True, validation=dict(artifacts=arts),
            stat_test=dict(dist_threshold=0.04, p_mismatch=0.001, fraud_threshold=0.01))
r = c.post(f"{BASE}/api/v1/pow/generate", json=body).json()
print(f"replay on the node: mismatch {r['n_mismatch']}/{r['n_total']} fraud {r['fraud_detected']} "
      f"worst call flips {stat([max(p['flips']) for p in r['per_nonce']])}", flush=True)
r = c.post(f"{BASE}/api/v1/pow/generate", json=dict(body, block_hash="0xdead")).json()
print(f"replay with another block hash: mismatch {r['n_mismatch']}/{r['n_total']} fraud {r['fraud_detected']}", flush=True)
model = Wan("/home/ubuntu/gv/models/wan21-1.3b")
r = poc.validate(model, "0xbeef", "node-key", arts)
print(f"replay on Diffusers with reflections: mismatch {r['n_mismatch']}/{r['n_total']} fraud {r['fraud_detected']} "
      f"worst call flips {stat([max(p['flips']) for p in r['per_nonce']])}", flush=True)
r = poc.validate(model, "0xbeef", "node-key", arts, reflect=False)
print(f"replay on Diffusers WITHOUT reflections: mismatch {r['n_mismatch']}/{r['n_total']} fraud {r['fraud_detected']} "
      f"worst call flips {stat([max(p['flips']) for p in r['per_nonce']])}", flush=True)
print("POC-REFLECT-DONE", flush=True)
