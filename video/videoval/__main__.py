"""python -m videoval generate|check ...  (executor and validator on one machine, shared store)

  generate --model PATH --store DIR --id ID --prompt TEXT [--frames 81 --height 480 --width 832 ...]
  check    --model PATH --store DIR --id ID --secret HEX [--thresholds FILE] [--min-psnr DB]
"""
import argparse
import json

from .check import Thresholds
from .commit import LatentStore
from .flow import Request, check_end, check_step, generate, pick_step
from .wan import Wan


def main():
    ap = argparse.ArgumentParser(prog="videoval")
    ap.add_argument("cmd", choices=["generate", "check"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--negative", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--frames", type=int, default=81)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--secret", default="00")
    ap.add_argument("--thresholds")
    ap.add_argument("--min-psnr", type=float)
    a = ap.parse_args()
    store, model = LatentStore(a.store), Wan(a.model)
    if a.cmd == "generate":
        req = Request(a.id, a.prompt, a.negative, a.seed, a.steps, frames=a.frames,
                      height=a.height, width=a.width)
        timings = {}
        print(json.dumps(dict(commitment=generate(model, store, [req], timings=timings)[0], seconds=timings)))
        return
    rec = store.record(a.id)
    req, commitment = Request(**rec["meta"]["request"]), rec["commitment"]
    thresholds = Thresholds.from_json(open(a.thresholds).read()) if a.thresholds else None
    secret = bytes.fromhex(a.secret)
    k = pick_step(secret, req.request_id, req.steps)
    step = check_step(model, req, commitment, store.open(a.id, k), store.open(a.id, k + 1), secret, thresholds)
    end = check_end(model, req, commitment, store.open(a.id, req.steps), store.video(a.id), a.min_psnr)
    print(json.dumps(dict(step=step, end=end)))


if __name__ == "__main__":
    main()
