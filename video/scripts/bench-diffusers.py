"""bench-diffusers.py stock|videoval: Wan 2.1 1.3B, 480x832, 50 steps, guidance 5, B requests at once.

stock:    Diffusers WanPipeline (UniPC, guidance as two model calls), B prompts in one call.
videoval: the videoval executor (Euler, guidance as one call on a batch of 2B rows, every latent
          stored and hashed), B requests in one batch.
Prints wall time per batch and videos per minute."""
import sys
import time

import torch

sys.path.insert(0, "/home/ubuntu/gv/work")
sys.path.insert(0, "/home/ubuntu/gv/src")
from infer import NEG, PROMPTS  # noqa: E402

P = "/home/ubuntu/gv/models/wan21-1.3b"
print(f"torch {torch.__version__} {torch.cuda.get_device_name(0)}", flush=True)


def report(name, frames, b, wall, extra=""):
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.cuda.reset_peak_memory_stats()
    print(f"BENCH {name} frames {frames} batch {b}: {wall:.1f}s, {60 * b / wall:.2f} videos/min, "
          f"peak {peak:.1f} GiB {extra}", flush=True)


if sys.argv[1] == "stock":
    from diffusers import AutoencoderKLWan, WanPipeline
    vae = AutoencoderKLWan.from_pretrained(P, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(P, vae=vae, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    def run(frames, b):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pipe(prompt=PROMPTS[:b], negative_prompt=[NEG] * b, height=480, width=832, num_frames=frames,
             num_inference_steps=50, guidance_scale=5.0,
             generator=torch.Generator("cuda").manual_seed(1), output_type="np")
        torch.cuda.synchronize()
        return time.perf_counter() - t0
    run(17, 1)
    for frames, bs in ((33, (1, 4)),):
        for b in bs:
            report("diffusers-stock", frames, b, run(frames, b))
else:
    from videoval.commit import LatentStore
    from videoval.flow import Request, generate
    from videoval.wan import Wan
    model, store = Wan(P), LatentStore("/home/ubuntu/gv/store-bench")
    store.prune(-1)

    def run(frames, b, tag):
        t, t0 = {}, time.perf_counter()
        generate(model, store, [Request(f"{tag}-{i}", PROMPTS[i], NEG, seed=i, frames=frames) for i in range(b)],
                 timings=t)
        wall = time.perf_counter() - t0
        store.prune(-1)
        return wall, " ".join(f"{k} {v:.1f}" for k, v in t.items())
    run(17, 1, "warm")
    for frames, bs in ((33, (1, 2, 4, 8)), (81, (1, 4))):
        for b in bs:
            wall, parts = run(frames, b, f"b{frames}x{b}")
            report("videoval", frames, b, wall, f"| {parts}")
