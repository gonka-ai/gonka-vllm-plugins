"""batchdiag.py: is one DiT forward bit-identical for the same item at different batch sizes,
and if not, where does it first differ?"""
import hashlib

import torch

from core import DT, Fwd, load_dit, stacked

SHAPE, CTX = (16, 12, 32, 32), (512, 4096)
dit = load_dit(); fwd = Fwd(dit)
seeds = [hashlib.sha256(f"bd/{i}".encode()).digest() for i in range(32)]
x = stacked(seeds, b"X", 0, SHAPE).to(DT) / 64
c = stacked(seeds, b"C", 0, CTX).to(DT) / 64
caps = {}


def cap(name):
    def hook(mod, args, kwargs, out):
        caps[name] = (out[0] if isinstance(out, tuple) else out)[:1].float().clone()
    return hook


dit.patch_embedding.register_forward_hook(cap("patch_embedding"), with_kwargs=True)
dit.condition_embedder.register_forward_hook(lambda m, a, k, o: caps.__setitem__("cond", [t[:1].float().clone() for t in o if torch.is_tensor(t)]), with_kwargs=True)
for i, blk in enumerate(dit.blocks):
    blk.register_forward_hook(cap(f"block{i:02d}"), with_kwargs=True)


def run(b):
    t = torch.full((b,), 500, device="cuda")
    caps.clear()
    y = fwd(x[:b], t, c[:b])[:1]
    return y, dict(caps)


ref, rcaps = run(8)
for b in (1, 2, 3, 4, 8, 16, 32):
    y, cp = run(b)
    d = ((y - ref).norm() / ref.norm()).item()
    first = next((n for n in sorted(k for k in cp if k != "cond") if not torch.equal(cp[n], rcaps[n])), None)
    cond = all(torch.equal(p, q) for p, q in zip(cp["cond"], rcaps["cond"]))
    print(f"batch {b:2d} vs 8: identical {torch.equal(y, ref)}  rel diff {d:.2e}  first differing stage: {first}  cond embeds equal: {cond}", flush=True)
# batch 1 padded to 2 by repeating the item
t = torch.full((2,), 500, device="cuda")
y = fwd(x[:1].repeat(2, 1, 1, 1, 1), t, c[:1].repeat(2, 1, 1))[:1]
print("batch 1 repeated to 2 vs 8: identical", torch.equal(y, ref), f"rel diff {((y - ref).norm() / ref.norm()).item():.2e}")
# the same in float32
dit.float()
import core
core.DT = torch.float32
ref32 = None
for b in (8, 1, 2):
    t = torch.full((b,), 500, device="cuda")
    y = dit(hidden_states=x[:b].float(), timestep=t, encoder_hidden_states=c[:b].float(), return_dict=False)[0][:1].float()
    if ref32 is None:
        ref32 = y
    print(f"float32 batch {b} vs 8: identical {torch.equal(y, ref32)} rel diff {((y - ref32).norm() / ref32.norm()).item():.2e}; "
          f"bf16 vs float32 rel diff {((ref - ref32).norm() / ref32.norm()).item():.2e}", flush=True)
