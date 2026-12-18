"""h3poc.py OUT.jsonl TRAJ.pt: PoC-style symbols on MiniMax H3 with synthetic inputs.

The layout tensors of a saved trajectory are reused; the video latent, audio latent and text
embeddings are seeded pseudo-random tensors, as in the C1 chain. Below: the helpers of h3check.py.

For a subset of the saved denoising steps the honest BF16 transformer recomputes the video velocity
from the saved inputs and compares it with what an executor could have claimed:
  rerun      the same computation again (expected: identical);
  ulp        the same computation with 8 elements of the embedded sequence moved by one BF16 ulp:
             a stand-in for "another honest implementation" (other kernels, batch, hardware);
  fp8/q8/q4  the transformer with quantized matrix weights (float8 e4m3; 8- and 4-bit integers with a
             scale per 32 weights);
  skip25     transformer block 25 skipped;
  reuse      the velocity of the previous step reused (a skipped step);
  fab_line   a made-up straight chain from the seed noise to the true final latent.
"""
import json
import sys

import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f

from diffusers import MiniMaxH3Transformer3DModel  # noqa: E402

from core import compare, fp8_e4m3, rel_err, scores  # noqa: E402

PATH = "/mnt/local/gv/models/minimax-h3"
DT = torch.bfloat16
out_path, files = sys.argv[1], sys.argv[2:3]
tr = MiniMaxH3Transformer3DModel.from_pretrained(PATH, subfolder="transformer", torch_dtype=DT).cuda().eval()
blocks = tr.transformer_blocks
state = {"skip": None, "ulp": False}


def block_hook(i):
    def hook(mod, args, kwargs, out):
        if state["skip"] == i:
            src = args[0] if args else kwargs.get("hidden_states")
            return (src, *out[1:]) if isinstance(out, tuple) else src
        return out
    return hook


def ulp_hook(mod, args, kwargs):
    """Move 8 fixed elements of the block's first tensor input by one BF16 ulp."""
    if not state["ulp"]:
        return None
    h = args[0] if args else kwargs["hidden_states"]
    v = h.float().clone().reshape(-1)
    g = torch.Generator().manual_seed(7)
    idx = torch.randint(0, v.numel(), (8,), generator=g).cuda()
    e = torch.floor(torch.log2(v[idx].abs().clamp(min=1e-30)))
    v[idx] = v[idx] + torch.pow(2.0, e - 7)
    h2 = v.reshape(h.shape).to(h.dtype)
    if args:
        return (h2, *args[1:]), kwargs
    kwargs = dict(kwargs); kwargs["hidden_states"] = h2
    return args, kwargs


for i, b in enumerate(blocks):
    b.register_forward_hook(block_hook(i), with_kwargs=True)
blocks[0].register_forward_pre_hook(ulp_hook, with_kwargs=True)


@torch.inference_mode()
def call(step, hs=None, ahs=None):
    kw = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in step.items()
          if k not in ("noise_pred", "audio_noise_pred")}
    if hs is not None:
        kw["hidden_states"] = hs.to(kw["hidden_states"].dtype)
    if ahs is not None:
        kw["audio_hidden_states"] = ahs.to(kw["audio_hidden_states"].dtype)
    out = tr(**kw, return_dict=False)
    return out[0].float()


def as5(t):
    """[1, rows, C] -> [1, C, rows, 1, 1] so that the fingerprint centers per channel."""
    return t.float().permute(0, 2, 1)[..., None, None]


def int_blocks(w, bits, width=32):
    w = w.float()
    rows, cols = w.shape
    pad = (-cols) % width
    f = torch.nn.functional.pad(w, (0, pad)).reshape(rows, -1, width)
    qmax = 2 ** (bits - 1) - 1
    scale = (f.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12)
    return (torch.round(f / scale).clamp(-qmax, qmax) * scale).reshape(rows, -1)[:, :cols]


QUANT = {"fp8": fp8_e4m3, "q8": lambda w: int_blocks(w, 8), "q4": lambda w: int_blocks(w, 4)}
linears = [m for m in tr.modules() if isinstance(m, torch.nn.Linear) and m.weight.dim() == 2]
backup = None


def set_weights(kind):
    global backup
    with torch.no_grad():
        if backup is None:
            backup = [m.weight.detach().cpu().clone() for m in linears]
        for m, w in zip(linears, backup):
            w = w.cuda()
            m.weight.copy_((QUANT[kind](w) if kind else w).to(m.weight.dtype))



import hashlib

from core import shake

tj = torch.load(files[0], weights_only=False)
steps = tj["steps"]
real = steps[0]["encoder_hidden_states"].float()
scale = float(real.std()) / 1.155          # int8 / 64 has a standard deviation of about 1.155
NONCES, CHAIN = 12, (0, 12, 24, 36)
print(f"text embeddings: real std {float(real.std()):.3f}; nonces {NONCES}, chain steps use the layout of denoising steps {CHAIN}", flush=True)


def inputs(i, j):
    seed = hashlib.sha256(f"h3poc/{i}".encode()).digest()
    st = dict(steps[CHAIN[j]])
    st["hidden_states"] = shake(seed, b"X", j, tuple(st["hidden_states"].shape)).float() / 64
    st["audio_hidden_states"] = shake(seed, b"A", j, tuple(st["audio_hidden_states"].shape)).float() / 64
    st["encoder_hidden_states"] = (shake(seed, b"C", 0, tuple(st["encoder_hidden_states"].shape)).float() / 64 * scale).to(DT)
    return seed, st


def measure(out, case, i, j, claimed, x, v, seed):
    row = dict(case=case, nonce=i, step=j, eps=float(f"{rel_err(as5(claimed), as5(v), as5(x))[0]:.5g}"))
    for kk in (1024, 4096):
        bits = scores(as5(claimed), as5(x), [seed], j, kk) > 0
        fl, mg = compare(bits, scores(as5(v), as5(x), [seed], j, kk))
        row[f"flips{kk}"] = fl[0]; row[f"margin{kk}"] = round(mg[0], 4)
    out.write(json.dumps(row) + "\n"); out.flush()
    return row


def summary(name, rows):
    fl = sorted(r["flips1024"] for r in rows); ep = sorted(r["eps"] for r in rows)
    print(f"{name:10} symbols {len(rows):3d} flips/1024 min {fl[0]:4d} median {fl[len(fl) // 2]:4d} max {fl[-1]:4d}"
          f" | eps min {ep[0]:.4f} median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f}", flush=True)


with open(out_path, "a") as out:
    honest, rows = {}, {}
    for i in range(NONCES):
        for j in range(len(CHAIN)):
            seed, st = inputs(i, j)
            x = st["hidden_states"].cuda()
            v = call(st); honest[(i, j)] = v.cpu()
            rows.setdefault("rerun", []).append(measure(out, "rerun", i, j, call(st), x, v, seed))
            state["ulp"] = True
            rows.setdefault("ulp", []).append(measure(out, "ulp", i, j, call(st), x, v, seed))
            state["ulp"] = False
            state["skip"] = 25
            rows.setdefault("skip25", []).append(measure(out, "skip25", i, j, call(st), x, v, seed))
            state["skip"] = None
    # what can be claimed without the model: the average honest output of the other nonces
    for i in range(NONCES):
        for j in range(len(CHAIN)):
            seed, st = inputs(i, j)
            mean = torch.stack([honest[(q, j)] for q in range(NONCES) if q != i]).mean(0).cuda()
            rows.setdefault("blind", []).append(measure(out, "blind", i, j, mean, st["hidden_states"].cuda(), honest[(i, j)].cuda(), seed))
            if j > 0:   # a skipped chain step: the previous output reused
                rows.setdefault("reuse", []).append(measure(out, "reuse", i, j, honest[(i, j - 1)].cuda(), st["hidden_states"].cuda(), honest[(i, j)].cuda(), seed))
    for name in ("rerun", "ulp", "skip25", "reuse", "blind"):
        summary(name, rows[name])
    for kind in ("fp8", "q8", "q4"):
        set_weights(kind)
        var = {}
        for i in range(NONCES):
            for j in range(len(CHAIN)):
                seed, st = inputs(i, j)
                var[(i, j)] = call(st)
        set_weights(None)
        for i in range(NONCES):
            for j in range(len(CHAIN)):
                seed, st = inputs(i, j)
                rows.setdefault(kind, []).append(measure(out, kind, i, j, var[(i, j)], st["hidden_states"].cuda(), honest[(i, j)].cuda(), seed))
        summary(kind, rows[kind])
print("H3POC-DONE", flush=True)
