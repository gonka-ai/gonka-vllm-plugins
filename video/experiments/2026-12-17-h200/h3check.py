"""h3check.py OUT.jsonl TRAJ.pt...: single-step checks on MiniMax H3 trajectories saved by h3cap.py.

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
out_path, files = sys.argv[1], sys.argv[2:]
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


def record(out, case, vid, k, claimed, x, v_val, seed):
    """claimed: the velocity the executor's fingerprint is built from; v_val: the validator's."""
    row = dict(case=case, vid=vid, k=k, eps=float(f"{rel_err(as5(claimed), as5(v_val), as5(x))[0]:.5g}"))
    for kk in (1024, 4096):
        bits = scores(as5(claimed), as5(x), [seed], k, kk) > 0
        fl, mg = compare(bits, scores(as5(v_val), as5(x), [seed], k, kk))
        row[f"flips{kk}"] = fl[0]; row[f"margin{kk}"] = round(mg[0], 4)
    out.write(json.dumps(row) + "\n"); out.flush()
    return row


def summary(name, rows):
    if not rows:
        return
    fl = sorted(r["flips4096"] for r in rows); ep = sorted(r["eps"] for r in rows)
    print(f"{name:10} checks {len(rows):3d} flips/4096 min {fl[0]:4d} median {fl[len(fl) // 2]:4d} max {fl[-1]:4d}"
          f" | eps min {ep[0]:.4f} median {ep[len(ep) // 2]:.4f} max {ep[-1]:.4f}", flush=True)


trajs = [torch.load(f, weights_only=False) for f in files]
s0 = trajs[0]["steps"][0]
print("inputs:", {k: (tuple(v.shape), str(v.dtype)) for k, v in s0.items() if torch.is_tensor(v)}, flush=True)
print("sigmas:", None if trajs[0]["sigmas"] is None else [round(float(x), 4) for x in trajs[0]["sigmas"][:6]], "...", flush=True)
same_shape = s0["hidden_states"].shape == s0["noise_pred"].shape
print("output has the input's shape:", same_shape, flush=True)
with open(out_path, "a") as out:
    rows = {}
    for vid, tj in enumerate(trajs):
        steps = tj["steps"]; n = len(steps)
        seed = bytes([vid + 1]) * 32
        sub = list(range(0, n, 4))
        for k in sub:
            st = steps[k]
            x = st["hidden_states"].cuda()
            honest = st["noise_pred"].cuda()                 # what the honest executor produced
            if not same_shape:
                x = torch.zeros_like(honest)
            v = call(st)
            rows.setdefault("rerun", []).append(record(out, "rerun", vid, k, honest, x, v, seed))
            state["ulp"] = True
            rows.setdefault("ulp", []).append(record(out, "ulp", vid, k, call(st), x, v, seed))
            state["ulp"] = False
            state["skip"] = 25
            rows.setdefault("skip25", []).append(record(out, "skip25", vid, k, call(st), x, v, seed))
            state["skip"] = None
            if k > 0:
                prev = steps[k - 1]["noise_pred"].cuda()
                rows.setdefault("reuse", []).append(record(out, "reuse", vid, k, prev, x, v, seed))
    for name in ("rerun", "ulp", "skip25", "reuse"):
        summary(name, rows.get(name, []))
    # a made-up straight chain: needs the sigma grid and the final latent
    try:
        for vid, tj in enumerate(trajs):
            steps = tj["steps"]; n = len(steps); sg = tj["sigmas"]; asg = tj["audio_sigmas"]
            seed = bytes([vid + 1]) * 32
            last = steps[-1]
            x0 = last["hidden_states"].float() + float(sg[n - 1]) * last["noise_pred"]
            a0 = last["audio_hidden_states"].float() + float(asg[n - 1]) * last["audio_noise_pred"]
            noise, anoise = steps[0]["hidden_states"].float(), steps[0]["audio_hidden_states"].float()
            for k in range(0, n, 4):
                s, sa = float(sg[k]), float(asg[k])
                xk = ((1 - s) * x0 + s * noise).cuda(); ak = ((1 - sa) * a0 + sa * anoise).cuda()
                v = call(steps[k], hs=xk, ahs=ak)
                rows.setdefault("fab_line", []).append(record(out, "fab_line", vid, k, (x0 - noise).cuda(), xk, v, seed))
        summary("fab_line", rows.get("fab_line", []))
    except Exception as e:  # noqa: BLE001
        print("fab_line skipped:", type(e).__name__, str(e)[:200], flush=True)
    for kind in ("fp8", "q8", "q4"):
        set_weights(kind)
        variant = {}
        for vid, tj in enumerate(trajs):
            for k in range(0, len(tj["steps"]), 4):
                variant[(vid, k)] = call(tj["steps"][k])
        set_weights(None)
        for vid, tj in enumerate(trajs):
            seed = bytes([vid + 1]) * 32
            for k in range(0, len(tj["steps"]), 4):
                st = tj["steps"][k]
                x = st["hidden_states"].cuda() if same_shape else torch.zeros_like(variant[(vid, k)])
                v = st["noise_pred"].cuda()          # honest velocity, verified equal to a rerun above
                rows.setdefault(kind, []).append(record(out, kind, vid, k, variant[(vid, k)], x, v, seed))
        summary(kind, rows[kind])
print("H3CHECK-DONE", flush=True)
