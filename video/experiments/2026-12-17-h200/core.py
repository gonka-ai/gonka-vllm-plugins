"""Shared pieces of the video PoC / inference-validation experiment on Wan 2.1.

- model loading and the cheaper variants a dishonest producer could run
  (step-distilled weights, quantized weights, skipped blocks);
- the step fingerprint: sign bits of a seeded random projection of one DiT output;
- seeded per-block Householder reflections (the decode-PoC transform, for DiT blocks).
"""
import contextlib
import hashlib
import struct

import numpy as np
import torch

ROOT = "/mnt/local/gv/models"
BASE = f"{ROOT}/wan21-1.3b"
DT = torch.bfloat16


def shake(seed: bytes, tag: bytes, index: int, shape, extra: bytes = b"") -> torch.Tensor:
    """Deterministic int8 tensor (CPU) from a 32-byte seed."""
    n = int(np.prod(shape))
    raw = hashlib.shake_256(seed + tag + struct.pack(">I", index) + extra).digest(n)
    return torch.from_numpy(np.frombuffer(raw, np.int8).copy()).reshape(shape)


def stacked(seeds, tag, index, shape, extras=None) -> torch.Tensor:
    return torch.stack([
        shake(s, tag, index, shape, extras[i] if extras is not None else b"")
        for i, s in enumerate(seeds)
    ]).cuda()


# ---------------------------------------------------------------- fingerprint
def scores(y, x, seeds, index, k, center=True, remove_input=True):
    """[B, k] projection scores of one model output per batch item.

    y: [B, C, F, H, W] output, x: the input it was computed from (or None).
    The component of y along x and the per-channel mean over positions are removed:
    both can be produced without running the model. The rest is multiplied by seeded
    signs and summed over disjoint coordinate sets, one per bit.
    """
    y = y.float()
    b = y.shape[0]
    if remove_input and x is not None:
        z = x.float()
        dims = tuple(range(1, y.dim()))
        y = y - z * ((y * z).sum(dims, keepdim=True) / z.square().sum(dims, keepdim=True))
    if center:
        y = y - y.mean(dim=tuple(range(2, y.dim())), keepdim=True)
    signs = stacked(seeds, b"P", index, tuple(y.shape[1:])).ge(0).float().mul_(2).sub_(1)
    v = (y * signs).reshape(b, -1)
    n = v.shape[1] // k * k
    return v[:, :n].reshape(b, -1, k).sum(1)


def pack(bits_row: torch.Tensor) -> bytes:
    return np.packbits(bits_row.cpu().numpy().astype(np.uint8)).tobytes()


def compare(claimed_bits, local_scores):
    """Per item: number of disagreeing bits and the C1 margin (sum of |local score| at the
    disagreeing bits over the RMS of all local scores)."""
    mism = claimed_bits != (local_scores > 0)
    flips = mism.sum(1)
    rms = local_scores.double().square().mean(1).sqrt()
    margin = (local_scores.double().abs() * mism).sum(1) / rms
    return flips.tolist(), margin.tolist()


def rel_err(a, b, x=None, center=True):
    """Relative L2 difference of two outputs after the same cleaning as `scores`."""
    def clean(y):
        y = y.float()
        if x is not None:
            z = x.float()
            dims = tuple(range(1, y.dim()))
            y = y - z * ((y * z).sum(dims, keepdim=True) / z.square().sum(dims, keepdim=True))
        if center:
            y = y - y.mean(dim=tuple(range(2, y.dim())), keepdim=True)
        return y.reshape(y.shape[0], -1).double()
    a, b = clean(a), clean(b)
    return ((a - b).norm(dim=1) / b.norm(dim=1)).tolist()


# ---------------------------------------------------------------- models
def load_dit(path=BASE, subfolder="transformer"):
    from diffusers import WanTransformer3DModel
    m = WanTransformer3DModel.from_pretrained(path, subfolder=subfolder, torch_dtype=DT)
    return m.cuda().eval()


def load_vae(path=BASE):
    from diffusers import AutoencoderKLWan
    return AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=DT).cuda().eval()


def load_gguf(file):
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel
    m = WanTransformer3DModel.from_single_file(
        file, quantization_config=GGUFQuantizationConfig(compute_dtype=DT),
        config=BASE, subfolder="transformer", torch_dtype=DT)
    return m.cuda().eval()


def fp8_e4m3(w: torch.Tensor) -> torch.Tensor:
    """Round to the float8 e4m3 grid (what an `fp8_e4m3fn` checkpoint stores)."""
    w = w.float()
    a = w.abs().clamp(max=448.0)
    e = torch.floor(torch.log2(a.clamp(min=2.0 ** -9))).clamp(min=-6.0)
    step = torch.pow(2.0, e - 3)
    return w.sign() * torch.round(a / step) * step


def int_rows(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-row integer quantization with `bits` bits."""
    w = w.float()
    flat = w.reshape(w.shape[0], -1)
    qmax = 2 ** (bits - 1) - 1
    scale = (flat.abs().amax(1, keepdim=True) / qmax).clamp(min=1e-12)
    return (torch.round(flat / scale).clamp(-qmax, qmax) * scale).reshape(w.shape)


def quantized_copy(dit, fn):
    """A copy of the transformer whose matrix weights went through `fn` (stored back in BF16)."""
    import copy
    m = copy.deepcopy(dit)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Conv3d)):
                mod.weight.copy_(fn(mod.weight).to(mod.weight.dtype))
    return m.eval()


class Fwd:
    """Callable transformer with optional block skipping and per-block reflections."""

    def __init__(self, dit, skip=()):
        self.dit = dit
        self.skip = set(skip)
        self.table = None      # [n_blocks, B, dim] unit vectors, or None
        # Several Fwd may share one transformer: the hooks are installed once per
        # transformer and act for whichever Fwd is running the call.
        if not hasattr(dit, "_gv_active"):
            dit._gv_active = None
            for i, blk in enumerate(dit.blocks):
                blk.register_forward_hook(self._hook(dit, i), with_kwargs=True)

    @staticmethod
    def _hook(dit, i):
        def hook(mod, args, kwargs, out):
            act = dit._gv_active
            if act is None:
                return out
            if i in act.skip:
                out = args[0] if args else kwargs["hidden_states"]
            if act.table is not None:
                v = act.table[i].unsqueeze(1)                      # [B, 1, dim]
                h = out.float()
                out = (h - 2.0 * (h * v).sum(-1, keepdim=True) * v).to(out.dtype)
            return out
        return hook

    def set_reflections(self, seeds, step):
        """Per-item, per-block reflection vectors for this step; None turns them off."""
        if seeds is None:
            self.table = None
            return
        cfg = self.dit.config
        dim = cfg.num_attention_heads * cfg.attention_head_dim
        n = len(self.dit.blocks)
        t = torch.stack([shake(s, b"R", step, (n, dim)) for s in seeds], 1).float().cuda()
        self.table = t / t.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def __call__(self, x, t, c):
        self.dit._gv_active = self
        try:
            return self.dit(hidden_states=x.to(DT), timestep=t, encoder_hidden_states=c.to(DT),
                            return_dict=False)[0].float()
        finally:
            self.dit._gv_active = None


@contextlib.contextmanager
def sdpa(kind):
    """Attention kernel choice: 'default', 'math' (no flash / mem-efficient) or 'flash'."""
    if kind == "default":
        yield
        return
    cu = torch.backends.cuda
    old = (cu.flash_sdp_enabled(), cu.mem_efficient_sdp_enabled(), cu.math_sdp_enabled())
    try:
        cu.enable_flash_sdp(kind == "flash")
        cu.enable_mem_efficient_sdp(False)
        cu.enable_math_sdp(kind == "math")
        yield
    finally:
        cu.enable_flash_sdp(old[0]); cu.enable_mem_efficient_sdp(old[1]); cu.enable_math_sdp(old[2])


def variants(names):
    """name -> Fwd for the requested producer models. 'honest' is always the BF16 original."""
    base = load_dit()
    out = {"honest": Fwd(base)}
    for n in names:
        try:
            if n == "distill":
                out[n] = Fwd(load_dit(f"{ROOT}/fastwan-1.3b"))
            elif n == "fp8":
                out[n] = Fwd(quantized_copy(base, fp8_e4m3))
            elif n == "int8":
                out[n] = Fwd(quantized_copy(base, lambda w: int_rows(w, 8)))
            elif n == "int4":
                out[n] = Fwd(quantized_copy(base, lambda w: int_rows(w, 4)))
            elif n.startswith("gguf:"):
                import glob
                tag = n.split(":", 1)[1]
                files = [f for f in glob.glob(f"{ROOT}/wan21-1.3b-gguf/*.gguf") if tag.lower() in f.lower()]
                out[n] = Fwd(load_gguf(sorted(files)[0]))
            elif n == "skip17":
                out[n] = Fwd(base, skip=(17,))
            elif n == "half":
                out[n] = Fwd(base, skip=range(15, 30))
            else:
                raise ValueError(n)
        except Exception as e:  # noqa: BLE001
            print(f"variant {n} unavailable: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return out
