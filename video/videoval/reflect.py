"""Seeded Householder reflections of every transformer block's output, one vector per nonce, block
and call. They make the function a PoC nonce runs differ from nonce to nonce.

The hooks are ordinary module hooks; vLLM-Omni compiles only a block's compute and leaves them
outside the graph, so the same code serves Diffusers and vLLM-Omni."""
import hashlib
import struct

import numpy as np
import torch


class Reflections:
    def __init__(self, transformer, block_class: str = "WanTransformerBlock"):
        self.blocks = [m for _, m in transformer.named_modules() if type(m).__name__ == block_class]
        if not self.blocks:
            raise ValueError(f"no {block_class} modules in the transformer")
        self.seeds, self.step, self.table = None, 0, None
        for i, block in enumerate(self.blocks):
            block.register_forward_hook(self._hook(i))

    def set(self, seeds, step: int = 0):
        """Reflect the next calls with vectors from these nonce seeds; None turns reflections off."""
        self.seeds, self.step, self.table = seeds, step, None

    def _build(self, dim: int, device):
        rows = []
        for seed in self.seeds:
            raw = hashlib.shake_256(seed + b"R" + struct.pack(">I", self.step)).digest(len(self.blocks) * dim)
            rows.append(torch.from_numpy(np.frombuffer(raw, np.int8).copy()).reshape(len(self.blocks), dim))
        t = torch.stack(rows, 1).float().to(device)                      # [blocks, B, dim]
        self.table = t / t.norm(dim=-1, keepdim=True)

    def _hook(self, i):
        def hook(module, args, out):
            if self.seeds is None:
                return None
            if self.table is None:
                self._build(out.shape[-1], out.device)
            v = self.table[i].unsqueeze(1)                               # [B, 1, dim]
            h = out.float()
            return (h - 2.0 * (h * v).sum(-1, keepdim=True) * v).to(out.dtype)
        return hook
