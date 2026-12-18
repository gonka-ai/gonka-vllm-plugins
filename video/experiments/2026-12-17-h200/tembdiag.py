"""tembdiag.py: why does batch 1 differ from batch 8 at some timesteps? Compare the pieces of the
timestep embedding for one timestep computed alone and inside a batch."""
import torch

from core import DT, load_dit

dit = load_dit()
ce = dit.condition_embedder
with torch.inference_mode():
    for tv in (1000, 750, 500, 250, 999, 123):
        outs = {}
        for b in (1, 8):
            t = torch.full((b,), tv, device="cuda")
            proj = ce.timesteps_proj(t)                       # sinusoid, float32
            emb = ce.time_embedder(proj.to(next(ce.time_embedder.parameters()).dtype))
            outs[b] = (proj[:1].clone(), emb[:1].float().clone())
        p_eq = torch.equal(outs[1][0], outs[8][0]); e_eq = torch.equal(outs[1][1], outs[8][1])
        pd = (outs[1][0] - outs[8][0]).abs().max().item()
        ed = ((outs[1][1] - outs[8][1]).norm() / outs[8][1].norm()).item()
        print(f"t={tv:4d}: sinusoid identical {p_eq} (max abs diff {pd:.2e}); time MLP output identical {e_eq} (rel diff {ed:.2e})")
    # is it the MLP (a GEMM on one row vs eight) even with identical input?
    proj = ce.timesteps_proj(torch.full((8,), 1000, device="cuda")).to(next(ce.time_embedder.parameters()).dtype); print("time embedder dtype:", proj.dtype)
    a = ce.time_embedder(proj[:1])[:1].float(); b8 = ce.time_embedder(proj)[:1].float()
    print("same bf16 input, MLP on 1 row vs 8 rows identical:", torch.equal(a, b8), f"rel diff {((a - b8).norm() / b8.norm()).item():.2e}")
