"""peek.py OUT.png LATENT.pt...: decode final latents and tile three frames of each into one image."""
import sys

import torch
from PIL import Image

from core import DT, load_vae

vae = load_vae()
mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, 16, 1, 1, 1)
std = torch.tensor(vae.config.latents_std, device="cuda").view(1, 16, 1, 1, 1)
rows = []
with torch.inference_mode():
    for p in sys.argv[2:]:
        x = torch.load(p).cuda().float()
        v = vae.decode((x * std + mean).to(DT), return_dict=False)[0].float()[0]   # [3, F, H, W]
        f = v.shape[1]
        fr = [v[:, i] for i in (0, f // 2, f - 1)]
        rows.append(torch.cat(fr, dim=2))
img = torch.cat(rows, dim=1).clamp(-1, 1).add(1).mul(127.5).permute(1, 2, 0).byte().cpu().numpy()
Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(sys.argv[1])
print("saved", sys.argv[1], img.shape)
