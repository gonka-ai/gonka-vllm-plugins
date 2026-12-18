"""h3cap.py OUT_DIR [N_PROMPTS]: run MiniMax H3 text-to-video through its Diffusers pipeline and
save, for every denoising step, the transformer's inputs and its two outputs (video and audio
velocity). These are real trajectories for the step-check experiment."""
import sys
import time

import torch

if not hasattr(torch.jit, "script"):          # diffusers 0.43 imports a module that still wants it
    torch.jit.script = lambda f=None, *a, **k: f

from diffusers import ComponentsManager, MiniMaxH3Blocks  # noqa: E402

PATH = "/mnt/local/gv/models/minimax-h3"
PROMPTS = [
    "A red fox running through deep snow in a pine forest, golden hour, cinematic, with the sound of wind",
    "A barista pouring latte art in a busy cafe, shallow depth of field, cafe ambience",
    "Waves breaking on a black sand beach, slow motion, ocean sound",
]
out_dir, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2

cm = ComponentsManager()
cm.enable_auto_cpu_offload(device="cuda")
pipe = MiniMaxH3Blocks().init_pipeline(PATH, components_manager=cm)
NAMES = ["text_encoder", "tokenizer", "processor", "vae", "audio_vae", "scheduler", "audio_scheduler", "transformer"]
for name in NAMES:                             # the index points at the hub id; use the local copy
    spec = pipe._component_specs[name]
    spec.pretrained_model_name_or_path, spec.subfolder = PATH, name
pipe.load_components(names=NAMES, torch_dtype=torch.bfloat16)
print("loaded:", {k: type(getattr(pipe, k, None)).__name__ for k in NAMES}, flush=True)
tr = pipe.transformer
steps = []


def pre(mod, args, kwargs):
    steps.append({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in kwargs.items()
                  if k not in ("return_dict",)})


def post(mod, args, kwargs, out):
    steps[-1]["noise_pred"] = out[0].detach().float().cpu()
    steps[-1]["audio_noise_pred"] = out[1].detach().float().cpu()


tr.register_forward_pre_hook(pre, with_kwargs=True)
tr.register_forward_hook(post, with_kwargs=True)
for i in range(n):
    steps.clear()
    t0 = time.perf_counter()
    try:
        res = pipe(prompt=PROMPTS[i], height=320, width=576, num_frames=124, num_inference_steps=50,
                   generator=torch.Generator().manual_seed(1000 + i), output_type="pt")
        vid = res.get("videos") if hasattr(res, "get") else None
        if torch.is_tensor(vid):
            from PIL import Image
            v = vid[0] if vid.dim() == 5 else vid            # [F, C, H, W] in 0..1
            if v.shape[1] not in (1, 3):
                v = v.permute(1, 0, 2, 3)
            fr = torch.cat([v[j] for j in (0, v.shape[0] // 2, v.shape[0] - 1)], dim=2)
            Image.fromarray(fr.float().clamp(0, 1).mul(255).permute(1, 2, 0).byte().cpu().numpy()).save(f"{out_dir}/h3frames_{i}.png")
            print("decoded", tuple(vid.shape), flush=True)
        else:
            print("pipeline result:", type(res).__name__, flush=True)
    except Exception as e:  # noqa: BLE001
        print("after denoising:", type(e).__name__, str(e)[:200], flush=True)
    dt = time.perf_counter() - t0
    sig = getattr(pipe.scheduler, "sigmas", None)
    torch.save(dict(prompt=PROMPTS[i], steps=list(steps),
                    sigmas=None if sig is None else sig.detach().float().cpu(),
                    audio_sigmas=getattr(pipe.audio_scheduler, "sigmas", None)),
               f"{out_dir}/h3traj_{i}.pt")
    s0 = steps[0]
    print(f"video {i}: {len(steps)} transformer calls in {dt:.1f}s; "
          + ", ".join(f"{k} {tuple(v.shape)} {v.dtype}" for k, v in s0.items() if torch.is_tensor(v)), flush=True)
print("H3CAP-DONE", flush=True)
