"""Wan 2.1 text-to-video behind the interface the executor and validator flows use:
latent_shape, embed, velocity, decode."""
import torch

NAME = "wan2.1-t2v-1.3b"


class Wan:
    def __init__(self, path, device="cuda", dtype=torch.bfloat16):
        from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
        self.device, self.dtype = device, dtype
        self.text = WanPipeline.from_pretrained(path, transformer=None, vae=None, torch_dtype=dtype)
        self.text.text_encoder.to(device)
        self.dit = WanTransformer3DModel.from_pretrained(
            path, subfolder="transformer", torch_dtype=dtype).to(device).eval()
        self.vae = AutoencoderKLWan.from_pretrained(
            path, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        cfg = self.vae.config
        self._mean = torch.tensor(cfg.latents_mean, device=device).view(1, -1, 1, 1, 1)
        self._std = torch.tensor(cfg.latents_std, device=device).view(1, -1, 1, 1, 1)
        self._embeds = {}
        self._reflections = None

    def reflect(self, seeds, step=0):
        """Per-nonce reflections of the block outputs for the next forward calls (PoC)."""
        if self._reflections is None:
            from .reflect import Reflections
            self._reflections = Reflections(self.dit)
        self._reflections.set(seeds, step)

    def latent_shape(self, req):
        return (self.vae.config.z_dim, (req.frames - 1) // 4 + 1, req.height // 8, req.width // 8)

    @torch.inference_mode()
    def embed(self, prompt: str, negative: str):
        key = (prompt, negative)
        if key not in self._embeds:
            self._embeds[key] = self.text.encode_prompt(
                prompt=prompt, negative_prompt=negative, do_classifier_free_guidance=True,
                num_videos_per_prompt=1, max_sequence_length=512, device=self.device)
        return self._embeds[key]

    @torch.inference_mode()
    def forward(self, x, t, c):
        return self.dit(hidden_states=x.to(self.dtype), timestep=t,
                        encoder_hidden_states=c.to(self.dtype), return_dict=False)[0].float()

    @torch.inference_mode()
    def velocity(self, x, sigma, pos, neg, guidance, forward=None):
        """Guided velocity for latents x [B, C, F, H, W]: one model call on a batch of 2B."""
        forward = forward or self.forward
        b = x.shape[0]
        t = torch.full((2 * b,), float(sigma) * 1000, device=x.device)
        out = forward(torch.cat([x, x]), t, torch.cat([pos, neg]))
        g = torch.as_tensor(guidance, device=x.device, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)
        return out[b:] + g * (out[:b] - out[b:])

    @torch.inference_mode()
    def decode(self, x):
        """Latent [1, C, F, H, W] -> uint8 frames [F, H, W, 3]."""
        video = self.vae.decode(x.float() * self._std + self._mean, return_dict=False)[0]
        frames = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return frames[0].permute(1, 2, 3, 0).cpu().numpy()
