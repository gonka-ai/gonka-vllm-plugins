"""videoval's model interface over a vLLM-Omni Wan pipeline: its text encoder, transformer
(with whatever compilation, attention backend and parallelism the server was started with) and VAE."""
import torch


class OmniWan:
    def __init__(self, pipeline):
        self.p = pipeline
        self.device = pipeline.device
        self._embeds = {}
        self._reflections = None

    def reflect(self, seeds, step=0):
        """Per-nonce reflections of the block outputs for the next forward calls (PoC)."""
        if self._reflections is None:
            from videoval.reflect import Reflections
            self._reflections = Reflections(self.p.transformer)
        self._reflections.set(seeds, step)

    def _dtype(self):
        return next(self.p.transformer.parameters()).dtype

    def latent_shape(self, req):
        return (self.p.vae.config.z_dim, (req.frames - 1) // 4 + 1, req.height // 8, req.width // 8)

    @torch.inference_mode()
    def embed(self, prompt: str, negative: str):
        key = (prompt, negative)
        if key not in self._embeds:
            self._embeds[key] = self.p.encode_prompt(
                prompt=prompt, negative_prompt=negative, do_classifier_free_guidance=True,
                num_videos_per_prompt=1, max_sequence_length=512, device=self.device)
        return self._embeds[key]

    def _call(self, x, t, c):
        dtype = self._dtype()
        return dict(hidden_states=x.to(dtype), timestep=t, encoder_hidden_states=c.to(dtype),
                    attention_kwargs={}, return_dict=False, current_model=self.p.transformer)

    @torch.inference_mode()
    def forward(self, x, t, c):
        return self.p.predict_noise(**self._call(x, t, c)).float()

    @torch.inference_mode()
    def velocity(self, x, sigma, pos, neg, guidance):
        scales = {float(g) for g in (guidance if isinstance(guidance, (list, tuple)) else [guidance])}
        if len(scales) != 1:
            raise ValueError("requests of one batch must share the guidance scale")
        t = torch.full((x.shape[0],), float(sigma) * 1000, device=x.device)
        return self.p.predict_noise_maybe_with_cfg(
            do_true_cfg=True, true_cfg_scale=scales.pop(), positive_kwargs=self._call(x, t, pos),
            negative_kwargs=self._call(x, t, neg), cfg_normalize=False).float()

    @torch.inference_mode()
    def decode(self, x):
        video = self.p._decode_latents(x, output_type="np")
        frames = ((video.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        return frames[0].permute(1, 2, 3, 0).cpu().numpy()
