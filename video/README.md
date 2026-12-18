# Video node: inference, inference validation and PoC for video diffusion

A second model engine for MLNode. It serves a video diffusion model (Wan 2.1 text-to-video so far) on
vLLM-Omni and adds what the network needs on top of plain generation:

- **Inference with a commitment.** The executor hashes the latent before every denoising step, and
  the final one, into a Merkle tree and returns the root with the video.
- **Inference validation.** A validator picks a step from its secret, takes the two latents around
  that step with their proofs, recovers the velocity the executor used, runs the model once and
  compares. One check costs one model call out of `steps`. A second check ties the delivered MP4 to
  the final latent.
- **PoC.** A nonce is a chain of four transformer calls on inputs made from the nonce seed; every
  block output is reflected by a per-nonce vector; the artifact is the sign bits of each call.

MLNode itself is not changed. It starts the engine named by `MLNODE_VLLM_MODULE`, proxies `/v1/*` to
it and fans its PoC routes out to `/api/v1/pow/*`; this engine answers on the same paths and in the
same shapes as the LLM engine with the `gonka_poc` plugin.

## Layout

| Path | Contents |
| --- | --- |
| `videoval/` | Engine-independent logic: commitment and latent store, noise and Euler step, comparison and thresholds, PoC chain, block reflections, a Diffusers adapter, `python -m videoval generate\|check` |
| `gonka_video/` | vLLM-Omni integration: pipeline adapter, worker extension (`gv_*` methods), HTTP routes, `python -m gonka_video.serve` |
| `docker/Dockerfile` | MLNode image with this engine added |
| `thresholds/` | Step-check thresholds per model |
| `tests/` | CPU tests with toy models |
| `scripts/` | Harness used on the test node (hard-coded paths): full-cycle runs, throughput, node and MLNode tests |
| `experiments/2026-12-17-h200/` | Earlier measurement scripts (Wan 2.1 and MiniMax H3 on H200 and B200) |

## How the check works

1. The noise of a request comes from SHAKE-256 and Box-Muller over the request id and seed, not from
   a torch generator, so every machine gets the same first latent.
2. Sampling is Euler on the flow-matching sigma grid. With a one-step sampler the velocity of step
   `k` is `(x[k+1] - x[k]) / (sigma[k+1] - sigma[k])`, so two adjacent latents are enough.
3. Both velocities are cleaned of what needs no model (the part along the input latent, the
   per-channel mean) and reduced to 4096 sign bits of seeded sums. The statistic is the number of
   bits that differ, divided by the honest median for that part of the schedule.
4. The MP4 is decoded and compared with the VAE decode of the final latent by PSNR.

## Routes added to the engine

| Route | Purpose |
| --- | --- |
| `POST /v1/videos/committed` | Generate; returns id, commitment, timings |
| `GET /v1/videos/committed/{id}` | Request and commitment |
| `GET /v1/videos/committed/{id}/content` | The MP4 |
| `GET /v1/videos/committed/{id}/latents/{k}` | One latent (float32) with its Merkle proof in headers |
| `POST /v1/videos/validation/step` | Check one step of another node's generation; fetches the latents from `executor_url` |
| `POST /v1/videos/validation/end` | Check the delivered video against the final latent |
| `/api/v1/pow/init/generate`, `generate`, `generate/{id}`, `status`, `stop`, `versions` | PoC, MLNode backend protocol; callbacks to `{url}/generated` and `{url}/validated` |

The engine's own `/v1/videos` routes keep working and make no commitment.

## Build and run

```bash
cd video
docker build -t mlnode-video:dev -f docker/Dockerfile .
docker run -d --gpus all --network host --shm-size 16g -v /models:/models \
  -e GONKA_VIDEO_SECRET=<hex> mlnode-video:dev \
  python -m uvicorn api.app:app --host 0.0.0.0 --port 8080

curl -X POST localhost:8080/api/v1/inference/up -H 'Content-Type: application/json' -d '{
  "model": "/models/Wan2.1-T2V-1.3B-Diffusers", "dtype": "auto",
  "additional_args": ["--diffusion-attention-backend", "TORCH_SDPA", "--max-num-seqs", "1"]}'
```

Wait for `inference_healthy: true` in `/api/v1/state` before the first request; until then the
MLNode proxy answers 503.

Environment of the engine: `GONKA_VIDEO_STORE` (latent store), `GONKA_VIDEO_THRESHOLDS`,
`GONKA_VIDEO_SECRET` (validator secret, hex), `GONKA_VIDEO_MIN_PSNR` (default 20). The image sets
`MLNODE_VLLM_MODULE=gonka_video.serve`, `VLLM_PYTHON_PATH` and `MLNODE_HANG_GRACE_SEC=0`.

Tests: `pip install -e . pytest && python -m pytest` in `video/`.

## Measured (A100 80 GB, Wan 2.1 1.3B, 480x832, 50 steps, 2026-12-18)

| What | Result |
| --- | --- |
| Throughput, 33 frames, one request | vLLM-Omni 1.31 videos/min, Diffusers 1.07 |
| Throughput with 2, 4, 8 simultaneous requests | No gain on one GPU for either engine |
| Cost of the commitment | 0.2 s per video (51 latents written and hashed) |
| Step check on the same node | 0 differing bits |
| Honest difference between GPUs, one engine (H200 to A100, Diffusers) | Velocity 5.2% median, 11.9% max |
| Honest difference between engines (vLLM-Omni to Diffusers, one GPU) | Velocity 7.2% median, 29.8% max |
| Distilled model, made-up chains | Found by one check in 96-100% of cases |
| One block skipped / model on every 5th step / FP8 weights | One check: 72% / 57% / 21%; four checks: 100% / 96% / 95% |
| End check | Own video 30-39 dB, another video 5-9 dB |
| PoC mining with reflections | 232 nonces/min |
| PoC replay, same node / Diffusers / another block hash | 0 of 64 mismatch / 0 of 64 (23 bits median of 1024) / 64 of 64 |

The released MLNode image (`4.0.0-sigma5-cu12`) passed inference, validation and PoC through its own
API with this engine, both with the environment mounted and as the image built from `docker/Dockerfile`.

## Limits

- The thresholds in `thresholds/` come from 50 honest checks between two GPUs on Diffusers. The
  honest level between two vLLM-Omni nodes is not measured; executor and validator must run the same
  engine, and the thresholds must be taken again on it.
- On a driver that supports only CUDA 12 the PyPI vLLM 0.34 wheel (built for CUDA 13) works in
  compiled mode with `--diffusion-attention-backend TORCH_SDPA` only; `--enforce-eager` returns
  black frames there.
- `dist_threshold` for video PoC must be at least 0.04; the LLM default of 0.02 flags honest nodes.
- 8-bit weights are inside the honest difference and are not found.
- Not done: commitment on the engine's native `/v1/videos` path, MiniMax H3, multi-GPU modes, the
  chain and devshard side.
