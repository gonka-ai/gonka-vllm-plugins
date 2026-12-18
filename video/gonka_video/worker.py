"""Worker extension for vLLM-Omni diffusion workers.

    vllm serve MODEL --omni --worker-extension-cls gonka_video.worker.VideoWorkerExtension

The methods run inside the diffusion worker and are reached from the API server with
collective_rpc, which the engine serializes with its own requests. Every method returns a dict.
"""
import contextlib
import os

import numpy as np

from videoval import poc
from videoval.check import Thresholds
from videoval.commit import LatentStore, Opening
from videoval.flow import Request, check_end, check_step, generate

from .omni_wan import OmniWan


def pack_opening(o: Opening) -> dict:
    return dict(index=o.index, shape=list(o.latent.shape),
                latent=np.ascontiguousarray(o.latent, dtype="<f4").tobytes(), proof=[p.hex() for p in o.proof])


def unpack_opening(d: dict) -> Opening:
    latent = np.frombuffer(d["latent"], dtype="<f4").reshape(d["shape"])
    return Opening(int(d["index"]), latent, [bytes.fromhex(p) for p in d["proof"]])


class VideoWorkerExtension:
    def _gv(self):
        state = getattr(self, "_gv_state", None)
        if state is None:
            path = os.environ.get("GONKA_VIDEO_THRESHOLDS")
            state = self._gv_state = dict(
                model=OmniWan(self.model_runner.pipeline),
                store=LatentStore(os.environ.get("GONKA_VIDEO_STORE", "/tmp/gonka-video-store")),
                thresholds=Thresholds.from_json(open(path).read()) if path else None)
        return state

    @contextlib.contextmanager
    def _gv_forward(self):
        """The forward context the model runner sets around its own pipeline calls."""
        from vllm_omni.diffusion.forward_context import set_forward_context
        runner = self.model_runner
        with set_forward_context(vllm_config=runner.vllm_config, omni_diffusion_config=runner.od_config):
            yield self._gv()

    def gv_generate(self, request: dict) -> dict:
        timings = {}
        with self._gv_forward() as s:
            commitment = generate(s["model"], s["store"], [Request(**request)], timings=timings)[0]
        return dict(commitment=commitment, seconds={k: round(v, 3) for k, v in timings.items()})

    def gv_record(self, request_id: str) -> dict:
        return self._gv()["store"].record(request_id)

    def gv_video(self, request_id: str) -> dict:
        return dict(video=self._gv()["store"].video(request_id))

    def gv_open(self, request_id: str, index: int) -> dict:
        return pack_opening(self._gv()["store"].open(request_id, index))

    def gv_prune(self, max_age_s: float) -> dict:
        return dict(dropped=self._gv()["store"].prune(max_age_s))

    def gv_check_step(self, request: dict, commitment: dict, before: dict, after: dict, secret_hex: str) -> dict:
        with self._gv_forward() as s:
            return check_step(s["model"], Request(**request), commitment, unpack_opening(before),
                              unpack_opening(after), bytes.fromhex(secret_hex), s["thresholds"])

    def gv_check_end(self, request: dict, commitment: dict, last: dict, video: bytes, min_psnr: float) -> dict:
        with self._gv_forward() as s:
            return check_end(s["model"], Request(**request), commitment, unpack_opening(last), video, min_psnr)

    def gv_poc_generate(self, block_hash: str, public_key: str, nonces: list, batch: int) -> dict:
        with self._gv_forward() as s:
            return dict(artifacts=poc.generate(s["model"], block_hash, public_key, nonces, batch or poc.BATCH))

    def gv_poc_validate(self, block_hash: str, public_key: str, artifacts: list, batch: int, stat: dict) -> dict:
        with self._gv_forward() as s:
            return poc.validate(s["model"], block_hash, public_key, artifacts, batch or poc.BATCH, **stat)
