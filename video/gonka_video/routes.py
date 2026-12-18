"""HTTP routes of the video node, added to the vLLM-Omni API server.

Inference with a commitment and the executor side of validation:
  POST /v1/videos/committed                       generate; returns id, commitment, timings
  GET  /v1/videos/committed/{id}                  request and commitment
  GET  /v1/videos/committed/{id}/content          the MP4
  GET  /v1/videos/committed/{id}/latents/{index}  one latent (float32) with its Merkle proof
Validator side:
  POST /v1/videos/validation/step                 check one step of another node's generation
  POST /v1/videos/validation/end                  check the delivered video against the final latent
PoC, same protocol as the LLM node's backend:
  POST /api/v1/pow/init/generate, POST /api/v1/pow/generate, GET /api/v1/pow/generate/{id},
  GET  /api/v1/pow/status, POST /api/v1/pow/stop, GET /api/v1/pow/versions
"""
import asyncio
import json
import os
import time
import uuid
from typing import Dict, List, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from videoval import poc
from videoval.flow import pick_step

router = APIRouter()
RPC_TIMEOUT = float(os.environ.get("GONKA_VIDEO_RPC_TIMEOUT", "3600"))
MIN_PSNR = float(os.environ.get("GONKA_VIDEO_MIN_PSNR", "20"))
SECRET = os.environ.get("GONKA_VIDEO_SECRET", "") or os.urandom(16).hex()


async def rpc(app, method: str, *args) -> dict:
    out = await app.state.engine_client.collective_rpc(method=method, args=args, timeout=RPC_TIMEOUT)
    while isinstance(out, (list, tuple)):
        if not out:
            raise HTTPException(status_code=503, detail=f"{method}: no worker answered")
        out = out[0]
    if isinstance(out, dict) and out.get("status") == "error" and "error" in out:
        raise HTTPException(status_code=500, detail=f"{method}: {out['error']}")
    return out


# ---------------------------------------------------------------- inference with a commitment
class VideoRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    seed: int = 0
    steps: int = 50
    guidance: float = 5.0
    shift: float = 3.0
    frames: int = 81
    height: int = 480
    width: int = 832
    fps: int = 16
    request_id: Optional[str] = None


@router.post("/v1/videos/committed")
async def create_committed(body: VideoRequest, raw: Request) -> dict:
    request = body.model_dump()
    request["request_id"] = request["request_id"] or uuid.uuid4().hex
    try:
        out = await rpc(raw.app, "gv_generate", request)
    except FileExistsError:
        raise HTTPException(status_code=409, detail="a commitment for this request_id exists")
    return dict(id=request["request_id"], request=request, **out)


@router.get("/v1/videos/committed/{request_id}")
async def get_committed(request_id: str, raw: Request) -> dict:
    return await rpc(raw.app, "gv_record", request_id)


@router.get("/v1/videos/committed/{request_id}/content")
async def get_content(request_id: str, raw: Request) -> Response:
    return Response((await rpc(raw.app, "gv_video", request_id))["video"], media_type="video/mp4")


@router.get("/v1/videos/committed/{request_id}/latents/{index}")
async def get_latent(request_id: str, index: int, raw: Request) -> Response:
    o = await rpc(raw.app, "gv_open", request_id, index)
    return Response(o["latent"], media_type="application/octet-stream",
                    headers={"X-Latent-Index": str(o["index"]), "X-Latent-Shape": json.dumps(o["shape"]),
                             "X-Merkle-Proof": ",".join(o["proof"])})


# ---------------------------------------------------------------- validation of another node
async def fetch_latent(client: httpx.AsyncClient, base: str, request_id: str, index: int) -> dict:
    r = await client.get(f"{base}/v1/videos/committed/{request_id}/latents/{index}")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"executor returned {r.status_code} for latent {index}")
    proof = [p for p in r.headers.get("X-Merkle-Proof", "").split(",") if p]
    return dict(index=index, shape=json.loads(r.headers["X-Latent-Shape"]), latent=r.content, proof=proof)


class StepCheck(BaseModel):
    request: dict
    commitment: dict
    executor_url: str
    step: Optional[int] = None


@router.post("/v1/videos/validation/step")
async def validate_step(body: StepCheck, raw: Request) -> dict:
    steps = int(body.request["steps"])
    k = pick_step(bytes.fromhex(SECRET), body.request["request_id"], steps) if body.step is None else body.step
    if not 0 <= k < steps:
        raise HTTPException(status_code=400, detail="step out of range")
    async with httpx.AsyncClient(timeout=300) as client:
        before, after = await asyncio.gather(
            fetch_latent(client, body.executor_url, body.request["request_id"], k),
            fetch_latent(client, body.executor_url, body.request["request_id"], k + 1))
    return await rpc(raw.app, "gv_check_step", body.request, body.commitment, before, after, SECRET)


class EndCheck(BaseModel):
    request: dict
    commitment: dict
    executor_url: str
    min_psnr: Optional[float] = None


@router.post("/v1/videos/validation/end")
async def validate_end(body: EndCheck, raw: Request) -> dict:
    rid = body.request["request_id"]
    async with httpx.AsyncClient(timeout=300) as client:
        last = await fetch_latent(client, body.executor_url, rid, int(body.request["steps"]))
        video = await client.get(f"{body.executor_url}/v1/videos/committed/{rid}/content")
    if video.status_code != 200:
        raise HTTPException(status_code=502, detail=f"executor returned {video.status_code} for the video")
    return await rpc(raw.app, "gv_check_end", body.request, body.commitment, last, video.content,
                     MIN_PSNR if body.min_psnr is None else body.min_psnr)


# ---------------------------------------------------------------- PoC
class PoCInit(BaseModel):
    block_hash: str
    block_height: int
    public_key: str
    node_id: int
    node_count: int
    group_id: int = 0
    n_groups: int = 1
    batch_size: int = poc.BATCH
    params: dict = {}
    url: Optional[str] = None


class Artifact(BaseModel):
    nonce: int
    vector_b64: str


class Validation(BaseModel):
    artifacts: List[Artifact]


class StatTest(BaseModel):
    dist_threshold: float = 0.04
    p_mismatch: float = 0.001
    fraud_threshold: float = 0.01


class PoCGenerate(BaseModel):
    block_hash: str
    block_height: int
    public_key: str
    node_id: int
    node_count: int
    nonces: List[int]
    params: dict = {}
    batch_size: int = poc.BATCH
    wait: bool = False
    url: Optional[str] = None
    validation: Optional[Validation] = None
    stat_test: Optional[StatTest] = None


mining: Dict = dict(task=None, config=None, start=0.0, total=0)
results: Dict[str, dict] = {}


async def post(url: str, payload: dict, attempts: int = 5) -> bool:
    async with httpx.AsyncClient(timeout=30) as client:
        for i in range(attempts):
            try:
                if (await client.post(url, json=payload)).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(min(2 ** i, 10))
    return False


async def mine(app, cfg: PoCInit):
    offset, step, x = cfg.node_id + cfg.group_id * cfg.node_count, cfg.n_groups * cfg.node_count, 0
    meta = dict(public_key=cfg.public_key, block_hash=cfg.block_hash, block_height=cfg.block_height,
                node_id=cfg.node_id)
    while True:
        nonces = [offset + (x + i) * step for i in range(cfg.batch_size or poc.BATCH)]
        x += len(nonces)
        out = await rpc(app, "gv_poc_generate", cfg.block_hash, cfg.public_key, nonces, cfg.batch_size)
        mining["total"] += len(nonces)
        if cfg.url:
            await post(f"{cfg.url}/generated", dict(meta, artifacts=out["artifacts"], encoding=poc.ENCODING))


def mining_active() -> bool:
    return mining["task"] is not None and not mining["task"].done()


@router.post("/api/v1/pow/init/generate")
async def poc_init(body: PoCInit, raw: Request) -> dict:
    if mining_active():
        raise HTTPException(status_code=409, detail="Already generating")
    mining.update(config=body, start=time.time(), total=0, task=asyncio.create_task(mine(raw.app, body)))
    return {"status": "OK", "pow_status": {"status": "GENERATING"}}


@router.post("/api/v1/pow/stop")
async def poc_stop() -> dict:
    if mining_active():
        mining["task"].cancel()
        await asyncio.gather(mining["task"], return_exceptions=True)
    mining["task"] = None
    return {"status": "OK", "pow_status": {"status": "STOPPED"}}


@router.get("/api/v1/pow/status")
async def poc_status() -> dict:
    if not mining_active():
        return {"status": "IDLE", "config": None, "stats": None}
    cfg, elapsed = mining["config"], time.time() - mining["start"]
    return {"status": "GENERATING",
            "config": dict(block_hash=cfg.block_hash, block_height=cfg.block_height, public_key=cfg.public_key,
                           node_id=cfg.node_id, node_count=cfg.node_count, group_id=cfg.group_id,
                           n_groups=cfg.n_groups),
            "stats": dict(total_processed=mining["total"],
                          nonces_per_second=mining["total"] / elapsed if elapsed > 0 else 0)}


@router.get("/api/v1/pow/versions")
async def poc_versions() -> dict:
    """What MLNode asks its model process for. PoC calls are serialized with generation by the
    engine, so the node keeps serving while it validates."""
    import importlib.metadata as md

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return "unknown"
    return {"vllm_version": version("vllm"), "vllm_omni_version": version("vllm-omni"),
            "gonka_video_version": version("gonka-video"), "poc_validation_inference": True}


async def run_generate(app, body: PoCGenerate, request_id: str) -> dict:
    if body.validation:
        if [a.nonce for a in body.validation.artifacts] != body.nonces:
            raise HTTPException(status_code=400, detail="validation.artifacts nonces must match nonces field")
        stat = (body.stat_test or StatTest()).model_dump()
        out = await rpc(app, "gv_poc_validate", body.block_hash, body.public_key,
                        [a.model_dump() for a in body.validation.artifacts], body.batch_size, stat)
        return dict(status="completed", request_id=request_id, artifacts=[], **out)
    out = await rpc(app, "gv_poc_generate", body.block_hash, body.public_key, body.nonces, body.batch_size)
    return dict(status="completed", request_id=request_id, artifacts=out["artifacts"], encoding=poc.ENCODING)


@router.post("/api/v1/pow/generate")
async def poc_generate(body: PoCGenerate, raw: Request) -> dict:
    request_id = str(uuid.uuid4())
    if body.wait:
        return await run_generate(raw.app, body, request_id)

    async def job():
        try:
            res = results[request_id] = await run_generate(raw.app, body, request_id)
        except Exception as e:  # noqa: BLE001
            results[request_id] = dict(status="failed", request_id=request_id, error=str(e))
            return
        if body.url:
            meta = dict(request_id=request_id, block_hash=body.block_hash, block_height=body.block_height,
                        public_key=body.public_key, node_id=body.node_id)
            keep = {k: v for k, v in res.items() if k not in ("status", "request_id")}
            await post(f"{body.url}/{'validated' if body.validation else 'generated'}", dict(meta, **keep))
    results[request_id] = dict(status="queued", request_id=request_id)
    mining.setdefault("jobs", set()).add(asyncio.create_task(job()))
    return {"status": "queued", "request_id": request_id, "queued_count": len(body.nonces)}


@router.get("/api/v1/pow/generate/{request_id}")
async def poc_result(request_id: str) -> dict:
    if request_id not in results:
        raise HTTPException(status_code=404, detail=f"Request {request_id} not found")
    return results[request_id]
