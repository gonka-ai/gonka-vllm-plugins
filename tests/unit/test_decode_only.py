"""The node runs the decode scheme only.

A chain that still asks for the PREFILL scheme sends neither ``decode`` nor
``scheme``. It must get an error: artifacts of the other scheme would look like
work and fail validation on every nonce.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")  # the routes import the engine's PoCParams
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from gonka_poc.entrypoint.gating import PoCGate  # noqa: E402
from gonka_poc.poc.routes import resolve_mining_round, router  # noqa: E402
from gonka_poc.poc.validation import run_validation  # noqa: E402

BASE = {"block_hash": "b", "block_height": 1, "public_key": "p", "node_id": 0,
        "node_count": 1}
PARAMS = {"model": "m", "seq_len": 4, "k_dim": 2}
DECODE = {**PARAMS, "decode": True, "max_tokens": 2}


class _Engine:
    """Answers each nonce with a fixed chain; counts disagreements like the runner."""

    def __init__(self):
        self.seen = []

    async def generate(self, *, poc_params, **_):
        self.seen.append(poc_params)
        ref, own = poc_params.enforced_k_steps, [1, 2, 3]
        wrong = -1 if ref is None else sum(a != b for a, b in zip(ref, own))
        yield SimpleNamespace(finished=True, poc_output={
            "nonce": poc_params.nonce, "k_points_steps": own,
            "n_sphere_mismatches": wrong,
            "mismatch_margin_max": 0.5 if wrong > 0 else 0.0})


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    app.state.engine_client = _Engine()
    app.state.gonka_gate = PoCGate()
    return TestClient(app)


@pytest.mark.parametrize("path,extra", [
    ("/api/v1/pow/generate", {"nonces": [0], "wait": True}),
    ("/api/v1/pow/generate", {"nonces": [0]}),
    ("/api/v1/pow/init/generate", {}),
])
@pytest.mark.parametrize("params", [
    PARAMS, {**PARAMS, "scheme": "prefill"}, {**PARAMS, "decode": True}])
def test_request_without_decode_is_refused(client, path, extra, params):
    r = client.post(path, json={**BASE, **extra, "params": params})
    assert r.status_code == 400
    assert not client.app.state.engine_client.seen
    assert not client.app.state.gonka_gate.is_active()


def test_generate_then_validate(client):
    r = client.post("/api/v1/pow/generate", json={
        **BASE, "nonces": [5, 6], "wait": True, "params": DECODE,
        "poc_stronger_rng": True}).json()
    arts = r["artifacts"]
    assert [a["k_points_steps"] for a in arts] == [[1, 2, 3]] * 2
    # MLNode's artifact model requires the key.
    assert all(a["vector_b64"] == "" for a in arts)

    body = {**BASE, "nonces": [5, 6], "wait": True, "params": DECODE,
            "validation": {"artifacts": arts}}
    assert client.post("/api/v1/pow/generate", json=body).json()["n_mismatch"] == 0
    arts[1]["k_points_steps"] = [1, 2, 9]
    r = client.post("/api/v1/pow/generate", json=body).json()
    assert (r["n_total"], r["mismatch_nonces"]) == (2, [6])


def test_validation_needs_the_reference_chain(client):
    r = client.post("/api/v1/pow/generate", json={
        **BASE, "nonces": [5], "wait": True, "params": DECODE,
        "validation": {"artifacts": [{"nonce": 5, "vector_b64": "AAAA"}]}})
    assert r.status_code == 400


def test_disagreement_below_tau_is_not_a_mismatch():
    arts = [{"nonce": n, "k_points_steps": [1], "n_sphere_mismatches": 1,
             "mismatch_margin_max": m} for n, m in ((0, 0.01), (1, 0.09))]
    r = run_validation(arts, dist_threshold=0.05, requested_nonces=[0, 1, 2])
    assert (r["mismatch_nonces"], r["excluded_nonces"], r["n_total"]) == ([1], [2], 2)


def test_mining_round_size_is_the_engine_width_by_default():
    engine = SimpleNamespace(vllm_config=SimpleNamespace(
        additional_config=None, scheduler_config=SimpleNamespace(max_num_seqs=384)))
    assert resolve_mining_round(0, engine) == 384
    assert resolve_mining_round(64, engine) == 64
