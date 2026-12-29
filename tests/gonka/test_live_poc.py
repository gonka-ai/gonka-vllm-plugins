"""Live integration tests: decode PoC on a running vLLM server (port 18199)."""
import httpx
import pytest

from tests.gonka.live_conftest import BASE_URL, MODEL, require_server, stop_poc

MAX_TOKENS = 64
POC_PARAMS = {"model": MODEL, "seq_len": 64, "k_dim": 12, "decode": True,
              "max_tokens": MAX_TOKENS}
NONCES = list(range(8))
TAU = 0.05


@pytest.fixture(scope="module", autouse=True)
def server_ready():
    require_server()
    stop_poc()
    yield
    stop_poc()


def poc_generate(block_hash="TEST_BLOCK", params=POC_PARAMS, artifacts=None, batch_size=0):
    body = {"block_hash": block_hash, "block_height": 100, "public_key": "test_key",
            "node_id": 0, "node_count": 1, "nonces": NONCES, "params": params,
            "batch_size": batch_size, "wait": True}
    if artifacts is not None:
        body["validation"] = {"artifacts": artifacts}
        body["stat_test"] = {"dist_threshold": TAU, "p_mismatch": 0.1,
                             "fraud_threshold": 0.01}
    return httpx.post(f"{BASE_URL}/api/v1/pow/generate", json=body, timeout=120)


@pytest.fixture(scope="module")
def artifacts(server_ready):
    r = poc_generate()
    assert r.status_code == 200, r.text
    return r.json()["artifacts"]


def test_every_nonce_has_a_full_chain_of_its_own(artifacts):
    chains = {a["nonce"]: tuple(a["k_points_steps"]) for a in artifacts}
    assert sorted(chains) == NONCES
    assert all(len(c) == MAX_TOKENS + 1 and 0 <= min(c) and max(c) < 16
               for c in chains.values())
    assert len(set(chains.values())) == len(NONCES)


def test_chain_depends_on_the_block(artifacts):
    other = poc_generate(block_hash="OTHER_BLOCK").json()["artifacts"]
    assert {tuple(a["k_points_steps"]) for a in other}.isdisjoint(
        tuple(a["k_points_steps"]) for a in artifacts)


@pytest.mark.parametrize("batch_size", [0, 1])
def test_honest_chain_validates_in_any_batch(artifacts, batch_size):
    r = poc_generate(artifacts=artifacts, batch_size=batch_size).json()
    assert (r["n_total"], r["fraud_detected"]) == (len(NONCES), False), r


def test_changed_chain_is_fraud(artifacts):
    bad = [{**a, "k_points_steps": [(k + 5) % 16 for k in a["k_points_steps"]]}
           for a in artifacts]
    r = poc_generate(artifacts=bad).json()
    assert (r["n_mismatch"], r["fraud_detected"]) == (len(NONCES), True), r


def test_prefill_scheme_is_refused():
    params = {k: v for k, v in POC_PARAMS.items() if k not in ("decode", "max_tokens")}
    assert poc_generate(params=params).status_code == 400
