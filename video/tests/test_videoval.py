"""CPU tests of the commitment, the sampling arithmetic and both flows with a toy model."""
import numpy as np
import pytest
import torch

from videoval.check import Thresholds, compare
from videoval.commit import LatentStore, leaf_hash, merkle_proof, merkle_root, merkle_verify
from videoval.flow import Request, check_end, check_step, generate, pick_step
from videoval.sampling import euler_step, initial_noise, request_seed, sigmas, velocity_between


class Toy:
    """A stand-in model: a fixed nonlinear function of the latent, the noise level and the prompt."""
    device = "cpu"

    def __init__(self, gain=1.0):
        self.gain = gain

    def latent_shape(self, req):
        return (4, 2, req.height // 8, req.width // 8)

    def embed(self, prompt, negative):
        e = torch.full((1, 1, 1), float(len(prompt)))
        return e, torch.zeros(1, 1, 1)

    def velocity(self, x, sigma, pos, neg, guidance):
        g = torch.as_tensor(guidance, dtype=torch.float32).reshape(-1, 1, 1, 1, 1)
        base = torch.tanh(self.gain * x.roll(1, -1)) * (1 + float(sigma)) + 0.1 * x.roll(1, 1).square()
        return base + 0.01 * g * pos.reshape(-1, 1, 1, 1, 1)

    def decode(self, x):
        img = torch.tanh(x[0, :3]).permute(1, 2, 3, 0)                       # [F, h, w, 3]
        img = img.repeat_interleave(8, 1).repeat_interleave(8, 2)
        return ((img + 1) * 127.5).round().to(torch.uint8).numpy()


def request(i=0, **kw):
    return Request(f"req-{i}", "a prompt", steps=10, frames=5, height=64, width=64, **kw)


def test_merkle_proofs_open_only_the_committed_leaf():
    leaves = [leaf_hash(i, np.full((2, 3), i, np.float32)) for i in range(11)]
    root = merkle_root(leaves)
    for i in range(11):
        proof = merkle_proof(leaves, i)
        assert merkle_verify(root, leaves[i], i, 11, proof)
        assert not merkle_verify(root, leaves[i], (i + 1) % 11, 11, proof)
        assert not merkle_verify(root, leaf_hash(i, np.full((2, 3), i + 0.5, np.float32)), i, 11, proof)


def test_noise_is_reproducible_and_standard_normal():
    seed = request_seed("r", 7)
    a, b = initial_noise(seed, (4, 50, 50)), initial_noise(seed, (4, 50, 50))
    assert np.array_equal(a, b) and a.dtype == np.float32
    assert abs(a.mean()) < 0.05 and abs(a.std() - 1) < 0.05
    assert not np.array_equal(a, initial_noise(request_seed("r", 8), (4, 50, 50)))


def test_velocity_is_recovered_from_adjacent_latents():
    sg = sigmas(50, 3.0)
    assert sg[0] == 1.0 and sg[-1] == 0.0 and (np.diff(sg) < 0).all()
    x, v = torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8)
    for k in (0, 25, 49):
        back = velocity_between(x, euler_step(x, v, sg[k], sg[k + 1]), sg[k], sg[k + 1])
        assert float((back - v).norm() / v.norm()) < 1e-4


def test_compare_separates_equal_and_unrelated_velocities():
    x, v = torch.randn(4, 4, 16, 16), torch.randn(4, 4, 16, 16)
    assert compare(v, v, x, b"s", 0, bits=256)["flips"] == 0
    assert 90 < compare(torch.randn_like(v), v, x, b"s", 0, bits=256)["flips"] < 166


def test_honest_step_passes_and_other_model_fails(tmp_path):
    store, model, req = LatentStore(tmp_path), Toy(), request()
    commitment = generate(model, store, [req])[0]
    honest_rows, cheat = [], []
    for k in range(req.steps):
        r = check_step(model, req, commitment, store.open(req.request_id, k),
                       store.open(req.request_id, k + 1), b"secret", bits=64)
        assert r["valid"] is None and r["flips"] == 0
        honest_rows.append(dict(k=k, steps=req.steps, flips=r["flips"]))
    t = Thresholds.calibrate(honest_rows, bits=64)
    for k in range(req.steps):
        r = check_step(Toy(gain=1.6), req, commitment, store.open(req.request_id, k),
                       store.open(req.request_id, k + 1), b"secret", t, bits=64)
        cheat.append(r["valid"])
    assert not any(cheat)
    assert 0 <= pick_step(b"secret", req.request_id, req.steps) < req.steps


def test_tampered_latent_or_wrong_noise_is_rejected(tmp_path):
    store, model, req = LatentStore(tmp_path), Toy(), request()
    commitment = generate(model, store, [req])[0]
    before, after = store.open(req.request_id, 3), store.open(req.request_id, 4)
    after.latent = after.latent + 1e-3
    assert "open" in check_step(model, req, commitment, before, after, b"s", bits=64)["reason"]
    other = Request("req-0", "a prompt", seed=1, steps=10, frames=5, height=64, width=64)
    r = check_step(model, other, commitment, store.open(req.request_id, 0),
                   store.open(req.request_id, 1), b"s", bits=64)
    assert "noise" in r["reason"]
    with pytest.raises(FileExistsError):
        generate(model, store, [req])


def test_video_is_bound_to_the_final_latent(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    store, model = LatentStore(tmp_path), Toy()
    a, b = request(0), request(1)
    ca, cb = generate(model, store, [a, b], video_quality=8.0)
    last = store.open(a.request_id, a.steps)
    good = check_end(model, a, ca, last, store.video(a.request_id), min_psnr=25.0)
    assert good["valid"], good
    assert "commitment" in check_end(model, a, ca, last, store.video(b.request_id), 25.0)["reason"]
    assert store.prune(max_age_s=-1) == 2


class ToyDit:
    device = "cpu"

    def __init__(self, gain=1.0):
        self.gain = gain
        self.twist = None

    def reflect(self, seeds, step=0):
        """Toy stand-in for block reflections: a per-nonce, per-call scalar that changes the function."""
        self.twist = None if seeds is None else torch.tensor(
            [(s[0] + 7 * step) % 13 / 13 for s in seeds]).reshape(-1, 1, 1, 1, 1)

    def forward(self, x, t, c):
        mix = c.mean(dim=(1, 2)).reshape(-1, 1, 1, 1, 1)
        y = torch.tanh(self.gain * x.roll(1, -1)) + 0.3 * x.roll(1, 2) * (t.reshape(-1, 1, 1, 1, 1) / 1000) + mix
        return y if self.twist is None else y + self.twist * x.roll(2, -2)


POC_SHAPE = dict(latent=(4, 2, 8, 8), context=(4, 8), steps=3, bits=64)


def test_poc_artifacts_replay_and_another_model_is_fraud():
    from videoval import poc
    nonces = list(range(20))
    arts = poc.generate(ToyDit(), "block", "key", nonces, batch=8, **POC_SHAPE)
    assert [a["nonce"] for a in arts] == nonces
    same = poc.validate(ToyDit(), "block", "key", arts, **POC_SHAPE)
    assert same["n_mismatch"] == 0 and not same["fraud_detected"]
    other = poc.validate(ToyDit(gain=1.7), "block", "key", arts, **POC_SHAPE)
    assert other["n_mismatch"] > 10 and other["fraud_detected"]
    assert poc.validate(ToyDit(), "other-block", "key", arts, **POC_SHAPE)["fraud_detected"]


def test_poc_garbage_artifact_counts_as_mismatch():
    from videoval import poc
    arts = poc.generate(ToyDit(), "b", "k", [1, 2, 3], **POC_SHAPE)
    arts[1]["vector_b64"] = "AAAA"
    res = poc.validate(ToyDit(), "b", "k", arts, **POC_SHAPE)
    assert res["excluded_nonces"] == [2] and res["n_mismatch"] == 1
    assert abs(poc.binomial_tail(1, 3, 0.001) - (1 - 0.999 ** 3)) < 1e-12


def test_poc_reflections_change_the_function_per_nonce():
    from videoval import poc
    with_r = poc.generate(ToyDit(), "b", "k", list(range(8)), **POC_SHAPE)
    without = poc.generate(ToyDit(), "b", "k", list(range(8)), reflect=False, **POC_SHAPE)
    assert sum(a["vector_b64"] != b["vector_b64"] for a, b in zip(with_r, without)) >= 6
    assert poc.validate(ToyDit(), "b", "k", with_r, **POC_SHAPE)["n_mismatch"] == 0
    assert poc.validate(ToyDit(), "b", "k", with_r, reflect=False, **POC_SHAPE)["fraud_detected"]


def test_reflection_hooks_reflect_block_outputs():
    from videoval.reflect import Reflections

    class WanTransformerBlock(torch.nn.Module):
        def forward(self, h):
            return h + 1.0

    net = torch.nn.Sequential(WanTransformerBlock(), WanTransformerBlock())
    r, h = Reflections(net), torch.randn(3, 5, 16)
    plain = net(h)
    r.set([bytes([i]) * 32 for i in range(3)], step=2)
    a, b = net(h), net(h)
    r.set(None)
    assert torch.equal(a, b) and not torch.allclose(a, plain) and torch.equal(net(h), plain)
    assert torch.allclose(a.norm(dim=-1), (r_norm := a.norm(dim=-1)))          # finite, same shape
    assert a.shape == plain.shape and bool(torch.isfinite(r_norm).all())
